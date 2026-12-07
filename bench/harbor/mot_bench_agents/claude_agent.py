"""Harbor BaseInstalledAgent adapter for Claude Code."""

from __future__ import annotations

import json
import os
import shlex
import shutil
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mot_bench_agents.base import build_env_prefix, strip_provider_prefix

STREAM_LOG_PATH = "/logs/agent/claude_stream.jsonl"


class ClaudeAgent(BaseAgent):
    """Runs Claude Code headlessly inside a Harbor container."""

    @staticmethod
    def name() -> str:
        return "claude"

    def version(self) -> str | None:
        return "latest"

    async def setup(self, environment: BaseEnvironment) -> None:
        host_bin = os.environ.get("MOT_BENCH_TARGET_BIN", "claude")
        resolved = Path(host_bin).resolve() if Path(host_bin).is_file() else None
        if resolved is None:
            found = shutil.which(host_bin)
            if found:
                resolved = Path(found).resolve()
        if resolved and resolved.is_file():
            await environment.upload_file(resolved, "/usr/local/bin/claude")
            await environment.exec("chmod +x /usr/local/bin/claude && mkdir -p /logs/agent")
        else:
            await environment.exec(
                "mkdir -p /logs/agent && "
                "(command -v claude >/dev/null 2>&1 || npm install -g @anthropic-ai/claude-code)"
            )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = strip_provider_prefix(self.model_name)
        env_prefix = build_env_prefix()
        # IS_SANDBOX=1 tells Claude Code it is inside an isolated container so
        # --dangerously-skip-permissions is permitted when running as root.
        cmd = (
            f"IS_SANDBOX=1 {env_prefix} claude "
            f"-p {shlex.quote(instruction)} "
            f"--model {shlex.quote(model)} "
            f"--dangerously-skip-permissions "
            f"--output-format stream-json --verbose "
            f"> {shlex.quote(STREAM_LOG_PATH)}"
        )
        res = await environment.exec(cmd)
        if res.return_code != 0:
            raise RuntimeError(
                f"claude exited with code {res.return_code}: {(res.stderr or res.stdout or '')[:500]}"
            )

    def populate_context_post_run(self, context: AgentContext) -> None:
        stream_path = self.logs_dir / "claude_stream.jsonl"
        atif_path = self.logs_dir / "trajectory.json"
        if not stream_path.is_file():
            return
        steps: list[dict[str, Any]] = []
        step_id = 0
        total_in = 0
        total_out = 0
        total_cache = 0
        for line in stream_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "assistant":
                step_id += 1
                msg = ev.get("message") or {}
                usage = msg.get("usage") or {}
                p = int(usage.get("input_tokens", 0))
                c = int(usage.get("output_tokens", 0))
                cr = int(usage.get("cache_read_input_tokens", 0))
                cw = int(usage.get("cache_creation_input_tokens", 0))
                total_in += p
                total_out += c
                total_cache += cr
                content = msg.get("content") or []
                text_parts = [b.get("text", "") for b in content if b.get("type") == "text"]
                tool_calls = [
                    {
                        "tool_call_id": b.get("id", ""),
                        "function_name": b.get("name", ""),
                        "arguments": b.get("input", {}),
                    }
                    for b in content
                    if b.get("type") == "tool_use"
                ]
                step: dict[str, Any] = {
                    "step_id": step_id,
                    "source": "agent",
                    "model_name": strip_provider_prefix(self.model_name),
                    "message": "".join(text_parts),
                    "metrics": {
                        "prompt_tokens": p,
                        "completion_tokens": c,
                        "cached_tokens": cr,
                        "cache_creation_tokens": cw,
                    },
                }
                if tool_calls:
                    step["tool_calls"] = tool_calls
                steps.append(step)
            elif ev.get("type") == "user":
                msg = ev.get("message") or {}
                content = msg.get("content") or []
                results = [
                    {
                        "source_call_id": b.get("tool_use_id", ""),
                        "content": str(b.get("content", "")),
                        "is_error": bool(b.get("is_error", False)),
                    }
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_result"
                ]
                if results and steps and steps[-1].get("source") == "agent":
                    steps[-1]["observation"] = {"results": results}

        atif = {
            "schema_version": "ATIF-v1.2",
            "agent": {"name": "claude", "model_name": strip_provider_prefix(self.model_name)},
            "steps": steps,
        }
        atif_path.write_text(json.dumps(atif, indent=2), encoding="utf-8")
        context.n_input_tokens = total_in
        context.n_output_tokens = total_out
        context.n_cache_tokens = total_cache
