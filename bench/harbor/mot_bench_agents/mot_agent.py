"""Harbor BaseInstalledAgent adapter for `mot` with lossless ATIF v1.2 conversion."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mot_bench_agents.base import build_env_prefix, strip_provider_prefix

TRACE_CONTAINER_PATH = "/logs/agent/mot_trace.jsonl"
ATIF_CONTAINER_PATH = "/logs/agent/trajectory.json"


class MotAgent(BaseAgent):
    """Runs a local `mot` binary inside the Harbor task container."""

    @staticmethod
    def name() -> str:
        return "mot"

    def version(self) -> str | None:
        return "local"

    async def setup(self, environment: BaseEnvironment) -> None:
        bin_path = Path(
            os.environ.get("MOT_BENCH_TARGET_BIN", "target/release/mot")
        ).resolve()
        if not bin_path.is_file():
            raise FileNotFoundError(
                f"mot binary not found at {bin_path}; build it with `cargo build --release -p mot`"
            )
        await environment.upload_file(bin_path, "/usr/local/bin/mot")
        await environment.exec("chmod +x /usr/local/bin/mot && mkdir -p /logs/agent")
        ca_bundle = Path("/etc/ssl/certs/ca-certificates.crt")
        if ca_bundle.is_file():
            await environment.upload_file(ca_bundle, "/tmp/mot-bench-ca.crt")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = strip_provider_prefix(self.model_name)
        env_prefix = build_env_prefix()
        # Provide a fallback CA bundle for minimal containers lacking ca-certificates.
        ca_prefix = (
            'SSL_CERT_FILE="${SSL_CERT_FILE:-/tmp/mot-bench-ca.crt}" '
            if Path("/etc/ssl/certs/ca-certificates.crt").is_file()
            else ""
        )
        cmd = (
            f"{ca_prefix}{env_prefix} /usr/local/bin/mot "
            f"--prompt {shlex.quote(instruction)} "
            f"--model {shlex.quote(model)} "
            f"--trace {shlex.quote(TRACE_CONTAINER_PATH)}"
        )
        res = await environment.exec(cmd)
        if res.return_code != 0:
            raise RuntimeError(
                f"mot exited with code {res.return_code}: {(res.stderr or res.stdout or '')[:500]}"
            )

    def populate_context_post_run(self, context: AgentContext) -> None:
        trace_path = self.logs_dir / "mot_trace.jsonl"
        atif_path = self.logs_dir / "trajectory.json"
        if not trace_path.is_file():
            return
        atif, totals = convert_mot_trace_to_atif(
            trace_path, model_name=strip_provider_prefix(self.model_name)
        )
        atif_path.write_text(json.dumps(atif, indent=2), encoding="utf-8")
        context.n_input_tokens = totals["input_tokens"]
        context.n_output_tokens = totals["output_tokens"]
        context.n_cache_tokens = totals["cache_read_tokens"]


def convert_mot_trace_to_atif(
    trace_path: Path, model_name: str
) -> tuple[dict[str, Any], dict[str, int]]:
    """Convert `mot --trace` JSONL into an ATIF v1.2 trajectory document."""
    events: list[dict[str, Any]] = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    steps: list[dict[str, Any]] = []
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
    }

    current_step: dict[str, Any] | None = None
    step_id = 0

    for ev in events:
        etype = ev.get("type")
        if etype == "run_started":
            step_id += 1
            steps.append(
                {
                    "step_id": step_id,
                    "source": "user",
                    "message": ev.get("prompt", ""),
                }
            )
        elif etype == "turn_started":
            step_id += 1
            current_step = {
                "step_id": step_id,
                "source": "agent",
                "model_name": model_name,
                "message": "",
                "reasoning_content": "",
                "tool_calls": [],
                "observation": {"results": []},
                "metrics": {},
            }
            steps.append(current_step)
        elif etype == "assistant_message" and current_step is not None:
            if ev.get("text"):
                current_step["message"] += ev["text"]
            if ev.get("thinking"):
                current_step["reasoning_content"] += ev["thinking"]
        elif etype == "tool_call_started" and current_step is not None:
            current_step["tool_calls"].append(
                {
                    "tool_call_id": ev.get("id", ""),
                    "function_name": ev.get("name", ""),
                    "arguments": ev.get("input", {}),
                }
            )
        elif etype == "tool_call_finished" and current_step is not None:
            current_step["observation"]["results"].append(
                {
                    "source_call_id": ev.get("id", ""),
                    "content": ev.get("output", ""),
                    "is_error": bool(ev.get("is_error", False)),
                    "duration_ms": ev.get("duration_ms", 0),
                }
            )
        elif etype == "turn_completed" and current_step is not None:
            usage = ev.get("usage") or {}
            p = int(usage.get("input_tokens", 0))
            c = int(usage.get("output_tokens", 0))
            cr = int(usage.get("cache_read_tokens", 0))
            cw = int(usage.get("cache_write_tokens", 0))
            current_step["metrics"] = {
                "prompt_tokens": p,
                "completion_tokens": c,
                "cached_tokens": cr,
                "cache_creation_tokens": cw,
            }
            totals["input_tokens"] += p
            totals["output_tokens"] += c
            totals["cache_read_tokens"] += cr
            totals["cache_creation_tokens"] += cw

    # Strip empty optional fields to keep ATIF clean.
    for st in steps:
        if st.get("source") == "agent":
            if not st.get("reasoning_content"):
                st.pop("reasoning_content", None)
            if not st.get("tool_calls"):
                st.pop("tool_calls", None)
            if not st.get("observation", {}).get("results"):
                st.pop("observation", None)

    atif = {
        "schema_version": "ATIF-v1.2",
        "agent": {
            "name": "mot",
            "version": "local",
            "model_name": model_name,
        },
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": totals["input_tokens"],
            "total_completion_tokens": totals["output_tokens"],
            "total_cached_tokens": totals["cache_read_tokens"],
        },
    }
    return atif, totals
