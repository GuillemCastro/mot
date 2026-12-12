"""Harbor BaseInstalledAgent adapter for Pi (`pi` coding agent)."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mot_bench_agents.base import build_env_prefix, strip_provider_prefix

PI_AGENT_DIR = "/tmp/mot-bench-pi-agent"


class PiAgent(BaseAgent):
    """Runs Pi headlessly inside a Harbor container."""

    @staticmethod
    def name() -> str:
        return "pi"

    def version(self) -> str | None:
        return "latest"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec(
            f"mkdir -p /logs/agent {shlex.quote(PI_AGENT_DIR)} && "
            "(command -v pi >/dev/null 2>&1 || npm install -g @mariozechner/pi-coding-agent)"
        )
        proxy_url = os.environ.get("MOT_BENCH_PROXY_URL", "")
        if proxy_url:
            models_cfg = json.dumps(
                {"providers": {"anthropic": {"baseUrl": proxy_url}}}
            )
            await environment.exec(
                f"printf '%s' {shlex.quote(models_cfg)} > {shlex.quote(PI_AGENT_DIR + '/models.json')}"
            )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = strip_provider_prefix(self.model_name)
        env_prefix = build_env_prefix()
        cmd = (
            f"{env_prefix} "
            f"PI_CODING_AGENT_DIR={shlex.quote(PI_AGENT_DIR)} "
            f"PI_OFFLINE=1 "
            f"pi "
            f"-p {shlex.quote(instruction)} "
            f"--provider anthropic "
            f"--model {shlex.quote(model)} "
            f"--no-session"
        )
        res = await environment.exec(cmd)
        if res.return_code != 0:
            raise RuntimeError(
                f"pi exited with code {res.return_code}: {(res.stderr or res.stdout or '')[:500]}"
            )

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Token/cost telemetry is captured losslessly by mot-bench's recording proxy.
        return
