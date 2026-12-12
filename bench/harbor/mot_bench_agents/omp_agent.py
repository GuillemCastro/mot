"""Harbor BaseInstalledAgent adapter for Omp (`omp`)."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mot_bench_agents.base import build_env_prefix, strip_provider_prefix


class OmpAgent(BaseAgent):
    """Runs Omp headlessly inside a Harbor container."""

    @staticmethod
    def name() -> str:
        return "omp"

    def version(self) -> str | None:
        return "latest"

    async def setup(self, environment: BaseEnvironment) -> None:
        install_cmd = os.environ.get(
            "MOT_BENCH_OMP_INSTALL",
            "command -v omp >/dev/null 2>&1 || npm install -g @oh-my-pi/pi-coding-agent",
        )
        await environment.exec(f"mkdir -p /logs/agent && ({install_cmd})")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = strip_provider_prefix(self.model_name)
        env_prefix = build_env_prefix()
        cmd = (
            f"{env_prefix} omp "
            f"-p {shlex.quote(instruction)} "
            f"--model {shlex.quote(model)}"
        )
        res = await environment.exec(cmd)
        if res.return_code != 0:
            raise RuntimeError(
                f"omp exited with code {res.return_code}: {(res.stderr or res.stdout or '')[:500]}"
            )

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Token/cost telemetry is captured losslessly by mot-bench's recording proxy.
        return
