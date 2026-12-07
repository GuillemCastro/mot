"""Harbor BaseInstalledAgent adapter for Agy (`agy`)."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mot_bench_agents.base import build_env_prefix, strip_provider_prefix


class AgyAgent(BaseAgent):
    """Runs Agy headlessly inside a Harbor container."""

    @staticmethod
    def name() -> str:
        return "agy"

    def version(self) -> str | None:
        return "local"

    async def setup(self, environment: BaseEnvironment) -> None:
        bin_override = os.environ.get("MOT_BENCH_TARGET_BIN", "")
        if bin_override and Path(bin_override).is_file():
            await environment.upload_file(Path(bin_override).resolve(), "/usr/local/bin/agy")
            await environment.exec("chmod +x /usr/local/bin/agy && mkdir -p /logs/agent")
        else:
            install_cmd = os.environ.get(
                "MOT_BENCH_AGY_INSTALL",
                "command -v agy >/dev/null 2>&1",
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
            f"{env_prefix} agy "
            f"-p {shlex.quote(instruction)} "
            f"--model {shlex.quote(model)}"
        )
        res = await environment.exec(cmd)
        if res.return_code != 0:
            raise RuntimeError(
                f"agy exited with code {res.return_code}: {(res.stderr or res.stdout or '')[:500]}"
            )

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Token/cost telemetry is captured losslessly by mot-bench's recording proxy.
        return
