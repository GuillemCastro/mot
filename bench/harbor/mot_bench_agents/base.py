"""Shared helpers for mot-bench Harbor BaseInstalledAgent adapters."""

from __future__ import annotations

import os
import shlex


def strip_provider_prefix(model_name: str | None) -> str:
    """Turn `anthropic/claude-sonnet-4-5-20250929` into `claude-sonnet-4-5-20250929`."""
    raw = model_name or os.environ.get("MOT_BENCH_MODEL", "claude-sonnet-4-5-20250929")
    if "/" in raw:
        return raw.split("/", 1)[1]
    return raw


def build_env_prefix() -> str:
    """Export Anthropic credentials (API key or OAuth) and optional proxy URL for container commands."""
    parts: list[str] = []
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    oauth_token = os.environ.get("ANTHROPIC_OAUTH_TOKEN", "") or os.environ.get(
        "CLAUDE_CODE_OAUTH_TOKEN", ""
    )
    if api_key:
        parts.append(f"ANTHROPIC_API_KEY={shlex.quote(api_key)}")
    if oauth_token:
        parts.append(f"ANTHROPIC_OAUTH_TOKEN={shlex.quote(oauth_token)}")
        parts.append(f"CLAUDE_CODE_OAUTH_TOKEN={shlex.quote(oauth_token)}")
    proxy_url = os.environ.get("MOT_BENCH_PROXY_URL", "")
    if proxy_url:
        parts.append(f"ANTHROPIC_BASE_URL={shlex.quote(proxy_url)}")
    # Isolate XDG dirs inside the container so no leftover dot-configs pollute runs.
    parts.append("XDG_CONFIG_HOME=/tmp/mot-bench-config")
    parts.append("XDG_DATA_HOME=/tmp/mot-bench-data")
    return " ".join(parts)
