"""Harbor agent: stock OpenCode pointed at the ccbench proxy (+ optional RQ5 tool).

Usage (built by ccbench.run.orchestrate):
  harbor run ... --agent-import-path ccbench.agents.opencode_cc:OpenCodeCC \
      -m ccbench/<model_key> --ak trial_id=<id> --ak proxy_base=http://host.docker.internal:19000 \
      [--ak terminal_tool=rtk]

Held constant across all conditions (paper §Benchmarks): same OpenCode
version, same config. OpenCode's own context management (auto-compaction and
tool-output pruning) is disabled in every condition so that the only context
intervention is the treatment under test.
"""

from __future__ import annotations

from typing import Any

from harbor.agents.installed.opencode import OpenCode, OpenCodeOptions
from harbor.environments.base import BaseEnvironment

from ccbench.agents.terminal_tools import MERGE_TOOL_CONFIG, TOOL_ENV, TOOL_INSTALL
from ccbench.config import MAX_OUTPUT_TOKENS, MODELS


class OpenCodeCCOptions(OpenCodeOptions):
    """Declared so Harbor's CLI preflight accepts the ccbench --ak options."""

    trial_id: str | None = None  # required by __init__, which consumes it
    proxy_base: str | None = None
    terminal_tool: str | None = None


class OpenCodeCC(OpenCode):
    options_model = OpenCodeCCOptions

    def __init__(self, *args, trial_id: str, proxy_base: str,
                 terminal_tool: str | None = None,
                 opencode_config: dict[str, Any] | None = None, **kwargs):
        model_name = kwargs.get("model_name") or ""
        provider, _, model_key = model_name.partition("/")
        if provider != "ccbench" or model_key not in MODELS:
            raise ValueError(f"model must be ccbench/<one of {list(MODELS)}>, got {model_name!r}")
        spec = MODELS[model_key]
        self._terminal_tool = terminal_tool or None
        overlay: dict[str, Any] = {
            "$schema": "https://opencode.ai/config.json",
            "autoupdate": False,
            "share": "disabled",
            "compaction": {"auto": False, "prune": False},
            # Single-agent, offline trajectories in every condition: no subagents
            # (whose histories would interleave with the main one) and no web access.
            "tools": {"task": False, "webfetch": False, "websearch": False},
            "provider": {
                "ccbench": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "ccbench proxy",
                    # timeout off: the proxy answers only after generation completes,
                    # and a client-side abort+retry would duplicate inference energy.
                    "options": {"baseURL": f"{proxy_base.rstrip('/')}/t/{trial_id}/v1",
                                "apiKey": "ccbench", "timeout": False},
                    "models": {model_key: {
                        "name": model_key,
                        "tool_call": True,
                        "limit": {"context": spec.max_model_len, "output": MAX_OUTPUT_TOKENS},
                    }},
                }
            },
            "model": model_name,
            "small_model": model_name,
        }
        if self._terminal_tool:
            if self._terminal_tool not in TOOL_INSTALL:
                raise ValueError(f"unknown terminal tool {self._terminal_tool!r}")
            kwargs["extra_env"] = {**(kwargs.get("extra_env") or {}),
                                   **TOOL_ENV.get(self._terminal_tool, {})}
        if opencode_config:
            overlay = self._deep_merge(overlay, opencode_config)
        super().__init__(*args, opencode_config=overlay, **kwargs)

    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        if self._terminal_tool:
            script = TOOL_INSTALL[self._terminal_tool]
            await self.exec_as_agent(
                environment,
                command="[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; " + script,
            )

    def _build_register_config_command(self) -> str | None:
        cmd = super()._build_register_config_command()
        if self._terminal_tool and cmd:
            cmd = f"{cmd} && {MERGE_TOOL_CONFIG}"
        return cmd
