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

import shlex

from harbor.agents.installed.opencode import OpenCode, OpenCodeOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from ccbench.agents.terminal_tools import MERGE_TOOL_CONFIG, TOOL_ENV, TOOL_INSTALL, TOOL_STATS
from ccbench.config import HARNESSES, MAX_OUTPUT_TOKENS, MODELS

OPENCODE_VERSION = HARNESSES["opencode"].version

TOOL_STATS_FILE = "ccbench-tool-stats.txt"  # in the agent log dir (mounted on the host)

# State of the repository in the task's working directory (empty outside a git repo):
# HEAD, working-tree and index changes, and untracked and ignored files.
REPO_STATE = ('{{ git rev-parse HEAD 2>/dev/null || true; git status --porcelain --ignored '
              '--untracked-files=all 2>/dev/null || true; }} > {out}')

XDG_CONFIG_LINK = (
    'mkdir -p "$HOME/.config/opencode"; X="${XDG_CONFIG_HOME:-$HOME/.config}"; '
    'if [ "$(cd "$X" 2>/dev/null && pwd -P)" != "$(cd "$HOME/.config" && pwd -P)" ]; then '
    'mkdir -p "$X"; '
    # OpenCode's own install check (`opencode --version`) already created it: merge
    # its contents (no clobbering) before replacing it with the link
    'if [ -d "$X/opencode" ] && [ ! -L "$X/opencode" ]; then '
    'cp -an "$X/opencode/." "$HOME/.config/opencode/" && rm -rf "$X/opencode"; fi; '
    'ln -sfn "$HOME/.config/opencode" "$X/opencode"; fi'
)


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
        # Harbor's install always re-downloads the nvm installer, so every trial would
        # need the internet just to start. When the image already has exactly the pinned
        # OpenCode (prebaked by ccbench.run.prebake with Harbor's own steps), that step
        # is skipped; otherwise Harbor installs as usual.
        try:
            await self.exec_as_agent(environment, command=(
                '[ -s "$HOME/.nvm/nvm.sh" ] && . "$HOME/.nvm/nvm.sh" >/dev/null 2>&1; '
                f'[ "$(opencode --version 2>/dev/null)" = "{OPENCODE_VERSION}" ]'))
            prebaked = True
        except Exception:  # noqa: BLE001 - not prebaked (or a different version)
            prebaked = False
        if prebaked:
            await self.ensure_system_dependencies(
                environment, ("curl", "bash", "coreutils", "nodejs", "npm"))
        else:
            await super().install(environment)
        # Harbor writes ~/.config/opencode, but OpenCode reads $XDG_CONFIG_HOME/opencode;
        # some task images (SWE-rebench) set XDG_CONFIG_HOME elsewhere. Point that
        # location at the same directory rather than changing the agent's environment.
        await self.exec_as_agent(environment, command=XDG_CONFIG_LINK)
        if self._terminal_tool:
            script = TOOL_INSTALL[self._terminal_tool]
            # Guard: the tool install must not change the task's repository (it would alter
            # what the agent reads and what is graded). A change fails the install, so the
            # trial is invalid and retried rather than recorded.
            await self.exec_as_agent(environment, command=REPO_STATE.format(out="/tmp/ccbench-repo-before"))
            await self.exec_as_agent(
                environment,
                command="[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; " + script,
            )
            await self.exec_as_agent(environment, command=(
                REPO_STATE.format(out="/tmp/ccbench-repo-after")
                + "; cmp -s /tmp/ccbench-repo-before /tmp/ccbench-repo-after || "
                "{ echo 'ccbench: terminal-tool install modified the task repository:' >&2; "
                "diff /tmp/ccbench-repo-before /tmp/ccbench-repo-after >&2; exit 1; }"))

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        try:
            await super().run(instruction, environment, context)
        finally:  # also after a timeout: record what the terminal tool handled
            cmd = TOOL_STATS.get(self._terminal_tool or "")
            if cmd:
                out = shlex.quote(f"{self.environment_logs_dir.as_posix()}/{TOOL_STATS_FILE}")
                # the tools write their records under the XDG dirs Harbor gives OpenCode
                # (OpenCode.run); read them back with the same values
                xdg = self.environment_logs_dir / "opencode"
                env = {"XDG_DATA_HOME": (xdg / "xdg-data").as_posix(),
                       "XDG_STATE_HOME": (xdg / "xdg-state").as_posix(),
                       **TOOL_ENV.get(self._terminal_tool or "", {})}
                try:
                    await self.exec_as_agent(
                        environment, timeout_sec=60, env=env,
                        command=f'[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; export NO_COLOR=1; '
                                f'{{ {cmd}; }} > {out} 2>&1 || true')
                except Exception:  # noqa: BLE001 - a missing record must not fail the trial
                    pass

    def _build_register_config_command(self) -> str | None:
        cmd = super()._build_register_config_command()
        if self._terminal_tool and cmd:
            cmd = f"{cmd} && {MERGE_TOOL_CONFIG}"
        return cmd
