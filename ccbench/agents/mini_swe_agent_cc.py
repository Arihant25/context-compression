"""Harbor agent: stock mini-swe-agent (v2, tool-calling ``mini`` config) via the proxy.

Usage (built by ccbench.run.orchestrate):
  harbor run ... --agent-import-path ccbench.agents.mini_swe_agent_cc:MiniSweAgentCC \
      -m openai/<model_key> --ak trial_id=<id> --ak proxy_base=http://host.docker.internal:19000

The packaged ``mini`` config is used unchanged except for the run limits:
step_limit = MAX_TURNS (the paper's turn cap; mini-swe-agent exits cleanly
when it is reached) and cost_limit disabled (local model, no prices). Sampling
and thinking settings are enforced by the proxy, as for OpenCode.
"""

from __future__ import annotations

from harbor.agents.installed.mini_swe_agent import MiniSweAgent, MiniSweAgentOptions

from ccbench.config import MAX_TURNS, MODELS


class MiniSweAgentCCOptions(MiniSweAgentOptions):
    """Declared so Harbor's CLI preflight accepts the ccbench --ak options."""

    trial_id: str | None = None  # required by __init__, which consumes it
    proxy_base: str | None = None


class MiniSweAgentCC(MiniSweAgent):
    options_model = MiniSweAgentCCOptions

    def __init__(self, *args, trial_id: str, proxy_base: str, **kwargs):
        model_name = kwargs.get("model_name") or ""
        provider, _, model_key = model_name.partition("/")
        if provider != "openai" or model_key not in MODELS:
            raise ValueError(f"model must be openai/<one of {list(MODELS)}>, got {model_name!r}")
        url = f"{proxy_base.rstrip('/')}/t/{trial_id}/v1"
        kwargs["extra_env"] = {**(kwargs.get("extra_env") or {}),
                               "OPENAI_BASE_URL": url, "OPENAI_API_BASE": url,
                               # LiteLLM's openai provider reads OPENAI_API_KEY, not MSWEA_API_KEY
                               "MSWEA_API_KEY": "ccbench", "OPENAI_API_KEY": "ccbench"}
        kwargs["config"] = {"agent": {"step_limit": MAX_TURNS, "cost_limit": 0}}
        super().__init__(*args, **kwargs)
