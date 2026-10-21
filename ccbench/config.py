"""Single source of truth for the experimental design (paper §Study Design).

Everything that the paper says is "held constant" lives here, so a trial's
behaviour is fully determined by (model, benchmark, task, condition, rep).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("CCBENCH_RUNS_DIR", ROOT / "runs"))

# --------------------------------------------------------------------------
# Hosts
# --------------------------------------------------------------------------
SPARK_SSH = os.environ.get("CCBENCH_SPARK_SSH", "dgx-spark")
# The proxy reaches the Spark through SSH tunnels (see scripts/tunnels.sh) so
# the same URLs work from any agent host regardless of campus firewalls.
VLLM_URL = os.environ.get("CCBENCH_VLLM_URL", "http://127.0.0.1:18000")
AUX_URL = os.environ.get("CCBENCH_AUX_URL", "http://127.0.0.1:18100")  # LongCodeZip (aux-venv)
# SWE-Pruner needs transformers 4.57 while LongCodeZip's GPTQ path needs 5.x: separate service
PRUNER_URL = os.environ.get("CCBENCH_PRUNER_URL", "http://127.0.0.1:18101")
ZEUS_URL = os.environ.get("CCBENCH_ZEUS_URL", "http://127.0.0.1:18200")  # Zeus energy service
PROXY_PORT = int(os.environ.get("CCBENCH_PROXY_PORT", "19000"))
# How task containers reach the proxy on the agent host.
PROXY_HOST_FROM_CONTAINER = os.environ.get(
    "CCBENCH_PROXY_HOST_FROM_CONTAINER", "host.docker.internal"
)


# --------------------------------------------------------------------------
# Target models (served one at a time by vLLM on the Spark, NVFP4 4-bit)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    key: str  # short id used in trial ids and as the served model name
    hf_id: str
    vllm_args: tuple[str, ...]
    # Published non-thinking sampling settings; applied by the proxy to every
    # target-model call so OpenCode's own defaults cannot leak in.
    sampling: dict = field(default_factory=dict)
    # Extra request fields that disable chain-of-thought.
    no_think: dict = field(default_factory=dict)
    max_model_len: int = 262144


MODELS: dict[str, ModelSpec] = {
    "qwen36-35b-a3b": ModelSpec(
        key="qwen36-35b-a3b",
        hf_id="nvidia/Qwen3.6-35B-A3B-NVFP4",
        vllm_args=(
            # Qwen3.6 model card (vLLM, tool call): qwen3 reasoning parser, qwen3_coder tool
            # parser, --language-model-only for text-only use; FP8 KV cache as in NVIDIA's
            # DGX Spark recipe for this checkpoint (its speculative MTP decoding is left out:
            # not used for the other model either)
            "--reasoning-parser", "qwen3",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            "--language-model-only",
            "--kv-cache-dtype", "fp8", "--trust-remote-code",
            "--enable-prompt-tokens-details",  # cached (prefix-hit) prompt tokens in usage
        ),
        # Qwen3.6-35B-A3B model card, "Instruct (or non-thinking) mode".
        sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                  "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
        no_think={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "gemma4-26b-a4b": ModelSpec(
        key="gemma4-26b-a4b",
        hf_id="nvidia/Gemma-4-26B-A4B-NVFP4",
        vllm_args=(
            "--reasoning-parser", "gemma4",
            "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
            # text-only agents: do not reserve vision-encoder memory
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
            "--enable-prompt-tokens-details",  # cached (prefix-hit) prompt tokens in usage
            # Google's template (2026-07-15) + patch keeping thinking off after tool
            # responses; path relative to the Spark home (vllm_serve.sh runs from $HOME)
            "--chat-template", "ccbench/repo/scripts/spark/gemma4_chat_template.jinja",
        ),
        # Gemma 4 model card recommended sampling.
        sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        # Thinking is off unless enable_thinking=true; pass it explicitly anyway.
        no_think={"chat_template_kwargs": {"enable_thinking": False}},
    ),
}

VLLM_GPU_MEM_UTIL = 0.45  # GB10 memory is shared with the CPU: leave room for aux models, JIT, OS

# --------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------
COMPRESSION_METHODS = (
    "baseline",
    "swe_pruner",
    "longcodezip",
    "taco",
    "trajectory_reduction",
    "obs_masking",
)
TERMINAL_TOOLS = ("rtk", "leanctx", "tokenjuice", "lowfat", "ztk", "tokf", "pare")


@dataclass(frozen=True)
class HarnessSpec:
    key: str
    agent_import_path: str
    model_provider: str  # Harbor model name is "<provider>/<model key>"
    version: str
    supports_terminal_tools: bool  # RQ5 tools ship OpenCode integrations only


HARNESSES: dict[str, HarnessSpec] = {
    "opencode": HarnessSpec("opencode", "ccbench.agents.opencode_cc:OpenCodeCC", "ccbench",
                            os.environ.get("CCBENCH_OPENCODE_VERSION", "1.19.2"), True),
    "mswea": HarnessSpec("mswea", "ccbench.agents.mini_swe_agent_cc:MiniSweAgentCC", "openai",
                         os.environ.get("CCBENCH_MSWEA_VERSION", "2.4.6"), False),
}


@dataclass(frozen=True)
class Condition:
    method: str  # one of COMPRESSION_METHODS
    terminal_tool: str | None = None  # RQ5: only crossed with baseline

    @property
    def key(self) -> str:
        return self.method if not self.terminal_tool else f"tool-{self.terminal_tool}"


def all_conditions(harness: str = "opencode") -> list[Condition]:
    conds = [Condition(m) for m in COMPRESSION_METHODS]
    if HARNESSES[harness].supports_terminal_tools:
        conds += [Condition("baseline", t) for t in TERMINAL_TOOLS]
    return conds


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchmarkSpec:
    key: str
    source: str  # where the tasks come from (git repo, or Harbor registry dataset)
    pin: str  # git commit, or sha256 content digest of the selected task directories
    strata_field: str  # task metadata key used for stratification
    local_tasks_dir: str  # relative to third_party/
    cluster_field: str | None = None  # spread draws across this field within a stratum
    window: tuple[str, str] | None = None  # task creation window [from, to) UTC
    instruction_suffix: str = ""  # appended to every task's instruction.md

    def task_dir(self, task: str) -> Path:
        return ROOT / "third_party" / self.local_tasks_dir / task


# The SWE-rebench leaderboard's task rules, verbatim from its system prompt (Badertdinov
# et al., App. I); its submit command is scaffold-specific and left out. Both harnesses
# receive them, so the comparison between conditions is unaffected.
SWE_REBENCH_RULES = """

## Rules

- UNDER NO CIRCUMSTANCES should you modify existing tests or add new tests to the repository. If existing tests break because they need to be updated to reflect the changes you made, just ignore it. Evaluation system will not take it into account.
- Note that the environment does NOT support interactive session commands that expect user input (e.g. vim).
- Do not ask any questions to the environment, it's an automated system that can only execute your commands.
"""

# Tasks run from pinned local copies: scripts/fetch_benchmarks.sh
BENCHMARKS: dict[str, BenchmarkSpec] = {
    "tb21": BenchmarkSpec(
        key="tb21",
        source="https://github.com/harbor-framework/terminal-bench-2-1",
        pin="7131e4375048a0e408a8fb404b5f499d726b695b",
        strata_field="category",
        local_tasks_dir="terminal-bench-2-1/tasks",
    ),
    # SWE-rebench leaderboard tasks created after both models' release (contamination
    # control): 42 tasks from 31 repositories, from the July 2026 snapshot.
    "swerebench": BenchmarkSpec(
        key="swerebench",
        source="ibragim-badertdinov/swe-rebench-07-2026@2026-07",
        pin="e1a7f4892cf38cd3549797d1a5c403cbaaae5967c0d6f9ee334cc202f4d03d42",
        strata_field="language",
        cluster_field="repo",
        local_tasks_dir="swe-rebench-2026-06",
        window=("2026-06-01", "2026-07-01"),
        instruction_suffix=SWE_REBENCH_RULES,
    ),
}

TASKS_PER_BENCHMARK = 20
PILOT_TASKS_PER_BENCHMARK = 1
REPLICATIONS = 3
SAMPLING_SEED = 20261016

# --------------------------------------------------------------------------
# Trial caps and procedure
# --------------------------------------------------------------------------
AGENT_TIMEOUT_MULTIPLIER = 2.0
# Agent install (Node+OpenCode / uv+mini-swe-agent) happens inside each task container
# before the measured window; Harbor's 360 s default is too short on slow links.
AGENT_SETUP_TIMEOUT_MULTIPLIER = 5.0
COOLDOWN_S = 30
MAX_OUTPUT_TOKENS = 16384
# A model call that yields nothing for this long is a stalled server, not a slow one
# (a full 256K-token prefill takes minutes on the Spark): the proxy aborts it as a
# transport error, so the trial is invalid and retried instead of idling to its time limit.
UPSTREAM_STALL_S = 900
# Transient link failures (connection refused/reset, server disconnected) are retried by
# the proxy for up to this long, invisibly to the agent: the response is only returned
# once complete, so resending the identical request is safe. Retried time is its own
# phase (not inference). Invalidating such trials instead would bias the sample towards
# short trajectories, which are exposed to fewer link failures.
UPSTREAM_RETRY_S = 600

# --------------------------------------------------------------------------
# Method hyper-parameters (each from the method's paper/artifact defaults)
# --------------------------------------------------------------------------
OBS_MASKING = {"window": 10}  # last M observations (tool results); paper's SWE-agent setting
TRAJECTORY_REDUCTION = {  # AgentDiet artifact defaults (traj_analyzer.py)
    "ctx_before": 1, "ctx_after": 2, "threshold_tokens": 500,
    "min_saving_tokens": 400, "max_keep_ratio": 0.8,
}
SWE_PRUNER = {"threshold": 0.5, "tools": ("bash", "read")}
LONGCODEZIP = {  # paper's code-completion setting (Sec. V): budget B, R_fine, beta
    "budget_tokens": 2048,  # compress only code longer than B, to rate = B / n
    "fine_ratio": 0.8,
    "importance_beta": 0.5,
    "use_knapsack": True,
    "query_tokens": 256,  # query = task statement, kept short like the paper's queries
    "scorer": "Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4",  # LongCodeZip default
}
TACO = {"uncovered_threshold": 3000, "task_category": "general"}
