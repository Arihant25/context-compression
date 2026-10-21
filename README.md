# Replication package: Context Compression for Sustainable LLM Coding Agents

This repository contains the experiment harness for the paper *Leveraging Context Compression for Sustainable LLM Coding Agents: An Empirical Study*.

The paper measures how context-compression methods change the **energy use** and **task resolution rate** of LLM coding agents across full agent trajectories. The cost of running each compressor is counted separately from the cost of the model's own inference.

## What is tested

| Factor | Levels |
|---|---|
| Agent harness | OpenCode 1.19.2, mini-swe-agent 2.4.6 |
| Context-compression method | Baseline (no compression), SWE-Pruner, LongCodeZip, TACO, Trajectory Reduction (AgentDiet), Observation Masking |
| Terminal-output tool (RQ5, OpenCode only, baseline method only) | rtk, LeanCTX, TokenJuice, lowfat, ztk, tokf, Pare |
| Target model (NVFP4, vLLM 0.27.1) | Qwen3.6 35B-A3B, Gemma 4 26B-A4B |
| Benchmark | Terminal-Bench 2.1; SWE-rebench, tasks created June 2026 (20 tasks each, stratified, seed fixed in `tasks.json`) |

RQ5 is OpenCode-only because the terminal-output tools ship plugins for OpenCode, not for mini-swe-agent.

SWE-rebench tasks come from the Harbor package of the July 2026 SWE-rebench leaderboard snapshot. `scripts/fetch_benchmarks.sh` keeps the 42 tasks (31 repositories) whose pull request was created in June 2026, after both models were released, and checks their content digest. The sample is stratified by language and spread across repositories. Each task keeps the package's own settings (1 CPU, 4 GB, network on, 3000 s verifier). Differences from the SWE-rebench leaderboard protocol, all by design: 2× the agent time limit (as for Terminal-Bench), a 256K context instead of 128K, thinking off, 3 runs instead of 5, and our two harnesses instead of its ReAct scaffold. The leaderboard's task rules (no test edits, no interactive commands, no questions) are appended verbatim to every SWE-rebench instruction (`SWE_REBENCH_RULES` in `ccbench/config.py`). Like the leaderboard, which publishes no turn limit, we impose none. Task containers keep network access, and each task's fix is public, so a pre-declared screen invalidates any trial in which a tool call the agent issued references the task's upstream repository or pull request.

Each trial is one complete agent trajectory on one task. For every trial the harness records:

- GPU energy for the **compression** phase and the **inference** phase, both gross and net of idle power;
- the energy of TACO's rule generation, logged on its own for the break-even analysis;
- host CPU energy per phase, where RAPL is readable;
- wall-clock time per phase, time to first token, and the number of turns;
- input tokens before and after compression, output tokens, and the compression ratio;
- the benchmark's execution-based pass/fail result.

The full design is 4,560 trials, all with 3 repetitions on 40 tasks:

- **OpenCode:** 13 conditions (6 methods + 7 tools) × 2 models.
- **mini-swe-agent:** 6 methods × 2 models.

## How it works

```
agent host (x86-64, Docker)                          GPU host (DGX Spark)
 Harbor ─► task container ─ agent ──► ccbench proxy ──────────► vLLM (target model)
           (OpenCode or mini-swe-agent)  │ compress each turn ─► aux service (SWE-Pruner, LongCodeZip)
                                         ├ phase timestamps     Zeus PowerMonitor (GPU power, 10 Hz)
                                         └ Zeus CPU windows (RAPL)
 after each trial: Zeus integrates GPU power over the logged phase intervals ───┘
```

- **`ccbench/proxy`** is an OpenAI-compatible proxy between the agent and vLLM. Both harnesses re-send the full history every turn, so the proxy can apply any compression method without patching the agent. It also enforces the settings held constant across conditions: thinking disabled, and each model's published sampling parameters. It serialises a trial's requests and timestamps every phase.
- **`ccbench/proxy/methods`** has one module per method:
  - TACO's upstream code is vendored under `ccbench/methods_vendor/taco` (Apache-2.0) with two portability fixes listed in its `MODIFICATIONS.md`; behaviour on Linux is unchanged.
  - AgentDiet uses the prompt and defaults from its official artifact.
  - SWE-Pruner and LongCodeZip run their released models in `ccbench/aux_service`.
- **`ccbench/agents`** contains the Harbor agents that run stock OpenCode and stock mini-swe-agent against the proxy, plus install recipes for the seven terminal-output tools.
- **`ccbench/energy`** holds the energy code. All measurement uses [Zeus](https://ml.energy/zeus): a PowerMonitor and per-trial energy-counter windows on the GPU host (`zeus_service.py`), and RAPL windows on the agent host (`cpu.py`). The same module turns phase logs into per-trial energy.
- **`ccbench/run`** handles task sampling, prebaking and the resumable orchestrator. **`ccbench/analysis`** projects total runtime from a pilot run.
  - Prebaking (`prebake.py`) installs both agent toolchains into each task image once, using the same steps Harbor runs inside every fresh container, so trials don't spend their setup time downloading the agents. When a trial's image already has the pinned OpenCode, `OpenCodeCC` skips Harbor's reinstall step, which would otherwise download the nvm installer on every trial (so a network blip could fail the setup).

## Requirements

- **GPU host:** an NVIDIA GPU with Docker, the NVIDIA container toolkit and Python 3, reachable over SSH (`CCBENCH_SPARK_SSH`, default `dgx-spark`).
  - The Hugging Face cache must contain `nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Gemma-4-26B-A4B-NVFP4`, `ayanami-kitasan/code-pruner`, `Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4`, and `Qwen/Qwen2.5-Coder-0.5B-Instruct`.
  - vLLM 0.27.1 runs from `~/ccbench/vllm-venv`, LongCodeZip (GPTQ scorer) from `~/ccbench/aux-venv` and SWE-Pruner from `~/ccbench/pruner-venv`; they need different transformers versions. `scripts/spark/*-requirements.txt` list their exact versions.
- **Agent host:** Linux x86-64 with Docker and [uv](https://docs.astral.sh/uv/). CPU energy needs readable RAPL counters. The harness also runs on Windows (Zeus reads CPU energy through Windows' Energy Meter Interface) or macOS (no CPU energy) with Docker Desktop; the paper's CPU figures come from a Linux host.

## How to run

```bash
uv sync --group dev
uv run pytest                                         # unit + proxy tests (no GPU needed)

bash scripts/fetch_benchmarks.sh                       # both benchmarks at their pinned versions
uv run python -m ccbench.run.sample_tasks              # optional: re-draw the sample (tasks.json is committed)
uv run python -m ccbench.run.prebake pilot             # optional: prebake agent toolchains (run also does it)

uv run python -m ccbench.run.orchestrate setup                      # push code, start Zeus service, open tunnel
uv run python -m ccbench.run.orchestrate run --plan pilot           # 1 task/benchmark, every condition, 1 rep
uv run python -m ccbench.analysis.estimate runs/pilot               # projected full-run time
uv run python -m ccbench.run.orchestrate run --plan main            # the full experiment
```

Trials affected by a harness defect found after the fact are re-run with `orchestrate invalidate --run-name <run> --reason "..." <trial ids>`, which logs the reason in `events.jsonl`.

`run` runs one trial at a time and is resumable: re-running it skips any trial that already has a `result.json`.

- Invalid trials are retried rather than recorded (at most twice): the environment, agent install or verifier failed (including a verifier timeout or no reward), the agent never reached the model, or the leakage screen fired. A transient connection failure on a model call is resent by the proxy for up to 10 minutes without the agent noticing (the failed attempts are a separate `retry` energy phase); only a longer outage or a 15-minute stall makes the trial invalid, and that is retried without counting as an attempt. Trials left without a valid result are logged as `trial_abandoned`. After 3 abandoned trials in a row the run halts (`run_halted`), since that signals a systemic fault such as Docker; re-running retries every abandoned trial. Unused trial networks (`*__env_default`) left by interrupted Harbor runs are removed before each trial.
- Agent timeouts, context overflow and agent crashes are recorded as censored; context overflow seen by the proxy takes precedence over Harbor's error class.
- Narrow a run with `--harnesses`, `--models`, `--benchmarks`, `--conditions` (e.g. `baseline taco tool-rtk`), `--reps`, `--limit`, or `--dry-run`.

## Outputs

`runs/<run-name>/trials/<harness>__<model>__<benchmark>__<task>__<condition>__r<rep>/` contains:

| File | Contents |
|---|---|
| `result.json` | All dependent variables for the trial, reward, and censoring status |
| `proxy.jsonl` | One record per model call: phase timestamps, token usage, compressor sub-calls, CPU energy |
| `gpu_power.json` | Raw Zeus GPU power timeline for the trial |
| `proxy_summary.json` | Method-level statistics (e.g. rules spawned, steps reduced) |
| `harbor/.../agent/ccbench-tool-stats.txt` | RQ5 only: the terminal tool's own usage record, read after the agent finishes; `result.json` → `tool_activation` has the commands it handled (TokenJuice: outputs compacted) and the MCP calls (Pare) |
| `harbor/` | Harbor's job directory: agent logs, trajectory, verifier output |

## Fixed parameters

All held-constant settings are in `ccbench/config.py`:

- 2× each task's agent timeout, and no turn limit (mini-swe-agent's step limit is disabled; OpenCode has none);
- 30 s cooldown between trials (idle power is measured over its last 10 s);
- vLLM prefix cache reset before every trial;
- 16K max output tokens and a 256K context window;
- per-method hyperparameters taken from each method's paper or artifact defaults.

In OpenCode, its own auto-compaction and tool-output pruning are disabled, as are subagents and web tools. Where a task image sets `XDG_CONFIG_HOME` (SWE-rebench), `$XDG_CONFIG_HOME/opencode` is linked to the config Harbor writes; otherwise OpenCode would silently ignore it. mini-swe-agent runs its packaged tool-calling config with only `step_limit` and `cost_limit` disabled.

## Notes on method ports

- **Thinking off, everywhere:** Gemma 4 is served with Google's chat template plus one patch (`scripts/spark/gemma4_chat_template.jinja`). The stock template disables thinking only at the start of a model turn, so the model reasoned after every tool response. Qwen3.6's stock template already disables thinking on every turn.

- **TACO** compresses terminal output, so it is applied to `bash` results. Its agent-side feedback channel is kept: every tool gets an optional `compression_feedback` argument, and the system prompt gets the note from TACO's Terminus template (wording adapted to tool calls). The value is passed to TACO's complaint detector as upstream does. Rule pools are shared across the trials of one (harness, model, benchmark), and only valid trials write back to them.
- **Trajectory Reduction** uses the AgentDiet artifact's prompt with the target model as its reflection LLM, at temperature 0, and drops any truncated reduction. As in the artifact, a reduced step is replaced by one assistant message carrying the reduced text.
- **SWE-Pruner** uses the integration its authors released for each agent type: the mini-swe-agent integration (system-prompt guidance, output labels) for mini-swe-agent, and the OpenHands tool-calling integration (bash-description guidance, output labels) for OpenCode. Both add the `context_focus_question` argument to `bash` (and OpenCode's `read`); it is stripped before the tool runs and shown to the model in later turns.
- **Envelope handling:** mini-swe-agent wraps command output in JSON. Line-based compressors see the raw output, and their result is put back in the same envelope.
- **LeanCTX** uses its documented container route (`BASH_ENV` → its `env.sh`), with alias expansion, `LEAN_CTX_AGENT=1` and compress mode; its default track mode only records statistics. **TokenJuice**'s OpenCode plugin gets a one-line Bun compatibility patch: its statistics writer calls `.catch` on `Dir.close()`, which returns no promise under Bun (OpenCode's runtime), turning every bash result into a tool error. The patch is pinned to 0.8.5 and the install fails if the code differs; compaction is unchanged.
- **Install hygiene:** every tool is installed from `$HOME`, not the task's working directory: LeanCTX's setup otherwise writes `AGENTS.md` edits and `LEAN-CTX.md` into the repository under test. Each trial checks that the install left the repository unchanged (HEAD, working tree, untracked and ignored files) and is invalid otherwise.
- **ztk** has no OpenCode integration, so a minimal bridge plugin calls ztk's own rewrite hook. **lowfat** and **tokf** fall back to `cargo install` on images with glibc older than 2.39.
