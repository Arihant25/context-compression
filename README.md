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
| Benchmark | Terminal-Bench 2.1, DeepSWE (20 tasks each, stratified, seed fixed in `tasks.json`) |

RQ5 is OpenCode-only because the terminal-output tools ship plugins for OpenCode, not for mini-swe-agent.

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

- **`ccbench/proxy`** is an OpenAI-compatible proxy between the agent and vLLM. Both harnesses re-send the full history every turn, so the proxy can apply any compression method without patching the agent. It also enforces the settings held constant across conditions: thinking disabled, each model's published sampling parameters, and the turn cap. It serialises a trial's requests and timestamps every phase.
- **`ccbench/proxy/methods`** has one module per method:
  - TACO's upstream code is vendored unmodified under `ccbench/methods_vendor/taco` (Apache-2.0).
  - AgentDiet uses the prompt and defaults from its official artifact.
  - SWE-Pruner and LongCodeZip run their released models in `ccbench/aux_service`.
- **`ccbench/agents`** contains the Harbor agents that run stock OpenCode and stock mini-swe-agent against the proxy, plus install recipes for the seven terminal-output tools.
- **`ccbench/energy`** holds the energy code. All measurement uses [Zeus](https://ml.energy/zeus): a PowerMonitor and per-trial energy-counter windows on the GPU host (`zeus_service.py`), and RAPL windows on the agent host (`cpu.py`). The same module turns phase logs into per-trial energy.
- **`ccbench/run`** handles task sampling, prebaking and the resumable orchestrator. **`ccbench/analysis`** projects total runtime from a pilot run.
  - Prebaking (`prebake.py`) installs both agent toolchains into each task image once, using the same steps Harbor runs inside every fresh container, so trials don't spend their setup time downloading the agents.

## Requirements

- **GPU host:** an NVIDIA GPU with Docker, the NVIDIA container toolkit and Python 3, reachable over SSH (`CCBENCH_SPARK_SSH`, default `dgx-spark`).
  - The Hugging Face cache must contain `nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Gemma-4-26B-A4B-NVFP4`, `ayanami-kitasan/code-pruner`, `Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4`, and `Qwen/Qwen2.5-Coder-0.5B-Instruct`.
  - vLLM 0.27.1 runs from `~/ccbench/vllm-venv`, LongCodeZip (GPTQ scorer) from `~/ccbench/aux-venv` and SWE-Pruner from `~/ccbench/pruner-venv`; they need different transformers versions. `scripts/spark/*-requirements.txt` list their exact versions.
- **Agent host:** Linux x86-64 with Docker and [uv](https://docs.astral.sh/uv/). CPU energy needs readable RAPL counters. The harness also runs on Windows or macOS with Docker Desktop, but without CPU energy.

## How to run

```bash
uv sync --group dev
uv run pytest                                         # unit + proxy tests (no GPU needed)

bash scripts/fetch_benchmarks.sh                       # both benchmarks at their pinned commits
uv run python -m ccbench.run.sample_tasks              # optional: re-draw the sample (tasks.json is committed)
uv run python -m ccbench.run.prebake pilot             # optional: prebake agent toolchains (run also does it)

uv run python -m ccbench.run.orchestrate setup                      # push code, start Zeus service, open tunnel
uv run python -m ccbench.run.orchestrate run --plan pilot           # 1 task/benchmark, every condition, 1 rep
uv run python -m ccbench.analysis.estimate runs/pilot               # projected full-run time
uv run python -m ccbench.run.orchestrate run --plan main            # the full experiment
```

Trials affected by a harness defect found after the fact are re-run with `orchestrate invalidate --run-name <run> --reason "..." <trial ids>`, which logs the reason in `events.jsonl`.

`run` runs one trial at a time and is resumable: re-running it skips any trial that already has a `result.json`.

- Trials whose environment, agent install or verifier failed are retried rather than recorded.
- Agent timeouts, the turn cap, context overflow and agent crashes are recorded as censored.
- Narrow a run with `--harnesses`, `--models`, `--benchmarks`, `--conditions` (e.g. `baseline taco tool-rtk`), `--reps`, `--limit`, or `--dry-run`.

## Outputs

`runs/<run-name>/trials/<harness>__<model>__<benchmark>__<task>__<condition>__r<rep>/` contains:

| File | Contents |
|---|---|
| `result.json` | All dependent variables for the trial, reward, and censoring status |
| `proxy.jsonl` | One record per model call: phase timestamps, token usage, compressor sub-calls, CPU energy |
| `gpu_power.json` | Raw Zeus GPU power timeline for the trial |
| `proxy_summary.json` | Method-level statistics (e.g. rules spawned, steps reduced) |
| `harbor/` | Harbor's job directory: agent logs, trajectory, verifier output |

## Fixed parameters

All held-constant settings are in `ccbench/config.py`:

- 100-turn cap, and 2× each task's agent timeout;
- 30 s cooldown between trials (idle power is measured over its last 10 s);
- vLLM prefix cache reset before every trial;
- 16K max output tokens and a 256K context window;
- per-method hyperparameters taken from each method's paper or artifact defaults.

In OpenCode, its own auto-compaction and tool-output pruning are disabled, as are subagents and web tools. mini-swe-agent runs its packaged tool-calling config with only `step_limit` and `cost_limit` changed.

## Notes on method ports

- **Thinking off, everywhere:** Gemma 4 is served with Google's chat template plus one patch (`scripts/spark/gemma4_chat_template.jinja`). The stock template disables thinking only at the start of a model turn, so the model reasoned after every tool response. Qwen3.6's stock template already disables thinking on every turn.

- **TACO** compresses terminal output, so it is applied to `bash` results. Upstream triggers rule replacement from a structured feedback field that neither harness has, so only uncovered-output rule spawning and confidence boosting are active, as in upstream when that field is empty. Rule pools are kept per (harness, model, benchmark, repetition).
- **Trajectory Reduction** uses the target model as its reflection LLM, at temperature 0, and drops any truncated reduction. The reduced step text is placed in the step's tool result, which keeps chat templates valid.
- **SWE-Pruner** adds its `context_focus_question` argument and its bash usage guide to the `bash` tool and to OpenCode's `read` tool. The argument is stripped before the tool runs and shown to the model in later turns.
- **Envelope handling:** mini-swe-agent wraps command output in JSON. Line-based compressors see the raw output, and their result is put back in the same envelope.
- **LeanCTX** uses its documented container route (`BASH_ENV` → its `env.sh`), with alias expansion, `LEAN_CTX_AGENT=1` and compress mode; its default track mode only records statistics. tokenjuice runs with `TOKENJUICE_STATS=0`, because its local statistics writer crashes under Bun.
- **ztk** has no OpenCode integration, so a minimal bridge plugin calls ztk's own rewrite hook. **lowfat** and **tokf** fall back to `cargo install` on images with glibc older than 2.39.
