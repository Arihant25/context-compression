"""Project full-experiment wall-clock time from a pilot run.

For every (model, benchmark, condition) cell the pilot gives n trial
durations (n = pilot tasks). The full design runs TASKS_PER_BENCHMARK tasks x
REPLICATIONS per cell, sequentially, each followed by the cooldown, plus one
model load per model. Cells with no successful pilot trial borrow the mean of
their (model, benchmark) block. Three projections are reported:
  median-based (typical), mean-based (central), max-based (pessimistic).

  uv run python -m ccbench.analysis.estimate runs/pilot
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from ccbench import config as C


def load(run_dir: Path) -> tuple[list[dict], list[dict]]:
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted((run_dir / "trials").glob("*/result.json"))]
    for r in results:  # turn-cap censoring for results written before it was detected
        if not r.get("censored") and r["metrics"]["turns"] >= C.MAX_TURNS:
            r["censored"], r["resolved"] = "max_turns", False
    events_path = run_dir / "events.jsonl"
    events = ([json.loads(x) for x in events_path.read_text(encoding="utf-8").splitlines() if x.strip()]
              if events_path.exists() else [])
    return results, events


def hours(s: float) -> str:
    return f"{s / 3600:,.1f} h ({s / 86400:,.1f} d)"


def project(results: list[dict], events: list[dict]) -> dict:
    cells: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for r in results:
        cells[(r["harness"], r["model"], r["benchmark"], r["condition"])].append(r["wall_s"])
    block: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for (h, m, b, _), v in cells.items():
        block[(h, m, b)] += v

    loads = [e["seconds"] for e in events if e.get("kind") == "model_loaded"]
    load_s = statistics.fmean(loads) if loads else 600.0
    per_trial_extra = C.COOLDOWN_S
    n = C.TASKS_PER_BENCHMARK * C.REPLICATIONS

    rows, totals = [], {"median": 0.0, "mean": 0.0, "max": 0.0}
    n_cells = 0
    for h in C.HARNESSES:
        for m in C.MODELS:
            for b in C.BENCHMARKS:
                for cond in C.all_conditions(h):
                    n_cells += 1
                    key = (h, m, b, cond.key)
                    v = cells.get(key) or block.get((h, m, b)) or []
                    imputed = key not in cells
                    base = {"harness": h, "model": m, "benchmark": b, "condition": cond.key}
                    if not v:
                        rows.append({**base, "n_pilot": 0, "missing": True})
                        continue
                    stats = {"median": statistics.median(v), "mean": statistics.fmean(v), "max": max(v)}
                    for k in totals:
                        totals[k] += n * (stats[k] + per_trial_extra)
                    rows.append({**base, "n_pilot": 0 if imputed else len(v), "imputed": imputed,
                                 **{f"{k}_s": s for k, s in stats.items()}})
    for k in totals:
        totals[k] += load_s * len(C.MODELS)
    missing = sum(1 for r in rows if r.get("missing"))
    return {"rows": rows, "totals_s": totals, "model_load_s": load_s,
            "trials_full": n * n_cells,
            "missing_cells": missing}


def report(run_dir: Path) -> str:
    results, events = load(run_dir)
    p = project(results, events)
    pilot_wall = sum(r["wall_s"] for r in results)
    agent_only = project([{**r, "wall_s": r["agent_window_s"]} for r in results], events)
    overhead = [r["wall_s"] - r["agent_window_s"] for r in results]
    censored = [r for r in results if r.get("censored")]
    lines = [
        f"# Pilot time estimate ({run_dir.name})",
        "",
        f"- Pilot trials completed: {len(results)}  (censored: {len(censored)}; "
        f"resolved: {sum(1 for r in results if r.get('resolved'))})",
        f"- Pilot agent+harness time: {hours(pilot_wall)}",
        f"- Mean model load: {p['model_load_s']:.0f} s",
        f"- Full design: {p['trials_full']:,} trials "
        f"({C.TASKS_PER_BENCHMARK} tasks x {C.REPLICATIONS} reps per cell, {C.COOLDOWN_S} s cooldown each)",
        "",
        "| Projection | Full experiment wall-clock | Agent time only |",
        "|---|---|---|",
        *[f"| {k} | {hours(v)} | {hours(agent_only['totals_s'][k])} |" for k, v in p["totals_s"].items()],
        "",
        "Agent time is the measured window (first to last model call). The difference is harness",
        "overhead: container start, agent install and verification. It is dominated by downloads",
        "in the task images and test scripts, so it depends on the host's network"
        + (f" (pilot median {statistics.median(overhead) / 60:.1f} min per trial)." if overhead else "."),
        "",
    ]
    if p["missing_cells"]:
        lines += [f"> {p['missing_cells']} cells have no pilot data and are excluded; "
                  "the totals above are a lower bound.", ""]
    lines += ["| Harness | Model | Benchmark | Condition | n | median (min) | mean (min) | max (min) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in p["rows"]:
        head = f"| {r['harness']} | {r['model']} | {r['benchmark']} | {r['condition']}"
        if r.get("missing"):
            lines.append(f"{head} | 0 | – | – | – |")
            continue
        tag = " (imputed)" if r["imputed"] else ""
        lines.append(f"{head}{tag} | {r['n_pilot']} | "
                     f"{r['median_s'] / 60:.1f} | {r['mean_s'] / 60:.1f} | {r['max_s'] / 60:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RUNS_DIR / "pilot"
    text = report(run_dir)
    (run_dir / "estimate.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
