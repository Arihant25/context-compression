"""Preregistered, stratified task sampling (paper §Statistical Analysis).

Draws TASKS_PER_BENCHMARK tasks per benchmark with proportional allocation
across strata (TB 2.1: metadata.category; DeepSWE: metadata.language), using
largest-remainder rounding and a fixed seed. Pilot tasks are a seeded draw of
PILOT_TASKS_PER_BENCHMARK from the main sample, from distinct strata.

Writes tasks.json (commit it before any measured trial).
Run:  uv run python -m ccbench.run.sample_tasks
"""

from __future__ import annotations

import json
import random
import tomllib
from collections import defaultdict
from pathlib import Path

from ccbench import config as C


def load_strata(spec: C.BenchmarkSpec) -> dict[str, list[str]]:
    root = C.ROOT / "third_party" / spec.local_tasks_dir
    strata: dict[str, list[str]] = defaultdict(list)
    for toml in sorted(root.glob("*/task.toml")):
        meta = tomllib.loads(toml.read_text(encoding="utf-8")).get("metadata", {})
        strata[str(meta.get(spec.strata_field, "unknown"))].append(toml.parent.name)
    if not strata:
        raise SystemExit(f"no tasks found under {root}; clone the benchmark repo first")
    return dict(strata)


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    total = sum(sizes.values())
    quotas = {k: n * v / total for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def sample(spec: C.BenchmarkSpec, n: int, n_pilot: int, seed: int) -> dict:
    rng = random.Random(f"{seed}:{spec.key}")
    strata = load_strata(spec)
    alloc = allocate({k: len(v) for k, v in strata.items()}, n)
    chosen: list[tuple[str, str]] = []
    for s in sorted(strata):
        chosen += [(s, t) for t in rng.sample(sorted(strata[s]), alloc[s])]
    order = list(chosen)
    rng.shuffle(order)
    pilot, used = [], set()
    for s, t in order:
        if len(pilot) == n_pilot:
            break
        if s not in used:
            pilot.append(t)
            used.add(s)
    return {
        "strata_field": spec.strata_field,
        "population": sum(map(len, strata.values())),
        "strata_sizes": {k: len(v) for k, v in sorted(strata.items())},
        "allocation": alloc,
        "tasks": [t for _, t in chosen],
        "task_strata": {t: s for s, t in chosen},
        "pilot": pilot,
    }


def main() -> None:
    out = {
        "seed": C.SAMPLING_SEED,
        "benchmarks": {k: sample(b, C.TASKS_PER_BENCHMARK, C.PILOT_TASKS_PER_BENCHMARK,
                                 C.SAMPLING_SEED) for k, b in C.BENCHMARKS.items()},
    }
    path = C.ROOT / "tasks.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["benchmarks"].items():
        print(f"{k}: {len(v['tasks'])} tasks from {v['population']}; pilot={v['pilot']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
