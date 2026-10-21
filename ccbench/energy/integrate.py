"""Turn a trial's proxy phase log into the paper's dependent variables.

Phase intervals come from proxy.jsonl (agent-host clock). GPU energy for a set
of intervals is computed by Zeus on the Spark (ccbench.energy.zeus_service);
``gpu_energy`` is a callable that takes intervals in the *local* clock and
returns joules per interval (the caller applies the clock offset). CPU energy
was measured in-process by the proxy with Zeus/RAPL windows and is summed here.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Callable

Interval = tuple[float, float]
EnergyFn = Callable[[list[Interval]], list[float]]


def union(intervals: list[Interval]) -> list[Interval]:
    out: list[list[float]] = []
    for a, b in sorted(i for i in intervals if i[1] > i[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def subtract(base: list[Interval], minus: list[Interval]) -> list[Interval]:
    """Parts of ``base`` not covered by ``minus`` (both already unioned)."""
    out = []
    for a, b in base:
        cur = a
        for c, d in minus:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def duration(intervals: list[Interval]) -> float:
    return sum(b - a for a, b in intervals)


def load_proxy_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def phase_intervals(records: list[dict], window: Interval) -> dict[str, list[Interval]]:
    """Mutually exclusive phases covering the agent window.

    compress > infer > retry > other. ``retry`` is time spent on model calls that failed
    on a transient link error and were resent by the proxy (infrastructure, reported
    separately, never counted as inference). Requests of a trial are serialised by the proxy,
    so overlaps should not occur; the subtraction guarantees no joule is
    counted twice even if they do.
    """
    calls = [r for r in records if r.get("kind") in ("agent", "aux_call")]
    compress = union([(r["compress_start"], r["compress_end"]) for r in calls])
    infer = subtract(union([(r["infer_start"], r["infer_end"]) for r in calls if "infer_end" in r]),
                     compress)
    gen = union([(e["t0"], e["t1"]) for r in calls for e in r.get("sub_events", [])
                 if e.get("kind") == "taco_gen"])
    retry = subtract(union([(x["start"], x["end"]) for r in calls for x in r.get("upstream_retries", [])]),
                     union(compress + infer))
    other = subtract([window], union(compress + infer + retry))
    return {"compress": compress, "infer": infer, "taco_gen": gen, "retry": retry, "other": other,
            "trial": [window]}


def summarise_trial(records: list[dict], gpu_energy: EnergyFn, window: Interval,
                    idle_w: float | None, cpu_idle_w: float | None = None) -> dict:
    """Per-trial dependent variables (paper Table: Experimental variables)."""
    phases = phase_intervals(records, window)
    gpu = {}
    for name, iv in phases.items():
        e = sum(gpu_energy(iv)) if iv else 0.0
        d = duration(iv)
        gpu[name] = {"gross_j": e, "seconds": d,
                     "net_j": e - idle_w * d if idle_w is not None else None}

    calls = [r for r in records if r.get("kind") in ("agent", "aux_call") and "usage" in r]
    agent = [r for r in calls if r["kind"] == "agent"]
    ttfts = [r["first_token"] - r["infer_start"] for r in agent if r.get("first_token")]
    orig = [r.get("orig_prompt_tokens") for r in calls]
    subs = [e for r in records for e in r.get("sub_events", [])]
    out = {
        "gpu": gpu,
        "idle_w": idle_w,
        "turns": len(agent),
        "calls": len(calls),
        "input_tokens": sum((r["usage"] or {}).get("prompt_tokens", 0) for r in calls),
        "orig_input_tokens": sum(o for o in orig if o is not None),
        "orig_tokens_missing": sum(1 for o in orig if o is None),
        "output_tokens": sum((r["usage"] or {}).get("completion_tokens", 0) for r in calls),
        "compress_llm_prompt_tokens": sum(e.get("prompt_tokens", 0) or 0 for e in subs),
        "compress_llm_completion_tokens": sum(e.get("completion_tokens", 0) or 0 for e in subs),
        "compress_subcalls": len([e for e in subs if e.get("kind") != "compress_error"]),
        "compress_errors": sum(1 for e in subs if e.get("kind") == "compress_error" or e.get("error")),
        "ttft_median_s": statistics.median(ttfts) if ttfts else None,
        "ttft_mean_s": statistics.fmean(ttfts) if ttfts else None,
        "errors": sum(1 for r in records if "error" in r),
        # QA: thinking must stay off; runaway generations hit the output cap
        "reasoning_chars": sum(r.get("reasoning_chars") or 0 for r in calls),
        "reasoning_turns": sum(1 for r in calls if (r.get("reasoning_chars") or 0) > 0),
        "length_cutoffs": sum(1 for r in calls if r.get("finish_reason") == "length"),
        # prefix-cache hits (vLLM --enable-prompt-tokens-details)
        "cached_input_tokens": sum(((r["usage"] or {}).get("prompt_tokens_details") or {})
                                   .get("cached_tokens") or 0 for r in calls),
        "transport_errors": sum(1 for r in records if "transport error" in str(r.get("error", ""))),
        "upstream_retries": sum(len(r.get("upstream_retries") or []) for r in records),
    }
    # Paper: compression ratio = T_in / T_comp (uncompressed / compressed input tokens)
    out["compression_ratio"] = (out["orig_input_tokens"] / out["input_tokens"]
                                if out["input_tokens"] and not out["orig_tokens_missing"] else None)

    cpu_c = [r.get("cpu_compress_j") for r in agent]
    cpu_i = [r.get("cpu_infer_j") for r in calls]
    if any(v is not None for v in cpu_c + cpu_i):
        cc, ci = sum(v or 0.0 for v in cpu_c), sum(v or 0.0 for v in cpu_i)
        out["cpu"] = {
            "compress_j": cc, "infer_j": ci,
            "compress_net_j": cc - cpu_idle_w * gpu["compress"]["seconds"] if cpu_idle_w is not None else None,
            "infer_net_j": ci - cpu_idle_w * gpu["infer"]["seconds"] if cpu_idle_w is not None else None,
            "idle_w": cpu_idle_w,
        }
    return out
