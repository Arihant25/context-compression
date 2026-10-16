from __future__ import annotations

from ccbench.proxy.methods.base import Baseline, Method, MethodContext


def build(name: str, ctx: MethodContext) -> Method:
    # Imported lazily so the baseline path never loads TACO/tiktoken.
    if name == "baseline":
        return Baseline(ctx)
    if name == "obs_masking":
        from ccbench.proxy.methods.obs_masking import ObservationMasking
        return ObservationMasking(ctx)
    if name == "trajectory_reduction":
        from ccbench.proxy.methods.trajectory_reduction import TrajectoryReduction
        return TrajectoryReduction(ctx)
    if name == "swe_pruner":
        from ccbench.proxy.methods.swe_pruner import SwePruner
        return SwePruner(ctx)
    if name == "longcodezip":
        from ccbench.proxy.methods.longcodezip import LongCodeZip
        return LongCodeZip(ctx)
    if name == "taco":
        from ccbench.proxy.methods.taco import Taco
        return Taco(ctx)
    raise ValueError(f"unknown method {name!r}")


__all__ = ["Method", "MethodContext", "build"]
