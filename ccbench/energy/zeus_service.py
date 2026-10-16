"""GPU energy service for the DGX Spark, built on Zeus (https://ml.energy/zeus).

Two Zeus instruments run side by side:
  * zeus.monitor.PowerMonitor polls GPU power (device_instant and
    device_average domains; polled at 10 Hz, GB10 refreshes the reading about
    every 0.5 s and Zeus keeps only changes) and is used to integrate energy over the
    phase intervals the proxy logs (E_compress, E_infer, ...);
  * zeus.monitor.ZeusMonitor measurement windows (NVML cumulative energy
    counter, which GB10 exposes) give a per-trial total used as a cross-check.

On GB10 (driver 580) NVML reports the GPU rail only (no module/memory rail).

  GET  /now                         {"t": epoch}            clock-offset probe
  POST /energy  {"intervals": [[t0, t1], ...]}  -> per-interval joules (Zeus)
  GET  /timeline?t0=..&t1=..        raw power samples for archiving / idle power
  POST /window/begin {"key": k}     ZeusMonitor.begin_window
  POST /window/end   {"key": k}     ZeusMonitor.end_window -> joules, seconds

Run (in a venv with zeus==0.16.0, fastapi, uvicorn):
  python -m ccbench.energy.zeus_service --port 8200
"""

from __future__ import annotations

import argparse
import threading
import time

from pydantic import BaseModel


def _patch_zeus_for_gb10() -> None:
    """Zeus 0.16 treats any C2C-enabled NVIDIA chip as Grace Hopper and reads
    power with NVML_POWER_SCOPE_MODULE. GB10 is C2C-enabled but only supports
    NVML_POWER_SCOPE_GPU (module scope returns NOT_SUPPORTED), so Zeus finds no
    power domain. Fall back to GPU scope when module scope is unsupported.
    Runs at import so Zeus's spawned polling processes get it too.
    """
    import pynvml
    from zeus.device.gpu import nvidia as zn

    if getattr(zn.NVIDIAGPU.__init__, "_ccbench_patched", False):
        return
    orig = zn.NVIDIAGPU.__init__

    def init(self, gpu_index: int, *a, **k) -> None:
        orig(self, gpu_index, *a, **k)
        if getattr(self, "_is_grace_hopper", False):
            m = pynvml.nvmlDeviceGetFieldValues(
                self.handle, [(pynvml.NVML_FI_DEV_POWER_INSTANT, pynvml.NVML_POWER_SCOPE_MODULE)])[0]
            if m.nvmlReturn != pynvml.NVML_SUCCESS:
                self._is_grace_hopper = False

    init._ccbench_patched = True
    zn.NVIDIAGPU.__init__ = init


try:
    _patch_zeus_for_gb10()
except ImportError:  # imported without Zeus (e.g. tests on the agent host)
    pass

PM = None  # zeus.monitor.PowerMonitor
ZM = None  # zeus.monitor.ZeusMonitor
LOCK = threading.Lock()
GPU = 0


class Intervals(BaseModel):
    intervals: list[tuple[float, float]]


class Key(BaseModel):
    key: str


def build_app():
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="ccbench zeus")

    def interval_energy(t0: float, t1: float) -> tuple[float, str]:
        """Zeus AUC over the interval; for intervals too short to contain two
        samples, Zeus's approx_instant_energy rule (power x duration)."""
        if t1 <= t0:
            return 0.0, "empty"
        tl = PM.get_power_timeline("device_instant", gpu_index=GPU, start_time=t0, end_time=t1).get(GPU, [])
        if len(tl) >= 2:
            e = (PM.get_energy(t0, t1) or {}).get(GPU, 0.0)
            # extend AUC to the interval edges with the boundary samples
            e += tl[0][1] * (tl[0][0] - t0) + tl[-1][1] * (t1 - tl[-1][0])
            return e, "auc"
        p = (PM.get_power((t0 + t1) / 2) or {}).get(GPU)
        return (p or 0.0) * (t1 - t0), "instant"

    @app.get("/now")
    def now() -> dict:
        return {"t": time.time()}

    @app.post("/energy")
    def energy(req: Intervals) -> dict:
        out = [interval_energy(a, b) for a, b in req.intervals]
        return {"joules": [e for e, _ in out], "method": [m for _, m in out],
                "total_j": sum(e for e, _ in out)}

    @app.get("/timeline")
    def timeline(t0: float, t1: float) -> dict:
        return {d: PM.get_power_timeline(d, gpu_index=GPU, start_time=t0, end_time=t1).get(GPU, [])
                for d in ("device_instant", "device_average")}

    @app.post("/window/begin")
    def begin(req: Key) -> dict:
        with LOCK:
            ZM.begin_window(req.key, sync_execution=False)
        return {"ok": True, "t": time.time()}

    @app.post("/window/end")
    def end(req: Key) -> dict:
        with LOCK:
            try:
                m = ZM.end_window(req.key, sync_execution=False)
            except Exception as e:
                raise HTTPException(404, repr(e))
        return {"seconds": m.time, "gpu_j": m.gpu_energy.get(GPU), "t": time.time()}

    return app


def main() -> None:
    global PM, ZM
    import uvicorn
    from zeus.monitor import PowerMonitor, ZeusMonitor

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--update-period", type=float, default=0.1)
    a = ap.parse_args()
    PM = PowerMonitor(gpu_indices=[GPU], update_period=a.update_period,
                      max_samples_per_gpu=int(4 * 86400 / a.update_period),
                      power_domains=["device_instant", "device_average"])
    ZM = ZeusMonitor(gpu_indices=[GPU], cpu_indices=[], approx_instant_energy=True)
    uvicorn.run(build_app(), host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
