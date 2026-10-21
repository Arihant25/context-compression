"""Agent-host CPU energy via Zeus (RAPL) measurement windows.

Used in-process by the proxy (per phase) and the orchestrator (idle baseline).
Zeus reads RAPL on Linux and, since Zeus PR #243, on Windows via the Energy Meter
Interface. Where it cannot read CPU energy (e.g. macOS, or unreadable counters) the
meter is disabled and every reading is ``None``. Measurements on a busy desktop host
(e.g. Docker Desktop on Windows) are noisy; the paper's runs use a Linux host.
"""

from __future__ import annotations

import threading


class CpuMeter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.zm = None
        try:
            from zeus.monitor import ZeusMonitor

            zm = ZeusMonitor(gpu_indices=[], cpu_indices=None)
            if zm.cpu_indices:
                self.zm = zm
        except Exception:
            self.zm = None

    @property
    def enabled(self) -> bool:
        return self.zm is not None

    def begin(self, key: str) -> None:
        if self.zm is not None:
            with self._lock:
                self.zm.begin_window(key, sync_execution=False)

    def end(self, key: str) -> float | None:
        if self.zm is None:
            return None
        with self._lock:
            try:
                m = self.zm.end_window(key, sync_execution=False)
            except Exception:
                return None
        return sum((m.cpu_energy or {}).values())

    def discard(self, key: str) -> None:
        """Close a window if it is open (e.g. left behind by an interrupted trial)."""
        self.end(key)
