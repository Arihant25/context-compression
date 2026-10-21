"""Fetch the SWE-rebench slice the study uses (paper §Benchmarks).

Source: the Harbor package of the July 2026 SWE-rebench leaderboard snapshot
(``ibragim-badertdinov/swe-rebench-07-2026@2026-07``, derived from
nebius/SWE-rebench-leaderboard, CC BY 4.0). The study keeps the tasks whose PR
was created in [2026-06-01, 2026-07-01) UTC: 42 tasks from 31 repositories.
The selection is verified against a content digest so a changed upstream package
is detected instead of silently used.

Run:  uv run python -m ccbench.run.fetch_swerebench
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from ccbench import config as C

SPEC = C.BENCHMARKS["swerebench"]


def created_at(task: Path) -> dt.datetime:
    c = json.loads((task / "tests" / "config.json").read_text(encoding="utf-8"))["created_at"]
    if str(c).isdigit():  # epoch milliseconds
        return dt.datetime.fromtimestamp(int(c) / 1000, dt.timezone.utc)
    t = dt.datetime.fromisoformat(str(c).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def digest(root: Path) -> str:
    """sha256 over (relative path, bytes) of every file, in sorted order."""
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> None:
    third = C.ROOT / "third_party"
    dest = third / SPEC.local_tasks_dir
    if dest.exists() and digest(dest) == SPEC.pin:
        print(f"{dest} up to date")
        return
    dl = third / "_swerebench_download"
    shutil.rmtree(dl, ignore_errors=True)
    subprocess.run([shutil.which("harbor") or "harbor", "download", SPEC.source, "-o", str(dl)],
                   check=True)
    src = next(p for p in dl.iterdir() if p.is_dir())
    lo, hi = (dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc) for d in SPEC.window)
    keep = [t for t in sorted(src.iterdir()) if (t / "task.toml").exists() and lo <= created_at(t) < hi]
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for t in keep:
        shutil.copytree(t, dest / t.name)
    repos = {json.loads((t / "tests" / "config.json").read_text(encoding="utf-8"))["repo"] for t in keep}
    shutil.rmtree(dl, ignore_errors=True)
    got = digest(dest)
    print(f"{len(keep)} tasks from {len(repos)} repos -> {dest}\ndigest {got}")
    if got != SPEC.pin:
        raise SystemExit(f"digest mismatch: expected {SPEC.pin} (upstream package changed?)")


if __name__ == "__main__":
    main()
