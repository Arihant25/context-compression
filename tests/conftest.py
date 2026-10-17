from __future__ import annotations

import json
from pathlib import Path

import pytest

from ccbench import config as C
from ccbench.proxy.methods.base import MethodContext


def _call(cid: str, name: str, args: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def make_history(n_steps: int = 14, big: int = 4000) -> list[dict]:
    """An OpenCode-shaped history: system, user, then assistant/tool steps."""
    msgs: list[dict] = [
        {"role": "system", "content": "You are opencode."},
        {"role": "user", "content": [{"type": "text", "text": "Fix the failing test in calc.py"}]},
    ]
    for i in range(n_steps):
        if i % 3 == 0:
            call = _call(f"c{i}", "bash", {"command": f"pip install pkg{i}", "description": "install"})
            out = "\n".join(f"Collecting dep{j}\n  Downloading dep{j}-1.0.tar.gz" for j in range(big // 60))
        elif i % 3 == 1:
            call = _call(f"c{i}", "read", {"filePath": f"/app/mod{i}.py"})
            out = "\n".join(f"{k:05d}| def f{k}(x):\n{k:05d}|     return x + {k}" for k in range(big // 40))
        else:
            call = _call(f"c{i}", "grep", {"pattern": "def add"})
            out = f"/app/calc.py:{i}: def add(a, b):"
        msgs.append({"role": "assistant", "content": f"Step {i}: looking around.", "tool_calls": [call]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": out})
    return msgs


@pytest.fixture
def history() -> list[dict]:
    return make_history()


@pytest.fixture
def ctx(tmp_path: Path) -> MethodContext:
    return MethodContext(model=C.MODELS["qwen36-35b-a3b"], upstream_url="http://upstream",
                         aux_url="http://aux", trial_id="t1", trial_dir=tmp_path / "trial",
                         run_dir=tmp_path / "run")
