"""Common interface for context-compression methods running inside the proxy.

A fresh ``Method`` instance is created per trial and lives for the whole
trajectory, so methods can cache per-observation results (keeping the history
stable across turns, which also preserves vLLM prefix caching).

Hooks, in call order for every agent request:
  prepare_request(body)      -> body      edit tools/params before forwarding
  compress(messages)         -> messages  the measured E_compress phase
  postprocess_message(msg)   -> msg       edit the assistant reply returned to OpenCode
  finish(accept)             -> dict      end of trial; persist shared state only if accepted
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ccbench.config import ModelSpec
from ccbench.proxy import messages as M


@dataclass
class MethodContext:
    model: ModelSpec
    upstream_url: str  # vLLM OpenAI base (no /v1)
    aux_url: str
    trial_id: str
    trial_dir: Path
    run_dir: Path  # state shared across trials of one (run, model, benchmark, condition, rep)
    meta: dict = field(default_factory=dict)


class Method:
    name = "baseline"

    def __init__(self, ctx: MethodContext):
        self.ctx = ctx
        self._events: list[dict] = []
        self._lock = threading.Lock()
        self._http = httpx.Client(timeout=httpx.Timeout(900.0, connect=10.0))

    def task_text(self, messages: list[dict]) -> str:
        """The benchmark's task statement (passed by the orchestrator); the first user
        message is a fallback (for mini-swe-agent it is wrapped in its instance template)."""
        return self.ctx.meta.get("instruction") or M.task_instruction(messages)

    @property
    def harness(self) -> str:
        return self.ctx.meta.get("harness", "opencode")

    # ---- hooks -----------------------------------------------------------
    def prepare_request(self, body: dict) -> dict:
        return body

    def compress(self, messages: list[dict]) -> list[dict]:
        return messages

    def postprocess_message(self, msg: dict) -> dict:
        return msg

    def finish(self, accept: bool = True) -> dict:
        self._http.close()
        return {}

    # ---- instrumentation -------------------------------------------------
    def drain_events(self) -> list[dict]:
        with self._lock:
            ev, self._events = self._events, []
        return ev

    def _record(self, **ev: Any) -> None:
        with self._lock:
            self._events.append(ev)

    # ---- helpers for methods that call models -----------------------------
    def llm(
        self,
        messages: list[dict],
        kind: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        stop: list[str] | str | None = None,
        extra: dict | None = None,
    ) -> tuple[str, dict]:
        """Blocking call to the *target* model on vLLM, attributed to E_compress.

        Compressor calls use their method's own decoding settings (the agent's
        sampling parameters, e.g. presence_penalty, are deliberately not
        applied) and always run with thinking disabled. Returns
        (text, usage) where usage also carries ``finish_reason``.
        """
        spec = self.ctx.model
        body: dict[str, Any] = {
            "model": spec.key,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **spec.no_think,
        }
        if stop is not None:
            body["stop"] = stop
        if extra:
            body.update(extra)
        t0 = time.time()
        try:
            r = self._http.post(f"{self.ctx.upstream_url}/v1/chat/completions", json=body)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            self._record(kind=kind, t0=t0, t1=time.time(), target="vllm", error=repr(e)[:500])
            raise
        t1 = time.time()
        usage = dict(data.get("usage") or {})
        choice = (data.get("choices") or [{}])[0]
        usage["finish_reason"] = choice.get("finish_reason")
        self._record(kind=kind, t0=t0, t1=t1, target="vllm",
                     prompt_tokens=usage.get("prompt_tokens", 0),
                     completion_tokens=usage.get("completion_tokens", 0),
                     finish_reason=usage["finish_reason"])
        return (choice.get("message") or {}).get("content") or "", usage

    def aux(self, path: str, payload: dict, kind: str) -> dict:
        """Blocking call to an auxiliary compressor service on the Spark."""
        from ccbench.config import PRUNER_URL

        base = PRUNER_URL if path.startswith("/swe_pruner") else self.ctx.aux_url
        t0 = time.time()
        try:
            r = self._http.post(f"{base}{path}", json=payload)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            self._record(kind=kind, t0=t0, t1=time.time(), target="aux", error=repr(e)[:500])
            raise
        self._record(kind=kind, t0=t0, t1=time.time(), target="aux",
                     server_s=data.get("elapsed_s"),
                     in_tokens=data.get("origin_tokens"),
                     out_tokens=data.get("left_tokens"))
        return data


class Baseline(Method):
    name = "baseline"
