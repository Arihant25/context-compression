"""Shared machinery for methods that compress individual tool observations.

Each tool result is compressed once, the first time it appears in the history,
and the cached result is reused on every later turn, so the context the model
sees stays append-only (as it would inside the original agents).
"""

from __future__ import annotations

from ccbench.proxy import messages as M
from ccbench.proxy.methods.base import Method


class ObservationCompressor(Method):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.cache: dict[str, str] = {}  # tool_call_id -> text shown to the model
        self.stats = {"observations": 0, "compressed": 0, "chars_in": 0, "chars_out": 0}

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        """Return replacement text, or None to keep the observation verbatim."""
        raise NotImplementedError

    def before_observations(self, messages: list[dict]) -> None:
        """Hook run once per request before new observations are compressed."""

    def compress(self, messages: list[dict]) -> list[dict]:
        try:
            self.before_observations(messages)
        except Exception as e:
            self._record(kind="compress_error", error=repr(e)[:500], where="before_observations")
        out = list(messages)
        for r in M.tool_results(messages):
            if r.call_id not in self.cache:
                self.stats["observations"] += 1
                inner, rewrap = M.unwrap_observation(r.text)
                new = None
                try:
                    new = self.compress_one(M.ToolResult(r.index, r.call_id, r.tool, r.args, inner),
                                            messages)
                except Exception as e:  # never break the agent on a compressor fault
                    self._record(kind="compress_error", error=repr(e)[:500], call_id=r.call_id)
                if new is not None and new != inner:
                    self.stats["compressed"] += 1
                    self.stats["chars_in"] += len(inner)
                    self.stats["chars_out"] += len(new)
                    new = rewrap(new)
                self.cache[r.call_id] = new if new is not None else r.text
            text = self.cache[r.call_id]
            if text != r.text:
                out[r.index] = M.set_text(messages[r.index], text)
        return out

    def finish(self, accept: bool = True) -> dict:
        super().finish(accept)
        return dict(self.stats)
