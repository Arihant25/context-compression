"""Observation masking (Lindenbauer et al., "The Complexity Trap", 2025).

Keeps the environment observations of the most recent ``window`` agent turns
verbatim and replaces older ones with a fixed placeholder, leaving the
reasoning/action skeleton intact. The window counts turns (assistant steps),
so a turn with parallel tool calls keeps all of its observations.
No model calls: E_compress is pure CPU string work.
"""

from __future__ import annotations

from ccbench.config import OBS_MASKING
from ccbench.proxy import messages as M
from ccbench.proxy.methods.base import Method

PLACEHOLDER = "Old environment output: ({n} lines omitted)"


class ObservationMasking(Method):
    name = "obs_masking"

    def __init__(self, ctx, window: int = OBS_MASKING["window"]):
        super().__init__(ctx)
        self.window = window

    def compress(self, messages: list[dict]) -> list[dict]:
        steps = M.steps(messages)
        if len(steps) <= self.window:
            return messages
        out = list(messages)
        for st in steps[: len(steps) - self.window]:
            for k in st.indices[1:]:  # tool results of the step
                text = M.get_text(messages[k])
                n = text.count("\n")  # as SWE-agent's LastNObservations
                out[k] = M.set_text(messages[k], PLACEHOLDER.format(n=n))
        return out
