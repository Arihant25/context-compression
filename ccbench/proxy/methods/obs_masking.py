"""Observation masking (Lindenbauer et al., "The Complexity Trap", 2025).

As SWE-agent's ``last_n_observations`` history processor in the paper's code
(github.com/JetBrains-Research/the-complexity-trap, config M=10): all but the last
M environment observations (tool results) are replaced by
"Old environment output: (<n> lines omitted)" with n = len(text.splitlines());
the instance prompt, reasoning and actions are kept. M=10 is the paper's SWE-agent
setting; our observations are tool results like SWE-agent's.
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
        results = M.tool_results(messages)
        if len(results) <= self.window:
            return messages
        out = list(messages)
        for r in results[: len(results) - self.window]:
            n = len(r.text.splitlines())
            out[r.index] = M.set_text(messages[r.index], PLACEHOLDER.format(n=n))
        return out
