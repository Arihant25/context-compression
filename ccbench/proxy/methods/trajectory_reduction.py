"""Trajectory Reduction (AgentDiet; Xiao et al., FSE 2026).

Port of ``perform_analysis_step_ours`` / ``should_perform_analysis`` from the
official artifact (figshare 10.6084/m9.figshare.30073654,
code/trae_agent/agents/traj_analyzer.py), with its defaults: after each step,
reflect on step s-1-ctx_after with ctx_before earlier and ctx_after later steps
as context; skip steps under 500 tokens; keep the reduction only if it saves
>=400 tokens or more than 20%.

Differences from the artifact, forced by running behind OpenCode:
  * the reflection LLM is the target model itself (artifact: GPT-5 mini);
  * the reduced step is written into the step's first tool result while the
    assistant's tool_calls stay in place, so both models' chat templates keep a
    valid assistant/tool alternation (artifact: one assistant message).
"""

from __future__ import annotations

import re

from ccbench.config import TRAJECTORY_REDUCTION as CFG
from ccbench.proxy import messages as M
from ccbench.proxy.methods.base import Method

# Verbatim from the artifact (traj_analyzer.SYS_PROMPT).
SYS_PROMPT = """
You will analyze and compress a given step in a trajectory of an AI agent solving a software bug.

In the trajectory, each step is marked in <step id="..."></step>.
The agent will think in <think>, call external tools as marked in <call tool="..."></call>. Its result is marked in <result></result> within the <step> tag.

Your job is to compress the text within the given id to avoid harming efficiency, typically shortening it to 20%-50% of the original length.
Meanwhile, keep the compressed text useful such that you are able to continue the trajectory as close as the original path.

- You should ONLY remove redundant texts, which are either irrelevant to future steps or duplicated by other texts in the trajectory.
- Replace the text to remove to "..." and a short takeaway, e.g. "... (same as the content below)".
- You should keep the original structure unchanged, e.g., XML tags, Python indentation and line numbers.
- Again, keep useful details in the original content unchanged, e.g., XML tags, Python indentation and line numbers.

Typical examples:
- If the step opens a huge file but only one part is necessary for future steps, replace other parts to "... (unrelated function XXX, YYY)".
- If the step runs a verbose test script and everything goes fine, replace the verbose part to "... (expected output)".
- If the step uses str_replace_editor to modify a file and the content can be inferred by the content after it, replace the tool call argument to "... (see results below)".

You should only process the text within the <step> tag with the given id. STOP OUTPUT IMMEDIATELY AFTER </step>.
""".strip()

REMINDER = "(System reminder: compressed for better efficiency)"
_CALL_RE = re.compile(r'<call tool="[^"]*">.*?</call>', re.S)


class TrajectoryReduction(Method):
    name = "trajectory_reduction"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.analyzed: set[str] = set()
        self.reduced: dict[str, str] = {}  # step key -> reduced step text
        self.stats = {"analysis_count": 0, "erase_count": 0, "erase_in_tokens": 0, "erase_out_tokens": 0,
                      "rejected_truncated": 0, "reflect_errors": 0}

    # -- the reflection step -------------------------------------------------
    def _maybe_reduce(self, messages: list[dict]) -> None:
        before, after = CFG["ctx_before"], CFG["ctx_after"]
        steps = M.steps(messages)
        turn = len(steps)
        if turn < before + after:
            return
        idx = turn - 1 - after
        if idx < 0 or steps[idx].key in self.analyzed:
            return
        self.analyzed.add(steps[idx].key)

        target = M.render_step(messages, steps[idx], idx)
        old_tokens = M.count_tokens(target)
        if old_tokens < CFG["threshold_tokens"]:
            return

        ctx_parts = []
        for i in range(idx - before, idx + after + 1):
            if i == -1:
                ctx_parts.append(M.task_instruction(messages))
            elif 0 <= i < turn:
                ctx_parts.append(M.render_step(messages, steps[i], i))
        user_prompt = "\n".join(ctx_parts) + f"\n\nNow, compress the step {idx}."
        prefill = f'Sure. Here is the compressed content of step {idx}: <step id="{idx}">'

        self.stats["analysis_count"] += 1
        try:
            text, usage = self.llm(
                [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": prefill},
                ],
                kind="reflect",
                temperature=0.0,  # artifact: temperature=0.0, n=1, stop='</step>'
                max_tokens=2 * old_tokens + 512,  # artifact sets no cap; this only bounds runaways
                stop=["</step>"],
                extra={"continue_final_message": True, "add_generation_prompt": False},
            )
        except Exception as e:  # reflection failed: keep the step verbatim, as the artifact does
            self.stats["reflect_errors"] += 1
            self._record(kind="compress_error", error=repr(e)[:500], where="reflect")
            return
        if usage.get("finish_reason") != "stop":  # artifact: discard unless the step closed
            self.stats["rejected_truncated"] += 1
            return
        content = text.partition("</step>")[0]
        if "<step" in content[:200]:
            content = content.partition("<step")[2]
            if ">" in content[:20]:
                content = content.partition(">")[2]
        content = _CALL_RE.sub("", content).strip()  # calls are kept in tool_calls below
        kept_calls = sum(M.count_tokens(c) for c in _CALL_RE.findall(target))
        new_tokens = M.count_tokens(content) + kept_calls
        if (old_tokens - new_tokens >= CFG["min_saving_tokens"]
                or new_tokens < CFG["max_keep_ratio"] * old_tokens):
            self.reduced[steps[idx].key] = content.strip()
            self.stats["erase_count"] += 1
            self.stats["erase_in_tokens"] += old_tokens
            self.stats["erase_out_tokens"] += new_tokens

    # -- hooks ---------------------------------------------------------------
    def compress(self, messages: list[dict]) -> list[dict]:
        self._maybe_reduce(messages)
        if not self.reduced:
            return messages
        out = list(messages)
        for st in M.steps(messages):
            content = self.reduced.get(st.key)
            if content is None:
                continue
            a = st.indices[0]
            out[a] = M.set_text(messages[a], "")
            tools = st.indices[1:]
            if not tools:  # no tool result to carry the text: keep it on the assistant
                out[a] = M.set_text(messages[a], f"{REMINDER} {content}")
                continue
            out[tools[0]] = M.set_text(messages[tools[0]], f"{REMINDER} {content}")
            for k in tools[1:]:
                out[k] = M.set_text(messages[k], f"{REMINDER} (see above)")
        return out

    def finish(self, accept: bool = True) -> dict:
        super().finish(accept)
        return dict(self.stats)
