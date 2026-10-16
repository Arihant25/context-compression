"""SWE-Pruner (Wang et al., 2026): goal-conditioned line pruning by a 0.6B skimmer.

Follows the official OpenHands integration (swe-pruner/examples/
tool_utils_openhands.py): read-type tools gain an optional
``context_focus_question`` argument with the upstream description, and the
bash tool description gets upstream's usage guidance appended verbatim. When
the agent supplies a question, the tool output is pruned by the skimmer (aux
service on the Spark, threshold 0.5); otherwise it is returned unchanged.

OpenCode's own tools would reject an unknown argument, so the proxy strips the
question before returning the tool call to OpenCode and re-inserts it into the
history the model sees on later turns (upstream keeps it in the action).
``bash`` follows upstream; ``read`` is OpenCode's equivalent of upstream's
``cat`` tool in the Claude-Agent-SDK integration.

Cost attribution: the goal hint is produced inside the agent's own generation
(E_infer); the skimmer is E_compress.
"""

from __future__ import annotations

import copy
import json

from ccbench.config import SWE_PRUNER as CFG
from ccbench.proxy import messages as M
from ccbench.proxy.methods.observation import ObservationCompressor

PARAM = "context_focus_question"
# Verbatim from swe-pruner/examples/tool_utils_openhands.py.
PARAM_DESCRIPTION = (
    "Optional question for context-aware pruning. Use this to filter large command "
    "outputs for relevant information. Must be a complete, self-contained question "
    "(not keywords/phrases)."
)
BASH_GUIDANCE = """
The meaning of argument `context_focus_question` (Optional):

Use `context_focus_question` to filter large command outputs for relevant information.

**Requirements:**
- Must be a complete, self-contained question (not keywords/phrases)
- Be specific for effective filtering
- Don't include file-level info (filenames, line numbers) - use grep/sed instead

**Good examples:**
- Where is [some logic] implemented in [some class/function]?
- Given [background], what's the [problem]?
- How does the code implement [feature]?

**Bad examples:**
- load_raw function (too vague)
- lines 50-100 of data_loader.py (contains file info)
- fix bug in rwkv6.py (too vague)

**IMPORTANT:** With pruner enabled, prefer `cat -n` or `nl -ba` with context_focus_question to see line numbers. Then you can use `sed` without filtering for more detailed context since you have line number information.

**IMPORTANT:** If the command output is small and important like `ls`, just leave context_focus_question blank.
"""


class SwePruner(ObservationCompressor):
    name = "swe_pruner"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.questions: dict[str, str] = {}  # tool_call_id -> focus question

    def prepare_request(self, body: dict) -> dict:
        tools = body.get("tools")
        if not tools:
            return body
        body = dict(body)
        new_tools = []
        for t in tools:
            fn = (t or {}).get("function") or {}
            if fn.get("name") in CFG["tools"]:
                t = copy.deepcopy(t)
                f = t["function"]
                params = f.setdefault("parameters", {"type": "object", "properties": {}})
                params.setdefault("properties", {})[PARAM] = {
                    "type": "string", "description": PARAM_DESCRIPTION,
                }
                if f.get("name") == "bash":
                    f["description"] = (f.get("description") or "") + "\n" + BASH_GUIDANCE
            new_tools.append(t)
        body["tools"] = new_tools
        return body

    def postprocess_message(self, msg: dict) -> dict:
        tcs = msg.get("tool_calls")
        if not tcs:
            return msg
        msg = dict(msg)
        new = []
        for tc in tcs:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                new.append(tc)
                continue
            if isinstance(args, dict) and PARAM in args:
                q = args.pop(PARAM)
                if isinstance(q, str) and q.strip():
                    self.questions[tc.get("id", "")] = q.strip()
                tc = {**tc, "function": {**fn, "arguments": json.dumps(args)}}
            new.append(tc)
        msg["tool_calls"] = new
        return msg

    def _reinsert_questions(self, messages: list[dict]) -> list[dict]:
        out = messages
        for i, m in enumerate(messages):
            tcs = m.get("tool_calls") if m.get("role") == "assistant" else None
            if not tcs or not any(tc.get("id") in self.questions for tc in tcs):
                continue
            new_tcs = []
            for tc in tcs:
                q = self.questions.get(tc.get("id", ""))
                if q:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = None
                    if isinstance(args, dict) and PARAM not in args:
                        args[PARAM] = q
                        tc = {**tc, "function": {**fn, "arguments": json.dumps(args)}}
                new_tcs.append(tc)
            if out is messages:
                out = list(messages)
            out[i] = {**m, "tool_calls": new_tcs}
        return out

    def compress(self, messages: list[dict]) -> list[dict]:
        return self._reinsert_questions(super().compress(messages))

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        q = self.questions.get(r.call_id)
        if not q or not r.text:
            return None
        res = self.aux("/swe_pruner/prune", {"query": q, "code": r.text,
                                             "threshold": CFG["threshold"]}, kind="prune")
        return res.get("pruned_code") or None

    def finish(self, accept: bool = True) -> dict:
        out = super().finish(accept)
        out["focus_questions"] = len(self.questions)
        return out
