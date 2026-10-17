"""SWE-Pruner (Wang et al., 2026): goal-conditioned line pruning by a 0.6B skimmer.

Each harness gets the SWE-Pruner integration that matches its agent type:
  * mini-swe-agent -> their SWE-bench evaluation (downstream_eval/.../mini-swe-agent--
    with-pruning): system-prompt guidance (templates/pruner.yaml), pruner client with
    min_chars=500 and threshold 0.5, output labels from agents/default.py;
  * OpenCode (tool-calling, like OpenHands) -> their OpenHands integration
    (examples/tool_utils_openhands.py, sweqa/openhands-qa/tool_utils.py): the
    context_focus_question parameter and the bash-description guidance, and the
    OpenHands output labels; threshold 0.5 (paper, App. D.1) and the same min_chars.
The agent fills the optional ``context_focus_question`` argument; the proxy strips it
before the agent's own tool runs it and re-inserts it in the history the model sees
(upstream keeps it in the action). Outputs without a question are untouched.

Cost attribution: the question is produced inside the agent's own generation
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


# From SWE-Pruner's SWE-bench evaluation config
# (downstream_eval/multi_turn/swebench/mini-swe-agent--with-pruning/templates/pruner.yaml):
# the "Context Focus Question" section of system_template and the pruner-specific workflow
# hints of instance_template, verbatim except that the question is a tool-call argument
# here (their text-format agent wrote it in a tag after the bash block). Marked [adapted].
SYSTEM_GUIDANCE = """
## Context Focus Question (Optional)

The `context_focus_question` is an optional field that helps filter large command outputs to show only relevant information.

**Question requirements:**
- question **MUST be a complete, self-contained question** (not keywords or phrases)
- question should be specific enough to filter effectively
- questions should **NOT** contain file-level info (e.g., filenames, line numbers), as the filter model only processes direct command output. For such info, use tools like grep/sed and leave the question blank.
- [adapted] question should be given as the `context_focus_question` argument of the same tool call (bash or read) whose output it filters

### Examples of a good context_focus_question:
- Find where the [some logic] is implemented in the [some class/function]?
- Given [some background], [some problem]?
- Locate the [some logic]?
- How can the code implement [some feature]?
- [some combination of the above, like background + origin problem + current purpose + specific attention area]

### Examples of a bad context_focus_question:
- load_raw function (too vague)
- lines 50-100 of data_loader.py (contains file-level info)
- fix the bug in rwkv6.py (too vague)

Gives some context for the query is better for more effective filtering.

## Recommended Workflow (pruner)
- Analyze the codebase by finding and reading relevant files (with context_focus_question for large outputs like read a whole file)
**HINT**: since we have pruner enabled, prefer reading files fully instead of using grep/find first
**ATTENTION**: pruned code might miss some details, so its **highly recommend** to use `cat -n` or `nl -ba` command with context_focus_question, so you can see the line numbers. If you looked the filtered output and need more context, you can always use `sed` without context_focus_question to read more lines before/after the relevant lines.
- [adapted] If you set a context_focus_question, the output will be filtered accordingly; for output that need not be filtered (e.g. `ls`), leave it out.
"""


MIN_CHARS = 500  # mini-swe-agent--with-pruning pruner config (templates/pruner.yaml)

# Output labels, verbatim from each integration.
LABELS = {
    "mswea": {  # mini-swe-agent--with-pruning/src/minisweagent/agents/default.py
        "pruned": "Filtered some unrelevant parts judged by your context_focus_question, good try! Filtered Output:\n",
        "kept": "All outputs are judged as relevent! Output:\n",
        "error": "[Pruner Error]: {err}\n\nOriginal Output:\n{text}",
    },
    "opencode": {  # sweqa/openhands-qa/tool_utils.py (OpenHands integration)
        "pruned": "Filtered some outputs, good try! Pruned output: \n",
        "kept": "All outputs are judged relevant. Raw output: \n",
        "error": "[Pruner Error]: {err}\n\nOriginal Output:\n{text}",
    },
}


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
                if f.get("name") == "bash" and self.harness != "mswea":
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

    def _with_guidance(self, messages: list[dict]) -> list[dict]:
        """Append the evaluation's focus-question guidance to the system prompt."""
        out = list(messages)
        if out and out[0].get("role") == "system":
            out[0] = M.set_text(out[0], M.get_text(out[0]).rstrip() + "\n" + SYSTEM_GUIDANCE)
        else:
            out.insert(0, {"role": "system", "content": SYSTEM_GUIDANCE.strip()})
        return out

    def compress(self, messages: list[dict]) -> list[dict]:
        out = self._reinsert_questions(super().compress(messages))
        return self._with_guidance(out) if self.harness == "mswea" else out

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        q = self.questions.get(r.call_id)
        if not q or not r.text:
            return None  # no question: output untouched, unlabelled (as upstream)
        lab = LABELS["mswea" if self.harness == "mswea" else "opencode"]
        if len(r.text) <= MIN_CHARS:  # upstream client returns the code unpruned
            return lab["kept"] + r.text
        try:
            res = self.aux("/swe_pruner/prune", {"query": q, "code": r.text,
                                                 "threshold": CFG["threshold"]}, kind="prune")
        except Exception as e:
            return lab["error"].format(err=repr(e)[:300], text=r.text)
        if res.get("error"):
            return lab["error"].format(err=res["error"], text=r.text)
        pruned = res.get("pruned_code")
        if pruned is None or res.get("left_tokens") == res.get("origin_tokens"):
            return lab["kept"] + r.text
        return lab["pruned"] + pruned

    def finish(self, accept: bool = True) -> dict:
        out = super().finish(accept)
        out["focus_questions"] = len(self.questions)
        return out
