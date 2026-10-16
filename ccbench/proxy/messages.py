"""Helpers for OpenAI-format chat histories as sent by OpenCode.

OpenCode (via @ai-sdk/openai-compatible) re-sends the whole history on every
turn: system, user instruction, then alternating assistant messages (with
``tool_calls``) and ``tool`` result messages. Content may be a plain string or
a list of ``{"type": "text", "text": ...}`` parts.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable


def get_text(msg: dict) -> str:
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
    )


def set_text(msg: dict, text: str) -> dict:
    """Return a copy of ``msg`` whose text content is ``text``."""
    out = dict(msg)
    out["content"] = text
    return out


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Model-agnostic token estimate (o200k), used only for method thresholds.

    Reported token counts come from vLLM's own usage fields.
    """
    if not text:
        return 0
    return len(_encoding().encode(text, disallowed_special=()))


@dataclass
class ToolResult:
    index: int  # position in messages
    call_id: str
    tool: str
    args: dict
    text: str


def tool_calls_by_id(messages: list[dict]) -> dict[str, tuple[str, dict]]:
    calls: dict[str, tuple[str, dict]] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_raw": fn.get("arguments")}
            calls[tc.get("id", "")] = (fn.get("name", ""), args if isinstance(args, dict) else {"_raw": args})
    return calls


def tool_results(messages: list[dict]) -> list[ToolResult]:
    calls = tool_calls_by_id(messages)
    out = []
    for i, m in enumerate(messages):
        if m.get("role") != "tool":
            continue
        cid = m.get("tool_call_id", "")
        tool, args = calls.get(cid, ("", {}))
        out.append(ToolResult(i, cid, tool, args, get_text(m)))
    return out


def unwrap_observation(text: str) -> tuple[str, Callable[[str], str]]:
    """Split a harness's observation envelope from the raw command output.

    mini-swe-agent renders bash results as JSON ({"returncode", "output"} or,
    above 10k chars, {"returncode", "output_head", "output_tail", ...}).
    Line-based compressors must see the real output, so they get the inner
    text and the result is re-wrapped in the same envelope. OpenCode results
    are plain text and pass through unchanged.
    """
    s = text.lstrip()
    if s.startswith("{") and '"returncode"' in s[:200]:
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "returncode" in obj:
            if isinstance(obj.get("output"), str):
                def rewrap(new: str, obj=obj) -> str:
                    return json.dumps({**obj, "output": new}, indent=2)
                return obj["output"], rewrap
            if isinstance(obj.get("output_head"), str):
                inner = (obj["output_head"] + f"\n[... {obj.get('elided_chars', '?')} chars elided ...]\n"
                         + obj.get("output_tail", ""))
                keep = {k: v for k, v in obj.items() if k not in ("output_head", "output_tail")}

                def rewrap(new: str, keep=keep) -> str:
                    return json.dumps({**keep, "output": new}, indent=2)
                return inner, rewrap
    return text, lambda new: new


def command_string(tool: str, args: dict) -> str:
    """A shell-like rendering of a tool call, used as TACO's ``command``."""
    if tool == "bash":
        return str(args.get("command", ""))
    parts = [tool] + [f"{k}={v}" for k, v in args.items() if k != "content"]
    return " ".join(str(p) for p in parts)


def task_instruction(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            return get_text(m)
    return ""


@dataclass
class Step:
    """One agent step: an assistant message plus the tool results that answer it."""

    key: str  # stable id: first tool_call id, else a content hash
    indices: list[int]  # message positions (assistant first)


def steps(messages: list[dict]) -> list[Step]:
    out: list[Step] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") != "assistant":
            i += 1
            continue
        idx = [i]
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            idx.append(j)
            j += 1
        tcs = m.get("tool_calls") or []
        key = tcs[0].get("id") if tcs else "h" + hashlib.sha1(get_text(m).encode()).hexdigest()[:12]
        out.append(Step(key=key, indices=idx))
        i = j
    return out


def render_step(messages: list[dict], step: Step, idx: int) -> str:
    """AgentDiet's XML serialisation of a step (traj_analyzer.extract_step_into_traj)."""
    out = [f'<step id="{idx}">']
    for k in step.indices:
        m = messages[k]
        text = get_text(m)
        if m.get("role") == "assistant":
            if text.strip():
                out.append(f"<think>{text}</think>")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out.append(f'<call tool="{fn.get("name", "")}">{(fn.get("arguments") or "").strip()}</call>')
        elif text.strip():
            out.append(f"<result>{text}</result>")
    out.append("</step>")
    return "\n".join(out)


def deep_copy(messages: list[dict]) -> list[dict]:
    return copy.deepcopy(messages)
