"""LongCodeZip (Shi et al., ASE 2025): perplexity-based two-stage code compression.

The paper evaluates single-turn code tasks; the closest agentic analogue is a file
read. Applied to code-file reads (OpenCode ``read``; ``cat``/``nl``/``sed -n`` of a
source file in bash) in one of LongCodeZip's supported languages, when the code is
longer than the budget B. Settings are the paper's code-completion setting
(B=2048, rate=B/n, R_fine=0.8, beta=0.5, knapsack) with LongCodeZip's default GPTQ
scorer; the query is the task statement, kept short like the paper's queries.
OpenCode's line-number prefixes are removed before compression and restored after.
No target-model call is made.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from ccbench.config import LONGCODEZIP as CFG
from ccbench.proxy import messages as M
from ccbench.proxy.methods.observation import ObservationCompressor

# LongCodeZip.split_code_by_functions supports these; other files are not compressed.
_EXT_LANG = {
    ".py": "python", ".go": "go", ".rs": "rust", ".ts": "typescript", ".tsx": "typescript",
    ".js": "typescript", ".jsx": "typescript", ".mjs": "typescript", ".java": "java",
    ".c": "cpp", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
}


_READ_CMD = re.compile(r"^\s*(cat|nl|sed\s+-n)\b")


def guess_language(tool: str, args: dict) -> str | None:
    path = args.get("filePath") or args.get("file_path") or args.get("path") or ""
    if not path and tool == "bash":
        if not _READ_CMD.match(str(args.get("command", ""))):
            return None
        for tok in str(args.get("command", "")).split():
            if PurePosixPath(tok).suffix in _EXT_LANG:
                path = tok
                break
    return _EXT_LANG.get(PurePosixPath(str(path)).suffix.lower())


_NUMBERED = re.compile(r"^(\d+): ?(.*)$")


def split_numbered(text: str) -> tuple[str, list[str], list[str], str] | None:
    """OpenCode's read tool returns ``<path>..<content>`` with ``N: `` before every
    line. LongCodeZip's function splitter anchors at line start, so it must see bare
    code. Returns (head, numbers, code_lines, tail) or None if not in that format."""
    lines = text.split("\n")
    try:
        start = lines.index("<content>") + 1
    except ValueError:
        return None
    end = start
    nums, code = [], []
    while end < len(lines):
        m = _NUMBERED.match(lines[end])
        if not m:
            break
        nums.append(m.group(1))
        code.append(m.group(2))
        end += 1
    if len(code) < 2:
        return None
    return "\n".join(lines[:start]), nums, code, "\n".join(lines[end:])


def renumber(compressed: str, nums: list[str], code: list[str]) -> list[str]:
    """Give kept lines back their original numbers (difflib alignment, robust to repeated
    lines); lines that are not original code (elision markers) stay unnumbered."""
    import difflib

    out_lines = compressed.split("\n")
    mapping: dict[int, int] = {}
    sm = difflib.SequenceMatcher(a=out_lines, b=code, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            mapping[blk.a + k] = blk.b + k
    return [f"{nums[mapping[i]]}: {line}" if i in mapping else line
            for i, line in enumerate(out_lines)]


class LongCodeZip(ObservationCompressor):
    name = "longcodezip"

    def before_observations(self, messages: list[dict]) -> None:
        self.query = M.truncate_tokens(self.task_text(messages), CFG["query_tokens"])

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        if r.tool not in ("read", "bash"):
            return None
        lang = guess_language(r.tool, r.args)
        if lang is None:
            return None
        parts = split_numbered(r.text)
        code = "\n".join(parts[2]) if parts else r.text
        n = M.count_tokens(code)
        if n <= CFG["budget_tokens"]:
            return None
        res = self.aux(
            "/longcodezip/compress",
            {"code": code, "query": self.query, "rate": min(1.0, CFG["budget_tokens"] / n),
             "language": lang, "fine_ratio": CFG["fine_ratio"],
             "importance_beta": CFG["importance_beta"], "use_knapsack": CFG["use_knapsack"]},
            kind="lcz",
        )
        out = res.get("compressed_code")
        if not out:
            return None
        if parts:
            head, nums, lines, tail = parts
            return "\n".join([head, *renumber(out, nums, lines), tail])
        return out
