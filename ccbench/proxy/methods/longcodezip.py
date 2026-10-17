"""LongCodeZip (Shi et al., ASE 2025): perplexity-based two-stage code compression.

Applied per observation to code-bearing tool outputs (file reads and shell
output) of at least ``min_tokens`` tokens. The query is the task instruction,
the coarse/fine rate is the method's default 0.5, and the scorer runs in the
aux service on the Spark. No target-model call is made.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from ccbench.config import LONGCODEZIP as CFG
from ccbench.proxy import messages as M
from ccbench.proxy.methods.observation import ObservationCompressor

# LongCodeZip.split_code_by_functions supports these; anything else -> python.
_EXT_LANG = {
    ".py": "python", ".go": "go", ".rs": "rust", ".ts": "typescript", ".tsx": "typescript",
    ".js": "typescript", ".jsx": "typescript", ".mjs": "typescript", ".java": "java",
    ".c": "cpp", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
}


def guess_language(tool: str, args: dict) -> str:
    path = args.get("filePath") or args.get("file_path") or args.get("path") or ""
    if not path and tool == "bash":
        for tok in str(args.get("command", "")).split():
            if PurePosixPath(tok).suffix in _EXT_LANG:
                path = tok
                break
    return _EXT_LANG.get(PurePosixPath(str(path)).suffix.lower(), "python")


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
    """Give kept lines back their original numbers (matched in order); lines that are
    not original code (LongCodeZip's elision markers) stay unnumbered."""
    out, j = [], 0
    for line in compressed.split("\n"):
        k = j
        while k < len(code) and code[k] != line:
            k += 1
        if k < len(code):
            out.append(f"{nums[k]}: {line}")
            j = k + 1
        else:
            out.append(line)
    return out


class LongCodeZip(ObservationCompressor):
    name = "longcodezip"

    def before_observations(self, messages: list[dict]) -> None:
        self.query = M.task_instruction(messages)

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        if r.tool not in CFG["tools"] or M.count_tokens(r.text) < CFG["min_tokens"]:
            return None
        parts = split_numbered(r.text)
        code = "\n".join(parts[2]) if parts else r.text
        res = self.aux(
            "/longcodezip/compress",
            {"code": code, "query": self.query, "rate": CFG["rate"],
             "language": guess_language(r.tool, r.args)},
            kind="lcz",
        )
        out = res.get("compressed_code")
        if not out:
            return None
        if parts:
            head, nums, lines, tail = parts
            return "\n".join([head, *renumber(out, nums, lines), tail])
        return out
