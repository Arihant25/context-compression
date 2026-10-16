"""LongCodeZip (Shi et al., ASE 2025): perplexity-based two-stage code compression.

Applied per observation to code-bearing tool outputs (file reads and shell
output) of at least ``min_tokens`` tokens. The query is the task instruction,
the coarse/fine rate is the method's default 0.5, and the scorer runs in the
aux service on the Spark. No target-model call is made.
"""

from __future__ import annotations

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


class LongCodeZip(ObservationCompressor):
    name = "longcodezip"

    def before_observations(self, messages: list[dict]) -> None:
        self.query = M.task_instruction(messages)

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        if r.tool not in CFG["tools"] or M.count_tokens(r.text) < CFG["min_tokens"]:
            return None
        res = self.aux(
            "/longcodezip/compress",
            {"code": r.text, "query": self.query, "rate": CFG["rate"],
             "language": guess_language(r.tool, r.args)},
            kind="lcz",
        )
        return res.get("compressed_code") or None
