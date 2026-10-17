"""Auxiliary compressor service, run on the DGX Spark next to vLLM.

Hosts the GPU-side compressor models so their energy shows up on the Spark's
NVML GPU-rail channel:
  POST /swe_pruner/prune          SWE-Pruner skimmer (ayanami-kitasan/code-pruner)
  POST /longcodezip/compress      LongCodeZip with its perplexity scorer

Requests are serialised with one lock (one GPU, one trial at a time).
Runs inside the vLLM container (scripts/spark_aux.sh), which already ships a
CUDA build of torch/transformers for GB10.
"""

from __future__ import annotations

import argparse
import os
import threading
import time

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ccbench aux")
_lock = threading.Lock()
_models: dict[str, object] = {}


def _load_pruner():
    if "pruner" not in _models:
        try:
            import flash_attn  # noqa: F401
        except ImportError:  # no aarch64 wheel: fall back to SDPA attention
            from swe_pruner import model_structure

            model_structure.TokenScorer.__init__.__kwdefaults__["attn_implementation"] = "sdpa"
        from huggingface_hub import snapshot_download
        from swe_pruner.prune_wrapper import SwePrunerForCodePruning

        path = snapshot_download(os.environ.get("SWE_PRUNER_MODEL", "ayanami-kitasan/code-pruner"))
        _models["pruner"] = SwePrunerForCodePruning.from_pretrained(path)
    return _models["pruner"]


def _load_lcz():
    if "lcz" not in _models:
        from longcodezip import LongCodeZip

        _models["lcz"] = LongCodeZip(
            # LongCodeZip's default scorer (GPTQ via gptqmodel Marlin kernels)
            model_name=os.environ.get("LCZ_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4"))
    return _models["lcz"]


class PruneIn(BaseModel):
    query: str
    code: str
    threshold: float = 0.5


class LczIn(BaseModel):
    code: str
    query: str = ""
    rate: float = 0.5
    language: str = "python"
    fine_ratio: float | None = None
    importance_beta: float = 0.5
    use_knapsack: bool = True


@app.get("/health")
def health() -> dict:
    return {"ok": True, "loaded": list(_models)}


@app.post("/swe_pruner/prune")
def prune(req: PruneIn) -> dict:
    from swe_pruner.prune_wrapper import PruneRequest

    with _lock:
        model = _load_pruner()
        t0 = time.time()
        res = model.prune(PruneRequest(query=req.query, code=req.code, threshold=req.threshold))
        dt = time.time() - t0
    return {"pruned_code": res.pruned_code, "score": res.score, "elapsed_s": dt,
            "origin_tokens": res.origin_token_cnt, "left_tokens": res.left_token_cnt,
            "error": getattr(res, "error_msg", None)}


@app.post("/longcodezip/compress")
def lcz(req: LczIn) -> dict:
    with _lock:
        model = _load_lcz()
        t0 = time.time()
        res = model.compress_code_file(code=req.code, query=req.query, instruction="",
                                       rate=req.rate, language=req.language,
                                       fine_ratio=req.fine_ratio,
                                       importance_beta=req.importance_beta,
                                       use_knapsack=req.use_knapsack)
        dt = time.time() - t0
    return {"compressed_code": res["compressed_code"], "elapsed_s": dt,
            "origin_tokens": res.get("original_tokens"), "left_tokens": res.get("compressed_tokens")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--preload", default="pruner,lcz")
    a = ap.parse_args()
    for name in filter(None, a.preload.split(",")):
        {"pruner": _load_pruner, "lcz": _load_lcz}[name]()
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
