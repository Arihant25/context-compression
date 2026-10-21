from __future__ import annotations

import asyncio
import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from ccbench import config as C
from ccbench.proxy import server as S
from tests.conftest import make_history

mock = FastAPI()
SEEN: list[dict] = []


@mock.post("/v1/chat/completions")
async def completions(req: Request):
    body = await req.json()
    SEEN.append(body)

    async def gen():
        def c(delta, fr=None):
            return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": fr}]}) + "\n\n"
        yield c({"role": "assistant", "content": "Let me "})
        yield c({"content": "look."})
        yield c({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                 "function": {"name": "bash", "arguments": '{"command": "ls",'}}]})
        yield c({"tool_calls": [{"index": 0, "function": {"arguments": ' "context_focus_question": "What files exist?"}'}}]})
        yield c({}, "tool_calls")
        yield "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 321, "completion_tokens": 9}}) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@mock.post("/tokenize")
async def tokenize(req: Request):
    return {"count": 999}


async def _roundtrip(tmp_path, method: str):
    SEEN.clear()
    C.VLLM_URL = "http://mock"
    S._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock")
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app), base_url="http://proxy")
    r = await proxy.post("/admin/trials", json={
        "trial_id": "T1", "method": method, "model": "qwen36-35b-a3b",
        "trial_dir": str(tmp_path / "trial"), "run_dir": str(tmp_path / "run")})
    assert r.status_code == 200
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}}}}]
    body = {"model": "qwen36-35b-a3b", "stream": True, "messages": make_history(4), "tools": tools,
            "temperature": 0.0, "max_tokens": 999999}
    r = await proxy.post("/t/T1/v1/chat/completions", json=body)
    assert r.status_code == 200
    chunks = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
    await asyncio.sleep(0.05)
    summary = (await proxy.post("/admin/trials/T1/finish")).json()
    log = [json.loads(l) for l in (tmp_path / "trial" / "proxy.jsonl").read_text().splitlines()]
    return chunks, summary, log


async def test_proxy_baseline_roundtrip(tmp_path):
    chunks, summary, log = await _roundtrip(tmp_path, "baseline")
    up = SEEN[0]
    # held-constant settings enforced over OpenCode's request
    assert up["temperature"] == 0.7 and up["top_k"] == 20 and up["presence_penalty"] == 1.5
    assert up["chat_template_kwargs"] == {"enable_thinking": False}
    assert up["max_tokens"] == C.MAX_OUTPUT_TOKENS and up["stream"] is True
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == "Let me look."
    tcs = [tc for c in chunks if c["choices"] for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert tcs[0]["function"]["name"] == "bash"
    assert json.loads(tcs[0]["function"]["arguments"])["command"] == "ls"
    assert chunks[-1]["usage"]["prompt_tokens"] == 321
    rec = log[0]
    assert rec["kind"] == "agent" and rec["turn"] == 1
    assert rec["compress_start"] <= rec["compress_end"] <= rec["infer_start"] <= rec["first_token"] <= rec["infer_end"]
    assert rec["compressed"] is False and rec["orig_prompt_tokens"] == 321
    assert summary["turns"] == 1 and summary["accepted"] is True


async def test_proxy_swe_pruner_strips_focus_question(tmp_path):
    chunks, summary, log = await _roundtrip(tmp_path, "swe_pruner")
    assert "context_focus_question" in SEEN[0]["tools"][0]["function"]["parameters"]["properties"]
    tcs = [tc for c in chunks if c["choices"] for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert json.loads(tcs[0]["function"]["arguments"]) == {"command": "ls"}
    assert summary["method_stats"]["focus_questions"] == 1


async def test_compressor_fault_falls_back_and_is_logged(tmp_path, monkeypatch):
    from ccbench.proxy.methods.obs_masking import ObservationMasking

    def boom(self, messages):
        raise RuntimeError("compressor died")

    monkeypatch.setattr(ObservationMasking, "compress", boom)
    chunks, summary, log = await _roundtrip(tmp_path, "obs_masking")
    assert any(c["choices"] for c in chunks)  # agent still got an answer
    errs = [e for e in log[0]["sub_events"] if e["kind"] == "compress_error"]
    assert errs and "compressor died" in errs[0]["error"]
    assert SEEN[0]["messages"] == make_history(4)


async def test_slow_generation_streams_keepalives(tmp_path, monkeypatch):
    import ccbench.proxy.server as S2

    orig = S2._stream_upstream

    async def slow(up):
        await asyncio.sleep(0.35)
        return await orig(up)

    monkeypatch.setattr(S2, "_stream_upstream", slow)
    monkeypatch.setattr(S2, "HEARTBEAT_S", 0.1)
    C.VLLM_URL = "http://mock"
    S2._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock")
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S2.app), base_url="http://proxy")
    await proxy.post("/admin/trials", json={"trial_id": "T2", "method": "baseline", "model": "qwen36-35b-a3b",
                                            "trial_dir": str(tmp_path / "t"), "run_dir": str(tmp_path / "r")})
    r = await proxy.post("/t/T2/v1/chat/completions", json={
        "stream": True, "messages": make_history(2),
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]})
    lines = r.text.splitlines()
    assert sum(1 for l in lines if l.startswith(": keep-alive")) >= 2
    assert lines.index(next(l for l in lines if l.startswith("data: {"))) > 0  # keep-alives come first
    assert any('"tool_calls"' in l for l in lines) and lines[-2] == "data: [DONE]"


async def test_finish_cancels_inflight_generation(tmp_path, monkeypatch):
    import time as _time

    import ccbench.proxy.server as S3

    async def hang(up):
        await asyncio.sleep(30)

    monkeypatch.setattr(S3, "_stream_upstream", hang)
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S3.app), base_url="http://proxy")
    await proxy.post("/admin/trials", json={"trial_id": "T3", "method": "baseline", "model": "qwen36-35b-a3b",
                                            "trial_dir": str(tmp_path / "t"), "run_dir": str(tmp_path / "r")})
    req = asyncio.create_task(proxy.post("/t/T3/v1/chat/completions", json={
        "messages": make_history(2),
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]}))
    await asyncio.sleep(0.2)
    t0 = _time.time()
    summary = (await proxy.post("/admin/trials/T3/finish", params={"accept": "false"})).json()
    assert _time.time() - t0 < 5 and summary["accepted"] is False
    log = [json.loads(l) for l in (tmp_path / "t" / "proxy.jsonl").read_text().splitlines()]
    assert log[-1]["aborted"] == "client_disconnected" and log[-1]["infer_end"] >= log[-1]["infer_start"]
    req.cancel()


async def test_slow_nonstreaming_gets_whitespace_keepalive(tmp_path, monkeypatch):
    import ccbench.proxy.server as S4

    orig = S4._stream_upstream

    async def slow(up):
        await asyncio.sleep(0.35)
        return await orig(up)

    monkeypatch.setattr(S4, "_stream_upstream", slow)
    monkeypatch.setattr(S4, "HEARTBEAT_S", 0.1)
    C.VLLM_URL = "http://mock"
    S4._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock")
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S4.app), base_url="http://proxy")
    await proxy.post("/admin/trials", json={"trial_id": "T4", "method": "baseline", "model": "qwen36-35b-a3b",
                                            "trial_dir": str(tmp_path / "t"), "run_dir": str(tmp_path / "r")})
    r = await proxy.post("/t/T4/v1/chat/completions", json={
        "messages": make_history(2),
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]})
    assert r.text.startswith("  ")  # keep-alive whitespace came first
    d = r.json()  # and the body still parses as a normal completion
    assert d["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"


async def test_transport_error_is_logged_and_turn_not_consumed(tmp_path, monkeypatch):
    import ccbench.proxy.server as S5

    async def broken(up):
        raise httpx.ReadError("tunnel dropped")

    monkeypatch.setattr(S5, "_stream_upstream", broken)
    monkeypatch.setattr(C, "UPSTREAM_RETRY_S", 0)  # link down for longer than the retry window
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S5.app), base_url="http://proxy")
    await proxy.post("/admin/trials", json={"trial_id": "T5", "method": "baseline", "model": "qwen36-35b-a3b",
                                            "trial_dir": str(tmp_path / "t"), "run_dir": str(tmp_path / "r")})
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    r = await proxy.post("/t/T5/v1/chat/completions", json={"messages": make_history(2), "tools": tools})
    assert r.status_code == 502
    s = (await proxy.post("/admin/trials/T5/finish")).json()
    assert s["turns"] == 0 and s["transport_errors"] == 1
    rec = json.loads((tmp_path / "t" / "proxy.jsonl").read_text().splitlines()[0])
    assert "transport error" in rec["error"]["body"] and rec["infer_end"] >= rec["infer_start"]


async def test_only_allowlisted_fields_reach_vllm(tmp_path):
    SEEN.clear()
    C.VLLM_URL = "http://mock"
    S._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock")
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app), base_url="http://proxy")
    await proxy.post("/admin/trials", json={"trial_id": "T6", "method": "baseline", "model": "gemma4-26b-a4b",
                                            "trial_dir": str(tmp_path / "t"), "run_dir": str(tmp_path / "r")})
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    await proxy.post("/t/T6/v1/chat/completions", json={
        "messages": make_history(2), "tools": tools, "frequency_penalty": 2.0, "seed": 7,
        "top_p": 0.1, "logprobs": True})
    up = SEEN[0]
    assert "frequency_penalty" not in up and "seed" not in up and "logprobs" not in up
    assert up["top_p"] == 0.95 and up["top_k"] == 64 and up["tools"] == tools


async def test_failing_method_finish_is_reported_and_trial_can_reregister(tmp_path, monkeypatch):
    """A method that fails in finish() (e.g. TACO unable to save its rule pool) must be
    reported, not crash the proxy, and must not block re-registering the trial."""
    from ccbench.proxy.methods.base import Baseline

    def boom(self, accept=True):
        raise FileExistsError("pool save failed")

    monkeypatch.setattr(Baseline, "finish", boom)
    chunks, summary, log = await _roundtrip(tmp_path, "baseline")
    assert summary["method_error"] and "pool save failed" in summary["method_error"]
    assert summary["method_stats"] is None
    monkeypatch.undo()
    chunks, summary, log = await _roundtrip(tmp_path, "baseline")  # same trial id again
    assert summary["method_error"] is None


async def _one_call_with_upstream(tmp_path, monkeypatch, tid, upstream):
    import ccbench.proxy.server as S7

    monkeypatch.setattr(S7, "_stream_upstream", upstream)
    monkeypatch.setattr(S7.asyncio, "sleep", _no_sleep)
    proxy = httpx.AsyncClient(transport=httpx.ASGITransport(app=S7.app), base_url="http://proxy")
    await proxy.post("/admin/trials", json={"trial_id": tid, "method": "baseline", "model": "qwen36-35b-a3b",
                                            "trial_dir": str(tmp_path / "t"), "run_dir": str(tmp_path / "r")})
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    r = await proxy.post(f"/t/{tid}/v1/chat/completions", json={"messages": make_history(2), "tools": tools})
    s = (await proxy.post(f"/admin/trials/{tid}/finish")).json()
    rec = json.loads((tmp_path / "t" / "proxy.jsonl").read_text().splitlines()[0])
    return r, s, rec


_REAL_SLEEP = asyncio.sleep


async def _no_sleep(s):  # retry back-off without waiting
    await _REAL_SLEEP(0)


async def test_transient_link_failure_is_retried_transparently(tmp_path, monkeypatch):
    calls = []

    async def flaky(up):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
                "usage": {"prompt_tokens": 5, "completion_tokens": 1}, "first_token": None,
                "reasoning_chars": 0}

    r, s, rec = await _one_call_with_upstream(tmp_path, monkeypatch, "T8", flaky)
    assert r.status_code == 200 and len(calls) == 2
    assert s["transport_errors"] == 0 and s["upstream_retries"] == 1 and s["turns"] == 1
    (retry,) = rec["upstream_retries"]
    assert "RemoteProtocolError" in retry["error"] and retry["end"] <= rec["infer_start"]
    assert "error" not in rec


async def test_stall_is_not_retried(tmp_path, monkeypatch):
    calls = []

    async def stalled(up):
        calls.append(1)
        raise httpx.ReadTimeout("no output")

    r, s, rec = await _one_call_with_upstream(tmp_path, monkeypatch, "T9", stalled)
    assert r.status_code == 502 and len(calls) == 1
    assert s["transport_errors"] == 1 and s["upstream_retries"] == 0
