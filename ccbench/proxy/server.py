"""OpenAI-compatible compression proxy between OpenCode and vLLM.

OpenCode is configured with ``baseURL = http://<host>:<port>/t/<trial_id>/v1``.
The orchestrator registers each trial (its method, model and output dir)
before launching Harbor, and finishes it afterwards.

Every request of a trial is serialised (one in flight per trial), so phases
never overlap. For each request the proxy records wall-clock phase boundaries
that are later integrated against the Zeus GPU power timeline:

  compress_start .. compress_end              method.compress() incl. aux/LLM sub-calls
  infer_start .. first_token .. infer_end     the target-model call

and, when Zeus can read RAPL on this host, per-phase CPU energy windows.

Run:  uv run python -m ccbench.proxy.server
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ccbench import config as C
from ccbench.energy.cpu import CpuMeter
from ccbench.proxy import messages as M
from ccbench.proxy.methods import Method, MethodContext, build

log = logging.getLogger("ccbench.proxy")

app = FastAPI(title="ccbench proxy")
_client: httpx.AsyncClient | None = None
_cpu: CpuMeter | None = None


def http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=10.0, read=C.UPSTREAM_STALL_S))
    return _client


def cpu() -> CpuMeter:
    global _cpu
    if _cpu is None:
        _cpu = CpuMeter()
    return _cpu


@dataclass
class Trial:
    trial_id: str
    method_name: str
    model: C.ModelSpec
    trial_dir: Path
    method: Method
    meta: dict
    created: float = field(default_factory=time.time)
    turn: int = 0
    calls: int = 0
    censored: str | None = None
    errors: int = 0
    transport_errors: int = 0  # proxy <-> vLLM failures (infrastructure, not agent behaviour)
    upstream_retries: int = 0  # transient link failures retried transparently
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    inflight: set = field(default_factory=set)  # running _handle tasks
    gap_open: bool = False  # a CPU window is open between a response and the next request
    cpu_gap_j: float | None = None

    @property
    def log_path(self) -> Path:
        return self.trial_dir / "proxy.jsonl"

    def log(self, rec: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


TRIALS: dict[str, Trial] = {}


# ----------------------------------------------------------------------------
# Admin API (used by the orchestrator)
# ----------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict:
    return {"ok": True, "trials": list(TRIALS), "upstream": C.VLLM_URL, "cpu_energy": cpu().enabled}


@app.post("/admin/trials")
async def register(req: Request) -> dict:
    b = await req.json()
    tid, method_name, model_key = b["trial_id"], b["method"], b["model"]
    if tid in TRIALS:  # stale registration from an interrupted attempt: discard it
        await _finish(tid, accept=False)
    for key in (f"{tid}:trial", f"{tid}:gap"):  # windows left open by a failed finish
        cpu().discard(key)
    trial_dir, run_dir = Path(b["trial_dir"]), Path(b["run_dir"])
    trial_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = C.MODELS[model_key]
    ctx = MethodContext(model=spec, upstream_url=b.get("upstream_url", C.VLLM_URL),
                        aux_url=b.get("aux_url", C.AUX_URL), trial_id=tid,
                        trial_dir=trial_dir, run_dir=run_dir, meta=b.get("meta", {}))
    method = await asyncio.to_thread(build, method_name, ctx)
    TRIALS[tid] = Trial(tid, method_name, spec, trial_dir, method, b.get("meta", {}))
    cpu().begin(f"{tid}:trial")
    return {"ok": True, "trial_id": tid}


@app.get("/admin/trials/{tid}")
async def status(tid: str) -> dict:
    """Read-only view used to classify the trial before finish() decides acceptance."""
    t = TRIALS.get(tid)
    if t is None:
        raise HTTPException(404, f"unknown trial {tid}")
    return {"trial_id": tid, "turns": t.turn, "censored": t.censored,
            "transport_errors": t.transport_errors}


@app.post("/admin/trials/{tid}/finish")
async def finish(tid: str, accept: bool = True) -> dict:
    if tid not in TRIALS:
        raise HTTPException(404, f"unknown trial {tid}")
    return await _finish(tid, accept)


async def _finish(tid: str, accept: bool) -> dict:
    t = TRIALS[tid]
    # The agent has exited: abort anything it left running (e.g. a runaway
    # generation from a killed client) instead of waiting on it.
    for task in list(t.inflight):
        task.cancel()
    if t.inflight:
        await asyncio.wait(t.inflight, timeout=60)
    async with t.lock:
        TRIALS.pop(tid, None)
        if t.gap_open:  # the trailing gap is setup/verification time, not agent time
            cpu().end(f"{tid}:gap")
            t.gap_open = False
        method_error = None
        try:
            summary = await asyncio.to_thread(t.method.finish, accept)
        except Exception as e:  # noqa: BLE001 - reported; the orchestrator invalidates the trial
            summary, method_error = None, repr(e)[:2000]
            log.exception("method %s failed to finish trial %s", t.method_name, tid)
    out = {"trial_id": tid, "method": t.method_name, "turns": t.turn, "calls": t.calls,
           "censored": t.censored, "errors": t.errors, "transport_errors": t.transport_errors,
           "upstream_retries": t.upstream_retries, "accepted": accept, "cpu_gap_j": round(t.cpu_gap_j, 3) if t.cpu_gap_j is not None else None,
           "cpu_trial_j": cpu().end(f"{tid}:trial"), "method_stats": summary,
           "method_error": method_error}
    (t.trial_dir / "proxy_summary.json").write_text(json.dumps(out, indent=2))
    return out


# ----------------------------------------------------------------------------
# OpenAI surface
# ----------------------------------------------------------------------------
def _trial(tid: str) -> Trial:
    t = TRIALS.get(tid)
    if t is None:
        raise HTTPException(404, f"trial {tid} is not registered with the proxy")
    return t


@app.get("/t/{tid}/v1/models")
async def models(tid: str) -> dict:
    t = _trial(tid)
    return {"object": "list", "data": [{"id": t.model.key, "object": "model", "owned_by": "ccbench"}]}


# Request fields forwarded from the agent; everything else (sampling knobs, penalties,
# seeds, logprobs, ...) is dropped so both harnesses get exactly the held-constant settings.
FORWARDED_FIELDS = ("tools", "tool_choice", "parallel_tool_calls", "stop", "response_format")


def _upstream_body(t: Trial, body: dict, messages: list[dict]) -> dict:
    up = {k: body[k] for k in FORWARDED_FIELDS if k in body}
    requested = body.get("max_tokens") or body.get("max_completion_tokens") or C.MAX_OUTPUT_TOKENS
    up.update(
        model=t.model.key,
        messages=messages,
        max_tokens=min(int(requested), C.MAX_OUTPUT_TOKENS),
        stream=True,
        stream_options={"include_usage": True},
        **t.model.sampling,
        **t.model.no_think,
    )
    return up


async def _stream_upstream(up: dict) -> dict:
    """Consume vLLM's SSE stream; return the assembled message and timings."""
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish_reason = None
    usage: dict = {}
    first_token = None
    async with http().stream("POST", f"{C.VLLM_URL}/v1/chat/completions", json=up) as r:
        if r.status_code != 200:
            text = (await r.aread()).decode("utf-8", "replace")
            return {"error": {"status": r.status_code, "body": text[:4000]}}
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                return {"error": {"status": 502, "body": f"malformed upstream chunk: {data[:500]}"}}
            if chunk.get("error"):
                return {"error": {"status": 502, "body": json.dumps(chunk["error"])[:4000]}}
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                got = False
                if d.get("content"):
                    content.append(d["content"])
                    got = True
                rc = d.get("reasoning_content") or d.get("reasoning")
                if rc:
                    reasoning.append(rc)
                    got = True
                for tc in d.get("tool_calls") or []:
                    got = True
                    slot = tool_calls.setdefault(tc.get("index", 0), {
                        "id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                if got and first_token is None:
                    first_token = time.time()
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    if finish_reason is None:
        return {"error": {"status": 502, "body": "upstream stream ended without finish_reason"}}
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    calls = [tool_calls[i] for i in sorted(tool_calls)]
    for c in calls:
        c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:24]}"
    if calls:
        msg["tool_calls"] = calls
    return {"message": msg, "finish_reason": finish_reason, "usage": usage,
            "first_token": first_token, "reasoning_chars": sum(map(len, reasoning))}


def _sse(model: str, msg: dict, finish_reason: str, usage: dict):
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

    def chunk(delta: dict | None, fr: str | None = None, usage_: dict | None = None) -> bytes:
        o: dict[str, Any] = {"id": cid, "object": "chat.completion.chunk", "created": created,
                             "model": model,
                             "choices": [] if delta is None else
                             [{"index": 0, "delta": delta, "finish_reason": fr}]}
        if usage_ is not None:
            o["usage"] = usage_
        return f"data: {json.dumps(o)}\n\n".encode()

    async def gen():
        yield chunk({"role": "assistant", "content": msg.get("content") or ""})
        for i, tc in enumerate(msg.get("tool_calls") or []):
            yield chunk({"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                         "function": tc["function"]}]})
        yield chunk({}, finish_reason)
        if usage:
            yield chunk(None, usage_=usage)
        yield b"data: [DONE]\n\n"

    return gen()


def _completion(model: str, msg: dict, finish_reason: str, usage: dict) -> dict:
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": usage}


def _respond(want_stream: bool, model: str, msg: dict, finish_reason: str, usage: dict):
    if want_stream:
        return StreamingResponse(_sse(model, msg, finish_reason, usage), media_type="text/event-stream")
    return JSONResponse(_completion(model, msg, finish_reason, usage))


async def _count_prompt_tokens(t: Trial, body: dict, messages: list[dict]) -> int | None:
    """Token count of the *uncompressed* request (original messages and tool schema)."""
    try:
        r = await http().post(f"{C.VLLM_URL}/tokenize", json={
            "model": t.model.key, "messages": messages, "tools": body.get("tools"),
            "add_generation_prompt": True, **t.model.no_think})
        return r.json().get("count") if r.status_code == 200 else None
    except Exception:
        return None


HEARTBEAT_S = 5.0  # SSE keep-alive interval while compressing/generating


def _gap_close(t: Trial) -> None:
    if t.gap_open:
        j = cpu().end(f"{t.trial_id}:gap")
        if j is not None:
            t.cpu_gap_j = (t.cpu_gap_j or 0.0) + j
        t.gap_open = False


def _gap_open(t: Trial) -> None:
    if cpu().enabled and not t.gap_open:
        cpu().begin(f"{t.trial_id}:gap")
        t.gap_open = True


async def _handle(t: Trial, body: dict, t_recv: float) -> tuple:
    """Serve one request. Returns ("ok", msg, finish_reason, usage) or
    ("error", status, message). Cancelled if the client disconnects, which
    also aborts the upstream generation (and is logged, so its energy counts)."""
    tid = t.trial_id
    is_agent = bool(body.get("tools"))
    async with t.lock:
        _gap_close(t)
        try:
            return await _handle_locked(t, body, t_recv, tid, is_agent)
        finally:
            _gap_open(t)


async def _handle_locked(t: Trial, body: dict, t_recv: float, tid: str, is_agent: bool) -> tuple:
    if True:
        t.calls += 1
        if is_agent:
            t.turn += 1

        orig_body, orig = body, body.get("messages") or []
        key = f"{tid}:{t.calls}"
        cpu().begin(f"{key}:c")
        c0 = time.time()
        compress_error = None
        messages = orig
        if is_agent:
            try:
                body = t.method.prepare_request(body)
                messages = await asyncio.to_thread(t.method.compress, orig)
            except Exception as e:  # never let a compressor fault abort the agent
                compress_error = repr(e)[:1000]
                body, messages = orig_body, orig
        c1 = time.time()
        cpu_c = cpu().end(f"{key}:c")
        sub_events = t.method.drain_events()
        if compress_error:
            sub_events.append({"kind": "compress_error", "t0": c0, "t1": c1, "error": compress_error})

        changed = len(messages) != len(orig) or any(a is not b for a, b in zip(messages, orig))
        rec: dict[str, Any] = {
            "trial_id": tid, "kind": "agent" if is_agent else "aux_call", "turn": t.turn,
            "method": t.method_name, "t_recv": t_recv,
            "compress_start": c0, "compress_end": c1, "sub_events": sub_events,
            "cpu_compress_j": cpu_c, "n_messages": len(orig), "compressed": changed,
            "orig_chars": sum(len(M.get_text(m)) for m in orig),
            "sent_chars": sum(len(M.get_text(m)) for m in messages),
        }
        up = _upstream_body(t, body, messages)
        retries: list[dict] = []
        give_up = time.time() + C.UPSTREAM_RETRY_S
        while True:
            cpu().begin(f"{key}:i")
            i0 = time.time()
            try:
                res = await _stream_upstream(up)
                break
            except (httpx.HTTPError, OSError) as e:
                transient = not isinstance(e, httpx.ReadTimeout)  # a stall means a wedged engine
                if transient and time.time() < give_up:
                    # link failure: resend the identical request (the agent sees nothing;
                    # this attempt's time is logged as its own phase, not as inference)
                    retries.append({"start": i0, "end": time.time(), "error": repr(e)[:300],
                                    "cpu_j": cpu().end(f"{key}:i")})
                    await asyncio.sleep(min(30.0, 2.0 ** len(retries)))
                    continue
                # vLLM unreachable for too long, or stalled: log it so the partial
                # inference is accounted, and give the turn back to the agent.
                rec.update(infer_start=i0, infer_end=time.time(), cpu_infer_j=cpu().end(f"{key}:i"),
                           upstream_retries=retries,
                           error={"status": 502, "body": f"upstream transport error: {e!r}"[:2000]})
                t.errors += 1
                t.transport_errors += 1
                if is_agent:
                    t.turn -= 1
                t.log(rec)
                return ("error", 502, f"upstream transport error: {e!r}")
            except asyncio.CancelledError:
            # client went away mid-generation: vLLM aborts with the closed stream;
            # keep the record so the partial inference energy is still accounted
                rec.update(infer_start=i0, infer_end=time.time(), cpu_infer_j=cpu().end(f"{key}:i"),
                           upstream_retries=retries, aborted="client_disconnected")
                t.errors += 1
                t.log(rec)
                raise
        rec.update(infer_start=i0, infer_end=time.time(), cpu_infer_j=cpu().end(f"{key}:i"),
                   upstream_retries=retries)
        t.upstream_retries += len(retries)

        if "error" in res:
            t.errors += 1
            body_text = res["error"]["body"]
            if "context length" in body_text or "maximum context" in body_text:
                t.censored = t.censored or "context_overflow"
            rec["error"] = res["error"]
            t.log(rec)
            return ("error", res["error"]["status"], body_text)

        msg = res["message"]
        if is_agent:
            try:
                msg = await asyncio.to_thread(t.method.postprocess_message, msg)
            except Exception as e:
                rec["postprocess_error"] = repr(e)[:1000]
        usage = res["usage"]
        rec.update(first_token=res["first_token"], usage=usage,
                   finish_reason=res["finish_reason"], reasoning_chars=res["reasoning_chars"],
                   n_tool_calls=len(msg.get("tool_calls") or []),
                   tools=[tc["function"]["name"] for tc in msg.get("tool_calls") or []])
        # outside the measured phases: token count of the uncompressed request
        rec["orig_prompt_tokens"] = (await _count_prompt_tokens(t, orig_body, orig)
                                     if changed or body is not orig_body
                                     else usage.get("prompt_tokens"))
        t.log(rec)
    return ("ok", msg, res["finish_reason"], usage)


def _spawn(t: Trial, body: dict, t_recv: float) -> asyncio.Task:
    task = asyncio.create_task(_handle(t, body, t_recv))
    t.inflight.add(task)
    task.add_done_callback(t.inflight.discard)
    return task


@app.post("/t/{tid}/v1/chat/completions")
async def chat(tid: str, req: Request):
    t = _trial(tid)
    body = await req.json()
    t_recv = time.time()
    model = t.model.key

    if not body.get("stream"):
        # Non-streaming clients (mini-swe-agent via LiteLLM) get the same treatment:
        # an idle connection is dropped after ~2 min on the Docker Desktop path, so the
        # 200 response starts at once and leading whitespace (ignored by JSON parsers)
        # keeps it alive. Errors are therefore reported in the body, not the status.
        # Work left running by an agent that has exited is cancelled by _finish.
        task = _spawn(t, body, t_recv)
        done, _ = await asyncio.wait({task}, timeout=HEARTBEAT_S)
        if done:  # fast path (incl. immediate errors such as context overflow): real status code
            out = task.result()
            if out[0] == "error":
                return JSONResponse({"error": {"message": out[2], "type": "upstream_error"}},
                                    status_code=out[1])
            return _respond(False, model, out[1], out[2], out[3])

        async def gen_json():
            try:
                while True:
                    done, _ = await asyncio.wait({task}, timeout=HEARTBEAT_S)
                    if done:
                        break
                    yield b" "
                out = task.result()
                if out[0] == "error":
                    payload = {"error": {"message": out[2], "type": "upstream_error", "code": out[1]}}
                else:
                    payload = _completion(model, out[1], out[2], out[3])
                yield json.dumps(payload).encode()
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(gen_json(), media_type="application/json")

    async def gen():
        # Respond immediately and keep the stream alive: clients (OpenCode/AI SDK)
        # abort and *retry* a silent stream after ~20 s, which would duplicate
        # inference. SSE comment lines are ignored by parsers.
        task = _spawn(t, body, t_recv)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=HEARTBEAT_S)
                if done:
                    break
                yield b": keep-alive\n\n"
            out = task.result()
            if out[0] == "error":
                err = {"error": {"message": out[2], "type": "upstream_error", "code": out[1]}}
                yield f"data: {json.dumps(err)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                return
            async for chunk in _sse(model, out[1], out[2], out[3]):
                yield chunk
        finally:
            if not task.done():  # client disconnected
                task.cancel()

    return StreamingResponse(gen(), media_type="text/event-stream")


def main() -> None:
    # long keep-alive: agents reuse connections across slow tool executions
    uvicorn.run(app, host="0.0.0.0", port=C.PROXY_PORT, log_level="warning", timeout_keep_alive=900)


if __name__ == "__main__":
    main()
