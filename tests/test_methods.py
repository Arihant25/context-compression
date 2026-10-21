from __future__ import annotations

import json

from ccbench.proxy import messages as M
from ccbench.proxy.methods import build
from ccbench.proxy.methods.obs_masking import ObservationMasking
from ccbench.proxy.methods.swe_pruner import PARAM, SwePruner
from ccbench.proxy.methods.trajectory_reduction import REMINDER, TrajectoryReduction


def test_baseline_is_identity(ctx, history):
    m = build("baseline", ctx)
    assert m.compress(history) is history


def test_obs_masking_keeps_last_window_of_turns(ctx, history):
    m = ObservationMasking(ctx, window=10)
    out = m.compress(history)
    res = M.tool_results(out)
    assert len(res) == 14
    masked = [r for r in res if r.text.startswith("Old environment output:")]
    assert [r.call_id for r in masked] == ["c0", "c1", "c2", "c3"]
    assert res[-1].text == M.tool_results(history)[-1].text
    # skeleton (assistant messages, tool_calls) untouched
    assert [m_["role"] for m_ in out] == [m_["role"] for m_ in history]
    assert out[2] is history[2]


def test_obs_masking_window_counts_observations(ctx):
    msgs = [{"role": "user", "content": "t"}]
    for i in range(12):  # each turn has two parallel tool calls -> 24 observations
        calls = [{"id": f"c{i}{j}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                 for j in range(2)]
        msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        msgs += [{"role": "tool", "tool_call_id": f"c{i}{j}", "content": "a\nb\nc"} for j in range(2)]
    out = ObservationMasking(ctx, window=10).compress(msgs)
    res = M.tool_results(out)
    masked = [r for r in res if r.text.startswith("Old")]
    assert len(masked) == 14 and masked[0].text == "Old environment output: (3 lines omitted)"
    assert out[0]["content"] == "t"  # instance prompt never masked


def test_trajectory_reduction_targets_s_minus_3_once(ctx, history, monkeypatch):
    m = TrajectoryReduction(ctx)
    calls = []

    def fake_llm(msgs, kind, **kw):
        calls.append((msgs, kw))
        assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].endswith('">')
        assert kw["extra"]["continue_final_message"] is True and kw["temperature"] == 0.0
        return '<call tool="read">... (see results below)</call><result>... (unrelated f1..f99)</result>\n', {"finish_reason": "stop"}

    monkeypatch.setattr(m, "llm", fake_llm)
    m.compress(history)
    # 14 steps -> reflect on step 14-1-2 = 11 (a grep step, too short -> skipped)
    assert calls == []
    hist2 = history[:2 + 2 * 13]  # 13 steps -> target 10 (read, long)
    out = m.compress(hist2)
    assert len(calls) == 1 and 'Now, compress the step 10.' in calls[0][0][1]["content"]
    a, tool = M.steps(hist2)[10].indices
    # artifact format: the whole step becomes one assistant message, its tool message is dropped
    assert len(out) == len(hist2) - 1
    assert out[a] == {"role": "assistant", "content": REMINDER + ' <call tool="read">... (see results below)</call><result>... (unrelated f1..f99)</result>'}
    assert out[a + 1] is hist2[tool + 1]
    out2 = m.compress(hist2)
    assert len(calls) == 1 and out2 == out


def test_swe_pruner_schema_and_strip(ctx, monkeypatch):
    m = SwePruner(ctx)
    body = {"tools": [
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {}}}},
    ]}
    out = m.prepare_request(body)
    assert PARAM in out["tools"][0]["function"]["parameters"]["properties"]
    assert PARAM not in out["tools"][1]["function"]["parameters"]["properties"]
    assert PARAM not in body["tools"][0]["function"]["parameters"]["properties"]  # no mutation

    msg = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "x1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
            {"command": "cat big.py", PARAM: "Where is add() defined?"})}}]}
    clean = m.postprocess_message(msg)
    assert json.loads(clean["tool_calls"][0]["function"]["arguments"]) == {"command": "cat big.py"}
    assert m.questions == {"x1": "Where is add() defined?"}
    assert "context_focus_question" in out["tools"][0]["function"]["description"]

    seen = {}

    def fake_aux(path, payload, kind):
        seen.update(payload)
        return {"pruned_code": "def add(a, b): ...", "origin_tokens": 1200, "left_tokens": 8}

    monkeypatch.setattr(m, "aux", fake_aux)
    hist = [{"role": "user", "content": "task"}, {**msg, "tool_calls": clean["tool_calls"]},
            {"role": "tool", "tool_call_id": "x1", "content": "x" * 5000}]
    out = m.compress(hist)
    # OpenCode uses the OpenHands integration: no system guidance, OpenHands labels
    assert out[0]["role"] == "user"
    assert out[2]["content"] == "Filtered some outputs, good try! Pruned output: \ndef add(a, b): ..."
    assert seen["query"] == "Where is add() defined?"
    # the question is shown to the model in its own past call, as upstream keeps it
    assert json.loads(out[1]["tool_calls"][0]["function"]["arguments"])[PARAM] == "Where is add() defined?"
    # cached: aux not called again
    seen.clear()
    m.compress(hist)
    assert seen == {}


def test_swe_pruner_mswea_integration(ctx, monkeypatch):
    ctx.meta["harness"] = "mswea"
    m = SwePruner(ctx)
    body = m.prepare_request({"tools": [{"type": "function", "function": {
        "name": "bash", "description": "Run", "parameters": {"type": "object", "properties": {}}}}]})
    assert body["tools"][0]["function"]["description"] == "Run"  # no OpenHands bash guidance
    msg = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "y1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
            {"command": "cat a.py", PARAM: "Where is f?"})}}]}
    clean = m.postprocess_message(msg)
    monkeypatch.setattr(m, "aux", lambda *a, **k: {"pruned_code": "def f", "origin_tokens": 9, "left_tokens": 2})
    hist = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
            {**msg, "tool_calls": clean["tool_calls"]},
            {"role": "tool", "tool_call_id": "y1", "content": "y" * 900}]
    out = m.compress(hist)
    assert "Context Focus Question" in out[0]["content"]  # mini-swe-agent template guidance
    assert out[3]["content"].startswith("Filtered some unrelevant parts judged by your context_focus_question")
    short = [*hist[:3], {"role": "tool", "tool_call_id": "y1", "content": "short"}]
    m2 = SwePruner(ctx); m2.questions = {"y1": "Where is f?"}
    assert m2.compress(short)[3]["content"] == "All outputs are judged as relevent! Output:\nshort"


def test_longcodezip_only_long_code_file_reads(ctx, monkeypatch):
    m = build("longcodezip", ctx)
    ctx.meta["instruction"] = "Fix the failing test in calc.py"
    code = [f"def f{k}(x):" if k % 2 == 0 else f"    return x + {k}" for k in range(1200)]
    read_out = ("<path>/app/calc.py</path>\n<type>file</type>\n<content>\n"
                + "\n".join(f"{i + 1}: {l}" for i, l in enumerate(code))
                + "\n\n(End of file - total 1200 lines)\n</content>")
    def call(cid, name, args):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    hist = [{"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [call("r1", "read", {"filePath": "/app/calc.py"})]},
            {"role": "tool", "tool_call_id": "r1", "content": read_out},
            {"role": "assistant", "content": "", "tool_calls": [call("b1", "bash", {"command": "pip install x"})]},
            {"role": "tool", "tool_call_id": "b1", "content": "Collecting x\n" * 3000},
            {"role": "assistant", "content": "", "tool_calls": [call("r2", "read", {"filePath": "/app/small.py"})]},
            {"role": "tool", "tool_call_id": "r2", "content": "<content>\n1: x = 1\n2: y = 2\n</content>"}]
    payloads = []

    def fake_aux(path, payload, kind):
        payloads.append(payload)
        return {"compressed_code": "def f2(x):\n    return x + 3\n# ..."}

    monkeypatch.setattr(m, "aux", fake_aux)
    out = m.compress(hist)
    assert len(payloads) == 1  # only the long code-file read (not pip output, not small file)
    p = payloads[0]
    assert p["language"] == "python" and p["fine_ratio"] == 0.8 and p["importance_beta"] == 0.5
    assert 0 < p["rate"] < 1 and p["query"] == "Fix the failing test in calc.py"
    assert not p["code"].startswith("<path>") and p["code"].splitlines()[0] == "def f0(x):"
    assert "3: def f2(x):\n4:     return x + 3\n# ..." in out[2]["content"]
    assert out[4]["content"] == hist[4]["content"] and out[6]["content"] == hist[6]["content"]


def test_taco_compresses_bash_and_spawns_rules(ctx, history, monkeypatch):
    from ccbench.proxy.methods import taco as T

    def fake_chat(self, *a, **kw):
        self._method._record(kind=self.kind, t0=0, t1=0)
        prompt = kw.get("user_content") or ""
        if "compression strategy expert" in prompt:  # planner
            return json.dumps({"selected_rule_ids": ["seed_pip_install"], "modified_rules": [],
                               "new_rules": []}), {"prompt_tokens": 10, "completion_tokens": 5}
        if "compression rule expert" in prompt:  # evolver
            return json.dumps({"rule_id": "big_out", "trigger_regex": "pip install",
                               "strip_patterns": ["^\\s+Downloading"], "keep_first_n": 2,
                               "keep_last_n": 2}), {"prompt_tokens": 10, "completion_tokens": 5}
        return json.dumps({"is_safe_to_compress": True, "has_error": False,
                           "summary": "installed"}), {"prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr(T._TacoClient, "chat_with_usage", fake_chat)
    m = build("taco", ctx)
    out = m.compress(history)
    before = {r.call_id: r.text for r in M.tool_results(history)}
    after = {r.call_id: r.text for r in M.tool_results(out)}
    assert after["c1"] == before["c1"]  # read output untouched (bash only)
    assert len(after["c0"]) < len(before["c0"])  # pip install output compressed
    kinds = {e["kind"] for e in m.drain_events()}
    assert "taco_gen" in kinds
    stats = m.finish()
    assert stats["rules_final"] >= 1
    assert (ctx.run_dir / "taco_rules_cache.json").exists()


def test_trajectory_reduction_rejects_truncated(ctx, history, monkeypatch):
    m = TrajectoryReduction(ctx)
    monkeypatch.setattr(m, "llm", lambda *a, **k: ("<result>... (cut", {"finish_reason": "length"}))
    out = m.compress(history[:2 + 2 * 13])
    assert m.reduced == {} and m.stats["rejected_truncated"] == 1
    assert out == history[:2 + 2 * 13]


def test_mswea_json_observations_are_unwrapped(ctx, monkeypatch):
    m = build("longcodezip", ctx)
    code = "\n".join(f"def f{k}(x):\n    return x + {k}" for k in range(400))
    obs = json.dumps({"returncode": 0, "output": code}, indent=2)
    hist = [{"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "bash", "arguments": '{"command": "cat x.py"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": obs}]
    seen = {}

    def fake_aux(path, payload, kind):
        seen["code"] = payload["code"]
        return {"compressed_code": "def f0(x): ..."}

    monkeypatch.setattr(m, "aux", fake_aux)
    out = m.compress(hist)
    assert seen["code"] == code  # compressor saw raw output, not JSON
    assert json.loads(out[2]["content"]) == {"returncode": 0, "output": "def f0(x): ..."}


def test_taco_feedback_channel(ctx, monkeypatch):
    from ccbench.proxy.methods import taco as T

    monkeypatch.setattr(T._TacoClient, "chat_with_usage",
                        lambda self, *a, **k: (json.dumps({"selected_rule_ids": [], "modified_rules": [],
                                                           "new_rules": []}), {}))
    m = build("taco", ctx)
    body = m.prepare_request({"tools": [{"type": "function", "function": {"name": n, "parameters": {
        "type": "object", "properties": {}}}} for n in ("bash", "read")]})
    assert all("compression_feedback" in t["function"]["parameters"]["properties"] for t in body["tools"])
    reply = {"role": "assistant", "content": "[Compression Complaint] need_full_output missing traceback",
             "tool_calls": [{"id": "k1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                 {"command": "pytest", "compression_feedback": "need_full_output"})}}]}
    clean = m.postprocess_message(reply)
    assert json.loads(clean["tool_calls"][0]["function"]["arguments"]) == {"command": "pytest"}
    seen = {}
    orig = m.feedback.detect_complaint

    def spy(**kw):
        seen.update(kw)
        return orig(**kw)

    monkeypatch.setattr(m.feedback, "detect_complaint", spy)
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            {**reply, "tool_calls": clean["tool_calls"]},
            {"role": "tool", "tool_call_id": "k1", "content": "ok"}]
    out = m.compress(hist)
    assert seen["compression_feedback"] == "need_full_output"
    assert "compression_feedback" in out[0]["content"]  # TACO's note in the system prompt
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"])["compression_feedback"] == "need_full_output"


def test_taco_rule_pool_saves_repeatedly(tmp_path):
    """The vendored pool's atomic write must replace an existing file on every OS."""
    from ccbench.methods_vendor.taco.compression.rule_cache import RuleCache

    rc = RuleCache(cache_path=tmp_path / "pool.json")
    rules = rc.load("debugging")
    for _ in range(3):
        rc.save("debugging", rules)
    assert len(rc.load("debugging")) == len(rules)
    assert not (tmp_path / "pool.tmp").exists()
