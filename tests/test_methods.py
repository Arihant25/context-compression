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


def test_obs_masking_counts_turns_not_results(ctx):
    msgs = [{"role": "user", "content": "t"}]
    for i in range(12):  # each turn has two parallel tool calls
        calls = [{"id": f"c{i}{j}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                 for j in range(2)]
        msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        msgs += [{"role": "tool", "tool_call_id": f"c{i}{j}", "content": "out"} for j in range(2)]
    out = ObservationMasking(ctx, window=10).compress(msgs)
    masked = [r.call_id for r in M.tool_results(out) if r.text.startswith("Old")]
    assert masked == ["c00", "c01", "c10", "c11"]


def test_trajectory_reduction_targets_s_minus_3_once(ctx, history, monkeypatch):
    m = TrajectoryReduction(ctx)
    calls = []

    def fake_llm(msgs, kind, **kw):
        calls.append((msgs, kw))
        assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].endswith('">')
        assert kw["extra"]["continue_final_message"] is True and kw["temperature"] == 0.0
        return "<think>...</think><result>... (pip install ok)</result>\n", {"finish_reason": "stop"}

    monkeypatch.setattr(m, "llm", fake_llm)
    out = m.compress(history)
    # 14 steps -> reflect on step 14-1-2 = 11 (a grep step, too short -> skipped)
    assert calls == []
    hist2 = history[:2 + 2 * 13]  # 13 steps -> target 10 (read, long)
    out = m.compress(hist2)
    assert len(calls) == 1
    assert 'Now, compress the step 10.' in calls[0][0][1]["content"]
    st = M.steps(hist2)[10]
    a, tool = st.indices
    assert out[a]["content"] == "" and out[a]["tool_calls"] == hist2[a]["tool_calls"]
    assert out[tool]["content"].startswith(REMINDER)
    # second call with same history: no new reflection, reduction re-applied
    out2 = m.compress(hist2)
    assert len(calls) == 1 and out2[tool]["content"] == out[tool]["content"]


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
        return {"pruned_code": "def add(a, b): ..."}

    monkeypatch.setattr(m, "aux", fake_aux)
    hist = [{"role": "user", "content": "task"}, {**msg, "tool_calls": clean["tool_calls"]},
            {"role": "tool", "tool_call_id": "x1", "content": "x" * 5000}]
    out = m.compress(hist)
    # SWE-Pruner's evaluation guidance is added as a system prompt (none existed here)
    assert out[0]["role"] == "system" and "context_focus_question" in out[0]["content"]
    assert out[3]["content"] == "def add(a, b): ..."
    assert seen["query"] == "Where is add() defined?"
    # the question is shown to the model in its own past call, as upstream keeps it
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"])[PARAM] == "Where is add() defined?"
    # cached: aux not called again
    seen.clear()
    m.compress(hist)
    assert seen == {}


def test_longcodezip_only_long_code_outputs(ctx, history, monkeypatch):
    m = build("longcodezip", ctx)
    payloads = []

    def fake_aux(path, payload, kind):
        payloads.append(payload)
        return {"compressed_code": "compressed"}

    monkeypatch.setattr(m, "aux", fake_aux)
    out = m.compress(history)
    tools = {r.call_id: r for r in M.tool_results(history)}
    changed = [r.call_id for r in M.tool_results(out) if r.text == "compressed"]
    assert changed and all(tools[c].tool in ("read", "bash") for c in changed)
    assert all(p["query"] == "Fix the failing test in calc.py" for p in payloads)
    assert {p["language"] for p in payloads} <= {"python"}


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
