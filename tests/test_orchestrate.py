from __future__ import annotations

import json

from ccbench.run.orchestrate import censor_reason, upstream_access


def test_censor_reason_follows_harbor_hierarchy():
    assert censor_reason(None) is None
    assert censor_reason("AgentTimeoutError") == "agent_timeout"
    assert censor_reason("NonZeroAgentExitCodeError") == "agent_crash"
    # subclasses Harbor picks from the agent's stdout are still agent crashes
    assert censor_reason("NetworkConnectionError") == "agent_crash"
    assert censor_reason("UnknownApiError") == "agent_crash"
    assert censor_reason("ContextWindowExceededError") == "context_overflow"
    # environment / verifier failures are not censoring (the trial is invalid)
    assert censor_reason("VerifierTimeoutError") is None
    assert censor_reason("EnvironmentStartTimeoutError") is None


def _trial(tmp_path, calls):
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "tests" / "config.json").write_text(json.dumps(
        {"repo": "Floci-io/floci", "pr_url": "https://github.com/floci-io/floci/pull/1235"}))
    agent = tmp_path / "harbor" / "job" / "trial" / "agent"
    agent.mkdir(parents=True)
    steps = [{"step_id": 1, "source": "user", "message": "see https://github.com/floci-io/floci"},
             {"step_id": 2, "source": "agent", "message": "", "tool_calls": [
                 {"function_name": "bash", "arguments": {"command": c}} for c in calls]},
             {"step_id": 3, "source": "environment", "observation": "<url>https://github.com/floci-io/floci</url>"}]
    (agent / "trajectory.json").write_text(json.dumps({"steps": steps}))
    return task, tmp_path / "harbor"


def test_upstream_access_ignores_repo_files_and_prompt(tmp_path):
    task, harbor = _trial(tmp_path, ["cat pom.xml", "git log --oneline | head"])
    assert upstream_access(task, harbor) is None


def test_upstream_access_flags_fetching_the_fix(tmp_path):
    task, harbor = _trial(tmp_path, ["curl -sL https://github.com/floci-io/floci/pull/1235.diff"])
    hit = upstream_access(task, harbor)
    assert hit and "github.com/floci-io/floci" in hit


def test_upstream_access_only_for_tasks_with_upstream(tmp_path):
    (tmp_path / "task").mkdir()
    assert upstream_access(tmp_path / "task", tmp_path) is None


def test_tool_commands_parses_each_tools_record():
    from ccbench.run.orchestrate import tool_commands

    assert tool_commands('{"summary": {"total_commands": 2, "total_saved": 16}}') == 2  # rtk
    assert tool_commands('{"total_commands": 3, "tokens_saved": 237}') == 3  # tokf
    assert tool_commands('{"bridge": {"tool_count": 79}, "summary": {"total_commands": 4}}') == 4  # lean-ctx
    assert tool_commands("\n  lowfat token savings\n  ----\n  commands  5\n  input 272 tokens") == 5
    assert tool_commands("  | Commands: 6  Input: 1.1K  Output: 327B |") == 6  # ztk
    assert tool_commands("ztk: no savings log yet. Run some commands with `ztk run ...` first.") == 0
    assert tool_commands("\n  lowfat token savings\n  ----\n\n  No data yet. Run some commands through lowfat!\n") == 0
    assert tool_commands("bash: lowfat: command not found") is None  # no usable record
    assert tool_commands("coverage: bounded metadata segments\npartial: no\nentries: 7\nraw chars: 9") == 7
    assert tool_commands(None) is None


def test_prune_trial_networks_only_touches_harbor_networks(monkeypatch):
    import subprocess

    from ccbench.run import orchestrate as O

    removed = []

    def fake_run(cmd, **kw):
        if cmd[:3] == ["docker", "network", "ls"]:
            out = "bridge\nhost\nprod_default\naisysrev_default\nsam-cell-seg__abc__env_default\nfloci__x__env_default\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out)
        removed.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0 if cmd[-1].startswith("sam") else 1)  # 2nd in use

    monkeypatch.setattr(O, "_run", fake_run)
    assert O.prune_trial_networks() == 1
    assert removed == ["sam-cell-seg__abc__env_default", "floci__x__env_default"]
