"""Experiment orchestrator: one trial at a time, resumable.

  uv run python -m ccbench.run.orchestrate setup            # push code, start Zeus service, tunnel
  uv run python -m ccbench.run.orchestrate run --plan pilot  # 2 tasks/benchmark, every condition, 1 rep
  uv run python -m ccbench.run.orchestrate run --plan main   # 20 tasks/benchmark x 3 reps

Trial order: models are blocked (each loaded once). Within a (model, rep)
block the order of (harness, condition, benchmark, task) is shuffled with a fixed seed
so conditions are not confounded with drift. The pilot instead runs baseline
first (for an early time estimate), then the rest shuffled.

Per trial (paper §Measurement Infrastructure, Procedure):
  cooldown -> idle GPU (Zeus) / CPU (Zeus+RAPL) power -> clock offset
  -> reset vLLM prefix cache -> register with proxy -> Zeus trial window
  -> harbor run (OpenCode in the task container, verifier)
  -> classify outcome -> finish proxy -> Zeus phase energies -> result.json

Outcomes: a trial whose agent never reached the model, or that failed in
environment setup / agent install / verification, is *invalid*: it is moved to
attempts/ and retried (up to MAX_ATTEMPTS per invocation), never written as an
unresolved result. Agent timeouts, the turn cap, context overflow and agent
crashes are *censored* (scored unresolved, energy kept) as the paper specifies.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ccbench import config as C
from ccbench.energy import integrate
from ccbench.energy.cpu import CpuMeter
from ccbench.run import prebake

MAX_ATTEMPTS = 2
IDLE_WINDOW_S = 10

CENSOR_EXCEPTIONS = {"AgentTimeoutError": "agent_timeout",
                     "NonZeroAgentExitCodeError": "agent_crash"}


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Trial:
    harness: str
    model: str
    benchmark: str
    task: str
    condition: C.Condition
    rep: int

    @property
    def id(self) -> str:
        return (f"{self.harness}__{self.model}__{self.benchmark}__{self.task}"
                f"__{self.condition.key}__r{self.rep}")


def build_plan(plan: str, harnesses: list[str], models: list[str], benchmarks: list[str],
               conditions: list[str] | None, reps: int | None) -> list[Trial]:
    tasks = json.loads((C.ROOT / "tasks.json").read_text())["benchmarks"]
    n_reps = reps or (1 if plan == "pilot" else C.REPLICATIONS)
    out: list[Trial] = []
    for m in models:
        for rep in range(1, n_reps + 1):
            block = [Trial(h, m, b, t, cond, rep) for h in harnesses
                     for cond in C.all_conditions(h) if not conditions or cond.key in conditions
                     for b in benchmarks
                     for t in (tasks[b]["pilot"] if plan == "pilot" else tasks[b]["tasks"])]
            random.Random(f"{C.SAMPLING_SEED}:{plan}:{m}:{rep}").shuffle(block)
            if plan == "pilot":
                block.sort(key=lambda t: t.condition.key != "baseline")  # stable
            out += block
    return out


# ----------------------------------------------------------------------------
# Spark services
# ----------------------------------------------------------------------------
def ssh(cmd: str, check: bool = True, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", C.SPARK_SSH, cmd], text=True,
                          capture_output=True, check=check, timeout=timeout, stdin=subprocess.DEVNULL)


def push_code() -> None:
    """Copy the ccbench package and Spark scripts to ~/ccbench/repo on the Spark."""
    ssh("mkdir -p ~/ccbench/repo")
    tar = subprocess.Popen(["tar", "-C", str(C.ROOT), "--exclude=__pycache__", "-cf", "-",
                            "ccbench", "scripts"], stdout=subprocess.PIPE)
    subprocess.run(["ssh", "-o", "BatchMode=yes", C.SPARK_SSH, "tar -C ~/ccbench/repo -xf -"],
                   stdin=tar.stdout, check=True)
    tar.wait()


def _kill_port_holders(ports: list[int]) -> None:
    """Kill stale ssh processes still bound to our forward ports. After a network
    drop a half-dead tunnel can keep the ports, and the new one (ExitOnForwardFailure)
    would then exit at once. Only ssh processes on these exact ports are touched."""
    pids: set[int] = set()
    if os.name == "nt":
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3] == "LISTENING" and                     any(parts[1].endswith(f":{p}") for p in ports):
                pids.add(int(parts[4]))
        for pid in pids:
            name = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                  capture_output=True, text=True).stdout.lower()
            if "ssh.exe" in name:
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    else:
        for p in ports:
            out = subprocess.run(["lsof", "-ti", f"tcp:{p}", "-sTCP:LISTEN", "-c", "ssh"],
                                 capture_output=True, text=True).stdout
            pids.update(int(x) for x in out.split())
        for pid in pids:
            subprocess.run(["kill", str(pid)], capture_output=True)


def _listening(port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _up(url: str) -> bool:
    try:
        return httpx.get(url, timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


class Tunnel:
    """ssh -L forwarding vLLM, the aux service and the Zeus service to localhost."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def watch(self, interval_s: float = 5.0) -> None:
        """Re-establish the tunnel within seconds if it drops mid-trial (a dead tunnel
        would surface as agent errors and be misrecorded as an agent crash)."""
        def loop() -> None:
            while not self._stop.wait(interval_s):
                try:
                    self.ensure()
                except Exception as e:
                    print(f"[tunnel] reconnect failed: {e!r}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        if self.proc:
            self.proc.terminate()

    def ensure(self) -> None:
        with self._lock:
            self._ensure()

    PORTS = (C.VLLM_URL, C.AUX_URL, C.PRUNER_URL, C.ZEUS_URL)

    def _ensure(self) -> None:
        # healthy = Zeus answers and every forward is listening (ours, or an earlier session's)
        if _up(f"{C.ZEUS_URL}/now") and all(_listening(httpx.URL(u).port) for u in self.PORTS):
            return
        if self.proc:
            self.proc.kill()
        _kill_port_holders([httpx.URL(u).port for u in self.PORTS])
        fwd = []
        for local, remote in ((C.VLLM_URL, 8000), (C.AUX_URL, 8100), (C.PRUNER_URL, 8101),
                              (C.ZEUS_URL, 8200)):
            fwd += ["-L", f"{httpx.URL(local).port}:127.0.0.1:{remote}"]
        self.proc = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15",
                                      "-o", "ExitOnForwardFailure=yes", *fwd, C.SPARK_SSH],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)  # must not hold the caller's pipes
        for _ in range(30):
            if _up(f"{C.ZEUS_URL}/now"):
                return
            time.sleep(1)
        raise RuntimeError("SSH tunnel to the Spark did not come up (is the Zeus service running?)")


def served_model() -> str | None:
    try:
        return httpx.get(f"{C.VLLM_URL}/v1/models", timeout=5).json()["data"][0]["id"]
    except Exception:
        return None


def ensure_model(model: str, log: "RunLog") -> bool:
    """Serve ``model``; returns True if a (re)load happened."""
    if served_model() == model:
        return False
    spec = C.MODELS[model]
    t0 = time.time()
    args = " ".join(shlex.quote(a) for a in spec.vllm_args)
    ssh(f"bash ~/ccbench/repo/scripts/spark/vllm_serve.sh {model} {spec.hf_id} "
        f"{spec.max_model_len} {C.VLLM_GPU_MEM_UTIL} {args}")
    deadline = time.time() + 3600
    while time.time() < deadline:
        if served_model() == model:
            log.event("model_loaded", model=model, seconds=time.time() - t0)
            print(f"[orchestrate] {model} ready after {time.time() - t0:.0f}s", flush=True)
            return True
        alive = ssh("tmux -L ccbench-vllm has-session 2>/dev/null && echo yes", check=False).stdout.strip()
        if alive != "yes":
            tail = ssh(f"tail -60 ~/ccbench/vllm-{model}.log", check=False).stdout
            raise RuntimeError(f"vLLM container exited while loading {model}:\n{tail}")
        time.sleep(10)
    raise TimeoutError(f"vLLM did not come up for {model}")


AUX_SERVICES = {  # method -> (service name, local URL, preload)
    "longcodezip": ("aux", C.AUX_URL, "lcz"),
    "swe_pruner": ("pruner", C.PRUNER_URL, "pruner"),
}


def ensure_aux(method: str) -> bool:
    """Start the compressor service a method needs; returns True if it was started."""
    if method not in AUX_SERVICES:
        return False
    name, url, preload = AUX_SERVICES[method]
    if _up(f"{url}/health"):
        return False
    ssh(f"bash ~/ccbench/repo/scripts/spark/aux_serve.sh {name}")
    for _ in range(360):
        if _up(f"{url}/health"):
            return True
        alive = ssh(f"tmux -L ccbench-{name} has-session 2>/dev/null && echo yes", check=False).stdout.strip()
        if alive != "yes":
            tail = ssh(f"tail -40 ~/ccbench/{name}.log", check=False).stdout
            raise RuntimeError(f"{name} service exited during startup:\n{tail}")
        time.sleep(10)
    raise TimeoutError(f"{name} compressor service did not come up")


def clock_offset() -> float:
    """spark_clock - local_clock, from the min-RTT of several probes."""
    best = None
    for _ in range(7):
        a = time.time()
        t = httpx.get(f"{C.ZEUS_URL}/now", timeout=5).json()["t"]
        b = time.time()
        if best is None or b - a < best[0]:
            best = (b - a, t - (a + b) / 2)
    assert best is not None
    return best[1]


def zeus_energy_fn(offset: float):
    def fn(intervals: list[tuple[float, float]]) -> list[float]:
        r = httpx.post(f"{C.ZEUS_URL}/energy", timeout=120,
                       json={"intervals": [[a + offset, b + offset] for a, b in intervals]})
        r.raise_for_status()
        return r.json()["joules"]
    return fn


def zeus_timeline(t0: float, t1: float, offset: float) -> dict:
    r = httpx.get(f"{C.ZEUS_URL}/timeline", params={"t0": t0 + offset, "t1": t1 + offset}, timeout=120)
    r.raise_for_status()
    return r.json()


def reset_prefix_cache() -> None:
    httpx.post(f"{C.VLLM_URL}/reset_prefix_cache", timeout=60).raise_for_status()


# ----------------------------------------------------------------------------
# Trials
# ----------------------------------------------------------------------------
class RunLog:
    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / "events.jsonl"
        run_dir.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **kw) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, **kw}) + "\n")


def tool_error_stats(harbor_dir: Path) -> dict | None:
    """Share of OpenCode tool calls that ended in error. A broken tool integration
    (e.g. a plugin crashing on every bash call) looks like a normal trial otherwise."""
    logs = list(harbor_dir.rglob("opencode.txt"))
    if not logs:
        return None
    n = err = 0
    for line in logs[0].read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            part = (json.loads(line).get("part") or {})
        except (json.JSONDecodeError, AttributeError):
            continue
        if part.get("type") == "tool":
            n += 1
            err += (part.get("state") or {}).get("status") == "error"
    return {"tool_calls": n, "tool_errors": err, "error_rate": err / n if n else None}


def harbor_trial_result(harbor_dir: Path) -> dict:
    """The trial-level result.json Harbor wrote (the one with agent/verifier info)."""
    found: dict = {}
    for p in sorted(harbor_dir.rglob("result.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(d, dict) and "task_name" in d and ("verifier_result" in d or "exception_info" in d):
            found = d
    return found


def reward_of(hr: dict) -> float | None:
    rewards = ((hr.get("verifier_result") or {}).get("rewards")) or {}
    if not isinstance(rewards, dict) or not rewards:
        return None
    return rewards.get("reward", next(iter(rewards.values())))


def harbor_cmd(t: Trial, trial_dir: Path, task_dir: Path) -> list[str]:
    spec = C.BENCHMARKS[t.benchmark]
    h = C.HARNESSES[t.harness]
    proxy_base = f"http://{C.PROXY_HOST_FROM_CONTAINER}:{C.PROXY_PORT}"
    exe = Path(sys.executable).parent / ("harbor.exe" if os.name == "nt" else "harbor")
    cmd = [str(exe), "run",
           "-p", str(task_dir),
           "--agent", h.agent_import_path,
           "-m", f"{h.model_provider}/{t.model}",
           "--ak", f"trial_id={t.id}", "--ak", f"proxy_base={proxy_base}",
           "--ak", f"version={h.version}",
           "-n", "1", "-k", "1",
           "--agent-timeout-multiplier", str(C.AGENT_TIMEOUT_MULTIPLIER),
           "--agent-setup-timeout-multiplier", str(C.AGENT_SETUP_TIMEOUT_MULTIPLIER),
           "--allow-agent-host", C.PROXY_HOST_FROM_CONTAINER,
           "-o", str(trial_dir / "harbor")]
    if t.condition.terminal_tool:
        cmd += ["--ak", f"terminal_tool={t.condition.terminal_tool}"]
    return cmd


def run_trial(t: Trial, run_dir: Path, log: RunLog, proxy_url: str, cpu: CpuMeter) -> dict | None:
    """Run one attempt. Returns the result, or None if the attempt was invalid."""
    trial_dir = run_dir / "trials" / t.id
    if trial_dir.exists():  # leftovers of an interrupted attempt
        shutil.move(str(trial_dir), str(run_dir / "attempts" / f"{t.id}__{int(time.time())}"))
    trial_dir.mkdir(parents=True)
    # state shared across a condition's trials (TACO's rule pool), carried over between
    # repetitions like upstream's experiment-level cache across iterations
    group_dir = run_dir / "method_state" / f"{t.harness}__{t.model}__{t.benchmark}__{t.condition.key}"

    # idle baselines over the last IDLE_WINDOW_S of the cooldown
    cpu.begin("idle")
    time.sleep(IDLE_WINDOW_S)
    cpu_idle_j = cpu.end("idle")
    offset = clock_offset()
    now = time.time()
    # Zeus integrates the window (change-only samples; edges extended), so a flat idle
    # window with no new readings still yields a time-weighted mean power.
    idle_w = zeus_energy_fn(offset)([(now - IDLE_WINDOW_S, now)])[0] / IDLE_WINDOW_S
    cpu_idle_w = cpu_idle_j / IDLE_WINDOW_S if cpu_idle_j is not None else None

    reset_prefix_cache()
    httpx.post(f"{proxy_url}/admin/trials", timeout=600, json={
        "trial_id": t.id, "method": t.condition.method, "model": t.model,
        "trial_dir": str(trial_dir), "run_dir": str(group_dir),
        "meta": {"harness": t.harness, "benchmark": t.benchmark, "task": t.task, "rep": t.rep,
                 "instruction": (C.BENCHMARKS[t.benchmark].task_dir(t.task) / "instruction.md")
                 .read_text(encoding="utf-8"),
                 "terminal_tool": t.condition.terminal_tool},
    }).raise_for_status()
    httpx.post(f"{C.ZEUS_URL}/window/begin", json={"key": t.id}, timeout=30).raise_for_status()

    cmd = harbor_cmd(t, trial_dir, prebake.prepared_task_dir(t.benchmark, t.task))
    (trial_dir / "harbor_cmd.txt").write_text(shlex.join(cmd))
    t_start = time.time()
    with (trial_dir / "harbor.log").open("w", encoding="utf-8") as hl:
        proc = subprocess.run(cmd, stdout=hl, stderr=subprocess.STDOUT, cwd=C.ROOT,
                              stdin=subprocess.DEVNULL,
                              env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    t_end = time.time()
    zw = httpx.post(f"{C.ZEUS_URL}/window/end", json={"key": t.id}, timeout=30)
    zeus_window = zw.json() if zw.status_code == 200 else None

    hr = harbor_trial_result(trial_dir / "harbor")
    exc = hr.get("exception_info") or {}
    exc_type = exc.get("exception_type")
    records = integrate.load_proxy_log(trial_dir / "proxy.jsonl")
    calls = [r for r in records if r.get("kind") in ("agent", "aux_call") and "infer_end" in r]

    invalid = None
    if not hr:
        invalid = f"no harbor result (exit {proc.returncode})"
    elif not calls:
        invalid = f"agent never reached the model ({exc_type or 'no exception'})"
    elif exc_type and exc_type not in CENSOR_EXCEPTIONS:
        invalid = f"harbor exception {exc_type}"

    summary = httpx.post(f"{proxy_url}/admin/trials/{t.id}/finish",
                         params={"accept": invalid is None}, timeout=600).json()
    if invalid:
        log.event("trial_invalid", trial_id=t.id, reason=invalid, exc=exc.get("exception_message", "")[:500])
        shutil.move(str(trial_dir), str(run_dir / "attempts" / f"{t.id}__{int(time.time())}"))
        print(f"    INVALID: {invalid}", flush=True)
        return None

    # agent window: first model request .. last model response (container build,
    # agent install and verification are identical across conditions)
    win = (min(r["t_recv"] for r in calls), max(r["infer_end"] for r in calls))
    end_offset = clock_offset()
    off = (offset + end_offset) / 2
    metrics = integrate.summarise_trial(records, zeus_energy_fn(off), win, idle_w, cpu_idle_w)
    (trial_dir / "gpu_power.json").write_text(json.dumps(zeus_timeline(win[0] - 1, win[1] + 1, off)))

    reward = reward_of(hr)
    censored = (summary.get("censored") or CENSOR_EXCEPTIONS.get(exc_type or "")
                # harnesses with their own step limit (mini-swe-agent) stop at the cap cleanly
                or ("max_turns" if metrics["turns"] >= C.MAX_TURNS else None))
    result = {
        "trial_id": t.id, "harness": t.harness, "model": t.model, "benchmark": t.benchmark,
        "task": t.task,
        "condition": t.condition.key, "method": t.condition.method,
        "terminal_tool": t.condition.terminal_tool, "rep": t.rep,
        "harbor_exit_code": proc.returncode, "raw_reward": reward,
        "resolved": bool(reward is not None and reward >= 1.0 and not censored),
        "censored": censored, "exception": exc or None,
        "wall_s": t_end - t_start, "agent_window_s": win[1] - win[0],
        "clock_offset_s": off, "clock_drift_s": end_offset - offset,
        "zeus_trial_window": zeus_window,
        "agent_tool_errors": tool_error_stats(trial_dir / "harbor"),
        "verifier_rewards": (hr.get("verifier_result") or {}).get("rewards"),
        "harbor_timing": {k: hr.get(k) for k in
                          ("environment_setup", "agent_setup", "agent_execution", "verifier")},
        "proxy": summary, "metrics": metrics,
    }
    (trial_dir / "result.json").write_text(json.dumps(result, indent=2))
    m = result["metrics"]
    if m["reasoning_turns"]:
        print(f"    WARNING reasoning on {m['reasoning_turns']} turns ({m['reasoning_chars']} chars)", flush=True)
        log.event("reasoning_warning", trial_id=t.id, turns=m["reasoning_turns"], chars=m["reasoning_chars"])
    te = result["agent_tool_errors"]
    if te and te["tool_calls"] >= 5 and (te["error_rate"] or 0) > 0.5:
        print(f"    WARNING tool errors {te['tool_errors']}/{te['tool_calls']} - check the integration", flush=True)
        log.event("tool_error_warning", trial_id=t.id, **te)
    log.event("trial_done", trial_id=t.id, wall_s=result["wall_s"], reward=reward,
              censored=censored, turns=metrics["turns"])
    return result


def invalidate(run_dir: Path, trial_id: str, reason: str, log: "RunLog | None" = None) -> None:
    """Move a completed trial to attempts/ so it is re-run, and record why. Used when a
    harness defect discovered after the fact affected the trial (never for agent outcomes)."""
    src = run_dir / "trials" / trial_id
    if not src.exists():
        raise SystemExit(f"no such trial: {src}")
    dst = run_dir / "attempts" / f"{trial_id}__invalidated_{int(time.time())}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    (log or RunLog(run_dir)).event("trial_invalidated", trial_id=trial_id, reason=reason, moved_to=dst.name)


def start_proxy(run_dir: Path) -> tuple[subprocess.Popen | None, str]:
    url = f"http://127.0.0.1:{C.PROXY_PORT}"
    if _up(f"{url}/health"):
        return None, url
    logf = (run_dir / "proxy.log").open("a")
    proc = subprocess.Popen([sys.executable, "-m", "ccbench.proxy.server"], cwd=C.ROOT,
                            stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    for _ in range(60):
        if _up(f"{url}/health"):
            return proc, url
        time.sleep(1)
    raise RuntimeError("proxy did not start; see proxy.log")


def wait_for_tunnel(tunnel: Tunnel, log: "RunLog", max_s: float = 1800) -> None:
    """Ride out network outages between trials instead of aborting the run."""
    t0 = time.time()
    while True:
        try:
            tunnel.ensure()
            return
        except Exception as e:
            if time.time() - t0 > max_s:
                raise
            log.event("tunnel_down", error=repr(e)[:300])
            print(f"[tunnel] down ({e!r}); retrying in 30 s", flush=True)
            time.sleep(30)


def start_spark_services() -> Tunnel:
    push_code()
    out = ssh("bash ~/ccbench/repo/scripts/spark/zeus_serve.sh", check=False)
    if out.returncode != 0:
        raise RuntimeError(f"Zeus service failed to start:\n{out.stdout}\n{out.stderr}")
    tunnel = Tunnel()
    tunnel.ensure()
    tunnel.watch()
    return tunnel


def cmd_setup(_: argparse.Namespace) -> None:
    start_spark_services()
    print("setup ok: code pushed, Zeus service up, tunnel works")


def single_instance_lock():
    """Hold a localhost port for the process lifetime: two orchestrators would
    interleave trials on the same GPU and corrupt each other's energy windows."""
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", C.PROXY_PORT + 99))
    except OSError:
        raise SystemExit("another orchestrator is already running on this host")
    return s


def cmd_run(a: argparse.Namespace) -> None:
    if not a.dry_run:
        _lock = single_instance_lock()  # noqa: F841 (kept alive for the run)
    run_dir = C.RUNS_DIR / a.run_name
    log = RunLog(run_dir)
    plan = build_plan(a.plan, a.harnesses, a.models, a.benchmarks, a.conditions, a.reps)
    if a.limit:
        plan = plan[: a.limit]
    (run_dir / "plan.json").write_text(json.dumps([t.id for t in plan], indent=2))
    todo = [t for t in plan if not (run_dir / "trials" / t.id / "result.json").exists()]
    print(f"[orchestrate] {len(plan)} trials planned, {len(todo)} to run -> {run_dir}", flush=True)
    if a.dry_run:
        for t in todo:
            print(t.id)
        return

    for b, task in dict.fromkeys((t.benchmark, t.task) for t in todo):  # once per task, up front
        prebake.prepared_task_dir(b, task)
    tunnel = start_spark_services()
    proxy, proxy_url = start_proxy(run_dir)
    cpu = CpuMeter()
    log.event("run_start", plan=a.plan, n=len(plan), todo=len(todo), cpu_energy=cpu.enabled)
    try:
        for i, t in enumerate(todo, 1):
            wait_for_tunnel(tunnel, log)
            try:
                loaded = ensure_model(t.model, log)
                loaded |= ensure_aux(t.condition.method)
            except Exception as e:  # a service that will not start fails this trial, not the run
                log.event("trial_error", trial_id=t.id, attempt=0, error=f"service: {e!r}"[:2000])
                print(f"    ERROR service: {e!r}", flush=True)
                continue
            if loaded:  # let the GPU settle after a load before measuring idle power
                time.sleep(C.COOLDOWN_S)
            print(f"[orchestrate] ({i}/{len(todo)}) {t.id}", flush=True)
            for attempt in range(1, MAX_ATTEMPTS + 1):
                wait_for_tunnel(tunnel, log)
                try:
                    r = run_trial(t, run_dir, log, proxy_url, cpu)
                except Exception as e:
                    log.event("trial_error", trial_id=t.id, attempt=attempt, error=repr(e)[:2000])
                    print(f"    ERROR {e!r}", flush=True)
                    r = None
                if r is not None:
                    print(f"    resolved={r['resolved']} wall={r['wall_s']:.0f}s "
                          f"turns={r['metrics']['turns']} censored={r['censored']}", flush=True)
                    break
                time.sleep(C.COOLDOWN_S - IDLE_WINDOW_S)
            time.sleep(C.COOLDOWN_S - IDLE_WINDOW_S)  # the rest is measured as idle
    finally:
        log.event("run_end")
        if proxy:
            proxy.terminate()
        tunnel.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup").set_defaults(fn=cmd_setup)
    inv = sub.add_parser("invalidate", help="re-run trials affected by a harness defect")
    inv.add_argument("--run-name", required=True)
    inv.add_argument("--reason", required=True)
    inv.add_argument("trial_ids", nargs="+")
    inv.set_defaults(fn=lambda a: [invalidate(C.RUNS_DIR / a.run_name, tid, a.reason) for tid in a.trial_ids])
    r = sub.add_parser("run")
    r.add_argument("--plan", choices=["pilot", "main"], default="pilot")
    r.add_argument("--run-name", default=None)
    r.add_argument("--harnesses", nargs="+", default=list(C.HARNESSES))
    r.add_argument("--models", nargs="+", default=list(C.MODELS))
    r.add_argument("--benchmarks", nargs="+", default=list(C.BENCHMARKS))
    r.add_argument("--conditions", nargs="+", default=None, help="condition keys, e.g. baseline taco tool-rtk")
    r.add_argument("--reps", type=int, default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    if getattr(a, "run_name", "x") is None:
        a.run_name = a.plan
    a.fn(a)


if __name__ == "__main__":
    main()
