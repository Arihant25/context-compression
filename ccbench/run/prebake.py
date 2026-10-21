"""Pre-install the agent toolchains into each task's image.

Harbor installs the agent inside every fresh task container: apt packages,
nvm/Node 22 + opencode-ai (OpenCode) and uv/Python 3.12 + mini-swe-agent.
On a slow link this takes 15+ minutes per trial. Instead:

  1. ``ccbench-toolchain`` (built once) runs Harbor's install steps for both
     harnesses into /root/.nvm and /root/.local;
  2. per task, ``FROM <task image>`` copies those two trees in, adds the apt
     packages Harbor's ensure_system_dependencies would add when missing, and
     exposes node/npm on PATH (so Harbor's ``command -v node npm`` check passes
     instead of apt-installing Debian's nodejs);
  3. a prepared copy of the task points ``docker_image`` at that image.

Tasks defined by an ``environment/Dockerfile`` (SWE-rebench) are first built
as-is into a local image, which then serves as the base in step 2.

At trial time Harbor still runs its own install step, which now finds
everything in place and finishes quickly. Agent setup lies outside the
measured agent window either way. Tasks without a prebuilt image or without
apt (e.g. Alpine) are used unchanged.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from ccbench import config as C


# The orchestrator runs detached on Windows; without this every console child
# (ssh, docker, harbor, netstat) would pop up its own window.
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def _run(*a, **kw):
    return subprocess.run(*a, **_NO_WINDOW, **kw)


def _popen(*a, **kw):
    return subprocess.Popen(*a, **_NO_WINDOW, **kw)

TOOLCHAIN_BASE = "debian:bookworm-slim"
# Mirrors harbor.agents.installed.node_install.nvm_node_install_snippet (harbor 0.24.0).
NVM = ('curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash'
       ' && export NVM_DIR="$HOME/.nvm" && . "$NVM_DIR/nvm.sh" && nvm install 22 && nvm alias default 22')
APT = "curl ca-certificates bash coreutils git build-essential"


def toolchain_dockerfile() -> str:
    oc, ms = C.HARNESSES["opencode"].version, C.HARNESSES["mswea"].version
    return "\n".join([
        f"FROM {TOOLCHAIN_BASE}",
        'SHELL ["/bin/bash", "-c"]',
        "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y curl ca-certificates "
        "&& rm -rf /var/lib/apt/lists/*",
        f"RUN {NVM} && npm i -g opencode-ai@{oc} && opencode --version",
        'RUN curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"'
        " && uv python install 3.12"
        f" && uv tool install --python 3.12 mini-swe-agent=={ms} --with litellm --with orjson --with fastapi"
        " && mini-swe-agent --help >/dev/null",
    ]) + "\n"


def toolchain_tag() -> str:
    return "ccbench-toolchain:" + hashlib.sha1(toolchain_dockerfile().encode()).hexdigest()[:12]


def task_dockerfile(base: str, user: str) -> str:
    lines = [
        f"FROM {toolchain_tag()} AS toolchain",
        f"FROM {base}",
        "USER root",
        'SHELL ["/bin/bash", "-c"]',
        "COPY --from=toolchain /root/.nvm /root/.nvm",
        "COPY --from=toolchain /root/.local /root/.local",
        # only what Harbor would apt-install for these harnesses, and only if missing
        "RUN missing=; for p in curl:curl git:git gcc:build-essential make:build-essential stdbuf:coreutils; do "
        'command -v "${p%%:*}" >/dev/null || missing="$missing ${p##*:}"; done; '
        'if [ -n "$missing" ]; then apt-get update && DEBIAN_FRONTEND=noninteractive '
        "apt-get install -y $missing ca-certificates && rm -rf /var/lib/apt/lists/*; fi",
        'RUN NODE_BIN=$(ls -d /root/.nvm/versions/node/v22*/bin | head -1) && '
        'ln -sf "$NODE_BIN/node" /usr/local/bin/node && ln -sf "$NODE_BIN/npm" /usr/local/bin/npm && '
        "echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> /root/.bashrc && node --version",
        # uv keeps Pythons and tools under $XDG_DATA_HOME/uv; images that set it
        # (SWE-rebench) would otherwise hide the prebaked mini-swe-agent from Harbor's
        # install check. Link entries individually so nothing in the image is replaced.
        'RUN X="${XDG_DATA_HOME:-/root/.local/share}"; if [ "$X" != /root/.local/share ]; then '
        'for d in python tools; do mkdir -p "$X/uv/$d"; '
        'for e in /root/.local/share/uv/$d/*; do [ -e "$X/uv/$d/$(basename "$e")" ] || '
        'ln -s "$e" "$X/uv/$d/"; done; done; fi',
    ]
    if user and user not in ("root", "0"):
        lines.append(f"USER {user}")
    return "\n".join(lines) + "\n"


def _docker_ok(*args: str) -> bool:
    return _run(["docker", *args], capture_output=True).returncode == 0


def _docker_retry(*args: str, tries: int = 4) -> bool:
    """docker pull/build with retries: the agent host's network drops DNS intermittently
    (layers already fetched are cached, so a retry resumes rather than restarts)."""
    for i in range(tries):
        if _run(["docker", *args]).returncode == 0:
            return True
        print(f"[prebake] docker {args[0]} failed (attempt {i + 1}/{tries}); retrying", flush=True)
        time.sleep(20)
    return False


def ensure_toolchain() -> str:
    tag = toolchain_tag()
    if not _docker_ok("image", "inspect", tag):
        d = C.RUNS_DIR / "prebake" / "toolchain"
        d.mkdir(parents=True, exist_ok=True)
        (d / "Dockerfile").write_text(toolchain_dockerfile())
        print(f"[prebake] building {tag} (once)", flush=True)
        if not _docker_retry("build", "-t", tag, str(d)):
            raise RuntimeError(f"could not build {tag}")
    return tag


def _image_user(image: str) -> str | None:
    """Pull if needed; return the image's configured user, or None if unusable."""
    if not _docker_ok("image", "inspect", image) and not _docker_retry("pull", image):
        return None
    if not _docker_ok("run", "--rm", "--entrypoint", "sh", image, "-c", "command -v apt-get"):
        return None
    out = _run(["docker", "image", "inspect", "-f", "{{.Config.User}}", image],
                         capture_output=True, text=True)
    return out.stdout.strip()


def _dir_hash(d: Path) -> str:
    h = hashlib.sha1()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(f.relative_to(d).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:12]


def _task_env_image(benchmark: str, task: str, env_dir: Path) -> str | None:
    """Build a Dockerfile-defined task environment unchanged (as Harbor would)."""
    tag = f"ccbench-task/{benchmark}-{task.lower()}:{_dir_hash(env_dir)}"
    if _docker_ok("image", "inspect", tag) or _docker_retry("build", "-t", tag, str(env_dir)):
        return tag
    return None


def prepared_task_dir(benchmark: str, task: str) -> Path:
    """Return the task dir Harbor should run: a prebaked copy if possible, with the
    benchmark's instruction suffix (SWE-rebench's task rules) appended."""
    suffix = C.BENCHMARKS[benchmark].instruction_suffix
    d = _prebaked_dir(benchmark, task)
    if not suffix:
        return d
    if d == C.BENCHMARKS[benchmark].task_dir(task):  # no prebaked copy: plain copy
        plain = C.RUNS_DIR / "prepared_tasks" / benchmark / f"{task}__plain"
        if plain.exists():
            shutil.rmtree(plain)
        shutil.copytree(d, plain)
        d = plain
    ins = d / "instruction.md"
    text = ins.read_text(encoding="utf-8")
    if not text.endswith(suffix):
        ins.write_text(text.rstrip("\n") + suffix, encoding="utf-8", newline="\n")
    return d


def _prebaked_dir(benchmark: str, task: str) -> Path:
    src = C.BENCHMARKS[benchmark].task_dir(task)
    cfg = tomllib.loads((src / "task.toml").read_text(encoding="utf-8"))
    base = (cfg.get("environment") or {}).get("docker_image")
    from_dockerfile = not base and (src / "environment" / "Dockerfile").exists()
    if from_dockerfile:
        base = f"ccbench-task/{benchmark}-{task.lower()}:{_dir_hash(src / 'environment')}"
    if not base:
        return src
    tag = (f"ccbench-agent/{benchmark}-{task.lower()}:"
           + hashlib.sha1(f"{base}|{task_dockerfile(base, '')}".encode()).hexdigest()[:12])
    dst = C.RUNS_DIR / "prepared_tasks" / benchmark / task
    marker = dst / ".ccbench_image"
    if marker.exists() and marker.read_text().strip() == tag and _docker_ok("image", "inspect", tag):
        return dst

    if from_dockerfile and _task_env_image(benchmark, task, src / "environment") is None:
        print(f"[prebake] {benchmark}/{task}: environment build failed; using task as-is", flush=True)
        return src
    user = _image_user(base)
    if user is None:
        print(f"[prebake] {benchmark}/{task}: no apt or image unavailable; using task as-is", flush=True)
        return src
    ensure_toolchain()
    build_dir = C.RUNS_DIR / "prebake" / f"{benchmark}-{task}"
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "Dockerfile").write_text(task_dockerfile(base, user))
    print(f"[prebake] building {tag}", flush=True)
    if not _docker_retry("build", "-t", tag, str(build_dir)):
        print(f"[prebake] build failed for {benchmark}/{task}; using task as-is", flush=True)
        return src

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    toml = (dst / "task.toml").read_text(encoding="utf-8")
    if from_dockerfile:
        toml, n = re.subn(r'(?m)^\[environment\][ \t]*$', f'[environment]\ndocker_image = "{tag}"', toml, count=1)
        assert n == 1, f"{task}: no [environment] table"
    else:
        toml = re.sub(r'(?m)^docker_image\s*=\s*"' + re.escape(base) + '"',
                      f'docker_image = "{tag}"', toml, count=1)
    (dst / "task.toml").write_text(toml, encoding="utf-8")
    (dst / ".ccbench_prebake.json").write_text(json.dumps({"base": base, "image": tag}, indent=2))
    marker.write_text(tag)
    return dst


def main() -> None:
    """Prebake every task in tasks.json for the given plan (default: pilot)."""
    import sys

    plan = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    tasks = json.loads((C.ROOT / "tasks.json").read_text())["benchmarks"]
    ensure_toolchain()
    for b, spec in tasks.items():
        for t in (spec["pilot"] if plan == "pilot" else spec["tasks"]):
            print(f"{b}/{t} -> {prepared_task_dir(b, t)}", flush=True)


if __name__ == "__main__":
    main()
