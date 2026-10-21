"""Install recipes for the seven RQ5 terminal-output compression tools.

Each entry is a bash snippet run inside the task container after OpenCode is
installed, using each tool's official OpenCode integration where one exists
(versions pinned). Harbor rewrites ~/.config/opencode/opencode.json right
before the agent starts, so the ``mcp``/``plugin`` entries a tool writes there
are saved to ccbench-tool.json at install time and merged back by
OpenCodeCC (see MERGE_TOOL_CONFIG). Plugin files under
~/.config/opencode/plugins/ and the global AGENTS.md survive untouched.

Caveats recorded for the paper:
  * lowfat and tokf release binaries need glibc >= 2.39; older images fall
    back to ``cargo install`` (slow, but the binary is the same).
  * ztk ships no OpenCode integration; ``ztk`` uses a minimal bridge plugin
    calling ztk's own ``rewrite`` hook (the same entry point as its Claude
    Code hook).
  * LeanCTX's shell hook reaches OpenCode's bash tool through BASH_ENV -> its own
    env.sh (its documented container route), with alias expansion, LEAN_CTX_AGENT=1
    and compress mode; its default track mode only records statistics.
  * tokenjuice's plugin gets a one-line Bun compatibility patch (see its recipe), so
    that its usage statistics can stay on.
"""

from __future__ import annotations

_PRE = r'''set -eo pipefail
# Install from a neutral directory: Harbor runs this in the task's working directory
# (the repository under test), and some setups (LeanCTX's) write project-level files
# (AGENTS.md edits, LEAN-CTX.md) into the current directory, which would alter the task.
cd "$HOME"
export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"; [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh" >/dev/null 2>&1 || true
command -v curl >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates; }
BIN=/usr/local/bin; T=$(mktemp -d); mkdir -p "$HOME/.config/opencode/plugins"
glibc_ok() { v=$(ldd --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo 0); [ "$(printf '%s\n' 2.39 "$v" | sort -V | head -1)" = 2.39 ]; }
# Builds in an isolated, current stable toolchain under /opt so the task image's own
# Rust installation (part of the environment under test) is never modified.
cargo_fallback() { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential pkg-config >/dev/null; export RUSTUP_HOME=/opt/ccbench-rustup CARGO_HOME=/opt/ccbench-cargo; curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path >/dev/null; /opt/ccbench-cargo/bin/cargo install --locked "$1" --root /usr/local; }
'''

# Saves whatever mcp/plugin entries the tool wrote into opencode.json.
_SAVE = r'''
node -e '
const fs=require("fs"),d=process.env.HOME+"/.config/opencode/",p=d+"opencode.json";
let c={}; try { c=JSON.parse(fs.readFileSync(p,"utf8")); } catch (e) {}
const keep={}; for (const k of ["mcp","plugin","instructions","permission"]) if (c[k]) keep[k]=c[k];
fs.writeFileSync(d+"ccbench-tool.json",JSON.stringify(keep,null,2));'
'''

# Run (after Harbor writes opencode.json) to merge the saved entries back.
MERGE_TOOL_CONFIG = r'''[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; node -e '
const fs=require("fs"),d=process.env.HOME+"/.config/opencode/",p=d+"opencode.json",s=d+"ccbench-tool.json";
if (!fs.existsSync(s)) process.exit(0);
const c=fs.existsSync(p)?JSON.parse(fs.readFileSync(p,"utf8")):{}, t=JSON.parse(fs.readFileSync(s,"utf8"));
if (t.mcp) c.mcp=Object.assign({},c.mcp||{},t.mcp);
if (t.plugin) c.plugin=[...new Set([...(c.plugin||[]),...t.plugin])];
if (t.instructions) c.instructions=[...new Set([...(c.instructions||[]),...t.instructions])];
if (t.permission) c.permission=Object.assign({},t.permission,c.permission||{});
fs.writeFileSync(p,JSON.stringify(c,null,2));'
'''

TOOL_INSTALL: dict[str, str] = {
    "rtk": _PRE + r'''curl -fsSL https://github.com/rtk-ai/rtk/releases/download/v1.0.1/rtk-x86_64-unknown-linux-musl.tar.gz | tar -xz -C "$T"
install -m755 "$T/rtk" "$BIN/rtk"
rtk init -g --opencode </dev/null
rtk --version && test -f "$HOME/.config/opencode/plugins/rtk.ts"
''',
    "leanctx": _PRE + r'''curl -fsSL https://github.com/yvgude/lean-ctx/releases/download/v3.11.4/lean-ctx-x86_64-unknown-linux-musl.tar.gz | tar -xz -C "$T"
install -m755 "$(find "$T" -type f -name lean-ctx | head -1)" "$BIN/lean-ctx"
lean-ctx init --agent opencode </dev/null
lean-ctx init --global </dev/null || true
LC_ENV="$(ls "${XDG_CONFIG_HOME:-$HOME/.config}"/lean-ctx/env.sh 2>/dev/null || find "$HOME" "${XDG_CONFIG_HOME:-$HOME}" -path '*lean-ctx*' -name env.sh 2>/dev/null | head -1)"
test -n "$LC_ENV"
cat > /tmp/ccbench_bash_env <<EOF
export LEAN_CTX_AGENT=1
shopt -s expand_aliases
. "$LC_ENV"
lean-ctx-mode compress >/dev/null 2>&1
EOF
# self-check: in a non-interactive shell, git must route through lean-ctx's compressor
BASH_ENV=/tmp/ccbench_bash_env bash -c 'alias git' | grep -q lean_ctx_compress
grep -q lean-ctx "$HOME/.config/opencode/opencode.json"* && lean-ctx --version
''',
    "tokenjuice": _PRE + r'''npm install -g tokenjuice@0.8.5
ln -sf "$(command -v tokenjuice)" "$BIN/tokenjuice"
tokenjuice install opencode </dev/null
TJ="$HOME/.config/opencode/plugins/tokenjuice.js"
test -f "$TJ"
# Bun compatibility (OpenCode runs plugins on Bun 1.3.14): tokenjuice 0.8.5's usage-stats
# writer calls `await directoryHandle.close().catch(...)`; Bun's Dir.close() returns
# undefined, so `.catch` throws and every bash result becomes a tool error. Wrapping the
# call in an async arrow makes both a returned promise and a synchronous throw a caught
# rejection; on Node the behaviour is unchanged. Applied only to the exact pinned code.
[ "$(grep -c 'await directoryHandle\.close()\.catch(' "$TJ")" = 2 ] || { echo "ccbench: tokenjuice plugin differs from 0.8.5; patch not applied" >&2; exit 1; }
sed -i 's/await directoryHandle\.close()\.catch(/await (async () => directoryHandle.close())().catch(/g' "$TJ"
[ "$(grep -c 'directoryHandle\.close()\.catch(' "$TJ")" = 0 ] && [ "$(grep -c 'await (async () => directoryHandle\.close())()\.catch(' "$TJ")" = 2 ]
''',
    "lowfat": _PRE + r'''if glibc_ok; then
  curl -fsSL https://github.com/zdk/lowfat/releases/download/v0.9.0/lowfat-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C "$T"
  install -m755 "$(find "$T" -type f -name lowfat | head -1)" "$BIN/lowfat"
else cargo_fallback lowfat; fi
lowfat opencode install </dev/null
{ test -f "$HOME/.config/opencode/plugins/lowfat.ts" || test -f "$HOME/.config/opencode/plugins/lowfat-v2/index.js"; } && lowfat --version
''',
    "tokf": _PRE + r'''if glibc_ok; then
  curl -fsSL https://github.com/mpecan/tokf/releases/download/tokf-v0.2.54/tokf-v0.2.54-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C "$T"
  install -m755 "$(find "$T" -type f -name tokf | head -1)" "$BIN/tokf"
else cargo_fallback tokf; fi
tokf hook install --tool opencode --global --path "$BIN/tokf" </dev/null
test -f "$HOME/.config/opencode/plugins/tokf.ts" && tokf rewrite "git status" >/dev/null
''',
    "pare": _PRE + r'''PARE_SERVERS="git test search python npm build lint"
npm install -g $(for s in $PARE_SERVERS; do printf '@paretools/%s@0.22.2 ' "$s"; done)
NB="$(npm prefix -g)/bin" PARE_SERVERS="$PARE_SERVERS" node -e '
const fs=require("fs"),p=process.env.HOME+"/.config/opencode/opencode.json";
let c={}; if (fs.existsSync(p)) c=JSON.parse(fs.readFileSync(p,"utf8"));
c.mcp=c.mcp||{};
for (const s of process.env.PARE_SERVERS.split(/\s+/).filter(Boolean))
  c.mcp["pare-"+s]={type:"local",command:[process.execPath,process.env.NB+"/pare-"+s],enabled:true};
fs.writeFileSync(p,JSON.stringify(c,null,2));'
# rules at the commit tagged @paretools/*@0.22.2 (the npm package does not ship them)
curl -fsSL https://raw.githubusercontent.com/Dave-London/Pare/39620a5981aa173027e88b1b893340b58f4ffa84/rules/CLAUDE.md >> "$HOME/.config/opencode/AGENTS.md"
''',
    "ztk": _PRE + r'''curl -fsSL https://github.com/codejunkie99/ztk/releases/download/v0.3.1/ztk-x86_64-linux-musl.tar.gz | tar -xz -C "$T"
install -m755 "$(find "$T" -type f -name ztk | head -1)" "$BIN/ztk"
cat > "$HOME/.config/opencode/plugins/ztk.js" <<'EOF'
// ccbench bridge: ztk has no OpenCode integration; reuse its PreToolUse rewrite hook.
import { spawnSync } from "node:child_process";
const ZtkPlugin = async () => ({
  "tool.execute.before": async (input, output) => {
    if (input.tool !== "bash" || !output?.args?.command) return;
    try {
      const p = spawnSync("/usr/local/bin/ztk", ["rewrite", "--skip-permissions"], {
        input: JSON.stringify({ tool_name: "Bash", tool_input: { command: output.args.command } }),
        encoding: "utf8", timeout: 5000 });
      const s = (p.stdout || "").trim();
      if (p.status !== 0 || !s) return;
      const cmd = JSON.parse(s)?.hookSpecificOutput?.updatedInput?.command;
      if (cmd) output.args.command = cmd;
    } catch { /* passthrough */ }
  },
});
export default ZtkPlugin;
EOF
echo '{"tool_input":{"command":"git status"}}' | ztk rewrite --skip-permissions | grep -q "ztk"
''',
}
TOOL_INSTALL = {k: v + _SAVE for k, v in TOOL_INSTALL.items()}

# Extra environment for the agent process, per tool.
TOOL_ENV: dict[str, dict[str, str]] = {
    "leanctx": {"BASH_ENV": "/tmp/ccbench_bash_env"},
}

# Activation record, read from each tool's own usage log inside the container right
# after the agent finishes (the proxy cannot see these tools: they act below the
# agent), with the XDG dirs the agent ran with. Pare's activation is its MCP calls,
# counted from the trajectory.
TOOL_STATS: dict[str, str] = {
    "rtk": "rtk gain --format json",
    "tokf": "tokf gain --json",
    "lowfat": "lowfat stats; lowfat stats --audit --audit-limit 10000",
    "ztk": "ztk stats",
    "leanctx": "lean-ctx gain --json",
    "tokenjuice": "tokenjuice stats",
}
