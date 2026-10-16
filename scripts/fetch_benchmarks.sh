#!/usr/bin/env bash
# Clone the two benchmarks at the commits the study pins (see ccbench/config.py).
set -euo pipefail
cd "$(dirname "$0")/../third_party" 2>/dev/null || { mkdir -p "$(dirname "$0")/../third_party"; cd "$(dirname "$0")/../third_party"; }
fetch() {  # <dir> <repo> <commit>
  # LF endings: task scripts run inside Linux containers
  [ -d "$1/.git" ] || git -c core.autocrlf=false clone --filter=blob:limit=5m "$2" "$1"
  git -C "$1" config core.autocrlf false
  git -C "$1" fetch --depth 1 origin "$3" 2>/dev/null || true
  git -C "$1" checkout -q "$3"
  echo "$1 @ $(git -C "$1" rev-parse --short HEAD)"
}
fetch terminal-bench-2-1 https://github.com/harbor-framework/terminal-bench-2-1 7131e4375048a0e408a8fb404b5f499d726b695b
fetch deep-swe https://github.com/datacurve-ai/deep-swe 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea
