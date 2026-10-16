#!/usr/bin/env bash
# Start the auxiliary compressor service (SWE-Pruner skimmer + LongCodeZip
# scorer) on the DGX Spark from its own pinned venv (scripts/spark/aux-venv-requirements.txt),
# kept separate from vLLM's because gptqmodel pulls newer transformers/hub versions.
# usage: aux_serve.sh [preload=pruner,lcz]
set -euo pipefail
PRELOAD=${1:-pruner,lcz}
VENV="$HOME/ccbench/aux-venv"
tmux -L ccbench-aux kill-server 2>/dev/null || true
tmux -L ccbench-aux new-session -d -s aux \
  "cd $HOME/ccbench/repo && PATH=$VENV/bin:$PATH HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/ccbench/repo \
     $VENV/bin/python -m ccbench.aux_service.server --port 8100 --preload $PRELOAD \
     > $HOME/ccbench/aux.log 2>&1" \
  </dev/null >/dev/null 2>&1
echo "started aux service, log: $HOME/ccbench/aux.log"
