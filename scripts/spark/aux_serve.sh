#!/usr/bin/env bash
# Start one auxiliary compressor service on the DGX Spark, each in its own venv
# and tmux server (own systemd scope):
#   aux    -> LongCodeZip (GPTQ scorer), ~/ccbench/aux-venv    (transformers 5.x + gptqmodel), port 8100
#   pruner -> SWE-Pruner,                ~/ccbench/pruner-venv (transformers 4.57.1, its tested version), port 8101
# usage: aux_serve.sh <aux|pruner>
set -euo pipefail
NAME=$1
case "$NAME" in
  aux)    VENV="$HOME/ccbench/aux-venv";    PORT=8100; PRELOAD=lcz ;;
  pruner) VENV="$HOME/ccbench/pruner-venv"; PORT=8101; PRELOAD=pruner ;;
  *) echo "unknown service $NAME"; exit 1 ;;
esac
tmux -L "ccbench-$NAME" kill-server 2>/dev/null || true
tmux -L "ccbench-$NAME" new-session -d -s "$NAME"   "cd $HOME/ccbench/repo && PATH=$VENV/bin:$PATH HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/ccbench/repo      $VENV/bin/python -m ccbench.aux_service.server --port $PORT --preload $PRELOAD      > $HOME/ccbench/$NAME.log 2>&1"   </dev/null >/dev/null 2>&1
echo "started $NAME service on :$PORT, log: $HOME/ccbench/$NAME.log"
