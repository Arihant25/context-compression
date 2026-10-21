#!/usr/bin/env bash
# Start (or replace) the target-model server on the DGX Spark from the pinned
# venv (scripts/spark/vllm-venv-requirements.txt; vLLM 0.27.1, CUDA 13).
# usage: vllm_serve.sh <served-name> <hf-id> <max-model-len> <gpu-mem-util> [extra vllm args...]
set -euo pipefail
NAME=$1 HF_ID=$2 MAXLEN=$3 MEM=$4; shift 4
cd "$HOME"  # relative paths in vLLM args (e.g. --chat-template) resolve from here
VENV="$HOME/ccbench/vllm-venv"
LOG="$HOME/ccbench/vllm-$NAME.log"
tmux -L ccbench-vllm kill-server 2>/dev/null || true
[ -f "$LOG" ] && mv "$LOG" "$LOG.$(date +%s)"  # keep the previous log (diagnosing restarts)
# Each Spark service runs on its own tmux server (-L) so that it lives in its
# own systemd session scope: an OOM kill in one service cannot take the others down.
# MAX_JOBS bounds flashinfer/nvcc JIT parallelism (each cicc can use ~8 GB).
# wait for the previous server to release the GPU
for _ in $(seq 60); do pgrep -f "vllm-venv/bin/vllm serve" >/dev/null || break; sleep 2; done
ARGS=$(printf '%q ' "$@")
tmux -L ccbench-vllm new-session -d -s vllm \
  "PATH=$VENV/bin:$PATH MAX_JOBS=4 HF_HUB_OFFLINE=1 VLLM_SERVER_DEV_MODE=1 $VENV/bin/vllm serve $HF_ID \
     --served-model-name $NAME --host 127.0.0.1 --port 8000 \
     --max-model-len $MAXLEN --gpu-memory-utilization $MEM \
     --enable-prefix-caching $ARGS > $LOG 2>&1" \
  </dev/null >/dev/null 2>&1
echo "started vLLM ($NAME), log: $LOG"
