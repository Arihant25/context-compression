#!/usr/bin/env bash
# Start the Zeus GPU energy service (idempotent) in a tmux session on the Spark.
set -euo pipefail
if curl -sf http://127.0.0.1:8200/now >/dev/null 2>&1; then echo "zeus service already running"; exit 0; fi
VENV="$HOME/ccbench/venv"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q "zeus @ https://github.com/ml-energy/zeus/archive/42d76acd88627ecd5b1532ed8823506eadc0e5c2.tar.gz" fastapi "uvicorn>=0.30"
fi
tmux -L ccbench-zeus kill-server 2>/dev/null || true
# detach stdio so a non-interactive ssh caller does not wait on tmux's fds
tmux -L ccbench-zeus new-session -d -s zeus \
  "cd $HOME/ccbench/repo && $VENV/bin/python -m ccbench.energy.zeus_service --port 8200 2>&1 | tee -a $HOME/ccbench/zeus.log" \
  </dev/null >/dev/null 2>&1
for _ in $(seq 60); do curl -sf http://127.0.0.1:8200/now >/dev/null 2>&1 && { echo "zeus service up"; exit 0; }; sleep 1; done
echo "zeus service failed to start"; tail -20 "$HOME/ccbench/zeus.log"; exit 1
