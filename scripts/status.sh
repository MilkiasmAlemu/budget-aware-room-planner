#!/usr/bin/env bash
# Show ONLY this project's processes (planner app and llama.cpp model servers) for the current user,
# plus model health.  It never stops anything: to stop one, run `kill <PID>` for the PID shown.
echo "Planner app (uvicorn app:app) and model servers owned by $USER:"
ps -u "$USER" -o pid,etime,args | grep -E "uvicorn app:app|llama-server" | grep -v grep | cut -c1-160 || echo "  none"
for port in 1234 1235; do
  printf "model port %s: " "$port"; curl -fsS -m 3 "http://127.0.0.1:$port/health" 2>/dev/null || printf "not running"; echo
done
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
