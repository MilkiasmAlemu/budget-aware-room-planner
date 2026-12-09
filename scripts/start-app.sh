#!/usr/bin/env bash
# Start the planner web app against the 7B server, with a NEW isolated database (saved rooms are never touched).
# Usage: scripts/start-app.sh [port]        (default 8000; prints the database location)
set -euo pipefail
cd "$(dirname "$0")/.."
port="${1:-8000}"
python_bin="${PLANNER_PYTHON:-$HOME/code/invokeai/.venv/bin/python}"
if ! curl -fsS -m 3 http://127.0.0.1:1234/health >/dev/null 2>&1; then
  echo "WARNING: no model server on port 1234 yet. Manual editing works; AI requests will fail until scripts/start-model-7b.sh is running." >&2
fi
demo_dir="$(mktemp -d)"
echo "Database: $demo_dir/planner.sqlite3   Open: http://127.0.0.1:$port"
export PLANNER_MODEL=qwen2.5-7b-instruct PLANNER_MODEL_URL=http://127.0.0.1:1234/v1
export PLANNER_DB="$demo_dir/planner.sqlite3" PLANNER_CUSTOM_CATALOG="$demo_dir/custom_catalog.json"
exec "$python_bin" -m uvicorn app:app --host 127.0.0.1 --port "$port"
