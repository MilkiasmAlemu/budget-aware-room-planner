#!/usr/bin/env bash
# Start the TESTED model configuration: Qwen2.5-7B-Instruct Q4_K_M on 127.0.0.1:1234, 8192-token context,
# all layers on the GPU (~4.9 GB VRAM on a Tesla T4).  Needs a Slurm GPU allocation and the
# LM Studio llama.cpp runtime + model file that are already on this account (nothing is downloaded).
set -euo pipefail
cd "$(dirname "$0")/.."
if curl -fsS -m 3 http://127.0.0.1:1234/health >/dev/null 2>&1; then
  echo "A model server is already answering on port 1234:"; curl -fsS http://127.0.0.1:1234/v1/models; echo; exit 0
fi
export PLANNER_MODEL_FILE="${PLANNER_MODEL_FILE:-$HOME/.lmstudio/models/lmstudio-community/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf}"
export PLANNER_MODEL_ALIAS=qwen2.5-7b-instruct PLANNER_MODEL_PORT=1234 PLANNER_MODEL_CONTEXT=8192 PLANNER_MODEL_GPU_LAYERS=99
exec bash run-model.sh
