#!/usr/bin/env bash
set -euo pipefail
# Generic llama.cpp launcher. With no settings it starts the OPTIONAL 32B model on port 1235 (needs a
# ~46 GB GPU to be practical). The tested/primary configuration is scripts/start-model-7b.sh (7B, port 1234).
studio="$HOME/.lmstudio"
runtime="$studio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.86.0"
vendor="$studio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1"
: "${PLANNER_MODEL_FILE:=$studio/models/Qwen/Qwen2.5-32B-Instruct-GGUF/qwen2.5-32b-instruct-q4_k_m-00001-of-00005.gguf}"
: "${PLANNER_MODEL_ALIAS:=qwen2.5-32b-instruct}"
: "${PLANNER_MODEL_PORT:=1235}"
: "${PLANNER_MODEL_CONTEXT:=8192}"
# GPU layers: all 99 on a 46 GB L40S; on a 15 GB Tesla T4 only ~38 of the 32B model's 65 layers
# fit, the rest run on CPU (slower, ~5-6 min first load). Auto-pick from free VRAM unless set.
if [ -z "${PLANNER_MODEL_GPU_LAYERS:-}" ]; then
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
  if [ "${free_mb:-0}" -ge 30000 ]; then PLANNER_MODEL_GPU_LAYERS=99; else PLANNER_MODEL_GPU_LAYERS=38; fi
fi
: "${SLURM_JOB_ID:?Run this inside a Slurm GPU allocation}"
export LD_LIBRARY_PATH="$runtime:$vendor${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$runtime/llama-server" -m "$PLANNER_MODEL_FILE" --alias "$PLANNER_MODEL_ALIAS" --host 127.0.0.1 --port "$PLANNER_MODEL_PORT" -ngl "$PLANNER_MODEL_GPU_LAYERS" -c "$PLANNER_MODEL_CONTEXT" -np 1 -t "${SLURM_CPUS_ON_NODE:-2}"
