#!/usr/bin/env bash
# Launch the local vLLM server on :8000  (served-model-name: qwen3-30b).
#
# 2026-06-12 — swapped the DEFAULT model from the Coder to the general Instruct:
#   Qwen3-30B-A3B-Instruct-2507  (cyankiwi AWQ, int4/group-32, compressed-tensors).
# Why: the factory's reasoning nodes (review diagnosis, SEI architecture design) need a
# general instruct/reasoning brain, not a code-tuned model. Same 30B-A3B MoE footprint
# (~18 GB weights, 3B active), so it drops onto the 24 GB 4090 with the same budget.
#
# Fully reversible — the coder weights stay cached. Revert with:
#   MODEL="QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ" QUANT=awq_marlin TOOL_PARSER=qwen3_coder ./serve.sh
# One 24 GB 4090 hosts one 30B at a time (two 30B AWQ ~= 34 GB > 24 GB → needs a 2nd card).
#
# --max-model-len 16384: the RT platform sends prompts up to ~6k tokens and requests 2k
# output (8193>8192 overran the old ceiling). KV-cache ~96 KiB/token fits inside
# gpu-memory-utilization=0.85 on the 24 GB 4090.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit}"
QUANT="${QUANT:-compressed-tensors}"
TOOL_PARSER="${TOOL_PARSER:-}"          # set (e.g. hermes / qwen3_coder) to enable --enable-auto-tool-choice
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"   # 0.90: KV fits 16K default; leaves ~1.3GB VRAM for the HHEM gate (torch GPU-only, hard rule)
                                       # scale/zero metadata than the coder's g128 awq_marlin, so 0.85 left the KV
                                       # cache ~0.2 GiB short of a 16384 context. 0.90 fits weights+KV on the 4090.
PORT="${PORT:-8000}"
LOG="${LOG:-/tmp/vllm-30b.log}"
export HF_HOME="${HF_HOME:-/mnt/projects/cache/huggingface}"

TOOL_ARGS=()
if [[ -n "$TOOL_PARSER" ]]; then
  TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
fi

exec .venv/bin/vllm serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  --quantization "$QUANT" --dtype auto \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  "${TOOL_ARGS[@]}" \
  --served-model-name qwen3-30b \
  >> "$LOG" 2>&1
