#!/usr/bin/env bash
# ROLLBACK: restore the pre-2026-08-19 serving config on :8000.
#
# Captured live from PID 359478 (vLLM 0.21.0 venv, 11h uptime) at 2026-08-19
# immediately before the Qwen3.8-27B cutover. This is the EXACT argv that was
# running, not serve.sh's defaults — the live process had MAX_MODEL_LEN=24576
# and TOOL_PARSER=hermes passed as env overrides, which serve.sh did not default to.
#
#   Model : cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit  (30B-A3B MoE, 3B active)
#   Venv  : .venv          (vLLM 0.21.0)
#   Perf  : 192.7 tok/s decode measured on a 292-token completion
#
# Usage:  ./rollback.sh      (kills whatever holds :8000 first)
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-/mnt/projects/cache/huggingface}"

if pids=$(pgrep -f "bin/vllm serve" || true); [[ -n "${pids:-}" ]]; then
  echo "stopping existing vLLM: $pids"
  kill $pids
  for _ in $(seq 1 60); do pgrep -f "bin/vllm serve" >/dev/null || break; sleep 2; done
  pgrep -f "bin/vllm serve" >/dev/null && { echo "did not exit; SIGKILL"; pkill -9 -f "bin/vllm serve" || true; sleep 5; }
fi

exec .venv/bin/vllm serve cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit \
  --host 0.0.0.0 --port 8000 \
  --quantization compressed-tensors --dtype auto \
  --gpu-memory-utilization 0.89 \
  --max-model-len 24576 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --served-model-name qwen3-30b \
  >> /tmp/vllm-30b.log 2>&1
