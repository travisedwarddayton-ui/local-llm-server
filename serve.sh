#!/usr/bin/env bash
# Launch the local vLLM server on :8000.
#
# 2026-08-19 — upgraded the DEFAULT model to Qwen3.8-27B (cyankiwi AWQ INT4).
#   Qwen3.8-27B is the ONLY sub-Max open weight in the 3.8 line (released
#   2026-08-05, Apache 2.0, arch Qwen3_5ForConditionalGeneration). There is no
#   Qwen3.8-30B: the 30B-A3B MoE lineage became 35B-A3B and stopped at 3.6.
#
#   Trade-off, measured, accepted deliberately:
#     old  Qwen3-30B-A3B-2507  MoE, 3B active  -> 192.7 tok/s decode
#     new  Qwen3.8-27B         DENSE, 27B active -> bandwidth-bound, far slower
#   The dense model reads ~19.6 GiB of weights per token on a ~1 TB/s card, so
#   decode is roughly 5x slower. Revert in one command with ./rollback.sh.
#
# VRAM budget on the single 24 GiB 4090 (23.99 GiB usable), measured from the
# checkpoint index rather than guessed:
#     language layers (int4)      10.12 GiB
#     linear_attn (bf16, ignored)  3.07 GiB   <- left unquantized by the quantizer
#     lm_head (bf16)               2.37 GiB   <- vocab 248320, untied
#     embeddings                   2.37 GiB
#     visual (bf16)                0.86 GiB   <- skipped via --language-model-only
#     mtp (bf16)                   0.79 GiB
#     TOTAL on disk               19.57 GiB
#   KV cache is cheap for this architecture: layer_types is 48 linear_attention +
#   16 full_attention (full_attention_interval=4), so only 16 of 64 layers hold a
#   KV cache. 2 * 16 layers * 4 kv-heads * 256 head_dim = 64 KiB/token at bf16,
#   32 KiB/token at fp8. 24576 ctx therefore costs 0.75 GiB, not 6 GiB.
#   /srv/hhem_service.py holds 608 MiB of the card at all times (hard rule: the
#   HHEM gate is torch GPU-only), so GPU_MEM_UTIL must leave that alone.
#
# 2026-08-19 attempt 1 OOMed. Measured, not guessed:
#     torch sees 23.52 GiB usable on the card (not 24.00)
#     /srv/hhem_service.py holds                    0.59 GiB
#     "Model loading took"                         18.37 GiB   <- log line
#     activations at profiling peak + cudagraphs    3.74 GiB   <- the problem
#     KV fp8 @ 24576 ctx wanted                     0.77 GiB
#   ...leaving 778 MiB free when it needed 784 MiB. It missed by 6 MiB.
#   The lever is the 3.74 GiB of non-weight memory, which scales with
#   max-num-seqs and max-num-batched-tokens, not with anything about the model.
#   vLLM's defaults size that peak for a serving fleet; this box runs a handful
#   of concurrent interactive callers, so 32 seqs / 8192 batched tokens is
#   generous for the actual load and gives back ~2 GiB.
#   Raising GPU_MEM_UTIL alone does NOT fix this — the OOM was a physical
#   allocation failure on the device, not vLLM refusing to exceed its own budget.
#
#   Attempt 2 (32 seqs / 8192 batched tokens, util 0.95) got past the hard OOM
#   and let vLLM do the arithmetic out loud:
#       Model loading took        18.05 GiB
#       Available KV cache memory  0.43 GiB
#       needs for 24576 ctx        0.91 GiB   -> estimated max len 9408
#   Back-solving, activations + cudagraph reserve was still 3.86 GiB. 8192
#   batched tokens is the culprit: one MLP intermediate at 8192 x 17408 x bf16
#   is 285 MiB, and several are live at once. Dropping to 2048 cuts that ~4x.
#   vLLM also warned that since v0.21.0 the cudagraph reserve comes out of the
#   same budget ("0.95 is equivalent to 0.9103"), which is why util moved to 0.96.
#   Attempt 3 (util 0.96) never reached profiling — vLLM refuses at startup:
#       ValueError: Free memory on device cuda:0 (22.49/23.52 GiB) on startup is
#       less than desired GPU memory utilization (0.96, 22.58 GiB)
#   So the HHEM gate sets a HARD CEILING on this flag: 22.49/23.52 = 0.9562.
#   GPU_MEM_UTIL can never exceed ~0.95 on this box while the gate is resident,
#   no matter what vLLM's "increase it to 0.9897" hint says. The budget has to
#   come out of the activation peak instead, which is what MAX_NUM_BATCHED_TOKENS
#   below is for — and that lever was never actually exercised until attempt 4,
#   because attempt 3 died on this pre-check before it ever profiled.
#
#   2026-08-19 16:47 — 0.95 CAME UP CLEAN AND THEN DIED UNDER REAL TRAFFIC, 9
#   minutes in, mid-request from the CAO container at 172.24.0.5:
#       torch.OutOfMemoryError: Tried to allocate 68.00 MiB.
#       GPU 0 ... of which 76.44 MiB is free
#       vllm.v1.engine.exceptions.EngineDeadError
#   Two 500s went back to the caller and the server shut itself down. The
#   startup ceiling of 0.9562 is NOT the operating ceiling. /srv/hhem_service.py
#   idles at 608 MiB but ALLOCATES MORE WHILE IT RUNS, and vLLM makes transient
#   allocations outside its own pool. At 0.95 the card sat at 23733/24564 MiB
#   with ~76 MiB actually free, so the first concurrent HHEM call killed it.
#   0.90 restores the ~1.7 GiB working margin the original serve.sh called a
#   hard rule ("leaves ~1.3GB VRAM for the HHEM gate, torch GPU-only") — a rule
#   this upgrade should not have overridden. Cost: KV drops ~1.2 GiB, still
#   comfortably above the 0.91 GiB one full-length 24576 request needs.
#
# --language-model-only: sets every modality limit to 0 so the vision encoder is
#   not loaded and not profiled. Every consumer of :8000 (Apostles coach, NYU
#   accelerator, realtimedata-ask, cigar-time, chapter-deck) is text-only. Drop
#   this flag to serve images/video, and give back ~1 GiB of GPU_MEM_UTIL.
#
# --reasoning-parser qwen3: REQUIRED, not optional. Qwen3.8's chat template ends
#   the prompt with a bare "<think>\n" (template line 168), so the model always
#   begins generating inside a thinking block. Without the parser the chain of
#   thought lands in `content` and every downstream consumer sees it verbatim —
#   observed live before this was added:
#     content: 'We need to answer user: "What is 2+2?..." Answer: Four.\n\n\nFour'
#   The closing </think> is a special token and is dropped during detokenisation,
#   so there is not even a tag for a client to strip. With the parser, the
#   thinking goes to `reasoning_content` and `content` holds only the answer.
#   A client that wants to skip thinking entirely (and the tokens it costs at
#   ~49 tok/s) can send chat_template_kwargs={"enable_thinking": false}, which
#   the template handles at line 165 by emitting an empty think block.
#
# --tool-call-parser qwen3_xml: Qwen3.8's chat template emits
#   <tool_call><function=name><parameter=k>v</parameter></function></tool_call>,
#   NOT the hermes JSON-in-tool_call form the 30B-A3B used. Using hermes here
#   silently yields zero parsed tool calls.
#
# --served-model-name lists qwen3-30b FIRST on purpose: litellm-anthropic.yaml,
#   webui/server.py:149, and the NYU/Apostles/realtimedata-ask configs all
#   hardcode that string. The true repo id stays visible in /v1/models[].root.
#
# Revert to the previous generation:
#   ./rollback.sh
# Or serve the 3.6 MoE (keeps ~190 tok/s, one version behind):
#   MODEL=cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit ./serve.sh
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-cyankiwi/Qwen3.8-27B-AWQ-INT4}"
VENV="${VENV:-.venv-vllm027}"            # vLLM 0.27.1 / torch 2.13.0+cu130.
                                         # The old .venv (0.21.0) has no
                                         # Qwen3_5ForCausalLM / Qwen3_5MTP entry.
QUANT="${QUANT:-compressed-tensors}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_xml}"  # set empty to disable tool calling
REASONING_PARSER="${REASONING_PARSER:-qwen3}"  # REQUIRED, see note above
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"  # matches the config the 30B was serving
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"     # 0.95 CRASHED UNDER LOAD — see below
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"  # halves KV to 32 KiB/token
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"                 # see the sizing note above
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
# expandable_segments stops the allocator stranding the last few hundred MiB in
# fragmented blocks — the first attempt died 6 MiB short of its KV allocation.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
SERVED_NAMES="${SERVED_NAMES:-qwen3-30b qwen3.8-27b}"
PORT="${PORT:-8000}"
LOG="${LOG:-/tmp/vllm-30b.log}"
export HF_HOME="${HF_HOME:-/mnt/projects/cache/huggingface}"

EXTRA_ARGS=()
[[ -n "$TOOL_PARSER" ]] && EXTRA_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
[[ -n "$REASONING_PARSER" ]] && EXTRA_ARGS+=(--reasoning-parser "$REASONING_PARSER")
[[ -n "$KV_CACHE_DTYPE" ]] && EXTRA_ARGS+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
[[ "$LANGUAGE_MODEL_ONLY" == "1" ]] && EXTRA_ARGS+=(--language-model-only --mm-processor-cache-gb 0)
[[ -n "$MAX_NUM_SEQS" ]] && EXTRA_ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
[[ -n "$MAX_NUM_BATCHED_TOKENS" ]] && EXTRA_ARGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")

exec "$VENV/bin/vllm" serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  --quantization "$QUANT" --dtype auto \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  "${EXTRA_ARGS[@]}" \
  --served-model-name $SERVED_NAMES \
  >> "$LOG" 2>&1
