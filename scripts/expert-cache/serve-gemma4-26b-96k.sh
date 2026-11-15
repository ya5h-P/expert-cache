#!/usr/bin/env bash
# Serve Gemma 4 26B-A4B at 96k context (98,304 tokens) with the expert cache and MTP speculative decoding
# on an 8 GB NVIDIA GPU, maintaining >= 500 MiB of free VRAM headroom (~7.30-7.35 GiB used / ~510-564 MiB free).
# OpenAI-compatible API on http://127.0.0.1:8080/v1, model name gemma-4-26b-a4b-qat.
#
# Settings (env), defaults tuned on an RTX 4060 Laptop 8 GB + i7-13620H:
#   CTX=98304     96k context size
#   N_CPU_MOE=30  all 30 MoE expert layers in system RAM, cached via LLAMA_EXPERT_CACHE
#   EC_SLOTS=24   GPU cache slots per layer (24 * 30 * 3.19 MiB = 2,163.8 MiB VRAM; 720 cached experts)
#   EC_BUDGET=4   experts promoted to GPU per token
#   FA_Q8=2       direct q8_0 FlashAttention for all batch sizes on D=512 global layers (saves 142.75 MiB compute buffer at 96k)
#   THREADS=10    CPU threads
#   UBATCH=1024   prompt tokens per GPU pass
#   DRAFT_UB=128  the MTP drafter's own ubatch (33 MiB compute buffer with shared FA scratch)
#   MTP=1         MTP speculative decoding (0 = off), DRAFT_N=4 draft tokens
#   MODEL_DIR     where the GGUF files are (default: models/ in this repo)
#   EXTRA         extra llama-server arguments
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
if [[ -n "${MODEL_DIR:-}" ]]; then
  DIR="$MODEL_DIR"
elif [[ -f "$REPO/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf" ]]; then
  DIR="$REPO/models"
else
  DIR="$REPO/../models/gemma-4-26B-A4B-unsloth"
fi
BIN="${BIN:-$REPO/build/bin/llama-server}"

SPEC=()
if [[ "${MTP:-1}" == 1 ]]; then
  SPEC=(--model-draft "$DIR/mtp-gemma-4-26B-A4B-it-Q4_0.gguf"
        --spec-type draft-mtp --spec-draft-n-max "${DRAFT_N:-4}")
fi

export LLAMA_EXPERT_CACHE="${EC_SLOTS:-24}"
export LLAMA_EXPERT_CACHE_BUDGET="${EC_BUDGET:-4}"
export LLAMA_DRAFT_UBATCH="${DRAFT_UB:-128}"
export LLAMA_EXPERT_CACHE_PROFILE="${EC_PROFILE:-$HERE/expert-profile.txt}"
export GGML_CUDA_FA_Q8="${FA_Q8:-2}"

exec "$BIN" \
  -m "$DIR/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf" \
  "${SPEC[@]}" \
  --alias gemma-4-26b-a4b-qat \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" \
  -ngl 99 -ot "\.ffn_.*_exps\.=CPU" \
  -c "${CTX:-98304}" -fa on -ctk "${KV:-q8_0}" -ctv "${KV:-q8_0}" -ub "${UBATCH:-1024}" \
  -t "${THREADS:-10}" -tb "${THREADS:-10}" -np 1 \
  -cram "${CACHE_RAM:-0}" \
  --jinja \
  ${EXTRA:-} \
  "$@"
