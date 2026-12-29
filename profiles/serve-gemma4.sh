#!/usr/bin/env bash
set -euo pipefail

# Optimized Expert Cache v5 serve profile for Gemma 4 26B-A4B (8 GiB VRAM / 16 GiB RAM)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LLAMA_SERVER_BIN:-${ROOT}/build/bin/llama-server}"
MODELS_DIR="${MODELS_DIR:-/home/frost/Projects/llama.cpp/models}"
MODEL_DIR="${MODELS_DIR}/gemma-4-26B-A4B-unsloth"

CTX="32k"
VISION=0
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: serve-gemma4.sh [options] [-- <extra llama-server args>]

Options:
  --ctx 32k|96k|128k|256k   Context size at Q8_0 KV (default: 32k)
  --vision                  Enable vision using mmproj-BF16.gguf
  --no-vision               Disable vision (default)
  --host <addr>             Bind host (default: 127.0.0.1)
  --port <port>             Bind port (default: 8080)
  --dry-run, --print        Print command and exit
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ctx) CTX="$2"; shift 2 ;;
        --ctx=*) CTX="${1#*=}"; shift ;;
        --vision) VISION=1; shift ;;
        --no-vision) VISION=0; shift ;;
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --dry-run|--print) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

case "${CTX,,}" in
    32k|32768)   CTX_TOKENS=32768;  CACHE_MIB=3050; UB=1024 ;;
    96k|98304)   CTX_TOKENS=98304;  CACHE_MIB=2000; UB=1024 ;;
    128k|131072) CTX_TOKENS=131072; CACHE_MIB=1500; UB=1024 ;;
    256k|262144) CTX_TOKENS=262144; CACHE_MIB=0;    UB=512  ;;
    *) echo "error: unsupported --ctx '${CTX}' (use 32k, 96k, 128k, or 256k)" >&2; exit 1 ;;
esac

MMPROJ_ARGS=()
if [[ "${VISION}" -eq 1 ]]; then
    MMPROJ="${MODEL_DIR}/mmproj-BF16.gguf"
    if [[ ! -f "${MMPROJ}" ]]; then
        echo "error: mmproj not found at ${MMPROJ}" >&2
        exit 1
    fi
    MMPROJ_ARGS+=(--mmproj "${MMPROJ}")
    if (( CACHE_MIB >= 1556 )); then
        CACHE_MIB=$(( CACHE_MIB - 1300 ))
    else
        # Keep mmproj on CPU at high context so Q8_0 KV + cache do not OOM 8 GiB VRAM
        MMPROJ_ARGS+=(--no-mmproj-offload)
        echo "note: --ctx ${CTX} leaves <1.3 GiB spare VRAM; offloading mmproj to CPU" >&2
    fi
fi

export LLAMA_MOE_CACHE_PROFILE="${MODEL_DIR}/expert-profile.txt"
export LLAMA_MOE_CACHE_HALF_LIFE=256
export LLAMA_MOE_CACHE_ROUTE_BIAS=0.035
export LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1
export LLAMA_MOE_CACHE_RO_PREFILL=1
export GGML_CUDA_FA_Q8=1
export GGML_CUDA_FA_SHARED_F16=1
export GGML_SCHED_HOIST_INPUTS=1

CMD=(
    "${BIN}"
    -m "${MODEL_DIR}/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
    --model-draft "${MODEL_DIR}/mtp-gemma-4-26B-A4B-it-Q4_0.gguf"
    --spec-type draft-mtp
    --spec-draft-n-max 4
    --spec-draft-n-ubatch 128
    -ngl 99
    --n-cpu-moe 26
    --moe-cache-mib "${CACHE_MIB}"
    --moe-cache-cpu-share 0.95
    -c "${CTX_TOKENS}"
    -fa on
    -ctk q8_0 -ctv q8_0
    -ctkd q8_0 -ctvd q8_0
    -b 8192 -ub "${UB}"
    -t 10 -tb 10
    -np 1 -cram 0
    -fit off
    --jinja
    --host "${HOST}"
    --port "${PORT}"
    "${MMPROJ_ARGS[@]}"
    "${EXTRA_ARGS[@]}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf "CTX=%s (%d) CACHE_MIB=%d VISION=%d\n" "${CTX}" "${CTX_TOKENS}" "${CACHE_MIB}" "${VISION}"
    printf "%q " "${CMD[@]}"; echo
    exit 0
fi

exec "${CMD[@]}"
