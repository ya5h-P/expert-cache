#!/usr/bin/env bash
set -euo pipefail

# Optimized Expert Cache v5 serve profile for Inkling-2-Mini (8 GiB VRAM / 16 GiB RAM)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LLAMA_SERVER_BIN:-${ROOT}/build/bin/llama-server}"
MODELS_DIR="${MODELS_DIR:-/home/frost/Projects/llama.cpp/models}"
MODEL_DIR="${MODELS_DIR}/Inkling-2-Mini"

CTX="32k"
VISION=0
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: serve-inkling2.sh [options] [-- <extra llama-server args>]

Options:
  --ctx 32k|96k|128k|256k   Context size at Q8_0 KV (default: 32k)
  --vision                  Not available (no Inkling-2-Mini mmproj downloaded)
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
    32k|32768)   CTX_TOKENS=32768;  CACHE_MIB=4500; UB=1024 ;;
    96k|98304)   CTX_TOKENS=98304;  CACHE_MIB=3200; UB=512  ;;
    128k|131072) CTX_TOKENS=131072; CACHE_MIB=2500; UB=256  ;;
    256k|262144) CTX_TOKENS=262144; CACHE_MIB=512;  UB=128  ;;
    *) echo "error: unsupported --ctx '${CTX}' (use 32k, 96k, 128k, or 256k)" >&2; exit 1 ;;
esac

if [[ "${VISION}" -eq 1 ]]; then
    echo "error: --vision is not available for Inkling-2-Mini (no mmproj downloaded in ${MODEL_DIR})" >&2
    exit 1
fi

export LLAMA_MOE_CACHE_HALF_LIFE=256
export LLAMA_MOE_CACHE_ROUTE_BIAS=0.02
export LLAMA_MOE_CACHE_RO_PREFILL=1
export LLAMA_MOE_CACHE_LOOP_WEIGHT=1
if [[ -f "${MODEL_DIR}/expert-profile.txt" ]]; then
    export LLAMA_MOE_CACHE_PROFILE="${MODEL_DIR}/expert-profile.txt"
fi
export LLAMA_ROLLING_PREFILL=0

CMD=(
    "${BIN}"
    -m "${MODEL_DIR}/Inkling-2-Mini-UD-Q3_K_XL.gguf"
    -ngl 99
    --n-cpu-moe 24
    --moe-cache-mib "${CACHE_MIB}"
    --moe-cache-cpu-share 0.95
    -c "${CTX_TOKENS}"
    -fa on
    -ctk q8_0 -ctv q8_0
    -b 8192 -ub "${UB}"
    -t 10 -tb 10
    -np 1 -cram 0
    -fit off
    --jinja
    --host "${HOST}"
    --port "${PORT}"
    "${EXTRA_ARGS[@]}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf "CTX=%s (%d) CACHE_MIB=%d VISION=%d\n" "${CTX}" "${CTX_TOKENS}" "${CACHE_MIB}" "${VISION}"
    printf "%q " "${CMD[@]}"; echo
    exit 0
fi

exec "${CMD[@]}"
