#!/usr/bin/env bash
# KISNnoichigeki V5 — 1-Command Standalone Single-DGX-Spark (GB10) Launcher (ZERO RoCE / ZERO 2nd PC)
#
# Co-locates on ONE 117 GiB GB10 workstation (Swap = 0 B):
#   1. Local Drafter  : Qwen4-35B-A3B ALL_MXFP4 + DFlash2 Q8_0 on 127.0.0.1:18399 (~31 GiB UMA)
#   2. Local Verifier : 510B DeepSeek-V4.1-Flash-1017 V5 Crossword (44 GiB GCLOCK Arena) on 0.0.0.0:18420
#
# Usage:
#   KISN_DS41_WORKDIR=/path/to/ds41-work \
#   KISN_QWEN_DIR=/path/to/qwen4-dflash2-bench \
#     bash scripts/serve_single_dgx_spark_ds41_v5.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export KISN_DS41_WORKDIR="${KISN_DS41_WORKDIR:-/path/to/deepseek41-work}"
export KISN_DS41_BIN_DIR="${KISN_DS41_BIN_DIR:-${KISN_DS41_WORKDIR}/build-r859/bin}"
export KISN_DS41_MODEL="${KISN_DS41_MODEL:-${KISN_DS41_WORKDIR}/gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-00001-of-00044.gguf}"
export KISN_DS41_CW_BIN="${KISN_DS41_CW_BIN:-${KISN_DS41_WORKDIR}/ds41_crossword_b128}"

KISN_QWEN_DIR="${KISN_QWEN_DIR:-/path/to/qwen4-dflash2-bench}"
QWEN_SERVER_BIN="${QWEN_SERVER_BIN:-${KISN_QWEN_DIR}/build-cu130-dflash2/bin/llama-server}"
QWEN_MODEL="${QWEN_MODEL:-${KISN_QWEN_DIR}/Qwen4-35B-A3B-ALL_MXFP4.gguf}"
QWEN_DFLASH="${QWEN_DFLASH:-${KISN_QWEN_DIR}/dflash2-models/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"
CUDA_LIB_DIR="${KISN_CUDA_LIB_DIR:-/usr/local/cuda-13.0/lib64}"

DRAFTER_PORT="${DRAFTER_PORT:-18399}"
PROXY_PORT="${PROXY_PORT:-18420}"
ARENA_CACHE_GB="${LLAMA_UNIT_GPU_CACHE_GB:-44}"

cleanup() {
    if [[ -n "${QWEN_PID:-}" ]]; then
        kill "${QWEN_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "[1/2] Starting local Qwen4-35B ALL_MXFP4 + DFlash2 Q8_0 drafter on 127.0.0.1:${DRAFTER_PORT}..."
LD_LIBRARY_PATH="${CUDA_LIB_DIR}:${KISN_QWEN_DIR}/build-cu130-dflash2/bin" \
"${QWEN_SERVER_BIN}" \
    -m "${QWEN_MODEL}" \
    --spec-type draft-dflash2 \
    --model-draft "${QWEN_DFLASH}" \
    --gpu-layers-draft 99 \
    --spec-draft-n-max 7 \
    -ngl 99 -fa on -c 4096 -np 1 --jinja --no-warmup \
    --host 127.0.0.1 --port "${DRAFTER_PORT}" \
    > "${KISN_DS41_WORKDIR}/local_drafter.log" 2>&1 &
QWEN_PID=$!

for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${DRAFTER_PORT}/health" >/dev/null 2>&1; then
        echo "[1/2] Local Qwen4 drafter READY."
        break
    fi
    sleep 1
done

echo "[2/2] Starting 510B DeepSeek-V4.1-Flash-1017 V5 Crossword proxy on :${PROXY_PORT} (CACHE_GB=${ARENA_CACHE_GB}, Swap=0 B)..."
exec python3 "${REPO_ROOT}/benchmarks/kimi-k31-2.78t-rdma-link/serve_ds41_v5_standalone_proxy.py" \
    --host 0.0.0.0 \
    --port "${PROXY_PORT}" \
    --drafter-url "http://127.0.0.1:${DRAFTER_PORT}/v1/chat/completions" \
    --cache-gb "${ARENA_CACHE_GB}"
