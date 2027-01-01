#!/bin/bash
# Launch DGX Spark (GB10) 510B DeepSeek-V4.1-Flash-1017 R861 (SM_121a MXFP4 Tensor Core
# + T>=16 Batch-Union, Full 64-72 GiB Arena) paired with a silent Apple Silicon Mac MLX Drafter
# over standard 1GbE LAN (ZERO RoCE required, Swap = 0 B).
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

KISN_DS41_WORKDIR="${KISN_DS41_WORKDIR:?Set KISN_DS41_WORKDIR=/path/to/deepseek41-work}"
MAC_MLX_URL="${MAC_MLX_URL:?Set MAC_MLX_URL=http://<MAC_IP>:18399/v1/chat/completions}"
KISN_DRAFTER_MODEL="${KISN_DRAFTER_MODEL:-mlx-community/Qwen3-30B-A3B-4bit}"
LLAMA_UNIT_GPU_CACHE_GB="${LLAMA_UNIT_GPU_CACHE_GB:-64}"
LLAMA_UNIT_GPU_TC_UNION="${LLAMA_UNIT_GPU_TC_UNION:-1}"
LLAMA_UNIT_GPU_TC_UNION_MIN_T="${LLAMA_UNIT_GPU_TC_UNION_MIN_T:-16}"
PROXY_PORT="${PROXY_PORT:-18425}"

export KISN_DS41_WORKDIR
export KISN_DS41_BIN_DIR="${KISN_DS41_WORKDIR}/build-r861/bin"
export KISN_DS41_CW_BIN="${KISN_DS41_WORKDIR}/ds41_crossword_b128_r861"
export KISN_DRAFTER_MODEL
export LLAMA_UNIT_GPU_CACHE_GB
export LLAMA_UNIT_GPU_TC_UNION
export LLAMA_UNIT_GPU_TC_UNION_MIN_T

echo "[SPARK_R861] Verifier: ${KISN_DS41_CW_BIN} (CACHE_GB=${LLAMA_UNIT_GPU_CACHE_GB}, TC_UNION=${LLAMA_UNIT_GPU_TC_UNION})"
echo "[SPARK_R861] Drafter:  ${MAC_MLX_URL} (${KISN_DRAFTER_MODEL})"

exec python3 -u "${REPO_ROOT}/benchmarks/kimi-k31-2.78t-rdma-link/serve_ds41_v5_standalone_proxy.py" \
    --host 0.0.0.0 \
    --port "${PROXY_PORT}" \
    --drafter-url "${MAC_MLX_URL}" \
    --cache-gb "${LLAMA_UNIT_GPU_CACHE_GB}"
