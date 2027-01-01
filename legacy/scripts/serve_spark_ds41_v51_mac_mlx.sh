#!/bin/bash
# Launch DGX Spark (GB10) DeepSeek-V4.1-Flash-1017 (552B MoE / 748.49B incl. Engram)
# KISNnoichigeki v5.1 — 3-Branch Adaptive Crossword + In-Process 552B AR Escalation (0 extra RAM)
# Default high-fidelity config: ZERO routing distortion (MID_TOPK=0, CACHE_BONUS=0.0),
# SM_121a Full-TC MXFP4 Batch-Union (TC_UNION=3), M=768, M_DEMAND=256, CACHE_GB=68, Swap = 0 B.
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

KISN_DS41_WORKDIR="${KISN_DS41_WORKDIR:?Set KISN_DS41_WORKDIR=/path/to/deepseek41-work}"
MAC_MLX_URL="${MAC_MLX_URL:?Set MAC_MLX_URL=http://<DRAFTER_IP>:18399/v1/chat/completions}"
KISN_DRAFTER_MODEL="${KISN_DRAFTER_MODEL:-mlx-community/Qwen3-30B-A3B-4bit}"
LLAMA_UNIT_GPU_CACHE_GB="${LLAMA_UNIT_GPU_CACHE_GB:-68}"
LLAMA_UNIT_GPU_M="${LLAMA_UNIT_GPU_M:-768}"
LLAMA_UNIT_GPU_M_DEMAND="${LLAMA_UNIT_GPU_M_DEMAND:-256}"
LLAMA_UNIT_GPU_MID_TOPK="${LLAMA_UNIT_GPU_MID_TOPK:-0}"
LLAMA_UNIT_GPU_CACHE_BONUS="${LLAMA_UNIT_GPU_CACHE_BONUS:-0.0}"
LLAMA_UNIT_GPU_TC_UNION="${LLAMA_UNIT_GPU_TC_UNION:-3}"
KISN_DS41_UBATCH="${KISN_DS41_UBATCH:-512}"
PROXY_PORT="${PROXY_PORT:-18427}"

export KISN_DS41_WORKDIR
export KISN_DS41_BIN_DIR="${KISN_DS41_BIN_DIR:-${KISN_DS41_WORKDIR}/build-r862/bin}"
export KISN_DS41_V51_BIN="${KISN_DS41_V51_BIN:-${KISN_DS41_WORKDIR}/ds41_crossword_v51}"
export KISN_DRAFTER_MODEL
export LLAMA_UNIT_GPU_CACHE_GB
export LLAMA_UNIT_GPU_M
export LLAMA_UNIT_GPU_M_DEMAND
export LLAMA_UNIT_GPU_MID_TOPK
export LLAMA_UNIT_GPU_CACHE_BONUS
export LLAMA_UNIT_GPU_TC_UNION
export KISN_DS41_UBATCH

echo "[SPARK_V5.1] Engine:  ${KISN_DS41_V51_BIN} (M=${LLAMA_UNIT_GPU_M}, md=${LLAMA_UNIT_GPU_M_DEMAND}, mtk=${LLAMA_UNIT_GPU_MID_TOPK}, cb=${LLAMA_UNIT_GPU_CACHE_BONUS}, TC=${LLAMA_UNIT_GPU_TC_UNION}, ub=${KISN_DS41_UBATCH}, C=${LLAMA_UNIT_GPU_CACHE_GB}G)"
echo "[SPARK_V5.1] Drafter: ${MAC_MLX_URL} (${KISN_DRAFTER_MODEL})"

exec python3 -u "${SCRIPT_DIR}/serve_spark_ds41_v51_adaptive.py" \
    --host 0.0.0.0 \
    --port "${PROXY_PORT}" \
    --drafter-url "${MAC_MLX_URL}" \
    --drafter-model "${KISN_DRAFTER_MODEL}" \
    --cache-gb "${LLAMA_UNIT_GPU_CACHE_GB}" \
    --unit-m "${LLAMA_UNIT_GPU_M}" \
    --unit-m-demand "${LLAMA_UNIT_GPU_M_DEMAND}" \
    --mid-topk "${LLAMA_UNIT_GPU_MID_TOPK}" \
    --cache-bonus "${LLAMA_UNIT_GPU_CACHE_BONUS}"
