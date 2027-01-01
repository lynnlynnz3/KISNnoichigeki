#!/bin/bash
# Start a silent Apple Silicon Mac (e.g. M1 Max 64 GB) MLX Drafter server
# inside an isolated ~/Drafter workspace for KISNnoichigeki V5 + DGX Spark (GB10).
set -eu

DRAFTER_DIR="${DRAFTER_DIR:-$HOME/Drafter}"
MLX_MODEL="${MLX_MODEL:-mlx-community/Qwen3-30B-A3B-4bit}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18399}"

mkdir -p "${DRAFTER_DIR}/hf_cache"
export HF_HOME="${DRAFTER_DIR}/hf_cache"

if [ ! -d "${DRAFTER_DIR}/venv" ]; then
    python3 -m venv "${DRAFTER_DIR}/venv"
    "${DRAFTER_DIR}/venv/bin/pip" install --upgrade pip mlx-lm
fi

echo "[MAC_MLX_DRAFTER] Starting ${MLX_MODEL} on http://${HOST}:${PORT} (HF_HOME=${HF_HOME})"
exec "${DRAFTER_DIR}/venv/bin/python" -m mlx_lm server \
    --model "${MLX_MODEL}" \
    --host "${HOST}" \
    --port "${PORT}"
