#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# KISN Unified v=2 Bitshift Trellis 仮想環境 (venv) セットアップスクリプト
# 対象: NVIDIA GB10 (DGX Spark, sm_121a) および Tesla V100 (sm_70, 4x32GB / 8x16GB)
set -euo pipefail

VENV_DIR="${1:-$PWD/.venv-ds41-trellis}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[SETUP] Creating venv at: ${VENV_DIR}"
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --upgrade pip setuptools wheel

# PyTorch + NumPy (エンコーダ & ベンチマークハーネス用)
# ※CUDA バージョンに合わせて環境変数 TORCH_INDEX_URL で切替可能
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
echo "[SETUP] Installing PyTorch & NumPy from ${TORCH_INDEX_URL}..."
"${VENV_DIR}/bin/pip" install --index-url "${TORCH_INDEX_URL}" torch numpy

echo "[SETUP] Verifying Python / PyTorch / CUDA availability..."
"${VENV_DIR}/bin/python3" -c '
import torch, numpy
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| NumPy:", numpy.__version__)
print("CUDA available:", torch.cuda.is_available(), "| device count:", torch.cuda.device_count())
'
echo "[DONE] Activate with: source ${VENV_DIR}/bin/activate"
