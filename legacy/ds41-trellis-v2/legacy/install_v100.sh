#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN Unified v=2 Bitshift Trellis — Tesla V100 (sm_70: 4x 32GB / 8x 16GB)
# Turnkey One-Command Installer & Gate-1 Verifier
#
# Usage:
#   ./install_v100.sh                                 # Venv + Gate-1 kernel check (sm_70)
#   ./install_v100.sh --llama-src /path/to/llama.cpp  # + patch & build llama-server (sm_70)
#   ./install_v100.sh --arch "70;86" --llama-src ...  # Mixed V100 (sm_70) + RTX 3090 (sm_86)
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${PKG_ROOT}/.venv-v100}"
BUILD_DIR="${BUILD_DIR:-${PKG_ROOT}/build-v100}"
CUDA_ARCH="${CUDA_ARCH:-70}"
LLAMA_SRC=""
JOBS="$(nproc 2>/dev/null || echo 8)"
SKIP_VENV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-src) LLAMA_SRC="$2"; shift 2 ;;
    --arch)      CUDA_ARCH="$2"; shift 2 ;;
    --venv)      VENV_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --skip-venv) SKIP_VENV=1; shift ;;
    -j)          JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--llama-src /path/to/llama-src] [--arch 70|\"70;86\"] [--venv DIR] [--build-dir DIR] [--skip-venv] [-j N]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================================"
echo " KISN Unified v=2 Bitshift Trellis Installer — Tesla V100 (arch=${CUDA_ARCH})"
echo "============================================================================"

NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit (12.x recommended for sm_70)." >&2
  exit 1
fi
echo "[CHECK] nvcc: ${NVCC_BIN} ($("${NVCC_BIN}" --version | tail -n 1))"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,ecc.errors.uncorrected.aggregate.device_memory --format=csv,noheader || true
fi

# 1. Setup Python virtual environment
if [[ "${SKIP_VENV}" -eq 0 ]]; then
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}" \
    bash "${PKG_ROOT}/scripts/setup_venv.sh" "${VENV_DIR}"
fi

# 2. Compile & run Gate-1 CUDA kernel + runtime verification on real GPU(s)
mkdir -p "${BUILD_DIR}"
GENCODE_FLAGS=()
IFS=';' read -ra ARCH_LIST <<< "${CUDA_ARCH}"
for a in "${ARCH_LIST[@]}"; do
  GENCODE_FLAGS+=(-gencode "arch=compute_${a%a},code=sm_${a}")
done

echo "[BUILD] Compiling Gate-1 kernel test (${GENCODE_FLAGS[*]})..."
"${NVCC_BIN}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
  "${PKG_ROOT}/cuda/test_kisn_trellis_v2.cu" \
  -o "${BUILD_DIR}/test_kisn_trellis_v2"

echo "[BUILD] Compiling Gate-1 runtime roundtrip test (${GENCODE_FLAGS[*]})..."
"${NVCC_BIN}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/runtime/test_runtime_roundtrip.cu" \
  -o "${BUILD_DIR}/test_runtime_roundtrip"

echo "[GATE-1] Running standalone kernel verification & honest PRNG microbenchmark on GPU 0..."
CUDA_DEVICE_ORDER=PCI_BUS_ID "${BUILD_DIR}/test_kisn_trellis_v2"
echo "[GATE-1] Running full-pipeline runtime roundtrip verification..."
CUDA_DEVICE_ORDER=PCI_BUS_ID "${BUILD_DIR}/test_runtime_roundtrip"

# 3. Optional: Patch & build llama-server (includes automatic liburing fallback stub)
if [[ -n "${LLAMA_SRC}" ]]; then
  bash "${PKG_ROOT}/scripts/build_llama_trellis.sh" \
    --src "${LLAMA_SRC}" --build "${BUILD_DIR}/llama" --arch "${CUDA_ARCH}" -j "${JOBS}"
  echo "[READY] Built llama-server at: ${BUILD_DIR}/llama/bin/llama-server"
else
  echo "[INFO] --llama-src not provided; skipped llama-server build."
  echo "       To build llama-server later, run:"
  echo "       ./scripts/build_llama_trellis.sh --src /path/to/llama-src --build ${BUILD_DIR}/llama --arch \"${CUDA_ARCH}\""
fi

echo ""
echo "[DONE] V100 (arch=${CUDA_ARCH}) installation & Gate-1 verification complete."
echo "       Launch example for 4x Tesla V100 32GB (100% Zero-SSD EP + Host-DRAM Engram):"
echo "       CUDA_VISIBLE_DEVICES=0,1,2,3 \\"
echo "       SERVER_BIN=${BUILD_DIR}/llama/bin/llama-server \\"
echo "       LIB_DIR=${BUILD_DIR}/llama/bin \\"
echo "       MODEL_GGUF=\$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \\"
echo "       TRELLIS_DIR=\$HOME/ds41_1214_trellis_v2_106g \\"
echo "       ENGRAM_DIR=\$HOME/engram/ds41_1214 \\"
echo "       ./scripts/run_server_4x_v100_32gb.sh"
