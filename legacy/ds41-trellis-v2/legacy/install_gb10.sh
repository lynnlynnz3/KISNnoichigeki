#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN Unified v=2 Bitshift Trellis — 1x DGX Spark (NVIDIA GB10, sm_121a)
# Turnkey One-Command Installer & Gate-1 Verifier
#
# Usage:
#   ./install_gb10.sh                         # Venv + Gate-1 kernel check only
#   ./install_gb10.sh --llama-src /path/to/llama.cpp  # + patch & build llama-server
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${PKG_ROOT}/.venv-gb10}"
BUILD_DIR="${BUILD_DIR:-${PKG_ROOT}/build-gb10}"
LLAMA_SRC=""
JOBS="$(nproc 2>/dev/null || echo 8)"
SKIP_VENV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-src) LLAMA_SRC="$2"; shift 2 ;;
    --venv)      VENV_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --skip-venv) SKIP_VENV=1; shift ;;
    -j)          JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--llama-src /path/to/llama-src] [--venv DIR] [--build-dir DIR] [--skip-venv] [-j N]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================================"
echo " KISN Unified v=2 Bitshift Trellis Installer — NVIDIA GB10 (sm_121a)"
echo "============================================================================"

# 1. Locate CUDA 13.x nvcc capable of sm_121a
NVCC_BIN=""
for cand in /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda-13.1/bin/nvcc /usr/local/cuda-13.0/bin/nvcc "$(command -v nvcc || true)"; do
  if [[ -n "${cand}" && -x "${cand}" ]]; then
    NVCC_BIN="${cand}"
    break
  fi
done
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit 13.x for sm_121a." >&2
  exit 1
fi
echo "[CHECK] nvcc: ${NVCC_BIN} ($("${NVCC_BIN}" --version | tail -n 1))"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi

# 2. Setup Python virtual environment (for encoder & benchmark harness)
if [[ "${SKIP_VENV}" -eq 0 ]]; then
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}" \
    bash "${PKG_ROOT}/scripts/setup_venv.sh" "${VENV_DIR}"
fi

# 3. Compile & execute standalone Gate-1 CUDA kernel + bus-priority verification on real GB10
mkdir -p "${BUILD_DIR}"
echo "[BUILD] Compiling Gate-1 KTR3 kernel & automaton test (-arch=sm_121a)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_121a --use_fast_math \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_ktr3_gate1.cu" \
  -o "${BUILD_DIR}/test_ktr3_gate1"

echo "[BUILD] Compiling Gate-1 bus-priority runtime test (-arch=sm_121a)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_121a --use_fast_math \
  -Xcompiler "-Wall -Wextra -Werror -pthread" \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_bus_prio_gate1.cu" \
  -o "${BUILD_DIR}/test_bus_prio_gate1"

if [[ -f "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" ]]; then
  echo "[BUILD] Compiling Gate-1 Grouped-Expert KTR3 test (-arch=sm_121a)..."
  "${NVCC_BIN}" -O3 -std=c++17 -arch=sm_121a --use_fast_math \
    -Xcompiler "-Wall -Wextra -Werror -pthread" \
    -I"${PKG_ROOT}" \
    "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" \
    -o "${BUILD_DIR}/test_ktr3_grouped_gate1"
fi

if [[ -f "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" ]]; then
  echo "[BUILD] Compiling Gate-1 DSpark Auto-Bypass CPU self-test..."
  g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" \
    -o "${BUILD_DIR}/test_kisn_dspark_autobypass"
fi

echo "[GATE-1] Running KTR3 kernel & automaton verification..."
"${BUILD_DIR}/test_ktr3_gate1"
echo "[GATE-1] Running runtime bus-priority verification..."
"${BUILD_DIR}/test_bus_prio_gate1"
if [[ -x "${BUILD_DIR}/test_ktr3_grouped_gate1" ]]; then
  echo "[GATE-1] Running Grouped-Expert KTR3 verification..."
  "${BUILD_DIR}/test_ktr3_grouped_gate1"
fi
if [[ -x "${BUILD_DIR}/test_kisn_dspark_autobypass" ]]; then
  echo "[GATE-1] Running DSpark Auto-Bypass CPU self-test..."
  "${BUILD_DIR}/test_kisn_dspark_autobypass"
fi

# 4. Optional: Patch & build llama-server with opt-in Unified KTR2/KTR3 hook
if [[ -n "${LLAMA_SRC}" ]]; then
  bash "${PKG_ROOT}/scripts/build_llama_ktr3.sh" \
    --src "${LLAMA_SRC}" --build "${BUILD_DIR}/llama" --arch 121a -j "${JOBS}"
  echo "[READY] Built llama-server at: ${BUILD_DIR}/llama/bin/llama-server"
else
  echo "[INFO] --llama-src not provided; skipped llama-server build."
  echo "       To build llama-server later, run:"
  echo "       ./scripts/build_llama_ktr3.sh --src /path/to/llama-src --build ${BUILD_DIR}/llama --arch 121a"
fi

echo ""
echo "[DONE] GB10 installation & Gate-1 verification complete."
echo "       Place GGUF, KTR3 Zero-SSD (97.45 GiB), and Engram shards (00043/00044, 60.1 GiB) on local internal NVMe SSD."
echo "       Standard local paths:"
echo "         TRELLIS_DIR=\$HOME/ds41_1214_ktr3_97g"
echo "         ENGRAM_DIR=\$HOME/engram/ds41_1214"
echo ""
echo "       Launch example (1x DGX Spark 128 GB, 100% Zero-SSD MoE, Swap=0 B):"
echo "       SERVER_BIN=${BUILD_DIR}/llama/bin/llama-server \\"
echo "       LIB_DIR=${BUILD_DIR}/llama/bin \\"
echo "       MODEL_GGUF=\$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \\"
echo "       TRELLIS_DIR=\$HOME/ds41_1214_ktr3_97g \\"
echo "       ENGRAM_DIR=\$HOME/engram/ds41_1214 \\"
echo "       ./scripts/run_server_dgx_spark.sh"
