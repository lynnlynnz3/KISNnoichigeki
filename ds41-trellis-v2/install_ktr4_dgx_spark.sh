#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) インストーラ — 1x NVIDIA DGX Spark (GB10, sm_121a)
# 対象モデル: DeepSeek-V4.1-Flash-1214 (552B)
#
# このファイルの責務 (Responsibility):
#   1. CUDA 13.x (sm_121a) 環境・Python 仮想環境 (PyTorch + NumPy) を構築する。
#   2. KTR4 ECC CPU Gate-1 (11/11, -Wall -Wextra -Werror)、DSpark Auto-Bypass Gate-1 (6/6)、
#      および GB10 実機 GPU Gate-1 (KTR3 / Grouped / Bus-Priority) を全検証する。
#   3. `--llama-src` 指定時は `scripts/build_ktr4_gb10.py --patch-llama-src` で
#      KTR4 フックを冪等適用し、`scripts/build_llama_ktr3.sh --arch 121a` で
#      `llama-server` をビルドする。
#
# 使い方 (Usage):
#   ./install_ktr4_dgx_spark.sh                                # Venv + Gate-1 全検証
#   ./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src # + KTR4 llama-server ビルド
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-${PKG_ROOT}/.venv-ktr4-gb10}"
BUILD_DIR="${BUILD_DIR:-${PKG_ROOT}/build-ktr4-gb10}"
LLAMA_SRC=""
JOBS="$(nproc 2>/dev/null || echo 8)"
SKIP_VENV=0
SKIP_GPU_GATE1=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-src)      LLAMA_SRC="$2"; shift 2 ;;
    --venv)           VENV_DIR="$2"; shift 2 ;;
    --build-dir)      BUILD_DIR="$2"; shift 2 ;;
    --skip-venv)      SKIP_VENV=1; shift ;;
    --skip-gpu-gate1) SKIP_GPU_GATE1=1; shift ;;
    -j)               JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--llama-src /path/to/llama-src] [--venv DIR] [--build-dir DIR] [--skip-venv] [--skip-gpu-gate1] [-j N]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================================"
echo " KISN KTR4 (ECC-KTR4) Installer — DeepSeek-V4.1-Flash-1214 (552B)"
echo " Target: 1x NVIDIA DGX Spark (128 GB UMA, GB10 sm_121a, Local NVMe)"
echo "============================================================================"

NVCC_BIN="${NVCC_BIN:-}"
if [[ -z "${NVCC_BIN}" ]]; then
  DRV_CUDA=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    DRV_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
  fi
  for cand in \
    ${DRV_CUDA:+"/usr/local/cuda-${DRV_CUDA}/bin/nvcc"} \
    /usr/local/cuda/bin/nvcc \
    "$(command -v nvcc || true)" \
    /usr/local/cuda-13.0/bin/nvcc \
    /usr/local/cuda-13.1/bin/nvcc \
    /usr/local/cuda-13.2/bin/nvcc; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      NVCC_BIN="${cand}"
      break
    fi
  done
fi
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit 13.x for sm_121a." >&2
  exit 1
fi
echo "[CHECK] nvcc: ${NVCC_BIN} ($("${NVCC_BIN}" --version | tail -n 1))"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi

if [[ "${SKIP_VENV}" -eq 0 ]]; then
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}" \
    bash "${PKG_ROOT}/scripts/setup_venv.sh" "${VENV_DIR}"
fi

mkdir -p "${BUILD_DIR}"

echo "[BUILD] Compiling KTR4 ECC Gate-1 CPU self-test (11/11, -Wall -Wextra -Werror)..."
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -I"${PKG_ROOT}/runtime" \
  "${PKG_ROOT}/runtime/test_kisn_ktr4_ecc.cpp" \
  -o "${BUILD_DIR}/test_kisn_ktr4_ecc"
echo "[GATE-1] Running KTR4 ECC CPU self-test..."
"${BUILD_DIR}/test_kisn_ktr4_ecc"

if [[ -f "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" ]]; then
  echo "[BUILD] Compiling DSpark Auto-Bypass Gate-1 CPU self-test (6/6)..."
  g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" \
    -o "${BUILD_DIR}/test_kisn_dspark_autobypass"
  echo "[GATE-1] Running DSpark Auto-Bypass CPU self-test..."
  "${BUILD_DIR}/test_kisn_dspark_autobypass"
fi

echo "[BUILD] Compiling KTR3 + Automaton Gate-1 GPU test (-arch=sm_121a)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_121a --use_fast_math \
  -Xcompiler "-Wall -Wextra -Werror" \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_ktr3_gate1.cu" \
  -o "${BUILD_DIR}/test_ktr3_gate1"

echo "[BUILD] Compiling Grouped-Expert KTR3 Gate-1 GPU test (-arch=sm_121a)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_121a --use_fast_math \
  -Xcompiler "-Wall -Wextra -Werror -pthread" \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" \
  -o "${BUILD_DIR}/test_ktr3_grouped_gate1"

echo "[BUILD] Compiling Bus-Priority Gate-1 GPU test (-arch=sm_121a)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_121a --use_fast_math \
  -Xcompiler "-Wall -Wextra -Werror -pthread" \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_bus_prio_gate1.cu" \
  -o "${BUILD_DIR}/test_bus_prio_gate1"

if [[ "${SKIP_GPU_GATE1}" -eq 0 ]]; then
  echo "[GATE-1] Running GB10 GPU verifiers..."
  "${BUILD_DIR}/test_ktr3_gate1"
  "${BUILD_DIR}/test_ktr3_grouped_gate1"
  "${BUILD_DIR}/test_bus_prio_gate1"
else
  echo "[GATE-1] Skipped live GPU Gate-1 execution (--skip-gpu-gate1); all GPU Gate-1 binaries compiled cleanly."
fi

if [[ -n "${LLAMA_SRC}" ]]; then
  echo "[PATCH] Applying portable KTR4 hooks to ${LLAMA_SRC}..."
  python3 "${PKG_ROOT}/scripts/build_ktr4_gb10.py" \
    --patch-llama-src "${LLAMA_SRC}" \
    --pkg-root "${PKG_ROOT}"
  bash "${PKG_ROOT}/scripts/build_llama_ktr3.sh" \
    --src "${LLAMA_SRC}" --build "${BUILD_DIR}/llama" --arch 121a -j "${JOBS}"
  echo "[READY] Built KTR4 llama-server at: ${BUILD_DIR}/llama/bin/llama-server"
else
  echo "[INFO] --llama-src not provided; skipped llama-server build."
fi

echo ""
echo "[DONE] 1x DGX Spark DS41 KTR4 installation & Gate-1 verification complete."
echo "       Launch (1x DGX Spark 128 GB, Local NVMe Exact Overlay, Swap=0 B):"
echo "       LLAMA_KTR4_ECC=1 \\"
echo "       SERVER_BIN=${BUILD_DIR}/llama/bin/llama-server \\"
echo "       LIB_DIR=${BUILD_DIR}/llama/bin \\"
echo "       MODEL_GGUF=\$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \\"
echo "       TRELLIS_DIR=\$HOME/ds41_1214_ktr3_97g \\"
echo "       EXACT_PACK_DIR=\$HOME/ds41_1214_exact_pack \\"
echo "       H64_STUB_DIR=\$HOME/ds41_1214_meta_h64_stub \\"
echo "       ENGRAM_DIR=\$HOME/engram/ds41_1214 \\"
echo "       ./scripts/run_server_dgx_spark.sh"
