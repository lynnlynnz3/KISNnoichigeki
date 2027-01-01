#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4: Adaptive Mixed-Precision Selective Exact-4bit Re-Verification) インストーラ — DeepSeek-V4.1 (552B)
# 対象構成: 4x Tesla V100 32GB (128 GiB, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#           = 合計 176 GiB VRAM (100% Zero-SSD Multi-GPU EP + Host-DRAM Engram
#             + Host-DRAM Exact-4bit MXFP4 Overlay)
#
# このファイルの責務 (Responsibility):
#   1. V100 (sm_70) + RTX 3090 (sm_86) 混在ファットバイナリ (`--arch "70;86"`) 向けに
#      CUDA 環境・GPU ECC 健全性・Python 仮想環境を検査・構築する。
#   2. KTR3/Grouped/Bus-Priority GPU Gate-1、DSpark Auto-Bypass Gate-1 (6/6)、
#      および KTR4 ECC CPU Gate-1 (`test_kisn_ktr4_ecc.cpp`, 11/11, -Wall -Wextra -Werror)
#      をビルド＆実機実行し、数値・同期・動的ポリシー更新の不変条件を検証する。
#   3. `--llama-src` 指定時は `scripts/build_llama_ktr3.sh` で sm_70;sm_86 `llama-server`
#      を構築し、KTR4 オーバーレイ（Margin-Lock + ルータ重み選別 + DSpark 二重一致 +
#      動的ポリシー変更 C ABI）の組み込み手順またはビルドを完了する。
#
# 使い方 (Usage):
#   ./install_ktr4_v100_32g_3090.sh                                 # Venv + Gate-1 全検証のみ
#   ./install_ktr4_v100_32g_3090.sh --llama-src /path/to/llama-src  # + sm_70;sm_86 llama-server ビルド
#   ./install_ktr4_v100_32g_3090.sh --gate1-devs "0,2" --llama-src /path/to/llama-src
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-${PKG_ROOT}/.venv-ktr4-v100-3090}"
BUILD_DIR="${BUILD_DIR:-${PKG_ROOT}/build-ktr4-v100-3090}"
# 既定で Tesla V100 (sm_70) + RTX 3090 (sm_86) の両方を単一ファットバイナリへ収録
CUDA_ARCH="${CUDA_ARCH:-70;86}"
GATE1_DEVS="${GATE1_DEVS:-0}"
LLAMA_SRC=""
JOBS="$(nproc 2>/dev/null || echo 8)"
SKIP_VENV=0
SKIP_GPU_GATE1=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-src)      LLAMA_SRC="$2"; shift 2 ;;
    --arch)           CUDA_ARCH="$2"; shift 2 ;;
    --gate1-devs)     GATE1_DEVS="$2"; shift 2 ;;
    --venv)           VENV_DIR="$2"; shift 2 ;;
    --build-dir)      BUILD_DIR="$2"; shift 2 ;;
    --skip-venv)      SKIP_VENV=1; shift ;;
    --skip-gpu-gate1) SKIP_GPU_GATE1=1; shift ;;
    -j)               JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--llama-src /path/to/llama-src] [--arch \"70;86\"] [--gate1-devs 0|\"0,2\"] [--venv DIR] [--build-dir DIR] [--skip-venv] [--skip-gpu-gate1] [-j N]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================================"
echo " KISN KTR4 (ECC-KTR4) Installer — DeepSeek-V4.1-Flash-1214 (552B)"
echo " Target: 4x V100 32GB (sm_70) + 2x RTX 3090 24GB (sm_86) = 176 GiB VRAM"
echo " Policy: Zero-SSD KTR3 EP + Host-DRAM Engram + Exact-4bit MXFP4 HARQ"
echo "============================================================================"

NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit 12.x (supports sm_70 and sm_86)." >&2
  exit 1
fi
NVCC_HOST_CXX="${NVCC_HOST_CXX:-}"
if [[ -z "${NVCC_HOST_CXX}" ]] && command -v g++ >/dev/null 2>&1 && command -v g++-13 >/dev/null 2>&1; then
  GCC_MAJOR="$(g++ -dumpversion | cut -d. -f1)"
  if [[ "${GCC_MAJOR}" =~ ^[0-9]+$ ]] && [[ "${GCC_MAJOR}" -ge 15 ]]; then
    NVCC_HOST_CXX="g++-13"
  fi
fi
NVCC_CCBIN_FLAGS=()
if [[ -n "${NVCC_HOST_CXX}" ]]; then
  NVCC_CCBIN_FLAGS=(-ccbin "${NVCC_HOST_CXX}")
fi
echo "[CHECK] nvcc: ${NVCC_BIN} ($("${NVCC_BIN}" --version | tail -n 1))"

# GPU 一覧と ECC 訂正不能エラーの事前チェック (不良 V100 の誤投入を防止)
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[CHECK] Visible GPUs (PCI bus order):"
  CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi \
    --query-gpu=index,pci.bus_id,name,memory.total,ecc.errors.uncorrected.aggregate.device_memory \
    --format=csv,noheader || true
  BAD_ECC="$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi \
    --query-gpu=index,pci.bus_id,ecc.errors.uncorrected.aggregate.device_memory --format=csv,noheader 2>/dev/null \
    | awk -F',' '{gsub(/ /,"",$3); if ($3 ~ /^[1-9][0-9]*$/) print $0}' || true)"
  if [[ -n "${BAD_ECC}" ]]; then
    echo "[WARNING] Uncorrected ECC errors detected on GPU(s) below! Exclude them via CUDA_VISIBLE_DEVICES:" >&2
    echo "${BAD_ECC}" >&2
  fi
fi

# 1. Python 仮想環境セットアップ (エンコーダ・検証ツール用; cu124 で sm_70/sm_86 両対応)
if [[ "${SKIP_VENV}" -eq 0 ]]; then
  if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  python3 -m pip install --upgrade pip >/dev/null
  TORCH_IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
  echo "[VENV] Installing PyTorch (${TORCH_IDX}) + NumPy into ${VENV_DIR}..."
  python3 -m pip install --index-url "${TORCH_IDX}" torch numpy
fi

# 2. Gate-1 単体検証のビルド＆実行 (CPU + GPU)
mkdir -p "${BUILD_DIR}"
GENCODE_FLAGS=()
IFS=';' read -ra ARCH_LIST <<< "${CUDA_ARCH}"
for a in "${ARCH_LIST[@]}"; do
  GENCODE_FLAGS+=(-gencode "arch=compute_${a%a},code=sm_${a}")
done

echo "[BUILD] Compiling KTR4 ECC Gate-1 CPU self-test (11/11, -Wall -Wextra -Werror)..."
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -I"${PKG_ROOT}/runtime" \
  "${PKG_ROOT}/runtime/test_kisn_ktr4_ecc.cpp" \
  -o "${BUILD_DIR}/test_kisn_ktr4_ecc"
echo "[GATE-1] Running KTR4 ECC CPU self-test..."
"${BUILD_DIR}/test_kisn_ktr4_ecc"

if [[ -f "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" ]]; then
  echo "[BUILD] Compiling DSpark Auto-Bypass Gate-1 CPU self-test..."
  g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" \
    -o "${BUILD_DIR}/test_kisn_dspark_autobypass"
  echo "[GATE-1] Running DSpark Auto-Bypass CPU self-test..."
  "${BUILD_DIR}/test_kisn_dspark_autobypass"
fi

echo "[BUILD] Compiling KTR3 + Automaton Gate-1 GPU test (${GENCODE_FLAGS[*]})..."
"${NVCC_BIN}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
  -Xcompiler "-Wall -Wextra -Werror" \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_ktr3_gate1.cu" \
  -o "${BUILD_DIR}/test_ktr3_gate1"

if [[ -f "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" ]]; then
  echo "[BUILD] Compiling Grouped-Expert KTR3 Gate-1 GPU test (${GENCODE_FLAGS[*]})..."
  "${NVCC_BIN}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
    -Xcompiler "-Wall -Wextra -Werror -pthread" \
    -I"${PKG_ROOT}" \
    "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" \
    -o "${BUILD_DIR}/test_ktr3_grouped_gate1"
fi

if [[ -f "${PKG_ROOT}/cuda/test_bus_prio_gate1.cu" ]]; then
  echo "[BUILD] Compiling Hardware Bus-Priority Gate-1 GPU test (${GENCODE_FLAGS[*]})..."
  "${NVCC_BIN}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
    -Xcompiler "-Wall -Wextra -Werror -pthread" \
    -I"${PKG_ROOT}" \
    "${PKG_ROOT}/cuda/test_bus_prio_gate1.cu" \
    -o "${BUILD_DIR}/test_bus_prio_gate1"
fi

if [[ "${SKIP_GPU_GATE1}" -eq 0 ]]; then
  IFS=',' read -ra DEV_LIST <<< "${GATE1_DEVS}"
  for dev_id in "${DEV_LIST[@]}"; do
    echo "[GATE-1] Running GPU verifiers on PCI GPU ${dev_id}..."
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${dev_id}" "${BUILD_DIR}/test_ktr3_gate1"
    if [[ -x "${BUILD_DIR}/test_ktr3_grouped_gate1" ]]; then
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${dev_id}" "${BUILD_DIR}/test_ktr3_grouped_gate1"
    fi
    if [[ -x "${BUILD_DIR}/test_bus_prio_gate1" ]]; then
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${dev_id}" "${BUILD_DIR}/test_bus_prio_gate1"
    fi
  done
else
  echo "[GATE-1] Skipped live GPU Gate-1 execution (--skip-gpu-gate1); all GPU Gate-1 binaries compiled cleanly."
fi

# 3. 任意: sm_70;sm_86 KTR4 llama-server ビルド (ポータブル自動パッチ)
if [[ -n "${LLAMA_SRC}" ]]; then
  echo "[PATCH] Applying portable KTR4 hooks to ${LLAMA_SRC}..."
  python3 "${PKG_ROOT}/scripts/build_ktr4_gb10.py" \
    --patch-llama-src "${LLAMA_SRC}" \
    --pkg-root "${PKG_ROOT}"
  bash "${PKG_ROOT}/scripts/build_llama_ktr3.sh" \
    --src "${LLAMA_SRC}" \
    --build "${BUILD_DIR}/llama" \
    --arch "${CUDA_ARCH}" \
    -j "${JOBS}"
  echo "[READY] Built KTR4 sm_70;sm_86 llama-server at: ${BUILD_DIR}/llama/bin/llama-server"
else
  echo "[INFO] --llama-src not provided; skipped llama-server build."
fi

echo ""
echo "[DONE] DS41 KTR4 (4x V100 32GB + 2x RTX 3090, arch=${CUDA_ARCH}) setup & Gate-1 complete."
echo "       Recommended launch (place 1st RTX 3090 first in CUDA_VISIBLE_DEVICES as main Dense-Spine GPU):"
echo "       CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \\"
echo "       SERVER_BIN=${BUILD_DIR}/llama/bin/llama-server \\"
echo "       LIB_DIR=${BUILD_DIR}/llama/bin \\"
echo "       MODEL_GGUF=\$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \\"
echo "       TRELLIS_DIR=\$HOME/ds41_1214_ktr3_107g \\"
echo "       EXACT_PACK_DIR=\$HOME/ds41_1214_exact_pack \\"
echo "       H64_STUB_DIR=\$HOME/ds41_1214_meta_h64_stub \\"
echo "       ENGRAM_DIR=\$HOME/engram/ds41_1214 \\"
echo "       ./scripts/run_server_ktr4_4xv100_32g_2x3090.sh"
