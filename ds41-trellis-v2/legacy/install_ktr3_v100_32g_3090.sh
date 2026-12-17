#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN Trellis v3 (KTR3) + 汎用 GPU オートマトン インストーラ
# 対象構成: 4x Tesla V100 32GB (128 GiB, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#           = 合計 176 GiB VRAM (100% Zero-SSD Multi-GPU EP + Host-DRAM Engram)
#
# このファイルの責務 (Responsibility):
#   1. V100 (sm_70) + RTX 3090 (sm_86) 混在ファットバイナリ (`--arch "70;86"`) 向けに
#      CUDA 環境・GPU ECC 健全性・Python 仮想環境を検査・構築する。
#   2. KTR3 カーネル + 汎用 GPU オートマトン Gate-1 (`test_ktr3_gate1.cu`) および
#      ハードウェア帯域優先制御 Gate-1 (`test_bus_prio_gate1.cu`) を `-Wall -Wextra -Werror`
#      でビルド＆実機実行し、数値・同期の正しさを確認する。
#   3. `--llama-src` 指定時は `scripts/build_llama_ktr3.sh` で `llama-server` へ
#      opt-in KTR3 フック＋GPU ロジット観測フックを冪等適用・ビルドし、シンボル検証を行う。
#
# 使い方 (Usage):
#   ./install_ktr3_v100_32g_3090.sh                                 # Venv + Gate-1 実機検証のみ
#   ./install_ktr3_v100_32g_3090.sh --llama-src /path/to/llama-src  # + llama-server ビルド一括
#   ./install_ktr3_v100_32g_3090.sh --gate1-devs "0,2" --llama-src /path/to/llama-src
#                                                                   # 3090(sm_86) と V100(sm_70) 両方で Gate-1 実行
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${PKG_ROOT}/.venv-ktr3-v100-3090}"
BUILD_DIR="${BUILD_DIR:-${PKG_ROOT}/build-ktr3-v100-3090}"
# 既定で Tesla V100 (sm_70) + RTX 3090 (sm_86) の両方を単一バイナリへ収録
CUDA_ARCH="${CUDA_ARCH:-70;86}"
# Gate-1 実機テストを走らせる GPU インデックス (カンマ区切りで複数指定可; 既定は GPU 0)
GATE1_DEVS="${GATE1_DEVS:-0}"
LLAMA_SRC=""
JOBS="$(nproc 2>/dev/null || echo 8)"
SKIP_VENV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-src)  LLAMA_SRC="$2"; shift 2 ;;
    --arch)       CUDA_ARCH="$2"; shift 2 ;;
    --gate1-devs) GATE1_DEVS="$2"; shift 2 ;;
    --venv)       VENV_DIR="$2"; shift 2 ;;
    --build-dir)  BUILD_DIR="$2"; shift 2 ;;
    --skip-venv)  SKIP_VENV=1; shift ;;
    -j)           JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--llama-src /path/to/llama-src] [--arch \"70;86\"] [--gate1-devs 0|\"0,2\"] [--venv DIR] [--build-dir DIR] [--skip-venv] [-j N]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================================"
echo " KISN Trellis v3 (KTR3) Installer — 4x V100 32GB + 2x RTX 3090 (arch=${CUDA_ARCH})"
echo " Total target VRAM: 176 GiB (100% Zero-SSD Multi-GPU EP + Host-DRAM Engram)"
echo "============================================================================"

NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit 12.x (supports sm_70 and sm_86)." >&2
  exit 1
fi
echo "[CHECK] nvcc: ${NVCC_BIN} ($("${NVCC_BIN}" --version | tail -n 1))"

# GPU 一覧と ECC 訂正不能エラーの事前チェック (不良 V100 の誤投入を防止)
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[CHECK] Visible GPUs (PCI bus order):"
  CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi \
    --query-gpu=index,pci.bus_id,name,memory.total,ecc.errors.uncorrected.aggregate.device_memory \
    --format=csv,noheader || true
  BAD_ECC="$(nvidia-smi --query-gpu=index,pci.bus_id,ecc.errors.uncorrected.aggregate.device_memory --format=csv,noheader 2>/dev/null \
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

# 2. KTR3 + 汎用 GPU オートマトン + ハードウェア帯域優先制御の Gate-1 ビルド＆実機検証
mkdir -p "${BUILD_DIR}"
GENCODE_FLAGS=()
IFS=';' read -ra ARCH_LIST <<< "${CUDA_ARCH}"
for a in "${ARCH_LIST[@]}"; do
  GENCODE_FLAGS+=(-gencode "arch=compute_${a%a},code=sm_${a}")
done

echo "[BUILD] Compiling KTR3 + Automaton Gate-1 test (${GENCODE_FLAGS[*]})..."
"${NVCC_BIN}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
  -Xcompiler "-Wall -Wextra -Werror" \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/cuda/test_ktr3_gate1.cu" \
  -o "${BUILD_DIR}/test_ktr3_gate1"

if [[ -f "${PKG_ROOT}/cuda/test_bus_prio_gate1.cu" ]]; then
  echo "[BUILD] Compiling Hardware Bus-Priority Gate-1 test (${GENCODE_FLAGS[*]})..."
  "${NVCC_BIN}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
    -Xcompiler "-Wall -Wextra -Werror -pthread" \
    -I"${PKG_ROOT}" \
    "${PKG_ROOT}/cuda/test_bus_prio_gate1.cu" \
    -o "${BUILD_DIR}/test_bus_prio_gate1"
fi

if [[ -f "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" ]]; then
  echo "[BUILD] Compiling Grouped-Expert KTR3 Gate-1 test (${GENCODE_FLAGS[*]})..."
  "${NVCC_BIN}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
    -Xcompiler "-Wall -Wextra -Werror -pthread" \
    -I"${PKG_ROOT}" \
    "${PKG_ROOT}/cuda/test_ktr3_grouped_gate1.cu" \
    -o "${BUILD_DIR}/test_ktr3_grouped_gate1"
fi

if [[ -f "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" ]]; then
  echo "[BUILD] Compiling DSpark Auto-Bypass Gate-1 CPU self-test..."
  g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    "${PKG_ROOT}/runtime/test_kisn_dspark_autobypass.cpp" \
    -o "${BUILD_DIR}/test_kisn_dspark_autobypass"
fi

IFS=',' read -ra DEV_LIST <<< "${GATE1_DEVS}"
for dev_id in "${DEV_LIST[@]}"; do
  echo "[GATE-1] Running KTR3 + Automaton verification on PCI GPU ${dev_id}..."
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${dev_id}" "${BUILD_DIR}/test_ktr3_gate1"
  if [[ -x "${BUILD_DIR}/test_bus_prio_gate1" ]]; then
    echo "[GATE-1] Running Hardware Bus-Priority verification on PCI GPU ${dev_id}..."
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${dev_id}" "${BUILD_DIR}/test_bus_prio_gate1"
  fi
  if [[ -x "${BUILD_DIR}/test_ktr3_grouped_gate1" ]]; then
    echo "[GATE-1] Running Grouped-Expert KTR3 verification on PCI GPU ${dev_id}..."
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${dev_id}" "${BUILD_DIR}/test_ktr3_grouped_gate1"
  fi
done
if [[ -x "${BUILD_DIR}/test_kisn_dspark_autobypass" ]]; then
  echo "[GATE-1] Running DSpark Auto-Bypass CPU self-test..."
  "${BUILD_DIR}/test_kisn_dspark_autobypass"
fi

# 3. 任意: llama-server パッチ適用＆ビルド (sm_70;sm_86 ファットバイナリ＋liburing スタブ自動対応)
if [[ -n "${LLAMA_SRC}" ]]; then
  bash "${PKG_ROOT}/scripts/build_llama_ktr3.sh" \
    --src "${LLAMA_SRC}" \
    --build "${BUILD_DIR}/llama" \
    --arch "${CUDA_ARCH}" \
    -j "${JOBS}"
  echo "[READY] Built KTR3 llama-server at: ${BUILD_DIR}/llama/bin/llama-server"
else
  echo "[INFO] --llama-src not provided; skipped llama-server build."
  echo "       To build llama-server later, run:"
  echo "       ./scripts/build_llama_ktr3.sh --src /path/to/llama-src --build ${BUILD_DIR}/llama --arch \"${CUDA_ARCH}\""
fi

echo ""
echo "[DONE] KTR3 (4x V100 32GB + 2x RTX 3090, arch=${CUDA_ARCH}) setup & Gate-1 complete."
echo "       Standard local paths (local NVMe SSD + Host-DRAM Engram):"
echo "         MODEL_GGUF=\$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf"
echo "         TRELLIS_DIR=\$HOME/ds41_1214_ktr3_107g   # 106.97 GiB (or \$HOME/ds41_1214_ktr3_97g)"
echo "         ENGRAM_DIR=\$HOME/engram/ds41_1214       # 60.1 GiB shards 00043/00044 (pre-warmed to Host DRAM)"
echo ""
echo "       Launch example (place 1st RTX 3090 first in CUDA_VISIBLE_DEVICES as main Dense-Spine GPU):"
echo "       CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \\"
echo "       SERVER_BIN=${BUILD_DIR}/llama/bin/llama-server \\"
echo "       LIB_DIR=${BUILD_DIR}/llama/bin \\"
echo "       MODEL_GGUF=\$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \\"
echo "       TRELLIS_DIR=\$HOME/ds41_1214_ktr3_107g \\"
echo "       ENGRAM_DIR=\$HOME/engram/ds41_1214 \\"
echo "       ./scripts/run_server_ktr3_4xv100_32g_2x3090.sh"
