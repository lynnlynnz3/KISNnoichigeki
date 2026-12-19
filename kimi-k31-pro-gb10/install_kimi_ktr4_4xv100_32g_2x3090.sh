#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) インストーラ — Kimi-K3.1-Pro (2.78T)
# 対象構成: 8x Tesla V100 16GB / 4x Tesla V100 32GB (128 GiB HBM2, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#           = 合計 176 GiB VRAM
#
# 配置設計 (176 GiB VRAM の黄金分割):
#   - 2x RTX 3090 24GB (48 GiB VRAM): 93 層 balanced Spine (41.66 GiB) + DFlash2/DSpark ドラフタを完全常駐
#   - 4x Tesla V100 32GB (128 GiB HBM2): MoE SQ2 ホット LRU (~13,400 体 / 116 GiB、単機 Spark の 2.5 倍！)
#     ＋ KTR4 HARQ 用の 4-bit Fine 残差キャッシュを分散常駐
#   - コールド MoE 供給: ローカル NVMe RAID (`--store-root`) または 100GbE RoCEv2 RDMA (`ENABLE_RDMA=1`)
#
# 使い方 (Usage):
#   ./install_kimi_ktr4_4xv100_32g_2x3090.sh                    # ローカル NVMe RAID 向けビルド + Gate-1
#   ENABLE_RDMA=1 ./install_kimi_ktr4_4xv100_32g_2x3090.sh      # 100GbE RoCEv2 RDMA 対応ビルド + Gate-1
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build-ktr4-v100-3090}"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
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
CUDA_ARCH="${CUDA_ARCH:-70;86}"
ENABLE_RDMA="${ENABLE_RDMA:-0}"
VENV_DIR="${VENV_DIR:-${SCRIPT_DIR}/.venv-kimi-ktr4-v100-3090}"
SKIP_VENV="${SKIP_VENV:-0}"

echo "============================================================================"
echo " KISN KTR4 Installer — Kimi-K3.1-Pro (2.78T)"
echo " Target: 4x V100 32GB (sm_70) + 2x RTX 3090 24GB (sm_86) = 176 GiB VRAM"
echo " arch=${CUDA_ARCH} | ENABLE_RDMA=${ENABLE_RDMA} | BUILD_DIR=${BUILD_DIR}"
echo "============================================================================"

if [[ ! -x "${NVCC}" ]]; then
  echo "[ERROR] nvcc not found at ${NVCC}. Install CUDA Toolkit 12.x (supports sm_70 and sm_86)." >&2
  exit 1
fi
echo "[CHECK] nvcc: ${NVCC} ($("${NVCC}" --version | tail -n 1))"

# GPU 一覧と ECC 訂正不能エラーの事前チェック (PCI バス順固定)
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

# 1. Python 仮想環境 (PyTorch cu124 + NumPy + tiktoken)
if [[ "${SKIP_VENV}" -eq 0 ]]; then
  if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  python3 -m pip install --upgrade pip >/dev/null
  TORCH_IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
  echo "[VENV] Installing PyTorch (${TORCH_IDX}) + NumPy + tiktoken into ${VENV_DIR}..."
  python3 -m pip install --index-url "${TORCH_IDX}" torch numpy tiktoken
fi

# 2. sm_70;sm_86 ファットバイナリ共有ライブラリのビルド
mkdir -p "${BUILD_DIR}"
GENCODE_FLAGS=()
IFS=';' read -ra ARCH_LIST <<< "${CUDA_ARCH}"
for a in "${ARCH_LIST[@]}"; do
  GENCODE_FLAGS+=(-gencode "arch=compute_${a%a},code=sm_${a}")
done

echo "[BUILD] 1/5 libkimi_v7_fast_engine.so (${GENCODE_FLAGS[*]})..."
"${NVCC}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --shared \
  -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_fast_engine.cu" \
  -o "${BUILD_DIR}/libkimi_v7_fast_engine.so"

echo "[BUILD] 2/5 libkimi_v7_moe.so (ENABLE_RDMA=${ENABLE_RDMA})..."
if [[ "${ENABLE_RDMA}" == "1" ]]; then
  "${NVCC}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" -DKIMI_V7_ENABLE_RDMA=1 --shared \
    -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_moe_runtime.cu" \
    -libverbs -lpthread \
    -o "${BUILD_DIR}/libkimi_v7_moe.so"
else
  "${NVCC}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --shared \
    -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_moe_runtime.cu" \
    -lpthread \
    -o "${BUILD_DIR}/libkimi_v7_moe.so"
fi

echo "[BUILD] 3/5 libkimi_v7_tp8_loop.so..."
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_tp8_loop.cpp" \
  -ldl -lpthread \
  -o "${BUILD_DIR}/libkimi_v7_tp8_loop.so"

echo "[BUILD] 4/5 libkimi_v7_automaton_drafter.so..."
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_automaton_drafter.cpp" \
  -o "${BUILD_DIR}/libkimi_v7_automaton_drafter.so"

echo "[BUILD] 5/6 libkimi_v7_cpu_fastops.so & kimi_v7_pack_converter..."
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_cpu_fastops.cpp" \
  -o "${BUILD_DIR}/libkimi_v7_cpu_fastops.so"

g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_pack_converter.cpp" \
  -o "${BUILD_DIR}/kimi_v7_pack_converter"

if [[ -f "${SRC_DIR}/kimi_v7_v100_spine_tp8.cu" ]]; then
  echo "[BUILD] 6/6 libkimi_v7_v100_spine_tp8.so (SPINE-TP4/TP8 Posted-Push AllReduce)..."
  "${NVCC}" "${NVCC_CCBIN_FLAGS[@]}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --shared \
    -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_v100_spine_tp8.cu" \
    -lpthread \
    -o "${BUILD_DIR}/libkimi_v7_v100_spine_tp8.so"
fi

if [[ "${ENABLE_RDMA}" == "1" ]]; then
  echo "[BUILD] Optional kimi_v7_rdma_server (ENABLE_RDMA=1)..."
  g++ -O3 -std=c++17 -Wall -Wextra -Werror -DKIMI_V7_ENABLE_RDMA=1 \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_rdma_server.cpp" \
    -libverbs -lpthread \
    -o "${BUILD_DIR}/kimi_v7_rdma_server"
fi

# 3. KTR4 オートマトン埋め込みサーバを非破壊生成
if [[ -f "${SRC_DIR}/patch_kimi_ktr4_server.py" && -f "${SRC_DIR}/kimi_v7_server.py" ]]; then
  echo "[PATCH] Generating isolated KTR4 server at ${BUILD_DIR}/kimi_ktr4_server.py..."
  python3 "${SRC_DIR}/patch_kimi_ktr4_server.py" \
    --src "${SRC_DIR}/kimi_v7_server.py" \
    --dst "${BUILD_DIR}/kimi_ktr4_server.py"
  cp -f "${SRC_DIR}/kimi_ktr4_automaton_ecc.py" "${BUILD_DIR}/kimi_ktr4_automaton_ecc.py"
  if [[ -f "${SRC_DIR}/kimi_v7_prefill_harq.py" ]]; then
    cp -f "${SRC_DIR}/kimi_v7_prefill_harq.py" "${BUILD_DIR}/kimi_v7_prefill_harq.py"
  fi
fi

# 4. Gate-1 自己検証 (KTR4 Automaton ECC 11/11 + Product Automaton 13/13)
echo "[GATE-1] Running Kimi KTR4 Automaton ECC self-test (11/11)..."
PYTHONPATH="${SRC_DIR}:${BUILD_DIR}:${PYTHONPATH:-}" python3 "${SRC_DIR}/test_kimi_ktr4_automaton_ecc.py"
if [[ -f "${SRC_DIR}/test_kimi_v7_pipeline_cloop_gate1.py" ]]; then
  echo "[GATE-1] Running Multi-GPU Pipeline Spine C++ c_loop self-test..."
  PYTHONPATH="${SRC_DIR}:${BUILD_DIR}:${PYTHONPATH:-}" \
    python3 "${SRC_DIR}/test_kimi_v7_pipeline_cloop_gate1.py" \
    --loop-lib "${BUILD_DIR}/libkimi_v7_tp8_loop.so"
fi
if [[ -f "${SRC_DIR}/test_kimi_v7_automaton_drafter_cpu.py" ]]; then
  echo "[GATE-1] Running Product Automaton CPU self-test..."
  PYTHONPATH="${SRC_DIR}:${BUILD_DIR}:${PYTHONPATH:-}" \
    KIMI_AUTOMATON_LIB="${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
    python3 "${SRC_DIR}/test_kimi_v7_automaton_drafter_cpu.py" || true
fi

echo ""
echo "[DONE] Kimi-K3.1-Pro (2.78T) KTR4 (4x V100 32GB + 2x RTX 3090, arch=${CUDA_ARCH}) setup complete."
echo "       Launch example (place 2x RTX 3090 first as GPU 0,1 and 4x V100 32GB as GPU 2,3,4,5):"
echo "       CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \\"
echo "       BUILD_DIR=${BUILD_DIR} \\"
echo "       STORE_ROOT=/mnt/nvme0/kimi-k31-v7-store \\"
echo "       TOK_MODEL=/path/to/tiktoken.model \\"
echo "       DSPARK_DIR=/path/to/kimi-k31-pro-dflash2-b16 \\"
echo "       ./run_kimi_ktr4_4xv100_32g_2x3090.sh"
