#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) インストーラ — Dual 2x 4TB NVIDIA DGX Spark (GB10, sm_121a)
# 対象モデル: Kimi-K3.1-Pro (2.78T)
#
# このファイルの責務 (Responsibility):
#   1. CUDA 13.x (sm_121a) 環境・任意 Python 仮想環境を構築する。
#   2. Kimi 2.78T 用の全ネイティブ共有ライブラリ 5 本 + 変換器 +
#      200GbE RoCEv2 バッキングサーバ (`kimi_v7_rdma_server`) をビルドする。
#   3. KTR4 オートマトン埋め込みサーバ (`build-ktr4-gb10/kimi_ktr4_server.py`) を
#      非破壊生成し、Gate-1 自己検証 (KTR4 10/10 + Product Automaton 12/12) を実行する。
#
# 使い方 (Usage):
#   ./install_kimi_ktr4_dgx_spark.sh                  # Dual 2x 4TB DGX Spark (RDMA ON 既定)
#   ENABLE_RDMA=0 ./install_kimi_ktr4_dgx_spark.sh    # ローカル TCP-only ビルド
#   SKIP_VENV=1 ./install_kimi_ktr4_dgx_spark.sh      # 既存 Python 環境を使用
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build-ktr4-gb10}"
CUDA_ARCH="${CUDA_ARCH:-sm_121a}"
ENABLE_RDMA="${ENABLE_RDMA:-1}"
VENV_DIR="${VENV_DIR:-${SCRIPT_DIR}/.venv-kimi-ktr4-gb10}"
SKIP_VENV="${SKIP_VENV:-0}"

NVCC="${NVCC:-}"
if [[ -z "${NVCC}" ]]; then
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
      NVCC="${cand}"
      break
    fi
  done
fi
if [[ -z "${NVCC}" || ! -x "${NVCC}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit 13.x for NVIDIA GB10 (sm_121a)." >&2
  exit 1
fi

echo "============================================================================"
echo " KISN KTR4 Installer — Kimi-K3.1-Pro (2.78T) on Dual 2x 4TB DGX Spark"
echo " arch=${CUDA_ARCH} | ENABLE_RDMA=${ENABLE_RDMA} | BUILD_DIR=${BUILD_DIR}"
echo "============================================================================"
echo "[CHECK] nvcc: ${NVCC} ($("${NVCC}" --version | tail -n 1))"

if [[ "${SKIP_VENV}" -eq 0 ]]; then
  if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  python3 -m pip install --upgrade pip >/dev/null
  TORCH_IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
  echo "[VENV] Installing PyTorch (${TORCH_IDX}) + NumPy + tiktoken into ${VENV_DIR}..."
  python3 -m pip install --index-url "${TORCH_IDX}" torch numpy tiktoken
fi

mkdir -p "${BUILD_DIR}"

echo "[BUILD] 1/6 libkimi_v7_fast_engine.so (-arch=${CUDA_ARCH})..."
"${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" --shared \
  -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_fast_engine.cu" \
  -o "${BUILD_DIR}/libkimi_v7_fast_engine.so"

echo "[BUILD] 2/6 libkimi_v7_moe.so (ENABLE_RDMA=${ENABLE_RDMA})..."
if [[ "${ENABLE_RDMA}" == "1" ]]; then
  "${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" -DKIMI_V7_ENABLE_RDMA=1 --shared \
    -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_moe_runtime.cu" \
    -libverbs -lpthread \
    -o "${BUILD_DIR}/libkimi_v7_moe.so"
else
  "${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" --shared \
    -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_moe_runtime.cu" \
    -lpthread \
    -o "${BUILD_DIR}/libkimi_v7_moe.so"
fi

echo "[BUILD] 3/6 libkimi_v7_tp8_loop.so..."
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_tp8_loop.cpp" \
  -ldl -lpthread \
  -o "${BUILD_DIR}/libkimi_v7_tp8_loop.so"

echo "[BUILD] 4/6 libkimi_v7_automaton_drafter.so..."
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

echo "[BUILD] 6/6 kimi_v7_rdma_server (ENABLE_RDMA=${ENABLE_RDMA})..."
if [[ "${ENABLE_RDMA}" == "1" ]]; then
  g++ -O3 -std=c++17 -Wall -Wextra -Werror -DKIMI_V7_ENABLE_RDMA=1 \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_rdma_server.cpp" \
    -libverbs -lpthread \
    -o "${BUILD_DIR}/kimi_v7_rdma_server"
else
  g++ -O3 -std=c++17 -Wall -Wextra -Werror \
    -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_rdma_server.cpp" \
    -lpthread \
    -o "${BUILD_DIR}/kimi_v7_rdma_server"
fi

echo "[PATCH] Generating isolated KTR4 server at ${BUILD_DIR}/kimi_ktr4_server.py..."
python3 "${SRC_DIR}/patch_kimi_ktr4_server.py" \
  --src "${SRC_DIR}/kimi_v7_server.py" \
  --dst "${BUILD_DIR}/kimi_ktr4_server.py"
cp -f "${SRC_DIR}/kimi_ktr4_automaton_ecc.py" "${BUILD_DIR}/kimi_ktr4_automaton_ecc.py"

echo "[GATE-1] Running Kimi KTR4 Automaton ECC self-test (10/10)..."
PYTHONPATH="${SRC_DIR}:${BUILD_DIR}:${PYTHONPATH:-}" python3 "${SRC_DIR}/test_kimi_ktr4_automaton_ecc.py"

if [[ -f "${SRC_DIR}/test_kimi_v7_automaton_drafter_cpu.py" ]]; then
  echo "[GATE-1] Running Product Automaton CPU self-test (12/12)..."
  PYTHONPATH="${SRC_DIR}:${BUILD_DIR}:${PYTHONPATH:-}" \
    KIMI_AUTOMATON_LIB="${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
    python3 "${SRC_DIR}/test_kimi_v7_automaton_drafter_cpu.py"
fi

echo ""
echo "[DONE] Kimi-K3.1-Pro (2.78T) KTR4 (Dual 2x 4TB DGX Spark) setup complete."
echo "       Spark #2 (Backing): ROLE=backing STORE_ROOT=\$HOME/kimi-k31-v7-store ./run_kimi_ktr4_dual_dgx_spark.sh"
echo "       Spark #1 (Compute): ROLE=compute BACKING_HOST=<Spark2-IP> STORE_ROOT=\$HOME/kimi-k31-v7-store-meta \\"
echo "                           TOK_MODEL=/path/to/tiktoken.model DSPARK_DIR=/path/to/dflash2 ./run_kimi_ktr4_dual_dgx_spark.sh"
