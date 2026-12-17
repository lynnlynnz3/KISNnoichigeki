#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build all KISNnoichigeki V7 GB10 (sm_121a) native shared libraries, converter, and Gate-1 GPU tests.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_121a}"
ENABLE_RDMA="${ENABLE_RDMA:-0}"

mkdir -p "${BUILD_DIR}"

echo "[build_gb10] Using NVCC=${NVCC} CUDA_ARCH=${CUDA_ARCH} ENABLE_RDMA=${ENABLE_RDMA} BUILD_DIR=${BUILD_DIR}"

# 1. Spine engine (INT8-g128 + NVFP4-b16 coalesced WMMA, REG-512 KDA, Single-GPU 93L loop ABI)
"${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" --shared \
  -Xcompiler "-fPIC -Wall -Wextra -Werror -fopenmp" \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_fast_engine.cu" \
  -o "${BUILD_DIR}/libkimi_v7_fast_engine.so"

# 2. MoE LRU runtime (SQ2 + Fine + optional RoCEv2 RDMA client)
if [ "${ENABLE_RDMA}" = "1" ]; then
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

# 3. Single-GPU C++ 93-layer loop orchestrator + pinned DMA + depth-weighted pool + BG lookahead
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_tp8_loop.cpp" \
  -ldl -lpthread \
  -o "${BUILD_DIR}/libkimi_v7_tp8_loop.so"

# 4. C++ Product Automaton (UTF-8 DFA x Anti-Echo x Cycle-Breaker x Syntax-PDA x Policy-DFA + WFSA/SAM + 5-State Crossword)
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_automaton_drafter.cpp" \
  -o "${BUILD_DIR}/libkimi_v7_automaton_drafter.so"

# 5. Optional CPU fastops helper & Safetensors -> v7-store converter
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_cpu_fastops.cpp" \
  -o "${BUILD_DIR}/libkimi_v7_cpu_fastops.so"

g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp \
  -I"${SRC_DIR}" "${SRC_DIR}/kimi_v7_pack_converter.cpp" \
  -o "${BUILD_DIR}/kimi_v7_pack_converter"

# 6. Gate-1 GPU verification binaries (run these before any throughput benchmark!)
"${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" \
  -Xcompiler "-Wall -Wextra -Werror -fopenmp" \
  -I"${SRC_DIR}" "${SRC_DIR}/test_kimi_v7_single_loop_gpu.cu" \
  -L"${BUILD_DIR}" -lkimi_v7_fast_engine -Xlinker -rpath,"${BUILD_DIR}" \
  -o "${BUILD_DIR}/test_kimi_v7_single_loop_gpu"

"${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" \
  -Xcompiler "-Wall -Wextra -Werror -fopenmp" \
  -I"${SRC_DIR}" "${SRC_DIR}/test_kimi_v7_gb10_spine_quant_gpu.cu" \
  -o "${BUILD_DIR}/test_kimi_v7_gb10_spine_quant_gpu"

echo "[build_gb10] Build complete. Run Gate-1 self-tests:"
echo "  ${BUILD_DIR}/test_kimi_v7_gb10_spine_quant_gpu --self-test"
echo "  ${BUILD_DIR}/test_kimi_v7_single_loop_gpu 0"
echo "  python3 ${SRC_DIR}/test_kimi_v7_automaton_drafter_cpu.py"
echo "  python3 ${SRC_DIR}/test_kimi_dspark_sparse_markov_cpu.py"
echo "  python3 ${SRC_DIR}/test_kimi_v7_prompt_lookup_cpu.py"
echo "  python3 ${SRC_DIR}/test_kimi_v7_server_cpu.py"
