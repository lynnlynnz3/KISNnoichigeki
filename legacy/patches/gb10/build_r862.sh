#!/bin/bash
# R862 (GB10 / SM_121a): Build libllama.so with opt-in Full-Projection SM_121a MXFP4 Tensor Core
#   (Gate + Up + Down ALL on kind::mxf8f6f4, G<=16, 0-byte spill) + Cache-Bonus + Mid-TopK
#   into build-r862 (or in-place into build-r861 if disk is tight), and compile ds41_crossword_b128_r862.
# Usage: bash patches/gb10/build_r862.sh /path/to/deepseek41-work
set -eu
W="${1:?Usage: bash patches/gb10/build_r862.sh /path/to/deepseek41-work}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_JOBS="${BUILD_JOBS:-16}"
SRC_DIR="${SRC_DIR:-src-r862}"
BUILD_DIR="${BUILD_DIR:-build-r862}"
OUT_BIN="${OUT_BIN:-ds41_crossword_b128_r862}"
cd "$W"

if [ ! -d "$SRC_DIR" ]; then
    cp -a src-r859 "$SRC_DIR"
fi

cp "${SCRIPT_DIR}/unit_gpu_r862.cu" "${SRC_DIR}/ggml/src/ggml-cuda/unit-gpu-r822.cu"

# Standalone exactness + T=128/256/512 1-layer Full-TC benchmark gate
if [ "${SKIP_UNIT_TEST:-0}" = "0" ]; then
    /usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a \
        "${SCRIPT_DIR}/test_tc_down_r862.cu" -o test_tc_down_r862
    ./test_tc_down_r862
fi

cmake -S "$SRC_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a \
    -DCUDAToolkit_ROOT=/usr/local/cuda-13.0 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
    -DGGML_NATIVE=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DCMAKE_CXX_STANDARD_LIBRARIES=-luring -DCMAKE_CUDA_STANDARD_LIBRARIES=-luring > cmake-r862.log 2>&1

cmake --build "$BUILD_DIR" -j "$BUILD_JOBS" --target llama > build-r862.log 2>&1
echo "libllama ${BUILD_DIR} rc=$?"

g++ -O3 -std=c++17 "${REPO_ROOT}/benchmarks/kimi-k31-2.78t-rdma-link/ds41_crossword_b128.cpp" \
    -I "${SRC_DIR}/include" -I "${SRC_DIR}/ggml/include" \
    -L "${BUILD_DIR}/bin" -Wl,-rpath,"${W}/${BUILD_DIR}/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
    -o "$OUT_BIN"
echo "${OUT_BIN} built OK"
