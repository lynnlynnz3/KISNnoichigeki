#!/bin/bash
# R861 (GB10 / SM_121a): Build libllama.so with opt-in SM_121a native MXFP4 Tensor Core
#   (kind::mxf8f6f4 / kind::mxf4) + T>=16 Batch-Union (G<=8) into build-r861,
#   and compile ds41_crossword_b128_r861 without modifying existing build-r859.
# Usage: bash patches/gb10/build_r861.sh /path/to/deepseek41-work
set -eu
W="${1:?Usage: bash patches/gb10/build_r861.sh /path/to/deepseek41-work}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_JOBS="${BUILD_JOBS:-16}"
cd "$W"

if [ ! -d src-r861 ]; then
    cp -a src-r859 src-r861
fi

cp "${SCRIPT_DIR}/unit_gpu_r861.cu" src-r861/ggml/src/ggml-cuda/unit-gpu-r822.cu

# Optional standalone unit test (SM_121a kind::mxf8f6f4 & kind::mxf4 exactness + T=128 benchmark)
if [ "${SKIP_UNIT_TEST:-0}" = "0" ]; then
    /usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a \
        "${SCRIPT_DIR}/test_tc_union_r861.cu" -o test_tc_union_r861
    ./test_tc_union_r861
fi

cmake -S src-r861 -B build-r861 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a \
    -DCUDAToolkit_ROOT=/usr/local/cuda-13.0 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
    -DGGML_NATIVE=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DCMAKE_CXX_STANDARD_LIBRARIES=-luring -DCMAKE_CUDA_STANDARD_LIBRARIES=-luring > cmake-r861.log 2>&1

cmake --build build-r861 -j "$BUILD_JOBS" --target llama > build-r861.log 2>&1
echo "libllama build-r861 rc=$?"

g++ -O3 -std=c++17 "${REPO_ROOT}/benchmarks/kimi-k31-2.78t-rdma-link/ds41_crossword_b128.cpp" \
    -I src-r861/include -I src-r861/ggml/include \
    -L build-r861/bin -Wl,-rpath,"${W}/build-r861/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
    -o ds41_crossword_b128_r861
echo "ds41_crossword_b128_r861 built OK"
