#!/bin/bash
# R859（GB10）：src-r845 の写し（src-r859）を作成し、
#   1. マルチスロット区間 CUDA Graph キャッシュ（apply_segment_graph_r859.py）
#   2. Batch-Union ユニット重複排除＋投機検証予算＋ゼロ malloc CPU dedup（unit_gpu_r859.cu）
# を組み込んだ build-r859 を構築する（既存の build-r845 / build-r847 は変更しない）。
# 使い方: bash build_r859.sh /path/to/deepseek41-work
set -eu
W=$1
BUILD_JOBS=16
cd "$W"

if [ ! -f src-r859/.r859-seg-graph-multislot-patched ]; then
    rm -rf src-r859
    cp -a src-r845 src-r859
    python3 apply_segment_graph_r859.py src-r859
fi

cp unit_gpu_r859.cu src-r859/ggml/src/ggml-cuda/unit-gpu-r822.cu

# 単体テストのビルド＆実行（本体の前段ゲート）
/usr/local/cuda-13.0/bin/nvcc -O3 -arch=sm_121a test_batch_union_r859.cu -o test_batch_union_r859
./test_batch_union_r859

# 本体ビルド（build-r859）
cmake -S src-r859 -B build-r859 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a \
    -DCUDAToolkit_ROOT=/usr/local/cuda-13.0 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_CXX_STANDARD_LIBRARIES=-luring -DCMAKE_CUDA_STANDARD_LIBRARIES=-luring > cmake-r859.log 2>&1
cmake --build build-r859 -j "$BUILD_JOBS" --target llama-server llama-cli > build-r859.log 2>&1
echo "build-r859 rc=$?"
