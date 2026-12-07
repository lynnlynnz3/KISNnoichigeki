#!/bin/bash
# ============================================================================
# KISNnoichigeki — End-to-End GB10 Build Script (R822 -> R841 -> R842 -> R843 -> R845)
# ============================================================================
# Responsibilities (責務):
#   - Apply the full GB10 unit-level SSD streaming patch chain in exact order
#     to a DeepSeek-V4.1-capable llama.cpp source tree:
#       1. R822: Register GGML_OP_UNIT_MOE + install unit-gpu-r822.cuh
#       2. R841: Engram Direct (O_DIRECT + io_uring + 2-way in-app cache)
#       3. R842: 2-phase shared-expert overlap (UNIT_MOE BEGIN/END)
#       4. R843: Segmented CUDA Graphs between UNIT_MOE boundaries
#       5. R845: Router-weight-proportional M_demand + dp4a + 8 KB zero-copy DMA
#   - Configure and compile llama-server & llama-cli with liburing + CUDA.
#
# Prerequisites:
#   - Base llama.cpp source tree with DeepSeek-V4.1 support (src/models/deepseek41.cpp)
#   - CUDA Toolkit (e.g. CUDA 13.0 for GB10 CC 12.1a) and liburing-dev
#
# Usage (使い方):
#   KISN_LLAMA_SRC=/path/to/llama.cpp-deepseek41 \
#   KISN_BUILD_DIR=/path/to/build-r845 \
#   CUDA_ARCH=121a \
#     bash scripts/build_gb10_r845.sh
# ============================================================================
set -eu

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PATCH_DIR="$REPO_ROOT/patches/gb10"

SRC_DIR="${KISN_LLAMA_SRC:?Set KISN_LLAMA_SRC to a DeepSeek-V4.1-capable llama.cpp source tree}"
BUILD_DIR="${KISN_BUILD_DIR:-$PWD/build-r845}"
CUDA_ARCH="${CUDA_ARCH:-121a}"
CUDA_ROOT="${CUDATOOLKIT_ROOT:-/usr/local/cuda}"
BUILD_JOBS="${BUILD_JOBS:-16}"

echo "[1/6] Applying R822 base unit_gpu hook..."
cp "$PATCH_DIR/unit-gpu-r822.cuh" "$SRC_DIR/ggml/src/ggml-cuda/unit-gpu-r822.cuh"
python3 "$PATCH_DIR/apply_unit_gpu_r822.py" "$SRC_DIR"

echo "[2/6] Applying R841 Engram Direct (O_DIRECT + io_uring)..."
python3 "$PATCH_DIR/apply_engram_direct_r841.py" "$SRC_DIR"

echo "[3/6] Applying R842 2-phase shared-expert overlap..."
python3 "$PATCH_DIR/apply_overlap_shexp_r842.py" "$SRC_DIR"

echo "[4/6] Applying R843 Segmented CUDA Graphs..."
python3 "$PATCH_DIR/apply_segment_graph_r843.py" "$SRC_DIR"

echo "[5/6] Applying R845 router-weighted M_demand + installing unit_gpu_r845.cu..."
python3 "$PATCH_DIR/apply_r845_wdemand.py" "$SRC_DIR"
cp "$PATCH_DIR/unit_gpu_r845.cu" "$SRC_DIR/ggml/src/ggml-cuda/unit-gpu-r822.cu"

echo "[6/6] Configuring & building llama-server + llama-cli..."
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
    -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DCMAKE_CXX_STANDARD_LIBRARIES=-luring \
    -DCMAKE_CUDA_STANDARD_LIBRARIES=-luring

cmake --build "$BUILD_DIR" -j "$BUILD_JOBS" --target llama-server llama-cli
echo "Build complete: $BUILD_DIR/bin/llama-server"
