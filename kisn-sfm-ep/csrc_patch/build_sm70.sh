#!/usr/bin/env bash
# Native Volta V100 (sm_70) build script for FlashSfM + Distributed FP64 Schur BA extension.
#
# 使い方 / Usage:
#   FLASHSFM_DIR=/mnt/nvme0/flashsfm_v100_work/FlashSfM bash build_sm70.sh
#
# 責務 / Responsibility:
#   - FlashSfM の全 CUDA カーネル + ra.cpp に加え、分散 FP64 BA 拡張 (`ba_fp64_dist.cu`)
#     をネイティブ `sm_70` (または指定 `CUDA_ARCH`) でビルドし、`--ptxas-options=-v` で
#     レジスタ数・スピル有無を検証する。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLASHSFM_DIR="${FLASHSFM_DIR:-/mnt/nvme0/flashsfm_v100_work/FlashSfM}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_70}"
BUILD_DIR="${FLASHSFM_DIR}/build_${CUDA_ARCH}_ep"

mkdir -p "${BUILD_DIR}"

echo "[build_sm70] FLASHSFM_DIR=${FLASHSFM_DIR} CUDA_ARCH=${CUDA_ARCH} NVCC=${NVCC}"

for src in "${FLASHSFM_DIR}"/csrc/*.cu; do
  base="$(basename "${src}" .cu)"
  echo "=== Compiling ${base}.cu (${CUDA_ARCH}) ==="
  "${NVCC}" -O3 -std=c++17 --use_fast_math -arch="${CUDA_ARCH}" \
    --ptxas-options=-v -diag-suppress 177 -Wno-deprecated-gpu-targets \
    -Xcompiler -fPIC,-O3,-march=native \
    -c "${src}" -o "${BUILD_DIR}/${base}.o"
done

echo "=== Compiling ba_fp64_dist.cu (${CUDA_ARCH}, IEEE FP64 without --use_fast_math) ==="
# FP64 Schur-complement BA は高精度数値安定性を守るため --use_fast_math を使わない。
"${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" \
  --ptxas-options=-v -diag-suppress 177 -Wno-deprecated-gpu-targets \
  -Xcompiler -fPIC,-O3,-march=native \
  -c "${SCRIPT_DIR}/ba_fp64_dist.cu" -o "${BUILD_DIR}/ba_fp64_dist.o"

echo "=== Compiling ra.cpp ==="
g++ -O3 -march=native -ffast-math -fopenmp-simd -std=c++17 -fPIC \
  -c "${FLASHSFM_DIR}/csrc/ra.cpp" -o "${BUILD_DIR}/ra.o"

echo "=== Linking ${FLASHSFM_DIR}/flashsfm/libflashsfm.so ==="
"${NVCC}" -arch="${CUDA_ARCH}" -Wno-deprecated-gpu-targets -shared \
  "${BUILD_DIR}"/*.o -o "${FLASHSFM_DIR}/flashsfm/libflashsfm.so"

ls -lh "${FLASHSFM_DIR}/flashsfm/libflashsfm.so"
echo "=== Exported symbols ==="
nm -D "${FLASHSFM_DIR}/flashsfm/libflashsfm.so" | grep " T fs_"
