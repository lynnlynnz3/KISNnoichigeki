#!/usr/bin/env bash
# KISNnoichigeki — Turnkey NVIDIA GB10 (DGX Spark / ThinkStation PGX) CUDA 13.x SM_121a Builder
#
# 責務:
#   - Qwen4-35B-A3B (qwen4exp) と MXFP4_MOE / Q4_K / draft-mtp をサポートする
#     upstream llama.cpp を NVIDIA GB10 (Blackwell SM_121a) ネイティブでビルドする。
#
# 使い方:
#   WORKDIR=/path/to/gb10-qwen4-work CUDA_ROOT=/usr/local/cuda-13.2 bash build_gb10_sm121a.sh
set -euo pipefail

WORKDIR="${WORKDIR:-$(pwd)/gb10-qwen4-work}"
LLAMA_REPO_URL="${LLAMA_REPO_URL:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-master}"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
CUDA_ARCH="${CUDA_ARCH:-121a}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc)}"

SRC_DIR="${WORKDIR}/llama.cpp"
BUILD_DIR="${WORKDIR}/build-sm${CUDA_ARCH}"

if [ ! -x "${CUDA_ROOT}/bin/nvcc" ]; then
  echo "[ERROR] nvcc not found at ${CUDA_ROOT}/bin/nvcc. Set CUDA_ROOT=/usr/local/cuda-13.2 (or your CUDA 13.x path)." >&2
  exit 1
fi

mkdir -p "${WORKDIR}"
if [ ! -d "${SRC_DIR}/.git" ]; then
  echo "[1/3] Cloning llama.cpp (${LLAMA_REF}) -> ${SRC_DIR}"
  git clone --depth 1 --branch "${LLAMA_REF}" "${LLAMA_REPO_URL}" "${SRC_DIR}"
else
  echo "[1/3] Using existing llama.cpp checkout at ${SRC_DIR}"
fi

echo "[2/3] Configuring CMake for NVIDIA GB10 (SM_${CUDA_ARCH}, CUDA_ROOT=${CUDA_ROOT})"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCUDAToolkit_ROOT="${CUDA_ROOT}" \
  -DCMAKE_CUDA_COMPILER="${CUDA_ROOT}/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

echo "[3/3] Building llama-server and llama-quantize with -j ${BUILD_JOBS}"
cmake --build "${BUILD_DIR}" --target llama-server llama-quantize -j "${BUILD_JOBS}"

echo "[DONE] Binaries ready:"
ls -lh "${BUILD_DIR}/bin/llama-server" "${BUILD_DIR}/bin/llama-quantize"
