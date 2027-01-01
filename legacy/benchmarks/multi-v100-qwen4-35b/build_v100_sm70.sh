#!/usr/bin/env bash
# KISNnoichigeki — Turnkey Multi-V100 (Volta SM_70) llama.cpp Builder for Qwen4-35B-A3B
#
# 責務:
#   - Tesla V100-SXM2 / V100-PCIe (16 GB / 32 GB, Volta SM_70) 専用に upstream llama.cpp をビルドし、
#     Volta Tensor Core (mmf.cu volta_mma / fattn-mma-f16) + CUDA Graph + draft-mtp を有効化する。
#
# 使い方:
#   WORKDIR=/path/to/v100-qwen4-work bash build_v100_sm70.sh
set -euo pipefail

WORKDIR="${WORKDIR:-$(pwd)/v100-qwen4-work}"
LLAMA_REPO_URL="${LLAMA_REPO_URL:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-master}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc)}"

SRC_DIR="${WORKDIR}/llama.cpp"
BUILD_DIR="${WORKDIR}/build-sm70"

mkdir -p "${WORKDIR}"
if [ ! -d "${SRC_DIR}/.git" ]; then
  echo "[1/3] Cloning llama.cpp (${LLAMA_REF}) -> ${SRC_DIR}"
  git clone --depth 1 --branch "${LLAMA_REF}" "${LLAMA_REPO_URL}" "${SRC_DIR}"
else
  echo "[1/3] Using existing llama.cpp checkout at ${SRC_DIR}"
fi

echo "[2/3] Configuring CMake for NVIDIA Volta V100 (SM_70)"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

echo "[3/3] Building llama-server and llama-quantize with -j ${BUILD_JOBS}"
cmake --build "${BUILD_DIR}" --target llama-server llama-quantize -j "${BUILD_JOBS}"

echo "[DONE] Volta SM_70 binaries ready:"
ls -lh "${BUILD_DIR}/bin/llama-server" "${BUILD_DIR}/bin/llama-quantize"
