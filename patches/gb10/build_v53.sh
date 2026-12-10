#!/bin/bash
# KISNnoichigeki v5.3 (GB10 / SM_121a): Compile the unified Parallel Prefill + Early-Abort Chunked
# Adaptive Crossword + Branch 3C + Calibrated Extended KV/CSA Rollback Gate + Official <think> Pure AR
# engine (`ds41_crossword_v53`) against `libllama.so` (R862).
# Usage: bash patches/gb10/build_v53.sh /path/to/deepseek41-work
set -eu
W="${1:?Usage: bash patches/gb10/build_v53.sh /path/to/deepseek41-work}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="${SRC_DIR:-src-r862}"
BUILD_DIR="${BUILD_DIR:-build-r862}"
OUT_BIN="${OUT_BIN:-ds41_crossword_v53}"

cd "$W"
if [ ! -d "$SRC_DIR" ] && [ -d "src-r859" ]; then
    SRC_DIR="src-r859"
fi
if [ ! -d "$BUILD_DIR" ] && [ -d "build-r861" ]; then
    BUILD_DIR="build-r861"
fi

g++ -O3 -std=c++17 -Wall -Wextra \
    "${SCRIPT_DIR}/ds41_crossword_v53.cpp" \
    -I "${SRC_DIR}/include" -I "${SRC_DIR}/ggml/include" \
    -L "${BUILD_DIR}/bin" -Wl,-rpath,"${W}/${BUILD_DIR}/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
    -o "${OUT_BIN}"

echo "${OUT_BIN} built OK (linked against ${BUILD_DIR}/bin/libllama.so)"
