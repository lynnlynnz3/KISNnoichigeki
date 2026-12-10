#!/bin/bash
# KISNnoichigeki v5.2 (GB10 / SM_121a): Compile the unified 3-Branch + Branch 3C Adaptive Crossword +
# KV/CSA Rollback Self-Test + Pure AR Arm-6 engine (`ds41_crossword_v52`) against `libllama.so` (R862).
# Usage: bash patches/gb10/build_v52.sh /path/to/deepseek41-work
set -eu
W="${1:?Usage: bash patches/gb10/build_v52.sh /path/to/deepseek41-work}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="${SRC_DIR:-src-r862}"
BUILD_DIR="${BUILD_DIR:-build-r862}"
OUT_BIN="${OUT_BIN:-ds41_crossword_v52}"

cd "$W"
if [ ! -d "$SRC_DIR" ] && [ -d "src-r859" ]; then
    SRC_DIR="src-r859"
fi
if [ ! -d "$BUILD_DIR" ] && [ -d "build-r861" ]; then
    BUILD_DIR="build-r861"
fi

g++ -O3 -std=c++17 -Wall -Wextra \
    "${SCRIPT_DIR}/ds41_crossword_v52.cpp" \
    -I "${SRC_DIR}/include" -I "${SRC_DIR}/ggml/include" \
    -L "${BUILD_DIR}/bin" -Wl,-rpath,"${W}/${BUILD_DIR}/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
    -o "${OUT_BIN}"

echo "${OUT_BIN} built OK (linked against ${BUILD_DIR}/bin/libllama.so)"
