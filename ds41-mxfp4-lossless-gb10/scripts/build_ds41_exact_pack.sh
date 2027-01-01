#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build (if needed) and run `gguf_to_ds41_exact_pack` to convert official
# DeepSeek-V4.1-Flash-1214 MXFP4 GGUF shards into the 271 GiB 8 KiB-aligned
# lossless exact pack (`hot-00.bin..hot-39.bin`) required by V8 / V8.1.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <gguf_dir_with_mxfp4_shards> <out_exact_pack_dir> [start_layer] [end_layer_excl]" >&2
  echo "Example:" >&2
  echo "  $0 /data/ds41_mxfp4_gguf /data/ds41_1214_exact_pack" >&2
  exit 1
fi

GGUF_DIR="$1"
OUT_DIR="$2"
START_LAYER="${3:-0}"
END_LAYER="${4:-40}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_PATH="${EXACT_PACK_BIN:-${ROOT_DIR}/bin/gguf_to_ds41_exact_pack}"
SRC_PATH="${ROOT_DIR}/src/gguf_to_ds41_exact_pack.cpp"

if [[ ! -x "${BIN_PATH}" ]]; then
  if [[ ! -f "${SRC_PATH}" ]]; then
    echo "ERROR: Missing converter binary (${BIN_PATH}) and source (${SRC_PATH})." >&2
    exit 1
  fi
  mkdir -p "$(dirname "${BIN_PATH}")"
  echo "Compiling ${SRC_PATH} -> ${BIN_PATH} ..."
  g++ -O3 -std=c++17 -fopenmp "${SRC_PATH}" -o "${BIN_PATH}"
fi

mkdir -p "${OUT_DIR}"
exec "${BIN_PATH}" "${GGUF_DIR}" "${OUT_DIR}" "${START_LAYER}" "${END_LAYER}"
