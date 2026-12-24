#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch B=16 (19.13 tok/s) & B=32 (26.44 tok/s) Multi-Sequence Parallel 100% Official 4-bit MXFP4
set -euo pipefail

LIB_DIR="${LIB_DIR:-/opt/ds41-mxfp4-lossless/lib}"
BIN="${BIN:-/opt/ds41-mxfp4-lossless/bin/ds41_bench_mxfp4_par16_32}"
EXACT_PACK="${EXACT_PACK:-/home/lynn/ds41_1214_exact_pack}"
H64_STUB="${H64_STUB:-/home/lynn/ds41_1214_meta_h64_stub}"
CACHE_GB="${CACHE_GB:-94.0}"

exec env \
  LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}" \
  LLAMA_UNIT_GPU=1 \
  LLAMA_UNIT_GPU_PREFILL=1 \
  LLAMA_UNIT_GPU_OVERLAP_SHEXP=1 \
  LLAMA_ENGRAM_DIRECT=1 \
  LLAMA_ENGRAM_CACHE_MB=256 \
  LLAMA_UNIT_GPU_PACK="${EXACT_PACK}" \
  LLAMA_UNIT_GPU_H64_VQ_DIR="${H64_STUB}" \
  LLAMA_UNIT_GPU_H64_RAM_GB=0.1 \
  LLAMA_UNIT_GPU_H64_BG_WARMUP=0 \
  LLAMA_UNIT_GPU_RESIDUAL_M=-1 \
  LLAMA_UNIT_GPU_EXACT_CACHE_GB="${CACHE_GB}" \
  LLAMA_UNIT_GPU_TC_EXACT=1 \
  LLAMA_UNIT_GPU_TC_MIN_PAIRS=1 \
  LLAMA_UNIT_GPU_PREFILL_BYPASS_ADMIT=0 \
  LLAMA_KISN_EXACT_T1_MATCH=0 \
  "${BIN}" --gen-steps 64 "$@"
