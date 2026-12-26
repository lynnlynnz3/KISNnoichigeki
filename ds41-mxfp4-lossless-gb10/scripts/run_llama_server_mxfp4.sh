#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch DS41-1214 (552B) 100% Official 4-bit MXFP4 OpenAI-compatible llama-server on 1x DGX Spark
# Supports BOTH:
#   - Single-user best (PARALLEL=1, CACHE_GB=96.5, DSPARK_GGUF=...q2k.gguf, DRAFT_MAX=5, DRAFT_P_MIN=0.65)
#     -> Cold 9.59-9.62 tok/s, Warm 9.84 tok/s, Peak 11.31 tok/s (E2E 6.88), Swap=0 B
#   - Multi-sequence batch throughput (PARALLEL=32, CACHE_GB=94.0, DRAFT_MAX=0)
#     -> 26.44-29.37 tok/s aggregate Decode (0.83-0.92/seq), E2E 16.38 tok/s (128t), Swap=0 B
set -euo pipefail

LIB_DIR="${LIB_DIR:-/opt/ds41-mxfp4-lossless/lib}"
SERVER_BIN="${SERVER_BIN:-/opt/ds41-mxfp4-lossless/bin/llama-server}"
MODEL_GGUF="${MODEL_GGUF:-/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf}"
EXACT_PACK="${EXACT_PACK:-/home/lynn/ds41_1214_exact_pack}"
H64_STUB="${H64_STUB:-/home/lynn/ds41_1214_meta_h64_stub}"
CACHE_GB="${CACHE_GB:-94.0}"
PARALLEL="${PARALLEL:-16}"
CTX_SIZE="${CTX_SIZE:-8192}"
PORT="${PORT:-18080}"
HOST="${HOST:-0.0.0.0}"
DSPARK_GGUF="${DSPARK_GGUF:-}"
DRAFT_MAX="${DRAFT_MAX:-0}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.65}"
DET_GAP_SCHED="${DET_GAP_SCHED:-1}"
GAP_PREFETCH_K="${GAP_PREFETCH_K:-4}"
SPEC_ADMIT_MAX_TC="${SPEC_ADMIT_MAX_TC:-16}"

EXTRA_ARGS=()
if [[ -n "${DSPARK_GGUF}" && "${DRAFT_MAX}" -gt 0 ]]; then
  EXTRA_ARGS+=(
    --spec-type draft-dspark
    -md "${DSPARK_GGUF}"
    -ngld 99
    --spec-draft-n-max "${DRAFT_MAX}"
    --spec-draft-n-min 1
    --spec-draft-p-min "${DRAFT_P_MIN}"
  )
fi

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
  LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC="${SPEC_ADMIT_MAX_TC}" \
  LLAMA_UNIT_GPU_DET_GAP_SCHED="${DET_GAP_SCHED}" \
  LLAMA_UNIT_GPU_GAP_PREFETCH_K="${GAP_PREFETCH_K}" \
  LLAMA_UNIT_GPU_PREFILL_BYPASS_ADMIT=0 \
  LLAMA_KISN_EXACT_T1_MATCH=0 \
  "${SERVER_BIN}" \
    -m "${MODEL_GGUF}" \
    -ngl 99 -lm mmap -fit off -nr --no-host \
    -ot "_exps=CPU,engram_embd=CPU" \
    -c "${CTX_SIZE}" -b 2048 -ub 2048 -fa on -t 4 -tb 8 \
    --parallel "${PARALLEL}" --no-jinja --chat-template chatml --no-warmup \
    --host "${HOST}" --port "${PORT}" \
    "${EXTRA_ARGS[@]}" "$@"
