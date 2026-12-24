#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch the Single-User 100% Official 4-bit MXFP4 Champion on 1x DGX Spark (128 GiB, Local Gen4 NVMe):
#   - 96.5 GiB Exact MXFP4 CLOCK-LRU + Blackwell sm_121a FP4 Tensor Core + MADV_NOHUGEPAGE
#   - 4.79 GiB Compact Q2_K Official DSpark (K=5, Confidence Head p_min=0.65)
#   - Deterministic Gap Scheduler (2-phase deferred unpin + L39->L0 async io_uring prefetch K=4)
# Measured on 1x DGX Spark (Swap = 0 B):
#   - Cold 4-prompt: 9.59-9.62 tok/s Decode, 5.74-5.85 tok/s E2E (91.6% accept)
#   - Warm 4-prompt: 9.84 tok/s Decode, 6.29 tok/s E2E
#   - Peak: 11.31 tok/s Decode / 6.88 tok/s E2E (math_gsm8k), 10.52 tok/s (code_py), 9.46 tok/s / 6.74 E2E (ja_med)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PARALLEL="${PARALLEL:-1}"
export CTX_SIZE="${CTX_SIZE:-4096}"
export CACHE_GB="${CACHE_GB:-96.5}"
export DSPARK_GGUF="${DSPARK_GGUF:-/opt/ds41-mxfp4-lossless/models/dspark-1214-exps-q2k.gguf}"
export DRAFT_MAX="${DRAFT_MAX:-5}"
export DRAFT_P_MIN="${DRAFT_P_MIN:-0.65}"
export DET_GAP_SCHED="${DET_GAP_SCHED:-1}"
export GAP_PREFETCH_K="${GAP_PREFETCH_K:-4}"
export SPEC_ADMIT_MAX_TC="${SPEC_ADMIT_MAX_TC:-16}"

exec "${SCRIPT_DIR}/run_llama_server_mxfp4.sh" "$@"
