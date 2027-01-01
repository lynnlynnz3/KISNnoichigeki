#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# KISNnoichigeki V9.2 — Portable Multi-GPU Orchestra Launcher for Kimi-K3.1-Pro (2.78T MoE)
# Zero hardcoded paths; all weight/store locations are passed via environment variables.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

KIMI_STORE_DIR="${KIMI_STORE_DIR:-}"
KIMI_TOK_MODEL="${KIMI_TOK_MODEL:-}"
KIMI_DSPARK_DIR="${KIMI_DSPARK_DIR:-}"
KIMI_V8MB_DIR="${KIMI_V8MB_DIR:-}"
KIMI_WFSA_PATH="${KIMI_WFSA_PATH:-}"

if [[ -z "${KIMI_STORE_DIR}" || -z "${KIMI_TOK_MODEL}" || -z "${KIMI_DSPARK_DIR}" ]]; then
  cat >&2 <<'USAGE'
Error: Required Kimi store environment variables are not set.

Usage:
  KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
  KIMI_TOK_MODEL=/path/to/tiktoken.model \
  KIMI_DSPARK_DIR=/path/to/kimi-k31-pro-dspark \
  [KIMI_V8MB_DIR=/path/to/kimi-k31-v8-candD-overlay] \
  [KIMI_WFSA_PATH=/path/to/wfsa.bin] \
  [SPINE_GPUS=4,7] [MOE_GPUS=0,1,2,3,5,6,8,9,10,11] [DSPARK_GPU=5] \
  ./scripts/run_kimi_v9_orchestra.sh [extra kimi_nozo_server.py flags...]
USAGE
  exit 2
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export KIMI_V7_KDA_REG_STATE="${KIMI_V7_KDA_REG_STATE:-1}"
export KIMI_V7_TP2_FAST_AR="${KIMI_V7_TP2_FAST_AR:-1}"
export KIMI_V7_SPINE_V7_TURBO="${KIMI_V7_SPINE_V7_TURBO:-13}"
export KIMI_V7_SPINE_SPLITK_TARGET="${KIMI_V7_SPINE_SPLITK_TARGET:-384}"
export KIMI_V7_DSPARK_FUSED_INT8="${KIMI_V7_DSPARK_FUSED_INT8:-1}"
export KIMI_V7_MOE_ASYNC_FANOUT="${KIMI_V7_MOE_ASYNC_FANOUT:-1}"
export KIMI_V7_MOE_DMA_FP16="${KIMI_V7_MOE_DMA_FP16:-1}"
export KIMI_V69_ASYNC_HIT_MISS="${KIMI_V69_ASYNC_HIT_MISS:-1}"

SPINE_GPUS="${SPINE_GPUS:-4,7}"
MOE_GPUS="${MOE_GPUS:-0,1,2,3,5,6,8,9,10,11}"
DSPARK_GPU="${DSPARK_GPU:-5}"
STATE2_GPUS="${STATE2_GPUS:-${SPINE_GPUS}}"
PORT="${PORT:-18460}"
HOST="${HOST:-0.0.0.0}"

EXTRA_ARGS=()
if [[ -n "${KIMI_V8MB_DIR}" ]]; then
  EXTRA_ARGS+=(--v8mb-overlay-dir "${KIMI_V8MB_DIR}")
fi
if [[ -n "${KIMI_WFSA_PATH}" ]]; then
  EXTRA_ARGS+=(--wfsa-path "${KIMI_WFSA_PATH}")
fi

exec "${PYTHON_BIN}" -u "${ROOT_DIR}/src/kimi_nozo_server.py" \
  --store-root "${KIMI_STORE_DIR}" \
  --tok-model "${KIMI_TOK_MODEL}" \
  --dspark-dir "${KIMI_DSPARK_DIR}" \
  --fast-engine-lib "${BUILD_DIR}/libkimi_v7_fast_engine.so" \
  --spine-tp8-lib "${BUILD_DIR}/libkimi_v7_v100_spine_tp8.so" \
  --tp8-loop-lib "${BUILD_DIR}/libkimi_v7_tp8_loop.so" \
  --moe-lib "${BUILD_DIR}/libkimi_v7_moe.so" \
  --gpu-automaton-lib "${BUILD_DIR}/libkimi_v7_gpu_automaton.so" \
  --automaton-drafter-lib "${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
  --spine-gpu-indices "${SPINE_GPUS}" \
  --moe-gpu-indices "${MOE_GPUS}" \
  --dspark-gpu-idx "${DSPARK_GPU}" \
  --tp8-quant-profile "${TP8_QUANT_PROFILE:-calibrated_v8}" \
  --moe-dram-sq2-slots "${DRAM_SQ2_SLOTS:-1500}" \
  --moe-dram-full-sq4-slots "${DRAM_FULL_SQ4_SLOTS:-5400}" \
  --tree-budget "${TREE_BUDGET:-10}" \
  --prefill-cold-cap \
  --prefill-max-cold-experts "${PREFILL_MAX_COLD:-2}" \
  --corr-automaton \
  --corr-automaton-start-layer "${CORR_START_LAYER:-84}" \
  --corr-automaton-mode "${CORR_MODE:-pm6_single}" \
  --corr-automaton-theta "${CORR_THETA:-0.35}" \
  --corr-automaton-sub-ff "${CORR_SUB_FF:-1536}" \
  --corr-automaton-fine-ff "${CORR_FINE_FF:-3072}" \
  --corr-automaton-delta-layers "${CORR_DELTA_LAYERS:-0-45}" \
  --corr-automaton-state2-k "${CORR_STATE2_K:-8}" \
  --corr-automaton-state2-max-cold "${CORR_STATE2_MAX_COLD:-0}" \
  --corr-automaton-hysteresis "${CORR_HYSTERESIS:-1}" \
  --corr-automaton-state2-gpus "${STATE2_GPUS}" \
  --corr-automaton-state2-cache-slots "${STATE2_CACHE_SLOTS:-120}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
