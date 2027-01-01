#!/usr/bin/env bash
# KISNnoichigeki V9 — Standalone 1x DGX Spark (GB10) Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim
# Zero probability thresholds, 0 GiB extra RAM, Swap = 0 B, 100% standalone local SSD.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

GGUF_DIR="${GGUF_DIR:-}"
TIEQ1_DIR="${TIEQ1_DIR:-}"
TXDR_DIR="${TXDR_DIR:-}"
DSPARK_GGUF="${DSPARK_GGUF:-}"
PORT="${PORT:-18445}"
CACHE_GB="${CACHE_GB:-98.0}"
PM_ANGLE="${PM_ANGLE:-0.45}"
PM_SUB_FF="${PM_SUB_FF:-1152}"
KL_LAYER="${KL_LAYER:-30}"

if [[ -z "${GGUF_DIR}" || -z "${TIEQ1_DIR}" ]]; then
  cat >&2 <<'USAGE'
Error: Required directory environment variables are not set.

Usage:
  GGUF_DIR=/path/to/ds41_gguf \
  TIEQ1_DIR=/path/to/ds41_orig_tieq_v1_pack \
  [TXDR_DIR=/path/to/ds41_txdr_tieq1_pack] \
  [DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf] \
  ./scripts/run_ds41_v9_tieq1_local.sh [extra sd_server flags...]
USAGE
  exit 2
fi

DSPARK_ARGS=(--no-dspark)
if [[ -n "${DSPARK_GGUF}" ]]; then
  DSPARK_ARGS=(--dspark "${DSPARK_GGUF}")
fi

CORR_ARGS=()
if [[ -n "${TXDR_DIR}" ]]; then
  CORR_ARGS=(
    --delta-dir "${TXDR_DIR}"
    --corr-automaton
    --kl-layer "${KL_LAYER}"
    --pm-mode 6
    --pm-angle "${PM_ANGLE}"
    --pm-sub-ff "${PM_SUB_FF}"
  )
fi

exec env SD_GPU_IO_URING=0 SD_TXDR_PREFIX="${SD_TXDR_PREFIX:-0}" \
  "${ROOT_DIR}/build/sd_server" \
  --gguf-dir "${GGUF_DIR}" \
  --pack-dir "${TIEQ1_DIR}" \
  "${CORR_ARGS[@]}" \
  "${DSPARK_ARGS[@]}" \
  --cache-gb "${CACHE_GB}" \
  --port "${PORT}" \
  "$@"
