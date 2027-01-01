#!/usr/bin/env bash
# KISNnoichigeki V9 — Standalone 1x DGX Spark (GB10) Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim
# Zero probability thresholds, 0 GiB extra RAM, Swap = 0 B, 100% standalone local SSD.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

GGUF_DIR="${GGUF_DIR:-}"
TIEQ1_DIR="${TIEQ1_DIR:-}"
EB64_DIR="${EB64_DIR:-${SD_EIGEN_BYPASS_DIR:-}}"
TXDR_DIR="${TXDR_DIR:-}"
DSPARK_GGUF="${DSPARK_GGUF:-}"
PORT="${PORT:-18445}"
# With TXDR scratch (~5.15 GiB) + EB64 (2.40 GiB, auto-deducted from --cache-gb) + Dense (5.7) + DSpark (4.85),
# 91.5 GiB leaves ~3.5 GiB OS headroom on 117 GiB GB10 UMA (strict Swap=0 B). Without TXDR, 96.5 GiB fits cleanly.
if [[ -z "${CACHE_GB:-}" ]]; then
  if [[ -n "${TXDR_DIR}" ]]; then CACHE_GB="91.5"; else CACHE_GB="96.5"; fi
fi
PM_ANGLE="${PM_ANGLE:-0.45}"
PM_SUB_FF="${PM_SUB_FF:-1152}"
KL_LAYER="${KL_LAYER:-30}"

if [[ -z "${GGUF_DIR}" || -z "${TIEQ1_DIR}" ]]; then
  cat >&2 <<'USAGE'
Error: Required directory environment variables are not set.

Usage:
  GGUF_DIR=/path/to/ds41_gguf \
  TIEQ1_DIR=/path/to/ds41_tieq1_153b_pack \
  TXDR_DIR=/path/to/ds41_txdr_tieq1_pack \
  [EB64_DIR=/path/to/ds41_eb64_pack] \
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

SD_SERVER_BIN="${SD_SERVER_BIN:-}"
if [[ -z "${SD_SERVER_BIN}" ]]; then
  if [[ -x "${ROOT_DIR}/build/sd_server" ]]; then
    SD_SERVER_BIN="${ROOT_DIR}/build/sd_server"
  elif [[ -x "${ROOT_DIR}/bin/sd_server" ]]; then
    SD_SERVER_BIN="${ROOT_DIR}/bin/sd_server"
  else
    SD_SERVER_BIN="${ROOT_DIR}/build/sd_server"
  fi
fi

EXTRA_ENV=(SD_GPU_IO_URING=0 "SD_TXDR_PREFIX=${SD_TXDR_PREFIX:-0}")
if [[ -n "${EB64_DIR}" ]]; then
  EXTRA_ENV+=("SD_EIGEN_BYPASS_DIR=${EB64_DIR}")
fi

exec env "${EXTRA_ENV[@]}" \
  "${SD_SERVER_BIN}" \
  --gguf-dir "${GGUF_DIR}" \
  --pack-dir "${TIEQ1_DIR}" \
  ${CORR_ARGS[@]+"${CORR_ARGS[@]}"} \
  "${DSPARK_ARGS[@]}" \
  --cache-gb "${CACHE_GB}" \
  --port "${PORT}" \
  "$@"
