#!/usr/bin/env bash
# KISNnoichigeki V9 — Distribution-Preserving Full Crossword (B=12) Pure TIEQ1 + TXDR-TIEQ1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

GGUF_DIR="${GGUF_DIR:-/path/to/ds41_gguf}"
TIEQ1_DIR="${TIEQ1_DIR:-/path/to/ds41_tieq1_153b_pack}"
TXDR_DIR="${TXDR_DIR:-/path/to/ds41_txdr_tieq1_pack}"
DSPARK_GGUF="${DSPARK_GGUF:-/path/to/dspark-1214-exps-q2k.gguf}"
PORT="${PORT:-18445}"
CACHE_GB="${CACHE_GB:-98.0}"

exec env SD_GPU_IO_URING=0 SD_TXDR_PREFIX=0 \
  "${ROOT_DIR}/build/sd_server" \
  --gguf-dir "${GGUF_DIR}" \
  --pack-dir "${TIEQ1_DIR}" \
  --delta-dir "${TXDR_DIR}" \
  --dspark "${DSPARK_GGUF}" \
  --cache-gb "${CACHE_GB}" \
  --port "${PORT}" \
  --crossword-full \
  --crossword-board 12 \
  --crossword-soft-ratio 0.20 \
  "$@"
