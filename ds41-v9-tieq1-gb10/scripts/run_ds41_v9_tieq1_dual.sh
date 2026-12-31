#!/usr/bin/env bash
# KISNnoichigeki V9 — Dual-Path (Local NVMe 3/8 + 100GbE sendfile 5/8) Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim
# Start build/tcp_pack_srv_sf <txdr_dir> 19895 on the peer node first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

GGUF_DIR="${GGUF_DIR:-/path/to/ds41_gguf}"
TIEQ1_DIR="${TIEQ1_DIR:-/path/to/ds41_tieq1_153b_pack}"
TXDR_DIR="${TXDR_DIR:-/path/to/ds41_txdr_tieq1_pack}"
TXDR_SECONDARY="${TXDR_SECONDARY:-tcp://192.168.100.11:19895}"
DSPARK_GGUF="${DSPARK_GGUF:-/path/to/dspark-1214-exps-q2k.gguf}"
PORT="${PORT:-18445}"
CACHE_GB="${CACHE_GB:-98.0}"
PM_ANGLE="${PM_ANGLE:-0.45}"
PM_SUB_FF="${PM_SUB_FF:-1152}"
KL_LAYER="${KL_LAYER:-30}"

exec env SD_GPU_IO_URING=0 SD_TXDR_PREFIX=0 SD_GPU_DELTA_SECONDARY="${TXDR_SECONDARY}" \
  "${ROOT_DIR}/build/sd_server" \
  --gguf-dir "${GGUF_DIR}" \
  --pack-dir "${TIEQ1_DIR}" \
  --delta-dir "${TXDR_DIR}" \
  --dspark "${DSPARK_GGUF}" \
  --cache-gb "${CACHE_GB}" \
  --port "${PORT}" \
  --corr-automaton \
  --kl-layer "${KL_LAYER}" \
  --pm-mode 6 \
  --pm-angle "${PM_ANGLE}" \
  --pm-sub-ff "${PM_SUB_FF}" \
  "$@"
