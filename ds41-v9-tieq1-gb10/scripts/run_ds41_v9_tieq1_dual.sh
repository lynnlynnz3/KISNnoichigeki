#!/usr/bin/env bash
# KISNnoichigeki V9 — Dual-Path (Local NVMe 3/8 + 100GbE sendfile 5/8) Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim
# Start build/tcp_pack_srv_sf <txdr_dir> 19895 on the peer node first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

GGUF_DIR="${GGUF_DIR:-}"
TIEQ1_DIR="${TIEQ1_DIR:-}"
EB64_DIR="${EB64_DIR:-${SD_EIGEN_BYPASS_DIR:-}}"
TXDR_DIR="${TXDR_DIR:-}"
TXDR_SECONDARY="${TXDR_SECONDARY:-}"
DSPARK_GGUF="${DSPARK_GGUF:-}"
PORT="${PORT:-18445}"
# Dual-Path TXDR scratch (~5.15 GiB) + EB64 (2.40 GiB, auto-deducted from --cache-gb) + Dense + DSpark:
# 91.5 GiB leaves ~3.5 GiB OS headroom on 117 GiB GB10 UMA (strict Swap=0 B).
CACHE_GB="${CACHE_GB:-91.5}"
PM_ANGLE="${PM_ANGLE:-0.45}"
PM_SUB_FF="${PM_SUB_FF:-1152}"
KL_LAYER="${KL_LAYER:-30}"

if [[ -z "${GGUF_DIR}" || -z "${TIEQ1_DIR}" || -z "${TXDR_DIR}" || -z "${TXDR_SECONDARY}" ]]; then
  cat >&2 <<'USAGE'
Error: Required environment variables are not set.

Usage:
  GGUF_DIR=/path/to/ds41_gguf \
  TIEQ1_DIR=/path/to/ds41_tieq1_153b_pack \
  TXDR_DIR=/path/to/ds41_txdr_tieq1_pack \
  TXDR_SECONDARY=tcp://<PEER-IP>:19895 \
  [EB64_DIR=/path/to/ds41_eb64_pack] \
  [DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf] \
  ./scripts/run_ds41_v9_tieq1_dual.sh [extra sd_server flags...]
USAGE
  exit 2
fi

DSPARK_ARGS=(--no-dspark)
if [[ -n "${DSPARK_GGUF}" ]]; then
  DSPARK_ARGS=(--dspark "${DSPARK_GGUF}")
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

EXTRA_ENV=(SD_GPU_IO_URING=0 "SD_TXDR_PREFIX=${SD_TXDR_PREFIX:-0}" "SD_GPU_DELTA_SECONDARY=${TXDR_SECONDARY}")
if [[ -n "${EB64_DIR}" ]]; then
  EXTRA_ENV+=("SD_EIGEN_BYPASS_DIR=${EB64_DIR}")
fi

exec env "${EXTRA_ENV[@]}" \
  "${SD_SERVER_BIN}" \
  --gguf-dir "${GGUF_DIR}" \
  --pack-dir "${TIEQ1_DIR}" \
  --delta-dir "${TXDR_DIR}" \
  "${DSPARK_ARGS[@]}" \
  --cache-gb "${CACHE_GB}" \
  --port "${PORT}" \
  --corr-automaton \
  --kl-layer "${KL_LAYER}" \
  --pm-mode 6 \
  --pm-angle "${PM_ANGLE}" \
  --pm-sub-ff "${PM_SUB_FF}" \
  "$@"
