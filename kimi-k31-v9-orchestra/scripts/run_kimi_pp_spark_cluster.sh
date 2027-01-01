#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ==============================================================================
# KISNnoichigeki V9.2 — N-Node NVIDIA DGX Spark (GB10, 200GbE ConnectX-7)
# 100% In-Memory Pipeline-Parallel (PP) Launcher for Kimi-K3.1-Pro (2.78T)
#
# Recommended cluster sizes (Swap = 0 B, 0 B fast-path SSD I/O):
#   - WORLD_SIZE=8: Current H64-SQ2/V8MB (2.251 bpw, 749.7 GiB -> ~80-97 GiB/Spark)
#                   Exact AttnRes-12 alignment: 12,12,12,12,12,12,12,9 layers!
#                   Rank 7 owns L84..L92 (local zero-hop PM6_Sim tail probing).
#   - WORLD_SIZE=6: Pure TIEQ1 (1.531 bpw) + EB64 (~533 GiB -> ~89 GiB/Spark).
#
# Usage (run on each DGX Spark rank 0..N-1):
#   WORLD_SIZE=8 RANK=0 \
#   PEERS="10.0.0.1:19500,10.0.0.2:19500,...,10.0.0.8:19500" \
#   KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
#   ./scripts/run_kimi_pp_spark_cluster.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

WORLD_SIZE="${WORLD_SIZE:-8}"
RANK="${RANK:?Set RANK=0..WORLD_SIZE-1}"
PEERS="${PEERS:?Set PEERS='host0:port,host1:port,...'}"
KIMI_STORE_DIR="${KIMI_STORE_DIR:-}"
MOCK_STAGE="${MOCK_STAGE:-0}"
FP16_WIRE="${FP16_WIRE:-1}"

IFS=',' read -r -a PEER_ARR <<< "${PEERS}"
if [[ "${#PEER_ARR[@]}" -ne "${WORLD_SIZE}" ]]; then
  echo "[ERROR] PEERS count (${#PEER_ARR[@]}) != WORLD_SIZE (${WORLD_SIZE})" >&2
  exit 2
fi

MY_ADDR="${PEER_ARR[${RANK}]}"
LISTEN_PORT="${MY_ADDR##*:}"
NEXT_PEER=""
if (( RANK + 1 < WORLD_SIZE )); then
  NEXT_PEER="${PEER_ARR[$((RANK + 1))]}"
fi

EXTRA=()
if [[ "${MOCK_STAGE}" == "1" ]]; then
  EXTRA+=(--mock-stage)
else
  if [[ -z "${KIMI_STORE_DIR}" ]]; then
    echo "[ERROR] Set KIMI_STORE_DIR=/path/to/kimi-k31-v7-store (or MOCK_STAGE=1 for network test)" >&2
    exit 2
  fi
  EXTRA+=(--store-root "${KIMI_STORE_DIR}")
fi
if [[ "${FP16_WIRE}" == "1" ]]; then
  EXTRA+=(--fp16-wire)
fi
if [[ -n "${NEXT_PEER}" ]]; then
  EXTRA+=(--next-peer "${NEXT_PEER}")
fi

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
exec "${PYTHON_BIN}" -u "${ROOT_DIR}/src/kimi_pp_worker.py" \
  --rank "${RANK}" \
  --world-size "${WORLD_SIZE}" \
  --listen-host 0.0.0.0 \
  --listen-port "${LISTEN_PORT}" \
  "${EXTRA[@]}" \
  "$@"
