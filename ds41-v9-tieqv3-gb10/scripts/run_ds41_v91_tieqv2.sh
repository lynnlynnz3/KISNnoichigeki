#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# KISNnoichigeki V9.1 — DeepSeek-V4.1-Flash-1214 (552B MoE)
# TIEQ-v2 (2.250 bpw, 144 GiB Local Gen4 NVMe, 66% RAM, Swap = 0 B) with:
#   - Zero-Copy Direct O_DIRECT + 8-thread startup pre-fault
#   - Full 40-layer M2 Speculative Attention Lookahead (95.7-99.1% precision)
#   - Confidence-Gated Omission (p_min=0.60) + Cross-Request Batching B=1..16
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${BIN:-$ROOT_DIR/build/sd_server}"

GGUF_DIR="${GGUF_DIR:-./models/ds41_gguf}"
TIEQ_DIR="${TIEQ_DIR:-./models/ds41_tieq_v2_svq8_pack}"
DSPARK_GGUF="${DSPARK_GGUF:-./models/dspark-1214-exps-q2k.gguf}"
HOT_MANIFEST="${HOT_MANIFEST:-}"
AUTOMATON_MAT="${AUTOMATON_MAT:-}"
PORT="${PORT:-18445}"
ALIAS="${ALIAS:-DS41-552B-V9.1-TIEQv2-225bpw}"
CACHE_GB="${CACHE_GB:-94.5}"
MAX_CTX="${MAX_CTX:-16384}"
PARALLEL="${PARALLEL:-16}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.60}"

if [[ ! -x "$BIN" ]]; then
  echo "[ERROR] Binary not found: $BIN"
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "$HOT_MANIFEST" && -f "$HOT_MANIFEST" ]]; then
  EXTRA_ARGS+=(--hot-manifest "$HOT_MANIFEST")
fi
if [[ -n "$AUTOMATON_MAT" && -f "$AUTOMATON_MAT" ]]; then
  EXTRA_ARGS+=(--automaton-matrix "$AUTOMATON_MAT")
fi
if [[ -f "$DSPARK_GGUF" ]]; then
  EXTRA_ARGS+=(--dspark "$DSPARK_GGUF" --draft-p-min "$DRAFT_P_MIN")
else
  EXTRA_ARGS+=(--no-dspark)
fi

export SD_GPU_MID_TRIM="${SD_GPU_MID_TRIM:-1}"
export SD_GPU_M2_HIT_FROM_LAYER="${SD_GPU_M2_HIT_FROM_LAYER:-0}"

echo "[START] $ALIAS on 0.0.0.0:$PORT (cache=${CACHE_GB}GiB, M2=L0..L39, parallel=${PARALLEL})"
exec "$BIN" \
  --gguf-dir "$GGUF_DIR" \
  --tieq-dir "$TIEQ_DIR" \
  --port "$PORT" \
  --alias "$ALIAS" \
  --cache-gb "$CACHE_GB" \
  --max-ctx "$MAX_CTX" \
  --parallel "$PARALLEL" \
  "${EXTRA_ARGS[@]}" \
  "$@"
