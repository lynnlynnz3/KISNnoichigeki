#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# KISNnoichigeki V9 — DeepSeek-V4.1-Flash-1214 (552B MoE) TIEQ-v3 (1.531 bpw)
# 100% RAM-resident on a single NVIDIA DGX Spark (GB10, 128 GB UMA, Swap = 0 B)
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${BIN:-$ROOT_DIR/build/sd_server}"

GGUF_DIR="${GGUF_DIR:-./models/ds41_gguf}"
TIEQ_DIR="${TIEQ_DIR:-./models/ds41_tieq_v3_153b_pack}"
DSPARK_GGUF="${DSPARK_GGUF:-./models/dspark-1214-exps-q2k.gguf}"
HOT_MANIFEST="${HOT_MANIFEST:-}"
PORT="${PORT:-18445}"
ALIAS="${ALIAS:-DS41-552B-V9-TIEQ-v3}"
CACHE_GB="${CACHE_GB:-97.1}"
MAX_CTX="${MAX_CTX:-16384}"
PARALLEL="${PARALLEL:-4}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.60}"

if [[ ! -x "$BIN" ]]; then
  echo "[ERROR] Binary not found: $BIN"
  echo "Build first with: cd $ROOT_DIR && make -j8 build/sd_server"
  exit 1
fi
if [[ ! -d "$GGUF_DIR" ]]; then
  echo "[ERROR] GGUF_DIR not found: $GGUF_DIR"
  echo "Usage: GGUF_DIR=/path/to/ds41_gguf TIEQ_DIR=/path/to/ds41_tieq_v3_153b_pack $0"
  exit 1
fi
if [[ ! -f "$TIEQ_DIR/hot-00.bin" ]]; then
  echo "[ERROR] hot-00.bin not found in TIEQ_DIR: $TIEQ_DIR"
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "$HOT_MANIFEST" && -f "$HOT_MANIFEST" ]]; then
  EXTRA_ARGS+=(--hot-manifest "$HOT_MANIFEST")
fi
if [[ -f "$DSPARK_GGUF" ]]; then
  EXTRA_ARGS+=(--dspark "$DSPARK_GGUF" --draft-p-min "$DRAFT_P_MIN")
else
  echo "[INFO] DSpark GGUF not found ($DSPARK_GGUF) -> starting with --no-dspark"
  EXTRA_ARGS+=(--no-dspark)
fi

echo "[START] $ALIAS on 0.0.0.0:$PORT (cache=${CACHE_GB}GiB, ctx=${MAX_CTX}, parallel=${PARALLEL})"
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
