#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# KISNnoichigeki V9.1 — DeepSeek-V4.1-Flash-1214 (552B MoE)
# Asymmetric Mixed-Precision TIEQ-v3 Edge-4L (1.68 bpw avg, Swap = 0 B):
#   - L00..L35 (36/40 layers): TIEQ-v3 (1.531 bpw, 100% RAM-resident, 0 ms IO)
#   - L36..L39 ( 4/40 layers): 2-Stage TIEQ-v3 (3.062 bpw / 16.46 dB) with
#                              dedicated HOTM+CLOCK cache + Zero-Copy O_DIRECT
#                              + M2 Stage-2 Lookahead + Prefill RAM-Only TTFT Turbo
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${BIN:-$ROOT_DIR/build/sd_server}"

GGUF_DIR="${GGUF_DIR:-./models/ds41_gguf}"
TIEQ_DIR="${TIEQ_DIR:-./models/ds41_tieq_v3_153b_pack}"
DELTA_DIR="${DELTA_DIR:-./models/ds41_tieq_v3_stage2_delta_pack}"
DSPARK_GGUF="${DSPARK_GGUF:-./models/dspark-1214-exps-q2k.gguf}"
HOT_MANIFEST="${HOT_MANIFEST:-}"
DELTA_LAYERS="${DELTA_LAYERS:-36-39}"
DELTA_CACHE_GB="${DELTA_CACHE_GB:-1.2}"
PORT="${PORT:-18445}"
ALIAS="${ALIAS:-DS41-552B-V9.1-TIEQv3-MixedEdge4L}"
CACHE_GB="${CACHE_GB:-97.1}"
MAX_CTX="${MAX_CTX:-16384}"
PARALLEL="${PARALLEL:-8}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.60}"
PREFILL_RAM_ONLY="${SD_GPU_DELTA_PREFILL_RAM_ONLY:-1}"

if [[ ! -x "$BIN" ]]; then
  echo "[ERROR] Binary not found: $BIN"
  echo "Build first with: cd $ROOT_DIR && make -j8 server converters"
  exit 1
fi
if [[ ! -f "$TIEQ_DIR/hot-00.bin" || ! -f "$DELTA_DIR/hot-39.bin" ]]; then
  echo "[ERROR] Stage-1 ($TIEQ_DIR) or Stage-2 delta ($DELTA_DIR) pack missing."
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

export SD_GPU_MID_TRIM="${SD_GPU_MID_TRIM:-1}"
export SD_GPU_DELTA_PREFILL_RAM_ONLY="$PREFILL_RAM_ONLY"

echo "[START] $ALIAS on 0.0.0.0:$PORT (delta_layers=${DELTA_LAYERS}, delta_cache=${DELTA_CACHE_GB}GiB, prefill_ram_only=${PREFILL_RAM_ONLY}, parallel=${PARALLEL})"
exec "$BIN" \
  --gguf-dir "$GGUF_DIR" \
  --tieq-dir "$TIEQ_DIR" \
  --delta-dir "$DELTA_DIR" \
  --delta-layers "$DELTA_LAYERS" \
  --delta-cache-gb "$DELTA_CACHE_GB" \
  --port "$PORT" \
  --alias "$ALIAS" \
  --cache-gb "$CACHE_GB" \
  --max-ctx "$MAX_CTX" \
  --parallel "$PARALLEL" \
  "${EXTRA_ARGS[@]}" \
  "$@"
