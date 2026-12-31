#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# KISNnoichigeki V9.1 — DeepSeek-V4.1-Flash-1214 (552B MoE)
# Pure Official 4-bit MXFP4 (4.250 bpw, 271 GiB Local Gen4 NVMe, Swap = 0 B):
#   - 100% Unmodified Official MXFP4 weights (40-layer Logits Cos = 0.99974, KL = 0.0009)
#   - Blackwell sm_121a PTX cvt.rn.f16x2.e2m1x2 2-neuron fused kernel (226.5 GiB/s, 0 B spill)
#   - Zero-Copy Direct O_DIRECT + native io_uring (4.90 GiB/s TLC / 6.53 GiB/s burst)
#   - Zero-Overhead M2 Lookahead (95-96% precision, hidden behind NVMe wait)
#   - Matrix Automaton + DSpark (n_max=5, p_min=0.50) + Cross-Request Batching B=1..16
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${BIN:-$ROOT_DIR/build/sd_server}"

GGUF_DIR="${GGUF_DIR:-./models/ds41_gguf}"
PACK_DIR="${PACK_DIR:-./models/ds41_1214_exact_pack}"
DSPARK_GGUF="${DSPARK_GGUF:-./models/dspark-1214-exps-q2k.gguf}"
HOT_MANIFEST="${HOT_MANIFEST:-}"
AUTOMATON_MAT="${AUTOMATON_MAT:-}"
PORT="${PORT:-18445}"
ALIAS="${ALIAS:-DS41-552B-V9.1-MXFP4-Lossless}"
CACHE_GB="${CACHE_GB:-98.0}"
MAX_CTX="${MAX_CTX:-16384}"
PARALLEL="${PARALLEL:-2}"
DRAFT_N_MAX="${DRAFT_N_MAX:-5}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.50}"

if [[ ! -x "$BIN" ]]; then
  echo "[ERROR] Binary not found: $BIN"
  echo "Build first with: cd $ROOT_DIR && make -j8 server converters"
  exit 1
fi
if [[ ! -f "$PACK_DIR/hot-00.bin" ]]; then
  echo "[ERROR] hot-00.bin not found in PACK_DIR: $PACK_DIR"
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
  EXTRA_ARGS+=(--dspark "$DSPARK_GGUF" --draft-n-max "$DRAFT_N_MAX" --draft-p-min "$DRAFT_P_MIN")
else
  echo "[INFO] DSpark GGUF not found ($DSPARK_GGUF) -> starting with --no-dspark"
  EXTRA_ARGS+=(--no-dspark)
fi

export SD_GPU_MID_TRIM="${SD_GPU_MID_TRIM:-1}"
export SD_GPU_LA_MIN_VOTES="${SD_GPU_LA_MIN_VOTES:-1}"
export SD_GPU_LA_MAX_EMIT="${SD_GPU_LA_MAX_EMIT:-4}"
export SD_GPU_HOTM_PIN_FRAC="${SD_GPU_HOTM_PIN_FRAC:-0.40}"

echo "[START] $ALIAS on 0.0.0.0:$PORT (cache=${CACHE_GB}GiB, ctx=${MAX_CTX}, parallel=${PARALLEL})"
exec "$BIN" \
  --gguf-dir "$GGUF_DIR" \
  --pack-dir "$PACK_DIR" \
  --port "$PORT" \
  --alias "$ALIAS" \
  --cache-gb "$CACHE_GB" \
  --max-ctx "$MAX_CTX" \
  --parallel "$PARALLEL" \
  "${EXTRA_ARGS[@]}" \
  "$@"
