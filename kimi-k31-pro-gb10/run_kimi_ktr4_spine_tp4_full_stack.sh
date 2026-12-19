#!/usr/bin/env bash
# ============================================================================
# KISNnoichigeki Full-Stack Launcher — Kimi-K3.1-Pro (2.78T)
# SPINE-TP4 (4x V100) x 4-GPU EP (2x V100 + 2x RTX 3090) + KISNV8MB +
# Fast-GEMV + ECC-KTR4 + Bounded Pass-1 Cross-Layer Full-SQ4 Prefetch
# ============================================================================
set -euo pipefail
ulimit -n 65536 || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build-ktr4-v100-3090}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Place 4x V100 Spine-TP4 GPUs first (0,1,2,3), then 2x V100 + 2x RTX 3090 MoE/DSpark GPUs (4,5,6,7)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,6,7,4,8}"
export PYTHONPATH="${BUILD_DIR}:${SRC_DIR}:${PYTHONPATH:-}"

export KIMI_V7_SPINE_FAST_GEMV="${KIMI_V7_SPINE_FAST_GEMV:-1}"
export KIMI_V7_TP8_ALLREDUCE_BF16="${KIMI_V7_TP8_ALLREDUCE_BF16:-0}"
export KIMI_V7_TP8_ALLREDUCE_FUSED="${KIMI_V7_TP8_ALLREDUCE_FUSED:-0}"
export KIMI_V7_ATTN_FAST="${KIMI_V7_ATTN_FAST:-1}"
export KIMI_V7_DSA_CROSSWORD="${KIMI_V7_DSA_CROSSWORD:-0}"
MOE_GPU_INDICES="${MOE_GPU_INDICES:-4,5,6,7}"
export KIMI_V7_DSPARK_GPU_ATTN="${KIMI_V7_DSPARK_GPU_ATTN:-1}"
export KIMI_V7_MOE_PREFER_V8MB="${KIMI_V7_MOE_PREFER_V8MB:-1}"
export KIMI_V7_MOE_KEEP_PAGECACHE="${KIMI_V7_MOE_KEEP_PAGECACHE:-0}"
MOE_DRAM_SQ2_SLOTS="${MOE_DRAM_SQ2_SLOTS:-6000}"
export KIMI_V7_KTR4_CROSS_PREFETCH="${KIMI_V7_KTR4_CROSS_PREFETCH:-1}"
export KIMI_V7_KTR4_CROSS_PREFETCH_THREADS="${KIMI_V7_KTR4_CROSS_PREFETCH_THREADS:-2}"
export KIMI_V7_KTR4_CROSS_PREFETCH_MAX_JOBS="${KIMI_V7_KTR4_CROSS_PREFETCH_MAX_JOBS:-32}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18450}"
STORE_ROOT="${STORE_ROOT:-/mnt/nvme0/kimi-k31-v7-store}"
TOK_MODEL="${TOK_MODEL:-/mnt/nvme0/kimi-k31-pro-tok/tiktoken.model}"
DSPARK_DIR="${DSPARK_DIR:-/mnt/nvme0/kimi-k31-pro-dflash2-b16}"
HOT_SNAPSHOT="${HOT_SNAPSHOT:-/tmp/v8mb_rw_snap.json}"
MOE_V8MB_OVERLAY_DIR="${MOE_V8MB_OVERLAY_DIR:-/mnt/nvme0/kimi-k31-v8-candD-overlay}"
WFSA_PATH="${WFSA_PATH:-/mnt/nvme0/kimi-k31-v7-v100-fork/assets/kimi_v75_distilled_static.kwfsa}"

ENABLE_KTR4="${ENABLE_KTR4:-1}"
KTR4_VERIFY_FINE_M="${KTR4_VERIFY_FINE_M:-0}"
MOE_DRAM_FULL_SQ4_SLOTS="${MOE_DRAM_FULL_SQ4_SLOTS:-0}"
KTR4_FULL_SQ4_TOP_J="${KTR4_FULL_SQ4_TOP_J:-4}"
KTR4_FULL_SQ4_SKIP_V8MB="${KTR4_FULL_SQ4_SKIP_V8MB:-1}"
KTR4_FULL_SQ4_MIN_W_SHARE="${KTR4_FULL_SQ4_MIN_W_SHARE:-0.06}"
PREFILL_HARQ_MODE="${PREFILL_HARQ_MODE:-off}"
PREFILL_HARQ_ACK_COV_PROSE="${PREFILL_HARQ_ACK_COV_PROSE:-82.0}"
PREFILL_HARQ_ACK_COV_STRICT="${PREFILL_HARQ_ACK_COV_STRICT:-90.0}"
PREFILL_HARQ_BURST_MAX_TOTAL="${PREFILL_HARQ_BURST_MAX_TOTAL:-256}"
PREFILL_HARQ_ONLINE_EXP_THRESH="${PREFILL_HARQ_ONLINE_EXP_THRESH:-0.22}"
PREFILL_HARQ_ONLINE_PROMPT_CAP="${PREFILL_HARQ_ONLINE_PROMPT_CAP:-4}"

EXTRA_ARGS=()
if [[ "${MOE_DRAM_FULL_SQ4_SLOTS}" -gt 0 ]]; then
  EXTRA_ARGS+=(--moe-dram-full-sq4-slots "${MOE_DRAM_FULL_SQ4_SLOTS}")
fi
if [[ "${KTR4_VERIFY_FINE_M}" == "3072" ]]; then
  EXTRA_ARGS+=(--ktr4-full-sq4-top-j "${KTR4_FULL_SQ4_TOP_J}")
  if [[ "${KTR4_FULL_SQ4_SKIP_V8MB}" == "1" ]]; then
    EXTRA_ARGS+=(--ktr4-full-sq4-skip-v8mb)
  fi
  EXTRA_ARGS+=(--ktr4-full-sq4-min-w-share "${KTR4_FULL_SQ4_MIN_W_SHARE}")
fi
if [[ "${PREFILL_HARQ_MODE}" != "off" ]]; then
  EXTRA_ARGS+=(
    --prefill-harq-mode "${PREFILL_HARQ_MODE}"
    --prefill-harq-online-exposure-thresh "${PREFILL_HARQ_ONLINE_EXP_THRESH}"
    --prefill-harq-online-prompt-cap "${PREFILL_HARQ_ONLINE_PROMPT_CAP}"
    --prefill-harq-ack-hot-cov-prose "${PREFILL_HARQ_ACK_COV_PROSE}"
    --prefill-harq-ack-hot-cov-strict "${PREFILL_HARQ_ACK_COV_STRICT}"
    --prefill-harq-burst-max-total "${PREFILL_HARQ_BURST_MAX_TOTAL}"
  )
fi
if [[ "${ENABLE_KTR4}" == "1" ]]; then
  EXTRA_ARGS+=(
    --ktr4-ecc --ktr4-strict-digits
    --ktr4-margin-hard-prose "${KTR4_MARGIN_HARD_PROSE:-0.35}"
    --ktr4-margin-hard-strict "${KTR4_MARGIN_HARD_STRICT:-0.65}"
    --ktr4-margin-soft "${KTR4_MARGIN_SOFT:-0.75}"
    --ktr4-exposure-thresh "${KTR4_EXPOSURE_THRESH:-0.48}"
    --ktr4-verify-active-k "${KTR4_VERIFY_ACTIVE_K:-16}"
    --ktr4-verify-fine-m "${KTR4_VERIFY_FINE_M}"
    --ktr4-verify-max-cold "${KTR4_VERIFY_MAX_COLD:-1}"
    --ktr4-auto-ar-tau-thresh "${KTR4_AUTO_AR_TAU_THRESH:-2.6}"
    --ktr4-auto-ar-probe-interval "${KTR4_AUTO_AR_PROBE_INTERVAL:-48}"
  )
fi

exec "${PYTHON_BIN}" -u "${BUILD_DIR}/kimi_ktr4_server.py" \
  --host "${HOST}" --port "${PORT}" \
  --store-root "${STORE_ROOT}" \
  --tok-model "${TOK_MODEL}" \
  --dspark-dir "${DSPARK_DIR}" \
  --fast-lib "${BUILD_DIR}/libkimi_v7_fast_engine.so" \
  --moe-lib "${BUILD_DIR}/libkimi_v7_moe.so" \
  --spine-tp8 \
  --spine-tp8-lib "${BUILD_DIR}/libkimi_v7_v100_spine_tp8.so" \
  --tp8-spine-quant-profile "${SPINE_QUANT_PROFILE:-balanced}" \
  --tp8-c-loop \
  --tp8-c-loop-lib "${BUILD_DIR}/libkimi_v7_tp8_loop.so" \
  --spine-gpu-idx 0 \
  --spine-gpu-indices 0,1,2,3 \
  --moe-gpu-idx 4 \
  --moe-gpu-indices "${MOE_GPU_INDICES}" \
  --moe-gpu-weights auto \
  --dspark-gpu-idx 7 \
  --resident-spine --resident-int8 --overlap-shared-moe \
  --spine-min-free-mib 384 --moe-min-free-mib 768 \
  --moe-lru-sq2-slots -1 --moe-dram-sq2-slots "${MOE_DRAM_SQ2_SLOTS}" --moe-lru-fine-neurons 0 \
  --nozo-layer-m-schedule all:0 --nozo-active-experts 16 \
  --nozo-cache-bias 0.08 --nozo-max-cold-experts 0 \
  --nozo-cold-anchor-only --nozo-cold-score-margin 0.55 \
  --prefill-cold-cap --prefill-max-cold-experts 4 \
  --topic-decay-shift 0 --repetition-penalty 1.0 \
  --adaptive-tree --tree-budget 16 --spec-branch-pool-cap 0 \
  --dspark-sparse-markov-topk 256 \
  --state-adaptive-routing --prose-spec-branch-pool-cap 0 \
  --prose-active-experts 16 --code-active-experts 16 \
  --code-cache-bias 0.05 --code-max-cold-experts 2 \
  --hot-experts-snapshot "${HOT_SNAPSHOT}" \
  --prewarm-max-experts-per-layer 72 \
  --moe-v8mb-overlay-dir "${MOE_V8MB_OVERLAY_DIR}" \
  --automaton-drafter --automaton-logit-guard \
  --automaton-lib "${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
  --automaton-wfsa-path "${WFSA_PATH}" \
  --crossword-margin 0.0 --crossword-min-prob-ratio 0.0 --crossword-code-margin 0.0 --crossword-protect-first-n-gen 2 \
  --prefix-cache \
  "${EXTRA_ARGS[@]}"
