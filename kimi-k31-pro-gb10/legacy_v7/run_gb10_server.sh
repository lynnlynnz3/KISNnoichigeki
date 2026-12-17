#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch KISNnoichigeki V7 — Kimi-K3.1-Pro (2.78T) single-machine GB10 server (Swap = 0 B).
# Default profile: V7 Always State-Dependent Automaton Selection + State-Adaptive MoE Routing + Sparse Top-256 Markov.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"

STORE_ROOT="${STORE_ROOT:?Set STORE_ROOT to your converted v7-store directory (contains spine/ and moe/)}"
TOK_MODEL="${TOK_MODEL:?Set TOK_MODEL to your Kimi-K3.1-Pro tiktoken.model path}"
DSPARK_DIR="${DSPARK_DIR:?Set DSPARK_DIR to your Kimi-K3.1-Pro DSpark / DFlash2 drafter directory}"

HOST="${HOST:-127.0.0.1}"                                  # Safe localhost default; set HOST=0.0.0.0 explicitly for LAN access
PORT="${PORT:-18450}"
SPINE_QUANT_PROFILE="${SPINE_QUANT_PROFILE:-balanced}"     # balanced (41.66 GiB Spine, ~5,211..5,217 SQ2 slots)
MIN_FREE_MIB="${MIN_FREE_MIB:-6144}"                       # Safe OS headroom floor (Swap = 0 B observed with host swap disabled)
TREE_BUDGET="${TREE_BUDGET:-16}"
PREWARM_PER_LAYER="${PREWARM_PER_LAYER:-48}"
HOT_SNAPSHOT="${HOT_SNAPSHOT:-${BUILD_DIR}/hot_experts_snapshot.json}"
WFSA_PATH="${WFSA_PATH:-}"                                 # Optional prebuilt .kwfsa static WFSA path (built via build_kimi_wfsa_corpus.py)
ENABLE_HIPPOCAMPUS="${ENABLE_HIPPOCAMPUS:-0}"              # Opt-in online WFSA learning (0=OFF default for multi-user isolation)

EXTRA_ARGS=()
if [ -n "${MOE_RDMA_HOST:-}" ]; then
  ulimit -l unlimited || true
  EXTRA_ARGS+=(
    --moe-rdma-host "${MOE_RDMA_HOST}"
    --moe-rdma-port "${MOE_RDMA_PORT:-19890}"
    --moe-rdma-dev "${MOE_RDMA_DEV:-rocep1s0f1}"
    --moe-rdma-gid "${MOE_RDMA_GID:-3}"
    --moe-rdma-staging-mib "${MOE_RDMA_STAGING_MIB:-256}"
  )
fi
if [ -n "${WFSA_PATH}" ]; then
  EXTRA_ARGS+=(--automaton-wfsa-path "${WFSA_PATH}")
fi
if [ "${ENABLE_HIPPOCAMPUS}" = "1" ]; then
  EXTRA_ARGS+=(--automaton-hippocampus)
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export PYTHONUNBUFFERED=1

exec python3 -u "${SRC_DIR}/kimi_v7_server.py" \
  --host "${HOST}" \
  --port "${PORT}" \
  --store-root "${STORE_ROOT}" \
  --tok-model "${TOK_MODEL}" \
  --dspark-dir "${DSPARK_DIR}" \
  --fast-lib "${BUILD_DIR}/libkimi_v7_fast_engine.so" \
  --moe-lib "${BUILD_DIR}/libkimi_v7_moe.so" \
  --single-gpu-c-loop \
  --tp8-c-loop-lib "${BUILD_DIR}/libkimi_v7_tp8_loop.so" \
  --spine-gpu-idx 0 \
  --spine-gpu-indices 0 \
  --moe-gpu-idx 0 \
  --moe-gpu-indices 0 \
  --moe-gpu-weights 1 \
  --dspark-gpu-idx 0 \
  --spine-quant-profile "${SPINE_QUANT_PROFILE}" \
  --gb10-l2-pin-mib 16 \
  --resident-spine \
  --resident-int8 \
  --overlap-shared-moe \
  --spine-min-free-mib "${MIN_FREE_MIB}" \
  --moe-min-free-mib "${MIN_FREE_MIB}" \
  --moe-lru-sq2-slots -1 \
  --moe-lru-fine-neurons 0 \
  --v7-layer-m-schedule "${M_SCHEDULE:-all:0}" \
  --v7-active-experts 8 \
  --v7-cache-bias "${V7_CACHE_BIAS:-0.20}" \
  --v7-max-cold-experts "${V7_MAX_COLD:-0}" \
  --v7-cold-anchor-only \
  --v7-cold-score-margin "${V7_COLD_MARGIN:-0.65}" \
  --prefill-cold-cap \
  --prefill-max-cold-experts "${PREFILL_MAX_COLD:-20}" \
  --topic-decay-shift "${TOPIC_DECAY_SHIFT:-0}" \
  --repetition-penalty "${REPETITION_PENALTY:-1.0}" \
  --adaptive-tree \
  --tree-budget "${TREE_BUDGET}" \
  --spec-branch-pool-cap 0 \
  --dspark-sparse-markov-topk "${SPARSE_MARKOV_TOPK:-256}" \
  --state-adaptive-routing \
  --prose-spec-branch-pool-cap "${PROSE_POOL_CAP:-16}" \
  --prose-active-experts "${PROSE_ACTIVE_K:-8}" \
  --code-active-experts "${CODE_ACTIVE_K:-12}" \
  --code-cache-bias "${CODE_CACHE_BIAS:-0.05}" \
  --code-max-cold-experts "${CODE_MAX_COLD:-2}" \
  --automaton-drafter \
  --automaton-logit-guard \
  --automaton-lib "${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
  --crossword-margin "${CROSSWORD_MARGIN:-2.0}" \
  --crossword-min-prob-ratio "${CROSSWORD_MIN_PROB_RATIO:-0.12}" \
  --crossword-code-margin "${CROSSWORD_CODE_MARGIN:-0.0}" \
  --crossword-protect-first-n-gen "${CROSSWORD_PROTECT_FIRST_N:-2}" \
  --prefix-cache \
  --hot-experts-snapshot "${HOT_SNAPSHOT}" \
  --prewarm-max-experts-per-layer "${PREWARM_PER_LAYER}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
