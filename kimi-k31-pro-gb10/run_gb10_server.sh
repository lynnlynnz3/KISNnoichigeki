#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch Kimi-K3.1-Pro (2.78T) single-machine GB10 server (Strict Top-1 Balanced, Swap = 0 B enforced via 16 GiB headroom).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"

STORE_ROOT="${STORE_ROOT:?Set STORE_ROOT to your converted v7-store directory (contains spine/ and moe/)}"
TOK_MODEL="${TOK_MODEL:?Set TOK_MODEL to your Kimi-K3.1-Pro tiktoken.model path}"
DSPARK_DIR="${DSPARK_DIR:?Set DSPARK_DIR to your Kimi-K3.1-Pro DSpark drafter directory}"

PORT="${PORT:-18450}"
SPINE_QUANT_PROFILE="${SPINE_QUANT_PROFILE:-balanced}"   # balanced (41.7 GiB Spine, ~4,100 SQ2 slots, protects L0/L92/kv_b/gate/q_a/kv_a/o) | option_a | maxspeed
MIN_FREE_MIB="${MIN_FREE_MIB:-16384}"                    # 16 GiB OS floor to keep Swap = 0 B on 128 GB GB10
TREE_BUDGET="${TREE_BUDGET:-16}"
PREWARM_PER_LAYER="${PREWARM_PER_LAYER:-26}"
HOT_SNAPSHOT="${HOT_SNAPSHOT:-${BUILD_DIR}/hot_experts_snapshot.json}"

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

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export PYTHONUNBUFFERED=1

exec python3 -u "${SRC_DIR}/kimi_nozo_server.py" \
  --host "${HOST:-0.0.0.0}" \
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
  --spine-min-free-mib "${MIN_FREE_MIB}" \
  --moe-min-free-mib "${MIN_FREE_MIB}" \
  --nozo-layer-m-schedule "${M_SCHEDULE:-all:0}" \
  --nozo-active-experts 8 \
  --nozo-cache-bias "${NOZO_CACHE_BIAS:-0.20}" \
  --nozo-max-cold-experts "${NOZO_MAX_COLD:-1}" \
  --nozo-cold-score-margin "${NOZO_COLD_MARGIN:-0.65}" \
  --prefill-cold-cap \
  --prefill-max-cold-experts "${PREFILL_MAX_COLD:-12}" \
  --topic-decay-shift "${TOPIC_DECAY_SHIFT:-0}" \
  --crossword-margin "${CROSSWORD_MARGIN:-0.0}" \
  --crossword-min-prob-ratio "${CROSSWORD_MIN_PROB_RATIO:-0.0}" \
  --adaptive-tree \
  --tree-budget "${TREE_BUDGET}" \
  --prompt-lookup \
  --prompt-lookup-min-draft 4 \
  --repetition-penalty "${REPETITION_PENALTY:-1.0}" \
  --prefix-cache \
  --hot-experts-snapshot "${HOT_SNAPSHOT}" \
  --prewarm-max-experts-per-layer "${PREWARM_PER_LAYER}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
