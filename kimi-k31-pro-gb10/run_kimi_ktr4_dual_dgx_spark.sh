#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) 起動ランチャ — 2x 4TB NVIDIA DGX Spark (256 GB UMA, 200GbE QSFP)
# 対象モデル: Kimi-K3.1-Pro (2.78T)
#
# 構成設計 (2x 4TB DGX Spark 直結 200GbE RoCEv2, 静音・省電力 ~90W 合計):
#   - Spark #2 (`ROLE=backing`):
#       4TB 内蔵 NVMe に Kimi 2.78T ストア (SQ2 ~731 GiB + SQ4 Fine) を格納し、
#       `~104 GiB` DRAM キャッシュ (~11,700 体) 付き RoCEv2 RDMA バスサーバを待機。
#   - Spark #1 (`ROLE=compute`):
#       93 層 balanced Spine (41.66 GiB) + 6,491 体 SQ2 GPU LRU (56.19 GiB) +
#       DFlash2 + C++ Product Automaton + KTR4 HARQ を実行。
#       2 台合計 ~160 GiB (~18,200 体) を Zero-SSD RAM に保持し、
#       KTR4 再検証時のコールド昇格のみ 200GbE RoCEv2 直結で高速取得する。
#
# ※将来の拡張メモ (2台目の DGX Spark をお持ちの方へ — TP2 × EP2 / PP2):
#   現在のスクリプトは手元に Spark が 1 台しかないため確実に動く
#   「1 台計算 (compute) ＋ 1 台 200GbE RoCEv2 メモリ/NVMe バッキング (backing)」構成です。
#   物理的には 200GbE RoCEv2 (ConnectX-7, ~5-15 us RTT) 越しに Spine を TP2・MoE を EP2
#   (または PP2) 分散することで、単一ユーザーでも 2 倍帯域 (546 GB/s) ＋ 両機合計 ~170-180 GiB
#   (~19,000 体) ローカル UMA 常駐 (Kimi ~9.5-10.5 tok/s 素 / ~5.5-7.5 tok/s ECC-KTR4、
#   DS41 552B ~28-35 tok/s 級) が狙えます。2 台目の DGX Spark をお持ちの方は、ぜひこの
#   TP2 × EP2 (NCCL / RoCEv2) 化にも挑戦・検証していただけると嬉しいです！
#
# 使い方 (Usage):
#   # Spark #2 (Backing 側):
#   ROLE=backing STORE_ROOT=$HOME/kimi-k31-v7-store RDMA_DEV=rocep1s0f1 ./run_kimi_ktr4_dual_dgx_spark.sh
#
#   # Spark #1 (Compute 側):
#   ROLE=compute BACKING_HOST=192.168.200.2 STORE_ROOT=$HOME/kimi-k31-v7-store-meta \
#     TOK_MODEL=$HOME/kimi-k31-pro-tok/tiktoken.model \
#     DSPARK_DIR=$HOME/kimi-k31-pro-dflash2-b16 \
#     ./run_kimi_ktr4_dual_dgx_spark.sh
# ============================================================================
set -euo pipefail
# Raise open-file limit so 92-layer SQ2/V8MB + Full-SQ4 descriptors never hit EMFILE (errno=24)
ulimit -n 65536 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build-ktr4-gb10}"
ROLE="${ROLE:?Set ROLE=backing (Spark #2) or ROLE=compute (Spark #1)}"
RDMA_PORT="${RDMA_PORT:-19890}"
RDMA_DEV="${RDMA_DEV:-rocep1s0f1}"
RDMA_GID="${RDMA_GID:-3}"

ulimit -l unlimited || true

if [[ "${ROLE}" == "backing" ]]; then
  STORE_ROOT="${STORE_ROOT:?Set STORE_ROOT to the full 2.78T kimi-k31-v7-store on 4TB NVMe}"
  RDMA_BIN="${RDMA_BIN:-${BUILD_DIR}/kimi_v7_rdma_server}"
  if [[ ! -x "${RDMA_BIN}" ]]; then
    echo "[ERROR] Missing ${RDMA_BIN}. Run ./install_kimi_ktr4_dgx_spark.sh first." >&2
    exit 1
  fi
  echo "[DUAL-SPARK BACKING] Starting 200GbE RoCEv2 backing server (${RDMA_BIN})..."
  exec "${RDMA_BIN}" \
    --store-root "${STORE_ROOT}" \
    --host 0.0.0.0 \
    --port "${RDMA_PORT}" \
    --dev "${RDMA_DEV}" \
    --gid "${RDMA_GID}" \
    --threads "${RDMA_THREADS:-16}" \
    --staging-mib "${RDMA_STAGING_MIB:-256}"
elif [[ "${ROLE}" == "compute" ]]; then
  BACKING_HOST="${BACKING_HOST:?Set BACKING_HOST=<Spark #2 RoCEv2 IP>}"
  STORE_ROOT="${STORE_ROOT:?Set STORE_ROOT to metadata + spine store on Spark #1}"
  TOK_MODEL="${TOK_MODEL:?Set TOK_MODEL to tiktoken.model}"
  DSPARK_DIR="${DSPARK_DIR:?Set DSPARK_DIR to DFlash2 / DSpark directory}"
  SERVER_PY="${SERVER_PY:-${BUILD_DIR}/kimi_ktr4_server.py}"
  if [[ ! -f "${SERVER_PY}" ]]; then
    mkdir -p "${BUILD_DIR}"
    python3 "${SRC_DIR}/patch_kimi_ktr4_server.py" --src "${SRC_DIR}/kimi_v7_server.py" --dst "${SERVER_PY}"
    cp -f "${SRC_DIR}/kimi_ktr4_automaton_ecc.py" "${BUILD_DIR}/kimi_ktr4_automaton_ecc.py"
  fi
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
  export PYTHONUNBUFFERED=1
  export PYTHONPATH="${BUILD_DIR}:${SRC_DIR}:${PYTHONPATH:-}"
  # Verified opt-in speedups (GB10 UMA keeps KIMI_V7_MOE_KEEP_PAGECACHE=0 to enforce Swap=0 B)
  export KIMI_V7_SPINE_FAST_GEMV="${KIMI_V7_SPINE_FAST_GEMV:-1}"
  export KIMI_V7_DSPARK_GPU_ATTN="${KIMI_V7_DSPARK_GPU_ATTN:-1}"
  export KIMI_V7_MOE_PREFER_V8MB="${KIMI_V7_MOE_PREFER_V8MB:-1}"
  export KIMI_V7_MOE_KEEP_PAGECACHE="${KIMI_V7_MOE_KEEP_PAGECACHE:-0}"

  ENABLE_KTR4="${ENABLE_KTR4:-1}"
  KTR4_STRICT_DIGITS="${KTR4_STRICT_DIGITS:-1}"
  MOE_V8MB_OVERLAY_DIR="${MOE_V8MB_OVERLAY_DIR:-}"
  MOE_DRAM_FULL_SQ4_SLOTS="${MOE_DRAM_FULL_SQ4_SLOTS:-0}"
  KTR4_FULL_SQ4_TOP_J="${KTR4_FULL_SQ4_TOP_J:-0}"
  KTR4_FULL_SQ4_SKIP_V8MB="${KTR4_FULL_SQ4_SKIP_V8MB:-1}"
  KTR4_FULL_SQ4_MIN_W_SHARE="${KTR4_FULL_SQ4_MIN_W_SHARE:-0.06}"
  KTR4_AUTO_AR_TAU_THRESH="${KTR4_AUTO_AR_TAU_THRESH:-2.6}"
  KTR4_AUTO_AR_PROBE_INTERVAL="${KTR4_AUTO_AR_PROBE_INTERVAL:-48}"

  EXTRA_ARGS=()
  if [[ -n "${HOT_SNAPSHOT:-}" && -f "${HOT_SNAPSHOT}" ]]; then
    EXTRA_ARGS+=(--hot-experts-snapshot "${HOT_SNAPSHOT}" --prewarm-max-experts-per-layer "${PREWARM_PER_LAYER:-72}")
  fi
  if [[ -n "${WFSA_PATH:-}" && -f "${WFSA_PATH}" ]]; then
    EXTRA_ARGS+=(--automaton-wfsa-path "${WFSA_PATH}")
  fi
  if [[ -n "${MOE_V8MB_OVERLAY_DIR}" && -d "${MOE_V8MB_OVERLAY_DIR}" ]]; then
    EXTRA_ARGS+=(--moe-v8mb-overlay-dir "${MOE_V8MB_OVERLAY_DIR}")
  fi
  if [[ "${MOE_DRAM_FULL_SQ4_SLOTS}" -gt 0 ]]; then
    EXTRA_ARGS+=(--moe-dram-full-sq4-slots "${MOE_DRAM_FULL_SQ4_SLOTS}")
  fi
  if [[ "${KTR4_FULL_SQ4_TOP_J}" -gt 0 ]]; then
    EXTRA_ARGS+=(--ktr4-full-sq4-top-j "${KTR4_FULL_SQ4_TOP_J}")
    if [[ "${KTR4_FULL_SQ4_SKIP_V8MB}" == "1" ]]; then
      EXTRA_ARGS+=(--ktr4-full-sq4-skip-v8mb)
    fi
    if [[ "${KTR4_FULL_SQ4_MIN_W_SHARE}" != "0.0" && "${KTR4_FULL_SQ4_MIN_W_SHARE}" != "0" ]]; then
      EXTRA_ARGS+=(--ktr4-full-sq4-min-w-share "${KTR4_FULL_SQ4_MIN_W_SHARE}")
    fi
  fi
  if [[ "${KTR4_STRICT_DIGITS}" == "1" ]]; then
    EXTRA_ARGS+=(--ktr4-strict-digits)
  fi
  if [[ "${ENABLE_KTR4}" == "1" ]]; then
    EXTRA_ARGS+=(
      --ktr4-ecc
      --ktr4-margin-hard-prose "${KTR4_MARGIN_HARD_PROSE:-0.15}"
      --ktr4-margin-hard-strict "${KTR4_MARGIN_HARD_STRICT:-0.55}"
      --ktr4-margin-soft "${KTR4_MARGIN_SOFT:-0.35}"
      --ktr4-exposure-thresh "${KTR4_EXPOSURE_THRESH:-0.55}"
      --ktr4-verify-active-k "${KTR4_VERIFY_ACTIVE_K:-16}"
      --ktr4-verify-fine-m "${KTR4_VERIFY_FINE_M:-0}"
      --ktr4-verify-max-cold "${KTR4_VERIFY_MAX_COLD:-1}"
      --ktr4-auto-ar-tau-thresh "${KTR4_AUTO_AR_TAU_THRESH}"
      --ktr4-auto-ar-probe-interval "${KTR4_AUTO_AR_PROBE_INTERVAL}"
    )
  elif [[ "${KTR4_AUTO_AR_TAU_THRESH}" != "0.0" && "${KTR4_AUTO_AR_TAU_THRESH}" != "0" ]]; then
    EXTRA_ARGS+=(
      --ktr4-auto-ar-tau-thresh "${KTR4_AUTO_AR_TAU_THRESH}"
      --ktr4-auto-ar-probe-interval "${KTR4_AUTO_AR_PROBE_INTERVAL}"
    )
  fi

  exec python3 -u "${SERVER_PY}" \
    --host "${HOST:-127.0.0.1}" \
    --port "${PORT:-18450}" \
    --store-root "${STORE_ROOT}" \
    --tok-model "${TOK_MODEL}" \
    --dspark-dir "${DSPARK_DIR}" \
    --fast-lib "${BUILD_DIR}/libkimi_v7_fast_engine.so" \
    --moe-lib "${BUILD_DIR}/libkimi_v7_moe.so" \
    --single-gpu-c-loop \
    --tp8-c-loop-lib "${BUILD_DIR}/libkimi_v7_tp8_loop.so" \
    --spine-gpu-idx 0 --spine-gpu-indices 0 \
    --moe-gpu-idx 0 --moe-gpu-indices 0 --moe-gpu-weights 1 \
    --dspark-gpu-idx 0 \
    --spine-quant-profile balanced \
    --gb10-l2-pin-mib 16 \
    --resident-spine --resident-int8 --overlap-shared-moe \
    --spine-min-free-mib 6144 --moe-min-free-mib 6144 \
    --moe-lru-sq2-slots -1 --moe-lru-fine-neurons "${MOE_LRU_FINE_NEURONS:-0}" \
    --nozo-layer-m-schedule "${M_SCHEDULE:-all:0}" \
    --nozo-active-experts "${NOZO_ACTIVE_K:-16}" --nozo-cache-bias "${NOZO_CACHE_BIAS:-0.08}" --nozo-max-cold-experts "${NOZO_MAX_COLD:-0}" \
    --nozo-cold-anchor-only --nozo-cold-score-margin "${NOZO_COLD_MARGIN:-0.55}" \
    --prefill-cold-cap --prefill-max-cold-experts "${PREFILL_MAX_COLD:-6}" \
    --topic-decay-shift 0 --repetition-penalty 1.0 \
    --adaptive-tree --tree-budget "${TREE_BUDGET:-16}" --spec-branch-pool-cap 0 \
    --dspark-sparse-markov-topk 256 \
    --state-adaptive-routing \
    --prose-spec-branch-pool-cap "${PROSE_POOL_CAP:-0}" --prose-active-experts "${PROSE_ACTIVE_K:-16}" \
    --code-active-experts "${CODE_ACTIVE_K:-16}" --code-cache-bias 0.05 --code-max-cold-experts "${CODE_MAX_COLD:-2}" \
    --automaton-drafter --automaton-logit-guard \
    --automaton-lib "${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
    --crossword-margin "${CROSSWORD_MARGIN:-0.0}" --crossword-min-prob-ratio "${CROSSWORD_MIN_PROB_RATIO:-0.0}" \
    --crossword-code-margin 0.0 --crossword-protect-first-n-gen 2 \
    --prefix-cache \
    --moe-rdma-host "${BACKING_HOST}" --moe-rdma-port "${RDMA_PORT}" \
    --moe-rdma-dev "${RDMA_DEV}" --moe-rdma-gid "${RDMA_GID}" \
    --moe-rdma-staging-mib "${RDMA_STAGING_MIB:-256}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
else
  echo "[ERROR] ROLE must be 'backing' or 'compute' (got: ${ROLE})" >&2
  exit 1
fi
