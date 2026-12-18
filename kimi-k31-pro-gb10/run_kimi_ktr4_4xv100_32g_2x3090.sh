#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) 起動ランチャ — Kimi-K3.1-Pro (2.78T)
# 対象構成: 4x Tesla V100 32GB (128 GiB HBM2, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#           または 8x Tesla V100 16GB (128 GiB HBM2) + 2x RTX 3090 24GB (48 GiB)
#           = 合計 176 GiB VRAM + Host DRAM + ローカル NVMe SSD RAID (100GbE 不要の単独機完結)
#   ※ 8x V100 16GB の場合: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9 MOE_GPU_INDICES=2,3,4,5,6,7,8,9 MOE_GPU_WEIGHTS=1,1,1,1,1,1,1,1
#
# 配置設計:
#   - CUDA_VISIBLE_DEVICES の先頭 2 枚 (相対 GPU 0,1) に RTX 3090 24GB x2 (= 48 GiB):
#       93 層 balanced Spine (41.66 GiB) を 2 枚へ分割常駐 (`--spine-gpu-indices 0,1`) し、
#       GPU 0 へ DFlash2 / DSpark ドラフタを配置。
#   - 後半 4 枚 (相対 GPU 2,3,4,5) に Tesla V100 32GB x4 (= 128 GiB HBM2):
#       MoE SQ2 ホット LRU (~13,400 エキスパート / ~116 GiB、単機 Spark の 2.5 倍！)
#       および任意の SQ4 Fine 残差キャッシュを均等 4 分散 (`--moe-gpu-indices 2,3,4,5`)。
#   - KTR4 オートマトン埋め込み HARQ (`--ktr4-ecc`, KV ロールバック 0 回) により、
#     PROSE/CODE/FACT_LOCK の各状態でマージン低下時のみ `k=16` (+ 任意 Fine) で自動修復。
# ============================================================================
set -euo pipefail
# Raise open-file limit so 92-layer SQ2/V8MB + Full-SQ4 fine.bin descriptors never hit EMFILE (errno=24)
ulimit -n 65536 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build-ktr4-v100-3090}"
SERVER_PY="${SERVER_PY:-${BUILD_DIR}/kimi_ktr4_server.py}"

STORE_ROOT="${STORE_ROOT:?Set STORE_ROOT to your converted kimi-k31-v7-store directory}"
TOK_MODEL="${TOK_MODEL:?Set TOK_MODEL to your Kimi-K3.1-Pro tiktoken.model path}"
DSPARK_DIR="${DSPARK_DIR:?Set DSPARK_DIR to your Kimi-K3.1-Pro DFlash2 / DSpark drafter directory}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 先頭 2 枚 = RTX 3090 24GB (Spine+Drafter)、後半 4 枚 = V100 32GB (MoE HBM2 LRU 128 GiB)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${BUILD_DIR}:${SRC_DIR}:${PYTHONPATH:-}"
# オプトイン GPU GQA ドラフター (Orchestra 実測 9.5–15.4x 高速化, 既定 ON; C++/Python ライブラリ単体は既定 OFF)
export KIMI_V7_DSPARK_GPU_ATTN="${KIMI_V7_DSPARK_GPU_ATTN:-1}"
# オプトイン T=1 高帯域 Spine GEMV (実機 Gate-1 cos=1.00000000, det=0: NVFP4 1.44–1.48x, MXFP8 1.59–1.70x)
export KIMI_V7_SPINE_FAST_GEMV="${KIMI_V7_SPINE_FAST_GEMV:-1}"
# オプトイン 2-Island GPU P2P MoE リダクション:
#   - PCIe V100 (PHB/PIX) では 5 枚同時ピン留め D2H (1.232ms/L) が PCIe P2P 4:1 集約 (1.931ms/L) より速いため既定 0
#   - SXM2 NVLink 構成のみ 1 を指定すること (Spine 3090<->3090 NV4 P2P DMA は常時自動有効)
export KIMI_V7_MOE_P2P_REDUCE="${KIMI_V7_MOE_P2P_REDUCE:-0}"
# オプトイン OS Pagecache 保持 (0=GB10 UMA 向け DONTNEED 維持、1=独立 DRAM PC の空き RAM を第2.5キャッシュ活用)
export KIMI_V7_MOE_KEEP_PAGECACHE="${KIMI_V7_MOE_KEEP_PAGECACHE:-0}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18450}"
SPINE_GPU_INDICES="${SPINE_GPU_INDICES:-0,1}"
MOE_GPU_IDX="${MOE_GPU_IDX:-2}"
MOE_GPU_INDICES="${MOE_GPU_INDICES:-2,3,4,5}"
MOE_GPU_WEIGHTS="${MOE_GPU_WEIGHTS:-1,1,1,1}"
DSPARK_GPU_IDX="${DSPARK_GPU_IDX:-0}"
# balanced (41.66 GiB, pure sm_70/sm_86 WMMA+LUT) pins 93/93 layers cleanly;
# set option_a (~62 GiB, full 8-bit MXFP8/INT8) when allocating >= 4 Spine GPUs.
SPINE_QUANT_PROFILE="${SPINE_QUANT_PROFILE:-balanced}"
SPINE_MIN_FREE_MIB="${SPINE_MIN_FREE_MIB:-512}"
MOE_MIN_FREE_MIB="${MOE_MIN_FREE_MIB:-768}"
# Host DRAM SQ2 第2キャッシュ (0=OFF / 256GB DRAM: 20000 / 512GB DRAM: 48000 / 768GB-1TB DRAM: 70000 で全 2.78T SQ2 Zero-SSD!)
MOE_DRAM_SQ2_SLOTS="${MOE_DRAM_SQ2_SLOTS:-0}"
# 4x V100 32GB (128 GiB HBM2) の大容量を活かして 1 層あたり 128 体 (~11,776 体) をプリウォーム可能
PREWARM_PER_LAYER="${PREWARM_PER_LAYER:-128}"
HOT_SNAPSHOT="${HOT_SNAPSHOT:-}"
WFSA_PATH="${WFSA_PATH:-}"
ENABLE_HIPPOCAMPUS="${ENABLE_HIPPOCAMPUS:-0}"

# ---- C++ 93 層一括ループ (マルチ GPU パイプライン Spine + 並列 Expert Parallel MoE) ----
ENABLE_C_LOOP="${ENABLE_C_LOOP:-1}"

# ---- KTR4 オートマトン埋め込み HARQ パラメータ (環境変数＋実行中 update_policy() で可変) ----
ENABLE_KTR4="${ENABLE_KTR4:-1}"
KTR4_MARGIN_HARD_PROSE="${KTR4_MARGIN_HARD_PROSE:-0.35}"
KTR4_MARGIN_HARD_STRICT="${KTR4_MARGIN_HARD_STRICT:-0.65}"
KTR4_MARGIN_SOFT="${KTR4_MARGIN_SOFT:-0.75}"
KTR4_EXPOSURE_THRESH="${KTR4_EXPOSURE_THRESH:-0.48}"
KTR4_VERIFY_ACTIVE_K="${KTR4_VERIFY_ACTIVE_K:-16}"
# 注: m=0 (SQ2, 層出力ノルム 0.5471) と m=128 (SQ4 Fine, 同 0.5990, +9.5%/層) を
# 一部検証トークンだけ混在させると KDA/KV 分布ショックで文章品質が低下するため、
# KTR4 検証は既定 0 (プリフィル・デコードと同一分布) とする。SQ4 Fine を使う場合は
# M_SCHEDULE で全トークン共通の層スケジュールを指定すること。
KTR4_VERIFY_FINE_M="${KTR4_VERIFY_FINE_M:-0}"
# 0 = VRAM/DRAM 常駐のみで最速再検証 (~182 ms/回, Preset A);
# 1 = 未知語用の 1 体/層コールド補完を許可 (ハヤシライス修復等の品質重視, Preset F)
KTR4_VERIFY_MAX_COLD="${KTR4_VERIFY_MAX_COLD:-1}"
MOE_LRU_FINE_NEURONS="${MOE_LRU_FINE_NEURONS:-0}"   # M_SCHEDULE で常時 Fine を使う場合のみ -1 等を指定
# オプトイン: オートマトン動的投機ゲーティング (0.0=常に T=16 ツリー、2.6=Orchestra 向け損益分岐自動切替)
KTR4_AUTO_AR_TAU_THRESH="${KTR4_AUTO_AR_TAU_THRESH:-0.0}"
KTR4_AUTO_AR_PROBE_INTERVAL="${KTR4_AUTO_AR_PROBE_INTERVAL:-48}"
# オプトイン: KISNV8MB (4-bit Top-1,024 混載) + 選択的 Full-SQ4 4-bit オーバーレイ + DeepSeek 式 lowbit フィルタ
MOE_V8MB_OVERLAY_DIR="${MOE_V8MB_OVERLAY_DIR:-}"
MOE_DRAM_FULL_SQ4_SLOTS="${MOE_DRAM_FULL_SQ4_SLOTS:-0}"
KTR4_FULL_SQ4_TOP_J="${KTR4_FULL_SQ4_TOP_J:-0}"
KTR4_FULL_SQ4_SKIP_V8MB="${KTR4_FULL_SQ4_SKIP_V8MB:-0}"
KTR4_FULL_SQ4_MIN_W_SHARE="${KTR4_FULL_SQ4_MIN_W_SHARE:-0.0}"
KTR4_STRICT_DIGITS="${KTR4_STRICT_DIGITS:-0}"

if [[ ! -f "${SERVER_PY}" ]]; then
  SERVER_PY="${SRC_DIR}/kimi_v7_server.py"
fi

EXTRA_ARGS=()
if [[ -n "${MOE_RDMA_HOST:-}" ]]; then
  ulimit -l unlimited || true
  EXTRA_ARGS+=(
    --moe-rdma-host "${MOE_RDMA_HOST}"
    --moe-rdma-port "${MOE_RDMA_PORT:-19890}"
    --moe-rdma-dev "${MOE_RDMA_DEV:-rocep97s0f0}"
    --moe-rdma-gid "${MOE_RDMA_GID:-3}"
    --moe-rdma-staging-mib "${MOE_RDMA_STAGING_MIB:-256}"
  )
fi
if [[ -n "${HOT_SNAPSHOT}" && -f "${HOT_SNAPSHOT}" ]]; then
  EXTRA_ARGS+=(--hot-experts-snapshot "${HOT_SNAPSHOT}" --prewarm-max-experts-per-layer "${PREWARM_PER_LAYER}")
fi
if [[ -n "${WFSA_PATH}" && -f "${WFSA_PATH}" ]]; then
  EXTRA_ARGS+=(--automaton-wfsa-path "${WFSA_PATH}")
fi
if [[ "${ENABLE_HIPPOCAMPUS}" == "1" ]]; then
  EXTRA_ARGS+=(--automaton-hippocampus)
fi
if [[ "${ENABLE_C_LOOP}" == "1" ]]; then
  EXTRA_ARGS+=(--single-gpu-c-loop)
fi
if [[ -n "${MOE_V8MB_OVERLAY_DIR}" && -d "${MOE_V8MB_OVERLAY_DIR}" ]]; then
  EXTRA_ARGS+=(--moe-v8mb-overlay-dir "${MOE_V8MB_OVERLAY_DIR}")
fi
if [[ "${MOE_DRAM_FULL_SQ4_SLOTS}" -gt 0 ]]; then
  EXTRA_ARGS+=(--moe-dram-full-sq4-slots "${MOE_DRAM_FULL_SQ4_SLOTS}")
fi
if [[ "${KTR4_FULL_SQ4_TOP_J}" -gt 0 ]]; then
  EXTRA_ARGS+=(--ktr4-full-sq4-top-j "${KTR4_FULL_SQ4_TOP_J}")
fi
if [[ "${KTR4_FULL_SQ4_SKIP_V8MB}" == "1" ]]; then
  EXTRA_ARGS+=(--ktr4-full-sq4-skip-v8mb)
fi
if [[ "${KTR4_FULL_SQ4_MIN_W_SHARE}" != "0.0" && "${KTR4_FULL_SQ4_MIN_W_SHARE}" != "0" ]]; then
  EXTRA_ARGS+=(--ktr4-full-sq4-min-w-share "${KTR4_FULL_SQ4_MIN_W_SHARE}")
fi
if [[ "${KTR4_STRICT_DIGITS}" == "1" ]]; then
  EXTRA_ARGS+=(--ktr4-strict-digits)
fi
if [[ "${ENABLE_KTR4}" == "1" ]]; then
  EXTRA_ARGS+=(
    --ktr4-ecc
    --ktr4-margin-hard-prose "${KTR4_MARGIN_HARD_PROSE}"
    --ktr4-margin-hard-strict "${KTR4_MARGIN_HARD_STRICT}"
    --ktr4-margin-soft "${KTR4_MARGIN_SOFT}"
    --ktr4-exposure-thresh "${KTR4_EXPOSURE_THRESH}"
    --ktr4-verify-active-k "${KTR4_VERIFY_ACTIVE_K}"
    --ktr4-verify-fine-m "${KTR4_VERIFY_FINE_M}"
    --ktr4-verify-max-cold "${KTR4_VERIFY_MAX_COLD}"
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
  --host "${HOST}" \
  --port "${PORT}" \
  --store-root "${STORE_ROOT}" \
  --tok-model "${TOK_MODEL}" \
  --dspark-dir "${DSPARK_DIR}" \
  --fast-lib "${BUILD_DIR}/libkimi_v7_fast_engine.so" \
  --moe-lib "${BUILD_DIR}/libkimi_v7_moe.so" \
  --tp8-c-loop-lib "${BUILD_DIR}/libkimi_v7_tp8_loop.so" \
  --spine-gpu-idx 0 \
  --spine-gpu-indices "${SPINE_GPU_INDICES}" \
  --moe-gpu-idx "${MOE_GPU_IDX}" \
  --moe-gpu-indices "${MOE_GPU_INDICES}" \
  --moe-gpu-weights "${MOE_GPU_WEIGHTS}" \
  --dspark-gpu-idx "${DSPARK_GPU_IDX}" \
  --spine-quant-profile "${SPINE_QUANT_PROFILE}" \
  --resident-spine \
  --resident-int8 \
  --overlap-shared-moe \
  --spine-min-free-mib "${SPINE_MIN_FREE_MIB}" \
  --moe-min-free-mib "${MOE_MIN_FREE_MIB}" \
  --moe-lru-sq2-slots -1 \
  --moe-dram-sq2-slots "${MOE_DRAM_SQ2_SLOTS}" \
  --moe-lru-fine-neurons "${MOE_LRU_FINE_NEURONS}" \
  --nozo-layer-m-schedule "${M_SCHEDULE:-all:0}" \
  --nozo-active-experts "${NOZO_ACTIVE_K:-12}" \
  --nozo-cache-bias "${NOZO_CACHE_BIAS:-0.08}" \
  --nozo-max-cold-experts "${NOZO_MAX_COLD:-0}" \
  --nozo-cold-anchor-only \
  --nozo-cold-score-margin "${NOZO_COLD_MARGIN:-0.55}" \
  --prefill-cold-cap \
  --prefill-max-cold-experts "${PREFILL_MAX_COLD:-4}" \
  --topic-decay-shift "${TOPIC_DECAY_SHIFT:-0}" \
  --repetition-penalty "${REPETITION_PENALTY:-1.0}" \
  --adaptive-tree \
  --tree-budget "${TREE_BUDGET:-16}" \
  --spec-branch-pool-cap 0 \
  --dspark-sparse-markov-topk "${SPARSE_MARKOV_TOPK:-256}" \
  --state-adaptive-routing \
  --prose-spec-branch-pool-cap "${PROSE_POOL_CAP:-0}" \
  --prose-active-experts "${PROSE_ACTIVE_K:-12}" \
  --code-active-experts "${CODE_ACTIVE_K:-16}" \
  --code-cache-bias "${CODE_CACHE_BIAS:-0.05}" \
  --code-max-cold-experts "${CODE_MAX_COLD:-2}" \
  --automaton-drafter \
  --automaton-logit-guard \
  --automaton-lib "${BUILD_DIR}/libkimi_v7_automaton_drafter.so" \
  --crossword-margin "${CROSSWORD_MARGIN:-0.0}" \
  --crossword-min-prob-ratio "${CROSSWORD_MIN_PROB_RATIO:-0.0}" \
  --crossword-code-margin "${CROSSWORD_CODE_MARGIN:-0.0}" \
  --crossword-protect-first-n-gen "${CROSSWORD_PROTECT_FIRST_N:-2}" \
  --prefix-cache \
  "${EXTRA_ARGS[@]}" \
  "$@"
