#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) 起動ランチャ — Kimi-K3.1-Pro (2.78T) 実機検証済み 8-GPU 版
# 対象構成: 6x Tesla V100 16GB (96 GiB HBM2, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#         + 128 GB Host DRAM + ローカル NVMe SSD RAID (100GbE 不要の単独機完結)
#         = 合計 144 GiB VRAM
#
# 実機検証済み配置 (Orchestra 144 GiB VRAM, 93/93 Spine 完全常駐 + 19,631 SQ2):
#   - 重要: CUDA_DEVICE_ORDER=PCI_BUS_ID 使用時は CUDA_VISIBLE_DEVICES の先頭 2 枚に必ず
#     24GB RTX 3090 の PCI 番号を配置すること (例: Orchestra 実機は 4,8,0,1,2,3,6,7)。
#     先頭に 16GB V100 が来ると GPU 0 の 31 層 Spine (14.29 GiB + KV/KDA) が溢れる。
#   - Spine (`balanced`, 41.66 GiB): GPU 0,1,2 へ均等 3 分割し 93/93 層完全常駐 + DFlash2 は GPU 1
#   - MoE SQ2 LRU: GPU 0,1 の余剰 VRAM + GPU 3,4,5,6,7 の全 HBM2 (`auto` 重み配分) で
#     9,631 体 VRAM 常駐 + 10,000 体 Host DRAM 第 2 キャッシュ = 19,631 体常駐
#   - マルチ GPU パイプライン Spine C++ 93 層シングルループ (`ENABLE_C_LOOP=1`, `pipeline_3gpu`)
#     + GPU オンライン Softmax GQA ドラフター (`KIMI_V7_DSPARK_GPU_ATTN=1`, 9.5–15.4x 高速化)
#     + オートマトン動的 Direct-AR 切替 (`KTR4_AUTO_AR_TAU_THRESH=2.6`, 自由日本語で T=1 切替):
#     * 重要 (`PREFILL_MAX_COLD=4` 既定): 0 固定だとスナップショット外の英・数・科学・コードで
#       プリフィル KV が崩壊する (`15Q: 3/15`) 一方、20 は長文チャンクで NVMe が詰まるため 4 が均衡点
#       (`15Q 非コード 10/11 [90.9%]`, `GSM8K 7/10`, `B1 敬語 PASS`, `B3 Python 7/7 exec PASS`)。
#     * 汎用既定 (フル k=16, PREFILL_MAX_COLD=4, hard_prose=0.15, hard_strict=0.45, soft=0.35, probe=48):
#       100.0% HBM2 命中・一般対話 4.0–6.0 tok/s・規則算数/コード最大 16.2 tok/s
#     * 母娘チャット特化高速 (PREFILL_MAX_COLD=0 KTR4_MARGIN_HARD_PROSE=0.08 KTR4_MARGIN_SOFT=0.20):
#       5.09 / 5.18 tok/s (E2E 19.5–20.7s, 4 ターン 54s; ※他ドメイン用途では PREFILL_MAX_COLD>=4 必須)
#     * 最大速度 (NOZO_ACTIVE_K=8 PROSE_ACTIVE_K=8 PROSE_POOL_CAP=16 CROSSWORD_MARGIN=0.25 KTR4_VERIFY_MAX_COLD=0):
#       5.66 tok/s (160 tok) / 7.20 tok/s (90 tok A/B)
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 先頭 2 つに必ず RTX 3090 24GB の PCI インデックスを指定 (例: 4,8,0,1,2,3,6,7)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export SPINE_GPU_INDICES="${SPINE_GPU_INDICES:-0,1,2}"
export MOE_GPU_IDX="${MOE_GPU_IDX:-3}"
export MOE_GPU_INDICES="${MOE_GPU_INDICES:-0,1,3,4,5,6,7}"
export MOE_GPU_WEIGHTS="${MOE_GPU_WEIGHTS:-auto}"
export DSPARK_GPU_IDX="${DSPARK_GPU_IDX:-1}"
export SPINE_QUANT_PROFILE="${SPINE_QUANT_PROFILE:-balanced}"
export SPINE_MIN_FREE_MIB="${SPINE_MIN_FREE_MIB:-512}"
export MOE_MIN_FREE_MIB="${MOE_MIN_FREE_MIB:-768}"
export PREWARM_PER_LAYER="${PREWARM_PER_LAYER:-104}"
export MOE_DRAM_SQ2_SLOTS="${MOE_DRAM_SQ2_SLOTS:-10000}"
# フル k=16 均一ルーティング (Orchestra 実測では k=12 比 +13.6ms/R のみで品質向上)
export NOZO_ACTIVE_K="${NOZO_ACTIVE_K:-16}"
export PROSE_ACTIVE_K="${PROSE_ACTIVE_K:-16}"
export NOZO_CACHE_BIAS="${NOZO_CACHE_BIAS:-0.08}"
export PROSE_POOL_CAP="${PROSE_POOL_CAP:-0}"
export CROSSWORD_MARGIN="${CROSSWORD_MARGIN:-0.0}"
export CROSSWORD_MIN_PROB_RATIO="${CROSSWORD_MIN_PROB_RATIO:-0.0}"
# プリフィル時のコールド読込上限/チャンク (0 は母娘チャット専用; 汎用精度には 4 必須: 3/15 -> 10/11 非コード回復)
export PREFILL_MAX_COLD="${PREFILL_MAX_COLD:-4}"
export KTR4_MARGIN_HARD_PROSE="${KTR4_MARGIN_HARD_PROSE:-0.15}"
export KTR4_MARGIN_HARD_STRICT="${KTR4_MARGIN_HARD_STRICT:-0.45}"
export KTR4_MARGIN_SOFT="${KTR4_MARGIN_SOFT:-0.35}"
export KTR4_EXPOSURE_THRESH="${KTR4_EXPOSURE_THRESH:-0.55}"
export KTR4_VERIFY_MAX_COLD="${KTR4_VERIFY_MAX_COLD:-1}"
# GPU GQA ドラフター (9.5–15.4x 高速化) + オートマトン動的 Direct-AR 切替 (自由日本語会話で ~6+ tok/s)
export KIMI_V7_DSPARK_GPU_ATTN="${KIMI_V7_DSPARK_GPU_ATTN:-1}"
export KIMI_V7_MOE_P2P_REDUCE="${KIMI_V7_MOE_P2P_REDUCE:-0}"
export KTR4_AUTO_AR_TAU_THRESH="${KTR4_AUTO_AR_TAU_THRESH:-2.6}"
export KTR4_AUTO_AR_PROBE_INTERVAL="${KTR4_AUTO_AR_PROBE_INTERVAL:-48}"
export ENABLE_C_LOOP="${ENABLE_C_LOOP:-1}"

exec "${SCRIPT_DIR}/run_kimi_ktr4_4xv100_32g_2x3090.sh" "$@"
