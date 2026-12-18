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
#   - マルチ GPU パイプライン Spine C++ 93 層シングルループ (`ENABLE_C_LOOP=1`, `pipeline_3gpu`):
#     * 高品質既定 (Preset F: k=12 統一, cw=0.0, pool_cap=0, prewarm=8,415, KTR4 verify_max_cold=1):
#       自然 EOS 完結・漢字崩れなし・冷プリフィル 7.63s / Prefix Cache 3.30s・3.09 tok/s (E2E 40.3s)
#     * 高速 Zero-SSD (Preset A: KTR4_VERIFY_MAX_COLD=0):
#       100.0% HBM2 命中・KTR4 検証 182 ms・3.88 tok/s (E2E 29.6-30.6s, 自然 EOS 完結)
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
export NOZO_ACTIVE_K="${NOZO_ACTIVE_K:-12}"
export PROSE_ACTIVE_K="${PROSE_ACTIVE_K:-12}"
export NOZO_CACHE_BIAS="${NOZO_CACHE_BIAS:-0.08}"
export PROSE_POOL_CAP="${PROSE_POOL_CAP:-0}"
export CROSSWORD_MARGIN="${CROSSWORD_MARGIN:-0.0}"
export CROSSWORD_MIN_PROB_RATIO="${CROSSWORD_MIN_PROB_RATIO:-0.0}"
export PREFILL_MAX_COLD="${PREFILL_MAX_COLD:-0}"
export KTR4_VERIFY_MAX_COLD="${KTR4_VERIFY_MAX_COLD:-1}"
export ENABLE_C_LOOP="${ENABLE_C_LOOP:-1}"

exec "${SCRIPT_DIR}/run_kimi_ktr4_4xv100_32g_2x3090.sh" "$@"
