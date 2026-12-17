#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) 起動ランチャ — Kimi-K3.1-Pro (2.78T) 単独 PC 完結版
# 対象構成: 8x Tesla V100 16GB (128 GiB HBM2, 7.2 TB/s, sm_70)
#         + 2x RTX 3090 24GB (48 GiB GDDR6X, 1.87 TB/s, sm_86)
#         + Host DRAM (128 GB+) + ローカル NVMe SSD RAID (100GbE 不要)
#         = 合計 176 GiB VRAM
#
# 配置設計:
#   - CUDA_VISIBLE_DEVICES の先頭 2 枚 (相対 GPU 0,1) に RTX 3090 24GB x2 (= 48 GiB):
#       93 層 balanced/option_a Spine (41.66 GiB) + DFlash2/DSpark ドラフタを完全常駐。
#   - 後半 8 枚 (相対 GPU 2,3,4,5,6,7,8,9) に Tesla V100 16GB x8 (= 128 GiB HBM2, 7.2 TB/s):
#       MoE SQ2 ホット LRU (~13,000〜13,500 体 / ~116 GiB) を 8 並列 HBM2 へ均等分散。
#       (1 枚あたり 1 GiB 余白 `--moe-min-free-mib 1024` で ~15 GiB × 8 活用)
#   - Host DRAM (`MOE_DRAM_SQ2_SLOTS`, 128GB DRAM なら 7000 前後推奨) ＋ ローカル NVMe RAID により
#     ネットワーク不要の単独機完結で KTR4 オートマトン埋め込み HARQ を実行。
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9}"
export SPINE_GPU_INDICES="${SPINE_GPU_INDICES:-0,1}"
export MOE_GPU_INDICES="${MOE_GPU_INDICES:-2,3,4,5,6,7,8,9}"
export MOE_GPU_WEIGHTS="${MOE_GPU_WEIGHTS:-1,1,1,1,1,1,1,1}"
export MOE_MIN_FREE_MIB="${MOE_MIN_FREE_MIB:-1024}"
export PREWARM_PER_LAYER="${PREWARM_PER_LAYER:-128}"
# 128 GB DRAM 搭載 PC での第 2 キャッシュ既定値 (~62 GiB = 7,000 体; 256 GB 以上なら増量可)
export MOE_DRAM_SQ2_SLOTS="${MOE_DRAM_SQ2_SLOTS:-7000}"

exec "${SCRIPT_DIR}/run_kimi_ktr4_4xv100_32g_2x3090.sh" "$@"
