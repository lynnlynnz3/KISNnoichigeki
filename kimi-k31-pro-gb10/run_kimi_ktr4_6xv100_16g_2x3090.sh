#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) 起動ランチャ — Kimi-K3.1-Pro (2.78T) 実機検証済み 8-GPU 版
# 対象構成: 6x Tesla V100 16GB (96 GiB HBM2, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#         + 128 GB Host DRAM + ローカル NVMe SSD RAID (100GbE 不要の単独機完結)
#         = 合計 144 GiB VRAM
#
# 実機検証済み配置 (Orchestra 144 GiB VRAM, 93/93 Spine 完全常駐 + 15,636 SQ2):
#   - CUDA_VISIBLE_DEVICES の先頭 2 枚 (相対 GPU 0,1) = 2x RTX 3090 24GB
#   - 後半 6 枚 (相対 GPU 2..7) = 6x Tesla V100 16GB
#   - Spine (`balanced`, 41.66 GiB): GPU 0,1,2 へ均等 3 分割し 93/93 層完全常駐 + DFlash2 は GPU 1
#   - MoE SQ2 LRU: GPU 0,1 の余剰 VRAM + GPU 3,4,5,6,7 の全 HBM2 (`auto` 重み配分) で
#     9,631 体 VRAM 常駐 + 6,000 体 Host DRAM 第 2 キャッシュ = 15,631 体常駐
#   - マルチ GPU パイプライン Spine C++ 93 層シングルループ (`ENABLE_C_LOOP=1`, `pipeline_3gpu`) +
#     PREFILL_MAX_COLD=0 & KTR4_VERIFY_MAX_COLD=0 により 100.0% キャッシュ命中、
#     冷プリフィル 59.3 tok/s (2.88x 高速化)、Prefix Cache ヒット時 prefill 2.43s、
#     通常日本語デコード 5.66 tok/s (160 tok) / 7.20 tok/s (90 tok A/B)、KTR4 再検証 171-228 ms を実機確認済み。
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export SPINE_GPU_INDICES="${SPINE_GPU_INDICES:-0,1,2}"
export MOE_GPU_IDX="${MOE_GPU_IDX:-3}"
export MOE_GPU_INDICES="${MOE_GPU_INDICES:-0,1,3,4,5,6,7}"
export MOE_GPU_WEIGHTS="${MOE_GPU_WEIGHTS:-auto}"
export DSPARK_GPU_IDX="${DSPARK_GPU_IDX:-1}"
export SPINE_QUANT_PROFILE="${SPINE_QUANT_PROFILE:-balanced}"
export SPINE_MIN_FREE_MIB="${SPINE_MIN_FREE_MIB:-512}"
export MOE_MIN_FREE_MIB="${MOE_MIN_FREE_MIB:-768}"
export PREWARM_PER_LAYER="${PREWARM_PER_LAYER:-72}"
export MOE_DRAM_SQ2_SLOTS="${MOE_DRAM_SQ2_SLOTS:-6000}"
export PREFILL_MAX_COLD="${PREFILL_MAX_COLD:-0}"
export KTR4_VERIFY_MAX_COLD="${KTR4_VERIFY_MAX_COLD:-0}"
export ENABLE_C_LOOP="${ENABLE_C_LOOP:-1}"

exec "${SCRIPT_DIR}/run_kimi_ktr4_4xv100_32g_2x3090.sh" "$@"
