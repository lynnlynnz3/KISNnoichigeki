#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4: Adaptive Mixed-Precision Selective Exact-4bit Re-Verification) 起動ランチャ — DeepSeek-V4.1 (552B)
# 対象構成: 4x Tesla V100 32GB (128 GiB, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#           = 合計 176 GiB VRAM
#
# 配置設計 (176 GiB VRAM + Host DRAM):
#   - CUDA_VISIBLE_DEVICES の先頭 (GPU 0 = --main-gpu 0) に RTX 3090 24GB を配置:
#     Dense Spine 全 40 層 + FlashAttention + Shared Expert + LM-Head + KV (~13 GiB)
#     および任意の Unsloth DSpark Q8_0 (7.4 GiB) / BF16 Vision (0.9 GiB) を高速処理。
#   - 全 6 GPU (176 GiB VRAM) へ 106.97 GiB KTR3 (全 384/384 × 全 9/9 ブロック無剪定) を
#     100% Zero-SSD Expert-Parallel 自動分散配置 (`LLAMA_TRELLIS_EP=1`, ~48 GiB VRAM 余剰)。
#   - Engram (60.1 GiB) は Host DRAM 常駐（既定）。
#   - KTR4 Exact-4bit MXFP4 オーバーレイは Host DRAM ピン留めプール
#     (`LLAMA_UNIT_GPU_EXACT_CACHE_GB=32.0`, cudaHostRegisterMapped PCIe ゼロコピー)
#     ＋ ローカル NVMe SSD (`EXACT_PACK_DIR`) または 100GbE RDMA (`EXACT_RDMA_HOST`) から供給。
#   - すべてのマージン/被曝/ルータ重み/二重一致パラメータは環境変数＋実行中 C ABI で動的変更可能。
# ============================================================================
set -euo pipefail
ulimit -n 65536 2>/dev/null || true

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/ktr4-lib-dir}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:-${HOME}/ds41_1214_ktr3_107g}"
EXACT_PACK_DIR="${EXACT_PACK_DIR:-${HOME}/ds41_1214_exact_pack}"
H64_STUB_DIR="${H64_STUB_DIR:-${HOME}/ds41_1214_meta_h64_stub}"
ENGRAM_DIR="${ENGRAM_DIR:-${HOME}/engram/ds41_1214}"
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-${PKG_ROOT}/configs/ds41_1214.jinja}"
VOCAB_LUT_FILE="${LLAMA_TRELLIS_AUTO_VOCAB_LUT:-${PKG_ROOT}/configs/ds41_vocab_auto_lut.bin}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18422}"
CTX_SIZE="${CTX_SIZE:-8192}"
PREWARM_ENGRAM="${PREWARM_ENGRAM:-1}"
ENABLE_WEBUI="${ENABLE_WEBUI:-0}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 先頭に RTX 3090 を置くと Dense Spine (MLA FlashAttention) と DSpark が最速化される
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"

# ---- KTR3 Zero-SSD Multi-GPU EP 基本設定 ----
export LLAMA_ENGRAM_DIRECT="${LLAMA_ENGRAM_DIRECT:-0}"
export LLAMA_ENGRAM_CACHE_MB="${LLAMA_ENGRAM_CACHE_MB:-1024}"
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
# Discrete PCIe GPUs (RTX 3090 / V100) require cudaHostRegisterMapped zero-copy for Host DRAM caches
export LLAMA_UNIT_GPU_DISCRETE="${LLAMA_UNIT_GPU_DISCRETE:-1}"
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-0}"
export LLAMA_TRELLIS_EP="${LLAMA_TRELLIS_EP:-1}"
export LLAMA_TRELLIS_NUM_LAYERS=40
export LLAMA_TRELLIS_AUTOMATON="${LLAMA_TRELLIS_AUTOMATON:-0}"
export LLAMA_TRELLIS_GROUPED_BATCH="${LLAMA_TRELLIS_GROUPED_BATCH:-1}"
export LLAMA_DSPARK_AUTO_BYPASS="${LLAMA_DSPARK_AUTO_BYPASS:-1}"
if [[ -f "${VOCAB_LUT_FILE}" ]]; then
  export LLAMA_TRELLIS_AUTO_VOCAB_LUT="${VOCAB_LUT_FILE}"
fi

# ---- KTR4 (ECC-KTR4) Margin-Lock HARQ 動的パラメータ (すべて環境変数＋実行中 C ABI で可変) ----
export LLAMA_KTR4_ECC="${LLAMA_KTR4_ECC:-1}"
export LLAMA_KTR4_EXACT_MODE="${LLAMA_KTR4_EXACT_MODE:-lowbit}"
export LLAMA_KTR4_EXACT_MAX_BITS="${LLAMA_KTR4_EXACT_MAX_BITS:-1.20}"
export LLAMA_KTR4_MIN_ROUTER_SHARE="${LLAMA_KTR4_MIN_ROUTER_SHARE:-0.16}"
export LLAMA_KTR4_OVERLAY_HOT_USE="${LLAMA_KTR4_OVERLAY_HOT_USE:-0}"
export LLAMA_KTR4_EXACT_PREFILL="${LLAMA_KTR4_EXACT_PREFILL:-2}"
export LLAMA_KTR4_EXACT_PREFILL_CAP="${LLAMA_KTR4_EXACT_PREFILL_CAP:-256}"
export LLAMA_KTR4_MARGIN_HARD="${LLAMA_KTR4_MARGIN_HARD:-0.45}"
export LLAMA_KTR4_MARGIN_SOFT="${LLAMA_KTR4_MARGIN_SOFT:-0.95}"
export LLAMA_KTR4_EXPOSURE_THRESH="${LLAMA_KTR4_EXPOSURE_THRESH:-0.48}"
export LLAMA_KTR4_DSPARK_AGREED_MARGIN="${LLAMA_KTR4_DSPARK_AGREED_MARGIN:-0.25}"
export LLAMA_KTR4_LOG_EVERY="${LLAMA_KTR4_LOG_EVERY:-16}"

# Host DRAM ピン留め Exact-4bit MXFP4 キャッシュ (176 GiB GPU サーバでは 32 GiB+ DRAM 推奨)
export LLAMA_UNIT_GPU_PACK="${EXACT_PACK_DIR}"
export LLAMA_UNIT_GPU_H64_VQ_DIR="${H64_STUB_DIR}"
export LLAMA_UNIT_GPU_EXACT_CACHE_GB="${LLAMA_UNIT_GPU_EXACT_CACHE_GB:-32.0}"
export LLAMA_UNIT_GPU_H64_RAM_GB="0.0"
export LLAMA_UNIT_GPU_RESIDUAL_M="-1"
export LLAMA_UNIT_GPU_H64_BG_WARMUP="0"

# 任意: 100GbE RoCEv2 RDMA 経由で Exact-4bit パックを別ホストから供給する場合
if [[ -n "${EXACT_RDMA_HOST:-}" ]]; then
  ulimit -l unlimited || true
  export LLAMA_UNIT_GPU_EXACT_RDMA_HOST="${EXACT_RDMA_HOST}"
  export LLAMA_UNIT_GPU_EXACT_RDMA_PORT="${EXACT_RDMA_PORT:-19890}"
  export LLAMA_UNIT_GPU_EXACT_RDMA_DEV="${EXACT_RDMA_DEV:-rocep1s0f1}"
  export LLAMA_UNIT_GPU_EXACT_RDMA_GID="${EXACT_RDMA_GID:-3}"
fi

# 標準ローカル Engram シャード (00043/00044) を GGUF フォルダへ自動リンク
MODEL_DIR="$(dirname "${MODEL_GGUF}")"
if [[ -d "${ENGRAM_DIR}" ]]; then
  shopt -s nullglob
  for f in "${ENGRAM_DIR}"/*00043*.gguf "${ENGRAM_DIR}"/*00044*.gguf; do
    base="$(basename "${f}")"
    if [[ ! -e "${MODEL_DIR}/${base}" ]]; then
      ln -sfn "${f}" "${MODEL_DIR}/${base}"
    fi
  done
  shopt -u nullglob
fi

if [[ "${LLAMA_ENGRAM_DIRECT}" == "0" && "${PREWARM_ENGRAM}" == "1" ]]; then
  shopt -s nullglob
  engram_shards=("${ENGRAM_DIR}"/*00043*.gguf "${ENGRAM_DIR}"/*00044*.gguf)
  if [[ ${#engram_shards[@]} -eq 0 ]]; then
    engram_shards=("${MODEL_DIR}"/*00043*.gguf "${MODEL_DIR}"/*00044*.gguf)
  fi
  shopt -u nullglob
  if [[ ${#engram_shards[@]} -gt 0 ]]; then
    echo "[ENGRAM] Pre-warming ${#engram_shards[@]} shard(s) into Host DRAM page cache..."
    cat "${engram_shards[@]}" > /dev/null
  fi
fi

if [[ "${LLAMA_TRELLIS_EP}" != "0" ]]; then
  SPLIT_ARGS=(--split-mode none --main-gpu 0)
else
  SPLIT_ARGS=(--split-mode layer)
fi

EXTRA_ARGS=(--no-webui)
if [[ "${ENABLE_WEBUI}" != "0" ]]; then
  EXTRA_ARGS=()
fi
if [[ -n "${DRAFT_GGUF:-}" ]]; then
  EXTRA_ARGS+=(-md "${DRAFT_GGUF}" --spec-type draft-dspark --spec-draft-n-max "${DSPARK_N_MAX:-4}" -ngld "${DSPARK_NGLD:-99}")
fi
if [[ -n "${MMPROJ_GGUF:-}" ]]; then
  EXTRA_ARGS+=(--mmproj "${MMPROJ_GGUF}")
fi

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 "${SPLIT_ARGS[@]}" -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 512 -ub "${UBATCH_SIZE:-512}" -fa on -np 1 -t 8 -tb 16 \
  -ctk q8_0 -ctv q8_0 \
  "${EXTRA_ARGS[@]}" --no-warmup --jinja --chat-template-file "${CHAT_TEMPLATE_FILE}" \
  --host "${HOST}" --port "${PORT}"
