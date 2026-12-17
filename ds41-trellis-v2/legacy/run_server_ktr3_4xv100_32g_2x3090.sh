#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN Trellis v3 (KTR3) 起動ランチャ:
#   4x Tesla V100 32GB (128 GiB, sm_70) + 2x RTX 3090 24GB (48 GiB, sm_86)
#   = 合計 176 GiB VRAM (100% Zero-SSD Multi-GPU EP + Host-DRAM Engram)
#
# 配置設計:
#   - CUDA_VISIBLE_DEVICES の先頭 (GPU 0 = --main-gpu 0) には RTX 3090 24GB の配置を推奨:
#     Dense Spine 全 40 層 (MLA FlashAttention + Shared Expert + LM-Head + KV) を担当 (~13 GiB) し、
#     残り VRAM (~10.9 GiB) + 他 5 枚 (~144.5 GiB) = 計 ~155 GiB へ全 384/384 エキスパートを
#     空き VRAM 比例で自動分散配置する (`LLAMA_TRELLIS_EP=1`, `LLAMA_TRELLIS_CACHE_GB=0`)。
#   - 106.97 GiB KTR3 (全 9/9 ブロック温存 / 上位 3.00b) は ~48 GiB の余裕を残して 100% Zero-SSD 常駐。
#   - Engram (60.1 GiB, shards 00043/00044) は Host DRAM ページキャッシュ常駐 (既定, 0.000 GB SSD)。
#     Host RAM < 96 GiB の場合のみ LLAMA_ENGRAM_DIRECT=1 PREWARM_ENGRAM=0 を指定する。
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/build/bin}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:-${HOME}/ds41_1214_ktr3_107g}"
ENGRAM_DIR="${ENGRAM_DIR:-${HOME}/engram/ds41_1214}"
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-${PKG_ROOT}/configs/ds41_1214.jinja}"
VOCAB_LUT_FILE="${LLAMA_TRELLIS_AUTO_VOCAB_LUT:-${PKG_ROOT}/configs/ds41_vocab_auto_lut.bin}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18421}"
CTX_SIZE="${CTX_SIZE:-8192}"
PREWARM_ENGRAM="${PREWARM_ENGRAM:-1}"
ENABLE_WEBUI="${ENABLE_WEBUI:-0}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 先頭に RTX 3090 を置くと Dense Spine (MLA FlashAttention) が最速化される
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_ENGRAM_DIRECT="${LLAMA_ENGRAM_DIRECT:-0}"
export LLAMA_ENGRAM_CACHE_MB="${LLAMA_ENGRAM_CACHE_MB:-1024}"
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-0}"
export LLAMA_TRELLIS_EP="${LLAMA_TRELLIS_EP:-1}"
export LLAMA_TRELLIS_NUM_LAYERS=40
# オプトイン GPU オートマトン (0=常時 Dense 既定, 2=頻度マップ+L2履歴+O(1)語彙保護)
export LLAMA_TRELLIS_AUTOMATON="${LLAMA_TRELLIS_AUTOMATON:-0}"
export LLAMA_TRELLIS_GROUPED_BATCH="${LLAMA_TRELLIS_GROUPED_BATCH:-0}"
export LLAMA_DSPARK_AUTO_BYPASS="${LLAMA_DSPARK_AUTO_BYPASS:-0}"
if [[ -f "${VOCAB_LUT_FILE}" ]]; then
  export LLAMA_TRELLIS_AUTO_VOCAB_LUT="${VOCAB_LUT_FILE}"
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

WEBUI_ARGS=(--no-webui)
if [[ "${ENABLE_WEBUI}" != "0" ]]; then
  WEBUI_ARGS=()
fi
if [[ -n "${DRAFT_GGUF:-}" ]]; then
  WEBUI_ARGS+=(-md "${DRAFT_GGUF}" --spec-type draft-dspark --spec-draft-n-max "${DSPARK_N_MAX:-4}" -ngld "${DSPARK_NGLD:-99}")
fi
if [[ -n "${MMPROJ_GGUF:-}" ]]; then
  WEBUI_ARGS+=(--mmproj "${MMPROJ_GGUF}")
fi

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 "${SPLIT_ARGS[@]}" -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 512 -ub "${UBATCH_SIZE:-512}" -fa on -np 1 -t 8 -tb 16 \
  "${WEBUI_ARGS[@]}" --no-warmup --jinja --chat-template-file "${CHAT_TEMPLATE_FILE}" \
  --host "${HOST}" --port "${PORT}"
