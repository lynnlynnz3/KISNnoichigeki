#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 4x Tesla V100 32GB (128 GiB HBM2, sm_70, 100% Zero-SSD Multi-GPU EP + Host-DRAM Engram) 起動ランチャ
#   - 既定 (LLAMA_TRELLIS_EP=1): Dense Spine 全 40 層を GPU 0 に集約 (--split-mode none) して
#     PP 直列ホップを廃止し、各層 384 エキスパートを全 GPU へ均等分散・Top-6 並列実行する。
#   - PP モードを使いたい場合は LLAMA_TRELLIS_EP=0 を指定 (--split-mode layer へ自動切替)。
#   - Engram (60.1 GiB, shards 00043/00044) は既定で Host DRAM 常駐 (LLAMA_ENGRAM_DIRECT=0)。
#     Host RAM >= 96 GiB 推奨。Host RAM が少ない場合のみ LLAMA_ENGRAM_DIRECT=1 PREWARM_ENGRAM=0 を指定。
#   ※ 2x RTX 3090 + 6x V100 16GB (144 GiB) の場合は --arch "70;86" ビルド上で
#     CUDA_VISIBLE_DEVICES=<3090_0,3090_1,v100...> を渡すだけで同一動作。
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/build/bin}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:-${HOME}/ds41_1214_trellis_v2_106g}"
ENGRAM_DIR="${ENGRAM_DIR:-${HOME}/engram/ds41_1214}"
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-${PKG_ROOT}/configs/ds41_1214.jinja}"
PORT="${PORT:-18448}"
CTX_SIZE="${CTX_SIZE:-8192}"
PREWARM_ENGRAM="${PREWARM_ENGRAM:-1}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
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

# Ensure standard local Engram shards (00043/00044) are linked if ENGRAM_DIR exists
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

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 "${SPLIT_ARGS[@]}" -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 512 -ub 256 -fa on -np 1 -t 8 -tb 16 \
  --no-webui --no-warmup --jinja --chat-template-file "${CHAT_TEMPLATE_FILE}" \
  --host 127.0.0.1 --port "${PORT}"
