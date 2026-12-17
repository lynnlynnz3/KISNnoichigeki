#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 1x DGX Spark (NVIDIA GB10, 128 GB UMA, ローカル内蔵 NVMe SSD 構成) 起動ランチャ
#   - 97.45 GiB KTR3 (全 384/384 × 全 9/9 ブロック温存, 既定: ~/ds41_1214_ktr3_97g) を
#     100% Zero-SSD 常駐 (LLAMA_TRELLIS_CACHE_GB=98.0, Swap = 0 B, MoE SSD 0.000 GB) で起動する。
#   - 既存 106.79 GiB KTR2 (~/ds41_1214_trellis_v2_106g) を指定した場合も同一バイナリで自動互換動作する。
#   - Engram (60.1 GiB, shards 00043/00044) はローカル内蔵 NVMe (既定: ~/engram/ds41_1214) から
#     O_DIRECT + io_uring で参照する。
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/lib-dir}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:-${HOME}/ds41_1214_ktr3_97g}"
ENGRAM_DIR="${ENGRAM_DIR:-${HOME}/engram/ds41_1214}"
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-${PKG_ROOT}/configs/ds41_1214.jinja}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18448}"
CTX_SIZE="${CTX_SIZE:-8192}"
ENABLE_WEBUI="${ENABLE_WEBUI:-0}"
# 97.45 GiB KTR3 を全層常駐 (Zero-SSD MoE, Swap = 0 B) するための既定上限
CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-98.0}"

# Ensure local internal-NVMe Engram shards (00043/00044) are symlinked into MODEL_GGUF dir if ENGRAM_DIR exists
MODEL_DIR="$(dirname "${MODEL_GGUF}")"
if [[ -d "${ENGRAM_DIR}" ]]; then
  shopt -s nullglob
  for f in "${ENGRAM_DIR}"/*00043*.gguf "${ENGRAM_DIR}"/*00044*.gguf; do
    base="$(basename "${f}")"
    ln -sfn "${f}" "${MODEL_DIR}/${base}"
  done
  shopt -u nullglob
fi

export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_ENGRAM_DIRECT="${LLAMA_ENGRAM_DIRECT:-1}"
export LLAMA_ENGRAM_CACHE_MB="${LLAMA_ENGRAM_CACHE_MB:-1024}"
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${CACHE_GB}"
export LLAMA_TRELLIS_NUM_LAYERS=40
export LLAMA_TRELLIS_AUTOMATON="${LLAMA_TRELLIS_AUTOMATON:-0}"
export LLAMA_TRELLIS_GROUPED_BATCH="${LLAMA_TRELLIS_GROUPED_BATCH:-0}"
export LLAMA_DSPARK_AUTO_BYPASS="${LLAMA_DSPARK_AUTO_BYPASS:-0}"
export LLAMA_KTR4_ECC="${LLAMA_KTR4_ECC:-0}"
if [[ "${LLAMA_KTR4_ECC}" != "0" ]]; then
  export LLAMA_KTR4_EXACT_MODE="${LLAMA_KTR4_EXACT_MODE:-lowbit}"
  export LLAMA_KTR4_EXACT_MAX_BITS="${LLAMA_KTR4_EXACT_MAX_BITS:-1.20}"
  export LLAMA_KTR4_MIN_ROUTER_SHARE="${LLAMA_KTR4_MIN_ROUTER_SHARE:-0.16}"
  export LLAMA_KTR4_EXACT_PREFILL="${LLAMA_KTR4_EXACT_PREFILL:-full}"
  export LLAMA_KTR4_EXACT_PREFILL_CAP="${LLAMA_KTR4_EXACT_PREFILL_CAP:-128}"
  export LLAMA_KTR4_MARGIN_HARD="${LLAMA_KTR4_MARGIN_HARD:-0.45}"
  export LLAMA_KTR4_MARGIN_SOFT="${LLAMA_KTR4_MARGIN_SOFT:-0.95}"
  export LLAMA_KTR4_EXPOSURE_THRESH="${LLAMA_KTR4_EXPOSURE_THRESH:-0.48}"
  export LLAMA_KTR4_DSPARK_AGREED_MARGIN="${LLAMA_KTR4_DSPARK_AGREED_MARGIN:-0.25}"
  export LLAMA_UNIT_GPU_PACK="${EXACT_PACK_DIR:-${LLAMA_UNIT_GPU_PACK:-${HOME}/ds41_1214_exact_pack}}"
  export LLAMA_UNIT_GPU_H64_VQ_DIR="${H64_STUB_DIR:-${LLAMA_UNIT_GPU_H64_VQ_DIR:-${HOME}/ds41_1214_meta_h64_stub}}"
  export LLAMA_UNIT_GPU_EXACT_CACHE_GB="${EXACT_CACHE_GB:-${LLAMA_UNIT_GPU_EXACT_CACHE_GB:-3.5}}"
  export LLAMA_UNIT_GPU_H64_RAM_GB="0.0"
  export LLAMA_UNIT_GPU_RESIDUAL_M="-1"
  export LLAMA_UNIT_GPU_H64_BG_WARMUP="0"
fi
export LLAMA_TRELLIS_AUTO_VOCAB_LUT="${LLAMA_TRELLIS_AUTO_VOCAB_LUT:-${PKG_ROOT}/configs/ds41_vocab_auto_lut.bin}"

EXTRA_ARGS=(--no-webui)
if [[ "${ENABLE_WEBUI}" -eq 1 ]]; then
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
  -ngl 99 -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 512 -ub "${UBATCH_SIZE:-512}" -fa on -np 1 -t 4 -tb 16 \
  -ctk q8_0 -ctv q8_0 \
  "${EXTRA_ARGS[@]}" --no-warmup --jinja --chat-template-file "${CHAT_TEMPLATE_FILE}" \
  --host "${HOST}" --port "${PORT}"
