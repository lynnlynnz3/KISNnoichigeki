#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) マルチ GPU (V100 32GB + RTX 3090 24GB) 起動ランチャ — LingSante-3.1-flash (560B)
#
# 配置設計 (4x Tesla V100 32GB + 2x RTX 3090 24GB = 176 GiB VRAM + Host DRAM):
#   - 先頭 GPU (`--main-gpu 0`, RTX 3090 24GB 推奨):
#     Spine GGUF (16.58 GiB) + 9 MLA KV + 63 KDA リカレント状態 (RS_SEQ=2 で 756 MiB)。
#     ※ 24 GB GPU を main-gpu にする場合は `LLAMA_KTR4_RS_SEQ=1` (504 MiB)〜`2` (756 MiB) 推奨。
#   - 全 6 GPU (176 GiB VRAM) へ 100.22 GiB KTR3 (`orchestra_106g_ep`, 68 層 L04..L71, 5/5 ブロック無剪定) を
#     100% Zero-SSD Expert-Parallel 自動分散配置 (`LLAMA_TRELLIS_EP=1`, ~55 GiB VRAM 余剰)。
#   - ECC-KTR4 Exact-4bit MXFP4 オーバーレイ:
#     * `LLAMA_UNIT_GPU_DISCRETE=1` (PCIe 離散 GPU 用 cudaHostRegisterMapped ゼロコピー)
#     * `LLAMA_UNIT_GPU_EXACT_CACHE_GB=32.0` (~3,276 スロット × 10 MiB/exp を Host DRAM へピン留め)
#     * H64-VQ スタブ不要のスタンドアロン Exact 起動に対応 (`EXACT_PACK_DIR` のみ指定で動作)。
#     * `orchestra_106g_ep` コールド帯は `1.30b` のため `LLAMA_KTR4_EXACT_MAX_BITS=1.35` を既定設定！
#   - 注意: 故障 PCI GPU がある環境（例: Orchestra の PCI GPU 5）は必ず `CUDA_VISIBLE_DEVICES` から除外すること。
# ============================================================================
set -euo pipefail
ulimit -n 65536 2>/dev/null || true

SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:-}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/LingSante-3.1-flash-spine-q8_0.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:?Set TRELLIS_DIR=/path/to/lingsante_ktr3_106g}"
EXACT_PACK_DIR="${EXACT_PACK_DIR:-${LLAMA_UNIT_GPU_PACK:-}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18434}"
CTX_SIZE="${CTX_SIZE:-32768}"
ENABLE_WEBUI="${ENABLE_WEBUI:-0}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 先頭に RTX 3090 を配置すると MLA / KDA / Dense Spine が最速化される。
# 例 (Orchestra で故障 PCI GPU 5 を必ず除外する場合): CUDA_VISIBLE_DEVICES=6,7,0,1,2,3
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
if [[ -n "${LIB_DIR}" ]]; then
  export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

# ---- LingSante-3.1-flash (bailingmoe3) KTR3 Multi-GPU EP 基本設定 ----
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=0
export LLAMA_UNIT_GPU_DISCRETE="${LLAMA_UNIT_GPU_DISCRETE:-1}"
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-0}"
export LLAMA_TRELLIS_EP="${LLAMA_TRELLIS_EP:-1}"
export LLAMA_TRELLIS_NUM_LAYERS=68
export LLAMA_TRELLIS_FIRST_MOE_LAYER=4
export LLAMA_TRELLIS_AUTOMATON="${LLAMA_TRELLIS_AUTOMATON:-0}"
export LLAMA_TRELLIS_GROUPED_BATCH="${LLAMA_TRELLIS_GROUPED_BATCH:-1}"

if [[ -n "${DUMP_ROUTING_COUNTS:-}" ]]; then
  export LLAMA_TRELLIS_DUMP_ROUTING_COUNTS="${DUMP_ROUTING_COUNTS}"
fi

# ---- ECC-KTR4 Margin-Lock HARQ 設定 (orchestra_106g_ep: cold=1.30b -> exact_max_bits=1.35!) ----
export LLAMA_KTR4_ECC="${LLAMA_KTR4_ECC:-1}"
if [[ "${LLAMA_KTR4_ECC}" != "0" ]]; then
  export LLAMA_KTR4_EXACT_MODE="${LLAMA_KTR4_EXACT_MODE:-lowbit}"
  export LLAMA_KTR4_EXACT_MAX_BITS="${LLAMA_KTR4_EXACT_MAX_BITS:-1.35}"
  export LLAMA_KTR4_MIN_ROUTER_SHARE="${LLAMA_KTR4_MIN_ROUTER_SHARE:-0.12}"
  export LLAMA_KTR4_OVERLAY_HOT_USE="${LLAMA_KTR4_OVERLAY_HOT_USE:-1}"
  export LLAMA_KTR4_EXACT_PREFILL="${LLAMA_KTR4_EXACT_PREFILL:-1}"
  export LLAMA_KTR4_EXACT_PREFILL_CAP="${LLAMA_KTR4_EXACT_PREFILL_CAP:-256}"
  export LLAMA_KTR4_MARGIN_HARD="${LLAMA_KTR4_MARGIN_HARD:-0.55}"
  export LLAMA_KTR4_MARGIN_SOFT="${LLAMA_KTR4_MARGIN_SOFT:-1.10}"
  export LLAMA_KTR4_EXPOSURE_THRESH="${LLAMA_KTR4_EXPOSURE_THRESH:-0.45}"
  export LLAMA_KTR4_RS_SEQ="${LLAMA_KTR4_RS_SEQ:-2}"
  export LLAMA_KTR4_LOG_EVERY="${LLAMA_KTR4_LOG_EVERY:-16}"
  export LLAMA_UNIT_GPU_EXACT_CACHE_GB="${LLAMA_UNIT_GPU_EXACT_CACHE_GB:-32.0}"
  export LLAMA_UNIT_GPU_RESIDUAL_M="-1"

  if [[ -n "${EXACT_RDMA_HOST:-}" ]]; then
    ulimit -l unlimited 2>/dev/null || true
    export LLAMA_UNIT_GPU_EXACT_RDMA_HOST="${EXACT_RDMA_HOST}"
    export LLAMA_UNIT_GPU_EXACT_RDMA_PORT="${EXACT_RDMA_PORT:-19890}"
    export LLAMA_UNIT_GPU_EXACT_RDMA_DEV="${EXACT_RDMA_DEV:-rocep1s0f1}"
    export LLAMA_UNIT_GPU_EXACT_RDMA_GID="${EXACT_RDMA_GID:-3}"
    export LLAMA_UNIT_GPU_EXACT_RDMA_KIND="${EXACT_RDMA_KIND:-5}"
  elif [[ -n "${EXACT_PACK_DIR}" ]]; then
    export LLAMA_UNIT_GPU_PACK="${EXACT_PACK_DIR}"
  else
    echo "[ERROR] LLAMA_KTR4_ECC=1 requires EXACT_PACK_DIR=/path/to/pack or EXACT_RDMA_HOST=<ip>." >&2
    exit 1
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

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 "${SPLIT_ARGS[@]}" -lm mmap -fit off -nr --no-host \
  -c "${CTX_SIZE}" -b 512 -ub "${UBATCH_SIZE:-512}" -fa on -np 1 -t 8 -tb 16 \
  -ctk q8_0 -ctv q8_0 \
  --alias lingsante-3.1-flash-ktr4 \
  "${EXTRA_ARGS[@]}" --no-warmup --jinja \
  --host "${HOST}" --port "${PORT}"
