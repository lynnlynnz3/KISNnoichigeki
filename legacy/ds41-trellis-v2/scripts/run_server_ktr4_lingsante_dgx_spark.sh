#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN KTR4 (ECC-KTR4) 1x DGX Spark (NVIDIA GB10, 128 GB UMA) 起動ランチャ — LingSante-3.1-flash (560B)
#
# 配置設計 (128 GB UMA, Swap = 0 B 衛生保証):
#   - Spine GGUF (`LingSante-3.1-flash-spine-q8_0.gguf`, 16.58 GiB):
#     L00..L03 Dense + 63 KDA + 9 Gated MLA + 68 Shared Experts + Vocab (157,184) を全層常駐。
#   - 68 MoE 層 (`L04..L71`, E=512, top_k=8, M=1280, D=4096):
#     `dgx_spark_82g_ktr4_zerossd` (80.10 GiB) または `dgx_spark_87g_zerossd` (85.28 GiB) を
#     100% Zero-SSD 常駐 (`LLAMA_TRELLIS_CACHE_GB=88.5`)。
#   - ECC-KTR4 Exact-4bit MXFP4 HARQ (`LLAMA_KTR4_ECC=1`, 既定 ON):
#     H64-VQ スタブ不要のスタンドアロン Exact 起動に対応。
#     ローカル NVMe (`EXACT_PACK_DIR` = `hot-04..71.bin`, 10 MiB/exp) または 100GbE RoCEv2 RDMA
#     (`EXACT_RDMA_HOST`) から危険トークンのみ外科昇格し、`LLAMA_UNIT_GPU_EXACT_CACHE_GB=3.5`
#     (~358 スロット) の UMA CLOCK-LRU で再利用する。
#   - KDA リカレントロールバック面 (`LLAMA_KTR4_RS_SEQ`):
#     63 KDA 層 × 4 MiB = 252 MiB/面。既定 `2` (756 MiB, 純 AR + T=2 検証) または `8` (2.27 GiB, 投機 T=8)。
# ============================================================================
set -euo pipefail
ulimit -n 65536 2>/dev/null || true

SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:-}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/LingSante-3.1-flash-spine-q8_0.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:?Set TRELLIS_DIR=/path/to/lingsante_ktr3_82g}"
EXACT_PACK_DIR="${EXACT_PACK_DIR:-${LLAMA_UNIT_GPU_PACK:-}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18432}"
CTX_SIZE="${CTX_SIZE:-32768}"
ENABLE_WEBUI="${ENABLE_WEBUI:-0}"
CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-88.5}"
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-100}"

# Swap = 0 B / MemAvailable 事前衛生ガード (GB10 UMA の SSD 保護と OOM 防止)
if [[ -r /proc/meminfo && "${SKIP_MEM_GUARD:-0}" == "0" ]]; then
  swap_kb="$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo || echo 0)"
  avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo || echo 0)"
  avail_gib=$(( avail_kb / 1048576 ))
  if [[ "${swap_kb}" -gt 0 ]]; then
    echo "[WARN] SwapTotal=${swap_kb} KiB (> 0). Run 'sudo swapoff -a' to prevent SSD wear on GB10 UMA." >&2
  fi
  if [[ "${avail_gib}" -lt "${MIN_AVAIL_GIB}" ]]; then
    echo "[WARN] MemAvailable=${avail_gib} GiB < ${MIN_AVAIL_GIB} GiB (set SKIP_MEM_GUARD=1 or lower LLAMA_TRELLIS_CACHE_GB if sharing UMA)." >&2
  fi
fi

if [[ -n "${LIB_DIR}" ]]; then
  export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

# ---- LingSante-3.1-flash (bailingmoe3) KTR3 Zero-SSD 基本設定 ----
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=0
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${CACHE_GB}"
export LLAMA_TRELLIS_NUM_LAYERS=68
export LLAMA_TRELLIS_FIRST_MOE_LAYER=4
export LLAMA_TRELLIS_AUTOMATON="${LLAMA_TRELLIS_AUTOMATON:-0}"
export LLAMA_TRELLIS_GROUPED_BATCH="${LLAMA_TRELLIS_GROUPED_BATCH:-1}"

# 任意: 実運用ルーティング頻度記録 (エンコード再校正用)
if [[ -n "${DUMP_ROUTING_COUNTS:-}" ]]; then
  export LLAMA_TRELLIS_DUMP_ROUTING_COUNTS="${DUMP_ROUTING_COUNTS}"
fi

# ---- ECC-KTR4 Margin-Lock HARQ 設定 (DGX Spark 82G/87G プリセット: cold <= 1.10b < 1.20) ----
export LLAMA_KTR4_ECC="${LLAMA_KTR4_ECC:-1}"
if [[ "${LLAMA_KTR4_ECC}" != "0" ]]; then
  export LLAMA_KTR4_EXACT_MODE="${LLAMA_KTR4_EXACT_MODE:-lowbit}"
  export LLAMA_KTR4_EXACT_MAX_BITS="${LLAMA_KTR4_EXACT_MAX_BITS:-1.20}"
  export LLAMA_KTR4_MIN_ROUTER_SHARE="${LLAMA_KTR4_MIN_ROUTER_SHARE:-0.12}"
  export LLAMA_KTR4_OVERLAY_HOT_USE="${LLAMA_KTR4_OVERLAY_HOT_USE:-1}"
  export LLAMA_KTR4_EXACT_PREFILL="${LLAMA_KTR4_EXACT_PREFILL:-1}"
  export LLAMA_KTR4_EXACT_PREFILL_CAP="${LLAMA_KTR4_EXACT_PREFILL_CAP:-256}"
  export LLAMA_KTR4_MARGIN_HARD="${LLAMA_KTR4_MARGIN_HARD:-0.55}"
  export LLAMA_KTR4_MARGIN_SOFT="${LLAMA_KTR4_MARGIN_SOFT:-1.10}"
  export LLAMA_KTR4_EXPOSURE_THRESH="${LLAMA_KTR4_EXPOSURE_THRESH:-0.45}"
  export LLAMA_KTR4_RS_SEQ="${LLAMA_KTR4_RS_SEQ:-2}"
  export LLAMA_KTR4_LOG_EVERY="${LLAMA_KTR4_LOG_EVERY:-16}"
  export LLAMA_UNIT_GPU_EXACT_CACHE_GB="${EXACT_CACHE_GB:-${LLAMA_UNIT_GPU_EXACT_CACHE_GB:-3.5}}"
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

EXTRA_ARGS=(--no-webui)
if [[ "${ENABLE_WEBUI}" != "0" ]]; then
  EXTRA_ARGS=()
fi

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 -lm mmap -fit off -nr --no-host \
  -c "${CTX_SIZE}" -b 512 -ub "${UBATCH_SIZE:-512}" -fa on -np 1 -t 4 -tb 16 \
  -ctk q8_0 -ctv q8_0 \
  --alias lingsante-3.1-flash-ktr4 \
  "${EXTRA_ARGS[@]}" --no-warmup --jinja \
  --host "${HOST}" --port "${PORT}"
