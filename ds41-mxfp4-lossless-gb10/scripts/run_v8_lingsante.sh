#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# KISNnoichigeki V8 — LingSante-3.1-flash (560B MoE, 68 MoE layers L04..L71, 512 experts)
# ASCH v1.1 + Pure MXFP4 100% Lossless Turnkey Launcher (Local SSD / Gen5 / RoCE NVMe-oF)
# NOTE: Place checkpoints & exact packs on high-speed NVMe RAID or 1TB+ SSD (e.g. /mnt/nvme0/lingsante-31-flash-r853).
set -euo pipefail

BIN_DIR="${BIN_DIR:-/opt/ds41-mxfp4-lossless/bin}"
ASCH_DIR="${ASCH_DIR:-$(cd "$(dirname "$0")/../asch" && pwd)}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF to LingSante-3.1-flash GGUF}"
EXACT_PACK="${EXACT_PACK:?Set EXACT_PACK to LingSante exact MXFP4 pack dir}"
H64_STUB="${H64_STUB:?Set H64_STUB to LingSante meta_h64_stub dir}"
HW_PROFILE="${HW_PROFILE:-/tmp/automaton_hw_profile_lingsante_v8.json}"
ASCH_OUT_DIR="${ASCH_OUT_DIR:-/tmp/asch_v8_lingsante}"
CACHE_GB="${CACHE_GB:-94.5}"
CTX_SIZE="${CTX_SIZE:-16384}"
PORT="${PORT:-18446}"
HOST="${HOST:-0.0.0.0}"

if [[ -f "${HW_PROFILE}" && -f "${ASCH_DIR}/automaton_scheduler_compiler.py" && -f "${ASCH_DIR}/compiled_examples/lingsante_per_layer_allocation.json" ]]; then
  python3 "${ASCH_DIR}/automaton_scheduler_compiler.py" \
    --hw-profile "${HW_PROFILE}" \
    --model-profile "${ASCH_DIR}/compiled_examples/lingsante_per_layer_allocation.json" \
    --cache-gib "${CACHE_GB}" \
    --out-dir "${ASCH_OUT_DIR}"
  # shellcheck disable=SC1090
  source "${ASCH_OUT_DIR}/automaton_launch.env"
fi

export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_UNIT_GPU_PACK="${EXACT_PACK}"
export LLAMA_UNIT_GPU_H64_VQ_DIR="${H64_STUB}"
export LLAMA_UNIT_GPU_H64_RAM_GB=0.1
export LLAMA_UNIT_GPU_H64_BG_WARMUP=0
export LLAMA_UNIT_GPU_RESIDUAL_M=-1
export LLAMA_UNIT_GPU_EXACT_CACHE_GB="${CACHE_GB}"
export LLAMA_UNIT_GPU_TC_EXACT=1
export LLAMA_UNIT_GPU_TC_MIN_PAIRS=1
export LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC=20
export LLAMA_UNIT_GPU_PREFILL_BYPASS_ADMIT=1
export LLAMA_UNIT_GPU_DET_GAP_SCHED=1
export LLAMA_UNIT_GPU_ASYNC_MISS_PRELAUNCH=1
export LLAMA_UNIT_GPU_FAST_CPU_GROUP=1
export LLAMA_UNIT_GPU_PREFAULT_POOL=1
export LLAMA_UNIT_GPU_POOL_HUGEPAGE=0
export LLAMA_UNIT_GPU_IO_FIXED_BUFS=0
export LLAMA_UNIT_GPU_AUTO_TUNE=1
export LLAMA_UNIT_GPU_PROFILE_PATH="${HW_PROFILE}"
export LLAMA_UNIT_GPU_FUSED_EXPERT="${LLAMA_UNIT_GPU_FUSED_EXPERT:-1}"
export LLAMA_UNIT_GPU_DUAL_HIT_STREAM="${LLAMA_UNIT_GPU_DUAL_HIT_STREAM:-1}"
export LLAMA_UNIT_GPU_FREQ_GATE_ADMIT="${LLAMA_UNIT_GPU_FREQ_GATE_ADMIT:-1}"
export LLAMA_UNIT_GPU_NONBLOCK_LA="${LLAMA_UNIT_GPU_NONBLOCK_LA:-1}"
export LLAMA_UNIT_GPU_GAP_PF_ALL_LAYERS="${LLAMA_UNIT_GPU_GAP_PF_ALL_LAYERS:-1}"
export LLAMA_UNIT_GPU_INTRA_GAP_PF=0
# LingSante-3.1-flash: skip first MoE layer (L04) and Full-MLA transition boundaries for zero-shot 'ZR72'
export LLAMA_UNIT_GPU_ZR_SKIP_LAYERS="${LLAMA_UNIT_GPU_ZR_SKIP_LAYERS:-4,15,23,47,55,71}"
export LLAMA_KISN_EXACT_T1_MATCH=0

if [[ -n "${ZR_ROUTERS:-}" && -f "${ZR_ROUTERS}" ]]; then
  export LLAMA_UNIT_GPU_ZR_ROUTERS="${ZR_ROUTERS}"
  export LLAMA_UNIT_GPU_ZR_K="${LLAMA_UNIT_GPU_ZR_K:-1}"
  export LLAMA_UNIT_GPU_ZR_TOPK="${LLAMA_UNIT_GPU_ZR_TOPK:-8}"
  export LLAMA_UNIT_GPU_ZR_MIN_VOTES="${LLAMA_UNIT_GPU_ZR_MIN_VOTES:-2}"
  export LLAMA_UNIT_GPU_ZR_TWO_HOP="${LLAMA_UNIT_GPU_ZR_TWO_HOP:-1}"
fi

exec "${BIN_DIR}/llama-server" \
  -m "${MODEL_GGUF}" \
  -ngl 99 -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU \
  -c "${CTX_SIZE}" -b 2048 -ub 2048 -fa on -t 4 -tb 8 \
  --parallel 1 --jinja --metrics --no-webui --no-warmup \
  --alias LingSante-3.1-Flash-560B-V8-ASCH \
  --host "${HOST}" --port "${PORT}"
