#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# KISNnoichigeki V8 — ASCH v1.1 + Pure MXFP4 100% Lossless Turnkey Launcher
# Automatically adapts to PCIe Gen4 NVMe (~4.8 GiB/s), Gen5 NVMe (~10.5 GiB/s),
# and 200G RoCE NVMe-oF pools (~20 GiB/s) via First-Run Self-Profiler + 'ASCH'.
set -euo pipefail

BIN_DIR="${BIN_DIR:-/opt/ds41-mxfp4-lossless/bin}"
ASCH_DIR="${ASCH_DIR:-$(cd "$(dirname "$0")/../asch" && pwd)}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF to DeepSeek-V4.1-Flash-1214 MXFP4 GGUF}"
EXACT_PACK="${EXACT_PACK:?Set EXACT_PACK to 271 GiB exact MXFP4 pack dir (local NVMe or RoCE NVMe-oF mount)}"
H64_STUB="${H64_STUB:-/opt/ds41-mxfp4-lossless/models/ds41_1214_meta_h64_stub}"
if [[ ! -f "${H64_STUB}/ds41_h64vq_L00.bin" && -f "$(dirname "$0")/gen_h64_meta_stub.py" ]]; then
  python3 "$(dirname "$0")/gen_h64_meta_stub.py" --out-dir "${H64_STUB}"
fi
DSPARK_GGUF="${DSPARK_GGUF:?Set DSPARK_GGUF to compact Q2_K DSpark GGUF}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-$(dirname "$0")/ds41_chat_template.jinja}"
HOT_MANIFEST="${HOT_MANIFEST:-/tmp/ds41_hot_manifest.bin}"
ZR_ROUTERS="${ZR_ROUTERS:-/tmp/ds41_exact_routers.bin}"
HW_PROFILE="${HW_PROFILE:-/tmp/automaton_hw_profile_v8.json}"
ASCH_OUT_DIR="${ASCH_OUT_DIR:-/tmp/asch_v8_compiled}"
CACHE_GB="${CACHE_GB:-94.5}"
CTX_SIZE="${CTX_SIZE:-16384}"
PORT="${PORT:-18445}"
HOST="${HOST:-0.0.0.0}"

# Optional: compile fresh 'ASCH' binary from existing hardware profile if present
if [[ -f "${HW_PROFILE}" && -f "${ASCH_DIR}/automaton_scheduler_compiler.py" && -f "${ASCH_DIR}/compiled_examples/ds41_per_layer_allocation.json" ]]; then
  python3 "${ASCH_DIR}/automaton_scheduler_compiler.py" \
    --hw-profile "${HW_PROFILE}" \
    --model-profile "${ASCH_DIR}/compiled_examples/ds41_per_layer_allocation.json" \
    --cache-gib "${CACHE_GB}" \
    --out-dir "${ASCH_OUT_DIR}"
  # shellcheck disable=SC1090
  source "${ASCH_OUT_DIR}/automaton_launch.env"
fi

export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_ENGRAM_DIRECT=1
export LLAMA_ENGRAM_CACHE_MB=256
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
export LLAMA_KISN_EXACT_T1_MATCH=0

if [[ -f "${HOT_MANIFEST}" ]]; then
  export LLAMA_UNIT_GPU_HOT_MANIFEST="${HOT_MANIFEST}"
  export LLAMA_UNIT_GPU_HOT_MANIFEST_MAX="${HOT_MANIFEST_MAX:-4900}"
fi
if [[ -f "${ZR_ROUTERS}" ]]; then
  export LLAMA_UNIT_GPU_ZR_ROUTERS="${ZR_ROUTERS}"
  export LLAMA_UNIT_GPU_ZR_K="${LLAMA_UNIT_GPU_ZR_K:-1}"
  export LLAMA_UNIT_GPU_ZR_TOPK="${LLAMA_UNIT_GPU_ZR_TOPK:-8}"
  export LLAMA_UNIT_GPU_ZR_MIN_VOTES="${LLAMA_UNIT_GPU_ZR_MIN_VOTES:-2}"
  export LLAMA_UNIT_GPU_ZR_TWO_HOP="${LLAMA_UNIT_GPU_ZR_TWO_HOP:-1}"
fi

exec "${BIN_DIR}/llama-server" \
  -m "${MODEL_GGUF}" \
  -ngl 99 -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 2048 -ub 2048 -fa on -t 4 -tb 8 \
  --parallel 1 --jinja --chat-template-file "${CHAT_TEMPLATE}" \
  --metrics --no-webui --no-warmup --alias DS41-552B-MXFP4-V8-ASCH \
  --host "${HOST}" --port "${PORT}" \
  --spec-type draft-dspark -md "${DSPARK_GGUF}" -ngld 99 \
  --spec-draft-n-max 8 --spec-draft-n-min 1 --spec-draft-p-min 0.52
