#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# DeepSeek-V4.1-Flash (552B) — 100% Unmodified 4-bit MXFP4 Lossless
# Synapse-Direct V8.1 Launcher for PCIe Gen5 NVMe (~10 GiB/s sustained O_DIRECT)
set -euo pipefail

INSTALL_ROOT="${INSTALL_ROOT:-/opt/ds41-mxfp4-lossless}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF to DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf}"
EXACT_PACK="${EXACT_PACK:?Set EXACT_PACK to ds41_1214_exact_pack directory}"
H64_STUB="${H64_STUB:-${INSTALL_ROOT}/models/ds41_1214_meta_h64_stub}"
if [[ ! -f "${H64_STUB}/ds41_h64vq_L00.bin" ]]; then
  python3 "${INSTALL_ROOT}/scripts/gen_h64_meta_stub.py" --out-dir "${H64_STUB}"
fi
DSPARK_GGUF="${DSPARK_GGUF:-${INSTALL_ROOT}/models/dspark-1214-exps-q2k.gguf}"
ZR_ROUTERS="${ZR_ROUTERS:-${INSTALL_ROOT}/models/ds41_synapse_direct_routers.bin}"
HOT_MANIFEST="${HOT_MANIFEST:-${INSTALL_ROOT}/models/ds41_hot_manifest.bin}"
ASCH_SCHED="${ASCH_SCHED:-${INSTALL_ROOT}/asch/synapse_direct_v81/automaton_schedule_gen5_10g.asch}"
TEMPLATE_FILE="${TEMPLATE_FILE:-${INSTALL_ROOT}/ds41_chat_template.jinja}"
PORT="${PORT:-18445}"
CTX_SIZE="${CTX_SIZE:-4096}"
CACHE_GB="${CACHE_GB:-96.0}"

export LD_LIBRARY_PATH="${INSTALL_ROOT}/lib:${LD_LIBRARY_PATH:-}"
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
export LLAMA_UNIT_GPU_HOT_MANIFEST="${HOT_MANIFEST}"
export LLAMA_UNIT_GPU_HOT_MANIFEST_MAX=4950
export LLAMA_UNIT_GPU_AUTO_TUNE=1
export LLAMA_UNIT_GPU_AUTOMATON_SCHED="${ASCH_SCHED}"
export LLAMA_UNIT_GPU_MISS_BATCH_EXPS=8
export LLAMA_UNIT_GPU_FUSED_EXPERT=1
export LLAMA_UNIT_GPU_FUSED_CTAS=24
export LLAMA_UNIT_GPU_FUSED_MAX_M=2
export LLAMA_UNIT_GPU_DUAL_HIT_STREAM=1
export LLAMA_UNIT_GPU_FREQ_GATE_ADMIT=1
export LLAMA_UNIT_GPU_ZR_ROUTERS="${ZR_ROUTERS}"
export LLAMA_UNIT_GPU_ZR_K=2
export LLAMA_UNIT_GPU_ZR_TOPK=8
export LLAMA_UNIT_GPU_ZR_MIN_VOTES=2
export LLAMA_UNIT_GPU_ZR_TWO_HOP=1
export LLAMA_UNIT_GPU_ZR_SKIP_LAYERS=0
export LLAMA_UNIT_GPU_NONBLOCK_LA=1
export LLAMA_UNIT_GPU_GAP_PF_ALL_LAYERS=1
export LLAMA_UNIT_GPU_INTRA_GAP_PF=0
export LLAMA_UNIT_GPU_CLOCK_MAX_REF=3
export LLAMA_UNIT_GPU_GAP_PREFETCH_K=5
export LLAMA_UNIT_GPU_PREFILL_PROF=1
export LLAMA_KISN_EXACT_T1_MATCH=0

exec "${INSTALL_ROOT}/bin/llama-server" \
  -m "${MODEL_GGUF}" \
  -ngl 99 -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" --metrics -b 512 -ub 512 -fa on -t 4 -tb 8 \
  --parallel 1 --jinja --chat-template-file "${TEMPLATE_FILE}" \
  --no-webui --no-warmup --alias DS41-552B-V8.1-SynapseDirect-MXFP4-Gen5 \
  --host 0.0.0.0 --port "${PORT}" \
  --spec-type draft-dspark -md "${DSPARK_GGUF}" -ngld 99 \
  --spec-draft-n-max 8 --spec-draft-n-min 1 --spec-draft-p-min 0.52
