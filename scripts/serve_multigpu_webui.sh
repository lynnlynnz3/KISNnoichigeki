#!/bin/bash
# ============================================================================
# KISNnoichigeki — Heterogeneous Multi-GPU + DRAM Server Launcher (R781e/R850b)
# ============================================================================
# Responsibilities (責務):
#   - Serve 510 GB DeepSeek-V4.1 across heterogeneous mixed-generation GPUs
#     (e.g., 2x RTX 3090 + 9x Tesla V100 PCIe Gen3 x4) plus pinned host DRAM
#     using layer + hot-expert placement (~10 KB/tok boundary transfer, avoiding
#     Tensor-Parallel AllReduce stalls over slow PCIe links).
#   - Supports two verified serving modes:
#       * USE_UNIT_MOE=0 (default): Pure AR hot-VRAM + cold-DRAM (R781e/R817-b1),
#         best for low-latency single-user chat (20.05-25.05 tok/s).
#       * USE_UNIT_MOE=1 (R850b): Adds int4 symmetric SVD sketch (rank=32, K=768)
#         for both VRAM hot experts and DRAM cold experts, best for high-concurrency
#         multi-user serving (61.64 tok/s at 64 streams, Quality PASS).
#
# Out of scope (扱わないこと):
#   - Generating placement.json, hot-inv.bin, or cold-inv-r850.bin
#     (see patches/multi_gpu/gen_cold_inv_r850.py).
#
# Usage (使い方):
#   KISN_MULTIGPU_ROOT=/path/to/multigpu-work USE_UNIT_MOE=0 \
#       bash scripts/serve_multigpu_webui.sh
# ============================================================================
set -eu

# --- Paths (override via environment variables for your machine) ------------
ROOT_DIR="${KISN_MULTIGPU_ROOT:?Set KISN_MULTIGPU_ROOT to your multi-GPU work directory}"
MODEL_GGUF="${KISN_MULTIGPU_MODEL:-$ROOT_DIR/gguf/DeepSeek-V4.1-Flash-1017-IQ3-00001-of-00044.gguf}"
PLACEMENT_JSON="${KISN_PLACEMENT_JSON:-$ROOT_DIR/placement.json}"
BIN_DIR="${KISN_MULTIGPU_BIN:-$ROOT_DIR/bin}"
SKETCH_DIR="${KISN_SKETCH_DIR:-$ROOT_DIR/sketch}"
HOT_INV_BIN="${KISN_HOT_INV_BIN:-$ROOT_DIR/hot-inv.bin}"
COLD_INV_BIN="${KISN_COLD_INV_BIN:-$ROOT_DIR/cold-inv-r850.bin}"

# Optional Strata preload libraries for dual-GPU scheduling and host cold weights
DUAL_SO="${KISN_DUAL_SO:-$ROOT_DIR/lib/dual_skip_pad.so}"
STRATA_HOST_SO="${KISN_STRATA_HOST_SO:-$ROOT_DIR/lib/libstrata-host.so}"
STRATA_CPU_SO="${KISN_STRATA_CPU_SO:-$ROOT_DIR/lib/libggml-cpu.so.0}"
LIBM_SO="${KISN_LIBM_SO:-/usr/lib/x86_64-linux-gnu/libm.so.6}"

# --- Serving Parameters (named constants with units) ------------------------
LISTEN_HOST="${HOST:-127.0.0.1}"
LISTEN_PORT="${PORT:-18305}"
CTX_TOKENS="${CTX_TOKENS:-8192}"
BATCH_TOKENS="${BATCH_TOKENS:-128}"
PARALLEL_SLOTS="${PARALLEL_SLOTS:-4}"
CPU_THREADS="${CPU_THREADS:-12}"
COLD_CACHE_MIB="${COLD_CACHE_MB:-2048}"   # Reduce to 256 MiB if co-hosting VRAM DSpark
USE_UNIT_MOE="${USE_UNIT_MOE:-0}"         # 0: pure AR (R781e), 1: int4 Unit-MoE (R850b)
UNIT_MOE_K=768
UNIT_MOE_RANK=32
GPU_LAYERS=41
DUAL_SCHEDULE_BYTE=5                      # 5 = dual primary-GPU concurrent schedule

# --- Load GPU Ordering, Layer Split, and Tensor Placement -------------------
eval "$(python3 - "$PLACEMENT_JSON" << 'PY'
import json, shlex, sys
pl = json.load(open(sys.argv[1]))
devices = pl.get("cuda_visible_devices") or ",".join(pl["gpu_uuids"])
n_gpu = len(devices.split(","))
device_list = ",".join(f"CUDA{i}" for i in range(n_gpu))
print("export CUDA_VISIBLE_DEVICES=" + shlex.quote(devices))
print("DEVICE_LIST=" + shlex.quote(device_list))
print("TENSOR_SPLIT=" + shlex.quote(pl["tensor_split"]))
print("OVERRIDE_TENSOR=" + shlex.quote(pl["override_tensor"]))
PY
)"

# Write dual-GPU scheduler control byte into working directory (read by dual_skip_pad.so)
RUN_STATE_DIR="${KISN_RUN_STATE_DIR:-/tmp/kisn-multigpu-state}"
mkdir -p "$RUN_STATE_DIR"
cd "$RUN_STATE_DIR"
python3 -c "open('schedule.byte', 'wb').write(bytes([$DUAL_SCHEDULE_BYTE]))"

# --- Runtime Environment ----------------------------------------------------
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="$CPU_THREADS"
export LD_LIBRARY_PATH="$BIN_DIR"
export LD_PRELOAD="${DUAL_SO}:${STRATA_HOST_SO}:${STRATA_CPU_SO}:${LIBM_SO}"
export Q397_STRATA_HOST_R117=1

# Host-DRAM cold-expert weight routing and staging
export GGML_SCHED_HOST_WEIGHT_PATTERN=_exps_cold
export GGML_SCHED_HOST_WEIGHT_LAYERS="0:0,21:1"
export LLAMA_COLD_PAD_NEGATIVE=1
export GGML_CUDA_HOST_COLD_WEIGHTS=1
export GGML_CUDA_HOST_COLD_STAGE=1
export GGML_CUDA_MMID_MMVQ_CHUNK=1
export GGML_CUDA_HOST_COLD_CACHE_MB="$COLD_CACHE_MIB"

if [ "$USE_UNIT_MOE" = "1" ]; then
    # R850b: int4 symmetric SVD sketch (50% VRAM, 98.8% energy) + DRAM cold Unit-MoE
    export GGML_CUDA_UNIT_MOE=1
    export GGML_CUDA_UNIT_MOE_INT4_SKETCH=1
    export GGML_CUDA_UNIT_MOE_SKETCH_DIR="$SKETCH_DIR"
    export GGML_CUDA_UNIT_MOE_HOT_INV="$HOT_INV_BIN"
    export GGML_CUDA_UNIT_MOE_K="$UNIT_MOE_K"
    export GGML_CUDA_UNIT_MOE_RANK="$UNIT_MOE_RANK"
    export GGML_CUDA_UNIT_MOE_COLD=1
    export GGML_CUDA_UNIT_MOE_COLD_INV="$COLD_INV_BIN"
    export GGML_CUDA_UNIT_MOE_COLD_K="$UNIT_MOE_K"
    export GGML_CUDA_UNIT_MOE_COLD_RANK="$UNIT_MOE_RANK"
fi

exec "$BIN_DIR/llama-server" \
    --model "$MODEL_GGUF" \
    --device "$DEVICE_LIST" \
    --split-mode layer \
    --tensor-split "$TENSOR_SPLIT" \
    --override-tensor "$OVERRIDE_TENSOR" \
    --n-gpu-layers "$GPU_LAYERS" \
    --fit off \
    --load-mode none \
    --lazy-mode off \
    --ctx-size "$CTX_TOKENS" \
    --batch-size "$BATCH_TOKENS" \
    --ubatch-size "$BATCH_TOKENS" \
    --parallel "$PARALLEL_SLOTS" \
    --cache-type-k f16 \
    --cache-type-v f16 \
    --flash-attn on \
    --threads "$CPU_THREADS" \
    --no-warmup \
    --no-context-shift \
    --jinja \
    --host "$LISTEN_HOST" \
    --port "$LISTEN_PORT" \
    --no-webui \
    --backend-sampling \
    --alias "KISNnoichigeki-MultiGPU-DeepSeek-V4.1"
