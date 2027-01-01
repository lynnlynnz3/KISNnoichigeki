#!/bin/bash
# ============================================================================
# KISNnoichigeki — Single-Node UMA (NVIDIA GB10) Chat Server Launcher (R846a)
# ============================================================================
# Responsibilities (責務):
#   - Launch `llama-server` with the verified R846a pure-AR configuration:
#       * 8,192 B (4 KB x 2 page-aligned) MXFP4-down zero-copy O_DIRECT DMA
#       * Engram Direct (O_DIRECT + io_uring + 256 MB 2-way in-app cache)
#       * 2-phase shared-expert overlap (UNIT_MOE BEGIN -> ffn_shexp -> END)
#       * Segmented CUDA Graphs (replays between UNIT_MOE boundaries)
#       * Router-weight-proportional demand fetch (M=768 hits, M_demand=256 misses)
#       * 72 GiB unit cache on 117 GiB swap-free UMA (~24 GiB MemAvailable guard)
#
# Out of scope (扱わないこと):
#   - Building llama.cpp or repacking 8 KB unit files (see docs/REPRODUCTION_GB10.md).
#
# Usage (使い方):
#   KISN_WORKDIR=/path/to/deepseek41-work PORT=18305 bash scripts/serve_gb10_webui.sh
# ============================================================================
set -eu

# --- Paths (must set KISN_WORKDIR or KISN_GB10_WORKDIR) ---------------------
WORKDIR="${KISN_GB10_WORKDIR:-${KISN_WORKDIR:?Set KISN_WORKDIR to your model/pack workdir}}"
BIN_DIR="${KISN_GB10_BIN:-$WORKDIR/build-r845/bin}"
MODEL_GGUF="${KISN_GB10_MODEL:-$WORKDIR/gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-00001-of-00044.gguf}"

# --- Server & Memory-Safety Parameters (named constants with units) ---------
LISTEN_HOST="${HOST:-0.0.0.0}"
LISTEN_PORT="${PORT:-18305}"
CTX_TOKENS="${CTX_TOKENS:-8192}"
BATCH_TOKENS=32
CPU_THREADS=2
PARALLEL_SLOTS=1

# On 117 GiB swap-free GB10, 72 GiB unit cache keeps >= 20 GiB MemAvailable.
UNIT_CACHE_GIB="${UNIT_CACHE_GB:-72}"
UNIT_TOP_M=768              # Cache-hit neuron budget per active expert
UNIT_DEMAND_M=256           # Mean NVMe miss budget per active expert (weighted)
UNIT_DEMAND_MIN_M=64        # Floor per expert so minor routed experts stay accurate
SKETCH_RANK=64              # Low-rank SVD sketch dimension (cut from rank-128 file)
ENGRAM_CACHE_MIB=256        # 2-way in-app cache for 64.5 GB Engram table
REPORT_INTERVAL_TOKENS=4000 # Periodic runtime stats logging interval

# --- CUDA & Runtime Environment ---------------------------------------------
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$BIN_DIR"

# Unit-level GPU/SSD streaming engine (patches/gb10/unit_gpu_r845.cu)
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_PACK="$WORKDIR/pack"
export LLAMA_UNIT_GPU_SKETCH="$WORKDIR/sketch"
export LLAMA_UNIT_GPU_CORE="$WORKDIR/core.bin"
export LLAMA_UNIT_GPU_CACHE_GB="$UNIT_CACHE_GIB"
export LLAMA_UNIT_GPU_M="$UNIT_TOP_M"
export LLAMA_UNIT_GPU_M_DEMAND="$UNIT_DEMAND_M"
export LLAMA_UNIT_GPU_W_DEMAND=1
export LLAMA_UNIT_GPU_M_MIN="$UNIT_DEMAND_MIN_M"
export LLAMA_UNIT_GPU_RANK="$SKETCH_RANK"
export LLAMA_UNIT_GPU_PROJ_DP4A=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_UNIT_GPU_PF_EXPERTS=0   # Single NVMe: prefetch contends with demand reads
export LLAMA_UNIT_GPU_REPORT="$REPORT_INTERVAL_TOKENS"

# Engram Direct O_DIRECT + io_uring loader (patches/gb10/apply_engram_direct_r841.py)
export LLAMA_ENGRAM_DIRECT=1
export LLAMA_ENGRAM_CACHE_MB="$ENGRAM_CACHE_MIB"

# Segmented CUDA Graphs between UNIT_MOE nodes (patches/gb10/apply_segment_graph_r843.py)
export GGML_CUDA_GRAPH_SEGMENTS=1

exec "$BIN_DIR/llama-server" \
    -m "$MODEL_GGUF" \
    -ngl 99 \
    -ot "_exps=CPU,engram_embd=CPU" \
    -fa on \
    -t "$CPU_THREADS" \
    -c "$CTX_TOKENS" \
    -b "$BATCH_TOKENS" \
    -ub "$BATCH_TOKENS" \
    --jinja \
    -lm mmap \
    --no-warmup \
    --host "$LISTEN_HOST" \
    --port "$LISTEN_PORT" \
    --webui \
    -np "$PARALLEL_SLOTS" \
    --alias "KISNnoichigeki-GB10-DeepSeek-V4.1"
