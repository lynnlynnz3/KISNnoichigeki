# KISNnoichigeki — GB10 Reproduction & Deployment Guide

This guide walks through reproducing the **R846a** configuration (**14.59 tok/s average / 16.63 tok/s peak, 9/9 exact accuracy**) on a single **NVIDIA GB10** (117 GiB Unified Memory, Swap 0 B, single NVMe SSD) serving the unmodified 510 GB **DeepSeek-V4.1-Flash-1017 (MXFP4)** model.

## Prerequisites

- Hardware: **Lenovo ThinkStation PGX (1 TB NVMe model)** — NVIDIA GB10 (CC 12.1a), 117 GiB usable UMA (Swap 0 B), single 1 TB NVMe SSD (916 GiB usable; >= 600 GiB free during conversion, final footprint ~420 GiB after 8 KB repacking).
- Software: CUDA Toolkit 12.8+, `liburing-dev`, Python 3.10+ (`numpy`, `gguf`), CMake + Ninja, Docker (for Open WebUI).
- Base `llama.cpp` tree supporting DeepSeek-V4.1 (`src/models/deepseek41.cpp`).

> **Swap-Free Memory Safety Rule**: On swap-free 117 GiB nodes, keep `MemAvailable >= 20 GiB`. With the 8 KB MXFP4-down pack, `UNIT_CACHE_GB=72` stores 8.79M units while maintaining ~24 GiB free RAM.

---

## Step 1: Apply Opt-In Patches (`R822 -> R845`) & Build

You can run the all-in-one build script [`scripts/build_gb10_r845.sh`](../scripts/build_gb10_r845.sh):

```bash
export KISN_WORKDIR=/path/to/deepseek41-work
KISN_LLAMA_SRC=/path/to/llama.cpp-deepseek41 \
KISN_BUILD_DIR="$KISN_WORKDIR/build-r845" \
CUDA_ARCH=121a \
CUDATOOLKIT_ROOT=/usr/local/cuda-13.0 \
  bash scripts/build_gb10_r845.sh
```

Or apply each stage step by step:

```bash
export LLAMA_SRC=/path/to/llama.cpp-deepseek41

# 1. Base R822 unit_gpu op registration + header
cp patches/gb10/unit-gpu-r822.cuh "$LLAMA_SRC/ggml/src/ggml-cuda/unit-gpu-r822.cuh"
python3 patches/gb10/apply_unit_gpu_r822.py "$LLAMA_SRC"

# 2. Engram Direct (O_DIRECT + io_uring + 2-way cache)
python3 patches/gb10/apply_engram_direct_r841.py "$LLAMA_SRC"

# 3. 2-phase shared-expert overlap (UNIT_MOE_BEGIN -> ffn_shexp -> UNIT_MOE_END)
python3 patches/gb10/apply_overlap_shexp_r842.py "$LLAMA_SRC"

# 4. Segmented CUDA Graph capture/replay
python3 patches/gb10/apply_segment_graph_r843.py "$LLAMA_SRC"

# 5. Router-weight-proportional M_demand + 8 KB zero-copy DMA kernel
python3 patches/gb10/apply_r845_wdemand.py "$LLAMA_SRC"
cp patches/gb10/unit_gpu_r845.cu "$LLAMA_SRC/ggml/src/ggml-cuda/unit-gpu-r822.cu"

# 6. Build with liburing + CUDA
cmake -S "$LLAMA_SRC" -B "$KISN_WORKDIR/build-r845" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121a -DGGML_NATIVE=ON \
  -DCMAKE_CXX_STANDARD_LIBRARIES=-luring -DCMAKE_CUDA_STANDARD_LIBRARIES=-luring
cmake --build "$KISN_WORKDIR/build-r845" --target llama-server llama-cli -j
```

## Step 2: Offline Data Preparation (GGUF, Unit Pack, SVD Sketches)

If starting from official DeepSeek-V4.1-Flash-1017 safetensors:

```bash
# 1. Convert official safetensors -> 44-shard GGUF (expert holes for unit-pack runtime)
python3 patches/gb10/convert_official_r819.py "$OFFICIAL_DIR" "$KISN_WORKDIR/gguf" --expert-holes

# 2. Build initial per-layer unit pack + SVD rank-128 sketches
python3 patches/gb10/build_mxfp4_pack_r819.py "$OFFICIAL_DIR" "$ORDER_PACK_DIR" "$KISN_WORKDIR/pack"
python3 patches/gb10/build_sketches_r823.py "$OFFICIAL_DIR" "$KISN_WORKDIR/sketch"
```

## Step 2: Unit-Test the 8 KB MXFP4-Down Kernel (Before Full Model)

```bash
nvcc -O3 patches/gb10/test_down_mxfp4_r844.cu -o /tmp/test_down_mxfp4
/tmp/test_down_mxfp4
# Expected: rel_l2 ~ 1.96e-7 PASS
```

## Step 3: Mixed-Precision GGUF & 8 KB Page-Aligned Pack Conversion

1. **Sensitivity-aware mixed precision** (keeps `blk.0, 1, 38, 39`, `attn_kv`, `attn_q_a` in **Q8_0**; quantizes mid-36 layers' 6 large dense matrices to **Q4_K**):
   ```bash
   python3 patches/gb10/requant_mix_r843.py \
     "$KISN_WORKDIR/gguf" "$KISN_WORKDIR/gguf-q4k-mix"
   ```
2. **8,192 B (4 KB × 2) MXFP4-down unit repacking** (always back up the original FP8 pack first!):
   ```bash
   python3 patches/gb10/repack_down_mxfp4_r844.py \
     "$KISN_WORKDIR/pack" --inplace
   # Verifies mean_rel_l2 < 0.06 per layer and shrinks 349 GiB -> 270 GiB
   ```

## Step 4: Launch Interactive Chat Server + Open WebUI

```bash
# Terminal 1: llama-server (R846a configuration)
KISN_WORKDIR="$KISN_WORKDIR" \
KISN_BIN="$KISN_WORKDIR/build-kisn/bin" \
KISN_MODEL="$KISN_WORKDIR/gguf-q4k-mix/DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00044.gguf" \
PORT=18305 \
bash scripts/serve_gb10_webui.sh

# Terminal 2: OpenAI proxy (strips Open WebUI auto-tools & optional thinking disable)
KISN_UPSTREAM=http://127.0.0.1:18305 \
KISN_LISTEN_PORT=18306 \
KISN_DISABLE_THINKING=1 \
KISN_STRIP_TOOLS=1 \
python3 scripts/kisn_webui_proxy.py

# Terminal 3: Open WebUI container
docker run -d --name kisn-open-webui --network host \
  -e PORT=8097 -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False \
  -e ENABLE_TITLE_GENERATION=False -e ENABLE_TAGS_GENERATION=False \
  -e ENABLE_FOLLOW_UP_GENERATION=False -e ENABLE_AUTOCOMPLETE_GENERATION=False \
  -e ENABLE_SEARCH_QUERY_GENERATION=False -e ENABLE_RETRIEVAL_QUERY_GENERATION=False \
  -e WEBUI_NAME="KISNnoichigeki (GB10)" \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:18306/v1 \
  -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

Open `http://<YOUR_HOST>:8097/` in a browser. The first query warms up the 72 GB unit cache and segmented CUDA Graphs; steady-state interactive generation runs at **14–17 tok/s**.
