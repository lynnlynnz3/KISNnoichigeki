# KISN-Visual-EP — Universal Heterogeneous Multi-GPU FP16 Visual & Video Engine

[🇯🇵 日本語 (Japanese)](README_JA.md) · [Back to KISNnoichigeki](../../README.md)

**`kisn-visual-ep`** is an open-source (MIT) **universal multi-GPU FP16 Tensor Core inference engine & driver package** for frontier image and video generation models (`HunyuanImage-3.0` 80B MoE, `Wan 2.2` 27B Dual-Expert Video MoE, `FLUX.1` 12B DiT) on heterogeneous commodity GPU rigs (e.g., **`6× Tesla V100-SXM2-16GB` via OCuLink + `2× RTX 3090 24GB` = `144 GiB` VRAM, `662–676 TFLOPS` sustained FP16 Tensor Core**).

Built as a **shared engine core with thin adapters for every app**:
- **OpenAI Images & Video Compatible HTTP API** (`POST /v1/images/generations`, `POST /v1/videos/generations`, `GET /v1/engine/topology`, `POST /v1/engine/configure`) — works with Open WebUI, custom apps, and remote clients.
- **ComfyUI Custom Node Pack** (`comfyui_kisn_visual_ep/`) — drop-in nodes with user-selectable GPU list, presets (`auto`, `max_speed`, `balanced_vram`, `low_vram`, `custom`), dtype (`auto`, `fp16`, `bf16`), and local or remote HTTP execution.
- **CLI & Python SDK** (`python -m kisn_visual_ep topology | bench | serve`).

---

## Key Features
1. **Topology-Aware Auto-Detection & ECC Health Filter**: Automatically enumerates all GPUs in strict `PCI_BUS_ID` order, detects uncorrected ECC errors or busy GPUs, and excludes unhealthy cards automatically.
2. **Automatic Volta (`sm_70`) FP16 Tensor Core Protection**: Automatically selects native `FP16` Tensor Core + fused CUTLASS `EFFICIENT_ATTENTION` whenever any `sm_70` (Tesla V100) / `sm_75` GPU is present — avoiding BF16 software-emulation collapse and FlashAttention-2 `sm_80+` crashes.
3. **User-Selectable Configuration**: Defaults to `auto` while letting users pick exact GPU indices (`--gpus`), presets (`auto`, `max_speed`, `balanced_vram`, `low_vram`, `custom`), or explicit `ep_size`, `cfg_parallel`, `context_parallel`, and `dtype` via CLI, HTTP API, or ComfyUI nodes.
4. **How Many GPUs Do You Need?**
   - **2+ GPUs**: Near-zero-comm **CFG Parallel (`×2`)** delivers **`1.60×–1.86×`** immediate speedup.
   - **4+ GPUs (`64 GiB+`)**: Eliminates the 32 GB VRAM CPU/DRAM offload cliff on 27B video MoEs (`Wan 2.2` FP16 ≈ 54 GB).
   - **8 GPUs (`128–144 GiB`)**: Sweet spot on PCIe/OCuLink — splits 64-expert 80B MoEs cleanly (`8 experts/GPU`, 0 offload) and runs 4 concurrent CFG=2 image groups.
   - **12+ GPUs**: Auto-splits into Data-Parallel 4–8 GPU groups to avoid PCIe All-to-All saturation.

---

## Real End-to-End Video Generation: `Wan 2.2` 27B MoE on `6× Tesla V100 16GB` ONLY (Zero RTX 3090, `31–37°C` Quiet)

![Wan 2.2 27B MoE Real Frame Generated on 6x Tesla V100 16GB Only](samples/keyframe_start_f000.png)

*Real MP4 generated via live `POST /v1/videos/generations` on `6× V100 16GB` (`PCI 0,1,2,3,6,7`, `96 GiB VRAM`, **zero DiT CPU offload**, RTX 3090 `PCI 4,8` strictly idle at `0% util / 29–32°C`): [Download MP4 (`385 KB`, 832×480, 33f, 24 steps)](samples/shinkansen_v100x6_480p_33f.mp4) · [Middle Frame](samples/keyframe_middle_f016.png) · [End Frame](samples/keyframe_end_f032.png) · [Raw Metrics JSON](samples/metrics_v100x6_480p_33f.json)*
- **Checkpoint**: `Wan-AI/Wan2.2-T2V-A14B-Diffusers` (27B MoE: High-Noise 14B + Low-Noise 14B FP16 resident across 6 V100s `10.1–12.1 GiB` each + FP32 tiled VAE, fused CUTLASS `EFFICIENT_ATTENTION`, 2-way lockstep CFG wave pipelining).
- **Measured Wall Time**: `491.47 s` (`encode=55.43 s`, `denoise=410.75 s` @ `17.1 s/step`, `vae=22.27 s`), `nan_check_passed = true`, V100 temps `31–37°C`.

---

## Live Verified Benchmarks on Orchestra (`~$5,000` Used PC: `6× V100 16GB + 2× RTX 3090`, `144 GiB` VRAM)

- **Gate-1 Numerical Parity (`4/4 PASS`)**:
  - 8-GPU Heterogeneous MoE Expert Parallel (`FP16` vs `FP32` ref): **`cos = 1.000000`**
  - 4-GPU Fused `sm_70` Context Parallel Attention (`FP16` vs `FP32` ref): **`cos = 1.000000`**
  - 2-GPU Concurrent CFG Parallel vs sequential: **`max_abs_err = 0.000000`**
- **Measured Aggregate FP16 Tensor Core (`4096³` GEMM)**: **`662.0–676.1 TFLOPS`** (`6× V100`: `87.9–96.4 TFLOPS` each; `2× RTX 3090`: `63.2 TFLOPS` each)

| Model (Full FP16, Zero-Offload) | Parallel Plan | Measured Layer Latency | Projected Gen Time | Published RTX 5090 (32 GB + DRAM) Ref | Speedup vs 5090 Ref | Raw Log |
|---|---|---:|---:|---:|---:|---|
| **HunyuanImage-3.0** (80B MoE, 64 exp) | **EP=8** (`8 exp/GPU`, 8 GPUs) | **`62.39 ms`** / layer | **8-step Distil: `15.97 s`**<br/>**20-step CFG: `79.85 s`** | 4-bit 8-step: `30–56 s`<br/>FP16 20-step offload: `180–420 s` | **`1.9×–3.5×` (Distil)**<br/>**`2.25×` (20-step)** | [`hunyuan_8gpu.json`](benchmarks/bench_visual_ep_hunyuan_8gpu.json) |
| **Wan 2.2** (27B Video MoE, 720p/81f, 40s) | **CFG=2 × PP=4** (`CP=1`, zero K/V copy)<br/>`2× 3090` stage / `6× V100` stage | **`203.38 ms`** (`1.86×` scaling)<br/>`470.51 ms` (`1.60×` scaling) | **`400.3 s` (6.7 min)** (3090 stage)<br/>`926.1 s` (15.4 min) (V100 stage) | RTX 5090 32 GB + DRAM thrash: `1,080–1,500 s` (`18–25 min`) | **`1.30×–3.00×`**<br/>*(Zero DRAM offload!)* | [`wan22_3090.json`](benchmarks/bench_visual_ep_wan22_cfg2_3090.json) · [`wan22_v100.json`](benchmarks/bench_visual_ep_wan22_cfg2_v100.json) |
| **FLUX.1-dev** (12B DiT, 1024², 28s) | **CFG=2 × DP=4** (`2× 3090` / 8 GPUs) | **`19.54 ms`** (`1.70×` scaling) | **`10.4 s`** (1 image)<br/>**`~3.8 s/img`** (4-way DP batch) | RTX 5090 32 GB: `~5.5–7.0 s` (1 image) | **`1.7×` batch throughput** | [`flux_3090.json`](benchmarks/bench_visual_ep_flux_cfg2_3090.json) |

> **Honest PCIe / OCuLink Engineering Finding**: On `Wan 2.2` (`seq_len = 16,384`), splitting Q across 4 OCuLink PCIe 3.0 x4 GPUs (`CP=4`, [`wan22_8gpu.json`](benchmarks/bench_visual_ep_wan22_8gpu.json)) spent `~300 ms/layer` broadcasting `335 MiB` of K/V (`689.6 ms/layer`), whereas **Pipeline-sharding layers across 4 GPUs per CFG half (`CFG=2 × PP=4, CP=1`)** eliminates per-layer K/V copies completely (`203.4–470.5 ms/layer`, `1.60×–1.86×` clean CFG scaling!).

---

## Quick Start

```bash
# 1. Inspect detected GPUs & preview all user-selectable presets
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_visual_ep topology --model hunyuan_image_3_80b_moe

# 2. Run live multi-GPU FP16 benchmark on your own hardware
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_visual_ep bench --model hunyuan_image_3_80b_moe --preset auto

# 3. Launch Universal OpenAI-compatible HTTP Engine with Real Wan 2.2 27B Preloaded (6x V100 only!)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,6,7 \
  python3 -m kisn_visual_ep serve --host 0.0.0.0 --port 18500 --dtype fp16 \
  --checkpoint-dir /path/to/Wan2.2-T2V-A14B-Diffusers --preload

# 4. Install into ComfyUI
ln -s /path/to/kisn-visual-ep/comfyui_kisn_visual_ep /path/to/ComfyUI/custom_nodes/ComfyUI-KISN-Visual-EP
```
