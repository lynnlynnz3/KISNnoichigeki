# Case Studies & Verified Benchmarks / ケーススタディと実測ベンチマーク集

All results below are end-to-end measurements recorded with explicit correctness/quality gates (`temp=0`, unseen math/reasoning/JP-EN checks, `Swap = 0 B` on UMA). Negative ablations are preserved transparently alongside winning configurations.

*本ページでは、単一 GB10（UMA）・離散 RTX 3090・異種 11-GPU・静穏マルチ V100（3レプリカ Data-Parallel 含む）における全ケーススタディと実測ベンチマーク（陰性対照実験を含む）をまとめています。技術設計と外部導入技術の区分は [`docs/CORE_TECHNOLOGY.md`](CORE_TECHNOLOGY.md) を参照してください。*

---

## Case Study 1: Single-Node UMA + Single NVMe (510B `DeepSeek-V4.1-Flash-1017` on NVIDIA GB10)

**Hardware**: Lenovo ThinkStation PGX 1 TB model (NVIDIA GB10, 117 GiB usable LPDDR5X UMA @ 273 GB/s, single 1 TB NVMe SSD, `Swap = 0 B`).  
**Benchmark**: Unseen 12-question mixed suite (GSM8K / MATH / Japanese open-ended, `temp=0`, `enable_thinking=False`).

| Experiment | Key Configuration | Gold Accuracy | Natural Stop | Avg Speed | Peak Speed | Status / Notes |
|---|---|---:|---:|---:|---:|---|
| Initial (`R822`) | Unit GPU prototype (FP8-down 10.6 KB) | — | — | 3.3 tok/s | 5.6 tok/s | Initial bring-up |
| Baseline (`R837`) | GCLOCK(4) + 2 MB hugepage (FP8-down) | 9/9 | — | 6.5–7.9 tok/s | 7.9 tok/s | Pre-optimization baseline |
| `R841` | + Engram Direct (`O_DIRECT + io_uring`) | 9/9 | 11/12 | 9.35 tok/s | 10.50 tok/s | Engram 15 ms → 0.45 ms |
| `R842` | + 2-phase `ffn_shexp` overlap | 9/9 | 11/12 | 9.88 tok/s | 11.40 tok/s | Bit-exact vs `R841` |
| `R843` | + Segmented CUDA Graph + `Q4_K` mix | 9/9 | 11/12 | 11.79 tok/s | 13.73 tok/s | −21.0 ms/tok host overhead |
| **`R846a` (Best Pure AR)** | **+ 8 KB MXFP4-down Zero-Copy DMA + `W_DEMAND=1` (`M=768, D=256`, 72 GiB cache)** | **9/9** | **11/12** | **14.59 tok/s** | **16.63 tok/s** (17.86 win) | **Recommended (`2.0×` vs `R837`, `4.4×` vs `R822`)** |
| `R847a` (Ablation) | Boundary 4 layers `Q4_K` + `M=512` | 6/9 ❌ | 6/12 | 14.45 tok/s | 17.24 tok/s | Rejected (quality collapse) |
| `R847b` (Ablation) | `ngram-simple` speculation | 7/9 ❌ | 11/12 | 13.37 tok/s | 15.79 tok/s | Rejected (451 graph recaptures) |
| `R847c` (Ablation) | `R846a` + `FAST_PASS1=1` per-miss `atomicAdd` | 9/9 | 12/12 | 12.10 tok/s | 13.98 tok/s | Proved block-reduce +20.6% faster |
| `R848a` (Ablation) | `DIRECT_ARENA=0` + `M=640` | 7/9 ❌ | 9/12 | 14.11 tok/s | 15.46 tok/s | Proved zero-copy DMA 26% faster |
| `R849a` (Ablation) | Distilled DSpark (`n_max=2`, 64 GiB cache) | 7/9 | 9/12 | 12.04 tok/s | 14.95 tok/s | `slot_top1` 27.3%→58.2%, but 1,666 recaptures + 3.5× SSD reads |

> **Hardware Roofline (`prof-r846`, Nsight Systems)**: Pure-AR GPU busy time on GB10 (273 GB/s LPDDR5X) is **45.16 ms/tok** (22.1 tok/s ceiling), plus 12–15.8 ms/tok unhidden single-NVMe tail latency. `R846a` achieves **70–80%** of physical roofline with **9/9 exact accuracy**.

---

## Case Study 2: Discrete-GPU 3-Tier NVMe Streaming (`R851c` — Lossless FP8-Down on 2× RTX 3090)

**Hardware**: Threadripper PRO 3945WX + 128 GiB DDR4 (123 GiB usable) + 1–2× RTX 3090 (PCIe Gen4 x16, NVLink `NV4`, zero V100s) + 2× Lexar NM790 RAID0 (DRAM-less).  
**Precision**: **100% lossless official FP8-down 12 KB pack + all-layer `Q8_0` Dense/Attention** (higher precision than GB10 `R846a`).

| Experiment | Hardware & Cache Config | Precision (Expert / Dense) | Gold Accuracy | Natural Stop | Avg Speed | Peak Speed | Total Hit |
|---|---|---|---:|---:|---:|---:|---:|
| `R851` (2Q smoke) | 1× RTX 3090 (7.5 GB static VRAM + 80 GB DRAM) | Lossless FP8-down / All `Q8_0` | 2/2 | 2/2 | 12.73 tok/s | 13.12 tok/s | 84.0% |
| `R851b-v2` | 2× RTX 3090 (31 GB dynamic VRAM + 80 GB DRAM) | Lossless FP8-down / All `Q8_0` | 9/9 | 11/12 | 14.95 tok/s | 17.39 tok/s (18.52 win) | 83.0% |
| **`R851c` (Best v2)** | **2× RTX 3090 (31 GB dyn VRAM + 105 GB DRAM + 4-ring `io_uring` + `GAP=1`)** | **Lossless FP8-down / All `Q8_0`** | **9/9** | **12/12** | **15.77 tok/s** | **18.58 tok/s** | **85.3%** |

> **Telemetry Diagnosis**: Dynamic Tier-1 VRAM GCLOCK cut GPU+PCIe time from `47 ms/tok` (1× 3090) → `35 ms/tok` (2× 3090 static) → **`22 ms/tok` (~45 tok/s GPU+PCIe ceiling)**. `GAP=1` coalescing cut NVMe I/O ops by **−25%** (`40.68M units -> 30.71M I/Os`) with zero wasted bytes.

---

## Case Study 3: Heterogeneous 11-GPU + Host DRAM PC (`R781e` / `R850a–b`)

**Hardware**: Threadripper PRO 3945WX + 128 GiB DDR4 + 2× RTX 3090 (PCIe x16) + 9× Tesla V100-SXM2 (16 GB, PCIe Gen3 x4 OCuLink) + 2× NVMe RAID0 (7.3 TB).  
**Model**: DeepSeek-V4.1-Flash-1017 (IQ3-mixed).

| Configuration | Mode | Single-Chat (`1 stream`) | Multi-User Concurrent Serving | Quality Gate (`391` / `水`) |
|---|---|---:|---:|---|
| 11-GPU + DRAM (`R781e`) | Pure AR (hot VRAM + cold DRAM) | **20.05–25.05 tok/s** (`C=4`: 30.57) | `C=16 / 64 / 128`: **57.46 / 58.56 / 66.54 tok/s** | **PASS** |
| **11-GPU + DRAM + `R850b` Conc (`int4 r=32, K=768`)** | **`int4` SVD sketch (VRAM + DRAM Cold Unit-MoE)** | **18.93 tok/s** (`C=4`: 30.58) | **`C=16 / 64`: 49.41 / 61.64 tok/s (+5.3% vs `R781e`)** | **PASS** |
| 11-GPU + DRAM + `R850a` (`VRAM DSpark, n_max=2`) | 100% 3090×2 VRAM DSpark | **22.80–23.67 tok/s** (`width_real`; 16.31 long JP) | `C=4`: 22.19 tok/s | **PASS** |
| 11-GPU + DRAM + `R850b` Chat (`int4 r=32 + DSpark`) | `int4` Unit-MoE + 3090×2 VRAM DSpark | **21.20–22.61 tok/s** (`width_real`; 16.45 long JP) | `C=4`: 22.51 tok/s | **PASS** |
| 11-GPU + DRAM + `R817` (`int8 r=16, K=256`) | Legacy low-rank `int8` hot Unit-MoE | — | `C=16 / 64 / 128`: 61.96 / 68.98 / 76.59 tok/s | **FAIL** (`r=16` too low) |
| Single RTX 3090 + 55 GB DRAM + SSD (`R805`) | CPU-driven unit streaming (no DSpark) | **8.38 tok/s avg** (9.70 peak) | — | **10/10 exact** |
| Single RTX 3090 + 55 GB DRAM + SSD + DSpark (`R806`) | CPU-driven unit streaming + DSpark | **4.33 tok/s avg** (6.9 peak) | — | **9/9 exact** |

---

## Case Study 4: Multi-Model Compressed Orchestration & 560B `LingSante-3.1-flash` (`R853–R854`)

| Model / Mode | Hardware & Runtime | Verified Quality Gate | Measured Throughput / Latency | Memory & Safety |
|---|---|---|---|---|
| **`LingSante-3.1-flash-MXFP4` (560B / 25B active)** | Single GB10 (`56 GB` Elastic GCLOCK, `M=448/160`, `rank=32 dp4a`, `69` Segmented Graphs, `341 GiB` 8 KB pack) | **PASS** (`17*23=391`, `water→水`, EN/JP STEMI & clinical pharmacology) | **5.88–6.64 tok/s avg** / **7.24 tok/s peak** (`71.4→74.7%` hit warming) | `MemAvailable 22–29 GiB`, **`Swap = 0 B`** |
| **`kisn-orchestra-auto`** | GB10 560B + Quiet Multi-V100 35B (`:18306`) | **PASS** (`fast` → Qwen4; `single` clinical → 560B LingSante) | Plan: **724–873 ms** · `fast` total **1.00 s** · `single` 560B medical **32.7 s** | Open WebUI `:8097` + Visualizer `:8098` |
| **`kisn-orchestra-debate` (`KISN-CS` + Prefix KV)** | 2-round parallel peer review (560B LingSante ↔ 35B Qwen4) + consensus synthesis | **PASS** (ESC 2021 / ACC-AHA 2023 / SDCEP 2024 warfarin dental extraction consensus) | **`1.91×` avg (`2.35×` max) KISN-CS compression** (`1,650 B / 3,155 B`), **68.5% Prefix-KV reuse**, synth `10.96 s` | `Swap = 0 B`, 10 s SSE keep-alive |
| **`R854` Elastic Arena (`SIGUSR1`/`SIGUSR2`)** | Linux `mlock` core + `MADV_DONTNEED` dynamic arena (`test_kisn_elastic_arena.cpp`) | **PASS** (core 4,096 slots bit-exact preserved) | Park **26.92 ms** (`223 MiB` freed) · Unpark **0.01 ms** · Router switch **10.26 ms** | `MemAvailable` HTTP 503 fail-safe PASS |

---

## Case Study 5: Quiet Multi-V100 Single-User Parallel Decoding & 3-Replica Data-Parallel MXFP4 (`R852c` / `R855` / `R856` / `R857` / `v2.3`)

**Hardware**: Quiet Tesla V100-SXM2-16GB cards only (zero RTX 3090s, 35–42 °C), upstream `llama.cpp` (`a9d9b7e`, Volta `SM_70` `mmf.cu` Tensor Core + `fattn-mma-f16` + `GATED_DELTA_NET` + CUDA Graphs).  
**Model**: `Qwen4-35B-A3B` (`qwen4exp`, 41 layers, 256 routed experts top-8, 31 Gated DeltaNet + 10 Full-Attn).

### 5A. FP16 (7× V100) vs. MXFP4_MOE (2× / 4× / 7× V100) — Single-Stream & Batch

| Configuration | V100s Used | Quality (`391`/`水`) | `B=1` Single-Stream Avg | EN / Code / JP | `C=128` Aggregate | Notes |
|---|---:|:---:|---:|---|---:|---|
| FP16 Pure AR (`R855`/`R856`) | 7 | PASS | 59.4–61.4 tok/s | — | — | `16.3 ms/step`, 6 PCIe hops |
| FP16 + MTP `n_max=3` (`R855`) | 7 | PASS | 77.21 tok/s | 80.3 / 79.9 / 71.4 | — | Best single-chain FP16 (`n=4`: 71.2, `n=6`: 59.2) |
| FP16 `C=128` (`R852c`) | 7 | PASS | — | — | 688.2 tok/s | `704.3` decode-only (`4.39×` via `-ctxcp 0 -cram 0`) |
| FP16 `B=128` 1-User Jacobi (`R856` Negative) | 7 | — | **6.13–6.15 tok/s** | (`W=16`: 21.92) | — | `170.5 ms/round` (`10.5×` expert fan-out) vs `1.06 tok/round` |
| **MXFP4_MOE Pure AR (`R857`)** | **2 (`0,1`)** | **PASS** | **90.67 tok/s** | 90.8 / 90.9 / 90.3 | — | Only 1 PCIe hop (`+48%` over 7× FP16 AR!) |
| **🏆 MXFP4_MOE + MTP-Q8 `n_max=3` (`R857`)** | **2 (`0,1`)** | **PASS** | **105.70 tok/s** | **106.3 / 110.2 / 100.5** | — | **`+37%` faster than 7× FP16 MTP using 3.5× fewer GPUs** |
| MXFP4_MOE + MTP-Q8 `n_max=3` (`R857`) | 4 / 7 | PASS | 100.66 / 101.49 tok/s | 101.2–100.6 / 104.3–105.9 | — | Extra PCIe hops slightly reduce `B=1` vs 2× V100 |
| **🏆 MXFP4_MOE `C=128` (`R857`)** | **7** | **PASS** | — | — | **747.6 tok/s** | `16,384 tok` in `21.92 s` (`+8.6%` vs FP16) |

### 5B. Single-User Parallel Tree-SoT: Single-Process (`-np 32`) vs. 3-Replica Data-Parallel (`3 × 2× V100` behind `kisn_dp_load_balancer.py`)

| Task | Runtime Setup | Tokens | Wall Time (incl. Plan) | **1-User Wall Speed** | Parallel Phase | Quality / Balance |
|---|---|---:|---:|---:|---:|---|
| JP 1K Guide (6–7 sec) | 1× 7V100 FP16 (`-np 8/32`, MTP) | 1,534–1,545 | 12.37–12.41 s | 124.0–124.8 tok/s | 142.4–146.5 tok/s | `bad_tails=0` |
| EN 1K Guide (6 sec, SSE) | 1× 7V100 FP16 (`-np 8`, MTP) | 1,278 | 9.03 s (TTFT 0.86 s) | 141.55 tok/s | ~156 tok/s | `direct` gate `391` PASS |
| Long JP/EN 4K (16-way Tree-SoT) | 1× 7V100 FP16 (`-np 32`, MTP) | 5,463–5,810 | 39.90–44.16 s (`plan 2.2–2.6s`) | 131.6–136.9 tok/s | 140.0–144.9 tok/s | Per-slot serial MTP caps 1-proc near `~145 tok/s` |
| **🏆 `B=1` Single Code (`v2.3`)** | **3-Replica `2× V100` MXFP4+MTP-Q8** | **384** | **3.81 s** | **100.73 tok/s** | — | `gate='391'` PASS, 10.9–12.7 GiB/V100 |
| **🏆 JP 1K Guide (6 sec, `v2.3`)** | **3-Replica `2× V100` MXFP4+MTP-Q8** | **1,516** | **5.57 s** (`plan 1.06 s`) | **272.37 tok/s** | **336.55 tok/s** | **`2.20×` over 1-proc FP16** |
| **🏆 EN 1K Guide (6 sec, `v2.3`)** | **3-Replica `2× V100` MXFP4+MTP-Q8** | **1,527** | **5.02 s** (`plan 0.63 s`) | **304.46 tok/s** | **348.42 tok/s** | **>300 tok/s wall for 1 user!** |
| **🏆 EN 4K Manual (16-way Tree-SoT, `v2.3`)** | **3-Replica `2× V100` MXFP4+MTP-Q8** | **5,043** (~25K chars) | **16.81 s** (`plan 1.30 s`) | **300.04 tok/s** | **325.21 tok/s** | **`15/16` natural EOS**, 13/12/12 exact LB split, 0 errors |

---

## Case Study 6: Single-Node NVIDIA GB10 (`SM_121a`, CUDA 13.2) — `Qwen4-35B-A3B` (`R858`)

**Turnkey Reproduction Package**: [`benchmarks/gb10-qwen4-35b/README.md`](../benchmarks/gb10-qwen4-35b/README.md)  
**Hardware**: Single Lenovo ThinkStation PGX (NVIDIA GB10, `SM_121a`, 117 GiB LPDDR5X @ 273 GB/s, `Swap = 0.0 GiB`).  
**Quality Gate**: Every configuration verified **PASS** on `17*23=391`, `water→水`, and GSM8K (`$18`).

| Configuration | Quantization | Single-Stream (`B=1`) Avg | EN / Code / JP | Multi-Stream Aggregate | Notes |
|---|---|---:|---|---:|---|
| Pure AR (`MXFP4_SPEED`) | MoE `MXFP4` + Dense `Q8_0` + `output=Q4_K` | 63.07 tok/s | 62.4 / 63.3 / 63.6 | — | `Q8_0` DeltaNet/HC/Attn still read `~1.9 GiB/tok` |
| MTP `n=3` (`MXFP4_SPEED`) | MoE `MXFP4` + Dense `Q8_0` + `output=Q4_K` | 81.72 tok/s | 75.8 / 83.9 / 85.5 | — | `+14.0%` over `output=Q8_0` (`71.67 tok/s`) |
| **Pure AR (`ALL4BIT`)** | **MoE `MXFP4` + All Dense/SSM/HC/Output `Q4_K` (`4.37 bpw`)** | **79.28 tok/s** | 79.3 / 79.1 / 79.4 | — | **`+25.7%`** AR speedup vs `MXFP4_SPEED` (`graphs reused = 868`) |
| **`MTP n=1` (`ALL4BIT`)** | **`ALL4BIT` + `MTP 4.41 bpw`** | **99.60 tok/s** | 96.3 / **101.5** / **101.0** | — | `77–87%` acceptance (`mean len = 1.77–1.87`) |
| **🏆 `MTP n=2` (`ALL4BIT`)** | **`ALL4BIT` + `MTP 4.41 bpw`** | **100.07 tok/s** | 95.9 / **110.1** / 94.2 | — | **`>100 tok/s` `B=1` in pure `llama.cpp`**, `48–68%` acc |
| `MTP n=3` / `n=4` (`ALL4BIT`) | `ALL4BIT` + `MTP 4.41 bpw` | 90.54 / 84.37 tok/s | 85.1–79.4 / 104.4–95.1 | — | Expert fan-out + decay makes `n=2` the GB10 optimum |
| `C=4` / `C=8` (`ALL4BIT`) | `ALL4BIT` (`4.37 bpw`) | — | — | **172.11** / **252.46 tok/s** | `C=4` beats typical Q8 4-stream (~98.6) by `+75%` |
| `C=16` (`ALL4BIT`) | `ALL4BIT` (`4.37 bpw`) | — | — | **333.90 tok/s** | `2,048 tok` in `6.13 s` |
| **🏆 `C=32` (`ALL4BIT`)** | **`ALL4BIT` (`4.37 bpw`)** | — | — | **421.65 tok/s** | **`4,096 tok` in `9.71 s`** (`+83%` over 230 tok/s single-GB10 reports) |

> **Diagnosis (`B=1` vs. Custom NVFP4 Engines)**: Quantizing all DeltaNet/HC/Attention linear weights to `Q4_K` (`ALL4BIT`, `4.37 bpw` — matching NVFP4 `4.50 bpw`) boosted `llama.cpp` `SM_121a` single-stream to **`100.07 tok/s` (`110.1` Code)** and `C=32` to **`421.65 tok/s`**. Specialized Blackwell W4A4 NVFP4 engines (e.g., Infernix `124–136 tok/s` `B=1`) remain ~20–35% faster on `B=1` because `llama.cpp` does not yet use fused native Blackwell `tcgen05` W4A4 kernels for `qwen4exp`.

---

## See Also
- **[`CORE_TECHNOLOGY.md`](CORE_TECHNOLOGY.md)** — Separation of original KISNnoichigeki core technologies vs. adopted upstream building blocks.
- **[`CODE_GUIDE.md`](CODE_GUIDE.md)** — Codebase reading order and unit-test commands.
- **[`../README.md`](../README.md)** — Project overview & Quick Start.
