# KISNnoichigeki v2

**Kernel-Integrated Single-Node Inference & Multi-Model Compressed Orchestration for 510B–560B Sparse MoE Models**

*既存ハードウェア資源を最大限に活かす、510B〜560B 級スパース MoE モデル向けカーネル統合推論ランタイム ＆ マルチモデル圧縮オーケストレーション（単一 UMA ノード NVMe ストリーミング × 静音異種マルチ GPU 協調）*

![KISNnoichigeki v2 Architecture Poster](docs/KISNnoichigeki_v2_Poster.jpg)

---

## Why KISNnoichigeki? / 既存リソースの有効活用というアプローチ

Frontier sparse Mixture-of-Experts (MoE) models now exceed **500 GB** (e.g., official **DeepSeek-V4.1-Flash-1017**: 40 layers, 384 routed experts, top-6, $H=2304$, $D=5120$, plus a 64.5 GB Engram table). Serving them conventionally assumes homogeneous datacenter clusters (e.g., 8× H100 with 900 GB/s NVLink) and Tensor Parallelism (TP).

**KISNnoichigeki (Kernel-Integrated Single-Node Inference)** takes the opposite path: **maximizing existing, memory-constrained, and heterogeneous hardware** — such as a single swap-free unified-memory desktop workstation (**Lenovo ThinkStation PGX 1 TB model**, NVIDIA GB10, 117 GiB usable LPDDR5X UMA + single 1 TB NVMe SSD) or a university-lab fleet of mixed-generation GPUs (**2× RTX 3090 + 9× Tesla V100 over PCIe Gen3 x4 + host DRAM**) — without retraining the base model.

- **Single-Node UMA + NVMe Streaming**: Decomposes MoE offloading from whole experts (2,304 neurons) down to **individual FFN neurons (units)**, co-designing quantization, 4 KB NVMe page alignment, zero-copy DMA, and segmented CUDA Graphs to reach **14.59 tok/s avg / 16.63 tok/s peak (9/9 exact accuracy)** on a single GB10 (70–80% of physical hardware roofline).
- **Heterogeneous Multi-GPU + DRAM (No TP AllReduce Stall)**: Tensor Parallelism requires ~80 AllReduces per token and stalls on slow PCIe Gen3 x4 or mixed-generation GPUs. Layer + hot-expert placement transfers only **~10 KB/token** point-to-point across GPU boundaries, achieving **20.05–25.05 tok/s** single-user chat and **61.64–66.54 tok/s** multi-user concurrent serving (with full quality PASS) on recycled mixed GPUs, and extending naturally to small multi-node university lab clusters (10GbE / Thunderbolt / OCuLink).

---

## Core Technical Innovations / 技術的柱（GB10 単一 UMA と 異種マルチ GPU PC）

### A. Single-Node UMA Workstation (Lenovo ThinkStation PGX 1 TB / NVIDIA GB10)
1. **Engram Direct (`O_DIRECT + io_uring` + 2-way in-app cache)**: Eliminates sequential CPU `mmap` page faults on the 64.5 GB `engram_embd` table (`15 ms -> 0.45–0.61 ms/tok`, ~30× faster, 64× byte-exact verified).
2. **8,192 B (4 KB × 2 Page-Aligned) MXFP4-Down Zero-Copy DMA**: Repacks each unit (`gate + up + down`) from 10,576 B to exactly **8,192 B**, cutting NVMe read amplification by **−44%** (`14.3 KB -> 8.0 KB`), increasing cache slots by **+29%**, and DMA-ing directly into an `mlock`'d 2 MB-hugepage GPU arena (`7.27 µs/read`, 26% faster than registered-buffer + `memcpy`).
3. **2-Phase Shared-Expert Overlap + Segmented CUDA Graphs**: Splits `GGML_OP_UNIT_MOE` into `BEGIN`/`END` so GPU shared-expert compute (`ffn_shexp`) overlaps background NVMe reads, while capturing/replaying CUDA Graphs between `UNIT_MOE` boundaries (**−21.0 ms/tok** host overhead, bit-exact).
4. **Training-Free SVD Sketch (`__dp4a`) + Router-Weight-Proportional Two-Stage Fetching**: Computes all cache hits in top $M=768$ units while allocating NVMe miss reads proportionally to router weight $w_p$ ($M_{\text{demand}}=256, M_{\min}=64$), paired with sensitivity-aware mixed precision (`Q8_0` preserved on `attn_kv`, `attn_q_a`, and boundary layers `blk.0,1,38,39`; mid-36 dense matrices quantized to `Q4_K`).

### B. Discrete-GPU 3-Tier NVMe Streaming (`KISNnoichigeki v2 / R851c` — Official Lossless FP8-Down, No V100s)
5. **12,288 B (4 KB × 3 Page-Aligned) Lossless FP8-Down Pack + Compact Tier-1 VRAM**: Preserves **100% lossless official MXFP4 (`gate`/`up`) + FP8 E4M3 (`down`)** (`lossy = 0` across all 40 layers, layer-0 self-verify `max_gate = max_up = max_down = 0.0`) with zero-copy `O_DIRECT + io_uring` DMA into prefaulted 2 MB-hugepage `cudaHostRegisterMapped` DRAM (Tier-2), while storing compact **10,576 B** slots (zero wasted padding) inside discrete GPU VRAM (Tier-1).
6. **Dynamic Tier-1 VRAM GCLOCK + Zero-Copy DRAM Demotion + SM_86 FP8 LUT + Persistent Multi-Ring `io_uring`**: Dynamically promotes hot working-set units into Tier-1 VRAM (`31 GB` across 2× RTX 3090) via 1-shot bulk `cudaMemcpyAsync` + scatter kernel, demotes evicted VRAM units back to Tier-2 DRAM (`105 GB`) with zero copy, decodes FP8 E4M3 on Ampere (`SM_86`) via a 1 KB shared-memory 256-entry LUT (`0` mismatches, `rel_l2 = 3.85e-7`), and drives 2× NVMe RAID0 with a persistent 4-ring `io_uring` pool + `GAP=1` zero-waste coalescing (**15.77 tok/s avg / 18.58 tok/s peak, 9/9 exact, 12/12 natural stop** on 2× RTX 3090 with zero V100s!).

### C. Multi-Model Compressed Orchestration & On-Demand Streaming (`KISNnoichigeki v2 / R852c–R854`)
7. **Elastic Unit-Cache Arena (`kisn_elastic_arena.cuh`)**: Treats host RAM/UMA as a shared working-set cache across multiple 500B–560B specialist MoEs rather than static weight residency. Keeps each model's spine, SVD sketches, and pinned `core.bin` resident while `SIGUSR1` releases the dynamic GCLOCK arena back to Linux via `munlock + madvise(MADV_DONTNEED)` (**223 MiB freed in `26.92 ms`**, core 100% bit-exact preserved) and `SIGUSR2` / next inference unparks in **`0.01 ms`** under strict `MemAvailable` (`Swap = 0 B`) guards.
8. **Compressed Inter-Model Orchestration (`KISN-CS` + Prefix-KV Debate in `kisn_multimodel_router.py`)**: Unifies `always_hot` concurrent models, `elastic_standby` shared-RAM models, **`kisn-orchestra-auto`** (`fast` / `single` / `parallel` / `debate`), and **`kisn-orchestra-debate`** (2-round peer-review debate with `cache_prompt: true` Prefix-KV reuse + compact `KISN-CS` JSON state packets). Verified live across **GB10 560B `LingSante-3.1-flash-MXFP4`** and **quiet 7× V100 `Qwen4-35B-A3B-FP16`**: **68.5% Prefix-KV retention** (`f_keep=0.685`), **`1.91×` aggregate (`2.35×` peak) packet compression** (`1,650 B / 3,155 B`), automatic repetition stripping, and clinically accurate guideline synthesis.
9. **Multi-Architecture 560B Sub-Expert Streaming (`apply_lingsante_r853.py`, `build_lingsante_pack_r853.py`)**: Extends `GGML_OP_UNIT_MOE` + `R843` Segmented CUDA Graphs + `R854` Elastic Arena from `deepseek41` to `bailingmoe3` (**`inclusionAI/LingSante-3.1-flash-MXFP4`**, 560B / 25B active, 68 MoE layers `il=4..71`, `D=4096, H=1280, E=512, top-8`, exact per-layer `swiglu_clamp_exp`, 8 KB page-aligned pack + `rank=32` `dp4a` sketches), achieving **5.88–6.64 tok/s avg / 7.24 tok/s peak** on a single GB10 (`Swap = 0 B`, `MemAvailable = 22–29 GiB`).
10. **Quiet Legacy Multi-V100 High-Concurrency Planner (`R852b / R852c`)**: Profiling `llama-server` with `nsys` revealed 19.1 GB D2H checkpoint thrashing + 4.5 s `cudaHostRegister` overhead from default `--ctx-checkpoints 32 --cache-ram 8192` on recurrent hybrid layers. Eliminating checkpoint thrash (`-ctxcp 0 -cram 0 --no-cache-idle-slots -bs`) boosted `Qwen4-35B-A3B-FP16` on **7× quiet Tesla V100-SXM2** (zero RTX 3090s) by **4.39×** to **688.22 tok/s (`704.26 tok/s` decode-only)** at `C=128` (**59.6 tok/s** `B=1` AR, **77.2–80.3 tok/s** MTP `n_max=3`).
11. **Length-Adaptive 3-Tier Parallel Skeleton-of-Thought & SSE Keep-Alive (`v2.2.1 / R855–R856`)**: Controlled single-user benchmarks on quiet 7× V100 `Qwen4-35B-A3B-FP16` (256 experts, top-8) show why naive `B=128` single-chain Jacobi drops to **6.15 tok/s** (expert fan-out inflates step latency `10.5×` from `16.3 ms` to `170.5 ms` while unassisted AR accepts only `~1.06 tok/round`). Instead, **`kisn-parallel-sot`** automatically switches parallelism by target length on `-np 32 -c 65536` (`32 × 4 = 128`, matching the `mmf.cu` Volta Tensor Core + CUDA Graph limit): **Short (`max_tokens <= 256` or simple Q&A)** → `K=1` zero-plan MTP direct; **Medium (`~1K tok`)** → `K=3..8` single-stage parallel SoT (**124.0–141.6 tok/s**); **Long (`>=1.8K tok` / `4K` reports)** → `K=16` **2-stage hierarchical Tree-SoT** (4 chapters → 4×4 parallel sub-planning in `2.2–2.6 s` → 16 parallel leaves with chapter-scoped compact prefills, producing **5,463–5,810 tok** complete JP/EN design manuals at **131.6–136.9 tok/s wall-clock**, `1.93–2.01×` faster than sequential MTP, `bad_tails=0`, with 10 s SSE `: keep-alive` heartbeats).

### D. Heterogeneous Multi-GPU + DRAM PC (Threadripper PRO 3945WX + Mixed GPUs)
12. **Layer + Hot-Expert Placement (`~10 KB/tok` Boundary Transfer) + Host DRAM Cold Cache**: Avoids Tensor-Parallel AllReduce stalls across PCIe Gen3 x4 OCuLink and mixed-generation GPUs, delivering **20.05–25.05 tok/s** single-user chat and **66.54 tok/s** at 128 streams (`R781e`).
13. **`int4` Symmetric SVD Sketch (`__vsub4 + __dp4a`) + DRAM Cold Unit-MoE (`R850`)**: Halves sketch VRAM while preserving **98.8%** of `int8 rank=64` energy, restoring full quality on cramped 16 GB V100s and accelerating 64-stream concurrent serving to **61.64 tok/s (+5.3% vs `R781e`, Quality PASS)**.

---

## Verified Benchmark Results / 実測ベンチマーク

### 1. Single-Node UMA + Single NVMe (Lenovo ThinkStation PGX 1 TB Model — NVIDIA GB10, 117 GiB Usable LPDDR5X, Swap 0 B)
Official **DeepSeek-V4.1-Flash-1017 (MXFP4, 510 GB)** on an unseen 12-question mixed benchmark (GSM8K / MATH / Japanese open-ended, `temp=0`, `enable_thinking=False`):

| Experiment | Key Configuration | Gold Accuracy | Natural Stop | Avg Speed | Peak Speed | Status / Notes |
|---|---|---:|---:|---:|---:|---|
| Initial (`R822`) | Unit GPU prototype (FP8-down 10.6 KB) | — | — | 3.3 tok/s | 5.6 tok/s | Initial bring-up |
| Baseline (`R837`) | GCLOCK(4) + 2 MB hugepage (FP8-down) | 9/9 | — | 6.5–7.9 tok/s | 7.9 tok/s | Pre-optimization baseline |
| `R841` | + Engram Direct (`O_DIRECT + io_uring`) | 9/9 | 11/12 | 9.35 tok/s | 10.50 tok/s | Engram 15 ms → 0.45 ms |
| `R842` | + 2-phase `ffn_shexp` overlap | 9/9 | 11/12 | 9.88 tok/s | 11.40 tok/s | Bit-exact vs `R841` |
| `R843` | + Segmented CUDA Graph + `Q4_K` mix | 9/9 | 11/12 | 11.79 tok/s | 13.73 tok/s | −21.0 ms/tok host overhead |
| **`R846a` (Best Pure AR)** | **+ 8 KB MXFP4-down Zero-Copy DMA + `W_DEMAND=1` (`M=768, D=256`, 72 GiB cache)** | **9/9** | **11/12** | **14.59 tok/s** | **16.63 tok/s** (17.86 window) | **Recommended (`2.0×` vs `R837`, `4.4×` vs `R822`)** |
| `R847a` (Ablation) | Boundary 4 layers `Q4_K` + `M=512` | 6/9 ❌ | 6/12 | 14.45 tok/s | 17.24 tok/s | Rejected (quality collapse) |
| `R847b` (Ablation) | `ngram-simple` speculation | 7/9 ❌ | 11/12 | 13.37 tok/s | 15.79 tok/s | Rejected (451 graph recaptures) |
| `R847c` (Ablation) | `R846a` + `FAST_PASS1=1` per-miss `atomicAdd` | 9/9 | 12/12 | 12.10 tok/s | 13.98 tok/s | Proved block-reduce +20.6% faster |
| `R848a` (Ablation) | `DIRECT_ARENA=0` + `M=640` | 7/9 ❌ | 9/12 | 14.11 tok/s | 15.46 tok/s | Proved zero-copy DMA 26% faster |
| `R849a` (Ablation) | Distilled DSpark (`n_max=2`, 64 GiB cache) | 7/9 | 9/12 | 12.04 tok/s | 14.95 tok/s | Held-out `slot_top1` 27.3%→58.2%, but 1,666 recaptures + 3.5× SSD reads |

> **Hardware Roofline (`prof-r846`, Nsight Systems)**: Pure-AR GPU busy time on GB10 (273 GB/s LPDDR5X) is **45.16 ms/tok** (22.1 tok/s hardware ceiling), plus 12–15.8 ms/tok unhidden single-NVMe tail latency. `R846a` reaches **70–80%** of the physical roofline with **9/9 exact accuracy**.

### 2. Discrete-GPU 3-Tier NVMe Streaming (`KISNnoichigeki v2 / R851` — RTX 3090 ×1–2, No V100s)
Official **DeepSeek-V4.1-Flash-1017** (**100% lossless FP8-down 12 KB pack + all-layer `Q8_0` Dense/Attention** — higher precision than GB10 `R846a`!) on the exact same 12-question unseen benchmark (`temp=0`, `enable_thinking=False`), running on **Threadripper PRO 3945WX + 128 GiB DDR4 (123 GiB usable) + RTX 3090 ×1–2 (PCIe Gen4 x16, NVLink `NV4`) + 2× Lexar NM790 RAID0 (DRAM-less)**:

| Experiment | Hardware & Cache Config | Precision (Expert / Dense) | Gold Accuracy | Natural Stop | Avg Speed | Peak Speed | Total Hit |
|---|---|---|---:|---:|---:|---:|---:|
| `R851` (2Q smoke) | 1× RTX 3090 (7.5 GB static VRAM + 80 GB DRAM) | Lossless FP8-down / All `Q8_0` | 2/2 | 2/2 | 12.73 tok/s | 13.12 tok/s | 84.0% |
| `R851b-v2` | 2× RTX 3090 (31 GB dynamic VRAM + 80 GB DRAM) | Lossless FP8-down / All `Q8_0` | 9/9 | 11/12 | 14.95 tok/s | 17.39 tok/s (18.52 win) | 83.0% |
| **`R851c` (Best v2)** | **2× RTX 3090 (31 GB dyn VRAM + 105 GB DRAM + persistent 4-ring `io_uring` + `GAP=1`)** | **Lossless FP8-down / All `Q8_0`** | **9/9** | **12/12** | **15.77 tok/s** | **18.58 tok/s** | **85.3%** |

> **Bottleneck Diagnosis (`R851c` telemetry)**: Dynamic Tier-1 VRAM GCLOCK dropped GPU + PCIe time from `47 ms/tok` (1× 3090) → `35 ms/tok` (2× 3090 static) → **`22 ms/tok` (~45 tok/s GPU+PCIe ceiling)**. On the existing 2× DRAM-less NVMe RAID0, exposed 12 KB random read time is `25–52 ms/tok` (`GAP=1` cut SSD I/O ops by **−25%**, `40.68M units -> 30.71M I/Os` with zero wasted bytes). Pairing this engine with DRAM-equipped local Gen4/Gen5 NVMe arrays directly eliminates the FTL L2P bottleneck.

### 3. Heterogeneous Multi-GPU + DRAM & Legacy Single-GPU PC
Evaluated on **AMD Ryzen Threadripper PRO 3945WX (12C/24T) + GIGABYTE MC62-G41-00 + 128 GiB DDR4 (123 GiB usable, 4/8 DIMMs) + 2× RTX 3090 (24 GB, PCIe x16) + 9× Tesla V100-SXM2 (16 GB, PCIe Gen3 x4 via OCuLink) + 2× NVMe RAID0 (7.3 TB)** (Ubuntu Linux 6.17, `pcie_aspm=off pci=pcie_bus_perf iommu=pt`; DeepSeek-V4.1-Flash-1017 IQ3-mixed):

| Configuration | Mode | Single-Chat (`1 stream`) | Multi-User Concurrent Serving (aggregate) | Quality Gate (`391` / `水`) |
|---|---|---:|---:|---|
| 11-GPU + DRAM (`R781e` / `r817-b1-nodraft`) | Pure AR (hot VRAM + cold DRAM) | **20.05–25.05 tok/s** (`C=4`: 30.57) | `C=16 / 64 / 128`: **57.46 / 58.56 / 66.54 tok/s** | **PASS** |
| **11-GPU + DRAM + `R850b` Conc (`int4 r=32, K=768`)** | **`int4` SVD sketch (VRAM + DRAM Cold Unit-MoE)** | **18.93 tok/s** (`C=4`: 30.58) | **`C=16 / 64`: 49.41 / 61.64 tok/s (+5.3% vs `R781e`)** | **PASS** |
| 11-GPU + DRAM + `R850a` (`VRAM DSpark, n_max=2`) | 100% 3090×2 VRAM DSpark (`COLD_CACHE=256 MiB`) | **22.80–23.67 tok/s** (`width_real`; 16.31 long JP) | `C=4`: 22.19 tok/s | **PASS** |
| 11-GPU + DRAM + `R850b` Chat (`int4 r=32 + VRAM DSpark`) | `int4` Unit-MoE + 3090×2 VRAM DSpark | **21.20–22.61 tok/s** (`width_real`; 16.45 long JP) | `C=4`: 22.51 tok/s | **PASS** |
| 11-GPU + DRAM + `R817` (`int8 r=16, K=256`) | Legacy low-rank `int8` hot Unit-MoE | — | `C=16 / 64 / 128`: 61.96 / 68.98 / 76.59 tok/s | **FAIL** (`r=16` too low) |
| Single RTX 3090 + 55 GB DRAM + SSD (`R805`) | CPU-driven unit streaming (no DSpark) | **8.38 tok/s avg** (9.70 peak) | — | **10/10 exact** |
| Single RTX 3090 + 55 GB DRAM + SSD + DSpark (`R806`) | CPU-driven unit streaming + 3090 VRAM DSpark | **4.33 tok/s avg** (6.9 peak) | — | **9/9 exact** |

### 4. Multi-Model Compressed Orchestration & 560B `LingSante-3.1-flash` (`KISNnoichigeki v2 / R852c–R854`)

| Model / Mode | Hardware & Runtime | Verified Quality Gate | Measured Throughput / Latency | Memory & Safety |
|---|---|---|---|---|
| **`LingSante-3.1-flash-MXFP4` (560B / 25B active)** | Single GB10 (`56 GB` Elastic GCLOCK, `M=448/160`, `rank=32 dp4a`, `69` Segmented Graphs, `341 GiB` 8 KB pack) | **PASS** (`17*23=391`, `water→水`, EN/JP STEMI & pharmacology clinical reasoning) | **5.88–6.64 tok/s avg** / **7.24 tok/s peak** (`71.4→74.7%` hit rate warming) | `MemAvailable 22–29 GiB`, **`Swap = 0 B`** |
| **`Qwen4-35B-A3B-FP16` (`R852b/c`)** | Quiet 7× Tesla V100-SXM2 (`-lm none -lzm off -ctxcp 0 -cram 0 -bs`, zero RTX 3090s) | **PASS** (`391` / `水` / JP & EN synthesis) | `B=1`: **59.6 tok/s** AR (**78.3** MTP) · `C=16/64/128`: **282.7 / 550.5 / 688.2 tok/s** (**704.3** decode) | V100 `32–38°C`, RTX 3090 `0%` |
| **`kisn-orchestra-auto`** | GB10 560B + Quiet 7× V100 35B (`:18306`) | **PASS** (`fast` → Qwen4; `single` clinical → 560B LingSante) | Plan: **724–873 ms** · `fast` total **1.00 s** · `single` 560B medical **32.7 s** | Open WebUI `:8097` HTTP 200 |
| **`kisn-orchestra-debate` (`KISN-CS` + Prefix KV)** | 2-round parallel peer review (560B LingSante ↔ 35B Qwen4) + consensus synthesis | **PASS** (ESC 2021 / ACC-AHA 2023 / SDCEP 2024 warfarin dental extraction consensus) | **`1.91×` avg (`2.35×` max) KISN-CS compression** (`1,650 B / 3,155 B`), **68.5% Prefix-KV reuse**, synth `10.96 s` | `Swap = 0 B`, `MemAvailable 22.1 GiB` |
| **`R854` Elastic Arena (`SIGUSR1`/`SIGUSR2`)** | Linux `mlock` core + `MADV_DONTNEED` dynamic arena (`test_kisn_elastic_arena.cpp`) | **PASS** (core 4,096 slots bit-exact preserved) | Park **26.92 ms** (`223 MiB` freed) · Unpark **0.01 ms** · Router switch **10.26 ms** | `MemAvailable` HTTP 503 fail-safe PASS |

### 5. Single-User Parallel Decoding on Sparse MoE (`v2.2 / R855–R856`, Quiet 7× V100 `Qwen4-35B-A3B-FP16`)
Comparing single-user parallel decoding strategies on the same **quiet 7× Tesla V100-SXM2** (`-sm layer`, 256 routed experts, top-8, zero RTX 3090s, `temp=0`):

| Method | Configuration | Step / Wall Latency | Single-User Effective Speed | Quality / Notes |
|---|---|---:|---:|---|
| Pure AR (`R855` / `R856`) | `-sm layer`, `W=1` | `16.3 ms/step` | **59.4–61.4 tok/s** | `391` / `水` PASS (baseline) |
| Speculative MTP (`R855`) | `draft-mtp`, `n_max=2` | ~26 ms/step | **74.51 tok/s** avg (`78.4` EN / `76.4` Code / `68.7` JP) | `58–75%` draft acc, PASS |
| **Speculative MTP (`R855` Winner)** | **`draft-mtp`, `n_max=3`** | ~32 ms/step | **77.21 tok/s** avg (**`80.33`** EN / **`79.94`** Code / **`71.37`** JP) | `41–52%` draft acc, deployed live |
| Speculative MTP (`R855` Ablation) | `n_max=4` / `n_max=6` | higher verify cost | `71.15` / `59.18 tok/s` | Geometric acceptance decay beyond `n_max=3` |
| `B=128` 1-User Jacobi (`R856` Negative) | `W128-plain` / `W128-island32` | **`170.5–172.9 ms/round`** | **6.13–6.15 tok/s** (`W=16`: `21.92 tok/s`) | 256-expert fan-out (`10.5×` cost) vs `1.06 tok/round` |
| **`kisn-parallel-sot` (`v2.2` JP)** | **6 parallel sections + MTP (`-np 8`)** | **`12.41 s` wall** (`plan 1.53 s`) | **124.75 tok/s wall** (`142.35` parallel phase; **`1.72×` vs MTP**) | `1,545 tok`, 0 subheadings, 0 mid-sentence cutoffs |
| **`kisn-parallel-sot` (`v2.2` EN SSE)** | **6 parallel sections + MTP (`-np 8`)** | **`9.03 s` wall** (**TTFT `0.86 s`**) | **141.55 tok/s wall** (**`2.10×` vs MTP**, **`2.31×` vs AR**) | `1,278 tok`, `direct` gate `17*23=391` PASS |
| **`kisn-parallel-sot` Long JP (`v2.2.1`)** | **2-stage Tree-SoT (4×4=16 slots, `-np 32` + MTP)** | **`44.16 s` wall** (`plan 2.62 s`) | **131.64 tok/s wall** (`139.96` parallel; **`1.93×` vs MTP**) | **`5,810 tok`** (~11K JP chars), `12/16` EOS, `bad_tails=0` |
| **`kisn-parallel-sot` Long EN (`v2.2.1`)** | **2-stage Tree-SoT (4×4=16 slots, `-np 32` + MTP)** | **`39.90 s` wall** (`plan 2.20 s`) | **136.92 tok/s wall** (`144.92` parallel; **`2.01×` vs MTP**) | **`5,463 tok`** (~26K EN chars), `13/16` EOS, `bad_tails=0` |

> **Key Architectural Takeaways**: (1) Unlike dense FP16 models where increasing `B=1 → 128` amortizes a fixed weight read, Sparse MoE (`E=256, top-8`) suffers **expert fan-out** (`3B → ~35B` active weights read from HBM2 across `B=128`), so single-chain speculation peaks at `n_max=3` while independent parallel sections (`kisn-parallel-sot`) turn 100% of slot output into useful tokens. (2) Scoping hierarchical leaf prompts to chapter siblings cuts 24-slot prefill bloat by ~7× (`40,320 → ~5,000` tokens, `+68%` wall-clock gain). (3) With `llama-server --spec-type draft-mtp`, per-slot serial drafting caps multi-slot aggregate decode near `~145 tok/s` across `K=7..16` (preserving `77–80 tok/s` `K=1` latency), whereas disabling MTP unlocks pure-AR `283–688 tok/s` batch throughput (`R852c`) for massive non-interactive batch workloads.

---

## Repository Structure / リポジトリ構成

Start with **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** for a newcomer-friendly reading order, glossary, data-flow diagrams, and unit-test commands.

- [`docs/KISNnoichigeki_v2_Poster.jpg`](docs/KISNnoichigeki_v2_Poster.jpg) & [`docs/KISNnoichigeki_Poster.png`](docs/KISNnoichigeki_Poster.png) — 1-page visual architecture & benchmark posters (v2 multi-model compressed orchestration + v1 single-node breakdown).
- [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) — Human-readable codebase map, glossary, data flow, and verification checklist.
- [`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md) — End-to-end GB10 build, 8 KB MXFP4-down repacking, benchmarking, and Open WebUI guide.
- [`paper/KISNnoichigeki_Paper.md`](paper/KISNnoichigeki_Paper.md) — Full technical paper (Japanese + English Abstract, `nsys` roofline, heterogeneous multi-GPU analysis, negative results, related work vs. PHOTON / PowerInfer-2 / Strata / vLLM).
- [`patches/gb10/`](patches/gb10/) — Complete single-node UMA streaming patch chain (`R822` base hook + header, offline GGUF/pack/SVD-sketch builders `R819`/`R823`, `R841`–`R845` optimizations, 8 KB repacker, mixed-precision requantizer, `unit_gpu_r845.cu`, and standalone unit test `test_down_mxfp4_r844.cu`, `rel_l2 = 1.960e-7`).
- [`patches/v2_discrete/`](patches/v2_discrete/) — **KISNnoichigeki v2 (`R851c`) discrete-GPU 3-tier NVMe streaming engine**: 12 KB page-aligned lossless FP8-down pack builder (`build_fp8down_12k_pack_r851.py`, `lossy=0` across all 40 layers), multi-GPU discrete 3-tier CUDA runtime (`unit_gpu_r851.cu`: compact 10,576 B dynamic Tier-1 VRAM GCLOCK + zero-copy DRAM demotion + SM_86 256-entry FP8 LUT + `int4` symmetric SVD sketch + persistent multi-ring `io_uring` pool), standalone 3-in-1 CUDA unit test (`test_unit_gpu_v2_r851.cu`, `rel_l2 = 3.85e-7` & `2.70e-7`), and 12-question evaluation harness (`run_quality_r851.py`).
- [`patches/multimodel/`](patches/multimodel/) — **KISNnoichigeki v2 (`R853–R854` & `v2.2`) multi-model compressed orchestration, Parallel-SoT & 560B streaming**: elastic unit-cache arena controller (`kisn_elastic_arena.cuh`, `SIGUSR1` park / `SIGUSR2` unpark, `test_kisn_elastic_arena.cpp`), opt-in GB10 UMA patcher (`apply_elastic_multimodel_r854.py`), `bailingmoe3` 560B spine converter / 8 KB pack+sketch builder / patcher (`convert_lingsante_spine_r853.py`, `build_lingsante_pack_r853.py`, `apply_lingsante_r853.py`), zero-dependency OpenAI router + `kisn-orchestra-auto` + `kisn-orchestra-debate` (`KISN-CS` + Prefix KV) + **`kisn-parallel-sot`** (Skeleton-of-Thought parallel section expansion + 10 s SSE keep-alive: `kisn_multimodel_router.py`, `test_kisn_multimodel_router.py`), and sample config (`multimodel_gb10_example.json`).
- [`patches/multi_gpu/`](patches/multi_gpu/) — Complete heterogeneous multi-GPU + DRAM patch set: host-cold VRAM cache (`apply_cold_cache_r777.py`), `ggml-cuda` hook & header (`apply_unit_moe_r817.py`, `unit_moe_r817.cuh`), hot/cold inverse map generators (`gen_hot_inv_r817.py`, `gen_cold_inv_r850.py`), `int4`-sketch VRAM + DRAM cold Unit-MoE kernel (`unit_moe_r850.cu`), standalone unit test (`test_unit_moe_int4_r850.cu`, `rel_l2 = 2.336e-7`), and dual-GPU scheduler preload sources (`dual/`).
- [`scripts/build_gb10_r845.sh`](scripts/build_gb10_r845.sh) — One-shot GB10 patch-and-build script (`R822 -> R841 -> R842 -> R843 -> R845`).
- [`scripts/serve_gb10_webui.sh`](scripts/serve_gb10_webui.sh) — Verified `R846a` GB10 server launcher (swap-free memory guard).
- [`scripts/serve_multigpu_webui.sh`](scripts/serve_multigpu_webui.sh) — Verified heterogeneous multi-GPU + DRAM server launcher (`USE_UNIT_MOE=0` pure AR / `USE_UNIT_MOE=1` `R850b` `int4` Unit-MoE).
- [`scripts/kisn_webui_proxy.py`](scripts/kisn_webui_proxy.py) — Lightweight OpenAI-compatible proxy for Open WebUI (strips auto-injected built-in `tools` and optionally sets `enable_thinking=False`).
- [`scripts/kisn_visualizer.py`](scripts/kisn_visualizer.py) / [`scripts/kisn_multigpu_visualizer.py`](scripts/kisn_multigpu_visualizer.py) / [`scripts/kisn_live_monitor.py`](scripts/kisn_live_monitor.py) — Zero-dependency real-time web & terminal telemetry visualizers (live NVMe 8 KB DMA / IOPS, UMA Swap=0 B, 11-GPU hardware deck, 24-thread CPU spectrum, and interactive streaming chat).
- [`scripts/dspark_distill_r849.py`](scripts/dspark_distill_r849.py) & `scripts/dspark_*` — Complete single-node DSpark distillation suite (`dspark_torch_r768.py`, `dspark_data_r768.py`, `dspark_dump_r768.cpp`, `dspark_eval_r768.py`, `deepseek41_dspark_export_official_r830.py`).

---

## Quick Start (Single-Node GB10 + Open WebUI) / クイックスタート

See [`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md) for full build and 8 KB repacking steps. Once built:

```bash
# 1. Start the R846a GB10 inference server (72 GiB unit cache, ~24 GiB RAM free on 117 GiB UMA)
KISN_WORKDIR=/path/to/deepseek41-work PORT=18305 bash scripts/serve_gb10_webui.sh

# 2. Start the lightweight Open WebUI proxy (strips auto-injected tools, instant replies)
KISN_UPSTREAM=http://127.0.0.1:18305 KISN_LISTEN_PORT=18306 python3 scripts/kisn_webui_proxy.py

# 3. Start Open WebUI (no login, background auto-tasks disabled for -np 1)
docker run -d --name kisn-open-webui --network host \
  -e PORT=8097 -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False \
  -e ENABLE_TITLE_GENERATION=False -e ENABLE_TAGS_GENERATION=False \
  -e ENABLE_FOLLOW_UP_GENERATION=False -e ENABLE_AUTOCOMPLETE_GENERATION=False \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:18306/v1 -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

Then open `http://<YOUR_HOST>:8097/` in your browser.

---

## Roadmap (v2 Multi-Model Orchestration & Future Work) / ロードマップ（v2 複数モデル・オーケストレーション）

- **Multi-Specialist Compressed MoE Orchestration (`KISNnoichigeki v2`)**: Expand `kisn-orchestra-auto` and `kisn-orchestra-debate` (`KISN-CS` compressed state packets + Prefix-KV reuse) across additional domain-specialized 500B+ MoE models behind a single local OpenAI endpoint, sharing local UMA/RAM via elastic working-set arenas (`kisn_elastic_arena.cuh`).
- **Latent / KV-Space Direct Multi-Model Debate (v3 Research Direction)**: Move beyond compressed JSON state packets (`KISN-CS`) toward direct shared-KV specialist switching (shared spine + swappable domain MoE unit packs) and lightweight cross-model KV projectors for heterogeneous local models.
- **Cross-Architecture Sub-Expert Streaming (`bailingmoe3` / `deepseek41` / future MoEs)**: Extend 8 KB / 12 KB page-aligned zero-copy unit streaming and training-free SVD sketches across emerging hybrid linear-attention + sparse-MoE architectures (`apply_lingsante_r853.py`).
- **NVLink `NV4` Dual-Slot PCIe & Fixed-$T$ Speculative Verification**: Overlap dual PCIe Gen4 x16 transfers across local NVLink and pair segmented CUDA Graphs with two-slot fixed-$T$ caching and batch-union unit deduplication.
- **`Q8_0` Engram Upgrade**: Upgrade the 197B Engram lookup table from `Q2_K` (64.5 GB) to near-lossless `Q8_0` (~209 GB, 272 B/row — still fits in a single 4 KB `O_DIRECT` sector).

---

## Development Provenance & Acknowledgements / 開発体制と謝辞

This entire software system was built **100% through vibe coding** — under the human author's architectural direction, hardware constraints, experimental hypotheses, and strict correctness/quality verification — in collaboration with three generations of AI coding agents. We gratefully acknowledge each collaborator's contribution in chronological order:

*本ソフトウェアシステムは、著者のアーキテクチャ方針・実験設計・品質検証のもと、完全に **vibe coding** によって開発されました。開発初期から公開に至るまで協働した 3 つの AI コーディングエージェント、および基盤オープンソースコミュニティに深く感謝いたします。*

1. **OpenAI Codex**: Authored the majority of the foundational system — Strata host/CPU/GPU offloading, heterogeneous multi-GPU placement and cold-weight caching, early unit-level SVD streaming kernels, Engram Direct foundations, and extensive experimental harnesses.
2. **Anthropic Claude**: Contributed intermediate architecture exploration, multi-GPU pipeline refinement, debugging, and optimization iterations.
3. **Google DeepMind Antigravity (Gemini)**: Carried out the final integration, profiling, and release phase — GB10 8 KB zero-copy DMA (`R846a`), official DSpark distillation and bottleneck diagnosis (`R849a`), heterogeneous 11-GPU `int4` symmetric SVD sketch + DRAM cold Unit-MoE (`R850a`/`R850b`), live Open WebUI integration, technical poster, paper authoring, readability cleanup, and open-source packaging.
4. **Upstream Open-Source Community**: Built upon [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp) and evaluated on the open-weights **DeepSeek-V4.1-Flash-1017** model.

---

## License

MIT License — see [`LICENSE`](LICENSE).
