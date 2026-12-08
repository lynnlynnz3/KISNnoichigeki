# Core Technologies & Adopted Foundations / コア技術と外部導入技術の整理

This document explicitly separates **KISNnoichigeki's original architectural & kernel contributions** from **upstream open-source foundations and published algorithms** that we integrated or adapted.

*本ページでは、**KISNnoichigeki 独自のコア技術** と、**既存オープンソース・先行研究から導入・応用した技術要素** の境界を明確に整理します。実測ベンチマークとハードウェア別ケーススタディは [`docs/CASE_STUDIES_AND_BENCHMARKS.md`](CASE_STUDIES_AND_BENCHMARKS.md) を参照してください。*

---

## 1. Original Core Technologies / KISNnoichigeki 独自コア技術

### 1.1 Sub-Expert Unit-Level NVMe Zero-Copy DMA (`R819` / `R822` / `R844` / `R846a` / `R853`)
- **Problem**: Conventional MoE offloading transfers whole experts (thousands of neurons, several MB per miss), wasting NVMe bandwidth and cache capacity on neurons whose post-activation contribution is near zero.
- **KISN Innovation**: Decomposes MoE weights to **individual FFN neurons (units: `gate + up + down`)** and co-designs quantization with NVMe 4 KB physical page alignment:
  - **8,192 B (4 KB × 2) MXFP4-Down Pack (`R844`/`R846a`, `R853`)**: Repacks each unit from 10,576 B to exactly 8,192 B (`-44%` NVMe read amplification: `14.3 KB -> 8.0 KB`), boosting cache slot capacity by `+29%` and DMA-ing directly from NVMe (`O_DIRECT + io_uring`) into an `mlock`'d 2 MB-hugepage GPU/UMA arena (`7.27 µs/read`, zero staging `memcpy`).
  - **12,288 B (4 KB × 3) Lossless FP8-Down Pack (`R851c`)**: Preserves 100% lossless official MXFP4 (`gate`/`up`) + FP8 E4M3 (`down`) (`lossy=0` across all 40 layers) on NVMe/DRAM while storing compact **10,576 B** slots (zero wasted padding) inside discrete GPU VRAM.
  - **Cross-Architecture Extension (`R853`)**: Generalized from `deepseek41` (510B) to `bailingmoe3` (`LingSante-3.1-flash-MXFP4`, 560B, 68 MoE layers, exact per-layer `swiglu_clamp_exp`).

### 1.2 Two-Phase `GGML_OP_UNIT_MOE` + Shared-Expert Overlap + Segmented CUDA Graphs (`R842` / `R843`)
- **Problem**: Synchronous host-side NVMe reads inside a MoE layer break single-graph CUDA Graph capture and stall GPU compute.
- **KISN Innovation**: Splits `GGML_OP_UNIT_MOE` into `BEGIN` and `END` boundaries so GPU shared-expert computation (`ffn_shexp`) overlaps background NVMe `io_uring` completion, while capturing/replaying **Segmented CUDA Graphs** across all non-I/O regions between `UNIT_MOE` boundaries (`-21.0 ms/tok` host launch overhead, bit-exact verified).

### 1.3 Training-Free SVD Unit Sketch (`__dp4a` / `__vsub4`) & Router-Weight-Proportional Fetching (`R823` / `R845` / `R850`)
- **Problem**: Predicting which individual neurons inside an activated expert matter most without loading full weights from SSD/DRAM.
- **KISN Innovation**:
  - **Training-Free Low-Rank SVD Sketch (`rank=32` `int8` / `int4` symmetric)**: Scores candidate units directly on GPU via `__dp4a` (and `__vsub4 + __dp4a` for `int4` on cramped 16 GB V100s, halving sketch VRAM while retaining `98.8%` of `int8 rank=64` energy).
  - **Two-Stage `W_DEMAND` Allocation (`R845`)**: Computes all cache hits inside top-$M$ candidate units (Pass 0), then allocates scarce NVMe miss reads ($M_{\text{demand}}$, floor $M_{\min}$) proportionally to the router weight $w_p$ of each active expert (Pass 1).

### 1.4 Engram Direct (`R841`)
- **Problem**: 64.5 GB sparse `engram_embd` lookup tables suffer ~15 ms/tok sequential Linux `mmap` page-fault stalls under memory pressure.
- **KISN Innovation**: Replaces `mmap` with direct `O_DIRECT + io_uring` reads paired with an in-app 2-way cache (`15 ms -> 0.45–0.61 ms/tok`, ~30× speedup, 64× byte-exact verified).

### 1.5 Discrete-GPU 3-Tier Dynamic VRAM GCLOCK & Zero-Copy DRAM Demotion (`R851c`)
- **Problem**: Static VRAM pinning cannot adapt to shifting topic working sets across 510B models on discrete GPUs (e.g., 2× RTX 3090).
- **KISN Innovation**: Combines dynamic Tier-1 VRAM GCLOCK promotion (1-shot bulk `cudaMemcpyAsync` + scatter kernel), zero-copy Tier-1→Tier-2 DRAM demotion, Ampere `SM_86` 1 KB shared-memory 256-entry FP8 E4M3 LUT (`0` mismatches, `rel_l2 = 3.85e-7`), and a persistent 4-ring `io_uring` pool with `GAP=1` zero-waste coalescing (`-25%` SSD I/O ops).

### 1.6 Narrow-Interconnect Heterogeneous Multi-GPU Placement & Recurrent Checkpoint-Thrash Fix (`R777` / `R781e` / `R852b–c`)
- **Problem**: Tensor Parallelism requires ~80 AllReduces per token and collapses on PCIe Gen3 x4 OCuLink or mixed-generation GPUs; default `llama-server` recurrent checkpoints cause 19.1 GB D2H thrashing on hybrid DeltaNet/SSM models.
- **KISN Innovation**:
  - Layer + hot-expert placement transfers only **~10 KB/tok** point-to-point across GPU boundaries (zero AllReduce stalls), backed by host DRAM cold unit caching.
  - Identified via `nsys` and eliminated recurrent checkpoint D2H thrashing (`-ctxcp 0 -cram 0 --no-cache-idle-slots -bs`), delivering a **4.39×** concurrent throughput jump on quiet legacy 7× V100s.

### 1.7 Elastic Unit-Cache Arena & `KISN-CS` Compressed Multi-Model Orchestration (`R854`)
- **Elastic Arena (`kisn_elastic_arena.cuh`)**: Keeps multiple 500B–560B specialist MoEs' spines, sketches, and pinned `core.bin` resident while `SIGUSR1` releases the dynamic GCLOCK arena back to Linux (`munlock + madvise(MADV_DONTNEED)`, `26.92 ms` park freeing 223 MiB) and `SIGUSR2` unparks in `0.01 ms` under strict `MemAvailable` (`Swap = 0 B`, HTTP 503 fail-safe) guards.
- **`KISN-CS` Compressed State Debate (`kisn_multimodel_router.py`)**: Coordinates heterogeneous local specialists (`kisn-orchestra-auto`, `kisn-orchestra-debate`) while retaining each model's Prefix KV (`cache_prompt: true`, `68.5%` reuse) and exchanging ultra-compact JSON state packets (`1.91×` avg / `2.35×` peak byte compression) with partial-JSON salvage and 10 s SSE `: keep-alive` heartbeats.

### 1.8 Length-Adaptive 3-Tier Parallel Tree-SoT + Least-Inflight Multi-Replica DP (`v2.2` / `v2.2.1` / `v2.3`)
- **Problem**: Controlled single-user experiments (`R855`/`R856`) proved that Sparse MoE **expert fan-out** makes naive `B=128` linear Jacobi 10× slower (`6.15 tok/s`), while `llama-server`'s per-slot serial MTP drafting caps single-process multi-slot parallelism near `~145 tok/s`.
- **KISN Innovation**:
  - **Length-Adaptive 3-Tier Tree-SoT (`kisn-parallel-sot`)**: Automatically switches between `K=1` zero-plan MTP direct (`max_tokens <= 256` or trivial queries), `K=3..8` single-stage SoT, and `K=16` **2-stage hierarchical Tree-SoT** (parallel child sub-planning + chapter-scoped compact prefills eliminating ~7× prefill bloat + `finish_reason="length"` complete-sentence boundary trimming).
  - **Least-Inflight Multi-Replica Data-Parallel Balancer (`kisn_dp_load_balancer.py`)**: Shards small-footprint `MXFP4_MOE` models across independent `2× V100` pairs (`3 replicas` on 6 quiet V100s, zero RTX 3090s, shared read-only `mmap` PLE page cache), breaking the single-process MTP ceiling to reach **`272–304 tok/s` for a single user**.
- **Public-Safe Zero-Dependency Visualizer (`kisn_visualizer.py`)**: Mobile-responsive real-time NVMe/GPU/Orchestra dashboard with `KISN_PUBLIC_MODE=1` per-IP rate limiting, global concurrency semaphore, payload/model/token caps, and security headers.

---

## 2. Adopted / Upstream Technologies & Prior Work / 外部導入・活用技術一覧

KISNnoichigeki stands on the shoulders of the open-source inference ecosystem and published literature. Every external building block we adopted is credited explicitly below:

| Component / Concept | Upstream / Literature Source | How KISNnoichigeki Uses or Adapts It |
|---|---|---|
| **Base Inference Engine & GGUF** | [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp) | Core C++/CUDA runtime, GGUF loader, `llama-quantize` (`MXFP4_MOE`, `Q8_0`, `Q4_K`), `-sm layer` pipeline split, Volta `SM_70` (`mmf.cu` Tensor Core, `fattn-mma-f16`) & Blackwell `SM_121a` (`CUDA 13.2`) kernels, `GGML_OP_GATED_DELTA_NET`, and CUDA Graph capture/replay. |
| **Linux Async Direct I/O** | Linux kernel `io_uring` + `O_DIRECT` + `2 MB Hugepages` (`mlock` / `madvise`) | Underlying OS primitives enabling zero-copy 8 KB / 12 KB page-aligned NVMe DMA (`R841`, `R844`, `R851c`) and instant Elastic Arena memory park/unpark (`R854`). |
| **GCLOCK Cache Replacement** | Classic OS page-replacement algorithm (Generalized CLOCK) | Adapted to GPU/UMA/DRAM unit-level MoE weight arenas (`R837`, `R846a`, `R851c`, `R854`). |
| **Speculative Decoding & MTP** | Leviathan et al. (2023), Chen et al. (2023), native DeepSeek/Qwen4 MTP heads, EAGLE/DSpark drafting | Integrated via `llama-server --spec-type draft-mtp` (`R855`, `R857`, `R858`) and evaluated via our own DSpark distillation/ablation pipeline (`R849a`, `R850a/b`). |
| **Data-Parallel / Multi-Replica Serving** | AlpaServe (OSDI 2023), DistServe (OSDI 2024), Llumnix (OSDI 2024), vLLM / SGLang DP Routers, NVIDIA Triton | Standard multi-replica serving paradigm applied via `kisn_dp_load_balancer.py` across recycled 16 GB / 32 GB V100 pairs to eliminate PCIe hops, share read-only `mmap` PLE tables, and break single-process `llama-server` MTP drafting ceilings when paired with `kisn-parallel-sot`. |
| **Skeleton-of-Thought (SoT)** | Ning et al. (2023 / ICLR 2024), *Skeleton-of-Thought: Large Language Models Can Do Parallel Decoding* | Conceptual basis for outline-then-parallel expansion; extended in `kisn_multimodel_router.py` into length-adaptive 3-tier hierarchical Tree-SoT with chapter-scoped compact prefills, sentence-safe truncation, and multi-replica DP routing. |
| **OCP MXFP4 / FP8 Formats** | Open Compute Project (OCP) Microscaling Formats Specification | Standard 4.25 bpw MXFP4 and FP8 E4M3 weight encodings used in both official checkpoints and `R844`/`R851c`/`R853`/`R857`/`R858` packs. |
| **Open-Weights Models** | DeepSeek-V4.1-Flash-1017, inclusionAI LingSante-3.1-flash-MXFP4, Qwen4-35B-A3B (Unsloth F16 GGUF) | Evaluation targets across 35B–560B sparse MoE architectures (`deepseek41`, `bailingmoe3`, `qwen4exp`). |
| **Web Chat Frontend** | [Open WebUI](https://github.com/open-webui/open-webui) | Optional full-featured chat UI wired to our local `:18306/v1` OpenAI-compatible router. |

---

## See Also
- **[`CASE_STUDIES_AND_BENCHMARKS.md`](CASE_STUDIES_AND_BENCHMARKS.md)** — Complete verified benchmark tables, hardware case studies, and negative ablation results.
- **[`CODE_GUIDE.md`](CODE_GUIDE.md)** — File-by-file codebase map, glossary, and unit-test commands.
- **[`REPRODUCTION_GB10.md`](REPRODUCTION_GB10.md)** — Step-by-step GB10 build and serving guide.
- **[`../paper/KISNnoichigeki_Paper.md`](../paper/KISNnoichigeki_Paper.md)** — Full technical paper & roofline analysis.
