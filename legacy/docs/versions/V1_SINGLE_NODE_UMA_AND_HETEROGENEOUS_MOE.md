# KISNnoichigeki V1 — Single-Node UMA 8 KB NVMe Streaming (`R819`–`R846a`) & 11-GPU Heterogeneous Unit-MoE (`R777`–`R850`)

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · [V5](V5_2.78T_CROSSWORD_B512.md) · [V4](V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [V3](V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [V2](V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · **V1**

**V1** established the foundational **KISNnoichigeki** kernel-integrated sparse-MoE streaming architecture — running a **510B parameter** frontier MoE (`DeepSeek-V4.1-Flash-1017`, `>340 GiB` weights) on **existing, memory-constrained hardware** without retraining, with `Swap = 0 B` and verified exactness.

---

## Verified Headline Measurements

| Case Study | Model & Precision | Hardware | Headline Speed | Quality / Safety |
|---|---|---|---|---|
| **Single-Node UMA NVMe (`R846a`)** | 510B `DeepSeek-V4.1-Flash` (8 KB MXFP4-down + SVD Sketch + Segmented CUDA Graphs + Engram Direct) | 1× NVIDIA GB10 (117 GiB UMA, 1 TB NVMe) | **`14.59 tok/s` AR avg / `16.63 peak`** | **9/9** exact, `99.3%` Graph replay, `0.068 ms` Engram Direct, `Swap = 0 B` |
| **Heterogeneous 11-GPU PC (`R781e`/`R850b`)** | 510B `DeepSeek-V4.1-Flash` (`int4` SVD Cold Unit-MoE) | 2× RTX 3090 + 9× V100 (PCIe Gen3 x4) + Host DRAM | **`20.05–25.05 tok/s`** `B=1` · **`61.64–66.54`** conc | **PASS** (`~10 KB/tok` P2P) |

---

## Core V1 Technologies

1. **8 KB Aligned `O_DIRECT` Unit-Level MoE Streaming (`R819`–`R845`)**: Repacked each MoE neuron unit (`gate` + `up` + `down`) into aligned 8 KB NVMe DMA blocks fed directly into a 72 GiB 2 MB-hugepage GCLOCK arena on GB10 UMA.
2. **Low-Rank SVD Gate/Up Sketch + Two-Pass Hit/Miss Execution (`R823`–`R845`)**: Scores hot/cold neuron demand via `dp4a` rank-32 sketches, executing Pass 0 cache hits overlapped with `ffn_shexp` and `io_uring` Pass 1 DMA misses.
3. **197B Engram Direct `O_DIRECT` Lookup (`R841`)**: Serves the 64.5 GB `Q2_K` Engram table directly from NVMe in `0.068 ms/call` with `0 B` page-cache bloat.
4. **Segmented CUDA Graphs (`R843`)**: Captures 137 segments across 69 graphs (`99.3%` replay rate) to eliminate host launch overhead between `io_uring` boundaries.
5. **Heterogeneous Multi-GPU `int4` Cold Unit-MoE (`R777`–`R850`)**: Places hot units on mixed 3090 + V100 GPUs and streams cold units from host DRAM over narrow PCIe Gen3 x4 links (`~10 KB/tok` inter-GPU traffic).

---

## V1 Artifacts, Paper & Reproduction

- **16-Page Technical Preprint PDF (V1–V3)**: [`paper/KISNnoichigeki.pdf`](../../paper/KISNnoichigeki.pdf) ([LaTeX](../../paper/latex/) · [Markdown](../../paper/KISNnoichigeki_Paper.md))
- **Core vs. Adopted Technologies**: [`docs/CORE_TECHNOLOGY.md`](../CORE_TECHNOLOGY.md)
- **Step-by-Step GB10 Reproduction**: [`docs/REPRODUCTION_GB10.md`](../REPRODUCTION_GB10.md)
- **Codebase Guide**: [`docs/CODE_GUIDE.md`](../CODE_GUIDE.md)
- **Kernel Patches**: [`patches/gb10/`](../../patches/gb10/) · [`patches/multi_gpu/`](../../patches/multi_gpu/)
