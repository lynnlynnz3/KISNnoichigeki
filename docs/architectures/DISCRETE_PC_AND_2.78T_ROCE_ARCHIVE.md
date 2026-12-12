# Architecture Track 4 (Archive / Specialized): Discrete Multi-GPU PC, PC NVMe Streaming & 2.78T RoCEv2

> **Scope Note:** Desktop PC NVMe SSD streaming and heterogeneous multi-GPU OCuLink clusters are specialized research tracks with lower day-to-day demand than Unified Memory DGX Spark / Apple Silicon setups. All sealed V1–V5 code, papers, and raw benchmarks are preserved here intact so they stay cleanly separated from the main DGX Spark documentation.

---

## 1. Discrete PCIe Multi-GPU PC (`2× RTX 3090`, `9× Tesla V100`, `128 GiB DDR4`)

| Track | Hardware | Verified Speed | Quality / Notes | Dedicated Docs & Code |
|---|---|---|---|---|
| **`V2` Lossless FP8-Down NVMe Streaming (`R851c`)** | `2× RTX 3090` + `128 GiB DDR4` + `2× NVMe RAID0` | **`15.77` avg / `18.58` pk tok/s** (510B `DeepSeek-V4.1`) | `12 KB` 100% lossless FP8-down (`lossy=0` all 40 layers), `9/9` exact, `12/12` EOS | [V2 Report](../versions/V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [`patches/v2_discrete/`](../../patches/v2_discrete/) |
| **`V1` Narrow-Interconnect Heterogeneous Multi-GPU** | `2× RTX 3090` + `9× Tesla V100` (PCIe Gen3 x4 OCuLink) | **`20.05–25.05` `B=1` / `66.54` conc tok/s** | `~10 KB/tok` P2P replacing TP AllReduce + `int4` SVD sketches | [V1 Report](../versions/V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md) · [`patches/multi_gpu/`](../../patches/multi_gpu/) |
| **`V3` Quiet Multi-V100 3-Replica DP + Tree-SoT** | `6× Tesla V100-SXM2` (`3 × 2× V100` DP, `Qwen4-35B`) | **`105.7` `B=1` / `304.5` 1-user Tree-SoT / `747.6` `C=128`** | Zero noisy 3090s, `15/16` natural EOS | [V3 Report](../versions/V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [`benchmarks/multi-v100-qwen4-35b/`](../../benchmarks/multi-v100-qwen4-35b/README.md) |
| **`V2` Multi-Model Orchestra (`LingSante` 560B + `Qwen4`)** | GB10 + `7× V100` over LAN | `5.88–6.64` avg / `7.24` pk + `1.91–2.35×` `KISN-CS` | `SIGUSR1/2` Elastic Arena (`26.92 ms` park) | [`patches/multimodel/`](../../patches/multimodel/) |

---

## 2. `2.78T Kimi-K3.1-Pro` Over 100GbE RoCEv2 (`V4`–`V5`)

| Mode (`1× GB10` + Storage/Edge Host, 100GbE RoCEv2, `Swap = 0 B`) | Verified Speed | Key Engineering Milestone | Dedicated Docs & Code |
|---|---|---|---|
| **`V5` `B128/B512` Crossword + Partitioned Tier-1 Hot/Scratch** | **`7.34–7.86` draft / `8.87–10.22` total tok/s** (`20.4×` vs S1) | Sniper-caught planted `"537"→"536"` at `10.96` logit margin | [V5 2.78T Report](../versions/V5_2.78T_CROSSWORD_B512.md) · [`benchmarks/kimi-k31-2.78t-rdma-link/`](../../benchmarks/kimi-k31-2.78t-rdma-link/README.md) |
| **`V5` Pure 2.78T 仮hidden Vertical Shortcuts (`S0`/`S2`)** | **`1.68` → `2.23 tok/s`** (`5/5` fault-gated PASS) | `-51.4%` MoE, `-64.2%` RDMA/tok (`98%` of 2-NVMe roofline) | [V4/V5 Deep Dive](../V4_2.78T_TECHNICAL_DEEP_DIVE.md) |
| **`V4` Pure 2.78T Exact Streaming (`RDMA v4` + GCLOCK)** | **`1.03–1.06 tok/s`** (`2.1×` vs S1, `4/4` exact) | `O_DIRECT` + `88 GiB` prefaulted DRAM (`4.36–6.8 GB/s`, `95.6%` wire hidden) | [V4 Report](../versions/V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [2.78T Paper](../../paper/KISNnoichigeki_v4_2.78T_Paper.md) |

---

## 3. Historical Papers & All-Platform Charts

- **V1–V3 16-Page Preprint**: [`paper/KISNnoichigeki.pdf`](../../paper/KISNnoichigeki.pdf) ([LaTeX](../../paper/latex/) · [Markdown](../../paper/KISNnoichigeki_Paper.md))
- **V4/V5 2.78T Paper**: [`paper/KISNnoichigeki_v4_2.78T_Paper.md`](../../paper/KISNnoichigeki_v4_2.78T_Paper.md) ([LaTeX](../../paper/latex_v4/main.tex))
- **All-Platform V1–V3 Benchmarks & Negative Ablations**: [`docs/CASE_STUDIES_AND_BENCHMARKS.md`](../CASE_STUDIES_AND_BENCHMARKS.md)
- **Original vs. Upstream Technology Map**: [`docs/CORE_TECHNOLOGY.md`](../CORE_TECHNOLOGY.md)
- **Codebase Guide**: [`docs/CODE_GUIDE.md`](../CODE_GUIDE.md)
