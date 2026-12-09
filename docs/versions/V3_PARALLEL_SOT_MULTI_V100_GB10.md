# KISNnoichigeki V3 — 3-Tier Tree-SoT, Multi-V100 3-Replica DP, GB10 `ALL4BIT`, & `R859` Multi-Slot Graphs

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · [V5](V5_2.78T_CROSSWORD_B512.md) · [V4](V4_RDMA_2.78T_AND_GB10_NVFP4.md) · **V3** · [V2](V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [V1](V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)

**V3** (`R855`–`R859`) pushed parallel decoding and single-user perceived throughput across **recycled Volta (`SM_70`) V100 servers** and **Blackwell (`SM_121a`) GB10**, while closing the speculative CUDA Graph recapture bottleneck on 510B NVMe-streamed MoEs.

---

## Verified Headline Measurements

| Experiment | Hardware & Model | Headline Speed | Notes |
|---|---|---|---|
| **Quiet Multi-V100 3-Replica DP + Tree-SoT (`R857`)** | 6× Tesla V100-SXM2 (`3 × 2× V100` DP, zero noisy 3090s) · `Qwen4-35B-A3B` (`MXFP4_MOE + MTP-Q8`) | **`105.7 tok/s`** `B=1` · **`272–304.5 tok/s`** 1-user Tree-SoT · **`747.6 tok/s`** `C=128` | `5,043 tok` in `16.8 s`, `15/16` clean EOS |
| **Single-GB10 `ALL4BIT` (`R858`)** | 1× NVIDIA GB10 (`CUDA 13.0 SM_121a`) · `Qwen4-35B-A3B` (`ALL4BIT`) | **`100.1 tok/s`** `B=1` · **`421.7 tok/s`** `C=32` | Full 4-bit dense + MoE baseline for V4 NVFP4+DFlash2 |
| **Multi-Slot Segmented CUDA Graphs (`R859c`)** | 1× NVIDIA GB10 · 510B `DeepSeek-V4.1-Flash` (8 KB MXFP4-down + DSpark) | **`15.16 tok/s`** EN avg / **`18.56 tok/s`** peak | Eliminated speculative `T=1` vs `T=W` graph recaptures via fixed-`T` 2-slot graphs + `SPEC_DECAY` + Batch-Union |

---

## Key Components

- **3-Tier Length-Adaptive `kisn-parallel-sot` (`patches/multimodel/kisn_multimodel_router.py`)**:
  - Automatically adapts Skeleton-of-Thought fan-out to prompt/target length (short direct vs. medium parallel sections vs. deep 24-way long report) and distributes branches across 3 V100 replicas via `kisn_dp_load_balancer.py`.
- **Turnkey Multi-V100 `SM_70` Package**:
  - One-command Volta build, 3/4-replica launcher, and reproducible benchmark in [`benchmarks/multi-v100-qwen4-35b/`](../../benchmarks/multi-v100-qwen4-35b/README.md) ([🇯🇵 日本語ガイド](../../benchmarks/multi-v100-qwen4-35b/README_JA.md)).
- **`R859` Multi-Slot Segmented CUDA Graph + Batch-Union**:
  - Source patches and unit test in [`patches/gb10/apply_segment_graph_r859.py`](../../patches/gb10/apply_segment_graph_r859.py), [`patches/gb10/unit_gpu_r859.cu`](../../patches/gb10/unit_gpu_r859.cu), and [`patches/gb10/test_batch_union_r859.cu`](../../patches/gb10/test_batch_union_r859.cu).
- **Full Companion Study & Negative Ablations (`R855`–`R858`)**:
  - Documented in [`docs/CASE_STUDIES_AND_BENCHMARKS.md`](../CASE_STUDIES_AND_BENCHMARKS.md) and [`paper/KISNnoichigeki.pdf`](../../paper/KISNnoichigeki.pdf).
