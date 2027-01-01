# KISNnoichigeki V2 — Discrete-GPU Lossless FP8-Down (`R851c`) & 560B Elastic Multi-Model Orchestra (`R853`–`R854`)

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · [V5](V5_2.78T_CROSSWORD_B512.md) · [V4](V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [V3](V3_PARALLEL_SOT_MULTI_V100_GB10.md) · **V2** · [V1](V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)

**V2** (`R851`–`R854`) generalized KISNnoichigeki beyond a single UMA machine and a single model:

1. **Discrete-GPU 3-Tier NVMe Streaming with Lossless 12 KB FP8-Down (`R851c`)** — running 510B `DeepSeek-V4.1-Flash` on **2× RTX 3090 + 128 GiB DDR4 + 2× NVMe RAID0** at **`15.77 tok/s` avg / `18.58 tok/s` peak** (`9/9` exact, `12/12` clean stop, zero quantization loss on `down_proj`).
2. **560B `LingSante-3.1-flash-MXFP4` (`R853`) + Elastic Arena & `KISN-CS` Compressed Multi-Model Debate (`R854`)** — swapping 56 GB UMA arenas cleanly (`SIGUSR1/2`, `Swap = 0 B`) and orchestrating 560B GB10 ↔ quiet V100 `Qwen4-35B` via compressed state packets (`1.91×` avg / `2.35×` max compression, `68.5%` Prefix-KV reuse).

---

## Verified Headline Measurements

| Case Study | Model & Precision | Hardware | Headline Speed | Quality / Safety |
|---|---|---|---|---|
| **Discrete 3-Tier NVMe (`R851c`)** | 510B `DeepSeek-V4.1-Flash` (**Lossless 12 KB FP8-down**) | 2× RTX 3090 + 128 GiB DDR4 + 2× NVMe RAID0 | **`15.77 tok/s` avg / `18.58 peak`** (`85.3%` hit) | **9/9** exact, **12/12** stop |
| **560B `LingSante-3.1` + `KISN-CS` Debate (`R853`/`R854`)** | 560B `LingSante-3.1-flash-MXFP4` ↔ 35B `Qwen4` | 1× GB10 (56 GB Elastic Arena) ↔ Quiet V100s | **`5.88–6.64` avg / `7.24 peak`** (560B) · **`1.91×` (`2.35×` max)** `KISN-CS` | `68.5%` Prefix-KV reuse, `Swap = 0 B` |

![KISNnoichigeki v2 Multi-Model Architecture Poster](../KISNnoichigeki_v2_Poster.jpg)

---

## V2 Artifacts & Code

- **Discrete 3-Tier Lossless FP8-Down (`R851c`)**: [`patches/v2_discrete/`](../../patches/v2_discrete/)
  - `build_fp8down_12k_pack_r851.py`, `unit_gpu_r851.cu`, `test_unit_gpu_v2_r851.cu`, `run_quality_r851.py`
- **Elastic Arena & `KISN-CS` Router (`R853`–`R854`)**: [`patches/multimodel/`](../../patches/multimodel/)
  - `kisn_elastic_arena.cuh`, `apply_elastic_multimodel_r854.py`, `kisn_multimodel_router.py`, `test_kisn_multimodel_router.py`
- **Live Telemetry Visualizer (Public-Hardened & Mobile-Responsive)**: [`scripts/kisn_visualizer.py`](../../scripts/kisn_visualizer.py)
- **Full Benchmarks & Paper**: [`docs/CASE_STUDIES_AND_BENCHMARKS.md`](../CASE_STUDIES_AND_BENCHMARKS.md) · [`paper/KISNnoichigeki.pdf`](../../paper/KISNnoichigeki.pdf)
