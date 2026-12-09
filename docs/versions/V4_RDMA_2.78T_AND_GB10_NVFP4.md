# KISNnoichigeki V4 — 100GbE RoCEv2 `RDMA v4` 2.78T Link & Single-GB10 `ALL_NVFP4 + DFlash2`

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · [V5](V5_2.78T_CROSSWORD_B512.md) · **V4** · [V3](V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [V2](V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [V1](V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)

**V4** introduced two major breakthroughs on opposite ends of the model-size spectrum (`35B` to `2.78T`):

1. **100GbE RoCEv2 `RDMA v4` Giant-Model Link (`2.78T Kimi-K3.1-Pro`, 592.68 GB)** — streaming a 2.78T model from a 2-NVMe storage node over 100GbE RoCEv2 into a single 117 GiB GB10 workstation (`Swap = 0 B`), with `O_DIRECT` + 88 GiB Tier-2 DRAM + Tier-1 GCLOCK + RoCE Qwen4 Preprocessor Oracle.
2. **Single-GB10 Blackwell Native `ALL_NVFP4` / `ALL_MXFP4` + `DFlash2` (`Qwen4-35B-A3B`)** — pushing single-user `B=1` generation on a single DGX Spark / GB10 to **`122.8 tok/s` avg / `152.0 tok/s` peak** (`8/8` exact).

---

## Track A: 2.78T `Kimi-K3.1-Pro` over 100GbE RoCEv2 (`RDMA v4`)

### Key Engineering Improvements
- **Storage Server `RDMA v4` (`kimi_k31_rdma_server.cpp`)**:
  - Replaced buffered `pread()` (`0.62 GB/s` in v3 due to Linux page-cache thrashing) with **`O_DIRECT` aligned bounce buffers + 88 GiB 4 KiB prefaulted Tier-2 DRAM cache + overlapped `RDMA_WRITE` pipeline**.
  - Sustained **`4.36 GB/s` cumulative (`5.83–6.8 GB/s` warm)** across `3.80 TB` transferred (**`7.0×`** over v3), hiding **`95.6%`** of 100GbE `RDMA_WRITE` latency (`rdma_tail = 38.2 s / 871.8 s`).
- **Tier-1 GB10 GPU Cache (`rdma_exps_cuda.cu`)**:
  - Added `R834` GCLOCK (`max_ref=4`) + Prefill-Scan Guard (`n >= 16`, `ref=0`), lifting exact 2.78T decode (`n_max=4`) from `0.50 tok/s` (Stage 1) → `0.94 tok/s` (`RDMA v4`) → **`1.03–1.06 tok/s`** (`Tier-1 hit = 27.3%`, `4/4` exact, `Swap = 0 B`).
  - Documented the **Tier-1 Working-Set Cliff** (`n_max=7` exceeds `70 slots/layer` on a 40 GiB cache, dropping hit rate `27.3% → 15.9%`) and verified `R665/R714` confidence gating (`-11.3%` RDMA) and `R689` EOG-guarded acceptance.
- **RoCE Edge Preprocessor + 2.78T Oracle (`serve_kimi_v4_oracle_proxy.py`)**:
  - Routes trivial queries locally on `Qwen4-35B` (`96.6 tok/s`, `0 B` RDMA) and sends compressed fact briefs (`29.3 KB` total wire) for hard reasoning to 2.78T Kimi → **`6.70 tok/s` overall (`13.4×` vs Stage 1)**.
- **Honest Negative Result — Real-Input SVD Probe (`probe_kimi_real_x_svd.cpp`)**:
  - Measured `Kimi-K3.1-Pro` real hidden states vs. random Gaussian vectors and confirmed expert weights are high-rank (`90%` energy requires `~75%` of singular values), proving why weight-level low-rank factorization cannot replace `O_DIRECT` + Tier-2 DRAM + Crossword batching.

---

## Track B: Single-GB10 `ALL_NVFP4` / `ALL_MXFP4` + `DFlash2` (`Qwen4-35B-A3B`)

Full reproducible instructions and chat caveats are in [`benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md`](../../benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md).

| Precision + Speculator (`SM_121a`) | `B=1` CoT avg / peak | `B=1` `no-think` | `pp2048` | Concurrent (`C=32`) | Quality / Safety |
|---|---:|---:|---:|---:|---|
| **`ALL_NVFP4` + `DFlash2 Q8_0`** | **`122.8` / `151.3–152.0` tok/s** | **`110.5` tok/s** | **`2,944` tok/s** | `403.7–421.7` tok/s | **8/8 exact**, `Swap = 0 B` |
| `ALL_MXFP4` (552 tensors, no DFlash) | `100.1` tok/s | — | — | `421.7` tok/s | Exact, `Swap = 0 B` |

---

## V4 Artifacts & Code

- **2.78T Paper**: [`paper/KISNnoichigeki_v4_2.78T_Paper.md`](../../paper/KISNnoichigeki_v4_2.78T_Paper.md) ([LaTeX](../../paper/latex_v4/main.tex))
- **Technical Deep Dive**: [`docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md`](../V4_2.78T_TECHNICAL_DEEP_DIVE.md)
- **2.78T RDMA Link Code**: [`benchmarks/kimi-k31-2.78t-rdma-link/`](../../benchmarks/kimi-k31-2.78t-rdma-link/README.md)
- **GB10 NVFP4 + DFlash2 Package**: [`benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md`](../../benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md)
