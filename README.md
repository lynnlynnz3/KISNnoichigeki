# KISNnoichigeki V9 — Pure `TIEQ1` (`1.531 bpw`) + `TXDR-TIEQ1` Bit-Exact Residual + `PM6_Sim` Phase-Modulation Automaton (1× DGX Spark)

[🇯🇵 日本語 (Japanese)](README_JA.md) · 🚀 **[V9 Pure TIEQ1 (`ds41-v9-tieq1-gb10`)](ds41-v9-tieq1-gb10/README.md)** · 📦 **[V8.1 Pure MXFP4 (`ds41-mxfp4-lossless-gb10`)](ds41-mxfp4-lossless-gb10/README.md)** · 🧠 **[Kimi 2.78T (`kimi-k31-pro-gb10`)](kimi-k31-pro-gb10/README.md)** · 📷 **[Multi-V100 SfM (`kisn-sfm-ep`)](kisn-sfm-ep/README.md)** · 📄 **[Preprint PDF v3.3](paper/KISN_ECC_KTR4_Preprint.pdf)** ([DOI: `10.5281/zenodo.25402880`](https://doi.org/10.5281/zenodo.25402880))

> **🚀 Standalone DS41-TIEQ Repository**: For clean `git clone` / `make -j8 all` without V8.1 or legacy archives, use **[`https://github.com/lynnlynnz3/ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)**.

### Quick Repository Map
| Directory | Role | Recommended For |
|---|---|---|
| **[`ds41-v9-tieq1-gb10/`](ds41-v9-tieq1-gb10/README.md)** ([`ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)) | **★ Current Flagship V9** — Pure `TIEQ1` (`1.531 bpw` 100% RAM) + `TXDR-TIEQ1` + Reduced-Matrix `PM6_Sim` | Single-node `DS41-552B` zero-SSD fast path + portable CUDA (`sm_121a` / `sm_120` / `sm_90` / `sm_89` / `sm_86` / `sm_70`) |
| **[`ds41-mxfp4-lossless-gb10/`](ds41-mxfp4-lossless-gb10/README.md)** | **V8.1 `Synapse-Direct`** — Unmodified 4-bit MXFP4 (`KL=0`) + `'ASCH'` + NVMe/RoCEv2 | Generic `llama.cpp` drop-in (`DS41-552B` / `LingSante-560B` / `NemoChonk-422B`) |
| **[`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md)** | **Kimi-K3.1-Pro (2.78T)** Multi-GPU / Orchestra Engine | Running 2.78T MoE across heterogeneous GPUs / DRAM |
| **[`kisn-sfm-ep/`](kisn-sfm-ep/README.md)** | **KISN-SfM-EP** — Low-Comm Multi-V100 (`sm_70`) FlashSfM + Distributed FP64 Schur BA + Zero-Dep Mac Client | OCuLink `4× V100` SfM (`0.413 s` / `96.51% AUC@1°` on 185 photos; `7.12 s` on 1,106 photos) |
| **[`kisn-visual-ep/`](kisn-visual-ep/README.md)** | **KISN-Visual-EP** — Heterogeneous Multi-GPU FP16 Image/Video Engine (redirects to [`legacy/kisn-visual-ep/`](legacy/kisn-visual-ep/README.md)) | Pure FP16 `6× V100` / `8-GPU` image & video generation |
| **[`paper/`](paper/KISN_ECC_KTR4_Preprint.pdf)** | Zenodo Preprint PDF (`v3.3`) | Citations & mathematical background |
| **[`legacy/`](legacy/README.md)** | Archived V1–V7 experiments (`patches/`, `ds41-trellis-v2/`, `benchmarks/`, old V6 docs) | Historical reference only (not needed for V8.1 or V9) |

## ★ **V9 (Pure `TIEQ1` `1.531 bpw` 100% RAM + `TXDR-TIEQ1` Bit-Exact Residual + Zero-Param `PM6_Sim` Phase-Modulation Automaton)** — 2027-01-01

> **🚀 Standalone V9 Repository (`ds41-tieq`)**: **[`https://github.com/lynnlynnz3/ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)** · 📦 **[Prebuilt ARM64 Release (`v1.0-tieq1`)](https://github.com/lynnlynnz3/ds41-tieq/releases/tag/v1.0-tieq1)** · 📖 **[V9 Full Docs (`ds41-v9-tieq1-gb10/`)](ds41-v9-tieq1-gb10/README.md)**

<p align="center">
  <img src="ds41-v9-tieq1-gb10/docs/kisn_v9_tieq1_poster_en.jpg" alt="KISNnoichigeki V9 Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim Technical Poster (English)" width="960" />
</p>
<p align="center">
  <img src="ds41-v9-tieq1-gb10/docs/kisn_v9_block_diagram_en.jpg" alt="KISNnoichigeki V9 Architecture Block Diagram (English)" width="475" />
  <img src="ds41-v9-tieq1-gb10/docs/kisn_v9_timing_chart_en.jpg" alt="KISNnoichigeki V9 Execution Timing Chart (English)" width="475" />
</p>

> **What's New in V9 (`ds41-v9-tieq1-gb10/`)** *(supersedes and retires the deprecated `TIEQ-v2/v3` V9/V9.1 detour)*:
> One zero-dependency MIT CUDA (`sm_121a`) engine running **`DeepSeek-V4.1-Flash-1214` (552B MoE)** with **100% Pure `TIEQ1`** (no runtime MXFP4, `Swap = 0 B`, `0 B` register spill):
> 1. **`SynapseDirect-TIEQ1` (`97.03 GiB`, `1.531 bpw`)**: All `15,360 / 15,360` experts 100% RAM-resident (`SSD I/O = 0.0 ms` on the fast path; `28.00 tok/s` raw base).
> 2. **`TXDR-TIEQ1` Bit-Exact Lossless Residual (`184 GiB`, `-32.2%` vs. 271 GiB, `0 / 543.6B` weight errors)**: On-demand lossless reconstruction on local GB10 NVMe SSD, with optional **Dual-Path (`Local NVMe 3/8 + 100GbE sendfile 5/8`) + Pass-1 Cross-Layer Prefetch** (`922 ms → 461–494 ms`, **`1.9×` faster**).
> 3. **Zero-Param Reduced-Matrix Unitary Phase-Modulation Automaton (`Sub1152_PM6_45`: $R_{-\theta} \circ \mathrm{MoE}_{\text{sub}} \circ R_{+\theta}$ in `FWHT-64` space, `0 GiB` extra RAM, `0` probability thresholds)**:
>    - Norm-preserving Givens phase rotation on `L30–L39` using only the top `1,152 / 2,304` importance-ranked neurons (`--pm-sub-ff 1152 --pm-angle 0.45`, **1/2 reduced submatrix**) cuts probe latency **`-16%` to `-32%`** while beating the full `2,304`-neuron probe on recall (`48.0%` vs `44.0%`) at identical `50.0%` precision — and **crushes amplitude modulation (`AM` Tier-0 drop) by `2.5×–3.3×` recall and `3×–4.5×` overconfident-error capture**, directly catching the `p1 = 0.80` `藤原定家` trap (`Sub1152_Trunc0` at $\theta=0$ reaches `AUROC = 0.889`).
>    - **Chat & Loop-Prevention Fixes (`sd_server.cpp`)**: Removed unsafe partial `restore_prefix_snapshot`, added `DSpark` KV sync on `trigger_idx > 0`, fixed `probe_disagrees` to compare `argmax`-vs-`argmax` when `temperature > 0`, and added immediate client-disconnect abort (verified loop-free on Open WebUI: `13.09 tok/s` @ `T=0.0`, `10.42 tok/s` @ `T=0.7`).
>    - **Faithful Original TIEQ v1 (`--orig-tieq-v1`, `Q_L * blockdiag(H_64)` + `{4b Lloyd-Max, 2b Conway-Sloane E_8, 1b Sign}`, ZERO Trellis, ZERO LDLQ, `97.25 GiB = 1.534 bpp` eff)**: On-GPU `cuSOLVER` eigendecomposition $\Sigma_L = Q_L \Lambda_L Q_L^\top$ built into `convert_mxfp4_to_tieq_v1_e8`; beats V9 on calibrated layer SQNR (`L00: 7.63 vs 7.54 dB`, `L20: 5.69 vs 5.03 dB`), completes `8/8` untruncated prompts (`4385`, `32278`, $\sqrt{2}$, LIS) + **`9/10` STEM** at **`20.70 tok/s`** (`0 B` SSD I/O, `Swap = 0 B`; honest WikiText-2 `Base_PPL = 5.6258` vs V9 Block-LDLQ `2.9983` / V9+Eigen-Bypass `2.9447`). Raw JSON: [`orig_tieq_v1_512_stem_audit.json`](ds41-v9-tieq1-gb10/benchmarks/orig_tieq_v1_512_stem_audit.json).
>    - **1-Command Prebuilt ARM64 (`sm_121a`) Install (all 12 binaries incl. `convert_mxfp4_to_tieq_v1_e8`, `encode_ds41_v9_tieq1.sh`, `bench_v9_scientific_audit`, zero hardcoded paths, no weights)**: [`v9.0-tieq1-pm6` Release](https://github.com/lynnlynnz3/KISNnoichigeki/releases/tag/v9.0-tieq1-pm6) · `./ds41-v9-tieq1-gb10/scripts/install_v9_tieq1_dgx_spark.sh`
>    - Full details, negative results (`W_down` parity $H$ `AUROC = 0.539` rejected; consecutive `B=4` Batch-TXDR `4.86 tok/s` rejected due to sparse `384`-expert non-overlap), and transparent Human + AI co-design attribution: [`ds41-v9-tieq1-gb10/README.md`](ds41-v9-tieq1-gb10/README.md) · Raw JSONs: [`v9_sub1152_pm6_live_8prompt.json`](ds41-v9-tieq1-gb10/benchmarks/v9_sub1152_pm6_live_8prompt.json) · [`v9_layer_prefix_ab.json`](ds41-v9-tieq1-gb10/benchmarks/v9_layer_prefix_ab.json).

| V9 Clean-Binary `DS41-552B` (`1× DGX Spark GB10`, `T=0.0`, `Swap = 0 B`, `0` prob thresholds) | 6-Domain Avg E2E | `code_py` / `math` | `ja_jokyu` | 8-Prompt Audit (`承久の乱`, `4385`, `32278`) |
|---|---:|---:|---:|---|
| `Base TIEQ1` (No Correction, 100% RAM Baseline) | `28.00 tok/s` | `37.43` / `35.70` | `24.93` | ❌ `藤原定家` hallucination *(shows why correction is needed)* |
| **★ V9 `Sub1152_PM6_45` (1/2 Reduced Matrix, 40L Full Dual-Path, Default)** | **`11.61 tok/s`** *(warm)* | **`30.98`** (`34.51` dec) / **`17.09`** | `9.08` | `5/5` completed OK (`後鳥羽上皇・北条義時`, `4385`) · `3` hit `max_tokens=128` cap |
| **V9 `PM6_Sim 0.60 rad (1×)` Standalone Local SSD** *(0 W peer, 40L Full)* | **`9.62 tok/s`** *(6d agg)* | **`26.83`** / **`15.90`** | `7.40` | `7/7` completed OK (`後鳥羽上皇・北条義時`, `4385`) · `arith_32278` hit `max_tokens=192` cap (at `34113`) |
| **V9 `L10–L29` 20-Layer Full TXDR Dual-Path** (`--delta-layers 10-29`) | **`14.18 tok/s`** *(8p agg)* | **`29.08`** / **`20.99`** | **`12.13`** | `5/5` completed OK · `3` hit `max_tokens=128` (`L20–39` hallucinated on `ja_jokyu`) |
| **V9 `SD_TXDR_PREFIX=1` Tier-2 Outlier Only** *(Standalone Local SSD, 0 W peer)* | **`15.06 tok/s`** *(8p agg)* | **`30.00`** / **`24.21`** | **`12.35`** | `5/5` completed OK · `3` hit `max_tokens=128` (`216.9 ms/trig`, `0.66 MiB/exp` fast mode) |
| **V9 `PM6_Sim ±0.45 rad (±θ Conj)` Dual-Path** (`--pm-angle 0.45 --pm-conj`) | **`8.43 tok/s`** *(6d agg)* | **`24.61`** / **`13.08`** | `6.26` | `7/7` completed OK (`後鳥羽上皇・藤原光親・大江親広・北条義時・泰時`) · `arith_32278` hit `192` cap |
| **V9 Soft-Accept Full Crossword (`B=12`, `--crossword-full`)** | `1.48 tok/s` | — | — | Distribution-Preserving (`6.4–10.1 / 12` tok/board) |

### Same-Machine Standalone Comparison — 1× Stock Gen4 NVMe DGX Spark (`4.85 GiB/s`, Zero RDMA / 0 W Peer, `Swap = 0 B`)

Direct head-to-head on the **exact same stock PCIe Gen4 NVMe DGX Spark GB10** (CUDA 13.0, zero RDMA, zero external server, `T = 0.0`, **strictly matched aggregation formulas**): [`ds41_fast` 8-prompt JSON](ds41-v9-tieq1-gb10/benchmarks/ds41_fast_v0221_gb10_gen4_8prompt.json) · [`ds41_fast` `speedbench balanced` JSON](ds41-v9-tieq1-gb10/benchmarks/ds41_fast_v0221_gb10_gen4_speedbench_balanced.json) · [KISN V9 Local Full JSON](ds41-v9-tieq1-gb10/benchmarks/v9_tieq1_pm6_live_8prompt.json) · [KISN V9 Local Prefix-1 JSON](ds41-v9-tieq1-gb10/benchmarks/v9_layer_prefix_ab.json).

| Standalone Gen4 NVMe / No-RDMA Metric *(matched formulas)* | **`ds41-fast v0.22.1`** *(TP=1, CUDA 13.0, 125/384 exp RAM)* | **KISN V9 `PM6_Sim 0.60`** *(Local 40L Full TXDR, 0 W peer)* | **★ KISN V9 `SD_TXDR_PREFIX=1`** *(Local Tier-2 Residual, 0 W peer)* |
|---|---:|---:|---:|
| **8-Prompt Total Tokens ÷ Total Time** (`Σtok / Σs`) | `9.72` (Cold) / **`11.32 tok/s`** (Warm) | `10.72 tok/s` | **`15.06 tok/s`** *(**+33.0%** vs Warm)* |
| **6-Domain Total Tokens ÷ Total Time** (`Σtok / Σs`) | `9.03` (Cold) / **`10.44 tok/s`** (Warm) | `9.62 tok/s` | **`14.56 tok/s`** *(**+39.4%** vs Warm)* |
| **6-Domain Arithmetic Mean E2E** (`mean of 6 tps`) | `9.34` (Cold) / **`10.53 tok/s`** (Warm) | **`11.95 tok/s`** *(**+13.5%**)* | **`16.82 tok/s`** *(**+59.7%** vs Warm)* |
| **Code Gen (`code_py`) E2E** | `6.69` (Cold) / **`8.57 tok/s`** (Warm; `11.20` dec) | **`26.83 tok/s`** *(**3.1×**)* | **`30.00 tok/s`** *(**3.5×**)* |
| **Math Proof (`math_proof`) E2E** | `8.31` (Cold) / **`10.67 tok/s`** (Warm) | **`15.90 tok/s`** *(**1.5×**)* | **`24.21 tok/s`** *(**2.3×**)* |
| **`ja_jokyu` (承久の乱) E2E** | `12.40` (Cold) / **`13.99 tok/s`** (Warm) | `7.40 tok/s` | `12.35 tok/s` |
| **Short-Prompt TTFT** | `2.08–4.62 s` *(speedbench med `4.76 s`)* | **`~0.15–0.4 s`** | **`~0.15–0.4 s`** |
| **Normal-Path Expert SSD I/O** | Yes (`259/384` cold experts/layer) | **Zero** (`384/384` 100% RAM) | **Zero** (`384/384` 100% RAM) |
| **Output Cap & Precision Contract** | `8/8` complete (`max=192`, unmodified weights, 1M ctx, Vision) | `7/8` complete + 1 hit `192` cap *(0-bit weight restore on triggers; selective inference)* | `5/8` complete + 3 hit `128` cap *(Tier-2 fast residual; selective inference)* |

*\*Honesty Note: `ds41-fast v0.22.1` and `V9 Local Full` ran with `max_tokens = 192` (`939` and `867` total tokens), while `V9 Prefix-1` in `v9_layer_prefix_ab.json` ran with `max_tokens = 128` (`776` total tokens, truncating `ja_history`, `math_proof`, and `arith_32278` at 128 tokens before EOG). Weight-level bit-exactness (`0 / 543.6B` errors for `TXDR-TIEQ1` full restore) is distinct from full end-to-end logit equivalence under selective triggering. On official `speedbench --mode balanced` on this same stock Gen4 Spark (CUDA 13.0), `ds41-fast v0.22.1` measured `11.2 tok/s` C1 geomean Decode / `7.18 tok/s` E2E (`11.83` C4, `11.89` C8); its published `21.8 tok/s` requires PCIe Gen5 (`10 GB/s`) NVMe + CUDA 13.5.79.*

---

> **100% Unmodified Official 4-bit MXFP4 (`KL = 0.000`) · Generic `llama.cpp` Drop-In CUDA Engine · Universal `'ASCH'` v1.1 Automaton Compiler · Zero-Sudo 100GbE/200GbE RoCEv2 + Tier-2 RAM Cache · Multi-Model (`DeepSeek-V4.1-552B` / `LingSante-560B` / `NemoChonk-422B` / `Kimi-2.78T`) · `Swap = 0 B`**

## ★ What's New in **V8.1 (`Synapse-Direct`)** — 2026-12-28

> **100% Unmodified 4-bit MXFP4 Lossless · Local Gen4 NVMe (`4.59 GiB/s` Measured) + Local Gen5 NVMe (`10.0 GiB/s` Conservative Est. & Precompiled `.asch`) · `Swap = 0 B` · Full Release & Bug-Fix History: [`CHANGELOG.md`](ds41-mxfp4-lossless-gb10/CHANGELOG.md)**

- **Direct-Coupled Attention→Expert Residual Router (`'ZR72'`)**: Strictly held-out verified (`80/20` split, zero regressions) with major jump-layer gains (**`L00→L01 +10.2 pp R@8`**, **`L14→L15 +18.4 pp R@16`**, **`L18→L19 +5.4 pp`**) and **`80.9%`** live prefetch hit rate (`5,344 / 6,604`).
- **True GPU Compute ∥ Lookahead + NVMe Prefetch Overlap (`unit_gpu_v81_synapse_direct_mxfp4.cu`)** + **0.1 ms Step-Breakdown Profiler (`[SDV2_STEP_PROF]`)** + precompiled Gen4 (`4.6 GiB/s`) & Gen5 (`10.0 GiB/s`) `'ASCH'` schedules.
- **V8.1 Bug Fixes**: Demand-driven non-blocking reap (removed `il == 0` sync stall), `prefill_bypass_admit` threshold (`tc >= 8 → tc > 20`), `.asch` `wrap_pf_k` env override, unlocked `L01 / L15` jump layers (`ZR_SKIP_LAYERS=0`), and standalone DS41 `libllama.so` pinning (restoring `80.8–91.0%` DSpark acceptance).

| V8.1 `Synapse-Direct` (DS41-552B Pure MXFP4, `96.0 GiB`, `Swap = 0 B`) | COLD 6-Domain | WARM 6-Domain | WARM E2E | SAME-CTX Peak (`math_2nd` / `ja_jokyu_2nd`) | Raw JSON / `.asch` |
|---|---:|---:|---:|---:|---|
| **Local Gen4 NVMe *(GB10 Measured, `4.59 GiB/s`)*** | **`10.12 tok/s`** *(dft `84.9%`)* | **`9.91 tok/s`** *(dft `80.8%`)* | **`8.57 tok/s`** *(+36.2% vs v1.0)* | **`25.97`** *(E2E `23.73`)* / **`16.92 tok/s`** | [`v81_gen4_gen5est.json`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v81_synapse_direct_gen4_and_gen5est.json) |
| **Local Gen5 NVMe *(Conservative `10.0 GiB/s` Est.\*)*** | **`~16.06 tok/s`** | **`~15.72 tok/s`** | **`~13.59 tok/s`** | **`~32.5 tok/s`** | [`gen5_10g.asch`](ds41-mxfp4-lossless-gb10/asch/synapse_direct_v81/automaton_schedule_gen5_10g.asch) |

### One-Command Install on 1× NVIDIA DGX Spark (Prebuilt ARM64 `sm_121a` V8.1 Package)
Download [`ds41-mxfp4-lossless-gb10-v8.1-synapse-direct-arm64.tar.gz`](https://github.com/lynnlynnz3/KISNnoichigeki/releases/tag/ds41-mxfp4-lossless-gb10-v8.1) (`164 MiB`, prebuilt `libggml-cuda.so`, pinned DS41 `libllama.so`, `ds41_synapse_direct_routers.bin`, `ds41_hot_manifest.bin`, and Gen4/Gen5 `.asch` schedules) automatically via:
```bash
./ds41-mxfp4-lossless-gb10/scripts/install_mxfp4_v81_dgx_spark.sh
```

---

<p align="center">
  <img src="ds41-mxfp4-lossless-gb10/docs/asch_v8_technical_poster_en.png" alt="KISNnoichigeki V8 ASCH v1.1 Automaton Scheduler Compiler Technical Poster (English)" width="960" />
</p>

---

## Why KISNnoichigeki V8?

Running 400B–600B+ sparse MoE models on a single **128 GB NVIDIA DGX Spark (GB10)** normally forces a painful trade-off between custom single-model engines or aggressive lossy compression. **KISNnoichigeki V8** keeps **100% unmodified official 4-bit MXFP4 weights (`KL = 0.000`)** inside a **generic `llama.cpp` drop-in CUDA engine** and automatically compiles a hardware-optimal deterministic scheduler (**`'ASCH'` v1.1**) on first run:

1. **First-Run Lossless Self-Profiler + `'ASCH'` v1.1 Compiler (`ds41-mxfp4-lossless-gb10/asch/automaton_scheduler_compiler.py`)**:
   - Measures real GPU LPDDR5X bandwidth (`m = 1..4`) and NVMe/RoCE throughput on first boot (~15 s), verifies every candidate CUDA kernel against an exact FP32 scalar reference (**`max_abs_err = 1.49e-08`**), and compiles a **`460–908 B`** binary Automaton schedule (`'ASCH'`) for O(1) runtime dispatch.
   - Automatically scales across **PCIe Gen 4 ×4 NVMe (`4.85 GiB/s`)**, **PCIe Gen 5 ×4 NVMe (`10.5 GiB/s`)**, and **100G/200G RoCEv2 (`9–20 GiB/s`)**.
2. **Blackwell `sm_121a` Pure MXFP4 Engine (`ds41-mxfp4-lossless-gb10/src/unit_gpu_v8_asch_mxfp4.cu`)**:
   - Non-volatile Blackwell PTX `cvt.rn.f16x2.e2m1x2` 2-neuron fused GEMV (**`152.1 GiB/s`** at `m=1`, **`max_abs_err = 1.77e-08`**) + Dual-Stream `Fused (m=1..2) ∥ TC16 (m>=3)`.
   - **Zero-Shot All-Token Next-Layer Router Lookahead (`'ZR72'`)** with multi-token voting (`min_votes=2`), non-blocking `try_reap`, and **2-Hop `L → L+2` fallback** (**`87.0%`** prefetch precision).
   - **Per-Step Closed-Loop `reap_delta_ms` Controller + S3-FIFO Frequency-Gated Admission** (`FREQ_GATE_ADMIT=1`).
   - Generalized across contiguous, offset (`LingSante L04..L71`), and interleaved (`NemoChonk 36/92L`) MoE topologies (`kMaxExpertsSupported = 1024`).
3. **Zero-Sudo 100GbE/200GbE RoCEv2 + 80 GiB Tier-2 RAM Cache (`kisn_v8_roce_pack_server.cpp` / `kisn_v8_roce_pack_client.hpp`)**:
   - Streams `200–341 GiB` exact MXFP4 packs from a remote SSD RAID0 fronted by an **explicit in-process CLOCK-LRU RAM cache** (avoiding Linux OS pagecache folio thrashing), verified at **`97.81 Gb/s` raw RDMA / `9.02 GiB/s` wire+4T-copy** with **`0 B` local SSD usage on GB10** and **`Swap = 0 B`**.

---

## 1. Verified Benchmarks — Single Stock Gen 4 DGX Spark GB10 (`4.85 GiB/s` NVMe, `Swap = 0 B`)

All runs use **100% unmodified official 4-bit MXFP4 (`DeepSeek-V4.1-Flash-1214`, `KL = 0.000`)** on a stock 1 TB GB10 (`PCIe Gen 4 ×4`, measured `4.85 GiB/s` = `5.2 GB/s`).

### 1A. Single-User `B = 1` (`T = 0.0`, Same-Context Chat vs. 6-Domain Forced Switching)

| Engine Version | 6-Domain Switch **COLD** | 6-Domain Switch **WARM** (E2E) | Same-Context **JA** | Same-Context **EN Math** | Swap | Raw JSON |
|---|---:|---:|---:|---:|---:|---|
| `v7.0c` (`'ASCH'` + FP32 `__shfl_sync`) | `9.46 tok/s` | `9.76 tok/s` (`8.43`) | — | **`28.35 tok/s`** (`n_max=5`) | `0 B` | [`v70c`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v70c_asch.json) |
| `v7.2b` (Dual-Stream + `'ZR72'` `87.0%` prec.) | `9.68 tok/s` | `9.93 tok/s` (`8.53`) | `19.09 tok/s` | `25.80 tok/s` | `0 B` | [`v72b`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v72b.json) |
| **★ V8 (`v7.3`: Per-step `reap` + S3-FIFO + 2-Hop `'ZR72'`)** | **`10.13 tok/s`** | **`10.18 tok/s`** (**`8.75`**) | **`19.30 tok/s`** *(E2E `18.62`)* | **`25.75 tok/s`** *(E2E `23.42`)* | **`0 B`** | [`v73_break10`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v73_break10.json) |

### 1B. Official [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `--mode quick` (`n = 30` Interleaved Prompts × 160 tok, `0` Drops, `Swap = 0 B`)

| Category (`n`) | **KISN V8 (`llama.cpp` + ASCH) — Stock Gen 4 NVMe (`5.2 GB/s`)** | Reference: `ds41-fast` TP=1 (Custom C++) — Gen 5 NVMe (`10.0 GB/s`) | SSD-BW Normalized Efficiency |
|---|---:|---:|---:|
| **ALL (geomean, `n=30`)** | **`8.41 tok/s`** `[8.1, 8.8]` *(median TTFT `156.8 ms`)* | `19.4 tok/s` | **KISN V8 `1.62`** vs `1.94` (**`83.5%`**) |
| Structured / Multilingual / Code | **`9.4` / `8.8` / `8.3 tok/s`** | `21.4` / `18.5` / `19.8 tok/s` | [`speedbench_v73_quick_gb10_gen4.json`](ds41-mxfp4-lossless-gb10/benchmarks/speedbench_v73_quick_gb10_gen4.json) |
| Agentic / LongCtx / Prose | **`8.2` / `8.1` / `8.1 tok/s`** | `19.5` / `18.5` / `19.2 tok/s` | `0` drops, `Swap = 0 B` |

- **Multi-Sequence Parallel Throughput**: `B = 16`: **`19.13 tok/s`** (`9.13` E2E) · `B = 32`: **`26.44–29.37 tok/s`** (**`16.38`** E2E @ 128t) — [`par16_32`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_par16_32.json), [`b32_e2e`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json).

---

## 2. Verified Benchmarks — 100GbE RoCEv2 + 80 GiB Tier-2 RAM Cache Multi-Model (`0 B` Local SSD on GB10, `Swap = 0 B`)

Streaming **100% unmodified official MXFP4 experts** from a remote SSD RAID0 (`2× Lexar NQ790 4TB`) fronted by an **80 GiB in-process Tier-2 RAM CLOCK-LRU cache** (`kisn_v8_roce_pack_server` v8.2) over 100GbE RoCEv2 directly into GB10:

| Target Model | Measurement Scope | Remote Pack | 100GbE RoCEv2 + 80G Tier-2 RAM Result | Sustained RoCE BW | Quality / Parity | Raw JSON |
|---|---|---:|---|---:|---|---|
| **DeepSeek-V4.1-Flash (552B)** *(40 MoE `L00..L39`, DSpark)* | **Full E2E `llama-server`** (`T = 0`) | `271 GiB` (`18 MiB/exp`) | **COLD `9.61` · WARM `9.15`** (E2E `7.98`) · **Same-Ctx `18.91–26.30 tok/s`** | **`6.32 GiB/s`** | `100%` Lossless MXFP4, all outputs clean | [`ds41_roce`](ds41-mxfp4-lossless-gb10/benchmarks/ds41_gb10_mxfp4_v8_roce_ramcache.json) |
| **LingSante-3.1-flash (560B)** *(68 MoE `L04..L71`, Pure AR)* | **Full E2E `llama-server`** (`T = 0`, no drafter) | `341 GiB` (`10 MiB/exp`) | **COLD `2.75`** (`3.32` peak) · **WARM `2.69`** (E2E `2.54`) · **Same-Ctx `3.11 tok/s`** | **`4.1–5.00 GiB/s`** | `100%` Lossless MXFP4, **`15,015`** `'ZR72'` prefetches, `11/11` JA medical/math/code clean | [`lingsante_roce`](ds41-mxfp4-lossless-gb10/benchmarks/lingsante_gb10_mxfp4_v8_roce.json) |
| **NemoChonk-Flash (422B-A24B)** *(36 interleaved MoE / 92L, top-10)* | **Real-Weight 36L MoE Component** *(Spine `+45 ms` est. shown separately)* | `200.8 GiB` (`11.16 MiB/exp`) | **Measured 36L MoE**: `T=1` 95% hit **`67.1 ms`** *(est full `8.92 tok/s`)* · `T=1` warm switch **`194.5 ms`** (`1.87×` vs cold `363 ms`, **`70%` Tier-2 RAM hit**) · `T=4` MTP 95% hit **`174.8 ms`** *(est `14.56 tok/s`)* · `T=4` warm **`394.0 ms`** *(est `7.29 tok/s`)* | **`4.38–6.52 GiB/s`** | **Gate-1 `max_abs_err = 8.382e-09`, `cos = 1.000000000` (`100%` Lossless)** on real `L05.E00` `squared_relu` | [`nemochonk_roce`](ds41-mxfp4-lossless-gb10/benchmarks/nemochonk_gb10_mxfp4_v8_roce.json) |

---

## 3. Multi-Model `'ASCH'` v1.1 Compiled Matrix & Architecture

<p align="center">
  <img src="ds41-mxfp4-lossless-gb10/docs/gb10_mxfp4_v70c_block_diagram.png" alt="KISN V8 Block Diagram" width="880" /><br/>
  <img src="ds41-mxfp4-lossless-gb10/docs/gb10_mxfp4_improved_timing_chart.png" alt="KISN V8 Bandwidth-Occupancy Timing Chart" width="880" />
</p>

| Target Model | MoE Topology | GB10 Gen 4 (`4.85 GiB/s`) | GB10 Gen 5 (`10.5 GiB/s`) | 200G RoCE (`20 GiB/s`) | `'ASCH'` Binary | Launcher |
|---|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash (552B)** | 40 MoE (`L00..L39`), 384 exp, top-8 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=8, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `492 B` | [`run_v8_asch_mxfp4.sh`](ds41-mxfp4-lossless-gb10/scripts/run_v8_asch_mxfp4.sh) |
| **LingSante-3.1-flash (560B)** | 68 MoE (`L04..L71`), 512 exp, top-8 | `wrap_k=4, zr_k=1, lv69=1` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `716 B` | [`run_v8_lingsante.sh`](ds41-mxfp4-lossless-gb10/scripts/run_v8_lingsante.sh) |
| **NemoChonk-Flash (422B-A24B)** | 36 interleaved MoE / 92L, 512 exp, top-10 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `460 B` | [`run_v8_nemochonk.sh`](ds41-mxfp4-lossless-gb10/scripts/run_v8_nemochonk.sh) |
| **Kimi-3.1-Pro (2.78T)** | 92 MoE (`L01..L92`), 896 exp, top-8 | *(Orchestra 136G RAID0: `wrap_k=8, zr_k=3, mb=8, lv69=1`)* | — | — | `908 B` | [`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md) |

### Quick Start

```bash
# 1. Compile an 'ASCH' binary schedule for your measured hardware profile & model:
python3 ds41-mxfp4-lossless-gb10/asch/automaton_scheduler_compiler.py \
  --hw-profile ds41-mxfp4-lossless-gb10/asch/compiled_examples/hw_profile_gb10_gen5.json \
  --model-profile ds41-mxfp4-lossless-gb10/asch/compiled_examples/ds41_per_layer_allocation.json \
  --cache-gib 94.5 --out-dir /tmp/asch_v8_compiled

# 2. Launch DS41-552B on local NVMe (or set LLAMA_UNIT_GPU_ROCE_HOST=<ip> for 0 B local SSD RoCEv2):
MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
EXACT_PACK=/path/to/ds41_1214_exact_pack \
H64_STUB=/path/to/ds41_1214_meta_h64_stub \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
  ./ds41-mxfp4-lossless-gb10/scripts/run_v8_asch_mxfp4.sh

# 3. Optional Zero-Sudo 100GbE/200GbE RoCEv2 Pack Server with 80 GiB Tier-2 RAM Cache:
g++ -O3 -std=c++17 ds41-mxfp4-lossless-gb10/src/kisn_v8_roce_pack_server.cpp -libverbs -lpthread -o kisn_v8_roce_pack_server
./kisn_v8_roce_pack_server --pack-dir /path/to/ds41_1214_exact_pack --host <PEER-IP> --port 19420 --dram-cache-gib 80

# 4. Turnkey NemoChonk-Flash-422B & NemoChonk-Nano-95B Installer (upstream llama.cpp + V8 MXFP4 Latent-MoE CUDA op):
./ds41-mxfp4-lossless-gb10/scripts/install_nemochonk_v8_gb10.sh --install-dir /opt/kisn-v8-nemochonk
```

---

## 4. Previous Generations (`legacy/` Archive)

All pre-V8 documentation, patches, and experimental modules (`ECC-KTR4`, V2–V6 `llama.cpp` patches, visual & matrix-automaton prototypes) are cleanly archived under [`legacy/`](legacy/README.md) (not required to build or run V8.1 or V9):

- **Archive Index**: [`legacy/README.md`](legacy/README.md)
- **Archived Pre-V8 Main Guide**: [`legacy/docs/LEGACY_V1_V7_README_EN.md`](legacy/docs/LEGACY_V1_V7_README_EN.md) · [`legacy/docs/LEGACY_V1_V7_README_JA.md`](legacy/docs/LEGACY_V1_V7_README_JA.md)
- **Archived Modules**: [`legacy/ds41-trellis-v2/`](legacy/ds41-trellis-v2/README.md) (`ECC-KTR4`) · [`legacy/kisn-visual-ep/`](legacy/kisn-visual-ep/README.md) · [`legacy/kisn-matrix-automaton/`](legacy/kisn-matrix-automaton/README.md) · [Methodology](legacy/docs/BENCHMARKS_AND_METHODOLOGY_EN.md) · [Preprint PDF v3.3](paper/KISN_ECC_KTR4_Preprint.pdf)

---

## 5. Clean-Room Audit, Credits & License

All V8 code (`unit_gpu_v8_asch_mxfp4.cu`, `automaton_scheduler_compiler.py`, `kisn_v8_roce_pack_server.cpp`, `kisn_v8_roce_pack_client.hpp`, `bench_nemochonk_v8_roce_gb10.cu`) is **100% clean-room original MIT code** with **zero code copied** from external engines (automated audit against all 809 files of `knapcio/ds41-fast`: **0 shared function names**, **0 copied logic blocks**). Zero model weights are redistributed.

We gratefully credit the projects and papers that inspired key ideas:
- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)** — Foundational runtime, GGUF format, CUDA backend, and OpenAI-compatible server.
- **[DeepSeek AI (`DeepSeek-V4.1-Flash-1214` / `DSpark`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, **Mistral AI (`NemoChonk-Flash-422B-A24B`)**, and **LingSante-3.1-flash** — Official 4-bit MXFP4 model weights & architectures.
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT)** & **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** — Inspired 3 clean-room ideas: non-uniform layer slot allocation (`CAP_PROFILE=routed`), zero-shot next-layer router prefetching (`DS41_OFFLOAD_ROUTER_PRED` → our multi-token voting & 2-Hop `'ZR72'`), and low-recall skip layers (`L0, L1, L15, L16`); `speedbench` was used for standardized cross-domain benchmarking.
- **Academic Prior Art**: **AdapMoE** (2024), **MoE-Infinity** (2024), **HOBBIT** (2024) · **Pre-gated MoE** (ISCA 2024), **Fate** (2025), **ProMoE** (2024) · **S3-FIFO** (Yang et al., SOSP 2023).

**License**: MIT License.
