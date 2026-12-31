# KISNnoichigeki V9.1 — Unified 3-Mode 552B CUDA Engine (Strict Pure MXFP4 + `TIEQ-v2` + `TIEQ-v3` / `Mixed Edge-4L` on 1× DGX Spark)

[🇯🇵 日本語 (Japanese)](README_JA.md) · 🚀 **[V9.1 Package (`ds41-v9-tieqv3-gb10`)](ds41-v9-tieqv3-gb10/README.md)** · 📦 **[V8.1 Pure MXFP4 Package (`ds41-mxfp4-lossless-gb10`)](ds41-mxfp4-lossless-gb10/README.md)** · 📘 **[ASCH Spec](ds41-mxfp4-lossless-gb10/docs/ASCH_SPEC_AND_GUIDE.md)** · 📄 **[Preprint PDF v3.3](paper/KISN_ECC_KTR4_Preprint.pdf)** ([DOI: `10.5281/zenodo.25402880`](https://doi.org/10.5281/zenodo.25402880))

## ★ **V9.1 (Zero-Dependency 1-Binary, 3-Mode: Strict Pure MXFP4 `io_uring` `10.24 tok/s` + `TIEQ-v2` + `Mixed Edge-4L` + `1M` Context)** — 2026-12-31

<p align="center">
  <img src="ds41-v9-tieqv3-gb10/docs/kisn_v9_tieqv3_poster_en.jpg" alt="KISNnoichigeki V9 / V9.1 Technical Poster (English)" width="960" />
</p>

> **What's New in V9.1 (`ds41-v9-tieqv3-gb10/`)**: One zero-dependency CUDA (`sm_121a`) binary (`build/sd_server`) auto-detects and runs **① 100% Strict Lossless Pure Official MXFP4 (`4.25 bpw`, 40-layer Logits `Cos = 0.99974`, `SQNR = 32.83 dB`, `KL = 0.0009`, Top-1 exact match)**, **② `TIEQ-v2` (`2.25 bpw`)**, and **③ 100% RAM `TIEQ-v3` (`1.53 bpw`) / Asymmetric `Mixed Edge-4L` (`1.68 bpw`)**. Pure MXFP4 combines Blackwell PTX `cvt.rn.f16x2.e2m1x2` (`226.5 GiB/s`, `0 B` spill) + native **`io_uring` Zero-Copy `O_DIRECT`** (`4.90 GiB/s = 5.26 GB/s` sustained Gen4 TLC) + Zero-Overhead M2 Lookahead (`95.0–96.4%` precision) + S3-FIFO / `prefill_bypass_admit`, reaching **WARM `10.24 tok/s` decode on stock Gen4 NVMe (`Swap = 0 B`, beating V8.1 `9.91 tok/s` on identical prompts; `ja_history 11.88`, `math_2nd 13.93`, SSD-BW efficiency `1.95 tok/s/(GB/s)` matching `ds41-fast`'s `1.94`)**. `Mixed Edge-4L` (`L36..39` 3.06b) adds `323–477 ms` TTFT, pure Japanese `ja_reason`, and `1M` default `max_tokens` (`3.76 GiB` KV/slot). Full details: [`ds41-v9-tieqv3-gb10/README.md`](ds41-v9-tieqv3-gb10/README.md).
>
> **Honest AI Attribution, Precision & `ds41-fast` Disclosure**: `TIEQ-v3`, `Mixed Edge-4L/10L`, and `TIEQ-v2` are **lossy** compressions (exact 40-layer logits `Cos / SQNR / KL` vs. official unmodified 4-bit MXFP4 are reported below; use **Pure MXFP4** or V8.1 for strict lossless). While V9.1 Pure MXFP4 matches `ds41-fast`'s per-GB/s efficiency (`1.95` vs `1.94 tok/s/(GB/s)`), beating `ds41-fast`'s Gen5 (`10.0 GB/s`) absolute `19.4 tok/s` on `B=1` cold prompts using a stock Gen4 (`5.26 GB/s`) SSD in strict lossless is physically bounded by Gen4 NVMe bandwidth. All mathematical formulations, CUDA/C++ kernels, and `io_uring` implementation were **conceived, derived, and implemented by an AI assistant (Antigravity / Gemini)** under the human maintainer's hardware provisioning, direction, and live verification.

| V9.1 `DS41-552B` (`1× DGX Spark GB10`, Stock Gen4 NVMe, `Swap = 0 B`) | Avg Bits / 40L Logits vs. Official MXFP4 | Throughput (`B=1` Decode / Same-Ctx / Batch) | Notes |
|---|---:|---|---|
| **★ V9.1 `Pure MXFP4` (Strict Lossless, `271 GiB` SSD)** | **`4.25 bpw`** · **`Cos 0.99974`, `32.83 dB`, `KL 0.0009`** *(Top-1 exact)* | **WARM `10.24 tok/s`** *(beats V8.1 `9.91`; `ja_history 11.88`, `math_2nd 13.93`)* · `B=4/8`: `5.58 / 5.48` E2E | **`io_uring` `4.90 GiB/s`**, `226.5 GiB/s` PTX, **eff `1.95 tok/s/(GB/s)`** |
| **V9.1 `TIEQ-v2` (Lossy, `144 GiB` SSD, 66% RAM)** | `2.25 bpw` · **`Cos 0.9445`, `9.67 dB`, `KL 0.196`** | **`22.25 tok/s`** WARM · Same-Ctx **`35.19`** · `B=8/16`: **`26.41 / 23.53`** | Zero-Copy `O_DIRECT` + All-40L M2 (`95.7–99.1%`) |
| **V9.1 `Mixed Edge-4L` (Lossy, `L36..39` 3.06b)** | **`1.68 bpw`** · `Cos 0.9276`, `8.53 dB`, `KL 0.273` | **`25.88 / 26.15 tok/s`** (`23.45` E2E) · Same-Ctx **`28.98 / 24.77`** · `B=4/8`: **`23.11 / 24.49`** | **TTFT `323–477 ms`**, `ja_reason` pure JA, `1M` ctx (`3.76 GiB` KV\*) |
| **V9 `TIEQ-v3` (Lossy, 100% RAM, `97.03 GiB`)** | `1.53 bpw` · `Cos 0.9129`, `7.78 dB`, `KL 0.352` | **`32.60 tok/s`** *(peak **`51.50`**)* · `B=8/16`: **`45.29 / 46.53`** | `SSD I/O = 0.0 ms`, `12.4K` PP `150 t/s` (`55 ms` hit) |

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
./kisn_v8_roce_pack_server --pack-dir /mnt/nvme0/ds41_1214_exact_pack --host 192.168.100.11 --port 19420 --dram-cache-gib 80

# 4. Turnkey NemoChonk-Flash-422B & NemoChonk-Nano-95B Installer (upstream llama.cpp + V8 MXFP4 Latent-MoE CUDA op):
./ds41-mxfp4-lossless-gb10/scripts/install_nemochonk_v8_gb10.sh --install-dir /opt/kisn-v8-nemochonk
```

---

## 4. Previous Generations (Pre-V8 Archive & Sub-Modules)

All pre-V8 documentation (`ECC-KTR4` adaptive mixed-precision, 2.78T Kimi on `6× V100 + 2× RTX 3090`, visual & FPGA modules) has been moved to lower-tier archive pages:

- **Archived Pre-V8 Main Guide**: [`docs/LEGACY_V1_V7_README_EN.md`](docs/LEGACY_V1_V7_README_EN.md) · [`docs/LEGACY_V1_V7_README_JA.md`](docs/LEGACY_V1_V7_README_JA.md)
- **Sub-Modules**: [`ds41-mxfp4-lossless-gb10/`](ds41-mxfp4-lossless-gb10/README.md) (V8 Core) · [`ds41-trellis-v2/`](ds41-trellis-v2/README.md) (`ECC-KTR4`) · [`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md) (Kimi 2.78T) · [`kisn-visual-ep/`](kisn-visual-ep/README.md) · [`kisn-matrix-automaton/`](kisn-matrix-automaton/README.md) · [Methodology](docs/BENCHMARKS_AND_METHODOLOGY_EN.md) · [Preprint PDF v3.3](paper/KISN_ECC_KTR4_Preprint.pdf)

---

## 5. Clean-Room Audit, Credits & License

All V8 code (`unit_gpu_v8_asch_mxfp4.cu`, `automaton_scheduler_compiler.py`, `kisn_v8_roce_pack_server.cpp`, `kisn_v8_roce_pack_client.hpp`, `bench_nemochonk_v8_roce_gb10.cu`) is **100% clean-room original MIT code** with **zero code copied** from external engines (automated audit against all 809 files of `knapcio/ds41-fast`: **0 shared function names**, **0 copied logic blocks**). Zero model weights are redistributed.

We gratefully credit the projects and papers that inspired key ideas:
- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)** — Foundational runtime, GGUF format, CUDA backend, and OpenAI-compatible server.
- **[DeepSeek AI (`DeepSeek-V4.1-Flash-1214` / `DSpark`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, **Mistral AI (`NemoChonk-Flash-422B-A24B`)**, and **LingSante-3.1-flash** — Official 4-bit MXFP4 model weights & architectures.
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT)** & **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** — Inspired 3 clean-room ideas: non-uniform layer slot allocation (`CAP_PROFILE=routed`), zero-shot next-layer router prefetching (`DS41_OFFLOAD_ROUTER_PRED` → our multi-token voting & 2-Hop `'ZR72'`), and low-recall skip layers (`L0, L1, L15, L16`); `speedbench` was used for standardized cross-domain benchmarking.
- **Academic Prior Art**: **AdapMoE** (2024), **MoE-Infinity** (2024), **HOBBIT** (2024) · **Pre-gated MoE** (ISCA 2024), **Fate** (2025), **ProMoE** (2024) · **S3-FIFO** (Yang et al., SOSP 2023).

**License**: MIT License.
