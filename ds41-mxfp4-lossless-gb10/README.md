# KISNnoichigeki V8 — Universal `'ASCH'` Automaton Compiler & 100% Lossless Pure MXFP4 Engine for `llama.cpp`

[🇯🇵 日本語 (Japanese)](README_JA.md) · 📘 **[ASCH Spec & Guide](docs/ASCH_SPEC_AND_GUIDE.md)** · 📄 **[Core Tech One-Pager](docs/CORE_TECH_ONEPAGER.md)** · 🖼️ **[Technical Poster (EN)](docs/asch_v8_technical_poster_en.png)** · 📊 **[Raw Benchmark Logs](benchmarks/)**

> **100% Unmodified Official 4-bit MXFP4 (`KL = 0.000`) · Generic `llama.cpp` Drop-In Engine · Multi-Model (`DS41-552B` / `LingSante-560B` / `NemoChonk-422B` / `Kimi-2.78T`) · Auto-Adapts to Gen 4 NVMe, Gen 5 NVMe & 200G RoCE NVMe-oF · `Swap = 0 B`**

<p align="center">
  <img src="docs/asch_v8_technical_poster_en.png" alt="KISNnoichigeki V8 ASCH v1.1 Automaton Scheduler Compiler Technical Poster (English)" width="960" />
</p>

---

## ★ What's New in **V8.1 (`Synapse-Direct`)** — 2026-12-28

> **100% Unmodified 4-bit MXFP4 Lossless · Local Gen4 NVMe (`4.59 GiB/s` Measured) + Local Gen5 NVMe (`10.0 GiB/s` Conservative Est. & Precompiled `.asch`) · `Swap = 0 B` · Full Changelog & Bug Fixes: [`CHANGELOG.md`](CHANGELOG.md)**

<p align="center">
  <img src="docs/synapse_direct_v81_poster_en.jpg" alt="Synapse-Direct V8.1 Technical Poster (English)" width="960" />
</p>

1. **Direct-Coupled Attention→Expert Residual Router (`'ZR72'`, `scripts/train_synapse_direct_routers.py`)**: Strictly held-out verified (`80/20` chronological split, zero regressions across all 39 transitions) with large gains on residual-jump layers (**`L00→L01 +10.2 pp R@8`**, **`L14→L15 +13.7 pp R@8 / +18.4 pp R@16`**, **`L18→L19 +5.4 pp`**), achieving **`80.9%` live prefetch hit rate (`5,344 / 6,604`)** on GB10 Gen4 NVMe.
2. **True GPU Compute ∥ Lookahead + NVMe Prefetch Overlap (`src/unit_gpu_v81_synapse_direct_mxfp4.cu`)**: Launches fused MXFP4 (`m=1..2`) and Blackwell FP4 Tensor Core (`m≥3`) hit kernels **first**, overlapping `'ZR72'` lookahead + `io_uring O_DIRECT` NVMe prefetch submission behind active GPU execution.
3. **Built-in 0.1 ms Step-Breakdown Profiler (`[SDV2_STEP_PROF]`) + Gen4 & Gen5 (`10.0 GiB/s`) Compiled `'ASCH'` Schedules (`asch/synapse_direct_v81/`)**:
   - Measured Gen4 (`4.59 GiB/s`, `403` steps): NVMe `io_ms` is **`68.34%`** of decode time (`GPU = 31.66%`; on `tc=6`, `446.8 ms = 103.3 ms GPU + 343.5 ms IO`).
   - Conservative sustained Gen5 NVMe (`10.0 GiB/s` random 18 MiB `O_DIRECT`, scaling **only** `io_ms` while keeping GPU time 100% fixed): **`1.59×` overall speedup (`tc=6`: `446.8 ms → 261.1 ms`, `1.71×`)**.
4. **Key V8.1 Bug Fixes** (see full details in [`CHANGELOG.md`](CHANGELOG.md)):
   - **Demand-Driven Non-Blocking Reap**: Removed unconditional `bool need_wait = (il == 0)` sync stall (`tail_sync = 0.0 ms`, `reap = 1.3–5.2 ms/step`).
   - **Speculative `prefill_bypass_admit` Threshold Fix (`tc >= 8 → tc > 20`)**: Prevents speculative verification (`tc = 2..16`) from bypassing CLOCK-LRU admission.
   - **`.asch` `wrap_pf_k` Override Fix**: Explicit `LLAMA_UNIT_GPU_GAP_PREFETCH_K` now overrides `.asch` defaults.
   - **Unlocked Residual-Jump Layers `L01 / L15` (`LLAMA_UNIT_GPU_ZR_SKIP_LAYERS=0`)**: Unlocks `Synapse-Direct`'s two highest-gain jump layers previously skipped by legacy v7.2 defaults.
   - **Standalone DS41 `libllama.so` Pinning**: Prevents multi-model build contamination from degrading DSpark hidden-state extraction (`46–69%` → `80.8–84.9%` aggregate, `91.0%` on `code_py`).

| V8.1 `Synapse-Direct` (Pure MXFP4, `96.0 GiB`, `Swap = 0 B`) | COLD 6-Domain | WARM 6-Domain | WARM E2E | SAME-CTX `math_2nd` | SAME-CTX `ja_jokyu_2nd` | Raw JSON / Schedule |
|---|---:|---:|---:|---:|---:|---|
| **Local Gen4 NVMe *(GB10 Measured, `4.59 GiB/s`)*** | **`10.12 tok/s`** *(dft `84.9%`)* | **`9.91 tok/s`** *(dft `80.8%`)* | **`8.57 tok/s`** *(+36.2% vs v1.0)* | **`25.97 tok/s`** *(E2E `23.73`)* | **`16.92 tok/s`** *(E2E `16.40`)* | [`ds41_gb10_mxfp4_v81_synapse_direct_gen4_and_gen5est.json`](benchmarks/ds41_gb10_mxfp4_v81_synapse_direct_gen4_and_gen5est.json) |
| **Local Gen5 NVMe *(Conservative `10.0 GiB/s` Est.\*)*** | **`~16.06 tok/s`** | **`~15.72 tok/s`** | **`~13.59 tok/s`** | **`~32.5 tok/s`** | — | [`automaton_schedule_gen5_10g.asch`](asch/synapse_direct_v81/automaton_schedule_gen5_10g.asch) |

### One-Command Install on 1× NVIDIA DGX Spark (Prebuilt ARM64 `sm_121a` V8.1 Package)
Download [`ds41-mxfp4-lossless-gb10-v8.1-synapse-direct-arm64.tar.gz`](https://github.com/lynnlynnz3/KISNnoichigeki/releases/tag/ds41-mxfp4-lossless-gb10-v8.1) (prebuilt `libggml-cuda.so`, pinned DS41 `libllama.so`, `gguf_to_ds41_exact_pack`, `ds41_synapse_direct_routers.bin`, `ds41_hot_manifest.bin`, `ds41_1214_meta_h64_stub`, and Gen4/Gen5 `.asch` schedules) automatically via:
```bash
./scripts/install_mxfp4_v81_dgx_spark.sh
```

### Required Model Assets (`MODEL_GGUF` / `EXACT_PACK` / `H64_STUB`)
| Variable | What it is | Where to obtain / generate |
|---|---|---|
| `MODEL_GGUF` | First shard (`*-00001-of-00044.gguf`) of official `DeepSeek-V4.1-Flash-1214` MXFP4 GGUF (used for Attention / Router / Shared Expert / Engram / Embeddings) | Download official weights from Hugging Face [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and convert/download as `llama.cpp`-compatible MXFP4 GGUF shards. |
| `EXACT_PACK` | `hot-00.bin..hot-39.bin` (`271 GiB`, 8 KiB-aligned unmodified 4-bit MXFP4 routed experts, `KL = 0.000`) | Generate directly from the MXFP4 GGUF directory using bundled [`scripts/build_ds41_exact_pack.sh`](scripts/build_ds41_exact_pack.sh) (wraps [`src/gguf_to_ds41_exact_pack.cpp`](src/gguf_to_ds41_exact_pack.cpp)):<br>`/opt/ds41-mxfp4-lossless/scripts/build_ds41_exact_pack.sh /path/to/ds41_mxfp4_gguf_dir /path/to/ds41_1214_exact_pack 16` |
| `H64_STUB` | `ds41_h64vq_L00.bin..L39.bin` (`532 KiB` total, weight-free `KISNH64V` shape-metadata header for V8/V8.1 Pure MXFP4 mode) | **Bundled & auto-installed** at `/opt/ds41-mxfp4-lossless/models/ds41_1214_meta_h64_stub` (and auto-generated on demand by [`scripts/gen_h64_meta_stub.py`](scripts/gen_h64_meta_stub.py)). Launchers default to this path automatically. |

---

## What's New in KISNnoichigeki V8 (`v8.0-asch-mxfp4`)

1. **First-Run Lossless Self-Profiler + `'ASCH'` v1.1 Automaton Scheduler Compiler (`asch/automaton_scheduler_compiler.py`)**:
   - On first launch (~15 s), profiles GPU memory bandwidth across `m = 1..4` and NVMe throughput, verifies every candidate CUDA kernel against an exact FP32 scalar reference (**`max_abs_err = 1.49e-08`**), and compiles a **`460–908 B`** binary Automaton schedule (`'ASCH'`) for O(1) zero-overhead runtime dispatch.
   - **Auto-Scales Across Storage Tiers (Gen 4 / Gen 5 / 200G RoCE NVMe-oF)**:
     - **PCIe Gen 4 ×4 (`~4.85 GiB/s`, `3.62 ms/exp`)**: `wrap_pf_k=4`, `zr_k=1`, `miss_batch=4`
     - **PCIe Gen 5 ×4 (`~10.5 GiB/s`, `1.67 ms/exp`)**: `wrap_pf_k=8..10`, `zr_k=2`, `miss_batch=8`
     - **200G RoCE NVMe-oF RAM Pool (`~20 GiB/s`, `0.88 ms/exp`)**: `wrap_pf_k=12`, `zr_k=4`, `miss_batch=8`
2. **V8 Lossless Blackwell `sm_121a` CUDA Engine (`src/unit_gpu_v8_asch_mxfp4.cu`)**:
   - **Non-volatile Blackwell PTX `cvt.rn.f16x2.e2m1x2` 2-neuron fused kernel** (`152.1 GiB/s` at `m=1`, `142.4 GiB/s` at `m=2`, `max_abs_err = 1.77e-08`) + **Dual-Stream `Fused (m=1..2) ∥ TC16 (m>=3)`** concurrent execution.
   - **Zero-Shot All-Token Next-Layer Router Lookahead (`'ZR72'`)** with multi-token consensus voting (`min_votes=2`), 1:1 layer-width matching (`k=1` on Gen 4, `k=2` on Gen 5), non-blocking `try_reap`, and **2-Hop `L → L+2` fallback** (`7.4 ms` hide window), reaching **`87.0%` prefetch precision (`3,666 / 4,216`)**.
   - **Per-Step Closed-Loop `reap_delta_ms` Controller + S3-FIFO Frequency-Gated Admission (`FREQ_GATE_ADMIT=1`)** preventing one-hit wonders from evicting hot working-set experts.
3. **Multi-Model Ready (`DS41-552B` / `LingSante-560B` / `NemoChonk-422B` / `Kimi-2.78T`)**:
   - Generalized `kMaxExpertsSupported = 1024`, dynamic `first_moe_layer .. n_layers_span`, non-contiguous & interleaved MoE layer discovery (`find_next_valid_moe_layer`, skipping LingSante's 4 dense prefix layers `L00..L03` and NemoChonk's 56 interleaved GDP/DSA/Dense layers!), and configurable `LLAMA_UNIT_GPU_ZR_SKIP_LAYERS`.
   - Includes **13 precompiled `'ASCH'` schedules** across all 4 models × Gen 4 / Gen 5 / 200G RoCE / Orchestra RAID0 (`asch/compiled_examples/v8_matrix_summary.json`).
4. **Zero-Install Node-2 200G RoCE NVMe-oF Support (`scripts/setup_roce_nvmeof_pool.sh`)**:
   - Export a second Spark's spare RAM (`brd`) or NVMe over standard Linux kernel `nvmet-rdma` so Node-1's `ASCH` + `io_uring O_DIRECT` engine transparently scales to `~20 GB/s` with **zero second `llama.cpp` install**.

---

## Verified Benchmarks on 1× NVIDIA DGX Spark GB10 (Stock PCIe Gen 4 ×4 NVMe `4.85 GiB/s` = `5.2 GB/s`, `Swap = 0 B`)

All numbers below use **100% unmodified official 4-bit MXFP4 weights (`KL = 0.000`)** on a **single stock 1 TB NVIDIA DGX Spark GB10** (`nvme0n1: ESL01TBTLCZ-27J2-TYN`, `16.0 GT/s PCIe Gen 4 ×4`, measured `4.85 GiB/s`).

### 1. Single-User `B = 1` Progression (Same-Context Chat vs. 6-Domain Forced Switching, `T = 0.0`)

| Engine Version | 6-Domain Switch **COLD** | 6-Domain Switch **WARM** (E2E) | Same-Context **JA** (`ja_jokyu_2nd`) | Same-Context **EN Math** (`math_2nd`) | Swap | Raw JSON |
|---|---:|---:|---:|---:|---:|---|
| `v6.6` (Previous V1.0) | `9.59` *(4 prompts)* | `9.84` *(4 prompts)* | — | — | `0 B` | [`benchmarks/`](benchmarks/) |
| `v7.0c` (`'ASCH'` + FP32 `__shfl_sync` `151 GiB/s`) | `9.46 tok/s` | `9.76 tok/s` (`8.43`) | — | **`28.35 tok/s`** (`181.3 ms/step`, `n_max=5`) | `0 B` | [`ds41_gb10_mxfp4_v70c_asch.json`](benchmarks/ds41_gb10_mxfp4_v70c_asch.json) |
| `v7.2b` (Dual-Stream + `'ZR72'` `k=1` `87.0%` prec.) | `9.68 tok/s` | `9.93 tok/s` (`8.53`) | `19.09 tok/s` | `25.80 tok/s` | `0 B` | [`ds41_gb10_mxfp4_v72b.json`](benchmarks/ds41_gb10_mxfp4_v72b.json) |
| **★ V8 (`v7.3`: Per-step `reap` + S3-FIFO + 2-Hop `'ZR72'`)** | **`10.13 tok/s`** | **`10.18 tok/s`** (**`8.75`**) | **`19.30 tok/s`** *(E2E `18.62`)* | **`25.75 tok/s`** *(E2E `23.42`)* | **`0 B`** | [`ds41_gb10_mxfp4_v73_break10.json`](benchmarks/ds41_gb10_mxfp4_v73_break10.json) |

### 2. Official [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `--mode quick` (30 Interleaved Prompts × 160 tok, `T = 0`, `0` Drops, `Swap = 0 B`)

Because `speedbench --mode quick` switches domain on every single request (`agentic → longctx → multilingual → prose → structured → code`), decode speed under cache misses scales linearly with NVMe read bandwidth:

| Category (`n` prompts) | **KISN V8 (`llama.cpp` + ASCH) — Stock Gen 4 NVMe (`5.2 GB/s`)** | Reference: `ds41-fast` TP=1 (Custom C++) — Gen 5 NVMe (`10.0 GB/s`) | SSD-BW Normalized Efficiency (`tok/s` per `GB/s` NVMe) |
|---|---:|---:|---:|
| **ALL (geomean, `n=30`)** | **`8.41 tok/s`** `[8.1, 8.8]` *(median TTFT `156.8 ms`)* | `19.4 tok/s` | **KISN V8: `1.62`** vs `ds41-fast: 1.94` (**`83.5%`**) |
| Structured (`n=4`) | **`9.4 tok/s`** *(peak `10.6`)* | `21.4 tok/s` | — |
| Multilingual (`n=4`) | **`8.8 tok/s`** *(peak `9.5`)* | `18.5 tok/s` | — |
| Code (`n=6`) | **`8.3 tok/s`** *(peak `9.8`)* | `19.8 tok/s` | — |
| Agentic (`n=4`) | **`8.2 tok/s`** *(peak `9.3`)* | `19.5 tok/s` | — |
| Long context (`n=4`) | **`8.1 tok/s`** *(peak `9.8`)* | `18.5 tok/s` | — |
| Prose (`n=8`) | **`8.1 tok/s`** *(peak `9.0`)* | `19.2 tok/s` | — |

Raw unedited `speedbench` log: [`benchmarks/speedbench_v73_quick_gb10_gen4.json`](benchmarks/speedbench_v73_quick_gb10_gen4.json).
> **Key Physics Takeaway**:
> - **Hit-dominated (Same-Context Chat)**: Memory-bandwidth & CUDA-kernel bound → **`19.3–28.4 tok/s`** even on Gen 4!
> - **Miss-dominated (Cross-Domain `speedbench`)**: NVMe-bandwidth bound (`3.62 ms/exp` on Gen 4 vs `1.67 ms/exp` on Gen 5 vs `0.88 ms/exp` on 200G RoCE NVMe-oF). On a Gen 5 Spark or 200G RoCE pool, `'ASCH'` v1.1 automatically unlocks `zr_k = 2..4`, `wrap_pf_k = 8..12`, and `miss_batch = 8`.

### 3. Multi-Sequence Parallel Throughput (`B = 16 / B = 32` Aggregate, `Swap = 0 B`)
- `B = 16`: **`19.13 tok/s`** aggregate (`9.13 tok/s` E2E) · `B = 32`: **`26.44–29.37 tok/s`** aggregate (**`16.38 tok/s`** E2E @ 128t) — logs in [`benchmarks/ds41_gb10_mxfp4_par16_32.json`](benchmarks/ds41_gb10_mxfp4_par16_32.json) & [`benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json).

### 4. Zero-Sudo 100GbE RoCEv2 + 80 GiB Tier-2 RAM Cache Multi-Model Benchmarks (`0 B` Local SSD on GB10, `Swap = 0 B`)

All 3 target models were benchmarked streaming **100% unmodified official MXFP4 experts** from a remote SSD RAID0 (`2× Lexar NQ790 4TB`) fronted by our **80 GiB in-process Tier-2 RAM CLOCK-LRU cache** (`src/kisn_v8_roce_pack_server.cpp` v8.2 + `src/kisn_v8_roce_pack_client.hpp`, verified `97.81 Gb/s` raw RDMA / `9.02 GiB/s` wire+4T-copy) over **100GbE RoCEv2** directly into GB10 (`0 B` local SSD used for experts, `Swap = 0 B`):

| Target Model | Measurement Scope | MoE Pack on Remote RAID0 | 100GbE RoCEv2 + 80G Tier-2 RAM Result | Sustained RoCE BW | Quality / Parity | Raw JSON |
|---|---|---:|---|---:|---|---|
| **DeepSeek-V4.1-Flash (552B)** *(40 MoE `L00..L39`, DSpark)* | **Full E2E `llama-server`** (`T = 0`) | `271 GiB` (`18 MiB/exp`) | **COLD `9.61` · WARM `9.15`** (E2E `7.98`) · **Same-Ctx `18.91–26.30 tok/s`** | **`6.32 GiB/s`** | `100%` Lossless MXFP4, all outputs clean *(note: QLC RAID0 background GC can cause occasional single-prompt dips)* | [`ds41_gb10_mxfp4_v8_roce_ramcache.json`](benchmarks/ds41_gb10_mxfp4_v8_roce_ramcache.json) |
| **LingSante-3.1-flash (560B)** *(68 MoE `L04..L71`, Pure AR)* | **Full E2E `llama-server`** (`T = 0`, no drafter) | `341 GiB` (`10 MiB/exp`) | **COLD `2.75` (peak `3.32`) · WARM `2.69`** (E2E `2.54`) · **Same-Ctx `3.11 tok/s`** | **`4.1–5.00 GiB/s`** | `100%` Lossless MXFP4, **`15,015`** `'ZR72'` lookahead prefetches, `11/11` JA medical/math/code outputs clean | [`lingsante_gb10_mxfp4_v8_roce.json`](benchmarks/lingsante_gb10_mxfp4_v8_roce.json) |
| **NemoChonk-Flash (422B-A24B)** *(36 interleaved MoE / 92L, top-10)* | **Real-Weight 36L MoE Component** *(Spine `+45 ms` est. shown separately)* | `200.8 GiB` (`11.16 MiB/exp`) | **Measured 36L MoE**: `T=1` 95% hit **`67.1 ms`** *(est full `8.92 tok/s`)* · `T=1` warm switch **`194.5 ms`** (`1.87×` vs cold `363 ms`, **`70%` Tier-2 RAM hit**) · `T=4` MTP 95% hit **`174.8 ms`** *(est full `14.56 tok/s`)* · `T=4` warm **`394.0 ms`** *(est `7.29 tok/s`)* | **`4.38–6.52 GiB/s`** | **Gate-1 `max_abs_err = 8.382e-09`, `cos = 1.000000000` (`100%` Lossless)** on real `L05.E00` `squared_relu` | [`nemochonk_gb10_mxfp4_v8_roce.json`](benchmarks/nemochonk_gb10_mxfp4_v8_roce.json) |

---

## Architecture & Timing Charts

<p align="center">
  <img src="docs/gb10_mxfp4_v70c_block_diagram.png" alt="KISN V8 Block Diagram" width="900" /><br/>
  <img src="docs/gb10_mxfp4_improved_timing_chart.png" alt="Before/After Bandwidth-Occupancy Timing Chart" width="900" />
</p>

---

## Multi-Model `'ASCH'` v1.1 Compiled Matrix (`asch/compiled_examples/v8_matrix_summary.json`)

| Target Model | MoE Topology | GB10 Gen 4 (`4.85 GiB/s`) | GB10 Gen 5 (`10.5 GiB/s`) | 200G RoCE Pool (`20 GiB/s`) | Binary | Launcher |
|---|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214 (552B)** | 40 MoE (`L00..L39`), 384 exp, top-8 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=8, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `492 B` | [`run_v8_asch_mxfp4.sh`](scripts/run_v8_asch_mxfp4.sh) |
| **LingSante-3.1-flash (560B)** | 68 MoE (`L04..L71`), 512 exp, top-8 | `wrap_k=4, zr_k=1, lv69=1` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `716 B` | [`run_v8_lingsante.sh`](scripts/run_v8_lingsante.sh) |
| **NemoChonk-Flash (422B-A24B)** | 36 interleaved MoE / 92L, 512 exp, top-10 | `wrap_k=4, zr_k=1, mb=4` | `wrap_k=10, zr_k=2, mb=8` | `wrap_k=12, zr_k=4, mb=8` | `460 B` | [`install_nemochonk_v8_gb10.sh`](scripts/install_nemochonk_v8_gb10.sh) |
| **Kimi-3.1-Pro (2.78T)** | 92 MoE (`L01..L92`), 896 exp, top-8 | *(Orchestra 136G RAID0: `wrap_k=8, zr_k=3, mb=8, lv69=1`)* | — | — | `908 B` | [`kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/) |

---

## Quick Start (Local SSD or 200G RoCE NVMe-oF)

```bash
# 1. Compile an 'ASCH' binary for your measured hardware profile & target model:
python3 asch/automaton_scheduler_compiler.py \
  --hw-profile asch/compiled_examples/hw_profile_gb10_gen5.json \
  --model-profile asch/compiled_examples/ds41_per_layer_allocation.json \
  --cache-gib 94.5 \
  --out-dir /tmp/asch_v8_compiled

# 2. Launch DS41-552B (or run_v8_lingsante.sh / run_v8_nemochonk.sh):
MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
EXACT_PACK=/path/to/ds41_1214_exact_pack \
H64_STUB=/path/to/ds41_1214_meta_h64_stub \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
  ./scripts/run_v8_asch_mxfp4.sh

# 3. (Optional) Zero-install 200G RoCE remote RAM pool on Node-2 (~20 GB/s):
# Node-2: sudo ./scripts/setup_roce_nvmeof_pool.sh target-ram --ip 10.10.10.2 --ram-gb 112
# Node-1: sudo ./scripts/setup_roce_nvmeof_pool.sh connect --ip 10.10.10.2 --mount /mnt/roce_experts
```

---

## Credits, Prior Art & Clean-Room Audit

All code in this package (`src/unit_gpu_v8_asch_mxfp4.cu`, `asch/automaton_scheduler_compiler.py`, scripts) is **100% clean-room original MIT code** with **zero code copied** from external engines (automated audit against all 809 source files of `knapcio/ds41-fast`: **0 shared function names**, **0 copied logic blocks**; only a 3-line standard ARM64 `dmb osh` barrier idiom matched).

We explicitly credit the open-source projects and academic papers that inspired key ideas:
- **[`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp)**: Foundational inference engine, GGUF format, CUDA backend, and OpenAI-compatible server.
- **[DeepSeek AI (`DeepSeek-V4.1-Flash-1214` / `DSpark`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**: Official 4-bit MXFP4 weights and DFlash block drafter.
- **[`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT License)** & **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)**: Inspired three key design insights (all implemented clean-room from scratch here): (1) non-uniform per-layer expert slot allocation (`CAP_PROFILE=routed`), (2) zero-shot next-layer router prefetching (`DS41_OFFLOAD_ROUTER_PRED` → our multi-token voting `min_votes=2` + 2-hop `L→L+2` `'ZR72'`), and (3) low-recall skip-layer analysis (`L0, L1, L15, L16`); plus `speedbench` for reproducible single-stream benchmarking.
- **Academic Prior Art**: **AdapMoE** (2024), **MoE-Infinity** (Xue et al., 2024), **HOBBIT** (Tang et al., 2024) for per-layer sensitivity-based non-uniform caching; **Pre-gated MoE** (Hwang et al., ISCA 2024), **Fate** (2025), **ProMoE** (2024) for next-layer router lookahead; **S3-FIFO** (Yang et al., SOSP 2023) for frequency-gated admission protection against one-hit wonders.

License: [MIT](LICENSE). Japanese guide: [README_JA.md](README_JA.md).
