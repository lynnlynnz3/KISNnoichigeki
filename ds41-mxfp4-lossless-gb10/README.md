# DeepSeek-V4.1-Flash (552B) — 100% Unmodified 4-bit MXFP4 Lossless on 1× NVIDIA DGX Spark (128 GiB, Local Gen4 NVMe)

> **100% Official Unmodified 4-bit MXFP4 Weights · 100% Real Local Gen4 NVMe (`~4.9 GiB/s`) · `Swap = 0 B` · Zero Network / Zero Remote Offload · Standard `llama.cpp` + Official DSpark**

This package provides the reproducible CUDA engine, launch scripts, prebuilt ARM64 (`sm_121a`) binaries, and raw benchmark logs for running **DeepSeek-V4.1-Flash-1214 (552B MoE, 270 GiB exact MXFP4 pack)** on a **single portable NVIDIA DGX Spark (128 GiB UMA)** using only its internal Gen4 NVMe drive.

---

## Headline Results (Honestly Separated: Single-User `B=1` vs. Multi-Sequence Aggregate `B=16 / B=32`)

All runs below execute **100% unmodified 4-bit MXFP4 target weights** on **1× DGX Spark (GB10, `sm_121a`, CUDA 13.0)** from **local Gen4 NVMe** with **`Swap = 0 B`** strictly verified.

### 1. Single-User Interactive (`B = 1`, 4 Cross-Domain Prompts: `ja_history`, `math_gsm8k`, `code_py`, `ja_med`, Greedy `T = 0.0`)

| Configuration (`B = 1`, `Swap = 0 B`) | `ja_history` | `math_gsm8k` | `code_py` | `ja_med` | **4-Prompt Decode** | **4-Prompt E2E** | Accept / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Pure `T=1` (`96.0 GiB` Exact LRU + `sm_121a` FP4 TC + `MADV_NOHUGEPAGE`) | `6.80` | `8.09` | `7.66` | `8.15` | **`7.81 tok/s`** | **`5.15 tok/s`** | No drafter baseline (Multi-turn KV reuse: TTFT `2.83 s`, Decode **`8.55 tok/s`**) |
| **★ Cold 4-Prompt Champion**: `95.0–96.5 GiB` Exact LRU + **Compact `Q2_K` DSpark (`4.79 GiB`)** + `p_min=0.65` + **Deterministic Gap Scheduler** | **`6.96`** | **`10.90`** | **`10.52`** *(E2E `6.51`)* | **`9.46`** *(E2E `6.74`)* | **`9.59–9.62 tok/s`** (`+23.2%`) | **`5.74–5.85 tok/s`** (`+13.6%`) | **`91.6%` accept**, `tail_sync=0.0 ms`, `gap_pf=201/448` (`reap=0.0 ms`) |
| **★ Warm 4-Prompt Champion** *(Interactive warm cache)* | **`8.69`** *(TTFT `4.10 s`)* | **`11.31`** *(E2E **`6.88`**)* | **`10.02`** *(E2E `6.07`)* | **`8.95`** *(E2E `6.61`)* | **`9.84 tok/s`** (`+26.0%`) | **`6.29 tok/s`** (`+22.1%`) | **`88.3%` accept**, Peak **`11.31 tok/s`** / **`6.88 tok/s` E2E** |

### 2. Multi-Sequence Parallel Batch Throughput (`B = 16 / B = 32` Aggregate — **NOT** single-user speed)

| Configuration (`Swap = 0 B`, `94.0 GiB` Exact LRU) | `B` | Total Tokens | `TTFT` | **Aggregate Decode** | Per-Sequence | **Aggregate E2E** | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| `multi_seq_b16_exact4b` (`n_ubatch=512`) | **16** | `1,024` | `59.46 s` | **`19.13 tok/s`** | `1.20 tok/s/seq` | **`9.13 tok/s`** | [`ds41_gb10_mxfp4_par16_32.json`](benchmarks/ds41_gb10_mxfp4_par16_32.json) |
| `multi_seq_b32_exact4b` (`n_ubatch=512`) | **32** | `2,048` | `92.65 s` | **`26.44 tok/s`** | `0.83 tok/s/seq` | **`12.13 tok/s`** | [`ds41_gb10_mxfp4_par16_32.json`](benchmarks/ds41_gb10_mxfp4_par16_32.json) |
| **★ `b32_single_pass_64t`** (`n_ubatch=2048`) | **32** | `2,048` | `88.83 s` | **`29.37 tok/s`** | `0.92 tok/s/seq` | **`13.01 tok/s`** | [`ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json) |
| **★ `b32_single_pass_128t`** (`n_ubatch=2048`) | **32** | `4,096` | `85.22 s` | **`24.65 tok/s`** | `0.77 tok/s/seq` | **`16.38 tok/s`** | [`ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json) |
| `b32_shared_kv_128t` (Shared Prefix KV) | **32** | `4,096` | **`52.61 s`** | `15.24 tok/s` | `0.48 tok/s/seq` | `12.83 tok/s` | [`ds41_gb10_mxfp4_b32_e2e_opt.json`](benchmarks/ds41_gb10_mxfp4_b32_e2e_opt.json) |

---

## Key Engineering Optimizations (100% Standard Systems & CUDA)

1. **`MADV_NOHUGEPAGE` Zero-Compaction UMA Pool (`unit_gpu_v66_ttft.cu`)**: Eliminated 34.5M synchronous Linux THP memory compaction stalls (`defrag = [madvise]` on Ubuntu GB10), stabilizing local Gen4 NVMe `io_uring O_DIRECT` reads at **`4.74–4.91 GiB/s`**.
2. **Blackwell `sm_121a` Native MXFP4 Tensor Core Kernel (`mma.sync.aligned.m16n8k64...e2m1`)**: Executes exact 4-bit MXFP4 expert GEMM natively on Blackwell FP4 Tensor Cores (`TC_MIN_PAIRS=1`, `scalar_u=0`).
3. **Speculative Cache Admission Fix (`LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC=16`)**: Prevents `tc = 2..16` speculative verification from bypassing the Exact CLOCK-LRU cache (slashed stream fallbacks `15,467 → 3,163` and boosted single-user DSpark `+54.7%` on math / `+47.6%` on code).
4. **Compact Expert-Only `Q2_K` Official DSpark (`scripts/quantize_dspark_q2k.py`)**: Quantizes only the 9 routed expert tensors of official `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7.43 GiB → 4.79 GiB`) while preserving all 69 dense/attention/Markov/confidence tensors in exact original precision (`Q8_0/BF16/F32`), returning **`+2.64 GiB`** to the target 4-bit Exact cache (`96.5 GiB`, `Swap = 0 B`). Paired with Confidence Head truncation (`--spec-draft-p-min 0.65`), acceptance rises to **`91.6%`**.
5. **Deterministic Gap Scheduler (`LLAMA_UNIT_GPU_DET_GAP_SCHED=1`, `LLAMA_UNIT_GPU_GAP_PREFETCH_K=4`)**:
   - **2-Phase Deferred Unpin**: Hides per-layer `cudaEventSynchronize` behind the next layer's Attention/Router launch, cutting `tail_sync` from **`23–39 ms → 0.0 ms`**.
   - **Deterministic `L39 → L0` Async `io_uring` Prefetch**: Submits up to 4 high-frequency evicted experts during the deterministic `~15–20 ms` NVMe-idle window while `lm_head + DSpark` execute on GPU, achieving **`201 / 448` (`44.9%`) prefetch hits at `reap = 0.0 ms` wait**.

---

## Quick Start on 1× NVIDIA DGX Spark (ARM64 `sm_121a`)

1. Download the prebuilt ARM64 release tarball `ds41-mxfp4-lossless-gb10-v1.0-arm64.tar.gz` from [GitHub Releases](https://github.com/lynnlynnz3/KISNnoichigeki/releases).
2. Install into `/opt/ds41-mxfp4-lossless`:
   ```bash
   RELEASE_TARBALL=/path/to/ds41-mxfp4-lossless-gb10-v1.0-arm64.tar.gz \
     ./scripts/install_mxfp4_dgx_spark.sh
   ```
3. (For Single-User `9.6–11.3 tok/s`) Compact official DS41-1214 DSpark experts to `Q2_K` (`~4.8 GiB`, takes ~43 s):
   ```bash
   python3 /opt/ds41-mxfp4-lossless/scripts/quantize_dspark_q2k.py \
     --quantize-bin /opt/ds41-mxfp4-lossless/bin/llama-quantize \
     --src /path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
     --dst /opt/ds41-mxfp4-lossless/models/dspark-1214-exps-q2k.gguf
   ```
4. Launch the OpenAI-compatible server:
   ```bash
   # Single-User Champion (9.6-11.3 tok/s, Swap=0 B):
   MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
   EXACT_PACK=/path/to/ds41_1214_exact_pack \
   H64_STUB=/path/to/ds41_1214_meta_h64_stub \
     /opt/ds41-mxfp4-lossless/scripts/run_single_q2k_dspark_detgap.sh

   # Multi-Sequence B=32 Aggregate Throughput (26.4-29.4 tok/s total, Swap=0 B):
   MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
   EXACT_PACK=/path/to/ds41_1214_exact_pack \
   H64_STUB=/path/to/ds41_1214_meta_h64_stub \
   PARALLEL=32 CACHE_GB=94.0 \
     /opt/ds41-mxfp4-lossless/scripts/run_llama_server_mxfp4.sh
   ```

---

## Repository Contents

- `src/unit_gpu_v66_ttft.cu` — Blackwell `sm_121a` MXFP4 Tensor Core + `MADV_NOHUGEPAGE` + `io_uring O_DIRECT` + `SPEC_ADMIT_MAX_TC` + Deterministic Gap Scheduler engine.
- `src/ds41_gb10_mxfp4_par16_32_bench.cpp` / `src/ds41_gb10_mxfp4_b32_e2e_opt.cpp` — Multi-sequence `B=16 / B=32` exact 4-bit MXFP4 benchmarks.
- `scripts/` — Installer, `Q2_K` DSpark compactor, single-user & `B=32` server launchers, and benchmark runner.
- `benchmarks/` — Complete unedited raw JSON logs for every number reported above.

Japanese documentation: [README_JA.md](README_JA.md). License: [MIT](LICENSE).
