# Silent Mac (Apple Silicon MLX) + DGX Spark (GB10) & Blackwell `SM_121a` Native MXFP4 PTX (`R862` Full-TC) — Install Guide & Standard Benchmarks

> **Navigation:** **[⬆️ Top (`README`)](../README.md)** · **[🆕 `v5.1` 3-Branch Adaptive & 5-Arm Hard Audit (`16/16` Std-16, `4/8` Hard-8 `R>=100%`)](V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)** · **[1-Box Standalone Spark Guide](SINGLE_DGX_SPARK_DS41_V5_INSTALL.md)** · **[V5 Full Report](versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · **[GB10 R846a Build Guide](REPRODUCTION_GB10.md)**

> **🆕 `v5.1` Update Note (Parameter Count & High-Fidelity 3-Branch Mode):**
> `DeepSeek-V4.1-Flash-1017` has **`552.0 B` MoE Transformer backbone parameters** (`+ 196.5 B` Engram = **`748.49 B` total loaded**, `334.72 GiB`, 44 GGUF shards; earlier notes below informally called it `510B`). The `R862` config below is our **Max-Throughput Fast-Approx** profile (`88.7 avg / 148.7 peak verify tok/s`, `19–26 tok/s` E2E, `15/16` Std-16). For **full 552B hard-reasoning fidelity (`16/16` Std-16, `4/8` Hard-8 `R>=100%`, `0%` unverified fallback)**, use **`KISN v5.1`** (`bash patches/gb10/build_v51.sh` + `bash scripts/serve_spark_ds41_v51_mac_mlx.sh`) — see **[`V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md`](V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)**!

Pair a **silent Apple Silicon Mac** (e.g., **M1 Max 64 GB** running `mlx-community/Qwen3-30B-A3B-4bit` over plain 1GbE LAN — **zero RoCE**) with a **single NVIDIA DGX Spark (GB10, 117 GiB UMA, `Swap = 0 B`)** running **510B `DeepSeek-V4.1-Flash-1017`** using our **`R862` Full-Projection Blackwell `SM_121a` Native MXFP4 Tensor Core (`Gate + Up + Down` all on `kind::mxf8f6f4`) + `-ub 512` Batch-Union + `m_demand=128` + `Cache-Bonus` + Middle-Layer `Mid-TopK=4`** engine.

![DeepSeek-V4.1-Flash-1017 Community Speed Comparison vs. KISNnoichigeki V1-V5 & R862 PTX](KISNnoichigeki_DS41_Community_Comparison.png)

### Breakthrough Summary: Breaking BOTH the Cold NVMe Wall & the Hot LPDDR5X Wall (`R859 → R861 → R862`)
1. **Zero-Repack Blackwell `SM_121a` Full-Projection MXFP4 Tensor Cores (`Gate + Up + Down`):**
   - Existing 8 KB GGML MXFP4 packs (`32`-element `UE8M0` scales + `E2M1` nibbles) feed directly into PTX 8.7 `mma.sync.aligned` instructions (`kind::mxf4` **`492.6 TFLOPS`**, `kind::mxf8f6f4` **`246.0 TFLOPS`**, **`max_err = 0.000000`**, **0 bytes register spill**).
   - Moving all 3 projections (`Gate`, `Up`, AND `Down`) onto `SM_121a` `kind::mxf8f6f4` with `G<=16` & `-ub 512` delivers **`2.17×`** 1-layer GPU speedup (`T=512`: `46.23 ms → 21.30 ms`, `cos = 0.99888`) and **`4.02×` real 510B LPDDR5X weight compression** (`union = 0.249`, `-75.1%` weight reads!).
2. **Breaking the Cold NVMe SSD Wall (`-58.7%` SSD I/O Time, `3.5×` Less I/O per Query):**
   - Combining `CACHE_GB=68`, `m_demand=128` (full `M=768` kept for cached hits!), `LLAMA_UNIT_GPU_CACHE_BONUS=0.15`, and middle-layer `LLAMA_UNIT_GPU_MID_TOPK=4` (`layers 6..33` with exact router-weight norm renormalization) cuts average 510B verify time across all 16 standard tasks from **`5.69 s → 2.52 s` (`2.25×` faster: `39.5 → 88.72 avg / 148.7 peak total tok/s`)**!
3. **Zero Accuracy Loss & Cool Silent Operation (`42–47°C`, `Swap = 0 B`):**
   - Identical **`15 / 16` (`93.8%`)** score across official MMLU (`7/8`), GSM8K (`4/4`), and HumanEval (`4/4`, 16/16 `exec()` assertions), with **`20.4–26.1 tok/s` single-user E2E** on Cold & Hot tasks (`S01–S04`) and GB10 GPU peaking at just **`46–47°C` (`22–32 W`)**.

---

## 1. Blackwell `SM_121a` Hardware Silicon & 1-Layer Kernel Benchmarks (Zero-Repack MXFP4 PTX)

Reproducible CUDA code in [`benchmarks/sm121-mxfp4-ptx/`](../benchmarks/sm121-mxfp4-ptx/) and [`patches/gb10/test_tc_down_r862.cu`](../patches/gb10/test_tc_down_r862.cu), compiled with `nvcc -O3 -gencode arch=compute_121a,code=sm_121a` (CUDA 13.0):

### Part A — Raw `SM_121a` Silicon Ceilings & Exactness Gate
| Kernel / Instruction (`SM_121a`, CUDA 13.0) | Format & Scale Block | Exactness vs CPU Ref | Measured Throughput | Notes |
|---|---|---|---:|---|
| `cublasLt` BF16 GEMM (`4096³` baseline) | `BF16 × BF16` | Exact | `94.0 TFLOPS` | Baseline dense BF16 |
| `cublasLt` NVFP4 (`VEC16_UE4M3`, `4096³`) | `E2M1 × E2M1`, 16-elem `UE4M3` | Exact | **`352.5 TFLOPS`** (`3.75×` BF16) | DS41 `M=128`: `0.023 ms` (`133.3 TFLOPS`, `314×` vs LUT); `M=512`: `0.040 ms` (`303.9 TFLOPS`, `714×` vs LUT) |
| Raw PTX `mma.m16n8k64` `kind::mxf4nvf4` | `E2M1 × E2M1`, `scale_vec::4X`, `UE4M3` | Exact | **`493.5 TFLOPS`** | `98.7%` of 500 TFLOPS dense ceiling |
| Raw PTX `mma.m16n8k64` `kind::mxf4` | `E2M1 × E2M1`, `scale_vec::2X`, **`UE8M0` (32-elem)** | **`max_err = 0.000000`** | **`492.6 TFLOPS`** (`0.419 ms`) | Matches 8 KB GGML MXFP4 packs byte-for-byte with **zero repacking** |
| Raw PTX `mma.m16n8k32` `kind::mxf8f6f4` (Gate+Up) | **`E2M1` weight × `FP8 E4M3` act**, `UE8M0` | **`max_err = 0.000000`** | **`246.0 TFLOPS`** (`0.419 ms`) | **1-instruction GGML nibble unpack** (`(w & 0x0F0F0F0F)<<2`, `(w & 0xF0F0F0F0)>>2`), `0 B` spill |
| Raw PTX `mma.m16n8k32` `kind::mxf8f6f4` (Down) | **`FP8 E4M3` (`act*sc`) × `E2M1` weight**, `UE8M0` | **`max_err = 0.000000`** | **`246.0 TFLOPS`** | 128-byte coalesced 8-block load, `64` regs, **`0 B` spill** |

### Part B — Standalone 1-Layer MoE Benchmark (`EMBD=5120, E=384, k=6, m=768, 75% Hit`, Zipfian Routing)
Run via `./test_tc_down_r862` (Full-TC `Gate + Up + Down` all on `SM_121a` `kind::mxf8f6f4`, `G<=16`, `0 B` spill):

| Batch `T` | Union `dedup` | `R859` Baseline (Scalar LUT + `dp4a`) | **`R862` Full-TC (`Gate + Up + Down` TC)** | Speedup | Cosine Sim vs Baseline |
|---:|---:|---:|---:|---:|---:|
| `128` | `0.523` | `13.18 ms` (`gu=8.80`, `dn=4.38`) | **`10.04 ms`** (`prep=0.14`, `gu=5.89`, `dn=4.01`) | **`1.31×`** | `0.99889` |
| `256` | `0.376` | `24.37 ms` (`gu=17.14`, `dn=7.22`) | **`14.78 ms`** (`prep=0.27`, `gu=8.45`, `dn=6.06`) | **`1.65×`** | `0.99887` |
| `512` | `0.257` | `46.23 ms` (`gu=34.14`, `dn=12.08`) | **`21.30 ms`** (`prep=0.54`, `gu=11.48`, `dn=9.28`) | **`2.17×`** (`gu 2.97×`) | `0.99888` |

---

## 2. Full-Model 510B Standard DeepSeek Benchmark (`R859` → `R861` → `R862` Full-TC PTX)

**Hardware:**
- **Silent Frontend (1GbE LAN):** Apple M1 Max 64 GB running `mlx-community/Qwen3-30B-A3B-4bit` (`17.2 GB`, `~35 tok/s` draft, silent)
- **Backend Verifier:** 1× NVIDIA DGX Spark (GB10, 117 GiB UMA, **`Swap = 0 B`**, GPU **`41–47°C`**)
- **Suite (16 standard tasks + 2 Hot re-runs + 4 Classic Cold/Hot `S01–S04`):** 8 official `cais/mmlu` test subjects (fixed index `0`) + 4 GSM8K-style math problems + 4 HumanEval-style Python problems verified with real `exec()` unit tests (16 assertions total).

### Headline Progression (`100%` of Every Output Token Verified Through All 510B Layers)

| Metric | Mac MLX Alone (`Qwen3-30B-A3B`) | `R859` Baseline (`64 GiB`, `-ub 128`, LUT) | `R861` Gate/Up TC (`64 GiB`, `-ub 128`) | **`R862` Full-TC PTX (`68 GiB`, `-ub 512`, `md=128`, `cb=0.15`, `mtk=4`)** |
|---|---:|---:|---:|---:|
| **Standard 16-Task Accuracy** | `15 / 16` (`93.8%`) | `15 / 16` (`93.8%`) | `15 / 16` (`93.8%`) | **`15 / 16` (`93.8%`, exact match!)** |
| — Official MMLU / GSM8K / HumanEval (`exec()`) | `7/8` · `4/4` · `4/4` | `7/8` · `4/4` · `4/4` | `7/8` · `4/4` · `4/4` | **`7/8` · `4/4` · `4/4` (16/16 tests PASS)** |
| **Real 510B LPDDR5X Weight Compression (`union`)** | N/A | `1.000` (off) | `0.377` (`-62.3%`, `2.65×`) | **`0.249` (`-75.1%`, `4.02×` compression!)** |
| **16-Task Avg 510B Verify Latency** | N/A | `5.69 s` | `5.90 s` (incl. cold #1) | **`2.52 s` (`-55.7%`, `2.26×` faster!)** |
| **16-Task Avg 510B Verify Throughput** | N/A | `39.50 total tok/s` | `40.71 total tok/s` | **`88.72 total tok/s` (`2.25×` faster!)** |
| **Peak 510B Verify Pass (`MMLU_college_math`)** | N/A | `65.9 total tok/s` (`4.38 s`) | `86.4 total tok/s` (`3.34 s`) | **`148.7 total tok/s` (`1.94 s`, `2.26×`!)** |
| **Classic `S01–S04` Single-User E2E (Cold → Hot)** | `~35 tok/s` (30B) | — | `11.2–20.2` → `12.0–23.0 tok/s` | **`19.0–25.4` (Cold) → `20.4–26.1 tok/s` (Hot)** |
| **GB10 Max GPU Temp / Memory Safety** | Idle | `49°C`, `Swap = 0 B` | `47°C`, `Swap = 0 B` | **`46–47°C`, `15.4 GiB` free, `Swap = 0 B`** |

### Part A — Full 16-Task Standard DeepSeek Benchmark (`R859` Baseline vs `R862` Full-TC PTX)

| Task | Grade (`R859` / `R862`) | `R859` Verify (`tot tok/s`) | **`R862` Full-TC Verify (`tot tok/s`)** | Verify Speedup | **`R862` E2E** | `R862` Valid % |
|---|---|---:|---:|---:|---:|---:|
| `MMLU_clinical_knowledge` | OK / **OK** | `2.64 s` (warm) | **`5.71 s` (cold, `25.9 tok/s`)** | cold start | `4.2 tok/s` | `80.0%` |
| `MMLU_college_medicine` (2-pass) | OK / **OK** | `7.83 s` (`33.3`) | **`1.99 s` (`131.1 tok/s`)** | **`3.94×`** | `2.1 tok/s` | `75.0%` |
| `MMLU_college_computer_science` | OK / **OK** | `6.69 s` (`24.5`) | **`2.81 s` (`58.3 tok/s`)** | **`2.38×`** | `4.6 tok/s` | `91.7%` |
| `MMLU_college_mathematics` (2-pass) | OK / **OK** | `4.38 s` (`65.9`) | **`1.94 s` (`148.7 tok/s`)** | **`2.26×`** | `7.4 tok/s` | `96.1%` |
| `MMLU_college_physics` | OK / **OK** | `7.02 s` (`36.9`) | **`2.73 s` (`94.8 tok/s`)** | **`2.57×`** | `11.6 tok/s` | `92.8%` |
| `MMLU_machine_learning` (2-pass) | NG / NG | `2.51 s` (`71.3`) | **`1.56 s` (`114.6 tok/s`)** | **`1.61×`** | `5.5 tok/s` | `85.7%` |
| `MMLU_econometrics` | OK / **OK** | `5.47 s` (`38.4`) | **`1.89 s` (`111.1 tok/s`)** | **`2.89×`** | `8.4 tok/s` | `97.5%` |
| `MMLU_professional_law` | OK / **OK** | `13.69 s` (`27.7`) | **`4.55 s` (`83.4 tok/s`)** | **`3.01×`** | `5.3 tok/s` | `85.7%` |
| `GSM8K_01_bakery` (`COLD` / `HOT`) | OK / **OK** | `6.22 s` / `6.04 s` | **`1.98 s` (`89.0`) / `2.03 s` (`86.5`)** | **`3.14×`** | **`13.3–14.4 tok/s`** | `97.1%` |
| `GSM8K_02_discount_tax` | OK / **OK** | `4.00 s` (`40.2`) | **`1.66 s` (`97.1 tok/s`)** | **`2.41×`** | **`13.9 tok/s`** | `97.4%` |
| `GSM8K_03_train_meet` | OK / **OK** | `3.76 s` (`40.5`) | **`1.66 s` (`91.6 tok/s`)** | **`2.27×`** | **`13.9 tok/s`** | `93.2%` |
| `GSM8K_04_ratios` | OK / **OK** | `4.93 s` (`42.4`) | **`2.41 s` (`86.6 tok/s`)** | **`2.05×`** | **`17.1 tok/s`** | `97.5%` |
| `HE_01_longest_common_prefix` (`4/4`) | OK / **OK** | `7.28 s` (`21.3`) | **`3.04 s` (`51.0 tok/s`)** | **`2.39×`** | **`12.0 tok/s`** | `100.0%` |
| `HE_02_is_valid_brackets` (`5/5`) | OK / **OK** | `5.97 s` (`30.7`) | **`2.42 s` (`75.7 tok/s`)** | **`2.47×`** | **`15.6 tok/s`** | `98.9%` |
| `HE_03_merge_intervals` (`4/4`, `HOT`) | OK / **OK** | `5.41 s` / `4.94 s` | **`2.37 s` (`84.5`) / `2.33 s` (`85.7`)** | **`2.28×`** | **`18.5–20.4 tok/s`** | `99.1%` |
| `HE_04_kth_largest` (`3/3`) | OK / **OK** | `3.29 s` (`37.7`) | **`1.63 s` (`76.2 tok/s`)** | **`2.02×`** | `9.3 tok/s` | `100.0%` |

### Part B — Classic Single-User Chat (`S01–S04`, Cold & Hot on `R862` Full-TC PTX, Mac MLX + 1× GB10)

| Task | Tokens | **Cold 510B Verify (Draft / Total)** | **Cold E2E** | **Hot 510B Verify (Draft / Total)** | **Hot E2E** | Valid % | GB10 Temp / Power |
|---|---:|---:|---:|---:|---:|---:|---|
| `S01_mod_pow` | `215` | `2.36 s` (**`91.1` / `109.7 tok/s`**) | **`25.4 tok/s`** (`8.5 s`) | `2.46 s` (**`87.4` / `105.3 tok/s`**) | **`26.1 tok/s`** (`8.2 s`) | `96.7%` | `45–47°C / 28 W` |
| `S02_jp_train` | `138` | `2.23 s` (**`62.0` / `94.4 tok/s`**) | **`19.0 tok/s`** (`7.2 s`) | `1.98 s` (**`69.5` / `105.8 tok/s`**) | **`21.6 tok/s`** (`6.4 s`) | `89.1%` | `45°C / 26–29 W` |
| `S03_jp_crane_turtle` | `139` | `1.90 s` (**`73.0` / `104.0 tok/s`**) | **`21.6 tok/s`** (`6.4 s`) | `2.07 s` (**`67.1` / `95.6 tok/s`**) | **`21.2 tok/s`** (`6.6 s`) | `92.8%` | `44–45°C / 28 W` |
| `S04_python_dedupe` | `159` | `3.07 s` (`52.2 / 68.2 tok/s`, 2R) | `9.7 tok/s` | `3.39 s` (**`46.9` / `61.3 tok/s`**) | **`20.4 tok/s`** (`7.8 s`) | `95.0%` | `44–46°C / 22–23 W` |

---

## 3. Step-by-Step Installation Guide (Mac MLX + DGX Spark `R862` Full-TC PTX)

### Machine A — Silent Apple Silicon Mac (e.g., M1 Max / M2 / M3 / M4, `>= 32 GB` Unified Memory)
Everything stays cleanly inside a single isolated `~/Drafter` folder (~`18 GB` disk for `Qwen3-30B-A3B-4bit`).

```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki

# Creates ~/Drafter/venv, downloads mlx-community/Qwen3-30B-A3B-4bit into ~/Drafter/hf_cache,
# and listens silently on http://0.0.0.0:18399
bash scripts/start_mac_mlx_drafter.sh
```

Verify from your DGX Spark:
```bash
curl -s http://<MAC_IP>:18399/health
```

### Machine B — NVIDIA DGX Spark (GB10, 117 GiB UMA, CUDA 13.0)

#### Step 1 — Prepare 510B `DeepSeek-V4.1-Flash-1017` 8 KB MXFP4 Packs & `src-r859`
Follow [`docs/REPRODUCTION_GB10.md`](REPRODUCTION_GB10.md) (Steps 1–4) so `$KISN_DS41_WORKDIR` has `gguf-r843-q4k-mix/`, `pack/`, `sketch/`, `core.bin`, and `src-r859/`.

#### Step 2 — Build `R862` (Full-Projection `SM_121a` MXFP4 Tensor Core + Cache-Bonus + Mid-TopK)
```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki

# Runs standalone SM_121a Full-TC exactness + T=128/256/512 unit test,
# builds build-r862/bin/libllama.so, and links ds41_crossword_b128_r862
bash patches/gb10/build_r862.sh /path/to/deepseek41-work
```

#### Step 3 — Launch DGX Spark `R862` Paired with Your Mac MLX Drafter (Zero RoCE, `Swap = 0 B`)
```bash
KISN_DS41_WORKDIR=/path/to/deepseek41-work \
MAC_MLX_URL=http://<MAC_IP>:18399/v1/chat/completions \
KISN_DRAFTER_MODEL=mlx-community/Qwen3-30B-A3B-4bit \
LLAMA_UNIT_GPU_CACHE_GB=68 \
LLAMA_UNIT_GPU_TC_UNION=3 \
LLAMA_UNIT_GPU_M_DEMAND=128 \
LLAMA_UNIT_GPU_CACHE_BONUS=0.15 \
LLAMA_UNIT_GPU_MID_TOPK=4 \
KISN_DS41_UBATCH=512 \
PROXY_PORT=18425 \
  bash scripts/serve_spark_ds41_r862_mac_mlx.sh
```

> **All `R862` Knobs Are Strictly Opt-In (Default = `R859` Exact Compatibility):**
> - `LLAMA_UNIT_GPU_TC_UNION`: `0` (R859 LUT) · `1` (R861 Gate/Up TC `mxf8f6f4`) · `2` (Gate/Up TC `mxf4`) · **`3` (R862 Full-TC `Gate+Up+Down` on `SM_121a` `mxf8f6f4`, `G<=16`, recommended!)**
> - `KISN_DS41_UBATCH`: `128` (default) · **`512` (recommended for 4× Batch-Union compression `union = 0.249`)**
> - `LLAMA_UNIT_GPU_M_DEMAND`: `256` (default) · **`128` (halves Cold SSD reads while keeping full `M=768` for cached hits)**
> - `LLAMA_UNIT_GPU_CACHE_BONUS`: `0.0` (default) · **`0.15` (prefers cached units on tie boundaries)**
> - `LLAMA_UNIT_GPU_MID_TOPK`: `0` (default = full `k=6`) · **`4` (middle layers `[6..34)` keep top-4 router-weighted experts with exact norm renormalization)**

#### Step 4 — Standalone `SM_121a` PTX Microbenchmarks (Optional)
```bash
cd benchmarks/sm121-mxfp4-ptx
/usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a -lcublasLt bench_gb10_nvfp4_vs_lut.cu -o bench_gb10_nvfp4_vs_lut && ./bench_gb10_nvfp4_vs_lut
/usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a test_sm121_mxfp4_tc.cu -o test_sm121_mxfp4_tc && ./test_sm121_mxfp4_tc
/usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a probe_sm121_mxf4_mxf8_layout.cu -o probe_sm121_mxf4_mxf8_layout && ./probe_sm121_mxf4_mxf8_layout
```
