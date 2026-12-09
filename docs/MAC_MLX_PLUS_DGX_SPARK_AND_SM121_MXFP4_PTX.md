# Silent Mac (Apple Silicon MLX) + DGX Spark (GB10) & Blackwell `SM_121a` Native MXFP4 PTX (`R861`) — Install Guide & Standard Benchmarks

> **Navigation:** **[⬆️ Top (`README`)](../README.md)** · **[1-Box Standalone Spark Guide](SINGLE_DGX_SPARK_DS41_V5_INSTALL.md)** · **[V5 Full Report](versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · **[GB10 R846a Build Guide](REPRODUCTION_GB10.md)**

Pair a **silent Apple Silicon Mac** (e.g., **M1 Max 64 GB** running `mlx-community/Qwen3-30B-A3B-4bit` over plain 1GbE LAN — **zero RoCE**) with a **single NVIDIA DGX Spark (GB10, 117 GiB UMA, `Swap = 0 B`)** running **510B `DeepSeek-V4.1-Flash-1017`** using our new **`R861` Blackwell `SM_121a` Native MXFP4 Tensor Core (`kind::mxf8f6f4` / `kind::mxf4`) + `T >= 16` Batch-Union** engine.

### Why Offload the Drafter to an Existing Mac + Add `R861` MXFP4 Tensor Cores?
1. **Free `+31 GiB` of DGX Spark UMA (`44 GiB → 64–72 GiB` Arena, `Swap = 0 B`):** Moving the fast drafter off the DGX Spark lets the Spark dedicate `64–72 GiB` to the 510B GCLOCK weight Arena while keeping `~20 GiB` free headroom.
2. **Zero-Repack Blackwell `SM_121a` MXFP4 Tensor Core (`492.6 TFLOPS` `kind::mxf4` / `246.0 TFLOPS` `kind::mxf8f6f4`):** Our existing 8 KB GGML MXFP4 packs (`32`-element `UE8M0` scales + `E2M1` nibbles) feed directly into Blackwell's native PTX 8.7 `mma.sync.aligned` Tensor Core instructions with **zero weight repacking** (`max_err = 0.000000`).
3. **`-62.3%` LPDDR5X Weight Traffic on Real 510B `B128` Verification (`union = 0.377`):** Grouping up to 8 tokens per expert in `T >= 16` Crossword batches cuts real 510B cache-hit weight reads from `512.1M → 193.1M` (`2.65×` fewer 8 KB reads) and accelerates warm/hot 510B verification passes by **`+31% to +33%`** (`65.9 → 86.4` and `71.3 → 94.9 total tok/s`) with **zero accuracy loss (`15/16` identical on MMLU + GSM8K + HumanEval)** and lower GPU temperature/power (`43–47°C`, `16–28 W`).

---

## 1. Blackwell `SM_121a` Hardware Silicon Benchmarks (Zero-Repack MXFP4 & NVFP4 PTX)

Reproducible CUDA benchmarks in [`benchmarks/sm121-mxfp4-ptx/`](../benchmarks/sm121-mxfp4-ptx/) and [`patches/gb10/test_tc_union_r861.cu`](../patches/gb10/test_tc_union_r861.cu), compiled with `nvcc -O3 -gencode arch=compute_121a,code=sm_121a` (CUDA 13.0):

### Part A — Raw `SM_121a` Silicon Ceilings & Exactness Verification
| Kernel / Instruction (`SM_121a`, CUDA 13.0) | Format & Scale Block | Exactness vs CPU Ref | Measured Throughput | Notes |
|---|---|---|---:|---|
| `cublasLt` BF16 GEMM (`4096³` baseline) | `BF16 × BF16` | Exact | `94.0 TFLOPS` | Baseline dense BF16 |
| `cublasLt` NVFP4 (`VEC16_UE4M3`, `4096³`) | `E2M1 × E2M1`, 16-elem `UE4M3` | Exact | **`352.5 TFLOPS`** (`3.75×` BF16) | DS41 `M=128`: `0.023 ms` (`133.3 TFLOPS`, `314×` vs LUT); `M=512`: `0.040 ms` (`303.9 TFLOPS`, `714×` vs LUT) |
| Raw PTX `mma.m16n8k64` `kind::mxf4nvf4` | `E2M1 × E2M1`, `scale_vec::4X`, `UE4M3` | Exact | **`493.5 TFLOPS`** | `98.7%` of 500 TFLOPS dense ceiling |
| Raw PTX `mma.m16n8k64` `kind::mxf4` | `E2M1 × E2M1`, `scale_vec::2X`, **`UE8M0` (32-elem)** | **`max_err = 0.000000`** | **`492.6 TFLOPS`** (`0.419 ms`) | Matches existing 8 KB GGML MXFP4 packs byte-for-byte with **zero repacking** |
| Raw PTX `mma.m16n8k32` `kind::mxf8f6f4` | **`E2M1` weight × `FP8 E4M3` act**, `scale_vec::1X`, **`UE8M0`** | **`max_err = 0.000000`** | **`246.0 TFLOPS`** (`0.419 ms`) | **1-instruction GGML nibble unpack** (`(w & 0x0F0F0F0F) << 2`, `(w & 0xF0F0F0F0) >> 2`) into linear order; near-lossless activation (`cos = 0.99923`) |

> **Key Hardware Finding on `SM_121a`:** CUDA 13.0 `cublasLt` returns heuristic count `0` for `VEC32_UE8M0` (MXFP4), whereas raw PTX 8.7 `kind::mxf4` (`492.6 TFLOPS`) and mixed-precision `kind::mxf8f6f4` (`246.0 TFLOPS`) execute natively on GB10 silicon. Furthermore, in `kind::mxf8f6f4`, each padded 8-bit `e2m1` lane stores the 4-bit value in bits `[5:2]`, allowing GGML's split low/high nibble layout (`elem[0..15]` in low nibbles, `elem[16..31]` in high nibbles) to unpack into linear order in two bitwise operations with **zero weight repacking**.

### Part B — Standalone 1-Layer MoE Kernel Benchmark (`EMBD=5120, E=384, k=6, m=768, 75% Hit`, Zipfian Routing)
Run via `./test_tc_union_r861` (128-byte cache-line coalesced staging + zero-spill single-pass `G<=8` Down):

| Batch `T` | Union `dedup` | `R859` Baseline (Scalar LUT + `dp4a`) | `R861` `kind::mxf8f6f4` (MXFP4×FP8) | `R861` `kind::mxf4` (MXFP4×MXFP4) |
|---:|---:|---:|---:|---:|
| `8` | `0.942` | `0.77 ms` (`gu=0.52`, `dn=0.26`) | `0.99 ms` (`0.78×`, `cos=0.99924`) | `0.96 ms` (`0.81×`, `cos=0.98598`) |
| `32` | `0.795` | `3.82 ms` (`gu=2.38`, `dn=1.45`) | **`3.76 ms` (`1.02×`)** (`cos=0.99923`) | **`3.56 ms` (`1.07×`)** (`cos=0.98601`) |
| `64` | `0.688` | `7.15 ms` (`gu=4.35`, `dn=2.80`) | **`6.39 ms` (`1.12×`)** (`cos=0.99922`) | **`6.53 ms` (`1.10×`)** (`cos=0.98605`) |
| `128` | `0.563` | `13.08 ms` (`gu=8.64`, `dn=4.44`) | **`10.75 ms` (`1.22×`, `gu=6.28`, `cos=0.99923`)** | **`10.62 ms` (`1.23×`, `gu=6.15`, `cos=0.98612`)** |

*Because `T < 16` has minimal token sharing (`dedup = 0.942`), `R861` is strictly opt-in (`LLAMA_UNIT_GPU_TC_UNION=1`, default `0`) and only activates for `T >= LLAMA_UNIT_GPU_TC_UNION_MIN_T` (default `16`), keeping `T=1..15` on the optimal R859 path.*

---

## 2. Full-Model 510B Standard DeepSeek Benchmark (`R859` vs `R861`, Mac MLX + DGX Spark `64 GiB` Arena)

**Hardware:**
- **Silent Frontend (LAN 1GbE):** Apple M1 Max 64 GB running `mlx-community/Qwen3-30B-A3B-4bit` (`17.2 GB`, `~35 tok/s` draft, silent)
- **Backend Verifier:** 1× NVIDIA DGX Spark (GB10, 117 GiB UMA, `LLAMA_UNIT_GPU_CACHE_GB=64`, **`~19.7–20.0 GiB` free, `Swap = 0 B`**)
- **Suite (16 standard tasks + 2 Hot re-runs):** 8 official `cais/mmlu` test subjects (fixed index `0`, zero cherry-picking: `clinical_knowledge`, `college_medicine`, `college_computer_science`, `college_mathematics`, `college_physics`, `machine_learning`, `econometrics`, `professional_law`) + 4 GSM8K-style multi-step math problems + 4 HumanEval-style Python coding problems verified with real `exec()` unit tests (16 assertions total).

### Headline Comparison (`100%` of Every Output Token Verified Through All 510B Layers)

| Metric | Mac MLX Drafter Alone (`Qwen3-30B-A3B-4bit`) | Mac MLX + GB10 510B `R859` Baseline (`64 GiB` Arena) | Mac MLX + GB10 510B **`R861` (`SM_121a` `mxf8f6f4` + `T>=16` Union)** |
|---|---:|---:|---:|
| **Overall Accuracy (16 Standard Tasks)** | `15 / 16` (`93.8%`) | **`15 / 16` (`93.8%`)** | **`15 / 16` (`93.8%`)** (exact match!) |
| — Official MMLU (8 subjects) | `7 / 8` | `7 / 8` | **`7 / 8`** |
| — GSM8K-style Math (4 tasks) | `4 / 4` (`100%`) | `4 / 4` (`100%`) | **`4 / 4` (`100%`)** |
| — HumanEval Python (`exec()`, 16 asserts) | `4 / 4` (`100%`) | `4 / 4` (`100%`) | **`4 / 4` (`100%`)** |
| **Real 510B Batch-Union Deduplication** | N/A | `1.000` (off at `T>8`) | **`0.377` (`193.1M / 512.1M` = `-62.3%` LPDDR5X reads!)** |
| **Hot / 2-Pass 510B Verify Peak** | N/A | `71.3 total tok/s` (`2.51 s`) | **`94.9 total tok/s` (`1.89 s`, `+33.1%` faster!)** |
| **GB10 GPU Temp / Power** | Idle | `43–49°C` / `16–34 W` | **`42–47°C` / `14–33 W` (cooler & lower power)** |
| **GB10 Memory Safety** | N/A | `19.96 GiB` free, **`Swap = 0 B`** | `19.67 GiB` free, **`Swap = 0 B`** |

### Per-Task Apples-to-Apples Results (`R859` vs `R861`, Same 64 GiB Arena & Same Mac MLX Drafter)

| Task | Result (`R859` / `R861`) | `R859` 510B Verify (`tot tok/s`) | **`R861` 510B Verify (`tot tok/s`)** | Speed Delta | `R861` E2E | `R861` Valid % |
|---|---|---:|---:|---:|---:|---:|
| `MMLU_college_medicine` (2-pass) | OK / **OK** | `7.83 s` (`33.3 tok/s`) | **`5.93 s` (`44.0 tok/s`)** | **`+32.1%`** | `1.4 tok/s` | `84.4%` |
| `MMLU_college_computer_science` | OK / **OK** | `6.69 s` (`24.5 tok/s`) | **`6.42 s` (`25.5 tok/s`)** | `+4.1%` | `3.0 tok/s` | `87.5%` |
| `MMLU_college_mathematics` (2-pass) | OK / **OK** | `4.38 s` (`65.9 tok/s`) | **`3.34 s` (`86.4 tok/s`)** | **`+31.1%`** | `6.5 tok/s` | `97.7%` |
| `MMLU_college_physics` | OK / **OK** | `7.02 s` (`36.9 tok/s`) | `7.03 s` (`36.9 tok/s`) | `0.0%` | `8.4 tok/s` | `95.2%` |
| `MMLU_machine_learning` (2-pass) | NG / NG | `2.51 s` (`71.3 tok/s`) | **`1.89 s` (`94.9 tok/s`)** | **`+33.1%`** | `4.5 tok/s` | `85.7%` |
| `MMLU_econometrics` | OK / **OK** | `5.47 s` (`38.4 tok/s`) | **`5.31 s` (`39.5 tok/s`)** | `+2.9%` | `5.5 tok/s` | `95.0%` |
| `MMLU_professional_law` | OK / **OK** | `13.69 s` (`27.7 tok/s`) | **`13.49 s` (`28.1 tok/s`)** | `+1.4%` | `2.7 tok/s` | `88.1%` |
| `GSM8K_01_bakery` (`COLD` / `HOT`) | OK / **OK** | `6.22 s` / `6.04 s` | **`6.12 s` / `5.99 s`** | `+1.6%` | `8.1–8.4 tok/s` | `97.1%` |
| `GSM8K_02_discount_tax` | OK / **OK** | `4.00 s` (`40.2 tok/s`) | **`3.82 s` (`42.1 tok/s`)** | **`+4.7%`** | `11.4 tok/s` | `97.4%` |
| `GSM8K_03_train_meet` | OK / **OK** | `3.76 s` (`40.5 tok/s`) | **`3.71 s` (`40.9 tok/s`)** | `+1.3%` | `10.0 tok/s` | `93.2%` |
| `GSM8K_04_ratios` | OK / **OK** | `4.93 s` (`42.4 tok/s`) | **`4.86 s` (`43.0 tok/s`)** | `+1.4%` | **`14.6 tok/s`** | `95.9%` |
| `HE_01_longest_common_prefix` (`4/4`) | OK / **OK** | `7.28 s` (`21.3 tok/s`) | **`7.24 s` (`21.4 tok/s`)** | `+0.5%` | `7.4 tok/s` | `100.0%` |
| `HE_02_is_valid_brackets` (`5/5`) | OK / **OK** | `5.97 s` (`30.7 tok/s`) | **`5.88 s` (`31.1 tok/s`)** | `+1.5%` | `10.8 tok/s` | `98.9%` |
| `HE_03_merge_intervals` (`4/4`, `HOT`) | OK / **OK** | `5.41 s` / `4.94 s` | **`5.35 s` / `4.97 s`** | `+1.1%` | **`13.5–14.8 tok/s`** | `99.1%` |
| `HE_04_kth_largest` (`3/3`) | OK / **OK** | `3.29 s` (`37.7 tok/s`) | **`3.28 s` (`37.8 tok/s`)** | `+0.3%` | `7.5 tok/s` | `100.0%` |

*(Note: `MMLU_clinical_knowledge` is excluded from the delta list above because it ran warm in the `R859` session [`2.64 s`] and cold as the first query after restart in `R861` [`10.77 s`]; both scored `OK (A)`.)*

> **Honest Roofline Takeaway:** On **cold** first-seen queries (~`71%` hit rate), local NVMe `io_uring` (`117.1 s` across all 18 runs) overlaps with GPU Pass 0 and sets the lower bound, so `R861` trims ~`1–5%` off cold wall time. As soon as a pass is **Arena-hot / GPU-bound** (2-pass verification or warm domain), GPU compute + LPDDR5X bandwidth become the bottleneck and **`R861` delivers `+31% to +33%` real full-model speedup** (`65.9 → 86.4` and `71.3 → 94.9 total tok/s`) while cutting LPDDR5X weight reads by **`62.3%`** (`union = 0.377`)!

---

## 3. Step-by-Step Installation Guide (Mac MLX + DGX Spark `R861`)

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

#### Step 2 — Build `R861` (`SM_121a` MXFP4 Tensor Core + `T >= 16` Batch-Union)
```bash
git clone https://github.com/lynnlynnz3/KISNnoichigeki.git
cd KISNnoichigeki

# Runs standalone SM_121a kind::mxf8f6f4 & kind::mxf4 exactness + T=128 unit test,
# builds build-r861/bin/libllama.so, and links ds41_crossword_b128_r861
bash patches/gb10/build_r861.sh /path/to/deepseek41-work
```

#### Step 3 — Launch DGX Spark `R861` Paired with Your Mac MLX Drafter (Zero RoCE, `Swap = 0 B`)
```bash
KISN_DS41_WORKDIR=/path/to/deepseek41-work \
MAC_MLX_URL=http://<MAC_IP>:18399/v1/chat/completions \
KISN_DRAFTER_MODEL=mlx-community/Qwen3-30B-A3B-4bit \
LLAMA_UNIT_GPU_CACHE_GB=64 \
LLAMA_UNIT_GPU_TC_UNION=1 \
LLAMA_UNIT_GPU_TC_UNION_MIN_T=16 \
PROXY_PORT=18425 \
  bash scripts/serve_spark_ds41_r861_mac_mlx.sh
```

> **Runtime Options (`LLAMA_UNIT_GPU_TC_UNION`):**
> - `0` (default): `R859` baseline (exact compatibility)
> - `1` (**recommended**): Blackwell `SM_121a` `kind::mxf8f6f4` (`E2M1` weight × `FP8 E4M3` activation, `cos = 0.99923`, `15/16` exact accuracy match) + `T >= 16` Batch-Union (`G <= 8`)
> - `2` (experimental): Blackwell `SM_121a` `kind::mxf4` (`E2M1 × E2M1`, `492.6 TFLOPS` peak, higher activation quantization error `cos = 0.986`)
> - If nothing else is co-resident on the DGX Spark, you can increase `LLAMA_UNIT_GPU_CACHE_GB=72` (up to `~72 GiB` Arena with `Swap = 0 B`).

#### Step 4 — Standalone `SM_121a` PTX Microbenchmarks (Optional)
```bash
cd benchmarks/sm121-mxfp4-ptx
/usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a -lcublasLt bench_gb10_nvfp4_vs_lut.cu -o bench_gb10_nvfp4_vs_lut && ./bench_gb10_nvfp4_vs_lut
/usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a test_sm121_mxfp4_tc.cu -o test_sm121_mxfp4_tc && ./test_sm121_mxfp4_tc
/usr/local/cuda-13.0/bin/nvcc -O3 -gencode arch=compute_121a,code=sm_121a probe_sm121_mxf4_mxf8_layout.cu -o probe_sm121_mxf4_mxf8_layout && ./probe_sm121_mxf4_mxf8_layout
```
