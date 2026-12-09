# KISNnoichigeki V4 — Blackwell Native FP4 (`ALL_NVFP4` & `ALL_MXFP4`) + `DFlash2` Parallel Drafting for `Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

> **Single DGX Spark (GB10, 117 GiB Unified Memory, `Swap = 0 B`)** — pushing `Qwen4-35B-A3B` on `llama.cpp` (`SM_121a`, CUDA 13.0) to **122.8 tok/s weighted average (151.3–152.0 tok/s peak) single-user `B=1` reasoning chat**, **110.5 tok/s weighted average (139.3 tok/s peak) `no-thinking` chat**, **2,943.8 tok/s prefill (`pp2048`)**, **403.7–421.7 tok/s concurrent throughput**, and **8/8 exact deterministic accuracy** (lossless greedy equivalence).

---

## Executive Summary

Previous 4-bit GGUF recipes for `Qwen4-35B-A3B` (e.g., `MXFP4_MOE` or `ALL4BIT`) left all non-MoE projections—attention (`attn_q/k/v/o`), GDN SSM (`attn_qkv_gate`, `ssm_out`, `ssm_beta_alpha`), shared experts (`ffn_*_shexp`), Hyper-Connection (`hc_*`), PLE (`ple_key/value`), and `output.weight`—in `Q4_K`/`Q5_K`/`Q8_0`, preventing Blackwell (`SM_121a`) from executing native **W4A4 FP4 Tensor Core MMA (`GGML_PREC_Q4`)** across the entire model.

**KISNnoichigeki V4** pairs two full-model Blackwell FP4 recipes with upstream `llama.cpp`'s **`DFlash2` parallel block-diffusion drafter** (`--spec-type draft-dflash2`, `RadixArk/Qwen4-35B-A3B-Dflash2` quantized to `Q8_0`, `431 MB`):

1. **`V4 ALL_NVFP4` (31.81 GB, true two-level Blackwell NVFP4 on all 552 matmul tensors with exact per-tensor / per-expert FP32 `.scale` + per-16-element UE4M3 sub-block scales)**
   - **Fastest Single-User Reasoning Chat (`B=1` `thinking` + `DFlash2 Q8_0`)**: **`122.80 tok/s`** weighted average across 8 deterministic tasks (peak **`151.33 tok/s`** with `Q8_0` / **`151.98 tok/s`** with `Q4_K_M`, `142.22 tok/s` GSM8K, `133.59 tok/s` math, `121.02 tok/s` code), **`39.8%` acceptance (`3.79` mean tokens/step)**, **`8/8`** exact accuracy (all `finish=stop`), **`Swap = 0 B`**.
   - **Fastest Prefill & Large-Batch Blackwell W4A4 MMA**: **`2,885.8 tok/s`** (`pp512`, **`+12.4%`** over `ALL4BIT`), **`2,943.8 tok/s`** (`pp2048`, **`+14.1%`** over `ALL4BIT`), **`403.68 tok/s`** aggregate at **`C=64`**, **`87.72 ms`** per full `B=128` forward pass.
2. **`V4 ALL_MXFP4` (30.71 GB, `4.25 bpw` on all 552 matmul tensors + `Q4_0` PLE + `Q4_K` embd)**
   - **Fastest Pure AR & `no-thinking` Single-User Chat (`B=1`)**: **`83.15 tok/s`** pure AR (`tg128`, `+6.9%` over `ALL4BIT`), **`105.70 tok/s`** with official MTP (`n_max=3`, peak `117.02 tok/s`), and **`110.48 tok/s`** weighted average (`no-thinking` + `DFlash2 Q8_0`, peak **`137.16–139.25 tok/s`**), **`8/8`** exact accuracy, **`Swap = 0 B`**.
   - **Fastest `B=128` Pass (`pp128`)**: **`1,689.5 tok/s`** (`75.91 ms` per 128-token forward pass).

---

## Apples-to-Apples Benchmarks on DGX Spark (GB10, SM_121a, CUDA 13.0)

All variants were benchmarked on the **exact same single DGX Spark (GB10)** with CUDA 13.0 (`sm_121a`), FlashAttention (`-fa on`), `q8_0` KV cache, deterministic `temperature = 0`, and strict **`Swap = 0 B`** verification after every run.

### 1. Single-User Chat (`B=1`): Pure AR vs Official MTP vs `DFlash2` Parallel Drafting (8-Task Deterministic Gate)

| Target × Drafter Configuration | Mode | Accuracy | Weighted `B=1` `tg` | Peak Prompt `tg` | Draft Accept / Mean Len | `Swap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ALL4BIT` + `MTP-ALL4BIT` (`n=3`) | `no-think` | **8/8** | 100.20 tok/s | 113.08 tok/s | 57.3% | **0 B** |
| `V4 ALL_NVFP4` + `MTP-NVFP4` (`n=3`) | `no-think` | **8/8** | 94.10 tok/s | 104.97 tok/s | 55.2% | **0 B** |
| `V4 ALL_MXFP4` + `MTP-ALL_MXFP4` (`n=3`) | `no-think` | **8/8** | 105.70 tok/s | 117.02 tok/s | 56.0% | **0 B** |
| **`V4 ALL_MXFP4` + `DFlash2 Q8_0` (`n=7`, 431 MB)** | `no-think` | **8/8** | **110.48 tok/s** | **137.16–139.25 tok/s** | 31.8% (`3.23`) | **0 B** |
| `V4 ALL_NVFP4` + `DFlash2 Q8_0` (`n=7`, 431 MB) | `no-think` | **8/8** | 105.22–106.05 tok/s | 135.24–136.03 tok/s | 32.1% (`3.25`) | **0 B** |
| `V4 ALL_MXFP4` + `DFlash2 Q8_0` (`n=7`, 431 MB) | `thinking` | **8/8** | 117.23 tok/s | 136.91 tok/s | 36.8% (`3.57`) | **0 B** |
| `V4 ALL_MXFP4` + `DFlash2 Q4_K_M` (`n=7`, 240 MB) | `thinking` | **8/8** | 118.55 tok/s | 139.35 tok/s | 34.7% (`3.43`) | **0 B** |
| **`V4 ALL_NVFP4` + `DFlash2 Q8_0` (`n=7`, 431 MB)** | **`thinking`** | **8/8** | **122.80 tok/s** | **151.33 tok/s** | **39.8% (`3.79`)** | **0 B** |
| **`V4 ALL_NVFP4` + `DFlash2 Q4_K_M` (`n=7`, 240 MB)** | **`thinking`** | **8/8** | **122.56 tok/s** | **151.98 tok/s** | 38.6% (`3.70`) | **0 B** |

*Per-task highlights for **`V4 ALL_NVFP4` + `DFlash2 Q8_0`** (`thinking` mode, `8/8`, all `finish=stop`): `A05_modular` **151.33 tok/s** (52.6% accept), `A01_gsm` **142.22 tok/s** (49.8% accept), `A00_arith` **133.59 tok/s** (48.3% accept), `A03_code_merge` **121.02 tok/s** (40.1% accept). On open-ended long-form coding prompts (`C00_lru`, `C01_quicksort`, 512 tokens), `DFlash2` sustains **86.6–112.3 tok/s** depending on prompt entropy; on unconstrained free-form essay prompts, acceptance drops to ~13% (`57–62 tok/s`), illustrating DFlash2's expected workload sensitivity.*

*Note on Victor's Werkbank*: On the 8-task Werkbank trial suite (`gb10-all4bit-trial`), our GB10 `Qwen4-35B-A3B` stack achieved **8/8 verified passes** (`strict_success = 1` on every case).

### 2. Micro-Roofline (`llama-bench -ngl 999 -fa 1 -p 128,512,2048 -n 128 -b 2048 -ub 512 -r 3`)

| Model Variant | Size | `pp128` (`B=128`) | `pp512` | `pp2048` | `tg128` (`B=1` AR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ALL4BIT` (`Q4_K` + `MXFP4` MoE) | 30.79 GB | 1,598.9 tok/s (80.2 ms) | 2,566.6 tok/s | 2,580.5 tok/s | 77.75 tok/s |
| **`V4 ALL_NVFP4`** (552 tensors NVFP4 + `.scale`) | 31.81 GB | 1,621.3 tok/s (79.2 ms) | **2,885.8 tok/s (+12.4%)** | **2,943.8 tok/s (+14.1%)** | 74.27 tok/s |
| **`V4 ALL_MXFP4`** (552 tensors MXFP4) | **30.71 GB** | **1,689.5 tok/s (75.9 ms)** | 2,731.1 tok/s (+6.4%) | 2,752.2 tok/s (+6.7%) | **83.15 tok/s (+6.9%)** |

### 3. Concurrent Serving Throughput (Continuous Batching, `no-thinking`, 128 output tokens/req)

| Concurrency | `ALL4BIT` (`-np 128`) | **`V4 ALL_NVFP4`** (`-np 128`) | **`V4 ALL_MXFP4`** (`-np 64`) | `Swap` |
| :---: | :---: | :---: | :---: | :---: |
| `C = 1` (pure AR) | 57.81 tok/s (72.6 stream) | 55.82 tok/s (69.6 stream) | **62.99 tok/s (80.3 stream)** | **0 B** |
| `C = 16` | **263.19 tok/s** | 243.77 tok/s | 250.84 tok/s | **0 B** |
| `C = 32` | 318.29 tok/s | 304.39 tok/s | **332.84 tok/s (+4.6%)** | **0 B** |
| `C = 48` | — | — | **363.66 tok/s** | **0 B** |
| `C = 64` | 399.95 tok/s | **403.68 tok/s** | 319.59 tok/s (`-c 65536`) | **0 B** |
| `C = 128` | 301.49 tok/s | 300.13 tok/s | — | **0 B** |

*(At `-c 32768`, tuned `C=32` reaches **421.7 tok/s** on GB10; above `C=64`, Qwen4's 30 GDN recurrent SSM layers saturate L2 cache with per-slot recurrent states, making `C=48–64` the optimal aggregate sweet spot.)*

---

## Key Technical Takeaways

1. **The `ALL_NVFP4` × `DFlash2` Crossover (Why True Two-Level NVFP4 Wins Overall on GB10)**:
   - At `B=1` pure AR or sequential MTP (`n_max=3`), GB10 is bound by its **273 GB/s LPDDR5X** bus, so `MXFP4` (`4.25 bpw`, zero external `.scale`) beats `NVFP4` (`4.50 bpw` + FP32 `.scale`): `83.15` vs `74.27 tok/s` AR, `105.7` vs `94.1 tok/s` MTP.
   - Once paired with **`DFlash2` (8-token parallel block verification)** in Qwen4's native `thinking` mode, **`V4 ALL_NVFP4` overtakes `V4 ALL_MXFP4`** (**`122.80 tok/s`** weighted average, **`151.33–151.98 tok/s`** peak vs `117.23 tok/s` / `136.91–139.35 tok/s`) for **two synergistic reasons**:
     1. **Higher per-16-element UE4M3 precision matches the DFlash2 draft distribution better**, lifting acceptance rate by **`+3.0 pts`** (`39.8%` vs `36.8%`, mean confirmed tokens/step `3.79` vs `3.57`).
     2. **8-token parallel verification (`B=8`) leverages Blackwell native W4A4 FP4 Tensor Core MMA (`mma.sync.aligned.kind::mxf4nvf4.block_scale`)**, neutralizing NVFP4's `B=1` bandwidth penalty—the same effect that gives `V4 ALL_NVFP4` a **`+14.1%` prefill win (`2,943.8 tok/s`)** and **`403.7 tok/s` at `C=64`**.
2. **Drafter Quantization Trade-off (`BF16` 801 MB → `Q8_0` 431 MB → `Q4_K_M` 240 MB)**:
   - Quantizing `dflash2-Qwen4-35B-A3B` from `BF16` (`801 MB`) to **`Q8_0` (`431 MB`)** improves end-to-end speed by **`+7.8%`** (`99.6 → 107.4–110.5 tok/s` `no-think`) with zero acceptance loss.
   - Pushing further to **`Q4_K_M` (`240 MB`)** trims drafter memory footprint in half and hits the highest single-prompt peak (**`151.98 tok/s`**) in `thinking` mode, while losing ~1.2–2.1 pts acceptance in `no-thinking` mode. **`DFlash2 Q8_0`** is the recommended all-around default.
3. **Critical Build Note for DGX Spark (`SM_121a`)**:
   - Build upstream `llama.cpp` with **CUDA 13.0 (`-DCUDAToolkit_ROOT=/usr/local/cuda-13.0 -DCMAKE_CUDA_ARCHITECTURES=121a`)** to match NVIDIA Driver `580.x` and avoid a silent `nvcc 13.2.51` PTX codegen bug (`cicc` dropping `& 0xFF` masks in `get_int_b2` callers such as `IQ1_S` quantized matmuls).

---

## Practical Chat Notes & Limitations

- **Lossless Output Quality**: Speculative verification (`DFlash2` / `MTP`) rejects any mismatched draft tokens and samples from the exact target distribution, so `V4 ALL_NVFP4` / `ALL_MXFP4` preserve identical greedy outputs (`8/8` exact).
- **Workload & Temperature Sensitivity**: All headline numbers above were measured at deterministic `temperature = 0`. In everyday chat with `temperature = 0.6–0.8`, acceptance drops slightly; on unconstrained free-form / creative writing prompts, `DFlash2` acceptance can drop to ~8–13% (`49–62 tok/s`, slower than pure AR `74–83 tok/s`). For open-ended casual chat where worst-case consistency matters most, use **official MTP (`n_max=3`)** or **pure AR `V4 ALL_MXFP4` (`83.2 tok/s`)**.
- **Single-User vs Concurrent Serving**: Use `DFlash2` strictly for single-user / low-concurrency chat (`-np 1`). For high-concurrency serving (`-np 32–64`), disable speculative drafting and serve `V4 ALL_NVFP4` directly (`403.7 tok/s` at `C=64`).
- **Context Length & Credits**: Verified up to `8K` context (`8/8` deterministic + Werkbank 8-task trial). Extended `32K–128K` multi-turn sessions and complex tool-calling loops with GDN state rollbacks under `DFlash2` have not yet been stress-tested. Credit for the `DFlash2` parallel block-diffusion drafter goes to **`RadixArk/Qwen4-35B-A3B-Dflash2`** (and community GGUF conversions).

---

## Reproducibility

- **NVFP4 Quantizer**: [`quantize_gguf_nvfp4.cpp`](quantize_gguf_nvfp4.cpp) — streaming C++ quantizer emitting exact two-level Blackwell NVFP4 (`tensor_scale = amax / (6.0 * 448.0)` per 2D matrix and per MoE expert slice).
- **Benchmark Harness**: [`run_gb10_bench.py`](run_gb10_bench.py) (plus deterministic 8-prompt accuracy gate + `DFlash2` `no-thinking` / `thinking` sweep + live `/proc/meminfo` `Swap = 0 B` guard).
- **Recommended Commands on DGX Spark (`llama.cpp` >= PR #27342, CUDA 13.0 `SM_121a`)**:
  - **Fastest single-user reasoning chat (`122.8 tok/s` avg, `151.3 tok/s` peak, `8/8` exact)**:
    ```bash
    llama-server -m Qwen4-35B-A3B-ALL_NVFP4.gguf \
      --spec-type draft-dflash2 --model-draft dflash2-Qwen4-35B-A3B-Q8_0.gguf \
      --gpu-layers-draft 999 --spec-draft-n-max 7 \
      -ngl 999 --fit off -fa on -np 1 -c 8192 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja
    ```
  - **Fastest `no-thinking` chat (`110.5 tok/s` avg, `139.3 tok/s` peak) / pure AR (`83.2 tok/s`)**:
    ```bash
    llama-server -m Qwen4-35B-A3B-ALL_MXFP4.gguf \
      --spec-type draft-dflash2 --model-draft dflash2-Qwen4-35B-A3B-Q8_0.gguf \
      --gpu-layers-draft 999 --spec-draft-n-max 7 \
      -ngl 999 --fit off -fa on -np 1 -c 8192 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja
    ```
  - **Long-context prefill / high-concurrency serving (`2,944 tok/s pp2048`, `403.7 tok/s C=64`)**:
    ```bash
    llama-server -m Qwen4-35B-A3B-ALL_NVFP4.gguf \
      -ngl 999 --fit off -fa on -np 64 -c 131072 -b 4096 -ub 1024 -ctk q8_0 -ctv q8_0 --jinja
    ```
