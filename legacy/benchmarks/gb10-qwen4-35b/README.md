# Single-GB10 (DGX Spark / ThinkStation PGX) — Qwen4-35B-A3B Turnkey Benchmark Package

> **🆕 V4 Update — Full-Model Blackwell Native FP4 (`ALL_NVFP4` & `ALL_MXFP4`) + `DFlash2` Parallel Drafting**: See **[`V4_NVFP4_DFLASH2.md`](V4_NVFP4_DFLASH2.md)** and [`quantize_gguf_nvfp4.cpp`](quantize_gguf_nvfp4.cpp) — **122.8 tok/s weighted avg (`151.3–152.0 tok/s` peak)** single-user `B=1` reasoning chat, **110.5 tok/s (`139.3` peak)** `no-think`, **2,943.8 tok/s** `pp2048` (`+14.1%`), **403.7–421.7 tok/s** concurrent, **8/8 exact accuracy**, **`Swap = 0 B`** (with full practical chat caveats & limitations documented).

**Reproducible 1-Command Build, Bandwidth-Matched 4-Bit & Blackwell Native FP4 Quantization, and Single-/Multi-Stream Benchmark Suite for NVIDIA GB10 (`SM_121a`, CUDA 13.0)**

*単一 NVIDIA GB10（DGX Spark / Lenovo ThinkStation PGX, 117 GiB LPDDR5X UMA @ 273 GB/s, Swap = 0 B）上で **Qwen4-35B-A3B** をネイティブビルド・4-bit 量子化・再現ベンチマークするための独立パッケージです。*

---

## Verified Single-GB10 Results (`ALL4BIT` 4.37 bpw, `SM_121a`, `Swap = 0.0 GiB`)

All configurations pass strict correctness gates (`17*23=391`, `water→水`, GSM8K `$18`, `temp=0`, `enable_thinking=False`) using pure upstream `llama.cpp` built natively for `SM_121a` (`CUDA 13.2`) with zero custom engine lock-in:

| Configuration | Quantization (`bpw`) | `B=1` Single-Stream Avg | EN / Code / JP | Multi-Stream Aggregate | Graphs Reused |
|---|---|---:|---|---:|---:|
| `gb10_ar` (Pure AR) | `ALL4BIT` (`4.37 bpw`) | **79.28 tok/s** | 79.3 / 79.1 / 79.4 | — | 868 |
| `gb10_mtp_n1` (`draft-mtp n=1`) | `ALL4BIT` + `MTP 4.41 bpw` | **99.60 tok/s** | 96.3 / **101.5** / **101.0** | — | 473 (`77–87%` acc) |
| **🏆 `gb10_mtp_n2` (`draft-mtp n=2`)** | **`ALL4BIT` + `MTP 4.41 bpw`** | **100.07 tok/s** | 95.9 / **110.1** / 94.2 | — | 406 (`48–68%` acc) |
| `gb10_mtp_n3` (`draft-mtp n=3`) | `ALL4BIT` + `MTP 4.41 bpw` | 90.54 tok/s | 85.1 / 104.4 / 82.1 | — | 381 |
| `gb10_mtp_n4` (`draft-mtp n=4`) | `ALL4BIT` + `MTP 4.41 bpw` | 84.37 tok/s | 79.4 / 95.1 / 78.6 | — | 359 |
| `gb10_multi_c4` (`-np 4`) | `ALL4BIT` (`4.37 bpw`) | — | — | **172.11 tok/s** | 227 |
| `gb10_multi_c8` (`-np 8`) | `ALL4BIT` (`4.37 bpw`) | — | — | **252.46 tok/s** | 225 |
| `gb10_multi_c16` (`-np 16`) | `ALL4BIT` (`4.37 bpw`) | — | — | **333.90 tok/s** | 221 |
| **🏆 `gb10_multi_c32` (`-np 32`)** | **`ALL4BIT` (`4.37 bpw`)** | — | — | **421.65 tok/s** | 213 (`4,096 tok / 9.71 s`) |

### Comparison vs. `MXFP4_SPEED` (where Dense/SSM stayed `Q8_0`) & Community GB10 Reports
- **Why `ALL4BIT` (`4.37 bpw`) beat default `MXFP4_MOE` by `+25.7%` AR / `+22.5%` MTP**: Default `llama-quantize MXFP4_MOE` leaves all 31 Gated DeltaNet (`attn_qkv_gate`, `ssm_out`), Hyper-Connection (`hc_*`), and shared expert tensors in `Q8_0` (`~1.9 GiB/tok`). Quantizing those linear weights to `Q4_K` (`4.50 bpw`, matching NVFP4's `4.50 bpw` bandwidth class) while keeping routed MoE experts in `MXFP4` (`4.25 bpw`) slashes active memory read per token by `>1 GiB/tok`, jumping pure AR from `63.07 → 79.28 tok/s` and MTP from `81.72 → 100.07 tok/s` (`110.1` Code).
- **Vs. Reddit `r/DGX_Spark` / `r/LocalLLaMA` Baselines**:
  - **Multi-stream**: `C=4` (`172.1 tok/s`) beats typical Q8 4-stream reports (`~98.6 tok/s`) by **+75%**; `C=16` (`333.9 tok/s`) and **`C=32` (`421.65 tok/s`)** exceed typical `200–230 tok/s` single-GB10 concurrent reports by **+45% to +83%**.
  - **Single-stream (`B=1`)**: `100.07 tok/s` avg (**`110.1` Code**) beats stock vLLM FP8 (`~31.4 tok/s`, **3.2×**), GGUF Q8 (`~74 tok/s`, **+35%**), and tuned FP8+DFlash (`~86–100 tok/s`). Specialized Blackwell W4A4 NVFP4 engines (e.g., Infernix `124–136 tok/s`) remain faster on `B=1` because `llama.cpp` does not yet fuse native Blackwell `tcgen05` W4A4 kernels for `qwen4exp`.

---

## Quick Start: Build, Quantize & Reproduce in 3 Commands

### 1. Build Native `SM_121a` (`CUDA 13.2`) `llama-server` & `llama-quantize`
```bash
WORKDIR=$PWD/gb10-qwen4-work CUDA_ROOT=/usr/local/cuda-13.2 \
  bash build_gb10_sm121a.sh
```

### 2. Quantize F16 GGUF -> Bandwidth-Matched `ALL4BIT` (`4.37 bpw`, `29 GiB` + `997 MiB` MTP)
Obtain `Qwen4-35B-A3B-F16.gguf` and `mtp-Qwen4-35B-A3B-F16.gguf`, then run:
```bash
QUANT_BIN=$PWD/gb10-qwen4-work/build-sm121a/bin/llama-quantize \
MAIN_F16=/path/to/Qwen4-35B-A3B-F16.gguf \
MTP_F16=/path/to/mtp-Qwen4-35B-A3B-F16.gguf \
OUT_DIR=$PWD/gb10-qwen4-work/models \
  bash quantize_all4bit.sh
```

### 3. Run the Full Reproducible Benchmark (`AR` + `MTP n=1..4` + `C=4/8/16/32` + Quality Gates)
```bash
python3 run_gb10_bench.py \
  --server-bin $PWD/gb10-qwen4-work/build-sm121a/bin/llama-server \
  --model $PWD/gb10-qwen4-work/models/Qwen4-35B-A3B-ALL4BIT.gguf \
  --mtp-model $PWD/gb10-qwen4-work/models/mtp-Qwen4-35B-A3B-ALL4BIT.gguf \
  --out-dir ./results-gb10-all4bit
```

*(Tip: On 1 TB GB10 systems with tight SSD space, you can stage the `29 GiB` GGUF in `/dev/shm` (`59 GiB` tmpfs) with zero SSD writes while keeping `Swap = 0.0 GiB`.)*

---

## Package Files
- [`V4_NVFP4_DFLASH2.md`](V4_NVFP4_DFLASH2.md) — **V4 Full-Model Blackwell `ALL_NVFP4` / `ALL_MXFP4` + `DFlash2` benchmark report, practical chat notes, and recommended commands** (`122.8–152.0 tok/s` `B=1` CoT, `2,944 tok/s` `pp2048`, `8/8` exact, `Swap = 0 B`)
- [`quantize_gguf_nvfp4.cpp`](quantize_gguf_nvfp4.cpp) — Streaming C++ two-level Blackwell `NVFP4` GGUF quantizer (`tensor_scale = amax / (6.0 * 448.0)` per 2D matrix and per MoE expert slice)
- [`build_gb10_sm121a.sh`](build_gb10_sm121a.sh) — Native CUDA 13.x `SM_121a` `llama.cpp` builder
- [`quantize_all4bit.sh`](quantize_all4bit.sh) — `MXFP4` MoE + `Q4_K` Dense/SSM/HC/Output + `Q4_0` PLE quantizer
- [`run_gb10_bench.py`](run_gb10_bench.py) — End-to-end quality-gated `B=1` & multi-stream benchmark harness

## See Also
- **[`../multi-v100-qwen4-35b/README.md`](../multi-v100-qwen4-35b/README.md)** — Multi-V100 (16 GB / 32 GB) Turnkey Package (`105.7 tok/s` `B=1` on 2× V100, **`304.5 tok/s`** 1-user 3-Replica Tree-SoT, **`747.6 tok/s`** `C=128`)
- **[`../../docs/CORE_TECHNOLOGY.md`](../../docs/CORE_TECHNOLOGY.md)** — Original KISNnoichigeki core technologies vs. upstream foundations
- **[`../../docs/CASE_STUDIES_AND_BENCHMARKS.md`](../../docs/CASE_STUDIES_AND_BENCHMARKS.md)** — All 6 hardware case studies
