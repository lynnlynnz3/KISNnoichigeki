# KISNnoichigeki V9.2 — Orchestra Multi-GPU `Kimi-K3.1-Pro` (`2.78T` MoE)

[🇯🇵 日本語 (Japanese)](README_JA.md) · [⬆️ Repository Root](../README.md) · 📊 **[Raw 3090 Coprocessor 8-Prompt JSON](benchmarks/kimi_v9_3090_coproc_8prompt.json)**

Zero-dependency MIT CUDA (`sm_70` Volta + `sm_86` Ampere dual fatbin, Zen2 `AVX2/FMA/F16C`) + C++17 runtime for serving **`Kimi-K3.1-Pro` (`2.78T` total parameters: `92` MoE layers × `896` experts = `82,432` experts, `2.7227T` MoE + `~57B` Spine)** on a heterogeneous **12-GPU Orchestra server (`10× Tesla V100-SXM2-16GB` + `2× RTX 3090-24GB` = `208 GiB` VRAM, `128 GB` Host DDR4, `Swap = 0 B`)**:

1. **2× RTX 3090 NVLink Spine TP2 (`36.05 GiB` VRAM, `V7 Turbo = 13`)**: Full 93-layer Spine resident (`calibrated_v8`: NVFP4 + INT8 + MXFP8 + BF16, DSA Fast MLA, Coalesced INT8, 3-Stream OOO).
2. **10× Tesla V100 Dedicated MoE (`138.89 GiB` VRAM, `16,043 / 82,432` Hot Experts = `19.5%`)**: `H64-SQ2` + `V8MB` Candidate-D Mixed-Bit hot overlay (`1,024` 4-bit + `1,136` 2-bit neurons packed inside the exact `9,295,872 B/exp` slot = **`2.251 bpw`**, `0 B` extra VRAM), 2D `(layer, expert) -> gpu` ownership LUT, FP16 activation DMA, Async Hit||Miss overlap (`KIMI_V69_ASYNC_HIT_MISS=1`), and V100 GPU 5 `DSpark` INT8 speculative fusion.
3. **Heterogeneous 2× RTX 3090 `STATE-2` Full-SQ4 Coprocessor + Zero-Param `PM6_Sim` Automaton**:
   - Tail unitary similarity phase-modulation probe (`L84–L92`, `Sub1536_PM6_35`, `0` probability thresholds, `0 GiB` extra RAM, deterministic `argmax`-vs-`argmax` comparison even at `temperature > 0`).
   - On trigger, executes bit-exact `Full-SQ4` (`4.250 bpw`) correction on the 2× RTX 3090 `STATE-2` coprocessor (`240` L1 GDDR6X experts + **`5,400` Host DDR4 Full-SQ4 L2 slots = `88.25 GiB`**) with **`0` V100 cache evictions**.
   - **V9.2 Kernel Upgrades**:
     - **AVX2 1-cycle `vpshufb` nibble-spread bit-interleave** in `pack_sq2_and_fine_to_full_sq4`: verified **`0 / 65,536` bit diffs** (exhaustive Gate-0) and **`10.35×` faster** (`35.84 ms → 3.46 ms` per 128 MiB) on AMD Threadripper PRO 3945WX.
     - **Always-Cache Dedicated Full-SQ4 L2 Fix**: ensures freshly packed Full-SQ4 experts are always cached in `HostDramSq2Cache::full_sq4_instance()` when `full_sq4_mode != 0`.
     - **Fast Prefill Cold Cap (`--prefill-cold-cap --prefill-max-cold-experts 2`)** & **`KIMI_V69_ASYNC_HIT_MISS=1`**.

---

## 1. Compression Breakdown & DGX Spark In-Memory Scaling (`2.78T` Kimi-K3.1-Pro)

Measured directly on the live Orchestra store (`92` MoE layers × `896` experts × `3 × 3,072 × 3,584` = **`2.7227T` MoE params**):

| Tier / Representation | Size | Effective Bitwidth | vs. Orig `NVFP4` (`1,495 GiB`) | vs. `BF16` (`~5.18 TiB`) |
|---|---:|---:|---:|---:|
| Original `BF16` (reference) | `~5,176 GiB` | `16.000 bpw` | `3.46×` | `1.00×` |
| Original `nvidia/Kimi-K3.1-Pro-NVFP4` (96 shards) | **`1,494.89 GiB`** | `~4.5 bpw` | `1.00×` | `-71.1%` |
| **Orchestra Base `H64-SQ2` / `V8MB`** (`92` layers) | **`713.65 GiB`** (+ `36.05 GiB` Spine) | **`2.251 bpw`** | **`-52.3%`** | **`-86.2%`** |
| **Orchestra Hot VRAM (`10× V100`)** | **`138.89 GiB`** (`16,043 / 82,432` = `19.5%`) | `2.251 bpw` (`V8MB` Q4+Q2) | `-90.7%` | `-97.3%` |
| On-Demand `H64-SQ4` Fine Residual (`92` layers) | `633.94 GiB` (`SQ2+Fine = 1,347.59 GiB`) | `4.250 bpw` (bit-exact `Full-SQ4`) | `-9.9%` | `-74.0%` |
| *(Projected)* Pure `TIEQ1` (`1.531 bpw`) + `EB64` (`+0.038 bpp`) | **`485.3–497.3 GiB`** (+ `36.05 GiB` Spine) | **`1.531–1.569 bpw`** | **`-66.7%`** | **`-90.4%`** |

**DGX Spark (`128 GB` UMA, `~97 GiB` safe usable model budget/node at `Swap = 0 B`) 100% In-Memory Node Count**:
- Current `H64-SQ2 / V8MB` (`749.7 GiB` Base + Spine): **8× DGX Spark** (with Full-SQ4 residual on local NVMe)
- Projected Pure `TIEQ1 + EB64` (`521–533 GiB` Base + Spine): **6× DGX Spark**
- Uncompressed `NVFP4` (`1,494.9 GiB`): **16× DGX Spark** (`BF16`: **54× DGX Spark**)

---

## 2. Gate-0 & Gate-1 Verification (Orchestra `10× V100 + 2× RTX 3090`, CUDA 12.8.93)

- **Clean Build (`-Wall -Wextra -Werror`)**: All 7 shared libraries (`libkimi_v7_v100_spine_tp8.so`, `libkimi_v7_fast_engine.so`, `libkimi_v7_moe.so`, `libkimi_v7_gpu_automaton.so`, `libkimi_v7_tp8_loop.so`, `libkimi_v7_automaton_drafter.so`, `libkimi_v7_cpu_fastops.so`) build cleanly in `~25 s` with **0 warnings**.
- **Gate-0 Exhaustive AVX2 Bit-Exactness**: `65,536 / 65,536` `(sq2, fine)` byte pairs `0` diffs (`scalar = 35.84 ms` vs `avx2 = 3.46 ms`, **`10.35×` speedup**).
- **Gate-1 GPU Integrity (`test_gate1a_v9.py`)**:
  - `Strict Full-SQ4 L01 / L70`: **`bit_diffs = 0`**
  - `Partial Full-SQ4 [1..45]`: **`L01_vs_FullSQ4 = 0, L70_vs_V8MB = 0`**
  - `Restore after PM6_Sim probe`: **`bit_diffs = 0`**
  - `V8MB Cache Integrity after all V9 ops`: **`bit_diffs = 0`**
  - `RTX 3090 STATE-2 Coprocessor Gate-1`: `v100_vs_3090_cos = 1.000000` (single layer), `0.999465` (`L46 K=8`, `3.09×–3.43×` faster than V100 warm), `V100_evictions = 0`.

---

## 3. Step 0: Converting Official `nvidia/Kimi-K3.1-Pro-NVFP4` `safetensors` → V9.2 Store + `DSpark`

No GGUF conversion is needed for `Kimi-K3.1-Pro`. Both the C++17 OpenMP packer ([`src/kimi_v7_pack_converter.cpp`](src/kimi_v7_pack_converter.cpp)) and the resumable 96-shard streaming converter ([`scripts/kimi_v7_stream_convert_96shards.py`](scripts/kimi_v7_stream_convert_96shards.py)) are bundled directly in this folder with **zero hardcoded paths** and **zero external Python packages** (stdlib + `curl` only).

### Upstream Checkpoints Required
1. **2.78T Backbone (`96` `safetensors` shards, `1,494.89 GiB` total)**: [`nvidia/Kimi-K3.1-Pro-NVFP4`](https://huggingface.co/nvidia/Kimi-K3.1-Pro-NVFP4) (also includes `tiktoken.model`, `config.json`, and `model.safetensors.index.json`).
2. **Official 5-Layer `DSpark` Drafter (`2.5B` BF16, `~4.96 GB`)**: [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) — loaded directly from `model.safetensors` + `config.json` and quantized on-load to GPU-resident `INT8-g128` (zero offline conversion needed).

### 3.1 Build Libraries + `kimi_v7_pack_converter`
```bash
cd kimi-k31-v9-orchestra
./scripts/build_orchestra_v9.sh
# Or build the standalone converter binary only (x86_64 or ARM64 Linux, CPU OpenMP only, 0 GPU needed):
# make -j8 build/kimi_v7_pack_converter
```

### 3.2 Download Tokenizer & Official `DSpark` Drafter (`~5 GB`)
```bash
# 1) Tokenizer (tiktoken.model + config) from nvidia/Kimi-K3.1-Pro-NVFP4:
hf download nvidia/Kimi-K3.1-Pro-NVFP4 \
  tiktoken.model config.json tokenizer_config.json model.safetensors.index.json \
  --local-dir /path/to/kimi-k31-pro-tok

# 2) Official DSpark drafter (used directly as model.safetensors, no conversion required):
hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --local-dir /path/to/kimi-k31-pro-dspark
```

### 3.3 Stream-Convert All 96 Official `NVFP4` Shards → `KIMI_STORE_DIR` (`~1.42 TiB` Output)

`kimi_v7_stream_convert_96shards.py` processes **1 shard (`~16.2 GiB`) at a time**, checks the safety free-disk floor (`--min-free-gb`, default `150 GiB`), extracts lossless `spine/*.safetensors` (`~67.6 GiB`, SHA256 verified), runs `build/kimi_v7_pack_converter` to write `moe/layer_{01..92}_h64sq2.bin` (`713.65 GiB`, `KISNV7S2`) + `moe/layer_{01..92}_h64sq4_fine.bin` (`633.94 GiB`, `KISNV7R2`), verifies inline SiTU-GLU MoE output cosine (`Hybrid Top-256 >= 0.90`, `W1 SQ4 >= 0.990`), fsyncs `checkpoint.json`, and deletes each temporary raw shard automatically — so **~1.65 TiB total free NVMe space** is sufficient instead of `3 TiB`.

```bash
# Optional: simulate full 96-shard disk trajectory first without downloading anything
python3 ./scripts/kimi_v7_stream_convert_96shards.py \
  --out-root /path/to/kimi-k31-v7-store \
  --dry-run

# Option A: Streaming download-convert-delete directly from Hugging Face (resumable via checkpoint.json)
python3 ./scripts/kimi_v7_stream_convert_96shards.py \
  --out-root /path/to/kimi-k31-v7-store \
  --threads 16

# Option B: Offline conversion from an already-downloaded local nvidia/Kimi-K3.1-Pro-NVFP4 directory
# (--reuse-dir shards are NEVER deleted; set --min-free-gb as needed)
python3 ./scripts/kimi_v7_stream_convert_96shards.py \
  --out-root /path/to/kimi-k31-v7-store \
  --reuse-dir /path/to/hf-kimi-k31-pro-nvfp4 \
  --threads 16
```

### Generated Store Layout & Runtime Contract

| Directory / File | Size | Format | Produced By |
|---|---:|---|---|
| `KIMI_STORE_DIR/spine/global_spine.safetensors` + `layer_{00..92}_spine.safetensors` | `~67.6 GiB` | Lossless original `safetensors` *(quantized on-load to `calibrated_v8` = `36.05 GiB` VRAM)* | `kimi_v7_stream_convert_96shards.py` |
| `KIMI_STORE_DIR/moe/layer_{01..92}_h64sq2.bin` | **`713.65 GiB`** | `KISNV7S2` Base 2-bit `H64-SQ2` (`9,295,872 B/exp`, `2.251 bpw`) | `kimi_v7_pack_converter` |
| `KIMI_STORE_DIR/moe/layer_{01..92}_h64sq4_fine.bin` | **`633.94 GiB`** | `KISNV7R2` Nested 2-bit fine residual (`8,257,536 B/exp`, combined `4.250 bpw` `Full-SQ4`) | `kimi_v7_pack_converter` |
| `KIMI_TOK_MODEL` (`tiktoken.model`) | `2.7 MiB` | Official Kimi-K3 tokenizer | `nvidia/Kimi-K3.1-Pro-NVFP4` |
| `KIMI_DSPARK_DIR` (`model.safetensors` + `config.json`) | `~4.96 GiB` | Official BF16 `DSpark` *(loaded & quantized on-fly to GPU `INT8-g128`)* | `Inferact/Kimi-K3.1-Pro-DSpark` |
| *(Optional)* `KIMI_V8MB_DIR` (`layer_{01..92}_v8mb.bin`) | `~57.3 GiB` | `V8M1` Candidate-D Mixed-Bit hot overlay *(omit `KIMI_V8MB_DIR` to run pure `H64-SQ2` + `Full-SQ4`)* | Optional hot-expert overlay |

*(Note: `--include-vision` also extracts vision-tower shards into `spine/vision_*.safetensors`. To convert a subset of shards for quick testing, pass `--only-shards 94,1,2,3`.)*

---

## 4. Build & Run (Zero Hardcoded Paths, No Weights Redistributed)

```bash
# 1. Build all 7 shared libraries + kimi_v7_pack_converter (dual sm_70 + sm_86 + AVX2/FMA/F16C) + Gate-0 test
cd kimi-k31-v9-orchestra
./scripts/build_orchestra_v9.sh
# Override GPU arch if needed:
# make -j8 CUDA_ARCH=sm_86 EXTRA_ARCH="" all

# 2. Launch multi-GPU Kimi-K3.1-Pro V9.2 HTTP server (OpenAI-compatible :18460, Swap=0 B)
#    (KIMI_V8MB_DIR is optional; omit it to run directly from KIMI_STORE_DIR H64-SQ2 + Full-SQ4)
KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
KIMI_TOK_MODEL=/path/to/kimi-k31-pro-tok/tiktoken.model \
KIMI_DSPARK_DIR=/path/to/kimi-k31-pro-dspark \
./scripts/run_kimi_v9_orchestra.sh

# 3. Smoke test & Swap=0 B check
./scripts/test_smoke.sh 18460
```

---

## 5. Multi-Node NVIDIA DGX Spark Distributed Mode (Pipeline Parallelism, 2..16 Nodes)

This folder also builds cleanly on **ARM64 DGX Spark GB10 (`sm_121a`, CUDA 13.0, 0 warnings)**:

```bash
# Build all 7 shared libraries natively on DGX Spark GB10 (ARM64 sm_121a)
make -j8 CUDA_ARCH=sm_121a EXTRA_ARCH="" HOST_SIMD="" all
```

Because `Kimi-K3.1-Pro` has **`93` layers** and **`kAttnResBlockSize = 12`**, an **8× DGX Spark** cluster (`200GbE ConnectX-7`) aligns **every inter-node stage cut to an exact `AttnRes` block boundary** (`[12, 12, 12, 12, 12, 12, 12, 9]` layers, `~80–97 GiB/Spark`, **100% in-memory**, `Swap = 0 B`, zero fast-path SSD I/O), with **Rank 7 owning `L84–L92`** so `PM6_Sim` tail probing executes locally with zero network hops:

```bash
# Verify 8-node AttnRes-12 Pipeline-Parallel Gate-1 (0.0e+00 bit-exact diff vs single-process 93L):
python3 ./scripts/test_pp_cluster_gate1.py

# Launch on each DGX Spark node (RANK=0..7 over ConnectX-7 200GbE):
WORLD_SIZE=8 RANK=0 \
PEERS="10.0.0.1:19500,10.0.0.2:19500,10.0.0.3:19500,10.0.0.4:19500,10.0.0.5:19500,10.0.0.6:19500,10.0.0.7:19500,10.0.0.8:19500" \
KIMI_STORE_DIR=/path/to/kimi-k31-v7-store \
./scripts/run_kimi_pp_spark_cluster.sh
```

- **Gate-1 Verified (`test_pp_cluster_gate1.py`)**: 8 independent worker processes (`L0..L92` over `TCP_NODELAY` `KPP1` binary framing) verified `prefill_diff = 0.0e+00`, `tree_diff = 0.0e+00`, `state2_diff = 0.0e+00` (`0` bit diffs across `OP_STEP`, `OP_COMMIT`, `OP_ROLLBACK`, `OP_RESET`, `FLAG_FULL_SQ4`; median 7-hop TCP overhead `1.49 ms` / `212 us/hop` on loopback).

> **License & Precision Contract**: MIT source code and scripts only — zero model weights are distributed. Selective `PM6_Sim` correction (`--corr-automaton`) uses bit-exact `Full-SQ4` (`4.250 bpw`) on triggered tokens without evicting V100 fast-path VRAM.
