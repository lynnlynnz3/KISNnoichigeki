# Kimi-K3.1-Pro (2.78T) on a Single NVIDIA DGX Spark (`GB10`)

**Nothing new, scientifically.**

Standard systems engineering only: mixed-precision quantization (`NVFP4` / `INT8` / 2-bit Hadamard `SQ2`), coalesced `WMMA` kernels tuned for `sm_121a` (`273 GB/s` LPDDR5X), scan-resistant LRU caching with a per-layer starvation floor, strict Top-1 speculative tree verification (`DSpark` + Prompt Lookup), and optional `100GbE` RoCEv2 cold-miss streaming.

Pure code and scripts under the MIT License — **zero model weights are distributed**.

---

## 1. Hardware & Scope Boundary

| Item | Verified Configuration |
|---|---|
| **Compute Node** | Single **NVIDIA DGX Spark** (`1× GB10`, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB Unified Memory / `117.5 GiB` Linux, `273 GB/s` theoretical LPDDR5X) |
| **Swap Policy** | **`Swap = 0 B` strictly enforced** via `16 GiB` OS headroom (`--spine-min-free-mib 16384 --moe-min-free-mib 16384`) |
| **Resident Footprint** | `41.7 GiB` `balanced` Spine (93 layers) + `35.1 GiB` SQ2 Hot LRU (`4,051` experts ≈ `44/layer`, `12/layer` starvation floor) = `102 GiB` total RSS (`15 GiB` available, `Swap = 0 B`) |
| **Storage Backing (Important Distinction)** | **Local NVMe / USB-SSD** cold-read throughput is measured directly on the GB10 ([`results/gb10_local_ssd_bench.json`](results/gb10_local_ssd_bench.json)). **Full 93-layer live benchmarks** ([`results/gb10_93l_capped_prefill_live_bench.json`](results/gb10_93l_capped_prefill_live_bench.json), [`results/gb10_93l_unlimited_prefill_live_bench.json`](results/gb10_93l_unlimited_prefill_live_bench.json)) stream cold MoE misses over **100GbE RoCEv2 RDMA** from a remote NVMe storage host because the full 2.78T converted store exceeds free capacity on the Spark's internal drive. Local Gen4 NVMe cold-miss latency will be bounded by its `3.11 GiB/s` 8-thread random read rate. |

---

## 2. Explicit Disclosure of Every Approximation (Lossy vs. Exact)

Do **not** interpret outputs from this setup as bitwise or quality-identical to full-precision `BF16`/`FP8` Kimi-K3.1-Pro. Every shortcut is listed explicitly below:

### Lossy Approximations Active in the 93-Layer Runs
1. **Spine Quantization (`--spine-quant-profile balanced`, `41.7 GiB`)**:
   - KDA projections (`q/k/v/g/o`) and shared experts: `NVFP4-b16` (4-bit FP4 with FP8 block-16 scales).
   - DSA projections (`g_proj`, `o_proj`, `q_b_proj`) and MoE `routed_down`/`routed_up`: `INT8-g128`.
   - Protected in higher precision (`BF16`/`FP32`/`MXFP8`): `Layer 0`, `Layer 92`, `kv_b_proj`, router `gate`, `q_a`/`kv_a`, norms, and DSA indexer.
2. **MoE Weight Compression (`--nozo-layer-m-schedule all:0`)**:
   - Routed experts (`92 layers × 896 experts`) are quantized to **2-bit Hadamard SQ2** (`8.86 MiB/expert`, `0` 4-bit fine residual channels).
3. **Active Expert Pruning (`--nozo-active-experts 8`)**:
   - Evaluates Top-8 routed experts per token instead of the model's native Top-16, re-normalized using unbiased router probabilities.
4. **Cache-Aware Routing & Cold-Miss Caps**:
   - **Decode**: Soft hot-expert tie-breaker (`cache_bias = 0.20 σ`), `max_cold_experts = 1`, `cold_score_margin = 0.65 σ`, and `cold_anchor_only = true` (only node `t = 0` may pull a cold expert; speculative branches `t > 0` evaluate hot experts only).
   - **Prefill**: `cold_anchor_only = false` (all prompt tokens eligible). Both **Capped Prefill** (`prefill_max_cold_experts = 12` per 32-token chunk, `0.65 σ` margin) and **Unlimited Prefill** (`prefill_max_cold_experts = -1`) are reported side-by-side below.

### Exact Components (Verified by Gate-1 Tests)
- **Speculative Verification (`T = 0.0`)**: **Strict Top-1 greedy** (`crossword_margin = 0.0`, `crossword_min_prob_ratio = 0.0`) for both Adaptive Tree `DSpark` (`tree_budget = 16`) and Prompt Lookup (`min_draft = 4`). No relaxed Crossword token acceptance is enabled; speculative verification matches the quantized target's greedy `argmax`.
- **Single-GPU 93L Loop & Quantized Kernels (`Gate-1`)**:
  - `test_kimi_v7_single_loop_gpu 0`: **5/5 PASS** (`finalize_last cos = 1.00000000`, `Determinism bit_diffs = 0`, `final_norm-only cos = 1.00000000`).
  - `test_kimi_v7_gb10_spine_quant_gpu --self-test`: **PASS** (`NVFP4` WMMA `cos = 0.99999998`, `INT8` WMMA `cos = 0.99999996`).
  - Per-layer LRU starvation floor (`kMinProtectedHotPerLayer = 12 > k_active = 8`) prevents cross-layer eviction cascades.

---

## 3. Verified Real-Silicon Benchmarks (`GB10`, `Swap = 0 B`)

### 3.1 Cold-L2 Spine Kernels (`>= 100 MiB` rotating working set, 0 H2D/D2H)

Raw JSON: [`results/gb10_cold_l2_spine_kernels.json`](results/gb10_cold_l2_spine_kernels.json)

| Benchmark (Cold L2 > 24 MiB) | Before | After (`sm_121a` Coalesced WMMA + REG-512 KDA) | Speedup / Notes |
|---|---:|---:|---|
| 69L KDA-Tree Attention (`T = 16`) | `314.0 ms` | **`156.2 ms`** | **`2.01×`** (1-launch fused tree conv1d + DFS delta) |
| 69L KDA-Linear Attention (`T = 8`) | `193.2 ms` | **`120.2 ms`** | **`1.61×`** |
| KDA Delta Recurrence (`T = 16`, 69L) | `19.2 ms` | **`6.8 ms`** | **`2.83×`** (register-resident 512-thread state) |
| Integrated Major Spine Matrices (`93L`, `T = 8` / `T = 16`) | `256.9 / 311.8 ms` | **`200.9 / 232.9 ms`** | `~91%` of Spine GEMVs |
| Integrated `INT8 [12288, 7168]` (`T = 8` / `T = 16`) | `109.1 / 89.1 GB/s` | **`206.8 / 191.0 GB/s`** | Standalone WMMA peak: **`217.8 GB/s`** (`79.8%` of `273 GB/s`) |
| Integrated `NVFP4 [12288, 7168]` (`T = 8` / `T = 16`) | `160.5 / 125.9 GB/s` | **`177.9 / 150.5 GB/s`** | Standalone WMMA-Prefetch peak: **`212.4 GB/s`** (`77.8%` of `273 GB/s`) |

### 3.2 Local GB10 Storage Cold-Read Ceiling

Raw JSON: [`results/gb10_local_ssd_bench.json`](results/gb10_local_ssd_bench.json)

| Storage Device & Pattern (`O_DIRECT` / cold cache) | Threads | Throughput | Effective Latency / Slice |
|---|---:|---:|---:|
| Internal Gen4 NVMe — `8.86 MiB` SQ2 Random | 1T / 4T / 8T | `1.17` / `1.98` / **`3.11 GiB/s`** | `7.41` / `4.36` / `2.78 ms` |
| Internal Gen4 NVMe — `8.86 MiB` SQ2 Sequential | 4T | **`4.07 GiB/s`** | `2.13 ms` |
| Internal Gen4 NVMe — `1.10 MiB` Fine M256 Random | 4T / 8T | `2.07` / **`3.37 GiB/s`** | `0.52` / `0.32 ms` |
| External USB-SSD — `8.86 MiB` Random / Seq | 4T | `0.50` / `0.59 GiB/s` | `17.19` / `14.57 ms` |

### 3.3 Full 93-Layer Live Server A/B (`balanced` Spine, `M = 0` SQ2, `k = 8`, Strict Top-1, 100GbE RoCEv2 Backing, `Swap = 0 B`)

Raw JSONs (every round recorded verbatim):
- **Capped Prefill (`prefill_max_cold = 12`, `rep_pen = 1.0`)**: [`results/gb10_93l_capped_prefill_live_bench.json`](results/gb10_93l_capped_prefill_live_bench.json)
- **Unlimited Prefill Control (`prefill_max_cold = -1`, `rep_pen = 1.05`)**: [`results/gb10_93l_unlimited_prefill_live_bench.json`](results/gb10_93l_unlimited_prefill_live_bench.json)

> **Metric definitions**: `TTFT` = time to first streamed round (includes full prefill). `Decode tok/s` = `(completion_tokens - 1) / (wall - ttft)` for multi-round responses (`n/a` when `rounds == 1`). `E2E tok/s` = `completion_tokens / wall` (includes prefill). Startup prewarm: `2,392` experts in `6.88 s` (`158.1 s` total boot from USB-SSD Spine).

| Prompt | Config | TTFT | Decode tok/s | E2E tok/s | RDMA MiB | LRU Hit | Output & Honest Quality Audit |
|---|---|---:|---:|---:|---:|---:|---|
| `T0_France_EN` | Capped (`12`) | **`7.68 s`** | `n/a` (1 rnd) | `0.26` | `14,849` | `79.0%` | **PASS** — `Paris.` |
| `T0_France_EN` | Unlimited (`-1`) | `34.07 s` | `n/a` (1 rnd) | `0.03` | `87,429` | `30.1%` | **PASS** — `Paris` |
| `T1_Fuji_JP` | Capped (`12`) | **`10.15 s`** | `3.25` | **`2.01`** | `33,005` | `96.7%` | **PASS** — `87℃` + accurate altitude/pressure reason in natural Japanese |
| `T1_Fuji_JP` | Unlimited (`-1`) | `33.06 s` | `4.08` | `0.99` | `119,459` | `96.8%` | **PASS** — `約87度` + accurate pressure reason |
| `T2_Everest_MT` (`prefix=109/102`) | Capped (`12`) | **`11.02 s`** | **`5.17`** | `1.15` | `26,702` | `97.2%` | **PASS** — `70℃` (multi-turn KV prefix reused) |
| `T2_Everest_MT` (`prefix=102`) | Unlimited (`-1`) | `24.64 s` | `4.24` | `1.14` | `88,519` | `96.9%` | **PASS** — `およそ70度` (multi-turn KV prefix reused) |
| `T3_Shor_JP` | Capped (`12`) | **`9.48 s`** | `2.67` | **`2.00`** | `42,110` | `96.9%` | **PARTIAL/PASS** — Clean 2-sentence Japanese (quantum parallelism/entanglement, less technical than unlimited run) |
| `T3_Shor_JP` | Unlimited (`-1`) | `35.52 s` | `2.19` | `1.33` | `160,026` | `97.5%` | **PASS (minor typo)** — Accurately explains period-finding + QFT (`量子フューリエ変換`), 2-bit kanji slip `干渋` for `干渉` |
| `T4_Python_CodeEdit` | Capped (`12`) | **`31.75 s`** | **`7.13`** | **`2.27`** | `91,968` | `96.1%` | **KNOWN DEFECT** — Type hints & `timeout: int = 30` applied, **but** emits `range(reretry_limit)` and drops closing quote (`retries)`) |
| `T4_Python_CodeEdit` | Unlimited (`-1`) | `115.70 s` | `6.97` | `0.80` | `410,132` | `96.4%` | **KNOWN DEFECT** — Preserves closing quote (`retries')`), **but** still emits `range(reretry_limit)` |

#### Root Cause of the `range(reretry_limit)` Defect (Unedited)
In Kimi-K3.1-Pro's `tiktoken` vocabulary, `range(retry_limit):` tokenizes with a merged punctuation+prefix token `5941 = "(re"` followed by `7681 = "try"`. Under 2-bit SQ2 (`M = 0`) + `k = 8`, immediately after `5941 = "(re"`, the quantized target's greedy `argmax` selects `"retry"` instead of `"try"` regardless of repetition penalty (`1.0` or `1.05`) or prefill cap (`12` or `-1`). Because speculative verification is Strict Top-1 (`margin = 0.0, ratio = 0.0`), the verifier faithfully reproduces this quantization artifact rather than masking it.

---

## 4. Build, Gate-1 Self-Tests, and Run

### Prerequisites
- NVIDIA DGX Spark (`GB10`, `sm_121a`) with CUDA Toolkit (`nvcc`), `g++`, and Python 3 (`numpy`, `torch` not required for runtime).
- Optional: `libibverbs-dev` if building with `ENABLE_RDMA=1`.
- Your own legally obtained `moonshotai/Kimi-K3.1-Pro` weights, `tiktoken.model`, and official `DSpark` drafter (subject to Moonshot AI's Modified MIT License).

### Build & Gate-1 Verification (Run Before Any Benchmark)
```bash
cd kimi-k31-pro-gb10

# Local NVMe build (default; compiles with -Wall -Wextra -Werror):
bash build_gb10.sh

# Or with optional 100GbE RoCEv2 RDMA client enabled:
ENABLE_RDMA=1 bash build_gb10.sh

# Gate-1 GPU & CPU self-tests (run GPU binaries before launching the 102 GiB server):
./build/test_kimi_v7_gb10_spine_quant_gpu --self-test
./build/test_kimi_v7_single_loop_gpu 0
python3 src/test_kimi_v7_prompt_lookup_cpu.py
python3 src/test_kimi_nozo_server_cpu.py
```

### Convert Safetensors -> `v7-store` & Launch Server
```bash
# 1. Stream-convert official Kimi-K3.1-Pro safetensors into v7-store (spine/ + moe/)
python3 src/kimi_v7_stream_convert_96shards.py \
  --model-dir /path/to/Kimi-K3.1-Pro \
  --out-dir /path/to/kimi-k31-v7-store \
  --converter ./build/kimi_v7_pack_converter

# 2. Launch local-NVMe single-GB10 server (Swap = 0 B enforced via 16 GiB floor):
STORE_ROOT=/path/to/kimi-k31-v7-store \
TOK_MODEL=/path/to/tiktoken.model \
DSPARK_DIR=/path/to/kimi-k31-pro-dspark \
bash run_gb10_server.sh

# Optional: set MOE_RDMA_HOST=<storage-host-ip> (with ENABLE_RDMA=1 build) to stream cold MoE misses over RoCEv2.
```

---

## 5. Files

- [`build_gb10.sh`](build_gb10.sh) — Builds `libkimi_v7_fast_engine.so`, `libkimi_v7_moe.so`, `libkimi_v7_tp8_loop.so`, `libkimi_v7_cpu_fastops.so`, `kimi_v7_pack_converter`, and Gate-1 GPU test binaries (`-Wall -Wextra -Werror`).
- [`run_gb10_server.sh`](run_gb10_server.sh) — Launches the OpenAI-compatible + WebUI server (`balanced` Spine, `M=0` SQ2, `k=8`, Strict Top-1, `Swap = 0 B` guard).
- [`src/`](src/) — Standalone C++/CUDA kernels, Python runtime, converter, and Gate-1 tests.
- [`results/`](results/) — Verbatim sanitized JSON logs backing every number in this document.

---

## License

Code, kernels, and scripts in this directory are licensed under the **MIT License** (see repository root [`LICENSE`](../LICENSE)). No model weights or third-party assets are included.
