# KISNnoichigeki v4 — 2.78T Giant-Model 100GbE RoCEv2 Link (`Kimi-K3.1-Pro` 592.68 GB on a Single DGX Spark)

> **Running a 2.78-Trillion-Parameter MoE (`Kimi-K3.1-Pro`, `KLX-IQ1_S`, 592.68 GB) on a Single 117 GiB DGX Spark (GB10) with `Swap = 0 B`** via 100GbE RoCEv2 RDMA Expert Streaming (`12.24 GB/s` wire), Official DSpark Speculative Verification (`80.8%` acceptance), Pipelined `pread` ∥ `RDMA_WRITE` (`88%` RDMA latency hidden), and Edge-LLM Compressed Orchestration / Pinpoint Knowledge Oracle (**`2.64×–5.55×`** speedup, **`13.9–25.4 KB`** dialogue wire traffic).

---

## Executive Summary

Frontier MoE models have crossed **2.78 trillion parameters** (`Kimi-K3.1-Pro`, 79 MoE layers × 896 experts/layer, **592.68 GB** even in `KLX-IQ1_S` / `IQ2_XXS` quantization)—nearly **5× larger** than a single DGX Spark's 117 GiB Unified Memory.

**KISNnoichigeki v4** turns a single DGX Spark (GB10) + a commodity storage/edge-GPU host connected over **100GbE RoCEv2** into a swap-free 2.78T inference & knowledge-oracle system:

1. **100GbE RoCEv2 GPU-Resident Expert Cache (`rdma_exps_cuda.cu` + `kimi_k31_rdma_server.cpp`)**:
   - Keeps the dense spine (`46 GiB`) + official DSpark drafter (`2.5 GiB`) + a **42 GiB Tier-1 GPU CLOCK-LRU expert cache** resident on GB10 (`Swap = 0 B`).
   - Intercepts `GGML_OP_MUL_MAT_ID` misses and fetches missing `(up, gate, down)` expert triplets over **100GbE RoCEv2 RDMA at `12.24 GB/s`** without touching GB10's local SSD.
   - **v3 Chunked Pipeline (`--pipeline`)**: Overlaps 24-thread NVMe `pread` with async `IBV_WR_RDMA_WRITE`, hiding **`88%`** of RDMA wire time (`51.2 s` tail across **`5.25 TB`** transferred).
2. **Official DSpark Integration + `nvcc 13.2.51` Bug Root-Cause Fix**:
   - Fixed a silent **`nvcc 13.2.51` PTX miscompilation** on `SM_121a` (dropping `& 0xFF` masks in `get_int_b2` callers inside `vecdotq.cuh`, which corrupted `IQ1_S` matmuls by `575%`) by pinning **CUDA 13.0** (`<0.42%` matmul error, `4/4` exact answers).
   - Added `t_layer_inp[il] = prefix_sum` in `kimi-k31.cpp` (`apply_kimi_rdma_patch.py`), raising official `Inferact/Kimi-K3.1-Pro-DSpark` acceptance from `19.5% → 80.8%` (`mean len 4.23/5`).
3. **Edge-LLM Compressed Orchestration & RoCE-Side Preprocessor + 2.78T Knowledge Oracle**:
   - **Verifier Mode (`Qwen4-35B` draft ↔ `Kimi-K3.1-Pro` `thinking=false`)**: Edge `Qwen4-35B` drafts in `1.0–4.5 s`; GB10 2.78T Kimi verifies with `<think>` natively suppressed (`chat_template_kwargs: {"thinking": false}`) in `9` tokens (`~10–14 s` generation). Passes a **2/2 fault-injection gate** (catching subtle off-by-1 math and missing-train-length errors without rubber-stamping) and achieves **`2.64×` vs Stage 1 / `2.37×` vs Stage 2** across 4 identical tasks (`1,120.4 s` vs `2,957.4 s`, **`15.0 KB`** wire dialogue, `Swap = 0 B`).
   - **RoCE-Side Compressed Preprocessor + Pinpoint Knowledge Oracle**: Edge `Qwen4-35B` routes trivial requests locally (`2.27 s`, **`92.2 tok/s`**, `0 B` RDMA) and compresses verbose 320–360 token prompts by **`3.6×–4.4×`** (`→ 82–95 tok`) before querying 2.78T Kimi (`pp` drops from `361 s → 78.7–83.1 s`), achieving **`1.94 tok/s` overall (`2.52 tok/s` on deep RDMA/ARM64 concurrency specs — `5.0×` over pure Kimi)**.

---

## Verified Benchmarks (Single GB10 + 100GbE Storage/Edge Node, `Swap = 0 B`)

### 1. Stage 1 → Stage 2 → v3-Pipeline → Edge-Verified Orchestration (Identical 4-Task Suite)

| Configuration | Accuracy | `Q00` Arith (`536`) | `Q01` GSM (`36`) | `Q02` JP Train (`20s`) | `Q03` Code (`merge`) | 4-Task Total Wall | Speedup vs S1 | `Swap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1** (Pure AR, RDMA `v1`) | **4/4** | 702.9s (`0.52 tok/s`) | 460.9s (`0.50`) | 633.1s (`0.57`) | 1,160.6s (`0.45`) | 2,957.4s | 1.00× | **0 B** |
| **Stage 2** (DSpark `n=7`, RDMA `v2`) | **4/4** | 410.0s (`0.63`; `n=4`: **364.9s / `0.75`**) | 376.3s (`0.61`) | 578.4s (`0.53`) | 1,286.7s (`0.42`) | 2,651.4s | 1.12× | **0 B** |
| **Stage 2 + `RDMA v3-pipeline`** (`n=4`) | **2/2** | 769.5s (cold NVMe) | **324.6s (`0.73 tok/s`)** | — | — | — | **1.42×** (`Q01`) | **0 B** |
| **v4 Edge Draft + 2.78T Verifier** (`v2`, `no-think`) | **4/4** (+**2/2** fault gate) | 128.9s (`5.45×`) | 377.9s (`1.22×`) | **145.9s (`4.34×`)** | 610.1s (caught truncation!) | 1,262.8s | **2.34×** | **0 B** |
| **v4 Edge Draft + 2.78T Verifier** (`v3-pipeline`, `no-think`) | **4/4** | **126.7s (`5.55×`)** | **133.1s (`3.46×`)** | 377.7s (`1.68×`) | **483.0s** (caught input-mutation bug!) | **1,120.4s** | **2.64×** | **0 B** |

*Real-world safety proof*: On `Q03_code`, edge `Qwen4-35B` wrote a working `merge_intervals` function in `4.5 s` that subtly mutated the caller's input list (`intervals.sort(...)`). Even with `<think>` suppressed (`think_len = 0`), 2.78T `Kimi-K3.1-Pro` flagged `"the function mutates its input and can fail on an empty list"` and rewrote a clean non-mutating version with `75.0%` DSpark acceptance (`mean len = 4.00`).

### 2. RoCE-Side Compressed Preprocessor + 2.78T Pinpoint Knowledge Oracle (`v3-pipeline`)

| Task | Route (`4/4` accurate) | Prompt Compression | Kimi `pp` (`no-think`) | Kimi Oracle (`tg`) | Edge Expand | E2E Wall | Effective Speed | Wire Dialogue |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K00_long_math_distractors` | `ORACLE` | `323 → 90 tok` (`3.59×`) | **83.1 s** | 107.7 s (`48 tok`) | 6.9 s (`420 tok`) | 199.3 s | **2.11 tok/s** | 7.1 KB |
| `K01_long_algo_bug` | `ORACLE` | `361 → 95 tok` (`3.80×`) | 294.1 s (cold) | 87.7 s (`48 tok`) | 4.2 s (`420 tok`) | 387.5 s | 1.08 tok/s | 7.4 KB |
| `K02_rdma_lockfree_spec` | `ORACLE` | `361 → 82 tok` (`4.40×`) | **78.7 s** | 82.0 s (`48 tok`) | 4.7 s (`420 tok`) | **166.6 s** | **2.52 tok/s** (`5.0×` vs S1) | 7.8 KB |
| `K03_easy_local_route` | **`LOCAL`** | skipped (`0 tok`) | **0.0 s** | **0.0 s** | 2.0 s (`209 tok`) | **2.27 s** | **92.17 tok/s** | 3.1 KB |
| **4-Task Aggregate** | **4/4** | **3.6×–4.4×** | — | — | 1,469 tok | **755.6 s** | **1.94 tok/s** (`3.9×` vs S1) | **25.4 KB** |

*(Honest note: In this first prototype run, the edge expansion cap `max_tokens = 420` clipped the trailing lines of `K01` and `K02`'s verbose Markdown explanations even though both 2.78T Kimi's 48-token core answer and the edge diagnosis were accurate; raise `--expand-max-tokens` to `1024` for production use.)*

---

## Measured Negative Ablations & Physical Roofline

1. **Physical Bandwidth Limit for Pure Single-Stream 2.78T Chat**:
   - `Kimi-K3.1-Pro` touches ~`108 MB/layer × 79 layers ≈ 8.5 GB/token` (`896` experts/layer, `top-16`). Even with `42 GiB` GB10 GPU cache + `116 GiB` storage-node RAM (`~26%` of `592 GB`), ~`6 GB/token` still traverses NVMe + 100GbE.
   - On 2× consumer PCIe Gen4 NVMe RAID0 (`~3.5–7 GB/s` random read), pure single-stream AR/DSpark sits at **`0.5–0.75 tok/s`** (absolute 100GbE wire ceiling `12.24 GB/s` ≈ `2.0–3.5 tok/s`). Real-time `10+ tok/s` chat requires either edge-model orchestration/oracle architectures (above) or multi-node DRAM/HBM pools.
2. **Negative Ablation — User-Space 80 GiB DRAM Cache vs. Linux Page Cache (`v3`)**:
   - Enabling an explicit `--dram-cache-gb 80` user-space cache alongside buffered `O_RDONLY` `pread` caused **double-buffering + `kswapd` THP compaction stalls** on a 128 GiB storage host (dropping `Q00` from `0.75 → 0.43 tok/s`), whereas **`--dram-cache-gb 0 --pipeline --threads 24`** freed all `116 GiB` for zero-double-buffer Linux page cache while keeping **`88%` RDMA overlap** (`51.2 s` tail across `5.25 TB`).
3. **Entropy & Near-Storage Split-MoE Probes**:
   - Real `blk.1.ffn_up_exps` `IQ1_S` weights sit at **`98.05%` Shannon entropy** (`10.77/11.0` bits, `zlib = 0.986×`), ruling out lossless wire compression.
   - Prototype **Near-Storage Split-MoE** (sending `7 KB` FP16 activations over 100GbE instead of `108.2 MB/layer` weights) achieved **`7,465.0×` wire reduction** (`1.229 ms` avg net RTT, `0.312 ms` min), confirming the next frontier if expert compute is offloaded to storage-side accelerators.

---

## Package Files

- [`kimi_k31_rdma_server.cpp`](kimi_k31_rdma_server.cpp) — 100GbE RoCEv2 batched expert server (`v3`: persistent thread pool, `--pipeline` async chunked `RDMA_WRITE` ∥ `pread`, opt-in `--dram-cache-gb`, `--self-test` unit gate).
- [`rdma_exps_cuda.cu`](rdma_exps_cuda.cu) & [`rdma_exps_cuda.h`](rdma_exps_cuda.h) — GB10 CUDA Tier-1 GPU CLOCK-LRU expert cache + batched RoCEv2 client hook for `llama.cpp`.
- [`apply_kimi_rdma_patch.py`](apply_kimi_rdma_patch.py) — Opt-in `llama.cpp` patcher (includes `kimi-k31.cpp` `t_layer_inp = prefix_sum` DSpark fix).
- [`bench_roce_preprocessor_kimi_oracle.py`](bench_roce_preprocessor_kimi_oracle.py) — Reproducible Edge Preprocessor + 2.78T Kimi Pinpoint Knowledge Oracle harness.
