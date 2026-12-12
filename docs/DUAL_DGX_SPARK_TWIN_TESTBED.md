# Dual DGX Spark Testbed & Multi-Spark Architecture Guide (`KISNnoichigeki V6.5.1`)

> **Honesty & Status Disclosure (Please Read First)**
>
> The author currently owns **only ONE Gen4 NVIDIA DGX Spark (GB10, 128 GB UMA)** and does **not** have a physical 2× DGX Spark 200GbE cluster.
> Accordingly, every item below is strictly labeled into one of three tiers:
>
> 1. **Measured (Single Gen4 Spark)**: Verified on physical GB10 hardware with complete unedited decoded outputs and `Swap = 0 B` logs (see main `README.md`).
> 2. **Runnable Testbed (`alpha code — untested on 2× physical Sparks`)**: [`scripts/kisn_twin_spark_testbed.py`](../scripts/kisn_twin_spark_testbed.py) — zero-dependency Python 3 implementation whose protocol and safety invariants (Exact match, Exact rollback, Crossword synonym accept vs. numeric error reject, stale `session_id` HTTP 409 guard) passed local TCP/HTTP loopback self-tests (`--role loopback-selftest`), **but has NOT yet been benchmarked across two physical Sparks**. No 2-Spark tok/s numbers are claimed here.
> 3. **Proposed / Untested RFC (Design Ideas Only)**: Two hardware-motivated architecture proposals (`3-Tier 200GbE RDMA Remote-RAM Expert Pool` and `streamd` multi-model weight memory daemon) documented transparently as untested prior-art / collaboration RFCs.

---

## 1. Two-Regime Multi-Spark Physics Map (When to Use TP vs. Twin Spark)

Before benchmarking two or more DGX Sparks (128 GB Unified Memory each, 200GbE ConnectX-7 QSFP interconnect), the optimal architecture splits cleanly into **two physical regimes** depending on whether the target model fits in combined RAM:

| Regime | Example | Best Architecture | Why |
|---|---|---|---|
| **Regime A: Model fits in combined RAM** (`model_bytes <= total_ram`) | 4× Spark (512 GB) for 552B Exact MXFP4, or **2× Spark (256 GB) for 2-bit H64-VQ (101 GB)** | **Tensor Parallel (`TP`) + Crossword / DSpark** | Zero SSD traffic, `N×` LPDDR5X aggregate bandwidth (`N × 273 GB/s`), multiplied by speculative/Crossword compute-skipping. |
| **Regime B: Model exceeds combined RAM** (`model_bytes > total_ram`) | **2× Spark (256 GB) for 552B 100% Exact MXFP4 (510 GB)**, or 4× Spark for 2.78T Kimi | **Same-Brain Twin Spark** (or **3-Tier 200GbE RDMA Pool**, RFC below) | Plain TP either OOMs or falls back to B=1 SSD streaming per node. Twin Spark lets Spark A draft fast from 0 B SSD compressed RAM while Spark B verifies `K` tokens in **one Batch-Union Exact MXFP4 pass** (amortizing each SSD/cache expert read across `K` tokens). |

---

## 2. Runnable Testbed: Same-Brain Twin Spark (`alpha code — untested on 2× Sparks`)

### Concept
- **Spark A (Drafter Node)**: Runs the **same 552B model** in 2-bit H64-VQ (`0 B SSD` warm-state + Self-Distilled DSpark) via `llama-server` (`--port 18420`), streaming `K`-token candidate chunks (`--chunk-tokens 48`) with zero SSD reads.
- **Spark B (Exact Verifier Node)**: Runs the **100% Exact MXFP4** verifier (`ds41_crossword_v53`) behind [`kisn_twin_spark_testbed.py --role verifier`](../scripts/kisn_twin_spark_testbed.py) (`--port 18460`). While Spark A drafts chunk `i+1`, Spark B runs a **single batched Batch-Union pass** on chunk `i` over 200GbE.
- **Two selectable verification contracts**:
  - `--verify-mode exact`: Strict 100% greedy identity with Spark B's Exact MXFP4 verifier (rolls back KV cache via zero-recompute `AR_FROM_VERIFY` on the very first token mismatch).
  - `--verify-mode crossword`: Accepts safe wording variations (`top_k=5, margin=2.0`) in one pass while immediately rolling back on any numeric/factual wrinkle (`critical_count > 0`).

### Step 0 — Mandatory Local Loopback Self-Test (Runs Anywhere, No GPU Required)
```bash
python3 scripts/kisn_twin_spark_testbed.py --role loopback-selftest
```
Expected output:
```text
[SELFTEST PASS] All 5 Dual DGX Spark Twin protocol & safety invariants passed (exact_accept, exact_rollback, crossword_synonym_accept, crossword_numeric_reject, stale_session_409). NOTE: synthetic loopback mock only — NOT a 2-Spark speed claim.
```

### Step 1 — Start Exact Verifier Daemon on Spark B (200GbE IP, e.g. `10.0.0.2`)
```bash
python3 scripts/kisn_twin_spark_testbed.py \
  --role verifier \
  --host 0.0.0.0 --port 18460 \
  --crossword-bin /path/to/ds41_crossword_v53 \
  --lib-dir /path/to/ds41_v53_libs \
  --model-gguf /path/to/DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00044.gguf \
  --pack-dir /path/to/pack \
  --sketch-dir /path/to/sketch \
  --core-bin /path/to/core.bin \
  --cache-gib 44
```

### Step 2 — Run Official 6-Prompt Twin Benchmark from Spark A (with `llama-server` on `:18420`)
```bash
# Strict 100% Exact MXFP4 equivalence + Spark B Pure AR baseline comparison
python3 scripts/kisn_twin_spark_testbed.py \
  --role twin-bench \
  --drafter-url http://127.0.0.1:18420 \
  --verifier-url http://<SPARK_B_200GBE_IP>:18460 \
  --verify-mode exact \
  --chunk-tokens 48 \
  --max-tokens 256 \
  --also-run-verifier-ar \
  --output twin_spark_v651_exact_results.json
```

### Community Tester Call (How to Contribute Real 2× Spark Numbers!)
If you own **2× NVIDIA DGX Sparks** (Gen4 or Gen5 FE, 200GbE QSFP or 10GbE LAN), we would love your real measurements — positive **or** negative!
Please open a GitHub Issue or Discussion with:
1. The generated JSON file (`twin_spark_v651_exact_results.json`, which records complete decoded outputs, `exact_match_pct`, 200GbE RTT, Spark B Pure AR baseline, and both nodes' `swap_used_kib`).
2. Hardware notes: Gen4 vs. Gen5 SSD model, interconnect (200GbE QSFP / 10GbE / 1GbE), and driver/CUDA version.

---

## 3. Proposed / Untested RFCs (Architecture Ideas Only — NOT Yet Implemented)

> **Status: `[PROPOSED / UNTESTED RFC]`** — Included transparently as open MIT research/engineering proposals to invite 2× Spark collaborators and document prior art. None of the numbers in Section 3 are measured benchmarks.

### RFC #1: 3-Tier 200GbE RDMA Remote-RAM Expert Pool (Weight-Pulling Over RoCEv2)
Standard Tensor Parallel (`TP`) and Expert Parallel (`EP`) kernels assume the entire model fits in aggregate cluster RAM and transfer **activations (~10 KB)** per layer. When a 510 GB MXFP4 model exceeds 2× Spark aggregate RAM (256 GB), look at the actual physical bandwidth hierarchy of two DGX Sparks linked via their built-in ConnectX-7 200GbE QSFP NICs:

| Storage / Memory Tier | Physical Burst Bandwidth | Typical Latency | Notes |
|---|---:|---:|---|
| Tier 1: Local LPDDR5X UMA | ~273 GB/s | ~0.1 µs | ~90 GiB hot experts |
| **Tier 2: Peer Spark RAM over 200GbE One-Sided RDMA READ (RoCEv2)** | **~22–24 GiB/s** | **~2–5 µs** | **~2× faster than Gen5 NVMe (11.4 GiB/s), ~3.5–4× faster than Gen4 NVMe, ~10× lower latency, zero SSD wear, ~0% peer GPU load** |
| Tier 3: Local / Peer NVMe SSD | ~5–11.4 GiB/s | ~30–100 µs | Cold tail experts only |

**Proposed mechanism**: Keep ~115 GiB of warm overflow experts pinned in Spark B's RAM as a passive RDMA memory region (`ibv_reg_mr`). On a Tier-1 cache miss on Spark A, issue a **One-Sided RDMA READ burst** from Spark B's RAM at ~22–24 GiB/s (and promote hot weights into Spark A's local RAM) instead of stalling on SSD — with zero 122-per-token TP AllReduce barriers. (For single-shot cold experts not worth promoting, Hybrid EP can alternatively ship the ~10 KB token activation to Spark B.)

### RFC #2: `streamd` — Userspace Multi-Model AI Weight Memory Daemon (Replacing `kswapd`)
Traditional OS memory reclaim (`kswapd`) is built around **writing dirty anonymous pages to swap**, which destroys SSD endurance and stalls inference latency on `Swap = 0 B` Unified Memory AI PCs. Yet AI expert weights are **100% read-only (clean, discardable, re-streamable)**.

> [!WARNING]
> **High Systems Risk — Intentionally Hard to Enable / Strictly Opt-In Only**
> Cooperative `MADV_DONTNEED` weight shedding touches low-level virtual memory & GPU synchronization invariants and carries real operational risks if misused:
> 1. **GPU Use-After-Free / Silent Zero-Read Corruption**: Calling `madvise(MADV_DONTNEED)` while any CUDA stream or background worker is still reading those Unified Memory pages can silently return zeroed weights or fault the GPU. It is **only** safe behind strict `cudaStreamSynchronize` + slot-pinning + inward page-alignment guards.
> 2. **Multi-Model Thrashing, Runaway I/O & Thermal Risk**: Even though `MADV_DONTNEED` itself performs zero swap writes, a misconfigured reserve threshold or grow/shrink feedback loop between two busy models (or a rogue local client) can trigger **infinite eviction/re-stream thrashing** — continuously hammering NVMe/network reads, heating SSDs, burning power, and amplifying OS log/metadata wear. Strict hysteresis, cooldown timers, eviction-rate circuit breakers, and `0600` user-only Unix socket permissions are mandatory.
> 3. **Deliberate Opt-In Friction (Policy)**:
>    - **Phase 1 (V6.5.1 per-process Dynamic Elastic UMA Pool)**: **Disabled by default**; requires explicit opt-in (`LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1`) and automatically refuses to activate on discrete PCIe GPUs.
>    - **Phase 2 (`streamd` daemon)**: **Not implemented or shipped.** Any future prototype will intentionally stay behind explicit experimental opt-in flags (e.g., `--i-understand-streamd-risks`, `0600` socket, hard min-slot floor) and will **never** auto-install or run by default.

- **Phase 1 (Implemented & Unit-Tested in V6.5.1 — Opt-In OFF by Default)**: Per-process **Dynamic Elastic UMA Pool** ([`kisn_v651_dynamic_elastic_pool.cuh`](../patches/gb10/kisn_v651_dynamic_elastic_pool.cuh)) reserves virtual address space (`0 B` physical RAM at boot), auto-grows into idle `MemAvailable`, and automatically sheds unpinned cold experts via **inward page-aligned `madvise(MADV_DONTNEED)`** (`96.7%` physical `VmRSS` return verified under `-O2 -DNDEBUG` full-byte `memcmp` on GB10 ARM64) whenever `MemAvailable` drops below safety reserve or `Swap > 0` — zero server shutdown, zero OOM crash.
- **Phase 2 (`[PROPOSED / UNTESTED RFC — NOT SHIPPED]`: `streamd`)**: A lightweight userspace coordinator daemon over user-private (`0600`) Unix sockets / shared memory managing multiple co-resident 500B+ / VLM / coding models on one AI PC. When Model A receives a request, `streamd` signals idle Model B to `MADV_DONTNEED` 20 GiB of cold expert pages in ~1 ms (keeping Model B's Spine + KV cache alive with zero shutdown) so Model A immediately expands — bringing Linux page-cache elasticity natively to multi-model AI PCs.
- **ROM-like Model Storage Synergy (Zero Swap Writeback)**: Because `streamd` / `MADV_DONTNEED` performs **0 bytes of swap writeback**, model weights behave like a read-only "AI model ROM" without burning SSD write endurance — ideal for enthusiasts swapping multiple models and kernels daily.
