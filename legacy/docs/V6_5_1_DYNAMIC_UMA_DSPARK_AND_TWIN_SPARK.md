# KISNnoichigeki `V6.5.1` — 2-Bit Self-Distilled DSpark, Crossword `R689`, Bonus Zero-Swap Dynamic Elastic UMA Pool & Dual DGX Spark Testbed

> **Pure MIT Patches & Scripts Only (No Model Weights / No Traces Distributed)**
> Every addition in `V6.5.1` is shipped strictly as **open-source MIT patches and reproducible scripts**. No upstream model weights, distilled GGUFs, or hidden-state trace dumps are distributed in this repository.

![KISNnoichigeki V6.5.1 Single Gen4 DGX Spark Comparison & Live Zero-Swap Shrink Proof](KISNnoichigeki_V651_Single_Spark_Comparison.png)

---

## 1. What Is New in `V6.5.1`

1. **7.5-Minute 2-Bit H64-VQ Self-Distilled DSpark (`dspark_v651_2bit_self_distill.py`)**
   - Un-distilled official DSpark weights suffer low acceptance (`~9.5–12.2%`) against a 2-bit H64-VQ target model.
   - Fine-tuning only the **69 dense/attention/Markov/confidence tensors (`636M` params; all 128 MXFP4 experts frozen)** for **148.9 seconds (`260` steps, `3,394` train / `256` held-out anchors)** monotonically improved all 5 draft slots (`slot_top1`: `[0.566, 0.418, 0.309, 0.312, 0.309]` → `[0.590, 0.426, 0.320, 0.328, 0.340]`) and raised live `jp_arith` ~~lossless~~ **strict top-1 acceptance against the H64-VQ target** from `38.2%` to **`49.6%`** (`python_code`: **`63.6%`**).
2. **Opt-In Crossword Relaxed Acceptance Patch (`apply_crossword_relaxed_r689_v651.py`)**
   - Minimal opt-in patch to `llama.cpp` `common/sampling.cpp` (`LLAMA_SPEC_RELAX_TOPK=5`, `LLAMA_SPEC_RELAX_MARGIN=2.0`) with an EOG/EOS boundary safety guard (`!llama_vocab_is_eog`). Disabled by default when env vars are unset.
3. **Bonus Feature ("おまけ"): Zero-Swap Dynamic Elastic UMA Pool + Speculative-Aware 2-Bit CLOCK (`kisn_v651_dynamic_elastic_pool.cuh` / `apply_dynamic_elastic_lru_v651.py`)**
   - **Why we built it**: On a `Swap = 0 B` Linux Unified Memory machine (where swap writeback is disabled to avoid SSD wear and latency stalls), hardcoding a static RAM cap (e.g., `H64_RAM_GB=80`) either causes OOM crashes when too high, or wastes idle RAM and triggers LRU thrashing when too low.
   - **Safety & Deliberate Opt-In Friction**: Disabled by default (`LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1` required, UMA-only, automatically disabled on discrete PCIe GPUs). Because `MADV_DONTNEED` on active GPU pages can corrupt reads if unsynchronized, this feature is intentionally gated behind explicit opt-in, strict `cudaStreamSynchronize` + slot-pinning + inward OS-page alignment, and a hard minimum-slot floor. Do **not** blindly deploy on mission-critical production machines without running `test_dynamic_elastic_lru_v651.cpp` on your target kernel first.
   - **How it works (opt-in via `LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1`)**:
     - Reserves virtual address space only via `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` (`0 B` physical RAM committed at boot).
     - **Auto-Grow**: When `SwapUsed == 0` and `MemAvailable >= reserve_high_gib` (`2.8–3.5 GiB`), expands the cache ceiling smoothly instead of evicting hot experts.
     - **Auto-Shrink (Zero Swap Writeback!)**: When another Linux application (or KV growth) pushes `MemAvailable < reserve_low_gib` (`2.0–2.5 GiB`) or `SwapUsed > 0`, sheds unpinned cold experts and returns physical pages directly to Linux via **inward OS-page-aligned `madvise(MADV_DONTNEED)`** — **0 bytes written to SSD, zero server restart, zero adjacent-slot corruption**.
     - **Speculative-Aware 2-Bit CLOCK (`LLAMA_UNIT_GPU_H64_SPEC_PRIORITY=1`)**: Committed AR (`tc == 1`) hits receive `ref = 2`, while speculative verify (`tc > 1`) misses enter with probationary `ref = 0` so rejected draft tokens do not evict hot real-token experts.
4. **Dual DGX Spark Testbed (`alpha code — untested on 2× physical Sparks`) + Multi-Spark RFCs**
   - See [`DUAL_DGX_SPARK_TWIN_TESTBED.md`](DUAL_DGX_SPARK_TWIN_TESTBED.md) for the runnable zero-dependency Same-Brain Twin Spark testbed (`kisn_twin_spark_testbed.py`, local 5-invariant loopback self-test PASS) and our transparent `[PROPOSED / UNTESTED RFC]` proposals (`3-Tier 200GbE RDMA Remote-RAM Expert Pool` and `streamd` multi-model weight memory daemon).

---

## 2. Verified Single Gen4 DGX Spark (`1× GB10`) Official 6-Prompt Benchmark (`Swap = 0 KiB`)

All 4 arms below were measured on the **same single Gen4 NVIDIA DGX Spark / ThinkStation PGX (`1× GB10`, `117 GiB` usable UMA, `Swap = 0 KiB`, `max_tokens = 256`, `greedy T = 0.0`)** on the identical 6-prompt suite (`jp_arith`, `python_code`, `math_proof`, `gsm8k_word`, `en_science`, `jp_logic`). Raw JSON with **all complete unedited decoded outputs**: [`v651_gb10_official6_dynamic_uma_dspark.json`](../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json).

| Arm (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, Warm Pass 2) | **6-Prompt Agg Decode** | **Peak Decode** | **True E2E (`sum tok / sum wall`)** | Acceptance | LRU Evictions (`ev`) | Free RAM / Swap |
|---|---:|---:|---:|---:|---:|---|
| **Arm 0: 2-bit H64-VQ AR Baseline (Static `80 GiB`, no drafter)** | `22.15 tok/s` | `23.13 tok/s` | `20.86 tok/s` | — | `ev = 0` (`78.69 GiB`) | `15.6 GiB` / **`0 KiB`** |
| **Arm 1 *(Negative Control)*: Static `80 GiB` + 2-bit SD DSpark (NO Dynamic RAM)** | `12.03 tok/s` | `19.06 tok/s` | `10.34 tok/s` | `49.3%` (`718/1455`) | **`ev = 7,055` (Thrashing!)** | `6.7 GiB` wasted / **`0 KiB`** |
| **Arm 2: `V6.5.1` Dynamic Elastic UMA + 2-bit SD DSpark (~~`100% Lossless`~~ `Strict Top-1 Acceptance against H64-VQ Target`, `p_min=0.55`)** | **`25.45 tok/s`** (`+14.9%` vs AR, **`+111.5%`** vs Arm 1!) | **`28.33 tok/s`** (`python_code`) | **`23.83 tok/s`** | `48.5%` (`742/1529`) | **`ev = 0`** (`13` grows → `82.13 GiB`) | `4.0 GiB` / **`0 KiB`** |
| **Arm 3: `V6.5.1` Dynamic Elastic UMA + 2-bit SD DSpark + Crossword `R689` (`top_k=5, margin=2.0, p_min=0.45`)** | **`25.86 tok/s`** (`+16.7%` vs AR) | **`29.82 tok/s`** (`math_proof`, `29.24` `python_code`) | **`23.97 tok/s`** | `47.5%` (`674/1418`) | **`ev = 0`** (`11` grows → `81.77 GiB`) | `4.4 GiB` / **`0 KiB`** |

> [!NOTE]
> **Transparent Terminology Correction (2026-12-12):** Earlier revisions labeled Arm 2 `"100% Lossless"`. Following an external audit, we struck through that claim rather than silently deleting it, because empirical outputs do **not** support `"100% Lossless"`: (1) the target weights are lossy `1.59–2.0 BPW` `H64-VQ` rather than unmodified 4-bit MXFP4, and (2) even compared against Arm 0 (`T=1` `H64-VQ` AR baseline), Arm 2 produced exact character-for-character identical text on **`2/6` prompts** (`math_proof`, `gsm8k_word`) and diverged on **`4/6` prompts** (`jp_arith`, `python_code`, `en_science`, `jp_logic`) due to `T>1` batched-verify vs. `T=1` floating-point reduction differences (including `en_science` `69t -> 116t`). The empirically accurate description is **Strict Top-1 Acceptance against the H64-VQ Target (no Crossword relaxation)**. (Raw JSON arm keys remain unedited for audit traceability.)

*Note on Negative Control (Arm 1 → Arm 2) & Capacity vs. Eviction-Policy Separation:* Under a static `80 GiB` cap, rejected draft tokens across 6 diverse prompts pushed the active expert working set from `78.69 GiB` to `82.13 GiB`, spilling just `2.13 GiB` over the `80 GiB` cap (limit dynamically grew to `82.67 GiB`) and causing `ev = 7,055` evictions while `6.7 GiB` of host RAM sat idle. Enabling the Dynamic Elastic UMA Pool eliminated **100% of evictions (`ev = 7,055 → 0`)** via 13 smooth automatic grows and **more than doubled 6-prompt throughput (`12.03 → 25.45 tok/s`, `+111.5%`)** with `4.0 GiB` free headroom and `Swap = 0 KiB`. **Causal Attribution Note (2026-12-12 Audit):** Because Arm 1 (`Static 80 GiB`, standard LRU) and Arm 2 (`Dynamic UMA`, grew to `82.13 GiB`, + Speculative-Aware 2-Bit CLOCK) differ in both resident capacity and eviction policy—and Arm 2 achieved `ev = 0` so 2-Bit CLOCK never had to evict during the unconstrained 6-prompt run—the `+111.5%` gain in Table 2 is driven primarily by **Dynamic Elastic Grow** crossing the `80 GiB` cliff automatically (without hard-coding `83 GiB`, which risks OOM on a `Swap = 0` desktop when another app launches). Separating the marginal effect of **Speculative-Aware 2-Bit CLOCK** under forced-eviction pressure against a fixed `83 GiB` / constrained-cap standard-LRU control remains a dedicated follow-up ablation (beyond our standalone GB10 unit test, which verified `16/16` hot AR survival under forced eviction).

> [!NOTE]
> **External Code Audit Hardening & Verification Notes (2026-12-12):**
> 1. **`R689` Grammar & Reasoning-Budget Guard Hardened ([`apply_crossword_relaxed_r689_v651.py`](../patches/gb10/apply_crossword_relaxed_r689_v651.py)):** An external audit caught that our initial `~~!grammar_first~~` guard could still bypass **post-sampling / lazy grammar** (`gsmpl->grmr != nullptr` when `grammar_first == false` in `common/sampling.cpp`, used for JSON schema and tool-calling) or reasoning budgets (`gsmpl->rbudget`). Hardened to **`gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first`** (automatically handling older `llama.cpp` without `rbudget`, upgrading legacy patches cleanly, and passing `--self-test` + dry-run verification against live `common/sampling.cpp`). *(Note: Our 6-prompt benchmark used neither grammar nor reasoning budget, so measured benchmark numbers are unaffected; rebuild `libllama-common` with the hardened patch before serving structured JSON/tool-call traffic.)*
> 2. **Self-Distillation Holdout Split Verified Prompt-Independent ([`dspark_data_r768.py:19,40-42`](../scripts/dspark_data_r768.py)):** Confirmed strictly **document/prompt-level disjoint** via `HOLDOUT_EVERY = 10` (`doc % 10 == 0` excluded completely from training: 2 held-out prompts out of 17, 15 train prompts; the 6 official eval prompts form a third completely disjoint set). Because 256 anchors drawn from 2 held-out prompts is a small internal validation split, live acceptance on the disjoint 6-prompt benchmark is our primary metric.
> 3. **Long-Context `4,508`-Token KV Rollback Root Cause Disclosed ([V6.1 Audit Addendum](versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md#32-v602-integrity-hardening-55-cold-start-regression-66-cross-precision-kv-rollback-matrix--real-filled-context-4k61k-needle-in-a-haystack)):** Fixed `eff_gate` in `kisn_v6_self_crossword.cpp` (`base_cos = 1.0` now enforces `0.9999`, never `0.98`) and traced the `0.99914557` drift to `llama-kv-cache-dsv4.cpp:698–718` (single-batch vs. multi-step `T=1` `seq_rm`). **V6.5.1 `llama-server` + DSpark is unaffected** because every speculative verify executes as a single batched `llama_decode` (`n_seq_tokens = K + 1 >= rollback`).

---

## 3. Humble, Apples-to-Apples Comparison vs. STBLarge (STBLabs)

We deeply respect **STBLarge** for its exceptional low-level systems engineering (sustained **`11.4 GiB/s`** whole-expert MXFP4 NVMe streaming on the 4 TB Founders Edition Samsung PM9E1 PCIe Gen5 x4 SSD, with adaptive prefetch calibration). Because our hardware and precision trade-offs are **different**, we present them side by side with full disclosure rather than claiming an apples-to-apples dominance:

| Dimension | **STBLarge (STBLabs)** *(Author-Reported)* | **KISNnoichigeki `V6.5.1`** *(Measured)* |
|---|---|---|
| **Approach** | Whole-expert NVMe streaming engine | Compressed on-memory H64-VQ + Self-Distilled DSpark + Dynamic Elastic UMA (`MADV_DONTNEED`) |
| **Hardware Tested** | 1× DGX Spark FE (**PCIe Gen5 x4** Samsung PM9E1, `11.4 GiB/s` sustained) | 1× DGX Spark / PGX (**PCIe Gen4 x4** 1 TB TLC NVMe) |
| **Weight Precision** | **Unmodified 4-bit MXFP4 (`510 GB` on SSD)** — higher exact fidelity! | **1.59–2.0 BPW H64-VQ (`~101 GB`)** — lossy compression traded for near-zero SSD traffic! *(Original MXFP4 exact token match previously audited in `v6_lossless_proof_ds41.json`: `jp_arith 98.0%`, `python_algo 71.0%`, `math_proof 57.0%`)* |
| **Reported Single-User Speed (`B=1`)** | `20.8 tok/s` avg / `29.8 tok/s` peak | **`25.45 tok/s` avg / `28.33` peak** (~~Lossless~~ Strict Top-1 vs H64-VQ DSpark) · **`25.86` avg / `29.82` peak** (Crossword `R689`) · `23.83–23.97` True E2E |
| **SSD Traffic (Warm)** | Active reading 50–85% of generation time | Nearly 0 B MoE reads (`ev = 0`; `0.1–8.5 MiB` Engram/metadata per prompt), **`Swap = 0 B`** |
| **Dynamic OS Memory Sharing** | Static/tuned for dedicated streaming | **Bonus: Live `MADV_DONTNEED` Grow/Shrink** (survives sudden `+2.89 GiB` external app allocation without restart) |

**Honest takeaway**: If you need **100% unmodified 4-bit MXFP4 exactness** on a single **Gen5 FE Spark**, STBLarge's streaming kernel is outstanding and preserves full original weights. If you have a **Gen4 Spark**, want **minimal SSD wear (`Swap = 0 B`, zero swap writeback)**, want **higher average throughput via speculative compute-skipping**, or want **live dynamic RAM elasticity** while sharing your Linux desktop with other apps, `KISNnoichigeki V6.5.1` explores a complementary algorithmic angle.

---

## 4. Verification Proof: Live 552B Anti-OOM Shrink & Unit Tests

### A. Standalone GB10 ARM64 Unit Test (`test_dynamic_elastic_lru_v651.cpp`)
Compiled with `g++ -O2 -DNDEBUG -Wall -Wextra -std=c++17` (zero warnings) on GB10 ARM64 Linux using `MADV_HUGEPAGE` and an intentionally unaligned non-page-multiple slot size (`2 MiB + 1234 B`), verifying all 6 invariants including 100% full-byte `memcmp` integrity of neighboring slots:
```text
[TEST_DYNAMIC_ELASTIC] Shrink RSS drop: 61.92 MiB / 64.04 MiB (96.7%) | os_page=4096 B
[PASS] All 6 KISN V6.5.1 Dynamic Elastic UMA Pool invariants passed (virtual_boot, dynamic_grow=2, madvise_shrink=32, adjacent_full_byte_intact, speculative_2bit_clock_survived=16/16, empty_and_oom_edge_safe)!
```

### B. Live 552B External Memory Pressure Proof (Zero Server Restart, `Swap = 0 KiB`)
Immediately after Arm 2 warmed `82.13 GiB` of 552B experts (`avail = 3.99 GiB`, `Swap = 0 KiB`), a competing process allocated and touched **`2.89 GiB`** of physical RAM, pushing `MemAvailable` down to **`1.10 GiB`** (below `reserve_low = 2.0 GiB`). Without restarting `llama-server`, we sent a live 552B query (`gsm8k_word`):
```text
[LIVE_SHRINK_PROOF] Before pressure: avail=3.99 GiB swap=0 KiB | Allocating 2.89 GiB external RAM...
[LIVE_SHRINK_PROOF] Under 2.89 GiB external pressure: avail=1.10 GiB swap=0 KiB -> sending live 552B request WITHOUT restarting server!
[KISN_V6.5.1_SHRINK] released=128 slots (new_limit=591, 5.02 GiB) | avail=2.02 GiB swap=0 KiB
[LIVE_SHRINK_PROOF] RESULT: survived=True correct_80=True shrink_events=1 swap=0KiB avail_after_req=2.02G avail_after_release=4.92G | dec=20.11 tok/s
```
- **0 bytes swapped to SSD**, **0 server restarts**, `+0.92 GiB` physical RAM immediately returned to Linux, and the 552B model answered `"Average speed = 180 km ÷ 2.25 h = 80 km/h."` at **`20.11 tok/s`**.

---

## 5. Honest Content Audit of All 6 Prompts (Arm 2 ~~Lossless~~ Strict Top-1 vs H64-VQ & Arm 3 Crossword `R689`)

Per our strict reporting policy, complete unedited answers are archived in [`v651_gb10_official6_dynamic_uma_dspark.json`](../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) and audited for factual quality separately from token match (Arm 2 vs. Arm 0 `T=1` AR character-for-character exact match: **`2/6`** — `math_proof` and `gsm8k_word` match verbatim; `4/6` diverge due to batch-vs-`T=1` numerical reduction variance):

| Prompt | Arm 2 (Dynamic ~~Lossless~~ Strict Top-1 vs H64-VQ, `p_min=0.55`) | Arm 3 (Dynamic Crossword `R689`, `p_min=0.45`) |
|---|---|---|
| `jp_arith` | **Correct** (`リンゴ7個、ミカン8個`, verified `120×7+80×8=1480`, `250t`, `27.73 tok/s`) | **Correct** (`リンゴ7個、ミカン8個`, concise `141t`, `25.26 tok/s`) |
| `python_code` | **Correct** (`6k±1` `is_prime` with `while i*i <= n`; explanation truncated at `256t` cap, `28.33 tok/s`) | **Correct & Complete** (`6k±1` `is_prime` + complete `O(√n)` complexity, finished in `250t`, `29.24 tok/s`) |
| `math_proof` | **Correct** (complete √2 contradiction proof, `256t`, `27.63 tok/s`) | **Correct** (rigorous `gcd(a,b)=1` proof; final concluding words hit `256t` cap, **`29.82 tok/s`**) |
| `gsm8k_word` | **Correct** (`180 / 2.25 = 80 km/h`, `32t`, `24.54 tok/s`) | **Correct** (`180 / 2.25 = 80 km/h`, `32t`, `26.76 tok/s`) |
| `en_science` | **Caveat (`116t`, `21.36 tok/s`)**: Core pressure/boiling physics correct, **but bullet 3 states `"roughly 70–75 °C near Fuji's summit"`** (physically ~87–88 °C at 3,776 m; 70 °C is Mt. Everest). Logged honestly as a 2-bit numeric precision slip. | **Correct** (`95t`, `19.92 tok/s`, 3 accurate bullets, no erroneous temperature figure) |
| `jp_logic` | **Incomplete at `256t` cap (`21.75 tok/s`)**: Same as Arm 0 AR baseline — DeepSeek-V4.1 drifts into Chinese under `</think>` and hits the `256`-token cap mid-case-analysis. | **Incomplete at `256t` cap (`22.94 tok/s`)**: Same `256`-token truncation and Chinese drift as AR baseline. |

*Note on `hit_eog` logging*: The benchmark script checked `stopped_eos || stopped_word` rather than `stop_type == "eos"`, so naturally terminated outputs below `max_tokens = 256` (`jp_arith 141t/250t`, `python_code 250t`, `gsm8k_word 32t`, `en_science 95t/116t`) recorded `hit_eog: false` in the raw script field even though they reached natural completion before the 256-token budget. All full decoded texts are preserved verbatim in the JSON for independent inspection.

---

## 6. Pure-MIT `V6.5.1` Files Included in This Repository

- **Dynamic Elastic UMA Pool (Bonus)**:
  - [`patches/gb10/kisn_v651_dynamic_elastic_pool.cuh`](../patches/gb10/kisn_v651_dynamic_elastic_pool.cuh)
  - [`patches/gb10/apply_dynamic_elastic_lru_v651.py`](../patches/gb10/apply_dynamic_elastic_lru_v651.py)
  - [`patches/gb10/test_dynamic_elastic_lru_v651.cpp`](../patches/gb10/test_dynamic_elastic_lru_v651.cpp)
- **Crossword Relaxed Acceptance (`R689`)**:
  - [`patches/gb10/apply_crossword_relaxed_r689_v651.py`](../patches/gb10/apply_crossword_relaxed_r689_v651.py)
- **7.5-Min 2-Bit Self-Distillation Pipeline (Scripts Only, Zero Weights)**:
  - [`scripts/dspark_v651_2bit_self_distill.py`](../scripts/dspark_v651_2bit_self_distill.py)
- **Dual DGX Spark Testbed (`alpha code — untested on 2× Sparks`) & Multi-Spark RFCs**:
  - [`scripts/kisn_twin_spark_testbed.py`](../scripts/kisn_twin_spark_testbed.py)
  - [`docs/DUAL_DGX_SPARK_TWIN_TESTBED.md`](DUAL_DGX_SPARK_TWIN_TESTBED.md)
- **Verified Raw Benchmark JSON**:
  - [`benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json`](../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json)
