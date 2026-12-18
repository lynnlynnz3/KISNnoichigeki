# How 2.78T (1.56 TB) & 552B MoE Models Fit and Run Fast in 128–144 GiB

[🇯🇵 日本語 (Japanese)](HOW_IT_FITS_AND_RUNS_JA.md) · ← [English Home](../README.md) · 📊 [Benchmarks & Methodology](BENCHMARKS_AND_METHODOLOGY_EN.md) · [`ds41-trellis-v2` (DeepSeek 552B)](../ds41-trellis-v2/README.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](../kimi-k31-pro-gb10/README.md)

The most common question about **KISNnoichigeki** is simple:
> *Official 4-bit `DeepSeek-V4.1-Flash` (552B) is ~300+ GiB, and official 4-bit `Kimi-K3.1-Pro` (2.78T) is **1.56 TB**. How can they possibly fit and run at `16–67 tok/s` (DS41) and **`~5+ tok/s` (`ECC-KTR4` ON) / `10–11 tok/s` (`ECC-KTR4` OFF)** (Kimi) on a single `128 GB` DGX Spark or an around `$5,000` used-parts PC (`6× V100 16GB` via **OCuLink** + `2× RTX 3090 24GB` = `144 GiB` VRAM)?*

The answer is **not one trick**, but **four orthogonal mechanisms** working together:
1. **Neuron-level compression & non-uniform bit allocation** (`KTR3` & `V8MB`)
2. **Deterministic `< 10 µs` Product Automaton** (syntax, safety, anti-loop, and adaptive mode control)
3. **ECC-KTR4 (Type-II HARQ selective 4-bit error correction)** to recover accuracy without paying 4-bit bandwidth on every token
4. **Workload-matched heterogeneous parallelism** (Dense Spine parallelism × Sparse MoE Expert Parallel × 3-tier memory)

![How 2.78T (1.56 TB) & 552B MoE Models Fit and Run Fast in 128–144 GiB](kisnnoichigeki_how_it_fits_en.jpg)

> **Honest Scope Disclosure**: `KTR4` is an **adaptive mixed-precision** inference system, not a mathematical bitwise lossless guarantee. All performance and accuracy numbers below come directly from unedited raw benchmark logs in this repository.

---

## 1. The Memory Budget Math: Where Do 1.56 TB and 300+ GiB Go?

A sparse MoE model splits into two completely different halves:
- **Dense Spine (Attention + LayerNorm + Router + Shared Experts)**: Touched on **every single token**. Must be 100% GPU-resident.
- **Sparse MoE Experts**: **95%+ of total bytes**, yet only a tiny slice (`top_k = 6/384` for DS41, `top_k = 16/896` for Kimi) fires on any given token — and routing frequencies follow a steep **Zipfian power law** (the hottest `~8–15%` of experts handle `>99%` of real-world token traffic!).

| Model | Official 4-Bit Footprint | KISN Resident Footprint | How It Fits |
|---|---:|---:|---|
| **`DeepSeek-V4.1-Flash` (552B)** | `~300+ GiB` | **`97.44 GiB`** (`1× DGX Spark`)<br/>**`106.97 GiB`** (`6× V100 + 2× 3090`) | **All `384/384` experts resident** (`0` pruning, `0.000 GB` MoE SSD reads) via `KTR3` mixed `1.0–3.0 bit` Trellis; Official 4-bit MXFP4 sits on local NVMe / Host DRAM and is read **only on the `5–8%` uncertain tokens**. |
| **`Kimi-K3.1-Pro` (2.78T)** | **`1,560 GiB` (1.56 TB)** | **`41.66 GiB`** Spine (`93/93` layers) + **`83.38 GiB`** Hot MoE VRAM (`9,631` experts) + Host DRAM Tier-2 + Local NVMe RAID | **3-tier Zipfian residency**: `93/93` `balanced` Spine pinned in VRAM; `6,624` hottest experts stored in **`V8MB`** (4-bit Top-1,024 neurons + 2-bit mid neurons inside the exact same `8.86 MiB` slot!); warm experts in Host DRAM; cold tail & Full-SQ4 4-bit overlay on local NVMe RAID. |

---

## 2. Pillar 1 — Neuron Functions & Non-Uniform Bit Allocation (`KTR3` & `V8MB`)

Why does naive uniform 2-bit quantization collapse on math and code, while `KTR3` and `V8MB` hold together?

### 2-1. Why SwiGLU / SiTU-GLU Neurons Are Wildly Unequal
Inside every MoE expert, each hidden neuron $i$ contributes a nonlinear gated rank-1 update:

$$y_i(x) = d_i \cdot \mathrm{act}\!\left(g_i^\top x\right)\!\left(u_i^\top x\right)$$

Across real calibration activations, neuron output energy $\|y_i(x)\|_2$ is **not uniform** — a small subset of outlier neurons carries the bulk of the output norm, while the bottom ~30% contribute near-zero energy on most inputs.

- **Naive uniform 2-bit** wastes half its bits encoding near-zero tail neurons while crushing the outlier spikes that control code brackets, numbers, and factual recall.
- **`Kimi V8MB` (Candidate-D — `0 B` extra VRAM)**: Re-allocates the exact same `8.865 MiB` VRAM slot (`9,293,056 B <= 9,295,872 B`) across the `3,072` neurons per expert by calibrated activation importance:
  - **Top `1,024` neurons (`33.3%`)**: **4-bit Nested Lloyd-Max** (high precision where SwiGLU spikes live)
  - **Mid `1,136` neurons (`37.0%`)**: **Activation-calibrated 2-bit**
  - **Bottom `912` neurons (`29.7%`)**: **0-bit pruned** (near-zero energy neurons dropped to pay for the 4-bit top tier at **zero extra VRAM**)
- **`DS41 KTR3` (`97.44 GiB` / `106.97 GiB`, zero neuron pruning)**: Uses unified `v=2` **Bitshift Trellis (`L=10, G=256`, Warp-SOA + FWHT rotation)** allocating **`1.00b` to `3.00b`** per 256-neuron block based on routing frequency and sensitivity (`2.195 bpw` routing-weighted / `1.477 bpw` unweighted) — keeping **all `384/384` experts and `9/9` neuron blocks** 100% resident in `128 GB` UMA (`Swap = 0 B`).

![Pillar 1: Neuron Functions & Non-Uniform Bit Allocation (Kimi V8MB vs DS41 KTR3)](kisnnoichigeki_kimi_v8mb_compression_en.jpg)

---

## 3. Pillar 2 — Deterministic `< 10 µs` C++ Product Automaton

Low-bit inference and speculative drafting fail catastrophically when token-level syntax/encoding states drift (corrupt UTF-8 bytes, echo loops, unclosed code brackets, or running expensive `T=16` speculation during low-acceptance free prose).

Instead of heavy Python regexes or GPU stalls, KISNnoichigeki runs a **zero-VRAM C++ Product Automaton** (`< 10 µs` state transition, `1.84 ms` full `T=16 × 163,840`-vocab logit masking) that tracks **five orthogonal finite-state / pushdown machines in lockstep**:

![Pillar 2: Deterministic < 10 us C++ Product Automaton](kisnnoichigeki_product_automaton_en.jpg)

- **State-Dependent Precision**: `PROSE_BODY` uses a relaxed margin threshold (fast!), while `CODE_SYNTAX` and `FACT_LOCK` (`--ktr4-strict-digits` for `0-9`/`=`) automatically tighten the margin threshold so numbers, brackets, and identifiers get immediate 4-bit protection.
- **Extensible Boundaries**: Supports live policy updates (`update_policy()`) without restarting the server and a callback interface (`Ktr4AdapterCallback`) for external domain dictionaries or databases.

---

## 4. Pillar 3 — How `ECC-KTR4` Recovers Accuracy (Type-II HARQ)

Low-bit quantization does **not** corrupt every token equally. On `~92–95%` of tokens, the Top-1 logit is far ahead of Top-2 (`z1 - z2` is huge), so low-bit noise cannot change the argmax. **Errors concentrate in the `~5–8%` of tokens where Top-1 and Top-2 are close, or where prompt-side KV drift shifts the baseline.**

**`ECC-KTR4`** applies communication theory's **Type-II HARQ** directly to MoE decoding:

![How ECC-KTR4 Recovers Accuracy: Type-II HARQ Selective 4-Bit Error Correction](kisnnoichigeki_ecc_ktr4_harq_en.jpg)

### 4-1. Why Dynamic Compensation Beats Static Quantization & Expert Truncation

Most consumer-hardware MoE setups rely purely on **static compression** — crushing every layer uniformly to 1.5–2 bit or permanently pruning/dropping rare experts (`max_cold=0` forever). Static truncation hits a hard wall: once a rare domain expert or outlier precision bit is discarded, **proper nouns, historical years, physical units, and code syntax are permanently degraded and cannot be recovered by prompting.**

**KISNnoichigeki replaces static truncation with runtime dynamic compensation (`ECC-KTR4`)**:
1. **Zero Permanent Knowledge Deletion**: The full 4-bit reference weights (and cold domain experts) stay intact in local Host DRAM / NVMe RAID — nothing is permanently thrown away.
2. **Pay Precision Bandwidth Only Where Entropy Lives (`~5–10%` of tokens)**: `~90–95%` of confident prose runs at full VRAM speed, while uncertain tokens (narrow logit margin, digits/years/units, rare proper nouns, code brackets) dynamically pull full 4-bit precision (and missing domain experts) on demand for that exact token only.
3. **Context-Adaptive & Live-Tunable Without Re-Encoding**: Precision tightens automatically inside `CODE_SYNTAX`, `FACT_LOCK` (`--ktr4-strict-digits`), or after a 2-gram flip, and thresholds can be adjusted live (`update_policy()`) without ever re-quantizing terabytes of weights.

### 4-2. The 4 Signals That Trigger Surgical 4-Bit Escalation
1. **Top-1 vs. Top-2 Logit Margin ($m = z_{(1)} - z_{(2)}$)**: Narrow margins trigger escalation; wide margins commit immediately with `0` extra I/O.
2. **Router-Weighted Low-Bit Exposure ($E_{\text{low}}(t) = \sum_{j=1}^{k} r_j \sigma(e_j)$)**: A `< 0.5 µs` 1-warp GPU kernel measures how much router weight landed on heavily quantized experts. If all selected experts are already high-bit (`>= 1.20b` on DS41, or `V8MB` on Kimi), escalation is skipped.
3. **2-Gram Flip Memory + Empirical Self-Demotion**: Whenever 4-bit verification flips Top-1 after bigram `(prev2, prev1)`, that 2-gram is recorded to tighten future checks — and automatically cools down if its empirical flip rate drops below `25%` (`flips * 4 < checks`), preventing verify-rate bloat in long sessions.
4. **Syntax / Digit Lock & Independent Drafter Disagreement**: `CODE_SYNTAX`, `--ktr4-strict-digits`, and `dspark_high_conf_disagree` catch high-confidence errors on strict syntactic/numeric tokens.

### 4-3. Controlled 2×2 Proof: Why BOTH Exact Prefill and Decode HARQ Matter

![Controlled Verification: 2x2 ECC-KTR4 Ablation (DS41 552B) & Spine T=1 Fast-GEMV (Kimi 2.78T)](kisnnoichigeki_ablation_and_fastgemv_en.jpg)

On **`DeepSeek-V4.1-Flash` (552B)** running on a single **`1× DGX Spark` (`Swap = 0 B`, `T = 0`)**, isolating Exact Prefill vs. Decode Selective Verification across all 48 multi-domain probes (vs. Official 4-bit MXFP4 reference) and 5 known `KTR3` error queries proves their exact roles:

| Arm | Exact Prefill | Decode Selective 4-Bit | `probes48` Top-1 | Mean KL (`nats`) | Degradation (`KTR3 exact → wrong`) | Decode Speed | Error Suite |
|---|---|---|---:|---:|---:|---:|---:|
| **Arm A (`KTR3` only)** | OFF | OFF | `38/48` (`79.2%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` |
| **Arm B (Prefill Only)** | **ON** | OFF | `45/48` (`93.8%`) | `0.0272` (`11.3×` ↓) | `1/38` (`code_01`) | **`19.06 tok/s`** | `4/5` |
| **Arm C (Decode Only)** | OFF | **ON** | `39/48` (`81.2%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` |
| **Arm D (Full `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`0.0178` (`17.3×` ↓)** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** |

- **Exact Prefill** removes prompt-side KV cache quantization drift (`11.3×` KL reduction at `96.9%` of KTR3 speed).
- **Decode HARQ** heals the remaining `1/38` regression to **`0/38 (0.0%)` degradation**, cuts WikiText-2 PPL by **`-27.1%`** (`6.16 → 4.49`, decode-only 1-tok AR), and repairs multi-token errors (historical dates, CUDA intrinsics, derivatives, SQL) while keeping **`16.4–17.5 tok/s`** on Japanese chat (`15.64` across the adversarial 8-query suite) and `30/30` correct on completed standard benchmarks (`GSM8K 19/20 [20/20 math]`, `LiveCodeBench 6/6`, `AIME 2024 4/5`).
- **Honest Kimi (2.78T) status**: Rank-windowed `lowbit` Full-SQ4 + `V8MB` + Strict Digits cut verify latency **`3.05×`** (`6,119 → 2,008 ms`) and recovered Official 15Q non-code to **`11/11 (100%)`**, while executable Python under low-bit MoE remains an active engineering target (`1/9–2/9`).

---

## 5. Pillar 4 — Workload-Matched Heterogeneous Parallelism (Zero InfiniBand)

Why can an around `$5,000` mixed desktop rig (**`6× Tesla V100 16GB` connected via OCuLink** [`sm_70`, HBM2 `900 GB/s`] + **`2× RTX 3090 24GB`** [`sm_86`, GDDR6X `936 GB/s`, NVLink `NV4`] = **`144 GiB` VRAM, `7.27 TB/s` aggregate**) run 2.78T models interactively?

Because **Dense Spine** and **Sparse MoE** have completely different parallelism laws:

![Pillar 4: Heterogeneous Parallelism (Spine x MoE EP), 3-Tier Memory & 10GbE Blueprint](kisnnoichigeki_memory_and_cluster_en.jpg)

1. **MoE → Expert Parallel (`EP`)**: Distributing experts across all GPUs weighted by free VRAM (`24GB` 3090s hold more slots than `16GB` V100s) requires **zero inter-GPU weight copies**. On Kimi `T=1, K=16`, all 92 MoE layers finish in **`~22 ms`** (`45 tok/s` MoE-only equivalent!). On DS41, all `106.97 GiB` of `KTR3` sits 100% Zero-SSD in VRAM for **`30–67.4 tok/s`**!
2. **Dense Spine → Pipeline / `SPINE-TP4` + `T=1` `Fast-GEMV`**: Profiling revealed that at `T=1`, the `41.66 GiB` Spine consumed **`77.7%`** of step time (`91.67 / 118.02 ms`). Replacing non-coalesced `T=1` kernels with `KIMI_V7_SPINE_FAST_GEMV=1` (2-row/warp `float4` activation sharing + 128B coalesced NVFP4 + 256B coalesced MXFP8 + deterministic Split-K, `34/34` Gate-1 PASS `cos=1.00000000`, `bit_diffs=0`) pushed `pipeline_3gpu` to **`8.15–8.85 tok/s`**, and combining `T=1` `Fast-GEMV` + exact `FP32` AllReduce with **`SPINE-TP4`** (`4× V100` PHB 12/12 P2P Tensor Parallel) × **`8-GPU MoE EP`** broke the `10 tok/s` barrier at **`11.0–11.2 tok/s`** (`Full k=16`, `min 88.6 ms/tok`; **`13.1 tok/s`** at `k=8`)!
3. **Future Blueprint (`10GbE` Loosely-Coupled Cluster — Untested On-Site)**: The exact same Near-Memory MoE principle extends to leftover office PCs over ordinary `10GbE` LAN: pin expert shards in each PC's local VRAM/DRAM and ship only **`10–14 KiB`/tok FP16 activation vectors** (`~1,000×` smaller than `9–18 MiB` weights; `~33.8 ms/round` single-hop wire baseline for Kimi `92L × T=16`, scaling with per-layer worker fanout).

### 5-1. Projected Performance on Original DGX Systems (`DGX-1` / `DGX-2` / `DGX A100`)

> **Honest Note**: The table below is a **hardware bandwidth, VRAM, and interconnect projection** grounded in our measured `~$5,000` OCuLink `6× V100 + 2× RTX 3090` (`7.27 TB/s`) silicon numbers — we have **not** benchmarked a physical DGX-1, DGX-2, or DGX A100 on-site.

Because single-token MoE decoding is dominated by **HBM/VRAM bandwidth**, **inter-GPU collective latency (AllReduce / EP gather)**, and **VRAM + Host RAM residency**, original NVIDIA DGX systems match or exceed our OCuLink desktop rig:

| System | VRAM / Host RAM / Interconnect | Aggregate VRAM BW | Projected `DeepSeek-V4.1` (552B `ECC-KTR4`) | Projected `Kimi-K3.1-Pro` (2.78T `ECC-KTR4` / `SPINE-TP4`) |
|---|---|---:|---|---|
| **Measured Testbed (`~$5,000` PC)**<br/>`6× V100 16GB (OCuLink) + 2× 3090` | `144 GiB` VRAM / `128 GB` RAM<br/>OCuLink `PCIe Gen3 x4` (`~3.2 GB/s`) + PHB | `7.27 TB/s` | **Measured `KTR3` All-in-One**: `29.7–67.4 tok/s` (`0 B` SSD) | **Measured**: `11.0–11.2 tok/s` (`SPINE-TP4`), `~5.5–6.5` / `3.4–5.2 tok/s` (`ECC-KTR4`) |
| **Original `DGX-1` (32GB)** *(Projection)*<br/>`8× Tesla V100-SXM2 32GB` | **`256 GiB`** VRAM / **`512 GB`** RAM<br/>**NVLink 2.0** (`300 GB/s/GPU`, 10×–40× OCuLink) | `7.20 TB/s` | **Equal or faster**: `107 GiB` KTR3 + Spine + DSpark + Vision + huge Exact-4bit MXFP4 hot cache fit cleanly (`~110 GiB` VRAM + `512 GB` RAM headroom) | **Meaningfully faster**: NVLink cuts TP AllReduce (`~8–11 ms → ~1–2 ms`), `~200 GiB` VRAM MoE + `512 GB` RAM absorbs almost all Full-SQ4 HARQ SSD reads |
| **Original `DGX-1` (16GB)** *(Projection)*<br/>`8× Tesla V100-SXM2 16GB` | `128 GiB` VRAM / **`512 GB`** RAM<br/>**NVLink 2.0** (`300 GB/s/GPU`) | `7.20 TB/s` | **Comparable (Pure AR)**: set `LLAMA_TRELLIS_CACHE_GB=96–100` so `512 GB` RAM absorbs Engram + Exact-4bit MXFP4 + tiny tail | **Equal or faster**: `42.5 GiB` Spine + `~78 GiB` VRAM MoE + `512 GB` RAM fit cleanly; NVLink accelerates TP AllReduce |
| **Original `DGX-2`** *(Projection)*<br/>`16× Tesla V100-SXM2 32GB` | **`512 GiB`** VRAM / **`1.5 TB`** RAM<br/>**NVSwitch** | `14.4 TB/s` | **100% Full 4-Bit MXFP4 in VRAM** (no KTR3 needed) | **~100% `V8MB` (`~318 GiB`) + Spine (`42.5 GiB`) resident in VRAM** (`0 B` SSD, `0 B` PCIe; **`~1.5–2×+`** faster) |
| **`DGX A100` (80GB)** *(Projection)*<br/>`8× A100-SXM4 80GB` | **`640 GiB`** VRAM / **`1–2 TB`** RAM<br/>**NVSwitch** + native `BF16` | **`16.0 TB/s`** | **100% Full 4-Bit MXFP4 in VRAM** (`2.2×` BW) | **`2.2×` HBM2e bandwidth + NVSwitch** (`~2–3×` faster expected) |

---

## Related English Pages
- [Repository Home (English)](../README.md)
- [Benchmark Methodology & Verified Results](BENCHMARKS_AND_METHODOLOGY_EN.md)
- [`ds41-trellis-v2` — DeepSeek-V4.1-Flash (552B) Benchmarks & Quickstart](../ds41-trellis-v2/README.md)
- [`kimi-k31-pro-gb10` — Kimi-K3.1-Pro (2.78T) Benchmarks, 33Q Audit & Quickstart](../kimi-k31-pro-gb10/README.md)
- [V6 Series — Lossless Greedy Certification, Apple Silicon Metal & LingSante 560B](V6_SERIES.md)

*(Japanese documentation tree: [`HOW_IT_FITS_AND_RUNS_JA.md`](HOW_IT_FITS_AND_RUNS_JA.md) · [`README_JA.md`](../README_JA.md))*
