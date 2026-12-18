# How 2.78T (1.56 TB) & 552B MoE Models Fit and Run Fast in 128–144 GiB

← [English README](../README.md) · 🇯🇵 **[日本語版 (HOW_IT_FITS_AND_RUNS_JA.md)](HOW_IT_FITS_AND_RUNS_JA.md)** · [DS41 552B Details](../ds41-trellis-v2/README.md) · [Kimi 2.78T Details](../kimi-k31-pro-gb10/README.md)

The most common question about **KISNnoichigeki** is simple:
> *Official 4-bit `DeepSeek-V4.1-Flash` (552B) is ~300+ GiB, and official 4-bit `Kimi-K3.1-Pro` (2.78T) is **1.56 TB**. How can they possibly fit and run at `16–67 tok/s` (DS41) and `8+ tok/s` (Kimi) on a single `128 GB` DGX Spark or one used `6× V100 + 2× RTX 3090` PC (`144 GiB` VRAM, zero InfiniBand)?*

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

```mermaid
flowchart LR
    EXP["1 MoE Expert (Kimi: 3,072 neurons)<br/>Official NVFP4: ~16.7 MiB"] -->|"Uniform 2-bit SQ2<br/>8.86 MiB"| U2["All 3,072 neurons @ 2-bit<br/>Outlier spikes crushed"]
    EXP -->|"V8MB Hybrid (Same 8.86 MiB slot,<br/>0 B extra VRAM)"| V8["Top 1,024 neurons @ 4-bit Nested Lloyd-Max<br/>Mid 1,136 neurons @ calibrated 2-bit<br/>Bottom 912 neurons @ 0-bit pruned"]
    EXP -->|"Full-SQ4 Overlay (NVMe/DRAM)<br/>16.73 MiB"| F4["All 3,072 neurons @ 4-bit<br/>Used ONLY on 5–8% KTR4 verify tokens"]
```

---

## 3. Pillar 2 — Deterministic `< 10 µs` C++ Product Automaton

Low-bit inference and speculative drafting fail catastrophically when token-level syntax/encoding states drift (corrupt UTF-8 bytes, echo loops, unclosed code brackets, or running expensive `T=16` speculation during low-acceptance free prose).

Instead of heavy Python regexes or GPU stalls, KISNnoichigeki runs a **zero-VRAM C++ Product Automaton** (`< 10 µs` state transition, `1.84 ms` full `T=16 × 163,840`-vocab logit masking) that tracks **five orthogonal finite-state / pushdown machines in lockstep**:

```mermaid
flowchart TB
    IN["Candidate Logits [V = 163,840] + Token Prefix"] --> PA
    subgraph PA["C++ Product Automaton (< 10 µs State Transition, 0 B GPU VRAM)"]
        direction LR
        M1["UTF-8 DFA<br/>RFC-3629 8-state<br/>(U+FFFD = 0)"]
        M2["Anti-Echo DFA<br/>Blocks prompt<br/>verbatim echoes"]
        M3["Cycle-Breaker<br/>Periodic / backtick /<br/>rolling 4-gram guard"]
        M4["Syntax-PDA<br/>Tracks code fences,<br/>brackets, quotes,<br/>digits (FACT_LOCK)"]
        M5["Adaptive Mode &<br/>KTR4 Policy<br/>PROSE vs CODE vs<br/>Direct-AR switch"]
    end
    PA --> OUT1["Hard Logit Mask<br/>(Illegal UTF-8 / loops blocked)"]
    PA --> OUT2["Dynamic KTR4 Thresholds<br/>(Strict on CODE & DIGITS,<br/>relaxed on PROSE)"]
    PA --> OUT3["Adaptive Routing / Spec Control<br/>(Auto-switch T=16 ↔ T=1 Direct-AR)"]
```

- **State-Dependent Precision**: `PROSE_BODY` uses a relaxed margin threshold (fast!), while `CODE_SYNTAX` and `FACT_LOCK` (`--ktr4-strict-digits` for `0-9`/`=`) automatically tighten the margin threshold so numbers, brackets, and identifiers get immediate 4-bit protection.
- **Extensible Boundaries**: Supports live policy updates (`update_policy()`) without restarting the server and a callback interface (`Ktr4AdapterCallback`) for external domain dictionaries or databases.

---

## 4. Pillar 3 — How `ECC-KTR4` Recovers Accuracy (Type-II HARQ)

Low-bit quantization does **not** corrupt every token equally. On `~92–95%` of tokens, the Top-1 logit is far ahead of Top-2 (`z1 - z2` is huge), so low-bit noise cannot change the argmax. **Errors concentrate in the `~5–8%` of tokens where Top-1 and Top-2 are close, or where prompt-side KV drift shifts the baseline.**

**`ECC-KTR4`** applies communication theory's **Type-II HARQ** directly to MoE decoding:

![How ECC-KTR4 Recovers Accuracy: Type-II HARQ Selective 4-Bit Error Correction](kisnnoichigeki_ecc_ktr4_harq_en.jpg)

### 4-1. The 4 Signals That Trigger Surgical 4-Bit Escalation
1. **Top-1 vs. Top-2 Logit Margin ($m = z_{(1)} - z_{(2)}$)**: Narrow margins trigger escalation; wide margins commit immediately with `0` extra I/O.
2. **Router-Weighted Low-Bit Exposure ($E_{\text{low}}(t) = \sum_{j=1}^{k} r_j \sigma(e_j)$)**: A `< 0.5 µs` 1-warp GPU kernel measures how much router weight landed on heavily quantized experts. If all selected experts are already high-bit (`>= 1.20b` on DS41, or `V8MB` on Kimi), escalation is skipped.
3. **2-Gram Flip Memory + Empirical Self-Demotion**: Whenever 4-bit verification flips Top-1 after bigram `(prev2, prev1)`, that 2-gram is recorded to tighten future checks — and automatically cools down if its empirical flip rate drops below `25%` (`flips * 4 < checks`), preventing verify-rate bloat in long sessions.
4. **Syntax / Digit Lock & Independent Drafter Disagreement**: `CODE_SYNTAX`, `--ktr4-strict-digits`, and `dspark_high_conf_disagree` catch high-confidence errors on strict syntactic/numeric tokens.

### 4-2. Controlled 2×2 Proof: Why BOTH Exact Prefill and Decode HARQ Matter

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

Why can a mixed desktop rig (**`6× Tesla V100 16GB` (`sm_70`, HBM2 `900 GB/s`) + `2× RTX 3090 24GB` (`sm_86`, GDDR6X `936 GB/s`, NVLink `NV4`) = `144 GiB` VRAM, `7.27 TB/s` aggregate**) beat multi-million-yen clusters?

Because **Dense Spine** and **Sparse MoE** have completely different parallelism laws:

```mermaid
flowchart TB
    subgraph RIG["Single Used PC: 6× Tesla V100 (16GB) + 2× RTX 3090 (24GB) = 144 GiB VRAM (Zero 100GbE)"]
        direction LR
        SP["Dense Spine (41.66 GiB, 93/93 layers)<br/>Cannot use EP (all tokens share weights)<br/>• Pipeline 3-GPU (3090↔3090 NV4 P2P + V100) + T=1 Fast-GEMV (1.44–1.70×)<br/>• Or Tensor Parallel (TP4) across 4× V100 PHB mesh (3.6 TB/s)"]
        MOE["Sparse MoE (92L × 896 experts)<br/>Expert Parallel (EP) across 7–8 GPUs<br/>• Each GPU owns 1/N experts (weighted by free VRAM)<br/>• Only 1–2 experts/GPU/layer at T=1 → ~20 ms total for 92 layers!"]
        SP -->|"Tiny latent x_lat [T, 3584] + Top-K IDs"| MOE
        MOE -->|"Parallel pinned D2H → exact FP64 sum"| SP
    end
    subgraph TIERS["3-Tier Memory Hierarchy (Local NVMe RAID, Zero Network)"]
        T1["Tier 1: GPU VRAM (83–107 GiB, 7.27 TB/s) — Hot Experts (KTR3 / V8MB)"]
        T2["Tier 2: Host DRAM (128 GB) — Warm SQ2 + Full-SQ4 Staging (76.2% hit)"]
        T3["Tier 3: Local NVMe RAID — Cold Tail + 4-Bit Exact Pack (6 GB/s io_uring)"]
        T1 <--> T2 <--> T3
    end
    RIG <--> TIERS
```

1. **MoE → Expert Parallel (`EP`)**: Distributing experts across all GPUs weighted by free VRAM (`24GB` 3090s hold more slots than `16GB` V100s) requires **zero inter-GPU weight copies**. On Kimi `T=1, K=16`, all 92 MoE layers finish in **`~22 ms`** (`45 tok/s` MoE-only equivalent!). On DS41, all `106.97 GiB` of `KTR3` sits 100% Zero-SSD in VRAM for **`30–67.4 tok/s`**!
2. **Dense Spine → Pipeline + `Fast-GEMV` (or `TP`)**: Profiling revealed that at `T=1`, the `41.66 GiB` Spine consumed **`77.7%`** of step time (`91.67 / 118.02 ms`). Replacing non-coalesced `T=1` kernels with `KIMI_V7_SPINE_FAST_GEMV=1` (2-row/warp `float4` activation sharing + 128B coalesced NVFP4 + 256B coalesced MXFP8 + deterministic Split-K, `34/34` Gate-1 PASS `cos=1.00000000`, `bit_diffs=0`) accelerated Spine kernels by **`1.44–1.70×`** on both `RTX 3090` and `V100`, pushing live `Full k=16` chat to **`8.15–8.85 tok/s`**.
3. **Future Blueprint (`10GbE` Loosely-Coupled Cluster — Untested On-Site)**: The exact same Near-Memory MoE principle extends to leftover office PCs over ordinary `10GbE` LAN: pin expert shards in each PC's local VRAM/DRAM and ship only **`10–14 KiB`/tok FP16 activation vectors** (`~1,000×` smaller than `9–18 MiB` weights; `~33.8 ms/round` single-hop wire baseline for Kimi `92L × T=16`, scaling with per-layer worker fanout).

---

## Further Reading
- 🇯🇵 [日本語版: なぜこの容量で速く・高精度に動くのか (HOW_IT_FITS_AND_RUNS_JA.md)](HOW_IT_FITS_AND_RUNS_JA.md)
- 📘 [Full Source-Code & Gate-1 Walkthrough (JA, KTR4_ARCHITECTURE_JA.md)](KTR4_ARCHITECTURE_JA.md)
- 🖥️ [Standalone V100+3090 Kimi 2.78T Step-by-Step Guide (JA)](KIMI_K31_PRO_ON_V100_3090_PC_GUIDE_JA.md)
- 📊 [Kimi 2.78T 5-Layer Compression PowerPoint (12 Slides, JA)](Kimi_K31_Pro_2.78T_Compression_Architecture_JA.pptx)
