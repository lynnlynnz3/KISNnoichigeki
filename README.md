# KISNnoichigeki

🇯🇵 **[日本語解説ガイド (README_JA.md)](README_JA.md)** · **[日本語アーキテクチャ図解 (KTR4_ARCHITECTURE_JA.md)](docs/KTR4_ARCHITECTURE_JA.md)** · [`ds41-trellis-v2` (DeepSeek-V4.1 552B)](ds41-trellis-v2/README.md) · [`kimi-k31-pro-gb10` (Kimi-K3.1-Pro 2.78T)](kimi-k31-pro-gb10/README.md)

Open-source MIT CUDA kernels, `llama.cpp` runtime integrations, Product-Automaton controllers, and inference kits for running frontier sparse MoE models (**`DeepSeek-V4.1-Flash-1214` 552B** & **`Kimi-K3.1-Pro` 2.78T**) with **`KTR4` (`ECC-KTR4` — Adaptive Mixed-Precision MoE with Type-II HARQ Selective Re-Verification)** across single workstations, standalone multi-GPU PCs, and loosely-coupled heterogeneous clusters. Pure code and auditable benchmark logs only; zero model weights are redistributed.

---

## Architecture Vision & 4 Primary Deployment Targets

`KTR4` (**ECC-KTR4**: Type-II HARQ Margin-Locked Dynamic-Overlay MoE) pairs ultra-low-bit resident execution with a `< 10 µs` deterministic **Product Automaton** that unifies drafter control, MoE routing, dynamic error-check thresholds (`update_policy()`), and extensible specialist dictionary / DB / EHR adapters (`Ktr4AdapterCallback`).

### Vision: Loosely-Coupled Heterogeneous PC Clusters (`10GbE`, Architecture Blueprint — Untested On-Site)
- **Target**: Asymmetric leftover lab/office PCs (e.g., `32×` commodity `8 GB GPU + 32 GB DRAM` workstations = `256 GB` VRAM + `1 TB` DRAM, or mixed GPUs on ordinary `10GbE` LAN — zero NVLink / InfiniBand required).
- **Near-Memory MoE RPC (Ship Activations, Not Weights)**: Instead of pulling `9–18 MiB` expert weights across `10GbE` (`1.25 GB/s`), each worker pins its assigned MoE shard (`KTR3`/`SQ2` + `Exact 4-bit` local overlay) in local VRAM/DRAM and receives only the tiny FP16 activation vector (`10 KiB`/tok for DS41, `14 KiB`/tok for Kimi — **`~1,000×` smaller than weights**), returning the partial MoE sum (`~33.8 ms/round` single-hop wire baseline for `92L × T=16` on `10GbE`, scaling with per-layer worker fanout).
- **Asymmetric Role Assignment**: Stronger nodes host Spine + hot experts; commodity nodes host warm/cold shards and KTR4 verification shards, invoked only on the small fraction of uncertain tokens/rounds selected by the Product Automaton.

### 4 Primary Supported Hardware × Model Configurations

| # | Platform | Target Model | Architecture & Memory Tiering | Turnkey Scripts | Status |
|---|---|---|---|---|---|
| **1** | **Single `1× DGX Spark`** (`128 GB` UMA, Local NVMe) | **`DeepSeek-V4.1-Flash-1214` (552B)** | `KTR4` Adaptive Mixed-Precision (`97.44 GiB` KTR3 + local NVMe Exact 4-bit MXFP4 Overlay) / `KTR3` Zero-SSD (`Swap = 0 B`) | [`ds41-trellis-v2/install_ktr4_dgx_spark.sh`](ds41-trellis-v2/install_ktr4_dgx_spark.sh) · [`run_server_dgx_spark.sh`](ds41-trellis-v2/scripts/run_server_dgx_spark.sh) | **Verified on silicon** (`KTR4` `15.64` AR / `35.93` Vision JSON; `probes48` `47/48` KL `0.0178`; WikiText-2 PPL `4.49`; GSM8K `19/20` [`20/20` exact], LCB `6/6`, AIME24 `4/5`) |
| **2** | **Dual `2× 4TB DGX Spark`** (`256 GB` UMA, `200GbE` QSFP) | **`Kimi-K3.1-Pro` (2.78T)** | `KTR4` Automaton HARQ (`41.66 GiB` Spine + `~160 GiB` combined UMA SQ2/DRAM + `4 TB` NVMe backing, whisper-quiet `~90W`) | [`kimi-k31-pro-gb10/install_kimi_ktr4_dgx_spark.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_dgx_spark.sh) · [`run_kimi_ktr4_dual_dgx_spark.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_dual_dgx_spark.sh) | Turnkey `ROLE=backing\|compute` ready (builds `kimi_v7_rdma_server`; untested on 2× Sparks) |
| **3** | **`V100×N + RTX 3090×N` Standalone PC** (`sm_70;sm_86`, Zero `100GbE`) | **`DeepSeek-V4.1-Flash-1214` (552B)** | `KTR4` / `KTR3` (`106.97 GiB` 100% Zero-SSD EP + Host-DRAM Engram + `32 GiB` Host-DRAM Exact-4bit Overlay): `6× V100 16GB + 2× 3090` (`144 GiB`) & `4× V100 32GB + 2× 3090` (`176 GiB`) | [`ds41-trellis-v2/install_ktr4_v100_32g_3090.sh`](ds41-trellis-v2/install_ktr4_v100_32g_3090.sh) · [`run_server_ktr4_4xv100_32g_2x3090.sh`](ds41-trellis-v2/scripts/run_server_ktr4_4xv100_32g_2x3090.sh) | **Build & Gate-1 verified on real `sm_70;sm_86` silicon** (`12/12` KTR4 + `6/6` Auto-Bypass + all GPU Gate-1 PASS; `KTR3` `67.44` peak) |
| **4** | **`V100×N + RTX 3090×N` Standalone PC** (`sm_70;sm_86`, Local NVMe RAID, Zero `100GbE`) | **`Kimi-K3.1-Pro` (2.78T)** | `KTR4` Automaton HARQ + **C++ `pipeline_3gpu` 93L `c_loop`** + **GPU Online-Softmax GQA (`15.4×`)** + **Automaton Dynamic Direct-AR** (`balanced` `93/93` Spine + 7-GPU EP MoE `9,631` VRAM + `10,000` DRAM Tier-2 + local NVMe RAID): **`6× V100 16GB + 2× 3090` (`144 GiB`)**, `8× V100 16GB + 2× 3090` (`176 GiB`), `4× V100 32GB + 2× 3090` (`176 GiB`) | [`kimi-k31-pro-gb10/install_kimi_ktr4_4xv100_32g_2x3090.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_4xv100_32g_2x3090.sh) · [`run_kimi_ktr4_6xv100_16g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_6xv100_16g_2x3090.sh) · [`run_kimi_ktr4_8xv100_16g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_8xv100_16g_2x3090.sh) · [`run_kimi_ktr4_4xv100_32g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_4xv100_32g_2x3090.sh) | **Verified live on real `6× V100 + 2× 3090` silicon** (`c_loop=true`, `93/93` Spine, `100%` SQ2 hit, **full `k=16` uniform + GPU GQA + Auto-AR**: **`5.09 / 5.18 tok/s`** decode / **`19.5–20.7s`** E2E [`2.59s` prefix-cached prefill, `54s` 4-turn dialogue]; max-speed `k=8` `5.66–7.20 tok/s`; `10/10` + `12/12` + `2/2` + GPU GQA/P2P Gate-1 PASS) |

---

## Current Release: `KTR4` (`ECC-KTR4` — Adaptive Mixed-Precision MoE with Selective HARQ Re-Verification) for `DS41` (552B) & `Kimi` (2.78T)

Both flagship `KTR4` engines now live directly under `KISNnoichigeki/`:
- **DeepSeek-V4.1-Flash-1214 (552B) `KTR4` / `KTR3` / `KTR2`**: **[`ds41-trellis-v2/`](ds41-trellis-v2/README.md)** *(standalone mirror: [`lynnlynnz3/ds41-trellis-v2`](https://github.com/lynnlynnz3/ds41-trellis-v2))*
- **Kimi-K3.1-Pro (2.78T) `KTR4` / `V7`**: **[`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md)**

```text
KISNnoichigeki/
├── ds41-trellis-v2/        # DeepSeek-V4.1-Flash-1214 (552B) KTR4 / KTR3 / KTR2
├── kimi-k31-pro-gb10/      # Kimi-K3.1-Pro (2.78T) KTR4 / V7 Automaton HARQ
├── benchmarks/             # V6 / V5 / V4 / Multi-V100 / SM121 benchmarks & kits
├── docs/                   # Architecture deep-dives, V6 Series, LingSante 560B guides
├── patches/                # V6.x GB10 / Multi-GPU / Multimodel C++/CUDA patches
├── scripts/                # V6.x self-distillation, telemetry UI, Dual Spark testbed
└── paper/                  # Technical papers (V1–V4)
```

### Verified `KTR4` Real-Silicon Benchmarks (`T = 0`, `Swap = 0 B`)

| Model & Platform | Verification Contract & Mode | Baseline (No KTR4) | **`KTR4` (`ECC-KTR4`)** | Telemetry, Parity & Honest Output Notes | Raw Auditable Log |
|---|---|---:|---:|---|---|
| **`DeepSeek-V4.1` (552B)** — **`1× DGX Spark` Local Internal NVMe** | **Selective Exact-4bit MXFP4 Overlay** (`trellis=98.0G + exact=3.5G`, Pure AR, `4.5 MiB io_uring`, T=1 `72×` reduced atomics) | `19.59 tok/s` *(5/5 error queries fail)* | **`15.64 tok/s`** *(JA `17.48`, Rust `17.24`, Math `16.16–18.70`)* | **`7.4%`** verify (`153.5 ms` avg, **`51.0%` Exact UMA hit**); **5/5 KTR3 errors repaired verbatim**; offline `probes48` vs official 4-bit MXFP4: **degradation `0/38 (0.0%)`**, Top-5 **`48/48 (100%)`** | [`bench_ktr4_lowbit_ar_nvme_v3_fullpre.json`](ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) |
| **`DeepSeek-V4.1` (552B)** — **`1× DGX Spark` Local Internal NVMe** | **Selective Exact-4bit Overlay — All-in-One** (`DSpark Q8_0` Dual-Consensus + BF16 Vision + Auto-Bypass + Grouped) | `38.03` Vision JSON · `36.69` Seq · `22.36` Long512 | **`35.93`** Vision JSON (`94.5%`) · **`29.10`** Seq · **`25.76`** Long512 | **`5.6%`** verify (`32/573`, `16` Top-1 changes), `173.4 ms` avg, `37.3%` hit, `avail=2.9 GiB` | [`bench8_ktr4_dspark_vision_v31_nvme_gb10.json`](ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **`DeepSeek-V4.1` (552B)** — **`1× DGX Spark` Local Internal NVMe** | **Controlled 4-Arm Ablation (`probes48` vs Official 4-bit MXFP4)** | `KTR3` (Arm A): `38/48`, KL `0.3087`, `19.67 tok/s` | **Prefill Only (Arm B)**: `45/48`, KL **`0.0272`** @ **`19.06 tok/s`** · **Full `KTR4` (Arm D)**: **`47/48` (`97.9%`)**, KL **`0.0178`** (`17.3×` lower) @ `15.22 tok/s` | **Degradation `0/38 (0.0%)`**, Top-5 **`48/48 (100%)`**, `5/6` domains `8/8`, `5/5` verbatim error repairs | [`ktr4_4arm_ablation_summary.json`](ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) |
| **`DeepSeek-V4.1` (552B)** — **`1× DGX Spark` Local Internal NVMe** | **Standard Quality Suite + 1-tok AR `WikiText-2 PPL` (`Swap = 0 B`)** | `KTR3` WikiText-2 PPL: `6.1610` (`32×512`) · Naktong `13.7658` | **`KTR4` WikiText-2 PPL: `4.4938`** (`-27.1%`) · Naktong **`9.5439`** (`-30.7%`) | **GSM8K `19/20`** (`20/20` math-exact; `#1` OpenAI dataset typo `2280→2180`), **LiveCodeBench `5/6`** (v3.1 `4096`) → **`6/6` (`100%`)** (`8192`), **AIME 2024 `3/5`** (v3.1 `cap=128`) → **`4/5`** (v3.2 `cap=256`: `#2` `113` PASS in `4,028 tok`; `30/30` on completed) | [`ktr4_v31_std_eval_results.json`](ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) · [`ktr4_v32_aime_lcb_diag.json`](ds41-trellis-v2/benchmarks/ktr4_v32_aime_lcb_diag.json) · [`ppl_ktr4_lowbit_wikitext2_32x512.log`](ds41-trellis-v2/benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **`Kimi-K3.1-Pro` (2.78T)** — **`6× V100 16GB + 2× RTX 3090` (`144 GiB`, Local NVMe RAID, Zero `100GbE`)** | **Standalone `KTR4` + `V8MB` (`6,624` 4-bit Top-1,024, `0 B` VRAM) + Spine `T=1` Fast-GEMV (`34/34` Gate-1) + Rank-Windowed `lowbit` Full-SQ4 + Strict Digits** (`PREFILL_MAX_COLD=4`, `KEEP_PAGECACHE=1`) | Pre-fix `Full-SQ4`: `6,119 ms/verify` (`43.1%` DRAM hit, `H04` `269s` timeout); Python 93L loop: `2.15–2.65 tok/s` | **With Full-SQ4 KTR4 (`2,008 ms/verify`, `3.05×` faster, `76.2%` DRAM hit)**: **`3.37 / 4.21 tok/s`** JP chat (`36.6s` warm E2E) · **`4.7–5.0 tok/s`** E2E (`B1/B2/PY_U4`) · **Lightweight `SQ2` Auto-AR (`fine_m=0`)**: **`5.09 / 5.18 tok/s`** JP chat (`19.5–20.7s` E2E) / **`6.3–16.2 tok/s`** GSM8K & code | **33Q Audit (`V8MB` + `lowbit` Full-SQ4, `0` timeouts)**: **Official 15Q `12/15` (`11/11` [100%] non-code PASS**, fixing `Q02/Q03/Q05/H03`), Auditor `2/4` (`B1/B2` PASS), GSM8K `6/10` (vs `7/10` `SQ2`); executable Python dropped to `1/9` under `CODE_MAX_COLD=0` + `skip_v8mb=1` *(honest trade-off vs `SQ2` `2/9` and DS41 4-bit MXFP4 `6/6`)* | [`orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) · [`orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json) |

> *Honest Scope & Verification Contract Notes*:
> - *`KTR4` is an **adaptive mixed-precision inference architecture** (not a bitwise lossless guarantee): on **DS41 (552B)**, uncertain tokens selectively escalate to **Official 4-bit MXFP4 Exact weights (100% of neurons for each escalated expert; all 6 routed experts in `exact_mode=full`, or selected high-share low-bit experts in the fast `exact_mode=lowbit` profile)**, achieving `47/48` Top-1 (`0/38 = 0.0%` degradation, `17.3×` lower Mean KL) on `probes48`, `WikiText-2 PPL 4.4938` (vs `KTR3` `6.1610`), and `0` wrong answers on all `30` completed standard-suite responses. On **Kimi (2.78T)**, `KTR4` targets **standalone multi-GPU PCs (`8× V100 16GB` / `4× V100 32GB` + `2× RTX 3090`, local NVMe RAID, zero `100GbE`)** and **Dual `2× 4TB DGX Spark` (`200GbE` QSFP)**.*
> - *Gate-1 self-tests pass **12/12** for DS41 `KTR4` v3.2 (`test_kisn_ktr4_ecc.cpp`, `-Wall -Wextra -Werror`), **12/12** for Kimi `KTR4` (`test_kimi_ktr4_automaton_ecc.py`, strict round-vs-token separation + `--ktr4-strict-digits` on `PureTiktokenBPE`), **13/13** for C++ Automaton (`test_kimi_v7_automaton_drafter_cpu.py`), **34/34** for Kimi Spine `T=1` Fast-GEMV (`RTX 3090` + `Tesla V100`, `cos=1.00000000`, `det=0`), and **7-GPU `TEST 1A..3D`** for Rank-Windowed `lowbit` Full-SQ4 Overlay (`warm_1L = 2.19 ms`, zero-tail-digging `lookups = 0`).*

---

## Previous Release: `DeepSeek-V4.1-Flash-1214` (552B) — `KTR3` (`97.44 GiB` Zero-SSD & Multi-GPU EP)

Directory, installers, kernels, and raw benchmark logs: **[`ds41-trellis-v2/`](ds41-trellis-v2/README.md)** *(standalone mirror: [`lynnlynnz3/ds41-trellis-v2`](https://github.com/lynnlynnz3/ds41-trellis-v2))*

`KTR3` (**K**ISN **T**rellis **R**ate-allocated **v3**) compresses all `40 layers × 384 routed experts` (`9/9` neuron blocks per expert, zero neuron pruning) of `DeepSeek-V4.1-Flash-1214` into **`97.44 GiB`** (`2.195 bpw` routing-weighted / `1.477 bpw` unweighted) using unified `v=2` Bitshift Trellis (`L=10`, `G=256`, Warp-SOA) with per-block rates from `1.00b` to `3.00b`. On a single `128 GB` DGX Spark, all 40 MoE layers stay resident in unified memory with **`0.000 GB` MoE SSD reads** and **`Swap = 0 B`**.

### Measured Throughput (`DeepSeek-V4.1-Flash-1214`, Pure AR, `T=0`, No Drafter)

| Hardware | Format & MoE Size | Residency & Engram | Mean Decode | Peak Decode | Prefill (`pp`) | MoE SSD / Prompt | Swap | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB`) — All-in-One (`DSpark` + Vision + Grouped)** | **`KTR3` (`106.97 GiB`) + Unsloth MIT `DSpark Q8_0` + BF16 Vision** | **100% Zero-SSD MoE** (`384/384` EP) + NVMe Engram (`O_DIRECT`) | **`52.60`** Code / **`56.11`** Seq / **`29.7–30.4`** EN·JA | **`67.44 tok/s`** *(Vision JSON, 100% acc)* | **`197.4–218.2 tok/s`** *(234–629 tok)* | **`0.000 GB`** | `4 MiB` | Verified ([raw log](ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json)) |
| **`1× DGX Spark` (`128 GB`, `GB10`) — All-in-One (`DSpark` + Vision + Grouped)** | **`KTR3` (`97.44 GiB`) + Unsloth MIT `DSpark Q8_0` (`7.43 GiB`) + BF16 Vision (`0.91 GiB`)** | `88.5 GiB` pinned + Grouped-Expert (`<=4` tok/tile) + lossless Auto-Bypass (`384/384` unpruned) | **`32.78`** Code / **`36.69`** Seq / `13.8–16.8` EN·JA | **`38.03 tok/s`** *(Vision JSON, 100% acc)* | **`62.0–105.9 tok/s`** *(234–629 tok)* | Hybrid tail (`~9 GiB` cold) | **`0 B`** (`4.4 GiB` free) | Verified ([raw log](ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json)) |
| **`1× DGX Spark` (`128 GB`, `GB10`) — Pure AR** | **`KTR3` (`97.44 GiB`, 9/9 blks)** | **100% Zero-SSD MoE** (`384/384`) + local NVMe Engram | **`19.95 tok/s`** | **`20.25 tok/s`** | **`86.7–101.7 tok/s`** | **`0.000 GB`** *(Engram `0.049–0.069 GB`)* | **`0 B`** | Verified ([raw log](ds41-trellis-v2/benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json)) |
| `1× DGX Spark` (`128 GB`, `GB10`) | `KTR2` (`106.79 GiB`) | Hybrid `98 GiB` UMA (`337/384`) + local NVMe Trellis & Engram | `18.84 tok/s` | `19.47 tok/s` | `41.5–57.3 tok/s` | `~0.4–1.0 GB` | `0 B` | Verified |
| `6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB`) | `KTR2` (`106.79 GiB`, 8-GPU EP) | **100% Zero-SSD** (`384/384`) + Host-DRAM Engram | **`35.54 tok/s`** | **`41.20 tok/s`** | **`111.4–263.5 tok/s`** | **`0.000 GB`** | `< 4 MiB` | Verified |
| `6× V100 16GB` (`96 GiB` HBM2) | `KTR2` (`106.79 GiB`, Hybrid `68 GiB`) | `221/384` HBM2 + Host RAM + local NVMe Engram | `13.31 tok/s` | `14.76 tok/s` | `13.9–20.9 tok/s` | Host RAM / NVMe | `< 1 MiB` | Verified |
| `4× V100 32GB + 2× RTX 3090 24GB` (`176 GiB`) | `KTR3` (`106.97 GiB`, 9/9 blks) | Same `sm_70;sm_86` EP + Host-DRAM Engram path | — | — | — | `0.000 GB` (design) | — | Supported target (untested on-site) |
| `2× DGX Spark` (`256 GB`, `200GbE`) | `KTR3` (`106.97 GiB` / `97.44 GiB`) | Full Zero-SSD MoE + `~130+ GB` headroom | — | — | — | `0.000 GB` (design) | — | Architecture target (untested on-site) |

### Accuracy vs Official 4-bit MXFP4 Lossless (`48` Multi-Domain Probes, `n_probs = 64`)

Evaluated across 6 domains × 8 probes (`jp_nuance`, `jp_logic`, `math`, `code`, `systems`, `clinical_sci`, zero exclusions):

| Target vs Official 4-bit MXFP4 Lossless | Top-1 Exact | Top-5 Containment | Top-10 Containment | Mean KL (`nats`) | Median KL (`nats`) | P90 KL (`nats`) | Auditable Raw Log |
|---|---:|---:|---:|---:|---:|---:|---|
| **`KTR3` `97.44 GiB` Zero-SSD (`1× DGX Spark`)** | **`38/48` (`79.2%`)** | **`47/48` (`97.9%`)** | **`47/48` (`97.9%`)** | **`0.3097`** | **`0.0854`** | **`0.7376`** | [`probes48_ktr3_mit_97g_zerossd_gb10.json`](ds41-trellis-v2/benchmarks/probes48_ktr3_mit_97g_zerossd_gb10.json) |
| `KTR2` `106.79 GiB` (`1× DGX Spark`) | `40/48` (`83.3%`) | `48/48` (`100.0%`) | `48/48` (`100.0%`) | `0.3422` | `0.1172` | `0.7729` | [`probes48_trellis_gb10.json`](ds41-trellis-v2/benchmarks/probes48_trellis_gb10.json) |
| `KTR2` `106.79 GiB` (`8-GPU EP`) | `39/48` (`81.2%`) | `48/48` (`100.0%`) | `48/48` (`100.0%`) | `0.3358` | `0.1150` | `0.7582` | [`probes48_trellis_8gpu_ep.json`](ds41-trellis-v2/benchmarks/probes48_trellis_8gpu_ep.json) |
| Official 4-bit MXFP4 Lossless (Reference) | `48/48` | `48/48` | `48/48` | `0.0000` | `0.0000` | `0.0000` | [`probes48_lossless_ref.json`](ds41-trellis-v2/benchmarks/probes48_lossless_ref.json) |

*Note: `Top-1` checks exact first-token identity; 6 of the 10 Top-1 differences on `KTR3` `97.44 GiB` are Markdown bold `**`/whitespace/BOM formatting variants (`jp_logic 8/8`, `math 7/8`, `Top-5 47/48`). All bitmaps and routing counts (`102,368` tokens) were independently measured under MIT (method inspired by [akakeishin's DS41-1214 routing analysis](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781)).*

### Install & Run (Current `KTR4` — Older Scripts Archived in `legacy/` & `legacy_v7/`)

- **1. DS41 `552B` — Single `1× DGX Spark` (`sm_121a`)**: `cd ds41-trellis-v2 && ./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src`, then `LLAMA_KTR4_ECC=1 ./scripts/run_server_dgx_spark.sh`
- **2. Kimi `2.78T` — Dual `2× 4TB DGX Spark` (`sm_121a`, `200GbE` QSFP)**: `cd kimi-k31-pro-gb10 && ./install_kimi_ktr4_dgx_spark.sh`, then `ROLE=backing|compute ./run_kimi_ktr4_dual_dgx_spark.sh`
- **3. DS41 `552B` — `V100×N + RTX 3090×N` Standalone PC (`sm_70;sm_86`)**: `cd ds41-trellis-v2 && ./install_ktr4_v100_32g_3090.sh --llama-src /path/to/llama-src`, then `./scripts/run_server_ktr4_4xv100_32g_2x3090.sh`
- **4. Kimi `2.78T` — `V100×N + RTX 3090×N` Standalone PC (`sm_70;sm_86`, NVMe RAID, zero `100GbE`)**: `cd kimi-k31-pro-gb10 && ./install_kimi_ktr4_4xv100_32g_2x3090.sh`, then `./run_kimi_ktr4_6xv100_16g_2x3090.sh` (real-silicon verified `144 GiB`), `./run_kimi_ktr4_8xv100_16g_2x3090.sh`, or `./run_kimi_ktr4_4xv100_32g_2x3090.sh`
- **Multi-Node Live Chat Demo (`Kimi-2.78T @ Orchestra` ↔ `DeepSeek-552B @ 1× DGX Spark`)**: [`scripts/kimi_ds41_oyako_chat.py`](scripts/kimi_ds41_oyako_chat.py) (stdlib-only SSE streaming with exact prefix-cache preservation, live prefill spinner, interactive user injection, and full JSON/Markdown transcript logging)
- Full DS41 setup instructions, encoder CLI, and Gate-1 verifiers are in **[`ds41-trellis-v2/README.md`](ds41-trellis-v2/README.md)**; full Kimi KTR4 / V7 details are in **[`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md)**. *(Legacy `V1–V6` scripts remain preserved under top-level `scripts/`, `patches/`, `benchmarks/`.)*

---

## Previous Series Archive (`V7` / `V6` Series)

Earlier `KISNnoichigeki` series remain fully preserved in this repository with separate accuracy contracts and target models:

| Edition | Target Model & Hardware | Summary | Dedicated Page |
|---|---|---|---|
| **`V7` Edition** | **2.78T `Kimi-K3.1-Pro`** on **1× 128 GB DGX Spark (`GB10`) + Remote NVMe Backing** | Approximate 2-bit SQ2 pipeline (Non-Lossless): `41.66 GiB` `balanced` Spine + `5,217` SQ2 Hot Experts (`45.17 GiB`) + Sparse Top-256 CPU INT8 Markov + C++ Product Automaton + State-Adaptive MoE Routing + 100GbE RoCEv2 backing. Prose `8.25` arith / `7.11` agg / `11.81` peak `tok/s`, E2E `2.14 tok/s`, `v1 10/10` (`v2 9/10`) Dev & `v1 4/5` (`v2 3/5`) Held-Out, host `Swap = 0 B` snapshot. | **[`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md)** |
| **`V6` Series (`V6.6.2`–`V6.1`)** | **552B `DeepSeek-V4.1`** & **560B `LingSante-3.1-flash`** on **1× DGX Spark (`GB10`)** / **Apple Silicon Mac (`64 GB+`)** / **2-Box** | Certified Lossless Greedy Speculative Decoding (`V6.6.1` Track A `22.86 tok/s`, `100/100` `32,386` tok `0/0/0` & Track C `10/10` `0/0/0`, `92/92` adv, `9/9` KV `128..32K` 0-bit, `40/40` het 0-bit), Dynamic Elastic UMA (`Swap = 0 B`), `V6.6.2` 30-second install kit (`benchmarks/kisn-v6-kit`), Apple Silicon Metal & 2-Box (`35.4–40.4 tok/s`), and LingSante 560B clinical guide. | **[`docs/V6_SERIES.md`](docs/V6_SERIES.md)** |

### Hardware & Track Directory (`V7` / `V6` / Legacy)

| Hardware / Track | Series | Dedicated Page |
|---|---|---|
| Single DGX Spark (`1× GB10`) + Remote NVMe — 2.78T `Kimi-K3.1-Pro` | `V7` *(Approximate, Non-Lossless)* | [`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md) |
| Single DGX Spark (`1× GB10`) — 552B `DeepSeek-V4.1` | `V6.6.1` *(Lossless Greedy Track A/C)* | [`V6` Series Hub](docs/V6_SERIES.md) · [Single Spark Guide](docs/architectures/SINGLE_DGX_SPARK.md) · [V6.6.1 Certification](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) |
| Dual / Multi-DGX Spark (`2×+ GB10`, 200GbE QSFP) | `V6.5.1` *(alpha — untested on 2× Sparks)* | [Dual DGX Spark Testbed & RFCs](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md) |
| Apple Silicon Mac (`64 GB+` UMA) & Mac + Spark 2-Box | `V5.1`–`V6.1` | [Apple Silicon & 2-Box Guide](docs/architectures/APPLE_SILICON_AND_2BOX.md) |
| Medical Multimodal (`LingSante-3.1-flash` 560B on 1× Spark) | `V6.1` | [かんたん導入ガイド（初心者向け）](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md) · [Architecture](docs/LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md) |
| Discrete Multi-GPU PC / PC SSD Streaming & Legacy 2.78T RoCEv2 | `V1`–`V5` *(Archive)* | [Discrete PC & 2.78T Archive](docs/architectures/DISCRETE_PC_AND_2.78T_ROCE_ARCHIVE.md) |

### Repository Map & Full Chronological Archive

- [`ds41-trellis-v2/`](ds41-trellis-v2/README.md) — `DeepSeek-V4.1-Flash-1214` (552B) `KTR4` / `KTR3` / `KTR2` CUDA kernels, `llama.cpp` runtime hooks, deterministic encoders, installers (`1× DGX Spark`, `4× V100 32GB + 2× RTX 3090`), fixed MIT bitmaps, and audited JSON logs.
- [`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md) — `Kimi-K3.1-Pro` (2.78T) `KTR4` Automaton-Embedded HARQ & `V7` engine, C++ Product Automaton, RDMA server, standalone multi-GPU & Dual Spark scripts, WFSA/DFlash2 tooling, and audited JSON logs.
- [`docs/V6_SERIES.md`](docs/V6_SERIES.md) — `V6` Series hub (`V6.6.1` Lossless Greedy Certification, Official 6-Prompt tables, Dynamic Elastic UMA, and 30-second installer quickstart).
- [`patches/gb10/`](patches/gb10/) — Single-Spark (`GB10`) `V6.x` C++/CUDA patches (`apply_v66_oracle_parity_fixes.py`, `verify_v661_exp2_exp3_gb10.cpp`, `kisn_v651_dynamic_elastic_pool.cuh`, `apply_crossword_relaxed_r689_v651.py`).
- [`scripts/`](scripts/) — Pure MIT `V6.x` self-distillation (`dspark_v651_2bit_self_distill.py`), official `mtp.*` exporter, Dual Spark alpha testbed, and telemetry UI.
- [`benchmarks/kisn-v6-kit/`](benchmarks/kisn-v6-kit/README.md) — Universal `V6`/`V6.1` install kit + verified raw JSON logs.
- [`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md) & [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) — Original ideas vs. upstream foundations (`llama.cpp`, `io_uring`, GCLOCK, MTP) and contributor guide.

<details>
<summary><b>Full Chronological Version Archive (`V7 → V1`) & Papers (click to expand)</b></summary>

| Version | Dedicated Page | Focus |
|---|---|---|
| **V7** | [`V7: Kimi-K3.1-Pro (2.78T) on Single 128 GB GB10 + Remote NVMe`](kimi-k31-pro-gb10/README.md) | 93L `balanced` Spine (`41.66 GiB`) + `5,217` SQ2 (`45.17 GiB`) + Sparse Top-256 Markov + C++ Product Automaton + State-Adaptive Routing (Prose `8.25` arith / `7.11` agg / `11.81` peak, E2E `2.14`, `v1 10/10` / `v2 9/10` Dev, `v1 4/5` / `v2 3/5` Held-Out) |
| **V6.6.1** | [`V6.6.1: Lossless Greedy Speculative Decoding Certification & Bug #5 Multi-Step KV Fix`](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) | Exp #1 (`100` unseen Track A `32,386` tok + `10` Track C `1,573` tok `0/0/0`), Exp #2 (`92/92` adv), Exp #3a (`9/9` KV `128..32K` 0-bit + Bug #5 fix), Exp #3b (`40/40` het `6×40L` 0-bit), Exp #4 inductive proof |
| **V6.6** | [`V6.6: 4-Bit Oracle Hidden Quantization-Boundary Bug Fixes & 6/6 Exact Target Parity`](docs/V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md) | 4 oracle-caught bugs fixed (`R841`, `mmvq/mmvf/cublas`, `fattn 255|256`, `unit_gpu` Q33.30+E8M0); Track A/B/C `6/6` parity + `40/40` layer & `8/8` prompt audit (`Swap=0 B`) |
| **V6.5.1** | [`V6.5.1: Dynamic Elastic UMA, 2-Bit SD DSpark, Crossword R689 & Dual Spark`](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) | Single Gen4 Spark `25.45–25.86` avg / `29.82` pk (`ev=0`), Live `+2.89 GiB` Shrink PASS, Dual Spark alpha testbed & RFCs |
| **V6.1.0** | [`V6.1: Universal Self-Drafter, 64 GB Apple Metal 552B E2E & Install Kit`](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md) | Single Spark `22.12` (`16/16`), `61,230`-tok Needle `4/4`, `64 GB` M1 Max native Metal `6.14/8.78`, Mac+Spark `35.4–40.4` |
| **V5.3** | [`V5.3: Parallel Prefill, Early Abort, KV=1 & Arm 6/7/9 Ablation`](docs/V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md) | Mac + Spark parallel pipeline, `37/37` `KV=1` reuse, Standard-16 E2E win |
| **V5.2** | [`V5.2: Controlled Arm-6, Branch 3C & Hard-16 Audit`](docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md) | Branch 3C step-boundary salvage & KV reuse gate |
| **V5.1** | [`V5.1: 3-Branch Adaptive Crossword & 5-Arm Hard Audit`](docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md) | Strict escalation rescuing Standard-16 to `16/16 (100%)` |
| **V5 (2.78T)** | [`V5: 2.78T Parallel Crossword B512 + 仮hidden`](docs/versions/V5_2.78T_CROSSWORD_B512.md) | 2.78T `Kimi-K3.1-Pro` `10.22` total tok/s & `2.23` pure 2.78T |
| **V4 (2.78T)** | [`V4: 100GbE RoCEv2 RDMA v4 (2.78T) & GB10 NVFP4+DFlash2`](docs/versions/V4_RDMA_2.78T_AND_GB10_NVFP4.md) | `O_DIRECT` + 88 GiB Tier-2 DRAM (`4.36–6.8 GB/s`) · [2.78T Paper](paper/KISNnoichigeki_v4_2.78T_Paper.md) |
| **V3 (Multi-GPU)** | [`V3: Tree-SoT, Multi-V100 3-Replica DP, GB10 ALL4BIT & R859`](docs/versions/V3_PARALLEL_SOT_MULTI_V100_GB10.md) | Quiet `6× V100` DP (`105.7–747.6 tok/s`) & GB10 `ALL4BIT` |
| **V2 (Discrete PC)** | [`V2: Discrete Lossless FP8-Down (R851c) & 560B Orchestra`](docs/versions/V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) | `2× RTX 3090` lossless 12 KB FP8-down (`15.77/18.58 tok/s`) |
| **V1 (Original)** | [`V1: Single-Node GB10 8 KB NVMe & 11-GPU Heterogeneous MoE`](docs/versions/V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md) | `14.59/16.63` GB10 8 KB DMA · [V1–V3 16-Page Paper PDF](paper/KISNnoichigeki.pdf) |

</details>

---

## License

MIT License — see [`LICENSE`](LICENSE). Original source code, patches, and scripts only; no model weights are distributed. Users must obtain any third-party model and drafter weights separately and comply with their respective licenses (such as the MIT license for `DeepSeek-V4.1-Flash-1214`, the NVIDIA Open Model Agreement, and the Kimi-K3.1-Pro License for `Kimi-K3.1-Pro` V7).
