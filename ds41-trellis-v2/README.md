# ds41-trellis-v2 (`KTR4` / `KTR3` / `KTR2`)

← [Repository Home](../README.md) · 🇯🇵 [日本語解説ガイド](../README_JA.md) · [日本語アーキテクチャ図解](../docs/KTR4_ARCHITECTURE_JA.md) · [`kimi-k31-pro-gb10` (`Kimi-K3.1-Pro` 2.78T)](../kimi-k31-pro-gb10/README.md)

MIT-licensed CUDA kernels, `llama.cpp` runtime integration, deterministic encoders, turnkey installers, and auditable benchmark logs for running **`DeepSeek-V4.1-Flash-1214`** (`552B` total parameters, `40` MoE layers × `384` routed experts, `top_k = 6` + `1` shared expert) at ~1.5–2.2 effective bits per weight with zero SSD reads on the fast path — plus opt-in **`KTR4` (`ECC-KTR4`: Adaptive Mixed-Precision Selective Exact-4bit MXFP4 Re-Verification)** via Type-II HARQ Margin-Lock.

### Architecture Vision: From Single Workstations to Loosely-Coupled Heterogeneous PC Clusters (`10GbE`)

`KTR4` is designed around a unified **Product-Automaton-driven, loosely-coupled MoE architecture** that scales cleanly across asymmetric hardware — without requiring homogeneous datacenter racks, NVLink, or InfiniBand:

1. **Loosely-Coupled Heterogeneous PC Cluster over Ordinary `10GbE` (Architecture Blueprint, Untested On-Site)**:
   - **Target**: Asymmetric leftover lab/office PCs (e.g., `32×` commodity `8 GB GPU + 32 GB DRAM` machines = `256 GB` VRAM + `1 TB` DRAM, or any mix of older/newer GPUs on standard `10GbE` LAN).
   - **Near-Memory MoE RPC (Ship Activations, Not Weights)**: Instead of pulling `9–18 MiB` expert weights across `10GbE` (`1.25 GB/s`), each worker pins its assigned MoE shard (`KTR3`/`SQ2` + `Exact 4-bit` local overlay) in local VRAM/DRAM and receives only the tiny FP16 activation vector (`10 KiB`/tok for DS41, `14 KiB`/tok for Kimi — **`~1,000×` smaller than weights**), returning the partial MoE sum (`~33.8 ms/round` single-hop wire baseline for `92L × T=16` on `10GbE`, scaling with per-layer worker fanout).
   - **Asymmetric Role Assignment**: Stronger nodes host Spine + hot experts; commodity nodes host warm/cold shards and KTR4 Exact-4bit verification shards, invoked only on the few percent of low-margin tokens/rounds selected by the Product Automaton.
2. **Primary DS41 Targets**:
   - **Single `1× DGX Spark` (`128 GB` UMA, Local Internal NVMe, `Swap = 0 B`)**: Verified on real silicon (`15.64 tok/s` Pure AR / `35.93 tok/s` Vision JSON `KTR4`; `19.95` AR / `38.03` Vision JSON `KTR3`, `5/5` KTR3 errors repaired).
   - **`V100×N + RTX 3090×N` Standalone PC (`sm_70;sm_86`, Zero `100GbE`)**: Verified on `6× V100 16GB + 2× RTX 3090` (`144 GiB` VRAM, `KTR3` `52.60` Code / `67.44` Vision JSON, `0.000 GB` MoE SSD); turnkey `KTR4` scripts included for `4× V100 32GB + 2× RTX 3090` (`176 GiB` VRAM + `32 GiB` Host-DRAM Exact-4bit overlay).
3. **Companion Kimi `2.78T` Targets** (in [`../kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/README.md)):
   - **Dual `2× 4TB DGX Spark`** (`256 GB` UMA, `200GbE` QSFP) & **`V100×N + RTX 3090×N` Standalone PC** (`8× V100 16GB + 2× 3090` / `4× V100 32GB + 2× 3090`, local NVMe RAID, zero `100GbE`).

---

### New: `KTR4` (`ECC-KTR4` — Type-II HARQ Margin-Locked Dynamic-Overlay MoE, Opt-In `LLAMA_KTR4_ECC=1`)

Instead of discarding ultra-low-bit compression (`1.11b–3.00b`) when rare quantization flips occur, **`KTR4`** treats low-bit `KTR3` as a high-speed forward channel and applies communication-theory **Type-II HARQ error checking**:
- **Zero-overhead fast path (`< 1%` non-I/O overhead, `~51.0 ms/tok` normal tokens)**: a `< 0.5 μs` 1-warp GPU kernel (`kernel_ktr4_accum_exposure`) tracks scale-invariant router-weighted low-bit exposure `E_low(t) = Σ r_j σ(e_j)` across all 40 layers with 0 CPU syncs.
- **Margin-Lock + Dual-Consensus + 2-gram Flip Memory**: only uncertain tokens (`Top-1 vs Top-2` logit margin below threshold, boosted on previously flipped `(prev2, prev1)` 2-grams, and bypassing DSpark/KTR3 Dual-Consensus agreed positions unless margin `< 0.25`) trigger a 1-token (or partial `k_first` DSpark) KV rollback and surgical Exact 4-bit MXFP4 re-verification.
- **High-speed Exact Overlay Runtime (`full` vs `lowbit` selective escalation)**: `4.5 MiB` `O_DIRECT + io_uring` QD=4 NVMe reads (`5.39–6.62 GB/s`), GPU KTR3 + UMA-hit overlap with CPU NVMe reads, double-buffered zero-sync bank dispatch, `T=1` register-reduced `kernel_mxfp4_t1_reduced` (`72×` fewer global `atomicAdd`s), and smart Exact Prefill (`LLAMA_KTR4_EXACT_PREFILL=2` capped at `256` tokens in v3.2, auto-downgrading to `lowbit` on longer prompts). In **`exact_mode=full`**, all 6 routed experts per layer are restored to 100% MXFP4 neurons; in the fast **`exact_mode=lowbit`** profile used in the `15.64` / `35.93 tok/s` logs (`exact_max_bits=1.20, min_router_share=0.16`), each selected high-share low-bit expert is restored to 100% MXFP4 neurons while higher-bit (`>=1.20b`) or low-share experts remain on `KTR3`.
- **KTR4 v3.2 Improvements (Bug #5, 2-gram Self-Demotion, `cap=256`, Live Policy & Independent DSpark Disagreement)**:
  - Restores V6.6.1 **Bug #5** multi-step DSV4 KV rollback shift handling in `scripts/build_ktr4_gb10.py`.
  - Adds **2-gram empirical flip-rate self-demotion** (`flips * 4 >= checks`, i.e., `>= 25%`) so one-off flips auto-cool and prevent long-session verify-rate bloat.
  - Raises default `LLAMA_KTR4_EXACT_PREFILL_CAP` from `128 → 256` tokens after AIME 2024 #2 root-cause verification (`142`-tok prompt).
  - Supports live policy mutation without server restart (`llama_ktr4_update_policy_c()` / `kisn_ktr4_update_gpu_policy_c()`), independent `dspark_high_conf_disagree` high-margin override, and `Ktr4AdapterCallback` for specialist domain cartridges (`dict_*.ktr4`) or external DB / EHR adapters.
- **Gate-1 Verified**: `runtime/test_kisn_ktr4_ecc.cpp` passes **12/12** invariants under `g++ -std=c++17 -O2 -Wall -Wextra -Werror` (`LLAMA_KTR4_ECC=0` default OFF).

#### Verified `KTR4` Results on Single `1× NVIDIA DGX Spark` (`128 GB` UMA, Local Internal NVMe, `Swap = 0 B`)

| Mode (`1× DGX Spark`, Local Internal NVMe, `Swap = 0 B`) | `KTR3` Zero-SSD Baseline | **`KTR4` v3.1 (Local NVMe)** | `KTR4` / `KTR3` | Verify Rate / Avg Latency / Cache Hit | Raw Log |
|---|---:|---:|---:|---|---|
| **Pure AR (`trellis=98.0G + exact=3.5G`, 8-query error + multi-domain suite)** | `19.59 tok/s` *(5/5 error queries fail)* | **`15.64 tok/s`** *(JA `17.48`, Rust `17.24`, Math `16.16–18.70`)* | **`79.8%`–`89.2%`** | `7.4%` (`56/756`), `26` flips, **`153.5 ms`**, **`51.0%` Exact UMA hit** | [`bench_ktr4_lowbit_ar_nvme_v3_fullpre.json`](benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) vs [`bench_ktr3_ar_nvme_suite.json`](benchmarks/bench_ktr3_ar_nvme_suite.json) |
| **All-in-One (`trellis=88.5G + exact=1.5G` + Unsloth `DSpark Q8_0` + BF16 Vision + Auto-Bypass + Grouped)** | `38.03` Vision JSON · `36.69` Seq · `22.36` Long512 · `13.8–16.8` JA/EN | **`35.93`** Vision JSON · **`29.10`** Seq · **`25.76`** Long512 · `16.50` Code · `11.5–14.0` JA/EN | **`94.5%`** Vision JSON · **`79.3%`** Seq · **`115.2%`** Long512 | **`5.6%`** (`32/573`), `16` Top-1 changes, **`173.4 ms`**, `37.3%` hit, `avail=2.9 GiB` | [`bench8_ktr4_dspark_vision_v31_nvme_gb10.json`](benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) vs [`bench8_ktr3_dspark_vision_grouped_gb10.json`](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json) |
| **48-Probe Offline Ground-Truth Audit (`KTR4` 1-tok rollback only, vs Official 4-bit MXFP4)** | Top-1 `38/48`, Top-5 `47/48`, Mean KL `0.3097` | **Top-1 `43/48` (`89.6%`), Top-5 `48/48` (`100.0%`), Mean KL `0.191`** | — | **Degradation (`KTR3 exact → KTR4 wrong`): `0/38` (`0.0%`)**; Margin Recall on `10` KTR3 diffs: `80.0%` (`<1.25`) / `90.0%` (`<2.00`, `100%` on semantic errors) | [`probes48_ktr4_full_ar.json`](benchmarks/probes48_ktr4_full_ar.json) vs [`probes48_lossless_ref.json`](benchmarks/probes48_lossless_ref.json) |

**Verbatim KTR3 Error Repairs Verified in `bench_ktr4_lowbit_ar_nvme_v3_fullpre.json` (`Swap = 0 B`, Local Internal NVMe)**:
1. `err_math_02_deriv` (`d/dx [x^3 ln(x)]`): KTR3 `'3x^2 = 3x^2(ln(x) + 1).'` (wrong) → **KTR4 `'1/x * x^3 = 3x^2 ln(x) + x^2 = x^2(3 ln(x) + 1).'`** at **`18.70 tok/s`**
2. `err_code_04_sql` (`GROUP BY`): KTR3 `'1 ORDER BY...'` (wrong) → **KTR4 `' customer_id; ```'`** at **`23.64 tok/s`**
3. `err_sys_04_coalesce` (CUDA warp transaction): KTR3 `'128-byte...'` → **KTR4 `'32-byte/128-byte transactions...'`** at **`12.88 tok/s`**
4. `err_naktong_history` (Korean War dates): KTR3 `'September 9–10, 1950'` (wrong) → **KTR4 `'Fought September 1–16, 1950...'`** at **`13.51 tok/s`**
5. `err_code_03_shfl` (CUDA warp shuffle): KTR3 `'ld`...'` (wrong) → **KTR4 `'__shfl_down_sync()'`** (`13.94 tok/s` AR; `' down_sync()'` on token 0 at `17.24 tok/s` DSpark)

> *Note on Scope & Separate Contracts*:
> - *The `probes48` Recall figures (`80%` at `<1.25`, `90%` at `<2.00`) evaluate offline margin thresholds separately from the live `lowbit` runtime trigger rate (`5.6%–7.4%` at `hard=0.45 / soft=0.95`). The sealed `v3.1` speed logs predate the v3.2 fixes (`dspark_high_conf_disagree`, Bug #5, 2-gram self-demotion, `cap=256`).*

#### Controlled 4-Arm Ablation: Exact Prefill × Decode Selective Verification (`1× DGX Spark`, `Swap = 0 B`, `T = 0`)

Directly isolating the contribution of **Exact Prefill (`full cap=128`)** vs **Decode Selective Verification (`lowbit`, `hard=0.45 / soft=0.95`)** across all 48 multi-domain probes (vs Official 4-bit MXFP4 reference) and the 5 error queries:

| Arm | Exact Prefill | Decode Exact | `probes48` Top-1 | `probes48` Top-5 | Mean KL (`nats`) | Median KL | Degraded (`KTR3 exact → wrong`) | Decode Speed | Error Suite | Raw Logs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Arm A (`KTR3`)** | OFF | OFF | `38/48` (`79.2%`) | `47/48` (`97.9%`) | `0.3087` | `0.0842` | `0/38` | `19.67 tok/s` | `3/5` | [`probes48_armA`](benchmarks/probes48_ktr3_ar_armA_off_off.json) · [`bench_armA`](benchmarks/bench_ktr3_ar_armA_off_off.json) |
| **Arm B (Prefill Only)** | **ON** | OFF | **`45/48` (`93.8%`)** | **`48/48` (`100%`)** | **`0.0272`** (`11.3×` lower) | `0.0009` | `1/38` (`code_01`) | **`19.06 tok/s`** (`96.9%`) | `4/5` | [`probes48_armB`](benchmarks/probes48_ktr4_lowbit_ar_armB_prefill_only.json) · [`bench_armB`](benchmarks/bench_ktr4_lowbit_ar_armB_prefill_only.json) |
| **Arm C (Decode Only)** | OFF | **ON** | `39/48` (`81.2%`) | `47/48` (`97.9%`) | `0.2841` | `0.0842` | `0/38` | `14.60 tok/s` | `2/5` | [`probes48_armC`](benchmarks/probes48_ktr4_lowbit_ar_armC_decode_only.json) · [`bench_armC`](benchmarks/bench_ktr4_lowbit_ar_armC_decode_only.json) |
| **Arm D (Full `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** *(5/6 domains `8/8`)* | **`48/48` (`100%`)** | **`0.0178`** (**`17.3×` lower**) | `0.0012` | **`0/38` (`0.0%`)** *(heals `code_01`!)* | **`15.22 tok/s`** | **`5/5`** | [`summary`](benchmarks/ktr4_4arm_ablation_summary.json) · [`probes48_armD`](benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json) · [`bench_armD`](benchmarks/bench_ktr4_lowbit_ar_armD_both_on.json) |

*Key finding*: **Exact Prefill** eliminates prompt-side KV quantization drift (`11.3×` KL drop at `96.9%` of KTR3 speed!), while **Decode Selective Verification** closes the remaining gap (`45/48 → 47/48`, `17.3×` KL drop, heals Arm B's `code_01` regression to `0/38` degradation, and repairs the multi-token historical date error `September 1–16, 1950` for `5/5`).

#### Standard Quality Suite & Honest 1-Token AR WikiText-2 Perplexity (`1× DGX Spark`, Local NVMe, `Swap = 0 B`, `T = 0`)

| Benchmark | `KTR3` Baseline | **`KTR4` v3.1 (`cap=128`, Fixed Budget)** | **`KTR4` v3.2 (`cap=256` / Expanded Diagnostic)** | Notes & Raw Auditable Logs |
|---|---|---|---|---|
| **GSM8K** (`20q`, `seed=42`) | — | **`19/20`** auto (**`20/20`** math-exact; `14.3–17.2 tok/s`) | *(same)* | `#1` is OpenAI `test.jsonl`'s documented addition typo (`430+750+300+700=2180`, misprinted `2280`); [`ktr4_v31_std_eval_results.json`](benchmarks/ktr4_v31_std_eval_results.json) |
| **LiveCodeBench** (`6q`, public I/O exec) | — | **`5/6`** (`max_tokens=4096`; `#4` hit limit) | **`6/6` (`100%`)** (`#4 B. Chemistry` PASS in `6,571 tok`, `11.76 tok/s`, `max=8192`) | Every completed response passed 100% of public tests; [`ktr4_v32_aime_lcb_diag.json`](benchmarks/ktr4_v32_aime_lcb_diag.json) |
| **AIME 2024** (`5q`) | — | **`3/5`** (`#1=204, #3=371, #5=110`; `#2` & `#4` hit `8192` tok) | **`4/5`** (`#2 gold=113` **PASS in `4,028 tok`, `13.49 tok/s`, `326.1s`** under `cap=256` vs `8192`-tok loop under `cap=128`!) | `#4` (`gold=385`) hit `12,288` tok while checking derivative corner cases (`87/87 = 100%` unique lines, zero loops); **0 wrong answers on all 30 completed responses (`30/30`)** |
| **WikiText-2 PPL** (Standard `32×512`, `-c 512 -b 1 -ub 1`) | `6.1610` ([log](benchmarks/ktr3_97g_wikitext2_ppl_64x512.log)) | — | **`4.4938 ± 0.1124`** (**`-27.1%`** PPL; `34.1%` verify, `69.3%` Exact UMA hit, `Swap=0 B`) | Honest 1-token AR decode-side Margin-Lock (Exact Prefill OFF); [`ppl_ktr4_lowbit_wikitext2_32x512.log`](benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **WikiText-2 PPL** (Naktong `slice125k` `5×512`, `-c 512 -b 1 -ub 1`) | `13.7658 ± 0.9974` ([log](benchmarks/ppl_diag_slice125k.log)) | — | **`9.5439 ± 0.6732`** (**`-30.7%`** PPL; `45.1%` verify, `68.7%` hit, `Swap=0 B`) | Pure decode-side Margin-Lock recovery on the hardest historical slice; [`ppl_ktr4_lowbit_slice125k_5x512.log`](benchmarks/ppl_ktr4_lowbit_slice125k_5x512.log) |

---

`KTR3` (**K**ISN **T**rellis **R**ate-allocated **v3**) stores all `384/384` routed experts and all `9/9` neuron blocks per expert (zero neuron pruning) using unified `v=2` Bitshift Trellis (`L=10`, `G=256`, Warp-SOA) with per-block bit widths from `1.00b` to `3.00b`. The same runtime binary natively loads both `KTR3` (`v3`) and `KTR2` (`v2`) packs.

- **Single `1× NVIDIA DGX Spark` (`128 GB` UMA, `GB10`, `sm_121a`)**:
  - **Pure AR (100% Zero-SSD MoE)**: **`97.44 GiB`** MoE pack resident in unified memory (`Swap = 0 B`, **`0.000 GB` MoE SSD reads**, **`19.95 tok/s`** mean decode, **`95.4 tok/s`** mean prefill, **`0.3097 nats`** mean KL / **`0.0854 nats`** median KL vs Official 4-bit MXFP4).
  - **All-in-One (`KTR3` + Unsloth MIT `DSpark Q8_0` `n_max=4` + Auto-Bypass + BF16 Vision `deepseek41v` + Grouped-Expert Batch)**: **`32.78 tok/s`** Code (`87.5%` accept), **`36.69 tok/s`** Sequence (`96.2%` accept), **`38.03 tok/s`** Vision Chart JSON (`100.0%` accept, `pp 81.1 tok/s`, 4/4 exact), **`18.98 tok/s`** Vision Camera Panel JA (`pp 62.0 tok/s`, exact OCR), **`105.93 tok/s`** 629-tok prefill, `13.81–16.82 tok/s` EN/JA prose (Auto-Bypass), **`Swap = 0 B`** (`4.4 GiB` free, all `384/384` experts unpruned).
- **Multi-GPU Expert-Parallel (`sm_70` / `sm_86`, `LLAMA_TRELLIS_EP=1`)**:
  - **All-in-One (`6× V100 16GB + 2× RTX 3090 24GB`, `144 GiB` VRAM, `KTR3 106.97 GiB` 100% Zero-SSD + Unsloth MIT `DSpark Q8_0` + Auto-Bypass + BF16 Vision + Grouped-Expert)**: **`52.60 tok/s`** Code (`84.5%`), **`56.11 tok/s`** Sequence (`96.2%`), **`67.44 tok/s`** Vision Chart JSON (`100.0%`, `pp 206.3 tok/s`, 4/4 exact), **`29.69 tok/s`** Vision Camera Panel JA (`pp 197.4 tok/s`, exact OCR), **`218.2 tok/s`** 629-tok prefill, **`29.74–30.43 tok/s`** EN/JA prose (Auto-Bypass).
  - **Pure AR (`KTR2` `106.79 GiB` Zero-SSD + Host-DRAM Engram)**: **`35.54 tok/s`** mean / **`41.20 tok/s`** peak. Turnkey scripts are also included for `4× V100 32GB + 2× RTX 3090 24GB` (`176 GiB` VRAM) and `4× V100 32GB` (`128 GiB` HBM2).

> **Scope**: This repository ships fixed pre-built 40-layer bitmaps (`configs/`), deterministic encoders (`encoder/`), CUDA kernels (`cuda/`), runtime hooks (`runtime/`), turnkey build/launch scripts (`scripts/`), and raw auditable benchmark JSON logs (`benchmarks/`). All routing statistics and bitmaps in this repository were independently measured on our own hardware under the MIT License. Rate-allocation search tooling is intentionally omitted.

---

## Verified Hardware Measurements

All benchmarks compare strictly against the **Official 4-bit MXFP4 Lossless** `DeepSeek-V4.1-Flash-1214` reference (`T=0`, pure autoregressive decoding, no speculative drafter).

### 1. Full 40-Layer Live `llama-server` Throughput (`DeepSeek-V4.1-Flash-1214`, `T=0`)

| Hardware Configuration | Format & Mode | Residency & Engram | Decode (`tg`) | Peak Decode | Prefill (`pp`) | MoE SSD / Prompt | Swap | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM) — All-in-One** | **`KTR3` (`106.97 GiB`, 9/9 blks) + `DSpark Q8_0` + Vision + Grouped** | **100% Zero-SSD MoE** (`384/384` EP) + NVMe Engram (`O_DIRECT`) | **`52.60`** Code / **`56.11`** Seq / **`29.7–30.4`** EN·JA | **`67.44 tok/s`** *(Vision JSON, 100%)* | **`197.4–218.2 tok/s`** *(234–629 tok)* | **`0.000 GB`** | `4 MiB` | Verified ([log](benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json)) |
| **`1× DGX Spark` (`128 GB` UMA, `GB10`) — All-in-One** | **`KTR3` (`97.44 GiB`, 9/9 blks) + `DSpark Q8_0` + Vision + Grouped** | `88.5 GiB` pinned + Grouped-Expert + Auto-Bypass (`384/384` unpruned) | **`32.78`** Code / **`36.69`** Seq / `13.8–16.8` EN·JA | **`38.03 tok/s`** *(Vision JSON, 100%)* | **`62.0–105.9 tok/s`** *(234–629 tok)* | Hybrid tail (`~9 GiB` cold) | **`0 B`** (`4.4 GiB` free) | Verified ([log](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json)) |
| **`1× DGX Spark` (`128 GB` UMA, `GB10`) — Pure AR** | **`KTR3` (`97.44 GiB`, 9/9 blks, 2.195b weighted / 1.477b unweighted)** | **100% Zero-SSD MoE** (`384/384` resident) + local NVMe Engram (`O_DIRECT`) | **`19.95 tok/s`** | **`20.25 tok/s`** | **`86.7–101.7 tok/s`** *(Grouped 512: **`132.6`**)* | **`0.000 GB`** *(Engram `0.049–0.069 GB`)* | **`0 B`** | Verified ([log](benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json)) |
| `1× DGX Spark` (`128 GB` UMA, `GB10`) — Pure AR | `KTR2` (`106.79 GiB`, 1.6875b stored) | Hybrid `98 GiB` UMA (`337/384` pinned, 99.6% hit) + local NVMe Trellis & Engram | `18.84 tok/s` | `19.47 tok/s` | `41.5–57.3 tok/s` | `~0.4–1.0 GB` | `0 B` | Verified |
| `6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM) — Pure AR | `KTR2` (`106.79 GiB`, EP + Shared-Expert Overlap) | **100% Zero-SSD** (`384/384`) + Host-DRAM Engram | **`35.54 tok/s`** | **`41.20 tok/s`** | **`111.4–263.5 tok/s`** | **`0.000 GB`** | `< 4 MiB` | Verified |
| `6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM) — Pure AR | `KTR2` (`106.79 GiB`, Pipeline Parallel PP=8) | **100% Zero-SSD** (`384/384`) + Host-DRAM Engram | `26.24 tok/s` | `26.69 tok/s` | `78.1–86.3 tok/s` | `0.000 GB` | `< 4 MiB` | Verified |
| `6× V100 16GB` (`96 GiB` HBM2) — Pure AR | `KTR2` (`106.79 GiB`, Hybrid `68 GiB` HBM2) | `221/384` HBM2 + Host RAM Page Cache + local NVMe Engram | `13.31 tok/s` | `14.76 tok/s` | `13.9–20.9 tok/s` | Host RAM / NVMe | `< 1 MiB` | Verified |
| `4× V100 32GB + 2× RTX 3090 24GB` (`176 GiB` VRAM) | `KTR3` (`106.97 GiB`, 9/9 blks, 2.385b weighted) | Same `sm_70;sm_86` EP + Host-DRAM Engram path (`~48 GiB` VRAM headroom) | — | — | — | `0.000 GB` (design) | — | Supported target (untested on-site) |
| `4× V100 32GB` (`128 GiB` HBM2) | `KTR3` (`97.44 GiB`) or `KTR2` (`106.79 GiB`) | Same `sm_70` EP + Host-DRAM Engram path | — | — | — | `0.000 GB` (design) | — | Supported target (untested on-site) |
| `2× DGX Spark` (`256 GB` UMA, `200GbE` QSFP) | `KTR3` (`106.97 GiB` or `97.44 GiB`) | Full Zero-SSD MoE + `~130+ GB` headroom for long context / optional drafter | — | — | — | `0.000 GB` (design) | — | Architecture target (untested on-site) |

### 1b. Per-Task Breakdown: `1× DGX Spark` vs `6× V100 + 2× RTX 3090` All-in-One (`KTR3` + `DSpark Q8_0` + Auto-Bypass + BF16 Vision + Grouped-Expert)

Both systems run the identical 8-task suite (`T=0`, `--spec-type draft-dspark --spec-draft-n-max 4`, `LLAMA_DSPARK_AUTO_BYPASS=1`, `LLAMA_TRELLIS_GROUPED_BATCH=1`, causal `deepseek41v` BF16 Vision `--mmproj`, all `384/384` experts unpruned, 100% MIT assets):
- **`1× DGX Spark`**: `KTR3 97.44 GiB` (`CACHE_GB=88.5`), peak `113 / 117 GiB`, `4.4 GiB` free, **`Swap = 0 B`** ([raw log](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json)).
- **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM)**: `KTR3 106.97 GiB` **100% Zero-SSD EP** (`3090 #1`: `21.7/24.6 GiB`, `3090 #2`: `19.7/24.6 GiB`, `6× V100`: `14.7/16.4 GiB`), NVMe `O_DIRECT` Engram ([raw log](benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json)).

| Task | Kind | `1× DGX Spark` `pp` / `tg` (`accept`) | `6× V100 + 2× 3090` `pp` / `tg` (`accept`) | Output Verification |
|---|---|---:|---:|---|
| `Code_Python` | Text | `38.8` / **`32.78 tok/s`** (`87.5%`) | `68.7` / **`52.60 tok/s`** (`84.5%`) | Clean Python `merge_intervals` + docstring |
| `Sequence_Math` | Text | `54.1` / **`36.69 tok/s`** (`96.2%`) | `78.9` / **`56.11 tok/s`** (`96.2%`) | Exact 25 Fibonacci numbers + recurrence |
| `Long_Prefill_512` (`629 tok`) | Text | **`105.9`** / `22.36 tok/s` (`75.0%`) | **`218.2`** / **`51.39 tok/s`** (`75.0%`) | Exact (`Six routed experts per layer...`) |
| `EN_Tech` | Text (Auto-Bypass) | `41.3` / `16.82 tok/s` (`37.5%` → AR) | `76.9` / **`29.74 tok/s`** (`41.7%` → AR) | Exact 4-sentence explanation |
| `JA_Science` | Text (Auto-Bypass) | `34.7` / `15.43 tok/s` (`2/4` → AR) | `82.3` / **`30.21 tok/s`** (`0/0` AR) | Accurate 3-sentence Rayleigh explanation |
| `JA_Chat` | Text (Auto-Bypass) | `34.1` / `13.81 tok/s` (`0/0` AR) | `89.7` / **`30.43 tok/s`** (`0/0` AR) | Natural Japanese response |
| `Vision_Camera_Panel_JA` (`234 tok`) | **BF16 Vision (PNG)** | **`62.0`** / **`18.98 tok/s`** (`53.8%`) | **`197.4`** / **`29.69 tok/s`** (`25.0%` → AR) | Exact `GATE B2 \| PLATFORM 3`, `24.5 C`, `10:45 AM`, `ALARM OFF`, `POWER ON`, `STATUS: NORMAL`, red circle & green square |
| `Vision_Chart_JSON` (`249 tok`) | **BF16 Vision (PNG)** | **`81.1`** / **`38.03 tok/s`** (`100.0%`) | **`206.3`** / **`67.44 tok/s`** (`100.0%`) | Exact `{"cpu": 42, "gpu": 88, "mem": 65, "disk": 31}` |

*Notes*:
- *Why `JA_Science` / `JA_Chat` run at `13.8–15.4 tok/s` on `1× DGX Spark` All-in-One vs `19.95 tok/s` Pure AR (and `30.2–30.4 tok/s` on Orchestra 8-GPU EP): on `1× DGX Spark`, co-residing `7.43 GiB` DSpark Q8_0 + `0.91 GiB` BF16 Vision reduces pinned KTR3 from `97.44 GiB` (`100%` Zero-SSD) to `88.5 GiB` (`~9 GiB` cold tail on NVMe). On `6× V100 + 2× 3090` (`144 GiB` VRAM), all `106.97 GiB` of KTR3 + Spine + DSpark + Vision stay 100% Zero-SSD in VRAM simultaneously, so Auto-Bypass delivers full `30.2–30.4 tok/s` Japanese Pure AR alongside `52.6–67.4 tok/s` DSpark!*
- *`LLAMA_DSPARK_AUTO_BYPASS=1` is mathematically lossless (standard rejection sampling): `common_speculative_process()` continues running at `T=1` (`<0.4 ms/tok`) so `ctx_dft`'s 128-token SWA cache stays 100% synchronized across probes and multi-turn switches. Image inputs (`batch.embd != nullptr`) are exempt from Japanese text fast-path bypass so Vision OCR / JSON stays accelerated.*
- *`LLAMA_TRELLIS_GROUPED_BATCH=1` (opt-in) groups tokens hitting the same expert into `<= 4`-token tiles (`rel_l2 = 1.0e-07` vs CPU FP64 across `sm_121a`, `sm_86`, and `sm_70`, zero register spills) across all three runtime paths (Full-Resident GPU grouper, Hybrid LRU multi-wave, Multi-GPU EP).*

---

### 2. 48-Probe Multi-Domain Accuracy vs Official 4-bit MXFP4 Lossless (`n_probs = 64`)

Evaluated across 6 domains × 8 probes (`jp_nuance`, `jp_logic`, `math`, `code`, `systems`, `clinical_sci`, all 48 probes included with zero exclusions):

| Target vs Official 4-bit MXFP4 Lossless | Top-1 Exact | Top-5 Containment | Top-10 Containment | Mean KL (`nats`) | Median KL (`nats`) | P90 KL (`nats`) | Raw Log |
|---|---:|---:|---:|---:|---:|---:|---|
| **`KTR3` `97.44 GiB` Zero-SSD (`1× DGX Spark`)** | **`38/48` (`79.2%`)** | **`47/48` (`97.9%`)** | **`47/48` (`97.9%`)** | **`0.3097`** | **`0.0854`** | **`0.7376`** | [`probes48_ktr3_mit_97g_zerossd_gb10.json`](benchmarks/probes48_ktr3_mit_97g_zerossd_gb10.json) |
| `KTR2` `106.79 GiB` (`1× DGX Spark`) | `40/48` (`83.3%`) | `48/48` (`100.0%`) | `48/48` (`100.0%`) | `0.3422` | `0.1172` | `0.7729` | [`probes48_trellis_gb10.json`](benchmarks/probes48_trellis_gb10.json) |
| `KTR2` `106.79 GiB` (`8-GPU EP`) | `39/48` (`81.2%`) | `48/48` (`100.0%`) | `48/48` (`100.0%`) | `0.3358` | `0.1150` | `0.7582` | [`probes48_trellis_8gpu_ep.json`](benchmarks/probes48_trellis_8gpu_ep.json) |
| Official 4-bit MXFP4 Lossless (Reference) | `48/48` | `48/48` | `48/48` | `0.0000` | `0.0000` | `0.0000` | [`probes48_lossless_ref.json`](benchmarks/probes48_lossless_ref.json) |

**How to read these metrics**:
- `KL(Ref || Cand)` measures full next-token distribution divergence across the top-64 probabilities (`0.0` = identical distribution). `KTR3` `97.44 GiB` reduces Mean KL (`0.3422 -> 0.3097`, `-9.5%`) and Median KL (`0.1172 -> 0.0854`, `-27.1%`) relative to `KTR2` `106.79 GiB` while using `9.35 GiB` less memory.
- `Top-1` measures exact first-token string identity. On `KTR3` `97.44 GiB`, 6 of the 10 Top-1 differences are formatting/whitespace variants where both outputs carry the same answer (e.g., `**` vs `送`/`謙`, ` **` vs ` NaCl`/` mitochondria`, `\ufeff` vs ` Paris`, `\u200b` vs ` launch`). Category breakdown: `jp_logic` `8/8 (mean KL 0.0455)`, `math` `7/8 (0.1953)`, `code` `6/8 (0.4283)`, `systems` `6/8 (0.2696)`, `jp_nuance` `6/8 (0.3630)`, `clinical_sci` `5/8 (0.5567)`.
- All 6 full-generation responses (`jp_nuance_keigo`, `jp_nuance_subtle_diff`, `jp_logic_knights`, `math_modular`, `rust_code_lru`, `en_systems_roofline`) are saved verbatim with raw token IDs and timing in [`benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json`](benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json).

**Reproduce the 48-probe audit locally in 1 second**:

```bash
python3 benchmarks/eval_kl_top1_lossless_vs_trellis.py \
  --compare benchmarks/probes48_lossless_ref.json \
            benchmarks/probes48_ktr3_mit_97g_zerossd_gb10.json
```

---

### 3. Standalone Gate-1 Numerical Verification (vs CPU FP64)

| Hardware | Kernel Gate-1 `rel_l2` | Grouped-Expert Gate-1 (`G=1..4`) | Full 40L Pipeline Runtime Gate-1 | Bus-Priority / Auto-Bypass Gate-1 |
|---|---|---|---|---|
| **NVIDIA GB10 (`sm_121a`)** | `1.05e-07` | **`1.04e-07`** (`0 B` spills; 1L `T=256: 1.81x`, `T=512: 1.97x`) | `2.67e-07` (`12.91 ms/tok` GPU-direct) | Bus-Prio 5/5 PASS (`0.0e+00`) · Auto-Bypass 6/6 PASS |
| **RTX 3090 (`sm_86`)** | `1.04e-07` | **`1.04e-07`** (`0 B` spills; 1L `T=256: 1.38x`, `T=512: 1.49x`) | Verified (8-GPU EP) | Auto-Bypass 6/6 PASS |
| **Tesla V100 (`sm_70`)** | `1.04e-07` | **`1.05e-07`** (`0 B` spills; 1L `T=256: 1.18x`, `T=512: 1.35x`) | `2.51e-07` (`12.37 ms/tok` GPU-direct) | Supported (`sm_70`) |
| **Multi-GPU EP (`6× V100 + 2× 3090`)** | `2.59e-07` | Verified Live (`67.44 tok/s` peak, `218.2 tok/s` pp) | `2.59e-07` (`8.63 ms/tok` 2-worker EP) | Auto-Bypass 6/6 PASS (Live `30.43 tok/s` JA AR) |

---

## Repository Layout

```text
.
├── install_ktr4_dgx_spark.sh                    # [CURRENT] 1x DGX Spark (sm_121a) KTR4 setup + 12/12 Gate-1 + llama-server build
├── install_ktr4_v100_32g_3090.sh                # [CURRENT] V100xN + RTX 3090xN (sm_70;sm_86) KTR4 setup + 12/12 Gate-1 + build
├── legacy/                                      # Archived KTR2/KTR3 installers & launch scripts (install_gb10.sh, install_v100.sh, etc.)
├── configs/
│   ├── bitmap_ktr3_97g_zerossd.json             # 100% MIT KTR3 map (97.44 GiB, 9/9 blks, 2.195b weighted)
│   ├── bitmap_ktr3_107g_ep.json                 # 100% MIT KTR3 map (106.97 GiB, 9/9 blks, 2.385b weighted)
│   ├── bitmap_flagship_106g.json                # Legacy KTR2 map (106.79 GiB, 1.6875b stored)
│   ├── ds41_1214.jinja                          # DeepSeek-V4.1-Flash-1214 chat template (minja-compatible)
│   ├── ds41_vocab_auto_lut.bin                  # Precompiled O(1) GPU vocab flags for opt-in automaton
│   └── build_ds41_vocab_auto_lut.py             # Deterministic generator for ds41_vocab_auto_lut.bin from GGUF
├── cuda/
│   ├── kisn_trellis_v3_l10.cuh                  # KTR3 per-block mixed-rate (1.00b..3.00b) CUDA GEMV + Grouped-Expert GEMM + FWHT
│   ├── kisn_universal_automaton.cuh             # Opt-in GPU-resident margin/vocab automaton (default OFF)
│   ├── kisn_trellis_v2_l10.cuh                  # Legacy KTR2 unified v=2 CUDA GEMV
│   ├── test_ktr3_gate1.cu                       # Standalone KTR3 kernel & automaton Gate-1 verifier
│   ├── test_ktr3_grouped_gate1.cu               # Standalone Grouped-Expert KTR3 (G=1..4, FullResident & HybridLRU) Gate-1 verifier
│   ├── test_bus_prio_gate1.cu                   # Standalone P0/P1 bus-priority Gate-1 verifier
│   └── test_kisn_trellis_v2.cu                  # Legacy KTR2 Gate-1 & PRNG microbenchmark
├── runtime/
│   ├── kisn_ktr4_ecc.h                          # Opt-in KTR4 (ECC-KTR4) Margin-Lock + n-gram + Dynamic Policy + Adapter header
│   ├── test_kisn_ktr4_ecc.cpp                   # Gate-1 CPU unit test (12/12 invariants, -Wall -Wextra -Werror) for KTR4
│   ├── kimi_v7_rdma_proto.h                     # Optional RDMA/TCP protocol header for remote exact-pack backing
│   ├── kimi_v7_rdma_client.h                    # Optional RDMA/TCP client header (compiles without libibverbs by default)
│   ├── kisn_trellis_v3_runtime.cuh              # Unified KTR2/KTR3 runtime (64 MiB stream load, Grouped-Expert, EP, LRU, BUS_PRIO)
│   ├── kisn_trellis_v2_runtime.cuh              # Compatibility include forwarding to kisn_trellis_v3_runtime.cuh
│   ├── kisn_dspark_autobypass.h                 # Opt-in lossless DSpark adaptive Pure-AR Auto-Bypass controller
│   ├── test_kisn_dspark_autobypass.cpp          # Gate-1 CPU unit test (6/6 invariants) for Auto-Bypass
│   └── test_runtime_roundtrip.cu                # Full-pipeline Gate-1 verifier
├── encoder/
│   ├── ktr3_codec.py                            # KTR3 Warp-SOA codec + CUDA Viterbi L=10 + --reuse-dir support
│   ├── encode_ktr3_from_bitmap.py               # Deterministic 40-layer KTR3 encoder from configs/bitmap_ktr3_*.json
│   ├── trellis_v2_codec.py                      # Legacy KTR2 codec
│   └── encode_from_bitmap.py                    # Legacy KTR2 encoder
├── scripts/
│   ├── setup_venv.sh                            # Python venv setup (PyTorch + NumPy)
│   ├── build_llama_ktr3.sh                      # Idempotent KTR3/KTR4 llama-server CMake builder (`sm_121a` / `sm_70;sm_86`)
│   ├── build_ktr4_gb10.py                       # Portable `--patch-llama-src` KTR4 hook patcher & isolated GB10 overlay builder
│   ├── run_ds41_ktr4_bench.py                   # DS41 KTR4 8-query error-repair & Pure AR/DSpark benchmark harness
│   ├── run_ds41_ktr4_allinone_8task.py          # DS41 KTR4 All-in-One 8-task (DSpark + BF16 Vision + Grouped) benchmark harness
│   ├── build_autobypass_lib_gb10.py             # Non-destructive Auto-Bypass overlay builder for libllama-common
│   ├── build_mtmd_deepseek41v_gb10.py           # ABI-safe causal deepseek41v BF16 Vision backport builder for libmtmd
│   ├── bench_ktr3_dspark_vision_autobypass.py   # End-to-end Text + Long Prefill + Camera/Vision PNG verifier
│   ├── run_server_dgx_spark.sh                  # [CURRENT] 1x DGX Spark KTR4/KTR3 launcher (`LLAMA_KTR4_ECC=1` auto-wires exact overlay)
│   └── run_server_ktr4_4xv100_32g_2x3090.sh     # [CURRENT] V100xN + RTX 3090xN (Zero-SSD EP + DRAM Engram + KTR4 Exact Overlay) launcher
└── benchmarks/
    ├── bench_ktr4_lowbit_ar_nvme_v3_fullpre.json # KTR4 v3 Pure AR 15.64 tok/s + 5/5 error repairs (1x DGX Spark local NVMe, Swap=0 B)
    ├── bench8_ktr4_dspark_vision_v31_nvme_gb10.json # KTR4 v3.1 All-in-One 35.93 tok/s Vision JSON / 29.10 Seq (1x DGX Spark, Swap=0 B)
    ├── ktr4_v31_std_eval_results.json           # KTR4 v3.1 GSM8K (19/20, 20/20 math-exact), AIME24 (3/5), LCB (5/6) full outputs
    ├── ktr4_v32_aime_lcb_diag.json              # KTR4 v3.2 (cap=256) AIME24 #2 PASS (4,028 tok) & LCB #4 PASS (6/6) full outputs
    ├── ktr4_4arm_ablation_summary.json          # Controlled 4-arm Exact Prefill x Decode Exact ablation summary (+ armA..D raw logs)
    ├── ppl_ktr4_lowbit_wikitext2_32x512.log     # Honest 1-tok AR WikiText-2 PPL (32x512): KTR4 4.4938 vs KTR3 6.1610
    ├── ppl_ktr4_lowbit_slice125k_5x512.log      # Honest 1-tok AR Naktong slice125k PPL (5x512): KTR4 9.5439 vs KTR3 13.7658
    ├── ktr3_97g_wikitext2_ppl_64x512.log        # KTR3 baseline WikiText-2 PPL log ([32]=6.1610, [64]=8.2580)
    ├── ppl_diag_slice125k.log                   # KTR3 baseline Naktong slice125k PPL log (13.7658)
    ├── bench_ktr3_ar_nvme_suite.json            # KTR3 19.59 tok/s baseline on the identical 8-query suite (verbatim pre-repair errors)
    ├── probes48_ktr4_full_ar.json               # KTR4 full 48-probe log (Top-1 43/48, Top-5 48/48 100%, mean KL 0.191)
    ├── eval_kl_top1_lossless_vs_trellis.py      # 48-probe KL / Top-1 / Top-5 / Top-10 evaluator & JSON comparator
    ├── bench_lossless_vs_trellis.py             # 6-prompt full-generation benchmark harness
    ├── probes48_lossless_ref.json               # Official 4-bit MXFP4 Lossless reference log
    ├── probes48_ktr3_mit_97g_zerossd_gb10.json  # KTR3 97.44 GiB Zero-SSD GB10 48-probe log
    ├── bench6_ktr3_mit_97g_zerossd_gb10.json    # KTR3 97.44 GiB Zero-SSD GB10 6-prompt verbatim log
    ├── bench8_ktr3_dspark_vision_grouped_gb10.json # KTR3 + DSpark Q8_0 + Auto-Bypass + BF16 Vision + Grouped GB10 log
    ├── bench8_ktr3_dspark_vision_grouped_orch_8gpu.json # KTR3 107G Zero-SSD + DSpark + Vision + Grouped 6xV100+2x3090 log
    ├── probes48_trellis_gb10.json               # KTR2 106.79 GiB GB10 48-probe log
    ├── probes48_trellis_8gpu_ep.json            # KTR2 106.79 GiB 8-GPU EP 48-probe log
    └── ds41_self_routing_counts_100k_mit.json   # Independent 102,368-token MIT multi-domain routing counts
```

---

## Quick Start

### 1. `1× NVIDIA DGX Spark` (`128 GB` UMA, `GB10`, `sm_121a`) — `KTR4` / `KTR3`

Place the official GGUF shards (`$HOME/ds41_1214_gguf/`), the `97.44 GiB` KTR3 pack (`$HOME/ds41_1214_ktr3_97g/`), the Exact 4-bit MXFP4 pack (`$HOME/ds41_1214_exact_pack/`), and the Engram shards `00043/00044` (`$HOME/engram/ds41_1214/`) on local internal NVMe SSD.

```bash
# 1. Setup venv, run 12/12 KTR4 + 6/6 Auto-Bypass + GB10 GPU Gate-1, and build KTR4 llama-server:
./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src

# 2. Launch llama-server with KTR4 enabled (Local NVMe Exact Overlay, Swap = 0 B):
LLAMA_KTR4_ECC=1 \
SERVER_BIN=./build-ktr4-gb10/llama/bin/llama-server \
LIB_DIR=./build-ktr4-gb10/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_97g \
EXACT_PACK_DIR=$HOME/ds41_1214_exact_pack \
H64_STUB_DIR=$HOME/ds41_1214_meta_h64_stub \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_dgx_spark.sh
```

Set `LLAMA_KTR4_ECC=0` for pure Zero-SSD `KTR3`, or `ENABLE_WEBUI=1 HOST=0.0.0.0` to expose the built-in browser chat UI on your LAN.

### 2. `V100×N + RTX 3090×N` Standalone PC (`sm_70;sm_86`)

```bash
# KTR4 (verified on real CUDA 12.4 sm_70;sm_86 silicon — 12/12 KTR4 + 6/6 Auto-Bypass + all GPU Gate-1):
./install_ktr4_v100_32g_3090.sh --llama-src /path/to/llama-src

# Launch KTR4 (100% Zero-SSD KTR3 EP + Host-DRAM Engram + 32 GiB Host-DRAM Exact-4bit MXFP4 Overlay):
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
SERVER_BIN=./build-ktr4-v100-3090/llama/bin/llama-server \
LIB_DIR=./build-ktr4-v100-3090/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_107g \
EXACT_PACK_DIR=$HOME/ds41_1214_exact_pack \
H64_STUB_DIR=$HOME/ds41_1214_meta_h64_stub \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_ktr4_4xv100_32g_2x3090.sh
```

*(Older KTR2/KTR3 installers & scripts are archived under [`legacy/`](legacy/).)*

### 3. Deterministic Encoding (`trellis-L00..39.bin`)

```bash
source .venv-gb10/bin/activate   # or .venv-ktr3/bin/activate
python3 encoder/ktr3_codec.py --gate1

# Encode 97.44 GiB Zero-SSD (for 1x DGX Spark) or 106.97 GiB EP (for Multi-GPU / 2x Spark):
CUDA_VISIBLE_DEVICES=0 python3 encoder/encode_ktr3_from_bitmap.py \
  --bitmap configs/bitmap_ktr3_97g_zerossd.json \
  --pack-dir /path/to/mxfp4_pack_dir \
  --out-dir $HOME/ds41_1214_ktr3_97g \
  --layers 0-39
```

Pass `--trace-dir /path/to/calibration_trace` for activation-covariance LDLQ, and `--reuse-dir /path/to/previous_ktr3_dir` to reuse unchanged `(layer, expert, block, mode)` payloads bit-for-bit.

---

## Binary Format (`KTR3`, v3)

Each `trellis-LXX.bin` file begins with a 32,768-byte fixed header:
- `magic = 0x4B545233` (`"KTR3"`), `version = 3`, `layer_idx`, `n_experts = 384`, `hidden_dim = 5120`, `ffn_dim = 2304`, `block_neurons = 256`, `n_blocks = 9`, `fwht_in_size = 1024`, `fwht_mid_size = 256`
- `expert_pin_flag[384]`: `255..0` descending resident-pin priority
- `block_modes[384][9]`: per-block bit-width code (`10` = 1.00b, `15` = 1.50b, `20` = 2.00b, `25` = 2.50b, `30` = 3.00b)
- `expert_offsets[385]`: 256-byte aligned payload byte offsets (`expert_offsets[384] == file_size`)

Each expert payload contains a 256-byte header (including the 256-neuron block permutation metadata) followed by 256-byte aligned Warp-SOA blocks `[W1_b | W3_b | W2_b]`.

---

## Acknowledgments

Routing-frequency-guided per-expert rate allocation was inspired by [akakeishin's DS41-1214 expert routing frequency analysis](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781). All routing counts (`benchmarks/ds41_self_routing_counts_100k_mit.json`) and resulting bitmaps in this repository were independently measured on our own hardware.

## License

MIT License. See [LICENSE](LICENSE). Code, configs, and benchmark logs only; no model weights are distributed.
