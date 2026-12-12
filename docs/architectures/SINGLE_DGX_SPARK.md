# Architecture Track 1: Single NVIDIA DGX Spark / ThinkStation PGX (`1× GB10`, 128 GB UMA)

> **Primary Active Focus of `KISNnoichigeki` (`V6.6.1`, `Swap = 0 B`, Pure MIT Patches Only — Zero Weights Redistributed)**

This guide collects everything specific to running **552B `DeepSeek-V4.1-Flash-1017`** and **560B `LingSante-3.1-flash`** standalone on a **single 128 GB Unified Memory DGX Spark / ThinkStation PGX** (`117 GiB` usable UMA, `273 GB/s` LPDDR5X, `Swap = 0 B`).

![KISNnoichigeki V6.5.1 Single Gen4 DGX Spark Comparison & Live Zero-Swap Shrink Proof](../KISNnoichigeki_V651_Single_Spark_Comparison.png)

---

## 1. Verified Single-Spark Performance Summary (`B = 1`, `Swap = 0 KiB`)

| Mode (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, `Swap = 0 KiB`) | Avg Decode | Peak Decode | True E2E | Precision / Trade-off | Raw JSON & Full Report |
|---|---:|---:|---:|---|---|
| **🆕 `V6.6.1` Lossless Greedy Certification (Track A & Track C, `EXACT_T1=1` + Bug #5)** | `17.33` *(co-res)* / **`22.86`** *(warm)* | **`26.21 tok/s`** | `16.47` / **`21.14`** | **`Lossless Greedy Speculative Decoding`**: `100/100` unseen Track A (`32,386` tok) + `10/10` Track C (`1,573` tok) `0/0/0`; `92/92` adv drafts; **`9/9` KV `128..32K` 0-bit**; `40/40` het `6×40L` 0-bit | [`V6.6.1 Certification`](../V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) · [`Exp #1 JSON`](../../benchmarks/kisn-v6-kit/results/v661_gb10_exp1_100prompts_tokids.json) · [`Exp #2/#3 JSON`](../../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json) |
| **`V6.6` Track A: Single-Pass `EXACT_T1=1` + 2-Bit SD DSpark** | **`22.86 tok/s`** | **`26.21 tok/s`** | **`21.14 tok/s`** | **`100% Observed Target Parity`**: 1.59–2.0 BPW `H64-VQ`, **`AR==DSpark: 6/6`**, **`P1==P2: 6/6`** (`+60.1%` vs 6-pass `14.28`; `+0.3%` True E2E vs AR `21.08`) | [`v66_gb10_trackA_official6_parity.json`](../../benchmarks/kisn-v6-kit/results/v66_gb10_trackA_official6_parity.json) · [V6.6 Oracle Report](../V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md) |
| **🆕 `V6.6` Track B: Hybrid `M=256` (`EXACT_T1=1`, Q33.30 Superaccum)** | **`5.90 tok/s`** | `6.90 tok/s` | **`5.10 tok/s`** | Top-11.1% 4-bit MXFP4 + 2-bit tail, **`AR P1==P2: 6/6`**; fixes `en_science` → `~85–88 °C` & `jp_logic` → pure Japanese (`-51.5%` KL) | [`v66_gb10_trackBC_official6_parity.json`](../../benchmarks/kisn-v6-kit/results/v66_gb10_trackBC_official6_parity.json) · [40L Audit JSON](../../benchmarks/kisn-v6-kit/results/v66_gb10_40L_4bit_oracle_audit.json) |
| **🆕 `V6.6` Track C: Pure 4-bit MXFP4 (`M=-1`, `EXACT_T1=1`, Q33.30)** | `4.00` (`AR`) / `2.35` (`SD`) | `4.77 tok/s` | `3.25` / `2.08` | Unmodified 4-bit MXFP4, **`AR==DSpark: 6/6`**, **`P1==P2: 6/6`** (`en_science ~88 °C`, pure Japanese; SD proves exact 4-bit parity) | [`v66_gb10_trackBC_official6_parity.json`](../../benchmarks/kisn-v6-kit/results/v66_gb10_trackBC_official6_parity.json) · [V6.6 Oracle Report](../V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md) |
| **`V6.5.1` Dynamic Elastic UMA + 2-Bit SD DSpark + Crossword `R689` (`EXACT_T1=0`)** | **`25.86 tok/s`** | **`29.82 tok/s`** | **`23.97 tok/s`** | 1.59–2.0 BPW `H64-VQ` (`ev=0`), opt-in relaxed `top_k=5, margin=2.0` | [`v651_gb10_official6_dynamic_uma_dspark.json`](../../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) · [Report](../V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) |
| **`V6.5.1` Dynamic Elastic UMA + 2-Bit SD DSpark (`EXACT_T1=0`, non-det)** | **`25.45 tok/s`** | **`28.33 tok/s`** | **`23.83 tok/s`** | 1.59–2.0 BPW `H64-VQ` (`ev=0`), ~~strict lossless~~ strict top-1 verify (`2/6` exact match vs `T=1` AR — fixed to `6/6` in `V6.6`!) + live `+2.89 GiB` Shrink PASS (`20.11 tok/s`) | [`v651_gb10_official6_dynamic_uma_dspark.json`](../../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) · [Report](../V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) |
| **`V6.5.1` AR Baseline (Static 80 GiB, no drafter)** | `22.15 tok/s` | `23.13 tok/s` | `20.86 tok/s` | 1.59–2.0 BPW `H64-VQ` (`ev=0`, `0.1 MiB` NVMe/prompt) | [`v651_gb10_official6_dynamic_uma_dspark.json`](../../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) |
| **`V6.1` Everyday Full-RAM Standalone (`n_ctx=4096`, Std-16)** | `22.12 tok/s` | `22.68 tok/s` | `16.44 tok/s` | `1.59 BPW` `H64-VQ`, `16/16` Standard-16 PASS | [`v6_gb10_fullram_22tps_std16.json`](../../benchmarks/kisn-v6-kit/results/v6_gb10_fullram_22tps_std16.json) · [V6.1 Report](../versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md) |
| **`V6.0.2` Real Filled-Context `61,230` tok (`n_ctx=65536`)** | `4.82–9.66 tok/s` | `9.66 tok/s` | — | `4/4` Needle-in-a-Haystack verbatim recall · ~~`6/6`~~ `5/6` strict KV Rollback (`4,508`-tok multi-step `T=1` DSV4 state root cause disclosed `2026-12-12`; V6.5.1 single-batch verify unaffected) | [`v6_gb10_kv_rollback_and_filled64k.json`](../../benchmarks/kisn-v6-kit/results/v6_gb10_kv_rollback_and_filled64k.json) · [Audit Addendum](../versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md#32-v602-integrity-hardening-55-cold-start-regression-66-cross-precision-kv-rollback-matrix--real-filled-context-4k61k-needle-in-a-haystack) |
| **`V1` 4-Bit MXFP4 Local 8 KB NVMe (`R846a`, no H64-VQ)** | `14.59 tok/s` | `16.63 tok/s` | — | 4-bit MXFP4 SVD neuron-packed (`9/9` gold accuracy) | [GB10 Reproduction Guide](../REPRODUCTION_GB10.md) |
| *Community Ref: STBLarge (Author-reported, 1× **Gen5** FE PM9E1)* | *`20.80 tok/s`* | *`29.80 tok/s`* | *—* | *Unmodified 4-bit MXFP4 streamed at `11.4 GiB/s` (higher exact fidelity)* | [Honest Comparison](../V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#3-humble-apples-to-apples-comparison-vs-stblarge-stblabs) |

---

## 2. Core Single-Spark Patches & Guides

- **🆕 Full `V6.6.1` Lossless Greedy Speculative Decoding Certification (Exp #1–#4 + Bug #5 DSV4 Rollback Fix)**: [`docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md`](../V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md)
  - [`patches/gb10/verify_v661_exp2_exp3_gb10.cpp`](../../patches/gb10/verify_v661_exp2_exp3_gb10.cpp) · [`benchmarks/kisn-v6-kit/bench_v661_exp1_100prompts_tokids.py`](../../benchmarks/kisn-v6-kit/bench_v661_exp1_100prompts_tokids.py)
- **Full `V6.6` 4-Bit Oracle Hidden Audit & `6/6` Target-Parity Technical Report**: [`docs/V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md`](../V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md)
  - [`patches/gb10/apply_v66_oracle_parity_fixes.py`](../../patches/gb10/apply_v66_oracle_parity_fixes.py) · [`patches/gb10/test_v66_det_i64_superaccum.cu`](../../patches/gb10/test_v66_det_i64_superaccum.cu) · [`patches/gb10/audit_v66_40L_4bit_oracle.cpp`](../../patches/gb10/audit_v66_40L_4bit_oracle.cpp)
- **Full `V6.5.1` Technical Report & Honest Content Audit**: [`docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md`](../V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md)
- **Zero-Swap Dynamic Elastic UMA Pool (Bonus — Opt-In OFF by Default)**:
  - [`patches/gb10/kisn_v651_dynamic_elastic_pool.cuh`](../../patches/gb10/kisn_v651_dynamic_elastic_pool.cuh)
  - [`patches/gb10/apply_dynamic_elastic_lru_v651.py`](../../patches/gb10/apply_dynamic_elastic_lru_v651.py)
  - [`patches/gb10/test_dynamic_elastic_lru_v651.cpp`](../../patches/gb10/test_dynamic_elastic_lru_v651.cpp) *(Always run on your kernel before enabling `LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1`!)*
- **Crossword Relaxed Acceptance (`R689`, Opt-In, Hardened `2026-12-12`)**: [`patches/gb10/apply_crossword_relaxed_r689_v651.py`](../../patches/gb10/apply_crossword_relaxed_r689_v651.py) *(disables relaxation whenever `gsmpl->grmr != nullptr`, `gsmpl->rbudget != nullptr`, `grammar_first`, or EOG)*
- **7.5-Min 2-Bit Self-Distillation Pipeline (Pure MIT Scripts)**: [`scripts/dspark_v651_2bit_self_distill.py`](../../scripts/dspark_v651_2bit_self_distill.py) · [`scripts/deepseek41_dspark_export_official_r830.py`](../../scripts/deepseek41_dspark_export_official_r830.py)
- **Interactive 30-Second Install Kit**: [`benchmarks/kisn-v6-kit/README.md`](../../benchmarks/kisn-v6-kit/README.md)
- **Standalone 1× Spark 4-Bit MXFP4 + Local Drafter (`V5`)**: [`docs/SINGLE_DGX_SPARK_DS41_V5_INSTALL.md`](../SINGLE_DGX_SPARK_DS41_V5_INSTALL.md)
- **Medical 560B `LingSante-3.1-flash` on Single Spark**:
  - [🩺 Beginner Install Guide (JA)](../LINGSANTE_BEGINNER_INSTALL_GUIDE.md)
  - [🩺 560B Architecture & Technical Guide](../LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md)
