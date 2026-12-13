# KISNnoichigeki (`V7` / `v6.6.1`)

**Open-source MIT patches and inference architectures for running frontier sparse MoE models — `Kimi-K3.1-Pro` (2.78T, `V7`) and `DeepSeek-V4.1` (552B, `V6.6.1`) / `LingSante-3.1-flash` (560B) — on Single-Node Unified Memory workstations (`Swap = 0 B`, pure code — zero redistributed model weights).**

*単一 **NVIDIA DGX Spark / ThinkStation PGX（128 GB GB10、`Swap = 0 B`）** を中心に、2.78T（`V7`: Kimi-K3.1-Pro）および 552B / 560B 級フロンティア MoE モデルを実用速度で動かす完全 MIT 推論キット＆パッチ集です。*

> **🆕 `V7` Release (`kimi-k31-pro-gb10/`, Single 128 GB `GB10` + Remote NVMe Backing):** *Nothing new, scientifically — no new model architecture; an experiment in inference systems engineering.* Runs all 93 layers of **2.78T `Kimi-K3.1-Pro`** on a single `GB10` (`41.66 GiB` `balanced` Spine + `5,217` 2-bit SQ2 Hot Experts = `45.17 GiB` + Sparse Top-256 CPU INT8 Markov + C++ Product Automaton + State-Adaptive MoE Routing + 100GbE RoCEv2 cold backing; **`Swap = 0 B` snapshot**, original `v1` checks **`10/10` Dev / `4/5` Held-Out**, stricter post-hoc `v2` checks **`9/10` Dev / `3/5` Held-Out** [supporting-explanation factual errors disclosed], Prose `8.25` arith / `7.11` agg / `11.81` peak `tok/s`, All-10 Decode `5.77` agg, Prefill-inclusive E2E `2.14 tok/s`; multi-GPU `8× V100` edition will be added later) → **[`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md)**.

---

## 🧭 Choose Your Architecture / ハードウェア別ガイド

| Hardware / Architecture | Status | Headline Verified Result (`Swap = 0 B`) | Dedicated Guide |
|---|---|---|---|
| **🟢 Single DGX Spark / ThinkStation PGX (`1× GB10`, 128 GB UMA)** | **Primary Focus (`V6.6.1`)** | **`Lossless Greedy Speculative Decoding`** (`100/100` unseen Track A `32,386` raw tok + `10/10` Track C `1,573` raw tok `0/0/0`, `92/92` adv wrong-drafts, `9/9` KV `128..32K` **0-bit** after Bug #5 fix, `40/40` het `6×40L` **0-bit**, `6/6` official parity) · `V6.5.1` non-det peak `25.86`/`29.82` + Live `+2.89 GiB` Shrink PASS | **[Single DGX Spark Guide](docs/architectures/SINGLE_DGX_SPARK.md)** · **[🆕 V6.6.1 Lossless Certification](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md)** · [V6.6 Oracle Audit](docs/V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md) · [V6.5.1 Report](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) |
| **🧪 Dual / Multi-DGX Spark (`2×+ GB10`, 200GbE QSFP)** | **`alpha code — untested on 2× Sparks`** | Same-Brain Twin Spark Testbed (`loopback 5/5 PASS`, zero 2-Spark speeds claimed — seeking community testers) + `200GbE RDMA Pool` & `streamd` RFCs | **[Dual DGX Spark Testbed & RFCs](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md)** |
| **🍎 Apple Silicon Mac (`64 GB+` UMA) & Mac + Spark 2-Box** | **Verified (`V5.1`–`V6.1`)** | **Standalone `64 GB` M1 Max Metal E2E**: `6.14` avg / `8.78` pk (`5/5 PASS`) · **2-Box Mac 4-bit 30B ↔ Spark 4-bit 552B**: **`35.4–40.4 tok/s`** (`4/4` HumanEval, `4/4` GSM8K; `15/16` relaxed / `16/16` strict v5.1) | **[Apple Silicon & 2-Box Guide](docs/architectures/APPLE_SILICON_AND_2BOX.md)** |
| **🩺 Medical Multimodal (`LingSante-3.1-flash` 560B on 1× Spark)** | **Verified (`V6.1`)** | Step-by-step beginner install + 560B clinical architecture | **[かんたん導入ガイド（初心者向け）](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md)** · [Architecture](docs/LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md) |
| **🆕 Single DGX Spark (`1× GB10`) + Remote NVMe — `Kimi-K3.1-Pro` (2.78T)** | **Verified (`V7`, MIT code)** | *Nothing new, scientifically — inference systems experiment.* `balanced` Spine (`41.66 GiB`) + `5,217` 2-bit SQ2 (`45.17 GiB`) + Sparse Top-256 Markov + C++ Product Automaton + State-Adaptive Routing + RoCEv2 cold backing (**`10/10` Dev checks**, **`4/5` Held-Out checks**, Prose `8.25` arith / `7.11` agg / `11.81` peak `tok/s`, E2E `2.14 tok/s`, host `Swap = 0 B` snapshot; V100 edition coming later) | **[`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md)** |
| **📦 Discrete Multi-GPU PC / PC SSD Streaming & 2.78T RoCEv2** | **Specialized Archive (`V1`–`V5`)** | Legacy/specialized tracks (`2× RTX 3090`, `9× V100` DP, 2.78T `Kimi-K3.1-Pro` 100GbE RoCEv2) — separated cleanly from DGX Spark docs | **[Discrete PC & 2.78T Archive](docs/architectures/DISCRETE_PC_AND_2.78T_ROCE_ARCHIVE.md)** |

---

## 🟢 Primary Focus: Single Gen4 DGX Spark (`V6.6.1`, 552B `DeepSeek-V4.1`, `B = 1`, `Swap = 0 B`)

> [!IMPORTANT]
> **Lossless Greedy Speculative Decoding for Ultra-Low-Bit MoE Models (`V6.6.1`):**
> *Algorithmically equivalent to greedy autoregressive decoding, with experimentally verified token-exact parity against the same quantized target (`Swap = 0 B`).*
> - **Exp #1 (100 Unseen Prompts Raw Token IDs):** Track A (`M=0` 2-bit H64-VQ, `max_tokens=512`) **`100/100` (`32,386` raw tokens, `token_mm=0, seq_mm=0, eos_mm=0`, 95% 1-sided UCB `2.95%`)** + Track C (`M=-1` Pure 4-bit MXFP4, `max_tokens=256`) **`10/10` (`1,573` raw tokens, `0/0/0`)** ([JSON](benchmarks/kisn-v6-kit/results/v661_gb10_exp1_100prompts_tokids.json)).
> - **Exp #2 (Adversarial Wrong-Draft Matrix, `K=1..7 × 7` patterns):** **`92/92 PASS`** (`46/46` Track A + `46/46` Track C, `595` forced rollbacks, `0` token mismatches, `0` logit bit diffs) ([JSON](benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)).
> - **Exp #3a (KV-Cache & DSV4 Multi-Step Rollback `128..32,768` + Bug #5 Fix):** Fixed `src/llama-kv-cache-dsv4.cpp` multi-step rollback snapshot plane shift (`prev_plane = rollback + (d - n_seq_tokens)`) → **`9/9 PASS` (`0` pre-boundary & `0` post-rollback bit diffs across `127|128` through `32767|32768`)** ([JSON](benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)).
> - **Exp #3b (Heterogeneous 6-Input All-6-Position 40-Layer MoE Audit):** **`40/40` layers (`7,372,800` floats/track), `0` bit diffs** on BOTH Track A & Track C.
> - **Exp #4 (Formal Proof & Scope):** 5-condition inductive proof of greedy AR equivalence for Track A & Track C (`T = 0.0`, `EXACT_T1=1`). Track B (`Hybrid M=256` batch-union), Crossword `R689` Relaxed, `T > 0`, and 2-bit-vs-4-bit quantization fidelity remain explicitly outside the Lossless Greedy claim: **[`V6.6.1 Certification Report`](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md)** · **[`V6.6 Oracle Fix Report`](docs/V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md)**.

### Lossless Claim Scope Matrix (`V6.6.1` DeepSeek-V4.1 vs. `V7` Kimi-K3.1-Pro)

| Mode / Release | Lossless Greedy Claim? | Scope & Technical Boundary |
|---|:---:|---|
| **`V6.6.1` Track A** (`H64-VQ M=0 Strict`, `T=0.0`, `EXACT_T1=1`) | **✅ Yes** *(vs. 2-bit target)* | Verified `100/100` (`32,386` tok `0/0/0`), `92/92` adv, `9/9` KV, `40/40` het; does **not** claim lossless quantization vs. 4-bit/FP16 |
| **`V6.6.1` Track B** (`Hybrid M=256` shared batch-union Top-M) | **❌ No** | Sequential `P1==P2: 6/6`, but batch-union Top-M depends on sibling tokens in `T > 1` batch |
| **`V6.6.1` Track C** (`Pure MXFP4 Strict`, `T=0.0`, `EXACT_T1=1`) | **✅ Yes** *(vs. 4-bit target)* | Verified `10/10` (`1,573` tok `0/0/0`), `46/46` adv, `40/40` het |
| **`V6.6.1` Crossword `R689` Relaxed** (`top_k=5, margin=2.0`) | **❌ No** | Intentionally relaxes Top-1 acceptance; excluded by definition |
| **`V6.6.1` Stochastic Sampling (`Temperature > 0`)** | **❌ No** | Requires separate distribution-preserving rejection-sampling verification |
| **`V7` Kimi-K3.1-Pro (2.78T, Single GB10)** | **❌ No** *(approximate)* | Uses 2-bit SQ2, State-Adaptive Routing, `cache_bias`, and State-Dependent Crossword (`AR vs Tree: 7/24`, `first_diff=3`) |

### Official 6-Prompt Single Gen4 DGX Spark Benchmark (`V6.6` Exact Target Parity vs. `V6.5.1`, `max_tokens = 256`, Greedy `T = 0.0`, `Swap = 0 KiB`)

| Arm (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, Warm Pass 2) | **6-Prompt Agg Dec** | **Peak Dec** | **True E2E** | Determinism / Target Parity | Raw JSON & Notes |
|---|---:|---:|---:|---|---|
| **🆕 `V6.6` Track A: 2-bit H64-VQ + 2-bit SD DSpark (`EXACT_T1=1`, Single-Pass)** | **`22.86 tok/s`** (`AR`: `22.32`) | **`26.21`** (`python_code`) | **`21.14 tok/s`** | **`AR==DSpark: 6/6`, `P1==P2: 6/6`** | [`v66_gb10_trackA_official6_parity.json`](benchmarks/kisn-v6-kit/results/v66_gb10_trackA_official6_parity.json) (`46.7%` acc, `+60.1%` vs 6-pass `14.28`, `Swap=0 B`) |
| **🆕 `V6.6` Track B: Hybrid `M=256` (Top-11.1% 4-bit MXFP4 + 2-bit tail, `EXACT_T1=1`)** | **`5.90 tok/s`** (`3.53` cold) | `6.90` | **`5.10 tok/s`** | **`AR P1==P2: 6/6`** *(was nondet)* | [`v66_gb10_trackBC_official6_parity.json`](benchmarks/kisn-v6-kit/results/v66_gb10_trackBC_official6_parity.json) (**Fixes `en_science` → `~85–88 °C` & `jp_logic` → pure Japanese**, `5/6` natural EOG) |
| **🆕 `V6.6` Track C: Pure 4-bit MXFP4 (`M=-1`, Unmodified 4-bit Experts, `EXACT_T1=1`)** | `4.00` (`AR`) / `2.35` (`SD`) | `4.77` | `3.25` / `2.08` | **`AR==DSpark: 6/6`, `P1==P2: 6/6`** | [`v66_gb10_trackBC_official6_parity.json`](benchmarks/kisn-v6-kit/results/v66_gb10_trackBC_official6_parity.json) (`en_science ~88 °C`, pure Japanese; SD proves exact 4-bit parity, not Gen4 speedup) |
| **🆕 `V6.6` 40-Layer 4-Bit Oracle Hidden + 8-Prompt (`6 Official + 2 Holdout`) Audit** | — | — | — | **`40/40` layers & `8/8` prompts `0` bit diffs** | [`v66_gb10_40L_4bit_oracle_audit.json`](benchmarks/kisn-v6-kit/results/v66_gb10_40L_4bit_oracle_audit.json) (`0` outlier layers; `KL(4b\|\|2b) 0.603 → KL(4b\|\|M256) 0.293`, `-51.5%`) |
| `V6.5.1` Arm 2 (`EXACT_T1=0`, Dynamic Elastic UMA + 2-bit SD DSpark, non-det) | `25.45 tok/s` | `28.33` | `23.83 tok/s` | `AR==DSpark: 2/6` (`ev=0`) | [`v651_gb10_official6_dynamic_uma_dspark.json`](benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) + Live `+2.89 GiB` Shrink PASS (`20.11 tok/s`) |
| `V6.5.1` Arm 3 (`EXACT_T1=0`, Dynamic Elastic UMA + 2-bit SD DSpark + Crossword `R689`) | `25.86 tok/s` | `29.82` | `23.97 tok/s` | Relaxed `top_k=5, margin=2.0` (`ev=0`) | [`v651_gb10_official6_dynamic_uma_dspark.json`](benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) (`python_code 29.24`, `math_proof 29.82`) |
| *Community Ref: STBLarge (Author-reported, 1× **Gen5** FE PM9E1 `11.4 GiB/s`, **unmodified 4-bit MXFP4**)* | *`20.80 tok/s`* | *`29.80`* | *—* | *SSD stream* | *Different hardware (Gen5 vs Gen4) & precision (Exact MXFP4 vs H64-VQ) — see [honest comparison](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#3-humble-apples-to-apples-comparison-vs-stblarge-stblabs).* |

![KISNnoichigeki V6.5.1 Single Gen4 DGX Spark Comparison & Live Zero-Swap Shrink Proof](docs/KISNnoichigeki_V651_Single_Spark_Comparison.png)

> [!NOTE]
> **Transparent Corrections & External Audit Fixes (2026-12-12 — Struck Through, Not Erased):**
> 1. **`~~100% Lossless~~` → `Strict Top-1 Acceptance against H64-VQ Target`:** Empirical outputs do not support `"100% Lossless"` because target weights are lossy `1.59–2.0 BPW` `H64-VQ`, and even against Arm 0 (`T=1` `H64-VQ` AR), Arm 2 matched verbatim on **`2/6` prompts** (`math_proof`, `gsm8k_word`) and diverged on **`4/6`** due to batch-vs-`T=1` FP variance (including `en_science`'s `70–75 °C` slip).
> 2. **`R689` Grammar Guard Hardened (`apply_crossword_relaxed_r689_v651.py`):** Upgraded from `~~!grammar_first~~` to **`gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first`** so post-sampling/lazy JSON/tool-call grammars and reasoning budgets can never be bypassed.
> 3. **V6 `4,508`-Token KV Rollback Root Cause & Gate Fix (`kisn_v6_self_crossword.cpp`):** Fixed the loose `eff_gate = min(0.9999, base_cos - 0.02)` bug and traced the `cos = 0.99914557` drift to `llama-kv-cache-dsv4.cpp` single-batch vs. multi-step `T=1` `seq_rm` (`V6.5.1` single-batch verify is unaffected; details in [V6.5.1 Report](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#2-verified-single-gen4-dgx-spark-1-gb10-official-6-prompt-benchmark-swap--0-kib) & [V6.1 Audit Addendum](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md#32-v602-integrity-hardening-55-cold-start-regression-66-cross-precision-kv-rollback-matrix--real-filled-context-4k61k-needle-in-a-haystack)).
> 4. **Self-Distillation Split & Capacity Ablation:** Confirmed `HOLDOUT_EVERY = 10` prompt-level holdout in `dspark_data_r768.py`; noted a dedicated fixed-`83 GiB` standard-LRU control as future work to isolate capacity vs. 2-Bit CLOCK under forced eviction.

> **Bonus ("おまけ") — Zero-Swap Dynamic Elastic UMA Pool (Opt-In OFF by Default):**
> Requires explicit `LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1` (UMA-only; disabled on discrete PCIe GPUs). Reserves virtual address space (`0 B` boot RSS), auto-grows into idle `MemAvailable`, and sheds unpinned cold experts via inward OS-page-aligned `madvise(MADV_DONTNEED)` (**0 bytes written to SSD**, `96.7%` verified `VmRSS` drop on GB10 ARM64) when another desktop app needs RAM. Always run [`patches/gb10/test_dynamic_elastic_lru_v651.cpp`](patches/gb10/test_dynamic_elastic_lru_v651.cpp) on your target kernel first.

---

### 30-Second Single-Spark Install Kit & `V6.6` Parity Quickstart (Inspect Script Before Running)

```bash
# 1. Generate & inspect install bundle (now wires V6.6 patch & Gate 1 self-test when LLAMA_SRC_DIR is set)
cd benchmarks/kisn-v6-kit
python3 kisn_v6_installer.py --interactive --emit-bundle --install-dir ./my-kisn-v6
cat ./my-kisn-v6/install_kisn_v6.sh && bash ./my-kisn-v6/install_kisn_v6.sh

# 2. Apply V6.6 Oracle parity & quantization-boundary fixes directly to llama.cpp + unit_gpu sources
python3 ../../patches/gb10/apply_v66_oracle_parity_fixes.py --self-test
python3 ../../patches/gb10/apply_v66_oracle_parity_fixes.py --llama-src /path/to/llama.cpp --unit-gpu /path/to/unit_gpu.cu
# Rebuild llama.cpp, then run with LLAMA_KISN_EXACT_T1_MATCH=1 for 100% Observed Target Parity.
```

> *Note: 著者の環境では ThinkStation PGX に外部ファンを使用しています。その他の環境での高効率な GPU 運用の熱的影響は未検証のため、環境次第で `--quiet` オプションをご利用ください。*

---

## 📂 Repository Map & Version Archive

- **[`patches/gb10/`](patches/gb10/)** — Single-Spark (`GB10`) C++/CUDA patches (`apply_v66_oracle_parity_fixes.py` [5 bugs incl. Bug #5 DSV4 rollback], `verify_v661_exp2_exp3_gb10.cpp`, `test_v66_det_i64_superaccum.cu`, `audit_v66_40L_4bit_oracle.cpp`, `kisn_v651_dynamic_elastic_pool.cuh`, `apply_dynamic_elastic_lru_v651.py`, `test_dynamic_elastic_lru_v651.cpp`, `apply_crossword_relaxed_r689_v651.py`, `ds41_crossword_v53.cpp`).
- **[`scripts/`](scripts/)** — Pure MIT self-distillation (`dspark_v651_2bit_self_distill.py`), official `mtp.*` exporter, Dual Spark alpha testbed (`kisn_twin_spark_testbed.py`), and telemetry UI (`kisn_visualizer.py`).
- **[`benchmarks/kisn-v6-kit/`](benchmarks/kisn-v6-kit/README.md)** — Universal V6/V6.1 install kit + all verified raw JSON logs (GB10 & Apple Silicon Metal).
- **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** & **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** — Original ideas vs. upstream foundations (`llama.cpp`, `io_uring`, GCLOCK, MTP) and contributor guide.

<details>
<summary><b>📚 Full Chronological Version Archive (`V6.6.1 → V1`) & Papers (click to expand)</b></summary>

| Version | Dedicated Page | Focus |
|---|---|---|
| **🆕 V6.6.1** | [`V6.6.1: Lossless Greedy Speculative Decoding Certification & Bug #5 Multi-Step KV Fix`](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) | Exp #1 (`100` unseen Track A `32,386` tok + `10` Track C `1,573` tok `0/0/0`), Exp #2 (`92/92` adv), Exp #3a (`9/9` KV `128..32K` 0-bit + Bug #5 fix), Exp #3b (`40/40` het `6×40L` 0-bit), Exp #4 inductive proof |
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

MIT License — see [`LICENSE`](LICENSE). Original source code, patches, and scripts only; no model weights are distributed. Users must obtain any third-party model and drafter weights separately and comply with their respective licenses (such as the NVIDIA Open Model Agreement and the Kimi-K3.1-Pro License for `Kimi-K3.1-Pro` V7).
