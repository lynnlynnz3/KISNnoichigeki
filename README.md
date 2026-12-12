# KISNnoichigeki (`v6.5.1`)

**Open-source MIT patches and inference architectures for running 500B+ frontier sparse MoE models (`DeepSeek-V4.1` 552B, `LingSante-3.1-flash` 560B) on Unified Memory workstations (`Swap = 0 B`, pure code — zero redistributed model weights).**

*単一 **NVIDIA DGX Spark / ThinkStation PGX（128 GB GB10、`Swap = 0 B`）** を中心に、552B / 560B 級フロンティア MoE モデルを実用速度で動かす完全 MIT パッチ＆推論キットです。ハードウェア構成ごとにドキュメントを分離しています。*

---

## 🧭 Choose Your Architecture / ハードウェア別ガイド

| Hardware / Architecture | Status | Headline Verified Result (`Swap = 0 B`) | Dedicated Guide |
|---|---|---|---|
| **🟢 Single DGX Spark / ThinkStation PGX (`1× GB10`, 128 GB UMA)** | **Primary Focus (`V6.5.1`)** | **`25.45` avg / `28.33` pk** (~~Lossless~~ Strict Top-1 vs H64-VQ DSpark) · **`25.86` avg / `29.82` pk** (+ Crossword `R689`) on 552B `DeepSeek-V4.1` (`ev=0`) · **Bonus Live `+2.89 GiB` Shrink PASS** | **[Single DGX Spark Guide](docs/architectures/SINGLE_DGX_SPARK.md)** · [V6.5.1 Report](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) |
| **🧪 Dual / Multi-DGX Spark (`2×+ GB10`, 200GbE QSFP)** | **`alpha code — untested on 2× Sparks`** | Same-Brain Twin Spark Testbed (`loopback 5/5 PASS`, zero 2-Spark speeds claimed — seeking community testers) + `200GbE RDMA Pool` & `streamd` RFCs | **[Dual DGX Spark Testbed & RFCs](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md)** |
| **🍎 Apple Silicon Mac (`64 GB+` UMA) & Mac + Spark 2-Box** | **Verified (`V5.1`–`V6.1`)** | **Standalone `64 GB` M1 Max Metal E2E**: `6.14` avg / `8.78` pk (`5/5 PASS`) · **2-Box Mac 4-bit 30B ↔ Spark 4-bit 552B**: **`35.4–40.4 tok/s`** (`4/4` HumanEval, `4/4` GSM8K; `15/16` relaxed / `16/16` strict v5.1) | **[Apple Silicon & 2-Box Guide](docs/architectures/APPLE_SILICON_AND_2BOX.md)** |
| **🩺 Medical Multimodal (`LingSante-3.1-flash` 560B on 1× Spark)** | **Verified (`V6.1`)** | Step-by-step beginner install + 560B clinical architecture | **[かんたん導入ガイド（初心者向け）](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md)** · [Architecture](docs/LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md) |
| **📦 Discrete Multi-GPU PC / PC SSD Streaming & 2.78T RoCEv2** | **Specialized Archive (`V1`–`V5`)** | Legacy/specialized tracks (`2× RTX 3090`, `9× V100` DP, 2.78T `Kimi-K3.1-Pro` 100GbE RoCEv2) — separated cleanly from DGX Spark docs | **[Discrete PC & 2.78T Archive](docs/architectures/DISCRETE_PC_AND_2.78T_ROCE_ARCHIVE.md)** |

---

## 🟢 Primary Focus: Single Gen4 DGX Spark (`V6.5.1`, 552B `DeepSeek-V4.1`, `B = 1`, `Swap = 0 B`)

![KISNnoichigeki V6.5.1 Single Gen4 DGX Spark Comparison & Live Zero-Swap Shrink Proof](docs/KISNnoichigeki_V651_Single_Spark_Comparison.png)

### Official 6-Prompt Single Gen4 DGX Spark Benchmark (`max_tokens = 256`, Greedy `T = 0.0`, `Swap = 0 KiB`)

| Arm (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, Warm Pass 2) | **6-Prompt Agg Dec** | **Peak Dec** | **True E2E** | LRU Evictions | Raw JSON & Notes |
|---|---:|---:|---:|---:|---|
| **Arm 0: 2-bit H64-VQ AR Baseline (Static `80 GiB`, no drafter)** | `22.15 tok/s` | `23.13` | `20.86 tok/s` | `ev = 0` | [`v651_gb10_official6_dynamic_uma_dspark.json`](benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) (`avail 15.6 GiB`) |
| **Arm 1 *(Negative Control)*: Static `80 GiB` + 2-bit SD DSpark** | `12.03 tok/s` | `19.06` | `10.34 tok/s` | `ev = 7,055` | Speculative LRU thrashing while `6.7 GiB` RAM sat idle! |
| **🆕 Arm 2: `V6.5.1` Dynamic Elastic UMA + 2-bit SD DSpark (~~100% Lossless~~ Strict Top-1 Acceptance against H64-VQ Target)** | **`25.45 tok/s`** (`+14.9%` vs AR, **`+111.5%`** vs Arm 1) | **`28.33`** | **`23.83 tok/s`** | **`ev = 0`** (`13` grows) | `48.5%` acc (`python_code 63.6%`), `2/6` exact text match vs `T=1` AR (see correction below), `avail 4.0 GiB`, **+ Live `+2.89 GiB` Shrink PASS (`20.11 tok/s`, `Swap=0 B`)** |
| **🆕 Arm 3: `V6.5.1` Dynamic Elastic UMA + 2-bit SD DSpark + Crossword `R689`** | **`25.86 tok/s`** (`+16.7%` vs AR) | **`29.82`** | **`23.97 tok/s`** | **`ev = 0`** (`11` grows) | `top_k=5, margin=2.0`, `python_code 29.24`, `math_proof 29.82`, `avail 4.4 GiB`, **`Swap=0 B`** |
| *Community Ref: STBLarge (Author-reported, 1× **Gen5** FE PM9E1 `11.4 GiB/s`, **unmodified 4-bit MXFP4**)* | *`20.80 tok/s`* | *`29.80`* | *—* | *SSD stream* | *Different hardware (Gen5 vs Gen4) & precision (Exact MXFP4 vs 1.59–2.0 BPW H64-VQ) — see [honest comparison](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#3-humble-apples-to-apples-comparison-vs-stblarge-stblabs).* |

> [!NOTE]
> **Transparent Corrections & External Audit Fixes (2026-12-12 — Struck Through, Not Erased):**
> 1. **`~~100% Lossless~~` → `Strict Top-1 Acceptance against H64-VQ Target`:** Empirical outputs do not support `"100% Lossless"` because target weights are lossy `1.59–2.0 BPW` `H64-VQ`, and even against Arm 0 (`T=1` `H64-VQ` AR), Arm 2 matched verbatim on **`2/6` prompts** (`math_proof`, `gsm8k_word`) and diverged on **`4/6`** due to batch-vs-`T=1` FP variance (including `en_science`'s `70–75 °C` slip).
> 2. **`R689` Grammar Guard Hardened (`apply_crossword_relaxed_r689_v651.py`):** Upgraded from `~~!grammar_first~~` to **`gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first`** so post-sampling/lazy JSON/tool-call grammars and reasoning budgets can never be bypassed.
> 3. **V6 `4,508`-Token KV Rollback Root Cause & Gate Fix (`kisn_v6_self_crossword.cpp`):** Fixed the loose `eff_gate = min(0.9999, base_cos - 0.02)` bug and traced the `cos = 0.99914557` drift to `llama-kv-cache-dsv4.cpp` single-batch vs. multi-step `T=1` `seq_rm` (`V6.5.1` single-batch verify is unaffected; details in [V6.5.1 Report](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#2-verified-single-gen4-dgx-spark-benchmark-1-gb10-552b-swap--0-kib) & [V6.1 Audit Addendum](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md#32-v602-integrity-hardening-55-cold-start-regression-66-cross-precision-kv-rollback-matrix--real-filled-context-4k61k-needle-in-a-haystack)).
> 4. **Self-Distillation Split & Capacity Ablation:** Confirmed `HOLDOUT_EVERY = 10` prompt-level holdout in `dspark_data_r768.py`; noted a dedicated fixed-`83 GiB` standard-LRU control as future work to isolate capacity vs. 2-Bit CLOCK under forced eviction.

> **Bonus ("おまけ") — Zero-Swap Dynamic Elastic UMA Pool (Opt-In OFF by Default):**
> Requires explicit `LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1` (UMA-only; disabled on discrete PCIe GPUs). Reserves virtual address space (`0 B` boot RSS), auto-grows into idle `MemAvailable`, and sheds unpinned cold experts via inward OS-page-aligned `madvise(MADV_DONTNEED)` (**0 bytes written to SSD**, `96.7%` verified `VmRSS` drop on GB10 ARM64) when another desktop app needs RAM. Always run [`patches/gb10/test_dynamic_elastic_lru_v651.cpp`](patches/gb10/test_dynamic_elastic_lru_v651.cpp) on your target kernel first.

---

### 30-Second Single-Spark Install Kit Quickstart (Inspect Script Before Running)

```bash
cd benchmarks/kisn-v6-kit
python3 kisn_v6_installer.py --interactive --emit-bundle --install-dir ./my-kisn-v6
cat ./my-kisn-v6/install_kisn_v6.sh && bash ./my-kisn-v6/install_kisn_v6.sh
```

> *Note: 著者の環境では ThinkStation PGX に外部ファンを使用しています。その他の環境での高効率な GPU 運用の熱的影響は未検証のため、環境次第で `--quiet` オプションをご利用ください。*

---

## 📂 Repository Map & Version Archive

- **[`patches/gb10/`](patches/gb10/)** — Single-Spark (`GB10`) C++/CUDA patches (`kisn_v651_dynamic_elastic_pool.cuh`, `apply_dynamic_elastic_lru_v651.py`, `test_dynamic_elastic_lru_v651.cpp`, `apply_crossword_relaxed_r689_v651.py`, `ds41_crossword_v53.cpp`).
- **[`scripts/`](scripts/)** — Pure MIT self-distillation (`dspark_v651_2bit_self_distill.py`), official `mtp.*` exporter, Dual Spark alpha testbed (`kisn_twin_spark_testbed.py`), and telemetry UI (`kisn_visualizer.py`).
- **[`benchmarks/kisn-v6-kit/`](benchmarks/kisn-v6-kit/README.md)** — Universal V6/V6.1 install kit + all verified raw JSON logs (GB10 & Apple Silicon Metal).
- **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** & **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** — Original ideas vs. upstream foundations (`llama.cpp`, `io_uring`, GCLOCK, MTP) and contributor guide.

<details>
<summary><b>📚 Full Chronological Version Archive (`V6.5.1 → V1`) & Papers (click to expand)</b></summary>

| Version | Dedicated Page | Focus |
|---|---|---|
| **🆕 V6.5.1** | [`V6.5.1: Dynamic Elastic UMA, 2-Bit SD DSpark, Crossword R689 & Dual Spark`](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) | Single Gen4 Spark `25.45–25.86` avg / `29.82` pk (`ev=0`), Live `+2.89 GiB` Shrink PASS, Dual Spark alpha testbed & RFCs |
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

MIT License — see [`LICENSE`](LICENSE). Pure code, patches, and scripts only; no model weights are distributed.
