# KISNnoichigeki `V6` Series (`V6.6.2`–`V6.1`) — `DeepSeek-V4.1` (552B) & `LingSante-3.1-flash` (560B)

← [Repository Home](../README.md) · [`V7` Edition (`Kimi-K3.1-Pro` 2.78T on Single GB10)](../kimi-k31-pro-gb10/README.md)

---

## 🟢 Primary Focus: Single Gen4 DGX Spark (`V6.6.1`, 552B `DeepSeek-V4.1`, `B = 1`, `Swap = 0 B`)

> [!IMPORTANT]
> **Lossless Greedy Speculative Decoding for Ultra-Low-Bit MoE Models (`V6.6.1`):**
> *Algorithmically equivalent to greedy autoregressive decoding, with experimentally verified token-exact parity against the same quantized target (`Swap = 0 B`).*
> - **Exp #1 (100 Unseen Prompts Raw Token IDs):** Track A (`M=0` 2-bit H64-VQ, `max_tokens=512`) **`100/100` (`32,386` raw tokens, `token_mm=0, seq_mm=0, eos_mm=0`, 95% 1-sided UCB `2.95%`)** + Track C (`M=-1` Pure 4-bit MXFP4, `max_tokens=256`) **`10/10` (`1,573` raw tokens, `0/0/0`)** ([JSON](../benchmarks/kisn-v6-kit/results/v661_gb10_exp1_100prompts_tokids.json)).
> - **Exp #2 (Adversarial Wrong-Draft Matrix, `K=1..7 × 7` patterns):** **`92/92 PASS`** (`46/46` Track A + `46/46` Track C, `595` forced rollbacks, `0` token mismatches, `0` logit bit diffs) ([JSON](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)).
> - **Exp #3a (KV-Cache & DSV4 Multi-Step Rollback `128..32,768` + Bug #5 Fix):** Fixed `src/llama-kv-cache-dsv4.cpp` multi-step rollback snapshot plane shift (`prev_plane = rollback + (d - n_seq_tokens)`) → **`9/9 PASS` (`0` pre-boundary & `0` post-rollback bit diffs across `127|128` through `32767|32768`)** ([JSON](../benchmarks/kisn-v6-kit/results/v661_gb10_exp2_exp3_certified.json)).
> - **Exp #3b (Heterogeneous 6-Input All-6-Position 40-Layer MoE Audit):** **`40/40` layers (`7,372,800` floats/track), `0` bit diffs** on BOTH Track A & Track C.
> - **Exp #4 (Formal Proof & Scope):** 5-condition inductive proof of greedy AR equivalence for Track A & Track C (`T = 0.0`, `EXACT_T1=1`). Track B (`Hybrid M=256` batch-union), Crossword `R689` Relaxed, `T > 0`, and 2-bit-vs-4-bit quantization fidelity remain explicitly outside the Lossless Greedy claim: **[`V6.6.1 Certification Report`](V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md)** · **[`V6.6 Oracle Fix Report`](V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md)**.

### `V6.6.1` Lossless Claim Scope Matrix

| Mode (`V6.6.1` DeepSeek-V4.1) | Lossless Greedy Claim? | Scope & Technical Boundary |
|---|:---:|---|
| **Track A** (`H64-VQ M=0 Strict`, `T=0.0`, `EXACT_T1=1`) | **✅ Yes** *(vs. 2-bit target)* | Verified `100/100` (`32,386` tok `0/0/0`), `92/92` adv, `9/9` KV, `40/40` het; does **not** claim lossless quantization vs. 4-bit/FP16 |
| **Track B** (`Hybrid M=256` shared batch-union Top-M) | **❌ No** | Sequential `P1==P2: 6/6`, but batch-union Top-M depends on sibling tokens in `T > 1` batch |
| **Track C** (`Pure MXFP4 Strict`, `T=0.0`, `EXACT_T1=1`) | **✅ Yes** *(vs. 4-bit target)* | Verified `10/10` (`1,573` tok `0/0/0`), `46/46` adv, `40/40` het |
| **Crossword `R689` Relaxed** (`top_k=5, margin=2.0`) | **❌ No** | Intentionally relaxes Top-1 acceptance; excluded by definition |
| **Stochastic Sampling (`Temperature > 0`)** | **❌ No** | Requires separate distribution-preserving rejection-sampling verification |

*(Note: The separate [`V7` Kimi-K3.1-Pro 2.78T](../kimi-k31-pro-gb10/README.md) edition is an approximate non-lossless 2-bit pipeline and is explicitly outside `V6.6.1` Lossless Greedy claims.)*

### Official 6-Prompt Single Gen4 DGX Spark Benchmark (`V6.6` Exact Target Parity vs. `V6.5.1`, `max_tokens = 256`, Greedy `T = 0.0`, `Swap = 0 KiB`)

| Arm (`1× Gen4 GB10`, 552B `DeepSeek-V4.1`, Warm Pass 2) | **6-Prompt Agg Dec** | **Peak Dec** | **True E2E** | Determinism / Target Parity | Raw JSON & Notes |
|---|---:|---:|---:|---|---|
| **🆕 `V6.6` Track A: 2-bit H64-VQ + 2-bit SD DSpark (`EXACT_T1=1`, Single-Pass)** | **`22.86 tok/s`** (`AR`: `22.32`) | **`26.21`** (`python_code`) | **`21.14 tok/s`** | **`AR==DSpark: 6/6`, `P1==P2: 6/6`** | [`v66_gb10_trackA_official6_parity.json`](../benchmarks/kisn-v6-kit/results/v66_gb10_trackA_official6_parity.json) (`46.7%` acc, `+60.1%` vs 6-pass `14.28`, `Swap=0 B`) |
| **🆕 `V6.6` Track B: Hybrid `M=256` (Top-11.1% 4-bit MXFP4 + 2-bit tail, `EXACT_T1=1`)** | **`5.90 tok/s`** (`3.53` cold) | `6.90` | **`5.10 tok/s`** | **`AR P1==P2: 6/6`** *(was nondet)* | [`v66_gb10_trackBC_official6_parity.json`](../benchmarks/kisn-v6-kit/results/v66_gb10_trackBC_official6_parity.json) (**Fixes `en_science` → `~85–88 °C` & `jp_logic` → pure Japanese**, `5/6` natural EOG) |
| **🆕 `V6.6` Track C: Pure 4-bit MXFP4 (`M=-1`, Unmodified 4-bit Experts, `EXACT_T1=1`)** | `4.00` (`AR`) / `2.35` (`SD`) | `4.77` | `3.25` / `2.08` | **`AR==DSpark: 6/6`, `P1==P2: 6/6`** | [`v66_gb10_trackBC_official6_parity.json`](../benchmarks/kisn-v6-kit/results/v66_gb10_trackBC_official6_parity.json) (`en_science ~88 °C`, pure Japanese; SD proves exact 4-bit parity, not Gen4 speedup) |
| **🆕 `V6.6` 40-Layer 4-Bit Oracle Hidden + 8-Prompt (`6 Official + 2 Holdout`) Audit** | — | — | — | **`40/40` layers & `8/8` prompts `0` bit diffs** | [`v66_gb10_40L_4bit_oracle_audit.json`](../benchmarks/kisn-v6-kit/results/v66_gb10_40L_4bit_oracle_audit.json) (`0` outlier layers; `KL(4b\|\|2b) 0.603 → KL(4b\|\|M256) 0.293`, `-51.5%`) |
| `V6.5.1` Arm 2 (`EXACT_T1=0`, Dynamic Elastic UMA + 2-bit SD DSpark, non-det) | `25.45 tok/s` | `28.33` | `23.83 tok/s` | `AR==DSpark: 2/6` (`ev=0`) | [`v651_gb10_official6_dynamic_uma_dspark.json`](../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) + Live `+2.89 GiB` Shrink PASS (`20.11 tok/s`) |
| `V6.5.1` Arm 3 (`EXACT_T1=0`, Dynamic Elastic UMA + 2-bit SD DSpark + Crossword `R689`) | `25.86 tok/s` | `29.82` | `23.97 tok/s` | Relaxed `top_k=5, margin=2.0` (`ev=0`) | [`v651_gb10_official6_dynamic_uma_dspark.json`](../benchmarks/kisn-v6-kit/results/v651_gb10_official6_dynamic_uma_dspark.json) (`python_code 29.24`, `math_proof 29.82`) |
| *Community Ref: STBLarge (Author-reported, 1× **Gen5** FE PM9E1 `11.4 GiB/s`, **unmodified 4-bit MXFP4**)* | *`20.80 tok/s`* | *`29.80`* | *—* | *SSD stream* | *Different hardware (Gen5 vs Gen4) & precision (Exact MXFP4 vs H64-VQ) — see [honest comparison](V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#3-humble-apples-to-apples-comparison-vs-stblarge-stblabs).* |

![KISNnoichigeki V6.5.1 Single Gen4 DGX Spark Comparison & Live Zero-Swap Shrink Proof](KISNnoichigeki_V651_Single_Spark_Comparison.png)

> [!NOTE]
> **Transparent Corrections & External Audit Fixes (2026-12-12 — Struck Through, Not Erased):**
> 1. **`~~100% Lossless~~` → `Strict Top-1 Acceptance against H64-VQ Target`:** Empirical outputs do not support `"100% Lossless"` because target weights are lossy `1.59–2.0 BPW` `H64-VQ`, and even against Arm 0 (`T=1` `H64-VQ` AR), Arm 2 matched verbatim on **`2/6` prompts** (`math_proof`, `gsm8k_word`) and diverged on **`4/6`** due to batch-vs-`T=1` FP variance (including `en_science`'s `70–75 °C` slip).
> 2. **`R689` Grammar Guard Hardened (`apply_crossword_relaxed_r689_v651.py`):** Upgraded from `~~!grammar_first~~` to **`gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first`** so post-sampling/lazy JSON/tool-call grammars and reasoning budgets can never be bypassed.
> 3. **V6 `4,508`-Token KV Rollback Root Cause & Gate Fix (`kisn_v6_self_crossword.cpp`):** Fixed the loose `eff_gate = min(0.9999, base_cos - 0.02)` bug and traced the `cos = 0.99914557` drift to `llama-kv-cache-dsv4.cpp` single-batch vs. multi-step `T=1` `seq_rm` (`V6.5.1` single-batch verify is unaffected; details in [V6.5.1 Report](V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md#2-verified-single-gen4-dgx-spark-1-gb10-official-6-prompt-benchmark-swap--0-kib) & [V6.1 Audit Addendum](versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md#32-v602-integrity-hardening-55-cold-start-regression-66-cross-precision-kv-rollback-matrix--real-filled-context-4k61k-needle-in-a-haystack)).
> 4. **Self-Distillation Split & Capacity Ablation:** Confirmed `HOLDOUT_EVERY = 10` prompt-level holdout in `dspark_data_r768.py`; noted a dedicated fixed-`83 GiB` standard-LRU control as future work to isolate capacity vs. 2-Bit CLOCK under forced eviction.

> **Bonus ("おまけ") — Zero-Swap Dynamic Elastic UMA Pool (Opt-In OFF by Default):**
> Requires explicit `LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1` (UMA-only; disabled on discrete PCIe GPUs). Reserves virtual address space (`0 B` boot RSS), auto-grows into idle `MemAvailable`, and sheds unpinned cold experts via inward OS-page-aligned `madvise(MADV_DONTNEED)` (**0 bytes written to SSD**, `96.7%` verified `VmRSS` drop on GB10 ARM64) when another desktop app needs RAM. Always run [`patches/gb10/test_dynamic_elastic_lru_v651.cpp`](../patches/gb10/test_dynamic_elastic_lru_v651.cpp) on your target kernel first.

---

## ⚡ 30-Second Single-Spark Install Kit (`V6.6.2` Auto-Path Fix) & `V6.6` Parity Quickstart

> **`V6.6.2` Installer Fix:** `kisn_v6_installer.py` now auto-resolves `unit_gpu_v6_h64vq_lru.cu`, `convert_h64vq_v6.py`, and `patches/gb10` directly from `benchmarks/kisn-v6-kit/` (replacing the stale internal `r870_v6_universal_engine` fallback message). All `V6.6.1` certification results remain unchanged.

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

## 📚 Other `V6` Guides & Reports

- **[Single DGX Spark Guide](architectures/SINGLE_DGX_SPARK.md)** · **[V6.6.1 Lossless Certification](V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md)** · **[V6.6 Oracle Audit](V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md)** · **[V6.5.1 Report](V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md)** · **[V6.1 Universal Kit](versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md)**
- **[Dual / Multi-DGX Spark Testbed & RFCs](DUAL_DGX_SPARK_TWIN_TESTBED.md)** (`alpha code — untested on 2× Sparks`)
- **[Apple Silicon Mac (`64 GB+`) & Mac + Spark 2-Box Guide](architectures/APPLE_SILICON_AND_2BOX.md)**
- **[Medical Multimodal (`LingSante-3.1-flash` 560B) かんたん導入ガイド](LINGSANTE_BEGINNER_INSTALL_GUIDE.md)** · **[Architecture](LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md)**
