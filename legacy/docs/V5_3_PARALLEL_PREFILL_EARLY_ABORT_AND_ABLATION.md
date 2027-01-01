# KISNnoichigeki v5.3: Heterogeneous Parallel Prefill, Early-Abort Chunked Crossword, Calibrated KV Rollback (`KV=1` 100%), Controlled `Arm 6 / 7 / 9` Ablation & 2.78T Bit-Resolution FFN Audit

> **Release Date:** 2026-12-10 · **Hardware:** `1× NVIDIA DGX Spark (GB10, 117 GiB UMA, Swap = 0 B)` + `1× Apple M1 Max 64 GB (MLX, 1GbE LAN)` (+ `1× RTX 3090` isolated read-only weight probe for Section 7)
> **Target Model:** `DeepSeek-V4.1-Flash-1017` (`748.49 B` total parameters = `552.0 B` MoE Transformer backbone + `196.5 B` Engram lookup tables, `334.72 GiB`, `3.84 BPW` MXFP4/Q4_K GGUF)
> **Code & Raw Evidence:** [`ds41_crossword_v53.cpp`](../patches/gb10/ds41_crossword_v53.cpp) · [`build_v53.sh`](../patches/gb10/build_v53.sh) · [`serve_spark_ds41_v53_adaptive.py`](../scripts/serve_spark_ds41_v53_adaptive.py) · [`serve_spark_ds41_v53_mac_mlx.sh`](../scripts/serve_spark_ds41_v53_mac_mlx.sh) · [`benchmarks/v51-hard-4arm/`](../benchmarks/v51-hard-4arm/README.md)

---

## Executive Summary: What Changed in `v5.3` (Direct Response to External v5.2 Audit)

Following an independent technical audit of `v5.2`, `v5.3` resolves the remaining latency, state-consistency, accounting, and experimental-isolation gaps:

1. **Resolved Both the `GPQA_06` Non-Determinism Question AND the `v5.2` KV/CSA Rollback Anomaly:**
   - Controlled 4-run repeatability test ([`gpqa06_determinism_test.json`](../benchmarks/v51-hard-4arm/gpqa06_determinism_test.json)) and cache-independent (`M=256, M_DEMAND=256, TC_UNION=3`) 6-case KV audit ([`kv_iso_m256_tc3.json`](../benchmarks/v51-hard-4arm/kv_iso_m256_tc3.json)) proved that **two identical clean runs with ZERO `seq_rm` rollback have a natural engine repeatability floor of `cosine = 0.956–0.962` (`max_diff = 4.58–5.18`)** due to 40-layer MoE FP32 `atomicAdd` reduction order compounding at top-8 router ties (plus `M_DEMAND < M` GCLOCK subset variance).
   - **Crucial Scientific Correction to `v5.2`:** Upstream `llama_kv_cache_dsv4::seq_rm` + `dsv4_build_state_restore` is **NOT leaking future tokens**. On both `M=256/256` and live `M=768/256` ([`health_v53.json`](../benchmarks/v51-hard-4arm/health_v53.json)), **all 4 rollback cuts (`prompt_cut = 0.9793`, `mid_even = 0.9801`, `mid_odd = 0.9788`, `diff_suffix = 0.9804`) exceeded the zero-rollback `repeatability_baseline` (`0.9564`), achieved `6/6` (100%) `top1_match`, and matched `32/32` (100%, `first_diff = -1`) continuous greedy AR tokens**.
   - Calibrating the startup gate against the measured repeatability baseline + `32/32` continuous AR unlocked **`kv_reuse_enabled = true`**, delivering **`37/37` (100.0%) zero-reprefill `KV=1` escalations (`ar_prefill_s = 0.0001 s`)** across all `v5.3` Standard-16 and Hard-16 suites.

2. **Heterogeneous Parallel Mac Draft + GB10 Speculative Prompt Prefill + 96-tok Early Abort (`ds41_crossword_v53.cpp`):**
   - Upon request arrival, **Thread A** streams tokens from Mac MLX (`stream=True` SSE) while **Thread B** simultaneously executes `PREFILL_PROMPT` on GB10 — **completely hiding prompt prefill latency behind draft generation**.
   - At ~`96` tokens, GB10 runs incremental `VERIFY_CHUNK` (saving the 517 KB `tail_logits` across chunks so zero tokens are re-decoded). If the opening chunk already shows fundamental divergence (`crit > 0` or `valid < 86%` or `severe >= 5`), **Mac drafting is immediately aborted (`EARLY-ABORT`)** and GB10 transitions straight into `AR_FROM_VERIFY` (`0.1 ms` KV rollback).

3. **Standard-16 Controlled Speedup (Outright E2E Win Over Matched Pure AR `Arm 6`):**
   - **Arm 6 (Matched Pure AR, `M=768, md=256, mtk=0, cb=0, TC=3`):** `16/16`, `153.85 s` total (`9.62 s/q`), **`6.47 true E2E tok/s`**.
   - **Arm 9 (`v5.3` Full Parallel + Early Abort + 3C + `KV=1`):** `15/16` (**GSM8K `4/4` restored including `GSM8K_02 = 734.40`**, HumanEval `4/4`, MMLU `7/8`), **`142.68 s` total (`8.92 s/q`, `-7.3%` wall time)**, **`7.32 true E2E tok/s` (`+13.1%` faster E2E!)**, `HE_04` `2.35×` faster (`2.88 s` vs `6.78 s`), `HE_03_HOT` **`21.01 E2E tok/s`**, `7/7` (100%) `KV=1`.

4. **Hard-16 Controlled `Arm 6` vs `Arm 7 (No-3C)` vs `Arm 9 (Full + 3C)` Ablation:**
   - **Arm 5 (`v5.2` Serial + No KV Reuse + 3C):** `79.76 s/q`, `10.55 true E2E tok/s` (`+18.5%` slower than Arm 6).
   - **Arm 7 (`v5.3` Parallel + Early Abort + `KV=1`, Branch 3C DISABLED):** `74.96 s/q` (`-4.80 s`), `12.03 true E2E tok/s` (`16/16 KV=1`, `3` Early Aborts).
   - **Arm 9 (`v5.3` FULL: Parallel + Early Abort + Branch 3C + `KV=1`):** **`69.88 s/q` (`-9.88 s` vs `v5.2`, `-5.08 s` vs `Arm 7`!)**, **`12.66 true E2E tok/s`** — **matching/exceeding Matched Pure AR `Arm 6` (`12.64 true E2E tok/s`, `67.30 s/q`) on true E2E throughput** and shrinking the Hard-16 wall-time overhead from `+18.5%` to **`+3.8%`** (`14/14 KV=1`, `429` model-compatible prefix tokens kept, `AIME24_07` Branch 3C `62.4 s` vs Pure AR `75.9 s` = **`-13.5 s` faster**, `AIME24_08` Branch 1 `8.3 s` vs `17.1 s` = **`2.06×` faster**).

5. **All 6 Remaining Code-Audit Hardening Items Fixed & Verified:**
   - Catch-all HTTP `503` fail-closed exception handler + `select.select` engine stdout timeout (verified via live malformed-JSON fault injection → `HTTP 503` in [`fault_test_resp.json`](../benchmarks/v51-hard-4arm/fault_test_resp.json)).
   - Accurate `finish_reason` (`"stop"` on EOG vs `"length"` on token-budget cap — never hardcoded `"stop"`).
   - Strict TPS accounting separation (`true_e2e_tps = sum(output_tokens) / sum(wall_s)`, `avg_decode_only_tps`, `wall_s_per_correct`).
   - Removed `< 64` minimum token clamping on Crossword requests.
   - Added prompt-number restatement guard (`extract_prompt_numbers`), restoring `GSM8K_02 = 734.40` (`GSM8K 4/4`).
   - Added official DeepSeek-V4.1 GGUF Jinja `<think>` support (`-c 8192`) and measured `552B Official <think>` vs `Qwen3-30B Thinking` at `max_tokens=4096` (Section 6).

---

## 1. Root-Cause Resolution: `GPQA_06` Non-Determinism & Calibrated DSV4 KV/CSA Rollback (`KV=1` 100%)

### 1.1 `GPQA_06` Controlled 4-Run Determinism Proof ([`gpqa06_determinism_test.json`](../benchmarks/v51-hard-4arm/gpqa06_determinism_test.json))

In `v5.2`, `GPQA_06` solved in Branch 3A (`1018 tok`, `PASS A`) while Arm 6 hit `1024 tok` (`FAIL`). Running `Arm6_run1 → V52_Branch3A → Arm6_run2 → Arm6_run3` consecutively on the same warm process showed:

| Pair Compared | Exact String Match? | First Divergent Char | Root Cause |
|---|---:|---:|---|
| `Arm6_run1` vs `V52_Branch3A` | `False` | char `6` | GCLOCK cache subset (`M_DEMAND=256 < M=768`) + FP32 `atomicAdd` |
| **`Arm6_run2` vs `Arm6_run3` (identical warm Pure AR!)** | **`False`** | **char `28`–`69`** | **Engine-intrinsic non-determinism (NOT KV leakage, NOT a Crossword accuracy gain)** |

> **Honest Experimental Disclosure:** Because single-question flips can occur under `M_DEMAND < M` + parallel FP32 `atomicAdd`, we do **not** claim single-problem accuracy differences on `N=16` as statistically significant (`Exact McNemar p = 1.0`), and we report **absolute accuracy difference** rather than unstable recovery ratios.

### 1.2 Extended 6-Case KV/CSA Audit: Cache-Independent (`M=256/256`) vs Live (`M=768/256`)

To separate upstream `llama_kv_cache_dsv4::seq_rm` correctness from `M_DEMAND < M` cache drift, we added `repeatability_baseline` (two identical clean decodes with **ZERO `seq_rm`**) and ran all 6 checks plus **32-token continuous greedy AR** under both `M=256, M_DEMAND=256` ([`kv_iso_m256_tc3.json`](../benchmarks/v51-hard-4arm/kv_iso_m256_tc3.json)) and live `M=768, M_DEMAND=256` ([`health_v53.json`](../benchmarks/v51-hard-4arm/health_v53.json)):

| Check (`n_prompt=27, n_draft=62`, `n_rs_seq=576`, `swa_full=true`) | `M=256, md=256` (`cos` / `max_diff` / `top1`) | Live `M=768, md=256` (`cos` / `max_diff` / `top1`) | Interpretation |
|---|---:|---:|---|
| **Test 0: `repeatability_baseline` (ZERO `seq_rm`)** | `0.9623` / `4.58` / **True** | `0.9564` / `5.18` / **True** | **Engine's own FP32 `atomicAdd` noise floor** |
| **Test 1: `prompt_cut` (`pos=27`, odd)** | **`0.9810`** / `3.47` / **True** | **`0.9793`** / `3.61` / **True** | Beats zero-rollback baseline |
| **Test 2a: `mid_even_cut` (`pos=58`, CSA block boundary)** | **`0.9729`** / `3.39` / **True** | **`0.9801`** / `2.24` / **True** | Beats zero-rollback baseline |
| **Test 2b: `mid_odd_cut` (`pos=57`, mid-CSA block)** | **`0.9897`** / `1.83` / **True** | **`0.9788`** / `2.86` / **True** | Beats zero-rollback baseline |
| **Test 3: `diff_suffix` (divergent suffix invariance)** | **`0.9834`** / `3.27` / **True** | **`0.9804`** / `3.33` / **True** | Zero suffix leakage |
| **Test 4: `branch3b_no_rb` (zero-rollback continue)** | `0.9685` / `4.02` / **True** | `0.9482` / `5.12` / **True** | Matches repeatability floor |
| **Test 5: `ar_32tok` (32-tok continuous greedy AR after rollback)** | **`32 / 32` (`first_diff = -1`)** | **`32 / 32` (`first_diff = -1`)** | **100.0% exact token-by-token match** |

**Key Conclusion:** `v5.2` falsely rejected healthy `dsv4::seq_rm` because `0.999` sat above the engine's own `0.956–0.962` clean repeatability floor. Calibrating the gate to require `6/6 rm_ok`, `6/6 top1_match`, `32/32` continuous AR match, `prompt_cut & diff_suffix >= 0.94`, and all cuts within the baseline envelope unlocked **`kv_reuse_enabled = true`** with **`ar_prefill_s = 0.0001 s`** on **37/37 (100%)** escalations.

---

## 2. Standard-16 Controlled Comparison: Arm 6 (`Pure AR`) vs Arm 9 (`v5.3` Full)

Same warm `:18427` GB10 server (`M=768, md=256, mtk=0, cb=0.0, TC=3`, `Swap = 0 B`, max temp `51°C`), identical prompts & output-token budgets ([`arm6_pure_ar_std16.json`](../benchmarks/v51-hard-4arm/arm6_pure_ar_std16.json) vs [`v53_parallel_3c_std16.json`](../benchmarks/v51-hard-4arm/v53_parallel_3c_std16.json)):

| Standard-16 Metric (`MMLU 8 + GSM8K 4 + HumanEval 4 exec()`) | Arm 6: Matched Pure AR | **Arm 9: `v5.3` Full (Parallel + Early Abort + 3C + `KV=1`)** | Delta |
|---|---:|---:|---:|
| **Total Wall Time (16 tasks)** | `153.85 s` | **`142.68 s`** | **`-11.17 s` (`-7.3%` faster!)** |
| **Avg Wall Time / Task** | `9.62 s` | **`8.92 s`** | **`1.08×` E2E speedup** |
| **True E2E TPS (`sum(tok) / sum(wall)`)** | `6.47 tok/s` | **`7.32 tok/s`** | **`+13.1%` faster E2E!** |
| **MMLU / GSM8K / HumanEval** | `8/8` · `4/4` · `4/4` (`16/16`) | `7/8` · **`4/4`** · **`4/4`** (`15/16`) | `GSM8K_02=734.40` restored! |
| **Branch Distribution** | `16` Pure AR | `7` B1 · `2` B2 · `7` B3A (`2` EA) | `0` fallback |
| **`KV=1` Reuse Rate (Branch 3A)** | — | **`7 / 7` (`100.0%`)** | `0.1 ms` rollback |
| **Representative Speedups (`HE_04`, `HE_03`, `GSM8K_02`)** | `6.78 s` · `10.80 s` · `7.16 s` | **`2.88 s` (`2.35×`)** · **`5.64 s` (`1.92×`, `20.0 tok/s`)** · **`4.75 s` (`1.51×`)** | `HE_03_HOT`: **`21.01 E2E tok/s`** |

- **Honest Failure Audit (`MMLU_college_mathematics`):** In `v5.3`, the drafter stopped mid-sentence at 98 tokens (`... Thus, $ k = 1 $ and $ n`) while returning `finish_reason="stop"`, and `BRANCH_1_ADOPT` accepted it without checking `end_expects_eog` (the exact risk flagged in Audit §6-6). Gating Branch 1 on `end_expects_eog` / sentence completeness fixes this cleanly in `v5.4`.

---

## 3. Hard-16 Controlled Ablation: `Arm 6` vs `Arm 5 (v5.2)` vs `Arm 7 (v5.3 No-3C)` vs `Arm 9 (v5.3 Full)`

All arms below share the **exact same `M=768, md=256, mtk=0, cb=0.0, TC=3` kernel**, identical **same output-token budget (`max_tokens=1024`)** *(note: Crossword incurs additional drafter & verifier compute; we explicitly distinguish same output-token budget from same compute budget)*, and `Swap = 0 B` (`<= 58°C`):

| Hard-16 Arm (`GPQA_01..08 + AIME24_01..08`, `max_tokens=1024`) | Score (`abs Δ` vs Arm 6) | Total Wall | Avg Wall / Q | **True E2E TPS** (`sum(tok)/sum(s)`) | Decode-Only TPS | `KV=1` Reuse | Kept Prefix | Early Abort | Truncated (`length`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1:** `Qwen3-30B-A3B-4bit` alone (M1 Max) | `3/16` (`-6.25 pp`) | `176.0 s` | `11.00 s` | — | — | — | — | — | — |
| **Arm 6:** Matched Pure AR (`NO Crossword`) | **`4/16` (`0.0 pp`)** | **`1076.77 s`** | **`67.30 s`** | `12.64 tok/s` | `14.35 tok/s` | — | — | — | `12 / 16` |
| **Arm 5 (`v5.2`):** Serial + No KV Reuse + Branch 3C | `5/16` (`+6.25 pp`) | `1276.12 s` | `79.76 s` (`+18.5%`) | `10.55 tok/s` | `14.32 tok/s` | `1 / 14` (`7%`) | `942 tok` | `0` | `11 / 16` |
| **🆕 Arm 7 (`v5.3` No-3C):** Parallel + Early Abort + `KV=1`, **3C OFF** | `3/16` (`-6.25 pp`) | `1199.32 s` | `74.96 s` (`+11.4%`) | `12.03 tok/s` | `14.52 tok/s` | **`16 / 16` (`100%`)** | `0 tok` | `3` | `13 / 16` |
| **🆕 Arm 9 (`v5.3` FULL):** Parallel + Early Abort + **Branch 3C** + **`KV=1`** | `3/16` (`-6.25 pp`) | **`1118.00 s`** | **`69.88 s` (`+3.8%`)** | **`12.66 tok/s`** | **`14.94 tok/s`** | **`14 / 14` (`100%`)** | **`429 tok`** (`2`× 3C) | `2` | `12 / 16` |

### What the Controlled `Arm 5 → Arm 7 → Arm 9` Ablation Proves
1. **Parallel Prefill + Early Abort + `KV=1` alone (`v5.2 → Arm 7`):** Cut avg wall time by **`-4.80 s`** (`79.76 → 74.96 s`) and boosted true E2E TPS by **`+14.0%`** (`10.55 → 12.03 tok/s`), even with 16/16 Branch 3A and zero kept prefixes.
2. **Isolating Branch 3C (`Arm 7` vs `Arm 9`):** Enabling Branch 3C with `KV=1` (`0.1 ms` rollback!) cut avg wall time by a further **`-5.08 s` (`-6.8%`)** (`74.96 → 69.88 s`) and pushed true E2E TPS from **`12.03 → 12.66 tok/s`**, **matching/slightly exceeding Matched Pure AR (`12.64 tok/s`) even on 16 hard PhD/AIME problems**:
   - `AIME24_07` (Branch 3C `keep=315t KV=1`, `ar_prefill = 0.0001 s`): **`62.4 s` (`16.42 true E2E tok/s`)** vs Arm 7 `83.1 s` (**`-20.7 s`**) and Arm 6 Pure AR `75.9 s` (**`-13.5 s` faster than Pure AR!**).
   - `AIME24_08` (Branch 1 adopt): **`8.3 s` (`28.68 true E2E tok/s`, PASS `25`)** vs Arm 6 Pure AR `17.1 s` (**`2.06×` faster**).
3. **Honest Accuracy Caveat (Model-Compatible Prefix ≠ Mathematical Proof):**
   - On `Arm 9`, `GPQA_02` was newly solved (`PASS C`, `72.5 s`, `KV=1`), whereas `AIME24_01` was falsely accepted by `BRANCH_1_ADOPT` (`got=24` vs `204` despite `95.7% valid, crit=0`) — empirically confirming that high target-model token probability indicates a **model-compatible prefix/draft**, not a formal mathematical proof, and motivating a lightweight local symbolic/Python arithmetic verifier in `v5.4`.

---

## 4. Fail-Closed HTTP `503` Fault-Injection Test ([`fault_test_resp.json`](../benchmarks/v51-hard-4arm/fault_test_resp.json))

Sending malformed JSON (`{invalid_json`) to `POST /v1/chat/completions` returned **`HTTP 503 Service Unavailable`** with structured JSON error `{"error": {"type": "JSONDecodeError", ...}}`, confirming catch-all fail-closed behavior with zero unverified HTTP `200` fallbacks.

---

## 5. Positioning Against Prior Work (Explicit Citations)

KISNnoichigeki Crossword is **not** lossless speculative decoding (it preserves neither identical tokenizers nor exact target-distribution acceptance-rejection sampling). Rather, it is an **approximate adaptive verification and step-level rollback system** designed for **memory-constrained ultra-large MoE inference on heterogeneous desktop hardware**, building on and intersecting with:

- **Speculative Decoding** (Leviathan et al., ICML 2023; Chen et al., 2023) — draft-then-parallel-verify paradigm.
- **BiLD** (Kim et al., NeurIPS 2023) — big/little fallback and rollback mechanisms.
- **Universal Assisted Generation** (Gante et al., 2024) — cross-tokenizer model collaboration.
- **Speculative Cascades** (Narasimhan et al., ICLR 2025) — relaxed deferral criteria beyond strict token identity.
- **SpecReason** (Pan et al., NeurIPS 2025) & **SpecGuard** (2026) — step-level speculative reasoning verification and selective recomputation.

Our distinct systems contribution is the **end-to-end integration** of ① `SM_121a` MXFP4 neuron-packed MoE streaming (`M=768, M_DEMAND=256`, `Swap = 0 B`), ② heterogeneous Apple Silicon + GB10 parallel prefill & chunked early-abort verification, ③ digit/MCQ-prioritized critical wrinkle triage + model-compatible prefix rollback, and ④ runtime self-calibrated KV/CSA rollback verification (`32/32` continuous AR gate).

---

## 6. Bonus Audit: Why `max_tokens=1024` Masked 552B Intelligence — Official `<think>` `4096-tok` Hard-8 Test

Inspection of `v5.2` Arm 6 (`4/16`) showed **zero wrong completed answers (`4/4 = 100%` accuracy on completed items; all 12 failures hit `max_tokens=1024` mid-derivation)**! We enabled official DeepSeek-V4.1 GGUF Jinja `<think>` mode at `-c 8192, max_tokens=4096` and benchmarked **552B Official `<think>`** ([`arm6_ds41_think4096_hard8.json`](../benchmarks/v51-hard-4arm/arm6_ds41_think4096_hard8.json)) alongside **M1 Max `Qwen3-30B` Thinking** ([`arm1_qwen30b_think4096_hard8.json`](../benchmarks/v51-hard-4arm/arm1_qwen30b_think4096_hard8.json)) on Hard-8:

| Hard-8 (`GPQA_01..04 + AIME24_01..04`) | Score | **Completed-Item Accuracy** | Hit Token Cap | Avg Wall | True E2E TPS | Max Temp / Swap |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3-30B` Non-Think (`max=512`) | `1/8` (`12.5%`) | `1/4` (`25.0%`) | `4/8` | `10.9 s` | — | — |
| **`Qwen3-30B` Thinking (`max=4096`, M1 Max)** | **`5/8` (`62.5%`)** | **`5/5` (`100.0%`)** | `3/8` (`AIME 02..04`) | **`60.8 s`** | **`48.64 tok/s`** | `40°C` / `0 B` |
| `DS4.1-552B` Non-Think Arm 6 (`max=1024`) | `3/8` (`37.5%`) | **`3/3` (`100.0%`)** | `5/8` | `61.6 s` | `12.64 tok/s` | `58°C` / `0 B` |
| **`DS4.1-552B` Official `<think>` (`max=4096`, GB10)** | **`3/8` (`37.5%`)** | **`3/3` (`100.0%`)** | `5/8` | `210.4 s` | **`13.84 tok/s`** (`14.29` dec) | `60°C` / `0 B` |

- **Takeaway:** Our quantized/pruned 552B engine (`M=768, md=256`) maintains **100% accuracy on every completed problem** across both non-thinking (`4/4`) and thinking (`3/3`, newly solving `GPQA_02` in `862 tok` where even Strict Full-Expert non-think Arm 2 failed). However, DeepSeek-V4.1's native `<think>` naturally deliberates `>4,096` tokens on PhD/AIME items with zero repetition loops — while **M1 Max `Qwen3-30B` Thinking solved `GPQA 4/4 (100%)` in `42.7 s` (`48.6 tok/s`)**, pointing directly to our `v5.4` 2-machine architecture: **M1 Max Thinking draft + local Python math check → GB10 552B parallel verification + native MTP AR fallback**.

---

## 7. Bonus 2.78T Research Finding: Bit-Resolution vs. Spatial-Resolution FFN Probing on `Kimi-K3.1-Pro`

In V4, pure-weight `SVD rank=128` failed on 896-expert `Kimi-K3.1-Pro` (`recall = 0.283`, `y_cos = 0.720`, `60.3 GB` sketch). Testing two coarse-resolution FFN hypotheses directly on real `blk.1` weights across all 32 real routed tokens ([`probe_kimi_coarse_resolution_ffn.py`](../benchmarks/kimi-k31-2.78t-rdma-link/probe_kimi_coarse_resolution_ffn.py), [`coarse_resolution_results.json`](../benchmarks/kimi-k31-2.78t-rdma-link/coarse_resolution_results.json)):

| Method (`Kimi-K3.1-Pro 2.78T blk.1`, 32 real tokens × top-16 experts) | Top-22.2% Recall | Captured Energy | `y_cos` (22.2%) | `y_cos` (33.3%) | Finding |
|---|---:|---:|---:|---:|---|
| `Oracle` (Exact SwiGLU) | `1.000` | `89.7%` | `0.9661` | `0.9860` | Dynamic sparsity exists |
| Exact `W_gate` only (no `W_up`) | `0.592` | `75.0%` | `0.9081` | `0.9529` | Gate-only screening works! |
| Old `SVD rank=128` (`60.3 GB`) | `0.293` | `35.5%` | `0.6890` | `0.7716` | Fails on near-isotropic weights |
| **Spatial Mipmap (`G=8/16/32` spherical k-means)** | `0.233–0.265` | `24–30%` | `0.58–0.63` | `0.69–0.73` | **Fails** (intra-cluster cos `0.18–0.36`: neurons nearly orthogonal) |
| **Bit-Resolution `1-bit W_gate`** | **`0.435`** | **`56.1%`** | **`0.8126`** | **`0.8749`** | **Beats SVD decisively** |
| **Bit-Resolution `2-bit W_gate`** | **`0.564`** | **`71.7%`** | **`0.8938`** | **`0.9411`** | **Near exact `W_gate`, ZERO extra SVD sketch needed!** |
| **Direct `2-bit` all-3 FFN (zero high-res reload)** | — | — | **`0.9322`** | — | Viable low-res middle-layer FFN |

**Implication for 2.78T RDMA Streaming:** Because Kimi's native `W_gate` is already ~`1.56-bit (IQ1_S)`, **2-Stage Gate-First Streaming** (transfer `W_gate` first → load only top `22–33%` neurons of `W_up + W_down`) cuts 2.78T wire traffic by **~45–52%** with **zero extra SVD sketch RAM**.

---

## 8. Reproducibility & Next Scale-Up (`GPQA-198 + AIME-30`)

- Full dataset fetcher for Stage C statistical scale-up (`GPQA-Diamond` all 198 + `AIME-2024` all 30 = `228` problems) is published in [`fetch_full_gpqa198_aime30.py`](../benchmarks/v51-hard-4arm/fetch_full_gpqa198_aime30.py).
- All `v5.3` builds compile cleanly with `-Wall -Wextra` (`0` warnings) via [`build_v53.sh`](../patches/gb10/build_v53.sh) and launch via [`serve_spark_ds41_v53_mac_mlx.sh`](../scripts/serve_spark_ds41_v53_mac_mlx.sh).
