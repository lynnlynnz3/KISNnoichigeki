# Benchmark Methodology & Verified Results

[🇯🇵 日本語 (Japanese)](BENCHMARKS_AND_METHODOLOGY_JA.md) · ← [English Home](../README.md) · 📘 [How It Fits & ECC Deep-Dive](HOW_IT_FITS_AND_RUNS_EN.md) · [`ds41-trellis-v2` (DeepSeek 552B)](../ds41-trellis-v2/README.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](../kimi-k31-pro-gb10/README.md)

This page documents **exactly how every speed and accuracy number in KISNnoichigeki is measured**, why specific protocols are used (e.g., separating Pure AR from All-in-One UMA, 1-token AR Perplexity, 2×2 ablations, and Gate-1 numerical checks), and consolidates all verified results with direct links to the unedited raw logs.

> **Honest Verification Contract**:
> - `KTR4` (`ECC-KTR4`) is an **adaptive mixed-precision** engine, not a mathematical bitwise lossless guarantee.
> - **Token/logit parity** (Top-1, Mean KL) and **semantic/task accuracy** (GSM8K, LiveCodeBench, AIME 2024, executable Python, 15Q/33Q audits) are reported separately and never conflated.
> - **Both strengths and open weaknesses** (such as Kimi's `1/9–2/9` executable Python under low-bit MoE, or `1× DGX Spark` All-in-One UMA squeeze on JA prose) are disclosed verbatim alongside raw logs.

---

## 1. Speed Measurement Methodology

### 1-1. Metrics Reported Separately (Zero Hidden Costs)
Every benchmark separates four distinct timing metrics so that overhead is never hidden:
1. **Steady-State Decode (`tok/s`)**: `generated_tokens / decode_wall_seconds` measured after prompt prefill completes. **Includes** target forward, MoE routing/DMA, `< 10 µs` C++ Product Automaton masking, drafter forward (when enabled), and all `ECC-KTR4` 4-bit NVMe/DRAM re-verification rounds.
2. **End-to-End (`E2E tok/s` / `E2E wall s`)**: Full request wall time from prompt submission to final token (`prefill + decode + verify + detokenization`).
3. **Prefill Throughput (`pp tok/s`) & Cold vs. Warm Prefix Cache**: Prompt-processing speed is reported separately for **cold** (first turn, no KV prefix cache) and **warm** (multi-turn cached prefix) turns.
4. **Memory Residency & I/O Discipline**:
   - **Host Swap**: Checked via `/proc/meminfo` / `free -b` (`Swap = 0 B` verified across all `1× DGX Spark` runs).
   - **MoE SSD Reads**: Measured directly in runtime counters (`0.000 GB` for Zero-SSD `KTR3`; explicit byte/miss counts and verify ms for `KTR4` 4-bit overlays).

### 1-2. Hardware Testbeds & Reproducibility Settings
- **Deterministic Greedy Decoding (`T = 0.0`)**: All benchmark comparisons use `temperature = 0.0` (greedy argmax) so speed and quality differences reflect engine physics rather than sampling randomness.
- **Testbed A — Single `1× NVIDIA DGX Spark` (`GB10`, `sm_121a`, `128 GB` LPDDR5x UMA, local NVMe)**:
  - **Why Pure AR (`16.4–17.5 tok/s` KTR4 / `19.95 tok/s` KTR3) beats All-in-One (`11.5–14.0 tok/s` JA prose)**: Inside `128 GB` UMA, Pure AR keeps all `97.44 GiB` of `KTR3` (`384/384` experts) 100% resident (`0.000 GB` MoE SSD). Co-residing `7.43 GiB` `DSpark Q8_0` + `0.91 GiB` `BF16 Vision` shrinks pinned MoE to `88.5 GiB`, pushing `~9 GiB` of cold tail experts onto NVMe on Japanese prose while still accelerating Code/Seq/Vision (`25.8–38.0 tok/s`).
- **Testbed B — Standalone Multi-GPU PC (`~$5,000` used parts: `6× Tesla V100 16GB` connected via **OCuLink** [`sm_70`] + `2× RTX 3090 24GB` [`sm_86`, NVLink `NV4`] = `144 GiB` VRAM, `128 GB` Host DRAM, local NVMe RAID)**:
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` pinned explicitly; all `106.97 GiB` of DS41 `KTR3` + DSpark + Vision remain 100% Zero-SSD simultaneously (`29.7–67.4 tok/s`), and Kimi 2.78T keeps `93/93` Spine + `9,631` MoE VRAM slots (`6,624` `V8MB`) resident locally without any InfiniBand or network backing.
- **Original NVIDIA DGX Systems (`DGX-1 V100 16GB/32GB`, `DGX-2`, `DGX A100` — Projected, Untested On-Site)**: Because Testbed B runs `sm_70` V100s (`7.27 TB/s` aggregate) over OCuLink/PCIe, classic `DGX-1` (`7.20 TB/s` HBM2, `300 GB/s` NVLink, `512 GB` RAM) and `DGX-2`/`DGX A100` are expected to match or exceed Testbed B (especially on Kimi TP AllReduce & HARQ DRAM caching; see [`HOW_IT_FITS_AND_RUNS_EN.md`](HOW_IT_FITS_AND_RUNS_EN.md#5-1-projected-performance-on-original-dgx-systems-dgx-1--dgx-2--dgx-a100)).

---

## 2. Accuracy & Quality Measurement Methodology

### 2-1. Gate-1 Numerical & Determinism Checks (Required Before Any Speed Claim)
Before running any full-model speed test, every kernel and controller passes standalone Gate-1 verification against a CPU FP64 or exact disk reference:
- **DS41 CUDA Trellis Kernels (`test_ktr3_gate1.cu`, `test_ktr3_grouped_gate1.cu`)**: `rel_l2 = 1.04–1.05e-07` vs. CPU FP64 across `GB10 (sm_121a)`, `RTX 3090 (sm_86)`, and `V100 (sm_70)` (`0 B` register spills; 40-layer pipeline `2.51–2.67e-07`).
- **DS41 `KTR4` Controller & Auto-Bypass**: `runtime/test_kisn_ktr4_ecc.cpp` **`12/12` PASS** (`-Wall -Wextra -Werror`, opt-in default OFF) + `runtime/test_kisn_dspark_autobypass.cpp` **`6/6` PASS**.
- **Kimi Spine `T=1` `Fast-GEMV`**: `test_kimi_v7_spine_fast_gemv_gate1.py` **`34/34` PASS** on both `RTX 3090` and `V100` (`cos = 1.00000000`, `bit_diffs = 0`).
- **Kimi Automaton, `KTR4` & 7-GPU Full-SQ4 Overlay**: `12/12` KTR4 + `13/13` C++ Automaton + `2/2` Pipeline C-Loop + 7-GPU `TEST 1A..3D` (`warm_1L = 2.19 ms`, zero tail-digging `lookups = 0`) + GPU Online-Softmax GQA (`15.39×`, `332.74 → 21.62 ms`).

### 2-2. Four-Layer Accuracy Protocol (`DeepSeek-V4.1-Flash` 552B)
1. **48-Probe Logit Distribution Parity (`probes48`) vs. Official 4-Bit MXFP4**:
   - Measures **Top-1 exact match**, **Top-5 match**, **Mean KL Divergence (`nats`)**, and **Degradation Rate** (`KTR3 exact → KTR4 wrong`, strictly verifying HARQ does not break already-correct tokens).
   - Independently re-verifiable offline via `benchmarks/eval_kl_top1_lossless_vs_trellis.py`.
2. **Controlled 2×2 Factor Ablation (Arms A / B / C / D)**:
   - Independently toggles **Exact Prefill** (OFF/ON) × **Decode Selective 4-Bit HARQ** (OFF/ON) on the exact same 48 probes and 5 known `KTR3` error queries.
3. **Honest 1-Token AR WikiText-2 Perplexity (`-b 1 -ub 1`, Exact Prefill OFF)**:
   - Standard batched perplexity runs `512` tokens in one prefill call, which would bypass decode-side Margin-Lock. We explicitly run **token-by-token AR (`-b 1 -ub 1`) with Exact Prefill disabled** so that every single perplexity point measures genuine decode-side `ECC-KTR4` error recovery.
4. **Standard Reasoning & Code Suites (`T = 0.0`)**:
   - **GSM8K** (`20` held-out questions, `seed=42`, automated final-number grading).
   - **LiveCodeBench** (`6` problems, public stdin/stdout test execution).
   - **AIME 2024** (`5` competition math problems, exact integer grading).
   - **Multimodal Vision OCR & Chart JSON** (exact field/JSON verification under `BF16 Vision`).

### 2-3. Honest 33-Question Multi-Domain Audit (`Kimi-K3.1-Pro` 2.78T)
Because 2.78T models running in `144 GiB` VRAM operate under a much steeper compression ratio (`1,560 GiB → 125 GiB` VRAM), we test **33 verbatim prompts across 4 suites** with automated execution/rubric grading:
- **Official 15Q** (`11` non-code factual/Japanese/reasoning + `4` executable Python)
- **Unseen OpenAI GSM8K** (`#0..#9`, `10` questions)
- **Independent Auditor 4Q** (`B1` Japanese business Keigo, `B2` factual analysis, `B3` Python 7-case suite, `B4` reasoning)
- **Executable Python Aggregate (`9` tasks)**: strict `python3` execution with zero manual editing of generated code.

---

## 3. Verified Results — `DeepSeek-V4.1-Flash` (552B)

![Controlled Verification: 2x2 ECC-KTR4 Ablation (DS41 552B) & Spine T=1 Fast-GEMV (Kimi 2.78T)](kisnnoichigeki_ablation_and_fastgemv_en.jpg)

### 3-1. Speed Summary Across Hardware & Modes (`T = 0.0`, `Swap = 0 B`)

| Hardware | Mode | Measured Decode (`tok/s`) | Prefill (`tok/s`) | MoE SSD Reads | Raw Log |
|---|---|---:|---:|---:|---|
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR4` Pure AR** *(Daily Default)* | **JA `16.4–17.5`** · Rust `17.24` · Math `16.2–18.7`<br/>*(8-query error-suite mean `15.64`)* | — | Selective 4-bit (`5–8%` tok) | [`bench_ktr4_ar`](../ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) |
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR4` All-in-One** *(`DSpark` + Vision)* | **Vision JSON `35.93`** · Seq **`29.10`** · Long512 **`25.76`** · Code `16.50`<br/>*(JA/EN prose: `11.5–14.0`)* | — | `5.6%` verify (`173.4 ms`) + `~9 GiB` UMA tail | [`bench8_ktr4`](../ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR3` Pure AR** *(Zero-SSD)* | **JA `19.7–20.3`** *(Overall Mean **`19.95`**)* | — | **`0.000 GB`** | [`bench6_ktr3`](../ds41-trellis-v2/benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **`1× DGX Spark`** (`128 GB` UMA) | **`KTR3` All-in-One** *(`DSpark` + Vision)* | **Vision JSON `38.03`** · Seq **`36.69`** · Code **`32.78`**<br/>*(JA/EN prose: `13.8–16.8`)* | `34.1–105.9` | `~9 GiB` UMA tail | [`bench8_ktr3_gb10`](../ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json) |
| **`6× V100 (OCuLink) + 2× RTX 3090`** (`144 GiB`) | **`KTR4` Pure AR** *(8-GPU EP, `48/48` [100%] Top-1)* | **JA `30.28`** · Rust **`30.21`** · Math `28.3–29.0`<br/>*(8-query mean **`27.56`**)* | — | `5.7%` verify (`57.2 ms`, `24 GiB` DRAM LRU) | [`bench_ktr4_orch_ar`](../ds41-trellis-v2/benchmarks/bench_ds41_ktr4_ar_orch_8gpu.json) · [`probes48`](../ds41-trellis-v2/benchmarks/probes48_orch_ktr4_ar.json) |
| **`6× V100 (OCuLink) + 2× RTX 3090`** (`144 GiB`) | **`KTR4` All-in-One** *(8-GPU EP + `DSpark` + Vision)* | **Vision JSON `66.96`** · Math **`36.54`** · Seq **`35.06`** · Code **`29.62`** · OCR `28.38` · Prose `20.0–21.2`<br/>*(8-task mean **`32.29`**)* | `27.2–46.4` (Vision) | `4.3%` verify (`74.6 ms`, `24 GiB` DRAM LRU) | [`bench8_ktr4_orch`](../ds41-trellis-v2/benchmarks/bench8_ds41_ktr4_dspark_vision_orch_8gpu.json) |
| **`6× V100 + 2× RTX 3090`** (`144 GiB`) | **`KTR3` All-in-One** *(8-GPU EP)* | **Vision JSON `67.44`** · Seq **`56.11`** · Code **`52.60`** · **JA/EN Prose `29.7–30.4`** | **`68.7–218.2`** | **`0.000 GB`** | [`bench8_ktr3_orch`](../ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

### 3-2. Controlled 2×2 Ablation (`probes48` vs. Official 4-Bit MXFP4, `1× DGX Spark`)

| Arm | Exact Prefill | Decode Selective 4-Bit | `probes48` Top-1 | `probes48` Top-5 | Mean KL (`nats`) | Degradation | Decode Speed | Error Suite | Raw Log |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A (`KTR3`)** | OFF | OFF | `38/48` (`79.2%`) | `47/48` (`97.9%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` | [`armA`](../ds41-trellis-v2/benchmarks/probes48_ktr3_ar_armA_off_off.json) |
| **Arm B (Prefill Only)** | **ON** | OFF | `45/48` (`93.8%`) | **`48/48` (`100%`)** | `0.0272` (`11.3×` ↓) | `1/38` (`code_01`) | **`19.06 tok/s`** | `4/5` | [`armB`](../ds41-trellis-v2/benchmarks/probes48_ktr4_lowbit_ar_armB_prefill_only.json) |
| **Arm C (Decode Only)** | OFF | **ON** | `39/48` (`81.2%`) | `47/48` (`97.9%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` | [`armC`](../ds41-trellis-v2/benchmarks/probes48_ktr4_lowbit_ar_armC_decode_only.json) |
| **Arm D (Full `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`48/48` (`100%`)** | **`0.0178` (`17.3×` ↓)** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** | [`summary`](../ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) · [`armD`](../ds41-trellis-v2/benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json) |

### 3-3. Standard Quality Suite & Honest 1-Token AR Perplexity (`1× DGX Spark`, `Swap = 0 B`)

| Benchmark | `KTR3` Baseline | `KTR4` v3.1 (`cap=128`) | `KTR4` v3.2 (`cap=256`) | Audit Notes & Raw Logs |
|---|---|---|---|---|
| **GSM8K** (`20q`, `seed=42`) | — | **`19/20`** auto (**`20/20`** math-exact; `14.3–17.2 tok/s`) | *(same)* | `#1` is OpenAI `test.jsonl`'s known typo (`2280→2180`); [`std_eval`](../ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) |
| **LiveCodeBench** (`6q`, exec) | — | `5/6` (`max=4096`) | **`6/6` (`100%`)** (`#4` PASS in `6,571 tok`) | 100% pass across all completed runs; [`v32_diag`](../ds41-trellis-v2/benchmarks/ktr4_v32_aime_lcb_diag.json) |
| **AIME 2024** (`5q`) | — | `3/5` (`#1, #3, #5`) | **`4/5`** (`#2=113` PASS in `4,028 tok`, `13.49 tok/s`) | `#4` reached `12,288`-tok cap (`0` loops); **0 wrong answers across all 30 completed tasks** |
| **WikiText-2 PPL** (`32×512`, `-b 1 -ub 1`) | `6.1610` ([log](../ds41-trellis-v2/benchmarks/ktr3_97g_wikitext2_ppl_64x512.log)) | — | **`4.4938 ± 0.1124`** (**`-27.1%`**) | Exact Prefill OFF (pure decode HARQ); [`log`](../ds41-trellis-v2/benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **WikiText-2 PPL** (Naktong `5×512`) | `13.7658` ([log](../ds41-trellis-v2/benchmarks/ppl_diag_slice125k.log)) | — | **`9.5439 ± 0.6732`** (**`-30.7%`**) | Hardest historical slice, pure decode HARQ; [`log`](../ds41-trellis-v2/benchmarks/ppl_ktr4_lowbit_slice125k_5x512.log) |

---

## 4. Verified Results — `Kimi-K3.1-Pro` (2.78T)

### 4-1. Standalone PC Operating Points (`~$5,000` used: `6× V100 16GB [OCuLink] + 2× RTX 3090`, `144 GiB` VRAM)

> **Key Distinction**: **`~5+ tok/s` with `ECC-KTR4` ON** (accuracy-first default; `5.09–5.18 tok/s` JP chat / `6.3–16.2 tok/s` GSM8K & Code) vs. **`10–11.2 tok/s` without `ECC-KTR4`** (`ECC-KTR4` OFF, `SPINE-TP4` fast Direct-AR).

| Operating Mode (`T = 0.0`) | `ECC-KTR4` | Decode (`tok/s`) | E2E / Latency | Verify Latency | Verified 33Q Audit Quality | Raw Logs |
|---|---|---:|---:|---:|---|---|
| **Lightweight `KTR4` + Auto-AR** *(Accuracy-First Default, `Full k=16`, `PREFILL_MAX_COLD=4`)* | **ON** | **JP Chat `5.09–5.18`** · GSM8K/Code `6.3–16.2` | E2E `19.5–20.7s` (4T) | `1,116–1,306 ms` (`5–7%`) | Non-code 15Q **`10/11 (90.9%)`** · GSM8K **`7/10`** · Auditor **`3/4`** · Exec Python `2/9` | [`eval15q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **`V8MB` + `Fast-GEMV` + Top-4 Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`) | **ON (Full-SQ4)** | **JP Chat `3.37–4.21`** | `B1/B2` `5.0 tok/s` E2E | **`2,008 ms`** (`3.05×` ↓ from `6,119 ms`, `76.2%` DRAM hit) | **Official 15Q `12/15` (`11/11` [100%] non-code PASS!)** · `0` timeouts · GSM8K `6/10` · Auditor `2/4` · Exec Python `1/9` *(open trade-off under `CODE_MAX_COLD=0`)* | [`fix4_15q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](../kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |
| **`SPINE-TP4` × `8-GPU EP` Fast Direct-AR** (`Full k=16`, `V8MB`, `Fast-GEMV T=1`, Exact `FP32` AllReduce) | **OFF** *(Fast Mode)* | **`10.0–11.2`** *(93L step `88.6–90.7 ms`, live JA `11.22`, HTTP `9.5–10.4`)*<br/>*(Ref `k=8`: **`13.1`** [`76.1 ms`])* | `T=8`: `257.6 ms` · `T=16`: `413.4 ms` | Exact `FP32` AR (`cos=1.0000`) | Clean live EN/JA streaming chat (`4× V100 PHB` 12/12 P2P Spine + `9,843` MoE VRAM slots; 33Q audit above is on `pipeline_3gpu`) | [`kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/README.md) |
| **`pipeline_3gpu` Fast Chat Direct-AR** (`Full k=16`, `V8MB`, `Fast-GEMV`) | **OFF** *(Fast Mode)* | **`8.15–8.85`**<br/>*(Ref `k=8`: `9.73`)* | E2E `5.96–7.02 tok/s` | `112 ms` VRAM HARQ | Clean Japanese & technical prose (`6,624` `V8MB` experts at `0 B` extra VRAM) | [`kimi-k31-pro-gb10/`](../kimi-k31-pro-gb10/README.md) |

### 4-2. Historical `V7` Single `1× 128 GB DGX Spark` + `100GbE` RoCEv2 Reference
- Prose decode: **`8.25 tok/s`** arith / **`7.11 tok/s`** agg / **`11.81 tok/s`** peak; All-10 decode `5.77` agg; E2E `2.14 tok/s` (`628 tok / 293.0 s`, `U+FFFD = 0`, `Swap = 0 B`).
- Grader audit: `10/10` dev / `4/5` held-out (`v1`), `9/10` dev / `3/5` held-out (`v2` strict), `65/65` offline grader reproducibility ([`gb10_v7_10q_winner_audit.json`](../kimi-k31-pro-gb10/results/gb10_v7_10q_winner_audit.json), [`eval_v7_10q_and_heldout5q.py`](../kimi-k31-pro-gb10/benchmarks/eval_v7_10q_and_heldout5q.py)).

---

## 5. Offline Re-Verification Commands

You can re-verify the `probes48` KL/Top-1 tables and all Gate-1 test suites locally with zero model weights:

```bash
# 1. Re-verify DS41 probes48 Top-1 & Mean KL directly from raw JSON logs:
cd ds41-trellis-v2
python3 benchmarks/eval_kl_top1_lossless_vs_trellis.py \
  --compare benchmarks/probes48_lossless_ref.json \
            benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json

# 2. Run DS41 KTR4 (12/12) + Auto-Bypass (6/6) CPU Gate-1 tests:
g++ -O2 -std=c++17 -Wall -Wextra -Werror -Iruntime runtime/test_kisn_ktr4_ecc.cpp -o /tmp/test_ktr4 && /tmp/test_ktr4
g++ -O2 -std=c++17 -Wall -Wextra -Werror -Iruntime runtime/test_kisn_dspark_autobypass.cpp -o /tmp/test_ab && /tmp/test_ab

# 3. Run Kimi KTR4 (12/12) + C++ Product Automaton (13/13) Gate-1 tests:
cd ../kimi-k31-pro-gb10
python3 src/test_kimi_ktr4_automaton_ecc.py
python3 benchmarks/eval_v7_10q_and_heldout5q.py
```

---

## Related English Pages
- [Repository Home](../README.md)
- [How 2.78T & 552B Fit & ECC-KTR4 Deep-Dive](HOW_IT_FITS_AND_RUNS_EN.md)
- [`ds41-trellis-v2` — DeepSeek-V4.1-Flash (552B)](../ds41-trellis-v2/README.md)
- [`kimi-k31-pro-gb10` — Kimi-K3.1-Pro (2.78T)](../kimi-k31-pro-gb10/README.md)
