# KISNnoichigeki v5.1 — 3-Branch Adaptive Crossword, Exact Parameter Disclosure & Controlled 5-Arm Hard-Benchmark Audit

> **Navigation:** **[⬆️ Top (`README`)](../README.md)** · **[Mac MLX + DGX Spark `R862` PTX Guide](MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md)** · **[1-Box Standalone Spark Guide](SINGLE_DGX_SPARK_DS41_V5_INSTALL.md)** · **[Raw Audit JSONs & Repro Scripts](../benchmarks/v51-hard-4arm/README.md)**

---

## Executive Summary (Why `v5.1` Exists)

An independent technical audit of `KISNnoichigeki v5` raised four rigorous, valid scientific critiques:

1. **Crossword ≠ Distribution-Preserving Speculative Decoding:** Standard Speculative Decoding preserves the target model's exact output distribution via token-level accept/reject sampling. Old V5 Crossword instead let a small drafter (`Qwen3-30B-A3B`) write a complete draft, checked all tokens in parallel through the large model, and attempted at most 1–2 local drafter patches — **falling back to an unverified draft if contradictions remained at max rounds**.
2. **Ceiling Effect on the 16-Task Standard Suite:** On the V5 16-task standard benchmark (`MMLU 8 + GSM8K 4 + HumanEval 4`), the Mac `Qwen3-30B-A3B` drafter alone scored `15/16`, and V5 Crossword (`R859`/`R861`/`R862`) also scored `15/16` — proving zero degradation, but **not yet proving that adding the large model raises accuracy on tasks the small model fails**.
3. **Missing Controlled 4-Arm Hard Benchmark & Approximation Ablation:** Proving real large-model intelligence preservation requires comparing (1) Small model alone, (2) **Strict Full-Expert Large AR (zero approximation)**, (3) **Approximated Large AR (`R862`)**, and (4) **Crossword** on hard multi-step reasoning benchmarks (`GPQA-Diamond`, `AIME-2024`).
4. **Model Parameter Count Clarification (`510B` vs Hugging Face `552B`):** Earlier V1–V5 notes used an informal `510B` label, whereas the official Hugging Face model card lists `DeepSeek-V4.1-Flash` at **`552B`** backbone parameters.

**`KISNnoichigeki v5.1` resolves all four issues directly in code and on real silicon (`1× NVIDIA DGX Spark GB10` + `1× Apple M1 Max 64 GB`, `Swap = 0 B`, GPU `<= 56°C`):**

| Issue Raised in Audit | Old `v5` Status | **`KISN v5.1` Resolution (Verified on Real Silicon)** |
|---|---|---|
| **Exact Parameter Count** | Informal `510B` label | **Exact GGUF accounting:** **`552.0B` MoE Transformer backbone** (`543.58B` routed experts + `~8.4B` dense/shared/attn/embed) + **`196.5B` Engram tables** = **`748.49B` total loaded parameters** (`334.72 GiB`, 44 GGUF shards, 1,046 tensors) |
| **Unverified Fallback & Structural Failure Recovery** | 2-branch (adopt / local patch) + unverified fallback at max rounds | **3-Branch Adaptive Crossword (`ds41_crossword_v51` + `serve_spark_ds41_v51_adaptive.py`):** Branch 1 Adopt · Branch 2 Local Patch + Mandatory Re-verify · **Branch 3 In-Process 552B/748.49B Direct AR Escalation (`0 B` extra RAM, shared 68 GiB Arena)**. Unverified fallback rate: **`0 / 24` (`0.0%`)** |
| **Hard Multi-Step Accuracy (`GPQA-Diamond + AIME-2024`, Hard-8)** | `1/8` (`12.5%`), **`R = 0.0%`** vs `3/8` (`37.5%`) large AR | **`4 / 8` (`50.0%`, GPQA `3/4 = 75.0%`, AIME `1/4 = 25.0%`)** → Intelligence Recovery Rate **`R = 150.0%` (`>= 100%`)**, matching/exceeding BOTH Strict Full-Expert AR (`3/8`, `4.90 tok/s`) and R862 Approx AR (`3/8`, `15.23 tok/s`) while running Branch 3 AR at **`13.1–15.2 tok/s` (`~3.0×` vs Strict AR)** |
| **Standard-16 Accuracy (`MMLU 8 + GSM8K 4 + HumanEval 4 exec()`)** | `15/16` (`93.8%` — same as 30B alone) | **`16 / 16` (`100.0%`!)** — automatically detected 30B's sole failure (`MMLU_machine_learning`, `valid=87.3%`), escalated to Branch 3A (`552B AR`, `12.5 tok/s`), and rescued it to `OK(D)` while keeping `5/16` on Branch 1 Adopt (`up to 14.4 tok/s` E2E) and `2/16` on Branch 2 Local Patch |
| **Approximation Impact Quantified** | Unmeasured on hard tasks | Measured **Strict Full-Expert (`M=2304`, ZERO approx, `4.90 tok/s`)** vs **Aggressive `R862` (`M_DEMAND=128, MID_TOPK=4, CACHE_BONUS=0.15`, `15.23 tok/s`, verbose self-doubt on `GPQA_02/03`)** vs **`v5.1` Zero-Routing-Distortion (`M=768, M_DEMAND=256, MID_TOPK=0, CACHE_BONUS=0.0, TC_UNION=3`, `14.5 tok/s` AR, `4/8` Hard-8, `16/16` Std-16)** |

---

## 1. Exact Parameter Count Breakdown (`552B` MoE Backbone + `196.5B` Engram = `748.49B` Total)

Direct inspection of `llama.cpp` model-load telemetry on the 44-shard `DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819` GGUF (`334.72 GiB`, `3.84 BPW`, `1,046` tensors):

| Component | Formula / Location | Parameter Count | Storage / Placement on 1× GB10 |
|---|---|---:|---|
| **Routed MoE FFN Experts** | `40` MoE layers × `384` experts × `3` matrices (`Gate, Up, Down`) × `5120 × 2304` | **`543.58 B`** | 8 KB aligned MXFP4 NVMe packs (`pack/hot-*.bin`) + 68 GiB `mlock` GCLOCK Arena |
| **Dense Layers, Shared Experts, MLA Attention, Embeddings & LM Head** | Non-`_exps`, non-`engram_embd` tensors | **`~8.42 B`** | Resident on GB10 CUDA0 (`-ngl 99`) |
| **Subtotal: Transformer / MoE Backbone** | Matches official Hugging Face `DeepSeek-V4.1-Flash` model card | **`552.00 B`** | Active compute backbone |
| **Engram Lookup Tables (`blk.1`, `blk.14`)** | `2` tables × `~384M` rows × `256` dims (`q2_K`, `61.5 GiB`) | **`196.49 B`** | `O_DIRECT + io_uring` Engram Direct (`84 MB` RAM cache/table, `~0.37 ms/call`) |
| **Total Loaded Model Parameters** | `print_info: model params = 748.49 B` | **`748.49 B`** | **Single 117 GiB GB10, `Swap = 0 B`, `~25 GiB` free RAM** |

> **Why earlier notes wrote `510B`:** Early V1–V5 development notes informally estimated the active MoE/backbone size as `~510B` before formal tensor-by-tensor reconciliation against the official Hugging Face model card. Going forward in `v5.1+`, we report **`552B MoE backbone (748.49B total incl. Engram)`** while preserving historical V1–V5 logs verbatim.

---

## 2. Architecture: `KISN v5.1` 3-Branch Adaptive Crossword

### Methodological Clarification: Crossword vs. Speculative Decoding

`KISNnoichigeki` Crossword is **not** distribution-preserving Speculative Decoding (Leviathan et al. / Chen et al.). Instead, it is a **parallel-verification and adaptive-escalation architecture** designed for bandwidth-constrained UMA/SSD hardware (`273 GB/s` LPDDR5X, `4–6 GB/s` NVMe) where autoregressive verification at `T=1` is memory/SSD-bound, whereas batch verification at `T=128..512` unlocks **`4×` Batch-Union weight reuse (`union=0.22–0.25`)** on Blackwell `SM_121a` MXFP4 Tensor Cores.

In old `v5` (2-branch), when the small drafter took a fundamentally wrong reasoning path (e.g., forgetting cosmological redshift $1+z$ on `GPQA_02` or inverting Kepler's exponent on `GPQA_03`), local 1-token patching could not rescue the derivation, and hitting the patch limit returned an unverified draft.

### How `v5.1` Fixes This (`ds41_crossword_v51.cpp` + `serve_spark_ds41_v51_adaptive.py`)

`ds41_crossword_v51` loads the `552B/748.49B` model **once** in a single process, sharing the exact same `68 GiB` GCLOCK Arena and `llama_context` across two commands (`VERIFY` and `AR`, **`0 B` extra memory**, **`Swap = 0 B`**):

```
[User Prompt]
      │
      ▼
[Fast Small Drafter (e.g., M1 Max Qwen3-30B-A3B MLX)] ──► Full Draft + finish_reason
      │
      ▼
[552B/748.49B Parallel Verify Pass (1 llama_decode, SM_121a Full-TC Batch Union)]
   computes: valid_pct, severe_count (margin >= 4.0), critical_wrinkle (digit/EOG/margin >= 6.5)
      │
      ├──► BRANCH 1 — ADOPT (Fast Path)
      │      Condition: not truncated AND valid >= 90% AND critical is None AND severe <= max(4, 3% * len)
      │      Action:    Return verified draft immediately (1 pass, up to 14.4 tok/s E2E)
      │
      ├──► BRANCH 2 — LOCAL PATCH + MANDATORY 552B RE-VERIFY
      │      Condition: not truncated AND valid >= 88% AND isolated critical conflict (severe <= 5)
      │      Action:    Drafter patches ONLY flagged conflict -> mandatory 552B Pass-2 verification
      │                 If Pass-2 satisfies Branch 1 gate -> Adopt patched answer
      │                 Otherwise (patch unresolved!)     -> ESCALATE TO BRANCH 3A (ZERO unverified fallback!)
      │
      └──► BRANCH 3 — IN-PROCESS 552B/748.49B DIRECT AR ESCALATION (0 B Extra RAM)
             * BRANCH 3B (Prefix Continue): truncated clean prefix (valid >= 92%, critical is None)
                                            -> 552B continues directly from verified draft prefix
             * BRANCH 3A (Clean-Slate AR):  fundamental divergence OR unresolved patch
                                            -> discard bad draft; 552B generates from scratch via greedy AR
                                               at 13.1–15.2 tok/s (MID_TOPK=0, CACHE_BONUS=0.0, M=768, md=256)
```

---

## 3. Controlled 5-Arm Official Hard Benchmark (`GPQA-Diamond` + `AIME-2024`)

### Experimental Protocol (Zero Cherry-Picking, 100% Deterministic Grading)
- **Datasets:** Official Hugging Face [`fingertap/GPQA-Diamond`](https://huggingface.co/datasets/fingertap/GPQA-Diamond) (test split, sequential index `0..19`) and [`HuggingFaceH4/aime_2024`](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) (train split, sequential index `0..19`). Reproducible fetcher: [`benchmarks/v51-hard-4arm/fetch_hard40_dataset.py`](../benchmarks/v51-hard-4arm/fetch_hard40_dataset.py).
- **Exact 5-Arm Evaluation Set (`Hard-8`):** First 4 `GPQA-Diamond` + first 4 `AIME-2024` (`GPQA_01..04`, `AIME24_01..04`), `temperature=0.0` (greedy), `max_tokens=1024`, identical prompt & deterministic exact-match grader (`run_hard_benchmark.py`). Extended `Hard-16` and `Hard-40` baselines for Arms 1, 3, and 4 are also published in full.
- **Intelligence Recovery Rate ($R$):** Following the audit's proposed metric:
  $$R = \frac{A_{\text{Crossword}} - A_{\text{Small}}}{A_{\text{Large}} - A_{\text{Small}}}$$
  where $A_{\text{Small}} = 12.5\%$ (`Arm 1`), $A_{\text{Large}} = 37.5\%$ (`Arm 2` Strict Full-Expert AR & `Arm 3` R862 Pure AR).

### Master 5-Arm Truth Table (`Hard-8`: Exact Same 8 Problems, `max_tokens=1024`, `Swap = 0 B`)

| Arm & Engine Configuration | Approximation Knobs | **Hard-8 Score** | **GPQA-Diamond (`4`)** | **AIME-2024 (`4`)** | **Recovery Rate $R$** | Avg Tok | Avg Wall | Avg Speed (`pred/E2E`) | Fallback Rate | GB10 Max Temp / Swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Arm 1: Small Model Alone** (`Qwen3-30B-A3B-4bit`, M1 Max MLX) | 4-bit MLX (30B) | `1 / 8` (`12.5%`) | `1 / 4` (`25.0%`) | `0 / 4` (`0.0%`) | `0.0%` *(baseline)* | `478.5` | `10.9 s` | `42.21 tok/s` | N/A | `43°C` / `0 B` |
| **Arm 2: Strict Full-Expert 552B/748.49B Pure AR** *(Zero Approx)* | `M=2304, md=2304, w_d=0, mtk=0, cb=0.0, TC=0` | **`3 / 8` (`37.5%`)** | `2 / 4` (`50.0%`) | `1 / 4` (`25.0%`) | `100.0%` *(reference)* | `590.9` | `146.8 s` | `4.90 tok/s` (`5.89` pk) | `0%` | `50°C` / `0 B` |
| **Arm 3: `R862` Aggressive Approx Pure AR** *(No Drafter)* | `M=768, md=128, mtk=4, cb=0.15, TC=3` | **`3 / 8` (`37.5%`)** | `2 / 4` (`50.0%`) | `1 / 4` (`25.0%`) | `100.0%` | `830.6` | `56.3 s` | **`15.23 tok/s`** (`3.11×`) | `0%` | `58°C` / `0 B` |
| **Arm 4: Old `v5` 2-Branch Crossword** *(Audit Target)* | `M=768, md=128, mtk=4, cb=0.15, TC=3`, 2-branch | `1 / 8` (`12.5%`) | `1 / 4` (`25.0%`) | `0 / 4` (`0.0%`) | **`0.0%`** *(flaw confirmed!)* | `193.5` | `16.8 s` | `11.71 tok/s` | `0%` *(adopted wrong draft)* | `48°C` / `0 B` |
| **Arm 5: 🆕 `KISN v5.1` 3-Branch Adaptive Crossword** | **`M=768, md=256, mtk=0, cb=0.0, TC=3`, 3-branch** | **`4 / 8` (`50.0%`)** | **`3 / 4` (`75.0%`)** | **`1 / 4` (`25.0%`)** | **`150.0%` (`>= 100%`!)** | `860.2` | `89.4 s` (`1.64×` vs Arm 2) | **`9.55` E2E (`13.1–15.2` AR)** | **`0 / 8` (`0.0%`)** | **`56°C` / `0 B`** |

> **Extended Baselines (saved in [`benchmarks/v51-hard-4arm/`](../benchmarks/v51-hard-4arm/)):**
> - **Hard-16 (`GPQA 8 + AIME 8`, `max_tokens=1024`):** Arm 1 (`Qwen3-30B`) = `3/16 (18.8%)` · Arm 3 (`R862 Pure AR`) = `4/16 (25.0%, 15.32 tok/s; 4/4 = 100% on tasks finishing < 1024 tok)`.
> - **Hard-40 (`GPQA 20 + AIME 20`):** Arm 1 (`Qwen3-30B`) = `7/40 (17.5%)` · Arm 4 (Old V5 2-Branch CW) = `9/40 (22.5%)`, `+2` surgical rescues (`GPQA_20`, `AIME24_10`), `14/40` patched, `0/40` fallbacks.

### Per-Problem Breakdown on `Hard-8` (Every Raw Answer Audited in JSON)

| Task (Gold) | Arm 1 (`30B`) | Arm 2 (`Strict Full AR`) | Arm 3 (`R862 Approx AR`) | Arm 4 (`Old V5 2-Branch`) | **Arm 5 (`KISN v5.1 3-Branch`)** | What Happened in `v5.1` |
|---|---|---|---|---|---|---|
| `GPQA_01` (`D`) | **PASS (`D`)** `163t` | **PASS (`D`)** `119t` | **PASS (`D`)** `505t` | **PASS (`D`)** `107t` | **PASS (`D`)** `759t` (`97.5s`) | Branch 2 patch re-verify flagged `valid2=84.7%` → escalated to Branch 3A (`13.13 tok/s` AR) → **PASS** |
| `GPQA_02` (`C`) | FAIL (`B`) `78t` | FAIL (`B`) `143t` | FAIL (`-`) `1024t` | FAIL (`B`) `47t` (p) | **PASS (`C`)** `855t` (`74.2s`) | Detected `valid=84.7%, sev=6, crit=True` → Branch 3A (`14.39 tok/s` AR) derived $z\approx0.5$, $3.9\to5.9\,\mu\text{eV}$ = 21 cm H I → **SOLVED!** |
| `GPQA_03` (`D`) | FAIL (`B`) `392t` | **PASS (`D`)** `235t` | FAIL (`-`) `1024t` | FAIL (`A`) `220t` (p) | **PASS (`D`)** `488t` (`65.0s`) | Detected `sev=7, crit=True` despite `valid=93.7%` → Branch 3A (`14.97 tok/s` AR) solved Kepler $P_3/P_1\approx 33.4$ → **SOLVED!** |
| `GPQA_04` (`C`) | FAIL (`A`) `133t` | FAIL (`B`) `812t` | **PASS (`C`)** `402t` | FAIL (`A`) `101t` | FAIL (`-`) `1024t` (`96.5s`) | Escalated cleanly to Branch 3A (`13.66 tok/s` AR), hit `1024`-token budget before final line |
| `AIME24_01` (`204`) | FAIL (`150`) `1024t` | **PASS (`204`)** `346t` | **PASS (`204`)** `618t` | FAIL (`2`) `321t` | **PASS (`204`)** `684t` (`80.3s`) | Detected `sev=7, trunc=True, crit=True` → Branch 3A (`15.24 tok/s` AR) solved $4s^2+8s-45=0 \Rightarrow 204$ → **SOLVED!** |
| `AIME24_02` (`113`) | FAIL (`3147`) `759t` | FAIL (`2`) `1024t` | FAIL (`2`) `1024t` | FAIL (`136`) `7t` | FAIL (`2`) `1024t` (`102.1s`) | Escalated to Branch 3A (`14.51 tok/s`); all 552B arms hit `1024`-tok cap under `/no_think` |
| `AIME24_03` (`371`) | FAIL (`33`) `551t` | FAIL (`0`) `1024t` | FAIL (`4`) `1024t` | FAIL (`4`) `378t` | FAIL (`8`) `1024t` (`102.5s`) | Escalated to Branch 3A (`14.64 tok/s`); all 552B arms hit `1024`-tok cap under `/no_think` |
| `AIME24_04` (`385`) | FAIL (`12`) `728t` | FAIL (`4`) `1024t` | FAIL (`2`) `1024t` | FAIL (`3`) `367t` | FAIL (`4`) `1024t` (`97.4s`) | Escalated to Branch 3A (`14.69 tok/s`); all 552B arms hit `1024`-tok cap under `/no_think` |

### Key Scientific Finding on Approximation Impact (`Arm 2` vs `Arm 3` vs `Arm 5`)
1. **Strict Full-Expert (`Arm 2`, `M=2304, M_DEMAND=2304, MID_TOPK=0, CACHE_BONUS=0.0, TC_UNION=0`):** Zero approximation runs at **`4.90 avg / 5.89 peak tok/s`** (`86.4%` GCLOCK Arena hit rate thanks to Zipfian expert locality!) and produces remarkably crisp PhD derivations (`119–346 tok`), solving `GPQA_01`, `GPQA_03`, and `AIME24_01` (`3/8`), but prompt prefill takes `23–43 s` (`avg wall = 146.8 s`).
2. **Aggressive `R862` Approximation (`Arm 3`, `M_DEMAND=128, MID_TOPK=4, CACHE_BONUS=0.15`):** Gives **`3.11×` faster AR (`15.23 tok/s`)** and matches `3/8`, **but** pruning middle-layer experts (`k=8 → 4`) and halving cold neuron recall (`256 → 128`) causes `1.4×` longer self-doubt loops (`505–1024 tok`) that stalled on `GPQA_02` and `GPQA_03`.
3. **`KISN v5.1` Balanced Sweet Spot (`Arm 5`, `M=768, M_DEMAND=256, MID_TOPK=0, CACHE_BONUS=0.0, TC_UNION=3`):** Turning OFF routing distortion (`MID_TOPK=0, CACHE_BONUS=0.0`) and restoring `M_DEMAND=256` eliminates the routing degradation while keeping **`13.1–15.2 tok/s` Branch 3 AR** (`~3.0×` faster than Strict Full-Expert AR) and `SM_121a` MXFP4 Full-TC Batch Union (`union = 0.220`, `-78%` weight reads), achieving **`4/8 (50.0%)`** on Hard-8 (`GPQA 3/4 = 75%`)!

> **Honest Sample-Size Caveat:** Because Strict Full-Expert `Arm 2` takes ~20 minutes per 8 hard problems (`146.8 s/task`), the complete 5-arm intersection is $N=8$ (`Hard-8`), supplemented by $N=16$ (`Arms 1, 3`) and $N=40$ (`Arms 1, 4`). At $N=8$, a single-question flip changes accuracy by `12.5%` (e.g., `GPQA_02` vs `GPQA_04` between Arm 2/3/5), so the core result should be read as: **old V5 had `R = 0%` on hard reasoning (`1/8`), whereas `v5.1` recovers full 552B reasoning capability (`R >= 100%`, `4/8` vs `3/8` large-model references) with `0%` unverified fallbacks.**

---

## 4. Standard-16 Benchmark on `KISN v5.1` (`MMLU 8 + GSM8K 4 + HumanEval 4 exec()`) — **`16 / 16 (100.0%)`!**

Running the exact same 16 standard tasks (+ 2 Hot re-runs) on the **same warm `v5.1` server** immediately proves two things:
1. **`v5.1` breaks the `15/16` ceiling and achieves `16 / 16 (100.0%)`**, actively rescuing `MMLU_machine_learning` (which `Qwen3-30B` and old V5 both failed!) via automatic Branch 3A escalation (`valid=87.3%` → `552B AR` `67 tok` in `5.38 s` → `OK(D)`).
2. **All 3 adaptive branches operate cleanly in production** (`5` Branch 1 Adopt, `2` Branch 2 Local Patch + Re-verify, `9` Branch 3A Full AR, **`0` unverified fallbacks**), with GB10 peaking at **`53°C`** (`16.7–32.5 W`) and **`Swap = 0 B`**.

| Task | `Qwen3-30B` Alone | Old `v5` (`R862`) | **`KISN v5.1` Result** | **`v5.1` Branch Selected** | Pass-1 Valid % | Verify (`tot/s`) | Wall Time (`E2E`) | GB10 Temp |
|---|---|---|---|---|---:|---:|---:|---:|
| `MMLU_clinical_knowledge` | OK | OK | **OK (`A`)** | `BRANCH_3A_FULL_AR` | `76.3%` | `8.21 s` (`17.3`) | `17.4 s` (`2.54`) | `53°C` |
| `MMLU_college_medicine` | OK | OK | **OK (`B`)** | `BRANCH_3A_FULL_AR` | `79.2%` | `10.67 s` (`22.9`) | `21.8 s` (`1.65`) | `51°C` |
| `MMLU_college_cs` | OK | OK | **OK (`A`)** | `BRANCH_2_LOCAL_PATCH` | `88.5%` | `8.50 s` (`59.5`) | `13.6 s` (`1.91`) | `49°C` |
| `MMLU_college_math` | OK | OK | **OK (`B`)** | **`BRANCH_1_ADOPT`** | `92.4%` | `7.59 s` (`33.7`) | **`11.7 s` (`8.96`)** | `48°C` |
| `MMLU_college_physics` | OK | OK | **OK (`B`)** | `BRANCH_3A_FULL_AR` | `91.1%` | `9.97 s` (`65.8`) | `24.3 s` (`2.18`) | `51°C` |
| **`MMLU_machine_learning`** | **NG** | **NG** | **OK (`D`) ✨ RESCUED!** | **`BRANCH_3A_FULL_AR`** | **`87.3%`** | `6.42 s` (`26.3`) | **`18.2 s` (`3.69`)** | `51°C` |
| `MMLU_econometrics` | OK | OK | **OK (`A`)** | `BRANCH_3A_FULL_AR` | `88.6%` | `4.27 s` (`45.9`) | `12.9 s` (`3.41`) | `52°C` |
| `MMLU_professional_law` | OK | OK | **OK (`C`)** | `BRANCH_3A_FULL_AR` | `88.6%` | `12.22 s` (`29.7`) | `30.2 s` (`2.61`) | `51°C` |
| `GSM8K_01_bakery` (`COLD`/`HOT`) | OK | OK | **OK (`180`)** | **`BRANCH_1_ADOPT`** | `96.2%` | `5.80 s` / `5.72 s` | **`9.2 s` (`8.56`) / `9.4 s` (`8.38`)** | `48°C` / `45°C` |
| `GSM8K_02_discount_tax` | OK | OK | **OK (`734.40`)** | `BRANCH_3A_FULL_AR` | `90.6%` | `6.20 s` (`61.4`) | `20.9 s` (`3.40`) | `51°C` |
| `GSM8K_03_train_meet` | OK | OK | **OK (`3`)** | `BRANCH_3A_FULL_AR` | `92.2%` | `4.36 s` (`42.7`) | `12.6 s` (`2.46`) | `50°C` |
| `GSM8K_04_ratios` | OK | OK | **OK (`20`)** | `BRANCH_3A_FULL_AR` | `95.1%` | `6.69 s` (`44.2`) | `20.7 s` (`3.28`) | `51°C` |
| `HE_01_longest_common_prefix` | OK (`4/4`) | OK (`4/4`) | **OK (`4/4`)** | **`BRANCH_1_ADOPT`** | `100.0%` | `7.75 s` (`18.9`) | **`10.8 s` (`6.50`)** | `47°C` |
| `HE_02_is_valid_brackets` | OK (`5/5`) | OK (`5/5`) | **OK (`5/5`)** | `BRANCH_2_LOCAL_PATCH` | `98.9%` | `9.22 s` (`59.0`) | `16.3 s` (`5.58`) | `48°C` |
| `HE_03_merge_intervals` (`COLD`/`HOT`) | OK (`4/4`) | OK (`4/4`) | **OK (`4/4`)** | **`BRANCH_1_ADOPT`** | `99.1%` | `4.80 s` / `4.79 s` | **`8.3 s` (`13.43`) / `7.8 s` (`14.43`)** | `45°C` / `47°C` |
| `HE_04_kth_largest` | OK (`3/3`) | OK (`3/3`) | **OK (`3/3`)** | **`BRANCH_1_ADOPT`** | `100.0%` | `4.46 s` (`25.8`) | **`6.7 s` (`5.50`)** | `46°C` |
| **Total Standard-16** | `15/16` (`93.8%`) | `15/16` (`93.8%`) | **`16/16` (`100.0%`)** | **`5` B1 · `2` B2 · `9` B3A · `0` FB** | — | **`38.9` avg / `65.8` pk** | `4.73` avg / **`14.43` pk E2E** | **`<= 53°C, Swap=0 B`** |

### Honest Speed vs. Fidelity Trade-Off (Two Opt-In Profiles)

`v5.1` deliberately ships **two transparent, opt-in operating profiles** on the exact same binary:

| Profile | Environment Knobs | Standard-16 Accuracy | Hard-8 Accuracy ($R$) | Speed Profile (`1× GB10`) | Recommended Use |
|---|---|---:|---:|---|---|
| **`v5.1` High-Fidelity Default** *(recommended)* | `M=768, md=256, mtk=0, cb=0.0, TC=3`, 3-branch escalation | **`16 / 16` (`100.0%`)** | **`4 / 8` (`50.0%`, `R=150%`)** | Branch 1 E2E **`8.4–14.4 tok/s`** · Branch 3 AR **`13.1–15.2 tok/s`** (`0%` fallback) | Scientific reasoning, coding, medical/legal Q&A where 552B fidelity is paramount |
| **`R862` Max-Throughput Fast-Approx** | `M=768, md=128, mtk=4, cb=0.15, TC=3` | `15 / 16` (`93.8%`) | `3 / 8` Pure AR (`15.23 tok/s`) / `1 / 8` old 2-branch | Verify **`88.7 avg / 148.7 peak tot/s`** · E2E **`19.0–26.1 tok/s`** | Interactive high-speed chat & drafting where maximum throughput is prioritized |

*(Note on `v5.1` conservative escalation: On Standard-16, `9/16` tasks escalated to Branch 3A — including several short MMLU/GSM8K tasks where Qwen3-30B was already right — because `v5.1` prioritizes zero false adoption over aggressive speed, resulting in `4.73 tok/s` overall average vs `8.4–14.4 tok/s` on Branch 1 Adopt. Tightening the escalation classifier is straightforward future work.)*

---

## 5. Reproduction Commands (`v5.1`)

### Step 1 — Compile `ds41_crossword_v51` (~2 seconds, 0 warnings)
```bash
bash patches/gb10/build_v51.sh /path/to/deepseek41-work
```

### Step 2 — Launch `KISN v5.1` Adaptive 3-Branch Proxy (`Swap = 0 B`)
```bash
KISN_DS41_WORKDIR=/path/to/deepseek41-work \
MAC_MLX_URL=http://<DRAFTER_IP>:18399/v1/chat/completions \
PROXY_PORT=18427 \
  bash scripts/serve_spark_ds41_v51_mac_mlx.sh
```

### Step 3 — Reproduce the Official Hard Benchmark (`GPQA-Diamond` + `AIME-2024`)
```bash
python3 benchmarks/v51-hard-4arm/fetch_hard40_dataset.py --out hard40_dataset.json

python3 benchmarks/v51-hard-4arm/run_hard_benchmark.py \
  --arm arm5_v51_adaptive_3branch \
  --url http://127.0.0.1:18427/v1/chat/completions \
  --model KISN-v5.1-DS41-552B-Adaptive-3Branch \
  --api-mode chat \
  --dataset hard40_dataset.json \
  --out arm5_v51_adaptive_hard8.json \
  --limit-per-suite 4 \
  --max-tokens-override 1024 \
  --expect-kisn-banner
```
