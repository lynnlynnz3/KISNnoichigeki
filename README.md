# KISNnoichigeki

[🇯🇵 日本語 (Japanese)](README_JA.md) · ⚡ **[NEW: V8 `ASCH` Universal Compiler & 100% Lossless Pure MXFP4 (`ds41-mxfp4-lossless-gb10`)](ds41-mxfp4-lossless-gb10/README.md)** · 📄 **[Preprint PDF (v3.3)](paper/KISN_ECC_KTR4_Preprint.pdf)** ([DOI: `10.5281/zenodo.25402880`](https://doi.org/10.5281/zenodo.25402880)) · 📘 **[How It Fits & ECC Guide](docs/HOW_IT_FITS_AND_RUNS_EN.md)** · 📊 **[Benchmarks & Methodology](docs/BENCHMARKS_AND_METHODOLOGY_EN.md)** · [`ds41-trellis-v2` (DeepSeek 552B)](ds41-trellis-v2/README.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](kimi-k31-pro-gb10/README.md) · 🎨 **[`kisn-visual-ep` (FP16 Image/Video Engine)](kisn-visual-ep/README.md)** · 🧩 **[`kisn-matrix-automaton` (GPU/FPGA Matrix Automaton)](kisn-matrix-automaton/README.md)**

> **⚡ KISNnoichigeki V8 (`v8.0-asch-mxfp4`, 2026-12-26)**: Introduces the **Universal `'ASCH'` v1.1 Automaton Scheduler Compiler** + **100% Lossless Pure MXFP4 (`KL = 0.000`) `llama.cpp` Engine** supporting **DeepSeek-V4.1-Flash (552B)**, **LingSante-3.1-flash (560B)**, **NemoChonk-Flash (422B-A24B)**, and **Kimi-3.1-Pro (2.78T)** with automatic scaling across **PCIe Gen 4 NVMe, Gen 5 NVMe, and 200G RoCE NVMe-oF**. On a single stock Gen 4 DGX Spark (`4.85 GiB/s`, `Swap = 0 B`): **`19.30–28.35 tok/s`** same-context chat, **`10.13 COLD / 10.18 WARM tok/s`** 6-domain switching, and **`8.41 tok/s`** (`0` drops) on official `knapcio/speedbench --mode quick` (**`83.5%`** SSD-bandwidth-normalized efficiency vs. custom single-model C++). → **[Full V8 Package, Poster & Raw Logs](ds41-mxfp4-lossless-gb10/README.md)**

Open-source MIT CUDA kernels, `llama.cpp` runtime integrations, deterministic `< 10 µs` Product-Automaton controllers, and turnkey kits for running frontier sparse MoE models (**`DeepSeek-V4.1-Flash-1214` 552B** & **`Kimi-K3.1-Pro` 2.78T**) on **single workstations (`1× DGX Spark`) or an around `$5,000` used-parts standalone PC (`6× V100 16GB via OCuLink + 2× RTX 3090 24GB`)** via **`KTR4` (`ECC-KTR4` — Adaptive Mixed-Precision MoE with Selective 4-Bit HARQ Re-Verification)**.

> **No Magic — Exact Byte Math (Why This Is Real Systems Engineering, Not Fake Compression)**:
> - **We do NOT cram 2.78T into 100 GiB of VRAM.** On disk (local NVMe RAID), `Kimi-K3.1-Pro` (`2.78T`, `92` MoE layers × `896` experts = `82,432` experts) occupies **`713.6 GiB` in 2-bit SQ2/V8MB** (`8.865 MiB/expert`) plus **`1.56 TB` in official 4-bit** (`Full-SQ4` HARQ store).
> - Inside our **`144 GiB` VRAM** (`6× V100 16GB + 2× RTX 3090 24GB`), we pin the **`41.7 GiB` Dense/Attention Spine** plus **`9,021–9,843` hot experts (`~11–12%` of all `82,432` experts)** in VRAM, **`6,000` warm experts (`52 GiB`)** in Host DRAM Tier-2 cache, and stream cold tail experts / selective 4-bit HARQ corrections on demand from NVMe RAID.
> - Only `552B` **`DeepSeek-V4.1`** (`97.44 GiB` `KTR3` mixed `1.0–3.0b`) and `560B` **`LingSante-3.1`** (`100.22 GiB`) fit 100% resident in `128–144 GiB` (`0 B` MoE SSD reads on the fast path).
> - **Scope & Honest Disclosure**: Pure code, patches, scripts, and unedited raw benchmark logs only — zero model weights are redistributed. `KTR4` is an **adaptive mixed-precision** engine, not a mathematical bitwise lossless guarantee.

---

## Live 1.0x Uncut Streaming Demo: Kimi 2.78T (`~$5,000` PC) vs. DeepSeek 552B (`1× DGX Spark`)

![Live 1.0x Uncut Food Debate: Kimi-K3.1-Pro (2.78T, 6x V100 + 2x RTX 3090 PC) vs DeepSeek-V4.1 (552B, 1x DGX Spark)](docs/demo_food_debate_en.gif)

*100% uncut 1.0x real-time live SSE capture (`72.8s`, updated with **Prefill-HARQ + `SPINE-TP4` Rev 2**): [Download MP4 (`514 KB`)](docs/demo_food_debate_en.mp4) · [Unedited Per-Token Timestamp JSON Log](docs/demo_food_debate_en_raw_log.json)*

<details>
<summary><b>Hardware Photo: The Actual ~$5,000 Used-Parts Rig (6× V100 16GB via OCuLink + 2× RTX 3090 24GB)</b></summary>

<p align="center">
  <img src="docs/orchestra_oculink_4k_rig.jpg" alt="Around $5,000 standalone rig: 6x Tesla V100 16GB via OCuLink + 2x RTX 3090 24GB" width="600" />
</p>

</details>

> **Honest Note on Prefill Delay (Shown Uncut with In-Video Captions, Both Sides `ECC-KTR4` ON)**:
> - **`DeepSeek-V4.1` (552B on `1× DGX Spark`, `ECC-KTR4` ON + `KMA` GPU Automaton, `Swap = 0 B`)** keeps all `384/384` `KTR3` experts resident in `128 GB` UMA (`0.000 GB` MoE SSD reads), so prefill TTFT is **`1.14–1.45s`** (`7.74–8.58 tok/s` here while `ECC-KTR4` 4-bit MXFP4 NVMe HARQ dynamically verifies low-margin English tokens; `16.2–16.9 tok/s` on Japanese).
> - **`Kimi-K3.1-Pro` (2.78T on `~$5,000` `144 GiB` VRAM PC, `SPINE-TP4` Rev 2 + `Prefill-HARQ online` + Full-SQ4 `ECC-KTR4` ON)** holds `9,021` hot experts in 8-GPU VRAM (`~11%` of `82,432`) + `6,000` warm experts in Host DRAM (`52 GiB`) and gates NVMe cold prefill via **Prefill-HARQ** with same-layer Hot∥Cold CUDA overlap — cutting uncut live TTFT down to **`6.79s` (Turn 1) / `8.47s` (Turn 3)** (down from `10.49s / 23.64s`, **`2.79×` faster multi-turn TTFT**!). Decode runs Full-SQ4 `ECC-KTR4` live at **`2.90–3.68 tok/s`** here (`5.09–7.59 tok/s` lightweight `KTR4`; `10.0–11.2 tok/s` Direct-AR with `ECC-KTR4` OFF).

<details>
<summary><b>Full Verbatim Unedited Streaming Chat Log — Both Models ECC-KTR4 ON (Click to Expand)</b></summary>

- **Turn 1 — `Kimi-K3.1-Pro` (2.78T, `~$5,000` PC, `Prefill-HARQ` + `ECC-KTR4` ON)** (`49 tok` · **`TTFT 6.79s`** · `2.90 tok/s` Full-SQ4 · `Wall 23.33s`):  
  > Ramen is Japan's ultimate comfort food—hot broth, hand-made noodles, and toppings that hug you back for bed! Sushi may be pretty, but it's cold, one-bite, and mostly leaves the fish to do the work.
- **Turn 2 — `DeepSeek-V4.1` (552B, `1× DGX Spark`, `ECC-KTR4` ON)** (`69 tok` · `TTFT 1.14s` · **`7.74 tok/s`** · `Wall 9.92s`):  
  > Ramen hugs your stomach with warmth, but sushi delivers precision: every bite balances rice, fish, and wasabi in a deliberate act of flavor engineering, not just comfort. Calling sushi "cold" misses its point—fresh nigiri is served at body temperature, and its clean simplicity lets pristine fish speak louder than any broth ever could.
- **Turn 3 — `Kimi-K3.1-Pro` (2.78T, `~$5,000` PC, `Prefill-HARQ` + `ECC-KTR4` ON)** (`61 tok` · **`TTFT 8.47s`** · `3.68 tok/s` Full-SQ4 · `Wall 24.77s`):  
  > Sure, sushi is a tidy little recrect—one bite and you're gone; ramen gives you broth, noodles, egg, pork, and another slurp! Precision is lovely, but if pristine fish speaks louder than broth ever could, that's deaf—ramen's long simmered stock talks in bass notes.
- **Turn 4 — `DeepSeek-V4.1` (552B, `1× DGX Spark`, `ECC-KTR4` ON)** (`61 tok` · `TTFT 1.45s` · **`8.58 tok/s`** · `Wall 8.44s`):  
  > Precision is tidy theater, but ramen's simmered stock sings bass notes across a whole bowl—that's sustained flavor dialogue, not one-act sushi. A single bite ends the conversation; ramen keeps slurping verse after verse, egg and pork harmonizing into comfort you can't rush.

</details>

---

## 1. At-a-Glance Verified Benchmarks (`T = 0`, Unedited Raw Logs)

> **Full Measurement Protocol & Audit Tables**: See **[Benchmark Methodology & Verified Results](docs/BENCHMARKS_AND_METHODOLOGY_EN.md)** for exact `tok/s`, E2E, Swap, Gate-1, 4-Arm Ablation, 1-Token AR PPL, and 33Q audit methodology.

### 1-1. `DeepSeek-V4.1-Flash-1214` (552B, `40` MoE layers × `384` experts)

| Hardware | Mode & Workload | Measured Decode (`tok/s`) | Verified Quality & Parity | Raw Logs |
|---|---|---:|---|---|
| **Single `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR4` Pure AR** *(Daily Chat Default, 4-bit MXFP4 Selective Overlay)* | **JA `16.4–17.5`** · Rust `17.24` · Math `16.2–18.7`<br/>*(8-query error-suite mean `15.64`)* | **`probes48` `47/48` (`97.9%`)** · **Degradation `0/38 (0.0%)`** · Mean KL **`0.0178` (`17.3×` lower)** · WikiText-2 PPL **`4.49`** (`-27.1%`) · GSM8K `19/20` (`20/20` math-exact) · LCB **`6/6`** · AIME24 **`4/5`** · Error Suite **`5/5`** | [`bench_ktr4_ar`](ds41-trellis-v2/benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) · [`4arm`](ds41-trellis-v2/benchmarks/ktr4_4arm_ablation_summary.json) · [`std_eval`](ds41-trellis-v2/benchmarks/ktr4_v31_std_eval_results.json) |
| **Single `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR4` All-in-One** *(Co-resident `DSpark Q8_0` + `BF16 Vision`)* | **Vision JSON `35.93`** · Seq **`29.10`** · Long512 **`25.76`** · Code `16.50`<br/>*(JA/EN prose only: `11.5–14.0`)* | `5.6%` verify rate (`173.4 ms` avg); exact Vision OCR & Chart JSON | [`bench8_ktr4`](ds41-trellis-v2/benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **Single `1× DGX Spark`** (`128 GB` UMA, `Swap = 0 B`) | **`KTR3` Pure AR** *(100% Zero-SSD Baseline, No KTR4)* | **JA `19.7–20.3`** *(Overall Mean **`19.95`**)* | `probes48` `38/48` (`79.2%`), Top-5 `47/48`, WikiText-2 PPL `6.16` | [`bench6_ktr3`](ds41-trellis-v2/benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **Standalone PC (`~$5,000` used) `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR4` Pure AR** *(8-GPU EP, `24 GiB` Exact-4bit Host DRAM)* | **JA `30.28`** · Rust **`30.21`** · Math `28.3–29.0`<br/>*(8-query mean **`27.56`**)* | **`probes48` `48/48` (`100.0%` Top-1!)** · Mean KL **`0.0200`** (median `0.0007`) · `5.7%` HARQ (`57.2 ms` avg) | [`bench_ktr4_orch_ar`](ds41-trellis-v2/benchmarks/bench_ds41_ktr4_ar_orch_8gpu.json) · [`probes48`](ds41-trellis-v2/benchmarks/probes48_orch_ktr4_ar.json) |
| **Standalone PC (`~$5,000` used) `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR4` All-in-One** *(8-GPU EP + `DSpark` + `BF16 Vision`)* | **Vision JSON `66.96`** · Math **`36.54`** · Seq **`35.06`** · Code **`29.62`** · Vision OCR **`28.38`** · Prose `20.0–21.2` *(8-task mean **`32.29`**)* | `4.3%` HARQ (`74.6 ms` avg) · `100%` DSpark acc on Vision JSON · Exact OCR/JSON | [`bench8_ktr4_orch`](ds41-trellis-v2/benchmarks/bench8_ds41_ktr4_dspark_vision_orch_8gpu.json) |
| **Standalone PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR3` All-in-One** *(100% Zero-SSD EP + `DSpark` + Vision)* | **Vision JSON `67.44`** · Seq **`56.11`** · Code **`52.60`** · **JA/EN Prose `29.7–30.4`** | Prefill `197–218 tok/s` · **`0.000 GB`** MoE SSD reads | [`bench8_orch`](ds41-trellis-v2/benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

> *Why All-in-One JA prose (`11.5–14.0 tok/s`) is slower than Pure AR JA (`16.4–17.5 tok/s`) on `1× DGX Spark`: co-residing `7.43 GiB` DSpark + `0.91 GiB` BF16 Vision inside `128 GB` UMA trims pinned MoE from `97.44 → 88.5 GiB`, causing `~9 GiB` cold tail NVMe reads on Japanese prose. Pure AR (Zero-SSD) keeps all `384/384` experts resident for `16.4–19.95 tok/s` Japanese, and the `144 GiB` standalone PC keeps All-in-One 100% Zero-SSD (`29.7–30.4 tok/s` JA, `52.6–67.4 tok/s` Code/Vision).*

### 1-2. `Kimi-K3.1-Pro` (2.78T, `93` layers · `92` MoE layers × `896` experts)

> **Summary on `~$5,000` PC (`6× V100 16GB [OCuLink] + 2× RTX 3090`, `144 GiB` VRAM)**: **`~5+ tok/s` with `ECC-KTR4` ON** (accuracy-first default; `5.09–5.18 tok/s` JP chat / `6.3–16.2 tok/s` GSM8K & Code, `90.9–100%` non-code 15Q), and **`10–11.2 tok/s` without `ECC-KTR4`** (`ECC-KTR4` OFF, `SPINE-TP4` fast Direct-AR).

| Hardware | Mode & Configuration | `ECC-KTR4` | Measured Decode (`tok/s`) | Verified Quality (Honest 33Q Audit) | Raw Logs |
|---|---|---|---:|---|---|
| **Standalone PC (`~$5,000` used) `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB`) | **Lightweight `KTR4` + Auto-AR** *(Accuracy-First Default, `Full k=16`, `PREFILL_MAX_COLD=4`)* | **ON** | **JP Chat `5.09–5.18`** *(E2E `19.5–20.7s`)* · **GSM8K/Code `6.3–16.2`** | Non-code 15Q **`10/11 (90.9%)`** · GSM8K `7/10` · Auditor `3/4` · Exec Python `2/9` | [`eval15q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) |
| **Standalone PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB`) | **`V8MB` + `Fast-GEMV` + Top-4 Selective Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`) | **ON (Full-SQ4)** | **JP Chat `3.37–4.21`** · `B1/B2` `5.0` E2E<br/>*(Verify `6,119 → 2,008 ms`, `3.05×` faster)* | **Official 15Q `12/15` (`11/11` [100%] non-code PASS!)** · `0` timeouts · `76.2%` DRAM Full-SQ4 hit *(Exec Python `1/9` under `CODE_MAX_COLD=0` — open trade-off)* | [`fix4_15q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](kimi-k31-pro-gb10/results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |
| **Standalone PC (`~$5,000` used) `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **Public Full-Stack `SPINE-TP4` × 4-GPU EP** (`run_kimi_ktr4_spine_tp4_full_stack.sh`, Bounded Prefetch `2T/32`) | **ON / OFF** *(3-Arm Cold E2E)* | **Lightweight `2.81` · Full-SQ4 `2.08` · Direct-AR OFF `4.95` tok/s** *(mean cold E2E; agg `2.26 / 1.89 / 4.69`)* | `41/76` (`54.0%`) / `47/88` (`53.4%`) top-1 flips repaired · `code_cuda 1.85` (`4.20×` vs unbounded 4T `0.44`) · `math_euler 7.54` (OFF) | [`spine_tp4_3arm`](kimi-k31-pro-gb10/results/bench_kimi_public_spine_tp4_full_stack.json) |
| **Standalone PC (`~$5,000` used) `6× V100 16GB (OCuLink) + 2× RTX 3090`** (`144 GiB` VRAM) | **`SPINE-TP4` × `8-GPU EP` Fast Direct-AR** (`Full k=16`, `V8MB`, `Fast-GEMV T=1`, Exact `FP32` AllReduce) | **OFF** *(Fast Mode)* | **`10.0–11.2`** *(93L step `88.6–90.7 ms`, live JA `11.22`, HTTP `9.95–10.44`)*<br/>*(Ref `k=8`: **`13.1`** [`76.1 ms`])* | Clean Japanese & English streaming chat (`9,843` VRAM slots, `6,624` `V8MB`, exact `FP32` AR; live demo above) | [`BENCHMARKS`](docs/BENCHMARKS_AND_METHODOLOGY_EN.md) |
| **Standalone PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`pipeline_3gpu` Fast Chat Direct-AR** (`Full k=16`, `V8MB` 4-bit Top-1,024, `Fast-GEMV`) | **OFF** *(Fast Mode)* | **`8.15–8.85`** *(E2E `5.96–7.02`)*<br/>*(Ref `k=8`: `9.73`)* | Clean Japanese & technical prose; `6,624` `V8MB` experts resident at `0 B` extra VRAM | [`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md) |

#### Prefill-HARQ & `SPINE-TP4` Rev 2 (5-Arm Fresh-Boot TTFT A/B on Kimi 2.78T, `ECC-KTR4` ON, `T=0`, 6 Prompts)

*Honest metric separation: because baseline hit VRAM-full LRU eviction spikes on `code_cuda` (`39.4s`) and `ja_keigo` (`83.8s`), we report **Normal-4 Prompt Mean**, **All-6 Median**, and **Max Tail TTFT** separately — never flattering averages with baseline spikes ([raw JSON](kimi-k31-pro-gb10/results/bench_kimi_prefill_harq_5arm_orch.json)).*

| Arm (Fresh Boot, `DRAM=6000` [`52 GiB`]) | VRAM `sq2_cap` | Norm-4 Mean TTFT | All-6 Median TTFT | Max Tail TTFT | Honest 6-Prompt Output Audit |
|---|---:|---:|---:|---:|---|
| `0. Baseline` (`PREFILL_MAX_COLD=4`) | `7,608` | `12.60 s` | `16.20 s` | `83.85 s` | `5/6` non-empty (`code_cuda` 0t; VRAM-full LRU thrash) |
| **`1. Method A (online, 1-Pass + Hot∥Cold Overlap)`** | `7,608` | **`9.12 s`** (`1.38×`) | **`8.45 s`** (`1.92×`) | **`12.84 s`** (`6.5×`) | **`6/6` clean**, **`100%` LRU hit** across all 6 prompts |
| **`2. Method B (spec, 2-Pass Parallel RAID Burst)`** | `7,608` | **`6.81 s`** (`1.85×`) | **`6.18 s`** (`2.62×`) | **`10.38 s`** (`8.1×`) | `5/6` (4-thread RAID burst `1.26–1.47s`; `ja_chat` echo) |
| `3. Hybrid` (`spec` + `online`, 4-GPU MoE) | `7,608` | `12.25 s` | `10.93 s` | `18.87 s` | `5/6` (Pass-1 + RAID burst + Method A Pass-2) |
| **`4. SPINE-TP4 Rev 2 (8-GPU Shared MoE + Fused AR)`** | **`9,021`** (`+18.6%`) | `12.16 s` | `11.06 s` | `18.11 s` | **`6/6` best quality** (`0` CoT leak on 157t; `+29%` decode; `0`-bit-diff fused AR) |

#### Multi-Word Attention Overhaul (`KIMI_V7_ATTN_FAST=1`, v3.3) & Operational Guardrails
- **Exact Split-KV Multi-Word FlashDecoding DSA + Split-V KDA (`+0 B` VRAM, [`kimi_v7_v100_spine_tp8.cu`](kimi-k31-pro-gb10/src/kimi_v7_v100_spine_tp8.cu))**: On `4× V100` (`ctx=3072, T=1`), DSA latency drops **`3.227 → 0.643 ms/layer` (`5.02×`)** and 93-layer Attention drops **`99.7 → 37.6 ms` (`2.65×`)**; at `T=8` (`tree`/multi-word), DSA drops **`3.708 → 1.444 ms` (`2.57×`)** (`93L Attn 146.8 → 92.7 ms`, `1.58×`). Real-weight 4-layer Gate-1 ([`test_kimi_v7_attn_fast_gate1.py`](kimi-k31-pro-gb10/src/test_kimi_v7_attn_fast_gate1.py)): **`cos = 1.0000000`** (`max_diff = 1.43e-6`) at `T=1` and **`0.9999999`** at `T=8 / T=32 / Tree(n=8)`.
- **Full 93-Layer Operational Validation**: **`100%` exact Needle-in-a-Haystack extraction** from `~3,800` tokens (`ECC-KTR4` ON); structured JSON Multi-Word **`DSpark` (`tree_budget=12, pool_cap=24`)** reaches **`tau = 7.44` tok/round (`17.6 tok/s` decode / `13.20 tok/s` E2E)**; opt-in 64-dim **Multi-Word × Multi-Dim Crossword DSA (`KIMI_V7_DSA_CROSSWORD=1`)** retains **`cos = 0.9985–0.9991`** on real weights with zero KV cache drift.
- **Honest Factual Guardrail (`--ktr4-verify-max-cold 2`)**: Setting `verify_max_cold=0` disables cold-expert HARQ recovery (`0/48` flips repaired on historical proper nouns/years), whereas `--ktr4-verify-max-cold 2` with `--prose-spec-branch-pool-cap 0` restores **`12/19 (63.2%)`** top-1 factual repair in live Open WebUI chat (`TTFT 3.43s`, `3.92 tok/s`).

---

## 2. How 2.78T & 552B Run on 128–144 GiB VRAM + NVMe & Recover Accuracy (`ECC-KTR4`)

> **Full Visual Technical Deep-Dive**: Read **[How KISNnoichigeki Fits & Runs 552B–2.78T + ECC-KTR4 Accuracy Recovery](docs/HOW_IT_FITS_AND_RUNS_EN.md)** for step-by-step memory math, Neuron Functions (`KTR3`/`V8MB`), the `< 10 µs` Product Automaton, `ECC-KTR4` Type-II HARQ, and Heterogeneous Parallelism (`EP × Spine`).

![How KISNnoichigeki Fits & Runs 2.78T & 552B in 128-144 GiB](docs/kisnnoichigeki_how_it_fits_en.jpg)

![ECC-KTR4 Type-II HARQ Dynamic Error Correction](docs/kisnnoichigeki_ecc_ktr4_harq_en.jpg)

![Pillar 2: Deterministic < 10 us C++ Product Automaton](docs/kisnnoichigeki_product_automaton_en.jpg)

1. **Ultra-Low-Bit Resident Fast Path (`~92–95%` of tokens, zero extra I/O)**:
   - **DS41 (552B)**: `KTR3` (`97.44 GiB` UMA / `106.97 GiB` EP) keeps all `384/384` routed experts resident using mixed `1.0–3.0b` Warp-SOA Trellis (`0.000 GB` MoE SSD reads).
   - **Kimi (2.78T)**: `V8MB` packs the top `1,024` neurons in 4-bit + `1,136` in 2-bit inside the exact same `8.86 MiB` SQ2 VRAM slot (`0 B` extra VRAM), paired with `T=1` `Fast-GEMV` (`34/34` Gate-1 PASS, `cos=1.00000000`, `det=0`).
2. **`< 10 µs` Deterministic Product Automaton**:
   - Tracks logit margin (`z1 - z2`), router-weighted low-bit exposure, 2-gram flip history (with empirical self-demotion), UTF-8 / Anti-Echo / Cycle-Breaker / Syntax-PDA (`CODE_SYNTAX` & `--ktr4-strict-digits`), live policy updates (`update_policy()`), and specialist adapters (`Ktr4AdapterCallback`).
3. **Surgical Dynamic Compensation (`~5–10%` of tokens, not static pruning)**:
   - Instead of permanently discarding precision or rare domain experts, `ECC-KTR4` keeps the full 4-bit store intact in Host DRAM / NVMe and dynamically compensates ONLY uncertain tokens (narrow margins, years/digits/units, rare proper nouns, code brackets) via selective 4-bit verification (`Official 4-bit MXFP4` on DS41; `Full-SQ4` + cold-expert recovery on Kimi) — delivering high accuracy without re-encoding or paying 4-bit bandwidth on every token.

### Controlled 4-Arm Ablation (`DeepSeek-V4.1` 552B on `1× DGX Spark`, `Swap = 0 B`)

| Arm | Exact Prefill | Decode Selective Verify | `probes48` Top-1 | Mean KL (`nats`) | Degradation | Decode Speed | Error Suite |
|---|---|---|---:|---:|---:|---:|---:|
| Arm A (`KTR3` only) | OFF | OFF | `38/48` (`79.2%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` |
| Arm B (Prefill only) | **ON** | OFF | `45/48` (`93.8%`) | `0.0272` (`11.3×` lower) | `1/38` | **`19.06 tok/s`** | `4/5` |
| Arm C (Decode only) | OFF | **ON** | `39/48` (`81.2%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` |
| **Arm D (Full `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`0.0178` (`17.3×` lower)** | **`0/38` (`0.0%`)** | `15.22 tok/s` | **`5/5`** |

---

## 3. Supported Targets & Quickstart

| # | Platform | Target Model | Install & Launch | Status |
|---|---|---|---|---|
| **1** | **Single `1× DGX Spark`** (`128 GB` UMA) | `DeepSeek-V4.1` (552B) | [`install_ktr4_dgx_spark.sh`](ds41-trellis-v2/install_ktr4_dgx_spark.sh) · [`run_server_dgx_spark.sh`](ds41-trellis-v2/scripts/run_server_dgx_spark.sh) | **Verified on silicon** |
| **2** | **Dual `2× 4TB DGX Spark`** (`256 GB`, `200GbE`) | `Kimi-K3.1-Pro` (2.78T) | [`install_kimi_ktr4_dgx_spark.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_dgx_spark.sh) · [`run_kimi_ktr4_dual_dgx_spark.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_dual_dgx_spark.sh) | Turnkey ready *(untested on 2× Sparks)* |
| **3** | **`V100×N + RTX 3090×N` PC** (`sm_70;sm_86`) | `DeepSeek-V4.1` (552B) | [`install_ktr4_v100_32g_3090.sh`](ds41-trellis-v2/install_ktr4_v100_32g_3090.sh) · [`run_server_ktr4_4xv100_32g_2x3090.sh`](ds41-trellis-v2/scripts/run_server_ktr4_4xv100_32g_2x3090.sh) | **Verified on silicon** |
| **4** | **`V100×N + RTX 3090×N` PC** (`sm_70;sm_86`, NVMe RAID) | `Kimi-K3.1-Pro` (2.78T) | [`install_kimi_ktr4_4xv100_32g_2x3090.sh`](kimi-k31-pro-gb10/install_kimi_ktr4_4xv100_32g_2x3090.sh) · [`run_kimi_ktr4_6xv100_16g_2x3090.sh`](kimi-k31-pro-gb10/run_kimi_ktr4_6xv100_16g_2x3090.sh) | **Verified on silicon** |

```bash
# DeepSeek-V4.1 (552B) on 1x DGX Spark:
cd ds41-trellis-v2 && ./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src
LLAMA_KTR4_ECC=1 ./scripts/run_server_dgx_spark.sh

# Kimi-K3.1-Pro (2.78T) on standalone V100xN + RTX 3090xN PC:
cd kimi-k31-pro-gb10 && ./install_kimi_ktr4_4xv100_32g_2x3090.sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./run_kimi_ktr4_6xv100_16g_2x3090.sh
```

> **Architecture Vision (`10GbE` Loosely-Coupled Cluster — Blueprint, Untested On-Site)**: Scales MoE across asymmetric leftover PCs (e.g. `32×` `8 GB GPU + 32 GB DRAM`) over standard `10GbE` by shipping only `10–14 KiB`/tok FP16 activations instead of `9–18 MiB` weights (`~1,000×` less traffic; `~33.8 ms/round` single-hop wire baseline for Kimi `92L × T=16`, scaling with per-layer worker fanout).

---

## 4. Repository Map & Version Archive

- **[`ds41-trellis-v2/`](ds41-trellis-v2/README.md)** — `DeepSeek-V4.1-Flash-1214` (552B) `KTR4` / `KTR3` / `KTR2` kernels, runtime, encoders, installers, and raw benchmark logs *(standalone mirror: [`lynnlynnz3/ds41-trellis-v2`](https://github.com/lynnlynnz3/ds41-trellis-v2))*.
- **[`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md)** — `Kimi-K3.1-Pro` (2.78T) `KTR4` / `V8MB` / `V7` Spine & MoE CUDA engines, C++ Product Automaton, launchers, and audited 33Q/4T logs.
- **[`docs/HOW_IT_FITS_AND_RUNS_EN.md`](docs/HOW_IT_FITS_AND_RUNS_EN.md)** — Visual technical deep-dive: why 2.78T & 552B fit and run fast (Neuron Functions, `< 10 µs` Product Automaton, Heterogeneous EP × Spine Parallelism) and how `ECC-KTR4` HARQ recovers accuracy.
- **[`docs/BENCHMARKS_AND_METHODOLOGY_EN.md`](docs/BENCHMARKS_AND_METHODOLOGY_EN.md)** — Complete speed & accuracy measurement methodology, Gate-1 verification, consolidated result tables, and offline re-verification commands.
- **[`README_JA.md`](README_JA.md)** — Complete Japanese documentation tree ([`HOW_IT_FITS_AND_RUNS_JA.md`](docs/HOW_IT_FITS_AND_RUNS_JA.md), [`ds41-trellis-v2/README_JA.md`](ds41-trellis-v2/README_JA.md), [`kimi-k31-pro-gb10/README_JA.md`](kimi-k31-pro-gb10/README_JA.md)).
- **[`scripts/kimi_ds41_oyako_chat.py`](scripts/kimi_ds41_oyako_chat.py)** — Multi-node live chat demo pairing `Kimi 2.78T` ↔ `DeepSeek 552B`.
- **[`docs/V6_SERIES.md`](docs/V6_SERIES.md)** — Lossless Greedy `V6.6.1` certification (`22.86 tok/s`, `100/100`), Apple Silicon Mac Metal (`64 GB+`), and [`LingSante-3.1-flash` 560B clinical guide](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md).

<details>
<summary><b>Gate-1 Verification Summary & Chronological Archive (`V7 → V1`, click to expand)</b></summary>

### Gate-1 Component Self-Tests
- DS41 `KTR4` v3.2: `12/12` PASS (`runtime/test_kisn_ktr4_ecc.cpp`, `-Wall -Wextra -Werror`) + `6/6` Auto-Bypass PASS
- Kimi `KTR4`: `12/12` PASS (`src/test_kimi_ktr4_automaton_ecc.py`) + `13/13` C++ Automaton PASS
- Kimi Spine `T=1` Fast-GEMV: `34/34` PASS (`RTX 3090` + `Tesla V100`, `cos=1.00000000`, `det=0`)
- Kimi Rank-Windowed `lowbit` Full-SQ4 Overlay: 7-GPU `TEST 1A..3D` PASS (`warm_1L = 2.19 ms`, zero-tail-digging `lookups = 0`)

### Chronological Version Archive (`V7 → V1`) & Papers

| Version | Dedicated Page | Focus |
|---|---|---|
| **V7** | [`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md) | 2.78T Kimi on 1× 128 GB GB10 + 100GbE RoCEv2 backing (Prose `8.25` arith / `7.11` agg / `11.81` peak, E2E `2.14`) |
| **V6.6.1** | [`docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md`](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) | Lossless Greedy Speculative Decoding Certification (`100/100` `32,386` tok `0/0/0`, Bug #5 KV fix) |
| **V6.6** | [`docs/V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md`](docs/V6_6_ORACLE_HIDDEN_QUANT_BOUNDARY_AND_LOSSLESS_PARITY.md) | 4-bit Oracle hidden quantization-boundary bug fixes & `6/6` parity |
| **V6.5.1** | [`docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md`](docs/V6_5_1_DYNAMIC_UMA_DSPARK_AND_TWIN_SPARK.md) | Dynamic Elastic UMA (`25.45–25.86` avg / `29.82` pk, `Swap=0 B`) & Dual Spark RFCs |
| **V6.1.0** | [`docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md`](docs/versions/V6_UNIVERSAL_SELF_DRAFTER_AND_INSTALL_KIT.md) | Universal Self-Drafter, `64 GB` Apple Metal (`6.14/8.78`), Mac+Spark (`35.4–40.4`) |
| **V5.1–5.3** | [`V5.3`](docs/V5_3_PARALLEL_PREFILL_EARLY_ABORT_AND_ABLATION.md) · [`V5.2`](docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md) · [`V5.1`](docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md) · [`V5 2.78T`](docs/versions/V5_2.78T_CROSSWORD_B512.md) | Parallel prefill, early abort, adaptive 3-branch Crossword |
| **V1–V4** | [`V4`](docs/versions/V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [`V3`](docs/versions/V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [`V2`](docs/versions/V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [`V1`](docs/versions/V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md) | [V4 2.78T Paper](paper/KISNnoichigeki_v4_2.78T_Paper.md) · [V1–V3 16-Page Paper PDF](paper/KISNnoichigeki.pdf) |

</details>

---

## Note on Original NVIDIA DGX Systems (`DGX-1 V100`, `DGX-2`, `DGX A100`) & Dual `2× 4TB DGX Spark`

- **Original NVIDIA DGX (`DGX-1` / `DGX-2` / `DGX A100` — Hardware Projection, Untested On-Site)**: Because our `~$5,000` test rig (`6× V100 16GB` via OCuLink + `2× RTX 3090 24GB` = `144 GiB` VRAM, `7.27 TB/s` aggregate) already runs on `sm_70` V100s over PCIe/OCuLink, **original DGX systems should match or exceed these numbers** (see [detailed bandwidth & NVLink analysis](docs/HOW_IT_FITS_AND_RUNS_EN.md#5-1-projected-performance-on-original-dgx-systems-dgx-1--dgx-2--dgx-a100)):
  - **`DGX-1` (`8× V100-SXM2 32GB`, `256 GiB` VRAM, `512 GB` RAM, `7.2 TB/s` HBM2, `300 GB/s` NVLink)**: Virtually identical HBM2 bandwidth (`7.2` vs `7.27 TB/s`), **10×–40× faster inter-GPU NVLink** than OCuLink, `+112 GiB` VRAM, and `4×` Host RAM. Expected **equal or faster** on DS41 552B `ECC-KTR4` and **meaningfully faster** on Kimi 2.78T (NVLink slashes TP AllReduce from `~8–11 ms` to `~1–2 ms`, while `~200 GiB` MoE VRAM + `512 GB` RAM absorbs almost all Full-SQ4 HARQ SSD reads).
  - **`DGX-1` (`8× V100-SXM2 16GB`, `128 GiB` VRAM, `512 GB` RAM, NVLink)**: Kimi 2.78T fits cleanly (`42.5 GiB` Spine + `~78 GiB` MoE VRAM + `512 GB` RAM) and runs **equal or faster** via NVLink; DS41 552B Pure AR `ECC-KTR4` runs comparably by setting `LLAMA_TRELLIS_CACHE_GB=96–100` (with `512 GB` RAM absorbing Engram + Exact-4bit MXFP4).
  - **`DGX-2` (`16× V100 32GB`, `512 GiB`, NVSwitch) & `DGX A100` (`8× A100 80GB`, `640 GiB`, `16 TB/s`)**: `DGX-2` can pin virtually the entire Kimi `V8MB` + Spine 100% resident in VRAM (Zero-SSD / Zero-PCIe), and `DGX A100` offers `2.2×` HBM bandwidth (~`1.5–3×` faster expected).
- **Dual `2× 4TB DGX Spark` (`256 GB` UMA + `200GbE`)**: Turnkey scripts for running **`Kimi-K3.1-Pro` (2.78T)** on **`2× 4TB DGX Sparks`** (`install_kimi_ktr4_dgx_spark.sh` and `run_kimi_ktr4_dual_dgx_spark.sh`) are included, though we do not have a 2-Spark environment to test them on hardware yet. The current script uses a simple **1-node compute + 1-node `200GbE` RoCEv2 memory/NVMe backing** layout; physically, **`TP2 × EP2` over `200GbE` RoCEv2** (splitting Dense Spine `TP2` and MoE `EP2` across both GB10s for `546 GB/s` aggregate bandwidth and `~170–180 GiB` / `~19,000` locally resident experts, with `< 3 ms/tok` AllReduce overhead) should roughly double single-user speed (`~9.5–10.5 tok/s` raw / `~5.5–7.5 tok/s` `ECC-KTR4` on Kimi; `~28–35 tok/s` on DS41 552B). If you have a second DGX Spark, we would love to see someone try and build out `TP2 × EP2`! See [`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md).

---

## License & Acknowledgments

MIT License — see [`LICENSE`](LICENSE). Built atop [`llama.cpp`](https://github.com/ggml-org/llama.cpp); DS41 per-expert rate-allocation was inspired by [akakeishin's DS41-1214 routing analysis](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781) (all routing counts and bitmaps in this repo were independently measured under MIT). No model weights are distributed.
