# KISNnoichigeki v5.2

**3-Branch Adaptive Crossword + Branch 3C Step-Level Partial AR + Controlled 6-Arm `Hard-16` Audit (`552B MoE / 748.49B` Total, `Swap = 0 B`, Fail-Closed HTTP 503) + `R862` `SM_121a` Full-TC MXFP4 PTX on 1× GB10: `5/16 (31.2%, R>=100%)` Hard-16 vs `4/16` Matched Pure AR (`Arm 6`) & `3/16` Small Model (`Arm 1`) · Up to `2.19×` Faster on Hard-16 B1/B3B Hits · `16/16 (v5.1)` / `15/16 (v5.2, MMLU 8/8)` Standard-16 · `88.7 avg / 148.7 peak tok/s` Verify (`R862` Fast-Approx) · 2.78T `Kimi-K3.1-Pro` at `10.22 total tok/s`**

*単一 GB10（117 GiB UMA, `Swap = 0 B`）＋ 100GbE RoCEv2・既存 GPU 群で、35B〜**552B MoE（748.49B 総パラメータ）**〜**2.78T** 級スパース MoE モデルを実用速度と大型モデル本来の推論精度の両立へ引き上げるカーネル統合推論ランタイム*

> **🚀 Latest (`v5.2` Arm-6 Control, Branch 3C & Hard-16 Audit):** **[🆕 `v5.2` Controlled Arm-6, Branch 3C, Hard-16 (`5/16` vs `4/16` Arm 6) & DSV4 KV/CSA Rollback Audit](docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md)** &nbsp;|&nbsp; **[`v5.1` 5-Arm Audit & Parameter Disclosure](docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)** &nbsp;|&nbsp; **[Raw Audit JSONs & Repro Scripts](benchmarks/v51-hard-4arm/README.md)** &nbsp;|&nbsp; **[Mac MLX + DGX Spark `R862` PTX (`148.7 tok/s`)](docs/MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md)** &nbsp;|&nbsp; **[1-Box Standalone Spark Guide](docs/SINGLE_DGX_SPARK_DS41_V5_INSTALL.md)** &nbsp;|&nbsp; **📄 2.78T Paper:** **[Markdown](paper/KISNnoichigeki_v4_2.78T_Paper.md)** ([LaTeX](paper/latex_v4/main.tex))

---

## 🆕 `v5.2` Headline: Controlled 6-Arm `Hard-16` Audit, Branch 3C & DSV4 KV/CSA Self-Test (`1× GB10`, `Swap = 0 B`)

> **Transparent Disclosure (Model Size, Quantization & Method):**
> - **Exact Parameter Count:** `DeepSeek-V4.1-Flash-1017` loads **`748.49 B` total parameters** (`334.72 GiB`, `3.84 BPW` MXFP4/Q4_K GGUF, 44 shards): **`552.0 B` MoE Transformer backbone** (`543.58 B` routed experts + `~8.4 B` dense/shared/attn/embed, matching HF) + **`196.5 B` Engram lookup tables** (`O_DIRECT + io_uring`).
> - **All 6 External Code-Audit Fixes Landed in `v5.2`** ([`ds41_crossword_v52.cpp`](patches/gb10/ds41_crossword_v52.cpp), [`serve_spark_ds41_v52_adaptive.py`](scripts/serve_spark_ds41_v52_adaptive.py)): ① Strict HTTP `503` fail-closed (no unverified HTTP `200` fallback), ② Full-sequence `0..n_draft-1` critical scan in C++ (no 24-wrinkle blind spot), ③ Opening `pos <= 2` protects digits/MCQ/EOG/high-margin conflicts, ④ Exact `1024`-token budget parity across Arm 5 & Arm 6, ⑤ Mandatory startup `CHECK_KV_REUSE` gate (caught upstream DSV4 compressed-KV rollback leak `cos=0.9486, max_diff=5.30` and safely gated it!), ⑥ Explicit `3.84 BPW` quantization disclosure for Arm 2 Strict Full-Expert AR.

| Controlled 6-Arm Audit (`Hard-16`: `GPQA 8 + AIME 8`, `Hard-8`: `GPQA 4 + AIME 4`, `max_tokens=1024`) | Hard-8 Score | **Hard-16 Score** | **Recovery $R$ (`Hard-16`)** | Avg Wall (`Hard-16`) | Notes (`1× GB10`, `Swap = 0 B`) |
|---|---:|---:|---:|---:|---|
| **Arm 1:** Small Model Alone (`Qwen3-30B-A3B-4bit`, M1 Max MLX) | `1 / 8` (`12.5%`) | `3 / 16` (`18.8%`) | `0.0%` *(base)* | `11.0 s` | Fast drafter ceiling (`43°C`) |
| **Arm 2:** Strict Full-Expert Quantized AR *(`3.84 BPW`, zero dynamic pruning `M=2304, md=2304`)* | **`3 / 8` (`37.5%`)** | — | — | `146.8 s` *(Hard-8)* | `4.90 avg / 5.89 peak tok/s` (`50°C`) |
| **Arm 3:** `R862` Aggressive Approx Pure AR *(`M=768, md=128, mtk=4, cb=0.15, TC=3`)* | **`3 / 8` (`37.5%`)** | `4 / 16` (`25.0%`) | `100.0%` | `60.6 s` | `15.23–15.32 tok/s` (`59°C`) |
| **Arm 4:** Old `v5` 2-Branch Crossword (`R862`) | `1 / 8` (`12.5%`) | `3 / 16` (`18.8%`) | **`0.0%`** | `18.5 s` | Confirmed `R=0%` on hard multi-step reasoning (`48°C`) |
| **🆕 Arm 6: Matched Pure AR (NO Crossword, `M=768, md=256, mtk=0, cb=0, TC=3`)** | **`3 / 8` (`37.5%`)** | **`4 / 16` (`25.0%`)** | **`100.0%`** *(exact control)* | **`67.3 s`** | `14.35 tok/s` on same `ds41_crossword_v52` process (`58°C`) |
| **🆕 Arm 5 (`v5.2`): Adaptive 3-Branch + Branch 3C (`M=768, md=256, mtk=0, cb=0, TC=3`)** | **`3 / 8` (`37.5%`, `73.2 s`)** | **`5 / 16` (`31.2%`)** | **`200.0%` (`>= 100%`!)** | `79.8 s` (`+18.5%`) | **`2` B1 (`2.19×` faster on `GPQA_03`) · `1` B3B (`KV=1`, `1.23×` faster on `AIME24_07`) · `3` B3C (`942t` kept, `AIME24_01 PASS`) · `10` B3A · `0` FB (`57°C`)** |

→ Full 6-arm tables, `CHECK_KV_REUSE` upstream DSV4 discovery, honest `Hard-16` / `Standard-16` trade-offs, and raw JSON audit files: **[`docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md`](docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md)** · **[`benchmarks/v51-hard-4arm/`](benchmarks/v51-hard-4arm/README.md)**

---

## 🔥 V5 Headline: Single-User (`B=1` Chat) Verified Achievements on 1× GB10 (`Swap = 0 B`)

> **No Oracle Routing Mixed In (Oracle 逃げなし・シングルチャット実測):** Every number below is **single-user (`B = 1` chat)** with **100% of answer tokens passing through all layers of the target 510B / 2.78T model**. Mixed-routing averages (`V4 RoCE Oracle`) are excluded here so pure frontier-model throughput is unmistakable.

### Key V5 Milestones (All 100% Through All Target-Model Layers)
1. **🆕 510B `DeepSeek-V4.1-Flash-1017` × V5 `B128/B512` Crossword (1× GB10 Local 8 KB NVMe + 72 GiB Arena)** — **Cold: `19.3–30.4` draft / `20.8–38.4` total tok/s** (`488-tok` 1-pass E2E `25.7 s` = `19.0 tok/s` E2E) · **Warm: `33.8–90.7` draft / `36.5–114.1` total tok/s** (`70.3–73.4%` Arena hit, `90.7–96.7%` valid, **`2.0×–7.5×`** vs. `R859c` AR, `Swap = 0 B`).
2. **🆕 2.78T `Kimi-K3.1-Pro` × V5 `B128/B512` Crossword + Partitioned Tier-1 Hot/Scratch Cache (`mid_topk=4`)** — **`7.34–7.86` draft / `8.87–10.22` total tok/s (`20.4×` vs. Stage 1)**: Partitioning GB10's `40 GiB` Tier-1 GPU cache into `35.1 GiB` Hot + `384`-slot Cold Scratch Ring raised B512 Tier-1 hits from **`0.0% → 16.6%` (`-32.3 GB/pass`)**, sniper-catching `"537"→"536"` (`margin=10.96`), `"思路"→"問題"` (`margin=9.4`), and `"anything"→"lists"` (`margin=8.1`).
3. **Pure 2.78T Provisional Hidden Shortcuts (`仮hidden`, zero Qwen4 / zero Oracle)** — **`1.68 tok/s`** (`S0_mid_topk8`, `-34.2%` MoE) → **`2.23 tok/s`** (`S2_mid_topk4`, **`-51.4%` MoE**, **`-64.2%` RDMA/tok = `2.63 GB/tok`**, `Tier-1 hit 49.8%`, **5/5 PASS**, hits **98% of the `6 GB/s` 2-NVMe roofline**).
4. **Pure 2.78T Exact Streaming (`RDMA v4` + Tier-1 GCLOCK, zero Qwen4 / zero shortcut)** — `0.50 → 1.06 tok/s` (`2.1×`, `4/4` exact): `O_DIRECT` + `88 GiB` prefaulted Tier-2 DRAM (`4.36–6.8 GB/s`, `7.0×` vs. buffered `v3`, `95.6%` wire hidden).

| Target Model & V5 Mode (Single-User Chat, 100% Through All Layers) | Edge Draft Board? | Weight Transfer / Hit | Verified Speed | Quality / Fault Gate |
|---|---|---:|---:|---|
| **🆕 510B `DeepSeek-V4.1-Flash` — Silent Mac MLX + 1× GB10 `R862` Full-TC PTX ([Setup](docs/MAC_MLX_PLUS_DGX_SPARK_AND_SM121_MXFP4_PTX.md))** | **M1 Max 64 GB MLX over 1GbE LAN (Zero RoCE)** | `68 GiB` Arena (`73.4%` hit), **`union=0.249` (`-75.1%` LPDDR5X)**, **`Gate+Up+Down` all on `SM_121a` `mxf8f6f4`** + `-ub 512` + `md=128` + `mtk=4` | **510B Verify: `88.7 avg / 148.7 peak total tok/s` (`2.25×` vs R859) · E2E `19.0–26.1 tok/s` (Cold & Hot)** | **`15/16` exact match (MMLU `7/8`, GSM8K `4/4`, HumanEval `4/4`), `42–47°C`, `Swap = 0 B`** |
| **🆕 510B `DeepSeek-V4.1-Flash` — 100% Standalone 1× GB10 ([Setup](docs/SINGLE_DGX_SPARK_DS41_V5_INSTALL.md))** | **Local `Qwen4-35B` on same GB10 (Zero RoCE)** | Local 8 KB NVMe, `44 GiB` Arena (**`63–68%`** hit) | **E2E `11.2–14.3` · Hot 510B `66–87` / `99–115` tok/s** | **`5/5` (100%)** poison fixed + live `255→510` catch, **`Swap = 0 B`** |
| **🆕 510B `DeepSeek-V4.1-Flash` — V5 Full-Arena 1× GB10 (`72 GiB`)** | Qwen4 draft → **100% verified by all 510B layers** | Local 8 KB NVMe, **`70.3–73.4%`** Arena hit | **Cold `19–30` / `21–38` · Hot `34–91` / `37–114` tok/s** (E2E avg `17.1` / peak `48.3`) | **`10/10` (100%)** poison fixed, `90.7–96.7%` valid, `Swap = 0 B` |
| **🆕 2.78T `Kimi-K3.1-Pro` — V5 `B128/B512` Crossword + Tier-1 Hot/Scratch** | Qwen4 draft → **100% verified by all 92 layers of 2.78T** | **`0.46 GB/tok`**, **`16.6%`** Tier-1 hit (`-32 GB/pass`) | **`7.34–7.86` draft / `8.87–10.22` total tok/s** (`20.4×` vs S1) | Sniper catch: `"537"→"536"`, `"思路"→"問題"`, `"anything"→"lists"` |
| **2.78T `Kimi-K3.1-Pro` — Pure 2.78T 仮hidden (`S0` / `S2`)** | **None (pure 2.78T)** | **`-34%` to `-51%` MoE**, `2.63 GB/tok` (`-64%` RDMA) | **`1.68` (`S0`) → `2.23 tok/s` (`S2`)** | **5/5 PASS** (`98%` of NVMe roofline, `Swap = 0 B`) |
| **2.78T `Kimi-K3.1-Pro` — Pure 2.78T Exact (`RDMA v4` + GCLOCK)** | **None (pure 2.78T)** | `7.34 GB/tok`, `95.6%` wire hidden | `1.03–1.06 tok/s` (`2.1×` vs S1) | `4/4` exact, `Swap = 0 B` |

→ Full single-user V5 report (510B DS41 + 2.78T Kimi `10.22 tok/s` + honest caveats): **[`docs/versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md`](docs/versions/V5_DS41_510B_AND_KIMI_2.78T_REPORT.md)** · **[`docs/versions/V5_2.78T_CROSSWORD_B512.md`](docs/versions/V5_2.78T_CROSSWORD_B512.md)**

![DeepSeek-V4.1-Flash-1017 Community Speed Comparison vs. KISNnoichigeki V1-V5](docs/KISNnoichigeki_DS41_Community_Comparison.png)

---

## 📚 Version Pages (`V5 → V1`) / バージョン別ページ一覧

Each generation of KISNnoichigeki has its own dedicated page while preserving all original papers, code, and reproducible benchmarks:

| Version | Dedicated Page | Focus & Verified Headline Results |
|---|---|---|
| **🆕 V5.2 (Top)** | **[`V5.2: Controlled Arm-6, Branch 3C & Hard-16 Audit`](docs/V5_2_ARM6_BRANCH3C_AND_HARD16_AUDIT.md)** | Matched Pure AR `Arm 6` (`4/16`, `67.3 s`) vs `v5.2` Branch 3C (`5/16 = 31.2%`, `R>=100%`, `942t` kept, `2.19×` faster on `GPQA_03` B1 & `1.23×` on `AIME24_07` B3B `KV=1`), all 6 code-audit fixes (HTTP 503 fail-closed, full-sequence critical scan), and startup `CHECK_KV_REUSE` gate catching upstream DSV4 compressed-KV rollback leak. |
| **V5.1** | **[`V5.1: 3-Branch Adaptive Crossword & 5-Arm Hard Audit`](docs/V5_1_ADAPTIVE_3BRANCH_AND_4ARM_AUDIT.md)** | Unified single-process `552B/748.49B` Verify + Direct AR escalation (`0 B` extra RAM, `0%` unverified fallback, `MID_TOPK=0, CACHE_BONUS=0.0, M_DEMAND=256`): **`16/16 (100%)` Standard-16** (rescued `MMLU_ML`), **`4/8 (50%, GPQA 3/4, R>=100%)` Controlled 5-Arm Hard Audit** at **`13.1–15.2 tok/s` AR** (`~3×` vs Strict Full-Expert AR `4.90 tok/s`). |
| **V5** | **[`V5: 2.78T Parallel Crossword B512 + 仮hidden`](docs/versions/V5_2.78T_CROSSWORD_B512.md)** | Pure 2.78T **仮hidden** vertical shortcuts (**`1.68–2.23 tok/s`**, **`-51.4%` MoE**, **`-64.2%` RDMA/tok**, **5/5** fault-gated) + Edge-Seeded `B128/B512` Parallel Crossword (**`7.06 draft / 8.77 total tok/s`**, `17.5×` vs S1) + OpenAI SSE proxy (`Swap = 0 B`). |
| **V4** | **[`V4: 100GbE RoCEv2 RDMA v4 (2.78T) & GB10 NVFP4+DFlash2`](docs/versions/V4_RDMA_2.78T_AND_GB10_NVFP4.md)** | `O_DIRECT` + 88 GiB Tier-2 DRAM (`4.36–6.8 GB/s`, `95.6%` hidden), Tier-1 GCLOCK (`1.06 tok/s` exact), RoCE Oracle (`6.70 tok/s`), real-input SVD negative result, **and** Single-GB10 Qwen4 `ALL_NVFP4 + DFlash2` (**`122.8` avg / `152.0 tok/s` peak**, `8/8` exact). |
| **V3** | **[`V3: Tree-SoT, Multi-V100 3-Replica DP, GB10 ALL4BIT & R859`](docs/versions/V3_PARALLEL_SOT_MULTI_V100_GB10.md)** | Quiet 6× V100 3-Replica DP (`105.7 tok/s` `B=1`, **`304.5 tok/s`** 1-user Tree-SoT, **`747.6 tok/s`** `C=128`), Single-GB10 `ALL4BIT` (`100.1 tok/s` `B=1` / `421.7` `C=32`), and `R859c` Multi-Slot CUDA Graphs (`15.16` EN avg / `18.56` peak on 510B). |
| **V2** | **[`V2: Discrete Lossless FP8-Down (R851c) & 560B Orchestra`](docs/versions/V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md)** | 2× RTX 3090 + 128 GiB DDR4 + NVMe RAID0 lossless 12 KB FP8-down (**`15.77 avg / 18.58 peak tok/s`**, `9/9` exact) + 560B `LingSante-3.1` (`5.88–6.64 avg / 7.24 peak`) + `SIGUSR1/2` Elastic Arena + `1.91×` (`2.35×` max) `KISN-CS` compressed debate. |
| **V1** | **[`V1: Single-Node GB10 8 KB NVMe & 11-GPU Heterogeneous MoE`](docs/versions/V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)** | 510B `DeepSeek-V4.1-Flash` on 1× GB10 (**`14.59 avg / 16.63 peak tok/s`**, `99.3%` Segmented CUDA Graphs, `0.068 ms` 197B Engram Direct, `Swap = 0 B`) and 2× RTX 3090 + 9× V100 (`20.05–25.05 tok/s` `B=1` / `66.54` conc, `~10 KB/tok` P2P). |

![KISNnoichigeki Verified All-Platform Benchmark Overview](docs/KISNnoichigeki_Benchmark_Overview.png)

<details>
<summary><b>🖼️ View Architecture Poster (KISNnoichigeki v2 Multi-Model & Narrow-Interconnect Overview)</b></summary>

![KISNnoichigeki v2 Architecture Poster](docs/KISNnoichigeki_v2_Poster.jpg)

</details>

---

## Documentation & Code Map / 論文・技術解説・コード案内

| Resource | Contents / 内容 |
|---|---|
| **[`docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md`](docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md)** | **V4/V5 Technical Code Deep Dive & Honest Novelty Assessment (🇯🇵/🇺🇸)** — File-by-file walkthrough of `RDMA v4`, Tier-1 GCLOCK, vertical 仮hidden shortcut (`llama-graph.cpp` fix), `kimi_crossword_b128`, and novelty positioning. |
| **[`paper/KISNnoichigeki_v4_2.78T_Paper.md`](paper/KISNnoichigeki_v4_2.78T_Paper.md)** ([LaTeX](paper/latex_v4/main.tex)) | **V4/V5 2.78T Technical Paper** — `RDMA v4`, Tier-1 working-set cliff, vertical 仮hidden shortcuts (`S0`–`S3`), `B128/B512` Crossword (`CW00`–`CW04`), RoCE Oracle, and real-input SVD negative result. |
| **[`paper/KISNnoichigeki.pdf`](paper/KISNnoichigeki.pdf)** ([LaTeX](paper/latex/) · [Markdown](paper/KISNnoichigeki_Paper.md)) | **V1–V3 16-Page Technical Preprint PDF** — GB10 8 KB DMA, `nsys` rooflines, narrow-interconnect multi-GPU, discrete lossless FP8-down, Elastic Arena + `KISN-CS`, `R855`–`R858` companion study, and 10 negative results. |
| **[`benchmarks/kimi-k31-2.78t-rdma-link/`](benchmarks/kimi-k31-2.78t-rdma-link/README.md)** | **V4/V5 2.78T Code Suite (13 files)** — `RDMA v4` server, Tier-1 GCLOCK hook, vertical 仮hidden patch, `kimi_crossword_b128.cpp`, `serve_kimi_v5_crossword_proxy.py`, and SVD probe. |
| **[`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md)** & **[`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md)** ([🇯🇵](benchmarks/multi-v100-qwen4-35b/README_JA.md)) | **Turnkey Single-GB10 (`SM_121a` NVFP4+DFlash2) & Multi-V100 (`SM_70` 3-Replica DP)** build, quantize, launch, and benchmark packages. |
| **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** | Explicit separation of KISNnoichigeki original core technologies vs. adopted upstream foundations (`llama.cpp`, `io_uring`, GCLOCK, MTP, SoT, OCP MXFP4/FP8). |
| **[`docs/CASE_STUDIES_AND_BENCHMARKS.md`](docs/CASE_STUDIES_AND_BENCHMARKS.md)** | Complete V1–V3 verified benchmark tables across 6 platforms plus negative ablations (`R847`–`R856`). |
| **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** & **[`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md)** | Newcomer-friendly codebase map, glossary, unit tests, and GB10 reproduction steps. |

---

## Repository Structure / リポジトリ構成

- [`docs/versions/`](docs/versions/) — Dedicated **V5, V4, V3, V2, V1** release & architecture pages.
- [`benchmarks/kimi-k31-2.78t-rdma-link/`](benchmarks/kimi-k31-2.78t-rdma-link/README.md) — **V4/V5** 2.78T `Kimi-K3.1-Pro` 100GbE RoCEv2 streaming, vertical 仮hidden shortcut, and `B128/B512` Crossword suite.
- [`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/README.md) & [`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md) — **V3/V4** Single-GB10 (`SM_121a`) and Multi-V100 (`SM_70`) turnkey packages.
- [`paper/`](paper/) — **V4/V5** 2.78T paper (`KISNnoichigeki_v4_2.78T_Paper.md` + `latex_v4/`) and **V1–V3** 16-page preprint (`KISNnoichigeki.pdf` + `latex/`).
- [`patches/gb10/`](patches/gb10/), [`patches/v2_discrete/`](patches/v2_discrete/), [`patches/multimodel/`](patches/multimodel/), [`patches/multi_gpu/`](patches/multi_gpu/) — **V1–V3** kernel & router patches (`R777`–`R859`).
- [`scripts/`](scripts/) — Build/serve scripts, live telemetry visualizer (`kisn_visualizer.py`), and DSpark distillation tools.

---

## Development Provenance & Acknowledgements / 開発体制と謝辞

This entire software system was built **100% through vibe coding** — under the human author's architectural direction, hardware constraints, experimental hypotheses, and strict correctness/quality verification — in collaboration with three generations of AI coding agents:

1. **OpenAI Codex**: Authored the majority of the foundational V1 system — Strata host/CPU/GPU offloading, heterogeneous multi-GPU placement and cold-weight caching, early unit-level SVD streaming kernels, Engram Direct foundations, and extensive experimental harnesses.
2. **Anthropic Claude**: Contributed intermediate architecture exploration, multi-GPU pipeline refinement, debugging, and optimization iterations.
3. **Google DeepMind Antigravity (Gemini)**: Carried out V1–V5 integration, profiling, and release phases — GB10 8 KB zero-copy DMA (`R846a`), discrete 3-tier lossless FP8-down (`R851c`), 560B `LingSante-3.1` & Elastic `KISN-CS` debate (`R853`–`R854`), 3-tier Tree-SoT + 3-replica quiet V100 DP (`R855`–`R858`), `R859` Multi-Slot Graphs, GB10 `ALL_NVFP4 + DFlash2`, **2.78T `RDMA v4` (`O_DIRECT` + Tier-2 DRAM)**, **Vertical 仮hidden Shortcuts**, **`B128/B512` Parallel Crossword**, papers, and open-source packaging.
4. **Upstream Open-Source Community**: Built upon [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp), Linux `io_uring`, `rdma-core` (`libibverbs`), Open WebUI, and evaluated on open-weights **Kimi-K3.1-Pro (2.78T)**, **DeepSeek-V4.1-Flash-1017 (510B)**, **LingSante-3.1-flash-MXFP4 (560B)**, and **Qwen4-35B-A3B**.

---

## License

MIT License — see [`LICENSE`](LICENSE).
