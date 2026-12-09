# KISNnoichigeki v4

**Kernel-Integrated Single-Node Inference, Blackwell Native FP4 + DFlash2 (`152 tok/s`), & 2.78T Giant-Model 100GbE RoCEv2 Link (`35B–2.78T` Sparse MoE)**

*既存ハードウェア資源を最大限に活かす、35B〜2.78T 級スパース MoE モデル向けカーネル統合推論ランタイム ＆ 100GbE 巨大モデルリンク（単一 GB10 NVFP4+DFlash2 × 単一 UMA NVMe ストリーミング × 異種マルチ GPU × 2.78T RoCEv2 知識 Oracle）*

> **📄 Technical Papers:** **[v4 2.78T Paper (`Kimi-K3.1-Pro` RDMA v4 + Vertical Shortcuts + `B128` Crossword)](paper/KISNnoichigeki_v4_2.78T_Paper.md)** ([LaTeX](paper/latex_v4/main.tex)) &nbsp;|&nbsp; **[v1–v3 16-page PDF](paper/KISNnoichigeki.pdf)** &nbsp;|&nbsp; **🚀 v4 2.78T Code:** [`benchmarks/kimi-k31-2.78t-rdma-link/`](benchmarks/kimi-k31-2.78t-rdma-link/README.md) &nbsp;|&nbsp; **⚡ Single-GB10 NVFP4+DFlash2:** [`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md) &nbsp;|&nbsp; **Multi-V100:** [`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md) ([🇯🇵](benchmarks/multi-v100-qwen4-35b/README_JA.md))

![KISNnoichigeki Verified All-Platform Benchmark Overview](docs/KISNnoichigeki_Benchmark_Overview.png)

<details>
<summary><b>🖼️ View Architecture Poster (KISNnoichigeki v2 Multi-Model & Narrow-Interconnect Overview)</b></summary>

![KISNnoichigeki v2 Architecture Poster](docs/KISNnoichigeki_v2_Poster.jpg)

</details>

---

## Documentation Map / ドキュメント案内

To keep architecture design, external attributions, and experimental data cleanly separated, the documentation is organized into dedicated pages:

| Page | Contents / 内容 |
|---|---|
| **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** | **Original Core Technologies vs. Adopted Foundations** — Explicit separation of KISNnoichigeki's own kernel/system designs (8 KB/12 KB unit DMA, SVD sketch, Segmented CUDA Graphs, Elastic Arena, `KISN-CS`, 3-tier Tree-SoT + DP) vs. upstream open-source & literature (`llama.cpp`, `io_uring`, GCLOCK, MTP, Skeleton-of-Thought, OCP MXFP4/FP8). |
| **[`docs/CASE_STUDIES_AND_BENCHMARKS.md`](docs/CASE_STUDIES_AND_BENCHMARKS.md)** | **Case Studies, Full Benchmarks & Negative Ablations** — End-to-end verified measurements across 6 hardware/model setups (GB10 510B DeepSeek-V4.1, 2× RTX 3090 lossless FP8-down, 11-GPU heterogeneous PC, 560B LingSante-3.1, Quiet V100 3-Replica DP `304.5 tok/s`, Single-GB10 Qwen4 `ALL4BIT` `100.1 tok/s` `B=1` / `421.7 tok/s` `C=32`, plus negative ablations `R847`–`R856`). |
| **[`paper/KISNnoichigeki_v4_2.78T_Paper.md`](paper/KISNnoichigeki_v4_2.78T_Paper.md)** ([LaTeX](paper/latex_v4/main.tex)) | **🆕 v4 Technical Paper (`2.78T Kimi-K3.1-Pro` over 100GbE RoCEv2)** — `RDMA v4` (`O_DIRECT` + 88 GiB Tier-2 `4.36–6.8 GB/s`, `95.6%` hidden), Tier-1 GCLOCK (`1.06 tok/s`), Vertical Hidden Shortcuts (`-34%` to `-51%` MoE, `1.68–2.23 tok/s`, `5/5` fault-gated), Edge-Seeded Parallel Crossword `B128/B512` (`3.30–7.06 draft / 8.77 total tok/s`, `margin=10.96` poison catch), RoCE Oracle (`6.70 tok/s` = `13.4×`), and SVD negative ablation. |
| **[`docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md`](docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md)** | **🆕 v4/v5 Code & Architecture Technical Deep Dive (🇯🇵/🇺🇸)** — File-by-file reading order, wire RPC byte layouts, `O_DIRECT` unaligned bounce buffers, Tier-1 GCLOCK/scan invariants, vertical shortcut & `llama-graph.cpp` fix, `kimi_crossword_b128` UTF-8 & forbidden-state design, and honest novelty assessment. |
| **[`benchmarks/kimi-k31-2.78t-rdma-link/`](benchmarks/kimi-k31-2.78t-rdma-link/README.md)** | **🆕 v4 Giant-Model 100GbE RoCEv2 Link Code Suite (`2.78T Kimi-K3.1-Pro`, 592.68 GB)** — 12 reproducible sanitized files: `RDMA v4` server, Tier-1 GCLOCK hook, DSpark/`R689`/`R665`/Vertical-Shortcut patches, `kimi_crossword_b128` kernel, Oracle proxy, and real-input SVD probe. |
| **[`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/README.md)** ([V4 NVFP4 + DFlash2](benchmarks/gb10-qwen4-35b/V4_NVFP4_DFLASH2.md)) | **Turnkey Single-GB10 (DGX Spark) Package (V4)** — Full-model Blackwell **`ALL_NVFP4`** / **`ALL_MXFP4`** (552 tensors) + **`DFlash2`** (`122.8 tok/s` avg / **`151.3–152.0` peak** CoT, `110.5` `no-think`, `2,944` `pp2048`, `403.7–421.7` conc, `8/8` exact, `Swap = 0 B`, plus practical chat caveats). |
| **[`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md)** ([🇯🇵 日本語ガイド](benchmarks/multi-v100-qwen4-35b/README_JA.md)) | **Turnkey Multi-V100 (16 GB / 32 GB) Package** — 1-command Volta `SM_70` build, 3/4-replica Data-Parallel launcher, and benchmark (`105.7 tok/s` `B=1` on 2× V100, **`304.5 tok/s`** 1-user 3-Replica Tree-SoT, **`747.6 tok/s`** `C=128`). |
| **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** | Newcomer-friendly codebase map, glossary, data-flow diagrams, and unit-test commands. |
| **[`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md)** | Step-by-step GB10 build, 8 KB MXFP4-down repacking, benchmarking, and Open WebUI setup. |
| **[`paper/KISNnoichigeki.pdf`](paper/KISNnoichigeki.pdf)** ([LaTeX](paper/latex/) · [Markdown](paper/KISNnoichigeki_Paper.md)) | **Full Technical Paper (16-page Preprint PDF + LaTeX Source)** — Complete architecture, `nsys` rooflines, narrow-interconnect multi-GPU analysis, `R855`–`R858` 35B parallel decoding companion study, and 10 negative results. |

---

## Why KISNnoichigeki? / 既存リソースの有効活用というアプローチ

Frontier sparse Mixture-of-Experts (MoE) models now exceed **500 GB** (e.g., **DeepSeek-V4.1-Flash-1017** 510 GB, **LingSante-3.1-flash-MXFP4** 560B). Conventional serving assumes homogeneous datacenter clusters (8× H100 + 900 GB/s NVLink) and Tensor Parallelism (TP).

**KISNnoichigeki** takes the opposite path: **maximizing existing, memory-constrained, and heterogeneous hardware** — such as a single swap-free unified-memory workstation (**Lenovo ThinkStation PGX / NVIDIA GB10**, 117 GiB LPDDR5X UMA + 1 TB NVMe) or a lab fleet of recycled mixed-generation GPUs (**2× RTX 3090 + quiet Tesla V100-SXM2 over PCIe Gen3 x4 + host DRAM**) — without retraining the base model.

---

## Headline Verified Results / 主要実測ハイライト

All runs pass explicit quality gates (`temp=0`, unseen math/reasoning/JP-EN checks, `Swap = 0 B` on UMA). See **[`docs/CASE_STUDIES_AND_BENCHMARKS.md`](docs/CASE_STUDIES_AND_BENCHMARKS.md)** for full tables, rooflines, and negative ablations.

| Case Study | Model & Precision | Hardware | Verified Headline Speed | Quality / Safety |
|---|---|---|---|---|
| **1. Single-Node UMA NVMe (`R846a` / `R859c`)** | 510B `DeepSeek-V4.1-Flash` (8 KB MXFP4-down + DSpark Spec) | 1× NVIDIA GB10 (117 GiB UMA, 1 TB NVMe) | **14.59 AR avg / 16.63 peak** · **`R859c`: 15.16 EN avg / 18.56 peak** | **9/9** exact, `99.3%` Graph replay, `Swap = 0 B` |
| **2. Discrete 3-Tier NVMe (`R851c`)** | 510B `DeepSeek-V4.1-Flash` (**Lossless FP8-down** 12 KB) | 2× RTX 3090 + 128 GiB DDR4 + 2× NVMe RAID0 | **15.77 tok/s avg / 18.58 peak** (`85.3%` hit) | **9/9** exact, **12/12** stop |
| **3. Heterogeneous Multi-GPU (`R781e`/`R850b`)** | 510B `DeepSeek-V4.1-Flash` (`int4` SVD Cold Unit-MoE) | 2× RTX 3090 + 9× V100 (PCIe Gen3 x4) + DRAM | **20.05–25.05 tok/s** `B=1` · **61.64–66.54** conc | **PASS** (`~10 KB/tok` P2P) |
| **4. 560B + Multi-Model Debate (`R853`/`R854`)** | 560B `LingSante-3.1-flash` ↔ 35B `Qwen4` (`KISN-CS`) | 1× GB10 (56 GB Elastic Arena) ↔ Quiet V100s | **5.88–6.64 avg / 7.24 peak** (560B) · **`1.91×` (`2.35×` max) KISN-CS** | `68.5%` Prefix-KV reuse, `Swap = 0 B` |
| **5. Quiet V100 3-Replica DP + Tree-SoT (`R857`/`v2.3`)** | 35B `Qwen4-35B-A3B` (`MXFP4_MOE + MTP-Q8`) | 6× Quiet V100 (`3 × 2× V100` DP, zero 3090s) | **`105.7 tok/s`** `B=1` · **`272–304.5 tok/s`** 1-user SoT · **`747.6`** `C=128` | `5,043 tok` in `16.8 s`, `15/16` EOS |
| **6. Single-GB10 `SM_121a` (`V4` + `DFlash2` / `R858`)** | 35B `Qwen4-35B-A3B` (**`ALL_NVFP4` / `ALL_MXFP4` + `DFlash2 Q8_0`**) | 1× NVIDIA GB10 (`CUDA 13.0 SM_121a`) | **122.8 tok/s avg (`151.3–152.0` peak)** `B=1` CoT · **110.5** `no-think` · **2,944** `pp2048` · **403.7–421.7** conc | **8/8** exact, `Swap = 0 B` |
| **7. 🆕 v4 Giant-Model Link (`2.78T Kimi-K3.1-Pro`)** | **2.78T** `Kimi-K3.1-Pro` (`KLX-IQ1_S`, **592.68 GB**) + DSpark + Vertical Shortcuts + Edge Qwen4 | 1× GB10 (`40 GiB` GCLOCK) ↔ 100GbE RoCEv2 (`88 GiB` `O_DIRECT` Tier-2, `4.36–6.8 GB/s`) | **`1.06 tok/s`** exact · **`1.68–2.23`** vertical shortcut (`-34%` to `-51%` MoE) · **`7.06 draft / 8.77 total`** `B512` Crossword · **`6.70 tok/s`** RoCE Oracle (`13.4×` vs S1, **`96.6`** local) | **5/5** fault-gated (`537→536` `margin=10.96`), `Swap = 0 B` |

---

## Repository Structure / リポジトリ構成

Start with **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** for the core-vs-adopted breakdown and **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** for the reading order.

- [`benchmarks/gb10-qwen4-35b/`](benchmarks/gb10-qwen4-35b/README.md) & [`benchmarks/multi-v100-qwen4-35b/`](benchmarks/multi-v100-qwen4-35b/README.md) — Standalone turnkey build, quantize, launch, and reproducible benchmark packages for Single-GB10 (`SM_121a`) and Multi-V100 (`SM_70`, 16 GB / 32 GB) users.
- [`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md) — Explicit breakdown of KISNnoichigeki original core technologies vs. adopted upstream foundations.
- [`docs/CASE_STUDIES_AND_BENCHMARKS.md`](docs/CASE_STUDIES_AND_BENCHMARKS.md) — All 6 verified hardware case studies, tables, and negative ablation records.
- [`docs/KISNnoichigeki_v2_Poster.jpg`](docs/KISNnoichigeki_v2_Poster.jpg) & [`docs/KISNnoichigeki_Poster.png`](docs/KISNnoichigeki_Poster.png) — 1-page visual architecture & benchmark posters (v2 multi-model orchestration + v1 single-node breakdown).
- [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) & [`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md) — Codebase map, glossary, unit tests, and GB10 reproduction steps.
- [`paper/KISNnoichigeki.pdf`](paper/KISNnoichigeki.pdf), [`paper/latex/`](paper/latex/) & [`paper/KISNnoichigeki_Paper.md`](paper/KISNnoichigeki_Paper.md) — Full 16-page technical preprint PDF, reproducible LaTeX source (`main.tex`, `references.bib`, vector PDF figures), and Japanese/English Markdown edition.
- [`patches/gb10/`](patches/gb10/) — Single-node UMA streaming patch chain (`R819`–`R845` + `R859` Multi-Slot Segmented CUDA Graph `apply_segment_graph_r859.py`, `unit_gpu_r859.cu` with `SPEC_DECAY` & Batch-Union, and standalone CUDA tests `test_down_mxfp4_r844.cu` / `test_batch_union_r859.cu`).
- [`patches/v2_discrete/`](patches/v2_discrete/) — Discrete-GPU 3-tier NVMe streaming engine (`R851c`: 12 KB lossless FP8-down pack builder, `unit_gpu_r851.cu`, 3-in-1 CUDA unit test `test_unit_gpu_v2_r851.cu`, 12Q harness `run_quality_r851.py`).
- [`patches/multimodel/`](patches/multimodel/) — Multi-model orchestration & 560B streaming (`kisn_elastic_arena.cuh`, `apply_elastic_multimodel_r854.py`, `bailingmoe3` 560B `R853` builder/patcher, `kisn_multimodel_router.py` with `KISN-CS` debate + 3-tier length-adaptive `kisn-parallel-sot` + 10 s SSE keep-alive, `kisn_dp_load_balancer.py` for multi-replica Data-Parallel serving, `test_kisn_multimodel_router.py`, and sample config).
- [`patches/multi_gpu/`](patches/multi_gpu/) — Heterogeneous multi-GPU + DRAM patch set (`R777`, `R817`, `R850` `int4`-sketch VRAM + DRAM cold Unit-MoE, standalone unit test `test_unit_moe_int4_r850.cu`, dual-GPU preload).
- [`scripts/`](scripts/) — Build & serve scripts (`build_gb10_r845.sh`, `serve_gb10_webui.sh`, `serve_multigpu_webui.sh`), mobile-responsive & public-hardened live telemetry dashboard (`kisn_visualizer.py` with `KISN_PUBLIC_MODE=1` rate limiting & concurrency guards), multi-GPU/terminal monitors, and DSpark distillation suite (`dspark_*`).

---

## Quick Start (Single-Node GB10 + Open WebUI / Live Visualizer) / クイックスタート

See [`docs/REPRODUCTION_GB10.md`](docs/REPRODUCTION_GB10.md) for full build and 8 KB repacking steps. Once built:

```bash
# 1. Start the R846a GB10 inference server (72 GiB unit cache, swap-free on 117 GiB UMA)
KISN_WORKDIR=/path/to/deepseek41-work PORT=18305 bash scripts/serve_gb10_webui.sh

# 2. Start the lightweight Open WebUI proxy (or kisn_multimodel_router.py for multi-model + Parallel-SoT)
KISN_UPSTREAM=http://127.0.0.1:18305 KISN_LISTEN_PORT=18306 python3 scripts/kisn_webui_proxy.py

# 3. Optional: start the mobile-responsive live telemetry visualizer (add KISN_PUBLIC_MODE=1 for rate-limited public demos)
KISN_UPSTREAM=http://127.0.0.1:18306 KISN_VIZ_PORT=8098 python3 scripts/kisn_visualizer.py

# 4. Optional: start Open WebUI
docker run -d --name kisn-open-webui --network host \
  -e PORT=8097 -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False \
  -e ENABLE_TITLE_GENERATION=False -e ENABLE_TAGS_GENERATION=False \
  -e ENABLE_FOLLOW_UP_GENERATION=False -e ENABLE_AUTOCOMPLETE_GENERATION=False \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:18306/v1 -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

Then open `http://<YOUR_HOST>:8098/` (live visualizer) or `http://<YOUR_HOST>:8097/` (Open WebUI) in your desktop or smartphone browser.

---

## Roadmap / ロードマップ

- **Fixed-$T$ 2-Slot Segmented CUDA Graphs + Batch-Union Unit Deduplication**: Eliminate speculative verification graph recaptures (`R849a`) and deduplicate shared unit reads across small verification windows (`W=3..4`) for NVMe-streamed 510B–560B MoEs.
- **Native Blackwell `SM_121` W4A4 / NVFP4 + MTP Integration**: Combine 4-bit dense/attention/output weights with Blackwell native FP4 Tensor Core kernels to push single-GB10 `B=1` beyond 130+ tok/s.
- **Latent / KV-Space Multi-Model Orchestration (v3 Direction)**: Move beyond compressed JSON state packets (`KISN-CS`) toward shared-spine swappable specialist unit packs and lightweight cross-model KV projectors.
- **`Q8_0` Engram Upgrade**: Upgrade the 197B Engram lookup table from `Q2_K` (64.5 GB) to near-lossless `Q8_0` (~209 GB, 272 B/row — still fits inside one 4 KB `O_DIRECT` sector).

---

## Development Provenance & Acknowledgements / 開発体制と謝辞

This entire software system was built **100% through vibe coding** — under the human author's architectural direction, hardware constraints, experimental hypotheses, and strict correctness/quality verification — in collaboration with three generations of AI coding agents:

1. **OpenAI Codex**: Authored the majority of the foundational system — Strata host/CPU/GPU offloading, heterogeneous multi-GPU placement and cold-weight caching, early unit-level SVD streaming kernels, Engram Direct foundations, and extensive experimental harnesses.
2. **Anthropic Claude**: Contributed intermediate architecture exploration, multi-GPU pipeline refinement, debugging, and optimization iterations.
3. **Google DeepMind Antigravity (Gemini)**: Carried out the v1/v2 integration, profiling, and release phases — GB10 8 KB zero-copy DMA (`R846a`), DSpark diagnosis (`R849a`), discrete 3-tier lossless FP8-down streaming (`R851c`), 560B `LingSante-3.1` streaming (`R853`), Elastic Arena + `KISN-CS` debate (`R854`), 3-tier Tree-SoT + 3-replica quiet V100 DP (`R855`–`R858`), mobile/public-hardened visualizer, technical posters, paper authoring, and open-source packaging.
4. **Upstream Open-Source Community**: Built upon [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp), Linux `io_uring`, Open WebUI, and evaluated on open-weights **DeepSeek-V4.1-Flash-1017**, **LingSante-3.1-flash-MXFP4**, and **Qwen4-35B-A3B**.

---

## License

MIT License — see [`LICENSE`](LICENSE).
