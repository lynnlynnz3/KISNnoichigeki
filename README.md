# KISNnoichigeki (`V7` / `V6` Series)

**Open-source MIT patches and inference architectures for running frontier sparse MoE models — `Kimi-K3.1-Pro` (2.78T, `V7`) and `DeepSeek-V4.1` (552B, `V6.6.1`) / `LingSante-3.1-flash` (560B) — on Single-Node Unified Memory workstations (`Swap = 0 B`, pure code — zero redistributed model weights).**

*単一 **NVIDIA DGX Spark / ThinkStation PGX（128 GB GB10、`Swap = 0 B`）** を中心に、2.78T（`V7`: Kimi-K3.1-Pro）および 552B / 560B 級フロンティア MoE モデル（`V6` シリーズ）を実用速度で動かす MIT 推論キット＆パッチ集です。`V7` と `V6` シリーズは目的・精度契約が異なるため、それぞれ専用ページに分けて掲載しています。*

---

## 🚀 Editions / シリーズ別専用ページ

| Edition | Target Model & Hardware | Key Characteristics | Dedicated Page |
|---|---|---|---|
| **🆕 `V7` Edition** | **2.78T `Kimi-K3.1-Pro`** on **1× 128 GB DGX Spark (`GB10`) + Remote NVMe Backing** | *Nothing new, scientifically — no new model architecture; an experiment in inference systems engineering.* **Approximate 2-bit SQ2 pipeline (Non-Lossless)**: `41.66 GiB` `balanced` Spine + `5,217` SQ2 Hot Experts (`45.17 GiB`) + Sparse Top-256 CPU INT8 Markov + C++ Product Automaton + State-Adaptive MoE Routing + 100GbE RoCEv2 backing. Prose `8.25` arith / `7.11` agg / `11.81` peak `tok/s`, E2E `2.14 tok/s`, `v1 10/10` (`v2 9/10`) Dev & `v1 4/5` (`v2 3/5`) Held-Out, host `Swap = 0 B` snapshot. | **[👉 Open `V7` Dedicated Page (`kimi-k31-pro-gb10/README.md`)](kimi-k31-pro-gb10/README.md)** |
| **🟢 `V6` Series (`V6.6.2`–`V6.1`)** | **552B `DeepSeek-V4.1`** & **560B `LingSante-3.1-flash`** on **1× DGX Spark (`GB10`)** / **Apple Silicon Mac (`64 GB+`)** / **2-Box** | **Certified Lossless Greedy Speculative Decoding** (`V6.6.1` Track A `22.86 tok/s`, `100/100` `32,386` tok `0/0/0` & Track C `10/10` `0/0/0`, `92/92` adv, `9/9` KV `128..32K` 0-bit, `40/40` het 0-bit), Dynamic Elastic UMA (`Swap = 0 B`), `V6.6.2` 30-second install kit (auto-resolves `benchmarks/kisn-v6-kit`), Apple Silicon Metal & 2-Box (`35.4–40.4 tok/s`), and LingSante 560B clinical guide. | **[👉 Open `V6` Series Dedicated Page (`docs/V6_SERIES.md`)](docs/V6_SERIES.md)** |

---

## 🧭 Hardware & Track Directory / ハードウェア別ガイド

| Hardware / Track | Series | Dedicated Page |
|---|---|---|
| **🆕 Single DGX Spark (`1× GB10`) + Remote NVMe — 2.78T `Kimi-K3.1-Pro`** | **`V7`** *(Approximate, Non-Lossless)* | **[`kimi-k31-pro-gb10/README.md`](kimi-k31-pro-gb10/README.md)** |
| **🟢 Single DGX Spark (`1× GB10`) — 552B `DeepSeek-V4.1`** | **`V6.6.1`** *(Lossless Greedy Track A/C)* | **[`V6` Series Hub](docs/V6_SERIES.md)** · [Single Spark Guide](docs/architectures/SINGLE_DGX_SPARK.md) · [V6.6.1 Certification](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) |
| **🧪 Dual / Multi-DGX Spark (`2×+ GB10`, 200GbE QSFP)** | **`V6.5.1`** *(alpha — untested on 2× Sparks)* | **[Dual DGX Spark Testbed & RFCs](docs/DUAL_DGX_SPARK_TWIN_TESTBED.md)** |
| **🍎 Apple Silicon Mac (`64 GB+` UMA) & Mac + Spark 2-Box** | **`V5.1`–`V6.1`** | **[Apple Silicon & 2-Box Guide](docs/architectures/APPLE_SILICON_AND_2BOX.md)** |
| **🩺 Medical Multimodal (`LingSante-3.1-flash` 560B on 1× Spark)** | **`V6.1`** | **[かんたん導入ガイド（初心者向け）](docs/LINGSANTE_BEGINNER_INSTALL_GUIDE.md)** · [Architecture](docs/LINGSANTE_560B_MULTIMODAL_ARCHITECTURE_AND_INSTALL.md) |
| **📦 Discrete Multi-GPU PC / PC SSD Streaming & Legacy 2.78T RoCEv2** | **`V1`–`V5`** *(Archive)* | **[Discrete PC & 2.78T Archive](docs/architectures/DISCRETE_PC_AND_2.78T_ROCE_ARCHIVE.md)** |

---

## 📂 Repository Map & Full Version Archive

- **[`kimi-k31-pro-gb10/`](kimi-k31-pro-gb10/README.md)** — **`V7`** Single-GB10 `Kimi-K3.1-Pro` (2.78T) engine, C++ Product Automaton, RDMA server, WFSA/DFlash2 tooling, 15-question isolated grader, and audited JSON logs.
- **[`docs/V6_SERIES.md`](docs/V6_SERIES.md)** — **`V6`** Series hub (`V6.6.1` Lossless Greedy Certification, Official 6-Prompt tables, Dynamic Elastic UMA, and 30-second installer quickstart).
- **[`patches/gb10/`](patches/gb10/)** — Single-Spark (`GB10`) `V6.x` C++/CUDA patches (`apply_v66_oracle_parity_fixes.py`, `verify_v661_exp2_exp3_gb10.cpp`, `kisn_v651_dynamic_elastic_pool.cuh`, `apply_crossword_relaxed_r689_v651.py`).
- **[`scripts/`](scripts/)** — Pure MIT `V6.x` self-distillation (`dspark_v651_2bit_self_distill.py`), official `mtp.*` exporter, Dual Spark alpha testbed, and telemetry UI.
- **[`benchmarks/kisn-v6-kit/`](benchmarks/kisn-v6-kit/README.md)** — Universal `V6`/`V6.1` install kit + verified raw JSON logs.
- **[`docs/CORE_TECHNOLOGY.md`](docs/CORE_TECHNOLOGY.md)** & **[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md)** — Original ideas vs. upstream foundations (`llama.cpp`, `io_uring`, GCLOCK, MTP) and contributor guide.

<details>
<summary><b>📚 Full Chronological Version Archive (`V7 → V1`) & Papers (click to expand)</b></summary>

| Version | Dedicated Page | Focus |
|---|---|---|
| **🆕 V7** | [`V7: Kimi-K3.1-Pro (2.78T) on Single 128 GB GB10 + Remote NVMe`](kimi-k31-pro-gb10/README.md) | 93L `balanced` Spine (`41.66 GiB`) + `5,217` SQ2 (`45.17 GiB`) + Sparse Top-256 Markov + C++ Product Automaton + State-Adaptive Routing (Prose `8.25` arith / `7.11` agg / `11.81` peak, E2E `2.14`, `v1 10/10` / `v2 9/10` Dev, `v1 4/5` / `v2 3/5` Held-Out) |
| **V6.6.1** | [`V6.6.1: Lossless Greedy Speculative Decoding Certification & Bug #5 Multi-Step KV Fix`](docs/V6_6_1_LOSSLESS_GREEDY_CERTIFICATION.md) | Exp #1 (`100` unseen Track A `32,386` tok + `10` Track C `1,573` tok `0/0/0`), Exp #2 (`92/92` adv), Exp #3a (`9/9` KV `128..32K` 0-bit + Bug #5 fix), Exp #3b (`40/40` het `6×40L` 0-bit), Exp #4 inductive proof |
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
