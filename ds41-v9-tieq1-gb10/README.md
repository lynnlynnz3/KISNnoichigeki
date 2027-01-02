# KISNnoichigeki V9 (`ds41-tieq`) — Pure `TIEQ1` (`1.531 bpw`) + `EB64` Eigen-Bypass (`+0.038 bpp`) + `TXDR-TIEQ1` + `PM6_Sim`

[🇯🇵 日本語 (Japanese)](README_JA.md) · [⬆️ KISNnoichigeki Root](../README.md) · 🚀 **[Standalone Repo (`lynnlynnz3/ds41-tieq`)](https://github.com/lynnlynnz3/ds41-tieq)** · 📦 **[Prebuilt ARM64 Release (`v1.0-tieq1`, 13 binaries)](https://github.com/lynnlynnz3/ds41-tieq/releases/tag/v1.0-tieq1)** · 📊 **[Raw Benchmark JSON](benchmarks/v9_sub1152_pm6_live_8prompt.json)**

> **🚀 Standalone DS41-TIEQ Repository**: For clean `git clone` / `make -j8 all` of V9 alone (without V8.1 or legacy archives), go directly to **[`https://github.com/lynnlynnz3/ds41-tieq`](https://github.com/lynnlynnz3/ds41-tieq)**.

<p align="center">
  <img src="docs/kisn_v9_tieq1_poster_en.jpg" alt="KISNnoichigeki V9 Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim Technical Poster (English)" width="960" />
</p>

### Architecture Block Diagram & Execution Timing Chart

<p align="center">
  <img src="docs/kisn_v9_block_diagram_en.jpg" alt="KISNnoichigeki V9 Architecture Block Diagram (English)" width="960" />
</p>
<p align="center">
  <img src="docs/kisn_v9_timing_chart_en.jpg" alt="KISNnoichigeki V9 Execution Timing Chart (English)" width="960" />
</p>

Zero-dependency MIT CUDA (`sm_121a`) engine, pack builders, and zero-copy `sendfile()` streamer for running **`DeepSeek-V4.1-Flash-1214` (552B MoE, 40 layers × 384 experts)** with a **100% Pure `TIEQ1` stack** (no runtime MXFP4) on **1× NVIDIA DGX Spark (`128 GB` UMA, `Swap = 0 B`, `0 B` register spill)**:

1. **In-RAM Base Model (`SynapseDirect-TIEQ1` Block-LDLQ + `EB64` Rank-64 Gate/Up INT4 Eigen-Bypass — DEFAULT)**:
   - Base `TIEQ1` (`97.03 GiB`, `1.531 bpw`) uses 3-Tier DP (`L=10` trellis + `pi_e` neuron budgeting + Block-LDLQ) in Walsh–Hadamard `FWHT-64` space (`WikiText-2 Base_PPL = 2.9983`).
   - **Rank-64 Gate/Up INT4 Eigen-Bypass (`EB64`, `+2.40 GiB`, `+0.038 bpp`, built by `convert_eb64_bypass`)** projects exact Gate/Up residuals onto top-64 activation eigenvectors $U_{64}$ (`cuSOLVER`), lowering `WikiText-2 Base_PPL` to **`2.9447`** (`-0.0536`, nearly `2×` better than `Orig TIEQ v1` `5.6258`) and reducing `PM6_Sim` trigger rate (`30.9% → 28.1%`). `sd_server` auto-detects `eb64_u.bin` inside `--pack-dir` (or via `SD_EIGEN_BYPASS_DIR`) and automatically deducts `2.40 GiB` from `--cache-gb` so `Swap = 0 B` is strictly preserved (`CACHE_GB=91.5` default with TXDR leaves `~3.5 GiB` OS headroom on 117 GiB GB10 UMA).
2. **Bit-Exact Lossless Residual (`TXDR-TIEQ1`, `184 GiB`, `-32.2%` vs. 271 GiB)**: On-demand pure-TIEQ lossless reconstruction (**`0 / 543.6B` weight errors** verified at Gate-1; `ch = 1, 4, 6, 12` multi-token bit-exact verified) stored on local GB10 NVMe SSD, with optional **Dual-Path (`Local NVMe 3/8 + 100GbE sendfile 5/8`) + Pass-1 Cross-Layer Prefetch** (`922 ms → 461–494 ms` per correction, **`1.9×` faster**).
3. **Zero-Parameter Unitary Similarity Phase-Modulation Automaton (`PM6_Sim`, `0 GiB` extra RAM, `0` probability thresholds)**:
   - Applies a **100% norm-preserving Givens phase rotation** in `FWHT-64` space ($R_{-\theta} \circ \mathrm{MoE}_{\text{sub}} \circ R_{+\theta}$, default `L30–L39`, $\theta = 0.45\text{ rad}$, **`--pm-sub-ff 1152`** = top `1/2` importance-ranked reduced submatrix) to the active verify batch (`1..6` tokens) without mutating KV cache.
   - Decisions are made **purely from discrete model computation** (`argmax(P_Q) != argmax(P_{PM})`), requiring **zero probability thresholds (`p1`, `margin`, `KL`)**, **zero extra RAM**, and **no drafter-agreement skip** (preventing shared-prior blind spots).

> ### Honest Authorship & AI Co-Design Disclosure
> - **Human maintainer's role**:
>   - Provided physical hardware (DGX Spark GB10, Orchestra, Mac), set all architectural requirements, retired the deprecated `TIEQ-v2/v3` (`V9/V9.1`) detour, insisted on returning to **original `TIEQ1` (`pi_e` + 3-Tier DP)** with a **pure-TIEQ lossless residual** (no runtime MXFP4), proposed deciding correction **purely from model computation via a zero-parameter automaton**, proposed **layer-selective modulation**, and specifically proposed **Phase Modulation (`位相変調`)** — which led directly to `PM6_Sim` outperforming amplitude modulation (`AM`) by `2.5×–3.3×` recall and `3×–4.5×` overconfident-error capture.
> - **AI assistant's role (Antigravity / Gemini)**:
>   - Mathematical formulation and CUDA/C++ implementation of `SynapseDirect-TIEQ1`, `TXDR-TIEQ1` bit-exact residual encoding/decoding, `PM6_Sim` unitary similarity Givens rotation in `kernel_sd_fwht64`, Dual-Path (`O_DIRECT` + `sendfile` TCP) + Pass-1 cross-layer prefetch, bug fixes (`TXDR` `bm <= 4` register-limit fix, `5A/5B/5C` job-buffer race fix), and empirical ablations.
> - **Precision Contract & No Weights Redistributed**:
>   - Pure MIT source code and scripts only — zero model weights are distributed.
>   - Naming rigor: Strict Top-1 Full Crossword = *Strict Lossless*; Soft-Accept Full Crossword (`--crossword-full`) = *Distribution-Preserving Lossless*; Selective `PM6_Sim` Automaton (`--corr-automaton`) = *Error-Corrected / Near-Lossless* (100% bit-exact `TXDR-TIEQ1` on every triggered token).

---

## 1. Phase Modulation (`PM6_Sim`) vs. Amplitude Modulation (`AM`) — Controlled Ablation

Measured on 6 domains (`144` tokens along exact `TXDR-TIEQ1` teacher trajectory, `TrueErr = 29`, Overconfident Errors `p1 >= 0.50` = `15`) plus the exact overconfident `p1 = 0.799` historical-name trap (`承久の乱` → `藤原定家` vs. true `TXDR`):

| Method (`L30–39`, `0 GiB` extra RAM, `0` prob thresholds) | `1×` Single-Probe Prec / Rec / OverConf | `±θ` Conjugate Prec / Rec / OverConf | `KL` AUROC | Exact `p1=0.80` `藤原定家` Trap |
|---|---:|---:|---:|---|
| `AM_Tier0_Drop` (`mode=3`, amplitude drop) | `60.0%` / `20.7%` (`6/29`) / `2/15` | — | `0.852` | ❌ Missed (`same "定"`) |
| `AM_Tier2_Drop` (`mode=2`, amplitude drop) | `62.5%` / `17.2%` (`5/29`) / `0/15` | — | `0.859` | ❌ Missed (`same "定"`) |
| `PM4_In` (`mode=4`, input `FWHT-64` rotation `0.45 rad`) | `61.5%` / `27.6%` (`8/29`) / `2/15` | `55.0%` / `37.9%` (`11/29`) / `3/15` | **`0.884`** | ✅ Caught on `-θ` (`"秀"` = 藤原秀康!) |
| `PM5_Out` (`mode=5`, output `FWHT-64` rotation `0.60 rad`) | `55.6%` / `17.2%` (`5/29`) / `1/15` | `57.1%` / `41.4%` (`12/29`) / `3/15` | **`0.885`** | ✅ Caught on `±θ` |
| **`PM6_Sim_0.45`** (`mode=6`, $R_{-\theta}\circ\mathrm{MoE}\circ R_{+\theta}$) | **`66.7%`** / `34.5%` (`10/29`) / `1/15` | **`72.2%`** / `44.8%` (`13/29`) / `3/15` | `0.858` | — |
| **★ `PM6_Sim_0.60`** (`mode=6`, **Default**) | **`60.0%` / `51.7%` (`15/29`, `2.5×` AM) / `6/15` (`3.0×` AM)** | **`58.8%` / `69.0%` (`20/29`, `3.3×` AM) / `9/15` (`4.5×` AM)** | `0.843` | ✅ **Caught on `1×` (`+θ` → exact true token `"（"`!)** |

**Why `PM6_Sim` beats `AM`**: Dropping weak neurons (`AM`) mostly scales along the existing quantized vector, leaving orthogonal quantization biases ($\Delta W \perp W_Q$) untouched. Unitary similarity rotation $R_{-\theta} \circ \mathrm{MoE} \circ R_{+\theta}$ (`PM6_Sim`) strictly preserves $\|\tilde{x}\|_2$ and the residual coordinate frame while probing off-axis curvature of the discrete Hadamard-64 quantization grid.

### 1B. Reduced-Matrix Error Detection (`--pm-sub-ff`, 0 GiB Extra RAM)

Because `SynapseDirect-TIEQ1` neurons are pre-sorted by SwiGLU importance (`perm[0..2303]`), error-detection probes do not need the full `2,304`-neuron matrix. Truncating the probe kernel to the top `sub_ff` neurons (`--pm-sub-ff 1152` = `1/2` matrix, default) cuts probe latency **`-16%` to `-32%`** while improving recall at matched precision ([raw 144-token ablation](benchmarks/bench_sub_matrix_144tok.txt), [live 8-prompt JSON](benchmarks/v9_sub1152_pm6_live_8prompt.json)):

| Probe Method (`L30–39`, `0 GiB` extra RAM) | `ms/probe` | `1×` Prec / Rec / OverConf | `KL` AUROC | `p1=0.80` `藤原定家` Trap |
|---|---:|---:|---:|---|
| `Full2304_PM6_60` (full matrix) | `14.23 ms` | `50.0%` / `44.0%` (`11/25`) / `2/11` | `0.872` | ✅ Caught |
| **★ `Sub1152_PM6_45` (`1/2` reduced matrix, Default)** | **`11.99 ms`** | **`50.0%` / `48.0%` (`12/25`)** / `2/11` | `0.853` | ✅ **Caught (`+θ` & `-θ`)** |
| `Sub576_PM6_60` (`1/4` reduced matrix) | `10.88 ms` | `36.8%` / **`56.0%` (`14/25`) / `4/11`** | `0.789` | ✅ Caught |
| `Sub1152_Trunc0` (`1/2` matrix, $\theta=0$) | `11.82 ms` | `45.5%` / `20.0%` (`5/25`) / `2/11` | **`0.889`** | ✅ Caught |
| `Sub576_Trunc0` (`1/4` matrix, $\theta=0$) | `10.83 ms` | `40.7%` / `44.0%` (`11/25`) / `2/11` | `0.843` | ✅ Caught |

On live 8-prompt E2E (`T = 0.0`, `Swap = 0 B`, Dual-Path), **`Sub1152_PM6_45`** scored **`8/8` spotless**, cutting verify-probe wall time by **`-19%` to `-32%`** (`Code: 30.98 tok/s` E2E / `34.51 tok/s` decode; `Arith 32278: 25.55 tok/s` E2E / `27.08 tok/s` decode; `Math: 17.09 tok/s`; warm 7-prompt avg `11.61 tok/s`).

---

## 2. Fresh Clean-Binary 8-Prompt Live Benchmark on 1× DGX Spark (`T = 0.0`, `Swap = 0 B`, `0 B` Spill)

All 4 arms were freshly measured using the **identical clean-built MIT release binary (`build/sd_server`)** across 6 domains (`ja_reason`, `ja_history`, `ja_jokyu` [承久の乱], `ja_med`, `math_proof` [$\sqrt{2}$], `code_py` [LIS]) + 2 multi-step arithmetic traps (`47×89+202 = 4385`, `137×249-1835 = 32278`). Full unedited responses & logs: [`benchmarks/v9_tieq1_pm6_live_8prompt.json`](benchmarks/v9_tieq1_pm6_live_8prompt.json).

| Mode (`Pure TIEQ1 1.531 bpw` + `TXDR-TIEQ1` Bit-Exact Residual) | 6-Domain Avg E2E | `code_py` | `math_proof` | `ja_jokyu` (承久の乱) | `arith_4385` / `arith_32278` | Full 8-Prompt Audit |
|---|---:|---:|---:|---|---|---|
| `Base TIEQ1` (No Correction, 100% RAM Baseline) | `28.00 tok/s` | `37.43` | `35.70` | `24.93` · ❌ `藤原定家` hallucination | `4385` ✅ / `40.19` *(cap 192)* | `7 / 8` *(proves correction needed)* |
| **★ `V9 PM6_Sim 0.60 rad (1×)` Standalone Local SSD** *(0 W peer)* | **`9.62 tok/s`** | **`26.83`** | **`15.90`** | **`7.40`** · 後鳥羽上皇・北条義時 *(0 hallucinations)* | `4385` ✅ / `17.79` *(cap 192 at `34113`)* | `7/7` complete OK · `1` hit `192` cap |
| **★ `V9 PM6_Sim 0.60 rad (1×)` Dual-Path** *(Default `--corr-automaton`)* | **`11.44 tok/s`** | **`27.77`** | **`17.04`** | **`11.03`** · 後鳥羽上皇・北条義時 *(0 hallucinations)* | `4385` ✅ / `18.54` *(cap 192 at `34113`)* | `7/7` complete OK · `1` hit `192` cap |
| **`V9 PM6_Sim ±0.45 rad (±θ Conj)` Dual-Path** (`--pm-angle 0.45 --pm-conj`) | **`8.43 tok/s`** | **`24.61`** | **`13.08`** | `6.26` · 後鳥羽上皇・**藤原光親・大江親広**・北条義時・泰時 | `4385` ✅ / `12.61` *(cap 192 at `34113`)* | `7/7` complete OK · `1` hit `192` cap |
| Soft-Accept Full Crossword (`B=12`, `--crossword-full`) | `1.48 tok/s` | — | — | `mean = 6.43–10.11 / 12` tok/board | `4385` ✅ / `32278` ✅ | Distribution-Preserving |

*Pure `TXDR-TIEQ1` (`--delta-layers 0-39`) bit-exactness across all 3 I/O paths (`tcp_only`, `local_only`, `dual_path`): 100% character-for-character identical (`承久の乱（1221年）における中心人物は以下の通りです`).*

### 2B. Partial-Layer & Tier-2 Prefix Ablation (`benchmarks/v9_layer_prefix_ab.json`)

Measured across the same 8 prompts (`T = 0.0`, `Swap = 0 B`, `Sub1152_PM6_45` / `PM6_Sim`) to locate where factual memory lives and test standalone local-NVMe fast tiers ([raw JSON](benchmarks/v9_layer_prefix_ab.json)):

| Correction Band / Tier | 8-Prompt Avg E2E | `code_py` | `math_proof` | `ja_jokyu` (承久の乱) | Audit |
|---|---:|---:|---:|---|---|
| `L0–L19` Full TXDR Dual-Path | `14.09 tok/s` *(warm)* | **`33.73`** | `17.22` | `12.28` · 後鳥羽上皇・北条義時 | `5/5` complete OK · `3` hit `128` cap |
| **`L10–L29` Full TXDR Dual-Path** (`--delta-layers 10-29`) | **`14.18 tok/s`** | **`29.08`** | **`20.99`** | **`12.13`** · 後鳥羽上皇・北条義時 | `5/5` complete OK · `3` hit `128` cap (`267.5 ms/trig`) |
| `L20–L39` Full TXDR Dual-Path | `12.81 tok/s` | `26.87` | `20.51` | `8.31` · ❌ `藤原信頼・三浦義村` *(wrong side)* | `4/5` complete OK *(proves facts live in `L0–L29`)* |
| **★ `L0–L39 SD_TXDR_PREFIX=1`** *(Tier-2 outlier only, Local SSD 0 W peer)* | **`15.06 tok/s`** | **`30.00`** | **`24.21`** | **`12.35`** · 後鳥羽上皇・北条義時 | `5/5` complete OK · `3` hit `128` cap (`216.9 ms/trig`) |
| `L0–L39 SD_TXDR_PREFIX=2` *(Tier-2 + Tier-1, Local SSD)* | `11.31 tok/s` | `27.50` | `17.07` | `10.92` · 後鳥羽上皇・北条義時 | `5/5` complete OK · `3` hit `128` cap |

### 2C. Same-Machine Standalone Comparison (`ds41-fast v0.22.1` vs. KISN V9 — Stock Gen4 NVMe `4.85 GiB/s`, No RDMA / 0 W Peer)

Measured back-to-back on the **exact same stock PCIe Gen4 NVMe DGX Spark GB10** (CUDA 13.0, zero RDMA, zero external server, `Swap = 0 B`, **strictly matched aggregation formulas**): [`ds41_fast` 8-prompt JSON](benchmarks/ds41_fast_v0221_gb10_gen4_8prompt.json) · [`ds41_fast` `speedbench balanced` JSON](benchmarks/ds41_fast_v0221_gb10_gen4_speedbench_balanced.json) · [KISN V9 Local Full JSON](benchmarks/v9_tieq1_pm6_live_8prompt.json) · [KISN V9 Local Prefix-1 JSON](benchmarks/v9_layer_prefix_ab.json).

| Standalone Gen4 / No-RDMA Metric *(matched formulas)* | **`ds41-fast v0.22.1`** *(TP=1, CUDA 13.0, 125/384 exp RAM)* | **KISN V9 `PM6_Sim 0.60`** *(Local 40L Full TXDR, 0 W)* | **★ KISN V9 `SD_TXDR_PREFIX=1`** *(Local Tier-2 Residual, 0 W)* |
|---|---:|---:|---:|
| **8-Prompt Total Tokens ÷ Total Time** (`Σtok / Σs`) | `9.72` (Cold) / **`11.32 tok/s`** (Warm) | `10.72 tok/s` | **`15.06 tok/s`** *(**+33.0%** vs Warm)* |
| **6-Domain Total Tokens ÷ Total Time** (`Σtok / Σs`) | `9.03` (Cold) / **`10.44 tok/s`** (Warm) | `9.62 tok/s` | **`14.56 tok/s`** *(**+39.4%** vs Warm)* |
| **6-Domain Arithmetic Mean E2E** (`mean of 6 tps`) | `9.34` (Cold) / **`10.53 tok/s`** (Warm) | **`11.95 tok/s`** *(**+13.5%**)* | **`16.82 tok/s`** *(**+59.7%** vs Warm)* |
| **Code (`code_py`) E2E** | `6.69` / **`8.57 tok/s`** (`11.20` dec) | **`26.83 tok/s`** *(**3.1×**)* | **`30.00 tok/s`** *(**3.5×**)* |
| **Math (`math_proof`) E2E** | `8.31` / **`10.67 tok/s`** | **`15.90 tok/s`** *(**1.5×**)* | **`24.21 tok/s`** *(**2.3×**)* |
| **`ja_jokyu` (承久の乱) E2E** | `12.40` / **`13.99 tok/s`** | `7.40 tok/s` | `12.35 tok/s` |
| **Short-Prompt TTFT** | `2.08–4.62 s` *(speedbench med `4.76 s`)* | **`~0.15–0.4 s`** | **`~0.15–0.4 s`** |
| **Normal-Path Expert SSD I/O** | Yes (`259/384` cold experts/layer) | **Zero** (`384/384` RAM) | **Zero** (`384/384` RAM) |
| **Output Cap & Precision Contract** | `8/8` complete (`max=192`, unmodified weights, 1M ctx, Vision) | `7/8` complete + 1 hit `192` cap *(0-bit weight restore on triggers; selective inference)* | `5/8` complete + 3 hit `128` cap *(Tier-2 fast residual; selective inference)* |

*(Honesty note: `ds41-fast` and `V9 Local Full` used `max_tokens=192`, while `V9 Prefix-1` in `v9_layer_prefix_ab.json` used `max_tokens=128`, truncating `ja_history`, `math_proof`, and `arith_32278` before EOG. Bit-exact weight restoration (`0 / 543.6B` bit diffs in `TXDR-TIEQ1`) is distinct from end-to-end logit identity under selective triggering. On official `speedbench --mode balanced` on this same stock Gen4 Spark + CUDA 13.0, `ds41-fast v0.22.1` measured `11.2 tok/s` C1 geomean Decode / `7.18 tok/s` E2E, `11.83` C4, `11.89` C8; its published `21.8 tok/s` uses Gen5 `10 GB/s` NVMe + CUDA 13.5.79.)*

### 2D. Verified Re-Benchmark (Latest Release `7d82775`, CUDA 13.2, Native `MXFP4` DSpark & 100GbE SSD RAID + Page-Cache TXDR)

Fresh apples-to-apples re-benchmark across **9 configurations** on **1× DGX Spark GB10** (`117 GiB` UMA, CUDA `13.2`, strict **`Swap = 0 B`** verified before and after every run) using 6 deterministic multi-genre prompts (`T = 0.0`: `math_4385`, `jp_history_jokyu`, `med_diabetes`, `code_lru`, `think_high_harmonic` with `reasoning_effort="high"`, and 256-token `long_gen_256`) + 1 interactive chat sanity check (`T = 0.6, top_p = 1.0`). Full unedited responses & per-prompt stats: [`benchmarks/ds41_v9_gb10_rebench_20270102.json`](benchmarks/ds41_v9_gb10_rebench_20270102.json).

- **Live 100GbE RoCEv2 RDMA Link Baseline** (`4 MiB` messages, MTU `9000`, `4×25G` peer link): **RDMA READ = `98.02 Gb/s` (`12.25 GB/s`, `11.41 GiB/s`)**, **RDMA WRITE = `98.03 Gb/s` (`12.25 GB/s`, `11.41 GiB/s`)**.
- **Transport Note**: `ds41-tieq`'s `sd_server` streams `TXDR-TIEQ1` over the 100GbE link using zero-copy `sendfile()` TCP (`tcp_pack_srv_sf`) backed by the peer's NVMe SSD RAID + `120 GiB` Linux RAM page cache (not raw IB verbs).

| Configuration (`Swap = 0 B` across all 9 runs, `6/6` Factual+Chat Pass) | Weighted Decode (`Σtok/Σs`) | `code_lru` | `think_high` (`<think>`) | `long_gen_256` | `math` / `med` | Mean tok/rnd (`acc%`) | TXDR `ms/trig` | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Orig TIEQ v1` (100% RAM) + `--no-dspark` (`CACHE_GB=97.5`) | `13.97 tok/s` | `13.97` | `13.93` | `13.83` | `14.29` / `14.26` | `1.00` (OFF) | — | `110.2 GiB` |
| `Orig TIEQ v1` + `Q2_K` DSpark (`4.85 GiB`, `CACHE_GB=92.0`) | `21.71 tok/s` | **`29.13`** | `22.97` | `19.13` | `17.49` / `17.42` | `2.64` (`74.0%`) | — | `111.9 GiB` |
| **★ `Orig TIEQ v1` + Official `MXFP4` DSpark (`7.42 GiB`, `CACHE_GB=88.0`)** | **`22.94 tok/s`** | `28.38` | **`24.95`** | **`20.11`** | **`22.28` / `21.17`** | **`3.14`** (`67.2%`) | — | `110.5 GiB` |
| `V9 TIEQ1+EB64` + **Local NVMe TXDR** + `PM6` + `Q2_K` DSpark (`91.5`) | `9.85 tok/s` | `24.31` | `10.21` | `7.27` | `10.30` / `14.81` | `2.82` (`71.6%`) | `682.2 ms` | `114.7 GiB` |
| `V9 TIEQ1+EB64` + **Dual-Path TXDR** (Pass 1) + `PM6` + `Q2_K` DSpark (`91.5`) | `11.26 tok/s` | `24.83` | `13.50` | `8.20` | `10.92` / `14.63` | `2.94` (`76.7%`) | `643.8 ms` | `114.6 GiB` |
| `V9 TIEQ1+EB64` + **Dual-Path TXDR** (Pass 1) + `PM6` + **`MXFP4` DSpark** (`88.0`) | `10.84 tok/s` | `24.04` | `10.95` | `8.19` | `12.95` / `14.30` | **`3.24`** (`66.3%`) | `611.6 ms` | `113.8 GiB` |
| `V9 TIEQ1+EB64` + **Dual-Path TXDR** (Warm Peer Page Cache) + `Q2_K` (`91.5`) | `12.17 tok/s` | `25.37` | **`15.32`** | `8.65` | `12.54` / `16.04` | `2.87` (`75.9%`) | `487.5 ms` | `114.7 GiB` |
| `V9 TIEQ1+EB64` + **Pure Remote 100GbE TXDR** (Pass 1, SSD RAID+Cache) | `13.06 tok/s` | `25.32` | `14.35` | **`10.70`** | `11.83` / `16.16` | `2.95` (`75.7%`) | `508.6 ms` | `114.6 GiB` |
| **★ `V9 TIEQ1+EB64` + Pure Remote 100GbE TXDR (Warm Peer Page Cache)** | **`13.16 tok/s`** | **`27.35`** | `14.92` | `9.94` | **`12.77` / `17.28`** | `2.89` (`74.2%`) | **`479.5 ms`** | `114.8 GiB` |

*Key findings*:
1. **Official `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (native `MXFP4` routed experts)** now runs out of the box via zero-spill CUDA kernels, reaching **`22.94 tok/s`** weighted (`24.95 tok/s` in `reasoning_effort="high"`, `3.14` tok/round) with `Swap = 0 B`.
2. **100GbE SSD RAID + Peer RAM Page-Cache TXDR (`--delta-dir tcp://<peer>:19895`)** accelerates V9 `PM6_Sim` by **`+33.6%`** over standalone local NVMe (`9.85 → 13.16 tok/s`, cutting trigger latency `682.2 → 479.5 ms/trigger`) and outperforms Dual-Path (`12.17 tok/s`) when the peer holds hot TXDR layers in RAM page cache over the `12.25 GB/s` 100GbE link (eliminating local NVMe straggler tail and contention with base TIEQ1 miss I/O).

---

## 3. Honest Negative Results (What Did NOT Work)

1. **`W_down` Left-Nullspace Parity $H$ (`2.4 GiB` INT8, $k=32$)**: Despite strong single-layer `W_down` L2 correlation (`r = 0.88`), end-to-end token-error detection on the real 171-token `承久の乱` trace scored **`AUROC = 0.539`** (`L39` only `0.691`; even oracle `True_FFN_RelErr` scored `0.461`). Crucially, the `#97 定` (`藤原定家`) token was **Rank `1 / 171`** in true FFN error (`0.758`) yet **Rank `102 / 171` (`top 59.6%`)** in `W_down` parity — because `W_gate / W_up` neuron misfires produce a corrupted activation $z_{\text{wrong}}$ that still satisfies $H W_{\text{down}} z_{\text{wrong}} = 0$. Therefore, we rejected parity matrices and saved `2.4 GiB` RAM.
2. **Drafter-Agreement Skip (`if (dspark_agree && hyst == 0)`)**: Skipping tail modulation whenever `DSpark` agreed with `TIEQ1` caused `藤原定家` to slip through because the small drafter shares the same high-frequency Japanese bigram prior (`藤原 → 定家`). Removing this skip eliminated the blind spot.
3. **Consecutive Multi-Token Batch-TXDR (`--corr-batch 4`)**: Batching 4 consecutive speculative tokens into one `TXDR` pass dropped 8-prompt E2E from **`11.09 tok/s`** (`B=1`, `77` calls, `476.6 ms/call`, Code `35.62 tok/s`) down to **`4.86 tok/s`** (`B=4`, `61` calls, `2,039.9 ms/call` — **`4.28×` slower/call**) because DS41's sparse routing (`E = 384, top_k = 6`) has near-zero expert overlap across 4 consecutive tokens (~20–22 unique experts/layer) while breaking Pass-1 prefetch. `--corr-batch 1` remains the default.
4. **Deprecated `TIEQ-v2 / TIEQ-v3` (`V9 / V9.1`)**: Retired and removed from this repository in favor of the pure `TIEQ1 + TXDR-TIEQ1 + PM6_Sim` architecture.

---

## 3B. Chat & Loop-Prevention Bugfixes (`sd_server.cpp`, 2027-01-01)

Four root causes of repetition loops and stuck slots during Open WebUI interactive chat (`temperature > 0` and multi-turn sessions) were identified and fixed:
1. **Disabled unsafe `restore_prefix_snapshot`**: Partial KV snapshots omitted `d_comp_kv` / `d_idx_k`, corrupting multi-turn attention state on retry/follow-up.
2. **Synced `DSpark` KV on `trigger_idx > 0`**: Added `inject_target_hidden` synchronization when correction triggers past token 0 of a speculative verify block.
3. **`argmax`-vs-`argmax` probe comparison for `temperature > 0`**: Sampling noise at `temp = 0.7` previously caused false probe triggers and degenerate token loops; `probe_disagrees` now always compares deterministic `argmax` logits.
4. **Immediate client-disconnect abort + `max_tokens = 4096` default**: Aborts generation immediately on SSE `send_all` failure so abandoned WebUI requests never wedge slot 0.

Verified on live Open WebUI (`384`-token Japanese prompt `"2027年に予定されていることを教えて"`): **`13.09 tok/s`** (`temp = 0.0`) and **`10.42 tok/s`** (`temp = 0.7`), **0 looping**.

---

## 4. 1-Command Prebuilt Install or Build from Source (DGX Spark GB10 & Any CUDA GPU)

The engine and all 4 quantization stages are portable across **ARM64 & x86_64 Linux** and **CUDA 12.8 / 13.0** (`liburing-dev` is auto-detected and falls back cleanly to POSIX `pread`; discrete PCIe GPUs without hardware ATS automatically register the `mmap` expert pool via `cudaHostRegisterMapped`):

- **Supported `SM_ARCH` targets**: `sm_121a` (DGX Spark GB10, default), `sm_120` (RTX 5090), `sm_90` (H100), `sm_89` (RTX 4090), `sm_86` (RTX 3090 — verified E2E on x86_64 CUDA 12.8.93), `sm_70` (compiles cleanly; `sm_80+` recommended for runtime BF16).
- **Memory note**: Offline quantization (`convert_mxfp4_to_tieq1x3`, `convert_tieq1x3_ldlq`, `convert_txdr_tieq1`, `bench_txdr_tieq1_gate1`) needs **< 1 GiB VRAM** per GPU (runs on any RTX 3090/4090/5090). Full 552B serving (`sd_server`) requires ~22 GiB GPU VRAM (dense + KV + scratch) plus host RAM matching `--cache-gb` (or 128 GB UMA on DGX Spark GB10 for 100% resident `97.03 GiB` TIEQ1).

```bash
# Option A (Easiest — All-in-One Script: Preflight -> Build -> Auto-Skip Existing Packs -> Handover -> Launch):
git clone https://github.com/lynnlynnz3/ds41-tieq.git
cd ds41-tieq
# A1) When model packs are already on disk (preflight + build + safe handover + launch + smoke test):
./scripts/setup_and_run_ds41_v9.sh \
  --gguf-dir  /path/to/ds41_gguf \
  --tieq1-dir /path/to/ds41_tieq1_153b_pack \
  --txdr-dir  /path/to/ds41_txdr_tieq1_pack \
  --dspark    /path/to/dspark-1214-exps-q2k.gguf \
  --replace --daemon
# A2) Full from-scratch pipeline (download safetensors -> GGUF -> TIEQ1+EB64+TXDR -> launch):
# ./scripts/setup_and_run_ds41_v9.sh --work-dir /path/to/ds41_work --llama-cpp-dir /path/to/llama.cpp
# Useful flags: --dry-run (preview plan), --build-only, --no-start, --prebuilt, --dual tcp://<PEER>:19895

# Option B: Manual Step-by-Step Build & Run (RECOMMENDED — compiles all 13 latest binaries in ~50 s)
make -j8 all                         # DGX Spark GB10 (sm_121a, default)
# make -j8 SM_ARCH=sm_86 all         # RTX 3090 / A100-class x86_64 (CUDA 12.8+, no liburing required)
# make -j8 SM_ARCH=sm_89 all         # RTX 4090
# make -j8 SM_ARCH=sm_90 all         # H100 / H200
# make -j8 SM_ARCH=sm_120 all        # RTX 5090

# (Optional) Prebuilt ARM64 sm_121a release snapshot (source build above is recommended for latest fixes):
# ./scripts/install_v9_tieq1_dgx_spark.sh

# 1) Standalone GB10 Local SSD (binds 0.0.0.0:$PORT automatically; no --host flag needed):
GGUF_DIR=/path/to/ds41_gguf \
TIEQ1_DIR=/path/to/ds41_tieq1_153b_pack \
TXDR_DIR=/path/to/ds41_txdr_tieq1_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
PORT=18445 \
./scripts/run_ds41_v9_tieq1_local.sh

# 1b) Original TIEQ v1 standalone (100% RAM-resident 15,360/15,360 experts, omit TXDR_DIR):
# GGUF_DIR=/path/to/ds41_gguf TIEQ1_DIR=/path/to/ds41_orig_tieq_v1_pack CACHE_GB=97.5 PORT=8080 ./scripts/run_ds41_v9_tieq1_local.sh

# 2) Optional Dual-Path (Local NVMe 3/8 + 100GbE sendfile 5/8, 1.9x faster TXDR):
# On peer node hosting a mirror of TXDR_DIR:
./build/tcp_pack_srv_sf /path/to/ds41_txdr_tieq1_pack 19895
# On DGX Spark:
TXDR_SECONDARY=tcp://<PEER-IP>:19895 ./scripts/run_ds41_v9_tieq1_dual.sh

# 3) High-coverage Conjugate Phase Pair (+/-0.45 rad, 72.2% precision):
./scripts/run_ds41_v9_tieq1_dual.sh --pm-angle 0.45 --pm-conj

# 4) Smoke test & Swap=0 verification (~3–7 s once LISTENING appears; pass your PORT):
./scripts/test_smoke.sh 18445
```

### Scripts Overview
- **Standard workflow**: `setup_and_run_ds41_v9.sh` (all-in-one), `encode_ds41_v9_tieq1.sh` (offline encoder), `run_ds41_v9_tieq1_local.sh` (standalone launcher, listens on `0.0.0.0:$PORT`), `test_smoke.sh` (health + math + Swap check).
- **Advanced / research**: `run_ds41_v9_tieq1_dual.sh` (100GbE Dual-Path TXDR), `run_ds41_v9_tieq1_full_cw.sh` (experimental Crossword verification), `install_v9_tieq1_dgx_spark.sh` (prebuilt ARM64 snapshot installer).

---

## Step 0: Converting Official `safetensors` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) to `MXFP4` GGUF

The official upstream checkpoint [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) is distributed as **48 Hugging Face `safetensors` shards (~510 GB)** with native `MXFP4` routed MoE experts and `FP8` dense/Engram weights — not as prebuilt GGUF files. Before running `encode_ds41_v9_tieq1.sh`, convert the official `safetensors` to a `llama.cpp`-compatible **`general.architecture = deepseek41`** GGUF while keeping routed experts in **native `GGML_TYPE_MXFP4` (type ID `39`)**.

### Prerequisites
- A recent [`llama.cpp`](https://github.com/ggml-org/llama.cpp) checkout with **`DeepseekV41ForCausalLM` (`deepseek41`) + `--dspark` + `MXFP4_MOE`** support (`convert_hf_to_gguf.py`, `llama-quantize`, and optionally `llama-gguf-split`).
- **Disk & RAM planning on 1× DGX Spark (`128 GB` UMA)**:
  - Official `safetensors`: `~510 GB`; raw `Q8_0`-Engram GGUF: `~480 GB`; after Engram `Q2_K` quantization: `~340 GB`; Stage 1 temporary `--mxfp4-dir`: `271 GiB`; final `TIEQ1+EB64`: `99.43 GiB`; final `TXDR-TIEQ1`: `183.05 GiB`.
  - If your NVMe space is tight, delete the `510 GB` `safetensors` folder right after Steps 0.2 & 0.3, and delete `--mxfp4-dir` (`271 GiB`) once Stage 4 finishes with `Errs=0 PASS!`.
  - `convert_hf_to_gguf.py` needs large host memory / swap during conversion of a 552B checkpoint; on a single `128 GB` DGX Spark, enable sufficient NVMe swap (or run Step 0 on a higher-RAM host / shard-by-shard streaming script).

### 0.1 Download Official `safetensors`
```bash
# Verified reference commit: 1589ebaad349c28fa53ee02584ff0b48c1728522
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /path/to/hf-ds41-1214
```

### 0.2 Convert Backbone `safetensors` → `MXFP4`-Experts GGUF (`--outtype q8_0`)
```bash
mkdir -p /path/to/ds41_1214_gguf_raw /path/to/ds41_1214_gguf

# Converts FP8 dense weights -> Q8_0, keeps BF16 routers/compressors & F32 norms,
# and repacks blk.{0..39}.ffn_{gate,up,down}_exps.weight natively as GGML_TYPE_MXFP4 (type 39).
# Note: DeepseekV41ForCausalLM automatically excludes mtp.* (DSpark) and vision_tower by default
# (do NOT pass --no-nextn, which llama.cpp rejects for DeepseekV41ForCausalLM):
python3 /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/hf-ds41-1214 \
  --outtype q8_0 \
  --outfile /path/to/ds41_1214_gguf_raw/ds41-1214-mxfp4-raw.gguf

# Quantize ONLY the Engram table (per_layer_token_embd.weight in llama.cpp r853+,
# or blk.{1,14}.engram_embd.weight in older r843) from ~208 GB -> Q2_K (~64.8 GB),
# while keeping MXFP4 routed experts, Q8_0 dense weights, and BF16 routers/compressors:
/path/to/llama.cpp/build/bin/llama-quantize --allow-requantize \
  --tensor-type "(per_layer_token_embd|engram_embd)\.weight=q2_K" \
  --tensor-type "ffn_gate_inp\.weight=bf16" \
  --tensor-type "attn_compressor_(kv|gate)\.weight=bf16" \
  --tensor-type "indexer\.(attn_k|proj)\.weight=bf16" \
  --tensor-type "hc_(attn|ffn)_fn\.weight=f32" \
  /path/to/ds41_1214_gguf_raw/ds41-1214-mxfp4-raw.gguf \
  /path/to/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0.gguf \
  MXFP4_MOE

# Optional: split into ~8 GB shards if you prefer multi-file GGUF (sd_server accepts single or split):
# /path/to/llama.cpp/build/bin/llama-gguf-split --split --split-max-size 8G \
#   /path/to/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0.gguf \
#   /path/to/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0
```
*(Why `MXFP4_MOE` + `bf16` guards? In `llama-quantize`, `cur_type == new_type` copies tensors verbatim with zero re-quantization, so `MXFP4` experts and `Q8_0` dense weights remain bit-exact, while the `--tensor-type ...=bf16` guards keep `ffn_gate_inp`, `attn_compressor_{kv,gate}`, and `indexer.proj` in `BF16` as required by `sd_server`. You may optionally shrink dense VRAM from `~7.4 GiB` to `~5.0 GiB` by adding `--tensor-type "blk\.(?:[2-9]|[1-3][0-9])\.(?:attn_(?:q_b|output_[ab])|ffn_(?:gate|up|down)_shexp)\.weight=q4_K"`.)*

### 0.3 Optional: Export & Quantize Official `DSpark` Speculative Drafter (`4.85 GiB` VRAM)
```bash
# 1) Export official 3-layer DSpark drafter (~7.5 GB Q8_0/BF16/F32):
python3 /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/hf-ds41-1214 \
  --dspark \
  --outtype q8_0 \
  --outfile /path/to/dspark-1214-q8_0.gguf

# 2) Quantize ONLY DSpark routed MoE experts to Q2_K (~4.85 GiB total VRAM):
/path/to/llama.cpp/build/bin/llama-quantize --allow-requantize \
  --tensor-type "blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=q2_K" \
  --tensor-type "markov_w[12]\.weight=bf16" \
  /path/to/dspark-1214-q8_0.gguf \
  /path/to/dspark-1214-exps-q2k.gguf \
  Q8_0
```
*(DSpark is optional: omitting `DSPARK_GGUF` in `run_ds41_v9_tieq1_*.sh` automatically passes `--no-dspark`.)*

### Exact Tensor-Type Contract Checked by `ds41-tieq`

| Tensor Group | Required GGML Type | Consumer |
|---|---|---|
| `blk.{0..39}.ffn_{gate,up,down}_exps.weight` | **`MXFP4`** (type `39`, 17 B / 32-elem) | `gguf_to_ds41_exact_pack` only *(do NOT use re-quantized `Q4_K`/`Q8_0` experts)* |
| `token_embd.weight` | **`Q8_0`** | `sd_server` (`launch_embed_q8_0_to_hc`) |
| `output.weight`, `blk.*.attn_*`, `blk.*.ffn_*_shexp`, `blk.*.indexer.attn_q_b`, `blk.{1,14}.engram_{wkv,kv}` | **`Q8_0`** or **`Q4_K`** *(or `Q6_K` on dense GEMV)* | `sd_server` (`sd_dense_kernels.cu`) |
| `blk.*.ffn_gate_inp`, `blk.*.attn_compressor_{kv,gate}`, `blk.*.indexer.{attn_k,proj}`, `blk.{1,14}.engram_{k,q,gate}` | **`BF16`** *(auto-cast from `F32`/`Q8_0` on load; `engram_gate` supports `F32`/`BF16`)* | `sd_server` (`sd_gguf.cpp` / `sd_engram.cu`) |
| `*_norm.weight`, `attn_sinks`, `exp_probs_b`, `hc_*` | **`F32`** *(auto-dequantized from `Q8_0`/`BF16`/`F16` on load)* | `sd_server` (`sd_gguf.cpp`) |
| `per_layer_token_embd.weight` *(r853+)* or `blk.{1,14}.engram_embd.weight` *(r843)* | **`Q2_K`** *(also decodes `Q8_0`/`BF16`/`F16`/`F32` on-demand from SSD; never loaded into GPU VRAM)* | `bench_collect_tieq1_calib` & `sd_server` *(or set `SD_GPU_ENGRAM_MODE=off`)* |
| *(Optional)* `DSpark`: `blk.{0..2}.ffn_*_exps.weight` | **`Q2_K`** *(dense `Q8_0`, `markov_w{1,2}` `BF16`, router/norms/`conf_proj` `F32`)* | `sd_server --dspark` (`sd_dspark.cu`) |

*(Tip: If you unpacked `hot-{00..39}.bin` (`8,192 B/unit` MXFP4) directly from `safetensors` via a custom streaming converter, pass `--skip-mxfp4 --mxfp4-dir /path/to/pack` to `encode_ds41_v9_tieq1.sh` below; `--gguf-dir` then only needs the dense + tokenizer + `Q2_K` Engram spine.)*

---

## Step 1–4: Re-Encoding from DS41-552B MXFP4 GGUF (`encode_ds41_v9_tieq1.sh`)

All offline conversion stages are bundled with **zero hardcoded paths** (`gguf_to_ds41_exact_pack`, `bench_collect_tieq1_calib`, `convert_tieq1x3_ldlq` / `convert_mxfp4_to_tieq1x3`, **`convert_eb64_bypass`** for the default Rank-64 Gate/Up INT4 Eigen-Bypass via `cuSOLVER`, `convert_txdr_tieq1` with inline 0-error GPU verification, and optional `convert_mxfp4_to_tieq_v1_e8` for faithful Original TIEQ v1).

```bash
# Option 1 (DEFAULT — V9 Block-LDLQ + Rank-64 Eigen-Bypass EB64 + Bit-Exact TXDR-TIEQ1):
# Base_PPL = 2.9447, auto-generates eb64_u.bin + eb64-{00..39}.bin inside TIEQ1_DIR (~3.5 min/40L):
./scripts/encode_ds41_v9_tieq1.sh \
  --gguf-dir  /path/to/ds41_1214_gguf \
  --mxfp4-dir /path/to/staging_mxfp4_exact_pack \
  --tieq1-dir /path/to/ds41_tieq1_153b_pack \
  --txdr-dir  /path/to/ds41_txdr_tieq1_pack
# Optional flags: --no-ldlq, --no-eb64, --skip-mxfp4, --skip-calib, --skip-tieq1 (resume safely)

# Option 2 (Optional — Faithful Original TIEQ v1: Q_L * blockdiag(H_64) + exact DP {4b LM, 2b E_8, 1b Sign}):
# ZERO Trellis, ZERO LDLQ, 97.25 GiB (1.534 bpp eff), auto-computes INT8 Q_L via cuSOLVER:
./scripts/encode_ds41_v9_tieq1.sh \
  --orig-tieq-v1 \
  --gguf-dir  /path/to/ds41_1214_gguf \
  --mxfp4-dir /path/to/staging_mxfp4_exact_pack \
  --tieq1-dir /path/to/ds41_orig_tieq_v1_pack
```

### Faithful Original TIEQ v1 vs. V9 Block-LDLQ (`1× DGX Spark GB10`, `max_tokens=512`, `T=0.0`, `Swap = 0 B`)

| Mode (`100%` RAM-Resident Base, Zero TXDR) | RAM Footprint | Layer SQNR (`L00` / `L20`) | 8-Prompt (`max=512`) | STEM 10Q (`AIME+GPQA`) | E2E Speed (`agg8` / `code_py`) | WikiText-2 `Base_PPL` (`N=256`) | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **Original TIEQ v1** (`Q_L * H_64` + `{4b LM, 2b E_8, 1b Sign}`, **0 Trellis, 0 LDLQ**) | **`97.25 GiB`** (`1.534 bpp`) | **`7.63` / `5.69 dB`** | **`8/8` stop** *(exact `4385`, `32278`, $\sqrt{2}$, LIS)* | **`9/10`** *(note: `gpqa_phys=1.25` exact)* | **`20.70`** / `27.20 tok/s` | `5.6258` *(64t: `2.8529`)* | [`orig_tieq_v1_512_stem_audit.json`](benchmarks/orig_tieq_v1_512_stem_audit.json) |
| **V9 `TIEQ1x3` + Block-LDLQ** (`FWHT-64` + `L=10` Trellis + `Block-LDLQ`) | `97.03 GiB` (`1.531 bpp`) | `7.54` / `5.03 dB` | `8/8` stop *(base `ja_jokyu` needs PM6+TXDR)* | **`9/10`** | **`30.07`** / `40.00 tok/s` | **`2.9983`** *(64t: `1.6762`)* | [`v9_untruncated_512_stem_audit.json`](benchmarks/v9_untruncated_512_stem_audit.json) |
| **V9 `TIEQ1x3` + Rank-64 Eigen-Bypass** (`SD_EIGEN_BYPASS_DIR`) | `99.43 GiB` (`1.569 bpp`) | — | — | — | — | **`2.9447`** (`-0.0536`) | — |

*Honest note*: Original TIEQ v1 achieves higher per-layer SQNR on calibrated activations (`+0.09 dB` on `L00`, `+0.66 dB` on `L20`), zero `藤原定家` hallucination, and matches V9 Block-LDLQ's `9/10` STEM score with **zero Trellis and zero Hessian/LDLQ**, while trading higher OOD WikiText-2 PPL (`5.6258` vs `2.9983`) due to its `62/80` 1-bit sign blocks on Gate/Up (`1.275 bpp`). `sd_server` auto-detects both formats seamlessly from `pack-dir`.

Once Stage 4 finishes with `Errs=0/543640453120 PASS!`, you can delete the staging `--mxfp4-dir` (`271 GiB`) — runtime uses **0 MXFP4 weights**.
