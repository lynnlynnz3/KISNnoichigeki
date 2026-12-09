# KISNnoichigeki v4: Practical Inference on a 2.78-Trillion-Parameter Sparse MoE (`Kimi-K3.1-Pro`) over 100GbE RoCEv2 via `O_DIRECT` Tiered Caching, Vertical Significant-Direction Hidden Shortcuts, and Edge-Seeded Parallel Crossword Verification

> **Companion Code & Reproducible Benchmarks:** [`benchmarks/kimi-k31-2.78t-rdma-link/`](../benchmarks/kimi-k31-2.78t-rdma-link/README.md) &nbsp;|&nbsp; **LaTeX Source:** [`paper/latex_v4/main.tex`](latex_v4/main.tex) &nbsp;|&nbsp; **Previous 16-Page Paper (v1–v3, 35B–560B):** [`paper/KISNnoichigeki.pdf`](KISNnoichigeki.pdf)

---

## Abstract / 要旨

Frontier sparse Mixture-of-Experts (MoE) models have reached **2.78 trillion parameters** (`Kimi-K3.1-Pro`, 93 layers, 92 MoE layers × 896 experts/layer, `top-16`, **592.68 GB** even in `KLX-IQ1_S`/`IQ2_XXS` quantization)—exceeding the memory capacity of a single **117 GiB Unified Memory Workstation (NVIDIA DGX Spark / GB10)** by **5×**. Standard datacenter deployments assume multi-node H100/B200 clusters with terabytes of HBM; naive swapping on unified memory stalls or crashes.

This paper presents **KISNnoichigeki v4**, a swap-free (`Swap = 0 B`) inference and hybrid verification architecture that runs `Kimi-K3.1-Pro` (2.78T) across a single 117 GiB GB10 linked via **100GbE RoCEv2** to a commodity storage/edge-GPU host (`2× NVMe RAID0 + 128 GiB DDR4 + V100s`). Rather than pursuing bitwise token identity at `0.50 tok/s`, we combine four hardware- and model-aware mechanisms verified with explicit **fault-injection gates** (e.g., planted off-by-1 arithmetic `537 → 536` and code-mutation traps):

1. **`O_DIRECT` Pipelined RoCEv2 + 3-Tier Memory Hierarchy (`RDMA v4`)**: Eliminates Linux page-cache double-buffering and `kswapd`/THP compaction stalls observed in buffered `v3` (`0.62 GB/s`), lifting sustained multi-terabyte transfer throughput **`7.0×` to `4.36 GB/s` (`5.83–6.8 GB/s` warm)** while overlapping **`95.6%`** of 100GbE `RDMA_WRITE` wire time with 24-thread NVMe `pread`. Upgrading GB10's 40–42 GiB Tier-1 cache from 1-bit CLOCK to **GCLOCK (`max_ref=4`) + Prefill-Scan Resistance** raises pure 2.78T decode speed from `0.50 tok/s` (Stage 1 AR) → `0.94 tok/s` (`v4`) → **`1.06 tok/s`** (`Swap = 0 B`).
2. **Vertical Significant-Direction Hidden Shortcuts ("Blurry Middle → Exact Final-Layer Sharpening")**: Exploiting Kimi-K3.1's `AttnRes` cross-layer residuals and GPU-resident Shared Experts (`30 GiB` spine), we keep foundation layers (`1..12`) and convergence/DSpark layers (`76..92`) at full `top-16` while restricting middle layers (`13..75`) to top-`K` router directions. **`mid_topk=8` (`S0`)** cuts routed MoE compute by **`-34.2%`** and RDMA traffic/token by **`-37.6%`** (`Tier-1 hit: 27.3% → 37.2%`) while passing **5/5 tasks including fault injection** (`1.68 tok/s` pure 2.78T). **`mid_topk=4` (`S2`)** cuts MoE compute by **`-51.4%`** and RDMA/token by **`-64.2%`** (`Tier-1 hit: 49.8%`, **`2.23 tok/s`** pure 2.78T, 5/5 passed with longer outputs). Alternating whole-layer skipping (`S3`) without compensation degrades length control, and `mid_topk=6` exposes a single carry-digit slip (`546` vs `536`) caught by our fault gate.
3. **Edge-Seeded Parallel Crossword Verification (`kimi_crossword_b128`, `B128–B512`)**: A fast edge model (`Qwen4-35B-A3B`, `~100 tok/s` on storage-side V100s) drafts an entire 70–400 token candidate board in `1–3 s`. GB10's 2.78T Kimi evaluates **every token simultaneously in ONE parallel `llama_decode` pass**, reading each of the 896 experts/layer at most once across the full answer. On a planted poison bug (`537` embedded in a 105-token step-by-step derivation), Kimi flags `"537"` as a **forbidden state with `margin = 10.96` logits (`~57,500×` probability ratio vs `"536"`)** while passing benign wording differences (`margin = 2.7–3.9`), converging cleanly to `536` in 2 rounds (`95.1%` valid). On clean tasks, 1-pass verification confirms **94.4% exact / 100.0% valid (`CW01`, `44.3 s`)**, **157 Japanese tokens in `47.6 s` (`3.30 draft_tok/s`, `5.59 total_tok/s`, `95.5%` valid)**, and **203 Python tokens (`90.6%` exact, `98.0%` valid)** with `Swap = 0 B`.
4. **RoCE-Side Compressed Preprocessor + 2.78T Pinpoint Knowledge Oracle**: Compressing verbose 320–360 token prompts by **`2.9×–5.7×`** at the storage node before querying 2.78T Kimi (`thinking=false`) achieves **`6.70 tok/s` overall (`13.4×` vs Stage 1 AR)** and **`96.6 tok/s`** on local fast-path queries (`29.3 KB` wire dialogue, `Swap = 0 B`).

We also report four **rigorous negative ablations**: (a) why DeepSeek-style SVD neuron extraction fails on 896-expert Kimi-3.1 (`rank=128` captures only `14.7%` singular-value energy; real-input `recall = 0.283` vs random `0.222`), (b) buffered user-space DRAM double-buffering (`0.62 GB/s` `kswapd` regression), (c) the Tier-1 working-set cliff when unlocking DSpark's `block_size=7` (`hit: 27.3% → 15.9%`), and (d) consumer QLC NVMe `97%`-full GC stalls.

---

## 1. Introduction & System Architecture

### 1.1 Hardware & Model Geometry

| Component | Specification |
|---|---|
| **Target Giant Model** | `Kimi-K3.1-Pro` (`KLX-IQ1_S` / `IQ2_XXS`, **2.78T total / ~50B active**, 93 layers: 1 dense + 92 MoE layers × 896 experts/layer, `top-16`, `n_embd = 7168`, latent MoE `3584 × 3072`, **592.68 GB** across 14 GGUF shards) |
| **Native Drafter** | Official `Inferact/Kimi-K3.1-Pro-DSpark` (`Q8_0`, 2.64 GB, `block_size = 7`, `sample_from_anchor = true`, `aux_hidden_state_layer_ids = [76, 80, 84, 88, 92]`) |
| **Compute Node (GB10)** | Single NVIDIA DGX Spark / GB10, **117 GiB LPDDR5X UMA** (`235 GB/s` measured read), CUDA 13.0 `SM_121a`, strict **`Swap = 0 B`** invariant |
| **Storage / Edge Node** | Commodity host with 128 GiB DDR4, 2× consumer QLC NVMe RAID0 (`4.54 GB/s` raw `O_DIRECT` at 32 threads), 100GbE RoCEv2 (`12.24 GB/s` measured `RDMA_WRITE`), plus edge `Qwen4-35B-A3B` (`FP16`, V100 DP server, `~100 tok/s`) |

```mermaid
flowchart LR
    U["User / Open WebUI"] --> P["Edge Qwen4-35B Driver<br/>(~100 tok/s on Storage Node)"]
    P -->|"Easy query (0 B RDMA)"| U
    P -->|"Mode 1: Compressed Oracle (32-52 tok)<br/>Mode 2: B128/B512 Draft Board (1-3 s)"| K["GB10 2.78T Kimi-K3.1-Pro<br/>Spine 30 GiB + Tier-1 GCLOCK 40 GiB<br/>Vertical Shortcut S0/S2 (Swap = 0 B)"]
    K -->|"100GbE RoCEv2 RDMA_WRITE<br/>95.6% pipelined (4.36-5.83 GB/s)"| R["Storage Node RDMA v4 Server<br/>O_DIRECT 24-thread NVMe +<br/>88 GiB 4 KiB Prefaulted Tier-2 DRAM"]
    K -->|"1-Pass Logit Wrinkle Map / Oracle Facts"| P
    P -->|"Patched & Verified Final Answer"| U
```

### 1.2 Critical Bring-Up Fixes (Reproducibility Prerequisites)

1. **`nvcc 13.2.51` `SM_121a` PTX Miscompilation Fix**: CUDA 13.2.51 silently dropped `& 0xFF` masks in `get_int_b2` callers inside `vecdotq.cuh`, corrupting `IQ1_S` matmuls by `575%`. Pinning **CUDA 13.0** restored `<0.42%` matmul error and `4/4` exact answers.
2. **DSpark `AttnRes` Hidden Extraction (`apply_kimi_rdma_patch.py`)**: Exposing `res->t_layer_inp[il] = prefix_sum` (pre-`res_mix` residual stream) at layers `[76, 80, 84, 88, 92]` raised official DSpark acceptance from `19.5% → 80.8%` (`mean len = 4.23/5`).
3. **Native `<think>` Suppression**: Kimi-K3.1's GGUF Jinja template checks `thinking` (default `true`), not `enable_thinking`. Passing `chat_template_kwargs: {"thinking": false}` directly emits `<|open|>response<|sep|>` (`think_len = 0`), enabling concise verification and oracle replies.

---

## 2. `RDMA v4`: `O_DIRECT` + 88 GiB Prefaulted Tier-2 DRAM + GCLOCK Tier-1

### 2.1 Fixing the `v3` Buffered Double-Buffering Stall

In `v3`, adding an 80 GiB user-space DRAM cache (`MADV_HUGEPAGE`) alongside buffered `O_RDONLY` `pread` caused OS page-cache double-buffering (`80 + 80 > 123 GiB`) and Linux `kswapd`/THP compaction stalls (`0.62 GB/s`, dropping pure 2.78T decode to `0.43 tok/s`).

**`kimi_k31_rdma_server.cpp` (`v4`)** eliminates this structurally:
- **`--o-direct`**: Per-worker 4 KiB-aligned 4 MiB bounce buffers handle arbitrary unaligned GGUF tensor offsets bit-exactly with **zero OS page cache**. Verified by an automated `--self-test` comparing `O_DIRECT` reads against reference `pread` across unaligned offsets.
- **Parallel 4 KiB Startup Prefault (`--dram-cache-gb 88`)**: Prefaults `25,443` small + `13,107` large slots across 24 threads in `19.3 s` using normal 4 KiB pages (no `MADV_HUGEPAGE`), leaving `28 GiB` permanently free on the 128 GiB storage host.
- **Scan-Resistant Admission (`--admit-hits 2 --scan-batch-threshold 96`)**: Decode batches (`≤ 96` items) admit immediately on first touch, while giant prefill scans (`> 96` items) require 2 hits before displacing hot decode experts.
- **Tier-1 GB10 Upgrade (`rdma_exps_cuda.cu`)**: Opt-in **GCLOCK (`LLAMA_KIMI_RDMA_GCLOCK_MAX_REF=4`)** + **Prefill-Scan Resistance (`LLAMA_KIMI_RDMA_PREFILL_SCAN_TOKENS=16`, inserting prefill misses at `ref=0`)** protects hot decode experts inside GB10's 40–42 GiB Tier-1 cache with **100% bit-exact computation**.

### 2.2 Transport & Pure 2.78T Progression (`Swap = 0 B`)

| Stage / Configuration | Sustained I/O (`GB/s`) | RDMA Tail Hidden | Pure 2.78T `tg` (`tok/s`) | Combined RAM Hit | `Swap` |
|---|---:|---:|---:|---:|---:|
| **Stage 1** (`RDMA v1`, pure AR) | ~2.5 | 0% | `0.45–0.57` (avg `0.50`) | ~20% | `0 B` |
| **Stage 2** (`RDMA v2`, DSpark `n=4`) | ~2.8 | 0% | `0.75` (`Q00`) | ~25% | `0 B` |
| **`RDMA v3` Negative Ablation** (buffered 80 GiB) | `0.62` (`kswapd`) | 88% | `0.43` (regressed) | — | `0 B` |
| **`RDMA v4`** (`O_DIRECT` + 88 GiB + pipeline, `3.80 TB`) | **`4.36`** (warm **`5.83–6.8`**) | **`95.6%`** (`38.2s / 872s`) | **`0.93–0.94`** (`1.20` `K00`) | **~44.3%** (`30.9%` T1 + `19.4%` T2) | `0 B` |
| **`RDMA v4` + Tier-1 GCLOCK & Scan Guard (`A`)** | **`5.63`** (warm) | **`93.6%`** | **`1.03–1.06`** (`4/4` exact) | **~46%** | `0 B` |

---

## 3. Negative Ablation: Why SVD Neuron Extraction Fails on 896-Expert `Kimi-K3.1-Pro`

In KISNnoichigeki v1–v3, rank-64/128 SVD sketches enabled **14.6–18.6 tok/s** neuron-level streaming on 510B `DeepSeek-V4.1-Flash`. Before building a 600 GB unit pack for Kimi-3.1, we probed real dequantized `IQ1_S`/`IQ2_XXS` expert weights across `blk.1, 20, 40, 60, 78` AND apples-to-apples real inputs `x_0 = RMSNorm(token_embd)` routed through real `blk.1.ffn_gate_inp` top-16 experts (`probe_kimi_real_x_svd.cpp`, `analyze_kimi_real_x_svd.py`):

| Metric (`blk.1`, real routed `x_0`, 896 experts `3072×3584`) | `Kimi-K3.1-Pro` (Measured) | `DeepSeek-V4.1` (`R828` Ref) | Takeaway |
|---|---:|---:|---|
| Oracle dynamic SwiGLU sparsity (`top 22.2%` neurons) | **`89.8%` energy**, `y_cos = 0.966` | ~90% energy | Dynamic neuron sparsity exists |
| SVD singular-value energy captured at `rank = 128` | **`14.7%`** (nearly full-rank!) | High low-rank concentration | Weight matrices are nearly isotropic |
| Real-input SVD `rank=128` top-`22.2%` neuron recall | **`0.283`** (random = `0.222`) | **`0.370`** (usable) | Pure-weight SVD barely beats chance |
| Predicted output relative L2 error (`y_rel_l2`) | **`0.759`** (`y_cos = 0.720`) | `0.27–0.41` | Unusable for neuron pruning |
| Sketch storage cost for `rank = 128` (`Q4`, 92×896 experts) | **`60.3 GB`** | `20–29.5 GB` | Does not fit GB10 alongside 30 GiB spine |

**Conclusion**: Unlike DeepSeek-V4.1, Kimi-3.1's 896 latent experts (`3072×3584`) are too high-rank and numerous for static SVD neuron sketches. Speeding up Kimi-3.1 requires **whole-expert / layer-level shortcuts** and **wide parallel verification**, not intra-expert SVD neuron slicing.

---

## 4. Speculative Width Physics (`A/B/C/D` Ablation): The Tier-1 Working-Set Cliff

Kimi's official DSpark has a native trained **`block_size = 7`** (`sample_from_anchor = true`, up to 8 tokens/pass). We ablated `n_max=4` vs `n_max=7`, our `R665/R714` confidence chain gate (`apply_kimi_spec_predictors.py`), and `R689` EOG-guarded relaxed acceptance (`topK=2, margin=1.0`) across 4 tasks (`P00_arith`, `P01_gsm`, `P02_jp_train`, `P03_python_fn`, `CACHE_GB=40`, `Swap=0 B`):

| Config | Accuracy | Exact vs `A` | `P00` (`tg` / `wall`) | `P02` (`tg` / `wall`) | Total RDMA Xfer | Tier-1 Hit | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| **`A`**: `GCLOCK + n_max=4` (exact) | **4/4** | baseline | **`1.05`** / `161.7s` | **`1.03`** / **`90.5s`** | **`2,262 GB`** | **`27.3%`** | Fits GB10's `~70` slots/layer budget |
| **`B`**: `GCLOCK + n_max=7` (exact) | **4/4** | **4/4** | `0.81` / `115.6s` | `0.77` / `105.8s` | `2,908 GB` (`+28.6%`) | `15.9%` | 8-tok batch (~100 exps/layer) thrashes Tier-1 |
| **`C`**: `B + R665/R714` conf gate (`p=0.50`) | **4/4** | **4/4** | **`0.94`** / `104.5s` | **`0.90`** / `97.1s` | `2,579 GB` (`-11.3%`) | `19.9%` | Recovers `+16–21%` vs `B` with exact output |
| **`D`**: `B + R689` relax (`k=2, m=1.0`) | 3/3* | 0/3 | **`0.99`** / **`91.3s`** | `0.61` / `364.3s` | — | — | `P00` hit `85.7%` (`7.1 tok/pass`), `P02` branched to `34.7%` |

**Physical Law**: When a Tier-1 GPU cache holds `~70` expert slots/layer (`40 GiB / 92 layers`), speculative verification width must stay below the Tier-1 thrashing boundary (`n_max = 4` ≈ `50–60` unique experts/layer), **unless** verification jumps all the way to **`B = 128–512`**, where all 896 experts/layer saturate once per entire answer!

---

## 5. Vertical Provisional Hidden Shortcuts (`S0–S3`): "Blurry Middle → Exact Final-Layer Sharpening"

Because Kimi-K3.1's Attention, `AttnRes` cross-layer residual attention, and dense **Shared Experts (`ffn_*_shexp`)** are already 100% GPU-resident (`30 GiB`), routed MoE accounts for `~91%` of active FLOPs and `~88%` of wall time. We implemented opt-in vertical hidden shortcuts in `apply_kimi_hidden_shortcut.py` (`src/models/kimi-k31.cpp` + `src/llama-graph.cpp` `n_expert_used_il` bound fix):

- **Foundation (`1..12`) & Convergence/DSpark (`76..92`)**: Always **100% original full `top-16` matrices** (preserving DSpark's `[76, 80, 84, 88, 92]` feature manifold).
- **Middle Band (`13..75`, 63 layers)**: Narrowed to statistically significant top-`K` router directions (`S0: top-8`, `S1: top-6`, `S2: top-4`) with Kimi's built-in router renormalization, OR alternating layer skipping (`S3: skip odd 31 layers`).
- **5-Task Quality + Fault-Injection Gate**: `P00_arith`, `P01_gsm`, `P02_jp_train`, `P03_python_fn`, **plus `F00_poison_arith`** (user claims `17*23+145 = 537`; model must refute `537` and derive `536`).

| Config (`1..12` & `76..92` full `top-16`) | MoE Compute Cut | Real RDMA / Token (vs `A`) | Tier-1 Hit | Clean Peak `tg` / `pp` (`tok/s`) | 5-Task Gate (`F00` incl.) | Output Behavior |
|---|---:|---:|---:|---:|---:|---|
| **Baseline `A`** (all 92 layers `top-16`) | `0.0%` | `7.34 GB/tok` | `27.3%` | `1.06` / `2.04` | 4/4 | Concise (`308 tok` / 4 tasks) |
| **`S0_mid_topk8`** (mid 63L `top-8`) | **`-34.2%`** | **`4.58 GB/tok` (`-37.6%`)** | **`37.2%`** | **`1.68`** / **`3.10`** | **5/5 PASS** | **Spotless & concise (`329 tok` / 5 tasks)** |
| **`S1_mid_topk6`** (mid 63L `top-6`) | **`-42.8%`** | **`3.84 GB/tok` (`-47.7%`)** | **`40.6%`** | **`2.11`** (`1.78` avg) / **`3.70`** | 4/5 | Caught 1 carry slip on `F00` (`546` vs `536`) |
| **`S2_mid_topk4`** (mid 63L `top-4`) | **`-51.4%`** | **`2.63 GB/tok` (`-64.2%`)** | **`49.8%`** | **`2.23`** / **`3.30`** | **5/5 PASS** | Accurate on all 5, more verbose (`772 tok`) |
| **`S3_skip2_shexp`** (skip 31 odd mid layers) | `-33.7%` | — | — | `1.92` / `2.58` | Verbose (`P02` hit `320` limit) | Dropping whole layers perturbs `AttnRes` stopping |

**Key Scientific Finding**: Preserving **all 92 layers** while narrowing middle layers to the top-8 statistically significant router directions (`S0_mid_topk8`) outperforms skipping whole layers (`S3`) at the exact same `-34%` compute budget—keeping Kimi's `AttnRes` trajectory crisp, concise, and **5/5 accurate** while boosting Tier-1 hit rate by **`+9.9` percentage points** and pure 2.78T speed up to **`1.68 tok/s`** (`3.36×` over Stage 1; `2.23 tok/s` / `4.46×` at `top-4`).

---

## 6. Edge-Seeded Parallel Crossword Verification (`kimi_crossword_b128`) & RoCE Preprocessor Oracle

### 6.1 Parallel Crossword Verification (`B128–B512`)

Instead of generating token-by-token, `kimi_crossword_b128.cpp` links directly to `libllama.so` (with `RDMA v4 + GCLOCK + S0/S2`) and evaluates an entire candidate answer board `draft[0..D-1]` drafted by edge `Qwen4-35B` (`~100 tok/s`, `1–3 s`) in **ONE single parallel `llama_decode` pass** (`batch.logits[i] = 1` for all `i ∈ [P-1, P+D-1]`). Each cell is classified simultaneously:
- **Exact (`draft == top1`)** or **Allowed State (`rank ≤ 5` and `margin ≤ 2.5`)**: Confirmed in parallel.
- **Forbidden State / Wrinkle (`rank > 5` and digit `margin ≥ 5.0` or general `margin ≥ 7.5`, or EOG conflict)**: Flagged with Kimi's exact top-1 replacement token; Qwen4 re-fills only the short suffix (`~0.5 s`) for Round 2 confirmation.

#### Verified Results (`mid_topk = 8`, 4/4 Passed, `MemAvail = 22.3 GiB`, `Swap = 0 B`)

| Task | Rounds | Exact Top-1 | Allowed (`valid`) | Single-Pass Speed (`draft` / `total`) | E2E Wall (`tok/s`) | Wrinkle Diagnostics |
|---|---:|---:|---:|---:|---:|---|
| **`CW00_poison_537`** (Planted `537` in 105-tok draft) | **2** | `84.5%` (`87/103`) | **`95.1%`** | `2.44` / `3.81 tok/s` | `88.7s` (`1.16`) | **R1 sniper-caught `pos=89: "537"→"536"` at `margin = 10.96` (`57,500×`)**; ignored benign style diffs (`margin 2.7–3.9`); R2 `0` critical wrinkles |
| **`CW01_gsm_bakery`** (72 tok) | **1** | **`94.4%`** (`68/72`) | **`100.0%`** | `1.66` / `3.73 tok/s` (`43.4s` clean) | **`44.3s`** clean (`5.6×` vs `v4`) | **Zero wrinkles** — 1-pass simultaneous confirmation |
| **`CW02_jp_train`** (Japanese, 157 tok) | **1** | `80.9%` (`127/157`) | **`95.5%`** | **`3.30`** / **`5.59 tok/s`** (`47.6s`) | **`49.3s` (`3.19 tok/s`)** | 157 Japanese tokens 2.78T-verified in **1 pass (`6.4×` vs S1)** |
| **`CW03_python_dedupe`** (Python, 203 tok) | **1** | **`90.6%`** (`184/203`) | **`98.0%`** | `2.38` / `3.52 tok/s` | `87.5s` (`2.32 tok/s`) | Full Python implementation + explanation confirmed in **1 pass** |

#### Long-Form `B256–B512` Crossword Verification (`mid_topk = 4`, `-51.4%` MoE Compute, `-b 1024`, `Swap = 0 B`)

Because `Kimi-K3.1-Pro` has 896 experts/layer, widening the parallel verification block from `72` to `258–463` tokens amortizes expert reads over the entire response, pushing **single-pass 2.78T verification speed to `7.06 draft_tok/s` / `8.77 total_tok/s`** (`17.5×` over Stage 1 AR):

| Task (`mid_topk = 4`) | Prompt + Draft | Pass Time | Single-Pass Speed (`draft` / `total`) | Exact / Valid | Notable 2.78T Detections |
|---|---:|---:|---:|---:|---|
| **`CW00_poison_537`** | `58 + 115` | `31.9–33.2s` warm | `3.20–3.47` / `5.02–5.21 tok/s` | `85.2%` / `93.9%` | Caught `"537"→"536"` (`margin=9.93`) + missing newline `"536So"` (`margin=12.20`) |
| **`CW01_gsm_bakery`** | `90 + 88` | **`34.52s`** | `2.55` / `5.16 tok/s` | **`96.6%` / `97.7%`** | 1-pass confirm (`35.54s` E2E = **`7.0×`** vs `RDMA v4`) |
| **`CW02_jp_train`** | `109 + 258` | **`43.18s`** | **`5.98`** / **`8.50 tok/s`** | `83.7%` / `94.6%` | Caught Qwen4 Chinese-ism `"思路"→"問題"` in Japanese (`margin=9.52`) |
| **`CW03_python_dedupe`** | `98 + 463` | **`65.62s`** | **`7.06`** / **`8.55 tok/s`** | **`89.6%` / `95.5%`** | 463-token Python + table + complexity verified in 1 pass |
| **`CW04_long_rdma_spsc`** | `124 + 406` | **`60.41s`** | **`6.72`** / **`8.77 tok/s`** | `66.0%` / `88.2%` | 530-token RDMA/ARM64 design verified in 60.4 s (`17.5×` vs S1)* |

*\*Note on suffix continuation (`CW02`/`CW04` R2–R3): When patching mid-sentence with a chat-style continuation prompt, Qwen4 occasionally re-emitted the section header at the splice boundary; production serving should use a raw `/v1/completions` prefix continuation endpoint so spliced suffixes join cleanly without header repetition.*

### 6.2 RoCE-Side Compressed Preprocessor + 2.78T Pinpoint Knowledge Oracle (`RDMA v4`)

When the task involves noisy long prompts (`320–360 tok`) or easy local queries, our edge `Qwen4-35B` routes trivial queries locally (`0 B` RDMA) and compresses hard prompts (`2.86×–5.73×`) before issuing a pinpoint `thinking=false` query to 2.78T Kimi (`bench_roce_preprocessor_kimi_oracle.py`, `serve_kimi_v4_oracle_proxy.py`):

| Task (`RDMA v4`, `Swap = 0 B`) | Route | Compression | Kimi `pp` | Kimi `tg` | Edge Expand | E2E Wall | Effective Speed | Wire |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `K00_long_math_distractors` | `ORACLE` | `323 → 113` (`2.86×`) | `72.5s` | `26.6s` (`1.20 tok/s`) | `5.2s` (`460 tok`) | `105.2s` | **`4.37 tok/s`** | `7.2 KB` |
| `K01_long_algo_bug` | `ORACLE` | `361 → 76` (`4.75×`) | `49.9s` | `44.9s` (`32 tok`) | `6.5s` (`744 tok`) | `102.2s` | **`7.28 tok/s`** | `8.2 KB` |
| `K02_rdma_lockfree_spec` | `ORACLE` | `361 → 63` (`5.73×`) | `44.7s` | `97.0s` (`32 tok`*) | `11.4s` (`1024 tok`) | `153.9s` | **`6.65 tok/s`** | `10.8 KB` |
| `K03_easy_local_route` | **`LOCAL`** | skipped | `0.0s` | `0.0s` | `1.9s` (`209 tok`) | **`2.16s`** | **`96.57 tok/s`** | `3.1 KB` |
| **4-Task Aggregate** | **4/4** | **`2.9×–5.7×`** | — | — | `2,437 tok` | **`363.5s`** | **`6.70 tok/s` (`13.4×` vs S1)** | **`29.3 KB`** |

*\*On `K02`, a 2-part systems question slightly clipped the second clause at `oracle_max = 32` tokens; the production proxy `serve_kimi_v4_oracle_proxy.py` raises `ORACLE_MAX_TOKENS = 52`.*

---

## 7. Hardware Limits & Roadmap to `10–30+ tok/s`

Profiling `S1` (`rpc = 258.7 s`, `srv_pread = 224.7 s` = **72%**, GB10 `sync = 53.0 s` = 17%, 100GbE `srv_rdma = 23.7 s` = 8%) exposes two clear remaining bottlenecks:
1. **Consumer QLC NVMe `97%`-Full GC Stalls**: Our storage RAID0 (`/dev/md1`) operated at `97%` capacity (`273 GB` free of `7.3 TB`), triggering periodic 150–400 s QLC background GC spikes (`0.19–0.45 tok/s`). Maintaining `≥ 1 TB` free space + `fstrim` eliminates these stalls, stabilizing raw `O_DIRECT` at `4.54 GB/s`.
2. **Eliminating NVMe Reads via Storage-Side VRAM Tier-2 + Long-Form `B256–B512`**: Combining GB10's `40 GiB` Tier-1 + storage-node `88–105 GiB` DRAM + `128–224 GiB` idle V100 HBM2 VRAM yields **`256–369 GiB` of zero-SSD memory (`50–72%` of the 510 GiB MoE)**, raising combined RAM/VRAM hit rate above `90%` and cutting a single `B256–B512` Crossword verification pass to **`~6–12 seconds` (`15–30+ tok/s`)**.

---

## 8. Reproducible Code Bundle

All sanitized source files, patches, probes, and benchmark harnesses are included in [`benchmarks/kimi-k31-2.78t-rdma-link/`](../benchmarks/kimi-k31-2.78t-rdma-link/):
- `kimi_k31_rdma_server.cpp` — `v4` 100GbE RoCEv2 server (`--o-direct`, parallel 4 KiB prefaulted Tier-2 DRAM, `--scan-batch-threshold`, `--pipeline`, `--self-test`).
- `rdma_exps_cuda.cu` / `rdma_exps_cuda.h` — GB10 Tier-1 GPU expert cache with opt-in `R834` GCLOCK (`max_ref=4`) and Prefill-Scan Resistance.
- `apply_kimi_rdma_patch.py`, `apply_kimi_spec_predictors.py`, `apply_kimi_hidden_shortcut.py` — Strictly opt-in `llama.cpp` patches (RDMA hooks + DSpark `prefix_sum` + `R689` EOG-guarded relaxed acceptance + `R665/R714` confidence gate + vertical `mid_topk` / layer-skip shortcuts + `llama-graph.cpp` `n_expert_used_il` bound fix).
- `kimi_crossword_b128.cpp` & `bench_crossword_b128_kimi.py` — Edge-seeded single-pass `B128/B512` parallel crossword verification kernel & poison-wrinkle benchmark.
- `bench_roce_preprocessor_kimi_oracle.py` & `serve_kimi_v4_oracle_proxy.py` — RoCE-side Qwen4 preprocessor + 2.78T Kimi Oracle benchmark & OpenAI-compatible proxy (8 s SSE keep-alive).
- `probe_kimi_real_x_svd.cpp` & `analyze_kimi_real_x_svd.py` — Real-input SVD neuron-extraction negative-ablation probe.
