# KISNnoichigeki V5 Benchmark Report — Single-User `B128/B512` Parallel Crossword on 510B `DeepSeek-V4.1-Flash-1017` & 2.78T `Kimi-K3.1-Pro`

> **Navigation:** **[⬆️ Top (`README`)](../../README.md)** · **[V5 Overview](V5_2.78T_CROSSWORD_B512.md)** · [V4](V4_RDMA_2.78T_AND_GB10_NVFP4.md) · [V3](V3_PARALLEL_SOT_MULTI_V100_GB10.md) · [V2](V2_DISCRETE_FP8_AND_MULTIMODEL_ORCHESTRA.md) · [V1](V1_SINGLE_NODE_UMA_AND_HETEROGENEOUS_MOE.md)

**All measurements below are single-user (`B = 1` chat, NOT multi-user batching) on a single NVIDIA GB10 / DGX Spark (`117 GiB` UMA, `Swap = 0 B`), with 100% of every answer token verified through all layers of the target frontier model (no Oracle / local-routing average).**

![DeepSeek-V4.1-Flash-1017 Community Speed Comparison vs. KISNnoichigeki V1-V5](../KISNnoichigeki_DS41_Community_Comparison.png)

---

## 1. Executive Summary (Single-User Chat, `Swap = 0 B`)

| Target Frontier Model | Storage / Memory Path on 1× GB10 | Previous Best AR Decode | **V5 Single-User `B128/B512` Crossword** | Speedup vs. AR |
|---|---|---:|---:|---:|
| **510B `DeepSeek-V4.1-Flash-1017`** (`8 KB` MXFP4-down + `R859`) | Local 1 TB NVMe + `72 GiB` 2 MB-hugepage GCLOCK Arena (`70.3–73.4%` hit) | `14.59–15.16 tok/s` avg (`18.56` peak) | **Cold: `19.3–30.4` draft / `20.8–38.4` total tok/s**<br/>**Warm: `33.8–90.7` draft / `36.5–114.1` total tok/s** | **`2.0×–7.5×`** |
| **2.78T `Kimi-K3.1-Pro`** (`KLX-IQ1_S`, `592.68 GB`, `mid_topk=4`) | 100GbE RoCEv2 (`O_DIRECT` + `88 GiB` Tier-2 DRAM) + **GB10 `40 GiB` Partitioned Hot/Scratch Tier-1** (`16.6%` hit) | `0.50` (S1) → `1.06` (exact) → `2.23` (pure 2.78T `仮hidden`) | **`7.34–7.86` draft / `8.87–10.22` total tok/s** (`5.27–5.38 GB/s` steady) | **`20.4×`** vs. S1 (`4.6×` vs. pure `S2`) |

---

## 2. 510B `DeepSeek-V4.1-Flash-1017` × V5 (`B128/B512` Crossword on Local GB10 NVMe)

### Setup
- **Engine**: `ds41_crossword_b128` linked directly against `R859` `libllama.so` (`-ngl 99`, `_exps=CPU, engram_embd=CPU`, `LLAMA_LOAD_MODE_MMAP`, `-c 4096 -b 1024 -ub 128`).
- **Parameters**: `LLAMA_UNIT_GPU=1`, `LLAMA_UNIT_GPU_PREFILL=1`, `LLAMA_UNIT_GPU_CACHE_GB=72`, `M=768`, `M_DEMAND=256`, `W_DEMAND=1`, `M_MIN=64`, **`LLAMA_UNIT_GPU_M_DEMAND_PREFILL=1`**, `RANK=64 dp4a`, `ENGRAM_DIRECT=1`, `GGML_CUDA_GRAPH_SEGMENTS=0`.
- **Edge Drafter**: `Qwen4-35B-A3B` (`0.7–5.4 s` per draft board).
- **Memory Safety**: `PRE_LOAD MemAvail = 111.52 GiB`, `POST_LOAD MemAvail = 104.67 GiB`, `FINAL MemAvail = 111.63 GiB`, **`Swap = 0 B`** throughout.

### Per-Task Verified Results (Single-User Chat)

| Task | Prompt + Draft Tokens | Qwen4 Draft Time | **510B Pass Time** | **Draft tok/s** | **Total tok/s** | Exact / Valid | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `CW01_gsm_bakery` (R1) | `58 + 57` | `0.70 s` | `6.43 s` | `8.86` | **`17.87`** | `78.9%` / `93.0%` | 1 pass, 0 wrinkles (`E2E 7.13 s`) |
| `CW02_jp_train` (R1 cold) | `62 + 237` | `2.40 s` | **`7.79 s`** | **`30.42`** | **`38.38`** | `80.6%` / `90.7%` | Unseen JP math; `2.5×` vs. `R859c` AR |
| **`CW02_jp_train` (R2 warm)** | `62 + 240` | `2.32 s` | **`2.65 s`** | **`90.70`** | **`114.13`** | `83.3%` / `91.2%` | **>100 total tok/s on 510B on 1× GB10** |
| `CW03_python_dedupe` (R1 cold) | `34 + 422` | `3.94 s` | `21.89 s` | **`19.27`** | **`20.83`** | `81.3%` / **`96.7%`** | 422-tok long Python + complexity |
| **`CW03_python_dedupe` (R2 warm)** | `34 + 422` | `3.49 s` | **`12.48 s`** | **`33.82`** | **`36.54`** | `82.5%` / **`96.4%`** | Warm 72 GiB Arena |
| **`CW04_long_rdma_spsc` (R1 cold)** | `60 + 488` | `5.38 s` | **`20.33 s`** | **`24.01`** | **`26.96`** | `75.8%` / `91.6%` | **1 pass clean; E2E `25.7 s` (`19.0 tok/s` E2E)** |

### `R859` Runtime Telemetry
- **Total unit lookups**: `413,024,256` units across `832` layer calls (`106,178,247` skipped via router-weighted `w_demand`).
- **72 GiB GCLOCK Arena hit rate**: **`70.3%`** cumulative (peaking at **`73.4%`** during `CW02`).
- **One-time cold initialization (`CW00 R1`)**: `212.5 s` (includes lazy `72 GiB` 2 MB-hugepage Arena allocation + `18.4 GB` `core.bin` + `28 GB` SVD sketch preload; all subsequent requests run warm in `2.65–21.9 s`).

### Honest Findings & Next Tuning Items for DS41 V5
1. **Cross-family agreement is strong (`90.7–96.7%` valid, `76–83%` exact)** — matching 2.78T Kimi (`88–96.7%` valid).
2. **Fault-injection threshold sensitivity (`CW00_poison_537`)**: With Kimi's threshold (`margin >= 5.0` logits) and our minimal `<｜User｜>...<｜Assistant｜></think>\n` prefix, DS41 did not trigger a critical flag on `537` (`exact=79.6%, valid=91.8%, crit=NONE`), whereas stylistic header tokens (`#` → `まず`, `m=10.03`) triggered unnecessary repairs on `CW02`. Next tuning step: apply DS41's exact Jinja chat template, ignore pure-markdown formatting tokens, and calibrate DS41's digit-conflict margin threshold (`~3.0–4.0` logits).

---

## 2.5. 20-Task Accuracy & Multi-Domain Fault-Catch Suite (510B DS41 V5.1) + Zero-RoCE Single-DGX-Spark Standalone

![KISNnoichigeki V5.1 20-Task Verification & Throughput Suite](../KISNnoichigeki_V5_20Task_Verification.png)

### V5.0 → V5.1 Filter Calibration Ablation (20 Tasks, 72 GiB Arena, `Swap = 0 B`)
- **V5.0** (first-come wrinkle selection): `9/10` poison caught, `8/10` surgically repaired, `9/10` live pass (opening phrasing drift at `pos ≤ 2` caused false alarms).
- **V5.1** (skip opening style drift `pos ≤ 2` + max-margin factual conflict priority):
  - **Part A (10 Multi-Domain Poisoned Drafts)**: **`10/10` caught & `10/10` surgically repaired (100%)** in `1.64–3.06 s` per task (`537→536`, `3911→3901`, `98→99`, `74→72`, `Vitamin C→K`, `O(n²)→O(log n)`, `28→18`, `25→20`, `思路→平均`, `range(1,10)→11`).
  - **Part B (10 Live Unseen Tasks)**: `9/10` pass (honest failure: `L08` triggered a prose heading synonym `'Example'→'Explanation'` at `m=6.6`), **`17.1 avg / 29.8 peak` E2E tok/s**, **`51.4 avg / 93.5 peak` draft tok/s**, **`67.9 avg / 107.7 peak` total tok/s**, `Swap = 0 B`.

### 100% Standalone Single-DGX-Spark (Zero RoCE, Zero 2nd PC, `Swap = 0 B`)
Co-locating **BOTH** `Qwen4-35B ALL_MXFP4 + DFlash2 Q8_0` (`~31 GiB`, `60–170 tok/s`) **AND** `510B DeepSeek-V4.1-Flash-1017` (`44 GiB` GCLOCK Arena, `63.0–67.6%` hit) on **ONE single 117 GiB GB10** (`MemAvail = 13.8–17.4 GiB`, **`Swap = 0 B`**):
- **Poison Fault-Catch & Repair**: **`5/5` (100%) caught & fixed** in `2.72–5.46 s` (`537→536`, `74→72`, `Vit C→K`, `25→20`, `思路→平均`).
- **Live Single-User Chats**: **`11.2–14.3 tok/s` E2E** (`12.7–86.7` draft / **`14.8–114.7` total tok/s**), plus live spontaneous hallucination catch (`'255'→'510'`, `m=6.1` on `S05`).
- Full step-by-step installation guide: **[`docs/SINGLE_DGX_SPARK_DS41_V5_INSTALL.md`](../SINGLE_DGX_SPARK_DS41_V5_INSTALL.md)**

---

## 3. 2.78T `Kimi-K3.1-Pro` × V5 Update — Partitioned Tier-1 Hot/Scratch Cache (`10.22 total tok/s`)

### Problem Diagnosed & Fixed in `rdma_exps_cuda.cu`
In earlier `B512` Crossword runs, GB10's `40 GiB` Tier-1 GPU cache recorded **`0.0%` hit rate (`hits = 0`)**:
- Each `B512` layer touched `~300–350` unique experts across `73` Pool-0 layers (`~24,800` allocations/pass vs. `5,168` slots), causing the GCLOCK clock hand to wrap `~36×` per pass and evict all `ref=4` hot entries before Layer 25.

**Fix (Partitioned Hot Region + Dedicated 384-Slot Scratch Ring, `LLAMA_KIMI_RDMA_CROSSWORD_HOT_PER_LAYER=64`)**:
- Partition each pool into **`[0, n_slots - 384)` Hot Region** (`5,745` slots = `35.1 GiB` permanently shielded) and **`[n_slots - 384, n_slots)` Cold Scratch Ring** (`384` slots = max experts per layer).
- Cold tail misses allocate exclusively inside the Scratch Ring and **never scan or decrement** Hot Region entries.
- Combined with freeing `2.11 TB` on the storage node NVMe RAID0 (`97% → 68%`), QLC GC stalls disappeared completely (`5.27–5.38 GB/s` sustained across `874.6 GB`).

### Verified Live SSE Results (`Swap = 0 B`, `MemAvail = 21.58 GiB`)

| Task (Live Proxy SSE) | Prompt + Draft | Pass Time | **Draft tok/s** | **Total tok/s** | Valid % | Tier-1 Hits & Bug Catch |
|---|---:|---:|---:|---:|---:|---|
| **Japanese Math** (`CW02`, Pass 2 warm) | `103 + 263` | **`35.8 s`** | **`7.34`** | **`10.22`** (`20.4×` vs S1) | **`95.1%`** | **`16.6%` Tier-1 hit** (`4,521` hits, **`-32.3 GB`** RDMA saved); caught `"思路"→"問題"` (`m=9.4`) |
| **Long Python** (`CW03`, Pass 2 warm) | `62 + 483` | **`61.5 s`** | **`7.86`** | **`8.87`** | **`96.7%`** | `3,621` Tier-1 hits (`-19.9 GB` saved); caught `"anything"→"lists"` (`m=8.1`) |
| **Router SSE Keep-Alive Fix** | — | — | — | — | — | Switched router streaming loop from `resp.read(4096)` (which buffered 13 B keep-alives) to `resp.readline()` (`keepalives=10`, zero timeouts) |

---

## 4. Reproducible Source Files

- `benchmarks/kimi-k31-2.78t-rdma-link/rdma_exps_cuda.cu` — Updated with opt-in `LLAMA_KIMI_RDMA_CROSSWORD_HOT_PER_LAYER` partitioned Hot/Scratch pool
- `benchmarks/kimi-k31-2.78t-rdma-link/serve_kimi_v5_crossword_proxy.py` — Updated with Tier-1 hot pinning, multi-turn history, and 1-pass debate JSON mode
- `benchmarks/kimi-k31-2.78t-rdma-link/ds41_crossword_b128.cpp` — Standalone 510B `DeepSeek-V4.1-Flash-1017` `B128/B512` Crossword engine (`LLAMA_LOAD_MODE_MMAP`, `_exps=CPU, engram_embd=CPU`)
