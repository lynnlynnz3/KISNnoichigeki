# kimi-k31-pro-gb10 (`KTR4` / `V8MB` / `V7`) — Kimi-K3.1-Pro (2.78T)

[🇯🇵 日本語 (Japanese)](README_JA.md) · ← [English Home](../README.md) · 📘 [How It Fits & ECC Deep-Dive](../legacy/docs/HOW_IT_FITS_AND_RUNS_EN.md) · 📊 [Benchmarks & Methodology](../legacy/docs/BENCHMARKS_AND_METHODOLOGY_EN.md) · [`ds41-trellis-v2` (DeepSeek 552B)](../legacy/ds41-trellis-v2/README.md)

MIT-licensed CUDA engines, C++ `< 10 µs` Product Automaton, `KISNV8MB` 4-bit Top-1,024 hybrid expert overlay, and turnkey multi-GPU / Dual-Spark launchers for running **`Kimi-K3.1-Pro` (2.78T parameters, `93` layers · `92` MoE layers × `896` experts)** on an **around `$5,000` used-parts standalone `V100×N (OCuLink) + RTX 3090×N` PC (`144–176 GiB` VRAM, local NVMe RAID)** or **Dual `2× 4TB DGX Spark` (`200GbE`)**.

> **Speed vs. Accuracy At-a-Glance (`~$5,000` PC, `144 GiB` VRAM)**:
> - **With `ECC-KTR4` ON (Accuracy-First Default)**: **`~5+ tok/s`** JP chat (`5.09–5.18 tok/s` Lightweight KTR4, `3.37–5.0 tok/s` Full-SQ4; GSM8K/Code `6.3–16.2 tok/s`, Official 15Q non-code **`90.9–100%`**).
> - **Without `ECC-KTR4` (`ECC-KTR4` OFF, `SPINE-TP4` Fast Direct-AR)**: **`10–11.2 tok/s`** (`Full k=16`, `V8MB`, `Fast-GEMV T=1`, exact `FP32` AllReduce; HTTP `9.5–10.4 tok/s`, standalone JA `11.22 tok/s`).

> **Honest Scope**: This is an **adaptive mixed-precision** approximate engine (quantized Spine + `V8MB`/2-bit SQ2 fast path + selective 4-bit Full-SQ4 HARQ re-verification). It is **not** lossless or bit-equivalent to full `NVFP4`/`BF16` Kimi-K3.1-Pro. Zero model weights are redistributed.

---

## 1. At-a-Glance Verified Operating Points (`~$5,000` used PC: `6× V100 16GB [OCuLink] + 2× RTX 3090`, `144 GiB` VRAM)

<p align="center">
  <img src="../docs/orchestra_oculink_4k_rig.jpg" alt="Around $5,000 standalone rig: 6x Tesla V100 16GB via OCuLink + 2x RTX 3090 24GB" width="520" />
</p>

All operating points keep `93/93` `balanced` Spine (`41.66 GiB`) resident in VRAM, `9,631–9,843` VRAM MoE slots (`83+ GiB`) across GPU Expert Parallel (`EP`), Host DRAM Tier-2 cache, and local NVMe RAID:

| Operating Mode (`T = 0.0`) | `ECC-KTR4` | Decode (`tok/s`) | Verify Latency | Verified Quality (Honest 33Q Audit) | Raw Logs |
|---|---|---:|---:|---|---|
| **Lightweight `KTR4` + Auto-AR** *(Accuracy-First Default, `Full k=16`, `PREFILL_MAX_COLD=4`)* | **ON** | **JP Chat `5.09–5.18`** *(E2E `19.5–20.7s`)* · **GSM8K/Code `6.3–16.2`** | `1,116–1,306 ms` (`5–7%` rounds) | **Non-code 15Q `10/11 (90.9%)`** · **GSM8K `7/10`** · **Auditor `3/4`** (`B1` Keigo spotless, `B3` Python 7/7) · Exec Python `2/9` | [`eval15q`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval15q_v2.json) · [`eval18q`](results/orchestra_8gpu_kimi_ktr4_prefill4_eval18q.json) · [`autoar_4t`](results/orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json) |
| **`V8MB` + `Fast-GEMV` + Top-4 Selective Full-SQ4 `KTR4`** (`KEEP_PAGECACHE=1`, `VERIFY_MAX_COLD=0`) | **ON (Full-SQ4)** | **JP Chat `3.37–4.21`** · `B1/B2` `5.0` E2E | **`2,008 ms`** *(cut **`3.05×`** from `6,119 ms`, **`76.2%`** DRAM hit)* | **Official 15Q `12/15` (`11/11` [100%] non-code PASS — fixed `Q02/Q03/Q05/H03`!)** · `0` timeouts · GSM8K `6/10` · Auditor `2/4` · Exec Python `1/9` *(under `CODE_MAX_COLD=0` + `skip_v8mb=1`)* | [`fix4_15q`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval15q_v2.json) · [`fix4_18q`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_eval18q.json) · [`fix4_4t`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |
| **Public Full-Stack `SPINE-TP4` × 4-GPU EP** (`run_kimi_ktr4_spine_tp4_full_stack.sh`, Bounded Cross-Layer Prefetch `2T / MAX_JOBS=32`) | **ON / OFF** *(3-Arm Cold E2E)* | **Lightweight `2.81` · Full-SQ4 `2.08` · Direct-AR OFF `4.95`** *(mean cold E2E; agg `2.26 / 1.89 / 4.69`)* | **`2,022 ms`** (Light) / **`2,652 ms`** (Full-SQ4, `-23.8%` vs unbounded 4T) | **`41/76 (54.0%)`** / **`47/88 (53.4%)`** flips repaired · `code_cuda 1.85` (**`4.20×`** vs unbounded 4T `0.44`) · `math_euler 7.54` (OFF) | [`spine_tp4_3arm`](results/bench_kimi_public_spine_tp4_full_stack.json) |
| **`SPINE-TP4` × `8-GPU EP` Fast Direct-AR** (`4× V100 PHB TP4` Spine + `8-GPU EP`, `Full k=16`, `V8MB`, `Fast-GEMV T=1`, Exact `FP32` AR) | **OFF** *(Fast Mode)* | **`10.0–11.2`** *(93L `88.6–90.7 ms`, live JA `11.22`, HTTP `9.5–10.4`)*<br/>*(Ref `k=8`: **`13.1`** [`76.1 ms`])* | Exact `FP32` AR | Clean live EN/JA streaming chat (`9,843` VRAM MoE slots, `6,624` `V8MB`; breaks `10 tok/s` on 2.78T Direct-AR!) | — *(live Orchestra benchmark)* |
| **`pipeline_3gpu` Fast Chat Direct-AR** (`Full k=16`, `V8MB` `6,624` 4-bit Top-1,024, `Fast-GEMV`) | **OFF** *(Fast Mode)* | **`8.15–8.85`** *(E2E `5.96–7.02`)*<br/>*(Ref `k=8`: `9.73`)* | `112 ms` VRAM HARQ | Clean Japanese & technical prose (`0 B` extra VRAM for `V8MB` 4-bit top-1,024) | — *(public turnkey option)* |

---

## 2. Core Engineering Building Blocks (All Gate-1 Verified)

![Pillar 1: Neuron Functions & Non-Uniform Bit Allocation (Kimi V8MB vs DS41 KTR3)](../legacy/docs/kisnnoichigeki_kimi_v8mb_compression_en.jpg)

![Pillar 2: Deterministic < 10 us C++ Product Automaton](../legacy/docs/kisnnoichigeki_product_automaton_en.jpg)

![ECC-KTR4 Type-II HARQ Dynamic Error Correction](../legacy/docs/kisnnoichigeki_ecc_ktr4_harq_en.jpg)

1. **`KISNV8MB` Candidate-D Hybrid Expert Format (`0 B` extra VRAM)**: Replaces uniform 2-bit SQ2 inside the exact same `8.865 MiB` slot (`9,293,056 <= 9,295,872 B`) with **1,024 4-bit Nested Lloyd-Max + 1,136 2-bit + 912 0-bit pruned** neurons calibrated by activation importance (`6,624` hot experts across 92 layers).
2. **Spine `T=1` `Fast-GEMV` (`KIMI_V7_SPINE_FAST_GEMV=1`)**: Eliminates the `77.7%` Spine bottleneck (`91.67 / 118.02 ms` at `T=1, K=16`) via 2-row/warp coalesced `float4` activation sharing + 128B coalesced NVFP4 (`1.44–1.48×`), 256B coalesced MXFP8 (`1.59–1.70×`), and deterministic Split-K (`34/34` Gate-1 PASS on `RTX 3090` + `V100`, `cos = 1.00000000`, `bit_diffs = 0`).
3. **Rank-Windowed `lowbit` Full-SQ4 Overlay + 4 NVMe/Cache Fixes**: Limits Full-SQ4 escalation to top-`J` (`r < max_rank`) plain-SQ2 high-share experts, eliminates per-layer `17.6 MiB` `mmap` churn with `thread_local` buffers, and enables opt-in `KIMI_V7_MOE_KEEP_PAGECACHE=1`, cutting verify latency **`3.05×`** (`6,119 → 2,008 ms`) and NVMe misses **`4.58×`** (`197 → 43`/verify; 7-GPU Gate-1 `TEST 1A..3D` PASS, `warm_1L = 2.19 ms`).
4. **C++ `< 10 µs` Product Automaton + Zero-Rollback `KTR4` + GPU Online-Softmax GQA (`15.4×`)**: Embeds Type-II HARQ soft-decision margin checks, `--ktr4-strict-digits`, live `update_policy()`, and dynamic Spec↔Direct-AR switching (`--ktr4-auto-ar-tau-thresh`) right before `commit_tree_path` (`12/12` KTR4 + `13/13` Automaton + `2/2` Pipeline C-Loop + GPU GQA `15.39×` Gate-1 PASS).

---

## 3. Honest 33-Question Multi-Domain Audit Summary (`6× V100 + 2× 3090`, `T = 0.0`)

| Suite (`33` Verbatim Prompts) | `2-bit SQ2` (`PREFILL_MAX_COLD=0`) | `2-bit SQ2` (`PREFILL_MAX_COLD=4`) | **`V8MB` + `Fast-GEMV` + Top-4 Full-SQ4** | Honest Findings |
|---|---:|---:|---:|---|
| **Official 15Q — Non-Code** (`11` Qs) | `3/11` *(KV collapse)* | `10/11` (`90.9%`) | **`11/11` (`100.0%`)** | Full-SQ4 + `V8MB` + Strict Digits repaired `Q02/Q03/Q05/H03` with `0` timeouts |
| **Unseen OpenAI GSM8K (`#0..#9`)** | — | **`7/10`** (`6.3–16.2 tok/s`) | `6/10` | Clearly trails DS41 `552B` `KTR4` MXFP4 (`20/20` math-exact) |
| **Auditor 4Q (`B1..B4`)** | — | **`3/4`** (`B1` spotless, `B3` 7/7) | `2/4` (`B1/B2` `5.0 tok/s` E2E) | — |
| **All Executable Python (`9` Qs)** | `0/4` *(15Q subset)* | **`2/9`** (`22.2%`) | `1/9` *(under `CODE_MAX_COLD=0`)* | **Open weakness**: bracket/indent drops remain under low-bit MoE; uniform 4-bit code experts remain future work |

---

## 4. Quick Start

### 1. Standalone `V100×N + RTX 3090×N` PC (`sm_70;sm_86`)
```bash
cd kimi-k31-pro-gb10

# Build all 6 native C++/CUDA libraries (including public SPINE-TP4/TP8) + run Gate-1 CPU tests:
./install_kimi_ktr4_4xv100_32g_2x3090.sh

# Launch public full-stack SPINE-TP4 + 4-GPU EP + V8MB + Fast-GEMV + ECC-KTR4 + Bounded Prefetch:
./run_kimi_ktr4_spine_tp4_full_stack.sh

# Or pipeline_3gpu standalone rigs (ALWAYS place two 24GB RTX 3090 PCI IDs first in CUDA_VISIBLE_DEVICES!):
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./run_kimi_ktr4_6xv100_16g_2x3090.sh
# Other standalone rigs:
# ./run_kimi_ktr4_8xv100_16g_2x3090.sh
# ./run_kimi_ktr4_4xv100_32g_2x3090.sh
```

### 2. Dual `2× 4TB DGX Spark` (`256 GB` UMA, `200GbE` QSFP)
```bash
# On both Sparks:
./install_kimi_ktr4_dgx_spark.sh

# Spark #2 (NVMe backing):
ROLE=backing ./run_kimi_ktr4_dual_dgx_spark.sh
# Spark #1 (compute):
ROLE=compute ./run_kimi_ktr4_dual_dgx_spark.sh
```
> **Note on `TP2 × EP2` for Dual-Spark Owners**: The turnkey script above uses 1-node compute + 1-node `200GbE` RoCEv2 backing (since we only have 1 Spark on-site). Physically, splitting Dense Spine `TP2` and MoE `EP2` over `200GbE` RoCEv2 (`546 GB/s` aggregate, `~170–180 GiB` / `~19,000` local experts, `< 3 ms/tok` AllReduce) should roughly double single-user speed (`~9.5–10.5 tok/s` raw / `~5.5–7.5 tok/s` `ECC-KTR4`). If you have a second DGX Spark, we would love to see someone try and contribute `TP2 × EP2`!

### 3. Convert Official Safetensors → `v7-store` & Optional WFSA / DFlash2 Self-Distillation
```bash
python3 src/kimi_v7_stream_convert_96shards.py \
  --reuse-dir /path/to/Kimi-K3.1-Pro-NVFP4 \
  --index-json /path/to/Kimi-K3.1-Pro-NVFP4/model.safetensors.index.json \
  --out-root /path/to/kimi-k31-v7-store \
  --converter-bin ./build-ktr4-v100-3090/kimi_v7_pack_converter

# Optional static WFSA:
python3 src/build_kimi_wfsa_corpus.py --tok-model /path/to/tiktoken.model \
  --lib-path ./build-ktr4-v100-3090/libkimi_v7_automaton_drafter.so --out ./build/kimi_v7_static.kwfsa

# Optional DFlash2 (b=16) self-distillation:
python3 src/train_kimi_dflash2_b16.py --self-test
```

> **Original NVIDIA DGX (`DGX-1 V100 16GB/32GB`, `DGX-2`, `DGX A100` — Projected, Untested On-Site)**: Because the `~$5,000` test rig runs `sm_70` V100s over OCuLink (`~3.2 GB/s`), classic `DGX-1` (`7.2 TB/s` HBM2, `300 GB/s` NVLink, `512 GB` RAM) should match or exceed these numbers (faster TP AllReduce + huge Host RAM HARQ caching), and `DGX-2` / `DGX A100` can keep virtually the entire `V8MB` + Spine 100% resident in VRAM. See [`HOW_IT_FITS_AND_RUNS_EN.md`](../legacy/docs/HOW_IT_FITS_AND_RUNS_EN.md#5-1-projected-performance-on-original-dgx-systems-dgx-1--dgx-2--dgx-a100).

> **Security Note**: `kimi_v7_server.py` / `kimi_ktr4_server.py` have no built-in authentication and allow `*` CORS for local UI convenience. Keep `HOST=127.0.0.1` unless running on an isolated LAN or behind an authenticating reverse proxy.

---

<details>
<summary><b>Full Historical Tuning Progression (`Orchestra 8-GPU`), Gate-1 Details & `V7` Single-GB10 Archive (click to expand)</b></summary>

### Orchestra `6× V100 + 2× 3090` Tuning Progression (Preserved Raw Logs)

| Stage | Prefill (Cold / Cached) | Decode / E2E | Verify Latency | Raw Log |
|---|---:|---:|---:|---|
| Python 93L loop (`PREFILL_MAX_COLD=0`) | `17.52s` / `6.79s` | `2.15–2.65` / `1.25–1.85` | `340.3 ms` | [`live_chat`](results/orchestra_8gpu_kimi_ktr4_live_chat.json) |
| C++ `c_loop` max-speed (`k=8`, `cw=0.25`) | `6.08s` (`59.6 tok/s`) / `2.43s` | `5.66–7.20` / `3.56–4.51` | `170.8–228.4 ms` | [`cloop_live_4t`](results/orchestra_8gpu_kimi_ktr4_cloop_live_4t.json) · [`cloop_ab`](results/orchestra_8gpu_kimi_ktr4_cloop_ab_90tok.json) |
| Quality `Preset A` (`k=12`, `cw=0.0`, `VERIFY_MAX_COLD=0`) | `7.65s` / `2.88s` | `3.67–3.88` / `29.6–30.6s` | `182.1–190.5 ms` | [`presetA_4t`](results/orchestra_8gpu_kimi_ktr4_tuned_presetA_4t.json) |
| Quality `Preset F` (`k=12`, `VERIFY_MAX_COLD=1`, CPU GQA) | `7.63s` / `3.30s` | `2.18–3.09` / `40.3–46.0s` | `1,090–1,232 ms` | [`presetF_4t`](results/orchestra_8gpu_kimi_ktr4_tuned_presetF_4t.json) |
| Full `k=16` + GPU GQA (`T=16` Tree) | `8.10s` / `4.01s` | `3.46–4.69` / `26.0–30.1s` | `1,294–1,330 ms` | [`gpugqa_k16_4t`](results/orchestra_8gpu_kimi_ktr4_gpugqa_k16_4t.json) |
| Full `k=16` + GPU GQA + Auto-AR (`hard_prose=0.15`) | `8.01s` / `2.72s` | `3.98–4.30` / `18.8–28.4s` | `1,288–1,306 ms` | [`autoar_warm_4t`](results/orchestra_8gpu_kimi_ktr4_autoar_k16_warm_4t.json) |
| Full `k=16` + GPU GQA + Auto-AR Fast (`hard_prose=0.08`) | `7.97s` / `2.59s` | **`5.09–5.18`** / **`19.5–20.7s`** | `1,116–1,180 ms` | [`autoar_fast_4t`](results/orchestra_8gpu_kimi_ktr4_autoar_k16_fast_4t.json) |
| `V8MB` + `Fast-GEMV` + Top-4 Full-SQ4 (`KEEP_PAGECACHE=1`) | `507` cached (`36.6s` E2E) | `3.37–4.21` (`B1/B2` `5.0`) | **`2,008 ms`** (`76.2%` hit) | [`fix4_4t`](results/orchestra_8gpu_kimi_v8mb_fastgemv_fix4_4t.json) |

### Cross-Token Norm-Shock & Gate-1 Verification Logs
- **SQ2 vs SQ4 Fine Norm-Shock**: Direct `layer_01` audit confirmed HBM2 SQ4 Fine LRU (`6.16M` neurons) is 0-bit exact vs disk (`max_diff = 0.0`), but `m_active = 128` raises layer output norm by `+9.5%` vs `m_active = 0`, causing KDA/DSA KV drift if applied sparsely only on verify rounds. Therefore `KTR4_VERIFY_FINE_M` defaults to `0`.
- **Gate-1 Suites**: [`test_kimi_ktr4_automaton_ecc.py`](src/test_kimi_ktr4_automaton_ecc.py) (`12/12`), [`test_kimi_v7_automaton_drafter_cpu.py`](src/test_kimi_v7_automaton_drafter_cpu.py) (`13/13`), [`test_kimi_v7_spine_fast_gemv_gate1.py`](src/test_kimi_v7_spine_fast_gemv_gate1.py) (`34/34`), [`test_kimi_v7_ktr4_full_sq4_overlay_gate1.py`](src/test_kimi_v7_ktr4_full_sq4_overlay_gate1.py) (7-GPU `TEST 1A..3D`), [`test_kimi_v7_pipeline_cloop_gate1.py`](src/test_kimi_v7_pipeline_cloop_gate1.py) (`2/2`), [`test_kimi_v7_gpu_gqa_p2p_gate1.py`](src/test_kimi_v7_gpu_gqa_p2p_gate1.py) ([`results/orchestra_8gpu_gate1_gpu_gqa_p2p.json`](results/orchestra_8gpu_gate1_gpu_gqa_p2p.json): GPU GQA `15.39×`, `332.74 → 21.62 ms`).

### `V7` Archive — Single `1× 128 GB DGX Spark` + `100GbE` RoCEv2 Remote NVMe Backing

![KISNnoichigeki V7 Single 128 GB GB10 Pipeline](docs/kimi_v7_gb10_pipeline_poster.jpg)

- **Footprint (`balanced`, `Swap = 0 B` snapshot)**: `41.66 GiB` 93L Spine + `45.17 GiB` (`5,217`) SQ2 Hot LRU + `DFlash2 b=16` drafter (`Sparse Top-256 CPU INT8 Markov`). Cold misses streamed over `100GbE` RoCEv2 from remote NVMe host.
- **V7 Winner Metrics** ([`gb10_v7_10q_winner_audit.json`](results/gb10_v7_10q_winner_audit.json), [`gb10_v7_4arm_ablation_audit.json`](results/gb10_v7_4arm_ablation_audit.json), [`gb10_v7_live_heldout_5q_audit.json`](results/gb10_v7_live_heldout_5q_audit.json), [`gb10_cold_l2_spine_kernels.json`](results/gb10_cold_l2_spine_kernels.json), [`gb10_local_ssd_bench.json`](results/gb10_local_ssd_bench.json), [`gb10_v7_boot_memory_and_gate1_log.json`](results/gb10_v7_boot_memory_and_gate1_log.json)):
  - Prose decode: **`8.25 tok/s`** arith / **`7.11 tok/s`** agg / **`11.81 tok/s`** peak; All-10 decode `5.77` agg; Full E2E `2.14 tok/s` (`628 tok / 293.0 s`, `U+FFFD = 0`).
  - Task checks: `v1` `10/10` dev / `4/5` held-out (`v2` stricter grader: `9/10` dev / `3/5` held-out; `65/65` offline grader reproducibility via [`benchmarks/eval_v7_10q_and_heldout5q.py`](benchmarks/eval_v7_10q_and_heldout5q.py)). Supporting-detail errors under 2-bit SQ2 (`Q02` `3.7 m`, `Q03` `8.8 m`, `Q08` `量子フロー変換`, `Q10` `re_retry_limit`, `H05` pre-fence monologue leak) are documented transparently in the JSON logs.
  - Legacy `V7` GB10 build/launch scripts are preserved under [`legacy_v7/`](legacy_v7/).

</details>

---

## License

Original source code, kernels, and scripts are MIT-licensed ([`LICENSE`](../LICENSE)). No model weights are distributed; obtain third-party model and drafter weights separately under their respective licenses (`NVIDIA Open Model Agreement`, `Kimi-K3.1-Pro License`).
