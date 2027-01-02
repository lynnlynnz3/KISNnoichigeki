# ds41-trellis-v2 (`KTR4` / `KTR3`) — DeepSeek-V4.1-Flash (552B)

[🇯🇵 日本語 (Japanese)](README_JA.md) · ← [English Home](../../README.md) · 📘 [How It Fits & ECC Deep-Dive](../docs/HOW_IT_FITS_AND_RUNS_EN.md) · 📊 [Benchmarks & Methodology](../docs/BENCHMARKS_AND_METHODOLOGY_EN.md) · [`kimi-k31-pro-gb10` (Kimi 2.78T)](../../kimi-k31-pro-gb10/README.md)

MIT-licensed CUDA kernels, `llama.cpp` runtime integrations, deterministic encoders, turnkey installers, and auditable benchmark logs for **`DeepSeek-V4.1-Flash-1214`** (`552B` total, `40` MoE layers × `384` routed experts, `top_k = 6` + `1` shared expert) running at ~1.5–2.2 effective bits with zero SSD reads on the fast path — plus opt-in **`KTR4` (`ECC-KTR4`: Selective Exact 4-Bit MXFP4 Re-Verification)** via Type-II HARQ Margin-Lock.

---

## 1. At-a-Glance Verified Speed & Accuracy (`T = 0`, `Swap = 0 B`)

| Hardware | Mode | Decode (`tok/s`) | Quality & Accuracy (vs Official 4-bit MXFP4) | Raw Log |
|---|---|---:|---|---|
| **Single `1× DGX Spark`** (`128 GB` UMA, Local NVMe) | **`KTR4` Pure AR** *(Daily Chat Default, Zero-SSD KTR3 + Selective 4-bit MXFP4)* | **JA `16.4–17.5`** · Rust `17.24` · Math `16.2–18.7`<br/>*(8-query error-suite mean `15.64`)* | **`probes48` `47/48` (`97.9%`)** · **Degradation `0/38 (0.0%)`** · Mean KL **`0.0178` (`17.3×` lower)** · WikiText-2 PPL **`4.49`** (`-27.1%`) · GSM8K `19/20` (`20/20` math-exact) · LCB **`6/6`** · AIME24 **`4/5`** · Error Suite **`5/5`** | [`bench_ktr4_ar`](benchmarks/bench_ktr4_lowbit_ar_nvme_v3_fullpre.json) · [`4arm`](benchmarks/ktr4_4arm_ablation_summary.json) |
| **Single `1× DGX Spark`** (`128 GB` UMA, Local NVMe) | **`KTR4` All-in-One** *(Co-resident `DSpark Q8_0` + `BF16 Vision` + Grouped)* | **Vision JSON `35.93`** · Seq **`29.10`** · Long512 **`25.76`** · Code `16.50`<br/>*(JA/EN prose only: `11.5–14.0`)* | `5.6%` verify rate (`173.4 ms` avg, `37.3%` hit), exact Vision OCR & Chart JSON | [`bench8_ktr4`](benchmarks/bench8_ktr4_dspark_vision_v31_nvme_gb10.json) |
| **Single `1× DGX Spark`** (`128 GB` UMA, Local NVMe) | **`KTR3` Pure AR** *(100% Zero-SSD Baseline, `97.44 GiB`)* | **JA `19.7–20.3`** *(Overall Mean **`19.95`**)* | `probes48` `38/48` (`79.2%`), Top-5 `47/48`, Mean KL `0.3097`, PPL `6.16` | [`bench6_ktr3`](benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json) |
| **Single `1× DGX Spark`** (`128 GB` UMA) | **`KTR3` All-in-One** *(`DSpark Q8_0` + `BF16 Vision` + Grouped)* | **Vision JSON `38.03`** · Seq **`36.69`** · Code **`32.78`**<br/>*(JA/EN prose only: `13.8–16.8`)* | Prefill `62.0–105.9 tok/s`, exact Vision OCR & Chart JSON | [`bench8_ktr3_gb10`](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json) |
| **Standalone PC `6× V100 16GB + 2× RTX 3090`** (`144 GiB` VRAM) | **`KTR3` All-in-One** *(100% Zero-SSD EP `106.97 GiB` + `DSpark` + Vision)* | **Vision JSON `67.44`** · Seq **`56.11`** · Code **`52.60`** · **JA/EN Prose `29.7–30.4`** | Prefill **`197.4–218.2 tok/s`** · **`0.000 GB`** MoE SSD reads · exact Vision OCR & JSON | [`bench8_ktr3_orch`](benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json) |

> **Why is All-in-One JA prose (`11.5–14.0` / `13.8–16.8 tok/s`) slower than Pure AR JA (`16.4–19.95 tok/s`) on `1× DGX Spark`?**  
> Inside `128 GB` UMA, co-residing `7.43 GiB` `DSpark Q8_0` + `0.91 GiB` `BF16 Vision` trims pinned `KTR3` MoE from `97.44 GiB` (`100%` Zero-SSD) down to `88.5 GiB` (`~9 GiB` cold tail on NVMe), while lossless Auto-Bypass skips DSpark on Japanese prose. For daily Japanese chat on `1× DGX Spark`, use **Pure AR** (`16.4–17.5 tok/s` `KTR4` / `19.95 tok/s` `KTR3`, `0.000 GB` MoE SSD). On `6× V100 + 2× 3090` (`144 GiB`), all `106.97 GiB` + DSpark + Vision stay 100% Zero-SSD simultaneously (`29.7–30.4 tok/s` JA + `52.6–67.4 tok/s` Code/Vision).

---

## 2. How `KTR4` (`ECC-KTR4`) & `KTR3` Work

![ECC-KTR4 Type-II HARQ Dynamic Error Correction](../docs/kisnnoichigeki_ecc_ktr4_harq_en.jpg)

1. **`KTR3` Fast Path (`97.44 GiB` UMA / `106.97 GiB` EP, `0.000 GB` MoE SSD)**: Stores all `384/384` routed experts and `9/9` neuron blocks per expert (zero neuron pruning) in unified `v=2` Bitshift Trellis (`L=10`, `G=256`, Warp-SOA) with mixed per-block bit widths from `1.00b` to `3.00b`.
2. **Type-II HARQ Margin-Lock (`< 1%` non-I/O overhead, `LLAMA_KTR4_ECC=1`)**: A `< 0.5 µs` 1-warp GPU kernel tracks scale-invariant router-weighted low-bit exposure `E_low(t)`. Only uncertain tokens (low `Top-1 vs Top-2` logit margin, 2-gram flip memory with empirical self-demotion, or independent `dspark_high_conf_disagree`) trigger a 1-token KV rollback and surgical **Official 4-bit MXFP4** re-verification (`4.5 MiB` `O_DIRECT + io_uring` at `5.4–6.6 GB/s`, `T=1` `72×` reduced-atomic kernel).
3. **Selective Escalation Scope (`full` vs `lowbit`)**: In `exact_mode=full`, all 6 routed experts per layer restore 100% MXFP4 neurons; in the fast `exact_mode=lowbit` profile (`exact_max_bits=1.20, min_router_share=0.16`), each selected high-share low-bit expert restores 100% MXFP4 neurons while higher-bit (`>= 1.20b`) or low-share experts stay on `KTR3`. `KTR4 v3.2` adds Bug #5 multi-step DSV4 KV rollback, `EXACT_PREFILL_CAP=256`, live `update_policy()`, and `Ktr4AdapterCallback`.

---

## 3. Controlled 4-Arm Ablation & Standard Quality Benchmarks (`1× DGX Spark`, `Swap = 0 B`)

![Controlled Verification: 2x2 ECC-KTR4 Ablation (DS41 552B) & Spine T=1 Fast-GEMV (Kimi 2.78T)](../docs/kisnnoichigeki_ablation_and_fastgemv_en.jpg)

### 3-1. Exact Prefill × Decode Selective Verification (`probes48` vs Official 4-Bit MXFP4)

| Arm | Exact Prefill | Decode Exact | `probes48` Top-1 | `probes48` Top-5 | Mean KL (`nats`) | Degraded (`KTR3 exact → wrong`) | Decode Speed | Error Suite | Raw Logs |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A (`KTR3`)** | OFF | OFF | `38/48` (`79.2%`) | `47/48` (`97.9%`) | `0.3087` | `0/38` | `19.67 tok/s` | `3/5` | [`armA`](benchmarks/probes48_ktr3_ar_armA_off_off.json) |
| **Arm B (Prefill Only)** | **ON** | OFF | **`45/48` (`93.8%`)** | **`48/48` (`100%`)** | **`0.0272`** (`11.3×` ↓) | `1/38` (`code_01`) | **`19.06 tok/s`** | `4/5` | [`armB`](benchmarks/probes48_ktr4_lowbit_ar_armB_prefill_only.json) |
| **Arm C (Decode Only)** | OFF | **ON** | `39/48` (`81.2%`) | `47/48` (`97.9%`) | `0.2841` | `0/38` | `14.60 tok/s` | `2/5` | [`armC`](benchmarks/probes48_ktr4_lowbit_ar_armC_decode_only.json) |
| **Arm D (Full `KTR4`)** | **ON** | **ON** | **`47/48` (`97.9%`)** | **`48/48` (`100%`)** | **`0.0178`** (**`17.3×` ↓**) | **`0/38` (`0.0%`)** | **`15.22 tok/s`** | **`5/5`** | [`summary`](benchmarks/ktr4_4arm_ablation_summary.json) · [`armD`](benchmarks/probes48_ktr4_lowbit_ar_armD_both_on.json) |

### 3-2. Standard Quality Suite & Honest 1-Token AR WikiText-2 PPL

| Benchmark | `KTR3` Baseline | **`KTR4` v3.1 (`cap=128`)** | **`KTR4` v3.2 (`cap=256`)** | Notes & Raw Logs |
|---|---|---|---|---|
| **GSM8K** (`20q`, `seed=42`) | — | **`19/20`** auto (**`20/20`** math-exact; `14.3–17.2 tok/s`) | *(same)* | `#1` is OpenAI `test.jsonl`'s documented addition typo (`2280→2180`); [`std_eval`](benchmarks/ktr4_v31_std_eval_results.json) |
| **LiveCodeBench** (`6q`, public I/O exec) | — | `5/6` (`max=4096`) | **`6/6` (`100%`)** (`#4` PASS in `6,571 tok`) | 100% pass on all completed outputs; [`v32_diag`](benchmarks/ktr4_v32_aime_lcb_diag.json) |
| **AIME 2024** (`5q`) | — | `3/5` (`#1, #3, #5`) | **`4/5`** (`#2=113` PASS in `4,028 tok`, `13.49 tok/s`) | `#4` hit `12,288`-tok limit (`0` loops); **0 wrong answers across all 30 completed responses** |
| **WikiText-2 PPL** (`32×512`, `-b 1 -ub 1`) | `6.1610` ([log](benchmarks/ktr3_97g_wikitext2_ppl_64x512.log)) | — | **`4.4938 ± 0.1124`** (**`-27.1%`**) | Honest 1-tok AR decode-side Margin-Lock (Exact Prefill OFF); [`log`](benchmarks/ppl_ktr4_lowbit_wikitext2_32x512.log) |
| **WikiText-2 PPL** (Naktong `5×512`) | `13.7658` ([log](benchmarks/ppl_diag_slice125k.log)) | — | **`9.5439 ± 0.6732`** (**`-30.7%`**) | Pure decode-side recovery on hardest slice; [`log`](benchmarks/ppl_ktr4_lowbit_slice125k_5x512.log) |

<details>
<summary><b>Detailed Per-Task Tables, Verbatim Error Repairs, KTR2 Archive & Gate-1 Matrix (click to expand)</b></summary>

### Verbatim `KTR3` Error Repairs (`bench_ktr4_lowbit_ar_nvme_v3_fullpre.json`)
1. `err_math_02_deriv` (`d/dx [x^3 ln(x)]`): KTR3 `'3x^2 = 3x^2(ln(x) + 1).'` → **KTR4 `'1/x * x^3 = 3x^2 ln(x) + x^2 = x^2(3 ln(x) + 1).'`** (`18.70 tok/s`)
2. `err_code_04_sql` (`GROUP BY`): KTR3 `'1 ORDER BY...'` → **KTR4 `' customer_id; ```'`** (`23.64 tok/s`)
3. `err_sys_04_coalesce` (CUDA warp transaction): KTR3 `'128-byte...'` → **KTR4 `'32-byte/128-byte transactions...'`** (`12.88 tok/s`)
4. `err_naktong_history` (Korean War dates): KTR3 `'September 9–10, 1950'` → **KTR4 `'Fought September 1–16, 1950...'`** (`13.51 tok/s`)
5. `err_code_03_shfl` (CUDA warp shuffle): KTR3 `'ld`...'` → **KTR4 `'__shfl_down_sync()'`** (`13.94 tok/s` AR)

### 8-Task All-in-One Breakdown (`KTR3` + `DSpark Q8_0` + BF16 Vision + Grouped-Expert)

| Task | Kind | `1× DGX Spark` `pp` / `tg` (`accept`) | `6× V100 + 2× 3090` `pp` / `tg` (`accept`) | Verification |
|---|---|---:|---:|---|
| `Code_Python` | Text | `38.8` / **`32.78`** (`87.5%`) | `68.7` / **`52.60`** (`84.5%`) | Clean `merge_intervals` |
| `Sequence_Math` | Text | `54.1` / **`36.69`** (`96.2%`) | `78.9` / **`56.11`** (`96.2%`) | Exact 25 Fibonacci |
| `Long_Prefill_512` (`629 tok`) | Text | **`105.9`** / `22.36` (`75.0%`) | **`218.2`** / **`51.39`** (`75.0%`) | Exact |
| `EN_Tech` | Text (Auto-Bypass) | `41.3` / `16.82` (`37.5%` → AR) | `76.9` / **`29.74`** (`41.7%` → AR) | Exact 4 sentences |
| `JA_Science` | Text (Auto-Bypass) | `34.7` / `15.43` (`2/4` → AR) | `82.3` / **`30.21`** (`0/0` AR) | Exact Rayleigh |
| `JA_Chat` | Text (Auto-Bypass) | `34.1` / `13.81` (`0/0` AR) | `89.7` / **`30.43`** (`0/0` AR) | Natural Japanese |
| `Vision_Camera_Panel_JA` | **BF16 Vision** | **`62.0`** / **`18.98`** (`53.8%`) | **`197.4`** / **`29.69`** (`25.0%` → AR) | Exact OCR (`GATE B2`, `24.5 C`, etc.) |
| `Vision_Chart_JSON` | **BF16 Vision** | **`81.1`** / **`38.03`** (`100.0%`) | **`206.3`** / **`67.44`** (`100.0%`) | Exact `{"cpu":42,"gpu":88,"mem":65,"disk":31}` |

### Additional Hardware Configurations & Legacy `KTR2` Archive
- `6× V100 16GB + 2× 3090` (`KTR2` `106.79 GiB`, 8-GPU EP, Pure AR): **`35.54 tok/s`** mean / **`41.20 tok/s`** peak (`0.000 GB` SSD, PP=8: `26.24 tok/s`).
- `6× V100 16GB` (`96 GiB`, `KTR2` Hybrid `68 GiB`): `13.31 tok/s` mean / `14.76 tok/s` peak.
- `1× DGX Spark` (`KTR2` `106.79 GiB` Hybrid `98 GiB`): `18.84 tok/s` mean / `19.47 tok/s` peak (`probes48` `40/48`, Mean KL `0.3422`, [`probes48_trellis_gb10.json`](benchmarks/probes48_trellis_gb10.json)).
- Supported target scripts (untested on-site): `4× V100 32GB + 2× RTX 3090` (`176 GiB`), `4× V100 32GB` (`128 GiB`), `2× DGX Spark` (`256 GiB`), plus original NVIDIA `DGX-1` (`8× V100 16GB/32GB`, NVLink, `512 GB` RAM) / `DGX-2` / `DGX A100` (see [projected performance table](../docs/HOW_IT_FITS_AND_RUNS_EN.md#5-1-projected-performance-on-original-dgx-systems-dgx-1--dgx-2--dgx-a100)). Note: `run_server_ktr4_4xv100_32g_2x3090.sh` sets `LLAMA_UNIT_GPU_DISCRETE=1` automatically for PCIe zero-copy Exact-4bit DRAM caching on discrete multi-GPU rigs.

### Standalone Gate-1 Numerical Verification (vs CPU FP64)
- **KTR4 Controller**: `runtime/test_kisn_ktr4_ecc.cpp` **12/12 PASS** (`-Wall -Wextra -Werror`, default OFF).
- **Auto-Bypass**: `runtime/test_kisn_dspark_autobypass.cpp` **6/6 PASS**.
- **CUDA Kernels**: `rel_l2 = 1.04–1.05e-07` across `GB10 (sm_121a)`, `RTX 3090 (sm_86)`, and `V100 (sm_70)` (`0 B` spills; Grouped-Expert `1.35–1.97×`; 40L pipeline `2.51–2.67e-07`).
- **Offline 48-Probe Re-Verification**: `python3 benchmarks/eval_kl_top1_lossless_vs_trellis.py --compare benchmarks/probes48_lossless_ref.json benchmarks/probes48_ktr3_mit_97g_zerossd_gb10.json`

</details>

---

## 4. Quick Start

### 1. Single `1× NVIDIA DGX Spark` (`128 GB` UMA, `sm_121a`)
```bash
# Build & run 12/12 KTR4 + 6/6 Auto-Bypass + GB10 GPU Gate-1:
./install_ktr4_dgx_spark.sh --llama-src /path/to/llama-src

# Launch OpenAI-compatible server with KTR4 (Local NVMe Exact Overlay, Swap = 0 B):
LLAMA_KTR4_ECC=1 \
SERVER_BIN=./build-ktr4-gb10/llama/bin/llama-server \
LIB_DIR=./build-ktr4-gb10/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_97g \
EXACT_PACK_DIR=$HOME/ds41_1214_exact_pack \
H64_STUB_DIR=$HOME/ds41_1214_meta_h64_stub \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_dgx_spark.sh
```
*(Set `LLAMA_KTR4_ECC=0` for pure Zero-SSD `KTR3` at `19.95 tok/s`.)*

### 2. Standalone `V100×N + RTX 3090×N` PC (`sm_70;sm_86`)
```bash
./install_ktr4_v100_32g_3090.sh --llama-src /path/to/llama-src
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
SERVER_BIN=./build-ktr4-v100-3090/llama/bin/llama-server \
LIB_DIR=./build-ktr4-v100-3090/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_107g \
EXACT_PACK_DIR=$HOME/ds41_1214_exact_pack \
H64_STUB_DIR=$HOME/ds41_1214_meta_h64_stub \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_ktr4_4xv100_32g_2x3090.sh
```

### 3. Deterministic Encoding (`trellis-L00..39.bin`)
```bash
source .venv-gb10/bin/activate   # or .venv-ktr3/bin/activate
python3 encoder/ktr3_codec.py --gate1
CUDA_VISIBLE_DEVICES=0 python3 encoder/encode_ktr3_from_bitmap.py \
  --bitmap configs/bitmap_ktr3_97g_zerossd.json \
  --pack-dir /path/to/mxfp4_pack_dir \
  --out-dir $HOME/ds41_1214_ktr3_97g \
  --layers 0-39
```

<details>
<summary><b>Repository Layout & Binary Format (`KTR3`, v3) (click to expand)</b></summary>

- `install_ktr4_dgx_spark.sh` / `install_ktr4_v100_32g_3090.sh` — Current KTR4 installers (`legacy/` holds older KTR2/KTR3 scripts).
- `configs/` — MIT bitmaps (`bitmap_ktr3_97g_zerossd.json`, `bitmap_ktr3_107g_ep.json`), `ds41_1214.jinja`, `ds41_vocab_auto_lut.bin`.
- `cuda/` — `kisn_trellis_v3_l10.cuh`, `kisn_universal_automaton.cuh`, Gate-1 verifiers (`test_ktr3_gate1.cu`, `test_ktr3_grouped_gate1.cu`).
- `runtime/` — `kisn_ktr4_ecc.h`, `test_kisn_ktr4_ecc.cpp` (12/12), `kisn_trellis_v3_runtime.cuh`, `kisn_dspark_autobypass.h` (6/6).
- `encoder/` — `ktr3_codec.py`, `encode_ktr3_from_bitmap.py`.
- `scripts/` — `build_ktr4_gb10.py`, `run_server_dgx_spark.sh`, `run_server_ktr4_4xv100_32g_2x3090.sh`, benchmark harnesses.
- `benchmarks/` — All raw unedited JSON / PPL logs referenced above.
- **Binary Header (`KTR3`, 32,768 B)**: `magic = 0x4B545233`, `version = 3`, `n_experts = 384`, `hidden_dim = 5120`, `ffn_dim = 2304`, `block_neurons = 256`, `n_blocks = 9`, `fwht_in_size = 1024`, `fwht_mid_size = 256`, `expert_pin_flag[384]`, `block_modes[384][9]` (`10..30` = `1.00b..3.00b`), 256B-aligned Warp-SOA `[W1_b | W3_b | W2_b]`.

</details>

---

## Acknowledgments & License

Routing-frequency-guided per-expert rate allocation was inspired by [akakeishin's DS41-1214 routing analysis](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781); all routing counts ([`ds41_self_routing_counts_100k_mit.json`](benchmarks/ds41_self_routing_counts_100k_mit.json)) and bitmaps were independently measured under the **MIT License** ([`LICENSE`](LICENSE)). Code, configs, and logs only; no model weights are distributed.
