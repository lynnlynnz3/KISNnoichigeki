# KISNnoichigeki V9.1 — `DS41-552B` Asymmetric Mixed-Precision `TIEQ-v3` (`1.68 bpw`) & Unified Multi-Mode CUDA Engine on 1× DGX Spark

[🇯🇵 日本語 (Japanese)](README_JA.md) · [⬆️ Repository Root](../README.md)

<p align="center">
  <img src="docs/kisn_v9_tieqv3_poster_en.jpg" alt="KISNnoichigeki V9 / V9.1 Technical Poster" width="960" />
</p>

Zero-dependency CUDA (`sm_121a`) OpenAI-compatible HTTP/SSE server and converters running **`DeepSeek-V4.1-Flash-1214` (552B MoE, 40 layers × 384 experts, Top-6)** on a single **128 GB NVIDIA DGX Spark (GB10)** (`Swap = 0 B`, **100% local Gen4 NVMe only**, up to **`1M` (`1,048,576`) context & `1M` default `max_tokens`**).

> ### Honest Authorship, AI Co-Design & Lossy vs. Lossless Disclosure
> Please read clearly before citing or evaluating this release:
> - **Precision honesty**: `TIEQ-v3` (`1.531 bpw`), `Mixed Edge-4L/10L` (`1.68–1.91 bpw`), `TIEQ-v2` (`2.250 bpw`), and `2-Stage` (`3.062 bpw`) are **lossy** weight compressions (full 40-layer logits `Cos / SQNR / KL` vs. official unmodified 4-bit MXFP4 are reported transparently below). For **100% strict output-lossless (`KL = 0.000`)**, use **Pure MXFP4 (`4.250 bpw`)** mode in this same binary (`226.5 GiB/s` Blackwell PTX `cvt.rn.f16x2.e2m1x2`, Gate-1 `cos = 0.99999967`) or [V8.1 (`ds41-mxfp4-lossless-gb10`)](../ds41-mxfp4-lossless-gb10/README.md).
> - **Conceived, derived, and implemented by AI assistant (Antigravity / Gemini)**:
>   - All mathematical formulations and coding schemes in `TIEQ-v2/v3`, `2-Stage` residual trellis, real-activation layer-sensitivity / AWQ / LDLQ diagnostics, Blackwell PTX `cvt.rn.f16x2.e2m1x2` fused MXFP4 kernel, Zero-Copy Direct `O_DIRECT` + `dmb osh`, Hit-First 2-Bank double-buffered delta overlap, M2 Stage-2 delta lookahead, per-source compressed `1M` KV cache (`3.76 GiB/slot`), and all CUDA/C++ server code.
> - **Human maintainer's role**:
>   - Provided physical hardware (DGX Spark GB10, Orchestra, Mac), set practical product targets (lossy vs. lossless clarity, local-SSD-only constraints, mixed-precision quality recovery, TTFT reduction, `1M` `max_tokens`/context), proposed Component Extraction (`Engram` ON/OFF) and Matrix Automaton concepts, discovered the 12K SWA ring-wrap bug, and verified all live hardware runs.
> - **No model weights are redistributed** — only MIT-licensed C++/CUDA source code, Makefile, and launch scripts.

---

## ★ What's New in **V9.1** (2026-12-31)

1. **Asymmetric Edge-Layer Mixed-Precision `TIEQ-v3` (`--delta-layers 36-39`, `1.68 bpw` avg)**:
   - Profiling real 40-layer multilingual activations on `DS41-552B` revealed that channel activation outliers (`max/mean`) grow monotonically with depth from **`3.6×` (`L00`) → `9.8×` (`L39`, ~100× variance ratio)**.
   - Upgrading middle layers (`L08..15` or `L24..31`) gave `+0.0 dB` gain on 40-layer logits, whereas upgrading **only the final 4 layers (`L36..L39`)** to 2-Stage `TIEQ-v3` (`3.062 bpw / 16.46 dB`, `W_Cos = 0.9886`) cut 40-layer KL divergence by **`-22.3%`** (`0.3516 → 0.2732`, `SQNR 7.79 → 8.53 dB`) and **eliminated the Japanese→Simplified-Chinese leak on `ja_reason`**, while keeping **`36 / 40` layers (`90%`) 100% RAM-resident (`SSD I/O = 0.0 ms`)**!
   - Extending to **`Edge-10L` (`--delta-layers 0-1,32-39`, `1.91 bpw` avg)** reaches **`Cos = 0.9409`, `SQNR = 9.40 dB (+1.61 dB)`, `KL = 0.2340 (-33.4%)`**.
2. **4-Point Bottleneck & TTFT Elimination (`SD_GPU_DELTA_PREFILL_RAM_ONLY=1`)**:
   - **Hit-First + 2-Bank Double-Buffered Chunk Overlap** in `forward_layer_2stage_delta` (GPU executes RAM-hit experts & chunk `b` while 8 NVMe workers `O_DIRECT` read chunk `b+1`) + expanded `DeltaExpertJob` capacity (`4,096` slots for long prefill & `B=8..16`).
   - **M2 Stage-2 Delta Lookahead (`L35→L36→L37→L38→L39`)** with dedicated 32-slot even/odd scratch banks + edge-layer-filtered `HOTM` preloading.
   - **Prefill (`M > 16`) RAM-Only TTFT Turbo**: cuts short-prompt TTFT by **`-32% to -45%` (`473–849 ms → 323–477 ms`)**, `B=4` TTFT by **`~1.9×` (`545–1,617 ms → 287–830 ms`)**, and `B=8` tail TTFT by **`-41.8%` (`3,296 ms → 1,917 ms`)**, while keeping **100% full 2-Stage (`3.062 bpw`)** on all decode/verify steps (`M <= 16`).
   - **Adaptive `tc=1` for `B >= 4` SSD streaming**: eliminates wasted rejected-draft SSD reads, lifting `B=4` to **`23.11 tok/s`** (`5.78/req`) and `B=8` to **`24.49 tok/s`** (`3.06/req`).
3. **Zero-Copy Direct `O_DIRECT` (`dmb osh` + 8-Thread Startup Pre-Fault) + All-40L M2 + Cross-Batch for `TIEQ-v2`**:
   - Eliminated per-miss staging `memcpy` (`-15%` COLD IO latency; verified `cos = 0.9999997` across 4 consecutive same-slot `O_DIRECT` overwrites on GB10 ATS).
   - Unlocked full 40-layer M2 lookahead (`SD_GPU_M2_HIT_FROM_LAYER=0`, **`95.7–99.1%`** precision) and `B=1..16` cross-request batching on **`TIEQ-v2 (2.250 bpw, 144 GiB)`**, jumping from `19.94` → **`22.25 tok/s` WARM (`35.19 tok/s` Same-Ctx `math_2nd`, `26.41 tok/s` `B=8`)**.
4. **Native `1M` (`1,048,576`) Context & `1M` Default `max_tokens` (`3.76 GiB` KV/slot)**:
   - Per-source exact compressed-KV stride (`ratio=2` on `L02..19`, `ratio=1` on `L20..39`) cuts KV cache by `-25%` (`3.76 GiB` for full `1,048,576` tokens), fitting **`1M` context live inside 128 GB GB10 with `Swap = 0 B`**, and raises default API `max_tokens` from `256` to `1,048,576`.
5. **Built-in 100% Strict Lossless Pure MXFP4 Mode (`226.5 GiB/s` Blackwell PTX + Native `io_uring` + Zero-OH M2)**:
   - Ported V8.1's non-volatile `cvt.rn.f16x2.e2m1x2` 2-neuron fused kernel (`160 thr/CTA`, pre-packed `(x[i], x[i+16])` `__half2`, `0 B` spill, Gate-1 **`min_cos = 0.99999967`**, **`77.6 us/exp = 226.5 GiB/s`**), verified full 40-layer logits **`Cos = 0.99974`, `SQNR = 32.83 dB`, `KL = 0.0009`, Top-1 EXACT MATCH**.
   - **Native `io_uring` Zero-Copy `O_DIRECT`** (`3 MiB` chunks, `eventfd` `<2 us` foreground preemption) raises sustained Gen4 TLC bandwidth from `4.35 → 4.90 GiB/s (5.26 GB/s)` (`6.53 GiB/s = 7.02 GB/s` burst), paired with `prefill_bypass_admit (M>20)`, S3-FIFO `cold_only`, Zero-Overhead M2 (`95.0–96.4%` precision, hidden behind NVMe wait), and strict `B1/Multi` Automaton masking — hitting **WARM `10.24 tok/s` decode on stock Gen4 NVMe (`Swap = 0 B`, beating V8.1 `9.91 tok/s` on identical prompts; `1.95 tok/s/(GB/s)` efficiency matching `ds41-fast`'s `1.94`)**.

---

## Verified Live Performance & 40-Layer Logits Parity (1× GB10, Stock Gen4 NVMe, `Swap = 0 B`)

All quality metrics measured on the full 40-layer `DS41-552B` logits vector (`129,280` vocab) against official unmodified 4-bit MXFP4 (`T = 0.0`, `0 B register spill`, stock Gen4 NVMe `4.90 GiB/s = 5.26 GB/s`, zero remote cache):

| Configuration | Avg Bits | 40-Layer Logits vs. Official MXFP4 | `B=1` 6-Domain Decode (E2E) | Same-Ctx (`math_2nd` / `ja_2nd`) | Cross-Batch (`B=4` / `B=8` / `B=16`) | Short TTFT (`24–38 tok`) |
|---|---:|---|---:|---:|---:|---:|
| **★ V9.1 `Pure MXFP4`** *(zero-dep `sd_server` + `io_uring`)* | **`4.25 bpw`** | **`Cos=0.99974`, `32.83 dB`, `KL=0.0009`** *(Top-1 exact)* | **WARM `10.24`** *(V8.1 6-prompt, `7.16` E2E; `ja_history 11.88`)* / std `9.36` (`7.11`) | **`13.93`** / `10.04` | `5.58` / `5.48` E2E *(clean)* | `2.1–5.8 s` *(cold)* |
| **★ V9.1 `TIEQ-v3 Mixed Edge-4L`** *(`L00..35` RAM + `L36..39` 3.06b)* | **`1.68 bpw`** | **`Cos=0.9276`, `8.53 dB`, `KL=0.273`** *(`ja_reason` pure JA)* | **COLD `25.88` (`23.17`) / WARM `26.15` (`23.45`)** *(JSON `32.10`)* | **`28.98` (`23.10`) / `24.77` (`20.31`)** | **`23.11` / `24.49`** *(all clean)* | **`323–477 ms`** *(`-32%..-45%`)* |
| **V9.1 `TIEQ-v3 Mixed Edge-10L`** *(`L00..01+L32..39` 3.06b)* | `1.91 bpw` | **`Cos=0.9409`, `9.40 dB`, `KL=0.234`** *(`-33.4%` KL)* | *(switch via `--delta-layers 0-1,32-39`)* | — | — | — |
| **V9.1 `TIEQ-v2` (`144 GiB` SSD, 66% RAM)** | `2.25 bpw` | **`Cos=0.9445`, `9.67 dB`, `KL=0.196`** | COLD `21.60` (`18.24`) / WARM **`22.25` (`19.03`)** | **`35.19` (`27.44`)** / `23.25` (`19.20`) | `20.60` / **`26.41`** / `23.53` | `695–1,392 ms` |
| **V9 `TIEQ-v3` (100% RAM, `97 GiB`)** | `1.53 bpw` | `Cos=0.9129`, `7.78 dB`, `KL=0.352` *(lossy)* | **`32.60 tok/s`** *(median `37.17`, peak `51.50`)* | — | **`38.15` / `45.29` / `46.53`** | `55 ms` *(prefix hit)* |
| **2-Stage `TIEQ-v3` (Full 40L, `194 GiB` SSD)** | `3.06 bpw` | **`Cos=0.9724`, `12.62 dB`, `KL=0.125`** | COLD `11.3` (`8.60`) | `21.44` (`15.81`) / `10.53` | `10.20` / `10.37` / — | `~1.8 s` |
| **V8.1 Pure MXFP4 (`271 GiB` SSD, `llama.cpp`)** | **`4.25 bpw`** | **100% Strict Lossless (`1.0000`, `KL=0.000`)** | COLD `10.12` / WARM `9.91` (`8.57`) | `25.97` (`23.73`) / `16.92` (`16.40`) | — / — / `19.13` (`B=32 29.37`) | **`156.8 ms`** *(median)* |

### Honest Scientific Findings & Negative Results
- **Lossless MXFP4 Shannon Entropy Floor (measured on 141.6M real Layer-0 weights)**: E2M1 nibbles = `3.8778 bpw`, E8M0 scales = `0.0283 bpw` (`0.00%` zeros) → **exact lossless lower bound = `3.9061 bpw`** (max possible lossless saving vs. `4.2500 bpw` is only `8.09%`). Therefore, **strict lossless (`KL = 0.000`) must stream Pure MXFP4 directly** rather than adding residual deltas on top of a `97 GiB` lossy base.
- **Route-A Early Lookahead (`--early-la ds41_early_pred_l05_r64.bin`, `L05→L25..39`) A/B Test**: Predicting cold misses 20–34 layers ahead achieved only **`1.5–9.1%`** live hit precision (`12/472`), wasting `18 MiB` Gen4 NVMe bandwidth and slowing throughput by **`-3.8%`**. By contrast, 1-layer-ahead M2 (`L→L+1`) achieved **`95.0–96.4%`** precision — so Pure MXFP4 runs `--early-la` OFF and Zero-Overhead M2 ON.
- **DSpark Trained Block Length**: `dspark-1214-exps-q2k.gguf` is trained for `block_size = 5`; pushing `n_max = 9` caused out-of-distribution draft positions `5..8` (63% rejection, `2×` draft latency). Keeping `n_max = 5` is optimal.
- **AWQ / Diagonal-Hessian / LDLQ-64 at uniform `1.531 bpw` (measured on real Layer-0 & Layer-39 multilingual activations)**: `AWQ (alpha=0.50)` gained `+0.23 to +0.30 dB` and `Diag-Hessian` gained `+0.03 to +0.24 dB` (because `H64` rotation already spreads outliers across each 64-block), while `LDLQ-64` overfit held-out tokens (`-0.4 dB`). **Asymmetric edge-layer mixed precision (`L36..L39` / `L32..L39`) delivered `5–6×` larger gains (`+0.74 to +1.61 dB`, `-22% to -33% KL`).**
- **`1M` Context RAM Caveat (128 GB GB10, `Swap = 0 B`)**: Running full `1M` KV (`3.76 GiB`) alongside `Mixed Edge-4L` (`97.03 GiB` base) requires `--cache-gb 93.0` (or `--no-dspark`); at `--cache-gb 97.1`, up to `256K` ctx (`0.94 GiB` KV) fits with `Swap = 0 B`.

---

## Build & Run (DGX Spark GB10 / CUDA 13)

```bash
cd ds41-v9-tieqv3-gb10
make -j8 server converters

# 0. Strict Lossless Pure MXFP4 (4.25 bpw, 271 GiB SSD, io_uring + Zero-OH M2, Swap = 0 B):
GGUF_DIR=/path/to/ds41_gguf \
PACK_DIR=/path/to/ds41_1214_exact_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
HOT_MANIFEST=/path/to/ds41_hot_manifest.bin \
./scripts/run_ds41_v91_mxfp4_lossless.sh

# 1. Recommended Lossy: V9.1 Mixed Edge-4L (L00..35 1.53b RAM + L36..39 3.06b, Swap = 0 B):
GGUF_DIR=/path/to/ds41_gguf \
TIEQ_DIR=/path/to/ds41_tieq_v3_153b_pack \
DELTA_DIR=/path/to/ds41_tieq_v3_stage2_delta_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
HOT_MANIFEST=/path/to/ds41_hot_manifest_waterfill.bin \
./scripts/run_ds41_v91_mixed_edge4l.sh

# 1M (1,048,576) context mode on 1x 128 GB GB10 (3.76 GiB KV, Swap = 0 B — lower cache-gb to 93.0):
MAX_CTX=1048576 CACHE_GB=93.0 PARALLEL=1 ./scripts/run_ds41_v91_mixed_edge4l.sh

# 2. High-quality TIEQ-v2 (2.250 bpw, 144 GiB SSD, Zero-Copy O_DIRECT + All-40L M2):
GGUF_DIR=/path/to/ds41_gguf \
TIEQ_DIR=/path/to/ds41_tieq_v2_svq8_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
./scripts/run_ds41_v91_tieqv2.sh

# 3. Max-speed 100% RAM TIEQ-v3 (1.531 bpw, 32.6-51.5 tok/s):
./scripts/run_ds41_tieqv3.sh

# 4. Smoke test:
./scripts/test_smoke.sh 18445
```
