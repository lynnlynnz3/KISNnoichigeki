# KISNnoichigeki V9 — `DS41-552B` `TIEQ-v3` (`1.531 bpw`) 100% RAM-Resident on 1× DGX Spark

[🇯🇵 日本語 (Japanese)](README_JA.md) · [⬆️ Repository Root](../README.md)

<p align="center">
  <img src="docs/kisn_v9_tieqv3_poster_en.jpg" alt="KISNnoichigeki V9 TIEQ-v3 Technical Poster" width="960" />
</p>

Zero-dependency CUDA (`sm_121a`) OpenAI-compatible HTTP/SSE server and converter running **`DeepSeek-V4.1-Flash-1214` (552B MoE, 40 layers × 384 experts, Top-6)** **100% RAM-resident (`15,360 / 15,360` experts = `97.03 GiB`, `Swap = 0 B`, `SSD I/O = 0.0 ms`)** on a single 128 GB NVIDIA DGX Spark (GB10).

> ### Honest Authorship & AI Co-Design Disclosure
> Please read this clearly before citing or evaluating this release:
> - **Conceived, derived, and implemented by AI assistant (Antigravity / Gemini)**:
>   - All mathematical formulations and coding schemes in `TIEQ-v2/v3` (Walsh–Hadamard `H64` rotation, Parseval zero-inverse-FWHT inner products, 8D sign-magnitude spherical VQ, `L=10` sign-folded shift-register trellis, 31-bit `__funnelshift_r` parallel warp decoding, GPU warp-Viterbi encoder).
>   - The scheduling/bandwidth optimizations (`M2` next-layer attention lookahead, `p_min = 0.60` confidence-gated speculative omission, `B = 4..16` cross-request batching, and all CUDA kernels/server code).
> - **Human maintainer's role**:
>   - Provided physical hardware (DGX Spark GB10, Orchestra, Mac), set practical system goals (1.5 bpw single-node residency, multi-request batching, energy efficiency), proposed the **Component Extraction** ablation (`Engram` ON/OFF) and **Matrix Automaton** concept, discovered the 12K long-context SWA ring-wrap bug via live document summarization tests, and independently verified all physical hardware runs.
> - **No model weights are redistributed** in this repository. Only MIT-licensed C++/CUDA source code, build files, and scripts are included.

---

## Verified Live Performance on 1× NVIDIA DGX Spark (GB10, 128 GB UMA, `Swap = 0 B`)

All measurements taken at `T = 0.0`, `25–44 W` stock cooling (`52–58°C`), **0 B stack / 0 B register spill** on all CUDA kernels:

| Configuration | Residency | Throughput | Notes |
|---|---:|---:|---|
| `TIEQ-v2` (`2.250 bpw`, `144 GiB`, `96 GiB` cap) | 67.3% | `19.94 tok/s` (`B=1`) | Peak `29.19 tok/s`, SSD offload active |
| **`TIEQ-v3` (`1.531 bpw`, `97.03 GiB`, `64 GiB` cap)** | 66.0% | **`21.70 tok/s`** (`B=1`) | Beats 96 GiB `TIEQ-v2` with 32 GiB less RAM |
| **`TIEQ-v3` (`1.531 bpw`, `p_min = 0.60`, `B=1`)** | **100.0%** | **`32.60 tok/s`** (6-genre agg) | Median **`37.17`**, JSON/structured peak **`51.50 tok/s`**, `io = 0.0 ms` |
| **`TIEQ-v3` (`1.531 bpw`, `B=4` cross-batch, DSpark)** | **100.0%** | **`38.15 tok/s`** (`9.54/req`) | Exact 200-char greedy prefix parity vs `B=1` |
| **`TIEQ-v3` (`1.531 bpw`, `B=8` cross-batch, `--no-dspark`)** | **100.0%** | **`45.29 tok/s`** (`5.66/req`) | `+10.7%` faster than serial per-slot DSpark at `B=8` |
| **`TIEQ-v3` (`1.531 bpw`, `B=16` cross-batch, `--no-dspark`)** | **100.0%** | **`46.53 tok/s`** (`2.91/req`) | All 16 streams clean, `Swap = 0 B`, `2.2 GiB` free |
| **`TIEQ-v3` 12.4K-token full document summary** | **100.0%** | **`150 tok/s` prefill / `30–32 tok/s` decode** | Fixed SWA raw-KV ring-wrap (`M > 128` direct FP16 read); `55 ms` on prefix hit |

### Key Technical Highlights
1. **`TIEQ-v3` (`1.531 bpw`, `L=10`, `2.0 KiB` FP16 LUT, 100% calibration-free)**:
   - Compresses official 4-bit MXFP4 (`271 GiB`) → **`97.03 GiB`** (`-64.2%`) in `17.9 min` via GPU warp-Viterbi (`SQNR = 8.28 dB`, `Cos = 0.9615` on real 552B FFN weights; Gate-1 fused kernel `cos = 0.999999871`).
   - Input-side `FWHT-64` eliminates per-weight inverse transforms (`⟨w H_64, x H_64⟩ = ⟨w, x⟩`); 31-bit `__funnelshift_r` decodes 8 consecutive 10-bit trellis windows per lane in parallel.
2. **Confidence-Gated Speculative Omission (`--draft-p-min 0.60`)**:
   - Cuts rejected-draft unique-expert DRAM reads by `-41%`, lifting `B=1` from `25.79 → 32.60 tok/s` (`+26.4%`) with identical target distribution.
3. **True Cross-Request Batching (`--parallel 1..16`)**:
   - Amortizes dense trunk (`5.70 GiB`), Shared Expert, `TIEQ-v3` MoE, and LM Head (`1.3 GiB`) once across all active slots while isolating per-slot KV and `Engram` N-gram histories.
4. **Long-Context SWA Raw-KV Ring-Wrap Fix**:
   - Eliminates ring overwrite during long prefill chunks (`M > 128`) with only `1 MiB` scratch (`d_kv_f16_`) and `0 B` register spill, restoring clean `12K–16K` summarization.
5. **Honest Negative Results Also Verified**:
   - Early Layer-5→L25..39 Rank-64 prefetch (`64.8%` precision) slowed `64 GiB`-capped `TIEQ-v3` by `-1.8%` due to NVMe contention against `97.8%`-hit M2.
   - Testing KVBits `Im(W_O D_V)` subspace overlap on `Qwen4-35B-A3B` showed the MoE Router is **actively anti-aligned / complementary** (`0.53–0.61×` of random across 10 layers, `0.31×` at L23) while the Shared Expert overlaps **`2.11×`** at `k=64` (up to `3.43×` at L19) — revealing that training actively partitions the residual stream into complementary Attention/Shared-FFN vs. Router subspaces rather than direct Attention→Router overlap (`r90 = 996/2048`).

---

## Build & Run (DGX Spark GB10 / CUDA 13)

```bash
cd ds41-v9-tieqv3-gb10
make -j8 build/sd_server build/convert_mxfp4_to_tieqv3

# Start OpenAI-compatible server (:18445)
GGUF_DIR=/path/to/ds41_gguf \
TIEQ_DIR=/path/to/ds41_tieq_v3_153b_pack \
DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \
./scripts/run_ds41_tieqv3.sh

# Smoke test
./scripts/test_smoke.sh 18445
```

- Connect Open WebUI to `http://<GB10-IP>:18445/v1` (any dummy API key).
- For `B=8..16` multi-user throughput: `PARALLEL=8 ./scripts/run_ds41_tieqv3.sh --no-dspark`.
- For all flags: `./build/sd_server --help`.
