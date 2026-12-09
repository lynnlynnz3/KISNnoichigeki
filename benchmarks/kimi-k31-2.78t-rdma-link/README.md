# KISNnoichigeki v4/v5 — 2.78T Giant-Model 100GbE RoCEv2 Link (`Kimi-K3.1-Pro` 592.68 GB on a Single DGX Spark)

> **🚀 Version Pages:** **[V5 (B128/B512 Crossword + 仮hidden)](../../docs/versions/V5_2.78T_CROSSWORD_B512.md)** · **[V4 (`RDMA v4` + NVFP4)](../../docs/versions/V4_RDMA_2.78T_AND_GB10_NVFP4.md)** &nbsp;|&nbsp; **📄 Dedicated Technical Paper:** **[`paper/KISNnoichigeki_v4_2.78T_Paper.md`](../../paper/KISNnoichigeki_v4_2.78T_Paper.md)** ([LaTeX Source](../../paper/latex_v4/main.tex)) &nbsp;|&nbsp; **🔧 Detailed Code & Novelty Deep Dive (🇯🇵/🇺🇸):** **[`docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md`](../../docs/V4_2.78T_TECHNICAL_DEEP_DIVE.md)**
>
> **Running a 2.78-Trillion-Parameter MoE (`Kimi-K3.1-Pro`, `KLX-IQ1_S`, 592.68 GB) on a Single 117 GiB DGX Spark (GB10) with `Swap = 0 B`** via `O_DIRECT` + 88 GiB Prefaulted Tier-2 DRAM RoCEv2 Streaming (**`4.36–5.83 GB/s`**, `95.6%` wire hidden), Tier-1 GCLOCK + Prefill-Scan Resistance, Vertical Significant-Direction Hidden Shortcuts (**`-34%` to `-51%` MoE compute**, **`1.68–2.23 tok/s`** pure 2.78T), Edge-Seeded Parallel Crossword Verification (**`B128/B512`**, **`3.30 draft_tok/s` / `5.59 total_tok/s`**, sniper-catching planted `537→536` bugs at `margin = 10.96`), and RoCE-Side Compressed Preprocessor + 2.78T Oracle (**`6.70 tok/s`** overall = **`13.4×` vs Stage 1**, **`96.6 tok/s`** local).

---

## Executive Summary of Verified Milestones (`Swap = 0 B`)

| System / Milestone | Pure / Effective Speed | Quality & Fault-Injection Gate | Key Mechanism |
|---|---:|---|---|
| **Stage 1** (`RDMA v1`, Pure AR) | `0.50 tok/s` | `4/4` exact | Baseline 100GbE RDMA expert streaming (`Swap = 0 B`) |
| **Stage 2** (`RDMA v2`, DSpark `n=4`) | `0.75 tok/s` | `4/4` exact (`80.8%` acc) | Fixed `nvcc 13.2.51` PTX bug + `t_layer_inp = prefix_sum` |
| **`RDMA v4`** (`O_DIRECT` + 88 GiB Tier-2 + Pipeline) | `0.94 tok/s` (`4.36–6.8 GB/s`) | `2/2` exact | Eliminated `v3` buffered `kswapd` regression (`0.62 → 4.36 GB/s`, `7.0×`) |
| **`RDMA v4` + Tier-1 GCLOCK (`A`)** | **`1.06 tok/s`** | **`4/4` exact** | `R834` GCLOCK (`max_ref=4`) + Prefill-Scan Guard (`n>=16` `ref=0`) |
| **Vertical Hidden Shortcut `S0` (`mid_topk=8`)** | **`1.68 tok/s`** (`pp 3.10`) | **`5/5` PASS** (incl. `F00` `537→536`) | `-34.2%` MoE compute, `-37.6%` RDMA/tok, `Tier-1 hit 37.2%` |
| **Vertical Hidden Shortcut `S2` (`mid_topk=4`)** | **`2.23 tok/s`** (`pp 3.30`) | **`5/5` PASS** (incl. `F00` `537→536`) | `-51.4%` MoE compute, `-64.2%` RDMA/tok, `Tier-1 hit 49.8%` |
| **Edge-Seeded Crossword `B128/B512`** (`mid_topk=8` / `4`) | **`3.30–7.06 draft` / `5.59–8.77 total`** | **`4/4` PASS** (`CW00` poison `537→536`, JP `"思路"→"問題"`) | 1-pass parallel 2.78T logit verification (`94–100%` valid, `margin=9.5–10.96` bug catch) |
| **RoCE Preprocessor + 2.78T Oracle (`RDMA v4`)** | **`6.70 tok/s`** (`13.4×` S1) / **`96.6`** local | `4/4` routing, `29.3 KB` wire | `2.9×–5.7×` prompt compression + `thinking=false` pinpoint oracle |

---

## Reproducible Code Bundle (All Sanitized, Strictly Opt-In)

| File | Role |
|---|---|
| [`kimi_k31_rdma_server.cpp`](kimi_k31_rdma_server.cpp) | **100GbE RoCEv2 `v4` Expert Server**: `--o-direct` unaligned-safe bounce buffers, parallel 4 KiB startup prefault (`--dram-cache-gb 88`), `--admit-hits 2 --scan-batch-threshold 96`, `--pipeline` async chunked `RDMA_WRITE ∥ pread`, and `--self-test`. |
| [`rdma_exps_cuda.cu`](rdma_exps_cuda.cu) / [`rdma_exps_cuda.h`](rdma_exps_cuda.h) | **GB10 Tier-1 GPU Expert Cache**: intercepts `GGML_OP_MUL_MAT_ID` on placeholder `*_exps.weight`, batched RoCEv2 RDMA fetch, opt-in `R834` GCLOCK (`LLAMA_KIMI_RDMA_GCLOCK_MAX_REF=4`), and Prefill-Scan Resistance (`LLAMA_KIMI_RDMA_PREFILL_SCAN_TOKENS=16`). |
| [`apply_kimi_rdma_patch.py`](apply_kimi_rdma_patch.py) | Opt-in `llama.cpp` patcher for RDMA expert streaming + `kimi-k31.cpp` `t_layer_inp = prefix_sum` DSpark feature extraction. |
| [`apply_kimi_spec_predictors.py`](apply_kimi_spec_predictors.py) | Opt-in `R689` EOG-guarded Relaxed Acceptance (`LLAMA_SPEC_RELAX_TOPK`, `LLAMA_SPEC_RELAX_MARGIN`) + `R665/R714` DSpark Confidence Chain Gate (`LLAMA_DSPARK_MIN_P_CHAIN`). |
| [`apply_kimi_hidden_shortcut.py`](apply_kimi_hidden_shortcut.py) | Opt-in Vertical Provisional Hidden Shortcuts (`LLAMA_KIMI_SHORTCUT_START_LAYER`, `END_LAYER`, `MID_TOPK`, `SKIP_STRIDE`, `REUSE_ALPHA`) + `llama-graph.cpp` `n_expert_used_il` bound fix. |
| [`kimi_crossword_b128.cpp`](kimi_crossword_b128.cpp) | **2.78T Parallel Crossword Verification Kernel (`B128/B512`)**: links directly to `libllama.so`, evaluates all `P+D` tokens in one `llama_decode` pass, and emits UTF-8-safe per-cell margins & wrinkle patches. |
| [`bench_crossword_b128_kimi.py`](bench_crossword_b128_kimi.py) | Reproducible Edge Qwen4-driven `B128/B512` Crossword orchestrator & poison-wrinkle (`537→536`) benchmark harness. |
| [`bench_roce_preprocessor_kimi_oracle.py`](bench_roce_preprocessor_kimi_oracle.py) | Reproducible RoCE-side compressed preprocessor + 2.78T pinpoint oracle benchmark harness. |
| [`serve_kimi_v5_crossword_proxy.py`](serve_kimi_v5_crossword_proxy.py) | **V5 Live OpenAI-Compatible B512 Crossword Proxy**: wraps persistent `kimi_crossword_b128` (`mid_topk=4`, `-b 1024`, `8 s` SSE keep-alive, surgical full-document wrinkle repair, `0.3 s` edge fast-path). |
| [`serve_kimi_v4_oracle_proxy.py`](serve_kimi_v4_oracle_proxy.py) | V4 OpenAI-compatible Oracle proxy (`8 s` SSE keep-alive, Open WebUI utility fast-path, `ORACLE_MAX_TOKENS=52`, shared system KV prefix). |
| [`probe_kimi_real_x_svd.cpp`](probe_kimi_real_x_svd.cpp) / [`analyze_kimi_real_x_svd.py`](analyze_kimi_real_x_svd.py) | Reproducible real-input `RMSNorm(token_embd)` + `blk.1` router SVD neuron-extraction negative-ablation probe (`rank=128` energy `14.7%`, `recall=0.283`). |

---

## Quick Start

### 1. Storage Node: Build & Launch `RDMA v4` (`O_DIRECT` + 88 GiB Tier-2 DRAM)
```bash
g++ -O3 -std=c++17 -pthread -Wall -Wextra kimi_k31_rdma_server.cpp -libverbs -o kimi_k31_rdma_server_v4
./kimi_k31_rdma_server_v4 --self-test --dir /path/to/kimi-k31-gguf-shards
./kimi_k31_rdma_server_v4 \
  --dir /path/to/kimi-k31-gguf-shards \
  --port 19880 --dev mlx5_0 --gid 3 \
  --threads 24 --o-direct --sort-items \
  --dram-cache-gb 88 --admit-hits 2 --scan-batch-threshold 96 \
  --pipeline --pipeline-chunk-items 16
```

### 2. GB10 Node: Patch & Build `llama.cpp` (CUDA 13.0 Required for `SM_121a`)
```bash
cp rdma_exps_cuda.cu rdma_exps_cuda.h /path/to/llama.cpp/ggml/src/ggml-cuda/
python3 apply_kimi_rdma_patch.py --root /path/to/llama.cpp
python3 apply_kimi_spec_predictors.py --root /path/to/llama.cpp
python3 apply_kimi_hidden_shortcut.py --root /path/to/llama.cpp
cmake -S /path/to/llama.cpp -B build-kimi-rdma \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build-kimi-rdma --target llama-server -j 16
```

### 3. Run Pure 2.78T (`S0_mid_topk8`) or Parallel Crossword `B128/B512`
```bash
# Pure 2.78T Kimi + DSpark + GCLOCK + S0 vertical shortcut (5/5 verified, Swap = 0 B)
LLAMA_KIMI_RDMA_EXPS=/path/to/experts_manifest.tsv \
LLAMA_KIMI_RDMA_HOST=10.0.0.11 LLAMA_KIMI_RDMA_PORT=19880 \
LLAMA_KIMI_RDMA_CACHE_GB=40 LLAMA_KIMI_RDMA_GCLOCK_MAX_REF=4 \
LLAMA_KIMI_RDMA_PREFILL_SCAN_TOKENS=16 \
LLAMA_KIMI_SHORTCUT_START_LAYER=13 LLAMA_KIMI_SHORTCUT_END_LAYER=75 \
LLAMA_KIMI_SHORTCUT_MID_TOPK=8 \
./build-kimi-rdma/bin/llama-server -m /path/to/spine.gguf \
  --spec-type draft-dspark --model-draft /path/to/kimi-k31-pro-dspark-q8_0.gguf \
  --gpu-layers-draft 999 --spec-draft-n-max 4 \
  -ngl 999 --fit off -fa on -c 4096 -b 512 -ub 512 --jinja --no-warmup

# Edge-seeded 1-pass Parallel Crossword B128/B512 Verification
python3 bench_crossword_b128_kimi.py --mid-topk 8
```
