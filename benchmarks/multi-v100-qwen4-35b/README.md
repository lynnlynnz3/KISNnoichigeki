# Multi-V100 (Volta `SM_70`, 16 GB / 32 GB) — Qwen4-35B-A3B Turnkey Package

**[🇯🇵 日本語専用ガイド (Multi-V100 ユーザー向け詳細ページ)](README_JA.md)**

**High-Throughput Quiet Serving on Recycled Tesla V100 GPUs (PCIe Gen3 x4 Friendly — Zero NVLink/TP Required): `105.7 tok/s` `B=1` on 2× V100, `304.5 tok/s` 1-User 3-Replica Tree-SoT on 6× V100, `747.6 tok/s` `C=128` on 7× V100**

*中古・研究室の複数枚 **Tesla V100（16 GB / 32 GB, Volta `SM_70`）** で **Qwen4-35B-A3B** を静音・爆速運用するための完全ビルド＆Data-Parallel 起動パッケージです。Tensor Parallelism（AllReduce 渋滞）を使わず、Volta Tensor Core（`mmf.cu` + `fattn-mma-f16` + CUDA Graph）＋ `MXFP4_MOE` ＋ 複数レプリカ並列で HBM2 900 GB/s/枚を引き出します。*

---

## Why Multi-V100 Still Shines for Sparse MoE

1. **Massive HBM2 Bandwidth per Dollar**: Each V100 delivers **900 GB/s HBM2** (`1,800 GB/s` per 2× V100 pair, `6,300 GB/s` across 7× V100) — **3.3× to 23×** the bandwidth of desktop LPDDR5X UMA machines.
2. **Volta Tensor Core MoE Kernels (`mmf.cu`) + CUDA Graphs**: Upstream `llama.cpp` compiled natively for `SM_70` runs FP16/MXFP4 MoE and FlashAttention cleanly inside CUDA Graphs (`graph reallocs = 0`).
3. **Critical Hybrid-Layer Fix (`4.39×` Speedup, `R852b/c`)**: Always pass **`-ctxcp 0 -cram 0 --no-cache-idle-slots -bs`** for `qwen4exp` (31 Gated DeltaNet recurrent layers) to eliminate 19.1 GB D2H checkpoint thrashing.
4. **Why `2× V100` MXFP4 Beats `7× V100` FP16**: Quantizing to `MXFP4_MOE` shrinks GPU weights from `77.5 GiB` → **`19.5 GiB`** (`23.0 GiB` total VRAM incl. `MTP-Q8` + `-np 8 -c 32768`), fitting inside **2× V100-16GB** (only 1 PCIe hop!) or **1× V100-32GB** (0 PCIe hops!). On 6× V100-16GB, you can run **3 independent Data-Parallel replicas** sharing one read-only `mmap` CPU PLE table (`20.7 GiB` total host RAM!).

---

## Verified Multi-V100 Results (Quiet V100-SXM2-16GB, Zero RTX 3090s, 35–42 °C)

| Setup | V100-16GB Cards | Quality (`391`/`水`) | `B=1` Single-Stream | 1-User `kisn-parallel-sot` | `C=128` Batch |
|---|---:|:---:|---:|---:|---:|
| FP16 Pure AR (`R855`/`R856`) | 7 | PASS | 59.4–61.4 tok/s | — | 688.2 tok/s (`R852c`) |
| FP16 + MTP `n_max=3` (`R855`) | 7 | PASS | 77.21 tok/s (`80.3` EN) | 124.8–141.6 tok/s | — |
| `MXFP4_MOE` Pure AR (`R857`) | **2 (`0,1`)** | PASS | **90.67 tok/s** | — | — |
| **🏆 `MXFP4_MOE` + MTP-Q8 `n=3` (`R857`)** | **2 (`0,1`)** | **PASS** | **105.70 tok/s** (**110.2** Code) | — | — |
| **🏆 3-Replica DP (`3 × 2× V100`, `v2.3`)** | **6 (`0,1;2,3;5,7`)** | **PASS** | **100.7–105.7 tok/s** | **272.4–304.5 tok/s** (`348.4` par; `5,043 tok / 16.8s`) | — |
| **🏆 `MXFP4_MOE` `C=128` (`R857`)** | **7** | **PASS** | — | — | **747.6 tok/s** |

### Sizing Guide: 16 GB V100 vs. 32 GB V100
- **2× V100-16GB**: 1× `MXFP4_MOE + MTP-Q8` replica (`10.9 + 12.7 GiB` VRAM) → **`105.7 tok/s` `B=1`**
- **6× V100-16GB**: **3× Data-Parallel replicas** (`0,1;2,3;5,7`, `10.9–12.7 GiB/card`, only `6.8 GiB` active host RAM via shared `mmap`!) → **`304.5 tok/s` 1-user Parallel-SoT**
- **4× V100-32GB**: **`23.0 GiB` fits inside ONE single 32 GB V100** (~9 GiB free/card, **0 PCIe hops!**) → run **4 independent replicas** (`REPLICA_GPU_GROUPS="0;1;2;3"`)!

---

## Quick Start: Build, Quantize & Launch 3-Replica DP Cluster

### 1. Build Volta `SM_70` `llama-server` & `llama-quantize`
```bash
WORKDIR=$PWD/v100-qwen4-work bash build_v100_sm70.sh
```

### 2. Quantize F16 -> `MXFP4_MOE` (and `Q8_0` MTP Draft)
```bash
BIN_DIR=$PWD/v100-qwen4-work/build-sm70/bin
LD_LIBRARY_PATH=$BIN_DIR $BIN_DIR/llama-quantize \
  /path/to/Qwen4-35B-A3B-F16.gguf /path/to/Qwen4-35B-A3B-MXFP4_MOE.gguf MXFP4_MOE $(nproc)
LD_LIBRARY_PATH=$BIN_DIR $BIN_DIR/llama-quantize \
  /path/to/mtp-Qwen4-35B-A3B-F16.gguf /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf Q8_0 $(nproc)
```

### 3. Launch Multi-Replica Data-Parallel Cluster (`:18325`)
```bash
# Example A: 6x V100-16GB -> 3 replicas (pairs 0,1 / 2,3 / 5,7)
MODEL=/path/to/Qwen4-35B-A3B-MXFP4_MOE.gguf \
MTP_MODEL=/path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
BIN_DIR=$PWD/v100-qwen4-work/build-sm70/bin \
REPLICA_GPU_GROUPS="0,1;2,3;5,7" \
LB_PORT=18325 \
  bash serve_v100_3replica_dp.sh

# Example B: 4x V100-32GB -> 4 zero-hop replicas (1 GPU per replica!)
# REPLICA_GPU_GROUPS="0;1;2;3" bash serve_v100_3replica_dp.sh
```

### 4. Verify Health & Benchmark
```bash
curl -s http://127.0.0.1:18325/kisn/dp_status
python3 run_v100_bench.py --base-url http://127.0.0.1:18325 --concurrency 16
```
To unlock **272–304+ tok/s 1-user Parallel Tree-SoT**, point [`patches/multimodel/kisn_multimodel_router.py`](../../patches/multimodel/kisn_multimodel_router.py) at `http://127.0.0.1:18325` and select `kisn-parallel-sot` in Open WebUI or [`scripts/kisn_visualizer.py`](../../scripts/kisn_visualizer.py).

---

## Package Files
- [`build_v100_sm70.sh`](build_v100_sm70.sh) — Native Volta `SM_70` `llama.cpp` builder
- [`serve_v100_3replica_dp.sh`](serve_v100_3replica_dp.sh) — Turnkey multi-replica launcher + Least-Inflight load balancer
- [`run_v100_bench.py`](run_v100_bench.py) — Quality-gated `B=1` & batch benchmark client

## See Also
- **[`../gb10-qwen4-35b/README.md`](../gb10-qwen4-35b/README.md)** — Single-GB10 / DGX Spark Turnkey Package (`100.1 tok/s` `B=1`, `421.7 tok/s` `C=32`)
- **[`../../docs/CORE_TECHNOLOGY.md`](../../docs/CORE_TECHNOLOGY.md)** — Original KISNnoichigeki core technologies vs. upstream foundations
- **[`../../docs/CASE_STUDIES_AND_BENCHMARKS.md`](../../docs/CASE_STUDIES_AND_BENCHMARKS.md)** — All 6 hardware case studies
