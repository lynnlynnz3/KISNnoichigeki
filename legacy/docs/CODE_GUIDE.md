# KISNnoichigeki Codebase Reading Guide / コードベース案内

This guide is written so that any engineer or student opening **KISNnoichigeki** for the first time can trace **where execution starts, what each file owns, what data flows between components, and how correctness is verified before benchmarking**.

> *このガイドは、初めてこのリポジトリを読む方が「どの順番で読めばよいか・各ファイルの責務とデータ構造・正しさの検証手順」を迷わず追えるようにまとめた案内です。*

---

## 1. Recommended Reading Order / おすすめの読む順番

1. **[`README.md`](../README.md) & [`docs/KISNnoichigeki_Poster.png`](KISNnoichigeki_Poster.png)** — High-level motivation (maximizing existing hardware), 4-stage pipeline, and verified benchmark numbers.
2. **[`scripts/serve_gb10_webui.sh`](../scripts/serve_gb10_webui.sh) & [`scripts/serve_multigpu_webui.sh`](../scripts/serve_multigpu_webui.sh)** — The exact runtime entrypoints and every environment knob with units and safety invariants.
3. **[`scripts/kisn_webui_proxy.py`](../scripts/kisn_webui_proxy.py)** — Smallest self-contained Python file (160 lines): Open WebUI tool-stripping and SSE streaming proxy.
4. **Single-Node UMA Streaming (`patches/gb10/`)** — Read in chronological build/optimization order:
   1. `apply_unit_gpu_r822.py` + `unit-gpu-r822.cuh` — Registers `GGML_OP_UNIT_MOE` in `ggml`/`llama.cpp` (base hook).
   2. `convert_official_r819.py` + `build_mxfp4_pack_r819.py` + `build_sketches_r823.py` — Offline GGUF, unit-pack, and rank-128 SVD sketch builders.
   3. `apply_engram_direct_r841.py` — `O_DIRECT + io_uring` parallel loader for the 64.5 GB Engram table.
   4. `apply_overlap_shexp_r842.py` — 2-phase split (`UNIT_MOE_BEGIN` → `ffn_shexp` → `UNIT_MOE_END`).
   5. `apply_segment_graph_r843.py` — Segmented CUDA Graph capture/replay between `UNIT_MOE` boundaries.
   6. `requant_mix_r843.py` — Sensitivity-aware Q4_K / Q8_0 mixed-precision GGUF converter.
   7. `repack_down_mxfp4_r844.py` + `test_down_mxfp4_r844.cu` — 8,192 B (4 KB × 2) page-aligned MXFP4-down repacker and exact CUDA unit test.
   8. `apply_r845_wdemand.py` + `unit_gpu_r845.cu` — Router-weight-proportional `M_demand`, `__dp4a` sketch projection, and zero-copy DMA runtime (`scripts/build_gb10_r845.sh` automates steps 1, 3, 4, 5, 8).
5. **Discrete-GPU 3-Tier NVMe Streaming (`patches/v2_discrete/` — KISNnoichigeki v2 / `R851c`)**:
   1. `build_fp8down_12k_pack_r851.py` — Builds 12,288 B (4 KB × 3 page-aligned) lossless FP8-down packs from official safetensors with built-in layer-0 exactness verification (`max_gate = max_up = max_down = 0.0`, `lossy = 0`).
   2. `test_unit_gpu_v2_r851.cu` — Standalone 3-in-1 CUDA unit test for Ampere (`SM_86`): exact 256-entry FP8 E4M3 LUT (`0` mismatches), mixed Tier-1 VRAM (10,576 B) + Tier-2 Mapped DRAM (12,288 B) GEMV (`rel_l2 = 3.85e-7`), and `int4` symmetric SVD `__vsub4 + __dp4a` (`rel_l2 = 2.70e-7`).
   3. `unit_gpu_r851.cu` — Drop-in replacement for `ggml/src/ggml-cuda/unit-gpu-r822.cu` on discrete GPUs (1×/2× RTX 3090, A100, H100): disjoint static-core + dynamic GCLOCK Tier-1 VRAM (`UG_SLOT_VRAM_BIT`), zero-copy demotion to Tier-2 prefaulted `cudaHostRegisterMapped` DRAM, SM_86 shared-memory FP8 LUT, `int4` SVD sketches, and a persistent multi-ring `io_uring` worker pool.
   4. `run_quality_r851.py` — Deterministic 12-question quality gate & throughput harness (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, single or multi-GPU `-sm layer`).
6. **Heterogeneous Multi-GPU + DRAM (`patches/multi_gpu/`)**:
   1. `apply_cold_cache_r777.py` — VRAM cold-weight LRU cache for pinned host-DRAM experts (`GGML_CUDA_HOST_COLD_CACHE_MB`).
   2. `apply_unit_moe_r817.py` + `unit_moe_r817.cuh` — Hooks `ggml_cuda_unit_moe_mul_mat_id` into `ggml-cuda.cu` (automatically installs `unit_moe_r850.cu`).
   3. `gen_hot_inv_r817.py` & `gen_cold_inv_r850.py` — Build `[n_layer, 512]` inverse expert maps for VRAM hot experts and DRAM cold experts.
   4. `test_unit_moe_int4_r850.cu` — Standalone CPU-vs-GPU unit test (`rel_l2 = 2.336e-7`) for the `int4` symmetric SVD sketch (`__vsub4 + __dp4a`).
   5. `unit_moe_r850.cu` — Full multi-GPU VRAM + DRAM cold unit-MoE CUDA engine.
   6. `dual/` (`dual_skip_pad.cpp`, `dual_multi.cpp`, `adapter.cu`, `baseline.inc`, `first_use.hpp`, `pinned.hpp`) — Dual primary-GPU concurrent scheduling preload library (`dual_skip_pad.so`).
6. **Speculative Distillation (`scripts/dspark_*.py`, `dspark_dump_r768.cpp`)** — Complete DSpark parallel block drafter suite: teacher hidden-state/logit dumper (`dspark_dump_r768.cpp`), PyTorch differentiable model (`dspark_torch_r768.py`), dataset loader (`dspark_data_r768.py`), evaluator (`dspark_eval_r768.py`), official MTP exporter (`deepseek41_dspark_export_official_r830.py`), and end-to-end distillation driver (`dspark_distill_r849.py`).

---

## 2. Plain-Language Glossary / 用語ミニ辞典

| Term | Plain Explanation |
|---|---|
| **Unit (FFN Neuron)** | One intermediate channel $u \in \{0,\dots,2303\}$ of a routed expert, bundling its `gate` row, `up` row, and `down` column into one self-contained 8,192 B record. |
| **SVD Sketch** | A compact low-rank approximation (rank 32 or 64, precomputed offline with no model retraining) used on GPU to predict which FFN units will have the largest `|SiLU(gate) * up|` magnitude for the current token. |
| **GCLOCK Arena** | An `mlock`'d 2 MB-hugepage host memory pool (`72 GiB` on GB10) directly readable by the GPU over UMA, managed with a generalized CLOCK eviction policy (`ref_max=4`). Core high-frequency units (`core.bin`) are pinned and never evicted. |
| **8 KB Page-Aligned Record** | Each unit record is packed to exactly `8,192 B = 4,096 B × 2` (`gate` 2,720 B + `up` 2,720 B + `down` MXFP4 2,720 B + 32 B pad). Because offset, length, and arena slot are all multiples of 4 KB, `O_DIRECT + io_uring` DMAs straight from NVMe into the GPU arena with zero intermediate copies. |
| **Two-Stage `M` / `M_demand`** | All cache hits within the top $M=768$ predicted units are computed immediately (Pass 0). Only misses within a smaller router-weight-proportional budget ($M_{\text{demand}}=256$, floor $M_{\min}=64$) are fetched from NVMe (Pass 1). |
| **Engram Direct** | Replaces CPU `mmap` page faults on DeepSeek-V4.1's 64.5 GB `engram_embd` table with parallel `O_DIRECT + io_uring` reads and an in-app 2-way cache (`15 ms -> 0.45 ms/tok`, byte-exact verified). |
| **Segmented CUDA Graphs** | Captures and replays GPU kernels in segments *between* `GGML_OP_UNIT_MOE` boundaries, preserving CUDA Graph speedups (`-21 ms/tok`) even though CPU NVMe I/O occurs every layer. |
| **Layer + Hot-Expert Placement** | Heterogeneous multi-GPU strategy that places layers and hot experts across mixed GPUs (e.g., RTX 3090 + V100 PCIe Gen3 x4) and cold experts in DRAM. Cross-GPU transfers are ~10 KB/token point-to-point instead of ~80 Tensor-Parallel AllReduces/token. |

---

## 3. Data Flow at a Glance / 1トークン生成のデータフロー

### Single-Node UMA (NVIDIA GB10, 1 Layer)

```text
Attention + Router (CUDA Graph segment)
  │
  ▼
UNIT_MOE BEGIN (patches/gb10/unit_gpu_r845.cu)
  ├─ GPU: ug_quantize_x -> ug_project_dp4a -> ug_score -> ug_topk -> ug_lookup
  ├─ Record ev_lookup (synchronization barrier for miss list visibility)
  ├─ GPU (Pass 0): compute all cached hits in top M=768
  └─ BG CPU Thread (in parallel): wait ev_lookup -> GCLOCK evict -> 8 KB zero-copy io_uring DMA
  │
  ▼
Shared Expert ffn_shexp (CUDA Graph segment — overlaps NVMe DMA!)
  │
  ▼
UNIT_MOE END
  ├─ Wait BG CPU Thread completion (guarantees arena slots are written before GPU reads)
  └─ GPU (Pass 1): ug_gate_up + ug_down_mxfp4 on loaded misses -> accumulate output
```

### Heterogeneous Multi-GPU + DRAM (`patches/multi_gpu/unit_moe_r850.cu`)

```text
Input hidden state x [D, T] + router expert IDs [n_used, T]
  │
  ├─ On VRAM hot experts (V100 / 3090):
  │    int4 symmetric SVD sketch (__vsub4 + __dp4a, 50% VRAM, 98.8% energy)
  │    -> top-K (=768) batch-union unit indices per expert -> unit-subset GEMV
  │
  └─ On Pinned DRAM cold experts (CUDA_Host):
       cold-inv-r850.bin maps cold tensor index -> original expert ID
       -> same int4 sketch & top-K union -> reads only selected rows over PCIe
```

---

## 4. Verification Before Benchmarking / 速度より先に正しさを検証する手順

All runtime optimizations follow a **correctness-first, opt-in** contract:

1. **MXFP4-Down Kernel Unit Test (GB10)**:
   ```bash
   nvcc -O3 -arch=native patches/gb10/test_down_mxfp4_r844.cu -o test_down_mxfp4
   ./test_down_mxfp4
   # Expected: rel_l2 = 1.960e-7 (< 1e-5 PASS)
   ```
2. **`int4` Symmetric Sketch Unit Test (Multi-GPU)**:
   ```bash
   nvcc -O3 -arch=native patches/multi_gpu/test_unit_moe_int4_r850.cu -o test_unit_moe_int4
   ./test_unit_moe_int4
   # Expected: rel_l2 = 2.336e-7 (< 1e-5 PASS)
   ```
3. **Discrete-GPU v2 3-Tier + FP8 LUT + `int4` Sketch Unit Test (`SM_86`+)**:
   ```bash
   nvcc -O3 -arch=sm_86 patches/v2_discrete/test_unit_gpu_v2_r851.cu -o test_unit_gpu_v2
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./test_unit_gpu_v2 /path/to/pack-12k-fp8down/hot-00.bin
   # Expected: FP8 LUT mismatches=0, 3-tier rel_l2=3.85e-7, int4 SVD rel_l2=2.70e-7 (ALL 3 PASS)
   ```
4. **Engram Direct Byte-Exact Check**:
   Run with `LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_DIRECT_VERIFY=64` to `memcmp` every fetched row against the original `mmap` table (0 mismatches across 64 checks).
4. **End-to-End Quality Gate**:
   Every throughput configuration must pass deterministic quality gates (`temp=0`):
   - Single-node GB10: 9/9 exact answers on unseen GSM8K/MATH items + natural-stop Japanese open-ended checks.
   - Multi-GPU serving: deterministic arithmetic (`17 * 23 = 391`) and translation (`water -> 水`) gates before recording concurrent stream throughput.
