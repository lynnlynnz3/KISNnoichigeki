# KISN-SfM-EP — Low-Communication Multi-V100 Structure-from-Motion Engine (`sm_70`)

[🇯🇵 日本語](README_JA.md) · [⬆️ Back to KISNnoichigeki](../README.md) · [🎨 `kisn-visual-ep`](../kisn-visual-ep/README.md) · [Technical Report](flashsfm_v100_report.md) · [Raw Benchmark JSON](flashsfm_v100_scaling_20270102.json)

**`kisn-sfm-ep`** is a standalone MIT-licensed multi-GPU Structure-from-Motion (SfM) engine built on top of [FlashSfM](https://github.com/harryzhangzhx/FlashSfM) and engineered specifically for **Volta Tesla V100 (`sm_70`, 16 GB HBM2, 900 GB/s, 7.8 TFLOPS native FP64)** connected over **low-bandwidth PCIe / OCuLink Gen3 x4 (no P2P, ~3 GB/s per GPU)**.

### Highlights
- **Native Volta `sm_70` Build (`0` Register Spills)**: Compiles all FlashSfM kernels plus our new **Distributed Native-FP64 Schur-Complement Bundle Adjustment** (`csrc_patch/ba_fp64_dist.cu`) natively for `sm_70` with `0 bytes spill stores / 0 bytes spill loads` across every kernel.
- **Automatic Hardware Health & UUID Isolation (`topology.py`)**: Discovers GPUs in deterministic `CUDA_DEVICE_ORDER=PCI_BUS_ID` order, automatically excludes hot/thermal-fault cards (e.g., GPU 5 `0000:41:00.0` stays strictly `0 MiB`), ECC-faulted cards, and off-bus `Xid 79` cards, and pins selected GPUs by **hardware `GPU-UUID`** so index shifts can never touch an excluded device.
- **OCuLink-Friendly Low-Communication Parallelism**:
  1. **Stage 1 — Image-Parallel SIFT (`0 B` GPU-to-GPU comm)**: Shards images evenly across `G` GPUs; transfers descriptors as `uint8` (`2×` smaller than `fp16`, zero precision loss).
  2. **Stage 1.5 — Distributed Preemptive Voting ($O(N^2)$)**: Cyclic upper-triangular row sharding with `tile=16` (`100%` bit-exact vote matrix parity).
  3. **Stage 2 — BFS Locality-Sharded Matching, Focal Search (`< 4 KB` comm), & 5-Point RANSAC**: Clusters candidate pairs by graph BFS so each GPU receives only `34–45%` of images' descriptors, and returns only compact verified poses (`60 B/pair`) + GPU-slotted inliers.
  4. **Stage 3 — 3D-Track-Sharded Distributed Native-FP64 Schur BA**: Interleaves tracks (`t % G == g`) across V100s in native FP64 (`1:2` FP64:FP32 rate on V100), uses scalar-cost early-skip (`0 B` on rejected/final LM iterations) and packed lower-triangle host-summed reduction (`1×` H2D into rank 0).
- **Zero-Dependency Mac Client → Orchestra `4× V100` HTTP Compute Server**:
  - `python3 -m kisn_sfm_ep serve` (default `127.0.0.1:18510`, optional Bearer/`X-Auth-Token`, `--max-upload-mb`, and `--idle-release-sec 60` automatic CUDA context release so idle V100s drop from `36 W @ 1312 MHz` back to `19 W @ 135 MHz`).
  - `kisn_sfm_client.py` runs on macOS (`192.168.1.7`) with **Python 3 stdlib only (zero pip packages)** and unpacks `poses.json`, `transforms.json` (Nerfstudio / 3DGS), COLMAP `cameras.txt` / `images.txt` / `points3D.txt`, `sparse/0/*.bin`, and `metrics.json`.

---

### Verified Orchestra Multi-V100 Benchmarks (`GPU 5 = 0 MiB`, `Swap = 0 B`, `AER = 0`, `Max V100 Temp <= 40 °C`)

#### Regime A — Standard Real Scene: Mip-NeRF 360 `garden` (185 Real Photos, `PINHOLE`)

| Config (Cool V100s) | SfM Wall Time | Speedup (SfM) | SIFT | Focal | Two-View | BA1+BA2 (FP64) | Inter-GPU Comm | Registered | Reproj | GT AUC@1/3/5° | vs 1× Rot Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Stock FlashSfM FP32 (`1×`) | `0.607 s` | — | `0.177 s` | `0.075 s` | `0.043 s` | `0.068 s` (FP32) | `0 MB` | `185/185` | `0.659 px` | `95.46 / 98.49 / 99.09` | — |
| **KISN-SfM-EP FP64 (`1×`, GPU 0)** | `0.630 s` | `1.00×` | `0.176 s` | `0.079 s` | `0.045 s` | `0.106 s` | `0.0 MB` | `185/185` | `0.660 px` | **`96.52 / 98.84 / 99.30`** | `0.0000°` |
| **KISN-SfM-EP FP64 (`2×`, GPUs 0,1)** | `0.546 s` | `1.15×` | `0.089 s` (`1.98×`) | `0.046 s` (`1.73×`) | `0.032 s` (`1.39×`) | `0.100 s` | `253.4 MB` | `185/185` | `0.660 px` | **`96.51 / 98.84 / 99.30`** | **`0.0000°`** |
| **KISN-SfM-EP FP64 (`4×`, GPUs 0,1,2,3)** | **`0.413 s`** | **`1.53×`** | **`0.048 s` (`3.69×`)** | **`0.027 s` (`2.94×`)** | **`0.021 s` (`2.09×`)** | **`0.087 s` (`1.22×`)** | `371.6 MB` | `185/185` | `0.660 px` | **`96.51 / 98.84 / 99.30`** | **`0.0000°`** |
| **KISN-SfM-EP FP64 (`7×`, pre-Bank-2 drop\*)** | `0.412 s` | `1.56×` | **`0.037 s` (`4.76×`)** | **`0.024 s` (`3.12×`)** | `0.050 s` | `0.096 s` | `540.5 MB` | `185/185` | `0.660 px` | **`96.49 / 98.83 / 99.30`** | **`0.0000°`** |

> Native Volta FP64 Schur BA improves Mip-NeRF 360 `garden` GT `AUC@1°` by **`+1.06 pts`** (`95.46% -> 96.52%`) over stock FP32 FlashSfM while keeping `0.0000°` median rotation parity across `1× / 2× / 4× / 7×` V100s.

#### Regime B — Large-Scale Real Connected Scene: Tanks & Temples `Courthouse` (1,106 Real Photos, `SIMPLE_RADIAL`, 109K 3D Points, 6,638 Camera Vars)

| Config (Bank 1 Cool V100s) | SfM Wall Time | Speedup (SfM) | SIFT | Vote $O(N^2)$ | Two-View | BA1+BA2 Wall (FP64) | BA1+BA2 Compute (FP64) | Inter-GPU Comm | Registered | Reproj | GT AUC@1/3/5° | vs 1× Rot Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **KISN-SfM-EP FP64 (`1×`, GPU 0)** | `9.704 s` | `1.00×` | `1.703 s` | `1.532 s` | `0.255 s` | `2.105 s` | `1,829 ms` | `0.0 MB` | `1106/1106` | `0.850 px` | `63.02 / 74.16 / 76.41` | `0.0000°` |
| **KISN-SfM-EP FP64 (`2×`, GPUs 0,1)** | `8.371 s` | `1.16×` | `0.863 s` (`1.97×`) | `0.894 s` (`1.71×`) | `0.187 s` (`1.36×`) | `1.762 s` (`1.19×`) | `923 ms` (`1.98×`) | `4.57 GB` | `1106/1106` | `0.854 px` | `63.70 / 74.39 / 76.54` | `0.0220°` |
| **KISN-SfM-EP FP64 (`4×`, GPUs 0,1,2,3)** | **`7.122 s`** | **`1.36×`** | **`0.440 s` (`3.87×`)** | **`0.549 s` (`2.79×`)** | **`0.117 s` (`2.18×`)** | **`1.476 s` (`1.43×`)** | **`502 ms` (`3.65×`)** | `6.39 GB` | `1106/1106` | `0.854 px` | **`74.32 / 86.30 / 88.72`** | `0.0240°` |

*\*Hardware note: During `8×` and `7×` simultaneous runs, Orchestra Bank 2 (`0000:61–64:00.0`) experienced PCIe bus drops (`NVRM Xid 79`) on GPU 9 (`0000:63:00.0`) and GPU 7 (`0000:61:00.0`). Bank 1 (`0,1,2,3`) remained 100% rock-solid (`<= 40 °C`, `AER = 0`). See [flashsfm_v100_report.md](flashsfm_v100_report.md) for full hardware audit.*

---

### Usage

```bash
# 1. Auto-detect GPUs in PCI_BUS_ID order, filter unhealthy/hot cards, preview presets
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_sfm_ep topology

# 2. Local multi-V100 reconstruction -> COLMAP sparse output
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_sfm_ep reconstruct /path/to/photos \
  --preset v100_4 --gpus 0,1,2,3 --ba-precision fp64 --out-colmap ./sparse/0

# 3. Scaling + accuracy parity + safety benchmark
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_sfm_ep bench /path/to/photos \
  --preset v100_4 --gpus 0,1,2,3 --gpu-counts 1,2,4 --ba-precision fp64 --out-json bench.json

# 4. Launch idle-power-friendly HTTP compute server on Orchestra (borrowing 4x cool V100s)
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 -m kisn_sfm_ep serve \
  --host 0.0.0.0 --port 18510 --gpus 0,1,2,3 --preset v100_4 \
  --idle-release-sec 60 --auth-token "$KISN_SFM_AUTH_TOKEN"

# 5. Run zero-dependency client from Mac (192.168.1.7, stock python3 — zero pip packages!)
python3 kisn_sfm_client.py ~/Desktop/my_photos \
  --server http://192.168.100.11:18510 --n-gpus 4 --mode fastest \
  --auth-token "$KISN_SFM_AUTH_TOKEN" --out ./sfm_output
```

### License
`kisn-sfm-ep` is released under the MIT License. Upstream FlashSfM kernels (`csrc/`) remain under Apache License 2.0.
