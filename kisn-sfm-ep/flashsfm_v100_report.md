# Technical Report: Low-Communication Expert-Parallel FlashSfM on Volta Tesla V100 (`sm_70`)

- **Date**: 2027-01-02 (ID-25)
- **Host**: Orchestra — AMD Threadripper PRO 3945WX (12C/24T), 128 GiB DDR4 RAM, Tesla V100-SXM2-16GB GPUs (`sm_70`, 900 GB/s HBM2, 7.8 TFLOPS native FP64) over OCuLink Gen3 x4 (no P2P, ~3.0 GB/s per GPU).
- **Package**: [`kisn_sfm_ep/`](kisn_sfm_ep/) + [`csrc_patch/`](csrc_patch/) + [`kisn_sfm_client.py`](kisn_sfm_client.py)
- **Raw Data**: [`flashsfm_v100_scaling_20270102.json`](flashsfm_v100_scaling_20270102.json)

---

## 1. Native `sm_70` (Volta V100) Build & `ptxas` Audit

Compiled upstream FlashSfM (`csrc/{sift,match,twoview,ba,dense}.cu`, `csrc/ra.cpp`) plus our new native FP64 distributed Schur-complement BA extension (`csrc_patch/ba_fp64_dist.cu`, compiled without `--use_fast_math` for IEEE FP64 precision) with CUDA 12.8 (`nvcc V12.8.93`, `-arch=sm_70`) and PyTorch `2.7.1+cu126` (which ships native `sm_70` kernels).

| Kernel | Registers | Shared Mem | Stack Frame | Spill Stores | Spill Loads |
|---|---:|---:|---:|---:|---:|
| `sift.cu :: k_blur<0/1>` | 64 | 23,312 B | 0 B | **0 B** | **0 B** |
| `sift.cu :: k_detect` | 64 | 0 B | 0 B | **0 B** | **0 B** |
| `sift.cu :: k_select` | 24 | 4 B | 0 B | **0 B** | **0 B** |
| `sift.cu :: k_describe` | 70 | 800 B | 8 B | **0 B** | **0 B** |
| `match.cu :: k_vote / k_rows` | 32 | 0 B | 0 B | **0 B** | **0 B** |
| `twoview.cu :: k_twoview` | 197 | 17,080 B | 2,064 B | **0 B** | **0 B** |
| `ba.cu :: k_ba<2> / k_ba<4>` (FP32) | 80 / 96 | 0 B | 0 B | **0 B** | **0 B** |
| `ba_fp64_dist.cu :: k_ba_fp64<2/4>` (FP64) | 128 | 0 B | 0 B | **0 B** | **0 B** |
| `ba_fp64_dist.cu :: k_ba_pts_fp64` | 32 | 0 B | 0 B | **0 B** | **0 B** |
| `ba_fp64_dist.cu :: k_ba_cam_fp64` | 48 | 0 B | 48 B | **0 B** | **0 B** |
| `ba_fp64_dist.cu :: k_pack/unpack_tril` | 20 | 0 B | 0 B | **0 B** | **0 B** |

**Result**: Clean compilation, zero code incompatibilities with Volta `sm_70`, and **zero register spills** across every kernel. Added `fs_set_device(int)` and explicit `mode` arguments to eliminate process-global CUDA device/mode state during single-process multi-thread multi-GPU execution.

---

## 2. Low-Communication Expert-Parallel Design for OCuLink Gen3 x4

OCuLink Gen3 x4 provides ~3.0 GB/s per GPU with no P2P, meaning naive multi-GPU tensor replication or per-step dense transfers quickly saturate PCIe. Five architectural choices eliminate wasted traffic and GIL contention:

1. **Image-Parallel SIFT + `uint8` Wire Compression**: Each GPU extracts `N/G` images with **0 B** inter-GPU communication during SIFT. Descriptors stay `uint8` (`128 B/kp`, half the size of `fp16`) over PCIe and are cast `.half().mul_(1/512)` locally on the receiving GPU (bit-exact). Keypoints staged at `KM` width (`2048`) instead of `K` (`8192`) cut KP transfer `4×` unless sparse-graph `grow` triggers.
2. **Distributed $O(N^2)$ Preemptive Voting (`tile = 16`)**: Interleaved upper-triangular row tiles (`row_idx % G == rank`) balance triangular work across GPUs; increasing tile width from `8 -> 16` (`8192 × 8192` fp16) cuts Python/GIL loop turns `4×` on `N = 1,106` (`9,730 -> 2,485` tile launches) while boosting Volta Tensor Core occupancy.
3. **BFS Locality Pair Sharding + `< 4 KB` Distributed Focal Search + GPU-Slotted Verified Inliers**:
   - `partition_pairs_locality` orders images via graph BFS so contiguous pair shards touch only `43.5%` (4× garden) / `45.1%` (4× Courthouse) / `34.4%` (7× garden) of all images (`1.74–1.80×` replication across 4 GPUs instead of `4.0×`).
   - `estimate_focal` / `estimate_lens` evaluate candidate focal lengths directly on matches already resident on each GPU, transferring only `[28]` float score sums (**`0.6–3.0 KB` total**).
   - `twoview` filters verified pairs and computes per-pair inlier slot indices **on each GPU**, returning only `60 B/pair` poses + packed verified inliers (eliminating CPU `argsort` over millions of matches).
4. **3D-Track-Sharded Distributed Native-FP64 Schur-Complement BA**:
   - Interleaved track sharding (`t % G == g`) preserves balanced long/short track workloads.
   - Each V100 computes local FP64 Jacobians, `inv3_d`, `factor_d`, `cublasDgemm` (`S -= Z Z^T`), and hardware `atomicAdd(double*, double)`.
   - Only the 8-byte scalar `cost_g` is reduced first; rejected or terminal LM iterations transfer **0 B** of `S_g`.
   - Accepted steps pack only the lower triangle (`n(n+1)/2` elements, 50% reduction; FP32 wire when `n > 2400` while keeping FP64 Schur elimination and FP64 Cholesky solve), DMA concurrently across all `G-1` OCuLink links into cached pinned host RAM, sum on CPU, and perform a **single** H2D into rank 0 (`1/(G-1)` root H2D traffic).
5. **Pinned Host Allocator Hygiene**: Calling `torch._C._host_emptyCache()` between runs prevents PyTorch's pinned-host caching allocator from fragmenting multi-GB pinned buffers across repeated runs (which otherwise stalled `twoview` D2H by `8–26 s` on `N = 1,106`).

---

## 3. Scaling, Communication, and Accuracy Parity Results

### 3.1 Regime A — Mip-NeRF 360 `garden` (185 Real Photos, `PINHOLE`, 26.5K 3D Points)

| Config | Decode | SfM | Total | SfM Speedup | SIFT | Vote | Focal | Two-View | BA1+BA2 (FP64) | Comm (MB / ms) | Reg | Reproj | GT AUC@1/3/5° | vs 1× Rot / ATE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Stock FP32 `1×` | `0.150 s` | `0.607 s` | `0.754 s` | — | `0.177 s` | `0.038 s` | `0.075 s` | `0.043 s` | `0.068 s` | `0 / 0` | `185/185` | `0.659 px` | `95.46 / 98.49 / 99.09` | — |
| EP-FP64 `1×` (0) | `0.312 s` | `0.630 s` | `0.942 s` | `1.00×` | `0.176 s` | `0.040 s` | `0.079 s` | `0.045 s` | `0.106 s` | `0.0 / 0.0` | `185/185` | `0.660 px` | **`96.52 / 98.84 / 99.30`** | `0.0000° / 0.0000%` |
| EP-FP64 `2×` (0,1) | `0.331 s` | `0.546 s` | `0.877 s` | `1.15×` | `0.089 s` (`1.98×`) | `0.041 s` | `0.046 s` (`1.73×`) | `0.032 s` (`1.39×`) | `0.100 s` (`1.06×`) | `253.4 / 88.1` | `185/185` | `0.660 px` | **`96.51 / 98.84 / 99.30`** | **`0.0000° / 0.0005%`** |
| EP-FP64 `4×` (0–3) | `0.343 s` | **`0.413 s`** | `0.759 s` | **`1.53×`** | **`0.048 s` (`3.69×`)** | `0.034 s` (`1.18×`) | **`0.027 s` (`2.94×`)** | **`0.021 s` (`2.09×`)** | **`0.087 s` (`1.22×`)** | `371.6 / 112.8` | `185/185` | `0.660 px` | **`96.51 / 98.84 / 99.30`** | **`0.0000° / 0.0005%`** |
| EP-FP64 `7×`\* | `0.151 s` | `0.412 s` | `0.563 s` | `1.56×` | **`0.037 s` (`4.76×`)** | `0.030 s` (`1.34×`) | **`0.024 s` (`3.12×`)** | `0.050 s` | `0.096 s` | `540.5 / 156.7` | `185/185` | `0.660 px` | **`96.49 / 98.83 / 99.30`** | **`0.0000° / 0.0007%`** |

- **Key Finding**: On a sub-second 185-photo scene, `4× V100` is the OCuLink sweet spot (`0.413 s` SfM, `3.69×` SIFT, `2.94×` focal, `2.09×` twoview, `2.78×` BA kernel compute scaling). Native FP64 BA adds `+1.06 pts` on GT `AUC@1°` (`95.46% -> 96.52%`).

### 3.2 Regime B — Tanks & Temples `Courthouse` (1,106 Real Photos, `SIMPLE_RADIAL`, 109K 3D Points, 926K Obs, 6,638 Cam Vars)

| Config (Bank 1) | Decode | SfM | Total | SfM Speedup | SIFT | Vote $O(N^2)$ | Two-View | BA1+BA2 Wall | BA1+BA2 Compute | Comm (GB / ms) | Reg | Reproj | GT AUC@1/3/5° | vs 1× Rot Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| EP-FP64 `1×` (0) | `3.67 s` | `9.704 s` | `13.38 s` | `1.00×` | `1.703 s` | `1.532 s` | `0.255 s` | `2.105 s` | `1,829 ms` | `0.00 / 0` | `1106/1106` | `0.850 px` | `63.02 / 74.16 / 76.41` | `0.0000°` |
| EP-FP64 `2×` (0,1) | `3.61 s` | `8.371 s` | `11.98 s` | `1.16×` | `0.863 s` (`1.97×`) | `0.894 s` (`1.71×`) | `0.187 s` (`1.36×`) | `1.762 s` (`1.19×`) | `923 ms` (`1.98×`) | `4.57 / 1543` | `1106/1106` | `0.854 px` | `63.70 / 74.39 / 76.54` | `0.0220°` |
| EP-FP64 `4×` (0–3) | `3.81 s` | **`7.122 s`** | **`10.94 s`** | **`1.36×`** | **`0.440 s` (`3.87×`)** | **`0.549 s` (`2.79×`)** | **`0.117 s` (`2.18×`)** | **`1.476 s` (`1.43×`)** | **`502 ms` (`3.65×`)** | `6.39 / 1770` | `1106/1106` | `0.854 px` | **`74.32 / 86.30 / 88.72`** | `0.0240°` |

- **Honest Bottleneck Analysis on `Courthouse` (1,106 photos)**:
  - Parallelized compute stages scale strongly on `4× V100`: **SIFT `3.87×` (97% eff.)**, **Vote `2.79×`**, **Two-View `2.18×`**, **BA FP64 Schur kernel `3.65×` (91% eff.)**, and **BA1+BA2 wall time `1.43×`** despite `88 MB/iter` packed lower-triangle reductions over 3 GB/s OCuLink.
  - Remaining Amdahl limits on `Courthouse`: `ba0` (`1.66 s`, 2 sequential coarse scales on rank 0 after parallel dual-start), `grow` (`1.44 s`, sparse-graph `KW=4096` staging of `553 MB` descriptors because `Courthouse` triggers `loose` graph expansion), and `match` descriptor staging (`0.84 s`).

---

## 4. End-to-End Mac Client → Orchestra `4× V100` HTTP Server Verification

Verified using stock `/usr/bin/python3` (zero pip packages) running standalone `kisn_sfm_client.py` against `python3 -m kisn_sfm_ep serve --host 127.0.0.1 --port 18510 --gpus 0,1,2,3 --preset v100_4 --idle-release-sec 10 --auth-token smoke_token_v100`:
- **Security**: Unauthenticated `GET /v1/topology` -> **`401 Unauthorized`**; Bearer token -> **`200 OK`** (confirming automatic exclusion of GPU 5, 7, 9).
- **Cold Request** (`185` real `garden` photos, `185.9 MB` zip): **`6.296 s`** round-trip (`1.088 s` cold SfM, `185/185` registered, `26,514` points, `0.6608 px`).
- **Warm Worker Reuse Request**: **`3.030 s`** full HTTP round-trip (**`0.413 s`** 4× V100 SfM, `0.336 s` decode, `0.643 s` full format export, `185/185` registered, `26,510` points, `0.6595 px`).
- **Unpacked Deliverables**: `poses.json`, `transforms.json` (185 Nerfstudio frames), `cameras.txt`, `images.txt`, `points3D.txt`, `sparse/0/{cameras,images,points3D}.bin`, `points3D.ply`, `metrics.json`.
- **Idle Power Release**: `GET /health` transitioned from `worker_alive: true, active_pci_gpus: [0,1,2,3]` immediately post-job to **`worker_alive: false, active_pci_gpus: []`** after 12 s (`> 10 s` timeout), releasing V100 CUDA primary contexts.

---

## 5. Hardware Safety & Incident Audit

- **Forbidden Devices**: GPU 5 (`0000:41:00.0`, thermal guard `46–51 °C > 42 °C`) stayed strictly **`0 MiB`** across all runs; RTX 3090 GPUs `4` & `6` stayed untouched (`1 MiB`); GB10 untouched; `/mnt/nvme0/flashsfm_v100_work` footprint **`1.7 GiB`** (`< 5 GiB`); **`Swap = 0 B`**; **`AER = 0`**; max cool V100 temperature **`40 °C`** (`< 72 °C`).
- **Bank 2 (`0000:61–64:00.0`) Hardware Finding**: Simultaneous full-load `8×` and `7×` bursts triggered `NVRM Xid 79 (GPU has fallen off the bus)` on GPU 9 (`0000:63:00.0`, S/N `0322918138546`) and subsequently GPU 7 (`0000:61:00.0`). In contrast, **Bank 1 (`0,1,2,3` = `0000:01–04:00.0`)** completed every `1×/2×/4×` benchmark and HTTP server test with **zero errors**. As a direct engineering hardening outcome, `kisn_sfm_ep/topology.py` now parses `nvidia-smi` `Unknown Error` off-bus lines without crashing, auto-excludes off-bus GPUs, and pins `CUDA_VISIBLE_DEVICES` by **hardware `GPU-UUID`** to guarantee immunity to PCI index shifts.
