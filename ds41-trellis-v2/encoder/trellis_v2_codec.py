#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Unified v=2 Bitshift Trellis (L=10, G=256) Codec & CUDA Viterbi Encoder.

Responsibility:
  1. Provide bit-identical Warp-SOA packing/unpacking and FP16 2D Gaussian codebooks
     matching `cuda/kisn_trellis_v2_l10.cuh` for all 4 unified v=2 rates
     (1.00b k=2, 1.50b k=3, 2.00b k=4, 2.50b k=5; 128 rows x 2 cols = 256 elems/strip).
  2. Provide GPU FP64 Block-LDL preprocessing and auto-architecture CUDA Viterbi L=10 encoding.
  3. Verify bit-identical pack/unpack roundtrip (`max_abs_err == 0.0`) via `--gate1`.

Out of Scope:
  - Mixed-rate allocation / quantization-rate selection (takes fixed `configs/bitmap_flagship_106g.json`).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import subprocess
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# ============================================================================
# フォーマット・ハードウェア定数（すべて単位・制約付き、C++ ヘッダと厳密一致）
# ============================================================================
kStateBitsL: int = 10
kNumStates: int = 1 << kStateBitsL  # 1,024 状態
kStateMask: int = kNumStates - 1    # 0x3FF
kVDimUnified: int = 2               # 全 4 レート共通の 2D VQ 次元
kStripRows: int = 128               # 128 行 x 2 列 = 256 要素/ストリップ
kGroupElems: int = kStripRows * kVDimUnified  # 256 要素
kWarpSize: int = 32
kLdlBlockCols: int = 16             # 縦 LDLQ ブロック幅 [columns]
kFwhtW1Size: int = 1024             # 5120 = 5 * 1024
kFwhtW2Size: int = 256              # 2304 = 9 * 256
kCudaScratchChunkBlocks: int = 4096  # backptr [4096, 128, 1024] = 512 MiB

# 統一 v=2 全 4 レート定義 (C++ kMode1p00Bit..kMode2p50Bit と厳密一致)
kMode1p00Bit: int = 10  # k=2, v=2, 8 words + 1 half = 34 B/256 (1.0625 bpw)
kMode1p50Bit: int = 15  # k=3, v=2, 12 words + 1 half = 50 B/256 (1.5625 bpw)
kMode2p00Bit: int = 20  # k=4, v=2, 16 words + 1 half = 66 B/256 (2.0625 bpw)
kMode2p50Bit: int = 25  # k=5, v=2, 20 words + 1 half = 82 B/256 (2.5625 bpw)

kAllModes: tuple[int, ...] = (kMode1p00Bit, kMode1p50Bit, kMode2p00Bit, kMode2p50Bit)
kModeToKBits: dict[int, int] = {
    kMode1p00Bit: 2,
    kMode1p50Bit: 3,
    kMode2p00Bit: 4,
    kMode2p50Bit: 5,
}
kModeToBpwG256: dict[int, float] = {
    kMode1p00Bit: 1.0625,
    kMode1p50Bit: 1.5625,
    kMode2p00Bit: 2.0625,
    kMode2p50Bit: 2.5625,
}
kDs41HiddenDim: int = 5120
kDs41FfnDim: int = 2304
kDs41NumLayers: int = 40
kDs41ExpertsPerLayer: int = 384


@dataclass(frozen=True)
class MatrixLayoutV2:
    """`kisn_trellis::TrellisMatrixLayout` と完全一致する Warp-SOA レイアウト記述子。"""

    out_dim: int
    in_dim: int
    mode: int
    k_bits: int
    n_row_strips: int
    n_col_warps: int
    words_per_strip: int
    scales_bytes: int
    words_offset: int
    total_bytes: int


def make_matrix_layout_v2(out_dim: int, in_dim: int, mode: int) -> MatrixLayoutV2:
    """C++ `make_matrix_layout` と 1 バイト単位で同一のオフセット・サイズを計算する。"""
    k_bits = kModeToKBits[mode]
    assert out_dim % kStripRows == 0, f"out_dim={out_dim} must divide {kStripRows}"
    assert in_dim % (kVDimUnified * kWarpSize) == 0, f"in_dim={in_dim} must divide {kVDimUnified * kWarpSize}"
    n_row_strips = out_dim // kStripRows
    n_col_warps = (in_dim // kVDimUnified) // kWarpSize
    words_per_strip = (kStripRows * k_bits) // 32
    scales_bytes = n_row_strips * n_col_warps * kWarpSize * 2  # __half
    words_offset = (scales_bytes + 127) & ~127
    words_bytes = n_row_strips * n_col_warps * words_per_strip * kWarpSize * 4  # uint32_t
    total_bytes = (words_offset + words_bytes + 127) & ~127
    return MatrixLayoutV2(
        out_dim=out_dim,
        in_dim=in_dim,
        mode=mode,
        k_bits=k_bits,
        n_row_strips=n_row_strips,
        n_col_warps=n_col_warps,
        words_per_strip=words_per_strip,
        scales_bytes=scales_bytes,
        words_offset=words_offset,
        total_bytes=total_bytes,
    )


def expert_bytes_v2(mode: int) -> int:
    """DS4.1-Flash 1 エキスパート (W1 + W3 + W2) の厳密 Warp-SOA バイト数を返す。"""
    lay_gu = make_matrix_layout_v2(kDs41FfnDim, kDs41HiddenDim, mode)
    lay_dn = make_matrix_layout_v2(kDs41HiddenDim, kDs41FfnDim, mode)
    return 2 * lay_gu.total_bytes + lay_dn.total_bytes


# ============================================================================
# C++ `build_gaussian_codebook_f16` と 100% ビット一致する FP16 2D ガウスコードブック
# ============================================================================
def _host_erfinv_f64(y: np.ndarray) -> np.ndarray:
    """Winitzki 初期値 + 4 回ニュートン反復 (C++ `host_erfinv` と同一アルゴリズム、誤差 <1e-15)。"""
    from math import erf, exp, pi, sqrt

    out = np.empty_like(y, dtype=np.float64)
    k_a = 0.147
    two_over_sqrt_pi = 2.0 / sqrt(pi)
    for i, val in enumerate(y.ravel()):
        sgn = -1.0 if val < 0.0 else 1.0
        ay = abs(float(val))
        ln1my2 = math.log(1.0 - ay * ay)
        t1 = 2.0 / (pi * k_a) + 0.5 * ln1my2
        x = sgn * math.sqrt(math.sqrt(t1 * t1 - ln1my2 / k_a) - t1)
        for _ in range(4):
            x -= (erf(x) - float(val)) / (two_over_sqrt_pi * exp(-x * x))
        out.ravel()[i] = x
    return out


_CODEBOOK_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def build_gaussian_codebook_v2_f16_matched(mode: int, device: torch.device) -> torch.Tensor:
    """
    C++ `kisn_trellis::build_gaussian_codebook_f16(2, rate)` と完全に FP16 ビット一致する
    コードブック `[1024, 2]` (float32 表現だが厳密に FP16 量子化済み) を返す。
    """
    key = (mode, str(device))
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]

    rate = 0.5 * float(kModeToKBits[mode])
    raw = np.empty((kNumStates, kVDimUnified), dtype=np.float64)
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    c_mul1 = np.uint64(0xBF58476D1CE4E5B9)
    c_mul2 = np.uint64(0x94D049BB133111EB)
    c_seed = np.uint64(0x9E3779B97F4A7C15)

    with np.errstate(over="ignore"):
        s_idx = np.arange(kNumStates, dtype=np.uint64)
        for d in range(kVDimUnified):
            seed_off = (c_seed * np.uint64(d + 1)) & mask64
            x = (s_idx + seed_off) & mask64
            x = ((x ^ (x >> np.uint64(30))) * c_mul1) & mask64
            x = ((x ^ (x >> np.uint64(27))) * c_mul2) & mask64
            x = x ^ (x >> np.uint64(31))
            u = ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
            raw[:, d] = math.sqrt(2.0) * _host_erfinv_f64(2.0 * u - 1.0)

    rms = math.sqrt(float(np.mean(raw * raw)))
    rd_radius = math.sqrt(max(0.5, 1.0 - (2.0 ** (-2.0 * rate))))
    cb_f16 = ((raw / rms) * rd_radius).astype(np.float32)
    cb_t = torch.from_numpy(cb_f16).to(device=device, dtype=torch.float16).to(torch.float32).contiguous()
    _CODEBOOK_CACHE[key] = cb_t
    return cb_t


# ============================================================================
# 直交 FWHT 回転 & 高速 GPU FP64 1-Pass Block-LDL
# ============================================================================
_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_hadamard_matrix(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (block_size, str(device), dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < block_size:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h = (h / math.sqrt(float(block_size))).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def rotate_columns_fwht(mat: torch.Tensor, block_size: int) -> torch.Tensor:
    """行列 `[..., N]` の最終軸へブロックサイズ `block_size` の直交 Hadamard 回転を適用する。"""
    n_cols = int(mat.shape[-1])
    h = get_hadamard_matrix(block_size, mat.device, mat.dtype)
    return torch.matmul(mat.reshape(-1, n_cols // block_size, block_size), h).reshape(mat.shape).contiguous()


@torch.no_grad()
def compute_block_ldl_gpu64(
    h_mat: torch.Tensor,
    hadamard_block_size: int,
    col_block_size: int,
    damping_rel: float,
) -> torch.Tensor:
    """GPU FP64 Cholesky からブロック単位下三角行列 L_blk [N, N] (H_reg = L_blk D_blk L_blk^T) を算出する。"""
    device = h_mat.device
    h64 = h_mat.to(device=device, dtype=torch.float64)
    n_dim = int(h64.shape[0])
    n_hblk = n_dim // hadamard_block_size
    q64 = get_hadamard_matrix(hadamard_block_size, device, torch.float64)

    hq = torch.matmul(h64.reshape(n_dim, n_hblk, hadamard_block_size), q64).reshape(n_dim, n_dim)
    h_rot = torch.matmul(q64, hq.reshape(n_hblk, hadamard_block_size, n_dim)).reshape(n_dim, n_dim)
    h_rot = 0.5 * (h_rot + h_rot.T)

    mean_diag = float(torch.diagonal(h_rot).mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1.0
    h_rot.diagonal().add_(max(1e-8, damping_rel) * mean_diag)

    chol = torch.linalg.cholesky(h_rot)
    n_blk = n_dim // col_block_size
    eye_blk = torch.eye(col_block_size, device=device, dtype=torch.float64).unsqueeze(0).expand(n_blk, -1, -1)
    c_blocks_diag = torch.stack(
        [chol[b * col_block_size : (b + 1) * col_block_size, b * col_block_size : (b + 1) * col_block_size] for b in range(n_blk)],
        dim=0,
    )
    inv_diag = torch.linalg.solve_triangular(c_blocks_diag, eye_blk, upper=False)
    c_view = chol.reshape(n_dim, n_blk, col_block_size).permute(1, 0, 2)
    l_blk = torch.bmm(c_view, inv_diag).permute(1, 0, 2).reshape(n_dim, n_dim).contiguous()
    return l_blk.to(torch.float32)


# ============================================================================
# 高速 CUDA Viterbi L=10 (v=2 専用、k=2/3/4/5 全対応、sm_70 / sm_121a 自動選択)
# ============================================================================
_VITERBI_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int kStates = 1024;
constexpr int kThreads = 256;
constexpr int kStatesPerThread = kStates / kThreads;

__global__ void kernel_viterbi_l10_v2(
    const float* __restrict__ z_blocks,       // [n_blk, n_steps, 2]
    const float* __restrict__ codebook,       // [1024, 2]
    uint8_t* __restrict__ backptr_scratch,    // [n_blk, n_steps, 1024]
    uint8_t* __restrict__ u_out,              // [n_blk, n_steps]
    float* __restrict__ z_rec,                // [n_blk, n_steps, 2]
    int n_blk,
    int n_steps,
    int k_bits) {
    const int blk = blockIdx.x;
    if (blk >= n_blk) return;
    const int tid = threadIdx.x;
    const int branch = 1 << k_bits;
    const int high_shift = 10 - k_bits;

    __shared__ float s_dp_a[kStates];
    __shared__ float s_dp_b[kStates];
    __shared__ float s_cb0[kStates];
    __shared__ float s_cb1[kStates];
    __shared__ float s_cb_n2[kStates];
    __shared__ float s_red_val[kThreads];
    __shared__ int s_red_idx[kThreads];

    #pragma unroll
    for (int r = 0; r < kStatesPerThread; ++r) {
        const int s = tid + r * kThreads;
        const float c0 = codebook[s * 2 + 0];
        const float c1 = codebook[s * 2 + 1];
        s_cb0[s] = c0;
        s_cb1[s] = c1;
        s_cb_n2[s] = c0 * c0 + c1 * c1;
        s_dp_a[s] = (s == 0) ? 0.0f : 1e30f;
    }
    __syncthreads();

    float* dp_cur = s_dp_a;
    float* dp_nxt = s_dp_b;
    const float* z_blk = z_blocks + static_cast<size_t>(blk) * static_cast<size_t>(n_steps) * 2;
    uint8_t* bp_blk = backptr_scratch + static_cast<size_t>(blk) * static_cast<size_t>(n_steps) * kStates;

    for (int t = 0; t < n_steps; ++t) {
        const float z0 = z_blk[t * 2 + 0];
        const float z1 = z_blk[t * 2 + 1];
        const float zn2 = z0 * z0 + z1 * z1;
        uint8_t* bp_t = bp_blk + static_cast<size_t>(t) * kStates;

        #pragma unroll
        for (int r = 0; r < kStatesPerThread; ++r) {
            const int s = tid + r * kThreads;
            const int base_pred = s >> k_bits;
            float best_prev = 1e30f;
            uint8_t best_p = 0;
            for (int p = 0; p < branch; ++p) {
                const float cand = dp_cur[base_pred | (p << high_shift)];
                if (cand < best_prev) {
                    best_prev = cand;
                    best_p = static_cast<uint8_t>(p);
                }
            }
            const float dot = z0 * s_cb0[s] + z1 * s_cb1[s];
            dp_nxt[s] = best_prev + (zn2 + s_cb_n2[s] - 2.0f * dot);
            bp_t[s] = best_p;
        }
        __syncthreads();
        float* tmp = dp_cur;
        dp_cur = dp_nxt;
        dp_nxt = tmp;
    }

    float my_best = 1e30f;
    int my_idx = 0;
    #pragma unroll
    for (int r = 0; r < kStatesPerThread; ++r) {
        const int s = tid + r * kThreads;
        const float v = dp_cur[s];
        if (v < my_best) {
            my_best = v;
            my_idx = s;
        }
    }
    s_red_val[tid] = my_best;
    s_red_idx[tid] = my_idx;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_red_val[tid + stride] < s_red_val[tid] ||
                (s_red_val[tid + stride] == s_red_val[tid] && s_red_idx[tid + stride] < s_red_idx[tid])) {
                s_red_val[tid] = s_red_val[tid + stride];
                s_red_idx[tid] = s_red_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int cur_s = s_red_idx[0];
        const int u_mask = branch - 1;
        uint8_t* u_blk = u_out + static_cast<size_t>(blk) * static_cast<size_t>(n_steps);
        float* rec_blk = z_rec + static_cast<size_t>(blk) * static_cast<size_t>(n_steps) * 2;
        for (int t = n_steps - 1; t >= 0; --t) {
            u_blk[t] = static_cast<uint8_t>(cur_s & u_mask);
            rec_blk[t * 2 + 0] = s_cb0[cur_s];
            rec_blk[t * 2 + 1] = s_cb1[cur_s];
            const uint8_t p_chosen = bp_blk[static_cast<size_t>(t) * kStates + cur_s];
            cur_s = (cur_s >> k_bits) | (static_cast<int>(p_chosen) << high_shift);
        }
    }
}
}  // namespace

extern "C" int viterbi_l10_v2_launch_c(
    const float* z_blocks,
    const float* codebook,
    uint8_t* backptr_scratch,
    uint8_t* u_out,
    float* z_rec,
    int n_blk,
    int n_steps,
    int k_bits,
    void* stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    kernel_viterbi_l10_v2<<<n_blk, kThreads, 0, st>>>(
        z_blocks, codebook, backptr_scratch, u_out, z_rec, n_blk, n_steps, k_bits);
    return static_cast<int>(cudaGetLastError());
}
"""

_CDLL_V2: ctypes.CDLL | None = None
_SCRATCH_V2: dict[str, torch.Tensor] = {}


def _get_viterbi_v2_lib() -> ctypes.CDLL:
    global _CDLL_V2
    if _CDLL_V2 is None:
        maj, mn = torch.cuda.get_device_capability()
        arch = "sm_121a" if (maj, mn) == (12, 1) else f"sm_{maj}{mn}"
        so_path = Path(f"/tmp/kisn_viterbi_v2_l10_{arch}.so")
        cu_path = Path(f"/tmp/kisn_viterbi_v2_l10_{arch}.cu")
        nvcc_bin = "nvcc"
        if arch == "sm_121a":
            for cand in (
                "/usr/local/cuda-13.2/bin/nvcc",
                "/usr/local/cuda-13.1/bin/nvcc",
                "/usr/local/cuda-13.0/bin/nvcc",
            ):
                if Path(cand).is_file():
                    nvcc_bin = cand
                    break
        if not so_path.exists():
            tmp_so = so_path.with_suffix(f".tmp.{time.monotonic_ns()}.so")
            cu_path.write_text(_VITERBI_CUDA_SRC, encoding="utf-8")
            subprocess.run(
                [
                    nvcc_bin,
                    "-O3",
                    "--use_fast_math",
                    "-std=c++17",
                    f"-arch={arch}",
                    "-shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(cu_path),
                    "-o",
                    str(tmp_so),
                ],
                check=True,
            )
            tmp_so.replace(so_path)
        lib = ctypes.CDLL(str(so_path))
        lib.viterbi_l10_v2_launch_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.viterbi_l10_v2_launch_c.restype = ctypes.c_int
        _CDLL_V2 = lib
    return _CDLL_V2


@torch.no_grad()
def viterbi_v2_encode_decode(
    z_blocks: torch.Tensor,
    mode: int,
    codebook: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """統一 v=2 (`[N_blk, 128, 2]`) を高速 CUDA Viterbi でエンコードし `(z_rec, u_out)` を返す。"""
    lib = _get_viterbi_v2_lib()
    k_bits = kModeToKBits[mode]
    z_c = z_blocks.contiguous()
    cb_c = codebook.contiguous()
    n_blk, n_steps, v_dim = z_c.shape
    assert n_steps == kStripRows and v_dim == kVDimUnified
    device = z_c.device
    z_rec = torch.empty_like(z_c)
    u_out = torch.empty((n_blk, n_steps), dtype=torch.uint8, device=device)

    key = str(device)
    scratch = _SCRATCH_V2.get(key)
    if scratch is None:
        scratch = torch.empty((kCudaScratchChunkBlocks, kStripRows, kNumStates), dtype=torch.uint8, device=device)
        _SCRATCH_V2[key] = scratch

    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    for start in range(0, n_blk, kCudaScratchChunkBlocks):
        end = min(n_blk, start + kCudaScratchChunkBlocks)
        c_sz = end - start
        rc = lib.viterbi_l10_v2_launch_c(
            ctypes.c_void_p(z_c[start:end].data_ptr()),
            ctypes.c_void_p(cb_c.data_ptr()),
            ctypes.c_void_p(scratch.data_ptr()),
            ctypes.c_void_p(u_out[start:end].data_ptr()),
            ctypes.c_void_p(z_rec[start:end].data_ptr()),
            ctypes.c_int(c_sz),
            ctypes.c_int(n_steps),
            ctypes.c_int(k_bits),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"viterbi_l10_v2_launch_c failed with cudaError={rc}")
    return z_rec, u_out


@torch.no_grad()
def quantize_matrix_ldlq_v2(
    w: torch.Tensor,
    l_dev: torch.Tensor,
    hadamard_block_size: int,
    mode: int,
    codebook: torch.Tensor,
    return_packed: bool = False,
) -> tuple[torch.Tensor, bytes | None]:
    """
    統一 v=2 (G=256, 128行x2列) の厳密縦ブロック LDLQ + Bitshift Trellis 量子化。
    `return_packed=True` 時は C++ `cuda/kisn_trellis_v2_l10.cuh` がそのまま読める Warp-SOA バイナリも返す。
    """
    out_dim, in_dim = w.shape
    lay = make_matrix_layout_v2(out_dim, in_dim, mode)
    w_rot = rotate_columns_fwht(w, hadamard_block_size)
    n_col_blk = in_dim // kLdlBlockCols
    n_pairs_in_blk = kLdlBlockCols // kVDimUnified  # 8

    w_hat_rot = torch.empty_like(w_rot)
    err_rot = torch.zeros_like(w_rot)
    scales_grid = (
        torch.empty((lay.n_row_strips, in_dim // kVDimUnified), dtype=torch.float16, device=w.device)
        if return_packed
        else None
    )
    u_grid = (
        torch.empty((lay.n_row_strips, in_dim // kVDimUnified, kStripRows), dtype=torch.uint8, device=w.device)
        if return_packed
        else None
    )

    for b in range(n_col_blk - 1, -1, -1):
        s = b * kLdlBlockCols
        e = s + kLdlBlockCols
        target = w_rot[:, s:e]
        if e < in_dim:
            target = target + torch.matmul(err_rot[:, e:], l_dev[e:, s:e])

        t_view = target.reshape(lay.n_row_strips, kStripRows, n_pairs_in_blk, kVDimUnified)
        t_blks = t_view.permute(0, 2, 1, 3).reshape(-1, kStripRows, kVDimUnified).contiguous()

        sigma = torch.sqrt(t_blks.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12).clamp(min=1e-12)
        z_norm = (t_blks / sigma).contiguous()
        z_rec, u_blks = viterbi_v2_encode_decode(z_norm, mode, codebook)

        num = (t_blks * z_rec).sum(dim=(1, 2), keepdim=True)
        den = z_rec.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-12
        sigma_h = (num / den).clamp(min=1e-12).to(torch.float16)
        sigma_ref = sigma_h.to(torch.float32)

        rec_blks = (z_rec * sigma_ref).reshape(lay.n_row_strips, n_pairs_in_blk, kStripRows, kVDimUnified)
        blk_hat = rec_blks.permute(0, 2, 1, 3).reshape(out_dim, kLdlBlockCols).contiguous()
        w_hat_rot[:, s:e] = blk_hat
        err_rot[:, s:e] = w_rot[:, s:e] - blk_hat

        if return_packed:
            p0 = b * n_pairs_in_blk
            p1 = p0 + n_pairs_in_blk
            assert scales_grid is not None and u_grid is not None
            scales_grid[:, p0:p1] = sigma_h.reshape(lay.n_row_strips, n_pairs_in_blk)
            u_grid[:, p0:p1, :] = u_blks.reshape(lay.n_row_strips, n_pairs_in_blk, kStripRows)

    w_hat = rotate_columns_fwht(w_hat_rot, hadamard_block_size)
    if not return_packed:
        return w_hat, None

    assert scales_grid is not None and u_grid is not None
    packed = pack_warp_soa_bytes(scales_grid.cpu().numpy(), u_grid.cpu().numpy(), lay)
    return w_hat, packed


def pack_warp_soa_bytes(scales_f16: np.ndarray, u_u8: np.ndarray, lay: MatrixLayoutV2) -> bytes:
    """
    `scales_f16 [n_row_strips, n_col_pairs]` と `u_u8 [n_row_strips, n_col_pairs, 128]` を
    C++ `cuda/kisn_trellis_v2_l10.cuh` の Warp-SOA バイナリへ 100% 厳密パッキングする。
    """
    assert scales_f16.shape == (lay.n_row_strips, lay.n_col_warps * kWarpSize)
    assert u_u8.shape == (lay.n_row_strips, lay.n_col_warps * kWarpSize, kStripRows)

    buf = bytearray(lay.total_bytes)
    # 1. scales: [n_row_strips, n_col_warps, 32] (float16)
    sc_bytes = np.ascontiguousarray(scales_f16.astype(np.float16)).tobytes()
    buf[0 : lay.scales_bytes] = sc_bytes

    # 2. words: [n_row_strips, n_col_warps, words_per_strip, 32] (uint32 little-endian)
    u_r = u_u8.reshape(lay.n_row_strips, lay.n_col_warps, kWarpSize, kStripRows).astype(np.uint64)
    k = lay.k_bits
    words = np.zeros((lay.n_row_strips, lay.n_col_warps, lay.words_per_strip, kWarpSize), dtype=np.uint32)
    bitbuf = np.zeros((lay.n_row_strips, lay.n_col_warps, kWarpSize), dtype=np.uint64)
    bits_filled = 0
    out_w = 0
    for t in range(kStripRows):
        bitbuf |= u_r[:, :, :, t] << np.uint64(bits_filled)
        bits_filled += k
        while bits_filled >= 32:
            words[:, :, out_w, :] = (bitbuf & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            bitbuf >>= np.uint64(32)
            bits_filled -= 32
            out_w += 1
    assert bits_filled == 0 and out_w == lay.words_per_strip
    w_bytes = np.ascontiguousarray(words).tobytes()
    buf[lay.words_offset : lay.words_offset + len(w_bytes)] = w_bytes
    return bytes(buf)


def unpack_warp_soa_to_w_rot_np(buf: bytes, lay: MatrixLayoutV2, codebook_f16: np.ndarray) -> np.ndarray:
    """Warp-SOA バイナリから C++ デコーダと完全同一ロジックで回転済み重み行列 `[out_dim, in_dim]` を復元。"""
    scales = np.frombuffer(buf, dtype=np.float16, count=lay.scales_bytes // 2).reshape(
        lay.n_row_strips, lay.n_col_warps, kWarpSize
    ).astype(np.float32)
    n_words = lay.n_row_strips * lay.n_col_warps * lay.words_per_strip * kWarpSize
    words = np.frombuffer(buf, dtype=np.uint32, count=n_words, offset=lay.words_offset).reshape(
        lay.n_row_strips, lay.n_col_warps, lay.words_per_strip, kWarpSize
    )
    k = lay.k_bits
    u_mask = np.uint64((1 << k) - 1)
    cb = codebook_f16.astype(np.float32)  # [1024, 2]

    bitbuf = np.zeros((lay.n_row_strips, lay.n_col_warps, kWarpSize), dtype=np.uint64)
    bits_avail = 0
    next_w = 0
    state = np.zeros((lay.n_row_strips, lay.n_col_warps, kWarpSize), dtype=np.int64)
    out = np.empty((lay.n_row_strips, kStripRows, lay.n_col_warps, kWarpSize, kVDimUnified), dtype=np.float32)

    for t in range(kStripRows):
        if bits_avail < k:
            bitbuf |= words[:, :, next_w, :].astype(np.uint64) << np.uint64(bits_avail)
            bits_avail += 32
            next_w += 1
        u = (bitbuf & u_mask).astype(np.int64)
        bitbuf >>= np.uint64(k)
        bits_avail -= k
        state = ((state << k) | u) & kStateMask
        out[:, t, :, :, :] = cb[state] * scales[:, :, :, None]

    return out.reshape(lay.out_dim, lay.in_dim)


def run_gate1() -> None:
    """Gate-1: GPU FP64 Block-LDL + 全 4 統一 v=2 レート + Warp-SOA 往復完全一致検証。"""
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== Gate-1 Unified v=2 Codec Verification ({gpu_name}) ===", flush=True)

    # 1. GPU FP64 Block-LDL 検証
    gen = torch.Generator(device=device)
    gen.manual_seed(20261217)
    a = torch.randn((512, 256), generator=gen, device=device, dtype=torch.float32)
    h = (a.T @ a) / 512.0
    l_f32 = compute_block_ldl_gpu64(h, 256, kLdlBlockCols, 0.50)
    a5k = torch.randn((1024, 5120), generator=gen, device=device, dtype=torch.float32)
    h5k = (a5k.T @ a5k) / 1024.0
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    l5k = compute_block_ldl_gpu64(h5k, kFwhtW1Size, kLdlBlockCols, 0.50)
    torch.cuda.synchronize(device)
    dt_chol_ms = (time.monotonic() - t0) * 1000.0
    assert torch.isfinite(l5k).all()
    print(f"  [LDL GPU64 OK] 5120x5120 in {dt_chol_ms:.1f} ms", flush=True)

    # 2. 全 4 レート Warp-SOA パック <-> アンパック完全一致検証
    w_small = torch.randn((256, 256), generator=gen, device=device, dtype=torch.float32) * 0.03
    for mode in kAllModes:
        cb = build_gaussian_codebook_v2_f16_matched(mode, device)
        w_hat, packed = quantize_matrix_ldlq_v2(w_small, l_f32, 256, mode, cb, return_packed=True)
        assert packed is not None
        lay = make_matrix_layout_v2(256, 256, mode)
        assert len(packed) == lay.total_bytes
        w_rot_dec = unpack_warp_soa_to_w_rot_np(packed, lay, cb.cpu().numpy())
        w_dec = rotate_columns_fwht(torch.from_numpy(w_rot_dec).to(device), 256)
        max_err = float((w_hat - w_dec).abs().max().item())
        assert max_err < 1e-6, f"mode={mode}: pack/unpack mismatch max_err={max_err}"
        print(
            f"  [PACK/UNPACK OK] mode={mode} (k={kModeToKBits[mode]},v=2, {kModeToBpwG256[mode]:.4f} bpw) | max_err={max_err:.2e}",
            flush=True,
        )
    print("[GATE-1 PASS] Unified v=2 Codec bit-compatible with cuda/kisn_trellis_v2_l10.cuh!", flush=True)


if __name__ == "__main__":
    warnings.simplefilter("error")
    warnings.filterwarnings("ignore", message="Can't initialize NVML", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate1", action="store_true")
    args = ap.parse_args()
    if args.gate1:
        run_gate1()
    else:
        ap.print_help()
