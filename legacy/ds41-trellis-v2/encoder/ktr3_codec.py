#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KTR3 Universal Block-Mixed Bitshift Trellis (L=10, v=2, k=2..6) Codec & Encoder.

責務 (Responsibility):
  1. `1.00b (k=2) / 1.50b (k=3) / 2.00b (k=4) / 2.50b (k=5) / 3.00b (k=6)` および
     `0b (mode=0, ブロック削除)` の全 6 モードに対応した 256 ニューロンブロック単位の
     Warp-SOA パック/アンパックと CUDA Viterbi エンコーダを提供する。
  2. DeepSeek-V4.1-Flash (`D=5120, M=2304, 9x256, FWHT1024/256`) と
     Kimi-K3.1-Pro (`D=3584, M=3072, 12x256, FWHT64/256`) の両方を同一の `KTR3`
     バイナリ構造 (`32 KiB` 層ヘッダ + `256 B` エキスパートブロック表 + 128 B 整列サブ行列)
     で統一的に扱う。
  3. ニューロンを校正活性エネルギー降順へ恒等置換 (W1 行, W3 行, W2 列を同時置換) して
     256 ニューロンブロックへ整列し、コールド末尾の削減分でホット先頭を高ビット化する。

ここでは扱わないこと (Out of Scope):
  - `llama-server` ランタイム推論 (`runtime/` 側の責務)。
  - 公開済み `KISNnoichigeki` / `ds41-trellis-v2` への無検証上書き。
"""

from __future__ import annotations

import argparse
import ctypes
import math
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# ============================================================================
# フォーマット・ハードウェア定数（単位付き、C++ kisn_trellis_v3_l10.cuh と厳密一致）
# ============================================================================
kStateBitsL: int = 10
kNumStates: int = 1 << kStateBitsL              # 1,024 状態
kStateMask: int = kNumStates - 1                # 0x3FF
kVDimUnified: int = 2                           # 全レート共通 2D VQ 次元 [elems/step]
kStripRows: int = 128                           # 縦ストリップ行数 [rows]
kGroupElems: int = kStripRows * kVDimUnified    # 256 要素/ストリップ
kBlockNeurons: int = 256                        # KTR3 1 ブロック幅 [neurons]
kMaxBlocksPerExpert: int = 16                   # 最大 16 ブロック (DS41=9, Kimi=12)
kKtr3MaxExperts: int = 1024                     # 最大 1,024 エキスパート (DS41=384, Kimi=896)
kWarpSize: int = 32
kAlignBytes: int = 128                          # 全サブセクション 128 B 整列 [bytes]
kLdlBlockCols: int = 16                         # 縦ブロック LDLQ 幅 [columns]
kCudaScratchChunkBlocks: int = 512              # backptr [512, 128, 1024] = 64 MiB (GB10 ライブ併走安全枠)

kKtr3FileMagic: int = 0x4B545233                # "KTR3"
kKtr3FileVersion: int = 3
kKtr3LayerHeaderBytes: int = 32768              # 32 KiB 固定層ヘッダ [bytes]
kKtr3ExpertHeaderBytes: int = 256               # 256 B 固定エキスパートヘッダ [bytes]
kKtr3PrunedOffset: int = 0xFFFFFFFF

# 全 6 モード定義 (0 = 削除/スキップ, 10..30 = 1.0b..3.0b)
kModePruned0Bit: int = 0
kMode1p00Bit: int = 10
kMode1p50Bit: int = 15
kMode2p00Bit: int = 20
kMode2p50Bit: int = 25
kMode3p00Bit: int = 30

kActiveModes: tuple[int, ...] = (
    kMode1p00Bit,
    kMode1p50Bit,
    kMode2p00Bit,
    kMode2p50Bit,
    kMode3p00Bit,
)
kModeToKBits: dict[int, int] = {
    kModePruned0Bit: 0,
    kMode1p00Bit: 2,
    kMode1p50Bit: 3,
    kMode2p00Bit: 4,
    kMode2p50Bit: 5,
    kMode3p00Bit: 6,
}


@dataclass(frozen=True)
class MatrixLayoutV3:
    """`kisn_trellis::TrellisMatrixLayout` と 1 バイト単位で一致するレイアウト記述子。"""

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


def make_matrix_layout_v3(out_dim: int, in_dim: int, mode: int) -> MatrixLayoutV3:
    k_bits = kModeToKBits[mode]
    assert out_dim % kStripRows == 0, f"out_dim={out_dim} must divide {kStripRows}"
    assert in_dim % (kVDimUnified * kWarpSize) == 0, f"in_dim={in_dim} must divide {kVDimUnified * kWarpSize}"
    n_row_strips = out_dim // kStripRows
    n_col_warps = (in_dim // kVDimUnified) // kWarpSize
    words_per_strip = (kStripRows * k_bits) // 32
    if mode == kModePruned0Bit:
        return MatrixLayoutV3(out_dim, in_dim, mode, 0, n_row_strips, n_col_warps, 0, 0, 0, 0)
    scales_bytes = n_row_strips * n_col_warps * kWarpSize * 2
    words_offset = (scales_bytes + (kAlignBytes - 1)) & ~(kAlignBytes - 1)
    words_bytes = n_row_strips * n_col_warps * words_per_strip * kWarpSize * 4
    total_bytes = (words_offset + words_bytes + (kAlignBytes - 1)) & ~(kAlignBytes - 1)
    return MatrixLayoutV3(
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


def ktr3_expert_bytes(hidden_dim: int, block_modes: list[int] | tuple[int, ...]) -> int:
    """KTR3 1 エキスパート (256 B ヘッダ + 非ゼロブロックの W1/W3/W2) の厳密バイト数を返す。"""
    total = kKtr3ExpertHeaderBytes
    for md in block_modes:
        if md == kModePruned0Bit:
            continue
        lay_gu = make_matrix_layout_v3(kBlockNeurons, hidden_dim, md)
        lay_dn = make_matrix_layout_v3(hidden_dim, kBlockNeurons, md)
        total += 2 * lay_gu.total_bytes + lay_dn.total_bytes
    return total


# ============================================================================
# C++ `build_gaussian_codebook_f16` と 100% ビット一致する FP16 2D ガウスコードブック
# ============================================================================
def _host_erfinv_f64(y: np.ndarray) -> np.ndarray:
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


def build_gaussian_codebook_v3_f16_matched(mode: int, device: torch.device) -> torch.Tensor:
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
# 直交 FWHT & GPU FP64 Block-LDL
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
    n_cols = int(mat.shape[-1])
    h = get_hadamard_matrix(block_size, mat.device, mat.dtype)
    return torch.matmul(mat.reshape(-1, n_cols // block_size, block_size), h).reshape(mat.shape).contiguous()


@torch.no_grad()
def compute_block_ldl_gpu32(
    h_mat: torch.Tensor,
    hadamard_block_size: int,
    col_block_size: int,
    damping_rel: float,
) -> torch.Tensor:
    """
    高速 FP32 Block-LDL (GB10 の FP64 1:64 律速を回避し 27.6x 高速化、damping=0.50 で FP64 比 rel_l2=2.1e-5)。
    万一 FP32 Cholesky が数値不安定な場合は自動で FP64 へフォールバックする。
    """
    device = h_mat.device
    h32 = h_mat.to(device=device, dtype=torch.float32)
    n_dim = int(h32.shape[0])
    n_hblk = n_dim // hadamard_block_size
    q32 = get_hadamard_matrix(hadamard_block_size, device, torch.float32)

    hq = torch.matmul(h32.reshape(n_dim, n_hblk, hadamard_block_size), q32).reshape(n_dim, n_dim)
    h_rot = torch.matmul(q32, hq.reshape(n_hblk, hadamard_block_size, n_dim)).reshape(n_dim, n_dim)
    h_rot = 0.5 * (h_rot + h_rot.T)

    mean_diag = float(torch.diagonal(h_rot).mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1.0
    h_rot.diagonal().add_(max(1e-6, damping_rel) * mean_diag)

    try:
        chol = torch.linalg.cholesky(h_rot)
    except RuntimeError:
        return compute_block_ldl_gpu64(h_mat, hadamard_block_size, col_block_size, damping_rel)

    n_blk = n_dim // col_block_size
    eye_blk = torch.eye(col_block_size, device=device, dtype=torch.float32).unsqueeze(0).expand(n_blk, -1, -1)
    c_blocks_diag = torch.stack(
        [chol[b * col_block_size : (b + 1) * col_block_size, b * col_block_size : (b + 1) * col_block_size] for b in range(n_blk)],
        dim=0,
    )
    inv_diag = torch.linalg.solve_triangular(c_blocks_diag, eye_blk, upper=False)
    c_view = chol.reshape(n_dim, n_blk, col_block_size).permute(1, 0, 2)
    l_blk = torch.bmm(c_view, inv_diag).permute(1, 0, 2).reshape(n_dim, n_dim).contiguous()
    return l_blk


@torch.no_grad()
def compute_block_ldl_gpu64(
    h_mat: torch.Tensor,
    hadamard_block_size: int,
    col_block_size: int,
    damping_rel: float,
) -> torch.Tensor:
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
# CUDA Viterbi L=10 (v=2, k=2..6 全対応)
# ============================================================================
_VITERBI_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int kStates = 1024;
constexpr int kThreads = 256;
constexpr int kStatesPerThread = kStates / kThreads;

template <int kBits>
__global__ void kernel_viterbi_l10_v2(
    const float* __restrict__ z_blocks,
    const float* __restrict__ codebook,
    uint8_t* __restrict__ backptr_scratch,
    uint8_t* __restrict__ u_out,
    float* __restrict__ z_rec,
    int n_blk,
    int n_steps) {
    const int blk = blockIdx.x;
    if (blk >= n_blk) return;
    const int tid = threadIdx.x;
    constexpr int kBranch = 1 << kBits;
    constexpr int kHighShift = 10 - kBits;
    constexpr int kUMask = kBranch - 1;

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
            const int base_pred = s >> kBits;
            float best_prev = 1e30f;
            uint8_t best_p = 0;
            #pragma unroll
            for (int p = 0; p < kBranch; ++p) {
                const float cand = dp_cur[base_pred | (p << kHighShift)];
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
        uint8_t* u_blk = u_out + static_cast<size_t>(blk) * static_cast<size_t>(n_steps);
        float* rec_blk = z_rec + static_cast<size_t>(blk) * static_cast<size_t>(n_steps) * 2;
        for (int t = n_steps - 1; t >= 0; --t) {
            u_blk[t] = static_cast<uint8_t>(cur_s & kUMask);
            rec_blk[t * 2 + 0] = s_cb0[cur_s];
            rec_blk[t * 2 + 1] = s_cb1[cur_s];
            const uint8_t p_chosen = bp_blk[static_cast<size_t>(t) * kStates + cur_s];
            cur_s = (cur_s >> kBits) | (static_cast<int>(p_chosen) << kHighShift);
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
    if (k_bits == 2) {
        kernel_viterbi_l10_v2<2><<<n_blk, kThreads, 0, st>>>(z_blocks, codebook, backptr_scratch, u_out, z_rec, n_blk, n_steps);
    } else if (k_bits == 3) {
        kernel_viterbi_l10_v2<3><<<n_blk, kThreads, 0, st>>>(z_blocks, codebook, backptr_scratch, u_out, z_rec, n_blk, n_steps);
    } else if (k_bits == 4) {
        kernel_viterbi_l10_v2<4><<<n_blk, kThreads, 0, st>>>(z_blocks, codebook, backptr_scratch, u_out, z_rec, n_blk, n_steps);
    } else if (k_bits == 5) {
        kernel_viterbi_l10_v2<5><<<n_blk, kThreads, 0, st>>>(z_blocks, codebook, backptr_scratch, u_out, z_rec, n_blk, n_steps);
    } else {
        kernel_viterbi_l10_v2<6><<<n_blk, kThreads, 0, st>>>(z_blocks, codebook, backptr_scratch, u_out, z_rec, n_blk, n_steps);
    }
    return static_cast<int>(cudaGetLastError());
}
"""

_CDLL_V3: ctypes.CDLL | None = None
_SCRATCH_V3: dict[str, torch.Tensor] = {}


def _get_viterbi_lib() -> ctypes.CDLL:
    global _CDLL_V3
    if _CDLL_V3 is None:
        maj, mn = torch.cuda.get_device_capability()
        arch = "sm_121a" if (maj, mn) == (12, 1) else f"sm_{maj}{mn}"
        so_path = Path(f"/tmp/kisn_viterbi_v3b_l10_{arch}.so")
        cu_path = Path(f"/tmp/kisn_viterbi_v3b_l10_{arch}.cu")
        nvcc_bin = "nvcc"
        if arch == "sm_121a":
            for cand in ("/usr/local/cuda-13.2/bin/nvcc", "/usr/local/cuda-13.1/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc"):
                if Path(cand).is_file():
                    nvcc_bin = cand
                    break
        if not so_path.exists():
            tmp_so = so_path.with_suffix(f".tmp.{time.monotonic_ns()}.so")
            cu_path.write_text(_VITERBI_CUDA_SRC, encoding="utf-8")
            subprocess.run(
                [nvcc_bin, "-O3", "--use_fast_math", "-std=c++17", f"-arch={arch}",
                 "-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(tmp_so)],
                check=True,
            )
            tmp_so.replace(so_path)
        lib = ctypes.CDLL(str(so_path))
        lib.viterbi_l10_v2_launch_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.viterbi_l10_v2_launch_c.restype = ctypes.c_int
        _CDLL_V3 = lib
    return _CDLL_V3


@torch.no_grad()
def viterbi_v3_encode_decode(
    z_blocks: torch.Tensor,
    mode: int,
    codebook: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_viterbi_lib()
    k_bits = kModeToKBits[mode]
    z_c = z_blocks.contiguous()
    cb_c = codebook.contiguous()
    n_blk, n_steps, v_dim = z_c.shape
    assert n_steps == kStripRows and v_dim == kVDimUnified
    device = z_c.device
    z_rec = torch.empty_like(z_c)
    u_out = torch.empty((n_blk, n_steps), dtype=torch.uint8, device=device)

    key = str(device)
    scratch = _SCRATCH_V3.get(key)
    if scratch is None:
        scratch = torch.empty((kCudaScratchChunkBlocks, kStripRows, kNumStates), dtype=torch.uint8, device=device)
        _SCRATCH_V3[key] = scratch

    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    for start in range(0, n_blk, kCudaScratchChunkBlocks):
        end = min(n_blk, start + kCudaScratchChunkBlocks)
        rc = lib.viterbi_l10_v2_launch_c(
            ctypes.c_void_p(z_c[start:end].data_ptr()),
            ctypes.c_void_p(cb_c.data_ptr()),
            ctypes.c_void_p(scratch.data_ptr()),
            ctypes.c_void_p(u_out[start:end].data_ptr()),
            ctypes.c_void_p(z_rec[start:end].data_ptr()),
            ctypes.c_int(end - start),
            ctypes.c_int(n_steps),
            ctypes.c_int(k_bits),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"viterbi_l10_v2_launch_c failed with cudaError={rc}")
    return z_rec, u_out


# ============================================================================
# Warp-SOA パック / アンパック (k=2, 3, 4, 5, 6 全対応, C++ と完全ビット一致)
# ============================================================================
def pack_matrix_warp_soa_v3(
    scales_f16: np.ndarray,
    u_symbols: np.ndarray,
    out_dim: int,
    in_dim: int,
    mode: int,
) -> bytes:
    """
    scales_f16: [n_row_strips, in_dim // 2] float16
    u_symbols:  [n_row_strips, in_dim // 2, 128] uint8
    """
    lay = make_matrix_layout_v3(out_dim, in_dim, mode)
    if mode == kModePruned0Bit:
        return b""
    k_bits = lay.k_bits
    n_rs = lay.n_row_strips
    n_cw = lay.n_col_warps
    wps = lay.words_per_strip

    sc_soa = np.ascontiguousarray(scales_f16.reshape(n_rs, n_cw, kWarpSize), dtype=np.float16)
    u_rs = np.ascontiguousarray(u_symbols.reshape(n_rs, n_cw, kWarpSize, kStripRows), dtype=np.uint64)
    words = np.zeros((n_rs, n_cw, wps, kWarpSize), dtype=np.uint32)

    if k_bits == 2:
        for wi in range(8):
            acc = np.zeros((n_rs, n_cw, kWarpSize), dtype=np.uint64)
            for dt in range(16):
                acc |= (u_rs[..., wi * 16 + dt] & 3) << np.uint64(dt * 2)
            words[:, :, wi, :] = acc.astype(np.uint32)
    elif k_bits == 3:
        for blk in range(4):
            # 32 steps x 3 bits = 96 bits -> 3 uint32 words
            acc_lo = np.zeros((n_rs, n_cw, kWarpSize), dtype=np.uint64)
            acc_hi = np.zeros((n_rs, n_cw, kWarpSize), dtype=np.uint64)
            for dt in range(32):
                bit_pos = dt * 3
                val = u_rs[..., blk * 32 + dt] & 7
                if bit_pos < 64:
                    acc_lo |= val << np.uint64(bit_pos)
                    if bit_pos + 3 > 64:
                        acc_hi |= val >> np.uint64(64 - bit_pos)
                else:
                    acc_hi |= val << np.uint64(bit_pos - 64)
            words[:, :, blk * 3 + 0, :] = (acc_lo & 0xFFFFFFFF).astype(np.uint32)
            words[:, :, blk * 3 + 1, :] = ((acc_lo >> 32) & 0xFFFFFFFF).astype(np.uint32)
            words[:, :, blk * 3 + 2, :] = (acc_hi & 0xFFFFFFFF).astype(np.uint32)
    elif k_bits == 4:
        for wi in range(16):
            acc = np.zeros((n_rs, n_cw, kWarpSize), dtype=np.uint64)
            for dt in range(8):
                acc |= (u_rs[..., wi * 8 + dt] & 15) << np.uint64(dt * 4)
            words[:, :, wi, :] = acc.astype(np.uint32)
    elif k_bits == 5:
        for blk in range(4):
            # 32 steps x 5 bits = 160 bits -> 5 uint32 words
            w_arr = [np.zeros((n_rs, n_cw, kWarpSize), dtype=np.uint64) for _ in range(5)]
            for dt in range(32):
                bp = dt * 5
                wi = bp // 32
                bo = bp % 32
                val = u_rs[..., blk * 32 + dt] & 31
                w_arr[wi] |= (val << np.uint64(bo)) & 0xFFFFFFFF
                if bo + 5 > 32:
                    w_arr[wi + 1] |= (val >> np.uint64(32 - bo)) & 0xFFFFFFFF
            for j in range(5):
                words[:, :, blk * 5 + j, :] = w_arr[j].astype(np.uint32)
    elif k_bits == 6:
        for blk in range(8):
            # 16 steps x 6 bits = 96 bits -> 3 uint32 words (C++ decode_col_warp_v2<6> と完全一致)
            w_arr = [np.zeros((n_rs, n_cw, kWarpSize), dtype=np.uint64) for _ in range(3)]
            for dt in range(16):
                bp = dt * 6
                wi = bp // 32
                bo = bp % 32
                val = u_rs[..., blk * 16 + dt] & 63
                w_arr[wi] |= (val << np.uint64(bo)) & 0xFFFFFFFF
                if bo + 6 > 32:
                    w_arr[wi + 1] |= (val >> np.uint64(32 - bo)) & 0xFFFFFFFF
            for j in range(3):
                words[:, :, blk * 3 + j, :] = w_arr[j].astype(np.uint32)
    else:
        raise ValueError(f"Unsupported k_bits={k_bits}")

    buf = bytearray(lay.total_bytes)
    sc_b = sc_soa.tobytes()
    w_b = words.tobytes()
    buf[0 : len(sc_b)] = sc_b
    buf[lay.words_offset : lay.words_offset + len(w_b)] = w_b
    return bytes(buf)


def unpack_matrix_warp_soa_v3(
    buf: bytes,
    out_dim: int,
    in_dim: int,
    mode: int,
    codebook_f16_np: np.ndarray,
) -> np.ndarray:
    """Warp-SOA バイナリを厳密に復号して回転空間重み `[out_dim, in_dim]` (float64) を返す (Gate-1 用)。"""
    lay = make_matrix_layout_v3(out_dim, in_dim, mode)
    if mode == kModePruned0Bit:
        return np.zeros((out_dim, in_dim), dtype=np.float64)
    k_bits = lay.k_bits
    n_rs = lay.n_row_strips
    n_cw = lay.n_col_warps
    wps = lay.words_per_strip

    sc = np.frombuffer(buf, dtype=np.float16, count=n_rs * n_cw * kWarpSize, offset=0).reshape(n_rs, n_cw, kWarpSize).astype(np.float64)
    words = np.frombuffer(buf, dtype=np.uint32, count=n_rs * n_cw * wps * kWarpSize, offset=lay.words_offset).reshape(n_rs, n_cw, wps, kWarpSize)

    u_dec = np.zeros((n_rs, n_cw, kWarpSize, kStripRows), dtype=np.uint32)
    u_mask = (1 << k_bits) - 1
    for t in range(kStripRows):
        bp = t * k_bits
        wi = bp // 32
        bo = bp % 32
        lo = (words[:, :, wi, :] >> bo) & u_mask
        if bo + k_bits > 32:
            hi = (words[:, :, wi + 1, :] << (32 - bo)) & u_mask
            lo = lo | hi
        u_dec[..., t] = lo

    out = np.zeros((out_dim, in_dim), dtype=np.float64)
    cb64 = codebook_f16_np.astype(np.float64)
    for rs in range(n_rs):
        r0 = rs * kStripRows
        for cw in range(n_cw):
            for lane in range(kWarpSize):
                col0 = (cw * kWarpSize + lane) * 2
                s_val = sc[rs, cw, lane]
                state = 0
                for t in range(kStripRows):
                    u = int(u_dec[rs, cw, lane, t])
                    state = ((state << k_bits) | u) & kStateMask
                    out[r0 + t, col0 + 0] = cb64[state, 0] * s_val
                    out[r0 + t, col0 + 1] = cb64[state, 1] * s_val
    return out


@torch.no_grad()
def quantize_matrix_ldlq_v3(
    w: torch.Tensor,
    l_dev: torch.Tensor,
    hadamard_block_size: int,
    mode: int,
    codebook: torch.Tensor,
    return_packed: bool = False,
) -> tuple[torch.Tensor, bytes | None]:
    """統一 v=2 (`k=2..6`) の縦ブロック LDLQ + Bitshift Trellis 量子化。"""
    out_dim, in_dim = w.shape
    if mode == kModePruned0Bit:
        return torch.zeros_like(w), (b"" if return_packed else None)
    lay = make_matrix_layout_v3(out_dim, in_dim, mode)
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
        # [n_row_strips, 128, n_pairs_in_blk, 2] -> [n_row_strips * n_pairs_in_blk, 128, 2]
        z = target.reshape(lay.n_row_strips, kStripRows, n_pairs_in_blk, kVDimUnified).permute(0, 2, 1, 3).contiguous()
        z_flat = z.reshape(-1, kStripRows, kVDimUnified)
        sigma = torch.sqrt(z_flat.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12).clamp(min=1e-12)
        z_rec, u_out = viterbi_v3_encode_decode((z_flat / sigma).contiguous(), mode, codebook)
        # 最小二乗最適スケール再適合 (trellis_v2_codec と厳密同一)
        num = (z_flat * z_rec).sum(dim=(1, 2), keepdim=True)
        den = z_rec.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-12
        sc_f16 = (num / den).clamp(min=1e-12).to(torch.float16)
        sc_f32 = sc_f16.to(torch.float32)
        q_blk = (z_rec * sc_f32).reshape(lay.n_row_strips, n_pairs_in_blk, kStripRows, kVDimUnified)
        q_blk = q_blk.permute(0, 2, 1, 3).reshape(out_dim, kLdlBlockCols).contiguous()
        w_hat_rot[:, s:e] = q_blk
        # 重要不変条件: LDLQ 誤差は必ず元の w_rot - q_blk (target - q_blk は L の多重適用で発散する!)
        err_rot[:, s:e] = w_rot[:, s:e] - q_blk
        if return_packed:
            p0 = s // kVDimUnified
            p1 = e // kVDimUnified
            scales_grid[:, p0:p1] = sc_f16.reshape(lay.n_row_strips, n_pairs_in_blk)
            u_grid[:, p0:p1, :] = u_out.reshape(lay.n_row_strips, n_pairs_in_blk, kStripRows)

    w_hat = rotate_columns_fwht(w_hat_rot, hadamard_block_size)
    packed = None
    if return_packed:
        packed = pack_matrix_warp_soa_v3(
            scales_grid.cpu().numpy(), u_grid.cpu().numpy(), out_dim, in_dim, mode
        )
    return w_hat, packed


@torch.no_grad()
def encode_ktr3_expert(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    l_w1: torch.Tensor,
    l_w2: torch.Tensor,
    block_modes: list[int],
    cbs: dict[int, torch.Tensor],
    fwht_in_size: int = 1024,
    fwht_mid_size: int = 256,
    reuse_blocks: dict[int, tuple[bytes, bytes, bytes]] | None = None,
) -> bytes:
    """
    1 エキスパート (既にエネルギー順置換済み [M, D], [M, D], [D, M]) を
    KTR3 バイナリ (256 B Ktr3ExpertHeader + 各ブロック W1/W3/W2) へエンコードする。
    reuse_blocks が渡された場合、同一モードの独立ブロック (W1/W3/W2) をビット完全再利用し、
    モードが変化したブロックのみを GPU で再量子化する。
    """
    ffn_dim, hidden_dim = w1.shape
    n_blocks = ffn_dim // kBlockNeurons
    assert len(block_modes) == n_blocks and n_blocks <= kMaxBlocksPerExpert

    bmodes_padded = [0] * kMaxBlocksPerExpert
    w1_offs = [kKtr3PrunedOffset] * kMaxBlocksPerExpert
    w3_offs = [kKtr3PrunedOffset] * kMaxBlocksPerExpert
    w2_offs = [kKtr3PrunedOffset] * kMaxBlocksPerExpert
    active_mask = 0

    w1_packed: dict[int, bytes] = {}
    w3_packed: dict[int, bytes] = {}
    w2_packed: dict[int, bytes] = {}

    # 高速化: 同一モードに属する (W1_blk, W3_blk) を一括結合して 1 回の LDLQ+Viterbi で同時量子化
    # 行同士は l_w1 に対して完全独立なため 1 ブロックずつの実行と数学的に完全一致し、SM 占有率を 6〜10 倍改善する。
    mode_to_blocks: dict[int, list[int]] = {}
    for b, md in enumerate(block_modes):
        bmodes_padded[b] = int(md)
        if md != kModePruned0Bit:
            active_mask |= (1 << b)
            if reuse_blocks is not None and b in reuse_blocks:
                p_w1, p_w3, p_w2 = reuse_blocks[b]
                w1_packed[b] = p_w1
                w3_packed[b] = p_w3
                w2_packed[b] = p_w2
            else:
                mode_to_blocks.setdefault(int(md), []).append(b)

    for md, blks in mode_to_blocks.items():
        cb = cbs[md]
        # W1 と W3 の該当ブロックを縦結合: [2 * len(blks) * 256, hidden_dim]
        rows_list = [w1[b * kBlockNeurons : (b + 1) * kBlockNeurons] for b in blks] + [
            w3[b * kBlockNeurons : (b + 1) * kBlockNeurons] for b in blks
        ]
        stacked = torch.cat(rows_list, dim=0).contiguous()
        out_dim_all, in_dim = stacked.shape
        lay_all = make_matrix_layout_v3(out_dim_all, in_dim, md)
        w_rot = rotate_columns_fwht(stacked, fwht_in_size)
        n_col_blk = in_dim // kLdlBlockCols
        n_pairs_in_blk = kLdlBlockCols // kVDimUnified
        err_rot = torch.zeros_like(w_rot)
        scales_grid = torch.empty((lay_all.n_row_strips, in_dim // kVDimUnified), dtype=torch.float16, device=stacked.device)
        u_grid = torch.empty((lay_all.n_row_strips, in_dim // kVDimUnified, kStripRows), dtype=torch.uint8, device=stacked.device)

        for cb_i in range(n_col_blk - 1, -1, -1):
            s = cb_i * kLdlBlockCols
            e = s + kLdlBlockCols
            target = w_rot[:, s:e]
            if e < in_dim:
                target = target + torch.matmul(err_rot[:, e:], l_w1[e:, s:e])
            z = target.reshape(lay_all.n_row_strips, kStripRows, n_pairs_in_blk, kVDimUnified).permute(0, 2, 1, 3).contiguous()
            z_flat = z.reshape(-1, kStripRows, kVDimUnified)
            sigma = torch.sqrt(z_flat.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-12).clamp(min=1e-12)
            z_rec, u_out = viterbi_v3_encode_decode((z_flat / sigma).contiguous(), md, cb)
            # 最小二乗最適スケール再適合 (trellis_v2_codec と厳密同一)
            num = (z_flat * z_rec).sum(dim=(1, 2), keepdim=True)
            den = z_rec.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-12
            sc_f16 = (num / den).clamp(min=1e-12).to(torch.float16)
            sc_f32 = sc_f16.to(torch.float32)
            q_blk = (z_rec * sc_f32).reshape(lay_all.n_row_strips, n_pairs_in_blk, kStripRows, kVDimUnified)
            q_blk = q_blk.permute(0, 2, 1, 3).reshape(out_dim_all, kLdlBlockCols).contiguous()
            # 重要不変条件: LDLQ 誤差は必ず元の w_rot - q_blk (target - q_blk 禁止)
            err_rot[:, s:e] = w_rot[:, s:e] - q_blk
            p0 = s // kVDimUnified
            p1 = e // kVDimUnified
            scales_grid[:, p0:p1] = sc_f16.reshape(lay_all.n_row_strips, n_pairs_in_blk)
            u_grid[:, p0:p1, :] = u_out.reshape(lay_all.n_row_strips, n_pairs_in_blk, kStripRows)

        sc_np = scales_grid.cpu().numpy()
        u_np = u_grid.cpu().numpy()
        n_b = len(blks)
        rs_per_blk = kBlockNeurons // kStripRows  # 2
        for i_b, b in enumerate(blks):
            s1 = i_b * rs_per_blk
            s3 = (n_b + i_b) * rs_per_blk
            w1_packed[b] = pack_matrix_warp_soa_v3(sc_np[s1 : s1 + rs_per_blk], u_np[s1 : s1 + rs_per_blk], kBlockNeurons, hidden_dim, md)
            w3_packed[b] = pack_matrix_warp_soa_v3(sc_np[s3 : s3 + rs_per_blk], u_np[s3 : s3 + rs_per_blk], kBlockNeurons, hidden_dim, md)

        for b in blks:
            s = b * kBlockNeurons
            e = s + kBlockNeurons
            _, p_w2 = quantize_matrix_ldlq_v3(w2[:, s:e], l_w2[s:e, s:e], fwht_mid_size, md, cb, return_packed=True)
            assert p_w2 is not None
            w2_packed[b] = p_w2

    chunks: list[bytes] = []
    cur_off = kKtr3ExpertHeaderBytes
    for b, md in enumerate(block_modes):
        if md == kModePruned0Bit:
            continue
        p_w1, p_w3, p_w2 = w1_packed[b], w3_packed[b], w2_packed[b]
        w1_offs[b] = cur_off
        cur_off += len(p_w1)
        w3_offs[b] = cur_off
        cur_off += len(p_w3)
        w2_offs[b] = cur_off
        cur_off += len(p_w2)
        chunks.extend((p_w1, p_w3, p_w2))

    # Ktr3ExpertHeader (256 B): 16B modes + 4I (n_blocks, mask, r0, r1) + 16I w1 + 16I w3 + 16I w2 + 8I pad
    hdr = struct.pack(
        "<16B4I16I16I16I8I",
        *bmodes_padded,
        n_blocks,
        active_mask,
        0,
        0,
        *w1_offs,
        *w3_offs,
        *w2_offs,
        *([0] * 8),
    )
    assert len(hdr) == kKtr3ExpertHeaderBytes
    return b"".join([hdr] + chunks)


def build_ktr3_layer_header(
    layer_idx: int,
    n_experts: int,
    hidden_dim: int,
    ffn_dim: int,
    fwht_in_size: int,
    fwht_mid_size: int,
    expert_pin_flags: list[int],
    all_block_modes: list[list[int]],
    expert_offsets: list[int],
) -> bytes:
    """C++ `TrellisLayerFileHeaderV3` (32 KiB 固定) と完全一致する層ファイルヘッダを構築する。"""
    n_blocks = ffn_dim // kBlockNeurons
    assert n_experts <= kKtr3MaxExperts and n_blocks <= kMaxBlocksPerExpert
    assert len(expert_offsets) == n_experts + 1

    buf = bytearray(kKtr3LayerHeaderBytes)
    struct.pack_into(
        "<2I8i",
        buf,
        0,
        kKtr3FileMagic,
        kKtr3FileVersion,
        layer_idx,
        n_experts,
        hidden_dim,
        ffn_dim,
        kBlockNeurons,
        n_blocks,
        fwht_in_size,
        fwht_mid_size,
    )
    off = 40
    for e in range(n_experts):
        buf[off + e] = int(expert_pin_flags[e]) & 0xFF
    off += kKtr3MaxExperts
    for e in range(n_experts):
        for b in range(n_blocks):
            buf[off + e * kMaxBlocksPerExpert + b] = int(all_block_modes[e][b]) & 0xFF
    off += kKtr3MaxExperts * kMaxBlocksPerExpert
    for e in range(n_experts + 1):
        struct.pack_into("<Q", buf, off + e * 8, int(expert_offsets[e]))
    return bytes(buf)


def run_gate1_cpu_pack_roundtrip() -> None:
    """全 5 レート (1.0b..3.0b) の Warp-SOA パック/アンパック完全ビット一致を CPU 単体検証する。"""
    rng = np.random.default_rng(20261217)
    out_dim, in_dim = 256, 512
    for md in kActiveModes:
        k_bits = kModeToKBits[md]
        n_rs = out_dim // kStripRows
        n_cols_p = in_dim // kVDimUnified
        scales = rng.uniform(0.05, 1.5, size=(n_rs, n_cols_p)).astype(np.float16)
        u_sym = rng.integers(0, 1 << k_bits, size=(n_rs, n_cols_p, kStripRows), dtype=np.uint8)
        cb_np = build_gaussian_codebook_v3_f16_matched(md, torch.device("cpu")).numpy()
        packed = pack_matrix_warp_soa_v3(scales, u_sym, out_dim, in_dim, md)
        rec = unpack_matrix_warp_soa_v3(packed, out_dim, in_dim, md, cb_np)

        # リファレンス直接シミュレーションと比較
        ref = np.zeros((out_dim, in_dim), dtype=np.float64)
        for rs in range(n_rs):
            for p in range(n_cols_p):
                s_val = float(scales[rs, p])
                st = 0
                for t in range(kStripRows):
                    st = ((st << k_bits) | int(u_sym[rs, p, t])) & kStateMask
                    ref[rs * kStripRows + t, p * 2 + 0] = float(cb_np[st, 0]) * s_val
                    ref[rs * kStripRows + t, p * 2 + 1] = float(cb_np[st, 1]) * s_val
        max_err = float(np.max(np.abs(rec - ref)))
        assert max_err == 0.0, f"mode={md} pack/unpack mismatch: max_err={max_err}"
        print(f"[GATE-1 CPU] mode={md} (k={k_bits}, {len(packed)} B): max_abs_err={max_err:.1e} PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate1", action="store_true")
    args = ap.parse_args()
    if args.gate1:
        run_gate1_cpu_pack_roundtrip()
