// SPDX-License-Identifier: MIT
// ============================================================================
// KISN Bitshift Trellis L=10 統一 v=2 混合レート推論カーネルヘッダ
// (NVIDIA GB10 sm_121a / Tesla V100 sm_70 共通)
//
// このファイルの責務 (Responsibility):
//   1. `1.00b (k=2,v=2) / 1.50b (k=3,v=2) / 2.00b (k=4,v=2) / 2.50b (k=5,v=2)`
//      の全 4 レートを **共通の 2D VQ 縦ストリップ形状 (128 行 x 2 列 = 256 要素)** で統一し、
//      10-bit シフトレジスタ (`state = ((state << k) | u) & 1023`) + 4 KiB Shared Memory
//      `__half2` LUT により O(1) 復号しながら GEMV を実行する。
//   2. 全レートが同一の `n_row_strips / n_col_warps` を持つため、DeepSeek-V4.1-Flash の
//      Top-6 エキスパートが互いに異なるビットレートであっても **1 回のカーネル起動**
//      (`grid.z = top_k`) でゼロ分岐・ゼロ atomicAdd 並列実行できる。
//   3. FWHT1024 (5120 = 5 * 1024) および FWHT256 (2304 = 9 * 256) の高速直交回転を提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - オフラインエンコード (encoder/ 側の責務)。
// ============================================================================

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace kisn_trellis {

// ============================================================================
// フォーマット定数（単位・制約明記）
// ============================================================================
constexpr int kStateBitsL = 10;
constexpr int kNumStates = 1 << kStateBitsL;     // 1,024 状態
constexpr uint32_t kStateMask = kNumStates - 1;  // 0x3FF
constexpr int kVDimUnified = 2;                  // 全 4 レート共通の 2D VQ 次元
constexpr int kStripRows = 128;                  // 128 行 x 2 列 = 256 要素 + FP16 スケール 1 個
constexpr int kGroupElems = kStripRows * kVDimUnified;  // 256 要素/ストリップ (0.0625 bpw ヘッダ)
constexpr int kWarpSize = 32;
constexpr int kGemvWarpsPerBlock = 4;            // 128 threads/block (高占有率・省共有メモリ)
constexpr int kGemvThreadsPerBlock = kGemvWarpsPerBlock * kWarpSize;
constexpr int kTileRows = 8;                     // 8 行一括転置縮約でシャッフルを 20x 削減
constexpr int kTileStride = 33;                  // 32 + 1 パディング: 転置読出も完全バンク競合ゼロ
constexpr int kTargetGridBlocks = 144;           // GB10 (48 SM) x 3 blocks/SM

// モード識別子 (1 バイトでエキスパート別混合レートを指定、全レート v=2 統一)
constexpr uint8_t kMode1p00Bit = 10;  // k=2, v=2, 8 words + 1 half = 34 B/256 (1.0625 bpw)
constexpr uint8_t kMode1p50Bit = 15;  // k=3, v=2, 12 words + 1 half = 50 B/256 (1.5625 bpw)
constexpr uint8_t kMode2p00Bit = 20;  // k=4, v=2, 16 words + 1 half = 66 B/256 (2.0625 bpw)
constexpr uint8_t kMode2p50Bit = 25;  // k=5, v=2, 20 words + 1 half = 82 B/256 (2.5625 bpw)

constexpr int kNumRateModes = 4;

inline int mode_to_rate_idx(uint8_t mode) {
    if (mode == kMode1p00Bit) return 0;
    if (mode == kMode1p50Bit) return 1;
    if (mode == kMode2p00Bit) return 2;
    return 3;
}

inline int mode_to_k_bits(uint8_t mode) {
    if (mode == kMode1p00Bit) return 2;
    if (mode == kMode1p50Bit) return 3;
    if (mode == kMode2p00Bit) return 4;
    return 5;
}

inline double mode_to_rate_bits(uint8_t mode) {
    return 0.5 * static_cast<double>(mode_to_k_bits(mode));
}

// 1 枚の量子化行列 [out_dim, in_dim] のバイトレイアウト記述子 (Warp-SOA)
//   [0 .. scales_bytes): __half scales[n_row_strips][n_col_warps][32]
//   [words_offset .. total_bytes): uint32_t words[n_row_strips][n_col_warps][words_per_strip][32]
struct TrellisMatrixLayout {
    int out_dim;
    int in_dim;
    uint8_t mode;
    int k_bits;           // 2 / 3 / 4 / 5
    int v_dim;            // 常に 2
    int strip_rows;       // 常に 128
    int n_row_strips;     // out_dim / 128 (W1/W3=18, W2=40)
    int n_col_warps;      // (in_dim / 2) / 32 (W1/W3=80, W2=36)
    int words_per_strip;  // (128 * k_bits) / 32 = 8 / 12 / 16 / 20
    size_t scales_bytes;
    size_t words_offset;  // 128 バイト境界アライン済み
    size_t total_bytes;
};

inline TrellisMatrixLayout make_matrix_layout(int out_dim, int in_dim, uint8_t mode) {
    TrellisMatrixLayout lay{};
    lay.out_dim = out_dim;
    lay.in_dim = in_dim;
    lay.mode = mode;
    lay.k_bits = mode_to_k_bits(mode);
    lay.v_dim = kVDimUnified;
    lay.strip_rows = kStripRows;
    lay.n_row_strips = out_dim / kStripRows;
    lay.n_col_warps = (in_dim / kVDimUnified) / kWarpSize;
    lay.words_per_strip = (kStripRows * lay.k_bits) / 32;
    lay.scales_bytes = static_cast<size_t>(lay.n_row_strips) * static_cast<size_t>(lay.n_col_warps) *
                       static_cast<size_t>(kWarpSize) * sizeof(__half);
    lay.words_offset = (lay.scales_bytes + 127u) & ~static_cast<size_t>(127u);
    const size_t words_bytes = static_cast<size_t>(lay.n_row_strips) * static_cast<size_t>(lay.n_col_warps) *
                               static_cast<size_t>(lay.words_per_strip) * static_cast<size_t>(kWarpSize) * sizeof(uint32_t);
    lay.total_bytes = (lay.words_offset + words_bytes + 127u) & ~static_cast<size_t>(127u);
    return lay;
}

// 4 レート分の LUT を 1 枚の連続 GPU バッファ [4][1024] (__half2) に保持する
struct TrellisLutTable {
    __half2* d_luts[kNumRateModes];  // index 0:1.0b, 1:1.5b, 2:2.0b, 3:2.5b
};

// ============================================================================
// 決定論的 SplitMix64 2D ガウスコードブック構築 (Python エンコーダと完全ビット一致)
// ============================================================================
inline double host_erfinv(double y) {
    const double sgn = (y < 0.0) ? -1.0 : 1.0;
    const double ay = std::fabs(y);
    constexpr double kA = 0.147;
    const double ln1my2 = std::log(1.0 - ay * ay);
    const double t1 = 2.0 / (M_PI * kA) + 0.5 * ln1my2;
    double x = sgn * std::sqrt(std::sqrt(t1 * t1 - ln1my2 / kA) - t1);
    const double kTwoOverSqrtPi = 2.0 / std::sqrt(M_PI);
    for (int it = 0; it < 4; ++it) {
        const double err = std::erf(x) - y;
        const double deriv = kTwoOverSqrtPi * std::exp(-x * x);
        x -= err / deriv;
    }
    return x;
}

inline std::vector<__half> build_gaussian_codebook_f16(int v_dim, double rate_bits_per_dim) {
    std::vector<double> raw(static_cast<size_t>(kNumStates) * static_cast<size_t>(v_dim));
    double sum_sq = 0.0;
    for (int d = 0; d < v_dim; ++d) {
        const uint64_t seed_off = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(d + 1);
        for (int s = 0; s < kNumStates; ++s) {
            uint64_t x = static_cast<uint64_t>(s) + seed_off;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31);
            const double u = (static_cast<double>(x >> 11) + 0.5) / static_cast<double>(1ULL << 53);
            const double val = std::sqrt(2.0) * host_erfinv(2.0 * u - 1.0);
            raw[static_cast<size_t>(s) * static_cast<size_t>(v_dim) + static_cast<size_t>(d)] = val;
            sum_sq += val * val;
        }
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(raw.size()));
    const double rd_radius = std::sqrt(std::max(0.5, 1.0 - std::pow(2.0, -2.0 * rate_bits_per_dim)));
    std::vector<__half> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        out[i] = __float2half(static_cast<float>((raw[i] / rms) * rd_radius));
    }
    return out;
}

// ============================================================================
// 高速直交 Walsh-Hadamard 回転カーネル (FWHT256 / FWHT1024, 自己逆変換)
// ============================================================================
template <int kBlockSize>
__global__ void kernel_fwht_f32(const float* __restrict__ x_in, float* __restrict__ x_out, int n_cols) {
    __shared__ float s_buf[kBlockSize];
    const int blk_per_row = n_cols / kBlockSize;
    const int row = blockIdx.x / blk_per_row;
    const int b_id = blockIdx.x % blk_per_row;
    const int tid = threadIdx.x;  // blockDim.x = kBlockSize / 2
    const int base = row * n_cols + b_id * kBlockSize;

    s_buf[tid] = x_in[base + tid];
    s_buf[tid + kBlockSize / 2] = x_in[base + tid + kBlockSize / 2];
    __syncthreads();

    for (int stride = 1; stride < kBlockSize; stride <<= 1) {
        const int pair_group = tid / stride;
        const int offset = tid % stride;
        const int idx_a = pair_group * (2 * stride) + offset;
        const int idx_b = idx_a + stride;
        const float a = s_buf[idx_a];
        const float b = s_buf[idx_b];
        __syncthreads();
        s_buf[idx_a] = a + b;
        s_buf[idx_b] = a - b;
        __syncthreads();
    }

    const float inv_sqrt = rsqrtf(static_cast<float>(kBlockSize));
    x_out[base + tid] = s_buf[tid] * inv_sqrt;
    x_out[base + tid + kBlockSize / 2] = s_buf[tid + kBlockSize / 2] * inv_sqrt;
}

// ============================================================================
// 8 行一括転置縮約 (20x シャッフル削減 + バンク競合ゼロ)
//   (r_id + 8 * c_grp + j) % 32 は {0..31} の全単射であり 32 バンク完全無競合。
// ============================================================================
__device__ __forceinline__ void reduce_tile8_to_sy(
    float s_tile_w[kTileRows][kTileStride],
    float* __restrict__ s_y_w,
    int t_base,
    int lane) {
    __syncwarp();
    const int r_id = lane >> 2;   // 0..7
    const int c_grp = lane & 3;   // 0..3
    const int c_off = c_grp * 8;
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum += s_tile_w[r_id][c_off + j];
    }
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
    if (c_grp == 0) {
        s_y_w[t_base + r_id] += sum;
    }
}

// 4-byte 境界の __half2 Shared Memory LUT 参照 (64-bit float2 よりバンク競合半減)
__device__ __forceinline__ float trellis_lut2_dot(
    uint32_t state,
    const __half2* __restrict__ s_lut_h2,
    float xs0,
    float xs1) {
    const float2 p = __half22float2(s_lut_h2[state]);
    return fmaf(p.x, xs0, p.y * xs1);
}

// ============================================================================
// コア 1 ストリップ復号・積和インラインデバイス関数 (kBits = 2 / 3 / 4 / 5, v=2)
// ============================================================================
template <int kBits>
__device__ __forceinline__ void decode_col_warp_v2(
    const uint32_t* __restrict__ w_base,
    const __half2* __restrict__ s_lut_h2,
    float s_tile_w[kTileRows][kTileStride],
    float* __restrict__ s_y_w,
    float xs0,
    float xs1,
    int lane) {
    constexpr uint32_t kUMask = (1u << kBits) - 1u;
    uint32_t state = 0u;

    if constexpr (kBits == 2) {
        // 1.00b: 128 行 = 8 ワード (1 ワード = 16 行 = 2 タイル x 8 行)
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t w = __ldg(&w_base[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const uint32_t u = w & kUMask;
                    w >>= 2;
                    state = ((state << 2) | u) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, wi * 16 + q * 8, lane);
            }
        }
    } else if constexpr (kBits == 3) {
        // 1.50b: 128 行 = 12 ワード = 4 ブロック x (3 ワード = 32 行 = 4 タイル x 8 行)
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t w0 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t w1 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t w2 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t chunks[4] = {
                w0,
                __funnelshift_r(w0, w1, 24),
                __funnelshift_r(w1, w2, 16),
                w2 >> 8,
            };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t bits = chunks[q];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const uint32_t u = bits & kUMask;
                    bits >>= 3;
                    state = ((state << 3) | u) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, blk * 32 + q * 8, lane);
            }
        }
    } else if constexpr (kBits == 4) {
        // 2.00b: 128 行 = 16 ワード (1 ワード = 8 行 = 1 タイル、funnelshift 完全ゼロ!)
        for (int wi = 0; wi < 16; ++wi) {
            uint32_t w = __ldg(&w_base[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint32_t u = w & kUMask;
                w >>= 4;
                state = ((state << 4) | u) & kStateMask;
                s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
            }
            reduce_tile8_to_sy(s_tile_w, s_y_w, wi * 8, lane);
        }
    } else {
        // 2.50b (kBits == 5): 128 行 = 20 ワード = 4 ブロック x (5 ワード = 32 行)
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t w0 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 0) * kWarpSize + lane]);
            const uint32_t w1 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 1) * kWarpSize + lane]);
            const uint32_t w2 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 2) * kWarpSize + lane]);
            const uint32_t w3 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 3) * kWarpSize + lane]);
            const uint32_t w4 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 4) * kWarpSize + lane]);
            const uint32_t subs[8] = {
                w0,
                __funnelshift_r(w0, w1, 20),
                w1 >> 8,
                __funnelshift_r(w1, w2, 28),
                __funnelshift_r(w2, w3, 16),
                w3 >> 4,
                __funnelshift_r(w3, w4, 24),
                w4 >> 12,
            };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b_lo = subs[q * 2 + 0];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t u = b_lo & kUMask;
                    b_lo >>= 5;
                    state = ((state << 5) | u) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
                }
                uint32_t b_hi = subs[q * 2 + 1];
                #pragma unroll
                for (int dt = 4; dt < 8; ++dt) {
                    const uint32_t u = b_hi & kUMask;
                    b_hi >>= 5;
                    state = ((state << 5) | u) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, blk * 32 + q * 8, lane);
            }
        }
    }
}

// ============================================================================
// 2 列同時復号 (2-way ILP) 積和デバイス関数 (kBits = 2 / 3 / 4 / 5, v=2)
//   - 1 スレッドが隣接する 2 本の列ストリップ (state_a, state_b) をロックステップで
//     同時復号し、`prod_a + prod_b` を合算してから 1 回だけ `s_tile` 縮約する。
//   - これにより Shared Memory 転置・シャッフル縮約コストをちょうど 1/2 に削減し、
//     128 段シフトレジスタ直列依存のレイテンシを 2-way ILP で隠蔽する。
// ============================================================================
__device__ __forceinline__ float trellis_lut2_dot2(
    uint32_t state_a,
    uint32_t state_b,
    const __half2* __restrict__ s_lut_h2,
    float xs0_a,
    float xs1_a,
    float xs0_b,
    float xs1_b) {
    const float2 pa = __half22float2(s_lut_h2[state_a]);
    const float2 pb = __half22float2(s_lut_h2[state_b]);
    return fmaf(pa.x, xs0_a, fmaf(pa.y, xs1_a, fmaf(pb.x, xs0_b, pb.y * xs1_b)));
}

template <int kBits>
__device__ __forceinline__ void decode_2col_warps_v2(
    const uint32_t* __restrict__ w_base0,
    const uint32_t* __restrict__ w_base1,
    const __half2* __restrict__ s_lut_h2,
    float s_tile_w[kTileRows][kTileStride],
    float* __restrict__ s_y_w,
    float xs0_a,
    float xs1_a,
    float xs0_b,
    float xs1_b,
    int lane) {
    constexpr uint32_t kUMask = (1u << kBits) - 1u;
    uint32_t state_a = 0u;
    uint32_t state_b = 0u;

    if constexpr (kBits == 2) {
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t wa = __ldg(&w_base0[static_cast<size_t>(wi) * kWarpSize + lane]);
            uint32_t wb = __ldg(&w_base1[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const uint32_t ua = wa & kUMask; wa >>= 2;
                    const uint32_t ub = wb & kUMask; wb >>= 2;
                    state_a = ((state_a << 2) | ua) & kStateMask;
                    state_b = ((state_b << 2) | ub) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, wi * 16 + q * 8, lane);
            }
        }
    } else if constexpr (kBits == 3) {
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t a0 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t a1 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t a2 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t b0 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t b1 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t b2 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t ca[4] = {a0, __funnelshift_r(a0, a1, 24), __funnelshift_r(a1, a2, 16), a2 >> 8};
            const uint32_t cb[4] = {b0, __funnelshift_r(b0, b1, 24), __funnelshift_r(b1, b2, 16), b2 >> 8};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t ba = ca[q];
                uint32_t bb = cb[q];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const uint32_t ua = ba & kUMask; ba >>= 3;
                    const uint32_t ub = bb & kUMask; bb >>= 3;
                    state_a = ((state_a << 3) | ua) & kStateMask;
                    state_b = ((state_b << 3) | ub) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, blk * 32 + q * 8, lane);
            }
        }
    } else if constexpr (kBits == 4) {
        // 2 ワード同時先読みでグローバルメモリ発行レイテンシも隠蔽
        for (int wi = 0; wi < 16; wi += 2) {
            uint32_t wa0 = __ldg(&w_base0[static_cast<size_t>(wi + 0) * kWarpSize + lane]);
            uint32_t wb0 = __ldg(&w_base1[static_cast<size_t>(wi + 0) * kWarpSize + lane]);
            uint32_t wa1 = __ldg(&w_base0[static_cast<size_t>(wi + 1) * kWarpSize + lane]);
            uint32_t wb1 = __ldg(&w_base1[static_cast<size_t>(wi + 1) * kWarpSize + lane]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint32_t ua = wa0 & kUMask; wa0 >>= 4;
                const uint32_t ub = wb0 & kUMask; wb0 >>= 4;
                state_a = ((state_a << 4) | ua) & kStateMask;
                state_b = ((state_b << 4) | ub) & kStateMask;
                s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
            }
            reduce_tile8_to_sy(s_tile_w, s_y_w, (wi + 0) * 8, lane);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint32_t ua = wa1 & kUMask; wa1 >>= 4;
                const uint32_t ub = wb1 & kUMask; wb1 >>= 4;
                state_a = ((state_a << 4) | ua) & kStateMask;
                state_b = ((state_b << 4) | ub) & kStateMask;
                s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
            }
            reduce_tile8_to_sy(s_tile_w, s_y_w, (wi + 1) * 8, lane);
        }
    } else {
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t a0 = __ldg(&w_base0[static_cast<size_t>(blk * 5 + 0) * kWarpSize + lane]);
            const uint32_t a1 = __ldg(&w_base0[static_cast<size_t>(blk * 5 + 1) * kWarpSize + lane]);
            const uint32_t a2 = __ldg(&w_base0[static_cast<size_t>(blk * 5 + 2) * kWarpSize + lane]);
            const uint32_t a3 = __ldg(&w_base0[static_cast<size_t>(blk * 5 + 3) * kWarpSize + lane]);
            const uint32_t a4 = __ldg(&w_base0[static_cast<size_t>(blk * 5 + 4) * kWarpSize + lane]);
            const uint32_t b0 = __ldg(&w_base1[static_cast<size_t>(blk * 5 + 0) * kWarpSize + lane]);
            const uint32_t b1 = __ldg(&w_base1[static_cast<size_t>(blk * 5 + 1) * kWarpSize + lane]);
            const uint32_t b2 = __ldg(&w_base1[static_cast<size_t>(blk * 5 + 2) * kWarpSize + lane]);
            const uint32_t b3 = __ldg(&w_base1[static_cast<size_t>(blk * 5 + 3) * kWarpSize + lane]);
            const uint32_t b4 = __ldg(&w_base1[static_cast<size_t>(blk * 5 + 4) * kWarpSize + lane]);
            const uint32_t sa[8] = {
                a0, __funnelshift_r(a0, a1, 20), a1 >> 8, __funnelshift_r(a1, a2, 28),
                __funnelshift_r(a2, a3, 16), a3 >> 4, __funnelshift_r(a3, a4, 24), a4 >> 12,
            };
            const uint32_t sb[8] = {
                b0, __funnelshift_r(b0, b1, 20), b1 >> 8, __funnelshift_r(b1, b2, 28),
                __funnelshift_r(b2, b3, 16), b3 >> 4, __funnelshift_r(b3, b4, 24), b4 >> 12,
            };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t al = sa[q * 2 + 0];
                uint32_t bl = sb[q * 2 + 0];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t ua = al & kUMask; al >>= 5;
                    const uint32_t ub = bl & kUMask; bl >>= 5;
                    state_a = ((state_a << 5) | ua) & kStateMask;
                    state_b = ((state_b << 5) | ub) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
                }
                uint32_t ah = sa[q * 2 + 1];
                uint32_t bh = sb[q * 2 + 1];
                #pragma unroll
                for (int dt = 4; dt < 8; ++dt) {
                    const uint32_t ua = ah & kUMask; ah >>= 5;
                    const uint32_t ub = bh & kUMask; bh >>= 5;
                    state_a = ((state_a << 5) | ua) & kStateMask;
                    state_b = ((state_b << 5) | ub) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, blk * 32 + q * 8, lane);
            }
        }
    }
}

// ============================================================================
// DeepSeek-V4.1 公式 SwiGLU + クランプカーネル (W1/W3 出力 -> W2 入力変換)
// ============================================================================
__global__ void kernel_swiglu_clamp_f32(
    const float* __restrict__ gate_up_interleaved,  // [n_pairs * 2, ffn_dim] (偶数が W1=gate, 奇数が W3=up)
    float* __restrict__ act_out,                   // [n_pairs, ffn_dim]
    int n_pairs,
    int ffn_dim,
    float swiglu_limit) {
    const size_t total = static_cast<size_t>(n_pairs) * static_cast<size_t>(ffn_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t pair_id = idx / static_cast<size_t>(ffn_dim);
    const size_t d = idx % static_cast<size_t>(ffn_dim);
    float g = gate_up_interleaved[(pair_id * 2 + 0) * static_cast<size_t>(ffn_dim) + d];
    float u = gate_up_interleaved[(pair_id * 2 + 1) * static_cast<size_t>(ffn_dim) + d];
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    const float silu_g = g / (1.0f + expf(-g));
    act_out[idx] = silu_g * u;
}

// ============================================================================
// 単一行列 GEMV カーネル (Gate-1 検証・単体実行用、2-way ILP 対応)
// ============================================================================
template <int kBits>
__global__ void kernel_trellis_l10_gemv_soa(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ mat_buf,
    const __half2* __restrict__ lut_h2,
    float* __restrict__ y_out,
    TrellisMatrixLayout lay,
    int split_k) {
    const int s_row = blockIdx.x;
    const int sk = blockIdx.y;
    const int tok = blockIdx.z;
    if (s_row >= lay.n_row_strips) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __half2 s_lut_h2[kNumStates];                      // 4 KiB
    __shared__ float s_y[kGemvWarpsPerBlock][kStripRows];         // 2 KiB
    __shared__ float s_tile[kGemvWarpsPerBlock][kTileRows][kTileStride];  // 4.2 KiB

    for (int i = tid; i < kNumStates; i += kGemvThreadsPerBlock) {
        s_lut_h2[i] = lut_h2[i];
    }
    for (int i = tid; i < kGemvWarpsPerBlock * kStripRows; i += kGemvThreadsPerBlock) {
        s_y[i / kStripRows][i % kStripRows] = 0.0f;
    }
    __syncthreads();

    const float* x_tok = x_rot + static_cast<size_t>(tok) * static_cast<size_t>(lay.in_dim);
    const __half* scales_all = reinterpret_cast<const __half*>(mat_buf);
    const uint32_t* words_all = reinterpret_cast<const uint32_t*>(mat_buf + lay.words_offset);
    const size_t strip_warp_base = static_cast<size_t>(s_row) * static_cast<size_t>(lay.n_col_warps);

    const int cg_beg = (lay.n_col_warps * sk) / split_k;
    const int cg_end = (lay.n_col_warps * (sk + 1)) / split_k;
    const int n_cg = cg_end - cg_beg;
    const int n_pairs = n_cg >> 1;

    for (int p = warp_id; p < n_pairs; p += kGemvWarpsPerBlock) {
        const int cg0 = cg_beg + (p << 1);
        const int cg1 = cg0 + 1;
        const size_t sw0 = strip_warp_base + static_cast<size_t>(cg0);
        const size_t sw1 = strip_warp_base + static_cast<size_t>(cg1);
        const float sc0 = __half2float(__ldg(&scales_all[sw0 * kWarpSize + lane]));
        const float sc1 = __half2float(__ldg(&scales_all[sw1 * kWarpSize + lane]));
        const uint32_t* w0 = words_all + sw0 * static_cast<size_t>(lay.words_per_strip) * kWarpSize;
        const uint32_t* w1 = words_all + sw1 * static_cast<size_t>(lay.words_per_strip) * kWarpSize;
        const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&x_tok[(cg0 * kWarpSize + lane) * 2]));
        const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&x_tok[(cg1 * kWarpSize + lane) * 2]));
        decode_2col_warps_v2<kBits>(
            w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id],
            xv0.x * sc0, xv0.y * sc0, xv1.x * sc1, xv1.y * sc1, lane);
    }
    if ((n_cg & 1) && warp_id == 0) {
        const int cg = cg_end - 1;
        const size_t sw_idx = strip_warp_base + static_cast<size_t>(cg);
        const float sc = __half2float(__ldg(&scales_all[sw_idx * kWarpSize + lane]));
        const uint32_t* w_base = words_all + sw_idx * static_cast<size_t>(lay.words_per_strip) * kWarpSize;
        const float2 xv = __ldg(reinterpret_cast<const float2*>(&x_tok[(cg * kWarpSize + lane) * 2]));
        decode_col_warp_v2<kBits>(w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id], xv.x * sc, xv.y * sc, lane);
    }
    __syncthreads();

    float* y_tok = y_out + static_cast<size_t>(tok) * static_cast<size_t>(lay.out_dim) +
                   static_cast<size_t>(s_row) * static_cast<size_t>(kStripRows);
    for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < kGemvWarpsPerBlock; ++w) {
            acc += s_y[w][t];
        }
        if (split_k > 1) {
            atomicAdd(&y_tok[t], acc);
        } else {
            y_tok[t] = acc;
        }
    }
}

// ============================================================================
// Top-K 混合レート一括融合 GEMV カーネル (2-way ILP 最適化・本番推論用)
// ============================================================================
struct TrellisBatchItem {
    const float* x_rot;       // 入力ベクトル [in_dim]
    const uint8_t* mat_buf;   // Warp-SOA パック済み重み行列
    float* y_out;             // 出力ベクトル [out_dim]
    uint32_t words_offset;    // mat_buf 内の words 開始オフセット (bytes)
    uint8_t mode;             // 10 / 15 / 20 / 25
    uint8_t words_per_strip;  // 8 / 12 / 16 / 20
};

__global__ void kernel_trellis_l10_batched_mixed_v2(
    const TrellisBatchItem* __restrict__ items,
    TrellisLutTable luts,
    int out_dim,
    int in_dim,
    int split_k) {
    const int s_row = blockIdx.x;
    const int sk = blockIdx.y;
    const int item_idx = blockIdx.z;

    const int n_row_strips = out_dim / kStripRows;
    const int n_col_warps = (in_dim / kVDimUnified) / kWarpSize;
    if (s_row >= n_row_strips) return;

    const TrellisBatchItem item = items[item_idx];
    const int rate_idx = (item.mode == kMode1p00Bit) ? 0
                       : (item.mode == kMode1p50Bit) ? 1
                       : (item.mode == kMode2p00Bit) ? 2 : 3;
    const __half2* lut_h2 = luts.d_luts[rate_idx];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __half2 s_lut_h2[kNumStates];
    __shared__ float s_y[kGemvWarpsPerBlock][kStripRows];
    __shared__ float s_tile[kGemvWarpsPerBlock][kTileRows][kTileStride];

    for (int i = tid; i < kNumStates; i += kGemvThreadsPerBlock) {
        s_lut_h2[i] = lut_h2[i];
    }
    for (int i = tid; i < kGemvWarpsPerBlock * kStripRows; i += kGemvThreadsPerBlock) {
        s_y[i / kStripRows][i % kStripRows] = 0.0f;
    }
    __syncthreads();

    const __half* scales_all = reinterpret_cast<const __half*>(item.mat_buf);
    const uint32_t* words_all = reinterpret_cast<const uint32_t*>(item.mat_buf + item.words_offset);
    const size_t strip_warp_base = static_cast<size_t>(s_row) * static_cast<size_t>(n_col_warps);
    const int cg_beg = (n_col_warps * sk) / split_k;
    const int cg_end = (n_col_warps * (sk + 1)) / split_k;
    const int n_cg = cg_end - cg_beg;
    const int n_pairs = n_cg >> 1;

    for (int p = warp_id; p < n_pairs; p += kGemvWarpsPerBlock) {
        const int cg0 = cg_beg + (p << 1);
        const int cg1 = cg0 + 1;
        const size_t sw0 = strip_warp_base + static_cast<size_t>(cg0);
        const size_t sw1 = strip_warp_base + static_cast<size_t>(cg1);
        const float sc0 = __half2float(__ldg(&scales_all[sw0 * kWarpSize + lane]));
        const float sc1 = __half2float(__ldg(&scales_all[sw1 * kWarpSize + lane]));
        const uint32_t* w0 = words_all + sw0 * static_cast<size_t>(item.words_per_strip) * kWarpSize;
        const uint32_t* w1 = words_all + sw1 * static_cast<size_t>(item.words_per_strip) * kWarpSize;
        const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&item.x_rot[(cg0 * kWarpSize + lane) * 2]));
        const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&item.x_rot[(cg1 * kWarpSize + lane) * 2]));
        const float a0 = xv0.x * sc0, a1 = xv0.y * sc0;
        const float b0 = xv1.x * sc1, b1 = xv1.y * sc1;

        if (item.mode == kMode1p00Bit) {
            decode_2col_warps_v2<2>(w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id], a0, a1, b0, b1, lane);
        } else if (item.mode == kMode1p50Bit) {
            decode_2col_warps_v2<3>(w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id], a0, a1, b0, b1, lane);
        } else if (item.mode == kMode2p00Bit) {
            decode_2col_warps_v2<4>(w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id], a0, a1, b0, b1, lane);
        } else {
            decode_2col_warps_v2<5>(w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id], a0, a1, b0, b1, lane);
        }
    }
    if ((n_cg & 1) && warp_id == 0) {
        const int cg = cg_end - 1;
        const size_t sw_idx = strip_warp_base + static_cast<size_t>(cg);
        const float sc = __half2float(__ldg(&scales_all[sw_idx * kWarpSize + lane]));
        const uint32_t* w_base = words_all + sw_idx * static_cast<size_t>(item.words_per_strip) * kWarpSize;
        const float2 xv = __ldg(reinterpret_cast<const float2*>(&item.x_rot[(cg * kWarpSize + lane) * 2]));
        const float xs0 = xv.x * sc, xs1 = xv.y * sc;
        if (item.mode == kMode1p00Bit) {
            decode_col_warp_v2<2>(w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id], xs0, xs1, lane);
        } else if (item.mode == kMode1p50Bit) {
            decode_col_warp_v2<3>(w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id], xs0, xs1, lane);
        } else if (item.mode == kMode2p00Bit) {
            decode_col_warp_v2<4>(w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id], xs0, xs1, lane);
        } else {
            decode_col_warp_v2<5>(w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id], xs0, xs1, lane);
        }
    }
    __syncthreads();

    float* y_strip = item.y_out + static_cast<size_t>(s_row) * static_cast<size_t>(kStripRows);
    for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < kGemvWarpsPerBlock; ++w) {
            acc += s_y[w][t];
        }
        if (split_k > 1) {
            atomicAdd(&y_strip[t], acc);
        } else {
            y_strip[t] = acc;
        }
    }
}

inline int choose_trellis_split_k(int n_row_strips, int n_col_warps, int batch_items, int target_blocks = kTargetGridBlocks) {
    const int base_blocks = n_row_strips * batch_items;
    const int target_split = (target_blocks + base_blocks - 1) / base_blocks;
    const int max_split = std::max(1, n_col_warps / kGemvWarpsPerBlock);
    return std::max(1, std::min(target_split, max_split));
}

inline void launch_trellis_gemv_soa(
    const float* d_x_rot,
    const uint8_t* d_mat_buf,
    const __half* d_lut_f16,
    float* d_y_out,
    const TrellisMatrixLayout& lay,
    int n_tokens,
    cudaStream_t st) {
    const int split_k = choose_trellis_split_k(lay.n_row_strips, lay.n_col_warps, n_tokens);
    if (split_k > 1) {
        cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(n_tokens) * static_cast<size_t>(lay.out_dim) * sizeof(float), st);
    }
    const __half2* d_lut_h2 = reinterpret_cast<const __half2*>(d_lut_f16);
    dim3 grid(lay.n_row_strips, split_k, n_tokens);
    if (lay.mode == kMode1p00Bit) {
        kernel_trellis_l10_gemv_soa<2><<<grid, kGemvThreadsPerBlock, 0, st>>>(d_x_rot, d_mat_buf, d_lut_h2, d_y_out, lay, split_k);
    } else if (lay.mode == kMode1p50Bit) {
        kernel_trellis_l10_gemv_soa<3><<<grid, kGemvThreadsPerBlock, 0, st>>>(d_x_rot, d_mat_buf, d_lut_h2, d_y_out, lay, split_k);
    } else if (lay.mode == kMode2p00Bit) {
        kernel_trellis_l10_gemv_soa<4><<<grid, kGemvThreadsPerBlock, 0, st>>>(d_x_rot, d_mat_buf, d_lut_h2, d_y_out, lay, split_k);
    } else {
        kernel_trellis_l10_gemv_soa<5><<<grid, kGemvThreadsPerBlock, 0, st>>>(d_x_rot, d_mat_buf, d_lut_h2, d_y_out, lay, split_k);
    }
}

inline void launch_trellis_batched_mixed_v2(
    const TrellisBatchItem* d_items,
    int n_items,
    const TrellisLutTable& luts,
    int out_dim,
    int in_dim,
    cudaStream_t st,
    int target_blocks = kTargetGridBlocks) {
    const int n_row_strips = out_dim / kStripRows;
    const int n_col_warps = (in_dim / kVDimUnified) / kWarpSize;
    // バッチが十分大きければ (例: Top-6 W1+W3 = 12*18 = 216 ブロック, Top-6 W2 = 6*40 = 240 ブロック)
    // split_k == 1 となり、cudaMemset も atomicAdd も完全ゼロで動作する!
    const int split_k = choose_trellis_split_k(n_row_strips, n_col_warps, n_items, target_blocks);
    dim3 grid(n_row_strips, split_k, n_items);
    kernel_trellis_l10_batched_mixed_v2<<<grid, kGemvThreadsPerBlock, 0, st>>>(d_items, luts, out_dim, in_dim, split_k);
}

}  // namespace kisn_trellis
