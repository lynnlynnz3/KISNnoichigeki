// SPDX-License-Identifier: MIT
// ============================================================================
// KISN Bitshift Trellis L=10 統一 v=2 / KTR3 ブロック混合レート推論カーネルヘッダ
// (NVIDIA GB10 sm_121a / Tesla V100 sm_70 / RTX 3090 sm_86 共通)
//
// このファイルの責務 (Responsibility):
//   1. `1.00b (k=2) / 1.50b (k=3) / 2.00b (k=4) / 2.50b (k=5) / 3.00b (k=6)` の
//      全 5 レート (すべて v=2 統一、128 行 x 2 列 = 256 要素/ストリップ) を
//      10-bit シフトレジスタ + Shared Memory `__half2` LUT で復号しながら GEMV を実行する。
//   2. 従来の `KTR2` (エキスパート単位の均一レート) に加え、新設の `KTR3`
//      (256 ニューロンブロック単位の混合レート + `mode=0` ゼロスキップ、
//       DeepSeek-V4.1 `9x256=2304` / Kimi `12x256=3072` 共通) を 2-way ILP で実行する。
//   3. FWHT64 / FWHT256 / FWHT512 / FWHT1024 の直交回転と、SwiGLU / SiTU-GLU 活性化を提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - オフライン量子化エンコード (encoder/ktr3_codec.py の責務)。
//   - ファイル I/O・キャッシュ管理・マルチ GPU EP 制御 (runtime/ 側の責務)。
//
// 同期・共有メモリ不変条件 (Invariants):
//   - `KTR3` W2 カーネルは 5 レート分の LUT (5 x 4 KiB = 20 KiB) + `s_y` (2 KiB)
//     + `s_tile` (4.2 KiB) = 計 26.2 KiB を静的確保し、V100 (48 KiB) でも安全に収まる。
//   - 1 つの 256 ニューロンブロック内は単一レートのため、ワープ内 32 スレッドは常に同一分岐を取り
//     ワープ発散は発生しない。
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
// フォーマット・スレッド構成定数（単位・制約明記）
// ============================================================================
constexpr int kStateBitsL = 10;                          // Trellis 状態ビット幅 [bits]
constexpr int kNumStates = 1 << kStateBitsL;             // 1,024 状態 [states]
constexpr uint32_t kStateMask = kNumStates - 1u;         // 0x3FF
constexpr int kVDimUnified = 2;                          // 全 5 レート共通 2D VQ 次元 [elems/step]
constexpr int kStripRows = 128;                          // 縦ストリップ行数 [rows]
constexpr int kGroupElems = kStripRows * kVDimUnified;   // 256 要素/ストリップ (0.0625 bpw スケール)
constexpr int kBlockNeurons = 256;                       // KTR3 1 ニューロンブロック幅 [neurons]
constexpr int kStripsPerNeuronBlock = kBlockNeurons / kStripRows;                 // 2 ストリップ/ブロック (W1/W3)
constexpr int kColWarpsPerNeuronBlock = (kBlockNeurons / kVDimUnified) / 32;      // 4 列ワープ/ブロック (W2)
constexpr int kMaxBlocksPerExpert = 16;                  // 最大 16x256=4096 ニューロン (DS41=9, Kimi=12)
constexpr int kWarpSize = 32;                            // CUDA ワープ幅 [threads]
constexpr int kGemvWarpsPerBlock = 4;                    // 128 threads/block [warps]
constexpr int kGemvThreadsPerBlock = kGemvWarpsPerBlock * kWarpSize;
constexpr int kTileRows = 8;                             // 8 行一括転置縮約 [rows]
constexpr int kTileStride = 33;                          // 32 + 1 パディング (バンク競合ゼロ)
constexpr int kTargetGridBlocks = 144;                   // 既定 SM 飽和目標ブロック数 [blocks]
constexpr size_t kAlignBytes = 128u;                     // 全サブセクション 128 B 整列 [bytes]

// モード識別子 (1 バイトでエキスパートまたは 256 ニューロンブロックのレートを指定)
constexpr uint8_t kModePruned0Bit = 0;    // ブロック削除/スキップ (0 B/256, 計算・読込 0)
constexpr uint8_t kMode1p00Bit = 10;      // k=2, v=2,  8 words + 1 half = 34 B/256 (1.0625 bpw)
constexpr uint8_t kMode1p50Bit = 15;      // k=3, v=2, 12 words + 1 half = 50 B/256 (1.5625 bpw)
constexpr uint8_t kMode2p00Bit = 20;      // k=4, v=2, 16 words + 1 half = 66 B/256 (2.0625 bpw)
constexpr uint8_t kMode2p50Bit = 25;      // k=5, v=2, 20 words + 1 half = 82 B/256 (2.5625 bpw)
constexpr uint8_t kMode3p00Bit = 30;      // k=6, v=2, 24 words + 1 half = 98 B/256 (3.0625 bpw)

constexpr int kNumRateModes = 5;          // 非ゼロ有効レート数 (1.0b .. 3.0b)

__host__ __device__ __forceinline__ int mode_to_rate_idx(uint8_t mode) {
    if (mode == kMode1p00Bit) return 0;
    if (mode == kMode1p50Bit) return 1;
    if (mode == kMode2p00Bit) return 2;
    if (mode == kMode2p50Bit) return 3;
    return 4;  // kMode3p00Bit
}

__host__ __device__ __forceinline__ int mode_to_k_bits(uint8_t mode) {
    if (mode == kModePruned0Bit) return 0;
    if (mode == kMode1p00Bit) return 2;
    if (mode == kMode1p50Bit) return 3;
    if (mode == kMode2p00Bit) return 4;
    if (mode == kMode2p50Bit) return 5;
    return 6;  // kMode3p00Bit
}

__host__ __device__ __forceinline__ int mode_to_words_per_strip(uint8_t mode) {
    return (kStripRows * mode_to_k_bits(mode)) / 32;  // 0 / 8 / 12 / 16 / 20 / 24
}

inline double mode_to_rate_bits(uint8_t mode) {
    return 0.5 * static_cast<double>(mode_to_k_bits(mode));
}

// 1 枚の量子化行列 [out_dim, in_dim] の Warp-SOA レイアウト記述子
//   [0 .. scales_bytes): __half scales[n_row_strips][n_col_warps][32]
//   [words_offset .. total_bytes): uint32_t words[n_row_strips][n_col_warps][words_per_strip][32]
struct TrellisMatrixLayout {
    int out_dim;
    int in_dim;
    uint8_t mode;
    int k_bits;           // 0 / 2 / 3 / 4 / 5 / 6
    int v_dim;            // 常に 2
    int strip_rows;       // 常に 128
    int n_row_strips;     // out_dim / 128
    int n_col_warps;      // (in_dim / 2) / 32
    int words_per_strip;  // 0 / 8 / 12 / 16 / 20 / 24
    size_t scales_bytes;
    size_t words_offset;  // 128 B 境界アライン済み
    size_t total_bytes;   // 128 B 境界アライン済み (mode == 0 時は 0)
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
    if (mode == kModePruned0Bit) {
        lay.scales_bytes = 0u;
        lay.words_offset = 0u;
        lay.total_bytes = 0u;
        return lay;
    }
    lay.scales_bytes = static_cast<size_t>(lay.n_row_strips) * static_cast<size_t>(lay.n_col_warps) *
                       static_cast<size_t>(kWarpSize) * sizeof(__half);
    lay.words_offset = (lay.scales_bytes + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);
    const size_t words_bytes = static_cast<size_t>(lay.n_row_strips) * static_cast<size_t>(lay.n_col_warps) *
                               static_cast<size_t>(lay.words_per_strip) * static_cast<size_t>(kWarpSize) * sizeof(uint32_t);
    lay.total_bytes = (lay.words_offset + words_bytes + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);
    return lay;
}

// 5 レート分の LUT を GPU 上に保持する記述子テーブル
// index: 0=1.0b, 1=1.5b, 2=2.0b, 3=2.5b, 4=3.0b
struct TrellisLutTable {
    __half2* d_luts[kNumRateModes];
};

// ============================================================================
// 決定論的 SplitMix64 2D ガウスコードブック構築 (Python エンコーダと完全ビット一致)
// ============================================================================
inline double host_erfinv(double y) {
    const double sgn = (y < 0.0) ? -1.0 : 1.0;
    const double ay = std::fabs(y);
    constexpr double kWinitzkiA = 0.147;
    const double ln1my2 = std::log(1.0 - ay * ay);
    const double t1 = 2.0 / (M_PI * kWinitzkiA) + 0.5 * ln1my2;
    double x = sgn * std::sqrt(std::sqrt(t1 * t1 - ln1my2 / kWinitzkiA) - t1);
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
// 高速直交 Walsh-Hadamard 回転カーネル (FWHT64 / 256 / 512 / 1024, 自己逆変換)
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
// 8 行一括転置縮約 & 共有メモリ LUT 積和ヘルパ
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

__device__ __forceinline__ float trellis_lut2_dot(
    uint32_t state,
    const __half2* __restrict__ s_lut_h2,
    float xs0,
    float xs1) {
    const float2 p = __half22float2(s_lut_h2[state]);
    return fmaf(p.x, xs0, p.y * xs1);
}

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

// ============================================================================
// コア 1 ストリップ復号・積和インラインデバイス関数 (kBits = 2 / 3 / 4 / 5 / 6, v=2)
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
    } else if constexpr (kBits == 5) {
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
    } else {
        // 3.00b (kBits == 6): 128 行 = 24 ワード = 8 ブロック x (3 ワード = 96 bit = 16 行 = 2 タイル x 8 行)
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t w0 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t w1 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t w2 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t subs[4] = {
                w0,
                __funnelshift_r(w0, w1, 24),
                __funnelshift_r(w1, w2, 16),
                w2 >> 8,
            };
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t b_lo = subs[q * 2 + 0];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t u = b_lo & kUMask;
                    b_lo >>= 6;
                    state = ((state << 6) | u) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
                }
                uint32_t b_hi = subs[q * 2 + 1];
                #pragma unroll
                for (int dt = 4; dt < 8; ++dt) {
                    const uint32_t u = b_hi & kUMask;
                    b_hi >>= 6;
                    state = ((state << 6) | u) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot(state, s_lut_h2, xs0, xs1);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, blk * 16 + q * 8, lane);
            }
        }
    }
}

// ============================================================================
// 2 列同時復号 (2-way ILP) 積和デバイス関数 (kBits = 2 / 3 / 4 / 5 / 6, v=2)
// ============================================================================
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
    } else if constexpr (kBits == 5) {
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
    } else {
        // 3.00b (kBits == 6): 8 ブロック x 3 ワード -> 2 タイル x 8 行 (2-way ILP)
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t a0 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t a1 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t a2 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t b0 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t b1 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t b2 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t sa[4] = {a0, __funnelshift_r(a0, a1, 24), __funnelshift_r(a1, a2, 16), a2 >> 8};
            const uint32_t sb[4] = {b0, __funnelshift_r(b0, b1, 24), __funnelshift_r(b1, b2, 16), b2 >> 8};
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t al = sa[q * 2 + 0];
                uint32_t bl = sb[q * 2 + 0];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t ua = al & kUMask; al >>= 6;
                    const uint32_t ub = bl & kUMask; bl >>= 6;
                    state_a = ((state_a << 6) | ua) & kStateMask;
                    state_b = ((state_b << 6) | ub) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
                }
                uint32_t ah = sa[q * 2 + 1];
                uint32_t bh = sb[q * 2 + 1];
                #pragma unroll
                for (int dt = 4; dt < 8; ++dt) {
                    const uint32_t ua = ah & kUMask; ah >>= 6;
                    const uint32_t ub = bh & kUMask; bh >>= 6;
                    state_a = ((state_a << 6) | ua) & kStateMask;
                    state_b = ((state_b << 6) | ub) & kStateMask;
                    s_tile_w[dt][lane] = trellis_lut2_dot2(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b);
                }
                reduce_tile8_to_sy(s_tile_w, s_y_w, blk * 16 + q * 8, lane);
            }
        }
    }
}

__device__ __forceinline__ void dispatch_decode_2col_v2(
    uint8_t mode,
    const uint32_t* __restrict__ w0,
    const uint32_t* __restrict__ w1,
    const __half2* __restrict__ s_lut_h2,
    float s_tile_w[kTileRows][kTileStride],
    float* __restrict__ s_y_w,
    float a0,
    float a1,
    float b0,
    float b1,
    int lane) {
    if (mode == kMode1p00Bit) {
        decode_2col_warps_v2<2>(w0, w1, s_lut_h2, s_tile_w, s_y_w, a0, a1, b0, b1, lane);
    } else if (mode == kMode1p50Bit) {
        decode_2col_warps_v2<3>(w0, w1, s_lut_h2, s_tile_w, s_y_w, a0, a1, b0, b1, lane);
    } else if (mode == kMode2p00Bit) {
        decode_2col_warps_v2<4>(w0, w1, s_lut_h2, s_tile_w, s_y_w, a0, a1, b0, b1, lane);
    } else if (mode == kMode2p50Bit) {
        decode_2col_warps_v2<5>(w0, w1, s_lut_h2, s_tile_w, s_y_w, a0, a1, b0, b1, lane);
    } else {
        decode_2col_warps_v2<6>(w0, w1, s_lut_h2, s_tile_w, s_y_w, a0, a1, b0, b1, lane);
    }
}

__device__ __forceinline__ void dispatch_decode_1col_v2(
    uint8_t mode,
    const uint32_t* __restrict__ w_base,
    const __half2* __restrict__ s_lut_h2,
    float s_tile_w[kTileRows][kTileStride],
    float* __restrict__ s_y_w,
    float xs0,
    float xs1,
    int lane) {
    if (mode == kMode1p00Bit) {
        decode_col_warp_v2<2>(w_base, s_lut_h2, s_tile_w, s_y_w, xs0, xs1, lane);
    } else if (mode == kMode1p50Bit) {
        decode_col_warp_v2<3>(w_base, s_lut_h2, s_tile_w, s_y_w, xs0, xs1, lane);
    } else if (mode == kMode2p00Bit) {
        decode_col_warp_v2<4>(w_base, s_lut_h2, s_tile_w, s_y_w, xs0, xs1, lane);
    } else if (mode == kMode2p50Bit) {
        decode_col_warp_v2<5>(w_base, s_lut_h2, s_tile_w, s_y_w, xs0, xs1, lane);
    } else {
        decode_col_warp_v2<6>(w_base, s_lut_h2, s_tile_w, s_y_w, xs0, xs1, lane);
    }
}

// ============================================================================
// SwiGLU + クランプ (DeepSeek-V4.1) および SiTU-GLU (Kimi) 活性化カーネル
// ============================================================================
__global__ void kernel_swiglu_clamp_f32(
    const float* __restrict__ gate_up_interleaved,  // [n_pairs * 2, ffn_dim]
    float* __restrict__ act_out,                    // [n_pairs, ffn_dim]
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
    // LingSante-3.1-flash (bailingmoe3) は無クランプ層 (L04..L64) で +INF または 0.0f を渡し、
    // クランプ層 (L65..L71) で 10.0f を渡す。fast-math 下の未定義動作を避けるため isfinite も検査する。
    if (swiglu_limit > 0.0f && isfinite(swiglu_limit)) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    const float silu_g = g / (1.0f + expf(-g));
    act_out[idx] = silu_g * u;
}

// Kimi-K3.1-Pro 共通活性化: SiTU-GLU = (4*tanh(g/4)*sigmoid(g)) * (25*tanh(u/25))
__global__ void kernel_situglu_f32(
    const float* __restrict__ gate_up_interleaved,
    float* __restrict__ act_out,
    int n_pairs,
    int ffn_dim) {
    const size_t total = static_cast<size_t>(n_pairs) * static_cast<size_t>(ffn_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t pair_id = idx / static_cast<size_t>(ffn_dim);
    const size_t d = idx % static_cast<size_t>(ffn_dim);
    const float g = gate_up_interleaved[(pair_id * 2 + 0) * static_cast<size_t>(ffn_dim) + d];
    const float u = gate_up_interleaved[(pair_id * 2 + 1) * static_cast<size_t>(ffn_dim) + d];
    const float g_act = 4.0f * tanhf(0.25f * g) / (1.0f + expf(-g));
    const float u_act = 25.0f * tanhf(0.04f * u);
    act_out[idx] = g_act * u_act;
}

// ============================================================================
// KTR2 互換: 単一行列およびエキスパート均一レートバッチ GEMV カーネル (k=2..6 対応)
// ============================================================================
struct TrellisBatchItem {
    const float* x_rot;       // 入力ベクトル [in_dim]
    const uint8_t* mat_buf;   // Warp-SOA パック済み重み行列
    float* y_out;             // 出力ベクトル [out_dim]
    uint32_t words_offset;    // mat_buf 内の words 開始オフセット [bytes]
    uint8_t mode;             // 0 / 10 / 15 / 20 / 25 / 30
    uint8_t words_per_strip;  // 0 / 8 / 12 / 16 / 20 / 24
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
    const int tid = threadIdx.x;

    // mode == 0 (削除・スキップ済みブロック) は 0 出力して即座に終了 (DRAM 読込 0 B)
    if (item.mode == kModePruned0Bit) {
        if (sk == 0 && split_k == 1) {
            float* y_strip = item.y_out + static_cast<size_t>(s_row) * static_cast<size_t>(kStripRows);
            for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
                y_strip[t] = 0.0f;
            }
        }
        return;
    }

    const __half2* lut_h2 = luts.d_luts[mode_to_rate_idx(item.mode)];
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
        dispatch_decode_2col_v2(
            item.mode, w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id],
            xv0.x * sc0, xv0.y * sc0, xv1.x * sc1, xv1.y * sc1, lane);
    }
    if ((n_cg & 1) && warp_id == 0) {
        const int cg = cg_end - 1;
        const size_t sw_idx = strip_warp_base + static_cast<size_t>(cg);
        const float sc = __half2float(__ldg(&scales_all[sw_idx * kWarpSize + lane]));
        const uint32_t* w_base = words_all + sw_idx * static_cast<size_t>(item.words_per_strip) * kWarpSize;
        const float2 xv = __ldg(reinterpret_cast<const float2*>(&item.x_rot[(cg * kWarpSize + lane) * 2]));
        dispatch_decode_1col_v2(
            item.mode, w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id],
            xv.x * sc, xv.y * sc, lane);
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

// ============================================================================
// KTR3: 256 ニューロンブロック単位の混合レート記述子 & 融合 GEMV カーネル
//   - エキスパート先頭の固定ヘッダ (`Ktr3ExpertHeader`, 256 B) に各 256 ニューロンブロックの
//     `w1_off / w3_off / w2_off` (相対オフセット [bytes]) と `block_modes[16]` を保持。
//   - W1 / W3: 各ブロック `b` は標準 Warp-SOA `[256, D]` 行列 1 枚として配置されるため、
//     1 スレッドブロック (= 128 行ストリップ) は単一レート LUT (4 KiB) のみで完結し分岐ゼロ。
//   - W2: 各ブロック `b` は標準 Warp-SOA `[D, 256]` (4 列ワープ = 2 ペア) として配置。
//     全 5 レート LUT (20 KiB) を Shared Memory へ一括常駐し、アクティブブロックのみ
//     `block_mask` に従って 2-way ILP で累積する (`mode==0` またはマスク 0 なら DRAM 読込 0 B)。
// ============================================================================
constexpr uint32_t kKtr3PrunedOffset = 0xFFFFFFFFu;
constexpr size_t kKtr3ExpertHeaderBytes = 256u;

struct Ktr3ExpertHeader {
    uint8_t block_modes[kMaxBlocksPerExpert];    // 0 / 10 / 15 / 20 / 25 / 30 (16 B)
    uint32_t n_blocks;                           // 9 (DS41) or 12 (Kimi) (4 B)
    uint32_t active_block_mask_static;           // mode != 0 の静的ビットマスク (4 B)
    uint32_t reserved[2];                        // 8 B -> 計 32 B
    uint32_t w1_off[kMaxBlocksPerExpert];        // 各ブロック W1 [256, D] の相対オフセット (64 B)
    uint32_t w3_off[kMaxBlocksPerExpert];        // 各ブロック W3 [256, D] の相対オフセット (64 B)
    uint32_t w2_off[kMaxBlocksPerExpert];        // 各ブロック W2 [D, 256] の相対オフセット (64 B)
    uint32_t pad[8];                             // 32 B -> 計 256 B (128 B 整列保証)
};
static_assert(sizeof(Ktr3ExpertHeader) == kKtr3ExpertHeaderBytes, "Ktr3ExpertHeader must be 256 bytes");

// 頻度マップ連動動的枝切り + L2 オートマトン履歴マップ定数 (LLAMA_TRELLIS_AUTOMATON=2 用)
constexpr uint8_t  kAutoMapHotProtectPriority = 216u;  // 頻度上位層 (N5+N4): 常時 100% Dense 保護
constexpr uint8_t  kAutoMapColdTailPriority   = 88u;   // 頻度下位層 (N1+N0): 積極枝切り・LRU 非汚染対象
constexpr float    kAutoMapColdEnergyMult     = 2.0f;  // コールド帯のゲートエネルギー閾値倍率
constexpr int      kAutoMapColdExtraSkip      = 2;     // コールド帯の追加スキップ許容ブロック数 [blocks]
constexpr int      kAutoMapMinKeepBlocks      = 2;     // ゼロ脱落防止の最低維持ブロック数 (512 ニューロン) [blocks]
constexpr uint32_t kAutoHistPromoteHits       = 4u;    // セッション内再発火によるコールド昇格閾値 [hits]
constexpr int      kAutoHistRefreshPeriod     = 8;     // L2 履歴マップ定期再プローブ間隔 [decode steps]

struct Ktr3BatchItem {
    const float* x_in;           // W1/W3: x_rot [D], W2: act_rot [M]
    const uint8_t* exp_buf;      // Ktr3ExpertHeader 先頭ポインタ
    float* y_out;                // W1/W3: [M], W2: [D]
    uint32_t runtime_blk_mask;   // 動的オートマトン/ゲート側で許可するブロックマスク (既定 0xFFFFu = 全許可)
    uint8_t is_w3;               // W1/W3 カーネル用: 0=W1(gate), 1=W3(up)
    uint8_t pin_priority;        // ルーティング頻度マップ由来優先度 [0..255] (高頻度ほど大)
    uint16_t expert_id;          // 層内論理エキスパート ID [0..1023] (L2 履歴マップ索引)
};
static_assert(sizeof(Ktr3BatchItem) == 32u, "Ktr3BatchItem must remain 32 bytes");

// KTR3 W1 / W3 (Gate / Up) バッチ融合カーネル
// Grid: (n_row_strips = M/128, split_k, n_items)
__global__ void kernel_ktr3_batched_gu_v2(
    const Ktr3BatchItem* __restrict__ items,
    TrellisLutTable luts,
    int ffn_dim,
    int hidden_dim,
    int split_k) {
    const int s_row_global = blockIdx.x;  // 0 .. M/128 - 1
    const int sk = blockIdx.y;
    const int item_idx = blockIdx.z;

    const int n_row_strips = ffn_dim / kStripRows;
    if (s_row_global >= n_row_strips) return;

    const Ktr3BatchItem item = items[item_idx];
    const Ktr3ExpertHeader* hdr = reinterpret_cast<const Ktr3ExpertHeader*>(item.exp_buf);
    const int blk_id = s_row_global >> 1;      // 256 ニューロンブロック番号 (0..n_blocks-1)
    const int s_row_local = s_row_global & 1;  // ブロック内ストリップ番号 (0 or 1)
    const uint8_t mode = hdr->block_modes[blk_id];
    const uint32_t eff_mask = hdr->active_block_mask_static & item.runtime_blk_mask;
    const int tid = threadIdx.x;

    // 静的削除または動的スキップ対象ブロックは 0 を書いて即時終了 (DRAM 読込 0 B)
    if (mode == kModePruned0Bit || ((eff_mask >> blk_id) & 1u) == 0u) {
        if (sk == 0 && split_k == 1) {
            float* y_strip = item.y_out + static_cast<size_t>(s_row_global) * static_cast<size_t>(kStripRows);
            for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
                y_strip[t] = 0.0f;
            }
        }
        return;
    }

    const uint32_t mat_off = item.is_w3 ? hdr->w3_off[blk_id] : hdr->w1_off[blk_id];
    const uint8_t* mat_buf = item.exp_buf + mat_off;
    const int n_col_warps = (hidden_dim / kVDimUnified) / kWarpSize;
    const int wps = mode_to_words_per_strip(mode);
    const size_t scales_bytes = static_cast<size_t>(kStripsPerNeuronBlock) * static_cast<size_t>(n_col_warps) *
                                static_cast<size_t>(kWarpSize) * sizeof(__half);
    const size_t words_offset = (scales_bytes + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);

    const __half2* lut_h2 = luts.d_luts[mode_to_rate_idx(mode)];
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

    const __half* scales_all = reinterpret_cast<const __half*>(mat_buf);
    const uint32_t* words_all = reinterpret_cast<const uint32_t*>(mat_buf + words_offset);
    const size_t strip_warp_base = static_cast<size_t>(s_row_local) * static_cast<size_t>(n_col_warps);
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
        const uint32_t* w0 = words_all + sw0 * static_cast<size_t>(wps) * kWarpSize;
        const uint32_t* w1 = words_all + sw1 * static_cast<size_t>(wps) * kWarpSize;
        const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&item.x_in[(cg0 * kWarpSize + lane) * 2]));
        const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&item.x_in[(cg1 * kWarpSize + lane) * 2]));
        dispatch_decode_2col_v2(
            mode, w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id],
            xv0.x * sc0, xv0.y * sc0, xv1.x * sc1, xv1.y * sc1, lane);
    }
    if ((n_cg & 1) && warp_id == 0) {
        const int cg = cg_end - 1;
        const size_t sw_idx = strip_warp_base + static_cast<size_t>(cg);
        const float sc = __half2float(__ldg(&scales_all[sw_idx * kWarpSize + lane]));
        const uint32_t* w_base = words_all + sw_idx * static_cast<size_t>(wps) * kWarpSize;
        const float2 xv = __ldg(reinterpret_cast<const float2*>(&item.x_in[(cg * kWarpSize + lane) * 2]));
        dispatch_decode_1col_v2(
            mode, w_base, s_lut_h2, s_tile[warp_id], s_y[warp_id],
            xv.x * sc, xv.y * sc, lane);
    }
    __syncthreads();

    float* y_strip = item.y_out + static_cast<size_t>(s_row_global) * static_cast<size_t>(kStripRows);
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

// KTR3 W2 (Down) ブロック混合レート バッチ融合カーネル
// Grid: (n_row_strips = D/128, split_k, n_items)
//   - 各 256 ニューロンブロック `b` は厳密に 4 列ワープ (= 2 組の 2-way ILP ペア) を持つ。
//   - 静的削除ブロック (`mode==0`) および動的マスク 0 ブロックは一切読み込まない。
__global__ void kernel_ktr3_batched_down_v2(
    const Ktr3BatchItem* __restrict__ items,
    TrellisLutTable luts,
    int hidden_dim,
    int ffn_dim,
    int split_k) {
    const int s_row = blockIdx.x;  // 0 .. D/128 - 1
    const int sk = blockIdx.y;
    const int item_idx = blockIdx.z;

    const int n_row_strips = hidden_dim / kStripRows;
    if (s_row >= n_row_strips) return;

    const Ktr3BatchItem item = items[item_idx];
    const Ktr3ExpertHeader* hdr = reinterpret_cast<const Ktr3ExpertHeader*>(item.exp_buf);
    const int n_blocks = static_cast<int>(hdr->n_blocks);
    const uint32_t eff_mask = hdr->active_block_mask_static & item.runtime_blk_mask;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 5 レート分の LUT (20 KiB) + 出力共有配列 (2 KiB) + 転置タイル (4.2 KiB) = 計 26.2 KiB (< 48 KiB V100)
    __shared__ __half2 s_luts_h2[kNumRateModes][kNumStates];
    __shared__ float s_y[kGemvWarpsPerBlock][kStripRows];
    __shared__ float s_tile[kGemvWarpsPerBlock][kTileRows][kTileStride];

    // このエキスパートで実際に使われるレートのみロードする (最大 5 レート)
    uint32_t used_rate_mask = 0u;
    for (int b = 0; b < n_blocks; ++b) {
        if (((eff_mask >> b) & 1u) != 0u) {
            const uint8_t md = hdr->block_modes[b];
            if (md != kModePruned0Bit) {
                used_rate_mask |= (1u << mode_to_rate_idx(md));
            }
        }
    }
    for (int r = 0; r < kNumRateModes; ++r) {
        if ((used_rate_mask & (1u << r)) != 0u) {
            const __half2* src_lut = luts.d_luts[r];
            for (int i = tid; i < kNumStates; i += kGemvThreadsPerBlock) {
                s_luts_h2[r][i] = src_lut[i];
            }
        }
    }
    for (int i = tid; i < kGemvWarpsPerBlock * kStripRows; i += kGemvThreadsPerBlock) {
        s_y[i / kStripRows][i % kStripRows] = 0.0f;
    }
    __syncthreads();

    // アクティブブロックを 2-way ILP ジョブ列へ展開 (1 ブロック = 4 列ワープ = 2 ジョブ)
    int job_blk[kMaxBlocksPerExpert * 2];
    int job_sub[kMaxBlocksPerExpert * 2];  // 0: cg={0,1}, 1: cg={2,3}
    int n_jobs = 0;
    for (int b = 0; b < n_blocks; ++b) {
        if (((eff_mask >> b) & 1u) == 0u) continue;
        if (hdr->block_modes[b] == kModePruned0Bit) continue;
        job_blk[n_jobs] = b;
        job_sub[n_jobs] = 0;
        ++n_jobs;
        job_blk[n_jobs] = b;
        job_sub[n_jobs] = 1;
        ++n_jobs;
    }

    const int j_beg = (n_jobs * sk) / split_k;
    const int j_end = (n_jobs * (sk + 1)) / split_k;
    const size_t w2_scales_bytes = static_cast<size_t>(n_row_strips) * static_cast<size_t>(kColWarpsPerNeuronBlock) *
                                   static_cast<size_t>(kWarpSize) * sizeof(__half);
    const size_t w2_words_offset = (w2_scales_bytes + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);

    for (int j = j_beg + warp_id; j < j_end; j += kGemvWarpsPerBlock) {
        const int b = job_blk[j];
        const int cg0 = job_sub[j] * 2;
        const int cg1 = cg0 + 1;
        const uint8_t mode = hdr->block_modes[b];
        const int wps = mode_to_words_per_strip(mode);
        const uint8_t* mat_buf = item.exp_buf + hdr->w2_off[b];
        const __half* scales_all = reinterpret_cast<const __half*>(mat_buf);
        const uint32_t* words_all = reinterpret_cast<const uint32_t*>(mat_buf + w2_words_offset);

        const size_t strip_warp_base = static_cast<size_t>(s_row) * static_cast<size_t>(kColWarpsPerNeuronBlock);
        const size_t sw0 = strip_warp_base + static_cast<size_t>(cg0);
        const size_t sw1 = strip_warp_base + static_cast<size_t>(cg1);
        const float sc0 = __half2float(__ldg(&scales_all[sw0 * kWarpSize + lane]));
        const float sc1 = __half2float(__ldg(&scales_all[sw1 * kWarpSize + lane]));
        const uint32_t* w0 = words_all + sw0 * static_cast<size_t>(wps) * kWarpSize;
        const uint32_t* w1 = words_all + sw1 * static_cast<size_t>(wps) * kWarpSize;

        const float* x_blk = item.x_in + static_cast<size_t>(b) * static_cast<size_t>(kBlockNeurons);
        const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&x_blk[(cg0 * kWarpSize + lane) * 2]));
        const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&x_blk[(cg1 * kWarpSize + lane) * 2]));
        const __half2* s_lut_h2 = s_luts_h2[mode_to_rate_idx(mode)];
        dispatch_decode_2col_v2(
            mode, w0, w1, s_lut_h2, s_tile[warp_id], s_y[warp_id],
            xv0.x * sc0, xv0.y * sc0, xv1.x * sc1, xv1.y * sc1, lane);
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

// 2 段動的ゲートエネルギー評価カーネル (W1 完了後にブロック単位エネルギーから低エネルギー末尾を安全スキップ)
//   - `d_force_dense_flag` (GPU 上の `AutoRuntimeControl::force_dense` ポインタ) が非 NULL かつ非 0 の場合、
//     ホスト同期ゼロのまま即座に全静的ブロック有効 (100% Dense) を維持する (CUDA Graph 完全対応)。
//   - `use_map_linked == true` (AUTOMATON=2) 時は 頻度マップの `pin_priority` とセッション内実発火履歴
//     `d_hist_hits` を融合し、ホット中核 (>=216) を常時保護、コールド帯 (<88) のみ積極枝切りして結果を
//     GPU L2 常駐履歴マップ `d_hist_mask[eid]` へキャッシュする。
__global__ void kernel_ktr3_gate_energy_mask(
    const float* __restrict__ d_gu_out,          // [n_pairs * 2, ffn_dim] (偶数が W1=gate 出力)
    Ktr3BatchItem* __restrict__ d_items_w3,      // [n_pairs] W3 用アイテム (runtime_blk_mask を更新)
    Ktr3BatchItem* __restrict__ d_items_dn,      // [n_pairs] W2 用アイテム (runtime_blk_mask を更新)
    const uint32_t* __restrict__ d_force_dense_flag,  // GPU オートマトン force_dense フラグ (NULL 可)
    int n_pairs,
    int ffn_dim,
    float swiglu_limit,
    float min_energy_frac,
    int max_skip_blocks,
    bool use_map_linked = false,
    uint32_t* __restrict__ d_hist_mask = nullptr,
    uint32_t* __restrict__ d_hist_hits = nullptr) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const int tid = threadIdx.x;  // blockDim.x = 256 (1 ブロック = 256 ニューロン幅に一致)
    const Ktr3ExpertHeader* hdr = reinterpret_cast<const Ktr3ExpertHeader*>(d_items_dn[p].exp_buf);
    const uint32_t static_mask = hdr->active_block_mask_static;
    const uint16_t eid = d_items_dn[p].expert_id;
    uint8_t eff_prio = d_items_dn[p].pin_priority;

    // セッション内実発火回数を記録し、会話固有のホット化コールド体を中帯へ昇格保護する
    __shared__ uint32_t s_prev_hits;
    if (tid == 0) {
        s_prev_hits = (use_map_linked && d_hist_hits != nullptr) ? atomicAdd(&d_hist_hits[eid], 1u) : 0u;
    }
    __syncthreads();
    if (use_map_linked && eff_prio < kAutoMapColdTailPriority && s_prev_hits >= kAutoHistPromoteHits) {
        eff_prio = kAutoMapColdTailPriority;
    }

    const bool force_dense = (d_force_dense_flag != nullptr && (*d_force_dense_flag) != 0u);
    const bool hot_protected = (use_map_linked && eff_prio >= kAutoMapHotProtectPriority);

    // GPU オートマトン Dense 保護 / ホット中核保護時は即座に全静的ブロック維持
    if (force_dense || hot_protected || min_energy_frac <= 0.0f || max_skip_blocks <= 0) {
        if (tid == 0) {
            d_items_w3[p].runtime_blk_mask = static_mask;
            d_items_dn[p].runtime_blk_mask = static_mask;
            if (hot_protected && !force_dense && d_hist_mask != nullptr) {
                d_hist_mask[eid] = static_mask;
            }
        }
        return;
    }

    float eff_min_frac = min_energy_frac;
    int eff_max_skip = max_skip_blocks;
    int min_keep_blk_idx = 1;
    if (use_map_linked) {
        min_keep_blk_idx = kAutoMapMinKeepBlocks;
        if (eff_prio < kAutoMapColdTailPriority) {
            eff_min_frac = min_energy_frac * kAutoMapColdEnergyMult;
            eff_max_skip = max_skip_blocks + kAutoMapColdExtraSkip;
        }
    }

    const int n_blocks = ffn_dim / kBlockNeurons;
    const float* g_ptr = d_gu_out + static_cast<size_t>(p * 2) * static_cast<size_t>(ffn_dim);

    __shared__ float s_blk_e[kMaxBlocksPerExpert];
    __shared__ float s_red[kBlockNeurons];

    for (int b = 0; b < n_blocks; ++b) {
        if (((static_mask >> b) & 1u) == 0u) {
            if (tid == 0) s_blk_e[b] = 0.0f;
            continue;
        }
        float g = g_ptr[b * kBlockNeurons + tid];
        if (swiglu_limit > 0.0f && isfinite(swiglu_limit)) g = fminf(g, swiglu_limit);
        const float sg = g / (1.0f + expf(-g));
        s_red[tid] = sg * sg;
        __syncthreads();
        for (int s = kBlockNeurons / 2; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0) s_blk_e[b] = s_red[0];
        __syncthreads();
    }

    if (tid == 0) {
        float total_e = 0.0f;
        for (int b = 0; b < n_blocks; ++b) total_e += s_blk_e[b];
        uint32_t keep_mask = static_mask;
        if (total_e > 1e-12f) {
            int skipped = 0;
            // エネルギー降順ソート済み配置のため末尾コールドブロックから安全チェック
            for (int b = n_blocks - 1; b >= min_keep_blk_idx && skipped < eff_max_skip; --b) {
                if (((static_mask >> b) & 1u) == 0u) continue;
                if (s_blk_e[b] < eff_min_frac * total_e) {
                    keep_mask &= ~(1u << b);
                    ++skipped;
                }
            }
        }
        d_items_w3[p].runtime_blk_mask = keep_mask;
        d_items_dn[p].runtime_blk_mask = keep_mask;
        if (use_map_linked && d_hist_mask != nullptr) {
            d_hist_mask[eid] = keep_mask;
        }
    }
}

// GPU L2 常駐オートマトン履歴マップ即時適用カーネル (1 段融合 W1+W3+W2 全行列スキップ用・同期 0 回)
//   - プローブステップで学習した `d_hist_mask[eid]` を W1 / W3 / W2 の 3 行列すべてへ一括適用し、
//     2 段分割と gate_energy_mask 起動コストを省いて 1 段融合パスで高速実行する。
//   - `*d_force_dense_flag != 0` またはホット中核 (`pin_priority >= 216`) 時は即座に `0xFFFFu` (100% Dense)。
__global__ void kernel_ktr3_apply_hist_mask(
    Ktr3BatchItem* __restrict__ d_items_gu,          // [n_pairs * 2] ([0..n-1]=W1, [n..2n-1]=W3)
    Ktr3BatchItem* __restrict__ d_items_dn,          // [n_pairs] W2
    const uint32_t* __restrict__ d_force_dense_flag, // GPU オートマトン force_dense フラグ
    const uint32_t* __restrict__ d_hist_mask,        // [n_experts] L2 常駐ブロックマスク履歴
    uint32_t* __restrict__ d_hist_hits,              // [n_experts] セッション内発火回数
    int n_pairs) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    const uint16_t eid = d_items_dn[p].expert_id;
    const uint8_t prio = d_items_dn[p].pin_priority;
    uint32_t prev_hits = 0u;
    if (d_hist_hits != nullptr) {
        prev_hits = atomicAdd(&d_hist_hits[eid], 1u);
    }
    const bool force_dense = (d_force_dense_flag != nullptr && (*d_force_dense_flag) != 0u);
    const bool hot_protected = (prio >= kAutoMapHotProtectPriority);
    // コールド帯がセッション内でホット昇格直後 (prev_hits >= kAutoHistPromoteHits) は次回プローブまで Dense 保護
    const bool just_promoted = (prio < kAutoMapColdTailPriority && prev_hits >= kAutoHistPromoteHits);
    uint32_t mask = 0xFFFFu;
    if (!force_dense && !hot_protected && !just_promoted && d_hist_mask != nullptr) {
        mask = d_hist_mask[eid];
    }
    d_items_gu[p].runtime_blk_mask = mask;
    d_items_gu[n_pairs + p].runtime_blk_mask = mask;
    d_items_dn[p].runtime_blk_mask = mask;
}

inline int choose_trellis_split_k(int n_row_strips, int n_col_warps, int batch_items, int target_blocks = kTargetGridBlocks) {
    const int base_blocks = std::max(1, n_row_strips * std::max(1, batch_items));
    const int target_split = (target_blocks + base_blocks - 1) / base_blocks;
    const int max_split = std::max(1, n_col_warps / kGemvWarpsPerBlock);
    return std::max(1, std::min(target_split, max_split));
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
    const int split_k = choose_trellis_split_k(n_row_strips, n_col_warps, n_items, target_blocks);
    dim3 grid(n_row_strips, split_k, n_items);
    kernel_trellis_l10_batched_mixed_v2<<<grid, kGemvThreadsPerBlock, 0, st>>>(d_items, luts, out_dim, in_dim, split_k);
}

inline void launch_ktr3_batched_gu_v2(
    const Ktr3BatchItem* d_items,
    int n_items,
    const TrellisLutTable& luts,
    int ffn_dim,
    int hidden_dim,
    cudaStream_t st,
    int target_blocks = kTargetGridBlocks) {
    const int n_row_strips = ffn_dim / kStripRows;
    const int n_col_warps = (hidden_dim / kVDimUnified) / kWarpSize;
    const int split_k = choose_trellis_split_k(n_row_strips, n_col_warps, n_items, target_blocks);
    dim3 grid(n_row_strips, split_k, n_items);
    kernel_ktr3_batched_gu_v2<<<grid, kGemvThreadsPerBlock, 0, st>>>(d_items, luts, ffn_dim, hidden_dim, split_k);
}

inline void launch_ktr3_batched_down_v2(
    const Ktr3BatchItem* d_items,
    int n_items,
    const TrellisLutTable& luts,
    int hidden_dim,
    int ffn_dim,
    cudaStream_t st,
    int target_blocks = kTargetGridBlocks) {
    const int n_row_strips = hidden_dim / kStripRows;
    const int n_col_warps = (ffn_dim / kVDimUnified) / kWarpSize;
    const int split_k = choose_trellis_split_k(n_row_strips, n_col_warps, n_items, target_blocks);
    dim3 grid(n_row_strips, split_k, n_items);
    kernel_ktr3_batched_down_v2<<<grid, kGemvThreadsPerBlock, 0, st>>>(d_items, luts, hidden_dim, ffn_dim, split_k);
}

// ============================================================================
// Grouped-Expert バッチ KTR3 GEMM カーネル (T > 1 重み再利用パス, opt-in)
//
// 設計の理由 (Why this optimization is valid):
//   - 長文 Prefill (T=16..512, カメラ画像 250..500 tok 含む) や DSpark 投機検証 (T=5) では、
//     複数トークンが同一エキスパートを引く。従来のペア単位 GEMV では同じエキスパート重みを
//     トークン数だけ繰り返し DRAM から読み直していたため、帯域律速で Prefill が遅かった。
//   - 同一エキスパートを引いた最大 kGroupTileMaxTokens (=8) トークンを 1 タイルへ束ね、
//     Trellis ビットストリーム読込・シフト復号・共有メモリ LUT 参照を 1 回だけ行い、
//     復号済み重み (pa, pb) を全メンバーで共有積和することで DRAM 読込量を最大 1/8 へ削減する。
//   - 各出力要素は従来 GEMV と同じ数学的内積を計算するため 100% 無劣化 (FP32 縮約順の
//     1e-6 級丸め差のみ、エキスパート剪定ゼロ)。
//
// 共有メモリ & レジスタ制約 (Safety Invariants):
//   - 4 行ミニタイル縮約 (kGroupTileRows=4) により reg_tile[8][4]=32 floats へ抑え、
//     kG=8 でもレジスタ溢れを防ぐ。
//   - GU SMEM = 4 KiB (LUT) + 16 KiB (s_y) + 2.1 KiB (s_tile4) = 22.6 KiB (< 48 KiB)。
//   - DOWN SMEM = 20 KiB (5 LUT) + 16 KiB (s_y) + 2.1 KiB (s_tile4) = 38.6 KiB (< 48 KiB)。
//   - WAR 防止のため、s_tile4 へ次メンバーを書く直前に必ず __syncwarp() を発行する。
// ============================================================================
constexpr int kGroupTileMaxTokens = 4;  // 1 グループタイル当たり最大同時トークン数 [tokens] (レジスタ溢れ防止・高占有率最適化)
constexpr int kGroupTileRows      = 4;  // 4 行一括転置縮約 [rows]

struct Ktr3GroupTile {
    const uint8_t* exp_buf;                     // 共有エキスパートの Ktr3ExpertHeader 先頭ポインタ
    const float*   x_in[kGroupTileMaxTokens];   // 各メンバーの入力ベクトル (GU: [D], DOWN: [M])
    float*         y_out[kGroupTileMaxTokens];  // 各メンバーの出力ベクトル (GU: [M], DOWN: [D])
    uint32_t       runtime_blk_mask;            // 動的ブロックマスク (既定 0xFFFFu = 全許可)
    uint8_t        n_members;                   // 有効メンバー数 [1..kGroupTileMaxTokens]
    uint8_t        is_w3;                       // GU 用: 0=W1(gate), 1=W3(up)
    uint16_t       expert_id;                   // 論理エキスパート ID (診断用)
};

// 4 行 x 32 列の共有メモリタイルをバンク競合ゼロで転置縮約し s_y_w[t_base + 0..3] へ加算する。
// kTileStride=33 (≡ 1 mod 32) のため、4 行 x 8 スレッド = 32 スレッド全員が相異なるバンクを読む。
__device__ __forceinline__ void reduce_tile4_to_sy(
    float s_tile4_w[kGroupTileRows][kTileStride],
    float* __restrict__ s_y_w,
    int t_base,
    int lane) {
    __syncwarp();
    const int r_id  = lane >> 3;   // 0..3 (担当行)
    const int c_grp = lane & 7;    // 0..7 (1 行を 8 スレッド x 4 列で分担)
    const int c_off = c_grp * 4;
    float sum =
        s_tile4_w[r_id][c_off + 0] +
        s_tile4_w[r_id][c_off + 1] +
        s_tile4_w[r_id][c_off + 2] +
        s_tile4_w[r_id][c_off + 3];
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
    if (c_grp == 0) {
        s_y_w[t_base + r_id] += sum;
    }
}

template <int kG>
__device__ __forceinline__ void flush_4rows_grouped(
    const float reg_tile[kG][kGroupTileRows],
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int t_base,
    int n_members,
    int lane) {
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        if (g < n_members) {
            // 直前メンバーの reduce_tile4_to_sy が s_tile4_w を読み終えるのを待って WAR 競合を防ぐ
            __syncwarp();
            s_tile4_w[0][lane] = reg_tile[g][0];
            s_tile4_w[1][lane] = reg_tile[g][1];
            s_tile4_w[2][lane] = reg_tile[g][2];
            s_tile4_w[3][lane] = reg_tile[g][3];
            reduce_tile4_to_sy(s_tile4_w, s_y[g][warp_id], t_base, lane);
        }
    }
}

template <int kG>
__device__ __forceinline__ void accum_2col_row_grouped(
    uint32_t state_a,
    uint32_t state_b,
    const __half2* __restrict__ s_lut_h2,
    const float xs0_a[kG],
    const float xs1_a[kG],
    const float xs0_b[kG],
    const float xs1_b[kG],
    float reg_tile[kG][kGroupTileRows],
    int dt) {
    const float2 pa = __half22float2(s_lut_h2[state_a]);
    const float2 pb = __half22float2(s_lut_h2[state_b]);
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        reg_tile[g][dt] = fmaf(pa.x, xs0_a[g], fmaf(pa.y, xs1_a[g], fmaf(pb.x, xs0_b[g], pb.y * xs1_b[g])));
    }
}

template <int kG>
__device__ __forceinline__ void accum_1col_row_grouped(
    uint32_t state,
    const __half2* __restrict__ s_lut_h2,
    const float xs0[kG],
    const float xs1[kG],
    float reg_tile[kG][kGroupTileRows],
    int dt) {
    const float2 p = __half22float2(s_lut_h2[state]);
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        reg_tile[g][dt] = fmaf(p.x, xs0[g], p.y * xs1[g]);
    }
}

// 2 列同時復号 + 最大 kG トークン共有積和 (kBits = 2 / 3 / 4 / 5 / 6, v=2)
template <int kBits, int kG>
__device__ __forceinline__ void decode_2col_warps_grouped_v2(
    const uint32_t* __restrict__ w_base0,
    const uint32_t* __restrict__ w_base1,
    const __half2* __restrict__ s_lut_h2,
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int n_members,
    const float xs0_a[kG],
    const float xs1_a[kG],
    const float xs0_b[kG],
    const float xs1_b[kG],
    int lane) {
    constexpr uint32_t kUMask = (1u << kBits) - 1u;
    uint32_t state_a = 0u;
    uint32_t state_b = 0u;
    float reg_tile[kG][kGroupTileRows];

    if constexpr (kBits == 2) {
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t wa = __ldg(&w_base0[static_cast<size_t>(wi) * kWarpSize + lane]);
            uint32_t wb = __ldg(&w_base1[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t ua = wa & kUMask; wa >>= 2;
                    const uint32_t ub = wb & kUMask; wb >>= 2;
                    state_a = ((state_a << 2) | ua) & kStateMask;
                    state_b = ((state_b << 2) | ub) & kStateMask;
                    accum_2col_row_grouped<kG>(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, wi * 16 + q * 4, n_members, lane);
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
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const uint32_t ua = ba & kUMask; ba >>= 3;
                        const uint32_t ub = bb & kUMask; bb >>= 3;
                        state_a = ((state_a << 3) | ua) & kStateMask;
                        state_b = ((state_b << 3) | ub) & kStateMask;
                        accum_2col_row_grouped<kG>(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b, reg_tile, dt);
                    }
                    flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, blk * 32 + q * 8 + h * 4, n_members, lane);
                }
            }
        }
    } else if constexpr (kBits == 4) {
        for (int wi = 0; wi < 16; ++wi) {
            uint32_t wa = __ldg(&w_base0[static_cast<size_t>(wi) * kWarpSize + lane]);
            uint32_t wb = __ldg(&w_base1[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t ua = wa & kUMask; wa >>= 4;
                    const uint32_t ub = wb & kUMask; wb >>= 4;
                    state_a = ((state_a << 4) | ua) & kStateMask;
                    state_b = ((state_b << 4) | ub) & kStateMask;
                    accum_2col_row_grouped<kG>(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, wi * 8 + h * 4, n_members, lane);
            }
        }
    } else if constexpr (kBits == 5) {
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
            for (int s = 0; s < 8; ++s) {
                uint32_t ba = sa[s];
                uint32_t bb = sb[s];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t ua = ba & kUMask; ba >>= 5;
                    const uint32_t ub = bb & kUMask; bb >>= 5;
                    state_a = ((state_a << 5) | ua) & kStateMask;
                    state_b = ((state_b << 5) | ub) & kStateMask;
                    accum_2col_row_grouped<kG>(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, blk * 32 + s * 4, n_members, lane);
            }
        }
    } else {
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t a0 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t a1 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t a2 = __ldg(&w_base0[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t b0 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t b1 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t b2 = __ldg(&w_base1[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t sa[4] = {a0, __funnelshift_r(a0, a1, 24), __funnelshift_r(a1, a2, 16), a2 >> 8};
            const uint32_t sb[4] = {b0, __funnelshift_r(b0, b1, 24), __funnelshift_r(b1, b2, 16), b2 >> 8};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t ba = sa[s];
                uint32_t bb = sb[s];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t ua = ba & kUMask; ba >>= 6;
                    const uint32_t ub = bb & kUMask; bb >>= 6;
                    state_a = ((state_a << 6) | ua) & kStateMask;
                    state_b = ((state_b << 6) | ub) & kStateMask;
                    accum_2col_row_grouped<kG>(state_a, state_b, s_lut_h2, xs0_a, xs1_a, xs0_b, xs1_b, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, blk * 16 + s * 4, n_members, lane);
            }
        }
    }
}

// 1 列余り用 (奇数列ワープ時) グループ復号・共有積和
template <int kBits, int kG>
__device__ __forceinline__ void decode_1col_warp_grouped_v2(
    const uint32_t* __restrict__ w_base,
    const __half2* __restrict__ s_lut_h2,
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int n_members,
    const float xs0[kG],
    const float xs1[kG],
    int lane) {
    constexpr uint32_t kUMask = (1u << kBits) - 1u;
    uint32_t state = 0u;
    float reg_tile[kG][kGroupTileRows];

    if constexpr (kBits == 2) {
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t w = __ldg(&w_base[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t u = w & kUMask; w >>= 2;
                    state = ((state << 2) | u) & kStateMask;
                    accum_1col_row_grouped<kG>(state, s_lut_h2, xs0, xs1, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, wi * 16 + q * 4, n_members, lane);
            }
        }
    } else if constexpr (kBits == 3) {
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t w0 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t w1 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t w2 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t chunks[4] = {w0, __funnelshift_r(w0, w1, 24), __funnelshift_r(w1, w2, 16), w2 >> 8};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t bits = chunks[q];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const uint32_t u = bits & kUMask; bits >>= 3;
                        state = ((state << 3) | u) & kStateMask;
                        accum_1col_row_grouped<kG>(state, s_lut_h2, xs0, xs1, reg_tile, dt);
                    }
                    flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, blk * 32 + q * 8 + h * 4, n_members, lane);
                }
            }
        }
    } else if constexpr (kBits == 4) {
        for (int wi = 0; wi < 16; ++wi) {
            uint32_t w = __ldg(&w_base[static_cast<size_t>(wi) * kWarpSize + lane]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t u = w & kUMask; w >>= 4;
                    state = ((state << 4) | u) & kStateMask;
                    accum_1col_row_grouped<kG>(state, s_lut_h2, xs0, xs1, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, wi * 8 + h * 4, n_members, lane);
            }
        }
    } else if constexpr (kBits == 5) {
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t w0 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 0) * kWarpSize + lane]);
            const uint32_t w1 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 1) * kWarpSize + lane]);
            const uint32_t w2 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 2) * kWarpSize + lane]);
            const uint32_t w3 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 3) * kWarpSize + lane]);
            const uint32_t w4 = __ldg(&w_base[static_cast<size_t>(blk * 5 + 4) * kWarpSize + lane]);
            const uint32_t subs[8] = {
                w0, __funnelshift_r(w0, w1, 20), w1 >> 8, __funnelshift_r(w1, w2, 28),
                __funnelshift_r(w2, w3, 16), w3 >> 4, __funnelshift_r(w3, w4, 24), w4 >> 12,
            };
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t bits = subs[s];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t u = bits & kUMask; bits >>= 5;
                    state = ((state << 5) | u) & kStateMask;
                    accum_1col_row_grouped<kG>(state, s_lut_h2, xs0, xs1, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, blk * 32 + s * 4, n_members, lane);
            }
        }
    } else {
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t w0 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 0) * kWarpSize + lane]);
            const uint32_t w1 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 1) * kWarpSize + lane]);
            const uint32_t w2 = __ldg(&w_base[static_cast<size_t>(blk * 3 + 2) * kWarpSize + lane]);
            const uint32_t subs[4] = {w0, __funnelshift_r(w0, w1, 24), __funnelshift_r(w1, w2, 16), w2 >> 8};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t bits = subs[s];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t u = bits & kUMask; bits >>= 6;
                    state = ((state << 6) | u) & kStateMask;
                    accum_1col_row_grouped<kG>(state, s_lut_h2, xs0, xs1, reg_tile, dt);
                }
                flush_4rows_grouped<kG>(reg_tile, s_tile4_w, s_y, warp_id, blk * 16 + s * 4, n_members, lane);
            }
        }
    }
}

template <int kG>
__device__ __forceinline__ void dispatch_decode_2col_grouped_v2(
    uint8_t mode,
    const uint32_t* __restrict__ w0,
    const uint32_t* __restrict__ w1,
    const __half2* __restrict__ s_lut_h2,
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int n_members,
    const float xs0_a[kG],
    const float xs1_a[kG],
    const float xs0_b[kG],
    const float xs1_b[kG],
    int lane) {
    if (mode == kMode1p00Bit) {
        decode_2col_warps_grouped_v2<2, kG>(w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0_a, xs1_a, xs0_b, xs1_b, lane);
    } else if (mode == kMode1p50Bit) {
        decode_2col_warps_grouped_v2<3, kG>(w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0_a, xs1_a, xs0_b, xs1_b, lane);
    } else if (mode == kMode2p00Bit) {
        decode_2col_warps_grouped_v2<4, kG>(w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0_a, xs1_a, xs0_b, xs1_b, lane);
    } else if (mode == kMode2p50Bit) {
        decode_2col_warps_grouped_v2<5, kG>(w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0_a, xs1_a, xs0_b, xs1_b, lane);
    } else {
        decode_2col_warps_grouped_v2<6, kG>(w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0_a, xs1_a, xs0_b, xs1_b, lane);
    }
}

template <int kG>
__device__ __forceinline__ void dispatch_decode_1col_grouped_v2(
    uint8_t mode,
    const uint32_t* __restrict__ w_base,
    const __half2* __restrict__ s_lut_h2,
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int n_members,
    const float xs0[kG],
    const float xs1[kG],
    int lane) {
    if (mode == kMode1p00Bit) {
        decode_1col_warp_grouped_v2<2, kG>(w_base, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0, xs1, lane);
    } else if (mode == kMode1p50Bit) {
        decode_1col_warp_grouped_v2<3, kG>(w_base, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0, xs1, lane);
    } else if (mode == kMode2p00Bit) {
        decode_1col_warp_grouped_v2<4, kG>(w_base, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0, xs1, lane);
    } else if (mode == kMode2p50Bit) {
        decode_1col_warp_grouped_v2<5, kG>(w_base, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0, xs1, lane);
    } else {
        decode_1col_warp_grouped_v2<6, kG>(w_base, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, xs0, xs1, lane);
    }
}

// グループタイル 2 列処理の kG (1 / 2 / 4 / 8) 統一ディスパッチ
__device__ __forceinline__ void run_2col_grouped_for_tile(
    uint8_t mode,
    const uint32_t* __restrict__ w0,
    const uint32_t* __restrict__ w1,
    const __half2* __restrict__ s_lut_h2,
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int n_members,
    const Ktr3GroupTile& tile,
    size_t x_blk_elem_offset,
    int col_elem_0,
    int col_elem_1,
    float sc0,
    float sc1,
    int lane) {
    if (n_members == 1) {
        const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&tile.x_in[0][x_blk_elem_offset + col_elem_0]));
        const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&tile.x_in[0][x_blk_elem_offset + col_elem_1]));
        const float a0[1] = {xv0.x * sc0};
        const float a1[1] = {xv0.y * sc0};
        const float b0[1] = {xv1.x * sc1};
        const float b1[1] = {xv1.y * sc1};
        dispatch_decode_2col_grouped_v2<1>(mode, w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, 1, a0, a1, b0, b1, lane);
    } else if (n_members == 2) {
        float a0[2], a1[2], b0[2], b1[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&tile.x_in[g][x_blk_elem_offset + col_elem_0]));
            const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&tile.x_in[g][x_blk_elem_offset + col_elem_1]));
            a0[g] = xv0.x * sc0; a1[g] = xv0.y * sc0;
            b0[g] = xv1.x * sc1; b1[g] = xv1.y * sc1;
        }
        dispatch_decode_2col_grouped_v2<2>(mode, w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, 2, a0, a1, b0, b1, lane);
    } else {
        float a0[4], a1[4], b0[4], b1[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < n_members) {
                const float2 xv0 = __ldg(reinterpret_cast<const float2*>(&tile.x_in[g][x_blk_elem_offset + col_elem_0]));
                const float2 xv1 = __ldg(reinterpret_cast<const float2*>(&tile.x_in[g][x_blk_elem_offset + col_elem_1]));
                a0[g] = xv0.x * sc0; a1[g] = xv0.y * sc0;
                b0[g] = xv1.x * sc1; b1[g] = xv1.y * sc1;
            } else {
                a0[g] = 0.0f; a1[g] = 0.0f; b0[g] = 0.0f; b1[g] = 0.0f;
            }
        }
        dispatch_decode_2col_grouped_v2<4>(mode, w0, w1, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, a0, a1, b0, b1, lane);
    }
}

__device__ __forceinline__ void run_1col_grouped_for_tile(
    uint8_t mode,
    const uint32_t* __restrict__ w_base,
    const __half2* __restrict__ s_lut_h2,
    float s_tile4_w[kGroupTileRows][kTileStride],
    float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows],
    int warp_id,
    int n_members,
    const Ktr3GroupTile& tile,
    size_t x_blk_elem_offset,
    int col_elem,
    float sc,
    int lane) {
    if (n_members == 1) {
        const float2 xv = __ldg(reinterpret_cast<const float2*>(&tile.x_in[0][x_blk_elem_offset + col_elem]));
        const float a0[1] = {xv.x * sc};
        const float a1[1] = {xv.y * sc};
        dispatch_decode_1col_grouped_v2<1>(mode, w_base, s_lut_h2, s_tile4_w, s_y, warp_id, 1, a0, a1, lane);
    } else if (n_members == 2) {
        float a0[2], a1[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const float2 xv = __ldg(reinterpret_cast<const float2*>(&tile.x_in[g][x_blk_elem_offset + col_elem]));
            a0[g] = xv.x * sc; a1[g] = xv.y * sc;
        }
        dispatch_decode_1col_grouped_v2<2>(mode, w_base, s_lut_h2, s_tile4_w, s_y, warp_id, 2, a0, a1, lane);
    } else {
        float a0[4], a1[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < n_members) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(&tile.x_in[g][x_blk_elem_offset + col_elem]));
                a0[g] = xv.x * sc; a1[g] = xv.y * sc;
            } else {
                a0[g] = 0.0f; a1[g] = 0.0f;
            }
        }
        dispatch_decode_1col_grouped_v2<4>(mode, w_base, s_lut_h2, s_tile4_w, s_y, warp_id, n_members, a0, a1, lane);
    }
}

// Grouped-Expert KTR3 W1 / W3 (Gate / Up) 重み再利用カーネル
// Grid: (n_row_strips = M/128, split_k, grid_tiles)
//   - d_n_tiles != nullptr の場合は GPU 上の確定タイル数を読み、超過ブロックは 1 サイクルで即時終了する。
__global__ void __launch_bounds__(kGemvThreadsPerBlock, 4) kernel_ktr3_grouped_gu_v2(
    const Ktr3GroupTile* __restrict__ tiles,
    const int* __restrict__ d_n_tiles,
    int n_tiles_host,
    TrellisLutTable luts,
    int ffn_dim,
    int hidden_dim,
    int split_k) {
    const int s_row_global = blockIdx.x;
    const int sk           = blockIdx.y;
    const int tile_idx     = blockIdx.z;

    const int n_tiles = (d_n_tiles != nullptr) ? (*d_n_tiles) : n_tiles_host;
    if (tile_idx >= n_tiles) return;

    const int n_row_strips = ffn_dim / kStripRows;
    if (s_row_global >= n_row_strips) return;

    const Ktr3GroupTile tile = tiles[tile_idx];
    const int n_members = static_cast<int>(tile.n_members);
    if (n_members <= 0) return;

    const Ktr3ExpertHeader* hdr = reinterpret_cast<const Ktr3ExpertHeader*>(tile.exp_buf);
    const int blk_id      = s_row_global >> 1;
    const int s_row_local = s_row_global & 1;
    const uint8_t mode    = hdr->block_modes[blk_id];
    const uint32_t eff_mask = hdr->active_block_mask_static & tile.runtime_blk_mask;
    const int tid = threadIdx.x;

    // 静的削除または動的スキップ対象ブロックは全メンバーへ 0 を書いて即時終了 (DRAM 読込 0 B)
    if (mode == kModePruned0Bit || ((eff_mask >> blk_id) & 1u) == 0u) {
        if (sk == 0 && split_k == 1) {
            for (int g = 0; g < n_members; ++g) {
                float* y_strip = tile.y_out[g] + static_cast<size_t>(s_row_global) * static_cast<size_t>(kStripRows);
                for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
                    y_strip[t] = 0.0f;
                }
            }
        }
        return;
    }

    const uint32_t mat_off = tile.is_w3 ? hdr->w3_off[blk_id] : hdr->w1_off[blk_id];
    const uint8_t* mat_buf = tile.exp_buf + mat_off;
    const int n_col_warps  = (hidden_dim / kVDimUnified) / kWarpSize;
    const int wps          = mode_to_words_per_strip(mode);
    const size_t scales_bytes = static_cast<size_t>(kStripsPerNeuronBlock) * static_cast<size_t>(n_col_warps) *
                                static_cast<size_t>(kWarpSize) * sizeof(__half);
    const size_t words_offset = (scales_bytes + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);

    const __half2* lut_h2 = luts.d_luts[mode_to_rate_idx(mode)];
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    __shared__ __half2 s_lut_h2[kNumStates];
    __shared__ float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows];
    __shared__ float s_tile4[kGemvWarpsPerBlock][kGroupTileRows][kTileStride];

    for (int i = tid; i < kNumStates; i += kGemvThreadsPerBlock) {
        s_lut_h2[i] = lut_h2[i];
    }
    const int sy_elems = n_members * kGemvWarpsPerBlock * kStripRows;
    float* s_y_flat = &s_y[0][0][0];
    for (int i = tid; i < sy_elems; i += kGemvThreadsPerBlock) {
        s_y_flat[i] = 0.0f;
    }
    __syncthreads();

    const __half* scales_all   = reinterpret_cast<const __half*>(mat_buf);
    const uint32_t* words_all  = reinterpret_cast<const uint32_t*>(mat_buf + words_offset);
    const size_t strip_warp_base = static_cast<size_t>(s_row_local) * static_cast<size_t>(n_col_warps);
    const int cg_beg  = (n_col_warps * sk) / split_k;
    const int cg_end  = (n_col_warps * (sk + 1)) / split_k;
    const int n_cg    = cg_end - cg_beg;
    const int n_pairs = n_cg >> 1;

    for (int p = warp_id; p < n_pairs; p += kGemvWarpsPerBlock) {
        const int cg0 = cg_beg + (p << 1);
        const int cg1 = cg0 + 1;
        const size_t sw0 = strip_warp_base + static_cast<size_t>(cg0);
        const size_t sw1 = strip_warp_base + static_cast<size_t>(cg1);
        const float sc0 = __half2float(__ldg(&scales_all[sw0 * kWarpSize + lane]));
        const float sc1 = __half2float(__ldg(&scales_all[sw1 * kWarpSize + lane]));
        const uint32_t* w0 = words_all + sw0 * static_cast<size_t>(wps) * kWarpSize;
        const uint32_t* w1 = words_all + sw1 * static_cast<size_t>(wps) * kWarpSize;
        const int col0 = (cg0 * kWarpSize + lane) * 2;
        const int col1 = (cg1 * kWarpSize + lane) * 2;
        run_2col_grouped_for_tile(
            mode, w0, w1, s_lut_h2, s_tile4[warp_id], s_y, warp_id, n_members,
            tile, 0u, col0, col1, sc0, sc1, lane);
    }
    if ((n_cg & 1) && warp_id == 0) {
        const int cg = cg_end - 1;
        const size_t sw_idx = strip_warp_base + static_cast<size_t>(cg);
        const float sc = __half2float(__ldg(&scales_all[sw_idx * kWarpSize + lane]));
        const uint32_t* w_base = words_all + sw_idx * static_cast<size_t>(wps) * kWarpSize;
        const int col = (cg * kWarpSize + lane) * 2;
        run_1col_grouped_for_tile(
            mode, w_base, s_lut_h2, s_tile4[warp_id], s_y, warp_id, n_members,
            tile, 0u, col, sc, lane);
    }
    __syncthreads();

    for (int g = 0; g < n_members; ++g) {
        float* y_strip = tile.y_out[g] + static_cast<size_t>(s_row_global) * static_cast<size_t>(kStripRows);
        for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kGemvWarpsPerBlock; ++w) {
                acc += s_y[g][w][t];
            }
            if (split_k > 1) {
                atomicAdd(&y_strip[t], acc);
            } else {
                y_strip[t] = acc;
            }
        }
    }
}

// Grouped-Expert KTR3 W2 (Down) ブロック混合レート 重み再利用カーネル
// Grid: (n_row_strips = D/128, split_k, grid_tiles)
__global__ void __launch_bounds__(kGemvThreadsPerBlock, 2) kernel_ktr3_grouped_down_v2(
    const Ktr3GroupTile* __restrict__ tiles,
    const int* __restrict__ d_n_tiles,
    int n_tiles_host,
    TrellisLutTable luts,
    int hidden_dim,
    int ffn_dim,
    int split_k) {
    const int s_row    = blockIdx.x;
    const int sk       = blockIdx.y;
    const int tile_idx = blockIdx.z;

    const int n_tiles = (d_n_tiles != nullptr) ? (*d_n_tiles) : n_tiles_host;
    if (tile_idx >= n_tiles) return;

    const int n_row_strips = hidden_dim / kStripRows;
    if (s_row >= n_row_strips) return;

    const Ktr3GroupTile tile = tiles[tile_idx];
    const int n_members = static_cast<int>(tile.n_members);
    if (n_members <= 0) return;

    const Ktr3ExpertHeader* hdr = reinterpret_cast<const Ktr3ExpertHeader*>(tile.exp_buf);
    const int n_blocks      = static_cast<int>(hdr->n_blocks);
    const uint32_t eff_mask = hdr->active_block_mask_static & tile.runtime_blk_mask;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    // 5 LUT (20 KiB) + s_y (16 KiB) + s_tile4 (2.1 KiB) = 38.6 KiB (< 48 KiB 静的共有メモリ上限)
    __shared__ __half2 s_luts_h2[kNumRateModes][kNumStates];
    __shared__ float s_y[kGroupTileMaxTokens][kGemvWarpsPerBlock][kStripRows];
    __shared__ float s_tile4[kGemvWarpsPerBlock][kGroupTileRows][kTileStride];

    uint32_t used_rate_mask = 0u;
    for (int b = 0; b < n_blocks; ++b) {
        if (((eff_mask >> b) & 1u) != 0u) {
            const uint8_t md = hdr->block_modes[b];
            if (md != kModePruned0Bit) {
                used_rate_mask |= (1u << mode_to_rate_idx(md));
            }
        }
    }
    for (int r = 0; r < kNumRateModes; ++r) {
        if ((used_rate_mask & (1u << r)) != 0u) {
            const __half2* src_lut = luts.d_luts[r];
            for (int i = tid; i < kNumStates; i += kGemvThreadsPerBlock) {
                s_luts_h2[r][i] = src_lut[i];
            }
        }
    }
    const int sy_elems = n_members * kGemvWarpsPerBlock * kStripRows;
    float* s_y_flat = &s_y[0][0][0];
    for (int i = tid; i < sy_elems; i += kGemvThreadsPerBlock) {
        s_y_flat[i] = 0.0f;
    }
    __syncthreads();

    int job_blk[kMaxBlocksPerExpert * 2];
    int job_sub[kMaxBlocksPerExpert * 2];
    int n_jobs = 0;
    for (int b = 0; b < n_blocks; ++b) {
        if (((eff_mask >> b) & 1u) == 0u) continue;
        if (hdr->block_modes[b] == kModePruned0Bit) continue;
        job_blk[n_jobs] = b; job_sub[n_jobs] = 0; ++n_jobs;
        job_blk[n_jobs] = b; job_sub[n_jobs] = 1; ++n_jobs;
    }

    const int j_beg = (n_jobs * sk) / split_k;
    const int j_end = (n_jobs * (sk + 1)) / split_k;
    const size_t w2_scales_bytes = static_cast<size_t>(n_row_strips) * static_cast<size_t>(kColWarpsPerNeuronBlock) *
                                   static_cast<size_t>(kWarpSize) * sizeof(__half);
    const size_t w2_words_offset = (w2_scales_bytes + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);

    for (int j = j_beg + warp_id; j < j_end; j += kGemvWarpsPerBlock) {
        const int b   = job_blk[j];
        const int cg0 = job_sub[j] * 2;
        const int cg1 = cg0 + 1;
        const uint8_t mode = hdr->block_modes[b];
        const int wps      = mode_to_words_per_strip(mode);
        const uint8_t* mat_buf     = tile.exp_buf + hdr->w2_off[b];
        const __half* scales_all   = reinterpret_cast<const __half*>(mat_buf);
        const uint32_t* words_all  = reinterpret_cast<const uint32_t*>(mat_buf + w2_words_offset);

        const size_t strip_warp_base = static_cast<size_t>(s_row) * static_cast<size_t>(kColWarpsPerNeuronBlock);
        const size_t sw0 = strip_warp_base + static_cast<size_t>(cg0);
        const size_t sw1 = strip_warp_base + static_cast<size_t>(cg1);
        const float sc0 = __half2float(__ldg(&scales_all[sw0 * kWarpSize + lane]));
        const float sc1 = __half2float(__ldg(&scales_all[sw1 * kWarpSize + lane]));
        const uint32_t* w0 = words_all + sw0 * static_cast<size_t>(wps) * kWarpSize;
        const uint32_t* w1 = words_all + sw1 * static_cast<size_t>(wps) * kWarpSize;

        const size_t x_blk_off = static_cast<size_t>(b) * static_cast<size_t>(kBlockNeurons);
        const int col0 = (cg0 * kWarpSize + lane) * 2;
        const int col1 = (cg1 * kWarpSize + lane) * 2;
        const __half2* s_lut_h2 = s_luts_h2[mode_to_rate_idx(mode)];
        run_2col_grouped_for_tile(
            mode, w0, w1, s_lut_h2, s_tile4[warp_id], s_y, warp_id, n_members,
            tile, x_blk_off, col0, col1, sc0, sc1, lane);
    }
    __syncthreads();

    for (int g = 0; g < n_members; ++g) {
        float* y_strip = tile.y_out[g] + static_cast<size_t>(s_row) * static_cast<size_t>(kStripRows);
        for (int t = tid; t < kStripRows; t += kGemvThreadsPerBlock) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kGemvWarpsPerBlock; ++w) {
                acc += s_y[g][w][t];
            }
            if (split_k > 1) {
                atomicAdd(&y_strip[t], acc);
            } else {
                y_strip[t] = acc;
            }
        }
    }
}

inline void launch_ktr3_grouped_gu_v2(
    const Ktr3GroupTile* d_tiles,
    const int* d_n_tiles,
    int grid_tiles,
    int split_k,
    const TrellisLutTable& luts,
    int ffn_dim,
    int hidden_dim,
    cudaStream_t st) {
    if (grid_tiles <= 0) return;
    const int n_row_strips = ffn_dim / kStripRows;
    dim3 grid(n_row_strips, split_k, grid_tiles);
    kernel_ktr3_grouped_gu_v2<<<grid, kGemvThreadsPerBlock, 0, st>>>(
        d_tiles, d_n_tiles, grid_tiles, luts, ffn_dim, hidden_dim, split_k);
}

inline void launch_ktr3_grouped_down_v2(
    const Ktr3GroupTile* d_tiles,
    const int* d_n_tiles,
    int grid_tiles,
    int split_k,
    const TrellisLutTable& luts,
    int hidden_dim,
    int ffn_dim,
    cudaStream_t st) {
    if (grid_tiles <= 0) return;
    const int n_row_strips = hidden_dim / kStripRows;
    dim3 grid(n_row_strips, split_k, grid_tiles);
    kernel_ktr3_grouped_down_v2<<<grid, kGemvThreadsPerBlock, 0, st>>>(
        d_tiles, d_n_tiles, grid_tiles, luts, hidden_dim, ffn_dim, split_k);
}

}  // namespace kisn_trellis
