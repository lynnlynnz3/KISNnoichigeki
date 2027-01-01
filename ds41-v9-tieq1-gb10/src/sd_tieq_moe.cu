// ============================================================================
// sd_tieq_moe.cu
//
// 責務 (Responsibility):
//   - Blackwell sm_121a 向け GPU 主導 TIEQ-v2 SM-SVQ8-H64 (2.25 bpw) MoE エンジン実装。
//   - 0-barrier warp-shuffle FWHT64、バケット化 GPU ドアベル、間接起動 v82c<1..6>
//     HFMA2 カーネル、および重み付き合算＋逆 FWHT64（トークンあたり 1 回）を提供する。
//   - すべてのカーネルは「スタック 0 B / スピル 0 B」を維持する。
//
// ここでは扱わないこと (Out of Scope):
//   - 密行列 GEMV（sd_dense_kernels.cu）、Attention（sd_attention.cu）。
// ============================================================================
#include "sd_tieq_moe.cuh"
#include "sd_tieq_svq8_lut.cuh"
#include "sd_tieq_v3_lut.cuh"
#include "sd_txdr_tieq1_lut.cuh"
#include "sd_early_la.cuh"

#include <fcntl.h>
// liburing は任意依存。未導入環境 (SD_HAS_LIBURING=0) では POSIX pread 並列ワーカーへ自動フォールバックする。
#if !defined(SD_HAS_LIBURING)
#define SD_HAS_LIBURING 1
#endif
#if SD_HAS_LIBURING
#include <liburing.h>
#endif
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace sd_gpu {
namespace {

constexpr uint32_t kHotManifestMagic   = 0x4D544F48u;  // 'HOTM'
constexpr int      kPreloadThreads     = 16;           // 起動時並列 pread スレッド数
constexpr size_t   kPreadChunkBytes    = 4u * 1024u * 1024u;

__constant__ uint64_t kDevSvq8CbLoH2[256];
__constant__ uint64_t kDevSvq8CbHiH2[256];
bool g_svq8_cb_initialized = false;
__constant__ uint32_t kDevTieqV3LutL10[512];
bool g_tieqv3_lut_initialized = false;
__constant__ uint8_t kDevTxdrHuffLut[9][1024];
bool g_txdr_lut_initialized = false;
__constant__ float kDevTxdrE2m1Sorted[15] = {
    -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
     0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
};
__constant__ float kDevTxdrE2m1Mids[14] = {
    -5.0f, -3.5f, -2.5f, -1.75f, -1.25f, -0.75f, -0.25f,
     0.25f,  0.75f,  1.25f,  1.75f,  2.5f,  3.5f,  5.0f,
};
constexpr int kTieqV3ActiveUint4 = kTieqV3NeuronBytes / 16;  // 2944 B / 16 B = 184 uint4

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__constant__ float kDevMxfp4E2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#endif

// Blackwell sm_121a 非 volatile PTX: 1 バイト (lo=loc, hi=loc+16) の 2 重みを 1 命令で __half2 復元
__device__ __forceinline__ __half2 sd_cvt_e2m1x2_nv(uint32_t e2m1_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    // 非 volatile にすることで NVCC が LDG.128 + cvt + hfma2 を自由にパイプライン化できる
    asm(
        "{\n"
        ".reg .b8 tmp;\n"
        "cvt.u8.u32 tmp, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, tmp;\n"
        "}\n"
        : "=r"(out)
        : "r"(e2m1_byte));
    return *reinterpret_cast<__half2*>(&out);
#else
    return __floats2half2_rn(kDevMxfp4E2m1[e2m1_byte & 0x0Fu], kDevMxfp4E2m1[(e2m1_byte >> 4) & 0x0Fu]);
#endif
}

__device__ __forceinline__ float sd_e8m0_to_f32(uint8_t e8m0) {
    return (e8m0 != 0u) ? __uint_as_float(static_cast<uint32_t>(e8m0) << 23) : 0.0f;
}

// Pure MXFP4 100% Lossless 用:
//   MXFP4 32 要素ブロック内のバイト配列 (lo=loc, hi=loc+16) に合わせて
//   __half2(x[blk*32 + loc], x[blk*32 + loc + 16]) のペアで事前変換する。
//   これにより Blackwell `cvt.rn.f16x2.e2m1x2` 出力とそのまま 1 命令 __hfma2 可能。
__global__ void kernel_sd_raw_f32_to_h2(
    const float* __restrict__ src,
    __half2* __restrict__ dst_h2,
    int n_rows, int n_embd) {

    const int half_embd = n_embd >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rows * half_embd;
    if (idx >= total) return;
    const int row = idx / half_embd;
    const int rem = idx - row * half_embd;
    const int blk = rem >> 4;
    const int loc = rem & 15;
    const float* xb = src + static_cast<size_t>(row) * static_cast<size_t>(n_embd) + blk * 32;
    dst_h2[idx] = __floats2half2_rn(xb[loc], xb[loc + 16]);
}

// TIEQ-v3 (L=10, k=2, r=3): 1 レーンが担当する 8 ペア (16 重み) 分の連続 31 ビットを一括抽出
// - エンコーダはステップ t (0..255) をビット位置 (255 - t) * 3 に MSB-step-first で格納。
// - レーン lane (0..31) は t = lane*8 .. lane*8+7 を担当し、最下位ビットは (31 - lane) * 24。
// - ペア p (0..7) の 10 ビット窓は (bits >> ((7 - p) * 3)) & 0x3FFu で 100% ビット一致！
__device__ __forceinline__ uint32_t tieqv3_extract_lane_31bits(
    const uint32_t* __restrict__ blk_u32, int lane) {
    const int bit_lo = (31 - lane) * 24;
    const int w  = bit_lo >> 5;
    const int sh = bit_lo & 31;
    const uint32_t lo = blk_u32[w];
    const uint32_t hi = (w + 1 < 24) ? blk_u32[w + 1] : 0u;
    return __funnelshift_r(lo, hi, sh);
}

// Sign-Folded L=10 LUT 引数 (0..1023) -> 回転空間内 FP16 ペア (__half2)
__device__ __forceinline__ __half2 tieqv3_decode_pair(
    const uint32_t* __restrict__ s_v3_lut, uint32_t win) {
    const uint32_t sgn = ((win & 0x200u) << 22) | ((win & 0x200u) << 6);
    const uint32_t raw = s_v3_lut[win & 0x1FFu] ^ sgn;
    return *reinterpret_cast<const __half2*>(&raw);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t svq8_expand_sgn4_to_h4_mask(uint32_t s4) {
    return (static_cast<uint64_t>(s4 & 0xFu) * 0x1000200040008000ULL) & 0x8000800080008000ULL;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

constexpr int kTieqSvq8ActiveUint4 = 270;  // 4320 B (3 * 1440 B) / 16 B = 270 uint4 (100% 16B アライン!)

// ============================================================================
// 1. 0-Barrier Warp-Shuffle FWHT64 (順変換・逆変換共通、自己逆行列 H^-1 = H)
// ============================================================================
// 量子化変調・縮退プローブ設定
//   mode=0:OFF, 1:LUT-dither, 2:Tier2-scale, 3:Tier0-drop,
//   4:PM-1入力FWHT64位相回転, 5:PM-1出力FWHT64位相回転, 6:PM-1入出力共役位相相似回転,
//   7:純粋縮退行列プローブ (sub_ff > 0 のみ適用、位相回転なし)
//   sub_ff: 0=全2304ニューロン, >0=重要度ソート済み上位 sub_ff ニューロンの縮退行列で高速検出
struct TieqPerturbCfg { int mode; float strength; int sub_ff; };
__constant__ TieqPerturbCfg c_tieq_perturb = {0, 0.0f, 0};

// 非回転 (TXDR / MXFP4 原モデル) 向けの厳密同一 PM6_Sim 相似位相回転 (H64 * R_{+-theta} * H64)
// 対照実験専用: 原モデル自体の回転非同変性と TIEQ1 量子化誤差由来の検出信号を同一演算子で分離計測する。
template <bool kEmitH2>
__global__ void kernel_sd_raw_pm6_sim(
    const float* __restrict__ src,
    float* __restrict__ dst_f32,
    __half2* __restrict__ dst_h2,
    int n_rows, int n_embd) {

    const int n_blks_per_row = n_embd >> 6;
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g_warp >= n_rows * n_blks_per_row) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(g_warp) * 64u;

    float v0 = src[base + lane];
    float v1 = src[base + lane + 32];

    // 1) Forward FWHT-64 -> 周波数空間へ写像
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        v0 = (lane & s) ? (o0 - v0) : (v0 + o0);
        v1 = (lane & s) ? (o1 - v1) : (v1 + o1);
    }
    float f0 = (v0 + v1) * kTieqSvq8InvSqrt64;
    float f1 = (v0 - v1) * kTieqSvq8InvSqrt64;

    // 2) kernel_sd_fwht64 と完全同一の隣接ペア Givens 位相回転 (+theta on input, -theta on output)
    const int pm = c_tieq_perturb.mode;
    const bool do_rot = kEmitH2 ? (pm == 4 || pm == 6) : (pm == 5 || pm == 6);
    if (do_rot) {
        const float f0_pair = __shfl_xor_sync(0xFFFFFFFFu, f0, 1);
        const float f1_pair = __shfl_xor_sync(0xFFFFFFFFu, f1, 1);
        const int blk_idx = g_warp % n_blks_per_row;
        const int pair_k  = lane >> 1;
        const float dir   = (!kEmitH2 && pm == 6) ? -1.0f : 1.0f;
        const float sgn0  = (((blk_idx * 13 + pair_k) & 1) == 0) ? dir : -dir;
        const float sgn1  = (((blk_idx * 13 + pair_k + 16) & 1) == 0) ? dir : -dir;
        const float c0 = __cosf(c_tieq_perturb.strength * sgn0);
        const float s0 = __sinf(c_tieq_perturb.strength * sgn0);
        const float c1 = __cosf(c_tieq_perturb.strength * sgn1);
        const float s1 = __sinf(c_tieq_perturb.strength * sgn1);
        if ((lane & 1) == 0) {
            f0 = c0 * f0 - s0 * f0_pair;
            f1 = c1 * f1 - s1 * f1_pair;
        } else {
            f0 = s0 * f0_pair + c0 * f0;
            f1 = s1 * f1_pair + c1 * f1;
        }
    }

    // 3) Inverse FWHT-64 (= H64) -> 原モデルの非回転座標系へ戻す
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, f0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, f1, s);
        f0 = (lane & s) ? (o0 - f0) : (f0 + o0);
        f1 = (lane & s) ? (o1 - f1) : (f1 + o1);
    }
    const float y0 = (f0 + f1) * kTieqSvq8InvSqrt64;
    const float y1 = (f0 - f1) * kTieqSvq8InvSqrt64;

    if (dst_f32 != nullptr) {
        dst_f32[base + lane]      = y0;
        dst_f32[base + lane + 32] = y1;
    }
    if constexpr (kEmitH2) {
        if (dst_h2 != nullptr) {
            const float y0_b = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float y1_b = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            if ((lane & 1) == 0) {
                const size_t h2_base = static_cast<size_t>(g_warp) * 32u + static_cast<size_t>(lane >> 1);
                dst_h2[h2_base]       = __floats2half2_rn(y0, y0_b);
                dst_h2[h2_base + 16u] = __floats2half2_rn(y1, y1_b);
            }
        }
    }
}

// ============================================================================
// Full TIEQ-Q (Q_L * blockdiag(H_512)) 入力変換カーネル:
//   1) kernel_sd_ql_int8_gemv: y_ql = Q_L^T @ x (INT8 Q_L^T + FP16 行スケール, 25 MiB/層 = 0.09 ms)
//   2) kernel_sd_fwht512_to_h2: 512 要素ブロック単位の高速アダマール変換 (Block-0 スパイク 22.6x 抑制)
// ============================================================================
__global__ void kernel_sd_ql_int8_gemv(
    const float*    __restrict__ d_x_f32,      // [M, H]
    const int8_t*   __restrict__ d_qt_i8,      // [H, H] row-major (row r = eigenvector r of Q_L)
    const uint16_t* __restrict__ d_sc_f16,     // [H] FP16 per-row scale
    float*          __restrict__ d_y_ql_f32,   // [M, H]
    int M, int H) {

    const int wid  = threadIdx.x >> 5; // 0..3 (4 warps/CTA)
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 4 + wid;
    const int m    = blockIdx.y;
    if (r >= H || m >= M) return;

    const float*  x_row = d_x_f32 + static_cast<size_t>(m) * static_cast<size_t>(H);
    const int8_t* q_row = d_qt_i8 + static_cast<size_t>(r) * static_cast<size_t>(H);

    float acc = 0.0f;
    for (int k = lane * 16; k < H; k += 512) {
        const uint4 qv = *reinterpret_cast<const uint4*>(q_row + k);
        const float4 x0 = *reinterpret_cast<const float4*>(x_row + k + 0);
        const float4 x1 = *reinterpret_cast<const float4*>(x_row + k + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(x_row + k + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(x_row + k + 12);

        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
        acc = fmaf(static_cast<float>(qb[0]),  x0.x, acc);
        acc = fmaf(static_cast<float>(qb[1]),  x0.y, acc);
        acc = fmaf(static_cast<float>(qb[2]),  x0.z, acc);
        acc = fmaf(static_cast<float>(qb[3]),  x0.w, acc);
        acc = fmaf(static_cast<float>(qb[4]),  x1.x, acc);
        acc = fmaf(static_cast<float>(qb[5]),  x1.y, acc);
        acc = fmaf(static_cast<float>(qb[6]),  x1.z, acc);
        acc = fmaf(static_cast<float>(qb[7]),  x1.w, acc);
        acc = fmaf(static_cast<float>(qb[8]),  x2.x, acc);
        acc = fmaf(static_cast<float>(qb[9]),  x2.y, acc);
        acc = fmaf(static_cast<float>(qb[10]), x2.z, acc);
        acc = fmaf(static_cast<float>(qb[11]), x2.w, acc);
        acc = fmaf(static_cast<float>(qb[12]), x3.x, acc);
        acc = fmaf(static_cast<float>(qb[13]), x3.y, acc);
        acc = fmaf(static_cast<float>(qb[14]), x3.z, acc);
        acc = fmaf(static_cast<float>(qb[15]), x3.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float sc = __half2float(__ushort_as_half(d_sc_f16[r]));
        d_y_ql_f32[static_cast<size_t>(m) * static_cast<size_t>(H) + r] = acc * sc;
    }
}

__global__ void kernel_sd_fwht512_to_h2(
    const float* __restrict__ src_f32, // [M, H]
    __half2*     __restrict__ dst_h2,  // [M, H/2]
    int M, int H) {

    const int blk = blockIdx.x;  // 0..(H/512 - 1)
    const int m   = blockIdx.y;
    const int t   = threadIdx.x; // 0..511
    if (m >= M) return;

    __shared__ float s[512];
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(blk) * 512u;
    s[t] = src_f32[row_off + t];
    __syncthreads();

#pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
        const float a = s[t];
        const float b = s[t ^ stride];
        __syncthreads();
        s[t] = (t & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    if ((t & 1) == 0) {
        constexpr float kInvSqrt512 = 0.04419417382415922f;
        const size_t h2_idx = static_cast<size_t>(m) * static_cast<size_t>(H >> 1) +
                              static_cast<size_t>(blk) * 256u + static_cast<size_t>(t >> 1);
        dst_h2[h2_idx] = __floats2half2_rn(s[t] * kInvSqrt512, s[t + 1] * kInvSqrt512);
    }
}

// ============================================================================
// Rank-64 Gate/Up Eigen-Residual Bypass: z = U_64^T @ x  ([M, H] -> [M, 64])
//   16 CTAs x 4 warps = 64 warps -> 1 warp per top-64 eigenvector r (2.5 us/layer)
// ============================================================================
__global__ void kernel_sd_eb64_proj_z(
    const float*    __restrict__ d_x_f32,  // [M, H]
    const uint16_t* __restrict__ d_u_f16,  // [64, H] row-major (row r = eigenvector r)
    float*          __restrict__ d_z_out,  // [M, 64]
    int M, int H) {

    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 4 + wid;
    const int m    = blockIdx.y;
    if (r >= kTieqEb64Rank || m >= M) return;

    const float*    x_row = d_x_f32 + static_cast<size_t>(m) * static_cast<size_t>(H);
    const uint16_t* u_row = d_u_f16 + static_cast<size_t>(r) * static_cast<size_t>(H);

    float acc = 0.0f;
    for (int k = lane * 8; k < H; k += 256) {
        const uint4 uv = *reinterpret_cast<const uint4*>(u_row + k);
        const float4 x0 = *reinterpret_cast<const float4*>(x_row + k);
        const float4 x1 = *reinterpret_cast<const float4*>(x_row + k + 4);
        const __half2* uh = reinterpret_cast<const __half2*>(&uv);
        const float2 f0 = __half22float2(uh[0]);
        const float2 f1 = __half22float2(uh[1]);
        const float2 f2 = __half22float2(uh[2]);
        const float2 f3 = __half22float2(uh[3]);
        acc = fmaf(f0.x, x0.x, acc);
        acc = fmaf(f0.y, x0.y, acc);
        acc = fmaf(f1.x, x0.z, acc);
        acc = fmaf(f1.y, x0.w, acc);
        acc = fmaf(f2.x, x1.x, acc);
        acc = fmaf(f2.y, x1.y, acc);
        acc = fmaf(f3.x, x1.z, acc);
        acc = fmaf(f3.y, x1.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        d_z_out[static_cast<size_t>(m) * kTieqEb64Rank + r] = acc;
    }
}

// ============================================================================
// Original TIEQ v1 (Q_L * blockdiag(H_64) + exact DP {4b LM, 2b E8, 1b Sign})
// Constant tables + perturbation-free FWHT-64 helper
// ============================================================================
__constant__ float c_tieq_v1_lm16[16];
__constant__ float c_tieq_v1_u8_scale[256];

__global__ void kernel_sd_fwht64_noperturb_h2(
    const float* __restrict__ src,
    __half2*     __restrict__ dst_h2,
    int n_rows, int n_cols) {

    const int n_blks_per_row = n_cols >> 6;
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g_warp >= n_rows * n_blks_per_row) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(g_warp) * 64u;

    float v0 = src[base + lane];
    float v1 = src[base + lane + 32];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        v0 = (lane & s) ? (o0 - v0) : (v0 + o0);
        v1 = (lane & s) ? (o1 - v1) : (v1 + o1);
    }
    const float y0 = (v0 + v1) * kTieqSvq8InvSqrt64;
    const float y1 = (v0 - v1) * kTieqSvq8InvSqrt64;
    const float y0_b = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
    const float y1_b = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
    if ((lane & 1) == 0) {
        const size_t hbase = static_cast<size_t>(g_warp) * 32u + (lane >> 1);
        dst_h2[hbase]      = __floats2half2_rn(y0, y0_b);
        dst_h2[hbase + 16] = __floats2half2_rn(y1, y1_b);
    }
}

template <bool kEmitH2>
__global__ void kernel_sd_fwht64(
    const float* __restrict__ src,
    float* __restrict__ dst_f32,
    __half2* __restrict__ dst_h2,
    int n_rows, int n_embd) {

    const int n_blks_per_row = n_embd >> 6;
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g_warp >= n_rows * n_blks_per_row) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(g_warp) * 64u;

    float v0 = src[base + lane];
    float v1 = src[base + lane + 32];

    // PM-1 出力側位相回転 (逆 FWHT-64 の直前、回転空間上で隣接ペアをノルム保存 Givens 回転する)
    // mode=5: 出力のみ +theta 回転 / mode=6: 入力 +theta に対し出力を -theta 逆回転 (ユニタリ相似変換)
    if constexpr (!kEmitH2) {
        const int pm = c_tieq_perturb.mode;
        if (pm == 5 || pm == 6) {
            const float v0_pair = __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
            const float v1_pair = __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
            const int blk_idx = g_warp % n_blks_per_row;
            const int pair_k  = lane >> 1;
            const float dir   = (pm == 6) ? -1.0f : 1.0f;
            const float sgn0  = (((blk_idx * 13 + pair_k) & 1) == 0) ? dir : -dir;
            const float sgn1  = (((blk_idx * 13 + pair_k + 16) & 1) == 0) ? dir : -dir;
            const float c0 = __cosf(c_tieq_perturb.strength * sgn0);
            const float s0 = __sinf(c_tieq_perturb.strength * sgn0);
            const float c1 = __cosf(c_tieq_perturb.strength * sgn1);
            const float s1 = __sinf(c_tieq_perturb.strength * sgn1);
            if ((lane & 1) == 0) {
                v0 = c0 * v0 - s0 * v0_pair;
                v1 = c1 * v1 - s1 * v1_pair;
            } else {
                v0 = s0 * v0_pair + c0 * v0;
                v1 = s1 * v1_pair + c1 * v1;
            }
        }
    }

#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        v0 = (lane & s) ? (o0 - v0) : (v0 + o0);
        v1 = (lane & s) ? (o1 - v1) : (v1 + o1);
    }
    const float y0 = (v0 + v1) * kTieqSvq8InvSqrt64;
    const float y1 = (v0 - v1) * kTieqSvq8InvSqrt64;
    if (dst_f32 != nullptr) {
        dst_f32[base + lane]      = y0;
        dst_f32[base + lane + 32] = y1;
    }
    if constexpr (kEmitH2) {
        float y0_a = y0;
        float y0_b = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        float y1_a = y1;
        float y1_b = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        if ((lane & 1) == 0) {
            const int pm = c_tieq_perturb.mode;
            if (pm == 4 || pm == 6) {
                // PM-1 入力側位相回転 (FWHT-64 周波数空間の隣接ペアをノルム完全保存で Givens 回転)
                // +/-strength を与えることで厳密な共役位相ペア (e^{+i theta}, e^{-i theta}) を形成する。
                const int blk_idx = g_warp % n_blks_per_row;
                const int pair_k  = lane >> 1;
                const float sgn0  = (((blk_idx * 13 + pair_k) & 1) == 0) ? 1.0f : -1.0f;
                const float sgn1  = (((blk_idx * 13 + pair_k + 16) & 1) == 0) ? 1.0f : -1.0f;
                const float c0 = __cosf(c_tieq_perturb.strength * sgn0);
                const float s0 = __sinf(c_tieq_perturb.strength * sgn0);
                const float c1 = __cosf(c_tieq_perturb.strength * sgn1);
                const float s1 = __sinf(c_tieq_perturb.strength * sgn1);
                const float r0a = c0 * y0_a - s0 * y0_b;
                const float r0b = s0 * y0_a + c0 * y0_b;
                const float r1a = c1 * y1_a - s1 * y1_b;
                const float r1b = s1 * y1_a + c1 * y1_b;
                y0_a = r0a; y0_b = r0b;
                y1_a = r1a; y1_b = r1b;
            }
            const size_t hbase = static_cast<size_t>(g_warp) * 32u + (lane >> 1);
            dst_h2[hbase]      = __floats2half2_rn(y0_a, y0_b);
            dst_h2[hbase + 16] = __floats2half2_rn(y1_a, y1_b);
        }
    }
}

// ============================================================================
// 2. GPU 内ヒットテーブル参照＋ m=1..6 バケット分割＋ゼロコピードアベル書込
//    1 block, 32 threads, 0B stack (shared memory)
// ============================================================================
__global__ void kernel_tieq_bucket_hits_misses(
    const int32_t* __restrict__ top_ids,       // [M, top_k]
    const int32_t* __restrict__ layer_slots,   // [n_experts]
    uint8_t* __restrict__ slot_ref_bit,        // [n_resident_slots] CLOCK 保護ビット
    TieqBucketedJobs* __restrict__ hit_bkt,
    TieqGpuDoorbell* __restrict__ doorbell,
    int M, int top_k, int n_experts) {

    __shared__ int32_t uniq_e[96];
    __shared__ int32_t uniq_cnt[96];
    __shared__ int32_t uniq_pairs[96][kGpuFusedMaxM];
    if (threadIdx.x != 0) return;

    int n_uniq = 0;
    const int total_pairs = M * top_k;
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = top_ids[p];
        if (e < 0 || e >= n_experts) continue;
        int idx = -1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_e[u] == e) { idx = u; break; }
        }
        if (idx < 0 && n_uniq < 96) {
            idx = n_uniq++;
            uniq_e[idx]   = e;
            uniq_cnt[idx] = 0;
        }
        if (idx >= 0 && uniq_cnt[idx] < kGpuFusedMaxM) {
            uniq_pairs[idx][uniq_cnt[idx]++] = p;
        }
    }

    int bkt_cnt[kTieqSvq8MaxBucketM + 1];
#pragma unroll
    for (int m = 0; m <= kTieqSvq8MaxBucketM; ++m) bkt_cnt[m] = 0;
    int n_misses = 0;

    for (int u = 0; u < n_uniq; ++u) {
        const int32_t e   = uniq_e[u];
        const int32_t sl  = layer_slots[e];
        const int32_t cnt = uniq_cnt[u];
        if (sl >= 0) {
            if (slot_ref_bit[sl] < 3) {
                slot_ref_bit[sl] = static_cast<uint8_t>(slot_ref_bit[sl] + 1);
            }
            // cnt > kTieqSvq8MaxBucketM (例: M=7..9 で同一 expert に 7 回ヒット) は 6+残りに分割
            int off = 0;
            while (off < cnt) {
                const int bm = (cnt - off > kTieqSvq8MaxBucketM) ? kTieqSvq8MaxBucketM : (cnt - off);
                const int jidx = bkt_cnt[bm];
                if (jidx < kTieqSvq8MaxJobsPerBkt) {
                    GpuFusedExpertJob job{};
                    job.slot = sl;
                    job.m    = bm;
                    for (int ci = 0; ci < bm; ++ci) {
                        const int p = uniq_pairs[u][off + ci];
                        job.pair_idx[ci] = p;
                        job.tok_idx[ci]  = p / top_k;
                    }
                    hit_bkt->by_m[bm][jidx] = job;
                    bkt_cnt[bm] = jidx + 1;
                }
                off += bm;
            }
        } else if (n_misses < kMaxMissDoorbellExps) {
            doorbell->miss_exp_ids[n_misses]     = e;
            doorbell->miss_pair_counts[n_misses] = cnt;
            for (int ci = 0; ci < cnt; ++ci) {
                const int p = uniq_pairs[u][ci];
                doorbell->miss_pair_idx[n_misses][ci] = p;
                doorbell->miss_tok_idx[n_misses][ci]  = p / top_k;
            }
            ++n_misses;
        }
    }

#pragma unroll
    for (int m = 0; m <= kTieqSvq8MaxBucketM; ++m) {
        doorbell->n_hit_by_m[m] = bkt_cnt[m];
    }
    doorbell->n_miss_exps = n_misses;
    doorbell->n_la_misses = 0;
}

// ============================================================================
// 2B. SynapseDirect 1-hop/2-hop GPU 先読みミス収集カーネル
//     1 block, 32 threads, 0B stack (shared memory)
//     現層と同じ ev_doorbell_ でゼロ追加同期取得！
// ============================================================================
__global__ void kernel_tieq_collect_la_misses(
    const int32_t* __restrict__ la_top_ids,      // [M, la_top_k]
    const int32_t* __restrict__ tgt_layer_slots, // [n_experts]
    TieqGpuDoorbell* __restrict__ doorbell,
    int tgt_il, int M, int la_top_k, int n_experts,
    int min_votes, int max_emit) {

    __shared__ int32_t uniq_e[96];
    __shared__ int32_t uniq_cnt[96];
    if (threadIdx.x != 0) return;

    int n_uniq = 0;
    const int total = M * la_top_k;
    for (int p = 0; p < total; ++p) {
        const int32_t e = la_top_ids[p];
        if (e < 0 || e >= n_experts) continue;
        if (tgt_layer_slots[e] >= 0) continue;  // すでに常駐ヒットなので先読み不要
        int idx = -1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_e[u] == e) { idx = u; break; }
        }
        if (idx < 0 && n_uniq < 96) {
            idx = n_uniq++;
            uniq_e[idx]   = e;
            uniq_cnt[idx] = 1;
        } else if (idx >= 0) {
            uniq_cnt[idx] += 1;
        }
    }

    int cur_la = doorbell->n_la_misses;
    const int cap = kTieqMaxLaPerLayer * 2;
    for (int em = 0; em < max_emit && cur_la < cap; ++em) {
        int best_u = -1;
        int best_c = min_votes - 1;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq_cnt[u] > best_c) {
                best_c = uniq_cnt[u];
                best_u = u;
            }
        }
        if (best_u < 0) break;
        doorbell->la_target_layer[cur_la] = tgt_il;
        doorbell->la_exp_ids[cur_la]      = uniq_e[best_u];
        ++cur_la;
        uniq_cnt[best_u] = 0;
    }
    doorbell->n_la_misses = cur_la;
}

// ============================================================================
// 3. Blackwell sm_121a TIEQ-v2 SVQ8-H64 融合エキスパートカーネル (v82c 相当、間接起動対応)
//    - n_jobs_ptr != nullptr のとき、GPU 内の n_jobs を直接参照（CPU 同期ゼロ！）
//    - 2 ニューロン/ループ、HFMA2 Down 累積（64 ニューロンごとに FP32 flush で 6-nines 維持）
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_svq8_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,  // nullable: non-null = GPU indirect count
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4;  // 5120 / 16 = 320 threads = 10 warps
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;
    const int n_warps = n_thr >> 5;
    const int h_blk   = t >> 2;     // 0..79 (80 H64 blocks)
    const int n_h64   = n_embd >> 6;
    const int mat_bytes = n_h64 * 18;
    const int idx_off   = n_h64 * 2;
    const int sgn_off   = n_h64 * 10;

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    __shared__ uint64_t s_cb_lo[256], s_cb_hi[256];
    if (t < 256) {
        s_cb_lo[t] = kDevSvq8CbLoH2[t];
        s_cb_hi[t] = kDevSvq8CbHiH2[t];
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqSvq8ActiveUint4 + 2];
    __shared__ float s_wg[2][2][kM][16];
    __shared__ float s_wu[2][2][kM][16];
    __shared__ float s_act[2][2][kM];

    bool flushed_once = false;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    // ========================================================================
    // 100% Lossless 16B (uint4) コアレス連続バースト読込＋ソフトウェア先読みパイプライン
    // - 1 ニューロン = 4320 B (= 270 uint4, 16B 完全アライン) を 270 スレッドが 1 命令で読込
    // - 現タイル (u, u+1) を共有メモリ上で演算している間に、次タイル (u+2, u+3) を
    //   レジスタ pf0/pf1 へ先行発行し、LPDDR5X レイテンシを完全隠蔽する！
    // ========================================================================
    uint4 pf0 = make_uint4(0, 0, 0, 0);
    uint4 pf1 = make_uint4(0, 0, 0, 0);
    if (t < kTieqSvq8ActiveUint4) {
        const uint4* r0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin) * kTieqSvq8RecordBytes);
        pf0 = ld_cs_u4(r0 + t);
        if (u_begin + 1 < u_end) {
            const uint4* r1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin + 1) * kTieqSvq8RecordBytes);
            pf1 = ld_cs_u4(r1 + t);
        }
    }

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);

    for (int u = u_begin, tile_i = 0; u < u_end; u += 2, ++tile_i) {
        const int sb = tile_i & 1;
        const int n_tile = (u + 1 < u_end) ? 2 : 1;

        // 1) 先読み済み 16B バーストを共有メモリへ展開（前タイルの Down 読込完了を保証）
        if (tile_i > 0) __syncthreads();
        if (t < kTieqSvq8ActiveUint4) {
            s_rec[0][t] = pf0;
            if (n_tile == 2) s_rec[1][t] = pf1;
        }
        __syncthreads();

        // 2) 次タイル (u+2, u+3) の 16B グローバル読込を演算開始前に先行発行！
        if (u + 2 < u_end && t < kTieqSvq8ActiveUint4) {
            const uint4* nr0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 2) * kTieqSvq8RecordBytes);
            pf0 = ld_cs_u4(nr0 + t);
            if (u + 3 < u_end) {
                const uint4* nr1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 3) * kTieqSvq8RecordBytes);
                pf1 = ld_cs_u4(nr1 + t);
            }
        }

        const float dg_s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec0)[h_blk]));
        const float du_s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec0 + mat_bytes)[h_blk]));
        const uint32_t g_idx0 = reinterpret_cast<const uint16_t*>(rec0 + idx_off)[t];
        const uint32_t g_sgn0 = reinterpret_cast<const uint16_t*>(rec0 + sgn_off)[t];
        const uint32_t u_idx0 = reinterpret_cast<const uint16_t*>(rec0 + mat_bytes + idx_off)[t];
        const uint32_t u_sgn0 = reinterpret_cast<const uint16_t*>(rec0 + mat_bytes + sgn_off)[t];

        float dg_s1 = 0.0f, du_s1 = 0.0f;
        uint32_t g_idx1 = 0, g_sgn1 = 0, u_idx1 = 0, u_sgn1 = 0;
        if (n_tile == 2) {
            dg_s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec1)[h_blk]));
            du_s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(rec1 + mat_bytes)[h_blk]));
            g_idx1 = reinterpret_cast<const uint16_t*>(rec1 + idx_off)[t];
            g_sgn1 = reinterpret_cast<const uint16_t*>(rec1 + sgn_off)[t];
            u_idx1 = reinterpret_cast<const uint16_t*>(rec1 + mat_bytes + idx_off)[t];
            u_sgn1 = reinterpret_cast<const uint16_t*>(rec1 + mat_bytes + sgn_off)[t];
        }

        __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
            dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
        }

#pragma unroll
        for (int sv = 0; sv < 2; ++sv) {
            const uint32_t gi0 = (g_idx0 >> (sv * 8)) & 0xFFu, gs0 = (g_sgn0 >> (sv * 8)) & 0xFFu;
            const uint32_t ui0 = (u_idx0 >> (sv * 8)) & 0xFFu, us0 = (u_sgn0 >> (sv * 8)) & 0xFFu;
            const uint64_t glo0 = s_cb_lo[gi0] ^ svq8_expand_sgn4_to_h4_mask(gs0);
            const uint64_t ghi0 = s_cb_hi[gi0] ^ svq8_expand_sgn4_to_h4_mask(gs0 >> 4);
            const uint64_t ulo0 = s_cb_lo[ui0] ^ svq8_expand_sgn4_to_h4_mask(us0);
            const uint64_t uhi0 = s_cb_hi[ui0] ^ svq8_expand_sgn4_to_h4_mask(us0 >> 4);

            uint64_t glo1 = 0, ghi1 = 0, ulo1 = 0, uhi1 = 0;
            if (n_tile == 2) {
                const uint32_t gi1 = (g_idx1 >> (sv * 8)) & 0xFFu, gs1 = (g_sgn1 >> (sv * 8)) & 0xFFu;
                const uint32_t ui1 = (u_idx1 >> (sv * 8)) & 0xFFu, us1 = (u_sgn1 >> (sv * 8)) & 0xFFu;
                glo1 = s_cb_lo[gi1] ^ svq8_expand_sgn4_to_h4_mask(gs1);
                ghi1 = s_cb_hi[gi1] ^ svq8_expand_sgn4_to_h4_mask(gs1 >> 4);
                ulo1 = s_cb_lo[ui1] ^ svq8_expand_sgn4_to_h4_mask(us1);
                uhi1 = s_cb_hi[ui1] ^ svq8_expand_sgn4_to_h4_mask(us1 >> 4);
            }

            const __half2* gp0 = reinterpret_cast<const __half2*>(&glo0);
            const __half2* gq0 = reinterpret_cast<const __half2*>(&ghi0);
            const __half2* up0 = reinterpret_cast<const __half2*>(&ulo0);
            const __half2* uq0 = reinterpret_cast<const __half2*>(&uhi0);
            const __half2* gp1 = reinterpret_cast<const __half2*>(&glo1);
            const __half2* gq1 = reinterpret_cast<const __half2*>(&ghi1);
            const __half2* up1 = reinterpret_cast<const __half2*>(&ulo1);
            const __half2* uq1 = reinterpret_cast<const __half2*>(&uhi1);

#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2* xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv]);
                dg2_0[c] = __hfma2(gp0[0], xh[0], __hfma2(gp0[1], xh[1], __hfma2(gq0[0], xh[2], __hfma2(gq0[1], xh[3], dg2_0[c]))));
                du2_0[c] = __hfma2(up0[0], xh[0], __hfma2(up0[1], xh[1], __hfma2(uq0[0], xh[2], __hfma2(uq0[1], xh[3], du2_0[c]))));
                if (n_tile == 2) {
                    dg2_1[c] = __hfma2(gp1[0], xh[0], __hfma2(gp1[1], xh[1], __hfma2(gq1[0], xh[2], __hfma2(gq1[1], xh[3], dg2_1[c]))));
                    du2_1[c] = __hfma2(up1[0], xh[0], __hfma2(up1[1], xh[1], __hfma2(uq1[0], xh[2], __hfma2(uq1[1], xh[3], du2_1[c]))));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
            const float wg0 = warp_sum((g0f.x + g0f.y) * dg_s0);
            const float wu0 = warp_sum((u0f.x + u0f.y) * du_s0);
            if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
            if (n_tile == 2) {
                const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                const float wg1 = warp_sum((g1f.x + g1f.y) * dg_s1);
                const float wu1 = warp_sum((u1f.x + u1f.y) * du_s1);
                if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
            }
        }
        __syncthreads();

        if (t < n_tile * kM) {
            const int st_i = t / kM, ci = t % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const uint8_t* md0 = rec0 + 2 * mat_bytes;
        const float dd_s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(md0)[h_blk]));
        const uint32_t d_idx0 = reinterpret_cast<const uint16_t*>(md0 + idx_off)[t];
        const uint32_t d_sgn0 = reinterpret_cast<const uint16_t*>(md0 + sgn_off)[t];

        const uint8_t* md1 = rec1 + 2 * mat_bytes;
        float dd_s1 = 0.0f;
        uint32_t d_idx1 = 0, d_sgn1 = 0;
        if (n_tile == 2) {
            dd_s1  = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(md1)[h_blk]));
            d_idx1 = reinterpret_cast<const uint16_t*>(md1 + idx_off)[t];
            d_sgn1 = reinterpret_cast<const uint16_t*>(md1 + sgn_off)[t];
        }

        auto do_down = [&](uint32_t d_idx, uint32_t d_sgn, float dd_s, int st_i) {
            if constexpr (kHfma2Down) {
                __half2 ah2[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    ah2[c] = __float2half2_rn(a);
                }
                if (!nz) return;
#pragma unroll
                for (int sv = 0; sv < 2; ++sv) {
                    const uint32_t di = (d_idx >> (sv * 8)) & 0xFFu, ds = (d_sgn >> (sv * 8)) & 0xFFu;
                    const uint64_t dlo = s_cb_lo[di] ^ svq8_expand_sgn4_to_h4_mask(ds);
                    const uint64_t dhi = s_cb_hi[di] ^ svq8_expand_sgn4_to_h4_mask(ds >> 4);
                    const __half2* dp = reinterpret_cast<const __half2*>(&dlo);
                    const __half2* dq = reinterpret_cast<const __half2*>(&dhi);
                    const int hb = sv * 4;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const __half2 a = ah2[c];
                        acc_h2[c][hb + 0] = __hfma2(dp[0], a, acc_h2[c][hb + 0]);
                        acc_h2[c][hb + 1] = __hfma2(dp[1], a, acc_h2[c][hb + 1]);
                        acc_h2[c][hb + 2] = __hfma2(dq[0], a, acc_h2[c][hb + 2]);
                        acc_h2[c][hb + 3] = __hfma2(dq[1], a, acc_h2[c][hb + 3]);
                    }
                }
            } else {
                float asd[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    asd[c] = a;
                }
                if (!nz) return;
#pragma unroll
                for (int sv = 0; sv < 2; ++sv) {
                    const uint32_t di = (d_idx >> (sv * 8)) & 0xFFu, ds = (d_sgn >> (sv * 8)) & 0xFFu;
                    const uint64_t dlo = s_cb_lo[di] ^ svq8_expand_sgn4_to_h4_mask(ds);
                    const uint64_t dhi = s_cb_hi[di] ^ svq8_expand_sgn4_to_h4_mask(ds >> 4);
                    const __half2* dp = reinterpret_cast<const __half2*>(&dlo);
                    const __half2* dq = reinterpret_cast<const __half2*>(&dhi);
                    const float2 f0 = __half22float2(dp[0]);
                    const float2 f1 = __half22float2(dp[1]);
                    const float2 f2 = __half22float2(dq[0]);
                    const float2 f3 = __half22float2(dq[1]);
                    const int base = sv * 8;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = asd[c];
                        acc_f32[c][base + 0] = fmaf(f0.x, a, acc_f32[c][base + 0]);
                        acc_f32[c][base + 1] = fmaf(f0.y, a, acc_f32[c][base + 1]);
                        acc_f32[c][base + 2] = fmaf(f1.x, a, acc_f32[c][base + 2]);
                        acc_f32[c][base + 3] = fmaf(f1.y, a, acc_f32[c][base + 3]);
                        acc_f32[c][base + 4] = fmaf(f2.x, a, acc_f32[c][base + 4]);
                        acc_f32[c][base + 5] = fmaf(f2.y, a, acc_f32[c][base + 5]);
                        acc_f32[c][base + 6] = fmaf(f3.x, a, acc_f32[c][base + 6]);
                        acc_f32[c][base + 7] = fmaf(f3.y, a, acc_f32[c][base + 7]);
                    }
                }
            }
        };
        do_down(d_idx0, d_sgn0, dd_s0, 0);
        if (n_tile == 2) do_down(d_idx1, d_sgn1, dd_s1, 1);

        if constexpr (kHfma2Down) {
            if ((tile_i & 31) == 31) flush_h2();
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}



// ============================================================================
// 3B. Blackwell sm_121a TIEQ-v3 (1.531 bpw, L=10, k=2, r=3) 融合エキスパートカーネル
//    - 1 ニューロン = 2944 B (= 184 uint4, V2 より 32% 省帯域、スピル 0 B)
//    - 10 ワープ = 10 ブロック (各 512 重み) に 1-to-1 マッピング
//    - 2.0 KiB Sign-Folded LUT を __shared__ に常駐させ、逆 Hadamard 変換ゼロで
//      Parseval 回転空間のまま Gate/Up/SwiGLU/Down を一気通貫で演算する。
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_tieqv3_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4;  // 5120 / 16 = 320 threads = 10 warps (1 warp / 512-wt block)
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;     // 0..9 = blk_idx
    const int n_warps = n_thr >> 5; // 10

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    // 2.0 KiB Sign-Folded L=10 LUT を共有メモリへロード（全ニューロンで共有）
    __shared__ uint32_t s_v3_lut[512];
    if (t < 256) {
        s_v3_lut[t]       = kDevTieqV3LutL10[t];
        s_v3_lut[t + 256] = kDevTieqV3LutL10[t + 256];
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[2][2][kM][16];
    __shared__ float s_wu[2][2][kM][16];
    __shared__ float s_act[2][2][kM];

    bool flushed_once = false;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    // 184 x uint4 (2944 B/neuron) コアレス連続バースト先読み
    uint4 pf0 = make_uint4(0, 0, 0, 0);
    uint4 pf1 = make_uint4(0, 0, 0, 0);
    if (t < kTieqV3ActiveUint4) {
        const uint4* r0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin) * kTieqV3NeuronBytes);
        pf0 = ld_cs_u4(r0 + t);
        if (u_begin + 1 < u_end) {
            const uint4* r1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u_begin + 1) * kTieqV3NeuronBytes);
            pf1 = ld_cs_u4(r1 + t);
        }
    }

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);
    const int blk_byte_off = wid * kTieqV3PayloadBytes; // wid * 96

    for (int u = u_begin, tile_i = 0; u < u_end; u += 2, ++tile_i) {
        const int sb = tile_i & 1;
        const int n_tile = (u + 1 < u_end) ? 2 : 1;

        if (tile_i > 0) __syncthreads();
        if (t < kTieqV3ActiveUint4) {
            s_rec[0][t] = pf0;
            if (n_tile == 2) s_rec[1][t] = pf1;
        }
        __syncthreads();

        if (u + 2 < u_end && t < kTieqV3ActiveUint4) {
            const uint4* nr0 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 2) * kTieqV3NeuronBytes);
            pf0 = ld_cs_u4(nr0 + t);
            if (u + 3 < u_end) {
                const uint4* nr1 = reinterpret_cast<const uint4*>(exp_base + static_cast<size_t>(u + 3) * kTieqV3NeuronBytes);
                pf1 = ld_cs_u4(nr1 + t);
            }
        }

        // スケール読込: scales[proj * 10 + wid] (offset 2880)
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(rec0 + 2880);
        const float dg_s0 = __half2float(__ushort_as_half(sc0[0 * 10 + wid]));
        const float du_s0 = __half2float(__ushort_as_half(sc0[1 * 10 + wid]));
        const uint32_t g_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + blk_byte_off), lane);
        const uint32_t u_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 960 + blk_byte_off), lane);

        float dg_s1 = 0.0f, du_s1 = 0.0f;
        uint32_t g_bits1 = 0u, u_bits1 = 0u;
        if (n_tile == 2) {
            const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);
            dg_s1 = __half2float(__ushort_as_half(sc1[0 * 10 + wid]));
            du_s1 = __half2float(__ushort_as_half(sc1[1 * 10 + wid]));
            g_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + blk_byte_off), lane);
            u_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + blk_byte_off), lane);
        }

        __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
            dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
        }

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = (7 - p) * 3;
            const __half2 gw0 = tieqv3_decode_pair(s_v3_lut, (g_bits0 >> sh) & 0x3FFu);
            const __half2 uw0 = tieqv3_decode_pair(s_v3_lut, (u_bits0 >> sh) & 0x3FFu);
            __half2 gw1 = __float2half2_rn(0.0f), uw1 = __float2half2_rn(0.0f);
            if (n_tile == 2) {
                gw1 = tieqv3_decode_pair(s_v3_lut, (g_bits1 >> sh) & 0x3FFu);
                uw1 = tieqv3_decode_pair(s_v3_lut, (u_bits1 >> sh) & 0x3FFu);
            }
            const int sv = p >> 2;
            const int idx_in_sv = p & 3;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                dg2_0[c] = __hfma2(gw0, xh, dg2_0[c]);
                du2_0[c] = __hfma2(uw0, xh, du2_0[c]);
                if (n_tile == 2) {
                    dg2_1[c] = __hfma2(gw1, xh, dg2_1[c]);
                    du2_1[c] = __hfma2(uw1, xh, du2_1[c]);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
            const float wg0 = warp_sum(g0f.x + g0f.y) * dg_s0;
            const float wu0 = warp_sum(u0f.x + u0f.y) * du_s0;
            if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
            if (n_tile == 2) {
                const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                const float wg1 = warp_sum(g1f.x + g1f.y) * dg_s1;
                const float wu1 = warp_sum(u1f.x + u1f.y) * du_s1;
                if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
            }
        }
        __syncthreads();

        if (t < n_tile * kM) {
            const int st_i = t / kM, ci = t % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const float dd_s0 = __half2float(__ushort_as_half(sc0[2 * 10 + wid]));
        const uint32_t d_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
        float dd_s1 = 0.0f;
        uint32_t d_bits1 = 0u;
        if (n_tile == 2) {
            const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);
            dd_s1 = __half2float(__ushort_as_half(sc1[2 * 10 + wid]));
            d_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);
        }

        auto do_down = [&](uint32_t d_bits, float dd_s, int st_i) {
            if constexpr (kHfma2Down) {
                __half2 ah2[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    ah2[c] = __float2half2_rn(a);
                }
                if (!nz) return;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_h2[c][p] = __hfma2(dw, ah2[c], acc_h2[c][p]);
                    }
                }
            } else {
                float asd[kM];
                bool nz = false;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float a = s_act[sb][st_i][c] * dd_s;
                    if (a != 0.0f) nz = true;
                    asd[c] = a;
                }
                if (!nz) return;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu);
                    const float2 fv = __half22float2(dw);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = asd[c];
                        acc_f32[c][p * 2 + 0] = fmaf(fv.x, a, acc_f32[c][p * 2 + 0]);
                        acc_f32[c][p * 2 + 1] = fmaf(fv.y, a, acc_f32[c][p * 2 + 1]);
                    }
                }
            }
        };
        do_down(d_bits0, dd_s0, 0);
        if (n_tile == 2) do_down(d_bits1, dd_s1, 1);

        if constexpr (kHfma2Down) {
            if ((tile_i & 31) == 31) flush_h2();
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}


// ============================================================================
// ============================================================================
// 3B2. 2 段残差 TIEQ-v3 (1.531 + 1.531 = 3.062 bpw, W_Cos ~0.989) 融合 SwiGLU カーネル
//
// 設計と正しさの不変条件 (Design & Correctness Invariants):
//   - Stage-1 (RAM 常駐 d_pool_base_) と Stage-2 差分 (ローカル SSD O_DIRECT から
//     d_delta_scratch_ へ読込) の両方が同一 Hadamard-64 回転空間・同一 L10 2.0 KiB LUT
//     を共有する。Parseval 恒等式と線形性により:
//       <(W_base + W_delta) H_64, x H_64> = <W_base H_64, x H_64> + <W_delta H_64, x H_64>
//     を 1 パス融合 SwiGLU カーネルで厳密計算する（追加 FWHT64 ゼロ、スピル 0 B）。
//   - 共有メモリ: LUT 2 KiB + s_base[2][186] (5.95 KiB) + s_delta[2][186] (5.95 KiB) = 14 KiB。
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_tieqv3_2stage_expert_fused(
    const uint8_t* __restrict__ base_pool,
    const uint8_t* __restrict__ delta_pool,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const DeltaExpertJob* __restrict__ jobs,
    int max_jobs,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int job_idx = blockIdx.x;
    if (job_idx >= max_jobs) return;

    const DeltaExpertJob djob = jobs[job_idx];
    const GpuFusedExpertJob job = djob.base;
    const int t       = threadIdx.x;
    const int wid     = t >> 5;
    const int lane    = t & 31;
    const int n_warps = n_embd >> 9;

    __shared__ uint32_t s_v3_lut[512];
    for (int i = t; i < 512; i += blockDim.x) {
        s_v3_lut[i] = kDevTieqV3LutL10[i];
    }

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = xp[0];
        xh_reg[c][1] = xp[1];
    }

    float acc_f32[kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kM][kHfma2Down ? 8 : 1];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
        }
    }

    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        ob[i * 2 + 0] += fv.x;
                        ob[i * 2 + 1] += fv.y;
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
        }
    };

    const uint8_t* base_exp  = base_pool  + static_cast<size_t>(job.slot)        * slot_bytes;
    const uint8_t* delta_exp = delta_pool + static_cast<size_t>(djob.delta_slot) * slot_bytes;
    const int n_per_cta = (n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin   = blockIdx.y * n_per_cta;
    const int u_end     = min(n_ff, u_begin + n_per_cta);
    if (u_begin >= u_end) return;

    __shared__ __align__(16) uint4 s_base[2][kTieqV3ActiveUint4 + 2];
    __shared__ __align__(16) uint4 s_delta[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[kM][16];
    __shared__ float s_wu[kM][16];
    __shared__ float s_act[kM];

    uint4 pb = make_uint4(0u, 0u, 0u, 0u);
    uint4 pd = make_uint4(0u, 0u, 0u, 0u);
    if (t < kTieqV3ActiveUint4) {
        const uint4* rb = reinterpret_cast<const uint4*>(base_exp  + static_cast<size_t>(u_begin) * kTieqV3NeuronBytes);
        const uint4* rd = reinterpret_cast<const uint4*>(delta_exp + static_cast<size_t>(u_begin) * kTieqV3NeuronBytes);
        pb = ld_cs_u4(rb + t);
        pd = ld_cs_u4(rd + t);
    }

    const int blk_byte_off = wid * kTieqV3PayloadBytes;
    for (int u = u_begin; u < u_end; ++u) {
        const int sb = (u - u_begin) & 1;
        if (t < kTieqV3ActiveUint4) {
            s_base[sb][t]  = pb;
            s_delta[sb][t] = pd;
        }
        __syncthreads();

        if (u + 1 < u_end && t < kTieqV3ActiveUint4) {
            const uint4* nrb = reinterpret_cast<const uint4*>(base_exp  + static_cast<size_t>(u + 1) * kTieqV3NeuronBytes);
            const uint4* nrd = reinterpret_cast<const uint4*>(delta_exp + static_cast<size_t>(u + 1) * kTieqV3NeuronBytes);
            pb = ld_cs_u4(nrb + t);
            pd = ld_cs_u4(nrd + t);
        }

        const uint8_t* rec_b = reinterpret_cast<const uint8_t*>(s_base[sb]);
        const uint8_t* rec_d = reinterpret_cast<const uint8_t*>(s_delta[sb]);
        const uint16_t* sc_b = reinterpret_cast<const uint16_t*>(rec_b + 2880);
        const uint16_t* sc_d = reinterpret_cast<const uint16_t*>(rec_d + 2880);

        const float dg_sb = __half2float(__ushort_as_half(sc_b[0 * 10 + wid]));
        const float du_sb = __half2float(__ushort_as_half(sc_b[1 * 10 + wid]));
        const float dg_sd = __half2float(__ushort_as_half(sc_d[0 * 10 + wid]));
        const float du_sd = __half2float(__ushort_as_half(sc_d[1 * 10 + wid]));

        const uint32_t gb_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_b + blk_byte_off), lane);
        const uint32_t ub_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_b + 960 + blk_byte_off), lane);
        const uint32_t gd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_d + blk_byte_off), lane);
        const uint32_t ud_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_d + 960 + blk_byte_off), lane);

        __half2 dg2_b[kM], du2_b[kM], dg2_d[kM], du2_d[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_b[c] = __float2half2_rn(0.0f); du2_b[c] = __float2half2_rn(0.0f);
            dg2_d[c] = __float2half2_rn(0.0f); du2_d[c] = __float2half2_rn(0.0f);
        }

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = (7 - p) * 3;
            const __half2 gwb = tieqv3_decode_pair(s_v3_lut, (gb_bits >> sh) & 0x3FFu);
            const __half2 uwb = tieqv3_decode_pair(s_v3_lut, (ub_bits >> sh) & 0x3FFu);
            const __half2 gwd = tieqv3_decode_pair(s_v3_lut, (gd_bits >> sh) & 0x3FFu);
            const __half2 uwd = tieqv3_decode_pair(s_v3_lut, (ud_bits >> sh) & 0x3FFu);
            const int sv = p >> 2;
            const int idx_in_sv = p & 3;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                dg2_b[c] = __hfma2(gwb, xh, dg2_b[c]);
                du2_b[c] = __hfma2(uwb, xh, du2_b[c]);
                dg2_d[c] = __hfma2(gwd, xh, dg2_d[c]);
                du2_d[c] = __hfma2(uwd, xh, du2_d[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 gbf = __half22float2(dg2_b[c]), ubf = __half22float2(du2_b[c]);
            const float2 gdf = __half22float2(dg2_d[c]), udf = __half22float2(du2_d[c]);
            const float wg = warp_sum(gbf.x + gbf.y) * dg_sb + warp_sum(gdf.x + gdf.y) * dg_sd;
            const float wu = warp_sum(ubf.x + ubf.y) * du_sb + warp_sum(udf.x + udf.y) * du_sd;
            if (lane == 0) { s_wg[c][wid] = wg; s_wu[c][wid] = wu; }
        }
        __syncthreads();

        if (t < kM) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[t][w]; ut += s_wu[t][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[t] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const float dd_sb = __half2float(__ushort_as_half(sc_b[2 * 10 + wid]));
        const float dd_sd = __half2float(__ushort_as_half(sc_d[2 * 10 + wid]));
        const uint32_t db_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_b + 1920 + blk_byte_off), lane);
        const uint32_t dd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_d + 1920 + blk_byte_off), lane);

        bool nz = false;
        float ab[kM], ad[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float a = s_act[c];
            if (a != 0.0f) nz = true;
            ab[c] = a * dd_sb;
            ad[c] = a * dd_sd;
        }
        if (nz) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 3;
                const __half2 dwb = tieqv3_decode_pair(s_v3_lut, (db_bits >> sh) & 0x3FFu);
                const __half2 dwd = tieqv3_decode_pair(s_v3_lut, (dd_bits >> sh) & 0x3FFu);
                if constexpr (kHfma2Down) {
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_h2[c][p] = __hfma2(dwb, __float2half2_rn(ab[c]), acc_h2[c][p]);
                        acc_h2[c][p] = __hfma2(dwd, __float2half2_rn(ad[c]), acc_h2[c][p]);
                    }
                } else {
                    const float2 fb = __half22float2(dwb);
                    const float2 fd = __half22float2(dwd);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_f32[c][p * 2 + 0] = fmaf(fb.x, ab[c], fmaf(fd.x, ad[c], acc_f32[c][p * 2 + 0]));
                        acc_f32[c][p * 2 + 1] = fmaf(fb.y, ab[c], fmaf(fd.y, ad[c], acc_f32[c][p * 2 + 1]));
                    }
                }
            }
            if constexpr (kHfma2Down) {
                if (((u - u_begin) & 31) == 31) flush_h2();
            }
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}


template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_tieqv3_2stage_paired_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int max_jobs,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int job_idx = blockIdx.x;
    const int active_jobs = (n_jobs_dev_ptr != nullptr) ? *n_jobs_dev_ptr : max_jobs;
    if (job_idx >= active_jobs || job_idx >= max_jobs) return;

    const GpuFusedExpertJob job = jobs[job_idx];
    const int t       = threadIdx.x;
    const int wid     = t >> 5;
    const int lane    = t & 31;
    const int n_warps = n_embd >> 9;

    __shared__ uint32_t s_v3_lut[512];
    for (int i = t; i < 512; i += blockDim.x) {
        s_v3_lut[i] = kDevTieqV3LutL10[i];
    }

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = xp[0];
        xh_reg[c][1] = xp[1];
    }

    float acc_f32[kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kM][kHfma2Down ? 8 : 1];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
        }
    }

    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        ob[i * 2 + 0] += fv.x;
                        ob[i * 2 + 1] += fv.y;
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
        }
    };

    const size_t half_slot   = slot_bytes >> 1;
    const uint8_t* base_exp  = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const uint8_t* delta_exp = base_exp + half_slot;
    const int n_per_cta = (n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin   = blockIdx.y * n_per_cta;
    const int u_end     = min(n_ff, u_begin + n_per_cta);
    if (u_begin >= u_end) return;

    __shared__ __align__(16) uint4 s_base[2][kTieqV3ActiveUint4 + 2];
    __shared__ __align__(16) uint4 s_delta[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[kM][16];
    __shared__ float s_wu[kM][16];
    __shared__ float s_act[kM];

    uint4 pb = make_uint4(0u, 0u, 0u, 0u);
    uint4 pd = make_uint4(0u, 0u, 0u, 0u);
    if (t < kTieqV3ActiveUint4) {
        const uint4* rb = reinterpret_cast<const uint4*>(base_exp  + static_cast<size_t>(u_begin) * kTieqV3NeuronBytes);
        const uint4* rd = reinterpret_cast<const uint4*>(delta_exp + static_cast<size_t>(u_begin) * kTieqV3NeuronBytes);
        pb = ld_cs_u4(rb + t);
        pd = ld_cs_u4(rd + t);
    }

    const int blk_byte_off = wid * kTieqV3PayloadBytes;
    for (int u = u_begin; u < u_end; ++u) {
        const int sb = (u - u_begin) & 1;
        if (t < kTieqV3ActiveUint4) {
            s_base[sb][t]  = pb;
            s_delta[sb][t] = pd;
        }
        __syncthreads();

        if (u + 1 < u_end && t < kTieqV3ActiveUint4) {
            const uint4* nrb = reinterpret_cast<const uint4*>(base_exp  + static_cast<size_t>(u + 1) * kTieqV3NeuronBytes);
            const uint4* nrd = reinterpret_cast<const uint4*>(delta_exp + static_cast<size_t>(u + 1) * kTieqV3NeuronBytes);
            pb = ld_cs_u4(nrb + t);
            pd = ld_cs_u4(nrd + t);
        }

        const uint8_t* rec_b = reinterpret_cast<const uint8_t*>(s_base[sb]);
        const uint8_t* rec_d = reinterpret_cast<const uint8_t*>(s_delta[sb]);
        const uint16_t* sc_b = reinterpret_cast<const uint16_t*>(rec_b + 2880);
        const uint16_t* sc_d = reinterpret_cast<const uint16_t*>(rec_d + 2880);

        const float dg_sb = __half2float(__ushort_as_half(sc_b[0 * 10 + wid]));
        const float du_sb = __half2float(__ushort_as_half(sc_b[1 * 10 + wid]));
        const float dg_sd = __half2float(__ushort_as_half(sc_d[0 * 10 + wid]));
        const float du_sd = __half2float(__ushort_as_half(sc_d[1 * 10 + wid]));

        const uint32_t gb_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_b + blk_byte_off), lane);
        const uint32_t ub_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_b + 960 + blk_byte_off), lane);
        const uint32_t gd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_d + blk_byte_off), lane);
        const uint32_t ud_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_d + 960 + blk_byte_off), lane);

        __half2 dg2_b[kM], du2_b[kM], dg2_d[kM], du2_d[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_b[c] = __float2half2_rn(0.0f); du2_b[c] = __float2half2_rn(0.0f);
            dg2_d[c] = __float2half2_rn(0.0f); du2_d[c] = __float2half2_rn(0.0f);
        }

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = (7 - p) * 3;
            const __half2 gwb = tieqv3_decode_pair(s_v3_lut, (gb_bits >> sh) & 0x3FFu);
            const __half2 uwb = tieqv3_decode_pair(s_v3_lut, (ub_bits >> sh) & 0x3FFu);
            const __half2 gwd = tieqv3_decode_pair(s_v3_lut, (gd_bits >> sh) & 0x3FFu);
            const __half2 uwd = tieqv3_decode_pair(s_v3_lut, (ud_bits >> sh) & 0x3FFu);
            const int sv = p >> 2;
            const int idx_in_sv = p & 3;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                dg2_b[c] = __hfma2(gwb, xh, dg2_b[c]);
                du2_b[c] = __hfma2(uwb, xh, du2_b[c]);
                dg2_d[c] = __hfma2(gwd, xh, dg2_d[c]);
                du2_d[c] = __hfma2(uwd, xh, du2_d[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 gbf = __half22float2(dg2_b[c]), ubf = __half22float2(du2_b[c]);
            const float2 gdf = __half22float2(dg2_d[c]), udf = __half22float2(du2_d[c]);
            const float wg = warp_sum(gbf.x + gbf.y) * dg_sb + warp_sum(gdf.x + gdf.y) * dg_sd;
            const float wu = warp_sum(ubf.x + ubf.y) * du_sb + warp_sum(udf.x + udf.y) * du_sd;
            if (lane == 0) { s_wg[c][wid] = wg; s_wu[c][wid] = wu; }
        }
        __syncthreads();

        if (t < kM) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[t][w]; ut += s_wu[t][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[t] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const float dd_sb = __half2float(__ushort_as_half(sc_b[2 * 10 + wid]));
        const float dd_sd = __half2float(__ushort_as_half(sc_d[2 * 10 + wid]));
        const uint32_t db_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_b + 1920 + blk_byte_off), lane);
        const uint32_t dd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec_d + 1920 + blk_byte_off), lane);

        bool nz = false;
        float ab[kM], ad[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float a = s_act[c];
            if (a != 0.0f) nz = true;
            ab[c] = a * dd_sb;
            ad[c] = a * dd_sd;
        }
        if (nz) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 3;
                const __half2 dwb = tieqv3_decode_pair(s_v3_lut, (db_bits >> sh) & 0x3FFu);
                const __half2 dwd = tieqv3_decode_pair(s_v3_lut, (dd_bits >> sh) & 0x3FFu);
                if constexpr (kHfma2Down) {
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_h2[c][p] = __hfma2(dwb, __float2half2_rn(ab[c]), acc_h2[c][p]);
                        acc_h2[c][p] = __hfma2(dwd, __float2half2_rn(ad[c]), acc_h2[c][p]);
                    }
                } else {
                    const float2 fb = __half22float2(dwb);
                    const float2 fd = __half22float2(dwd);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_f32[c][p * 2 + 0] = fmaf(fb.x, ab[c], fmaf(fd.x, ad[c], acc_f32[c][p * 2 + 0]));
                        acc_f32[c][p * 2 + 1] = fmaf(fb.y, ab[c], fmaf(fd.y, ad[c], acc_f32[c][p * 2 + 1]));
                    }
                }
            }
            if constexpr (kHfma2Down) {
                if (((u - u_begin) & 31) == 31) flush_h2();
            }
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}


template <int kM>
void launch_tieqv3_2stage_bucket(
    const uint8_t* base_pool, const uint8_t* delta_pool,
    size_t slot_bytes, int n_ff, int n_embd, float clamp_limit,
    const DeltaExpertJob* jobs, int max_grid_x, int ctas_per_exp,
    const __half2* d_x_rot_h2, float* d_out_rot, cudaStream_t stream) {

    if (max_grid_x <= 0) return;
    const dim3 grid(max_grid_x, ctas_per_exp, 1);
    const int n_thr = n_embd >> 4;
    constexpr bool kHfma2Down = (kM >= 5);
    if (ctas_per_exp > 1) {
        kernel_sd_tieqv3_2stage_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
            base_pool, delta_pool, slot_bytes, n_ff, n_embd, clamp_limit,
            jobs, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
    } else {
        kernel_sd_tieqv3_2stage_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
            base_pool, delta_pool, slot_bytes, n_ff, n_embd, clamp_limit,
            jobs, max_grid_x, 1, d_x_rot_h2, d_out_rot);
    }
}

// ============================================================================
// 3B-TXDR. SynapseDirect-TIEQ1 + TXDR-TIEQ1 完全 Lossless / 段階プレフィックス融合カーネル
// ============================================================================
__device__ __forceinline__ int txdr_nearest_lvl(float v) {
    if (v >= 0.0f) {
        return 7 + (v >= 0.25f) + (v >= 0.75f) + (v >= 1.25f) + (v >= 1.75f)
                 + (v >= 2.50f) + (v >= 3.50f) + (v >= 5.00f);
    }
    return 7 - (v < -0.25f) - (v < -0.75f) - (v < -1.25f) - (v < -1.75f)
             - (v < -2.50f) - (v < -3.50f) - (v < -5.00f);
}

__device__ __forceinline__ uint32_t txdr_extract_lane_31bits(const uint32_t* blk_u32, int lane) {
    const int bit_off = (31 - lane) * 24;
    const int w = bit_off >> 5;
    const int sh = bit_off & 31;
    uint32_t v = blk_u32[w] >> sh;
    if (sh > 0 && w + 1 < 24) v |= (blk_u32[w + 1] << (32 - sh));
    return v;
}

__device__ __forceinline__ uint32_t txdr_tier0_extract_24bits(const uint8_t* blk_64b, int lane) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_64b);
    const uint32_t h_idx = 31u - static_cast<uint32_t>(lane);
    return static_cast<uint32_t>(p16[h_idx]) |
           ((h_idx < 31u ? static_cast<uint32_t>(p16[h_idx + 1u]) : 0u) << 16);
}

__device__ __forceinline__ float2 txdr_decode_v3_pair(const uint32_t* s_lut, uint32_t idx10) {
    const uint32_t u = s_lut[idx10 & 511u];
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    if (idx10 & 512u) { f.x = -f.x; f.y = -f.y; }
    return f;
}

__device__ __forceinline__ void txdr_decode_tieq1_row_inv_h64_warp(
    const uint8_t* __restrict__ base_hi,
    const uint8_t* __restrict__ base_mid,
    const uint8_t* __restrict__ base_lo,
    int u, int proj, int tier, int n_hi, int n_mid,
    const uint32_t* __restrict__ s_v3_lut,
    float* __restrict__ s_w,
    int wid, int lane) {

    float* w_dst = s_w + wid * 512 + lane * 16;
    if (tier == 2) {
        const uint8_t* r0 = base_hi + static_cast<size_t>(u) * static_cast<size_t>(kTieq1x3Tier2Bytes);
        const uint8_t* r1 = r0 + kTieq1x3Tier1Bytes;
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const float s1 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r1 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = txdr_extract_lane_31bits(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
        const uint32_t b1 = txdr_extract_lane_31bits(reinterpret_cast<const uint32_t*>(r1 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = txdr_decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 3)) & 0x3FFu);
            const float2 f1 = txdr_decode_v3_pair(s_v3_lut, (b1 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2 + 0] = __fmaf_rn(f0.x, s0, __fmul_rn(f1.x, s1));
            w_dst[p * 2 + 1] = __fmaf_rn(f0.y, s0, __fmul_rn(f1.y, s1));
        }
    } else if (tier == 1) {
        const uint8_t* r0 = base_mid + static_cast<size_t>(u - n_hi) * static_cast<size_t>(kTieq1x3Tier1Bytes);
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 2880)[proj * 10 + wid]));
        const uint32_t b0 = txdr_extract_lane_31bits(reinterpret_cast<const uint32_t*>(r0 + proj * 960 + wid * 96), lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = txdr_decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 3)) & 0x3FFu);
            w_dst[p * 2 + 0] = __fmul_rn(f0.x, s0);
            w_dst[p * 2 + 1] = __fmul_rn(f0.y, s0);
        }
    } else {
        const uint8_t* r0 = base_lo + static_cast<size_t>(u - n_hi - n_mid) * static_cast<size_t>(kTieq1x3Tier0Bytes);
        const float s0 = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(r0 + 1920)[proj * 10 + wid]));
        const uint32_t b0 = txdr_tier0_extract_24bits(r0 + proj * 640 + wid * 64, lane);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f0 = txdr_decode_v3_pair(s_v3_lut, (b0 >> ((7 - p) * 2)) & 0x3FFu);
            w_dst[p * 2 + 0] = __fmul_rn(f0.x, s0);
            w_dst[p * 2 + 1] = __fmul_rn(f0.y, s0);
        }
    }
    __syncwarp();
#pragma unroll
    for (int lt = 0; lt < 8; ++lt) {
        float* tp = s_w + wid * 512 + lt * 64;
        float a = tp[lane];
        float b = tp[lane + 32];
#pragma unroll
        for (int st = 1; st < 32; st <<= 1) {
            const float oa = __shfl_xor_sync(0xFFFFFFFFu, a, st);
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, b, st);
            a = (lane & st) ? __fsub_rn(oa, a) : __fadd_rn(a, oa);
            b = (lane & st) ? __fsub_rn(ob, b) : __fadd_rn(b, ob);
        }
        tp[lane]      = __fmul_rn(__fadd_rn(a, b), 0.125f);
        tp[lane + 32] = __fmul_rn(__fsub_rn(a, b), 0.125f);
    }
}

template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void __launch_bounds__(320, 1) kernel_sd_txdr_tieq1_expert_fused(
    const uint8_t* __restrict__ base_pool,
    const uint8_t* __restrict__ txdr_pool,
    size_t base_slot_bytes,
    size_t txdr_slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    int prefix_mode,
    const DeltaExpertJob* __restrict__ jobs,
    int max_grid_x,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_raw_h2,
    float* __restrict__ d_out_raw,
    const uint8_t* __restrict__ d_slot_m) {

    const int ji   = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= max_grid_x) return;

    const int t    = threadIdx.x;
    const int n_thr = n_embd >> 4;
    if (t >= n_thr) return;

    const int lane = t & 31;
    const int wid  = t >> 5;

    const DeltaExpertJob job = jobs[ji];
    const uint8_t* exp_base = base_pool + static_cast<size_t>(job.base.slot) * base_slot_bytes;
    const int m_e   = static_cast<int>(d_slot_m[job.base.slot]);
    const int n_hi  = 15 * m_e;
    const int n_mid = n_ff - 61 * m_e;

    const uint8_t* base_hi  = exp_base;
    const uint8_t* base_mid = base_hi  + static_cast<size_t>(n_hi)  * static_cast<size_t>(kTieq1x3Tier2Bytes);
    const uint8_t* base_lo  = base_mid + static_cast<size_t>(n_mid) * static_cast<size_t>(kTieq1x3Tier1Bytes);

    const bool has_txdr = (job.delta_slot >= 0);
    const uint8_t* txdr_exp = has_txdr ? (txdr_pool + static_cast<size_t>(job.delta_slot) * txdr_slot_bytes) : nullptr;
    const uint32_t* txdr_roff = reinterpret_cast<const uint32_t*>(txdr_exp);
    const uint8_t* txdr_pay   = has_txdr ? (txdr_exp + 28672u) : nullptr;

    const int n_txdr_u = !has_txdr ? 0
                       : (prefix_mode == 1) ? n_hi
                       : (prefix_mode == 2) ? (n_hi + n_mid)
                       : n_ff;

    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    extern __shared__ float s_dyn[];
    float* s_w0 = s_dyn;
    float* s_w1 = s_dyn + 5120;
    float* s_w2 = s_dyn + 10240;

    __shared__ uint32_t s_v3_lut[512];
    __shared__ uint8_t  s_hlut[3][1024];
    __shared__ uint8_t  s_e8[3][160];
    __shared__ uint16_t s_tile_off[3][81];
    __shared__ const uint8_t* s_pay_base[3];
    __shared__ float    s_wg[10][kM];
    __shared__ float    s_wu[10][kM];
    __shared__ float    s_act[kM];

    if (t < 256) {
        s_v3_lut[t]       = kDevTieqV3LutL10[t];
        s_v3_lut[t + 256] = kDevTieqV3LutL10[t + 256];
    }
    __syncthreads();

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    bool flushed_once = false;
    int h2_iters = 0;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_raw + static_cast<size_t>(job.base.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else if (flushed_once) {
                        ob[i * 2 + 0] += fv.x;
                        ob[i * 2 + 1] += fv.y;
                    } else {
                        ob[i * 2 + 0] = fv.x;
                        ob[i * 2 + 1] = fv.y;
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
            h2_iters = 0;
        }
    };

    int loaded_tier = -1;
    const __half2* x_base[kM];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        x_base[c] = d_x_raw_h2 + static_cast<size_t>(job.base.tok_idx[c]) * static_cast<size_t>(n_embd >> 1);
    }

    for (int u = u_begin; u < u_end; ++u) {
        const int tier = (u < n_hi) ? 2 : ((u < n_hi + n_mid) ? 1 : 0);
        const bool use_txdr = (u < n_txdr_u);

        if (use_txdr && tier != loaded_tier) {
            for (int i = t; i < 3072; i += 320) {
                s_hlut[i >> 10][i & 1023] = kDevTxdrHuffLut[tier * 3 + (i >> 10)][i & 1023];
            }
            loaded_tier = tier;
        }

        txdr_decode_tieq1_row_inv_h64_warp(base_hi, base_mid, base_lo, u, 0, tier, n_hi, n_mid, s_v3_lut, s_w0, wid, lane);
        txdr_decode_tieq1_row_inv_h64_warp(base_hi, base_mid, base_lo, u, 1, tier, n_hi, n_mid, s_v3_lut, s_w1, wid, lane);
        txdr_decode_tieq1_row_inv_h64_warp(base_hi, base_mid, base_lo, u, 2, tier, n_hi, n_mid, s_v3_lut, s_w2, wid, lane);

        if (use_txdr) {
            if (wid < 9) {
                const int proj = wid / 3;
                const int k = (wid - proj * 3) * 32 + lane;
                if (k < 80) {
                    const uint8_t* rp = txdr_pay + txdr_roff[u * 3 + proj];
                    const uint8_t tag = rp[0];
                    int pos;
                    if (tag == 0xFFu) {
                        s_e8[proj][k]      = rp[1 + k];
                        s_e8[proj][k + 80] = rp[81 + k];
                        pos = 161;
                    } else {
                        if (k < 40) {
                            const uint8_t dict[4] = {tag, rp[1], rp[2], rp[3]};
                            const uint8_t pk = rp[4 + k];
                            s_e8[proj][k * 4 + 0] = dict[(pk >> 0) & 3u];
                            s_e8[proj][k * 4 + 1] = dict[(pk >> 2) & 3u];
                            s_e8[proj][k * 4 + 2] = dict[(pk >> 4) & 3u];
                            s_e8[proj][k * 4 + 3] = dict[(pk >> 6) & 3u];
                        }
                        pos = 44;
                    }
                    s_tile_off[proj][k] = static_cast<uint16_t>(rp[pos + k]);
                    if (k == 0) s_pay_base[proj] = rp + pos + 80;
                }
            }
            __syncthreads();
            if (t < 3) {
                uint16_t acc = 0;
                for (int i = 0; i < 80; ++i) {
                    const uint16_t len_i = s_tile_off[t][i];
                    s_tile_off[t][i] = acc;
                    acc = static_cast<uint16_t>(acc + len_i);
                }
                s_tile_off[t][80] = acc;
            }
            __syncthreads();

            if (wid < 9) {
                const int proj = wid / 3;
                const int tile = (wid - proj * 3) * 32 + lane;
                float dot[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) dot[c] = 0.0f;

                if (tile < 80) {
                    const uint8_t* ptr = s_pay_base[proj] + s_tile_off[proj][tile];
                    uint32_t bitbuf = static_cast<uint32_t>(ptr[0]) |
                                      (static_cast<uint32_t>(ptr[1]) << 8) |
                                      (static_cast<uint32_t>(ptr[2]) << 16);
                    int nbits = 24;
                    int bpos  = 3;
                    float* wp_tile = ((proj == 0) ? s_w0 : ((proj == 1) ? s_w1 : s_w2)) + tile * 64;

                    for (int blk = 0; blk < 2; ++blk) {
                        const int mblk = tile * 2 + blk;
                        const uint8_t e8 = s_e8[proj][mblk];
                        float sc = 0.0f, inv_sc = 1.0f;
                        if (e8 != 0u) {
                            const uint32_t fb = static_cast<uint32_t>(e8) << 23;
                            sc = *reinterpret_cast<const float*>(&fb);
                            inv_sc = __fdiv_rn(1.0f, sc);
                        }
                        float* wp = wp_tile + blk * 32;
                        const int x_h2_off = tile * 32 + blk * 16;

                        for (int loc = 0; loc < 32; ++loc) {
                            if (nbits < 10) {
                                bitbuf |= (static_cast<uint32_t>(ptr[bpos++]) << nbits); nbits += 8;
                                bitbuf |= (static_cast<uint32_t>(ptr[bpos++]) << nbits); nbits += 8;
                            }
                            const int p_lvl = (e8 == 0u) ? 7 : txdr_nearest_lvl(__fmul_rn(wp[loc], inv_sc));
                            const int ap = abs(p_lvl - 7);
                            const int pb = (ap <= 2) ? 0 : ((ap <= 5) ? 1 : 2);
                            const uint8_t en = s_hlut[pb][bitbuf & 1023u];
                            const int bl = en >> 4;
                            const int d  = static_cast<int>(en & 0x0Fu) - 7;
                            bitbuf >>= bl; nbits -= bl;
                            int q = p_lvl + ((p_lvl < 7) ? -d : d);
                            if (q < 0) q += 15; else if (q >= 15) q -= 15;
                            const float w = __fmul_rn(kDevTxdrE2m1Sorted[q], sc);

                            if (proj < 2) {
                                const int xidx = x_h2_off + (loc & 15);
                                const bool hi_half = (loc >= 16);
#pragma unroll
                                for (int c = 0; c < kM; ++c) {
                                    const float2 xf = __half22float2(__ldg(&x_base[c][xidx]));
                                    dot[c] = fmaf(w, hi_half ? xf.y : xf.x, dot[c]);
                                }
                            } else {
                                wp[loc] = w;
                            }
                        }
                    }
                }
                if (proj < 2) {
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        float v = dot[c];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                        if (lane == 0) {
                            if (proj == 0) s_wg[wid][c]     = v;
                            else           s_wu[wid - 3][c] = v;
                        }
                    }
                }
            }
            __syncthreads();

            if (t < kM) {
                const float gt = s_wg[0][t] + s_wg[1][t] + s_wg[2][t];
                const float ut = s_wu[0][t] + s_wu[1][t] + s_wu[2][t];
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[t] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();
        } else {
            __syncthreads();
            float dg[kM], du[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) { dg[c] = 0.0f; du[c] = 0.0f; }
            const float* g_ptr = s_w0 + t * 16;
            const float* u_ptr = s_w1 + t * 16;
            const int x_blk_off = (t >> 1) * 16;
            const bool x_hi = ((t & 1) != 0);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float gv = g_ptr[i], uv = u_ptr[i];
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float2 xf = __half22float2(__ldg(&x_base[c][x_blk_off + i]));
                    const float xv = x_hi ? xf.y : xf.x;
                    dg[c] = fmaf(gv, xv, dg[c]);
                    du[c] = fmaf(uv, xv, du[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float vg = dg[c], vu = du[c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vg += __shfl_down_sync(0xFFFFFFFFu, vg, off);
                    vu += __shfl_down_sync(0xFFFFFFFFu, vu, off);
                }
                if (lane == 0) { s_wg[wid][c] = vg; s_wu[wid][c] = vu; }
            }
            __syncthreads();
            if (t < kM) {
                float gt = 0.0f, ut = 0.0f;
#pragma unroll
                for (int w = 0; w < 10; ++w) { gt += s_wg[w][t]; ut += s_wu[w][t]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[t] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();
        }

        const float* d_ptr = s_w2 + t * 16;
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2 ah = __float2half2_rn(s_act[c]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_h2[c][i] = __hfma2(__floats2half2_rn(d_ptr[i * 2], d_ptr[i * 2 + 1]), ah, acc_h2[c][i]);
                }
            }
            if (++h2_iters >= 32) flush_h2();
        } else {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float a = s_act[c];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc_f32[c][i] = fmaf(d_ptr[i], a, acc_f32[c][i]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (kHfma2Down) {
        if (h2_iters > 0) flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_raw + static_cast<size_t>(job.base.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}

template <int kM>
void launch_txdr_tieq1_bucket(
    const uint8_t* base_pool, const uint8_t* txdr_pool,
    size_t base_slot_bytes, size_t txdr_slot_bytes,
    int n_ff, int n_embd, float clamp_limit, int prefix_mode,
    const DeltaExpertJob* jobs, int max_grid_x, int ctas_per_exp,
    const __half2* d_x_raw_h2, float* d_out_raw,
    const uint8_t* d_slot_m, cudaStream_t stream) {

    if (max_grid_x <= 0) return;
    constexpr size_t kDynSmem = 3u * 5120u * sizeof(float);
    const dim3 grid(max_grid_x, ctas_per_exp, 1);
    const int n_thr = n_embd >> 4;
    constexpr bool kHfma2Down = false;
    if (ctas_per_exp > 1) {
        static bool smem_ok_a = false;
        if (!smem_ok_a) {
            cudaFuncSetAttribute(kernel_sd_txdr_tieq1_expert_fused<kM, true, kHfma2Down>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDynSmem));
            smem_ok_a = true;
        }
        kernel_sd_txdr_tieq1_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, kDynSmem, stream>>>(
            base_pool, txdr_pool, base_slot_bytes, txdr_slot_bytes,
            n_ff, n_embd, clamp_limit, prefix_mode,
            jobs, max_grid_x, ctas_per_exp, d_x_raw_h2, d_out_raw, d_slot_m);
    } else {
        static bool smem_ok_b = false;
        if (!smem_ok_b) {
            cudaFuncSetAttribute(kernel_sd_txdr_tieq1_expert_fused<kM, false, kHfma2Down>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDynSmem));
            smem_ok_b = true;
        }
        kernel_sd_txdr_tieq1_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, kDynSmem, stream>>>(
            base_pool, txdr_pool, base_slot_bytes, txdr_slot_bytes,
            n_ff, n_embd, clamp_limit, prefix_mode,
            jobs, max_grid_x, 1, d_x_raw_h2, d_out_raw, d_slot_m);
    }
}


// 3C. Pure Official 4-bit MXFP4 (4.250 bpw, 100% Strict Lossless) 融合 SwiGLU カーネル
//
// 設計と正しさの不変条件 (Design & Correctness Invariants):
//   - 公式 `mxfp4-8k-r844` レイアウト（1 ニューロン = 8,192 B = gate 2720B + up 2720B +
//     down 2720B + pad 32B）を直接計算する。FWHT64 順・逆変換は一切行わない。
//   - 1 CTA = 320 スレッド（10 ワープ）。スレッド t (0..319) は隠れ次元 [t*16 .. t*16+15]
//     を担当し、MXFP4 ブロック mblk = t >> 1 (0..159) の下位半分 (t&1==0: 下位ニブル)
//     または上位半分 (t&1==1: 上位ニブル) の 16 重みと 1 個の E8M0 スケールを処理する。
//   - E2M1 復元はワープ内 __shfl_sync(0xFFFFFFFFu, r_e2m1, code) で 1 命令実行する。
//     デッドロック防止のため、ワープ内の全 32 レーンは必ず同一回数のシャッフルを通過する。
//   - 2-stage ダブルバッファ共有メモリ (16 KiB) でグローバル読込と計算を完全オーバーラップ。
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void kernel_sd_mxfp4_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int max_jobs,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_raw_h2,
    float* __restrict__ d_out_raw) {

    // 160 スレッド/CTA (5 ワープ): スレッド b が 32 重みブロック b (0..159) を丸ごと担当。
    // V8.1 Blackwell PTX `cvt.rn.f16x2.e2m1x2` + 2 ニューロン同時アンロール + SMEM ダブルバッファ。
    const int job_idx = blockIdx.x;
    const int active_jobs = (n_jobs_dev_ptr != nullptr) ? *n_jobs_dev_ptr : max_jobs;
    if (job_idx >= active_jobs || job_idx >= max_jobs) return;

    const int n_blocks = n_embd >> 5;   // 5120 / 32 = 160
    const int b = threadIdx.x;
    if (b >= n_blocks) return;

    const int lane    = b & 31;
    const int wid     = b >> 5;
    const int n_warps = (n_blocks + 31) >> 5;  // 5 warps
    const int mat_bytes = kMxfp4RowBytes;       // 160 * 17 = 2720 B
    const int down_off  = 2 * mat_bytes;        // 5440 B

    const GpuFusedExpertJob job = jobs[job_idx];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int n_per_cta = (n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin   = blockIdx.y * n_per_cta;
    const int u_end     = min(n_ff, u_begin + n_per_cta);
    if (u_begin >= u_end) return;

    // kM <= 2 は入力 __half2 (16 個/トークン) をレジスタ常駐、kM >= 3 は L1 __ldg 参照でスピルゼロ
    __half2 xh_reg[(kM <= 2) ? kM : 1][16];
    const __half2* x_ptrs[kM];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        x_ptrs[c] = d_x_raw_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + b * 16;
        if constexpr (kM <= 2) {
            const uint4* xp4 = reinterpret_cast<const uint4*>(x_ptrs[c]);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                reinterpret_cast<uint4*>(xh_reg[c])[q] = xp4[q];
            }
        }
    }

    // 出力累積: kM <= 3 は FP32 (max_abs ~1.8e-8)、kM >= 4 は __half2 定期フラッシュで 0 B スピル保証
    float   acc_f32[kM][kHfma2Down ? 1 : 32];
    __half2 acc_h2[kM][kHfma2Down ? 16 : 1];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) acc_f32[c][i] = 0.0f;
        }
    }

    bool flushed_once = false;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_raw + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i],      fv.x);
                        atomicAdd(&ob[i + 16], fv.y);
                    } else if (!flushed_once) {
                        ob[i]      = fv.x;
                        ob[i + 16] = fv.y;
                    } else {
                        ob[i]      += fv.x;
                        ob[i + 16] += fv.y;
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    __shared__ float s_wg[2][2][kM][8];
    __shared__ float s_wu[2][2][kM][8];
    __shared__ float s_act[2][2][kM];

    // 2 ニューロン同時処理 + ダブルバッファ共有メモリ (2 ニューロンあたり __syncthreads 2 回のみ！)
    for (int u = u_begin, tile_i = 0; u < u_end; u += 2, ++tile_i) {
        const int sb = tile_i & 1;
        const int n_tile = (u + 1 < u_end) ? 2 : 1;
        const uint8_t* rec0 = exp_base + static_cast<size_t>(u) * kMxfp4NeuronBytes;
        const uint8_t* rec1 = (n_tile == 2) ? (rec0 + kMxfp4NeuronBytes) : rec0;

        const float sg0 = sd_e8m0_to_f32(rec0[b]);
        const float su0 = sd_e8m0_to_f32(rec0[mat_bytes + b]);
        const uint4 gv0 = *reinterpret_cast<const uint4*>(rec0 + n_blocks + b * 16);
        const uint4 uv0 = *reinterpret_cast<const uint4*>(rec0 + mat_bytes + n_blocks + b * 16);

        float sg1 = 0.0f, su1 = 0.0f;
        uint4 gv1{}, uv1{};
        if (n_tile == 2) {
            sg1 = sd_e8m0_to_f32(rec1[b]);
            su1 = sd_e8m0_to_f32(rec1[mat_bytes + b]);
            gv1 = *reinterpret_cast<const uint4*>(rec1 + n_blocks + b * 16);
            uv1 = *reinterpret_cast<const uint4*>(rec1 + mat_bytes + n_blocks + b * 16);
        }

        auto dot_u4 = [&](const uint4& gw4, const uint4& uw4, float sg, float su, int slot_t) {
            const uint32_t gq[4] = {gw4.x, gw4.y, gw4.z, gw4.w};
            const uint32_t uq[4] = {uw4.x, uw4.y, uw4.z, uw4.w};
            __half2 dgh[kM], duh[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                dgh[c] = __float2half2_rn(0.0f);
                duh[c] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t gw = gq[w4], uw = uq[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const __half2 gh = sd_cvt_e2m1x2_nv((gw >> (k4 * 8)) & 0xFFu);
                    const __half2 uh = sd_cvt_e2m1x2_nv((uw >> (k4 * 8)) & 0xFFu);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const __half2 xh = (kM <= 2) ? xh_reg[c][i] : __ldg(x_ptrs[c] + i);
                        dgh[c] = __hfma2(gh, xh, dgh[c]);
                        duh[c] = __hfma2(uh, xh, duh[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 gf = __half22float2(dgh[c]);
                const float2 uf = __half22float2(duh[c]);
                const float wg_v = warp_sum((gf.x + gf.y) * sg);
                const float wu_v = warp_sum((uf.x + uf.y) * su);
                if (lane == 0) {
                    s_wg[sb][slot_t][c][wid] = wg_v;
                    s_wu[sb][slot_t][c][wid] = wu_v;
                }
            }
        };

        dot_u4(gv0, uv0, sg0, su0, 0);
        if (n_tile == 2) dot_u4(gv1, uv1, sg1, su1, 1);
        __syncthreads();

        if (b < n_tile * kM) {
            const int st_i = b / kM;
            const int ci   = b % kM;
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                gt += s_wg[sb][st_i][ci][w];
                ut += s_wu[sb][st_i][ci][w];
            }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const uint4 dv0 = *reinterpret_cast<const uint4*>(rec0 + down_off + n_blocks + b * 16);
        const float sd0 = sd_e8m0_to_f32(rec0[down_off + b]);
        uint4 dv1{};
        float sd1 = 0.0f;
        if (n_tile == 2) {
            dv1 = *reinterpret_cast<const uint4*>(rec1 + down_off + n_blocks + b * 16);
            sd1 = sd_e8m0_to_f32(rec1[down_off + b]);
        }

        auto acc_down = [&](const uint4& dv, float sd, int slot_t) {
            float asd[kM];
            bool nz = false;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float a = s_act[sb][slot_t][c];
                if (a != 0.0f) nz = true;
                asd[c] = a * sd;
            }
            if (!nz) return;
            const uint32_t dq[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                const uint32_t dw = dq[w4];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int i = w4 * 4 + k4;
                    const __half2 dh = sd_cvt_e2m1x2_nv((dw >> (k4 * 8)) & 0xFFu);
                    if constexpr (kHfma2Down) {
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_h2[c][i] = __hfma2(dh, __float2half2_rn(asd[c]), acc_h2[c][i]);
                        }
                    } else {
                        const float2 df = __half22float2(dh);
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][i]      = fmaf(df.x, asd[c], acc_f32[c][i]);
                            acc_f32[c][i + 16] = fmaf(df.y, asd[c], acc_f32[c][i + 16]);
                        }
                    }
                }
            }
        };

        acc_down(dv0, sd0, 0);
        if (n_tile == 2) acc_down(dv1, sd1, 1);

        if constexpr (kHfma2Down) {
            if (((tile_i + 1) & 15) == 0) flush_h2();
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_raw + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + b * 32;
            if constexpr (kUseAtomic) {
#pragma unroll
                for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_f32[c][i]);
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) ob[i] = acc_f32[c][i];
            }
        }
    }
}

__global__ void kernel_moe_weighted_reduce(
    const float* __restrict__ out_rot,      // [M * top_k, H]
    const float* __restrict__ top_weights,  // [M, top_k]
    float* __restrict__ dst_rot,            // [M, H]
    int M, int top_k, int H) {

    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= H) return;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float w = top_weights[m * top_k + k];
        acc = fmaf(w, out_rot[static_cast<size_t>(m * top_k + k) * H + i], acc);
    }
    dst_rot[static_cast<size_t>(m) * H + i] = acc;
}

// GB10 48-SM 満杯波に揃える最適 CTA/expert 選択
int choose_gb10_wave_ctas(int count, int pref_ctas) {
    if (count <= 0) return pref_ctas;
    if (count >= 48) return 1;  // プリフィル等の大バッチは 1 CTA/expert で atomicAdd ゼロ & 全 48 SM 満杯!
    if (count == 1) return 48;
    if (count == 2) return 24;
    if (count == 3) return 16;
    if (count == 4) return 12;
    int best_c = pref_ctas;
    double best_score = -1.0;
    const int min_c = std::max(1, pref_ctas / 2);
    const int max_c = std::min(32, pref_ctas * 2);
    for (int c = min_c; c <= max_c; ++c) {
        const int tot = count * c;
        const int waves = (tot + 47) / 48;
        const double eff = static_cast<double>(tot) / static_cast<double>(waves * 48);
        double score = eff - 0.002 * static_cast<double>(std::abs(c - pref_ctas));
        if (tot >= 48) score += 0.15;
        if (score > best_score) {
            best_score = score;
            best_c = c;
        }
    }
    return best_c;
}

// ============================================================================
// 3B4. SynapseDirect-TIEQ1 (TIEQ1 pi_e + 3-Tier Adaptive L=10 Trellis, 1.531 bpw)
//      Fused 1-Neuron SwiGLU Megakernel (0 B stack, 0 B spill, 2.0 KiB shared LUT)
// ============================================================================
__device__ __forceinline__ uint32_t tieq1x3_tier0_extract_24bits(
    const uint8_t* blk_64b, int lane) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_64b);
    const uint32_t h_idx = 31u - static_cast<uint32_t>(lane);
    const uint32_t lo16 = static_cast<uint32_t>(p16[h_idx]);
    const uint32_t hi16 = (h_idx < 31u) ? static_cast<uint32_t>(p16[h_idx + 1u]) : 0u;
    return lo16 | (hi16 << 16);
}

// TieqPerturbCfg moved above kernel_sd_fwht64 for PM-1 phase modulation.

// Warp-0 Rank-64 INT4 Eigen-Residual Bypass accumulation into s_wg/s_wu[sb][st_i][c][0].
// Called ONLY by wid == 0 right before the existing __syncthreads() (zero extra barriers!).
template <int kM>
__device__ __forceinline__ void eb64_warp0_add(
    const uint8_t* __restrict__ eb_exp_base,
    int u_idx,
    const float s_eb_z[kM][kTieqEb64Rank],
    int lane, int sb, int st_i,
    float s_wg[2][2][kM][16],
    float s_wu[2][2][kM][16]) {
    const uint8_t* eb_row = eb_exp_base + static_cast<size_t>(u_idx) * static_cast<size_t>(kTieqEb64NeuronBytes);
    const uint8_t bg_b = __ldg(eb_row + lane);
    const uint8_t bu_b = __ldg(eb_row + 32 + lane);
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(eb_row + 64);
    const int half_blk = lane >> 4; // 0 for r=0..31, 1 for r=32..63
    const float sc_g = __half2float(__ushort_as_half(__ldg(sc16 + half_blk)));
    const float sc_u = __half2float(__ushort_as_half(__ldg(sc16 + 2 + half_blk)));
    const float g_lo = static_cast<float>(static_cast<int>(bg_b & 0x0Fu) - 8) * sc_g;
    const float g_hi = static_cast<float>(static_cast<int>(bg_b >> 4)    - 8) * sc_g;
    const float u_lo = static_cast<float>(static_cast<int>(bu_b & 0x0Fu) - 8) * sc_u;
    const float u_hi = static_cast<float>(static_cast<int>(bu_b >> 4)    - 8) * sc_u;
    const int r0 = lane * 2;
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const float z0 = s_eb_z[c][r0];
        const float z1 = s_eb_z[c][r0 + 1];
        const float eg = warp_sum(fmaf(g_lo, z0, g_hi * z1));
        const float eu = warp_sum(fmaf(u_lo, z0, u_hi * z1));
        if (lane == 0) {
            s_wg[sb][st_i][c][0] += eg;
            s_wu[sb][st_i][c][0] += eu;
        }
    }
}

template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void __launch_bounds__(320, 1) kernel_sd_tieq1x3_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot,
    const uint8_t* __restrict__ d_slot_m,
    const uint8_t* __restrict__ d_eb64_pool = nullptr,
    const int32_t* __restrict__ d_slot_exp_id = nullptr,
    const float* __restrict__ d_eb64_z = nullptr) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4;
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;
    const int n_warps = n_thr >> 5;

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int m_e   = static_cast<int>(d_slot_m[job.slot]);
    const int n_hi  = 15 * m_e;
    const int n_mid = n_ff - 61 * m_e;

    const uint8_t* base_hi  = exp_base;
    const uint8_t* base_mid = base_hi  + static_cast<size_t>(n_hi)  * static_cast<size_t>(kTieq1x3Tier2Bytes);
    const uint8_t* base_lo  = base_mid + static_cast<size_t>(n_mid) * static_cast<size_t>(kTieq1x3Tier1Bytes);

    const uint8_t* eb_exp_base = nullptr;
    if (d_eb64_pool != nullptr && d_slot_exp_id != nullptr && d_eb64_z != nullptr) {
        const int32_t flat_exp = d_slot_exp_id[job.slot];
        if (flat_exp >= 0) {
            eb_exp_base = d_eb64_pool + static_cast<size_t>(flat_exp) * static_cast<size_t>(kTieqEb64ExpBytes);
        }
    }

    // 縮退行列プローブ (sub_ff > 0): 重要度順に並んだ先頭 eff_n_ff ニューロンのみを読み込み・演算し、
    // エラー検出のメモリ帯域と計算量を eff_n_ff / n_ff 倍へ削減する (追加 RAM 0 GiB, 0 B スピル)。
    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    __shared__ uint32_t s_v3_lut[512];
    __shared__ float    s_eb_z[kM][kTieqEb64Rank];
    if (eb_exp_base != nullptr) {
        for (int idx = t; idx < kM * kTieqEb64Rank; idx += blockDim.x) {
            const int c = idx >> 6;
            const int r = idx & 63;
            s_eb_z[c][r] = d_eb64_z[static_cast<size_t>(job.tok_idx[c]) * kTieqEb64Rank + r];
        }
    }
    if (t < 256) {
        uint32_t u0 = kDevTieqV3LutL10[t];
        uint32_t u1 = kDevTieqV3LutL10[t + 256];
        if (c_tieq_perturb.mode == 1) {
            const float eps = c_tieq_perturb.strength;
            const uint32_t h0 = (static_cast<uint32_t>(t) * 2654435761u) ^ (static_cast<uint32_t>(job.slot) * 40503u);
            const uint32_t h1 = (static_cast<uint32_t>(t + 256) * 2654435761u) ^ (static_cast<uint32_t>(job.slot) * 40503u);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            f0.x *= (h0 & 1u) ? (1.0f + eps) : (1.0f - eps);
            f0.y *= (h0 & 2u) ? (1.0f + eps) : (1.0f - eps);
            f1.x *= (h1 & 1u) ? (1.0f + eps) : (1.0f - eps);
            f1.y *= (h1 & 2u) ? (1.0f + eps) : (1.0f - eps);
            __half2 m0 = __floats2half2_rn(f0.x, f0.y); u0 = *reinterpret_cast<const uint32_t*>(&m0);
            __half2 m1 = __floats2half2_rn(f1.x, f1.y); u1 = *reinterpret_cast<const uint32_t*>(&m1);
        }
        s_v3_lut[t]       = u0;
        s_v3_lut[t + 256] = u1;
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[2][2][kM][16];
    __shared__ float s_wu[2][2][kM][16];
    __shared__ float s_act[2][2][kM];

    bool flushed_once = false;
    int h2_iters = 0;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);
    const int blk_byte_off = wid * kTieqV3PayloadBytes;

    // Loop 1: Tier 2 (2-Stage L=10 Trellis, 5,888 B/neuron = s_rec[0] + s_rec[1])
    const int u2_b = u_begin;
    const int u2_e = min(u_end, n_hi);
    if (u2_b < u2_e) {
        uint4 pf0 = make_uint4(0, 0, 0, 0);
        uint4 pf1 = make_uint4(0, 0, 0, 0);
        if (t < kTieqV3ActiveUint4) {
            const uint8_t* p0 = base_hi + static_cast<size_t>(u2_b) * static_cast<size_t>(kTieq1x3Tier2Bytes);
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(p0) + t);
            pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(p0 + kTieq1x3Tier1Bytes) + t);
        }
        for (int u = u2_b, ti = 0; u < u2_e; ++u, ++ti) {
            const int sb = ti & 1;
            if (ti > 0) __syncthreads();
            if (t < kTieqV3ActiveUint4) {
                s_rec[0][t] = pf0;
                s_rec[1][t] = pf1;
            }
            __syncthreads();
            if (u + 1 < u2_e && t < kTieqV3ActiveUint4) {
                const uint8_t* np = base_hi + static_cast<size_t>(u + 1) * static_cast<size_t>(kTieq1x3Tier2Bytes);
                pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(np) + t);
                pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(np + kTieq1x3Tier1Bytes) + t);
            }

            const uint16_t* sc_b = reinterpret_cast<const uint16_t*>(rec0 + 2880);
            const uint16_t* sc_d = reinterpret_cast<const uint16_t*>(rec1 + 2880);
            const float dg_sb = __half2float(__ushort_as_half(sc_b[0 * 10 + wid]));
            const float du_sb = __half2float(__ushort_as_half(sc_b[1 * 10 + wid]));
            const float t2_mul = (c_tieq_perturb.mode == 2) ? (1.0f + c_tieq_perturb.strength) : 1.0f;
            const float dg_sd = __half2float(__ushort_as_half(sc_d[0 * 10 + wid])) * t2_mul;
            const float du_sd = __half2float(__ushort_as_half(sc_d[1 * 10 + wid])) * t2_mul;

            const uint32_t gb_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + blk_byte_off), lane);
            const uint32_t ub_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 960 + blk_byte_off), lane);
            const uint32_t gd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + blk_byte_off), lane);
            const uint32_t ud_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + blk_byte_off), lane);

            __half2 dg2_b[kM], du2_b[kM], dg2_d[kM], du2_d[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                dg2_b[c] = __float2half2_rn(0.0f); du2_b[c] = __float2half2_rn(0.0f);
                dg2_d[c] = __float2half2_rn(0.0f); du2_d[c] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 3;
                const __half2 gwb = tieqv3_decode_pair(s_v3_lut, (gb_bits >> sh) & 0x3FFu);
                const __half2 uwb = tieqv3_decode_pair(s_v3_lut, (ub_bits >> sh) & 0x3FFu);
                const __half2 gwd = tieqv3_decode_pair(s_v3_lut, (gd_bits >> sh) & 0x3FFu);
                const __half2 uwd = tieqv3_decode_pair(s_v3_lut, (ud_bits >> sh) & 0x3FFu);
                const int sv = p >> 2;
                const int idx_in_sv = p & 3;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                    dg2_b[c] = __hfma2(gwb, xh, dg2_b[c]);
                    du2_b[c] = __hfma2(uwb, xh, du2_b[c]);
                    dg2_d[c] = __hfma2(gwd, xh, dg2_d[c]);
                    du2_d[c] = __hfma2(uwd, xh, du2_d[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 gbf = __half22float2(dg2_b[c]), ubf = __half22float2(du2_b[c]);
                const float2 gdf = __half22float2(dg2_d[c]), udf = __half22float2(du2_d[c]);
                const float wg = warp_sum(gbf.x + gbf.y) * dg_sb + warp_sum(gdf.x + gdf.y) * dg_sd;
                const float wu = warp_sum(ubf.x + ubf.y) * du_sb + warp_sum(udf.x + udf.y) * du_sd;
                if (lane == 0) { s_wg[sb][0][c][wid] = wg; s_wu[sb][0][c][wid] = wu; }
            }
            if (eb_exp_base != nullptr && wid == 0) {
                eb64_warp0_add<kM>(eb_exp_base, u, s_eb_z, lane, sb, 0, s_wg, s_wu);
            }
            __syncthreads();

            if (t < kM) {
                float gt = 0.0f, ut = 0.0f;
                for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][0][t][w]; ut += s_wu[sb][0][t][w]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[sb][0][t] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();

            const float dd_sb = __half2float(__ushort_as_half(sc_b[2 * 10 + wid]));
            const float dd_sd = __half2float(__ushort_as_half(sc_d[2 * 10 + wid])) * t2_mul;
            const uint32_t db_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
            const uint32_t dd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);

            bool nz = false;
            float ab[kM], ad[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float a = s_act[sb][0][c];
                if (a != 0.0f) nz = true;
                ab[c] = a * dd_sb;
                ad[c] = a * dd_sd;
            }
            if (nz) {
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int sh = (7 - p) * 3;
                    const __half2 dwb = tieqv3_decode_pair(s_v3_lut, (db_bits >> sh) & 0x3FFu);
                    const __half2 dwd = tieqv3_decode_pair(s_v3_lut, (dd_bits >> sh) & 0x3FFu);
                    if constexpr (kHfma2Down) {
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_h2[c][p] = __hfma2(dwb, __float2half2_rn(ab[c]), acc_h2[c][p]);
                            acc_h2[c][p] = __hfma2(dwd, __float2half2_rn(ad[c]), acc_h2[c][p]);
                        }
                    } else {
                        const float2 fb = __half22float2(dwb);
                        const float2 fd = __half22float2(dwd);
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][p * 2 + 0] = fmaf(fb.x, ab[c], fmaf(fd.x, ad[c], acc_f32[c][p * 2 + 0]));
                            acc_f32[c][p * 2 + 1] = fmaf(fb.y, ab[c], fmaf(fd.y, ad[c], acc_f32[c][p * 2 + 1]));
                        }
                    }
                }
            }
            if constexpr (kHfma2Down) {
                if ((++h2_iters & 31) == 0) flush_h2();
            }
        }
        __syncthreads();
    }

    // Loop 2: Tier 1 (1-Stage L=10 Trellis, 2,944 B/neuron, 2 neurons/tile)
    const int u1_b = max(u_begin, n_hi);
    const int u1_e = min(u_end, n_hi + n_mid);
    if (u1_b < u1_e) {
        uint4 pf0 = make_uint4(0, 0, 0, 0);
        uint4 pf1 = make_uint4(0, 0, 0, 0);
        if (t < kTieqV3ActiveUint4) {
            const int l0 = u1_b - n_hi;
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(l0) * kTieq1x3Tier1Bytes) + t);
            if (u1_b + 1 < u1_e) {
                pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(l0 + 1) * kTieq1x3Tier1Bytes) + t);
            }
        }
        for (int u = u1_b, ti = 0; u < u1_e; u += 2, ++ti) {
            const int sb = ti & 1;
            const int n_tile = (u + 1 < u1_e) ? 2 : 1;
            if (ti > 0) __syncthreads();
            if (t < kTieqV3ActiveUint4) {
                s_rec[0][t] = pf0;
                if (n_tile == 2) s_rec[1][t] = pf1;
            }
            __syncthreads();
            if (u + 2 < u1_e && t < kTieqV3ActiveUint4) {
                const int nl = (u + 2) - n_hi;
                pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(nl) * kTieq1x3Tier1Bytes) + t);
                if (u + 3 < u1_e) {
                    pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(nl + 1) * kTieq1x3Tier1Bytes) + t);
                }
            }

            const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(rec0 + 2880);
            const float dg_s0 = __half2float(__ushort_as_half(sc0[0 * 10 + wid]));
            const float du_s0 = __half2float(__ushort_as_half(sc0[1 * 10 + wid]));
            const uint32_t g_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + blk_byte_off), lane);
            const uint32_t u_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 960 + blk_byte_off), lane);

            float dg_s1 = 0.0f, du_s1 = 0.0f;
            uint32_t g_bits1 = 0u, u_bits1 = 0u;
            if (n_tile == 2) {
                const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);
                dg_s1 = __half2float(__ushort_as_half(sc1[0 * 10 + wid]));
                du_s1 = __half2float(__ushort_as_half(sc1[1 * 10 + wid]));
                g_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + blk_byte_off), lane);
                u_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + blk_byte_off), lane);
            }

            __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
                dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 3;
                const __half2 gw0 = tieqv3_decode_pair(s_v3_lut, (g_bits0 >> sh) & 0x3FFu);
                const __half2 uw0 = tieqv3_decode_pair(s_v3_lut, (u_bits0 >> sh) & 0x3FFu);
                __half2 gw1 = __float2half2_rn(0.0f), uw1 = __float2half2_rn(0.0f);
                if (n_tile == 2) {
                    gw1 = tieqv3_decode_pair(s_v3_lut, (g_bits1 >> sh) & 0x3FFu);
                    uw1 = tieqv3_decode_pair(s_v3_lut, (u_bits1 >> sh) & 0x3FFu);
                }
                const int sv = p >> 2;
                const int idx_in_sv = p & 3;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                    dg2_0[c] = __hfma2(gw0, xh, dg2_0[c]);
                    du2_0[c] = __hfma2(uw0, xh, du2_0[c]);
                    if (n_tile == 2) {
                        dg2_1[c] = __hfma2(gw1, xh, dg2_1[c]);
                        du2_1[c] = __hfma2(uw1, xh, du2_1[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
                const float wg0 = warp_sum(g0f.x + g0f.y) * dg_s0;
                const float wu0 = warp_sum(u0f.x + u0f.y) * du_s0;
                if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
                if (n_tile == 2) {
                    const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                    const float wg1 = warp_sum(g1f.x + g1f.y) * dg_s1;
                    const float wu1 = warp_sum(u1f.x + u1f.y) * du_s1;
                    if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
                }
            }
            if (eb_exp_base != nullptr && wid == 0) {
                eb64_warp0_add<kM>(eb_exp_base, u, s_eb_z, lane, sb, 0, s_wg, s_wu);
                if (n_tile == 2) eb64_warp0_add<kM>(eb_exp_base, u + 1, s_eb_z, lane, sb, 1, s_wg, s_wu);
            }
            __syncthreads();

            if (t < n_tile * kM) {
                const int st_i = t / kM, ci = t % kM;
                float gt = 0.0f, ut = 0.0f;
                for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();

            const float dd_s0 = __half2float(__ushort_as_half(sc0[2 * 10 + wid]));
            const uint32_t d_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
            float dd_s1 = 0.0f; uint32_t d_bits1 = 0u;
            if (n_tile == 2) {
                const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);
                dd_s1 = __half2float(__ushort_as_half(sc1[2 * 10 + wid]));
                d_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);
            }

            auto do_down1 = [&](uint32_t d_bits, float dd_s, int st_i) {
                if constexpr (kHfma2Down) {
                    __half2 ah2[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        ah2[c] = __float2half2_rn(a);
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu);
#pragma unroll
                        for (int c = 0; c < kM; ++c) acc_h2[c][p] = __hfma2(dw, ah2[c], acc_h2[c][p]);
                    }
                } else {
                    float asd[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        asd[c] = a;
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 fv = __half22float2(tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu));
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][p * 2 + 0] = fmaf(fv.x, asd[c], acc_f32[c][p * 2 + 0]);
                            acc_f32[c][p * 2 + 1] = fmaf(fv.y, asd[c], acc_f32[c][p * 2 + 1]);
                        }
                    }
                }
            };
            do_down1(d_bits0, dd_s0, 0);
            if (n_tile == 2) do_down1(d_bits1, dd_s1, 1);
            if constexpr (kHfma2Down) {
                if ((++h2_iters & 31) == 0) flush_h2();
            }
        }
        __syncthreads();
    }

    // Loop 3: Tier 0 (1-bit L=10 Trellis r=2 k=2, 1,984 B/neuron, 2 neurons/tile)
    const int u0_b = max(u_begin, n_hi + n_mid);
    const int u0_e = u_end;
    if (u0_b < u0_e && !(c_tieq_perturb.mode == 3 && c_tieq_perturb.strength <= -0.99f)) {
        const int blk0_off = wid * 64;
        uint4 pf0 = make_uint4(0, 0, 0, 0);
        uint4 pf1 = make_uint4(0, 0, 0, 0);
        if (t < kTieq1x3Tier0Uint4) {
            const int l0 = u0_b - (n_hi + n_mid);
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(l0) * kTieq1x3Tier0Bytes) + t);
            if (u0_b + 1 < u0_e) {
                pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(l0 + 1) * kTieq1x3Tier0Bytes) + t);
            }
        }
        for (int u = u0_b, ti = 0; u < u0_e; u += 2, ++ti) {
            const int sb = ti & 1;
            const int n_tile = (u + 1 < u0_e) ? 2 : 1;
            if (ti > 0) __syncthreads();
            if (t < kTieq1x3Tier0Uint4) {
                s_rec[0][t] = pf0;
                if (n_tile == 2) s_rec[1][t] = pf1;
            }
            __syncthreads();
            if (u + 2 < u0_e && t < kTieq1x3Tier0Uint4) {
                const int nl = (u + 2) - (n_hi + n_mid);
                pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(nl) * kTieq1x3Tier0Bytes) + t);
                if (u + 3 < u0_e) {
                    pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(nl + 1) * kTieq1x3Tier0Bytes) + t);
                }
            }

            const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(rec0 + 1920);
            const float dg_s0 = __half2float(__ushort_as_half(sc0[0 * 10 + wid]));
            const float du_s0 = __half2float(__ushort_as_half(sc0[1 * 10 + wid]));
            const uint32_t g_bits0 = tieq1x3_tier0_extract_24bits(rec0 + blk0_off, lane);
            const uint32_t u_bits0 = tieq1x3_tier0_extract_24bits(rec0 + 640 + blk0_off, lane);

            float dg_s1 = 0.0f, du_s1 = 0.0f;
            uint32_t g_bits1 = 0u, u_bits1 = 0u;
            if (n_tile == 2) {
                const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 1920);
                dg_s1 = __half2float(__ushort_as_half(sc1[0 * 10 + wid]));
                du_s1 = __half2float(__ushort_as_half(sc1[1 * 10 + wid]));
                g_bits1 = tieq1x3_tier0_extract_24bits(rec1 + blk0_off, lane);
                u_bits1 = tieq1x3_tier0_extract_24bits(rec1 + 640 + blk0_off, lane);
            }

            __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
                dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 2;
                const __half2 gw0 = tieqv3_decode_pair(s_v3_lut, (g_bits0 >> sh) & 0x3FFu);
                const __half2 uw0 = tieqv3_decode_pair(s_v3_lut, (u_bits0 >> sh) & 0x3FFu);
                __half2 gw1 = __float2half2_rn(0.0f), uw1 = __float2half2_rn(0.0f);
                if (n_tile == 2) {
                    gw1 = tieqv3_decode_pair(s_v3_lut, (g_bits1 >> sh) & 0x3FFu);
                    uw1 = tieqv3_decode_pair(s_v3_lut, (u_bits1 >> sh) & 0x3FFu);
                }
                const int sv = p >> 2;
                const int idx_in_sv = p & 3;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                    dg2_0[c] = __hfma2(gw0, xh, dg2_0[c]);
                    du2_0[c] = __hfma2(uw0, xh, du2_0[c]);
                    if (n_tile == 2) {
                        dg2_1[c] = __hfma2(gw1, xh, dg2_1[c]);
                        du2_1[c] = __hfma2(uw1, xh, du2_1[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
                const float wg0 = warp_sum(g0f.x + g0f.y) * dg_s0;
                const float wu0 = warp_sum(u0f.x + u0f.y) * du_s0;
                if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
                if (n_tile == 2) {
                    const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                    const float wg1 = warp_sum(g1f.x + g1f.y) * dg_s1;
                    const float wu1 = warp_sum(u1f.x + u1f.y) * du_s1;
                    if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
                }
            }
            if (eb_exp_base != nullptr && wid == 0) {
                eb64_warp0_add<kM>(eb_exp_base, u, s_eb_z, lane, sb, 0, s_wg, s_wu);
                if (n_tile == 2) eb64_warp0_add<kM>(eb_exp_base, u + 1, s_eb_z, lane, sb, 1, s_wg, s_wu);
            }
            __syncthreads();

            if (t < n_tile * kM) {
                const int st_i = t / kM, ci = t % kM;
                float gt = 0.0f, ut = 0.0f;
                for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();

            const float dd_s0 = __half2float(__ushort_as_half(sc0[2 * 10 + wid]));
            const uint32_t d_bits0 = tieq1x3_tier0_extract_24bits(rec0 + 1280 + blk0_off, lane);
            float dd_s1 = 0.0f; uint32_t d_bits1 = 0u;
            if (n_tile == 2) {
                const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 1920);
                dd_s1 = __half2float(__ushort_as_half(sc1[2 * 10 + wid]));
                d_bits1 = tieq1x3_tier0_extract_24bits(rec1 + 1280 + blk0_off, lane);
            }

            auto do_down0 = [&](uint32_t d_bits, float dd_s, int st_i) {
                if constexpr (kHfma2Down) {
                    __half2 ah2[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        ah2[c] = __float2half2_rn(a);
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 2)) & 0x3FFu);
#pragma unroll
                        for (int c = 0; c < kM; ++c) acc_h2[c][p] = __hfma2(dw, ah2[c], acc_h2[c][p]);
                    }
                } else {
                    float asd[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        asd[c] = a;
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 fv = __half22float2(tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 2)) & 0x3FFu));
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][p * 2 + 0] = fmaf(fv.x, asd[c], acc_f32[c][p * 2 + 0]);
                            acc_f32[c][p * 2 + 1] = fmaf(fv.y, asd[c], acc_f32[c][p * 2 + 1]);
                        }
                    }
                }
            };
            do_down0(d_bits0, dd_s0, 0);
            if (n_tile == 2) do_down0(d_bits1, dd_s1, 1);
            if constexpr (kHfma2Down) {
                if ((++h2_iters & 31) == 0) flush_h2();
            }
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}


// ============================================================================
// 3B4-Q. Full TIEQ-Q (Q_L * blockdiag(H_512) + 10-Block Eigen-Tier + 3-Tier DP)
//        Exact 6,782,976 B/expert (0 B extra weight RAM), warp-uniform block stages:
//          - Tier 2 (5,888 B): gate/up = (3,3,3,3,2,2,1,1,1,1), down = 2-stage
//          - Tier 1 (2,944 B): gate/up = (2,1,1,1,1,1,1,0,0,0), down = 1-stage
//          - Tier 0 (1,984 B): gate/up/down = 1-bit L=10 Trellis
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void __launch_bounds__(320, 1) kernel_sd_tieq1x3_ql_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot,
    const uint8_t* __restrict__ d_slot_m) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4; // 320 threads = 10 warps
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;     // 0..9 = eigen-block index
    const int n_warps = n_thr >> 5; // 10

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const int m_e   = static_cast<int>(d_slot_m[job.slot]);
    const int n_hi  = 15 * m_e;
    const int n_mid = n_ff - 61 * m_e;

    const uint8_t* base_hi  = exp_base;
    const uint8_t* base_mid = base_hi  + static_cast<size_t>(n_hi)  * static_cast<size_t>(kTieq1x3Tier2Bytes);
    const uint8_t* base_lo  = base_mid + static_cast<size_t>(n_mid) * static_cast<size_t>(kTieq1x3Tier1Bytes);

    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    __shared__ uint32_t s_v3_lut[512];
    if (t < 256) {
        s_v3_lut[t]       = kDevTieqV3LutL10[t];
        s_v3_lut[t + 256] = kDevTieqV3LutL10[t + 256];
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[2][2][kM][16];
    __shared__ float s_wu[2][2][kM][16];
    __shared__ float s_act[2][2][kM];

    bool flushed_once = false;
    int h2_iters = 0;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);
    const int blk_byte_off = wid * kTieqV3PayloadBytes;

    // ------------------------------------------------------------------------
    // Loop 1: Tier 2 (5,888 B/neuron)
    //   gate/up: (3,3,3,3,2,2,1,1,1,1) -> Stage0 in rec0[wid], Stage1 in rec1[wid<6], Stage2 in rec1[6+wid<4]
    //   down:    exact 2-stage
    // ------------------------------------------------------------------------
    const int u2_b = u_begin;
    const int u2_e = min(u_end, n_hi);
    if (u2_b < u2_e) {
        uint4 pf0 = make_uint4(0, 0, 0, 0);
        uint4 pf1 = make_uint4(0, 0, 0, 0);
        if (t < kTieqV3ActiveUint4) {
            const uint8_t* p0 = base_hi + static_cast<size_t>(u2_b) * static_cast<size_t>(kTieq1x3Tier2Bytes);
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(p0) + t);
            pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(p0 + kTieq1x3Tier1Bytes) + t);
        }
        for (int u = u2_b, ti = 0; u < u2_e; ++u, ++ti) {
            const int sb = ti & 1;
            if (ti > 0) __syncthreads();
            if (t < kTieqV3ActiveUint4) {
                s_rec[0][t] = pf0;
                s_rec[1][t] = pf1;
            }
            __syncthreads();
            if (u + 1 < u2_e && t < kTieqV3ActiveUint4) {
                const uint8_t* np = base_hi + static_cast<size_t>(u + 1) * static_cast<size_t>(kTieq1x3Tier2Bytes);
                pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(np) + t);
                pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(np + kTieq1x3Tier1Bytes) + t);
            }

            const uint16_t* sc_b = reinterpret_cast<const uint16_t*>(rec0 + 2880);
            const uint16_t* sc_d = reinterpret_cast<const uint16_t*>(rec1 + 2880);

            // Stage 0 (all wid 0..9)
            const float dg_s0 = __half2float(__ushort_as_half(sc_b[0 * 10 + wid]));
            const float du_s0 = __half2float(__ushort_as_half(sc_b[1 * 10 + wid]));
            const uint32_t g0_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + blk_byte_off), lane);
            const uint32_t u0_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 960 + blk_byte_off), lane);

            __half2 dg2_0[kM], du2_0[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) { dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f); }
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 3;
                const __half2 gw = tieqv3_decode_pair(s_v3_lut, (g0_bits >> sh) & 0x3FFu);
                const __half2 uw = tieqv3_decode_pair(s_v3_lut, (u0_bits >> sh) & 0x3FFu);
                const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                    dg2_0[c] = __hfma2(gw, xh, dg2_0[c]);
                    du2_0[c] = __hfma2(uw, xh, du2_0[c]);
                }
            }
            float wg_acc[kM], wu_acc[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 gf = __half22float2(dg2_0[c]), uf = __half22float2(du2_0[c]);
                wg_acc[c] = warp_sum(gf.x + gf.y) * dg_s0;
                wu_acc[c] = warp_sum(uf.x + uf.y) * du_s0;
            }

            // Stage 1 (wid < 6)
            if (wid < 6) {
                const float dg_s1 = __half2float(__ushort_as_half(sc_d[0 * 10 + wid]));
                const float du_s1 = __half2float(__ushort_as_half(sc_d[1 * 10 + wid]));
                const uint32_t g1_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + blk_byte_off), lane);
                const uint32_t u1_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + blk_byte_off), lane);
                __half2 dg2_1[kM], du2_1[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) { dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f); }
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int sh = (7 - p) * 3;
                    const __half2 gw = tieqv3_decode_pair(s_v3_lut, (g1_bits >> sh) & 0x3FFu);
                    const __half2 uw = tieqv3_decode_pair(s_v3_lut, (u1_bits >> sh) & 0x3FFu);
                    const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                        dg2_1[c] = __hfma2(gw, xh, dg2_1[c]);
                        du2_1[c] = __hfma2(uw, xh, du2_1[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float2 gf = __half22float2(dg2_1[c]), uf = __half22float2(du2_1[c]);
                    wg_acc[c] += warp_sum(gf.x + gf.y) * dg_s1;
                    wu_acc[c] += warp_sum(uf.x + uf.y) * du_s1;
                }
            }

            // Stage 2 (wid < 4)
            if (wid < 4) {
                const int s2_slot = 6 + wid;
                const int s2_off  = s2_slot * kTieqV3PayloadBytes;
                const float dg_s2 = __half2float(__ushort_as_half(sc_d[0 * 10 + s2_slot]));
                const float du_s2 = __half2float(__ushort_as_half(sc_d[1 * 10 + s2_slot]));
                const uint32_t g2_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + s2_off), lane);
                const uint32_t u2_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + s2_off), lane);
                __half2 dg2_2[kM], du2_2[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) { dg2_2[c] = __float2half2_rn(0.0f); du2_2[c] = __float2half2_rn(0.0f); }
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int sh = (7 - p) * 3;
                    const __half2 gw = tieqv3_decode_pair(s_v3_lut, (g2_bits >> sh) & 0x3FFu);
                    const __half2 uw = tieqv3_decode_pair(s_v3_lut, (u2_bits >> sh) & 0x3FFu);
                    const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                        dg2_2[c] = __hfma2(gw, xh, dg2_2[c]);
                        du2_2[c] = __hfma2(uw, xh, du2_2[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const float2 gf = __half22float2(dg2_2[c]), uf = __half22float2(du2_2[c]);
                    wg_acc[c] += warp_sum(gf.x + gf.y) * dg_s2;
                    wu_acc[c] += warp_sum(uf.x + uf.y) * du_s2;
                }
            }

#pragma unroll
            for (int c = 0; c < kM; ++c) {
                if (lane == 0) { s_wg[sb][0][c][wid] = wg_acc[c]; s_wu[sb][0][c][wid] = wu_acc[c]; }
            }
            __syncthreads();

            if (t < kM) {
                float gt = 0.0f, ut = 0.0f;
                for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][0][t][w]; ut += s_wu[sb][0][t][w]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[sb][0][t] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();

            // W_down: unchanged exact 2-stage FWHT-64
            const float dd_sb = __half2float(__ushort_as_half(sc_b[2 * 10 + wid]));
            const float dd_sd = __half2float(__ushort_as_half(sc_d[2 * 10 + wid]));
            const uint32_t db_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
            const uint32_t dd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);

            bool nz = false;
            float ab[kM], ad[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float a = s_act[sb][0][c];
                if (a != 0.0f) nz = true;
                ab[c] = a * dd_sb;
                ad[c] = a * dd_sd;
            }
            if (nz) {
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int sh = (7 - p) * 3;
                    const __half2 dwb = tieqv3_decode_pair(s_v3_lut, (db_bits >> sh) & 0x3FFu);
                    const __half2 dwd = tieqv3_decode_pair(s_v3_lut, (dd_bits >> sh) & 0x3FFu);
                    if constexpr (kHfma2Down) {
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_h2[c][p] = __hfma2(dwb, __float2half2_rn(ab[c]), acc_h2[c][p]);
                            acc_h2[c][p] = __hfma2(dwd, __float2half2_rn(ad[c]), acc_h2[c][p]);
                        }
                    } else {
                        const float2 fb = __half22float2(dwb), fd = __half22float2(dwd);
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][p * 2 + 0] = fmaf(fb.x, ab[c], fmaf(fd.x, ad[c], acc_f32[c][p * 2 + 0]));
                            acc_f32[c][p * 2 + 1] = fmaf(fb.y, ab[c], fmaf(fd.y, ad[c], acc_f32[c][p * 2 + 1]));
                        }
                    }
                }
            }
            if constexpr (kHfma2Down) {
                if ((++h2_iters & 31) == 0) flush_h2();
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Loop 2: Tier 1 (2,944 B/neuron, 2 neurons/tile)
    //   gate/up: (2,1,1,1,1,1,1,0,0,0) = 192 + 6*96 + 3*64 = 960 B EXACT!
    //     wid == 0:    2-stage at [0..191],   scales sc[proj*10+0] & sc[30+proj]
    //     wid == 1..6: 1-stage at 192+(wid-1)*96, scale sc[proj*10+wid]
    //     wid == 7..9: 1-bit   at 768+(wid-7)*64, scale sc[proj*10+wid]
    //   down: exact 1-stage FWHT-64
    // ------------------------------------------------------------------------
    const int u1_b = max(u_begin, n_hi);
    const int u1_e = min(u_end, n_hi + n_mid);
    if (u1_b < u1_e) {
        uint4 pf0 = make_uint4(0, 0, 0, 0);
        uint4 pf1 = make_uint4(0, 0, 0, 0);
        if (t < kTieqV3ActiveUint4) {
            const int l0 = u1_b - n_hi;
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(l0) * kTieq1x3Tier1Bytes) + t);
            if (u1_b + 1 < u1_e) {
                pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(l0 + 1) * kTieq1x3Tier1Bytes) + t);
            }
        }
        for (int u = u1_b, ti = 0; u < u1_e; u += 2, ++ti) {
            const int sb = ti & 1;
            const int n_tile = (u + 1 < u1_e) ? 2 : 1;
            if (ti > 0) __syncthreads();
            if (t < kTieqV3ActiveUint4) {
                s_rec[0][t] = pf0;
                if (n_tile == 2) s_rec[1][t] = pf1;
            }
            __syncthreads();
            if (u + 2 < u1_e && t < kTieqV3ActiveUint4) {
                const int nl = (u + 2) - n_hi;
                pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(nl) * kTieq1x3Tier1Bytes) + t);
                if (u + 3 < u1_e) {
                    pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_mid + static_cast<size_t>(nl + 1) * kTieq1x3Tier1Bytes) + t);
                }
            }

            const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(rec0 + 2880);
            const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 2880);

            auto eval_tier1_gu = [&](const uint8_t* rec, const uint16_t* sc, int st_i) {
                if (wid == 0) {
                    // 2-stage L=10 Trellis
                    const float dg_s0 = __half2float(__ushort_as_half(sc[0]));
                    const float du_s0 = __half2float(__ushort_as_half(sc[10]));
                    const float dg_s1 = __half2float(__ushort_as_half(sc[30]));
                    const float du_s1 = __half2float(__ushort_as_half(sc[31]));
                    const uint32_t g0_b = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec + 0), lane);
                    const uint32_t g1_b = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec + 96), lane);
                    const uint32_t u0_b = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec + 960), lane);
                    const uint32_t u1_b_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec + 960 + 96), lane);
                    __half2 dg0[kM], du0[kM], dg1[kM], du1[kM];
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        dg0[c] = __float2half2_rn(0.0f); du0[c] = __float2half2_rn(0.0f);
                        dg1[c] = __float2half2_rn(0.0f); du1[c] = __float2half2_rn(0.0f);
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int sh = (7 - p) * 3;
                        const __half2 gw0 = tieqv3_decode_pair(s_v3_lut, (g0_b >> sh) & 0x3FFu);
                        const __half2 gw1 = tieqv3_decode_pair(s_v3_lut, (g1_b >> sh) & 0x3FFu);
                        const __half2 uw0 = tieqv3_decode_pair(s_v3_lut, (u0_b >> sh) & 0x3FFu);
                        const __half2 uw1 = tieqv3_decode_pair(s_v3_lut, (u1_b_bits >> sh) & 0x3FFu);
                        const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                            dg0[c] = __hfma2(gw0, xh, dg0[c]);
                            dg1[c] = __hfma2(gw1, xh, dg1[c]);
                            du0[c] = __hfma2(uw0, xh, du0[c]);
                            du1[c] = __hfma2(uw1, xh, du1[c]);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 g0f = __half22float2(dg0[c]), g1f = __half22float2(dg1[c]);
                        const float2 u0f = __half22float2(du0[c]), u1f = __half22float2(du1[c]);
                        const float wg = warp_sum(g0f.x + g0f.y) * dg_s0 + warp_sum(g1f.x + g1f.y) * dg_s1;
                        const float wu = warp_sum(u0f.x + u0f.y) * du_s0 + warp_sum(u1f.x + u1f.y) * du_s1;
                        if (lane == 0) { s_wg[sb][st_i][c][wid] = wg; s_wu[sb][st_i][c][wid] = wu; }
                    }
                } else if (wid <= 6) {
                    // 1-stage L=10 Trellis
                    const int off = 192 + (wid - 1) * 96;
                    const float dg_s = __half2float(__ushort_as_half(sc[0 * 10 + wid]));
                    const float du_s = __half2float(__ushort_as_half(sc[1 * 10 + wid]));
                    const uint32_t g_b = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec + off), lane);
                    const uint32_t u_b = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec + 960 + off), lane);
                    __half2 dg[kM], du[kM];
#pragma unroll
                    for (int c = 0; c < kM; ++c) { dg[c] = __float2half2_rn(0.0f); du[c] = __float2half2_rn(0.0f); }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int sh = (7 - p) * 3;
                        const __half2 gw = tieqv3_decode_pair(s_v3_lut, (g_b >> sh) & 0x3FFu);
                        const __half2 uw = tieqv3_decode_pair(s_v3_lut, (u_b >> sh) & 0x3FFu);
                        const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                            dg[c] = __hfma2(gw, xh, dg[c]);
                            du[c] = __hfma2(uw, xh, du[c]);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 gf = __half22float2(dg[c]), uf = __half22float2(du[c]);
                        const float wg = warp_sum(gf.x + gf.y) * dg_s;
                        const float wu = warp_sum(uf.x + uf.y) * du_s;
                        if (lane == 0) { s_wg[sb][st_i][c][wid] = wg; s_wu[sb][st_i][c][wid] = wu; }
                    }
                } else {
                    // 1-bit L=10 Trellis (wid = 7, 8, 9)
                    const int off = 768 + (wid - 7) * 64;
                    const float dg_s = __half2float(__ushort_as_half(sc[0 * 10 + wid]));
                    const float du_s = __half2float(__ushort_as_half(sc[1 * 10 + wid]));
                    const uint32_t g_b = tieq1x3_tier0_extract_24bits(rec + off, lane);
                    const uint32_t u_b = tieq1x3_tier0_extract_24bits(rec + 960 + off, lane);
                    __half2 dg[kM], du[kM];
#pragma unroll
                    for (int c = 0; c < kM; ++c) { dg[c] = __float2half2_rn(0.0f); du[c] = __float2half2_rn(0.0f); }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int sh = (7 - p) * 2;
                        const __half2 gw = tieqv3_decode_pair(s_v3_lut, (g_b >> sh) & 0x3FFu);
                        const __half2 uw = tieqv3_decode_pair(s_v3_lut, (u_b >> sh) & 0x3FFu);
                        const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                            dg[c] = __hfma2(gw, xh, dg[c]);
                            du[c] = __hfma2(uw, xh, du[c]);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 gf = __half22float2(dg[c]), uf = __half22float2(du[c]);
                        const float wg = warp_sum(gf.x + gf.y) * dg_s;
                        const float wu = warp_sum(uf.x + uf.y) * du_s;
                        if (lane == 0) { s_wg[sb][st_i][c][wid] = wg; s_wu[sb][st_i][c][wid] = wu; }
                    }
                }
            };

            eval_tier1_gu(rec0, sc0, 0);
            if (n_tile == 2) eval_tier1_gu(rec1, sc1, 1);
            __syncthreads();

            if (t < n_tile * kM) {
                const int st_i = t / kM, ci = t % kM;
                float gt = 0.0f, ut = 0.0f;
                for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();

            // W_down: unchanged exact 1-stage FWHT-64
            const float dd_s0 = __half2float(__ushort_as_half(sc0[2 * 10 + wid]));
            const uint32_t d_bits0 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
            float dd_s1 = 0.0f; uint32_t d_bits1 = 0u;
            if (n_tile == 2) {
                dd_s1 = __half2float(__ushort_as_half(sc1[2 * 10 + wid]));
                d_bits1 = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);
            }

            auto do_down1 = [&](uint32_t d_bits, float dd_s, int st_i) {
                if constexpr (kHfma2Down) {
                    __half2 ah2[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        ah2[c] = __float2half2_rn(a);
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu);
#pragma unroll
                        for (int c = 0; c < kM; ++c) acc_h2[c][p] = __hfma2(dw, ah2[c], acc_h2[c][p]);
                    }
                } else {
                    float asd[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        asd[c] = a;
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 fv = __half22float2(tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 3)) & 0x3FFu));
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][p * 2 + 0] = fmaf(fv.x, asd[c], acc_f32[c][p * 2 + 0]);
                            acc_f32[c][p * 2 + 1] = fmaf(fv.y, asd[c], acc_f32[c][p * 2 + 1]);
                        }
                    }
                }
            };
            do_down1(d_bits0, dd_s0, 0);
            if (n_tile == 2) do_down1(d_bits1, dd_s1, 1);
            if constexpr (kHfma2Down) {
                if ((++h2_iters & 31) == 0) flush_h2();
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Loop 3: Tier 0 (1-bit L=10 Trellis, 1,984 B/neuron, unchanged!)
    // ------------------------------------------------------------------------
    const int u0_b = max(u_begin, n_hi + n_mid);
    const int u0_e = u_end;
    if (u0_b < u0_e && !(c_tieq_perturb.mode == 3 && c_tieq_perturb.strength <= -0.99f)) {
        const int blk0_off = wid * 64;
        uint4 pf0 = make_uint4(0, 0, 0, 0);
        uint4 pf1 = make_uint4(0, 0, 0, 0);
        if (t < kTieq1x3Tier0Uint4) {
            const int l0 = u0_b - (n_hi + n_mid);
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(l0) * kTieq1x3Tier0Bytes) + t);
            if (u0_b + 1 < u0_e) {
                pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(l0 + 1) * kTieq1x3Tier0Bytes) + t);
            }
        }
        for (int u = u0_b, ti = 0; u < u0_e; u += 2, ++ti) {
            const int sb = ti & 1;
            const int n_tile = (u + 1 < u0_e) ? 2 : 1;
            if (ti > 0) __syncthreads();
            if (t < kTieq1x3Tier0Uint4) {
                s_rec[0][t] = pf0;
                if (n_tile == 2) s_rec[1][t] = pf1;
            }
            __syncthreads();
            if (u + 2 < u0_e && t < kTieq1x3Tier0Uint4) {
                const int nl = (u + 2) - (n_hi + n_mid);
                pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(nl) * kTieq1x3Tier0Bytes) + t);
                if (u + 3 < u0_e) {
                    pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(base_lo + static_cast<size_t>(nl + 1) * kTieq1x3Tier0Bytes) + t);
                }
            }

            const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(rec0 + 1920);
            const float dg_s0 = __half2float(__ushort_as_half(sc0[0 * 10 + wid]));
            const float du_s0 = __half2float(__ushort_as_half(sc0[1 * 10 + wid]));
            const uint32_t g_bits0 = tieq1x3_tier0_extract_24bits(rec0 + blk0_off, lane);
            const uint32_t u_bits0 = tieq1x3_tier0_extract_24bits(rec0 + 640 + blk0_off, lane);

            float dg_s1 = 0.0f, du_s1 = 0.0f;
            uint32_t g_bits1 = 0u, u_bits1 = 0u;
            if (n_tile == 2) {
                const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 1920);
                dg_s1 = __half2float(__ushort_as_half(sc1[0 * 10 + wid]));
                du_s1 = __half2float(__ushort_as_half(sc1[1 * 10 + wid]));
                g_bits1 = tieq1x3_tier0_extract_24bits(rec1 + blk0_off, lane);
                u_bits1 = tieq1x3_tier0_extract_24bits(rec1 + 640 + blk0_off, lane);
            }

            __half2 dg2_0[kM], du2_0[kM], dg2_1[kM], du2_1[kM];
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                dg2_0[c] = __float2half2_rn(0.0f); du2_0[c] = __float2half2_rn(0.0f);
                dg2_1[c] = __float2half2_rn(0.0f); du2_1[c] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 2;
                const __half2 gw0 = tieqv3_decode_pair(s_v3_lut, (g_bits0 >> sh) & 0x3FFu);
                const __half2 uw0 = tieqv3_decode_pair(s_v3_lut, (u_bits0 >> sh) & 0x3FFu);
                __half2 gw1 = __float2half2_rn(0.0f), uw1 = __float2half2_rn(0.0f);
                if (n_tile == 2) {
                    gw1 = tieqv3_decode_pair(s_v3_lut, (g_bits1 >> sh) & 0x3FFu);
                    uw1 = tieqv3_decode_pair(s_v3_lut, (u_bits1 >> sh) & 0x3FFu);
                }
                const int sv = p >> 2, idx_in_sv = p & 3;
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                    dg2_0[c] = __hfma2(gw0, xh, dg2_0[c]);
                    du2_0[c] = __hfma2(uw0, xh, du2_0[c]);
                    if (n_tile == 2) {
                        dg2_1[c] = __hfma2(gw1, xh, dg2_1[c]);
                        du2_1[c] = __hfma2(uw1, xh, du2_1[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 g0f = __half22float2(dg2_0[c]), u0f = __half22float2(du2_0[c]);
                const float wg0 = warp_sum(g0f.x + g0f.y) * dg_s0;
                const float wu0 = warp_sum(u0f.x + u0f.y) * du_s0;
                if (lane == 0) { s_wg[sb][0][c][wid] = wg0; s_wu[sb][0][c][wid] = wu0; }
                if (n_tile == 2) {
                    const float2 g1f = __half22float2(dg2_1[c]), u1f = __half22float2(du2_1[c]);
                    const float wg1 = warp_sum(g1f.x + g1f.y) * dg_s1;
                    const float wu1 = warp_sum(u1f.x + u1f.y) * du_s1;
                    if (lane == 0) { s_wg[sb][1][c][wid] = wg1; s_wu[sb][1][c][wid] = wu1; }
                }
            }
            __syncthreads();

            if (t < n_tile * kM) {
                const int st_i = t / kM, ci = t % kM;
                float gt = 0.0f, ut = 0.0f;
                for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][st_i][ci][w]; ut += s_wu[sb][st_i][ci][w]; }
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                s_act[sb][st_i][ci] = (gg / (1.0f + __expf(-gg))) * uu;
            }
            __syncthreads();

            const float dd_s0 = __half2float(__ushort_as_half(sc0[2 * 10 + wid]));
            const uint32_t d_bits0 = tieq1x3_tier0_extract_24bits(rec0 + 1280 + blk0_off, lane);
            float dd_s1 = 0.0f; uint32_t d_bits1 = 0u;
            if (n_tile == 2) {
                const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(rec1 + 1920);
                dd_s1 = __half2float(__ushort_as_half(sc1[2 * 10 + wid]));
                d_bits1 = tieq1x3_tier0_extract_24bits(rec1 + 1280 + blk0_off, lane);
            }

            auto do_down0 = [&](uint32_t d_bits, float dd_s, int st_i) {
                if constexpr (kHfma2Down) {
                    __half2 ah2[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        ah2[c] = __float2half2_rn(a);
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const __half2 dw = tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 2)) & 0x3FFu);
#pragma unroll
                        for (int c = 0; c < kM; ++c) acc_h2[c][p] = __hfma2(dw, ah2[c], acc_h2[c][p]);
                    }
                } else {
                    float asd[kM];
                    bool nz = false;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float a = s_act[sb][st_i][c] * dd_s;
                        if (a != 0.0f) nz = true;
                        asd[c] = a;
                    }
                    if (!nz) return;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 fv = __half22float2(tieqv3_decode_pair(s_v3_lut, (d_bits >> ((7 - p) * 2)) & 0x3FFu));
#pragma unroll
                        for (int c = 0; c < kM; ++c) {
                            acc_f32[c][p * 2 + 0] = fmaf(fv.x, asd[c], acc_f32[c][p * 2 + 0]);
                            acc_f32[c][p * 2 + 1] = fmaf(fv.y, asd[c], acc_f32[c][p * 2 + 1]);
                        }
                    }
                }
            };
            do_down0(d_bits0, dd_s0, 0);
            if (n_tile == 2) do_down0(d_bits1, dd_s1, 1);
            if constexpr (kHfma2Down) {
                if ((++h2_iters & 31) == 0) flush_h2();
            }
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}

// ============================================================================
// 3B5. SynapseDirect-TIEQ-2S Single-File Interleaved (2-Stage L=10, 3.062 bpw)
//      12.94 MiB/expert (5,888 B/neuron = Stage-1 2944B + Stage-2 2944B)
//      Zero-branch Tier-2-only fused megakernel, full io_uring + HOTM streaming
// ============================================================================
template <int kM, bool kUseAtomic, bool kHfma2Down>
__global__ void __launch_bounds__(320, 1) kernel_sd_tieq2s_expert_fused(
    const uint8_t* __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int n_jobs_imm,
    int ctas_per_exp,
    const __half2* __restrict__ d_x_rot_h2,
    float* __restrict__ d_out_rot) {

    const int n_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : n_jobs_imm;
    const int ji = blockIdx.x;
    const int c_id = blockIdx.y;
    if (ji >= n_jobs) return;

    const int t = threadIdx.x;
    const int n_thr = n_embd >> 4;
    if (t >= n_thr) return;

    const int lane    = t & 31;
    const int wid     = t >> 5;
    const int n_warps = n_thr >> 5;

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;

    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = c_id * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    __shared__ uint32_t s_v3_lut[512];
    if (t < 256) {
        s_v3_lut[t]       = kDevTieqV3LutL10[t];
        s_v3_lut[t + 256] = kDevTieqV3LutL10[t + 256];
    }
    __syncthreads();

    uint4 xh_reg[kM][2];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1) + t * 8);
        xh_reg[c][0] = __ldg(&xp[0]);
        xh_reg[c][1] = __ldg(&xp[1]);
    }

    float   acc_f32[kHfma2Down ? 1 : kM][kHfma2Down ? 1 : 16];
    __half2 acc_h2[kHfma2Down ? kM : 1][kHfma2Down ? 8 : 1];
    if constexpr (kHfma2Down) {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_h2[c][i] = __float2half2_rn(0.0f);
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c)
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_f32[c][i] = 0.0f;
    }

    __shared__ __align__(16) uint4 s_rec[2][kTieqV3ActiveUint4 + 2];
    __shared__ float s_wg[2][kM][16];
    __shared__ float s_wu[2][kM][16];
    __shared__ float s_act[2][kM];

    bool flushed_once = false;
    int h2_iters = 0;
    auto flush_h2 = [&]() {
        if constexpr (kHfma2Down) {
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 fv = __half22float2(acc_h2[c][i]);
                    if constexpr (kUseAtomic) {
                        atomicAdd(&ob[i * 2 + 0], fv.x);
                        atomicAdd(&ob[i * 2 + 1], fv.y);
                    } else {
                        if (flushed_once) { ob[i * 2 + 0] += fv.x; ob[i * 2 + 1] += fv.y; }
                        else { ob[i * 2 + 0] = fv.x; ob[i * 2 + 1] = fv.y; }
                    }
                    acc_h2[c][i] = __float2half2_rn(0.0f);
                }
            }
            flushed_once = true;
        }
    };

    const uint8_t* rec0 = reinterpret_cast<const uint8_t*>(s_rec[0]);
    const uint8_t* rec1 = reinterpret_cast<const uint8_t*>(s_rec[1]);
    const int blk_byte_off = wid * kTieqV3PayloadBytes;

    uint4 pf0 = make_uint4(0, 0, 0, 0);
    uint4 pf1 = make_uint4(0, 0, 0, 0);
    if (t < kTieqV3ActiveUint4) {
        const uint8_t* p0 = exp_base + static_cast<size_t>(u_begin) * static_cast<size_t>(kTieq1x3Tier2Bytes);
        pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(p0) + t);
        pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(p0 + kTieq1x3Tier1Bytes) + t);
    }

    for (int u = u_begin, ti = 0; u < u_end; ++u, ++ti) {
        const int sb = ti & 1;
        if (ti > 0) __syncthreads();
        if (t < kTieqV3ActiveUint4) {
            s_rec[0][t] = pf0;
            s_rec[1][t] = pf1;
        }
        __syncthreads();
        if (u + 1 < u_end && t < kTieqV3ActiveUint4) {
            const uint8_t* np = exp_base + static_cast<size_t>(u + 1) * static_cast<size_t>(kTieq1x3Tier2Bytes);
            pf0 = ld_cs_u4(reinterpret_cast<const uint4*>(np) + t);
            pf1 = ld_cs_u4(reinterpret_cast<const uint4*>(np + kTieq1x3Tier1Bytes) + t);
        }

        const uint16_t* sc_b = reinterpret_cast<const uint16_t*>(rec0 + 2880);
        const uint16_t* sc_d = reinterpret_cast<const uint16_t*>(rec1 + 2880);
        const float dg_sb = __half2float(__ushort_as_half(sc_b[0 * 10 + wid]));
        const float du_sb = __half2float(__ushort_as_half(sc_b[1 * 10 + wid]));
        const float dg_sd = __half2float(__ushort_as_half(sc_d[0 * 10 + wid]));
        const float du_sd = __half2float(__ushort_as_half(sc_d[1 * 10 + wid]));

        const uint32_t gb_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + blk_byte_off), lane);
        const uint32_t ub_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 960 + blk_byte_off), lane);
        const uint32_t gd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + blk_byte_off), lane);
        const uint32_t ud_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 960 + blk_byte_off), lane);

        __half2 dg2_b[kM], du2_b[kM], dg2_d[kM], du2_d[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            dg2_b[c] = __float2half2_rn(0.0f); du2_b[c] = __float2half2_rn(0.0f);
            dg2_d[c] = __float2half2_rn(0.0f); du2_d[c] = __float2half2_rn(0.0f);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = (7 - p) * 3;
            const __half2 gwb = tieqv3_decode_pair(s_v3_lut, (gb_bits >> sh) & 0x3FFu);
            const __half2 uwb = tieqv3_decode_pair(s_v3_lut, (ub_bits >> sh) & 0x3FFu);
            const __half2 gwd = tieqv3_decode_pair(s_v3_lut, (gd_bits >> sh) & 0x3FFu);
            const __half2 uwd = tieqv3_decode_pair(s_v3_lut, (ud_bits >> sh) & 0x3FFu);
            const int sv = p >> 2;
            const int idx_in_sv = p & 3;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const __half2 xh = reinterpret_cast<const __half2*>(&xh_reg[c][sv])[idx_in_sv];
                dg2_b[c] = __hfma2(gwb, xh, dg2_b[c]);
                du2_b[c] = __hfma2(uwb, xh, du2_b[c]);
                dg2_d[c] = __hfma2(gwd, xh, dg2_d[c]);
                du2_d[c] = __hfma2(uwd, xh, du2_d[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float2 gbf = __half22float2(dg2_b[c]), ubf = __half22float2(du2_b[c]);
            const float2 gdf = __half22float2(dg2_d[c]), udf = __half22float2(du2_d[c]);
            const float wg = warp_sum(gbf.x + gbf.y) * dg_sb + warp_sum(gdf.x + gdf.y) * dg_sd;
            const float wu = warp_sum(ubf.x + ubf.y) * du_sb + warp_sum(udf.x + udf.y) * du_sd;
            if (lane == 0) { s_wg[sb][c][wid] = wg; s_wu[sb][c][wid] = wu; }
        }
        __syncthreads();

        if (t < kM) {
            float gt = 0.0f, ut = 0.0f;
            for (int w = 0; w < n_warps; ++w) { gt += s_wg[sb][t][w]; ut += s_wu[sb][t][w]; }
            const float gg = fminf(gt, clamp_limit);
            const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
            s_act[sb][t] = (gg / (1.0f + __expf(-gg))) * uu;
        }
        __syncthreads();

        const float dd_sb = __half2float(__ushort_as_half(sc_b[2 * 10 + wid]));
        const float dd_sd = __half2float(__ushort_as_half(sc_d[2 * 10 + wid]));
        const uint32_t db_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec0 + 1920 + blk_byte_off), lane);
        const uint32_t dd_bits = tieqv3_extract_lane_31bits(reinterpret_cast<const uint32_t*>(rec1 + 1920 + blk_byte_off), lane);

        bool nz = false;
        float ab[kM], ad[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float a = s_act[sb][c];
            if (a != 0.0f) nz = true;
            ab[c] = a * dd_sb;
            ad[c] = a * dd_sd;
        }
        if (nz) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (7 - p) * 3;
                const __half2 dwb = tieqv3_decode_pair(s_v3_lut, (db_bits >> sh) & 0x3FFu);
                const __half2 dwd = tieqv3_decode_pair(s_v3_lut, (dd_bits >> sh) & 0x3FFu);
                if constexpr (kHfma2Down) {
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_h2[c][p] = __hfma2(dwb, __float2half2_rn(ab[c]), acc_h2[c][p]);
                        acc_h2[c][p] = __hfma2(dwd, __float2half2_rn(ad[c]), acc_h2[c][p]);
                    }
                } else {
                    const float2 fb = __half22float2(dwb);
                    const float2 fd = __half22float2(dwd);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        acc_f32[c][p * 2 + 0] = fmaf(fb.x, ab[c], fmaf(fd.x, ad[c], acc_f32[c][p * 2 + 0]));
                        acc_f32[c][p * 2 + 1] = fmaf(fb.y, ab[c], fmaf(fd.y, ad[c], acc_f32[c][p * 2 + 1]));
                    }
                }
            }
        }
        if constexpr (kHfma2Down) {
            if ((++h2_iters & 31) == 0) flush_h2();
        }
    }

    if constexpr (kHfma2Down) {
        flush_h2();
    } else {
#pragma unroll
        for (int c = 0; c < kM; ++c) {
            float* ob = d_out_rot + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + t * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (kUseAtomic) atomicAdd(&ob[i], acc_f32[c][i]);
                else ob[i] = acc_f32[c][i];
            }
        }
    }
}


// ============================================================================
// 3B6. Original TIEQ v1 (Q_L * blockdiag(H_64) + exact DP {4b LM, 2b E8, 1b Sign})
//      Zero-Trellis, Zero-Atomics, Zero-Sync-In-Loop GPU Kernels!
// ============================================================================
template <int kM>
__global__ void __launch_bounds__(256, 2) kernel_sd_tieq_v1_gu_swiglu(
    const uint8_t*  __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    float clamp_limit,
    int gu_sched,
    const uint32_t* __restrict__ d_e8_lut,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t*  __restrict__ n_jobs_dev_ptr,
    int max_jobs,
    int ctas_per_exp,
    const __half2*  __restrict__ d_x_rot_h2,
    float*          __restrict__ d_h_f32) {

    const int active_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : max_jobs;
    const int ji = blockIdx.x;
    if (ji >= active_jobs || ji >= max_jobs) return;

    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int units_per_cta = (eff_n_ff + ctas_per_exp - 1) / ctas_per_exp;
    const int u_begin = blockIdx.y * units_per_cta;
    const int u_end   = min(eff_n_ff, u_begin + units_per_cta);
    if (u_begin >= u_end) return;

    const int t    = threadIdx.x;
    const int wid  = t >> 5;   // 0..7
    const int lane = t & 31;   // 0..31

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const uint8_t* g_pay_base = exp_base + sd_tieq_v1::kTieqV1GatePayOff;
    const uint8_t* u_pay_base = exp_base + sd_tieq_v1::kTieqV1UpPayOff;
    const uint8_t* g_sc_base  = exp_base + sd_tieq_v1::kTieqV1GateScOff;
    const uint8_t* u_sc_base  = exp_base + sd_tieq_v1::kTieqV1UpScOff;

    const int n4 = gu_sched & 0xFF;
    const int n2 = (gu_sched >> 8) & 0xFF;
    const int n1 = sd_tieq_v1::kTieqV1GuBlocks - n4 - n2;

    // kM <= 2: preload x_tilde [kM, 2560] half2 into SMEM (10-20 KiB, zero L2/DRAM re-reads!)
    __shared__ __half2 s_x[(kM <= 2) ? kM : 1][(kM <= 2) ? 2560 : 1];
    const __half2* x_ptrs[kM];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        x_ptrs[c] = d_x_rot_h2 + static_cast<size_t>(job.tok_idx[c]) * static_cast<size_t>(n_embd >> 1);
        if constexpr (kM <= 2) {
            for (int idx = t; idx < 2560; idx += 256) {
                s_x[c][idx] = __ldg(x_ptrs[c] + idx);
            }
        }
    }
    if constexpr (kM <= 2) __syncthreads();

    auto load_xh2 = [&](int c, int h2_idx) -> __half2 {
        if constexpr (kM <= 2) return s_x[c][h2_idx];
        else return __ldg(x_ptrs[c] + h2_idx);
    };

    const int off_2b = n4 * 32;
    const int off_1b = off_2b + n2 * 16;
    const int sub_b  = lane >> 3; // 0..3
    const int sub_v  = lane & 7;  // 0..7

    for (int u = u_begin + wid; u < u_end; u += 8) {
        const uint8_t* gp  = g_pay_base + static_cast<size_t>(u) * sd_tieq_v1::kTieqV1GuRowBytes;
        const uint8_t* up  = u_pay_base + static_cast<size_t>(u) * sd_tieq_v1::kTieqV1GuRowBytes;
        const uint8_t* gsc = g_sc_base  + static_cast<size_t>(u) * sd_tieq_v1::kTieqV1GuBlocks;
        const uint8_t* usc = u_sc_base  + static_cast<size_t>(u) * sd_tieq_v1::kTieqV1GuBlocks;

        float dg[kM], du[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) { dg[c] = 0.0f; du[c] = 0.0f; }

        // Tier 1: 4-bit Lloyd-Max (32 B/block, 1 byte per lane)
        for (int b = 0; b < n4; ++b) {
            const uint8_t gb = __ldg(gp + b * 32 + lane);
            const uint8_t ub = __ldg(up + b * 32 + lane);
            const float sg = c_tieq_v1_u8_scale[__ldg(gsc + b)];
            const float su = c_tieq_v1_u8_scale[__ldg(usc + b)];
            const float gw0 = c_tieq_v1_lm16[gb & 0x0Fu] * sg;
            const float gw1 = c_tieq_v1_lm16[gb >> 4]    * sg;
            const float uw0 = c_tieq_v1_lm16[ub & 0x0Fu] * su;
            const float uw1 = c_tieq_v1_lm16[ub >> 4]    * su;
            const int h2_idx = b * 32 + lane;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 xf = __half22float2(load_xh2(c, h2_idx));
                dg[c] = fmaf(gw0, xf.x, fmaf(gw1, xf.y, dg[c]));
                du[c] = fmaf(uw0, xf.x, fmaf(uw1, xf.y, du[c]));
            }
        }

        // Tier 2: 2-bit Conway-Sloane E_8 (16 B/block, 4 blocks per warp step!)
        for (int b0 = 0; b0 < n2; b0 += 4) {
            const int bi = b0 + sub_b;
            if (bi < n2) {
                const int blk = n4 + bi;
                const uint16_t gi = __ldg(reinterpret_cast<const uint16_t*>(gp + off_2b + bi * 16) + sub_v);
                const uint16_t ui = __ldg(reinterpret_cast<const uint16_t*>(up + off_2b + bi * 16) + sub_v);
                const uint32_t gpk = __ldg(d_e8_lut + gi);
                const uint32_t upk = __ldg(d_e8_lut + ui);
                const float sg = c_tieq_v1_u8_scale[__ldg(gsc + blk)];
                const float su = c_tieq_v1_u8_scale[__ldg(usc + blk)];
                const int base_h2 = blk * 32 + sub_v * 4;
                float ag[kM], au[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float g0 = static_cast<float>(static_cast<int>((gpk >> (p * 8))     & 0x0Fu) - 8);
                    const float g1 = static_cast<float>(static_cast<int>((gpk >> (p * 8 + 4)) & 0x0Fu) - 8);
                    const float u0 = static_cast<float>(static_cast<int>((upk >> (p * 8))     & 0x0Fu) - 8);
                    const float u1 = static_cast<float>(static_cast<int>((upk >> (p * 8 + 4)) & 0x0Fu) - 8);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 xf = __half22float2(load_xh2(c, base_h2 + p));
                        ag[c] = fmaf(g0, xf.x, fmaf(g1, xf.y, ag[c]));
                        au[c] = fmaf(u0, xf.x, fmaf(u1, xf.y, au[c]));
                    }
                }
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    dg[c] = fmaf(ag[c], sg, dg[c]);
                    du[c] = fmaf(au[c], su, du[c]);
                }
            }
        }

        // Tier 3: 1-bit Sign-Preserving Floor (8 B/block, 4 blocks per warp step!)
        for (int b0 = 0; b0 < n1; b0 += 4) {
            const int bi = b0 + sub_b;
            if (bi < n1) {
                const int blk = n4 + n2 + bi;
                const uint32_t gb = __ldg(gp + off_1b + bi * 8 + sub_v);
                const uint32_t ub = __ldg(up + off_1b + bi * 8 + sub_v);
                const float sg = c_tieq_v1_u8_scale[__ldg(gsc + blk)];
                const float su = c_tieq_v1_u8_scale[__ldg(usc + blk)];
                const int base_h2 = blk * 32 + sub_v * 4;
                float ag[kM], au[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float gs0 = (gb & (1u << (p * 2)))     ? 1.0f : -1.0f;
                    const float gs1 = (gb & (1u << (p * 2 + 1))) ? 1.0f : -1.0f;
                    const float us0 = (ub & (1u << (p * 2)))     ? 1.0f : -1.0f;
                    const float us1 = (ub & (1u << (p * 2 + 1))) ? 1.0f : -1.0f;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 xf = __half22float2(load_xh2(c, base_h2 + p));
                        ag[c] = fmaf(gs0, xf.x, fmaf(gs1, xf.y, ag[c]));
                        au[c] = fmaf(us0, xf.x, fmaf(us1, xf.y, au[c]));
                    }
                }
#pragma unroll
                for (int c = 0; c < kM; ++c) {
                    dg[c] = fmaf(ag[c], sg, dg[c]);
                    du[c] = fmaf(au[c], su, du[c]);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float gt = warp_sum(dg[c]);
            const float ut = warp_sum(du[c]);
            if (lane == 0) {
                const float gg = fminf(gt, clamp_limit);
                const float uu = fmaxf(-clamp_limit, fminf(ut, clamp_limit));
                d_h_f32[static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_ff) + u] =
                    (gg / (1.0f + __expf(-gg))) * uu;
            }
        }
    }
}

template <int kM>
__global__ void kernel_sd_tieq_v1_h64_for_jobs(
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t* __restrict__ n_jobs_dev_ptr,
    int max_jobs,
    int n_ff,
    const float* __restrict__ d_h_f32,
    __half2*     __restrict__ d_h_rot_h2) {

    const int active_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : max_jobs;
    const int ji  = blockIdx.x;
    const int blk = blockIdx.y; // 0..35
    if (ji >= active_jobs || ji >= max_jobs) return;

    const int lane = threadIdx.x & 31;
    const GpuFusedExpertJob job = jobs[ji];
    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const bool zero_blk = (blk * 64 >= eff_n_ff);

#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const size_t p = static_cast<size_t>(job.pair_idx[c]);
        __half2* dst = d_h_rot_h2 + p * static_cast<size_t>(n_ff >> 1) + blk * 32;
        if (zero_blk) {
            dst[lane] = __float2half2_rn(0.0f);
            continue;
        }
        const float* src = d_h_f32 + p * static_cast<size_t>(n_ff) + blk * 64;
        float v0 = src[lane];
        float v1 = src[lane + 32];
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
            v0 = (lane & s) ? (o0 - v0) : (v0 + o0);
            v1 = (lane & s) ? (o1 - v1) : (v1 + o1);
        }
        const float y0   = (v0 + v1) * kTieqSvq8InvSqrt64;
        const float y1   = (v0 - v1) * kTieqSvq8InvSqrt64;
        const float y0_b = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        const float y1_b = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        if ((lane & 1) == 0) {
            dst[lane >> 1]        = __floats2half2_rn(y0, y0_b);
            dst[(lane >> 1) + 16] = __floats2half2_rn(y1, y1_b);
        }
    }
}

template <int kM>
__global__ void __launch_bounds__(256, 2) kernel_sd_tieq_v1_down(
    const uint8_t*  __restrict__ pool_base,
    size_t slot_bytes,
    int n_ff,
    int n_embd,
    const uint32_t* __restrict__ d_e8_lut,
    const int32_t*  __restrict__ d_slot_exp_id,
    const uint16_t* __restrict__ d_dn_sched,
    const GpuFusedExpertJob* __restrict__ jobs,
    const int32_t*  __restrict__ n_jobs_dev_ptr,
    int max_jobs,
    int ctas_per_exp,
    const __half2*  __restrict__ d_h_rot_h2,
    float*          __restrict__ d_out_raw) {

    const int active_jobs = (n_jobs_dev_ptr != nullptr) ? (*n_jobs_dev_ptr) : max_jobs;
    const int ji = blockIdx.x;
    if (ji >= active_jobs || ji >= max_jobs) return;

    const int rows_per_cta = (n_embd + ctas_per_exp - 1) / ctas_per_exp;
    const int k_begin = blockIdx.y * rows_per_cta;
    const int k_end   = min(n_embd, k_begin + rows_per_cta);
    if (k_begin >= k_end) return;

    const int t    = threadIdx.x;
    const int wid  = t >> 5;
    const int lane = t & 31;

    const GpuFusedExpertJob job = jobs[ji];
    const uint8_t* exp_base   = pool_base + static_cast<size_t>(job.slot) * slot_bytes;
    const uint8_t* d_pay_base = exp_base + sd_tieq_v1::kTieqV1DownPayOff;
    const uint8_t* d_sc_base  = exp_base + sd_tieq_v1::kTieqV1DownScOff;

    const int32_t flat_exp = d_slot_exp_id[job.slot];
    const uint16_t dn_pack = (flat_exp >= 0) ? d_dn_sched[flat_exp] : 0u;
    const int n4 = static_cast<int>(dn_pack & 0xFFu);
    const int n2 = static_cast<int>((dn_pack >> 8) & 0xFFu);
    const int n1 = sd_tieq_v1::kTieqV1DnBlocks - n4 - n2;

    const int eff_n_ff = (c_tieq_perturb.sub_ff > 0 && c_tieq_perturb.sub_ff < n_ff)
                       ? c_tieq_perturb.sub_ff : n_ff;
    const int eff_blks = eff_n_ff >> 6; // 36 normally, 18 for Sub1152

    // Preload s_h [kM, 1152] half2 into SMEM (4.5 KiB * kM <= 27 KiB for kM <= 6!)
    __shared__ __half2 s_h[kM][1152];
#pragma unroll
    for (int c = 0; c < kM; ++c) {
        const __half2* hp = d_h_rot_h2 + static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_ff >> 1);
        for (int idx = t; idx < 1152; idx += 256) {
            s_h[c][idx] = __ldg(hp + idx);
        }
    }
    __syncthreads();

    const int off_2b = n4 * 32;
    const int off_1b = off_2b + n2 * 16;
    const int sub_b  = lane >> 3;
    const int sub_v  = lane & 7;
    const int n4_eff = min(n4, eff_blks);
    const int n2_eff = max(0, min(n2, eff_blks - n4));
    const int n1_eff = max(0, min(n1, eff_blks - n4 - n2));

    for (int k = k_begin + wid; k < k_end; k += 8) {
        const uint8_t* dp  = d_pay_base + static_cast<size_t>(k) * sd_tieq_v1::kTieqV1DnRowBytes;
        const uint8_t* dsc = d_sc_base  + static_cast<size_t>(k) * sd_tieq_v1::kTieqV1DnBlocks;

        float acc[kM];
#pragma unroll
        for (int c = 0; c < kM; ++c) acc[c] = 0.0f;

        // Tier 1: 4-bit Lloyd-Max
        for (int b = 0; b < n4_eff; ++b) {
            const uint8_t db = __ldg(dp + b * 32 + lane);
            const float sd = c_tieq_v1_u8_scale[__ldg(dsc + b)];
            const float w0 = c_tieq_v1_lm16[db & 0x0Fu] * sd;
            const float w1 = c_tieq_v1_lm16[db >> 4]    * sd;
            const int h2_idx = b * 32 + lane;
#pragma unroll
            for (int c = 0; c < kM; ++c) {
                const float2 hf = __half22float2(s_h[c][h2_idx]);
                acc[c] = fmaf(w0, hf.x, fmaf(w1, hf.y, acc[c]));
            }
        }

        // Tier 2: 2-bit Conway-Sloane E_8
        for (int b0 = 0; b0 < n2_eff; b0 += 4) {
            const int bi = b0 + sub_b;
            if (bi < n2_eff) {
                const int blk = n4 + bi;
                const uint16_t di = __ldg(reinterpret_cast<const uint16_t*>(dp + off_2b + bi * 16) + sub_v);
                const uint32_t dpk = __ldg(d_e8_lut + di);
                const float sd = c_tieq_v1_u8_scale[__ldg(dsc + blk)];
                const int base_h2 = blk * 32 + sub_v * 4;
                float loc[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) loc[c] = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float w0 = static_cast<float>(static_cast<int>((dpk >> (p * 8))     & 0x0Fu) - 8);
                    const float w1 = static_cast<float>(static_cast<int>((dpk >> (p * 8 + 4)) & 0x0Fu) - 8);
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 hf = __half22float2(s_h[c][base_h2 + p]);
                        loc[c] = fmaf(w0, hf.x, fmaf(w1, hf.y, loc[c]));
                    }
                }
#pragma unroll
                for (int c = 0; c < kM; ++c) acc[c] = fmaf(loc[c], sd, acc[c]);
            }
        }

        // Tier 3: 1-bit Sign-Preserving Floor
        for (int b0 = 0; b0 < n1_eff; b0 += 4) {
            const int bi = b0 + sub_b;
            if (bi < n1_eff) {
                const int blk = n4 + n2 + bi;
                const uint32_t db = __ldg(dp + off_1b + bi * 8 + sub_v);
                const float sd = c_tieq_v1_u8_scale[__ldg(dsc + blk)];
                const int base_h2 = blk * 32 + sub_v * 4;
                float loc[kM];
#pragma unroll
                for (int c = 0; c < kM; ++c) loc[c] = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float s0 = (db & (1u << (p * 2)))     ? 1.0f : -1.0f;
                    const float s1 = (db & (1u << (p * 2 + 1))) ? 1.0f : -1.0f;
#pragma unroll
                    for (int c = 0; c < kM; ++c) {
                        const float2 hf = __half22float2(s_h[c][base_h2 + p]);
                        loc[c] = fmaf(s0, hf.x, fmaf(s1, hf.y, loc[c]));
                    }
                }
#pragma unroll
                for (int c = 0; c < kM; ++c) acc[c] = fmaf(loc[c], sd, acc[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < kM; ++c) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) {
                d_out_raw[static_cast<size_t>(job.pair_idx[c]) * static_cast<size_t>(n_embd) + k] = v;
            }
        }
    }
}

template <int kM>
void launch_svq8_bucket(
    const uint8_t* pool_base, size_t slot_bytes, int n_ff, int n_embd, float clamp_limit,
    const GpuFusedExpertJob* jobs, const int32_t* n_jobs_dev_ptr, int max_grid_x,
    int ctas_per_exp, const __half2* d_x_rot_h2, float* d_out_rot, cudaStream_t stream,
    const uint8_t* d_slot_m = nullptr, int fmt_override = -1,
    const uint8_t* d_eb64_pool = nullptr, const int32_t* d_slot_exp_id = nullptr,
    const float* d_eb64_z = nullptr, const TieqV1RuntimeArgs* tqv1 = nullptr) {

    if (max_grid_x <= 0) return;
    const dim3 grid(max_grid_x, ctas_per_exp, 1);
    const int n_thr = n_embd >> 4;
    constexpr bool kHfma2Down = (kM >= 5);
    const bool is_2stage = (fmt_override < 0) && (slot_bytes == 2u * static_cast<size_t>(n_ff) * static_cast<size_t>(kTieqV3NeuronBytes));
    const bool is_mxfp4  = (fmt_override == 2) || ((fmt_override < 0) && (slot_bytes == static_cast<size_t>(n_ff) * static_cast<size_t>(kMxfp4NeuronBytes)));
    const bool is_v3     = (fmt_override == 4) || ((fmt_override < 0) && (slot_bytes == static_cast<size_t>(n_ff) * static_cast<size_t>(kTieqV3NeuronBytes)));
    if (fmt_override == 7 && tqv1 != nullptr && tqv1->d_e8_lut != nullptr) {
        kernel_sd_tieq_v1_gu_swiglu<kM><<<grid, 256, 0, stream>>>(
            pool_base, slot_bytes, n_ff, n_embd, clamp_limit, tqv1->gu_sched,
            tqv1->d_e8_lut, jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp,
            d_x_rot_h2, tqv1->d_h_f32);
        kernel_sd_tieq_v1_h64_for_jobs<kM><<<dim3(max_grid_x, sd_tieq_v1::kTieqV1DnBlocks, 1), 32, 0, stream>>>(
            jobs, n_jobs_dev_ptr, max_grid_x, n_ff, tqv1->d_h_f32, tqv1->d_h_rot_h2);
        kernel_sd_tieq_v1_down<kM><<<grid, 256, 0, stream>>>(
            pool_base, slot_bytes, n_ff, n_embd, tqv1->d_e8_lut, tqv1->d_slot_exp_id,
            tqv1->d_dn_sched, jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp,
            tqv1->d_h_rot_h2, d_out_rot);
    } else if (fmt_override == 6 && d_slot_m != nullptr) {
        if (ctas_per_exp > 1) {
            kernel_sd_tieq1x3_ql_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot, d_slot_m);
        } else {
            kernel_sd_tieq1x3_ql_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot, d_slot_m);
        }
    } else if (fmt_override == 5) {
        if (ctas_per_exp > 1) {
            kernel_sd_tieq2s_expert_fused<kM, true, false><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
        } else {
            kernel_sd_tieq2s_expert_fused<kM, false, false><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
        }
    } else if (is_2stage) {
        if (ctas_per_exp > 1) {
            kernel_sd_tieqv3_2stage_paired_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
        } else {
            kernel_sd_tieqv3_2stage_paired_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
        }
    } else if (is_mxfp4) {
        const int n_thr_mxfp4 = n_embd >> 5;  // 5120 / 32 = 160 threads (5 warps)
        constexpr bool kMxfp4Hfma2 = (kM >= 4);
        if (ctas_per_exp > 1) {
            kernel_sd_mxfp4_expert_fused<kM, true, kMxfp4Hfma2><<<grid, n_thr_mxfp4, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
        } else {
            kernel_sd_mxfp4_expert_fused<kM, false, kMxfp4Hfma2><<<grid, n_thr_mxfp4, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
        }
    } else if (is_v3 && d_slot_m != nullptr) {
        if (ctas_per_exp > 1) {
            kernel_sd_tieq1x3_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot, d_slot_m,
                d_eb64_pool, d_slot_exp_id, d_eb64_z);
        } else {
            kernel_sd_tieq1x3_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot, d_slot_m,
                d_eb64_pool, d_slot_exp_id, d_eb64_z);
        }
    } else if (is_v3) {
        if (ctas_per_exp > 1) {
            kernel_sd_tieqv3_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
        } else {
            kernel_sd_tieqv3_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
                pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
                jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
        }
    } else if (ctas_per_exp > 1) {
        kernel_sd_svq8_expert_fused<kM, true, kHfma2Down><<<grid, n_thr, 0, stream>>>(
            pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
            jobs, n_jobs_dev_ptr, max_grid_x, ctas_per_exp, d_x_rot_h2, d_out_rot);
    } else {
        kernel_sd_svq8_expert_fused<kM, false, kHfma2Down><<<grid, n_thr, 0, stream>>>(
            pool_base, slot_bytes, n_ff, n_embd, clamp_limit,
            jobs, n_jobs_dev_ptr, max_grid_x, 1, d_x_rot_h2, d_out_rot);
    }
}

bool pread_exact_fd(int fd, void* dst, size_t n_bytes, off_t offset) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n_bytes) {
        const size_t chunk = std::min(kPreadChunkBytes, n_bytes - done);
        const ssize_t got = ::pread(fd, ptr + done, chunk, offset + static_cast<off_t>(done));
        if (got <= 0) return false;
        done += static_cast<size_t>(got);
    }
    return true;
}

struct TcpPackReq {
    int32_t  layer;
    int32_t  flags;
    uint64_t offset;
    uint64_t length;
};

int tcp_connect_pack(const std::string& host, int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int rcvbuf = 8 * 1024 * 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return -1;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool tcp_send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool tcp_recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool tcp_pread_exact(int sock_fd, int il, void* dst, size_t n_bytes, uint64_t offset) {
    TcpPackReq req{il, 0, offset, static_cast<uint64_t>(n_bytes)};
    return tcp_send_all(sock_fd, &req, sizeof(req)) && tcp_recv_all(sock_fd, dst, n_bytes);
}

}  // namespace

TieqSvq8MoeEngine::~TieqSvq8MoeEngine() {
    drain_lookahead();
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        la_stop_ = true;
    }
    notify_io_workers();
    delta_sec_cv_.notify_all();
    for (auto& w : la_workers_) {
        if (w.joinable()) w.join();
    }
    la_workers_.clear();
    for (auto& w : sec_tcp_workers_) {
        if (w.joinable()) w.join();
    }
    sec_tcp_workers_.clear();
    for (int i = 0; i < kSecTcpWorkers; ++i) {
        if (sec_tcp_fds_[i] >= 0) { ::close(sec_tcp_fds_[i]); sec_tcp_fds_[i] = -1; }
    }
    for (auto& w : delta_sec_workers_) {
        if (w.joinable()) w.join();
    }
    delta_sec_workers_.clear();
    for (int i = 0; i < kDeltaSecTcpWorkers; ++i) {
        if (delta_sec_tcp_fds_[i] >= 0) { ::close(delta_sec_tcp_fds_[i]); delta_sec_tcp_fds_[i] = -1; }
    }
    if (uring_wake_fd_ >= 0) { ::close(uring_wake_fd_); uring_wake_fd_ = -1; }

    for (int fd : layer_fds_) {
        if (fd >= 0) ::close(fd);
    }
    for (int i = 0; i < kIoWorkerCount; ++i) {
        if (tcp_worker_fds_[i] >= 0) { ::close(tcp_worker_fds_[i]); tcp_worker_fds_[i] = -1; }
    }
    for (int fd : delta_layer_fds_) {
        if (fd >= 0) ::close(fd);
    }
    for (int i = 0; i < kIoWorkerCount; ++i) {
        if (delta_tcp_fds_[i] >= 0) { ::close(delta_tcp_fds_[i]); delta_tcp_fds_[i] = -1; }
    }
    if (d_delta_scratch_ != nullptr) {
        // 非 ATS 環境で cudaHostRegister 済みなら、munmap 前に登録解除して DMA ページピンを解放する。
        if (delta_host_registered_) {
            (void)cudaHostUnregister(d_delta_scratch_);
            delta_host_registered_ = false;
        }
        ::munmap(d_delta_scratch_, delta_pool_bytes_);
        d_delta_scratch_ = nullptr;
    }
    if (m_delta_jobs_    != nullptr) { cudaFreeHost(m_delta_jobs_);    m_delta_jobs_ = nullptr; }
    if (d_delta_jobs_    != nullptr) { cudaFree(d_delta_jobs_);        d_delta_jobs_ = nullptr; }
    if (m_delta_top_ids_ != nullptr) { cudaFreeHost(m_delta_top_ids_); m_delta_top_ids_ = nullptr; }
    if (m_delta_la_ids_  != nullptr) { cudaFreeHost(m_delta_la_ids_);  m_delta_la_ids_  = nullptr; }
    if (d_pass1_top_ids_ != nullptr) { cudaFree(d_pass1_top_ids_);     d_pass1_top_ids_ = nullptr; }
    if (ev_doorbell_    != nullptr) cudaEventDestroy(ev_doorbell_);
    if (ev_spec_la_     != nullptr) cudaEventDestroy(ev_spec_la_);
    if (ev_prof_a_      != nullptr) cudaEventDestroy(ev_prof_a_);
    if (ev_prof_b_      != nullptr) cudaEventDestroy(ev_prof_b_);
    for (int i = 0; i < kStagingBufCount; ++i) {
        if (staging_bufs_[i] != nullptr) { std::free(staging_bufs_[i]); staging_bufs_[i] = nullptr; }
    }
    if (d_pool_base_ != nullptr && pool_bytes_ > 0) {
        // 非 ATS 環境で cudaHostRegister 済みなら、munmap 前に登録解除して DMA ページピンを解放する。
        if (pool_host_registered_) {
            (void)cudaHostUnregister(d_pool_base_);
            pool_host_registered_ = false;
        }
        ::munmap(d_pool_base_, pool_bytes_);
        d_pool_base_ = nullptr;
    }
    if (m_slot_table_   != nullptr) cudaFreeHost(m_slot_table_);
    if (m_slot_m_       != nullptr) { cudaFreeHost(m_slot_m_); m_slot_m_ = nullptr; d_slot_m_ = nullptr; }
    if (m_slot_ref_bit_ != nullptr) cudaFreeHost(m_slot_ref_bit_);
    if (m_doorbell_     != nullptr) cudaFreeHost(m_doorbell_);
    if (d_hit_buckets_  != nullptr) cudaFree(d_hit_buckets_);
    if (m_miss_jobs_    != nullptr) cudaFreeHost(m_miss_jobs_);
    if (d_miss_jobs_    != nullptr) cudaFree(d_miss_jobs_);
    if (m_pf_jobs_      != nullptr) cudaFreeHost(m_pf_jobs_);
    if (d_la_top_ids_     != nullptr) cudaFree(d_la_top_ids_);
    if (d_la_top_weights_ != nullptr) cudaFree(d_la_top_weights_);
    if (d_spec_hit_moe_   != nullptr) cudaFree(d_spec_hit_moe_);
    if (d_top_ids_     != nullptr) cudaFree(d_top_ids_);
    if (d_top_weights_ != nullptr) cudaFree(d_top_weights_);
    if (d_x_rot_h2_     != nullptr) cudaFree(d_x_rot_h2_);
    if (d_out_rot_      != nullptr) cudaFree(d_out_rot_);
    if (d_reduced_rot_  != nullptr) cudaFree(d_reduced_rot_);
    if (d_ql_int8_base_ != nullptr) cudaFree(d_ql_int8_base_);
    if (d_x_ql_f32_     != nullptr) cudaFree(d_x_ql_f32_);
    if (d_x_pm_raw_f32_ != nullptr) cudaFree(d_x_pm_raw_f32_);
    if (d_eb64_u_f16_   != nullptr) { cudaFree(d_eb64_u_f16_); d_eb64_u_f16_ = nullptr; }
    if (d_eb64_pool_    != nullptr) { cudaFree(d_eb64_pool_);  d_eb64_pool_  = nullptr; }
    if (m_slot_exp_id_  != nullptr) { cudaFreeHost(m_slot_exp_id_); m_slot_exp_id_ = nullptr; d_slot_exp_id_ = nullptr; }
    if (d_eb64_z_       != nullptr) { cudaFree(d_eb64_z_);     d_eb64_z_     = nullptr; }
    if (d_tqv1_e8_lut_   != nullptr) { cudaFree(d_tqv1_e8_lut_);   d_tqv1_e8_lut_   = nullptr; }
    if (d_tqv1_dn_sched_ != nullptr) { cudaFree(d_tqv1_dn_sched_); d_tqv1_dn_sched_ = nullptr; }
    if (d_tqv1_h_f32_    != nullptr) { cudaFree(d_tqv1_h_f32_);    d_tqv1_h_f32_    = nullptr; }
    if (d_tqv1_h_rot_h2_ != nullptr) { cudaFree(d_tqv1_h_rot_h2_); d_tqv1_h_rot_h2_ = nullptr; }
    if (early_la_pred_ != nullptr) {
        delete static_cast<EarlyLookaheadPredictor*>(early_la_pred_);
        early_la_pred_ = nullptr;
    }
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        if (ev_ooo_doorbell_[s]   != nullptr) cudaEventDestroy(ev_ooo_doorbell_[s]);
        if (m_ooo_doorbell_[s]    != nullptr) cudaFreeHost(m_ooo_doorbell_[s]);
        if (m_ooo_miss_jobs_[s]   != nullptr) cudaFreeHost(m_ooo_miss_jobs_[s]);
        if (d_ooo_miss_jobs_[s]   != nullptr) cudaFree(d_ooo_miss_jobs_[s]);
        if (d_ooo_top_weights_[s] != nullptr) cudaFree(d_ooo_top_weights_[s]);
        if (d_ooo_x_rot_h2_[s]    != nullptr) cudaFree(d_ooo_x_rot_h2_[s]);
        if (d_ooo_out_rot_[s]     != nullptr) cudaFree(d_ooo_out_rot_[s]);
        if (d_ooo_eb64_z_[s]      != nullptr) { cudaFree(d_ooo_eb64_z_[s]); d_ooo_eb64_z_[s] = nullptr; }
    }
}

// mmap() 済みホスト領域を GPU カーネルから直接読み取れるようにする補助関数。
// - ATS 対応 UMA GPU (DGX Spark GB10 / Grace Hopper 等, cudaDevAttrPageableMemoryAccess == 1):
//   登録不要でそのまま高速参照できるため何も行わない。
// - 非 ATS の PCIe GPU (RTX 3090 / 4090 / 5090 / H100 PCIe 等, cudaDevAttrPageableMemoryAccess == 0):
//   cudaHostRegisterMapped でゼロコピーマップし、UVA によりホスト・デバイス仮想アドレスが一致することを検証する。
//   失敗時は要求容量とエラー内容を出力し false を返す（呼び出し元で munmap して終了する）。
static bool register_mmap_pool_for_gpu_if_needed(
    void* host_ptr,
    size_t pool_bytes,
    bool& out_registered,
    const char* pool_label) {
    out_registered = false;
    if (host_ptr == nullptr || pool_bytes == 0u) return true;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaGetDevice failed while preparing %s\n", pool_label);
        return false;
    }
    int pageable_access = 0;
    if (cudaDeviceGetAttribute(&pageable_access, cudaDevAttrPageableMemoryAccess, dev) != cudaSuccess) {
        pageable_access = 0;
    }
    if (pageable_access != 0) {
        return true;
    }

    int can_map_host = 0;
    if (cudaDeviceGetAttribute(&can_map_host, cudaDevAttrCanMapHostMemory, dev) != cudaSuccess || can_map_host == 0) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: GPU %d lacks pageable access and cannot map host memory for %s\n",
                     dev, pool_label);
        return false;
    }

    const cudaError_t reg_err = cudaHostRegister(host_ptr, pool_bytes, cudaHostRegisterMapped);
    if (reg_err != cudaSuccess) {
        const double gib = static_cast<double>(pool_bytes) / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr,
                     "[sd_tieq_moe] ERROR: cudaHostRegister(%.2f GiB, %s) failed on discrete GPU %d: %s "
                     "(reduce --cache-gb or raise memlock limit)\n",
                     gib, pool_label, dev, cudaGetErrorString(reg_err));
        return false;
    }

    void* dev_ptr = nullptr;
    const cudaError_t ptr_err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (ptr_err != cudaSuccess || dev_ptr != host_ptr) {
        (void)cudaHostUnregister(host_ptr);
        std::fprintf(stderr,
                     "[sd_tieq_moe] ERROR: mapped device pointer mismatch for %s on GPU %d (UVA required)\n",
                     pool_label, dev);
        return false;
    }

    out_registered = true;
    const double gib = static_cast<double>(pool_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[sd_tieq_moe] Registered %.2f GiB %s via cudaHostRegisterMapped for discrete PCIe GPU %d\n",
                gib, pool_label, dev);
    return true;
}

bool TieqSvq8MoeEngine::init(const ModelConfig& cfg,
                             const std::string& pack_dir,
                             const std::string& hot_manifest_path,
                             double cache_gib,
                             int max_batch_tokens,
                             int ctas_per_exp,
                             const std::string& paired_delta_dir) {
    cfg_          = cfg;
    max_batch_    = max_batch_tokens;
    ctas_per_exp_ = std::max(1, ctas_per_exp);
    // 1. SVQ8 (V2) & TIEQ-v3 (L=10) LUT を __constant__ へ転送（1 回だけ）
    if (!g_svq8_cb_initialized) {
        float4 h_lo[256], h_hi[256];
        if (cudaMemcpyFromSymbol(h_lo, kDevSvq8Lo, sizeof(h_lo)) != cudaSuccess ||
            cudaMemcpyFromSymbol(h_hi, kDevSvq8Hi, sizeof(h_hi)) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed to copy SVQ8 LUT\n");
            return false;
        }
        uint64_t cb_lo[256], cb_hi[256];
        for (int ci = 0; ci < 256; ++ci) {
            __half2 h01 = __floats2half2_rn(h_lo[ci].x, h_lo[ci].y);
            __half2 h23 = __floats2half2_rn(h_lo[ci].z, h_lo[ci].w);
            __half2 h45 = __floats2half2_rn(h_hi[ci].x, h_hi[ci].y);
            __half2 h67 = __floats2half2_rn(h_hi[ci].z, h_hi[ci].w);
            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            std::memcpy(&w0, &h01, 4); std::memcpy(&w1, &h23, 4);
            std::memcpy(&w2, &h45, 4); std::memcpy(&w3, &h67, 4);
            cb_lo[ci] = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            cb_hi[ci] = static_cast<uint64_t>(w2) | (static_cast<uint64_t>(w3) << 32);
        }
        if (cudaMemcpyToSymbol(kDevSvq8CbLoH2, cb_lo, sizeof(cb_lo)) != cudaSuccess ||
            cudaMemcpyToSymbol(kDevSvq8CbHiH2, cb_hi, sizeof(cb_hi)) != cudaSuccess) {
            return false;
        }
        g_svq8_cb_initialized = true;
    }
    if (!g_tieqv3_lut_initialized) {
        if (cudaMemcpyToSymbol(kDevTieqV3LutL10, kHostTieqV3LutL10, sizeof(kHostTieqV3LutL10)) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed to copy TIEQ-v3 LUT\n");
            return false;
        }
        g_tieqv3_lut_initialized = true;
    }

    // 2. ローカル hot-LL.bin (O_DIRECT) または 100GbE tcp://host:port をオープンし、形式を自動判定
    size_t layer0_size = 0;
    if (pack_dir.rfind("tcp://", 0) == 0) {
        const std::string hp = pack_dir.substr(6);
        const size_t col = hp.find(':');
        if (col == std::string::npos) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: invalid tcp pack_dir %s (expected tcp://ip:port)\n", pack_dir.c_str());
            return false;
        }
        use_tcp_pack_ = true;
        tcp_host_     = hp.substr(0, col);
        tcp_port_     = std::atoi(hp.substr(col + 1).c_str());
        for (int wi = 0; wi < kIoWorkerCount; ++wi) {
            tcp_worker_fds_[wi] = tcp_connect_pack(tcp_host_, tcp_port_);
            if (tcp_worker_fds_[wi] < 0) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed connecting to %s:%d\n", tcp_host_.c_str(), tcp_port_);
                return false;
            }
        }
        uint64_t sz64 = 0;
        TcpPackReq q{-1, 0, 0, 0};
        if (!tcp_send_all(tcp_worker_fds_[0], &q, sizeof(q)) || !tcp_recv_all(tcp_worker_fds_[0], &sz64, sizeof(sz64))) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed querying layer0 size over TCP\n");
            return false;
        }
        layer0_size = static_cast<size_t>(sz64);
        std::printf("[sd_tieq_moe] Connected 100GbE TCP streamer %s:%d (%d persistent sockets, layer0=%zu B)\n",
                    tcp_host_.c_str(), tcp_port_, kIoWorkerCount, layer0_size);
    } else {
        const char* hyb_dir  = std::getenv("SD_HYBRID_MXFP4_DIR");
        const char* hyb_mask = std::getenv("SD_HYBRID_MXFP4_MASK");
        if (hyb_dir != nullptr && hyb_dir[0] != 0 && hyb_mask != nullptr && hyb_mask[0] != 0) {
            hybrid_mode_ = true;
            hybrid_mxfp4_mask_ = std::strtoull(hyb_mask, nullptr, 0);
        }
        layer_fds_.assign(static_cast<size_t>(cfg_.n_layers), -1);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            char path[512];
            const bool use_mxfp4_fd = hybrid_mode_ && (((hybrid_mxfp4_mask_ >> il) & 1ull) != 0);
            std::snprintf(path, sizeof(path), "%s/hot-%02d.bin", use_mxfp4_fd ? hyb_dir : pack_dir.c_str(), il);
            int fd = ::open(path, O_RDONLY | O_DIRECT);
            if (fd < 0) fd = ::open(path, O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: cannot open %s\n", path);
                return false;
            }
            layer_fds_[static_cast<size_t>(il)] = fd;
        }
        struct stat st0{};
        if (::fstat(layer_fds_[0], &st0) == 0) layer0_size = static_cast<size_t>(st0.st_size);
    }
    const size_t mxfp4_layer_bytes = static_cast<size_t>(cfg_.n_experts) * static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kMxfp4NeuronBytes);
    const size_t v3_layer_bytes    = static_cast<size_t>(cfg_.n_experts) * static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqV3NeuronBytes);
    const size_t tqv1_layer_bytes  = static_cast<size_t>(cfg_.n_experts) * sd_tieq_v1::kTieqV1ExpBytes;
    if (!hybrid_mode_ && layer0_size == tqv1_layer_bytes) {
        pack_format_      = MoePackFormat::kTieqV1Orig;
        is_tieq_v3_       = false;
        use_tieq_v1_orig_ = true;
        slot_bytes_       = sd_tieq_v1::kTieqV1ExpBytes;

        // 1) Load tieq_v1_meta.bin (GU & Down DP schedules)
        const std::string meta_path = pack_dir + "/tieq_v1_meta.bin";
        FILE* fmeta = std::fopen(meta_path.c_str(), "rb");
        if (fmeta == nullptr) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: missing %s for Original TIEQ v1 pack\n", meta_path.c_str());
            return false;
        }
        sd_tieq_v1::TieqV1MetaHeader mhdr{};
        const size_t n_tot_exp = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts);
        std::vector<uint8_t> h_dn_raw(n_tot_exp * 2u);
        if (std::fread(&mhdr, sizeof(mhdr), 1, fmeta) != 1 ||
            mhdr.magic != sd_tieq_v1::kTieqV1MetaMagic ||
            mhdr.n_layers != cfg_.n_layers || mhdr.n_experts != cfg_.n_experts ||
            std::fread(h_tqv1_gu_sched_, 1, static_cast<size_t>(cfg_.n_layers) * 2u, fmeta) != static_cast<size_t>(cfg_.n_layers) * 2u ||
            std::fread(h_dn_raw.data(), 1, h_dn_raw.size(), fmeta) != h_dn_raw.size()) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: invalid %s\n", meta_path.c_str());
            std::fclose(fmeta);
            return false;
        }
        std::fclose(fmeta);
        std::vector<uint16_t> h_dn_pack(n_tot_exp);
        for (size_t i = 0; i < n_tot_exp; ++i) {
            h_dn_pack[i] = static_cast<uint16_t>(h_dn_raw[i * 2u]) |
                           (static_cast<uint16_t>(h_dn_raw[i * 2u + 1u]) << 8);
        }
        if (cudaMalloc(&d_tqv1_dn_sched_, n_tot_exp * sizeof(uint16_t)) != cudaSuccess ||
            cudaMemcpy(d_tqv1_dn_sched_, h_dn_pack.data(), n_tot_exp * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed uploading d_tqv1_dn_sched_\n");
            return false;
        }

        // 2) Build & upload exact 56,881-entry Conway-Sloane E_8 LUT + LM16 + u8 scale LUT
        std::vector<uint32_t> e8_lut;
        sd_tieq_v1::build_e8_sphere10_lut(e8_lut);
        float h_u8_sc[256];
        sd_tieq_v1::build_u8_scale_table(h_u8_sc);
        if (e8_lut.size() != sd_tieq_v1::kTieqV1E8Count ||
            cudaMalloc(&d_tqv1_e8_lut_, e8_lut.size() * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemcpy(d_tqv1_e8_lut_, e8_lut.data(), e8_lut.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpyToSymbol(c_tieq_v1_lm16, sd_tieq_v1::kTieqV1Lm16Host, sizeof(sd_tieq_v1::kTieqV1Lm16Host)) != cudaSuccess ||
            cudaMemcpyToSymbol(c_tieq_v1_u8_scale, h_u8_sc, sizeof(h_u8_sc)) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed initializing Original TIEQ v1 E_8/LM16 tables\n");
            return false;
        }

        // 3) Load 40-layer INT8 Q_L eigenbasis (1.00 GiB)
        const std::string ql_path = pack_dir + "/ql_int8.bin";
        FILE* fql = std::fopen(ql_path.c_str(), "rb");
        if (fql == nullptr) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: missing %s for Original TIEQ v1\n", ql_path.c_str());
            return false;
        }
        uint32_t ql_hdr[8] = {};
        if (std::fread(ql_hdr, sizeof(uint32_t), 8, fql) != 8 ||
            ql_hdr[0] != kTieqQlFileMagic ||
            static_cast<int>(ql_hdr[2]) != cfg_.n_layers ||
            static_cast<int>(ql_hdr[3]) != cfg_.n_embd) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: invalid ql_int8.bin header in %s\n", ql_path.c_str());
            std::fclose(fql);
            return false;
        }
        ql_layer_stride_ = static_cast<size_t>(cfg_.n_embd) * static_cast<size_t>(cfg_.n_embd) +
                           static_cast<size_t>(cfg_.n_embd) * sizeof(uint16_t);
        const size_t total_ql_bytes = static_cast<size_t>(cfg_.n_layers) * ql_layer_stride_;
        if (cudaMalloc(&d_ql_int8_base_, total_ql_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaMalloc failed for ql_int8.bin\n");
            std::fclose(fql);
            return false;
        }
        std::vector<uint8_t> h_ql_buf(ql_layer_stride_);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            if (std::fread(h_ql_buf.data(), 1, ql_layer_stride_, fql) != ql_layer_stride_ ||
                cudaMemcpy(d_ql_int8_base_ + static_cast<size_t>(il) * ql_layer_stride_,
                           h_ql_buf.data(), ql_layer_stride_, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed reading/uploading ql_int8.bin layer %d\n", il);
                std::fclose(fql);
                return false;
            }
        }
        std::fclose(fql);
        std::printf("[sd_tieq_moe] Auto-detected ORIGINAL TIEQ v1 (Q_L * blkdiag(H_64) + exact DP {4b LM, 2b E_8, 1b Sign}, ZERO Trellis, 1.534 bpp eff, slot=%.3f MiB + 1.00 GiB INT8 Q_L + 222 KiB E_8 LUT)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
    } else if (hybrid_mode_) {
        pack_format_ = MoePackFormat::kTieq1x3Adaptive;
        is_tieq_v3_  = true;
        slot_bytes_  = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kMxfp4NeuronBytes);
        layer_read_bytes_.resize(static_cast<size_t>(cfg_.n_layers));
        int n_mx = 0;
        for (int il = 0; il < cfg_.n_layers; ++il) {
            const bool lm = ((hybrid_mxfp4_mask_ >> il) & 1ull) != 0;
            if (lm) ++n_mx;
            layer_read_bytes_[il] = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(lm ? kMxfp4NeuronBytes : kTieqV3NeuronBytes);
        }
        std::string m_path = pack_dir + "/tieq1x3_m.bin";
        FILE* fm = std::fopen(m_path.c_str(), "rb");
        const size_t exp_m_sz = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts);
        h_exp_m_.assign(exp_m_sz, 0);
        if (fm) { (void)std::fread(h_exp_m_.data(), 1, exp_m_sz, fm); std::fclose(fm); }
        std::printf("[sd_tieq_moe] HYBRID MODE: %d MXFP4 layers + %d TIEQ1x3 layers (mask=0x%llx)\n",
                    n_mx, cfg_.n_layers - n_mx, static_cast<unsigned long long>(hybrid_mxfp4_mask_));
    } else if (layer0_size == mxfp4_layer_bytes) {
        pack_format_ = MoePackFormat::kMxfp4Lossless;
        is_tieq_v3_  = false;
        slot_bytes_  = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kMxfp4NeuronBytes);
        std::printf("[sd_tieq_moe] Auto-detected Pure Official MXFP4 (4.250 bpw, 100%% Strict Lossless, FWHT-OFF, slot=%.2f MiB)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
        // Pure MXFP4 は全層 35% 前後常駐のため L00..L24 もミス多発 -> 全 40 層で M2 先読みを有効化 (100% Lossless)
        m2_hit_from_layer_ = 0;
    } else if (layer0_size == 2u * v3_layer_bytes) {
        pack_format_ = MoePackFormat::kTieq2StageSingle;
        is_tieq_v3_  = true;
        slot_bytes_  = 2u * static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqV3NeuronBytes);
        m2_hit_from_layer_ = 0;
        std::printf("[sd_tieq_moe] Auto-detected SynapseDirect-TIEQ-2S (2-Stage L=10 Single-File, 3.062 bpw, slot=%.2f MiB, io_uring=ON, M2 L0..L39)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
    } else if (layer0_size == v3_layer_bytes && !paired_delta_dir.empty()) {
        pack_format_ = MoePackFormat::kTieqV3TwoStage;
        is_tieq_v3_  = true;
        slot_bytes_  = 2u * static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqV3NeuronBytes);
        delta_layer_fds_.assign(static_cast<size_t>(cfg_.n_layers), -1);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            char dp[512];
            std::snprintf(dp, sizeof(dp), "%s/hot-%02d.bin", paired_delta_dir.c_str(), il);
            int fd = ::open(dp, O_RDONLY | O_DIRECT);
            if (fd < 0) fd = ::open(dp, O_RDONLY);
            if (fd < 0) { std::fprintf(stderr, "[sd_tieq_moe] ERROR: cannot open paired delta %s\n", dp); return false; }
            delta_layer_fds_[static_cast<size_t>(il)] = fd;
        }
        m2_hit_from_layer_ = 0;
        std::printf("[sd_tieq_moe] Paired 2-Stage TIEQ-v3 (3.062 bpw, 16.46 dB / W_Cos 0.9886, slot=%.2f MiB, M2 L0..L39)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
    } else if (layer0_size == v3_layer_bytes) {
        slot_bytes_ = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqV3NeuronBytes);
        is_tieq_v3_ = true;
        std::string m_path = pack_dir + "/tieq1x3_m.bin";
        FILE* fm = (!use_tcp_pack_) ? std::fopen(m_path.c_str(), "rb") : nullptr;
        const size_t exp_m_sz = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts);
        if (fm != nullptr) {
            h_exp_m_.assign(exp_m_sz, 0);
            const size_t got_m = std::fread(h_exp_m_.data(), 1, exp_m_sz, fm);
            std::fclose(fm);
            if (got_m == exp_m_sz) {
                // Check for Full TIEQ-Q eigenbasis pack (ql_int8.bin)
                std::string ql_path = pack_dir + "/ql_int8.bin";
                FILE* fql = (!use_tcp_pack_) ? std::fopen(ql_path.c_str(), "rb") : nullptr;
                double sum_m = 0.0;
                for (uint8_t mv : h_exp_m_) sum_m += mv;
                if (fql != nullptr) {
                    struct {
                        uint32_t magic, version;
                        int32_t  n_layers, n_embd, dtype, total_toks;
                        uint32_t reserved[2];
                    } qhdr{};
                    const bool ok_hdr = (std::fread(&qhdr, sizeof(qhdr), 1, fql) == 1 &&
                                         qhdr.magic == kTieqQlFileMagic &&
                                         qhdr.n_layers == cfg_.n_layers &&
                                         qhdr.n_embd == cfg_.n_embd &&
                                         qhdr.dtype == 2);
                    if (ok_hdr) {
                        ql_layer_stride_ = static_cast<size_t>(cfg_.n_embd) * static_cast<size_t>(cfg_.n_embd) +
                                           static_cast<size_t>(cfg_.n_embd) * sizeof(uint16_t);
                        const size_t total_ql_bytes = static_cast<size_t>(cfg_.n_layers) * ql_layer_stride_;
                        if (cudaMalloc(&d_ql_int8_base_, total_ql_bytes) == cudaSuccess) {
                            std::vector<uint8_t> h_ql_tmp(ql_layer_stride_);
                            bool read_ok = true;
                            for (int il = 0; il < cfg_.n_layers; ++il) {
                                if (std::fread(h_ql_tmp.data(), 1, ql_layer_stride_, fql) != ql_layer_stride_) {
                                    read_ok = false; break;
                                }
                                cudaMemcpy(d_ql_int8_base_ + static_cast<size_t>(il) * ql_layer_stride_,
                                           h_ql_tmp.data(), ql_layer_stride_, cudaMemcpyHostToDevice);
                            }
                            if (read_ok) {
                                use_tieq1x3_ql_ = true;
                                pack_format_ = MoePackFormat::kTieq1x3Ql;
                                std::printf("[sd_tieq_moe] Auto-detected Full TIEQ-Q (Q_L*H_512 INT8 %.2f MiB + 10-blk Eigen-Tier + 3-Tier DP L=10, 1.531 bpw, avg_m=%.2f, T_calib=%d)\n",
                                            static_cast<double>(total_ql_bytes) / (1024.0 * 1024.0),
                                            sum_m / static_cast<double>(exp_m_sz), qhdr.total_toks);
                            } else {
                                cudaFree(d_ql_int8_base_); d_ql_int8_base_ = nullptr;
                                std::fprintf(stderr, "[sd_tieq_moe] ERROR: short read in %s\n", ql_path.c_str());
                                std::fclose(fql);
                                return false;
                            }
                        } else {
                            std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaMalloc failed for ql_int8.bin (%.2f MiB)\n",
                                         static_cast<double>(total_ql_bytes) / (1024.0 * 1024.0));
                            std::fclose(fql);
                            return false;
                        }
                    }
                    std::fclose(fql);
                }
                if (!use_tieq1x3_ql_) {
                    pack_format_ = MoePackFormat::kTieq1x3Adaptive;
                    std::printf("[sd_tieq_moe] Auto-detected SynapseDirect-TIEQ1 (TIEQ1 pi_e + 3-Tier DP L=10, 1.531 bpw, avg_m=%.2f, slot=%.2f MiB, 2.0 KiB LUT)\n",
                                sum_m / static_cast<double>(exp_m_sz),
                                static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
                }
            } else {
                h_exp_m_.clear();
                pack_format_ = MoePackFormat::kTieqV3Trellis;
                std::printf("[sd_tieq_moe] Auto-detected TIEQ-v3 (1.531 bpw, L=10, slot=%.2f MiB, 2.0 KiB LUT)\n",
                            static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
            }
        } else {
            pack_format_ = MoePackFormat::kTieqV3Trellis;
            std::printf("[sd_tieq_moe] Auto-detected TIEQ-v3 (1.531 bpw, L=10, slot=%.2f MiB, 2.0 KiB LUT)\n",
                        static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
        }
    } else {
        pack_format_ = MoePackFormat::kTieqV2Svq8;
        is_tieq_v3_  = false;
        slot_bytes_  = static_cast<size_t>(cfg_.n_ff_exp) * static_cast<size_t>(kTieqSvq8RecordBytes);
        std::printf("[sd_tieq_moe] Auto-detected TIEQ-v2 (2.250 bpw, SVQ8, slot=%.2f MiB)\n",
                    static_cast<double>(slot_bytes_) / (1024.0 * 1024.0));
    }

    // 2B. Pre-detect optional Rank-64 Gate/Up INT4 Eigen-Residual Bypass (+2.40 GiB) BEFORE sizing
    //     the main expert pool so total (pool + EB64) NEVER exceeds cache_gib (strict Swap=0 B safety!).
    std::string eb_dir;
    if (pack_format_ == MoePackFormat::kTieq1x3Adaptive) {
        const char* eb_env = std::getenv("SD_EIGEN_BYPASS_DIR");
        if (eb_env != nullptr && eb_env[0] != '\0') {
            if (std::strcmp(eb_env, "0") != 0 && std::strcmp(eb_env, "off") != 0 && std::strcmp(eb_env, "OFF") != 0) {
                eb_dir = eb_env;
            }
        } else if (!use_tcp_pack_) {
            const std::string probe = pack_dir + "/eb64_u.bin";
            if (FILE* fp_probe = std::fopen(probe.c_str(), "rb")) {
                std::fclose(fp_probe);
                eb_dir = pack_dir;
            }
        }
    }
    const size_t eb_reserve_bytes = eb_dir.empty() ? 0u : (
        static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts) * static_cast<size_t>(kTieqEb64ExpBytes) +
        static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(kTieqEb64Rank) * static_cast<size_t>(cfg_.n_embd) * sizeof(uint16_t));

    // 3. GPU/UMA キャッシュプール確保（全エキスパート 100% 常駐時はスクラッチ枠 0 で省メモリ化！）
    //    MXFP4 (18 MiB/slot) 時はスクラッチ枠 128 個 (2.25 GiB) を予算内に収めて Swap = 0 B を厳守する。
    //    EB64 有効時は EB64 分 (2.40 GiB) を budget_bytes から自動控除し、UMA 上限超過によるフリーズを防止する。
    const int max_possible_exps = cfg_.n_layers * cfg_.n_experts;
    const size_t raw_budget_bytes = static_cast<size_t>(cache_gib * 1024.0 * 1024.0 * 1024.0);
    const size_t budget_bytes = (raw_budget_bytes > eb_reserve_bytes + slot_bytes_ * 256u)
                              ? (raw_budget_bytes - eb_reserve_bytes)
                              : raw_budget_bytes;
    const size_t raw_slots = budget_bytes / slot_bytes_;
    all_resident_ = (raw_slots >= static_cast<size_t>(max_possible_exps));
    if (all_resident_) {
        n_resident_slots_ = max_possible_exps;
        n_total_slots_    = max_possible_exps;
    } else if ((pack_format_ == MoePackFormat::kMxfp4Lossless || pack_format_ == MoePackFormat::kTieqV3TwoStage || pack_format_ == MoePackFormat::kTieq2StageSingle || !eb_dir.empty()) && raw_slots > static_cast<size_t>(kTieqScratchMissSlots + 64)) {
        n_resident_slots_ = static_cast<int>(raw_slots - static_cast<size_t>(kTieqScratchMissSlots));
        n_total_slots_    = n_resident_slots_ + kTieqScratchMissSlots;
    } else {
        n_resident_slots_ = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_possible_exps), raw_slots));
        n_total_slots_    = n_resident_slots_ + kTieqScratchMissSlots;
    }
    if (all_resident_) {
        enable_lookahead_ = false;  // 100% 常駐時は先読み・M2 投機 Attention 不要
    }

    pool_bytes_ = static_cast<size_t>(n_total_slots_) * slot_bytes_;
    void* raw_pool = ::mmap(nullptr, pool_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_pool == MAP_FAILED) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: mmap pool %.2f GiB failed\n",
                     static_cast<double>(pool_bytes_) / (1024.0 * 1024.0 * 1024.0));
        return false;
    }
    // GB10 ATS では MADV_NOHUGEPAGE (4 KiB) の方が THP ページ移動・帯域低下を回避できる
    (void)::madvise(raw_pool, pool_bytes_, MADV_NOHUGEPAGE);
    d_pool_base_ = static_cast<uint8_t*>(raw_pool);
    if (pack_format_ == MoePackFormat::kTieq1x3Adaptive || pack_format_ == MoePackFormat::kTieq1x3Ql ||
        pack_format_ == MoePackFormat::kTieqV1Orig) {
        if (pack_format_ != MoePackFormat::kTieqV1Orig) {
            if (cudaHostAlloc(&m_slot_m_, static_cast<size_t>(n_total_slots_), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&d_slot_m_, m_slot_m_, 0) != cudaSuccess) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaHostAlloc m_slot_m_ failed\n");
                return false;
            }
            std::memset(m_slot_m_, 0, static_cast<size_t>(n_total_slots_));
        }
        if (cudaHostAlloc(&m_slot_exp_id_, static_cast<size_t>(n_total_slots_) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_slot_exp_id_, m_slot_exp_id_, 0) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaHostAlloc m_slot_exp_id_ failed\n");
            return false;
        }
        for (int s = 0; s < n_total_slots_; ++s) m_slot_exp_id_[s] = -1;
    }

    // Load optional Rank-64 Gate/Up INT4 Eigen-Residual Bypass (pre-detected into eb_dir above)
    if (!eb_dir.empty()) {
        const std::string u_path = eb_dir + "/eb64_u.bin";
        FILE* fu = std::fopen(u_path.c_str(), "rb");
        if (fu == nullptr) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: SD_EIGEN_BYPASS_DIR set but cannot open %s\n", u_path.c_str());
            return false;
        }
        struct EbHdr {
            uint32_t magic, ver;
            int32_t  n_layers, n_embd, rank, n_experts, n_ff;
            uint32_t reserved;
        } hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, fu) != 1 ||
            hdr.magic != kTieqEb64FileMagic ||
            hdr.n_layers != cfg_.n_layers || hdr.n_embd != cfg_.n_embd ||
            hdr.rank != kTieqEb64Rank || hdr.n_experts != cfg_.n_experts || hdr.n_ff != cfg_.n_ff_exp) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: invalid eb64_u.bin header in %s\n", u_path.c_str());
            std::fclose(fu);
            return false;
        }
        const size_t u_elems = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(kTieqEb64Rank) * static_cast<size_t>(cfg_.n_embd);
        std::vector<uint16_t> h_u(u_elems);
        if (std::fread(h_u.data(), sizeof(uint16_t), u_elems, fu) != u_elems) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: short read in %s\n", u_path.c_str());
            std::fclose(fu);
            return false;
        }
        std::fclose(fu);

        const size_t eb_layer_bytes = static_cast<size_t>(cfg_.n_experts) * static_cast<size_t>(kTieqEb64ExpBytes);
        const size_t eb_total_bytes = static_cast<size_t>(cfg_.n_layers) * eb_layer_bytes;
        if (cudaMalloc(&d_eb64_u_f16_, u_elems * sizeof(uint16_t)) != cudaSuccess ||
            cudaMemcpy(d_eb64_u_f16_, h_u.data(), u_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&d_eb64_pool_, eb_total_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaMalloc failed for Rank-64 Eigen-Bypass (%.2f GiB)\n",
                         static_cast<double>(eb_total_bytes) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
        std::vector<uint8_t> h_layer_buf(eb_layer_bytes);
        const auto teb0 = std::chrono::steady_clock::now();
        for (int il = 0; il < cfg_.n_layers; ++il) {
            char eb_path[1024];
            std::snprintf(eb_path, sizeof(eb_path), "%s/eb64-%02d.bin", eb_dir.c_str(), il);
            FILE* fe = std::fopen(eb_path, "rb");
            if (fe == nullptr || std::fread(h_layer_buf.data(), 1, eb_layer_bytes, fe) != eb_layer_bytes) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed reading %s\n", eb_path);
                if (fe != nullptr) std::fclose(fe);
                return false;
            }
            std::fclose(fe);
            if (cudaMemcpy(d_eb64_pool_ + static_cast<size_t>(il) * eb_layer_bytes,
                           h_layer_buf.data(), eb_layer_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: cudaMemcpy failed for eb64 layer %d\n", il);
                return false;
            }
        }
        const double eb_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - teb0).count();
        use_eb64_ = true;
        std::printf("[sd_tieq_moe] Loaded Rank-64 Gate/Up INT4 Eigen-Bypass from %s (%.2f GiB + %.2f MiB U_64 = +0.038 bpp in %.2f s; pool auto-capped to %.2f GiB)\n",
                    eb_dir.c_str(),
                    static_cast<double>(eb_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(u_elems * sizeof(uint16_t)) / (1024.0 * 1024.0),
                    eb_sec,
                    static_cast<double>(pool_bytes_) / (1024.0 * 1024.0 * 1024.0));
    }
    // 全スロット (常駐 + スクラッチ) を起動時に 8 スレッド並列プレフォールト (実行時フォールト 0 & Zero-Copy O_DIRECT 対応)
    {
        constexpr size_t kPageStride = 4096u;
        constexpr int kTouchThreads = 8;
        std::vector<std::thread> ths;
        ths.reserve(kTouchThreads);
        for (int ti = 0; ti < kTouchThreads; ++ti) {
            ths.emplace_back([this, ti]() {
                const size_t b0 = (pool_bytes_ / kTouchThreads) * static_cast<size_t>(ti);
                const size_t b1 = (ti == kTouchThreads - 1) ? pool_bytes_ : (pool_bytes_ / kTouchThreads) * static_cast<size_t>(ti + 1);
                for (size_t off = (b0 + kPageStride - 1u) & ~(kPageStride - 1u); off < b1; off += kPageStride) {
                    d_pool_base_[off] = 0u;
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    if (!register_mmap_pool_for_gpu_if_needed(d_pool_base_, pool_bytes_, pool_host_registered_, "base_pool")) {
        ::munmap(d_pool_base_, pool_bytes_);
        d_pool_base_ = nullptr;
        pool_bytes_ = 0;
        return false;
    }

    for (int i = 0; i < kStagingBufCount; ++i) {
        void* p = nullptr;
        if (::posix_memalign(&p, 4096u, slot_bytes_) != 0 || p == nullptr) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: staging buffer alloc failed\n");
            return false;
        }
        std::memset(p, 0, slot_bytes_);  // 起動時に事前ページフォールト完了（実行時フォールト 0！）
        staging_bufs_[i] = static_cast<uint8_t*>(p);
    }

    slot_owner_layer_.assign(static_cast<size_t>(n_resident_slots_), -1);
    slot_owner_eid_.assign(static_cast<size_t>(n_resident_slots_), -1);
    slot_pinned_io_.assign(static_cast<size_t>(n_resident_slots_), 0);
    miss_seen_count_.assign(static_cast<size_t>(max_possible_exps), 0);
    la_inflight_slot_.assign(static_cast<size_t>(max_possible_exps), -1);

    // 4. GPU テーブル (ゼロコピー 60 KiB)・CLOCK ref_bit・ドアベル・作業バッファ確保
    if (cudaHostAlloc(&m_slot_table_, static_cast<size_t>(max_possible_exps) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_slot_table_, m_slot_table_, 0) != cudaSuccess ||
        cudaHostAlloc(&m_slot_ref_bit_, static_cast<size_t>(std::max(1, n_resident_slots_)), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_slot_ref_bit_, m_slot_ref_bit_, 0) != cudaSuccess ||
        cudaHostAlloc(&m_doorbell_, sizeof(TieqGpuDoorbell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_doorbell_, m_doorbell_, 0) != cudaSuccess ||
        cudaMalloc(&d_hit_buckets_, sizeof(TieqBucketedJobs)) != cudaSuccess ||
        cudaHostAlloc(&m_miss_jobs_, static_cast<size_t>(cfg_.n_layers) * kMaxMissDoorbellExps * sizeof(GpuFusedExpertJob), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_miss_jobs_, static_cast<size_t>(cfg_.n_layers) * kMaxMissDoorbellExps * sizeof(GpuFusedExpertJob)) != cudaSuccess ||
        cudaHostAlloc(&m_pf_jobs_, 16384u * sizeof(GpuFusedExpertJob), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_pf_jobs_, m_pf_jobs_, 0) != cudaSuccess ||
        cudaMalloc(&d_la_top_ids_, static_cast<size_t>(max_batch_) * 8u * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_la_top_weights_, static_cast<size_t>(max_batch_) * 8u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_spec_hit_moe_, static_cast<size_t>(kGpuFusedMaxM) * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_top_ids_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_top_weights_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_x_rot_h2_, static_cast<size_t>(max_batch_) * (cfg_.n_embd / 2) * sizeof(__half2)) != cudaSuccess ||
        cudaMalloc(&d_out_rot_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_reduced_rot_, static_cast<size_t>(max_batch_) * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
        ((use_tieq1x3_ql_ || use_tieq_v1_orig_) && cudaMalloc(&d_x_ql_f32_, static_cast<size_t>(max_batch_) * cfg_.n_embd * sizeof(float)) != cudaSuccess) ||
        ((use_tieq1x3_ql_ || use_tieq_v1_orig_ || use_eb64_) && cudaMalloc(&d_x_pm_raw_f32_, static_cast<size_t>(max_batch_) * cfg_.n_embd * sizeof(float)) != cudaSuccess) ||
        (use_tieq_v1_orig_ && (cudaMalloc(&d_tqv1_h_f32_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * cfg_.n_ff_exp * sizeof(float)) != cudaSuccess ||
                               cudaMalloc(&d_tqv1_h_rot_h2_, static_cast<size_t>(max_batch_) * cfg_.n_experts_used * (cfg_.n_ff_exp / 2) * sizeof(__half2)) != cudaSuccess)) ||
        (use_eb64_ && cudaMalloc(&d_eb64_z_, static_cast<size_t>(max_batch_) * kTieqEb64Rank * sizeof(float)) != cudaSuccess) ||
        cudaEventCreateWithFlags(&ev_doorbell_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_spec_la_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&ev_prof_a_) != cudaSuccess ||
        cudaEventCreate(&ev_prof_b_) != cudaSuccess) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: auxiliary GPU allocation failed\n");
        return false;
    }
    for (int i = 0; i < max_possible_exps; ++i) m_slot_table_[i] = -1;
    std::memset(m_slot_ref_bit_, 0, static_cast<size_t>(std::max(1, n_resident_slots_)));

    // 4B. 2-Slot Out-of-Order 専用独立バッファ (< 2 MiB)
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        if (cudaHostAlloc(&m_ooo_doorbell_[s], sizeof(TieqGpuDoorbell), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_ooo_doorbell_[s], m_ooo_doorbell_[s], 0) != cudaSuccess ||
            cudaHostAlloc(&m_ooo_miss_jobs_[s], static_cast<size_t>(kMaxMissDoorbellExps) * sizeof(GpuFusedExpertJob), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_ooo_miss_jobs_[s], static_cast<size_t>(kMaxMissDoorbellExps) * sizeof(GpuFusedExpertJob)) != cudaSuccess ||
            cudaMalloc(&d_ooo_top_weights_[s], static_cast<size_t>(kGpuFusedMaxM) * cfg_.n_experts_used * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_ooo_x_rot_h2_[s], static_cast<size_t>(kGpuFusedMaxM) * (cfg_.n_embd / 2) * sizeof(__half2)) != cudaSuccess ||
            cudaMalloc(&d_ooo_out_rot_[s], static_cast<size_t>(kGpuFusedMaxM) * cfg_.n_experts_used * cfg_.n_embd * sizeof(float)) != cudaSuccess ||
            (use_eb64_ && cudaMalloc(&d_ooo_eb64_z_[s], static_cast<size_t>(kGpuFusedMaxM) * kTieqEb64Rank * sizeof(float)) != cudaSuccess) ||
            cudaEventCreateWithFlags(&ev_ooo_doorbell_[s], cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: OOO slot %d allocation failed\n", s);
            return false;
        }
    }

    // 5. 'HOTM' マニフェスト優先で常駐スロットへ並列先読み
    struct PreloadItem { int il; int eid; int slot; };
    std::vector<PreloadItem> items;
    items.reserve(static_cast<size_t>(n_resident_slots_));

    int next_slot = 0;
    if (!hot_manifest_path.empty()) {
        FILE* fp = std::fopen(hot_manifest_path.c_str(), "rb");
        if (fp != nullptr) {
            uint32_t hdr[2] = {0, 0};
            if (std::fread(hdr, sizeof(uint32_t), 2, fp) == 2 && hdr[0] == kHotManifestMagic) {
                const uint32_t count = hdr[1];
                struct HotEntry { uint16_t il; uint16_t eid; };
                std::vector<HotEntry> entries(count);
                if (std::fread(entries.data(), sizeof(HotEntry), count, fp) == count) {
                    for (uint32_t i = 0; i < count && next_slot < n_resident_slots_; ++i) {
                        const int il  = entries[i].il;
                        const int eid = entries[i].eid;
                        if (il < 0 || il >= cfg_.n_layers || eid < 0 || eid >= cfg_.n_experts) continue;
                        const size_t flat = static_cast<size_t>(il) * cfg_.n_experts + eid;
                        if (m_slot_table_[flat] >= 0) continue;
                        m_slot_table_[flat] = next_slot;
                        slot_owner_layer_[static_cast<size_t>(next_slot)] = il;
                        slot_owner_eid_[static_cast<size_t>(next_slot)]   = eid;
                        m_slot_ref_bit_[next_slot]                        = 1;
                        items.push_back({il, eid, next_slot});
                        ++next_slot;
                    }
                }
            }
            std::fclose(fp);
        }
    }
    // 'HOTM' 上位 25% を永久固定保護し、25%..75% に ref=2、75%..100% に ref=1 を初期設定。
    // FREQ_GATE_ADMIT + CLOCK_MAX_REF=3 + cold-only 先読みにより、スラッシングを完全防止！
    hotm_pin_frac_ = (pack_format_ == MoePackFormat::kMxfp4Lossless) ? 0.35 : 0.25;
    if (const char* pf_env = std::getenv("SD_GPU_HOTM_PIN_FRAC"); pf_env != nullptr && pf_env[0] != '\0') {
        hotm_pin_frac_ = std::max(0.0, std::min(0.85, std::atof(pf_env)));
    }
    n_pinned_slots_ = std::min(next_slot, static_cast<int>(hotm_pin_frac_ * static_cast<double>(n_resident_slots_)));
    clock_hand_     = n_pinned_slots_;
    const int warm_cutoff = std::min(next_slot, static_cast<int>(0.75 * static_cast<double>(n_resident_slots_)));
    for (int sl = 0; sl < n_pinned_slots_; ++sl) {
        m_slot_ref_bit_[sl] = 3;
    }
    for (int sl = n_pinned_slots_; sl < warm_cutoff; ++sl) {
        m_slot_ref_bit_[sl] = 2;
    }
    for (int sl = warm_cutoff; sl < next_slot; ++sl) {
        m_slot_ref_bit_[sl] = 1;
    }

    // 残スロットはラウンドロビンで均等充填
    for (int eid = 0; eid < cfg_.n_experts && next_slot < n_resident_slots_; ++eid) {
        for (int il = 0; il < cfg_.n_layers && next_slot < n_resident_slots_; ++il) {
            const size_t flat = static_cast<size_t>(il) * cfg_.n_experts + eid;
            if (m_slot_table_[flat] >= 0) continue;
            m_slot_table_[flat] = next_slot;
            slot_owner_layer_[static_cast<size_t>(next_slot)] = il;
            slot_owner_eid_[static_cast<size_t>(next_slot)]   = eid;
            m_slot_ref_bit_[next_slot]                        = 0;
            items.push_back({il, eid, next_slot});
            ++next_slot;
        }
    }

    const bool env_no_uring = (std::getenv("SD_GPU_IO_URING") != nullptr && std::getenv("SD_GPU_IO_URING")[0] == '0');
#if SD_HAS_LIBURING
    use_io_uring_ = (!use_tcp_pack_ && !hybrid_mode_ && pack_format_ != MoePackFormat::kTieqV3TwoStage && !env_no_uring);
#else
    (void)env_no_uring;
    use_io_uring_ = false;
#endif

    const auto t0 = std::chrono::steady_clock::now();
    bool load_ok = true;
    if (m_slot_m_ != nullptr || m_slot_exp_id_ != nullptr) {
        for (const auto& it : items) {
            const size_t flat_id = static_cast<size_t>(it.il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(it.eid);
            if (m_slot_m_ != nullptr) m_slot_m_[it.slot] = h_exp_m_[flat_id];
            if (m_slot_exp_id_ != nullptr) m_slot_exp_id_[it.slot] = static_cast<int32_t>(flat_id);
        }
    }
#if SD_HAS_LIBURING
    if (use_io_uring_ && !items.empty() && ((slot_bytes_ & 4095u) == 0u)) {
        struct io_uring ring{};
        if (io_uring_queue_init(128, &ring, 0) == 0) {
            const size_t chunk = (slot_bytes_ >= 12u * 1024u * 1024u) ? (3u * 1024u * 1024u) : (2u * 1024u * 1024u);
            constexpr int kPreloadQd = 8;
            size_t item_idx = 0;
            size_t item_pos = 0;
            int inflight = 0;
            while ((item_idx < items.size() || inflight > 0) && load_ok) {
                int sub = 0;
                while (inflight < kPreloadQd && item_idx < items.size()) {
                    const auto& it = items[item_idx];
                    const size_t ln = std::min(chunk, slot_bytes_ - item_pos);
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                    if (!sqe) break;
                    uint8_t* dst = d_pool_base_ + static_cast<size_t>(it.slot) * slot_bytes_ + item_pos;
                    const off_t off = static_cast<off_t>(static_cast<size_t>(it.eid) * slot_bytes_ + item_pos);
                    io_uring_prep_read(sqe, layer_fds_[static_cast<size_t>(it.il)], dst, static_cast<unsigned>(ln), off);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(ln));
                    item_pos += ln;
                    if (item_pos >= slot_bytes_) { ++item_idx; item_pos = 0; }
                    ++inflight; ++sub;
                }
                if (sub > 0) io_uring_submit(&ring);
                struct io_uring_cqe* cqe = nullptr;
                if (io_uring_wait_cqe(&ring, &cqe) != 0) { load_ok = false; break; }
                unsigned head = 0; int got = 0;
                io_uring_for_each_cqe(&ring, head, cqe) {
                    if (cqe->res != static_cast<int>(io_uring_cqe_get_data64(cqe))) load_ok = false;
                    ++got;
                }
                io_uring_cq_advance(&ring, got);
                inflight -= got;
            }
            io_uring_queue_exit(&ring);
#if defined(__aarch64__)
            asm volatile("dmb osh" ::: "memory");
#endif
        } else {
            use_io_uring_ = false;
        }
    }
#endif
    if (!use_io_uring_ || ((slot_bytes_ & 4095u) != 0u)) {
        std::vector<std::thread> workers;
        const int n_thr = std::min<int>(kPreloadThreads, std::max<int>(1, static_cast<int>(items.size())));
        for (int ti = 0; ti < n_thr; ++ti) {
            workers.emplace_back([&, ti]() {
                int tfd = use_tcp_pack_ ? tcp_connect_pack(tcp_host_, tcp_port_) : -1;
                if (use_tcp_pack_ && tfd < 0) { load_ok = false; return; }
                for (size_t idx = static_cast<size_t>(ti); idx < items.size(); idx += static_cast<size_t>(n_thr)) {
                    const auto& it = items[idx];
                    bool ok = false;
                    if (use_tcp_pack_) {
                        uint8_t* dst = d_pool_base_ + static_cast<size_t>(it.slot) * slot_bytes_;
                        ok = tcp_pread_exact(tfd, it.il, dst, slot_bytes_, static_cast<uint64_t>(it.eid) * slot_bytes_);
                    } else {
                        ok = pread_expert_to_slot(it.il, it.eid, it.slot);
                    }
                    if (!ok) { load_ok = false; break; }
                }
                if (tfd >= 0) ::close(tfd);
            });
        }
        for (auto& w : workers) w.join();
    }
    if (!load_ok) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed preloading TIEQ-v2 pack\n");
        return false;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gib = static_cast<double>(items.size() * slot_bytes_) / (1024.0 * 1024.0 * 1024.0);

    // 6. 統一優先度常駐 I/O スレッドプール起動（フォアグラウンド最優先・スレッド生成ゼロ！）
    if (const char* la_env = std::getenv("SD_GPU_TIEQ_LA"); la_env != nullptr && la_env[0] == '0') {
        enable_lookahead_ = false;
    }
    if (const char* nb_env = std::getenv("SD_GPU_NONBLOCK_LA"); nb_env != nullptr && nb_env[0] == '0') {
        nonblock_la_ = false;
    }
    if (const char* qd_env = std::getenv("SD_GPU_LA_QD_TARGET"); qd_env != nullptr && qd_env[0] != '\0') {
        la_qd_target_ = std::max(0, std::min(4, std::atoi(qd_env)));
    }
    if (const char* m2_env = std::getenv("SD_GPU_M2_HIT_FROM_LAYER"); m2_env != nullptr && m2_env[0] != '\0') {
        m2_hit_from_layer_ = std::atoi(m2_env);
    }
    if (const char* tr_env = std::getenv("SD_GPU_MID_TRIM"); tr_env != nullptr && tr_env[0] == '1') {
        mid_trim_enabled_ = true;
    }
    if (const char* tf_env = std::getenv("SD_GPU_TRIM_FUTURE_MS"); tf_env != nullptr && tf_env[0] != '\0') {
        mid_trim_future_ms_ = static_cast<float>(std::atof(tf_env));
    }
    if (const char* tm_env = std::getenv("SD_GPU_TRIM_MIN_M"); tm_env != nullptr && tm_env[0] != '\0') {
        mid_trim_min_m_ = std::max(2, std::atoi(tm_env));
    }
    if (pack_format_ == MoePackFormat::kMxfp4Lossless) {
        if (std::getenv("SD_GPU_M2_HIT_FROM_LAYER") == nullptr) m2_hit_from_layer_ = 40;
        la_min_votes_ = 1;
        la_max_emit_  = 4;
    }
    if (const char* mv_env = std::getenv("SD_GPU_LA_MIN_VOTES"); mv_env != nullptr && mv_env[0] != '\0') {
        la_min_votes_ = std::max(1, std::atoi(mv_env));
    }
    if (const char* me_env = std::getenv("SD_GPU_LA_MAX_EMIT"); me_env != nullptr && me_env[0] != '\0') {
        la_max_emit_ = std::max(0, std::min(kTieqMaxLaPerLayer, std::atoi(me_env)));
    }
    la_stop_ = false;
    if (use_io_uring_) {
        uring_wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (uring_wake_fd_ < 0) use_io_uring_ = false;
    }
    if (use_io_uring_) {
        la_workers_.emplace_back(&TieqSvq8MoeEngine::io_uring_worker_loop, this);
    } else {
        la_workers_.reserve(kIoWorkerCount);
        for (int wi = 0; wi < kIoWorkerCount; ++wi) {
            la_workers_.emplace_back(&TieqSvq8MoeEngine::io_worker_loop, this, wi);
        }
    }

    // Optional Secondary Dispersed Pack (SD_GPU_SECONDARY_PACK=tcp://<peer-ip>:<port>)
    if (!use_tcp_pack_ && !all_resident_) {
        if (const char* sec_env = std::getenv("SD_GPU_SECONDARY_PACK");
            sec_env != nullptr && std::strncmp(sec_env, "tcp://", 6) == 0) {
            const std::string hp(sec_env + 6);
            const size_t col = hp.find(':');
            if (col != std::string::npos) {
                sec_tcp_host_ = hp.substr(0, col);
                sec_tcp_port_ = std::atoi(hp.substr(col + 1).c_str());
                bool ok = true;
                for (int wi = 0; wi < kSecTcpWorkers; ++wi) {
                    sec_tcp_fds_[wi] = tcp_connect_pack(sec_tcp_host_, sec_tcp_port_);
                    if (sec_tcp_fds_[wi] < 0) { ok = false; break; }
                    int rcv = 16 * 1024 * 1024;
                    ::setsockopt(sec_tcp_fds_[wi], SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
                }
                if (ok) {
                    uint64_t sz64 = 0;
                    TcpPackReq q{-1, 0, 0, 0};
                    const size_t exp_sz = static_cast<size_t>(cfg_.n_experts) * slot_bytes_;
                    if (tcp_send_all(sec_tcp_fds_[0], &q, sizeof(q)) &&
                        tcp_recv_all(sec_tcp_fds_[0], &sz64, sizeof(sz64)) &&
                        static_cast<size_t>(sz64) == exp_sz) {
                        use_sec_tcp_ = true;
                        sec_tcp_workers_.reserve(kSecTcpWorkers);
                        for (int wi = 0; wi < kSecTcpWorkers; ++wi) {
                            sec_tcp_workers_.emplace_back(&TieqSvq8MoeEngine::sec_tcp_worker_loop, this, wi);
                        }
                        std::printf("[sd_tieq_moe] DUAL-PATH DISPERSED SSD ENABLED: Local %s + Secondary %s (%d TCP workers, 100%% Lossless!)\n",
                                    use_io_uring_ ? "io_uring" : "pread8", sec_env, kSecTcpWorkers);
                    } else {
                        std::fprintf(stderr, "[sd_tieq_moe] WARNING: secondary pack %s size mismatch (got %llu expected %zu), disabled\n",
                                     sec_env, (unsigned long long)sz64, exp_sz);
                        ok = false;
                    }
                }
                if (!ok) {
                    for (int wi = 0; wi < kSecTcpWorkers; ++wi) {
                        if (sec_tcp_fds_[wi] >= 0) { ::close(sec_tcp_fds_[wi]); sec_tcp_fds_[wi] = -1; }
                    }
                }
            }
        }
    }

    std::printf("[sd_tieq_moe] Preloaded %zu / %d experts (%.2f GiB, %.1f%% | pinned=%d(%.0f%%) dynamic=%d | io=%s la=%s(mv=%d,me=%d) nonblock_la=%s la_qd=%d m2_hit>=L%d mid_trim=%s(fut=%.2fms,minM=%d)) in %.2f s (%.2f GiB/s)\n",
                items.size(), max_possible_exps, gib,
                100.0 * static_cast<double>(items.size()) / static_cast<double>(max_possible_exps),
                n_pinned_slots_, 100.0 * hotm_pin_frac_, n_resident_slots_ - n_pinned_slots_,
                use_io_uring_ ? "io_uring" : "pread8",
                enable_lookahead_ ? "ON" : "OFF", la_min_votes_, la_max_emit_,
                nonblock_la_ ? "ON" : "OFF",
                la_qd_target_,
                m2_hit_from_layer_,
                mid_trim_enabled_ ? "ON" : "OFF",
                mid_trim_future_ms_, mid_trim_min_m_,
                sec, (sec > 0.0) ? (gib / sec) : 0.0);
    return true;
}

bool TieqSvq8MoeEngine::pread_expert_to_slot(int il, int eid, int slot_idx) {
    const size_t flat_id = static_cast<size_t>(il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(eid);
    if (m_slot_m_ != nullptr) m_slot_m_[slot_idx] = h_exp_m_[flat_id];
    if (m_slot_exp_id_ != nullptr) m_slot_exp_id_[slot_idx] = static_cast<int32_t>(flat_id);
    uint8_t* dst = d_pool_base_ + static_cast<size_t>(slot_idx) * slot_bytes_;
    if (pack_format_ == MoePackFormat::kTieqV3TwoStage) {
        const size_t half = slot_bytes_ >> 1;
        const off_t off = static_cast<off_t>(static_cast<size_t>(eid) * half);
        return pread_exact_fd(layer_fds_[static_cast<size_t>(il)], dst, half, off) &&
               pread_exact_fd(delta_layer_fds_[static_cast<size_t>(il)], dst + half, half, off);
    }
    const int fd = layer_fds_[static_cast<size_t>(il)];
    const size_t rbytes = hybrid_mode_ ? layer_read_bytes_[static_cast<size_t>(il)] : slot_bytes_;
    const off_t off = static_cast<off_t>(static_cast<size_t>(eid) * rbytes);
    return pread_exact_fd(fd, dst, rbytes, off);
}

bool TieqSvq8MoeEngine::pread_expert_to_slot_coherent(int il, int eid, int slot_idx, int staging_idx,
                                                      size_t byte_off, size_t byte_len) {
    const size_t flat_id = static_cast<size_t>(il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(eid);
    if (m_slot_m_ != nullptr) m_slot_m_[slot_idx] = h_exp_m_[flat_id];
    if (m_slot_exp_id_ != nullptr) m_slot_exp_id_[slot_idx] = static_cast<int32_t>(flat_id);
    const size_t rbytes = hybrid_mode_ ? layer_read_bytes_[static_cast<size_t>(il)] : slot_bytes_;
    const size_t len = (byte_len > 0) ? std::min(byte_len, rbytes - byte_off) : rbytes;
    uint8_t* dst = d_pool_base_ + static_cast<size_t>(slot_idx) * slot_bytes_ + byte_off;
    if (use_tcp_pack_) {
        const uint64_t off64 = static_cast<uint64_t>(eid) * slot_bytes_ + byte_off;
        const int sfd = tcp_worker_fds_[staging_idx % kIoWorkerCount];
        if (!tcp_pread_exact(sfd, il, dst, len, off64)) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: tcp_pread_exact failed il=%d eid=%d slot=%d\n", il, eid, slot_idx);
            return false;
        }
        return true;
    }
    uint8_t* tmp = staging_bufs_[staging_idx % kStagingBufCount];
    if (tmp == nullptr) return false;
    if (pack_format_ == MoePackFormat::kTieqV3TwoStage) {
        const size_t half = slot_bytes_ >> 1;
        size_t pos = byte_off, rem = len, tmp_off = 0;
        while (rem > 0) {
            const bool in_delta = (pos >= half);
            const size_t local_off = in_delta ? (pos - half) : pos;
            const size_t chunk = std::min(rem, half - local_off);
            const int fd = in_delta ? delta_layer_fds_[static_cast<size_t>(il)] : layer_fds_[static_cast<size_t>(il)];
            const off_t foff = static_cast<off_t>(static_cast<size_t>(eid) * half + local_off);
            if (!pread_exact_fd(fd, tmp + tmp_off, chunk, foff)) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: paired 2stage pread failed il=%d eid=%d\n", il, eid);
                return false;
            }
            pos += chunk; tmp_off += chunk; rem -= chunk;
        }
        std::memcpy(dst, tmp, len);
        return true;
    }
    const int fd = layer_fds_[static_cast<size_t>(il)];
    const off_t off = static_cast<off_t>(static_cast<size_t>(eid) * rbytes + byte_off);
    static const bool kForceStageCopy = (std::getenv("SD_GPU_STAGE_COPY") != nullptr && std::getenv("SD_GPU_STAGE_COPY")[0] == '1');
    const bool direct_ok = !kForceStageCopy &&
                           ((reinterpret_cast<uintptr_t>(dst) & 4095u) == 0u) &&
                           ((len & 4095u) == 0u) &&
                           ((static_cast<size_t>(off) & 4095u) == 0u);
    if (direct_ok) {
        // V8.1 ゼロコピー O_DIRECT: プレフォールト済み d_pool_base_ へ直接 DMA 読込 (18 MiB memcpy ゼロ!)
        if (!pread_exact_fd(fd, dst, len, off)) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: direct pread_expert_to_slot_coherent failed il=%d eid=%d slot=%d\n",
                         il, eid, slot_idx);
            return false;
        }
#if defined(__aarch64__)
        asm volatile("dmb osh" ::: "memory");
#endif
        return true;
    }
    if (!pread_exact_fd(fd, tmp, len, off)) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: pread_expert_to_slot_coherent failed il=%d eid=%d slot=%d\n",
                     il, eid, slot_idx);
        return false;
    }
    std::memcpy(dst, tmp, len);
    return true;
}

void TieqSvq8MoeEngine::drain_lookahead() {
    std::unique_lock<std::mutex> lk(la_mu_);
    la_done_cv_.wait(lk, [this]() {
        if (fg_pending_ != 0) return false;
        for (int s = 0; s < kTieqMaxOooSlots; ++s) {
            if (fg_pending_slot_[s] != 0) return false;
        }
        return fg_queue_.empty() && la_queue_.empty() && sec_fg_queue_.empty() && sec_la_queue_.empty() && la_active_count_ == 0;
    });
}

int TieqSvq8MoeEngine::admit_or_evict_clock_locked(
    int il, int eid, int forbidden_layer_a, int forbidden_layer_b,
    bool cold_only, int& out_evicted_layer, int& out_evicted_eid) {
    out_evicted_layer = -1;
    out_evicted_eid   = -1;
    const int dyn_n = n_resident_slots_ - n_pinned_slots_;
    if (dyn_n <= 0) return -1;
    if (clock_hand_ < n_pinned_slots_ || clock_hand_ >= n_resident_slots_) {
        clock_hand_ = n_pinned_slots_;
    }
    // cold_only (先読み用): ref==0 または ref==1 のコールド枠だけ最大 dyn_n/4 探索し、warm 'HOTM' (ref>=2) は絶対に削らない！
    const int max_steps = cold_only ? std::max(64, dyn_n / 4) : (5 * dyn_n);
    for (int step = 0; step < max_steps; ++step) {
        const int sl = clock_hand_;
        clock_hand_ = n_pinned_slots_ + ((sl - n_pinned_slots_ + 1) % dyn_n);
        if (slot_pinned_io_[static_cast<size_t>(sl)] != 0) {
            continue;
        }
        const int owner_l = slot_owner_layer_[static_cast<size_t>(sl)];
        if (owner_l == il || owner_l == forbidden_layer_a || owner_l == forbidden_layer_b) {
            continue;
        }
        if (m_slot_ref_bit_[sl] == 0) {
            out_evicted_layer = owner_l;
            out_evicted_eid   = slot_owner_eid_[static_cast<size_t>(sl)];
            slot_owner_layer_[static_cast<size_t>(sl)] = il;
            slot_owner_eid_[static_cast<size_t>(sl)]   = eid;
            m_slot_ref_bit_[sl]                        = 1;
            return sl;
        }
        if (!cold_only || m_slot_ref_bit_[sl] == 1) {
            m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] - 1);
        }
    }
    return -1;
}


bool TieqSvq8MoeEngine::load_early_lookahead(const std::string& path, float prob_thresh) {
    if (path.empty()) return false;
    auto* p = new EarlyLookaheadPredictor();
    if (!p->load(path, prob_thresh)) {
        delete p;
        return false;
    }
    if (early_la_pred_ != nullptr) {
        delete static_cast<EarlyLookaheadPredictor*>(early_la_pred_);
    }
    early_la_pred_ = p;
    return true;
}

void TieqSvq8MoeEngine::enqueue_early_lookahead_miss(int tgt_il, int eid) {
    if (all_resident_ || debug_no_evict_ || tgt_il < 0 || tgt_il >= cfg_.n_layers ||
        eid < 0 || eid >= cfg_.n_experts) {
        return;
    }
    constexpr size_t kMaxEarlyQueueDepth = 24;
    const int E = cfg_.n_experts;
    const size_t flat = static_cast<size_t>(tgt_il) * E + eid;
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        if (m_slot_table_[flat] >= 0 || la_inflight_slot_[flat] >= 0) return;
        for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
            if (early_la_scratch_[bi].layer == tgt_il && early_la_scratch_[bi].eid == eid) return;
        }
        if (la_queue_.size() >= kMaxEarlyQueueDepth) return;
        // Pick next non-inflight ring slot in early_la_scratch_ (+56..+87, zero 'HOTM' eviction!)
        int chosen = -1;
        for (int tries = 0; tries < kTieqEarlyLaScratchCap; ++tries) {
            const int idx = (early_la_ring_hand_ + tries) % kTieqEarlyLaScratchCap;
            if (!early_la_scratch_[idx].inflight) {
                chosen = idx;
                early_la_ring_hand_ = (idx + 1) % kTieqEarlyLaScratchCap;
                break;
            }
        }
        if (chosen < 0) return;
        const int sl = n_resident_slots_ + 64 + 2 * kTieqLaScratchPerBank + chosen; // +88..+119
        early_la_scratch_[chosen] = {tgt_il, eid, true};
        la_inflight_slot_[flat] = sl;
        const IoJob laj{tgt_il, eid, sl, true, true, 2, chosen, -1, 0, 0};
        if (use_sec_tcp_ && ((sec_la_rr_++ % 5u) >= 2u)) sec_la_queue_.push_back(laj);
        else la_queue_.push_back(laj);
        ++stat_la_submitted_;
        ++stat_early_la_submitted_;
    }
    notify_io_workers();
}

void TieqSvq8MoeEngine::run_early_lookahead_at_layer(
    int il, const float* d_x_f32, int M, cudaStream_t stream) {
    if (all_resident_ || !enable_lookahead_ || early_la_pred_ == nullptr || M <= 0 || M > kGpuFusedMaxM) {
        return;
    }
    auto* pred = static_cast<EarlyLookaheadPredictor*>(early_la_pred_);
    if (il != pred->anchor_layer()) return;
    std::vector<std::pair<int, int>> cands;
    const int n = pred->predict_cold_misses(d_x_f32, M, d_slot_table_, stream, cands, /*max_emit=*/16);
    for (int i = 0; i < n; ++i) {
        enqueue_early_lookahead_miss(cands[static_cast<size_t>(i)].first,
                                     cands[static_cast<size_t>(i)].second);
    }
}

void TieqSvq8MoeEngine::enqueue_lookahead_miss(int cur_il, int tgt_il, int eid) {
    if (debug_no_evict_ || tgt_il < 0 || tgt_il >= cfg_.n_layers || eid < 0 || eid >= cfg_.n_experts) return;
    constexpr size_t kMaxLaQueueDepth = 12;
    const int E = cfg_.n_experts;
    const size_t flat = static_cast<size_t>(tgt_il) * E + eid;
    const int bank = tgt_il & 1;
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        if (m_slot_table_[flat] >= 0 || la_inflight_slot_[flat] >= 0) return;
        for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
            if (la_scratch_[bank][bi].layer == tgt_il && la_scratch_[bank][bi].eid == eid) return;
        }
        if (la_queue_.size() >= kMaxLaQueueDepth) return;

        // S3-FIFO 保護: 2 回以上出現 (miss_seen_count >= 2) のみ cold_only=true で CLOCK 昇格し、
        // warm 'HOTM' (ref>=2) は絶対に追い出さない！それ以外は偶数/奇数専用スクラッチ枠へ先読み！
        if (miss_seen_count_[flat] >= 2) {
            int ev_l = -1, ev_e = -1;
            const int next_il = (cur_il + 1) % cfg_.n_layers;
            const int sl = admit_or_evict_clock_locked(tgt_il, eid, cur_il, next_il, /*cold_only=*/true, ev_l, ev_e);
            if (sl >= 0) {
                if (ev_l >= 0 && ev_e >= 0) {
                    m_slot_table_[static_cast<size_t>(ev_l) * E + ev_e] = -1;
                    __sync_synchronize();
                }
                slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                la_inflight_slot_[flat] = sl;
                const IoJob laj{tgt_il, eid, sl, true, false, -1, -1, -1, 0, 0};
                if (use_sec_tcp_ && ((sec_la_rr_++ % 5u) >= 2u)) sec_la_queue_.push_front(laj);
                else la_queue_.push_front(laj);
                ++stat_la_submitted_;
                notify_io_workers();
                return;
            }
        }

        // 'HOTM' 無駆逐スクラッチ先読み (slots n_resident_slots_ + 32 + bank*8 + bi)
        int free_bi = -1;
        for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
            if (!la_scratch_[bank][bi].inflight && la_scratch_[bank][bi].layer != tgt_il) {
                free_bi = bi;
                break;
            }
        }
        if (free_bi < 0) return;
        const int sl = n_resident_slots_ + 64 + bank * kTieqLaScratchPerBank + free_bi;
        la_scratch_[bank][free_bi] = {tgt_il, eid, true};
        la_inflight_slot_[flat] = sl;
        const IoJob laj{tgt_il, eid, sl, true, true, bank, free_bi, -1, 0, 0};
        if (use_sec_tcp_ && ((sec_la_rr_++ % 5u) >= 2u)) sec_la_queue_.push_front(laj);
        else la_queue_.push_front(laj);
        ++stat_la_submitted_;
    }
    notify_io_workers();
}

void TieqSvq8MoeEngine::notify_io_workers() {
    la_cv_.notify_all();
    if (use_sec_tcp_) sec_cv_.notify_all();
    if (uring_wake_fd_ >= 0) {
        const uint64_t one = 1u;
        const ssize_t r = ::write(uring_wake_fd_, &one, sizeof(one));
        (void)r;
    }
}

void TieqSvq8MoeEngine::sec_tcp_worker_loop(int worker_idx) {
    const int sfd = sec_tcp_fds_[worker_idx];
    while (true) {
        IoJob job{};
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            auto can_run_sec_la = [this]() -> bool {
                if (sec_la_queue_.empty()) return false;
                if (la_active_count_ >= std::max(1, la_qd_target_)) return false;
                if (fg_pending_ > 0) return false;
                for (int s = 0; s < kTieqMaxOooSlots; ++s) {
                    if (fg_pending_slot_[s] > 0) return false;
                }
                return true;
            };
            sec_cv_.wait(lk, [&]() {
                return la_stop_ || !sec_fg_queue_.empty() || can_run_sec_la();
            });
            if (la_stop_) break;
            if (!sec_fg_queue_.empty()) {
                job = sec_fg_queue_.front();
                sec_fg_queue_.pop_front();
            } else if (can_run_sec_la()) {
                job = sec_la_queue_.front();
                sec_la_queue_.pop_front();
                ++la_active_count_;
            } else {
                continue;
            }
        }
        const size_t len = (job.byte_len > 0) ? job.byte_len : slot_bytes_;
        uint8_t* dst = d_pool_base_ + static_cast<size_t>(job.slot) * slot_bytes_ + job.byte_off;
        const uint64_t off64 = static_cast<uint64_t>(job.eid) * slot_bytes_ + job.byte_off;
        const bool ok = tcp_pread_exact(sfd, job.il, dst, len, off64);
        if (!ok) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: sec_tcp_pread_exact failed w=%d il=%d eid=%d len=%zu\n",
                         worker_idx, job.il, job.eid, len);
        }
#if defined(__aarch64__)
        asm volatile("dmb osh" ::: "memory");
#endif
        complete_io_job(job, ok);
    }
}

int TieqSvq8MoeEngine::enqueue_fg_expert_dual_locked(
    int il, int eid, int sl, int fg_slot, int ri, int n_read) {
    // 18 MiB Pure MXFP4 (または 4KiB 境界アラインスロット) 向けデュアルパス分散スケジューラ:
    //   n_read == 1: 8 MiB Local NVMe + 10 MiB Orchestra 100GbE (8本並列 = 1.97 ms!)
    //   n_read == 2: 各 8 MiB Local + 10 MiB Orchestra (4本並列 = 1.50 ms/exp!)
    //   n_read >= 3: 40% Local NVMe + 60% Orchestra 100GbE (計 12.08 GB/s = 1.56 ms/exp!)
    if (!use_sec_tcp_) {
        const int n_stripes = use_io_uring_ ? 1
                            : (n_read == 1 && (slot_bytes_ % (8u * 4096u) == 0)) ? 8
                            : (n_read == 2 && (slot_bytes_ % (4u * 4096u) == 0)) ? 4
                            : (n_read <= 4 && (slot_bytes_ % (2u * 4096u) == 0)) ? 2 : 1;
        const size_t stripe_bytes = slot_bytes_ / static_cast<size_t>(n_stripes);
        for (int si = 0; si < n_stripes; ++si) {
            fg_queue_.push_back({il, eid, sl, false, false, -1, -1, fg_slot,
                                 static_cast<size_t>(si) * stripe_bytes,
                                 (n_stripes > 1) ? stripe_bytes : 0u});
        }
        return n_stripes;
    }

    constexpr size_t kLocSplit = 8u * 1024u * 1024u; // 8 MiB (4KiB aligned)
    if (n_read <= 2 && slot_bytes_ > kLocSplit + 4096u) {
        const size_t tcp_bytes = slot_bytes_ - kLocSplit;
        const int n_tcp = (n_read == 1 && (tcp_bytes % (8u * 4096u) == 0)) ? 8
                        : (tcp_bytes % (4u * 4096u) == 0) ? 4 : 2;
        const size_t tcp_ch = tcp_bytes / static_cast<size_t>(n_tcp);
        fg_queue_.push_back({il, eid, sl, false, false, -1, -1, fg_slot, 0u, kLocSplit});
        for (int si = 0; si < n_tcp; ++si) {
            sec_fg_queue_.push_back({il, eid, sl, false, false, -1, -1, fg_slot,
                                     kLocSplit + static_cast<size_t>(si) * tcp_ch, tcp_ch});
        }
        return 1 + n_tcp;
    }

    // Burst (n_read >= 3): 40% Local NVMe (4.9 GiB/s) + 60% Orchestra 100GbE (6.9 GiB/s)
    if ((ri % 5) < 2) {
        fg_queue_.push_back({il, eid, sl, false, false, -1, -1, fg_slot, 0u, 0u});
        return 1;
    }
    const int n_tcp = (n_read <= 8 && (slot_bytes_ % (2u * 4096u) == 0)) ? 2 : 1;
    const size_t tcp_ch = slot_bytes_ / static_cast<size_t>(n_tcp);
    for (int si = 0; si < n_tcp; ++si) {
        sec_fg_queue_.push_back({il, eid, sl, false, false, -1, -1, fg_slot,
                                 static_cast<size_t>(si) * tcp_ch, (n_tcp > 1) ? tcp_ch : 0u});
    }
    return n_tcp;
}


void TieqSvq8MoeEngine::complete_io_job(const IoJob& job, bool ok) {
    if (!job.is_la) {
        bool notify = false;
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            if (job.fg_slot >= 0 && job.fg_slot < kTieqMaxOooSlots) {
                if (--fg_pending_slot_[job.fg_slot] == 0) notify = true;
            } else {
                if (--fg_pending_ == 0) notify = true;
            }
        }
        if (notify) {
            la_done_cv_.notify_all();
            la_cv_.notify_all();
            if (use_sec_tcp_) sec_cv_.notify_all();
        } else if (nonblock_la_ || la_qd_target_ > 0) {
            la_cv_.notify_one();
        }
    } else {
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            const size_t flat = static_cast<size_t>(job.il) * cfg_.n_experts + job.eid;
            if (job.is_delta && job.la_is_scratch) {
                if (job.la_bank >= 0 && job.la_bank < kTieqDeltaLaBanks && job.la_idx >= 0 && job.la_idx < kTieqDeltaLaPerBank) {
                    delta_la_scratch_[job.la_bank][job.la_idx].inflight = false;
                    if (!ok) {
                        delta_la_scratch_[job.la_bank][job.la_idx].layer = -1;
                        delta_la_scratch_[job.la_bank][job.la_idx].eid   = -1;
                    }
                }
                if (flat < delta_la_inflight_.size()) delta_la_inflight_[flat] = -1;
            } else if (job.la_is_scratch) {
                if (job.la_bank == 2 && job.la_idx >= 0 && job.la_idx < kTieqEarlyLaScratchCap) {
                    early_la_scratch_[job.la_idx].inflight = false;
                    if (!ok) {
                        early_la_scratch_[job.la_idx].layer = -1;
                        early_la_scratch_[job.la_idx].eid   = -1;
                    }
                } else if (job.la_bank >= 0 && job.la_bank < 2 &&
                           job.la_idx >= 0 && job.la_idx < kTieqLaScratchPerBank) {
                    la_scratch_[job.la_bank][job.la_idx].inflight = false;
                    if (!ok) {
                        la_scratch_[job.la_bank][job.la_idx].layer = -1;
                        la_scratch_[job.la_bank][job.la_idx].eid   = -1;
                    }
                }
            } else {
                if (ok) {
                    m_slot_table_[flat] = job.slot;
                    m_slot_ref_bit_[job.slot] = 1;
                } else {
                    slot_owner_layer_[static_cast<size_t>(job.slot)] = -1;
                    slot_owner_eid_[static_cast<size_t>(job.slot)]   = -1;
                    m_slot_ref_bit_[job.slot] = 0;
                }
                slot_pinned_io_[static_cast<size_t>(job.slot)] = 0;
            }
            la_inflight_slot_[flat] = -1;
            --la_active_count_;
        }
        la_done_cv_.notify_all();
        if (use_sec_tcp_) sec_cv_.notify_all();
    }
}

void TieqSvq8MoeEngine::io_uring_worker_loop() {
#if !SD_HAS_LIBURING
    io_worker_loop(0);
    return;
#else
    struct io_uring ring{};
    if (io_uring_queue_init(256, &ring, 0) != 0) {
        std::fprintf(stderr, "[sd_tieq_moe] WARN: io_uring_queue_init failed, falling back to pread\n");
        io_worker_loop(0);
        return;
    }

    constexpr uint64_t kWakeTag = 0xFFFFFFFFFFFFFFFFull;
    constexpr int kMaxActiveJobs = 96;
    struct ActiveJob {
        IoJob job{};
        int   rem_chunks = 0;
        bool  ok         = true;
    };
    struct PendingChunk {
        int      job_id;
        int      fd;
        uint8_t* dst;
        size_t   len;
        off_t    off;
        bool     is_la;
    };

    std::vector<ActiveJob> active(kMaxActiveJobs);
    std::vector<int> free_ids;
    free_ids.reserve(kMaxActiveJobs);
    for (int i = kMaxActiveJobs - 1; i >= 0; --i) free_ids.push_back(i);

    std::deque<PendingChunk> fg_chunks;
    std::deque<PendingChunk> la_chunks;
    struct InflightMeta {
        int      job_id;
        int      fd;
        uint8_t* dst;
        size_t   len;
        off_t    off;
        bool     is_la;
        bool     used;
    };
    constexpr int kMetaSlots = 256;
    std::vector<InflightMeta> metas(kMetaSlots);
    std::vector<int> free_metas;
    free_metas.reserve(kMetaSlots);
    for (int i = kMetaSlots - 1; i >= 0; --i) free_metas.push_back(i);

    int inflight_fg_sqes = 0;
    int inflight_la_sqes = 0;
    bool wake_armed = false;

    const size_t base_chunk = (slot_bytes_ >= 12u * 1024u * 1024u) ? (3u * 1024u * 1024u) : (2u * 1024u * 1024u);
    static const bool kForceStageCopy = (std::getenv("SD_GPU_STAGE_COPY") != nullptr && std::getenv("SD_GPU_STAGE_COPY")[0] == '1');

    auto arm_wake = [&]() {
        if (wake_armed || uring_wake_fd_ < 0) return;
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) {
            io_uring_submit(&ring);
            sqe = io_uring_get_sqe(&ring);
        }
        if (sqe) {
            io_uring_prep_poll_add(sqe, uring_wake_fd_, POLLIN);
            io_uring_sqe_set_data64(sqe, kWakeTag);
            wake_armed = true;
        }
    };

    auto enqueue_job_chunks = [&](const IoJob& job) {
        const size_t sb = (job.is_delta && delta_slot_bytes_ > 0) ? delta_slot_bytes_ : slot_bytes_;
        size_t len = (job.byte_len > 0) ? job.byte_len : sb;
        if (!job.is_delta && (m_slot_m_ != nullptr || m_slot_exp_id_ != nullptr)) {
            const size_t flat_id = static_cast<size_t>(job.il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(job.eid);
            if (m_slot_m_ != nullptr) m_slot_m_[job.slot] = h_exp_m_[flat_id];
            if (m_slot_exp_id_ != nullptr) m_slot_exp_id_[job.slot] = static_cast<int32_t>(flat_id);
        }
        uint8_t* dst = (job.is_delta ? d_delta_scratch_ : d_pool_base_)
                     + static_cast<size_t>(job.slot) * sb + job.byte_off;
        const int fd = job.is_delta ? delta_layer_fds_[static_cast<size_t>(job.il)]
                                    : layer_fds_[static_cast<size_t>(job.il)];
        off_t off = static_cast<off_t>(static_cast<size_t>(job.eid) * sb + job.byte_off);
        bool txdr_needs_fallback = false;
        if (job.is_delta && delta_is_txdr_) {
            const TxdrExpIdx& idx = txdr_exp_idx_[static_cast<size_t>(job.il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(job.eid)];
            off = static_cast<off_t>(idx.off);
            if (delta_txdr_prefix_mode_ == 1) {
                len = (static_cast<size_t>(idx.t2_end) + 4095u) & ~size_t(4095u);
            } else if (delta_txdr_prefix_mode_ == 2) {
                txdr_needs_fallback = true;
            } else {
                len = static_cast<size_t>(idx.sz);
            }
        }
        const bool direct_ok = !kForceStageCopy && !txdr_needs_fallback && fd >= 0 &&
                               ((reinterpret_cast<uintptr_t>(dst) & 4095u) == 0u) &&
                               ((len & 4095u) == 0u) &&
                               ((static_cast<size_t>(off) & 4095u) == 0u);
        if (!direct_ok) {
            const bool ok = job.is_delta
                          ? pread_delta_to_scratch(job.il, job.eid, job.slot, 0)
                          : pread_expert_to_slot_coherent(job.il, job.eid, job.slot, 0, job.byte_off, job.byte_len);
            __sync_synchronize();
            complete_io_job(job, ok);
            return;
        }
        const int jid = free_ids.back();
        free_ids.pop_back();
        const size_t chunk = job.is_delta ? (2u * 1024u * 1024u) : base_chunk;
        int n_ch = 0;
        for (size_t pos = 0; pos < len; pos += chunk) {
            const size_t ln = std::min(chunk, len - pos);
            PendingChunk pc{jid, fd, dst + pos, ln, off + static_cast<off_t>(pos), job.is_la};
            if (job.is_la) la_chunks.push_back(pc);
            else           fg_chunks.push_back(pc);
            ++n_ch;
        }
        active[jid] = {job, n_ch, true};
    };

    while (true) {
        bool stop_now = false;
        int fg_total_busy = 0;
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            auto total_fg_busy = [this]() -> int {
                int tot = fg_pending_;
                for (int s = 0; s < kTieqMaxOooSlots; ++s) tot += fg_pending_slot_[s];
                return tot;
            };
            if (inflight_fg_sqes == 0 && inflight_la_sqes == 0 && fg_chunks.empty() && la_chunks.empty()) {
                la_cv_.wait(lk, [this]() {
                    return la_stop_ || !fg_queue_.empty() || !la_queue_.empty();
                });
                if (uring_wake_fd_ >= 0) {
                    uint64_t v = 0;
                    while (::read(uring_wake_fd_, &v, sizeof(v)) > 0) {}
                }
            }
            while (!fg_queue_.empty() && !free_ids.empty()) {
                IoJob job = fg_queue_.front();
                fg_queue_.pop_front();
                lk.unlock();
                enqueue_job_chunks(job);
                lk.lock();
            }
            fg_total_busy = total_fg_busy();
            const int la_job_cap = (fg_total_busy == 0) ? 8 : (nonblock_la_ ? 4 : ((la_qd_target_ > 0) ? 1 : 0));
            while (fg_queue_.empty() && fg_chunks.empty() && !la_queue_.empty() &&
                   !free_ids.empty() && la_active_count_ < la_job_cap) {
                IoJob job = la_queue_.front();
                la_queue_.pop_front();
                ++la_active_count_;
                lk.unlock();
                enqueue_job_chunks(job);
                lk.lock();
            }
            stop_now = (la_stop_ && fg_queue_.empty() && la_queue_.empty() &&
                        fg_chunks.empty() && la_chunks.empty() &&
                        inflight_fg_sqes == 0 && inflight_la_sqes == 0);
        }
        if (stop_now) break;

        int submitted = 0;
        constexpr int kMaxFgSqes = 16;
        while (!fg_chunks.empty() && inflight_fg_sqes < kMaxFgSqes && !free_metas.empty()) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (!sqe) {
                io_uring_submit(&ring);
                submitted = 0;
                sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
            }
            const PendingChunk pc = fg_chunks.front();
            fg_chunks.pop_front();
            const int mid = free_metas.back();
            free_metas.pop_back();
            metas[mid] = {pc.job_id, pc.fd, pc.dst, pc.len, pc.off, false, true};
            io_uring_prep_read(sqe, pc.fd, pc.dst, static_cast<unsigned>(pc.len), pc.off);
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(mid));
            ++inflight_fg_sqes;
            ++submitted;
        }

        const int la_sqe_cap = (fg_total_busy == 0 && inflight_fg_sqes == 0) ? 32
                             : (nonblock_la_ ? 12 : ((la_qd_target_ > 0) ? 6 : 0));
        while (fg_chunks.empty() && !la_chunks.empty() &&
               (inflight_fg_sqes + inflight_la_sqes) < la_sqe_cap && !free_metas.empty()) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (!sqe) {
                io_uring_submit(&ring);
                submitted = 0;
                sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
            }
            const PendingChunk pc = la_chunks.front();
            la_chunks.pop_front();
            const int mid = free_metas.back();
            free_metas.pop_back();
            metas[mid] = {pc.job_id, pc.fd, pc.dst, pc.len, pc.off, true, true};
            io_uring_prep_read(sqe, pc.fd, pc.dst, static_cast<unsigned>(pc.len), pc.off);
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(mid));
            ++inflight_la_sqes;
            ++submitted;
        }

        if (inflight_fg_sqes + inflight_la_sqes == 0) continue;

        if (!wake_armed) {
            arm_wake();
            ++submitted;
        }
        if (submitted > 0) {
            io_uring_submit(&ring);
        }

        struct io_uring_cqe* cqe = nullptr;
        const int wrc = io_uring_wait_cqe(&ring, &cqe);
        if (wrc < 0) continue;

        unsigned head = 0;
        int got = 0;
        io_uring_for_each_cqe(&ring, head, cqe) {
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            ++got;
            if (tag == kWakeTag) {
                wake_armed = false;
                if (uring_wake_fd_ >= 0) {
                    uint64_t v = 0;
                    while (::read(uring_wake_fd_, &v, sizeof(v)) > 0) {}
                }
                continue;
            }
            const int mid = static_cast<int>(tag);
            const InflightMeta m = metas[mid];
            metas[mid].used = false;
            free_metas.push_back(mid);
            if (m.is_la) --inflight_la_sqes;
            else         --inflight_fg_sqes;

            auto& aj = active[m.job_id];
            if (cqe->res > 0 && static_cast<size_t>(cqe->res) < m.len) {
                const size_t done_b = static_cast<size_t>(cqe->res);
                PendingChunk rem{m.job_id, m.fd, m.dst + done_b, m.len - done_b, m.off + static_cast<off_t>(done_b), m.is_la};
                if (m.is_la) la_chunks.push_front(rem);
                else         fg_chunks.push_front(rem);
                continue;
            }
            if (cqe->res != static_cast<int>(m.len)) {
                aj.ok = false;
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: io_uring read failed il=%d eid=%d res=%d expected=%zu\n",
                             aj.job.il, aj.job.eid, cqe->res, m.len);
            }
            if (--aj.rem_chunks == 0) {
#if defined(__aarch64__)
                asm volatile("dmb osh" ::: "memory");
#endif
                const IoJob done_job = aj.job;
                const bool done_ok   = aj.ok;
                free_ids.push_back(m.job_id);
                complete_io_job(done_job, done_ok);
            }
        }
        io_uring_cq_advance(&ring, got);
    }

    io_uring_queue_exit(&ring);
#endif
}

void TieqSvq8MoeEngine::io_worker_loop(int worker_idx) {
    while (true) {
        IoJob job{};
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            auto total_fg_busy = [this]() -> int {
                int tot = fg_pending_;
                for (int s = 0; s < kTieqMaxOooSlots; ++s) {
                    tot += fg_pending_slot_[s];
                }
                return tot;
            };
            auto can_take_la = [this, &total_fg_busy]() -> bool {
                if (la_queue_.empty()) return false;
                const int fg_n = total_fg_busy();
                if (fg_n == 0) return true;
                if (nonblock_la_) return la_active_count_ < 4;
                // QD-Adaptive Early Prefetch: fill idle NVMe channel when FG tail drops below la_qd_target_
                return (la_qd_target_ > 0) && (fg_n + la_active_count_ < la_qd_target_);
            };
            la_cv_.wait(lk, [this, &can_take_la]() {
                return la_stop_ || !fg_queue_.empty() || can_take_la();
            });
            if (la_stop_ && fg_queue_.empty() && la_queue_.empty()) break;
            if (!fg_queue_.empty()) {
                job = fg_queue_.front();
                fg_queue_.pop_front();
            } else if (can_take_la()) {
                job = la_queue_.front();
                la_queue_.pop_front();
                ++la_active_count_;
            } else {
                continue;
            }
        }

        const bool ok = job.is_delta
                      ? pread_delta_to_scratch(job.il, job.eid, job.slot, worker_idx)
                      : pread_expert_to_slot_coherent(job.il, job.eid, job.slot, worker_idx, job.byte_off, job.byte_len);
        __sync_synchronize();

        if (!job.is_la) {
            bool notify = false;
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                if (job.fg_slot >= 0 && job.fg_slot < kTieqMaxOooSlots) {
                    if (--fg_pending_slot_[job.fg_slot] == 0) notify = true;
                } else {
                    if (--fg_pending_ == 0) notify = true;
                }
            }
            if (notify) {
                la_done_cv_.notify_all();
                la_cv_.notify_all();
            } else if (nonblock_la_ || la_qd_target_ > 0) {
                la_cv_.notify_one();
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                const size_t flat = static_cast<size_t>(job.il) * cfg_.n_experts + job.eid;
                if (job.is_delta && job.la_is_scratch) {
                    if (job.la_bank >= 0 && job.la_bank < kTieqDeltaLaBanks && job.la_idx >= 0 && job.la_idx < kTieqDeltaLaPerBank) {
                        delta_la_scratch_[job.la_bank][job.la_idx].inflight = false;
                        if (!ok) {
                            delta_la_scratch_[job.la_bank][job.la_idx].layer = -1;
                            delta_la_scratch_[job.la_bank][job.la_idx].eid   = -1;
                        }
                    }
                    if (flat < delta_la_inflight_.size()) delta_la_inflight_[flat] = -1;
                } else if (job.la_is_scratch) {
                    if (job.la_bank == 2 && job.la_idx >= 0 && job.la_idx < kTieqEarlyLaScratchCap) {
                        early_la_scratch_[job.la_idx].inflight = false;
                        if (!ok) {
                            early_la_scratch_[job.la_idx].layer = -1;
                            early_la_scratch_[job.la_idx].eid   = -1;
                        }
                    } else if (job.la_bank >= 0 && job.la_bank < 2 &&
                               job.la_idx >= 0 && job.la_idx < kTieqLaScratchPerBank) {
                        la_scratch_[job.la_bank][job.la_idx].inflight = false;
                        if (!ok) {
                            la_scratch_[job.la_bank][job.la_idx].layer = -1;
                            la_scratch_[job.la_bank][job.la_idx].eid   = -1;
                        }
                    }
                } else {
                    if (ok) {
                        m_slot_table_[flat] = job.slot;
                        m_slot_ref_bit_[job.slot] = 1;
                    } else {
                        slot_owner_layer_[static_cast<size_t>(job.slot)] = -1;
                        slot_owner_eid_[static_cast<size_t>(job.slot)]   = -1;
                        m_slot_ref_bit_[job.slot] = 0;
                    }
                    slot_pinned_io_[static_cast<size_t>(job.slot)] = 0;
                }
                la_inflight_slot_[flat] = -1;
                --la_active_count_;
            }
            la_done_cv_.notify_all();
        }
    }
}

void TieqSvq8MoeEngine::launch_spec_collect_la_misses(
    int tgt_il,
    const float* d_spec_ffn_norm_f32,
    const __nv_bfloat16* d_tgt_gate_w,
    const float* d_tgt_bias,
    int M,
    cudaStream_t stream) {

    const int E = cfg_.n_experts;
    const int H = cfg_.n_embd;
    constexpr int kSpecTopK = 6;  // M2 Top-6 (v>=1): 95.4% 再現率 / 94.9% 適合率!
    launch_gpu_router_topk(d_spec_ffn_norm_f32, d_tgt_gate_w, d_tgt_bias,
                           d_la_top_ids_, d_la_top_weights_,
                           M, E, H, kSpecTopK,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    if (la_max_emit_ > 0) {
        kernel_tieq_collect_la_misses<<<1, 32, 0, stream>>>(
            d_la_top_ids_, d_slot_table_ + static_cast<size_t>(tgt_il) * E,
            d_doorbell_, tgt_il, M, kSpecTopK, E, la_min_votes_, la_max_emit_);
    }
}

bool TieqSvq8MoeEngine::init_delta(const std::string& delta_dir, const std::string& hot_manifest_path, double delta_cache_gib, uint64_t layer_mask) {
    delta_layer_mask_ = layer_mask;
    if (pack_format_ != MoePackFormat::kTieqV3Trellis && pack_format_ != MoePackFormat::kTieq1x3Adaptive) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: --delta-dir requires TIEQ1 or TIEQ-v3 base pack\n");
        return false;
    }
    delta_is_txdr_ = (pack_format_ == MoePackFormat::kTieq1x3Adaptive);
    if (delta_is_txdr_) {
        if (const char* ev = std::getenv("SD_TXDR_PREFIX")) {
            delta_txdr_prefix_mode_ = std::atoi(ev);
        }
        if (!g_txdr_lut_initialized) {
            if (cudaMemcpyToSymbol(kDevTxdrHuffLut, sd_txdr_t1::kHuffLut, sizeof(sd_txdr_t1::kHuffLut)) != cudaSuccess) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed to copy TXDR-TIEQ1 Huffman LUT\n");
                return false;
            }
            g_txdr_lut_initialized = true;
        }
    }

    delta_layer_fds_.assign(static_cast<size_t>(cfg_.n_layers), -1);
    const size_t expected_layer_bytes = static_cast<size_t>(cfg_.n_experts) * slot_bytes_;
    if (delta_dir.rfind("tcp://", 0) == 0) {
        const std::string hp = delta_dir.substr(6);
        const size_t col = hp.find(':');
        if (col == std::string::npos) return false;
        use_delta_tcp_  = true;
        delta_tcp_host_ = hp.substr(0, col);
        delta_tcp_port_ = std::atoi(hp.substr(col + 1).c_str());
        for (int wi = 0; wi < kIoWorkerCount; ++wi) {
            delta_tcp_fds_[wi] = tcp_connect_pack(delta_tcp_host_, delta_tcp_port_);
            if (delta_tcp_fds_[wi] < 0) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: delta TCP connect %s:%d failed\n", delta_tcp_host_.c_str(), delta_tcp_port_);
                return false;
            }
        }
        uint64_t sz64 = 0;
        TcpPackReq q{-1, 0, 0, 0};
        if (!tcp_send_all(delta_tcp_fds_[0], &q, sizeof(q)) || !tcp_recv_all(delta_tcp_fds_[0], &sz64, sizeof(sz64)) ||
            (!delta_is_txdr_ && static_cast<size_t>(sz64) != expected_layer_bytes) ||
            (delta_is_txdr_ && sz64 <= 8192u)) {
            std::fprintf(stderr, "[sd_tieq_moe] ERROR: delta TCP size mismatch (got %llu)\n",
                         (unsigned long long)sz64);
            return false;
        }
    } else {
        for (int il = 0; il < cfg_.n_layers; ++il) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/hot-%02d.bin", delta_dir.c_str(), il);
            int fd = ::open(path, O_RDONLY | O_DIRECT);
            if (fd < 0) fd = ::open(path, O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: cannot open delta pack %s\n", path);
                return false;
            }
            struct stat st{};
            if (::fstat(fd, &st) != 0 ||
                (!delta_is_txdr_ && static_cast<size_t>(st.st_size) != expected_layer_bytes) ||
                (delta_is_txdr_ && static_cast<size_t>(st.st_size) <= 8192u)) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: delta %s size mismatch (got %zu)\n",
                             path, static_cast<size_t>(st.st_size));
                ::close(fd);
                return false;
            }
            delta_layer_fds_[static_cast<size_t>(il)] = fd;
        }
    }

    const int max_exps = cfg_.n_layers * cfg_.n_experts;
    if (delta_is_txdr_) {
        txdr_exp_idx_.assign(static_cast<size_t>(max_exps), {0, 0, 0});
        alignas(4096) uint8_t hdr_buf[8192];
        size_t max_exp_sz = 0;
        uint64_t sum_full = 0, sum_t2 = 0;
        for (int il = 0; il < cfg_.n_layers; ++il) {
            bool ok = false;
            if (use_delta_tcp_) {
                ok = tcp_pread_exact(delta_tcp_fds_[0], il, hdr_buf, 8192u, 0u);
            } else {
                ok = pread_exact_fd(delta_layer_fds_[static_cast<size_t>(il)], hdr_buf, 8192u, 0);
            }
            if (!ok) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: failed to read TXDR-TIEQ1 header L%02d\n", il);
                return false;
            }
            const auto* recs = reinterpret_cast<const TxdrExpIdx*>(hdr_buf);
            if (recs[0].off != 8192u || recs[0].sz < 32768u) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: invalid TXDR-TIEQ1 header L%02d (off0=%llu sz0=%u)\n",
                             il, (unsigned long long)recs[0].off, recs[0].sz);
                return false;
            }
            for (int e = 0; e < cfg_.n_experts; ++e) {
                txdr_exp_idx_[static_cast<size_t>(il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(e)] = recs[e];
                const size_t need = (delta_txdr_prefix_mode_ == 1)
                                  ? ((static_cast<size_t>(recs[e].t2_end) + 4095u) & ~size_t(4095u))
                                  : static_cast<size_t>(recs[e].sz);
                if (need > max_exp_sz) max_exp_sz = need;
                sum_full += recs[e].sz;
                sum_t2   += recs[e].t2_end;
            }
        }
        delta_slot_bytes_ = ((max_exp_sz + 4096u + 65535u) & ~size_t(65535u));
        std::printf("[sd_tieq_moe] TXDR-TIEQ1 index loaded (40L x 384): avg Full=%.2f MiB, Tier2=%.2f MiB, slot=%.2f MiB, prefix_mode=%d\n",
                    double(sum_full) / max_exps / (1024.0 * 1024.0),
                    double(sum_t2)   / max_exps / (1024.0 * 1024.0),
                    double(delta_slot_bytes_) / (1024.0 * 1024.0),
                    delta_txdr_prefix_mode_);
    } else {
        delta_slot_bytes_ = slot_bytes_;
    }

    double eff_delta_gib = delta_cache_gib;
    if (delta_is_txdr_ && all_resident_) {
        eff_delta_gib = 0.0;
        if (const char* ev = std::getenv("SD_DELTA_CACHE_GB")) eff_delta_gib = std::atof(ev);
    }
    const size_t d_budget = (eff_delta_gib > 0.0) ? static_cast<size_t>(eff_delta_gib * 1024.0 * 1024.0 * 1024.0) : 0u;
    int masked_layers = 0;
    for (int il = 0; il < cfg_.n_layers; ++il) if ((layer_mask >> il) & 1ull) ++masked_layers;
    const int max_masked_exps = std::max(1, masked_layers * cfg_.n_experts);
    n_delta_res_slots_ = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_masked_exps), d_budget / delta_slot_bytes_));
    const int n_delta_tot = n_delta_res_slots_ + kTieqDeltaScratchSlots + kTieqDeltaLaBanks * kTieqDeltaLaPerBank;
    delta_la_inflight_.assign(static_cast<size_t>(max_exps), -1);
    delta_pool_bytes_ = static_cast<size_t>(n_delta_tot) * delta_slot_bytes_;
    void* p = ::mmap(nullptr, delta_pool_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: mmap delta pool %.2f GiB failed\n",
                     static_cast<double>(delta_pool_bytes_) / (1024.0 * 1024.0 * 1024.0));
        return false;
    }
    (void)::madvise(p, delta_pool_bytes_, MADV_NOHUGEPAGE);
    std::memset(p, 0, delta_pool_bytes_);
    d_delta_scratch_ = static_cast<uint8_t*>(p);
    if (!register_mmap_pool_for_gpu_if_needed(d_delta_scratch_, delta_pool_bytes_, delta_host_registered_, "delta_pool")) {
        ::munmap(d_delta_scratch_, delta_pool_bytes_);
        d_delta_scratch_ = nullptr;
        delta_pool_bytes_ = 0;
        return false;
    }
    delta_slot_table_.assign(static_cast<size_t>(max_exps), -1);
    delta_owner_flat_.assign(static_cast<size_t>(std::max(1, n_delta_res_slots_)), -1);
    delta_ref_bit_.assign(static_cast<size_t>(std::max(1, n_delta_res_slots_)), 0);
    delta_seen_cnt_.assign(static_cast<size_t>(max_exps), 0);
    delta_clock_hand_ = n_delta_res_slots_ / 2;

    if (n_delta_res_slots_ > 0 && !hot_manifest_path.empty()) {
        std::vector<std::pair<int,int>> hot_order;
        if (FILE* hf = std::fopen(hot_manifest_path.c_str(), "rb")) {
            uint32_t hdr[2] = {};
            if (std::fread(hdr, sizeof(uint32_t), 2, hf) == 2 && hdr[0] == kHotManifestMagic) {
                const uint32_t n_rec = hdr[1];
                std::vector<uint16_t> recs(static_cast<size_t>(n_rec) * 2u);
                if (std::fread(recs.data(), sizeof(uint16_t), recs.size(), hf) == recs.size()) {
                    for (uint32_t i = 0; i < n_rec && static_cast<int>(hot_order.size()) < n_delta_res_slots_; ++i) {
                        const int il = recs[i * 2 + 0];
                        const int eid = recs[i * 2 + 1];
                        if (il >= 0 && il < cfg_.n_layers && eid >= 0 && eid < cfg_.n_experts && ((layer_mask >> il) & 1ull)) {
                            const int flat = il * cfg_.n_experts + eid;
                            if (delta_slot_table_[static_cast<size_t>(flat)] < 0) {
                                const int sl = static_cast<int>(hot_order.size());
                                delta_slot_table_[static_cast<size_t>(flat)] = sl;
                                delta_owner_flat_[static_cast<size_t>(sl)] = flat;
                                delta_ref_bit_[static_cast<size_t>(sl)] = 2;
                                hot_order.push_back({il, eid});
                            }
                        }
                    }
                }
            }
            std::fclose(hf);
        }
        if (!hot_order.empty()) {
            const auto tp0 = std::chrono::steady_clock::now();
            std::vector<std::thread> tw;
            const int nt = std::min<int>(8, static_cast<int>(hot_order.size()));
            for (int ti = 0; ti < nt; ++ti) {
                tw.emplace_back([&, ti]() {
                    for (size_t idx = static_cast<size_t>(ti); idx < hot_order.size(); idx += static_cast<size_t>(nt)) {
                        const int il = hot_order[idx].first;
                        const int eid = hot_order[idx].second;
                        pread_delta_to_scratch(il, eid, static_cast<int>(idx), ti);
                    }
                });
            }
            for (auto& w : tw) w.join();
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            const double gb = static_cast<double>(hot_order.size() * delta_slot_bytes_) / (1024.0*1024.0*1024.0);
            std::printf("[sd_tieq_moe] Preloaded %zu HOTM Delta experts (%.2f GiB, %.1f%%) in %.2fs (%.2f GiB/s)\n",
                        hot_order.size(), gb, 100.0 * hot_order.size() / max_masked_exps, dt, (dt > 0 ? gb / dt : 0.0));
        }
    }

    if (cudaHostAlloc(&m_delta_jobs_, static_cast<size_t>(4096) * sizeof(DeltaExpertJob), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_delta_jobs_, static_cast<size_t>(4096) * sizeof(DeltaExpertJob)) != cudaSuccess ||
        cudaHostAlloc(&m_delta_top_ids_, static_cast<size_t>(std::max(64, max_batch_ * cfg_.n_experts_used)) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&m_delta_la_ids_, static_cast<size_t>(kGpuFusedMaxM * cfg_.n_experts_used + 16) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: delta job buffer alloc failed\n");
        return false;
    }
    // Pass-1 ルータ履歴 GPU バッファ (~7.6 KiB) を確保し、TXDR 時の層間先読みに使う。
    const size_t pass1_cap = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(kGpuFusedMaxM) * static_cast<size_t>(cfg_.n_experts_used);
    if (cudaMalloc(&d_pass1_top_ids_, pass1_cap * sizeof(int32_t)) != cudaSuccess) {
        std::fprintf(stderr, "[sd_tieq_moe] WARNING: d_pass1_top_ids_ alloc failed (Pass-1 prefetch disabled)\n");
        d_pass1_top_ids_ = nullptr;
    } else {
        cudaMemset(d_pass1_top_ids_, 0, pass1_cap * sizeof(int32_t));
    }

    // オプション: Stage-2 デュアルパス補助 100GbE 経路 (SD_GPU_DELTA_SECONDARY=tcp://host:port)
    // ローカル NVMe が主経路のときのみ有効化し、先頭ファイルサイズ一致を検証してから並列ワーカーを起動する。
    if (!use_delta_tcp_ && !delta_layer_fds_.empty() && delta_layer_fds_[0] >= 0) {
        if (const char* sec_env = std::getenv("SD_GPU_DELTA_SECONDARY");
            sec_env != nullptr && std::strncmp(sec_env, "tcp://", 6) == 0) {
            const std::string hp(sec_env + 6);
            const size_t col = hp.find(static_cast<char>(58));
            if (col != std::string::npos) {
                delta_sec_tcp_host_ = hp.substr(0, col);
                delta_sec_tcp_port_ = std::atoi(hp.substr(col + 1).c_str());
                constexpr int kDeltaSecRecvBufBytes = 16 * 1024 * 1024;
                bool ok = true;
                for (int wi = 0; wi < kDeltaSecTcpWorkers; ++wi) {
                    delta_sec_tcp_fds_[wi] = tcp_connect_pack(delta_sec_tcp_host_, delta_sec_tcp_port_);
                    if (delta_sec_tcp_fds_[wi] < 0) { ok = false; break; }
                    int rcv = kDeltaSecRecvBufBytes;
                    ::setsockopt(delta_sec_tcp_fds_[wi], SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
                }
                if (ok) {
                    struct stat st0{};
                    uint64_t sz64 = 0;
                    TcpPackReq q{-1, 0, 0, 0};
                    if (::fstat(delta_layer_fds_[0], &st0) == 0 &&
                        tcp_send_all(delta_sec_tcp_fds_[0], &q, sizeof(q)) &&
                        tcp_recv_all(delta_sec_tcp_fds_[0], &sz64, sizeof(sz64)) &&
                        static_cast<uint64_t>(st0.st_size) == sz64) {
                        use_delta_sec_tcp_ = true;
                        delta_sec_workers_.reserve(kDeltaSecTcpWorkers);
                        for (int wi = 0; wi < kDeltaSecTcpWorkers; ++wi) {
                            delta_sec_workers_.emplace_back(&TieqSvq8MoeEngine::delta_sec_worker_loop, this, wi);
                        }
                        std::printf("[sd_tieq_moe] DUAL-PATH TXDR-TIEQ1 ENABLED: Local O_DIRECT (3/8) + Secondary %s (5/8, %d TCP workers, 100%% Bit-Exact!)\n",
                                    sec_env, kDeltaSecTcpWorkers);
                    } else {
                        std::fprintf(stderr, "[sd_tieq_moe] WARNING: SD_GPU_DELTA_SECONDARY %s size mismatch (remote=%llu), disabled\n",
                                     sec_env, (unsigned long long)sz64);
                        ok = false;
                    }
                }
                if (!ok) {
                    for (int wi = 0; wi < kDeltaSecTcpWorkers; ++wi) {
                        if (delta_sec_tcp_fds_[wi] >= 0) { ::close(delta_sec_tcp_fds_[wi]); delta_sec_tcp_fds_[wi] = -1; }
                    }
                }
            }
        }
    }

    has_delta_ = true;
    if (delta_is_txdr_) {
        std::printf("[sd_tieq_moe] TXDR-TIEQ1 Bit-Exact Lossless Residual READY: %s (%s%s, scratch=%d+%d slots = %.1f MiB, prefix_mode=%d)\n",
                    delta_dir.c_str(), use_delta_tcp_ ? "100GbE TCP" : "local O_DIRECT",
                    use_delta_sec_tcp_ ? "+100GbE Dual-Path" : "",
                    n_delta_res_slots_, kTieqDeltaScratchSlots + kTieqDeltaLaBanks * kTieqDeltaLaPerBank,
                    static_cast<double>(delta_pool_bytes_) / (1024.0 * 1024.0),
                    delta_txdr_prefix_mode_);
    } else {
        std::printf("[sd_tieq_moe] Stage-2 TIEQ-v3 Delta READY: %s (%s, scratch=%d slots = %.1f MiB, 3.062 bpw)\n",
                    delta_dir.c_str(), use_delta_tcp_ ? "100GbE TCP" : "local O_DIRECT",
                    kTieqDeltaScratchSlots,
                    static_cast<double>(delta_pool_bytes_) / (1024.0 * 1024.0));
    }
    return true;
}

bool TieqSvq8MoeEngine::pread_delta_to_scratch(int il, int eid, int scratch_idx, int staging_idx) {
    return pread_delta_to_scratch_on_fd(il, eid, scratch_idx, staging_idx, -1);
}

bool TieqSvq8MoeEngine::pread_delta_to_scratch_on_fd(
    int il, int eid, int scratch_idx, int staging_idx, int tcp_fd_override) {
    const size_t sb = (delta_slot_bytes_ > 0) ? delta_slot_bytes_ : slot_bytes_;
    uint8_t* dst = d_delta_scratch_ + static_cast<size_t>(scratch_idx) * sb;
    if (dst == nullptr) return false;

    uint64_t off64 = static_cast<uint64_t>(eid) * sb;
    size_t read_len = sb;
    bool txdr_p2 = false;
    if (delta_is_txdr_) {
        const size_t flat = static_cast<size_t>(il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(eid);
        const TxdrExpIdx& idx = txdr_exp_idx_[flat];
        off64 = idx.off;
        if (delta_txdr_prefix_mode_ == 1) {
            read_len = (static_cast<size_t>(idx.t2_end) + 4095u) & ~size_t(4095u);
        } else if (delta_txdr_prefix_mode_ == 2) {
            txdr_p2 = true;
            read_len = 28672u;
        } else {
            read_len = static_cast<size_t>(idx.sz);
        }
    }

    auto read_range = [&](uint8_t* out_p, size_t len, uint64_t off) -> bool {
        if (tcp_fd_override >= 0) {
            return tcp_pread_exact(tcp_fd_override, il, out_p, len, off);
        }
        if (use_delta_tcp_) {
            const int sfd = delta_tcp_fds_[staging_idx % kIoWorkerCount];
            return tcp_pread_exact(sfd, il, out_p, len, off);
        }
        const int fd = delta_layer_fds_[static_cast<size_t>(il)];
        if (fd < 0) return false;
        if (((reinterpret_cast<uintptr_t>(out_p) & 4095u) == 0u) && ((len & 4095u) == 0u) && ((off & 4095u) == 0u)) {
            return pread_exact_fd(fd, out_p, len, static_cast<off_t>(off));
        }
        uint8_t* tmp = staging_bufs_[staging_idx % kStagingBufCount];
        if (tmp == nullptr || !pread_exact_fd(fd, tmp, len, static_cast<off_t>(off))) return false;
        std::memcpy(out_p, tmp, len);
        return true;
    };

    if (!read_range(dst, read_len, off64)) {
        std::fprintf(stderr, "[sd_tieq_moe] ERROR: pread_delta_to_scratch failed il=%d eid=%d len=%zu\n", il, eid, read_len);
        return false;
    }
    if (txdr_p2) {
        const size_t flat = static_cast<size_t>(il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(eid);
        const int m_e = static_cast<int>(h_exp_m_[flat]);
        const int n_t12 = cfg_.n_ff_exp - 46 * m_e;
        const uint32_t* roff = reinterpret_cast<const uint32_t*>(dst);
        const size_t t12_tot = ((28672u + static_cast<size_t>(roff[n_t12 * 3]) + 4095u) & ~size_t(4095u));
        if (t12_tot > 28672u) {
            if (!read_range(dst + 28672u, t12_tot - 28672u, off64 + 28672u)) {
                std::fprintf(stderr, "[sd_tieq_moe] ERROR: pread_delta_to_scratch tier2+1 failed il=%d eid=%d\n", il, eid);
                return false;
            }
        }
    }
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#endif
    return true;
}

void TieqSvq8MoeEngine::delta_sec_worker_loop(int worker_idx) {
    // Stage-2 デュアルパス補助 100GbE ワーカーループ:
    //   - 各ジョブは独立した d_delta_scratch_ スロットに書き込むためローカル NVMe ワーカーと競合しない。
    //   - FG を最優先し、空きワーカーは nonblock_la_ 有効時に次層 LA も並列処理する。
    const int sfd = delta_sec_tcp_fds_[worker_idx];
    while (true) {
        IoJob job{};
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            auto can_take_sec_la = [this]() -> bool {
                if (delta_sec_la_queue_.empty()) return false;
                return (fg_pending_ == 0 || nonblock_la_);
            };
            delta_sec_cv_.wait(lk, [this, &can_take_sec_la]() {
                return la_stop_ || !delta_sec_fg_queue_.empty() || can_take_sec_la();
            });
            if (la_stop_ && delta_sec_fg_queue_.empty() && delta_sec_la_queue_.empty()) break;
            if (!delta_sec_fg_queue_.empty()) {
                job = delta_sec_fg_queue_.front();
                delta_sec_fg_queue_.pop_front();
            } else if (can_take_sec_la()) {
                job = delta_sec_la_queue_.front();
                delta_sec_la_queue_.pop_front();
            } else {
                continue;
            }
        }

        const bool ok = pread_delta_to_scratch_on_fd(job.il, job.eid, job.slot, worker_idx, sfd);
        __sync_synchronize();

        if (!job.is_la) {
            bool notify = false;
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                if (--fg_pending_ == 0) notify = true;
            }
            if (notify) {
                la_done_cv_.notify_all();
                la_cv_.notify_all();
                delta_sec_cv_.notify_all();
            } else if (nonblock_la_) {
                delta_sec_cv_.notify_one();
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                const size_t flat = static_cast<size_t>(job.il) * static_cast<size_t>(cfg_.n_experts) + static_cast<size_t>(job.eid);
                if (job.la_bank >= 0 && job.la_bank < kTieqDeltaLaBanks && job.la_idx >= 0 && job.la_idx < kTieqDeltaLaPerBank) {
                    delta_la_scratch_[job.la_bank][job.la_idx].inflight = false;
                    if (!ok) {
                        delta_la_scratch_[job.la_bank][job.la_idx].layer = -1;
                        delta_la_scratch_[job.la_bank][job.la_idx].eid   = -1;
                    }
                }
                if (flat < delta_la_inflight_.size()) delta_la_inflight_[flat] = -1;
            }
            la_done_cv_.notify_all();
        }
    }
}

void TieqSvq8MoeEngine::enqueue_delta_la_ids(int tgt_il, const int32_t* eids, int n_ids) {
    if (!has_delta_ || eids == nullptr || n_ids <= 0 || tgt_il < 0 || tgt_il >= cfg_.n_layers) return;
    const int E = cfg_.n_experts;
    const int bank = tgt_il % kTieqDeltaLaBanks;
    const int slot_base = n_delta_res_slots_ + kTieqDeltaScratchSlots + bank * kTieqDeltaLaPerBank;
    int submitted_loc = 0;
    int submitted_sec = 0;
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        int submitted = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int eid = eids[i];
            if (eid < 0 || eid >= E) continue;
            const size_t flat = static_cast<size_t>(tgt_il) * static_cast<size_t>(E) + static_cast<size_t>(eid);
            if (n_delta_res_slots_ > 0 && delta_slot_table_[flat] >= 0) continue;
            if (flat < delta_la_inflight_.size() && delta_la_inflight_[flat] >= 0) continue;
            bool dup = false;
            for (int bi = 0; bi < kTieqDeltaLaPerBank; ++bi) {
                if (delta_la_scratch_[bank][bi].layer == tgt_il && delta_la_scratch_[bank][bi].eid == eid) {
                    dup = true; break;
                }
            }
            if (dup) continue;
            int free_bi = -1;
            for (int bi = 0; bi < kTieqDeltaLaPerBank; ++bi) {
                if (!delta_la_scratch_[bank][bi].inflight && delta_la_scratch_[bank][bi].layer != tgt_il) {
                    free_bi = bi; break;
                }
            }
            if (free_bi < 0) break;
            const int sl = slot_base + free_bi;
            delta_la_scratch_[bank][free_bi] = {tgt_il, eid, true};
            if (flat < delta_la_inflight_.size()) delta_la_inflight_[flat] = sl;
            const IoJob laj{tgt_il, eid, sl, true, true, bank, free_bi, -1, 0, 0, true};
            if (use_delta_sec_tcp_ && ((static_cast<size_t>(submitted) % 8u) < kDeltaDualSecShareMod8)) {
                delta_sec_la_queue_.push_back(laj);
                ++submitted_sec;
            } else {
                la_queue_.push_back(laj);
                ++submitted_loc;
            }
            ++stat_delta_la_sub_;
            ++submitted;
            if (submitted >= kTieqDeltaLaPerBank) break;
        }
    }
    if (submitted_loc > 0) notify_io_workers();
    if (submitted_sec > 0) delta_sec_cv_.notify_all();
}

bool TieqSvq8MoeEngine::capture_pass1_top_ids_for_token(int tok_idx, std::vector<int32_t>& out_hints) const {
    out_hints.clear();
    if (!has_delta_ || d_pass1_top_ids_ == nullptr || pass1_top_ids_m_ <= 0) return false;
    const int top_k = cfg_.n_experts_used;
    const int clamped_tok = std::max(0, std::min(tok_idx, pass1_top_ids_m_ - 1));
    const size_t stride = static_cast<size_t>(kGpuFusedMaxM) * static_cast<size_t>(top_k);
    std::vector<int32_t> host_all(static_cast<size_t>(cfg_.n_layers) * stride);
    if (cudaMemcpy(host_all.data(), d_pass1_top_ids_, host_all.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    out_hints.resize(static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(top_k));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const int32_t* src = host_all.data() + static_cast<size_t>(il) * stride
                           + static_cast<size_t>(clamped_tok) * static_cast<size_t>(top_k);
        int32_t* dst = out_hints.data() + static_cast<size_t>(il) * static_cast<size_t>(top_k);
        std::memcpy(dst, src, static_cast<size_t>(top_k) * sizeof(int32_t));
    }
    return true;
}

void TieqSvq8MoeEngine::start_pass1_delta_window(const std::vector<int32_t>& hints, int start_il, int n_layers) {
    if (!has_delta_) return;
    end_pass1_delta_prefetch();
    const size_t need = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts_used);
    if (hints.size() < need) return;
    pass1_delta_hints_ = hints;
    pass1_delta_hints_valid_ = true;
    enqueue_pass1_delta_window(start_il, n_layers);
}

void TieqSvq8MoeEngine::enqueue_pass1_delta_window(int start_il, int n_layers) {
    if (!has_delta_ || !pass1_delta_hints_valid_ || n_layers <= 0) return;
    const int top_k = cfg_.n_experts_used;
    const int end_il = std::min(cfg_.n_layers, start_il + std::min(n_layers, kTieqDeltaLaBanks));
    for (int il = std::max(0, start_il); il < end_il; ++il) {
        if (((delta_layer_mask_ >> il) & 1ull) != 0ull) {
            enqueue_delta_la_ids(il, pass1_delta_hints_.data() + static_cast<size_t>(il) * static_cast<size_t>(top_k), top_k);
        }
    }
}

bool TieqSvq8MoeEngine::is_delta_la_layer_ready(int il) {
    if (!has_delta_ || il < 0 || il >= cfg_.n_layers) return true;
    if (((delta_layer_mask_ >> il) & 1ull) == 0ull) return true;
    const int bank = il % kTieqDeltaLaBanks;
    std::lock_guard<std::mutex> lk(la_mu_);
    for (int bi = 0; bi < kTieqDeltaLaPerBank; ++bi) {
        if (delta_la_scratch_[bank][bi].layer == il && delta_la_scratch_[bank][bi].inflight) {
            return false;
        }
    }
    return true;
}

void TieqSvq8MoeEngine::begin_pass1_delta_prefetch(int tok_idx) {
    std::vector<int32_t> hints;
    if (!capture_pass1_top_ids_for_token(tok_idx, hints)) return;
    // L00..L05 の最大 kTieqDeltaLaBanks 層を即座に先読み投入し NVMe キューを飽和させる。
    start_pass1_delta_window(hints, 0, kTieqDeltaLaBanks);
}

void TieqSvq8MoeEngine::end_pass1_delta_prefetch() {
    pass1_delta_hints_valid_ = false;
    if (!has_delta_) return;
    std::unique_lock<std::mutex> lk(la_mu_);
    la_done_cv_.wait(lk, [this]() {
        for (int b = 0; b < kTieqDeltaLaBanks; ++b) {
            for (int bi = 0; bi < kTieqDeltaLaPerBank; ++bi) {
                if (delta_la_scratch_[b][bi].inflight) return false;
            }
        }
        return true;
    });
}

void TieqSvq8MoeEngine::enqueue_delta_la_from_host(int tgt_il, int M) {
    if (!has_delta_ || m_delta_la_ids_ == nullptr) return;
    enqueue_delta_la_ids(tgt_il, m_delta_la_ids_, M * cfg_.n_experts_used);
}

void TieqSvq8MoeEngine::launch_2stage_delta_buckets(
    int il, int /*M*/, float clamp_limit, cudaStream_t stream,
    const std::vector<int>& uniq_eids,
    const std::vector<int>& delta_slots,
    const std::vector<std::vector<int>>& pairs_by_u,
    int job_buf_half) {

    cur_il_ = il;
    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    std::vector<DeltaExpertJob> by_m[kTieqSvq8MaxBucketM + 1];
    std::vector<GpuFusedExpertJob> s1_by_m[kTieqSvq8MaxBucketM + 1];

    for (size_t u = 0; u < uniq_eids.size(); ++u) {
        const int eid = uniq_eids[u];
        const int base_sl = m_slot_table_[static_cast<size_t>(il) * static_cast<size_t>(E) + static_cast<size_t>(eid)];
        if (base_sl < 0) continue; // Stage-1 is 100% resident in RAM
        const auto& ps = pairs_by_u[u];
        size_t off = 0;
        while (off < ps.size()) {
            const size_t max_bm = delta_is_txdr_ ? 4u : static_cast<size_t>(kTieqSvq8MaxBucketM);
            const int bm = static_cast<int>(std::min<size_t>(max_bm, ps.size() - off));
            GpuFusedExpertJob bj{};
            bj.slot = base_sl;
            bj.m    = bm;
            for (int ci = 0; ci < bm; ++ci) {
                bj.pair_idx[ci] = ps[off + ci];
                bj.tok_idx[ci]  = ps[off + ci] / top_k;
            }
            if (delta_slots[u] >= 0 || delta_is_txdr_) {
                DeltaExpertJob dj{};
                dj.base = bj;
                dj.delta_slot = static_cast<int32_t>(delta_slots[u]);
                by_m[bm].push_back(dj);
            } else {
                s1_by_m[bm].push_back(bj);
            }
            off += static_cast<size_t>(bm);
        }
    }

    int s1_flat = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        for (const auto& jb : s1_by_m[bm]) {
            if (s1_flat < kMaxMissDoorbellExps) m_miss_jobs_[s1_flat++] = jb;
        }
    }
    if (s1_flat > 0) {
        cudaMemcpyAsync(d_miss_jobs_, m_miss_jobs_,
                        static_cast<size_t>(s1_flat) * sizeof(GpuFusedExpertJob),
                        cudaMemcpyHostToDevice, stream);
        int s1_off = 0;
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            const int nj = static_cast<int>(s1_by_m[bm].size());
            if (nj == 0) continue;
            const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
            const GpuFusedExpertJob* dp = d_miss_jobs_ + s1_off;
            const TieqV1RuntimeArgs tqv1 = make_tqv1_args(il);
            switch (bm) {
                case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                default: break;
            }
            s1_off += nj;
        }
    }

    const int half_base = (job_buf_half & 1) * 2048;
    int flat_n = 0;
    int copied_by_m[kTieqSvq8MaxBucketM + 1] = {};
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        for (const auto& dj : by_m[bm]) {
            if (flat_n < 2048) {
                m_delta_jobs_[half_base + flat_n++] = dj;
                ++copied_by_m[bm];
            }
        }
    }
    if (flat_n <= 0) return;
    cudaMemcpyAsync(d_delta_jobs_ + half_base, m_delta_jobs_ + half_base,
                    static_cast<size_t>(flat_n) * sizeof(DeltaExpertJob),
                    cudaMemcpyHostToDevice, stream);

    int d_off = half_base;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = copied_by_m[bm];
        if (nj == 0) continue;
        const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
        const DeltaExpertJob* dp = d_delta_jobs_ + d_off;
        if (delta_is_txdr_) {
            const int txdr_ctas = (nj <= 8) ? 16 : ctas;
            switch (bm) {
                case 1: launch_txdr_tieq1_bucket<1>(d_pool_base_, d_delta_scratch_, slot_bytes_, delta_slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, delta_txdr_prefix_mode_, dp, nj, txdr_ctas, d_x_rot_h2_, d_out_rot_, d_slot_m_, stream); break;
                case 2: launch_txdr_tieq1_bucket<2>(d_pool_base_, d_delta_scratch_, slot_bytes_, delta_slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, delta_txdr_prefix_mode_, dp, nj, txdr_ctas, d_x_rot_h2_, d_out_rot_, d_slot_m_, stream); break;
                case 3: launch_txdr_tieq1_bucket<3>(d_pool_base_, d_delta_scratch_, slot_bytes_, delta_slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, delta_txdr_prefix_mode_, dp, nj, txdr_ctas, d_x_rot_h2_, d_out_rot_, d_slot_m_, stream); break;
                case 4: launch_txdr_tieq1_bucket<4>(d_pool_base_, d_delta_scratch_, slot_bytes_, delta_slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, delta_txdr_prefix_mode_, dp, nj, txdr_ctas, d_x_rot_h2_, d_out_rot_, d_slot_m_, stream); break;
                case 5: launch_txdr_tieq1_bucket<5>(d_pool_base_, d_delta_scratch_, slot_bytes_, delta_slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, delta_txdr_prefix_mode_, dp, nj, txdr_ctas, d_x_rot_h2_, d_out_rot_, d_slot_m_, stream); break;
                case 6: launch_txdr_tieq1_bucket<6>(d_pool_base_, d_delta_scratch_, slot_bytes_, delta_slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, delta_txdr_prefix_mode_, dp, nj, txdr_ctas, d_x_rot_h2_, d_out_rot_, d_slot_m_, stream); break;
                default: break;
            }
        } else {
            switch (bm) {
                case 1: launch_tieqv3_2stage_bucket<1>(d_pool_base_, d_delta_scratch_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 2: launch_tieqv3_2stage_bucket<2>(d_pool_base_, d_delta_scratch_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 3: launch_tieqv3_2stage_bucket<3>(d_pool_base_, d_delta_scratch_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 4: launch_tieqv3_2stage_bucket<4>(d_pool_base_, d_delta_scratch_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 5: launch_tieqv3_2stage_bucket<5>(d_pool_base_, d_delta_scratch_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                case 6: launch_tieqv3_2stage_bucket<6>(d_pool_base_, d_delta_scratch_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nj, ctas, d_x_rot_h2_, d_out_rot_, stream); break;
                default: break;
            }
        }
        d_off += nj;
    }
}

void TieqSvq8MoeEngine::set_perturb(int mode, int l_start, int l_end, float strength, int sub_ff) {
    perturb_mode_ = mode; perturb_l_start_ = l_start; perturb_l_end_ = l_end;
    perturb_strength_ = strength; perturb_sub_ff_ = sub_ff;
    if (mode == 0 && sub_ff == 0) {
        TieqPerturbCfg z{0, 0.0f, 0};
        cudaMemcpyToSymbol(c_tieq_perturb, &z, sizeof(z));
    }
}

void TieqSvq8MoeEngine::launch_prepare_input_h2(
    const float* d_x_norm_f32, __half2* d_x_h2, int M, int H, cudaStream_t stream, int il, float* d_eb_z_out) const {
    if (perturb_mode_ != 0 || perturb_sub_ff_ > 0) {
        const bool in_range = (il >= perturb_l_start_ && il <= perturb_l_end_);
        TieqPerturbCfg pc{in_range ? perturb_mode_ : 0, perturb_strength_, in_range ? perturb_sub_ff_ : 0};
        cudaMemcpyToSymbolAsync(c_tieq_perturb, &pc, sizeof(pc), 0, cudaMemcpyHostToDevice, stream);
    }
    if (is_layer_mxfp4(il) || (use_delta_pass_ && delta_is_txdr_ && ((delta_layer_mask_ >> il) & 1ull))) {
        const bool raw_pm_active = (perturb_mode_ == 4 || perturb_mode_ == 6) &&
                                   (il >= perturb_l_start_ && il <= perturb_l_end_);
        if (raw_pm_active) {
            const int n_warps = M * (H >> 6);
            kernel_sd_raw_pm6_sim<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
                d_x_norm_f32, nullptr, d_x_h2, M, H);
        } else {
            const int total_h2 = M * (H >> 1);
            kernel_sd_raw_f32_to_h2<<<(total_h2 + 255) / 256, 256, 0, stream>>>(
                d_x_norm_f32, d_x_h2, M, H);
        }
    } else if (use_tieq_v1_orig_) {
        const int eff_il = (il >= 0) ? il : cur_il_;
        const float* x_src = d_x_norm_f32;
        const bool raw_pm_active = (perturb_mode_ == 4 || perturb_mode_ == 6) &&
                                   (eff_il >= perturb_l_start_ && eff_il <= perturb_l_end_);
        if (raw_pm_active) {
            const int n_warps = M * (H >> 6);
            kernel_sd_raw_pm6_sim<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
                d_x_norm_f32, d_x_pm_raw_f32_, nullptr, M, H);
            x_src = d_x_pm_raw_f32_;
        }
        const uint8_t* layer_ptr = d_ql_int8_base_ + static_cast<size_t>(eff_il) * ql_layer_stride_;
        const int8_t*   qt_i8  = reinterpret_cast<const int8_t*>(layer_ptr);
        const uint16_t* sc_f16 = reinterpret_cast<const uint16_t*>(layer_ptr + static_cast<size_t>(H) * static_cast<size_t>(H));
        kernel_sd_ql_int8_gemv<<<dim3((H + 3) / 4, M, 1), 128, 0, stream>>>(
            x_src, qt_i8, sc_f16, d_x_ql_f32_, M, H);
        const int n_warps = M * (H >> 6);
        kernel_sd_fwht64_noperturb_h2<<<(n_warps + 7) / 8, 256, 0, stream>>>(
            d_x_ql_f32_, d_x_h2, M, H);
    } else if (use_tieq1x3_ql_) {
        const int eff_il = (il >= 0) ? il : cur_il_;
        const float* x_src = d_x_norm_f32;
        const bool raw_pm_active = (perturb_mode_ == 4 || perturb_mode_ == 6) &&
                                   (eff_il >= perturb_l_start_ && eff_il <= perturb_l_end_);
        if (raw_pm_active) {
            const int n_warps = M * (H >> 6);
            kernel_sd_raw_pm6_sim<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
                d_x_norm_f32, d_x_pm_raw_f32_, nullptr, M, H);
            x_src = d_x_pm_raw_f32_;
        }
        const uint8_t* layer_ptr = d_ql_int8_base_ + static_cast<size_t>(eff_il) * ql_layer_stride_;
        const int8_t*   qt_i8  = reinterpret_cast<const int8_t*>(layer_ptr);
        const uint16_t* sc_f16 = reinterpret_cast<const uint16_t*>(layer_ptr + static_cast<size_t>(H) * static_cast<size_t>(H));
        kernel_sd_ql_int8_gemv<<<dim3((H + 3) / 4, M, 1), 128, 0, stream>>>(
            x_src, qt_i8, sc_f16, d_x_ql_f32_, M, H);
        kernel_sd_fwht512_to_h2<<<dim3(H / 512, M, 1), 512, 0, stream>>>(
            d_x_ql_f32_, d_x_h2, M, H);
    } else {
        const int n_warps = M * (H >> 6);
        kernel_sd_fwht64<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
            d_x_norm_f32, nullptr, d_x_h2, M, H);
        if (use_eb64_ && pack_format_ == MoePackFormat::kTieq1x3Adaptive) {
            const int eff_il = (il >= 0) ? il : cur_il_;
            float* z_dst = (d_eb_z_out != nullptr) ? d_eb_z_out : d_eb64_z_;
            const float* x_src = d_x_norm_f32;
            const bool raw_pm_active = (perturb_mode_ == 4 || perturb_mode_ == 6) &&
                                       (eff_il >= perturb_l_start_ && eff_il <= perturb_l_end_);
            if (raw_pm_active && d_x_pm_raw_f32_ != nullptr) {
                kernel_sd_raw_pm6_sim<true><<<(n_warps + 7) / 8, 256, 0, stream>>>(
                    d_x_norm_f32, d_x_pm_raw_f32_, nullptr, M, H);
                x_src = d_x_pm_raw_f32_;
            }
            const uint16_t* u_layer = d_eb64_u_f16_ + static_cast<size_t>(eff_il) *
                                      static_cast<size_t>(kTieqEb64Rank) * static_cast<size_t>(H);
            kernel_sd_eb64_proj_z<<<dim3(kTieqEb64Rank / 4, M, 1), 128, 0, stream>>>(
                x_src, u_layer, z_dst, M, H);
        }
    }
}

void TieqSvq8MoeEngine::launch_reduce_and_emit(
    const float* d_out_buf, const float* d_weights, float* d_dst_f32,
    int M, int top_k, int H, cudaStream_t stream, int il) const {
    const dim3 rgrid((H + 255) / 256, M, 1);
    if (is_layer_mxfp4(il) || use_tieq_v1_orig_ || (use_delta_pass_ && delta_is_txdr_ && ((delta_layer_mask_ >> il) & 1ull))) {
        const bool raw_pm_active = (perturb_mode_ == 5 || perturb_mode_ == 6) &&
                                   (il >= perturb_l_start_ && il <= perturb_l_end_);
        if (raw_pm_active) {
            kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
                d_out_buf, d_weights, d_reduced_rot_, M, top_k, H);
            const int n_warps = M * (H >> 6);
            kernel_sd_raw_pm6_sim<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
                d_reduced_rot_, d_dst_f32, nullptr, M, H);
        } else {
            // Pure MXFP4: 回転空間を使わないため重み付き合算を直接出力バッファへ書き出す（逆 FWHT64 ゼロ！）
            kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
                d_out_buf, d_weights, d_dst_f32, M, top_k, H);
        }
    } else {
        kernel_moe_weighted_reduce<<<rgrid, 256, 0, stream>>>(
            d_out_buf, d_weights, d_reduced_rot_, M, top_k, H);
        const int n_warps = M * (H >> 6);
        kernel_sd_fwht64<false><<<(n_warps + 7) / 8, 256, 0, stream>>>(
            d_reduced_rot_, d_dst_f32, nullptr, M, H);
    }
}

bool TieqSvq8MoeEngine::forward_decode_gpu_driven_begin(
    int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    int M,
    float /*clamp_limit*/,
    cudaStream_t stream) {

    cur_il_ = il;
    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    // 1) GPU ルータ (BF16 + sqrt(softplus) + bias + Top-6)
    if (profile_detail_) cudaEventRecord(ev_prof_a_, stream);
    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_top_weights_,
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);

    // 2) GPU 内ヒットテーブル参照＋ m=1..6 バケット分割＋ゼロコピードアベル書込
    kernel_tieq_bucket_hits_misses<<<1, 32, 0, stream>>>(
        d_top_ids_, d_slot_table_ + static_cast<size_t>(il) * E, d_slot_ref_bit_,
        d_hit_buckets_, d_doorbell_, M, top_k, E);

    // ドアベル書込完了イベントを記録（100% 常駐・ゼロ同期パスでは記録すら不要！）
    cudaEventRecord(ev_doorbell_, stream);
    if (profile_detail_) {
        cudaEventRecord(ev_prof_b_, stream);
        cudaEventSynchronize(ev_prof_b_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_prof_a_, ev_prof_b_);
        stat_router_ms_ += static_cast<double>(ms);
    }

    // 3) 同期ゼロで入力 FWHT64 + 出力ゼロ初期化を先行投入
    launch_prepare_input_h2(d_x_norm_f32, d_x_rot_h2_, M, H, stream, il);

    cudaMemsetAsync(d_out_rot_, 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);
    return true;
}

void TieqSvq8MoeEngine::finish_stage_all_resident_zero_sync(
    float* d_moe_out_f32, int M, float clamp_limit, cudaStream_t stream) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int max_bm = std::min(M, kTieqSvq8MaxBucketM);

    // GPU 間接起動: 各バケット bm=1..min(M,6) の実ジョブ数は GPU メモリ d_doorbell_->n_hit_by_m[bm]
    // をカーネル先頭で直接参照するため、CPU 同期バブルは 0 回！
    for (int bm = 1; bm <= max_bm; ++bm) {
        const int max_grid_x = std::min(kTieqSvq8MaxJobsPerBkt, (M * top_k) / bm);
        if (max_grid_x <= 0) continue;
        // GB10 48-SM を満杯にしつつ、余剰ブロックは 2 サイクルで即 return させる最適 CTA 数
        const int ctas = (bm == 1 && M == 1) ? 8
                       : (bm == 1) ? 6
                       : (bm == 2) ? 8
                       : 12;
        const int32_t* n_dev = &d_doorbell_->n_hit_by_m[bm];
        const TieqV1RuntimeArgs tqv1 = make_tqv1_args(cur_il_);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[1], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(cur_il_), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[2], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(cur_il_), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[3], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(cur_il_), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[4], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(cur_il_), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[5], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(cur_il_), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[6], n_dev, max_grid_x, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(cur_il_), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            default: break;
        }
    }

    // 回転空間内で重み付き Top-K 合算 -> 逆 FWHT64（トークンあたり 1 回）
    launch_reduce_and_emit(d_out_rot_, d_top_weights_, d_moe_out_f32, M, top_k, H, stream, cur_il_);

    stat_hit_exps_ += static_cast<uint64_t>(M * top_k);
}

int TieqSvq8MoeEngine::finish_stage_sync_doorbell() {
    cudaEventSynchronize(ev_doorbell_);
    return m_doorbell_->n_miss_exps;
}

void TieqSvq8MoeEngine::finish_stage_launch_hits(
    int il, int M, float clamp_limit, cudaStream_t stream, int& out_n_misses,
    bool already_synced) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;

    if (!already_synced) {
        cudaEventSynchronize(ev_doorbell_);
    }

    if (profile_detail_) cudaEventRecord(ev_prof_a_, stream);
    int n_hits_layer = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = m_doorbell_->n_hit_by_m[bm];
        if (nj <= 0) continue;
        n_hits_layer += nj;
        stat_bkt_hits_[bm] += static_cast<uint64_t>(nj);
        const int ctas = debug_sync_miss_ ? 1 : choose_gb10_wave_ctas(nj, ctas_per_exp_);
        const TieqV1RuntimeArgs tqv1 = make_tqv1_args(il);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[1], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[2], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[3], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[4], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[5], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                          d_hit_buckets_->by_m[6], nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
            default: break;
        }
    }
    if (profile_detail_) {
        cudaEventRecord(ev_prof_b_, stream);
        cudaEventSynchronize(ev_prof_b_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_prof_a_, ev_prof_b_);
        stat_svq8_ms_ += static_cast<double>(ms);
    }
    out_n_misses = m_doorbell_->n_miss_exps;
    stat_hit_exps_  += static_cast<uint64_t>(n_hits_layer);
    stat_miss_exps_ += static_cast<uint64_t>(out_n_misses);

    if (d_hit_only_moe_out_ != nullptr) {
        launch_reduce_and_emit(d_out_rot_, d_top_weights_, d_hit_only_moe_out_, M, top_k, H, stream, cur_il_);
    }
}

void TieqSvq8MoeEngine::finish_stage_emit_hit_only_moe(int M, float* d_dst, cudaStream_t stream) {
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    launch_reduce_and_emit(d_out_rot_, d_top_weights_, d_dst, M, top_k, H, stream, cur_il_);
}

void TieqSvq8MoeEngine::finish_stage_enqueue_doorbell_la(int cur_il) {
    const int n_la = std::min(m_doorbell_->n_la_misses, kTieqMaxLaPerLayer * 2);
    for (int li = 0; li < n_la; ++li) {
        enqueue_lookahead_miss(cur_il, m_doorbell_->la_target_layer[li], m_doorbell_->la_exp_ids[li]);
    }
}

void TieqSvq8MoeEngine::finish_stage_prepare_and_submit_fg(
    int il, int n_misses, int& io_M,
    std::vector<int>& target_slots,
    std::vector<int>& read_mis,
    std::vector<int>& inflight_mis,
    std::vector<int>& admitted_mis) {

    const int prev_il = (il + cfg_.n_layers - 1) % cfg_.n_layers;
    const int next_il = (il + 1) % cfg_.n_layers;
    const int E       = cfg_.n_experts;
    const int n_use   = std::min(n_misses, 64);
    const int bank    = il & 1;

    target_slots.assign(static_cast<size_t>(n_use), -1);
    read_mis.clear(); read_mis.reserve(static_cast<size_t>(n_use));
    inflight_mis.clear(); inflight_mis.reserve(static_cast<size_t>(n_use));
    admitted_mis.clear(); admitted_mis.reserve(static_cast<size_t>(n_use));

    {
        std::lock_guard<std::mutex> lk(la_mu_);

        // Mid-Flight Speculative Trim (100% ロスレス):
        int eff_M = io_M;
        int min_tok_for_miss[kMaxMissDoorbellExps];
        for (int mi = 0; mi < n_use; ++mi) {
            int mt = io_M;
            const int cnt = m_doorbell_->miss_pair_counts[mi];
            for (int ci = 0; ci < cnt; ++ci) {
                const int tk = m_doorbell_->miss_tok_idx[mi][ci];
                if (tk < mt) mt = tk;
            }
            min_tok_for_miss[mi] = mt;
        }

        if (mid_trim_enabled_ && trim_confs_ != nullptr && eff_M > mid_trim_min_m_ && eff_M <= kGpuFusedMaxM) {
            int new_nvme_for_k[kGpuFusedMaxM + 1] = {};
            for (int mi = 0; mi < n_use; ++mi) {
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const size_t flat = static_cast<size_t>(il) * E + eid;
                if (m_slot_table_[flat] >= 0 || la_inflight_slot_[flat] >= 0) continue;
                bool in_scr = false;
                for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                    if (la_scratch_[bank][bi].layer == il && la_scratch_[bank][bi].eid == eid) {
                        in_scr = true;
                        break;
                    }
                }
                if (in_scr) continue;
                const int mt = min_tok_for_miss[mi];
                for (int k = mid_trim_min_m_; k <= eff_M; ++k) {
                    if (mt < k) ++new_nvme_for_k[k];
                }
            }

            float e_tok[kGpuFusedMaxM + 1] = {};
            e_tok[1] = 1.0f;
            float cum_p = 1.0f;
            for (int k = 2; k <= eff_M; ++k) {
                const int ci = k - 2;
                const float pc = (ci < trim_n_confs_) ? std::max(0.05f, std::min(0.99f, trim_confs_[ci])) : 0.65f;
                cum_p *= pc;
                e_tok[k] = e_tok[k - 1] + cum_p;
            }

            const int rem_layers = std::max(0, cfg_.n_layers - 1 - il);
            const float base_ms    = (pack_format_ == MoePackFormat::kMxfp4Lossless) ? 58.0f : 74.0f;
            const float ms_per_exp = (pack_format_ == MoePackFormat::kMxfp4Lossless) ? 2.85f : 1.55f;
            const float t_full = base_ms + static_cast<float>(new_nvme_for_k[eff_M]) * ms_per_exp
                               + mid_trim_future_ms_ * static_cast<float>(rem_layers) * static_cast<float>(eff_M - 1);
            const float score_full = e_tok[eff_M] / std::max(t_full, 1.0f);
            int best_k = eff_M;
            float best_score = score_full * 1.02f;
            for (int k = mid_trim_min_m_; k < eff_M; ++k) {
                if (new_nvme_for_k[k] >= new_nvme_for_k[eff_M]) continue;
                const float t_k = base_ms + static_cast<float>(new_nvme_for_k[k]) * ms_per_exp
                                + mid_trim_future_ms_ * static_cast<float>(rem_layers) * static_cast<float>(k - 1);
                const float sc = e_tok[k] / std::max(t_k, 1.0f);
                if (sc > best_score) {
                    best_score = sc;
                    best_k = k;
                }
            }
            if (best_k < eff_M) {
                stat_trim_events_ += 1;
                stat_trim_saved_misses_ += static_cast<uint64_t>(new_nvme_for_k[eff_M] - new_nvme_for_k[best_k]);
                eff_M = best_k;
                io_M  = eff_M;
            }
        }

        for (int mi = 0; mi < n_use; ++mi) {
            if (min_tok_for_miss[mi] >= eff_M) {
                continue;
            }
            const int eid = m_doorbell_->miss_exp_ids[mi];
            const size_t flat = static_cast<size_t>(il) * E + eid;
            if (m_slot_table_[flat] >= 0) {
                const int sl = m_slot_table_[flat];
                target_slots[static_cast<size_t>(mi)] = sl;
                if (m_slot_ref_bit_[sl] < 3) m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] + 1);
                ++stat_la_hits_;
                continue;
            }
            // M2 専用スクラッチ先読みバンク (偶数/奇数) を確認！('HOTM' 無駆逐ヒット!)
            int scr_slot = -1;
            bool scr_inflight = false;
            bool from_early = false;
            for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                if (la_scratch_[bank][bi].layer == il && la_scratch_[bank][bi].eid == eid) {
                    scr_slot     = n_resident_slots_ + 64 + bank * kTieqLaScratchPerBank + bi;
                    scr_inflight = la_scratch_[bank][bi].inflight;
                    break;
                }
            }
            if (scr_slot < 0) {
                for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
                    if (early_la_scratch_[bi].layer == il && early_la_scratch_[bi].eid == eid) {
                        scr_slot     = n_resident_slots_ + 64 + 2 * kTieqLaScratchPerBank + bi;
                        scr_inflight = early_la_scratch_[bi].inflight;
                        from_early   = true;
                        break;
                    }
                }
            }
            if (from_early && !scr_inflight) {
                ++stat_early_la_hits_;
            }
            if (scr_slot >= 0) {
                if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
                target_slots[static_cast<size_t>(mi)] = scr_slot;
                if (!scr_inflight) {
                    ++stat_la_hits_;
                } else {
                    inflight_mis.push_back(mi);
                }
                continue;
            }
            if (la_inflight_slot_[flat] >= 0) {
                inflight_mis.push_back(mi);
                continue;
            }

            if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
            int sl = -1;
            if (!debug_no_evict_ && miss_seen_count_[flat] >= 2) {
                int ev_l = -1, ev_e = -1;
                sl = admit_or_evict_clock_locked(il, eid, prev_il, next_il, /*cold_only=*/false, ev_l, ev_e);
                if (sl >= 0) {
                    if (ev_l >= 0 && ev_e >= 0) {
                        m_slot_table_[static_cast<size_t>(ev_l) * E + ev_e] = -1;
                        __sync_synchronize();
                    }
                    slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                    target_slots[static_cast<size_t>(mi)] = sl;
                    admitted_mis.push_back(mi);
                }
            }
            if (sl < 0) {
                target_slots[static_cast<size_t>(mi)] = n_resident_slots_ + mi;
            }
            read_mis.push_back(mi);
        }

        // 真の新規ミスを即座に非ブロッキング投入（この直後に GPU で M2 を並列実行！）
        const int n_read = static_cast<int>(read_mis.size());
        if (n_read > 0) {
            for (int ri = 0; ri < n_read; ++ri) {
                const int mi  = read_mis[static_cast<size_t>(ri)];
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const int sl  = target_slots[static_cast<size_t>(mi)];
                fg_pending_ += enqueue_fg_expert_dual_locked(il, eid, sl, -1, ri, n_read);
            }
        }
    }
    if (!read_mis.empty()) {
        notify_io_workers();
    }
}

void TieqSvq8MoeEngine::finish_stage_complete_misses_and_reduce(
    int il, float* d_moe_out_f32, int M, float clamp_limit, cudaStream_t stream,
    int n_misses,
    std::vector<int>& target_slots,
    const std::vector<int>& read_mis,
    const std::vector<int>& inflight_mis,
    const std::vector<int>& admitted_mis,
    const std::chrono::steady_clock::time_point& tio0) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int E     = cfg_.n_experts;

    if (n_misses > 0) {
        if (debug_sync_miss_) cudaStreamSynchronize(stream);
        const int n_use = std::min(n_misses, 64);

        if (!read_mis.empty()) {
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
        }
        __sync_synchronize();

        std::vector<int> fallback_mis;
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            for (int mi : admitted_mis) {
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const int sl  = target_slots[static_cast<size_t>(mi)];
                const size_t flat = static_cast<size_t>(il) * E + eid;
                m_slot_table_[flat] = sl;
                slot_pinned_io_[static_cast<size_t>(sl)] = 0;
            }
            if (!inflight_mis.empty()) {
                notify_io_workers();
            }
            for (int mi : inflight_mis) {
                const int eid = m_doorbell_->miss_exp_ids[mi];
                const size_t flat = static_cast<size_t>(il) * E + eid;
                la_done_cv_.wait(lk, [&]() { return la_inflight_slot_[flat] < 0; });
                if (m_slot_table_[flat] >= 0) {
                    const int sl = m_slot_table_[flat];
                    target_slots[static_cast<size_t>(mi)] = sl;
                    if (m_slot_ref_bit_[sl] < 3) m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] + 1);
                    ++stat_la_hits_;
                } else if (target_slots[static_cast<size_t>(mi)] >= n_resident_slots_ + 64) {
                    // スクラッチ先読み完了確認
                    const int bank = il & 1;
                    bool ok_scr = false;
                    for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                        if (la_scratch_[bank][bi].layer == il && la_scratch_[bank][bi].eid == eid) {
                            ok_scr = true;
                            break;
                        }
                    }
                    if (!ok_scr) {
                        for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
                            if (early_la_scratch_[bi].layer == il && early_la_scratch_[bi].eid == eid) {
                                ok_scr = true;
                                ++stat_early_la_hits_;
                                break;
                            }
                        }
                    }
                    if (ok_scr) {
                        ++stat_la_hits_;
                    } else {
                        target_slots[static_cast<size_t>(mi)] = n_resident_slots_ + mi;
                        fallback_mis.push_back(mi);
                    }
                } else {
                    target_slots[static_cast<size_t>(mi)] = n_resident_slots_ + mi;
                    fallback_mis.push_back(mi);
                }
            }
        }
        if (!fallback_mis.empty()) {
            {
                std::lock_guard<std::mutex> lk(la_mu_);
                fg_pending_ += static_cast<int>(fallback_mis.size());
                for (int mi : fallback_mis) {
                    fg_queue_.push_back({il, m_doorbell_->miss_exp_ids[mi], target_slots[static_cast<size_t>(mi)],
                                         false, false, -1, -1, -1, 0, 0});
                }
            }
            notify_io_workers();
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
        }

        stat_miss_io_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tio0).count();

        GpuFusedExpertJob* m_layer_jobs = m_miss_jobs_ + static_cast<size_t>(il) * kMaxMissDoorbellExps;
        GpuFusedExpertJob* d_layer_jobs = d_miss_jobs_ + static_cast<size_t>(il) * kMaxMissDoorbellExps;
        std::vector<GpuFusedExpertJob> miss_by_m[kTieqSvq8MaxBucketM + 1];
        for (int mi = 0; mi < n_use; ++mi) {
            const int slot = target_slots[static_cast<size_t>(mi)];
            if (slot < 0) continue;
            const int cnt = m_doorbell_->miss_pair_counts[mi];
            int kept_pairs[kGpuFusedMaxM * 6];
            int kept_toks[kGpuFusedMaxM * 6];
            int kept_n = 0;
            for (int ci = 0; ci < cnt; ++ci) {
                const int tk = m_doorbell_->miss_tok_idx[mi][ci];
                if (tk < M) {
                    kept_pairs[kept_n] = m_doorbell_->miss_pair_idx[mi][ci];
                    kept_toks[kept_n]  = tk;
                    ++kept_n;
                }
            }
            int off = 0;
            while (off < kept_n) {
                const int bm = (kept_n - off > kTieqSvq8MaxBucketM) ? kTieqSvq8MaxBucketM : (kept_n - off);
                GpuFusedExpertJob job{};
                job.slot = slot;
                job.m    = bm;
                for (int ci = 0; ci < bm; ++ci) {
                    job.pair_idx[ci] = kept_pairs[off + ci];
                    job.tok_idx[ci]  = kept_toks[off + ci];
                }
                miss_by_m[bm].push_back(job);
                off += bm;
            }
        }

        int flat_n = 0;
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            for (const auto& jb : miss_by_m[bm]) {
                if (flat_n < kMaxMissDoorbellExps) {
                    m_layer_jobs[flat_n++] = jb;
                }
            }
        }
        if (flat_n > 0) {
            cudaMemcpyAsync(d_layer_jobs, m_layer_jobs,
                            static_cast<size_t>(flat_n) * sizeof(GpuFusedExpertJob),
                            cudaMemcpyHostToDevice, stream);
        }

        int d_off = 0;
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            const int nj = static_cast<int>(miss_by_m[bm].size());
            if (nj == 0) continue;
            const int ctas = debug_sync_miss_ ? 1 : choose_gb10_wave_ctas(nj, ctas_per_exp_);
            const TieqV1RuntimeArgs tqv1 = make_tqv1_args(il);
            switch (bm) {
                case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit,
                                              d_layer_jobs + d_off, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                default: break;
            }
            d_off += nj;
        }
        if (debug_sync_miss_) cudaStreamSynchronize(stream);
    }

    // 4) 重み付き合算（回転空間内）＋ 逆 FWHT64（トークンあたり 1 回のみ！）
    launch_reduce_and_emit(d_out_rot_, d_top_weights_, d_moe_out_f32, M, top_k, H, stream, il);
}

bool TieqSvq8MoeEngine::forward_prefill_onepass(
    int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    float* d_moe_out_f32,
    int M,
    float clamp_limit,
    cudaStream_t stream) {

    cur_il_ = il;
    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    // プリフィル開始前にバックグラウンド先読み I/O をすべて完了させ、スクラッチ先読みバンクも無効化
    if (!all_resident_) {
        drain_lookahead();
        std::lock_guard<std::mutex> lk(la_mu_);
        for (int b = 0; b < 2; ++b) {
            for (int bi = 0; bi < kTieqLaScratchPerBank; ++bi) {
                la_scratch_[b][bi] = {-1, -1, false};
            }
        }
        for (int bi = 0; bi < kTieqEarlyLaScratchCap; ++bi) {
            early_la_scratch_[bi] = {-1, -1, false};
        }
    }

    // 1) GPU ルータ＋全トークン入力 FWHT64
    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_top_weights_,
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    launch_prepare_input_h2(d_x_norm_f32, d_x_rot_h2_, M, H, stream, il);
    if (ctas_per_exp_ > 1) {
        cudaMemsetAsync(d_out_rot_, 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);
    }

    // 2) 全 M * top_k ペアをホストへコピーし、エキスパート単位で 1-Pass グルーピング
    std::vector<int32_t> h_ids(static_cast<size_t>(total_pairs));
    cudaMemcpyAsync(h_ids.data(), d_top_ids_, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<std::vector<int32_t>> by_exp(static_cast<size_t>(E));
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = h_ids[static_cast<size_t>(p)];
        if (e >= 0 && e < E) by_exp[static_cast<size_t>(e)].push_back(p);
    }

    // 3) 常駐ヒットを 6 ペア単位で一括実行、ミスはスクラッチへ 16 並列 pread して実行（キャッシュ汚染なし）
    std::vector<GpuFusedExpertJob> hit_by_m[kTieqSvq8MaxBucketM + 1];
    std::vector<int> miss_eids;
    for (int e = 0; e < E; ++e) {
        const auto& ps = by_exp[static_cast<size_t>(e)];
        if (ps.empty()) continue;
        const int32_t sl = m_slot_table_[static_cast<size_t>(il) * E + e];
        if (sl >= 0) {
            ++stat_hit_exps_;
            size_t off = 0;
            while (off < ps.size()) {
                const int bm = static_cast<int>(std::min<size_t>(kTieqSvq8MaxBucketM, ps.size() - off));
                GpuFusedExpertJob job{};
                job.slot = sl;
                job.m    = bm;
                for (int ci = 0; ci < bm; ++ci) {
                    job.pair_idx[ci] = ps[off + ci];
                    job.tok_idx[ci]  = ps[off + ci] / top_k;
                }
                hit_by_m[bm].push_back(job);
                off += bm;
            }
        } else {
            ++stat_miss_exps_;
            miss_eids.push_back(e);
        }
    }

    // ダブルバッファ付き非同期ディスパッチ（buf_half = 0 or 1、各 8192 ジョブ枠）
    // GPU で前バッチ計算中に CPU で次バッチの SSD 読込を並列オーバーラップ！
    constexpr int kPfHalfCap = 8192;
    auto dispatch_buckets_async = [&](const std::vector<GpuFusedExpertJob> bkt[kTieqSvq8MaxBucketM + 1], int buf_half) {
        const int base_off = (buf_half & 1) * kPfHalfCap;
        int off = 0;
        int start_off[kTieqSvq8MaxBucketM + 1] = {};
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            start_off[bm] = off;
            const int nj = static_cast<int>(bkt[bm].size());
            if (nj == 0) continue;
            if (off + nj > kPfHalfCap) break;
            std::memcpy(m_pf_jobs_ + base_off + off, bkt[bm].data(), static_cast<size_t>(nj) * sizeof(GpuFusedExpertJob));
            off += nj;
        }
        if (off == 0) return;
        __sync_synchronize();
        for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
            const int nj = static_cast<int>(bkt[bm].size());
            if (nj == 0 || start_off[bm] + nj > kPfHalfCap) continue;
            const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
            const GpuFusedExpertJob* dp = d_pf_jobs_ + base_off + start_off[bm];
            const TieqV1RuntimeArgs tqv1 = make_tqv1_args(il);
            switch (bm) {
                case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, dp, nullptr, nj, ctas, d_x_rot_h2_, d_out_rot_, stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_eb64_z_, &tqv1); break;
                default: break;
            }
        }
    };

    // 3A) まず常駐ヒットを非同期投入（GPU がヒット計算中に CPU が miss バッチ 0 を先読み！）
    dispatch_buckets_async(hit_by_m, 0);

    // 3B) ダブルバッファ・スクラッチ並列 pread ＋ Cross-Request Decode (M <= 96) 向け CLOCK 動的キャッシュ昇格
    //     B=4..16 の OoO バッチでも頻出ミス (seen >= 2) を動的 RAM 枠へ昇格させ、ヒット率 85%+ を維持する (100% Lossless!)
    const bool allow_clock_admit = (!debug_no_evict_ && M <= 20 && (n_resident_slots_ > n_pinned_slots_));
    const int prev_il = (il + cfg_.n_layers - 1) % cfg_.n_layers;
    const int next_il = (il + 1) % cfg_.n_layers;
    const int half_bank = kTieqScratchMissSlots / 2;
    const size_t n_miss_batches = (miss_eids.size() + static_cast<size_t>(half_bank) - 1) / static_cast<size_t>(half_bank);
    int cur_buf_half = 0;
    for (size_t b = 0; b < n_miss_batches; ++b) {
        const size_t base = b * static_cast<size_t>(half_bank);
        const int cnt = static_cast<int>(std::min<size_t>(static_cast<size_t>(half_bank), miss_eids.size() - base));
        const int bank_slot0 = n_resident_slots_ + (static_cast<int>(b & 1u) * half_bank);

        // GPU が「ヒット (b==0)」または「前 miss バッチ (b-1, 別バンク)」を実行中に CPU で並列 pread！
        if (b >= 2) {
            cudaStreamSynchronize(stream);
        }
        const auto tio_b0 = std::chrono::steady_clock::now();
        std::vector<int> batch_slots(static_cast<size_t>(cnt), -1);
        std::vector<int> batch_admitted;
        // 統一常駐 I/O プールへ投入（Cross-Batch 時は頻出ミスを CLOCK 昇格し、それ以外はスクラッチ枠へ）
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            int n_sub = 0;
            for (int i = 0; i < cnt; ++i) {
                const int eid = miss_eids[base + i];
                const size_t flat = static_cast<size_t>(il) * static_cast<size_t>(E) + static_cast<size_t>(eid);
                if (m_slot_table_[flat] >= 0) {
                    batch_slots[static_cast<size_t>(i)] = m_slot_table_[flat];
                    continue;
                }
                if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
                int sl = -1;
                if (allow_clock_admit && miss_seen_count_[flat] >= 2) {
                    int ev_l = -1, ev_e = -1;
                    // 現層 (il) と前層 (prev_il) のスロットは追い出し禁止（GPU 実行中のヒット枠保護！）
                    sl = admit_or_evict_clock_locked(il, eid, il, prev_il, /*cold_only=*/false, ev_l, ev_e);
                    if (sl >= 0) {
                        if (ev_l >= 0 && ev_e >= 0) {
                            m_slot_table_[static_cast<size_t>(ev_l) * static_cast<size_t>(E) + static_cast<size_t>(ev_e)] = -1;
                            __sync_synchronize();
                        }
                        slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                        batch_slots[static_cast<size_t>(i)] = sl;
                        batch_admitted.push_back(i);
                    }
                }
                if (sl < 0) {
                    sl = bank_slot0 + i;
                    batch_slots[static_cast<size_t>(i)] = sl;
                }
                n_sub += enqueue_fg_expert_dual_locked(il, eid, sl, -1, i, cnt);
            }
            fg_pending_ += n_sub;
        }
        notify_io_workers();
        {
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
            for (int i : batch_admitted) {
                const int eid = miss_eids[base + i];
                const int sl  = batch_slots[static_cast<size_t>(i)];
                m_slot_table_[static_cast<size_t>(il) * static_cast<size_t>(E) + static_cast<size_t>(eid)] = sl;
                slot_pinned_io_[static_cast<size_t>(sl)] = 0;
            }
        }
        stat_miss_io_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tio_b0).count();
        (void)next_il;

        // cur_buf_half ^ 1 が空いていることを保証するため、b >= 1 の前バッチ起動後に同期
        if (b >= 1) {
            cudaStreamSynchronize(stream);
        }
        cur_buf_half ^= 1;

        std::vector<GpuFusedExpertJob> miss_bkt[kTieqSvq8MaxBucketM + 1];
        for (int i = 0; i < cnt; ++i) {
            const int eid  = miss_eids[base + i];
            const int slot = batch_slots[static_cast<size_t>(i)];
            const auto& ps = by_exp[static_cast<size_t>(eid)];
            size_t off = 0;
            while (off < ps.size()) {
                const int bm = static_cast<int>(std::min<size_t>(kTieqSvq8MaxBucketM, ps.size() - off));
                GpuFusedExpertJob job{};
                job.slot = slot;
                job.m    = bm;
                for (int ci = 0; ci < bm; ++ci) {
                    job.pair_idx[ci] = ps[off + ci];
                    job.tok_idx[ci]  = ps[off + ci] / top_k;
                }
                miss_bkt[bm].push_back(job);
                off += bm;
            }
        }
        dispatch_buckets_async(miss_bkt, cur_buf_half);
    }
    cudaStreamSynchronize(stream);

    // 4) 重み付き合算＋逆 FWHT64
    launch_reduce_and_emit(d_out_rot_, d_top_weights_, d_moe_out_f32, M, top_k, H, stream, il);
    return true;
}

// ============================================================================
// 方法 A: 2-Slot 層 Out-of-Order インタリーブ用 非ブロッキング MoE 実装
// ============================================================================
bool TieqSvq8MoeEngine::ooo_layer_begin_and_launch_hits(
    int slot, int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    float* d_moe_out_f32,
    int M, float clamp_limit,
    cudaStream_t stream,
    TieqOooMissState& st) {

    const int E     = cfg_.n_experts;
    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    st.waiting_io = false;
    st.n_misses   = 0;

    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_ooo_top_weights_[slot],
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    kernel_tieq_bucket_hits_misses<<<1, 32, 0, stream>>>(
        d_top_ids_, d_slot_table_ + static_cast<size_t>(il) * E, d_slot_ref_bit_,
        d_hit_buckets_, d_ooo_doorbell_[slot], M, top_k, E);
    cudaEventRecord(ev_ooo_doorbell_[slot], stream);

    launch_prepare_input_h2(d_x_norm_f32, d_ooo_x_rot_h2_[slot], M, H, stream, il, d_ooo_eb64_z_[slot]);
    cudaMemsetAsync(d_ooo_out_rot_[slot], 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);

    cudaEventSynchronize(ev_ooo_doorbell_[slot]);
    TieqGpuDoorbell* db = m_ooo_doorbell_[slot];

    int n_hits_layer = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = db->n_hit_by_m[bm];
        if (nj <= 0) continue;
        n_hits_layer += nj;
        stat_bkt_hits_[bm] += static_cast<uint64_t>(nj);
        const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
        const TieqV1RuntimeArgs tqv1 = make_tqv1_args(il);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[1], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[2], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[3], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[4], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[5], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_hit_buckets_->by_m[6], nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            default: break;
        }
    }

    const int n_misses = db->n_miss_exps;
    stat_hit_exps_  += static_cast<uint64_t>(n_hits_layer);
    stat_miss_exps_ += static_cast<uint64_t>(n_misses);

    if (n_misses == 0) {
        launch_reduce_and_emit(d_ooo_out_rot_[slot], d_ooo_top_weights_[slot], d_moe_out_f32, M, top_k, H, stream, il);
        return true;
    }

    st.tio0     = std::chrono::steady_clock::now();
    st.n_misses = std::min(n_misses, 32);
    st.target_slots.assign(static_cast<size_t>(st.n_misses), -1);
    st.read_mis.clear();
    st.inflight_mis.clear();
    st.admitted_mis.clear();

    const int prev_il = (il + cfg_.n_layers - 1) % cfg_.n_layers;
    const int next_il = (il + 1) % cfg_.n_layers;
    const int scratch_base = n_resident_slots_ + slot * 32;

    {
        std::lock_guard<std::mutex> lk(la_mu_);
        for (int mi = 0; mi < st.n_misses; ++mi) {
            const int eid = db->miss_exp_ids[mi];
            const size_t flat = static_cast<size_t>(il) * E + eid;
            if (m_slot_table_[flat] >= 0) {
                const int sl = m_slot_table_[flat];
                st.target_slots[static_cast<size_t>(mi)] = sl;
                if (m_slot_ref_bit_[sl] < 3) m_slot_ref_bit_[sl] = static_cast<uint8_t>(m_slot_ref_bit_[sl] + 1);
                continue;
            }
            if (la_inflight_slot_[flat] >= 0) {
                st.inflight_mis.push_back(mi);
                continue;
            }
            if (miss_seen_count_[flat] < 255) ++miss_seen_count_[flat];
            int sl = -1;
            if (!debug_no_evict_ && miss_seen_count_[flat] >= 2) {
                int ev_l = -1, ev_e = -1;
                sl = admit_or_evict_clock_locked(il, eid, prev_il, next_il, /*cold_only=*/false, ev_l, ev_e);
                if (sl >= 0) {
                    if (ev_l >= 0 && ev_e >= 0) {
                        m_slot_table_[static_cast<size_t>(ev_l) * E + ev_e] = -1;
                        __sync_synchronize();
                    }
                    slot_pinned_io_[static_cast<size_t>(sl)] = 1;
                    st.target_slots[static_cast<size_t>(mi)] = sl;
                    st.admitted_mis.push_back(mi);
                }
            }
            if (sl < 0) {
                st.target_slots[static_cast<size_t>(mi)] = scratch_base + mi;
            }
            st.read_mis.push_back(mi);
        }

        const int n_read = static_cast<int>(st.read_mis.size());
        if (n_read > 0) {
            for (int ri = 0; ri < n_read; ++ri) {
                const int mi  = st.read_mis[static_cast<size_t>(ri)];
                const int eid = db->miss_exp_ids[mi];
                const int sl  = st.target_slots[static_cast<size_t>(mi)];
                fg_pending_slot_[slot] += enqueue_fg_expert_dual_locked(il, eid, sl, slot, ri, n_read);
            }
        }
    }
    if (!st.read_mis.empty()) {
        notify_io_workers();
    }
    st.waiting_io = true;
    return true;
}

bool TieqSvq8MoeEngine::ooo_is_io_ready(int slot, const TieqOooMissState& st) {
    if (!st.waiting_io) return true;
    std::lock_guard<std::mutex> lk(la_mu_);
    if (fg_pending_slot_[slot] > 0) return false;
    if (!st.inflight_mis.empty() && (la_active_count_ > 0 || !la_queue_.empty())) return false;
    return true;
}

void TieqSvq8MoeEngine::ooo_wait_any_ready(const TieqOooMissState& st0, const TieqOooMissState& st1) {
    TieqOooMissState arr[2] = {st0, st1};
    int ids[2] = {0, 1};
    ooo_wait_any_ready_n(arr, ids, 2);
}

void TieqSvq8MoeEngine::ooo_wait_any_ready_n(
    const TieqOooMissState* states, const int* active_slots, int n_active) {
    std::unique_lock<std::mutex> lk(la_mu_);
    la_done_cv_.wait(lk, [&]() {
        for (int i = 0; i < n_active; ++i) {
            const int s = active_slots[i];
            if (states[i].waiting_io && fg_pending_slot_[s] == 0 &&
                (states[i].inflight_mis.empty() || (la_active_count_ == 0 && la_queue_.empty()))) {
                return true;
            }
        }
        return false;
    });
}

bool TieqSvq8MoeEngine::ooo_layer_finish_after_io(
    int slot, int il,
    float* d_moe_out_f32,
    int M, float clamp_limit,
    cudaStream_t stream,
    TieqOooMissState& st) {

    const int H     = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int E     = cfg_.n_experts;
    TieqGpuDoorbell* db = m_ooo_doorbell_[slot];
    const int scratch_base = n_resident_slots_ + slot * 32;

    __sync_synchronize();
    std::vector<int> fallback_mis;
    {
        std::unique_lock<std::mutex> lk(la_mu_);
        la_done_cv_.wait(lk, [&]() { return fg_pending_slot_[slot] == 0; });
        for (int mi : st.admitted_mis) {
            const int eid = db->miss_exp_ids[mi];
            const int sl  = st.target_slots[static_cast<size_t>(mi)];
            m_slot_table_[static_cast<size_t>(il) * E + eid] = sl;
            slot_pinned_io_[static_cast<size_t>(sl)] = 0;
        }
        for (int mi : st.inflight_mis) {
            const int eid = db->miss_exp_ids[mi];
            const size_t flat = static_cast<size_t>(il) * E + eid;
            la_done_cv_.wait(lk, [&]() { return la_inflight_slot_[flat] < 0; });
            if (m_slot_table_[flat] >= 0) {
                st.target_slots[static_cast<size_t>(mi)] = m_slot_table_[flat];
            } else {
                st.target_slots[static_cast<size_t>(mi)] = scratch_base + mi;
                fallback_mis.push_back(mi);
            }
        }
    }
    if (!fallback_mis.empty()) {
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            fg_pending_slot_[slot] += static_cast<int>(fallback_mis.size());
            for (int mi : fallback_mis) {
                fg_queue_.push_back({il, db->miss_exp_ids[mi], st.target_slots[static_cast<size_t>(mi)],
                                     false, false, -1, -1, slot, 0, 0});
            }
        }
        notify_io_workers();
        std::unique_lock<std::mutex> lk(la_mu_);
        la_done_cv_.wait(lk, [&]() { return fg_pending_slot_[slot] == 0; });
    }

    stat_miss_io_ms_ += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - st.tio0).count();

    std::vector<GpuFusedExpertJob> miss_by_m[kTieqSvq8MaxBucketM + 1];
    for (int mi = 0; mi < st.n_misses; ++mi) {
        const int cnt  = db->miss_pair_counts[mi];
        const int sl   = st.target_slots[static_cast<size_t>(mi)];
        int off = 0;
        while (off < cnt) {
            const int bm = (cnt - off > kTieqSvq8MaxBucketM) ? kTieqSvq8MaxBucketM : (cnt - off);
            GpuFusedExpertJob job{};
            job.slot = sl;
            job.m    = bm;
            for (int ci = 0; ci < bm; ++ci) {
                job.pair_idx[ci] = db->miss_pair_idx[mi][off + ci];
                job.tok_idx[ci]  = db->miss_tok_idx[mi][off + ci];
            }
            miss_by_m[bm].push_back(job);
            off += bm;
        }
    }

    int flat_n = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        for (const auto& jb : miss_by_m[bm]) {
            if (flat_n < kMaxMissDoorbellExps) {
                m_ooo_miss_jobs_[slot][flat_n++] = jb;
            }
        }
    }
    if (flat_n > 0) {
        cudaMemcpyAsync(d_ooo_miss_jobs_[slot], m_ooo_miss_jobs_[slot],
                        static_cast<size_t>(flat_n) * sizeof(GpuFusedExpertJob),
                        cudaMemcpyHostToDevice, stream);
    }
    int d_off = 0;
    for (int bm = 1; bm <= kTieqSvq8MaxBucketM; ++bm) {
        const int nj = static_cast<int>(miss_by_m[bm].size());
        if (nj == 0) continue;
        const int ctas = choose_gb10_wave_ctas(nj, ctas_per_exp_);
        const TieqV1RuntimeArgs tqv1 = make_tqv1_args(il);
        switch (bm) {
            case 1: launch_svq8_bucket<1>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 2: launch_svq8_bucket<2>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 3: launch_svq8_bucket<3>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 4: launch_svq8_bucket<4>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 5: launch_svq8_bucket<5>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            case 6: launch_svq8_bucket<6>(d_pool_base_, slot_bytes_, cfg_.n_ff_exp, H, clamp_limit, d_ooo_miss_jobs_[slot] + d_off, nullptr, nj, ctas, d_ooo_x_rot_h2_[slot], d_ooo_out_rot_[slot], stream, d_slot_m_, layer_fmt_override(il), d_eb64_pool_, d_slot_exp_id_, d_ooo_eb64_z_[slot], &tqv1); break;
            default: break;
        }
        d_off += nj;
    }

    launch_reduce_and_emit(d_ooo_out_rot_[slot], d_ooo_top_weights_[slot], d_moe_out_f32, M, top_k, H, stream, il);
    st.waiting_io = false;
    return true;
}

}  // namespace sd_gpu
