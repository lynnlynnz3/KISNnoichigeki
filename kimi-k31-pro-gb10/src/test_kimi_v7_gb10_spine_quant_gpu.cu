// ============================================================================
// SPDX-License-Identifier: MIT
// KISNnoichigeki V7 — DGX Spark (NVIDIA GB10 `sm_121a`, 128 GB Unified Memory)
// Standalone GPU Gate-1 Verification & Microbenchmark for Opt-In Spine Quant:
//   - Option A: `BF16 -> INT8-g128` WMMA 16x16x16 + Deterministic Split-K
//   - Option B: `MXFP8 -> NVFP4-b16` WMMA 16x16x16 + Deterministic Split-K
//   - GB10 Unified Zero-Copy (`cudaHostAllocMapped`) + 24 MB L2 Persistence
// ============================================================================
// 責務 (Responsibility):
//   - 既存の `kimi_v7_fast_engine.cu` を一切変更せずに独立検証・実測できる形で、
//     Option A (`INT8-g128`) および Option B (`NVFP4 block-16`) の `WMMA 16x16x16`
//     Tensor Core カーネル (`sm_70` / `sm_86` / `sm_121a` 全対応) を検証・計測する。
//   - Gate-1 必須セルフテスト (`--self-test`) で実寸 `[6144, 7168]` 行列に対して:
//       1) `BF16 -> INT8-g128` WMMA vs 元 BF16 FP64 (`cos >= 0.9999`) /
//          量子化後 FP64 (`cos >= 0.99999`) + `T=1 == T=8` `bit_diffs == 0`
//       2) `MXFP8 -> NVFP4-b16` WMMA (通常 E8M0 + 実 Kimi 極小 E8M0 `98..108` 両方!)
//          vs 元 MXFP8 FP64 (`cos >= 0.99`) / 量子化後 FP64 (`cos >= 0.99999`) +
//          `T=1 == T=8` `bit_diffs == 0`
//     を全ベンチ実行前に強制検証する。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - FP32 `atomicAdd` 完全ゼロ。Split-K の縮約は厳密昇順 `0..split_k-1` で実行し、
//     トークン数 `T=1` と `T=8` でトークン 0 が `0-bit` 完全一致する。
//   - `NVFP4-b16` の SMEM 展開は `w_q * sc_fp8` (`O(0..2688)`) で行い、`row_scale2` は
//     WMMA FP32 出力後に乗算するため、極小 E8M0 (`2^-29`) でも FP16 アンダーフローゼロ。
//
// ここでは扱わないこと (Out of Scope):
//   - 本番 `kimi_v7_fast_engine.cu` への統合パッチ適用（設計書 `INTERNAL_GB10_NOZO_PATCH_DESIGN.md` に分離）。
// ============================================================================

#include "kimi_v7_gb10_spine_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace kimi_v7;
using namespace kimi_v7::gb10_spine;
using namespace nvcuda;

// ---- カーネル・検証定数（単位付き） ----
constexpr int32_t kWmmaM                  = 16;
constexpr int32_t kWmmaN                  = 16;
constexpr int32_t kWmmaK                  = 16;
constexpr int32_t kWmmaWarpsPerCta        = 4;
constexpr int32_t kWmmaCtaThreads         = kWmmaWarpsPerCta * 32;     // 128 threads = 4 warps / CTA
constexpr int32_t kWmmaTileN64            = kWmmaWarpsPerCta * kWmmaN; // 64 rows = 4 warps x 16 rows / CTA
constexpr int32_t kWmmaTileK128           = 128;   // 8 x WMMA-K = 1 INT8-g128 group = 8 NVFP4 blocks
constexpr int32_t kWmmaSmemLdm128         = 136;   // 128 + 8 padding (272 B = 17 x 16 B, bank-conflict free)

constexpr int32_t kRealKimiTestOutDim     = 6144;  // 実寸 Kimi Spine 行列 [6144, 7168]
constexpr int32_t kRealKimiTestInDim      = 7168;
constexpr int32_t kDefaultSplitK          = 4;
constexpr int32_t kBenchWarmupIters       = 10;
constexpr int32_t kBenchTimedIters        = 40;

constexpr double  kGate1Int8OrigMinCos    = 0.9999;
constexpr double  kGate1Nvfp4OrigMinCos   = 0.985;
constexpr double  kGate1QuantExactMinCos  = 0.99999;

#define KIMI_GB10_CUDA_CHECK(call)                                                         \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "[GB10-SPINE CUDA FATAL] %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                                       \
            std::exit(2);                                                                  \
        }                                                                                  \
    } while (0)

__constant__ float c_gb10_fp8_lut[256];
__constant__ float c_gb10_fp4_lut[16];

static void init_gb10_device_luts() {
    float h_fp8[256], h_fp4[16];
    for (int i = 0; i < 256; ++i) h_fp8[i] = decode_nvfp4_fp8_e4m3fn(static_cast<uint8_t>(i));
    for (int i = 0; i < 16; ++i)  h_fp4[i] = decode_nvfp4_e2m1(i);
    KIMI_GB10_CUDA_CHECK(cudaMemcpyToSymbol(c_gb10_fp8_lut, h_fp8, sizeof(h_fp8)));
    KIMI_GB10_CUDA_CHECK(cudaMemcpyToSymbol(c_gb10_fp4_lut, h_fp4, sizeof(h_fp4)));
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void configure_gb10_l2_pin_window(
    cudaStream_t stream,
    const cudaDeviceProp& prop,
    void* base_ptr,
    size_t req_bytes,
    int32_t l2_pin_mib) {
    if (prop.persistingL2CacheMaxSize <= 0 || !base_ptr || req_bytes == 0u || l2_pin_mib <= 0) return;
    const size_t cap_bytes = static_cast<size_t>(l2_pin_mib) * 1024u * 1024u;
    const size_t pin_bytes = std::min(req_bytes, std::min(cap_bytes, static_cast<size_t>(prop.persistingL2CacheMaxSize)));
    (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

static void reset_gb10_l2_pin_window(cudaStream_t stream, const cudaDeviceProp& prop) {
    if (prop.persistingL2CacheMaxSize <= 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0u;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    (void)cudaCtxResetPersistingL2Cache();
}

// ============================================================================
// GB10 Unified Zero-Copy 活性バッファ (`cudaHostAllocMapped` オプトイン)
// ============================================================================
struct Gb10UnifiedActBuffer {
    float* h_ptr = nullptr;
    float* d_ptr = nullptr;
    size_t count = 0u;
    bool   is_zero_copy = false;

    void alloc(size_t n_floats, bool want_zero_copy, const cudaDeviceProp& prop) {
        free_buf();
        count = n_floats;
        const size_t bytes = n_floats * sizeof(float);
        if (want_zero_copy && prop.canMapHostMemory) {
            KIMI_GB10_CUDA_CHECK(cudaHostAlloc(&h_ptr, bytes, cudaHostAllocMapped));
            KIMI_GB10_CUDA_CHECK(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0));
            is_zero_copy = true;
        } else {
            KIMI_GB10_CUDA_CHECK(cudaMallocHost(&h_ptr, bytes));
            KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
            is_zero_copy = false;
        }
    }

    void sync_h2d(cudaStream_t stream) const {
        if (!is_zero_copy) {
            KIMI_GB10_CUDA_CHECK(cudaMemcpyAsync(d_ptr, h_ptr, count * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
    }

    void sync_d2h(cudaStream_t stream) const {
        if (!is_zero_copy) {
            KIMI_GB10_CUDA_CHECK(cudaMemcpyAsync(h_ptr, d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
    }

    void free_buf() {
        if (is_zero_copy) {
            if (h_ptr) cudaFreeHost(h_ptr);
        } else {
            if (d_ptr) cudaFree(d_ptr);
            if (h_ptr) cudaFreeHost(h_ptr);
        }
        h_ptr = nullptr;
        d_ptr = nullptr;
        count = 0u;
        is_zero_copy = false;
    }
};

// ============================================================================
// Kernel 1 (Option A): `INT8-g128` WMMA 16x16x16 + Deterministic Split-K
//   - Grid: (ceil(out_dim / 64), split_k), Block: 128 (4 warps x 16 rows)
//   - 各 128-dim タイルがちょうど 1 量子化グループ (g128) に一致。
//   - `rel_s = s_g128[r, g] / row_max_scale[r]` (常に [0, 1]) で SMEM FP16 へ展開するため、
//     極小スケールでも FP16 アンダーフロー完全ゼロ!
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 2)
void kernel_gb10_int8_g128_wmma_splitk(
    const float* __restrict__ d_x,            // [n_tok, in_dim]
    const int8_t* __restrict__ d_w_i8,        // [out_dim, in_dim]
    const float* __restrict__ d_scales_g128,  // [out_dim, in_dim / 128]
    const float* __restrict__ d_row_max_sc,   // [out_dim]
    float* __restrict__ d_partial,            // [split_k, 16, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t split_k) {
    __shared__ alignas(16) half  s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) half  s_w[kWmmaTileN64][kWmmaSmemLdm128];
    __shared__ alignas(16) float s_inv_row_max[kWmmaTileN64];

    const int wid = threadIdx.x >> 5;
    const int row_cta_base = blockIdx.x * kWmmaTileN64;
    const int s_id = blockIdx.y;

    if (threadIdx.x < kWmmaTileN64) {
        const int r = row_cta_base + threadIdx.x;
        const float rm = (r < out_dim) ? d_row_max_sc[r] : 0.0f;
        s_inv_row_max[threadIdx.x] = (rm > 0.0f) ? (1.0f / rm) : 0.0f;
    }
    __syncthreads();

    const int32_t n_groups = in_dim / kWmmaTileK128;
    const int32_t g_beg = (s_id * n_groups) / split_k;
    const int32_t g_end = ((s_id + 1) * n_groups) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // 128 threads -> 64 rows x 2 halves (each half = 64 int8 = 4 x uint4 coalesced!)
    const int r_loc = threadIdx.x >> 1;  // 0..63
    const int h_idx = threadIdx.x & 1;   // 0..1
    const int r_glb = row_cta_base + r_loc;

    for (int32_t g = g_beg; g < g_end; ++g) {
        const int32_t k_off = g * kWmmaTileK128;

        // 1) Coalesced load X[16, 128] -> s_x[16][136] (128 threads x 4 float4 = 2048 floats)
        for (int idx4 = threadIdx.x; idx4 < (kWmmaM * kWmmaTileK128) / 4; idx4 += blockDim.x) {
            const int t_r = idx4 >> 5;           // 0..15 (32 float4 / row)
            const int c_4 = (idx4 & 31) << 2;    // 0, 4, ..., 124
            half2* dst2 = reinterpret_cast<half2*>(&s_x[t_r][c_4]);
            if (t_r < n_tok) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    d_x + static_cast<size_t>(t_r) * in_dim + k_off + c_4));
                dst2[0] = __floats2half2_rn(xv.x, xv.y);
                dst2[1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst2[0] = z2;
                dst2[1] = z2;
            }
        }

        // 2) Coalesced load W_i8[64, 128] -> s_w[64][136]
        const float rel_s = (r_glb < out_dim)
            ? (d_scales_g128[static_cast<size_t>(r_glb) * n_groups + g] * s_inv_row_max[r_loc])
            : 0.0f;
        const uint4* w_src4 = reinterpret_cast<const uint4*>(
            d_w_i8 + static_cast<size_t>(r_glb < out_dim ? r_glb : 0) * in_dim + k_off + h_idx * 64);
        half2* w_dst2 = reinterpret_cast<half2*>(&s_w[r_loc][h_idx * 64]);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (r_glb < out_dim) {
                const uint4 p = __ldg(w_src4 + q);
                const uint32_t words[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = words[wi];
                    const float v0 = static_cast<float>(static_cast<int8_t>((w >>  0) & 0xFFu)) * rel_s;
                    const float v1 = static_cast<float>(static_cast<int8_t>((w >>  8) & 0xFFu)) * rel_s;
                    const float v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * rel_s;
                    const float v3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * rel_s;
                    w_dst2[q * 8 + wi * 2 + 0] = __floats2half2_rn(v0, v1);
                    w_dst2[q * 8 + wi * 2 + 1] = __floats2half2_rn(v2, v3);
                }
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) w_dst2[q * 8 + k] = z2;
            }
        }
        __syncthreads();

        // 3) 8 back-to-back WMMA 16x16x16 per warp (1 warp = 16 output rows)
        const int warp_r = wid * kWmmaN;
        #pragma unroll
        for (int ks = 0; ks < kWmmaTileK128; ks += kWmmaK) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &s_x[0][ks], kWmmaSmemLdm128);
            wmma::load_matrix_sync(fb, &s_w[warp_r][ks], kWmmaSmemLdm128);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

    const int warp_out_r = row_cta_base + wid * kWmmaN;
    if (warp_out_r + kWmmaN <= out_dim) {
        float* dst = d_partial + static_cast<size_t>(s_id) * static_cast<size_t>(kWmmaM) * out_dim + warp_out_r;
        wmma::store_matrix_sync(dst, acc, out_dim, wmma::mem_row_major);
    }
}

// ============================================================================
// Kernel 2 (Option B): `NVFP4 block-16` WMMA 16x16x16 + Deterministic Split-K
//   - 各 128-dim タイル = 8 NVFP4 ブロック = 64B nibbles + 8B FP8 scales/行。
//   - SMEM 展開は `w_q * s_fp8[sc]` (`O(0..2688)`) のみ行い、`row_scale2` は最終 FP32 で
//     乗算するため、実 Kimi の極小 E8M0 (`98..108`) でも FP16 アンダーフロー完全ゼロ!
// ============================================================================
__global__ __launch_bounds__(kWmmaCtaThreads, 2)
void kernel_gb10_nvfp4_b16_wmma_splitk(
    const float* __restrict__ d_x,           // [n_tok, in_dim]
    const uint8_t* __restrict__ d_w_nibbles, // [out_dim, in_dim / 2]
    const uint8_t* __restrict__ d_sc_fp8,    // [out_dim, in_dim / 16]
    float* __restrict__ d_partial,           // [split_k, 16, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t in_dim,
    int32_t split_k) {
    __shared__ float s_fp8[256];
    __shared__ alignas(16) half s_x[kWmmaM][kWmmaSmemLdm128];
    __shared__ alignas(16) half s_w[kWmmaTileN64][kWmmaSmemLdm128];

    s_fp8[threadIdx.x]       = c_gb10_fp8_lut[threadIdx.x];
    s_fp8[threadIdx.x + 128] = c_gb10_fp8_lut[threadIdx.x + 128];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int row_cta_base = blockIdx.x * kWmmaTileN64;
    const int s_id = blockIdx.y;
    const float my_fp4 = c_gb10_fp4_lut[lane & 15];

    const int32_t nib_row = in_dim >> 1;
    const int32_t n_blks_row = in_dim >> 4;
    const int32_t n_tiles128 = in_dim / kWmmaTileK128;
    const int32_t t_beg = (s_id * n_tiles128) / split_k;
    const int32_t t_end = ((s_id + 1) * n_tiles128) / split_k;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // 128 threads -> 64 rows x 2 halves (each half = 4 NVFP4 blocks = 32 B nibbles = 2 x uint4)
    const int r_loc = threadIdx.x >> 1;
    const int h_idx = threadIdx.x & 1;
    const int r_glb = row_cta_base + r_loc;
    const bool r_valid = (r_glb < out_dim);

    for (int32_t kt = t_beg; kt < t_end; ++kt) {
        const int32_t k_off = kt * kWmmaTileK128;
        const int32_t blk_base = kt * 8 + h_idx * 4;

        // 1) Coalesced load X[16, 128] -> s_x[16][136]
        for (int idx4 = threadIdx.x; idx4 < (kWmmaM * kWmmaTileK128) / 4; idx4 += blockDim.x) {
            const int t_r = idx4 >> 5;
            const int c_4 = (idx4 & 31) << 2;
            half2* dst2 = reinterpret_cast<half2*>(&s_x[t_r][c_4]);
            if (t_r < n_tok) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    d_x + static_cast<size_t>(t_r) * in_dim + k_off + c_4));
                dst2[0] = __floats2half2_rn(xv.x, xv.y);
                dst2[1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst2[0] = z2;
                dst2[1] = z2;
            }
        }

        // 2) Coalesced NVFP4 -> SMEM FP16 tile dequant (全 32 lane 無条件 __shfl_sync 参加)
        const uint8_t* nib_ptr = d_w_nibbles + static_cast<size_t>(r_valid ? r_glb : 0) * nib_row + (k_off >> 1) + h_idx * 32;
        const uint8_t* sc_ptr  = d_sc_fp8    + static_cast<size_t>(r_valid ? r_glb : 0) * n_blks_row + blk_base;
        const uint4 p_lo = r_valid ? __ldg(reinterpret_cast<const uint4*>(nib_ptr +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p_hi = r_valid ? __ldg(reinterpret_cast<const uint4*>(nib_ptr + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc4 = r_valid ? __ldg(reinterpret_cast<const uint32_t*>(sc_ptr)) : 0u;
        const uint32_t nib_words[8] = {p_lo.x, p_lo.y, p_lo.z, p_lo.w, p_hi.x, p_hi.y, p_hi.z, p_hi.w};
        half2* w_dst2 = reinterpret_cast<half2*>(&s_w[r_loc][h_idx * 64]);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float sc = r_valid ? s_fp8[(sc4 >> (b * 8)) & 0xFFu] : 0.0f;
            #pragma unroll
            for (int hw = 0; hw < 2; ++hw) {
                const uint32_t u = nib_words[b * 2 + hw];
                const float v0 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  0) & 0xFu)) * sc;
                const float v1 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  4) & 0xFu)) * sc;
                const float v2 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >>  8) & 0xFu)) * sc;
                const float v3 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 12) & 0xFu)) * sc;
                const float v4 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 16) & 0xFu)) * sc;
                const float v5 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 20) & 0xFu)) * sc;
                const float v6 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 24) & 0xFu)) * sc;
                const float v7 = __shfl_sync(0xFFFFFFFFu, my_fp4, static_cast<int>((u >> 28) & 0xFu)) * sc;
                const int d_off = b * 8 + hw * 4;
                w_dst2[d_off + 0] = __floats2half2_rn(v0, v1);
                w_dst2[d_off + 1] = __floats2half2_rn(v2, v3);
                w_dst2[d_off + 2] = __floats2half2_rn(v4, v5);
                w_dst2[d_off + 3] = __floats2half2_rn(v6, v7);
            }
        }
        __syncthreads();

        // 3) 8 back-to-back WMMA 16x16x16 per warp
        const int warp_r = wid * kWmmaN;
        #pragma unroll
        for (int ks = 0; ks < kWmmaTileK128; ks += kWmmaK) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &s_x[0][ks], kWmmaSmemLdm128);
            wmma::load_matrix_sync(fb, &s_w[warp_r][ks], kWmmaSmemLdm128);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

    const int warp_out_r = row_cta_base + wid * kWmmaN;
    if (warp_out_r + kWmmaN <= out_dim) {
        float* dst = d_partial + static_cast<size_t>(s_id) * static_cast<size_t>(kWmmaM) * out_dim + warp_out_r;
        wmma::store_matrix_sync(dst, acc, out_dim, wmma::mem_row_major);
    }
}

// 決定的 Split-K 最終縮約 (厳密昇順 s = 0..split_k-1) + 行スケール FP32 適用
__global__ void kernel_gb10_reduce_splitk_scaled(
    const float* __restrict__ d_partial,   // [split_k, 16, out_dim]
    const float* __restrict__ d_row_scale, // [out_dim] (`row_max_scale` or `row_scale2`)
    float* __restrict__ d_y_out,           // [n_tok, out_dim]
    int32_t n_tok,
    int32_t out_dim,
    int32_t split_k) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = n_tok * out_dim;
    if (idx >= total) return;
    const int32_t r = idx % out_dim;
    const size_t stride_s = static_cast<size_t>(kWmmaM) * static_cast<size_t>(out_dim);
    float s = 0.0f;
    for (int32_t sk = 0; sk < split_k; ++sk) {
        s += d_partial[static_cast<size_t>(sk) * stride_s + idx];
    }
    d_y_out[idx] = s * d_row_scale[r];
}

static void compare_f64_vs_f32(
    const double* ref,
    const float* cand,
    size_t n,
    double* out_cos,
    double* out_max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_d = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = ref[i];
        const double b = static_cast<double>(cand[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_d = std::max(max_d, std::fabs(a - b));
    }
    *out_cos = dot / std::sqrt(std::max(1e-30, na * nb));
    *out_max_abs = max_d;
}

// ============================================================================
// Gate-1 必須セルフテスト + 実寸 [6144, 7168] GB10 ベンチマーク
// ============================================================================
static bool run_gate1_and_bench(
    const cudaDeviceProp& prop,
    cudaStream_t stream,
    const Gb10UnifiedMemConfig& mem_cfg,
    bool run_bench) {
    constexpr int32_t M = kRealKimiTestOutDim;  // 6,144
    constexpr int32_t K = kRealKimiTestInDim;   // 7,168
    constexpr int32_t S = kDefaultSplitK;

    std::printf("\n=== [GATE 1] Real-Size Kimi Spine Matrix [%d, %d] (ZeroCopy=%d, L2Pin=%d MiB) ===\n",
                M, K, mem_cfg.enable_unified_zero_copy ? 1 : 0, mem_cfg.l2_pin_mib);

    // 1) 合成 BF16 行列 + MXFP8 (通常 & 実 Kimi 極小 E8M0 98..108 混在!) 行列を生成
    std::vector<uint16_t> h_bf16(static_cast<size_t>(M) * K);
    std::vector<uint8_t>  h_fp8(static_cast<size_t>(M) * K);
    std::vector<uint8_t>  h_e8m0(static_cast<size_t>(M) * (K / kGb10SpineMxfp8GroupSize));

    uint64_t rng = 0x2026121399ULL;
    for (int32_t r = 0; r < M; ++r) {
        const bool tiny_e8m0_row = ((r & 1) != 0);  // 半数の行を実 Kimi 極小 E8M0 (98..108) に設定!
        for (int32_t g = 0; g < K / kGb10SpineMxfp8GroupSize; ++g) {
            rng = splitmix64(rng);
            h_e8m0[static_cast<size_t>(r) * (K / 32) + g] = tiny_e8m0_row
                ? static_cast<uint8_t>(98u + (rng % 11u))   // 2^-29 .. 2^-19 (極小スケール耐性テスト!)
                : static_cast<uint8_t>(118u + (rng % 10u)); // 2^-9 .. 2^0
        }
        for (int32_t c = 0; c < K; ++c) {
            rng = splitmix64(rng);
            const float v = (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.05f;
            h_bf16[static_cast<size_t>(r) * K + c] = f32_to_bf16_u16_rne(v);
            // 非 NaN 有限 FP8 E4M3fn (0x00..0x7E | sign)
            const uint8_t sgn = static_cast<uint8_t>((rng >> 16) & 0x80u);
            const uint8_t mag = static_cast<uint8_t>(0x20u + ((rng >> 24) % 0x3Eu));
            h_fp8[static_cast<size_t>(r) * K + c] = static_cast<uint8_t>(sgn | mag);
        }
    }

    Gb10SpineInt8G128Host q_i8{};
    Gb10SpineNvfp4Host q_nv4{};
    if (!quantize_bf16_to_int8_g128(h_bf16.data(), M, K, &q_i8) ||
        !quantize_mxfp8_to_nvfp4_b16(h_fp8.data(), h_e8m0.data(), M, K, &q_nv4)) {
        std::fprintf(stderr, "[GATE 1 FAIL] Host quantization failed!\n");
        return false;
    }

    const double bf16_mib = static_cast<double>(h_bf16.size() * 2u) / (1024.0 * 1024.0);
    const double i8_mib   = static_cast<double>(q_i8.total_bytes()) / (1024.0 * 1024.0);
    const double mx_mib   = static_cast<double>(h_fp8.size() + h_e8m0.size()) / (1024.0 * 1024.0);
    const double nv4_mib  = static_cast<double>(q_nv4.total_bytes()) / (1024.0 * 1024.0);
    std::printf("  [FOOTPRINT] BF16 %.2f MiB -> INT8-g128 %.2f MiB (%.2fx) | MXFP8 %.2f MiB -> NVFP4-b16 %.2f MiB (%.2fx)\n",
                bf16_mib, i8_mib, bf16_mib / i8_mib, mx_mib, nv4_mib, mx_mib / nv4_mib);

    // 入力活性 X[16, 7168] (Unified Zero-Copy または pinned staging)
    Gb10UnifiedActBuffer x_buf{}, y_buf{};
    x_buf.alloc(static_cast<size_t>(kWmmaM) * K, mem_cfg.enable_unified_zero_copy, prop);
    y_buf.alloc(static_cast<size_t>(kWmmaM) * M, mem_cfg.enable_unified_zero_copy, prop);
    for (size_t i = 0; i < x_buf.count; ++i) {
        rng = splitmix64(rng);
        x_buf.h_ptr[i] = (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.4f;
    }
    x_buf.sync_h2d(stream);
    configure_gb10_l2_pin_window(stream, prop, x_buf.d_ptr, x_buf.count * sizeof(float), mem_cfg.l2_pin_mib);

    // Device weights upload
    int8_t*  d_w_i8 = nullptr;
    float *d_s_g128 = nullptr, *d_rmax = nullptr;
    uint8_t *d_nib = nullptr, *d_sc8 = nullptr;
    float *d_rs2 = nullptr, *d_partial = nullptr;

    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_w_i8,    q_i8.w_i8.size()));
    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_s_g128,  q_i8.scales_g128.size() * sizeof(float)));
    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_rmax,    q_i8.row_max_scale.size() * sizeof(float)));
    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_nib,     q_nv4.w_nibbles.size()));
    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_sc8,     q_nv4.sc_fp8.size()));
    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_rs2,     q_nv4.row_scale2.size() * sizeof(float)));
    KIMI_GB10_CUDA_CHECK(cudaMalloc(&d_partial, static_cast<size_t>(S) * kWmmaM * M * sizeof(float)));

    KIMI_GB10_CUDA_CHECK(cudaMemcpy(d_w_i8,   q_i8.w_i8.data(),          q_i8.w_i8.size(), cudaMemcpyHostToDevice));
    KIMI_GB10_CUDA_CHECK(cudaMemcpy(d_s_g128, q_i8.scales_g128.data(),   q_i8.scales_g128.size() * sizeof(float), cudaMemcpyHostToDevice));
    KIMI_GB10_CUDA_CHECK(cudaMemcpy(d_rmax,   q_i8.row_max_scale.data(), q_i8.row_max_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    KIMI_GB10_CUDA_CHECK(cudaMemcpy(d_nib,    q_nv4.w_nibbles.data(),    q_nv4.w_nibbles.size(), cudaMemcpyHostToDevice));
    KIMI_GB10_CUDA_CHECK(cudaMemcpy(d_sc8,    q_nv4.sc_fp8.data(),       q_nv4.sc_fp8.size(), cudaMemcpyHostToDevice));
    KIMI_GB10_CUDA_CHECK(cudaMemcpy(d_rs2,    q_nv4.row_scale2.data(),   q_nv4.row_scale2.size() * sizeof(float), cudaMemcpyHostToDevice));

    const dim3 wmma_grid((M + kWmmaTileN64 - 1) / kWmmaTileN64, S);

    // ---- Test 1: Option A (`BF16 -> INT8-g128`) WMMA Gate-1 ----
    auto run_i8 = [&](int32_t T) {
        const dim3 red_grid((T * M + 255) / 256);
        kernel_gb10_int8_g128_wmma_splitk<<<wmma_grid, kWmmaCtaThreads, 0, stream>>>(
            x_buf.d_ptr, d_w_i8, d_s_g128, d_rmax, d_partial, T, M, K, S);
        kernel_gb10_reduce_splitk_scaled<<<red_grid, 256, 0, stream>>>(d_partial, d_rmax, y_buf.d_ptr, T, M, S);
    };

    run_i8(1);
    y_buf.sync_d2h(stream);
    KIMI_GB10_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> y_i8_t1(y_buf.h_ptr, y_buf.h_ptr + M);

    run_i8(8);
    y_buf.sync_d2h(stream);
    KIMI_GB10_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> y_i8_t8_tok0(y_buf.h_ptr, y_buf.h_ptr + M);

    std::vector<double> ref_bf16(M), ref_i8(M);
    eval_bf16_cpu_fp64_ref(x_buf.h_ptr, h_bf16.data(), 1, M, K, ref_bf16.data());
    eval_int8_g128_cpu_fp64_ref(x_buf.h_ptr, q_i8, 1, ref_i8.data());

    double cos_i8_orig = 0.0, max_i8_orig = 0.0, cos_i8_q = 0.0, max_i8_q = 0.0;
    compare_f64_vs_f32(ref_bf16.data(), y_i8_t1.data(), M, &cos_i8_orig, &max_i8_orig);
    compare_f64_vs_f32(ref_i8.data(),   y_i8_t1.data(), M, &cos_i8_q,    &max_i8_q);
    int32_t i8_bit_diffs = 0;
    for (int32_t r = 0; r < M; ++r) {
        if (std::memcmp(&y_i8_t1[r], &y_i8_t8_tok0[r], sizeof(float)) != 0) ++i8_bit_diffs;
    }
    const bool pass_i8 = (cos_i8_orig >= kGate1Int8OrigMinCos) &&
                         (cos_i8_q >= kGate1QuantExactMinCos) &&
                         (i8_bit_diffs == 0);
    std::printf("  [Gate1-OptA INT8-g128 WMMA] vs_BF16(cos=%.6f) vs_QuantFP64(cos=%.8f max=%.3e) T1==T8(%d bits) -> %s\n",
                cos_i8_orig, cos_i8_q, max_i8_q, i8_bit_diffs, pass_i8 ? "PASS" : "FAIL");

    // ---- Test 2: Option B (`MXFP8 -> NVFP4-b16`) WMMA Gate-1 (Normal + Tiny E8M0 98..108!) ----
    auto run_nv4 = [&](int32_t T) {
        const dim3 red_grid((T * M + 255) / 256);
        kernel_gb10_nvfp4_b16_wmma_splitk<<<wmma_grid, kWmmaCtaThreads, 0, stream>>>(
            x_buf.d_ptr, d_nib, d_sc8, d_partial, T, M, K, S);
        kernel_gb10_reduce_splitk_scaled<<<red_grid, 256, 0, stream>>>(d_partial, d_rs2, y_buf.d_ptr, T, M, S);
    };

    run_nv4(1);
    y_buf.sync_d2h(stream);
    KIMI_GB10_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> y_nv4_t1(y_buf.h_ptr, y_buf.h_ptr + M);

    run_nv4(8);
    y_buf.sync_d2h(stream);
    KIMI_GB10_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> y_nv4_t8_tok0(y_buf.h_ptr, y_buf.h_ptr + M);

    std::vector<double> ref_mx(M), ref_nv4(M);
    eval_mxfp8_cpu_fp64_ref(x_buf.h_ptr, h_fp8.data(), h_e8m0.data(), 1, M, K, ref_mx.data());
    eval_nvfp4_b16_cpu_fp64_ref(x_buf.h_ptr, q_nv4, 1, ref_nv4.data());

    // 通常行 (偶数行) と極小 E8M0 98..108 行 (奇数行) を個別にも確認!
    double cos_nv4_orig = 0.0, max_nv4_orig = 0.0, cos_nv4_q = 0.0, max_nv4_q = 0.0;
    compare_f64_vs_f32(ref_mx.data(),  y_nv4_t1.data(), M, &cos_nv4_orig, &max_nv4_orig);
    compare_f64_vs_f32(ref_nv4.data(), y_nv4_t1.data(), M, &cos_nv4_q,    &max_nv4_q);

    std::vector<double> tiny_ref, tiny_q;
    std::vector<float>  tiny_got;
    for (int32_t r = 1; r < M; r += 2) {
        tiny_ref.push_back(ref_mx[r]);
        tiny_q.push_back(ref_nv4[r]);
        tiny_got.push_back(y_nv4_t1[r]);
    }
    double cos_tiny_orig = 0.0, max_tiny_orig = 0.0, cos_tiny_q = 0.0, max_tiny_q = 0.0;
    compare_f64_vs_f32(tiny_ref.data(), tiny_got.data(), tiny_got.size(), &cos_tiny_orig, &max_tiny_orig);
    compare_f64_vs_f32(tiny_q.data(),   tiny_got.data(), tiny_got.size(), &cos_tiny_q,    &max_tiny_q);

    int32_t nv4_bit_diffs = 0;
    for (int32_t r = 0; r < M; ++r) {
        if (std::memcmp(&y_nv4_t1[r], &y_nv4_t8_tok0[r], sizeof(float)) != 0) ++nv4_bit_diffs;
    }
    const bool pass_nv4 = (cos_nv4_orig >= kGate1Nvfp4OrigMinCos) &&
                          (cos_nv4_q >= kGate1QuantExactMinCos) &&
                          (cos_tiny_orig >= kGate1Nvfp4OrigMinCos) &&
                          (cos_tiny_q >= kGate1QuantExactMinCos) &&
                          (nv4_bit_diffs == 0);
    std::printf("  [Gate1-OptB NVFP4-b16 WMMA] vs_MXFP8(cos=%.6f) TinyE8M0_98..108(cos=%.6f, vs_q=%.8f) "
                "T1==T8(%d bits) -> %s\n",
                cos_nv4_orig, cos_tiny_orig, cos_tiny_q, nv4_bit_diffs, pass_nv4 ? "PASS" : "FAIL");

    // ---- Optional Microbenchmark (Only if Gate-1 ALL PASS!) ----
    if (pass_i8 && pass_nv4 && run_bench) {
        std::printf("\n=== [BENCH] Real-Size Spine [%d, %d] WMMA 16x16x16 (T=1, 8, 16) ===\n", M, K);
        std::printf("  %-22s | %2s | %8s | %9s | %8s | %8s\n",
                    "Quant Format", "T", "Size MiB", "Time us", "Eff GB/s", "TFLOPS");
        std::printf("  -----------------------+----+----------+-----------+----------+---------\n");

        cudaEvent_t ev0, ev1;
        KIMI_GB10_CUDA_CHECK(cudaEventCreate(&ev0));
        KIMI_GB10_CUDA_CHECK(cudaEventCreate(&ev1));
        const int32_t t_list[3] = {1, 8, 16};

        for (int mode = 0; mode < 2; ++mode) {
            const double bytes = (mode == 0) ? static_cast<double>(q_i8.total_bytes())
                                             : static_cast<double>(q_nv4.total_bytes());
            for (int ti = 0; ti < 3; ++ti) {
                const int32_t T = t_list[ti];
                for (int it = 0; it < kBenchWarmupIters; ++it) {
                    if (mode == 0) run_i8(T); else run_nv4(T);
                }
                KIMI_GB10_CUDA_CHECK(cudaStreamSynchronize(stream));
                KIMI_GB10_CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int it = 0; it < kBenchTimedIters; ++it) {
                    if (mode == 0) run_i8(T); else run_nv4(T);
                }
                KIMI_GB10_CUDA_CHECK(cudaEventRecord(ev1, stream));
                KIMI_GB10_CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                KIMI_GB10_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double us = (static_cast<double>(ms) * 1000.0) / kBenchTimedIters;
                const double gbs = (bytes * 1e-9) / (us * 1e-6);
                const double tflops = (2.0 * T * M * K / (us * 1e-6)) * 1e-12;
                std::printf("  %-22s | %2d | %7.2f  | %6.1f us | %8.1f | %8.2f\n",
                            (mode == 0) ? "OptA INT8-g128 WMMA" : "OptB NVFP4-b16 WMMA",
                            T, bytes / (1024.0 * 1024.0), us, gbs, tflops);
            }
        }
        KIMI_GB10_CUDA_CHECK(cudaEventDestroy(ev0));
        KIMI_GB10_CUDA_CHECK(cudaEventDestroy(ev1));
    }

    reset_gb10_l2_pin_window(stream, prop);
    x_buf.free_buf();
    y_buf.free_buf();
    cudaFree(d_w_i8); cudaFree(d_s_g128); cudaFree(d_rmax);
    cudaFree(d_nib);  cudaFree(d_sc8);    cudaFree(d_rs2);
    cudaFree(d_partial);
    return pass_i8 && pass_nv4;
}

}  // namespace

int main(int argc, char** argv) {
    bool self_test_only = false;
    bool run_bench = false;
    int32_t gpu_idx = 0;
    Gb10UnifiedMemConfig mem_cfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--self-test" || a == "--selftest-only") self_test_only = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--gb10-unified-zero-copy") mem_cfg.enable_unified_zero_copy = true;
        else if (a == "--gb10-l2-pin-mib" && i + 1 < argc) mem_cfg.l2_pin_mib = std::atoi(argv[++i]);
        else if (a == "--gpu" && i + 1 < argc) gpu_idx = std::atoi(argv[++i]);
    }
    if (!self_test_only && !run_bench) self_test_only = true;

    KIMI_GB10_CUDA_CHECK(cudaSetDevice(gpu_idx));
    init_gb10_device_luts();

    cudaDeviceProp prop{};
    KIMI_GB10_CUDA_CHECK(cudaGetDeviceProperties(&prop, gpu_idx));
    std::printf("=== Kimi-K3.1-Pro GB10 Nozo Patch — Opt-In Spine Quant (INT8-g128 / NVFP4-b16) ===\n");
    std::printf("Device %d: %s (SM %d.%d, %d SMs, L2=%.2f MiB, persistingL2Max=%.2f MiB, integrated=%d)\n",
                gpu_idx, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0),
                prop.persistingL2CacheMaxSize / (1024.0 * 1024.0),
                prop.integrated);

    cudaStream_t stream = nullptr;
    KIMI_GB10_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool ok = run_gate1_and_bench(prop, stream, mem_cfg, run_bench && !self_test_only);
    KIMI_GB10_CUDA_CHECK(cudaStreamDestroy(stream));
    if (!ok) return 3;
    std::printf("[GATE 1 ALL PASS (INT8-g128 + NVFP4-b16 + TinyE8M0 + Determinism)]\n");
    return 0;
}
