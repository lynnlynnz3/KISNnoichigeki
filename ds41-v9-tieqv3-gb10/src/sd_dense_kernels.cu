// ============================================================================
// sd_dense_kernels.cu
//
// 責務 (Responsibility):
//   - Blackwell (sm_121a) 向けクリーンルーム融合カーネル群を実装する：
//       * Q4_K / Q8_0 / Q6_K W-Once コアレスマルチトークン GEMV（M = 1..9）
//       * 融合 Shared Expert（gate + up + clamped SwiGLU）
//       * 融合 mHC（mix + Sinkhorn-20 / pre + RMSNorm + Q8_1 / post）
//       * 融合 Grouped wo_a（8 グループ並列）
//       * GPU 常駐ルータ（BF16 + sqrt(softplus) + bias + Top-K）
//       * GPU 内ヒットテーブル参照＋融合ジョブ生成（miss=0 層で CPU 介入ゼロ）
//
// ここでは扱わないこと (Out of Scope):
//   - GGUF 読込（sd_gguf.cpp）および NVMe io_uring（Phase 2）。
// ============================================================================
#include "sd_dense_kernels.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sd_gpu {
namespace {

constexpr int kWarpSize         = 32;
constexpr int kWarpsPerCta      = 4;
constexpr int kQ4KBlksPerStep   = 4;    // 4 * 8 = 32 sub-blocks = 1 warp 全レーン稼働
constexpr int kQ4KUint4PerStep  = 36;   // 4 * 144B / 16B = 36 uint4 (576 bytes)
constexpr int kQ8_0BlksPerStep  = 32;   // 32 * 34B / 16B = 68 uint4 (1088 bytes)
constexpr int kQ8_0Uint4PerStep = 68;
constexpr int kQ6KBlksPerStep   = 2;    // 2 * 16 = 32 sub-blocks (各 16 要素) = 1 warp 全レーン稼働
constexpr int kQ6KUint32PerStep = 105;  // 2 * 210B / 4B = 105 uint32 (420 bytes)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ float clamped_swiglu(float gate, float up, float limit) {
    // DeepSeek-V4.1: gate = clamp(gate, -inf, limit), up = clamp(up, -limit, limit)
    // ※ llama.cpp の GGML_GLU_OP_SWIGLU_CLAMP は silu(min(gate, limit)) * clamp(up, -limit, limit)
    const float g = (limit > 0.0f) ? fminf(gate, limit) : gate;
    const float u = (limit > 0.0f) ? fminf(fmaxf(up, -limit), limit) : up;
    return (g / (1.0f + expf(-g))) * u;
}

// ============================================================================
// 1. Quantize F32 [M, K] -> BlockQ8_1 [M, K/32]
// ============================================================================
__global__ void kernel_quantize_q8_1(const float* __restrict__ x, BlockQ8_1* __restrict__ y, int M, int K) {
    const int nb = K >> 5;
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    const int m   = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M || blk >= nb) return;

    const float v = x[static_cast<size_t>(m) * K + blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * inv_d);
    const int8_t q8 = static_cast<int8_t>(max(-127, min(127, q)));

    int sumq = static_cast<int>(q8);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumq += __shfl_xor_sync(0xFFFFFFFFu, sumq, off);
    }

    BlockQ8_1& dst = y[static_cast<size_t>(m) * nb + blk];
    dst.qs[lane] = q8;
    if (lane == 0) {
        dst.ds = __floats2half2_rn(d, d * static_cast<float>(sumq));
    }
}

// ============================================================================
// 2. Fused mHC Mix + Sinkhorn-20 (W-Once 96-CTA Multi-Token版: 全 48 SM 稼働!)
//    Step 2A: flat RMSNorm (M CTAs) -> g_hc_flat_norm_buf [M, 4*H]
//    Step 2B: W-Once split-K=4 GEMV (24*4 = 96 CTAs, hc_fn を全トークンで 1 回のみ読込!)
//    Step 2C: Sinkhorn-20 (M warps, 0B stack)
// ============================================================================
__global__ void kernel_hc_flat_rmsnorm(
    const float* __restrict__ x_hc,
    float* __restrict__ flat_norm,
    int M, int hc_dim, float rms_eps) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;  // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xm = x_hc + static_cast<size_t>(m) * hc_dim;
    float* dst = flat_norm + static_cast<size_t>(m) * hc_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < hc_dim; i += 256) {
        const float v = xm[i];
        sum_sq += v * v;
    }
    __shared__ float sm_red[8];
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) sm_red[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm_red[0] = rsqrtf(t / static_cast<float>(hc_dim) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = sm_red[0];
    for (int i = tid; i < hc_dim; i += 256) {
        dst[i] = xm[i] * inv_rms;
    }
}

template <int kM>
__global__ void kernel_hc_fn_gemv_wonce(
    const float* __restrict__ hc_fn,      // [24, hc_dim]
    const float* __restrict__ flat_norm,  // [kM, hc_dim]
    float* __restrict__ out_mixes,        // [kM, 24] (zero-initialized, atomicAdd across split-K)
    int hc_dim) {

    const int row   = blockIdx.x;  // 0..23
    const int kpart = blockIdx.y;  // 0..3 (split-K=4 -> 96 CTAs saturating 48 SMs!)
    const int tid   = threadIdx.x; // 128 threads (4 warps)
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    const int n4 = hc_dim >> 2;
    const int chunk4 = n4 >> 2;
    const int i_beg = kpart * chunk4;
    const int i_end = (kpart == 3) ? n4 : (i_beg + chunk4);

    const uint4* w4 = reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(row) * hc_dim);
    float acc[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) acc[j] = 0.0f;

    for (int i = i_beg + tid; i < i_end; i += 128) {
        const uint4 raw = ld_cs_u4(w4 + i);
        const float4 wv = *reinterpret_cast<const float4*>(&raw);
#pragma unroll
        for (int j = 0; j < kM; ++j) {
            const float4 xv = reinterpret_cast<const float4*>(flat_norm + static_cast<size_t>(j) * hc_dim)[i];
            acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
        }
    }

    __shared__ float sm_red[kM][4];
#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float ws = warp_sum(acc[j]);
        if (lane == 0) sm_red[j][warp] = ws;
    }
    __syncthreads();
    if (warp == 0 && lane < kM) {
        const float tot = sm_red[lane][0] + sm_red[lane][1] + sm_red[lane][2] + sm_red[lane][3];
        atomicAdd(&out_mixes[lane * kHcMixDim + row], tot);
    }
}

__global__ void kernel_hc_sinkhorn_from_mix(
    const float* __restrict__ mixes,     // [M, 24]
    const float* __restrict__ hc_scale,  // [3]
    const float* __restrict__ hc_base,   // [24]
    float* __restrict__ out_pre,         // [M, 4]
    float* __restrict__ out_post,        // [M, 4]
    float* __restrict__ out_comb,        // [M, 4, 4]
    int M, float hc_eps, int sinkhorn_iters) {

    const int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;

    const float* sm_mix = mixes + static_cast<size_t>(m) * kHcMixDim;
    const float sc_pre  = hc_scale[0];
    const float sc_post = hc_scale[1];
    const float sc_comb = hc_scale[2];
    for (int i = 0; i < kHcStreamCount; ++i) {
        const float vp = sm_mix[i] * sc_pre + hc_base[i];
        out_pre[m * kHcStreamCount + i] = (1.0f / (1.0f + expf(-vp))) + hc_eps;
        const float vo = sm_mix[kHcStreamCount + i] * sc_post + hc_base[kHcStreamCount + i];
        out_post[m * kHcStreamCount + i] = 2.0f / (1.0f + expf(-vo));
    }

    __shared__ float comb[16];
    for (int isrc = 0; isrc < 4; ++isrc) {
        float mx = -INFINITY;
        for (int idst = 0; idst < 4; ++idst) {
            const int idx = idst + 4 * isrc;
            const float v = sm_mix[8 + idx] * sc_comb + hc_base[8 + idx];
            comb[idx] = v;
            mx = fmaxf(mx, v);
        }
        float sm = 0.0f;
        for (int idst = 0; idst < 4; ++idst) {
            const int idx = idst + 4 * isrc;
            comb[idx] = expf(comb[idx] - mx);
            sm += comb[idx];
        }
        const float inv = 1.0f / sm;
        for (int idst = 0; idst < 4; ++idst) {
            const int idx = idst + 4 * isrc;
            comb[idx] = comb[idx] * inv + hc_eps;
        }
    }
    auto norm_cols = [&]() {
        for (int idst = 0; idst < 4; ++idst) {
            float s = hc_eps;
            for (int isrc = 0; isrc < 4; ++isrc) s += comb[idst + 4 * isrc];
            const float inv = 1.0f / s;
            for (int isrc = 0; isrc < 4; ++isrc) comb[idst + 4 * isrc] *= inv;
        }
    };
    auto norm_rows = [&]() {
        for (int isrc = 0; isrc < 4; ++isrc) {
            float s = hc_eps;
            for (int idst = 0; idst < 4; ++idst) s += comb[idst + 4 * isrc];
            const float inv = 1.0f / s;
            for (int idst = 0; idst < 4; ++idst) comb[idst + 4 * isrc] *= inv;
        }
    };
    norm_cols();
    for (int it = 1; it < sinkhorn_iters; ++it) {
        norm_rows();
        norm_cols();
    }
    float* dst_c = out_comb + static_cast<size_t>(m) * 16;
    for (int idx = 0; idx < 16; ++idx) dst_c[idx] = comb[idx];
}

// ============================================================================
// 3. Fused hc_pre + RMSNorm + Q8_1 (1 CTA per token, 256 threads)
// ============================================================================
__global__ void kernel_hc_pre_rmsnorm_q8_1(
    const float* __restrict__ x_hc,      // [M, 4, H]
    const float* __restrict__ pre,       // [M, 4]
    const float* __restrict__ norm_w,    // [H]
    float* __restrict__ x_norm_f32,      // [M, H] (nullable)
    BlockQ8_1* __restrict__ x_q8_1,      // [M, H/32] (nullable)
    int M, int H, float rms_eps) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;  // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float p0 = pre[m * 4 + 0];
    const float p1 = pre[m * 4 + 1];
    const float p2 = pre[m * 4 + 2];
    const float p3 = pre[m * 4 + 3];
    const float* s0 = x_hc + static_cast<size_t>(m) * 4 * H + 0 * H;
    const float* s1 = s0 + H;
    const float* s2 = s1 + H;
    const float* s3 = s2 + H;

    // Pass 1: compute sum_sq of hc_pre
    float sum_sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = p0 * s0[i] + p1 * s1[i] + p2 * s2[i] + p3 * s3[i];
        sum_sq += v * v;
    }
    __shared__ float sm_red[8];
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) sm_red[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm_red[0] = rsqrtf(t / static_cast<float>(H) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = sm_red[0];

    // Pass 2: normalize * norm_w -> emit F32 and Q8_1 simultaneously per 32-element block
    const int nb = H >> 5;
    for (int blk = warp; blk < nb; blk += 8) {
        const int i = blk * 32 + lane;
        const float pre_v = p0 * s0[i] + p1 * s1[i] + p2 * s2[i] + p3 * s3[i];
        const float yv = pre_v * inv_rms * norm_w[i];
        if (x_norm_f32 != nullptr) {
            x_norm_f32[static_cast<size_t>(m) * H + i] = yv;
        }
        if (x_q8_1 != nullptr) {
            float amax = fabsf(yv);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int8_t q8 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(yv * inv_d))));
            int sumq = static_cast<int>(q8);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sumq += __shfl_xor_sync(0xFFFFFFFFu, sumq, off);
            }
            BlockQ8_1& dst = x_q8_1[static_cast<size_t>(m) * nb + blk];
            dst.qs[lane] = q8;
            if (lane == 0) dst.ds = __floats2half2_rn(d, d * static_cast<float>(sumq));
        }
    }
}

// ============================================================================
// 4. Fused hc_post
// ============================================================================
__global__ void kernel_hc_post(
    const float* __restrict__ cur,          // [M, H]
    const float* __restrict__ residual_hc,  // [M, 4, H]
    const float* __restrict__ post,         // [M, 4]
    const float* __restrict__ comb,         // [M, 4, 4] (idst + 4*isrc)
    float* __restrict__ dst_hc,             // [M, 4, H]
    int M, int H) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || i >= H) return;

    const float cv = cur[static_cast<size_t>(m) * H + i];
    const float* rbase = residual_hc + static_cast<size_t>(m) * 4 * H;
    const float r0 = rbase[0 * H + i];
    const float r1 = rbase[1 * H + i];
    const float r2 = rbase[2 * H + i];
    const float r3 = rbase[3 * H + i];
    const float* pm = post + m * 4;
    const float* cm = comb + m * 16;
    float* dbase = dst_hc + static_cast<size_t>(m) * 4 * H;

#pragma unroll
    for (int idst = 0; idst < 4; ++idst) {
        float acc = pm[idst] * cv;
        acc = fmaf(cm[idst + 0],  r0, acc);
        acc = fmaf(cm[idst + 4],  r1, acc);
        acc = fmaf(cm[idst + 8],  r2, acc);
        acc = fmaf(cm[idst + 12], r3, acc);
        dbase[idst * H + i] = acc;
    }
}

// ============================================================================
// 5A. Blackwell sm_121a W-Once Q4_K Multi-Token Kernel (M = 1..9)
//     block_q4_K = 144B = 9 uint4 (natively 16B aligned!)
//     4 blocks/step = 32 sub-blocks = 32 lanes (100% lane occupancy, zero waste!)
// ============================================================================
__device__ __forceinline__ void decode_q4_k_subblock(
    const uint8_t* blk_ptr, int sb, float& d_sc_out, float& dm_m_out, int w_out[8]) {
    const uint16_t d_bits  = *reinterpret_cast<const uint16_t*>(blk_ptr + 0);
    const uint16_t dm_bits = *reinterpret_cast<const uint16_t*>(blk_ptr + 2);
    const float d    = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const float dmin = __half2float(*reinterpret_cast<const half*>(&dm_bits));
    const uint8_t* sc_ptr = blk_ptr + 4;

    uint32_t sc = 0;
    uint32_t mn = 0;
    if (sb < 4) {
        sc = sc_ptr[sb] & 63u;
        mn = sc_ptr[sb + 4] & 63u;
    } else {
        sc = (sc_ptr[sb + 4] & 0x0Fu) | ((sc_ptr[sb - 4] >> 6) << 4);
        mn = (sc_ptr[sb + 4] >> 4)    | ((sc_ptr[sb] >> 6) << 4);
    }
    d_sc_out = d * static_cast<float>(sc);
    dm_m_out = dmin * static_cast<float>(mn);

    // chunk = sb >> 1 (0..3), hi_nib = sb & 1 (0: low nibble, 1: high nibble)
    const int chunk  = sb >> 1;
    const int hi_nib = sb & 1;
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk_ptr + 16 + chunk * 32);
    const int shift = hi_nib * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t raw = q32[i];
        w_out[i] = static_cast<int>((raw >> shift) & 0x0F0F0F0Fu);
    }
}

template <int kM, bool kFusedGlu>
__global__ __launch_bounds__(kWarpsPerCta * kWarpSize, (kM >= 8 && kFusedGlu) ? 2 : 4)
void kernel_sd_q4_k_gemv_multi(
    const void* __restrict__ vx,
    const void* __restrict__ vgate,
    const BlockQ8_1* __restrict__ vy,
    float* __restrict__ dst,
    int N, int K, int stride_col_y, int stride_col_dst, float clamp_limit) {

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * kWarpsPerCta + warp;
    if (row >= N) return;

    const int nb_k = K >> 8;  // K / 256
    const uint8_t* row_x = reinterpret_cast<const uint8_t*>(vx)
        + static_cast<size_t>(row) * static_cast<size_t>(nb_k) * kQ4_KBlockBytes;
    const uint8_t* row_g = kFusedGlu
        ? (reinterpret_cast<const uint8_t*>(vgate)
           + static_cast<size_t>(row) * static_cast<size_t>(nb_k) * kQ4_KBlockBytes)
        : nullptr;

    __shared__ __align__(16) uint4 sm_w[kWarpsPerCta][kQ4KUint4PerStep];
    uint8_t* sm_wb = reinterpret_cast<uint8_t*>(sm_w[warp]);

    float acc[kM];
    float acc_g[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) { acc[j] = 0.0f; acc_g[j] = 0.0f; }

    const int local_blk = lane >> 3;  // 0..3
    const int sb        = lane & 7;   // 0..7

    int kb = 0;
    for (; kb + kQ4KBlksPerStep <= nb_k; kb += kQ4KBlksPerStep) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(row_x + static_cast<size_t>(kb) * kQ4_KBlockBytes);
        sm_w[warp][lane] = ld_cs_u4(src_u4 + lane);
        if (lane < 4) sm_w[warp][32 + lane] = ld_cs_u4(src_u4 + 32 + lane);
        __syncwarp();

        float d_sc, dm_m;
        int w[8];
        decode_q4_k_subblock(sm_wb + local_blk * kQ4_KBlockBytes, sb, d_sc, dm_m, w);

        const int y_blk = (kb + local_blk) * 8 + sb;
#pragma unroll
        for (int j = 0; j < kM; ++j) {
            const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
            const int* up = reinterpret_cast<const int*>(yj.qs);
            const float2 yds = __half22float2(yj.ds);
            int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
            sumi     = __dp4a(w[4], up[4], __dp4a(w[5], up[5], __dp4a(w[6], up[6], __dp4a(w[7], up[7], sumi))));
            acc[j] = fmaf(d_sc * yds.x, static_cast<float>(sumi), fmaf(-dm_m, yds.y, acc[j]));
        }
        __syncwarp();

        if constexpr (kFusedGlu) {
            const uint4* g_u4 = reinterpret_cast<const uint4*>(row_g + static_cast<size_t>(kb) * kQ4_KBlockBytes);
            sm_w[warp][lane] = ld_cs_u4(g_u4 + lane);
            if (lane < 4) sm_w[warp][32 + lane] = ld_cs_u4(g_u4 + 32 + lane);
            __syncwarp();

            float gd_sc, gdm_m;
            int g[8];
            decode_q4_k_subblock(sm_wb + local_blk * kQ4_KBlockBytes, sb, gd_sc, gdm_m, g);

#pragma unroll
            for (int j = 0; j < kM; ++j) {
                const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
                const int* up = reinterpret_cast<const int*>(yj.qs);
                const float2 yds = __half22float2(yj.ds);
                int sumi = __dp4a(g[0], up[0], __dp4a(g[1], up[1], __dp4a(g[2], up[2], __dp4a(g[3], up[3], 0))));
                sumi     = __dp4a(g[4], up[4], __dp4a(g[5], up[5], __dp4a(g[6], up[6], __dp4a(g[7], up[7], sumi))));
                acc_g[j] = fmaf(gd_sc * yds.x, static_cast<float>(sumi), fmaf(-gdm_m, yds.y, acc_g[j]));
            }
            __syncwarp();
        }
    }

    const int rem = nb_k - kb;
    if (rem > 0) {
        const int n_u4 = rem * 9;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(row_x + static_cast<size_t>(kb) * kQ4_KBlockBytes);
        for (int u = lane; u < n_u4; u += 32) sm_w[warp][u] = ld_cs_u4(src_u4 + u);
        __syncwarp();
        if (local_blk < rem) {
            float d_sc, dm_m;
            int w[8];
            decode_q4_k_subblock(sm_wb + local_blk * kQ4_KBlockBytes, sb, d_sc, dm_m, w);
            const int y_blk = (kb + local_blk) * 8 + sb;
#pragma unroll
            for (int j = 0; j < kM; ++j) {
                const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
                const int* up = reinterpret_cast<const int*>(yj.qs);
                const float2 yds = __half22float2(yj.ds);
                int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
                sumi     = __dp4a(w[4], up[4], __dp4a(w[5], up[5], __dp4a(w[6], up[6], __dp4a(w[7], up[7], sumi))));
                acc[j] = fmaf(d_sc * yds.x, static_cast<float>(sumi), fmaf(-dm_m, yds.y, acc[j]));
            }
        }
        __syncwarp();

        if constexpr (kFusedGlu) {
            const uint4* g_u4 = reinterpret_cast<const uint4*>(row_g + static_cast<size_t>(kb) * kQ4_KBlockBytes);
            for (int u = lane; u < n_u4; u += 32) sm_w[warp][u] = ld_cs_u4(g_u4 + u);
            __syncwarp();
            if (local_blk < rem) {
                float gd_sc, gdm_m;
                int g[8];
                decode_q4_k_subblock(sm_wb + local_blk * kQ4_KBlockBytes, sb, gd_sc, gdm_m, g);
                const int y_blk = (kb + local_blk) * 8 + sb;
#pragma unroll
                for (int j = 0; j < kM; ++j) {
                    const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
                    const int* up = reinterpret_cast<const int*>(yj.qs);
                    const float2 yds = __half22float2(yj.ds);
                    int sumi = __dp4a(g[0], up[0], __dp4a(g[1], up[1], __dp4a(g[2], up[2], __dp4a(g[3], up[3], 0))));
                    sumi     = __dp4a(g[4], up[4], __dp4a(g[5], up[5], __dp4a(g[6], up[6], __dp4a(g[7], up[7], sumi))));
                    acc_g[j] = fmaf(gd_sc * yds.x, static_cast<float>(sumi), fmaf(-gdm_m, yds.y, acc_g[j]));
                }
            }
            __syncwarp();
        }
    }

#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float uv = warp_sum(acc[j]);
        float gv = 0.0f;
        if constexpr (kFusedGlu) gv = warp_sum(acc_g[j]);
        if (lane == 0) {
            dst[static_cast<size_t>(j) * stride_col_dst + row] =
                kFusedGlu ? clamped_swiglu(gv, uv, clamp_limit) : uv;
        }
    }
    if constexpr (!kFusedGlu) { (void)acc_g; (void)clamp_limit; }
}

// ============================================================================
// 5B. Blackwell sm_121a W-Once Q8_0 Multi-Token Kernel (M = 1..9)
// ============================================================================
__device__ __forceinline__ void decode_q8_0_block(
    const uint8_t* sm_wb, int blk_idx, float& dw_out, int w_out[8]) {
    const uint8_t* bp = sm_wb + blk_idx * kQ8_0BlockBytes;
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
    dw_out = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(bp + 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w_out[i] = static_cast<int>(q16[2 * i]) | (static_cast<int>(q16[2 * i + 1]) << 16);
    }
}

template <int kM, bool kFusedGlu>
__global__ __launch_bounds__(kWarpsPerCta * kWarpSize, 4)
void kernel_sd_q8_0_gemv_multi(
    const void* __restrict__ vx,
    const void* __restrict__ vgate,
    const BlockQ8_1* __restrict__ vy,
    float* __restrict__ dst,
    int N, int K, int stride_col_y, int stride_col_dst, float clamp_limit) {

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * kWarpsPerCta + warp;
    if (row >= N) return;

    const int nb = K >> 5;
    const uint8_t* row_x = reinterpret_cast<const uint8_t*>(vx)
        + static_cast<size_t>(row) * static_cast<size_t>(nb) * kQ8_0BlockBytes;
    const uint8_t* row_g = kFusedGlu
        ? (reinterpret_cast<const uint8_t*>(vgate)
           + static_cast<size_t>(row) * static_cast<size_t>(nb) * kQ8_0BlockBytes)
        : nullptr;

    __shared__ __align__(16) uint4 sm_w[kWarpsPerCta][kQ8_0Uint4PerStep];
    uint8_t* sm_wb = reinterpret_cast<uint8_t*>(sm_w[warp]);

    float acc[kM];
    float acc_g[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) { acc[j] = 0.0f; acc_g[j] = 0.0f; }

    int kb = 0;
    for (; kb + kQ8_0BlksPerStep <= nb; kb += kQ8_0BlksPerStep) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(row_x + static_cast<size_t>(kb) * kQ8_0BlockBytes);
        sm_w[warp][lane]      = ld_cs_u4(src_u4 + lane);
        sm_w[warp][lane + 32] = ld_cs_u4(src_u4 + lane + 32);
        if (lane < 4) sm_w[warp][64 + lane] = ld_cs_u4(src_u4 + 64 + lane);
        __syncwarp();

        float dw; int w[8];
        decode_q8_0_block(sm_wb, lane, dw, w);
        const int y_blk = kb + lane;
#pragma unroll
        for (int j = 0; j < kM; ++j) {
            const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
            const int* up = reinterpret_cast<const int*>(yj.qs);
            const float dy = __low2float(yj.ds);
            int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
            sumi     = __dp4a(w[4], up[4], __dp4a(w[5], up[5], __dp4a(w[6], up[6], __dp4a(w[7], up[7], sumi))));
            acc[j] = fmaf(dw * dy, static_cast<float>(sumi), acc[j]);
        }
        __syncwarp();

        if constexpr (kFusedGlu) {
            const uint4* g_u4 = reinterpret_cast<const uint4*>(row_g + static_cast<size_t>(kb) * kQ8_0BlockBytes);
            sm_w[warp][lane]      = ld_cs_u4(g_u4 + lane);
            sm_w[warp][lane + 32] = ld_cs_u4(g_u4 + lane + 32);
            if (lane < 4) sm_w[warp][64 + lane] = ld_cs_u4(g_u4 + 64 + lane);
            __syncwarp();

            float dg; int g[8];
            decode_q8_0_block(sm_wb, lane, dg, g);
#pragma unroll
            for (int j = 0; j < kM; ++j) {
                const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
                const int* up = reinterpret_cast<const int*>(yj.qs);
                const float dy = __low2float(yj.ds);
                int sumi = __dp4a(g[0], up[0], __dp4a(g[1], up[1], __dp4a(g[2], up[2], __dp4a(g[3], up[3], 0))));
                sumi     = __dp4a(g[4], up[4], __dp4a(g[5], up[5], __dp4a(g[6], up[6], __dp4a(g[7], up[7], sumi))));
                acc_g[j] = fmaf(dg * dy, static_cast<float>(sumi), acc_g[j]);
            }
            __syncwarp();
        }
    }

    const int rem = nb - kb;
    if (rem > 0) {
        const int n_u4 = (rem * kQ8_0BlockBytes) / 16;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(row_x + static_cast<size_t>(kb) * kQ8_0BlockBytes);
        for (int u = lane; u < n_u4; u += 32) sm_w[warp][u] = ld_cs_u4(src_u4 + u);
        __syncwarp();
        if (lane < rem) {
            float dw; int w[8];
            decode_q8_0_block(sm_wb, lane, dw, w);
            const int y_blk = kb + lane;
#pragma unroll
            for (int j = 0; j < kM; ++j) {
                const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
                const int* up = reinterpret_cast<const int*>(yj.qs);
                const float dy = __low2float(yj.ds);
                int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
                sumi     = __dp4a(w[4], up[4], __dp4a(w[5], up[5], __dp4a(w[6], up[6], __dp4a(w[7], up[7], sumi))));
                acc[j] = fmaf(dw * dy, static_cast<float>(sumi), acc[j]);
            }
        }
        __syncwarp();

        if constexpr (kFusedGlu) {
            const uint4* g_u4 = reinterpret_cast<const uint4*>(row_g + static_cast<size_t>(kb) * kQ8_0BlockBytes);
            for (int u = lane; u < n_u4; u += 32) sm_w[warp][u] = ld_cs_u4(g_u4 + u);
            __syncwarp();
            if (lane < rem) {
                float dg; int g[8];
                decode_q8_0_block(sm_wb, lane, dg, g);
                const int y_blk = kb + lane;
#pragma unroll
                for (int j = 0; j < kM; ++j) {
                    const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
                    const int* up = reinterpret_cast<const int*>(yj.qs);
                    const float dy = __low2float(yj.ds);
                    int sumi = __dp4a(g[0], up[0], __dp4a(g[1], up[1], __dp4a(g[2], up[2], __dp4a(g[3], up[3], 0))));
                    sumi     = __dp4a(g[4], up[4], __dp4a(g[5], up[5], __dp4a(g[6], up[6], __dp4a(g[7], up[7], sumi))));
                    acc_g[j] = fmaf(dg * dy, static_cast<float>(sumi), acc_g[j]);
                }
            }
            __syncwarp();
        }
    }

#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float uv = warp_sum(acc[j]);
        float gv = 0.0f;
        if constexpr (kFusedGlu) gv = warp_sum(acc_g[j]);
        if (lane == 0) {
            dst[static_cast<size_t>(j) * stride_col_dst + row] =
                kFusedGlu ? clamped_swiglu(gv, uv, clamp_limit) : uv;
        }
    }
    if constexpr (!kFusedGlu) { (void)acc_g; (void)clamp_limit; }
}

// ============================================================================
// 5C. Blackwell sm_121a W-Once Q6_K Multi-Token Kernel (output.weight LM Head)
//     block_q6_K = 210B: ql[128] + qh[64] + scales[16] (int8) + d (half, 2B)
//     2 blocks/step = 32 sub-blocks of 16 elems = 32 lanes (100% lane occupancy!)
// ============================================================================
__device__ __forceinline__ void decode_q6_k_subblock16(
    const uint8_t* bp, int sb, float& d_sc_out, int w_out[4]) {
    // bp: 210B block_q6_K in SMEM
    // sb in 0..15 (each 16 elements):
    //   half128 = sb >> 3 (0 or 1): ql_base = half128*64, qh_base = 128 + half128*32
    //   sub8    = sb & 7:
    //     quad  = sub8 >> 1 (0..3) -> 0: ql[0..31] lo + qh bits 0..1
    //                                 1: ql[32..63] lo + qh bits 2..3
    //                                 2: ql[0..31] hi + qh bits 4..5
    //                                 3: ql[32..63] hi + qh bits 6..7
    //     l0    = (sub8 & 1) * 16 (0 or 16)
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp + 208);
    const float d = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const int8_t sc = reinterpret_cast<const int8_t*>(bp + 192)[sb];
    d_sc_out = d * static_cast<float>(sc);

    const int h128  = sb >> 3;
    const int sub8  = sb & 7;
    const int quad  = sub8 >> 1;
    const int l0    = (sub8 & 1) * 16;
    const uint8_t* ql = bp + h128 * 64 + ((quad & 1) ? 32 : 0) + l0;
    const uint8_t* qh = bp + 128 + h128 * 32 + l0;
    const int ql_sh = (quad >= 2) ? 4 : 0;
    const int qh_sh = quad * 2;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int packed = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int idx = g * 4 + b;
            const int lo4 = (ql[idx] >> ql_sh) & 0x0F;
            const int hi2 = (qh[idx] >> qh_sh) & 0x03;
            const int q6  = (lo4 | (hi2 << 4)) - 32;  // signed int8 in [-32, 31]
            packed |= (q6 & 0xFF) << (b * 8);
        }
        w_out[g] = packed;
    }
}

template <int kM>
__global__ __launch_bounds__(kWarpsPerCta * kWarpSize, 4)
void kernel_sd_q6_k_gemv_multi(
    const void* __restrict__ vx,
    const BlockQ8_1* __restrict__ vy,
    float* __restrict__ dst,
    int N, int K, int stride_col_y, int stride_col_dst) {

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * kWarpsPerCta + warp;
    if (row >= N) return;

    const int nb_k = K >> 8;  // K / 256 (DS41 K=5120 -> nb_k=20, 20*210=4200B = 4B aligned!)
    const uint8_t* row_x = reinterpret_cast<const uint8_t*>(vx)
        + static_cast<size_t>(row) * static_cast<size_t>(nb_k) * kQ6_KBlockBytes;

    __shared__ __align__(16) uint32_t sm_w[kWarpsPerCta][kQ6KUint32PerStep + 3];
    uint8_t* sm_wb = reinterpret_cast<uint8_t*>(sm_w[warp]);

    float acc[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) acc[j] = 0.0f;

    const int local_blk = lane >> 4;  // 0 or 1
    const int sb        = lane & 15;  // 0..15 (16 elems each)
    const int y_half    = sb & 1;     // 0 or 1 inside 32-elem BlockQ8_1

    for (int kb = 0; kb < nb_k; kb += kQ6KBlksPerStep) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(row_x + static_cast<size_t>(kb) * kQ6_KBlockBytes);
        for (int u = lane; u < kQ6KUint32PerStep; u += 32) {
            sm_w[warp][u] = ld_cs_u32(src_u32 + u);
        }
        __syncwarp();

        float d_sc;
        int w[4];
        decode_q6_k_subblock16(sm_wb + local_blk * kQ6_KBlockBytes, sb, d_sc, w);

        const int y_blk = (kb + local_blk) * 8 + (sb >> 1);
#pragma unroll
        for (int j = 0; j < kM; ++j) {
            const BlockQ8_1& yj = vy[static_cast<size_t>(j) * stride_col_y + y_blk];
            const int* up = reinterpret_cast<const int*>(yj.qs + y_half * 16);
            const float dy = __low2float(yj.ds);
            const int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
            acc[j] = fmaf(d_sc * dy, static_cast<float>(sumi), acc[j]);
        }
        __syncwarp();
    }

#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float res = warp_sum(acc[j]);
        if (lane == 0) dst[static_cast<size_t>(j) * stride_col_dst + row] = res;
    }
}

// ============================================================================
// 7. Grouped wo_a (n_groups = 8, each group [o_rank=1024, group_K=4096])
// ============================================================================
template <int kM, bool kIsQ4K>
__global__ __launch_bounds__(kWarpsPerCta * kWarpSize, 4)
void kernel_sd_grouped_wo_a(
    const void* __restrict__ w_oa,
    const BlockQ8_1* __restrict__ vy_grouped,
    float* __restrict__ dst,
    int n_groups, int o_rank, int group_K) {

    const int grp  = blockIdx.y;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * kWarpsPerCta + warp;
    if (grp >= n_groups || row >= o_rank) return;

    const size_t row_bytes = kIsQ4K
        ? (static_cast<size_t>(group_K >> 8) * kQ4_KBlockBytes)
        : (static_cast<size_t>(group_K >> 5) * kQ8_0BlockBytes);
    const uint8_t* row_x = reinterpret_cast<const uint8_t*>(w_oa)
        + (static_cast<size_t>(grp) * o_rank + row) * row_bytes;
    const int y_group_blks = group_K >> 5;
    const int y_tok_stride = n_groups * y_group_blks;
    const BlockQ8_1* vy_g  = vy_grouped + static_cast<size_t>(grp) * y_group_blks;

    float acc[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) acc[j] = 0.0f;

    if constexpr (kIsQ4K) {
        __shared__ __align__(16) uint4 sm_w[kWarpsPerCta][kQ4KUint4PerStep];
        uint8_t* sm_wb = reinterpret_cast<uint8_t*>(sm_w[warp]);
        const int nb_k = group_K >> 8;
        const int local_blk = lane >> 3;
        const int sb        = lane & 7;
        for (int kb = 0; kb < nb_k; kb += kQ4KBlksPerStep) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(row_x + static_cast<size_t>(kb) * kQ4_KBlockBytes);
            sm_w[warp][lane] = ld_cs_u4(src_u4 + lane);
            if (lane < 4) sm_w[warp][32 + lane] = ld_cs_u4(src_u4 + 32 + lane);
            __syncwarp();
            float d_sc, dm_m; int w[8];
            decode_q4_k_subblock(sm_wb + local_blk * kQ4_KBlockBytes, sb, d_sc, dm_m, w);
            const int y_blk = (kb + local_blk) * 8 + sb;
#pragma unroll
            for (int j = 0; j < kM; ++j) {
                const BlockQ8_1& yj = vy_g[static_cast<size_t>(j) * y_tok_stride + y_blk];
                const int* up = reinterpret_cast<const int*>(yj.qs);
                const float2 yds = __half22float2(yj.ds);
                int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
                sumi     = __dp4a(w[4], up[4], __dp4a(w[5], up[5], __dp4a(w[6], up[6], __dp4a(w[7], up[7], sumi))));
                acc[j] = fmaf(d_sc * yds.x, static_cast<float>(sumi), fmaf(-dm_m, yds.y, acc[j]));
            }
            __syncwarp();
        }
    } else {
        __shared__ __align__(16) uint4 sm_w[kWarpsPerCta][kQ8_0Uint4PerStep];
        uint8_t* sm_wb = reinterpret_cast<uint8_t*>(sm_w[warp]);
        const int nb = group_K >> 5;
        for (int kb = 0; kb < nb; kb += kQ8_0BlksPerStep) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(row_x + static_cast<size_t>(kb) * kQ8_0BlockBytes);
            sm_w[warp][lane]      = ld_cs_u4(src_u4 + lane);
            sm_w[warp][lane + 32] = ld_cs_u4(src_u4 + lane + 32);
            if (lane < 4) sm_w[warp][64 + lane] = ld_cs_u4(src_u4 + 64 + lane);
            __syncwarp();
            float dw; int w[8];
            decode_q8_0_block(sm_wb, lane, dw, w);
            const int y_blk = kb + lane;
#pragma unroll
            for (int j = 0; j < kM; ++j) {
                const BlockQ8_1& yj = vy_g[static_cast<size_t>(j) * y_tok_stride + y_blk];
                const int* up = reinterpret_cast<const int*>(yj.qs);
                const float dy = __low2float(yj.ds);
                int sumi = __dp4a(w[0], up[0], __dp4a(w[1], up[1], __dp4a(w[2], up[2], __dp4a(w[3], up[3], 0))));
                sumi     = __dp4a(w[4], up[4], __dp4a(w[5], up[5], __dp4a(w[6], up[6], __dp4a(w[7], up[7], sumi))));
                acc[j] = fmaf(dw * dy, static_cast<float>(sumi), acc[j]);
            }
            __syncwarp();
        }
    }

    const int dst_stride = n_groups * o_rank;
#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float res = warp_sum(acc[j]);
        if (lane == 0) dst[static_cast<size_t>(j) * dst_stride + grp * o_rank + row] = res;
    }
}

// ============================================================================
// 8. GPU-Native Router (W-Once 96-CTA BF16 GEMV + sqrt(softplus) + bias + Top-K)
//    旧実装 (M CTAs) は 48 SM 中 6 SM しか使わず重みを 6 回読込していた (16 ms)。
//    W-Once 96-CTA 版は重みを 1 回のみ 16B コアレス読込し 40 層合計 ~1 ms へ短縮!
// ============================================================================
template <int kM>
__global__ void kernel_router_bf16_gemv_wonce(
    const __nv_bfloat16* __restrict__ gate_w,  // [E, H]
    const float* __restrict__ x_norm,          // [kM, H]
    float* __restrict__ out_logits,            // [kM, E]
    int E, int H) {

    const int warp = threadIdx.y;  // 0..3
    const int lane = threadIdx.x;  // 0..31
    const int e    = blockIdx.x * 4 + warp;
    if (e >= E) return;

    const int n8 = H >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(e) * H);

    float acc[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) acc[j] = 0.0f;

    for (int i = lane; i < n8; i += 32) {
        const uint4 raw = ld_cs_u4(gv + i);
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        const int base = i * 8;
#pragma unroll
        for (int j = 0; j < kM; ++j) {
            const float* xp = x_norm + static_cast<size_t>(j) * H + base;
            const float4 xa = *reinterpret_cast<const float4*>(xp + 0);
            const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
            acc[j] = fmaf(xa.x, g0.x, fmaf(xa.y, g0.y, fmaf(xa.z, g1.x, fmaf(xa.w, g1.y, acc[j]))));
            acc[j] = fmaf(xb.x, g2.x, fmaf(xb.y, g2.y, fmaf(xb.z, g3.x, fmaf(xb.w, g3.y, acc[j]))));
        }
    }

#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float s = warp_sum(acc[j]);
        if (lane == 0) out_logits[static_cast<size_t>(j) * E + e] = s;
    }
}

__global__ void kernel_router_softplus_topk(
    const float* __restrict__ logits,    // [M, E]
    const float* __restrict__ exp_bias,  // [E]
    int32_t* __restrict__ out_ids,       // [M, top_k]
    float* __restrict__ out_weights,     // [M, top_k]
    int M, int E, int top_k, bool norm_weights, float weight_scale) {

    const int m   = blockIdx.x;
    const int tid = threadIdx.x;  // 256 threads
    if (m >= M) return;

    __shared__ float sm_scores[512];
    __shared__ float sm_probs[512];
    __shared__ int32_t chosen[16];
    __shared__ float chosen_w[16];

    const float* lm = logits + static_cast<size_t>(m) * E;
    for (int e = tid; e < E; e += 256) {
        const float dot  = lm[e];
        const float sp   = (dot > 20.0f) ? dot : log1pf(expf(dot));
        const float prob = sqrtf(fmaxf(sp, 0.0f));
        sm_probs[e]  = prob;
        sm_scores[e] = prob + ((exp_bias != nullptr) ? exp_bias[e] : 0.0f);
    }
    __syncthreads();

    if (tid == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_s = -INFINITY;
            int best_e = 0;
            for (int e = 0; e < E; ++e) {
                if (sm_scores[e] > best_s) {
                    best_s = sm_scores[e];
                    best_e = e;
                }
            }
            chosen[k]   = best_e;
            chosen_w[k] = sm_probs[best_e];
            w_sum += chosen_w[k];
            sm_scores[best_e] = -INFINITY;
        }
        const float inv = (norm_weights && w_sum > 1e-20f) ? (weight_scale / w_sum) : weight_scale;
        for (int k = 0; k < top_k; ++k) {
            out_ids[m * top_k + k]     = chosen[k];
            out_weights[m * top_k + k] = chosen_w[k] * inv;
        }
    }
}

float* g_hc_flat_norm_buf = nullptr;
size_t g_hc_flat_norm_cap = 0;
float* g_hc_mix_buf       = nullptr;
size_t g_hc_mix_cap       = 0;
float* g_router_logit_buf = nullptr;
size_t g_router_logit_cap = 0;

// ============================================================================
// 9. GPU-Native Hit-Table Lookup & Fused Job Builder (ZERO CPU sync on miss=0!)
//    1 block, 32 threads: groups [M, top_k] active pairs by expert, splits into
//    resident FusedExpertJob (VRAM) and miss IDs (zero-copy doorbell).
// ============================================================================
__global__ void kernel_gpu_group_hits_misses(
    const int32_t* __restrict__ top_ids,     // [M, top_k]
    const int32_t* __restrict__ slot_table,  // [n_experts]
    GpuFusedExpertJob* __restrict__ hit_jobs,
    GpuMissDoorbell* __restrict__ doorbell,
    int M, int top_k, int n_experts) {

    // 1) Compact list of unique experts in shared memory (0B stack frame)
    __shared__ int32_t uniq_e[64];
    __shared__ int32_t uniq_cnt[64];
    __shared__ int32_t uniq_pairs[64][kGpuFusedMaxM];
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
        if (idx < 0 && n_uniq < 64) {
            idx = n_uniq++;
            uniq_e[idx] = e;
            uniq_cnt[idx] = 0;
        }
        if (idx >= 0 && uniq_cnt[idx] < kGpuFusedMaxM) {
            uniq_pairs[idx][uniq_cnt[idx]++] = p;
        }
    }

    int n_hits = 0;
    int n_misses = 0;
    for (int u = 0; u < n_uniq; ++u) {
        const int32_t e = uniq_e[u];
        const int32_t sl = slot_table[e];
        if (sl >= 0) {
            GpuFusedExpertJob job{};
            job.slot = sl;
            job.m    = uniq_cnt[u];
            for (int ci = 0; ci < job.m; ++ci) {
                const int p = uniq_pairs[u][ci];
                job.pair_idx[ci] = p;
                job.tok_idx[ci]  = p / top_k;
            }
            hit_jobs[n_hits++] = job;
        } else if (n_misses < kMaxMissDoorbellExps) {
            doorbell->miss_exp_ids[n_misses]    = e;
            doorbell->miss_exp_counts[n_misses] = uniq_cnt[u];
            ++n_misses;
        }
    }
    doorbell->n_hit_jobs  = n_hits;
    doorbell->n_miss_exps = n_misses;
}

template <int kM>
void dispatch_dense_m(const void* vx, GgmlType w_type, const BlockQ8_1* vy, float* dst,
                      int N, int K, cudaStream_t stream) {
    const dim3 grid((N + kWarpsPerCta - 1) / kWarpsPerCta, 1, 1);
    const dim3 block(kWarpSize, kWarpsPerCta, 1);
    const int stride_y = K >> 5;
    if (w_type == GgmlType::kQ4_K) {
        kernel_sd_q4_k_gemv_multi<kM, false><<<grid, block, 0, stream>>>(
            vx, nullptr, vy, dst, N, K, stride_y, N, 0.0f);
    } else if (w_type == GgmlType::kQ8_0) {
        kernel_sd_q8_0_gemv_multi<kM, false><<<grid, block, 0, stream>>>(
            vx, nullptr, vy, dst, N, K, stride_y, N, 0.0f);
    } else if (w_type == GgmlType::kQ6_K) {
        kernel_sd_q6_k_gemv_multi<kM><<<grid, block, 0, stream>>>(
            vx, vy, dst, N, K, stride_y, N);
    }
}

template <int kM>
void dispatch_shexp_m(const void* w_gate, const void* w_up, GgmlType w_type, const BlockQ8_1* vy, float* dst,
                      int N, int K, float clamp_limit, cudaStream_t stream) {
    const dim3 grid((N + kWarpsPerCta - 1) / kWarpsPerCta, 1, 1);
    const dim3 block(kWarpSize, kWarpsPerCta, 1);
    const int stride_y = K >> 5;
    if (w_type == GgmlType::kQ4_K) {
        kernel_sd_q4_k_gemv_multi<kM, true><<<grid, block, 0, stream>>>(
            w_up, w_gate, vy, dst, N, K, stride_y, N, clamp_limit);
    } else if (w_type == GgmlType::kQ8_0) {
        kernel_sd_q8_0_gemv_multi<kM, true><<<grid, block, 0, stream>>>(
            w_up, w_gate, vy, dst, N, K, stride_y, N, clamp_limit);
    }
}

template <int kM>
void dispatch_wo_a_m(const void* w_oa, GgmlType w_type, const BlockQ8_1* vy_grouped, float* dst,
                     int n_groups, int o_rank, int group_K, cudaStream_t stream) {
    const dim3 grid((o_rank + kWarpsPerCta - 1) / kWarpsPerCta, n_groups, 1);
    const dim3 block(kWarpSize, kWarpsPerCta, 1);
    if (w_type == GgmlType::kQ4_K) {
        kernel_sd_grouped_wo_a<kM, true><<<grid, block, 0, stream>>>(w_oa, vy_grouped, dst, n_groups, o_rank, group_K);
    } else {
        kernel_sd_grouped_wo_a<kM, false><<<grid, block, 0, stream>>>(w_oa, vy_grouped, dst, n_groups, o_rank, group_K);
    }
}

// ============================================================================
// 10. Prefill 高速化 (M >= 16): FP16 展開 + cuBLAS Tensor Core GEMM パス
//     - Decode (M <= 15) は既存の 0-spill W-Once Q4_K/Q8_0/Q6_K カーネルをそのまま維持
//     - Prefill (M >= 16) は 4096 行ストリップ (~48 MiB) に展開して cublasGemmEx で
//       1 回だけ重みを読み込む（64 回反復 GEMV 比 25〜40 倍高速！）
// ============================================================================
constexpr int kCublasPrefillMinM   = 48;
constexpr int kCublasWeightStripN  = 4096;

cublasHandle_t g_cublas_handle  = nullptr;
half*          g_cb_w_f16       = nullptr;
size_t         g_cb_w_f16_cap   = 0;
half*          g_cb_x_f16       = nullptr;
size_t         g_cb_x_f16_cap   = 0;
__nv_bfloat16* g_cb_x_bf16      = nullptr;
size_t         g_cb_x_bf16_cap  = 0;
float*         g_cb_gate_f32    = nullptr;
size_t         g_cb_gate_cap    = 0;

bool ensure_cublas_ready(cudaStream_t stream) {
    if (g_cublas_handle == nullptr) {
        if (cublasCreate(&g_cublas_handle) != CUBLAS_STATUS_SUCCESS) return false;
        cublasSetMathMode(g_cublas_handle, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_cublas_handle, stream);
    return true;
}

template <typename T>
bool ensure_dev_buf(T*& ptr, size_t& cap, size_t need) {
    if (need <= cap && ptr != nullptr) return true;
    if (ptr != nullptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    if (cudaMalloc(&ptr, need * sizeof(T)) != cudaSuccess) return false;
    cap = need;
    return true;
}

// FP16 展開（仮数 10-bit 高精度！K <= 8192 のターゲット post-RMSNorm 層のみ適用し、
// DSpark fc_w_ (K=15360, pre-norm 外れ値) は完全精度 Q8_0 GEMV へ通してオーバーフロー完全防止）
__global__ void kernel_dequant_q8_1_to_f16(
    const BlockQ8_1* __restrict__ vy, half* __restrict__ dst, int M, int K, int stride_col_y) {
    const int m   = blockIdx.y;
    const int nb  = K >> 5;
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (m >= M || blk >= nb) return;
    const BlockQ8_1& yb = vy[static_cast<size_t>(m) * stride_col_y + blk];
    const float d = __low2float(yb.ds);
    dst[static_cast<size_t>(m) * K + blk * 32 + lane] = __float2half(d * static_cast<float>(yb.qs[lane]));
}

__global__ void kernel_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void kernel_dequant_q4_k_strip_f16(
    const void* __restrict__ vx, half* __restrict__ dst, int row0, int n_rows, int K) {
    const int nb_k = K >> 8;
    const int g_warp = (blockIdx.x * blockDim.y + threadIdx.y);
    const int local_r = g_warp / nb_k;
    const int kb      = g_warp - local_r * nb_k;
    const int lane    = threadIdx.x;
    if (local_r >= n_rows) return;

    const int row = row0 + local_r;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(vx)
        + (static_cast<size_t>(row) * nb_k + kb) * kQ4_KBlockBytes;
    const uint16_t d_bits  = *reinterpret_cast<const uint16_t*>(bp + 0);
    const uint16_t dm_bits = *reinterpret_cast<const uint16_t*>(bp + 2);
    const float d    = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const float dmin = __half2float(*reinterpret_cast<const half*>(&dm_bits));
    const uint8_t* sc_ptr = bp + 4;

    const int sb = lane >> 2;
    const int sub4 = lane & 3;
    uint32_t sc = 0, mn = 0;
    if (sb < 4) {
        sc = sc_ptr[sb] & 63u;
        mn = sc_ptr[sb + 4] & 63u;
    } else {
        sc = (sc_ptr[sb + 4] & 0x0Fu) | ((sc_ptr[sb - 4] >> 6) << 4);
        mn = (sc_ptr[sb + 4] >> 4)    | ((sc_ptr[sb] >> 6) << 4);
    }
    const float d_sc = d * static_cast<float>(sc);
    const float dm_m = dmin * static_cast<float>(mn);

    const int chunk  = sb >> 1;
    const int hi_nib = sb & 1;
    const uint8_t* qptr = bp + 16 + chunk * 32 + sub4 * 8;
    const int shift = hi_nib * 4;
    half* out = dst + static_cast<size_t>(local_r) * K + kb * 256 + sb * 32 + sub4 * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float qv = static_cast<float>((qptr[i] >> shift) & 0x0Fu);
        out[i] = __float2half(fmaf(d_sc, qv, -dm_m));
    }
}

__global__ void kernel_dequant_q8_0_strip_f16(
    const void* __restrict__ vx, half* __restrict__ dst, int row0, int n_rows, int K) {
    const int nb_k = K >> 5;
    const int g_warp = (blockIdx.x * blockDim.y + threadIdx.y);
    const int local_r = g_warp / nb_k;
    const int kb      = g_warp - local_r * nb_k;
    const int lane    = threadIdx.x;
    if (local_r >= n_rows) return;

    const int row = row0 + local_r;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(vx)
        + (static_cast<size_t>(row) * nb_k + kb) * kQ8_0BlockBytes;
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
    const float d = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const int8_t q = reinterpret_cast<const int8_t*>(bp + 2)[lane];
    dst[static_cast<size_t>(local_r) * K + kb * 32 + lane] = __float2half(d * static_cast<float>(q));
}

__global__ void kernel_clamped_swiglu_merge(
    const float* __restrict__ gate, float* __restrict__ up_inout, int total, float clamp_limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        up_inout[i] = clamped_swiglu(gate[i], up_inout[i], clamp_limit);
    }
}

bool cublas_quant_gemm_f16(
    const void* vx, GgmlType w_type, const half* d_x_f16, float* dst,
    int M, int N, int K, int dst_ld, cudaStream_t stream) {
    if (!ensure_cublas_ready(stream)) return false;
    const int strip_n = std::min(N, kCublasWeightStripN);
    if (!ensure_dev_buf(g_cb_w_f16, g_cb_w_f16_cap, static_cast<size_t>(strip_n) * static_cast<size_t>(K))) {
        return false;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const dim3 blk(32, 4, 1);
    for (int row0 = 0; row0 < N; row0 += strip_n) {
        const int nr = std::min(strip_n, N - row0);
        if (w_type == GgmlType::kQ4_K) {
            const int total_warps = nr * (K >> 8);
            kernel_dequant_q4_k_strip_f16<<<(total_warps + 3) / 4, blk, 0, stream>>>(
                vx, g_cb_w_f16, row0, nr, K);
        } else {
            const int total_warps = nr * (K >> 5);
            kernel_dequant_q8_0_strip_f16<<<(total_warps + 3) / 4, blk, 0, stream>>>(
                vx, g_cb_w_f16, row0, nr, K);
        }
        const cublasStatus_t st = cublasGemmEx(
            g_cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            nr, M, K,
            &alpha,
            g_cb_w_f16, CUDA_R_16F, K,
            d_x_f16,    CUDA_R_16F, K,
            &beta,
            dst + row0, CUDA_R_32F, dst_ld,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

}  // namespace

void launch_quantize_q8_1(const float* d_x, BlockQ8_1* d_y, int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const dim3 grid((nb + 7) / 8, M, 1);
    const dim3 block(32, 8, 1);
    kernel_quantize_q8_1<<<grid, block, 0, stream>>>(d_x, d_y, M, K);
}

void launch_hc_mix_sinkhorn(
    const float* d_x_hc, const float* d_hc_fn, const float* d_hc_scale, const float* d_hc_base,
    float* d_pre, float* d_post, float* d_comb,
    int M, int H, float rms_eps, float hc_eps, int sinkhorn_iters, cudaStream_t stream) {
    const int hc_dim = kHcStreamCount * H;
    const size_t need_fn = static_cast<size_t>(M) * hc_dim;
    const size_t need_mx = static_cast<size_t>(M) * kHcMixDim;
    if (need_fn > g_hc_flat_norm_cap) {
        if (g_hc_flat_norm_buf != nullptr) cudaFree(g_hc_flat_norm_buf);
        cudaMalloc(&g_hc_flat_norm_buf, need_fn * sizeof(float));
        g_hc_flat_norm_cap = need_fn;
    }
    if (need_mx > g_hc_mix_cap) {
        if (g_hc_mix_buf != nullptr) cudaFree(g_hc_mix_buf);
        cudaMalloc(&g_hc_mix_buf, need_mx * sizeof(float));
        g_hc_mix_cap = need_mx;
    }

    kernel_hc_flat_rmsnorm<<<M, 256, 0, stream>>>(d_x_hc, g_hc_flat_norm_buf, M, hc_dim, rms_eps);
    cudaMemsetAsync(g_hc_mix_buf, 0, need_mx * sizeof(float), stream);

    const dim3 ggrid(kHcMixDim, 4, 1);  // 24 * 4 = 96 CTAs -> 2 full waves on 48-SM GB10
    int off = 0;
    while (off < M) {
        const int chunk = (M - off > 8) ? 8 : (M - off);
        const float* fn_c = g_hc_flat_norm_buf + static_cast<size_t>(off) * hc_dim;
        float* mx_c       = g_hc_mix_buf + static_cast<size_t>(off) * kHcMixDim;
        switch (chunk) {
            case 1: kernel_hc_fn_gemv_wonce<1><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 2: kernel_hc_fn_gemv_wonce<2><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 3: kernel_hc_fn_gemv_wonce<3><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 4: kernel_hc_fn_gemv_wonce<4><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 5: kernel_hc_fn_gemv_wonce<5><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 6: kernel_hc_fn_gemv_wonce<6><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 7: kernel_hc_fn_gemv_wonce<7><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            case 8: kernel_hc_fn_gemv_wonce<8><<<ggrid, 128, 0, stream>>>(d_hc_fn, fn_c, mx_c, hc_dim); break;
            default: break;
        }
        off += chunk;
    }

    kernel_hc_sinkhorn_from_mix<<<M, 32, 0, stream>>>(
        g_hc_mix_buf, d_hc_scale, d_hc_base, d_pre, d_post, d_comb, M, hc_eps, sinkhorn_iters);
}

void launch_hc_pre_rmsnorm_q8_1(
    const float* d_x_hc, const float* d_pre, const float* d_norm_w,
    float* d_x_norm_f32, BlockQ8_1* d_x_q8_1,
    int M, int H, float rms_eps, cudaStream_t stream) {
    kernel_hc_pre_rmsnorm_q8_1<<<M, 256, 0, stream>>>(
        d_x_hc, d_pre, d_norm_w, d_x_norm_f32, d_x_q8_1, M, H, rms_eps);
}

void launch_hc_post(
    const float* d_cur, const float* d_residual_hc, const float* d_post, const float* d_comb,
    float* d_dst_hc, int M, int H, cudaStream_t stream) {
    const dim3 grid((H + 255) / 256, M, 1);
    kernel_hc_post<<<grid, 256, 0, stream>>>(d_cur, d_residual_hc, d_post, d_comb, d_dst_hc, M, H);
}

void launch_dense_gemv_multi(
    const void* vx, GgmlType w_type, const BlockQ8_1* vy, float* dst,
    int M, int N, int K, cudaStream_t stream) {
    if (M >= kCublasPrefillMinM && K <= 8192 && (w_type == GgmlType::kQ4_K || w_type == GgmlType::kQ8_0)) {
        if (ensure_dev_buf(g_cb_x_f16, g_cb_x_f16_cap, static_cast<size_t>(M) * static_cast<size_t>(K))) {
            const int nb = K >> 5;
            const dim3 qgrid((nb + 7) / 8, M, 1);
            const dim3 qblk(32, 8, 1);
            kernel_dequant_q8_1_to_f16<<<qgrid, qblk, 0, stream>>>(vy, g_cb_x_f16, M, K, nb);
            if (cublas_quant_gemm_f16(vx, w_type, g_cb_x_f16, dst, M, N, K, N, stream)) {
                return;
            }
        }
    }
    const size_t y_stride = static_cast<size_t>(K >> 5);
    int off = 0;
    while (off < M) {
        const int chunk = (M - off > 8) ? 8 : (M - off);
        const BlockQ8_1* vy_c = vy + static_cast<size_t>(off) * y_stride;
        float* dst_c = dst + static_cast<size_t>(off) * static_cast<size_t>(N);
        switch (chunk) {
            case 1: dispatch_dense_m<1>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 2: dispatch_dense_m<2>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 3: dispatch_dense_m<3>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 4: dispatch_dense_m<4>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 5: dispatch_dense_m<5>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 6: dispatch_dense_m<6>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 7: dispatch_dense_m<7>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            case 8: dispatch_dense_m<8>(vx, w_type, vy_c, dst_c, N, K, stream); break;
            default: break;
        }
        off += chunk;
    }
}

void launch_fused_shexp_glu(
    const void* w_gate, const void* w_up, GgmlType w_type, const BlockQ8_1* vy, float* dst,
    int M, int N, int K, float clamp_limit, cudaStream_t stream) {
    if (M >= kCublasPrefillMinM && K <= 8192 && (w_type == GgmlType::kQ4_K || w_type == GgmlType::kQ8_0)) {
        const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
        if (ensure_dev_buf(g_cb_x_f16, g_cb_x_f16_cap, static_cast<size_t>(M) * static_cast<size_t>(K)) &&
            ensure_dev_buf(g_cb_gate_f32, g_cb_gate_cap, mn)) {
            const int nb = K >> 5;
            const dim3 qgrid((nb + 7) / 8, M, 1);
            const dim3 qblk(32, 8, 1);
            kernel_dequant_q8_1_to_f16<<<qgrid, qblk, 0, stream>>>(vy, g_cb_x_f16, M, K, nb);
            if (cublas_quant_gemm_f16(w_up,   w_type, g_cb_x_f16, dst,           M, N, K, N, stream) &&
                cublas_quant_gemm_f16(w_gate, w_type, g_cb_x_f16, g_cb_gate_f32, M, N, K, N, stream)) {
                const int tot = M * N;
                kernel_clamped_swiglu_merge<<<(tot + 255) / 256, 256, 0, stream>>>(
                    g_cb_gate_f32, dst, tot, clamp_limit);
                return;
            }
        }
    }
    const size_t y_stride = static_cast<size_t>(K >> 5);
    int off = 0;
    while (off < M) {
        const int chunk = (M - off > 8) ? 8 : (M - off);
        const BlockQ8_1* vy_c = vy + static_cast<size_t>(off) * y_stride;
        float* dst_c = dst + static_cast<size_t>(off) * static_cast<size_t>(N);
        switch (chunk) {
            case 1: dispatch_shexp_m<1>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 2: dispatch_shexp_m<2>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 3: dispatch_shexp_m<3>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 4: dispatch_shexp_m<4>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 5: dispatch_shexp_m<5>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 6: dispatch_shexp_m<6>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 7: dispatch_shexp_m<7>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            case 8: dispatch_shexp_m<8>(w_gate, w_up, w_type, vy_c, dst_c, N, K, clamp_limit, stream); break;
            default: break;
        }
        off += chunk;
    }
}

void launch_grouped_wo_a(
    const void* w_oa, GgmlType w_type, const BlockQ8_1* vy_grouped, float* dst,
    int M, int n_groups, int o_rank, int group_K, cudaStream_t stream) {
    if (M >= kCublasPrefillMinM && (w_type == GgmlType::kQ4_K || w_type == GgmlType::kQ8_0)) {
        const size_t need_x = static_cast<size_t>(M) * static_cast<size_t>(group_K);
        if (ensure_dev_buf(g_cb_x_f16, g_cb_x_f16_cap, need_x)) {
            const int y_group_blks = group_K >> 5;
            const int y_tok_stride = n_groups * y_group_blks;
            const int dst_stride   = n_groups * o_rank;
            const size_t row_bytes = (w_type == GgmlType::kQ4_K)
                ? (static_cast<size_t>(group_K >> 8) * kQ4_KBlockBytes)
                : (static_cast<size_t>(group_K >> 5) * kQ8_0BlockBytes);
            const size_t grp_w_bytes = static_cast<size_t>(o_rank) * row_bytes;
            const dim3 qgrid((y_group_blks + 7) / 8, M, 1);
            const dim3 qblk(32, 8, 1);
            bool ok = true;
            for (int grp = 0; grp < n_groups; ++grp) {
                const BlockQ8_1* vy_g = vy_grouped + static_cast<size_t>(grp) * y_group_blks;
                const uint8_t*   w_g  = reinterpret_cast<const uint8_t*>(w_oa) + static_cast<size_t>(grp) * grp_w_bytes;
                kernel_dequant_q8_1_to_f16<<<qgrid, qblk, 0, stream>>>(vy_g, g_cb_x_f16, M, group_K, y_tok_stride);
                if (!cublas_quant_gemm_f16(w_g, w_type, g_cb_x_f16, dst + grp * o_rank,
                                           M, o_rank, group_K, dst_stride, stream)) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }
    const size_t y_stride = static_cast<size_t>(n_groups) * static_cast<size_t>(group_K >> 5);
    const size_t d_stride = static_cast<size_t>(n_groups) * static_cast<size_t>(o_rank);
    int off = 0;
    while (off < M) {
        const int chunk = (M - off > 8) ? 8 : (M - off);
        const BlockQ8_1* vy_c = vy_grouped + static_cast<size_t>(off) * y_stride;
        float* dst_c = dst + static_cast<size_t>(off) * d_stride;
        switch (chunk) {
            case 1: dispatch_wo_a_m<1>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 2: dispatch_wo_a_m<2>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 3: dispatch_wo_a_m<3>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 4: dispatch_wo_a_m<4>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 5: dispatch_wo_a_m<5>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 6: dispatch_wo_a_m<6>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 7: dispatch_wo_a_m<7>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            case 8: dispatch_wo_a_m<8>(w_oa, w_type, vy_c, dst_c, n_groups, o_rank, group_K, stream); break;
            default: break;
        }
        off += chunk;
    }
}

void launch_gpu_router_topk(
    const float* d_x_norm, const __nv_bfloat16* d_gate_w, const float* d_exp_bias,
    int32_t* d_top_ids, float* d_top_weights,
    int M, int n_experts, int H, int top_k, bool norm_weights, float weight_scale, cudaStream_t stream) {
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(n_experts);
    if (need > g_router_logit_cap) {
        if (g_router_logit_buf != nullptr) cudaFree(g_router_logit_buf);
        cudaMalloc(&g_router_logit_buf, need * sizeof(float));
        g_router_logit_cap = need;
    }

    if (M >= kCublasPrefillMinM && ensure_cublas_ready(stream) &&
        ensure_dev_buf(g_cb_x_bf16, g_cb_x_bf16_cap, static_cast<size_t>(M) * static_cast<size_t>(H))) {
        const int tot = M * H;
        kernel_f32_to_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(d_x_norm, g_cb_x_bf16, tot);
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasGemmEx(g_cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         n_experts, M, H, &alpha,
                         d_gate_w,    CUDA_R_16BF, H,
                         g_cb_x_bf16, CUDA_R_16BF, H, &beta,
                         g_router_logit_buf, CUDA_R_32F, n_experts,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
            kernel_router_softplus_topk<<<M, 256, 0, stream>>>(
                g_router_logit_buf, d_exp_bias, d_top_ids, d_top_weights,
                M, n_experts, top_k, norm_weights, weight_scale);
            return;
        }
    }

    const dim3 rgrid((n_experts + 3) / 4, 1, 1);  // 96 CTAs for E=384 -> 2 full waves on 48-SM GB10
    const dim3 rblock(32, 4, 1);
    int off = 0;
    while (off < M) {
        const int chunk = (M - off > 8) ? 8 : (M - off);
        const float* xc = d_x_norm + static_cast<size_t>(off) * H;
        float* lc       = g_router_logit_buf + static_cast<size_t>(off) * n_experts;
        switch (chunk) {
            case 1: kernel_router_bf16_gemv_wonce<1><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 2: kernel_router_bf16_gemv_wonce<2><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 3: kernel_router_bf16_gemv_wonce<3><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 4: kernel_router_bf16_gemv_wonce<4><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 5: kernel_router_bf16_gemv_wonce<5><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 6: kernel_router_bf16_gemv_wonce<6><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 7: kernel_router_bf16_gemv_wonce<7><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            case 8: kernel_router_bf16_gemv_wonce<8><<<rgrid, rblock, 0, stream>>>(d_gate_w, xc, lc, n_experts, H); break;
            default: break;
        }
        off += chunk;
    }

    kernel_router_softplus_topk<<<M, 256, 0, stream>>>(
        g_router_logit_buf, d_exp_bias, d_top_ids, d_top_weights,
        M, n_experts, top_k, norm_weights, weight_scale);
}

void launch_gpu_group_hits_misses(
    const int32_t* d_top_ids, const int32_t* d_slot_table,
    GpuFusedExpertJob* d_hit_jobs, GpuMissDoorbell* m_doorbell,
    int M, int top_k, int n_experts, cudaStream_t stream) {
    kernel_gpu_group_hits_misses<<<1, 32, 0, stream>>>(
        d_top_ids, d_slot_table, d_hit_jobs, m_doorbell, M, top_k, n_experts);
}

}  // namespace sd_gpu
