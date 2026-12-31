// ============================================================================
// convert_tieq1x3_ldlq.cu
//
// SynapseDirect-TIEQ1 + Exact BlockLDLQ (2nd-Order Cholesky Hessian Feedback)
//   - 100% Training-Free (NO fine-tuning/distillation OOD drift!)
//   - 100% Identical 6,782,976 B/expert (97.03 GiB 100% RAM) format!
//   - ZERO decoder change, ZERO runtime speed overhead!
//   - Part A: Block-512 LDLQ on W_gate & W_up using exact H64 input Hessian H_in
//   - Part B: Reverse-Tier Block-128 LDLQ on W_down (Tier 0 -> Tier 1 -> Tier 2 LAST!)
//             using per-expert SwiGLU activation Hessian H_down!
// ============================================================================
#include "sd_tieq_v3_lut.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int kNumExperts    = 384;
constexpr int kFfnNeurons    = 2304;
constexpr int kHiddenDim     = 5120;
constexpr int kMxfp4RowBytes = 2720;
constexpr int kRecordBytes8k = 8192;
constexpr int kBlocksPerRow  = 10;    // 5120 / 512
constexpr int kTier2Bytes    = 5888;
constexpr int kTier1Bytes    = 2944;
constexpr int kTier0Bytes    = 1984;
constexpr int kMaxTierM      = 37;
constexpr float kClampLimit  = 7.0f;

__constant__ float c_fp4_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
__constant__ float2 c_lut10_f2[512];

__device__ __forceinline__ float2 load_lut10(int win) {
    float2 v = c_lut10_f2[win & 511];
    if (win >= 512) { v.x = -v.x; v.y = -v.y; }
    return v;
}

__global__ void kernel_mxfp4_to_fwht64(const uint8_t* __restrict__ src_8k, float* __restrict__ dst_rot, int n_neurons) {
    const int tile = blockIdx.x, row_id = blockIdx.y, t = threadIdx.x;
    const int neu = row_id / 3, proj = row_id - neu * 3;
    if (neu >= n_neurons) return;
    const uint8_t* rp = src_8k + static_cast<size_t>(neu) * kRecordBytes8k + proj * kMxfp4RowBytes;
    const int mblk = tile * 2 + (t >> 5), loc = t & 31;
    const uint8_t e8 = rp[mblk];
    float sc = 0.0f;
    if (e8 != 0u) { uint32_t fb = static_cast<uint32_t>(e8) << 23; sc = *reinterpret_cast<const float*>(&fb); }
    const uint8_t qb = rp[160 + mblk * 16 + (loc & 15)];
    const uint32_t code = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
    __shared__ float s[64];
    s[t] = c_fp4_e2m1[code] * sc;
    __syncthreads();
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) {
        float a = s[t], b = s[t ^ st]; __syncthreads();
        s[t] = (t & st) ? (b - a) : (a + b); __syncthreads();
    }
    dst_rot[static_cast<size_t>(row_id) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}

__global__ void kernel_x_f16_to_fwht64(const uint16_t* __restrict__ src_f16, float* __restrict__ dst_rot, int n_toks) {
    const int tile = blockIdx.x, tok = blockIdx.y, t = threadIdx.x;
    if (tok >= n_toks) return;
    __shared__ float s[64];
    s[t] = __half2float(__ushort_as_half(src_f16[static_cast<size_t>(tok) * kHiddenDim + tile * 64 + t]));
    __syncthreads();
#pragma unroll
    for (int st = 1; st < 64; st <<= 1) {
        float a = s[t], b = s[t ^ st]; __syncthreads();
        s[t] = (t & st) ? (b - a) : (a + b); __syncthreads();
    }
    dst_rot[static_cast<size_t>(tok) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}

__global__ void kernel_normalize_rows(const float* __restrict__ src, float* __restrict__ dst, int n_rows, int dim) {
    const int r = blockIdx.x, tid = threadIdx.x;
    if (r >= n_rows) return;
    const float* sr = src + static_cast<size_t>(r) * dim;
    float* dr = dst + static_cast<size_t>(r) * dim;
    float sum = 0.0f;
    for (int k = tid; k < dim; k += 256) { float v = sr[k]; sum += v * v; }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(fmaxf(tot / static_cast<float>(dim), 1e-12f));
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int k = tid; k < dim; k += 256) dr[k] = sr[k] * inv;
}

__global__ void kernel_add_damp_diag(float* H, int n, float damp_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) H[static_cast<size_t>(i) * n + i] += damp_val;
}

__global__ void kernel_neuron_down_norm2(const float* __restrict__ exp_rot, float* __restrict__ out_norm2) {
    const int i = blockIdx.x, t = threadIdx.x;
    const float* row = exp_rot + static_cast<size_t>(i * 3 + 2) * kHiddenDim;
    float sum = 0.0f;
    for (int k = t; k < kHiddenDim; k += 256) { float v = row[k]; sum += v * v; }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ float sr[8];
    if ((t & 31) == 0) sr[t >> 5] = sum;
    __syncthreads();
    if (t == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += sr[w]; out_norm2[i] = tot; }
}

__global__ void kernel_tok_energy_sum(const float* G, const float* U, const float* dn2, int n_tr, float* tok_tot) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= n_tr) return;
    float s = 0.0f;
    for (int i = tid; i < kFfnNeurons; i += 256) {
        size_t idx = static_cast<size_t>(t) * kFfnNeurons + i;
        float g = fminf(G[idx], kClampLimit), u = fmaxf(-kClampLimit, fminf(U[idx], kClampLimit));
        float h = (g / (1.0f + __expf(-g))) * u;
        s += h * h * dn2[i];
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    __shared__ float sr[8];
    if ((tid & 31) == 0) sr[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += sr[w]; tok_tot[t] = fmaxf(tot, 1e-12f); }
}

__global__ void kernel_swiglu_importance(const float* G, const float* U, const float* dn2, const float* tok_tot,
                                         const uint8_t* rmsk, int n_tr, float* out_g, float* out_r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kFfnNeurons) return;
    const double d2 = static_cast<double>(dn2[i]);
    double sg = 0.0, sr = 0.0; int cr = 0;
    for (int t = 0; t < n_tr; ++t) {
        size_t idx = static_cast<size_t>(t) * kFfnNeurons + i;
        float g = fminf(G[idx], kClampLimit), u = fmaxf(-kClampLimit, fminf(U[idx], kClampLimit));
        float h = (g / (1.0f + __expf(-g))) * u;
        double f = (static_cast<double>(h) * static_cast<double>(h) * d2) / static_cast<double>(tok_tot[t]);
        sg += f; if (rmsk[t]) { sr += f; ++cr; }
    }
    out_g[i] = static_cast<float>(sg / fmax(1.0, static_cast<double>(n_tr)));
    out_r[i] = (cr > 0) ? static_cast<float>(sr / static_cast<double>(cr)) : 0.0f;
}

__global__ void kernel_swiglu_act(const float* G, const float* U, float* H_out, int n_total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) return;
    float g = fminf(G[idx], kClampLimit), u = fmaxf(-kClampLimit, fminf(U[idx], kClampLimit));
    H_out[idx] = (g / (1.0f + __expf(-g))) * u;
}

__global__ void kernel_gather_perm_proj(const float* __restrict__ exp_rot, const int32_t* __restrict__ perm,
                                        int proj, float* __restrict__ dst) {
    const int ni = blockIdx.x;
    const int orig = perm[ni];
    const float* src = exp_rot + static_cast<size_t>(orig * 3 + proj) * kHiddenDim;
    float* out = dst + static_cast<size_t>(ni) * kHiddenDim;
    for (int k = threadIdx.x; k < kHiddenDim; k += 256) out[k] = src[k];
}

__global__ void kernel_scatter_perm_proj(const float* __restrict__ src_perm, const int32_t* __restrict__ perm,
                                         int proj, float* __restrict__ dst_exp_rot) {
    const int ni = blockIdx.x;
    const int orig = perm[ni];
    const float* src = src_perm + static_cast<size_t>(ni) * kHiddenDim;
    float* out = dst_exp_rot + static_cast<size_t>(orig * 3 + proj) * kHiddenDim;
    for (int k = threadIdx.x; k < kHiddenDim; k += 256) out[k] = src[k];
}

__global__ void kernel_gather_h_perm_norm(const float* __restrict__ H_col, const int32_t* __restrict__ perm,
                                          int n_tr, float* __restrict__ H_perm_row) {
    const int t = blockIdx.x;
    if (t >= n_tr) return;
    float sum = 0.0f;
    for (int ni = threadIdx.x; ni < kFfnNeurons; ni += 256) {
        float v = H_col[static_cast<size_t>(t) * kFfnNeurons + perm[ni]];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ float sr[8];
    if ((threadIdx.x & 31) == 0) sr[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += sr[w];
        sr[0] = rsqrtf(fmaxf(tot / static_cast<float>(kFfnNeurons), 1e-12f));
    }
    __syncthreads();
    const float inv = sr[0];
    for (int ni = threadIdx.x; ni < kFfnNeurons; ni += 256) {
        H_perm_row[static_cast<size_t>(t) * kFfnNeurons + ni] = H_col[static_cast<size_t>(t) * kFfnNeurons + perm[ni]] * inv;
    }
}

__device__ void encode_block_r3_l10(
    float* sm_x, float* sm_dp, uint16_t* sm_bt, int tid,
    uint8_t* dst_payload_96b, uint16_t* dst_scale_u16,
    bool sub_in_place, float* recon_accum_512) {

    constexpr int kNSt = 128, kSteps = 256, kSpT = 4;
    float lsum = 0.0f;
    for (int i = tid; i < 512; i += 32) { float v = sm_x[i]; lsum += v * v; }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, lsum, 0) * (1.0f / 512.0f) + 1e-12f);

    for (int i = tid; i < kNSt; i += 32) sm_dp[i] = (i == 0) ? 0.0f : 1e20f;
    __syncwarp();

    for (int t = 0; t < kSteps; ++t) {
        const float x0 = sm_x[t * 2 + 0] * inv_rms, x1 = sm_x[t * 2 + 1] * inv_rms;
        float next_dp[kSpT]; uint16_t packed_p = 0u;
#pragma unroll
        for (int si = 0; si < kSpT; ++si) {
            const int ns = tid * kSpT + si, inp = ns & 7, base_st = ns >> 3;
            float best_cost = 1e30f; int best_p = 0;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int pst = (p << 4) | base_st;
                const float2 c = load_lut10((pst << 3) | inp);
                const float d0 = x0 - c.x, d1 = x1 - c.y;
                const float cost = sm_dp[pst] + d0 * d0 + d1 * d1;
                if (cost < best_cost) { best_cost = cost; best_p = p; }
            }
            next_dp[si] = best_cost;
            packed_p |= static_cast<uint16_t>(best_p << (si * 3));
        }
        sm_bt[t * 32 + tid] = packed_p;
        __syncwarp();
#pragma unroll
        for (int si = 0; si < kSpT; ++si) sm_dp[tid * kSpT + si] = next_dp[si];
        __syncwarp();
    }

    if (tid == 0) {
        int cur_st = 0; float best_d = sm_dp[0];
        for (int s = 1; s < kNSt; ++s) if (sm_dp[s] < best_d) { best_d = sm_dp[s]; cur_st = s; }
        uint32_t out_u32[24];
#pragma unroll
        for (int i = 0; i < 24; ++i) out_u32[i] = 0u;
        float num = 0.0f, den = 0.0f;
        uint8_t step_inp[kSteps]; float2 step_hat[kSteps];
        for (int t = kSteps - 1; t >= 0; --t) {
            const int th = cur_st >> 2, si = cur_st & 3;
            const int p = (sm_bt[t * 32 + th] >> (si * 3)) & 7;
            const int inp = cur_st & 7, pst = (p << 4) | (cur_st >> 3);
            const float2 c = load_lut10((pst << 3) | inp);
            step_inp[t] = static_cast<uint8_t>(inp); step_hat[t] = c;
            num += sm_x[t * 2 + 0] * c.x + sm_x[t * 2 + 1] * c.y;
            den += c.x * c.x + c.y * c.y;
            cur_st = pst;
        }
        const __half sc_h = __float2half((den > 1e-12f) ? (num / den) : 0.0f);
        const float sc_f = __half2float(sc_h);
        for (int t = 0; t < kSteps; ++t) {
            const int bit_pos = (kSteps - 1 - t) * 3, w = bit_pos >> 5, sh = bit_pos & 31;
            const uint32_t v = static_cast<uint32_t>(step_inp[t]);
            out_u32[w] |= (v << sh);
            if (sh > 29 && w + 1 < 24) out_u32[w + 1] |= (v >> (32 - sh));
        }
        std::memcpy(dst_payload_96b, out_u32, 96);
        *dst_scale_u16 = __half_as_ushort(sc_h);
        if (sub_in_place) {
            for (int t = 0; t < kSteps; ++t) { sm_x[t * 2] -= step_hat[t].x * sc_f; sm_x[t * 2 + 1] -= step_hat[t].y * sc_f; }
        }
        if (recon_accum_512 != nullptr) {
            for (int t = 0; t < kSteps; ++t) { recon_accum_512[t * 2] += step_hat[t].x * sc_f; recon_accum_512[t * 2 + 1] += step_hat[t].y * sc_f; }
        }
    }
    __syncwarp();
}

__global__ void kernel_quant_one_block_512(
    const float* __restrict__ W_cur,
    const float* __restrict__ W_orig,
    int blk_idx, int proj, int n_hi, int n_mid,
    uint8_t* __restrict__ out_exp,
    float*   __restrict__ W_hat,
    float*   __restrict__ err_512)
{
    const int ni = blockIdx.x;
    const int tid = threadIdx.x;
    const int off = blk_idx * 512;
    const float* x_src  = W_cur  + static_cast<size_t>(ni) * kHiddenDim + off;
    const float* x_orig = W_orig + static_cast<size_t>(ni) * kHiddenDim + off;
    float*       r_dst  = W_hat  + static_cast<size_t>(ni) * kHiddenDim + off;

    __shared__ float    sm_x[512];
    __shared__ float    sm_dp[256];
    __shared__ uint16_t sm_bt16[256 * 32];
    __shared__ float    sm_red[2];

    for (int i = tid; i < 512; i += 64) { sm_x[i] = x_src[i]; r_dst[i] = 0.0f; }
    __syncthreads();

    uint8_t* base_hi  = out_exp;
    uint8_t* base_mid = base_hi  + static_cast<size_t>(n_hi)  * kTier2Bytes;
    uint8_t* base_lo  = base_mid + static_cast<size_t>(n_mid) * kTier1Bytes;

    if (ni < n_hi) {
        if (tid < 32) {
            uint8_t* rec1 = base_hi + static_cast<size_t>(ni) * kTier2Bytes;
            uint8_t* p1 = rec1 + proj * 960 + blk_idx * 96;
            uint16_t* s1 = reinterpret_cast<uint16_t*>(rec1 + 2880) + proj * 10 + blk_idx;
            if (proj == 0 && blk_idx == 0 && tid == 0) *reinterpret_cast<uint32_t*>(rec1 + 2940) = 0u;
            encode_block_r3_l10(sm_x, sm_dp, sm_bt16, tid, p1, s1, true, r_dst);

            uint8_t* rec2 = rec1 + kTier1Bytes;
            uint8_t* p2 = rec2 + proj * 960 + blk_idx * 96;
            uint16_t* s2 = reinterpret_cast<uint16_t*>(rec2 + 2880) + proj * 10 + blk_idx;
            if (proj == 0 && blk_idx == 0 && tid == 0) *reinterpret_cast<uint32_t*>(rec2 + 2940) = 0u;
            encode_block_r3_l10(sm_x, sm_dp, sm_bt16, tid, p2, s2, false, r_dst);
        }
    } else if (ni < n_hi + n_mid) {
        if (tid < 32) {
            const int l = ni - n_hi;
            uint8_t* rec1 = base_mid + static_cast<size_t>(l) * kTier1Bytes;
            uint8_t* p1 = rec1 + proj * 960 + blk_idx * 96;
            uint16_t* s1 = reinterpret_cast<uint16_t*>(rec1 + 2880) + proj * 10 + blk_idx;
            if (proj == 0 && blk_idx == 0 && tid == 0) *reinterpret_cast<uint32_t*>(rec1 + 2940) = 0u;
            encode_block_r3_l10(sm_x, sm_dp, sm_bt16, tid, p1, s1, false, r_dst);
        }
    } else {
        uint8_t* sm_bt8 = reinterpret_cast<uint8_t*>(sm_bt16);
        float lsum = 0.0f;
        for (int i = tid; i < 512; i += 64) { float v = sm_x[i]; lsum += v * v; }
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, o);
        if ((tid & 31) == 0) sm_red[tid >> 5] = lsum;
        __syncthreads();
        if (tid == 0) sm_red[0] = rsqrtf((sm_red[0] + sm_red[1]) * (1.0f / 512.0f) + 1e-12f);
        __syncthreads();
        const float inv_rms = sm_red[0];

        for (int i = tid; i < 256; i += 64) sm_dp[i] = (i == 0) ? 0.0f : 1e20f;
        __syncthreads();
        for (int t = 0; t < 256; ++t) {
            const float x0 = sm_x[t * 2] * inv_rms, x1 = sm_x[t * 2 + 1] * inv_rms;
            float next_dp[4]; uint8_t packed_p = 0u;
#pragma unroll
            for (int si = 0; si < 4; ++si) {
                const int ns = tid * 4 + si, inp = ns & 3, base_st = ns >> 2;
                float best_cost = 1e30f; int best_p = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pst = (p << 6) | base_st;
                    const float2 c = load_lut10((pst << 2) | inp);
                    const float d0 = x0 - c.x, d1 = x1 - c.y;
                    const float cost = sm_dp[pst] + d0 * d0 + d1 * d1;
                    if (cost < best_cost) { best_cost = cost; best_p = p; }
                }
                next_dp[si] = best_cost;
                packed_p |= static_cast<uint8_t>(best_p << (si * 2));
            }
            sm_bt8[t * 64 + tid] = packed_p;
            __syncthreads();
#pragma unroll
            for (int si = 0; si < 4; ++si) sm_dp[tid * 4 + si] = next_dp[si];
            __syncthreads();
        }
        if (tid == 0) {
            int cur_st = 0; float best_d = sm_dp[0];
            for (int s = 1; s < 256; ++s) if (sm_dp[s] < best_d) { best_d = sm_dp[s]; cur_st = s; }
            uint32_t out_u32[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) out_u32[i] = 0u;
            float num = 0.0f, den = 0.0f;
            uint8_t step_inp[256]; float2 step_hat[256];
            for (int t = 255; t >= 0; --t) {
                const int th = cur_st >> 2, si = cur_st & 3;
                const int p = (sm_bt8[t * 64 + th] >> (si * 2)) & 3;
                const int inp = cur_st & 3, pst = (p << 6) | (cur_st >> 2);
                const float2 c = load_lut10((pst << 2) | inp);
                step_inp[t] = static_cast<uint8_t>(inp); step_hat[t] = c;
                num += sm_x[t * 2] * c.x + sm_x[t * 2 + 1] * c.y;
                den += c.x * c.x + c.y * c.y;
                cur_st = pst;
            }
            const __half sc_h = __float2half((den > 1e-12f) ? (num / den) : 0.0f);
            const float sc_f = __half2float(sc_h);
            for (int t = 0; t < 256; ++t) {
                const int bp = (255 - t) * 2;
                out_u32[bp >> 5] |= (static_cast<uint32_t>(step_inp[t]) << (bp & 31));
            }
            const int l = ni - (n_hi + n_mid);
            uint8_t* rec = base_lo + static_cast<size_t>(l) * kTier0Bytes;
            std::memcpy(rec + proj * 640 + blk_idx * 64, out_u32, 64);
            reinterpret_cast<uint16_t*>(rec + 1920)[proj * 10 + blk_idx] = __half_as_ushort(sc_h);
            if (proj == 0 && blk_idx == 0) *reinterpret_cast<uint32_t*>(rec + 1980) = 0u;
            for (int t = 0; t < 256; ++t) { r_dst[t * 2] = step_hat[t].x * sc_f; r_dst[t * 2 + 1] = step_hat[t].y * sc_f; }
        }
    }
    __syncthreads();
    if (err_512 != nullptr) {
        float* e_dst = err_512 + static_cast<size_t>(ni) * 512;
        for (int i = tid; i < 512; i += 64) e_dst[i] = x_orig[i] - r_dst[i];
    }
}

__global__ void kernel_quant_down_neuron_block(
    const float* __restrict__ W_cur,
    const float* __restrict__ W_orig,
    int ni_b, int ni_cnt, int n_hi, int n_mid,
    uint8_t* __restrict__ out_exp,
    float*   __restrict__ W_hat,
    float*   __restrict__ err_blk)
{
    const int blk_idx = blockIdx.x;
    const int loc_ni  = blockIdx.y;
    const int ni      = ni_b + loc_ni;
    const int tid     = threadIdx.x;
    if (loc_ni >= ni_cnt) return;

    const int off = blk_idx * 512;
    const float* x_src  = W_cur  + static_cast<size_t>(ni) * kHiddenDim + off;
    const float* x_orig = W_orig + static_cast<size_t>(ni) * kHiddenDim + off;
    float*       r_dst  = W_hat  + static_cast<size_t>(ni) * kHiddenDim + off;

    __shared__ float    sm_x[512];
    __shared__ float    sm_dp[256];
    __shared__ uint16_t sm_bt16[256 * 32];
    __shared__ float    sm_red[2];

    for (int i = tid; i < 512; i += 64) { sm_x[i] = x_src[i]; r_dst[i] = 0.0f; }
    __syncthreads();

    uint8_t* base_hi  = out_exp;
    uint8_t* base_mid = base_hi  + static_cast<size_t>(n_hi)  * kTier2Bytes;
    uint8_t* base_lo  = base_mid + static_cast<size_t>(n_mid) * kTier1Bytes;

    if (ni < n_hi) {
        if (tid < 32) {
            uint8_t* rec1 = base_hi + static_cast<size_t>(ni) * kTier2Bytes;
            encode_block_r3_l10(sm_x, sm_dp, sm_bt16, tid, rec1 + 1920 + blk_idx * 96,
                                reinterpret_cast<uint16_t*>(rec1 + 2880) + 20 + blk_idx, true, r_dst);
            uint8_t* rec2 = rec1 + kTier1Bytes;
            encode_block_r3_l10(sm_x, sm_dp, sm_bt16, tid, rec2 + 1920 + blk_idx * 96,
                                reinterpret_cast<uint16_t*>(rec2 + 2880) + 20 + blk_idx, false, r_dst);
        }
    } else if (ni < n_hi + n_mid) {
        if (tid < 32) {
            uint8_t* rec1 = base_mid + static_cast<size_t>(ni - n_hi) * kTier1Bytes;
            encode_block_r3_l10(sm_x, sm_dp, sm_bt16, tid, rec1 + 1920 + blk_idx * 96,
                                reinterpret_cast<uint16_t*>(rec1 + 2880) + 20 + blk_idx, false, r_dst);
        }
    } else {
        uint8_t* sm_bt8 = reinterpret_cast<uint8_t*>(sm_bt16);
        float lsum = 0.0f;
        for (int i = tid; i < 512; i += 64) { float v = sm_x[i]; lsum += v * v; }
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, o);
        if ((tid & 31) == 0) sm_red[tid >> 5] = lsum;
        __syncthreads();
        if (tid == 0) sm_red[0] = rsqrtf((sm_red[0] + sm_red[1]) * (1.0f / 512.0f) + 1e-12f);
        __syncthreads();
        const float inv_rms = sm_red[0];
        for (int i = tid; i < 256; i += 64) sm_dp[i] = (i == 0) ? 0.0f : 1e20f;
        __syncthreads();
        for (int t = 0; t < 256; ++t) {
            const float x0 = sm_x[t * 2] * inv_rms, x1 = sm_x[t * 2 + 1] * inv_rms;
            float next_dp[4]; uint8_t packed_p = 0u;
#pragma unroll
            for (int si = 0; si < 4; ++si) {
                const int ns = tid * 4 + si, inp = ns & 3, base_st = ns >> 2;
                float best_cost = 1e30f; int best_p = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pst = (p << 6) | base_st;
                    const float2 c = load_lut10((pst << 2) | inp);
                    const float d0 = x0 - c.x, d1 = x1 - c.y;
                    const float cost = sm_dp[pst] + d0 * d0 + d1 * d1;
                    if (cost < best_cost) { best_cost = cost; best_p = p; }
                }
                next_dp[si] = best_cost; packed_p |= static_cast<uint8_t>(best_p << (si * 2));
            }
            sm_bt8[t * 64 + tid] = packed_p; __syncthreads();
#pragma unroll
            for (int si = 0; si < 4; ++si) sm_dp[tid * 4 + si] = next_dp[si]; __syncthreads();
        }
        if (tid == 0) {
            int cur_st = 0; float best_d = sm_dp[0];
            for (int s = 1; s < 256; ++s) if (sm_dp[s] < best_d) { best_d = sm_dp[s]; cur_st = s; }
            uint32_t out_u32[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) out_u32[i] = 0u;
            float num = 0.0f, den = 0.0f;
            uint8_t step_inp[256]; float2 step_hat[256];
            for (int t = 255; t >= 0; --t) {
                const int th = cur_st >> 2, si = cur_st & 3;
                const int p = (sm_bt8[t * 64 + th] >> (si * 2)) & 3;
                const int inp = cur_st & 3, pst = (p << 6) | (cur_st >> 2);
                const float2 c = load_lut10((pst << 2) | inp);
                step_inp[t] = static_cast<uint8_t>(inp); step_hat[t] = c;
                num += sm_x[t * 2] * c.x + sm_x[t * 2 + 1] * c.y;
                den += c.x * c.x + c.y * c.y;
                cur_st = pst;
            }
            const __half sc_h = __float2half((den > 1e-12f) ? (num / den) : 0.0f);
            const float sc_f = __half2float(sc_h);
            for (int t = 0; t < 256; ++t) { const int bp = (255 - t) * 2; out_u32[bp >> 5] |= (static_cast<uint32_t>(step_inp[t]) << (bp & 31)); }
            uint8_t* rec = base_lo + static_cast<size_t>(ni - (n_hi + n_mid)) * kTier0Bytes;
            std::memcpy(rec + 1280 + blk_idx * 64, out_u32, 64);
            reinterpret_cast<uint16_t*>(rec + 1920)[20 + blk_idx] = __half_as_ushort(sc_h);
            for (int t = 0; t < 256; ++t) { r_dst[t * 2] = step_hat[t].x * sc_f; r_dst[t * 2 + 1] = step_hat[t].y * sc_f; }
        }
    }
    __syncthreads();
    if (err_blk != nullptr) {
        float* e_dst = err_blk + static_cast<size_t>(loc_ni) * kHiddenDim + off;
        for (int i = tid; i < 512; i += 64) e_dst[i] = x_orig[i] - r_dst[i];
    }
}

void init_lut() {
    std::vector<float2> f10(512);
    for (int i = 0; i < 512; ++i) {
        __half2 h2 = *reinterpret_cast<const __half2*>(&kHostTieqV3LutL10[i]);
        f10[i] = __half22float2(h2);
    }
    cudaMemcpyToSymbol(c_lut10_f2, f10.data(), f10.size() * sizeof(float2));
}

bool compute_block_ldlq_matrix(cusolverDnHandle_t cusolver, cublasHandle_t cublas,
                               float* d_H, int D, int blk_sz, float* d_ws, int ws_len, int* d_info) {
    cusolverDnSpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, D, d_H, D, d_ws, ws_len, d_info);
    int h_info = 0;
    cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_info != 0) {
        std::fprintf(stderr, "ERROR: cusolverDnSpotrf failed info=%d (D=%d)\n", h_info, D);
        return false;
    }
    const int n_blks = D / blk_sz;
    const float one = 1.0f;
    for (int k = 0; k < n_blks - 1; ++k) {
        const int col0 = k * blk_sz;
        const int row0 = (k + 1) * blk_sz;
        const int m    = D - row0;
        const float* Lkk = d_H + static_cast<size_t>(col0) * D + col0;
        float*       Lbk = d_H + static_cast<size_t>(col0) * D + row0;
        cublasStrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    m, blk_sz, &one, Lkk, D, Lbk, D);
    }
    return true;
}

void eval_swiglu_val(cublasHandle_t cb, const float* d_W_rot, const float* d_X_va_rot, int n_va,
                     float* d_G, float* d_U, float* d_H, float* d_Y) {
    float one = 1.0f, zero = 0.0f;
    cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_va, kHiddenDim,
                &one, d_W_rot, 3 * kHiddenDim, d_X_va_rot, kHiddenDim, &zero, d_G, kFfnNeurons);
    cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_va, kHiddenDim,
                &one, d_W_rot + kHiddenDim, 3 * kHiddenDim, d_X_va_rot, kHiddenDim, &zero, d_U, kFfnNeurons);
    kernel_swiglu_act<<<(kFfnNeurons * n_va + 255) / 256, 256>>>(d_G, d_U, d_H, kFfnNeurons * n_va);
    cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, kHiddenDim, n_va, kFfnNeurons,
                &one, d_W_rot + 2 * kHiddenDim, 3 * kHiddenDim, d_H, kFfnNeurons, &zero, d_Y, kHiddenDim);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <layer> <calib40.bin> <in_mxfp4.bin> <out.bin> <out_m.bin> [--eval-val] [--max-exps N] [--damp F] [--no-ldlq] [--uniform]\n", argv[0]);
        return 1;
    }
    const int layer_idx      = std::atoi(argv[1]);
    const std::string cal_fn = argv[2];
    const std::string in_fn  = argv[3];
    const std::string out_fn = argv[4];
    const std::string m_fn   = argv[5];
    bool eval_val = false;
    int max_exps  = kNumExperts;
    float damp    = 0.05f;
    bool use_ldlq = true;
    bool use_down_ldlq = true;
    bool force_uniform = false;
    std::string hess_fn;
    for (int i = 6; i < argc; ++i) {
        if (std::strcmp(argv[i], "--eval-val") == 0) eval_val = true;
        else if (std::strcmp(argv[i], "--max-exps") == 0 && i + 1 < argc) max_exps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--damp") == 0 && i + 1 < argc) damp = static_cast<float>(std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--no-ldlq") == 0) use_ldlq = false;
        else if (std::strcmp(argv[i], "--no-down-ldlq") == 0) use_down_ldlq = false;
        else if (std::strcmp(argv[i], "--uniform") == 0) force_uniform = true;
        else if (std::strcmp(argv[i], "--hessian") == 0 && i + 1 < argc) hess_fn = argv[++i];
    }

    init_lut();
    cublasHandle_t cublas; cublasCreate(&cublas);
    cusolverDnHandle_t cusolver; cusolverDnCreate(&cusolver);

    FILE* fc = std::fopen(cal_fn.c_str(), "rb");
    if (!fc) { std::perror("fopen calib"); return 1; }
    int32_t hdr[4]; if (std::fread(hdr, 4, 4, fc) != 4) return 1;
    const int L = hdr[0], N = hdr[1], H = hdr[2], K = hdr[3];
    std::vector<uint8_t> splits(N); if (std::fread(splits.data(), 1, N, fc) != static_cast<size_t>(N)) return 1;
    const size_t lx = static_cast<size_t>(N) * H * 2, lt = static_cast<size_t>(N) * K * 2;
    std::fseek(fc, static_cast<long>((lx + lt) * layer_idx), SEEK_CUR);
    std::vector<uint16_t> h_x_all(N * H); std::vector<int16_t> h_top_all(N * K);
    if (std::fread(h_x_all.data(), 1, lx, fc) != lx) return 1;
    if (std::fread(h_top_all.data(), 1, lt, fc) != lt) return 1;
    std::fclose(fc);

    std::vector<int> tr_idx, va_idx;
    for (int t = 0; t < N; ++t) {
        const bool is_bos = (N == 512) &&
            (t == 0 || t == 96 || t == 192 || t == 288 || t == 384 || t == 416 || t == 448 || t == 480);
        if (is_bos) continue;
        if (splits[t] == 0) tr_idx.push_back(t); else va_idx.push_back(t);
    }
    const int n_tr = static_cast<int>(tr_idx.size()), n_va = static_cast<int>(va_idx.size());
    std::vector<uint16_t> h_x_tr(n_tr * H), h_x_va(n_va * H);
    std::vector<std::vector<uint8_t>> routed_tr(kNumExperts, std::vector<uint8_t>(n_tr, 0));
    std::vector<int> routed_tr_cnt(kNumExperts, 0);
    std::vector<std::vector<int>> routed_va(kNumExperts);
    for (int i = 0; i < n_tr; ++i) {
        int t = tr_idx[i];
        std::memcpy(&h_x_tr[i * H], &h_x_all[t * H], H * 2);
        for (int ki = 0; ki < K; ++ki) {
            int e = h_top_all[t * K + ki];
            if (e >= 0 && e < kNumExperts && !routed_tr[e][i]) { routed_tr[e][i] = 1; routed_tr_cnt[e]++; }
        }
    }
    for (int i = 0; i < n_va; ++i) {
        int t = va_idx[i];
        std::memcpy(&h_x_va[i * H], &h_x_all[t * H], H * 2);
        for (int ki = 0; ki < K; ++ki) {
            int e = h_top_all[t * K + ki];
            if (e >= 0 && e < kNumExperts) routed_va[e].push_back(i);
        }
    }

    uint16_t* d_xf16; float *d_x_tr_rot, *d_x_tr_norm, *d_x_va_rot;
    cudaMalloc(&d_xf16, static_cast<size_t>(std::max(n_tr, n_va)) * H * 2);
    cudaMalloc(&d_x_tr_rot, static_cast<size_t>(n_tr) * H * 4);
    cudaMalloc(&d_x_tr_norm, static_cast<size_t>(n_tr) * H * 4);
    cudaMalloc(&d_x_va_rot, static_cast<size_t>(n_va) * H * 4);
    cudaMemcpy(d_xf16, h_x_tr.data(), static_cast<size_t>(n_tr) * H * 2, cudaMemcpyHostToDevice);
    kernel_x_f16_to_fwht64<<<dim3(80, n_tr), 64>>>(d_xf16, d_x_tr_rot, n_tr);
    kernel_normalize_rows<<<n_tr, 256>>>(d_x_tr_rot, d_x_tr_norm, n_tr, H);
    if (n_va > 0) {
        cudaMemcpy(d_xf16, h_x_va.data(), static_cast<size_t>(n_va) * H * 2, cudaMemcpyHostToDevice);
        kernel_x_f16_to_fwht64<<<dim3(80, n_va), 64>>>(d_xf16, d_x_va_rot, n_va);
    }
    cudaFree(d_xf16);

    float *d_H_in = nullptr, *d_H_down = nullptr, *d_ws = nullptr;
    int *d_info = nullptr;
    int ws_in = 0, ws_dn = 0;
    cudaMalloc(&d_H_in,   static_cast<size_t>(H) * H * 4);
    cudaMalloc(&d_H_down, static_cast<size_t>(kFfnNeurons) * kFfnNeurons * 4);
    cudaMalloc(&d_info,   sizeof(int));
    cusolverDnSpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, H, d_H_in, H, &ws_in);
    cusolverDnSpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, kFfnNeurons, d_H_down, kFfnNeurons, &ws_dn);
    const int ws_len = std::max(ws_in, ws_dn);
    cudaMalloc(&d_ws, static_cast<size_t>(ws_len) * 4);

    if (use_ldlq) {
        if (!hess_fn.empty()) {
            FILE* fh = std::fopen(hess_fn.c_str(), "rb");
            if (!fh) { std::perror("fopen hess"); return 1; }
            int32_t hhdr[3]; if (std::fread(hhdr, 4, 3, fh) != 3) return 1;
            const size_t h_elems = static_cast<size_t>(H) * H;
            std::fseek(fh, static_cast<long>(h_elems * 4u * static_cast<size_t>(layer_idx)), SEEK_CUR);
            std::vector<float> h_hin(h_elems);
            if (std::fread(h_hin.data(), 4, h_elems, fh) != h_elems) return 1;
            std::fclose(fh);
            cudaMemcpy(d_H_in, h_hin.data(), h_elems * 4u, cudaMemcpyHostToDevice);
        } else {
            const float alpha_h = 1.0f / static_cast<float>(n_tr), zero = 0.0f;
            cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, H, H, n_tr, &alpha_h,
                        d_x_tr_norm, H, d_x_tr_norm, H, &zero, d_H_in, H);
        }
        kernel_add_damp_diag<<<(H + 255) / 256, 256>>>(d_H_in, H, damp);
        if (!compute_block_ldlq_matrix(cusolver, cublas, d_H_in, H, 512, d_ws, ws_len, d_info)) return 1;
    }

    const size_t in_exp_bytes = static_cast<size_t>(kFfnNeurons) * kRecordBytes8k;
    const size_t out_exp_bytes = static_cast<size_t>(kTieqV3ExpertBytes);
    const size_t proj_elems = static_cast<size_t>(kFfnNeurons) * H;
    uint8_t *d_in, *d_out, *d_rmsk;
    float *d_rot, *d_W_orig, *d_W_cur, *d_W_hat, *d_err512, *d_err_dn;
    float *d_G, *d_U, *d_Hact, *d_Hperm, *d_dn2, *d_tok_tot, *d_imp_g, *d_imp_r;
    float *d_recon = nullptr, *d_Y_ref = nullptr, *d_Y_q = nullptr;
    int32_t *d_perm;
    cudaMalloc(&d_in, in_exp_bytes); cudaMalloc(&d_out, out_exp_bytes); cudaMalloc(&d_rmsk, n_tr);
    cudaMalloc(&d_rot, proj_elems * 3 * 4);
    cudaMalloc(&d_W_orig, proj_elems * 4); cudaMalloc(&d_W_cur, proj_elems * 4); cudaMalloc(&d_W_hat, proj_elems * 4);
    cudaMalloc(&d_err512, static_cast<size_t>(kFfnNeurons) * 512 * 4);
    cudaMalloc(&d_err_dn, 128u * H * 4);
    cudaMalloc(&d_G, static_cast<size_t>(kFfnNeurons) * std::max(n_tr, n_va) * 4);
    cudaMalloc(&d_U, static_cast<size_t>(kFfnNeurons) * std::max(n_tr, n_va) * 4);
    cudaMalloc(&d_Hact, static_cast<size_t>(kFfnNeurons) * std::max(n_tr, n_va) * 4);
    cudaMalloc(&d_Hperm, static_cast<size_t>(n_tr) * kFfnNeurons * 4);
    cudaMalloc(&d_dn2, kFfnNeurons * 4); cudaMalloc(&d_tok_tot, n_tr * 4);
    cudaMalloc(&d_imp_g, kFfnNeurons * 4); cudaMalloc(&d_imp_r, kFfnNeurons * 4);
    cudaMalloc(&d_perm, kFfnNeurons * 4);
    if (eval_val) {
        cudaMalloc(&d_recon, proj_elems * 3 * 4);
        cudaMalloc(&d_Y_ref, static_cast<size_t>(H) * n_va * 4);
        cudaMalloc(&d_Y_q,   static_cast<size_t>(H) * n_va * 4);
    }

    FILE* fin = std::fopen(in_fn.c_str(), "rb"); FILE* fout = std::fopen(out_fn.c_str(), "wb");
    if (!fin || !fout) { std::perror("fopen"); return 1; }
    std::vector<uint8_t> h_in(in_exp_bytes), h_out(out_exp_bytes), h_m_table(kNumExperts, 0);
    std::vector<float> h_ig(kFfnNeurons), h_ir(kFfnNeurons), h_Y_ref, h_Y_q;
    std::vector<double> imp(kFfnNeurons), pref_w(kFfnNeurons + 1);
    std::vector<int32_t> perm(kFfnNeurons);
    if (eval_val) { h_Y_ref.resize(static_cast<size_t>(H) * n_va); h_Y_q.resize(static_cast<size_t>(H) * n_va); }

    constexpr double d_hi = 0.0226, d_mid = 0.1640, d_lo = 0.2889;
    double sum_m = 0.0;
    double val_sig_all = 0.0, val_err_all = 0.0, val_sig_rt = 0.0, val_err_rt = 0.0, val_cos_rt = 0.0, val_cnt_rt = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    const float one = 1.0f, zero = 0.0f;

    for (int e = 0; e < max_exps; ++e) {
        if (std::fread(h_in.data(), 1, in_exp_bytes, fin) != in_exp_bytes) return 1;
        cudaMemcpy(d_in, h_in.data(), in_exp_bytes, cudaMemcpyHostToDevice);
        kernel_mxfp4_to_fwht64<<<dim3(80, kFfnNeurons * 3), 64>>>(d_in, d_rot, kFfnNeurons);

        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, H, &one, d_rot, 3 * H, d_x_tr_rot, H, &zero, d_G, kFfnNeurons);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, H, &one, d_rot + H, 3 * H, d_x_tr_rot, H, &zero, d_U, kFfnNeurons);
        kernel_neuron_down_norm2<<<kFfnNeurons, 256>>>(d_rot, d_dn2);
        kernel_tok_energy_sum<<<n_tr, 256>>>(d_G, d_U, d_dn2, n_tr, d_tok_tot);
        cudaMemcpy(d_rmsk, routed_tr[e].data(), n_tr, cudaMemcpyHostToDevice);
        kernel_swiglu_importance<<<(kFfnNeurons + 255) / 256, 256>>>(d_G, d_U, d_dn2, d_tok_tot, d_rmsk, n_tr, d_imp_g, d_imp_r);
        cudaMemcpy(h_ig.data(), d_imp_g, kFfnNeurons * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ir.data(), d_imp_r, kFfnNeurons * 4, cudaMemcpyDeviceToHost);

        double sgs = 0.0, srs = 0.0;
        for (int i = 0; i < kFfnNeurons; ++i) { sgs += h_ig[i]; srs += h_ir[i]; }
        double alpha = (routed_tr_cnt[e] > 0 && srs > 1e-18) ? (double(routed_tr_cnt[e]) / (routed_tr_cnt[e] + 16.0)) : 0.0;
        for (int i = 0; i < kFfnNeurons; ++i) {
            double gn = (sgs > 1e-18) ? h_ig[i] / sgs : 1.0 / kFfnNeurons;
            double rn = (srs > 1e-18) ? h_ir[i] / srs : gn;
            imp[i] = (1.0 - alpha) * gn + alpha * rn;
        }
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int a, int b) { return imp[a] > imp[b]; });
        int best_m = 0;
        if (!force_uniform) {
            pref_w[0] = 0.0;
            for (int i = 0; i < kFfnNeurons; ++i) pref_w[i + 1] = pref_w[i] + std::pow(std::max(imp[perm[i]], 1e-18), 0.80);
            double tot_w = pref_w[kFfnNeurons];
            double best_cost = d_mid * tot_w;
            for (int m = 1; m <= kMaxTierM; ++m) {
                int nh = 15 * m, ilo = kFfnNeurons - 46 * m;
                double c = d_hi * pref_w[nh] + d_mid * (pref_w[ilo] - pref_w[nh]) + d_lo * (tot_w - pref_w[ilo]);
                if (c < best_cost) { best_cost = c; best_m = m; }
            }
        }
        h_m_table[e] = static_cast<uint8_t>(best_m); sum_m += best_m;
        const int n_hi = 15 * best_m, n_mid = kFfnNeurons - 61 * best_m;
        cudaMemcpy(d_perm, perm.data(), kFfnNeurons * 4, cudaMemcpyHostToDevice);

        // Part A: W_gate (proj=0) and W_up (proj=1) with Block-512 LDLQ (b = 9 down to 0)
        for (int proj = 0; proj < 2; ++proj) {
            kernel_gather_perm_proj<<<kFfnNeurons, 256>>>(d_rot, d_perm, proj, d_W_orig);
            cudaMemcpy(d_W_cur, d_W_orig, proj_elems * 4, cudaMemcpyDeviceToDevice);
            for (int b = kBlocksPerRow - 1; b >= 0; --b) {
                kernel_quant_one_block_512<<<kFfnNeurons, 64>>>(
                    d_W_cur, d_W_orig, b, proj, n_hi, n_mid, d_out, d_W_hat,
                    (use_ldlq && b > 0) ? d_err512 : nullptr);
                if (use_ldlq && b > 0) {
                    const int n_rem = b * 512;
                    const float* U_blk = d_H_in + static_cast<size_t>(b * 512);
                    cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n_rem, kFfnNeurons, 512,
                                &one, U_blk, H, d_err512, 512, &one, d_W_cur, H);
                }
            }
            if (eval_val) kernel_scatter_perm_proj<<<kFfnNeurons, 256>>>(d_W_hat, d_perm, proj, d_recon);
        }

        // Part B: W_down (proj=2) with optional Reverse-Tier Block-128 LDLQ
        const bool dn_ldlq = use_ldlq && use_down_ldlq;
        kernel_gather_perm_proj<<<kFfnNeurons, 256>>>(d_rot, d_perm, 2, d_W_orig);
        cudaMemcpy(d_W_cur, d_W_orig, proj_elems * 4, cudaMemcpyDeviceToDevice);
        if (dn_ldlq) {
            kernel_swiglu_act<<<(kFfnNeurons * n_tr + 255) / 256, 256>>>(d_G, d_U, d_Hact, kFfnNeurons * n_tr);
            kernel_gather_h_perm_norm<<<n_tr, 256>>>(d_Hact, d_perm, n_tr, d_Hperm);
            const float ah = 1.0f / static_cast<float>(n_tr);
            cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, kFfnNeurons, kFfnNeurons, n_tr, &ah,
                        d_Hperm, kFfnNeurons, d_Hperm, kFfnNeurons, &zero, d_H_down, kFfnNeurons);
            kernel_add_damp_diag<<<(kFfnNeurons + 255) / 256, 256>>>(d_H_down, kFfnNeurons, damp);
            if (!compute_block_ldlq_matrix(cusolver, cublas, d_H_down, kFfnNeurons, 128, d_ws, ws_len, d_info)) return 1;
        }
        constexpr int kDnBlk = 128;
        constexpr int kDnNBlks = kFfnNeurons / kDnBlk;
        for (int b = kDnNBlks - 1; b >= 0; --b) {
            const int ni_b = b * kDnBlk;
            kernel_quant_down_neuron_block<<<dim3(kBlocksPerRow, kDnBlk), 64>>>(
                d_W_cur, d_W_orig, ni_b, kDnBlk, n_hi, n_mid, d_out, d_W_hat,
                (dn_ldlq && b > 0) ? d_err_dn : nullptr);
            if (dn_ldlq && b > 0) {
                const float* U_dn = d_H_down + static_cast<size_t>(ni_b);
                cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, H, ni_b, kDnBlk,
                            &one, d_err_dn, H, U_dn, kFfnNeurons, &one, d_W_cur, H);
            }
        }
        if (eval_val) kernel_scatter_perm_proj<<<kFfnNeurons, 256>>>(d_W_hat, d_perm, 2, d_recon);

        cudaMemcpy(h_out.data(), d_out, out_exp_bytes, cudaMemcpyDeviceToHost);
        if (std::fwrite(h_out.data(), 1, out_exp_bytes, fout) != out_exp_bytes) return 1;

        if (eval_val && n_va > 0) {
            eval_swiglu_val(cublas, d_rot,   d_x_va_rot, n_va, d_G, d_U, d_Hact, d_Y_ref);
            eval_swiglu_val(cublas, d_recon, d_x_va_rot, n_va, d_G, d_U, d_Hact, d_Y_q);
            cudaMemcpy(h_Y_ref.data(), d_Y_ref, h_Y_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_Y_q.data(),   d_Y_q,   h_Y_q.size() * 4,   cudaMemcpyDeviceToHost);
            for (int vt = 0; vt < n_va; ++vt) {
                size_t base = static_cast<size_t>(vt) * H;
                double st = 0.0, et = 0.0;
                for (int k = 0; k < H; ++k) { double r = h_Y_ref[base + k], d = r - h_Y_q[base + k]; st += r * r; et += d * d; }
                if (st > 1e-12) { val_sig_all += 1.0; val_err_all += et / st; }
            }
            for (int vt : routed_va[e]) {
                size_t base = static_cast<size_t>(vt) * H;
                double st = 0.0, et = 0.0, dt = 0.0, nt = 0.0;
                for (int k = 0; k < H; ++k) {
                    double r = h_Y_ref[base + k], y = h_Y_q[base + k];
                    st += r * r; et += (r - y) * (r - y); dt += r * y; nt += y * y;
                }
                if (st > 1e-12) {
                    val_sig_rt += 1.0; val_err_rt += et / st;
                    val_cos_rt += dt / std::sqrt(st * std::max(nt, 1e-18)); val_cnt_rt += 1.0;
                }
            }
        }
    }
    std::fclose(fin); std::fclose(fout);
    FILE* fm = std::fopen(m_fn.c_str(), "wb"); std::fwrite(h_m_table.data(), 1, kNumExperts, fm); std::fclose(fm);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* tag = force_uniform ? (use_ldlq ? "UNI+LDLQ" : "UNI+RTN ") : (use_ldlq ? "T13+LDLQ" : "T13+RTN ");
    std::printf("[%s L%02d damp=%.3f] exps=%d avg_m=%.2f | %.2fs", tag, layer_idx, damp, max_exps, sum_m / max_exps, sec);
    if (eval_val && val_sig_all > 0.0) {
        double sq_all = 10.0 * std::log10(val_sig_all / std::max(val_err_all, 1e-18));
        double sq_rt  = 10.0 * std::log10(val_sig_rt  / std::max(val_err_rt,  1e-18));
        double cos_rt = val_cos_rt / std::max(val_cnt_rt, 1.0);
        std::printf(" | VAL_ALL=%.2fdB | VAL_ROUTED=%.2fdB (cos %.4f)", sq_all, sq_rt, cos_rt);
    }
    std::printf("\n");
    return 0;
}
