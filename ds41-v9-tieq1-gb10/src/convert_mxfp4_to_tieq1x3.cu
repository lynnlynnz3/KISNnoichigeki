// ============================================================================
// convert_mxfp4_to_tieq1x3.cu
//
// SynapseDirect-TIEQ1 (TIEQ1 x TIEQ3) Offline GPU Converter for DS41-552B
//   - Restores TIEQ1 offline SwiGLU neuron importance permutation (pi_e) +
//     per-expert exact DP 3-tier bit allocation on top of SynapseDirect L=10
//     Trellis, preserving the EXACT 6,782,976 B/expert (97.03 GiB 100% RAM)
//     slot size with ZERO runtime permutation overhead and ONE shared 2 KiB LUT!
//
// Exact Byte-Conservation Identity (0 B waste):
//   Tier 2 (High, 3.062 bpw, 2-Stage L10): 5,888 B/neuron  (16.46 dB, d=0.0226)
//   Tier 1 (Mid,  1.531 bpw, 1-Stage L10): 2,944 B/neuron  ( 7.85 dB, d=0.1640)
//   Tier 0 (Low,  1.031 bpw, 1-bit  L10):  1,984 B/neuron  ( 5.39 dB, d=0.2889)
//   15 * 5888 + 46 * 1984 = 179,584 B == 61 * 2944 B!
//   For m_e in {0..37}: n_hi = 15*m_e, n_mid = 2304 - 61*m_e, n_lo = 46*m_e
//   Total = n_hi*5888 + n_mid*2944 + n_lo*1984 == 6,782,976 B/expert ALWAYS!
// ============================================================================
#include "sd_tieq_v3_lut.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

constexpr int kNumExperts      = 384;
constexpr int kFfnNeurons      = 2304;
constexpr int kHiddenDim       = 5120;
constexpr int kMxfp4RowBytes   = 2720;
constexpr int kRecordBytes8k   = 8192;
constexpr int kBlocksPerRow    = kHiddenDim / kTieqV3BlockElems; // 10
constexpr int kTier2Bytes      = 5888; // 2 * 2944
constexpr int kTier1Bytes      = 2944;
constexpr int kTier0Bytes      = 1984; // 3 * 10 * 64 + 64 scales
constexpr int kTier0BlkBytes   = 64;   // 256 pairs x 2 bits = 64 B
constexpr int kMaxTierM        = 37;   // 61 * 37 = 2257 <= 2304
constexpr float kClampLimit    = 7.0f; // DS41 SwiGLU clamp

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

// ============================================================================
// Step 1: Dequantize MXFP4 8K -> H64-rotated FP32 [n_neurons * 3, 5120]
// ============================================================================
__global__ void kernel_mxfp4_to_fwht64(
    const uint8_t* __restrict__ src_8k,
    float*         __restrict__ dst_rot,
    int n_neurons) {

    const int tile   = blockIdx.x;
    const int row_id = blockIdx.y;
    const int t      = threadIdx.x;
    const int neu    = row_id / 3;
    const int proj   = row_id - neu * 3;
    if (neu >= n_neurons) return;

    const uint8_t* row_ptr = src_8k + static_cast<size_t>(neu) * kRecordBytes8k + proj * kMxfp4RowBytes;
    const int mblk = tile * 2 + (t >> 5);
    const int loc  = t & 31;

    const uint8_t e8 = row_ptr[mblk];
    float sc = 0.0f;
    if (e8 != 0u) {
        const uint32_t fbits = static_cast<uint32_t>(e8) << 23;
        sc = *reinterpret_cast<const float*>(&fbits);
    }
    const uint8_t qb = row_ptr[160 + mblk * 16 + (loc & 15)];
    const uint32_t code = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);

    __shared__ float s[64];
    s[t] = c_fp4_e2m1[code] * sc;
    __syncthreads();

#pragma unroll
    for (int stride = 1; stride < 64; stride <<= 1) {
        const float a = s[t];
        const float b = s[t ^ stride];
        __syncthreads();
        s[t] = (t & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    dst_rot[static_cast<size_t>(row_id) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}

// ============================================================================
// Apply FWHT-64 to calibration input vectors x [N, 5120] (FP16 -> H64 FP32)
// ============================================================================
__global__ void kernel_x_f16_to_fwht64(
    const uint16_t* __restrict__ src_f16,
    float*          __restrict__ dst_rot,
    int n_toks) {

    const int tile = blockIdx.x;
    const int tok  = blockIdx.y;
    const int t    = threadIdx.x;
    if (tok >= n_toks) return;

    const uint16_t bits = src_f16[static_cast<size_t>(tok) * kHiddenDim + tile * 64 + t];
    __shared__ float s[64];
    s[t] = __half2float(__ushort_as_half(bits));
    __syncthreads();

#pragma unroll
    for (int stride = 1; stride < 64; stride <<= 1) {
        const float a = s[t];
        const float b = s[t ^ stride];
        __syncthreads();
        s[t] = (t & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    dst_rot[static_cast<size_t>(tok) * kHiddenDim + tile * 64 + t] = s[t] * 0.125f;
}

// ============================================================================
// Compute per-neuron ||down_i||^2 and SwiGLU importance (global + routed)
//   G, U are column-major [2304, N_tr]
// ============================================================================
__global__ void kernel_neuron_down_norm2(
    const float* __restrict__ exp_rot, // [2304 * 3, 5120]
    float*       __restrict__ out_norm2) {

    const int i = blockIdx.x;
    const int t = threadIdx.x; // 0..255
    const float* row = exp_rot + static_cast<size_t>(i * 3 + 2) * kHiddenDim;
    float sum = 0.0f;
    for (int k = t; k < kHiddenDim; k += 256) {
        const float v = row[k];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ float s_red[8];
    if ((t & 31) == 0) s_red[t >> 5] = sum;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        out_norm2[i] = tot;
    }
}

__global__ void kernel_tok_energy_sum(
    const float* __restrict__ G,
    const float* __restrict__ U,
    const float* __restrict__ down_n2,
    int n_tr,
    float* __restrict__ tok_tot) {
    const int t = blockIdx.x;
    if (t >= n_tr) return;
    const int tid = threadIdx.x; // 0..255
    float s = 0.0f;
    for (int i = tid; i < kFfnNeurons; i += 256) {
        const size_t idx = static_cast<size_t>(t) * kFfnNeurons + i;
        const float g = fminf(G[idx], kClampLimit);
        const float u = fmaxf(-kClampLimit, fminf(U[idx], kClampLimit));
        const float h = (g / (1.0f + __expf(-g))) * u;
        s += h * h * down_n2[i];
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    __shared__ float sr[8];
    if ((tid & 31) == 0) sr[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sr[w];
        tok_tot[t] = fmaxf(tot, 1e-12f);
    }
}

__global__ void kernel_swiglu_importance(
    const float*   __restrict__ G,         // [2304, N_tr] col-major
    const float*   __restrict__ U,         // [2304, N_tr] col-major
    const float*   __restrict__ down_n2,   // [2304]
    const float*   __restrict__ tok_tot,   // [N_tr] per-token total output energy
    const uint8_t* __restrict__ routed_msk,// [N_tr]
    int n_tr,
    float* __restrict__ out_global,        // [2304]
    float* __restrict__ out_routed) {      // [2304]

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kFfnNeurons) return;
    const double dn2 = static_cast<double>(down_n2[i]);
    double sg = 0.0, sr = 0.0;
    int cr = 0;
    for (int t = 0; t < n_tr; ++t) {
        const size_t idx = static_cast<size_t>(t) * kFfnNeurons + i;
        const float g = fminf(G[idx], kClampLimit);
        const float u = fmaxf(-kClampLimit, fminf(U[idx], kClampLimit));
        const float h = (g / (1.0f + __expf(-g))) * u;
        const double frac = (static_cast<double>(h) * static_cast<double>(h) * dn2) / static_cast<double>(tok_tot[t]);
        sg += frac;
        if (routed_msk[t]) { sr += frac; ++cr; }
    }
    out_global[i] = static_cast<float>(sg / fmax(1.0, static_cast<double>(n_tr)));
    out_routed[i] = (cr > 0) ? static_cast<float>(sr / static_cast<double>(cr)) : 0.0f;
}

// Compute SwiGLU hidden h = SiLU(clamp(G)) * clamp(U) in-place into H_out [2304, N_va]
__global__ void kernel_swiglu_act(
    const float* __restrict__ G,
    const float* __restrict__ U,
    float*       __restrict__ H_out,
    int n_total) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) return;
    const float g = fminf(G[idx], kClampLimit);
    const float u = fmaxf(-kClampLimit, fminf(U[idx], kClampLimit));
    H_out[idx] = (g / (1.0f + __expf(-g))) * u;
}

// ============================================================================
// Device helper: 1-pass L=10, r=3 (1.531 bpw, 96 B) Viterbi on sm_x[512]
//   - THREADS == 32 (1 warp, kNSt = 128, kSpT = 4)
//   - Writes 96 bytes payload + FP16 scale; if sub_in_place, subtracts sc*hat from sm_x!
// ============================================================================
__device__ void encode_block_r3_l10(
    float*    sm_x,
    float*    sm_dp,
    uint16_t* sm_bt,
    int       tid,
    uint8_t*  dst_payload_96b,
    uint16_t* dst_scale_u16,
    bool      sub_in_place,
    float*    recon_accum_512) {

    constexpr int kNSt     = 128;
    constexpr int kSteps   = 256;
    constexpr int kSpT     = 4;

    float lsum = 0.0f;
    for (int i = tid; i < 512; i += 32) {
        const float v = sm_x[i];
        lsum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    const float rms = sqrtf(__shfl_sync(0xFFFFFFFFu, lsum, 0) * (1.0f / 512.0f) + 1e-12f);
    const float inv_rms = 1.0f / rms;

    for (int i = tid; i < kNSt; i += 32) sm_dp[i] = (i == 0) ? 0.0f : 1e20f;
    __syncwarp();

    for (int t = 0; t < kSteps; ++t) {
        const float x0 = sm_x[t * 2 + 0] * inv_rms;
        const float x1 = sm_x[t * 2 + 1] * inv_rms;
        float next_dp[kSpT];
        uint16_t packed_p = 0u;
#pragma unroll
        for (int si = 0; si < kSpT; ++si) {
            const int ns = tid * kSpT + si;
            const int inp = ns & 7;
            const int base_st = ns >> 3;
            float best_cost = 1e30f;
            int best_p = 0;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int pst = (p << 4) | base_st;
                const int win = (pst << 3) | inp;
                const float2 c = load_lut10(win);
                const float d0 = x0 - c.x;
                const float d1 = x1 - c.y;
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
        int cur_st = 0;
        float best_d = sm_dp[0];
        for (int s = 1; s < kNSt; ++s) {
            if (sm_dp[s] < best_d) { best_d = sm_dp[s]; cur_st = s; }
        }
        uint32_t out_u32[24];
#pragma unroll
        for (int i = 0; i < 24; ++i) out_u32[i] = 0u;

        float num = 0.0f, den = 0.0f;
        uint8_t step_inp[kSteps];
        float2  step_hat[kSteps];
        for (int t = kSteps - 1; t >= 0; --t) {
            const int th = cur_st >> 2;
            const int si = cur_st & 3;
            const int p  = (sm_bt[t * 32 + th] >> (si * 3)) & 7;
            const int inp = cur_st & 7;
            const int pst = (p << 4) | (cur_st >> 3);
            const int win = (pst << 3) | inp;
            const float2 c = load_lut10(win);
            step_inp[t] = static_cast<uint8_t>(inp);
            step_hat[t] = c;
            num += sm_x[t * 2 + 0] * c.x + sm_x[t * 2 + 1] * c.y;
            den += c.x * c.x + c.y * c.y;
            cur_st = pst;
        }
        const __half sc_h = __float2half((den > 1e-12f) ? (num / den) : 0.0f);
        const float  sc_f = __half2float(sc_h);

        for (int t = 0; t < kSteps; ++t) {
            const int bit_pos = (kSteps - 1 - t) * 3;
            const int w = bit_pos >> 5;
            const int sh = bit_pos & 31;
            const uint32_t v = static_cast<uint32_t>(step_inp[t]);
            out_u32[w] |= (v << sh);
            if (sh > 29 && w + 1 < 24) out_u32[w + 1] |= (v >> (32 - sh));
        }
        std::memcpy(dst_payload_96b, out_u32, 96);
        *dst_scale_u16 = __half_as_ushort(sc_h);

        if (sub_in_place) {
            for (int t = 0; t < kSteps; ++t) {
                sm_x[t * 2 + 0] -= step_hat[t].x * sc_f;
                sm_x[t * 2 + 1] -= step_hat[t].y * sc_f;
            }
        }
        if (recon_accum_512 != nullptr) {
            for (int t = 0; t < kSteps; ++t) {
                recon_accum_512[t * 2 + 0] += step_hat[t].x * sc_f;
                recon_accum_512[t * 2 + 1] += step_hat[t].y * sc_f;
            }
        }
    }
    __syncwarp();
}

// ============================================================================
// Tier 2 (2-Stage L10, 5,888 B/neuron) & Tier 1 (1-Stage L10, 2,944 B/neuron)
// ============================================================================
template <bool kTwoStage>
__global__ void kernel_viterbi_tier12(
    const float*   __restrict__ exp_rot,   // [2304 * 3, 5120]
    const int32_t* __restrict__ perm,      // [2304]
    int neu_offset,                        // 0 for Tier2, n_hi for Tier1
    int n_count,                           // n_hi or n_mid
    uint8_t*       __restrict__ out_base,  // start of Tier2 or Tier1 in expert buffer
    float*         __restrict__ recon_rot) // optional [2304 * 3, 5120] (null if unused)
{
    const int blk_idx = blockIdx.x; // 0..9
    const int row_loc = blockIdx.y; // 0..(n_count * 3 - 1)
    const int tid     = threadIdx.x; // 0..31
    const int ni      = row_loc / 3;
    const int proj    = row_loc - ni * 3;
    if (ni >= n_count) return;

    const int orig_neu = perm[neu_offset + ni];
    const int orig_row = orig_neu * 3 + proj;
    const float* x_src = exp_rot + static_cast<size_t>(orig_row) * kHiddenDim + blk_idx * 512;
    float* r_dst = (recon_rot != nullptr)
        ? (recon_rot + static_cast<size_t>(orig_row) * kHiddenDim + blk_idx * 512)
        : nullptr;

    __shared__ float    sm_x[512];
    __shared__ float    sm_dp[128];
    __shared__ uint16_t sm_bt[256 * 32];

    for (int i = tid; i < 512; i += 32) {
        sm_x[i] = x_src[i];
        if (r_dst != nullptr) r_dst[i] = 0.0f;
    }
    __syncwarp();

    constexpr size_t kStride = kTwoStage ? kTier2Bytes : kTier1Bytes;
    uint8_t* rec1 = out_base + static_cast<size_t>(ni) * kStride;
    uint8_t*  p1  = rec1 + proj * 960 + blk_idx * 96;
    uint16_t* s1  = reinterpret_cast<uint16_t*>(rec1 + 2880) + proj * 10 + blk_idx;
    if (proj == 0 && blk_idx == 0 && tid == 0) {
        *reinterpret_cast<uint32_t*>(rec1 + 2940) = 0u;
    }

    encode_block_r3_l10(sm_x, sm_dp, sm_bt, tid, p1, s1, kTwoStage, r_dst);

    if constexpr (kTwoStage) {
        uint8_t* rec2 = rec1 + kTier1Bytes;
        uint8_t*  p2  = rec2 + proj * 960 + blk_idx * 96;
        uint16_t* s2  = reinterpret_cast<uint16_t*>(rec2 + 2880) + proj * 10 + blk_idx;
        if (proj == 0 && blk_idx == 0 && tid == 0) {
            *reinterpret_cast<uint32_t*>(rec2 + 2940) = 0u;
        }
        encode_block_r3_l10(sm_x, sm_dp, sm_bt, tid, p2, s2, false, r_dst);
    }
}

// ============================================================================
// Tier 0 (1-bit L=10 Trellis r=2, k=2, 1,984 B/neuron, SAME 2 KiB L10 LUT!)
//   - THREADS = 64 (2 warps), kNSt = 256, kSpT = 4, sm_bt = 256 * 64 = 16 KiB!
//   - Packs 256 x 2-bit inputs at bit (255 - t) * 2 into 16 x uint32 (64 B)
// ============================================================================
__global__ void kernel_viterbi_tier0(
    const float*   __restrict__ exp_rot,
    const int32_t* __restrict__ perm,
    int neu_offset,                        // n_hi + n_mid
    int n_count,                           // n_lo
    uint8_t*       __restrict__ out_base,  // start of Tier0 in expert buffer
    float*         __restrict__ recon_rot) // optional
{
    constexpr int kNSt   = 256;
    constexpr int kSteps = 256;
    constexpr int kSpT   = 4;

    const int blk_idx = blockIdx.x; // 0..9
    const int row_loc = blockIdx.y; // 0..(n_count * 3 - 1)
    const int tid     = threadIdx.x; // 0..63
    const int ni      = row_loc / 3;
    const int proj    = row_loc - ni * 3;
    if (ni >= n_count) return;

    const int orig_neu = perm[neu_offset + ni];
    const int orig_row = orig_neu * 3 + proj;
    const float* x_src = exp_rot + static_cast<size_t>(orig_row) * kHiddenDim + blk_idx * 512;
    float* r_dst = (recon_rot != nullptr)
        ? (recon_rot + static_cast<size_t>(orig_row) * kHiddenDim + blk_idx * 512)
        : nullptr;

    __shared__ float   sm_x[512];
    __shared__ float   sm_dp[kNSt];
    __shared__ uint8_t sm_bt[kSteps * 64]; // 16 KiB: 4 states x 2 bits = 8 bits/thread/step!
    __shared__ float   sm_red[2];

    float lsum = 0.0f;
    for (int i = tid; i < 512; i += 64) {
        const float v = x_src[i];
        sm_x[i] = v;
        lsum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if ((tid & 31) == 0) sm_red[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) sm_red[0] = sqrtf((sm_red[0] + sm_red[1]) * (1.0f / 512.0f) + 1e-12f);
    __syncthreads();
    const float inv_rms = 1.0f / sm_red[0];

    for (int i = tid; i < kNSt; i += 64) sm_dp[i] = (i == 0) ? 0.0f : 1e20f;
    __syncthreads();

    for (int t = 0; t < kSteps; ++t) {
        const float x0 = sm_x[t * 2 + 0] * inv_rms;
        const float x1 = sm_x[t * 2 + 1] * inv_rms;
        float next_dp[kSpT];
        uint8_t packed_p = 0u;
#pragma unroll
        for (int si = 0; si < kSpT; ++si) {
            const int ns = tid * kSpT + si;
            const int inp = ns & 3;
            const int base_st = ns >> 2;
            float best_cost = 1e30f;
            int best_p = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int pst = (p << 6) | base_st;
                const int win = (pst << 2) | inp;
                const float2 c = load_lut10(win);
                const float d0 = x0 - c.x;
                const float d1 = x1 - c.y;
                const float cost = sm_dp[pst] + d0 * d0 + d1 * d1;
                if (cost < best_cost) { best_cost = cost; best_p = p; }
            }
            next_dp[si] = best_cost;
            packed_p |= static_cast<uint8_t>(best_p << (si * 2));
        }
        sm_bt[t * 64 + tid] = packed_p;
        __syncthreads();
#pragma unroll
        for (int si = 0; si < kSpT; ++si) sm_dp[tid * kSpT + si] = next_dp[si];
        __syncthreads();
    }

    if (tid == 0) {
        int cur_st = 0;
        float best_d = sm_dp[0];
        for (int s = 1; s < kNSt; ++s) {
            if (sm_dp[s] < best_d) { best_d = sm_dp[s]; cur_st = s; }
        }
        uint32_t out_u32[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) out_u32[i] = 0u;

        float num = 0.0f, den = 0.0f;
        uint8_t step_inp[kSteps];
        float2  step_hat[kSteps];
        for (int t = kSteps - 1; t >= 0; --t) {
            const int th  = cur_st >> 2;
            const int si  = cur_st & 3;
            const int p   = (sm_bt[t * 64 + th] >> (si * 2)) & 3;
            const int inp = cur_st & 3;
            const int pst = (p << 6) | (cur_st >> 2);
            const int win = (pst << 2) | inp;
            const float2 c = load_lut10(win);
            step_inp[t] = static_cast<uint8_t>(inp);
            step_hat[t] = c;
            num += sm_x[t * 2 + 0] * c.x + sm_x[t * 2 + 1] * c.y;
            den += c.x * c.x + c.y * c.y;
            cur_st = pst;
        }
        const __half sc_h = __float2half((den > 1e-12f) ? (num / den) : 0.0f);
        const float  sc_f = __half2float(sc_h);

        for (int t = 0; t < kSteps; ++t) {
            const int bit_pos = (kSteps - 1 - t) * 2;
            const int w  = bit_pos >> 5;
            const int sh = bit_pos & 31;
            out_u32[w] |= (static_cast<uint32_t>(step_inp[t]) << sh);
        }

        uint8_t* rec = out_base + static_cast<size_t>(ni) * kTier0Bytes;
        std::memcpy(rec + proj * 640 + blk_idx * 64, out_u32, 64);
        reinterpret_cast<uint16_t*>(rec + 1920)[proj * 10 + blk_idx] = __half_as_ushort(sc_h);
        if (proj == 0 && blk_idx == 0) *reinterpret_cast<uint32_t*>(rec + 1980) = 0u;

        if (r_dst != nullptr) {
            for (int t = 0; t < kSteps; ++t) {
                r_dst[t * 2 + 0] = step_hat[t].x * sc_f;
                r_dst[t * 2 + 1] = step_hat[t].y * sc_f;
            }
        }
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

// Evaluate exact SwiGLU output Y [5120, N_va] (col-major) on GPU from weights W_rot [2304*3, 5120]
void eval_swiglu_val(
    cublasHandle_t handle,
    const float* d_W_rot,    // [2304 * 3, 5120]
    const float* d_X_va_rot, // [N_va, 5120] row-major == [5120, N_va] col-major
    int n_va,
    float* d_G,              // [2304, N_va]
    float* d_U,              // [2304, N_va]
    float* d_H,              // [2304, N_va]
    float* d_Y)              // [5120, N_va]
{
    const float one = 1.0f, zero = 0.0f;
    // G = W_gate * X_va^T: A is [5120, 2304] lda=15360 (op=T), B is [5120, N_va] ldb=5120 (op=N)
    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_va, kHiddenDim,
                &one, d_W_rot + 0 * kHiddenDim, 3 * kHiddenDim,
                d_X_va_rot, kHiddenDim, &zero, d_G, kFfnNeurons);
    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_va, kHiddenDim,
                &one, d_W_rot + 1 * kHiddenDim, 3 * kHiddenDim,
                d_X_va_rot, kHiddenDim, &zero, d_U, kFfnNeurons);
    const int tot = kFfnNeurons * n_va;
    kernel_swiglu_act<<<(tot + 255) / 256, 256>>>(d_G, d_U, d_H, tot);
    // Y = W_down^T * H: W_down is [5120, 2304] col-major lda=15360 (op=N), H is [2304, N_va] ldb=2304 (op=N)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, kHiddenDim, n_va, kFfnNeurons,
                &one, d_W_rot + 2 * kHiddenDim, 3 * kHiddenDim,
                d_H, kFfnNeurons, &zero, d_Y, kHiddenDim);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr,
            "Usage: %s <layer_idx> <calib40.bin> <in_mxfp4_hot.bin> <out_tieq1x3.bin> <out_m_384.bin> [--eval-val] [--max-exps N] [--shrink P]\n",
            argv[0]);
        return 1;
    }
    const int layer_idx       = std::atoi(argv[1]);
    const std::string cal_fn  = argv[2];
    const std::string in_fn   = argv[3];
    const std::string out_fn  = argv[4];
    const std::string m_fn    = argv[5];
    bool eval_val             = false;
    int max_exps              = kNumExperts;
    double shrink_p           = 0.80;

    for (int i = 6; i < argc; ++i) {
        if (std::strcmp(argv[i], "--eval-val") == 0) eval_val = true;
        else if (std::strcmp(argv[i], "--max-exps") == 0 && i + 1 < argc) max_exps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--shrink") == 0 && i + 1 < argc) shrink_p = std::atof(argv[++i]);
    }

    init_lut();
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    // 1. Load calibration data for layer_idx
    FILE* fc = std::fopen(cal_fn.c_str(), "rb");
    if (!fc) { std::perror("fopen calib"); return 1; }
    int32_t hdr[4] = {0, 0, 0, 0};
    if (std::fread(hdr, sizeof(int32_t), 4, fc) != 4) return 1;
    const int L = hdr[0], N = hdr[1], H = hdr[2], K = hdr[3];
    if (layer_idx < 0 || layer_idx >= L || H != kHiddenDim) {
        std::fprintf(stderr, "Bad calib header L=%d N=%d H=%d K=%d\n", L, N, H, K);
        return 1;
    }
    std::vector<uint8_t> splits(static_cast<size_t>(N));
    if (std::fread(splits.data(), 1, static_cast<size_t>(N), fc) != static_cast<size_t>(N)) return 1;

    const size_t layer_x_bytes   = static_cast<size_t>(N) * static_cast<size_t>(H) * sizeof(uint16_t);
    const size_t layer_top_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(int16_t);
    const size_t layer_stride    = layer_x_bytes + layer_top_bytes;
    std::fseek(fc, static_cast<long>(layer_stride * static_cast<size_t>(layer_idx)), SEEK_CUR);

    std::vector<uint16_t> h_x_all(static_cast<size_t>(N) * static_cast<size_t>(H));
    std::vector<int16_t>  h_top_all(static_cast<size_t>(N) * static_cast<size_t>(K));
    if (std::fread(h_x_all.data(), 1, layer_x_bytes, fc) != layer_x_bytes) return 1;
    if (std::fread(h_top_all.data(), 1, layer_top_bytes, fc) != layer_top_bytes) return 1;
    std::fclose(fc);

    std::vector<int> tr_idx, va_idx;
    for (int t = 0; t < N; ++t) {
        // Exclude document-start <BOS> massive-activation sink tokens!
        const bool is_bos = (N == 512) &&
            (t == 0 || t == 96 || t == 192 || t == 288 || t == 384 || t == 416 || t == 448 || t == 480);
        if (is_bos) continue;
        if (splits[t] == 0) tr_idx.push_back(t);
        else va_idx.push_back(t);
    }
    const int n_tr = static_cast<int>(tr_idx.size());
    const int n_va = static_cast<int>(va_idx.size());

    std::vector<uint16_t> h_x_tr(static_cast<size_t>(n_tr) * H);
    std::vector<uint16_t> h_x_va(static_cast<size_t>(n_va) * H);
    std::vector<std::vector<uint8_t>> routed_tr(kNumExperts, std::vector<uint8_t>(static_cast<size_t>(n_tr), 0));
    std::vector<int> routed_tr_cnt(kNumExperts, 0);
    std::vector<std::vector<int>> routed_va(kNumExperts);

    for (int i = 0; i < n_tr; ++i) {
        const int t = tr_idx[i];
        std::memcpy(&h_x_tr[static_cast<size_t>(i) * H], &h_x_all[static_cast<size_t>(t) * H], H * sizeof(uint16_t));
        for (int ki = 0; ki < K; ++ki) {
            const int e = h_top_all[static_cast<size_t>(t) * K + ki];
            if (e >= 0 && e < kNumExperts && routed_tr[e][i] == 0) {
                routed_tr[e][i] = 1;
                routed_tr_cnt[e]++;
            }
        }
    }
    for (int i = 0; i < n_va; ++i) {
        const int t = va_idx[i];
        std::memcpy(&h_x_va[static_cast<size_t>(i) * H], &h_x_all[static_cast<size_t>(t) * H], H * sizeof(uint16_t));
        for (int ki = 0; ki < K; ++ki) {
            const int e = h_top_all[static_cast<size_t>(t) * K + ki];
            if (e >= 0 && e < kNumExperts) routed_va[e].push_back(i);
        }
    }

    // Upload & H64-rotate train and val activations
    uint16_t *d_x_f16 = nullptr;
    float *d_x_tr_rot = nullptr, *d_x_va_rot = nullptr;
    cudaMalloc(&d_x_f16, static_cast<size_t>(std::max(n_tr, n_va)) * H * sizeof(uint16_t));
    cudaMalloc(&d_x_tr_rot, static_cast<size_t>(n_tr) * H * sizeof(float));
    cudaMalloc(&d_x_va_rot, static_cast<size_t>(n_va) * H * sizeof(float));

    cudaMemcpy(d_x_f16, h_x_tr.data(), static_cast<size_t>(n_tr) * H * sizeof(uint16_t), cudaMemcpyHostToDevice);
    kernel_x_f16_to_fwht64<<<dim3(80, n_tr), 64>>>(d_x_f16, d_x_tr_rot, n_tr);
    if (n_va > 0) {
        cudaMemcpy(d_x_f16, h_x_va.data(), static_cast<size_t>(n_va) * H * sizeof(uint16_t), cudaMemcpyHostToDevice);
        kernel_x_f16_to_fwht64<<<dim3(80, n_va), 64>>>(d_x_f16, d_x_va_rot, n_va);
    }
    cudaFree(d_x_f16);

    // Allocate per-expert working buffers
    const size_t in_exp_bytes  = static_cast<size_t>(kFfnNeurons) * kRecordBytes8k;
    const size_t out_exp_bytes = static_cast<size_t>(kTieqV3ExpertBytes);
    const size_t rot_exp_elems = static_cast<size_t>(kFfnNeurons) * 3 * kHiddenDim;

    uint8_t *d_in = nullptr, *d_out = nullptr, *d_rmsk = nullptr;
    float   *d_rot = nullptr, *d_recon = nullptr, *d_recon_u = nullptr;
    float   *d_G = nullptr, *d_U = nullptr, *d_H = nullptr, *d_dn2 = nullptr, *d_imp_g = nullptr, *d_imp_r = nullptr;
    float   *d_tok_tot = nullptr;
    float   *d_Y_ref = nullptr, *d_Y_t13 = nullptr, *d_Y_uni = nullptr;
    int32_t *d_perm = nullptr, *d_id_perm = nullptr;

    cudaMalloc(&d_in,    in_exp_bytes);
    cudaMalloc(&d_out,   out_exp_bytes);
    cudaMalloc(&d_rot,   rot_exp_elems * sizeof(float));
    cudaMalloc(&d_rmsk,  static_cast<size_t>(n_tr));
    cudaMalloc(&d_G,     static_cast<size_t>(kFfnNeurons) * static_cast<size_t>(std::max(n_tr, n_va)) * sizeof(float));
    cudaMalloc(&d_U,     static_cast<size_t>(kFfnNeurons) * static_cast<size_t>(std::max(n_tr, n_va)) * sizeof(float));
    cudaMalloc(&d_dn2,   kFfnNeurons * sizeof(float));
    cudaMalloc(&d_imp_g, kFfnNeurons * sizeof(float));
    cudaMalloc(&d_imp_r, kFfnNeurons * sizeof(float));
    cudaMalloc(&d_tok_tot, static_cast<size_t>(n_tr) * sizeof(float));
    cudaMalloc(&d_perm,  kFfnNeurons * sizeof(int32_t));

    if (eval_val) {
        cudaMalloc(&d_recon,   rot_exp_elems * sizeof(float));
        cudaMalloc(&d_recon_u, rot_exp_elems * sizeof(float));
        cudaMalloc(&d_H,       static_cast<size_t>(kFfnNeurons) * static_cast<size_t>(n_va) * sizeof(float));
        cudaMalloc(&d_Y_ref,   static_cast<size_t>(kHiddenDim) * static_cast<size_t>(n_va) * sizeof(float));
        cudaMalloc(&d_Y_t13,   static_cast<size_t>(kHiddenDim) * static_cast<size_t>(n_va) * sizeof(float));
        cudaMalloc(&d_Y_uni,   static_cast<size_t>(kHiddenDim) * static_cast<size_t>(n_va) * sizeof(float));
        cudaMalloc(&d_id_perm, kFfnNeurons * sizeof(int32_t));
        std::vector<int32_t> idp(kFfnNeurons);
        std::iota(idp.begin(), idp.end(), 0);
        cudaMemcpy(d_id_perm, idp.data(), kFfnNeurons * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    FILE* fin  = std::fopen(in_fn.c_str(), "rb");
    if (!fin) { std::perror("fopen in"); return 1; }
    FILE* fout = std::fopen(out_fn.c_str(), "wb");
    if (!fout) { std::perror("fopen out"); return 1; }

    std::vector<uint8_t> h_in(in_exp_bytes), h_out(out_exp_bytes);
    std::vector<uint8_t> h_m_table(kNumExperts, 0);
    std::vector<float>   h_imp_g(kFfnNeurons), h_imp_r(kFfnNeurons);
    std::vector<double>  imp(kFfnNeurons), pref_w(kFfnNeurons + 1);
    std::vector<int32_t> perm(kFfnNeurons);

    std::vector<float> h_Y_ref, h_Y_t13, h_Y_uni;
    if (eval_val) {
        h_Y_ref.resize(static_cast<size_t>(kHiddenDim) * static_cast<size_t>(n_va));
        h_Y_t13.resize(static_cast<size_t>(kHiddenDim) * static_cast<size_t>(n_va));
        h_Y_uni.resize(static_cast<size_t>(kHiddenDim) * static_cast<size_t>(n_va));
    }

    // Verified distortion constants for the 3 L=10 Trellis tiers
    constexpr double d_hi  = 0.0226;
    constexpr double d_mid = 0.1640;
    constexpr double d_lo  = 0.2889;

    double sum_m = 0.0;
    int m_gt0 = 0;
    double val_sig_all = 0.0, val_err_t13_all = 0.0, val_err_uni_all = 0.0;
    double val_sig_rt  = 0.0, val_err_t13_rt  = 0.0, val_err_uni_rt  = 0.0;
    double val_dot_t13_rt = 0.0, val_nrm_t13_rt = 0.0, val_dot_uni_rt = 0.0, val_nrm_uni_rt = 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    const float one = 1.0f, zero = 0.0f;

    for (int e = 0; e < max_exps; ++e) {
        if (std::fread(h_in.data(), 1, in_exp_bytes, fin) != in_exp_bytes) {
            std::fprintf(stderr, "Short read at exp %d\n", e);
            return 1;
        }
        cudaMemcpy(d_in, h_in.data(), in_exp_bytes, cudaMemcpyHostToDevice);
        kernel_mxfp4_to_fwht64<<<dim3(80, kFfnNeurons * 3), 64>>>(d_in, d_rot, kFfnNeurons);

        // Compute SwiGLU importance on train split (Parseval-exact via cuBLAS)
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, kHiddenDim,
                    &one, d_rot + 0 * kHiddenDim, 3 * kHiddenDim,
                    d_x_tr_rot, kHiddenDim, &zero, d_G, kFfnNeurons);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kFfnNeurons, n_tr, kHiddenDim,
                    &one, d_rot + 1 * kHiddenDim, 3 * kHiddenDim,
                    d_x_tr_rot, kHiddenDim, &zero, d_U, kFfnNeurons);
        kernel_neuron_down_norm2<<<kFfnNeurons, 256>>>(d_rot, d_dn2);
        cudaMemcpy(d_rmsk, routed_tr[e].data(), static_cast<size_t>(n_tr), cudaMemcpyHostToDevice);
        kernel_tok_energy_sum<<<n_tr, 256>>>(d_G, d_U, d_dn2, n_tr, d_tok_tot);
        kernel_swiglu_importance<<<(kFfnNeurons + 255) / 256, 256>>>(
            d_G, d_U, d_dn2, d_tok_tot, d_rmsk, n_tr, d_imp_g, d_imp_r);

        cudaMemcpy(h_imp_g.data(), d_imp_g, kFfnNeurons * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_imp_r.data(), d_imp_r, kFfnNeurons * sizeof(float), cudaMemcpyDeviceToHost);

        double sg_sum = 0.0, sr_sum = 0.0;
        for (int i = 0; i < kFfnNeurons; ++i) { sg_sum += h_imp_g[i]; sr_sum += h_imp_r[i]; }
        const double alpha = (routed_tr_cnt[e] > 0 && sr_sum > 1e-18)
            ? (static_cast<double>(routed_tr_cnt[e]) / (static_cast<double>(routed_tr_cnt[e]) + 16.0))
            : 0.0;
        for (int i = 0; i < kFfnNeurons; ++i) {
            const double gn = (sg_sum > 1e-18) ? (h_imp_g[i] / sg_sum) : (1.0 / kFfnNeurons);
            const double rn = (sr_sum > 1e-18) ? (h_imp_r[i] / sr_sum) : gn;
            imp[i] = (1.0 - alpha) * gn + alpha * rn;
        }

        // Offline descending sort pi_e
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&](int a, int b) { return imp[a] > imp[b]; });

        // Exact DP choice of m_e in {0..37} with shrunk weights imp^shrink_p
        pref_w[0] = 0.0;
        for (int i = 0; i < kFfnNeurons; ++i) {
            pref_w[i + 1] = pref_w[i] + std::pow(std::max(imp[perm[i]], 1e-18), shrink_p);
        }
        const double tot_w = pref_w[kFfnNeurons];
        int best_m = 0;
        double best_cost = d_mid * tot_w;
        for (int m = 1; m <= kMaxTierM; ++m) {
            const int n_hi  = 15 * m;
            const int n_lo  = 46 * m;
            const int i_lo  = kFfnNeurons - n_lo;
            const double w_hi  = pref_w[n_hi];
            const double w_mid = pref_w[i_lo] - pref_w[n_hi];
            const double w_lo  = tot_w - pref_w[i_lo];
            const double cost  = d_hi * w_hi + d_mid * w_mid + d_lo * w_lo;
            if (cost < best_cost) { best_cost = cost; best_m = m; }
        }
        h_m_table[e] = static_cast<uint8_t>(best_m);
        sum_m += best_m;
        if (best_m > 0) ++m_gt0;

        // Encode all 3 tiers in exact pi_e order into d_out (exact 6,782,976 B!)
        const int n_hi  = 15 * best_m;
        const int n_mid = kFfnNeurons - 61 * best_m;
        const int n_lo  = 46 * best_m;

        cudaMemcpy(d_perm, perm.data(), kFfnNeurons * sizeof(int32_t), cudaMemcpyHostToDevice);
        uint8_t* p_hi  = d_out;
        uint8_t* p_mid = p_hi  + static_cast<size_t>(n_hi)  * kTier2Bytes;
        uint8_t* p_lo  = p_mid + static_cast<size_t>(n_mid) * kTier1Bytes;

        if (n_hi > 0) {
            kernel_viterbi_tier12<true><<<dim3(kBlocksPerRow, n_hi * 3), 32>>>(
                d_rot, d_perm, 0, n_hi, p_hi, eval_val ? d_recon : nullptr);
        }
        if (n_mid > 0) {
            kernel_viterbi_tier12<false><<<dim3(kBlocksPerRow, n_mid * 3), 32>>>(
                d_rot, d_perm, n_hi, n_mid, p_mid, eval_val ? d_recon : nullptr);
        }
        if (n_lo > 0) {
            kernel_viterbi_tier0<<<dim3(kBlocksPerRow, n_lo * 3), 64>>>(
                d_rot, d_perm, n_hi + n_mid, n_lo, p_lo, eval_val ? d_recon : nullptr);
        }

        cudaMemcpy(h_out.data(), d_out, out_exp_bytes, cudaMemcpyDeviceToHost);
        if (std::fwrite(h_out.data(), 1, out_exp_bytes, fout) != out_exp_bytes) {
            std::perror("fwrite"); return 1;
        }

        // Optional strict held-out validation against uniform TIEQ-v3 (m=0)
        if (eval_val && n_va > 0) {
            kernel_viterbi_tier12<false><<<dim3(kBlocksPerRow, kFfnNeurons * 3), 32>>>(
                d_rot, d_id_perm, 0, kFfnNeurons, d_out, d_recon_u);
            eval_swiglu_val(cublas, d_rot,     d_x_va_rot, n_va, d_G, d_U, d_H, d_Y_ref);
            eval_swiglu_val(cublas, d_recon,   d_x_va_rot, n_va, d_G, d_U, d_H, d_Y_t13);
            eval_swiglu_val(cublas, d_recon_u, d_x_va_rot, n_va, d_G, d_U, d_H, d_Y_uni);

            cudaMemcpy(h_Y_ref.data(), d_Y_ref, h_Y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_Y_t13.data(), d_Y_t13, h_Y_t13.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_Y_uni.data(), d_Y_uni, h_Y_uni.size() * sizeof(float), cudaMemcpyDeviceToHost);

            for (int vt = 0; vt < n_va; ++vt) {
                const size_t base = static_cast<size_t>(vt) * kHiddenDim;
                double s_t = 0.0, e1_t = 0.0, e0_t = 0.0;
                for (int k = 0; k < kHiddenDim; ++k) {
                    const double r = h_Y_ref[base + k];
                    s_t += r * r;
                    e1_t += (r - h_Y_t13[base + k]) * (r - h_Y_t13[base + k]);
                    e0_t += (r - h_Y_uni[base + k]) * (r - h_Y_uni[base + k]);
                }
                if (s_t > 1e-12) {
                    val_sig_all += 1.0;
                    val_err_t13_all += e1_t / s_t;
                    val_err_uni_all += e0_t / s_t;
                }
            }
            for (int vt : routed_va[e]) {
                const size_t base = static_cast<size_t>(vt) * kHiddenDim;
                double s_t = 0.0, e1_t = 0.0, e0_t = 0.0, d1 = 0.0, n1 = 0.0, d0 = 0.0, n0 = 0.0;
                for (int k = 0; k < kHiddenDim; ++k) {
                    const double r  = h_Y_ref[base + k];
                    const double y1 = h_Y_t13[base + k];
                    const double y0 = h_Y_uni[base + k];
                    s_t  += r * r;
                    e1_t += (r - y1) * (r - y1);
                    e0_t += (r - y0) * (r - y0);
                    d1   += r * y1; n1 += y1 * y1;
                    d0   += r * y0; n0 += y0 * y0;
                }
                if (s_t > 1e-12) {
                    val_sig_rt     += 1.0;
                    val_err_t13_rt += e1_t / s_t;
                    val_err_uni_rt += e0_t / s_t;
                    val_dot_t13_rt += d1 / std::sqrt(s_t * std::max(n1, 1e-18));
                    val_nrm_t13_rt += 1.0;
                    val_dot_uni_rt += d0 / std::sqrt(s_t * std::max(n0, 1e-18));
                    val_nrm_uni_rt += 1.0;
                }
            }
        }
    }

    std::fclose(fin);
    std::fclose(fout);
    FILE* fm = std::fopen(m_fn.c_str(), "wb");
    if (!fm) { std::perror("fopen m"); return 1; }
    std::fwrite(h_m_table.data(), 1, kNumExperts, fm);
    std::fclose(fm);

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[TIEQ1x3 L%02d] exps=%d | avg_m=%.2f (m>0: %d/%d) | %.2fs",
                layer_idx, max_exps, sum_m / std::max(1, max_exps), m_gt0, max_exps, sec);
    if (eval_val && val_sig_all > 0.0) {
        const double sq_t13_all = 10.0 * std::log10(val_sig_all / std::max(val_err_t13_all, 1e-18));
        const double sq_uni_all = 10.0 * std::log10(val_sig_all / std::max(val_err_uni_all, 1e-18));
        std::printf(" | VAL_ALL: uni=%.2fdB -> tieq1x3=%.2fdB (%+.2fdB)",
                    sq_uni_all, sq_t13_all, sq_t13_all - sq_uni_all);
        if (val_sig_rt > 0.0) {
            const double sq_t13_rt = 10.0 * std::log10(val_sig_rt / std::max(val_err_t13_rt, 1e-18));
            const double sq_uni_rt = 10.0 * std::log10(val_sig_rt / std::max(val_err_uni_rt, 1e-18));
            const double cos_t13 = val_dot_t13_rt / std::max(val_nrm_t13_rt, 1.0);
            const double cos_uni = val_dot_uni_rt / std::max(val_nrm_uni_rt, 1.0);
            std::printf(" | VAL_ROUTED: uni=%.2fdB(cos %.4f) -> tieq1x3=%.2fdB(cos %.4f, %+.2fdB)",
                        sq_uni_rt, cos_uni, sq_t13_rt, cos_t13, sq_t13_rt - sq_uni_rt);
        }
    }
    std::printf("\n");

    cublasDestroy(cublas);
    cudaFree(d_x_tr_rot); cudaFree(d_x_va_rot);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_rot); cudaFree(d_rmsk);
    cudaFree(d_G); cudaFree(d_U); cudaFree(d_dn2); cudaFree(d_imp_g); cudaFree(d_imp_r); cudaFree(d_perm); cudaFree(d_tok_tot);
    if (eval_val) {
        cudaFree(d_recon); cudaFree(d_recon_u); cudaFree(d_H);
        cudaFree(d_Y_ref); cudaFree(d_Y_t13); cudaFree(d_Y_uni); cudaFree(d_id_perm);
    }
    return 0;
}
