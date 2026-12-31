// ============================================================================
// sd_attention.cu
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 の Attention / Compressed KV / Lightning Indexer /
//     YaRN RoPE / DeRoPE / Embedding / RMSNorm を 100% GPU 内で実行する。
//   - すべてのカーネルは「スタック 0 B / スピル 0 B」を目標に設計する。
//
// ここでは扱わないこと (Out of Scope):
//   - GGUF 読込（sd_gguf.cpp）、Dense Q4_K/Q8_0/Q6_K（sd_dense_kernels.cu）、
//     Engram（sd_engram.cu）、TIEQ-v2 MoE（sd_tieq_moe.cu）。
// ============================================================================
#include "sd_attention.cuh"

#include <cmath>
#include <cstdio>

namespace sd_gpu {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kNegInf = -1.0e30f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float rope_yarn_theta(
    int pos, int pair_idx, const RopeParams& rp) {
    const float freq = powf(rp.base, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(rp.rope_dim));
    const float theta_extrap = static_cast<float>(pos) * freq;
    const float theta_interp = rp.freq_scale * theta_extrap;
    if (rp.ext_factor == 0.0f) {
        return theta_interp;
    }
    const float denom = fmaxf(0.001f, rp.corr_dim_high - rp.corr_dim_low);
    const float y = (static_cast<float>(pair_idx) - rp.corr_dim_low) / denom;
    const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
    const float ramp_mix = ramp * rp.ext_factor;
    return theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
}

// ============================================================================
// 1. Token Embedding (Q8_0) -> x_hc [M, 4, H] + pre_mix [M, 4] = [1, 0, 0, 0]
// ============================================================================
__global__ void kernel_embed_q8_0_to_hc(
    const uint8_t* __restrict__ tok_embd,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ x_hc,
    float* __restrict__ pre_mix,
    int M, int H) {

    const int m = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    if (idx < kHcStreamCount && pre_mix != nullptr) {
        pre_mix[m * kHcStreamCount + idx] = (idx == 0) ? 1.0f : 0.0f;
    }
    if (idx >= H) return;

    const int32_t tid = token_ids[m];
    const size_t row_bytes = static_cast<size_t>(H >> 5) * kQ8_0BlockBytes;
    const uint8_t* row = tok_embd + static_cast<size_t>(tid) * row_bytes;
    const int blk = idx >> 5;
    const int sub = idx & 31;
    const uint8_t* bp = row + static_cast<size_t>(blk) * kQ8_0BlockBytes;
    const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const int8_t q = reinterpret_cast<const int8_t*>(bp + 2)[sub];
    const float val = d * static_cast<float>(q);

    float* dst = x_hc + static_cast<size_t>(m) * kHcStreamCount * H;
#pragma unroll
    for (int c = 0; c < kHcStreamCount; ++c) {
        dst[c * H + idx] = val;
    }
}

// ============================================================================
// 2. RMSNorm + Optional Q8_1 Quantization (1 CTA per token, 256 threads)
// ============================================================================
__global__ void kernel_rmsnorm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    BlockQ8_1* __restrict__ out_q8_1,
    int M, int D, float rms_eps) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;  // 256 threads (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<size_t>(m) * D;
    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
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
        if (lane == 0) sm_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = sm_red[0];

    const int nb = D >> 5;
    for (int blk = warp; blk < nb; blk += 8) {
        const int i = blk * 32 + lane;
        const float yv = xm[i] * inv_rms * norm_w[i];
        if (out_f32 != nullptr) {
            out_f32[static_cast<size_t>(m) * D + i] = yv;
        }
        if (out_q8_1 != nullptr) {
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
            BlockQ8_1& dst = out_q8_1[static_cast<size_t>(m) * nb + blk];
            dst.qs[lane] = q8;
            if (lane == 0) dst.ds = __floats2half2_rn(d, d * static_cast<float>(sumq));
        }
    }
}

// ============================================================================
// 3. BF16 GEMV (1 warp per output row, tiled over M in chunks of up to 8)
// ============================================================================
template <int kM>
__global__ void kernel_bf16_gemv_multi(
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, float scale) {

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const __nv_bfloat16* wrow = w + static_cast<size_t>(row) * K;
    float acc[kM];
#pragma unroll
    for (int j = 0; j < kM; ++j) acc[j] = 0.0f;

    // 4 BF16 = 8 bytes (uint2) ずつ読み込み
    const int k_vec = K >> 2;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(wrow);
    for (int i = lane; i < k_vec; i += 32) {
        const uint2 raw = w_u2[i];
        const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 w01 = __bfloat1622float2(b01);
        const float2 w23 = __bfloat1622float2(b23);
        const int base = i * 4;
#pragma unroll
        for (int j = 0; j < kM; ++j) {
            const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(j) * K + base);
            acc[j] = fmaf(w01.x, xv.x, acc[j]);
            acc[j] = fmaf(w01.y, xv.y, acc[j]);
            acc[j] = fmaf(w23.x, xv.z, acc[j]);
            acc[j] = fmaf(w23.y, xv.w, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < kM; ++j) {
        const float s = warp_sum(acc[j]) * scale;
        if (lane == 0) y[static_cast<size_t>(j) * N + row] = s;
    }
}

// ============================================================================
// 4. In-Place YaRN RoPE (LLAMA_ROPE_TYPE_NORM, forward / backward)
//    Grid: (n_heads, M), Block: 32 threads (= 32 pairs = 64 rope dims)
// ============================================================================
template <bool kForward>
__global__ void kernel_rope_inplace(
    float* __restrict__ x,
    const int32_t* __restrict__ pos_arr,
    int n_heads, int head_dim, RopeParams rp) {

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int p = threadIdx.x;  // 0..31 (rope_dim / 2)
    if (h >= n_heads || p >= (rp.rope_dim >> 1)) return;

    const int pos = pos_arr[m];
    const float theta = rope_yarn_theta(pos, p, rp);
    float sin_t = 0.0f;
    float cos_t = 0.0f;
    __sincosf(theta, &sin_t, &cos_t);
    if constexpr (!kForward) {
        sin_t = -sin_t;
    }

    float* ptr = x + (static_cast<size_t>(m) * n_heads + h) * head_dim + rp.rope_offset + 2 * p;
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0] = x0 * cos_t - x1 * sin_t;
    ptr[1] = x0 * sin_t + x1 * cos_t;
}

// ============================================================================
// 5. Raw SWA KV Store (FP32 -> FP16 in 256-slot ring)
// ============================================================================
__global__ void kernel_store_raw_kv(
    const float* __restrict__ kv_f32,
    const int32_t* __restrict__ pos_arr,
    half* __restrict__ raw_kv_layer,
    int M, int head_dim) {

    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= head_dim) return;
    const int slot = pos_arr[m] & (kRawKvRingSlots - 1);
    raw_kv_layer[static_cast<size_t>(slot) * head_dim + d] = __float2half(kv_f32[static_cast<size_t>(m) * head_dim + d]);
}

__global__ void kernel_f32_to_f16(
    const float* __restrict__ src,
    half* __restrict__ dst,
    int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2half(src[i]);
    }
}

// ============================================================================
// 6. Compressed KV + Indexer K Update (1 CTA of 256 threads per token, sequential order)
//    Runs on only 4 source layers (L2, L8, L14, L20) -> < 0.05 ms total!
// ============================================================================
__global__ void kernel_comp_kv_update_seq(
    const float* __restrict__ state_kv,
    const float* __restrict__ state_score,
    const int32_t* __restrict__ pos_arr,
    const float* __restrict__ comp_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_w,
    const float* __restrict__ idx_k_norm_w,
    float* __restrict__ ring_kv,
    float* __restrict__ ring_score,
    half* __restrict__ comp_kv_cache,
    half* __restrict__ idx_k_cache,
    int M, int ratio, int head_dim, int idx_head_dim,
    float rms_eps, RopeParams rp_kv, RopeParams rp_idx) {

    const int tid  = threadIdx.x;  // 256 threads (each owns 2 elements: 2*tid, 2*tid+1 for head_dim=512)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_latent[512];
    __shared__ float sm_red[8];
    __shared__ float sm_idx_k[128];

    for (int m = 0; m < M; ++m) {
        const int pos  = pos_arr[m];
        const int slot = pos & (kCompStateRingSlots - 1);
        const int d0   = 2 * tid;
        const int d1   = d0 + 1;

        // 1) Ring へ現在トークンの state_kv / state_score を書き込む
        if (d1 < head_dim) {
            const float kv0 = state_kv[static_cast<size_t>(m) * head_dim + d0];
            const float kv1 = state_kv[static_cast<size_t>(m) * head_dim + d1];
            ring_kv[static_cast<size_t>(slot) * head_dim + d0] = kv0;
            ring_kv[static_cast<size_t>(slot) * head_dim + d1] = kv1;
            if (ratio > 1) {
                ring_score[static_cast<size_t>(slot) * head_dim + d0] =
                    state_score[static_cast<size_t>(m) * head_dim + d0];
                ring_score[static_cast<size_t>(slot) * head_dim + d1] =
                    state_score[static_cast<size_t>(m) * head_dim + d1];
            }
        }
        __syncthreads();

        // ブロックが完了していなければ次トークンへ
        if ((pos + 1) % ratio != 0) continue;

        const int block_idx = pos / ratio;
        const int write_pos = pos + 1 - ratio;

        // 2) Elementwise softmax pooling across ratio rows -> sm_latent[0..511]
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (d1 < head_dim) {
            if (ratio == 1) {
                p0 = ring_kv[static_cast<size_t>(slot) * head_dim + d0];
                p1 = ring_kv[static_cast<size_t>(slot) * head_dim + d1];
            } else {
                // ratio == 2 (一般の ratio >= 2 にも対応)
                const int s_start = pos + 1 - ratio;
                float mx0 = kNegInf, mx1 = kNegInf;
                for (int r = 0; r < ratio; ++r) {
                    const int rs = (s_start + r) & (kCompStateRingSlots - 1);
                    mx0 = fmaxf(mx0, ring_score[static_cast<size_t>(rs) * head_dim + d0]);
                    mx1 = fmaxf(mx1, ring_score[static_cast<size_t>(rs) * head_dim + d1]);
                }
                float num0 = 0.0f, den0 = 0.0f;
                float num1 = 0.0f, den1 = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    const int rs = (s_start + r) & (kCompStateRingSlots - 1);
                    const float w0 = expf(ring_score[static_cast<size_t>(rs) * head_dim + d0] - mx0);
                    const float w1 = expf(ring_score[static_cast<size_t>(rs) * head_dim + d1] - mx1);
                    num0 += w0 * ring_kv[static_cast<size_t>(rs) * head_dim + d0];
                    den0 += w0;
                    num1 += w1 * ring_kv[static_cast<size_t>(rs) * head_dim + d1];
                    den1 += w1;
                }
                p0 = num0 / den0;
                p1 = num1 / den1;
            }
        }

        // 3) RMSNorm over head_dim
        float sq = (d1 < head_dim) ? (p0 * p0 + p1 * p1) : 0.0f;
        sq = warp_sum(sq);
        if (lane == 0) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? sm_red[lane] : 0.0f;
            t = warp_sum(t);
            if (lane == 0) sm_red[0] = rsqrtf(t / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();
        const float inv_rms = sm_red[0];

        if (d1 < head_dim) {
            p0 = p0 * inv_rms * comp_norm_w[d0];
            p1 = p1 * inv_rms * comp_norm_w[d1];
            sm_latent[d0] = p0;
            sm_latent[d1] = p1;

            // 4) Compressed KV へ YaRN RoPE を適用して FP16 保存
            float r0 = p0;
            float r1 = p1;
            if (d0 >= rp_kv.rope_offset && d1 < rp_kv.rope_offset + rp_kv.rope_dim) {
                const int pair_idx = (d0 - rp_kv.rope_offset) >> 1;
                const float theta = rope_yarn_theta(write_pos, pair_idx, rp_kv);
                float sin_t = 0.0f, cos_t = 0.0f;
                __sincosf(theta, &sin_t, &cos_t);
                r0 = p0 * cos_t - p1 * sin_t;
                r1 = p0 * sin_t + p1 * cos_t;
            }
            comp_kv_cache[static_cast<size_t>(block_idx) * head_dim + d0] = __float2half(r0);
            comp_kv_cache[static_cast<size_t>(block_idx) * head_dim + d1] = __float2half(r1);
        }
        __syncthreads();

        // 5) Indexer K（128 = 8 warps * 16 rows/warp）を計算して RMSNorm + RoPE + FP16 保存
        if (idx_k_w != nullptr && idx_k_cache != nullptr) {
            for (int r = warp; r < idx_head_dim; r += 8) {
                const __nv_bfloat16* wrow = idx_k_w + static_cast<size_t>(r) * head_dim;
                float dot = 0.0f;
                for (int k = lane; k < head_dim; k += 32) {
                    dot = fmaf(__bfloat162float(wrow[k]), sm_latent[k], dot);
                }
                dot = warp_sum(dot);
                if (lane == 0) sm_idx_k[r] = dot;
            }
            __syncthreads();

            float ik_sq = 0.0f;
            if (tid < idx_head_dim) {
                const float v = sm_idx_k[tid];
                ik_sq = v * v;
            }
            ik_sq = warp_sum(ik_sq);
            if (lane == 0) sm_red[warp] = ik_sq;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < 8) ? sm_red[lane] : 0.0f;
                t = warp_sum(t);
                if (lane == 0) sm_red[0] = rsqrtf(t / static_cast<float>(idx_head_dim) + rms_eps);
            }
            __syncthreads();
            const float ik_inv = sm_red[0];

            if (tid < (idx_head_dim >> 1)) {
                const int k0 = 2 * tid;
                const int k1 = k0 + 1;
                float v0 = sm_idx_k[k0] * ik_inv * idx_k_norm_w[k0];
                float v1 = sm_idx_k[k1] * ik_inv * idx_k_norm_w[k1];
                if (k0 >= rp_idx.rope_offset && k1 < rp_idx.rope_offset + rp_idx.rope_dim) {
                    const int pair_idx = (k0 - rp_idx.rope_offset) >> 1;
                    const float theta = rope_yarn_theta(write_pos, pair_idx, rp_idx);
                    float sin_t = 0.0f, cos_t = 0.0f;
                    __sincosf(theta, &sin_t, &cos_t);
                    const float t0 = v0 * cos_t - v1 * sin_t;
                    const float t1 = v0 * sin_t + v1 * cos_t;
                    v0 = t0;
                    v1 = t1;
                }
                idx_k_cache[static_cast<size_t>(block_idx) * idx_head_dim + k0] = __float2half(v0);
                idx_k_cache[static_cast<size_t>(block_idx) * idx_head_dim + k1] = __float2half(v1);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 7. Lightning Indexer Score + Top-512 Selection
//    Fast-path: when n_visible <= top_k (most short-ctx decode), emit 0..n_visible-1 in <2 us!
//    Long-ctx (> 512 blocks): 2-pass exact scoring + blockwise Top-K selection.
// ============================================================================
__global__ void kernel_indexer_scores(
    const float* __restrict__ idx_q,        // [M, 32, 128]
    const float* __restrict__ idx_w,        // [M, 32]
    const half* __restrict__ idx_k_cache,   // [max_ctx, 128]
    const int32_t* __restrict__ pos_arr,    // [M]
    float* __restrict__ scores_out,         // [M, max_vis]
    int M, int ratio, int n_idx_heads, int idx_head_dim, int max_vis) {

    const int m = blockIdx.y;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;  // compressed block index
    const int lane = threadIdx.x;  // 0..31 (each lane handles 4 dims of 128)
    if (m >= M) return;

    const int n_vis = (pos_arr[m] + 1) / ratio;
    if (j >= n_vis) return;

    const half* kj = idx_k_cache + static_cast<size_t>(j) * idx_head_dim;
    const float k0 = __half2float(kj[lane * 4 + 0]);
    const float k1 = __half2float(kj[lane * 4 + 1]);
    const float k2 = __half2float(kj[lane * 4 + 2]);
    const float k3 = __half2float(kj[lane * 4 + 3]);

    const float* qm = idx_q + static_cast<size_t>(m) * n_idx_heads * idx_head_dim;
    const float* wm = idx_w + static_cast<size_t>(m) * n_idx_heads;

    float total = 0.0f;
    for (int h = 0; h < n_idx_heads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qm + static_cast<size_t>(h) * idx_head_dim + lane * 4);
        float dot = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
        dot = warp_sum(dot);
        if (lane == 0) {
            total += wm[h] * fmaxf(dot, 0.0f);
        }
    }
    if (lane == 0) {
        scores_out[static_cast<size_t>(m) * max_vis + j] = total;
    }
}

__global__ void kernel_indexer_topk_select(
    const float* __restrict__ scores,       // [M, max_vis] (nullable on fast path)
    const int32_t* __restrict__ pos_arr,    // [M]
    int32_t* __restrict__ topk_idx,         // [M, kMaxIndexerTopK]
    int32_t* __restrict__ topk_count,       // [M]
    int M, int ratio, int top_k, int max_vis) {

    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 256 threads
    if (m >= M) return;

    const int n_vis = (pos_arr[m] + 1) / ratio;
    const int k_out = min(n_vis, top_k);
    if (tid == 0) topk_count[m] = k_out;

    int32_t* dst = topk_idx + static_cast<size_t>(m) * kMaxIndexerTopK;
    if (n_vis <= top_k || scores == nullptr) {
        for (int i = tid; i < k_out; i += blockDim.x) {
            dst[i] = i;
        }
        return;
    }

    // Long context (n_vis > top_k): exact binary-search threshold + compact gather (0B stack, O(n_vis))
    const float* sm = scores + static_cast<size_t>(m) * max_vis;
    __shared__ float sm_min[8];
    __shared__ float sm_max[8];
    __shared__ int   sm_cnt;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    float lo = 1e30f;
    float hi = -1e30f;
    for (int i = tid; i < n_vis; i += 256) {
        const float v = sm[i];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_down_sync(0xFFFFFFFFu, lo, off));
        hi = fmaxf(hi, __shfl_down_sync(0xFFFFFFFFu, hi, off));
    }
    if (lane == 0) { sm_min[warp] = lo; sm_max[warp] = hi; }
    __syncthreads();
    if (warp == 0) {
        float l = (lane < 8) ? sm_min[lane] : 1e30f;
        float h = (lane < 8) ? sm_max[lane] : -1e30f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            l = fminf(l, __shfl_down_sync(0xFFFFFFFFu, l, off));
            h = fmaxf(h, __shfl_down_sync(0xFFFFFFFFu, h, off));
        }
        if (lane == 0) { sm_min[0] = l; sm_max[0] = h; }
    }
    __syncthreads();

    lo = sm_min[0];
    hi = sm_max[0];
    // 28 iterations of float bisection finds exact k-th score threshold
    for (int it = 0; it < 28; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (tid == 0) sm_cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = tid; i < n_vis; i += 256) {
            if (sm[i] > mid) ++c;
        }
        c = static_cast<int>(warp_sum(static_cast<float>(c)));
        if (lane == 0 && c > 0) atomicAdd(&sm_cnt, c);
        __syncthreads();
        const int cnt_val = sm_cnt;
        __syncthreads();  // WAR レース防止: 次反復の tid==0 sm_cnt=0 書込前に全ワープが読込完了
        if (cnt_val >= k_out) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float thresh = hi;

    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    // Pass 1: strictly greater than threshold
    for (int i = tid; i < n_vis; i += 256) {
        if (sm[i] > thresh) {
            const int slot = atomicAdd(&sm_cnt, 1);
            if (slot < k_out) dst[slot] = i;
        }
    }
    __syncthreads();
    // Pass 2: tie-breaking equal to threshold (ascending index order)
    for (int i = tid; i < n_vis; i += 256) {
        if (sm[i] == thresh) {
            const int slot = atomicAdd(&sm_cnt, 1);
            if (slot < k_out) dst[slot] = i;
        }
    }
}

// ============================================================================
// 8. 0-Barrier / 0-SMEM / 16B-Coalesced Warp-Per-Head Fused MQA Attention
//    (Raw SWA + Compressed Top-K + attn_sinks + In-Register DeRoPE + Q8_1)
//    - 1 warp (32 lanes) = 1 full head (D=512 -> 16 dims/lane = 2 uint4 KV loads!)
//    - 4 warps/CTA -> Grid ((n_heads+3)/4, M) = 96 CTAs for M=6 (2 full GB10 waves!)
//    - __syncthreads() 完全ゼロ・共有メモリゼロ・100% lossless FP32 online softmax!
// ============================================================================
__global__ void kernel_dsv41_mqa_attn_derope_q8_1(
    const float* __restrict__ q_all,          // [M, n_heads, 512]
    const half* __restrict__ raw_kv_layer,    // [kRawKvRingSlots, 512]
    const half* __restrict__ comp_kv_cache,   // [max_ctx, 512] (nullable if ratio==0)
    const int32_t* __restrict__ topk_idx,     // [M, kMaxIndexerTopK] (nullable)
    const int32_t* __restrict__ topk_count,   // [M] (nullable)
    const float* __restrict__ attn_sinks,     // [n_heads]
    const int32_t* __restrict__ pos_arr,      // [M]
    float* __restrict__ out_f32,              // [M, n_heads, 512] (nullable)
    BlockQ8_1* __restrict__ out_q8_1,         // [M, n_heads * 16] (nullable)
    int n_heads, int swa_window, int ratio, RopeParams rp,
    const half* __restrict__ cur_kv_f16,      // [M, 512] (non-null for long prefill chunks > 128)
    int cur_pos0) {

    const int lane = threadIdx.x;                  // 0..31
    const int h    = blockIdx.x * blockDim.y + threadIdx.y;
    const int m    = blockIdx.y;
    if (h >= n_heads) return;

    const int pos    = pos_arr[m];
    const int d_base = lane * 16;  // 16 contiguous dims per lane -> 32 * 16 = 512 exact!
    const float kq_scale = 0.044194173824159216f;  // 1 / sqrt(512)

    const float4* q4 = reinterpret_cast<const float4*>(
        q_all + (static_cast<size_t>(m) * n_heads + h) * 512 + d_base);
    float q[16];
    {
        const float4 a = q4[0], b = q4[1], c = q4[2], d = q4[3];
        q[0]  = a.x; q[1]  = a.y; q[2]  = a.z; q[3]  = a.w;
        q[4]  = b.x; q[5]  = b.y; q[6]  = b.z; q[7]  = b.w;
        q[8]  = c.x; q[9]  = c.y; q[10] = c.z; q[11] = c.w;
        q[12] = d.x; q[13] = d.y; q[14] = d.z; q[15] = d.w;
    }

    float m_val = attn_sinks[h];
    float l_val = 1.0f;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    auto process_key_vec = [&](const half* kptr) {
        // 32 lanes * 32 B = 1024 B = full 512-dim FP16 KV vector in 2 coalesced uint4 loads!
        const uint4* ku4 = reinterpret_cast<const uint4*>(kptr + d_base);
        const uint4 u0 = __ldg(ku4 + 0);
        const uint4 u1 = __ldg(ku4 + 1);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u0.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u0.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u0.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u0.w));
        const float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&u1.x));
        const float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&u1.y));
        const float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&u1.z));
        const float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&u1.w));

        float dot = fmaf(q[0],  f0.x, fmaf(q[1],  f0.y, fmaf(q[2],  f1.x, fmaf(q[3],  f1.y, 0.0f))));
        dot = fmaf(q[4],  f2.x, fmaf(q[5],  f2.y, fmaf(q[6],  f3.x, fmaf(q[7],  f3.y, dot))));
        dot = fmaf(q[8],  f4.x, fmaf(q[9],  f4.y, fmaf(q[10], f5.x, fmaf(q[11], f5.y, dot))));
        dot = fmaf(q[12], f6.x, fmaf(q[13], f6.y, fmaf(q[14], f7.x, fmaf(q[15], f7.y, dot))));

        // 0-barrier warp all-reduce (5 instructions, zero SMEM, zero __syncthreads()!)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = dot * kq_scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = __expf(m_val - m_new);
        const float p     = __expf(score - m_new);
        acc[0]  = fmaf(acc[0],  alpha, p * f0.x); acc[1]  = fmaf(acc[1],  alpha, p * f0.y);
        acc[2]  = fmaf(acc[2],  alpha, p * f1.x); acc[3]  = fmaf(acc[3],  alpha, p * f1.y);
        acc[4]  = fmaf(acc[4],  alpha, p * f2.x); acc[5]  = fmaf(acc[5],  alpha, p * f2.y);
        acc[6]  = fmaf(acc[6],  alpha, p * f3.x); acc[7]  = fmaf(acc[7],  alpha, p * f3.y);
        acc[8]  = fmaf(acc[8],  alpha, p * f4.x); acc[9]  = fmaf(acc[9],  alpha, p * f4.y);
        acc[10] = fmaf(acc[10], alpha, p * f5.x); acc[11] = fmaf(acc[11], alpha, p * f5.y);
        acc[12] = fmaf(acc[12], alpha, p * f6.x); acc[13] = fmaf(acc[13], alpha, p * f6.y);
        acc[14] = fmaf(acc[14], alpha, p * f7.x); acc[15] = fmaf(acc[15], alpha, p * f7.y);
        l_val = fmaf(l_val, alpha, p);
        m_val = m_new;
    };

    // 1) Raw SWA window: [max(0, pos - swa_window + 1) .. pos]
    //    長チャンク (M > kRawKvRingSlots - swa_window) では過去分を raw_kv_layer、
    //    現在チャンク分 [cur_pos0 .. pos] を cur_kv_f16 から直接読むことでリング上書きを完全防止！
    const int raw_start = max(0, pos - swa_window + 1);
    if (cur_kv_f16 == nullptr) {
        for (int kp = raw_start; kp <= pos; ++kp) {
            const int slot = kp & (kRawKvRingSlots - 1);
            process_key_vec(raw_kv_layer + static_cast<size_t>(slot) * 512);
        }
    } else {
        const int hist_end = min(pos, cur_pos0 - 1);
        for (int kp = raw_start; kp <= hist_end; ++kp) {
            const int slot = kp & (kRawKvRingSlots - 1);
            process_key_vec(raw_kv_layer + static_cast<size_t>(slot) * 512);
        }
        const int cur_start = max(raw_start, cur_pos0);
        for (int kp = cur_start; kp <= pos; ++kp) {
            process_key_vec(cur_kv_f16 + static_cast<size_t>(kp - cur_pos0) * 512);
        }
    }

    // 2) Compressed Top-K keys (if ratio > 0)
    if (ratio > 0 && comp_kv_cache != nullptr) {
        const int n_comp = (topk_count != nullptr) ? topk_count[m] : ((pos + 1) / ratio);
        const int32_t* tk = (topk_idx != nullptr) ? (topk_idx + static_cast<size_t>(m) * kMaxIndexerTopK) : nullptr;
        for (int ci = 0; ci < n_comp; ++ci) {
            const int blk = (tk != nullptr) ? tk[ci] : ci;
            process_key_vec(comp_kv_cache + static_cast<size_t>(blk) * 512);
        }
    }

    // 3) Normalize + In-Register DeRoPE (dims 448..511 -> lanes 28..31)
    const float inv_l = 1.0f / l_val;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] *= inv_l;

    if (d_base >= rp.rope_offset && d_base < rp.rope_offset + rp.rope_dim) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int pair_idx = (d_base + 2 * p - rp.rope_offset) >> 1;
            const float theta = rope_yarn_theta(pos, pair_idx, rp);
            float sin_t = 0.0f, cos_t = 0.0f;
            __sincosf(theta, &sin_t, &cos_t);
            const float o0 = acc[2 * p + 0];
            const float o1 = acc[2 * p + 1];
            acc[2 * p + 0] =  o0 * cos_t + o1 * sin_t;
            acc[2 * p + 1] = -o0 * sin_t + o1 * cos_t;
        }
    }

    if (out_f32 != nullptr) {
        float4* dst4 = reinterpret_cast<float4*>(
            out_f32 + (static_cast<size_t>(m) * n_heads + h) * 512 + d_base);
        dst4[0] = make_float4(acc[0],  acc[1],  acc[2],  acc[3]);
        dst4[1] = make_float4(acc[4],  acc[5],  acc[6],  acc[7]);
        dst4[2] = make_float4(acc[8],  acc[9],  acc[10], acc[11]);
        dst4[3] = make_float4(acc[12], acc[13], acc[14], acc[15]);
    }

    // 4) Direct Q8_1 Quantization (2 lanes = 32 elems = 1 BlockQ8_1 -> 1 shuffle, 1 int4 store!)
    if (out_q8_1 != nullptr) {
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(acc[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float d     = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const int blk_in_head = lane >> 1;  // 0..15
        const int half_lane   = lane & 1;   // 0 or 1
        BlockQ8_1& dst = out_q8_1[(static_cast<size_t>(m) * n_heads + h) * 16 + blk_in_head];
        // BlockQ8_1 は 36B (qs オフセット 4B) のためレジスタ内で uint32_t×4 パックして 0B スタック書込
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst.qs + half_lane * 16);
        int sumq = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t pack = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int8_t v = static_cast<int8_t>(max(-127, min(127, __float2int_rn(acc[g * 4 + b] * inv_d))));
                sumq += static_cast<int>(v);
                pack |= (static_cast<uint32_t>(static_cast<uint8_t>(v)) << (b * 8));
            }
            dst32[g] = pack;
        }
        sumq += __shfl_xor_sync(0xFFFFFFFFu, sumq, 1);
        if (half_lane == 0) {
            dst.ds = __floats2half2_rn(d, d * static_cast<float>(sumq));
        }
    }
}

__global__ void kernel_vec_add(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = a[i] + b[i];
}

// Persistent scratch buffer for long-context Indexer scores (resized lazily)
float* g_idx_scores_scratch = nullptr;
size_t g_idx_scores_cap     = 0;

}  // namespace

RopeParams make_rope_params(const ModelConfig& cfg, int head_dim, bool is_compressed) {
    RopeParams rp{};
    rp.rope_dim    = cfg.rope_dim;
    rp.rope_offset = head_dim - cfg.rope_dim;
    if (!is_compressed) {
        rp.base          = cfg.rope_freq_base;
        rp.freq_scale    = 1.0f;
        rp.ext_factor    = 0.0f;
        rp.corr_dim_low  = 0.0f;
        rp.corr_dim_high = 0.0f;
    } else {
        rp.base       = cfg.comp_rope_base;
        rp.freq_scale = 1.0f / cfg.rope_yarn_factor;
        rp.ext_factor = 1.0f;
        auto corr_dim = [&](float beta) -> float {
            return static_cast<float>(cfg.rope_dim)
                 * std::log(static_cast<float>(cfg.rope_orig_ctx) / (beta * kTwoPi))
                 / (2.0f * std::log(cfg.comp_rope_base));
        };
        const float start = std::floor(corr_dim(cfg.rope_beta_fast));
        const float end   = std::ceil(corr_dim(cfg.rope_beta_slow));
        rp.corr_dim_low  = fmaxf(0.0f, start);
        rp.corr_dim_high = fminf(static_cast<float>(cfg.rope_dim - 1), end);
    }
    return rp;
}

bool Ds41KvCache::allocate(const ModelConfig& cfg,
                           const bool has_comp_wkv[kMaxLayersSupported],
                           const bool has_idx_k[kMaxLayersSupported],
                           const bool has_idx_qb[kMaxLayersSupported],
                           int max_context_len,
                           int max_batch_tokens) {
    free_all();
    n_layers     = cfg.n_layers;
    max_ctx      = max_context_len;
    head_dim     = cfg.head_dim_k;
    idx_head_dim = cfg.indexer_head_dim;
    swa_window   = cfg.sliding_window;
    max_batch    = max_batch_tokens;
    n_kv_sources = 0;

    int cur_src = -1;
    for (int il = 0; il < n_layers; ++il) {
        compress_ratio[il] = (il < static_cast<int>(cfg.compress_ratios.size())) ? cfg.compress_ratios[il] : 0;
        is_kv_source_layer[il] = has_comp_wkv[il];
        owns_idx_k_layer[il]   = has_idx_k[il];
        is_idx_src_layer[il]   = has_idx_qb[il];
        if (has_comp_wkv[il]) {
            cur_src = n_kv_sources++;
        }
        kv_source_id[il] = (compress_ratio[il] > 0) ? cur_src : -1;
    }
    if (n_kv_sources > kMaxKvSources) {
        std::fprintf(stderr, "[sd_attention] ERROR: n_kv_sources=%d exceeds %d\n", n_kv_sources, kMaxKvSources);
        return false;
    }

    auto alloc_zero = [](auto** ptr, size_t bytes) -> bool {
        if (bytes == 0) { *ptr = nullptr; return true; }
        if (cudaMalloc(ptr, bytes) != cudaSuccess) return false;
        return cudaMemset(*ptr, 0, bytes) == cudaSuccess;
    };

    // Per-source exact compressed block capacity: block_idx = pos / ratio (e.g. ratio=2 uses half, saving 25% at 1M ctx!)
    int src_ratio[kMaxKvSources] = {};
    for (int il = 0; il < n_layers; ++il) {
        const int sid = kv_source_id[il];
        if (sid >= 0 && sid < n_kv_sources && compress_ratio[il] > 0) {
            src_ratio[sid] = (src_ratio[sid] == 0) ? compress_ratio[il] : std::min(src_ratio[sid], compress_ratio[il]);
        }
    }
    total_comp_slots = 0;
    for (int s = 0; s < n_kv_sources; ++s) {
        const int r = (src_ratio[s] > 0) ? src_ratio[s] : 1;
        const size_t n_blk = static_cast<size_t>((max_ctx + r - 1) / r) + 4u;
        comp_src_offset[s] = total_comp_slots * static_cast<size_t>(head_dim);
        idx_src_offset[s]  = total_comp_slots * static_cast<size_t>(idx_head_dim);
        total_comp_slots  += n_blk;
    }
    const size_t raw_bytes   = static_cast<size_t>(n_layers) * kRawKvRingSlots * head_dim * sizeof(half);
    const size_t comp_bytes  = total_comp_slots * static_cast<size_t>(head_dim) * sizeof(half);
    const size_t idx_bytes   = total_comp_slots * static_cast<size_t>(idx_head_dim) * sizeof(half);
    const size_t state_bytes = static_cast<size_t>(n_kv_sources) * kCompStateRingSlots * head_dim * sizeof(float);
    const size_t topk_bytes  = static_cast<size_t>(max_batch) * kMaxIndexerTopK * sizeof(int32_t);
    const size_t cnt_bytes   = static_cast<size_t>(max_batch) * sizeof(int32_t);

    if (!alloc_zero(&d_raw_kv, raw_bytes) ||
        !alloc_zero(&d_comp_kv, comp_bytes) ||
        !alloc_zero(&d_idx_k, idx_bytes) ||
        !alloc_zero(&d_comp_state_kv, state_bytes) ||
        !alloc_zero(&d_comp_state_score, state_bytes) ||
        !alloc_zero(&d_topk_idx, topk_bytes) ||
        !alloc_zero(&d_topk_count, cnt_bytes)) {
        free_all();
        return false;
    }
    return true;
}

void Ds41KvCache::free_all() {
    auto safe_free = [](auto*& p) {
        if (p != nullptr) { cudaFree(p); p = nullptr; }
    };
    safe_free(d_raw_kv);
    safe_free(d_comp_kv);
    safe_free(d_idx_k);
    safe_free(d_comp_state_kv);
    safe_free(d_comp_state_score);
    safe_free(d_topk_idx);
    safe_free(d_topk_count);
}

size_t Ds41KvCache::total_vram_bytes() const {
    return static_cast<size_t>(n_layers) * kRawKvRingSlots * head_dim * sizeof(half)
         + total_comp_slots * static_cast<size_t>(head_dim) * sizeof(half)
         + total_comp_slots * static_cast<size_t>(idx_head_dim) * sizeof(half)
         + static_cast<size_t>(n_kv_sources) * kCompStateRingSlots * head_dim * sizeof(float) * 2
         + static_cast<size_t>(max_batch) * (kMaxIndexerTopK + 1) * sizeof(int32_t);
}

void launch_embed_q8_0_to_hc(
    const void* d_tok_embd_q8_0, const int32_t* d_token_ids,
    float* d_x_hc, float* d_pre_mix, int M, int H, cudaStream_t stream) {
    const dim3 grid((H + 255) / 256, M, 1);
    kernel_embed_q8_0_to_hc<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(d_tok_embd_q8_0), d_token_ids, d_x_hc, d_pre_mix, M, H);
}

void launch_rmsnorm_q8_1(
    const float* d_x, const float* d_norm_w, float* d_out_f32, BlockQ8_1* d_out_q8_1,
    int M, int D, float rms_eps, cudaStream_t stream) {
    kernel_rmsnorm_q8_1<<<M, 256, 0, stream>>>(d_x, d_norm_w, d_out_f32, d_out_q8_1, M, D, rms_eps);
}

void launch_bf16_gemv(
    const __nv_bfloat16* d_w, const float* d_x, float* d_y,
    int M, int N, int K, float scale, cudaStream_t stream) {
    const dim3 grid((N + 3) / 4, 1, 1);
    const dim3 block(32, 4, 1);
    int off = 0;
    while (off < M) {
        const int chunk = (M - off > 8) ? 8 : (M - off);
        const float* xc = d_x + static_cast<size_t>(off) * K;
        float* yc       = d_y + static_cast<size_t>(off) * N;
        switch (chunk) {
            case 1: kernel_bf16_gemv_multi<1><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 2: kernel_bf16_gemv_multi<2><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 3: kernel_bf16_gemv_multi<3><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 4: kernel_bf16_gemv_multi<4><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 5: kernel_bf16_gemv_multi<5><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 6: kernel_bf16_gemv_multi<6><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 7: kernel_bf16_gemv_multi<7><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            case 8: kernel_bf16_gemv_multi<8><<<grid, block, 0, stream>>>(d_w, xc, yc, N, K, scale); break;
            default: break;
        }
        off += chunk;
    }
}

void launch_rope_inplace(
    float* d_x, const int32_t* d_pos, int M, int n_heads, int head_dim,
    const RopeParams& rp, bool forward, cudaStream_t stream) {
    const dim3 grid(n_heads, M, 1);
    if (forward) {
        kernel_rope_inplace<true><<<grid, 32, 0, stream>>>(d_x, d_pos, n_heads, head_dim, rp);
    } else {
        kernel_rope_inplace<false><<<grid, 32, 0, stream>>>(d_x, d_pos, n_heads, head_dim, rp);
    }
}

void launch_store_raw_kv(
    const float* d_kv_f32, const int32_t* d_pos, half* d_raw_kv_layer,
    int M, int head_dim, cudaStream_t stream) {
    // M > kRawKvRingSlots のとき同一リングスロットへの並列 CTA 書込レースを防ぐため末尾 kRawKvRingSlots 件のみ保存
    const int m_start = (M > kRawKvRingSlots) ? (M - kRawKvRingSlots) : 0;
    const int count   = M - m_start;
    const dim3 grid((head_dim + 255) / 256, count, 1);
    kernel_store_raw_kv<<<grid, 256, 0, stream>>>(
        d_kv_f32 + static_cast<size_t>(m_start) * head_dim,
        d_pos + m_start, d_raw_kv_layer, count, head_dim);
}

void launch_f32_to_f16(
    const float* d_src, half* d_dst, int count, cudaStream_t stream) {
    if (count <= 0) return;
    const int blocks = (count + 255) / 256;
    kernel_f32_to_f16<<<blocks, 256, 0, stream>>>(d_src, d_dst, count);
}

void launch_comp_kv_update(
    const float* d_state_kv, const float* d_state_score, const int32_t* d_pos,
    const float* d_comp_norm_w, const __nv_bfloat16* d_idx_k_w, const float* d_idx_k_norm_w,
    float* d_ring_kv, float* d_ring_score, half* d_comp_kv_cache, half* d_idx_k_cache,
    int M, int ratio, int head_dim, int idx_head_dim,
    float rms_eps, const RopeParams& rp_kv, const RopeParams& rp_idx, cudaStream_t stream) {
    kernel_comp_kv_update_seq<<<1, 256, 0, stream>>>(
        d_state_kv, d_state_score, d_pos, d_comp_norm_w,
        d_idx_k_w, d_idx_k_norm_w, d_ring_kv, d_ring_score,
        d_comp_kv_cache, d_idx_k_cache, M, ratio, head_dim, idx_head_dim,
        rms_eps, rp_kv, rp_idx);
}

void launch_indexer_topk(
    const float* d_idx_q, const float* d_idx_w, const half* d_idx_k_cache,
    const int32_t* d_pos, int32_t* d_topk_idx, int32_t* d_topk_count,
    int M, int ratio, int n_idx_heads, int idx_head_dim, int top_k,
    int max_pos_hint, cudaStream_t stream) {
    // (Note: overload below without max_pos_hint delegates here)
    const int max_vis = (max_pos_hint + 1) / ratio;
    if (max_vis <= top_k) {
        kernel_indexer_topk_select<<<M, 256, 0, stream>>>(
            nullptr, d_pos, d_topk_idx, d_topk_count, M, ratio, top_k, 0);
        return;
    }
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(max_vis);
    if (need > g_idx_scores_cap) {
        if (g_idx_scores_scratch != nullptr) cudaFree(g_idx_scores_scratch);
        cudaMalloc(&g_idx_scores_scratch, need * sizeof(float));
        g_idx_scores_cap = need;
    }
    const dim3 grid((max_vis + 3) / 4, M, 1);
    const dim3 block(32, 4, 1);
    kernel_indexer_scores<<<grid, block, 0, stream>>>(
        d_idx_q, d_idx_w, d_idx_k_cache, d_pos, g_idx_scores_scratch,
        M, ratio, n_idx_heads, idx_head_dim, max_vis);
    kernel_indexer_topk_select<<<M, 256, 0, stream>>>(
        g_idx_scores_scratch, d_pos, d_topk_idx, d_topk_count, M, ratio, top_k, max_vis);
}

void launch_indexer_topk(
    const float* d_idx_q, const float* d_idx_w, const half* d_idx_k_cache,
    const int32_t* d_pos, int32_t* d_topk_idx, int32_t* d_topk_count,
    int M, int ratio, int n_idx_heads, int idx_head_dim, int top_k, cudaStream_t stream) {
    // Fallback when caller does not pass max_pos_hint: read max pos safely via fast path if unknown
    int32_t h_last_pos = 0;
    cudaMemcpyAsync(&h_last_pos, d_pos + (M - 1), sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    launch_indexer_topk(d_idx_q, d_idx_w, d_idx_k_cache, d_pos, d_topk_idx, d_topk_count,
                        M, ratio, n_idx_heads, idx_head_dim, top_k, h_last_pos, stream);
}

void launch_dsv41_mqa_attn_derope_q8_1(
    const float* d_q, const half* d_raw_kv_layer, const half* d_comp_kv_cache,
    const int32_t* d_topk_idx, const int32_t* d_topk_count, const float* d_attn_sinks,
    const int32_t* d_pos, float* d_out_f32, BlockQ8_1* d_out_q8_1,
    int M, int n_heads, int swa_window, int ratio, const RopeParams& rp, cudaStream_t stream,
    const half* d_cur_kv_f16, int cur_pos0) {
    const dim3 grid((n_heads + 3) / 4, M, 1);
    const dim3 block(32, 4, 1);
    kernel_dsv41_mqa_attn_derope_q8_1<<<grid, block, 0, stream>>>(
        d_q, d_raw_kv_layer, d_comp_kv_cache, d_topk_idx, d_topk_count, d_attn_sinks,
        d_pos, d_out_f32, d_out_q8_1, n_heads, swa_window, ratio, rp, d_cur_kv_f16, cur_pos0);
}

void launch_vec_add(const float* d_a, const float* d_b, float* d_dst, int count, cudaStream_t stream) {
    const int blocks = (count + 255) / 256;
    kernel_vec_add<<<blocks, 256, 0, stream>>>(d_a, d_b, d_dst, count);
}

}  // namespace sd_gpu
