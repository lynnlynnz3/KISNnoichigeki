// ============================================================================
// sd_dspark.cu
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 GPU 常駐 DSpark ドラフタの実装。
//   - F32 ルータ + Q2_K GPU MoE カーネル + 非因果ブロック MQA Attention +
//     Markov Bias + Confidence Head をすべて GPU 上で実行する（0B スタック維持）。
//
// ここでは扱わないこと (Out of Scope):
//   - 40 層ターゲット本体（sd_model.cu）、TIEQ-v2（sd_tieq_moe.cu）。
// ============================================================================
#include "sd_dspark.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sd_gpu {
namespace {

constexpr int kDsparkMarkovRank = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void kernel_hc_pre_only(
    const float* __restrict__ x_hc,
    const float* __restrict__ pre,
    float* __restrict__ dst,
    int M, int H) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= H) return;
    const float* xm = x_hc + static_cast<size_t>(m) * 4 * H;
    const float* pm = pre + static_cast<size_t>(m) * 4;
    dst[static_cast<size_t>(m) * H + i] =
        pm[0] * xm[0 * H + i] + pm[1] * xm[1 * H + i] + pm[2] * xm[2 * H + i] + pm[3] * xm[3 * H + i];
}

// ============================================================================
// 1. 抽出済みターゲット 3 層 [n_extract][M, H] を GPU 内で [M, n_extract * H] へ結合
// ============================================================================
__global__ void kernel_concat_3layers(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    float* __restrict__ dst,
    int M, int H) {

    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= H) return;
    float* dm = dst + static_cast<size_t>(m) * (3 * H);
    dm[0 * H + i] = h0[static_cast<size_t>(m) * H + i];
    dm[1 * H + i] = h1[static_cast<size_t>(m) * H + i];
    dm[2 * H + i] = h2[static_cast<size_t>(m) * H + i];
}

// ============================================================================
// 2. DSpark F32 ルータ (sqrt(softplus(x)) + bias + Top-K=3, E=128)
// ============================================================================
__global__ void kernel_dspark_router_f32(
    const float* __restrict__ x_norm,
    const float* __restrict__ gate_w,      // [E, H] F32
    const float* __restrict__ exp_bias,    // [E] F32
    int32_t* __restrict__ out_ids,         // [M, top_k]
    float* __restrict__ out_weights,       // [M, top_k]
    int M, int E, int H, int top_k, bool norm_weights, float weight_scale) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;  // 256 threads (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_probs[256];
    __shared__ float sm_scores[256];
    __shared__ int32_t chosen[8];
    __shared__ float chosen_w[8];

    const float4* xv = reinterpret_cast<const float4*>(x_norm + static_cast<size_t>(m) * H);
    const int n4 = H >> 2;
    for (int e = warp; e < E; e += 8) {
        const float4* wv = reinterpret_cast<const float4*>(gate_w + static_cast<size_t>(e) * H);
        float dot = 0.0f;
        for (int i = lane; i < n4; i += 32) {
            const float4 x4 = xv[i];
            const float4 w4 = wv[i];
            dot = fmaf(x4.x, w4.x, fmaf(x4.y, w4.y, fmaf(x4.z, w4.z, fmaf(x4.w, w4.w, dot))));
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            const float sp = (dot > 20.0f) ? dot : log1pf(expf(dot));
            const float pr = sqrtf(fmaxf(sp, 0.0f));
            sm_probs[e]  = pr;
            sm_scores[e] = pr + ((exp_bias != nullptr) ? exp_bias[e] : 0.0f);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_s = -INFINITY;
            int best_e = 0;
            for (int e = 0; e < E; ++e) {
                if (sm_scores[e] > best_s) { best_s = sm_scores[e]; best_e = e; }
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

// ============================================================================
// 3. DSpark Q2_K GPU MoE カーネル (Gate+Up+clamped SwiGLU および Down+重み付き合算)
//    block_q2_K = 84 B (scales[16] + qs[64] + half d + half dmin) for 256 elems.
//    1 warp per output row, 16 lanes * 16 elems = 256 elems/block!
// ============================================================================
__device__ __forceinline__ float dot_q2_k_block_with_q8_1(
    const uint8_t* blk_ptr, const BlockQ8_1* y_blks, int lane) {
    // 1 block_q2_K = 256 elements = 8 BlockQ8_1 (32 elems each) = 16 sub-blocks of 16 elems
    // lane (0..31): half = lane >> 4 (0..1 -> 128 elems each), sb = lane & 15?
    // Even simpler: 32 lanes handle 8 elems each -> 32 * 8 = 256 elems exact!
    // Map: sb16 = lane >> 1 (0..15, each 16-elem sub-block), half8 = lane & 1 (0: elems 0..7, 1: elems 8..15)
    const int sb16  = lane >> 1;   // 0..15
    const int half8 = lane & 1;    // 0..1
    const uint16_t d_bits  = static_cast<uint16_t>(blk_ptr[80]) | (static_cast<uint16_t>(blk_ptr[81]) << 8);
    const uint16_t dm_bits = static_cast<uint16_t>(blk_ptr[82]) | (static_cast<uint16_t>(blk_ptr[83]) << 8);
    const float d    = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const float dmin = __half2float(*reinterpret_cast<const half*>(&dm_bits));

    const uint8_t sc = blk_ptr[sb16];
    const float dl = d    * static_cast<float>(sc & 0x0Fu);
    const float ml = dmin * static_cast<float>(sc >> 4);

    // sb16 = chunk128 * 8 + j * 2 + part16
    const int chunk128 = sb16 >> 3;        // 0..1
    const int rem8     = sb16 & 7;         // 0..7
    const int j_shift  = (rem8 >> 1) * 2;  // 0, 2, 4, 6
    const int part16   = rem8 & 1;         // 0 or 1 (offset 0 or 16 in 32B q chunk)
    const uint8_t* qptr = blk_ptr + 16 + chunk128 * 32 + part16 * 16 + half8 * 8;

    // Corresponding BlockQ8_1: y_blk = sb16 >> 1 (0..7), sub16 = sb16 & 1 (0: 0..15, 1: 16..31)
    const BlockQ8_1& yb = y_blks[sb16 >> 1];
    const float dy = __low2float(yb.ds);
    const int8_t* yq = yb.qs + (sb16 & 1) * 16 + half8 * 8;

    // 100% lossless 32-bit ロード＋__dp4a 整数内積（旧 8 バイトスカラループと数学的にビット完全同一）
    // kQ2_KBlockBytes = 84 B (4B アライン)、qptr と yq はともに 4B アライン保証
    const uint32_t q32_0 = *reinterpret_cast<const uint32_t*>(qptr + 0);
    const uint32_t q32_1 = *reinterpret_cast<const uint32_t*>(qptr + 4);
    const int q_pack0 = static_cast<int>((q32_0 >> j_shift) & 0x03030303u);
    const int q_pack1 = static_cast<int>((q32_1 >> j_shift) & 0x03030303u);
    const int y_pack0 = *reinterpret_cast<const int*>(yq + 0);
    const int y_pack1 = *reinterpret_cast<const int*>(yq + 4);
    const int sum_qy  = __dp4a(q_pack0, y_pack0, __dp4a(q_pack1, y_pack1, 0));
    const int sum_y   = __dp4a(0x01010101, y_pack0, __dp4a(0x01010101, y_pack1, 0));
    return dy * (dl * static_cast<float>(sum_qy) - ml * static_cast<float>(sum_y));
}

__global__ void kernel_dspark_q2_k_moe_gu(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const BlockQ8_1* __restrict__ x_q8_1,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ mid_out,           // [M * top_k, N]
    int M, int top_k, int N, int K, float clamp_limit) {

    const int pair = blockIdx.y;  // 0 .. M*top_k - 1
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int row  = blockIdx.x * 4 + warp;
    if (pair >= M * top_k || row >= N) return;

    const int tok = pair / top_k;
    const int eid = top_ids[pair];
    const int nb_k = K >> 8;
    const size_t row_bytes = static_cast<size_t>(nb_k) * kQ2_KBlockBytes;
    const size_t exp_bytes = static_cast<size_t>(N) * row_bytes;
    const uint8_t* gp = w_gate_exps + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
    const uint8_t* up = w_up_exps   + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
    const BlockQ8_1* y_tok = x_q8_1 + static_cast<size_t>(tok) * (K >> 5);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int kb = 0; kb < nb_k; ++kb) {
        const BlockQ8_1* yb = y_tok + kb * 8;
        acc_g += dot_q2_k_block_with_q8_1(gp + static_cast<size_t>(kb) * kQ2_KBlockBytes, yb, lane);
        acc_u += dot_q2_k_block_with_q8_1(up + static_cast<size_t>(kb) * kQ2_KBlockBytes, yb, lane);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        const float gc = fminf(acc_g, clamp_limit);
        const float uc = fmaxf(-clamp_limit, fminf(acc_u, clamp_limit));
        mid_out[static_cast<size_t>(pair) * N + row] = (gc / (1.0f + __expf(-gc))) * uc;
    }
}

__global__ void kernel_dspark_q2_k_moe_down(
    const uint8_t* __restrict__ w_down_exps,
    const BlockQ8_1* __restrict__ mid_q8_1,  // [M * top_k, K/32]
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ dst_out,             // [M, N] (N = H = 5120)
    int M, int top_k, int N, int K) {

    const int tok  = blockIdx.y;  // 0 .. M - 1
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int row  = blockIdx.x * 4 + warp;
    if (tok >= M || row >= N) return;

    const int nb_k = K >> 8;
    const size_t row_bytes = static_cast<size_t>(nb_k) * kQ2_KBlockBytes;
    const size_t exp_bytes = static_cast<size_t>(N) * row_bytes;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int eid  = top_ids[pair];
        const float w  = top_weights[pair];
        const uint8_t* dp = w_down_exps + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
        const BlockQ8_1* y_pair = mid_q8_1 + static_cast<size_t>(pair) * (K >> 5);
        float acc = 0.0f;
        for (int kb = 0; kb < nb_k; ++kb) {
            acc += dot_q2_k_block_with_q8_1(dp + static_cast<size_t>(kb) * kQ2_KBlockBytes, y_pair + kb * 8, lane);
        }
        total += w * warp_sum(acc);
    }
    if (lane == 0) {
        dst_out[static_cast<size_t>(tok) * N + row] = total;
    }
}

// ============================================================================
// 3b. DSpark Q8_0 GPU MoE カーネル (公式 dspark-*-Q8_0.gguf 直接実行用)
//     block_q8_0 = 34 B (2B half d + 32B int8 qs) for 32 elems.
//     1 warp per output row; each lane processes strided 32-elem blocks via __dp4a.
// ============================================================================
__device__ __forceinline__ float dot_q8_0_block_with_q8_1(
    const uint8_t* blk_ptr, const BlockQ8_1& yb) {
    // kQ8_0BlockBytes = 34 B (2B アライン、4B 非アライン) のため uint16_t ロードで安全に 32-bit 結合
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk_ptr);
    const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const float dy = __low2float(yb.ds);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk_ptr + 2);
    const int* y32 = reinterpret_cast<const int*>(yb.qs);
    int sumi = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint32_t w32 = static_cast<uint32_t>(w16[2 * g]) |
                             (static_cast<uint32_t>(w16[2 * g + 1]) << 16);
        sumi = __dp4a(static_cast<int>(w32), y32[g], sumi);
    }
    return (dw * dy) * static_cast<float>(sumi);
}

__global__ void kernel_dspark_q8_0_moe_gu(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const BlockQ8_1* __restrict__ x_q8_1,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ mid_out,           // [M * top_k, N]
    int M, int top_k, int N, int K, float clamp_limit) {

    const int pair = blockIdx.y;  // 0 .. M*top_k - 1
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int row  = blockIdx.x * 4 + warp;
    if (pair >= M * top_k || row >= N) return;

    const int tok = pair / top_k;
    const int eid = top_ids[pair];
    const int nb_k = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb_k) * kQ8_0BlockBytes;
    const size_t exp_bytes = static_cast<size_t>(N) * row_bytes;
    const uint8_t* gp = w_gate_exps + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
    const uint8_t* up = w_up_exps   + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
    const BlockQ8_1* y_tok = x_q8_1 + static_cast<size_t>(tok) * nb_k;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int kb = lane; kb < nb_k; kb += 32) {
        const BlockQ8_1& yb = y_tok[kb];
        acc_g += dot_q8_0_block_with_q8_1(gp + static_cast<size_t>(kb) * kQ8_0BlockBytes, yb);
        acc_u += dot_q8_0_block_with_q8_1(up + static_cast<size_t>(kb) * kQ8_0BlockBytes, yb);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        const float gc = fminf(acc_g, clamp_limit);
        const float uc = fmaxf(-clamp_limit, fminf(acc_u, clamp_limit));
        mid_out[static_cast<size_t>(pair) * N + row] = (gc / (1.0f + __expf(-gc))) * uc;
    }
}

__global__ void kernel_dspark_q8_0_moe_down(
    const uint8_t* __restrict__ w_down_exps,
    const BlockQ8_1* __restrict__ mid_q8_1,  // [M * top_k, K/32]
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ dst_out,             // [M, N] (N = H = 5120)
    int M, int top_k, int N, int K) {

    const int tok  = blockIdx.y;  // 0 .. M - 1
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int row  = blockIdx.x * 4 + warp;
    if (tok >= M || row >= N) return;

    const int nb_k = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb_k) * kQ8_0BlockBytes;
    const size_t exp_bytes = static_cast<size_t>(N) * row_bytes;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int eid  = top_ids[pair];
        const float w  = top_weights[pair];
        const uint8_t* dp = w_down_exps + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
        const BlockQ8_1* y_pair = mid_q8_1 + static_cast<size_t>(pair) * nb_k;
        float acc = 0.0f;
        for (int kb = lane; kb < nb_k; kb += 32) {
            acc += dot_q8_0_block_with_q8_1(dp + static_cast<size_t>(kb) * kQ8_0BlockBytes, y_pair[kb]);
        }
        total += w * warp_sum(acc);
    }
    if (lane == 0) {
        dst_out[static_cast<size_t>(tok) * N + row] = total;
    }
}

// ============================================================================
// 3c. DSpark MXFP4 GPU MoE カーネル (公式 dspark-*-Q8_0.gguf ネイティブ MXFP4 experts 用)
//     block_mxfp4 = 17 B (1B E8M0 exponent + 16B packed FP4 E2M1 nibbles) for 32 elems.
//     低ニブル qs[j]&0xF が要素 j (0..15)、高ニブル qs[j]>>4 が要素 j+16 (16..31)。
//     2x 整数 LUT {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} と int8 入力の内積により
//     ループ内の浮動小数点変換をゼロにしつつ GGML block_mxfp4 とビット完全同一を実現する。
// ============================================================================
__device__ __forceinline__ float e8m0_to_f32_half_dev(uint8_t e) {
    // 0.5 * e8m0_to_f32(e) を IEEE-754 ビット操作で直接生成（整数 2x FP4 LUT の 1/2 を吸収）
    if (e < 2u) {
        return (e == 0u) ? 2.938735877e-39f : 5.877471754e-39f;  // 2^-128, 2^-127
    }
    const uint32_t bits = static_cast<uint32_t>(e - 1u) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dot_mxfp4_block_with_q8_1(
    const uint8_t* blk_ptr, const BlockQ8_1& yb) {
    // 2x FP4 E2M1 値テーブル（0.5 刻みの実値を 2 倍して int8 整数内積へ統合）
    static constexpr int8_t kFp4TwoX[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    const float dw_half = e8m0_to_f32_half_dev(blk_ptr[0]);
    const float dy = __low2float(yb.ds);
    const uint8_t* qs = blk_ptr + 1;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = qs[j];
        sumi += static_cast<int>(kFp4TwoX[q & 0x0Fu]) * static_cast<int>(yb.qs[j]);
        sumi += static_cast<int>(kFp4TwoX[(q >> 4) & 0x0Fu]) * static_cast<int>(yb.qs[j + 16]);
    }
    return (dw_half * dy) * static_cast<float>(sumi);
}

__global__ void kernel_dspark_mxfp4_moe_gu(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const BlockQ8_1* __restrict__ x_q8_1,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ mid_out,           // [M * top_k, N]
    int M, int top_k, int N, int K, float clamp_limit) {

    const int pair = blockIdx.y;  // 0 .. M*top_k - 1
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int row  = blockIdx.x * 4 + warp;
    if (pair >= M * top_k || row >= N) return;

    const int tok = pair / top_k;
    const int eid = top_ids[pair];
    const int nb_k = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb_k) * kMXFP4BlockBytes;
    const size_t exp_bytes = static_cast<size_t>(N) * row_bytes;
    const uint8_t* gp = w_gate_exps + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
    const uint8_t* up = w_up_exps   + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
    const BlockQ8_1* y_tok = x_q8_1 + static_cast<size_t>(tok) * nb_k;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int kb = lane; kb < nb_k; kb += 32) {
        const BlockQ8_1& yb = y_tok[kb];
        acc_g += dot_mxfp4_block_with_q8_1(gp + static_cast<size_t>(kb) * kMXFP4BlockBytes, yb);
        acc_u += dot_mxfp4_block_with_q8_1(up + static_cast<size_t>(kb) * kMXFP4BlockBytes, yb);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        const float gc = fminf(acc_g, clamp_limit);
        const float uc = fmaxf(-clamp_limit, fminf(acc_u, clamp_limit));
        mid_out[static_cast<size_t>(pair) * N + row] = (gc / (1.0f + __expf(-gc))) * uc;
    }
}

__global__ void kernel_dspark_mxfp4_moe_down(
    const uint8_t* __restrict__ w_down_exps,
    const BlockQ8_1* __restrict__ mid_q8_1,  // [M * top_k, K/32]
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ dst_out,             // [M, N] (N = H = 5120)
    int M, int top_k, int N, int K) {

    const int tok  = blockIdx.y;  // 0 .. M - 1
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int row  = blockIdx.x * 4 + warp;
    if (tok >= M || row >= N) return;

    const int nb_k = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb_k) * kMXFP4BlockBytes;
    const size_t exp_bytes = static_cast<size_t>(N) * row_bytes;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int eid  = top_ids[pair];
        const float w  = top_weights[pair];
        const uint8_t* dp = w_down_exps + static_cast<size_t>(eid) * exp_bytes + static_cast<size_t>(row) * row_bytes;
        const BlockQ8_1* y_pair = mid_q8_1 + static_cast<size_t>(pair) * nb_k;
        float acc = 0.0f;
        for (int kb = lane; kb < nb_k; kb += 32) {
            acc += dot_mxfp4_block_with_q8_1(dp + static_cast<size_t>(kb) * kMXFP4BlockBytes, y_pair[kb]);
        }
        total += w * warp_sum(acc);
    }
    if (lane == 0) {
        dst_out[static_cast<size_t>(tok) * N + row] = total;
    }
}

// ============================================================================
// 4. DSpark 非因果ブロック MQA Attention + DeRoPE + Q8_1
//    各ノイズトークン m (位置 pos0 + m) は:
//      - 注入済みターゲット KV リング: [max(0, pos0 - swa_window + 1) .. pos0 - 1]
//      - 自ブロックのノイズ KV: kv_noise[0 .. B-1] (非因果・双方向!)
//      - attn_sinks[h]
//    のすべてに注意を向け、レジスタ内 DeRoPE + 直接 Q8_1 出力を行う。
// ============================================================================
__global__ void kernel_dspark_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__device__ __forceinline__ float dspark_rope_theta(int pos, int pair_idx, float base, int rope_dim) {
    return static_cast<float>(pos) * powf(base, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(rope_dim));
}

// 0-Barrier / 0-SMEM / 16B-Coalesced Warp-Per-Head DSpark Block MQA + DeRoPE + Q8_1
__global__ void kernel_dspark_block_mqa_derope_q8_1(
    const float* __restrict__ q_all,          // [B, n_heads, 512]
    const half* __restrict__ kv_ring_layer,   // [kRawKvRingSlots, 512]
    const half* __restrict__ kv_noise,        // [B, 512]
    const float* __restrict__ attn_sinks,     // [n_heads]
    int pos0, int B, int n_heads, int swa_window,
    float rope_base, int rope_dim, int rope_offset,
    BlockQ8_1* __restrict__ out_q8_1) {

    const int lane = threadIdx.x;
    const int h    = blockIdx.x * blockDim.y + threadIdx.y;
    const int m    = blockIdx.y;
    if (h >= n_heads || m >= B) return;

    const int pos    = pos0 + m;
    const int d_base = lane * 16;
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

    auto attend_key = [&](const half* kptr) {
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

    const int ring_start = max(0, pos - swa_window + 1);
    for (int kp = ring_start; kp < pos0; ++kp) {
        attend_key(kv_ring_layer + static_cast<size_t>(kp & (kRawKvRingSlots - 1)) * 512);
    }
    for (int j = 0; j < B; ++j) {
        attend_key(kv_noise + static_cast<size_t>(j) * 512);
    }

    const float inv_l = 1.0f / l_val;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] *= inv_l;

    if (d_base >= rope_offset && d_base < rope_offset + rope_dim) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int pair_idx = (d_base + 2 * p - rope_offset) >> 1;
            const float theta = dspark_rope_theta(pos, pair_idx, rope_base, rope_dim);
            float sin_t = 0.0f, cos_t = 0.0f;
            __sincosf(theta, &sin_t, &cos_t);
            const float o0 = acc[2 * p + 0];
            const float o1 = acc[2 * p + 1];
            acc[2 * p + 0] =  o0 * cos_t + o1 * sin_t;
            acc[2 * p + 1] = -o0 * sin_t + o1 * cos_t;
        }
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(acc[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float d     = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int blk_in_head = lane >> 1;
    const int half_lane   = lane & 1;
    BlockQ8_1& dst = out_q8_1[(static_cast<size_t>(m) * n_heads + h) * 16 + blk_in_head];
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
    if (half_lane == 0) dst.ds = __floats2half2_rn(d, d * static_cast<float>(sumq));
}

// ============================================================================
// 5. DSpark Markov Bias + Confidence + Argmax (1 ステップあたり < 80 us!)
// ============================================================================
__global__ void kernel_dspark_conf_head(
    const float* __restrict__ conf_inp_i,       // [H=5120]
    const __nv_bfloat16* __restrict__ markov_w1,// [V, 256]
    const float* __restrict__ conf_proj_w,      // [5376]
    int32_t prev_tok,
    int H, int R,
    float* __restrict__ out_conf) {

    const int tid  = threadIdx.x;  // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* w1_prev = markov_w1 + static_cast<size_t>(prev_tok) * R;

    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) {
        dot = fmaf(conf_inp_i[i], conf_proj_w[i], dot);
    }
    if (tid < R) {
        dot = fmaf(__bfloat162float(w1_prev[tid]), conf_proj_w[H + tid], dot);
    }
    __shared__ float sm_red[8];
    dot = warp_sum(dot);
    if (lane == 0) sm_red[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) *out_conf = 1.0f / (1.0f + expf(-t));
    }
}

__global__ void kernel_dspark_markov_argmax_stage1(
    const float* __restrict__ base_logits_i,     // [V]
    const __nv_bfloat16* __restrict__ markov_w1, // [V, 256]
    const __nv_bfloat16* __restrict__ markov_w2, // [V, 256]
    int32_t prev_tok, int V, int R,
    float* __restrict__ block_best_val,
    int32_t* __restrict__ block_best_idx) {

    // 1 CTA = 8 warps = 8 vocab rows per stride; load w1_prev[256] into shared memory once!
    __shared__ float sm_w1[kDsparkMarkovRank];
    const int tid  = threadIdx.x;  // 256 threads
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const __nv_bfloat16* w1_row = markov_w1 + static_cast<size_t>(prev_tok) * R;
    if (tid < R) sm_w1[tid] = __bfloat162float(w1_row[tid]);
    __syncthreads();

    float best_v = -INFINITY;
    int32_t best_i = 0;

    // Each warp evaluates rows strided by gridDim.x * 8
    const int stride = gridDim.x * 8;
    for (int v = blockIdx.x * 8 + warp; v < V; v += stride) {
        const uint4* w2_v = reinterpret_cast<const uint4*>(markov_w2 + static_cast<size_t>(v) * R);
        // R = 256 -> 32 uint4 (each lane handles 1 uint4 = 8 BF16 exact!)
        const uint4 raw = w2_v[lane];
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        const int base = lane * 8;
        float dot = g0.x * sm_w1[base + 0] + g0.y * sm_w1[base + 1]
                  + g1.x * sm_w1[base + 2] + g1.y * sm_w1[base + 3]
                  + g2.x * sm_w1[base + 4] + g2.y * sm_w1[base + 5]
                  + g3.x * sm_w1[base + 6] + g3.y * sm_w1[base + 7];
        dot = warp_sum(dot);
        if (lane == 0) {
            const float score = base_logits_i[v] + dot;
            if (score > best_v) { best_v = score; best_i = v; }
        }
    }

    __shared__ float sm_bv[8];
    __shared__ int32_t sm_bi[8];
    if (lane == 0) { sm_bv[warp] = best_v; sm_bi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sm_bv[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? sm_bi[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            block_best_val[blockIdx.x] = bv;
            block_best_idx[blockIdx.x] = bi;
        }
    }
}

__global__ void kernel_dspark_markov_argmax_stage2(
    const float* __restrict__ block_best_val,
    const int32_t* __restrict__ block_best_idx,
    int n_blocks,
    int32_t* __restrict__ out_tok) {

    const int lane = threadIdx.x;  // 32 threads (or 256)
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = lane; i < n_blocks; i += blockDim.x) {
        if (block_best_val[i] > bv) { bv = block_best_val[i]; bi = block_best_idx[i]; }
    }
    const int warp = lane >> 5;
    const int wl   = lane & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (wl == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float fv = (wl < 8) ? sm_v[wl] : -INFINITY;
        int32_t fi = (wl < 8) ? sm_i[wl] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, fv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, fi, off);
            if (ov > fv) { fv = ov; fi = oi; }
        }
        if (wl == 0) *out_tok = fi;
    }
}

// Persistent tiny buffers for 2-stage Markov argmax
float*   g_mkv_blk_val = nullptr;
int32_t* g_mkv_blk_idx = nullptr;
constexpr int kMarkovStage1Blocks = 192;

}  // namespace

Ds41DsparkDrafter::~Ds41DsparkDrafter() {
    auto sf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
    for (int s = 0; s < kTieqMaxOooSlots; ++s) sf(d_kv_rings_[s]);
    d_kv_ring_ = nullptr;
    sf(d_snap_kv_ring_);
    sf(d_concat_enc_);
    sf(d_concat_q8_1_);
    sf(d_inp_g_f32_);
    sf(d_inp_g_q8_1_);
    sf(d_inj_kv_f32_);
    sf(d_pos_buf_);
    sf(d_noise_toks_);
    sf(d_x_hc_a_);
    sf(d_x_hc_b_);
    sf(d_pre_mix_);
    sf(d_attn_pre_);
    sf(d_post_);
    sf(d_comb_);
    sf(d_cur_f32_);
    sf(d_cur_q8_1_);
    sf(d_qr_f32_);
    sf(d_qr_q8_1_);
    sf(d_q_f32_);
    sf(d_kv_noise_f32_);
    sf(d_kv_noise_f16_);
    sf(d_attn_out_q8_1_);
    sf(d_wo_a_f32_);
    sf(d_wo_a_q8_1_);
    sf(d_attn_out_f32_);
    sf(d_top_ids_);
    sf(d_top_weights_);
    sf(d_moe_mid_);
    sf(d_moe_mid_q8_1_);
    sf(d_moe_out_);
    sf(d_shexp_mid_);
    sf(d_shexp_mid_q8_);
    sf(d_shexp_out_);
    sf(d_ffn_out_);
    sf(d_conf_inp_);
    sf(d_base_logits_);
    sf(d_markov_out_tok_);
    sf(d_markov_out_cnf_);
}

bool Ds41DsparkDrafter::init(const std::string& dspark_gguf_path, Ds41GpuModel& target) {
    if (!store_.index_file(dspark_gguf_path)) return false;
    // DSpark の全テンソル（Q2_K experts 含む）を 1 つの GPU アリーナへロード (~4.8 GiB)
    if (!store_.load_dense_to_gpu({}, -1)) return false;

    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int V = target.config().n_vocab;
    const int B = kDsparkMaxBlockSize;

    fc_w_          = store_.find_gpu("fc.weight");
    enc_norm_w_    = store_.find_gpu("enc.output_norm.weight");
    output_norm_w_ = store_.find_gpu("output_norm.weight");
    markov_w1_     = store_.find_gpu("markov_w1.weight");
    markov_w2_     = store_.find_gpu("markov_w2.weight");
    conf_proj_w_   = store_.find_gpu("conf_proj.weight");
    if (!fc_w_ || !enc_norm_w_ || !output_norm_w_ || !markov_w1_ || !markov_w2_) {
        std::fprintf(stderr, "[sd_dspark] ERROR: missing top-level DSpark tensors\n");
        return false;
    }

    layers_.resize(static_cast<size_t>(L));
    for (int il = 0; il < L; ++il) {
        auto& lw = layers_[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.attn_norm     = store_.find_gpu(p + "attn_norm.weight");
        lw.attn_sinks    = store_.find_gpu(p + "attn_sinks.weight");
        lw.wq_a          = store_.find_gpu(p + "attn_q_a.weight");
        lw.attn_q_a_norm = store_.find_gpu(p + "attn_q_a_norm.weight");
        lw.wq_b          = store_.find_gpu(p + "attn_q_b.weight");
        lw.wkv           = store_.find_gpu(p + "attn_kv.weight");
        lw.attn_kv_norm  = store_.find_gpu(p + "attn_kv_a_norm.weight");
        lw.wo_a          = store_.find_gpu(p + "attn_output_a.weight");
        lw.wo_b          = store_.find_gpu(p + "attn_output_b.weight");
        lw.hc_attn_fn    = store_.find_gpu(p + "hc_attn_fn.weight");
        lw.hc_attn_scale = store_.find_gpu(p + "hc_attn_scale.weight");
        lw.hc_attn_base  = store_.find_gpu(p + "hc_attn_base.weight");
        lw.hc_ffn_fn     = store_.find_gpu(p + "hc_ffn_fn.weight");
        lw.hc_ffn_scale  = store_.find_gpu(p + "hc_ffn_scale.weight");
        lw.hc_ffn_base   = store_.find_gpu(p + "hc_ffn_base.weight");
        lw.ffn_norm      = store_.find_gpu(p + "ffn_norm.weight");
        lw.ffn_gate_inp  = store_.find_gpu(p + "ffn_gate_inp.weight");
        lw.exp_probs_b   = store_.find_gpu(p + "exp_probs_b.bias");
        lw.gate_exps     = store_.find_gpu(p + "ffn_gate_exps.weight");
        lw.up_exps       = store_.find_gpu(p + "ffn_up_exps.weight");
        lw.down_exps     = store_.find_gpu(p + "ffn_down_exps.weight");
        lw.shexp_gate    = store_.find_gpu(p + "ffn_gate_shexp.weight");
        lw.shexp_up      = store_.find_gpu(p + "ffn_up_shexp.weight");
        lw.shexp_down    = store_.find_gpu(p + "ffn_down_shexp.weight");
        if (!lw.attn_norm || !lw.wq_a || !lw.wq_b || !lw.wkv || !lw.wo_a || !lw.wo_b ||
            !lw.gate_exps || !lw.up_exps || !lw.down_exps || !lw.shexp_gate) {
            std::fprintf(stderr, "[sd_dspark] ERROR: missing layer %d DSpark tensors\n", il);
            return false;
        }
        auto is_supported_moe_type = [](GgmlType t) -> bool {
            return t == GgmlType::kQ2_K || t == GgmlType::kQ8_0 || t == GgmlType::kMXFP4;
        };
        if (!is_supported_moe_type(lw.gate_exps->type) ||
            !is_supported_moe_type(lw.up_exps->type) ||
            !is_supported_moe_type(lw.down_exps->type) ||
            lw.gate_exps->type != lw.up_exps->type) {
            std::fprintf(stderr,
                         "[sd_dspark] ERROR: unsupported DSpark MoE dtype on layer %d "
                         "(gate=%u up=%u down=%u; supported: Q2_K=10, Q8_0=8, MXFP4=39)\n",
                         il,
                         static_cast<unsigned>(lw.gate_exps->type),
                         static_cast<unsigned>(lw.up_exps->type),
                         static_cast<unsigned>(lw.down_exps->type));
            return false;
        }
    }

    rope_cfg_ = make_rope_params(cfg, cfg.head_dim_k, false);
    n_extract_ = static_cast<int>(cfg.dflash_target_layers.size());
    if (n_extract_ != 3) {
        std::fprintf(stderr, "[sd_dspark] ERROR: expected 3 target_layers, got %d\n", n_extract_);
        return false;
    }

    // ターゲットモデル側へ抽出層フックを登録（GPU 内ゼロコピー共有！）
    std::vector<int> extract_ids(cfg.dflash_target_layers.begin(), cfg.dflash_target_layers.end());
    target.set_dspark_extract_layers(extract_ids);

    auto alloc = [](auto** p, size_t cnt) -> bool {
        return cudaMalloc(p, cnt * sizeof(**p)) == cudaSuccess;
    };
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int enc_dim = n_extract_ * H;
    for (int s = 0; s < kTieqMaxOooSlots; ++s) {
        if (!alloc(&d_kv_rings_[s], static_cast<size_t>(L) * kRawKvRingSlots * cfg.head_dim_k)) return false;
    }
    if (false ||
        !alloc(&d_concat_enc_, static_cast<size_t>(max_inj_batch_) * enc_dim) ||
        !alloc(&d_concat_q8_1_, static_cast<size_t>(max_inj_batch_) * (enc_dim >> 5)) ||
        !alloc(&d_inp_g_f32_, static_cast<size_t>(max_inj_batch_) * H) ||
        !alloc(&d_inp_g_q8_1_, static_cast<size_t>(max_inj_batch_) * (H >> 5)) ||
        !alloc(&d_inj_kv_f32_, static_cast<size_t>(max_inj_batch_) * cfg.head_dim_k) ||
        !alloc(&d_pos_buf_, static_cast<size_t>(max_inj_batch_)) ||
        !alloc(&d_noise_toks_, static_cast<size_t>(B)) ||
        !alloc(&d_x_hc_a_, static_cast<size_t>(B) * kHcStreamCount * H) ||
        !alloc(&d_x_hc_b_, static_cast<size_t>(B) * kHcStreamCount * H) ||
        !alloc(&d_pre_mix_, static_cast<size_t>(B) * kHcStreamCount) ||
        !alloc(&d_attn_pre_, static_cast<size_t>(B) * kHcStreamCount) ||
        !alloc(&d_post_, static_cast<size_t>(B) * kHcStreamCount) ||
        !alloc(&d_comb_, static_cast<size_t>(B) * 16) ||
        !alloc(&d_cur_f32_, static_cast<size_t>(B) * H) ||
        !alloc(&d_cur_q8_1_, static_cast<size_t>(B) * (H >> 5)) ||
        !alloc(&d_qr_f32_, static_cast<size_t>(B) * cfg.q_lora_rank) ||
        !alloc(&d_qr_q8_1_, static_cast<size_t>(B) * (cfg.q_lora_rank >> 5)) ||
        !alloc(&d_q_f32_, static_cast<size_t>(B) * cfg.n_heads * cfg.head_dim_k) ||
        !alloc(&d_kv_noise_f32_, static_cast<size_t>(B) * cfg.head_dim_k) ||
        !alloc(&d_kv_noise_f16_, static_cast<size_t>(B) * cfg.head_dim_k) ||
        !alloc(&d_attn_out_q8_1_, static_cast<size_t>(B) * cfg.n_heads * 16) ||
        !alloc(&d_wo_a_f32_, static_cast<size_t>(B) * oa_dim) ||
        !alloc(&d_wo_a_q8_1_, static_cast<size_t>(B) * (oa_dim >> 5)) ||
        !alloc(&d_attn_out_f32_, static_cast<size_t>(B) * H) ||
        !alloc(&d_top_ids_, static_cast<size_t>(B) * cfg.n_experts_used) ||
        !alloc(&d_top_weights_, static_cast<size_t>(B) * cfg.n_experts_used) ||
        !alloc(&d_moe_mid_, static_cast<size_t>(B) * cfg.n_experts_used * cfg.n_ff_exp) ||
        !alloc(&d_moe_mid_q8_1_, static_cast<size_t>(B) * cfg.n_experts_used * (cfg.n_ff_exp >> 5)) ||
        !alloc(&d_moe_out_, static_cast<size_t>(B) * H) ||
        !alloc(&d_shexp_mid_, static_cast<size_t>(B) * cfg.n_ff_exp) ||
        !alloc(&d_shexp_mid_q8_, static_cast<size_t>(B) * (cfg.n_ff_exp >> 5)) ||
        !alloc(&d_shexp_out_, static_cast<size_t>(B) * H) ||
        !alloc(&d_ffn_out_, static_cast<size_t>(B) * H) ||
        !alloc(&d_conf_inp_, static_cast<size_t>(B) * H) ||
        !alloc(&d_base_logits_, static_cast<size_t>(B) * V) ||
        !alloc(&d_markov_out_tok_, 1) ||
        !alloc(&d_markov_out_cnf_, 1)) {
        std::fprintf(stderr, "[sd_dspark] ERROR: scratch GPU allocation failed\n");
        return false;
    }
    d_kv_ring_ = d_kv_rings_[0];
    active_slot_ = 0;
    if (g_mkv_blk_val == nullptr) {
        cudaMalloc(&g_mkv_blk_val, kMarkovStage1Blocks * sizeof(float));
        cudaMalloc(&g_mkv_blk_idx, kMarkovStage1Blocks * sizeof(int32_t));
    }

    const char* moe_dtype_name = (!layers_.empty() && layers_[0].gate_exps != nullptr)
                                     ? ggml_type_name(layers_[0].gate_exps->type) : "UNKNOWN";
    std::printf("[sd_dspark] READY: %.2f GiB GPU | L=%d E=%d top_k=%d moe=%s block=%d mask=%d extract=[%d,%d,%d]\n",
                static_cast<double>(store_.total_gpu_bytes()) / (1024.0 * 1024.0 * 1024.0),
                L, cfg.n_experts, cfg.n_experts_used, moe_dtype_name, B, cfg.dflash_mask_token_id,
                extract_ids[0], extract_ids[1], extract_ids[2]);
    return true;
}

void Ds41DsparkDrafter::save_kv_snapshot(cudaStream_t stream) {
    const ModelConfig& cfg = store_.config();
    const size_t bytes = static_cast<size_t>(cfg.n_layers) * kRawKvRingSlots * cfg.head_dim_k * sizeof(half);
    if (bytes == 0 || d_kv_ring_ == nullptr) return;
    if (d_snap_kv_ring_ == nullptr) {
        if (cudaMalloc(&d_snap_kv_ring_, bytes) != cudaSuccess) return;
    }
    cudaMemcpyAsync(d_snap_kv_ring_, d_kv_ring_, bytes, cudaMemcpyDeviceToDevice, stream);
    cudaStreamSynchronize(stream);
}

void Ds41DsparkDrafter::restore_kv_snapshot(cudaStream_t stream) {
    const ModelConfig& cfg = store_.config();
    const size_t bytes = static_cast<size_t>(cfg.n_layers) * kRawKvRingSlots * cfg.head_dim_k * sizeof(half);
    if (bytes == 0 || d_kv_ring_ == nullptr || d_snap_kv_ring_ == nullptr) return;
    cudaMemcpyAsync(d_kv_ring_, d_snap_kv_ring_, bytes, cudaMemcpyDeviceToDevice, stream);
}

bool Ds41DsparkDrafter::inject_target_hidden(Ds41GpuModel& target, int start_pos, int n_accept) {
    if (n_accept <= 0) return true;
    const ModelConfig& cfg = store_.config();
    const int H = cfg.n_embd;
    const int L = cfg.n_layers;
    cudaStream_t st = target.stream();

    // プリフィルが 128 トークン超のときは直近 SWA=128 分だけ注入すれば十分（リング幅 128！）
    int offset = 0;
    if (n_accept > cfg.sliding_window) {
        offset = n_accept - cfg.sliding_window;
    }
    const int M = n_accept - offset;
    const int pos0 = start_pos + offset;

    std::vector<int32_t> h_pos(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) h_pos[static_cast<size_t>(m)] = pos0 + m;
    cudaMemcpyAsync(d_pos_buf_, h_pos.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    const float* h0 = target.d_extracted_hidden(0) + static_cast<size_t>(offset) * H;
    const float* h1 = target.d_extracted_hidden(1) + static_cast<size_t>(offset) * H;
    const float* h2 = target.d_extracted_hidden(2) + static_cast<size_t>(offset) * H;

    const dim3 cgrid((H + 255) / 256, M, 1);
    kernel_concat_3layers<<<cgrid, 256, 0, st>>>(h0, h1, h2, d_concat_enc_, M, H);
    launch_quantize_q8_1(d_concat_enc_, d_concat_q8_1_, M, 3 * H, st);
    launch_dense_gemv_multi(fc_w_->d_ptr, fc_w_->type, d_concat_q8_1_, d_inp_g_f32_, M, H, 3 * H, st);
    launch_rmsnorm_q8_1(d_inp_g_f32_, reinterpret_cast<const float*>(enc_norm_w_->d_ptr),
                        d_inp_g_f32_, d_inp_g_q8_1_, M, H, cfg.rms_norm_eps, st);

    for (int il = 0; il < L; ++il) {
        const auto& lw = layers_[static_cast<size_t>(il)];
        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_inp_g_q8_1_, d_inj_kv_f32_, M, cfg.head_dim_k, H, st);
        launch_rmsnorm_q8_1(d_inj_kv_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                            d_inj_kv_f32_, nullptr, M, cfg.head_dim_k, cfg.rms_norm_eps, st);
        launch_rope_inplace(d_inj_kv_f32_, d_pos_buf_, M, 1, cfg.head_dim_k, rope_cfg_, true, st);
        half* ring_l = d_kv_ring_ + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
        launch_store_raw_kv(d_inj_kv_f32_, d_pos_buf_, ring_l, M, cfg.head_dim_k, st);
    }
    return true;
}

bool Ds41DsparkDrafter::draft_block(
    Ds41GpuModel& target,
    int32_t id_last,
    int pos0,
    int n_max,
    int n_min,
    float p_min,
    std::vector<int32_t>& out_draft_tokens,
    std::vector<float>* out_draft_confs) {

    out_draft_tokens.clear();
    if (out_draft_confs != nullptr) out_draft_confs->clear();
    const ModelConfig& cfg = store_.config();
    const int L = cfg.n_layers;
    const int H = cfg.n_embd;
    const int V = target.config().n_vocab;
    const int block_cap = std::min(kDsparkMaxBlockSize, std::max(1, cfg.dflash_block_size));
    const int B = std::max(1, std::min(n_max, block_cap));
    const int oa_dim = cfg.o_group_count * cfg.o_lora_rank;
    const int group_K = (cfg.n_heads / cfg.o_group_count) * cfg.head_dim_k;
    cudaStream_t st = target.stream();

    // 1. ノイズブロック入力: [id_last, mask, mask, ...] at [pos0, pos0+1, ...]
    std::vector<int32_t> h_toks(static_cast<size_t>(B), cfg.dflash_mask_token_id);
    std::vector<int32_t> h_pos(static_cast<size_t>(B));
    h_toks[0] = id_last;
    for (int i = 0; i < B; ++i) h_pos[static_cast<size_t>(i)] = pos0 + i;

    cudaMemcpyAsync(d_noise_toks_, h_toks.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_pos_buf_, h_pos.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    float* d_x_cur = d_x_hc_a_;
    float* d_x_alt = d_x_hc_b_;
    launch_embed_q8_0_to_hc(target.tok_embd_view()->d_ptr, d_noise_toks_, d_x_cur, d_pre_mix_, B, H, st);

    // 2. DSpark 3 層ループ（DS41 遅延 mHC + 非因果ブロック MQA + Q2_K MoE + Shared Expert）
    for (int il = 0; il < L; ++il) {
        const auto& lw = layers_[static_cast<size_t>(il)];

        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_attn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_attn_base->d_ptr),
            d_attn_pre_, d_post_, d_comb_,
            B, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, st);

        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_pre_mix_, reinterpret_cast<const float*>(lw.attn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, B, H, cfg.rms_norm_eps, st);

        launch_dense_gemv_multi(lw.wq_a->d_ptr, lw.wq_a->type, d_cur_q8_1_, d_qr_f32_, B, cfg.q_lora_rank, H, st);
        launch_rmsnorm_q8_1(d_qr_f32_, reinterpret_cast<const float*>(lw.attn_q_a_norm->d_ptr),
                            d_qr_f32_, d_qr_q8_1_, B, cfg.q_lora_rank, cfg.rms_norm_eps, st);
        launch_dense_gemv_multi(lw.wq_b->d_ptr, lw.wq_b->type, d_qr_q8_1_, d_q_f32_,
                                B, cfg.n_heads * cfg.head_dim_k, cfg.q_lora_rank, st);
        launch_rope_inplace(d_q_f32_, d_pos_buf_, B, cfg.n_heads, cfg.head_dim_k, rope_cfg_, true, st);

        launch_dense_gemv_multi(lw.wkv->d_ptr, lw.wkv->type, d_cur_q8_1_, d_kv_noise_f32_, B, cfg.head_dim_k, H, st);
        launch_rmsnorm_q8_1(d_kv_noise_f32_, reinterpret_cast<const float*>(lw.attn_kv_norm->d_ptr),
                            d_kv_noise_f32_, nullptr, B, cfg.head_dim_k, cfg.rms_norm_eps, st);
        launch_rope_inplace(d_kv_noise_f32_, d_pos_buf_, B, 1, cfg.head_dim_k, rope_cfg_, true, st);
        kernel_dspark_f32_to_f16<<<(B * cfg.head_dim_k + 255) / 256, 256, 0, st>>>(
            d_kv_noise_f32_, d_kv_noise_f16_, B * cfg.head_dim_k);

        const half* ring_l = d_kv_ring_ + static_cast<size_t>(il) * kRawKvRingSlots * cfg.head_dim_k;
        const dim3 agrid((cfg.n_heads + 3) / 4, B, 1);
        const dim3 ablk(32, 4, 1);
        kernel_dspark_block_mqa_derope_q8_1<<<agrid, ablk, 0, st>>>(
            d_q_f32_, ring_l, d_kv_noise_f16_,
            reinterpret_cast<const float*>(lw.attn_sinks->d_ptr),
            pos0, B, cfg.n_heads, cfg.sliding_window,
            rope_cfg_.base, rope_cfg_.rope_dim, rope_cfg_.rope_offset, d_attn_out_q8_1_);

        launch_grouped_wo_a(lw.wo_a->d_ptr, lw.wo_a->type, d_attn_out_q8_1_, d_wo_a_f32_,
                            B, cfg.o_group_count, cfg.o_lora_rank, group_K, st);
        launch_quantize_q8_1(d_wo_a_f32_, d_wo_a_q8_1_, B, oa_dim, st);
        launch_dense_gemv_multi(lw.wo_b->d_ptr, lw.wo_b->type, d_wo_a_q8_1_, d_attn_out_f32_, B, H, oa_dim, st);

        launch_hc_post(d_attn_out_f32_, d_x_cur, d_post_, d_comb_, d_x_alt, B, H, st);
        std::swap(d_x_cur, d_x_alt);

        // FFN mHC + Router (F32) + Q2_K MoE + Shared Expert
        launch_hc_mix_sinkhorn(
            d_x_cur,
            reinterpret_cast<const float*>(lw.hc_ffn_fn->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_scale->d_ptr),
            reinterpret_cast<const float*>(lw.hc_ffn_base->d_ptr),
            d_pre_mix_, d_post_, d_comb_,
            B, H, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, st);

        launch_hc_pre_rmsnorm_q8_1(
            d_x_cur, d_attn_pre_, reinterpret_cast<const float*>(lw.ffn_norm->d_ptr),
            d_cur_f32_, d_cur_q8_1_, B, H, cfg.rms_norm_eps, st);

        kernel_dspark_router_f32<<<B, 256, 0, st>>>(
            d_cur_f32_,
            reinterpret_cast<const float*>(lw.ffn_gate_inp->d_ptr),
            reinterpret_cast<const float*>(lw.exp_probs_b->d_ptr),
            d_top_ids_, d_top_weights_,
            B, cfg.n_experts, H, cfg.n_experts_used,
            cfg.expert_weights_norm, cfg.expert_weights_scale);

        const float cl_exp = (il < static_cast<int>(cfg.swiglu_clamp_exp.size())) ? cfg.swiglu_clamp_exp[il] : 10.0f;
        const float cl_sh  = (il < static_cast<int>(cfg.swiglu_clamp_shexp.size())) ? cfg.swiglu_clamp_shexp[il] : 10.0f;

        const dim3 gu_grid((cfg.n_ff_exp + 3) / 4, B * cfg.n_experts_used, 1);
        const dim3 blk32x4(32, 4, 1);
        if (lw.gate_exps->type == GgmlType::kMXFP4) {
            kernel_dspark_mxfp4_moe_gu<<<gu_grid, blk32x4, 0, st>>>(
                reinterpret_cast<const uint8_t*>(lw.gate_exps->d_ptr),
                reinterpret_cast<const uint8_t*>(lw.up_exps->d_ptr),
                d_cur_q8_1_, d_top_ids_, d_moe_mid_, B, cfg.n_experts_used, cfg.n_ff_exp, H, cl_exp);
        } else if (lw.gate_exps->type == GgmlType::kQ8_0) {
            kernel_dspark_q8_0_moe_gu<<<gu_grid, blk32x4, 0, st>>>(
                reinterpret_cast<const uint8_t*>(lw.gate_exps->d_ptr),
                reinterpret_cast<const uint8_t*>(lw.up_exps->d_ptr),
                d_cur_q8_1_, d_top_ids_, d_moe_mid_, B, cfg.n_experts_used, cfg.n_ff_exp, H, cl_exp);
        } else {
            kernel_dspark_q2_k_moe_gu<<<gu_grid, blk32x4, 0, st>>>(
                reinterpret_cast<const uint8_t*>(lw.gate_exps->d_ptr),
                reinterpret_cast<const uint8_t*>(lw.up_exps->d_ptr),
                d_cur_q8_1_, d_top_ids_, d_moe_mid_, B, cfg.n_experts_used, cfg.n_ff_exp, H, cl_exp);
        }
        launch_quantize_q8_1(d_moe_mid_, d_moe_mid_q8_1_, B * cfg.n_experts_used, cfg.n_ff_exp, st);
        const dim3 dn_grid((H + 3) / 4, B, 1);
        if (lw.down_exps->type == GgmlType::kMXFP4) {
            kernel_dspark_mxfp4_moe_down<<<dn_grid, blk32x4, 0, st>>>(
                reinterpret_cast<const uint8_t*>(lw.down_exps->d_ptr),
                d_moe_mid_q8_1_, d_top_ids_, d_top_weights_, d_moe_out_,
                B, cfg.n_experts_used, H, cfg.n_ff_exp);
        } else if (lw.down_exps->type == GgmlType::kQ8_0) {
            kernel_dspark_q8_0_moe_down<<<dn_grid, blk32x4, 0, st>>>(
                reinterpret_cast<const uint8_t*>(lw.down_exps->d_ptr),
                d_moe_mid_q8_1_, d_top_ids_, d_top_weights_, d_moe_out_,
                B, cfg.n_experts_used, H, cfg.n_ff_exp);
        } else {
            kernel_dspark_q2_k_moe_down<<<dn_grid, blk32x4, 0, st>>>(
                reinterpret_cast<const uint8_t*>(lw.down_exps->d_ptr),
                d_moe_mid_q8_1_, d_top_ids_, d_top_weights_, d_moe_out_,
                B, cfg.n_experts_used, H, cfg.n_ff_exp);
        }

        launch_fused_shexp_glu(lw.shexp_gate->d_ptr, lw.shexp_up->d_ptr, lw.shexp_up->type,
                               d_cur_q8_1_, d_shexp_mid_, B, cfg.n_ff_exp, H, cl_sh, st);
        launch_quantize_q8_1(d_shexp_mid_, d_shexp_mid_q8_, B, cfg.n_ff_exp, st);
        launch_dense_gemv_multi(lw.shexp_down->d_ptr, lw.shexp_down->type,
                                d_shexp_mid_q8_, d_shexp_out_, B, H, cfg.n_ff_exp, st);

        launch_vec_add(d_moe_out_, d_shexp_out_, d_ffn_out_, B * H, st);
        launch_hc_post(d_ffn_out_, d_x_cur, d_post_, d_comb_, d_x_alt, B, H, st);
        std::swap(d_x_cur, d_x_alt);
    }

    // 3. 最終崩壊: pre-norm を d_conf_inp_ へ正確に保存し、output_norm -> 共有 LM Head (Q6_K)
    const dim3 pgrid((H + 255) / 256, B, 1);
    kernel_hc_pre_only<<<pgrid, 256, 0, st>>>(d_x_cur, d_pre_mix_, d_conf_inp_, B, H);
    launch_rmsnorm_q8_1(d_conf_inp_, reinterpret_cast<const float*>(output_norm_w_->d_ptr),
                        d_cur_f32_, d_cur_q8_1_, B, H, cfg.rms_norm_eps, st);

    launch_dense_gemv_multi(target.output_w_view()->d_ptr, target.output_w_view()->type,
                            d_cur_q8_1_, d_base_logits_, B, V, H, st);

    // 4. Markov Chain + Confidence Head (i = 0 .. B-1)
    int32_t prev = id_last;
    for (int i = 0; i < B; ++i) {
        float conf_val = 1.0f;
        if (conf_proj_w_ != nullptr && (out_draft_confs != nullptr || (p_min > 0.0f && i >= n_min))) {
            kernel_dspark_conf_head<<<1, 256, 0, st>>>(
                d_conf_inp_ + static_cast<size_t>(i) * H,
                reinterpret_cast<const __nv_bfloat16*>(markov_w1_->d_ptr),
                reinterpret_cast<const float*>(conf_proj_w_->d_ptr),
                prev, H, kDsparkMarkovRank, d_markov_out_cnf_);
            cudaMemcpyAsync(&conf_val, d_markov_out_cnf_, sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (p_min > 0.0f && i >= n_min && conf_val < p_min) {
                break;
            }
        }

        kernel_dspark_markov_argmax_stage1<<<kMarkovStage1Blocks, 256, 0, st>>>(
            d_base_logits_ + static_cast<size_t>(i) * V,
            reinterpret_cast<const __nv_bfloat16*>(markov_w1_->d_ptr),
            reinterpret_cast<const __nv_bfloat16*>(markov_w2_->d_ptr),
            prev, V, kDsparkMarkovRank, g_mkv_blk_val, g_mkv_blk_idx);
        kernel_dspark_markov_argmax_stage2<<<1, 256, 0, st>>>(
            g_mkv_blk_val, g_mkv_blk_idx, kMarkovStage1Blocks, d_markov_out_tok_);
        int32_t tok = 0;
        cudaMemcpyAsync(&tok, d_markov_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        out_draft_tokens.push_back(tok);
        if (out_draft_confs != nullptr) out_draft_confs->push_back(conf_val);
        prev = tok;
    }
    return true;
}

}  // namespace sd_gpu
