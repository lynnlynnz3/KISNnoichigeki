// ============================================================================
// sd_dense_kernels.cuh
//
// 責務 (Responsibility):
//   - SynapseDirect GPU-Resident エンジンの Blackwell (sm_121a) 融合カーネル群の
//     公開インターフェースとデータ構造（Q8_1 活性化、GPU ヒットテーブル／ドアベル、
//     FusedExpertJob 等）を定義する。
//
// ここでは扱わないこと (Out of Scope):
//   - GGUF ファイル読込（sd_gguf.cpp）および NVMe io_uring（Phase 2 sd_tieq_moe）。
// ============================================================================
#pragma once

#include "sd_config.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sd_gpu {

// GGML 互換 Q8_1 活性化ブロック（36 バイト: half2(d, s) + int8 qs[32]）
// d = amax / 127.0, s = d * sum(qs)（Q4_K の dmin 項に必須）
struct BlockQ8_1 {
    half2  ds;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == kQ8_1BlockBytes, "BlockQ8_1 ABI size mismatch");

// GPU 内グルーピングが生成する MoE 融合ジョブ（TIEQ-v2 SVQ8 互換レイアウト）
constexpr int kGpuFusedMaxM = 10;
struct GpuFusedExpertJob {
    int32_t slot;
    int32_t m;
    int32_t tok_idx[kGpuFusedMaxM];
    int32_t pair_idx[kGpuFusedMaxM];
};

// GPU→CPU ゼロコピー・ドアベル（miss=0 の 98%+ 層では CPU を一切起こさない）
constexpr int kMaxMissDoorbellExps = 96;
struct GpuMissDoorbell {
    int32_t n_hit_jobs;                        // GPU が生成したヒットジョブ数
    int32_t n_miss_exps;                       // ミスしたコールド Expert 数（0 なら CPU 介入不要）
    int32_t miss_exp_ids[kMaxMissDoorbellExps];
    int32_t miss_exp_counts[kMaxMissDoorbellExps];
};

// 1) F32 [M, K] → BlockQ8_1 [M, K/32] 量子化（d と sum*d を同時に算出）
void launch_quantize_q8_1(
    const float* d_x, BlockQ8_1* d_y, int M, int K, cudaStream_t stream);

// 2) 融合 mHC Mix + Sinkhorn-20:
//    x_hc [M, 4, H] → flat RMSNorm → hc_fn [24, 4*H] → pre [M, 4], post [M, 4], comb [M, 4, 4]
void launch_hc_mix_sinkhorn(
    const float* d_x_hc, const float* d_hc_fn, const float* d_hc_scale, const float* d_hc_base,
    float* d_pre, float* d_post, float* d_comb,
    int M, int H, float rms_eps, float hc_eps, int sinkhorn_iters, cudaStream_t stream);

// 3) 融合 hc_pre + RMSNorm + Q8_1 量子化（1 カーネルで中間 DRAM 往復ゼロ）
//    x_hc [M, 4, H], pre [M, 4], norm_w [H] → x_norm_f32 [M, H] & x_q8_1 [M, H/32]
void launch_hc_pre_rmsnorm_q8_1(
    const float* d_x_hc, const float* d_pre, const float* d_norm_w,
    float* d_x_norm_f32, BlockQ8_1* d_x_q8_1,
    int M, int H, float rms_eps, cudaStream_t stream);

// 4) 融合 hc_post:
//    dst_hc[m, h, i] = post[m, h] * cur[m, i] + sum_s comb[m, h, s] * residual[m, s, i]
void launch_hc_post(
    const float* d_cur, const float* d_residual_hc, const float* d_post, const float* d_comb,
    float* d_dst_hc, int M, int H, cudaStream_t stream);

// 5) Blackwell sm_121a W-Once コアレス密行列積（Q4_K / Q8_0 / Q6_K, M = 1..9）
//    vx: [N, K] 量子化重み（256B アライン）、vy: [M, K/32] Q8_1、dst: [M, N] F32
void launch_dense_gemv_multi(
    const void* vx, GgmlType w_type, const BlockQ8_1* vy, float* dst,
    int M, int N, int K, cudaStream_t stream);

// 6) 融合 Shared Expert (gate + up + clamped SwiGLU(limit))
//    w_gate, w_up: ともに [N, K] (Q4_K または Q8_0), vy: [M, K/32], dst: [M, N] F32
void launch_fused_shexp_glu(
    const void* w_gate, const void* w_up, GgmlType w_type, const BlockQ8_1* vy, float* dst,
    int M, int N, int K, float clamp_limit, cudaStream_t stream);

// 7) 融合 Grouped Output Projection wo_a (8 groups × [1024, 4096], Q4_K または Q8_0)
//    vy_grouped: [M, n_groups, group_K/32], w_oa: [n_groups, o_rank, group_K] → dst: [M, n_groups * o_rank]
void launch_grouped_wo_a(
    const void* w_oa, GgmlType w_type, const BlockQ8_1* vy_grouped, float* dst,
    int M, int n_groups, int o_rank, int group_K, cudaStream_t stream);

// 8) GPU 常駐ルータ (BF16 GEMV + sqrt(softplus(x)) + bias + Top-K 正規化×scale)
void launch_gpu_router_topk(
    const float* d_x_norm, const __nv_bfloat16* d_gate_w, const float* d_exp_bias,
    int32_t* d_top_ids, float* d_top_weights,
    int M, int n_experts, int H, int top_k, bool norm_weights, float weight_scale, cudaStream_t stream);

// 9) GPU 内ヒットテーブル参照＋融合ジョブ生成（miss=0 時は CPU 同期ゼロ！）
//    d_slot_table: [n_experts] int32（常駐スロット番号 >=0、未常駐は -1）
void launch_gpu_group_hits_misses(
    const int32_t* d_top_ids, const int32_t* d_slot_table,
    GpuFusedExpertJob* d_hit_jobs, GpuMissDoorbell* m_doorbell,
    int M, int top_k, int n_experts, cudaStream_t stream);

}  // namespace sd_gpu
