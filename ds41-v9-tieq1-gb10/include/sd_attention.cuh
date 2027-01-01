// ============================================================================
// sd_attention.cuh
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 向け GPU 常駐 Attention / KV Cache / Compressor /
//     Lightning Indexer / Embedding / RMSNorm / RoPE / DeRoPE カーネルを宣言する。
//   - 全 40 層の Raw SWA KV（256 スロットリング）、4 つの共有 Compressed KV ソース、
//     Indexer K キャッシュ、Top-512 インデックスをすべて GPU VRAM 内に保持する。
//
// ここでは扱わないこと (Out of Scope):
//   - GGUF 読込（sd_gguf.cpp）および TIEQ-v2 MoE（sd_tieq_moe.cu）。
//   - Engram テーブル読込とゲート加算（sd_engram.cu）。
// ============================================================================
#pragma once

#include "sd_config.hpp"
#include "sd_dense_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sd_gpu {

// DeepSeek-V4.1 Raw SWA リング長（SWA=128 + 投機ロールバック余裕 128 = 256）
constexpr int kRawKvRingSlots       = 256;   // 2 のべき乗で高速マスク [slots]
// 圧縮 KV 未完了ブロック状態リング（64 枠 = 最大 48 トークンの非同期 OoO ロールバック後も上書きされない余裕 [+384 KiB]）
constexpr int kCompStateRingSlots   = 64;    // 2 のべき乗で高速マスク [slots]
constexpr int kMaxKvSources         = 8;     // 共有圧縮 KV ソース上限（DS41=4）
constexpr int kMaxIndexerTopK       = 512;   // Lightning Indexer Top-K 上限

// YaRN RoPE 設定（層ごとに ratio==0 用と ratio>0 用を切り替える）
struct RopeParams {
    float base;
    float freq_scale;
    float ext_factor;
    float corr_dim_low;
    float corr_dim_high;
    int   rope_dim;
    int   rope_offset;
};

// ホスト側で ggml_rope_yarn_corr_dims と完全一致するパラメータを計算する
RopeParams make_rope_params(const ModelConfig& cfg, int head_dim, bool is_compressed);

// 全 40 層の KV Cache + Compressed KV + Indexer K を 1 つの GPU メモリで管理する。
// 所有権: allocate() で確保し、free_all() またはデストラクタで一括解放する。
struct Ds41KvCache {
    int n_layers        = 0;
    int max_ctx         = 0;
    size_t comp_src_offset[kMaxKvSources] = {};
    size_t idx_src_offset[kMaxKvSources]  = {};
    size_t total_comp_slots = 0;
    int head_dim        = 512;
    int idx_head_dim    = 128;
    int swa_window      = 128;
    int n_kv_sources    = 0;

    // 各層 -> 共有 KV ソース番号（0..n_kv_sources-1, ratio==0 層は -1）
    int kv_source_id[kMaxLayersSupported]        = {};
    bool is_kv_source_layer[kMaxLayersSupported] = {};
    bool owns_idx_k_layer[kMaxLayersSupported]   = {};
    bool is_idx_src_layer[kMaxLayersSupported]   = {};
    int compress_ratio[kMaxLayersSupported]      = {};

    // Raw SWA KV: [n_layers, kRawKvRingSlots, head_dim] (FP16) -> 40*256*512*2B = 10 MiB
    half*  d_raw_kv       = nullptr;
    // Compressed KV: [n_kv_sources, max_ctx, head_dim] (FP16) -> 4*16384*512*2B = 64 MiB
    half*  d_comp_kv      = nullptr;
    // Indexer K: [n_kv_sources, max_ctx, idx_head_dim] (FP16) -> 4*16384*128*2B = 16 MiB
    half*  d_idx_k        = nullptr;
    // Compressor pending ring: [n_kv_sources, kCompStateRingSlots, head_dim] (FP32)
    float* d_comp_state_kv    = nullptr;
    float* d_comp_state_score = nullptr;

    // 1 ステップ共有バッファ: [max_batch, kMaxIndexerTopK] (int32)
    int32_t* d_topk_idx   = nullptr;
    int32_t* d_topk_count = nullptr;  // [max_batch]
    int max_batch         = 0;

    bool allocate(const ModelConfig& cfg,
                  const bool has_comp_wkv[kMaxLayersSupported],
                  const bool has_idx_k[kMaxLayersSupported],
                  const bool has_idx_qb[kMaxLayersSupported],
                  int max_context_len,
                  int max_batch_tokens);
    void free_all();
    size_t total_vram_bytes() const;

    Ds41KvCache() = default;
    ~Ds41KvCache() { free_all(); }
    Ds41KvCache(const Ds41KvCache&) = delete;
    Ds41KvCache& operator=(const Ds41KvCache&) = delete;
};

// 1. Token Embedding (Q8_0) -> x_hc [M, 4, H] 複製 + pre_mix [M, 4] = [1, 0, 0, 0]
void launch_embed_q8_0_to_hc(
    const void* d_tok_embd_q8_0,
    const int32_t* d_token_ids,
    float* d_x_hc,
    float* d_pre_mix,
    int M, int H, cudaStream_t stream);

// 2. 汎用 RMSNorm + 任意 Q8_1 量子化（qr / kv / output_norm 用）
void launch_rmsnorm_q8_1(
    const float* d_x,
    const float* d_norm_w,
    float* d_out_f32,          // nullable
    BlockQ8_1* d_out_q8_1,     // nullable
    int M, int D, float rms_eps, cudaStream_t stream);

// 3. 汎用 BF16 GEMV（M >= 1 任意バッチ対応: comp_wkv / comp_wgate / idx_k / idx_proj 用）
void launch_bf16_gemv(
    const __nv_bfloat16* d_w,  // [N, K] row-major
    const float* d_x,          // [M, K]
    float* d_y,                // [M, N]
    int M, int N, int K, float scale, cudaStream_t stream);

// 4. In-place YaRN RoPE（LLAMA_ROPE_TYPE_NORM, forward=true / DeRoPE forward=false）
//    x: [M, n_heads, head_dim]
void launch_rope_inplace(
    float* d_x,
    const int32_t* d_pos,      // [M]
    int M, int n_heads, int head_dim,
    const RopeParams& rp, bool forward, cudaStream_t stream);

// 5. Raw SWA KV 保存（FP32 [M, head_dim] -> d_raw_kv[il][pos & 255] FP16）
void launch_store_raw_kv(
    const float* d_kv_f32,
    const int32_t* d_pos,
    half* d_raw_kv_layer,
    int M, int head_dim, cudaStream_t stream);

// 5b. FP32 -> FP16 変換（長チャンクプリフィル時に現在チャンクの KV をリング上書きせず直接参照するため）
void launch_f32_to_f16(
    const float* d_src,
    half* d_dst,
    int count,
    cudaStream_t stream);

// 6. Compressed KV + Indexer K 更新（KV ソース層のみ実行）
void launch_comp_kv_update(
    const float* d_state_kv,          // [M, 512]
    const float* d_state_score,       // [M, 512] (ratio==1 のときは d_state_kv と同一可)
    const int32_t* d_pos,             // [M]
    const float* d_comp_norm_w,       // [512]
    const __nv_bfloat16* d_idx_k_w,   // [128, 512] (nullable if !owns_idx_k)
    const float* d_idx_k_norm_w,      // [128]      (nullable if !owns_idx_k)
    float* d_ring_kv,                 // [kCompStateRingSlots, 512]
    float* d_ring_score,              // [kCompStateRingSlots, 512]
    half* d_comp_kv_cache,            // [max_ctx, 512]
    half* d_idx_k_cache,              // [max_ctx, 128] (nullable)
    int M, int ratio, int head_dim, int idx_head_dim,
    float rms_eps, const RopeParams& rp_kv, const RopeParams& rp_idx,
    cudaStream_t stream);

// 7. Lightning Indexer スコア計算 + Top-K（Index ソース層のみ実行）
void launch_indexer_topk(
    const float* d_idx_q,             // [M, 32, 128] (RoPE 済み)
    const float* d_idx_w,             // [M, 32] (1/sqrt(32*128) スケール済み)
    const half* d_idx_k_cache,        // [max_ctx, 128]
    const int32_t* d_pos,             // [M]
    int32_t* d_topk_idx,              // [M, kMaxIndexerTopK]
    int32_t* d_topk_count,            // [M]
    int M, int ratio, int n_idx_heads, int idx_head_dim, int top_k,
    int max_pos_hint, cudaStream_t stream);

void launch_indexer_topk(
    const float* d_idx_q,             // [M, 32, 128] (RoPE 済み)
    const float* d_idx_w,             // [M, 32] (1/sqrt(32*128) スケール済み)
    const half* d_idx_k_cache,        // [max_ctx, 128]
    const int32_t* d_pos,             // [M]
    int32_t* d_topk_idx,              // [M, kMaxIndexerTopK]
    int32_t* d_topk_count,            // [M]
    int M, int ratio, int n_idx_heads, int idx_head_dim, int top_k,
    cudaStream_t stream);

// 8. 融合 MQA Attention (Raw SWA + Compressed Top-K + attn_sinks) + レジスタ内 DeRoPE + Q8_1 出力
void launch_dsv41_mqa_attn_derope_q8_1(
    const float* d_q,                 // [M, n_heads, 512] (RoPE 済み)
    const half* d_raw_kv_layer,       // [kRawKvRingSlots, 512]
    const half* d_comp_kv_cache,      // [max_ctx, 512] (nullable if ratio==0)
    const int32_t* d_topk_idx,        // [M, kMaxIndexerTopK] (nullable if ratio==0)
    const int32_t* d_topk_count,      // [M] (nullable if ratio==0)
    const float* d_attn_sinks,        // [n_heads]
    const int32_t* d_pos,             // [M]
    float* d_out_f32,                 // [M, n_heads, 512] (nullable)
    BlockQ8_1* d_out_q8_1,            // [M, n_heads * 16] (nullable)
    int M, int n_heads, int swa_window, int ratio,
    const RopeParams& rp, cudaStream_t stream,
    const half* d_cur_kv_f16 = nullptr, int cur_pos0 = 0);

// 9. ベクトル加算 dst[i] = a[i] + b[i]（shexp + moe 合算用）
void launch_vec_add(const float* d_a, const float* d_b, float* d_dst, int count, cudaStream_t stream);

}  // namespace sd_gpu
