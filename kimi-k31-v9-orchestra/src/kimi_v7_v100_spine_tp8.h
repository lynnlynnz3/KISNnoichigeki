// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — Wave V4: 8xV100 Full-Mesh Spine Tensor Parallelism (TP8)
// Public C ABI Header (`libkimi_v7_v100_spine_tp8.so`)
// ============================================================================
// 責務 (Responsibility):
//   - 8x Tesla V100-SXM2-16GB (7.2 TB/s HBM2 + 56/56 Full-Mesh Direct P2P) 上で
//     Kimi-K3.1-Pro (2.78T) の全 93 層 Spine (KDA 69 層 + DSA 24 層 + L0 Dense +
//     MoE 92 層 Pre/Shared/Post + Cross-Layer AttnRes + RMSNorm) を 1/8 TP で並列実行する
//     独立ライブラリの C ABI 契約を定義する。
//   - 既存 `kimi_v7_fast_engine.cu` / 稼働中 `:18450` サーバを一切変更・妨害しない。
//   - NCCL ゼロの 2-Phase `FP16 Posted Push AllReduce` (固定昇順 `0..N-1` 縮約・ダブルバッファ)
//     により、全 GPU 上の複製活性化 (`d_h`, `d_prefix_sum`, `d_resi_stack`) を
//     ビット単位完全一致 (`g0 == g1 == ... == g7`, `0 bit diffs`) に維持する。
//   - 既存 `kimi_v7_dspark_export.h` の `KisnTreeVerifyPlan` / `KisnTreeCommitPlan` /
//     `KisnDsparkTargetExportView` と 100% 互換を維持する。
//
// ここでは扱わないこと (Out of Scope):
//   - Routed MoE エキスパート実行 (`kimi_v7_moe_runtime.cu` / 10-GPU MoE プールが担当)。
//   - Python 側ブリッジ接続 (`kimi_v7_fast_proto.py` への配線は Gate-1 実機合格後の次フェーズ)。
// ============================================================================

#pragma once

#include "kimi_v7_dspark_export.h"

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Wave V4 TP8 構成・形状定数（単位付き） ----
constexpr int32_t kTp8MaxGpus              = 8;
constexpr int32_t kTp8NumLayersTotal       = 93;
constexpr int32_t kTp8NumKdaLayers         = 69;
constexpr int32_t kTp8NumDsaLayers         = 24;
constexpr int32_t kTp8HiddenDim            = 7168;
constexpr int32_t kTp8NumHeads             = 96;
constexpr int32_t kTp8KdaHeadDim           = 128;
constexpr int32_t kTp8KdaInnerDim          = kTp8NumHeads * kTp8KdaHeadDim;  // 12,288
constexpr int32_t kTp8KdaConvKernel        = 4;
constexpr int32_t kTp8MlaQLoraRank         = 1536;
constexpr int32_t kTp8MlaKvLoraRank        = 512;
constexpr int32_t kTp8MlaKPeDim            = 64;
constexpr int32_t kTp8MlaQkNopeDim         = 128;
constexpr int32_t kTp8MlaQHeadFullDim      = kTp8MlaQkNopeDim + kTp8MlaKPeDim;  // 192
constexpr int32_t kTp8MlaQCatDim           = kTp8MlaKvLoraRank + kTp8MlaKPeDim; // 576
constexpr int32_t kTp8DsaKvbPerHeadRows    = 256;                               // k_b(128) + v_b(128)
constexpr int32_t kTp8IdxNumHeads          = 32;
constexpr int32_t kTp8IdxHeadDim           = 128;
constexpr int32_t kTp8AttnResBlockSize     = 12;
constexpr int32_t kTp8MaxResiStackSlots    = 12;   // ceil(93 / 12) = 8 <= 12
constexpr int32_t kTp8MaxStepTokens        = 32;
constexpr int32_t kTp8DefaultMinFreeMib    = 384;

// 重み形式識別子 (既存 0..3 は 100% 後方互換、4..5 は Wave V7-A オプトイン量子化格納)
constexpr int32_t kTp8WeightKindNone              = 0;
constexpr int32_t kTp8WeightKindMxfp8             = 1;    // F8_E4M3 [out, in] + E8M0 [out, in/32]
constexpr int32_t kTp8WeightKindBf16              = 2;    // uint16_t BF16 [out, in]
constexpr int32_t kTp8WeightKindF32               = 3;    // float FP32 [out, in]
constexpr int32_t kTp8WeightKindInt8G128FromBf16  = 4;    // ホスト BF16 入力 -> 登録時シャード単位 INT8-g128 量子化格納
constexpr int32_t kTp8WeightKindNvfp4B16FromMxfp8 = 5;    // ホスト MXFP8+E8M0 入力 -> 登録時シャード単位 NVFP4-b16 量子化格納
constexpr int32_t kTp8WeightKindInt8G128          = kTp8WeightKindInt8G128FromBf16;
constexpr int32_t kTp8WeightKindNvfp4B16          = kTp8WeightKindNvfp4B16FromMxfp8;

// TP シャーディング方針識別子
constexpr int32_t kTp8ShardReplicated      = 0;    // 全 GPU へ同一複製 (f_a, q_a, kv_a 等)
constexpr int32_t kTp8ShardRow             = 1;    // 出力行方向を 1/N 分割 (q/k/v/g/f_b/b/q_b/gate/down/shared_gate/up)
constexpr int32_t kTp8ShardCol             = 2;    // 入力列方向を 1/N 分割 (o_proj, routed_up, shared_down, l0_down)
constexpr int32_t kTp8ShardKvbHeads        = 3;    // DSA kv_b_proj [96*256, 512] をヘッド軸 1/N 分割 (常に BF16 保護)
constexpr int32_t kTp8ShardGpu0Only        = 4;    // GPU 0 単独常駐 (L83/L87/L91/L92 Lightning Indexer wq_b/wk/wp 用)

// Posted Push AllReduce 精度モード
constexpr int32_t kTp8AllReduceModeF32     = 0;    // 既定: 完全無損失 FP32 (`float4` Posted Push, 桁落ち・クリップ 0)
constexpr int32_t kTp8AllReduceModeF16     = 1;    // 任意高速: 省帯域 FP16 (`uint4` 8-half Posted Push)
constexpr int32_t kTp8AllReduceModeBf16    = 2;    // 任意高速・非飽和: 省帯域 BF16 (`uint4` 8-bf16 Posted Push, FP32 指数域 ±3.4e38 維持)

// 重み登録記述子 (ホスト上の未分割全行列を受け取り、指定 shard_mode に応じて自動 1/N 分割転送)
// 注意: 既存 ABI レイアウト (32 バイト) を 1 バイトも変更しない。
struct KimiTp8WeightDesc {
    int32_t     kind;        // kTp8WeightKind{Mxfp8, Bf16, F32, Int8G128FromBf16, Nvfp4B16FromMxfp8}
    int32_t     shard_mode;  // kTp8Shard{Replicated, Row, Col, KvbHeads, Gpu0Only}
    int32_t     full_out_dim;
    int32_t     full_in_dim;
    const void* w_host;      // uint8_t* (MXFP8/NVFP4元) | uint16_t* (BF16/INT8元) | float* (F32)
    const void* s_host;      // uint8_t* E8M0 scales (MXFP8/NVFP4元のみ必須, 他は nullptr)
};

// KDA 1 層登録記述子 (`96 heads = n_gpus * (96 / n_gpus)`)
struct KimiTp8KdaLayerDesc {
    int32_t      layer_idx;
    int32_t      fa_wid;             // Replicated [fa_dim, 7168] (Kimi-K3.1: fa_dim=128)
    int32_t      q_wid;              // Row-sharded [12288, 7168]
    int32_t      k_wid;              // Row-sharded [12288, 7168]
    int32_t      v_wid;              // Row-sharded [12288, 7168]
    int32_t      fb_wid;             // Row-sharded [12288, fa_dim]
    int32_t      b_wid;              // Row-sharded [96, 7168]
    int32_t      g_wid;              // Row-sharded [12288, 7168]
    int32_t      o_wid;              // Col-sharded [7168, 12288]
    float        gate_lower_bound;   // Kimi-K3.1: -5.0f
    const float* res_norm_w;         // [7168] self_attention_res_norm.weight
    const float* res_proj_w;         // [7168] self_attention_res_proj.weight
    const float* input_norm_w;       // [7168] input_layernorm.weight
    const float* q_conv_w;           // [12288, 4] (各 GPU へ 1/N スライス自動配分)
    const float* k_conv_w;           // [12288, 4]
    const float* v_conv_w;           // [12288, 4]
    const float* o_norm_w;           // [128] (全 GPU 複製)
    const float* dt_bias;            // [12288] (1/N スライス自動配分)
    const float* a_log;              // [96] (1/N スライス自動配分 -> expf 事前計算)
};

// DSA 1 層登録記述子 (`96 heads = n_gpus * (96 / n_gpus)`, Indexer は GPU 0 任意有効)
struct KimiTp8DsaLayerDesc {
    int32_t      layer_idx;
    int32_t      qa_wid;             // Replicated [1536, 7168]
    int32_t      qb_wid;             // Row-sharded [18432, 1536]
    int32_t      kva_wid;            // Replicated [576, 7168]
    int32_t      kvb_wid;            // KvbHeads-sharded BF16 [24576, 512]
    int32_t      g_wid;              // Row-sharded [12288, 7168]
    int32_t      o_wid;              // Col-sharded [7168, 12288]
    int32_t      enable_indexer;     // 1: GPU 0 で Lightning Indexer 実行 (L83/L87/L91/L92), 0: 省略
    int32_t      wqb_wid;            // Gpu0Only [4096, 1536] (enable_indexer!=0 時)
    int32_t      wk_wid;             // Gpu0Only [128, 7168]  (enable_indexer!=0 時)
    int32_t      wp_wid;             // Gpu0Only [32, 7168]   (enable_indexer!=0 時)
    const float* res_norm_w;         // [7168] self_attention_res_norm.weight
    const float* res_proj_w;         // [7168] self_attention_res_proj.weight
    const float* input_norm_w;       // [7168] input_layernorm.weight
    const float* qa_norm_w;          // [1536] q_a_layernorm.weight
    const float* kva_norm_w;         // [512]  kv_a_layernorm.weight
    const float* ik_norm_w;          // [128]  indexer.k_norm.weight (enable_indexer!=0 時)
    const float* ik_norm_b;          // [128]  indexer.k_norm.bias   (enable_indexer!=0 時)
};

// Layer 0 Dense SiTU-GLU MLP 登録記述子
struct KimiTp8DenseMlpDesc {
    int32_t      layer_idx;          // 通常 0
    int32_t      gate_wid;           // Row-sharded [inter, 7168]
    int32_t      up_wid;             // Row-sharded [inter, 7168]
    int32_t      down_wid;           // Col-sharded [7168, inter]
    const float* res_norm_w;         // [7168] mlp_res_norm.weight
    const float* res_proj_w;         // [7168] mlp_res_proj.weight
    const float* post_norm_w;        // [7168] post_attention_layernorm.weight
};

// MoE 92 層 Spine (Pre-MoE + 1/8 Shared Expert + Post-MoE) 登録記述子
struct KimiTp8MoeSpineLayerDesc {
    int32_t      layer_idx;          // 1..92
    int32_t      gate_wid;           // Row-sharded [n_experts, 7168] (Kimi-K3.1: 896 -> 112/GPU)
    int32_t      routed_down_wid;    // Row-sharded [latent_dim, 7168] (Kimi-K3.1: 3584 -> 448/GPU)
    int32_t      routed_up_wid;      // Col-sharded [7168, latent_dim] (Kimi-K3.1: 3584 -> 448/GPU)
    int32_t      shared_gate_wid;    // Row-sharded [sh_inter, 7168] (Kimi-K3.1: 6144 -> 768/GPU)
    int32_t      shared_up_wid;      // Row-sharded [sh_inter, 7168]
    int32_t      shared_down_wid;    // Col-sharded [7168, sh_inter]
    const float* res_norm_w;         // [7168] mlp_res_norm.weight
    const float* res_proj_w;         // [7168] mlp_res_proj.weight
    const float* post_norm_w;        // [7168] post_attention_layernorm.weight
    const float* routed_norm_w;      // [latent_dim] routed_expert_norm.weight (ホスト保持 -> 軽量 1/8 H2D)
};

// VRAM テレメトリ構造体
struct KimiTp8VramStats {
    int32_t n_gpus;
    int32_t p2p_pairs_enabled;
    int32_t gpu_indices[kTp8MaxGpus];
    int64_t weight_bytes[kTp8MaxGpus];
    int64_t free_bytes[kTp8MaxGpus];
    int64_t total_bytes[kTp8MaxGpus];
};

// ---- ライフサイクル・情報取得 ----
void*   kimi_tp8_create(const int32_t* gpu_indices, int32_t n_gpus, int32_t max_ctx_len, int32_t min_free_mib);
void    kimi_tp8_destroy(void* handle);
int32_t kimi_tp8_get_n_gpus(void* handle);
int32_t kimi_tp8_get_vram_stats(void* handle, KimiTp8VramStats* out_stats);
int32_t kimi_tp8_sync_all(void* handle);
int32_t kimi_tp8_set_allreduce_mode(void* handle, int32_t mode);
int32_t kimi_tp8_get_allreduce_mode(void* handle);

// ---- 重み・層パラメータ登録 ----
int32_t kimi_tp8_register_weight(void* handle, const KimiTp8WeightDesc* desc);
int32_t kimi_tp8_register_kda_layer(void* handle, const KimiTp8KdaLayerDesc* desc);
int32_t kimi_tp8_register_dsa_layer(void* handle, const KimiTp8DsaLayerDesc* desc);
int32_t kimi_tp8_register_dense_mlp_layer(void* handle, const KimiTp8DenseMlpDesc* desc);
int32_t kimi_tp8_register_moe_spine_layer(void* handle, const KimiTp8MoeSpineLayerDesc* desc);
int32_t kimi_tp8_register_output_head_norms(
    void* handle,
    const float* output_res_norm_w,
    const float* output_res_proj_w,
    const float* final_norm_w);

// ---- GPU 常駐 93 層ステップ実行 (層間ホスト往復ゼロ!) ----
int32_t kimi_tp8_begin_step(void* handle, const float* h_embed_host, int32_t n_tok, int32_t anchor_token_id);
int32_t kimi_tp8_record_aux_hidden_slot(void* handle, int32_t aux_slot);
int32_t kimi_tp8_kda_layer_step(void* handle, int32_t layer_idx, int32_t save_snapshot);
int32_t kimi_tp8_kda_layer_tree_step(void* handle, int32_t layer_idx, const KisnTreeVerifyPlan* plan);
int32_t kimi_tp8_dsa_layer_step(void* handle, int32_t layer_idx, int32_t is_export_layer, int32_t anchor_token_id);
int32_t kimi_tp8_dsa_layer_tree_step(
    void* handle,
    int32_t layer_idx,
    const KisnTreeVerifyPlan* plan,
    int32_t is_export_layer);
int32_t kimi_tp8_dense_mlp_step(void* handle, int32_t layer_idx);
int32_t kimi_tp8_moe_pre_step(
    void* handle,
    int32_t layer_idx,
    float* out_r_logits_host,
    float* out_x_lat_host,
    int32_t launch_shared_async);
int32_t kimi_tp8_moe_post_step(
    void* handle,
    int32_t layer_idx,
    const float* y_lat_host,
    int32_t add_cached_shared);
int32_t kimi_tp8_finalize_hidden(void* handle, float* out_h_normed_host, int32_t last_token_only);

// ---- 増分キャッシュ管理・ロールバック・ツリーコミット・DSpark エクスポート ----
int32_t kimi_tp8_reset_cache(void* handle);
int32_t kimi_tp8_rollback(void* handle, int32_t target_ctx_len, int32_t new_anchor_token_id);
int32_t kimi_tp8_commit_tree_path(
    void* handle,
    const KisnTreeCommitPlan* commit_plan,
    int32_t new_anchor_token_id);
int32_t kimi_tp8_get_dspark_export_view(void* handle, KisnDsparkTargetExportView* out_view);
int32_t kimi_tp8_copy_aux_hidden_host(void* handle, int32_t token_index, float* out_aux_5x7168);

// ---- Gate-1 診断・単体 AllReduce 検証用ヘルパ ----
int32_t kimi_tp8_read_h_host(void* handle, int32_t rank, float* out_h_host);
int32_t kimi_tp8_read_prefix_sum_host(void* handle, int32_t rank, float* out_prefix_host);
int32_t kimi_tp8_allreduce_f32_test(
    void* handle,
    const float* const* partial_host_per_rank,
    float* const* out_host_per_rank,
    int32_t n_tok);
int32_t kimi_tp8_allreduce_bench_us(
    void* handle,
    int32_t n_tok,
    int32_t warmup_iters,
    int32_t timed_iters,
    double* out_mean_us);


// ---- Zero-Param Tail Tier-0 Drop Probe C ABI (オプトイン、既定 OFF) ----
// 非破壊プローブ不変条件:
//   - `kimi_tp8_save_tail_probe_state` は Pass-1 の指定層直前 (例: L70) の
//     AttnRes 状態 (`d_h`, `d_prefix_sum`, `d_resi_stack`, `resi_stack_len`) を
//     各 Spine GPU 上の遅延確保バッファへ退避する。
//   - `kimi_tp8_set_probe_readonly(handle, 1)` 有効中は KDA/DSA の確定キャッシュ・
//     投機ツリー履歴・コンテキスト長・世代番号を 1 バイトも破壊しない。
int32_t kimi_tp8_save_tail_probe_state(void* handle);
int32_t kimi_tp8_restore_tail_probe_state(void* handle);
int32_t kimi_tp8_set_probe_readonly(void* handle, int32_t enable);

#ifdef __cplusplus
}  // extern "C"
#endif
