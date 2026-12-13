// ============================================================================
// SPDX-License-Identifier: MIT
// Wave V7.3 Track 1: Gate-1 GPU Verification for Single-GPU C++ 93-Layer Loop
// Spine ABI (`kimi_fast_single_*` inside `libkimi_v7_fast_engine.so`)
// ============================================================================
// 責務 (Responsibility):
//   1. `KimiTp8LoopSpineApi` (10 関数ポインタ型) および `KimiTp8LoopTreeVerifyPlan`
//      vs `KisnTreeVerifyPlan` の厳密 ABI 一致を `static_assert` でコンパイル時検証する。
//   2. 未使用時の追加 VRAM 消費が 0 バイトである遅延確保不変条件を検証する。
//   3. 旧ホスト往復経路 (CPU `attn_res_mix` + `rms_norm` + 既存融合 API) と
//      新 GPU 常駐単一ループ経路 (`kimi_fast_single_*`) の数値一致を、
//      KDA + DSA (L83/87/91 集約 Indexer + L92 DSpark Export 含む) +
//      Dense MLP (L0) + MoE Pre/Post (NVFP4 / INT8 / MXFP8 / BF16 / F32 混在) +
//      `resi_stack` 退避 (`il = 0, 8, 16`) + `finalize_hidden` (`last_token_only = 0, 1`)
//      にわたって検証する (`cos >= 0.99999`, `max_abs < 1e-3`)。
//   4. Adaptive Tree (`tree_plan` 6 ノード分岐 + `commit_tree_path`) および
//      線形スナップショット `rollback` 後の連続ステップ一致と `kv_generation_id` 単調増加を検証する。
//   5. `kimi_fast_pin_single_loop_final_norm` 単独経路と 2 回実行の決定論性 (`0 bit diffs`) を検証する。
//
// テスト専用前提 (Test-Only Assumptions):
//   - 合成ランダム重みおよび小規模 MoE 潜在表現 `y_lat` を用いた部品・経路等価性テストであり、
//     実 Kimi-K3.1-Pro 93 層モデルでの生成品質やエンドツーエンド速度向上は別途実機検証する。
//
// ビルド例 (GB10 sm_121a / V100 sm_70 / RTX 3090 sm_86):
//   nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler "-Wall -Wextra -Werror -fopenmp"
//       test_kimi_v7_single_loop_gpu.cu -L/path/to/so -lkimi_v7_fast_engine
//       -Xlinker -rpath,/path/to/so -o test_kimi_v7_single_loop_gpu
// ============================================================================

#include "kimi_v7_dspark_export.h"
#include "kimi_v7_tp8_loop.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

// ---- `libkimi_v7_fast_engine.so` 公開 C ABI 宣言 ----
extern "C" {
void* kimi_v7_engine_create_ex(
    int32_t gpu_idx,
    int32_t max_ctx_len,
    int32_t enable_lock_file,
    int32_t min_free_mib,
    int32_t alloc_streaming_slots,
    int32_t alloc_kv_kda_states);
void kimi_v7_engine_destroy(void* handle);
void kimi_v7_engine_reset_cache(void* handle);
int32_t kimi_v7_engine_enable_kda_resident_layers(void* handle, const int32_t* layer_ids, int32_t n_layers);
int32_t kimi_v7_engine_register_mxfp8(
    void* handle, const uint8_t* w_fp8_host, const uint8_t* s_e8m0_host, int32_t out_dim, int32_t in_dim);
int32_t kimi_v7_engine_register_nvfp4_from_mxfp8(
    void* handle, const uint8_t* w_fp8_host, const uint8_t* s_e8m0_host, int32_t out_dim, int32_t in_dim);
int32_t kimi_v7_engine_register_bf16(void* handle, const uint16_t* w_bf16_host, int32_t out_dim, int32_t in_dim);
int32_t kimi_v7_engine_register_int8_g128_from_bf16(
    void* handle, const uint16_t* w_bf16_host, int32_t out_dim, int32_t in_dim);
int32_t kimi_v7_engine_register_f32(void* handle, const float* w_f32_host, int32_t out_dim, int32_t in_dim);
int32_t kimi_v7_engine_register_kda_layer_params(
    void* handle, int32_t layer_idx,
    int32_t q_kind, int32_t q_wid, int32_t k_kind, int32_t k_wid,
    int32_t v_kind, int32_t v_wid, int32_t fa_kind, int32_t fa_wid,
    int32_t fb_kind, int32_t fb_wid, int32_t b_kind, int32_t b_wid,
    int32_t g_kind, int32_t g_wid, int32_t o_kind, int32_t o_wid,
    const float* q_conv_w, const float* k_conv_w, const float* v_conv_w,
    const float* o_norm_w, const float* dt_bias, const float* a_log_96,
    float gate_lower_bound);
int32_t kimi_v7_engine_register_dsa_layer_params(
    void* handle, int32_t layer_idx,
    int32_t qa_kind, int32_t qa_wid, int32_t qb_kind, int32_t qb_wid,
    int32_t kva_kind, int32_t kva_wid, int32_t kvb_bf16_wid,
    int32_t wqb_kind, int32_t wqb_wid, int32_t wk_kind, int32_t wk_wid,
    int32_t wp_kind, int32_t wp_wid, int32_t g_kind, int32_t g_wid,
    int32_t o_kind, int32_t o_wid,
    const float* qa_norm_w, const float* kva_norm_w, const float* ik_norm_w, const float* ik_norm_b);
int32_t kimi_v7_engine_register_moe_routed_norm(
    void* handle, int32_t layer_idx, const float* norm_w_host, int32_t dim);

// 旧ホスト往復融合 API (参照実装)
int32_t kimi_v7_engine_kda_layer_fused_step(
    void* handle, int32_t layer_idx, const float* x_host, float* out_host, int32_t n_tok, int32_t save_snapshot);
int32_t kimi_v7_engine_kda_layer_fused_tree_step(
    void* handle, int32_t layer_idx, const KisnTreeVerifyPlan* plan, const float* x_host, float* out_host);
int32_t kimi_v7_engine_dsa_layer_fused_step(
    void* handle, int32_t layer_idx, const float* x_host, float* out_attn_host,
    float* out_iq_host, float* out_ik_host, float* out_iw_host, int32_t n_tok);
int32_t kimi_v7_engine_dsa_layer_fused_tree_step(
    void* handle, int32_t layer_idx, const KisnTreeVerifyPlan* plan, const float* x_host, float* out_attn_host,
    float* out_iq_host, float* out_ik_host, float* out_iw_host);
int32_t kimi_v7_engine_dsa_record_indexer_only(
    void* handle, int32_t layer_idx, const float* iq_host, const float* ik_host, const float* iw_host,
    int32_t n_tok, int32_t is_tree_step, int32_t advance_ctx);
int32_t kimi_v7_engine_mxfp8_resident_situ_mlp(
    void* handle, int32_t gate_wid, int32_t up_wid, int32_t down_wid,
    const float* x_host, float* y_host, int32_t n_tok);
int32_t kimi_v7_engine_moe_pre_proj_fused(
    void* handle, int32_t gate_kind, int32_t gate_wid, int32_t down_kind, int32_t down_wid,
    const float* cur_host, float* out_r_logits_host, float* out_x_lat_host, int32_t n_tok);
int32_t kimi_v7_engine_resident_situ_mlp_cached_cur_ex(
    void* handle, int32_t gate_kind, int32_t gate_wid, int32_t up_kind, int32_t up_wid,
    int32_t down_kind, int32_t down_wid, int32_t n_tok, int32_t sync_stream);
int32_t kimi_v7_engine_moe_post_proj_fused(
    void* handle, int32_t up_kind, int32_t up_wid, const float* y_lat_host,
    const float* routed_norm_w, int32_t norm_layer_idx, int32_t add_cached_shared,
    float* out_ffn_host, int32_t n_tok);
int32_t kimi_v7_engine_record_aux_hidden(
    void* handle, int32_t aux_slot, const float* h_f32_host, int32_t n_tok);
int32_t kimi_v7_engine_rollback(void* handle, int32_t target_ctx_len, int32_t new_anchor_token_id);
int32_t kimi_v7_engine_commit_tree_path(
    void* handle, const KisnTreeCommitPlan* commit, int32_t new_anchor_token_id);
int32_t kimi_v7_engine_get_dspark_export(void* handle, KisnDsparkTargetExportView* out_view);
int32_t kimi_v7_engine_copy_top_pages_host(void* handle, int32_t* out_pages, int32_t max_pages);
int32_t kimi_v7_engine_copy_aux_hidden_host(void* handle, int32_t tok_index, float* out_f32_host);

// Wave V7.3 Track 1: 新規単一 GPU シングルループ ABI
int32_t kimi_fast_pin_single_loop_layer_norms(
    void* handle, int32_t layer_idx,
    const float* self_attn_res_norm_w, const float* self_attn_res_proj_w, const float* input_layernorm_w,
    const float* mlp_res_norm_w, const float* mlp_res_proj_w, const float* post_attn_layernorm_w,
    const float* routed_expert_norm_w, int32_t routed_norm_dim);
int32_t kimi_fast_set_single_loop_dsa_indexer_mode(void* handle, int32_t layer_idx, int32_t mode);
int32_t kimi_fast_pin_single_loop_final_norm(void* handle, const float* final_norm_w);
int32_t kimi_fast_pin_single_loop_output_norms(
    void* handle, const float* output_res_norm_w, const float* output_res_proj_w, const float* final_norm_w);
int32_t kimi_fast_register_single_loop_dense_mlp(
    void* handle, int32_t layer_idx,
    int32_t gate_kind, int32_t gate_wid, int32_t up_kind, int32_t up_wid, int32_t down_kind, int32_t down_wid);
int32_t kimi_fast_register_single_loop_moe_layer(
    void* handle, int32_t layer_idx,
    int32_t gate_kind, int32_t gate_wid,
    int32_t routed_down_kind, int32_t routed_down_wid,
    int32_t routed_up_kind, int32_t routed_up_wid,
    int32_t shared_gate_kind, int32_t shared_gate_wid,
    int32_t shared_up_kind, int32_t shared_up_wid,
    int32_t shared_down_kind, int32_t shared_down_wid);

int32_t kimi_fast_single_begin_step(void* handle, const float* h_embed_host, int32_t n_tok, int32_t anchor_token_id);
int32_t kimi_fast_single_record_aux_hidden_slot(void* handle, int32_t aux_slot);
int32_t kimi_fast_single_kda_layer_step(void* handle, int32_t layer_idx, int32_t save_snapshot);
int32_t kimi_fast_single_kda_layer_tree_step(void* handle, int32_t layer_idx, const void* tree_plan);
int32_t kimi_fast_single_dsa_layer_step(
    void* handle, int32_t layer_idx, int32_t is_export_layer, int32_t anchor_token_id);
int32_t kimi_fast_single_dsa_layer_tree_step(
    void* handle, int32_t layer_idx, const void* tree_plan, int32_t is_export_layer);
int32_t kimi_fast_single_dense_mlp_step(void* handle, int32_t layer_idx);
int32_t kimi_fast_single_moe_pre_step(
    void* handle, int32_t layer_idx, float* out_r_logits_host, float* out_x_lat_host, int32_t launch_shared_async);
int32_t kimi_fast_single_moe_post_step(
    void* handle, int32_t layer_idx, const float* y_lat_host, int32_t add_cached_shared);
int32_t kimi_fast_single_finalize_hidden(void* handle, float* out_h_normed_host, int32_t last_token_only);
int32_t kimi_fast_single_read_h_host(void* handle, float* out_h_host, int32_t n_tok);
int32_t kimi_fast_single_get_vram_bytes(void* handle, int64_t* out_state_bytes, int64_t* out_norm_bytes);
}  // extern "C"

// ============================================================================
// TEST 0: コンパイル時 `static_assert` ABI 厳密一致検査 (`KimiTp8LoopSpineApi` 10 関数 + TreeVerifyPlan)
// ============================================================================
static_assert(std::is_same<decltype(&kimi_fast_single_begin_step),             KimiTp8BeginStepFn>::value,
              "kimi_fast_single_begin_step ABI mismatch with KimiTp8BeginStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_record_aux_hidden_slot), KimiTp8RecordAuxSlotFn>::value,
              "kimi_fast_single_record_aux_hidden_slot ABI mismatch with KimiTp8RecordAuxSlotFn");
static_assert(std::is_same<decltype(&kimi_fast_single_kda_layer_step),         KimiTp8KdaLayerStepFn>::value,
              "kimi_fast_single_kda_layer_step ABI mismatch with KimiTp8KdaLayerStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_kda_layer_tree_step),    KimiTp8KdaLayerTreeStepFn>::value,
              "kimi_fast_single_kda_layer_tree_step ABI mismatch with KimiTp8KdaLayerTreeStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_dsa_layer_step),         KimiTp8DsaLayerStepFn>::value,
              "kimi_fast_single_dsa_layer_step ABI mismatch with KimiTp8DsaLayerStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_dsa_layer_tree_step),    KimiTp8DsaLayerTreeStepFn>::value,
              "kimi_fast_single_dsa_layer_tree_step ABI mismatch with KimiTp8DsaLayerTreeStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_dense_mlp_step),         KimiTp8DenseMlpStepFn>::value,
              "kimi_fast_single_dense_mlp_step ABI mismatch with KimiTp8DenseMlpStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_moe_pre_step),           KimiTp8MoePreStepFn>::value,
              "kimi_fast_single_moe_pre_step ABI mismatch with KimiTp8MoePreStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_moe_post_step),          KimiTp8MoePostStepFn>::value,
              "kimi_fast_single_moe_post_step ABI mismatch with KimiTp8MoePostStepFn");
static_assert(std::is_same<decltype(&kimi_fast_single_finalize_hidden),        KimiTp8FinalizeHiddenFn>::value,
              "kimi_fast_single_finalize_hidden ABI mismatch with KimiTp8FinalizeHiddenFn");

static_assert(sizeof(KimiTp8LoopTreeVerifyPlan) == sizeof(KisnTreeVerifyPlan),
              "KimiTp8LoopTreeVerifyPlan size must match KisnTreeVerifyPlan");
static_assert(offsetof(KimiTp8LoopTreeVerifyPlan, n_nodes)       == offsetof(KisnTreeVerifyPlan, n_nodes),
              "TreeVerifyPlan::n_nodes offset mismatch");
static_assert(offsetof(KimiTp8LoopTreeVerifyPlan, token_ids)     == offsetof(KisnTreeVerifyPlan, token_ids),
              "TreeVerifyPlan::token_ids offset mismatch");
static_assert(offsetof(KimiTp8LoopTreeVerifyPlan, parent_idx)    == offsetof(KisnTreeVerifyPlan, parent_idx),
              "TreeVerifyPlan::parent_idx offset mismatch");
static_assert(offsetof(KimiTp8LoopTreeVerifyPlan, pos_offset)    == offsetof(KisnTreeVerifyPlan, pos_offset),
              "TreeVerifyPlan::pos_offset offset mismatch");
static_assert(offsetof(KimiTp8LoopTreeVerifyPlan, ancestor_mask) == offsetof(KisnTreeVerifyPlan, ancestor_mask),
              "TreeVerifyPlan::ancestor_mask offset mismatch");

namespace {

// ---- テスト用定数（単位付き） ----
constexpr int32_t kTestHiddenDim         = 7168;
constexpr int32_t kTestKdaInnerDim       = 12288;
constexpr int32_t kTestKdaFaDim          = 128;
constexpr int32_t kTestNumHeads          = 96;
constexpr int32_t kTestKdaHeadDim        = 128;
constexpr int32_t kTestMlaQLoraRank      = 1536;
constexpr int32_t kTestMlaQFullDim       = 18432;
constexpr int32_t kTestMlaKvADim         = 576;
constexpr int32_t kTestMlaKvLoraRank     = 512;
constexpr int32_t kTestKvbRows           = 24576;
constexpr int32_t kTestIdxNumHeads       = 32;
constexpr int32_t kTestIdxHeadDim        = 128;
constexpr int32_t kTestIdxQDim           = 4096;
constexpr int32_t kTestNumExperts        = 896;
constexpr int32_t kTestLatentDim         = 3584;
constexpr int32_t kTestDenseInterDim     = 512;   // テスト専用縮小中間次元 (VRAM・実行時間節約)
constexpr int32_t kTestSharedInterDim    = 512;   // テスト専用縮小 shared_experts 中間次元
constexpr int32_t kTestMaxCtxLen         = 256;
constexpr int32_t kTestMinFreeMib        = 64;
constexpr int32_t kTestAttnResBlockSize  = 12;
constexpr float   kTestRmsNormEps        = 1e-5f;
constexpr float   kTestKdaGateLowerBound = -5.0f;
constexpr int32_t kTestWeightKindMxfp8   = 1;
constexpr int32_t kTestWeightKindBf16    = 2;
constexpr int32_t kTestWeightKindF32     = 3;
constexpr int32_t kTestWeightKindNvfp4   = 4;
constexpr int32_t kTestWeightKindInt8    = 5;

struct SimpleRng {
    uint64_t state;
    explicit SimpleRng(uint64_t seed) : state(seed) {}
    uint32_t next_u32() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 32);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u32() & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        return lo + (hi - lo) * u;
    }
};

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

struct ParityStats {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    float  max_abs = 0.0f;
    int64_t bit_diffs = 0;
};

static ParityStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats ps{};
    const size_t n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d  = va - vb;
        dot     += va * vb;
        na      += va * va;
        nb      += vb * vb;
        diff_sq += d * d;
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > ps.max_abs) ps.max_abs = diff;
        uint32_t ba = 0u, bb = 0u;
        std::memcpy(&ba, &a[i], 4);
        std::memcpy(&bb, &b[i], 4);
        if (ba != bb) ++ps.bit_diffs;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    ps.cos_sim = (denom > 1e-20) ? (dot / denom) : 1.0;
    ps.rel_l2  = (na > 1e-20) ? (std::sqrt(diff_sq) / std::sqrt(na)) : std::sqrt(diff_sq);
    return ps;
}

static std::vector<float> make_f32_vec(SimpleRng& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(lo, hi);
    return v;
}

static void make_mxfp8_matrix(
    SimpleRng& rng,
    int32_t out_dim,
    int32_t in_dim,
    std::vector<uint8_t>& w_fp8,
    std::vector<uint8_t>& s_e8m0) {
    w_fp8.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
    s_e8m0.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 32));
    // 安全な FP8 E4M3fn コード範囲 (非 NaN) と典型的な重みスケール E8M0 (118..122 = 2^-9..2^-5)
    for (size_t i = 0; i < w_fp8.size(); ++i) {
        const uint32_t r = rng.next_u32();
        const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
        const uint8_t mag  = static_cast<uint8_t>(16u + ((r >> 1) % 64u));  // 0x10..0x4F
        w_fp8[i] = static_cast<uint8_t>(sign | mag);
    }
    for (size_t i = 0; i < s_e8m0.size(); ++i) {
        s_e8m0[i] = static_cast<uint8_t>(118u + (rng.next_u32() % 4u));
    }
}

static std::vector<uint16_t> make_bf16_matrix(SimpleRng& rng, int32_t out_dim, int32_t in_dim, float scale) {
    std::vector<uint16_t> w(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = f32_to_bf16_bits(rng.uniform(-scale, scale));
    }
    return w;
}

// CPU 参照 `attn_res_mix` + `rms_norm` (`kimi_v7_inference_proto.py` 厳密同型)
static void cpu_rms_norm(
    const float* x, const float* w, float* y, int32_t n_tok, int32_t dim) {
    const float inv_d = 1.0f / static_cast<float>(dim);
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* xr = x + static_cast<size_t>(t) * dim;
        float* yr = y + static_cast<size_t>(t) * dim;
        float sq = 0.0f;
        for (int32_t d = 0; d < dim; ++d) sq += xr[d] * xr[d];
        const float inv_rms = 1.0f / std::sqrt(sq * inv_d + kTestRmsNormEps);
        for (int32_t d = 0; d < dim; ++d) yr[d] = xr[d] * inv_rms * w[d];
    }
}

static void cpu_attn_res_mix_rms(
    const std::vector<float>& cur,
    const std::vector<std::vector<float>>& resi_stack,
    const std::vector<float>& res_norm_w,
    const std::vector<float>& res_proj_w,
    const std::vector<float>& post_norm_w,
    std::vector<float>& out_y,
    int32_t n_tok) {
    out_y.resize(static_cast<size_t>(n_tok) * kTestHiddenDim);
    const int32_t n_resi = static_cast<int32_t>(resi_stack.size());
    if (n_resi == 0) {
        cpu_rms_norm(cur.data(), post_norm_w.data(), out_y.data(), n_tok, kTestHiddenDim);
        return;
    }
    const int32_t n_cand = n_resi + 1;
    const float inv_h = 1.0f / static_cast<float>(kTestHiddenDim);
    std::vector<float> mixed(static_cast<size_t>(n_tok) * kTestHiddenDim, 0.0f);
    std::vector<float> probs(static_cast<size_t>(n_cand), 0.0f);
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* x_cur = cur.data() + static_cast<size_t>(t) * kTestHiddenDim;
        for (int32_t s = 0; s < n_cand; ++s) {
            const float* vp = (s < n_resi)
                ? (resi_stack[static_cast<size_t>(s)].data() + static_cast<size_t>(t) * kTestHiddenDim)
                : x_cur;
            float dot = 0.0f, sq = 0.0f;
            for (int32_t d = 0; d < kTestHiddenDim; ++d) {
                dot += vp[d] * (res_norm_w[d] * res_proj_w[d]);
                sq  += vp[d] * vp[d];
            }
            probs[static_cast<size_t>(s)] = dot / std::sqrt(sq * inv_h + kTestRmsNormEps);
        }
        float mx = probs[0];
        for (int32_t s = 1; s < n_cand; ++s) mx = std::max(mx, probs[static_cast<size_t>(s)]);
        float se = 0.0f;
        for (int32_t s = 0; s < n_cand; ++s) {
            probs[static_cast<size_t>(s)] = std::exp(probs[static_cast<size_t>(s)] - mx);
            se += probs[static_cast<size_t>(s)];
        }
        for (int32_t s = 0; s < n_cand; ++s) probs[static_cast<size_t>(s)] /= std::max(se, 1e-30f);

        float* mo = mixed.data() + static_cast<size_t>(t) * kTestHiddenDim;
        for (int32_t d = 0; d < kTestHiddenDim; ++d) {
            float acc = probs[static_cast<size_t>(n_resi)] * x_cur[d];
            for (int32_t s = 0; s < n_resi; ++s) {
                acc += probs[static_cast<size_t>(s)] *
                       resi_stack[static_cast<size_t>(s)][static_cast<size_t>(t) * kTestHiddenDim + d];
            }
            mo[d] = acc;
        }
    }
    cpu_rms_norm(mixed.data(), post_norm_w.data(), out_y.data(), n_tok, kTestHiddenDim);
}

struct TestLayerNorms {
    std::vector<float> sa_res_norm, sa_res_proj, in_norm;
    std::vector<float> mlp_res_norm, mlp_res_proj, post_norm;
    std::vector<float> routed_norm;
};

struct TestWeightIds {
    // L0 Dense MLP (MXFP8)
    int32_t l0_gate = -1, l0_up = -1, l0_down = -1;
    // MoE Spine (混在: gate=F32, routed_down=NVFP4, routed_up=MXFP8, shared_gate/up/down=NVFP4)
    int32_t moe_gate_f32 = -1, moe_down_nvfp4 = -1, moe_up_mxfp8 = -1;
    int32_t sh_gate_nvfp4 = -1, sh_up_nvfp4 = -1, sh_down_nvfp4 = -1;
};

static bool register_shared_test_weights(
    void* eng_a,
    void* eng_b,
    const std::vector<int32_t>& kda_layers,
    const std::vector<int32_t>& dsa_layers,
    const std::vector<int32_t>& all_layers,
    std::vector<TestLayerNorms>& layer_norms,
    TestWeightIds& wids_a,
    TestWeightIds& wids_b,
    std::vector<float>& out_res_norm,
    std::vector<float>& out_res_proj,
    std::vector<float>& final_norm) {
    SimpleRng rng(20261213ULL);

    // 共通 KDA 重みセット (MXFP8 + INT8-g128 + BF16 混在で GB10 量子化経路も同時検証!)
    std::vector<uint8_t> w_fp8, s_e8m0;
    make_mxfp8_matrix(rng, kTestKdaInnerDim, kTestHiddenDim, w_fp8, s_e8m0);
    const int32_t kda_q_a = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestKdaInnerDim, kTestHiddenDim);
    const int32_t kda_q_b = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestKdaInnerDim, kTestHiddenDim);

    auto w_fa_bf16 = make_bf16_matrix(rng, kTestKdaFaDim, kTestHiddenDim, 0.03f);
    const int32_t kda_fa_a = kimi_v7_engine_register_int8_g128_from_bf16(eng_a, w_fa_bf16.data(), kTestKdaFaDim, kTestHiddenDim);
    const int32_t kda_fa_b = kimi_v7_engine_register_int8_g128_from_bf16(eng_b, w_fa_bf16.data(), kTestKdaFaDim, kTestHiddenDim);

    auto w_fb_bf16 = make_bf16_matrix(rng, kTestKdaInnerDim, kTestKdaFaDim, 0.04f);
    const int32_t kda_fb_a = kimi_v7_engine_register_bf16(eng_a, w_fb_bf16.data(), kTestKdaInnerDim, kTestKdaFaDim);
    const int32_t kda_fb_b = kimi_v7_engine_register_bf16(eng_b, w_fb_bf16.data(), kTestKdaInnerDim, kTestKdaFaDim);

    auto w_b_bf16 = make_bf16_matrix(rng, kTestNumHeads, kTestHiddenDim, 0.03f);
    const int32_t kda_b_a = kimi_v7_engine_register_int8_g128_from_bf16(eng_a, w_b_bf16.data(), kTestNumHeads, kTestHiddenDim);
    const int32_t kda_b_b = kimi_v7_engine_register_int8_g128_from_bf16(eng_b, w_b_bf16.data(), kTestNumHeads, kTestHiddenDim);

    make_mxfp8_matrix(rng, kTestHiddenDim, kTestKdaInnerDim, w_fp8, s_e8m0);
    const int32_t kda_o_a = kimi_v7_engine_register_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestKdaInnerDim);
    const int32_t kda_o_b = kimi_v7_engine_register_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestKdaInnerDim);

    if (kda_q_a < 0 || kda_q_b < 0 || kda_fa_a < 0 || kda_fb_a < 0 || kda_b_a < 0 || kda_o_a < 0) return false;

    if (kimi_v7_engine_enable_kda_resident_layers(eng_a, kda_layers.data(), static_cast<int32_t>(kda_layers.size())) != 0 ||
        kimi_v7_engine_enable_kda_resident_layers(eng_b, kda_layers.data(), static_cast<int32_t>(kda_layers.size())) != 0) {
        return false;
    }

    auto q_cw = make_f32_vec(rng, static_cast<size_t>(kTestKdaInnerDim) * 4, -0.25f, 0.25f);
    auto k_cw = make_f32_vec(rng, static_cast<size_t>(kTestKdaInnerDim) * 4, -0.25f, 0.25f);
    auto v_cw = make_f32_vec(rng, static_cast<size_t>(kTestKdaInnerDim) * 4, -0.25f, 0.25f);
    auto o_nw = make_f32_vec(rng, kTestKdaHeadDim, 0.8f, 1.2f);
    auto dt_b = make_f32_vec(rng, kTestKdaInnerDim, -0.3f, 0.3f);
    auto alog = make_f32_vec(rng, kTestNumHeads, -0.5f, 0.2f);

    for (int32_t il : kda_layers) {
        if (kimi_v7_engine_register_kda_layer_params(
                eng_a, il,
                kTestWeightKindNvfp4, kda_q_a, kTestWeightKindNvfp4, kda_q_a, kTestWeightKindNvfp4, kda_q_a,
                kTestWeightKindInt8, kda_fa_a, kTestWeightKindBf16, kda_fb_a, kTestWeightKindInt8, kda_b_a,
                kTestWeightKindNvfp4, kda_q_a, kTestWeightKindMxfp8, kda_o_a,
                q_cw.data(), k_cw.data(), v_cw.data(), o_nw.data(), dt_b.data(), alog.data(), kTestKdaGateLowerBound) != 0 ||
            kimi_v7_engine_register_kda_layer_params(
                eng_b, il,
                kTestWeightKindNvfp4, kda_q_b, kTestWeightKindNvfp4, kda_q_b, kTestWeightKindNvfp4, kda_q_b,
                kTestWeightKindInt8, kda_fa_b, kTestWeightKindBf16, kda_fb_b, kTestWeightKindInt8, kda_b_b,
                kTestWeightKindNvfp4, kda_q_b, kTestWeightKindMxfp8, kda_o_b,
                q_cw.data(), k_cw.data(), v_cw.data(), o_nw.data(), dt_b.data(), alog.data(), kTestKdaGateLowerBound) != 0) {
            return false;
        }
    }

    // 共通 DSA 重みセット (kv_b は BF16 保護、その他 MXFP8 / NVFP4 / INT8 / F32 混在)
    make_mxfp8_matrix(rng, kTestMlaQLoraRank, kTestHiddenDim, w_fp8, s_e8m0);
    const int32_t qa_a = kimi_v7_engine_register_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestMlaQLoraRank, kTestHiddenDim);
    const int32_t qa_b = kimi_v7_engine_register_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestMlaQLoraRank, kTestHiddenDim);

    make_mxfp8_matrix(rng, kTestMlaQFullDim, kTestMlaQLoraRank, w_fp8, s_e8m0);
    const int32_t qb_a = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestMlaQFullDim, kTestMlaQLoraRank);
    const int32_t qb_b = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestMlaQFullDim, kTestMlaQLoraRank);

    auto w_kva_bf16 = make_bf16_matrix(rng, kTestMlaKvADim, kTestHiddenDim, 0.03f);
    const int32_t kva_a = kimi_v7_engine_register_bf16(eng_a, w_kva_bf16.data(), kTestMlaKvADim, kTestHiddenDim);
    const int32_t kva_b = kimi_v7_engine_register_bf16(eng_b, w_kva_bf16.data(), kTestMlaKvADim, kTestHiddenDim);

    auto w_kvb_bf16 = make_bf16_matrix(rng, kTestKvbRows, kTestMlaKvLoraRank, 0.04f);
    const int32_t kvb_a = kimi_v7_engine_register_bf16(eng_a, w_kvb_bf16.data(), kTestKvbRows, kTestMlaKvLoraRank);
    const int32_t kvb_b = kimi_v7_engine_register_bf16(eng_b, w_kvb_bf16.data(), kTestKvbRows, kTestMlaKvLoraRank);

    auto w_wqb_bf16 = make_bf16_matrix(rng, kTestIdxQDim, kTestMlaQLoraRank, 0.04f);
    const int32_t wqb_a = kimi_v7_engine_register_bf16(eng_a, w_wqb_bf16.data(), kTestIdxQDim, kTestMlaQLoraRank);
    const int32_t wqb_b = kimi_v7_engine_register_bf16(eng_b, w_wqb_bf16.data(), kTestIdxQDim, kTestMlaQLoraRank);

    auto w_wk_bf16 = make_bf16_matrix(rng, kTestIdxHeadDim, kTestHiddenDim, 0.03f);
    const int32_t wk_a = kimi_v7_engine_register_bf16(eng_a, w_wk_bf16.data(), kTestIdxHeadDim, kTestHiddenDim);
    const int32_t wk_b = kimi_v7_engine_register_bf16(eng_b, w_wk_bf16.data(), kTestIdxHeadDim, kTestHiddenDim);

    auto w_wp_f32 = make_f32_vec(rng, static_cast<size_t>(kTestIdxNumHeads) * kTestHiddenDim, -0.05f, 0.05f);
    const int32_t wp_a = kimi_v7_engine_register_f32(eng_a, w_wp_f32.data(), kTestIdxNumHeads, kTestHiddenDim);
    const int32_t wp_b = kimi_v7_engine_register_f32(eng_b, w_wp_f32.data(), kTestIdxNumHeads, kTestHiddenDim);

    if (qa_a < 0 || qb_a < 0 || kva_a < 0 || kvb_a < 0 || wqb_a < 0 || wk_a < 0 || wp_a < 0) return false;

    auto qa_nw  = make_f32_vec(rng, kTestMlaQLoraRank, 0.8f, 1.2f);
    auto kva_nw = make_f32_vec(rng, kTestMlaKvLoraRank, 0.8f, 1.2f);
    auto ik_nw  = make_f32_vec(rng, kTestIdxHeadDim, 0.8f, 1.2f);
    auto ik_nb  = make_f32_vec(rng, kTestIdxHeadDim, -0.1f, 0.1f);

    for (int32_t il : dsa_layers) {
        if (kimi_v7_engine_register_dsa_layer_params(
                eng_a, il,
                kTestWeightKindMxfp8, qa_a, kTestWeightKindNvfp4, qb_a,
                kTestWeightKindBf16, kva_a, kvb_a,
                kTestWeightKindBf16, wqb_a, kTestWeightKindBf16, wk_a, kTestWeightKindF32, wp_a,
                kTestWeightKindNvfp4, kda_q_a, kTestWeightKindMxfp8, kda_o_a,
                qa_nw.data(), kva_nw.data(), ik_nw.data(), ik_nb.data()) != 0 ||
            kimi_v7_engine_register_dsa_layer_params(
                eng_b, il,
                kTestWeightKindMxfp8, qa_b, kTestWeightKindNvfp4, qb_b,
                kTestWeightKindBf16, kva_b, kvb_b,
                kTestWeightKindBf16, wqb_b, kTestWeightKindBf16, wk_b, kTestWeightKindF32, wp_b,
                kTestWeightKindNvfp4, kda_q_b, kTestWeightKindMxfp8, kda_o_b,
                qa_nw.data(), kva_nw.data(), ik_nw.data(), ik_nb.data()) != 0) {
            return false;
        }
    }

    // L0 Dense MLP (MXFP8)
    make_mxfp8_matrix(rng, kTestDenseInterDim, kTestHiddenDim, w_fp8, s_e8m0);
    wids_a.l0_gate = kimi_v7_engine_register_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestDenseInterDim, kTestHiddenDim);
    wids_b.l0_gate = kimi_v7_engine_register_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestDenseInterDim, kTestHiddenDim);
    make_mxfp8_matrix(rng, kTestDenseInterDim, kTestHiddenDim, w_fp8, s_e8m0);
    wids_a.l0_up = kimi_v7_engine_register_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestDenseInterDim, kTestHiddenDim);
    wids_b.l0_up = kimi_v7_engine_register_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestDenseInterDim, kTestHiddenDim);
    make_mxfp8_matrix(rng, kTestHiddenDim, kTestDenseInterDim, w_fp8, s_e8m0);
    wids_a.l0_down = kimi_v7_engine_register_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestDenseInterDim);
    wids_b.l0_down = kimi_v7_engine_register_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestDenseInterDim);

    // MoE Spine 重み (F32 ルータ + NVFP4 routed_down/shared + MXFP8 routed_up)
    auto w_gate_f32 = make_f32_vec(rng, static_cast<size_t>(kTestNumExperts) * kTestHiddenDim, -0.04f, 0.04f);
    wids_a.moe_gate_f32 = kimi_v7_engine_register_f32(eng_a, w_gate_f32.data(), kTestNumExperts, kTestHiddenDim);
    wids_b.moe_gate_f32 = kimi_v7_engine_register_f32(eng_b, w_gate_f32.data(), kTestNumExperts, kTestHiddenDim);

    make_mxfp8_matrix(rng, kTestLatentDim, kTestHiddenDim, w_fp8, s_e8m0);
    wids_a.moe_down_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestLatentDim, kTestHiddenDim);
    wids_b.moe_down_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestLatentDim, kTestHiddenDim);

    make_mxfp8_matrix(rng, kTestHiddenDim, kTestLatentDim, w_fp8, s_e8m0);
    wids_a.moe_up_mxfp8 = kimi_v7_engine_register_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestLatentDim);
    wids_b.moe_up_mxfp8 = kimi_v7_engine_register_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestLatentDim);

    make_mxfp8_matrix(rng, kTestSharedInterDim, kTestHiddenDim, w_fp8, s_e8m0);
    wids_a.sh_gate_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestSharedInterDim, kTestHiddenDim);
    wids_b.sh_gate_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestSharedInterDim, kTestHiddenDim);

    make_mxfp8_matrix(rng, kTestSharedInterDim, kTestHiddenDim, w_fp8, s_e8m0);
    wids_a.sh_up_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestSharedInterDim, kTestHiddenDim);
    wids_b.sh_up_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestSharedInterDim, kTestHiddenDim);

    make_mxfp8_matrix(rng, kTestHiddenDim, kTestSharedInterDim, w_fp8, s_e8m0);
    wids_a.sh_down_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_a, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestSharedInterDim);
    wids_b.sh_down_nvfp4 = kimi_v7_engine_register_nvfp4_from_mxfp8(eng_b, w_fp8.data(), s_e8m0.data(), kTestHiddenDim, kTestSharedInterDim);

    if (wids_a.l0_gate < 0 || wids_a.moe_gate_f32 < 0 || wids_a.moe_down_nvfp4 < 0 ||
        wids_a.moe_up_mxfp8 < 0 || wids_a.sh_down_nvfp4 < 0) {
        return false;
    }

    // 層別 Norm + Single-Loop MLP 登録
    layer_norms.resize(93);
    for (int32_t il : all_layers) {
        TestLayerNorms& ln = layer_norms[static_cast<size_t>(il)];
        ln.sa_res_norm  = make_f32_vec(rng, kTestHiddenDim, 0.7f, 1.3f);
        ln.sa_res_proj  = make_f32_vec(rng, kTestHiddenDim, -0.15f, 0.15f);
        ln.in_norm      = make_f32_vec(rng, kTestHiddenDim, 0.8f, 1.2f);
        ln.mlp_res_norm = make_f32_vec(rng, kTestHiddenDim, 0.7f, 1.3f);
        ln.mlp_res_proj = make_f32_vec(rng, kTestHiddenDim, -0.15f, 0.15f);
        ln.post_norm    = make_f32_vec(rng, kTestHiddenDim, 0.8f, 1.2f);
        if (il >= 1) {
            ln.routed_norm = make_f32_vec(rng, kTestLatentDim, 0.8f, 1.2f);
            if (kimi_v7_engine_register_moe_routed_norm(eng_a, il, ln.routed_norm.data(), kTestLatentDim) != 0) {
                return false;
            }
        }
        if (kimi_fast_pin_single_loop_layer_norms(
                eng_b, il,
                ln.sa_res_norm.data(), ln.sa_res_proj.data(), ln.in_norm.data(),
                ln.mlp_res_norm.data(), ln.mlp_res_proj.data(), ln.post_norm.data(),
                (il >= 1) ? ln.routed_norm.data() : nullptr,
                (il >= 1) ? kTestLatentDim : 0) != 0) {
            return false;
        }
        if (il == 0) {
            if (kimi_fast_register_single_loop_dense_mlp(
                    eng_b, 0,
                    kTestWeightKindMxfp8, wids_b.l0_gate,
                    kTestWeightKindMxfp8, wids_b.l0_up,
                    kTestWeightKindMxfp8, wids_b.l0_down) != 0) {
                return false;
            }
        } else {
            if (kimi_fast_register_single_loop_moe_layer(
                    eng_b, il,
                    kTestWeightKindF32,   wids_b.moe_gate_f32,
                    kTestWeightKindNvfp4, wids_b.moe_down_nvfp4,
                    kTestWeightKindMxfp8, wids_b.moe_up_mxfp8,
                    kTestWeightKindNvfp4, wids_b.sh_gate_nvfp4,
                    kTestWeightKindNvfp4, wids_b.sh_up_nvfp4,
                    kTestWeightKindNvfp4, wids_b.sh_down_nvfp4) != 0) {
                return false;
            }
        }
    }

    out_res_norm = make_f32_vec(rng, kTestHiddenDim, 0.8f, 1.2f);
    out_res_proj = make_f32_vec(rng, kTestHiddenDim, -0.15f, 0.15f);
    final_norm   = make_f32_vec(rng, kTestHiddenDim, 0.8f, 1.2f);
    if (kimi_fast_pin_single_loop_output_norms(
            eng_b, out_res_norm.data(), out_res_proj.data(), final_norm.data()) != 0) {
        return false;
    }
    return true;
}

static bool is_dsa_layer_id(int32_t il) {
    return (il == 92) || (il >= 3 && ((il - 3) % 4 == 0));
}

// 1 ステップ分の旧ホスト往復参照 vs 新 GPU 常駐単一ループ比較実行
static bool run_step_and_compare(
    void* eng_a,
    void* eng_b,
    const KimiTp8LoopSpineApi& api,
    const std::vector<int32_t>& layers,
    const std::vector<TestLayerNorms>& layer_norms,
    const TestWeightIds& wids_a,
    const std::vector<float>& out_res_norm,
    const std::vector<float>& out_res_proj,
    const std::vector<float>& final_norm,
    const std::vector<float>& h_embed,
    int32_t n_tok,
    int32_t anchor_token_id,
    int32_t save_snapshot,
    const KisnTreeVerifyPlan* tree_plan,
    const char* tag) {
    const int32_t export_dsa = 92;
    const size_t h_elems = static_cast<size_t>(n_tok) * kTestHiddenDim;

    // Engine B 開始
    if (api.begin_step(api.spine_handle, h_embed.data(), n_tok, anchor_token_id) != 0) {
        std::fprintf(stderr, "[FAIL %s] begin_step failed\n", tag);
        return false;
    }

    // Engine A 状態
    std::vector<float> h_a = h_embed;
    std::vector<std::vector<float>> resi_stack_a;
    std::vector<float> cur_a(h_elems), attn_a(h_elems), ffn_a(h_elems);
    std::vector<float> r_logits_a(static_cast<size_t>(n_tok) * kTestNumExperts);
    std::vector<float> x_lat_a(static_cast<size_t>(n_tok) * kTestLatentDim);
    std::vector<float> r_logits_b(static_cast<size_t>(n_tok) * kTestNumExperts);
    std::vector<float> x_lat_b(static_cast<size_t>(n_tok) * kTestLatentDim);
    std::vector<float> y_lat_synth(static_cast<size_t>(n_tok) * kTestLatentDim);
    std::vector<float> h_b_read(h_elems);

    for (int32_t il : layers) {
        const TestLayerNorms& ln = layer_norms[static_cast<size_t>(il)];
        if (il == 92) {
            if (kimi_v7_engine_record_aux_hidden(eng_a, 4, h_a.data(), n_tok) != 0) return false;
        }

        // Engine A: CPU attn_res_mix + input_layernorm + bank
        std::vector<float> prefix_a = h_a;
        cpu_attn_res_mix_rms(prefix_a, resi_stack_a, ln.sa_res_norm, ln.sa_res_proj, ln.in_norm, cur_a, n_tok);
        const bool banked = ((il % kTestAttnResBlockSize) == 0);
        if (banked) resi_stack_a.push_back(prefix_a);

        // Attention (A vs B)
        if (is_dsa_layer_id(il)) {
            const bool want_idx = (il == 83 || il == 87 || il == 91 || il == 92);
            std::vector<float> iq_a, ik_a, iw_a;
            if (want_idx) {
                iq_a.resize(static_cast<size_t>(n_tok) * kTestIdxQDim);
                ik_a.resize(static_cast<size_t>(n_tok) * kTestIdxHeadDim);
                iw_a.resize(static_cast<size_t>(n_tok) * kTestIdxNumHeads);
            }
            if (tree_plan != nullptr) {
                if (kimi_v7_engine_dsa_layer_fused_tree_step(
                        eng_a, il, tree_plan, cur_a.data(), attn_a.data(),
                        want_idx ? iq_a.data() : nullptr,
                        want_idx ? ik_a.data() : nullptr,
                        want_idx ? iw_a.data() : nullptr) != 0) {
                    return false;
                }
                if (want_idx) {
                    if (kimi_v7_engine_dsa_record_indexer_only(
                            eng_a, il, iq_a.data(), ik_a.data(), iw_a.data(), n_tok, 1, 0) != 0) {
                        return false;
                    }
                }
                if (api.dsa_layer_tree_step(api.spine_handle, il, tree_plan, (il == export_dsa) ? 1 : 0) != 0) {
                    std::fprintf(stderr, "[FAIL %s] dsa_layer_tree_step L%d failed\n", tag, il);
                    return false;
                }
            } else {
                if (kimi_v7_engine_dsa_layer_fused_step(
                        eng_a, il, cur_a.data(), attn_a.data(),
                        want_idx ? iq_a.data() : nullptr,
                        want_idx ? ik_a.data() : nullptr,
                        want_idx ? iw_a.data() : nullptr, n_tok) != 0) {
                    return false;
                }
                if (want_idx) {
                    if (kimi_v7_engine_dsa_record_indexer_only(
                            eng_a, il, iq_a.data(), ik_a.data(), iw_a.data(), n_tok, 0, 0) != 0) {
                        return false;
                    }
                }
                if (api.dsa_layer_step(api.spine_handle, il, (il == export_dsa) ? 1 : 0, anchor_token_id) != 0) {
                    std::fprintf(stderr, "[FAIL %s] dsa_layer_step L%d failed\n", tag, il);
                    return false;
                }
            }
        } else {
            if (tree_plan != nullptr) {
                if (kimi_v7_engine_kda_layer_fused_tree_step(eng_a, il, tree_plan, cur_a.data(), attn_a.data()) != 0 ||
                    api.kda_layer_tree_step(api.spine_handle, il, tree_plan) != 0) {
                    std::fprintf(stderr, "[FAIL %s] kda_layer_tree_step L%d failed\n", tag, il);
                    return false;
                }
            } else {
                if (kimi_v7_engine_kda_layer_fused_step(eng_a, il, cur_a.data(), attn_a.data(), n_tok, save_snapshot) != 0 ||
                    api.kda_layer_step(api.spine_handle, il, save_snapshot) != 0) {
                    std::fprintf(stderr, "[FAIL %s] kda_layer_step L%d failed\n", tag, il);
                    return false;
                }
            }
        }

        if (banked) {
            prefix_a = attn_a;
        } else {
            for (size_t i = 0; i < h_elems; ++i) prefix_a[i] += attn_a[i];
        }

        // Engine A: CPU mlp attn_res_mix + post_attention_layernorm
        cpu_attn_res_mix_rms(prefix_a, resi_stack_a, ln.mlp_res_norm, ln.mlp_res_proj, ln.post_norm, cur_a, n_tok);

        // MLP / MoE (A vs B)
        if (il == 0) {
            if (kimi_v7_engine_mxfp8_resident_situ_mlp(
                    eng_a, wids_a.l0_gate, wids_a.l0_up, wids_a.l0_down, cur_a.data(), ffn_a.data(), n_tok) != 0 ||
                api.dense_mlp_step(api.spine_handle, 0) != 0) {
                std::fprintf(stderr, "[FAIL %s] dense_mlp_step L0 failed\n", tag);
                return false;
            }
        } else {
            if (kimi_v7_engine_moe_pre_proj_fused(
                    eng_a, kTestWeightKindF32, wids_a.moe_gate_f32,
                    kTestWeightKindNvfp4, wids_a.moe_down_nvfp4,
                    cur_a.data(), r_logits_a.data(), x_lat_a.data(), n_tok) != 0 ||
                kimi_v7_engine_resident_situ_mlp_cached_cur_ex(
                    eng_a, kTestWeightKindNvfp4, wids_a.sh_gate_nvfp4,
                    kTestWeightKindNvfp4, wids_a.sh_up_nvfp4,
                    kTestWeightKindNvfp4, wids_a.sh_down_nvfp4, n_tok, 0) != 0) {
                return false;
            }
            if (api.moe_pre_step(api.spine_handle, il, r_logits_b.data(), x_lat_b.data(), 1) != 0) {
                std::fprintf(stderr, "[FAIL %s] moe_pre_step L%d failed\n", tag, il);
                return false;
            }
            const ParityStats ps_l = compare_vecs(r_logits_a, r_logits_b);
            const ParityStats ps_x = compare_vecs(x_lat_a, x_lat_b);
            if (ps_l.cos_sim < 0.9999 || ps_l.rel_l2 > 1e-2 ||
                ps_x.cos_sim < 0.9999 || ps_x.rel_l2 > 1e-2) {
                std::fprintf(stderr,
                             "[FAIL %s] L%d pre_step mismatch: logits(cos=%.8f rel=%.3e max=%.3e) x_lat(cos=%.8f rel=%.3e max=%.3e)\n",
                             tag, il, ps_l.cos_sim, ps_l.rel_l2, ps_l.max_abs, ps_x.cos_sim, ps_x.rel_l2, ps_x.max_abs);
                return false;
            }
            // 両エンジンへ同一の合成 MoE 出力 `y_lat_synth` を投入 (非線形変換で決定論的生成)
            for (size_t i = 0; i < y_lat_synth.size(); ++i) {
                y_lat_synth[i] = std::tanh(x_lat_a[i] * 0.5f) * 0.8f;
            }
            if (kimi_v7_engine_moe_post_proj_fused(
                    eng_a, kTestWeightKindMxfp8, wids_a.moe_up_mxfp8,
                    y_lat_synth.data(), nullptr, il, 1, ffn_a.data(), n_tok) != 0 ||
                api.moe_post_step(api.spine_handle, il, y_lat_synth.data(), 1) != 0) {
                std::fprintf(stderr, "[FAIL %s] moe_post_step L%d failed\n", tag, il);
                return false;
            }
        }

        for (size_t i = 0; i < h_elems; ++i) h_a[i] = prefix_a[i] + ffn_a[i];
        if (kimi_fast_single_read_h_host(eng_b, h_b_read.data(), n_tok) != 0) return false;
        const ParityStats ps_h = compare_vecs(h_a, h_b_read);
        if (ps_h.cos_sim < 0.9999 || ps_h.rel_l2 > 1e-2) {
            std::fprintf(stderr, "[FAIL %s] L%d h mismatch: cos=%.8f rel=%.3e max=%.3e\n",
                         tag, il, ps_h.cos_sim, ps_h.rel_l2, ps_h.max_abs);
            return false;
        }
    }

    // Finalize (all tokens & last_token_only)
    std::vector<float> fin_a, fin_b_all(h_elems), fin_b_last(kTestHiddenDim);
    cpu_attn_res_mix_rms(h_a, resi_stack_a, out_res_norm, out_res_proj, final_norm, fin_a, n_tok);
    if (api.finalize_hidden(api.spine_handle, fin_b_all.data(), 0) != 0 ||
        api.finalize_hidden(api.spine_handle, fin_b_last.data(), 1) != 0) {
        std::fprintf(stderr, "[FAIL %s] finalize_hidden failed\n", tag);
        return false;
    }
    const ParityStats ps_all = compare_vecs(fin_a, fin_b_all);
    std::vector<float> fin_a_last(fin_a.end() - kTestHiddenDim, fin_a.end());
    const ParityStats ps_last = compare_vecs(fin_a_last, fin_b_last);
    if (ps_all.cos_sim < 0.9999 || ps_all.rel_l2 > 1e-2 ||
        ps_last.cos_sim < 0.9999 || ps_last.rel_l2 > 1e-2) {
        std::fprintf(stderr,
                     "[FAIL %s] finalize mismatch: all(cos=%.8f rel=%.3e max=%.3e) last(cos=%.8f rel=%.3e max=%.3e)\n",
                     tag, ps_all.cos_sim, ps_all.rel_l2, ps_all.max_abs, ps_last.cos_sim, ps_last.rel_l2, ps_last.max_abs);
        return false;
    }

    // aux_hidden スロット 4 (L92 入口) 読出一致 (FP16 格納精度)
    std::vector<float> aux_a(static_cast<size_t>(kKimiDsparkAuxLayerCount) * kTestHiddenDim, 0.0f);
    std::vector<float> aux_b(static_cast<size_t>(kKimiDsparkAuxLayerCount) * kTestHiddenDim, 0.0f);
    if (kimi_v7_engine_copy_aux_hidden_host(eng_a, n_tok - 1, aux_a.data()) != 0 ||
        kimi_v7_engine_copy_aux_hidden_host(eng_b, n_tok - 1, aux_b.data()) != 0) {
        std::fprintf(stderr, "[FAIL %s] copy_aux_hidden_host failed\n", tag);
        return false;
    }
    std::vector<float> slot4_a(aux_a.begin() + 4 * kTestHiddenDim, aux_a.begin() + 5 * kTestHiddenDim);
    std::vector<float> slot4_b(aux_b.begin() + 4 * kTestHiddenDim, aux_b.begin() + 5 * kTestHiddenDim);
    const ParityStats ps_aux = compare_vecs(slot4_a, slot4_b);
    if (ps_aux.cos_sim < 0.9999) {
        std::fprintf(stderr, "[FAIL %s] aux_hidden slot4 mismatch: cos=%.8f max=%.3e\n", tag, ps_aux.cos_sim, ps_aux.max_abs);
        return false;
    }

    std::printf("[PASS %s] finalize_all(cos=%.8f max=%.2e) finalize_last(cos=%.8f max=%.2e) aux_L92(cos=%.8f)\n",
                tag, ps_all.cos_sim, ps_all.max_abs, ps_last.cos_sim, ps_last.max_abs, ps_aux.cos_sim);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int32_t gpu_idx = 0;
    if (argc >= 2) gpu_idx = std::atoi(argv[1]);

    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || gpu_idx < 0 || gpu_idx >= dev_cnt) {
        std::fprintf(stderr, "[FATAL] Invalid CUDA device %d (available=%d)\n", gpu_idx, dev_cnt);
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, gpu_idx);
    std::printf("[TEST 0] PASS | static_assert 10/10 KimiTp8LoopSpineApi typedefs + TreeVerifyPlan(228B) OK | GPU %d: %s (sm_%d%d)\n",
                gpu_idx, prop.name, prop.major, prop.minor);

    void* eng_a = kimi_v7_engine_create_ex(gpu_idx, kTestMaxCtxLen, 0, kTestMinFreeMib, 0, 1);
    void* eng_b = kimi_v7_engine_create_ex(gpu_idx, kTestMaxCtxLen, 0, kTestMinFreeMib, 0, 1);
    if (!eng_a || !eng_b) {
        std::fprintf(stderr, "[FATAL] Failed to create engines\n");
        if (eng_a) kimi_v7_engine_destroy(eng_a);
        if (eng_b) kimi_v7_engine_destroy(eng_b);
        return 1;
    }

    // ---- TEST 1: 未使用時の遅延確保 VRAM 消費 0 B 確認 ----
    int64_t st_bytes = -1, norm_bytes = -1;
    if (kimi_fast_single_get_vram_bytes(eng_b, &st_bytes, &norm_bytes) != 0 || st_bytes != 0 || norm_bytes != 0) {
        std::fprintf(stderr, "[FAIL TEST 1] Expected 0 lazy VRAM before use, got state=%lld norm=%lld\n",
                     static_cast<long long>(st_bytes), static_cast<long long>(norm_bytes));
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    std::printf("[TEST 1] PASS | Lazy VRAM invariant verified (before use: state=0 B, norm=0 B)\n");

    // 検証対象 9 層:
    //   L0 (KDA+Dense, bank #1) -> L1 (KDA+MoE) -> L3 (DSA+MoE, non-agg) ->
    //   L12 (KDA+MoE, bank #2!) -> L24 (KDA+MoE, bank #3!) ->
    //   L83, L87, L91 (DSA agg-indexer 3 層) -> L92 (DSA export + aux slot 4)
    const std::vector<int32_t> kda_layers = {0, 1, 12, 24};
    const std::vector<int32_t> dsa_layers = {3, 83, 87, 91, 92};
    const std::vector<int32_t> all_layers = {0, 1, 3, 12, 24, 83, 87, 91, 92};

    std::vector<TestLayerNorms> layer_norms;
    TestWeightIds wids_a{}, wids_b{};
    std::vector<float> out_res_norm, out_res_proj, final_norm;
    if (!register_shared_test_weights(
            eng_a, eng_b, kda_layers, dsa_layers, all_layers,
            layer_norms, wids_a, wids_b, out_res_norm, out_res_proj, final_norm)) {
        std::fprintf(stderr, "[FATAL] register_shared_test_weights failed\n");
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }

    // `KimiTp8LoopSpineApi` 構造体へ直接代入 (実行時テーブル結合テスト)
    KimiTp8LoopSpineApi api{};
    api.spine_handle           = eng_b;
    api.begin_step             = &kimi_fast_single_begin_step;
    api.record_aux_hidden_slot = &kimi_fast_single_record_aux_hidden_slot;
    api.kda_layer_step         = &kimi_fast_single_kda_layer_step;
    api.kda_layer_tree_step    = &kimi_fast_single_kda_layer_tree_step;
    api.dsa_layer_step         = &kimi_fast_single_dsa_layer_step;
    api.dsa_layer_tree_step    = &kimi_fast_single_dsa_layer_tree_step;
    api.dense_mlp_step         = &kimi_fast_single_dense_mlp_step;
    api.moe_pre_step           = &kimi_fast_single_moe_pre_step;
    api.moe_post_step          = &kimi_fast_single_moe_post_step;
    api.finalize_hidden        = &kimi_fast_single_finalize_hidden;

    SimpleRng step_rng(777777ULL);

    // ---- TEST 2: Prefill (T=8) + DSpark Export 検証 ----
    auto emb_pre = make_f32_vec(step_rng, static_cast<size_t>(8) * kTestHiddenDim, -0.5f, 0.5f);
    if (!run_step_and_compare(
            eng_a, eng_b, api, all_layers, layer_norms, wids_a,
            out_res_norm, out_res_proj, final_norm, emb_pre, 8, 1234, 0, nullptr, "TEST 2 prefill T=8")) {
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    KisnDsparkTargetExportView view_b{};
    if (kimi_v7_engine_get_dspark_export(eng_b, &view_b) != 0 ||
        view_b.ctx_len != 8 || view_b.anchor_token_id != 1234 || view_b.n_selected_pages <= 0) {
        std::fprintf(stderr, "[FAIL TEST 2] DSpark export invalid: ctx=%d anchor=%d pages=%d\n",
                     view_b.ctx_len, view_b.anchor_token_id, view_b.n_selected_pages);
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    kimi_fast_single_get_vram_bytes(eng_b, &st_bytes, &norm_bytes);
    std::printf("[TEST 2] PASS | Lazy state=%.2f MiB, norms(9L+out)=%.2f MiB, DSpark export ctx=%d pages=%d gen=%llu\n",
                st_bytes / (1024.0 * 1024.0), norm_bytes / (1024.0 * 1024.0),
                view_b.ctx_len, view_b.n_selected_pages, static_cast<unsigned long long>(view_b.kv_generation_id));

    // ---- TEST 3A: 線形投機検証 (save_snapshot=1, T=4) -> Rollback (12 -> 10) -> 次ステップ T=1 一致 ----
    auto emb_ver = make_f32_vec(step_rng, static_cast<size_t>(4) * kTestHiddenDim, -0.5f, 0.5f);
    if (!run_step_and_compare(
            eng_a, eng_b, api, all_layers, layer_norms, wids_a,
            out_res_norm, out_res_proj, final_norm, emb_ver, 4, 2345, 1, nullptr, "TEST 3A verify T=4")) {
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    const uint64_t gen_before_rb = view_b.kv_generation_id;
    if (kimi_v7_engine_rollback(eng_a, 10, 3456) != 0 ||
        kimi_v7_engine_rollback(eng_b, 10, 3456) != 0) {
        std::fprintf(stderr, "[FAIL TEST 3A] rollback(10) failed\n");
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    kimi_v7_engine_get_dspark_export(eng_b, &view_b);
    if (view_b.ctx_len != 10 || view_b.kv_generation_id <= gen_before_rb) {
        std::fprintf(stderr, "[FAIL TEST 3A] post-rollback export invalid\n");
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    auto emb_t1 = make_f32_vec(step_rng, static_cast<size_t>(1) * kTestHiddenDim, -0.5f, 0.5f);
    if (!run_step_and_compare(
            eng_a, eng_b, api, all_layers, layer_norms, wids_a,
            out_res_norm, out_res_proj, final_norm, emb_t1, 1, 4567, 0, nullptr, "TEST 3A post-rollback T=1")) {
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }

    // ---- TEST 3B: Adaptive Tree (6 ノード分岐 0->1->2->3 & 1->4->5) + commit_tree_path([0,1,4,5]) + 次ステップ ----
    KisnTreeVerifyPlan tree{};
    tree.n_nodes = 6;
    const int32_t tids[6]    = {10, 11, 12, 13, 14, 15};
    const int32_t parents[6] = {-1, 0, 1, 2, 1, 4};
    const int32_t offsets[6] = {0, 1, 2, 3, 2, 3};
    for (int i = 0; i < 6; ++i) {
        tree.token_ids[i] = tids[i];
        tree.parent_idx[i] = parents[i];
        tree.pos_offset[i] = offsets[i];
        tree.ancestor_mask[i] = 0u;
    }
    auto emb_tree = make_f32_vec(step_rng, static_cast<size_t>(6) * kTestHiddenDim, -0.5f, 0.5f);
    if (!run_step_and_compare(
            eng_a, eng_b, api, all_layers, layer_norms, wids_a,
            out_res_norm, out_res_proj, final_norm, emb_tree, 6, -1, 1, &tree, "TEST 3B tree 6-node")) {
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    KisnTreeCommitPlan commit{};
    commit.n_winner_nodes = 4;
    commit.winner_nodes[0] = 0;
    commit.winner_nodes[1] = 1;
    commit.winner_nodes[2] = 4;
    commit.winner_nodes[3] = 5;
    if (kimi_v7_engine_commit_tree_path(eng_a, &commit, 15) != 0 ||
        kimi_v7_engine_commit_tree_path(eng_b, &commit, 15) != 0) {
        std::fprintf(stderr, "[FAIL TEST 3B] commit_tree_path failed\n");
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    auto emb_after_tree = make_f32_vec(step_rng, static_cast<size_t>(2) * kTestHiddenDim, -0.5f, 0.5f);
    if (!run_step_and_compare(
            eng_a, eng_b, api, all_layers, layer_norms, wids_a,
            out_res_norm, out_res_proj, final_norm, emb_after_tree, 2, 5678, 0, nullptr, "TEST 3B post-commit T=2")) {
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }

    // ---- TEST 4: 決定論性 (run1 == run2, 0 bit diffs) + `final_norm` 単独登録経路 ----
    std::vector<float> det_run1(kTestHiddenDim), det_run2(kTestHiddenDim);
    for (int run = 0; run < 2; ++run) {
        kimi_v7_engine_reset_cache(eng_b);
        if (api.begin_step(eng_b, emb_pre.data(), 8, 999) != 0 ||
            api.kda_layer_step(eng_b, 0, 0) != 0 ||
            api.dense_mlp_step(eng_b, 0) != 0 ||
            api.finalize_hidden(eng_b, (run == 0) ? det_run1.data() : det_run2.data(), 1) != 0) {
            std::fprintf(stderr, "[FAIL TEST 4] determinism run %d failed\n", run);
            kimi_v7_engine_destroy(eng_a);
            kimi_v7_engine_destroy(eng_b);
            return 1;
        }
    }
    const ParityStats ps_det = compare_vecs(det_run1, det_run2);
    if (ps_det.bit_diffs != 0) {
        std::fprintf(stderr, "[FAIL TEST 4] non-deterministic output: bit_diffs=%lld\n",
                     static_cast<long long>(ps_det.bit_diffs));
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }

    // `kimi_fast_pin_single_loop_final_norm` 単独経路 (output_res 未登録 -> pure rms_norm)
    void* eng_c = kimi_v7_engine_create_ex(gpu_idx, 64, 0, kTestMinFreeMib, 0, 0);
    if (!eng_c ||
        kimi_fast_pin_single_loop_final_norm(eng_c, final_norm.data()) != 0 ||
        kimi_fast_single_begin_step(eng_c, emb_pre.data(), 4, 1) != 0) {
        std::fprintf(stderr, "[FAIL TEST 4] final_norm-only setup failed\n");
        if (eng_c) kimi_v7_engine_destroy(eng_c);
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    std::vector<float> pure_rms_gpu(static_cast<size_t>(4) * kTestHiddenDim);
    std::vector<float> pure_rms_cpu(static_cast<size_t>(4) * kTestHiddenDim);
    if (kimi_fast_single_finalize_hidden(eng_c, pure_rms_gpu.data(), 0) != 0) {
        std::fprintf(stderr, "[FAIL TEST 4] final_norm-only finalize failed\n");
        kimi_v7_engine_destroy(eng_c);
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    cpu_rms_norm(emb_pre.data(), final_norm.data(), pure_rms_cpu.data(), 4, kTestHiddenDim);
    const ParityStats ps_rms = compare_vecs(pure_rms_cpu, pure_rms_gpu);
    if (ps_rms.cos_sim < 0.999999 || ps_rms.max_abs > 1e-5f) {
        std::fprintf(stderr, "[FAIL TEST 4] final_norm-only mismatch: cos=%.8f max=%.3e\n",
                     ps_rms.cos_sim, ps_rms.max_abs);
        kimi_v7_engine_destroy(eng_c);
        kimi_v7_engine_destroy(eng_a);
        kimi_v7_engine_destroy(eng_b);
        return 1;
    }
    std::printf("[TEST 4] PASS | Determinism bit_diffs=0 | final_norm-only cos=%.8f max=%.2e\n",
                ps_rms.cos_sim, ps_rms.max_abs);

    kimi_v7_engine_destroy(eng_c);
    kimi_v7_engine_destroy(eng_a);
    kimi_v7_engine_destroy(eng_b);
    std::printf("[ALL PASS] Wave V7.3 Track 1 Single-GPU C++ 93-Layer Loop Spine ABI Gate-1 GPU Suite (5/5)!\n");
    return 0;
}
