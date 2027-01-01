// ============================================================================
// sd_model.hpp
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 (552B MoE, 40 層) の全コンポーネントを統合した
//     GPU 常駐推論エンジン (Ds41GpuModel) を宣言する。
//   - GGUF 密重み (~4.8 GiB) + KV Cache (~90 MiB) + Engram + TIEQ-v2 SVQ8 MoE
//     (96 GiB 常駐) を 1 つのクラスで管理し、forward_tokens() で任意バッチ M の
//     40 層推論およびロジット計算を実行する。
//
// ここでは扱わないこと (Out of Scope):
//   - HTTP サーバ・BPE トークナイザ（Phase 3）。
//   - DSpark ドラフタ本体（Phase 2B、ただし抽出フックは本クラスに内蔵）。
// ============================================================================
#pragma once

#include "sd_attention.cuh"
#include "sd_config.hpp"
#include "sd_dense_kernels.cuh"
#include "sd_engram.hpp"
#include "sd_gguf.hpp"
#include "sd_tieq_moe.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <functional>
#include <vector>

namespace sd_gpu {

struct Ds41EngineOptions {
    std::string gguf_dir          = "";
    std::string tieq_pack_dir     = "";
    std::string tieq_delta_dir    = "";  // 2 段残差 TIEQ-v3 差分パック (ローカル SSD HARQ 用)
    double      tieq_delta_cache_gib = 4.0;
    uint64_t    tieq_delta_layer_mask = ~0ull;
    bool        tieq_delta_always_on  = false; // Stage-2 差分用ホット RAM キャッシュ予算 [GiB] (HOTM + CLOCK-LRU)
    bool        two_stage_paired     = false; // true: Base+Delta ペア (12.94 MiB/exp) を統一プールで 47% ホット常駐＋全40層M2先読み
    std::string hot_manifest_path = "";
    double tieq_cache_gib         = 96.0;   // GB10 117 GiB UMA で Swap=0B を保つ既定値 [GiB]
    int max_ctx                   = 16384;  // 最大コンテキスト長 [tokens]
    int max_parallel              = 4;      // 同時並行リクエスト上限 (1..16, KV 確保数を制御)
    int max_batch                 = 1024;   // 1 ステップ最大バッチサイズ [tokens] (10K プリフィルでコールドミス半減)
    int engram_cache_mb_per_layer = 128;    // Engram 2-way キャッシュ/層 [MiB] (2 層合計 256 MiB = V8.3.1 同等)
    int svq8_ctas_per_exp         = kTieqDefaultCtasPerExp;
    EngramMode engram_mode        = EngramMode::kTable;
};

// 1 層分の GPU テンソル参照をキャッシュ（forward 内の文字列探索をゼロにする）
struct Ds41LayerWeights {
    const GpuTensorView* attn_norm        = nullptr;
    const GpuTensorView* attn_sinks       = nullptr;
    const GpuTensorView* wq_a             = nullptr;
    const GpuTensorView* attn_q_a_norm    = nullptr;
    const GpuTensorView* wq_b             = nullptr;
    const GpuTensorView* wkv              = nullptr;
    const GpuTensorView* attn_kv_norm     = nullptr;
    const GpuTensorView* wo_a             = nullptr;
    const GpuTensorView* wo_b             = nullptr;

    const GpuTensorView* hc_attn_fn       = nullptr;
    const GpuTensorView* hc_attn_scale    = nullptr;
    const GpuTensorView* hc_attn_base     = nullptr;
    const GpuTensorView* hc_ffn_fn        = nullptr;
    const GpuTensorView* hc_ffn_scale     = nullptr;
    const GpuTensorView* hc_ffn_base      = nullptr;

    const GpuTensorView* comp_wkv         = nullptr;
    const GpuTensorView* comp_wgate       = nullptr;
    const GpuTensorView* comp_norm        = nullptr;
    const GpuTensorView* idx_k            = nullptr;
    const GpuTensorView* idx_k_norm       = nullptr;
    const GpuTensorView* idx_q_b          = nullptr;
    const GpuTensorView* idx_proj         = nullptr;

    const GpuTensorView* ffn_norm         = nullptr;
    const GpuTensorView* ffn_gate_inp     = nullptr;
    const GpuTensorView* exp_probs_b      = nullptr;
    const GpuTensorView* shexp_gate       = nullptr;
    const GpuTensorView* shexp_up         = nullptr;
    const GpuTensorView* shexp_down       = nullptr;
};

struct SurprisalVerifyResult {
    std::vector<int32_t> argmax_ids;
    std::vector<float>   delta;   // exact log p*(y*) - log p*(draft) >= 0
    std::vector<float>   prob;    // exact p*(draft) in [0, 1]
    double prompt_ms = 0.0;
    double draft_ms  = 0.0;
};

struct ForwardTimingStats {
    double total_ms   = 0.0;
    double embed_ms   = 0.0;
    double engram_ms  = 0.0;
    double attn_ms    = 0.0;
    double ffn_moe_ms = 0.0;
    double lm_head_ms = 0.0;
};

// 暫定残差・投機的先読み的中率計測用メトリクス（診断専用・本番パスへの影響 0）
struct SpecLookaheadStats {
    static constexpr int kNumMethods = 6;
    // 0: M0_1hop (現V9.5b raw x_norm -> il+1)
    // 1: M0_2hop (現V9.5b raw x_norm -> il+2)
    // 2: M1_1hop (Post-Hit-MoE 暫定残差 + ffn_norm[il+1] -> il+1, ~0.04ms)
    // 3: M1_2hop (Post-Hit-MoE 暫定残差 + ffn_norm[il+2] -> il+2, ~0.04ms)
    // 4: M2_1hop (Post-Hit-MoE + 投機次層Attn -> il+1, ~0.35ms)
    // 5: M3_2hop (Post-Hit-MoE + 投機次層Attn + 次層Shexp -> il+2, ~0.55ms)
    uint64_t actual_cold_total[kNumMethods] = {};
    uint64_t pred_cold_sub_v1[kNumMethods]  = {};  // Top-6, votes>=1
    uint64_t pred_cold_hit_v1[kNumMethods]  = {};
    uint64_t pred_cold_sub_v2[kNumMethods]  = {};  // Top-8, votes>=2
    uint64_t pred_cold_hit_v2[kNumMethods]  = {};
    uint64_t pred_cold_sub_k1[kNumMethods]  = {};  // Top-8, votes>=2, K=1
    uint64_t pred_cold_hit_k1[kNumMethods]  = {};
    // M2_1hop の分離計測（現層 il に実ミスあり vs ミスなし）
    uint64_t m2_on_miss_actual = 0, m2_on_miss_sub_v1 = 0, m2_on_miss_hit_v1 = 0;
    uint64_t m2_on_miss_sub_v2 = 0, m2_on_miss_hit_v2 = 0;
    uint64_t m2_on_hit_actual  = 0, m2_on_hit_sub_v1  = 0, m2_on_hit_hit_v1  = 0;
    uint64_t m2_on_hit_sub_v2  = 0, m2_on_hit_hit_v2  = 0;
    uint64_t layer_cold_misses[kMaxLayersSupported] = {};
    uint64_t layer_eval_count[kMaxLayersSupported]  = {};
    double   m2_spec_attn_ms_sum = 0.0;
    uint64_t m2_spec_attn_calls  = 0;
};

// 方法 A: 2-Slot 層 Out-of-Order インタリーブ用入力＆統計
struct OooSlotInput {
    std::vector<int32_t> token_ids;
    int start_pos = 0;
};

struct OooRunStats {
    int    ooo_switches    = 0;   // NVMe ミス待ち中に別スロットへ Out-of-Order 切替した回数
    double total_ms        = 0.0;
    double all_waiting_ms  = 0.0; // Automaton stuck-state trace: 全スロット同時 SSD 待ち時間
    int    all_wait_events = 0;
    int    draft_overlaps  = 0;   // NVMe 待ち裏で並列実行できた DSpark ドラフト回数
    int    draft_total     = 0;
};

// Continuous Automaton callbacks: integrates DSpark draft + verify as native automaton states
// so DSpark runs inside NVMe I/O wait gaps with zero inter-round barrier (100% lossless).
struct OooContinuousCallbacks {
    std::function<bool(int slot_id, OooSlotInput& out_input)> on_initial_draft;
    std::function<bool(int slot_id, double round_ms, bool allow_continue, OooSlotInput& out_next_input)> on_verify_and_draft;
    std::function<bool()> should_drain;
};

class Ds41GpuModel {
public:
    Ds41GpuModel() = default;
    ~Ds41GpuModel();

    Ds41GpuModel(const Ds41GpuModel&) = delete;
    Ds41GpuModel& operator=(const Ds41GpuModel&) = delete;

    bool init(const Ds41EngineOptions& opts);

    // 2-Slot 並行実行用アクティブスロット切替 (0 or 1)
    void set_active_slot(int slot_id) { active_slot_ = (slot_id >= 0 && slot_id < kTieqMaxOooSlots) ? slot_id : 0; }
    int  active_slot() const { return active_slot_; }

    // シーケンス状態をリセット（新会話・新プロンプト開始時）
    void reset_sequence();
    void reset_sequence_slot(int slot_id);

    // KV プレフィックスキャッシュ（10.3 MiB GPU スナップショット: speedbench / Replay / マルチターンで 100% 一致再利用）
    void save_prefix_snapshot(const std::vector<int32_t>& prefix_tokens);
    bool restore_prefix_snapshot(const std::vector<int32_t>& new_prompt_ids, int& out_reused_len);
    void invalidate_prefix_snapshot();

    // 投機検証リジェクト時にトークン履歴を指定長へ巻き戻す（KV リングは自動安全）
    void truncate_history(int new_len);
    void truncate_history_slot(int slot_id, int new_len);

    // 方法 A: 2 リクエスト同時 40 層 Out-of-Order インタリーブ実行 (100% ロスレス)
    bool forward_tokens_interleaved_2slot(
        const OooSlotInput inputs[2],
        OooRunStats* out_stats = nullptr);

    bool forward_tokens_interleaved_nslot(
        const int* active_slots,
        int n_active,
        const OooSlotInput* inputs,
        OooRunStats* out_stats = nullptr,
        const OooContinuousCallbacks* cont = nullptr);

    // 真のクロスリクエスト・バッチ推論 (B=2..16): 密重み(5.70 GiB)・Shared Expert・
    // TIEQ-v3 ルーテッド MoE・LM Head(1.3 GiB) を全 B リクエスト一括 1 パスで償却する (100% ロスレス)
    bool forward_tokens_batched_nslot(
        const int* active_slots,
        int n_active,
        const OooSlotInput* inputs);

    int32_t argmax_logit_slot(int slot_id, int tok_idx);
    bool    copy_logits_to_host_slot(int slot_id, int tok_idx, std::vector<float>& out_logits);

    // 1 バッチ（M トークン、位置 start_pos .. start_pos+M-1）を全 40 層 forward する。
    // compute_logits_mask:
    //   - compute_all_logits=true: 全 M トークンのロジットを d_logits [M, vocab] へ出力
    //   - compute_all_logits=false: 末尾 1 トークンのみロジットを d_logits [0, vocab] へ出力（プリフィル高速化）
    bool forward_tokens(
        const std::vector<int32_t>& token_ids,
        int start_pos,
        bool compute_all_logits,
        ForwardTimingStats* out_timing = nullptr,
        const std::vector<float>* draft_confs = nullptr,
        int* out_effective_m = nullptr,
        float* custom_logits_out = nullptr,
        int custom_logits_cap = 0);

    // Semantic HARQ: 1 パス・プリフィル検証で draft_ids 全トークンのサプライザル差 Δ_j を算出
    bool verify_sequence_surprisal(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<int32_t>& draft_ids,
        SurprisalVerifyResult& out);

    // 診断専用: 実 M<=6 バッチで各先読み手法のコールドミス再現率・適合率を計測
    bool eval_spec_lookahead_batch(
        const std::vector<int32_t>& token_ids,
        int start_pos,
        SpecLookaheadStats& stats);

    // 後半層 (例: L30-39) のみ量子化変調して元のロジットとの KL(P_Q || P_Q') を高速計測 (追加RAM 0 GiB)
    void set_tail_capture_layer(int layer_id) { tail_capture_layer_ = layer_id; }
    bool forward_tail_perturb_kl(int start_layer, int perturb_mode, float perturb_strength, std::vector<float>& out_kl, std::vector<int32_t>* out_top1 = nullptr, int sub_ff = 0);

    // 単一トークン非同期 OoO TXDR 検証 API (--corr-ooo 用、追加 RAM ~250 KiB、Swap=0B)
    // - begin: Pass-1 ヒントで先読みリング (最大 6 層) を非同期投入し即座に戻る (SSD 待ち 0 ms)
    // - step:  NVMe 読込が完了した層だけ GPU で TXDR 実行し次層を先読みリングへ補充する
    // - finish: L39 完了後に LM Head -> argmax 判定、raw_kv 反映・不一致時のみ圧縮 KV 更新
    // - cancel: クライアント切断時等に進行中の先読みを安全にドレインして破棄する
    bool    begin_async_txdr_verify(int slot_id, int pos, int32_t in_tok, int32_t cand_tok,
                                    const std::vector<int32_t>& pass1_hints);
    int     step_async_txdr_verify(bool block_until_done);
    bool    is_async_txdr_active() const { return async_txdr_.active; }
    bool    is_async_txdr_ready_to_finish() const {
        return async_txdr_.active && async_txdr_.cur_il >= store_.config().n_layers;
    }
    int     async_txdr_slot() const { return async_txdr_.slot_id; }
    int32_t finish_async_txdr_verify(bool& out_matched);
    void    cancel_async_txdr_verify();

    // 直近 forward のトークン idx のロジットをホストへ取得（または GPU argmax）
    int32_t argmax_logit(int tok_idx);
    bool    copy_logits_to_host(int tok_idx, std::vector<float>& out_logits);

    // デバッグ・検証用: 直近の最終隠れ状態 (output_norm 出力 [H]) を取得
    bool copy_last_hidden_to_host(int tok_idx, std::vector<float>& out_hidden);

    const ModelConfig& config() const { return store_.config(); }
    const TieqSvq8MoeEngine& moe() const { return moe_; }
    TieqSvq8MoeEngine& moe_mut() { return moe_; }
    const Ds41EngramEngine& engram() const { return engram_; }
    Ds41EngramEngine& engram_mut() { return engram_; }
    const GpuTensorView* tok_embd_view() const { return tok_embd_; }
    const GpuTensorView* output_w_view() const { return output_w_; }
    const float* d_logits() const { return d_logits_; }
    const float* d_final_hidden() const { return d_cur_f32_; }
    cudaStream_t stream() const { return stream_; }

    // Optional offline trace hooks (default empty = zero overhead on production decode)
    using TracePreMoeFn  = std::function<void(int il, int M, const float* d_ffn_norm_f32, cudaStream_t st)>;
    using TracePostMoeFn = std::function<void(int il, int M, const int32_t* d_top_ids, cudaStream_t st)>;
    void set_layer_trace_hooks(TracePreMoeFn pre_fn, TracePostMoeFn post_fn) {
        trace_pre_moe_  = std::move(pre_fn);
        trace_post_moe_ = std::move(post_fn);
    }

    // DSpark ドラフタ向け: 指定層入力の hc_mean [M, H] を GPU 内バッファへ自動抽出（ホストコピーゼロ）
    void set_dspark_extract_layers(const std::vector<int>& layer_ids);
    const float* d_extracted_hidden(int slot_idx) const;

private:
    Ds41EngineOptions opts_;
    GgufGpuStore store_;
    Ds41KvCache kv_caches_[kTieqMaxOooSlots];  // 方法 A: 最大 4 本並行リクエスト用 KV (各 92.3 MiB)
    int active_slot_ = 0;
    int n_kv_slots_  = 4;
    float* d_batched_logits_ = nullptr;
    int    batched_logits_cap_ = 0;
    TracePreMoeFn  trace_pre_moe_;
    TracePostMoeFn trace_post_moe_;
    Ds41EngramEngine engram_;
    TieqSvq8MoeEngine moe_;
    cudaStream_t stream_        = nullptr;
    cudaStream_t stream_shexp_  = nullptr;  // Decode 時に Shared Expert を Router/Hit-MoE と真に並列実行する専用ストリーム
    cudaEvent_t  ev_shexp_go_   = nullptr;
    cudaEvent_t  ev_shexp_done_ = nullptr;

    const GpuTensorView* tok_embd_    = nullptr;
    const GpuTensorView* output_norm_ = nullptr;
    const GpuTensorView* output_w_    = nullptr;
    std::vector<Ds41LayerWeights> layers_;

    RopeParams rope_raw_{};
    RopeParams rope_comp_{};
    RopeParams rope_idx_{};

    std::vector<int32_t> token_histories_[kTieqMaxOooSlots];

    Ds41KvCache& active_kv() { return kv_caches_[active_slot_]; }
    Ds41KvCache& slot_kv(int s) { return kv_caches_[(s >= 0 && s < kTieqMaxOooSlots) ? s : 0]; }
    std::vector<int32_t>& active_hist() { return token_histories_[active_slot_]; }
    std::vector<int32_t>& slot_hist(int s) { return token_histories_[(s >= 0 && s < kTieqMaxOooSlots) ? s : 0]; }

    // GPU 作業バッファ群（所有権: このクラス）
    int32_t*   d_tok_ids_       = nullptr;  // [max_batch]
    int32_t*   d_pos_           = nullptr;  // [max_batch]
    float*     d_x_hc_a_        = nullptr;  // [max_batch, 4, H]
    float*     d_x_hc_b_        = nullptr;  // [max_batch, 4, H]
    float*     d_pre_mix_       = nullptr;  // [max_batch, 4]
    float*     d_attn_pre_      = nullptr;  // [max_batch, 4]
    float*     d_post_          = nullptr;  // [max_batch, 4]
    float*     d_comb_          = nullptr;  // [max_batch, 16]
    float*     d_cur_f32_       = nullptr;  // [max_batch, H]
    BlockQ8_1* d_cur_q8_1_      = nullptr;  // [max_batch, H/32]
    float*     d_qr_f32_        = nullptr;  // [max_batch, q_lora_rank]
    BlockQ8_1* d_qr_q8_1_       = nullptr;  // [max_batch, q_lora_rank/32]
    float*     d_q_f32_         = nullptr;  // [max_batch, n_heads * head_dim]
    float*     d_kv_f32_        = nullptr;  // [max_batch, head_dim]
    half*      d_kv_f16_        = nullptr;  // [max_batch, head_dim] (長チャンクプリフィル SWA 直接参照用 1 MiB)
    float*     d_comp_kv_tmp_   = nullptr;  // [max_batch, head_dim]
    float*     d_comp_sc_tmp_   = nullptr;  // [max_batch, head_dim]
    float*     d_idx_q_f32_     = nullptr;  // [max_batch, idx_heads * idx_head_dim]
    float*     d_idx_w_f32_     = nullptr;  // [max_batch, idx_heads]
    BlockQ8_1* d_attn_out_q8_1_ = nullptr;  // [max_batch, n_heads * 16]
    float*     d_wo_a_f32_      = nullptr;  // [max_batch, o_groups * o_lora_rank]
    BlockQ8_1* d_wo_a_q8_1_     = nullptr;  // [max_batch, (o_groups * o_lora_rank)/32]
    float*     d_attn_out_f32_  = nullptr;  // [max_batch, H]
    float*     d_shexp_mid_f32_ = nullptr;  // [max_batch, n_ff_exp]
    BlockQ8_1* d_shexp_mid_q8_1_= nullptr;  // [max_batch, n_ff_exp/32]
    float*     d_shexp_out_f32_ = nullptr;  // [max_batch, H]
    float*     d_moe_out_f32_   = nullptr;  // [max_batch, H]
    float*     d_ffn_out_f32_   = nullptr;  // [max_batch, H]
    float*     d_logits_        = nullptr;  // [max_batch, n_vocab]
    int32_t*   d_argmax_out_    = nullptr;  // [1]

    // DSpark 抽出用 (Slot 0 / Slot 1 独立保持)
    std::vector<int> extract_layers_;
    std::vector<float*> d_extracted_slots_[kTieqMaxOooSlots];

    // 方法 A: 最大 4-Slot Out-of-Order 専用独立ワークバッファ (< 24 MiB)
    int32_t* d_ooo_tok_ids_[kTieqMaxOooSlots]   = {};
    int32_t* d_ooo_pos_[kTieqMaxOooSlots]       = {};
    float*   d_ooo_x_a_[kTieqMaxOooSlots]       = {};
    float*   d_ooo_x_b_[kTieqMaxOooSlots]       = {};
    float*   d_ooo_pre_[kTieqMaxOooSlots]       = {};
    float*   d_ooo_attn_pre_[kTieqMaxOooSlots]  = {};
    float*   d_ooo_post_[kTieqMaxOooSlots]      = {};
    float*   d_ooo_comb_[kTieqMaxOooSlots]      = {};
    float*   d_ooo_shexp_out_[kTieqMaxOooSlots] = {};
    float*   d_ooo_logits_[kTieqMaxOooSlots]    = {};

    // M2 暫定残差・投機的次層 Attention 先読み用 永続スクラッチ (< 1.3 MiB)
    float*     d_spec_x_a_      = nullptr;  // [kGpuFusedMaxM, 4, H]
    float*     d_spec_x_b_      = nullptr;  // [kGpuFusedMaxM, 4, H]
    float*     d_spec_attn_pre_ = nullptr;  // [kGpuFusedMaxM, 4]
    float*     d_spec_post_     = nullptr;  // [kGpuFusedMaxM, 4]
    float*     d_spec_comb_     = nullptr;  // [kGpuFusedMaxM, 16]
    half*      d_spec_raw_kv_   = nullptr;  // [kRawKvRingSlots, head_dim]
    int32_t*   d_spec_topk_idx_ = nullptr;  // [kGpuFusedMaxM, kMaxIndexerTopK]
    int32_t*   d_spec_topk_cnt_ = nullptr;  // [kGpuFusedMaxM]

    // KV プレフィックススナップショット（raw_kv 10 MiB + comp_state 0.25 MiB）
    std::vector<int32_t> snap_tokens_;
    half*  d_snap_raw_kv_      = nullptr;
    float* d_snap_comp_kv_     = nullptr;
    float* d_snap_comp_score_  = nullptr;

    // 後半層変調 KL モニタ用スクラッチ (< 7.2 MiB, KV 非破壊)
    int    tail_capture_layer_  = -1;
    int    tail_last_m_         = 0;
    int    tail_last_start_pos_ = 0;
    float* d_tail_x_hc_         = nullptr;
    float* d_tail_pre_mix_      = nullptr;
    float* d_tail_logits_       = nullptr;
    float*   d_tail_kl_           = nullptr;
    int32_t* d_tail_top1_         = nullptr;

    // 単一トークン非同期 OoO TXDR 検証用バッファ (~250 KiB、所有権: Ds41GpuModel)
    // 通常 TIEQ1 ラウンドとメイン KV を破壊せずに層単位でインタリーブ実行する。
    struct AsyncTxdrVerifyState {
        bool    active        = false;
        int     slot_id       = 0;
        int     pos           = 0;       // 検証対象 KV 位置 [tokens]
        int     cur_il        = 0;       // 次に実行すべき層 (0..n_layers)
        int32_t in_tok        = 0;       // 入力トークン ID
        int32_t cand_tok      = 0;       // Pass-1 (TIEQ1) 予測候補 ID
        bool    cur_is_b      = false;   // 隠れ状態ピンポン切替
        int     next_la_il    = 0;       // 先読みリングへ次に投入する層番号
    };
    AsyncTxdrVerifyState async_txdr_{};
    float*  d_async_x_a_      = nullptr; // [4, H]
    float*  d_async_x_b_      = nullptr; // [4, H]
    float*  d_async_pre_mix_  = nullptr; // [4]
    half*   d_async_raw_kv_   = nullptr; // [n_layers, head_dim] (40 * 512 * 2B = 40 KiB)
    float*  d_async_comp_kv_  = nullptr; // [kMaxKvSources, head_dim]
    float*  d_async_comp_sc_  = nullptr; // [kMaxKvSources, head_dim]
    std::vector<float*> d_async_ext_;    // DSpark 抽出層ごとの [H] バッファ
};

}  // namespace sd_gpu
