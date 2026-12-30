// ============================================================================
// sd_tieq_moe.cuh
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 向け GPU 主導 TIEQ-v2 SM-SVQ8-H64 (2.25 bpw)
//     MoE 実行エンジンを宣言する。
//   - 既存の 144 GiB パック (/home/lynn/ds41_tieq_v2_svq8_pack/hot-00..39.bin) と
//     'HOTM' ホットマニフェストをそのまま再利用（追加 SSD 0 B）。
//   - miss == 0 の層では GPU 内ヒットテーブル参照＋間接起動 (v82c<1..6>) で
//     CPU↔GPU 同期バブルゼロを実現し、miss > 0 の層では Shared Expert + Hit MoE
//     計算中に並列 pread で SSD 読込を隠蔽する。
//
// ここでは扱わないこと (Out of Scope):
//   - 密行列 GEMV（sd_dense_kernels.cu）、Attention（sd_attention.cu）、
//     Engram（sd_engram.cu）。
// ============================================================================
#pragma once

#include "sd_config.hpp"
#include "sd_dense_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace sd_gpu {

constexpr int kTieqSvq8MaxBucketM    = 6;    // v82c テンプレート上限 (m = 1..6)
constexpr int kTieqSvq8MaxJobsPerBkt = 64;   // 1 バケット最大ジョブ数 (tc<=9, top_k=6 -> <=54)
constexpr int kTieqScratchMissSlots  = 128;  // 並列 miss 読み込み用スクラッチスロット数 (4 OoO スロット × 32)
constexpr int kTieqDefaultCtasPerExp = 12;   // GB10 48-SM 満杯波の基準 CTA 数
constexpr int kTieqMaxLaPerLayer     = 6;    // M2 暫定残差・投機次層Attn先読み (95%適合率) の最大投入数/層
constexpr int kTieqLaScratchPerBank  = 12;   // 偶数/奇数層ダブルバンク先読みスクラッチ枠数 ('HOTM' 無駆逐!)
constexpr int kTieqEarlyLaScratchCap = 32;   // Route A 早期先読み (L05->L25..39) 専用リング枠数 (+56..+87)
constexpr int kTieqMaxOooSlots       = 16;   // 最大 16 リクエスト並行 (Cross-Request Batching / OoO) 用スロット数

// 2-Slot 層 Out-of-Order インタリーブ用の 1 スロット分非同期ミス状態
struct TieqOooMissState {
    bool waiting_io = false;
    int  n_misses   = 0;
    std::vector<int> target_slots;
    std::vector<int> read_mis;
    std::vector<int> inflight_mis;
    std::vector<int> admitted_mis;
    std::chrono::steady_clock::time_point tio0{};
};

// GPU↔CPU ゼロコピー共有ドアベル（cudaHostAllocMapped で 1 箇所だけ確保）
// 所有権: TieqSvq8MoeEngine が確保・解放する。
struct alignas(64) TieqGpuDoorbell {
    int32_t n_hit_by_m[kTieqSvq8MaxBucketM + 1];  // index 1..6 の各ジョブ数
    int32_t n_miss_exps;                          // キャッシュミスしたユニークエキスパート数
    int32_t miss_exp_ids[kMaxMissDoorbellExps];   // ミスしたエキスパート ID
    int32_t miss_pair_counts[kMaxMissDoorbellExps];
    int32_t miss_pair_idx[kMaxMissDoorbellExps][kGpuFusedMaxM];
    int32_t miss_tok_idx[kMaxMissDoorbellExps][kGpuFusedMaxM];
    // SynapseDirect 先読みドアベル（現層と同一イベントでゼロ同期取得！）
    int32_t n_la_misses;
    int32_t la_target_layer[kTieqMaxLaPerLayer * 2];
    int32_t la_exp_ids[kTieqMaxLaPerLayer * 2];
};

// バケット分割された GPU 融合ジョブ配列（m=1..6 ごとに連続格納）
struct TieqBucketedJobs {
    GpuFusedExpertJob by_m[kTieqSvq8MaxBucketM + 1][kTieqSvq8MaxJobsPerBkt];
};

class TieqSvq8MoeEngine {
public:
    TieqSvq8MoeEngine() = default;
    ~TieqSvq8MoeEngine();

    TieqSvq8MoeEngine(const TieqSvq8MoeEngine&) = delete;
    TieqSvq8MoeEngine& operator=(const TieqSvq8MoeEngine&) = delete;

    // 初期化:
    //   - hot-00..39.bin をオープンし、cache_gib GiB の常駐プールを確保
    //   - hot_manifest_path ('HOTM') から人気エキスパートを並列先読み
    //   - SVQ8 FP16 コードブック LUT を __constant__ メモリへ転送
    bool init(const ModelConfig& cfg,
              const std::string& pack_dir,
              const std::string& hot_manifest_path,
              double cache_gib,
              int max_batch_tokens,
              int ctas_per_exp = kTieqDefaultCtasPerExp);

    // 1 層の MoE を実行（d_x_norm_f32 [M, H] -> d_moe_out_f32 [M, H]）。
    //
    // デコード高速経路 (M <= 6):
    //   - ルータ (BF16 + sqrt(softplus) + bias + Top-6) を GPU で実行
    //   - GPU 内でヒットテーブル参照＆m=1..6 バケット化＆ドアベル通知
    //   - overlap_shexp_fn で Shared Expert と並列実行し、さらに NVMe ミス待ちの
    //     GPU アイドル時間中に spec_la_fn (M2 暫定残差・投機次層 Attention) を
    //     完全無料で走らせて次層ミスを 95% 精度で連続先読みする！
    // Mid-Flight Speculative Trim (100% lossless): pass active draft confidences for B=1 verify
    void set_mid_trim_context(const float* draft_confs, int n_confs) {
        trim_confs_   = draft_confs;
        trim_n_confs_ = n_confs;
        last_eff_m_   = 0;
    }
    // Runtime policy setters driven by MatrixAutomatonPolicy (thread-safe, 100% lossless)
    void set_nonblock_la(bool en) {
        std::lock_guard<std::mutex> lk(la_mu_);
        if (nonblock_la_ == en) return;
        nonblock_la_ = en;
        if (en) la_cv_.notify_all();
    }
    void set_mid_trim_mode(bool en, float fut_ms) {
        mid_trim_enabled_   = en;
        mid_trim_future_ms_ = fut_ms;
    }
    void set_la_qd_target(int qd) {
        std::lock_guard<std::mutex> lk(la_mu_);
        la_qd_target_ = qd;
        if (qd > 0) la_cv_.notify_all();
    }
    int  last_effective_m() const { return last_eff_m_; }
    uint64_t stat_trim_events() const { return stat_trim_events_; }
    uint64_t stat_trim_saved_misses() const { return stat_trim_saved_misses_; }

    template <typename OverlapFn, typename SpecLaFn>
    bool forward_layer_with_overlap_and_spec(
        int il,
        const __nv_bfloat16* d_gate_inp_w,
        const float* d_exp_bias,
        const float* d_x_norm_f32,
        float* d_moe_out_f32,
        int M,
        float clamp_limit,
        cudaStream_t stream,
        OverlapFn&& overlap_shexp_fn,
        SpecLaFn&& spec_la_fn);

    template <typename OverlapFn>
    bool forward_layer_with_overlap(
        int il,
        const __nv_bfloat16* d_gate_inp_w,
        const float* d_exp_bias,
        const float* d_x_norm_f32,
        float* d_moe_out_f32,
        int M,
        float clamp_limit,
        cudaStream_t stream,
        OverlapFn&& overlap_shexp_fn,
        const __nv_bfloat16* /*d_la1_gate_w*/ = nullptr,
        const float* /*d_la1_bias*/ = nullptr,
        const __nv_bfloat16* /*d_la2_gate_w*/ = nullptr,
        const float* /*d_la2_bias*/ = nullptr) {
        return forward_layer_with_overlap_and_spec(
            il, d_gate_inp_w, d_exp_bias, d_x_norm_f32, d_moe_out_f32, M, clamp_limit, stream,
            std::forward<OverlapFn>(overlap_shexp_fn),
            [](const float*, int) -> bool { return false; });
    }

    // M2 投機先読みヘルパ: 投機次層 Attention 出力 d_spec_ffn_norm [M, H] から次層コールドミスをドアベル収集
    void launch_spec_collect_la_misses(
        int tgt_il,
        const float* d_spec_ffn_norm_f32,
        const __nv_bfloat16* d_tgt_gate_w,
        const float* d_tgt_bias,
        int M,
        cudaStream_t stream);

    // 方法 A: 2 スロット層 Out-of-Order インタリーブ用 非ブロッキング MoE API（100% ロスレス）
    bool ooo_layer_begin_and_launch_hits(
        int slot, int il,
        const __nv_bfloat16* d_gate_inp_w,
        const float* d_exp_bias,
        const float* d_x_norm_f32,
        float* d_moe_out_f32,
        int M, float clamp_limit,
        cudaStream_t stream,
        TieqOooMissState& st);

    bool ooo_is_io_ready(int slot, const TieqOooMissState& st);
    void ooo_wait_any_ready(const TieqOooMissState& st0, const TieqOooMissState& st1);
    void ooo_wait_any_ready_n(const TieqOooMissState* states, const int* active_slots, int n_active);

    bool ooo_layer_finish_after_io(
        int slot, int il,
        float* d_moe_out_f32,
        int M, float clamp_limit,
        cudaStream_t stream,
        TieqOooMissState& st);

    // 進行中のバックグラウンド先読み I/O をすべて完了待ちする（シャットダウン・同期用）
    void drain_lookahead();

    uint64_t total_la_submitted() const { return stat_la_submitted_; }
    uint64_t total_la_hits() const { return stat_la_hits_; }
    uint64_t total_early_la_submitted() const { return stat_early_la_submitted_; }
    uint64_t total_early_la_hits() const { return stat_early_la_hits_; }
    bool is_all_resident() const { return all_resident_; }
    bool load_early_lookahead(const std::string& path, float prob_thresh = 0.72f);
    void run_early_lookahead_at_layer(int il, const float* d_x_f32, int M, cudaStream_t stream);
    void enqueue_early_lookahead_miss(int tgt_il, int eid);

    bool forward_layer(
        int il,
        const __nv_bfloat16* d_gate_inp_w,
        const float* d_exp_bias,
        const float* d_x_norm_f32,
        float* d_moe_out_f32,
        int M,
        float clamp_limit,
        cudaStream_t stream) {
        return forward_layer_with_overlap(
            il, d_gate_inp_w, d_exp_bias, d_x_norm_f32, d_moe_out_f32, M, clamp_limit, stream, []() {});
    }

    // 統計取得
    int resident_slots() const { return n_resident_slots_; }
    bool is_tieq_v3() const { return is_tieq_v3_; }
    int total_experts() const { return cfg_.n_layers * cfg_.n_experts; }
    uint64_t total_hit_exps() const { return stat_hit_exps_; }
    uint64_t total_miss_exps() const { return stat_miss_exps_; }
    uint64_t bucket_hits(int m) const { return (m >= 1 && m <= kTieqSvq8MaxBucketM) ? stat_bkt_hits_[m] : 0; }
    double stat_svq8_ms() const { return stat_svq8_ms_; }
    double stat_router_ms() const { return stat_router_ms_; }
    double stat_shexp_ms() const { return stat_shexp_ms_; }
    double stat_miss_io_ms() const { return stat_miss_io_ms_; }
    void set_profile_detail(bool en) { profile_detail_ = en; }
    void set_debug_sync_miss(bool en) { debug_sync_miss_ = en; }
    void set_debug_no_evict(bool en)  { debug_no_evict_ = en; }
    void set_hit_only_out_buf(float* d_buf) { d_hit_only_moe_out_ = d_buf; }
    const int32_t* host_slot_table() const { return m_slot_table_; }
    const int32_t* dev_top_ids() const { return d_top_ids_; }
    void reset_stats() {
        stat_hit_exps_ = 0; stat_miss_exps_ = 0;
        stat_la_submitted_ = 0; stat_la_hits_ = 0;
        stat_early_la_submitted_ = 0; stat_early_la_hits_ = 0;
        stat_svq8_ms_ = 0.0; stat_router_ms_ = 0.0; stat_shexp_ms_ = 0.0; stat_miss_io_ms_ = 0.0;
        for (int i = 0; i <= kTieqSvq8MaxBucketM; ++i) stat_bkt_hits_[i] = 0;
    }

private:
    bool forward_decode_gpu_driven_begin(
        int il,
        const __nv_bfloat16* d_gate_inp_w,
        const float* d_exp_bias,
        const float* d_x_norm_f32,
        int M,
        float clamp_limit,
        cudaStream_t stream);

    template <typename SpecLaFn>
    bool forward_decode_gpu_driven_finish(
        int il,
        float* d_moe_out_f32,
        int M,
        float clamp_limit,
        cudaStream_t stream,
        SpecLaFn&& spec_la_fn);

    int  finish_stage_sync_doorbell();
    void finish_stage_launch_hits(int il, int M, float clamp_limit, cudaStream_t stream, int& out_n_misses,
                                  bool already_synced = false);
    void finish_stage_prepare_and_submit_fg(int il, int n_misses, int& io_M,
                                            std::vector<int>& target_slots,
                                            std::vector<int>& read_mis,
                                            std::vector<int>& inflight_mis,
                                            std::vector<int>& admitted_mis);
    void finish_stage_emit_hit_only_moe(int M, float* d_dst, cudaStream_t stream);
    void finish_stage_enqueue_doorbell_la(int cur_il);
    void finish_stage_all_resident_zero_sync(float* d_moe_out_f32, int M, float clamp_limit, cudaStream_t stream);
    void finish_stage_complete_misses_and_reduce(int il, float* d_moe_out_f32, int M, float clamp_limit,
                                                 cudaStream_t stream, int n_misses,
                                                 std::vector<int>& target_slots,
                                                 const std::vector<int>& read_mis,
                                                 const std::vector<int>& inflight_mis,
                                                 const std::vector<int>& admitted_mis,
                                                 const std::chrono::steady_clock::time_point& tio0);

    bool forward_prefill_onepass(
        int il,
        const __nv_bfloat16* d_gate_inp_w,
        const float* d_exp_bias,
        const float* d_x_norm_f32,
        float* d_moe_out_f32,
        int M,
        float clamp_limit,
        cudaStream_t stream);

    bool pread_expert_to_slot(int il, int eid, int slot_idx);
    bool pread_expert_to_slot_coherent(int il, int eid, int slot_idx, int staging_idx,
                                       size_t byte_off = 0, size_t byte_len = 0);
    int  admit_or_evict_clock_locked(int il, int eid, int forbidden_layer_a, int forbidden_layer_b,
                                     bool cold_only, int& out_evicted_layer, int& out_evicted_eid);
    void enqueue_lookahead_miss(int cur_il, int tgt_il, int eid);
    void io_worker_loop(int worker_idx);

    ModelConfig cfg_;
    int max_batch_        = 0;
    int ctas_per_exp_     = kTieqDefaultCtasPerExp;
    size_t slot_bytes_    = 0;     // V2: 10,027,008 B (4352/n) | V3: 6,782,976 B (2944/n)
    bool   is_tieq_v3_    = false; // hot-00.bin サイズから自動判定
    bool   all_resident_  = false; // 全エキスパート 100% 常駐（miss=0 確定 -> GPU 間接起動・同期ゼロ）

    // hot-00..39.bin のファイル記述子
    std::vector<int> layer_fds_;

    // GPU/UMA 常駐プール（0..n_resident_slots-1 が常駐、その後ろ kTieqScratchMissSlots 個が miss 用）
    // GB10 Grace Blackwell ATS により mmap(MAP_ANONYMOUS) + MADV_HUGEPAGE を CPU/GPU ゼロコピー共有
    uint8_t* d_pool_base_ = nullptr;
    size_t   pool_bytes_  = 0;
    int n_resident_slots_ = 0;
    int n_total_slots_    = 0;

    // ホスト＋GPU ゼロコピー共有キャッシュテーブル [n_layers * n_experts] -> slot_idx (-1 = miss)
    // (わずか 60 KiB のため cudaHostAllocMapped で CPU/GPU 直接共有)
    int32_t* m_slot_table_ = nullptr;
    int32_t* d_slot_table_ = nullptr;

    // CLOCK 置換メタデータ（FREQ_GATE_ADMIT + CLOCK_MAX_REF=3 + 'HOTM' 上位 50% 固定保護）
    std::vector<int32_t> slot_owner_layer_;
    std::vector<int32_t> slot_owner_eid_;
    std::vector<uint8_t> slot_pinned_io_;     // 1 = バックグラウンド先読み書込中（追い出し禁止）
    std::vector<uint8_t> miss_seen_count_;    // [n_layers * n_experts] FREQ_GATE_ADMIT カウンタ
    std::vector<int32_t> la_inflight_slot_;   // [n_layers * n_experts] 先読み中の予約スロット (-1 = なし)
    uint8_t* m_slot_ref_bit_ = nullptr;
    uint8_t* d_slot_ref_bit_ = nullptr;
    int n_pinned_slots_ = 0;
    int clock_hand_ = 0;

    // 事前フォールト済み 4 KiB アライン一時読込バッファ（統一優先度プール 8 常駐ワーカー専用 = 80 MiB）
    // 単発 miss を 8 ストライプ並列 O_DIRECT pread し、単体レイテンシを -20% 短縮！
    static constexpr int kIoWorkerCount   = 8;
    static constexpr int kStagingBufCount = kIoWorkerCount;
    uint8_t* staging_bufs_[kStagingBufCount] = {};

    // 統一優先度バックグラウンド＋フォアグラウンド常駐 I/O プール（スレッド生成ゼロ・NVMe 競合ゼロ！）
    struct IoJob {
        int il; int eid; int slot;
        bool is_la; bool la_is_scratch; int la_bank; int la_idx;
        int fg_slot;  // -1 = B=1/プリフィル、0..1 = 2-Slot OoO リクエストスロット
        size_t byte_off; size_t byte_len;
    };
    struct LaScratchSlot {
        int layer = -1;
        int eid   = -1;
        bool inflight = false;
    };
    LaScratchSlot           la_scratch_[2][kTieqLaScratchPerBank];
    std::mutex              la_mu_;
    std::condition_variable la_cv_;
    std::condition_variable la_done_cv_;
    std::deque<IoJob>       fg_queue_;
    std::deque<IoJob>       la_queue_;
    int                     fg_pending_      = 0;
    int                     fg_pending_slot_[kTieqMaxOooSlots] = {};
    bool                    nonblock_la_        = true;
    int                     la_qd_target_       = 2;
    int                     m2_hit_from_layer_  = 25;
    bool                    mid_trim_enabled_   = false;
    float                   mid_trim_future_ms_ = 0.45f;
    int                     mid_trim_min_m_     = 2;
    const float*            trim_confs_         = nullptr;
    int                     trim_n_confs_       = 0;
    int                     last_eff_m_         = 1;
    uint64_t                stat_trim_events_   = 0;
    uint64_t                stat_trim_saved_misses_ = 0;
    int                     la_active_count_ = 0;
    bool                    la_stop_         = false;
    bool                    enable_lookahead_= true;
    std::vector<std::thread> la_workers_;
    int32_t* d_la_top_ids_    = nullptr;  // [max_batch, 8]
    float*   d_la_top_weights_= nullptr;  // [max_batch, 8]
    float*   d_spec_hit_moe_  = nullptr;  // [kGpuFusedMaxM, n_embd] M2 暫定残差用 (120 KiB)
    cudaEvent_t ev_spec_la_   = nullptr;
    uint64_t stat_la_submitted_ = 0;
    uint64_t stat_la_hits_            = 0;
    uint64_t stat_early_la_submitted_ = 0;
    uint64_t stat_early_la_hits_      = 0;
    void*    early_la_pred_           = nullptr; // opaque EarlyLookaheadPredictor*
    int      early_la_ring_hand_      = 0;
    struct EarlyScratchEntry { int layer = -1; int eid = -1; bool inflight = false; };
    EarlyScratchEntry early_la_scratch_[kTieqEarlyLaScratchCap];

    // ゼロコピー GPU ドアベル & バケットジョブ & 層別永続 miss ジョブ配列（スタック解放バグ根絶）
    TieqGpuDoorbell*   m_doorbell_     = nullptr;
    TieqGpuDoorbell*   d_doorbell_     = nullptr;
    TieqBucketedJobs*  d_hit_buckets_  = nullptr;
    GpuFusedExpertJob* m_miss_jobs_    = nullptr;  // [n_layers * kMaxMissDoorbellExps] mapped
    GpuFusedExpertJob* d_miss_jobs_    = nullptr;
    GpuFusedExpertJob* m_pf_jobs_      = nullptr;  // [4096] プリフィル用永続 mapped ジョブ配列
    GpuFusedExpertJob* d_pf_jobs_      = nullptr;
    cudaEvent_t ev_doorbell_           = nullptr;
    cudaEvent_t ev_prof_a_             = nullptr;
    cudaEvent_t ev_prof_b_             = nullptr;
    bool profile_detail_               = false;
    bool debug_sync_miss_              = false;
    bool debug_no_evict_               = false;
    double stat_svq8_ms_               = 0.0;
    double stat_router_ms_             = 0.0;
    double stat_shexp_ms_              = 0.0;
    double stat_miss_io_ms_            = 0.0;
    uint64_t stat_bkt_hits_[kTieqSvq8MaxBucketM + 1] = {};

    // GPU 作業バッファ
    int32_t* d_top_ids_      = nullptr;  // [max_batch, top_k]
    float*   d_top_weights_  = nullptr;  // [max_batch, top_k]
    __half2* d_x_rot_h2_     = nullptr;  // [max_batch, n_embd / 2]
    float*   d_out_rot_      = nullptr;  // [max_batch * top_k, n_embd]
    float*   d_reduced_rot_  = nullptr;  // [max_batch, n_embd]
    float*   d_hit_only_moe_out_ = nullptr;  // 診断用 (既定 nullptr: 本番オーバーヘッド 0)

    // 2-Slot Out-of-Order 専用独立バッファ（合計 < 2 MiB: Slot 0 / 1 で完全に非競合）
    TieqGpuDoorbell*   m_ooo_doorbell_[kTieqMaxOooSlots]   = {};
    TieqGpuDoorbell*   d_ooo_doorbell_[kTieqMaxOooSlots]   = {};
    GpuFusedExpertJob* m_ooo_miss_jobs_[kTieqMaxOooSlots]  = {};
    GpuFusedExpertJob* d_ooo_miss_jobs_[kTieqMaxOooSlots]  = {};
    float*             d_ooo_top_weights_[kTieqMaxOooSlots]= {};
    __half2*           d_ooo_x_rot_h2_[kTieqMaxOooSlots]   = {};
    float*             d_ooo_out_rot_[kTieqMaxOooSlots]    = {};
    cudaEvent_t        ev_ooo_doorbell_[kTieqMaxOooSlots]  = {};

    uint64_t stat_hit_exps_  = 0;
    uint64_t stat_miss_exps_ = 0;
};

template <typename SpecLaFn>
bool TieqSvq8MoeEngine::forward_decode_gpu_driven_finish(
    int il,
    float* d_moe_out_f32,
    int M,
    float clamp_limit,
    cudaStream_t stream,
    SpecLaFn&& spec_la_fn) {

    int eff_M = M;
    last_eff_m_ = M;
    // Early Prefetch Timing: sync router doorbell and submit NVMe foreground reads FIRST
    // BEFORE issuing GPU hit-expert SVQ8 kernels so SSD pread() starts immediately!
    const int n_misses = finish_stage_sync_doorbell();

    if (n_misses > 0) {
        const auto tio0 = std::chrono::steady_clock::now();
        std::vector<int> target_slots, read_mis, inflight_mis, admitted_mis;
        finish_stage_prepare_and_submit_fg(il, n_misses, eff_M, target_slots, read_mis, inflight_mis, admitted_mis);
        last_eff_m_ = eff_M;

        int dummy_nm = n_misses;
        finish_stage_launch_hits(il, eff_M, clamp_limit, stream, dummy_nm, /*already_synced=*/true);

        if (enable_lookahead_ && !debug_no_evict_ && eff_M <= kGpuFusedMaxM && il + 1 < cfg_.n_layers) {
            finish_stage_emit_hit_only_moe(eff_M, d_spec_hit_moe_, stream);
            if (spec_la_fn(d_spec_hit_moe_, il + 1)) {
                cudaEventRecord(ev_spec_la_, stream);
                cudaEventSynchronize(ev_spec_la_);
                finish_stage_enqueue_doorbell_la(il);
            }
        }

        finish_stage_complete_misses_and_reduce(
            il, d_moe_out_f32, eff_M, clamp_limit, stream, n_misses,
            target_slots, read_mis, inflight_mis, admitted_mis, tio0);
    } else {
        int dummy_nm = 0;
        finish_stage_launch_hits(il, M, clamp_limit, stream, dummy_nm, /*already_synced=*/true);
        // V9.7 選択的ヒット層 M2: 高ミス帯 (既定 L25..L39) の直前ヒット層でも M2 を先行起動し、
        // 「0-miss -> 3-miss 急停止」のパイプライン切れを防ぐ (SD_GPU_M2_HIT_FROM_LAYER=40 で無効化可)
        if (enable_lookahead_ && !debug_no_evict_ && M <= kGpuFusedMaxM &&
            il + 1 < cfg_.n_layers && (il + 1) >= m2_hit_from_layer_) {
            finish_stage_emit_hit_only_moe(M, d_spec_hit_moe_, stream);
            if (spec_la_fn(d_spec_hit_moe_, il + 1)) {
                cudaEventRecord(ev_spec_la_, stream);
                cudaEventSynchronize(ev_spec_la_);
                finish_stage_enqueue_doorbell_la(il);
            }
        }
        const auto dummy_t0 = std::chrono::steady_clock::now();
        std::vector<int> empty_v;
        finish_stage_complete_misses_and_reduce(
            il, d_moe_out_f32, M, clamp_limit, stream, 0,
            empty_v, empty_v, empty_v, empty_v, dummy_t0);
    }
    return true;
}

template <typename OverlapFn, typename SpecLaFn>
bool TieqSvq8MoeEngine::forward_layer_with_overlap_and_spec(
    int il,
    const __nv_bfloat16* d_gate_inp_w,
    const float* d_exp_bias,
    const float* d_x_norm_f32,
    float* d_moe_out_f32,
    int M,
    float clamp_limit,
    cudaStream_t stream,
    OverlapFn&& overlap_shexp_fn,
    SpecLaFn&& spec_la_fn) {
    if (M <= kGpuFusedMaxM) {
        if (!forward_decode_gpu_driven_begin(il, d_gate_inp_w, d_exp_bias, d_x_norm_f32, M, clamp_limit, stream)) {
            return false;
        }
        if (profile_detail_) {
            cudaEventRecord(ev_prof_a_, stream);
            overlap_shexp_fn();
            cudaEventRecord(ev_prof_b_, stream);
            cudaEventSynchronize(ev_prof_b_);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_prof_a_, ev_prof_b_);
            stat_shexp_ms_ += static_cast<double>(ms);
        } else {
            overlap_shexp_fn();
        }
        return forward_decode_gpu_driven_finish(il, d_moe_out_f32, M, clamp_limit, stream,
                                                std::forward<SpecLaFn>(spec_la_fn));
    }
    overlap_shexp_fn();
    return forward_prefill_onepass(il, d_gate_inp_w, d_exp_bias, d_x_norm_f32, d_moe_out_f32, M, clamp_limit, stream);
}

}  // namespace sd_gpu
