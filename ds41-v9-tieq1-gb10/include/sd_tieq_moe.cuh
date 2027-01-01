// ============================================================================
// sd_tieq_moe.cuh
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 向け GPU 主導 TIEQ-v2 SM-SVQ8-H64 (2.25 bpw)
//     MoE 実行エンジンを宣言する。
//   - パックファイル (<tieq_pack_dir>/hot-00..39.bin) と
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
#include "sd_tieq_e8_lut.cuh"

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
constexpr int kTieqSvq8MaxJobsPerBkt = 96;   // 1 バケット最大ジョブ数 (tc<=10, top_k=8 -> <=80)
constexpr int kTieqScratchMissSlots  = 128;  // 並列 miss 読み込み用スクラッチスロット数 (4 OoO スロット × 32)
constexpr int kTieqDefaultCtasPerExp = 12;   // GB10 48-SM 満杯波の基準 CTA 数
constexpr int kTieqMaxLaPerLayer     = 6;    // M2 暫定残差・投機次層Attn先読み (95%適合率) の最大投入数/層
constexpr int kTieqLaScratchPerBank  = 12;   // 偶数/奇数層ダブルバンク先読みスクラッチ枠数 ('HOTM' 無駆逐!)
constexpr int kTieqEarlyLaScratchCap = 32;   // Route A 早期先読み (L05->L25..39) 専用リング枠数 (+56..+87)
constexpr int kTieqMaxOooSlots       = 16;   // 最大 16 リクエスト並行 (Cross-Request Batching / OoO) 用スロット数

// 公式 4-bit MXFP4 (`mxfp4-8k-r844`) 100% 厳密 Lossless レイアウト定数
constexpr int    kMxfp4RowBytes      = 2720;  // 160 E8M0 scales + 2560 packed E2M1 nibbles
constexpr int    kMxfp4NeuronBytes   = 8192;  // gate(2720) + up(2720) + down(2720) + pad(32)
constexpr int    kMxfp4ActiveUint4   = 510;   // 8160 B (3 * 2720 B) / 16 B = 510 uint4 (16B アライン)

// Stage-2 TXDR 残差スクラッチ枠 (48 枠 = 24 枠 x 2 面) + 非同期先読みリング (6 層 x 8 体 = 48 枠)
// 合計 96 枠 (1,188 MiB で従来と同容量・追加 RAM 0 B・Swap=0B 厳守)
constexpr int    kTieqDeltaScratchSlots = 48;   // 2 面ダブルバッファ x 24 枠 [slots]
constexpr int    kTieqDeltaLaBanks      = 6;    // 6 層分の非同期 NVMe 先読みリング [banks]
constexpr int    kTieqDeltaLaPerBank    = 8;    // 各層 Top-8 エキスパート先読み枠 [slots/bank]

struct DeltaExpertJob {
    GpuFusedExpertJob base;
    int32_t           delta_slot;  // d_delta_scratch_ 内のスロット番号 (-1 = TIEQ1 のみ)
};

// TXDR-TIEQ1 レイヤーファイル先頭 8 KiB のエキスパート索引 (384 体 x 16 B)
struct TxdrExpIdx {
    uint64_t off;     // ファイル内バイトオフセット (4096 B アライン)
    uint32_t sz;      // 完全 Lossless 時の読込サイズ (4096 B アライン, ~12.2 MiB)
    uint32_t t2_end;  // Tier 2 先頭プレフィックス終端バイト (~0.6-1.0 MiB)
};

// パック形式（hot-00.bin のサイズから自動判定）
constexpr int    kTieq1x3Tier2Bytes   = 5888;   // 2-Stage L=10 Trellis (3.062 bpw)
constexpr int    kTieq1x3Tier1Bytes   = 2944;   // 1-Stage L=10 Trellis (1.531 bpw)
constexpr int    kTieq1x3Tier0Bytes   = 1984;   // 1-bit   L=10 Trellis (1.031 bpw, r=2 k=2)
constexpr int    kTieq1x3Tier0Uint4   = 124;    // 1984 B / 16 B = 124 uint4
constexpr int    kTieqEb64Rank        = 64;     // Top-64 固有残差サブスペース (全エネルギーの ~60%)
constexpr int    kTieqEb64NeuronBytes = 72;     // gate(32B INT4) + up(32B INT4) + 4xFP16 scales(8B)
constexpr size_t kTieqEb64ExpBytes    = 2304u * 72u; // 165,888 B/expert (40L x 384 = 2.373 GiB)

enum class MoePackFormat : uint8_t {
    kTieqV2Svq8      = 0,  // TIEQ-v2 SM-SVQ8-H64 (2.250 bpw, 9.56 MiB/expert)
    kTieqV3Trellis   = 1,  // TIEQ-v3 Trellis-L10 (1.531 bpw, 6.47 MiB/expert)
    kMxfp4Lossless   = 2,  // Official 4-bit MXFP4 (4.250 bpw, 18.00 MiB/expert, 100% Lossless)
    kTieqV3TwoStage  = 3,  // 2-Stage Residual TIEQ-v3 Paired (3.062 bpw, 12.94 MiB/expert, 16.46 dB / W_Cos 0.9886)
    kTieq1x3Adaptive  = 4,  // SynapseDirect-TIEQ1 (TIEQ1 pi_e + 3-Tier DP L=10, 1.531 bpw, 6.47 MiB/expert)
    kTieq2StageSingle = 5,  // SynapseDirect-TIEQ-2S Single-File Interleaved (3.062 bpw, 12.94 MiB/expert, io_uring ON)
    kTieq1x3Ql        = 6,  // Full TIEQ-Q (Q_L * blockdiag(H_512) eigenbasis + 10-block eigen-tier + 3-Tier DP, 1.531 bpw + 1.0 GiB Q_L)
    kTieqV1Orig       = 7,  // Original TIEQ v1 (Q_L * blockdiag(H_64) + exact DP {4b LM, 2b E8, 1b Sign}, ZERO Trellis, 1.534 bpp)
};

// Original TIEQ v1 (kTieqV1Orig) GPU 実行パラメータ束
struct TieqV1RuntimeArgs {
    const uint32_t* d_e8_lut      = nullptr; // [56881] packed E_8 sphere-10 codebook (222 KiB)
    const int32_t*  d_slot_exp_id = nullptr; // [n_total_slots] slot -> il*E+eid
    const uint16_t* d_dn_sched    = nullptr; // [40*384] packed (n4_dn | (n2_dn << 8))
    float*          d_h_f32       = nullptr; // [max_batch*top_k, 2304] SwiGLU intermediate
    __half2*        d_h_rot_h2    = nullptr; // [max_batch*top_k, 1152] H_64(h)
    int             gu_sched      = 0;       // packed (n4_gu | (n2_gu << 8)) for current layer
};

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
              int ctas_per_exp = kTieqDefaultCtasPerExp,
              const std::string& paired_delta_dir = "");

    // 2 段残差 TIEQ-v3 差分パックをローカル NVMe (O_DIRECT) でオープンし HARQ 用スクラッチを確保
    bool init_delta(const std::string& delta_dir, const std::string& hot_manifest_path = "", double delta_cache_gib = 4.0, uint64_t layer_mask = ~0ull);
    bool has_delta() const { return has_delta_; }
    void set_use_delta_pass(bool en) { use_delta_pass_ = (en && has_delta_); }
    void set_delta_layer_mask(uint64_t mask) { delta_layer_mask_ = mask; }
    void set_delta_expert_mask(const std::vector<uint8_t>& mask) { delta_expert_mask_ = mask; }
    void clear_delta_expert_mask() { delta_expert_mask_.clear(); }
    bool use_delta_pass() const { return use_delta_pass_; }
    bool is_delta_txdr() const { return delta_is_txdr_; }
    int  delta_txdr_prefix_mode() const { return delta_txdr_prefix_mode_; }
    void set_delta_txdr_prefix_mode(int mode) { delta_txdr_prefix_mode_ = mode; }
    void set_perturb(int mode, int l_start, int l_end, float strength, int sub_ff = 0);
    // Pass-1 (TIEQ1) のルータ選択結果を Pass-2 (TXDR-TIEQ1) 層間先読みに引き渡す (追加 RAM 0 GiB)。
    void begin_pass1_delta_prefetch(int tok_idx);
    void end_pass1_delta_prefetch();
    // 単一トークンの Pass-1 Top-K エキスパート ID ([n_layers * top_k]) をホストへ退避する (非同期 OoO 検証用)。
    bool capture_pass1_top_ids_for_token(int tok_idx, std::vector<int32_t>& out_hints) const;
    // 退避済み Pass-1 ヒントを使って先読みリングの指定層レンジ (最大 kTieqDeltaLaBanks 層) を非同期投入する。
    void start_pass1_delta_window(const std::vector<int32_t>& hints, int start_il, int n_layers);
    void enqueue_pass1_delta_window(int start_il, int n_layers);
    // 指定層 il の先読みバンク内で未完了の O_DIRECT 読込が残っていないか非ブロッキング判定する。
    bool is_delta_la_layer_ready(int il);
    bool has_delta_sec_tcp() const { return use_delta_sec_tcp_; }
    double   stat_delta_io_ms() const { return stat_delta_io_ms_; }
    uint64_t stat_delta_exps()  const { return stat_delta_exps_; }
    uint64_t stat_delta_hits()  const { return stat_delta_hits_; }
    uint64_t stat_delta_la_hits() const { return stat_delta_la_hits_; }
    uint64_t stat_delta_la_sub()  const { return stat_delta_la_sub_; }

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
    bool is_mxfp4_lossless() const { return pack_format_ == MoePackFormat::kMxfp4Lossless; }
    bool is_2stage_paired() const { return pack_format_ == MoePackFormat::kTieqV3TwoStage; }
    bool is_tieq1x3() const { return pack_format_ == MoePackFormat::kTieq1x3Adaptive || pack_format_ == MoePackFormat::kTieq1x3Ql || pack_format_ == MoePackFormat::kTieqV1Orig; }
    bool is_2stage_single() const { return pack_format_ == MoePackFormat::kTieq2StageSingle; }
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
    MoePackFormat pack_format() const { return pack_format_; }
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
    void io_uring_worker_loop();
    void sec_tcp_worker_loop(int worker_idx);
    int  enqueue_fg_expert_dual_locked(int il, int eid, int sl, int fg_slot, int ri, int n_read);
    void notify_io_workers();

    ModelConfig cfg_;
    int max_batch_        = 0;
    int ctas_per_exp_     = kTieqDefaultCtasPerExp;
    // 入力変換・出力合算ヘルパ（MXFP4 Lossless 時は FWHT64 順・逆変換を完全スキップ）
    template <typename OverlapFn, typename SpecLaFn>
    bool forward_layer_2stage_delta(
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
    bool pread_delta_to_scratch(int il, int eid, int scratch_idx, int staging_idx);
    bool pread_delta_to_scratch_on_fd(int il, int eid, int scratch_idx, int staging_idx, int tcp_fd_override);
    void delta_sec_worker_loop(int worker_idx);
    void enqueue_delta_la_ids(int tgt_il, const int32_t* eids, int n_ids);
    void launch_2stage_delta_buckets(int il, int M, float clamp_limit, cudaStream_t stream,
                                     const std::vector<int>& uniq_eids,
                                     const std::vector<int>& delta_slots,
                                     const std::vector<std::vector<int>>& pairs_by_u,
                                     int job_buf_half = 0);
    void enqueue_delta_la_from_host(int tgt_il, int M);

    void launch_prepare_input_h2(const float* d_x_norm_f32, __half2* d_x_h2, int M, int H, cudaStream_t stream, int il = -1, float* d_eb_z_out = nullptr) const;
    void launch_reduce_and_emit(const float* d_out_buf, const float* d_weights, float* d_dst_f32, int M, int top_k, int H, cudaStream_t stream, int il = -1) const;

    size_t        slot_bytes_  = 0;                          // V2: 10.03MB | V3: 6.78MB | MXFP4: 18.87MB
    MoePackFormat pack_format_ = MoePackFormat::kTieqV2Svq8; // hot-00.bin サイズから自動判定
    bool          is_tieq_v3_  = false;
    std::vector<uint8_t> h_exp_m_;
    uint8_t*             m_slot_m_ = nullptr;
    uint8_t*             d_slot_m_ = nullptr;
    bool                 hybrid_mode_       = false;
    int                  cur_il_            = 0;
    uint64_t             hybrid_mxfp4_mask_ = 0ull;
    std::vector<size_t>  layer_read_bytes_;
    bool is_layer_mxfp4(int il) const {
        if (hybrid_mode_ && il >= 0) return ((hybrid_mxfp4_mask_ >> il) & 1ull) != 0;
        return pack_format_ == MoePackFormat::kMxfp4Lossless;
    }
    int layer_fmt_override(int il) const {
        if (pack_format_ == MoePackFormat::kTieqV1Orig) return 7;
        if (pack_format_ == MoePackFormat::kTieq1x3Ql) return 6;
        if (pack_format_ == MoePackFormat::kTieq2StageSingle) return 5;
        if (!hybrid_mode_ || il < 0) return -1;
        return is_layer_mxfp4(il) ? 2 : 4;
    }

    TieqV1RuntimeArgs make_tqv1_args(int il) const {
        TieqV1RuntimeArgs a{};
        if (pack_format_ != MoePackFormat::kTieqV1Orig) return a;
        const int eff_il = (il >= 0 && il < cfg_.n_layers) ? il : 0;
        a.d_e8_lut      = d_tqv1_e8_lut_;
        a.d_slot_exp_id = d_slot_exp_id_;
        a.d_dn_sched    = d_tqv1_dn_sched_;
        a.d_h_f32       = d_tqv1_h_f32_;
        a.d_h_rot_h2    = d_tqv1_h_rot_h2_;
        a.gu_sched      = static_cast<int>(h_tqv1_gu_sched_[eff_il][0]) |
                          (static_cast<int>(h_tqv1_gu_sched_[eff_il][1]) << 8);
        return a;
    }

    // Original TIEQ v1 (Q_L * blockdiag(H_64) + exact DP {4b LM, 2b E8, 1b Sign}) state
    bool                 use_tieq_v1_orig_ = false;
    uint32_t*            d_tqv1_e8_lut_    = nullptr; // [56881] packed E_8 codebook (222 KiB)
    uint16_t*            d_tqv1_dn_sched_  = nullptr; // [40*384] packed (n4_dn | (n2_dn << 8))
    float*               d_tqv1_h_f32_     = nullptr; // [max_batch*top_k, 2304] SwiGLU intermediate
    __half2*             d_tqv1_h_rot_h2_  = nullptr; // [max_batch*top_k, 1152] H_64(h)
    uint8_t              h_tqv1_gu_sched_[64][2] = {};

    // Full TIEQ-Q (Q_L * blockdiag(H_512)) 40 層固有基底パック (INT8 Q_L^T + FP16 行スケール = 1.00 GiB)
    static constexpr uint32_t kTieqQlFileMagic = 0x314C5154u; // "TQL1"
    bool     use_tieq1x3_ql_  = false;
    uint8_t* d_ql_int8_base_  = nullptr; // 40 * (H*H INT8 + H FP16 scales)
    size_t   ql_layer_stride_ = 0;       // H*H + H*2 bytes/layer
    float*   d_x_ql_f32_      = nullptr; // [max_batch, H] Q_L^T @ x 出力スクラッチ
    float*   d_x_pm_raw_f32_  = nullptr; // [max_batch, H] PM6_Sim 事前回転スクラッチ

    // Rank-64 Gate/Up INT4 Eigen-Residual Bypass (25 MiB U_64 + 2.373 GiB residuals = 2.40 GiB)
    static constexpr uint32_t kTieqEb64FileMagic = 0x34364245u; // "EB64"
    bool      use_eb64_        = false;
    uint16_t* d_eb64_u_f16_    = nullptr; // [40, 64, 5120] FP16 top-64 eigenvectors
    uint8_t*  d_eb64_pool_     = nullptr; // [15360, 165888] packed INT4 residuals (indexed by il*E+eid)
    int32_t*  m_slot_exp_id_   = nullptr; // [n_total_slots] host-mapped slot -> il*E+eid
    int32_t*  d_slot_exp_id_   = nullptr; // GPU pointer to m_slot_exp_id_
    float*    d_eb64_z_        = nullptr; // [max_batch, 64] z = U_64^T @ x scratch
    float*    d_ooo_eb64_z_[kTieqMaxOooSlots] = {};

    // Stage-2 差分パック (ローカル SSD O_DIRECT + 414 MiB ゼロコピー ATS スクラッチ)
    bool             has_delta_              = false;
    bool             use_delta_pass_         = false;
    bool             delta_is_txdr_          = false;  // TIEQ1 + TXDR-TIEQ1 完全 Lossless 差分モード
    int              delta_txdr_prefix_mode_ = 0;      // 0=Full Lossless, 1=Tier2のみ, 2=Tier2+1
    int              perturb_mode_    = 0;
    int              perturb_l_start_ = 0;
    int              perturb_l_end_   = 39;
    float            perturb_strength_= 0.0f;
    int              perturb_sub_ff_  = 0; // 縮退行列プローブの有効ニューロン数 (0=全2304, >0=重要度上位sub_ffのみ)
    size_t           delta_slot_bytes_       = 0;      // 1 スロットあたりのバイト幅 (TXDR 時 ~13 MiB)
    std::vector<TxdrExpIdx> txdr_exp_idx_;             // [n_layers * n_experts] 240 KiB 索引表
    uint64_t         delta_layer_mask_       = ~0ull;
    std::vector<uint8_t> delta_expert_mask_;
    std::vector<int> delta_layer_fds_;
    bool             use_delta_tcp_ = false;
    std::string      delta_tcp_host_;
    int              delta_tcp_port_ = 0;
    int              delta_tcp_fds_[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    // Stage-2 TXDR デュアルパス補助 100GbE 経路 (SD_GPU_DELTA_SECONDARY=tcp://host:port)
    // ローカル NVMe (3/8) と Orchestra 100GbE (5/8) を並列駆動し 1 補正を ~300ms 帯へ短縮する。
    static constexpr int    kDeltaSecTcpWorkers    = 8;
    static constexpr size_t kDeltaDualSecShareMod8 = 5u;
    bool             use_delta_sec_tcp_ = false;
    std::string      delta_sec_tcp_host_;
    int              delta_sec_tcp_port_ = 0;
    int              delta_sec_tcp_fds_[kDeltaSecTcpWorkers] = {-1,-1,-1,-1,-1,-1,-1,-1};
    // Pass-1 (TIEQ1) ルータ履歴バッファ (40L x max_M x top_k = ~7.6 KiB, CPU 同期ゼロで GPU 内記録)
    int32_t*             d_pass1_top_ids_ = nullptr;
    int                  pass1_top_ids_m_ = 0;
    std::vector<int32_t> pass1_delta_hints_;
    bool                 pass1_delta_hints_valid_ = false;
    uint8_t*         d_delta_scratch_      = nullptr;
    size_t           delta_pool_bytes_     = 0;
    // true の場合、非 ATS 環境 (PCIe GPU) 向けに cudaHostRegister 済みのため解放前に cudaHostUnregister が必要
    bool             delta_host_registered_ = false;
    DeltaExpertJob*  m_delta_jobs_     = nullptr;
    DeltaExpertJob*  d_delta_jobs_     = nullptr;
    int32_t*         m_delta_top_ids_  = nullptr;
    double           stat_delta_io_ms_ = 0.0;
    uint64_t         stat_delta_exps_  = 0;
    uint64_t         stat_delta_hits_    = 0;
    uint64_t         stat_delta_la_hits_ = 0;
    uint64_t         stat_delta_la_sub_  = 0;
    int32_t*         m_delta_la_ids_     = nullptr;
    std::vector<int32_t> delta_la_inflight_;
    int              n_delta_res_slots_ = 0;
    int              delta_clock_hand_  = 0;
    std::vector<int32_t> delta_slot_table_;
    std::vector<int32_t> delta_owner_flat_;
    std::vector<uint8_t> delta_ref_bit_;
    std::vector<uint8_t> delta_seen_cnt_;
    bool   all_resident_  = false; // 全エキスパート 100% 常駐（miss=0 確定 -> GPU 間接起動・同期ゼロ）

    // hot-00..39.bin のファイル記述子（ローカル NVMe O_DIRECT 用）
    std::vector<int> layer_fds_;

    // 100GbE TCP 直接ストリーミング（--pack-dir tcp://host:port 時のみ有効）
    bool        use_tcp_pack_ = false;
    std::string tcp_host_;
    int         tcp_port_ = 0;
    int         tcp_worker_fds_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    // デュアルパス分散 SSD 読込 (SD_GPU_SECONDARY_PACK=tcp://host:port):
    // ローカル Gen4 NVMe (io_uring 4.9 GiB/s) と Orchestra 100GbE 16本 TCP (6.9 GiB/s) を同時並列駆動!
    static constexpr int kSecTcpWorkers = 16;
    bool        use_sec_tcp_ = false;
    std::string sec_tcp_host_;
    int         sec_tcp_port_ = 0;
    int         sec_tcp_fds_[kSecTcpWorkers] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};

    // GPU/UMA 常駐プール（0..n_resident_slots-1 が常駐、その後ろ kTieqScratchMissSlots 個が miss 用）
    // GB10 等 ATS 対応 GPU では mmap(MAP_ANONYMOUS) を直接参照し、
    // 非 ATS の PCIe GPU (RTX 3090/4090/5090/H100 等) では cudaHostRegisterMapped でゼロコピー共有する。
    uint8_t* d_pool_base_          = nullptr;
    size_t   pool_bytes_           = 0;
    bool     pool_host_registered_ = false;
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
        bool is_delta = false;
    };
    struct LaScratchSlot {
        int layer = -1;
        int eid   = -1;
        bool inflight = false;
    };
    LaScratchSlot           la_scratch_[2][kTieqLaScratchPerBank];
    LaScratchSlot           delta_la_scratch_[kTieqDeltaLaBanks][kTieqDeltaLaPerBank] = {};
    std::mutex              la_mu_;
    std::condition_variable la_cv_;
    std::condition_variable la_done_cv_;
    std::deque<IoJob>       fg_queue_;
    std::deque<IoJob> sec_fg_queue_;
    std::deque<IoJob> sec_la_queue_;
    std::condition_variable sec_cv_;
    std::vector<std::thread> sec_tcp_workers_;
    std::deque<IoJob>       delta_sec_fg_queue_;
    std::deque<IoJob>       delta_sec_la_queue_;
    std::condition_variable delta_sec_cv_;
    std::vector<std::thread> delta_sec_workers_;
    uint64_t    sec_la_rr_ = 0;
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
    bool                    use_io_uring_    = false;
    int                     uring_wake_fd_   = -1;
    int                     la_min_votes_    = 1;
    int                     la_max_emit_     = kTieqMaxLaPerLayer;
    double                  hotm_pin_frac_   = 0.25;
    std::vector<std::thread> la_workers_;
    void complete_io_job(const IoJob& job, bool ok);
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

        const bool has_nvme_wait = (!read_mis.empty() || !inflight_mis.empty());
        if (enable_lookahead_ && !debug_no_evict_ && eff_M <= kGpuFusedMaxM && il + 1 < cfg_.n_layers &&
            (has_nvme_wait || (il + 1) >= m2_hit_from_layer_)) {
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
        const bool next_is_delta = (use_delta_pass_ && has_delta_ && (il + 1 < cfg_.n_layers) && ((delta_layer_mask_ >> (il + 1)) & 1ull));
        if (M <= kGpuFusedMaxM && il + 1 < cfg_.n_layers &&
            (next_is_delta || (enable_lookahead_ && !debug_no_evict_ && (il + 1) >= m2_hit_from_layer_))) {
            finish_stage_emit_hit_only_moe(M, d_spec_hit_moe_, stream);
            if (spec_la_fn(d_spec_hit_moe_, il + 1)) {
                if (next_is_delta) {
                    cudaMemcpyAsync(m_delta_la_ids_, d_la_top_ids_,
                                    static_cast<size_t>(M * cfg_.n_experts_used) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream);
                }
                cudaEventRecord(ev_spec_la_, stream);
                cudaEventSynchronize(ev_spec_la_);
                if (next_is_delta) {
                    enqueue_delta_la_from_host(il + 1, M);
                } else {
                    finish_stage_enqueue_doorbell_la(il);
                }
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
    if (use_delta_pass_ && has_delta_ && ((delta_layer_mask_ >> il) & 1ull)) {
        return forward_layer_2stage_delta(
            il, d_gate_inp_w, d_exp_bias, d_x_norm_f32, d_moe_out_f32,
            M, clamp_limit, stream, std::forward<OverlapFn>(overlap_shexp_fn),
            std::forward<SpecLaFn>(spec_la_fn));
    }
    if (M <= kGpuFusedMaxM) {
        if (!forward_decode_gpu_driven_begin(il, d_gate_inp_w, d_exp_bias, d_x_norm_f32, M, clamp_limit, stream)) {
            return false;
        }
        // Pass-1 (非変調) のルータ Top-K を GPU 内で非同期記録 (ホスト同期ゼロ, TXDR 発火時の層間先読みに利用)
        if (has_delta_ && !use_delta_pass_ && perturb_mode_ == 0 && d_pass1_top_ids_ != nullptr && M <= kGpuFusedMaxM) {
            pass1_top_ids_m_ = M;
            const size_t stride = static_cast<size_t>(kGpuFusedMaxM) * static_cast<size_t>(cfg_.n_experts_used);
            cudaMemcpyAsync(
                d_pass1_top_ids_ + static_cast<size_t>(il) * stride,
                d_top_ids_,
                static_cast<size_t>(M) * static_cast<size_t>(cfg_.n_experts_used) * sizeof(int32_t),
                cudaMemcpyDeviceToDevice, stream);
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

template <typename OverlapFn, typename SpecLaFn>
bool TieqSvq8MoeEngine::forward_layer_2stage_delta(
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

    const int E = cfg_.n_experts;
    const int H = cfg_.n_embd;
    const int top_k = cfg_.n_experts_used;
    const int total_pairs = M * top_k;

    // 1) GPU ルータ + Top-K ホスト非同期コピー
    launch_gpu_router_topk(d_x_norm_f32, d_gate_inp_w, d_exp_bias,
                           d_top_ids_, d_top_weights_,
                           M, E, H, top_k,
                           cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream);
    cudaMemcpyAsync(m_delta_top_ids_, d_top_ids_,
                    static_cast<size_t>(total_pairs) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(ev_doorbell_, stream);

    // 2) 入力 FWHT64 + 出力ゼロ初期化 + Shared Expert を先行投入
    launch_prepare_input_h2(d_x_norm_f32, d_x_rot_h2_, M, H, stream, il);
    cudaMemsetAsync(d_out_rot_, 0, static_cast<size_t>(total_pairs) * H * sizeof(float), stream);
    overlap_shexp_fn();

    cudaEventSynchronize(ev_doorbell_);

    // 3) 全ユニークエキスパート抽出
    std::vector<int> all_uniq_eids;
    std::vector<std::vector<int>> all_pairs_by_u;
    all_uniq_eids.reserve(static_cast<size_t>(std::min(E, total_pairs)));
    std::vector<int> eid_to_u(static_cast<size_t>(E), -1);
    for (int p = 0; p < total_pairs; ++p) {
        const int e = m_delta_top_ids_[p];
        if (e < 0 || e >= E) continue;
        int idx = eid_to_u[static_cast<size_t>(e)];
        if (idx < 0) {
            idx = static_cast<int>(all_uniq_eids.size());
            eid_to_u[static_cast<size_t>(e)] = idx;
            all_uniq_eids.push_back(e);
            all_pairs_by_u.emplace_back();
        }
        all_pairs_by_u[static_cast<size_t>(idx)].push_back(p);
    }

    // 4) Hit-First 分類: RAM常駐ヒット / M2先読み完了ヒット / M2先読み進行中 / 新規SSDミス
    const auto tio0 = std::chrono::steady_clock::now();
    std::vector<int> hit_eids, hit_slots;
    std::vector<std::vector<int>> hit_pairs;
    std::vector<int> la_wait_eids, la_wait_slots;
    std::vector<std::vector<int>> la_wait_pairs;
    std::vector<int> miss_eids;
    std::vector<std::vector<int>> miss_pairs;

    const int la_bank = il % kTieqDeltaLaBanks;
    const int la_slot_base = n_delta_res_slots_ + kTieqDeltaScratchSlots + la_bank * kTieqDeltaLaPerBank;
    {
        std::lock_guard<std::mutex> lk(la_mu_);
        for (size_t u = 0; u < all_uniq_eids.size(); ++u) {
            const int eid = all_uniq_eids[u];
            const int flat = il * E + eid;
            if (!delta_expert_mask_.empty() && delta_expert_mask_[static_cast<size_t>(flat)] == 0) {
                hit_eids.push_back(eid);
                hit_slots.push_back(-1);
                hit_pairs.push_back(all_pairs_by_u[u]);
                continue;
            }
            const int dsl = (n_delta_res_slots_ > 0) ? delta_slot_table_[static_cast<size_t>(flat)] : -1;
            if (dsl >= 0) {
                if (delta_ref_bit_[static_cast<size_t>(dsl)] < 3) ++delta_ref_bit_[static_cast<size_t>(dsl)];
                ++stat_delta_hits_;
                hit_eids.push_back(eid);
                hit_slots.push_back(dsl);
                hit_pairs.push_back(all_pairs_by_u[u]);
                continue;
            }
            // M2 Stage-2 先読みスクラッチバンク確認！
            int found_la = -1;
            bool is_inflight = false;
            for (int bi = 0; bi < kTieqDeltaLaPerBank; ++bi) {
                if (delta_la_scratch_[la_bank][bi].layer == il && delta_la_scratch_[la_bank][bi].eid == eid) {
                    found_la = la_slot_base + bi;
                    is_inflight = delta_la_scratch_[la_bank][bi].inflight;
                    break;
                }
            }
            if (found_la >= 0) {
                ++stat_delta_la_hits_;
                ++stat_delta_hits_;
                if (!is_inflight) {
                    hit_eids.push_back(eid);
                    hit_slots.push_back(found_la);
                    hit_pairs.push_back(all_pairs_by_u[u]);
                } else {
                    la_wait_eids.push_back(eid);
                    la_wait_slots.push_back(found_la);
                    la_wait_pairs.push_back(all_pairs_by_u[u]);
                }
                continue;
            }
            // Prefill (M > 16) TTFT Turbo: SD_GPU_DELTA_PREFILL_RAM_ONLY=1 なら未キャッシュ差分は Stage-1 RAM で即通し
            // (デコード/検証 M <= 16 は常に 100% フル 2-Stage 3.062 bpw 実行!)
            static const bool kPrefillRamOnly = (std::getenv("SD_GPU_DELTA_PREFILL_RAM_ONLY") != nullptr &&
                                                 std::getenv("SD_GPU_DELTA_PREFILL_RAM_ONLY")[0] == '1');
            if (kPrefillRamOnly && M > 16) {
                hit_eids.push_back(eid);
                hit_slots.push_back(-1);
                hit_pairs.push_back(all_pairs_by_u[u]);
                continue;
            }
            miss_eids.push_back(eid);
            miss_pairs.push_back(all_pairs_by_u[u]);
        }
    }

    // 5A) RAM ヒット分を最優先で GPU 投入（この裏で新規 SSD ミスの読込を完全並列化！）
    int cur_job_half = 0;
    if (!hit_eids.empty()) {
        launch_2stage_delta_buckets(il, M, clamp_limit, stream, hit_eids, hit_slots, hit_pairs, cur_job_half);
        cur_job_half ^= 1;
    }

    // 5B) ダブルバッファ 2-Bank (各 32 枠) で未キャッシュ SSD ミスを並列読込。
    //     デュアルパス有効時は 5/8 を Orchestra 100GbE、3/8 をローカル NVMe へ分散し、
    //     空きワーカーで同時に次層 (il+1) の Pass-1 ヒントを裏バンクへ先読みする。
    constexpr size_t kHalfBank = static_cast<size_t>(kTieqDeltaScratchSlots / 2);  // 32 slots/bank
    const size_t n_chunks = (miss_eids.size() + kHalfBank - 1u) / kHalfBank;
    bool next_la_queued = false;
    auto maybe_queue_next_pass1_la = [&]() {
        if (next_la_queued) return;
        if (pass1_delta_hints_valid_ && (il + 1 < cfg_.n_layers) && ((delta_layer_mask_ >> (il + 1)) & 1ull)) {
            enqueue_delta_la_ids(il + 1, pass1_delta_hints_.data() + static_cast<size_t>(il + 1) * static_cast<size_t>(top_k), top_k);
            next_la_queued = true;
        }
    };
    for (size_t b = 0; b < n_chunks; ++b) {
        const size_t c0 = b * kHalfBank;
        const size_t cnt = std::min(kHalfBank, miss_eids.size() - c0);
        const int bank_slot0 = n_delta_res_slots_ + static_cast<int>(b & 1u) * static_cast<int>(kHalfBank);
        if (b >= 2 || (b >= 1 && !hit_eids.empty())) {
            cudaStreamSynchronize(stream);
        }

        std::vector<int> c_eids(miss_eids.begin() + c0, miss_eids.begin() + c0 + cnt);
        std::vector<std::vector<int>> c_pairs(miss_pairs.begin() + c0, miss_pairs.begin() + c0 + cnt);
        std::vector<int> c_slots(cnt, -1);
        std::vector<std::pair<int,int>> newly_admitted;
        int n_read = 0;
        int n_loc_read = 0;
        int n_sec_read = 0;
        {
            std::lock_guard<std::mutex> lk(la_mu_);
            int scratch_next = bank_slot0;
            for (size_t u = 0; u < cnt; ++u) {
                const int eid = c_eids[u];
                const int flat = il * E + eid;
                int target_sl = -1;
                if (n_delta_res_slots_ > 0 && M <= 96) {
                    if (delta_seen_cnt_[static_cast<size_t>(flat)] < 255) ++delta_seen_cnt_[static_cast<size_t>(flat)];
                    if (delta_seen_cnt_[static_cast<size_t>(flat)] >= 2) {
                        const int pinned = n_delta_res_slots_ / 2;
                        const int dyn = n_delta_res_slots_ - pinned;
                        if (dyn > 0) {
                            if (delta_clock_hand_ < pinned || delta_clock_hand_ >= n_delta_res_slots_) delta_clock_hand_ = pinned;
                            for (int tries = 0; tries < dyn * 4; ++tries) {
                                const int c = delta_clock_hand_;
                                delta_clock_hand_ = pinned + ((c - pinned + 1) % dyn);
                                const int owner = delta_owner_flat_[static_cast<size_t>(c)];
                                if (owner >= 0 && (owner / E) == il) continue;
                                if (delta_ref_bit_[static_cast<size_t>(c)] > 0) {
                                    --delta_ref_bit_[static_cast<size_t>(c)];
                                    continue;
                                }
                                if (owner >= 0) delta_slot_table_[static_cast<size_t>(owner)] = -1;
                                delta_owner_flat_[static_cast<size_t>(c)] = flat;
                                delta_ref_bit_[static_cast<size_t>(c)] = 1;
                                target_sl = c;
                                newly_admitted.push_back({flat, c});
                                break;
                            }
                        }
                    }
                }
                if (target_sl < 0) target_sl = scratch_next++;
                c_slots[u] = target_sl;
                const IoJob fj{il, eid, target_sl, false, false, -1, -1, -1, 0, 0, true};
                if (use_delta_sec_tcp_ && ((u % 8u) < kDeltaDualSecShareMod8)) {
                    delta_sec_fg_queue_.push_back(fj);
                    ++n_sec_read;
                } else {
                    fg_queue_.push_back(fj);
                    ++n_loc_read;
                }
                ++n_read;
            }
            fg_pending_ += n_read;
        }
        if (n_loc_read > 0) la_cv_.notify_all();
        if (n_sec_read > 0) delta_sec_cv_.notify_all();
        // 現層 FG 投入直後に次層 (il+1) を別バンクへ先読み投入し、層境界の待ちバブルを消す。
        if (b == 0) maybe_queue_next_pass1_la();
        if (n_read > 0) {
            std::unique_lock<std::mutex> lk(la_mu_);
            la_done_cv_.wait(lk, [this]() { return fg_pending_ == 0; });
            for (const auto& kv : newly_admitted) {
                delta_slot_table_[static_cast<size_t>(kv.first)] = kv.second;
            }
        }
        launch_2stage_delta_buckets(il, M, clamp_limit, stream, c_eids, c_slots, c_pairs, cur_job_half);
        cur_job_half ^= 1;
    }
    maybe_queue_next_pass1_la();

    // 5C) 進行中だった先読みエキスパートの完了待ち＋実行
    //     同期不変条件: m_delta_jobs_ / d_delta_jobs_ は 2 面バッファのため、
    //     5A (hit) と 5B (miss) の両面を使った直後に 5C が 0 面を再利用する場合は
    //     GPU 側の旧 0 面読取完了を待ってから上書きする（競合防止）。
    if (!la_wait_eids.empty()) {
        std::unique_lock<std::mutex> lk(la_mu_);
        la_done_cv_.wait(lk, [&]() {
            for (int bi = 0; bi < kTieqDeltaLaPerBank; ++bi) {
                if (delta_la_scratch_[la_bank][bi].layer == il && delta_la_scratch_[la_bank][bi].inflight) return false;
            }
            return true;
        });
        lk.unlock();
        if (!hit_eids.empty() && n_chunks > 0) {
            cudaStreamSynchronize(stream);
        }
        launch_2stage_delta_buckets(il, M, clamp_limit, stream, la_wait_eids, la_wait_slots, la_wait_pairs, cur_job_half);
    }
    // 同期不変条件: 次層以降がスクラッチ枠や la_bank (il & 1) を上書きする前に GPU 読取完了を保証する。
    if (n_chunks > 0 || !la_wait_eids.empty() || !hit_eids.empty()) {
        cudaStreamSynchronize(stream);
    }

    stat_delta_io_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
    stat_delta_exps_  += static_cast<uint64_t>(all_uniq_eids.size());

    launch_reduce_and_emit(d_out_rot_, d_top_weights_, d_moe_out_f32, M, top_k, H, stream, il);

    // 6) Pass-1 先読み未使用時のみ、従来の M2 次層先読みをフォールバック実行する。
    if (!next_la_queued && M <= kGpuFusedMaxM && (il + 1 < cfg_.n_layers) && ((delta_layer_mask_ >> (il + 1)) & 1ull)) {
        if (spec_la_fn(d_moe_out_f32, il + 1)) {
            cudaMemcpyAsync(m_delta_la_ids_, d_la_top_ids_,
                            static_cast<size_t>(M * top_k) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(ev_spec_la_, stream);
            cudaEventSynchronize(ev_spec_la_);
            enqueue_delta_la_from_host(il + 1, M);
        }
    }
    return true;
}

}  // namespace sd_gpu
