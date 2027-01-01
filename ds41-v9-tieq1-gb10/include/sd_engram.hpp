// ============================================================================
// sd_engram.hpp
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 の Engram 層（blk.1 / blk.14）をプラガブルな 3 モードで提供する:
//       * kTable (既定): GGUF 内の巨大 Q2_K engram_embd を 2-way キャッシュ＋pread で
//         忠実参照し、engram_wkv + signed-sqrt ゲート加算を実行（llama.cpp 完全一致）。
//       * kOff   (opt-in): Engram 寄与をスキップ（アブレーション検証用）。
//       * kVecFn (opt-in): SSD 64 GB テーブルを連続 GPU ベクトル関数 f_θ(x_hc, e_0..e_3)
//         に置き換えて直接残差予測する（SSD I/O ゼロ・高速化研究用）。
//
// ここでは扱わないこと (Out of Scope):
//   - Attention / KV Cache（sd_attention.cu）および TIEQ-v2 MoE（sd_tieq_moe.cu）。
// ============================================================================
#pragma once

#include "sd_config.hpp"
#include "sd_dense_kernels.cuh"
#include "sd_gguf.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace sd_gpu {

enum class EngramMode {
    kTable = 0,   // 既定: GGUF テーブル忠実参照（Gate-1 一致）
    kOff   = 1,   // アブレーション: Engram なし
    kVecFn = 2,   // GPU 常駐ベクトル関数でテーブル置換
};

EngramMode parse_engram_mode_from_env();

// GPU 常駐ベクトル関数 f_θ の重み（1 Engram 層分、.vecfn バイナリからロード）
// 構造:
//   h_in  = RMSNorm(mean_hc(x_hc)) [H]
//   z     = SiLU(W_in @ h_in + sum_{s=0..3} W_tok[s] @ e(t_{i-s}) + b_z)  [R]
//   delta = W_out @ z  [H]
//   gate  = sigmoid(W_gate @ z + b_g) [4]
//   x_hc[c] += delta * gate[c]
struct EngramVecFnWeights {
    int rank = 0;
    int hidden_dim = 0;
    int max_ngram = 0;
    half* d_w_in   = nullptr;  // [rank, hidden_dim]
    half* d_w_tok  = nullptr;  // [max_ngram, rank, hidden_dim]
    float* d_b_z   = nullptr;  // [rank]
    half* d_w_out  = nullptr;  // [hidden_dim, rank]
    float* d_w_gate = nullptr; // [kHcStreamCount, rank]
    float* d_b_gate = nullptr; // [kHcStreamCount]

    bool valid() const { return rank > 0 && d_w_in != nullptr && d_w_out != nullptr; }
    void free_all();
    ~EngramVecFnWeights() { free_all(); }
};

class Ds41EngramEngine {
public:
    Ds41EngramEngine() = default;
    ~Ds41EngramEngine();

    Ds41EngramEngine(const Ds41EngramEngine&) = delete;
    Ds41EngramEngine& operator=(const Ds41EngramEngine&) = delete;

    // 初期化: GGUF メタ情報から blk.1 / blk.14 の backing file を開き、
    // 各層 cache_mb_per_layer MiB の 2-way キャッシュと GPU ワーク領域を確保する。
    bool init(const GgufGpuStore& store,
              EngramMode mode,
              int max_batch_tokens,
              int cache_mb_per_layer = 64);

    // 任意: kVecFn モード用の重みファイル (.vecfn) を読み込む
    bool load_vecfn_weights(const std::string& vecfn_path);

    // 指定層 il が Engram 対象ならインデックス (0, 1, ...) を返し、対象外なら -1
    int engram_index(int il) const;

    EngramMode mode() const { return mode_; }

    // Layer 0 開始前に blk.1 / blk.14 両層の Engram ミス行を 16 並列バックグラウンド先読み！
    // (USB SSD の 0.6ms/op ランダム読込を FADV_RANDOM + 16 並列 + Layer 0..13 演算と完全隠蔽)
    void prefetch_for_forward(
        const std::vector<int32_t>& token_history,
        const std::vector<int32_t>& h_positions);

    // 進行中の Engram 先読み I/O をすべて完了待ちする
    void drain_prefetch();

    // 1 Engram 層を適用して d_x_hc [M, 4, H] をインプレース更新する。
    // token_history: シーケンス先頭から現在バッチ末尾までの全トークン ID（pos_arr[m] で参照）。
    bool apply_layer(
        int eg_idx,
        const GgufGpuStore& store,
        const std::vector<int32_t>& token_history,
        const std::vector<int32_t>& h_positions,
        float* d_x_hc,                  // [M, 4, H] (in/out)
        const void* d_tok_embd_q8_0,    // kVecFn 用（nullable if !kVecFn）
        cudaStream_t stream);

    // 統計取得
    uint64_t cache_hits() const { return cache_hits_; }
    uint64_t cache_misses() const { return cache_misses_; }
    double   wait_io_ms() const { return wait_io_ms_; }
    void     reset_stats() { cache_hits_ = 0; cache_misses_ = 0; wait_io_ms_ = 0.0; }

private:
    struct LayerTable {
        int layer_id      = -1;
        int fd            = -1;
        uint64_t file_off = 0;
        int64_t row_bytes = 0;
        int64_t key_len   = 0;
        int64_t n_rows    = 0;
        GgmlType type     = GgmlType::kQ2_K;

        // 2-way set-associative in-RAM cache
        int64_t n_sets    = 0;
        std::vector<int32_t> tag;     // [n_sets * 2]
        std::vector<uint8_t> victim;  // [n_sets]
        std::vector<uint8_t> data;    // [n_sets * 2 * row_bytes]

        // 密 GPU テンソル参照（store が所有）
        const GpuTensorView* wkv   = nullptr;
        const GpuTensorView* wk    = nullptr;
        const GpuTensorView* wq    = nullptr;
        const GpuTensorView* wgate = nullptr;  // 新版 llama.cpp (DeepseekV41Model): 結合済み engram_gate (F32/BF16)

        EngramVecFnWeights vecfn;
    };

    void compute_row_ids(int eg_idx,
                         const std::vector<int32_t>& token_history,
                         const std::vector<int32_t>& h_positions,
                         std::vector<int32_t>& out_row_ids) const;
    void fetch_rows_f32(LayerTable& lt, const std::vector<int32_t>& row_ids, float* out_f32);
    void io_worker_loop();

    ModelConfig cfg_;
    EngramMode mode_ = EngramMode::kTable;
    int max_batch_   = 0;
    std::vector<LayerTable> tables_;

    // GPU 作業バッファ（所有権: このクラス）
    float*     d_emb_f32_   = nullptr;  // [max_batch, n_cols * key_len]
    BlockQ8_1* d_emb_q8_1_  = nullptr;  // [max_batch, (n_cols * key_len)/32]
    float*     d_kv_out_    = nullptr;  // [max_batch, (4+1) * H]
    float*     h_emb_pinned_= nullptr;  // cudaHostAlloc ピン留め転送バッファ（非同期転送ストールゼロ）

    // 16 スレッド常駐バックグラウンド Engram I/O プール（100% ビット完全一致・ゼロ競合）
    static constexpr int kEngramIoWorkers = 16;
    struct IoJob {
        int      eg_idx;
        int      fd;
        uint8_t* dst;
        int64_t  row_bytes;
        off_t    offset;
    };
    struct MissInsert {
        size_t  req_idx;
        int32_t rid;
    };
    std::mutex               io_mu_;
    std::condition_variable  io_cv_;
    std::condition_variable  io_done_cv_;
    std::deque<IoJob>        io_queue_;
    std::vector<int>         pending_by_eg_;
    bool                     io_stop_ = false;
    std::vector<std::thread> io_workers_;

    // 層別の先読み受信バッファ（各ジョブが独立オフセットへ書込→データ競合ゼロ）
    std::vector<bool>                   pf_active_;
    std::vector<size_t>                 pf_n_req_;
    std::vector<std::vector<uint8_t>>   pf_raw_;
    std::vector<std::vector<MissInsert>> pf_unique_misses_;
    std::vector<std::vector<std::pair<size_t, size_t>>> pf_dup_copies_;

    uint64_t cache_hits_   = 0;
    uint64_t cache_misses_ = 0;
    double   wait_io_ms_   = 0.0;
};

}  // namespace sd_gpu
