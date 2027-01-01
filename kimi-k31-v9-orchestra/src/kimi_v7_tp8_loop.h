// ============================================================================
// [STRICTLY INTERNAL — DO NOT PUBLISH]
// KISNnoichigeki V7 — Wave V7-B (#1): Independent C++ 93-Layer TP8 Single-Loop
// Orchestrator Public C ABI Header (`libkimi_v7_tp8_loop.so`)
// ============================================================================
// 責務 (Responsibility):
//   - Python 側の 93 層 ctypes 往復・ページ可能 NumPy 配列による 276 回/ステップの
//     同期ステージング DMA ストール・`T > 16` プリフィル時の Python ThreadPool
//     フォールバックを排除する、独立 C++17 シングルループ・オーケストレータの C ABI を定義する。
//   - `libkimi_v7_v100_spine_tp8.so` にも `libkimi_v7_moe.so` にもリンクせず、
//     CUDA ヘッダにも一切依存しない「関数ポインタテーブル方式 (`KimiTp8LoopSpineApi` /
//     `KimiTp8LoopMoeApi`)」を採用する。これにより将来の Spine v3 (NVFP4) や 11xV100、
//     さらにはローカル Mac CPU モックでもリコンパイルなしで同一 C++ 経路を実行できる。
//   - 実行時 `dlsym(RTLD_DEFAULT, "cudaHostRegister")` により 256 B 整列 DMA バッファを
//     自動ピン留め登録し、CUDA 未ロード環境 (CPU テスト等) では通常メモリへ安全フォールバックする。
//   - `kimi_v7_fast_proto.py::select_nozo_routed_experts` とビット厳密一致する C++ ルータ、
//     および `kimi_v7_neural_scout.py::score_layer_cold_candidates` と厳密一致する
//     ゼロコールバック内蔵 Neural Scout コレクタを提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネルの実装・コンパイル (`kimi_v7_v100_spine_tp8.cu` / `kimi_v7_moe_runtime.cu` が担当)。
//   - safetensors 読み込み・トークナイザ・LM Head 実行・HTTP サーバ。
// ============================================================================

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- モデル・バッファ・境界定数（単位付き） ----
// Kimi-K3.1-Pro (2.78T) 固有のモデル寸法 (`kimi_v7_inference_proto.py` / `kimi_v7_v100_spine_tp8.h` と厳密整合)
static const int32_t  kTp8LoopNumLayersTotal       = 93;    // 全層数 L00..L92 [layers]
static const int32_t  kTp8LoopNumExpertsTotal      = 896;   // 総エキスパート数 [experts]
static const int32_t  kTp8LoopMaxExperts           = 896;   // 静的配列上限エキスパート数 [experts]
static const int32_t  kTp8LoopHiddenDim            = 7168;  // Spine 隠れ次元 [elements]
static const int32_t  kTp8LoopLatentDim            = 3584;  // MoE 潜在次元 [elements]
static const int32_t  kTp8LoopMaxStepTokens        = 32;    // TP8 単一ステップ最大トークン数 [tokens]
static const int32_t  kTp8LoopMaxMoeSubbatchTokens = 16;    // `kimi_v7_moe_multi_gpu_forward` 最大トークン数 [tokens]
static const int32_t  kTp8LoopMaxActiveK           = 16;    // Top-K 最大アクティブエキスパート数 [experts/token]
static const int32_t  kTp8LoopMaxMoeGpus           = 16;    // MoE プール最大 GPU 数 [gpus]
static const int32_t  kTp8LoopMaxTreeNodes         = 16;    // Adaptive Tree 最大ノード数 (`kKimiTreeMaxNodes`) [nodes]
static const size_t   kTp8LoopBufferAlignBytes     = 256u;  // ピン留め DMA バッファ整列幅 [bytes]
static const float    kTp8LoopMaskedScoreFloor     = -1e30f; // 無効候補マスク下限スコア (`kNozoMaskedScoreFloor`)
static const float    kTp8LoopRouteNormEps         = 1e-12f; // ルーティング重み正規化ゼロ割防止下限
static const float    kTp8LoopScoutStdEps          = 1e-6f;  // Neural Scout 標準偏差下限 (`kScoutStdEpsilon`)
static const float    kTp8LoopScoutProbDenomEps    = 1e-20f; // Neural Scout 確率正規化下限 (`kScoutProbDenomEpsilon`)
static const uint32_t kTp8LoopPrefetchSq2Fadvise   = (1u << 0) | (1u << 2);  // SQ2 + posix_fadvise(WILLNEED)
static const int32_t  kTp8LoopBgQueueCapacity      = 512;    // 裏 I/O 先読みリングキュー最大ジョブ数 (92層x3ホップ+スカウト収容) [jobs]
static const int32_t  kTp8LoopBgMaxExpsPerJob      = 64;     // 1 ジョブ (1 層) あたり最大先読みエキスパート数 [experts]
static const size_t   kTp8LoopBgMaxPathBytes       = 512u;   // 値コピー保持する `sq2_path` 最大長 (NUL 含む) [bytes]
static const int32_t  kTp8LoopNeuralLinkMaxHops    = 3;      // 層間 NeuralLink 先読みホップ上限 (`L+1..L+3`) [layers]

// ---- `kimi_v7_dspark_export.h::KisnTreeVerifyPlan` とバイナリ完全一致する CUDA 非依存構造体 ----
// (sizeof == 228 bytes, align == 4 bytes; 呼び出し側が構築して読み取り専用参照を渡す)
struct KimiTp8LoopTreeVerifyPlan {
    int32_t  n_nodes;
    int32_t  token_ids[16];
    int32_t  parent_idx[16];
    int32_t  pos_offset[16];
    uint16_t ancestor_mask[16];
};

// ---- Spine (TP8) 関数ポインタテーブル (`kimi_v7_v100_spine_tp8.h` と厳密一致) ----
// 所有権: `spine_handle` の所有権は呼び出し側 (Python `Tp8SpineBridge`) が保持し、本ライブラリは破棄しない。
typedef int32_t (*KimiTp8BeginStepFn)(
    void* handle,
    const float* h_embed_host,
    int32_t n_tok,
    int32_t anchor_token_id);

typedef int32_t (*KimiTp8RecordAuxSlotFn)(
    void* handle,
    int32_t aux_slot);

typedef int32_t (*KimiTp8KdaLayerStepFn)(
    void* handle,
    int32_t layer_idx,
    int32_t save_snapshot);

typedef int32_t (*KimiTp8KdaLayerTreeStepFn)(
    void* handle,
    int32_t layer_idx,
    const void* tree_plan);

typedef int32_t (*KimiTp8DsaLayerStepFn)(
    void* handle,
    int32_t layer_idx,
    int32_t is_export_layer,
    int32_t anchor_token_id);

typedef int32_t (*KimiTp8DsaLayerTreeStepFn)(
    void* handle,
    int32_t layer_idx,
    const void* tree_plan,
    int32_t is_export_layer);

typedef int32_t (*KimiTp8DenseMlpStepFn)(
    void* handle,
    int32_t layer_idx);

typedef int32_t (*KimiTp8MoePreStepFn)(
    void* handle,
    int32_t layer_idx,
    float* out_r_logits_host,
    float* out_x_lat_host,
    int32_t launch_shared_async);

typedef int32_t (*KimiTp8MoePostStepFn)(
    void* handle,
    int32_t layer_idx,
    const float* y_lat_host,
    int32_t add_cached_shared);

typedef int32_t (*KimiTp8FinalizeHiddenFn)(
    void* handle,
    float* out_h_normed_host,
    int32_t last_token_only);

struct KimiTp8LoopSpineApi {
    void*                     spine_handle;
    KimiTp8BeginStepFn        begin_step;
    KimiTp8RecordAuxSlotFn    record_aux_hidden_slot;   // NULL 許容 (custom_aux 未使用時)
    KimiTp8KdaLayerStepFn     kda_layer_step;
    KimiTp8KdaLayerTreeStepFn kda_layer_tree_step;      // NULL 許容 (tree_plan 未使用時)
    KimiTp8DsaLayerStepFn     dsa_layer_step;
    KimiTp8DsaLayerTreeStepFn dsa_layer_tree_step;      // NULL 許容 (tree_plan 未使用時)
    KimiTp8DenseMlpStepFn     dense_mlp_step;
    KimiTp8MoePreStepFn       moe_pre_step;
    KimiTp8MoePostStepFn      moe_post_step;
    KimiTp8FinalizeHiddenFn   finalize_hidden;          // NULL 許容 (run_lm_head == 0 時)
};

// ---- MoE ランタイム関数ポインタテーブル (`kimi_v7_moe_runtime.cu` と厳密一致) ----
// 所有権: 各 MoE GPU ハンドルは呼び出し側 (`MultiGpuMoePool` / `Gpu4MoeBridge`) が所有する。
typedef int32_t (*KimiMoeMultiGpuForwardFn)(
    void* const* handles,
    int32_t n_gpus,
    const int32_t* owner_lut,
    const char* sq2_path,
    const char* fine_path,
    const float* x_lat,
    const int32_t* exp_ids,
    const float* route_w,
    int32_t n_tok,
    int32_t top_k,
    int32_t m_active,
    float* y_out,
    double* out_max_sq2_ms,
    double* out_max_fine_ms,
    double* out_max_gpu_ms,
    int32_t* out_total_unique_experts);

typedef int32_t (*KimiMoeSingleGpuForwardFn)(
    void* handle,
    const char* sq2_path,
    const char* fine_path,
    const float* x_lat,
    const int32_t* exp_ids,
    const float* route_w,
    float* y_lat_out,
    int32_t n_tokens,
    int32_t k_active,
    int32_t m_active,
    double* out_stats_ms);

typedef int32_t (*KimiMoeGetLayerHotBitmapFn)(
    void* handle,
    int32_t layer_idx,
    uint8_t* out_bitmap_896);

typedef int32_t (*KimiMoeEvictLayerPagecacheFn)(
    void* moe_handle,
    int32_t layer_idx);

typedef int32_t (*KimiMoePrefetchHintFn)(
    void* moe_handle,
    int32_t layer_idx,
    const int32_t* expert_ids,
    int32_t n_experts,
    const int32_t* neuron_ids,
    int32_t n_neurons_per_exp,
    uint32_t flags);

// 純 CPU (CUDA 呼出ゼロ) で指定層・指定エキスパート群の SQ2 ペイロードを
// HostDramSq2Cache へ先読みステージする関数ポインタ (`kimi_v7_moe_warm_dram_sq2_layer` 厳密一致)。
typedef int32_t (*KimiMoeWarmDramSq2LayerFn)(
    void* handle,
    const char* sq2_path,
    int32_t layer_idx,
    const int32_t* exp_ids,
    int32_t n_exps,
    int32_t* out_loaded_count,
    int32_t* out_already_cached_count);

struct KimiTp8LoopMoeApi {
    KimiMoeMultiGpuForwardFn     multi_gpu_forward;      // n_moe_gpus >= 2 で使用 (n_moe_gpus == 1 兼用可)
    KimiMoeSingleGpuForwardFn    single_gpu_forward;     // 任意: n_moe_gpus == 1 時に優先使用
    KimiMoeGetLayerHotBitmapFn   get_layer_hot_bitmap;   // NULL 許容 (ホットビットマップ不要時)
    KimiMoeEvictLayerPagecacheFn evict_layer_pagecache;  // NULL 許容
    KimiMoePrefetchHintFn        prefetch_hint;          // NULL 許容
    // 後方互換のため必ず末尾に配置: NULL の場合は裏スレッド DRAM 先読みを完全無効化
    KimiMoeWarmDramSq2LayerFn    warm_dram_sq2_layer;    // NULL 許容 (Phase 1 裏スレッド DRAM 先読み用)
};

// ---- ルーティング設定 (`select_nozo_routed_experts` 全引数に対応) ----
struct KimiTp8LoopRouteConfig {
    int32_t n_experts;          // エキスパート総数 (Kimi-K3.1: 896)
    int32_t k_active;           // 選択数 Top-K (1..16)
    float   cache_bias;         // 常駐エキスパート優遇バイアス [sel_std 倍数, >= 0.0]
    int32_t max_cold_experts;   // 1 層あたりの冷エキスパート上限 (-1: 無制限, 0: 0-Cold, >0: 上限件数)
    int32_t allow_cold_cap;     // 0: プリフィル等で冷制限を無効化, 1: 有効化
    int32_t cold_anchor_only;   // 1: T>1 検証時に t==0 のみ冷許可し t=1..T-1 は 0-Cold 強制
    float   cold_score_margin;  // 冷エキスパート採用の最小スコア優位マージン [sel_std 倍数, >= 0.0]
    int32_t m_active_override;  // <0: 層毎既定値 (`default_m_active`) を使用, >=0: 全層をこの値で上書き
};

// ---- 1 ステップ実行の計測・ルーティング統計出力 ----
struct KimiTp8LoopStepStats {
    double  attn_ms;                  // 全層 KDA + DSA 合計時間 [ms]
    double  dense_mlp_ms;             // Layer 0 Dense MLP 時間 [ms]
    double  moe_pre_ms;               // 全 MoE 層 `moe_pre_step` 合計時間 [ms]
    double  router_ms;                // 全 MoE 層 C++ ルータ + HotBitmap + Neural Scout 合計時間 [ms]
    double  moe_fwd_ms;               // 全 MoE 層 MoE GPU 実行合計時間 [ms]
    double  moe_post_ms;              // 全 MoE 層 `moe_post_step` 合計時間 [ms]
    double  finalize_ms;              // `finalize_hidden` + 出力コピー時間 [ms]
    double  total_ms;                 // `kimi_tp8_loop_run_step` 総所要時間 [ms]
    double  moe_sq2_io_ms;            // MoE 側報告 `max_sq2_ms` 累積 [ms]
    double  moe_fine_io_ms;           // MoE 側報告 `max_fine_ms` 累積 [ms]
    double  moe_gpu_compute_ms;       // MoE 側報告 `max_gpu_ms` 累積 [ms]
    int32_t total_unique_experts;     // 全 MoE 層合計ユニーク選出エキスパート数 [experts]
    int32_t total_cold_experts;       // 全 MoE 層合計ユニーク未常駐 (cold) エキスパート数 [experts]
    int32_t total_hot_experts;        // 全 MoE 層合計ユニーク常駐 (hot) エキスパート数 [experts]
    int32_t moe_subbatch_fallbacks;   // `-2` 容量超過による半減リトライ発生回数 [retries]
    int32_t moe_total_subbatch_calls; // MoE 前向き実呼出総回数 (例: T=32 で 92 層なら 184 回) [calls]
};

// ---- C++ 内蔵 Neural Scout 累積コレクタ構造体 (ゼロコールバック・複数チャンク累積対応) ----
// 使い方:
//   1. `kimi_tp8_loop_scout_stats_reset(&scout, min_score_margin, n_experts)` で初期化。
//   2. 1 回以上の `kimi_tp8_loop_run_step(..., &scout, ...)` へ渡すと全 MoE 層分を自動累積。
//   3. 完了後 `layer_hits[il * 896 + e] > 0` のエントリだけを読み出す。
struct KimiTp8LoopScoutStats {
    float   min_score_margin;     // 最小優位マージン [sel_std 倍数, 既定 0.15]
    int32_t n_experts;            // 有効エキスパート数 (Kimi-K3.1: 896)
    double  total_hot_mass;       // 全観測層・トークンの常駐無バイアスルータ質量和 [probability mass]
    double  total_mass;           // 全観測層・トークンの総無バイアスルータ質量和 [probability mass]
    int32_t observed_calls;       // 観測した (layer, chunk) 呼出回数 [calls]
    int32_t _reserved_pad;
    double  layer_mass[93 * 896];       // [layer_idx, exp_id] 累積無バイアスルータ質量
    int32_t layer_hits[93 * 896];       // [layer_idx, exp_id] マージン通過トークン数
    float   layer_max_margin[93 * 896]; // [layer_idx, exp_id] 最大マージン (-inf 初期化)
};

// ---- オーケストレータ状態・ピン留め DMA 情報 ----
struct KimiTp8LoopInfo {
    int32_t n_experts;
    int32_t pinned_buffer_count;  // `cudaHostRegister` 成功バッファ数 (最大 5)
    int32_t total_buffer_count;   // 確保済み整列 DMA バッファ総数 (5)
    int32_t n_configured_layers;  // `configure_layer` 済み層数
    int32_t n_moe_gpus;           // 登録済み MoE GPU 数
    int32_t moe_evict_pagecache;
    int32_t spec_prefetch;
    int32_t _reserved_pad;
    int64_t total_dma_bytes;      // 確保済み DMA バッファ総バイト数 [bytes]
};

// ---- ABI レイアウト自己検証用サイズ一覧 (C++ vs Python ctypes の 1 バイト乖離も即検知) ----
struct KimiTp8LoopAbiSizes {
    int64_t sizeof_tree_verify_plan;
    int64_t sizeof_spine_api;
    int64_t sizeof_moe_api;
    int64_t sizeof_route_config;
    int64_t sizeof_step_stats;
    int64_t sizeof_scout_stats;
    int64_t sizeof_info;
};

// ---- ライフサイクル・設定・情報取得 ----
void*   kimi_tp8_loop_create(
    const KimiTp8LoopSpineApi* spine_api,
    const KimiTp8LoopMoeApi* moe_api,
    int32_t n_experts);

void    kimi_tp8_loop_destroy(void* handle);

int32_t kimi_tp8_loop_get_info(void* handle, KimiTp8LoopInfo* out_info);

int32_t kimi_tp8_loop_get_abi_sizes(KimiTp8LoopAbiSizes* out_sizes);

// 事前確保済みピン留め I/O バッファの生ポインタ取得 (任意: Python 側ゼロコピー書込／読出用)
// 所有権: オーケストレータが所有し `kimi_tp8_loop_destroy` まで有効。解放禁止。
int32_t kimi_tp8_loop_get_pinned_io_ptrs(
    void* handle,
    float** out_h_embed_buf,
    float** out_h_normed_buf);

// MoE プール構成登録 (重み付きシャーディング再計算後にも再呼出可能)
int32_t kimi_tp8_loop_configure_moe_pool(
    void* handle,
    void* const* moe_handles,
    int32_t n_moe_gpus,
    const int32_t* owner_lut,
    int32_t n_experts,
    int32_t moe_evict_pagecache,
    int32_t spec_prefetch);

// 層毎パラメータの事前登録 (`r_bias`・パス文字列は C++ 側でコピー所有するため呼出後解放可)
int32_t kimi_tp8_loop_configure_layer(
    void* handle,
    int32_t layer_idx,
    int32_t is_dsa,
    const float* r_bias,        // layer_idx == 0 は NULL 可、layer_idx >= 1 は [n_experts] 必須
    const char* sq2_path,       // layer_idx == 0 は NULL 可、layer_idx >= 1 は非空必須
    const char* fine_path,      // NULL 可 (m_active == 0 のみ使用時は空文字許容)
    int32_t default_m_active);

// 投機先読み用の前ステップ層別エキスパート履歴をクリア (セッション切替 / reset_cache 時に任意呼出)
int32_t kimi_tp8_loop_reset_prefetch_history(void* handle);

// ---- オートマトン型 Phase 1 バックグラウンド先読みパイプライン (オプトイン・既定 OFF) ----
// Phase 1 スカウト (`scout_out != NULL`) 実行中、各 MoE 層の `observe_layer` 直後に
// `neural_mass >= min_neural_mass` の上位 `max_experts_per_layer` 個の冷エキスパートを
// 非ブロッキングで常駐 CPU ワーカースレッドへ投入し、メイン GPU ループと並列に
// `warm_dram_sq2_layer` (純 CPU `pread -> HostDramSq2Cache`) を進める。
//   - `enabled != 0` かつ `moe_api.warm_dram_sq2_layer != NULL` の初回呼出時のみスレッドを遅延起動する。
//   - `moe_api.warm_dram_sq2_layer == NULL` の旧 `.so` ではスレッドを起動せず `0` (安全な no-op) を返す。
int32_t kimi_tp8_loop_set_scout_bg_preload(
    void* handle,
    int32_t enabled,
    int32_t max_experts_per_layer,
    float min_neural_mass);

// 裏 I/O キュー残ジョブ (末尾数層) の完了を待機し、累積先読み統計を返した上でカウンタと投入済み履歴を初期化する。
//   - `out_enqueued`, `out_loaded`, `out_already_cached`, `out_bg_ms` はいずれも NULL 許容。
//   - `out_bg_ms` は裏ワーカーが `warm_dram_sq2_layer` 実行に費やした累積時間 [ms]。
int32_t kimi_tp8_loop_flush_bg_preload(
    void* handle,
    int32_t* out_enqueued,
    int32_t* out_loaded,
    int32_t* out_already_cached,
    double* out_bg_ms);

// ---- C++ 層間 NeuralLinkAutomaton CSR 先読みテーブル設定 (オプトイン・100% 後方互換) ----
// `NeuralLinkAutomaton.export_compact_csr()` の CSR 遷移グラフを登録する。
//   - ノード番号は `node_id = src_layer * n_experts + src_exp` (`indptr_len == 93 * n_experts + 1`)。
//   - `nnz == 0` または `indptr == NULL` で登録解除 (クリア) する。
//   - `bg_preload_enabled != 0` かつ CSR 登録済みの場合、`kimi_tp8_loop_run_step` 内の各層 `il` の
//     ルータ選出直後 (GPU MoE 実行前!) に、`L+1..min(92, L+3)` の未常駐予測エキスパートを
//     裏 CPU スレッド `warm_dram_sq2_layer` キューへ非ブロッキング投入する。
//   - 失敗条件: 引数不正・非単調 `indptr`・範囲外 `dst_layers`/`dst_exps` は `-1` を返し既存 CSR を破壊しない。
int32_t kimi_tp8_loop_set_neural_link_csr(
    void* handle,
    const int32_t* indptr,
    int32_t indptr_len,
    const int32_t* dst_layers,
    const int32_t* dst_exps,
    const float* weights,
    int32_t nnz,
    int32_t max_lookahead_exps_per_layer,
    float min_weight);

// ---- 投機ツリー検証向け FFN 近似・オートマトン枝エキスパート共有プール設定 ----
//   - `branch_expert_pool_cap`:
//       0            : 無効 (従来と 100% ビット同一)。
//       >= k_active  : 投機ツリー検証 (`tree_plan != NULL` かつ `n_tok > 1`) 時のみ有効。
//                      確定アンカー `t=0` は厳密 Top-K を維持し、投機枝 `t=1..T-1` の選出候補を
//                      「アンカーの Top-K + 枝全体の確率質量上位 (cap - k_active) 件」へ圧縮する。
//                      これにより 1 ラウンドのユニーク MoE 読込数を ~35/層 -> 8..12/層 へ 3-4.5 倍削減。
//   - `layer_skip_mask_93`:
//       NULL         : 全層で Routed MoE を通常実行 (既定)。
//       長さ 93 配列 : `layer_skip_mask_93[il] != 0` の MoE 層では投機検証 (`tree_plan != NULL`) 時のみ
//                      Routed MoE FFN をスキップ (`y_lat = 0`) し、Spine の `shared_experts` のみ加算する。
//                      プリフィル (`tree_plan == NULL`) では一切スキップしない。
int32_t kimi_tp8_loop_set_spec_ffn_approx(
    void* handle,
    int32_t branch_expert_pool_cap,
    const uint8_t* layer_skip_mask_93);

// ---- 層別 Fine `m_active` 上書きスケジュール設定 (Tier-3 深度適応 4-bit 補正用・オプトイン) ----
//   - `layer_m_93 == NULL`: 無効化 (全層で従来の `route_cfg->m_active_override` / `default_m_active` を使用)。
//   - `layer_m_93[il] >= 0`: 層 `il` の Fine `m_active` をこの値で直接上書き (`<0` の層は既定へフォールバック)。
int32_t kimi_tp8_loop_set_override_layer_m_schedule(
    void* handle,
    const int32_t* layer_m_93);

// V9 部分層 STATE-2 ルーティング範囲制御:
//   [start_layer, end_layer] (1..92) 内の層のみ無バイアス冷エキスパート補正を行い、
//   範囲外の層は常駐 V8MB (outside_cache_bias / outside_max_cold / outside_k_active) で NVMe I/O 0 B を維持する。
int32_t kimi_tp8_loop_set_delta_route_range(
    void* handle,
    int32_t enabled,
    int32_t start_layer,
    int32_t end_layer,
    float outside_cache_bias,
    int32_t outside_max_cold,
    int32_t outside_k_active);

// 異種混合 V100(Pass-1) + RTX 3090(STATE-2 コプロセッサ) プール登録・切替 (オプトイン):
//   - STATE-2 補正対象層 [start_layer, end_layer] のみ 14 KB 隠れベクトルを 2x RTX 3090
//     (PCIe Gen4 x16, GDDR6X Full-SQ4 LRU キャッシュ) へ送出し、10x V100 の HBM2 を一切汚染しない。
int32_t kimi_tp8_loop_set_state2_moe_pool(
    void* handle,
    void* const* handles,
    int32_t n_gpus,
    const int32_t* owner_lut,
    int32_t n_experts);

int32_t kimi_tp8_loop_set_state2_pool_active(
    void* handle,
    int32_t active,
    int32_t start_layer,
    int32_t end_layer);

// ---- 1-Call 全 93 層シングルループ実行 ----
// 入力前提:
//   - `1 <= n_tok <= kTp8LoopMaxStepTokens (32)`、`1 <= n_layers <= kTp8LoopNumLayersTotal (93)`
//   - `tree_plan != NULL` 時は `tree_plan->n_nodes == n_tok` かつ `n_tok <= 16`
//   - `custom_aux_slots`: NULL なら自動 DSpark 5 層記録に委譲、非 NULL 時は長さ 93 配列 (`>=0` の層で記録)
//   - `run_lm_head != 0` 時は `out_h_normed_host` に `(last_token_only ? 1 : n_tok) * 7168` 要素を出力
// 失敗時:
//   - 引数不正は `-1`、未登録層は `-3`、配下 Spine / MoE 失敗はその負エラーコードをそのまま返す。
int32_t kimi_tp8_loop_run_step(
    void* handle,
    const float* h_embed_host,
    int32_t n_tok,
    int32_t anchor_token_id,
    const int32_t* layer_ids,
    int32_t n_layers,
    const KimiTp8LoopTreeVerifyPlan* tree_plan,
    int32_t save_snapshot,
    int32_t export_dsa_layer,
    const int32_t* custom_aux_slots,
    int32_t run_lm_head,
    int32_t last_token_only,
    float* out_h_normed_host,
    const KimiTp8LoopRouteConfig* route_cfg,
    KimiTp8LoopScoutStats* scout_out,
    KimiTp8LoopStepStats* stats_out);

// ---- 単体検証・再利用向け公開ヘルパ (本番シングルループ内部と 100% 同一実装) ----
void kimi_tp8_loop_scout_stats_reset(
    KimiTp8LoopScoutStats* scout,
    float min_score_margin,
    int32_t n_experts);

// `r_probs` [n_tok, n_exp] と `r_bias` [n_exp] から `select_nozo_routed_experts` と
// ビット厳密一致する `(out_exp_ids, out_route_w)` を算出する。
int32_t kimi_tp8_loop_select_routed_experts(
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,    // NULL 許容
    int32_t n_tok,
    const KimiTp8LoopRouteConfig* route_cfg,
    int32_t* out_exp_ids,       // [n_tok, k_active]
    float* out_route_w,         // [n_tok, k_active]
    int32_t* out_hot_selected,  // NULL 許容
    int32_t* out_cold_selected, // NULL 許容
    int32_t* out_unique_selected); // NULL 許容

// `r_probs` [n_tok, n_exp] を 1 層分観測して `scout` へ累積する (`score_layer_cold_candidates` 厳密一致)。
int32_t kimi_tp8_loop_scout_observe_layer(
    KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,    // NULL 許容
    int32_t n_tok,
    int32_t k_active);


// ---- Zero-Param 補正オートマトン v2 末尾プローブ退避 & Pass-1 層間先読み C ABI (オプトイン) ----
// `layer_idx >= 0` を設定すると、通常 Pass-1 の層 `layer_idx` Attention 直前に `save_fn(spine_handle)`
// を呼び出して AttnRes 状態を退避し、全 MoE 層の無バイアス Top-16 専門家 ID を記録する。
// `layer_idx < 0` で無効化 (既定)。
typedef int32_t (*KimiTp8SaveProbeFn)(void* spine_handle);
int32_t kimi_tp8_loop_set_tail_probe_capture_layer(
    void* handle,
    int32_t layer_idx,
    KimiTp8SaveProbeFn save_fn);

// STATE 2 (CORRECT) 開始直前に Pass-1 で記録した指定トークンの全 92 層 Top-16 SQ2+Fine スライスへ
// 非同期 `posix_fadvise(POSIX_FADV_WILLNEED)` を発行する (Swap=0 B を圧迫しない OS 先読み通知のみ)。
int32_t kimi_tp8_loop_prefetch_full_sq4_token(
    void* handle,
    int32_t tok_idx);

#ifdef __cplusplus
}  // extern "C"
#endif
