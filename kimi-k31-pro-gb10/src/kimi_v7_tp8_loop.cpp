// ============================================================================
// SPDX-License-Identifier: MIT
// KISNnoichigeki V7 — Wave V7-B (#1): Independent C++ 93-Layer TP8 Single-Loop
// Orchestrator Implementation (`libkimi_v7_tp8_loop.so`)
// ============================================================================
// 責務 (Responsibility):
//   - 1 回の C 呼び出し (`kimi_tp8_loop_run_step`) で Kimi-K3.1-Pro 全 93 層の
//     `begin_step -> [KDA/DSA -> Dense/MoE-Pre -> C++ Router (+ Neural Scout) ->
//     MoE Multi-GPU Forward (T>16 自動サブバッチ分割 + -2 リトライ) -> MoE-Post] -> finalize_hidden`
//     を Python/GIL ゼロ・動的ヒープ確保ゼロ (定常パス)・ピン留めゼロバウンス DMA で完遂する。
//   - `dlsym(RTLD_DEFAULT, "cudaHostRegister")` / `cudaHostUnregister` を用いて
//     CUDA ランタイムへのリンク依存を持たずに DMA バッファを自動ピン留めする。
//
// 所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
//   - `KimiTp8LoopContext` は 5 本の 256 B 整列 DMA バッファと層設定テーブル (`r_bias`, パス文字列)
//     を単独所有し、`kimi_tp8_loop_destroy` で裏 I/O ワーカーを完全停止 (`stop + join`) した後、
//     `cudaHostUnregister` -> `std::free` の順で確実に解放する。
//   - 裏 I/O オートマトンワーカーは `bg_preload_enabled != 0 && warm_dram_sq2_layer != nullptr`
//     の時のみ遅延起動される単一常駐 `std::thread` であり、固定長 128 エントリのリングキュー経由で
//     値コピー済みジョブ (`sq2_path`, `exp_ids[]`, `moe_handle`) を非ブロッキング受渡する。
//     メイン GPU スレッドは投入時に一切ブロックせず、`flush_bg_preload` のみ残ジョブ完了を待機する。
//   - `spine_handle` と `moe_handles[]` の所有権は呼び出し側が保持する (本ライブラリは解放しない)。
//   - 同一 `KimiTp8LoopContext` への並列 `kimi_tp8_loop_run_step` 呼出は禁止 (1 リクエスト直列実行前提)。
//   - 配下関数が非 0 を返した時点で即座に中断し、その負エラーコードをそのまま返す。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA デバイスカーネル・ストリーム管理・KV/KDA 状態所有 (`libkimi_v7_spine_tp8.so` 等が担当)。
//   - LM Head 射影・トークンサンプリング・DSpark ドラフター実行。
// ============================================================================

#include "kimi_v7_tp8_loop.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// ---- 内部定数（単位付き） ----
constexpr double       kSigmoidClipAbs           = 40.0;        // `kimi_v7_inference_proto.py::sigmoid` と同一クリップ幅
constexpr unsigned int kCudaHostRegisterDefault  = 0u;          // `cudaHostRegisterDefault` ABI 定数
constexpr unsigned int kCuMemHostRegisterPortable = 0x01u;      // `CU_MEMHOSTREGISTER_PORTABLE` / `cudaHostRegisterPortable` (全 GPU 共有ピン留め)
constexpr size_t       kMinDmaPageAlignBytes     = 4096u;       // `cuMemHostRegister_v2` ページ整列最小境界 [bytes]
constexpr int32_t      kOmpSigmoidMinTokens      = 8;           // OpenMP 並列化を開始する最小トークン数 [tokens]
constexpr double       kTp8LoopSpecPoolDepthDecay = 0.15;       // [1/node] 共有プール選出時の浅い投機枝優先減衰率
constexpr int32_t      kErrorInvalidArg          = -1;          // 引数不正エラーコード
constexpr int32_t      kErrorCapacityOverflow    = -2;          // MoE バケット容量超過リトライ契機コード
constexpr int32_t      kErrorLayerUnconfigured   = -3;          // 未登録層指定エラーコード
constexpr int32_t      kErrorMoeUnconfigured     = -4;          // MoE プール未設定エラーコード
constexpr int32_t      kErrorMissingApiFn        = -5;          // 必須関数ポインタ欠落エラーコード
constexpr int32_t      kDefaultBgMaxExpsPerLayer = 5;           // 裏先読み既定上限 [experts/layer]
constexpr float        kDefaultBgMinNeuralMass   = 0.05f;       // 裏先読み既定最小無バイアス質量 [probability mass]
constexpr float        kNeuralLinkWeightEps      = 1e-12f;      // NeuralLink 送信元 L1 正規化ゼロ割防止下限

// `kimi_v7_dspark_export.h::KisnTreeVerifyPlan` (228 B) とのバイナリレイアウト一致をコンパイル時保証
static_assert(sizeof(KimiTp8LoopTreeVerifyPlan) == 228u,
              "KimiTp8LoopTreeVerifyPlan must match KisnTreeVerifyPlan binary layout (228 bytes)");

using CudaHostRegisterFn = int (*)(void* ptr, size_t size, unsigned int flags);
using CudaHostUnregisterFn = int (*)(void* ptr);
using CuMemHostRegisterFn = int32_t (*)(void* ptr, size_t bytesize, unsigned int flags);
using CuMemHostUnregisterFn = int32_t (*)(void* ptr);

// ホスト DMA ピン留め動的解決バックエンド (Runtime API `libcudart` -> Driver API `libcuda.so.1` フォールバック):
//   - `nvcc` は既定で `libcudart_static.a` を静的リンクするため `libcudart.so` がプロセスへ動的ロードされないが、
//     CUDA Driver `libcuda.so.1` はあらゆる CUDA プロセスに必ず常駐する。
//   - 破棄時は登録時と完全対になる `cudaHostUnregister` または `cuMemHostUnregister` を必ず呼ぶ。
struct HostPinApi {
    CudaHostRegisterFn    runtime_reg = nullptr;
    CudaHostUnregisterFn  runtime_unreg = nullptr;
    CuMemHostRegisterFn   driver_reg = nullptr;
    CuMemHostUnregisterFn driver_unreg = nullptr;
    bool                  use_driver_api = false;

    bool register_pinned(void* ptr, size_t bytes) const {
        if (ptr == nullptr || bytes == 0u) return false;
        if (use_driver_api) {
            if (driver_reg == nullptr || driver_unreg == nullptr) return false;
            // 全 10 GPU (multi-GPU) および単一 GPU (GB10) 互換のため PORTABLE (0x01) を優先し、失敗時 0 へフォールバック
            if (driver_reg(ptr, bytes, kCuMemHostRegisterPortable) == 0) return true;
            return driver_reg(ptr, bytes, kCudaHostRegisterDefault) == 0;
        }
        if (runtime_reg == nullptr || runtime_unreg == nullptr) return false;
        if (runtime_reg(ptr, bytes, kCuMemHostRegisterPortable) == 0) return true;
        return runtime_reg(ptr, bytes, kCudaHostRegisterDefault) == 0;
    }

    void unregister_pinned(void* ptr) const {
        if (ptr == nullptr) return;
        if (use_driver_api) {
            if (driver_unreg != nullptr) (void)driver_unreg(ptr);
        } else {
            if (runtime_unreg != nullptr) (void)runtime_unreg(ptr);
        }
    }
};

static size_t query_dma_page_align_bytes() {
    const long ps = ::sysconf(_SC_PAGESIZE);
    size_t align = std::max<size_t>(kTp8LoopBufferAlignBytes, kMinDmaPageAlignBytes);
    if (ps > 0) {
        const size_t ps_u = static_cast<size_t>(ps);
        // 2 の冪であることを確認して `posix_memalign` 契約を保証
        if ((ps_u & (ps_u - 1u)) == 0u && ps_u > align) {
            align = ps_u;
        }
    }
    return align;
}

static void try_resolve_cuda_host_register(HostPinApi* out_api) {
    if (out_api == nullptr) return;
    *out_api = HostPinApi{};

    // 1) CUDA Runtime API (`RTLD_DEFAULT` -> ロード済み `libcudart.so.*` の `RTLD_NOLOAD` 探索)
    auto rt_reg = reinterpret_cast<CudaHostRegisterFn>(::dlsym(RTLD_DEFAULT, "cudaHostRegister"));
    auto rt_unreg = reinterpret_cast<CudaHostUnregisterFn>(::dlsym(RTLD_DEFAULT, "cudaHostUnregister"));
    if (rt_reg == nullptr || rt_unreg == nullptr) {
        static const char* const kCudartNames[] = {
            "libcudart.so.12",
            "libcudart.so.13",
            "libcudart.so.11.0",
            "libcudart.so",
        };
        for (const char* lib_name : kCudartNames) {
            void* h = ::dlopen(lib_name, RTLD_LAZY | RTLD_NOLOAD);
            if (h == nullptr) continue;
            auto reg = reinterpret_cast<CudaHostRegisterFn>(::dlsym(h, "cudaHostRegister"));
            auto unreg = reinterpret_cast<CudaHostUnregisterFn>(::dlsym(h, "cudaHostUnregister"));
            ::dlclose(h);
            if (reg != nullptr && unreg != nullptr) {
                rt_reg = reg;
                rt_unreg = unreg;
                break;
            }
        }
    }
    if (rt_reg != nullptr && rt_unreg != nullptr) {
        out_api->runtime_reg = rt_reg;
        out_api->runtime_unreg = rt_unreg;
        out_api->use_driver_api = false;
        return;
    }

    // 2) CUDA Driver API フォールバック (`libcudart_static.a` 静的リンク時でも必ず常駐する `libcuda.so.1`):
    //    `cuMemHostRegister_v2` (フォールバック `cuMemHostRegister`) + `cuMemHostUnregister` を解決する。
    auto resolve_driver_syms = [](void* handle_or_default,
                                  CuMemHostRegisterFn* reg_out,
                                  CuMemHostUnregisterFn* unreg_out) -> bool {
        void* p_reg = ::dlsym(handle_or_default, "cuMemHostRegister_v2");
        if (p_reg == nullptr) {
            p_reg = ::dlsym(handle_or_default, "cuMemHostRegister");
        }
        void* p_unreg = ::dlsym(handle_or_default, "cuMemHostUnregister");
        if (p_reg != nullptr && p_unreg != nullptr) {
            *reg_out = reinterpret_cast<CuMemHostRegisterFn>(p_reg);
            *unreg_out = reinterpret_cast<CuMemHostUnregisterFn>(p_unreg);
            return true;
        }
        return false;
    };

    CuMemHostRegisterFn drv_reg = nullptr;
    CuMemHostUnregisterFn drv_unreg = nullptr;
    if (!resolve_driver_syms(RTLD_DEFAULT, &drv_reg, &drv_unreg)) {
        static const char* const kLibCudaNames[] = {
            "libcuda.so.1",
            "libcuda.so",
        };
        for (const char* lib_name : kLibCudaNames) {
            void* h = ::dlopen(lib_name, RTLD_LAZY | RTLD_NOLOAD);
            if (h == nullptr) continue;
            const bool ok = resolve_driver_syms(h, &drv_reg, &drv_unreg);
            ::dlclose(h);
            if (ok) break;
        }
    }
    if (drv_reg != nullptr && drv_unreg != nullptr) {
        out_api->driver_reg = drv_reg;
        out_api->driver_unreg = drv_unreg;
        out_api->use_driver_api = true;
    }
}

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// `kimi_v7_inference_proto.py::sigmoid` (`(1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))).astype(np.float32)`)
// と 0 ULP 完全一致するシグモイド変換。
static inline float eval_sigmoid_f32(float x) {
    const double xd = std::fmin(std::fmax(static_cast<double>(x), -kSigmoidClipAbs), kSigmoidClipAbs);
    return static_cast<float>(1.0 / (1.0 + std::exp(-xd)));
}

static inline size_t round_up_align(size_t bytes, size_t align) {
    return ((bytes + align - 1u) / align) * align;
}

// ページ整列 (>= 4 KiB かつ 256 B 倍数) DMA バッファ:
// CUDA Runtime (`cudaHostRegister`) または Driver (`cuMemHostRegister_v2`) でピン留めしゼロバウンス DMA 化する。
struct AlignedPinnedBuffer {
    void*  ptr = nullptr;
    size_t bytes = 0u;
    bool   pinned = false;

    bool allocate(size_t req_bytes, const HostPinApi& pin_api) {
        release(pin_api);
        const size_t align_bytes = query_dma_page_align_bytes();
        const size_t aligned_bytes = round_up_align(req_bytes, align_bytes);
        void* raw = nullptr;
        if (::posix_memalign(&raw, align_bytes, aligned_bytes) != 0 || raw == nullptr) {
            return false;
        }
        std::memset(raw, 0, aligned_bytes);
        ptr = raw;
        bytes = aligned_bytes;
        pinned = pin_api.register_pinned(ptr, bytes);
        return true;
    }

    void release(const HostPinApi& pin_api) {
        if (ptr != nullptr) {
            if (pinned) {
                pin_api.unregister_pinned(ptr);
            }
            std::free(ptr);
            ptr = nullptr;
            bytes = 0u;
            pinned = false;
        }
    }

    float* as_f32() const {
        return static_cast<float*>(ptr);
    }
};

struct LayerEntry {
    bool                 configured = false;
    int32_t              is_dsa = 0;
    int32_t              default_m_active = 0;
    std::vector<float>   r_bias;      // [n_experts] (layer_idx >= 1 のみ)
    std::string          sq2_path;
    std::string          fine_path;
};

// 裏 I/O オートマトンワーカーへ値コピーで渡す 1 層分の DRAM 先読みジョブ (ダングリング参照ゼロ)
struct BgPreloadJob {
    void*   moe_handle = nullptr;
    int32_t layer_idx = 0;
    int32_t n_exps = 0;
    int32_t exp_ids[kTp8LoopBgMaxExpsPerJob] = {};
    char    sq2_path[kTp8LoopBgMaxPathBytes] = {};
};

struct BgScoutCandidate {
    int32_t exp_id = 0;
    int32_t hits = 0;
    double  mass = 0.0;
    float   max_margin = 0.0f;
};

struct NeuralLinkCand {
    int32_t exp_id = 0;
    float   score = 0.0f;
};

struct KimiTp8LoopContext {
    KimiTp8LoopSpineApi  spine_api{};
    KimiTp8LoopMoeApi    moe_api{};
    int32_t              n_experts = kTp8LoopNumExpertsTotal;

    // 実行時 `dlsym` 解決済みピン留め登録バックエンド (`libcudart` -> `libcuda.so.1` 自動フォールバック)
    HostPinApi           pin_api{};

    // 再利用ページ整列ピン留め DMA バッファ群 (計 ~2.7–2.9 MiB)
    AlignedPinnedBuffer  h_embed_buf;   // [32, 7168] float
    AlignedPinnedBuffer  h_normed_buf;  // [32, 7168] float
    AlignedPinnedBuffer  r_logits_buf;  // [32, n_experts] float
    AlignedPinnedBuffer  x_lat_buf;     // [32, 3584] float
    AlignedPinnedBuffer  y_lat_buf;     // [32, 3584] float

    // MoE プール構成 (所有権なし: 呼び出し側 `MultiGpuMoePool` が寿命管理)
    void*                moe_handles[kTp8LoopMaxMoeGpus] = {};
    int32_t              n_moe_gpus = 0;
    int32_t              owner_lut[kTp8LoopMaxExperts] = {};
    int32_t              moe_evict_pagecache = 0;
    int32_t              spec_prefetch = 0;

    // 全 93 層の事前登録テーブル + 投機先読み履歴
    LayerEntry           layers[kTp8LoopNumLayersTotal];
    std::vector<int32_t> prev_layer_exps[kTp8LoopNumLayersTotal];

    // ルータ・スクラッチ領域 (コンテキスト再利用によりステップ内ヒープ確保ゼロ)
    float                r_probs_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    float                sel_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    float                sel_eff_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    float                elig_scores_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxExperts];
    int32_t              exp_ids_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    float                route_w_scratch[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    uint8_t              hot_bitmap_scratch[kTp8LoopMaxExperts];

    // ---- Phase 1 オートマトン型バックグラウンド DRAM 先読み状態 ----
    // メインスレッド専有設定・重複投入防止ビットマップ (`flush_bg_preload` で初期化)
    int32_t              bg_preload_enabled = 0;
    int32_t              bg_max_experts_per_layer = kDefaultBgMaxExpsPerLayer;
    float                bg_min_neural_mass = kDefaultBgMinNeuralMass;
    uint8_t              bg_enqueued_bitmap[kTp8LoopNumLayersTotal * kTp8LoopMaxExperts] = {};
    BgScoutCandidate     bg_cand_scratch[kTp8LoopMaxExperts] = {};

    // ---- 層間 NeuralLinkAutomaton CSR 先読み状態 (メインスレッド専有・ヒープ確保ゼロ実行) ----
    bool                  nl_csr_loaded = false;
    int32_t               nl_max_lookahead_exps_per_layer = kDefaultBgMaxExpsPerLayer;
    float                 nl_min_weight = 0.0f;
    std::vector<int32_t>  nl_indptr;       // [93 * n_experts + 1]
    std::vector<uint16_t> nl_dst_layers;   // [nnz]
    std::vector<uint16_t> nl_dst_exps;     // [nnz]
    std::vector<float>    nl_weights;      // [nnz]
    uint8_t               nl_step_enqueued_bitmap[kTp8LoopNumLayersTotal * kTp8LoopMaxExperts] = {};
    float                 nl_active_w_scratch[kTp8LoopMaxExperts] = {};
    int32_t               nl_active_ids_scratch[kTp8LoopMaxExperts] = {};
    float                 nl_hop_scores_scratch[kTp8LoopNeuralLinkMaxHops][kTp8LoopMaxExperts] = {};
    int32_t               nl_hop_touched_scratch[kTp8LoopNeuralLinkMaxHops][kTp8LoopMaxExperts] = {};
    uint8_t               nl_dst_hot_scratch[kTp8LoopMaxExperts] = {};
    NeuralLinkCand        nl_cand_scratch[kTp8LoopMaxExperts] = {};

    // `bg_mutex` で保護されるリングキュー・ワーカー状態・累積テレメトリ
    std::mutex              bg_mutex;
    std::condition_variable bg_cv;       // キュー投入・停止通知 (main -> worker)
    std::condition_variable bg_done_cv;  // キュー空＆アイドル通知 (worker -> flush)
    std::thread             bg_worker;
    BgPreloadJob            bg_ring[kTp8LoopBgQueueCapacity];
    int32_t                 bg_head = 0;
    int32_t                 bg_tail = 0;
    int32_t                 bg_count = 0;
    bool                    bg_in_flight = false;
    bool                    bg_stop = false;
    bool                    bg_worker_started = false;
    int32_t                 bg_enqueued_exps = 0;
    int32_t                 bg_loaded_exps = 0;
    int32_t                 bg_already_cached_exps = 0;
    double                  bg_worker_busy_ms = 0.0;

    // ---- 投機ツリー検証向け FFN 近似・枝エキスパート共有プール設定 (既定は完全無効) ----
    int32_t                 spec_branch_pool_cap = 0;
    uint8_t                 spec_layer_skip_mask[kTp8LoopNumLayersTotal] = {};

    // ---- マルチ GPU パイプライン Spine 設定 (既定 OFF: 全層で spine_api.spine_handle を使用) ----
    // 所有権なし: 各層の Spine ハンドル寿命は呼び出し側 (`KimiV7FastRunner`) が管理する。
    bool                    pipeline_spine_enabled = false;
    void*                   pipeline_spine_handles[kTp8LoopNumLayersTotal] = {};
    KimiTp8HandoffStateFn   pipeline_handoff_fn = nullptr;
    KimiTp8HandoffStateFn   pipeline_sync_aux_fn = nullptr;

    // ---- Prefill-HARQ 方式 A (層内オンライン露出ゲート + 第 2 階層 DRAM ホット + プロンプト単位上限) ----
    // 既定 OFF (オプトイン: `KIMI_V7_PREFILL_HARQ_A=1` または `kimi_tp8_loop_set_prefill_harq_config`)。
    // 同期不変条件: メインスレッド専有のためロック不要。`dram_bitmap_fn` は呼び出し側共有ライブラリが所有。
    static constexpr float   kDefaultPrefillHarqExposureThresh    = 0.22f;  // ACK/NACK 境界 [probability mass ratio]
    static constexpr float   kDefaultPrefillHarqMidExposureThresh = 0.38f;  // Tier-1 / Tier-2 NACK 境界 [ratio]
    static constexpr int32_t kDefaultPrefillHarqPromptCapPerLayer = 4;      // プロンプト累積上限 [experts/layer]

    KimiMoeGetLayerHotBitmapFn dram_bitmap_fn = nullptr;
    int32_t                 prefill_harq_a_enabled = 0;
    float                   prefill_harq_a_exposure_thresh = kDefaultPrefillHarqExposureThresh;
    float                   prefill_harq_a_mid_exposure_thresh = kDefaultPrefillHarqMidExposureThresh;
    int32_t                 prefill_harq_a_dram_free = 1;
    int32_t                 prefill_harq_a_prompt_cap = kDefaultPrefillHarqPromptCapPerLayer;
    int32_t                 prefill_harq_a_prompt_used[kTp8LoopNumLayersTotal] = {};
    uint8_t                 dram_bitmap_scratch[kTp8LoopMaxExperts] = {};
    uint8_t                 combined_hot_bitmap_scratch[kTp8LoopMaxExperts] = {};
    int64_t                 prefill_harq_a_layers_ack = 0;
    int64_t                 prefill_harq_a_layers_nack = 0;
    int64_t                 prefill_harq_a_dram_free_hits = 0;
    int64_t                 prefill_harq_a_nvme_cold_loaded = 0;
};

// Prefill-HARQ 方式 A 用ヘルパ:
// 無バイアススコア (`r_probs + r_bias`) の Top-K に含まれる NVMe コールド候補 (`fast_hot_mask[e] == 0`) の
// トークン別確率質量比を算出し、チャンク内最大露出率 (`max_cold_exposure`) を返す (< 5 us/層)。
static float compute_max_token_cold_exposure(
    const float* r_probs,
    const float* r_bias,
    const uint8_t* fast_hot_mask,
    int32_t n_tok,
    int32_t n_exp,
    int32_t k_use) {
    if (r_probs == nullptr || r_bias == nullptr || fast_hot_mask == nullptr || n_tok <= 0 || k_use <= 0) {
        return 1.0f;
    }
    int32_t top_ids[kTp8LoopMaxActiveK];
    float row_sel[kTp8LoopMaxExperts];
    float max_exp = 0.0f;
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            row_sel[e] = p_row[e] + r_bias[e];
        }
        // Top-K 選出 (既存 `pick_topk_row_f32` と同一基準の簡易選択)
        int32_t n_picked = 0;
        for (int32_t e = 0; e < n_exp; ++e) {
            const float sc = row_sel[e];
            if (n_picked < k_use) {
                int32_t pos = n_picked++;
                while (pos > 0) {
                    const int32_t prev = top_ids[pos - 1];
                    const float psc = row_sel[prev];
                    if (sc > psc || (sc == psc && e < prev)) {
                        top_ids[pos] = prev;
                        --pos;
                    } else {
                        break;
                    }
                }
                top_ids[pos] = e;
            } else {
                const int32_t worst = top_ids[k_use - 1];
                const float wsc = row_sel[worst];
                if (sc > wsc || (sc == wsc && e < worst)) {
                    int32_t pos = k_use - 1;
                    while (pos > 0) {
                        const int32_t prev = top_ids[pos - 1];
                        const float psc = row_sel[prev];
                        if (sc > psc || (sc == psc && e < prev)) {
                            top_ids[pos] = prev;
                            --pos;
                        } else {
                            break;
                        }
                    }
                    top_ids[pos] = e;
                }
            }
        }
        float sum_all = 0.0f;
        float sum_cold = 0.0f;
        for (int32_t k = 0; k < n_picked; ++k) {
            const int32_t eid = top_ids[k];
            const float p = p_row[eid];
            sum_all += p;
            if (fast_hot_mask[eid] == 0u) {
                sum_cold += p;
            }
        }
        const float ratio = sum_cold / (sum_all + kTp8LoopRouteNormEps);
        if (ratio > max_exp) {
            max_exp = ratio;
        }
    }
    return max_exp;
}

// ---- 決定論的 Top-K 選出 (降順スコア・同値時は昇順 exp_id で決定論的) ----
// O(n_exp) 単一走査・ヒープ確保ゼロで `k_use <= 16` の上位要素を厳密降順で返す。
static inline void pick_topk_row_f32(
    const float* scores,
    int32_t n_exp,
    int32_t k_use,
    int32_t* out_ids) {
    float top_sc[kTp8LoopMaxActiveK];
    int32_t top_id[kTp8LoopMaxActiveK];
    for (int32_t i = 0; i < k_use; ++i) {
        top_sc[i] = -std::numeric_limits<float>::infinity();
        top_id[i] = std::numeric_limits<int32_t>::max();
    }

    for (int32_t e = 0; e < n_exp; ++e) {
        const float s = scores[e];
        const float last_sc = top_sc[k_use - 1];
        if (s < last_sc || (s == last_sc && e >= top_id[k_use - 1])) {
            continue;
        }
        int32_t pos = k_use - 1;
        while (pos > 0) {
            const float prev_sc = top_sc[pos - 1];
            if (s > prev_sc || (s == prev_sc && e < top_id[pos - 1])) {
                top_sc[pos] = prev_sc;
                top_id[pos] = top_id[pos - 1];
                --pos;
            } else {
                break;
            }
        }
        top_sc[pos] = s;
        top_id[pos] = e;
    }

    for (int32_t i = 0; i < k_use; ++i) {
        out_ids[i] = top_id[i];
    }
}

// マスク付き Top-K 選出 (一時配列コピーなしで `allowed[e] ? scores[e] : kTp8LoopMaskedScoreFloor` から直接選出)
static inline void pick_topk_row_masked_f32(
    const float* scores,
    const uint8_t* allowed_mask,
    int32_t n_exp,
    int32_t k_use,
    int32_t* out_ids) {
    float top_sc[kTp8LoopMaxActiveK];
    int32_t top_id[kTp8LoopMaxActiveK];
    for (int32_t i = 0; i < k_use; ++i) {
        top_sc[i] = -std::numeric_limits<float>::infinity();
        top_id[i] = std::numeric_limits<int32_t>::max();
    }

    for (int32_t e = 0; e < n_exp; ++e) {
        const float s = (allowed_mask[e] != 0u) ? scores[e] : kTp8LoopMaskedScoreFloor;
        const float last_sc = top_sc[k_use - 1];
        if (s < last_sc || (s == last_sc && e >= top_id[k_use - 1])) {
            continue;
        }
        int32_t pos = k_use - 1;
        while (pos > 0) {
            const float prev_sc = top_sc[pos - 1];
            if (s > prev_sc || (s == prev_sc && e < top_id[pos - 1])) {
                top_sc[pos] = prev_sc;
                top_id[pos] = top_id[pos - 1];
                --pos;
            } else {
                break;
            }
        }
        top_sc[pos] = s;
        top_id[pos] = e;
    }

    for (int32_t i = 0; i < k_use; ++i) {
        out_ids[i] = top_id[i];
    }
}

// 1 行分の母標準偏差 (`np.std(row, ddof=0)`) を高精度に算出する
static inline float compute_row_std_f32(const float* row, int32_t n_exp, double* out_mean) {
    double sum = 0.0;
    for (int32_t e = 0; e < n_exp; ++e) {
        sum += static_cast<double>(row[e]);
    }
    const double mean = sum / static_cast<double>(n_exp);
    if (out_mean != nullptr) {
        *out_mean = mean;
    }
    double var_sum = 0.0;
    for (int32_t e = 0; e < n_exp; ++e) {
        const double diff = static_cast<double>(row[e]) - mean;
        var_sum += diff * diff;
    }
    return static_cast<float>(std::sqrt(var_sum / static_cast<double>(n_exp)));
}

// `hot_mask` が 1 のスコア群から上位 `k_use` 番目の値 (`np.partition(hot_scores, -k_use)[-k_use]`) を返す
static inline float compute_hot_kth_score(
    const float* sel_row,
    const uint8_t* hot_mask,
    int32_t n_exp,
    int32_t k_use) {
    float hot_buf[kTp8LoopMaxExperts];
    int32_t cnt = 0;
    for (int32_t e = 0; e < n_exp; ++e) {
        if (hot_mask[e] != 0u) {
            hot_buf[cnt++] = sel_row[e];
        }
    }
    const int32_t kth_pos = cnt - k_use;
    std::nth_element(hot_buf, hot_buf + kth_pos, hot_buf + cnt);
    return hot_buf[kth_pos];
}

// バッチ内 (`t = 0..n_elig-1`) で選ばれたユニーク未常駐エキスパート数が `max_cold_experts` (>0) を
// 超えた場合に、`(-tot_sc, -max_sc, exp_id)` 上位 `max_cold_experts` 件だけを残して再選出する。
// `kimi_v7_fast_proto.py::select_nozo_routed_experts` (L251-265, L284-297) と厳密同一契約。
static void enforce_max_cold_cap_in_place(
    const float* score_mat,
    const uint8_t* hot_mask,
    int32_t n_elig,
    int32_t n_exp,
    int32_t k_use,
    int32_t max_cold_experts,
    int32_t* exp_ids) {
    uint8_t cold_seen[kTp8LoopMaxExperts] = {};
    int32_t cold_chosen[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    int32_t n_cold = 0;

    for (int32_t t = 0; t < n_elig; ++t) {
        const int32_t* row = exp_ids + t * k_use;
        for (int32_t k = 0; k < k_use; ++k) {
            const int32_t e = row[k];
            if (hot_mask[e] == 0u && cold_seen[e] == 0u) {
                cold_seen[e] = 1u;
                cold_chosen[n_cold++] = e;
            }
        }
    }
    if (n_cold <= max_cold_experts) {
        return;
    }

    struct ColdRankItem {
        float   tot_sc;
        float   max_sc;
        int32_t exp_id;
    };
    ColdRankItem ranked[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
    for (int32_t c = 0; c < n_cold; ++c) {
        const int32_t ce = cold_chosen[c];
        float tot_sc = 0.0f;
        float max_sc = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t < n_elig; ++t) {
            const int32_t* row = exp_ids + t * k_use;
            bool hit = false;
            for (int32_t k = 0; k < k_use; ++k) {
                if (row[k] == ce) {
                    hit = true;
                    break;
                }
            }
            if (hit) {
                const float sc = score_mat[static_cast<size_t>(t) * static_cast<size_t>(n_exp) + static_cast<size_t>(ce)];
                tot_sc += sc;
                if (sc > max_sc) {
                    max_sc = sc;
                }
            }
        }
        ranked[c] = ColdRankItem{tot_sc, max_sc, ce};
    }

    std::sort(ranked, ranked + n_cold, [](const ColdRankItem& a, const ColdRankItem& b) {
        if (a.tot_sc != b.tot_sc) return a.tot_sc > b.tot_sc;
        if (a.max_sc != b.max_sc) return a.max_sc > b.max_sc;
        return a.exp_id < b.exp_id;
    });

    uint8_t allowed[kTp8LoopMaxExperts];
    std::memcpy(allowed, hot_mask, static_cast<size_t>(n_exp));
    for (int32_t i = 0; i < max_cold_experts; ++i) {
        allowed[ranked[i].exp_id] = 1u;
    }
    for (int32_t t = 0; t < n_elig; ++t) {
        const float* score_row = score_mat + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        pick_topk_row_masked_f32(score_row, allowed, n_exp, k_use, exp_ids + t * k_use);
    }
}

// C++ 内蔵 Neural Scout 観測コア (`kimi_v7_neural_scout.py::score_layer_cold_candidates` と数理厳密一致)
// 前提: `sel_mat` は無バイアス選択スコア `r_probs + r_bias` (`[n_tok, n_exp]`) で計算済みであること。
static void scout_observe_layer_from_sel(
    KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const float* r_probs,
    const float* sel_mat,
    const uint8_t* hot_mask,
    int32_t n_tok,
    int32_t n_exp,
    int32_t k_active) {
    if (scout == nullptr || layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal || n_tok <= 0 || n_exp <= 0) {
        return;
    }
    const int32_t k_use = std::max<int32_t>(1, std::min<int32_t>(k_active, std::min<int32_t>(n_exp, kTp8LoopMaxActiveK)));
    int32_t hot_count = 0;
    if (hot_mask != nullptr) {
        for (int32_t e = 0; e < n_exp; ++e) {
            if (hot_mask[e] != 0u) ++hot_count;
        }
    }

    const size_t layer_base = static_cast<size_t>(layer_idx) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
    double layer_hot_mass = 0.0;
    double layer_total_mass = 0.0;

    for (int32_t t = 0; t < n_tok; ++t) {
        const float* probs_t = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        const float* sel_t = sel_mat + static_cast<size_t>(t) * static_cast<size_t>(n_exp);

        int32_t top_idx[kTp8LoopMaxActiveK];
        pick_topk_row_f32(sel_t, n_exp, k_use, top_idx);

        float sum_top_p = 0.0f;
        for (int32_t k = 0; k < k_use; ++k) {
            sum_top_p += probs_t[top_idx[k]];
        }
        const float denom = std::max(sum_top_p, kTp8LoopScoutProbDenomEps);

        float norm_w[kTp8LoopMaxActiveK];
        bool any_cold = false;
        for (int32_t k = 0; k < k_use; ++k) {
            const int32_t e = top_idx[k];
            const float nw = probs_t[e] / denom;
            norm_w[k] = nw;
            layer_total_mass += static_cast<double>(nw);
            if (hot_mask != nullptr && hot_mask[e] != 0u) {
                layer_hot_mass += static_cast<double>(nw);
            } else {
                any_cold = true;
            }
        }
        if (!any_cold) {
            continue;
        }

        double row_mean = 0.0;
        const float sel_std = std::max(compute_row_std_f32(sel_t, n_exp, &row_mean), kTp8LoopScoutStdEps);
        float ref_score = 0.0f;
        const bool apply_margin_gate = (hot_mask != nullptr && hot_count >= k_use);
        if (apply_margin_gate) {
            ref_score = compute_hot_kth_score(sel_t, hot_mask, n_exp, k_use);
        } else if (hot_mask != nullptr && hot_count > 0) {
            float min_hot = std::numeric_limits<float>::infinity();
            for (int32_t e = 0; e < n_exp; ++e) {
                if (hot_mask[e] != 0u && sel_t[e] < min_hot) {
                    min_hot = sel_t[e];
                }
            }
            ref_score = min_hot;
        } else {
            ref_score = static_cast<float>(row_mean);
        }

        const float min_margin = scout->min_score_margin;
        for (int32_t k = 0; k < k_use; ++k) {
            const int32_t e = top_idx[k];
            if (hot_mask != nullptr && hot_mask[e] != 0u) {
                continue;
            }
            const float margin = (sel_t[e] - ref_score) / sel_std;
            if (!apply_margin_gate || margin >= min_margin) {
                const size_t slot = layer_base + static_cast<size_t>(e);
                scout->layer_mass[slot] += static_cast<double>(norm_w[k]);
                scout->layer_hits[slot] += 1;
                if (margin > scout->layer_max_margin[slot]) {
                    scout->layer_max_margin[slot] = margin;
                }
            }
        }
    }

    scout->total_hot_mass += layer_hot_mass;
    scout->total_mass += layer_total_mass;
    scout->observed_calls += 1;
}

// `select_nozo_routed_experts` の厳密 C++ 実装 (ヒープ確保ゼロ・スクラッチ共有)
static int32_t select_routed_experts_core(
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,
    int32_t n_tok,
    const KimiTp8LoopRouteConfig* cfg,
    float* sel_buf,
    float* sel_eff_buf,
    float* elig_scores_buf,
    int32_t* out_exp_ids,
    float* out_route_w,
    int32_t* out_hot_selected,
    int32_t* out_cold_selected,
    int32_t* out_unique_selected) {
    if (!r_probs || !r_bias || !cfg || !out_exp_ids || !out_route_w) {
        return kErrorInvalidArg;
    }
    const int32_t n_exp = cfg->n_experts;
    if (n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        n_exp <= 0 || n_exp > kTp8LoopMaxExperts ||
        cfg->k_active <= 0 || cfg->k_active > kTp8LoopMaxActiveK ||
        cfg->k_active > n_exp ||
        cfg->cache_bias < 0.0f ||
        cfg->cold_score_margin < 0.0f) {
        return kErrorInvalidArg;
    }

    const int32_t k_use = std::max<int32_t>(1, std::min<int32_t>(cfg->k_active, kTp8LoopMaxActiveK));

    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            s_row[e] = p_row[e] + r_bias[e];
        }
    }

    const bool has_hot = (hot_mask != nullptr);
    int32_t hot_count = 0;
    if (has_hot) {
        for (int32_t e = 0; e < n_exp; ++e) {
            if (hot_mask[e] != 0u) ++hot_count;
        }
    }

    const bool need_std =
        (cfg->cache_bias > 0.0f || cfg->cold_score_margin > 0.0f) && has_hot && hot_count > 0;
    float sel_std[kTp8LoopMaxStepTokens] = {};
    if (need_std) {
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            sel_std[t] = compute_row_std_f32(s_row, n_exp, nullptr);
        }
    }

    const float* sel_eff = sel_buf;
    if (cfg->cache_bias > 0.0f && has_hot && hot_count > 0) {
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            float* eff_row = sel_eff_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            const float bonus = cfg->cache_bias * sel_std[t];
            for (int32_t e = 0; e < n_exp; ++e) {
                eff_row[e] = (hot_mask[e] != 0u) ? (s_row[e] + bonus) : s_row[e];
            }
        }
        sel_eff = sel_eff_buf;
    }

    const bool cold_guard_active =
        (cfg->allow_cold_cap != 0) &&
        has_hot &&
        (hot_count >= k_use) &&
        (cfg->max_cold_experts >= 0 || cfg->cold_anchor_only != 0 || cfg->cold_score_margin > 0.0f);

    if (cold_guard_active) {
        if (cfg->max_cold_experts == 0) {
            for (int32_t t = 0; t < n_tok; ++t) {
                const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_masked_f32(eff_row, hot_mask, n_exp, k_use, out_exp_ids + t * k_use);
            }
        } else if ((cfg->cold_anchor_only == 0 || n_tok <= 1) && cfg->cold_score_margin <= 0.0f) {
            for (int32_t t = 0; t < n_tok; ++t) {
                const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_f32(eff_row, n_exp, k_use, out_exp_ids + t * k_use);
            }
            if (cfg->max_cold_experts > 0) {
                enforce_max_cold_cap_in_place(
                    sel_eff, hot_mask, n_tok, n_exp, k_use, cfg->max_cold_experts, out_exp_ids);
            }
        } else {
            const int32_t elig_end = (cfg->cold_anchor_only != 0 && n_tok > 1) ? 1 : n_tok;
            const size_t elig_elems = static_cast<size_t>(elig_end) * static_cast<size_t>(n_exp);
            std::memcpy(elig_scores_buf, sel_eff, elig_elems * sizeof(float));

            if (cfg->cold_score_margin > 0.0f) {
                const double margin_d = static_cast<double>(cfg->cold_score_margin);
                for (int32_t t = 0; t < elig_end; ++t) {
                    const float* s_row = sel_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                    float* elig_row = elig_scores_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                    const float hot_kth = compute_hot_kth_score(s_row, hot_mask, n_exp, k_use);
                    const float min_cold_sel = static_cast<float>(
                        static_cast<double>(hot_kth) + margin_d * static_cast<double>(sel_std[t]));
                    for (int32_t e = 0; e < n_exp; ++e) {
                        if (hot_mask[e] == 0u && s_row[e] < min_cold_sel) {
                            elig_row[e] = kTp8LoopMaskedScoreFloor;
                        }
                    }
                }
            }

            for (int32_t t = 0; t < elig_end; ++t) {
                const float* elig_row = elig_scores_buf + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_f32(elig_row, n_exp, k_use, out_exp_ids + t * k_use);
            }
            if (cfg->max_cold_experts > 0) {
                enforce_max_cold_cap_in_place(
                    elig_scores_buf, hot_mask, elig_end, n_exp, k_use, cfg->max_cold_experts, out_exp_ids);
            }
            for (int32_t t = elig_end; t < n_tok; ++t) {
                const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
                pick_topk_row_masked_f32(eff_row, hot_mask, n_exp, k_use, out_exp_ids + t * k_use);
            }
        }
    } else {
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            pick_topk_row_f32(eff_row, n_exp, k_use, out_exp_ids + t * k_use);
        }
    }

    // 最終重みは必ず無バイアス `r_probs` から算出しトークン毎に総和 1.0 へ正規化
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        const int32_t* id_row = out_exp_ids + t * k_use;
        float* w_row = out_route_w + t * k_use;
        float sum_w = 0.0f;
        for (int32_t k = 0; k < k_use; ++k) {
            const float p = p_row[id_row[k]];
            w_row[k] = p;
            sum_w += p;
        }
        const float denom = sum_w + kTp8LoopRouteNormEps;
        for (int32_t k = 0; k < k_use; ++k) {
            w_row[k] /= denom;
        }
    }

    if (out_hot_selected != nullptr || out_cold_selected != nullptr || out_unique_selected != nullptr) {
        uint8_t seen[kTp8LoopMaxExperts] = {};
        int32_t n_uniq = 0;
        int32_t n_hot = 0;
        const int32_t total_pairs = n_tok * k_use;
        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t e = out_exp_ids[i];
            if (e >= 0 && e < n_exp && seen[e] == 0u) {
                seen[e] = 1u;
                ++n_uniq;
                if (has_hot && hot_mask[e] != 0u) {
                    ++n_hot;
                }
            }
        }
        if (out_unique_selected != nullptr) *out_unique_selected = n_uniq;
        if (out_hot_selected != nullptr) *out_hot_selected = n_hot;
        if (out_cold_selected != nullptr) *out_cold_selected = n_uniq - n_hot;
    }

    return 0;
}

// 投機検証ツリー (`n_tok > 1`) の MoE ユニーク選出数を `pool_cap` 以下へ圧縮する。
// 確定アンカー `t=0` の Top-K は 1 ビットも変更せず、投機枝 `t=1..n_tok-1` の選出候補だけを
// 「アンカーの Top-K + 投機枝側の無バイアス確率質量上位 (pool_cap - k_use) 件」の共有プールへ限定する。
static void compress_spec_branch_expert_pool(
    const float* r_probs,
    const float* sel_eff,
    const uint8_t* hot_mask,
    int32_t n_tok,
    int32_t n_exp,
    int32_t k_use,
    int32_t pool_cap,
    int32_t* exp_ids,
    float* route_w,
    int32_t* out_hot_selected,
    int32_t* out_cold_selected,
    int32_t* out_unique_selected) {
    if (n_tok <= 1 || pool_cap < k_use) {
        return;
    }

    uint8_t pool_mask[kTp8LoopMaxExperts] = {};
    int32_t pool_size = 0;
    // 1) 確定アンカー (t == 0) の Top-K は必ず無条件で共有プールへ登録
    for (int32_t k = 0; k < k_use; ++k) {
        const int32_t e = exp_ids[k];
        if (e >= 0 && e < n_exp && pool_mask[e] == 0u) {
            pool_mask[e] = 1u;
            ++pool_size;
        }
    }

    // 2) `pool_cap > k_use` の場合、投機枝 (t >= 1) で既に選ばれた候補から
    //    浅い高採択ノード (t = 1..4) を優先した深さ減衰付き無バイアス確率質量の上位
    //    `(pool_cap - pool_size)` 件を追加許可する (深い低確率枝による重要エキスパート押出しを防止)
    const int32_t extra_slots = pool_cap - pool_size;
    if (extra_slots > 0) {
        double branch_mass[kTp8LoopMaxExperts] = {};
        uint8_t branch_seen[kTp8LoopMaxExperts] = {};
        int32_t cand_exps[kTp8LoopMaxStepTokens * kTp8LoopMaxActiveK];
        int32_t n_cand = 0;
        for (int32_t t = 1; t < n_tok; ++t) {
            const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
            const int32_t* id_row = exp_ids + t * k_use;
            const double depth_w = 1.0 / (1.0 + kTp8LoopSpecPoolDepthDecay * static_cast<double>(t));
            for (int32_t k = 0; k < k_use; ++k) {
                const int32_t e = id_row[k];
                if (e < 0 || e >= n_exp || pool_mask[e] != 0u) {
                    continue;
                }
                branch_mass[e] += depth_w * static_cast<double>(p_row[e]);
                if (branch_seen[e] == 0u) {
                    branch_seen[e] = 1u;
                    cand_exps[n_cand++] = e;
                }
            }
        }
        const int32_t pick_n = std::min<int32_t>(extra_slots, n_cand);
        for (int32_t i = 0; i < pick_n; ++i) {
            int32_t best_j = i;
            for (int32_t j = i + 1; j < n_cand; ++j) {
                const int32_t ej = cand_exps[j];
                const int32_t eb = cand_exps[best_j];
                if (branch_mass[ej] > branch_mass[eb] ||
                    (branch_mass[ej] == branch_mass[eb] && ej < eb)) {
                    best_j = j;
                }
            }
            if (best_j != i) {
                std::swap(cand_exps[i], cand_exps[best_j]);
            }
            pool_mask[cand_exps[i]] = 1u;
            ++pool_size;
        }
    }

    // 3) 投機枝 (t = 1..n_tok-1) を共有プール内へ再選出 + 無バイアス `r_probs` で重み再正規化
    for (int32_t t = 1; t < n_tok; ++t) {
        const float* eff_row = sel_eff + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        int32_t* id_row = exp_ids + t * k_use;
        float* w_row = route_w + t * k_use;
        pick_topk_row_masked_f32(eff_row, pool_mask, n_exp, k_use, id_row);
        float sum_w = 0.0f;
        for (int32_t k = 0; k < k_use; ++k) {
            const float p = p_row[id_row[k]];
            w_row[k] = p;
            sum_w += p;
        }
        const float denom = sum_w + kTp8LoopRouteNormEps;
        for (int32_t k = 0; k < k_use; ++k) {
            w_row[k] /= denom;
        }
    }

    // 4) 圧縮後の実ユニーク数・ホット/コールド統計を再集計
    if (out_hot_selected != nullptr || out_cold_selected != nullptr || out_unique_selected != nullptr) {
        uint8_t seen[kTp8LoopMaxExperts] = {};
        int32_t n_uniq = 0;
        int32_t n_hot = 0;
        const bool has_hot = (hot_mask != nullptr);
        const int32_t total_pairs = n_tok * k_use;
        for (int32_t i = 0; i < total_pairs; ++i) {
            const int32_t e = exp_ids[i];
            if (e >= 0 && e < n_exp && seen[e] == 0u) {
                seen[e] = 1u;
                ++n_uniq;
                if (has_hot && hot_mask[e] != 0u) {
                    ++n_hot;
                }
            }
        }
        if (out_unique_selected != nullptr) *out_unique_selected = n_uniq;
        if (out_hot_selected != nullptr) *out_hot_selected = n_hot;
        if (out_cold_selected != nullptr) *out_cold_selected = n_uniq - n_hot;
    }
}

// 1 サブバッチ (`cur_n <= 16`) の MoE 実行をマルチ GPU または単一 GPU ABI へディスパッチする
static int32_t dispatch_moe_subbatch(
    const KimiTp8LoopContext* ctx,
    const LayerEntry& layer,
    const float* x_lat_sub,
    const int32_t* exp_ids_sub,
    const float* route_w_sub,
    int32_t cur_n,
    int32_t k_use,
    int32_t m_layer,
    float* y_lat_sub,
    double* out_sq2_ms,
    double* out_fine_ms,
    double* out_gpu_ms) {
    const char* sq2_cstr = layer.sq2_path.c_str();
    const char* fine_cstr = layer.fine_path.c_str();

    if (ctx->n_moe_gpus == 1 && ctx->moe_api.single_gpu_forward != nullptr) {
        double st[3] = {0.0, 0.0, 0.0};
        const int32_t rc = ctx->moe_api.single_gpu_forward(
            ctx->moe_handles[0],
            sq2_cstr,
            fine_cstr,
            x_lat_sub,
            exp_ids_sub,
            route_w_sub,
            y_lat_sub,
            cur_n,
            k_use,
            m_layer,
            st);
        if (rc == 0) {
            if (out_sq2_ms) *out_sq2_ms += st[0];
            if (out_fine_ms) *out_fine_ms += st[1];
            if (out_gpu_ms) *out_gpu_ms += st[2];
        }
        return rc;
    }

    if (ctx->moe_api.multi_gpu_forward == nullptr) {
        return kErrorMissingApiFn;
    }
    double max_sq2 = 0.0;
    double max_fine = 0.0;
    double max_gpu = 0.0;
    int32_t tot_uexp = 0;
    const int32_t rc = ctx->moe_api.multi_gpu_forward(
        ctx->moe_handles,
        ctx->n_moe_gpus,
        ctx->owner_lut,
        sq2_cstr,
        fine_cstr,
        x_lat_sub,
        exp_ids_sub,
        route_w_sub,
        cur_n,
        k_use,
        m_layer,
        y_lat_sub,
        &max_sq2,
        &max_fine,
        &max_gpu,
        &tot_uexp);
    if (rc == 0) {
        if (out_sq2_ms) *out_sq2_ms += max_sq2;
        if (out_fine_ms) *out_fine_ms += max_fine;
        if (out_gpu_ms) *out_gpu_ms += max_gpu;
    }
    return rc;
}

// ---- Phase 1 オートマトン型バックグラウンド先読みワーカー実装 ----
// 不変条件:
//   - ワーカーは `warm_dram_sq2_layer` (純 CPU `pread -> HostDramSq2Cache`、CUDA 呼出ゼロ) のみを呼ぶ。
//   - `bg_mutex` を保持したまま I/O や `join()` を実行しない (デッドロック・メインスレッド阻害ゼロ)。
static void bg_preload_worker_loop(KimiTp8LoopContext* ctx) {
    for (;;) {
        BgPreloadJob job{};
        {
            std::unique_lock<std::mutex> lk(ctx->bg_mutex);
            ctx->bg_cv.wait(lk, [ctx]() {
                return ctx->bg_stop || ctx->bg_count > 0;
            });
            if (ctx->bg_stop) {
                break;
            }
            job = ctx->bg_ring[ctx->bg_head];
            ctx->bg_head = (ctx->bg_head + 1) % kTp8LoopBgQueueCapacity;
            ctx->bg_count -= 1;
            ctx->bg_in_flight = true;
        }

        int32_t loaded_cnt = 0;
        int32_t cached_cnt = 0;
        const double t0 = now_ms();
        if (ctx->moe_api.warm_dram_sq2_layer != nullptr &&
            job.moe_handle != nullptr &&
            job.n_exps > 0) {
            const int32_t rc = ctx->moe_api.warm_dram_sq2_layer(
                job.moe_handle,
                job.sq2_path,
                job.layer_idx,
                job.exp_ids,
                job.n_exps,
                &loaded_cnt,
                &cached_cnt);
            if (rc != 0) {
                // 配下 I/O エラー時も負数加算・カウンタ破壊を防止して継続
                loaded_cnt = std::max<int32_t>(0, loaded_cnt);
                cached_cnt = std::max<int32_t>(0, cached_cnt);
            }
        }
        const double dt_ms = now_ms() - t0;

        {
            std::lock_guard<std::mutex> lk(ctx->bg_mutex);
            ctx->bg_loaded_exps += loaded_cnt;
            ctx->bg_already_cached_exps += cached_cnt;
            ctx->bg_worker_busy_ms += dt_ms;
            ctx->bg_in_flight = false;
            if (ctx->bg_count == 0) {
                ctx->bg_done_cv.notify_all();
            }
        }
    }
}

static void wait_bg_worker_idle(KimiTp8LoopContext* ctx) {
    std::unique_lock<std::mutex> lk(ctx->bg_mutex);
    if (!ctx->bg_worker_started) {
        return;
    }
    ctx->bg_done_cv.wait(lk, [ctx]() {
        return (ctx->bg_count == 0 && !ctx->bg_in_flight) || ctx->bg_stop;
    });
}

static void stop_bg_worker(KimiTp8LoopContext* ctx) {
    std::thread worker_to_join;
    {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (!ctx->bg_worker_started) {
            return;
        }
        // 破棄時は未着手キューを即破棄し、実行中 1 ジョブの完了後に即終了させる
        ctx->bg_stop = true;
        ctx->bg_head = 0;
        ctx->bg_tail = 0;
        ctx->bg_count = 0;
        ctx->bg_cv.notify_all();
        ctx->bg_done_cv.notify_all();
        worker_to_join = std::move(ctx->bg_worker);
        ctx->bg_worker_started = false;
    }
    if (worker_to_join.joinable()) {
        worker_to_join.join();
    }
}

// `scout_observe_layer_from_sel` 完了直後に、当該層の上位冷エキスパートを非ブロッキングで裏キューへ投入する。
// 失敗条件: キュー満杯やパス長超過時はメインスレッドをブロックせず安全にスキップする。
static void enqueue_layer_bg_preload_candidates(
    KimiTp8LoopContext* ctx,
    const KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const LayerEntry& layer,
    int32_t n_exp) {
    const int32_t max_k = std::min<int32_t>(ctx->bg_max_experts_per_layer, kTp8LoopBgMaxExpsPerJob);
    if (max_k <= 0 || ctx->n_moe_gpus <= 0 || ctx->moe_handles[0] == nullptr) {
        return;
    }
    if (layer.sq2_path.empty() || layer.sq2_path.size() >= kTp8LoopBgMaxPathBytes) {
        return;
    }

    const size_t layer_base =
        static_cast<size_t>(layer_idx) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
    const double min_mass = static_cast<double>(ctx->bg_min_neural_mass);

    int32_t n_qual = 0;
    for (int32_t e = 0; e < n_exp; ++e) {
        const size_t slot = layer_base + static_cast<size_t>(e);
        const int32_t hits = scout->layer_hits[slot];
        if (hits <= 0) continue;
        const double mass = scout->layer_mass[slot];
        if (mass < min_mass) continue;
        BgScoutCandidate& c = ctx->bg_cand_scratch[n_qual++];
        c.exp_id = e;
        c.hits = hits;
        c.mass = mass;
        c.max_margin = scout->layer_max_margin[slot];
    }
    if (n_qual == 0) {
        return;
    }

    auto cand_better = [](const BgScoutCandidate& a, const BgScoutCandidate& b) {
        if (a.mass != b.mass) return a.mass > b.mass;
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.max_margin != b.max_margin) return a.max_margin > b.max_margin;
        return a.exp_id < b.exp_id;
    };
    const int32_t take_k = std::min<int32_t>(n_qual, max_k);
    if (n_qual > take_k) {
        std::partial_sort(
            ctx->bg_cand_scratch,
            ctx->bg_cand_scratch + take_k,
            ctx->bg_cand_scratch + n_qual,
            cand_better);
    } else {
        std::sort(ctx->bg_cand_scratch, ctx->bg_cand_scratch + n_qual, cand_better);
    }

    BgPreloadJob job{};
    job.moe_handle = ctx->moe_handles[0];
    job.layer_idx = layer_idx;
    job.n_exps = 0;
    for (int32_t i = 0; i < take_k; ++i) {
        const int32_t e = ctx->bg_cand_scratch[i].exp_id;
        const size_t slot = layer_base + static_cast<size_t>(e);
        // マルチチャンク Phase 1 および NeuralLink 先読みで既に投入済みのエキスパートは再投入しない
        if (ctx->bg_enqueued_bitmap[slot] != 0u ||
            (ctx->nl_csr_loaded && ctx->nl_step_enqueued_bitmap[slot] != 0u)) {
            continue;
        }
        job.exp_ids[job.n_exps++] = e;
    }
    if (job.n_exps == 0) {
        return;
    }

    std::memcpy(job.sq2_path, layer.sq2_path.c_str(), layer.sq2_path.size() + 1u);

    bool pushed = false;
    {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (ctx->bg_worker_started && !ctx->bg_stop && ctx->bg_count < kTp8LoopBgQueueCapacity) {
            ctx->bg_ring[ctx->bg_tail] = job;
            ctx->bg_tail = (ctx->bg_tail + 1) % kTp8LoopBgQueueCapacity;
            ctx->bg_count += 1;
            ctx->bg_enqueued_exps += job.n_exps;
            pushed = true;
        }
    }
    if (pushed) {
        for (int32_t i = 0; i < job.n_exps; ++i) {
            ctx->bg_enqueued_bitmap[layer_base + static_cast<size_t>(job.exp_ids[i])] = 1u;
        }
        ctx->bg_cv.notify_one();
    }
}

// 層 `src_layer_idx` の活性エキスパート集合 (`exp_ids_scratch`, `route_w_scratch`) から
// 登録済み CSR 遷移グラフを辿り、未来層 `dst_layer ∈ [L+1 .. min(92, L+3)]` の上位冷エキスパートを
// 非ブロッキングで裏 CPU ワーカーへ投入する (`NeuralLinkAutomaton.predict_lookahead_from_layer` と同型)。
// タイミング不変条件: 層 `L` の GPU MoE 実行前に呼ばれるため、層 `L+1` 到達前に DRAM ステージングを開始できる。
static void enqueue_neural_link_lookahead(
    KimiTp8LoopContext* ctx,
    int32_t src_layer_idx,
    int32_t n_tok,
    int32_t k_use,
    int32_t n_exp,
    bool sync_to_scout_bitmap) {
    if (!ctx->nl_csr_loaded ||
        ctx->nl_max_lookahead_exps_per_layer <= 0 ||
        ctx->n_moe_gpus <= 0 ||
        ctx->moe_handles[0] == nullptr ||
        src_layer_idx < 1 ||
        src_layer_idx >= kTp8LoopNumLayersTotal - 1) {
        return;
    }

    // 1) 層 `src_layer_idx` の活性エキスパート重みを集約し L1 正規化 (`sum w_u == 1.0`)
    const int32_t total_pairs = n_tok * k_use;
    int32_t n_act = 0;
    float total_w = 0.0f;
    for (int32_t i = 0; i < total_pairs; ++i) {
        const int32_t u = ctx->exp_ids_scratch[i];
        const float w = ctx->route_w_scratch[i];
        if (u < 0 || u >= n_exp || !(w > 0.0f)) continue;
        if (ctx->nl_active_w_scratch[u] == 0.0f) {
            ctx->nl_active_ids_scratch[n_act++] = u;
        }
        ctx->nl_active_w_scratch[u] += w;
        total_w += w;
    }
    if (n_act == 0 || total_w <= kNeuralLinkWeightEps) {
        for (int32_t i = 0; i < n_act; ++i) {
            ctx->nl_active_w_scratch[ctx->nl_active_ids_scratch[i]] = 0.0f;
        }
        return;
    }
    const float inv_total_w = 1.0f / total_w;

    // 2) CSR 出力辺を走査して `L+1..min(92, L+3)` 各ホップへ重み付き遷移スコアを累積
    const int32_t max_dst_layer =
        std::min<int32_t>(kTp8LoopNumLayersTotal - 1, src_layer_idx + kTp8LoopNeuralLinkMaxHops);
    int32_t n_touched[kTp8LoopNeuralLinkMaxHops] = {};
    const int32_t node_base = src_layer_idx * n_exp;
    const int32_t* indptr = ctx->nl_indptr.data();
    const uint16_t* dst_layers = ctx->nl_dst_layers.data();
    const uint16_t* dst_exps = ctx->nl_dst_exps.data();
    const float* weights = ctx->nl_weights.data();

    for (int32_t i = 0; i < n_act; ++i) {
        const int32_t u = ctx->nl_active_ids_scratch[i];
        const float w_u = ctx->nl_active_w_scratch[u] * inv_total_w;
        ctx->nl_active_w_scratch[u] = 0.0f;

        const int32_t row_id = node_base + u;
        const int32_t beg = indptr[row_id];
        const int32_t end = indptr[row_id + 1];
        for (int32_t ei = beg; ei < end; ++ei) {
            const int32_t dl = static_cast<int32_t>(dst_layers[ei]);
            if (dl <= src_layer_idx || dl > max_dst_layer) continue;
            const int32_t hop = dl - (src_layer_idx + 1);
            const int32_t de = static_cast<int32_t>(dst_exps[ei]);
            const float ew = weights[ei];
            if (de < 0 || de >= n_exp || !(ew > 0.0f)) continue;
            float& sc = ctx->nl_hop_scores_scratch[hop][de];
            if (sc == 0.0f) {
                ctx->nl_hop_touched_scratch[hop][n_touched[hop]++] = de;
            }
            sc += w_u * ew;
        }
    }

    // 3) 各未来層 `dst_l` で常駐ホット除外 + 重複投入除外 + 上位 `max_lookahead_exps_per_layer` を裏投入
    const int32_t max_k = std::min<int32_t>(ctx->nl_max_lookahead_exps_per_layer, kTp8LoopBgMaxExpsPerJob);
    const float min_w = ctx->nl_min_weight;
    auto cand_better = [](const NeuralLinkCand& a, const NeuralLinkCand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.exp_id < b.exp_id;
    };

    for (int32_t hop = 0; hop < kTp8LoopNeuralLinkMaxHops; ++hop) {
        const int32_t touched_cnt = n_touched[hop];
        if (touched_cnt == 0) continue;
        const int32_t dst_l = src_layer_idx + 1 + hop;
        const LayerEntry* dst_entry =
            (dst_l >= 1 && dst_l < kTp8LoopNumLayersTotal) ? &ctx->layers[dst_l] : nullptr;
        const bool can_enqueue_layer =
            (dst_entry != nullptr &&
             dst_entry->configured &&
             !dst_entry->sq2_path.empty() &&
             dst_entry->sq2_path.size() < kTp8LoopBgMaxPathBytes);

        const uint8_t* dst_hot = nullptr;
        if (can_enqueue_layer && ctx->moe_api.get_layer_hot_bitmap != nullptr) {
            std::memset(ctx->nl_dst_hot_scratch, 0, static_cast<size_t>(n_exp));
            for (int32_t g = 0; g < ctx->n_moe_gpus; ++g) {
                (void)ctx->moe_api.get_layer_hot_bitmap(ctx->moe_handles[g], dst_l, ctx->nl_dst_hot_scratch);
            }
            dst_hot = ctx->nl_dst_hot_scratch;
        }

        const size_t dst_base =
            static_cast<size_t>(dst_l) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
        int32_t n_qual = 0;
        for (int32_t ti = 0; ti < touched_cnt; ++ti) {
            const int32_t de = ctx->nl_hop_touched_scratch[hop][ti];
            const float sc = ctx->nl_hop_scores_scratch[hop][de];
            ctx->nl_hop_scores_scratch[hop][de] = 0.0f;  // O(touched) ゼロクリア
            if (!can_enqueue_layer) continue;
            if (sc < min_w) continue;
            if (dst_hot != nullptr && dst_hot[de] != 0u) continue;
            const size_t slot = dst_base + static_cast<size_t>(de);
            if (ctx->nl_step_enqueued_bitmap[slot] != 0u || ctx->bg_enqueued_bitmap[slot] != 0u) {
                continue;
            }
            ctx->nl_cand_scratch[n_qual++] = NeuralLinkCand{de, sc};
        }
        if (n_qual == 0) continue;

        const int32_t take_k = std::min<int32_t>(n_qual, max_k);
        if (n_qual > take_k) {
            std::partial_sort(
                ctx->nl_cand_scratch,
                ctx->nl_cand_scratch + take_k,
                ctx->nl_cand_scratch + n_qual,
                cand_better);
        } else {
            std::sort(ctx->nl_cand_scratch, ctx->nl_cand_scratch + n_qual, cand_better);
        }

        BgPreloadJob job{};
        job.moe_handle = ctx->moe_handles[0];
        job.layer_idx = dst_l;
        job.n_exps = take_k;
        for (int32_t i = 0; i < take_k; ++i) {
            job.exp_ids[i] = ctx->nl_cand_scratch[i].exp_id;
        }
        std::memcpy(job.sq2_path, dst_entry->sq2_path.c_str(), dst_entry->sq2_path.size() + 1u);

        bool pushed = false;
        {
            std::lock_guard<std::mutex> lk(ctx->bg_mutex);
            if (ctx->bg_worker_started && !ctx->bg_stop && ctx->bg_count < kTp8LoopBgQueueCapacity) {
                ctx->bg_ring[ctx->bg_tail] = job;
                ctx->bg_tail = (ctx->bg_tail + 1) % kTp8LoopBgQueueCapacity;
                ctx->bg_count += 1;
                ctx->bg_enqueued_exps += job.n_exps;
                pushed = true;
            }
        }
        if (pushed) {
            for (int32_t i = 0; i < job.n_exps; ++i) {
                const size_t slot = dst_base + static_cast<size_t>(job.exp_ids[i]);
                ctx->nl_step_enqueued_bitmap[slot] = 1u;
                if (sync_to_scout_bitmap) {
                    ctx->bg_enqueued_bitmap[slot] = 1u;
                }
            }
            ctx->bg_cv.notify_one();
        }
    }
}

}  // namespace

extern "C" {

void kimi_tp8_loop_destroy(void* handle);

void* kimi_tp8_loop_create(
    const KimiTp8LoopSpineApi* spine_api,
    const KimiTp8LoopMoeApi* moe_api,
    int32_t n_experts) {
    if (spine_api == nullptr || moe_api == nullptr) {
        return nullptr;
    }
    if (spine_api->spine_handle == nullptr ||
        spine_api->begin_step == nullptr ||
        spine_api->kda_layer_step == nullptr ||
        spine_api->dsa_layer_step == nullptr ||
        spine_api->dense_mlp_step == nullptr ||
        spine_api->moe_pre_step == nullptr ||
        spine_api->moe_post_step == nullptr) {
        return nullptr;
    }
    if (moe_api->multi_gpu_forward == nullptr && moe_api->single_gpu_forward == nullptr) {
        return nullptr;
    }
    if (n_experts <= 0 || n_experts > kTp8LoopMaxExperts) {
        return nullptr;
    }

    auto* ctx = new KimiTp8LoopContext();
    ctx->spine_api = *spine_api;
    ctx->moe_api = *moe_api;
    ctx->n_experts = n_experts;

    // CUDA ランタイム (`libcudart`) または Driver (`libcuda.so.1` の `cuMemHostRegister_v2`) を動的解決する。
    // `nvcc` の既定静的リンク環境でも `libcuda.so.1` 経由で `pinned_dma=5/5` を確立し、CPU 環境では安全に通常メモリへフォールバック。
    try_resolve_cuda_host_register(&ctx->pin_api);

    const size_t hidden_bytes =
        static_cast<size_t>(kTp8LoopMaxStepTokens) * static_cast<size_t>(kTp8LoopHiddenDim) * sizeof(float);
    const size_t logits_bytes =
        static_cast<size_t>(kTp8LoopMaxStepTokens) * static_cast<size_t>(n_experts) * sizeof(float);
    const size_t latent_bytes =
        static_cast<size_t>(kTp8LoopMaxStepTokens) * static_cast<size_t>(kTp8LoopLatentDim) * sizeof(float);

    if (!ctx->h_embed_buf.allocate(hidden_bytes, ctx->pin_api) ||
        !ctx->h_normed_buf.allocate(hidden_bytes, ctx->pin_api) ||
        !ctx->r_logits_buf.allocate(logits_bytes, ctx->pin_api) ||
        !ctx->x_lat_buf.allocate(latent_bytes, ctx->pin_api) ||
        !ctx->y_lat_buf.allocate(latent_bytes, ctx->pin_api)) {
        kimi_tp8_loop_destroy(static_cast<void*>(ctx));
        return nullptr;
    }

    // Prefill-HARQ 方式 A のオプトイン環境変数読み込み (既定 0 = 従来互換)
    if (const char* env_ha = std::getenv("KIMI_V7_PREFILL_HARQ_A")) {
        ctx->prefill_harq_a_enabled = (std::atoi(env_ha) != 0) ? 1 : 0;
    }
    if (const char* env_et = std::getenv("KIMI_V7_PREFILL_HARQ_EXPOSURE_THRESH")) {
        const float v = static_cast<float>(std::atof(env_et));
        if (v >= 0.0f && v <= 1.0f) ctx->prefill_harq_a_exposure_thresh = v;
    }
    if (const char* env_mt = std::getenv("KIMI_V7_PREFILL_HARQ_MID_EXPOSURE")) {
        const float v = static_cast<float>(std::atof(env_mt));
        if (v >= 0.0f && v <= 1.0f) ctx->prefill_harq_a_mid_exposure_thresh = v;
    }
    if (const char* env_df = std::getenv("KIMI_V7_PREFILL_HARQ_DRAM_FREE")) {
        ctx->prefill_harq_a_dram_free = (std::atoi(env_df) != 0) ? 1 : 0;
    }
    if (const char* env_pc = std::getenv("KIMI_V7_PREFILL_HARQ_PROMPT_CAP")) {
        ctx->prefill_harq_a_prompt_cap = std::max(0, std::atoi(env_pc));
    }

    return static_cast<void*>(ctx);
}

void kimi_tp8_loop_destroy(void* handle) {
    if (handle == nullptr) return;
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    // バッファ・コンテキスト解放より先に裏 I/O ワーカーを確実に停止・join する
    stop_bg_worker(ctx);
    ctx->h_embed_buf.release(ctx->pin_api);
    ctx->h_normed_buf.release(ctx->pin_api);
    ctx->r_logits_buf.release(ctx->pin_api);
    ctx->x_lat_buf.release(ctx->pin_api);
    ctx->y_lat_buf.release(ctx->pin_api);
    delete ctx;
}

int32_t kimi_tp8_loop_get_info(void* handle, KimiTp8LoopInfo* out_info) {
    if (handle == nullptr || out_info == nullptr) {
        return kErrorInvalidArg;
    }
    const auto* ctx = static_cast<const KimiTp8LoopContext*>(handle);
    int32_t pinned_cnt = 0;
    if (ctx->h_embed_buf.pinned) ++pinned_cnt;
    if (ctx->h_normed_buf.pinned) ++pinned_cnt;
    if (ctx->r_logits_buf.pinned) ++pinned_cnt;
    if (ctx->x_lat_buf.pinned) ++pinned_cnt;
    if (ctx->y_lat_buf.pinned) ++pinned_cnt;

    int32_t cfg_layers = 0;
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        if (ctx->layers[il].configured) ++cfg_layers;
    }

    out_info->n_experts = ctx->n_experts;
    out_info->pinned_buffer_count = pinned_cnt;
    out_info->total_buffer_count = 5;
    out_info->n_configured_layers = cfg_layers;
    out_info->n_moe_gpus = ctx->n_moe_gpus;
    out_info->moe_evict_pagecache = ctx->moe_evict_pagecache;
    out_info->spec_prefetch = ctx->spec_prefetch;
    out_info->_reserved_pad = 0;
    out_info->total_dma_bytes = static_cast<int64_t>(
        ctx->h_embed_buf.bytes +
        ctx->h_normed_buf.bytes +
        ctx->r_logits_buf.bytes +
        ctx->x_lat_buf.bytes +
        ctx->y_lat_buf.bytes);
    return 0;
}

int32_t kimi_tp8_loop_get_abi_sizes(KimiTp8LoopAbiSizes* out_sizes) {
    if (out_sizes == nullptr) {
        return kErrorInvalidArg;
    }
    out_sizes->sizeof_tree_verify_plan = static_cast<int64_t>(sizeof(KimiTp8LoopTreeVerifyPlan));
    out_sizes->sizeof_spine_api = static_cast<int64_t>(sizeof(KimiTp8LoopSpineApi));
    out_sizes->sizeof_moe_api = static_cast<int64_t>(sizeof(KimiTp8LoopMoeApi));
    out_sizes->sizeof_route_config = static_cast<int64_t>(sizeof(KimiTp8LoopRouteConfig));
    out_sizes->sizeof_step_stats = static_cast<int64_t>(sizeof(KimiTp8LoopStepStats));
    out_sizes->sizeof_scout_stats = static_cast<int64_t>(sizeof(KimiTp8LoopScoutStats));
    out_sizes->sizeof_info = static_cast<int64_t>(sizeof(KimiTp8LoopInfo));
    return 0;
}

int32_t kimi_tp8_loop_get_pinned_io_ptrs(
    void* handle,
    float** out_h_embed_buf,
    float** out_h_normed_buf) {
    if (handle == nullptr) {
        return kErrorInvalidArg;
    }
    const auto* ctx = static_cast<const KimiTp8LoopContext*>(handle);
    if (out_h_embed_buf != nullptr) *out_h_embed_buf = ctx->h_embed_buf.as_f32();
    if (out_h_normed_buf != nullptr) *out_h_normed_buf = ctx->h_normed_buf.as_f32();
    return 0;
}

int32_t kimi_tp8_loop_configure_moe_pool(
    void* handle,
    void* const* moe_handles,
    int32_t n_moe_gpus,
    const int32_t* owner_lut,
    int32_t n_experts,
    int32_t moe_evict_pagecache,
    int32_t spec_prefetch) {
    if (handle == nullptr || moe_handles == nullptr || owner_lut == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (n_moe_gpus <= 0 || n_moe_gpus > kTp8LoopMaxMoeGpus || n_experts != ctx->n_experts) {
        return kErrorInvalidArg;
    }
    for (int32_t g = 0; g < n_moe_gpus; ++g) {
        if (moe_handles[g] == nullptr) {
            return kErrorInvalidArg;
        }
    }
    for (int32_t e = 0; e < n_experts; ++e) {
        if (owner_lut[e] < 0 || owner_lut[e] >= n_moe_gpus) {
            return kErrorInvalidArg;
        }
    }
    // 裏ワーカーが旧 `moe_handles[0]` を実行中であれば安全に完了を待ってから差し替える
    wait_bg_worker_idle(ctx);
    for (int32_t g = 0; g < n_moe_gpus; ++g) {
        ctx->moe_handles[g] = moe_handles[g];
    }
    for (int32_t g = n_moe_gpus; g < kTp8LoopMaxMoeGpus; ++g) {
        ctx->moe_handles[g] = nullptr;
    }
    std::memcpy(ctx->owner_lut, owner_lut, static_cast<size_t>(n_experts) * sizeof(int32_t));
    ctx->n_moe_gpus = n_moe_gpus;
    ctx->moe_evict_pagecache = (moe_evict_pagecache != 0) ? 1 : 0;
    ctx->spec_prefetch = (spec_prefetch != 0) ? 1 : 0;
    return 0;
}

int32_t kimi_tp8_loop_configure_layer(
    void* handle,
    int32_t layer_idx,
    int32_t is_dsa,
    const float* r_bias,
    const char* sq2_path,
    const char* fine_path,
    int32_t default_m_active) {
    if (handle == nullptr || layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal || default_m_active < 0) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (layer_idx >= 1) {
        if (r_bias == nullptr || sq2_path == nullptr || sq2_path[0] == '\0') {
            return kErrorInvalidArg;
        }
    }

    LayerEntry& entry = ctx->layers[layer_idx];
    entry.is_dsa = (is_dsa != 0) ? 1 : 0;
    entry.default_m_active = default_m_active;
    if (layer_idx >= 1) {
        entry.r_bias.assign(r_bias, r_bias + ctx->n_experts);
        entry.sq2_path = sq2_path;
        entry.fine_path = (fine_path != nullptr) ? fine_path : "";
    } else {
        entry.r_bias.clear();
        entry.sq2_path.clear();
        entry.fine_path.clear();
    }
    entry.configured = true;
    return 0;
}

int32_t kimi_tp8_loop_reset_prefetch_history(void* handle) {
    if (handle == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        ctx->prev_layer_exps[il].clear();
    }
    return 0;
}

int32_t kimi_tp8_loop_set_scout_bg_preload(
    void* handle,
    int32_t enabled,
    int32_t max_experts_per_layer,
    float min_neural_mass) {
    if (handle == nullptr ||
        max_experts_per_layer < 0 ||
        std::isnan(min_neural_mass) ||
        min_neural_mass < 0.0f) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    const int32_t eff_enabled = (enabled != 0) ? 1 : 0;
    const int32_t clamped_max = std::min<int32_t>(max_experts_per_layer, kTp8LoopBgMaxExpsPerJob);

    ctx->bg_preload_enabled = eff_enabled;
    ctx->bg_max_experts_per_layer = clamped_max;
    ctx->bg_min_neural_mass = min_neural_mass;

    // `enabled != 0` かつ `warm_dram_sq2_layer != nullptr` の場合のみ常駐ワーカーを遅延起動する
    if (eff_enabled != 0 && ctx->moe_api.warm_dram_sq2_layer != nullptr) {
        std::memset(ctx->bg_enqueued_bitmap, 0, sizeof(ctx->bg_enqueued_bitmap));
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (!ctx->bg_worker_started) {
            ctx->bg_stop = false;
            ctx->bg_worker = std::thread(bg_preload_worker_loop, ctx);
            ctx->bg_worker_started = true;
        }
    }
    return 0;
}

int32_t kimi_tp8_loop_flush_bg_preload(
    void* handle,
    int32_t* out_enqueued,
    int32_t* out_loaded,
    int32_t* out_already_cached,
    double* out_bg_ms) {
    if (handle == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    int32_t enq = 0;
    int32_t ld = 0;
    int32_t cached = 0;
    double bg_ms = 0.0;
    {
        std::unique_lock<std::mutex> lk(ctx->bg_mutex);
        if (ctx->bg_worker_started) {
            ctx->bg_done_cv.wait(lk, [ctx]() {
                return (ctx->bg_count == 0 && !ctx->bg_in_flight) || ctx->bg_stop;
            });
        }
        enq = ctx->bg_enqueued_exps;
        ld = ctx->bg_loaded_exps;
        cached = ctx->bg_already_cached_exps;
        bg_ms = ctx->bg_worker_busy_ms;
        ctx->bg_enqueued_exps = 0;
        ctx->bg_loaded_exps = 0;
        ctx->bg_already_cached_exps = 0;
        ctx->bg_worker_busy_ms = 0.0;
    }
    std::memset(ctx->bg_enqueued_bitmap, 0, sizeof(ctx->bg_enqueued_bitmap));
    if (out_enqueued != nullptr) *out_enqueued = enq;
    if (out_loaded != nullptr) *out_loaded = ld;
    if (out_already_cached != nullptr) *out_already_cached = cached;
    if (out_bg_ms != nullptr) *out_bg_ms = bg_ms;
    return 0;
}

int32_t kimi_tp8_loop_set_neural_link_csr(
    void* handle,
    const int32_t* indptr,
    int32_t indptr_len,
    const int32_t* dst_layers,
    const int32_t* dst_exps,
    const float* weights,
    int32_t nnz,
    int32_t max_lookahead_exps_per_layer,
    float min_weight) {
    if (handle == nullptr ||
        nnz < 0 ||
        max_lookahead_exps_per_layer < 0 ||
        std::isnan(min_weight) ||
        min_weight < 0.0f) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);

    // `nnz == 0` または `indptr == nullptr` で CSR 先読みを安全にクリアする
    if (nnz == 0 || indptr == nullptr) {
        ctx->nl_csr_loaded = false;
        ctx->nl_indptr.clear();
        ctx->nl_dst_layers.clear();
        ctx->nl_dst_exps.clear();
        ctx->nl_weights.clear();
        ctx->nl_max_lookahead_exps_per_layer =
            std::min<int32_t>(max_lookahead_exps_per_layer, kTp8LoopBgMaxExpsPerJob);
        ctx->nl_min_weight = min_weight;
        return 0;
    }

    const int32_t expected_indptr_len = kTp8LoopNumLayersTotal * ctx->n_experts + 1;
    if (indptr_len != expected_indptr_len ||
        dst_layers == nullptr ||
        dst_exps == nullptr ||
        weights == nullptr) {
        return kErrorInvalidArg;
    }
    if (indptr[0] != 0 || indptr[indptr_len - 1] != nnz) {
        return kErrorInvalidArg;
    }
    for (int32_t i = 0; i < indptr_len - 1; ++i) {
        if (indptr[i] < 0 || indptr[i] > indptr[i + 1]) {
            return kErrorInvalidArg;
        }
    }

    // 検証済みの一時配列を構築してからスワップするため、不正入力時も既存 CSR を破壊しない
    std::vector<int32_t> new_indptr(indptr, indptr + indptr_len);
    std::vector<uint16_t> new_dst_layers(static_cast<size_t>(nnz));
    std::vector<uint16_t> new_dst_exps(static_cast<size_t>(nnz));
    std::vector<float> new_weights(static_cast<size_t>(nnz));
    for (int32_t i = 0; i < nnz; ++i) {
        const int32_t dl = dst_layers[i];
        const int32_t de = dst_exps[i];
        const float w = weights[i];
        if (dl < 1 || dl >= kTp8LoopNumLayersTotal ||
            de < 0 || de >= ctx->n_experts ||
            !std::isfinite(w) || w < 0.0f) {
            return kErrorInvalidArg;
        }
        new_dst_layers[static_cast<size_t>(i)] = static_cast<uint16_t>(dl);
        new_dst_exps[static_cast<size_t>(i)] = static_cast<uint16_t>(de);
        new_weights[static_cast<size_t>(i)] = w;
    }

    ctx->nl_indptr.swap(new_indptr);
    ctx->nl_dst_layers.swap(new_dst_layers);
    ctx->nl_dst_exps.swap(new_dst_exps);
    ctx->nl_weights.swap(new_weights);
    ctx->nl_max_lookahead_exps_per_layer =
        std::min<int32_t>(max_lookahead_exps_per_layer, kTp8LoopBgMaxExpsPerJob);
    ctx->nl_min_weight = min_weight;
    ctx->nl_csr_loaded = true;

    if (ctx->bg_preload_enabled != 0 && ctx->moe_api.warm_dram_sq2_layer != nullptr) {
        std::lock_guard<std::mutex> lk(ctx->bg_mutex);
        if (!ctx->bg_worker_started) {
            ctx->bg_stop = false;
            ctx->bg_worker = std::thread(bg_preload_worker_loop, ctx);
            ctx->bg_worker_started = true;
        }
    }
    return 0;
}

void kimi_tp8_loop_scout_stats_reset(
    KimiTp8LoopScoutStats* scout,
    float min_score_margin,
    int32_t n_experts) {
    if (scout == nullptr) return;
    scout->min_score_margin = (min_score_margin >= 0.0f) ? min_score_margin : 0.0f;
    scout->n_experts = (n_experts > 0 && n_experts <= kTp8LoopMaxExperts) ? n_experts : kTp8LoopNumExpertsTotal;
    scout->total_hot_mass = 0.0;
    scout->total_mass = 0.0;
    scout->observed_calls = 0;
    scout->_reserved_pad = 0;
    constexpr size_t kTotalSlots = static_cast<size_t>(kTp8LoopNumLayersTotal) * static_cast<size_t>(kTp8LoopNumExpertsTotal);
    std::memset(scout->layer_mass, 0, kTotalSlots * sizeof(double));
    std::memset(scout->layer_hits, 0, kTotalSlots * sizeof(int32_t));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < kTotalSlots; ++i) {
        scout->layer_max_margin[i] = neg_inf;
    }
}

int32_t kimi_tp8_loop_select_routed_experts(
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,
    int32_t n_tok,
    const KimiTp8LoopRouteConfig* route_cfg,
    int32_t* out_exp_ids,
    float* out_route_w,
    int32_t* out_hot_selected,
    int32_t* out_cold_selected,
    int32_t* out_unique_selected) {
    if (route_cfg == nullptr || n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        route_cfg->n_experts <= 0 || route_cfg->n_experts > kTp8LoopMaxExperts) {
        return kErrorInvalidArg;
    }
    const size_t mat_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(route_cfg->n_experts);
    std::vector<float> sel_buf(mat_elems);
    std::vector<float> sel_eff_buf(mat_elems);
    std::vector<float> elig_scores_buf(mat_elems);
    return select_routed_experts_core(
        r_probs,
        r_bias,
        hot_mask,
        n_tok,
        route_cfg,
        sel_buf.data(),
        sel_eff_buf.data(),
        elig_scores_buf.data(),
        out_exp_ids,
        out_route_w,
        out_hot_selected,
        out_cold_selected,
        out_unique_selected);
}

int32_t kimi_tp8_loop_scout_observe_layer(
    KimiTp8LoopScoutStats* scout,
    int32_t layer_idx,
    const float* r_probs,
    const float* r_bias,
    const uint8_t* hot_mask,
    int32_t n_tok,
    int32_t k_active) {
    if (scout == nullptr || r_probs == nullptr || r_bias == nullptr ||
        layer_idx < 0 || layer_idx >= kTp8LoopNumLayersTotal ||
        n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        k_active <= 0 || k_active > kTp8LoopMaxActiveK) {
        return kErrorInvalidArg;
    }
    const int32_t n_exp = scout->n_experts;
    if (n_exp <= 0 || n_exp > kTp8LoopMaxExperts) {
        return kErrorInvalidArg;
    }
    std::vector<float> sel_mat(static_cast<size_t>(n_tok) * static_cast<size_t>(n_exp));
    for (int32_t t = 0; t < n_tok; ++t) {
        const float* p_row = r_probs + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        float* s_row = sel_mat.data() + static_cast<size_t>(t) * static_cast<size_t>(n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            s_row[e] = p_row[e] + r_bias[e];
        }
    }
    scout_observe_layer_from_sel(scout, layer_idx, r_probs, sel_mat.data(), hot_mask, n_tok, n_exp, k_active);
    return 0;
}

int32_t kimi_tp8_loop_configure_pipeline_spine(
    void* handle,
    void* const* layer_spine_handles,
    int32_t n_layers,
    KimiTp8HandoffStateFn handoff_fn,
    KimiTp8HandoffStateFn sync_aux_fn) {
    if (!handle) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (layer_spine_handles == nullptr || n_layers <= 0) {
        ctx->pipeline_spine_enabled = false;
        std::memset(ctx->pipeline_spine_handles, 0, sizeof(ctx->pipeline_spine_handles));
        ctx->pipeline_handoff_fn = nullptr;
        ctx->pipeline_sync_aux_fn = nullptr;
        return 0;
    }
    if (n_layers > kTp8LoopNumLayersTotal || handoff_fn == nullptr) {
        return kErrorInvalidArg;
    }
    for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
        ctx->pipeline_spine_handles[il] = (il < n_layers && layer_spine_handles[il] != nullptr)
            ? layer_spine_handles[il]
            : ctx->spine_api.spine_handle;
    }
    ctx->pipeline_handoff_fn = handoff_fn;
    ctx->pipeline_sync_aux_fn = sync_aux_fn;
    ctx->pipeline_spine_enabled = true;
    return 0;
}

static inline void* resolve_layer_spine_handle(const KimiTp8LoopContext* ctx, int32_t layer_idx) {
    if (ctx->pipeline_spine_enabled &&
        layer_idx >= 0 &&
        layer_idx < kTp8LoopNumLayersTotal &&
        ctx->pipeline_spine_handles[layer_idx] != nullptr) {
        return ctx->pipeline_spine_handles[layer_idx];
    }
    return ctx->spine_api.spine_handle;
}

int32_t kimi_tp8_loop_set_spec_ffn_approx(
    void* handle,
    int32_t branch_expert_pool_cap,
    const uint8_t* layer_skip_mask_93) {
    if (!handle || branch_expert_pool_cap < 0) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (branch_expert_pool_cap > ctx->n_experts) {
        branch_expert_pool_cap = ctx->n_experts;
    }
    ctx->spec_branch_pool_cap = branch_expert_pool_cap;
    if (layer_skip_mask_93 != nullptr) {
        for (int32_t il = 0; il < kTp8LoopNumLayersTotal; ++il) {
            ctx->spec_layer_skip_mask[il] = (il >= 1 && layer_skip_mask_93[il] != 0u) ? 1u : 0u;
        }
    } else {
        std::memset(ctx->spec_layer_skip_mask, 0, sizeof(ctx->spec_layer_skip_mask));
    }
    return 0;
}

int32_t kimi_tp8_loop_set_dram_bitmap_fn(
    void* handle,
    KimiMoeGetLayerHotBitmapFn dram_bitmap_fn) {
    if (!handle) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    ctx->dram_bitmap_fn = dram_bitmap_fn;
    return 0;
}

int32_t kimi_tp8_loop_set_prefill_harq_config(
    void* handle,
    int32_t enabled,
    float exposure_thresh,
    float mid_exposure_thresh,
    int32_t dram_free_enabled,
    int32_t prompt_cap_per_layer) {
    if (!handle ||
        exposure_thresh < 0.0f || exposure_thresh > 1.0f ||
        mid_exposure_thresh < 0.0f || mid_exposure_thresh > 1.0f ||
        prompt_cap_per_layer < 0) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    ctx->prefill_harq_a_enabled = (enabled != 0) ? 1 : 0;
    ctx->prefill_harq_a_exposure_thresh = exposure_thresh;
    ctx->prefill_harq_a_mid_exposure_thresh =
        (mid_exposure_thresh >= exposure_thresh) ? mid_exposure_thresh : exposure_thresh;
    ctx->prefill_harq_a_dram_free = (dram_free_enabled != 0) ? 1 : 0;
    ctx->prefill_harq_a_prompt_cap = prompt_cap_per_layer;
    return 0;
}

int32_t kimi_tp8_loop_reset_prefill_harq_prompt_budget(void* handle) {
    if (!handle) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    std::memset(ctx->prefill_harq_a_prompt_used, 0, sizeof(ctx->prefill_harq_a_prompt_used));
    return 0;
}

int32_t kimi_tp8_loop_get_prefill_harq_stats(
    void* handle,
    int64_t* out_layers_ack,
    int64_t* out_layers_nack,
    int64_t* out_dram_free_hits,
    int64_t* out_nvme_cold_loaded) {
    if (!handle) {
        return kErrorInvalidArg;
    }
    const auto* ctx = static_cast<const KimiTp8LoopContext*>(handle);
    if (out_layers_ack != nullptr) *out_layers_ack = ctx->prefill_harq_a_layers_ack;
    if (out_layers_nack != nullptr) *out_layers_nack = ctx->prefill_harq_a_layers_nack;
    if (out_dram_free_hits != nullptr) *out_dram_free_hits = ctx->prefill_harq_a_dram_free_hits;
    if (out_nvme_cold_loaded != nullptr) *out_nvme_cold_loaded = ctx->prefill_harq_a_nvme_cold_loaded;
    return 0;
}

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
    KimiTp8LoopStepStats* stats_out) {
    if (handle == nullptr || h_embed_host == nullptr || layer_ids == nullptr || route_cfg == nullptr) {
        return kErrorInvalidArg;
    }
    auto* ctx = static_cast<KimiTp8LoopContext*>(handle);
    if (n_tok <= 0 || n_tok > kTp8LoopMaxStepTokens ||
        n_layers <= 0 || n_layers > kTp8LoopNumLayersTotal ||
        route_cfg->n_experts != ctx->n_experts ||
        route_cfg->k_active <= 0 || route_cfg->k_active > kTp8LoopMaxActiveK ||
        route_cfg->k_active > ctx->n_experts ||
        route_cfg->cache_bias < 0.0f ||
        route_cfg->cold_score_margin < 0.0f) {
        return kErrorInvalidArg;
    }
    if (tree_plan != nullptr) {
        if (tree_plan->n_nodes != n_tok || n_tok > kTp8LoopMaxTreeNodes) {
            return kErrorInvalidArg;
        }
    }
    if (run_lm_head != 0) {
        if (out_h_normed_host == nullptr) {
            return kErrorInvalidArg;
        }
        if (ctx->spine_api.finalize_hidden == nullptr) {
            return kErrorMissingApiFn;
        }
    }

    // 事前層・MoE 構成チェック (途中失敗による Spine KV/KDA 状態の半端更新を防止)
    bool has_any_moe_layer = false;
    for (int32_t idx = 0; idx < n_layers; ++idx) {
        const int32_t il = layer_ids[idx];
        if (il < 0 || il >= kTp8LoopNumLayersTotal || !ctx->layers[il].configured) {
            return kErrorLayerUnconfigured;
        }
        if (custom_aux_slots != nullptr && custom_aux_slots[il] >= 0 &&
            ctx->spine_api.record_aux_hidden_slot == nullptr) {
            return kErrorMissingApiFn;
        }
        if (tree_plan != nullptr) {
            if (ctx->layers[il].is_dsa != 0 && ctx->spine_api.dsa_layer_tree_step == nullptr) {
                return kErrorMissingApiFn;
            }
            if (ctx->layers[il].is_dsa == 0 && ctx->spine_api.kda_layer_tree_step == nullptr) {
                return kErrorMissingApiFn;
            }
        }
        if (il >= 1) {
            has_any_moe_layer = true;
        }
    }
    if (has_any_moe_layer && ctx->n_moe_gpus <= 0) {
        return kErrorMoeUnconfigured;
    }

    const double t_total0 = now_ms();
    KimiTp8LoopStepStats st{};

    const int32_t n_exp = ctx->n_experts;
    const int32_t k_use = route_cfg->k_active;
    const bool need_hot_bitmap =
        (route_cfg->cache_bias > 0.0f ||
         route_cfg->max_cold_experts >= 0 ||
         route_cfg->cold_anchor_only != 0 ||
         route_cfg->cold_score_margin > 0.0f ||
         scout_out != nullptr) &&
        (ctx->moe_api.get_layer_hot_bitmap != nullptr);

    const bool run_nl_lookahead =
        (ctx->bg_preload_enabled != 0 &&
         ctx->nl_csr_loaded &&
         ctx->nl_max_lookahead_exps_per_layer > 0 &&
         ctx->moe_api.warm_dram_sq2_layer != nullptr);
    if (run_nl_lookahead) {
        // ステップ単位の軽量重複投入防止ビットマップを O(83 KiB) 初期化
        std::memset(ctx->nl_step_enqueued_bitmap, 0, sizeof(ctx->nl_step_enqueued_bitmap));
    }

    // 1) ピン留め済み `h_embed_buf` へ入力埋め込みをステージして先頭層所有 GPU で `begin_step` 実行
    float* const pinned_embed = ctx->h_embed_buf.as_f32();
    const size_t embed_bytes =
        static_cast<size_t>(n_tok) * static_cast<size_t>(kTp8LoopHiddenDim) * sizeof(float);
    if (h_embed_host != pinned_embed) {
        std::memcpy(pinned_embed, h_embed_host, embed_bytes);
    }
    void* cur_spine = resolve_layer_spine_handle(ctx, layer_ids[0]);
    int32_t rc = ctx->spine_api.begin_step(cur_spine, pinned_embed, n_tok, anchor_token_id);
    if (rc != 0) {
        std::fprintf(stderr, "[TP8-LOOP][ERR] stage=begin_step layer=%d rc=%d n_tok=%d\n", layer_ids[0], rc, n_tok);
        return rc;
    }

    float* const pinned_r_logits = ctx->r_logits_buf.as_f32();
    float* const pinned_x_lat = ctx->x_lat_buf.as_f32();
    float* const pinned_y_lat = ctx->y_lat_buf.as_f32();

    // 2) 全層シングルループ (Python 往復ゼロ・ページ可能バウンスゼロ・必要時のみ Spine GPU 引継)
    for (int32_t idx = 0; idx < n_layers; ++idx) {
        const int32_t il = layer_ids[idx];
        const LayerEntry& layer = ctx->layers[il];

        void* const layer_spine = resolve_layer_spine_handle(ctx, il);
        if (layer_spine != cur_spine) {
            if (ctx->pipeline_handoff_fn == nullptr) {
                return kErrorMissingApiFn;
            }
            rc = ctx->pipeline_handoff_fn(cur_spine, layer_spine);
            if (rc != 0) {
                std::fprintf(stderr, "[TP8-LOOP][ERR] stage=handoff layer=%d rc=%d n_tok=%d\n", il, rc, n_tok);
                return rc;
            }
            cur_spine = layer_spine;
        }

        if (custom_aux_slots != nullptr && custom_aux_slots[il] >= 0) {
            rc = ctx->spine_api.record_aux_hidden_slot(cur_spine, custom_aux_slots[il]);
            if (rc != 0) {
                std::fprintf(stderr, "[TP8-LOOP][ERR] stage=record_aux layer=%d rc=%d n_tok=%d\n", il, rc, n_tok);
                return rc;
            }
        }

        if (ctx->spec_prefetch != 0 && il >= 1 && ctx->moe_api.prefetch_hint != nullptr &&
            !ctx->prev_layer_exps[il].empty()) {
            (void)ctx->moe_api.prefetch_hint(
                ctx->moe_handles[0],
                il,
                ctx->prev_layer_exps[il].data(),
                static_cast<int32_t>(ctx->prev_layer_exps[il].size()),
                nullptr,
                0,
                kTp8LoopPrefetchSq2Fadvise);
        }

        // 2A) Attention (KDA / DSA)
        const double t_a0 = now_ms();
        if (layer.is_dsa != 0) {
            const int32_t is_exp = (il == export_dsa_layer) ? 1 : 0;
            if (tree_plan != nullptr) {
                rc = ctx->spine_api.dsa_layer_tree_step(cur_spine, il, tree_plan, is_exp);
            } else {
                rc = ctx->spine_api.dsa_layer_step(cur_spine, il, is_exp, anchor_token_id);
            }
        } else {
            if (tree_plan != nullptr) {
                rc = ctx->spine_api.kda_layer_tree_step(cur_spine, il, tree_plan);
            } else {
                rc = ctx->spine_api.kda_layer_step(cur_spine, il, save_snapshot);
            }
        }
        st.attn_ms += (now_ms() - t_a0);
        if (rc != 0) {
            std::fprintf(stderr, "[TP8-LOOP][ERR] stage=%s layer=%d rc=%d n_tok=%d\n",
                         (layer.is_dsa != 0) ? "dsa" : "kda", il, rc, n_tok);
            return rc;
        }

        // 2B) Layer 0 Dense MLP または Layer 1..92 MoE
        if (il == 0) {
            const double t_d0 = now_ms();
            rc = ctx->spine_api.dense_mlp_step(cur_spine, 0);
            st.dense_mlp_ms += (now_ms() - t_d0);
            if (rc != 0) {
                std::fprintf(stderr, "[TP8-LOOP][ERR] stage=dense_mlp layer=%d rc=%d n_tok=%d\n", il, rc, n_tok);
                return rc;
            }
            continue;
        }

        // MoE Pre-Step (ピン留め `r_logits_buf` / `x_lat_buf` へ直接 D2H + 1/N Shared Expert 非同期起動)
        const double t_pre0 = now_ms();
        rc = ctx->spine_api.moe_pre_step(
            cur_spine,
            il,
            pinned_r_logits,
            pinned_x_lat,
            /*launch_shared_async=*/1);
        st.moe_pre_ms += (now_ms() - t_pre0);
        if (rc != 0) {
            std::fprintf(stderr, "[TP8-LOOP][ERR] stage=moe_pre layer=%d rc=%d n_tok=%d\n", il, rc, n_tok);
            return rc;
        }

        // 投機検証ツリーかつ層スキップ指定時は Routed MoE FFN を丸ごと省略し、
        // Spine の `shared_experts` のみを加算 (`y_lat = 0` -> `rms_norm(0) = 0`)
        if (tree_plan != nullptr && ctx->spec_layer_skip_mask[il] != 0u) {
            const size_t y_bytes =
                static_cast<size_t>(n_tok) * static_cast<size_t>(kTp8LoopLatentDim) * sizeof(float);
            std::memset(pinned_y_lat, 0, y_bytes);
            const double t_post0 = now_ms();
            rc = ctx->spine_api.moe_post_step(
                cur_spine,
                il,
                pinned_y_lat,
                /*add_cached_shared=*/1);
            st.moe_post_ms += (now_ms() - t_post0);
            if (rc != 0) return rc;
            continue;
        }

        // C++ ルータ + HotBitmap OR 合成 + オプション Neural Scout 観測 (< 5 us/layer)
        const double t_r0 = now_ms();
        const int32_t n_logit_elems = n_tok * n_exp;
        const bool use_omp_sig = (n_tok >= kOmpSigmoidMinTokens);
        (void)use_omp_sig;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (use_omp_sig)
#endif
        for (int32_t i = 0; i < n_logit_elems; ++i) {
            ctx->r_probs_scratch[i] = eval_sigmoid_f32(pinned_r_logits[i]);
        }

        const uint8_t* hot_ptr = nullptr;
        if (need_hot_bitmap) {
            std::memset(ctx->hot_bitmap_scratch, 0, static_cast<size_t>(n_exp));
            for (int32_t g = 0; g < ctx->n_moe_gpus; ++g) {
                rc = ctx->moe_api.get_layer_hot_bitmap(ctx->moe_handles[g], il, ctx->hot_bitmap_scratch);
                if (rc != 0) return rc;
            }
            hot_ptr = ctx->hot_bitmap_scratch;
        }

        int32_t layer_hot_sel = 0;
        int32_t layer_cold_sel = 0;
        int32_t layer_uniq_sel = 0;
        KimiTp8LoopRouteConfig eff_route_cfg = *route_cfg;
        const uint8_t* route_hot_ptr = hot_ptr;
        bool dram_tier_active = false;
        const bool apply_prefill_harq_a =
            (ctx->prefill_harq_a_enabled != 0 &&
             tree_plan == nullptr &&
             n_tok > 1 &&
             route_cfg->allow_cold_cap != 0 &&
             route_cfg->max_cold_experts > 0 &&
             hot_ptr != nullptr);
        if (apply_prefill_harq_a) {
            if (ctx->prefill_harq_a_dram_free != 0 && ctx->dram_bitmap_fn != nullptr && ctx->n_moe_gpus > 0) {
                std::memset(ctx->dram_bitmap_scratch, 0, static_cast<size_t>(n_exp));
                if (ctx->dram_bitmap_fn(ctx->moe_handles[0], il, ctx->dram_bitmap_scratch) == 0) {
                    for (int32_t e = 0; e < n_exp; ++e) {
                        ctx->combined_hot_bitmap_scratch[e] =
                            (ctx->hot_bitmap_scratch[e] != 0u || ctx->dram_bitmap_scratch[e] != 0u) ? 1u : 0u;
                    }
                    route_hot_ptr = ctx->combined_hot_bitmap_scratch;
                    dram_tier_active = true;
                }
            }
            const float max_cold_exp = compute_max_token_cold_exposure(
                ctx->r_probs_scratch,
                layer.r_bias.data(),
                route_hot_ptr,
                n_tok,
                n_exp,
                k_use);
            int32_t rem_prompt_budget = route_cfg->max_cold_experts;
            if (ctx->prefill_harq_a_prompt_cap > 0) {
                rem_prompt_budget = std::max(
                    0, ctx->prefill_harq_a_prompt_cap - ctx->prefill_harq_a_prompt_used[il]);
            }
            if (rem_prompt_budget <= 0 || max_cold_exp < ctx->prefill_harq_a_exposure_thresh) {
                // HARQ = ACK: 常駐 (VRAM + DRAM) だけで十分カバー済み、またはプロンプト上限到達 -> NVMe 読込 0
                eff_route_cfg.max_cold_experts = 0;
                ctx->prefill_harq_a_layers_ack += 1;
            } else {
                // HARQ = NACK: 露出率に応じた 2 段階コールド予算で必要最小限のみ NVMe 読込を許可
                int32_t allowed_cold = route_cfg->max_cold_experts;
                if (max_cold_exp < ctx->prefill_harq_a_mid_exposure_thresh) {
                    allowed_cold = std::max(1, route_cfg->max_cold_experts / 2);
                }
                eff_route_cfg.max_cold_experts = std::min(rem_prompt_budget, allowed_cold);
                ctx->prefill_harq_a_layers_nack += 1;
            }
        }
        rc = select_routed_experts_core(
            ctx->r_probs_scratch,
            layer.r_bias.data(),
            route_hot_ptr,
            n_tok,
            &eff_route_cfg,
            ctx->sel_scratch,
            ctx->sel_eff_scratch,
            ctx->elig_scores_scratch,
            ctx->exp_ids_scratch,
            ctx->route_w_scratch,
            &layer_hot_sel,
            &layer_cold_sel,
            &layer_uniq_sel);
        if (rc != 0) return rc;

        if (apply_prefill_harq_a) {
            ctx->prefill_harq_a_prompt_used[il] += layer_cold_sel;
            ctx->prefill_harq_a_nvme_cold_loaded += layer_cold_sel;
            if (dram_tier_active) {
                uint8_t seen_dram[kTp8LoopMaxExperts] = {};
                const int32_t total_sel = n_tok * k_use;
                for (int32_t i = 0; i < total_sel; ++i) {
                    const int32_t eid = ctx->exp_ids_scratch[i];
                    if (eid >= 0 && eid < n_exp && seen_dram[eid] == 0u) {
                        seen_dram[eid] = 1u;
                        if (ctx->hot_bitmap_scratch[eid] == 0u && ctx->dram_bitmap_scratch[eid] != 0u) {
                            ctx->prefill_harq_a_dram_free_hits += 1;
                        }
                    }
                }
            }
        }

        // オプトイン投機枝エキスパート共有プール圧縮 (アンカー t=0 は厳密維持・枝 t>=1 のみ共有プールへ収束)
        if (tree_plan != nullptr && n_tok > 1 && ctx->spec_branch_pool_cap >= k_use) {
            const float* eff_ptr =
                (route_cfg->cache_bias > 0.0f && hot_ptr != nullptr) ? ctx->sel_eff_scratch : ctx->sel_scratch;
            compress_spec_branch_expert_pool(
                ctx->r_probs_scratch,
                eff_ptr,
                hot_ptr,
                n_tok,
                n_exp,
                k_use,
                ctx->spec_branch_pool_cap,
                ctx->exp_ids_scratch,
                ctx->route_w_scratch,
                &layer_hot_sel,
                &layer_cold_sel,
                &layer_uniq_sel);
        }

        if (scout_out != nullptr) {
            // `ctx->sel_scratch` は `select_routed_experts_core` が算出した無バイアス `r_probs + r_bias` を再利用
            scout_observe_layer_from_sel(
                scout_out,
                il,
                ctx->r_probs_scratch,
                ctx->sel_scratch,
                hot_ptr,
                n_tok,
                n_exp,
                k_use);
            // Phase 1 オートマトン先読み: 観測直後に上位冷候補を裏 CPU スレッドへ非ブロッキング投入 (1 us 未満)
            if (ctx->bg_preload_enabled != 0 && ctx->moe_api.warm_dram_sq2_layer != nullptr) {
                enqueue_layer_bg_preload_candidates(ctx, scout_out, il, layer, n_exp);
            }
        }
        // 層間 NeuralLink CSR 先読み: 層 `il` の GPU MoE 実行前に `L+1..L+3` 予測冷エキスパートを裏投入!
        if (run_nl_lookahead) {
            enqueue_neural_link_lookahead(ctx, il, n_tok, k_use, n_exp, /*sync_to_scout_bitmap=*/(scout_out != nullptr));
        }

        st.total_unique_experts += layer_uniq_sel;
        st.total_hot_experts += layer_hot_sel;
        st.total_cold_experts += layer_cold_sel;

        if (ctx->spec_prefetch != 0) {
            auto& prev_vec = ctx->prev_layer_exps[il];
            prev_vec.assign(ctx->exp_ids_scratch, ctx->exp_ids_scratch + (n_tok * k_use));
            std::sort(prev_vec.begin(), prev_vec.end());
            prev_vec.erase(std::unique(prev_vec.begin(), prev_vec.end()), prev_vec.end());
        }
        st.router_ms += (now_ms() - t_r0);

        // MoE Forward: `T > 16` 自動 16-token サブバッチ分割 + `-2` 容量超過時の安全半減リトライ
        const double t_mf0 = now_ms();
        const int32_t m_layer = (route_cfg->m_active_override >= 0)
                                    ? route_cfg->m_active_override
                                    : layer.default_m_active;
        int32_t base_chunk = std::min<int32_t>(n_tok, kTp8LoopMaxMoeSubbatchTokens);
        for (int32_t tok_off = 0; tok_off < n_tok; ) {
            int32_t cur_n = std::min<int32_t>(base_chunk, n_tok - tok_off);
            for (;;) {
                const float* x_sub = pinned_x_lat + static_cast<size_t>(tok_off) * static_cast<size_t>(kTp8LoopLatentDim);
                const int32_t* e_sub = ctx->exp_ids_scratch + tok_off * k_use;
                const float* w_sub = ctx->route_w_scratch + tok_off * k_use;
                float* y_sub = pinned_y_lat + static_cast<size_t>(tok_off) * static_cast<size_t>(kTp8LoopLatentDim);

                rc = dispatch_moe_subbatch(
                    ctx,
                    layer,
                    x_sub,
                    e_sub,
                    w_sub,
                    cur_n,
                    k_use,
                    m_layer,
                    y_sub,
                    &st.moe_sq2_io_ms,
                    &st.moe_fine_io_ms,
                    &st.moe_gpu_compute_ms);
                if (rc == 0) {
                    st.moe_total_subbatch_calls += 1;
                    tok_off += cur_n;
                    break;
                }
                if (rc == kErrorCapacityOverflow && cur_n > 1) {
                    // `multi_gpu_forward` は `-2` 返却時に GPU 状態無変更を保証するため半減リトライが安全。
                    // 同一層の残りトークンも縮小済み `base_chunk` を継承し重複 `-2` リトライを回避する。
                    st.moe_subbatch_fallbacks += 1;
                    cur_n = std::max<int32_t>(1, cur_n / 2);
                    base_chunk = cur_n;
                    continue;
                }
                st.moe_fwd_ms += (now_ms() - t_mf0);
                std::fprintf(stderr, "[TP8-LOOP][ERR] stage=moe_fwd layer=%d rc=%d n_tok=%d cur_n=%d\n",
                             il, rc, n_tok, cur_n);
                return rc;
            }
        }
        if (ctx->moe_evict_pagecache != 0 && ctx->moe_api.evict_layer_pagecache != nullptr) {
            (void)ctx->moe_api.evict_layer_pagecache(ctx->moe_handles[0], il);
        }
        st.moe_fwd_ms += (now_ms() - t_mf0);

        // MoE Post-Step (ピン留め `y_lat_buf` をそのまま H2D、内部 1 回 RMSNorm + キャッシュ済み Shared 加算)
        const double t_post0 = now_ms();
        rc = ctx->spine_api.moe_post_step(
            cur_spine,
            il,
            pinned_y_lat,
            /*add_cached_shared=*/1);
        st.moe_post_ms += (now_ms() - t_post0);
        if (rc != 0) {
            std::fprintf(stderr, "[TP8-LOOP][ERR] stage=moe_post layer=%d rc=%d n_tok=%d\n", il, rc, n_tok);
            return rc;
        }
    }

    // 2.5) マルチ GPU パイプライン Spine 時: 最終層 GPU の `d_aux_hidden` と L92 選択ページ表を主 GPU へ同期
    if (ctx->pipeline_spine_enabled &&
        ctx->pipeline_sync_aux_fn != nullptr &&
        cur_spine != ctx->spine_api.spine_handle) {
        rc = ctx->pipeline_sync_aux_fn(cur_spine, ctx->spine_api.spine_handle);
        if (rc != 0) {
            std::fprintf(stderr, "[TP8-LOOP][ERR] stage=sync_aux rc=%d n_tok=%d\n", rc, n_tok);
            return rc;
        }
    }

    // 3) 出力最終正規化 (`run_lm_head != 0` のみ、最終層所有 GPU `cur_spine` で実行)
    if (run_lm_head != 0) {
        const double t_fin0 = now_ms();
        float* const pinned_h_normed = ctx->h_normed_buf.as_f32();
        const int32_t last_only_flag = (last_token_only != 0) ? 1 : 0;
        rc = ctx->spine_api.finalize_hidden(cur_spine, pinned_h_normed, last_only_flag);
        if (rc != 0) {
            st.finalize_ms += (now_ms() - t_fin0);
            std::fprintf(stderr, "[TP8-LOOP][ERR] stage=finalize rc=%d n_tok=%d\n", rc, n_tok);
            return rc;
        }
        const int32_t out_rows = (last_only_flag != 0) ? 1 : n_tok;
        if (out_h_normed_host != pinned_h_normed) {
            const size_t out_bytes =
                static_cast<size_t>(out_rows) * static_cast<size_t>(kTp8LoopHiddenDim) * sizeof(float);
            std::memcpy(out_h_normed_host, pinned_h_normed, out_bytes);
        }
        st.finalize_ms += (now_ms() - t_fin0);
    }

    st.total_ms = now_ms() - t_total0;
    if (stats_out != nullptr) {
        *stats_out = st;
    }
    return 0;
}

}  // extern "C"
