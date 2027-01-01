// SPDX-License-Identifier: MIT
// ============================================================================
// KISN 汎用 GPU オートマトン制御ヘッダ (DeepSeek-V4.1 / Kimi-K3.1 共通)
//
// このファイルの責務 (Responsibility):
//   1. 生成中のテキスト状態 (`PREFIX_ANCHOR / PROSE_BODY / CODE_SYNTAX /
//      MATH_FACT / LOW_MARGIN`) を軽量な状態機械 (FSM) で決定論的に追跡し、
//      MoE 推論ランタイム (DS41 KTR3 および Kimi 引き算スパース SQ2) へ
//      「このステップは 100% Dense で厳密に計算すべきか、それとも安全なしきい値で
//      末尾ブロック/低活性ニューロンをスキップしてよいか」を通知する。
//   2. GPU 常駐の `d_logits[vocab_size]` から Top-1 / Top-2 ロジットマージンを
//      GPU 上で直接算出するカーネル (`0 B` ロジット D2H) を提供し、モデルが迷っている
//      位置 (`margin < low_margin_threshold`) を即座に `LOW_MARGIN` として Dense 保護する。
//
// ここでは扱わないこと (Out of Scope):
//   - 投機ドラフト木生成や Aho-Corasick ポリシー DFA (`kimi_v7_gpu_automaton.cu` 側)。
//   - トークナイザ本体のファイルパース (呼び出し側が確定済みトークンの UTF-8 バイト列を渡す)。
//
// 所有権と同期 (Ownership & Synchronization):
//   - `UniversalAutomaton` が自身の GPU デバイス制御領域 (`d_ctrl`, `d_margin_scratch`) を所有し、
//     デストラクタまたは `destroy()` で必ず解放する。
//   - `eval_logits_margin_gpu()` は指定 `cudaStream_t` 上で非同期に実行し、
//     MoE 側カーネルと同一ストリームなら追加ホスト同期なしで最新制御を参照できる。
// ============================================================================

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace kisn_auto {

// ============================================================================
// 状態・既定しきい値定数（すべて単位・意味付き）
// ============================================================================
enum class GenState : uint32_t {
    kPrefixAnchor = 0u,  // 応答冒頭 N トークン: 常に 100% Dense 保護
    kProseBody    = 1u,  // 通常文章: オートマトン許可下でのみ安全スパース可
    kCodeSyntax   = 2u,  // コードブロック (``` 内) またはコード記号直後: 100% Dense
    kMathFact     = 3u,  // 数字・小数点・単位・数式演算子: 100% Dense
    kLowMargin    = 4u,  // GPU Top-1/Top-2 ロジット差がしきい値未満: 100% Dense
};

constexpr int kDefaultPrefixAnchorTokens = 8;        // 応答冒頭保護トークン数 [tokens]
constexpr float kDefaultLowMarginLogitGap = 1.25f;   // 迷い検出 Top1-Top2 差 [logit nats]
constexpr int kDefaultMathFactHoldTokens = 3;        // 数字/数式検出後の Dense 維持幅 [tokens]
constexpr int kDefaultMarginScanBlocks = 64;         // ロジット走査並列ブロック数 [blocks]
constexpr int kDefaultMarginScanThreads = 256;       // ロジット走査スレッド数 [threads/block]
constexpr float kDefaultProseMinEnergyFrac = 0.01f;  // PROSE 時にスキップ許可する末尾ブロックエネルギー上限比 [ratio]
constexpr int kDefaultProseMaxSkipBlocks = 1;        // PROSE 時にスキップ許可する最大末尾ブロック数 [blocks]
constexpr int kDefaultKimiProseActiveNeurons = 768;  // Kimi PROSE 時の既定アクティブニューロン数 [neurons]
constexpr int kDefaultKimiDenseNeurons = 3072;       // Kimi Dense 時の全ニューロン数 [neurons]

// O(1) 語彙アクションマップ (`ds41_vocab_auto_lut.bin` / Kimi 共通ビット定義)
constexpr uint8_t kVocabFlagCodeSyntax      = 0x01u;  // { } [ ] ; -> :: def class など
constexpr uint8_t kVocabFlagMathFact        = 0x02u;  // 数字・数式記号 -> math_hold 発火
constexpr uint8_t kVocabFlagCodeFenceToggle = 0x04u;  // ``` コードブロック境界トグル
constexpr uint8_t kVocabFlagStructSpecial   = 0x08u;  // 特殊・<think>・DSML/Tool タグ

// GPU / ホスト共通のランタイム制御レジスタ (48 B, GPU カーネルから直接参照可能)
struct alignas(16) AutoRuntimeControl {
    uint32_t state;                  // GenState 値
    uint32_t force_dense;            // 1 = 100% Dense 強制 (CODE/MATH/PREFIX/LOW_MARGIN), 0 = PROSE スパース許可
    float    last_top1_margin;       // 直近ステップの Top-1 - Top-2 ロジット差 [nats]
    float    low_margin_threshold;   // LOW_MARGIN 発火しきい値 [nats]
    float    prose_min_energy_frac;  // DS41 KTR3: PROSE 時の末尾ブロックスキップしきい値 [ratio]
    int32_t  prose_max_skip_blocks;  // DS41 KTR3: PROSE 時の最大スキップブロック数 [blocks]
    int32_t  kimi_active_neurons;    // Kimi SQ2: 現ステップの推奨アクティブニューロン数 [neurons]
    int32_t  top1_token_id;          // GPU 上で確定した Top-1 トークン ID
    uint32_t gpu_in_code_fence;      // GPU LUT 状態: コードフェンス内フラグ (0/1)
    uint32_t gpu_math_hold_rem;      // GPU LUT 状態: 数式/事実 Dense 保持残りトークン数 [tokens]
    uint32_t pad0;
    uint32_t pad1;
};

// ============================================================================
// GPU Top-1 / Top-2 ロジットマージン算出カーネル (0 B ロジット D2H)
// ============================================================================
struct Top2Pair {
    float v1;
    float v2;
    int32_t idx1;
};

__device__ __forceinline__ Top2Pair merge_top2(Top2Pair a, Top2Pair b) {
    Top2Pair out;
    if (a.v1 >= b.v1) {
        out.v1 = a.v1;
        out.idx1 = a.idx1;
        out.v2 = fmaxf(a.v2, b.v1);
    } else {
        out.v1 = b.v1;
        out.idx1 = b.idx1;
        out.v2 = fmaxf(b.v2, a.v1);
    }
    return out;
}

__global__ void kernel_auto_margin_stage1(
    const float* __restrict__ d_logits,
    int32_t vocab_size,
    Top2Pair* __restrict__ d_part_out) {
    __shared__ float s_v1[kDefaultMarginScanThreads];
    __shared__ float s_v2[kDefaultMarginScanThreads];
    __shared__ int32_t s_i1[kDefaultMarginScanThreads];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    Top2Pair local{-1e30f, -1e30f, -1};
    for (int i = gid; i < vocab_size; i += stride) {
        const float v = d_logits[i];
        if (v > local.v1) {
            local.v2 = local.v1;
            local.v1 = v;
            local.idx1 = i;
        } else if (v > local.v2) {
            local.v2 = v;
        }
    }
    s_v1[tid] = local.v1;
    s_v2[tid] = local.v2;
    s_i1[tid] = local.idx1;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            const Top2Pair a{s_v1[tid], s_v2[tid], s_i1[tid]};
            const Top2Pair b{s_v1[tid + s], s_v2[tid + s], s_i1[tid + s]};
            const Top2Pair m = merge_top2(a, b);
            s_v1[tid] = m.v1;
            s_v2[tid] = m.v2;
            s_i1[tid] = m.idx1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_part_out[blockIdx.x] = {s_v1[0], s_v2[0], s_i1[0]};
    }
}

__global__ void kernel_auto_margin_stage2(
    const Top2Pair* __restrict__ d_part,
    int32_t n_parts,
    AutoRuntimeControl* __restrict__ d_ctrl,
    uint32_t host_base_state,
    int32_t kimi_prose_neurons,
    const uint8_t* __restrict__ d_vocab_lut = nullptr,
    int32_t vocab_lut_len = 0) {
    __shared__ float s_v1[kDefaultMarginScanBlocks];
    __shared__ float s_v2[kDefaultMarginScanBlocks];
    __shared__ int32_t s_i1[kDefaultMarginScanBlocks];

    const int tid = threadIdx.x;
    if (tid < n_parts) {
        s_v1[tid] = d_part[tid].v1;
        s_v2[tid] = d_part[tid].v2;
        s_i1[tid] = d_part[tid].idx1;
    } else {
        s_v1[tid] = -1e30f;
        s_v2[tid] = -1e30f;
        s_i1[tid] = -1;
    }
    __syncthreads();

    for (int s = kDefaultMarginScanBlocks >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            const Top2Pair a{s_v1[tid], s_v2[tid], s_i1[tid]};
            const Top2Pair b{s_v1[tid + s], s_v2[tid + s], s_i1[tid + s]};
            const Top2Pair m = merge_top2(a, b);
            s_v1[tid] = m.v1;
            s_v2[tid] = m.v2;
            s_i1[tid] = m.idx1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float margin = s_v1[0] - s_v2[0];
        const int32_t top1_id = s_i1[0];
        d_ctrl->last_top1_margin = margin;
        d_ctrl->top1_token_id = top1_id;

        // O(1) 語彙アクションマップ置換: ホスト文字列デコード 0 回で CODE/MATH/FENCE/STRUCT を即時判定
        uint32_t eff_base = host_base_state;
        if (d_vocab_lut != nullptr && top1_id >= 0 && top1_id < vocab_lut_len) {
            const uint8_t cls = d_vocab_lut[top1_id];
            if ((cls & kVocabFlagCodeFenceToggle) != 0u) {
                d_ctrl->gpu_in_code_fence ^= 1u;
            }
            if ((cls & kVocabFlagMathFact) != 0u) {
                d_ctrl->gpu_math_hold_rem = static_cast<uint32_t>(kDefaultMathFactHoldTokens);
            } else if (d_ctrl->gpu_math_hold_rem > 0u) {
                --d_ctrl->gpu_math_hold_rem;
            }
            if (eff_base == static_cast<uint32_t>(GenState::kProseBody)) {
                if (d_ctrl->gpu_in_code_fence != 0u ||
                    (cls & (kVocabFlagCodeSyntax | kVocabFlagStructSpecial)) != 0u) {
                    eff_base = static_cast<uint32_t>(GenState::kCodeSyntax);
                } else if (d_ctrl->gpu_math_hold_rem > 0u) {
                    eff_base = static_cast<uint32_t>(GenState::kMathFact);
                }
            }
        }

        const bool is_low = (margin < d_ctrl->low_margin_threshold);
        if (eff_base != static_cast<uint32_t>(GenState::kProseBody)) {
            d_ctrl->state = eff_base;
            d_ctrl->force_dense = 1u;
            d_ctrl->kimi_active_neurons = kDefaultKimiDenseNeurons;
        } else if (is_low) {
            d_ctrl->state = static_cast<uint32_t>(GenState::kLowMargin);
            d_ctrl->force_dense = 1u;
            d_ctrl->kimi_active_neurons = kDefaultKimiDenseNeurons;
        } else {
            d_ctrl->state = static_cast<uint32_t>(GenState::kProseBody);
            d_ctrl->force_dense = 0u;
            d_ctrl->kimi_active_neurons = kimi_prose_neurons;
        }
    }
}

// ============================================================================
// 汎用テキスト/状態オートマトン本体 (ホスト側軽量 FSM + GPU 制御同期)
// ============================================================================
class UniversalAutomaton {
public:
    UniversalAutomaton() { reset(); }

    ~UniversalAutomaton() { destroy_gpu(); }

    // GPU デバイス側制御バッファを初期化する (1 デバイスあたり 1 回)
    cudaError_t init_gpu(int device_id) {
        if (gpu_initialized_) return cudaSuccess;
        device_id_ = device_id;
        cudaError_t err = cudaSetDevice(device_id_);
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&d_ctrl_, sizeof(AutoRuntimeControl));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&d_part_, static_cast<size_t>(kDefaultMarginScanBlocks) * sizeof(Top2Pair));
        if (err != cudaSuccess) {
            cudaFree(d_ctrl_);
            d_ctrl_ = nullptr;
            return err;
        }
        gpu_initialized_ = true;
        return sync_ctrl_to_gpu(nullptr);
    }

    void destroy_gpu() {
        if (!gpu_initialized_) return;
        cudaSetDevice(device_id_);
        if (d_ctrl_ != nullptr) cudaFree(d_ctrl_);
        if (d_part_ != nullptr) cudaFree(d_part_);
        if (d_vocab_lut_ != nullptr) cudaFree(d_vocab_lut_);
        d_ctrl_ = nullptr;
        d_part_ = nullptr;
        d_vocab_lut_ = nullptr;
        vocab_lut_len_ = 0;
        gpu_initialized_ = false;
    }

    // O(1) 語彙アクションマップ (`uint8[vocab_size]`, 約 126 KiB) を GPU L2 常駐バッファへ転送
    cudaError_t upload_vocab_lut(const uint8_t* h_lut, int32_t len) {
        if (!gpu_initialized_ || h_lut == nullptr || len <= 0) return cudaErrorInvalidValue;
        cudaError_t err = cudaSetDevice(device_id_);
        if (err != cudaSuccess) return err;
        if (d_vocab_lut_ != nullptr) {
            cudaFree(d_vocab_lut_);
            d_vocab_lut_ = nullptr;
            vocab_lut_len_ = 0;
        }
        err = cudaMalloc(&d_vocab_lut_, static_cast<size_t>(len));
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(d_vocab_lut_, h_lut, static_cast<size_t>(len), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cudaFree(d_vocab_lut_);
            d_vocab_lut_ = nullptr;
            return err;
        }
        vocab_lut_len_ = len;
        return cudaSuccess;
    }

    bool load_vocab_lut_file(const char* path) {
        if (!gpu_initialized_ || path == nullptr || path[0] == '\0') return false;
        std::FILE* fp = std::fopen(path, "rb");
        if (fp == nullptr) return false;
        std::fseek(fp, 0, SEEK_END);
        const long sz = std::ftell(fp);
        if (sz <= 0 || sz > (1L << 22)) {
            std::fclose(fp);
            return false;
        }
        std::fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        const size_t got = std::fread(buf.data(), 1, buf.size(), fp);
        std::fclose(fp);
        if (got != buf.size()) return false;
        return upload_vocab_lut(buf.data(), static_cast<int32_t>(buf.size())) == cudaSuccess;
    }

    void reset() {
        generated_tokens_ = 0;
        in_code_fence_ = false;
        backtick_run_ = 0;
        math_hold_remaining_ = 0;
        base_state_ = GenState::kPrefixAnchor;
        h_ctrl_.state = static_cast<uint32_t>(GenState::kPrefixAnchor);
        h_ctrl_.force_dense = 1u;
        h_ctrl_.last_top1_margin = 10.0f;
        h_ctrl_.low_margin_threshold = low_margin_threshold_;
        h_ctrl_.prose_min_energy_frac = prose_min_energy_frac_;
        h_ctrl_.prose_max_skip_blocks = prose_max_skip_blocks_;
        h_ctrl_.kimi_active_neurons = kDefaultKimiDenseNeurons;
        h_ctrl_.top1_token_id = -1;
        h_ctrl_.gpu_in_code_fence = 0u;
        h_ctrl_.gpu_math_hold_rem = 0u;
        h_ctrl_.pad0 = 0u;
        h_ctrl_.pad1 = 0u;
    }

    void configure(
        int prefix_anchor_tokens,
        float low_margin_threshold,
        float prose_min_energy_frac,
        int prose_max_skip_blocks,
        int kimi_prose_neurons) {
        prefix_anchor_tokens_ = prefix_anchor_tokens;
        low_margin_threshold_ = low_margin_threshold;
        prose_min_energy_frac_ = prose_min_energy_frac;
        prose_max_skip_blocks_ = prose_max_skip_blocks;
        kimi_prose_neurons_ = kimi_prose_neurons;
        h_ctrl_.low_margin_threshold = low_margin_threshold_;
        h_ctrl_.prose_min_energy_frac = prose_min_energy_frac_;
        h_ctrl_.prose_max_skip_blocks = prose_max_skip_blocks_;
    }

    // 確定済み 1 トークンの UTF-8 バイト列を観測し、次ステップの基本状態を更新する
    GenState observe_token_bytes(const uint8_t* bytes, int len) {
        ++generated_tokens_;
        bool saw_math_or_digit = false;
        bool saw_code_punct = false;

        for (int i = 0; i < len; ++i) {
            const uint8_t c = bytes[i];
            if (c == '`') {
                ++backtick_run_;
                if (backtick_run_ == 3) {
                    in_code_fence_ = !in_code_fence_;
                    backtick_run_ = 0;
                }
            } else {
                backtick_run_ = 0;
            }
            if ((c >= '0' && c <= '9') || c == '%' || c == '$' || c == '=' || c == '+' || c == '^') {
                saw_math_or_digit = true;
            }
            if (c == '{' || c == '}' || c == ';' || c == '[' || c == ']') {
                saw_code_punct = true;
            }
        }

        if (saw_math_or_digit) {
            math_hold_remaining_ = kDefaultMathFactHoldTokens;
        } else if (math_hold_remaining_ > 0) {
            --math_hold_remaining_;
        }

        if (generated_tokens_ <= prefix_anchor_tokens_) {
            base_state_ = GenState::kPrefixAnchor;
        } else if (in_code_fence_ || saw_code_punct) {
            base_state_ = GenState::kCodeSyntax;
        } else if (math_hold_remaining_ > 0) {
            base_state_ = GenState::kMathFact;
        } else {
            base_state_ = GenState::kProseBody;
        }

        h_ctrl_.state = static_cast<uint32_t>(base_state_);
        h_ctrl_.force_dense = (base_state_ != GenState::kProseBody) ? 1u : 0u;
        h_ctrl_.kimi_active_neurons = (h_ctrl_.force_dense != 0u) ? kDefaultKimiDenseNeurons : kimi_prose_neurons_;
        return base_state_;
    }

    // GPU 上のロジット配列 (float32 [vocab_size]) から直接 Top-1/Top-2 マージンと O(1) 語彙マップを評価し、
    // `d_ctrl_` を更新する (ロジット D2H = 0 B、ホスト同期 0 回)。
    cudaError_t eval_logits_margin_gpu(const float* d_logits, int32_t vocab_size, cudaStream_t st) {
        if (!gpu_initialized_) return cudaErrorInvalidResourceHandle;
        // 語彙サイズが LUT と一致しないモデル (例: DS41=129280 vs LingSante=157184) では
        // 誤インデックスによる誤分類を防ぐため LUT 参照を無効化しマージン判定のみ使用する。
        const bool lut_matches_vocab = (d_vocab_lut_ != nullptr && vocab_lut_len_ == vocab_size);
        const uint8_t* active_lut = lut_matches_vocab ? d_vocab_lut_ : nullptr;
        const int32_t active_lut_len = lut_matches_vocab ? vocab_lut_len_ : 0;
        kernel_auto_margin_stage1<<<kDefaultMarginScanBlocks, kDefaultMarginScanThreads, 0, st>>>(
            d_logits, vocab_size, d_part_);
        kernel_auto_margin_stage2<<<1, kDefaultMarginScanBlocks, 0, st>>>(
            d_part_, kDefaultMarginScanBlocks, d_ctrl_,
            static_cast<uint32_t>(base_state_), kimi_prose_neurons_,
            active_lut, active_lut_len);
        return cudaGetLastError();
    }

    cudaError_t sync_ctrl_to_gpu(cudaStream_t st) {
        if (!gpu_initialized_) return cudaSuccess;
        if (st == nullptr) {
            return cudaMemcpy(d_ctrl_, &h_ctrl_, sizeof(AutoRuntimeControl), cudaMemcpyHostToDevice);
        }
        return cudaMemcpyAsync(d_ctrl_, &h_ctrl_, sizeof(AutoRuntimeControl), cudaMemcpyHostToDevice, st);
    }

    cudaError_t read_ctrl_from_gpu(AutoRuntimeControl* out_ctrl, cudaStream_t st) const {
        if (!gpu_initialized_ || out_ctrl == nullptr) return cudaErrorInvalidValue;
        cudaError_t err = cudaMemcpyAsync(out_ctrl, d_ctrl_, sizeof(AutoRuntimeControl), cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return err;
        return cudaStreamSynchronize(st);
    }

    // 指定層 `il` (開始 MoE 層 `first_moe_layer`, MoE 層数 `n_moe_layers`) がスパース許可対象かを判定する
    // 最初 4 MoE 層 (DS41: L00..L03, LingSante: L04..L07) と最後 6 MoE 層
    // (DS41: L34..L39, LingSante: L66..L71) は高感度のため常に Dense 保護する。
    static bool is_layer_sparse_eligible(int il, int first_moe_layer, int n_moe_layers) {
        constexpr int kProtectFirstLayers = 4;
        constexpr int kProtectLastLayers = 6;
        const int rel_il = il - first_moe_layer;
        return (rel_il >= kProtectFirstLayers) && (rel_il < n_moe_layers - kProtectLastLayers);
    }

    static bool is_layer_sparse_eligible(int il, int n_layers) {
        return is_layer_sparse_eligible(il, 0, n_layers);
    }

    bool has_vocab_lut() const { return d_vocab_lut_ != nullptr && vocab_lut_len_ > 0; }
    int32_t vocab_lut_len() const { return vocab_lut_len_; }

    GenState base_state() const { return base_state_; }
    const AutoRuntimeControl& host_ctrl() const { return h_ctrl_; }
    AutoRuntimeControl* device_ctrl() const { return d_ctrl_; }

private:
    int device_id_ = -1;
    bool gpu_initialized_ = false;
    int generated_tokens_ = 0;
    bool in_code_fence_ = false;
    int backtick_run_ = 0;
    int math_hold_remaining_ = 0;

    int prefix_anchor_tokens_ = kDefaultPrefixAnchorTokens;
    float low_margin_threshold_ = kDefaultLowMarginLogitGap;
    float prose_min_energy_frac_ = kDefaultProseMinEnergyFrac;
    int prose_max_skip_blocks_ = kDefaultProseMaxSkipBlocks;
    int kimi_prose_neurons_ = kDefaultKimiProseActiveNeurons;

    GenState base_state_ = GenState::kPrefixAnchor;
    AutoRuntimeControl h_ctrl_{};
    AutoRuntimeControl* d_ctrl_ = nullptr;
    Top2Pair* d_part_ = nullptr;
    uint8_t* d_vocab_lut_ = nullptr;
    int32_t vocab_lut_len_ = 0;
};

}  // namespace kisn_auto
