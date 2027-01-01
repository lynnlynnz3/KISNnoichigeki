// SPDX-License-Identifier: MIT
// ============================================================================
// KISN KTR4 (ECC-KTR4): Margin-Locked Error-Checked Zero-SSD Verification
// + n-gram Promotion Memory + Extensible Specialist / DB Adapter Boundary
//
// このファイルの責務 (Responsibility):
//   1. 低ビット Zero-SSD (`KTR3`) 推論の各ステップで、出力ロジットの
//      `Top-1 vs Top-2 Margin` (`m = z1 - z2`) と全 MoE 層累積の低ビット被曝度
//      `E_low(t)`（DeepSeek-V4.1: 40 層 / LingSante-3.1-flash `bailingmoe3`: 68 MoE 層）
//      および n-gram 誤差記憶テーブルを組み合わせ、
//      「Top-1 が反転しうる危険トークン（全体の数%）」だけを精密選別する。
//   2. 危険トークンと判定された場合のみ 1 トークン KV / リカレント状態ロールバック +
//      Exact 4-bit MXFP4 オーバーレイ動的検証を発火し、実際の Top-1 修正
//      (`tok_exact != tok_ktr3`) を観測したら `(prev2_tok, prev1_tok)` を
//      n-gram 昇格表へ自動登録して次回から警戒・先読みを強化する。
//   3. 専門辞書カートリッジ (`dict_*.ktr4`)、Kimi 100GbE RDMA 昇格、
//      および社内 DB / 電子カルテ照会アダプタを同一境界へ接続できる
//      `Ktr4AdapterCallback` 拡張フックを提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA MoE カーネル実装 (`unit-gpu-r822.cu` / `kisn_trellis_v3_runtime.cuh` の責務)。
//   - `LLAMA_KTR4_ECC=0` (既定 OFF) 時の既存 `KTR3` / `MXFP4` 動作変更。
//
// 所有権と同期不変条件 (Ownership & Thread Safety):
//   - `Ktr4EccController` はシングルトン (`controller()`) が所有し、状態更新と
//     n-gram テーブル操作は内部 mutex `mu_` で保護する。
//   - 再帰防止フラグ (`in_verify_pass`) は呼び出しスレッド固有 (`thread_local`) で管理する。
// ============================================================================

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>

namespace kisn_ktr4 {

// ---- 名前付き定数（すべて単位付き） ----
constexpr bool     kDefaultEccEnabled            = false;   // 既定 OFF (オプトイン規約)
constexpr float    kDefaultMarginHardLogits      = 1.00f;   // 絶対再検証マージン閾値 [logits] (probes48 で 7/10 捕捉)
constexpr float    kDefaultMarginSoftLogits      = 2.20f;   // 高被曝時の再検証マージン閾値 [logits] (probes48 で 9-10/10 捕捉)
constexpr float    kDefaultExposureThresh        = 0.30f;   // 高低ビット被曝とみなす平均 sigma 閾値 [rel_l2]
constexpr float    kDefaultMinExposureForHard    = 0.10f;   // オーバーレイ修復済み等で被曝極小なら hard 帯でも不要 [rel_l2]
constexpr float    kDefaultNgramMarginBoost      = 0.60f;   // 過去反転 n-gram 再出現時のマージン警戒上乗せ [logits]
constexpr float    kDefaultExactMaxBits          = 1.75f;   // lowbit モード時に 4-bit 昇格対象とする平均ビット上限 [bits/weight]
constexpr float    kDefaultMinRouterShare        = 0.0f;    // lowbit ミス読込を行う最小相対ルータ重み比 [0..1] (0=全 Top-K 対象、UMA ヒット済は常に昇格)
constexpr float    kDefaultDsparkAgreedMargin    = 0.25f;   // DSpark ドラフタと KTR3 が Top-1 一致（二重検算通過）した位置の再検証マージン上限 [logits]
constexpr float    kDefaultDsparkDisagreeMargin  = 2.50f;   // DSpark 独立不一致時の強制再検証マージン上限（<= 0 でマージン無制限）[logits]
constexpr float    kDefaultDsparkDisagreeGap     = 3.00f;   // DSpark 提案トークンが KTR3 Top-1 からこのロジット差以内なら高確信不一致とみなす（<= 0 で無条件）[logits]
constexpr uint32_t kDefaultExactPrefillFullCap   = 256u;    // exact_prefill=2(full) を適用する最大プロンプト長（AIME/標準数学・コード設問 130-250 tok を包含、超過時は lowbit へ自動降格）[tokens]
constexpr uint32_t kDefaultNgramTableSize        = 4096u;   // n-gram 誤差記憶ハッシュ表のエントリ数 (2 の冪) [entries]
constexpr uint32_t kDefaultNgramPromoteFlips     = 1u;      // 昇格警戒を有効化する最小反転観測回数 [flips]
constexpr uint32_t kDefaultNgramMinFlipRatioDen  = 4u;      // 2-gram 昇格維持に必要な最小反転率の分母 (flips*4 >= checks すなわち >= 25%、誤昇格の自動減衰) [ratio_den]
constexpr uint64_t kDefaultStatsLogEveryTokens   = 16u;     // 統計ログ定期出力間隔 [tokens]
constexpr int      kMaxSpecBatchTokens           = 8;       // DSpark 投機検証バッチで同時に被曝追跡する最大トークン数 [tokens]
constexpr uint32_t kDefaultRsSeqSnapshots        = static_cast<uint32_t>(kMaxSpecBatchTokens); // リカレント状態スナップショット面数 (LingSante KDA: 252 MiB/面) [planes]
constexpr size_t   kMxfp4UnitRecordBytes         = 8192u;   // Exact-MXFP4 1 ニューロン行レコードサイズ (gate/up/down 3 行 + 整列パディング) [bytes]
constexpr int32_t  kInvalidTokenId               = -1;

// 静的量子化誤差係数 (Gate-1 L00/L20 実測の Full-SwiGLU rel_l2 に基づく)
constexpr float kSigma1p00Bit = 0.68f;  // avg_bits < 1.25 [rel_l2]
constexpr float kSigma1p50Bit = 0.50f;  // avg_bits < 1.75 [rel_l2]
constexpr float kSigma2p00Bit = 0.35f;  // avg_bits < 2.25 [rel_l2]
constexpr float kSigma2p50Bit = 0.22f;  // avg_bits < 2.75 [rel_l2]
constexpr float kSigma3p00Bit = 0.14f;  // avg_bits >= 2.75 [rel_l2]
constexpr float kSigmaExact4b = 0.00f;  // Exact-MXFP4 オーバーレイヒット時 (誤差ゼロ) [rel_l2]

inline float avg_bits_to_static_sigma(float avg_bits) {
    if (avg_bits < 1.25f) return kSigma1p00Bit;
    if (avg_bits < 1.75f) return kSigma1p50Bit;
    if (avg_bits < 2.25f) return kSigma2p00Bit;
    if (avg_bits < 2.75f) return kSigma2p50Bit;
    return kSigma3p00Bit;
}

// SwiGLU クランプ上限の正規化: +INF / NaN / <= 0 は無クランプ (0.0f) とみなす。
// (DeepSeek-V4.1: 全層 7.0f、LingSante-3.1-flash: L04..L64 無クランプ 0/+INF、L65..L71 10.0f)
inline float normalize_swiglu_clamp_limit(float limit) {
    return (std::isfinite(limit) && limit > 0.0f) ? limit : 0.0f;
}

// ggml_cuda_op_swiglu_clamp_single とビット仕様一致する参照 SwiGLU 計算 (CPU Gate-1 検証用)
inline float apply_swiglu_clamp_ref(float gate, float up, float limit) {
    const float lim = normalize_swiglu_clamp_limit(limit);
    float g = gate;
    float u = up;
    if (lim > 0.0f) {
        g = std::fmin(g, lim);
        u = std::fmax(std::fmin(u, lim), -lim);
    }
    const float silu_g = g / (1.0f + std::exp(-g));
    return silu_g * u;
}

// Exact-MXFP4 1 エキスパート当たりのバイトサイズ [bytes]
// (DS41 M=2048 -> 16 MiB, LingSante M=1280 -> 10 MiB)
inline size_t mxfp4_expert_bytes(int ffn_dim) {
    return (ffn_dim > 0) ? (static_cast<size_t>(ffn_dim) * kMxfp4UnitRecordBytes) : 0u;
}

// GPU 被曝累積カーネル (kernel_ktr4_accum_exposure) と同一式の CPU 参照関数。
// 任意モデル (DS41 top_k=6/E=384, LingSante top_k=8/E=512 等) で単層被曝度を算出する。
inline float compute_weighted_layer_exposure(
    const int32_t* ids,
    const float* weights,
    int top_k,
    const float* sigma_table,
    int n_experts) {
    if (ids == nullptr || sigma_table == nullptr || top_k <= 0 || n_experts <= 0) {
        return 0.0f;
    }
    float w_sum = 0.0f;
    float s_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int32_t e = ids[k];
        const float s = (e >= 0 && e < n_experts) ? sigma_table[e] : kSigma1p50Bit;
        const float w = (weights != nullptr) ? std::fabs(weights[k]) : 1.0f;
        w_sum += w;
        s_sum += w * s;
    }
    if (w_sum > 1e-6f) {
        return s_sum / w_sum;
    }
    float avg_s = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int32_t e = ids[k];
        avg_s += (e >= 0 && e < n_experts) ? sigma_table[e] : kSigma1p50Bit;
    }
    return avg_s / static_cast<float>(top_k);
}

// UniversalAutomaton::is_layer_sparse_eligible の CPU 参照ミラー
// 最初 4 MoE 層および最後 6 MoE 層を Dense 保護する。
inline bool is_moe_layer_sparse_eligible(int il, int first_moe_layer, int n_moe_layers) {
    constexpr int kProtectFirstLayers = 4;
    constexpr int kProtectLastLayers = 6;
    const int rel_il = il - first_moe_layer;
    return (rel_il >= kProtectFirstLayers) && (rel_il < n_moe_layers - kProtectLastLayers);
}

enum class VerifyReason : uint8_t {
    kNoneSkip          = 0,
    kHardLowMargin     = 1,
    kSoftMarginAndLowB = 2,
    kNgramBoosted      = 3,
    kDsparkDisagreed   = 4,
};

struct VerifyDecision {
    bool         should_verify = false;
    VerifyReason reason        = VerifyReason::kNoneSkip;
    bool         ngram_hit     = false;
    float        eff_hard      = kDefaultMarginHardLogits;
    float        eff_soft      = kDefaultMarginSoftLogits;
};

struct Ktr4EccConfig {
    bool     enabled            = kDefaultEccEnabled;
    float    margin_hard        = kDefaultMarginHardLogits;
    float    margin_soft        = kDefaultMarginSoftLogits;
    float    exposure_thresh    = kDefaultExposureThresh;
    float    min_exp_for_hard   = kDefaultMinExposureForHard;
    float    ngram_boost        = kDefaultNgramMarginBoost;
    float    exact_max_bits     = kDefaultExactMaxBits;
    float    min_router_share     = kDefaultMinRouterShare;
    float    dspark_agreed_marg   = kDefaultDsparkAgreedMargin;
    float    dspark_disagree_marg = kDefaultDsparkDisagreeMargin;
    float    dspark_disagree_gap  = kDefaultDsparkDisagreeGap;
    bool     exact_mode_full      = true;   // true: 全 active 6 体 Exact 4-bit / false: lowbit のみ外科昇格
    bool     overlay_hot_use    = false;  // true: 通常パスでも昇格済み Exact 4-bit を再利用
    int      exact_prefill_mode = 0;      // 0: OFF / 1(lowbit): < exact_max_bits のみ Exact Prefill / 2(full): 全 Top-K Exact Prefill
    uint32_t exact_prefill_cap  = kDefaultExactPrefillFullCap;
    uint32_t rs_seq_snapshots   = kDefaultRsSeqSnapshots;  // リカレント状態ロールバック面数 (LLAMA_KTR4_RS_SEQ, 0..8)
    uint64_t log_every_tokens   = kDefaultStatsLogEveryTokens;

    static Ktr4EccConfig from_env() {
        Ktr4EccConfig c;
        const char* en = std::getenv("LLAMA_KTR4_ECC");
        c.enabled = (en != nullptr && std::atoi(en) != 0);
        if (const char* v = std::getenv("LLAMA_KTR4_MARGIN_HARD")) {
            c.margin_hard = std::max(0.0f, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_MARGIN_SOFT")) {
            c.margin_soft = std::max(c.margin_hard, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_EXPOSURE_THRESH")) {
            c.exposure_thresh = std::max(0.0f, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_MIN_EXP_HARD")) {
            c.min_exp_for_hard = std::max(0.0f, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_NGRAM_BOOST")) {
            c.ngram_boost = std::max(0.0f, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_EXACT_MAX_BITS")) {
            c.exact_max_bits = std::max(1.0f, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_MIN_ROUTER_SHARE")) {
            c.min_router_share = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(v))));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_DSPARK_AGREED_MARGIN")) {
            c.dspark_agreed_marg = std::max(0.0f, static_cast<float>(std::atof(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_DSPARK_DISAGREE_MARGIN")) {
            c.dspark_disagree_marg = static_cast<float>(std::atof(v));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_DSPARK_DISAGREE_GAP")) {
            c.dspark_disagree_gap = static_cast<float>(std::atof(v));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_EXACT_MODE")) {
            c.exact_mode_full = (std::strcmp(v, "lowbit") != 0);
        }
        if (const char* v = std::getenv("LLAMA_KTR4_OVERLAY_HOT_USE")) {
            c.overlay_hot_use = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("LLAMA_KTR4_EXACT_PREFILL")) {
            c.exact_prefill_mode = parse_exact_prefill_mode(v);
        }
        if (const char* v = std::getenv("LLAMA_KTR4_EXACT_PREFILL_CAP")) {
            c.exact_prefill_cap = static_cast<uint32_t>(std::max(1, std::atoi(v)));
        }
        if (const char* v = std::getenv("LLAMA_KTR4_RS_SEQ")) {
            c.rs_seq_snapshots = parse_rs_seq_snapshots(v);
        }
        if (const char* v = std::getenv("LLAMA_KTR4_LOG_EVERY")) {
            c.log_every_tokens = static_cast<uint64_t>(std::max(1, std::atoi(v)));
        }
        return c;
    }

    static uint32_t parse_rs_seq_snapshots(const char* v) {
        if (v == nullptr || v[0] == '\0') return kDefaultRsSeqSnapshots;
        const int n = std::atoi(v);
        if (n <= 0) return 0u;
        return static_cast<uint32_t>(std::min(n, kMaxSpecBatchTokens));
    }

    static int parse_exact_prefill_mode(const char* v) {
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "lowbit") == 0) return 1;
        if (std::strcmp(v, "full") == 0) return 2;
        const int n = std::atoi(v);
        if (n <= 0) return 0;
        return (n >= 2) ? 2 : 1;
    }
};

// 専門辞書カートリッジ / RDMA / カルテ・社内 DB アダプタ向け拡張イベント構造体
struct Ktr4AdapterEvent {
    int32_t      prev2_tok   = kInvalidTokenId;
    int32_t      prev1_tok   = kInvalidTokenId;
    int32_t      tok_ktr3    = kInvalidTokenId;
    int32_t      tok_exact   = kInvalidTokenId;
    float        margin_ktr3 = 0.0f;
    float        exposure    = 0.0f;
    VerifyReason reason      = VerifyReason::kNoneSkip;
};
using Ktr4AdapterCallback = void (*)(const Ktr4AdapterEvent& ev, void* user_data);

// ロジット配列から厳密な Top-1 トークンと Top-1 vs Top-2 マージン (z1 - z2) を算出する。
// NaN を含む不正値はスキップし、同値時は語彙 ID が小さい方を優先する (llama.cpp 決定論と一致)。
inline bool compute_top1_top2_margin(
    const float* logits,
    int32_t n_vocab,
    int32_t& out_top1,
    float& out_margin) {
    if (logits == nullptr || n_vocab < 2) {
        out_top1 = kInvalidTokenId;
        out_margin = 0.0f;
        return false;
    }
    float best1 = -std::numeric_limits<float>::infinity();
    float best2 = -std::numeric_limits<float>::infinity();
    int32_t id1 = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            continue;
        }
        if (v > best1) {
            best2 = best1;
            best1 = v;
            id1 = i;
        } else if (v > best2) {
            best2 = v;
        }
    }
    if (!std::isfinite(best1) || !std::isfinite(best2)) {
        out_top1 = id1;
        out_margin = 0.0f;
        return false;
    }
    out_top1 = id1;
    out_margin = best1 - best2;
    return true;
}

struct NgramSlot {
    uint64_t key        = 0u;
    uint32_t flips      = 0u;
    uint32_t checks     = 0u;
    bool     occupied   = false;
};

struct Ktr4EccStats {
    uint64_t total_steps      = 0u;
    uint64_t verified_steps   = 0u;
    uint64_t flips_repaired   = 0u;
    uint64_t rollback_skipped = 0u;
    uint64_t ngram_hits       = 0u;
    uint64_t ngram_entries    = 0u;
    double   sum_verify_ms    = 0.0;
    double   sum_exposure     = 0.0;
};

// 動的ポリシー更新用構造体（サーバ再起動なし・ドメイン切替/PID 適応制御向け）
struct Ktr4RuntimePolicy {
    float    margin_hard        = kDefaultMarginHardLogits;
    float    margin_soft        = kDefaultMarginSoftLogits;
    float    exposure_thresh    = kDefaultExposureThresh;
    float    min_exp_for_hard   = kDefaultMinExposureForHard;
    float    ngram_boost        = kDefaultNgramMarginBoost;
    float    dspark_agreed_marg   = kDefaultDsparkAgreedMargin;
    float    dspark_disagree_marg = kDefaultDsparkDisagreeMargin;
    float    dspark_disagree_gap  = kDefaultDsparkDisagreeGap;
    float    exact_max_bits       = kDefaultExactMaxBits;
    float    min_router_share   = kDefaultMinRouterShare;
    bool     exact_mode_full    = true;
    int      exact_prefill_mode = 0;
    uint32_t exact_prefill_cap  = kDefaultExactPrefillFullCap;
};

class Ktr4EccController {
public:
    explicit Ktr4EccController(Ktr4EccConfig cfg) : cfg_(cfg) {
        std::fill(std::begin(ngram_), std::end(ngram_), NgramSlot{});
    }

    const Ktr4EccConfig& config() const { return cfg_; }

    // 実行中に全マージン/被曝/昇格ポリシーを原子的に動的更新する（再起動不要）
    void update_policy(const Ktr4RuntimePolicy& p) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_.margin_hard        = std::max(0.0f, p.margin_hard);
        cfg_.margin_soft        = std::max(cfg_.margin_hard, p.margin_soft);
        cfg_.exposure_thresh    = std::max(0.0f, p.exposure_thresh);
        cfg_.min_exp_for_hard   = std::max(0.0f, p.min_exp_for_hard);
        cfg_.ngram_boost        = std::max(0.0f, p.ngram_boost);
        cfg_.dspark_agreed_marg   = std::max(0.0f, p.dspark_agreed_marg);
        cfg_.dspark_disagree_marg = p.dspark_disagree_marg;
        cfg_.dspark_disagree_gap  = p.dspark_disagree_gap;
        cfg_.exact_max_bits       = std::max(1.0f, p.exact_max_bits);
        cfg_.min_router_share   = std::max(0.0f, std::min(1.0f, p.min_router_share));
        cfg_.exact_mode_full    = p.exact_mode_full;
        cfg_.exact_prefill_mode = (p.exact_prefill_mode <= 0) ? 0 : ((p.exact_prefill_mode >= 2) ? 2 : 1);
        cfg_.exact_prefill_cap  = std::max<uint32_t>(1u, p.exact_prefill_cap);
    }

    Ktr4RuntimePolicy current_policy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return Ktr4RuntimePolicy{
            cfg_.margin_hard,
            cfg_.margin_soft,
            cfg_.exposure_thresh,
            cfg_.min_exp_for_hard,
            cfg_.ngram_boost,
            cfg_.dspark_agreed_marg,
            cfg_.dspark_disagree_marg,
            cfg_.dspark_disagree_gap,
            cfg_.exact_max_bits,
            cfg_.min_router_share,
            cfg_.exact_mode_full,
            cfg_.exact_prefill_mode,
            cfg_.exact_prefill_cap,
        };
    }

    void set_adapter_callback(Ktr4AdapterCallback cb, void* user_data) {
        std::lock_guard<std::mutex> lk(mu_);
        adapter_cb_ = cb;
        adapter_user_data_ = user_data;
    }

    void reset_ngram_table() {
        std::lock_guard<std::mutex> lk(mu_);
        std::fill(std::begin(ngram_), std::end(ngram_), NgramSlot{});
        stats_.ngram_entries = 0u;
    }

    // 2-gram キーを SplitMix64 でハッシュし、直近反転率が維持されている文脈かを O(1) 判定する。
    // 一度だけの偶発反転は 4 回連続の一致検証 (1/5 = 20% < 25%) で自動降格し、長時間生成時の
    // 検証率膨張を防ぐ。
    bool lookup_ngram_hot_locked(int32_t prev2_tok, int32_t prev1_tok) const {
        if (prev1_tok < 0) return false;
        const uint64_t key = make_ngram_key(prev2_tok, prev1_tok);
        const uint32_t idx = hash_key(key) & (kDefaultNgramTableSize - 1u);
        const NgramSlot& sl = ngram_[idx];
        return sl.occupied && sl.key == key &&
               sl.flips >= kDefaultNgramPromoteFlips &&
               (sl.flips * kDefaultNgramMinFlipRatioDen >= sl.checks);
    }

    VerifyDecision evaluate_step(
        float margin_logits,
        float exposure_rel_l2,
        int32_t prev2_tok,
        int32_t prev1_tok,
        bool dspark_high_conf_disagree = false,
        bool dspark_agreed = false) {
        std::lock_guard<std::mutex> lk(mu_);
        VerifyDecision dec{};
        if (!cfg_.enabled) {
            return dec;
        }
        ++stats_.total_steps;
        stats_.sum_exposure += static_cast<double>(exposure_rel_l2);

        const bool ng_hot = lookup_ngram_hot_locked(prev2_tok, prev1_tok);
        dec.ngram_hit = ng_hot;
        if (ng_hot) {
            ++stats_.ngram_hits;
        }
        const float boost = ng_hot ? cfg_.ngram_boost : 0.0f;
        dec.eff_hard = cfg_.margin_hard + boost;
        dec.eff_soft = cfg_.margin_soft + boost;

        // オーバーレイ昇格済み等で低ビット被曝が極小 (< min_exp_for_hard) なら再検証不要
        if (exposure_rel_l2 < cfg_.min_exp_for_hard && !ng_hot) {
            return dec;
        }

        // DSpark 二重一致（Dual-Consensus）: Q8_0 ドラフタと 552B KTR3 が独立に同一 Top-1 で一致した位置は
        // 既に 2 モデル間パリティ検査を通過しているため、極低マージン (< dspark_agreed_marg) のみ再検証する。
        if (dspark_agreed && !dspark_high_conf_disagree) {
            const float agreed_thr = std::min(cfg_.margin_hard, cfg_.dspark_agreed_marg) + (ng_hot ? boost : 0.0f);
            if (margin_logits < agreed_thr) {
                dec.should_verify = true;
                dec.reason = ng_hot ? VerifyReason::kNgramBoosted : VerifyReason::kHardLowMargin;
            }
            return dec;
        }

        // DSpark 独立不一致検出: 独立 8-bit ドラフタとの高確信不一致時は、低ビット側の高マージン誤答を
        // 救済するため eff_soft を超えて dspark_disagree_marg（<= 0 でマージン無制限）まで強制再検証する。
        if (dspark_high_conf_disagree &&
            (cfg_.dspark_disagree_marg <= 0.0f ||
             margin_logits < std::max(dec.eff_soft, cfg_.dspark_disagree_marg))) {
            dec.should_verify = true;
            dec.reason = VerifyReason::kDsparkDisagreed;
        } else if (margin_logits < cfg_.margin_hard) {
            dec.should_verify = true;
            dec.reason = VerifyReason::kHardLowMargin;
        } else if (ng_hot && margin_logits < dec.eff_hard) {
            dec.should_verify = true;
            dec.reason = VerifyReason::kNgramBoosted;
        } else if (margin_logits < dec.eff_soft && exposure_rel_l2 >= cfg_.exposure_thresh) {
            dec.should_verify = true;
            dec.reason = ng_hot ? VerifyReason::kNgramBoosted : VerifyReason::kSoftMarginAndLowB;
        }
        return dec;
    }

    void record_rollback_skipped() {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.rollback_skipped;
    }

    void record_verify_result(
        int32_t prev2_tok,
        int32_t prev1_tok,
        int32_t tok_ktr3,
        int32_t tok_exact,
        float margin_ktr3,
        float exposure_rel_l2,
        VerifyReason reason,
        double verify_ms) {
        Ktr4AdapterCallback cb = nullptr;
        void* cb_ud = nullptr;
        bool should_log = false;
        Ktr4EccStats snap{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.verified_steps;
            stats_.sum_verify_ms += verify_ms;
            const bool flipped = (tok_ktr3 != tok_exact);
            if (flipped) {
                ++stats_.flips_repaired;
                if (prev1_tok >= 0) {
                    const uint64_t key = make_ngram_key(prev2_tok, prev1_tok);
                    const uint32_t idx = hash_key(key) & (kDefaultNgramTableSize - 1u);
                    NgramSlot& sl = ngram_[idx];
                    if (!sl.occupied || sl.key != key) {
                        if (!sl.occupied) ++stats_.ngram_entries;
                        sl.key = key;
                        sl.flips = 1u;
                        sl.checks = 1u;
                        sl.occupied = true;
                    } else {
                        ++sl.flips;
                        ++sl.checks;
                    }
                }
            } else if (prev1_tok >= 0) {
                // 非反転の検証通過も checks へ記録し、偶発 1 回反転 2-gram を自動減衰・降格する
                const uint64_t key = make_ngram_key(prev2_tok, prev1_tok);
                const uint32_t idx = hash_key(key) & (kDefaultNgramTableSize - 1u);
                NgramSlot& sl = ngram_[idx];
                if (sl.occupied && sl.key == key) {
                    ++sl.checks;
                }
            }
            cb = adapter_cb_;
            cb_ud = adapter_user_data_;
            if (cfg_.log_every_tokens > 0u &&
                (stats_.verified_steps == 1u || (stats_.verified_steps % cfg_.log_every_tokens) == 0u)) {
                should_log = true;
                snap = stats_;
            }
        }
        if (cb != nullptr) {
            Ktr4AdapterEvent ev{prev2_tok, prev1_tok, tok_ktr3, tok_exact, margin_ktr3, exposure_rel_l2, reason};
            cb(ev, cb_ud);
        }
        if (should_log) {
            const double v_pct = 100.0 * static_cast<double>(snap.verified_steps) /
                                 static_cast<double>(std::max<uint64_t>(1u, snap.total_steps));
            const double avg_ms = snap.sum_verify_ms / static_cast<double>(std::max<uint64_t>(1u, snap.verified_steps));
            const double avg_exp = snap.sum_exposure / static_cast<double>(std::max<uint64_t>(1u, snap.total_steps));
            std::fprintf(
                stderr,
                "[KTR4_ECC] steps=%llu verified=%llu (%.1f%%) flips_repaired=%llu ngram_hits=%llu ngram_keys=%llu avg_verify=%.1fms avg_exp=%.3f skip_rb=%llu\n",
                static_cast<unsigned long long>(snap.total_steps),
                static_cast<unsigned long long>(snap.verified_steps),
                v_pct,
                static_cast<unsigned long long>(snap.flips_repaired),
                static_cast<unsigned long long>(snap.ngram_hits),
                static_cast<unsigned long long>(snap.ngram_entries),
                avg_ms,
                avg_exp,
                static_cast<unsigned long long>(snap.rollback_skipped));
        }
    }

    Ktr4EccStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    static uint64_t make_ngram_key(int32_t prev2_tok, int32_t prev1_tok) {
        const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(prev2_tok));
        const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(prev1_tok));
        return (hi << 32) | lo;
    }

    static uint32_t hash_key(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        return static_cast<uint32_t>(x);
    }

    Ktr4EccConfig       cfg_;
    mutable std::mutex  mu_;
    NgramSlot           ngram_[kDefaultNgramTableSize];
    Ktr4EccStats        stats_{};
    Ktr4AdapterCallback adapter_cb_        = nullptr;
    void*               adapter_user_data_ = nullptr;
};

}  // namespace kisn_ktr4
