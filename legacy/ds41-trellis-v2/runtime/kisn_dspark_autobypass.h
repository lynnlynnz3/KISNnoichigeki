// SPDX-License-Identifier: MIT
// ============================================================================
// KISN DSpark Adaptive Pure-AR Auto-Bypass Controller (Opt-In)
//
// このファイルの責務 (Responsibility):
//   - 1x DGX Spark 上の `KTR3 + Unsloth DSpark` 構成において、投機デコード (T=4) の
//     採択率が損益分岐点 (~51% / mean_len 2.52) を下回る日本語自由文や低採択英文を
//     自動検出し、その区間だけドラフト生成をスキップして純 AR (T=1, ~20 tok/s) へ
//     自動バイパスする。
//   - 高採択タスク（コード・数列・JSON・画像 OCR / GUI 座標等）では DSpark をそのまま
//     有効維持し、1 プロセス・リロードゼロ・数学的 100% ロスレスで両立する。
//
// 安全性・正確性の不変条件 (Safety Invariants):
//   1. 既定 OFF (`LLAMA_DSPARK_AUTO_BYPASS=1` 指定時のみ動作)。未指定時は従来動作 100% 維持。
//   2. バイパス中も `common_speculative_process()` (T=1 で <0.4 ms/token) は継続実行する。
//      これにより `ctx_dft` の 128-token スライディング窓 KV が常時完全同期され、
//      途中プローブ復帰やマルチターン会話（日本語 → コード切替）でも精度・状態が崩れない。
//   3. 投機デコードは厳密な rejection sampling であるため、ドラフトをスキップしても
//      生成されるトークン列は数学的に完全同一（精度劣化 0.00%）。
//   4. 画像/カメラ入力 (`batch.embd != nullptr`) を含むターンでは日本語テキスト事前バイパスを
//      抑止し、画像 OCR / 座標出力で高採択 (~78%) が出るケースを保護する。
//
// ここでは扱わないこと (Out of Scope):
//   - DSpark ドラフタの推論グラフや重み管理 (`src/models/dflash.cpp` が担当)。
//   - KTR3 CUDA カーネル (`kisn_trellis_v3_runtime.cuh` が担当)。
// ============================================================================
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace kisn_dspark {

// ---- 名前付き定数 (単位付き) ----
// 実測根拠: 1x DGX Spark (GB10) において GPU DSpark T=4 は ~126 ms/step、
// 純 AR T=1 は ~50 ms/step のため損益分岐点は mean_len = 2.52 (accepted = 1.52 tokens)。
constexpr bool     kDefaultAutoBypassEnabled      = false;  // 既定 OFF (オプトイン規約)
constexpr double   kDefaultMinEmaAcceptedTokens   = 1.50;   // バイパス発動する EMA 採択トークン下限 [tokens/step]
constexpr double   kDefaultEmaAlpha               = 0.35;   // 採択トークン数 EMA の平滑化係数
constexpr uint32_t kDefaultBypassWarmupCalls      = 4;      // 判定開始までの最小ドラフト呼び出し回数 [calls]
constexpr uint32_t kDefaultBypassCooldownTokens   = 64;     // 純 AR バイパス継続トークン数 [tokens]
constexpr uint16_t kProbeReenableMinAccepted      = 3;      // n_max=4 の損益分岐 (mean_len~2.9) を超える復帰最小採択数 [tokens]
constexpr size_t   kDefaultJpKanaMinCount         = 4;      // 日本語自由文と判定する最小かな文字数 [codepoints]
constexpr size_t   kPromptTailScanBytes           = 640;    // プロンプト末尾から言語・コード判定に走査する上限 [bytes]

struct AutoBypassConfig {
    bool     enabled                   = kDefaultAutoBypassEnabled;
    double   min_ema_accepted_tokens   = kDefaultMinEmaAcceptedTokens;
    double   ema_alpha                 = kDefaultEmaAlpha;
    uint32_t warmup_calls              = kDefaultBypassWarmupCalls;
    uint32_t cooldown_tokens           = kDefaultBypassCooldownTokens;
    size_t   jp_kana_min_count         = kDefaultJpKanaMinCount;
};

struct SeqBypassState {
    bool     saw_vision_in_prefill     = false;  // 直前 Prefill で画像埋め込みを受け取ったか
    bool     bypass_probe_armed        = false;  // クールダウン明け 1 回プローブ待ちか
    bool     awaiting_probe_result     = false;  // プローブドラフト発行済み・accept 待ちか
    uint32_t cooldown_remaining_tokens = 0;      // 純 AR バイパス残りトークン数 [tokens]
    uint32_t draft_calls_in_turn       = 0;      // 現ターンでのドラフト呼び出し回数 [calls]
    double   ema_accepted_tokens       = 0.0;    // 採択トークン数の指数移動平均 [tokens/step]
};

struct AutoBypassStats {
    uint64_t bypassed_steps       = 0;  // 純 AR へバイパスした総ステップ数 [steps]
    uint64_t jp_fastpath_triggers = 0;  // 日本語テキスト事前バイパス発動回数 [turns]
    uint64_t low_acc_triggers     = 0;  // 低採択率 EMA による動的バイパス発動回数 [events]
    uint64_t probe_reenter_count  = 0;  // クールダウン明けプローブで再バイパスした回数 [events]
    uint64_t probe_resume_count   = 0;  // クールダウン明けプローブで DSpark 復帰した回数 [events]
    uint64_t vision_exempt_turns  = 0;  // 画像入力により事前バイパスを除外したターン数 [turns]
};

// 環境変数から設定を読み込む。未設定時はすべて名前付き定数既定値を使う。
inline AutoBypassConfig load_config_from_env() {
    AutoBypassConfig cfg;
    if (const char * v = std::getenv("LLAMA_DSPARK_AUTO_BYPASS")) {
        cfg.enabled = (std::atoi(v) != 0);
    }
    if (const char * v = std::getenv("LLAMA_DSPARK_BYPASS_MIN_ACC")) {
        const double parsed = std::atof(v);
        if (parsed >= 0.0 && parsed <= 8.0) {
            cfg.min_ema_accepted_tokens = parsed;
        }
    }
    if (const char * v = std::getenv("LLAMA_DSPARK_BYPASS_COOLDOWN")) {
        const int parsed = std::atoi(v);
        if (parsed >= 1 && parsed <= 1024) {
            cfg.cooldown_tokens = static_cast<uint32_t>(parsed);
        }
    }
    if (const char * v = std::getenv("LLAMA_DSPARK_BYPASS_WARMUP")) {
        const int parsed = std::atoi(v);
        if (parsed >= 1 && parsed <= 64) {
            cfg.warmup_calls = static_cast<uint32_t>(parsed);
        }
    }
    if (const char * v = std::getenv("LLAMA_DSPARK_BYPASS_JP_KANA_MIN")) {
        const int parsed = std::atoi(v);
        if (parsed >= 1 && parsed <= 256) {
            cfg.jp_kana_min_count = static_cast<size_t>(parsed);
        }
    }
    return cfg;
}

// UTF-8 文字列中のひらがな (U+3040..U+309F) とカタカナ (U+30A0..U+30FF) の文字数を数える。
inline size_t count_japanese_kana_utf8(const std::string & text) {
    size_t count = 0;
    const size_t n = text.size();
    for (size_t i = 0; i + 2 < n; ) {
        const uint8_t b0 = static_cast<uint8_t>(text[i]);
        if ((b0 & 0x80u) == 0u) {
            i += 1;
            continue;
        }
        // UTF-8 3 バイト列 (U+0800..U+FFFF): ひらがな/カタカナは E3 81 80 .. E3 83 BF
        if ((b0 & 0xF0u) == 0xE0u) {
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                const uint32_t cp =
                    ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                    ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6)  |
                     (static_cast<uint32_t>(b2 & 0x3Fu));
                if (cp >= 0x3040u && cp <= 0x30FFu) {
                    count += 1;
                }
            }
            i += 3;
            continue;
        }
        if ((b0 & 0xE0u) == 0xC0u) {
            i += 2;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            i += 4;
        } else {
            i += 1;
        }
    }
    return count;
}

// プロンプト末尾がコード・JSON・数列など高採択になりやすい構造化タスクか判定する。
inline bool has_structured_or_code_hint(const std::string & text) {
    std::string lower;
    lower.reserve(text.size());
    for (unsigned char ch : text) {
        lower.push_back(static_cast<char>(std::tolower(ch)));
    }
    static constexpr const char * kHints[] = {
        "```", "python", "def ", "class ", "function", "json", "yaml",
        "sql", "c++", "cuda", "rust", "bash", "javascript", "typescript",
        "fibonacci", "regex", "html", "xml",
        // 日本語のコード・構造化出力指示キーワード
        "コード", "関数", "プログラム", "スクリプト", "実装", "数列", "フィボナッチ", "json形式"
    };
    for (const char * hint : kHints) {
        if (lower.find(hint) != std::string::npos) {
            return true;
        }
    }
    return false;
}

class AutoBypassController {
public:
    explicit AutoBypassController(size_t n_seq = 1, AutoBypassConfig cfg = load_config_from_env())
        : cfg_(cfg), seqs_(std::max<size_t>(1, n_seq)) {}

    bool is_enabled() const { return cfg_.enabled; }
    const AutoBypassConfig & config() const { return cfg_; }
    const AutoBypassStats  & stats()  const { return stats_; }

    // Prefill 中にマルチモーダル/カメラ画像埋め込み (batch.embd != nullptr) が来たことを記録する。
    void on_process_batch(int32_t seq_id, bool has_embeddings) {
        if (!cfg_.enabled || !has_embeddings) {
            return;
        }
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
            return;
        }
        seqs_[static_cast<size_t>(seq_id)].saw_vision_in_prefill = true;
    }

    // 新しい生成ターン開始時に呼ばれ、状態をリセットしつつ日本語自由文の即バイパスを判定する。
    void on_begin_turn(int32_t seq_id, const std::string & prompt_tail_utf8) {
        if (!cfg_.enabled) {
            return;
        }
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
            return;
        }
        SeqBypassState & st = seqs_[static_cast<size_t>(seq_id)];
        const bool is_vision_turn = st.saw_vision_in_prefill;
        st = SeqBypassState{};

        if (is_vision_turn) {
            // カメラ/画像入力は OCR・座標・構造化応答で高採択 (~78%) になりやすいため事前バイパスしない。
            // 自由日本語説明で採択率が低ければ後段の EMA ルールが自動で純 AR へ逃がす。
            stats_.vision_exempt_turns += 1;
            return;
        }

        const size_t kana_count = count_japanese_kana_utf8(prompt_tail_utf8);
        if (kana_count >= cfg_.jp_kana_min_count && !has_structured_or_code_hint(prompt_tail_utf8)) {
            st.cooldown_remaining_tokens = cfg_.cooldown_tokens;
            st.bypass_probe_armed        = true;
            stats_.jp_fastpath_triggers += 1;
        }
    }

    // ドラフト発行直前に呼ぶ。true を返したらドラフトをスキップし純 AR (T=1) を実行する。
    bool should_bypass_draft(int32_t seq_id) {
        if (!cfg_.enabled) {
            return false;
        }
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
            return false;
        }
        SeqBypassState & st = seqs_[static_cast<size_t>(seq_id)];
        if (st.cooldown_remaining_tokens > 0) {
            st.cooldown_remaining_tokens -= 1;
            stats_.bypassed_steps += 1;
            return true;
        }
        return false;
    }

    // 実際に非空ドラフトが発行された直後に呼ぶ (プローブ結果待ちフラグをセット)。
    void on_draft_emitted(int32_t seq_id) {
        if (!cfg_.enabled) {
            return;
        }
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
            return;
        }
        SeqBypassState & st = seqs_[static_cast<size_t>(seq_id)];
        if (st.bypass_probe_armed) {
            st.bypass_probe_armed    = false;
            st.awaiting_probe_result = true;
        }
    }

    // 検証結果 (`n_accepted` 個のドラフトトークンが採択) を受け取り、EMA とバイパス遷移を更新する。
    void on_accept(int32_t seq_id, uint16_t n_accepted) {
        if (!cfg_.enabled) {
            return;
        }
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
            return;
        }
        SeqBypassState & st = seqs_[static_cast<size_t>(seq_id)];
        st.draft_calls_in_turn += 1;
        if (st.draft_calls_in_turn == 1) {
            st.ema_accepted_tokens = static_cast<double>(n_accepted);
        } else {
            st.ema_accepted_tokens =
                cfg_.ema_alpha * static_cast<double>(n_accepted) +
                (1.0 - cfg_.ema_alpha) * st.ema_accepted_tokens;
        }

        if (st.awaiting_probe_result) {
            st.awaiting_probe_result = false;
            if (n_accepted < kProbeReenableMinAccepted) {
                st.cooldown_remaining_tokens = cfg_.cooldown_tokens;
                st.bypass_probe_armed        = true;
                stats_.probe_reenter_count  += 1;
            } else {
                // プローブで高採択を確認したため DSpark ON へ復帰する
                st.ema_accepted_tokens       = std::max(st.ema_accepted_tokens, static_cast<double>(n_accepted));
                stats_.probe_resume_count   += 1;
            }
            return;
        }

        if (st.draft_calls_in_turn >= cfg_.warmup_calls &&
            st.ema_accepted_tokens < cfg_.min_ema_accepted_tokens) {
            st.cooldown_remaining_tokens = cfg_.cooldown_tokens;
            st.bypass_probe_armed        = true;
            stats_.low_acc_triggers     += 1;
        }
    }

private:
    AutoBypassConfig            cfg_;
    std::vector<SeqBypassState> seqs_;
    AutoBypassStats             stats_;
};

} // namespace kisn_dspark
