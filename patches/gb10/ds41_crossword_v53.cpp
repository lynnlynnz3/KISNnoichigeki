// DeepSeek-V4.1-Flash-1017 (552B MoE Backbone / 748.49B incl. Engram)
// KISNnoichigeki v5.3 — Incremental Chunked Crossword + Parallel Prompt Prefill
//   + Early-Abort Branch 3A/3B/3C + Extended Warm KV/CSA Rollback Verification.
//
// このファイルの責務 (Responsibility):
//   - 単一 DGX Spark (GB10, Swap=0 B) 上で 552B/748.49B モデルを 1 回だけロードし、
//     同一の重みキャッシュ (GCLOCK Arena) と llama_context を使って以下 6 コマンドを提供する:
//     1) CHECK_KV_REUSE_EXTENDED (`CHECK_KV_REUSE_EXTENDED\t0\t0\t0`):
//        先にテスト入力で GCLOCK Arena をウォームアップした上で（コールドキャッシュ由来の
//        M_DEMAND<M 変動を排除）、以下 5 項目の DSV4 KV/CSA ロールバック数値検証を実行する:
//        ① prompt_cut (偶奇境界) ② mid_cut (圧縮ブロック境界前後) ③ 異サフィックス不変性
//        ④ Branch 3B (ロールバック無し継続) ⑤ ロールバック後 32 トークン連続 AR 一致率。
//     2) PREFILL_PROMPT (`PREFILL_PROMPT\t0\t<prompt>\t0`):
//        Mac MLX ドラフト生成と並列に GB10 側でプロンプトだけ先行プリフィルし、
//        末尾 logits を保持する（プロンプト計算レイテンシをドラフト生成の裏へ完全隠蔽）。
//     3) VERIFY_CHUNK (`VERIFY_CHUNK\t<relax_topk>\t<relax_margin>\t<chunk_text>`):
//        直前の PREFILL_PROMPT / VERIFY_CHUNK で構築済みの KV キャッシュへ追記デコードし、
//        プロンプトや先行チャンクの再計算ゼロで段階検証・早期打ち切り判定を行う。
//     4) VERIFY (`<relax_topk>\t<relax_margin>\t<prompt>\t<draft>`):
//        Pass-2 再検証や一括検証用のワンショット全位置並列検証。
//     5) AR_FROM_VERIFY (`AR_FROM_VERIFY\t<max_tokens>\t<keep_draft_tokens>\t0`):
//        直前の検証 KV 状態から Branch 3A (keep=0) / Branch 3C (keep=safe_prefix_tokens) /
//        Branch 3B (keep=n_draft) へ移行し、KV 検証合格時は seq_rm で再プリフィル 0 ms 実行。
//     6) AR (`AR\t<max_tokens>\t<prompt>\t<keep_prefix>`):
//        Arm 6 対照実験用の完全クリーン状態からの純粋 552B AR。
//
// 所有権と同期不変条件 (Ownership & Synchronization Invariants):
//   - main() の単一 stdin ループが llama_context / llama_memory_t / VerifySession を排他所有する。
//   - _exps と engram_embd は CPU バッファへ明示配置し、Swap == 0 B を維持する。
//   - tail_logits (n_vocab * sizeof(float) ≈ 517 KB) をチャンク間で保持することで、
//     llama_decode による logits バッファ上書き後も境界トークン 0 の厳密評価を維持する。

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

// ---- 名前付き定数（単位付き） ----
constexpr int32_t  kDefaultContextTokens = 8192;
constexpr int32_t  kDefaultBatchTokens = 2048;
constexpr int32_t  kDefaultUbatchTokens = 768;
constexpr uint32_t kDefaultRecurrentSnapshots = 576;
constexpr int32_t  kDefaultGpuLayers = 99;
constexpr int32_t  kDefaultThreadsDecode = 2;
constexpr int32_t  kDefaultThreadsBatch = 8;
constexpr int32_t  kMaxTokenizeBufferTokens = 4096;
constexpr int32_t  kContextSafetyMarginTokens = 8;
constexpr size_t   kPieceBufferBytes = 256;
constexpr int32_t  kMaxReportedWrinkles = 24;

// ---- Critical 判定 & Branch 3C 定数（単位付き） ----
constexpr int32_t  kOpeningStyleGuardPos = 2;
constexpr float    kSevereWrinkleMarginLogits = 4.0f;
constexpr float    kCriticalDigitMarginLogits = 2.5f;
constexpr float    kCriticalMcqMarginLogits = 3.5f;
constexpr float    kCriticalGeneralMarginLogits = 6.5f;

constexpr int32_t  kSevereClusterWindowTokens = 16;
constexpr int32_t  kSevereClusterMinCount = 3;
constexpr int32_t  kBranch3CMinPrefixTokens = 24;
constexpr double   kBranch3CMinPrefixRatio = 0.20;
constexpr double   kBranch3CMinPrefixValidPct = 92.0;
constexpr double   kBranch3CMaxPrefixSevereRatio = 0.03;
constexpr int32_t  kBranch3CMaxPrefixSevereBase = 2;
constexpr double   kBranch3CMaxPrefixMeanMarginLogits = 0.85;
constexpr double   kKvReuseMinCosine = 0.90;
constexpr double   kKvReuseStrictCutCosine = 0.94;
constexpr double   kKvReuseBaselineTolerance = 0.06;
constexpr int32_t  kKvLongArCheckTokens = 32;

static double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string & src) {
    std::string out;
    out.reserve(src.size() + 16);
    const size_t n = src.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(src[i]);
        if (c < 0x80) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) {
                        char hex[8];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                        out += hex;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            i += 1;
            continue;
        }
        size_t seq_len = 0;
        if ((c & 0xE0) == 0xC0) { seq_len = 2; }
        else if ((c & 0xF0) == 0xE0) { seq_len = 3; }
        else if ((c & 0xF8) == 0xF0) { seq_len = 4; }
        bool valid_utf8 = (seq_len >= 2 && i + seq_len <= n);
        for (size_t k = 1; valid_utf8 && k < seq_len; ++k) {
            if ((static_cast<unsigned char>(src[i + k]) & 0xC0) != 0x80) {
                valid_utf8 = false;
            }
        }
        if (valid_utf8) {
            out.append(src, i, seq_len);
            i += seq_len;
        } else {
            out += "\\ufffd";
            i += 1;
        }
    }
    return out;
}

static std::string unescape_tab_field(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\\' && i + 1 < in.size()) {
            const char nxt = in[++i];
            if (nxt == 'n') { out.push_back('\n'); }
            else if (nxt == 'r') { out.push_back('\r'); }
            else if (nxt == 't') { out.push_back('\t'); }
            else if (nxt == '\\') { out.push_back('\\'); }
            else { out.push_back(nxt); }
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
}

static std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) { ++b; }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) { --e; }
    return s.substr(b, e - b);
}

static bool has_ascii_digit(const std::string & s) {
    for (unsigned char c : s) {
        if (std::isdigit(c)) { return true; }
    }
    return false;
}

static std::string extract_digits_only(const std::string & s) {
    std::string d;
    for (unsigned char c : s) {
        if (std::isdigit(c)) { d.push_back(static_cast<char>(c)); }
    }
    return d;
}

static std::set<std::string> extract_prompt_numbers(const std::string & prompt) {
    std::set<std::string> nums;
    std::string cur;
    for (unsigned char c : prompt) {
        if (std::isdigit(c)) {
            cur.push_back(static_cast<char>(c));
        } else if (!cur.empty()) {
            nums.insert(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) {
        nums.insert(cur);
    }
    return nums;
}

static bool is_pure_markdown_noise(const std::string & tok) {
    const std::string s = trim_ascii(tok);
    if (s.empty()) { return true; }
    for (char c : s) {
        if (std::strchr("#*-_>`~:", c) == nullptr) { return false; }
    }
    return true;
}

static bool is_mcq_letter_token(const std::string & tok) {
    const std::string s = trim_ascii(tok);
    return s.size() == 1 && (s[0] == 'A' || s[0] == 'B' || s[0] == 'C' || s[0] == 'D');
}

static std::string token_to_piece_str(const llama_vocab * vocab, llama_token tok, bool special) {
    char buf[kPieceBufferBytes];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, special);
    if (n <= 0) { return ""; }
    return std::string(buf, static_cast<size_t>(std::min<int32_t>(n, static_cast<int32_t>(sizeof(buf)))));
}

static std::string detokenize_slice(const llama_vocab * vocab, const std::vector<llama_token> & toks, bool special) {
    std::string out;
    out.reserve(toks.size() * 4);
    for (llama_token tok : toks) {
        out += token_to_piece_str(vocab, tok, special);
    }
    return out;
}

static std::vector<llama_token> tokenize_text(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special) {
    std::vector<llama_token> toks(kMaxTokenizeBufferTokens);
    const int32_t n = llama_tokenize(
        vocab, text.data(), static_cast<int32_t>(text.size()),
        toks.data(), static_cast<int32_t>(toks.size()), add_special, parse_special);
    if (n < 0) {
        const int32_t need = -n;
        toks.resize(static_cast<size_t>(need));
        const int32_t n2 = llama_tokenize(
            vocab, text.data(), static_cast<int32_t>(text.size()),
            toks.data(), need, add_special, parse_special);
        toks.resize(n2 > 0 ? static_cast<size_t>(n2) : 0);
        return toks;
    }
    toks.resize(static_cast<size_t>(n));
    return toks;
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab, float * out_best_logit) {
    float best_logit = -std::numeric_limits<float>::infinity();
    llama_token best_id = 0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (logits[v] > best_logit) {
            best_logit = logits[v];
            best_id = v;
        }
    }
    if (out_best_logit) { *out_best_logit = best_logit; }
    return best_id;
}

static double cosine_similarity_vec(const std::vector<float> & a, const std::vector<float> & b, float * out_max_diff) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_diff = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) { max_diff = d; }
    }
    if (out_max_diff) { *out_max_diff = max_diff; }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

static int32_t decode_chunked_at_offset(
    llama_context * ctx,
    const std::vector<llama_token> & toks,
    int32_t base_pos,
    int32_t n_batch,
    bool all_logits) {
    const int32_t total = static_cast<int32_t>(toks.size());
    int32_t offset = 0;
    while (offset < total) {
        const int32_t chunk = std::min<int32_t>(n_batch, total - offset);
        llama_batch batch = llama_batch_init(chunk, 0, 1);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = toks[static_cast<size_t>(offset + i)];
            batch.pos[i] = base_pos + offset + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (all_logits || (offset + i == total - 1)) ? 1 : 0;
        }
        const int32_t rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) { return rc; }
        offset += chunk;
    }
    return 0;
}

struct CellEval {
    int32_t pos = 0;
    llama_token draft_id = 0;
    llama_token top1_id = 0;
    int32_t draft_rank_capped = 0;
    float logit_margin = 0.0f;
    int32_t critical_severity = 0;
    bool exact_match = false;
    bool valid_relaxed = false;
    bool is_eog_conflict = false;
    std::string draft_piece;
    std::string top1_piece;
};

// 増分チャンク検証と直後の AR_FROM_VERIFY で共有する検証セッション状態
struct VerifySession {
    bool active = false;
    int32_t n_prompt = 0;
    int32_t n_draft = 0;
    std::vector<llama_token> prompt_toks;
    std::set<std::string> prompt_numbers;
    std::vector<llama_token> draft_toks;
    std::vector<std::string> draft_pieces;
    std::vector<llama_token> top1_at_pos;  // size = n_draft + 1; index b = next token after draft[0..b-1]
    std::vector<float> tail_logits;        // logits at pos = n_prompt + n_draft - 1

    int32_t exact_count = 0;
    int32_t valid_count = 0;
    int32_t severe_count = 0;
    int32_t critical_count = 0;
    int32_t first_exact_mismatch = -1;
    int32_t first_wrinkle = -1;
    int32_t first_critical_pos = -1;
    double  sum_margin = 0.0;
    bool    end_expects_eog = false;
    bool    has_worst_critical = false;
    CellEval worst_critical{};
    std::vector<CellEval> wrinkles;

    std::vector<int32_t> pref_valid{0};
    std::vector<int32_t> pref_severe{0};
    std::vector<int32_t> pref_crit{0};
    std::vector<double>  pref_margin{0.0};

    void reset() {
        active = false;
        n_prompt = 0;
        n_draft = 0;
        prompt_toks.clear();
        prompt_numbers.clear();
        draft_toks.clear();
        draft_pieces.clear();
        top1_at_pos.clear();
        tail_logits.clear();
        exact_count = valid_count = severe_count = critical_count = 0;
        first_exact_mismatch = first_wrinkle = first_critical_pos = -1;
        sum_margin = 0.0;
        end_expects_eog = false;
        has_worst_critical = false;
        wrinkles.clear();
        pref_valid.assign(1, 0);
        pref_severe.assign(1, 0);
        pref_crit.assign(1, 0);
        pref_margin.assign(1, 0.0);
    }
};

static int32_t classify_critical_severity(
    int32_t pos,
    int32_t rank_1based,
    int32_t relax_topk,
    float margin,
    bool eog_conflict,
    const std::string & dp,
    const std::string & tp,
    const std::set<std::string> & prompt_numbers) {
    if (eog_conflict) { return 3; }
    const std::string dp_trim = trim_ascii(dp);
    const std::string tp_trim = trim_ascii(tp);
    const bool digit_conflict = has_ascii_digit(dp) && has_ascii_digit(tp) && (dp_trim != tp_trim);
    if (digit_conflict && margin >= kCriticalDigitMarginLogits) {
        // 問題文中の数値をそのまま復唱している言い換え（例: "15% discount" vs "85%"）は
        // margin < 6.5 なら誤検知を防ぐ（問題文に無い計算誤りは従来通り margin >= 2.5 で即検知）
        const std::string d_digits = extract_digits_only(dp_trim);
        const bool is_prompt_restatement = !d_digits.empty() && (prompt_numbers.count(d_digits) > 0);
        if (!is_prompt_restatement || margin >= kCriticalGeneralMarginLogits) {
            return 2;
        }
    }
    const bool mcq_conflict = is_mcq_letter_token(dp) && is_mcq_letter_token(tp) && (dp_trim != tp_trim);
    if (mcq_conflict && margin >= kCriticalMcqMarginLogits) { return 2; }
    if (is_pure_markdown_noise(dp) && !has_ascii_digit(tp)) { return 0; }
    if (rank_1based > relax_topk && margin >= kCriticalGeneralMarginLogits) {
        if (pos <= kOpeningStyleGuardPos && margin < kCriticalGeneralMarginLogits + 2.0f) {
            return 0;
        }
        return 1;
    }
    return 0;
}

static bool is_step_boundary_after(const std::string & cur_piece, const std::string & next_piece) {
    if (cur_piece.find('\n') != std::string::npos) { return true; }
    const std::string t = trim_ascii(cur_piece);
    if (t.empty()) { return false; }
    const char last = t.back();
    if (last == '!' || last == '?') { return true; }
    if (last == '.') {
        if (next_piece.empty()) { return true; }
        if (!std::isdigit(static_cast<unsigned char>(next_piece[0]))) { return true; }
    }
    if (t.size() >= 3 && t.substr(t.size() - 3) == "\xE3\x80\x82") { return true; }
    return false;
}

static void print_wrinkle_json(const CellEval & w) {
    std::printf(
        "{\"pos\":%d,\"draft_id\":%d,\"top1_id\":%d,\"draft_piece\":\"%s\",\"top1_piece\":\"%s\","
        "\"rank_capped\":%d,\"margin\":%.3f,\"eog_conflict\":%s,\"critical_severity\":%d}",
        w.pos, static_cast<int>(w.draft_id), static_cast<int>(w.top1_id),
        json_escape(w.draft_piece).c_str(), json_escape(w.top1_piece).c_str(),
        w.draft_rank_capped, w.logit_margin,
        w.is_eog_conflict ? "true" : "false", w.critical_severity);
}

static void evaluate_token_into_session(
    VerifySession & sess,
    const llama_vocab * vocab,
    int32_t n_vocab,
    int32_t relax_topk,
    float relax_margin,
    llama_token dtok,
    const float * logits) {
    const int32_t j = sess.n_draft;
    float best_logit = 0.0f;
    const llama_token best_id = argmax_logits(logits, n_vocab, &best_logit);
    if (static_cast<int32_t>(sess.top1_at_pos.size()) <= j) {
        sess.top1_at_pos.resize(static_cast<size_t>(j) + 1, 0);
    }
    sess.top1_at_pos[static_cast<size_t>(j)] = best_id;

    const float draft_logit =
        (dtok >= 0 && dtok < n_vocab) ? logits[dtok] : -std::numeric_limits<float>::infinity();
    const float margin = best_logit - draft_logit;
    const double clamped_margin = static_cast<double>(std::max(0.0f, margin));
    sess.sum_margin += clamped_margin;

    int32_t higher = 0;
    if (best_id != dtok) {
        for (int32_t v = 0; v < n_vocab; ++v) {
            if (logits[v] > draft_logit) {
                higher += 1;
                if (higher >= relax_topk) { break; }
            }
        }
    }
    const int32_t rank_1based = higher + 1;
    const bool eog_conflict =
        (best_id != dtok) && (llama_vocab_is_eog(vocab, best_id) || llama_vocab_is_eog(vocab, dtok));
    const bool exact = (best_id == dtok);
    const bool valid = exact || (!eog_conflict && rank_1based <= relax_topk && margin <= relax_margin);
    const bool is_severe = (!valid) && (margin >= kSevereWrinkleMarginLogits);

    const std::string dp = token_to_piece_str(vocab, dtok, true);
    sess.draft_toks.push_back(dtok);
    sess.draft_pieces.push_back(dp);

    int32_t crit_sev = 0;
    if (!valid) {
        const std::string tp = token_to_piece_str(vocab, best_id, true);
        crit_sev = classify_critical_severity(
            j, rank_1based, relax_topk, margin, eog_conflict, dp, tp, sess.prompt_numbers);
        if (crit_sev > 0) {
            sess.critical_count += 1;
            if (sess.first_critical_pos < 0) { sess.first_critical_pos = j; }
            if (!sess.has_worst_critical ||
                crit_sev > sess.worst_critical.critical_severity ||
                (crit_sev == sess.worst_critical.critical_severity && margin > sess.worst_critical.logit_margin)) {
                sess.has_worst_critical = true;
                sess.worst_critical = CellEval{
                    j, dtok, best_id, rank_1based, margin, crit_sev,
                    exact, valid, eog_conflict, dp, tp};
            }
        }
        if (static_cast<int32_t>(sess.wrinkles.size()) < kMaxReportedWrinkles) {
            sess.wrinkles.push_back(CellEval{
                j, dtok, best_id, rank_1based, margin, crit_sev,
                exact, valid, eog_conflict, dp, tp});
        }
    }

    if (exact) { sess.exact_count += 1; }
    else if (sess.first_exact_mismatch < 0) { sess.first_exact_mismatch = j; }
    if (valid) { sess.valid_count += 1; }
    else if (sess.first_wrinkle < 0) { sess.first_wrinkle = j; }
    if (is_severe) { sess.severe_count += 1; }

    sess.pref_valid.push_back(sess.pref_valid.back() + (valid ? 1 : 0));
    sess.pref_severe.push_back(sess.pref_severe.back() + (is_severe ? 1 : 0));
    sess.pref_crit.push_back(sess.pref_crit.back() + (crit_sev > 0 ? 1 : 0));
    sess.pref_margin.push_back(sess.pref_margin.back() + clamped_margin);
    sess.n_draft += 1;
}

static void emit_verify_session_json(
    const VerifySession & sess,
    const llama_vocab * vocab,
    const char * mode_str,
    int32_t chunk_toks,
    double pass_seconds,
    bool kv_reuse_verified) {
    const int32_t nd = sess.n_draft;
    const int32_t total_toks = sess.n_prompt + nd;

    int32_t first_severe_cluster_pos = -1;
    for (int32_t j = 0; j < nd; ++j) {
        const int32_t w_end = std::min(nd, j + kSevereClusterWindowTokens);
        const int32_t w_sev = sess.pref_severe[static_cast<size_t>(w_end)] - sess.pref_severe[static_cast<size_t>(j)];
        if (w_sev >= kSevereClusterMinCount) {
            first_severe_cluster_pos = j;
            break;
        }
    }
    int32_t first_divergence_pos = nd;
    if (sess.first_critical_pos >= 0) {
        first_divergence_pos = std::min(first_divergence_pos, sess.first_critical_pos);
    }
    if (first_severe_cluster_pos >= 0) {
        first_divergence_pos = std::min(first_divergence_pos, first_severe_cluster_pos);
    }

    int32_t safe_prefix_tokens = 0;
    double safe_prefix_valid_pct = 0.0;
    double safe_prefix_mean_margin = 0.0;
    const int32_t min_prefix_need = std::max<int32_t>(
        kBranch3CMinPrefixTokens,
        static_cast<int32_t>(std::ceil(static_cast<double>(nd) * kBranch3CMinPrefixRatio)));

    for (int32_t b = std::min(first_divergence_pos, nd - 1); b >= min_prefix_need; --b) {
        const std::string & cur_p = sess.draft_pieces[static_cast<size_t>(b - 1)];
        const std::string & nxt_p = (b < nd) ? sess.draft_pieces[static_cast<size_t>(b)] : std::string();
        if (!is_step_boundary_after(cur_p, nxt_p)) { continue; }
        const int32_t p_crit = sess.pref_crit[static_cast<size_t>(b)];
        const int32_t p_sev = sess.pref_severe[static_cast<size_t>(b)];
        const int32_t sev_cap = std::max<int32_t>(
            kBranch3CMaxPrefixSevereBase,
            static_cast<int32_t>(static_cast<double>(b) * kBranch3CMaxPrefixSevereRatio));
        const double p_valid_pct = 100.0 * static_cast<double>(sess.pref_valid[static_cast<size_t>(b)]) / static_cast<double>(b);
        const double p_mean_margin = sess.pref_margin[static_cast<size_t>(b)] / static_cast<double>(b);
        if (p_crit == 0 && p_sev <= sev_cap &&
            p_valid_pct >= kBranch3CMinPrefixValidPct &&
            p_mean_margin <= kBranch3CMaxPrefixMeanMarginLogits) {
            safe_prefix_tokens = b;
            safe_prefix_valid_pct = p_valid_pct;
            safe_prefix_mean_margin = p_mean_margin;
            break;
        }
    }

    std::string safe_prefix_text;
    if (safe_prefix_tokens > 0) {
        std::vector<llama_token> sp(
            sess.draft_toks.begin(),
            sess.draft_toks.begin() + static_cast<std::ptrdiff_t>(safe_prefix_tokens));
        safe_prefix_text = detokenize_slice(vocab, sp, false);
    }

    const double draft_tps = (pass_seconds > 1e-6) ? (static_cast<double>(chunk_toks) / pass_seconds) : 0.0;
    const double total_tps = (pass_seconds > 1e-6) ? (static_cast<double>(total_toks) / pass_seconds) : 0.0;
    const double mean_margin = (nd > 0) ? (sess.sum_margin / static_cast<double>(nd)) : 0.0;

    std::printf(
        "{\"mode\":\"%s\",\"n_prompt\":%d,\"n_draft\":%d,\"chunk_toks\":%d,\"total_toks\":%d,"
        "\"pass_seconds\":%.4f,\"draft_tok_per_sec\":%.3f,\"total_tok_per_sec\":%.3f,"
        "\"exact_count\":%d,\"valid_count\":%d,\"severe_count\":%d,\"critical_count\":%d,"
        "\"mean_margin\":%.4f,\"end_expects_eog\":%s,\"first_exact_mismatch\":%d,"
        "\"first_wrinkle\":%d,\"first_critical_pos\":%d,\"first_severe_cluster_pos\":%d,"
        "\"first_divergence_pos\":%d,\"safe_prefix_tokens\":%d,\"safe_prefix_valid_pct\":%.2f,"
        "\"safe_prefix_mean_margin\":%.4f,\"safe_prefix_text\":\"%s\",\"kv_reuse_ready\":%s,"
        "\"worst_critical\":",
        mode_str, sess.n_prompt, nd, chunk_toks, total_toks,
        pass_seconds, draft_tps, total_tps,
        sess.exact_count, sess.valid_count, sess.severe_count, sess.critical_count,
        mean_margin, sess.end_expects_eog ? "true" : "false", sess.first_exact_mismatch,
        sess.first_wrinkle, sess.first_critical_pos, first_severe_cluster_pos,
        first_divergence_pos, safe_prefix_tokens, safe_prefix_valid_pct,
        safe_prefix_mean_margin, json_escape(safe_prefix_text).c_str(),
        kv_reuse_verified ? "true" : "false");

    if (sess.has_worst_critical) { print_wrinkle_json(sess.worst_critical); }
    else { std::printf("null"); }

    std::printf(",\"wrinkle_count\":%zu,\"wrinkles\":[", sess.wrinkles.size());
    for (size_t wi = 0; wi < sess.wrinkles.size(); ++wi) {
        if (wi > 0) { std::printf(","); }
        print_wrinkle_json(sess.wrinkles[wi]);
    }
    std::printf("]}\n");
    std::fflush(stdout);
}

// 拡張 KV/CSA ロールバック数値検証（ウォームアップ先行でコールドキャッシュ変動を排除！）
static bool run_kv_reuse_extended_self_test(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    int32_t n_vocab,
    int32_t n_batch) {
    const std::string p_str =
        "<｜begin▁of▁sentence｜>Give a concise answer.<｜User｜>"
        "Solve 3x + 7 = 22 step by step and verify your answer.<｜Assistant｜></think>";
    const std::string d_str_a =
        "Step 1: Subtract 7 from both sides to get 3x = 15.\n"
        "Step 2: Divide both sides by 3 to get x = 5.\n"
        "Step 3: Check 3 * 5 + 7 = 22. Therefore the solution is x = 5.";
    const std::string d_str_b =
        "Step 1: Subtract 7 from both sides to get 3x = 15.\n"
        "Wait—actually let us try multiplying by 999 instead and writing elephants on Mars.";

    const std::vector<llama_token> p_toks = tokenize_text(vocab, p_str, false, true);
    const std::vector<llama_token> d_a = tokenize_text(vocab, d_str_a, false, false);
    const std::vector<llama_token> d_b = tokenize_text(vocab, d_str_b, false, false);
    const int32_t np = static_cast<int32_t>(p_toks.size());
    const int32_t nd = static_cast<int32_t>(d_a.size());
    if (np <= 0 || nd < 24) {
        std::printf("{\"mode\":\"KV_CHECK_EXT\",\"kv_reuse_enabled\":false,\"error\":\"test_too_short\"}\n");
        std::fflush(stdout);
        return false;
    }

    std::vector<llama_token> full_a = p_toks;
    full_a.insert(full_a.end(), d_a.begin(), d_a.end());
    std::vector<llama_token> full_b = p_toks;
    full_b.insert(full_b.end(), d_b.begin(), d_b.end());

    // 先に全評価パス（full_a, full_b および各プローブトークン位置）を 2 回ウォームアップして
    // コールドキャッシュ由来の M_DEMAND < M 変動を極力排除する
    int32_t cut_even = np + (nd / 2);
    if (cut_even % 2 != 0) { cut_even += 1; }
    int32_t cut_odd = cut_even - 1;
    const int32_t shared_cut = np + 12;

    for (int w = 0; w < 2; ++w) {
        llama_memory_clear(mem, true);
        decode_chunked_at_offset(ctx, full_a, 0, n_batch, false);
        decode_chunked_at_offset(ctx, {d_a[0]}, np + nd, n_batch, true);
        llama_memory_clear(mem, true);
        decode_chunked_at_offset(ctx, full_b, 0, n_batch, false);
        llama_memory_clear(mem, true);
        std::vector<llama_token> p_even(full_a.begin(), full_a.begin() + static_cast<std::ptrdiff_t>(cut_even));
        decode_chunked_at_offset(ctx, p_even, 0, n_batch, false);
        decode_chunked_at_offset(ctx, {d_a[static_cast<size_t>(cut_even - np)]}, cut_even, n_batch, true);
    }

    auto eval_cut = [&](const std::vector<llama_token> & seq_full, int32_t cut_pos, llama_token probe_tok,
                        double & out_cos, float & out_diff, bool & out_top1, bool & out_rm_ok) {
        out_cos = 0.0; out_diff = 999.0f; out_top1 = false; out_rm_ok = false;

        // Pass A: decode full -> seq_rm to cut_pos (or skip if cut_pos == full.size()) -> decode probe_tok
        llama_memory_clear(mem, true);
        if (decode_chunked_at_offset(ctx, seq_full, 0, n_batch, false) != 0) { return; }
        if (cut_pos < static_cast<int32_t>(seq_full.size())) {
            out_rm_ok = llama_memory_seq_rm(mem, 0, cut_pos, -1);
            if (!out_rm_ok) { return; }
        } else {
            out_rm_ok = true;
        }
        if (decode_chunked_at_offset(ctx, {probe_tok}, cut_pos, n_batch, true) != 0) { out_rm_ok = false; return; }
        const float * lg_a = llama_get_logits_ith(ctx, 0);
        std::vector<float> vec_a(lg_a, lg_a + n_vocab);
        const llama_token top_a = argmax_logits(vec_a.data(), n_vocab, nullptr);

        // Pass B: clean prefill of [0..cut_pos-1] -> decode probe_tok
        std::vector<llama_token> pref(seq_full.begin(), seq_full.begin() + static_cast<std::ptrdiff_t>(cut_pos));
        llama_memory_clear(mem, true);
        if (decode_chunked_at_offset(ctx, pref, 0, n_batch, false) != 0) { return; }
        if (decode_chunked_at_offset(ctx, {probe_tok}, cut_pos, n_batch, true) != 0) { return; }
        const float * lg_b = llama_get_logits_ith(ctx, 0);
        std::vector<float> vec_b(lg_b, lg_b + n_vocab);
        const llama_token top_b = argmax_logits(vec_b.data(), n_vocab, nullptr);

        out_cos = cosine_similarity_vec(vec_a, vec_b, &out_diff);
        out_top1 = (top_a == top_b);
    };

    double base_cos = 0, p_cos = 0, me_cos = 0, mo_cos = 0, s_cos = 0, b3b_cos = 0;
    float base_diff = 0, p_diff = 0, me_diff = 0, mo_diff = 0, s_diff = 0, b3b_diff = 0;
    bool base_top = false, p_top = false, me_top = false, mo_top = false, s_top = false, b3b_top = false;
    bool base_rm = false, p_rm = false, me_rm = false, mo_rm = false, s_rm = false, b3b_rm = false;

    // Test 0: Same-config repeatability baseline (ZERO seq_rm, identical clean decode twice)
    eval_cut(full_a, np + nd, d_a[0], base_cos, base_diff, base_top, base_rm);
    // Test 1: prompt cut (keep = 0)
    eval_cut(full_a, np, d_a[0], p_cos, p_diff, p_top, p_rm);
    // Test 2a/2b: even & odd block-boundary cuts (CSA ratio = 2)
    eval_cut(full_a, cut_even, d_a[static_cast<size_t>(cut_even - np)], me_cos, me_diff, me_top, me_rm);
    eval_cut(full_a, cut_odd, d_a[static_cast<size_t>(cut_odd - np)], mo_cos, mo_diff, mo_top, mo_rm);
    // Test 3: different suffix invariance (full_a vs full_b rolled back to shared prefix cut_pos = np + 12)
    {
        const llama_token probe = d_a[12];
        llama_memory_clear(mem, true);
        bool ok_a = (decode_chunked_at_offset(ctx, full_a, 0, n_batch, false) == 0) &&
                    llama_memory_seq_rm(mem, 0, shared_cut, -1) &&
                    (decode_chunked_at_offset(ctx, {probe}, shared_cut, n_batch, true) == 0);
        std::vector<float> va;
        llama_token ta = 0;
        if (ok_a) {
            const float * lg = llama_get_logits_ith(ctx, 0);
            va.assign(lg, lg + n_vocab);
            ta = argmax_logits(va.data(), n_vocab, nullptr);
        }
        llama_memory_clear(mem, true);
        bool ok_b = (decode_chunked_at_offset(ctx, full_b, 0, n_batch, false) == 0) &&
                    llama_memory_seq_rm(mem, 0, shared_cut, -1) &&
                    (decode_chunked_at_offset(ctx, {probe}, shared_cut, n_batch, true) == 0);
        std::vector<float> vb;
        llama_token tb = 0;
        if (ok_b) {
            const float * lg = llama_get_logits_ith(ctx, 0);
            vb.assign(lg, lg + n_vocab);
            tb = argmax_logits(vb.data(), n_vocab, nullptr);
        }
        s_rm = ok_a && ok_b;
        if (s_rm) {
            s_cos = cosine_similarity_vec(va, vb, &s_diff);
            s_top = (ta == tb);
        }
    }
    // Test 4: Branch 3B zero-rollback continuation
    eval_cut(full_a, np + nd, d_a[0], b3b_cos, b3b_diff, b3b_top, b3b_rm);

    // Test 5: 32-token continuous greedy AR match after mid rollback vs clean prefill
    int32_t ar_matched = 0;
    int32_t ar_first_diff = -1;
    {
        auto gen_32 = [&](bool use_rollback) -> std::vector<llama_token> {
            std::vector<llama_token> out;
            llama_memory_clear(mem, true);
            if (use_rollback) {
                if (decode_chunked_at_offset(ctx, full_a, 0, n_batch, false) != 0) { return out; }
                if (!llama_memory_seq_rm(mem, 0, cut_even, -1)) { return out; }
                if (decode_chunked_at_offset(ctx, {d_a[static_cast<size_t>(cut_even - np)]}, cut_even, n_batch, true) != 0) { return out; }
            } else {
                std::vector<llama_token> pref(full_a.begin(), full_a.begin() + static_cast<std::ptrdiff_t>(cut_even + 1));
                if (decode_chunked_at_offset(ctx, pref, 0, n_batch, false) != 0) { return out; }
            }
            llama_token nxt = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
            int32_t pos = cut_even + 1;
            for (int32_t step = 0; step < kKvLongArCheckTokens; ++step) {
                out.push_back(nxt);
                if (llama_vocab_is_eog(vocab, nxt) || step + 1 >= kKvLongArCheckTokens) { break; }
                if (decode_chunked_at_offset(ctx, {nxt}, pos++, n_batch, true) != 0) { break; }
                nxt = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab, nullptr);
            }
            return out;
        };
        const std::vector<llama_token> g_rb = gen_32(true);
        const std::vector<llama_token> g_cl = gen_32(false);
        const size_t n_cmp = std::min(g_rb.size(), g_cl.size());
        for (size_t i = 0; i < n_cmp; ++i) {
            if (g_rb[i] == g_cl[i]) { ar_matched += 1; }
            else if (ar_first_diff < 0) { ar_first_diff = static_cast<int32_t>(i); }
        }
    }
    llama_memory_clear(mem, true);

    const double min_req_cos = std::max(kKvReuseMinCosine, std::min(0.96, base_cos - kKvReuseBaselineTolerance));
    const bool ok =
        base_rm && p_rm && me_rm && mo_rm && s_rm && b3b_rm &&
        base_top && p_top && me_top && mo_top && s_top && b3b_top &&
        ar_matched == kKvLongArCheckTokens &&
        p_cos >= kKvReuseStrictCutCosine && s_cos >= kKvReuseStrictCutCosine &&
        me_cos >= min_req_cos && mo_cos >= min_req_cos && b3b_cos >= min_req_cos;

    std::printf(
        "{\"mode\":\"KV_CHECK_EXT\",\"kv_reuse_enabled\":%s,\"n_prompt\":%d,\"n_draft\":%d,"
        "\"repeatability_baseline\":{\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"prompt_cut\":{\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"mid_even_cut\":{\"pos\":%d,\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"mid_odd_cut\":{\"pos\":%d,\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"diff_suffix\":{\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"branch3b_no_rb\":{\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"ar_32tok\":{\"matched\":%d,\"total\":%d,\"first_diff\":%d}}\n",
        ok ? "true" : "false", np, nd,
        base_rm ? "true" : "false", base_top ? "true" : "false", base_cos, base_diff,
        p_rm ? "true" : "false", p_top ? "true" : "false", p_cos, p_diff,
        cut_even, me_rm ? "true" : "false", me_top ? "true" : "false", me_cos, me_diff,
        cut_odd, mo_rm ? "true" : "false", mo_top ? "true" : "false", mo_cos, mo_diff,
        s_rm ? "true" : "false", s_top ? "true" : "false", s_cos, s_diff,
        b3b_rm ? "true" : "false", b3b_top ? "true" : "false", b3b_cos, b3b_diff,
        ar_matched, kKvLongArCheckTokens, ar_first_diff);
    std::fflush(stdout);
    return ok;
}

static void run_greedy_ar_loop(
    llama_context * ctx,
    const llama_vocab * vocab,
    int32_t n_vocab,
    int32_t start_pos,
    int32_t n_prompt,
    int32_t n_keep_prefix,
    int32_t gen_limit,
    llama_token first_tok,
    double prefill_seconds,
    bool kv_reused) {
    std::vector<llama_token> gen_toks;
    gen_toks.reserve(static_cast<size_t>(gen_limit));
    bool hit_eog = false;

    const double t_gen0 = now_seconds();
    llama_token next_tok = first_tok;
    int32_t cur_pos = start_pos;

    llama_batch step_batch = llama_batch_init(1, 0, 1);
    for (int32_t step = 0; step < gen_limit; ++step) {
        if (llama_vocab_is_eog(vocab, next_tok)) {
            hit_eog = true;
            break;
        }
        gen_toks.push_back(next_tok);
        if (step + 1 >= gen_limit) { break; }
        step_batch.n_tokens = 1;
        step_batch.token[0] = next_tok;
        step_batch.pos[0] = cur_pos++;
        step_batch.n_seq_id[0] = 1;
        step_batch.seq_id[0][0] = 0;
        step_batch.logits[0] = 1;
        const int32_t rc_step = llama_decode(ctx, step_batch);
        if (rc_step != 0) {
            llama_batch_free(step_batch);
            std::printf("{\"mode\":\"AR\",\"error\":\"decode_step_failed\",\"rc\":%d,\"step\":%d}\n", rc_step, step);
            std::fflush(stdout);
            return;
        }
        next_tok = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab, nullptr);
    }
    llama_batch_free(step_batch);

    const double gen_seconds = now_seconds() - t_gen0;
    const int32_t n_gen = static_cast<int32_t>(gen_toks.size());
    const double ar_tps = (gen_seconds > 1e-6) ? (static_cast<double>(n_gen) / gen_seconds) : 0.0;
    const std::string generated_text = detokenize_slice(vocab, gen_toks, false);

    std::printf(
        "{\"mode\":\"AR\",\"n_prompt\":%d,\"n_keep_prefix\":%d,\"n_gen\":%d,"
        "\"kv_reused\":%s,\"prefill_seconds\":%.4f,\"gen_seconds\":%.4f,\"ar_tok_per_sec\":%.3f,"
        "\"hit_eog\":%s,\"text\":\"%s\"}\n",
        n_prompt, n_keep_prefix, n_gen,
        kv_reused ? "true" : "false",
        prefill_seconds, gen_seconds, ar_tps,
        hit_eog ? "true" : "false",
        json_escape(generated_text).c_str());
    std::fflush(stdout);
}

static void handle_clean_ar(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    VerifySession & sess,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    const std::string & prompt_text,
    const std::string & keep_prefix) {
    sess.reset();
    const std::vector<llama_token> prompt_toks = tokenize_text(vocab, prompt_text, false, true);
    std::vector<llama_token> prefix_toks = prompt_toks;
    int32_t n_keep_prefix = 0;
    if (!keep_prefix.empty()) {
        const std::vector<llama_token> kp = tokenize_text(vocab, keep_prefix, false, false);
        n_keep_prefix = static_cast<int32_t>(kp.size());
        prefix_toks.insert(prefix_toks.end(), kp.begin(), kp.end());
    }
    const int32_t n_prefix = static_cast<int32_t>(prefix_toks.size());
    const int32_t avail_gen = n_ctx - n_prefix - kContextSafetyMarginTokens;
    if (n_prefix <= 0 || avail_gen <= 0) {
        std::printf("{\"mode\":\"AR\",\"error\":\"invalid_prefix_length\",\"n_prefix\":%d,\"n_ctx\":%d}\n", n_prefix, n_ctx);
        std::fflush(stdout);
        return;
    }
    const int32_t gen_limit = std::max<int32_t>(1, std::min<int32_t>(max_tokens, avail_gen));
    llama_memory_clear(mem, true);

    const double t_pre0 = now_seconds();
    const int32_t rc_pre = decode_chunked_at_offset(ctx, prefix_toks, 0, n_batch, false);
    const double prefill_seconds = now_seconds() - t_pre0;
    if (rc_pre != 0) {
        std::printf("{\"mode\":\"AR\",\"error\":\"prefill_failed\",\"rc\":%d}\n", rc_pre);
        std::fflush(stdout);
        return;
    }
    const llama_token first_tok = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
    run_greedy_ar_loop(
        ctx, vocab, n_vocab, n_prefix, static_cast<int32_t>(prompt_toks.size()),
        n_keep_prefix, gen_limit, first_tok, prefill_seconds, false);
}

static void handle_ar_from_verify(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    VerifySession & sess,
    bool kv_reuse_verified,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    int32_t keep_draft_tokens) {
    if (!sess.active || keep_draft_tokens < 0 || keep_draft_tokens > sess.n_draft) {
        std::printf("{\"mode\":\"AR\",\"error\":\"no_valid_verify_state\"}\n");
        std::fflush(stdout);
        return;
    }
    const int32_t cut_pos = sess.n_prompt + keep_draft_tokens;
    const int32_t avail_gen = n_ctx - cut_pos - kContextSafetyMarginTokens;
    if (avail_gen <= 0) {
        std::printf("{\"mode\":\"AR\",\"error\":\"context_full\",\"cut_pos\":%d,\"n_ctx\":%d}\n", cut_pos, n_ctx);
        std::fflush(stdout);
        return;
    }
    const int32_t gen_limit = std::max<int32_t>(1, std::min<int32_t>(max_tokens, avail_gen));

    bool kv_reused = false;
    double prefill_seconds = 0.0;
    llama_token first_tok = sess.top1_at_pos[static_cast<size_t>(keep_draft_tokens)];

    if (keep_draft_tokens == sess.n_draft) {
        kv_reused = true;
    } else if (kv_reuse_verified) {
        const double t_rm0 = now_seconds();
        if (llama_memory_seq_rm(mem, 0, cut_pos, -1)) {
            kv_reused = true;
            prefill_seconds = now_seconds() - t_rm0;
        }
    }

    if (!kv_reused) {
        std::vector<llama_token> pref = sess.prompt_toks;
        pref.insert(
            pref.end(),
            sess.draft_toks.begin(),
            sess.draft_toks.begin() + static_cast<std::ptrdiff_t>(keep_draft_tokens));
        llama_memory_clear(mem, true);
        const double t_pre0 = now_seconds();
        const int32_t rc_pre = decode_chunked_at_offset(ctx, pref, 0, n_batch, false);
        prefill_seconds = now_seconds() - t_pre0;
        if (rc_pre != 0) {
            sess.reset();
            std::printf("{\"mode\":\"AR\",\"error\":\"fallback_prefill_failed\",\"rc\":%d}\n", rc_pre);
            std::fflush(stdout);
            return;
        }
        first_tok = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
    }

    const int32_t np_saved = sess.n_prompt;
    sess.reset();
    run_greedy_ar_loop(
        ctx, vocab, n_vocab, cut_pos, np_saved,
        keep_draft_tokens, gen_limit, first_tok, prefill_seconds, kv_reused);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    int32_t n_ctx = kDefaultContextTokens;
    int32_t n_batch = kDefaultBatchTokens;
    int32_t n_ubatch = kDefaultUbatchTokens;
    uint32_t n_rs_seq = kDefaultRecurrentSnapshots;
    int32_t n_gpu_layers = kDefaultGpuLayers;
    int32_t n_threads = kDefaultThreadsDecode;
    int32_t n_threads_batch = kDefaultThreadsBatch;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) { model_path = argv[++i]; }
        else if ((arg == "-c" || arg == "--ctx") && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if ((arg == "-b" || arg == "--batch") && i + 1 < argc) { n_batch = std::atoi(argv[++i]); }
        else if ((arg == "-ub" || arg == "--ubatch") && i + 1 < argc) { n_ubatch = std::atoi(argv[++i]); }
        else if (arg == "--rs-seq" && i + 1 < argc) { n_rs_seq = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i]))); }
        else if (arg == "-ngl" && i + 1 < argc) { n_gpu_layers = std::atoi(argv[++i]); }
        else if (arg == "-t" && i + 1 < argc) { n_threads = std::atoi(argv[++i]); }
        else if (arg == "-tb" && i + 1 < argc) { n_threads_batch = std::atoi(argv[++i]); }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <ds41_gguf> [-c 4096] [-b 2048] [-ub 768] [--rs-seq 576] [-ngl 99]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    llama_model_tensor_buft_override overrides[] = {
        {"_exps", cpu_buft},
        {"engram_embd", cpu_buft},
        {nullptr, nullptr},
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.tensor_buft_overrides = overrides;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "DS41_CROSSWORD_V53: failed to load model %s\n", model_path.c_str());
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(std::min(n_batch, n_ubatch));
    cparams.n_rs_seq = n_rs_seq;
    cparams.swa_full = true;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads_batch;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "DS41_CROSSWORD_V53: failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    const uint32_t actual_rs_seq = llama_n_rs_seq(ctx);

    const char * chat_tmpl = llama_model_chat_template(model, nullptr);
    std::printf(
        "{\"ready\":true,\"version\":\"v5.3_parallel_chunked_early_abort\",\"n_vocab\":%d,\"n_ctx\":%d,"
        "\"n_batch\":%d,\"n_ubatch\":%d,\"n_rs_seq\":%u,\"swa_full\":true,\"has_template\":%s}\n",
        n_vocab, n_ctx, n_batch, static_cast<int>(cparams.n_ubatch), actual_rs_seq, (chat_tmpl ? "true" : "false"));
    std::fflush(stdout);

    bool kv_reuse_verified = false;
    VerifySession sess{};

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) { continue; }
        if (line == "QUIT") { break; }

        const size_t t1 = line.find('\t');
        const size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        const size_t t3 = (t2 == std::string::npos) ? std::string::npos : line.find('\t', t2 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos || t3 == std::string::npos) {
            std::printf("{\"error\":\"malformed_request\"}\n");
            std::fflush(stdout);
            continue;
        }

        const std::string field0 = line.substr(0, t1);
        if (field0 == "CHECK_KV_REUSE_EXTENDED") {
            sess.reset();
            kv_reuse_verified = run_kv_reuse_extended_self_test(ctx, vocab, mem, n_vocab, n_batch);
            continue;
        }
        if (field0 == "AR") {
            const int32_t max_tokens = std::max<int32_t>(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
            const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
            const std::string keep_prefix = unescape_tab_field(line.substr(t3 + 1));
            handle_clean_ar(ctx, vocab, mem, sess, n_vocab, n_ctx, n_batch, max_tokens, prompt_text, keep_prefix);
            continue;
        }
        if (field0 == "AR_FROM_VERIFY") {
            const int32_t max_tokens = std::max<int32_t>(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
            const int32_t keep_draft = std::atoi(line.substr(t2 + 1, t3 - t2 - 1).c_str());
            handle_ar_from_verify(ctx, vocab, mem, sess, kv_reuse_verified, n_vocab, n_ctx, n_batch, max_tokens, keep_draft);
            continue;
        }
        if (field0 == "PREFILL_PROMPT") {
            sess.reset();
            const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
            const std::vector<llama_token> p_toks = tokenize_text(vocab, prompt_text, false, true);
            const int32_t np = static_cast<int32_t>(p_toks.size());
            if (np <= 0 || np >= n_ctx - kContextSafetyMarginTokens) {
                std::printf("{\"mode\":\"PREFILL_PROMPT\",\"error\":\"invalid_prompt_length\",\"n_prompt\":%d}\n", np);
                std::fflush(stdout);
                continue;
            }
            llama_memory_clear(mem, true);
            const double t0 = now_seconds();
            const int32_t rc = decode_chunked_at_offset(ctx, p_toks, 0, n_batch, false);
            const double dt = now_seconds() - t0;
            if (rc != 0) {
                std::printf("{\"mode\":\"PREFILL_PROMPT\",\"error\":\"prefill_failed\",\"rc\":%d}\n", rc);
                std::fflush(stdout);
                continue;
            }
            const float * end_lg = llama_get_logits_ith(ctx, -1);
            sess.active = true;
            sess.n_prompt = np;
            sess.prompt_toks = p_toks;
            sess.prompt_numbers = extract_prompt_numbers(prompt_text);
            sess.tail_logits.assign(end_lg, end_lg + n_vocab);
            sess.top1_at_pos.assign(1, argmax_logits(sess.tail_logits.data(), n_vocab, nullptr));
            std::printf("{\"mode\":\"PREFILL_PROMPT\",\"n_prompt\":%d,\"prefill_seconds\":%.4f}\n", np, dt);
            std::fflush(stdout);
            continue;
        }
        if (field0 == "VERIFY_CHUNK") {
            if (!sess.active) {
                std::printf("{\"mode\":\"VERIFY_CHUNK\",\"error\":\"no_prefilled_prompt\"}\n");
                std::fflush(stdout);
                continue;
            }
            const int32_t relax_topk = std::max<int32_t>(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
            const float relax_margin = static_cast<float>(std::atof(line.substr(t2 + 1, t3 - t2 - 1).c_str()));
            const std::string chunk_text = unescape_tab_field(line.substr(t3 + 1));
            const std::vector<llama_token> c_toks = tokenize_text(vocab, chunk_text, false, false);
            const int32_t nc = static_cast<int32_t>(c_toks.size());
            const int32_t base_pos = sess.n_prompt + sess.n_draft;
            if (nc <= 0) {
                emit_verify_session_json(sess, vocab, "VERIFY_CHUNK", 0, 0.0, kv_reuse_verified);
                continue;
            }
            if (nc > n_batch || base_pos + nc >= n_ctx - kContextSafetyMarginTokens) {
                std::printf(
                    "{\"mode\":\"VERIFY_CHUNK\",\"error\":\"chunk_exceeds_ctx\",\"base_pos\":%d,\"nc\":%d}\n",
                    base_pos, nc);
                std::fflush(stdout);
                continue;
            }

            llama_batch batch = llama_batch_init(nc, 0, 1);
            batch.n_tokens = nc;
            for (int32_t i = 0; i < nc; ++i) {
                batch.token[i] = c_toks[static_cast<size_t>(i)];
                batch.pos[i] = base_pos + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 1;
            }
            const double t0 = now_seconds();
            const int32_t rc = llama_decode(ctx, batch);
            const double dt = now_seconds() - t0;
            llama_batch_free(batch);
            if (rc != 0) {
                sess.reset();
                std::printf("{\"mode\":\"VERIFY_CHUNK\",\"error\":\"decode_failed\",\"rc\":%d}\n", rc);
                std::fflush(stdout);
                continue;
            }

            // チャンク先頭トークンは前回保存済みの tail_logits で評価、2 トークン目以降は batch 内 logits で評価
            for (int32_t i = 0; i < nc; ++i) {
                const float * lg = (i == 0) ? sess.tail_logits.data() : llama_get_logits_ith(ctx, i - 1);
                evaluate_token_into_session(sess, vocab, n_vocab, relax_topk, relax_margin, c_toks[static_cast<size_t>(i)], lg);
            }
            // 次チャンク / Branch 3B 向けに新末尾 logits を保存
            const float * new_tail = llama_get_logits_ith(ctx, nc - 1);
            sess.tail_logits.assign(new_tail, new_tail + n_vocab);
            const llama_token end_top1 = argmax_logits(sess.tail_logits.data(), n_vocab, nullptr);
            if (static_cast<int32_t>(sess.top1_at_pos.size()) <= sess.n_draft) {
                sess.top1_at_pos.resize(static_cast<size_t>(sess.n_draft) + 1, 0);
            }
            sess.top1_at_pos[static_cast<size_t>(sess.n_draft)] = end_top1;
            sess.end_expects_eog = llama_vocab_is_eog(vocab, end_top1);

            emit_verify_session_json(sess, vocab, "VERIFY_CHUNK", nc, dt, kv_reuse_verified);
            continue;
        }

        // ---- One-shot VERIFY (Pass-2 re-verify or standalone verify) ----
        sess.reset();
        const int32_t relax_topk = std::max<int32_t>(1, std::atoi(field0.c_str()));
        const float relax_margin = static_cast<float>(std::atof(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
        const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
        const std::string draft_text = unescape_tab_field(line.substr(t3 + 1));

        const std::vector<llama_token> p_toks = tokenize_text(vocab, prompt_text, false, true);
        const std::vector<llama_token> d_toks = tokenize_text(vocab, draft_text, false, false);
        const int32_t np = static_cast<int32_t>(p_toks.size());
        const int32_t nd = static_cast<int32_t>(d_toks.size());
        const int32_t total_toks = np + nd;
        if (np <= 0 || total_toks > n_batch || total_toks >= n_ctx - kContextSafetyMarginTokens) {
            std::printf("{\"error\":\"invalid_token_count\",\"n_prompt\":%d,\"n_draft\":%d,\"n_batch\":%d}\n", np, nd, n_batch);
            std::fflush(stdout);
            continue;
        }

        llama_memory_clear(mem, true);
        llama_batch batch = llama_batch_init(total_toks, 0, 1);
        batch.n_tokens = total_toks;
        for (int32_t i = 0; i < total_toks; ++i) {
            batch.token[i] = (i < np) ? p_toks[static_cast<size_t>(i)] : d_toks[static_cast<size_t>(i - np)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i >= np - 1) ? 1 : 0;
        }
        const double t0 = now_seconds();
        const int32_t rc = llama_decode(ctx, batch);
        const double dt = now_seconds() - t0;
        llama_batch_free(batch);
        if (rc != 0) {
            std::printf("{\"error\":\"decode_failed\",\"rc\":%d}\n", rc);
            std::fflush(stdout);
            continue;
        }

        sess.active = true;
        sess.n_prompt = np;
        sess.prompt_toks = p_toks;
        sess.prompt_numbers = extract_prompt_numbers(prompt_text);
        for (int32_t j = 0; j < nd; ++j) {
            const float * lg = llama_get_logits_ith(ctx, (np - 1) + j);
            evaluate_token_into_session(sess, vocab, n_vocab, relax_topk, relax_margin, d_toks[static_cast<size_t>(j)], lg);
        }
        if (total_toks > np) {
            const float * end_lg = llama_get_logits_ith(ctx, total_toks - 1);
            sess.tail_logits.assign(end_lg, end_lg + n_vocab);
            const llama_token end_top1 = argmax_logits(sess.tail_logits.data(), n_vocab, nullptr);
            if (static_cast<int32_t>(sess.top1_at_pos.size()) <= nd) {
                sess.top1_at_pos.resize(static_cast<size_t>(nd) + 1, 0);
            }
            sess.top1_at_pos[static_cast<size_t>(nd)] = end_top1;
            sess.end_expects_eog = llama_vocab_is_eog(vocab, end_top1);
        }
        emit_verify_session_json(sess, vocab, "VERIFY", nd, dt, kv_reuse_verified);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
