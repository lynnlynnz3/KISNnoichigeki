// DeepSeek-V4.1-Flash-1017 (552B MoE Backbone / 748.49B incl. Engram)
// KISNnoichigeki v5.2 — 3-Branch Adaptive Crossword + Branch 3C Step-Level Partial AR
//   + Zero-Reprefill KV/CSA Rollback Reuse + Full-Sequence Critical Scanning.
//
// このファイルの責務 (Responsibility):
//   - 単一 DGX Spark (GB10, Swap=0 B) 上で 552B/748.49B モデルを 1 回だけロードし、
//     同一の重みキャッシュ (GCLOCK Arena) と llama_context を使って以下 4 コマンドを提供する:
//     1) CHECK_KV_REUSE (`CHECK_KV_REUSE\t0\t0\t0`):
//        起動時に DSV4 圧縮 KV (SWA + CSA + HCA + LID) の部分ロールバック
//        (llama_memory_seq_rm + cparams.swa_full + cparams.n_rs_seq) が
//        新規プリフィルと数値一致するかを自己検証し、合格時のみゼロ再プリフィルを有効化する。
//     2) 並列検証モード (`<relax_topk>\t<relax_margin>\t<prompt>\t<draft>`):
//        prompt + draft 全位置 (0..n_draft-1) を 1 回の並列 llama_decode で一斉評価し、
//        24 件上限による見落としを排した全位置 critical 走査・冒頭 3 トークンの数字/選択肢/EOG
//        保護・Branch 3C 用のステップ境界安全 prefix 長 (safe_prefix_tokens) を算出する。
//     3) 検証直後 KV 再利用 AR モード (`AR_FROM_VERIFY\t<max_tokens>\t<keep_draft_tokens>\t0`):
//        Branch 3A (keep=0) / Branch 3C (keep=safe_prefix_tokens) / Branch 3B (keep=n_draft)
//        において、直前の VERIFY で構築した KV/CSA 状態を seq_rm で巻き戻して再利用し、
//        追加メモリ 0 B・再プリフィル 0 ms で 552B 直接 greedy AR 生成を行う。
//     4) 純粋 AR モード (`AR\t<max_tokens>\t<prompt>\t<keep_prefix>`):
//        Arm 6 対照実験やフォールバック用の完全クリーン状態からの 552B 直接 greedy AR 生成。
//
// ここでは扱わないこと (Out of Scope):
//   - 小型ドラフタ呼び出しや HTTP API ルーティング（Python プロキシ側が担当）。
//   - GGUF / pack / sketch ファイルの生成・書き換え。
//
// 所有権と同期不変条件 (Ownership & Synchronization Invariants):
//   - main() の単一 stdin ループが llama_context / llama_memory_t / LastVerifyState を排他所有する。
//   - _exps と engram_embd は CPU バッファへ明示配置し、Swap == 0 B を維持する。
//   - KV 再利用は起動時 CHECK_KV_REUSE で top-1 一致かつ cos >= 0.999 を満たした場合のみ発動し、
//     seq_rm 失敗時は必ず llama_memory_clear + chunked prefill へ安全にフォールバックする。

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
#include <string>
#include <vector>

namespace {

// ---- 名前付き定数（単位付き） ----
constexpr int32_t  kDefaultContextTokens = 4096;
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
constexpr double   kKvReuseMinCosine = 0.999;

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
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

static bool has_ascii_digit(const std::string & s) {
    for (unsigned char c : s) {
        if (std::isdigit(c)) {
            return true;
        }
    }
    return false;
}

static bool is_pure_markdown_noise(const std::string & tok) {
    const std::string s = trim_ascii(tok);
    if (s.empty()) {
        return true;
    }
    for (char c : s) {
        if (std::strchr("#*-_>`~:", c) == nullptr) {
            return false;
        }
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
    if (n <= 0) {
        return "";
    }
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
        vocab,
        text.data(),
        static_cast<int32_t>(text.size()),
        toks.data(),
        static_cast<int32_t>(toks.size()),
        add_special,
        parse_special);
    if (n < 0) {
        const int32_t need = -n;
        toks.resize(static_cast<size_t>(need));
        const int32_t n2 = llama_tokenize(
            vocab,
            text.data(),
            static_cast<int32_t>(text.size()),
            toks.data(),
            need,
            add_special,
            parse_special);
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
    if (out_best_logit) {
        *out_best_logit = best_logit;
    }
    return best_id;
}

static double cosine_similarity_vec(const std::vector<float> & a, const std::vector<float> & b, float * out_max_diff) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    float max_diff = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    if (out_max_diff) {
        *out_max_diff = max_diff;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

static int32_t decode_chunked_prefill(
    llama_context * ctx,
    const std::vector<llama_token> & toks,
    int32_t n_batch) {
    const int32_t total = static_cast<int32_t>(toks.size());
    int32_t offset = 0;
    while (offset < total) {
        const int32_t chunk = std::min<int32_t>(n_batch, total - offset);
        llama_batch batch = llama_batch_init(chunk, 0, 1);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = toks[static_cast<size_t>(offset + i)];
            batch.pos[i] = offset + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (offset + i == total - 1) ? 1 : 0;
        }
        const int32_t rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return rc;
        }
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

struct LastVerifyState {
    bool valid = false;
    int32_t n_prompt = 0;
    int32_t n_draft = 0;
    std::vector<llama_token> prompt_toks;
    std::vector<llama_token> draft_toks;
    std::vector<llama_token> top1_at_pos;  // size = n_draft + 1; index b = next token after draft[0..b-1]
};

static int32_t classify_critical_severity(
    int32_t pos,
    int32_t rank_1based,
    int32_t relax_topk,
    float margin,
    bool eog_conflict,
    const std::string & dp,
    const std::string & tp) {
    // 冒頭 3 トークンでも EOG・数字・選択肢文字は絶対に保護（書式ノイズのみ除外）
    if (eog_conflict) {
        return 3;
    }
    const std::string dp_trim = trim_ascii(dp);
    const std::string tp_trim = trim_ascii(tp);
    const bool digit_conflict = has_ascii_digit(dp) && has_ascii_digit(tp) && (dp_trim != tp_trim);
    if (digit_conflict && margin >= kCriticalDigitMarginLogits) {
        return 2;
    }
    const bool mcq_conflict = is_mcq_letter_token(dp) && is_mcq_letter_token(tp) && (dp_trim != tp_trim);
    if (mcq_conflict && margin >= kCriticalMcqMarginLogits) {
        return 2;
    }
    if (is_pure_markdown_noise(dp) && !has_ascii_digit(tp)) {
        return 0;
    }
    if (rank_1based > relax_topk && margin >= kCriticalGeneralMarginLogits) {
        // 冒頭 3 トークンの純粋な言い回し差（例: "Let" vs "To"）は緩め、それ以外は重大乖離とする
        if (pos <= kOpeningStyleGuardPos && margin < kCriticalGeneralMarginLogits + 2.0f) {
            return 0;
        }
        return 1;
    }
    return 0;
}

static bool is_step_boundary_after(const std::string & cur_piece, const std::string & next_piece) {
    if (cur_piece.find('\n') != std::string::npos) {
        return true;
    }
    const std::string t = trim_ascii(cur_piece);
    if (t.empty()) {
        return false;
    }
    const char last = t.back();
    if (last == '!' || last == '?') {
        return true;
    }
    // ピリオドは小数（例: "3.14"）を誤分割しないよう、次トークンが数字始まりでない場合のみ文末とみなす
    if (last == '.') {
        if (next_piece.empty()) {
            return true;
        }
        const unsigned char nxt = static_cast<unsigned char>(next_piece[0]);
        if (!std::isdigit(nxt)) {
            return true;
        }
    }
    if (t.size() >= 3 && t.substr(t.size() - 3) == "\xE3\x80\x82") {  // Japanese period '。'
        return true;
    }
    return false;
}

static void print_wrinkle_json(const CellEval & w) {
    std::printf(
        "{\"pos\":%d,\"draft_id\":%d,\"top1_id\":%d,\"draft_piece\":\"%s\",\"top1_piece\":\"%s\","
        "\"rank_capped\":%d,\"margin\":%.3f,\"eog_conflict\":%s,\"critical_severity\":%d}",
        w.pos,
        static_cast<int>(w.draft_id),
        static_cast<int>(w.top1_id),
        json_escape(w.draft_piece).c_str(),
        json_escape(w.top1_piece).c_str(),
        w.draft_rank_capped,
        w.logit_margin,
        w.is_eog_conflict ? "true" : "false",
        w.critical_severity);
}

// 起動時自己検証: DSV4 ハイブリッド KV (SWA + CSA + HCA + LID) の部分 seq_rm が
// クリーンな再プリフィルと数値一致するかを確認し、合格時のみ KV 再利用を有効化する。
static bool run_kv_reuse_self_test(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    int32_t n_vocab,
    int32_t n_batch) {
    const std::string test_prompt =
        "<｜begin▁of▁sentence｜>Give a concise answer.<｜User｜>"
        "Solve 3x + 7 = 22 step by step and verify your answer.<｜Assistant｜></think>";
    const std::string test_draft =
        "Step 1: Subtract 7 from both sides to get 3x = 15.\n"
        "Step 2: Divide both sides by 3 to get x = 5.\n"
        "Step 3: Check 3 * 5 + 7 = 22. The answer is 5.";

    const std::vector<llama_token> p_toks = tokenize_text(vocab, test_prompt, false, true);
    const std::vector<llama_token> d_toks = tokenize_text(vocab, test_draft, false, false);
    const int32_t np = static_cast<int32_t>(p_toks.size());
    const int32_t nd = static_cast<int32_t>(d_toks.size());
    if (np <= 0 || nd < 16) {
        std::printf("{\"mode\":\"KV_CHECK\",\"kv_reuse_enabled\":false,\"error\":\"test_too_short\"}\n");
        std::fflush(stdout);
        return false;
    }

    auto test_cut = [&](int32_t keep_d, double & out_cos, float & out_max_diff, bool & out_top1, bool & out_rm_ok) {
        out_cos = 0.0;
        out_max_diff = 999.0f;
        out_top1 = false;
        out_rm_ok = false;

        std::vector<llama_token> full = p_toks;
        full.insert(full.end(), d_toks.begin(), d_toks.end());

        // Pass A: decode full (prompt + draft), then seq_rm back to np + keep_d, decode 1 test token
        llama_memory_clear(mem, true);
        if (decode_chunked_prefill(ctx, full, n_batch) != 0) {
            return;
        }
        const int32_t cut_pos = np + keep_d;
        out_rm_ok = llama_memory_seq_rm(mem, 0, cut_pos, -1);
        if (!out_rm_ok) {
            return;
        }
        const llama_token probe_tok = d_toks[static_cast<size_t>(std::min(keep_d, nd - 1))];
        llama_batch b1 = llama_batch_init(1, 0, 1);
        b1.n_tokens = 1;
        b1.token[0] = probe_tok;
        b1.pos[0] = cut_pos;
        b1.n_seq_id[0] = 1;
        b1.seq_id[0][0] = 0;
        b1.logits[0] = 1;
        const int32_t rc1 = llama_decode(ctx, b1);
        llama_batch_free(b1);
        if (rc1 != 0) {
            out_rm_ok = false;
            return;
        }
        const float * lg_a = llama_get_logits_ith(ctx, 0);
        std::vector<float> vec_a(lg_a, lg_a + n_vocab);
        const llama_token top_a = argmax_logits(vec_a.data(), n_vocab, nullptr);

        // Pass B: clean memory clear + exact prefix prefill + same probe token
        std::vector<llama_token> pref = p_toks;
        pref.insert(pref.end(), d_toks.begin(), d_toks.begin() + static_cast<std::ptrdiff_t>(keep_d));
        llama_memory_clear(mem, true);
        if (decode_chunked_prefill(ctx, pref, n_batch) != 0) {
            return;
        }
        llama_batch b2 = llama_batch_init(1, 0, 1);
        b2.n_tokens = 1;
        b2.token[0] = probe_tok;
        b2.pos[0] = cut_pos;
        b2.n_seq_id[0] = 1;
        b2.seq_id[0][0] = 0;
        b2.logits[0] = 1;
        const int32_t rc2 = llama_decode(ctx, b2);
        llama_batch_free(b2);
        if (rc2 != 0) {
            return;
        }
        const float * lg_b = llama_get_logits_ith(ctx, 0);
        std::vector<float> vec_b(lg_b, lg_b + n_vocab);
        const llama_token top_b = argmax_logits(vec_b.data(), n_vocab, nullptr);

        out_cos = cosine_similarity_vec(vec_a, vec_b, &out_max_diff);
        out_top1 = (top_a == top_b);
    };

    double p_cos = 0.0, m_cos = 0.0;
    float p_diff = 0.0f, m_diff = 0.0f;
    bool p_top1 = false, m_top1 = false, p_rm = false, m_rm = false;
    test_cut(0, p_cos, p_diff, p_top1, p_rm);
    test_cut(nd / 2, m_cos, m_diff, m_top1, m_rm);
    llama_memory_clear(mem, true);

    const bool ok = p_rm && m_rm && p_top1 && m_top1 && p_cos >= kKvReuseMinCosine && m_cos >= kKvReuseMinCosine;
    std::printf(
        "{\"mode\":\"KV_CHECK\",\"kv_reuse_enabled\":%s,"
        "\"prompt_cut\":{\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f},"
        "\"mid_cut\":{\"rm_ok\":%s,\"top1_match\":%s,\"cosine\":%.6f,\"max_diff\":%.5f}}\n",
        ok ? "true" : "false",
        p_rm ? "true" : "false", p_top1 ? "true" : "false", p_cos, p_diff,
        m_rm ? "true" : "false", m_top1 ? "true" : "false", m_cos, m_diff);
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
        if (step + 1 >= gen_limit) {
            break;
        }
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
        n_prompt,
        n_keep_prefix,
        n_gen,
        kv_reused ? "true" : "false",
        prefill_seconds,
        gen_seconds,
        ar_tps,
        hit_eog ? "true" : "false",
        json_escape(generated_text).c_str());
    std::fflush(stdout);
}

// Clean-slate AR (Arm 6 pure AR or explicit prompt+prefix AR).
static void handle_clean_ar(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    LastVerifyState & last_verify,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    const std::string & prompt_text,
    const std::string & keep_prefix) {
    last_verify.valid = false;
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
        std::printf(
            "{\"mode\":\"AR\",\"error\":\"invalid_prefix_length\",\"n_prefix\":%d,\"n_ctx\":%d}\n",
            n_prefix, n_ctx);
        std::fflush(stdout);
        return;
    }
    const int32_t gen_limit = std::max<int32_t>(1, std::min<int32_t>(max_tokens, avail_gen));
    llama_memory_clear(mem, true);

    const double t_pre0 = now_seconds();
    const int32_t rc_pre = decode_chunked_prefill(ctx, prefix_toks, n_batch);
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

// Branch 3A / 3B / 3C: Reuse KV/CSA state directly from the immediately preceding VERIFY pass!
static void handle_ar_from_verify(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    LastVerifyState & last_verify,
    bool kv_reuse_verified,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    int32_t keep_draft_tokens) {
    if (!last_verify.valid || keep_draft_tokens < 0 || keep_draft_tokens > last_verify.n_draft) {
        std::printf("{\"mode\":\"AR\",\"error\":\"no_valid_verify_state\"}\n");
        std::fflush(stdout);
        return;
    }
    const int32_t cut_pos = last_verify.n_prompt + keep_draft_tokens;
    const int32_t avail_gen = n_ctx - cut_pos - kContextSafetyMarginTokens;
    if (avail_gen <= 0) {
        std::printf("{\"mode\":\"AR\",\"error\":\"context_full\",\"cut_pos\":%d,\"n_ctx\":%d}\n", cut_pos, n_ctx);
        std::fflush(stdout);
        return;
    }
    const int32_t gen_limit = std::max<int32_t>(1, std::min<int32_t>(max_tokens, avail_gen));

    bool kv_reused = false;
    double prefill_seconds = 0.0;
    llama_token first_tok = last_verify.top1_at_pos[static_cast<size_t>(keep_draft_tokens)];

    if (keep_draft_tokens == last_verify.n_draft) {
        // Branch 3B: full prompt+draft is already in KV cache with zero rollback needed!
        kv_reused = true;
    } else if (kv_reuse_verified) {
        // Branch 3A (keep=0) or Branch 3C (keep=safe_prefix_tokens): O(1) device-side rollback!
        const double t_rm0 = now_seconds();
        if (llama_memory_seq_rm(mem, 0, cut_pos, -1)) {
            kv_reused = true;
            prefill_seconds = now_seconds() - t_rm0;
        }
    }

    if (!kv_reused) {
        std::vector<llama_token> pref = last_verify.prompt_toks;
        pref.insert(
            pref.end(),
            last_verify.draft_toks.begin(),
            last_verify.draft_toks.begin() + static_cast<std::ptrdiff_t>(keep_draft_tokens));
        llama_memory_clear(mem, true);
        const double t_pre0 = now_seconds();
        const int32_t rc_pre = decode_chunked_prefill(ctx, pref, n_batch);
        prefill_seconds = now_seconds() - t_pre0;
        if (rc_pre != 0) {
            last_verify.valid = false;
            std::printf("{\"mode\":\"AR\",\"error\":\"fallback_prefill_failed\",\"rc\":%d}\n", rc_pre);
            std::fflush(stdout);
            return;
        }
        first_tok = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
    }

    last_verify.valid = false;  // Consumed by AR generation
    run_greedy_ar_loop(
        ctx, vocab, n_vocab, cut_pos, last_verify.n_prompt,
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
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "-c" || arg == "--ctx") && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if ((arg == "-b" || arg == "--batch") && i + 1 < argc) {
            n_batch = std::atoi(argv[++i]);
        } else if ((arg == "-ub" || arg == "--ubatch") && i + 1 < argc) {
            n_ubatch = std::atoi(argv[++i]);
        } else if (arg == "--rs-seq" && i + 1 < argc) {
            n_rs_seq = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
        } else if (arg == "-ngl" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "-t" && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        } else if (arg == "-tb" && i + 1 < argc) {
            n_threads_batch = std::atoi(argv[++i]);
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <ds41_gguf> [-c 4096] [-b 2048] [-ub 768] [--rs-seq 576] [-ngl 99]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    // _exps=CPU, engram_embd=CPU を指定し、Swap=0 B 不変条件を厳守する。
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
        std::fprintf(stderr, "DS41_CROSSWORD_V52: failed to load model %s\n", model_path.c_str());
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(std::min(n_batch, n_ubatch));
    cparams.n_rs_seq = n_rs_seq;
    cparams.swa_full = true;  // SWA 層をフル保持し、任意位置への部分ロールバックを可能にする
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads_batch;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "DS41_CROSSWORD_V52: failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    const uint32_t actual_rs_seq = llama_n_rs_seq(ctx);

    const char * chat_tmpl = llama_model_chat_template(model, nullptr);
    std::printf(
        "{\"ready\":true,\"version\":\"v5.2_adaptive_3c_kvreuse\",\"n_vocab\":%d,\"n_ctx\":%d,"
        "\"n_batch\":%d,\"n_ubatch\":%d,\"n_rs_seq\":%u,\"swa_full\":true,\"has_template\":%s}\n",
        n_vocab, n_ctx, n_batch, static_cast<int>(cparams.n_ubatch), actual_rs_seq, (chat_tmpl ? "true" : "false"));
    std::fflush(stdout);

    bool kv_reuse_verified = false;
    LastVerifyState last_verify{};

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        if (line == "QUIT") {
            break;
        }

        const size_t t1 = line.find('\t');
        const size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        const size_t t3 = (t2 == std::string::npos) ? std::string::npos : line.find('\t', t2 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos || t3 == std::string::npos) {
            std::printf("{\"error\":\"malformed_request\"}\n");
            std::fflush(stdout);
            continue;
        }

        const std::string field0 = line.substr(0, t1);
        if (field0 == "CHECK_KV_REUSE") {
            last_verify.valid = false;
            kv_reuse_verified = run_kv_reuse_self_test(ctx, vocab, mem, n_vocab, n_batch);
            continue;
        }
        if (field0 == "AR") {
            const int32_t max_tokens = std::max<int32_t>(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
            const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
            const std::string keep_prefix = unescape_tab_field(line.substr(t3 + 1));
            handle_clean_ar(ctx, vocab, mem, last_verify, n_vocab, n_ctx, n_batch, max_tokens, prompt_text, keep_prefix);
            continue;
        }
        if (field0 == "AR_FROM_VERIFY") {
            const int32_t max_tokens = std::max<int32_t>(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
            const int32_t keep_draft = std::atoi(line.substr(t2 + 1, t3 - t2 - 1).c_str());
            handle_ar_from_verify(
                ctx, vocab, mem, last_verify, kv_reuse_verified,
                n_vocab, n_ctx, n_batch, max_tokens, keep_draft);
            continue;
        }

        // ---- VERIFY pass ----
        last_verify.valid = false;
        const int32_t relax_topk = std::max<int32_t>(1, std::atoi(field0.c_str()));
        const float relax_margin = static_cast<float>(std::atof(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
        const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
        const std::string draft_text = unescape_tab_field(line.substr(t3 + 1));

        const std::vector<llama_token> prompt_toks = tokenize_text(vocab, prompt_text, false, true);
        const std::vector<llama_token> draft_toks = tokenize_text(vocab, draft_text, false, false);
        const int32_t n_prompt = static_cast<int32_t>(prompt_toks.size());
        const int32_t n_draft = static_cast<int32_t>(draft_toks.size());
        const int32_t total_toks = n_prompt + n_draft;

        if (n_prompt <= 0 || total_toks > n_batch || total_toks >= n_ctx) {
            std::printf(
                "{\"error\":\"invalid_token_count\",\"n_prompt\":%d,\"n_draft\":%d,\"n_batch\":%d}\n",
                n_prompt, n_draft, n_batch);
            std::fflush(stdout);
            continue;
        }

        llama_memory_clear(mem, true);

        llama_batch batch = llama_batch_init(total_toks, 0, 1);
        batch.n_tokens = total_toks;
        for (int32_t i = 0; i < total_toks; ++i) {
            batch.token[i] = (i < n_prompt) ? prompt_toks[static_cast<size_t>(i)]
                                            : draft_toks[static_cast<size_t>(i - n_prompt)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i >= n_prompt - 1) ? 1 : 0;
        }

        const double t_dec0 = now_seconds();
        const int32_t rc = llama_decode(ctx, batch);
        const double pass_seconds = now_seconds() - t_dec0;
        llama_batch_free(batch);

        if (rc != 0) {
            std::printf("{\"error\":\"decode_failed\",\"rc\":%d}\n", rc);
            std::fflush(stdout);
            continue;
        }

        // 全トークン (0..n_draft-1) を欠落なく走査し、累積統計・critical・ステップ境界を算出する
        int32_t exact_count = 0;
        int32_t valid_count = 0;
        int32_t severe_count = 0;
        int32_t critical_count = 0;
        int32_t first_exact_mismatch = -1;
        int32_t first_wrinkle = -1;
        int32_t first_critical_pos = -1;
        double sum_margin = 0.0;

        bool has_worst_critical = false;
        CellEval worst_critical{};
        std::vector<CellEval> wrinkles;

        std::vector<int32_t> pref_valid(static_cast<size_t>(n_draft) + 1, 0);
        std::vector<int32_t> pref_severe(static_cast<size_t>(n_draft) + 1, 0);
        std::vector<int32_t> pref_crit(static_cast<size_t>(n_draft) + 1, 0);
        std::vector<double>  pref_margin(static_cast<size_t>(n_draft) + 1, 0.0);
        std::vector<std::string> draft_pieces(static_cast<size_t>(n_draft));
        std::vector<llama_token> top1_at_pos(static_cast<size_t>(n_draft) + 1, 0);

        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t logit_idx = (n_prompt - 1) + j;
            const float * logits = llama_get_logits_ith(ctx, logit_idx);
            const llama_token dtok = draft_toks[static_cast<size_t>(j)];

            float best_logit = 0.0f;
            const llama_token best_id = argmax_logits(logits, n_vocab, &best_logit);
            top1_at_pos[static_cast<size_t>(j)] = best_id;

            const float draft_logit =
                (dtok >= 0 && dtok < n_vocab) ? logits[dtok] : -std::numeric_limits<float>::infinity();
            const float margin = best_logit - draft_logit;
            const double clamped_margin = static_cast<double>(std::max(0.0f, margin));
            sum_margin += clamped_margin;

            int32_t higher = 0;
            if (best_id != dtok) {
                for (int32_t v = 0; v < n_vocab; ++v) {
                    if (logits[v] > draft_logit) {
                        higher += 1;
                        if (higher >= relax_topk) {
                            break;
                        }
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
            draft_pieces[static_cast<size_t>(j)] = dp;

            int32_t crit_sev = 0;
            if (!valid) {
                const std::string tp = token_to_piece_str(vocab, best_id, true);
                crit_sev = classify_critical_severity(j, rank_1based, relax_topk, margin, eog_conflict, dp, tp);
                if (crit_sev > 0) {
                    critical_count += 1;
                    if (first_critical_pos < 0) {
                        first_critical_pos = j;
                    }
                    if (!has_worst_critical ||
                        crit_sev > worst_critical.critical_severity ||
                        (crit_sev == worst_critical.critical_severity && margin > worst_critical.logit_margin)) {
                        has_worst_critical = true;
                        worst_critical = CellEval{
                            j, dtok, best_id, rank_1based, margin, crit_sev,
                            exact, valid, eog_conflict, dp, tp};
                    }
                }
                if (static_cast<int32_t>(wrinkles.size()) < kMaxReportedWrinkles) {
                    wrinkles.push_back(CellEval{
                        j, dtok, best_id, rank_1based, margin, crit_sev,
                        exact, valid, eog_conflict, dp, tp});
                }
            }

            if (exact) {
                exact_count += 1;
            } else if (first_exact_mismatch < 0) {
                first_exact_mismatch = j;
            }
            if (valid) {
                valid_count += 1;
            } else if (first_wrinkle < 0) {
                first_wrinkle = j;
            }
            if (is_severe) {
                severe_count += 1;
            }

            pref_valid[static_cast<size_t>(j + 1)] = pref_valid[static_cast<size_t>(j)] + (valid ? 1 : 0);
            pref_severe[static_cast<size_t>(j + 1)] = pref_severe[static_cast<size_t>(j)] + (is_severe ? 1 : 0);
            pref_crit[static_cast<size_t>(j + 1)] = pref_crit[static_cast<size_t>(j)] + (crit_sev > 0 ? 1 : 0);
            pref_margin[static_cast<size_t>(j + 1)] = pref_margin[static_cast<size_t>(j)] + clamped_margin;
        }

        // 末尾トークンの次 (pos = n_prompt + n_draft) の top-1 を保存（Branch 3B 用）
        bool end_expects_eog = false;
        if (total_toks > n_prompt) {
            const float * end_logits = llama_get_logits_ith(ctx, total_toks - 1);
            const llama_token end_top1 = argmax_logits(end_logits, n_vocab, nullptr);
            top1_at_pos[static_cast<size_t>(n_draft)] = end_top1;
            end_expects_eog = llama_vocab_is_eog(vocab, end_top1);
        }

        // ---- Branch 3C: ステップ/文境界での安全な部分 prefix 長 (safe_prefix_tokens) を算出 ----
        int32_t first_severe_cluster_pos = -1;
        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t w_end = std::min(n_draft, j + kSevereClusterWindowTokens);
            const int32_t w_sev = pref_severe[static_cast<size_t>(w_end)] - pref_severe[static_cast<size_t>(j)];
            if (w_sev >= kSevereClusterMinCount) {
                first_severe_cluster_pos = j;
                break;
            }
        }
        int32_t first_divergence_pos = n_draft;
        if (first_critical_pos >= 0) {
            first_divergence_pos = std::min(first_divergence_pos, first_critical_pos);
        }
        if (first_severe_cluster_pos >= 0) {
            first_divergence_pos = std::min(first_divergence_pos, first_severe_cluster_pos);
        }

        int32_t safe_prefix_tokens = 0;
        double safe_prefix_valid_pct = 0.0;
        double safe_prefix_mean_margin = 0.0;
        const int32_t min_prefix_need = std::max<int32_t>(
            kBranch3CMinPrefixTokens,
            static_cast<int32_t>(std::ceil(static_cast<double>(n_draft) * kBranch3CMinPrefixRatio)));

        // first_divergence_pos 手前までの最大ステップ境界を探索
        for (int32_t b = std::min(first_divergence_pos, n_draft - 1); b >= min_prefix_need; --b) {
            const std::string & cur_p = draft_pieces[static_cast<size_t>(b - 1)];
            const std::string & nxt_p = (b < n_draft) ? draft_pieces[static_cast<size_t>(b)] : std::string();
            if (!is_step_boundary_after(cur_p, nxt_p)) {
                continue;
            }
            const int32_t p_crit = pref_crit[static_cast<size_t>(b)];
            const int32_t p_sev = pref_severe[static_cast<size_t>(b)];
            const int32_t sev_cap = std::max<int32_t>(
                kBranch3CMaxPrefixSevereBase,
                static_cast<int32_t>(static_cast<double>(b) * kBranch3CMaxPrefixSevereRatio));
            const double p_valid_pct = 100.0 * static_cast<double>(pref_valid[static_cast<size_t>(b)]) / static_cast<double>(b);
            const double p_mean_margin = pref_margin[static_cast<size_t>(b)] / static_cast<double>(b);
            if (p_crit == 0 &&
                p_sev <= sev_cap &&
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
                draft_toks.begin(),
                draft_toks.begin() + static_cast<std::ptrdiff_t>(safe_prefix_tokens));
            safe_prefix_text = detokenize_slice(vocab, sp, false);
        }

        // 直後の AR_FROM_VERIFY 向けに検証済み状態を保持
        last_verify.valid = true;
        last_verify.n_prompt = n_prompt;
        last_verify.n_draft = n_draft;
        last_verify.prompt_toks = prompt_toks;
        last_verify.draft_toks = draft_toks;
        last_verify.top1_at_pos = std::move(top1_at_pos);

        const double draft_tps = (pass_seconds > 1e-6) ? (static_cast<double>(n_draft) / pass_seconds) : 0.0;
        const double total_tps = (pass_seconds > 1e-6) ? (static_cast<double>(total_toks) / pass_seconds) : 0.0;
        const double mean_margin = (n_draft > 0) ? (sum_margin / static_cast<double>(n_draft)) : 0.0;

        std::printf(
            "{\"mode\":\"VERIFY\",\"n_prompt\":%d,\"n_draft\":%d,\"total_toks\":%d,\"pass_seconds\":%.4f,"
            "\"draft_tok_per_sec\":%.3f,\"total_tok_per_sec\":%.3f,"
            "\"exact_count\":%d,\"valid_count\":%d,\"severe_count\":%d,\"critical_count\":%d,"
            "\"mean_margin\":%.4f,\"end_expects_eog\":%s,\"first_exact_mismatch\":%d,"
            "\"first_wrinkle\":%d,\"first_critical_pos\":%d,\"first_severe_cluster_pos\":%d,"
            "\"first_divergence_pos\":%d,\"safe_prefix_tokens\":%d,\"safe_prefix_valid_pct\":%.2f,"
            "\"safe_prefix_mean_margin\":%.4f,\"safe_prefix_text\":\"%s\",\"kv_reuse_ready\":%s,"
            "\"worst_critical\":",
            n_prompt, n_draft, total_toks, pass_seconds,
            draft_tps, total_tps,
            exact_count, valid_count, severe_count, critical_count,
            mean_margin, end_expects_eog ? "true" : "false", first_exact_mismatch,
            first_wrinkle, first_critical_pos, first_severe_cluster_pos,
            first_divergence_pos, safe_prefix_tokens, safe_prefix_valid_pct,
            safe_prefix_mean_margin, json_escape(safe_prefix_text).c_str(),
            kv_reuse_verified ? "true" : "false");

        if (has_worst_critical) {
            print_wrinkle_json(worst_critical);
        } else {
            std::printf("null");
        }
        std::printf(",\"wrinkle_count\":%zu,\"wrinkles\":[", wrinkles.size());
        for (size_t wi = 0; wi < wrinkles.size(); ++wi) {
            if (wi > 0) {
                std::printf(",");
            }
            print_wrinkle_json(wrinkles[wi]);
        }
        std::printf("]}\n");
        std::fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
