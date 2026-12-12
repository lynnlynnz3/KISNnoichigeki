// ============================================================================
// KISNnoichigeki V6 — Universal Single-Process Lossless Self-Crossword Engine
// ============================================================================
// 責務 (Responsibility):
//   - DeepSeek-V4.1 (552B) / LingSante-3.1-flash (560B) などの巨大 MoE モデルに対し、
//     単一プロセス（同一 Spine + H64-VQ 2-bit LRU 自己ドラフター + Exact-MXFP4 検証器）で
//     以下の 2 モードを実行する:
//       1) AR <max_tokens> <residual_m> <prompt>
//            residual_m = 0  : 純 H64-VQ 自己ドラフター単体
//            residual_m = -1 : 100% Exact MXFP4 (無劣化ベースライン)
//       2) SELF_CROSSWORD <max_tokens> <chunk_k>:<residual_m>:<relax_topk>:<relax_margin> <prompt>
//            例) 16:-1:1:0.0 -> K=16 自己ドラフト + Exact-weight (MXFP4) 厳密 Top-1 (Strict greedy) 検証
//                ※ Bit-exact decoding（逐次 AR との全トークン一致）は別概念であり、
//                   FP32 scalar exact (LLAMA_UNIT_GPU_TC_EXACT=0) でもバッチ vs T=1 の浮動小数点順序差で
//                   僅差タイが分岐し得る。SM_121a FP4×FP8 TC (TC=1, cos=0.9991) は Near-Exact モード。
//            例) 32:256:1:0.0 -> K=32 自己ドラフト + 上位 256 ニューロン Exact MXFP4 残差 (Hybrid M=256)
//       3) CHECK_KV_ROLLBACK <n_adv> <verifier_residual_m> <prompt>
//            低精度ドラフト (residual_m=0) で n_adv 歩進めた KV 状態を巻き戻し、
//            verifier_residual_m で同一 T=1 経路を再評価して KV 汚染が無いことを自己検証する。
//   - AGENTS.md 規約に従い、全ラウンドの完全デコード全文・経過秒・トークン ID 列・
//     EOG 境界・採択率を省略せず JSON 出力する。
//
// ここでは扱わないこと (Out of Scope):
//   - H64-VQ オフライン変換や HTTP API サーバ層。
// ============================================================================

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

extern "C" void kisn_h64vq_set_residual_m(int m);
extern "C" int kisn_h64vq_get_n_ff(void);
extern "C" int kisn_h64vq_get_effective_residual_m(void);
extern "C" uint64_t kisn_h64vq_get_exact_dispatch_count(void);

namespace {

constexpr int32_t kDefaultCtxTokens = 65536;  // ローカル LLM 超長文推論・バッチ処理向け既定 64K コンテキスト（MLA/GDN 圧縮 KV で ~1.5-2.8 GiB）
constexpr int32_t kDefaultBatchTokens = 512;
constexpr int32_t kDefaultUbatchTokens = 256;
constexpr uint32_t kDefaultRsSeq = 128;
constexpr int32_t kDefaultGpuLayers = 99;
constexpr int32_t kDefaultThreadsDecode = 2;
constexpr int32_t kDefaultThreadsBatch = 8;
constexpr size_t  kPieceBufBytes = 256;
constexpr double  kKvRollbackMinLogitCos = 0.9999;   // 同一 T=1 経路の KV ロールバック前後ロジット余弦類似度下限（厳密ベースライン時）
constexpr double  kKvRollbackNoiseMargin = 0.002;    // 非決定的ベースライン (base_cos < 0.9999) 時にのみ適用する許容マージン
constexpr double  kKvRollbackFloorCos    = 0.98;     // 非決定的ベースライン時の最低下限（健全性フロア）

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string& src) {
    std::string out;
    out.reserve(src.size() + 16);
    for (unsigned char c : src) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string unescape_tab(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\\' && i + 1 < in.size()) {
            char nxt = in[++i];
            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 'r') out.push_back('\r');
            else if (nxt == 't') out.push_back('\t');
            else if (nxt == '\\') out.push_back('\\');
            else out.push_back(nxt);
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
}

static std::vector<llama_token> tokenize_str(const llama_vocab* vocab, const std::string& text) {
    int32_t n = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, false, true);
    if (n <= 0) return {};
    std::vector<llama_token> toks(static_cast<size_t>(n));
    int32_t got = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), n, false, true);
    if (got < 0) return {};
    toks.resize(static_cast<size_t>(got));
    return toks;
}

static std::string piece_of(const llama_vocab* vocab, llama_token tok) {
    char buf[kPieceBufBytes];
    int32_t n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
    if (n <= 0) return "";
    return std::string(buf, static_cast<size_t>(n));
}

static std::string decode_tokens(const llama_vocab* vocab, const std::vector<llama_token>& toks) {
    std::string s;
    for (llama_token t : toks) s += piece_of(vocab, t);
    return s;
}

static bool is_critical_piece(const std::string& p) {
    for (unsigned char c : p) {
        if (std::isdigit(c)) return true;
    }
    std::string trimmed;
    for (unsigned char c : p) if (!std::isspace(c)) trimmed.push_back(static_cast<char>(c));
    if (trimmed.size() == 1 && (trimmed[0] == 'A' || trimmed[0] == 'B' || trimmed[0] == 'C' || trimmed[0] == 'D')) {
        return true;
    }
    return false;
}

static llama_token argmax_logits(const float* logits, int32_t n_vocab, float* out_max) {
    llama_token best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    if (out_max) *out_max = best_v;
    return best;
}

static bool token_passes_verify(
    const llama_vocab* vocab,
    const float* logits,
    int32_t n_vocab,
    llama_token draft_tok,
    int32_t relax_topk,
    float relax_margin,
    llama_token& out_vtok,
    float& out_margin) {
    float max_v = 0.0f;
    out_vtok = argmax_logits(logits, n_vocab, &max_v);
    const float draft_v = logits[draft_tok];
    out_margin = max_v - draft_v;
    if (draft_tok == out_vtok) return true;
    if (relax_margin <= 0.0f || relax_topk <= 1) return false;
    if (llama_vocab_is_eog(vocab, draft_tok) || llama_vocab_is_eog(vocab, out_vtok)) return false;
    if (is_critical_piece(piece_of(vocab, draft_tok)) || is_critical_piece(piece_of(vocab, out_vtok))) return false;
    if (out_margin > relax_margin) return false;
    int32_t rank = 1;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > draft_v) {
            if (++rank > relax_topk) return false;
        }
    }
    return true;
}

static int32_t decode_chunked(
    llama_context* ctx,
    const std::vector<llama_token>& toks,
    int32_t start_pos,
    int32_t n_batch,
    bool all_logits) {
    const int32_t n = static_cast<int32_t>(toks.size());
    llama_batch batch = llama_batch_init(std::min(n_batch, std::max(1, n)), 0, 1);
    int32_t off = 0;
    int32_t rc = 0;
    while (off < n) {
        const int32_t cur = std::min(n_batch, n - off);
        batch.n_tokens = cur;
        for (int32_t i = 0; i < cur; ++i) {
            batch.token[i] = toks[static_cast<size_t>(off + i)];
            batch.pos[i] = start_pos + off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (all_logits || (off + i == n - 1)) ? 1 : 0;
        }
        rc = llama_decode(ctx, batch);
        if (rc != 0) break;
        off += cur;
    }
    llama_batch_free(batch);
    return rc;
}

static void handle_ar(
    llama_context* ctx,
    const llama_vocab* vocab,
    llama_memory_t mem,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    int32_t residual_m,
    const std::string& prompt) {
    const std::vector<llama_token> p_toks = tokenize_str(vocab, prompt);
    const int32_t np = static_cast<int32_t>(p_toks.size());
    if (np <= 0 || np + 2 >= n_ctx) {
        std::printf("{\"mode\":\"AR\",\"error\":\"prompt_exceeds_ctx\",\"n_prompt\":%d,\"n_ctx\":%d}\n", np, n_ctx);
        std::fflush(stdout);
        return;
    }
    llama_memory_clear(mem, true);
    kisn_h64vq_set_residual_m(residual_m);
    const uint64_t exact_before = kisn_h64vq_get_exact_dispatch_count();
    const double t0 = now_s();
    if (decode_chunked(ctx, p_toks, 0, n_batch, false) != 0) {
        std::printf("{\"mode\":\"AR\",\"error\":\"prefill_failed\"}\n");
        std::fflush(stdout);
        return;
    }
    const double pre_s = now_s() - t0;
    const int32_t eff_m_after_prefill = kisn_h64vq_get_effective_residual_m();

    std::vector<llama_token> gen;
    gen.reserve(static_cast<size_t>(max_tokens));
    llama_token cur = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
    bool hit_eog = false;
    llama_batch b1 = llama_batch_init(1, 0, 1);
    const double tg0 = now_s();
    for (int32_t step = 0; step < max_tokens && (np + step + 1) < n_ctx; ++step) {
        if (llama_vocab_is_eog(vocab, cur)) {
            hit_eog = true;
            break;
        }
        gen.push_back(cur);
        if (step + 1 >= max_tokens) break;
        b1.n_tokens = 1;
        b1.token[0] = cur;
        b1.pos[0] = np + step;
        b1.n_seq_id[0] = 1;
        b1.seq_id[0][0] = 0;
        b1.logits[0] = 1;
        if (llama_decode(ctx, b1) != 0) break;
        cur = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab, nullptr);
    }
    const double gen_s = std::max(1e-6, now_s() - tg0);
    llama_batch_free(b1);

    const uint64_t exact_dispatches = kisn_h64vq_get_exact_dispatch_count() - exact_before;
    const int32_t eff_m_final = kisn_h64vq_get_effective_residual_m();
    const std::string text = decode_tokens(vocab, gen);
    std::printf(
        "{\"mode\":\"AR\",\"residual_m\":%d,\"effective_residual_m\":%d,\"effective_m_after_prefill\":%d,"
        "\"exact_kernel_dispatches\":%llu,\"n_ff\":%d,\"n_prompt\":%d,\"n_gen\":%zu,\"hit_eog\":%s,"
        "\"prefill_seconds\":%.4f,\"gen_seconds\":%.4f,\"ar_tok_per_sec\":%.3f,\"text\":\"%s\",\"token_ids\":[",
        residual_m, eff_m_final, eff_m_after_prefill, static_cast<unsigned long long>(exact_dispatches),
        kisn_h64vq_get_n_ff(), np, gen.size(), hit_eog ? "true" : "false",
        pre_s, gen_s, static_cast<double>(gen.size()) / gen_s, json_escape(text).c_str());
    for (size_t i = 0; i < gen.size(); ++i) {
        if (i > 0) std::printf(",");
        std::printf("%d", static_cast<int>(gen[i]));
    }
    std::printf("]}\n");
    std::fflush(stdout);
}

static void handle_self_crossword(
    llama_context* ctx,
    const llama_vocab* vocab,
    llama_memory_t mem,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    int32_t chunk_k,
    int32_t residual_m,
    int32_t relax_topk,
    float relax_margin,
    const std::string& prompt) {
    const std::vector<llama_token> p_toks = tokenize_str(vocab, prompt);
    const int32_t np = static_cast<int32_t>(p_toks.size());
    if (np <= 0 || np + 4 >= n_ctx) {
        std::printf("{\"mode\":\"SELF_CROSSWORD\",\"error\":\"prompt_exceeds_ctx\",\"n_prompt\":%d,\"n_ctx\":%d}\n", np, n_ctx);
        std::fflush(stdout);
        return;
    }
    llama_memory_clear(mem, true);

    const double t_all0 = now_s();
    // Exact Verifier でプロンプトを Prefill（無劣化 KV 初期状態を確定）
    kisn_h64vq_set_residual_m(residual_m);
    const uint64_t exact_before = kisn_h64vq_get_exact_dispatch_count();
    if (decode_chunked(ctx, p_toks, 0, n_batch, false) != 0) {
        std::printf("{\"mode\":\"SELF_CROSSWORD\",\"error\":\"prefill_failed\"}\n");
        std::fflush(stdout);
        return;
    }
    const int32_t eff_m_after_prefill = kisn_h64vq_get_effective_residual_m();
    const double pre_s = now_s() - t_all0;

    std::vector<llama_token> committed;
    committed.reserve(static_cast<size_t>(max_tokens));
    llama_token next_verified = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
    bool hit_eog = false;

    double total_draft_s = 0.0;
    double total_verify_s = 0.0;
    int32_t total_drafted = 0;
    int32_t total_accepted = 0;
    int32_t total_exact_top1 = 0;
    int32_t rounds = 0;

    struct RoundLog {
        int32_t round_id;
        int32_t drafted;
        int32_t accepted;
        int32_t exact_top1;
        double draft_s;
        double verify_s;
        double elapsed_s;
        bool hit_eog;
        std::string full_text;
        std::vector<llama_token> tok_ids;
    };
    std::vector<RoundLog> rlogs;

    llama_batch b1 = llama_batch_init(1, 0, 1);
    llama_batch bv = llama_batch_init(std::max(chunk_k + 1, 16), 0, 1);

    while (static_cast<int32_t>(committed.size()) < max_tokens &&
           (np + static_cast<int32_t>(committed.size()) + 2) < n_ctx) {
        if (llama_vocab_is_eog(vocab, next_verified)) {
            hit_eog = true;
            break;
        }
        ++rounds;
        const int32_t base_pos = np + static_cast<int32_t>(committed.size());
        committed.push_back(next_verified);
        if (static_cast<int32_t>(committed.size()) >= max_tokens) break;

        // STEP A: ゼロ SSD H64-VQ 自己ドラフト K トークン
        // [2026-12-12 監査注記 / DSV4 制約]:
        //   DeepSeek-V4.1 の `llama_kv_cache_dsv4` (`dsv4_build_comp_plan`) は、
        //   圧縮状態 (`csa_state` / `hca_state` / `lid_state`) のスナップショットを
        //   「直前 1 回の `llama_decode` バッチ内 (`n_seq_tokens`)」に対してのみ保持する。
        //   そのため `max_k > 1` を `T=1` の逐次呼び出しで進めた直後に `llama_memory_seq_rm` のみで
        //   ロールバックすると、`kv_raw` は戻るが圧縮状態リングバッファが 1 トークン前の状態のままで
        //   残存する（ブロック完成位置 `(pos+1) % ratio == 0` で露出）。
        //   ※ V6.5.1 の `llama-server` + 外部/DSpark ドラフター（1 バッチ `T=K+1` 検証→ロールバック）
        //      はこの制約の影響を受けない。本ハーネスの逐次 T=1 自己ドラフトを DSV4 圧縮層で厳密復元する
        //      には `llama_state_seq_get_data` / `set_data` による明示チェックポイント復元が必要。
        kisn_h64vq_set_residual_m(0);
        const int32_t rem_budget = std::min(chunk_k, max_tokens - static_cast<int32_t>(committed.size()));
        const int32_t max_k = std::min(rem_budget, n_ctx - base_pos - 3);
        if (max_k <= 0) break;

        const double td0 = now_s();
        std::vector<llama_token> draft_toks;
        draft_toks.reserve(static_cast<size_t>(max_k));
        llama_token d_in = next_verified;
        int32_t d_pos = base_pos;
        bool draft_hit_eog = false;
        for (int32_t j = 0; j < max_k; ++j) {
            b1.n_tokens = 1;
            b1.token[0] = d_in;
            b1.pos[0] = d_pos;
            b1.n_seq_id[0] = 1;
            b1.seq_id[0][0] = 0;
            b1.logits[0] = 1;
            if (llama_decode(ctx, b1) != 0) break;
            llama_token dt = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab, nullptr);
            if (llama_vocab_is_eog(vocab, dt)) {
                draft_hit_eog = true;
                draft_toks.push_back(dt);
                break;
            }
            draft_toks.push_back(dt);
            d_in = dt;
            ++d_pos;
        }
        const double draft_s = now_s() - td0;
        total_draft_s += draft_s;
        const int32_t k_got = static_cast<int32_t>(draft_toks.size());
        total_drafted += k_got;

        // STEP B: ドラフト KV を base_pos へ即時ロールバック（fail-closed: 失敗時は即座に中断）
        if (!llama_memory_seq_rm(mem, 0, base_pos, -1)) {
            llama_batch_free(b1);
            llama_batch_free(bv);
            std::printf("{\"mode\":\"SELF_CROSSWORD\",\"error\":\"kv_rollback_draft_failed\",\"base_pos\":%d}\n", base_pos);
            std::fflush(stdout);
            return;
        }

        // STEP C: 全 (1 + k_got) トークンを 1 回のバッチ並列検証 (Exact-MXFP4 / Residual)
        const int32_t v_len = 1 + (draft_hit_eog ? (k_got - 1) : k_got);
        kisn_h64vq_set_residual_m(residual_m);
        const double tv0 = now_s();
        bv.n_tokens = v_len;
        bv.token[0] = next_verified;
        bv.pos[0] = base_pos;
        bv.n_seq_id[0] = 1;
        bv.seq_id[0][0] = 0;
        bv.logits[0] = 1;
        for (int32_t j = 0; j < v_len - 1; ++j) {
            bv.token[j + 1] = draft_toks[static_cast<size_t>(j)];
            bv.pos[j + 1] = base_pos + 1 + j;
            bv.n_seq_id[j + 1] = 1;
            bv.seq_id[j + 1][0] = 0;
            bv.logits[j + 1] = 1;
        }
        if (llama_decode(ctx, bv) != 0) {
            llama_batch_free(b1);
            llama_batch_free(bv);
            std::printf("{\"mode\":\"SELF_CROSSWORD\",\"error\":\"verify_decode_failed\",\"base_pos\":%d}\n", base_pos);
            std::fflush(stdout);
            return;
        }
        const double verify_s = now_s() - tv0;
        total_verify_s += verify_s;

        // STEP D: 最長検証合格接頭辞を採択 + 分岐点に Exact Verifier の厳密トークンを確定
        int32_t acc = 0;
        int32_t exact_t1 = 0;
        llama_token corr_tok = 0;
        bool diverged = false;
        for (int32_t j = 0; j < k_got; ++j) {
            const float* lg = llama_get_logits_ith(ctx, j);
            llama_token vtok = 0;
            float margin = 0.0f;
            bool pass = token_passes_verify(vocab, lg, n_vocab, draft_toks[static_cast<size_t>(j)],
                                            relax_topk, relax_margin, vtok, margin);
            if (draft_toks[static_cast<size_t>(j)] == vtok) ++exact_t1;
            if (pass) {
                if (llama_vocab_is_eog(vocab, draft_toks[static_cast<size_t>(j)])) {
                    hit_eog = true;
                    corr_tok = draft_toks[static_cast<size_t>(j)];
                    diverged = true;
                    break;
                }
                committed.push_back(draft_toks[static_cast<size_t>(j)]);
                ++acc;
            } else {
                corr_tok = vtok;
                diverged = true;
                break;
            }
        }
        if (!diverged) {
            corr_tok = argmax_logits(llama_get_logits_ith(ctx, v_len - 1), n_vocab, nullptr);
        }
        total_accepted += acc;
        total_exact_top1 += exact_t1;

        const int32_t keep_end = base_pos + 1 + acc;
        if (!llama_memory_seq_rm(mem, 0, keep_end, -1)) {
            llama_batch_free(b1);
            llama_batch_free(bv);
            std::printf("{\"mode\":\"SELF_CROSSWORD\",\"error\":\"kv_rollback_commit_failed\",\"keep_end\":%d}\n", keep_end);
            std::fflush(stdout);
            return;
        }
        next_verified = corr_tok;

        rlogs.push_back({
            rounds, k_got, acc, exact_t1, draft_s, verify_s, now_s() - t_all0,
            hit_eog || llama_vocab_is_eog(vocab, next_verified),
            decode_tokens(vocab, committed), committed
        });
        if (hit_eog) break;
    }

    llama_batch_free(b1);
    llama_batch_free(bv);

    const double total_s = std::max(1e-6, now_s() - t_all0);
    const double gen_s = std::max(1e-6, total_s - pre_s);
    const std::string full_text = decode_tokens(vocab, committed);

    const bool exact_weight_verify = (residual_m < 0 || residual_m >= kisn_h64vq_get_n_ff());
    const bool strict_greedy_gate = (relax_topk <= 1 && relax_margin <= 0.0f);
    const char* tc_env = std::getenv("LLAMA_UNIT_GPU_TC_EXACT");
    const std::string tc_mode = (tc_env && tc_env[0]) ? std::string(tc_env) : "auto";
    const uint64_t exact_dispatches = kisn_h64vq_get_exact_dispatch_count() - exact_before;

    std::printf(
        "{\"mode\":\"SELF_CROSSWORD\",\"chunk_k\":%d,\"residual_m\":%d,\"effective_m_after_prefill\":%d,"
        "\"exact_kernel_dispatches\":%llu,\"n_ff\":%d,"
        "\"exact_weight_verify\":%s,\"strict_greedy_gate\":%s,\"strict_lossless\":%s,\"tc_exact_env\":\"%s\","
        "\"relax_topk\":%d,\"relax_margin\":%.2f,\"n_prompt\":%d,\"n_gen\":%zu,\"hit_eog\":%s,\"rounds\":%d,"
        "\"total_drafted\":%d,\"total_accepted\":%d,\"accept_pct\":%.2f,\"exact_top1_pct\":%.2f,"
        "\"prefill_seconds\":%.4f,\"draft_seconds\":%.4f,\"verify_seconds\":%.4f,\"total_seconds\":%.4f,"
        "\"e2e_gen_tps\":%.3f,\"e2e_wall_tps\":%.3f,\"text\":\"%s\",\"token_ids\":[",
        chunk_k, residual_m, eff_m_after_prefill, static_cast<unsigned long long>(exact_dispatches),
        kisn_h64vq_get_n_ff(),
        exact_weight_verify ? "true" : "false",
        strict_greedy_gate ? "true" : "false",
        (exact_weight_verify && strict_greedy_gate) ? "true" : "false",
        json_escape(tc_mode).c_str(),
        relax_topk, relax_margin, np, committed.size(), hit_eog ? "true" : "false", rounds,
        total_drafted, total_accepted,
        100.0 * total_accepted / std::max(1, total_drafted),
        100.0 * total_exact_top1 / std::max(1, total_drafted),
        pre_s, total_draft_s, total_verify_s, total_s,
        static_cast<double>(committed.size()) / gen_s,
        static_cast<double>(committed.size()) / total_s,
        json_escape(full_text).c_str());
    for (size_t i = 0; i < committed.size(); ++i) {
        if (i > 0) std::printf(",");
        std::printf("%d", static_cast<int>(committed[i]));
    }
    std::printf("],\"round_logs\":[");
    for (size_t i = 0; i < rlogs.size(); ++i) {
        const auto& rl = rlogs[i];
        if (i > 0) std::printf(",");
        std::printf(
            "{\"round\":%d,\"drafted\":%d,\"accepted\":%d,\"exact_top1\":%d,"
            "\"draft_s\":%.4f,\"verify_s\":%.4f,\"elapsed_s\":%.4f,\"hit_eog\":%s,"
            "\"text\":\"%s\",\"token_ids\":[",
            rl.round_id, rl.drafted, rl.accepted, rl.exact_top1,
            rl.draft_s, rl.verify_s, rl.elapsed_s, rl.hit_eog ? "true" : "false",
            json_escape(rl.full_text).c_str());
        for (size_t j = 0; j < rl.tok_ids.size(); ++j) {
            if (j > 0) std::printf(",");
            std::printf("%d", static_cast<int>(rl.tok_ids[j]));
        }
        std::printf("]}");
    }
    std::printf("]}\n");
    std::fflush(stdout);
}

static void compute_logit_diff(
    const std::vector<float>& ref_logits,
    const float* cand_logits,
    int32_t n_vocab,
    double& out_cos,
    double& out_max_diff) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double a = ref_logits[static_cast<size_t>(i)];
        const double b = cand_logits[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_diff = std::max(max_diff, std::fabs(a - b));
    }
    out_cos = dot / std::sqrt(std::max(1e-30, na * nb));
    out_max_diff = max_diff;
}

// V6 KV ロールバック自己検証（fail-closed 健全性ゲート / Cross-Precision KV Isolation Test）:
//   0) まずロールバックなしの同一再実行ベースライン (baseline_repeat_cos) を計測し、
//      FP32 atomicAdd 順序差による非決定性ノイズと KV 汚染を厳密分離する（V5.3 方式を移植）。
//   1) プロンプト先頭 [0..np-2] を verifier_residual_m で prefill し、末尾 p_toks[np-1] を
//      単一トークン (T=1) でデコードして参照ロジットと Top-1 トークンを記録する。
//   2) 低精度 H64-VQ 自己ドラフタ (residual_m=0) に切り替え、n_adv トークン先まで KV を進める。
//      ※ [2026-12-12 監査修正]: `llama_kv_cache_dsv4` は直前 1 バッチ内のロールバックのみ厳密対応。
//        逐次 T=1 を複数回回して `seq_rm` する従来モードは DSV4 圧縮状態の未復元を検出する診断用途となり、
//        `base_cos >= 0.9999` の場合に `eff_gate` を `0.98` へ緩めてしまっていた旧式
//        (`std::min(kKvRollbackMinLogitCos, base_cos - 0.02)`) を修正し、`0.9999` を厳守する。
//   3) llama_memory_seq_rm(mem, 0, np - 1, -1) で巻き戻す（戻り値 false は fail-closed 失敗）。
//   4) verifier_residual_m に戻し、同一の T=1 経路で p_toks[np-1] を再デコードして
//      Top-1 一致かつロジット cos >= eff_gate を検証する。
static void handle_check_kv_rollback(
    llama_context* ctx,
    const llama_vocab* vocab,
    llama_memory_t mem,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t n_adv,
    int32_t draft_residual_m,
    int32_t verifier_residual_m,
    const std::string& prompt) {
    const std::vector<llama_token> p_toks = tokenize_str(vocab, prompt);
    const int32_t np = static_cast<int32_t>(p_toks.size());
    if (np < 2 || np + n_adv + 2 >= n_ctx) {
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"invalid_prompt_len\",\"n_prompt\":%d,\"n_ctx\":%d}\n",
                    np, n_ctx);
        std::fflush(stdout);
        return;
    }

    const std::vector<llama_token> prefix_toks(p_toks.begin(), p_toks.end() - 1);
    llama_batch b1 = llama_batch_init(1, 0, 1);

    // 0) ベースライン（ロールバックなし 1 回目）を評価
    llama_memory_clear(mem, true);
    kisn_h64vq_set_residual_m(verifier_residual_m);
    const uint64_t exact_base0 = kisn_h64vq_get_exact_dispatch_count();
    if (decode_chunked(ctx, prefix_toks, 0, n_batch, false) != 0) {
        llama_batch_free(b1);
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"baseline_prefill_failed\"}\n");
        std::fflush(stdout);
        return;
    }
    b1.n_tokens = 1;
    b1.token[0] = p_toks[static_cast<size_t>(np - 1)];
    b1.pos[0] = np - 1;
    b1.n_seq_id[0] = 1;
    b1.seq_id[0][0] = 0;
    b1.logits[0] = 1;
    if (llama_decode(ctx, b1) != 0) {
        llama_batch_free(b1);
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"baseline_t1_failed\"}\n");
        std::fflush(stdout);
        return;
    }
    const int32_t eff_verifier_m_base = kisn_h64vq_get_effective_residual_m();
    const uint64_t exact_base_dispatches = kisn_h64vq_get_exact_dispatch_count() - exact_base0;
    const float* lg_base = llama_get_logits_ith(ctx, 0);
    std::vector<float> base_logits(lg_base, lg_base + n_vocab);
    const llama_token base_tok = argmax_logits(base_logits.data(), n_vocab, nullptr);

    // 1) クリーン再実行（ロールバックなし 2 回目）で自然揺らぎベースラインを測定
    llama_memory_clear(mem, true);
    kisn_h64vq_set_residual_m(verifier_residual_m);
    const double tp0 = now_s();
    if (decode_chunked(ctx, prefix_toks, 0, n_batch, false) != 0) {
        llama_batch_free(b1);
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"prefill_failed\"}\n");
        std::fflush(stdout);
        return;
    }
    const double prefill_s = now_s() - tp0;

    b1.n_tokens = 1;
    b1.token[0] = p_toks[static_cast<size_t>(np - 1)];
    b1.pos[0] = np - 1;
    b1.n_seq_id[0] = 1;
    b1.seq_id[0][0] = 0;
    b1.logits[0] = 1;
    if (llama_decode(ctx, b1) != 0) {
        llama_batch_free(b1);
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"ref_t1_decode_failed\"}\n");
        std::fflush(stdout);
        return;
    }
    const float* lg0 = llama_get_logits_ith(ctx, 0);
    std::vector<float> ref_logits(lg0, lg0 + n_vocab);
    const llama_token ref_tok = argmax_logits(ref_logits.data(), n_vocab, nullptr);
    double base_cos = 0.0, base_max_diff = 0.0;
    compute_logit_diff(base_logits, ref_logits.data(), n_vocab, base_cos, base_max_diff);

    // 2) draft_residual_m で n_adv トークン進めてドラフト KV 状態を注入する
    kisn_h64vq_set_residual_m(draft_residual_m);
    const int32_t eff_draft_m = kisn_h64vq_get_effective_residual_m();
    llama_token cur = ref_tok;
    for (int32_t s = 0; s < n_adv; ++s) {
        b1.n_tokens = 1;
        b1.token[0] = cur;
        b1.pos[0] = np + s;
        b1.n_seq_id[0] = 1;
        b1.seq_id[0][0] = 0;
        b1.logits[0] = 1;
        if (llama_decode(ctx, b1) != 0) {
            llama_batch_free(b1);
            std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"draft_advance_decode_failed\"}\n");
            std::fflush(stdout);
            return;
        }
        cur = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab, nullptr);
    }

    const double tr0 = now_s();
    const bool rm_ok = llama_memory_seq_rm(mem, 0, np - 1, -1);
    const double rm_ms = (now_s() - tr0) * 1000.0;
    if (!rm_ok) {
        llama_batch_free(b1);
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"seq_rm_returned_false\",\"rollback_ms\":%.4f}\n", rm_ms);
        std::fflush(stdout);
        return;
    }

    // 3) verifier_residual_m に戻して末尾トークンを同一 T=1 経路で再評価する
    kisn_h64vq_set_residual_m(verifier_residual_m);
    const uint64_t exact_re0 = kisn_h64vq_get_exact_dispatch_count();
    b1.n_tokens = 1;
    b1.token[0] = p_toks[static_cast<size_t>(np - 1)];
    b1.pos[0] = np - 1;
    b1.n_seq_id[0] = 1;
    b1.seq_id[0][0] = 0;
    b1.logits[0] = 1;
    const int32_t rc_re = llama_decode(ctx, b1);
    llama_batch_free(b1);
    if (rc_re != 0) {
        std::printf("{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":false,\"error\":\"redecode_failed\",\"rollback_ms\":%.4f}\n", rm_ms);
        std::fflush(stdout);
        return;
    }
    const int32_t eff_verifier_m_after = kisn_h64vq_get_effective_residual_m();
    const uint64_t exact_re_dispatches = kisn_h64vq_get_exact_dispatch_count() - exact_re0;

    const float* lg1 = llama_get_logits_ith(ctx, 0);
    const llama_token after_tok = argmax_logits(lg1, n_vocab, nullptr);
    double cos_sim = 0.0, max_diff = 0.0;
    compute_logit_diff(ref_logits, lg1, n_vocab, cos_sim, max_diff);
    const bool top1_match = (ref_tok == after_tok);
    // [2026-12-12 監査修正]: 旧式 `std::min(kKvRollbackMinLogitCos, base_cos - 0.02)` は
    // base_cos == 1.0 の厳密条件でも合格下限を 0.98 まで緩めてしまう欠陥があったため、
    // base_cos >= 0.9999 の場合は 0.9999 を厳守するよう修正。
    const double eff_gate = (base_cos >= kKvRollbackMinLogitCos)
        ? kKvRollbackMinLogitCos
        : std::max(kKvRollbackFloorCos, base_cos - kKvRollbackNoiseMargin);
    const bool passed = (rm_ok && top1_match && cos_sim >= eff_gate && eff_verifier_m_base == eff_verifier_m_after);
    std::printf(
        "{\"mode\":\"CHECK_KV_ROLLBACK\",\"passed\":%s,\"n_prompt\":%d,\"n_adv\":%d,"
        "\"draft_residual_m\":%d,\"effective_draft_m\":%d,"
        "\"verifier_residual_m\":%d,\"effective_verifier_m_before\":%d,\"effective_verifier_m_after\":%d,"
        "\"exact_dispatches_base\":%llu,\"exact_dispatches_redecode\":%llu,\"same_t1_path\":true,"
        "\"prefill_seconds\":%.4f,\"rm_ok\":true,\"base_tok\":%d,\"ref_tok\":%d,\"after_tok\":%d,"
        "\"top1_match\":%s,\"baseline_repeat_cos\":%.8f,\"baseline_repeat_max_diff\":%.6f,"
        "\"eff_gate\":%.6f,\"logit_cos\":%.8f,\"max_abs_diff\":%.6f,\"rollback_ms\":%.4f}\n",
        passed ? "true" : "false", np, n_adv,
        draft_residual_m, eff_draft_m,
        verifier_residual_m, eff_verifier_m_base, eff_verifier_m_after,
        static_cast<unsigned long long>(exact_base_dispatches),
        static_cast<unsigned long long>(exact_re_dispatches),
        prefill_s,
        static_cast<int>(base_tok), static_cast<int>(ref_tok), static_cast<int>(after_tok),
        top1_match ? "true" : "false", base_cos, base_max_diff, eff_gate, cos_sim, max_diff, rm_ms);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    int32_t n_ctx = kDefaultCtxTokens;
    int32_t n_batch = kDefaultBatchTokens;
    int32_t n_ubatch = kDefaultUbatchTokens;
    uint32_t n_rs_seq = kDefaultRsSeq;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if ((a == "-b" || a == "--batch") && i + 1 < argc) n_batch = std::atoi(argv[++i]);
        else if ((a == "-ub" || a == "--ubatch") && i + 1 < argc) n_ubatch = std::atoi(argv[++i]);
        else if (a == "--rs-seq" && i + 1 < argc) n_rs_seq = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <spine_or_full_gguf>\n", argv[0]);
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
    mparams.n_gpu_layers = kDefaultGpuLayers;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.tensor_buft_overrides = overrides;

    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) return 2;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(std::min(n_batch, n_ubatch));
    cparams.n_rs_seq = n_rs_seq;
    cparams.swa_full = true;
    cparams.n_threads = kDefaultThreadsDecode;
    cparams.n_threads_batch = kDefaultThreadsBatch;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 3;

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    std::printf("{\"ready\":true,\"engine\":\"kisn_v6_universal_self_crossword\",\"n_vocab\":%d,\"n_ctx\":%d,\"n_rs_seq\":%u}\n",
                n_vocab, n_ctx, llama_n_rs_seq(ctx));
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        size_t t1 = line.find('\t');
        size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        size_t t3 = (t2 == std::string::npos) ? std::string::npos : line.find('\t', t2 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos || t3 == std::string::npos) {
            std::printf("{\"error\":\"malformed_cmd\"}\n");
            std::fflush(stdout);
            continue;
        }
        std::string cmd = line.substr(0, t1);
        int32_t max_tok = std::max(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
        std::string cfg = line.substr(t2 + 1, t3 - t2 - 1);
        std::string prompt = unescape_tab(line.substr(t3 + 1));

        if (cmd == "AR") {
            int32_t rm = std::atoi(cfg.c_str());
            handle_ar(ctx, vocab, mem, n_vocab, n_ctx, n_batch, max_tok, rm, prompt);
        } else if (cmd == "SELF_CROSSWORD") {
            int32_t ck = 16, rm = -1, rtopk = 1;
            float rmargin = 0.0f;
            std::sscanf(cfg.c_str(), "%d:%d:%d:%f", &ck, &rm, &rtopk, &rmargin);
            handle_self_crossword(ctx, vocab, mem, n_vocab, n_ctx, n_batch, max_tok, ck, rm, rtopk, rmargin, prompt);
        } else if (cmd == "CHECK_KV_ROLLBACK") {
            int32_t dm = 0, vm = 0;
            if (cfg.find(':') != std::string::npos) {
                std::sscanf(cfg.c_str(), "%d:%d", &dm, &vm);
            } else {
                vm = std::atoi(cfg.c_str());
                dm = 0;
            }
            handle_check_kv_rollback(ctx, vocab, mem, n_vocab, n_ctx, n_batch, max_tok, dm, vm, prompt);
        } else {
            std::printf("{\"error\":\"unknown_cmd\"}\n");
            std::fflush(stdout);
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
