// DeepSeek-V4.1-Flash-1017 (552B MoE Backbone / 748.49B incl. Engram)
// KISNnoichigeki v5.1 適応型 3 分岐 Crossword + 同一プロセス内 AR エスカレーションエンジン。
//
// このファイルの責務 (Responsibility):
//   - 単一 DGX Spark (GB10, Swap=0 B) 上で 552B/748.49B モデルを 1 回だけロードし、
//     同一の重みキャッシュ (GCLOCK Arena) と llama_context を使って以下 2 モードを提供する:
//     1) 並列検証モード (`<relax_topk>\t<relax_margin>\t<prompt>\t<draft>`):
//        prompt + draft 全体を 1 回の並列 llama_decode で一斉評価し、各位置の top-1 / rank /
//        margin / 重大乖離数 (severe_count) / 末尾 EOG 予測 (end_expects_eog) を JSON 返却する。
//     2) 同一プロセス内 AR エスカレーションモード (`AR\t<max_tokens>\t<prompt>\t<keep_prefix>`):
//        Branch 3 (根本矛盾または途中切れ) のときに追加メモリ 0 B で大型モデル自身が直接
//        greedy AR 生成を行う。keep_prefix が空なら先頭から再推論、非空なら検証済み prefix の
//        続きから直接生成する。
//
// ここでは扱わないこと (Out of Scope):
//   - 小型ドラフタ呼び出しや 3 分岐ルーティング判断（Python プロキシ側が担当）。
//   - GGUF / pack / sketch ファイルの生成・書き換え。
//
// 所有権と同期不変条件 (Ownership & Synchronization Invariants):
//   - main() の単一 stdin ループが llama_context と llama_memory_t を排他所有する。
//   - 各リクエスト開始時に必ず llama_memory_clear(mem, true) を実行し、過去リクエストの
//     KV キャッシュ汚染を防止する。
//   - _exps と engram_embd は明示的に CPU バッファ上へ配置し、UMA GPU VRAM 枯渇による
//     Swap 発生を防止する（Swap == 0 B 不変条件）。

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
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
constexpr int32_t kDefaultContextTokens = 4096;
constexpr int32_t kDefaultBatchTokens = 1024;
constexpr int32_t kDefaultUbatchTokens = 512;
constexpr int32_t kDefaultGpuLayers = 99;
constexpr int32_t kDefaultThreadsDecode = 2;
constexpr int32_t kDefaultThreadsBatch = 8;
constexpr int32_t kMaxTokenizeBufferTokens = 4096;
constexpr int32_t kContextSafetyMarginTokens = 8;
constexpr size_t  kPieceBufferBytes = 256;
constexpr int32_t kMaxReportedWrinkles = 24;
constexpr float   kSevereWrinkleMarginLogits = 4.0f;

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

// プリフィルを n_batch 以下に分割して安全にデコードする。
// 前提: 呼び出し前に KV キャッシュ (mem) がクリア済みであること。
// 出力: 最終トークン位置の logits が llama_get_logits_ith(ctx, -1) で取得可能になる。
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
    bool exact_match = false;
    bool valid_relaxed = false;
    bool is_eog_conflict = false;
};

// Branch 3: 同一プロセス内での 552B/748.49B 直接 greedy AR 生成。
// 所有権: 単一 stdin ループが ctx を排他所有するため、明示的なロック不要。
// 失敗時: decode エラー時は JSON エラーを出力して呼び出し元へ通知する。
static void handle_ar_escalation(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_memory_t mem,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t max_tokens,
    const std::string & prompt_text,
    const std::string & keep_prefix) {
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

    const double t_prefill0 = now_seconds();
    const int32_t rc_pre = decode_chunked_prefill(ctx, prefix_toks, n_batch);
    const double prefill_seconds = now_seconds() - t_prefill0;
    if (rc_pre != 0) {
        std::printf("{\"mode\":\"AR\",\"error\":\"prefill_failed\",\"rc\":%d}\n", rc_pre);
        std::fflush(stdout);
        return;
    }

    std::vector<llama_token> gen_toks;
    gen_toks.reserve(static_cast<size_t>(gen_limit));
    bool hit_eog = false;

    const double t_gen0 = now_seconds();
    llama_token next_tok = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab, nullptr);
    int32_t cur_pos = n_prefix;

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
        "\"prefill_seconds\":%.4f,\"gen_seconds\":%.4f,\"ar_tok_per_sec\":%.3f,"
        "\"hit_eog\":%s,\"text\":\"%s\"}\n",
        static_cast<int>(prompt_toks.size()),
        n_keep_prefix,
        n_gen,
        prefill_seconds,
        gen_seconds,
        ar_tps,
        hit_eog ? "true" : "false",
        json_escape(generated_text).c_str());
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    int32_t n_ctx = kDefaultContextTokens;
    int32_t n_batch = kDefaultBatchTokens;
    int32_t n_ubatch = kDefaultUbatchTokens;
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
        } else if (arg == "-ngl" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "-t" && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        } else if (arg == "-tb" && i + 1 < argc) {
            n_threads_batch = std::atoi(argv[++i]);
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <ds41_gguf> [-c 4096] [-b 1024] [-ub 512] [-ngl 99]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    // _exps=CPU, engram_embd=CPU を指定し、552B MoE / 196.5B Engram を UMA GPU VRAM へ
    // 誤配置せず Swap=0 B を厳守する（R846a/R859/R862 共通の不変条件）。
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
        std::fprintf(stderr, "DS41_CROSSWORD_V51: failed to load model %s\n", model_path.c_str());
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(std::min(n_batch, n_ubatch));
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads_batch;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "DS41_CROSSWORD_V51: failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    const char * chat_tmpl = llama_model_chat_template(model, nullptr);
    std::printf(
        "{\"ready\":true,\"version\":\"v5.1_adaptive_3branch\",\"n_vocab\":%d,\"n_ctx\":%d,"
        "\"n_batch\":%d,\"n_ubatch\":%d,\"has_template\":%s}\n",
        n_vocab, n_ctx, n_batch, static_cast<int>(cparams.n_ubatch), (chat_tmpl ? "true" : "false"));
    std::fflush(stdout);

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
        if (field0 == "AR") {
            const int32_t max_tokens = std::max<int32_t>(1, std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
            const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
            const std::string keep_prefix = unescape_tab_field(line.substr(t3 + 1));
            handle_ar_escalation(ctx, vocab, mem, n_vocab, n_ctx, n_batch, max_tokens, prompt_text, keep_prefix);
            continue;
        }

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

        int32_t exact_count = 0;
        int32_t valid_count = 0;
        int32_t severe_count = 0;
        int32_t first_exact_mismatch = -1;
        int32_t first_wrinkle = -1;
        double sum_margin = 0.0;
        std::vector<CellEval> wrinkles;

        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t logit_idx = (n_prompt - 1) + j;
            const float * logits = llama_get_logits_ith(ctx, logit_idx);
            const llama_token dtok = draft_toks[static_cast<size_t>(j)];

            float best_logit = 0.0f;
            const llama_token best_id = argmax_logits(logits, n_vocab, &best_logit);
            const float draft_logit =
                (dtok >= 0 && dtok < n_vocab) ? logits[dtok] : -std::numeric_limits<float>::infinity();
            const float margin = best_logit - draft_logit;
            sum_margin += static_cast<double>(std::max(0.0f, margin));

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

            if (exact) {
                exact_count += 1;
            } else if (first_exact_mismatch < 0) {
                first_exact_mismatch = j;
            }
            if (valid) {
                valid_count += 1;
            } else {
                if (margin >= kSevereWrinkleMarginLogits) {
                    severe_count += 1;
                }
                if (first_wrinkle < 0) {
                    first_wrinkle = j;
                }
                if (static_cast<int32_t>(wrinkles.size()) < kMaxReportedWrinkles) {
                    CellEval ce{};
                    ce.pos = j;
                    ce.draft_id = dtok;
                    ce.top1_id = best_id;
                    ce.draft_rank_capped = rank_1based;
                    ce.logit_margin = margin;
                    ce.exact_match = exact;
                    ce.valid_relaxed = valid;
                    ce.is_eog_conflict = eog_conflict;
                    wrinkles.push_back(ce);
                }
            }
        }

        // 末尾トークンの次が EOG かどうかを確認（途中切れ判定の補助シグナル）
        bool end_expects_eog = false;
        if (total_toks > n_prompt) {
            const float * end_logits = llama_get_logits_ith(ctx, total_toks - 1);
            const llama_token end_top1 = argmax_logits(end_logits, n_vocab, nullptr);
            end_expects_eog = llama_vocab_is_eog(vocab, end_top1);
        }

        const double draft_tps = (pass_seconds > 1e-6) ? (static_cast<double>(n_draft) / pass_seconds) : 0.0;
        const double total_tps = (pass_seconds > 1e-6) ? (static_cast<double>(total_toks) / pass_seconds) : 0.0;
        const double mean_margin = (n_draft > 0) ? (sum_margin / static_cast<double>(n_draft)) : 0.0;

        std::printf(
            "{\"mode\":\"VERIFY\",\"n_prompt\":%d,\"n_draft\":%d,\"total_toks\":%d,\"pass_seconds\":%.4f,"
            "\"draft_tok_per_sec\":%.3f,\"total_tok_per_sec\":%.3f,"
            "\"exact_count\":%d,\"valid_count\":%d,\"severe_count\":%d,\"mean_margin\":%.4f,"
            "\"end_expects_eog\":%s,\"first_exact_mismatch\":%d,\"first_wrinkle\":%d,"
            "\"wrinkle_count\":%zu,\"wrinkles\":[",
            n_prompt, n_draft, total_toks, pass_seconds,
            draft_tps, total_tps,
            exact_count, valid_count, severe_count, mean_margin,
            end_expects_eog ? "true" : "false",
            first_exact_mismatch, first_wrinkle,
            wrinkles.size());

        for (size_t wi = 0; wi < wrinkles.size(); ++wi) {
            const CellEval & w = wrinkles[wi];
            const std::string dp = token_to_piece_str(vocab, w.draft_id, true);
            const std::string tp = token_to_piece_str(vocab, w.top1_id, true);
            std::vector<llama_token> patched(
                draft_toks.begin(),
                draft_toks.begin() + static_cast<std::ptrdiff_t>(w.pos));
            patched.push_back(w.top1_id);
            const std::string patched_prefix = detokenize_slice(vocab, patched, false);
            std::printf(
                "%s{\"pos\":%d,\"draft_id\":%d,\"top1_id\":%d,\"draft_piece\":\"%s\",\"top1_piece\":\"%s\","
                "\"patched_prefix\":\"%s\",\"rank_capped\":%d,\"margin\":%.3f,\"eog_conflict\":%s}",
                (wi > 0 ? "," : ""),
                w.pos,
                static_cast<int>(w.draft_id),
                static_cast<int>(w.top1_id),
                json_escape(dp).c_str(),
                json_escape(tp).c_str(),
                json_escape(patched_prefix).c_str(),
                w.draft_rank_capped,
                w.logit_margin,
                w.is_eog_conflict ? "true" : "false");
        }
        std::printf("]}\n");
        std::fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
