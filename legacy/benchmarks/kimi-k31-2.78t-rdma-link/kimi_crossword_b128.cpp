// Kimi-K3.1-Pro (2.78T) 向け 128 ワード・クロスワード並列検証エンジン (Seeded B128)。
//
// 責務:
//   - libllama (RDMA v4 + GCLOCK + 縦ショートカット内蔵) を使って 2.78T Kimi を 1 回だけロードし、
//     stdin から JSON 行 (prompt_text, draft_text, relax_topk, relax_margin) を受け取る。
//   - prompt + draft (最大 B=256 token) を「たった 1 回の並列 llama_decode」で一斉評価し、
//     draft の全位置について Kimi 本体の 1 位トークン・draft トークンの順位・logit 差 (margin) を返す。
//   - これにより、Qwen4 等の高速モデルが 1〜2 秒で敷いた「初期盤面 (仮回答)」のシワ (矛盾位置) を
//     1 回の 2.78T パスで全位置同時に検出し、妥当性担保の同時確定を実現する。
//
// ここでは扱わないこと:
//   - Qwen4 による初期下書き生成やサフィックス再展開 (Python オーケストレータ側が担当)。
//   - Kimi の重みファイル改変や RDMA サーバ管理。

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int32_t kDefaultContextTokens = 4096;
constexpr int32_t kDefaultBatchTokens = 512;
constexpr int32_t kDefaultGpuLayers = 999;
constexpr int32_t kDefaultRelaxTopK = 5;
constexpr float kDefaultRelaxMarginLogits = 2.0f;
constexpr int32_t kMaxTokenizeCap = 4096;
constexpr size_t kPieceBufferBytes = 256;
constexpr int32_t kMaxReportedWrinkles = 16;

static double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// UTF-8 妥当性を保ちながら JSON 文字列へ安全にエスケープする。
// 日本語 BPE で 1 文字が複数トークンに分割された半端なバイト列は置換文字 (\uFFFD) にして JSON パース破壊を防ぐ。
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

// 単純なタブ区切りプロトコル (Python 側から安全に 1 行で送れるようエスケープ済み文字列を復号する)。
// 形式: <relax_topk>\t<relax_margin>\t<escaped_prompt>\t<escaped_draft>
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

static std::string token_to_piece_str(const llama_vocab * vocab, llama_token tok) {
    char buf[kPieceBufferBytes];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
    if (n <= 0) {
        return "";
    }
    if (static_cast<size_t>(n) >= sizeof(buf)) {
        std::string big(static_cast<size_t>(n), '\0');
        const int32_t n2 = llama_token_to_piece(vocab, tok, big.data(), n, 0, true);
        return n2 > 0 ? big.substr(0, static_cast<size_t>(n2)) : "";
    }
    return std::string(buf, static_cast<size_t>(n));
}

static std::vector<llama_token> tokenize_text(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special) {
    std::vector<llama_token> toks(static_cast<size_t>(kMaxTokenizeCap));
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

struct CellEval {
    int32_t pos = 0;
    llama_token draft_id = 0;
    llama_token kimi_top1_id = 0;
    int32_t draft_rank_capped = 0;
    float logit_margin = 0.0f;
    bool exact_match = false;
    bool valid_relaxed = false;
    bool is_eog_conflict = false;
};

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    int32_t n_ctx = kDefaultContextTokens;
    int32_t n_batch = kDefaultBatchTokens;
    int32_t n_gpu_layers = kDefaultGpuLayers;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "-c" || arg == "--ctx") && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if ((arg == "-b" || arg == "--batch") && i + 1 < argc) {
            n_batch = std::atoi(argv[++i]);
        } else if (arg == "-ngl" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <spine_gguf> [-c 4096] [-b 512] [-ngl 999]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "CROSSWORD_B128: failed to load model %s\n", model_path.c_str());
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(n_batch);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "CROSSWORD_B128: failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    // 準備完了シグナルを stdout に出し、Python オーケストレータからの要求を待機する。
    std::printf("{\"ready\":true,\"n_vocab\":%d,\"n_ctx\":%d,\"n_batch\":%d}\n", n_vocab, n_ctx, n_batch);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        if (line == "QUIT") {
            break;
        }

        // 4 フィールドをタブで分割する
        const size_t t1 = line.find('\t');
        const size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        const size_t t3 = (t2 == std::string::npos) ? std::string::npos : line.find('\t', t2 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos || t3 == std::string::npos) {
            std::printf("{\"error\":\"malformed_request\"}\n");
            std::fflush(stdout);
            continue;
        }

        const int32_t relax_topk = std::max<int32_t>(1, std::atoi(line.substr(0, t1).c_str()));
        const float relax_margin = static_cast<float>(std::atof(line.substr(t1 + 1, t2 - t1 - 1).c_str()));
        const std::string prompt_text = unescape_tab_field(line.substr(t2 + 1, t3 - t2 - 1));
        const std::string draft_text = unescape_tab_field(line.substr(t3 + 1));

        const std::vector<llama_token> prompt_toks = tokenize_text(vocab, prompt_text, true, true);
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

        // KDA (再帰SSM) + MLA ハイブリッド記憶を安全に全消去してから、prompt + draft 全体を 1 パス並列評価する。
        llama_memory_clear(mem, true);

        llama_batch batch = llama_batch_init(total_toks, 0, 1);
        batch.n_tokens = total_toks;
        for (int32_t i = 0; i < total_toks; ++i) {
            batch.token[i] = (i < n_prompt) ? prompt_toks[static_cast<size_t>(i)]
                                            : draft_toks[static_cast<size_t>(i - n_prompt)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            // prompt 最終位置 (n_prompt - 1) から末尾まで全位置の logit を 1 パスで取得する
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
        int32_t first_exact_mismatch = -1;
        int32_t first_wrinkle = -1;
        std::vector<CellEval> wrinkles;

        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t logit_idx = (n_prompt - 1) + j;
            const float * logits = llama_get_logits_ith(ctx, logit_idx);
            const llama_token dtok = draft_toks[static_cast<size_t>(j)];

            float best_logit = -std::numeric_limits<float>::infinity();
            llama_token best_id = 0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (logits[v] > best_logit) {
                    best_logit = logits[v];
                    best_id = v;
                }
            }
            const float draft_logit = (dtok >= 0 && dtok < n_vocab) ? logits[dtok] : -std::numeric_limits<float>::infinity();
            const float margin = best_logit - draft_logit;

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
                if (first_wrinkle < 0) {
                    first_wrinkle = j;
                }
                if (static_cast<int32_t>(wrinkles.size()) < kMaxReportedWrinkles) {
                    CellEval ce{};
                    ce.pos = j;
                    ce.draft_id = dtok;
                    ce.kimi_top1_id = best_id;
                    ce.draft_rank_capped = rank_1based;
                    ce.logit_margin = margin;
                    ce.exact_match = exact;
                    ce.valid_relaxed = valid;
                    ce.is_eog_conflict = eog_conflict;
                    wrinkles.push_back(ce);
                }
            }
        }

        // 末尾のボーナス次トークン (draft の後ろに Kimi が続けたい語 / EOG 判定)
        const float * tail_logits = llama_get_logits_ith(ctx, total_toks - 1);
        float tail_best = -std::numeric_limits<float>::infinity();
        llama_token tail_id = 0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            if (tail_logits[v] > tail_best) {
                tail_best = tail_logits[v];
                tail_id = v;
            }
        }
        const bool tail_is_eog = llama_vocab_is_eog(vocab, tail_id);

        std::ostringstream oss;
        oss << "{"
            << "\"n_prompt\":" << n_prompt
            << ",\"n_draft\":" << n_draft
            << ",\"pass_seconds\":" << pass_seconds
            << ",\"draft_tok_per_sec\":" << (pass_seconds > 1e-6 ? (static_cast<double>(n_draft) / pass_seconds) : 0.0)
            << ",\"total_tok_per_sec\":" << (pass_seconds > 1e-6 ? (static_cast<double>(total_toks) / pass_seconds) : 0.0)
            << ",\"exact_count\":" << exact_count
            << ",\"valid_count\":" << valid_count
            << ",\"first_exact_mismatch\":" << first_exact_mismatch
            << ",\"first_wrinkle\":" << first_wrinkle
            << ",\"tail_is_eog\":" << (tail_is_eog ? "true" : "false")
            << ",\"tail_piece\":\"" << json_escape(token_to_piece_str(vocab, tail_id)) << "\""
            << ",\"draft_pieces\":[";
        for (int32_t j = 0; j < n_draft; ++j) {
            if (j > 0) {
                oss << ",";
            }
            oss << "\"" << json_escape(token_to_piece_str(vocab, draft_toks[static_cast<size_t>(j)])) << "\"";
        }
        oss << "],\"wrinkles\":[";
        for (size_t wi = 0; wi < wrinkles.size(); ++wi) {
            const CellEval & ce = wrinkles[wi];
            if (wi > 0) {
                oss << ",";
            }
            oss << "{"
                << "\"pos\":" << ce.pos
                << ",\"draft_id\":" << ce.draft_id
                << ",\"kimi_id\":" << ce.kimi_top1_id
                << ",\"draft_piece\":\"" << json_escape(token_to_piece_str(vocab, ce.draft_id)) << "\""
                << ",\"kimi_piece\":\"" << json_escape(token_to_piece_str(vocab, ce.kimi_top1_id)) << "\""
                << ",\"rank_capped\":" << ce.draft_rank_capped
                << ",\"margin\":" << ce.logit_margin
                << ",\"eog_conflict\":" << (ce.is_eog_conflict ? "true" : "false");
            // このシワ位置までを detokenize 的に連結し、Kimi 修正語を付けた UTF-8 安全なプレフィックスを添える
            std::string patch_pref;
            for (int32_t k = 0; k < ce.pos; ++k) {
                patch_pref += token_to_piece_str(vocab, draft_toks[static_cast<size_t>(k)]);
            }
            patch_pref += token_to_piece_str(vocab, ce.kimi_top1_id);
            oss << ",\"patched_prefix\":\"" << json_escape(patch_pref) << "\"}";
        }
        oss << "]}\n";
        std::fputs(oss.str().c_str(), stdout);
        std::fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
