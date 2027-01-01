// KISNnoichigeki (R768): Dump teacher hidden states & top-K next-token distributions for DSpark distillation.
// R768: DSpark の学習の材料を書き出す（本体 DeepSeek-V4.1-Flash-1017）。
// 本体が chat の問いに greedy で答えを生成しながら、各 token 位置について次を保存する：
//   - token id
//   - DSpark の入力＝本体の層 38・39・40 の入力（hc 平均、5120 次元 ×3、bf16。値が fp16 の範囲 65504 を超えるため）。speculative.cpp の DFlash と同じ取り出し方
//   - 回答部分の位置だけ：本体の次の token の上位 K 個（id と log 確率、蒸留の教師）
// 使い方：llama-server と同じ引数（--model・-ot・--device など）に加え、環境変数で
//   DUMP_PROMPTS=問いの jsonl（1 行 {"text": ...}）  DUMP_OUT=出力 dir
//   DUMP_PAR=同時に生成する本数  DUMP_MAX_NEW=1 本の最大の生成 token 数  DUMP_TOPK=上位の数  DUMP_LIMIT=問いの数の上限
// 出力：DUMP_OUT/seq-NNNNNN.{tok.i32,feat.bf16,topk_id.i32,topk_lp.f16} と index.jsonl（1 本 1 行）
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static const uint32_t TARGET_LAYERS[] = {38, 39, 40};   // dflash.target_layers（GGUF の値）
static const int N_TARGET_LAYERS = 3;
static const int DEFAULT_PAR = 8;
static const int DEFAULT_MAX_NEW = 512;
static const int DEFAULT_TOPK = 32;
static const int DEFAULT_LIMIT = 1000000;

static int env_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    return v ? std::atoi(v) : fallback;
}

// jsonl の 1 行から "text" の文字列を取り出す
static std::string json_text(const std::string & line) {
    auto j = nlohmann::ordered_json::parse(line);
    return j.at("text").get<std::string>();
}

struct seq_state {
    int doc = -1;
    std::vector<llama_token> tokens;
    std::vector<ggml_bf16_t> feat;       // [n_tokens, 3, n_embd]
    std::vector<int32_t> topk_id;        // [n_resp, K]
    std::vector<ggml_fp16_t> topk_lp;    // [n_resp, K]
    int n_prompt = 0;
    int n_new = 0;
    int pending = 0;                     // 次の decode で入れる token の数（最初は prompt 全体、後は 1）
    bool done = false;
    double t_start = 0;
};

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    const char * prompts_path = std::getenv("DUMP_PROMPTS");
    const char * out_dir = std::getenv("DUMP_OUT");
    if (!prompts_path || !out_dir) {
        fprintf(stderr, "DUMP_PROMPTS と DUMP_OUT が必要\n");
        return 1;
    }
    const int n_par = env_int("DUMP_PAR", DEFAULT_PAR);
    const int max_new = env_int("DUMP_MAX_NEW", DEFAULT_MAX_NEW);
    const int top_k = env_int("DUMP_TOPK", DEFAULT_TOPK);
    const int limit = env_int("DUMP_LIMIT", DEFAULT_LIMIT);
    params.n_parallel = n_par;
    params.kv_unified = true;

    std::vector<std::string> prompts;
    {
        std::ifstream f(prompts_path);
        std::string line;
        while (std::getline(f, line) && (int) prompts.size() < limit) {
            if (!line.empty()) {
                prompts.push_back(json_text(line));
            }
        }
    }
    fprintf(stderr, "prompts %zu par %d max_new %d topk %d\n", prompts.size(), n_par, max_new, top_k);

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "load failed\n");
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd = llama_model_n_embd(model);
    const int n_batch = (int) llama_n_batch(ctx);
    const int n_ctx_seq = (int) llama_n_ctx(ctx) / n_par;
    const bool no_feat = std::getenv("DUMP_NO_FEAT") != nullptr;   // 切り分け用：hidden を取り出さない
    for (uint32_t lid : TARGET_LAYERS) {
        llama_set_embeddings_layer_inp(ctx, lid, !no_feat);
    }
    auto tmpls = common_chat_templates_init(model, params.chat_template);

    std::vector<seq_state> seqs(n_par);
    int next_doc = 0;
    int finished = 0;
    long long total_tokens = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto now_s = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::ofstream index(std::string(out_dir) + "/index.jsonl", std::ios::app);

    auto start_seq = [&](int s) {
        seq_state & st = seqs[s];
        st = seq_state();
        llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1);
        if (next_doc >= (int) prompts.size()) {
            st.done = true;
            return;
        }
        st.doc = next_doc++;
        common_chat_templates_inputs in;
        common_chat_msg msg;
        msg.role = "user";
        msg.content = prompts[st.doc];
        in.messages.push_back(msg);
        in.enable_thinking = false;
        const std::string text = common_chat_templates_apply(tmpls.get(), in).prompt;
        st.tokens = common_tokenize(ctx, text, /*add_special*/ true, /*parse_special*/ true);
        const int max_prompt = n_ctx_seq - max_new - 1;
        if ((int) st.tokens.size() > max_prompt) {
            st.tokens.resize(max_prompt);
        }
        st.n_prompt = (int) st.tokens.size();
        st.pending = st.n_prompt;
        st.t_start = now_s();
    };

    auto finish_seq = [&](int s) {
        seq_state & st = seqs[s];
        char base[512];
        snprintf(base, sizeof(base), "%s/seq-%06d", out_dir, st.doc);
        auto put = [&](const char * ext, const void * p, size_t bytes) {
            std::ofstream f(std::string(base) + ext, std::ios::binary);
            f.write((const char *) p, (std::streamsize) bytes);
        };
        put(".tok.i32", st.tokens.data(), st.tokens.size() * sizeof(int32_t));
        put(".feat.bf16", st.feat.data(), st.feat.size() * sizeof(ggml_bf16_t));
        put(".topk_id.i32", st.topk_id.data(), st.topk_id.size() * sizeof(int32_t));
        put(".topk_lp.f16", st.topk_lp.data(), st.topk_lp.size() * sizeof(ggml_fp16_t));
        index << "{\"doc\":" << st.doc << ",\"n_prompt\":" << st.n_prompt << ",\"n_new\":" << st.n_new
              << ",\"n_tokens\":" << st.tokens.size() << ",\"seconds\":" << (now_s() - st.t_start) << "}\n";
        index.flush();
        ++finished;
        fprintf(stderr, "doc %d prompt %d new %d  finished %d  total %lld tok  %.1f tok/s overall\n", st.doc,
                st.n_prompt, st.n_new, finished, total_tokens, total_tokens / now_s());
    };

    for (int s = 0; s < n_par; ++s) {
        start_seq(s);
    }

    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<float> logp(n_vocab);
    std::vector<int32_t> order(n_vocab);
    for (;;) {
        // この回に入れる token を集める（prompt は n_batch を超えたら分けて入れる）
        common_batch_clear(batch);
        struct slot_rows { int s; int first; int count; bool want_logits; };
        std::vector<slot_rows> rows;
        for (int s = 0; s < n_par && batch.n_tokens < n_batch; ++s) {
            seq_state & st = seqs[s];
            if (st.done || st.pending == 0) {
                continue;
            }
            const int n_have = (int) st.tokens.size();
            const int first = n_have - st.pending;
            const int count = std::min(st.pending, n_batch - batch.n_tokens);
            const bool last_chunk = count == st.pending;
            for (int i = 0; i < count; ++i) {
                common_batch_add(batch, st.tokens[first + i], first + i, {s}, last_chunk && i == count - 1);
            }
            rows.push_back({s, first, count, last_chunk});
        }
        if (batch.n_tokens == 0) {
            break;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 3;
        }
        total_tokens += batch.n_tokens;
        float * layer[N_TARGET_LAYERS];
        for (int k = 0; k < N_TARGET_LAYERS && !no_feat; ++k) {
            layer[k] = llama_get_embeddings_layer_inp(ctx, TARGET_LAYERS[k]);
        }
        int row0 = 0;
        for (const auto & r : rows) {
            seq_state & st = seqs[r.s];
            for (int i = 0; i < r.count && !no_feat; ++i) {
                const size_t off = st.feat.size();
                st.feat.resize(off + (size_t) N_TARGET_LAYERS * n_embd);
                for (int k = 0; k < N_TARGET_LAYERS; ++k) {
                    ggml_fp32_to_bf16_row(layer[k] + (size_t) (row0 + i) * n_embd, st.feat.data() + off + (size_t) k * n_embd, n_embd);
                }
            }
            st.pending -= r.count;
            if (r.want_logits) {
                const float * lg = llama_get_logits_ith(ctx, row0 + r.count - 1);
                float mx = *std::max_element(lg, lg + n_vocab);
                double sum = 0;
                for (int v = 0; v < n_vocab; ++v) {
                    sum += std::exp((double) (lg[v] - mx));
                }
                const float lse = mx + (float) std::log(sum);
                for (int v = 0; v < n_vocab; ++v) {
                    order[v] = v;
                }
                std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                                  [&](int a, int b) { return lg[a] > lg[b]; });
                for (int j = 0; j < top_k; ++j) {
                    st.topk_id.push_back(order[j]);
                    st.topk_lp.push_back(ggml_fp32_to_fp16(lg[order[j]] - lse));
                }
                const llama_token next = order[0];   // greedy（推論時の temp 0 と合わせる）
                const bool eog = llama_vocab_is_eog(vocab, next);
                if (eog || st.n_new + 1 >= max_new) {
                    if (!eog) {
                        st.tokens.push_back(next);   // 最後の token を記録（特徴はない＝学習の入力には使わない）
                    }
                    finish_seq(r.s);
                    start_seq(r.s);
                } else {
                    st.tokens.push_back(next);
                    st.n_new++;
                    st.pending = 1;
                }
            }
            row0 += r.count;
        }
    }
    llama_batch_free(batch);
    fprintf(stderr, "all done: %d seqs, %lld tokens, %.1f s\n", finished, total_tokens, now_s());
    return 0;
}
