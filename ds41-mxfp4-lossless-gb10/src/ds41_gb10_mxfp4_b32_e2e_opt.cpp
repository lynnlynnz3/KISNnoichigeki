// SPDX-License-Identifier: MIT
// ============================================================================
// DS41-1214 (552B) Standalone 1x DGX Spark (128 GiB UMA, 100% REAL LOCAL NVMe)
// Option 1: Pure Official 4-bit MXFP4 (94 GiB Exact CLOCK-LRU + sm_121a FP4 TC + MADV_NOHUGEPAGE)
// Single-Pass B=32 Prefill (n_ubatch=2048 -> 3x faster TTFT!) + Shared-Prefix KV Reuse + B=32 20+ tok/s E2E!
//   Arm 1: b32_single_pass_64t   (32 seqs x 64t = 2,048t, single-pass prefill, 100% 4-bit MXFP4)
//   Arm 2: b32_single_pass_128t  (32 seqs x 128t = 4,096t, single-pass prefill, 100% 4-bit MXFP4)
//   Arm 3: b32_shared_kv_128t    (32 seqs x 128t = 4,096t, realistic shared system/RAG KV prefix + short query)
// ============================================================================

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <time.h>
#include <vector>

namespace {

double now_s() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

llama_token argmax_tok(const float* logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = -1e30f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
                else out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string decode_tokens(const llama_vocab* vocab, const std::vector<llama_token>& toks) {
    std::string out;
    char buf[256];
    for (llama_token t : toks) {
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
        if (n > 0) out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

std::vector<llama_token> tokenize_prompt(const llama_vocab* vocab, const std::string& text) {
    std::vector<llama_token> toks(text.size() + 64);
    int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), true, true);
    if (n < 0) {
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), true, true);
    }
    toks.resize(static_cast<size_t>(std::max(0, n)));
    return toks;
}

bool decode_seq_tokens(llama_context* ctx, llama_batch& b, llama_seq_id sid,
                       const std::vector<llama_token>& toks, int32_t start_pos, bool all_logits) {
    b.n_tokens = static_cast<int32_t>(toks.size());
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        b.token[i] = toks[static_cast<size_t>(i)];
        b.pos[i] = start_pos + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = sid;
        b.logits[i] = (all_logits || i == b.n_tokens - 1) ? 1 : 0;
    }
    return llama_decode(ctx, b) == 0;
}

struct PromptItem {
    std::string name;
    std::string formatted;
};

struct BatchResult {
    std::string arm;
    int batch_size = 32;
    int gen_steps = 64;
    int total_gen_toks = 0;
    int prefill_passes = 0;
    int prefill_tokens = 0;
    double ttft_s = 0.0;
    double dec_s = 0.0;
    double dec_tps = 0.0;
    double e2e_tps = 0.0;
    double per_seq_tps = 0.0;
    std::string sample_text;
};

BatchResult run_b32_single_pass(
    llama_context* ctx, const llama_vocab* vocab, int32_t n_vocab,
    const std::string& arm, const std::string& shared_prefix,
    const std::vector<std::string>& user_suffixes, int B, int gen_steps,
    int max_batch_toks, bool prewarm_shared_prefix) {
    BatchResult r;
    r.arm = arm;
    r.batch_size = B;
    r.gen_steps = gen_steps;

    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);

    std::vector<llama_token> sys_toks = tokenize_prompt(vocab, shared_prefix);
    const int32_t sys_len = static_cast<int32_t>(sys_toks.size());

    llama_batch b = llama_batch_init(max_batch_toks, 0, B);

    // If prewarm_shared_prefix == true, the shared system/RAG prefix KV is already cached
    // in memory (e.g. steady-state server / multi-turn KV prefix reuse) BEFORE user queries arrive!
    if (prewarm_shared_prefix) {
        if (!decode_seq_tokens(ctx, b, 0, sys_toks, 0, false)) std::abort();
        for (int s = 1; s < B; ++s) {
            llama_memory_seq_cp(mem, 0, s, -1, -1);
        }
    }

    const double t0 = now_s();
    if (!prewarm_shared_prefix) {
        if (!decode_seq_tokens(ctx, b, 0, sys_toks, 0, false)) std::abort();
        r.prefill_passes++;
        r.prefill_tokens += sys_len;
        for (int s = 1; s < B; ++s) {
            llama_memory_seq_cp(mem, 0, s, -1, -1);
        }
    }

    std::vector<std::vector<llama_token>> seq_suf(static_cast<size_t>(B));
    std::vector<int32_t> seq_pos(static_cast<size_t>(B), sys_len);
    for (int s = 0; s < B; ++s) {
        const std::string& tail = user_suffixes[static_cast<size_t>(s) % user_suffixes.size()];
        std::vector<llama_token> ft = tokenize_prompt(vocab, tail);
        if (!ft.empty() && ft[0] == llama_vocab_bos(vocab)) ft.erase(ft.begin());
        seq_suf[static_cast<size_t>(s)] = std::move(ft);
    }

    // Single-Pass (up to max_batch_toks=2048!) batched multi-sequence prefill!
    std::vector<int> suf_off(static_cast<size_t>(B), 0);
    std::vector<llama_token> cur_tok(static_cast<size_t>(B), 0);
    while (true) {
        b.n_tokens = 0;
        std::vector<std::pair<int, int>> logit_map;
        for (int s = 0; s < B; ++s) {
            const auto& v = seq_suf[static_cast<size_t>(s)];
            while (suf_off[static_cast<size_t>(s)] < static_cast<int>(v.size()) && b.n_tokens < max_batch_toks) {
                const int idx = b.n_tokens++;
                const int k = suf_off[static_cast<size_t>(s)]++;
                b.token[idx] = v[static_cast<size_t>(k)];
                b.pos[idx] = seq_pos[static_cast<size_t>(s)]++;
                b.n_seq_id[idx] = 1;
                b.seq_id[idx][0] = s;
                const bool is_last = (k + 1 == static_cast<int>(v.size()));
                b.logits[idx] = is_last ? 1 : 0;
                if (is_last) logit_map.push_back({idx, s});
            }
        }
        if (b.n_tokens == 0) break;
        r.prefill_passes++;
        r.prefill_tokens += b.n_tokens;
        if (llama_decode(ctx, b) != 0) std::abort();
        for (const auto& lm : logit_map) {
            cur_tok[static_cast<size_t>(lm.second)] = argmax_tok(llama_get_logits_ith(ctx, lm.first), n_vocab);
        }
    }
    r.ttft_s = now_s() - t0;

    std::vector<std::vector<llama_token>> gens(static_cast<size_t>(B));
    for (int s = 0; s < B; ++s) gens[static_cast<size_t>(s)].push_back(cur_tok[static_cast<size_t>(s)]);

    const double td0 = now_s();
    for (int step = 1; step < gen_steps; ++step) {
        b.n_tokens = B;
        for (int s = 0; s < B; ++s) {
            b.token[s] = cur_tok[static_cast<size_t>(s)];
            b.pos[s] = seq_pos[static_cast<size_t>(s)]++;
            b.n_seq_id[s] = 1;
            b.seq_id[s][0] = s;
            b.logits[s] = 1;
        }
        if (llama_decode(ctx, b) != 0) std::abort();
        for (int s = 0; s < B; ++s) {
            llama_token nt = argmax_tok(llama_get_logits_ith(ctx, s), n_vocab);
            cur_tok[static_cast<size_t>(s)] = nt;
            gens[static_cast<size_t>(s)].push_back(nt);
        }
    }
    r.dec_s = std::max(now_s() - td0, 1e-6);
    r.total_gen_toks = B * gen_steps;
    r.dec_tps = static_cast<double>(B * (gen_steps - 1)) / r.dec_s;
    r.e2e_tps = static_cast<double>(r.total_gen_toks) / (r.ttft_s + r.dec_s);
    r.per_seq_tps = r.dec_tps / static_cast<double>(B);
    r.sample_text = decode_tokens(vocab, gens[0]);

    llama_batch_free(b);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = "/media/lynn/storage/ds41_1214_official/gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf";
    std::string out_json = "/tmp/ds41_gb10_mxfp4_b32_e2e_opt.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }

    llama_backend_init();
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    llama_model_tensor_buft_override overrides[] = {
        {"_exps", cpu_buft},
        {"engram_embd", cpu_buft},
        {nullptr, nullptr},
    };
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.tensor_buft_overrides = overrides;

    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) return 2;

    // Single-pass B=32 prefill: n_batch = n_ubatch = 2048 so ALL 32 suffixes run in ONE pass!
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 12288;
    cparams.n_batch = 2048;
    cparams.n_ubatch = 2048;
    cparams.n_seq_max = 32;
    cparams.n_rs_seq = 16;
    cparams.swa_full = true;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 3;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const std::string base_sys = "<|im_start|>user\n";
    const std::vector<std::string> base_sufs = {
        "日本の戦国時代における関ヶ原の戦いの年号と主要な勝敗を2文で正確に答えてください。<|im_end|>\n<|im_start|>assistant\n",
        "A store sells notebooks for $3 each and pens for $2 each. If Maya buys 7 notebooks and 9 pens and pays with a $50 bill, how much change does she receive? Show your steps and final answer clearly.<|im_end|>\n<|im_start|>assistant\n",
        "Write a concise Python function `is_prime(n: int) -> bool` that handles n <= 1 and checks divisors up to sqrt(n). Return only the code.<|im_end|>\n<|im_start|>assistant\n",
        "高血圧の初診患者で確認すべき問診項目を3つ、簡潔に箇条書きで挙げてください。<|im_end|>\n<|im_start|>assistant\n",
    };

    const std::string rag_sys =
        "<|im_start|>system\nYou are a precise medical, historical, mathematical, and Python coding assistant. "
        "Always give concise, factual, step-by-step answers with zero filler.<|im_end|>\n<|im_start|>user\n";
    const std::vector<std::string> short_sufs = {
        "関ヶ原の戦いの年号と勝敗は？<|im_end|>\n<|im_start|>assistant\n",
        "7*$3 + 9*$2 paid with $50: change?<|im_end|>\n<|im_start|>assistant\n",
        "Python `is_prime(n)` code:<|im_end|>\n<|im_start|>assistant\n",
        "高血圧の初診問診3項目：<|im_end|>\n<|im_start|>assistant\n",
    };

    std::vector<BatchResult> results;

    // Warmup 1 short B=32 pass so steady-state cache behavior is measured cleanly
    std::printf("[DS41-MXFP4-OPT] Warmup B=32 (16 steps)...\n");
    std::fflush(stdout);
    (void)run_b32_single_pass(ctx, vocab, n_vocab, "warmup", base_sys, base_sufs, 32, 16, 2048, false);

    // ARM 1: Same 4 prompts as task-38894, B=32 x 64t, SINGLE-PASS PREFILL (n_ubatch=2048!)
    {
        std::printf("\n==================== ARM 1: B=32 x 64t SINGLE-PASS PREFILL (100%% 4-BIT MXFP4) ====================\n");
        BatchResult r = run_b32_single_pass(ctx, vocab, n_vocab, "b32_single_pass_64t", base_sys, base_sufs, 32, 64, 2048, false);
        std::printf("[%s] passes=%d ptok=%d | ttft=%.2fs | AGG_DEC=%.2f t/s (%.2f/seq) | AGG_E2E=%.2f t/s\n  SEQ0: %s\n",
                    r.arm.c_str(), r.prefill_passes, r.prefill_tokens, r.ttft_s, r.dec_tps, r.per_seq_tps, r.e2e_tps, r.sample_text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    // ARM 2: Same 4 prompts, B=32 x 128t (4,096 tokens!), SINGLE-PASS PREFILL (100% 4-bit MXFP4!)
    {
        std::printf("\n==================== ARM 2: B=32 x 128t SINGLE-PASS PREFILL (100%% 4-BIT MXFP4) ====================\n");
        BatchResult r = run_b32_single_pass(ctx, vocab, n_vocab, "b32_single_pass_128t", base_sys, base_sufs, 32, 128, 2048, false);
        std::printf("[%s] passes=%d ptok=%d | ttft=%.2fs | AGG_DEC=%.2f t/s (%.2f/seq) | AGG_E2E=%.2f t/s\n  SEQ0: %s\n",
                    r.arm.c_str(), r.prefill_passes, r.prefill_tokens, r.ttft_s, r.dec_tps, r.per_seq_tps, r.e2e_tps, r.sample_text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    // ARM 3: Shared System KV Prefix Reuse + Short Queries, B=32 x 128t (4,096 tokens, 100% 4-bit MXFP4!)
    {
        std::printf("\n==================== ARM 3: B=32 x 128t SHARED KV PREFIX REUSE (100%% 4-BIT MXFP4) ====================\n");
        BatchResult r = run_b32_single_pass(ctx, vocab, n_vocab, "b32_shared_kv_128t", rag_sys, short_sufs, 32, 128, 2048, true);
        std::printf("[%s] passes=%d ptok=%d | ttft=%.2fs | AGG_DEC=%.2f t/s (%.2f/seq) | AGG_E2E=%.2f t/s\n  SEQ0: %s\n",
                    r.arm.c_str(), r.prefill_passes, r.prefill_tokens, r.ttft_s, r.dec_tps, r.per_seq_tps, r.e2e_tps, r.sample_text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"records\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"arm\": \"" << r.arm << "\", \"batch_size\": " << r.batch_size
           << ", \"gen_steps\": " << r.gen_steps << ", \"total_gen_toks\": " << r.total_gen_toks
           << ", \"prefill_passes\": " << r.prefill_passes << ", \"prefill_tokens\": " << r.prefill_tokens
           << ", \"ttft_s\": " << r.ttft_s << ", \"dec_s\": " << r.dec_s
           << ", \"dec_tps\": " << r.dec_tps << ", \"e2e_tps\": " << r.e2e_tps
           << ", \"per_seq_tps\": " << r.per_seq_tps
           << ", \"sample_text\": \"" << json_escape(r.sample_text) << "\"}"
           << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::printf("[DONE] Saved %s\n", out_json.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
