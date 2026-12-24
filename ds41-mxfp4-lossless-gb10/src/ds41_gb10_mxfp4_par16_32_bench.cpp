// SPDX-License-Identifier: MIT
// ============================================================================
// DS41-1214 (552B) Standalone 1x DGX Spark (128 GiB UMA, 100% REAL LOCAL NVMe)
// Pure Official 4-bit MXFP4 (96 GiB Exact CLOCK-LRU + sm_121a M=16 TC + MADV_NOHUGEPAGE)
// Parallel B=16 / B=32 Benchmark:
//   Arm 1: Single-User B=16 Parallel Sliding-Window Crossword (100% Official 4-bit MXFP4)
//   Arm 2: Multi-Sequence B=16 Parallel Batched 100% Official 4-bit Exact AR
//   Arm 3: Multi-Sequence B=32 Parallel Batched 100% Official 4-bit Exact AR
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
    int batch_size = 1;
    int total_gen_toks = 0;
    double ttft_s = 0.0;
    double dec_s = 0.0;
    double dec_tps = 0.0;
    double e2e_tps = 0.0;
    double per_seq_tps = 0.0;
    int forward_calls = 0;
    double mean_accept = 1.0;
    std::string sample_text;
};

// Single-user B-token Sliding-Window Crossword (100% Official 4-bit MXFP4, exact fixed-point lock)
BatchResult run_single_user_crossword(
    llama_context* ctx, const llama_vocab* vocab, int32_t n_vocab,
    const PromptItem& p, int B, int max_tokens) {
    BatchResult r;
    r.arm = "crossword_b" + std::to_string(B) + "_" + p.name;
    r.batch_size = B;

    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    std::vector<llama_token> ptoks = tokenize_prompt(vocab, p.formatted);
    const int32_t np = static_cast<int32_t>(ptoks.size());
    llama_batch b = llama_batch_init(512, 0, 1);

    const double t0 = now_s();
    if (!decode_seq_tokens(ctx, b, 0, ptoks, 0, false)) std::abort();
    llama_token anchor = argmax_tok(llama_get_logits_ith(ctx, np - 1), n_vocab);
    r.ttft_s = now_s() - t0;

    std::vector<llama_token> emitted;
    int32_t n_ctx = np;
    if (!llama_vocab_is_eog(vocab, anchor)) emitted.push_back(anchor);

    std::vector<llama_token> cand(static_cast<size_t>(B - 1), anchor);
    int total_accepted = 0;
    const double td0 = now_s();

    while (static_cast<int>(emitted.size()) < max_tokens && !llama_vocab_is_eog(vocab, anchor)) {
        const int rem = max_tokens - static_cast<int>(emitted.size());
        const int cur_B = std::min(B, rem + 1);
        if (cur_B <= 1) break;

        std::vector<llama_token> blk;
        blk.reserve(static_cast<size_t>(cur_B));
        blk.push_back(anchor);
        for (int i = 0; i < cur_B - 1; ++i) blk.push_back(cand[static_cast<size_t>(i)]);

        if (!decode_seq_tokens(ctx, b, 0, blk, n_ctx, true)) std::abort();
        r.forward_calls++;

        std::vector<llama_token> preds(static_cast<size_t>(cur_B));
        for (int i = 0; i < cur_B; ++i) {
            preds[static_cast<size_t>(i)] = argmax_tok(llama_get_logits_ith(ctx, i), n_vocab);
        }

        // Strict exact fixed-point lock (100% lossless greedy vs T=1!)
        int m = 0;
        while (m < cur_B - 1 && preds[static_cast<size_t>(m)] == cand[static_cast<size_t>(m)]) m++;
        const llama_token bonus = preds[static_cast<size_t>(m)];

        bool hit_eog = false;
        for (int i = 0; i < m; ++i) {
            if (static_cast<int>(emitted.size()) >= max_tokens) break;
            if (llama_vocab_is_eog(vocab, cand[static_cast<size_t>(i)])) { hit_eog = true; break; }
            emitted.push_back(cand[static_cast<size_t>(i)]);
        }
        if (!hit_eog && static_cast<int>(emitted.size()) < max_tokens) {
            if (llama_vocab_is_eog(vocab, bonus)) hit_eog = true;
            else emitted.push_back(bonus);
        }

        total_accepted += (m + 1);
        n_ctx += (m + 1);
        if (!llama_memory_seq_rm(mem, 0, n_ctx, -1)) std::abort();

        // Carry over refined suffix preds[m+1 .. cur_B-1] into next window!
        std::vector<llama_token> next_cand;
        next_cand.reserve(static_cast<size_t>(B - 1));
        for (int i = m + 1; i < cur_B; ++i) next_cand.push_back(preds[static_cast<size_t>(i)]);
        const llama_token fill = next_cand.empty() ? bonus : next_cand.back();
        while (static_cast<int>(next_cand.size()) < B - 1) next_cand.push_back(fill);
        cand = std::move(next_cand);
        anchor = bonus;
        if (hit_eog) break;
    }

    r.dec_s = std::max(now_s() - td0, 1e-6);
    r.total_gen_toks = static_cast<int>(emitted.size());
    r.dec_tps = std::max(0, r.total_gen_toks - 1) / r.dec_s;
    r.e2e_tps = static_cast<double>(r.total_gen_toks) / (r.ttft_s + r.dec_s);
    r.per_seq_tps = r.dec_tps;
    r.mean_accept = (r.forward_calls > 0) ? (static_cast<double>(total_accepted) / r.forward_calls) : 1.0;
    r.sample_text = decode_tokens(vocab, emitted);

    llama_batch_free(b);
    return r;
}

// Multi-sequence B-way parallel 100% Exact Official 4-bit MXFP4 AR
// Shares common system prefix KV via llama_memory_seq_cp for ultra-fast parallel TTFT!
BatchResult run_multi_seq_parallel(
    llama_context* ctx, const llama_vocab* vocab, int32_t n_vocab,
    const std::vector<PromptItem>& prompts, int B, int gen_steps) {
    BatchResult r;
    r.arm = "multi_seq_b" + std::to_string(B) + "_exact4b";
    r.batch_size = B;

    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);

    const std::string shared_sys = "<|im_start|>user\n";
    std::vector<llama_token> sys_toks = tokenize_prompt(vocab, shared_sys);
    const int32_t sys_len = static_cast<int32_t>(sys_toks.size());

    llama_batch b = llama_batch_init(1024, 0, B);

    const double t0 = now_s();
    // 1) Prefill shared prefix once on seq 0 and copy KV to seqs 1..B-1
    if (!decode_seq_tokens(ctx, b, 0, sys_toks, 0, false)) std::abort();
    for (int s = 1; s < B; ++s) {
        llama_memory_seq_cp(mem, 0, s, 0, sys_len);
    }

    // 2) Prefill per-sequence unique suffixes in ONE parallel batched llama_decode!
    std::vector<std::vector<llama_token>> seq_suf(static_cast<size_t>(B));
    std::vector<int32_t> seq_pos(static_cast<size_t>(B), sys_len);
    std::vector<int32_t> last_logit_idx(static_cast<size_t>(B), -1);
    int total_suf = 0;
    for (int s = 0; s < B; ++s) {
        const auto& pi = prompts[static_cast<size_t>(s) % prompts.size()];
        // Strip leading "<|im_start|>user\n"
        std::string tail = pi.formatted.substr(shared_sys.size());
        std::vector<llama_token> ft = tokenize_prompt(vocab, tail);
        if (!ft.empty() && ft[0] == llama_vocab_bos(vocab)) ft.erase(ft.begin());
        seq_suf[static_cast<size_t>(s)] = std::move(ft);
        total_suf += static_cast<int>(seq_suf[static_cast<size_t>(s)].size());
    }

    // Chunked multi-seq prefill (<= 512 tokens per batch)
    std::vector<int> suf_off(static_cast<size_t>(B), 0);
    std::vector<llama_token> cur_tok(static_cast<size_t>(B), 0);
    while (true) {
        b.n_tokens = 0;
        std::vector<std::pair<int, int>> logit_map;  // (batch_idx, seq_id)
        for (int s = 0; s < B; ++s) {
            const auto& v = seq_suf[static_cast<size_t>(s)];
            while (suf_off[static_cast<size_t>(s)] < static_cast<int>(v.size()) && b.n_tokens < 512) {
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
        if (llama_decode(ctx, b) != 0) std::abort();
        for (const auto& lm : logit_map) {
            cur_tok[static_cast<size_t>(lm.second)] = argmax_tok(llama_get_logits_ith(ctx, lm.first), n_vocab);
        }
    }
    r.ttft_s = now_s() - t0;

    std::vector<std::vector<llama_token>> gens(static_cast<size_t>(B));
    for (int s = 0; s < B; ++s) gens[static_cast<size_t>(s)].push_back(cur_tok[static_cast<size_t>(s)]);

    // 3) Parallel B-sequence decode loop (each step decodes B tokens simultaneously on sm_121a M=16 TC!)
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
        r.forward_calls++;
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
    std::string out_json = "/tmp/ds41_gb10_mxfp4_par16_32.json";
    int gen_steps = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--gen-steps" && i + 1 < argc) gen_steps = std::atoi(argv[++i]);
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

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 8192;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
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

    const std::vector<PromptItem> prompts = {
        {"ja_history", "<|im_start|>user\n日本の戦国時代における関ヶ原の戦いの年号と主要な勝敗を2文で正確に答えてください。<|im_end|>\n<|im_start|>assistant\n"},
        {"math_gsm8k", "<|im_start|>user\nA store sells notebooks for $3 each and pens for $2 each. If Maya buys 7 notebooks and 9 pens and pays with a $50 bill, how much change does she receive? Show your steps and final answer clearly.<|im_end|>\n<|im_start|>assistant\n"},
        {"code_py", "<|im_start|>user\nWrite a concise Python function `is_prime(n: int) -> bool` that handles n <= 1 and checks divisors up to sqrt(n). Return only the code.<|im_end|>\n<|im_start|>assistant\n"},
        {"ja_med", "<|im_start|>user\n高血圧の初診患者で確認すべき問診項目を3つ、簡潔に箇条書きで挙げてください。<|im_end|>\n<|im_start|>assistant\n"},
    };

    // Quick cache warm with 1 prompt
    (void)run_single_user_crossword(ctx, vocab, n_vocab, prompts[2], 16, 16);

    std::vector<BatchResult> results;

    std::printf("\n==================== ARM 1: SINGLE-USER B=16 CROSSWORD (100%% 4-BIT MXFP4) ====================\n");
    for (const auto& p : prompts) {
        BatchResult r = run_single_user_crossword(ctx, vocab, n_vocab, p, 16, 64);
        std::printf("[%s] n=%d | ttft=%.2fs | dec=%.2f t/s | E2E=%.2f t/s | calls=%d mean_acc=%.2f\n  TEXT: %s\n",
                    r.arm.c_str(), r.total_gen_toks, r.ttft_s, r.dec_tps, r.e2e_tps, r.forward_calls, r.mean_accept, r.sample_text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    std::printf("\n==================== ARM 2: MULTI-SEQ B=16 PARALLEL (100%% 4-BIT MXFP4) ====================\n");
    {
        BatchResult r = run_multi_seq_parallel(ctx, vocab, n_vocab, prompts, 16, gen_steps);
        std::printf("[%s] B=%d tot_tok=%d | ttft=%.2fs | AGG_DEC=%.2f t/s (%.2f/seq) | AGG_E2E=%.2f t/s\n  SEQ0: %s\n",
                    r.arm.c_str(), r.batch_size, r.total_gen_toks, r.ttft_s, r.dec_tps, r.per_seq_tps, r.e2e_tps, r.sample_text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    std::printf("\n==================== ARM 3: MULTI-SEQ B=32 PARALLEL (100%% 4-BIT MXFP4) ====================\n");
    {
        BatchResult r = run_multi_seq_parallel(ctx, vocab, n_vocab, prompts, 32, gen_steps);
        std::printf("[%s] B=%d tot_tok=%d | ttft=%.2fs | AGG_DEC=%.2f t/s (%.2f/seq) | AGG_E2E=%.2f t/s\n  SEQ0: %s\n",
                    r.arm.c_str(), r.batch_size, r.total_gen_toks, r.ttft_s, r.dec_tps, r.per_seq_tps, r.e2e_tps, r.sample_text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"records\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"arm\": \"" << r.arm << "\", \"batch_size\": " << r.batch_size
           << ", \"total_gen_toks\": " << r.total_gen_toks
           << ", \"ttft_s\": " << r.ttft_s << ", \"dec_s\": " << r.dec_s
           << ", \"dec_tps\": " << r.dec_tps << ", \"e2e_tps\": " << r.e2e_tps
           << ", \"per_seq_tps\": " << r.per_seq_tps << ", \"forward_calls\": " << r.forward_calls
           << ", \"mean_accept\": " << r.mean_accept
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
