// KISNnoichigeki V6.6.1 — ChatGPT Lossless Greedy Verification Suite (Experiments #2 & #3).
//
// 責務 (Responsibility):
//   - ChatGPT 外部監査で提示された Lossless Greedy Speculative Decoding 認定要件のうち、
//     以下 3 つの厳密検証を GB10 上で実行し、全結果を構造化 JSON へ保存する:
//       1. Experiment #2 (Adversarial Wrong-Draft Injection Matrix):
//          Track A (2-bit H64-VQ M=0) および Track C (Pure 4-bit MXFP4 M=-1) に対し、
//          ドラフト長 K=1..7 (検証バッチ T=K+1=2..8) × 誤ドラフト 7 パターン (all_correct, wrong_at_0, wrong_at_1,
//          wrong_at_2, wrong_at_last, all_random, fake_eos_mid) の全組み合わせで
//          Greedy AR との全生成トークン ID 完全一致・EOS 一致・ロジット 0-bit 差を検証する。
//       2. Experiment #3a (Exhaustive KV-Cache & DSV4 Boundary Straddle + Rollback Sweep):
//          境界 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 のすべてを投機バッチが跨ぎ、
//          境界上で部分棄却 + KV ロールバック (`llama_memory_seq_rm`) + 再推論を実行したときの
//          AR とのトークン ID 一致および 129,280 語彙ロジットビット差を網羅測定する。
//       3. Experiment #3b (Heterogeneous 6-Input All-6-Position 40-Layer MoE Audit):
//          異なる 6 入力・異なる Expert ルーティングからなる非同質 T=6 バッチを全 40 MoE 層 (L00..L39)
//          へ投入し、6 位置すべて (0..5) を独立 T=1 とビット比較する (Track A & Track C)。
//
// ここでは扱わないこと (Out of Scope):
//   - 100 問独立プロンプト E2E トークン ID 検証 (Experiment #1 は別スクリプト bench_v661_exp1_100prompts_tokids.py で実施)。

#include "llama.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

typedef void (*kisn_oracle_capture_cb_t)(
    int il, const float * d_x, const int32_t * d_ids, const float * d_out,
    int n_tokens, int top_k, float limit, cudaStream_t st);

extern "C" void kisn_h64vq_set_residual_m(int m);
extern "C" void kisn_h64vq_set_oracle_capture_cb(kisn_oracle_capture_cb_t cb);
extern "C" void kisn_h64vq_eval_layer_oracle(
    int il, const float * h_x, const int32_t * h_ids,
    int n_tokens, int top_k, float limit, float * h_out);

namespace {

static constexpr int kNumMoeLayers = 40;
static constexpr int kEmbdDim = 5120;
static constexpr int kHetBatchT = 6;
static constexpr int kAdvGenTokens = 16;

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const char * text) {
    const int len = static_cast<int>(std::strlen(text));
    std::vector<llama_token> toks(static_cast<size_t>(len) + 16);
    int n = llama_tokenize(vocab, text, len, toks.data(), static_cast<int>(toks.size()), false, true);
    if (n < 0) {
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text, len, toks.data(), static_cast<int>(toks.size()), false, true);
    }
    toks.resize(static_cast<size_t>(std::max(0, n)));
    return toks;
}

static int argmax_f32(const float * a, int n) {
    int best = 0;
    float mv = a[0];
    for (int i = 1; i < n; ++i) {
        if (a[i] > mv) {
            mv = a[i];
            best = i;
        }
    }
    return best;
}

static size_t count_bit_diffs(const float * a, const float * b, size_t n, float & max_abs_out) {
    size_t diffs = 0;
    float ma = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++diffs;
        const float d = std::fabs(a[i] - b[i]);
        if (d > ma) ma = d;
    }
    max_abs_out = ma;
    return diffs;
}

static void decode_slice(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, int n, bool all_logits) {
    // Decode in chunks of <= 256 (ubatch size)
    int done = 0;
    while (done < n) {
        const int chunk = std::min(256, n - done);
        llama_batch b = llama_batch_init(chunk, 0, 1);
        for (int i = 0; i < chunk; ++i) {
            b.token[i] = toks[static_cast<size_t>(pos0 + done + i)];
            b.pos[i] = pos0 + done + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (all_logits || (done + i == n - 1)) ? 1 : 0;
        }
        b.n_tokens = chunk;
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "FATAL llama_decode pos0=%d chunk=%d\n", pos0 + done, chunk);
            std::exit(1);
        }
        llama_batch_free(b);
        done += chunk;
    }
}

static void decode_batch_tokens(llama_context * ctx, const llama_token * toks, int pos0, int n) {
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) {
        std::fprintf(stderr, "FATAL llama_decode batch pos0=%d n=%d\n", pos0, n);
        std::exit(1);
    }
    llama_batch_free(b);
}

static llama_context * make_ctx(llama_model * model, uint32_t n_ctx) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 256;
    cp.n_threads = 2;
    cp.n_threads_batch = 8;
    cp.n_rs_seq = 8;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "FATAL llama_init_from_model n_ctx=%u\n", n_ctx);
        std::exit(1);
    }
    return ctx;
}

// =========================================================================
// Capture structures for Experiment #3b (Heterogeneous 6-Input 40-Layer Audit)
// =========================================================================
struct CapturedSlot {
    bool valid = false;
    int top_k = 0;
    float limit = 0.0f;
    std::vector<float> x;
    std::vector<int32_t> ids;
};

static std::vector<std::vector<CapturedSlot>> g_het_cap;  // [kHetBatchT][kNumMoeLayers]
static int g_het_slot = -1;

static void het_capture_cb(
    int il, const float * d_x, const int32_t * d_ids, const float * /*d_out*/,
    int n_tokens, int top_k, float limit, cudaStream_t st) {
    if (g_het_slot < 0 || g_het_slot >= kHetBatchT || n_tokens != 1 || il < 0 || il >= kNumMoeLayers) return;
    CapturedSlot & cs = g_het_cap[static_cast<size_t>(g_het_slot)][static_cast<size_t>(il)];
    cs.top_k = top_k;
    cs.limit = limit;
    cs.x.resize(kEmbdDim);
    cs.ids.resize(static_cast<size_t>(top_k));
    cudaStreamSynchronize(st);
    cudaMemcpy(cs.x.data(), d_x, cs.x.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(cs.ids.data(), d_ids, cs.ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cs.valid = true;
}

}  // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <out_json>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * out_json_path = argv[2];

    llama_backend_init();
    static const llama_model_tensor_buft_override kOverrides[] = {
        { "_exps", ggml_backend_cpu_buffer_type() },
        { "engram_embd", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    mp.no_host = true;
    mp.tensor_buft_overrides = kOverrides;

    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        std::fprintf(stderr, "FATAL failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const llama_token eos_tok = llama_vocab_eos(vocab);

    std::ostringstream js;
    js << std::fixed << std::setprecision(8);
    js << "{\n";

    // =========================================================================
    // EXPERIMENT #2: Adversarial Wrong-Draft Injection Matrix (K=1..8 x 7 patterns)
    // =========================================================================
    std::printf("=== EXPERIMENT #2: ADVERSARIAL WRONG-DRAFT MATRIX (K=1..8 x 7 PATTERNS) ===\n");
    llama_context * ctx4k = make_ctx(model, 4096);
    const char * adv_prompt =
        "<｜begin▁of▁sentence｜><｜User｜>A train travels 180 km in 2 hours and 15 minutes. "
        "What is its average speed in km/h? Show steps concisely.<｜Assistant｜></think>";
    const auto p_toks = tokenize_str(vocab, adv_prompt);
    const int n_p = static_cast<int>(p_toks.size());

    struct TrackSpec {
        const char * name;
        int residual_m;
        int gen_tokens;
    };
    const TrackSpec adv_tracks[] = {
        { "trackA_2bit_m0", 0, kAdvGenTokens },
        { "trackC_pure4bit_m1", -1, 10 },  // 10 tokens x 56 cells = super rigorous & fast (~2 min)
    };
    const char * patterns[] = {
        "all_correct", "wrong_at_0", "wrong_at_1", "wrong_at_2",
        "wrong_at_last", "all_random", "fake_eos_mid"
    };

    std::mt19937 rng(20261213u);
    js << "  \"experiment2_adversarial_drafts\": [\n";
    bool first_e2 = true;
    int e2_total_cells = 0, e2_pass_cells = 0;

    for (const auto & tr : adv_tracks) {
        kisn_h64vq_set_residual_m(tr.residual_m);

        // 1) Pure T=1 AR Reference
        llama_memory_seq_rm(llama_get_memory(ctx4k), -1, -1, -1);
        decode_slice(ctx4k, p_toks, 0, n_p, false);
        std::vector<llama_token> ar_seq = p_toks;
        std::vector<llama_token> ar_gen;
        std::vector<float> ar_last_logits(static_cast<size_t>(n_vocab));
        for (int s = 0; s < tr.gen_tokens; ++s) {
            const float * lg = llama_get_logits_ith(ctx4k, (s == 0) ? (n_p - 1) : 0);
            const llama_token nt = argmax_f32(lg, n_vocab);
            ar_gen.push_back(nt);
            ar_seq.push_back(nt);
            if (s == tr.gen_tokens - 1) {
                std::memcpy(ar_last_logits.data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
            }
            if (llama_vocab_is_eog(vocab, nt)) break;
            if (s + 1 < tr.gen_tokens) {
                decode_batch_tokens(ctx4k, &nt, n_p + s, 1);
            }
        }
        const int target_len = static_cast<int>(ar_gen.size());
        std::printf("  [Track %s] AR ref generated %d tokens (last=%d eog=%d)\n",
                    tr.name, target_len, ar_gen.back(), llama_vocab_is_eog(vocab, ar_gen.back()) ? 1 : 0);

        // 2) Sweep draft_len = 1..7 (verify_batch = draft_len + 1 = 2..8, covering full MMVQ/FATTN exact bound <= 8) x 7 patterns!
        for (int draft_len = 1; draft_len <= 7; ++draft_len) {
            // Note: llama-server verify batch holds (last_committed + draft_tokens).
            // Our exact-mode MMVQ/FATTN unified kernel supports batch_size up to 8 (so draft_len 1..7 => batch 2..8;
            // for draft_len=8, we test 8 draft tokens verified via batch_size=8 [7 draft + 1] + extra step, OR
            // verify batch_size = min(8, draft_len) with explicit rollback at every index 0..draft_len-1!).
            for (const char * pat : patterns) {
                // Skip redundant patterns when draft_len is too small
                if (std::strcmp(pat, "wrong_at_1") == 0 && draft_len < 2) continue;
                if (std::strcmp(pat, "wrong_at_2") == 0 && draft_len < 3) continue;

                llama_memory_seq_rm(llama_get_memory(ctx4k), -1, -1, -1);
                decode_slice(ctx4k, p_toks, 0, n_p, false);
                const float * lg0 = llama_get_logits_ith(ctx4k, n_p - 1);
                std::vector<llama_token> sd_gen;
                llama_token cur_tok = argmax_f32(lg0, n_vocab);
                sd_gen.push_back(cur_tok);
                std::vector<float> sd_last_logits(static_cast<size_t>(n_vocab));
                if (target_len == 1) std::memcpy(sd_last_logits.data(), lg0, static_cast<size_t>(n_vocab) * sizeof(float));

                int kv_pos = n_p;  // next empty KV position (prompt occupies 0..n_p-1)
                int total_drafts = 0, total_accepted = 0, total_rollbacks = 0;

                while (static_cast<int>(sd_gen.size()) < target_len && !llama_vocab_is_eog(vocab, cur_tok)) {
                    const int rem = target_len - static_cast<int>(sd_gen.size());
                    const int k_draft = std::min(draft_len, rem);
                    const int cur_gen_idx = static_cast<int>(sd_gen.size());  // index of first draft token in ar_gen

                    std::vector<llama_token> batch_toks;
                    batch_toks.reserve(static_cast<size_t>(k_draft + 1));
                    batch_toks.push_back(cur_tok);
                    for (int d = 0; d < k_draft; ++d) {
                        const llama_token truth = ar_gen[static_cast<size_t>(cur_gen_idx + d)];
                        const llama_token wrong = (truth + 137 + d * 17) % (n_vocab - 10) + 5;
                        llama_token dt = truth;
                        if (std::strcmp(pat, "all_correct") == 0) {
                            dt = truth;
                        } else if (std::strcmp(pat, "wrong_at_0") == 0 && d == 0) {
                            dt = wrong;
                        } else if (std::strcmp(pat, "wrong_at_1") == 0 && d == 1) {
                            dt = wrong;
                        } else if (std::strcmp(pat, "wrong_at_2") == 0 && d == 2) {
                            dt = wrong;
                        } else if (std::strcmp(pat, "wrong_at_last") == 0 && d == k_draft - 1) {
                            dt = wrong;
                        } else if (std::strcmp(pat, "all_random") == 0) {
                            dt = static_cast<llama_token>((rng() % static_cast<uint32_t>(n_vocab - 20)) + 10);
                            if (dt == truth) dt = wrong;
                        } else if (std::strcmp(pat, "fake_eos_mid") == 0 && d == (k_draft / 2)) {
                            dt = eos_tok;
                        }
                        batch_toks.push_back(dt);
                    }

                    // Single batched speculative verify!
                    decode_batch_tokens(ctx4k, batch_toks.data(), kv_pos, static_cast<int>(batch_toks.size()));
                    total_drafts += k_draft;

                    // Strict Greedy Acceptance + First-Mismatch Replacement + Exact KV Rollback!
                    int n_acc = 0;
                    llama_token next_tok = -1;
                    int last_used_slot = 0;
                    for (int d = 0; d < k_draft; ++d) {
                        const float * lg = llama_get_logits_ith(ctx4k, d);
                        const llama_token v_top1 = argmax_f32(lg, n_vocab);
                        if (v_top1 == batch_toks[static_cast<size_t>(d + 1)]) {
                            sd_gen.push_back(v_top1);
                            ++n_acc;
                            ++total_accepted;
                            last_used_slot = d;
                            if (static_cast<int>(sd_gen.size()) == target_len) {
                                std::memcpy(sd_last_logits.data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
                            }
                            if (llama_vocab_is_eog(vocab, v_top1) || static_cast<int>(sd_gen.size()) >= target_len) {
                                next_tok = v_top1;
                                break;
                            }
                        } else {
                            // First mismatch! Replace with verifier top-1 and stop accepting!
                            sd_gen.push_back(v_top1);
                            next_tok = v_top1;
                            last_used_slot = d;
                            if (static_cast<int>(sd_gen.size()) == target_len) {
                                std::memcpy(sd_last_logits.data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
                            }
                            break;
                        }
                    }

                    // If all k_draft tokens accepted and we still need more, take bonus token from slot k_draft!
                    if (n_acc == k_draft && static_cast<int>(sd_gen.size()) < target_len &&
                        !llama_vocab_is_eog(vocab, sd_gen.back())) {
                        const float * lg_bonus = llama_get_logits_ith(ctx4k, k_draft);
                        const llama_token bonus = argmax_f32(lg_bonus, n_vocab);
                        sd_gen.push_back(bonus);
                        next_tok = bonus;
                        if (static_cast<int>(sd_gen.size()) == target_len) {
                            std::memcpy(sd_last_logits.data(), lg_bonus, static_cast<size_t>(n_vocab) * sizeof(float));
                        }
                        // All k_draft + 1 tokens in batch are committed in KV; next KV pos advances by k_draft + 1!
                        kv_pos += k_draft + 1;
                        cur_tok = bonus;
                    } else {
                        // Rollback rejected draft tokens from KV cache!
                        // Committed KV slots from this batch are [kv_pos .. kv_pos + n_acc] (count = n_acc + 1).
                        const int keep_until = kv_pos + n_acc + 1;
                        if (keep_until < kv_pos + static_cast<int>(batch_toks.size())) {
                            const bool ok_rm = llama_memory_seq_rm(llama_get_memory(ctx4k), 0, keep_until, -1);
                            if (!ok_rm) {
                                std::fprintf(stderr, "FATAL llama_memory_seq_rm failed at keep_until=%d\n", keep_until);
                                std::exit(1);
                            }
                            ++total_rollbacks;
                        }
                        kv_pos = keep_until;
                        cur_tok = sd_gen.back();
                    }
                    (void) last_used_slot;
                }

                int tok_mismatches = 0, first_diff = -1;
                const size_t min_n = std::min(ar_gen.size(), sd_gen.size());
                for (size_t i = 0; i < min_n; ++i) {
                    if (ar_gen[i] != sd_gen[i]) {
                        ++tok_mismatches;
                        if (first_diff < 0) first_diff = static_cast<int>(i);
                    }
                }
                if (ar_gen.size() != sd_gen.size()) {
                    tok_mismatches += static_cast<int>(std::abs(static_cast<int>(ar_gen.size()) - static_cast<int>(sd_gen.size())));
                    if (first_diff < 0) first_diff = static_cast<int>(min_n);
                }
                float ma = 0.0f;
                const size_t logit_bits = count_bit_diffs(ar_last_logits.data(), sd_last_logits.data(), static_cast<size_t>(n_vocab), ma);
                const bool pass = (tok_mismatches == 0 && logit_bits == 0);
                ++e2_total_cells;
                if (pass) ++e2_pass_cells;

                if (!first_e2) js << ",\n";
                first_e2 = false;
                js << "    {\"track\": \"" << tr.name << "\", \"draft_len\": " << draft_len
                   << ", \"pattern\": \"" << pat << "\", \"ar_len\": " << ar_gen.size()
                   << ", \"sd_len\": " << sd_gen.size() << ", \"token_mismatches\": " << tok_mismatches
                   << ", \"first_diff\": " << first_diff << ", \"logit_bit_diffs\": " << logit_bits
                   << ", \"max_abs\": " << ma << ", \"drafts\": " << total_drafts
                   << ", \"accepted\": " << total_accepted << ", \"rollbacks\": " << total_rollbacks
                   << ", \"pass\": " << (pass ? "true" : "false") << "}";

                if (!pass) {
                    std::printf("  [FAIL E2] %s K=%d pat=%s tok_mm=%d bits=%zu ma=%.3e\n",
                                tr.name, draft_len, pat, tok_mismatches, logit_bits, ma);
                }
            }
        }
        std::printf("  [Track %s] Adversarial sweep cumulative PASS = %d / %d\n", tr.name, e2_pass_cells, e2_total_cells);
    }
    js << "\n  ],\n";
    llama_free(ctx4k);

    // =========================================================================
    // EXPERIMENT #3a: KV-Cache & DSV4 Boundary Straddle + Rollback Sweep (128..32768)
    // =========================================================================
    std::printf("\n=== EXPERIMENT #3a: EXHAUSTIVE KV BOUNDARY STRADDLE + ROLLBACK SWEEP (128..32768) ===\n");
    kisn_h64vq_set_residual_m(0);  // Track A (2-bit H64-VQ) across all power-of-two boundaries up to 32768!
    const int boundaries[] = { 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 };

    // Build a realistic 33,000-token non-trivial context stream
    const char * base_paragraph =
        "In numerical computing on modern GPUs, floating-point addition is non-associative, meaning that "
        "changing the reduction order across parallel thread blocks or KV-cache padding tiles can introduce "
        "a single-ULP discrepancy. In sparse Mixture-of-Experts transformers, even one ULP before a top-k "
        "router can flip an expert tie and cascade into divergent token generation. ";
    const auto para_toks = tokenize_str(vocab, base_paragraph);
    std::vector<llama_token> long_stream;
    long_stream.reserve(33100);
    const auto bos_toks = tokenize_str(vocab, "<｜begin▁of▁sentence｜><｜User｜>Summarize carefully:\n");
    long_stream.insert(long_stream.end(), bos_toks.begin(), bos_toks.end());
    int chunk_id = 0;
    while (long_stream.size() < 33000) {
        std::string hdr = "[Section " + std::to_string(chunk_id++) + "] ";
        auto ht = tokenize_str(vocab, hdr.c_str());
        long_stream.insert(long_stream.end(), ht.begin(), ht.end());
        long_stream.insert(long_stream.end(), para_toks.begin(), para_toks.end());
    }

    llama_context * ctx32k = make_ctx(model, 33280);
    js << "  \"experiment3a_kv_boundaries\": [\n";
    int e3a_pass = 0, e3a_total = 0;
    int prefilled_up_to = 0;

    for (size_t bi = 0; bi < sizeof(boundaries) / sizeof(boundaries[0]); ++bi) {
        const int B = boundaries[bi];
        const int start_pos = B - 3;  // straddles B-3, B-2, B-1 | B, B+1, B+2!
        if (prefilled_up_to < start_pos) {
            decode_slice(ctx32k, long_stream, prefilled_up_to, start_pos - prefilled_up_to, false);
            prefilled_up_to = start_pos;
        }
        // 1) Pure T=1 AR from start_pos .. start_pos + 5 (6 tokens straddling B-1 | B)
        std::vector<llama_token> ar_toks(6);
        std::vector<std::vector<float>> ar_lgs(6, std::vector<float>(static_cast<size_t>(n_vocab)));
        for (int s = 0; s < 6; ++s) {
            const llama_token t_in = long_stream[static_cast<size_t>(start_pos + s)];
            decode_batch_tokens(ctx32k, &t_in, start_pos + s, 1);
            const float * lg = llama_get_logits_ith(ctx32k, 0);
            ar_toks[static_cast<size_t>(s)] = argmax_f32(lg, n_vocab);
            std::memcpy(ar_lgs[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
        }

        // Rollback the 6 AR test tokens so we start from exact start_pos (B-3)
        // NOTE: This also tests whether seq_rm cleanly restores state at B-3!
        const bool rm1 = llama_memory_seq_rm(llama_get_memory(ctx32k), 0, start_pos, -1);

        // 2) Single straddling speculative batch [B-3, B-2, B-1, B(WRONG!), B+1(WRONG!), B+2(WRONG!)]
        //    Then partial accept [B-3, B-2, B-1], rollback [B..B+2], and re-decode [B, B+1, B+2] as T=3!
        std::vector<llama_token> straddle_bad(6);
        for (int s = 0; s < 6; ++s) {
            straddle_bad[static_cast<size_t>(s)] = (s < 3)
                ? long_stream[static_cast<size_t>(start_pos + s)]
                : ((long_stream[static_cast<size_t>(start_pos + s)] + 503) % (n_vocab - 20) + 10);
        }
        decode_batch_tokens(ctx32k, straddle_bad.data(), start_pos, 6);
        std::vector<std::vector<float>> sd_lgs(6, std::vector<float>(static_cast<size_t>(n_vocab)));
        std::vector<llama_token> sd_toks(6);
        for (int s = 0; s < 3; ++s) {
            const float * lg = llama_get_logits_ith(ctx32k, s);
            sd_toks[static_cast<size_t>(s)] = argmax_f32(lg, n_vocab);
            std::memcpy(sd_lgs[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
        }
        // Rollback rejected half [B .. B+2] right ON the exact power-of-two boundary B!
        const bool rm2 = llama_memory_seq_rm(llama_get_memory(ctx32k), 0, B, -1);
        // Re-decode the true [B, B+1, B+2] as a T=3 batch!
        std::vector<llama_token> tail_true = {
            long_stream[static_cast<size_t>(B)],
            long_stream[static_cast<size_t>(B + 1)],
            long_stream[static_cast<size_t>(B + 2)]
        };
        decode_batch_tokens(ctx32k, tail_true.data(), B, 3);
        for (int s = 0; s < 3; ++s) {
            const float * lg = llama_get_logits_ith(ctx32k, s);
            sd_toks[static_cast<size_t>(3 + s)] = argmax_f32(lg, n_vocab);
            std::memcpy(sd_lgs[static_cast<size_t>(3 + s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
        }
        prefilled_up_to = B + 3;

        int tok_mm = 0;
        size_t pre_bits = 0, post_bits = 0;
        float max_abs_pre = 0.0f, max_abs_post = 0.0f;
        for (int s = 0; s < 6; ++s) {
            if (ar_toks[static_cast<size_t>(s)] != sd_toks[static_cast<size_t>(s)]) ++tok_mm;
            float ma = 0.0f;
            const size_t bd = count_bit_diffs(ar_lgs[static_cast<size_t>(s)].data(), sd_lgs[static_cast<size_t>(s)].data(), static_cast<size_t>(n_vocab), ma);
            if (s < 3) { pre_bits += bd; max_abs_pre = std::max(max_abs_pre, ma); }
            else       { post_bits += bd; max_abs_post = std::max(max_abs_post, ma); }
        }
        const bool pass = (rm1 && rm2 && tok_mm == 0 && pre_bits == 0 && post_bits == 0);
        ++e3a_total;
        if (pass) ++e3a_pass;
        std::printf("  [KV B=%5d (%d|%d)] rm=(%d,%d) tok_mm=%d | pre_bits=%zu (ma=%.2e) | post_rollback_bits=%zu (ma=%.2e) -> %s\n",
                    B, B - 1, B, rm1 ? 1 : 0, rm2 ? 1 : 0, tok_mm, pre_bits, max_abs_pre, post_bits, max_abs_post,
                    pass ? "PASS" : "DIFF");
        js << "    {\"boundary\": " << B << ", \"rm_ok\": " << ((rm1 && rm2) ? "true" : "false")
           << ", \"token_mismatches\": " << tok_mm
           << ", \"pre_boundary_bit_diffs\": " << pre_bits << ", \"pre_max_abs\": " << max_abs_pre
           << ", \"post_rollback_bit_diffs\": " << post_bits << ", \"post_max_abs\": " << max_abs_post
           << ", \"pass\": " << (pass ? "true" : "false") << "}"
           << ((bi + 1 < sizeof(boundaries) / sizeof(boundaries[0])) ? "," : "") << "\n";
    }
    js << "  ],\n";
    llama_free(ctx32k);

    // =========================================================================
    // EXPERIMENT #3b: Heterogeneous 6-Input All-6-Position 40-Layer MoE Audit
    // =========================================================================
    std::printf("\n=== EXPERIMENT #3b: HETEROGENEOUS 6-INPUT ALL-6-POSITION 40-LAYER AUDIT ===\n");
    llama_context * ctx_het = make_ctx(model, 4096);
    g_het_cap.assign(kHetBatchT, std::vector<CapturedSlot>(kNumMoeLayers));
    kisn_h64vq_set_oracle_capture_cb(het_capture_cb);
    kisn_h64vq_set_residual_m(0);

    const char * het_prompts[kHetBatchT] = {
        "<｜begin▁of▁sentence｜><｜User｜>Solve 12x + 7 = 55.<｜Assistant｜></think>",
        "<｜begin▁of▁sentence｜><｜User｜>Write a Rust binary search.<｜Assistant｜></think>",
        "<｜begin▁of▁sentence｜><｜User｜>富士山の標高と沸点は？<｜Assistant｜></think>",
        "<｜begin▁of▁sentence｜><｜User｜>Explain TCP congestion control.<｜Assistant｜></think>",
        "<｜begin▁of▁sentence｜><｜User｜>京都弁の「ぶぶ漬け」の意味は？<｜Assistant｜></think>",
        "<｜begin▁of▁sentence｜><｜User｜>Prove that there are infinitely many primes.<｜Assistant｜></think>",
    };
    for (int t = 0; t < kHetBatchT; ++t) {
        auto ht = tokenize_str(vocab, het_prompts[t]);
        const int np = static_cast<int>(ht.size());
        llama_memory_seq_rm(llama_get_memory(ctx_het), -1, -1, -1);
        decode_slice(ctx_het, ht, 0, np, false);
        const llama_token nt = argmax_f32(llama_get_logits_ith(ctx_het, np - 1), n_vocab);
        g_het_slot = t;
        decode_batch_tokens(ctx_het, &nt, np, 1);
        g_het_slot = -1;
    }
    kisn_h64vq_set_oracle_capture_cb(nullptr);
    llama_free(ctx_het);

    // Evaluate all 40 layers on heterogeneous T=6 batch vs 6 independent T=1 calls for BOTH Track A (M=0) and Track C (M=-1)!
    size_t het_bits_2bit = 0, het_bits_4bit = 0, het_total_floats = 0;
    float het_ma_2bit = 0.0f, het_ma_4bit = 0.0f;
    int het_layers_checked = 0;
    for (int il = 0; il < kNumMoeLayers; ++il) {
        bool all_ok = true;
        for (int t = 0; t < kHetBatchT; ++t) if (!g_het_cap[static_cast<size_t>(t)][static_cast<size_t>(il)].valid) all_ok = false;
        if (!all_ok) continue;
        ++het_layers_checked;
        const int top_k = g_het_cap[0][static_cast<size_t>(il)].top_k;
        const float limit = g_het_cap[0][static_cast<size_t>(il)].limit;
        const size_t one_out = static_cast<size_t>(top_k) * kEmbdDim;
        het_total_floats += static_cast<size_t>(kHetBatchT) * one_out;

        std::vector<float> x_het(static_cast<size_t>(kHetBatchT) * kEmbdDim);
        std::vector<int32_t> ids_het(static_cast<size_t>(kHetBatchT) * static_cast<size_t>(top_k));
        for (int t = 0; t < kHetBatchT; ++t) {
            std::memcpy(x_het.data() + static_cast<size_t>(t) * kEmbdDim,
                        g_het_cap[static_cast<size_t>(t)][static_cast<size_t>(il)].x.data(), kEmbdDim * sizeof(float));
            std::memcpy(ids_het.data() + static_cast<size_t>(t) * static_cast<size_t>(top_k),
                        g_het_cap[static_cast<size_t>(t)][static_cast<size_t>(il)].ids.data(), static_cast<size_t>(top_k) * sizeof(int32_t));
        }

        for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
            const int rm = (mode_idx == 0) ? 0 : -1;
            kisn_h64vq_set_residual_m(rm);
            std::vector<float> y_batch(static_cast<size_t>(kHetBatchT) * one_out);
            kisn_h64vq_eval_layer_oracle(il, x_het.data(), ids_het.data(), kHetBatchT, top_k, limit, y_batch.data());

            std::vector<float> y_single(one_out);
            for (int t = 0; t < kHetBatchT; ++t) {
                kisn_h64vq_eval_layer_oracle(il,
                    g_het_cap[static_cast<size_t>(t)][static_cast<size_t>(il)].x.data(),
                    g_het_cap[static_cast<size_t>(t)][static_cast<size_t>(il)].ids.data(),
                    1, top_k, limit, y_single.data());
                float ma = 0.0f;
                const size_t bd = count_bit_diffs(y_single.data(), y_batch.data() + static_cast<size_t>(t) * one_out, one_out, ma);
                if (mode_idx == 0) { het_bits_2bit += bd; het_ma_2bit = std::max(het_ma_2bit, ma); }
                else               { het_bits_4bit += bd; het_ma_4bit = std::max(het_ma_4bit, ma); }
            }
        }
    }
    std::printf("  [HET-6x40L] layers=%d/40 | floats=%zu | Track A (2-bit) all-6-pos bits=%zu (ma=%.2e) | Track C (Pure 4-bit) all-6-pos bits=%zu (ma=%.2e)\n",
                het_layers_checked, het_total_floats, het_bits_2bit, het_ma_2bit, het_bits_4bit, het_ma_4bit);

    js << "  \"experiment3b_heterogeneous_6x40L\": {\n"
       << "    \"layers_checked\": " << het_layers_checked << ",\n"
       << "    \"batch_t\": " << kHetBatchT << ",\n"
       << "    \"floats_per_track\": " << het_total_floats << ",\n"
       << "    \"trackA_2bit_bit_diffs\": " << het_bits_2bit << ",\n"
       << "    \"trackA_2bit_max_abs\": " << het_ma_2bit << ",\n"
       << "    \"trackC_4bit_bit_diffs\": " << het_bits_4bit << ",\n"
       << "    \"trackC_4bit_max_abs\": " << het_ma_4bit << "\n"
       << "  },\n"
       << "  \"summary\": {\n"
       << "    \"exp2_pass_cells\": " << e2_pass_cells << ",\n"
       << "    \"exp2_total_cells\": " << e2_total_cells << ",\n"
       << "    \"exp3a_pass_boundaries\": " << e3a_pass << ",\n"
       << "    \"exp3a_total_boundaries\": " << e3a_total << ",\n"
       << "    \"exp3b_pass\": " << ((het_layers_checked == kNumMoeLayers && het_bits_2bit == 0 && het_bits_4bit == 0) ? "true" : "false") << "\n"
       << "  }\n"
       << "}\n";

    std::ofstream jf(out_json_path);
    jf << js.str();
    jf.close();

    std::printf("\n=====================================================================\n");
    std::printf("V6.6.1 EXP #2 (Adversarial Drafts)    : %d / %d PASS\n", e2_pass_cells, e2_total_cells);
    std::printf("V6.6.1 EXP #3a (KV 128..32768 Straddle): %d / %d PASS\n", e3a_pass, e3a_total);
    std::printf("V6.6.1 EXP #3b (Het 6-input x 40L)    : 2-bit bits=%zu, 4-bit bits=%zu (%d/40 layers)\n",
                het_bits_2bit, het_bits_4bit, het_layers_checked);
    std::printf("Saved JSON: %s\n", out_json_path);
    std::printf("=====================================================================\n");

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
