// KISNnoichigeki V6.6 — 40-Layer 4-bit Oracle Hidden Quantization-Boundary Audit & Multi-Prompt KL/NLL Oracle.
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1 552B の全 40 MoE 層 (L00..L39) に対し、Pure 4-bit MXFP4 (M=-1) 実行から採取した
//     同一の 4-bit Oracle 隠れ状態 x_oracle[il] とルータ選択 ids_oracle[il] を供給し、
//       1. Pure 4-bit (M=-1): T=1 P1==P2 および T=1 vs T=6 ビット完全一致 (0/40,960 bits)
//       2. Hybrid (M=256):    T=1 P1==P2 ビット完全一致、および 4-bit Oracle 比 cos_sim / rel_L2 / max_abs
//       3. 2-bit H64-VQ (M=0): T=1 vs T=6 ビット完全一致、および 4-bit Oracle 比 cos_sim / rel_L2 / max_abs
//     を全 40 層まとめて監査し、いずれの層にも量子境界バグ（スケール/符号/E8M0/LUT 異常）が残存しないことを証明する。
//   - さらに公式 6 プロンプト + 未学習ホールドアウト 2 プロンプト（計 8 問）で teacher-forced 4-bit Oracle
//     分布比較 (129,280 語彙フル KL(P_4bit || P_mode), NLL, Top-1/Top-5 一致率, Track A/B/C ビット決定性) を
//     実測し、構造化 JSON へ保存する。
//
// ここでは扱わないこと (Out of Scope):
//   - 生成スループット (tok/s) の主張（それは公式 llama-server 6 問ベンチで別途計測）。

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
static constexpr int kTopK = 8;
static constexpr int kBatchCompareT = 4;  // T=1 vs T=4 (also T=6 in per-layer audit)
static constexpr int kLayerBatchT = 6;
static constexpr int kTeacherForcedSteps = 4;

struct PromptSpec {
    const char * id;
    bool is_holdout;
    const char * text;
};

static const PromptSpec kPrompts[] = {
    {
        "jp_arith", false,
        "<｜begin▁of▁sentence｜><｜User｜>ある店ではリンゴを1個120円、ミカンを1個80円で売っています。"
        "リンゴとミカンを合わせて15個買い、合計金額は1480円でした。リンゴとミカンはそれぞれ何個買いましたか？"
        "途中計算も簡潔に示してください。<｜Assistant｜></think>"
    },
    {
        "python_code", false,
        "<｜begin▁of▁sentence｜><｜User｜>Write a concise Python function `is_prime(n: int) -> bool` "
        "using 6k±1 trial division and briefly explain its time complexity.<｜Assistant｜></think>"
    },
    {
        "math_proof", false,
        "<｜begin▁of▁sentence｜><｜User｜>Prove concisely why the square root of 2 is irrational.<｜Assistant｜></think>"
    },
    {
        "gsm8k_word", false,
        "<｜begin▁of▁sentence｜><｜User｜>A train travels 180 km in 2 hours and 15 minutes. "
        "What is its average speed in km/h? Show steps concisely.<｜Assistant｜></think>"
    },
    {
        "en_science", false,
        "<｜begin▁of▁sentence｜><｜User｜>Explain in 3 concise bullet points why water boils at a lower "
        "temperature on top of Mount Fuji than at sea level.<｜Assistant｜></think>"
    },
    {
        "jp_logic", false,
        "<｜begin▁of▁sentence｜><｜User｜>A、B、Cの3人がいます。Aは「Bは嘘つきだ」と言い、"
        "Bは「Cは嘘つきだ」と言い、Cは「AとBは両方とも嘘つきだ」と言いました。"
        "正直者と嘘つきが誰か論理的に求めてください。<｜Assistant｜></think>"
    },
    {
        "holdout_jp_pragmatics", true,
        "<｜begin▁of▁sentence｜><｜User｜>日本語の「ぶぶ漬けでもどうどす」という表現が持つ文化的背景と、"
        "字面通りの意味との違いを2文で簡潔に説明してください。<｜Assistant｜></think>"
    },
    {
        "holdout_gpu_cache", true,
        "<｜begin▁of▁sentence｜><｜User｜>Explain concisely why associative integer fixed-point reduction "
        "eliminates floating-point atomicAdd nondeterminism on GPUs.<｜Assistant｜></think>"
    },
};

struct CapturedLayer {
    bool valid = false;
    int il = -1;
    int top_k = 0;
    float limit = 0.0f;
    std::vector<float> x;
    std::vector<int32_t> ids;
    std::vector<float> y_4bit;
};

static std::vector<CapturedLayer> g_captured(kNumMoeLayers);
static bool g_capture_active = false;

static void oracle_capture_callback(
    int il, const float * d_x, const int32_t * d_ids, const float * d_out,
    int n_tokens, int top_k, float limit, cudaStream_t st) {
    if (!g_capture_active || n_tokens != 1 || il < 0 || il >= kNumMoeLayers) return;
    CapturedLayer & cl = g_captured[static_cast<size_t>(il)];
    cl.il = il;
    cl.top_k = top_k;
    cl.limit = limit;
    cl.x.resize(kEmbdDim);
    cl.ids.resize(static_cast<size_t>(top_k));
    cl.y_4bit.resize(static_cast<size_t>(top_k) * kEmbdDim);
    cudaStreamSynchronize(st);
    cudaMemcpy(cl.x.data(), d_x, cl.x.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(cl.ids.data(), d_ids, cl.ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(cl.y_4bit.data(), d_out, cl.y_4bit.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cl.valid = true;
}

struct VecMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t bit_diffs = 0;
};

static VecMetrics compare_vecs(const float * ref, const float * got, size_t n) {
    double dot = 0.0, nr = 0.0, ng = 0.0, ne = 0.0, ma = 0.0;
    size_t bits = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        dot += r * g;
        nr += r * r;
        ng += g * g;
        ne += (r - g) * (r - g);
        const double d = std::fabs(r - g);
        if (d > ma) ma = d;
        uint32_t ur = 0, ug = 0;
        std::memcpy(&ur, &ref[i], sizeof(ur));
        std::memcpy(&ug, &got[i], sizeof(ug));
        if (ur != ug) ++bits;
    }
    VecMetrics m;
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    m.rel_l2 = (nr > 0.0) ? std::sqrt(ne / nr) : 0.0;
    m.max_abs = ma;
    m.bit_diffs = bits;
    return m;
}

struct LogitMetrics {
    double kl_ref_to_got = 0.0;
    double nll_ref_top1_under_ref = 0.0;
    double nll_ref_top1_under_got = 0.0;
    int ref_top1 = -1;
    int got_top1 = -1;
    bool top1_match = false;
    bool ref_top1_in_got_top5 = false;
    size_t bit_diffs = 0;
    double max_abs = 0.0;
};

static std::vector<double> log_softmax_f64(const float * logits, int n) {
    double mx = static_cast<double>(logits[0]);
    for (int i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = static_cast<double>(logits[i]);
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i]) - mx);
    }
    const double lse = mx + std::log(sum_exp);
    std::vector<double> lsm(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        lsm[static_cast<size_t>(i)] = static_cast<double>(logits[i]) - lse;
    }
    return lsm;
}

static LogitMetrics compare_logits(const float * ref, const float * got, int n) {
    const auto lsm_r = log_softmax_f64(ref, n);
    const auto lsm_g = log_softmax_f64(got, n);

    int r_top1 = 0, g_top1 = 0;
    double kl = 0.0, ma = 0.0;
    size_t bits = 0;
    for (int i = 0; i < n; ++i) {
        if (ref[i] > ref[r_top1]) r_top1 = i;
        if (got[i] > got[g_top1]) g_top1 = i;
        const double pr = std::exp(lsm_r[static_cast<size_t>(i)]);
        if (pr > 1e-30) {
            kl += pr * (lsm_r[static_cast<size_t>(i)] - lsm_g[static_cast<size_t>(i)]);
        }
        const double d = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        if (d > ma) ma = d;
        uint32_t ur = 0, ug = 0;
        std::memcpy(&ur, &ref[i], sizeof(ur));
        std::memcpy(&ug, &got[i], sizeof(ug));
        if (ur != ug) ++bits;
    }

    // Check if r_top1 is within top-5 of got
    int higher_count = 0;
    const float g_at_r1 = got[r_top1];
    for (int i = 0; i < n; ++i) {
        if (got[i] > g_at_r1) ++higher_count;
    }

    LogitMetrics out;
    out.kl_ref_to_got = kl;
    out.nll_ref_top1_under_ref = -lsm_r[static_cast<size_t>(r_top1)];
    out.nll_ref_top1_under_got = -lsm_g[static_cast<size_t>(r_top1)];
    out.ref_top1 = r_top1;
    out.got_top1 = g_top1;
    out.top1_match = (r_top1 == g_top1);
    out.ref_top1_in_got_top5 = (higher_count < 5);
    out.bit_diffs = bits;
    out.max_abs = ma;
    return out;
}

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

static void decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, int n) {
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[static_cast<size_t>(pos0 + i)];
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) {
        std::fprintf(stderr, "FATAL llama_decode pos0=%d n=%d\n", pos0, n);
        std::exit(1);
    }
    llama_batch_free(b);
}

static std::string json_escape(const std::string & s) {
    std::ostringstream oss;
    for (char c : s) {
        if (c == '"') oss << "\\\"";
        else if (c == '\\') oss << "\\\\";
        else if (c == '\n') oss << "\\n";
        else oss << c;
    }
    return oss.str();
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
        std::fprintf(stderr, "FATAL: failed to load model %s\n", model_path);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 256;
    cp.n_threads = 2;
    cp.n_threads_batch = 8;
    cp.n_rs_seq = 8;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "FATAL: failed to create llama_context\n");
        return 1;
    }

    kisn_h64vq_set_oracle_capture_cb(oracle_capture_callback);

    // =========================================================================
    // PART 1: Isolated 40-Layer 4-bit Oracle Hidden Audit (3 diverse prompts)
    // =========================================================================
    const int audit_prompt_indices[] = { 1, 5, 7 };  // python_code, jp_logic, holdout_gpu_cache
    struct LayerAgg {
        double sum_cos_2bit = 0.0, min_cos_2bit = 2.0;
        double sum_rel_2bit = 0.0, max_rel_2bit = 0.0;
        double sum_cos_m256 = 0.0, min_cos_m256 = 2.0;
        double sum_rel_m256 = 0.0, max_rel_m256 = 0.0;
        size_t bits_4bit_p1p2 = 0, bits_4bit_t1t6 = 0, bits_4bit_cap = 0;
        size_t bits_m256_p1p2 = 0;
        size_t bits_2bit_t1t6 = 0;
        int n_samples = 0;
    };
    std::vector<LayerAgg> layer_aggs(kNumMoeLayers);

    std::printf("=== PART 1: 40-LAYER 4-BIT ORACLE HIDDEN QUANTIZATION-BOUNDARY AUDIT ===\n");
    for (int pidx : audit_prompt_indices) {
        const auto & ps = kPrompts[pidx];
        auto toks = tokenize_str(vocab, ps.text);
        const int n_p = static_cast<int>(toks.size());

        // Prefill prompt with M=-1 (Pure 4-bit Oracle), then capture 1 exact decode token across L00..L39
        kisn_h64vq_set_residual_m(-1);
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        decode_tokens(ctx, toks, 0, n_p);
        const float * lg0 = llama_get_logits_ith(ctx, n_p - 1);
        int tok0 = 0;
        for (int i = 1; i < n_vocab; ++i) if (lg0[i] > lg0[tok0]) tok0 = i;
        toks.push_back(tok0);

        for (auto & cl : g_captured) cl.valid = false;
        g_capture_active = true;
        decode_tokens(ctx, toks, n_p, 1);
        g_capture_active = false;

        int captured_cnt = 0;
        for (int il = 0; il < kNumMoeLayers; ++il) {
            const CapturedLayer & cl = g_captured[static_cast<size_t>(il)];
            if (!cl.valid) continue;
            ++captured_cnt;
            const size_t n_out = static_cast<size_t>(cl.top_k) * kEmbdDim;

            // Prepare replicated T=6 batch for T=1 vs T=6 bit-parity proof
            std::vector<float> x_t6(static_cast<size_t>(kLayerBatchT) * kEmbdDim);
            std::vector<int32_t> ids_t6(static_cast<size_t>(kLayerBatchT) * static_cast<size_t>(cl.top_k));
            for (int t = 0; t < kLayerBatchT; ++t) {
                std::memcpy(x_t6.data() + static_cast<size_t>(t) * kEmbdDim, cl.x.data(), kEmbdDim * sizeof(float));
                std::memcpy(ids_t6.data() + static_cast<size_t>(t) * static_cast<size_t>(cl.top_k),
                            cl.ids.data(), static_cast<size_t>(cl.top_k) * sizeof(int32_t));
            }

            std::vector<float> y_4bit_p1(n_out), y_4bit_p2(n_out), y_4bit_t6(static_cast<size_t>(kLayerBatchT) * n_out);
            std::vector<float> y_m256_p1(n_out), y_m256_p2(n_out);
            std::vector<float> y_2bit_p1(n_out), y_2bit_t6(static_cast<size_t>(kLayerBatchT) * n_out);

            // Track C: Pure 4-bit MXFP4 (M=-1)
            kisn_h64vq_set_residual_m(-1);
            kisn_h64vq_eval_layer_oracle(il, cl.x.data(), cl.ids.data(), 1, cl.top_k, cl.limit, y_4bit_p1.data());
            kisn_h64vq_eval_layer_oracle(il, cl.x.data(), cl.ids.data(), 1, cl.top_k, cl.limit, y_4bit_p2.data());
            kisn_h64vq_eval_layer_oracle(il, x_t6.data(), ids_t6.data(), kLayerBatchT, cl.top_k, cl.limit, y_4bit_t6.data());

            // Track B: Hybrid M=256
            kisn_h64vq_set_residual_m(256);
            kisn_h64vq_eval_layer_oracle(il, cl.x.data(), cl.ids.data(), 1, cl.top_k, cl.limit, y_m256_p1.data());
            kisn_h64vq_eval_layer_oracle(il, cl.x.data(), cl.ids.data(), 1, cl.top_k, cl.limit, y_m256_p2.data());

            // Track A: 2-bit H64-VQ (M=0)
            kisn_h64vq_set_residual_m(0);
            kisn_h64vq_eval_layer_oracle(il, cl.x.data(), cl.ids.data(), 1, cl.top_k, cl.limit, y_2bit_p1.data());
            kisn_h64vq_eval_layer_oracle(il, x_t6.data(), ids_t6.data(), kLayerBatchT, cl.top_k, cl.limit, y_2bit_t6.data());

            const auto m_4cap  = compare_vecs(cl.y_4bit.data(), y_4bit_p1.data(), n_out);
            const auto m_4p1p2 = compare_vecs(y_4bit_p1.data(), y_4bit_p2.data(), n_out);
            const auto m_4t1t6 = compare_vecs(y_4bit_p1.data(), y_4bit_t6.data() + 3 * n_out, n_out);
            const auto m_mp1p2 = compare_vecs(y_m256_p1.data(), y_m256_p2.data(), n_out);
            const auto m_2t1t6 = compare_vecs(y_2bit_p1.data(), y_2bit_t6.data() + 3 * n_out, n_out);
            const auto m_vs_m256 = compare_vecs(cl.y_4bit.data(), y_m256_p1.data(), n_out);
            const auto m_vs_2bit = compare_vecs(cl.y_4bit.data(), y_2bit_p1.data(), n_out);

            LayerAgg & agg = layer_aggs[static_cast<size_t>(il)];
            agg.sum_cos_2bit += m_vs_2bit.cos_sim;
            agg.min_cos_2bit = std::min(agg.min_cos_2bit, m_vs_2bit.cos_sim);
            agg.sum_rel_2bit += m_vs_2bit.rel_l2;
            agg.max_rel_2bit = std::max(agg.max_rel_2bit, m_vs_2bit.rel_l2);
            agg.sum_cos_m256 += m_vs_m256.cos_sim;
            agg.min_cos_m256 = std::min(agg.min_cos_m256, m_vs_m256.cos_sim);
            agg.sum_rel_m256 += m_vs_m256.rel_l2;
            agg.max_rel_m256 = std::max(agg.max_rel_m256, m_vs_m256.rel_l2);
            agg.bits_4bit_cap  += m_4cap.bit_diffs;
            agg.bits_4bit_p1p2 += m_4p1p2.bit_diffs;
            agg.bits_4bit_t1t6 += m_4t1t6.bit_diffs;
            agg.bits_m256_p1p2 += m_mp1p2.bit_diffs;
            agg.bits_2bit_t1t6 += m_2t1t6.bit_diffs;
            agg.n_samples += 1;
        }
        std::printf("  [PROMPT %s] captured %d/%d layers\n", ps.id, captured_cnt, kNumMoeLayers);
    }

    size_t tot_4cap = 0, tot_4p1p2 = 0, tot_4t1t6 = 0, tot_mp1p2 = 0, tot_2t1t6 = 0;
    double global_min_cos_2bit = 2.0, global_mean_cos_2bit = 0.0, global_mean_rel_2bit = 0.0;
    double global_min_cos_m256 = 2.0, global_mean_cos_m256 = 0.0, global_mean_rel_m256 = 0.0;
    std::printf("\nLayer | 2bit cos(min/avg) relL2 | M256 cos(min/avg) relL2 | bits(4b_cap/4b_p12/4b_t16/m256_p12/2b_t16)\n");
    for (int il = 0; il < kNumMoeLayers; ++il) {
        const auto & a = layer_aggs[static_cast<size_t>(il)];
        const double avg_c2 = a.sum_cos_2bit / std::max(1, a.n_samples);
        const double avg_r2 = a.sum_rel_2bit / std::max(1, a.n_samples);
        const double avg_cm = a.sum_cos_m256 / std::max(1, a.n_samples);
        const double avg_rm = a.sum_rel_m256 / std::max(1, a.n_samples);
        global_min_cos_2bit = std::min(global_min_cos_2bit, a.min_cos_2bit);
        global_min_cos_m256 = std::min(global_min_cos_m256, a.min_cos_m256);
        global_mean_cos_2bit += avg_c2 / kNumMoeLayers;
        global_mean_rel_2bit += avg_r2 / kNumMoeLayers;
        global_mean_cos_m256 += avg_cm / kNumMoeLayers;
        global_mean_rel_m256 += avg_rm / kNumMoeLayers;
        tot_4cap += a.bits_4bit_cap;
        tot_4p1p2 += a.bits_4bit_p1p2;
        tot_4t1t6 += a.bits_4bit_t1t6;
        tot_mp1p2 += a.bits_m256_p1p2;
        tot_2t1t6 += a.bits_2bit_t1t6;
        std::printf("L%02d   | %.5f / %.5f %.4f | %.5f / %.5f %.4f | %zu / %zu / %zu / %zu / %zu\n",
                    il, a.min_cos_2bit, avg_c2, avg_r2, a.min_cos_m256, avg_cm, avg_rm,
                    a.bits_4bit_cap, a.bits_4bit_p1p2, a.bits_4bit_t1t6, a.bits_m256_p1p2, a.bits_2bit_t1t6);
    }

    // =========================================================================
    // PART 2: Multi-Prompt Full-Model Distribution Oracle (8 Prompts, 129,280 Vocab)
    // =========================================================================
    std::printf("\n=== PART 2: 8-PROMPT FULL-VOCABULARY TEACHER-FORCED ORACLE (6 OFFICIAL + 2 HOLDOUT) ===\n");
    struct PromptDistResult {
        std::string id;
        bool is_holdout = false;
        double mean_kl_2bit = 0.0;
        double mean_kl_m256 = 0.0;
        double mean_nll_4bit = 0.0;
        double mean_nll_m256 = 0.0;
        double mean_nll_2bit = 0.0;
        int top1_2bit = 0, top5_2bit = 0;
        int top1_m256 = 0, top5_m256 = 0;
        size_t bits_4bit_p1p2 = 0, bits_4bit_t1t4 = 0;
        size_t bits_m256_p1p2 = 0;
        size_t bits_2bit_t1t4 = 0;
    };
    std::vector<PromptDistResult> dist_results;

    const int n_prompts = static_cast<int>(sizeof(kPrompts) / sizeof(kPrompts[0]));
    for (int pi = 0; pi < n_prompts; ++pi) {
        const auto & ps = kPrompts[pi];
        const auto p_toks = tokenize_str(vocab, ps.text);
        const int n_p = static_cast<int>(p_toks.size());

        // 1) Pure 4-bit Oracle pass 1 (generates kTeacherForcedSteps reference tokens + logits)
        std::vector<llama_token> ref_seq = p_toks;
        std::vector<std::vector<float>> lg_4bit_p1(kTeacherForcedSteps, std::vector<float>(static_cast<size_t>(n_vocab)));
        kisn_h64vq_set_residual_m(-1);
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        decode_tokens(ctx, ref_seq, 0, n_p);
        for (int s = 0; s < kTeacherForcedSteps; ++s) {
            const float * lg = llama_get_logits_ith(ctx, (s == 0) ? (n_p - 1) : 0);
            std::memcpy(lg_4bit_p1[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
            int best = 0;
            for (int v = 1; v < n_vocab; ++v) if (lg[v] > lg[best]) best = v;
            ref_seq.push_back(best);
            if (s + 1 < kTeacherForcedSteps) {
                decode_tokens(ctx, ref_seq, n_p + s, 1);
            }
        }

        // 2) Pure 4-bit Oracle pass 2 (T=1 repeat) AND T=4 batch verification
        std::vector<std::vector<float>> lg_4bit_p2(kTeacherForcedSteps, std::vector<float>(static_cast<size_t>(n_vocab)));
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        decode_tokens(ctx, ref_seq, 0, n_p);
        for (int s = 0; s < kTeacherForcedSteps; ++s) {
            const float * lg = llama_get_logits_ith(ctx, (s == 0) ? (n_p - 1) : 0);
            std::memcpy(lg_4bit_p2[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
            if (s + 1 < kTeacherForcedSteps) decode_tokens(ctx, ref_seq, n_p + s, 1);
        }
        // T=4 batch check on [n_p, n_p+1, n_p+2, n_p+3] comparing all 3 decoded slots (s=1,2,3)
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        decode_tokens(ctx, ref_seq, 0, n_p);
        decode_tokens(ctx, ref_seq, n_p, kBatchCompareT);
        std::vector<std::vector<float>> lg_4bit_t4(kTeacherForcedSteps - 1, std::vector<float>(static_cast<size_t>(n_vocab)));
        for (int j = 0; j < kTeacherForcedSteps - 1; ++j) {
            std::memcpy(lg_4bit_t4[static_cast<size_t>(j)].data(), llama_get_logits_ith(ctx, j), static_cast<size_t>(n_vocab) * sizeof(float));
        }

        // 3) Hybrid M=256 teacher-forced P1 & P2
        std::vector<std::vector<float>> lg_m256_p1(kTeacherForcedSteps, std::vector<float>(static_cast<size_t>(n_vocab)));
        std::vector<std::vector<float>> lg_m256_p2(kTeacherForcedSteps, std::vector<float>(static_cast<size_t>(n_vocab)));
        kisn_h64vq_set_residual_m(256);
        for (int pass = 0; pass < 2; ++pass) {
            auto & dst = (pass == 0) ? lg_m256_p1 : lg_m256_p2;
            llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
            decode_tokens(ctx, ref_seq, 0, n_p);
            for (int s = 0; s < kTeacherForcedSteps; ++s) {
                const float * lg = llama_get_logits_ith(ctx, (s == 0) ? (n_p - 1) : 0);
                std::memcpy(dst[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
                if (s + 1 < kTeacherForcedSteps) decode_tokens(ctx, ref_seq, n_p + s, 1);
            }
        }

        // 4) 2-bit H64-VQ M=0 teacher-forced T=1 + T=4 batch check
        std::vector<std::vector<float>> lg_2bit_p1(kTeacherForcedSteps, std::vector<float>(static_cast<size_t>(n_vocab)));
        kisn_h64vq_set_residual_m(0);
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        decode_tokens(ctx, ref_seq, 0, n_p);
        for (int s = 0; s < kTeacherForcedSteps; ++s) {
            const float * lg = llama_get_logits_ith(ctx, (s == 0) ? (n_p - 1) : 0);
            std::memcpy(lg_2bit_p1[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
            if (s + 1 < kTeacherForcedSteps) decode_tokens(ctx, ref_seq, n_p + s, 1);
        }
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        decode_tokens(ctx, ref_seq, 0, n_p);
        decode_tokens(ctx, ref_seq, n_p, kBatchCompareT);
        std::vector<std::vector<float>> lg_2bit_t4(kTeacherForcedSteps - 1, std::vector<float>(static_cast<size_t>(n_vocab)));
        for (int j = 0; j < kTeacherForcedSteps - 1; ++j) {
            std::memcpy(lg_2bit_t4[static_cast<size_t>(j)].data(), llama_get_logits_ith(ctx, j), static_cast<size_t>(n_vocab) * sizeof(float));
        }

        PromptDistResult pr;
        pr.id = ps.id;
        pr.is_holdout = ps.is_holdout;
        for (int s = 0; s < kTeacherForcedSteps; ++s) {
            const auto lm_2b = compare_logits(lg_4bit_p1[static_cast<size_t>(s)].data(), lg_2bit_p1[static_cast<size_t>(s)].data(), n_vocab);
            const auto lm_m  = compare_logits(lg_4bit_p1[static_cast<size_t>(s)].data(), lg_m256_p1[static_cast<size_t>(s)].data(), n_vocab);
            const auto lm_4p = compare_logits(lg_4bit_p1[static_cast<size_t>(s)].data(), lg_4bit_p2[static_cast<size_t>(s)].data(), n_vocab);
            const auto lm_mp = compare_logits(lg_m256_p1[static_cast<size_t>(s)].data(), lg_m256_p2[static_cast<size_t>(s)].data(), n_vocab);
            pr.mean_kl_2bit += lm_2b.kl_ref_to_got / kTeacherForcedSteps;
            pr.mean_kl_m256 += lm_m.kl_ref_to_got / kTeacherForcedSteps;
            pr.mean_nll_4bit += lm_2b.nll_ref_top1_under_ref / kTeacherForcedSteps;
            pr.mean_nll_m256 += lm_m.nll_ref_top1_under_got / kTeacherForcedSteps;
            pr.mean_nll_2bit += lm_2b.nll_ref_top1_under_got / kTeacherForcedSteps;
            if (lm_2b.top1_match) ++pr.top1_2bit;
            if (lm_2b.ref_top1_in_got_top5) ++pr.top5_2bit;
            if (lm_m.top1_match) ++pr.top1_m256;
            if (lm_m.ref_top1_in_got_top5) ++pr.top5_m256;
            pr.bits_4bit_p1p2 += lm_4p.bit_diffs;
            pr.bits_m256_p1p2 += lm_mp.bit_diffs;
        }
        for (int j = 0; j < kTeacherForcedSteps - 1; ++j) {
            pr.bits_4bit_t1t4 += compare_logits(lg_4bit_p1[static_cast<size_t>(j + 1)].data(), lg_4bit_t4[static_cast<size_t>(j)].data(), n_vocab).bit_diffs;
            pr.bits_2bit_t1t4 += compare_logits(lg_2bit_p1[static_cast<size_t>(j + 1)].data(), lg_2bit_t4[static_cast<size_t>(j)].data(), n_vocab).bit_diffs;
        }

        std::printf("  %-22s [%s] | KL(4b||2b)=%.5f KL(4b||M256)=%.5f | Top1(2b=%d/%d M256=%d/%d) Top5(2b=%d/%d M256=%d/%d) | bits(4b_p12=%zu 4b_t14=%zu m256_p12=%zu 2b_t14=%zu)\n",
                    pr.id.c_str(), pr.is_holdout ? "HOLDOUT" : "OFFICIAL",
                    pr.mean_kl_2bit, pr.mean_kl_m256,
                    pr.top1_2bit, kTeacherForcedSteps, pr.top1_m256, kTeacherForcedSteps,
                    pr.top5_2bit, kTeacherForcedSteps, pr.top5_m256, kTeacherForcedSteps,
                    pr.bits_4bit_p1p2, pr.bits_4bit_t1t4, pr.bits_m256_p1p2, pr.bits_2bit_t1t4);
        dist_results.push_back(pr);
    }

    // Write structured JSON report
    std::ofstream jf(out_json_path);
    jf << std::fixed << std::setprecision(8);
    jf << "{\n";
    jf << "  \"part1_40L_summary\": {\n";
    jf << "    \"n_layers\": " << kNumMoeLayers << ",\n";
    jf << "    \"min_cos_2bit\": " << global_min_cos_2bit << ",\n";
    jf << "    \"mean_cos_2bit\": " << global_mean_cos_2bit << ",\n";
    jf << "    \"mean_rel_l2_2bit\": " << global_mean_rel_2bit << ",\n";
    jf << "    \"min_cos_m256\": " << global_min_cos_m256 << ",\n";
    jf << "    \"mean_cos_m256\": " << global_mean_cos_m256 << ",\n";
    jf << "    \"mean_rel_l2_m256\": " << global_mean_rel_m256 << ",\n";
    jf << "    \"total_bits_4bit_cap\": " << tot_4cap << ",\n";
    jf << "    \"total_bits_4bit_p1p2\": " << tot_4p1p2 << ",\n";
    jf << "    \"total_bits_4bit_t1t6\": " << tot_4t1t6 << ",\n";
    jf << "    \"total_bits_m256_p1p2\": " << tot_mp1p2 << ",\n";
    jf << "    \"total_bits_2bit_t1t6\": " << tot_2t1t6 << "\n";
    jf << "  },\n";
    jf << "  \"part1_layers\": [\n";
    for (int il = 0; il < kNumMoeLayers; ++il) {
        const auto & a = layer_aggs[static_cast<size_t>(il)];
        const double d = std::max(1, a.n_samples);
        jf << "    {\"layer\": " << il
           << ", \"n_samples\": " << a.n_samples
           << ", \"min_cos_2bit\": " << a.min_cos_2bit
           << ", \"mean_cos_2bit\": " << (a.sum_cos_2bit / d)
           << ", \"mean_rel_l2_2bit\": " << (a.sum_rel_2bit / d)
           << ", \"min_cos_m256\": " << a.min_cos_m256
           << ", \"mean_cos_m256\": " << (a.sum_cos_m256 / d)
           << ", \"mean_rel_l2_m256\": " << (a.sum_rel_m256 / d)
           << ", \"bits_4bit_cap\": " << a.bits_4bit_cap
           << ", \"bits_4bit_p1p2\": " << a.bits_4bit_p1p2
           << ", \"bits_4bit_t1t6\": " << a.bits_4bit_t1t6
           << ", \"bits_m256_p1p2\": " << a.bits_m256_p1p2
           << ", \"bits_2bit_t1t6\": " << a.bits_2bit_t1t6 << "}"
           << ((il + 1 < kNumMoeLayers) ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"part2_prompts\": [\n";
    for (size_t i = 0; i < dist_results.size(); ++i) {
        const auto & pr = dist_results[i];
        jf << "    {\"id\": \"" << json_escape(pr.id) << "\""
           << ", \"is_holdout\": " << (pr.is_holdout ? "true" : "false")
           << ", \"steps\": " << kTeacherForcedSteps
           << ", \"mean_kl_2bit\": " << pr.mean_kl_2bit
           << ", \"mean_kl_m256\": " << pr.mean_kl_m256
           << ", \"mean_nll_4bit\": " << pr.mean_nll_4bit
           << ", \"mean_nll_m256\": " << pr.mean_nll_m256
           << ", \"mean_nll_2bit\": " << pr.mean_nll_2bit
           << ", \"top1_2bit\": " << pr.top1_2bit
           << ", \"top5_2bit\": " << pr.top5_2bit
           << ", \"top1_m256\": " << pr.top1_m256
           << ", \"top5_m256\": " << pr.top5_m256
           << ", \"bits_4bit_p1p2\": " << pr.bits_4bit_p1p2
           << ", \"bits_4bit_t1t4\": " << pr.bits_4bit_t1t4
           << ", \"bits_m256_p1p2\": " << pr.bits_m256_p1p2
           << ", \"bits_2bit_t1t4\": " << pr.bits_2bit_t1t4 << "}"
           << ((i + 1 < dist_results.size()) ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::printf("\n[SUMMARY] 40L Oracle Audit saved to %s\n", out_json_path);
    std::printf("  40L 2-bit  : min_cos=%.5f mean_cos=%.5f mean_rel_L2=%.4f | T1==T6 bits=%zu\n",
                global_min_cos_2bit, global_mean_cos_2bit, global_mean_rel_2bit, tot_2t1t6);
    std::printf("  40L M=256  : min_cos=%.5f mean_cos=%.5f mean_rel_L2=%.4f | P1==P2 bits=%zu\n",
                global_min_cos_m256, global_mean_cos_m256, global_mean_rel_m256, tot_mp1p2);
    std::printf("  40L Pure 4b: cap_bits=%zu P1==P2 bits=%zu T1==T6 bits=%zu\n",
                tot_4cap, tot_4p1p2, tot_4t1t6);

    kisn_h64vq_set_oracle_capture_cb(nullptr);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
