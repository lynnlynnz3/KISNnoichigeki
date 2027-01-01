// ============================================================================
// bench_v9_scientific_audit.cu
//
// 責務 (Responsibility):
//   - KISNnoichigeki V9 (Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim) の定量的立証実験を実行する。
//   - (1) WikiText-2 実トークン列上で以下を完全同条件比較:
//         Original MXFP4 (= Full TXDR) / TIEQ1 / TIEQ1 + PM6_Sim + TXDR (Full & Prefix-1)
//         -> PPL, 厳密フル語彙 KL(P_orig || P_q), Top-1 一致率, SSD 読込量 [MiB/tok],
//            PM6_Sim の Precision / Recall / OverConf Capture / ROC-AUC
//   - (2) 原モデル PM6_Sim 対照実験:
//         原モデル (Full TXDR) 自体に完全同一のユニタリ相似回転 (H64 * R_{+-theta} * H64)
//         を適用した時のフリップ率・KL 変動と、TIEQ1 正解部 / TIEQ1 誤り部の変動を分離比較する。
//
// ここでは扱わないこと (Out of Scope):
//   - HTTP サーブや会話生成ベンチマーク（bench_v9_untruncated_stem.py が担当）。
// ============================================================================
#include "sd_model.hpp"
#include "sd_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int    kDefaultEvalTokens     = 256;   // WikiText-2 評価トークン数 [tokens]
constexpr int    kDefaultPromptWarmup   = 64;    // 冒頭コンテキスト長 [tokens]
constexpr int    kProbeStartLayer       = 30;    // PM6_Sim 適用開始層 (L30..L39)
constexpr double kAvgFullTxdrMibPerExp  = 12.20; // Full 40L TXDR の平均 1 Expert サイズ [MiB]
constexpr double kAvgPref1TxdrMibPerExp = 0.66;  // Tier-2 Prefix-1 の平均 1 Expert サイズ [MiB]
constexpr int    kDs41Layers            = 40;
constexpr int    kDs41TopK              = 6;     // DS41-552B 実ルーティング Top-K (config から取得)

struct FullLogitStats {
    int32_t top1 = 0;
    float   p1   = 0.0f;
    double  nll_target = 0.0; // -log p(next_token)
    std::vector<float> log_probs; // フル語彙 log P(v) (精度完全保存: V=129280)
};

static void compute_full_log_probs(
    const std::vector<float>& logits,
    int32_t target_tok,
    FullLogitStats& out) {

    const int V = static_cast<int>(logits.size());
    float mx = -1e30f;
    int32_t best_id = 0;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
            best_id = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - mx));
    }
    const double log_z = std::log(sum_exp);
    out.top1 = best_id;
    out.p1 = static_cast<float>(std::exp(-log_z));
    out.nll_target = (target_tok >= 0 && target_tok < V)
                   ? (log_z - static_cast<double>(logits[target_tok] - mx))
                   : 0.0;
    out.log_probs.resize(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        out.log_probs[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(logits[i] - mx) - log_z);
    }
}

// 厳密フル語彙 KL(P || Q) = sum_v P(v) * (log P(v) - log Q(v))
static double exact_full_kl(const std::vector<float>& lp_p, const std::vector<float>& lp_q) {
    const size_t V = lp_p.size();
    double kl = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double lpp = static_cast<double>(lp_p[i]);
        const double p = std::exp(lpp);
        if (p > 1e-12) {
            kl += p * (lpp - static_cast<double>(lp_q[i]));
        }
    }
    return std::max(0.0, kl);
}

static double calc_auroc(const std::vector<double>& scores, const std::vector<int>& labels) {
    long long pos = 0, neg = 0, wins = 0;
    const size_t n = scores.size();
    for (size_t i = 0; i < n; ++i) {
        if (labels[i]) ++pos; else ++neg;
    }
    if (pos == 0 || neg == 0) return 0.5;
    for (size_t i = 0; i < n; ++i) {
        if (!labels[i]) continue;
        for (size_t j = 0; j < n; ++j) {
            if (labels[j]) continue;
            if (scores[i] > scores[j]) wins += 2;
            else if (scores[i] == scores[j]) wins += 1;
        }
    }
    return static_cast<double>(wins) / (2.0 * static_cast<double>(pos) * static_cast<double>(neg));
}

// 任意の条件 (use_delta, prefix_mode, perturb) で [warmup .. warmup+N-1] 全位置のフル語彙分布とプローブ結果を取得
struct EvalRunOut {
    std::vector<int32_t> top1;
    std::vector<float>   p1;
    std::vector<double>  nll;
    std::vector<std::vector<float>> log_probs; // keep_full=true の場合のみ保持 (~128 MiB for N=256)
    std::vector<int32_t> probe_top1;
    std::vector<double>  probe_kl;
};

static EvalRunOut run_teacher_forced_pass(
    sd_gpu::Ds41GpuModel& model,
    const std::vector<int32_t>& tokens,
    int warmup_len,
    int eval_len,
    bool use_delta,
    int txdr_prefix_mode,
    bool keep_full_lp,
    bool also_run_tail_probe,
    int probe_mode,
    float probe_angle_rad,
    int probe_sub_ff) {

    EvalRunOut out;
    out.top1.resize(static_cast<size_t>(eval_len));
    out.p1.resize(static_cast<size_t>(eval_len));
    out.nll.resize(static_cast<size_t>(eval_len));
    if (keep_full_lp) out.log_probs.resize(static_cast<size_t>(eval_len));
    if (also_run_tail_probe) {
        out.probe_top1.resize(static_cast<size_t>(eval_len));
        out.probe_kl.resize(static_cast<size_t>(eval_len));
    }

    model.reset_sequence();
    model.set_tail_capture_layer(also_run_tail_probe ? kProbeStartLayer : -1);
    model.moe_mut().set_delta_txdr_prefix_mode(txdr_prefix_mode);
    model.moe_mut().set_use_delta_pass(use_delta);
    model.moe_mut().set_perturb(0, 0, 39, 0.0f, 0);

    // 1) ウォームアップコンテキストを投入 (use_delta 時は 4 トークン刻みで 100% 厳密)
    int pos = 0;
    const size_t step_sz = use_delta ? 4u : 4u;
    for (int off = 0; off < warmup_len; off += static_cast<int>(step_sz)) {
        const int len = std::min(static_cast<int>(step_sz), warmup_len - off);
        std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + len);
        model.forward_tokens(chunk, pos, false, nullptr);
        pos += len;
    }

    // 2) 評価スパン [warmup_len .. warmup_len + eval_len - 1]
    std::vector<float> logits;
    std::vector<float> p_kl;
    std::vector<int32_t> p_top1;
    for (int off = 0; off < eval_len; off += static_cast<int>(step_sz)) {
        const int len = std::min(static_cast<int>(step_sz), eval_len - off);
        std::vector<int32_t> chunk(tokens.begin() + warmup_len + off, tokens.begin() + warmup_len + off + len);
        model.forward_tokens(chunk, pos, true, nullptr);
        for (int k = 0; k < len; ++k) {
            model.copy_logits_to_host(k, logits);
            FullLogitStats st{};
            const int32_t tgt = tokens[static_cast<size_t>(warmup_len + off + k + 1)];
            compute_full_log_probs(logits, tgt, st);
            const size_t gi = static_cast<size_t>(off + k);
            out.top1[gi] = st.top1;
            out.p1[gi]   = st.p1;
            out.nll[gi]  = st.nll_target;
            if (keep_full_lp) out.log_probs[gi] = std::move(st.log_probs);
        }
        if (also_run_tail_probe) {
            p_kl.clear();
            p_top1.clear();
            model.forward_tail_perturb_kl(kProbeStartLayer, probe_mode, probe_angle_rad, p_kl, &p_top1, probe_sub_ff);
            for (int k = 0; k < len; ++k) {
                const size_t gi = static_cast<size_t>(off + k);
                out.probe_top1[gi] = (k < static_cast<int>(p_top1.size())) ? p_top1[static_cast<size_t>(k)] : out.top1[gi];
                out.probe_kl[gi]   = (k < static_cast<int>(p_kl.size()))   ? static_cast<double>(p_kl[static_cast<size_t>(k)]) : 0.0;
            }
        }
        pos += len;
    }
    model.moe_mut().set_perturb(0, 0, 39, 0.0f, 0);
    model.moe_mut().set_use_delta_pass(false);
    model.set_tail_capture_layer(-1);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    sd_gpu::Ds41EngineOptions opts;
    opts.tieq_cache_gib = 98.0;
    opts.tieq_delta_cache_gib = 0.0;
    opts.max_ctx = 4096;
    opts.max_parallel = 1;
    opts.engram_mode = sd_gpu::EngramMode::kTable;

    std::string text_path;
    std::string out_json  = "/tmp/v9_scientific_audit_wikitext2.json";
    std::string save_ref_path;
    std::string load_ref_path;
    bool base_only = false;
    int eval_len   = kDefaultEvalTokens;
    int warmup_len = kDefaultPromptWarmup;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gguf-dir") == 0 && i + 1 < argc) opts.gguf_dir = argv[++i];
        else if (std::strcmp(argv[i], "--pack-dir") == 0 && i + 1 < argc) opts.tieq_pack_dir = argv[++i];
        else if (std::strcmp(argv[i], "--delta-dir") == 0 && i + 1 < argc) opts.tieq_delta_dir = argv[++i];
        else if (std::strcmp(argv[i], "--text") == 0 && i + 1 < argc) text_path = argv[++i];
        else if (std::strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (std::strcmp(argv[i], "--save-ref") == 0 && i + 1 < argc) save_ref_path = argv[++i];
        else if (std::strcmp(argv[i], "--load-ref") == 0 && i + 1 < argc) load_ref_path = argv[++i];
        else if (std::strcmp(argv[i], "--base-only") == 0) base_only = true;
        else if (std::strcmp(argv[i], "--eval-tokens") == 0 && i + 1 < argc) eval_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup-tokens") == 0 && i + 1 < argc) warmup_len = std::atoi(argv[++i]);
    }
    if (opts.gguf_dir.empty() || opts.tieq_pack_dir.empty() || text_path.empty() || (!base_only && opts.tieq_delta_dir.empty() && load_ref_path.empty())) {
        std::fprintf(stderr, "Usage: %s --gguf-dir DIR --pack-dir DIR --text FILE [--delta-dir DIR | --base-only | --load-ref FILE] [--save-ref FILE] [--eval-tokens 256] [--out-json FILE]\n", argv[0]);
        return 2;
    }

    sd_gpu::Ds41BpeTokenizer tok;
    if (!tok.load_from_gguf(opts.gguf_dir)) {
        std::fprintf(stderr, "[audit] FATAL: tokenizer load failed\n");
        return 1;
    }

    // WikiText-2 から先頭の空行を除いた十分な文章を読み込んでトークナイズ
    std::ifstream fin(text_path);
    if (!fin) {
        std::fprintf(stderr, "[audit] FATAL: cannot open %s\n", text_path.c_str());
        return 1;
    }
    std::string corpus;
    std::string line;
    while (std::getline(fin, line) && corpus.size() < 24000u) {
        if (!line.empty()) {
            corpus += line;
            corpus += '\n';
        }
    }
    std::vector<int32_t> tokens = tok.encode(corpus, true);
    if (static_cast<int>(tokens.size()) < warmup_len + eval_len + 2) {
        std::fprintf(stderr, "[audit] FATAL: too few tokens (%zu)\n", tokens.size());
        return 1;
    }
    std::printf("[audit] Tokenized WikiText-2: warmup=%d, eval=%d (total avail=%zu)\n",
                warmup_len, eval_len, tokens.size());
    std::fflush(stdout);

    sd_gpu::Ds41GpuModel model;
    if (!model.init(opts)) {
        std::fprintf(stderr, "[audit] FATAL: model init failed\n");
        return 1;
    }
    const int top_k = model.config().n_experts_used;
    const double full_mib_per_trig  = static_cast<double>(kDs41Layers * top_k) * kAvgFullTxdrMibPerExp;
    const double pref1_mib_per_trig = static_cast<double>(kDs41Layers * top_k) * kAvgPref1TxdrMibPerExp;

    // Fast base-only evaluation (with optional saved Original MXFP4 reference log-probs)
    if (base_only || !load_ref_path.empty()) {
        std::printf("[audit] Running Base + PM6_Sim probes (base_only=%d, load_ref=%s)...\n",
                    int(base_only), load_ref_path.empty() ? "none" : load_ref_path.c_str());
        std::fflush(stdout);
        EvalRunOut tieq_pm060p = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, true,  true, 6,  0.60f, 0);
        EvalRunOut tieq_pm060m = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, false, true, 6, -0.60f, 0);
        EvalRunOut tieq_sub45p = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, false, true, 6,  0.45f, 1152);
        EvalRunOut tieq_sub45m = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, false, true, 6, -0.45f, 1152);

        double nll_base = 0.0;
        int trig_pm060 = 0, trig_pm060c = 0, trig_sub45 = 0, trig_sub45c = 0;
        for (int i = 0; i < eval_len; ++i) {
            const size_t idx = static_cast<size_t>(i);
            nll_base += tieq_pm060p.nll[idx];
            const bool f0p = (tieq_pm060p.probe_top1[idx] != tieq_pm060p.top1[idx]);
            const bool f0m = (tieq_pm060m.probe_top1[idx] != tieq_pm060p.top1[idx]);
            const bool f1p = (tieq_sub45p.probe_top1[idx] != tieq_pm060p.top1[idx]);
            const bool f1m = (tieq_sub45m.probe_top1[idx] != tieq_pm060p.top1[idx]);
            if (f0p) ++trig_pm060;
            if (f0p || f0m) ++trig_pm060c;
            if (f1p) ++trig_sub45;
            if (f1p || f1m) ++trig_sub45c;
        }
        const double ppl_base = std::exp(nll_base / eval_len);
        std::printf("\n=== WIKITEXT-2 BASE + PM6_SIM AUDIT (N=%d) ===\n", eval_len);
        std::printf("  Base_PPL=%.4f | Trig PM6(0.60)=%.1f%% (%d/%d) | Conj=%.1f%% | Sub1152(0.45)=%.1f%% | Sub1152_Conj=%.1f%%\n",
                    ppl_base,
                    100.0 * trig_pm060 / eval_len, trig_pm060, eval_len,
                    100.0 * trig_pm060c / eval_len,
                    100.0 * trig_sub45 / eval_len,
                    100.0 * trig_sub45c / eval_len);

        if (!load_ref_path.empty()) {
            FILE* fr = std::fopen(load_ref_path.c_str(), "rb");
            if (fr != nullptr) {
                int32_t rh[2] = {0, 0};
                if (std::fread(rh, sizeof(int32_t), 2, fr) == 2 && rh[0] == eval_len) {
                    const int V = rh[1];
                    double kl_o2s = 0.0, kl_s2o = 0.0, nll_ref = 0.0;
                    int match = 0, oc_err = 0, tp060 = 0, tp060c = 0, tp45 = 0, tp45c = 0;
                    std::vector<float> ref_lp(static_cast<size_t>(V));
                    std::vector<double> scores_060(eval_len), scores_45(eval_len);
                    std::vector<int> is_err(eval_len, 0);
                    for (int i = 0; i < eval_len; ++i) {
                        const size_t idx = static_cast<size_t>(i);
                        int32_t r_top1 = 0; double r_nll = 0.0;
                        (void)std::fread(&r_top1, sizeof(int32_t), 1, fr);
                        (void)std::fread(&r_nll, sizeof(double), 1, fr);
                        (void)std::fread(ref_lp.data(), sizeof(float), static_cast<size_t>(V), fr);
                        nll_ref += r_nll;
                        kl_o2s += exact_full_kl(ref_lp, tieq_pm060p.log_probs[idx]);
                        kl_s2o += exact_full_kl(tieq_pm060p.log_probs[idx], ref_lp);
                        scores_060[idx] = tieq_pm060p.probe_kl[idx];
                        scores_45[idx]  = tieq_sub45p.probe_kl[idx];
                        if (tieq_pm060p.top1[idx] == r_top1) {
                            ++match;
                        } else {
                            is_err[idx] = 1;
                            if (tieq_pm060p.p1[idx] >= 0.50f) ++oc_err;
                            const bool f0p = (tieq_pm060p.probe_top1[idx] != tieq_pm060p.top1[idx]);
                            const bool f0m = (tieq_pm060m.probe_top1[idx] != tieq_pm060p.top1[idx]);
                            const bool f1p = (tieq_sub45p.probe_top1[idx] != tieq_pm060p.top1[idx]);
                            const bool f1m = (tieq_sub45m.probe_top1[idx] != tieq_pm060p.top1[idx]);
                            if (f0p) ++tp060;
                            if (f0p || f0m) ++tp060c;
                            if (f1p) ++tp45;
                            if (f1p || f1m) ++tp45c;
                        }
                    }
                    const int n_err = eval_len - match;
                    std::printf("  vs Original_MXFP4 (PPL=%.4f): KL=%.5f (rev=%.5f) | Top1=%.2f%% (%d/%d err, %d OC)\n",
                                std::exp(nll_ref / eval_len), kl_o2s / eval_len, kl_s2o / eval_len,
                                100.0 * match / eval_len, n_err, eval_len, oc_err);
                    std::printf("  PM6(0.60)  : Trig=%.1f%% Prec=%.1f%% Rec=%.1f%% (%d/%d) AUC=%.3f\n",
                                100.0 * trig_pm060 / eval_len,
                                trig_pm060 > 0 ? 100.0 * tp060 / trig_pm060 : 0.0,
                                n_err > 0 ? 100.0 * tp060 / n_err : 0.0, tp060, n_err,
                                calc_auroc(scores_060, is_err));
                    std::printf("  Sub1152(45): Trig=%.1f%% Prec=%.1f%% Rec=%.1f%% (%d/%d) AUC=%.3f\n",
                                100.0 * trig_sub45 / eval_len,
                                trig_sub45 > 0 ? 100.0 * tp45 / trig_sub45 : 0.0,
                                n_err > 0 ? 100.0 * tp45 / n_err : 0.0, tp45, n_err,
                                calc_auroc(scores_45, is_err));
                }
                std::fclose(fr);
            }
        }
        return 0;
    }

    // 1) Original MXFP4 (= Full 40L Bit-Exact TXDR) + 原モデル自体への PM6_Sim 対照実験 (Full θ=0.60 & Sub1152 θ=0.45)
    std::printf("[audit] 1/5 Running Original MXFP4 (= Full TXDR) + PM6_Sim(Full, 0.60) Control...\n"); std::fflush(stdout);
    EvalRunOut orig_pm060 = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, true, 0, true, true, 6, 0.60f, 0);
    if (!save_ref_path.empty()) {
        FILE* fw = std::fopen(save_ref_path.c_str(), "wb");
        if (fw != nullptr) {
            int32_t rh[2] = {eval_len, static_cast<int32_t>(orig_pm060.log_probs[0].size())};
            std::fwrite(rh, sizeof(int32_t), 2, fw);
            for (int i = 0; i < eval_len; ++i) {
                std::fwrite(&orig_pm060.top1[i], sizeof(int32_t), 1, fw);
                std::fwrite(&orig_pm060.nll[i], sizeof(double), 1, fw);
                std::fwrite(orig_pm060.log_probs[i].data(), sizeof(float), orig_pm060.log_probs[i].size(), fw);
            }
            std::fclose(fw);
            std::printf("[audit] Saved Original MXFP4 reference log-probs -> %s\n", save_ref_path.c_str());
        }
    }

    std::printf("[audit] 2/5 Running Original MXFP4 (= Full TXDR) + PM6_Sim(Sub1152, 0.45) Control...\n"); std::fflush(stdout);
    EvalRunOut orig_sub45 = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, true, 0, false, true, 6, 0.45f, 1152);

    // 2) TIEQ1 1.531 bpw (RAM常駐) + PM6_Sim(Full, +0.60 / -0.60) & PM6_Sim(Sub1152, +0.45 / -0.45)
    std::printf("[audit] 3/5 Running TIEQ1 1.531 bpw + PM6_Sim probes...\n"); std::fflush(stdout);
    EvalRunOut tieq_pm060p = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, true,  true, 6,  0.60f, 0);
    EvalRunOut tieq_pm060m = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, false, true, 6, -0.60f, 0);
    EvalRunOut tieq_sub45p = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, false, true, 6,  0.45f, 1152);
    EvalRunOut tieq_sub45m = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, false, 0, false, true, 6, -0.45f, 1152);

    // 3) TXDR Prefix-1 (Tier-2 高速残差) 参照分布
    std::printf("[audit] 4/5 Running TXDR Prefix-1 (Tier-2) evaluation...\n"); std::fflush(stdout);
    EvalRunOut pref1_run = run_teacher_forced_pass(model, tokens, warmup_len, eval_len, true, 1, true, false, 0, 0.0f, 0);

    // 4) 全指標を厳密計算
    std::printf("[audit] 5/5 Computing exact PPL, KL, Top-1, ROC-AUC, and Original-Model Control stats...\n");

    double nll_orig = 0.0, nll_tieq = 0.0, nll_pref1_all = 0.0;
    double kl_orig_tieq = 0.0, kl_tieq_orig = 0.0, kl_orig_pref1_all = 0.0;
    int tieq_match = 0, pref1_all_match = 0;

    std::vector<int> is_err(static_cast<size_t>(eval_len), 0);
    std::vector<int> is_overconf_err(static_cast<size_t>(eval_len), 0);
    int n_err = 0, n_overconf_err = 0;

    for (int i = 0; i < eval_len; ++i) {
        const size_t idx = static_cast<size_t>(i);
        nll_orig      += orig_pm060.nll[idx];
        nll_tieq      += tieq_pm060p.nll[idx];
        nll_pref1_all += pref1_run.nll[idx];
        kl_orig_tieq      += exact_full_kl(orig_pm060.log_probs[idx], tieq_pm060p.log_probs[idx]);
        kl_tieq_orig      += exact_full_kl(tieq_pm060p.log_probs[idx], orig_pm060.log_probs[idx]);
        kl_orig_pref1_all += exact_full_kl(orig_pm060.log_probs[idx], pref1_run.log_probs[idx]);
        if (tieq_pm060p.top1[idx] == orig_pm060.top1[idx]) {
            ++tieq_match;
        } else {
            is_err[idx] = 1;
            ++n_err;
            if (tieq_pm060p.p1[idx] >= 0.50f) {
                is_overconf_err[idx] = 1;
                ++n_overconf_err;
            }
        }
        if (pref1_run.top1[idx] == orig_pm060.top1[idx]) ++pref1_all_match;
    }

    const double ppl_orig      = std::exp(nll_orig / eval_len);
    const double ppl_tieq      = std::exp(nll_tieq / eval_len);
    const double ppl_pref1_all = std::exp(nll_pref1_all / eval_len);

    // 原モデル対照実験の集計:
    //   - Orig_PM_Flip: 原モデル自体が PM6_Sim で argmax を反転する率 (内在的非同変性ベースライン)
    //   - TIEQ_Correct_PM_Flip: TIEQ1 が原モデルと一致している時の反転率 (偽陽性率)
    //   - TIEQ_Err_PM_Flip: TIEQ1 が原モデルと不一致の時の反転率 (真陽性率 = Recall)
    auto summarize_probe = [&](const char* name,
                               const EvalRunOut& orig_ctrl,
                               const EvalRunOut& tieq_p,
                               const EvalRunOut* tieq_m,
                               bool use_pref1_corr) {
        int orig_flips = 0, orig_flips_on_tieq_ok = 0, orig_flips_on_tieq_err = 0;
        int tieq_flips = 0, tp = 0, fp = 0, oc_tp = 0;
        double orig_kl_sum = 0.0, tieq_ok_kl_sum = 0.0, tieq_err_kl_sum = 0.0;
        int n_ok = eval_len - n_err;

        double sel_nll = 0.0, sel_kl = 0.0;
        int sel_match = 0;
        std::vector<double> scores(static_cast<size_t>(eval_len), 0.0);

        for (int i = 0; i < eval_len; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const bool oflip = (orig_ctrl.probe_top1[idx] != orig_pm060.top1[idx]);
            if (oflip) {
                ++orig_flips;
                if (is_err[idx]) ++orig_flips_on_tieq_err; else ++orig_flips_on_tieq_ok;
            }
            orig_kl_sum += orig_ctrl.probe_kl[idx];

            const bool tflip1 = (tieq_p.probe_top1[idx] != tieq_pm060p.top1[idx]);
            const bool tflip2 = (tieq_m != nullptr) && (tieq_m->probe_top1[idx] != tieq_pm060p.top1[idx]);
            const bool trig   = (tflip1 || tflip2);
            const double pkl  = (tieq_m != nullptr) ? std::max(tieq_p.probe_kl[idx], tieq_m->probe_kl[idx]) : tieq_p.probe_kl[idx];
            scores[idx] = pkl;

            if (is_err[idx]) tieq_err_kl_sum += pkl; else tieq_ok_kl_sum += pkl;
            if (trig) {
                ++tieq_flips;
                if (is_err[idx]) {
                    ++tp;
                    if (is_overconf_err[idx]) ++oc_tp;
                } else {
                    ++fp;
                }
                if (use_pref1_corr) {
                    sel_nll += pref1_run.nll[idx];
                    sel_kl  += exact_full_kl(orig_pm060.log_probs[idx], pref1_run.log_probs[idx]);
                    if (pref1_run.top1[idx] == orig_pm060.top1[idx]) ++sel_match;
                } else {
                    sel_nll += orig_pm060.nll[idx];
                    sel_kl  += 0.0;
                    ++sel_match;
                }
            } else {
                sel_nll += tieq_pm060p.nll[idx];
                sel_kl  += exact_full_kl(orig_pm060.log_probs[idx], tieq_pm060p.log_probs[idx]);
                if (tieq_pm060p.top1[idx] == orig_pm060.top1[idx]) ++sel_match;
            }
        }
        const double auroc = calc_auroc(scores, is_err);
        const double prec = (tieq_flips > 0) ? (100.0 * tp / tieq_flips) : 0.0;
        const double rec  = (n_err > 0) ? (100.0 * tp / n_err) : 0.0;
        const double trig_rate = 100.0 * tieq_flips / eval_len;
        const double ssd_mib_tok = (static_cast<double>(tieq_flips) / eval_len) *
                                   (use_pref1_corr ? pref1_mib_per_trig : full_mib_per_trig);
        const double sel_ppl = std::exp(sel_nll / eval_len);

        std::printf(
            "  %-28s | PPL=%.4f | KL=%.5f | Top1=%.2f%% | Trig=%.1f%% | SSD=%.1f MiB/tok | "
            "Prec=%.1f%% Rec=%.1f%% (%d/%d) OC=%d/%d AUC=%.3f | "
            "CTRL_OrigFlip=%.1f%%(ok:%.1f%%/err:%.1f%%) vs TIEQ_Flip(ok:%.1f%%/err:%.1f%%) | "
            "MeanProbeKL orig=%.4f tieq_ok=%.4f tieq_err=%.4f\n",
            name, sel_ppl, sel_kl / eval_len, 100.0 * sel_match / eval_len,
            trig_rate, ssd_mib_tok,
            prec, rec, tp, n_err, oc_tp, n_overconf_err, auroc,
            100.0 * orig_flips / eval_len,
            n_ok > 0 ? 100.0 * orig_flips_on_tieq_ok / n_ok : 0.0,
            n_err > 0 ? 100.0 * orig_flips_on_tieq_err / n_err : 0.0,
            n_ok > 0 ? 100.0 * fp / n_ok : 0.0,
            rec,
            orig_kl_sum / eval_len,
            n_ok > 0 ? tieq_ok_kl_sum / n_ok : 0.0,
            n_err > 0 ? tieq_err_kl_sum / n_err : 0.0);

        std::ostringstream js;
        js << "    \"" << name << "\": {"
           << "\"ppl\": " << sel_ppl
           << ", \"kl_orig_to_sys\": " << (sel_kl / eval_len)
           << ", \"top1_match_pct\": " << (100.0 * sel_match / eval_len)
           << ", \"trigger_rate_pct\": " << trig_rate
           << ", \"triggers\": " << tieq_flips
           << ", \"ssd_mib_per_tok\": " << ssd_mib_tok
           << ", \"precision_pct\": " << prec
           << ", \"recall_pct\": " << rec
           << ", \"tp\": " << tp
           << ", \"fp\": " << fp
           << ", \"overconf_tp\": " << oc_tp
           << ", \"overconf_total\": " << n_overconf_err
           << ", \"kl_auroc\": " << auroc
           << ", \"ctrl_orig_flip_pct\": " << (100.0 * orig_flips / eval_len)
           << ", \"ctrl_orig_flip_on_tieq_ok_pct\": " << (n_ok > 0 ? 100.0 * orig_flips_on_tieq_ok / n_ok : 0.0)
           << ", \"ctrl_orig_flip_on_tieq_err_pct\": " << (n_err > 0 ? 100.0 * orig_flips_on_tieq_err / n_err : 0.0)
           << ", \"tieq_ok_fp_pct\": " << (n_ok > 0 ? 100.0 * fp / n_ok : 0.0)
           << ", \"mean_probe_kl_orig\": " << (orig_kl_sum / eval_len)
           << ", \"mean_probe_kl_tieq_ok\": " << (n_ok > 0 ? tieq_ok_kl_sum / n_ok : 0.0)
           << ", \"mean_probe_kl_tieq_err\": " << (n_err > 0 ? tieq_err_kl_sum / n_err : 0.0)
           << "}";
        return js.str();
    };

    std::printf("\n=== WIKITEXT-2 QUANTITATIVE FIDELITY & ORIGINAL-MODEL PM6_SIM CONTROL (N=%d) ===\n", eval_len);
    std::printf("  %-28s | PPL=%.4f | KL=%.5f | Top1=%.2f%% | SSD=%.1f MiB/tok (100%% reference)\n",
                "Original_MXFP4_TXDR_Full", ppl_orig, 0.0, 100.0, full_mib_per_trig);
    std::printf("  %-28s | PPL=%.4f | KL=%.5f (rev=%.5f) | Top1=%.2f%% (%d/%d err, %d OC) | SSD=0.0 MiB/tok\n",
                "TIEQ1_1531bpw_Base", ppl_tieq, kl_orig_tieq / eval_len, kl_tieq_orig / eval_len,
                100.0 * tieq_match / eval_len, n_err, eval_len, n_overconf_err);
    std::printf("  %-28s | PPL=%.4f | KL=%.5f | Top1=%.2f%% | SSD=%.1f MiB/tok (all-tok Prefix-1)\n",
                "TXDR_Prefix1_AllTok", ppl_pref1_all, kl_orig_pref1_all / eval_len,
                100.0 * pref1_all_match / eval_len, pref1_mib_per_trig);

    std::vector<std::string> entries;
    entries.push_back(summarize_probe("TIEQ1_PM6_060_FullTXDR",    orig_pm060, tieq_pm060p, nullptr,     false));
    entries.push_back(summarize_probe("TIEQ1_PM6_060_Conj_Full",   orig_pm060, tieq_pm060p, &tieq_pm060m,false));
    entries.push_back(summarize_probe("TIEQ1_Sub1152_045_Full",    orig_sub45, tieq_sub45p, nullptr,     false));
    entries.push_back(summarize_probe("TIEQ1_Sub1152_045_Conj",    orig_sub45, tieq_sub45p, &tieq_sub45m,false));
    entries.push_back(summarize_probe("TIEQ1_Sub1152_045_Prefix1", orig_sub45, tieq_sub45p, nullptr,     true));
    entries.push_back(summarize_probe("TIEQ1_PM6_060_Prefix1",     orig_pm060, tieq_pm060p, nullptr,     true));

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"dataset\": \"" << text_path << "\",\n"
       << "  \"warmup_tokens\": " << warmup_len << ",\n"
       << "  \"eval_tokens\": " << eval_len << ",\n"
       << "  \"n_true_errors\": " << n_err << ",\n"
       << "  \"n_overconf_errors\": " << n_overconf_err << ",\n"
       << "  \"baselines\": {\n"
       << "    \"Original_MXFP4_TXDR_Full\": {\"ppl\": " << ppl_orig << ", \"kl_orig_to_sys\": 0.0, \"top1_match_pct\": 100.0, \"ssd_mib_per_tok\": " << full_mib_per_trig << "},\n"
       << "    \"TIEQ1_1531bpw_Base\": {\"ppl\": " << ppl_tieq << ", \"kl_orig_to_sys\": " << (kl_orig_tieq / eval_len)
       << ", \"kl_sys_to_orig\": " << (kl_tieq_orig / eval_len)
       << ", \"top1_match_pct\": " << (100.0 * tieq_match / eval_len) << ", \"ssd_mib_per_tok\": 0.0},\n"
       << "    \"TXDR_Prefix1_AllTok\": {\"ppl\": " << ppl_pref1_all << ", \"kl_orig_to_sys\": " << (kl_orig_pref1_all / eval_len)
       << ", \"top1_match_pct\": " << (100.0 * pref1_all_match / eval_len) << ", \"ssd_mib_per_tok\": " << pref1_mib_per_trig << "}\n"
       << "  },\n"
       << "  \"selective_modes\": {\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        jf << entries[i] << (i + 1 < entries.size() ? ",\n" : "\n");
    }
    jf << "  }\n}\n";
    jf.close();
    std::printf("\n[audit] Saved JSON -> %s\n", out_json.c_str());
    return 0;
}
