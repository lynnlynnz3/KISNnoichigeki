// ============================================================================
// bench_sd_40l_parity.cu
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 (552B MoE, 全 40 層) のクリーンルーム GPU 常駐エンジン
//     を起動し、以下を実測検証する:
//       1. 全 40 層 Greedy 生成（各ステップの top-1 トークン ID・top-5 ロジットを出力）
//       2. 投機検証バッチ tc=1 および tc=6 の実測 40 層ラウンドレイテンシ（内訳付き）
//       3. Engram モード切替 (SD_GPU_ENGRAM_MODE=table|off) による比較
// ============================================================================
#include "sd_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

int main(int argc, char** argv) {
    sd_gpu::Ds41EngineOptions opts;
    opts.engram_mode = sd_gpu::parse_engram_mode_from_env();
    int gen_tokens = 16;
    int bench_rounds = 10;
    std::string dump_logits_path;
    std::vector<int32_t> prompt_tokens = {0, 19923, 14, 1000, 13};  // デフォルト検証用（--tokens で上書き可）

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cache-gb") == 0 && i + 1 < argc) {
            opts.tieq_cache_gib = std::atof(argv[++i]);
        } else if ((std::strcmp(argv[i], "--pack-dir") == 0 || std::strcmp(argv[i], "--tieq-dir") == 0) && i + 1 < argc) {
            opts.tieq_pack_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (std::strcmp(argv[i], "--delta-dir") == 0 && i + 1 < argc) {
            opts.tieq_delta_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            gen_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            bench_rounds = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--engram") == 0 && i + 1 < argc) {
            const char* m = argv[++i];
            opts.engram_mode = (std::strcmp(m, "off") == 0) ? sd_gpu::EngramMode::kOff : sd_gpu::EngramMode::kTable;
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            prompt_tokens.clear();
            std::string s(argv[++i]);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                if (!tok.empty()) prompt_tokens.push_back(std::atoi(tok.c_str()));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }

    sd_gpu::Ds41GpuModel model;
    if (!model.init(opts)) {
        std::fprintf(stderr, "Model init failed!\n");
        return 1;
    }

    // 1. Prefill prompt + Greedy decode gen_tokens
    if (model.moe().has_delta()) model.moe_mut().set_use_delta_pass(true);
    model.reset_sequence();
    sd_gpu::ForwardTimingStats pf_stats{};
    if (!model.forward_tokens(prompt_tokens, 0, false, &pf_stats)) {
        std::fprintf(stderr, "Prefill failed!\n");
        return 1;
    }
    int32_t next_tok = model.argmax_logit(0);

    std::vector<float> logits0;
    model.copy_logits_to_host(0, logits0);
    std::vector<int> order(logits0.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                      [&](int a, int b) { return logits0[a] > logits0[b]; });
    std::printf("\n[PREFILL] M=%zu  total=%.2f ms (embed=%.2f engram=%.2f attn=%.2f ffn_moe=%.2f lm=%.2f)\n",
                prompt_tokens.size(), pf_stats.total_ms, pf_stats.embed_ms, pf_stats.engram_ms,
                pf_stats.attn_ms, pf_stats.ffn_moe_ms, pf_stats.lm_head_ms);
    if (!dump_logits_path.empty()) {
        FILE* fp = std::fopen(dump_logits_path.c_str(), "wb");
        if (fp) { std::fwrite(logits0.data(), sizeof(float), logits0.size(), fp); std::fclose(fp); }
    }
    std::printf("[LOGITS0 TOP5]");
    for (int k = 0; k < 5; ++k) {
        std::printf(" %d(%.4f)", order[k], logits0[order[k]]);
    }
    std::printf("\n");

    std::vector<int32_t> generated;
    generated.push_back(next_tok);
    int cur_pos = static_cast<int>(prompt_tokens.size());

    double dec_t1_sum_ms = 0.0;
    double dec_attn_ms = 0.0, dec_moe_ms = 0.0, dec_eng_ms = 0.0, dec_lm_ms = 0.0;
    model.moe_mut().reset_stats();

    for (int step = 1; step < gen_tokens; ++step) {
        sd_gpu::ForwardTimingStats st{};
        if (!model.forward_tokens({next_tok}, cur_pos, true, &st)) return 1;
        next_tok = model.argmax_logit(0);
        generated.push_back(next_tok);
        ++cur_pos;
        if (step >= 2) {
            dec_t1_sum_ms += st.total_ms;
            dec_attn_ms   += st.attn_ms;
            dec_moe_ms    += st.ffn_moe_ms;
            dec_eng_ms    += st.engram_ms;
            dec_lm_ms     += st.lm_head_ms;
        }
    }

    std::printf("[GREEDY TOKENS (%zu)]:", generated.size());
    for (size_t i = 0; i < generated.size(); ++i) {
        std::printf("%s%d", (i == 0 ? " " : ","), generated[i]);
    }
    std::printf("\n");

    if (gen_tokens > 2) {
        const int n = gen_tokens - 2;
        const double avg = dec_t1_sum_ms / n;
        const uint64_t hits = model.moe().total_hit_exps();
        const uint64_t miss = model.moe().total_miss_exps();
        std::printf("[DECODE tc=1] avg=%.2f ms/tok (%.2f tok/s) | attn=%.2f ffn_moe=%.2f engram=%.2f lm=%.2f | hit=%llu miss=%llu (%.2f%%)\n",
                    avg, 1000.0 / avg, dec_attn_ms / n, dec_moe_ms / n, dec_eng_ms / n, dec_lm_ms / n,
                    static_cast<unsigned long long>(hits), static_cast<unsigned long long>(miss),
                    (hits + miss > 0) ? (100.0 * hits / static_cast<double>(hits + miss)) : 0.0);
    }

    // 2. Speculative verify tc=6 full 40-layer benchmark (no per-layer sync!)
    std::vector<int32_t> batch6(6);
    for (int i = 0; i < 6; ++i) batch6[i] = generated[static_cast<size_t>(i % generated.size())];

    // Warmup 2 rounds
    for (int r = 0; r < 2; ++r) {
        model.forward_tokens(batch6, cur_pos, true, nullptr);
        model.truncate_history(cur_pos);
    }
    model.moe_mut().reset_stats();

    // Unprofiled end-to-end wall clock (ZERO mid-layer syncs!)
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < bench_rounds; ++r) {
        model.forward_tokens(batch6, cur_pos, true, nullptr);
        model.truncate_history(cur_pos);
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count() / bench_rounds;

    const uint64_t h6 = model.moe().total_hit_exps();
    const uint64_t m6 = model.moe().total_miss_exps();

    // 1 profiled round for breakdown
    model.moe_mut().reset_stats();
    model.moe_mut().set_profile_detail(true);
    sd_gpu::ForwardTimingStats prof6{};
    model.forward_tokens(batch6, cur_pos, true, &prof6);
    model.moe_mut().set_profile_detail(false);

    std::printf("\n[VERIFY tc=6 FULL 40-LAYER] wall=%.2f ms/round (NO mid-layer sync!) | hit=%llu miss=%llu (%.2f%%)\n",
                wall_ms, static_cast<unsigned long long>(h6), static_cast<unsigned long long>(m6),
                (h6 + m6 > 0) ? (100.0 * h6 / static_cast<double>(h6 + m6)) : 0.0);
    std::printf("  Breakdown (with sync): total=%.2f ms (embed=%.2f engram=%.2f attn=%.2f ffn_moe=%.2f lm=%.2f)\n",
                prof6.total_ms, prof6.embed_ms, prof6.engram_ms, prof6.attn_ms, prof6.ffn_moe_ms, prof6.lm_head_ms);
    std::printf("  MoE detail (1 round): router=%.2f ms | shexp=%.2f ms | svq8_hits=%.2f ms | miss_io=%.2f ms | bkt=[%llu,%llu,%llu,%llu,%llu,%llu] miss=%llu\n",
                model.moe().stat_router_ms(), model.moe().stat_shexp_ms(),
                model.moe().stat_svq8_ms(), model.moe().stat_miss_io_ms(),
                static_cast<unsigned long long>(model.moe().bucket_hits(1)),
                static_cast<unsigned long long>(model.moe().bucket_hits(2)),
                static_cast<unsigned long long>(model.moe().bucket_hits(3)),
                static_cast<unsigned long long>(model.moe().bucket_hits(4)),
                static_cast<unsigned long long>(model.moe().bucket_hits(5)),
                static_cast<unsigned long long>(model.moe().bucket_hits(6)),
                static_cast<unsigned long long>(model.moe().total_miss_exps()));
    std::printf("  Projected DSpark throughput (mean_len=4.96): %.2f tok/s  (vs llama.cpp V8.3.1 ~31 tok/s!)\n",
                4.96 / (wall_ms * 1e-3));
    return 0;
}
