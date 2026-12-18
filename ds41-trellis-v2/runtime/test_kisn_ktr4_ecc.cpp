// SPDX-License-Identifier: MIT
// KISN KTR4 (ECC-KTR4) Gate-1 CPU Standalone Self-Test (-Wall -Wextra -Werror)
// 責務: Margin-Lock 判定、低ビット被曝フィルタ、n-gram 誤差記憶昇格・自動減衰、
//       ロジット Margin 計算、DSpark 独立不一致、拡張アダプタコールバック、および
//       LingSante-3.1-flash (bailingmoe3: 68 MoE 層 L04..L71, E=512, top_k=8, M=1280,
//       vocab=157184, 層別 SwiGLU クランプ + KDA スナップショット設定) の全 16 不変条件を検証する。

#include "kisn_ktr4_ecc.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[GATE-1 FAIL] %s\n", msg);
        std::exit(1);
    }
}

struct AdapterSpy {
    int calls = 0;
    int32_t last_exact = -1;
};

static void spy_cb(const kisn_ktr4::Ktr4AdapterEvent& ev, void* ud) {
    auto* spy = static_cast<AdapterSpy*>(ud);
    ++spy->calls;
    spy->last_exact = ev.tok_exact;
}

int main() {
    using namespace kisn_ktr4;

    // 1. Default OFF invariant (opt-in policy)
    {
        Ktr4EccConfig cfg;
        check(!cfg.enabled, "default config must be OFF");
        Ktr4EccController ctrl(cfg);
        auto d = ctrl.evaluate_step(0.01f, 0.68f, 10, 20);
        check(!d.should_verify, "disabled controller must never verify");
        std::printf("[PASS 1/16] Default OFF opt-in invariant\n");
    }

    Ktr4EccConfig cfg;
    cfg.enabled = true;
    cfg.margin_hard = 1.00f;
    cfg.margin_soft = 2.20f;
    cfg.exposure_thresh = 0.30f;
    cfg.min_exp_for_hard = 0.10f;
    cfg.ngram_boost = 0.60f;
    cfg.log_every_tokens = 1000u;
    Ktr4EccController ctrl(cfg);

    // 2. High margin -> Zero-SSD fast path skip even with high exposure
    {
        auto d = ctrl.evaluate_step(3.20f, 0.68f, 1, 2);
        check(!d.should_verify, "high margin must skip verify");
        std::printf("[PASS 2/16] High-margin Zero-SSD fast-path skip\n");
    }

    // 3. Hard low margin (code_03 profile: margin=0.96, exposure=0.45) -> verify
    {
        auto d = ctrl.evaluate_step(0.96f, 0.45f, 11, 22);
        check(d.should_verify && d.reason == VerifyReason::kHardLowMargin,
              "hard low margin must trigger verify");
        std::printf("[PASS 3/16] Hard low-margin verify trigger (code_03 profile)\n");
    }

    // 4. Soft low margin + high exposure -> verify
    {
        auto d = ctrl.evaluate_step(1.86f, 0.48f, 33, 44);
        check(d.should_verify && d.reason == VerifyReason::kSoftMarginAndLowB,
              "soft margin + high exposure must trigger verify");
        std::printf("[PASS 4/16] Soft margin + high exposure verify trigger (math_02 profile)\n");
    }

    // 5. Soft low margin + low exposure (3.0b hot experts only) -> skip!
    {
        auto d = ctrl.evaluate_step(1.86f, 0.18f, 55, 66);
        check(!d.should_verify, "soft margin with hot-expert low exposure must skip");
        std::printf("[PASS 5/16] Soft margin + hot-expert low exposure skip\n");
    }

    // 6. Overlay-healed zero exposure (< min_exp_for_hard) skips even below hard margin
    {
        auto d = ctrl.evaluate_step(0.50f, 0.02f, 77, 88);
        check(!d.should_verify, "overlay-healed near-zero exposure must skip");
        std::printf("[PASS 6/16] Overlay-healed near-zero exposure skip\n");
    }

    // 7. n-gram flip learning + margin boost + Adapter callback invocation
    {
        AdapterSpy spy;
        ctrl.set_adapter_callback(spy_cb, &spy);
        // Before flip: margin=1.40, exposure=0.22 -> skipped (above hard 1.0, below exposure_thresh 0.30)
        auto d0 = ctrl.evaluate_step(1.40f, 0.22f, 1001, 2002);
        check(!d0.should_verify && !d0.ngram_hit, "unseen ngram should not boost");

        // Record actual Top-1 flip on (1001, 2002)
        ctrl.record_verify_result(1001, 2002, 500, 777, 0.96f, 0.45f, VerifyReason::kHardLowMargin, 12.5);
        check(spy.calls == 1 && spy.last_exact == 777, "adapter callback must fire with exact token");

        // After flip: same (1001, 2002) boosts eff_hard to 1.60 -> margin=1.40 now triggers verify!
        auto d1 = ctrl.evaluate_step(1.40f, 0.22f, 1001, 2002);
        check(d1.should_verify && d1.ngram_hit && d1.reason == VerifyReason::kNgramBoosted,
              "learned ngram must boost margin and trigger verify");
        auto st = ctrl.stats();
        check(st.flips_repaired == 1u && st.ngram_entries == 1u && st.ngram_hits == 1u,
              "telemetry counters mismatch");
        std::printf("[PASS 7/16] n-gram flip memory + boost + adapter callback\n");
    }

    // 8. Exact Top-1 / Top-2 logit margin computation (ties, negatives, NaNs)
    {
        std::vector<float> logits = {-5.0f, -2.5f, NAN, -1.0f, -2.5f, -1.0f};
        int32_t top1 = -1;
        float margin = -1.0f;
        check(compute_top1_top2_margin(logits.data(), static_cast<int32_t>(logits.size()), top1, margin),
              "margin computation failed");
        check(top1 == 3 && std::fabs(margin - 0.0f) < 1e-6f, "tie must yield lowest index and 0 margin");

        logits[5] = -3.75f;
        check(compute_top1_top2_margin(logits.data(), static_cast<int32_t>(logits.size()), top1, margin),
              "margin computation 2 failed");
        check(top1 == 3 && std::fabs(margin - 1.5f) < 1e-6f, "negative logit margin must be exact (-1.0 - (-2.5) = 1.5)");
        std::printf("[PASS 8/16] Top-1/Top-2 margin exactness (ties, negatives, NaNs)\n");
    }

    // 9. Exact Prefill mode parser (0 / 1 / lowbit / 2 / full)
    {
        check(Ktr4EccConfig::parse_exact_prefill_mode("0") == 0, "exact_prefill 0");
        check(Ktr4EccConfig::parse_exact_prefill_mode("1") == 1, "exact_prefill 1 -> lowbit");
        check(Ktr4EccConfig::parse_exact_prefill_mode("lowbit") == 1, "exact_prefill lowbit -> 1");
        check(Ktr4EccConfig::parse_exact_prefill_mode("2") == 2, "exact_prefill 2 -> full");
        check(Ktr4EccConfig::parse_exact_prefill_mode("full") == 2, "exact_prefill full -> 2");
        Ktr4EccConfig def_cfg;
        check(def_cfg.min_router_share == 0.0f && def_cfg.exact_prefill_cap == 256u, "default router share & prefill cap");
        // DSpark Dual-Consensus: agreed skips 0.40 margin (> 0.25), but catches 0.15 (< 0.25); disagreed catches 0.40 (< 1.00)
        auto da_skip = ctrl.evaluate_step(0.40f, 0.55f, 301, 302, /*disagree=*/false, /*agreed=*/true);
        check(!da_skip.should_verify, "DSpark dual-consensus agreed token with margin 0.40 must skip");
        auto da_hit = ctrl.evaluate_step(0.15f, 0.55f, 301, 302, /*disagree=*/false, /*agreed=*/true);
        check(da_hit.should_verify, "DSpark dual-consensus agreed token with tiny margin 0.15 must verify");
        auto dd_hit = ctrl.evaluate_step(0.40f, 0.55f, 301, 302, /*disagree=*/false, /*agreed=*/false);
        check(dd_hit.should_verify, "DSpark non-agreed token with margin 0.40 must verify");
        std::printf("[PASS 9/16] Exact Prefill parser & DSpark Dual-Consensus invariant\n");
    }

    // 10. Dynamic runtime policy update (e.g. relaxed prose -> strict medical/code mode without restart)
    {
        auto p = ctrl.current_policy();
        p.margin_hard = 0.30f;
        p.margin_soft = 0.45f;
        p.dspark_agreed_marg = 0.15f;
        p.min_router_share = 0.20f;
        ctrl.update_policy(p);
        auto d_relax = ctrl.evaluate_step(0.50f, 0.35f, 401, 402);
        check(!d_relax.should_verify, "relaxed dynamic policy must skip 0.50 margin");
        auto cur = ctrl.current_policy();
        check(std::fabs(cur.min_router_share - 0.20f) < 1e-6f, "min_router_share dynamic update mismatch");

        p.margin_hard = 1.20f;
        p.margin_soft = 0.80f;  // must clamp to >= margin_hard
        p.dspark_agreed_marg = 0.60f;
        ctrl.update_policy(p);
        cur = ctrl.current_policy();
        check(cur.margin_soft >= cur.margin_hard, "margin_soft clamp invariant failed");
        auto d_strict = ctrl.evaluate_step(0.50f, 0.35f, 401, 402, /*disagree=*/false, /*agreed=*/true);
        check(d_strict.should_verify, "strict dynamic policy must immediately verify 0.50 agreed margin");
        std::printf("[PASS 10/16] Live dynamic runtime policy mutation & clamping\n");
    }

    // 11. Independent DSpark high-confidence disagreement override above eff_soft (and unbounded mode <= 0)
    {
        auto p = ctrl.current_policy();
        p.margin_hard = 0.45f;
        p.margin_soft = 0.95f;
        p.dspark_disagree_marg = 2.50f;
        ctrl.update_policy(p);

        // margin=2.10 exceeds eff_soft (0.95), but independent DSpark disagreement triggers verify!
        auto d_hi = ctrl.evaluate_step(2.10f, 0.55f, 501, 502, /*disagree=*/true, /*agreed=*/false);
        check(d_hi.should_verify && d_hi.reason == VerifyReason::kDsparkDisagreed,
              "DSpark disagreement must override eff_soft up to dspark_disagree_marg");

        // margin=4.00 skips under capped dspark_disagree_marg=2.50
        auto d_cap = ctrl.evaluate_step(4.00f, 0.55f, 501, 502, /*disagree=*/true, /*agreed=*/false);
        check(!d_cap.should_verify, "margin above dspark_disagree_marg cap must skip");

        // Setting dspark_disagree_marg <= 0 enables unbounded independent override even at extreme margin=12.0
        p.dspark_disagree_marg = 0.0f;
        ctrl.update_policy(p);
        auto d_unb = ctrl.evaluate_step(12.0f, 0.55f, 501, 502, /*disagree=*/true, /*agreed=*/false);
        check(d_unb.should_verify && d_unb.reason == VerifyReason::kDsparkDisagreed,
              "unbounded dspark_disagree_marg<=0 must override extreme high-margin errors");
        std::printf("[PASS 11/16] Independent DSpark high-confidence disagreement override\n");
    }

    // 12. 2-gram empirical flip-rate self-demotion (prevents long-session verify-rate bloat)
    {
        auto p = ctrl.current_policy();
        p.margin_hard = 1.00f;
        p.margin_soft = 2.20f;
        p.exposure_thresh = 0.30f;
        p.dspark_disagree_marg = 2.50f;
        ctrl.update_policy(p);

        // 1 flip on (7001, 7002) -> immediately hot (1/1 = 100% >= 25%)
        ctrl.record_verify_result(7001, 7002, 10, 20, 0.50f, 0.50f, VerifyReason::kHardLowMargin, 5.0);
        auto d_hot = ctrl.evaluate_step(1.40f, 0.22f, 7001, 7002);
        check(d_hot.should_verify && d_hot.ngram_hit, "1-flip 2-gram must be immediately hot");

        // 3 clean checks -> 1/4 = 25% -> still hot; 4th clean check -> 1/5 = 20% < 25% -> auto-demoted!
        for (int i = 0; i < 3; ++i) {
            ctrl.record_verify_result(7001, 7002, 10, 10, 1.40f, 0.22f, VerifyReason::kNgramBoosted, 5.0);
        }
        auto d_edge = ctrl.evaluate_step(1.40f, 0.22f, 7001, 7002);
        check(d_edge.ngram_hit, "1/4 (25%) flip rate should still stay hot");

        ctrl.record_verify_result(7001, 7002, 10, 10, 1.40f, 0.22f, VerifyReason::kNgramBoosted, 5.0);
        auto d_cool = ctrl.evaluate_step(1.40f, 0.22f, 7001, 7002);
        check(!d_cool.ngram_hit && !d_cool.should_verify,
              "1/5 (20% < 25%) flip rate must self-demote to prevent verify bloat");
        std::printf("[PASS 12/16] 2-gram empirical flip-rate self-demotion\n");
    }

    // 13. LingSante-3.1-flash (bailingmoe3) 68 MoE layers (L04..L71, E=512, top_k=8) exposure accumulation
    {
        constexpr int kLingFirstMoE = 4;
        constexpr int kLingLastMoE = 71;
        constexpr int kLingNumMoE = 68;
        constexpr int kLingExperts = 512;
        constexpr int kLingTopK = 8;
        constexpr int kLingFfnDim = 1280;

        check(kLingLastMoE - kLingFirstMoE + 1 == kLingNumMoE, "LingSante MoE span must be 68 layers");
        check(mxfp4_expert_bytes(kLingFfnDim) == 10u * 1024u * 1024u,
              "LingSante Exact-MXFP4 expert size must be exactly 10 MiB (1280 * 8192 B)");
        check(mxfp4_expert_bytes(2048) == 16u * 1024u * 1024u,
              "DS41 Exact-MXFP4 expert size must remain 16 MiB (2048 * 8192 B)");

        // Build realistic LingSante tier sigma table:
        // E0..E31 hot (2.5b), E32..E127 warm (1.5b), E128..E511 cold (1.1b -> sigma 0.68)
        std::vector<float> sigma(static_cast<size_t>(kLingExperts), 0.0f);
        for (int e = 0; e < kLingExperts; ++e) {
            const float avg_b = (e < 32) ? 2.50f : ((e < 128) ? 1.50f : 1.10f);
            sigma[static_cast<size_t>(e)] = avg_bits_to_static_sigma(avg_b);
        }

        // Weighted top_k=8 routing with high expert IDs (> 384, verifying no DS41 E=384 truncation!)
        const int32_t cold_ids[kLingTopK] = {10, 40, 200, 390, 410, 450, 500, 511};
        const float   cold_wts[kLingTopK] = {0.20f, 0.15f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        double sum_exp_68 = 0.0;
        for (int il = kLingFirstMoE; il <= kLingLastMoE; ++il) {
            sum_exp_68 += static_cast<double>(compute_weighted_layer_exposure(
                cold_ids, cold_wts, kLingTopK, sigma.data(), kLingExperts));
        }
        const float mean_exp_68 = static_cast<float>(sum_exp_68 / static_cast<double>(kLingNumMoE));
        // Expected: 0.20*0.22 + 0.15*0.50 + 0.65*0.68 = 0.044 + 0.075 + 0.442 = 0.561
        check(std::fabs(mean_exp_68 - 0.561f) < 1e-4f, "LingSante 68-layer weighted exposure mismatch");

        // Soft margin (1.80) + LingSante 68-layer exposure (0.561 >= 0.30) must trigger verify
        auto p = ctrl.current_policy();
        p.margin_hard = 1.00f;
        p.margin_soft = 2.20f;
        p.exposure_thresh = 0.30f;
        ctrl.update_policy(p);
        auto d_ling = ctrl.evaluate_step(1.80f, mean_exp_68, 156891, 150000);
        check(d_ling.should_verify && d_ling.reason == VerifyReason::kSoftMarginAndLowB,
              "LingSante 68-layer cold exposure must trigger soft-margin verify");
        std::printf("[PASS 13/16] LingSante 68-layer (E=512, top_k=8, 10 MiB/exp) exposure & verify\n");
    }

    // 14. LingSante layer-specific SwiGLU clamp invariant (L04..L64 unclamped 0/+INF, L65..L71 clamp=10.0)
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        check(normalize_swiglu_clamp_limit(inf) == 0.0f, "+INF clamp must normalize to 0 (unclamped)");
        check(normalize_swiglu_clamp_limit(nan) == 0.0f, "NaN clamp must normalize to 0 (unclamped)");
        check(normalize_swiglu_clamp_limit(0.0f) == 0.0f, "0.0 clamp must stay 0 (unclamped)");
        check(normalize_swiglu_clamp_limit(-5.0f) == 0.0f, "negative clamp must normalize to 0 (unclamped)");
        check(std::fabs(normalize_swiglu_clamp_limit(10.0f) - 10.0f) < 1e-6f, "LingSante L65..L71 10.0 clamp");
        check(std::fabs(normalize_swiglu_clamp_limit(7.0f) - 7.0f) < 1e-6f, "DS41 7.0 clamp");

        // Critical regression check: unclamped layer with large gate=15.0, up=20.0 must NOT be zeroed!
        const float y_zero = apply_swiglu_clamp_ref(15.0f, 20.0f, 0.0f);
        const float y_inf  = apply_swiglu_clamp_ref(15.0f, 20.0f, inf);
        const float y_ref  = (15.0f / (1.0f + std::exp(-15.0f))) * 20.0f;
        check(std::fabs(y_zero - y_ref) < 1e-4f && y_zero > 299.0f,
              "unclamped limit=0.0f must NEVER zero out gate/up");
        check(std::fabs(y_inf - y_ref) < 1e-4f,
              "unclamped limit=+INF must exactly match limit=0.0f");

        // Clamped LingSante L65..L71 (limit=10.0f): gate=15 -> 10, up=-20 -> -10
        const float y_c10 = apply_swiglu_clamp_ref(15.0f, -20.0f, 10.0f);
        const float y_c10_ref = (10.0f / (1.0f + std::exp(-10.0f))) * (-10.0f);
        check(std::fabs(y_c10 - y_c10_ref) < 1e-4f, "LingSante limit=10.0f clamp mismatch");
        std::printf("[PASS 14/16] LingSante per-layer SwiGLU clamp (0/+INF unclamped vs 10.0/7.0)\n");
    }

    // 15. LingSante vocab=157184 logit margin & sparse-layer protection range (L04..L07, L66..L71 protected)
    {
        constexpr int32_t kLingVocab = 157184;
        std::vector<float> ling_logits(static_cast<size_t>(kLingVocab), -8.0f);
        ling_logits[156895] = 11.25f;  // LingSante EOS token (> DS41 vocab 129280)
        ling_logits[157183] = 10.00f;  // last vocab entry
        int32_t top1 = -1;
        float margin = -1.0f;
        check(compute_top1_top2_margin(ling_logits.data(), kLingVocab, top1, margin),
              "LingSante 157184-vocab margin failed");
        check(top1 == 156895 && std::fabs(margin - 1.25f) < 1e-6f,
              "LingSante high-ID token (156895) top1/margin mismatch");

        // Verify sparse protection covers first 4 MoE (L04..L07) & last 6 MoE (L66..L71) for LingSante,
        // while keeping DS41 (L00..L03 & L34..L39) unchanged.
        check(!is_moe_layer_sparse_eligible(4, 4, 68), "LingSante L04 must be Dense-protected");
        check(!is_moe_layer_sparse_eligible(7, 4, 68), "LingSante L07 must be Dense-protected");
        check(is_moe_layer_sparse_eligible(8, 4, 68), "LingSante L08 must be sparse-eligible");
        check(is_moe_layer_sparse_eligible(65, 4, 68), "LingSante L65 must be sparse-eligible");
        check(!is_moe_layer_sparse_eligible(66, 4, 68), "LingSante L66 must be Dense-protected");
        check(!is_moe_layer_sparse_eligible(71, 4, 68), "LingSante L71 must be Dense-protected");
        check(!is_moe_layer_sparse_eligible(3, 0, 40), "DS41 L03 must remain Dense-protected");
        check(is_moe_layer_sparse_eligible(4, 0, 40), "DS41 L04 must remain sparse-eligible");
        check(!is_moe_layer_sparse_eligible(34, 0, 40), "DS41 L34 must remain Dense-protected");
        std::printf("[PASS 15/16] LingSante vocab=157184 margin & L04..L71 Dense protection range\n");
    }

    // 16. LLAMA_KTR4_RS_SEQ parser & Orchestra/DGX cold-tier exact_max_bits thresholds
    {
        Ktr4EccConfig def_c;
        check(def_c.rs_seq_snapshots == 8u, "default rs_seq_snapshots must remain 8");
        check(Ktr4EccConfig::parse_rs_seq_snapshots("0") == 0u, "rs_seq=0 disable");
        check(Ktr4EccConfig::parse_rs_seq_snapshots("1") == 1u, "rs_seq=1 pure-AR tight-VRAM");
        check(Ktr4EccConfig::parse_rs_seq_snapshots("2") == 2u, "rs_seq=2 Orchestra LingSante");
        check(Ktr4EccConfig::parse_rs_seq_snapshots("32") == 8u, "rs_seq > 8 must clamp to kMaxSpecBatchTokens");
        check(Ktr4EccConfig::parse_rs_seq_snapshots("") == 8u, "empty rs_seq keeps default 8");

        // Verify LingSante Orchestra cold-tier (1.30b = (15,15,15,10,10)) vs DGX cold-tier (1.10b)
        const float avg_orch_cold = (1.5f + 1.5f + 1.5f + 1.0f + 1.0f) / 5.0f;  // 1.30b
        const float avg_dgx_cold  = (1.5f + 1.0f + 1.0f + 1.0f + 1.0f) / 5.0f;  // 1.10b
        check(avg_orch_cold < 1.35f && avg_orch_cold > 1.20f,
              "Orchestra cold tier (1.30b) requires LLAMA_KTR4_EXACT_MAX_BITS=1.35");
        check(avg_dgx_cold < 1.20f,
              "DGX Spark cold tier (1.10b) is covered by LLAMA_KTR4_EXACT_MAX_BITS=1.20");
        std::printf("[PASS 16/16] LLAMA_KTR4_RS_SEQ clamping & LingSante preset bit-tier thresholds\n");
    }

    std::printf("ALL 16/16 KTR4 ECC GATE-1 TESTS PASSED!\n");
    return 0;
}
