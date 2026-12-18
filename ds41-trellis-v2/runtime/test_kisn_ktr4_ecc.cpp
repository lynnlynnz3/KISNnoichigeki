// SPDX-License-Identifier: MIT
// KISN KTR4 (ECC-KTR4) Gate-1 CPU Standalone Self-Test (-Wall -Wextra -Werror)
// 責務: Margin-Lock 判定、低ビット被曝フィルタ、n-gram 誤差記憶昇格・自動減衰、
//       ロジット Margin 計算、DSpark 独立不一致、拡張アダプタコールバックの全 12 不変条件を検証する。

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
        std::printf("[PASS 1/12] Default OFF opt-in invariant\n");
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
        std::printf("[PASS 2/12] High-margin Zero-SSD fast-path skip\n");
    }

    // 3. Hard low margin (code_03 profile: margin=0.96, exposure=0.45) -> verify
    {
        auto d = ctrl.evaluate_step(0.96f, 0.45f, 11, 22);
        check(d.should_verify && d.reason == VerifyReason::kHardLowMargin,
              "hard low margin must trigger verify");
        std::printf("[PASS 3/12] Hard low-margin verify trigger (code_03 profile)\n");
    }

    // 4. Soft low margin + high exposure -> verify
    {
        auto d = ctrl.evaluate_step(1.86f, 0.48f, 33, 44);
        check(d.should_verify && d.reason == VerifyReason::kSoftMarginAndLowB,
              "soft margin + high exposure must trigger verify");
        std::printf("[PASS 4/12] Soft margin + high exposure verify trigger (math_02 profile)\n");
    }

    // 5. Soft low margin + low exposure (3.0b hot experts only) -> skip!
    {
        auto d = ctrl.evaluate_step(1.86f, 0.18f, 55, 66);
        check(!d.should_verify, "soft margin with hot-expert low exposure must skip");
        std::printf("[PASS 5/12] Soft margin + hot-expert low exposure skip\n");
    }

    // 6. Overlay-healed zero exposure (< min_exp_for_hard) skips even below hard margin
    {
        auto d = ctrl.evaluate_step(0.50f, 0.02f, 77, 88);
        check(!d.should_verify, "overlay-healed near-zero exposure must skip");
        std::printf("[PASS 6/12] Overlay-healed near-zero exposure skip\n");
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
        std::printf("[PASS 7/12] n-gram flip memory + boost + adapter callback\n");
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
        std::printf("[PASS 8/12] Top-1/Top-2 margin exactness (ties, negatives, NaNs)\n");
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
        std::printf("[PASS 9/12] Exact Prefill parser & DSpark Dual-Consensus invariant\n");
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
        std::printf("[PASS 10/12] Live dynamic runtime policy mutation & clamping\n");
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
        std::printf("[PASS 11/12] Independent DSpark high-confidence disagreement override\n");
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
        std::printf("[PASS 12/12] 2-gram empirical flip-rate self-demotion\n");
    }

    std::printf("ALL 12/12 KTR4 ECC GATE-1 TESTS PASSED!\n");
    return 0;
}
