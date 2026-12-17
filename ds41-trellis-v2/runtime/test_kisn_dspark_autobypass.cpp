// SPDX-License-Identifier: MIT
// Gate-1 CPU 単体検査: kisn_dspark_autobypass.h の全状態遷移を検証する。
#include "kisn_dspark_autobypass.h"

#include <cassert>
#include <cstdio>

int main() {
    using namespace kisn_dspark;

    // Test 1: 既定 OFF 時は一切バイパスしない (オプトイン不変条件)
    {
        AutoBypassConfig cfg;
        cfg.enabled = false;
        AutoBypassController ctrl(2, cfg);
        ctrl.on_begin_turn(0, "空が青く見える理由をわかりやすく3文で説明してください。");
        assert(!ctrl.should_bypass_draft(0));
        ctrl.on_accept(0, 0);
        assert(!ctrl.should_bypass_draft(0));
        assert(ctrl.stats().bypassed_steps == 0);
    }

    // Test 2: 日本語自由文プロンプト -> 即バイパス開始 + クールダウン + 低採択プローブ再バイパス + 高採択プローブ復帰
    {
        AutoBypassConfig cfg;
        cfg.enabled         = true;
        cfg.cooldown_tokens = 3;
        AutoBypassController ctrl(2, cfg);

        ctrl.on_begin_turn(0, "空が青く見える理由（レイリー散乱）を小学生向けに説明してください。");
        assert(ctrl.stats().jp_fastpath_triggers == 1);
        for (int i = 0; i < 3; ++i) {
            assert(ctrl.should_bypass_draft(0));
        }
        // 4 回目はプローブ発行のためバイパスしない
        assert(!ctrl.should_bypass_draft(0));
        ctrl.on_draft_emitted(0);
        // プローブで 2 トークン採択は n_max=4 損益分岐未満のため即再バイパス (kProbeReenableMinAccepted=3)
        ctrl.on_accept(0, 2);
        assert(ctrl.stats().probe_reenter_count == 1);
        for (int i = 0; i < 3; ++i) {
            assert(ctrl.should_bypass_draft(0));
        }
        // 次のプローブで 3 トークン当たれば DSpark 復帰
        assert(!ctrl.should_bypass_draft(0));
        ctrl.on_draft_emitted(0);
        ctrl.on_accept(0, 3);
        assert(ctrl.stats().probe_resume_count == 1);
        assert(!ctrl.should_bypass_draft(0));
    }

    // Test 3: 日本語プロンプトでもコード/数列指示なら事前バイパスしない
    {
        AutoBypassConfig cfg;
        cfg.enabled = true;
        AutoBypassController ctrl(1, cfg);
        ctrl.on_begin_turn(0, "Pythonでフィボナッチ数列を計算する関数を実装してください。");
        assert(ctrl.stats().jp_fastpath_triggers == 0);
        assert(!ctrl.should_bypass_draft(0));
    }

    // Test 4: カメラ/画像入力を含む日本語プロンプトは事前バイパスしない (Vision OCR 保護)
    {
        AutoBypassConfig cfg;
        cfg.enabled = true;
        AutoBypassController ctrl(1, cfg);
        ctrl.on_process_batch(0, true);
        ctrl.on_begin_turn(0, "このカメラ画像に写っている看板の日本語と状況を説明してください。");
        assert(ctrl.stats().vision_exempt_turns == 1);
        assert(ctrl.stats().jp_fastpath_triggers == 0);
        assert(!ctrl.should_bypass_draft(0));
    }

    // Test 5: 英語自由文で採択率低下 -> ウォームアップ後に動的バイパス発動
    {
        AutoBypassConfig cfg;
        cfg.enabled                 = true;
        cfg.warmup_calls            = 4;
        cfg.cooldown_tokens         = 5;
        cfg.min_ema_accepted_tokens = 1.50;
        AutoBypassController ctrl(1, cfg);
        ctrl.on_begin_turn(0, "Explain why speculative decoding speeds up autoregressive inference.");
        assert(ctrl.stats().jp_fastpath_triggers == 0);
        // 4 回連続で 1 トークン採択 (mean_len=2.0 < 2.5)
        for (int i = 0; i < 4; ++i) {
            assert(!ctrl.should_bypass_draft(0));
            ctrl.on_draft_emitted(0);
            ctrl.on_accept(0, 1);
        }
        assert(ctrl.stats().low_acc_triggers == 1);
        assert(ctrl.should_bypass_draft(0));
    }

    // Test 6: コード生成で高採択 (2..3 tok/step) -> 一度もバイパスしない
    {
        AutoBypassConfig cfg;
        cfg.enabled = true;
        AutoBypassController ctrl(1, cfg);
        ctrl.on_begin_turn(0, "Write a Python function merge_intervals.");
        for (int i = 0; i < 20; ++i) {
            assert(!ctrl.should_bypass_draft(0));
            ctrl.on_draft_emitted(0);
            ctrl.on_accept(0, (i % 2 == 0) ? 3 : 2);
        }
        assert(ctrl.stats().bypassed_steps == 0);
        assert(ctrl.stats().low_acc_triggers == 0);
    }

    std::printf("[ALL PASS] kisn_dspark_autobypass Gate-1 CPU self-test (6/6 invariants passed)\n");
    return 0;
}
