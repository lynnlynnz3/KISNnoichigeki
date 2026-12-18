#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 CPU Self-Test for Kimi-K3.1-Pro KTR4 Automaton Margin-Lock Controller."""

from __future__ import annotations

import math
import sys
import numpy as np

from kimi_ktr4_automaton_ecc import (
    KimiKtr4AdapterEvent,
    KimiKtr4Config,
    KimiKtr4EccController,
    build_ktr4_strict_digit_token_ids,
    compute_top1_top2_margin_np,
    estimate_round_exposure,
)


def make_logits(top1_id: int, top1_val: float, top2_id: int, top2_val: float, vocab: int = 32) -> np.ndarray:
    row = np.full(vocab, -10.0, dtype=np.float32)
    row[top2_id] = top2_val
    row[top1_id] = top1_val
    return row


def main() -> int:
    # 1. Default OFF opt-in invariant
    c_off = KimiKtr4EccController()
    assert not c_off.cfg.enabled
    logits = np.stack([make_logits(5, 1.0, 6, 0.99)], axis=0)
    d0 = c_off.evaluate_winner_path(
        ver_logits=logits,
        winner_nodes=[0],
        tree_token_ids=[100],
        committed_prefix_tail=[99],
        exposure=0.50,
        strict_state=True,
    )
    assert not d0.should_verify
    print("[PASS 1/12] Default OFF opt-in invariant")

    spy_events: list[KimiKtr4AdapterEvent] = []
    ctrl = KimiKtr4EccController(
        KimiKtr4Config(
            enabled=True,
            margin_hard_prose=0.80,
            margin_hard_strict=1.40,
            margin_soft=2.00,
            exposure_thresh=0.25,
            min_exp_for_hard=0.05,
            ngram_boost=0.60,
        ),
        adapter_callback=spy_events.append,
    )

    # 2. High margin skips verify even under high exposure
    l_high = np.stack([make_logits(3, 5.0, 4, 1.5)], axis=0)
    d2 = ctrl.evaluate_winner_path(
        ver_logits=l_high,
        winner_nodes=[0],
        tree_token_ids=[10],
        committed_prefix_tail=[9],
        exposure=0.45,
        strict_state=True,
    )
    assert not d2.should_verify and d2.fast_top1_tokens == [3]
    print("[PASS 2/12] High-margin Spark-local fast-path skip")

    # 3. PROSE_BODY low margin (< 0.80) triggers hard_prose
    l_prose = np.stack([make_logits(7, 2.0, 8, 1.4)], axis=0)
    d3 = ctrl.evaluate_winner_path(
        ver_logits=l_prose,
        winner_nodes=[0],
        tree_token_ids=[20],
        committed_prefix_tail=[19],
        exposure=0.45,
        strict_state=False,
    )
    assert d3.should_verify and d3.reason == "hard_prose"
    print("[PASS 3/12] PROSE_BODY hard low-margin trigger")

    # 4. CODE_SYNTAX / FACT_LOCK tightened margin (1.10 < 1.40) triggers hard_strict
    l_code = np.stack([make_logits(11, 3.0, 12, 1.9)], axis=0)
    d4 = ctrl.evaluate_winner_path(
        ver_logits=l_code,
        winner_nodes=[0],
        tree_token_ids=[30],
        committed_prefix_tail=[29],
        exposure=0.18,
        strict_state=True,
    )
    assert d4.should_verify and d4.reason == "hard_strict"
    print("[PASS 4/12] CODE_SYNTAX / FACT_LOCK strict margin trigger")

    # 5. Same margin (1.10) in PROSE with low exposure (0.18 < 0.25) skips!
    d5 = ctrl.evaluate_winner_path(
        ver_logits=l_code,
        winner_nodes=[0],
        tree_token_ids=[31],
        committed_prefix_tail=[29],
        exposure=0.18,
        strict_state=False,
    )
    assert not d5.should_verify
    print("[PASS 5/12] PROSE + low-exposure skip")

    # 6. Exact exposure (k=16, max_cold=-1, fine_m=256) yields 0.0 -> skips!
    exp_exact = estimate_round_exposure(active_k=16, max_cold=-1, fine_m=256, round_lru_sq2_hit_pct=100.0)
    assert exp_exact == 0.0
    d6 = ctrl.evaluate_winner_path(
        ver_logits=l_prose,
        winner_nodes=[0],
        tree_token_ids=[40],
        committed_prefix_tail=[39],
        exposure=exp_exact,
        strict_state=False,
    )
    assert not d6.should_verify
    print("[PASS 6/12] Zero-exposure exact pass skip")

    # 7. n-gram flip learning + boost + Adapter callback
    # Margin 1.20 in PROSE with exposure 0.18 -> initially skipped
    l_ng = np.stack([make_logits(2, 3.2, 5, 2.0)], axis=0)
    d7a = ctrl.evaluate_winner_path(
        ver_logits=l_ng,
        winner_nodes=[0],
        tree_token_ids=[2002],
        committed_prefix_tail=[1001],
        exposure=0.18,
        strict_state=False,
    )
    assert not d7a.should_verify and not d7a.ngram_hit

    flips = ctrl.record_verify_result(
        committed_prefix_tail=[1001],
        winner_token_ids=[2002],
        fast_top1_tokens=[2],
        exact_top1_tokens=[5],
        min_margin_fast=0.6,
        exposure=0.45,
        reason="hard_prose",
        strict_state=False,
        verify_ms=42.0,
    )
    assert flips == 1 and len(spy_events) == 1 and spy_events[0].tok_exact == 5

    # Now (1001, 2002) has ngram boost (+0.60 -> eff_hard = 1.40 > 1.20) -> triggers!
    d7b = ctrl.evaluate_winner_path(
        ver_logits=l_ng,
        winner_nodes=[0],
        tree_token_ids=[2002],
        committed_prefix_tail=[1001],
        exposure=0.18,
        strict_state=False,
    )
    assert d7b.should_verify and d7b.ngram_hit and d7b.reason == "ngram_boosted"
    st = ctrl.stats_dict()
    assert st["rounds_verified"] == 1 and st["rounds_with_top1_change"] == 1
    assert st["round_top1_change_rate_pct"] == 100.0
    assert st["tokens_verified"] == 1 and st["token_top1_disagreements"] == 1
    assert st["ngram_entries"] == 1 and st["ngram_hits"] == 1
    print("[PASS 7/12] n-gram flip memory + boost + adapter callback")

    # 8. Margin exactness with ties, negative values, and NaNs
    arr = np.array([-5.0, -2.5, math.nan, -1.0, -2.5, -1.0], dtype=np.float32)
    t1, m1, ok1 = compute_top1_top2_margin_np(arr)
    assert ok1 and t1 == 3 and abs(m1 - 0.0) < 1e-6
    arr[5] = -3.75
    t2, m2, ok2 = compute_top1_top2_margin_np(arr)
    assert ok2 and t2 == 3 and abs(m2 - 1.5) < 1e-6
    print("[PASS 8/12] NumPy Top-1/Top-2 margin exactness (ties, negatives, NaNs)")

    # 9. Dynamic runtime policy update without server restart
    ctrl.update_policy(margin_hard_prose=0.20, margin_hard_strict=0.30, margin_soft=0.40, verify_active_k=12)
    assert abs(ctrl.cfg.margin_hard_prose - 0.20) < 1e-6 and ctrl.cfg.verify_active_k == 12
    l_dyn = np.stack([make_logits(1, 3.0, 2, 2.5)], axis=0)  # margin = 0.50
    d9a = ctrl.evaluate_winner_path(
        ver_logits=l_dyn, winner_nodes=[0], tree_token_ids=[3003],
        committed_prefix_tail=[3001], exposure=0.45, strict_state=False,
    )
    assert not d9a.should_verify
    ctrl.update_policy(margin_hard_prose=0.90, margin_soft=0.50, verify_active_k=16)  # margin_soft clamps >= hard
    assert ctrl.cfg.margin_soft >= ctrl.cfg.margin_hard_prose and ctrl.cfg.verify_active_k == 16
    d9b = ctrl.evaluate_winner_path(
        ver_logits=l_dyn, winner_nodes=[0], tree_token_ids=[3003],
        committed_prefix_tail=[3001], exposure=0.45, strict_state=False,
    )
    assert d9b.should_verify
    print("[PASS 9/12] Live dynamic runtime policy mutation & clamping")

    # 10. Multi-token-per-round counter separation invariant (never mix rounds and token positions)
    c10 = KimiKtr4EccController(KimiKtr4Config(enabled=True))
    # Round 1: 3 checked tokens, 2 Top-1 disagreements -> 1 changed round (100%), 2/3 token disagreements (66.67%)
    d10_1 = c10.record_verify_result(
        committed_prefix_tail=[10],
        winner_token_ids=[11, 12, 13],
        fast_top1_tokens=[100, 200, 300],
        exact_top1_tokens=[101, 200, 301],
        min_margin_fast=0.3,
        exposure=0.5,
        reason="hard_prose",
        strict_state=False,
        verify_ms=10.0,
    )
    assert d10_1 == 2
    st10_1 = c10.stats_dict()
    assert st10_1["rounds_verified"] == 1
    assert st10_1["rounds_with_top1_change"] == 1
    assert st10_1["round_top1_change_rate_pct"] == 100.0
    assert st10_1["tokens_verified"] == 3
    assert st10_1["token_top1_disagreements"] == 2
    assert abs(st10_1["token_top1_disagreement_pct"] - 66.67) < 0.02

    # Round 2: 2 checked tokens, 0 disagreements -> 1/2 changed rounds (50%), 2/5 token disagreements (40%)
    d10_2 = c10.record_verify_result(
        committed_prefix_tail=[13],
        winner_token_ids=[14, 15],
        fast_top1_tokens=[400, 500],
        exact_top1_tokens=[400, 500],
        min_margin_fast=0.4,
        exposure=0.5,
        reason="hard_prose",
        strict_state=False,
        verify_ms=20.0,
    )
    assert d10_2 == 0
    st10_2 = c10.stats_dict()
    assert st10_2["rounds_verified"] == 2
    assert st10_2["rounds_with_top1_change"] == 1
    assert st10_2["round_top1_change_rate_pct"] == 50.0
    assert st10_2["tokens_verified"] == 5
    assert st10_2["token_top1_disagreements"] == 2
    assert st10_2["token_top1_disagreement_pct"] == 40.0
    print("[PASS 10/12] Strict round-level vs token-level Top-1 disagreement separation")

    # 11. Opt-in strict_token_ids (digit/math protection inside PROSE_BODY)
    c11 = KimiKtr4EccController(
        KimiKtr4Config(
            enabled=True,
            margin_hard_prose=0.20,
            margin_hard_strict=0.70,
            margin_soft=0.80,
            exposure_thresh=0.50,
        )
    )
    logits11 = np.zeros((2, 64), dtype=np.float32)
    # pos 0: prose token (id=5 -> top1=7) margin=0.45 (>= 0.20 prose, < 0.70 strict)
    logits11[0, 7] = 5.45
    logits11[0, 8] = 5.00
    # pos 1: digit token (top1=42 in strict_token_ids) margin=0.45 -> must trigger hard_strict_digit
    logits11[1, 42] = 5.45
    logits11[1, 43] = 5.00
    d11_prose = c11.evaluate_winner_path(
        ver_logits=logits11[:1],
        winner_nodes=[0],
        tree_token_ids=[5],
        committed_prefix_tail=[1, 2],
        exposure=0.20,
        strict_state=False,
        strict_token_ids=frozenset({42, 43}),
    )
    assert not d11_prose.should_verify
    d11_digit = c11.evaluate_winner_path(
        ver_logits=logits11,
        winner_nodes=[0, 1],
        tree_token_ids=[5, 7],
        committed_prefix_tail=[1, 2],
        exposure=0.20,
        strict_state=False,
        strict_token_ids=frozenset({42, 43}),
    )
    assert d11_digit.should_verify
    assert d11_digit.trigger_pos_in_winner == 1
    assert d11_digit.reason == "hard_strict_digit"
    assert d11_digit.strict_state is True
    print("[PASS 11/12] Opt-in strict_token_ids protects digits inside prose without affecting plain prose")

    # 12. build_ktr4_strict_digit_token_ids supports PureTiktokenBPE-like (no __len__, id_to_bytes dict)
    #     and fallback decode-only tokenizers without raising TypeError
    class _MockPureTiktoken:
        def __init__(self) -> None:
            self.id_to_bytes = {
                0: b"hello",
                1: b"186",
                2: b"=",
                3: "東京".encode("utf-8"),
                4: "1868年".encode("utf-8"),
            }

        def decode(self, ids: list[int]) -> str:
            return b"".join(self.id_to_bytes[i] for i in ids).decode("utf-8", errors="replace")

    class _MockDecodeTok:
        vocab_size = 4

        def decode(self, ids: list[int]) -> str:
            return ["abc", "x=5", "日本語", "0"][ids[0]]

    d_pure = build_ktr4_strict_digit_token_ids(_MockPureTiktoken())
    assert d_pure == frozenset({1, 2, 4}), f"unexpected pure ids: {d_pure}"
    d_dec = build_ktr4_strict_digit_token_ids(_MockDecodeTok())
    assert d_dec == frozenset({1, 3}), f"unexpected decode ids: {d_dec}"
    print("[PASS 12/12] build_ktr4_strict_digit_token_ids works on PureTiktokenBPE (no __len__) & decode-only tokenizers")

    print("ALL 12/12 KIMI KTR4 AUTOMATON GATE-1 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
