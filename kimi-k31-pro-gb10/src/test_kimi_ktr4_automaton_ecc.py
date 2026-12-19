#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 CPU Self-Test for Kimi-K3.1-Pro KTR4 Automaton Margin-Lock Controller."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import numpy as np

from kimi_ktr4_automaton_ecc import (
    KimiKtr4AdapterEvent,
    KimiKtr4Config,
    KimiKtr4EccController,
    append_ktr4_awake_flip_event,
    build_ktr4_redundant_prose_token_ids,
    build_ktr4_strict_digit_token_ids,
    build_ktr4_token_importance_table,
    compute_top1_top2_ids_and_margin_np,
    compute_top1_top2_margin_np,
    estimate_round_exposure,
)
from kimi_ktr4_sleep_consolidate import (
    analyze_awake_flip_log,
    execute_dram_sleep_prewarm,
    merge_sleep_consolidation_plan,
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
    print("[PASS 12/15] build_ktr4_strict_digit_token_ids works on PureTiktokenBPE (no __len__) & decode-only tokenizers")

    # 13. Unified info-weighted exposure gate: protects BOTH top1=digit AND top2=digit (e.g. "194年" vs "1949")
    #     and automatically skips when physical exposure is 0.0
    c13 = KimiKtr4EccController(
        KimiKtr4Config(
            enabled=True,
            use_info_weighted_exposure=True,
            margin_hard_prose=0.25,
            margin_soft=0.70,
            exposure_thresh=0.42,
            info_weight_digit=2.5,
            info_weight_strict=1.6,
            info_weight_content=1.0,
            info_weight_redundant=0.35,
        )
    )
    # top1=20 ("年", non-digit), top2=42 ("9", digit), margin=0.50 -> eff_exp=0.45*2.5=1.125 >= 0.42, eff_margin=0.625 > 0.50 -> VERIFY!
    l_top2_digit = np.stack([make_logits(20, 5.50, 42, 5.00, vocab=64)], axis=0)
    d13_hit = c13.evaluate_winner_path(
        ver_logits=l_top2_digit,
        winner_nodes=[0],
        tree_token_ids=[10],
        committed_prefix_tail=[1, 2],
        exposure=0.45,
        strict_state=False,
        strict_token_ids=frozenset({42}),
        redundant_token_ids=frozenset({50, 51}),
    )
    assert d13_hit.should_verify and d13_hit.reason == "info_exp_digit" and d13_hit.strict_state is True
    # Zero physical exposure (exact pass) must skip even on digits
    d13_exact = c13.evaluate_winner_path(
        ver_logits=l_top2_digit,
        winner_nodes=[0],
        tree_token_ids=[10],
        committed_prefix_tail=[1, 2],
        exposure=0.0,
        strict_state=False,
        strict_token_ids=frozenset({42}),
        redundant_token_ids=frozenset({50, 51}),
    )
    assert not d13_exact.should_verify
    print("[PASS 13/15] Unified E_eff=E_lowbit*W_info catches top2=digit ('194年' vs '1949') and skips exact-0 exposure")

    # 14. Redundant prose pair (e.g. は/が) lowers E_eff below exposure_thresh -> skips cleanly,
    #     while content/kanji pair with tight margin (<0.25) still verifies!
    l_redundant = np.stack([make_logits(50, 5.10, 51, 5.00, vocab=64)], axis=0)  # margin=0.10, both redundant
    d14_red = c13.evaluate_winner_path(
        ver_logits=l_redundant,
        winner_nodes=[0],
        tree_token_ids=[10],
        committed_prefix_tail=[1, 2],
        exposure=0.45,
        strict_state=False,
        strict_token_ids=frozenset({42}),
        redundant_token_ids=frozenset({50, 51}),
    )
    assert not d14_red.should_verify, f"redundant pair should skip, got {d14_red}"
    l_content_tight = np.stack([make_logits(15, 5.15, 16, 5.00, vocab=64)], axis=0)  # margin=0.15, content kanji
    d14_content = c13.evaluate_winner_path(
        ver_logits=l_content_tight,
        winner_nodes=[0],
        tree_token_ids=[10],
        committed_prefix_tail=[1, 2],
        exposure=0.45,
        strict_state=False,
        strict_token_ids=frozenset({42}),
        redundant_token_ids=frozenset({50, 51}),
    )
    assert d14_content.should_verify and d14_content.reason == "info_exp_content"
    print("[PASS 14/15] Unified E_eff skips redundant prose forks (は/が) while protecting tight content flips")

    # 15. build_ktr4_redundant_prose_token_ids structural Unicode rule check
    class _MockRedundantTok:
        def __init__(self) -> None:
            self.id_to_bytes = {
                0: "は".encode("utf-8"),
                1: "です".encode("utf-8"),
                2: "、".encode("utf-8"),
                3: "かいせき".encode("utf-8"),  # 4-char hiragana reading -> must NOT be redundant
                4: "奉化".encode("utf-8"),      # Kanji proper noun -> must NOT be redundant
                5: b"1949",                     # Digits -> must NOT be redundant
                6: b"hello",                    # English content -> must NOT be redundant
                7: b" , ",                      # Punct/space -> redundant
            }

    r_ids = build_ktr4_redundant_prose_token_ids(_MockRedundantTok())
    assert r_ids == frozenset({0, 1, 2, 7}), f"unexpected redundant ids: {r_ids}"
    t1_id, t2_id, mg, ok_t = compute_top1_top2_ids_and_margin_np(make_logits(9, 4.0, 4, 3.25, vocab=16))
    assert ok_t and t1_id == 9 and t2_id == 4 and abs(mg - 0.75) < 1e-6
    print("[PASS 15/20] build_ktr4_redundant_prose_token_ids structural rule & top1/top2 ID helper exact")

    # 16. Continuous token self-information importance table: catches rare kanji UTF-8 byte-fallback
    #     ('誇' vs '誰'), high-rank rare medical token ('心室'), and digits, while down-weighting particles!
    class _MockInfoTok:
        def __init__(self) -> None:
            self.id_to_bytes = {
                0: "は".encode("utf-8"),          # redundant particle -> 0.35
                1: "が".encode("utf-8"),          # redundant particle -> 0.35
                2: b"9",                          # ASCII digit -> 2.5
                3: b"\x87",                       # incomplete UTF-8 continuation byte (誇) -> 2.0
                4: b"\xb0",                       # incomplete UTF-8 continuation byte (誰) -> 2.0
                5: "季節".encode("utf-8"),        # low-rank common kanji -> ~0.85
                99: "心室".encode("utf-8"),       # top-rank rare medical term (99/99=1.0) -> 2.20
            }

        def decode(self, ids: list[int]) -> str:
            return b"".join(self.id_to_bytes[i] for i in ids if i in self.id_to_bytes).decode("utf-8", errors="replace")

    mock_info_tok = _MockInfoTok()
    imp_tbl, imp_cnt = build_ktr4_token_importance_table(mock_info_tok)
    assert imp_cnt["digit"] == 1 and imp_cnt["byte_fallback"] == 2 and imp_cnt["redundant"] == 2
    assert abs(float(imp_tbl[0]) - 0.35) < 1e-5 and abs(float(imp_tbl[2]) - 2.5) < 1e-5
    assert abs(float(imp_tbl[3]) - 2.0) < 1e-5 and float(imp_tbl[99]) > 2.15 and float(imp_tbl[5]) < 1.20
    print("[PASS 16/20] Continuous self-information importance table (digits, UTF-8 byte-fallback, BPE rarity, redundant)")

    # 17. Unified controller using continuous importance table catches rare kanji byte-fallback ('誇' vs '誰')
    #     and rare medical ('心室') while skipping particle fork ('は' vs 'が')!
    c17 = KimiKtr4EccController(
        KimiKtr4Config(
            enabled=True,
            use_info_weighted_exposure=True,
            margin_hard_prose=0.18,
            margin_soft=0.65,
            exposure_thresh=0.42,
        )
    )
    # 誇(id=3) vs 誰(id=4) with margin=0.30 (> 0.18 content, < 0.18*2.0=0.36 byte-fallback!) -> VERIFY!
    l_kanji_byte = np.stack([make_logits(4, 5.30, 3, 5.00, vocab=100)], axis=0)
    d17_kanji = c17.evaluate_winner_path(
        ver_logits=l_kanji_byte,
        winner_nodes=[0],
        tree_token_ids=[5],
        committed_prefix_tail=[1],
        exposure=0.45,
        strict_state=False,
        strict_token_ids=frozenset({2}),
        token_importance_table=imp_tbl,
    )
    assert d17_kanji.should_verify and d17_kanji.reason == "info_exp_high_info"
    # 心室(id=99, w=2.20) vs 季節(id=5) with margin=0.35 (< 0.18*2.20=0.396) -> VERIFY!
    l_med = np.stack([make_logits(5, 5.35, 99, 5.00, vocab=100)], axis=0)
    d17_med = c17.evaluate_winner_path(
        ver_logits=l_med,
        winner_nodes=[0],
        tree_token_ids=[5],
        committed_prefix_tail=[1],
        exposure=0.45,
        strict_state=False,
        strict_token_ids=frozenset({2}),
        token_importance_table=imp_tbl,
    )
    assert d17_med.should_verify and d17_med.reason == "info_exp_high_info"
    # は(0) vs が(1) with margin=0.05 -> SKIP!
    l_part = np.stack([make_logits(0, 5.05, 1, 5.00, vocab=100)], axis=0)
    d17_part = c17.evaluate_winner_path(
        ver_logits=l_part,
        winner_nodes=[0],
        tree_token_ids=[5],
        committed_prefix_tail=[1],
        exposure=0.45,
        strict_state=False,
        strict_token_ids=frozenset({2}),
        token_importance_table=imp_tbl,
    )
    assert not d17_part.should_verify
    print("[PASS 17/20] Continuous table catches rare kanji ('誇'/'誰') & medical ('心室') while skipping ('は'/'が')")

    # 18. Awake flip JSONL logging + 2-bit degradation analyzer
    with tempfile.TemporaryDirectory() as td:
        log_p = Path(td) / "awake_flips.jsonl"
        append_ktr4_awake_flip_event(
            log_p,
            KimiKtr4AdapterEvent(1, 2, 4, 3, 0.25, 0.45, "info_exp_high_info", False),
            tok=mock_info_tok,
        )
        append_ktr4_awake_flip_event(
            log_p,
            KimiKtr4AdapterEvent(2, 5, 5, 2, 0.40, 0.45, "info_exp_digit", True),
            tok=mock_info_tok,
        )
        rep = analyze_awake_flip_log(log_p, importance_table=imp_tbl)
        assert rep["events_total"] == 2
        assert rep["by_class"]["digit_or_math"] == 1
        assert rep["by_class"]["rare_kanji_or_high_info"] == 1
    print("[PASS 18/20] Awake hippocampus flip JSONL logging & 2-bit degradation classifier")

    # 19. Sleep consolidation (Method A: zero demotion, VRAM promotion + DRAM Tier-2 overflow + ngram persistence)
    base_snap = {"layers": {"1": [10, 11, 12, 13], "2": [20, 21]}}
    awake_snap = {"layers": {"1": [99, 100, 12], "2": [88]}}
    c17.record_verify_result(
        committed_prefix_tail=[7],
        winner_token_ids=[8],
        fast_top1_tokens=[4],
        exact_top1_tokens=[3],
        min_margin_fast=0.2,
        exposure=0.45,
        reason="info_exp_high_info",
        strict_state=False,
        verify_ms=100.0,
    )
    ng_exported = c17.export_ngram_entries()
    v_snap, d_plan = merge_sleep_consolidation_plan(
        base_snapshot=base_snap,
        awake_snapshot=awake_snap,
        ngram_entries=ng_exported,
        vram_cap_per_layer=3,
        dram_cap_per_layer=4,
        awake_boost=3.0,
    )
    assert 99 in v_snap["layers"]["1"] and 100 in v_snap["layers"]["1"]
    # Zero demotion: displaced base experts (e.g., 10, 11, 13) stay alive in Tier-2 DRAM plan!
    all_l1 = set(v_snap["layers"]["1"]) | set(d_plan["layers"]["1"])
    assert {10, 11, 12, 13, 99, 100}.issubset(all_l1)
    c_morning = KimiKtr4EccController(KimiKtr4Config(enabled=True))
    assert c_morning.load_ngram_entries(d_plan["ngram_entries"]) == 1
    assert c_morning.lookup_ngram_hot(7, 8) is True
    print("[PASS 19/20] Sleep consolidation merges VRAM+DRAM with zero expert loss & persists 2-gram table")

    # 20. execute_dram_sleep_prewarm calls warm_dram_sq2_layer cleanly on mock MOE
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "layer_001_moe_sq2.bin").write_bytes(b"sq2")
        (root / "layer_002_moe_sq2.bin").write_bytes(b"sq2")
        warmed_calls: list[tuple[int, list[int]]] = []

        class _MockMoe:
            def warm_dram_sq2_layer(self, sq2_path: str, layer_idx: int, eids: list[int]) -> dict[str, int]:
                warmed_calls.append((layer_idx, list(eids)))
                return {"loaded": len(eids)}

        st_w = execute_dram_sleep_prewarm(moe=_MockMoe(), store_root=root, dram_plan=d_plan, max_threads=2)
        assert st_w["enabled"] and st_w["layers_warmed"] >= 1 and st_w["experts_loaded"] == st_w["experts_requested"]
    print("[PASS 20/20] execute_dram_sleep_prewarm stages Tier-2 DRAM experts cleanly")

    print("ALL 20/20 KIMI KTR4 AUTOMATON + SLEEP GATE-1 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
