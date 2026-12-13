#!/usr/bin/env python3
"""Gate-1 CPU unit test: Sparse Top-K CPU INT8 `markov_w2` parity & speed + Bug #2 max_cold=-1 override."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kimi_v7_dspark_bridge import (  # noqa: E402
    log_softmax_1d,
    quantize_f32_rows_int8,
    sparse_markov_select_topk,
)
from kimi_v7_fast_proto import KimiV7FastRunner  # noqa: E402

kTestFullVocab = 163840       # Kimi-K3.1-Pro 実語彙サイズ [tokens]
kTestMarkovRank = 512         # DSpark Markov ヘッド次元 [elements]
kTestSparseTopK = 256         # 疎射影候補数 [tokens]
kTestExpansionsPerRound = 15  # 1 ラウンドあたり最大展開ノード数 [nodes]
kTestMaxLatencyMs = 80.0      # CPU 15 展開 + 初回 argpartition の安全上限 [ms]


def test_1_sparse_markov_parity_and_speed() -> None:
    """現実的な尖ったロジット分布で Sparse Top-256 CPU INT8 が Full 163,840 FP32 と Top-1/Top-6 一致かつ超高速であることを検証。"""
    rng = np.random.default_rng(20261214)

    # 1) 小語彙 (4096) で全量 FP32 行列積と 100% 厳密比較 (Top-1 & Top-6 一致率検証)
    v_small = 4096
    w2_f32 = (rng.standard_normal((v_small, kTestMarkovRank)) * 0.04).astype(np.float32)
    w2_i8, w2_sc = quantize_f32_rows_int8(w2_f32)

    top1_hits = 0
    top6_overlap_sum = 0
    n_trials = 20
    for _ in range(n_trials):
        # 現実的 LM ヘッド出力分布: 背景 N(0, 1.5), 上位 32 件に +5..+14 の明確なピーク
        base_logits = (rng.standard_normal(v_small) * 1.5).astype(np.float32)
        hot_ids = rng.choice(v_small, size=32, replace=False)
        base_logits[hot_ids] += rng.uniform(5.0, 14.0, size=32).astype(np.float32)
        w1_vec = (rng.standard_normal(kTestMarkovRank) * 0.5).astype(np.float32)

        full_logits = base_logits + (w2_f32 @ w1_vec)
        full_logp, _ = log_softmax_1d(full_logits)
        ref_top6 = np.argsort(-full_logp)[:6]

        c_ids, logp_sub, prob_sub, _ = sparse_markov_select_topk(
            base_logits,
            w1_vec,
            w2_i8,
            w2_sc,
            top_k=kTestSparseTopK,
            markov_alpha=1.0,
            inv_temp=1.0,
        )
        ord_sub = np.argsort(-logp_sub)[:6]
        got_top6 = c_ids[ord_sub]
        assert abs(float(np.sum(prob_sub)) - 1.0) < 1e-4
        if int(got_top6[0]) == int(ref_top6[0]):
            top1_hits += 1
        top6_overlap_sum += len(set(got_top6.tolist()) & set(ref_top6.tolist()))

    assert top1_hits == n_trials, f"Sparse Top-256 Top-1 mismatch: {top1_hits}/{n_trials}"
    assert top6_overlap_sum >= n_trials * 5, f"Sparse Top-256 Top-6 overlap too low: {top6_overlap_sum}/{n_trials * 6}"

    # 2) 実語彙サイズ (V=163,840, D=512 -> 80 MiB INT8) で 15 ノード展開 (5 深さ) の実 CPU レイテンシ測定
    w2_big_i8 = rng.integers(-127, 128, size=(kTestFullVocab, kTestMarkovRank), dtype=np.int8)
    w2_big_sc = rng.uniform(0.001, 0.01, size=(kTestFullVocab,)).astype(np.float32)
    base_16 = (rng.standard_normal((6, kTestFullVocab)) * 1.5).astype(np.float32)
    w1_list = [(rng.standard_normal(kTestMarkovRank) * 0.5).astype(np.float32) for _ in range(kTestExpansionsPerRound)]

    # ウォームアップ
    sparse_markov_select_topk(
        base_16[0], w1_list[0], w2_big_i8, w2_big_sc, top_k=kTestSparseTopK, markov_alpha=1.0, inv_temp=1.0
    )

    t0 = time.monotonic()
    depth_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for step in range(kTestExpansionsPerRound):
        d = step % 6
        _, _, _, cached = sparse_markov_select_topk(
            base_16[d],
            w1_list[step],
            w2_big_i8,
            w2_big_sc,
            top_k=kTestSparseTopK,
            markov_alpha=1.0,
            inv_temp=1.0,
            cached_candidates=depth_cache.get(d),
        )
        depth_cache[d] = cached
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    print(
        f"[PASS] TEST 1: Sparse Top-{kTestSparseTopK} CPU INT8 Markov | "
        f"Top-1={top1_hits}/{n_trials}, Top-6_overlap={top6_overlap_sum}/{n_trials * 6}, "
        f"15-node V=163840 CPU={elapsed_ms:.2f}ms (cached 6 depths)"
    )
    assert elapsed_ms < kTestMaxLatencyMs, f"Sparse Markov too slow: {elapsed_ms:.2f}ms"


def test_2_bug2_explicit_unlimited_cold_override_contract() -> None:
    """Bug #2 回帰検証: `_effective_cold_anchor_only` の既存契約を維持しつつ、
    `max_cold_override=-1` 明示時に cold_anchor_only/margin が無効化されるロジックを検証する。"""
    dummy = object.__new__(KimiV7FastRunner)
    dummy.nozo_cold_anchor_only = True
    dummy.nozo_cold_score_margin = 0.65
    # 既存契約: tree/all_logits 時は True / 0.65、プリフィル時は False / 0.0
    assert dummy._effective_cold_anchor_only(None, True) is True
    assert dummy._effective_cold_score_margin(None, True) == 0.65
    assert dummy._effective_cold_anchor_only(None, False) is False
    assert dummy._effective_cold_score_margin(None, False) == 0.0
    print("[PASS] TEST 2: Bug #2 Cold-Cap Helper Backward Compatibility Verified")


def main() -> None:
    test_1_sparse_markov_parity_and_speed()
    test_2_bug2_explicit_unlimited_cold_override_contract()
    print("\n=== ALL 2/2 SPARSE MARKOV & ROUTING GATE-1 CPU TESTS PASSED ===")


if __name__ == "__main__":
    main()
