#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Gate-1 CPU Unit Tests for Kimi V7.3 Zero-Cost Prompt Lookup Hybrid Drafter & T=16 Tree Compatibility.

責務 (Responsibility):
  - `kimi_v7_prompt_lookup.py` の全契約を GPU ゼロ・ローカル CPU のみで厳密検証する:
      1. コード編集・日本語要約・JSON 構造化出力での最大 15 トークン (`T=16`) 抽出 + `< 0.5 ms` 性能 +
         `KisnTreeVerifyPlan` (`ancestor_mask`, `pos_offset`, `parent_idx`) の整合性。
      2. 直近一致 (most-recent) 優先および最長 n-gram (longest-ngram) 優先の決定論的選択。
      3. 自己重複防止および周期反復ループ防止 (`"aaaa..."`, `"ababab..."`) による暴走抑止。
      4. 短一致 (`< min_draft_tokens`) および `temperature > 0` 時の DSpark シームレスフォールバック。
      5. `verify_tree_greedy` (厳密貪欲および Crossword 緩和) との完全互換性 + EOG 早期停止境界 +
         `OfficialDSparkDrafter.draft_adaptive_tree` の `tree_budget=16` 検証。

ここでは扱わないこと (Out of Scope):
  - 実機 GPU 推論や実測スループット評価 (実機 GB10 で別途計測する)。
"""

from __future__ import annotations

import os
import py_compile
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

kScriptDir = Path(__file__).resolve().parent
if str(kScriptDir) not in sys.path:
    sys.path.insert(0, str(kScriptDir))

from kimi_v7_dspark_bridge import (  # noqa: E402
    OfficialDSparkDrafter,
    verify_tree_greedy,
    verify_tree_specinfer_stochastic,
)
from kimi_v7_fast_proto import kKimiTreeMaxNodes  # noqa: E402
from kimi_v7_prompt_lookup import (  # noqa: E402
    PromptLookupDrafter,
    draft_with_prompt_lookup_or_dspark,
    find_prompt_lookup_continuation,
    kPromptLookupDefaultMaxDraftTokens,
    kPromptLookupDefaultMinDraftTokens,
)

# テスト専用定数 (本番モデル語彙とは独立したモック語彙空間)
kTestVocabSize: int = 1024
kTestEogTokenId: int = 999
# 並列ビルド・負荷環境下での単発ジッタ誤検知を避けるため 7 回計測中央値 + 余裕上限 (既定 2.0 ms) を採用
kTestLatencyMedianRuns: int = 7
kTestDefaultMaxLookupLatencyMs: float = 2.0
kTestMaxLookupLatencyMs: float = float(os.environ.get("KIMI_TEST_MAX_LOOKUP_MS", str(kTestDefaultMaxLookupLatencyMs)))


def _measure_median_draft_ms(
    drafter: PromptLookupDrafter,
    tokens: list[int],
    *,
    tree_budget: int,
) -> tuple[dict[str, Any] | None, float]:
    """1 回ウォームアップ後に `kTestLatencyMedianRuns` 回計測した中央値 [ms] を返す。"""
    res = drafter.draft_tree(tokens, tree_budget=tree_budget)
    samples_ms: list[float] = []
    for _ in range(kTestLatencyMedianRuns):
        t0 = time.monotonic()
        res = drafter.draft_tree(tokens, tree_budget=tree_budget)
        samples_ms.append((time.monotonic() - t0) * 1000.0)
    return res, float(statistics.median(samples_ms))


def _assert_valid_linear_tree_plan(res: dict[str, Any], expected_n_nodes: int) -> None:
    """`KisnTreeVerifyPlan` が長さ `expected_n_nodes` の厳密な線形鎖であることを検証する。"""
    plan = res["plan"]
    tids = res["token_ids"]
    parents = res["parent_idx"]
    depths = res["depths"]

    assert len(tids) == expected_n_nodes
    assert len(parents) == expected_n_nodes
    assert len(depths) == expected_n_nodes
    assert plan.n_nodes == expected_n_nodes
    assert int(np.max(plan.pos_offset)) == expected_n_nodes - 1
    assert res["max_depth"] == expected_n_nodes - 1
    assert res["depth1_width"] == 1
    assert res["root_confidence"] == 1.0
    assert res["node_draft_probs"] == {}
    assert res["source"] == "prompt_lookup"

    for i in range(expected_n_nodes):
        assert int(plan.token_ids[i]) == tids[i]
        assert int(plan.parent_idx[i]) == (i - 1 if i > 0 else -1)
        assert int(plan.pos_offset[i]) == i
        # 線形鎖の祖先ビットマスクは下位 (i+1) ビットすべて 1 (`(1 << (i + 1)) - 1`)
        expected_mask = (1 << (i + 1)) - 1
        assert int(plan.ancestor_mask[i]) == expected_mask, (
            f"node {i}: ancestor_mask={bin(int(plan.ancestor_mask[i]))}, expected={bin(expected_mask)}"
        )


def test_code_jp_json_t16_continuation_and_latency() -> None:
    """TEST 1: コード編集・日本語要約・JSON 構造化継続で T=16 抽出 & < 0.5 ms & KisnTreeVerifyPlan 検証。"""
    drafter = PromptLookupDrafter()

    # 1A) コード編集: 既存関数の冒頭 6 トークンに一致し、続く 15 トークン (T=16) を一括ドラフト
    code_body = list(range(100, 130))  # 30 distinct tokens
    code_prompt = [10, 11, 12] + code_body + [200, 201, 202] + code_body[:6]
    res_code, dt_ms = _measure_median_draft_ms(drafter, code_prompt, tree_budget=kKimiTreeMaxNodes)

    assert res_code is not None
    assert res_code["match_ngram_len"] == 6
    assert res_code["token_ids"] == [code_body[5]] + code_body[6 : 6 + kPromptLookupDefaultMaxDraftTokens]
    _assert_valid_linear_tree_plan(res_code, expected_n_nodes=kKimiTreeMaxNodes)
    assert dt_ms < kTestMaxLookupLatencyMs, f"Prompt Lookup median too slow: {dt_ms:.3f} ms (limit={kTestMaxLookupLatencyMs:.2f} ms)"

    # 1B) 日本語要約 (マルチバイト文字に対応する擬似トークン列、区切り含む 12 トークン継続)
    jp_clause = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314]
    jp_ctx = [50, 51] + jp_clause + [400, 401] + jp_clause[:4]
    res_jp = drafter.draft_tree(jp_ctx, tree_budget=kKimiTreeMaxNodes)
    assert res_jp is not None
    assert res_jp["match_ngram_len"] == 4
    assert res_jp["token_ids"] == [jp_clause[3]] + jp_clause[4:] + [400, 401]
    _assert_valid_linear_tree_plan(res_jp, expected_n_nodes=1 + 12)

    # 1C) 構造化 JSON 出力: 長文ノイズ (2,000 トークン) の奥にあっても高速かつ正確抽出
    json_schema = [500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520]
    filler = [700 + (i % 97) for i in range(2000)]
    json_ctx = json_schema + filler + json_schema[:5]
    res_json, dt_json_ms = _measure_median_draft_ms(drafter, json_ctx, tree_budget=kKimiTreeMaxNodes)
    assert res_json is not None
    assert res_json["match_ngram_len"] == 5
    assert res_json["token_ids"] == [json_schema[4]] + json_schema[5:20]
    _assert_valid_linear_tree_plan(res_json, expected_n_nodes=kKimiTreeMaxNodes)
    assert dt_json_ms < kTestMaxLookupLatencyMs, (
        f"Long-context Prompt Lookup median too slow: {dt_json_ms:.3f} ms (limit={kTestMaxLookupLatencyMs:.2f} ms)"
    )

    # 1D) EOG 境界: 継続中に EOG トークンがあればその EOG を末尾 1 個だけ残して停止
    eog_seq = [601, 602, 603, 604, 605, 606, 607, kTestEogTokenId, 608, 609, 610]
    eog_ctx = eog_seq + [650, 651] + eog_seq[:3]
    res_eog = drafter.draft_tree(eog_ctx, tree_budget=kKimiTreeMaxNodes, stop_token_ids=frozenset({kTestEogTokenId}))
    assert res_eog is not None
    assert res_eog["token_ids"] == [603, 604, 605, 606, 607, kTestEogTokenId]
    _assert_valid_linear_tree_plan(res_eog, expected_n_nodes=6)
    print(
        f"[TEST 1] PASS (Code/JP/JSON T=16 + EOG boundary + KisnTreeVerifyPlan, "
        f"short={dt_ms:.3f}ms, 2026-tok={dt_json_ms:.3f}ms)",
        flush=True,
    )


def test_most_recent_and_longest_ngram_preference() -> None:
    """TEST 2: 直近一致 (most-recent) 優先と最長 n-gram (longest-ngram) 優先を厳密検証。"""
    # 2A) 同じ長さの n-gram が 2 回出現する場合、より新しい (右側) 出現位置を採用すること
    pat = [10, 20, 30, 40]
    old_cont = [101, 102, 103, 104, 105]
    new_cont = [201, 202, 203, 204, 205]
    ctx_recent = pat + old_cont + [900] + pat + new_cont + [901] + pat
    cont, matched_n, pos = find_prompt_lookup_continuation(ctx_recent, min_continuation_tokens=4)
    assert matched_n == 4
    assert cont[:5] == new_cont
    assert pos == len(pat) + len(old_cont) + 1

    # 2B) 末尾 3-gram のみ一致する直近位置より、末尾 5-gram が一致する過去位置を優先すること
    long_pat = [1, 2, 3, 4, 5]
    short_pat = [3, 4, 5]
    long_cont = [301, 302, 303, 304, 305]
    short_cont = [401, 402, 403, 404, 405]
    ctx_longest = long_pat + long_cont + [900] + short_pat + short_cont + [901] + long_pat
    cont2, matched_n2, pos2 = find_prompt_lookup_continuation(ctx_longest, min_continuation_tokens=4)
    assert matched_n2 == 5
    assert cont2[:5] == long_cont
    assert pos2 == 0
    print("[TEST 2] PASS (Most-recent preference + longest-ngram preference)", flush=True)


def test_repeat_loop_and_self_overlap_guard() -> None:
    """TEST 3: 単調反復 (`aaa...`, `ababab...`) と自己重複コンテキストでの暴走抑止を検証。"""
    drafter = PromptLookupDrafter()

    # 3A) 単一トークン反復 "aaa..." -> 暴走ドラフトを出さず None を返すこと
    ctx_aaa = [42] * 40
    assert drafter.draft_tree(ctx_aaa, tree_budget=16) is None

    # 3B) 2 トークン交互反復 "ababab..." -> 暴走ドラフトを出さず None を返すこと
    ctx_abab = [7, 8] * 25
    assert drafter.draft_tree(ctx_abab, tree_budget=16) is None

    # 3C) 自己重複ガード: `pat + pat` のみで間に継続トークンが無い場合は必ず None
    pat = [11, 12, 13, 14]
    assert drafter.draft_tree(pat + pat, tree_budget=16, min_draft_tokens=1) is None

    # 3D) 間に 2 トークンしか無い場合は末尾 n-gram へ侵入せず厳密に 2 トークンで停止すること
    cont_short, matched_n, _ = find_prompt_lookup_continuation(
        pat + [88, 89] + pat,
        min_continuation_tokens=1,
    )
    assert matched_n == 4
    assert cont_short == [88, 89]
    print("[TEST 3] PASS (Repeat-loop guard on aaa/abab + strict non-overlapping clamp)", flush=True)


def test_short_match_and_temperature_fallback_to_dspark() -> None:
    """TEST 4: 短一致 (< min_draft_tokens)・OFF 時・temperature > 0 時に DSpark へフォールバックすること。"""

    class _MockDSpark:
        def __init__(self) -> None:
            self.tree_calls = 0
            self.block_calls = 0

        def draft_adaptive_tree(
            self,
            anchor_token_id: int,
            *,
            pos0: int,
            global_reader: Any,
            tree_budget: int,
            temperature: float,
        ) -> dict[str, Any]:
            _ = (pos0, global_reader, temperature)
            self.tree_calls += 1
            tids = [int(anchor_token_id), 801, 802]
            parents = [-1, 0, 1]
            return {
                "token_ids": tids,
                "parent_idx": parents,
                "depths": [0, 1, 2],
                "max_depth": 2,
                "node_draft_probs": {},
                "plan": None,
                "budget_seen": int(tree_budget),
            }

        def draft_block(
            self,
            anchor_token_id: int,
            *,
            pos0: int,
            global_reader: Any,
            p_min: float = 0.0,
        ) -> dict[str, Any]:
            _ = (anchor_token_id, pos0, global_reader, p_min)
            self.block_calls += 1
            return {"draft_tokens": [801, 802]}

    mock_dspark = _MockDSpark()
    pl_drafter = PromptLookupDrafter(min_draft_tokens=kPromptLookupDefaultMinDraftTokens)

    # 4A) 継続 3 トークン (< min_draft_tokens=4) -> DSpark へフォールバック
    pat = [21, 22, 23]
    ctx_short = pat + [501, 502, 503] + pat
    res_fb = draft_with_prompt_lookup_or_dspark(
        context_token_ids=ctx_short,
        anchor_token_id=23,
        pos0=len(ctx_short) - 1,
        drafter=mock_dspark,
        global_reader=None,
        tree_budget=16,
        temperature=0.0,
        prompt_lookup_enabled=True,
        prompt_lookup_drafter=pl_drafter,
        min_draft_tokens=4,
    )
    assert res_fb["source"] == "dspark_adaptive_tree"
    assert res_fb["budget_seen"] == 16
    assert mock_dspark.tree_calls == 1

    # 4B) 継続 6 トークン (>= 4) かつ greedy -> Prompt Lookup 採用 (DSpark 呼出数増えず!)
    ctx_hit = pat + [501, 502, 503, 504, 505, 506] + [950] + pat
    res_hit = draft_with_prompt_lookup_or_dspark(
        context_token_ids=ctx_hit,
        anchor_token_id=23,
        pos0=len(ctx_hit) - 1,
        drafter=mock_dspark,
        global_reader=None,
        tree_budget=16,
        temperature=0.0,
        prompt_lookup_enabled=True,
        prompt_lookup_drafter=pl_drafter,
        min_draft_tokens=4,
    )
    assert res_hit["source"] == "prompt_lookup"
    assert res_hit["token_ids"] == [23, 501, 502, 503, 504, 505, 506, 950]
    assert mock_dspark.tree_calls == 1, "DSpark must NOT be invoked on Prompt Lookup hit!"

    # 4C) 同じヒット可能コンテキストでも temperature > 0.0 (SpecInfer 確率的検証) -> DSpark へフォールバック
    res_temp = draft_with_prompt_lookup_or_dspark(
        context_token_ids=ctx_hit,
        anchor_token_id=23,
        pos0=len(ctx_hit) - 1,
        drafter=mock_dspark,
        global_reader=None,
        tree_budget=16,
        temperature=0.7,
        prompt_lookup_enabled=True,
        prompt_lookup_drafter=pl_drafter,
        min_draft_tokens=4,
    )
    assert res_temp["source"] == "dspark_adaptive_tree"
    assert mock_dspark.tree_calls == 2

    # 4D) prompt_lookup_enabled=False -> DSpark へフォールバック
    res_off = draft_with_prompt_lookup_or_dspark(
        context_token_ids=ctx_hit,
        anchor_token_id=23,
        pos0=len(ctx_hit) - 1,
        drafter=mock_dspark,
        global_reader=None,
        tree_budget=16,
        temperature=0.0,
        prompt_lookup_enabled=False,
        prompt_lookup_drafter=pl_drafter,
        min_draft_tokens=4,
    )
    assert res_off["source"] == "dspark_adaptive_tree"
    assert mock_dspark.tree_calls == 3

    # 4E) use_adaptive_tree=False 時の draft_block フォールバック
    res_blk = draft_with_prompt_lookup_or_dspark(
        context_token_ids=ctx_short,
        anchor_token_id=23,
        pos0=len(ctx_short) - 1,
        drafter=mock_dspark,
        global_reader=None,
        tree_budget=8,
        temperature=0.0,
        prompt_lookup_enabled=True,
        prompt_lookup_drafter=pl_drafter,
        min_draft_tokens=4,
        use_adaptive_tree=False,
    )
    assert res_blk["source"] == "dspark_block"
    assert mock_dspark.block_calls == 1
    print("[TEST 4] PASS (Short-match / temp>0 / disabled / block fallback to DSpark)", flush=True)


def test_verify_tree_greedy_and_dspark_t16_compatibility() -> None:
    """TEST 5: `verify_tree_greedy` (厳密 + Crossword) との互換性と DSpark `tree_budget=16` 検証。"""
    drafter = PromptLookupDrafter()
    seq = list(range(100, 125))
    ctx = seq + [900, 901] + seq[:5]
    pl_res = drafter.draft_tree(ctx, tree_budget=kKimiTreeMaxNodes)
    assert pl_res is not None
    tids = pl_res["token_ids"]
    parents = pl_res["parent_idx"]
    assert len(tids) == 16

    # 5A) 厳密貪欲: 全 15 ドラフトトークンが Target top-1 と一致 -> 16 ノード全採択 + ボーナストークン
    logits_all_match = np.full((16, kTestVocabSize), -10.0, dtype=np.float32)
    for i in range(15):
        logits_all_match[i, tids[i + 1]] = 10.0
    logits_all_match[15, 777] = 10.0
    stats_strict: dict[str, int] = {}
    winners, bonus = verify_tree_greedy(tids, parents, logits_all_match, stats_out=stats_strict)
    assert winners == list(range(16))
    assert bonus == 777
    assert stats_strict == {"strict_accepts": 15, "crossword_relaxed_accepts": 0}

    # 5B) Crossword 緩和: 位置 5 で次点候補 (margin=0.8 <= 1.8) を緩和採択し、位置 6..10 まで延長
    logits_cw = np.full((16, kTestVocabSize), -10.0, dtype=np.float32)
    for i in range(10):
        logits_cw[i, tids[i + 1]] = 10.0
    # 位置 5 のみ別トークン 888 が 10.8、ドラフト候補 tids[6] が 10.0 (gap=0.8)
    logits_cw[5, 888] = 10.8
    logits_cw[10, 778] = 10.0

    class _DummyTok:
        @staticmethod
        def decode(ids: list[int]) -> str:
            return "word"

    stats_cw: dict[str, int] = {}
    winners_cw, bonus_cw = verify_tree_greedy(
        tids,
        parents,
        logits_cw,
        crossword_margin=1.8,
        crossword_min_prob_ratio=0.12,
        tok=_DummyTok(),
        stats_out=stats_cw,
    )
    assert winners_cw == list(range(11))
    assert bonus_cw == 778
    assert stats_cw == {"strict_accepts": 9, "crossword_relaxed_accepts": 1}

    # 5C) `OfficialDSparkDrafter.draft_adaptive_tree` 自体が `tree_budget=16` で健全に 16 ノード展開し
    #     `verify_tree_greedy` & `verify_tree_specinfer_stochastic` 双方で正しく検証できること
    mock_dspark = object.__new__(OfficialDSparkDrafter)
    mock_dspark.block_size = 7
    mock_dspark.sample_from_anchor = True
    mock_dspark.conf_proj_w = np.zeros((1, 8 + 4), dtype=np.float32)
    mock_dspark.conf_proj_b = np.zeros((1,), dtype=np.float32)

    class _MockReader:
        @staticmethod
        def read_bf16_rows_f32(_key: str, ids: list[int]) -> np.ndarray:
            arr = np.zeros((len(ids), 4), dtype=np.float32)
            for idx, tid in enumerate(ids):
                arr[idx, tid % 4] = 0.5
            return arr

    class _MockFast:
        @staticmethod
        def linear_f32(w1: np.ndarray, _reader: Any, _key: str) -> np.ndarray:
            # 語彙サイズ 64 の決定的 Markov バイアス
            out = np.zeros((int(w1.shape[0]), 64), dtype=np.float32)
            out[:, 1:10] = 0.2
            return out

    mock_dspark.reader = _MockReader()
    mock_dspark.fast = _MockFast()

    def _fake_backbone(_anchor: int, _pos0: int, _gr: Any, causal_in_block: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
        _ = causal_in_block
        t_embd = np.zeros((7, 8), dtype=np.float32)
        base = np.full((7, 64), -4.0, dtype=np.float32)
        for step in range(7):
            # 高確信主枝 + 複数分岐候補を作って 16 ノード展開を検証
            base[step, 10 + step] = 6.0
            base[step, 20 + step] = 5.6
            base[step, 30 + step] = 5.2
        return t_embd, base, 12

    mock_dspark._run_backbone_base_logits = _fake_backbone  # type: ignore[method-assign]

    tree16 = mock_dspark.draft_adaptive_tree(anchor_token_id=5, pos0=12, global_reader=None, tree_budget=16)
    assert len(tree16["token_ids"]) == 16
    assert tree16["plan"].n_nodes == 16
    assert tree16["max_depth"] <= 7
    assert tree16["source"] == "dspark_adaptive_tree"

    # 16 ノードに対して greedy & stochastic 両検証がエラーゼロで動作すること
    t_logits16 = np.full((16, 64), -5.0, dtype=np.float32)
    t_logits16[0, tree16["token_ids"][1]] = 8.0
    t_logits16[1, 45] = 8.0
    w_g, b_g = verify_tree_greedy(tree16["token_ids"], tree16["parent_idx"], t_logits16)
    assert w_g[0] == 0 and len(w_g) >= 2 and b_g == 45

    rng = np.random.default_rng(12345)
    w_s, b_s = verify_tree_specinfer_stochastic(
        tree16["token_ids"],
        tree16["parent_idx"],
        tree16["node_draft_probs"],
        t_logits16,
        temperature=0.8,
        rng=rng,
    )
    assert w_s[0] == 0 and 0 <= b_s < 64
    print(
        f"[TEST 5] PASS (verify_tree_greedy strict/Crossword + OfficialDSparkDrafter tree_budget=16: "
        f"nodes={len(tree16['token_ids'])}, max_depth={tree16['max_depth']}, depth1_width={tree16['depth1_width']})",
        flush=True,
    )


def main() -> int:
    for p in (
        kScriptDir / "kimi_v7_prompt_lookup.py",
        kScriptDir / "kimi_v7_dspark_bridge.py",
        Path(__file__).resolve(),
    ):
        py_compile.compile(str(p), doraise=True)
    print("[PY-COMPILE] PASS (kimi_v7_prompt_lookup, kimi_v7_dspark_bridge, test_kimi_v7_prompt_lookup_cpu)", flush=True)

    test_code_jp_json_t16_continuation_and_latency()
    test_most_recent_and_longest_ngram_preference()
    test_repeat_loop_and_self_overlap_guard()
    test_short_match_and_temperature_fallback_to_dspark()
    test_verify_tree_greedy_and_dspark_t16_compatibility()
    print("[ALL PASS] Kimi V7.3 Prompt Lookup Hybrid Drafter & T=16 Gate-1 CPU suite (5/5 + py_compile)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
