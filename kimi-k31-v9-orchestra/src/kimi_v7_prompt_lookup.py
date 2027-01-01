#!/usr/bin/env python3
"""
[STRICTLY INTERNAL — DO NOT PUBLISH]
KISNnoichigeki V7.3 — Zero-Cost Prompt Lookup Hybrid Drafter (`T=16` Linear Chain).

責務 (Responsibility):
  - プロンプトおよび生成済みコンテキスト (`context_token_ids`) から直近末尾の n-gram 一致を
    後方走査 (most-recent / longest-ngram 優先) で高速探索し、追加 GPU 計算ゼロ (`< 0.1 ms`) で
    最大 15 トークン (`[anchor] + 15 = T=16 == kKimiTreeMaxNodes`) の投機ドラフト列を生成する。
  - `OfficialDSparkDrafter.draft_adaptive_tree` と完全互換なツリー検証プラン辞書
    (`KisnTreeVerifyPlan` 含む) を返し、ハイブリッド補助関数 `draft_with_prompt_lookup_or_dspark`
    によって「一致長 >= min_draft_tokens かつ greedy/Crossword 時のみ Prompt Lookup を採用し、
    それ以外はシームレスに DSpark へフォールバック」する統合入口を提供する。

所有権・同期・安全不変条件 (Ownership / Sync / Safety Invariants):
  - 純粋 CPU (Python / NumPy 標準機能のみ) で完結し、GPU メモリや KV/KDA 状態を一切変更しない。
  - **自己重複防止 (Self-Overlap Safety)**: 探索候補 `pos` は現在の末尾 n-gram と厳密に非重複
    (`pos + n + min_continuation <= len(context) - n`) とし、抽出長も `len(context) - n` でクランプする。
  - **周期反復ループ防止 (Repeat-Loop Guard)**: 末尾 n-gram が単一トークン反復 (`"aaaa..."`) や
    2 トークン周期 (`"abab..."`) であり抽出継続列も同一周期を反復する場合は安全に棄却する。
  - **確率的サンプリング保護 (`temperature > 0`)**: Prompt Lookup は確率分布 `node_draft_probs` を
    持たないため、`temperature > 0.0` (Lossless SpecInfer 確率的検証) では常に DSpark へフォールバックする。
  - **EOG 早期停止境界**: 継続列に EOG トークンが含まれる場合、その EOG を末尾候補として 1 個だけ
    残して打ち切り、Target V7 が 1 ラウンドで綺麗に終了採択できるようにする。

ここでは扱わないこと (Out of Scope):
  - DSpark バックボーンの GPU 推論 (`kimi_v7_dspark_bridge.py` が担当)。
  - サーバ HTTP 配信・接頭辞 KV キャッシュ管理 (`kimi_nozo_server.py` が担当)。
  - `publish/KISNnoichigeki/` 向け公開コード。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from kimi_v7_fast_proto import build_tree_verify_plan, kKimiTreeMaxNodes

# ---- Prompt Lookup 調整可能定数（単位付き） ----
kPromptLookupDefaultNgramMaxTokens: int = 6
kPromptLookupDefaultNgramMinTokens: int = 3
# `[anchor_tok] + 15 draft tokens = 16 nodes == kKimiTreeMaxNodes`
kPromptLookupDefaultMaxDraftTokens: int = kKimiTreeMaxNodes - 1
kPromptLookupDefaultMinDraftTokens: int = 4
# 長文コンテキストでも走査時間を常に `< 0.1 ms` 級に抑える後方探索ウィンドウ上限 (トークン数)
kPromptLookupMaxSearchWindowTokens: int = 4096
kPromptLookupMinBudgetNodes: int = 2
# 周期反復ループ検出で弾く最大短周期長 (period 1: "aaa...", period 2: "abab...")
kPromptLookupDegenerateMaxPeriodTokens: int = 2


def _is_degenerate_periodic_continuation(
    suffix: list[int],
    continuation: list[int],
    max_period: int = kPromptLookupDegenerateMaxPeriodTokens,
) -> bool:
    """末尾 n-gram と継続候補が短周期 (period 1/2) の暴走反復になっていないかを検査する。

    設計理由:
      - `"aaaa..."` や `"ababab..."` のような単調反復コンテキストでは、任意の過去位置が
        末尾と一致して最大 15 トークンの反復ドラフトを無限提案してしまう危険がある。
      - 末尾と継続列が同じ短周期 `p <= max_period` の完全反復である場合のみ False ではなく
        True (暴走反復とみなして棄却) を返す。通常のコード編集・JSON・要約文は誤爆しない。
    """
    n_suf = len(suffix)
    if n_suf == 0 or not continuation:
        return True
    combined = suffix + continuation
    n_comb = len(combined)
    for period in range(1, min(max_period, n_suf) + 1):
        # 末尾 n-gram 自体が period 周期でなければこの周期の反復ではない
        is_suf_periodic = True
        for i in range(period, n_suf):
            if suffix[i] != suffix[i - period]:
                is_suf_periodic = False
                break
        if not is_suf_periodic:
            continue
        # 末尾に続いて継続候補まで全く同じ period 周期で続いていれば暴走反復として棄却
        is_comb_periodic = True
        for i in range(n_suf, n_comb):
            if combined[i] != combined[i - period]:
                is_comb_periodic = False
                break
        if is_comb_periodic:
            return True
    return False


def find_prompt_lookup_continuation(
    context_token_ids: Sequence[int],
    *,
    ngram_max: int = kPromptLookupDefaultNgramMaxTokens,
    ngram_min: int = kPromptLookupDefaultNgramMinTokens,
    max_draft_tokens: int = kPromptLookupDefaultMaxDraftTokens,
    min_continuation_tokens: int = 1,
    stop_token_ids: frozenset[int] | set[int] | None = None,
    max_search_window_tokens: int = kPromptLookupMaxSearchWindowTokens,
) -> tuple[list[int], int, int]:
    """コンテキスト末尾に一致する直近・最長の過去 n-gram を探索し、直後の継続トークン列を返す。

    入力:
      - `context_token_ids`: プロンプト + 生成済みトークン列 (末尾要素が現在の `anchor_token_id`)。
      - `ngram_max`, `ngram_min`: 探索する末尾 n-gram 長の範囲 (`ngram_max >= ngram_min >= 1`)。
      - `max_draft_tokens`: 抽出する継続トークン数の上限 (`<= kKimiTreeMaxNodes - 1 = 15`)。
      - `min_continuation_tokens`: 採用に必要な最小継続トークン数 (`>= 1`)。
      - `stop_token_ids`: 任意の EOG トークン集合。継続中に現れた場合はその EOG を末尾に 1 個残して打ち切る。
      - `max_search_window_tokens`: 後方探索の上限トークン数 (計算量上界の保証)。
    出力:
      - `(continuation_tokens, matched_ngram_len, match_start_pos)`。
        有効な一致が無い場合は `([], 0, -1)` を返す。
    """
    n_max = int(ngram_max)
    n_min = int(ngram_min)
    max_draft = max(0, min(int(max_draft_tokens), kKimiTreeMaxNodes - 1))
    min_cont = max(1, int(min_continuation_tokens))
    win_lim = max(1, int(max_search_window_tokens))

    if n_min < 1 or n_max < n_min or max_draft < min_cont:
        return [], 0, -1

    ctx_len = len(context_token_ids)
    # 自己重複せず最低 `min_cont` トークンを得るには `2 * n_min + min_cont` 以上の長さが必要
    if ctx_len < (2 * n_min + min_cont):
        return [], 0, -1

    # Python リストへ一度だけ正規化 (slice 比較を C 速度で行うため)
    ctx = [int(t) for t in context_token_ids]
    search_start = max(0, ctx_len - win_lim)
    eff_n_max = min(n_max, (ctx_len - min_cont) // 2)
    stop_set = stop_token_ids if stop_token_ids else None

    for n in range(eff_n_max, n_min - 1, -1):
        suffix_start = ctx_len - n
        suffix = ctx[suffix_start:ctx_len]
        anchor = suffix[-1]
        # 厳密非重複 + 最小継続長保証: `pos + n + min_cont <= suffix_start`
        latest_pos = suffix_start - n - min_cont
        if latest_pos < search_start:
            continue

        for pos in range(latest_pos, search_start - 1, -1):
            # 末尾トークン (anchor) の 1 比較でほぼ全ての不一致位置を O(1) で弾く
            if ctx[pos + n - 1] != anchor:
                continue
            if ctx[pos : pos + n] != suffix:
                continue

            # 直近末尾で同一ブロック `B + B` が既に連続反復している場合 (stride = suffix_start - pos) は
            # 3 回目の無限ループ提案を防ぐため安全にスキップする (例: `pat + pat` や `abab...`)。
            stride = suffix_start - pos
            if ctx_len >= 2 * stride and ctx[ctx_len - 2 * stride : ctx_len - stride] == ctx[ctx_len - stride : ctx_len]:
                continue

            cont_start = pos + n
            # 現在の末尾 n-gram 領域へ侵入しないよう `suffix_start` で必ずクランプ
            cont_end = min(cont_start + max_draft, suffix_start)
            raw_cont = ctx[cont_start:cont_end]
            if stop_set is not None:
                trimmed: list[int] = []
                for tok in raw_cont:
                    trimmed.append(tok)
                    if tok in stop_set:
                        break
                cand_cont = trimmed
            else:
                cand_cont = raw_cont

            if len(cand_cont) < min_cont:
                continue
            if _is_degenerate_periodic_continuation(suffix, cand_cont):
                continue
            return cand_cont, n, pos

    return [], 0, -1


class PromptLookupDrafter:
    """追加 GPU 計算ゼロ (`< 0.1 ms`) で線形 `T <= 16` 検証プランを生成する Prompt Lookup ドラフター。

    読む順番:
      1. `draft_tree`: コンテキストから継続列を抽出し `draft_adaptive_tree` 互換辞書を構築する。
      2. `draft_with_prompt_lookup_or_dspark`: Prompt Lookup と DSpark の自動切替ハイブリッド入口。
    """

    def __init__(
        self,
        *,
        ngram_max: int = kPromptLookupDefaultNgramMaxTokens,
        ngram_min: int = kPromptLookupDefaultNgramMinTokens,
        max_draft_tokens: int = kPromptLookupDefaultMaxDraftTokens,
        min_draft_tokens: int = kPromptLookupDefaultMinDraftTokens,
        max_search_window_tokens: int = kPromptLookupMaxSearchWindowTokens,
    ) -> None:
        if int(ngram_min) < 1 or int(ngram_max) < int(ngram_min):
            raise ValueError(
                f"Invalid ngram bounds: ngram_min={ngram_min}, ngram_max={ngram_max} (require 1 <= min <= max)"
            )
        if int(max_draft_tokens) < 1 or int(max_draft_tokens) > kKimiTreeMaxNodes - 1:
            raise ValueError(
                f"max_draft_tokens must be in [1, {kKimiTreeMaxNodes - 1}], got {max_draft_tokens}"
            )
        if int(min_draft_tokens) < 1:
            raise ValueError(f"min_draft_tokens must be >= 1, got {min_draft_tokens}")

        self.ngram_max: int = int(ngram_max)
        self.ngram_min: int = int(ngram_min)
        self.max_draft_tokens: int = int(max_draft_tokens)
        self.min_draft_tokens: int = int(min_draft_tokens)
        self.max_search_window_tokens: int = max(1, int(max_search_window_tokens))

    def draft_tree(
        self,
        context_token_ids: Sequence[int],
        *,
        tree_budget: int = kKimiTreeMaxNodes,
        min_draft_tokens: int | None = None,
        stop_token_ids: frozenset[int] | set[int] | None = None,
    ) -> dict[str, Any] | None:
        """コンテキスト末尾から Prompt Lookup 線形ツリー (`T <= tree_budget <= 16`) を構築する。

        入力:
          - `context_token_ids`: 末尾が現在の `anchor_token_id` であるトークン列。
          - `tree_budget`: ノード総数上限 (`2..kKimiTreeMaxNodes=16`)。
          - `min_draft_tokens`: 採用下限トークン数 (省略時は `self.min_draft_tokens`)。
          - `stop_token_ids`: EOG 早期停止境界として扱うトークン集合。
        出力:
          - 一致時は `OfficialDSparkDrafter.draft_adaptive_tree` 互換辞書 (`source="prompt_lookup"`)。
          - 条件を満たす一致が無い場合は `None`。
        """
        if not context_token_ids:
            return None
        t0 = time.monotonic()
        budget = max(kPromptLookupMinBudgetNodes, min(int(tree_budget), kKimiTreeMaxNodes))
        eff_max_draft = min(self.max_draft_tokens, budget - 1)
        eff_min_draft = self.min_draft_tokens if min_draft_tokens is None else max(1, int(min_draft_tokens))
        if eff_max_draft < eff_min_draft:
            return None

        continuation, matched_n, match_pos = find_prompt_lookup_continuation(
            context_token_ids,
            ngram_max=self.ngram_max,
            ngram_min=self.ngram_min,
            max_draft_tokens=eff_max_draft,
            min_continuation_tokens=eff_min_draft,
            stop_token_ids=stop_token_ids,
            max_search_window_tokens=self.max_search_window_tokens,
        )
        if len(continuation) < eff_min_draft:
            return None

        anchor_tok = int(context_token_ids[-1])
        token_ids: list[int] = [anchor_tok] + [int(t) for t in continuation]
        parent_idx: list[int] = [-1] + list(range(len(continuation)))
        depths: list[int] = list(range(len(token_ids)))
        plan = build_tree_verify_plan(token_ids, parent_idx)
        draft_ms = round((time.monotonic() - t0) * 1000.0, 3)

        return {
            "plan": plan,
            "token_ids": token_ids,
            "parent_idx": parent_idx,
            "depths": depths,
            "max_depth": len(continuation),
            "depth1_width": 1,
            "root_confidence": 1.0,
            "node_draft_probs": {},
            "source": "prompt_lookup",
            "match_ngram_len": int(matched_n),
            "match_pos": int(match_pos),
            "draft_ms": draft_ms,
        }


def draft_with_prompt_lookup_or_dspark(
    *,
    context_token_ids: Sequence[int],
    anchor_token_id: int,
    pos0: int,
    drafter: Any,
    global_reader: Any,
    tree_budget: int = kKimiTreeMaxNodes,
    temperature: float = 0.0,
    prompt_lookup_enabled: bool = False,
    prompt_lookup_drafter: PromptLookupDrafter | None = None,
    min_draft_tokens: int = kPromptLookupDefaultMinDraftTokens,
    stop_token_ids: frozenset[int] | set[int] | None = None,
    use_adaptive_tree: bool = True,
    p_min: float = 0.0,
) -> dict[str, Any]:
    """Prompt Lookup と公式 DSpark を自動切替するハイブリッドドラフト入口。

    契約:
      - `prompt_lookup_enabled=True` かつ `temperature <= 0.0` (greedy / Crossword 経路) のとき、
        先に `PromptLookupDrafter.draft_tree` を試み、`len(continuation) >= min_draft_tokens` を満たす
        一致があれば DSpark GPU を一切呼ばず `< 0.1 ms` で線形 `T <= 16` 検証プランを返す。
      - 不一致、短一致、`prompt_lookup_enabled=False`、または `temperature > 0.0` (Lossless SpecInfer
        確率的サンプリングでは厳密な `node_draft_probs` が必須のため) の場合はシームレスに
        `drafter.draft_adaptive_tree` (または `draft_block`) へフォールバックする。
    """
    budget = max(kPromptLookupMinBudgetNodes, min(int(tree_budget), kKimiTreeMaxNodes))
    temp = max(0.0, float(temperature))

    if prompt_lookup_enabled and temp == 0.0 and context_token_ids:
        # 呼び出し側が末尾に `anchor_token_id` を含めている前提を確認 (不一致時のみ安全補完)
        if int(context_token_ids[-1]) == int(anchor_token_id):
            eff_ctx: Sequence[int] = context_token_ids
        else:
            eff_ctx = list(context_token_ids) + [int(anchor_token_id)]
        pl_drafter = (
            prompt_lookup_drafter
            if prompt_lookup_drafter is not None
            else PromptLookupDrafter(min_draft_tokens=min_draft_tokens)
        )
        pl_res = pl_drafter.draft_tree(
            eff_ctx,
            tree_budget=budget,
            min_draft_tokens=min_draft_tokens,
            stop_token_ids=stop_token_ids,
        )
        if pl_res is not None:
            return pl_res

    if use_adaptive_tree:
        res = drafter.draft_adaptive_tree(
            int(anchor_token_id),
            pos0=int(pos0),
            global_reader=global_reader,
            tree_budget=budget,
            temperature=temp,
        )
        if isinstance(res, dict) and "source" not in res:
            res = dict(res)
            res["source"] = "dspark_adaptive_tree"
        return res

    blk_res = drafter.draft_block(
        int(anchor_token_id),
        pos0=int(pos0),
        global_reader=global_reader,
        p_min=float(p_min),
    )
    if isinstance(blk_res, dict) and "source" not in blk_res:
        blk_res = dict(blk_res)
        blk_res["source"] = "dspark_block"
    return blk_res
