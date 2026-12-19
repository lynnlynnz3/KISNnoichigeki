#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""KISN KTR4 (ECC-KTR4) — Kimi-K3.1-Pro Product-Automaton Embedded Margin-Lock Controller.

このファイルの責務 (Responsibility):
  1. Kimi-K3.1-Pro (2.78T) の Product Automaton 検証ループ
     (`guard_and_verify_tree` 直後・`commit_tree_path` 直前) に直接埋め込み、
     **KV ロールバックゼロ**で Type-II HARQ（軟判定ロジットマージン検査＋
     100GbE RDMA Exact 再送＋自動昇格）を制御する。
  2. 直積オートマトンの現在状態 (`CODE_SYNTAX`, `FACT_LOCK`, `PREFIX_ANCHOR`, `PROSE_BODY`)
     と各採択トークンの厳密 `Top-1 vs Top-2 Margin` (`z1 - z2`)、
     SQ2/k=8 低ビット・コールド被曝度、および 4096 エントリ 2-gram 反転記憶表を組み合わせて
     「Top-1 が反転しうる危険ラウンド」だけを精密選別する。
  3. 再検証時は 16 ノード全木ではなく採択候補の最小鎖 (`1..k` ノード) のみへ絞り、
     `active_k=16, cache_bias=0.0, max_cold=-1, m_active=ktr4_fine_m` で
     Orchestra (2台目 RAM + 静かな V100x6 HBM2 + SSD RAID / 100GbE RDMA) から
     動的オーバーレイ昇格＋ロジット修復を行う。
  4. 専門辞書カートリッジ / 社内 DB / 電子カルテ照会と同一の拡張境界
     (`adapter_callback`) を提供する。

ここでは扱わないこと (Out of Scope):
  - `enabled=False` (既定 OFF) 時の既存 Kimi V7/V8 推論挙動の変更。
  - CUDA カーネルや RDMA サーバ実装（`kimi_v8_rdma_bus_server.cpp` の責務）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

# ---- 名前付き定数（すべて単位付き） ----
kDefaultKimiKtr4Enabled: bool = False               # 既定 OFF (オプトイン規約)
kDefaultMarginHardProseLogits: float = 0.80         # PROSE_BODY 絶対再検証閾値 [logits]
kDefaultMarginHardStrictLogits: float = 1.40        # CODE_SYNTAX / FACT_LOCK / PREFIX 絶対閾値 [logits]
kDefaultMarginSoftLogits: float = 2.00              # 高被曝時の再検証閾値 [logits]
kDefaultExposureThresh: float = 0.25                # k=8 / 0-cold 低被曝判定閾値 [score]
kDefaultMinExposureForHard: float = 0.05            # 既に k=16+Fine なら不要 [score]
kDefaultNgramBoostLogits: float = 0.60              # 過去反転 2-gram 再出現時の警戒上乗せ [logits]
kDefaultNgramTableSize: int = 4096                  # 2-gram 誤差記憶ハッシュ表サイズ (2 の冪) [entries]
kDefaultVerifyActiveK: int = 16                     # HARQ 再検証時のフル active experts [experts]
kDefaultVerifyFineM: int = 0                        # HARQ 再検証時の SQ4 Fine 残差ニューロン数 [neurons] (0=k16フルSQ2, 256/512=SQ4 Fine)
kDefaultVerifyMaxCold: int = -1                     # HARQ 再検証時のコールド上限 (-1=無制限 100GbE RDMA)
kInvalidTokenId: int = -1

# オプトイン: 情報重み付き低ビット被曝度 (E_eff = E_lowbit * W_info) 統合ゲートの定数
# 個別の if 分岐 (prose/strict/digit) を増やさず、「物理的な低ビット被曝度 × 1 トークン誤反転時の情報損失」
# の単一スカラーで HARQ 再検証要否を統一判定する。
kDefaultUseInfoWeightedExposure: bool = False       # 既定 OFF (既存契約を完全保持)
kDefaultInfoWeightDigitScale: float = 2.5           # 数字・数式 (Top-1/Top-2 いずれかが数字): 冗長性ゼロ [multiplier]
kDefaultInfoWeightByteFallbackScale: float = 2.0    # 不完全 UTF-8 バイト分割トークン (稀漢字の後半バイト等): 1 バイト反転で別漢字化 [multiplier]
kDefaultInfoWeightStrictScale: float = 1.6          # CODE_SYNTAX 等の厳格状態 [multiplier]
kDefaultInfoWeightContentScale: float = 1.0         # 通常の内容語・漢字・固有名詞 (固定テーブル未使用時の既定) [multiplier]
kDefaultInfoWeightBpeBaseScale: float = 0.85        # 連続 BPE 自己情報量テーブルの下限係数 (高頻度内容語) [multiplier]
kDefaultInfoWeightBpeRareSpan: float = 1.35         # 連続 BPE 自己情報量テーブルの希少度上乗せ幅 (最希少語 -> 0.85+1.35=2.20) [multiplier]
kDefaultInfoWeightRedundantScale: float = 0.35      # 高冗長な助詞・語尾・句読点ペア (言い換えで意味が壊れにくい) [multiplier]

# 状態依存の簡易露出度定数 (k=8/0-cold SQ2 vs k=16 Exact)
kExposureSq2K8ColdCapped: float = 0.45              # k=8, max_cold=0, m=0 時の標準被曝度
kExposureSq2K12Code: float = 0.30                   # k=12, max_cold=2, m=0 時の被曝度
kExposureSq2K16Full: float = 0.15                   # k=16, max_cold=-1, m=0 時の被曝度
kExposureExactFine: float = 0.00                    # k=16 + Fine 完了時 (被曝ゼロ)


@dataclass(frozen=True)
class KimiKtr4Config:
    enabled: bool = kDefaultKimiKtr4Enabled
    margin_hard_prose: float = kDefaultMarginHardProseLogits
    margin_hard_strict: float = kDefaultMarginHardStrictLogits
    margin_soft: float = kDefaultMarginSoftLogits
    exposure_thresh: float = kDefaultExposureThresh
    min_exp_for_hard: float = kDefaultMinExposureForHard
    ngram_boost: float = kDefaultNgramBoostLogits
    verify_active_k: int = kDefaultVerifyActiveK
    verify_fine_m: int = kDefaultVerifyFineM
    verify_max_cold: int = kDefaultVerifyMaxCold
    use_info_weighted_exposure: bool = kDefaultUseInfoWeightedExposure
    info_weight_digit: float = kDefaultInfoWeightDigitScale
    info_weight_byte_fallback: float = kDefaultInfoWeightByteFallbackScale
    info_weight_strict: float = kDefaultInfoWeightStrictScale
    info_weight_content: float = kDefaultInfoWeightContentScale
    info_weight_redundant: float = kDefaultInfoWeightRedundantScale


@dataclass
class KimiKtr4RoundDecision:
    should_verify: bool = False
    trigger_pos_in_winner: int = -1
    min_margin: float = float("inf")
    exposure: float = 0.0
    reason: str = "skip"
    ngram_hit: bool = False
    strict_state: bool = False
    fast_top1_tokens: list[int] = field(default_factory=list)


@dataclass
class KimiKtr4AdapterEvent:
    prev2_tok: int
    prev1_tok: int
    tok_fast: int
    tok_exact: int
    margin_fast: float
    exposure: float
    reason: str
    strict_state: bool


@dataclass
class _NgramSlot:
    key: int = 0
    flips: int = 0
    checks: int = 0
    occupied: bool = False


def compute_top1_top2_ids_and_margin_np(logits_1d: np.ndarray) -> tuple[int, int, float, bool]:
    """1D ロジット配列から厳密な Top-1 ID、Top-2 ID、およびマージン (z1 - z2) を返す。

    入力:
      logits_1d: 語彙サイズ V の 1 次元ロジット配列 [logits]。
    出力:
      (top1_id, top2_id, margin_logits, ok) の 4 要素タプル。
      有効な有限要素が 2 未満の場合は (kInvalidTokenId, kInvalidTokenId, 0.0, False) を返す。
    """
    arr = np.asarray(logits_1d, dtype=np.float32)
    if arr.ndim != 1 or arr.size < 2:
        return kInvalidTokenId, kInvalidTokenId, 0.0, False
    finite_mask = np.isfinite(arr)
    if int(np.count_nonzero(finite_mask)) < 2:
        return kInvalidTokenId, kInvalidTokenId, 0.0, False
    work = np.where(finite_mask, arr, -np.inf)
    # argpartition は O(V) で上位 2 要素を取得 (同値時は語彙 ID 最小を優先)
    top2_idx = np.argpartition(work, -2)[-2:]
    i0, i1 = int(top2_idx[0]), int(top2_idx[1])
    v0, v1 = float(work[i0]), float(work[i1])
    if v1 > v0 or (v1 == v0 and i1 < i0):
        best_id, second_id, best1, best2 = i1, i0, v1, v0
    else:
        best_id, second_id, best1, best2 = i0, i1, v0, v1
    # 同値タイが上位 2 以外にもある場合の最小 ID 決定論保証
    max_matches = np.flatnonzero(work == best1)
    if max_matches.size > 1:
        best_id = int(max_matches[0])
        second_id = int(max_matches[1])
        best2 = best1
    return best_id, second_id, float(best1 - best2), True


def compute_top1_top2_margin_np(logits_1d: np.ndarray) -> tuple[int, float, bool]:
    """1D ロジット配列から厳密な Top-1 ID と Top-1 vs Top-2 マージン (z1 - z2) を返す。"""
    best_id, _, margin, ok = compute_top1_top2_ids_and_margin_np(logits_1d)
    return best_id, margin, ok


def estimate_round_exposure(
    *,
    active_k: int,
    max_cold: int,
    fine_m: int,
    round_lru_sq2_hit_pct: float = 100.0,
) -> float:
    """直近の高速パス実行設定と LRU ヒット率から低ビット・コールド被曝度 [0..1] を推定する。"""
    if active_k >= 16 and max_cold < 0 and fine_m > 0:
        return kExposureExactFine
    if active_k >= 16 and max_cold < 0:
        base = kExposureSq2K16Full
    elif active_k >= 12 and max_cold != 0:
        base = kExposureSq2K12Code
    else:
        base = kExposureSq2K8ColdCapped
    # LRU ミスが多いラウンドほどコールド脱落リスクを加算
    miss_frac = max(0.0, min(1.0, (100.0 - float(round_lru_sq2_hit_pct)) / 100.0))
    return min(1.0, base + 0.35 * miss_frac)


def _make_ngram_key(prev2_tok: int, prev1_tok: int) -> int:
    hi = int(prev2_tok) & 0xFFFFFFFF
    lo = int(prev1_tok) & 0xFFFFFFFF
    return (hi << 32) | lo


def _hash_key_u32(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
    return int(x & 0xFFFFFFFF)


class KimiKtr4EccController:
    """Product Automaton 埋め込み型 KTR4 Margin-Lock コントローラ。"""

    def __init__(
        self,
        cfg: KimiKtr4Config | None = None,
        adapter_callback: Callable[[KimiKtr4AdapterEvent], None] | None = None,
    ) -> None:
        self.cfg = cfg or KimiKtr4Config()
        self._adapter_cb = adapter_callback
        self._ngram: list[_NgramSlot] = [_NgramSlot() for _ in range(kDefaultNgramTableSize)]
        self.rounds_total: int = 0
        self.tokens_checked: int = 0
        self.rounds_verified: int = 0
        # ラウンド単位（<= rounds_verified）とトークン位置単位を厳密に分離し、
        # 「Top-1 変化＝必ず誤り修正」と混同しないよう中立名で記録する。
        self.rounds_with_top1_change: int = 0
        self.tokens_verified: int = 0
        self.token_top1_disagreements: int = 0
        self.ngram_hits: int = 0
        self.ngram_entries: int = 0
        self.sum_verify_ms: float = 0.0
        self.sum_exposure: float = 0.0

    def update_policy(
        self,
        *,
        margin_hard_prose: float | None = None,
        margin_hard_strict: float | None = None,
        margin_soft: float | None = None,
        exposure_thresh: float | None = None,
        ngram_boost: float | None = None,
        verify_active_k: int | None = None,
        verify_fine_m: int | None = None,
        verify_max_cold: int | None = None,
    ) -> KimiKtr4Config:
        """実行中にサーバ再起動なしで KTR4 ポリシーを動的更新する。"""
        hp = max(0.0, self.cfg.margin_hard_prose if margin_hard_prose is None else float(margin_hard_prose))
        hs = max(0.0, self.cfg.margin_hard_strict if margin_hard_strict is None else float(margin_hard_strict))
        ms = max(max(hp, hs), self.cfg.margin_soft if margin_soft is None else float(margin_soft))
        et = max(0.0, self.cfg.exposure_thresh if exposure_thresh is None else float(exposure_thresh))
        nb = max(0.0, self.cfg.ngram_boost if ngram_boost is None else float(ngram_boost))
        ak = max(1, self.cfg.verify_active_k if verify_active_k is None else int(verify_active_k))
        fm = max(0, self.cfg.verify_fine_m if verify_fine_m is None else int(verify_fine_m))
        mc = self.cfg.verify_max_cold if verify_max_cold is None else int(verify_max_cold)
        self.cfg = KimiKtr4Config(
            enabled=self.cfg.enabled,
            margin_hard_prose=hp,
            margin_hard_strict=hs,
            margin_soft=ms,
            exposure_thresh=et,
            min_exp_for_hard=self.cfg.min_exp_for_hard,
            ngram_boost=nb,
            verify_active_k=ak,
            verify_fine_m=fm,
            verify_max_cold=mc,
            use_info_weighted_exposure=self.cfg.use_info_weighted_exposure,
            info_weight_digit=self.cfg.info_weight_digit,
            info_weight_byte_fallback=self.cfg.info_weight_byte_fallback,
            info_weight_strict=self.cfg.info_weight_strict,
            info_weight_content=self.cfg.info_weight_content,
            info_weight_redundant=self.cfg.info_weight_redundant,
        )
        return self.cfg

    def _compute_token_info_weight(
        self,
        *,
        cur_tok: int,
        top1_id: int,
        top2_id: int,
        strict_state: bool,
        strict_token_ids: set[int] | frozenset[int] | None,
        redundant_token_ids: set[int] | frozenset[int] | None,
        token_importance_table: np.ndarray | None = None,
    ) -> tuple[float, str, bool]:
        """トークンの情報感度係数 W_info と分類ラベルを返す。

        物理的な低ビット被曝度 E_lowbit に掛ける単一スカラー W_info を決める:
          - `token_importance_table` (全語彙連続自己情報量テーブル: 640 KB float32) が渡された場合:
            1) Top-1 / Top-2 それぞれを O(1) ルックアップし `max(I[top1], I[top2])` を採用する。
               これにより数字 (`1949` vs `194年`)、不完全 UTF-8 稀漢字 (`咲き誇り` vs `咲き誰り`)、
               高希少医療・固有名詞 (`心室`・`奉化`・`CUDA`) を辞書なしで一括保護しつつ、
               双方が高冗長 (`I <= redundant`) な言い回し分岐 (`は/が`, `です/ます`) は自動でスキップする。
            2) `strict_state=True` (CODE_SYNTAX 等) 時は `info_weight_strict` を下限として保証する。
          - `token_importance_table` が未指定の場合:
            従来の 4 段階離散重み (`digit / strict / redundant / content`) にフォールバックする。
        """
        is_digit_candidate = bool(
            strict_token_ids is not None
            and (
                cur_tok in strict_token_ids
                or top1_id in strict_token_ids
                or top2_id in strict_token_ids
            )
        )
        if token_importance_table is not None:
            vsz = int(token_importance_table.shape[0])
            w1 = (
                float(token_importance_table[top1_id])
                if 0 <= top1_id < vsz
                else float(self.cfg.info_weight_content)
            )
            w2 = (
                float(token_importance_table[top2_id])
                if 0 <= top2_id < vsz
                else float(self.cfg.info_weight_content)
            )
            w_cur = (
                float(token_importance_table[cur_tok])
                if (0 <= cur_tok < vsz and is_digit_candidate)
                else 0.0
            )
            w_pair = max(w1, w2, w_cur)
            if strict_state and w_pair < float(self.cfg.info_weight_strict):
                return float(self.cfg.info_weight_strict), "info_exp_strict", is_digit_candidate
            if is_digit_candidate:
                return max(w_pair, float(self.cfg.info_weight_digit)), "info_exp_digit", True
            if w_pair <= float(self.cfg.info_weight_redundant) + 1e-6:
                return w_pair, "info_exp_redundant", False
            if w_pair >= float(self.cfg.info_weight_byte_fallback) - 1e-6:
                return w_pair, "info_exp_high_info", False
            return w_pair, "info_exp_content", False

        if is_digit_candidate:
            return float(self.cfg.info_weight_digit), "info_exp_digit", True
        if strict_state:
            return float(self.cfg.info_weight_strict), "info_exp_strict", False
        if (
            redundant_token_ids is not None
            and top1_id in redundant_token_ids
            and top2_id in redundant_token_ids
        ):
            return float(self.cfg.info_weight_redundant), "info_exp_redundant", False
        return float(self.cfg.info_weight_content), "info_exp_content", False

    def set_adapter_callback(
        self,
        adapter_callback: Callable[[KimiKtr4AdapterEvent], None] | None,
    ) -> None:
        """覚醒時 HARQ 反転イベントを受け取るコールバックを後から設定／解除する。"""
        self._adapter_cb = adapter_callback

    def lookup_ngram_hot(self, prev2_tok: int, prev1_tok: int) -> bool:
        if prev1_tok < 0:
            return False
        key = _make_ngram_key(prev2_tok, prev1_tok)
        idx = _hash_key_u32(key) & (kDefaultNgramTableSize - 1)
        sl = self._ngram[idx]
        return sl.occupied and sl.key == key and sl.flips >= 1

    def evaluate_winner_path(
        self,
        *,
        ver_logits: np.ndarray,
        winner_nodes: list[int],
        tree_token_ids: list[int],
        committed_prefix_tail: list[int],
        exposure: float,
        strict_state: bool,
        strict_token_ids: set[int] | frozenset[int] | None = None,
        redundant_token_ids: set[int] | frozenset[int] | None = None,
        token_importance_table: np.ndarray | None = None,
    ) -> KimiKtr4RoundDecision:
        """採択予定の `winner_nodes` 経路を走査し、HARQ Exact 再検証の要否を判定する。

        既定 (`use_info_weighted_exposure=False`):
          従来の `hard_prose` / `hard_strict` / `hard_strict_digit` / `soft_lowbit_exposure`
          の段階判定をそのまま維持する。
        オプトイン (`use_info_weighted_exposure=True`):
          個別の if 分岐を廃止し、情報重み付き低ビット被曝度
          `E_eff = E_lowbit * W_info` による単一ゲートで統一判定する。
        """
        dec = KimiKtr4RoundDecision(exposure=float(exposure), strict_state=bool(strict_state))
        if not self.cfg.enabled or not winner_nodes:
            return dec

        self.rounds_total += 1
        self.sum_exposure += float(exposure)

        hist = list(committed_prefix_tail[-2:])

        for pos_i, node_idx in enumerate(winner_nodes):
            self.tokens_checked += 1
            cur_tok = int(tree_token_ids[node_idx])
            prev2 = int(hist[-1]) if len(hist) >= 1 else kInvalidTokenId
            prev1 = cur_tok
            hist.append(cur_tok)

            top1_id, top2_id, margin, ok = compute_top1_top2_ids_and_margin_np(ver_logits[node_idx])
            dec.fast_top1_tokens.append(top1_id)
            if not ok:
                continue
            if margin < dec.min_margin:
                dec.min_margin = margin

            ng_hot = self.lookup_ngram_hot(prev2, prev1)
            if ng_hot:
                self.ngram_hits += 1
            boost = self.cfg.ngram_boost if ng_hot else 0.0

            if exposure < self.cfg.min_exp_for_hard and not ng_hot:
                continue

            triggered_reason: str | None = None
            is_digit_strict = False

            if self.cfg.use_info_weighted_exposure:
                # 情報重み付き低ビット被曝度 E_eff = E_lowbit * W_info による単一統一ルール:
                # 数字は高重み (W_info>1) で確実に捕捉し、助詞・語尾等の冗長ペアは低重み (W_info<1) で
                # 自動的にスキップしてベース速度 (~10 tok/s) を保つ。
                info_w, info_reason, is_digit_strict = self._compute_token_info_weight(
                    cur_tok=cur_tok,
                    top1_id=top1_id,
                    top2_id=top2_id,
                    strict_state=bool(strict_state),
                    strict_token_ids=strict_token_ids,
                    redundant_token_ids=redundant_token_ids,
                    token_importance_table=token_importance_table,
                )
                eff_exposure = float(exposure) * info_w
                eff_margin_thresh = (
                    min(float(self.cfg.margin_soft), float(self.cfg.margin_hard_prose) * info_w)
                    + boost
                )
                if (eff_exposure >= self.cfg.exposure_thresh or ng_hot) and margin < eff_margin_thresh:
                    triggered_reason = (
                        "ngram_boosted"
                        if (ng_hot and eff_exposure < self.cfg.exposure_thresh)
                        else info_reason
                    )
            else:
                is_digit_strict = bool(
                    strict_token_ids is not None
                    and (cur_tok in strict_token_ids or top1_id in strict_token_ids)
                )
                pos_strict = bool(strict_state) or is_digit_strict
                base_hard = self.cfg.margin_hard_strict if pos_strict else self.cfg.margin_hard_prose
                eff_hard = base_hard + boost
                eff_soft = self.cfg.margin_soft + boost

                if margin < base_hard:
                    if strict_state:
                        triggered_reason = "hard_strict"
                    elif is_digit_strict:
                        triggered_reason = "hard_strict_digit"
                    else:
                        triggered_reason = "hard_prose"
                elif ng_hot and margin < eff_hard:
                    triggered_reason = "ngram_boosted"
                elif margin < eff_soft and exposure >= self.cfg.exposure_thresh:
                    triggered_reason = "ngram_boosted" if ng_hot else "soft_lowbit_exposure"

            if triggered_reason is not None and not dec.should_verify:
                dec.should_verify = True
                dec.trigger_pos_in_winner = pos_i
                dec.reason = triggered_reason
                dec.ngram_hit = ng_hot
                if is_digit_strict:
                    dec.strict_state = True

        return dec

    def record_verify_result(
        self,
        *,
        committed_prefix_tail: list[int],
        winner_token_ids: list[int],
        fast_top1_tokens: list[int],
        exact_top1_tokens: list[int],
        min_margin_fast: float,
        exposure: float,
        reason: str,
        strict_state: bool,
        verify_ms: float,
    ) -> int:
        """HARQ 再検証結果を記録し、Top-1 不一致観測コンテキストを 2-gram 昇格表へ登録する。"""
        self.rounds_verified += 1
        self.sum_verify_ms += float(verify_ms)

        disagreements_here = 0
        hist = list(committed_prefix_tail[-2:])
        n_cmp = min(len(winner_token_ids), len(fast_top1_tokens), len(exact_top1_tokens))
        self.tokens_verified += n_cmp
        for i in range(n_cmp):
            cur_tok = int(winner_token_ids[i])
            prev2 = int(hist[-1]) if len(hist) >= 1 else kInvalidTokenId
            prev1 = cur_tok
            hist.append(cur_tok)

            t_fast = int(fast_top1_tokens[i])
            t_exact = int(exact_top1_tokens[i])
            if t_fast != t_exact:
                disagreements_here += 1
                self.token_top1_disagreements += 1
                if prev1 >= 0:
                    key = _make_ngram_key(prev2, prev1)
                    idx = _hash_key_u32(key) & (kDefaultNgramTableSize - 1)
                    sl = self._ngram[idx]
                    if not sl.occupied or sl.key != key:
                        if not sl.occupied:
                            self.ngram_entries += 1
                        sl.key = key
                        sl.flips = 1
                        sl.checks = 1
                        sl.occupied = True
                    else:
                        sl.flips += 1
                        sl.checks += 1
                if self._adapter_cb is not None:
                    self._adapter_cb(
                        KimiKtr4AdapterEvent(
                            prev2_tok=prev2,
                            prev1_tok=prev1,
                            tok_fast=t_fast,
                            tok_exact=t_exact,
                            margin_fast=float(min_margin_fast),
                            exposure=float(exposure),
                            reason=reason,
                            strict_state=bool(strict_state),
                        )
                    )
        if disagreements_here > 0:
            self.rounds_with_top1_change += 1
        return disagreements_here

    def stats_dict(self) -> dict[str, Any]:
        verify_pct = (
            100.0 * float(self.rounds_verified) / float(max(1, self.rounds_total))
            if self.rounds_total > 0
            else 0.0
        )
        round_change_pct = (
            100.0 * float(self.rounds_with_top1_change) / float(max(1, self.rounds_verified))
            if self.rounds_verified > 0
            else 0.0
        )
        tok_disagree_pct = (
            100.0 * float(self.token_top1_disagreements) / float(max(1, self.tokens_verified))
            if self.tokens_verified > 0
            else 0.0
        )
        avg_ms = (
            float(self.sum_verify_ms) / float(max(1, self.rounds_verified))
            if self.rounds_verified > 0
            else 0.0
        )
        return {
            "enabled": bool(self.cfg.enabled),
            "rounds_total": int(self.rounds_total),
            "tokens_checked": int(self.tokens_checked),
            "rounds_verified": int(self.rounds_verified),
            "verify_round_pct": round(verify_pct, 2),
            "rounds_with_top1_change": int(self.rounds_with_top1_change),
            "round_top1_change_rate_pct": round(round_change_pct, 2),
            "tokens_verified": int(self.tokens_verified),
            "token_top1_disagreements": int(self.token_top1_disagreements),
            "token_top1_disagreement_pct": round(tok_disagree_pct, 2),
            "ngram_hits": int(self.ngram_hits),
            "ngram_entries": int(self.ngram_entries),
            "avg_verify_ms": round(avg_ms, 2),
            "verify_active_k": int(self.cfg.verify_active_k),
            "verify_fine_m": int(self.cfg.verify_fine_m),
            "use_info_weighted_exposure": bool(self.cfg.use_info_weighted_exposure),
        }

    def export_ngram_entries(self) -> list[dict[str, int]]:
        """睡眠時の記憶固定化用: 反転学習済み 2-gram エントリをシリアライズ可能形式で返す。"""
        out: list[dict[str, int]] = []
        for sl in self._ngram:
            if sl.occupied and sl.flips >= 1:
                out.append(
                    {
                        "key": int(sl.key),
                        "flips": int(sl.flips),
                        "checks": int(sl.checks),
                    }
                )
        return out

    def load_ngram_entries(self, entries: list[dict[str, Any]]) -> int:
        """睡眠固定化済み 2-gram エントリを起動時に復元する (復元件数を返す)。"""
        loaded = 0
        for row in entries:
            key = int(row.get("key", 0))
            flips = max(1, int(row.get("flips", 1)))
            checks = max(flips, int(row.get("checks", flips)))
            idx = _hash_key_u32(key) & (kDefaultNgramTableSize - 1)
            sl = self._ngram[idx]
            if not sl.occupied:
                self.ngram_entries += 1
            sl.key = key
            sl.flips = flips
            sl.checks = checks
            sl.occupied = True
            loaded += 1
        return loaded


def build_ktr4_strict_digit_token_ids(tok: Any) -> frozenset[int]:
    """トークナイザ語彙から ASCII 数字 (`0-9`) または等号 (`=`) を含むトークン ID 集合を構築する。

    `PureTiktokenBPE` のように `id_to_bytes: dict[int, bytes]` を持つ場合は
    UTF-8 の ASCII 非衝突性（`0x30..0x39`, `0x3d` はマルチバイト文字に現れない）を
    利用して < 10 ms で全語彙を走査し、それ以外のトークナイザには `decode([tid])` で安全にフォールバックする。
    """
    digit_ids: set[int] = set()
    id_to_bytes = getattr(tok, "id_to_bytes", None)
    if isinstance(id_to_bytes, dict):
        for tid, raw in id_to_bytes.items():
            if isinstance(raw, (bytes, bytearray)) and any(
                (48 <= b <= 57) or (b == 61) for b in raw
            ):
                digit_ids.add(int(tid))
        return frozenset(digit_ids)

    vsz = int(getattr(tok, "vocab_size", 0) or 0)
    if vsz <= 0 and hasattr(tok, "__len__"):
        vsz = int(len(tok))
    for tid in range(vsz):
        try:
            piece = tok.decode([tid])
        except Exception:
            continue
        if isinstance(piece, str) and any(("0" <= ch <= "9") or (ch == "=") for ch in piece):
            digit_ids.add(tid)
    return frozenset(digit_ids)


# 高冗長トークン分類の構造定数 (固有の単語辞書を持たず Unicode 構造のみで判定する)
_kRedundantPunctChars: frozenset[str] = frozenset(
    "、。，．,.;:!?！？（）()「」『』・〜～ー―—-\t\n\r "
)
_kMaxRedundantHiraganaChars: int = 2


def _is_redundant_prose_piece(piece: str) -> bool:
    """構造規則のみで「高冗長な文章機能語・句読点」かを判定する。

    - 句読点・空白のみから成るトークン、または
    - 1〜2 文字の純ひらがな (助詞「は/が/の/を/に/で/と」や語尾「です/ます/した/いる」等)
    を対象とし、3 文字以上のひらがな読み (例: 固有名詞読み) や漢字・カタカナ・数字・英単語は除外する。
    """
    if not piece:
        return False
    stripped = piece.strip(" ")
    if not stripped:
        return True
    if all(ch in _kRedundantPunctChars for ch in stripped):
        return True
    if len(stripped) <= _kMaxRedundantHiraganaChars and all(
        "\u3041" <= ch <= "\u3096" for ch in stripped
    ):
        return True
    return False


def build_ktr4_redundant_prose_token_ids(tok: Any) -> frozenset[int]:
    """トークナイザ語彙から高冗長な句読点・短ひらがな機能語トークン ID 集合を構築する。

    `id_to_bytes: dict[int, bytes]` を持つ `PureTiktokenBPE` 互換トークナイザでは
    UTF-8 デコードにより起動時 < 30 ms で走査し、それ以外は `decode([tid])` にフォールバックする。
    """
    redundant_ids: set[int] = set()
    id_to_bytes = getattr(tok, "id_to_bytes", None)
    if isinstance(id_to_bytes, dict):
        for tid, raw in id_to_bytes.items():
            if not isinstance(raw, (bytes, bytearray)):
                continue
            try:
                piece = bytes(raw).decode("utf-8")
            except UnicodeDecodeError:
                continue
            if _is_redundant_prose_piece(piece):
                redundant_ids.add(int(tid))
        return frozenset(redundant_ids)

    vsz = int(getattr(tok, "vocab_size", 0) or 0)
    if vsz <= 0 and hasattr(tok, "__len__"):
        vsz = int(len(tok))
    for tid in range(vsz):
        try:
            piece = tok.decode([tid])
        except Exception:
            continue
        if isinstance(piece, str) and _is_redundant_prose_piece(piece):
            redundant_ids.add(tid)
    return frozenset(redundant_ids)


def build_ktr4_token_importance_table(
    tok: Any,
    *,
    weight_digit: float = kDefaultInfoWeightDigitScale,
    weight_byte_fallback: float = kDefaultInfoWeightByteFallbackScale,
    weight_redundant: float = kDefaultInfoWeightRedundantScale,
    bpe_base: float = kDefaultInfoWeightBpeBaseScale,
    bpe_rare_span: float = kDefaultInfoWeightBpeRareSpan,
) -> tuple[np.ndarray, dict[str, int]]:
    """全語彙に対する連続「自己情報量・脆弱性」重要度テーブル `float32[V]` を構築する。

    固有の単語辞書・言語別リストを持たず、3 つの普遍的構造信号だけで全トークンの重要度を決定する:
      1) 数字・等号 (`0-9`, `=`): 冗長性ゼロ・1 桁反転で事実破綻 -> `weight_digit`
      2) 不完全 UTF-8 バイト分割トークン: 稀漢字が後半 1 バイト反転で別漢字化
         (例: `誇` E8 AA 87 vs `誰` E8 AA B0) -> `weight_byte_fallback`
      3) 句読点・1〜2 文字純ひらがな機能語: 高冗長言い換えペア -> `weight_redundant`
      4) その他すべての語 (漢字・医療語・固有名詞・英単語・コード):
         BPE マージ順位 (= 出現頻度の逆順) に基づく連続自己情報量近似
         `bpe_base + bpe_rare_span * sqrt(tid / V)` (高頻度語 ~0.85 -> 最希少専門語 ~2.20)。

    戻り値:
      (importance_table: np.ndarray[float32, (V,)], summary_counts: dict[str, int])
    """
    id_to_bytes = getattr(tok, "id_to_bytes", None)
    if isinstance(id_to_bytes, dict) and id_to_bytes:
        vsz = max(int(k) for k in id_to_bytes.keys()) + 1
    else:
        vsz = int(getattr(tok, "vocab_size", 0) or 0)
        if vsz <= 0 and hasattr(tok, "__len__"):
            vsz = int(len(tok))
    vsz = max(1, vsz)

    table = np.full(vsz, float(bpe_base), dtype=np.float32)
    counts = {"vocab": vsz, "digit": 0, "byte_fallback": 0, "redundant": 0, "bpe_content": 0}
    inv_v = 1.0 / float(max(1, vsz - 1))

    if isinstance(id_to_bytes, dict):
        for tid_raw, raw in id_to_bytes.items():
            tid = int(tid_raw)
            if tid < 0 or tid >= vsz or not isinstance(raw, (bytes, bytearray)):
                continue
            b_bytes = bytes(raw)
            if any((48 <= b <= 57) or (b == 61) for b in b_bytes):
                table[tid] = float(weight_digit)
                counts["digit"] += 1
                continue
            try:
                piece = b_bytes.decode("utf-8")
            except UnicodeDecodeError:
                # 稀漢字・多バイト文字の途中バイト分割トークン
                table[tid] = float(weight_byte_fallback)
                counts["byte_fallback"] += 1
                continue
            if _is_redundant_prose_piece(piece):
                table[tid] = float(weight_redundant)
                counts["redundant"] += 1
            else:
                rank_norm = max(0.0, min(1.0, float(tid) * inv_v))
                table[tid] = float(bpe_base) + float(bpe_rare_span) * math.sqrt(rank_norm)
                counts["bpe_content"] += 1
        return table, counts

    for tid in range(vsz):
        try:
            piece = tok.decode([tid])
        except Exception:
            table[tid] = float(weight_byte_fallback)
            counts["byte_fallback"] += 1
            continue
        if not isinstance(piece, str) or "\ufffd" in piece:
            table[tid] = float(weight_byte_fallback)
            counts["byte_fallback"] += 1
        elif any(("0" <= ch <= "9") or (ch == "=") for ch in piece):
            table[tid] = float(weight_digit)
            counts["digit"] += 1
        elif _is_redundant_prose_piece(piece):
            table[tid] = float(weight_redundant)
            counts["redundant"] += 1
        else:
            rank_norm = max(0.0, min(1.0, float(tid) * inv_v))
            table[tid] = float(bpe_base) + float(bpe_rare_span) * math.sqrt(rank_norm)
            counts["bpe_content"] += 1
    return table, counts


def append_ktr4_awake_flip_event(
    log_path: str | Path,
    event: KimiKtr4AdapterEvent,
    *,
    tok: Any | None = None,
) -> None:
    """覚醒時の HARQ Top-1 反転イベントを JSONL 海馬ログへ 1 行追記する (睡眠時解析・固定化用)。"""
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tok_fast_str = ""
    tok_exact_str = ""
    if tok is not None:
        try:
            tok_fast_str = str(tok.decode([int(event.tok_fast)]))
            tok_exact_str = str(tok.decode([int(event.tok_exact)]))
        except Exception:
            tok_fast_str = ""
            tok_exact_str = ""
    rec = {
        "ts_unix": round(time.time(), 3),
        "prev2_tok": int(event.prev2_tok),
        "prev1_tok": int(event.prev1_tok),
        "tok_fast": int(event.tok_fast),
        "tok_exact": int(event.tok_exact),
        "tok_fast_str": tok_fast_str,
        "tok_exact_str": tok_exact_str,
        "margin_fast": round(float(event.margin_fast), 4),
        "exposure": round(float(event.exposure), 4),
        "reason": str(event.reason),
        "strict_state": bool(event.strict_state),
    }
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
