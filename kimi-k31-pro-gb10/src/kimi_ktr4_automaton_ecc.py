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
import math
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


def compute_top1_top2_margin_np(logits_1d: np.ndarray) -> tuple[int, float, bool]:
    """1D ロジット配列から厳密な Top-1 ID と Top-1 vs Top-2 マージン (z1 - z2) を返す。"""
    arr = np.asarray(logits_1d, dtype=np.float32)
    if arr.ndim != 1 or arr.size < 2:
        return kInvalidTokenId, 0.0, False
    finite_mask = np.isfinite(arr)
    if int(np.count_nonzero(finite_mask)) < 2:
        return kInvalidTokenId, 0.0, False
    work = np.where(finite_mask, arr, -np.inf)
    # argpartition は O(V) で上位 2 要素を取得 (同値時は語彙 ID 最小を優先)
    top2_idx = np.argpartition(work, -2)[-2:]
    i0, i1 = int(top2_idx[0]), int(top2_idx[1])
    v0, v1 = float(work[i0]), float(work[i1])
    if v1 > v0 or (v1 == v0 and i1 < i0):
        best_id, best1, best2 = i1, v1, v0
    else:
        best_id, best1, best2 = i0, v0, v1
    # 同値タイが上位 2 以外にもある場合の最小 ID 決定論保証
    max_matches = np.flatnonzero(work == best1)
    if max_matches.size > 1:
        best_id = int(max_matches[0])
        best2 = best1
    return best_id, float(best1 - best2), True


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
        )
        return self.cfg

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
    ) -> KimiKtr4RoundDecision:
        """採択予定の `winner_nodes` 経路を走査し、HARQ Exact 再検証の要否を判定する。

        `strict_token_ids` (オプトイン: 数字・等号など数値厳密トークン集合) が指定された場合、
        通常文章状態 (`strict_state=False`) でも該当トークン位置のみ `margin_hard_strict` を適用する。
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

            top1_id, margin, ok = compute_top1_top2_margin_np(ver_logits[node_idx])
            dec.fast_top1_tokens.append(top1_id)
            if not ok:
                continue
            if margin < dec.min_margin:
                dec.min_margin = margin

            is_digit_strict = bool(
                strict_token_ids is not None
                and (cur_tok in strict_token_ids or top1_id in strict_token_ids)
            )
            pos_strict = bool(strict_state) or is_digit_strict
            base_hard = self.cfg.margin_hard_strict if pos_strict else self.cfg.margin_hard_prose

            ng_hot = self.lookup_ngram_hot(prev2, prev1)
            if ng_hot:
                self.ngram_hits += 1
            boost = self.cfg.ngram_boost if ng_hot else 0.0
            eff_hard = base_hard + boost
            eff_soft = self.cfg.margin_soft + boost

            if exposure < self.cfg.min_exp_for_hard and not ng_hot:
                continue

            triggered_reason: str | None = None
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
        }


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
