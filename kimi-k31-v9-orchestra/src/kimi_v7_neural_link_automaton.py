#!/usr/bin/env python3
"""
[STRICTLY INTERNAL — DO NOT PUBLISH]
KISNnoichigeki V7 — Inter-Layer Neural Link Automaton (層間ニューラルリンク・オートマトン)

責務 (Responsibility):
  - Kimi-K3.1-Pro (93 層: L0 Dense, L1..L92 MoE 各 896 エキスパート) における
    層間エキスパート活性連鎖 `L -> L+1..L+3` をスパース重み付き有向遷移オートマトンとして
    オンライン EWMA 学習する。
  - 2 つの高速・決定的予測モード (`< 1 ms`) を提供する:
      1. モード A (`predict_lookahead_from_layer`): 層 `L` の活性エキスパート集合から、
         直後 `L+1..L+3` の未常駐 (cold) 連鎖エキスパートを即座に予測（裏スレッド DRAM 先読み用）。
      2. モード B (`predict_chain_from_seeds`): 浅層シード（例: Phase 0 統計プライアの `L1..L10`）から
         厳密前向き・層単位 L1 正規化スプレッディング活性を `L = 1 -> 92` へ伝播させ、
         統計テーブル未登録の深層 (`L11..L92`) 知識エキスパートまで一括予測する。
  - 将来の C++ 93 層ループ (`libkimi_v7_tp8_loop.so`) へ `ctypes` 直渡しできる
    コンパクト CSR 配列 (`row_ptr, dst_layer, dst_exp, weight_f32`) のエクスポートと、
    原子 JSON 永続化 (`tmp + os.replace`) を提供する。

所有権・同期・安全不変条件 (Ownership / Sync / Safety Invariants):
  - 全遷移辺は厳密前向き (`dst_layer = src_layer + hop_delta`, `1 <= hop_delta <= max_lookahead_hops`,
    `dst_layer <= 92`) のみ許可するため、グラフは有向非巡回 (DAG) であり無限ループ・サイクルは構造上発生しない。
  - `(src_layer, src_exp, hop_delta)` あたりの保持辺数を `max_transitions_per_node` (既定 8) に
    上限剪定し、メモリ使用量 (`< 5 MiB` 規模) と探索時間 (`< 1 ms`) の上界を保証する。
  - モード B の伝播状態は各層で L1 正規化 (`sum <= 1.0`) するため、92 層連続伝播でも
    指数爆発・92 ホップ減衰アンダーフローの双方を防止する。
  - 本クラス自体はスレッドセーフなロックを持たないため、マルチスレッド共有時は呼び出し元が
    適切なロック (例: `KimiNozoEngine.lock`) 下で `observe_layer_chain` を呼ぶこと。

ここでは扱わないこと (Out of Scope):
  - GPU カーネル実行・VRAM LRU 制御・RoCEv2 RDMA 転送 (`kimi_v7_moe_runtime.cu` / `kimi_v7_tp8_loop.cpp` が担当)。
  - `publish/KISNnoichigeki/` 向け公開コード。
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np


# ---- モデル固有定数 (Kimi-K3.1-Pro 93L 固定トポロジ) ----
kNumLayersTotal: int = 93
kFirstMoeLayerIdx: int = 1
kLastMoeLayerIdx: int = 92
kNumMoeLayers: int = 92
kMaxSrcMoeLayerIdx: int = kLastMoeLayerIdx - 1
kNumExpertsTotal: int = 896

# ---- オートマトン調整可能定数 (単位・用途明記) ----
kMaxLookaheadHops: int = 3
kDefaultHopDecays: tuple[float, ...] = (1.0, 0.55, 0.25)  # hop_delta = 1, 2, 3 の減衰重み
kMaxTransitionsPerNode: int = 8                           # (L, u, dL) あたりの最大保持遷移本数
kDefaultTopKSrc: int = 4                                  # 学習時に送信元層から採用する上位エキスパート数
kDefaultTopKDst: int = 4                                  # 学習時に送信先層から採用する上位エキスパート数
kDefaultEwmaAlpha: float = 0.25                           # EWMA オンライン学習率 (0, 1]
kMinRetainedEdgeWeight: float = 1e-6                      # 剪定対象となる最小辺重み
kDefaultMinPredictScore: float = 1e-4                     # 予測出力に含める最小スコア閾値
kDefaultMaxLookaheadExpertsPerLayer: int = 6              # モード A: 1 層あたり最大予測件数
kDefaultMaxChainExpertsPerLayer: int = 6                  # モード B: 1 層あたり最大予測件数
kDefaultMaxChainTotalExperts: int = 450                   # モード B: 全 92 層合計の最大予測件数
kDefaultSpreadDecayPerHop: float = 0.85                   # モード B: 多ホップ伝播時の hop_delta > 1 追加減衰
kDefaultSpreadTopKActivePerLayer: int = 8                 # モード B: 各層から次層へ伝播する上位活性ノード数上限
kPropagationConfidenceFloor: float = 1e-3                 # モード B: 極小ノイズエネルギーの 1.0 増幅を抑止する下限
kAutomatonJsonSchemaVersion: int = 1


class CompactLinkCsr(NamedTuple):
    """C++ `kimi_v7_tp8_loop.cpp` へ `ctypes` 直渡し可能なコンパクト CSR 遷移グラフ。

    配列形状・型・不変条件:
      - ノード番号は `node_id = layer_idx * kNumExpertsTotal + exp_id` (`0 <= node_id < 93 * 896`)。
      - `row_ptr`: `int32[93 * 896 + 1]` (C 連続、単調非減少、`row_ptr[-1] == nnz`)。
      - `dst_layer`: `uint16[nnz]` (C 連続、常に `dst_layer > src_layer` かつ `<= 92`)。
      - `dst_exp`: `uint16[nnz]` (C 連続、`0 <= dst_exp < 896`)。
      - `weight_f32`: `float32[nnz]` (C 連続、常に `> 0.0`)。
      - 各行内の辺は `(dst_layer 昇順, weight_f32 降順, dst_exp 昇順)` で完全決定論的に整列される。
    """

    row_ptr: np.ndarray
    dst_layer: np.ndarray
    dst_exp: np.ndarray
    weight_f32: np.ndarray

    @property
    def nnz(self) -> int:
        return int(self.dst_exp.size)

    @property
    def nbytes(self) -> int:
        return int(
            self.row_ptr.nbytes
            + self.dst_layer.nbytes
            + self.dst_exp.nbytes
            + self.weight_f32.nbytes
        )


def _normalize_weighted_experts(
    entries: Sequence[int] | Sequence[tuple[int, float]] | Mapping[int, float],
    *,
    top_k: int | None = None,
    l1_normalize: bool = False,
) -> list[tuple[int, float]]:
    """エキスパート集合 (ID 列 / `(id, weight)` 列 / `{id: weight}` 辞書) を検証・重複統合・決定論的整列する。

    入力:
      - `entries`: `int` 列 (均等重み 1.0 扱い)、`(exp_id, weight)` 列、または `{exp_id: weight}` 辞書。
      - `top_k`: 正の整数指定時は上位 `top_k` 件のみ残す。
      - `l1_normalize`: True のとき重み合計が 1.0 になるよう L1 正規化する。
    出力:
      - `[(exp_id, weight), ...]` (`weight` 降順、`exp_id` 昇順タイブレーク)。範囲外 ID や非正重みは除外。
    """
    merged: dict[int, float] = {}
    if isinstance(entries, Mapping):
        for raw_e, raw_w in entries.items():
            eid = int(raw_e)
            w = float(raw_w)
            if 0 <= eid < kNumExpertsTotal and math.isfinite(w) and w > 0.0:
                merged[eid] = merged.get(eid, 0.0) + w
    else:
        for item in entries:
            if isinstance(item, (tuple, list)):
                if len(item) < 2:
                    continue
                eid = int(item[0])
                w = float(item[1])
            else:
                eid = int(item)
                w = 1.0
            if 0 <= eid < kNumExpertsTotal and math.isfinite(w) and w > 0.0:
                merged[eid] = merged.get(eid, 0.0) + w

    if not merged:
        return []

    ranked = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
    if top_k is not None and top_k > 0 and len(ranked) > top_k:
        ranked = ranked[:top_k]

    if l1_normalize:
        total_w = sum(w for _, w in ranked)
        if total_w <= 0.0:
            return []
        inv_tot = 1.0 / total_w
        ranked = [(eid, w * inv_tot) for eid, w in ranked]

    return ranked


def _extract_hot_bool_mask(
    hot_masks: Mapping[int, np.ndarray] | None,
    layer_idx: int,
) -> np.ndarray | None:
    """指定層のホットエキスパート判定マスク (`bool[896]`) を安全取得する (未提供・形状不正時は None)。"""
    if hot_masks is None:
        return None
    hm = hot_masks.get(layer_idx)
    if hm is None:
        return None
    arr = np.asarray(hm, dtype=np.bool_).reshape(-1)
    if int(arr.size) != kNumExpertsTotal:
        return None
    return arr


class NeuralLinkAutomaton:
    """層間ニューラルリンク・オートマトン (`L -> L+1..L+3` スパース遷移グラフ＋92 層スプレッディング活性)。

    読む順番:
      1. `observe_layer_chain`: 実ニューラルルータ観測値から層間遷移重みを EWMA 更新する。
      2. `predict_lookahead_from_layer`: モード A (現在層 `L` から `L+1..L+3` を `< 0.1 ms` で先読み)。
      3. `predict_chain_from_seeds`: モード B (浅層シードから `L = 1 -> 92` を L1 正規化伝播で一括予測)。
      4. `export_compact_csr`: C++ ループ連携用の連続 CSR 配列を出力する。
      5. `save_json` / `load_json`: 原子ファイル保存・安全復元を行う。
    """

    def __init__(
        self,
        *,
        max_lookahead_hops: int = kMaxLookaheadHops,
        max_transitions_per_node: int = kMaxTransitionsPerNode,
        ewma_alpha: float = kDefaultEwmaAlpha,
        hop_decays: Sequence[float] = kDefaultHopDecays,
        min_predict_score: float = kDefaultMinPredictScore,
    ) -> None:
        hops = int(max_lookahead_hops)
        if hops < 1 or hops > kNumMoeLayers - 1:
            raise ValueError(f"max_lookahead_hops must be in [1, {kNumMoeLayers - 1}], got {hops}")
        max_trans = int(max_transitions_per_node)
        if max_trans < 1 or max_trans > kNumExpertsTotal:
            raise ValueError(f"max_transitions_per_node must be in [1, {kNumExpertsTotal}], got {max_trans}")
        alpha = float(ewma_alpha)
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
            raise ValueError(f"ewma_alpha must be in (0.0, 1.0], got {ewma_alpha}")
        decays = tuple(float(d) for d in hop_decays)
        if len(decays) < hops:
            raise ValueError(
                f"hop_decays length ({len(decays)}) must be >= max_lookahead_hops ({hops})"
            )
        decays = decays[:hops]
        if any((not math.isfinite(d)) or d <= 0.0 for d in decays):
            raise ValueError(f"hop_decays must contain finite positive floats, got {decays}")
        min_sc = float(min_predict_score)
        if not math.isfinite(min_sc) or min_sc < 0.0:
            raise ValueError(f"min_predict_score must be finite and >= 0.0, got {min_predict_score}")

        self.max_lookahead_hops: int = hops
        self.max_transitions_per_node: int = max_trans
        self.ewma_alpha: float = alpha
        self.hop_decays: tuple[float, ...] = decays
        self.min_predict_score: float = min_sc

        # `_edges[src_layer][src_exp][hop_idx]` -> `{dst_exp: ewma_weight}`
        # `src_layer` を配列添字 (0..92) に固定し、予測ループのハッシュ参照を最小化する。
        self._edges: list[dict[int, list[dict[int, float]]]] = [{} for _ in range(kNumLayersTotal)]
        self.total_observations: int = 0
        self.total_lookahead_predictions: int = 0
        self.total_chain_predictions: int = 0

    def clear(self) -> None:
        """全遷移辺と統計カウンタを初期状態へ戻す。"""
        self._edges = [{} for _ in range(kNumLayersTotal)]
        self.total_observations = 0
        self.total_lookahead_predictions = 0
        self.total_chain_predictions = 0

    def _get_or_create_hop_buckets(self, src_layer: int, src_exp: int) -> list[dict[int, float]]:
        layer_map = self._edges[src_layer]
        buckets = layer_map.get(src_exp)
        if buckets is None:
            buckets = [{} for _ in range(self.max_lookahead_hops)]
            layer_map[src_exp] = buckets
        return buckets

    def _prune_hop_bucket(self, dst_map: dict[int, float]) -> None:
        """1 つの `(src_layer, src_exp, hop_delta)` バケットを閾値・上限本数で決定論的に剪定する。"""
        dead = [eid for eid, w in dst_map.items() if (not math.isfinite(w)) or w < kMinRetainedEdgeWeight]
        for eid in dead:
            dst_map.pop(eid, None)
        cap = self.max_transitions_per_node
        if len(dst_map) > cap:
            top_items = sorted(dst_map.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
            dst_map.clear()
            dst_map.update(top_items)

    def observe_layer_chain(
        self,
        layer_top_masses: Mapping[int, Sequence[tuple[int, float]] | Mapping[int, float]],
        *,
        top_k_src: int = kDefaultTopKSrc,
        top_k_dst: int = kDefaultTopKDst,
    ) -> int:
        """実ニューラルルータ観測値 `layer_top_masses` から層間遷移重みをオンライン EWMA 学習する。

        入力:
          - `layer_top_masses`: `{layer_idx: [(exp_id, mass), ...]}`
            (`NeuralScoutCollector.export_layer_top_masses()` の戻り値と完全同型)。
          - `top_k_src`, `top_k_dst`: 送信元・送信先それぞれで採用する上位エキスパート数。
        状態変化:
          - 各層 `L ∈ [1..91]` の上位 `top_k_src` エキスパート `u` から
            `L + dL` (`dL = 1..max_lookahead_hops`, `<= 92`) の上位 `top_k_dst` エキスパート `v` へ
            `mass_u * mass_v * hop_decays[dL - 1]` を EWMA 更新し、`max_transitions_per_node` で剪定する。
        戻り値:
          - 更新した遷移辺数 (有効ペアが 1 件も無ければ 0)。
        """
        if not layer_top_masses:
            return 0
        k_src = max(1, int(top_k_src))
        k_dst = max(1, int(top_k_dst))

        # 層ごとに一度だけ正規化・ソートしておき、3 ホップ分の再ソートを避ける
        norm_src: dict[int, list[tuple[int, float]]] = {}
        norm_dst: dict[int, list[tuple[int, float]]] = {}
        for raw_il, raw_entries in layer_top_masses.items():
            il = int(raw_il)
            if il < kFirstMoeLayerIdx or il > kLastMoeLayerIdx:
                continue
            cleaned = _normalize_weighted_experts(raw_entries, top_k=max(k_src, k_dst), l1_normalize=False)
            if not cleaned:
                continue
            if il <= kMaxSrcMoeLayerIdx:
                norm_src[il] = cleaned[:k_src]
            norm_dst[il] = cleaned[:k_dst]

        alpha = self.ewma_alpha
        one_minus = 1.0 - alpha
        hops = self.max_lookahead_hops
        decays = self.hop_decays
        updated_edges = 0

        for src_layer in sorted(norm_src.keys()):
            src_list = norm_src[src_layer]
            for hop_idx in range(hops):
                dst_layer = src_layer + hop_idx + 1
                if dst_layer > kLastMoeLayerIdx:
                    break
                dst_list = norm_dst.get(dst_layer)
                if not dst_list:
                    continue
                hop_decay = decays[hop_idx]
                for u, mass_u in src_list:
                    buckets = self._get_or_create_hop_buckets(src_layer, u)
                    dst_map = buckets[hop_idx]
                    # 既存辺を減衰させてから今回の共起観測を加算する (EWMA)
                    if one_minus < 1.0 and dst_map:
                        for existing_v in list(dst_map.keys()):
                            dst_map[existing_v] *= one_minus
                    scaled_u = alpha * mass_u * hop_decay
                    for v, mass_v in dst_list:
                        dst_map[v] = dst_map.get(v, 0.0) + scaled_u * mass_v
                        updated_edges += 1
                    self._prune_hop_bucket(dst_map)

        if updated_edges > 0:
            self.total_observations += 1
        return updated_edges

    def predict_lookahead_from_layer(
        self,
        layer_idx: int,
        active_experts: Sequence[int] | Sequence[tuple[int, float]] | Mapping[int, float],
        hot_masks: Mapping[int, np.ndarray] | None = None,
        *,
        max_experts_per_layer: int = kDefaultMaxLookaheadExpertsPerLayer,
        min_score: float | None = None,
        return_scores: bool = False,
    ) -> dict[int, list[int]] | dict[int, list[tuple[int, float]]]:
        """モード A: 単層 `layer_idx` の活性エキスパート集合から `L+1..L+3` の未常駐連鎖先を即座に予測する。

        入力:
          - `layer_idx`: 現在の MoE 層番号 (`1..91`)。
          - `active_experts`: 活性エキスパート ID 列、`(exp_id, mass)` 列、または `{exp_id: mass}` 辞書。
          - `hot_masks`: 任意の `{dst_layer: bool[896]}`。True の常駐済み (hot) エキスパートは除外する。
          - `max_experts_per_layer`: 各先読み層あたりの最大選出件数。
          - `min_score`: 最小採用スコア (省略時は `self.min_predict_score`)。
          - `return_scores`: True のとき `[(exp_id, score), ...]` を返す。
        出力:
          - `{dst_layer: [exp_id, ...]}` (`dst_layer` 昇順、層内スコア降順・ID 昇順タイブレーク)。
        """
        src_layer = int(layer_idx)
        per_layer_cap = int(max_experts_per_layer)
        if src_layer < kFirstMoeLayerIdx or src_layer > kMaxSrcMoeLayerIdx or per_layer_cap <= 0:
            return {}

        layer_map = self._edges[src_layer]
        if not layer_map:
            return {}

        # 送信元の重み総和を 1.0 に揃えることで、ID 列入力とルータ確率入力のスコア尺度を統一する
        src_active = _normalize_weighted_experts(active_experts, l1_normalize=True)
        if not src_active:
            return {}

        hops = self.max_lookahead_hops
        scores_by_layer: dict[int, dict[int, float]] = {}
        for u, w_u in src_active:
            buckets = layer_map.get(u)
            if buckets is None:
                continue
            for hop_idx in range(hops):
                dst_layer = src_layer + hop_idx + 1
                if dst_layer > kLastMoeLayerIdx:
                    break
                dst_map = buckets[hop_idx]
                if not dst_map:
                    continue
                acc = scores_by_layer.get(dst_layer)
                if acc is None:
                    acc = {}
                    scores_by_layer[dst_layer] = acc
                for v, edge_w in dst_map.items():
                    acc[v] = acc.get(v, 0.0) + w_u * edge_w

        if not scores_by_layer:
            return {}

        eff_min = self.min_predict_score if min_score is None else float(min_score)
        result: dict[int, Any] = {}
        for dst_layer in sorted(scores_by_layer.keys()):
            hot_bool = _extract_hot_bool_mask(hot_masks, dst_layer)
            ranked = [
                (sc, eid)
                for eid, sc in scores_by_layer[dst_layer].items()
                if sc >= eff_min and (hot_bool is None or not bool(hot_bool[eid]))
            ]
            if not ranked:
                continue
            ranked.sort(key=lambda item: (-item[0], item[1]))
            top_ranked = ranked[:per_layer_cap]
            if return_scores:
                result[dst_layer] = [(eid, sc) for sc, eid in top_ranked]
            else:
                result[dst_layer] = [eid for _, eid in top_ranked]

        if result:
            self.total_lookahead_predictions += 1
        return result

    def predict_chain_from_seeds(
        self,
        seed_layer_experts: Mapping[int, Sequence[int] | Sequence[tuple[int, float]] | Mapping[int, float]],
        hot_masks: Mapping[int, np.ndarray] | None = None,
        *,
        max_experts_per_layer: int = kDefaultMaxChainExpertsPerLayer,
        max_total_experts: int = kDefaultMaxChainTotalExperts,
        min_score: float | None = None,
        spread_decay_per_hop: float = kDefaultSpreadDecayPerHop,
        top_k_propagate: int = kDefaultSpreadTopKActivePerLayer,
        include_seeds: bool = False,
        return_scores: bool = False,
    ) -> dict[int, list[int]] | dict[int, list[tuple[int, float]]]:
        """モード B: 浅層シードから `L = 1 -> 92` へスプレッディング活性伝播し深層連鎖知識を一括予測する。

        発散・サイクル・アンダーフロー防止の設計理由:
          - 辺は厳密前向き (`dst_layer > src_layer`) のみのため、1 パスの昇順走査で完結しサイクルゼロ。
          - 各層 `L` の伝播元ベクトルを上位 `top_k_propagate` 件へ絞った上で L1 正規化
            (`sum <= 1.0`, 極小ノイズ時は `kPropagationConfidenceFloor` で頭打ち) するため、
            92 層連続伝播でもエネルギー爆発も 92 乗アンダーフローも起きない。

        入力:
          - `seed_layer_experts`: `{layer_idx: [exp_id, ...]}` または `{layer_idx: [(exp_id, weight), ...]}`。
          - `hot_masks`: 任意の `{layer_idx: bool[896]}`。常駐済み (hot) エキスパートは最終出力から除外する
            (ただし連鎖の中継ノードとしての活性伝播には参加させるため、浅層が hot でも深層 cold を復元できる)。
          - `max_experts_per_layer`: 各層の最大予測件数。
          - `max_total_experts`: 全 92 層合計の最大予測件数 (`<= 0` で無制限)。
          - `include_seeds`: False (既定) のとき、入力シード自身の `(layer, exp_id)` は最終予測から除外する。
        出力:
          - `{layer_idx: [exp_id, ...]}` (または `return_scores=True` で `[(exp_id, score), ...]`)。
        """
        per_layer_cap = int(max_experts_per_layer)
        if not seed_layer_experts or per_layer_cap <= 0:
            return {}

        decay = float(spread_decay_per_hop)
        if not math.isfinite(decay) or decay <= 0.0 or decay > 1.0:
            raise ValueError(f"spread_decay_per_hop must be in (0.0, 1.0], got {spread_decay_per_hop}")
        prop_cap = max(1, int(top_k_propagate))
        eff_min = self.min_predict_score if min_score is None else float(min_score)

        # 入力シードを層ごとに正規化し、最も浅い開始層から走査を始める
        seed_by_layer: dict[int, list[tuple[int, float]]] = {}
        seed_pairs: set[tuple[int, int]] = set()
        for raw_il, raw_entries in seed_layer_experts.items():
            il = int(raw_il)
            if il < kFirstMoeLayerIdx or il > kLastMoeLayerIdx:
                continue
            cleaned = _normalize_weighted_experts(raw_entries, l1_normalize=True)
            if cleaned:
                seed_by_layer[il] = cleaned
                for eid, _ in cleaned:
                    seed_pairs.add((il, eid))

        if not seed_by_layer:
            return {}

        start_layer = min(seed_by_layer.keys())
        hops = self.max_lookahead_hops
        hop_mults = tuple(decay ** h for h in range(hops))

        # `incoming[L]` は前段層 (`L-1..L-3`) から到達した伝播スコアのみを保持
        incoming: list[dict[int, float]] = [{} for _ in range(kNumLayersTotal)]
        # 最終選抜用のスコア表 (`include_seeds=False` のとき入力シード自身を除外)
        candidate_scores: dict[int, dict[int, float]] = {}

        for il in range(start_layer, kLastMoeLayerIdx + 1):
            inc_map = incoming[il]
            seed_list = seed_by_layer.get(il)
            if not inc_map and not seed_list:
                continue

            # 伝播元として使う合成エネルギー (hot ノードやシードノードも中継役として必ず参加させる)
            combined: dict[int, float] = dict(inc_map)
            if seed_list:
                for eid, w_s in seed_list:
                    combined[eid] = combined.get(eid, 0.0) + w_s

            # 予測候補の記録
            if include_seeds:
                cand_src = combined
            else:
                cand_src = {eid: sc for eid, sc in inc_map.items() if (il, eid) not in seed_pairs}
            if cand_src:
                candidate_scores[il] = cand_src

            # 最終層 L92 からは先読み先が無いので伝播不要
            if il > kMaxSrcMoeLayerIdx:
                continue
            layer_map = self._edges[il]
            if not layer_map:
                continue

            # 上位 `prop_cap` ノードへ絞り L1 正規化 (sum <= 1.0) して厳密前向き伝播
            ranked_active = sorted(
                ((sc, eid) for eid, sc in combined.items() if sc >= kMinRetainedEdgeWeight),
                key=lambda item: (-item[0], item[1]),
            )[:prop_cap]
            if not ranked_active:
                continue

            total_e = sum(sc for sc, _ in ranked_active)
            if total_e <= 0.0:
                continue
            # 極小ノイズだけの層が L1 正規化で 1.0 へ増幅されるのを防止
            confidence_scale = 1.0 if total_e >= kPropagationConfidenceFloor else (total_e / kPropagationConfidenceFloor)
            norm_factor = confidence_scale / total_e

            for sc, u in ranked_active:
                buckets = layer_map.get(u)
                if buckets is None:
                    continue
                norm_u = sc * norm_factor
                for hop_idx in range(hops):
                    dst_layer = il + hop_idx + 1
                    if dst_layer > kLastMoeLayerIdx:
                        break
                    dst_map = buckets[hop_idx]
                    if not dst_map:
                        continue
                    dst_inc = incoming[dst_layer]
                    u_step = norm_u * hop_mults[hop_idx]
                    for v, edge_w in dst_map.items():
                        dst_inc[v] = dst_inc.get(v, 0.0) + u_step * edge_w

        if not candidate_scores:
            return {}

        # 層ごとのホット除外 + 上位 `per_layer_cap` 選抜
        global_items: list[tuple[float, int, int]] = []
        for il in sorted(candidate_scores.keys()):
            hot_bool = _extract_hot_bool_mask(hot_masks, il)
            ranked = [
                (sc, eid)
                for eid, sc in candidate_scores[il].items()
                if sc >= eff_min and (hot_bool is None or not bool(hot_bool[eid]))
            ]
            if not ranked:
                continue
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for sc, eid in ranked[:per_layer_cap]:
                global_items.append((sc, il, eid))

        if not global_items:
            return {}

        # 全層合計の上限 `max_total_experts` 適用 (`StatisticalScoutPrior` と同一タイブレーク契約)
        max_tot = int(max_total_experts)
        if max_tot > 0 and len(global_items) > max_tot:
            global_items.sort(key=lambda item: (-item[0], item[1], item[2]))
            global_items = global_items[:max_tot]

        global_items.sort(key=lambda item: (item[1], -item[0], item[2]))
        result: dict[int, Any] = {}
        for sc, il, eid in global_items:
            if return_scores:
                result.setdefault(il, []).append((eid, sc))
            else:
                result.setdefault(il, []).append(eid)

        if result:
            self.total_chain_predictions += 1
        return result

    def export_compact_csr(self) -> CompactLinkCsr:
        """C++ 93 層ループ (`libkimi_v7_tp8_loop.so`) へ `ctypes` 渡し可能な連続 CSR 配列を生成する。

        出力:
          - `CompactLinkCsr(row_ptr, dst_layer, dst_exp, weight_f32)` (タプル展開・属性参照の両対応)。
        """
        n_nodes = kNumLayersTotal * kNumExpertsTotal
        row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)

        # 第 1 パス: 行ごとの辺数を数えて `row_ptr` を確定する (ゼロ再確保)
        nnz = 0
        for src_layer in range(kFirstMoeLayerIdx, kMaxSrcMoeLayerIdx + 1):
            layer_map = self._edges[src_layer]
            if not layer_map:
                continue
            base_node = src_layer * kNumExpertsTotal
            for src_exp, buckets in layer_map.items():
                deg = 0
                for dst_map in buckets:
                    deg += len(dst_map)
                if deg > 0:
                    row_ptr[base_node + src_exp + 1] = deg
                    nnz += deg

        np.cumsum(row_ptr, out=row_ptr)
        dst_layer_arr = np.empty(nnz, dtype=np.uint16)
        dst_exp_arr = np.empty(nnz, dtype=np.uint16)
        weight_arr = np.empty(nnz, dtype=np.float32)

        # 第 2 パス: 各行を `(dst_layer 昇順, weight 降順, dst_exp 昇順)` で決定論的充填
        for src_layer in range(kFirstMoeLayerIdx, kMaxSrcMoeLayerIdx + 1):
            layer_map = self._edges[src_layer]
            if not layer_map:
                continue
            base_node = src_layer * kNumExpertsTotal
            for src_exp, buckets in layer_map.items():
                cursor = int(row_ptr[base_node + src_exp])
                for hop_idx, dst_map in enumerate(buckets):
                    if not dst_map:
                        continue
                    dl = src_layer + hop_idx + 1
                    for dst_exp, w in sorted(dst_map.items(), key=lambda kv: (-kv[1], kv[0])):
                        dst_layer_arr[cursor] = dl
                        dst_exp_arr[cursor] = dst_exp
                        weight_arr[cursor] = float(w)
                        cursor += 1

        return CompactLinkCsr(
            row_ptr=np.ascontiguousarray(row_ptr, dtype=np.int32),
            dst_layer=np.ascontiguousarray(dst_layer_arr, dtype=np.uint16),
            dst_exp=np.ascontiguousarray(dst_exp_arr, dtype=np.uint16),
            weight_f32=np.ascontiguousarray(weight_arr, dtype=np.float32),
        )

    def get_stats(self) -> dict[str, Any]:
        """現在の遷移グラフ規模・推定 CSR バイト数・予測回数テレメトリを返す。"""
        active_nodes = 0
        total_edges = 0
        max_bucket_len = 0
        for src_layer in range(kFirstMoeLayerIdx, kMaxSrcMoeLayerIdx + 1):
            layer_map = self._edges[src_layer]
            for buckets in layer_map.values():
                node_edges = 0
                for dst_map in buckets:
                    sz = len(dst_map)
                    node_edges += sz
                    if sz > max_bucket_len:
                        max_bucket_len = sz
                if node_edges > 0:
                    active_nodes += 1
                    total_edges += node_edges

        csr_row_ptr_bytes = (kNumLayersTotal * kNumExpertsTotal + 1) * 4
        csr_edge_bytes = total_edges * (2 + 2 + 4)  # uint16 dst_layer + uint16 dst_exp + float32 weight
        return {
            "active_source_nodes": active_nodes,
            "total_edges": total_edges,
            "max_bucket_transitions": max_bucket_len,
            "max_transitions_per_node": self.max_transitions_per_node,
            "max_lookahead_hops": self.max_lookahead_hops,
            "estimated_csr_bytes": csr_row_ptr_bytes + csr_edge_bytes,
            "total_observations": self.total_observations,
            "total_lookahead_predictions": self.total_lookahead_predictions,
            "total_chain_predictions": self.total_chain_predictions,
        }

    def save_json(self, path: Path | str) -> None:
        """オートマトン遷移表を原子書き込み (`tmp + os.replace`) で JSON 永続化する。"""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)

        edges_json: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        for src_layer in range(kFirstMoeLayerIdx, kMaxSrcMoeLayerIdx + 1):
            layer_map = self._edges[src_layer]
            if not layer_map:
                continue
            layer_out: dict[str, dict[str, dict[str, float]]] = {}
            for src_exp in sorted(layer_map.keys()):
                buckets = layer_map[src_exp]
                hops_out: dict[str, dict[str, float]] = {}
                for hop_idx, dst_map in enumerate(buckets):
                    if not dst_map:
                        continue
                    sorted_dst = sorted(dst_map.items(), key=lambda kv: (-kv[1], kv[0]))
                    hops_out[str(hop_idx + 1)] = {str(v): round(float(w), 6) for v, w in sorted_dst}
                if hops_out:
                    layer_out[str(src_exp)] = hops_out
            if layer_out:
                edges_json[str(src_layer)] = layer_out

        payload = {
            "version": kAutomatonJsonSchemaVersion,
            "num_layers": kNumLayersTotal,
            "num_experts": kNumExpertsTotal,
            "max_lookahead_hops": self.max_lookahead_hops,
            "max_transitions_per_node": self.max_transitions_per_node,
            "ewma_alpha": self.ewma_alpha,
            "hop_decays": list(self.hop_decays),
            "min_predict_score": self.min_predict_score,
            "total_observations": self.total_observations,
            "edges": edges_json,
        }
        tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, target)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise

    @classmethod
    def load_json(cls, path: Path | str) -> "NeuralLinkAutomaton":
        """保存済み JSON からオートマトンを安全復元する (未存在・破損・スキーマ不整合時は空インスタンス返却)。"""
        inst = cls()
        target = Path(path).expanduser()
        if not target.is_file():
            return inst
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return inst
            if int(raw.get("version", -1)) != kAutomatonJsonSchemaVersion:
                return inst
            if int(raw.get("num_layers", kNumLayersTotal)) != kNumLayersTotal:
                return inst
            if int(raw.get("num_experts", kNumExpertsTotal)) != kNumExpertsTotal:
                return inst

            hops = int(raw.get("max_lookahead_hops", kMaxLookaheadHops))
            raw_decays = raw.get("hop_decays", list(kDefaultHopDecays[:hops]))
            if not isinstance(raw_decays, list) or len(raw_decays) < hops:
                return inst

            inst = cls(
                max_lookahead_hops=hops,
                max_transitions_per_node=int(raw.get("max_transitions_per_node", kMaxTransitionsPerNode)),
                ewma_alpha=float(raw.get("ewma_alpha", kDefaultEwmaAlpha)),
                hop_decays=[float(d) for d in raw_decays[:hops]],
                min_predict_score=float(raw.get("min_predict_score", kDefaultMinPredictScore)),
            )
            edges_obj = raw.get("edges", {})
            if isinstance(edges_obj, dict):
                for sl_s, layer_obj in edges_obj.items():
                    sl = int(sl_s)
                    if sl < kFirstMoeLayerIdx or sl > kMaxSrcMoeLayerIdx or not isinstance(layer_obj, dict):
                        continue
                    for u_s, hops_obj in layer_obj.items():
                        u = int(u_s)
                        if u < 0 or u >= kNumExpertsTotal or not isinstance(hops_obj, dict):
                            continue
                        buckets = [{} for _ in range(inst.max_lookahead_hops)]
                        has_any = False
                        for hop_s, dst_obj in hops_obj.items():
                            hop_delta = int(hop_s)
                            if (
                                hop_delta < 1
                                or hop_delta > inst.max_lookahead_hops
                                or sl + hop_delta > kLastMoeLayerIdx
                                or not isinstance(dst_obj, dict)
                            ):
                                continue
                            dst_map = buckets[hop_delta - 1]
                            for v_s, w_raw in dst_obj.items():
                                v = int(v_s)
                                w = float(w_raw)
                                if 0 <= v < kNumExpertsTotal and math.isfinite(w) and w >= kMinRetainedEdgeWeight:
                                    dst_map[v] = w
                            inst._prune_hop_bucket(dst_map)
                            if dst_map:
                                has_any = True
                        if has_any:
                            inst._edges[sl][u] = buckets
            inst.total_observations = max(0, int(raw.get("total_observations", 0)))
        except (OSError, ValueError, TypeError):
            return cls()
        return inst
