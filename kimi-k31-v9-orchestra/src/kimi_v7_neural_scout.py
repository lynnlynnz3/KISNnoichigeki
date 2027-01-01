#!/usr/bin/env python3
"""KISNnoichigeki V7 — Neural Scout Preload (Neuron-Predicted Knowledge Preloading).

責務 (Responsibility):
  - 統計や頻度当てずっぽうではなく、Kimi-K3.1-Pro (2.78T) 本体の 93 層 Spine + VRAM 常駐 MoE による
    高速 0-SSD 順伝播 (Phase 1: Neural Scout Pass, ~0.35s) から各 MoE 層 (L01..L92) の
    「無バイアス実ニューラルルータ確率 `r_probs` + `r_bias`」を直接観測し、
    プロンプト理解に本当に必要な未常駐 (cold) 知識エキスパートだけを精選する。
  - 選出済み知識エキスパートを 10-GPU 並列バーストプリロード (Phase 2, `m_active=0`, ~0.5-1.0s) で
    VRAM SQ2 LRU プールへ一括展開し、KV/KDA 状態を厳密巻き戻し (W-TinyLFU 減衰なし) したうえで
    本プリフィル (Phase 3, 0-Cold / 0 ms SSD) を実行する。
  - 既に VRAM 常駐エキスパートがプロンプトの無バイアスルータ質量の `skip_if_hot_coverage_pct`
    (既定 96.0%) 以上をカバーしている場合は Phase 2 と Phase 3 を短絡し、Phase 1 の
    KDA/DSA/DSpark プリフィル結果をそのまま再利用する (無駄計算 0)。
  - オプションの Phase 4 (`DecodeNeuralDriftTracker`) により、0-Cold デコード中に複数ラウンド連続で
    高マージン要求された未常駐知識エキスパートを非ブロッキング記録し、ターン末で補完ロードできる。

ここでは扱わないこと (Out of Scope):
  - CUDA カーネル実行 (`kimi_v7_moe_runtime.cu` / `kimi_v7_v100_spine_tp8.cu` が担当)。
  - HTTP サーバ・OpenAI プロトコル (`kimi_nozo_server.py` が担当)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any

import numpy as np

from kimi_v7_inference_proto import (
    kLatentDim,
    kNumExpertsTotal,
    kNumLayersTotal,
)

# ---- Neural Scout 定数（単位付き） ----
kDefaultScoutMaxExpertsPerLayer = 5        # 1 層あたりの最大プリロードエキスパート数 [experts/layer]
kDefaultScoutMinScoreMargin = 0.15         # 常駐上位 k 番目スコアに対する最小優位マージン [sel_std 倍数]
kDefaultScoutMinNeuralMass = 0.05          # プロンプト全体での最小累積無バイアスルータ質量 [probability mass]
kDefaultScoutPasses = 1                    # Neural Scout 反復パス数 [passes]
kDefaultScoutMaxTotalExperts = 450         # 全 92 層合計の最大プリロード上限 [experts] (~0.8s バースト; <=0 で無制限)
kDefaultScoutSkipHotCoveragePct = 96.0     # Phase 2/3 短絡を行う常駐ルータ質量カバー率閾値 [%]
kScoutPreloadChunkTokens = 16              # 並列バーストプリロード 1 呼出あたりの最大疑似トークン数 [tokens]
kScoutPreloadExpertsPerToken = 8           # 並列バーストプリロード 1 疑似トークンあたりのエキスパート数 [experts]
kScoutDefaultPrefillChunkTokens = 32       # プリフィル 1 チャンクあたりの最大トークン数 [tokens] (kMaxRuntimeTokens=16 一致で C++ 高速経路維持)
kScoutMaxExactRollbackTokens = 16          # KDA ハードウェアスナップショット単一ステップ厳密巻戻し上限 [tokens]
kScoutStdEpsilon = 1e-6                    # ゼロ割防止用の標準偏差下限 [score]
kScoutProbDenomEpsilon = 1e-20             # ルータ重み正規化のゼロ割防止下限 [prob]
kDefaultDriftMinScoreMargin = 0.25         # Phase 4 デコード時ドリフト検知の最小マージン [sel_std 倍数]
kDefaultDriftMinNeuralMass = 0.10          # Phase 4 デコード時ドリフト検知の最小累積質量 [probability mass]
kDefaultDriftMinRounds = 2                 # Phase 4 デコード時ドリフト検知の最小連続・累積ラウンド数 [rounds]
kDefaultDriftMaxExpertsPerLayer = 4        # Phase 4 ターン末補完の 1 層あたり上限 [experts/layer]
kDefaultDriftMaxTotalExperts = 128         # Phase 4 ターン末補完の全層合計上限 [experts]

# ---- Phase 0 ハイブリッド統計事前分布 (Token -> Expert 共起プライア) 定数（単位付き） ----
kStatPriorSchemaVersion = 1
kStatPriorMaxTrackedTokens = 4096          # 記憶する上限トークン種数 [tokens] (省メモリ < 5 MiB)
kStatPriorMaxExpertsPerTokenLayer = 6      # 1 (token, layer) あたりの上位保持エキスパート数 [experts]
kStatPriorEwmaAlpha = 0.35                 # 統計スコア EWMA 更新係数 [unitless]
kStatPriorMinPredictScore = 0.15           # Phase 0 統計先読みを実行する最小合算スコア [score]
kStatPriorMinContentTokenId = 20           # 制御・空白系低 ID トークンの除外下限 [token_id]
kStatPriorSpecialTokenStartId = 163584     # Kimi 特殊タグ開始 ID (テンプレート記号を学習除外) [token_id]


@dataclass(frozen=True)
class NeuralScoutConfig:
    """Neural Scout Preload の動作設定（すべてオプトイン・単位明示）。"""

    enabled: bool = False
    max_experts_per_layer: int = kDefaultScoutMaxExpertsPerLayer
    min_score_margin: float = kDefaultScoutMinScoreMargin
    min_neural_mass: float = kDefaultScoutMinNeuralMass
    passes: int = kDefaultScoutPasses
    max_total_experts: int = kDefaultScoutMaxTotalExperts
    skip_if_hot_coverage_pct: float = kDefaultScoutSkipHotCoveragePct

    def validate(self) -> None:
        if int(self.max_experts_per_layer) < 0:
            raise ValueError(f"max_experts_per_layer must be >= 0, got {self.max_experts_per_layer}")
        if float(self.min_score_margin) < 0.0:
            raise ValueError(f"min_score_margin must be >= 0.0, got {self.min_score_margin}")
        if float(self.min_neural_mass) < 0.0:
            raise ValueError(f"min_neural_mass must be >= 0.0, got {self.min_neural_mass}")
        if int(self.passes) < 1:
            raise ValueError(f"passes must be >= 1, got {self.passes}")
        if not (0.0 <= float(self.skip_if_hot_coverage_pct) <= 100.0):
            raise ValueError(
                f"skip_if_hot_coverage_pct must be in [0.0, 100.0], got {self.skip_if_hot_coverage_pct}"
            )


@dataclass(frozen=True)
class NeuralScoutCandidate:
    """単一 MoE 層内でニューラルルータが要求した未常駐知識エキスパート候補。"""

    exp_id: int
    neural_mass: float
    token_hits: int
    max_margin: float


@dataclass
class NeuralScoutReport:
    """1 回の `run_neural_scout_and_preload` 実行結果テレメトリ。"""

    scout_ms: float
    preload_ms: float
    prefill_ms: float
    predicted_experts: int
    preloaded_experts: int
    hot_coverage_before_pct: float
    hot_coverage_after_pct: float | None
    passes_executed: int
    per_layer_counts: dict[int, int] = field(default_factory=dict)
    skipped_already_hot: bool = False
    reused_scout_prefill: bool = False
    rollback_mode: str = "reuse_scout"
    stat_preloaded_experts: int = 0
    stat_preload_ms: float = 0.0
    bg_dram_enqueued: int = 0
    bg_dram_loaded: int = 0
    bg_dram_flush_wait_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scout_ms": round(float(self.scout_ms), 2),
            "preload_ms": round(float(self.preload_ms), 2),
            "prefill_ms": round(float(self.prefill_ms), 2),
            "predicted_experts": int(self.predicted_experts),
            "preloaded_experts": int(self.preloaded_experts),
            "hot_coverage_before_pct": round(float(self.hot_coverage_before_pct), 2),
            "hot_coverage_after_pct": (
                round(float(self.hot_coverage_after_pct), 2)
                if self.hot_coverage_after_pct is not None
                else None
            ),
            "passes_executed": int(self.passes_executed),
            "layers_with_preloads": len(self.per_layer_counts),
            "per_layer_counts": {int(k): int(v) for k, v in sorted(self.per_layer_counts.items())},
            "skipped_already_hot": bool(self.skipped_already_hot),
            "reused_scout_prefill": bool(self.reused_scout_prefill),
            "rollback_mode": str(self.rollback_mode),
            "stat_preloaded_experts": int(self.stat_preloaded_experts),
            "stat_preload_ms": round(float(self.stat_preload_ms), 2),
            "bg_dram_enqueued": int(self.bg_dram_enqueued),
            "bg_dram_loaded": int(self.bg_dram_loaded),
            "bg_dram_flush_wait_ms": round(float(self.bg_dram_flush_wait_ms), 2),
        }


def score_layer_cold_candidates(
    r_probs: np.ndarray,
    r_bias: np.ndarray,
    hot_mask: np.ndarray | None,
    k_active: int,
    min_score_margin: float = kDefaultScoutMinScoreMargin,
    min_neural_mass: float = kDefaultScoutMinNeuralMass,
    out_all_top_mass: dict[int, float] | None = None,
) -> tuple[list[NeuralScoutCandidate], float, float, float]:
    """1 層分の無バイアスルータ確率から、未常駐 (cold) 知識エキスパートの重要度をベクトル化算出する。

    数学仕様 (Vectorized NumPy, < 0.15 ms/layer):
      1. 無バイアス選択スコア `sel = r_probs + r_bias[None, :]` (キャッシュバイアス一切なし) から
         各トークンの真の Top-K (`k_use = min(k_active, E)`) を取得し、対応 `r_probs` を
         トークン毎に合計 1.0 へ正規化した `norm_w` を算出する。
      2. `hot_coverage_pct = 100 * sum(norm_w[top_is_hot]) / sum(norm_w)` を算出する。
      3. 各トークン `t` で、未常駐エキスパート `e` が真の Top-K に入り、かつ
         `(sel[t, e] - hot_kth[t]) / max(std(sel[t]), 1e-6) >= min_score_margin` を満たす場合のみ、
         `neural_mass[e] += norm_w[t, e]` および `token_hits[e] += 1` を加算する。
         (`hot_count < k_use` のコールドスタート時は常駐だけで Top-K を満たせないため、
          全未常駐 Top-K を適格として扱い `np.partition` 境界外エラーを回避する。)
      4. `neural_mass >= min_neural_mass` を満たす候補を
         `(-neural_mass, -token_hits, -max_margin, exp_id)` の決定論的降順で返す。

    戻り値: `(ranked_candidates, hot_coverage_pct, hot_mass, total_mass)`
    """
    probs = np.asarray(r_probs, dtype=np.float32)
    bias = np.asarray(r_bias, dtype=np.float32)
    if probs.ndim != 2:
        raise ValueError(f"r_probs must be 2D [T, E], got shape={probs.shape}")
    n_tok, n_exp = int(probs.shape[0]), int(probs.shape[1])
    if bias.ndim != 1 or int(bias.shape[0]) != n_exp:
        raise ValueError(f"r_bias must be 1D [{n_exp}], got shape={bias.shape}")
    if n_tok == 0 or n_exp == 0:
        return [], 100.0, 0.0, 0.0

    k_use = max(1, min(int(k_active), n_exp))
    sel = probs + bias[None, :]

    # 無バイアス Top-K 抽出 + トークン毎正規化ルータ質量 (`sum_k norm_w[t, k] == 1.0`)
    if k_use < n_exp:
        top_idx = np.argpartition(sel, -k_use, axis=-1)[:, -k_use:]
    else:
        top_idx = np.broadcast_to(np.arange(n_exp, dtype=np.intp)[None, :], (n_tok, n_exp))
    top_probs = np.take_along_axis(probs, top_idx, axis=-1)
    denom = np.maximum(np.sum(top_probs, axis=-1, keepdims=True), np.float32(kScoutProbDenomEpsilon))
    norm_w = top_probs / denom

    if out_all_top_mass is not None:
        all_mass = np.bincount(
            top_idx.reshape(-1).astype(np.int64, copy=False),
            weights=norm_w.reshape(-1).astype(np.float64, copy=False),
            minlength=n_exp,
        )
        for e in np.flatnonzero(all_mass > 0.0).tolist():
            ei = int(e)
            out_all_top_mass[ei] = out_all_top_mass.get(ei, 0.0) + float(all_mass[ei])

    if hot_mask is not None and int(hot_mask.size) == n_exp:
        hot_bool = np.asarray(hot_mask, dtype=np.bool_).reshape(n_exp)
    else:
        hot_bool = np.zeros(n_exp, dtype=np.bool_)
    hot_count = int(np.count_nonzero(hot_bool))

    top_is_hot = hot_bool[top_idx]
    hot_mass = float(np.sum(norm_w[top_is_hot], dtype=np.float64))
    total_mass = float(np.sum(norm_w, dtype=np.float64))
    hot_coverage_pct = 100.0 * hot_mass / max(total_mass, 1e-12)

    top_is_cold = ~top_is_hot
    if not bool(np.any(top_is_cold)):
        return [], hot_coverage_pct, hot_mass, total_mass

    top_sel = np.take_along_axis(sel, top_idx, axis=-1)
    sel_std = np.maximum(np.std(sel, axis=-1, keepdims=True), np.float32(kScoutStdEpsilon))

    if hot_count >= k_use:
        hot_scores = sel[:, hot_bool]
        kth_pos = hot_count - k_use
        hot_kth = np.partition(hot_scores, kth_pos, axis=-1)[:, kth_pos : kth_pos + 1]
        margin = (top_sel - hot_kth) / sel_std
        passes_margin = top_is_cold & (margin >= np.float32(min_score_margin))
    else:
        # コールドスタート等で常駐数が `k_use` 未満: 全未常駐 Top-K が真に必要 (飢餓防止)
        if hot_count > 0:
            hot_ref = np.min(sel[:, hot_bool], axis=-1, keepdims=True)
        else:
            hot_ref = np.mean(sel, axis=-1, keepdims=True)
        margin = (top_sel - hot_ref) / sel_std
        passes_margin = top_is_cold

    if not bool(np.any(passes_margin)):
        return [], hot_coverage_pct, hot_mass, total_mass

    q_exp = top_idx[passes_margin].astype(np.int64, copy=False)
    q_mass = norm_w[passes_margin].astype(np.float64, copy=False)
    q_margin = margin[passes_margin].astype(np.float32, copy=False)

    mass_by_exp = np.bincount(q_exp, weights=q_mass, minlength=n_exp)
    hits_by_exp = np.bincount(q_exp, minlength=n_exp)
    max_margin_by_exp = np.full(n_exp, -np.inf, dtype=np.float32)
    np.maximum.at(max_margin_by_exp, q_exp, q_margin)

    min_mass_f = float(min_neural_mass)
    cand_ids = np.flatnonzero((hits_by_exp > 0) & (mass_by_exp >= min_mass_f))
    if cand_ids.size == 0:
        return [], hot_coverage_pct, hot_mass, total_mass

    candidates = [
        NeuralScoutCandidate(
            exp_id=int(e),
            neural_mass=float(mass_by_exp[e]),
            token_hits=int(hits_by_exp[e]),
            max_margin=float(max_margin_by_exp[e]),
        )
        for e in cand_ids.tolist()
    ]
    candidates.sort(key=lambda c: (-c.neural_mass, -c.token_hits, -c.max_margin, c.exp_id))
    return candidates, hot_coverage_pct, hot_mass, total_mass


class NeuralScoutCollector:
    """複数チャンクにわたる 92 MoE 層の無バイアスルータ観測値を集約し、プリロード計画を生成する軽量コレクタ。

    `KimiV7FastRunner.forward_step(..., neural_scout_collector=collector)` から各 MoE 層で
    `observe_layer(...)` が呼ばれる。チャンク単位で `min_neural_mass` を切らずに全トークン分を合算し、
    `select_preload_plan(config)` で一括フィルタ・ランキングする。
    """

    def __init__(self, min_score_margin: float = kDefaultScoutMinScoreMargin) -> None:
        self.min_score_margin = float(min_score_margin)
        self._layer_mass: dict[int, dict[int, float]] = {}
        self._layer_hits: dict[int, dict[int, int]] = {}
        self._layer_max_margin: dict[int, dict[int, float]] = {}
        self._layer_all_top_mass: dict[int, dict[int, float]] = {}
        self._total_hot_mass: float = 0.0
        self._total_mass: float = 0.0
        self._observed_calls: int = 0

    def observe_layer(
        self,
        layer_idx: int,
        r_probs: np.ndarray,
        r_bias: np.ndarray,
        hot_mask: np.ndarray | None,
        k_active: int,
    ) -> None:
        """1 層・1 チャンク分の無バイアスルータ出力を観測・累積する (`r_probs` は読み取り専用)。"""
        il = int(layer_idx)
        all_map = self._layer_all_top_mass.setdefault(il, {})
        cands, _, hot_mass, total_mass = score_layer_cold_candidates(
            r_probs=r_probs,
            r_bias=r_bias,
            hot_mask=hot_mask,
            k_active=k_active,
            min_score_margin=self.min_score_margin,
            min_neural_mass=0.0,
            out_all_top_mass=all_map,
        )
        self._total_hot_mass += hot_mass
        self._total_mass += total_mass
        self._observed_calls += 1

        if not cands:
            return
        mass_map = self._layer_mass.setdefault(il, {})
        hits_map = self._layer_hits.setdefault(il, {})
        margin_map = self._layer_max_margin.setdefault(il, {})
        for c in cands:
            e = c.exp_id
            mass_map[e] = mass_map.get(e, 0.0) + c.neural_mass
            hits_map[e] = hits_map.get(e, 0) + c.token_hits
            prev_m = margin_map.get(e)
            if prev_m is None or c.max_margin > prev_m:
                margin_map[e] = c.max_margin

    def export_layer_top_masses(
        self,
        max_per_layer: int = kStatPriorMaxExpertsPerTokenLayer,
    ) -> dict[int, list[tuple[int, float]]]:
        """統計プライア学習向けに各層の上位 `(exp_id, neural_mass)` を降順出力する。"""
        out: dict[int, list[tuple[int, float]]] = {}
        cap = max(1, int(max_per_layer))
        for il, m_map in self._layer_all_top_mass.items():
            ranked = sorted(m_map.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
            if ranked:
                out[int(il)] = [(int(e), float(m)) for e, m in ranked]
        return out

    @property
    def hot_coverage_pct(self) -> float:
        """全観測層・全観測トークン合算の常駐エキスパート無バイアスルータ質量カバー率 [%]。"""
        if self._total_mass <= 0.0:
            return 100.0
        return 100.0 * self._total_hot_mass / self._total_mass

    @property
    def observed_calls(self) -> int:
        return int(self._observed_calls)

    def select_preload_plan(
        self,
        config: NeuralScoutConfig,
        *,
        max_total_override: int | None = None,
    ) -> tuple[dict[int, list[int]], float, int]:
        """累積観測値から `{layer_idx: [exp_id, ...]}` プリロード計画を決定論的に選出する。

        手順:
          1. 各層 `il` で `neural_mass >= config.min_neural_mass` を満たす候補を降順ソートし、
             最大 `config.max_experts_per_layer` 件へ絞る。
          2. 全層合計が `max_total` (`> 0`) を超える場合、層横断で
             `(-neural_mass, -token_hits, -max_margin, layer_idx, exp_id)` 降順に上位 `max_total` 件のみ残す。
        戻り値: `(layer_to_experts, hot_coverage_pct, total_selected_count)`
        """
        config.validate()
        hot_cov = self.hot_coverage_pct
        per_layer_cap = int(config.max_experts_per_layer)
        if per_layer_cap <= 0:
            return {}, hot_cov, 0

        min_mass = float(config.min_neural_mass)
        global_items: list[tuple[float, int, float, int, int]] = []
        for il in sorted(self._layer_mass.keys()):
            mass_map = self._layer_mass[il]
            hits_map = self._layer_hits[il]
            margin_map = self._layer_max_margin[il]
            layer_cands = [
                NeuralScoutCandidate(
                    exp_id=int(e),
                    neural_mass=float(m),
                    token_hits=int(hits_map[e]),
                    max_margin=float(margin_map[e]),
                )
                for e, m in mass_map.items()
                if m >= min_mass
            ]
            if not layer_cands:
                continue
            layer_cands.sort(key=lambda c: (-c.neural_mass, -c.token_hits, -c.max_margin, c.exp_id))
            for c in layer_cands[:per_layer_cap]:
                global_items.append((c.neural_mass, c.token_hits, c.max_margin, il, c.exp_id))

        if not global_items:
            return {}, hot_cov, 0

        max_total = int(config.max_total_experts if max_total_override is None else max_total_override)
        if max_total > 0 and len(global_items) > max_total:
            global_items.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4]))
            global_items = global_items[:max_total]

        plan: dict[int, list[int]] = {}
        # 各層内でも重要度降順を維持して格納する
        global_items.sort(key=lambda item: (item[3], -item[0], -item[1], -item[2], item[4]))
        for _, _, _, il, exp_id in global_items:
            plan.setdefault(il, []).append(exp_id)

        total_selected = sum(len(v) for v in plan.values())
        return plan, hot_cov, total_selected


def burst_preload_experts(
    runner: Any,
    layer_to_experts: dict[int, list[int]],
    *,
    skip_already_hot: bool = True,
) -> tuple[int, float]:
    """選出済み `(layer_idx, exp_id)` 集合を並列バーストロードする。

    高速優先経路 (Wave V7-C `has_preload_hot_abi == True`):
      - `runner.moe.preload_hot_experts(sq2_path, layer_idx, exps)` を呼び出し、
        ダミー GPU カーネル計算を一切走らせずに DRAM ステージングバッファ / RoCEv2 RDMA / NVMe から
        Protected Hot Zone へ確実昇格（`scratch_tail` 逃がしゼロ）で一括常駐させる。
    互換フォールバック経路 (旧 `.so` / モック):
      - 従来どおり `T <= 16, K = 8` パッキングで `runner.moe.forward_layer(..., m_active=0)` を呼ぶ。

    戻り値: `(loaded_experts_count, elapsed_seconds)`
    """
    if not layer_to_experts:
        return 0, 0.0

    t0 = time.monotonic()
    use_forced_hot_abi = bool(getattr(runner.moe, "has_preload_hot_abi", False)) and hasattr(
        runner.moe, "preload_hot_experts"
    )
    x_buf = None if use_forced_hot_abi else np.zeros((kScoutPreloadChunkTokens, kLatentDim), dtype=np.float32)
    w_buf = (
        None
        if use_forced_hot_abi
        else np.full(
            (kScoutPreloadChunkTokens, kScoutPreloadExpertsPerToken),
            1.0 / float(kScoutPreloadExpertsPerToken),
            dtype=np.float32,
        )
    )
    max_per_call = kScoutPreloadChunkTokens * kScoutPreloadExpertsPerToken
    has_hot_fn = hasattr(runner.moe, "get_layer_hot_bitmap")
    evict_pc = bool(getattr(runner, "moe_evict_pagecache", False)) and hasattr(runner.moe, "evict_layer_pagecache")
    moe_dir = Path(runner.moe_dir)
    loaded_total = 0

    # Step 1: Filter already-hot experts across all scheduled layers in priority order (L1..L92)
    filtered_plan: list[tuple[int, Path, list[int]]] = []
    for il in sorted(layer_to_experts.keys()):
        if il < 1 or il >= kNumLayersTotal:
            continue
        raw_ids = layer_to_experts[il]
        if not raw_ids:
            continue
        hot_mask = runner.moe.get_layer_hot_bitmap(il) if (skip_already_hot and has_hot_fn) else None
        hot_bool = (
            np.asarray(hot_mask, dtype=np.bool_).reshape(-1)
            if (hot_mask is not None and int(hot_mask.size) == kNumExpertsTotal)
            else None
        )
        seen: set[int] = set()
        exps: list[int] = []
        for raw_e in raw_ids:
            eid = int(raw_e)
            if 0 <= eid < kNumExpertsTotal and eid not in seen:
                if hot_bool is not None and bool(hot_bool[eid]):
                    continue
                seen.add(eid)
                exps.append(eid)
        if exps:
            filtered_plan.append((il, moe_dir / f"layer_{il:02d}_h64sq2.bin", exps))

    if not filtered_plan:
        return 0, time.monotonic() - t0

    # Step 2 (Dynamic Automaton Cross-Layer 16-Thread Parallel NVMe Burst -> Host DRAM):
    # Single-layer pread with 2-4 experts hits ~0.49 GiB/s (QD=1), whereas 16 concurrent
    # single-expert warm_dram_sq2_layer workers across all 92 layers saturate NVMe RAID0
    # at ~5.45 GiB/s (11.2x faster!) with zero OpenMP nested-spin contention (n_miss=1).
    parallel_burst = os.environ.get("KIMI_V7_SCOUT_PARALLEL_BURST", "1") != "0"
    burst_workers = max(1, min(32, int(os.environ.get("KIMI_V7_SCOUT_BURST_WORKERS", "16"))))
    can_warm_dram = (
        parallel_burst
        and use_forced_hot_abi
        and bool(getattr(runner.moe, "has_warm_dram_abi", False))
        and hasattr(runner.moe, "warm_dram_sq2_layer")
    )
    if can_warm_dram:
        flat_jobs: list[tuple[Path, int, int]] = []
        for il, sq2_path, exps in filtered_plan:
            for eid in exps:
                flat_jobs.append((sq2_path, il, eid))
        if len(flat_jobs) >= 2:
            def _warm_one(job: tuple[Path, int, int]) -> None:
                p_sq2, l_idx, e_id = job
                runner.moe.warm_dram_sq2_layer(p_sq2, l_idx, [e_id])

            n_w = min(burst_workers, len(flat_jobs))
            with ThreadPoolExecutor(max_workers=n_w) as pool:
                list(pool.map(_warm_one, flat_jobs))

    # Step 3: Promote all staged experts from Host DRAM -> 8x V100 VRAM Protected Hot Zone
    # (100% DRAM HIT -> pure PCIe DMA, zero SSD stall!)
    for il, sq2_path, exps in filtered_plan:
        if use_forced_hot_abi:
            res = runner.moe.preload_hot_experts(sq2_path, il, exps)
            if isinstance(res, dict) and "loaded" in res:
                loaded_total += int(res["loaded"])
            elif isinstance(res, dict) and "loaded_count" in res:
                loaded_total += int(res["loaded_count"])
            else:
                loaded_total += len(exps)
        else:
            assert x_buf is not None and w_buf is not None
            fine_path = moe_dir / f"layer_{il:02d}_h64sq4_fine.bin"
            for off in range(0, len(exps), max_per_call):
                chunk = exps[off : off + max_per_call]
                t_len = (len(chunk) + kScoutPreloadExpertsPerToken - 1) // kScoutPreloadExpertsPerToken
                pad_len = t_len * kScoutPreloadExpertsPerToken
                padded = chunk + [chunk[-1]] * (pad_len - len(chunk))
                exp_ids = np.asarray(padded, dtype=np.int32).reshape(t_len, kScoutPreloadExpertsPerToken)
                runner.moe.forward_layer(sq2_path, fine_path, x_buf[:t_len], exp_ids, w_buf[:t_len], 0)
            loaded_total += len(exps)
        if evict_pc:
            runner.moe.evict_layer_pagecache(il)

    return loaded_total, time.monotonic() - t0


class StatisticalScoutPrior:
    """Phase 0 ハイブリッド統計プライア: プロンプト内容トークンと MoE エキスパートの共起統計を学習・先読みする。

    責務:
      - 過去の Neural Scout 観測（実ニューラルルータ質量）から `content_token_id -> {layer_idx: {exp_id: ewma}}`
        を軽量学習し、同じ話題・関連話題の再訪時に **Phase 1 開始前の `< 0.5 ms`** で必要コールドエキスパートを予測する。
      - Kimi 特殊タグ (`>= 163584`) や低 ID 制御記号 (`< 20`) は学習対象から自動除外し、
        専門語・固有表現トークンのみが知識エキスパートと結び付くようにする。
      - JSON へ原子保存・復元できるため、サーバ再起動後も知識共起マップが引き継がれる。
    """

    def __init__(
        self,
        *,
        max_tracked_tokens: int = kStatPriorMaxTrackedTokens,
        max_experts_per_token_layer: int = kStatPriorMaxExpertsPerTokenLayer,
        ewma_alpha: float = kStatPriorEwmaAlpha,
        min_predict_score: float = kStatPriorMinPredictScore,
    ) -> None:
        self.max_tracked_tokens = max(16, int(max_tracked_tokens))
        self.max_experts_per_token_layer = max(1, int(max_experts_per_token_layer))
        self.ewma_alpha = min(1.0, max(0.05, float(ewma_alpha)))
        self.min_predict_score = max(0.0, float(min_predict_score))
        # {token_id: {layer_idx: {exp_id: ewma_score}}}
        self._table: dict[int, dict[int, dict[int, float]]] = {}
        self._touch_seq: dict[int, int] = {}
        self._seq: int = 0
        self.total_updates: int = 0
        self.total_predictions: int = 0

    @staticmethod
    def _extract_content_tokens(token_ids: list[int]) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if tid < kStatPriorMinContentTokenId or tid >= kStatPriorSpecialTokenStartId:
                continue
            if tid not in seen:
                seen.add(tid)
                out.append(tid)
        return out

    @property
    def tracked_token_count(self) -> int:
        return len(self._table)

    def _evict_if_over_capacity(self) -> None:
        while len(self._table) > self.max_tracked_tokens:
            oldest_tid = min(self._touch_seq.items(), key=lambda kv: kv[1])[0]
            self._table.pop(oldest_tid, None)
            self._touch_seq.pop(oldest_tid, None)

    def record_observation(
        self,
        token_ids: list[int],
        layer_top_masses: dict[int, list[tuple[int, float]]],
    ) -> int:
        """実ニューラルルータ観測値 `layer_top_masses` をプロンプト内容トークンへ EWMA 学習する。"""
        content_toks = self._extract_content_tokens(token_ids)
        if not content_toks or not layer_top_masses:
            return 0

        alpha = self.ewma_alpha
        one_minus = 1.0 - alpha
        cap_k = self.max_experts_per_token_layer
        # 複数トークンで等配分した寄与質量を記録 (長文プロンプトによる過大加算を防止)
        inv_tok = 1.0 / float(max(1, len(content_toks)))

        for tid in content_toks:
            self._seq += 1
            self._touch_seq[tid] = self._seq
            per_layer = self._table.setdefault(tid, {})
            for il, pairs in layer_top_masses.items():
                if il < 1 or il >= kNumLayersTotal or not pairs:
                    continue
                exp_map = per_layer.setdefault(int(il), {})
                # 既存エントリを緩やかに減衰させつつ観測エキスパートを EWMA 更新
                for existing_e in list(exp_map.keys()):
                    exp_map[existing_e] *= one_minus
                for exp_id, mass in pairs[:cap_k]:
                    eid = int(exp_id)
                    if 0 <= eid < kNumExpertsTotal:
                        obs_val = float(mass) * inv_tok
                        exp_map[eid] = exp_map.get(eid, 0.0) + alpha * obs_val
                if len(exp_map) > cap_k:
                    top_items = sorted(exp_map.items(), key=lambda kv: (-kv[1], kv[0]))[:cap_k]
                    per_layer[int(il)] = {e: s for e, s in top_items if s > 1e-6}

        self._evict_if_over_capacity()
        self.total_updates += 1
        return len(content_toks)

    def predict_cold_experts(
        self,
        token_ids: list[int],
        *,
        runner: Any | None = None,
        hot_masks: dict[int, np.ndarray] | None = None,
        max_experts_per_layer: int = kDefaultScoutMaxExpertsPerLayer,
        max_total_experts: int = kDefaultScoutMaxTotalExperts,
    ) -> dict[int, list[int]]:
        """内容トークンの共起統計から、現在未常駐 (cold) の有力知識エキスパートを `< 0.5 ms` で選出する。"""
        content_toks = self._extract_content_tokens(token_ids)
        if not content_toks or int(max_experts_per_layer) <= 0:
            return {}

        layer_scores: dict[int, dict[int, float]] = {}
        for tid in content_toks:
            per_layer = self._table.get(tid)
            if not per_layer:
                continue
            self._seq += 1
            self._touch_seq[tid] = self._seq
            for il, exp_map in per_layer.items():
                dst = layer_scores.setdefault(il, {})
                for eid, sc in exp_map.items():
                    dst[eid] = dst.get(eid, 0.0) + sc

        if not layer_scores:
            return {}

        has_hot_fn = runner is not None and hasattr(runner, "moe") and hasattr(runner.moe, "get_layer_hot_bitmap")
        global_items: list[tuple[float, int, int]] = []
        per_layer_cap = int(max_experts_per_layer)
        min_sc = self.min_predict_score

        for il in sorted(layer_scores.keys()):
            hm: np.ndarray | None = None
            if hot_masks is not None and il in hot_masks:
                hm = hot_masks[il]
            elif has_hot_fn:
                hm = runner.moe.get_layer_hot_bitmap(il)
            hot_bool = (
                np.asarray(hm, dtype=np.bool_).reshape(-1)
                if (hm is not None and int(hm.size) == kNumExpertsTotal)
                else None
            )
            ranked = [
                (sc, eid)
                for eid, sc in layer_scores[il].items()
                if sc >= min_sc and (hot_bool is None or not bool(hot_bool[eid]))
            ]
            if not ranked:
                continue
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for sc, eid in ranked[:per_layer_cap]:
                global_items.append((sc, il, eid))

        if not global_items:
            return {}

        max_tot = int(max_total_experts)
        if max_tot > 0 and len(global_items) > max_tot:
            global_items.sort(key=lambda item: (-item[0], item[1], item[2]))
            global_items = global_items[:max_tot]

        plan: dict[int, list[int]] = {}
        global_items.sort(key=lambda item: (item[1], -item[0], item[2]))
        for _, il, eid in global_items:
            plan.setdefault(il, []).append(eid)
        if plan:
            self.total_predictions += 1
        return plan

    def save_json(self, path: Path) -> None:
        """統計プライアを原子書き込み (`tmp + os.replace`) で JSON 保存する。"""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": kStatPriorSchemaVersion,
            "max_tracked_tokens": self.max_tracked_tokens,
            "max_experts_per_token_layer": self.max_experts_per_token_layer,
            "ewma_alpha": self.ewma_alpha,
            "min_predict_score": self.min_predict_score,
            "total_updates": self.total_updates,
            "tokens": {
                str(tid): {
                    str(il): {str(eid): round(float(sc), 6) for eid, sc in exp_map.items()}
                    for il, exp_map in per_layer.items()
                }
                for tid, per_layer in self._table.items()
            },
        }
        tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, target)

    @classmethod
    def load_json(cls, path: Path) -> "StatisticalScoutPrior":
        """保存済み JSON から統計プライアを安全復元する (未存在・破損時は空インスタンスを返す)。"""
        inst = cls()
        target = Path(path).expanduser()
        if not target.is_file():
            return inst
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or int(raw.get("version", -1)) != kStatPriorSchemaVersion:
                return inst
            inst = cls(
                max_tracked_tokens=int(raw.get("max_tracked_tokens", kStatPriorMaxTrackedTokens)),
                max_experts_per_token_layer=int(
                    raw.get("max_experts_per_token_layer", kStatPriorMaxExpertsPerTokenLayer)
                ),
                ewma_alpha=float(raw.get("ewma_alpha", kStatPriorEwmaAlpha)),
                min_predict_score=float(raw.get("min_predict_score", kStatPriorMinPredictScore)),
            )
            tokens_obj = raw.get("tokens", {})
            if isinstance(tokens_obj, dict):
                for tid_s, per_layer in tokens_obj.items():
                    tid = int(tid_s)
                    if not isinstance(per_layer, dict):
                        continue
                    parsed_layers: dict[int, dict[int, float]] = {}
                    for il_s, exp_map in per_layer.items():
                        il = int(il_s)
                        if not isinstance(exp_map, dict) or il < 1 or il >= kNumLayersTotal:
                            continue
                        parsed_exps = {
                            int(e_s): float(sc)
                            for e_s, sc in exp_map.items()
                            if 0 <= int(e_s) < kNumExpertsTotal and float(sc) > 0.0
                        }
                        if parsed_exps:
                            parsed_layers[il] = parsed_exps
                    if parsed_layers:
                        inst._seq += 1
                        inst._table[tid] = parsed_layers
                        inst._touch_seq[tid] = inst._seq
            inst.total_updates = int(raw.get("total_updates", 0))
            inst._evict_if_over_capacity()
        except (OSError, ValueError, TypeError):
            return cls()
        return inst


def _inspect_forward_step_capabilities(runner: Any) -> tuple[bool, bool, bool, bool]:
    """`runner.forward_step` が受理するオプトイン引数を安全に検査する (テストモック互換)。"""
    try:
        params = inspect.signature(runner.forward_step).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        return (
            has_varkw or "allow_cold_cap" in params,
            has_varkw or "max_cold_override" in params,
            has_varkw or "neural_scout_collector" in params,
            has_varkw or "save_snapshot" in params,
        )
    except (TypeError, ValueError):
        return False, False, False, False


def _run_chunked_pass_with_aux(
    *,
    runner: Any,
    drafter: Any,
    token_ids: list[int],
    pos_start: int,
    layers: list[int],
    aux_layer_ids: tuple[int, ...],
    chunk_max_tokens: int,
    verify_generation_guard: bool,
    save_snapshot: bool,
    allow_cold_cap: bool,
    max_cold_override: int | None,
    neural_scout_collector: Any | None,
) -> tuple[dict[str, Any], float, int]:
    """任意位置 `pos_start` から増分チャンク順伝播し、`aux_hidden` を DSpark へ厳密位置注入する。"""
    if not token_ids:
        raise ValueError("token_ids must be non-empty")
    if int(pos_start) < 0:
        raise ValueError(f"pos_start must be >= 0, got {pos_start}")
    if int(chunk_max_tokens) <= 0:
        raise ValueError(f"chunk_max_tokens must be >= 1, got {chunk_max_tokens}")

    sup_cold_cap, sup_max_cold, sup_collector, sup_snap = _inspect_forward_step_capabilities(runner)

    get_export_fn = getattr(runner, "get_dspark_export_view", None)
    if get_export_fn is None and hasattr(runner, "fast") and runner.fast is not None:
        get_export_fn = getattr(runner.fast, "get_dspark_export", None)
    copy_aux_fn = getattr(runner, "copy_aux_hidden_host", None)
    if copy_aux_fn is None and hasattr(runner, "fast") and runner.fast is not None:
        copy_aux_fn = getattr(runner.fast, "copy_aux_hidden_host", None)

    last_out: dict[str, Any] = {}
    total_inject_ms = 0.0
    n_chunks = 0
    offset = 0
    total_len = len(token_ids)
    base_pos = int(pos_start)
    chunk_lim = int(chunk_max_tokens)

    while offset < total_len:
        chunk_ids = token_ids[offset : offset + chunk_lim]
        chunk_len = len(chunk_ids)
        kwargs: dict[str, Any] = {"aux_layer_ids": aux_layer_ids}
        if sup_snap and save_snapshot:
            if total_len <= kScoutMaxExactRollbackTokens:
                kwargs["save_snapshot"] = 1
            else:
                # Multi-chunk state-only KDA snapshot (chunk 0 saves state at pos_start; chunks 1..N preserve it)
                kwargs["save_snapshot"] = 2 if offset == 0 else -1
        if sup_cold_cap:
            kwargs["allow_cold_cap"] = bool(allow_cold_cap)
        if sup_max_cold and max_cold_override is not None:
            kwargs["max_cold_override"] = int(max_cold_override)
        if sup_collector and neural_scout_collector is not None:
            kwargs["neural_scout_collector"] = neural_scout_collector

        last_out = runner.forward_step(chunk_ids, layers, **kwargs)

        gen_before: int | None = None
        if verify_generation_guard and get_export_fn is not None:
            view_pre, _ = get_export_fn()
            gen_before = int(view_pre.kv_generation_id)
        if copy_aux_fn is None:
            raise RuntimeError("runner provides neither copy_aux_hidden_host nor fast.copy_aux_hidden_host")
        chunk_aux = np.stack([copy_aux_fn(i) for i in range(chunk_len)], axis=0)
        if verify_generation_guard and get_export_fn is not None:
            view_check, _ = get_export_fn()
            if int(view_check.kv_generation_id) != gen_before:
                raise RuntimeError(
                    f"Stale generation detected during neural scout aux read at pos={base_pos + offset}: "
                    f"before={gen_before}, after={int(view_check.kv_generation_id)}"
                )
        total_inject_ms += float(drafter.inject_target_aux_hidden(chunk_aux, pos_start=base_pos + offset))
        offset += chunk_len
        n_chunks += 1

    return last_out, total_inject_ms, n_chunks


def _reset_or_rollback_before_next_pass(
    *,
    runner: Any,
    drafter: Any,
    prompt_ids: list[int],
    active_pos_start: int,
    active_tokens: list[int],
) -> tuple[int, list[int], str]:
    """Phase 2 プリロード後に KV/KDA/DSpark 状態を厳密復元する (W-TinyLFU 頻度減衰は一切行わない!).

    マルチターン接頭辞キャッシュ安全不変条件:
      1. `active_pos_start == 0`:
         `runner.reset_cache(decay_moe_shift=None)` + `drafter.reset_kv()` で完全リセット
         (直前にプリロードした知識エキスパートの頻度カウンタを減衰させない!)。
      2. `active_pos_start > 0` かつ `len(active_tokens) <= 16` (`kScoutMaxExactRollbackTokens`):
         Phase 1 を単一ステップ `save_snapshot=True` で実行しているため、
         `runner.rollback(active_pos_start, new_anchor_token_id=prompt_ids[active_pos_start - 1])` と
         `drafter.rollback_kv(active_pos_start)` で Turn 1 接頭辞 KV/KDA をビット厳密に保持したまま巻き戻す!
      3. `active_pos_start > 0` かつ `len(active_tokens) > 16`:
         KDA ハードウェアスナップショットは 1 ステップ最大 16 トークンのため複数チャンク巻戻し不可。
         データ破壊を防ぐため `runner.reset_cache(decay_moe_shift=None)` + `drafter.reset_kv()` し、
         全 `prompt_ids` を `pos_start=0` から厳密再プリフィルする (`rollback_mode="full_reset_reprefill"`)。
    """
    if active_pos_start == 0:
        runner.reset_cache(decay_moe_shift=None)
        drafter.reset_kv()
        return 0, list(prompt_ids), "reset_zero"

    if hasattr(runner, "rollback") and hasattr(drafter, "rollback_kv"):
        try:
            anchor_prev = int(prompt_ids[active_pos_start - 1])
            runner.rollback(int(active_pos_start), new_anchor_token_id=anchor_prev)
            drafter.rollback_kv(int(active_pos_start))
            rb_lbl = "exact_rollback" if len(active_tokens) <= kScoutMaxExactRollbackTokens else "exact_multichunk_rollback"
            return int(active_pos_start), list(active_tokens), rb_lbl
        except Exception as exc:
            print(f"[NEURAL-SCOUT][WARN] Multi-chunk rollback fallback to full reset: {exc}", flush=True)

    # >16 tok サフィックスに対する安全フォールバック: KV 破損を防ぐため全プロンプトを 0 から厳密再構築
    runner.reset_cache(decay_moe_shift=None)
    drafter.reset_kv()
    return 0, list(prompt_ids), "full_reset_reprefill"


def run_neural_scout_and_preload(
    *,
    runner: Any,
    drafter: Any,
    prompt_ids: list[int],
    layers: list[int],
    aux_layer_ids: tuple[int, ...],
    config: NeuralScoutConfig,
    pos_start: int = 0,
    chunk_max_tokens: int = kScoutDefaultPrefillChunkTokens,
    verify_generation_guard: bool = True,
    skip_final_prefill: bool = False,
    statistical_prior: StatisticalScoutPrior | None = None,
    neural_link_automaton: Any | None = None,
) -> tuple[dict[str, Any], float, int, NeuralScoutReport]:
    """Phase 0 (任意・統計プライア先読み) -> Phase 1 (0-SSD Neural Scout) -> Phase 2 (並列バーストプリロード) -> Phase 3 (0-Cold 本プリフィル) を実行する。

    引数契約:
      - `prompt_ids`: 会話プロンプト全体のトークン ID 列 (`len(prompt_ids) > pos_start`)。
      - `pos_start`: 既に `runner` / `drafter` の KV/KDA キャッシュへ厳密コミット済みの先頭トークン数 (`0` = 新規)。
        未処理トークン `prompt_ids[pos_start:]` のみをスカウト対象とする。
      - `statistical_prior`: オプトイン `StatisticalScoutPrior` を渡すと、Phase 1 開始前に `< 0.5 ms` の
        統計予測で既知関連エキスパートを DRAM/RDMA/SSD から先行常駐させ、さらに Phase 1/3 で観測した
        実ニューラルルータ質量を自動学習する。
      - 既存常駐エキスパートが既に `config.skip_if_hot_coverage_pct` 以上をカバーしている (または
        閾値を超える未常駐候補が 0 件の) 場合、Phase 1 のプリフィル出力・KV/KDA・DSpark 状態を
        そのまま再利用して即座に返却する (`reused_scout_prefill=True`, 余分な順伝播 0 回)。
      - `skip_final_prefill=True` (`POST /v1/nozo/preload` 等の先行知識ウォーム専用):
        Phase 1 + Phase 2 でドメイン知識エキスパートを VRAM 常駐させた後、Phase 3 本プリフィルを
        省略してそのまま返却する (呼出元が KV/KDA をクリーンリセットして実ユーザー発話を待つ)。
    """
    config.validate()
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    pos0 = int(pos_start)
    if pos0 < 0 or pos0 >= len(prompt_ids):
        raise ValueError(f"pos_start={pos0} out of range [0, {len(prompt_ids) - 1}]")

    active_pos_start = pos0
    active_tokens = list(prompt_ids[pos0:])

    total_scout_ms = 0.0
    total_preload_ms = 0.0
    total_prefill_ms = 0.0
    total_predicted = 0
    total_preloaded = 0
    stat_preloaded = 0
    stat_preload_ms = 0.0
    bg_dram_enqueued = 0
    bg_dram_loaded = 0
    bg_dram_flush_wait_ms = 0.0
    per_layer_counts: dict[int, int] = {}
    hot_cov_before: float = 100.0
    hot_cov_after: float | None = None
    passes_executed = 0
    skipped_already_hot = False
    reused_scout_prefill = False
    rollback_mode = "reuse_scout"
    remaining_global_budget = int(config.max_total_experts) if int(config.max_total_experts) > 0 else 0

    c_loop = getattr(runner, "_tp8_c_loop", None)
    # With KIMI_V7_BG_WORKERS=16 (5.45 GiB/s C++ parallel pool) + SD81 prefill guard,
    # Phase 1 GPU compute overlaps 100% with 16-thread NVMe->DRAM burst loading!
    use_bg_wavefront = os.environ.get("KIMI_V7_SCOUT_BG_WAVEFRONT", "1") != "0"
    can_bg_overlap = use_bg_wavefront and bool(
        c_loop is not None
        and getattr(c_loop, "has_bg_preload_backend", False)
        and hasattr(c_loop, "set_scout_bg_preload")
        and hasattr(c_loop, "flush_bg_preload")
    )

    # Phase 0 (オプトイン): 統計共起プライア + 層間ニューラルリンク・オートマトン (L->L+1..L+3 波及予測)
    if statistical_prior is not None and statistical_prior.tracked_token_count > 0:
        stat_plan = statistical_prior.predict_cold_experts(
            active_tokens,
            runner=runner,
            max_experts_per_layer=int(config.max_experts_per_layer),
            max_total_experts=int(config.max_total_experts),
        )
        if (
            neural_link_automaton is not None
            and stat_plan
            and hasattr(neural_link_automaton, "predict_chain_from_seeds")
        ):
            has_hot_fn = hasattr(runner, "moe") and hasattr(runner.moe, "get_layer_hot_bitmap")
            hot_masks_p0 = (
                {il: runner.moe.get_layer_hot_bitmap(il) for il in range(1, kNumLayersTotal)}
                if has_hot_fn
                else None
            )
            link_plan = neural_link_automaton.predict_chain_from_seeds(
                stat_plan,
                hot_masks=hot_masks_p0,
                max_experts_per_layer=int(config.max_experts_per_layer),
                max_total_experts=int(config.max_total_experts),
            )
            per_lim = max(1, int(config.max_experts_per_layer))
            for il, exps in link_plan.items():
                dst = stat_plan.setdefault(il, [])
                seen_il = set(dst)
                for e in exps:
                    if e not in seen_il and len(dst) < per_lim:
                        dst.append(e)
                        seen_il.add(e)
        if stat_plan:
            n_stat_loaded, stat_dt = burst_preload_experts(runner, stat_plan, skip_already_hot=True)
            stat_preloaded = int(n_stat_loaded)
            stat_preload_ms = stat_dt * 1000.0
            total_preload_ms += stat_preload_ms
            total_preloaded += stat_preloaded
            for il, exps in stat_plan.items():
                per_layer_counts[il] = per_layer_counts.get(il, 0) + len(exps)

    def _record_learning(obs_collector: NeuralScoutCollector | None) -> None:
        if obs_collector is None:
            return
        if statistical_prior is None and neural_link_automaton is None:
            return
        top_masses = obs_collector.export_layer_top_masses()
        if not top_masses:
            return
        if statistical_prior is not None:
            statistical_prior.record_observation(active_tokens, top_masses)
        if neural_link_automaton is not None and hasattr(neural_link_automaton, "observe_layer_chain"):
            neural_link_automaton.observe_layer_chain(top_masses)

    last_out: dict[str, Any] = {}
    last_inject_ms = 0.0
    last_n_chunks = 0
    last_observed_collector: NeuralScoutCollector | None = None

    for pass_idx in range(int(config.passes)):
        passes_executed += 1
        collector = NeuralScoutCollector(min_score_margin=config.min_score_margin)
        can_snap = active_pos_start > 0

        t_s0 = time.monotonic()
        if can_bg_overlap:
            c_loop.set_scout_bg_preload(
                True,
                max_experts_per_layer=int(config.max_experts_per_layer),
                min_neural_mass=float(config.min_neural_mass),
            )
        try:
            last_out, last_inject_ms, last_n_chunks = _run_chunked_pass_with_aux(
                runner=runner,
                drafter=drafter,
                token_ids=active_tokens,
                pos_start=active_pos_start,
                layers=layers,
                aux_layer_ids=aux_layer_ids,
                chunk_max_tokens=chunk_max_tokens,
                verify_generation_guard=verify_generation_guard,
                save_snapshot=can_snap,
                allow_cold_cap=True,
                max_cold_override=0,
                neural_scout_collector=collector,
            )
        finally:
            if can_bg_overlap:
                c_loop.set_scout_bg_preload(False)
                bg_st = c_loop.flush_bg_preload()
                bg_dram_enqueued += int(bg_st.get("enqueued", 0))
                bg_dram_loaded += int(bg_st.get("loaded", 0))
                bg_dram_flush_wait_ms += float(bg_st.get("flush_wait_ms", 0.0))
        total_scout_ms += (time.monotonic() - t_s0) * 1000.0
        last_observed_collector = collector

        budget_override = remaining_global_budget if int(config.max_total_experts) > 0 else None
        plan, pass_hot_cov, n_selected = collector.select_preload_plan(
            config, max_total_override=budget_override
        )
        if pass_idx == 0:
            hot_cov_before = pass_hot_cov

        already_hot = pass_hot_cov >= float(config.skip_if_hot_coverage_pct)
        if already_hot or n_selected == 0 or not plan:
            if pass_idx == 0:
                skipped_already_hot = already_hot
            hot_cov_after = pass_hot_cov
            reused_scout_prefill = True
            _record_learning(collector)
            report = NeuralScoutReport(
                scout_ms=total_scout_ms,
                preload_ms=total_preload_ms,
                prefill_ms=total_prefill_ms,
                predicted_experts=total_predicted,
                preloaded_experts=total_preloaded,
                hot_coverage_before_pct=hot_cov_before,
                hot_coverage_after_pct=hot_cov_after,
                passes_executed=passes_executed,
                per_layer_counts=per_layer_counts,
                skipped_already_hot=skipped_already_hot,
                reused_scout_prefill=reused_scout_prefill,
                rollback_mode=rollback_mode,
                stat_preloaded_experts=stat_preloaded,
                stat_preload_ms=stat_preload_ms,
                bg_dram_enqueued=bg_dram_enqueued,
                bg_dram_loaded=bg_dram_loaded,
                bg_dram_flush_wait_ms=bg_dram_flush_wait_ms,
            )
            return last_out, last_inject_ms, last_n_chunks, report

        # Phase 2: 並列バーストプリロード (Protected Hot Zone 確実昇格 / DRAM・RDMA 自動活用)
        total_predicted += n_selected
        n_loaded, preload_dt = burst_preload_experts(runner, plan, skip_already_hot=True)
        total_preload_ms += preload_dt * 1000.0
        total_preloaded += n_loaded
        for il, exps in plan.items():
            per_layer_counts[il] = per_layer_counts.get(il, 0) + len(exps)
        if int(config.max_total_experts) > 0:
            remaining_global_budget = max(0, remaining_global_budget - n_selected)

        # もし要求した候補が既に全件常駐済み (n_loaded == 0) なら、再プリフィルは不要でそのまま再利用可能
        if n_loaded == 0:
            hot_cov_after = pass_hot_cov
            reused_scout_prefill = True
            _record_learning(collector)
            report = NeuralScoutReport(
                scout_ms=total_scout_ms,
                preload_ms=total_preload_ms,
                prefill_ms=total_prefill_ms,
                predicted_experts=total_predicted,
                preloaded_experts=total_preloaded,
                hot_coverage_before_pct=hot_cov_before,
                hot_coverage_after_pct=hot_cov_after,
                passes_executed=passes_executed,
                per_layer_counts=per_layer_counts,
                skipped_already_hot=False,
                reused_scout_prefill=True,
                rollback_mode=rollback_mode,
                stat_preloaded_experts=stat_preloaded,
                stat_preload_ms=stat_preload_ms,
                bg_dram_enqueued=bg_dram_enqueued,
                bg_dram_loaded=bg_dram_loaded,
                bg_dram_flush_wait_ms=bg_dram_flush_wait_ms,
            )
            return last_out, last_inject_ms, last_n_chunks, report

        # 最後のパスかつ `skip_final_prefill=True` (`/v1/nozo/preload` 用) なら Phase 3 再プリフィルを省略する
        if skip_final_prefill and (pass_idx + 1 >= int(config.passes)):
            _record_learning(collector)
            report = NeuralScoutReport(
                scout_ms=total_scout_ms,
                preload_ms=total_preload_ms,
                prefill_ms=0.0,
                predicted_experts=total_predicted,
                preloaded_experts=total_preloaded,
                hot_coverage_before_pct=hot_cov_before,
                hot_coverage_after_pct=None,
                passes_executed=passes_executed,
                per_layer_counts=per_layer_counts,
                skipped_already_hot=False,
                reused_scout_prefill=False,
                rollback_mode="preload_only",
                stat_preloaded_experts=stat_preloaded,
                stat_preload_ms=stat_preload_ms,
                bg_dram_enqueued=bg_dram_enqueued,
                bg_dram_loaded=bg_dram_loaded,
                bg_dram_flush_wait_ms=bg_dram_flush_wait_ms,
            )
            return last_out, last_inject_ms, last_n_chunks, report

        # 次パスまたは Phase 3 本プリフィルに備えて KV/KDA/DSpark を厳密復元 (W-TinyLFU 減衰なし!)
        active_pos_start, active_tokens, rollback_mode = _reset_or_rollback_before_next_pass(
            runner=runner,
            drafter=drafter,
            prompt_ids=prompt_ids,
            active_pos_start=active_pos_start,
            active_tokens=active_tokens,
        )

    # Phase 3: 予測知識エキスパート常駐済みの状態で 0-Cold / 0 ms SSD 本プリフィルを実行
    after_collector = NeuralScoutCollector(min_score_margin=config.min_score_margin)
    t_p0 = time.monotonic()
    last_out, last_inject_ms, last_n_chunks = _run_chunked_pass_with_aux(
        runner=runner,
        drafter=drafter,
        token_ids=active_tokens,
        pos_start=active_pos_start,
        layers=layers,
        aux_layer_ids=aux_layer_ids,
        chunk_max_tokens=chunk_max_tokens,
        verify_generation_guard=verify_generation_guard,
        save_snapshot=False,
        allow_cold_cap=True,
        max_cold_override=0,
        neural_scout_collector=after_collector,
    )
    total_prefill_ms = (time.monotonic() - t_p0) * 1000.0
    hot_cov_after = after_collector.hot_coverage_pct
    obs_src = after_collector if after_collector.observed_calls > 0 else last_observed_collector
    _record_learning(obs_src)

    report = NeuralScoutReport(
        scout_ms=total_scout_ms,
        preload_ms=total_preload_ms,
        prefill_ms=total_prefill_ms,
        predicted_experts=total_predicted,
        preloaded_experts=total_preloaded,
        hot_coverage_before_pct=hot_cov_before,
        hot_coverage_after_pct=hot_cov_after,
        passes_executed=passes_executed,
        per_layer_counts=per_layer_counts,
        skipped_already_hot=False,
        reused_scout_prefill=False,
        rollback_mode=rollback_mode,
        stat_preloaded_experts=stat_preloaded,
        stat_preload_ms=stat_preload_ms,
        bg_dram_enqueued=bg_dram_enqueued,
        bg_dram_loaded=bg_dram_loaded,
        bg_dram_flush_wait_ms=bg_dram_flush_wait_ms,
    )
    return last_out, last_inject_ms, last_n_chunks, report


class DecodeNeuralDriftTracker:
    """Phase 4 (オプトイン): 0-Cold デコード中に継続要求される未常駐知識エキスパートを非ブロッキング追跡する。

    デコードの各検証ラウンドで `begin_round()` -> `forward_step(..., neural_scout_collector=tracker)` ->
    `end_round()` を呼び出し、ターン完了後に `drain_preload_plan()` を `burst_preload_experts()` へ
    渡すことで、デコード中のストール 0 ms を保ちつつ複数ターン対話の知識カバー率を段階的に高める。
    """

    def __init__(
        self,
        *,
        min_score_margin: float = kDefaultDriftMinScoreMargin,
        min_neural_mass: float = kDefaultDriftMinNeuralMass,
        min_rounds: int = kDefaultDriftMinRounds,
        max_experts_per_layer: int = kDefaultDriftMaxExpertsPerLayer,
        max_total_experts: int = kDefaultDriftMaxTotalExperts,
    ) -> None:
        self.min_score_margin = float(min_score_margin)
        self.min_neural_mass = float(min_neural_mass)
        self.min_rounds = max(1, int(min_rounds))
        self.max_experts_per_layer = max(0, int(max_experts_per_layer))
        self.max_total_experts = max(0, int(max_total_experts))
        self._round_seen: set[tuple[int, int]] = set()
        self._round_counts: dict[tuple[int, int], int] = {}
        self._mass_sum: dict[tuple[int, int], float] = {}
        self._max_margin: dict[tuple[int, int], float] = {}

    def begin_round(self) -> None:
        self._round_seen.clear()

    def observe_layer(
        self,
        layer_idx: int,
        r_probs: np.ndarray,
        r_bias: np.ndarray,
        hot_mask: np.ndarray | None,
        k_active: int,
    ) -> None:
        cands, _, _, _ = score_layer_cold_candidates(
            r_probs=r_probs,
            r_bias=r_bias,
            hot_mask=hot_mask,
            k_active=k_active,
            min_score_margin=self.min_score_margin,
            min_neural_mass=0.0,
        )
        if not cands:
            return
        il = int(layer_idx)
        for c in cands:
            key = (il, c.exp_id)
            self._round_seen.add(key)
            self._mass_sum[key] = self._mass_sum.get(key, 0.0) + c.neural_mass
            prev_m = self._max_margin.get(key)
            if prev_m is None or c.max_margin > prev_m:
                self._max_margin[key] = c.max_margin

    def end_round(self) -> None:
        for key in self._round_seen:
            self._round_counts[key] = self._round_counts.get(key, 0) + 1
        self._round_seen.clear()

    def pending_preload_plan(self) -> dict[int, list[int]]:
        """`min_rounds` 以上かつ `min_neural_mass` 以上で観測された未常駐知識エキスパート計画を返す。"""
        if self.max_experts_per_layer <= 0:
            return {}
        per_layer: dict[int, list[tuple[float, int, float, int]]] = {}
        for key, r_cnt in self._round_counts.items():
            if r_cnt < self.min_rounds:
                continue
            mass = self._mass_sum.get(key, 0.0)
            if mass < self.min_neural_mass:
                continue
            il, exp_id = key
            per_layer.setdefault(il, []).append((mass, r_cnt, self._max_margin.get(key, 0.0), exp_id))

        global_items: list[tuple[float, int, float, int, int]] = []
        for il, items in sorted(per_layer.items()):
            items.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
            for mass, r_cnt, max_m, exp_id in items[: self.max_experts_per_layer]:
                global_items.append((mass, r_cnt, max_m, il, exp_id))

        if not global_items:
            return {}
        if self.max_total_experts > 0 and len(global_items) > self.max_total_experts:
            global_items.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], x[4]))
            global_items = global_items[: self.max_total_experts]

        plan: dict[int, list[int]] = {}
        global_items.sort(key=lambda x: (x[3], -x[0], -x[1], -x[2], x[4]))
        for _, _, _, il, exp_id in global_items:
            plan.setdefault(il, []).append(exp_id)
        return plan

    def drain_preload_plan(self) -> dict[int, list[int]]:
        """計画を取得し、内部カウンタをクリアする。"""
        plan = self.pending_preload_plan()
        self._round_seen.clear()
        self._round_counts.clear()
        self._mass_sum.clear()
        self._max_margin.clear()
        return plan
