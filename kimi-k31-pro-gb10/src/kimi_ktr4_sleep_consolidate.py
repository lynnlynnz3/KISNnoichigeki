#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""KISN KTR4 Sleep Consolidation & 2-bit Degradation Analyzer.

このファイルの責務 (Responsibility):
  1. 覚醒時 (Awake) に `ECC-KTR4` が記録した HARQ Top-1 反転海馬ログ (JSONL) を解析し、
     「2-bit 量子化で実際にどのカテゴリのトークンが落ちたか」を定量集計する。
  2. 睡眠時 (Sleep / オフライン記憶固定化 — 方法 A: 降格ゼロ・二階層優先配置) として、
     既存の汎用ホットスナップショット (`base_snap`) と覚醒中に観測されたエキスパート集合
     (`awake_snap`) を統合し、以下を原子的に生成する:
       - Tier-1 VRAM 固定化スナップショット (`vram_layers`: 既存予算内で V8MB 4-bit 優先配置)
       - Tier-2 Host DRAM 睡眠先読み計画 (`dram_layers`: VRAM に入り切らない覚醒コールド体を
         Host DRAM 10,000 体枠へ事前常駐し、翌朝の HARQ 待ちを NVMe -> DRAM へ短縮)
       - 学習済み 2-gram 反転表 (`ngram_entries`: 翌朝起動時に即復元)
  3. 起動時またはライブ睡眠 API から `warm_dram_sq2_layer` を並列呼び出しし、
     Tier-2 Host DRAM キャッシュへ睡眠計画を事前ロードする。

ここでは扱わないこと (Out of Scope):
  - 重みファイルの再量子化・バックプロパゲーション学習 (原本 4-bit / V8MB は無改変)。
  - 既存 VRAM ニューロンの破壊的降格。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from kimi_ktr4_automaton_ecc import (
    kDefaultInfoWeightByteFallbackScale,
    kDefaultInfoWeightDigitScale,
    kDefaultInfoWeightRedundantScale,
)

# ---- 名前付き定数（単位付き） ----
kDefaultSleepVramCapPerLayerExperts: int = 78       # 92 層 × 78 体 = 7,176 体 (9,021 スロットの約 80% 安全上限) [experts/layer]
kDefaultSleepDramCapPerLayerExperts: int = 100      # 92 層 × 100 体 = 9,200 体 (DRAM 10,000 スロット安全上限) [experts/layer]
kDefaultSleepAwakeBoostWeight: float = 3.0          # 覚醒中に HARQ/対話で必要となったエキスパートの優先倍率 [multiplier]
kDefaultSleepWarmIoThreads: int = 4                 # 睡眠 DRAM 先読み時の並列 NVMe pread スレッド数 [threads]
kSleepPlanFormatVersion: int = 1


def _extract_layer_expert_lists(snap: dict[str, Any] | None) -> dict[int, list[int]]:
    """各種スナップショット JSON 形式から `{layer_idx: [expert_id, ...]}` を正規化抽出する。"""
    if not isinstance(snap, dict):
        return {}
    raw_layers = snap.get("layers")
    if not isinstance(raw_layers, dict):
        raw_layers = snap.get("experts_by_layer")
    if not isinstance(raw_layers, dict):
        raw_layers = snap
    out: dict[int, list[int]] = {}
    for k, v in raw_layers.items():
        try:
            il = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, list):
            ids: list[int] = []
            seen: set[int] = set()
            for item in v:
                eid = int(item[0]) if isinstance(item, (list, tuple)) and item else int(item)
                if eid >= 0 and eid not in seen:
                    seen.add(eid)
                    ids.append(eid)
            if ids:
                out[il] = ids
    return out


def merge_sleep_consolidation_plan(
    *,
    base_snapshot: dict[str, Any] | None,
    awake_snapshot: dict[str, Any] | None,
    ngram_entries: list[dict[str, int]] | None = None,
    vram_cap_per_layer: int = kDefaultSleepVramCapPerLayerExperts,
    dram_cap_per_layer: int = kDefaultSleepDramCapPerLayerExperts,
    awake_boost: float = kDefaultSleepAwakeBoostWeight,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """覚醒時スナップショットと基底スナップショットを統合し、VRAM 固定化＋DRAM 先読み計画を作る。

    設計意図 (降格ゼロの記憶固定化):
      - 基底スナップショットの汎用ホットエキスパート順位を基礎スコアとし、
        覚醒中に実使用・HARQ 修復されたエキスパートへ `awake_boost` を加算して並べ替える。
      - 上位 `vram_cap_per_layer` 体を Tier-1 VRAM スナップショット (`vram_snap`) へ配置し、
        VRAM に入り切らなかった残余 (基底・覚醒の双方を含む) を最大 `dram_cap_per_layer` 体まで
        Tier-2 Host DRAM 睡眠計画 (`dram_plan`) へ退避・事前常駐する。
      - これにより、VRAM 予算 (`+0 B`) を一切増やさず、かつ基底エキスパートも DRAM に温存される。
    """
    base_map = _extract_layer_expert_lists(base_snapshot)
    awake_map = _extract_layer_expert_lists(awake_snapshot)
    all_layers = sorted(set(base_map.keys()) | set(awake_map.keys()))

    vram_layers_out: dict[str, list[int]] = {}
    dram_layers_out: dict[str, list[int]] = {}
    total_vram = 0
    total_dram = 0
    promoted_from_awake = 0

    v_cap = max(0, int(vram_cap_per_layer))
    d_cap = max(0, int(dram_cap_per_layer))
    boost = max(0.0, float(awake_boost))

    for il in all_layers:
        base_ids = base_map.get(il, [])
        awake_ids = awake_map.get(il, [])
        base_set = set(base_ids)

        # 順位ベーススコア (先頭ほど高スコア): 既存ホット + 覚醒ブースト
        scores: dict[int, float] = {}
        n_base = max(1, len(base_ids))
        for rank, eid in enumerate(base_ids):
            scores[eid] = scores.get(eid, 0.0) + float(n_base - rank) / float(n_base)
        n_awake = max(1, len(awake_ids))
        for rank, eid in enumerate(awake_ids):
            scores[eid] = scores.get(eid, 0.0) + boost * (float(n_awake - rank) / float(n_awake))

        ordered = sorted(scores.keys(), key=lambda e: (-scores[e], e))
        vram_pick = ordered[:v_cap]
        dram_pick = ordered[v_cap : v_cap + d_cap]

        for eid in vram_pick:
            if eid not in base_set:
                promoted_from_awake += 1

        if vram_pick:
            vram_layers_out[str(il)] = vram_pick
            total_vram += len(vram_pick)
        if dram_pick:
            dram_layers_out[str(il)] = dram_pick
            total_dram += len(dram_pick)

    ts = round(time.time(), 3)
    vram_snap = {
        "format": "kimi_v7_hot_experts_snapshot",
        "sleep_consolidated": True,
        "sleep_version": kSleepPlanFormatVersion,
        "saved_unix": ts,
        "vram_cap_per_layer": v_cap,
        "total_experts": total_vram,
        "promoted_from_awake_experts": promoted_from_awake,
        "layers": vram_layers_out,
    }
    dram_plan = {
        "format": "kimi_ktr4_sleep_dram_plan",
        "sleep_version": kSleepPlanFormatVersion,
        "saved_unix": ts,
        "dram_cap_per_layer": d_cap,
        "total_dram_experts": total_dram,
        "promoted_from_awake_experts": promoted_from_awake,
        "layers": dram_layers_out,
        "ngram_entries": list(ngram_entries or []),
    }
    return vram_snap, dram_plan


def save_json_atomic(path: str | Path, payload: dict[str, Any]) -> None:
    """一時ファイル経由の `os.replace` で JSON を原子保存する (途中中断による破損防止)。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def execute_dram_sleep_prewarm(
    *,
    moe: Any,
    store_root: str | Path,
    dram_plan: dict[str, Any],
    max_threads: int = kDefaultSleepWarmIoThreads,
) -> dict[str, Any]:
    """睡眠 DRAM 先読み計画に従い、`warm_dram_sq2_layer` を並列実行して Host DRAM キャッシュを温める。

    前提条件:
      - `moe.warm_dram_sq2_layer(sq2_path, layer_idx, expert_ids)` が利用可能であること。
      - 純 CPU の `pread -> HostDramSq2Cache` のみを行い、GPU VRAM や実行中ストリームには触れない。
    """
    t0 = time.monotonic()
    has_warm = hasattr(moe, "warm_dram_sq2_layer")
    layers_map = _extract_layer_expert_lists(dram_plan)
    if not has_warm or not layers_map:
        return {
            "enabled": False,
            "layers_warmed": 0,
            "experts_requested": 0,
            "experts_loaded": 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    root = Path(store_root)
    jobs: list[tuple[str, int, list[int]]] = []
    req_total = 0
    for il, eids in sorted(layers_map.items()):
        sq2_path = root / f"layer_{il:03d}_moe_sq2.bin"
        if not sq2_path.exists():
            sq2_path = root / f"layer_{il:03d}" / "moe_sq2.bin"
        if not sq2_path.exists():
            continue
        jobs.append((str(sq2_path), int(il), list(eids)))
        req_total += len(eids)

    loaded_total = 0
    layers_done = 0
    n_workers = max(1, min(int(max_threads), len(jobs) if jobs else 1))

    def _run_one(job: tuple[str, int, list[int]]) -> int:
        p_str, il_idx, ids = job
        res = moe.warm_dram_sq2_layer(p_str, il_idx, ids)
        if isinstance(res, dict):
            return int(res.get("loaded", 0))
        if isinstance(res, (tuple, list)) and res:
            return int(res[0])
        return int(res or 0)

    if n_workers == 1:
        for job in jobs:
            loaded_total += _run_one(job)
            layers_done += 1
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                loaded_total += int(fut.result())
                layers_done += 1

    return {
        "enabled": True,
        "layers_warmed": layers_done,
        "experts_requested": req_total,
        "experts_loaded": loaded_total,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def analyze_awake_flip_log(
    log_path: str | Path,
    *,
    importance_table: np.ndarray | None = None,
) -> dict[str, Any]:
    """覚醒時の HARQ Top-1 反転 JSONL ログを解析し、「2-bit で何が落ちたか」の定量集計を返す。"""
    p = Path(log_path)
    if not p.exists():
        return {"events_total": 0, "by_class": {}, "by_reason": {}, "samples": []}

    events: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    by_class: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    margins: list[float] = []
    importances: list[float] = []

    vsz = int(importance_table.shape[0]) if importance_table is not None else 0
    for ev in events:
        reason = str(ev.get("reason", "unknown"))
        by_reason[reason] = by_reason.get(reason, 0) + 1
        margins.append(float(ev.get("margin_fast", 0.0)))

        t_fast = int(ev.get("tok_fast", -1))
        t_exact = int(ev.get("tok_exact", -1))
        w = 1.0
        if importance_table is not None and vsz > 0:
            w1 = float(importance_table[t_fast]) if 0 <= t_fast < vsz else 1.0
            w2 = float(importance_table[t_exact]) if 0 <= t_exact < vsz else 1.0
            w = max(w1, w2)
            importances.append(w)

        if w >= kDefaultInfoWeightDigitScale - 1e-3:
            cls = "digit_or_math"
        elif w >= kDefaultInfoWeightByteFallbackScale - 1e-3:
            cls = "rare_kanji_or_high_info"
        elif w <= kDefaultInfoWeightRedundantScale + 1e-3:
            cls = "redundant_prose"
        else:
            cls = "general_content"
        by_class[cls] = by_class.get(cls, 0) + 1

    return {
        "events_total": len(events),
        "by_class": by_class,
        "by_reason": by_reason,
        "mean_margin_fast": round(sum(margins) / max(1, len(margins)), 4) if margins else 0.0,
        "mean_importance": round(sum(importances) / max(1, len(importances)), 4) if importances else 0.0,
        "samples": events[:20],
    }
