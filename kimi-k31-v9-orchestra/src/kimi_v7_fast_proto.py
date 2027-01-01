#!/usr/bin/env python3
"""KISNnoichigeki V7 — High-Speed CUDA Spine + Incremental KV/KDA Cache + Rollback + Export Client.

責務 (Responsibility):
  - `libkimi_v7_fast_engine.so` (CUDA BF16/MXFP8/INT8-g128 線形・複数 GPU 100% VRAM 常駐 Spine・
    KDA 増分状態・DSA 増分 FP16 圧縮 KV・Multi-DSA Top-K ページ選出・投機ロールバック) と
    `libkimi_v7_moe.so` (Hybrid H64-SQ2 + Top-M Nested SQ4 MoE) を統合し、Kimi-K3.1-Pro (2.78T)
    の高速増分推論クライアントを提供する。
  - `kimi_v7_dspark_export.h` の `KisnDsparkTargetExportView` 構造体を ctypes で厳密写像し、
    Phase 1 公式 DSpark (`aux_hidden_states`) および Phase 2 Zero-Copy Target-KV-Sharing
    (`l92_kv_cmpr / l92_k_pe / l92_top_page_ids`) への同期安全な受け渡しを実現する。
  - `--verify-fast-suite` モード:
      1. 封印済み Python FP32 参照 (`kimi_v7_inference_proto.py`) との層別・ロジット一致検査
      2. 増分キャッシュ一致検査 (`13-tok prefill` vs `10+1+1+1` および `10+3`)
      3. 投機検証部分採択ロールバック + `kv_generation_id` 単調増加（stale-read 防止）検査
      4. `KisnDsparkTargetExportView` 長文 Multi-DSA Top-8 (+ p+1 隣接・page 0 シンク・末尾) 検査
      5. 上記 4 種の正確性試験がすべて PASS した後でのみ、`T=1` デコード / `T=8` 検証の実測速度を計測

ここでは扱わないこと (Out of Scope):
  - 96 シャードのストリーミング変換 (`kimi_v7_stream_convert_96shards.py` が担当)。
  - DSpark ドラフター本体の順伝播 (`kimi_v7_dspark_bridge.py` が担当)。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from kimi_v7_inference_proto import (
    Gpu4MoeBridge,
    MultiGpuMoePool,
    PureTiktokenBPE,
    SafetensorsShardReader,
    attn_res_mix,
    forward_dsa_layer,
    forward_kda_layer,
    kActiveExpertsTopK,
    kAttnResBlockSize,
    kDefaultMoeLibPath,
    kDefaultStoreRoot,
    kDefaultTokModel,
    kDsaLayers0Indexed,
    kEosTokenId,
    kHiddenSize,
    kIdxHeadDim,
    kIdxNumHeads,
    kKdaConvKernel,
    kKdaGateLowerBound,
    kKdaHeadDim,
    kKisnPrefetchFadvise,
    kKisnPrefetchFine,
    kKisnPrefetchSq2Only,
    kLatentDim,
    kMlaKvLoraRank,
    kMlaQkNopeDim,
    kMlaQkRopeDim,
    kMlaVHeadDim,
    kMxfp8GroupSize,
    kNumExpertsTotal,
    kNumHeads,
    kNumLayersTotal,
    layer_norm_1d,
    rms_norm,
    route_top16,
    sigmoid,
    situ_glu,
    vec_cos,
)

# ---- Fast CUDA エンジン定数（単位付き） ----
kDefaultFastEngineLibPath = Path(__file__).resolve().parent.parent / "build" / "libkimi_v7_fast_engine.so"
kDefaultSpineTp8LibPath = Path(__file__).resolve().parent.parent / "build" / "libkimi_v7_v100_spine_tp8.so"
kDefaultTp8LoopLibPath = Path(__file__).resolve().parent.parent / "build" / "libkimi_v7_tp8_loop.so"
# 公式 kimi-k31-pro-dspark-q8_0.gguf (`dflash.target_layers = [76, 80, 84, 88, 92]`)
# llama.cpp / HF 規約では `inpL` entering layer il (= output of layer il - 1, すなわち直前の DSA 層
# L75/L79/L83/L87/L91 の出力) を各スロット 0..4 へ記録する。
kOfficialDsparkAuxLayerIds: tuple[int, ...] = (76, 80, 84, 88, 92)
kDsparkMaxSelectedPages = 32
kDsparkTopPageAggLayers = 4
kKimiTreeMaxNodes = 16
kMaxStepTokens = 32
kDefaultMaxCtxLen = 4096
kSlimAuxMaxCtxLen = 64
kResidentInt8GroupSize = 128
kWeightKindNone = 0
kWeightKindMxfp8 = 1
kWeightKindBf16 = 2
kWeightKindF32 = 3
kWeightKindNvfp4 = 4
kWeightKindInt8 = 5
kValidSpineQuantProfiles: tuple[str, ...] = (
    "balanced",
    "maxspeed",
    "calibrated_v8",
    "calibrated_v8_dsa_int8",
)
kValidTp8SpineQuantProfiles: tuple[str, ...] = (
    "none",
    "option_a",
    "balanced",
    "maxspeed",
    "calibrated_v8",
    "calibrated_v8_dsa_int8",
)
# GB10 オプトイン Spine 量子化の保護ホワイトリスト (精度劣化の大きい層・吸収 MLA `kv_b_proj`・ルータを保護)
kSpineQuantAlwaysProtectedSubstrings: tuple[str, ...] = (
    ".kv_b_proj.",
    ".block_sparse_moe.gate.",
    ".lm_head.",
    ".embed_tokens.",
)
kSpineQuantBalancedProtectedSubstrings: tuple[str, ...] = (
    ".q_a_proj.",
    ".kv_a_proj",
    ".o_proj.",
)
kDefaultSpineMinFreeMib = 0  # 0 -> C++ 側既定ガード (sm_70: 1024 MiB, sm_86+: 2048 MiB)
kBytesPerMib = 1024.0 * 1024.0
kBytesPerGib = 1024.0 * 1024.0 * 1024.0
# Kimi-Nozo (Neuron-Orchestrated Zero-Overflow) 既定・境界定数（オプトイン）
kNozoMaxTopM = 512
kNozoMaskedScoreFloor = np.float32(-1e30)


def is_spine_weight_protected_from_quant(
    layer_idx: int,
    tensor_key: str,
    profile: str = "balanced",
) -> bool:
    """GB10 オプトイン Spine 量子化 (`BF16->INT8-g128` / `MXFP8->NVFP4-b16`) の保護対象判定。

    保護契約:
      - 全プロファイル共通: `L0`, `L92` (最前/最終層)、DSA 吸収 MLA `kv_b_proj`、MoE ルータ `gate`、`lm_head`/`embed_tokens` は常に保護。
      - `"balanced"`: 上記に加え全層の `q_a_proj` / `kv_a_proj*` / `o_proj` を保護。
      - `"calibrated_v8_dsa_int8"`: V8 活性監査済み (`min cos=0.999967`) の 23 DSA 層 `o_proj`/`q_a`/`kv_a` を INT8-g128 圧縮し (+2.18 GiB)、KDA `o_proj` は MXFP8 保護。
      - `"calibrated_v8"`: V8 91 層活性監査で全層合格した 23 DSA (`min cos=0.999967`) + 68 KDA `o_proj` (`min cos=0.995386`) を圧縮 (+4.79 GiB / +553 SQ2 experts)。
      - `"maxspeed"`: 共通保護対象以外をすべて圧縮して帯域・SQ2 容量を最大化。
    """
    prof = str(profile).strip().lower()
    if prof not in kValidSpineQuantProfiles:
        raise ValueError(f"Unsupported spine_quant_profile={profile!r}; expected one of {kValidSpineQuantProfiles}")
    if int(layer_idx) <= 0 or int(layer_idx) >= (kNumLayersTotal - 1):
        return True
    key_norm = tensor_key if tensor_key.endswith(".weight") else f"{tensor_key}.weight"
    if any(sub in key_norm for sub in kSpineQuantAlwaysProtectedSubstrings):
        return True
    if prof == "balanced" and any(sub in key_norm for sub in kSpineQuantBalancedProtectedSubstrings):
        return True
    if prof == "calibrated_v8_dsa_int8":
        if (int(layer_idx) not in kDsaLayers0Indexed) and (".o_proj." in key_norm):
            return True
    return False


def parse_nozo_layer_m_schedule(spec: str) -> dict[int, int]:
    """層別 `m_active` スケジュール文字列を `{layer_idx: m_active}` 辞書へ解析する。

    受理形式:
      - `""` -> `{}` (全層で既定 `m_active` を使用)
      - `"0-59:64,60-92:0"`, `"1-59:128,60-92:0"`, `"all:0"`, `"1:256,2-92:0"`
      - カンマ区切りの後続指定が先行指定を上書きする (例: `"all:0,1-15:128"`)。
    """
    raw = spec.strip() if spec else ""
    if not raw:
        return {}
    schedule: dict[int, int] = {}
    for seg in raw.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if ":" not in seg:
            raise ValueError(f"Invalid --nozo-layer-m-schedule segment {seg!r}: expected '<range>:<m>'")
        lhs, rhs = seg.split(":", 1)
        lhs = lhs.strip().lower()
        m_val = int(rhs.strip())
        if m_val < 0 or m_val > kNozoMaxTopM:
            raise ValueError(f"m_active out of range [0, {kNozoMaxTopM}] in segment {seg!r}")
        if lhs in ("all", "*"):
            beg, end = 0, kNumLayersTotal - 1
        elif "-" in lhs:
            a_s, b_s = lhs.split("-", 1)
            beg, end = int(a_s.strip()), int(b_s.strip())
        else:
            beg = end = int(lhs)
        if beg < 0 or end >= kNumLayersTotal or beg > end:
            raise ValueError(f"Layer range out of bounds [0, {kNumLayersTotal - 1}] in segment {seg!r}")
        for il in range(beg, end + 1):
            schedule[il] = m_val
    return schedule


def select_nozo_routed_experts(
    r_probs: np.ndarray,
    r_bias: np.ndarray,
    k_active: int = kActiveExpertsTopK,
    hot_mask: np.ndarray | None = None,
    cache_bias: float = 0.0,
    max_cold_experts: int = -1,
    allow_cold_cap: bool = True,
    cold_anchor_only: bool = False,
    cold_score_margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Kimi-K3.1 `noaux_tc` ルーティング + オプトイン `Kimi-Nozo` 枝刈り・キャッシュ認識・冷ミス上限選択。

    不変条件:
      - 既定値 (`k_active == 16`, `cache_bias == 0.0`, `max_cold_experts < 0`,
        `cold_anchor_only == False`, `cold_score_margin == 0.0`) では
        元の厳密 Top-16 経路と 100% ビット同一の結果を返す。
      - `cache_bias > 0`・`max_cold_experts >= 0`・`cold_anchor_only`・`cold_score_margin > 0`
        で選出エキスパートを調整しても、最終重み `route_w` は必ず**無バイアスの元 `r_probs`**
        から算出し合計 1.0 へ再正規化する。
      - `max_cold_experts >= 0` / `cold_anchor_only` / `cold_score_margin > 0` は
        `allow_cold_cap == True` かつ常駐エキスパート数 `>= k_active` を満たす場合のみ適用し、
        プリフィル・ウォームアップ時の飢餓を防ぐ。
      - `cold_anchor_only == True` かつ `T > 1` (投機検証ツリー) のとき、`t == 0` (確定アンカー)
        のみ冷エキスパート採用を許可し、投機枝 `t = 1..T-1` は 0-Cold (Zero-Overflow) を強制する。
      - `cold_score_margin > 0.0` のとき、無バイアス選択スコア `sel[t, e_cold]` が当該トークンの
        常駐エキスパート上位 `k_active` 番目スコアを `cold_score_margin * sel_std[t]` 以上
        上回る冷エキスパートのみ採用候補とする。
    """
    if float(cold_score_margin) < 0.0:
        raise ValueError(f"cold_score_margin must be >= 0.0, got {cold_score_margin}")
    k_use = max(1, min(int(k_active), kActiveExpertsTopK))
    sel = (r_probs + r_bias[None, :]).astype(np.float32, copy=False)
    n_tok = int(sel.shape[0])

    has_hot = hot_mask is not None and hot_mask.size == sel.shape[1]
    hot_count = int(np.count_nonzero(hot_mask)) if has_hot and hot_mask is not None else 0

    need_std = (cache_bias > 0.0 or cold_score_margin > 0.0) and has_hot and hot_count > 0 and hot_mask is not None
    sel_std = np.std(sel, axis=-1, keepdims=True).astype(np.float32) if need_std else None

    if cache_bias > 0.0 and has_hot and hot_count > 0 and hot_mask is not None and sel_std is not None:
        sel_eff = sel + (np.float32(cache_bias) * sel_std) * hot_mask[None, :].astype(np.float32)
    else:
        sel_eff = sel

    def _pick_topk(score_mat: np.ndarray) -> np.ndarray:
        idx = np.argpartition(score_mat, -k_use, axis=-1)[:, -k_use:]
        sc = np.take_along_axis(score_mat, idx, axis=-1)
        ord_idx = np.argsort(-sc, axis=-1)
        return np.take_along_axis(idx, ord_idx, axis=-1).astype(np.int32)

    cold_guard_active = (
        allow_cold_cap
        and has_hot
        and hot_count >= k_use
        and hot_mask is not None
        and (max_cold_experts >= 0 or cold_anchor_only or cold_score_margin > 0.0)
    )
    if cold_guard_active and hot_mask is not None:
        if max_cold_experts == 0:
            # Zero-Overflow 厳密 0-Cold 経路: VRAM 常駐エキスパートのみから Top-K を選出
            masked = np.where(hot_mask[None, :], sel_eff, kNozoMaskedScoreFloor)
            exp_ids = _pick_topk(masked)
        elif (not cold_anchor_only or n_tok <= 1) and cold_score_margin <= 0.0:
            # 既存互換のバッチ冷上限経路 (既定 `cold_anchor_only=False, cold_score_margin=0.0` で 100% ビット同一)
            exp_ids = _pick_topk(sel_eff)
            if max_cold_experts > 0:
                uniq_sel = np.unique(exp_ids)
                cold_chosen = [int(e) for e in uniq_sel.tolist() if not bool(hot_mask[int(e)])]
                if len(cold_chosen) > int(max_cold_experts):
                    # バッチ全体で最も寄与が大きい上位 `max_cold_experts` 件の冷エキスパートのみ許可
                    cold_ranked: list[tuple[float, float, int]] = []
                    for ce in cold_chosen:
                        tok_hit = np.any(exp_ids == ce, axis=-1)
                        tot_sc = float(np.sum(sel_eff[tok_hit, ce]))
                        max_sc = float(np.max(sel_eff[tok_hit, ce]))
                        cold_ranked.append((tot_sc, max_sc, -ce))
                    cold_ranked.sort(reverse=True)
                    keep_cold = [-item[2] for item in cold_ranked[: int(max_cold_experts)]]
                    allowed = hot_mask.copy()
                    for ce in keep_cold:
                        allowed[ce] = True
                    masked = np.where(allowed[None, :], sel_eff, kNozoMaskedScoreFloor)
                    exp_ids = _pick_topk(masked)
        else:
            # Anchor-Only (`t == 0` 限定) および/または 無バイアススコア差ゲート (`cold_score_margin * sel_std`)
            elig_end = 1 if (cold_anchor_only and n_tok > 1) else n_tok
            elig_scores = sel_eff[:elig_end].copy()
            if cold_score_margin > 0.0 and sel_std is not None:
                cold_mask = ~hot_mask
                margin_f = float(cold_score_margin)
                for t_idx in range(elig_end):
                    hot_scores_t = sel[t_idx, hot_mask]
                    hot_kth = float(np.partition(hot_scores_t, -k_use)[-k_use])
                    min_cold_sel = np.float32(hot_kth + margin_f * float(sel_std[t_idx, 0]))
                    cold_inelig = cold_mask & (sel[t_idx] < min_cold_sel)
                    elig_scores[t_idx, cold_inelig] = kNozoMaskedScoreFloor

            exp_elig = _pick_topk(elig_scores)
            if max_cold_experts > 0:
                uniq_elig = np.unique(exp_elig)
                cold_chosen = [int(e) for e in uniq_elig.tolist() if not bool(hot_mask[int(e)])]
                if len(cold_chosen) > int(max_cold_experts):
                    cold_ranked = []
                    for ce in cold_chosen:
                        tok_hit = np.any(exp_elig == ce, axis=-1)
                        tot_sc = float(np.sum(elig_scores[tok_hit, ce]))
                        max_sc = float(np.max(elig_scores[tok_hit, ce]))
                        cold_ranked.append((tot_sc, max_sc, -ce))
                    cold_ranked.sort(reverse=True)
                    keep_cold = [-item[2] for item in cold_ranked[: int(max_cold_experts)]]
                    allowed = hot_mask.copy()
                    for ce in keep_cold:
                        allowed[ce] = True
                    masked_elig = np.where(allowed[None, :], elig_scores, kNozoMaskedScoreFloor)
                    exp_elig = _pick_topk(masked_elig)

            if elig_end < n_tok:
                # 投機枝 `t = 1..T-1` は Zero-Overflow (0-Cold) を強制
                masked_spec = np.where(hot_mask[None, :], sel_eff[elig_end:], kNozoMaskedScoreFloor)
                exp_spec = _pick_topk(masked_spec)
                exp_ids = np.concatenate([exp_elig, exp_spec], axis=0)
            else:
                exp_ids = exp_elig
    else:
        exp_ids = _pick_topk(sel_eff)

    # 最終ルーティング重みは常に無バイアスの元 `r_probs` から算出し Top-16 と同一スケール (和=1.0) を維持
    route_w = np.take_along_axis(r_probs, exp_ids, axis=-1).astype(np.float32)
    route_w /= np.sum(route_w, axis=-1, keepdims=True) + 1e-12

    uniq_final = np.unique(exp_ids)
    if has_hot and hot_mask is not None:
        n_hot_sel = int(np.count_nonzero(hot_mask[uniq_final]))
        n_cold_sel = int(uniq_final.size) - n_hot_sel
    else:
        n_hot_sel = 0
        n_cold_sel = int(uniq_final.size)
    return exp_ids, route_w, {
        "nozo_k_active": k_use,
        "nozo_layer_hot_resident": hot_count,
        "nozo_hot_selected": n_hot_sel,
        "nozo_cold_selected": n_cold_sel,
    }


def compute_spine_layer_owners(num_gpus: int, num_layers: int = kNumLayersTotal) -> list[int]:
    """全 `num_layers` 層を `num_gpus` 基の Spine GPU へ連続ブロック割当する。
    層 `il` の所有ブリッジ添字は `(il * num_gpus) // num_layers` とする (例: 8 GPU で各 11–12 層)。"""
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
    if num_layers <= 0:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    return [(il * num_gpus) // num_layers for il in range(num_layers)]


def _is_small_host_f32_tensor(key: str, shape: list[int]) -> bool:
    """`_read_small_f32` でホスト FP32 参照する小規模テンソル (1D norm/bias、KDA conv1d、AttnRes proj) かを判定する。"""
    if len(shape) <= 1:
        return True
    if key.endswith("_conv1d.weight") or key.endswith("_res_proj.weight"):
        return True
    return False


class KisnTreeVerifyPlan(ctypes.Structure):
    """`kimi_v7_dspark_export.h` の `KisnTreeVerifyPlan` とバイナリ完全一致の ctypes 構造体。"""

    _fields_ = [
        ("n_nodes", ctypes.c_int32),
        ("token_ids", ctypes.c_int32 * kKimiTreeMaxNodes),
        ("parent_idx", ctypes.c_int32 * kKimiTreeMaxNodes),
        ("pos_offset", ctypes.c_int32 * kKimiTreeMaxNodes),
        ("ancestor_mask", ctypes.c_uint16 * kKimiTreeMaxNodes),
    ]


class KisnTreeCommitPlan(ctypes.Structure):
    """`kimi_v7_dspark_export.h` の `KisnTreeCommitPlan` とバイナリ完全一致の ctypes 構造体。"""

    _fields_ = [
        ("n_winner_nodes", ctypes.c_int32),
        ("winner_nodes", ctypes.c_int32 * kKimiTreeMaxNodes),
    ]


def build_tree_verify_plan(token_ids: list[int], parent_idx: list[int]) -> KisnTreeVerifyPlan:
    """厳密トポロジ順の `(token_ids, parent_idx)` から `KisnTreeVerifyPlan` を O(T) 構築・検証する。"""
    n = len(token_ids)
    if n <= 0 or n > kKimiTreeMaxNodes or len(parent_idx) != n:
        raise ValueError(f"Invalid tree plan size: n_tokens={n}, len(parent_idx)={len(parent_idx)}")
    if int(parent_idx[0]) != -1:
        raise ValueError(f"Root node 0 must have parent_idx[0] == -1, got {parent_idx[0]}")
    plan = KisnTreeVerifyPlan()
    plan.n_nodes = n
    plan.token_ids[0] = int(token_ids[0])
    plan.parent_idx[0] = -1
    plan.pos_offset[0] = 0
    plan.ancestor_mask[0] = 1
    for i in range(1, n):
        p = int(parent_idx[i])
        if p < 0 or p >= i:
            raise ValueError(f"Tree must be in strict topological order: node {i} has parent {p}")
        plan.token_ids[i] = int(token_ids[i])
        plan.parent_idx[i] = p
        plan.pos_offset[i] = int(plan.pos_offset[p]) + 1
        plan.ancestor_mask[i] = int(plan.ancestor_mask[p]) | (1 << i)
    return plan


def build_tree_commit_plan(winner_nodes: list[int]) -> KisnTreeCommitPlan:
    """勝者経路 `winner_nodes` (先頭 0・厳密昇順) から `KisnTreeCommitPlan` を構築する。"""
    n = len(winner_nodes)
    if n <= 0 or n > kKimiTreeMaxNodes or int(winner_nodes[0]) != 0:
        raise ValueError(f"Invalid winner_nodes: {winner_nodes}")
    plan = KisnTreeCommitPlan()
    plan.n_winner_nodes = n
    for k, w in enumerate(winner_nodes):
        if k > 0 and int(w) <= int(winner_nodes[k - 1]):
            raise ValueError(f"winner_nodes must be strictly ascending: {winner_nodes}")
        plan.winner_nodes[k] = int(w)
    return plan


class KisnDsparkTargetExportView(ctypes.Structure):
    """`kimi_v7_dspark_export.h` の `KisnDsparkTargetExportView` とバイナリ完全一致の ctypes 構造体。"""

    _fields_ = [
        ("aux_hidden_states", ctypes.c_void_p),
        ("n_step_tokens", ctypes.c_int32),
        ("l92_kv_cmpr", ctypes.c_void_p),
        ("l92_k_pe", ctypes.c_void_p),
        ("ctx_len", ctypes.c_int32),
        ("l92_top_page_ids", ctypes.c_void_p),
        ("n_selected_pages", ctypes.c_int32),
        ("page_size_tokens", ctypes.c_int32),
        ("anchor_pos", ctypes.c_int32),
        ("anchor_token_id", ctypes.c_int32),
        ("kv_generation_id", ctypes.c_uint64),
    ]

    def to_summary_dict(self, host_pages: list[int]) -> dict[str, Any]:
        return {
            "aux_hidden_ptr_nonzero": bool(self.aux_hidden_states),
            "n_step_tokens": int(self.n_step_tokens),
            "l92_kv_cmpr_ptr_nonzero": bool(self.l92_kv_cmpr),
            "l92_k_pe_ptr_nonzero": bool(self.l92_k_pe),
            "ctx_len": int(self.ctx_len),
            "l92_top_page_ids_ptr_nonzero": bool(self.l92_top_page_ids),
            "n_selected_pages": int(self.n_selected_pages),
            "page_size_tokens": int(self.page_size_tokens),
            "selected_pages": list(host_pages),
            "anchor_pos": int(self.anchor_pos),
            "anchor_token_id": int(self.anchor_token_id),
            "kv_generation_id": int(self.kv_generation_id),
        }


class FastSpineBridge:
    """`libkimi_v7_fast_engine.so` への所有権付き ctypes ブリッジ。
    通常ストリーミング実行と、オプトインの GPU VRAM 常駐 (INT8-g128 / MXFP8 / BF16 / DSA kv_b_proj)
    実行の両方を統一インタフェースで提供する。"""

    def __init__(
        self,
        lib_path: Path = kDefaultFastEngineLibPath,
        gpu_idx: int = 0,
        max_ctx_len: int = kDefaultMaxCtxLen,
        enable_lock_file: bool = False,
        min_free_mib: int = kDefaultSpineMinFreeMib,
        alloc_streaming_slots: bool = True,
        alloc_kv_kda_states: bool = True,
    ) -> None:
        self.gpu_idx = int(gpu_idx)
        self.min_free_mib = int(min_free_mib)
        self.alloc_streaming_slots = bool(alloc_streaming_slots)
        self.alloc_kv_kda_states = bool(alloc_kv_kda_states)
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()
        if self._has_create_ex_abi:
            self.handle = self.lib.kimi_v7_engine_create_ex(
                self.gpu_idx,
                int(max_ctx_len),
                1 if enable_lock_file else 0,
                self.min_free_mib,
                1 if self.alloc_streaming_slots else 0,
                1 if self.alloc_kv_kda_states else 0,
            )
        else:
            self.handle = self.lib.kimi_v7_engine_create(
                self.gpu_idx, int(max_ctx_len), 1 if enable_lock_file else 0
            )
        if not self.handle:
            raise RuntimeError(
                f"Failed to create KimiV7FastEngine on GPU {gpu_idx} "
                f"(max_ctx={max_ctx_len}, min_free_mib={min_free_mib}, "
                f"streaming={alloc_streaming_slots}, kv_kda={alloc_kv_kda_states})"
            )

    def _bind_signatures(self) -> None:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)

        self.lib.kimi_v7_engine_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        self.lib.kimi_v7_engine_create.restype = ctypes.c_void_p
        self._has_create_ex_abi = hasattr(self.lib, "kimi_v7_engine_create_ex")
        if self._has_create_ex_abi:
            self.lib.kimi_v7_engine_create_ex.argtypes = [
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_create_ex.restype = ctypes.c_void_p
        self.lib.kimi_v7_engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.kimi_v7_engine_destroy.restype = None
        self.lib.kimi_v7_engine_reset_cache.argtypes = [ctypes.c_void_p]
        self.lib.kimi_v7_engine_reset_cache.restype = None

        self.lib.kimi_v7_engine_bf16_linear.argtypes = [
            ctypes.c_void_p, c_f32_p, c_u16_p, c_f32_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_bf16_linear.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_mxfp8_linear.argtypes = [
            ctypes.c_void_p, c_f32_p, c_u8_p, c_u8_p, c_f32_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_mxfp8_linear.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_kda_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, ctypes.c_int32, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_kda_step.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_dsa_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_dsa_step.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_record_aux_hidden.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, c_f32_p, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_record_aux_hidden.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        self.lib.kimi_v7_engine_rollback.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_get_dspark_export.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(KisnDsparkTargetExportView),
        ]
        self.lib.kimi_v7_engine_get_dspark_export.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_copy_top_pages_host.argtypes = [
            ctypes.c_void_p, c_i32_p, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_copy_top_pages_host.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_copy_aux_hidden_host.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, c_f32_p,
        ]
        self.lib.kimi_v7_engine_copy_aux_hidden_host.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_kda_tree_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(KisnTreeVerifyPlan),
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            c_f32_p,
        ]
        self.lib.kimi_v7_engine_kda_tree_step.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_dsa_tree_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(KisnTreeVerifyPlan),
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_dsa_tree_step.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_commit_tree_path.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(KisnTreeCommitPlan), ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_commit_tree_path.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_get_device_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.kimi_v7_engine_get_device_info.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_register_int8_g128_from_bf16.argtypes = [
            ctypes.c_void_p, c_u16_p, ctypes.c_int32, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_register_int8_g128_from_bf16.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_int8_g128_linear.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_int8_g128_linear.restype = ctypes.c_int32
        self._dspark_fused_enabled = os.environ.get("KIMI_V7_DSPARK_FUSED_INT8", "0").strip().lower() in ("1", "true", "yes", "on")
        self._has_int8_swiglu_abi = self._dspark_fused_enabled and hasattr(self.lib, "kimi_v7_engine_int8_swiglu_mlp")
        if self._has_int8_swiglu_abi:
            self.lib.kimi_v7_engine_int8_swiglu_mlp.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_int8_swiglu_mlp.restype = ctypes.c_int32
        self._has_int8_multi_abi = self._dspark_fused_enabled and hasattr(self.lib, "kimi_v7_engine_int8_multi_linear")
        if self._has_int8_multi_abi:
            self.lib.kimi_v7_engine_int8_multi_linear.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
                c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_int8_multi_linear.restype = ctypes.c_int32

        # ゼロ D2H GPU 直積オートマトン連携 ABI (オプトイン: 旧 .so 互換のため hasattr で検出)
        self._has_int8_gpu_out_abi = (
            hasattr(self.lib, "kimi_v7_engine_int8_g128_linear_to_gpu")
            and hasattr(self.lib, "kimi_v7_engine_copy_y_row_host")
        )
        if self._has_int8_gpu_out_abi:
            self.lib.kimi_v7_engine_int8_g128_linear_to_gpu.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                c_f32_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.lib.kimi_v7_engine_int8_g128_linear_to_gpu.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_copy_y_row_host.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                c_f32_p,
            ]
            self.lib.kimi_v7_engine_copy_y_row_host.restype = ctypes.c_int32

        # Wave V8 (Item 6 + Item 4): 0-同期 GPU ストリーム直結・中間層プローブ退避・ノード圧縮・分割 KV コミット ABI
        self._has_single_finalize_lm_gpu_abi = hasattr(self.lib, "kimi_fast_single_finalize_to_lm_head_gpu")
        if self._has_single_finalize_lm_gpu_abi:
            self.lib.kimi_fast_single_finalize_to_lm_head_gpu.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.lib.kimi_fast_single_finalize_to_lm_head_gpu.restype = ctypes.c_int32
        self._has_single_probe_abi = (
            hasattr(self.lib, "kimi_fast_single_set_probe_layer")
            and hasattr(self.lib, "kimi_fast_single_copy_probe_hidden_host")
        )
        if self._has_single_probe_abi:
            self.lib.kimi_fast_single_set_probe_layer.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_fast_single_set_probe_layer.restype = ctypes.c_int32
            self.lib.kimi_fast_single_copy_probe_hidden_host.argtypes = [ctypes.c_void_p, c_u16_p, ctypes.c_int32]
            self.lib.kimi_fast_single_copy_probe_hidden_host.restype = ctypes.c_int32
        self._has_single_compact_abi = hasattr(self.lib, "kimi_fast_single_compact_nodes")
        if self._has_single_compact_abi:
            self.lib.kimi_fast_single_compact_nodes.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
            ]
            self.lib.kimi_fast_single_compact_nodes.restype = ctypes.c_int32
        self._has_single_read_h_abi = hasattr(self.lib, "kimi_fast_single_read_h_host")
        if self._has_single_read_h_abi:
            self.lib.kimi_fast_single_read_h_host.argtypes = [ctypes.c_void_p, c_f32_p, ctypes.c_int32]
            self.lib.kimi_fast_single_read_h_host.restype = ctypes.c_int32
        self._has_commit_tree_split_abi = hasattr(self.lib, "kimi_v7_engine_commit_tree_path_split")
        if self._has_commit_tree_split_abi:
            self.lib.kimi_v7_engine_commit_tree_path_split.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.POINTER(KisnTreeCommitPlan),
                ctypes.POINTER(KisnTreeCommitPlan),
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_commit_tree_path_split.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_dsa_kvb_qabs.argtypes = [
            ctypes.c_void_p, c_f32_p, c_u16_p, c_f32_p, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_dsa_kvb_qabs.restype = ctypes.c_int32

        self.lib.kimi_v7_engine_dsa_kvb_vout.argtypes = [
            ctypes.c_void_p, c_f32_p, c_u16_p, c_f32_p, ctypes.c_int32,
        ]
        self.lib.kimi_v7_engine_dsa_kvb_vout.restype = ctypes.c_int32

        # 100% VRAM 常駐 Spine 拡張 ABI (旧 .so 互換のため hasattr で安全に有効化)
        self._has_resident_mxfp8_abi = (
            hasattr(self.lib, "kimi_v7_engine_register_mxfp8")
            and hasattr(self.lib, "kimi_v7_engine_mxfp8_resident_linear")
        )
        if self._has_resident_mxfp8_abi:
            self.lib.kimi_v7_engine_register_mxfp8.argtypes = [
                ctypes.c_void_p, c_u8_p, c_u8_p, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_register_mxfp8.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_mxfp8_resident_linear.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_mxfp8_resident_linear.restype = ctypes.c_int32

        self._has_resident_bf16_abi = (
            hasattr(self.lib, "kimi_v7_engine_register_bf16")
            and hasattr(self.lib, "kimi_v7_engine_bf16_resident_linear")
        )
        if self._has_resident_bf16_abi:
            self.lib.kimi_v7_engine_register_bf16.argtypes = [
                ctypes.c_void_p, c_u16_p, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_register_bf16.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_bf16_resident_linear.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_bf16_resident_linear.restype = ctypes.c_int32

        self._has_resident_kvb_abi = (
            hasattr(self.lib, "kimi_v7_engine_dsa_kvb_resident_qabs")
            and hasattr(self.lib, "kimi_v7_engine_dsa_kvb_resident_vout")
        )
        if self._has_resident_kvb_abi:
            self.lib.kimi_v7_engine_dsa_kvb_resident_qabs.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_dsa_kvb_resident_qabs.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_dsa_kvb_resident_vout.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_dsa_kvb_resident_vout.restype = ctypes.c_int32

        self._has_resident_stats_abi = hasattr(self.lib, "kimi_v7_engine_get_resident_stats")
        if self._has_resident_stats_abi:
            self.lib.kimi_v7_engine_get_resident_stats.argtypes = [
                ctypes.c_void_p, c_i64_p, c_i64_p, c_i64_p,
            ]
            self.lib.kimi_v7_engine_get_resident_stats.restype = ctypes.c_int32

        self._has_resident_kda_states_abi = hasattr(self.lib, "kimi_v7_engine_enable_resident_kda_states")
        if self._has_resident_kda_states_abi:
            self.lib.kimi_v7_engine_enable_resident_kda_states.argtypes = [ctypes.c_void_p]
            self.lib.kimi_v7_engine_enable_resident_kda_states.restype = ctypes.c_int32

        self._has_resident_situ_mlp_abi = hasattr(self.lib, "kimi_v7_engine_mxfp8_resident_situ_mlp")
        if self._has_resident_situ_mlp_abi:
            self.lib.kimi_v7_engine_mxfp8_resident_situ_mlp.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                c_f32_p,
                c_f32_p,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_mxfp8_resident_situ_mlp.restype = ctypes.c_int32

        # WMMA-v2 (TileK=128 + Split-K) / 局所 GPU 所有 1-Call 融合 KDA / DSA 融合射影 ABI (旧 .so 互換)
        self._has_wmma_mode_abi = hasattr(self.lib, "kimi_v7_engine_set_wmma_mode")
        if self._has_wmma_mode_abi:
            self.lib.kimi_v7_engine_set_wmma_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_engine_set_wmma_mode.restype = ctypes.c_int32

        self._has_fused_kda_abi = (
            hasattr(self.lib, "kimi_v7_engine_enable_kda_resident_layers")
            and hasattr(self.lib, "kimi_v7_engine_register_kda_layer_params")
            and hasattr(self.lib, "kimi_v7_engine_kda_layer_fused_step")
            and hasattr(self.lib, "kimi_v7_engine_kda_layer_fused_tree_step")
        )
        if self._has_fused_kda_abi:
            self.lib.kimi_v7_engine_enable_kda_resident_layers.argtypes = [
                ctypes.c_void_p, c_i32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_enable_kda_resident_layers.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_register_kda_layer_params.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,  # q
                ctypes.c_int32, ctypes.c_int32,  # k
                ctypes.c_int32, ctypes.c_int32,  # v
                ctypes.c_int32, ctypes.c_int32,  # f_a
                ctypes.c_int32, ctypes.c_int32,  # f_b
                ctypes.c_int32, ctypes.c_int32,  # b
                ctypes.c_int32, ctypes.c_int32,  # g
                ctypes.c_int32, ctypes.c_int32,  # o
                c_f32_p, c_f32_p, c_f32_p,       # q/k/v conv_w
                c_f32_p, c_f32_p, c_f32_p,       # o_norm_w, dt_bias, a_log_96
                ctypes.c_float,                  # gate_lower_bound (-5.0)
            ]
            self.lib.kimi_v7_engine_register_kda_layer_params.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_kda_layer_fused_step.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_kda_layer_fused_step.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_kda_layer_fused_tree_step.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(KisnTreeVerifyPlan), c_f32_p, c_f32_p,
            ]
            self.lib.kimi_v7_engine_kda_layer_fused_tree_step.restype = ctypes.c_int32

        self._has_fused_dsa_abi = (
            hasattr(self.lib, "kimi_v7_engine_register_dsa_layer_params")
            and hasattr(self.lib, "kimi_v7_engine_dsa_pre_attn_fused")
            and hasattr(self.lib, "kimi_v7_engine_dsa_post_attn_fused")
        )
        if self._has_fused_dsa_abi:
            self.lib.kimi_v7_engine_register_dsa_layer_params.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,  # q_a
                ctypes.c_int32, ctypes.c_int32,  # q_b
                ctypes.c_int32, ctypes.c_int32,  # kv_a
                ctypes.c_int32,                  # kv_b_bf16_wid
                ctypes.c_int32, ctypes.c_int32,  # wq_b
                ctypes.c_int32, ctypes.c_int32,  # wk
                ctypes.c_int32, ctypes.c_int32,  # weights_proj (kind=0 -> host fallback)
                ctypes.c_int32, ctypes.c_int32,  # g
                ctypes.c_int32, ctypes.c_int32,  # o
                c_f32_p, c_f32_p, c_f32_p, c_f32_p,  # qa_norm, kva_norm, ik_norm_w, ik_norm_b
            ]
            self.lib.kimi_v7_engine_register_dsa_layer_params.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_dsa_pre_attn_fused.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_dsa_pre_attn_fused.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_dsa_post_attn_fused.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_dsa_post_attn_fused.restype = ctypes.c_int32

        # Wave V3 ABI: GPU 常駐 FP32 / 1-Call 融合 MoE Spine / 局所 GPU 常駐 1-Call 融合 DSA (旧 .so 互換)
        self._has_resident_f32_gpu_abi = (
            hasattr(self.lib, "kimi_v7_engine_register_f32")
            and hasattr(self.lib, "kimi_v7_engine_f32_resident_linear")
        )
        if self._has_resident_f32_gpu_abi:
            self.lib.kimi_v7_engine_register_f32.argtypes = [
                ctypes.c_void_p, c_f32_p, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_register_f32.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_f32_resident_linear.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_f32_resident_linear.restype = ctypes.c_int32

        self._has_fused_moe_abi = (
            hasattr(self.lib, "kimi_v7_engine_register_moe_routed_norm")
            and hasattr(self.lib, "kimi_v7_engine_moe_pre_proj_fused")
            and hasattr(self.lib, "kimi_v7_engine_mxfp8_resident_situ_mlp_cached_cur")
            and hasattr(self.lib, "kimi_v7_engine_moe_post_proj_fused")
        )
        if self._has_fused_moe_abi:
            self.lib.kimi_v7_engine_register_moe_routed_norm.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_register_moe_routed_norm.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_moe_pre_proj_fused.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                c_f32_p, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_moe_pre_proj_fused.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_mxfp8_resident_situ_mlp_cached_cur.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_mxfp8_resident_situ_mlp_cached_cur.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_moe_post_proj_fused.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_moe_post_proj_fused.restype = ctypes.c_int32

        self._has_local_dsa_abi = (
            hasattr(self.lib, "kimi_v7_engine_enable_dsa_resident_layers")
            and hasattr(self.lib, "kimi_v7_engine_dsa_layer_fused_step")
            and hasattr(self.lib, "kimi_v7_engine_dsa_layer_fused_tree_step")
            and hasattr(self.lib, "kimi_v7_engine_dsa_record_indexer_only")
        )
        if self._has_local_dsa_abi:
            self.lib.kimi_v7_engine_enable_dsa_resident_layers.argtypes = [
                ctypes.c_void_p, c_i32_p, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_enable_dsa_resident_layers.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_dsa_layer_fused_step.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_dsa_layer_fused_step.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_dsa_layer_fused_tree_step.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(KisnTreeVerifyPlan),
                c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            ]
            self.lib.kimi_v7_engine_dsa_layer_fused_tree_step.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_dsa_record_indexer_only.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                c_f32_p, c_f32_p, c_f32_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_dsa_record_indexer_only.restype = ctypes.c_int32

        # GB10 オプトイン Spine 量子化・拡張統計・L2 永続化 ABI (旧 .so 互換のため hasattr ガード)
        self._has_resident_nvfp4_abi = (
            hasattr(self.lib, "kimi_v7_engine_register_nvfp4_from_mxfp8")
            and hasattr(self.lib, "kimi_v7_engine_nvfp4_resident_linear")
        )
        if self._has_resident_nvfp4_abi:
            self.lib.kimi_v7_engine_register_nvfp4_from_mxfp8.argtypes = [
                ctypes.c_void_p, c_u8_p, c_u8_p, ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_register_nvfp4_from_mxfp8.restype = ctypes.c_int32
            self.lib.kimi_v7_engine_nvfp4_resident_linear.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_nvfp4_resident_linear.restype = ctypes.c_int32

        self._has_resident_situ_mlp_ex_abi = hasattr(self.lib, "kimi_v7_engine_resident_situ_mlp_ex")
        if self._has_resident_situ_mlp_ex_abi:
            self.lib.kimi_v7_engine_resident_situ_mlp_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32,  # gate (kind, wid)
                ctypes.c_int32, ctypes.c_int32,  # up (kind, wid)
                ctypes.c_int32, ctypes.c_int32,  # down (kind, wid)
                c_f32_p, c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_v7_engine_resident_situ_mlp_ex.restype = ctypes.c_int32

        self._has_resident_situ_mlp_cached_cur_ex_abi = hasattr(
            self.lib, "kimi_v7_engine_resident_situ_mlp_cached_cur_ex"
        )
        if self._has_resident_situ_mlp_cached_cur_ex_abi:
            self.lib.kimi_v7_engine_resident_situ_mlp_cached_cur_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32,  # gate (kind, wid)
                ctypes.c_int32, ctypes.c_int32,  # up (kind, wid)
                ctypes.c_int32, ctypes.c_int32,  # down (kind, wid)
                ctypes.c_int32, ctypes.c_int32,  # n_tok, sync_stream
            ]
            self.lib.kimi_v7_engine_resident_situ_mlp_cached_cur_ex.restype = ctypes.c_int32

        self._has_gb10_l2_pin_abi = hasattr(self.lib, "kimi_v7_engine_enable_gb10_l2_pin")
        if self._has_gb10_l2_pin_abi:
            self.lib.kimi_v7_engine_enable_gb10_l2_pin.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.kimi_v7_engine_enable_gb10_l2_pin.restype = ctypes.c_int32

        # Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ ABI (GB10 等で `libkimi_v7_tp8_loop.so` と直結)
        self._has_single_loop_abi = (
            hasattr(self.lib, "kimi_fast_single_begin_step")
            and hasattr(self.lib, "kimi_fast_pin_single_loop_layer_norms")
            and hasattr(self.lib, "kimi_fast_pin_single_loop_output_norms")
            and hasattr(self.lib, "kimi_fast_register_single_loop_dense_mlp")
            and hasattr(self.lib, "kimi_fast_register_single_loop_moe_layer")
        )
        if self._has_single_loop_abi:
            c_i64_p = ctypes.POINTER(ctypes.c_int64)
            self.lib.kimi_fast_pin_single_loop_layer_norms.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                c_f32_p, c_f32_p, c_f32_p,
                c_f32_p, c_f32_p, c_f32_p,
                c_f32_p, ctypes.c_int32,
            ]
            self.lib.kimi_fast_pin_single_loop_layer_norms.restype = ctypes.c_int32
            self.lib.kimi_fast_pin_single_loop_output_norms.argtypes = [
                ctypes.c_void_p, c_f32_p, c_f32_p, c_f32_p,
            ]
            self.lib.kimi_fast_pin_single_loop_output_norms.restype = ctypes.c_int32
            self.lib.kimi_fast_register_single_loop_dense_mlp.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_fast_register_single_loop_dense_mlp.restype = ctypes.c_int32
            self.lib.kimi_fast_register_single_loop_moe_layer.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32,
            ]
            self.lib.kimi_fast_register_single_loop_moe_layer.restype = ctypes.c_int32
            if hasattr(self.lib, "kimi_fast_single_get_vram_bytes"):
                self.lib.kimi_fast_single_get_vram_bytes.argtypes = [ctypes.c_void_p, c_i64_p, c_i64_p]
                self.lib.kimi_fast_single_get_vram_bytes.restype = ctypes.c_int32

        self._has_resident_stats_ex_abi = hasattr(self.lib, "kimi_v7_engine_get_resident_stats_ex")
        if self._has_resident_stats_ex_abi:
            self.lib.kimi_v7_engine_get_resident_stats_ex.argtypes = [
                ctypes.c_void_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p,
            ]
            self.lib.kimi_v7_engine_get_resident_stats_ex.restype = ctypes.c_int32

        # VRAM / ホスト常駐重みマップ (safetensors reader を close したあとも名前で解決できるよう文字列キー保持)
        self._resident_int8_map: dict[str, tuple[int, int]] = {}     # weight_prefix -> (wid, out_dim)
        self._resident_nvfp4_map: dict[str, tuple[int, int]] = {}    # weight_prefix -> (wid, out_dim)
        self._resident_mxfp8_map: dict[str, tuple[int, int]] = {}    # weight_prefix -> (wid, out_dim)
        self._resident_bf16_map: dict[str, tuple[int, int]] = {}     # full tensor key (e.g. ...weight) -> (wid, out_dim)
        self._resident_f32_gpu_map: dict[str, tuple[int, int]] = {}  # full tensor key -> GPU FP32 (wid, out_dim)
        self._resident_f32_map: dict[str, np.ndarray] = {}           # full tensor key -> host FP32 [out_dim, in_dim]
        # マルチ GPU 局所常駐 KDA / DSA 同期用ピア一覧および登録済み融合層集合
        self._kda_peer_bridges: list["FastSpineBridge"] = []
        self._local_kda_layers: set[int] = set()
        self._local_dsa_layers: set[int] = set()
        self._fused_kda_layers: set[int] = set()
        self._fused_dsa_layers: dict[int, bool] = {}  # layer_idx -> has_gpu_weights_proj
        self._registered_moe_norm_layers: set[int] = set()

    def add_kda_peer_bridge(self, peer: "FastSpineBridge") -> None:
        """局所 KDA / DSA 状態を所有する二次 Spine GPU ブリッジを同期ピアへ登録する。
        `reset_cache` / `rollback` / `commit_tree_path` が自動的に全ピアへ波及する。"""
        if peer is not self and peer not in self._kda_peer_bridges:
            self._kda_peer_bridges.append(peer)

    def add_state_peer_bridge(self, peer: "FastSpineBridge") -> None:
        """`add_kda_peer_bridge` の別名 (ローカル KDA / DSA 双方の状態同期ピア登録)。"""
        self.add_kda_peer_bridge(peer)

    def close(self) -> None:
        if self.handle:
            self.lib.kimi_v7_engine_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "FastSpineBridge":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def reset_cache(self) -> None:
        self.lib.kimi_v7_engine_reset_cache(self.handle)
        for peer in self._kda_peer_bridges:
            peer.reset_cache()

    def get_device_info(self) -> dict[str, Any]:
        c_maj = ctypes.c_int32(0)
        c_min = ctypes.c_int32(0)
        c_free = ctypes.c_uint64(0)
        c_tot = ctypes.c_uint64(0)
        rc = self.lib.kimi_v7_engine_get_device_info(
            self.handle, ctypes.byref(c_maj), ctypes.byref(c_min), ctypes.byref(c_free), ctypes.byref(c_tot)
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_get_device_info failed rc={rc}")
        return {
            "sm": f"sm_{c_maj.value}{c_min.value}",
            "free_mib": round(c_free.value / kBytesPerMib, 1),
            "total_mib": round(c_tot.value / kBytesPerMib, 1),
        }

    def get_resident_stats(self) -> dict[str, int]:
        """当該 GPU エンジンへ常駐登録済みの MXFP8 / NVFP4 / BF16 / INT8 / FP32 VRAM バイト数テレメトリを返す。"""
        if self._has_resident_stats_ex_abi:
            c_mxfp8 = ctypes.c_int64(0)
            c_bf16 = ctypes.c_int64(0)
            c_int8 = ctypes.c_int64(0)
            c_f32 = ctypes.c_int64(0)
            c_nvfp4 = ctypes.c_int64(0)
            rc = self.lib.kimi_v7_engine_get_resident_stats_ex(
                self.handle,
                ctypes.byref(c_mxfp8),
                ctypes.byref(c_bf16),
                ctypes.byref(c_int8),
                ctypes.byref(c_f32),
                ctypes.byref(c_nvfp4),
            )
            if rc != 0:
                raise RuntimeError(f"kimi_v7_engine_get_resident_stats_ex failed rc={rc}")
            tot = int(c_mxfp8.value + c_bf16.value + c_int8.value + c_f32.value + c_nvfp4.value)
            return {
                "mxfp8_bytes": int(c_mxfp8.value),
                "bf16_bytes": int(c_bf16.value),
                "int8_bytes": int(c_int8.value),
                "f32_bytes": int(c_f32.value),
                "nvfp4_bytes": int(c_nvfp4.value),
                "total_bytes": tot,
            }
        if not self._has_resident_stats_abi:
            return {
                "mxfp8_bytes": 0,
                "bf16_bytes": 0,
                "int8_bytes": 0,
                "f32_bytes": 0,
                "nvfp4_bytes": 0,
                "total_bytes": 0,
            }
        c_mxfp8 = ctypes.c_int64(0)
        c_bf16 = ctypes.c_int64(0)
        c_int8 = ctypes.c_int64(0)
        rc = self.lib.kimi_v7_engine_get_resident_stats(
            self.handle, ctypes.byref(c_mxfp8), ctypes.byref(c_bf16), ctypes.byref(c_int8)
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_get_resident_stats failed rc={rc}")
        return {
            "mxfp8_bytes": int(c_mxfp8.value),
            "bf16_bytes": int(c_bf16.value),
            "int8_bytes": int(c_int8.value),
            "f32_bytes": 0,
            "nvfp4_bytes": 0,
            "total_bytes": int(c_mxfp8.value + c_bf16.value + c_int8.value),
        }

    def enable_gb10_l2_pin(self, pin_mib: int) -> bool:
        """オプトイン: GB10 (`sm >= 80`) の L2 永続化ウィンドウで活性バッファを最大 `pin_mib` MiB まで優先保持する。
        旧 `.so` や `pin_mib <= 0` では安全 no-op (`False`)、`sm_70` 等では C++ 側が安全 no-op (`0`) を返す。"""
        if not self._has_gb10_l2_pin_abi or int(pin_mib) <= 0:
            return False
        rc = int(self.lib.kimi_v7_engine_enable_gb10_l2_pin(self.handle, int(pin_mib)))
        return rc == 0

    def enable_resident_kda_states(self) -> bool:
        """オプトイン: KDA 69 層の `delta_s` + スナップショット (828 MiB) を主 GPU VRAM へ常駐移行する。
        空き不足 (`rc == -2`)、二次 GPU (`alloc_kv_kda_states=False`)、または旧 `.so` では False を返す。"""
        if not self._has_resident_kda_states_abi or not self.alloc_kv_kda_states:
            return False
        rc = int(self.lib.kimi_v7_engine_enable_resident_kda_states(self.handle))
        return rc == 0

    def _resolve_resident_weight_ref(self, weight_prefix: str) -> tuple[int, int]:
        """常駐登録済みの NVFP4 / MXFP8 / INT8-g128 / BF16 / GPU-FP32 行列を `(weight_kind, wid)` へ解決する。"""
        kind, wid, _ = self._resolve_resident_weight_ref_with_out(weight_prefix)
        return kind, wid

    def _resolve_resident_weight_ref_with_out(self, weight_prefix: str) -> tuple[int, int, int]:
        """常駐登録済みの NVFP4 / MXFP8 / INT8-g128 / BF16 / GPU-FP32 行列を `(weight_kind, wid, out_dim)` へ解決する。"""
        m_n4 = self._resident_nvfp4_map.get(weight_prefix)
        if m_n4 is not None:
            return kWeightKindNvfp4, int(m_n4[0]), int(m_n4[1])
        m_mx = self._resident_mxfp8_map.get(weight_prefix)
        if m_mx is not None:
            return kWeightKindMxfp8, int(m_mx[0]), int(m_mx[1])
        m_i8 = self._resident_int8_map.get(weight_prefix)
        if m_i8 is not None:
            return kWeightKindInt8, int(m_i8[0]), int(m_i8[1])
        w_key = f"{weight_prefix}.weight"
        m_bf = self._resident_bf16_map.get(w_key)
        if m_bf is not None:
            return kWeightKindBf16, int(m_bf[0]), int(m_bf[1])
        m_f32 = self._resident_f32_gpu_map.get(w_key)
        if m_f32 is not None:
            return kWeightKindF32, int(m_f32[0]), int(m_f32[1])
        return kWeightKindNone, -1, 0

    def enable_local_kda_resident_layers(self, layer_ids: list[int]) -> bool:
        """オプトイン: 当該 Spine GPU が担当する KDA 層 (~7 層 = ~136 MiB/GPU) のみをローカル VRAM 常駐化する。"""
        if not self._has_fused_kda_abi:
            return False
        if not layer_ids:
            return True
        arr = np.ascontiguousarray(layer_ids, dtype=np.int32)
        rc = int(
            self.lib.kimi_v7_engine_enable_kda_resident_layers(
                self.handle,
                ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_int32)),
                int(arr.size),
            )
        )
        if rc == 0:
            self._local_kda_layers.update(int(x) for x in layer_ids)
            return True
        return False

    def register_kda_fused_layer(
        self,
        layer_idx: int,
        attn_prefix: str,
        q_conv_w: np.ndarray,
        k_conv_w: np.ndarray,
        v_conv_w: np.ndarray,
        o_norm_w: np.ndarray,
        dt_bias: np.ndarray,
        a_log: np.ndarray,
        gate_lower_bound: float = kKdaGateLowerBound,
    ) -> bool:
        """1-Call 完全融合 KDA 層パラメータ (8 射影 + 6 不変小テンソル) を当該 GPU VRAM へ 1 回登録する。"""
        if not self._has_fused_kda_abi or int(layer_idx) not in self._local_kda_layers:
            return False
        qk, qw = self._resolve_resident_weight_ref(f"{attn_prefix}.q_proj")
        kk, kw = self._resolve_resident_weight_ref(f"{attn_prefix}.k_proj")
        vk, vw = self._resolve_resident_weight_ref(f"{attn_prefix}.v_proj")
        fak, faw = self._resolve_resident_weight_ref(f"{attn_prefix}.f_a_proj")
        fbk, fbw = self._resolve_resident_weight_ref(f"{attn_prefix}.f_b_proj")
        bk, bw = self._resolve_resident_weight_ref(f"{attn_prefix}.b_proj")
        gk, gw = self._resolve_resident_weight_ref(f"{attn_prefix}.g_proj")
        ok, ow = self._resolve_resident_weight_ref(f"{attn_prefix}.o_proj")
        if min(qk, kk, vk, fak, fbk, bk, gk, ok) <= kWeightKindNone:
            return False
        qc_c = np.ascontiguousarray(q_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        kc_c = np.ascontiguousarray(k_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        vc_c = np.ascontiguousarray(v_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        on_c = np.ascontiguousarray(o_norm_w.reshape(-1), dtype=np.float32)
        dt_c = np.ascontiguousarray(dt_bias.reshape(-1), dtype=np.float32)
        al_c = np.ascontiguousarray(a_log.reshape(-1)[:kNumHeads], dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_register_kda_layer_params(
                self.handle, int(layer_idx),
                qk, qw, kk, kw, vk, vw, fak, faw, fbk, fbw, bk, bw, gk, gw, ok, ow,
                ctypes.cast(qc_c.ctypes.data, c_f32_p),
                ctypes.cast(kc_c.ctypes.data, c_f32_p),
                ctypes.cast(vc_c.ctypes.data, c_f32_p),
                ctypes.cast(on_c.ctypes.data, c_f32_p),
                ctypes.cast(dt_c.ctypes.data, c_f32_p),
                ctypes.cast(al_c.ctypes.data, c_f32_p),
                ctypes.c_float(float(gate_lower_bound)),
            )
        )
        if rc == 0:
            self._fused_kda_layers.add(int(layer_idx))
            return True
        return False

    def has_fused_kda_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._fused_kda_layers

    def kda_layer_fused_step(self, layer_idx: int, x: np.ndarray, save_snapshot: bool = False) -> np.ndarray:
        """1-Call 完全融合 KDA ブロック (`q/k/v/f_a/f_b/b/g + g1/beta + conv1d + delta + o_proj`) を VRAM 内完結実行。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        out = np.empty((n_tok, kHiddenSize), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_kda_layer_fused_step(
                self.handle,
                int(layer_idx),
                ctypes.cast(x_c.ctypes.data, c_f32_p),
                ctypes.cast(out.ctypes.data, c_f32_p),
                n_tok,
                1 if save_snapshot else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_kda_layer_fused_step failed rc={rc} at layer {layer_idx}")
        return out

    def kda_layer_fused_tree_step(self, layer_idx: int, plan: KisnTreeVerifyPlan, x: np.ndarray) -> np.ndarray:
        """1-Call 完全融合 KDA Adaptive Tree 検証を VRAM 内完結実行する (中間 PCIe 往復ゼロ)。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        n_nodes = int(plan.n_nodes)
        out = np.empty((n_nodes, kHiddenSize), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_kda_layer_fused_tree_step(
                self.handle,
                int(layer_idx),
                ctypes.byref(plan),
                ctypes.cast(x_c.ctypes.data, c_f32_p),
                ctypes.cast(out.ctypes.data, c_f32_p),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_kda_layer_fused_tree_step failed rc={rc} at layer {layer_idx}")
        return out

    def register_dsa_fused_layer(
        self,
        layer_idx: int,
        attn_prefix: str,
        qa_norm_w: np.ndarray,
        kva_norm_w: np.ndarray,
        ik_norm_w: np.ndarray,
        ik_norm_b: np.ndarray,
    ) -> bool:
        """DSA 共有入力融合射影パラメータ (8 必須 + 任意 weights_proj + 4 小規模 norm) を VRAM 登録する。"""
        if not self._has_fused_dsa_abi:
            return False
        qak, qaw = self._resolve_resident_weight_ref(f"{attn_prefix}.q_a_proj")
        qbk, qbw = self._resolve_resident_weight_ref(f"{attn_prefix}.q_b_proj")
        kvak, kvaw = self._resolve_resident_weight_ref(f"{attn_prefix}.kv_a_proj_with_mqa")
        kvb_entry = self._resident_bf16_map.get(f"{attn_prefix}.kv_b_proj.weight")
        wqbk, wqbw = self._resolve_resident_weight_ref(f"{attn_prefix}.indexer.wq_b")
        wkk, wkw = self._resolve_resident_weight_ref(f"{attn_prefix}.indexer.wk")
        wpk, wpw = self._resolve_resident_weight_ref(f"{attn_prefix}.indexer.weights_proj")
        gk, gw = self._resolve_resident_weight_ref(f"{attn_prefix}.g_proj")
        ok, ow = self._resolve_resident_weight_ref(f"{attn_prefix}.o_proj")
        if kvb_entry is None or min(qak, qbk, kvak, wqbk, wkk, gk, ok) <= kWeightKindNone:
            return False
        qan_c = np.ascontiguousarray(qa_norm_w.reshape(-1), dtype=np.float32)
        kvan_c = np.ascontiguousarray(kva_norm_w.reshape(-1), dtype=np.float32)
        ikw_c = np.ascontiguousarray(ik_norm_w.reshape(-1), dtype=np.float32)
        ikb_c = np.ascontiguousarray(ik_norm_b.reshape(-1), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_register_dsa_layer_params(
                self.handle, int(layer_idx),
                qak, qaw, qbk, qbw, kvak, kvaw, int(kvb_entry[0]),
                wqbk, wqbw, wkk, wkw, wpk, wpw, gk, gw, ok, ow,
                ctypes.cast(qan_c.ctypes.data, c_f32_p),
                ctypes.cast(kvan_c.ctypes.data, c_f32_p),
                ctypes.cast(ikw_c.ctypes.data, c_f32_p),
                ctypes.cast(ikb_c.ctypes.data, c_f32_p),
            )
        )
        if rc == 0:
            self._fused_dsa_layers[int(layer_idx)] = wpk != kWeightKindNone
            return True
        return False

    def has_fused_dsa_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._fused_dsa_layers

    def dsa_pre_attn_fused(
        self, layer_idx: int, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """DSA 融合 Pre-Attention: 1 H2D(`x`) -> `q_cat/kv_cmpr/k_pe/iq/ik/(iw)` + `g_sig` VRAM 保持 -> 1 D2H。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        has_gpu_wp = self._fused_dsa_layers.get(int(layer_idx), False)
        q_cat = np.empty((n_tok, kNumHeads, kMlaKvLoraRank + kMlaQkRopeDim), dtype=np.float32)
        kv_cmpr = np.empty((n_tok, kMlaKvLoraRank), dtype=np.float32)
        k_pe = np.empty((n_tok, kMlaQkRopeDim), dtype=np.float32)
        iq = np.empty((n_tok, kIdxNumHeads, kIdxHeadDim), dtype=np.float32)
        ik = np.empty((n_tok, kIdxHeadDim), dtype=np.float32)
        iw: np.ndarray | None = np.empty((n_tok, kIdxNumHeads), dtype=np.float32) if has_gpu_wp else None
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        iw_ptr = ctypes.cast(iw.ctypes.data, c_f32_p) if iw is not None else ctypes.cast(0, c_f32_p)
        rc = int(
            self.lib.kimi_v7_engine_dsa_pre_attn_fused(
                self.handle, int(layer_idx),
                ctypes.cast(x_c.ctypes.data, c_f32_p),
                ctypes.cast(q_cat.ctypes.data, c_f32_p),
                ctypes.cast(kv_cmpr.ctypes.data, c_f32_p),
                ctypes.cast(k_pe.ctypes.data, c_f32_p),
                ctypes.cast(iq.ctypes.data, c_f32_p),
                ctypes.cast(ik.ctypes.data, c_f32_p),
                iw_ptr,
                n_tok,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_pre_attn_fused failed rc={rc} at layer {layer_idx}")
        return q_cat, kv_cmpr, k_pe, iq, ik, iw

    def dsa_post_attn_fused(self, layer_idx: int, ctx_lat: np.ndarray) -> np.ndarray:
        """DSA 融合 Post-Attention: 1 H2D(`ctx_lat`) -> `kvb_vout * cached_g_sig -> o_proj` -> 1 D2H(`attn_out`)。"""
        c_c = np.ascontiguousarray(ctx_lat, dtype=np.float32)
        n_tok = int(c_c.shape[0])
        out = np.empty((n_tok, kHiddenSize), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_dsa_post_attn_fused(
                self.handle, int(layer_idx),
                ctypes.cast(c_c.ctypes.data, c_f32_p),
                ctypes.cast(out.ctypes.data, c_f32_p),
                n_tok,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_post_attn_fused failed rc={rc} at layer {layer_idx}")
        return out

    # ---- Wave V3: 1-Call 融合 MoE Spine & 局所 GPU 常駐 1-Call 融合 DSA ----

    def register_moe_routed_norm(self, layer_idx: int, norm_w: np.ndarray) -> bool:
        """MoE 層の `routed_expert_norm.weight` (14 KiB/層) を GPU VRAM へ事前常駐登録する。"""
        if not self._has_fused_moe_abi:
            return False
        w_c = np.ascontiguousarray(norm_w.reshape(-1), dtype=np.float32)
        rc = int(
            self.lib.kimi_v7_engine_register_moe_routed_norm(
                self.handle,
                int(layer_idx),
                ctypes.cast(w_c.ctypes.data, ctypes.POINTER(ctypes.c_float)),
                int(w_c.size),
            )
        )
        if rc == 0:
            self._registered_moe_norm_layers.add(int(layer_idx))
            return True
        return False

    def can_fused_moe_layer(self, layer_prefix: str) -> bool:
        """当該 MoE 層の `routed_down / routed_up / shared_experts` が常駐融合実行可能かを判定する。"""
        if not self._has_fused_moe_abi:
            return False
        dk, _, _ = self._resolve_resident_weight_ref_with_out(f"{layer_prefix}.block_sparse_moe.routed_expert_down_proj")
        uk, _, _ = self._resolve_resident_weight_ref_with_out(f"{layer_prefix}.block_sparse_moe.routed_expert_up_proj")
        if dk <= kWeightKindNone or uk <= kWeightKindNone:
            return False
        p_sh = f"{layer_prefix}.block_sparse_moe.shared_experts"
        gk, _, _ = self._resolve_resident_weight_ref_with_out(f"{p_sh}.gate_proj")
        suk, _, _ = self._resolve_resident_weight_ref_with_out(f"{p_sh}.up_proj")
        sdk, _, _ = self._resolve_resident_weight_ref_with_out(f"{p_sh}.down_proj")
        if min(gk, suk, sdk) <= kWeightKindNone:
            return False
        if gk == kWeightKindMxfp8 and suk == kWeightKindMxfp8 and sdk == kWeightKindMxfp8:
            return True
        return self._has_resident_situ_mlp_cached_cur_ex_abi

    # ---- Wave V7.3 Track 1: 単一 GPU C++ 93 層シングルループ登録ヘルパ ----

    @property
    def has_single_loop_abi(self) -> bool:
        """`libkimi_v7_fast_engine.so` が単一 GPU C++ 93 層ループ ABI を備えるか返す。"""
        return bool(getattr(self, "_has_single_loop_abi", False))

    def register_single_loop_layer_norms(
        self,
        layer_idx: int,
        sa_res_norm: np.ndarray,
        sa_res_proj: np.ndarray,
        input_norm: np.ndarray,
        mlp_res_norm: np.ndarray,
        mlp_res_proj: np.ndarray,
        post_norm: np.ndarray,
        routed_expert_norm: np.ndarray | None = None,
    ) -> bool:
        """層 `layer_idx` の AttnRes / LayerNorm / `routed_expert_norm` を単一 GPU ループ用スラブへ登録する。"""
        if not self.has_single_loop_abi:
            return False
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        arrs = [
            np.ascontiguousarray(a.reshape(-1), dtype=np.float32)
            for a in (sa_res_norm, sa_res_proj, input_norm, mlp_res_norm, mlp_res_proj, post_norm)
        ]
        rn_c = (
            np.ascontiguousarray(routed_expert_norm.reshape(-1), dtype=np.float32)
            if routed_expert_norm is not None
            else None
        )
        rn_ptr = ctypes.cast(rn_c.ctypes.data, c_f32_p) if rn_c is not None else ctypes.cast(0, c_f32_p)
        rn_dim = int(rn_c.size) if rn_c is not None else 0
        rc = int(
            self.lib.kimi_fast_pin_single_loop_layer_norms(
                self.handle,
                int(layer_idx),
                ctypes.cast(arrs[0].ctypes.data, c_f32_p),
                ctypes.cast(arrs[1].ctypes.data, c_f32_p),
                ctypes.cast(arrs[2].ctypes.data, c_f32_p),
                ctypes.cast(arrs[3].ctypes.data, c_f32_p),
                ctypes.cast(arrs[4].ctypes.data, c_f32_p),
                ctypes.cast(arrs[5].ctypes.data, c_f32_p),
                rn_ptr,
                rn_dim,
            )
        )
        return rc == 0

    def register_single_loop_output_norms(
        self,
        output_res_norm: np.ndarray,
        output_res_proj: np.ndarray,
        final_norm: np.ndarray,
    ) -> bool:
        """出力ヘッド (`output_attn_res_norm`, `output_attn_res_proj`, `model.norm`) を GPU へ登録する。"""
        if not self.has_single_loop_abi:
            return False
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rn_c = np.ascontiguousarray(output_res_norm.reshape(-1), dtype=np.float32)
        rp_c = np.ascontiguousarray(output_res_proj.reshape(-1), dtype=np.float32)
        fn_c = np.ascontiguousarray(final_norm.reshape(-1), dtype=np.float32)
        rc = int(
            self.lib.kimi_fast_pin_single_loop_output_norms(
                self.handle,
                ctypes.cast(rn_c.ctypes.data, c_f32_p),
                ctypes.cast(rp_c.ctypes.data, c_f32_p),
                ctypes.cast(fn_c.ctypes.data, c_f32_p),
            )
        )
        return rc == 0

    def register_single_loop_dense_mlp(self, layer_idx: int, mlp_prefix: str) -> bool:
        """Layer 0 Dense SiTU-GLU MLP の常駐重み ID を単一 GPU ループへ紐付ける (追加 VRAM 0 B)。"""
        if not self.has_single_loop_abi:
            return False
        gk, gw = self._resolve_resident_weight_ref(f"{mlp_prefix}.gate_proj")
        uk, uw = self._resolve_resident_weight_ref(f"{mlp_prefix}.up_proj")
        dk, dw = self._resolve_resident_weight_ref(f"{mlp_prefix}.down_proj")
        if min(gk, uk, dk) <= kWeightKindNone:
            return False
        rc = int(
            self.lib.kimi_fast_register_single_loop_dense_mlp(
                self.handle, int(layer_idx), gk, gw, uk, uw, dk, dw
            )
        )
        return rc == 0

    def register_single_loop_moe_layer(self, layer_idx: int, moe_prefix: str) -> bool:
        """MoE 層の常駐重み ID 6 本を単一 GPU ループへ紐付ける (追加 VRAM 0 B)。"""
        if not self.has_single_loop_abi:
            return False
        gk, gw = self._resolve_resident_weight_ref(f"{moe_prefix}.gate")
        rdk, rdw = self._resolve_resident_weight_ref(f"{moe_prefix}.routed_expert_down_proj")
        ruk, ruw = self._resolve_resident_weight_ref(f"{moe_prefix}.routed_expert_up_proj")
        sgk, sgw = self._resolve_resident_weight_ref(f"{moe_prefix}.shared_experts.gate_proj")
        suk, suw = self._resolve_resident_weight_ref(f"{moe_prefix}.shared_experts.up_proj")
        sdk, sdw = self._resolve_resident_weight_ref(f"{moe_prefix}.shared_experts.down_proj")
        if min(gk, rdk, ruk, sgk, suk, sdk) <= kWeightKindNone:
            return False
        rc = int(
            self.lib.kimi_fast_register_single_loop_moe_layer(
                self.handle, int(layer_idx),
                gk, gw, rdk, rdw, ruk, ruw, sgk, sgw, suk, suw, sdk, sdw,
            )
        )
        return rc == 0

    def get_single_loop_vram_bytes(self) -> tuple[int, int]:
        """単一 GPU ループの `(state_bytes, norm_bytes)` を返す。"""
        if not self.has_single_loop_abi or not hasattr(self.lib, "kimi_fast_single_get_vram_bytes"):
            return (0, 0)
        st = ctypes.c_int64(0)
        nm = ctypes.c_int64(0)
        rc = int(self.lib.kimi_fast_single_get_vram_bytes(self.handle, ctypes.byref(st), ctypes.byref(nm)))
        if rc != 0:
            return (0, 0)
        return (int(st.value), int(nm.value))

    def moe_pre_proj_fused(
        self,
        cur: np.ndarray,
        gate_prefix: str,
        down_prefix: str,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """1-Call 融合 Pre-MoE: `cur` を 1 回だけ H2D して `d_moe_cur_buf` へ保持しつつ
        `gate(cur)` (GPU 常駐時) と `routed_expert_down_proj(cur)` を 1 パック D2H で取得する。"""
        cur_c = np.ascontiguousarray(cur, dtype=np.float32)
        n_tok = int(cur_c.shape[0])
        gk, gw, g_out = self._resolve_resident_weight_ref_with_out(gate_prefix)
        dk, dw, d_out = self._resolve_resident_weight_ref_with_out(down_prefix)
        if dk <= kWeightKindNone:
            raise RuntimeError(f"routed_expert_down_proj {down_prefix} is not resident on GPU {self.gpu_idx}")
        r_logits: np.ndarray | None = np.empty((n_tok, g_out), dtype=np.float32) if gk > kWeightKindNone else None
        x_lat = np.empty((n_tok, d_out), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        r_ptr = ctypes.cast(r_logits.ctypes.data, c_f32_p) if r_logits is not None else ctypes.cast(0, c_f32_p)
        rc = int(
            self.lib.kimi_v7_engine_moe_pre_proj_fused(
                self.handle,
                gk, gw, dk, dw,
                ctypes.cast(cur_c.ctypes.data, c_f32_p),
                r_ptr,
                ctypes.cast(x_lat.ctypes.data, c_f32_p),
                n_tok,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_moe_pre_proj_fused failed rc={rc} on {down_prefix}")
        return r_logits, x_lat

    def resident_shared_mlp_cached_cur(
        self,
        gate_prefix: str,
        up_prefix: str,
        down_prefix: str,
        n_tok: int,
        sync_stream: bool = False,
    ) -> None:
        """0-PCIe Shared-Expert SiTU-GLU MLP (MXFP8 / NVFP4 / INT8 等すべての常駐種別に対応):
        VRAM 保持済み `d_moe_cur_buf` を直読し `d_moe_shared_buf` へ書込む
        (H2D=0 B, D2H=0 B; `sync_stream=False` で非同期重複起動)。"""
        gk, gw, _ = self._resolve_resident_weight_ref_with_out(gate_prefix)
        uk, uw, _ = self._resolve_resident_weight_ref_with_out(up_prefix)
        dk, dw, _ = self._resolve_resident_weight_ref_with_out(down_prefix)
        if min(gk, uk, dk) <= kWeightKindNone:
            raise RuntimeError(f"Shared MLP weights not resident on GPU {self.gpu_idx}: {gate_prefix}")
        if gk == kWeightKindMxfp8 and uk == kWeightKindMxfp8 and dk == kWeightKindMxfp8:
            rc = int(
                self.lib.kimi_v7_engine_mxfp8_resident_situ_mlp_cached_cur(
                    self.handle, gw, uw, dw, int(n_tok), 1 if sync_stream else 0
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"kimi_v7_engine_mxfp8_resident_situ_mlp_cached_cur failed rc={rc} on {gate_prefix}"
                )
            return
        if not self._has_resident_situ_mlp_cached_cur_ex_abi:
            raise RuntimeError(
                f"kimi_v7_engine_resident_situ_mlp_cached_cur_ex ABI required for kinds=({gk},{uk},{dk}) on {gate_prefix}"
            )
        rc = int(
            self.lib.kimi_v7_engine_resident_situ_mlp_cached_cur_ex(
                self.handle, gk, gw, uk, uw, dk, dw, int(n_tok), 1 if sync_stream else 0
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"kimi_v7_engine_resident_situ_mlp_cached_cur_ex failed rc={rc} on {gate_prefix}"
            )

    def moe_shared_mlp_cached_cur_async(
        self,
        gate_prefix: str,
        up_prefix: str,
        down_prefix: str,
        n_tok: int,
    ) -> None:
        """`resident_shared_mlp_cached_cur(..., sync_stream=False)` の明示非同期エイリアス。"""
        self.resident_shared_mlp_cached_cur(gate_prefix, up_prefix, down_prefix, n_tok, sync_stream=False)

    def moe_post_proj_fused(
        self,
        y_lat: np.ndarray,
        up_prefix: str,
        routed_norm_w: np.ndarray,
        norm_layer_idx: int = -1,
        add_cached_shared: bool = True,
    ) -> np.ndarray:
        """1-Call 融合 Post-MoE: `y_lat` 1 H2D -> GPU RMSNorm -> `routed_up` -> GPU `+ d_moe_shared_buf` -> 1 D2H。"""
        yl_c = np.ascontiguousarray(y_lat, dtype=np.float32)
        n_tok = int(yl_c.shape[0])
        uk, uw, u_out = self._resolve_resident_weight_ref_with_out(up_prefix)
        if uk <= kWeightKindNone:
            raise RuntimeError(f"routed_expert_up_proj {up_prefix} is not resident on GPU {self.gpu_idx}")
        use_reg = int(norm_layer_idx) if int(norm_layer_idx) in self._registered_moe_norm_layers else -1
        nw_c = np.ascontiguousarray(routed_norm_w.reshape(-1), dtype=np.float32)
        out_ffn = np.empty((n_tok, u_out), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_moe_post_proj_fused(
                self.handle,
                uk, uw,
                ctypes.cast(yl_c.ctypes.data, c_f32_p),
                ctypes.cast(nw_c.ctypes.data, c_f32_p),
                use_reg,
                1 if add_cached_shared else 0,
                ctypes.cast(out_ffn.ctypes.data, c_f32_p),
                n_tok,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_moe_post_proj_fused failed rc={rc} on {up_prefix}")
        return out_ffn

    def enable_local_dsa_resident_layers(self, layer_ids: list[int], max_ctx_len: int) -> bool:
        """オプトイン: 当該 Spine GPU が担当する DSA 層 (2〜3 層 = ~13.5 MiB/GPU) の圧縮 FP16 KV をローカル所有する。"""
        if not self._has_local_dsa_abi:
            return False
        if not layer_ids:
            return True
        arr = np.ascontiguousarray(layer_ids, dtype=np.int32)
        rc = int(
            self.lib.kimi_v7_engine_enable_dsa_resident_layers(
                self.handle,
                ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_int32)),
                int(arr.size),
                int(max_ctx_len),
            )
        )
        if rc == 0:
            self._local_dsa_layers.update(int(x) for x in layer_ids)
            return True
        return False

    def has_local_fused_dsa_layer(self, layer_idx: int) -> bool:
        return (
            self._has_local_dsa_abi
            and int(layer_idx) in self._local_dsa_layers
            and int(layer_idx) in self._fused_dsa_layers
        )

    def dsa_layer_fused_step(
        self,
        layer_idx: int,
        x: np.ndarray,
        return_indexer: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """1-Call 完全融合 DSA 層 (Pre -> ローカル GPU MLA 注意 -> Post, `q_cat`/`ctx_lat` 往復ゼロ)。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        out = np.empty((n_tok, kHiddenSize), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        null_p = ctypes.cast(0, c_f32_p)
        iq: np.ndarray | None = None
        ik: np.ndarray | None = None
        iw: np.ndarray | None = None
        if return_indexer:
            iq = np.empty((n_tok, kIdxNumHeads, kIdxHeadDim), dtype=np.float32)
            ik = np.empty((n_tok, kIdxHeadDim), dtype=np.float32)
            if self._fused_dsa_layers.get(int(layer_idx), False):
                iw = np.empty((n_tok, kIdxNumHeads), dtype=np.float32)
        rc = int(
            self.lib.kimi_v7_engine_dsa_layer_fused_step(
                self.handle,
                int(layer_idx),
                ctypes.cast(x_c.ctypes.data, c_f32_p),
                ctypes.cast(out.ctypes.data, c_f32_p),
                ctypes.cast(iq.ctypes.data, c_f32_p) if iq is not None else null_p,
                ctypes.cast(ik.ctypes.data, c_f32_p) if ik is not None else null_p,
                ctypes.cast(iw.ctypes.data, c_f32_p) if iw is not None else null_p,
                n_tok,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_layer_fused_step failed rc={rc} at layer {layer_idx}")
        return out, iq, ik, iw

    def dsa_layer_fused_tree_step(
        self,
        layer_idx: int,
        plan: KisnTreeVerifyPlan,
        x: np.ndarray,
        return_indexer: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """1-Call 完全融合 DSA Adaptive Tree 検証 (`q_cat`/`ctx_lat` 往復ゼロ)。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        n_nodes = int(plan.n_nodes)
        out = np.empty((n_nodes, kHiddenSize), dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        null_p = ctypes.cast(0, c_f32_p)
        iq: np.ndarray | None = None
        ik: np.ndarray | None = None
        iw: np.ndarray | None = None
        if return_indexer:
            iq = np.empty((n_nodes, kIdxNumHeads, kIdxHeadDim), dtype=np.float32)
            ik = np.empty((n_nodes, kIdxHeadDim), dtype=np.float32)
            if self._fused_dsa_layers.get(int(layer_idx), False):
                iw = np.empty((n_nodes, kIdxNumHeads), dtype=np.float32)
        rc = int(
            self.lib.kimi_v7_engine_dsa_layer_fused_tree_step(
                self.handle,
                int(layer_idx),
                ctypes.byref(plan),
                ctypes.cast(x_c.ctypes.data, c_f32_p),
                ctypes.cast(out.ctypes.data, c_f32_p),
                ctypes.cast(iq.ctypes.data, c_f32_p) if iq is not None else null_p,
                ctypes.cast(ik.ctypes.data, c_f32_p) if ik is not None else null_p,
                ctypes.cast(iw.ctypes.data, c_f32_p) if iw is not None else null_p,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_layer_fused_tree_step failed rc={rc} at layer {layer_idx}")
        return out, iq, ik, iw

    def dsa_record_indexer_only(
        self,
        layer_idx: int,
        iq: np.ndarray,
        ik: np.ndarray,
        iw: np.ndarray,
        is_tree_step: bool = False,
        advance_ctx: bool = True,
    ) -> None:
        """直近 4 層 Multi-DSA Top-8 集約用 (`L83/L87/L91`) の軽量ホストメタデータ記録。"""
        if not self._has_local_dsa_abi:
            return
        iq_c = np.ascontiguousarray(iq, dtype=np.float32)
        ik_c = np.ascontiguousarray(ik, dtype=np.float32)
        iw_c = np.ascontiguousarray(iw, dtype=np.float32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.kimi_v7_engine_dsa_record_indexer_only(
                self.handle,
                int(layer_idx),
                ctypes.cast(iq_c.ctypes.data, c_f32_p),
                ctypes.cast(ik_c.ctypes.data, c_f32_p),
                ctypes.cast(iw_c.ctypes.data, c_f32_p),
                int(iq_c.shape[0]),
                1 if is_tree_step else 0,
                1 if advance_ctx else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_record_indexer_only failed rc={rc} at layer {layer_idx}")

    def resident_shared_mlp_f32(
        self,
        x: np.ndarray,
        reader: SafetensorsShardReader | None,
        gate_prefix: str,
        up_prefix: str,
        down_prefix: str,
        bypass_resident: bool = False,
    ) -> np.ndarray:
        """Fused Resident SiTU-GLU MLP (`y = down(situ_glu(gate(x), up(x)))`)。
        3 行列すべてが常駐登録済み (MXFP8 / NVFP4 / INT8 / BF16 / F32) の場合は 1 回の C ABI 呼び出しで
        GPU 上完結実行し、中間 `[T, 6144]` の PCIe 往復と 2 回の同期バリアを削減する。未登録時は 3 段階へ自動フォールバック。"""
        if not bypass_resident:
            gk, gw, _ = self._resolve_resident_weight_ref_with_out(gate_prefix)
            uk, uw, _ = self._resolve_resident_weight_ref_with_out(up_prefix)
            dk, dw, out_dim = self._resolve_resident_weight_ref_with_out(down_prefix)
            if min(gk, uk, dk) > kWeightKindNone:
                all_mxfp8 = (gk == kWeightKindMxfp8 and uk == kWeightKindMxfp8 and dk == kWeightKindMxfp8)
                if all_mxfp8 and self._has_resident_situ_mlp_abi:
                    x_c = np.ascontiguousarray(x, dtype=np.float32)
                    n_tok = int(x_c.shape[0])
                    y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                    rc = int(
                        self.lib.kimi_v7_engine_mxfp8_resident_situ_mlp(
                            self.handle,
                            gw,
                            uw,
                            dw,
                            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            n_tok,
                        )
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"kimi_v7_engine_mxfp8_resident_situ_mlp failed rc={rc} on {gate_prefix}"
                        )
                    return y_out
                if self._has_resident_situ_mlp_ex_abi:
                    x_c = np.ascontiguousarray(x, dtype=np.float32)
                    n_tok = int(x_c.shape[0])
                    y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                    rc = int(
                        self.lib.kimi_v7_engine_resident_situ_mlp_ex(
                            self.handle,
                            gk, gw, uk, uw, dk, dw,
                            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            n_tok,
                        )
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"kimi_v7_engine_resident_situ_mlp_ex failed rc={rc} on {gate_prefix}"
                        )
                    return y_out

        g = self.linear_f32(x, reader, gate_prefix, bypass_resident=bypass_resident)
        u = self.linear_f32(x, reader, up_prefix, bypass_resident=bypass_resident)
        return self.linear_f32(situ_glu(g, u), reader, down_prefix, bypass_resident=bypass_resident)

    def int8_swiglu_mlp_f32(
        self,
        x_f32: np.ndarray,
        gate_prefix: str,
        up_prefix: str,
        down_prefix: str,
    ) -> np.ndarray | None:
        """Opt-in (KIMI_V7_DSPARK_FUSED_INT8=1) DSpark 融合 INT8-g128 SwiGLU MLP。"""
        if not getattr(self, "_has_int8_swiglu_abi", False):
            return None
        rg = self._resident_int8_map.get(gate_prefix)
        ru = self._resident_int8_map.get(up_prefix)
        rd = self._resident_int8_map.get(down_prefix)
        if rg is None or ru is None or rd is None:
            return None
        x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        out_dim = int(rd[1])
        y_out = np.empty((n_tok, out_dim), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_int8_swiglu_mlp(
            self.handle,
            int(rg[0]),
            int(ru[0]),
            int(rd[0]),
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
        )
        if rc != 0:
            return None
        return y_out

    def int8_multi_linear_f32(
        self,
        x_f32: np.ndarray,
        prefixes: list[str],
    ) -> list[np.ndarray] | None:
        """Opt-in (KIMI_V7_DSPARK_FUSED_INT8=1) 同一入力に対する複数 INT8 線形層の 4-stream OOO 一括実行。"""
        if not getattr(self, "_has_int8_multi_abi", False) or not prefixes:
            return None
        wids: list[int] = []
        out_dims: list[int] = []
        for pfx in prefixes:
            r = self._resident_int8_map.get(pfx)
            if r is None:
                return None
            wids.append(int(r[0]))
            out_dims.append(int(r[1]))
        x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        total_out_floats = sum(n_tok * d for d in out_dims)
        y_flat = np.empty(total_out_floats, dtype=np.float32)
        c_wids = (ctypes.c_int32 * len(wids))(*wids)
        rc = self.lib.kimi_v7_engine_int8_multi_linear(
            self.handle,
            len(wids),
            c_wids,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
        )
        if rc != 0:
            return None
        outs: list[np.ndarray] = []
        off = 0
        for d in out_dims:
            cnt = n_tok * d
            outs.append(y_flat[off : off + cnt].reshape(n_tok, d))
            off += cnt
        return outs

    def register_resident_int8_bf16_weight(self, reader: SafetensorsShardReader, weight_prefix: str) -> bool:
        """オプトイン: BF16 行列を INT8-g128 量子化して GPU HBM2 へ常駐登録する (空き不足時は False で安全スキップ)。"""
        if weight_prefix in self._resident_int8_map:
            return True
        w_key = f"{weight_prefix}.weight"
        meta = reader.header.get(w_key)
        if meta is None or meta["dtype"] != "BF16" or len(meta["shape"]) != 2:
            return False
        out_dim, in_dim = int(meta["shape"][0]), int(meta["shape"][1])
        if (in_dim % kResidentInt8GroupSize) != 0:
            return False
        beg, end = meta["data_offsets"]
        w_u16 = np.frombuffer(
            reader._mm, dtype=np.uint16, count=(end - beg) // 2, offset=reader.data_base + beg
        ).reshape(out_dim, in_dim)
        # 注意: `w_u16.ctypes.data_as()` は NumPy 内部で循環参照を作り mmap の exported pointer を
        # GC まで残すため、`reader.close()` で `BufferError` を引き起こす。
        # ローカル変数 `w_u16` で同期 C 呼び出し中の生存を保証しつつ整数アドレス `w_u16.ctypes.data` を渡す。
        wid = int(
            self.lib.kimi_v7_engine_register_int8_g128_from_bf16(
                self.handle, ctypes.cast(w_u16.ctypes.data, ctypes.POINTER(ctypes.c_uint16)), out_dim, in_dim
            )
        )
        if wid < 0:
            return False
        self._resident_int8_map[weight_prefix] = (wid, out_dim)
        return True

    def register_resident_mxfp8_weight(self, reader: SafetensorsShardReader, prefix: str) -> bool:
        """オプトイン: 2D MXFP8 (`F8_E4M3` + block-32 `E8M0`) 重みを無変換のまま GPU VRAM へ常駐登録する。"""
        if not self._has_resident_mxfp8_abi:
            return False
        if prefix in self._resident_mxfp8_map:
            return True
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.weight_scale"
        meta = reader.header.get(w_key)
        if meta is None or meta["dtype"] != "F8_E4M3" or s_key not in reader.header or len(meta["shape"]) != 2:
            return False
        out_dim, in_dim = int(meta["shape"][0]), int(meta["shape"][1])
        if (in_dim % kMxfp8GroupSize) != 0:
            return False
        w_u8 = np.ascontiguousarray(reader.read_raw_u8(w_key), dtype=np.uint8)
        s_u8 = np.ascontiguousarray(reader.read_raw_u8(s_key), dtype=np.uint8)
        # `ctypes.cast(arr.ctypes.data, ...)` で循環参照を回避し、直後の `reader.close()` を安全完了させる
        wid = int(
            self.lib.kimi_v7_engine_register_mxfp8(
                self.handle,
                ctypes.cast(w_u8.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(s_u8.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                out_dim,
                in_dim,
            )
        )
        if wid < 0:
            return False
        self._resident_mxfp8_map[prefix] = (wid, out_dim)
        return True

    def register_resident_nvfp4_from_mxfp8_weight(self, reader: SafetensorsShardReader, prefix: str) -> bool:
        """GB10 Option B オプトイン: 2D MXFP8 (`F8_E4M3` + block-32 `E8M0`) 重みを登録時に
        NVFP4 block-16 (E2M1 + FP8 E4M3fn + 行単位 FP32 row_scale2) へ量子化して GPU VRAM へ常駐登録する。"""
        if not self._has_resident_nvfp4_abi:
            return False
        if prefix in self._resident_nvfp4_map:
            return True
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.weight_scale"
        meta = reader.header.get(w_key)
        if meta is None or meta["dtype"] != "F8_E4M3" or s_key not in reader.header or len(meta["shape"]) != 2:
            return False
        out_dim, in_dim = int(meta["shape"][0]), int(meta["shape"][1])
        if (in_dim % kMxfp8GroupSize) != 0:
            return False
        w_u8 = np.ascontiguousarray(reader.read_raw_u8(w_key), dtype=np.uint8)
        s_u8 = np.ascontiguousarray(reader.read_raw_u8(s_key), dtype=np.uint8)
        wid = int(
            self.lib.kimi_v7_engine_register_nvfp4_from_mxfp8(
                self.handle,
                ctypes.cast(w_u8.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(s_u8.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                out_dim,
                in_dim,
            )
        )
        if wid < 0:
            return False
        self._resident_nvfp4_map[prefix] = (wid, out_dim)
        return True

    def register_resident_bf16_weight(self, reader: SafetensorsShardReader, key: str) -> bool:
        """オプトイン: 2D/3D BF16 重み（通常線形および DSA `kv_b_proj.weight`）を GPU VRAM へ常駐登録する。
        `key` はフルテンソル名 (`...weight`) または prefix のどちらでも指定可能。"""
        if not self._has_resident_bf16_abi:
            return False
        w_key = key if key in reader.header else f"{key}.weight"
        if w_key in self._resident_bf16_map:
            return True
        meta = reader.header.get(w_key)
        if meta is None or meta["dtype"] != "BF16":
            return False
        shape = [int(d) for d in meta["shape"]]
        if len(shape) == 2:
            out_dim, in_dim = shape[0], shape[1]
        elif len(shape) == 3:
            # DSA kv_b_proj [96, 256, 512] -> [24576, 512] として連続レイアウトのままフラット登録
            out_dim, in_dim = shape[0] * shape[1], shape[2]
        else:
            return False
        beg, end = meta["data_offsets"]
        w_u16 = np.ascontiguousarray(
            np.frombuffer(reader._mm, dtype=np.uint16, count=(end - beg) // 2, offset=reader.data_base + beg),
            dtype=np.uint16,
        )
        wid = int(
            self.lib.kimi_v7_engine_register_bf16(
                self.handle,
                ctypes.cast(w_u16.ctypes.data, ctypes.POINTER(ctypes.c_uint16)),
                out_dim,
                in_dim,
            )
        )
        if wid < 0:
            return False
        self._resident_bf16_map[w_key] = (wid, out_dim)
        return True

    def register_resident_f32_weight(self, reader: SafetensorsShardReader, key: str) -> bool:
        """小規模 2D F32/F16 重み (ルータ `gate.weight` / `indexer.weights_proj` 等) を常駐保持し reader.close() を可能にする。
        GPU FP32 常駐 ABI が利用可能かつ空き VRAM 十分時は直接 GPU へピン留めし (1-Call 融合 Pre-MoE/DSA 統合 + ホスト RAM 節約)、
        空き不足や旧 `.so` では従来通りホスト FP32 配列へフォールバックする。"""
        w_key = key if key in reader.header else f"{key}.weight"
        if w_key in self._resident_f32_gpu_map or w_key in self._resident_f32_map:
            return True
        meta = reader.header.get(w_key)
        if meta is None or meta["dtype"] not in ("F32", "F16") or len(meta["shape"]) != 2:
            return False
        w_f32 = np.ascontiguousarray(reader.read_f32(w_key), dtype=np.float32)
        out_dim, in_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
        if self._has_resident_f32_gpu_abi:
            wid = int(
                self.lib.kimi_v7_engine_register_f32(
                    self.handle,
                    ctypes.cast(w_f32.ctypes.data, ctypes.POINTER(ctypes.c_float)),
                    out_dim,
                    in_dim,
                )
            )
            if wid >= 0:
                self._resident_f32_gpu_map[w_key] = (wid, out_dim)
                return True
        self._resident_f32_map[w_key] = w_f32
        return True

    def linear_f32(
        self,
        x: np.ndarray,
        reader: SafetensorsShardReader | None,
        weight_prefix: str,
        bypass_resident: bool = False,
    ) -> np.ndarray:
        """常駐キャッシュ (`INT8-g128` -> `MXFP8` -> `BF16` -> `F32`) または safetensors mmap で線形演算する。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        w_key = f"{weight_prefix}.weight"
        if not bypass_resident:
            # 0) VRAM 常駐 NVFP4 block-16 経路 (GB10 Option B オプトイン: 1.83x 省メモリ / 2x 帯域)
            res_nvfp4 = self._resident_nvfp4_map.get(weight_prefix)
            if res_nvfp4 is not None:
                wid, out_dim = res_nvfp4
                y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                rc = self.lib.kimi_v7_engine_nvfp4_resident_linear(
                    self.handle,
                    wid,
                    x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_nvfp4_resident_linear failed rc={rc} on {weight_prefix}")
                return y_out

            # 1) HBM2 常駐 INT8-g128 経路 (lm_head / DSpark / GB10 Option A 向け)
            res_int8 = self._resident_int8_map.get(weight_prefix)
            if res_int8 is not None:
                wid, out_dim = res_int8
                y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                rc = self.lib.kimi_v7_engine_int8_g128_linear(
                    self.handle,
                    wid,
                    x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_int8_g128_linear failed rc={rc} on {weight_prefix}")
                return y_out

            # 2) VRAM 常駐 MXFP8 経路 (93 層 Spine ゼロ転送実行)
            res_mxfp8 = self._resident_mxfp8_map.get(weight_prefix)
            if res_mxfp8 is not None:
                wid, out_dim = res_mxfp8
                y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                rc = self.lib.kimi_v7_engine_mxfp8_resident_linear(
                    self.handle,
                    wid,
                    x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_mxfp8_resident_linear failed rc={rc} on {weight_prefix}")
                return y_out

            # 3) VRAM 常駐 BF16 経路 (93 層 Spine ゼロ転送実行)
            res_bf16 = self._resident_bf16_map.get(w_key)
            if res_bf16 is not None:
                wid, out_dim = res_bf16
                y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                rc = self.lib.kimi_v7_engine_bf16_resident_linear(
                    self.handle,
                    wid,
                    x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_bf16_resident_linear failed rc={rc} on {weight_prefix}")
                return y_out

            # 4) VRAM 常駐 2D F32 経路 (ルータ gate.weight / indexer.weights_proj の GPU FP32 実行)
            res_f32_gpu = self._resident_f32_gpu_map.get(w_key)
            if res_f32_gpu is not None:
                wid, out_dim = res_f32_gpu
                y_out = np.empty((n_tok, out_dim), dtype=np.float32)
                c_f32_p = ctypes.POINTER(ctypes.c_float)
                rc = self.lib.kimi_v7_engine_f32_resident_linear(
                    self.handle,
                    wid,
                    ctypes.cast(x_c.ctypes.data, c_f32_p),
                    ctypes.cast(y_out.ctypes.data, c_f32_p),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_f32_resident_linear failed rc={rc} on {weight_prefix}")
                return y_out

            # 5) ホスト常駐 2D F32 経路 (GPU 未登録時の厳密 FP32 BLAS フォールバック)
            res_f32 = self._resident_f32_map.get(w_key)
            if res_f32 is not None:
                return x_c @ res_f32.T

        if reader is None:
            raise RuntimeError(
                f"Weight {weight_prefix} is not registered in resident cache on GPU {self.gpu_idx} and reader is None"
            )

        s_key = f"{weight_prefix}.weight_scale"
        meta = reader.header[w_key]
        dtype_str = meta["dtype"]
        out_dim, in_dim = int(meta["shape"][0]), int(meta["shape"][1])
        beg, end = meta["data_offsets"]

        if dtype_str == "F8_E4M3" and s_key in reader.header:
            w_u8 = reader.read_raw_u8(w_key)
            s_u8 = reader.read_raw_u8(s_key)
            y_out = np.empty((n_tok, out_dim), dtype=np.float32)
            rc = self.lib.kimi_v7_engine_mxfp8_linear(
                self.handle,
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.cast(w_u8.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(s_u8.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_tok, out_dim, in_dim,
            )
            if rc != 0:
                raise RuntimeError(f"kimi_v7_engine_mxfp8_linear failed rc={rc} on {w_key}")
            return y_out

        if dtype_str == "BF16":
            w_u16 = np.frombuffer(
                reader._mm, dtype=np.uint16, count=(end - beg) // 2, offset=reader.data_base + beg
            ).reshape(out_dim, in_dim)
            y_out = np.empty((n_tok, out_dim), dtype=np.float32)
            rc = self.lib.kimi_v7_engine_bf16_linear(
                self.handle,
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.cast(w_u16.ctypes.data, ctypes.POINTER(ctypes.c_uint16)),
                y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_tok, out_dim, in_dim,
            )
            if rc != 0:
                raise RuntimeError(f"kimi_v7_engine_bf16_linear failed rc={rc} on {w_key}")
            return y_out

        # 小規模 F32 テンソル (ルータ gate.weight 等) は BLAS 直実行
        w = reader.read_f32(w_key)
        return x_c @ w.T

    def linear_f32_gpu_ptr(
        self,
        x_f32: np.ndarray,
        weight_prefix: str,
    ) -> tuple[int, int, int, int] | None:
        """INT8-g128 常駐重み (`lm_head` 等) の出力を GPU VRAM (`d_y_buf`) へ残したまま非同期返却する。
        対応 ABI または常駐重みが無い場合は None を返し、呼び出し側で通常の CPU 経路へフォールバックする。"""
        if not getattr(self, "_has_int8_gpu_out_abi", False):
            return None
        res_int8 = self._resident_int8_map.get(weight_prefix)
        if res_int8 is None:
            return None
        wid, out_dim = res_int8
        x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
        n_tok = int(x_c.shape[0])
        d_y_ptr = ctypes.c_void_p(0)
        stream_ptr = ctypes.c_void_p(0)
        rc = int(
            self.lib.kimi_v7_engine_int8_g128_linear_to_gpu(
                self.handle,
                int(wid),
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_tok),
                ctypes.byref(d_y_ptr),
                ctypes.byref(stream_ptr),
            )
        )
        if rc != 0:
            return None
        return (int(d_y_ptr.value or 0), int(stream_ptr.value or 0), n_tok, int(out_dim))

    def copy_y_row_host(self, row_idx: int, out_dim: int) -> np.ndarray:
        """`linear_f32_gpu_ptr` の結果 `d_y_buf` から単一確定行 (`row_idx`, 640 KiB) のみ D2H 取得する。"""
        out = np.empty((int(out_dim),), dtype=np.float32)
        rc = int(
            self.lib.kimi_v7_engine_copy_y_row_host(
                self.handle,
                int(row_idx),
                int(out_dim),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_copy_y_row_host(row={row_idx}) failed rc={rc}")
        return out

    def has_single_finalize_to_lm_head_gpu_abi(self) -> bool:
        return bool(getattr(self, "_has_single_finalize_lm_gpu_abi", False))

    def single_finalize_to_lm_head_gpu(
        self,
        weight_prefix: str,
        *,
        last_token_only: bool = True,
        n_tok: int = 1,
    ) -> tuple[int, int, int, int] | None:
        """Wave V8 (Item 6): `d_single_h_cur -> AttnRes+RMSNorm -> INT8 lm_head -> d_y_buf` を
        単一 `compute_stream` 上で 0-D2H / 0-H2D / 0-CPU同期のまま直結実行する。"""
        if not self.has_single_finalize_to_lm_head_gpu_abi():
            return None
        res_int8 = self._resident_int8_map.get(weight_prefix)
        if res_int8 is None:
            return None
        wid, out_dim = res_int8
        d_y_ptr = ctypes.c_void_p(0)
        stream_ptr = ctypes.c_void_p(0)
        rc = int(
            self.lib.kimi_fast_single_finalize_to_lm_head_gpu(
                self.handle,
                int(wid),
                1 if last_token_only else 0,
                ctypes.byref(d_y_ptr),
                ctypes.byref(stream_ptr),
            )
        )
        if rc != 0:
            return None
        out_rows = 1 if last_token_only else int(n_tok)
        return (int(d_y_ptr.value or 0), int(stream_ptr.value or 0), out_rows, int(out_dim))

    def set_single_probe_layer(self, layer_idx: int) -> None:
        """Wave V8 (Item 4): 中間層プローブ退避対象層 (`-1` で無効, 例: `56` = L55 出力) を設定する。"""
        if not getattr(self, "_has_single_probe_abi", False):
            return
        rc = int(self.lib.kimi_fast_single_set_probe_layer(self.handle, int(layer_idx)))
        if rc != 0:
            raise RuntimeError(f"kimi_fast_single_set_probe_layer({layer_idx}) failed rc={rc}")

    def copy_single_probe_hidden_host(self, n_tok: int) -> np.ndarray:
        """Wave V8 (Item 4): 退避済み中間層隠れ状態 `[n_tok, 7168]` FP16 をホストへ読み出す。"""
        if not getattr(self, "_has_single_probe_abi", False):
            raise RuntimeError("Loaded libkimi_v7_fast_engine.so lacks single_probe ABI")
        out_u16 = np.empty((int(n_tok), kHiddenSize), dtype=np.uint16)
        rc = int(
            self.lib.kimi_fast_single_copy_probe_hidden_host(
                self.handle,
                out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                int(n_tok),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_fast_single_copy_probe_hidden_host(n_tok={n_tok}) failed rc={rc}")
        return out_u16.view(np.float16)

    def single_compact_nodes(self, keep_indices: list[int]) -> None:
        """Wave V8 (Item 4): 中間層 (L55) 早期ツリー枝刈り向けに GPU 側ノード状態をインプレース圧縮する。"""
        if not getattr(self, "_has_single_compact_abi", False):
            raise RuntimeError("Loaded libkimi_v7_fast_engine.so lacks single_compact_nodes ABI")
        arr = np.ascontiguousarray(keep_indices, dtype=np.int32)
        rc = int(
            self.lib.kimi_fast_single_compact_nodes(
                self.handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(arr.size),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_fast_single_compact_nodes(keep={keep_indices}) failed rc={rc}")

    def read_single_h_host(self, n_tok: int) -> np.ndarray:
        """単一 GPU 93 層ループの現在隠れ状態 `d_single_h_cur [n_tok, 7168]` FP32 をホストへ読出す。"""
        if not getattr(self, "_has_single_read_h_abi", False):
            raise RuntimeError("Loaded libkimi_v7_fast_engine.so lacks kimi_fast_single_read_h_host")
        out = np.empty((int(n_tok), kHiddenSize), dtype=np.float32)
        rc = int(
            self.lib.kimi_fast_single_read_h_host(
                self.handle,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_tok),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_fast_single_read_h_host(n_tok={n_tok}) failed rc={rc}")
        return out

    def bf16_linear_raw(self, x: np.ndarray, w_u16: np.ndarray) -> np.ndarray:
        """任意の BF16 行列 (`uint16[out_dim, in_dim]`) を GPU で高速演算する (DSpark 兼用)。"""
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        w_c = np.ascontiguousarray(w_u16, dtype=np.uint16)
        n_tok, in_dim = int(x_c.shape[0]), int(x_c.shape[1])
        out_dim = int(w_c.shape[0])
        y_out = np.empty((n_tok, out_dim), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_bf16_linear(
            self.handle,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok, out_dim, in_dim,
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_bf16_linear failed rc={rc} shape={w_c.shape}")
        return y_out

    def dsa_kvb_qabs(
        self,
        q_nope: np.ndarray,
        reader: SafetensorsShardReader | None,
        kvb_key: str,
        bypass_resident: bool = False,
    ) -> np.ndarray:
        """DSA `kv_b_proj.weight` (`[24576, 512]` BF16) を常駐またはストリーミング GPU 計算し `q_abs[T, 96, 512]` を返す。"""
        q_c = np.ascontiguousarray(q_nope, dtype=np.float32)
        n_tok = int(q_c.shape[0])
        if not bypass_resident and self._has_resident_kvb_abi:
            res_bf16 = self._resident_bf16_map.get(kvb_key)
            if res_bf16 is not None:
                wid, _out_dim = res_bf16
                out = np.empty((n_tok, kNumHeads, kMlaKvLoraRank), dtype=np.float32)
                rc = self.lib.kimi_v7_engine_dsa_kvb_resident_qabs(
                    self.handle,
                    wid,
                    q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_dsa_kvb_resident_qabs failed rc={rc} on {kvb_key}")
                return out

        if reader is None:
            raise RuntimeError(
                f"DSA kv_b weight {kvb_key} is not registered in resident cache on GPU {self.gpu_idx} and reader is None"
            )
        meta = reader.header[kvb_key]
        if meta["dtype"] != "BF16":
            kv_b = reader.read_f32(kvb_key).reshape(kNumHeads, kMlaQkNopeDim + kMlaVHeadDim, kMlaKvLoraRank)
            return np.matmul(q_nope.transpose(1, 0, 2), kv_b[:, :kMlaQkNopeDim, :]).transpose(1, 0, 2)
        beg, end = meta["data_offsets"]
        w_u16 = np.frombuffer(reader._mm, dtype=np.uint16, count=(end - beg) // 2, offset=reader.data_base + beg)
        out = np.empty((n_tok, kNumHeads, kMlaKvLoraRank), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_dsa_kvb_qabs(
            self.handle,
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(w_u16.ctypes.data, ctypes.POINTER(ctypes.c_uint16)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_kvb_qabs failed rc={rc} on {kvb_key}")
        return out

    def dsa_kvb_vout(
        self,
        ctx_lat: np.ndarray,
        reader: SafetensorsShardReader | None,
        kvb_key: str,
        bypass_resident: bool = False,
    ) -> np.ndarray:
        """DSA `kv_b_proj.weight` (`[24576, 512]` BF16) を常駐またはストリーミング GPU 計算し `v_out[T, 96, 128]` を返す。"""
        c_c = np.ascontiguousarray(ctx_lat, dtype=np.float32)
        n_tok = int(c_c.shape[0])
        if not bypass_resident and self._has_resident_kvb_abi:
            res_bf16 = self._resident_bf16_map.get(kvb_key)
            if res_bf16 is not None:
                wid, _out_dim = res_bf16
                out = np.empty((n_tok, kNumHeads, kMlaVHeadDim), dtype=np.float32)
                rc = self.lib.kimi_v7_engine_dsa_kvb_resident_vout(
                    self.handle,
                    wid,
                    c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok,
                )
                if rc != 0:
                    raise RuntimeError(f"kimi_v7_engine_dsa_kvb_resident_vout failed rc={rc} on {kvb_key}")
                return out

        if reader is None:
            raise RuntimeError(
                f"DSA kv_b weight {kvb_key} is not registered in resident cache on GPU {self.gpu_idx} and reader is None"
            )
        meta = reader.header[kvb_key]
        if meta["dtype"] != "BF16":
            kv_b = reader.read_f32(kvb_key).reshape(kNumHeads, kMlaQkNopeDim + kMlaVHeadDim, kMlaKvLoraRank)
            return np.matmul(ctx_lat.transpose(1, 0, 2), kv_b[:, kMlaQkNopeDim:, :].transpose(0, 2, 1)).transpose(1, 0, 2)
        beg, end = meta["data_offsets"]
        w_u16 = np.frombuffer(reader._mm, dtype=np.uint16, count=(end - beg) // 2, offset=reader.data_base + beg)
        out = np.empty((n_tok, kNumHeads, kMlaVHeadDim), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_dsa_kvb_vout(
            self.handle,
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(w_u16.ctypes.data, ctypes.POINTER(ctypes.c_uint16)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_kvb_vout failed rc={rc} on {kvb_key}")
        return out

    def kda_step(
        self,
        layer_idx: int,
        q_raw: np.ndarray,
        k_raw: np.ndarray,
        v_raw: np.ndarray,
        q_conv_w: np.ndarray,
        k_conv_w: np.ndarray,
        v_conv_w: np.ndarray,
        g1: np.ndarray,
        beta: np.ndarray,
        o_norm_w: np.ndarray,
        g2: np.ndarray,
        save_snapshot: bool = False,
    ) -> np.ndarray:
        n_tok = int(q_raw.shape[0])
        q_c = np.ascontiguousarray(q_raw, dtype=np.float32)
        k_c = np.ascontiguousarray(k_raw, dtype=np.float32)
        v_c = np.ascontiguousarray(v_raw, dtype=np.float32)
        qc_c = np.ascontiguousarray(q_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        kc_c = np.ascontiguousarray(k_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        vc_c = np.ascontiguousarray(v_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        g1_c = np.ascontiguousarray(g1, dtype=np.float32)
        b_c = np.ascontiguousarray(beta, dtype=np.float32)
        on_c = np.ascontiguousarray(o_norm_w.reshape(-1), dtype=np.float32)
        g2_c = np.ascontiguousarray(g2, dtype=np.float32)
        out_gated = np.empty((n_tok, kNumHeads * kKdaHeadDim), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_kda_step(
            self.handle,
            int(layer_idx),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            qc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            on_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_gated.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
            1 if save_snapshot else 0,
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_kda_step failed rc={rc} at layer {layer_idx}")
        return out_gated

    def dsa_step(
        self,
        layer_idx: int,
        q_cat: np.ndarray,
        kv_cmpr: np.ndarray,
        k_pe: np.ndarray,
        iq: np.ndarray,
        ik: np.ndarray,
        iw: np.ndarray,
        is_export_layer: bool,
        anchor_token_id: int,
    ) -> np.ndarray:
        n_tok = int(q_cat.shape[0])
        q_c = np.ascontiguousarray(q_cat, dtype=np.float32)
        kc_c = np.ascontiguousarray(kv_cmpr, dtype=np.float32)
        kp_c = np.ascontiguousarray(k_pe, dtype=np.float32)
        iq_c = np.ascontiguousarray(iq, dtype=np.float32)
        ik_c = np.ascontiguousarray(ik, dtype=np.float32)
        iw_c = np.ascontiguousarray(iw, dtype=np.float32)
        out_lat = np.empty((n_tok, kNumHeads, kMlaKvLoraRank), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_dsa_step(
            self.handle,
            int(layer_idx),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            iq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ik_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            iw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_lat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
            1 if is_export_layer else 0,
            int(anchor_token_id),
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_step failed rc={rc} at layer {layer_idx}")
        return out_lat

    def record_aux_hidden(self, aux_slot: int, h_f32: np.ndarray) -> None:
        h_c = np.ascontiguousarray(h_f32, dtype=np.float32)
        rc = self.lib.kimi_v7_engine_record_aux_hidden(
            self.handle, int(aux_slot), h_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(h_c.shape[0])
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_record_aux_hidden failed rc={rc} slot={aux_slot}")

    def rollback(self, target_ctx_len: int, new_anchor_token_id: int = -1) -> None:
        rc = self.lib.kimi_v7_engine_rollback(self.handle, int(target_ctx_len), int(new_anchor_token_id))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_rollback failed rc={rc} target_ctx={target_ctx_len}")
        for peer in self._kda_peer_bridges:
            peer.rollback(target_ctx_len, new_anchor_token_id)

    def get_dspark_export(self) -> tuple[KisnDsparkTargetExportView, list[int]]:
        view = KisnDsparkTargetExportView()
        rc = self.lib.kimi_v7_engine_get_dspark_export(self.handle, ctypes.byref(view))
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_get_dspark_export failed rc={rc}")
        buf = (ctypes.c_int32 * kDsparkMaxSelectedPages)()
        n_pages = self.lib.kimi_v7_engine_copy_top_pages_host(self.handle, buf, kDsparkMaxSelectedPages)
        pages = [int(buf[i]) for i in range(max(0, n_pages))]
        return view, pages

    def copy_aux_hidden_host(self, tok_index: int) -> np.ndarray:
        """GPU 上の `d_aux_hidden[tok_index]` を `[5, 7168]` FP32 へ読み出す。"""
        out = np.empty((5, kHiddenSize), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_copy_aux_hidden_host(
            self.handle, int(tok_index), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_copy_aux_hidden_host failed rc={rc} tok_index={tok_index}")
        return out

    def kda_tree_step(
        self,
        layer_idx: int,
        plan: KisnTreeVerifyPlan,
        q_raw: np.ndarray,
        k_raw: np.ndarray,
        v_raw: np.ndarray,
        q_conv_w: np.ndarray,
        k_conv_w: np.ndarray,
        v_conv_w: np.ndarray,
        g1: np.ndarray,
        beta: np.ndarray,
        o_norm_w: np.ndarray,
        g2: np.ndarray,
    ) -> np.ndarray:
        n_nodes = int(plan.n_nodes)
        q_c = np.ascontiguousarray(q_raw, dtype=np.float32)
        k_c = np.ascontiguousarray(k_raw, dtype=np.float32)
        v_c = np.ascontiguousarray(v_raw, dtype=np.float32)
        qc_c = np.ascontiguousarray(q_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        kc_c = np.ascontiguousarray(k_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        vc_c = np.ascontiguousarray(v_conv_w.reshape(kNumHeads * kKdaHeadDim, kKdaConvKernel), dtype=np.float32)
        g1_c = np.ascontiguousarray(g1, dtype=np.float32)
        b_c = np.ascontiguousarray(beta, dtype=np.float32)
        on_c = np.ascontiguousarray(o_norm_w.reshape(-1), dtype=np.float32)
        g2_c = np.ascontiguousarray(g2, dtype=np.float32)
        out_gated = np.empty((n_nodes, kNumHeads * kKdaHeadDim), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_kda_tree_step(
            self.handle,
            int(layer_idx),
            ctypes.byref(plan),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            qc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            on_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_gated.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_kda_tree_step failed rc={rc} at layer {layer_idx}")
        return out_gated

    def dsa_tree_step(
        self,
        layer_idx: int,
        plan: KisnTreeVerifyPlan,
        q_cat: np.ndarray,
        kv_cmpr: np.ndarray,
        k_pe: np.ndarray,
        iq: np.ndarray,
        ik: np.ndarray,
        iw: np.ndarray,
        is_export_layer: bool,
    ) -> np.ndarray:
        n_nodes = int(plan.n_nodes)
        q_c = np.ascontiguousarray(q_cat, dtype=np.float32)
        kc_c = np.ascontiguousarray(kv_cmpr, dtype=np.float32)
        kp_c = np.ascontiguousarray(k_pe, dtype=np.float32)
        iq_c = np.ascontiguousarray(iq, dtype=np.float32)
        ik_c = np.ascontiguousarray(ik, dtype=np.float32)
        iw_c = np.ascontiguousarray(iw, dtype=np.float32)
        out_lat = np.empty((n_nodes, kNumHeads, kMlaKvLoraRank), dtype=np.float32)
        rc = self.lib.kimi_v7_engine_dsa_tree_step(
            self.handle,
            int(layer_idx),
            ctypes.byref(plan),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            iq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ik_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            iw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_lat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1 if is_export_layer else 0,
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_dsa_tree_step failed rc={rc} at layer {layer_idx}")
        return out_lat

    def commit_tree_path(self, winner_nodes: list[int], new_anchor_token_id: int = -1) -> None:
        cplan = build_tree_commit_plan(winner_nodes)
        rc = self.lib.kimi_v7_engine_commit_tree_path(
            self.handle, ctypes.byref(cplan), int(new_anchor_token_id)
        )
        if rc != 0:
            raise RuntimeError(f"kimi_v7_engine_commit_tree_path failed rc={rc} winner={winner_nodes}")
        for peer in self._kda_peer_bridges:
            peer.commit_tree_path(winner_nodes, new_anchor_token_id)

    def commit_tree_path_split(
        self,
        split_layer: int,
        pre_winner_nodes: list[int],
        post_winner_nodes: list[int],
        new_anchor_token_id: int = -1,
    ) -> None:
        """Wave V8 (Item 4): `il <= split_layer` は元ツリー添字、`il > split_layer` は圧縮後添字で厳密 KV コミットする。"""
        if not getattr(self, "_has_commit_tree_split_abi", False):
            raise RuntimeError("Loaded libkimi_v7_fast_engine.so lacks commit_tree_path_split ABI")
        pre_c = build_tree_commit_plan(pre_winner_nodes)
        post_c = build_tree_commit_plan(post_winner_nodes)
        rc = int(
            self.lib.kimi_v7_engine_commit_tree_path_split(
                self.handle,
                int(split_layer),
                ctypes.byref(pre_c),
                ctypes.byref(post_c),
                int(new_anchor_token_id),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"kimi_v7_engine_commit_tree_path_split failed rc={rc} split={split_layer} "
                f"pre={pre_winner_nodes} post={post_winner_nodes}"
            )
        for peer in self._kda_peer_bridges:
            peer.commit_tree_path_split(split_layer, pre_winner_nodes, post_winner_nodes, new_anchor_token_id)


class KimiV7FastRunner:
    """Kimi-K3.1-Pro (2.78T) V7 高速増分推論ランナー（単一／複数 GPU 常駐 Spine + MoE 統合）。"""

    def __init__(
        self,
        store_root: Path = kDefaultStoreRoot,
        fast_lib_path: Path = kDefaultFastEngineLibPath,
        moe_lib_path: Path = kDefaultMoeLibPath,
        m_active: int = 256,
        max_ctx_len: int = kDefaultMaxCtxLen,
        io_threads: int = 12,
        gpu_idx: int = 0,
        moe_gpu_idx: int | None = None,
        moe_gpu_indices: list[int] | None = None,
        dspark_gpu_idx: int | None = None,
        aux_spine_gpu_idx: int | None = None,
        enable_lock_file: bool = False,
        max_unique_experts: int = 128,
        resident_lm_head_int8: bool = False,
        overlap_shared_moe: bool = False,
        spec_prefetch: bool = False,
        preattn_prefetch: bool = False,
        moe_evict_pagecache: bool = False,
        spine_gpu_indices: list[int] | None = None,
        resident_spine: bool = False,
        spine_min_free_mib: int = kDefaultSpineMinFreeMib,
        moe_min_free_mib: int = 0,
        nozo_active_experts: int = kActiveExpertsTopK,
        nozo_cache_bias: float = 0.0,
        nozo_max_cold_experts_per_layer: int = -1,
        nozo_layer_m_schedule: dict[int, int] | str | None = None,
        nozo_cold_anchor_only: bool = False,
        nozo_cold_score_margin: float = 0.0,
        spine_bf16_as_int8: bool = False,
        spine_mxfp8_as_nvfp4: bool = False,
        spine_quant_profile: str = "balanced",
        gb10_l2_pin_mib: int = 0,
        spine_tp8: bool = False,
        spine_tp8_lib_path: Path = kDefaultSpineTp8LibPath,
        tp8_spine_quant_profile: str = "none",
        tp8_c_loop: bool = False,
        tp8_c_loop_lib_path: Path | None = None,
        single_gpu_c_loop: bool = False,
    ) -> None:
        self.store_root = store_root
        self.spine_dir = store_root / "spine"
        self.moe_dir = store_root / "moe"
        self.global_path = self.spine_dir / "global_spine.safetensors"
        self.m_active = int(m_active)
        self._max_ctx_len = int(max_ctx_len)
        if not (1 <= int(nozo_active_experts) <= kActiveExpertsTopK):
            raise ValueError(f"nozo_active_experts must be in [1, {kActiveExpertsTopK}], got {nozo_active_experts}")
        if float(nozo_cache_bias) < 0.0:
            raise ValueError(f"nozo_cache_bias must be >= 0.0, got {nozo_cache_bias}")
        if float(nozo_cold_score_margin) < 0.0:
            raise ValueError(f"nozo_cold_score_margin must be >= 0.0, got {nozo_cold_score_margin}")
        prof_norm = str(spine_quant_profile).strip().lower()
        if prof_norm not in kValidSpineQuantProfiles:
            raise ValueError(
                f"spine_quant_profile must be one of {kValidSpineQuantProfiles}, got {spine_quant_profile!r}"
            )
        if int(gb10_l2_pin_mib) < 0:
            raise ValueError(f"gb10_l2_pin_mib must be >= 0, got {gb10_l2_pin_mib}")
        self.spine_bf16_as_int8 = bool(spine_bf16_as_int8)
        self.spine_mxfp8_as_nvfp4 = bool(spine_mxfp8_as_nvfp4)
        self.spine_quant_profile = prof_norm
        self.gb10_l2_pin_mib = int(gb10_l2_pin_mib)
        self.gb10_l2_pin_enabled = False
        self.nozo_active_experts = int(nozo_active_experts)
        self.nozo_cache_bias = float(nozo_cache_bias)
        self.nozo_max_cold_experts_per_layer = int(nozo_max_cold_experts_per_layer)
        self.nozo_cold_anchor_only = bool(nozo_cold_anchor_only)
        self.nozo_cold_score_margin = float(nozo_cold_score_margin)
        if isinstance(nozo_layer_m_schedule, str):
            self.nozo_layer_m_schedule: dict[int, int] = parse_nozo_layer_m_schedule(nozo_layer_m_schedule)
        elif nozo_layer_m_schedule is not None:
            self.nozo_layer_m_schedule = {int(k): int(v) for k, v in nozo_layer_m_schedule.items()}
        else:
            self.nozo_layer_m_schedule = {}
        self._forward_step_count = 0
        if spine_gpu_indices:
            self.spine_gpu_indices = [int(x) for x in spine_gpu_indices]
        else:
            self.spine_gpu_indices = [int(gpu_idx)]
        self.spine_gpu_idx = self.spine_gpu_indices[0]
        self.spine_tp8 = bool(spine_tp8)
        self.spine_tp8_lib_path = Path(spine_tp8_lib_path)
        tp8_qprof_norm = str(tp8_spine_quant_profile or "none").strip().lower()
        if tp8_qprof_norm not in kValidTp8SpineQuantProfiles:
            raise ValueError(
                f"tp8_spine_quant_profile must be one of {kValidTp8SpineQuantProfiles}, got {tp8_spine_quant_profile!r}"
            )
        self.tp8_spine_quant_profile = tp8_qprof_norm
        self.tp8_c_loop = bool(tp8_c_loop)
        self.single_gpu_c_loop = bool(single_gpu_c_loop)
        self.tp8_c_loop_lib_path = Path(tp8_c_loop_lib_path) if tp8_c_loop_lib_path is not None else kDefaultTp8LoopLibPath
        self._tp8_c_loop: Any = None
        self._tp8_c_loop_scout_buf: Any = None
        self.resident_spine = bool(resident_spine or self.spine_tp8)
        self.spine_min_free_mib = int(spine_min_free_mib)
        if moe_gpu_indices:
            self.moe_gpu_indices = [int(x) for x in moe_gpu_indices]
        else:
            self.moe_gpu_indices = [int(gpu_idx if moe_gpu_idx is None else moe_gpu_idx)]
        self.moe_gpu_idx = self.moe_gpu_indices[0]
        self.dspark_gpu_idx = self.spine_gpu_idx if dspark_gpu_idx is None else int(dspark_gpu_idx)
        self.aux_spine_gpu_idx = None if aux_spine_gpu_idx is None else int(aux_spine_gpu_idx)
        self.overlap_shared_moe = bool(overlap_shared_moe)
        self.spec_prefetch = bool(spec_prefetch)
        self.preattn_prefetch = bool(preattn_prefetch)
        self.moe_evict_pagecache = bool(moe_evict_pagecache)

        # N GPU Spine 構成:
        #   - Wave V4 (`spine_tp8=True`): 独立 `Tp8SpineBridge` (1/N フルメッシュ TP) を `self.tp8` / `self.fast` として所有し、
        #     `dspark_gpu_idx` 上には `lm_head` + `OfficialDSparkDrafter` 専用のスリム `FastSpineBridge` (0 Spine 層) のみ確保する。
        #   - Wave V1–V3 (`spine_tp8=False`, 既定): 従来の `FastSpineBridge` 経路を 100% 無変更で維持する。
        self.tp8: Any = None
        self.spine_bridges: list[FastSpineBridge] = []
        self.aux_spine_fast: FastSpineBridge | None = None
        self._spine_executor: ThreadPoolExecutor | None = None
        self._owns_dspark_fast = False
        self.dspark_fast: FastSpineBridge | None = None
        self._layer_owner: list[int] = []
        self._tp8_r_logits_buf: np.ndarray | None = None
        self._tp8_x_lat_buf: np.ndarray | None = None
        self._tp8_h_normed_buf: np.ndarray | None = None
        try:
            if self.spine_tp8:
                from kimi_v7_spine_tp8_bridge import Tp8SpineBridge, kTp8MaxStepTokens

                self.tp8 = Tp8SpineBridge(
                    self.spine_tp8_lib_path,
                    gpu_indices=self.spine_gpu_indices,
                    max_ctx_len=max_ctx_len,
                    min_free_mib=self.spine_min_free_mib,
                    spine_quant_profile=self.tp8_spine_quant_profile,
                )
                self.fast = self.tp8
                # DSpark + lm_head 専用スリムブリッジ (GPU アーキテクチャ非依存: 3090 でも 9/10/11 基目の V100 でも動作)
                self.dspark_fast = FastSpineBridge(
                    fast_lib_path,
                    gpu_idx=self.dspark_gpu_idx,
                    max_ctx_len=kSlimAuxMaxCtxLen,
                    enable_lock_file=False,
                    min_free_mib=self.spine_min_free_mib,
                    alloc_streaming_slots=True,
                    alloc_kv_kda_states=False,
                )
                self._owns_dspark_fast = True
                # 層毎の Python 配列再確保を避けるための再利用連続バッファ
                self._tp8_r_logits_buf = np.empty((kTp8MaxStepTokens, kNumExpertsTotal), dtype=np.float32)
                self._tp8_x_lat_buf = np.empty((kTp8MaxStepTokens, kLatentDim), dtype=np.float32)
                self._tp8_h_normed_buf = np.empty((kTp8MaxStepTokens, kHiddenSize), dtype=np.float32)
            else:
                for b_idx, gidx in enumerate(self.spine_gpu_indices):
                    is_primary = b_idx == 0
                    need_streaming = is_primary or (not self.resident_spine) or (gidx == self.dspark_gpu_idx)
                    bridge = FastSpineBridge(
                        fast_lib_path,
                        gpu_idx=gidx,
                        max_ctx_len=max_ctx_len if is_primary else kSlimAuxMaxCtxLen,
                        enable_lock_file=enable_lock_file if is_primary else False,
                        min_free_mib=self.spine_min_free_mib,
                        alloc_streaming_slots=need_streaming,
                        alloc_kv_kda_states=is_primary,
                    )
                    self.spine_bridges.append(bridge)
                self.fast = self.spine_bridges[0]
                self._layer_owner = compute_spine_layer_owners(len(self.spine_bridges), kNumLayersTotal)

                # 既存オプトイン 2-GPU 並列ストリーミング Spine (単一主 Spine GPU + 補助 GPU 構成との完全後方互換)
                if (
                    len(self.spine_bridges) == 1
                    and self.aux_spine_gpu_idx is not None
                    and self.aux_spine_gpu_idx != self.spine_gpu_idx
                ):
                    self.aux_spine_fast = FastSpineBridge(
                        fast_lib_path,
                        gpu_idx=self.aux_spine_gpu_idx,
                        max_ctx_len=kSlimAuxMaxCtxLen,
                        enable_lock_file=False,
                        min_free_mib=self.spine_min_free_mib,
                        alloc_streaming_slots=True,
                        alloc_kv_kda_states=False,
                    )
                    self._spine_executor = ThreadPoolExecutor(max_workers=1)

                # DSpark + lm_head GPU: 既存 Spine ブリッジに同一 GPU があれば共有し重複確保を防止
                matched_dspark = next((b for b in self.spine_bridges if b.gpu_idx == self.dspark_gpu_idx), None)
                if matched_dspark is not None:
                    self.dspark_fast = matched_dspark
                    self._owns_dspark_fast = False
                else:
                    self.dspark_fast = FastSpineBridge(
                        fast_lib_path,
                        gpu_idx=self.dspark_gpu_idx,
                        max_ctx_len=kSlimAuxMaxCtxLen,
                        enable_lock_file=False,
                        min_free_mib=self.spine_min_free_mib,
                        alloc_streaming_slots=True,
                        alloc_kv_kda_states=False,
                    )
                    self._owns_dspark_fast = True

            # 単一または複数 GPU MoE プール (1 GPU 時は 128->96->64、複数 GPU 時は各 GPU へ均等分割)
            self.moe = MultiGpuMoePool(
                moe_lib_path,
                gpu_indices=self.moe_gpu_indices,
                max_unique_per_gpu=max_unique_experts,
                io_threads=io_threads,
                moe_dir=self.moe_dir,
                min_free_mib=int(moe_min_free_mib),
            )
        except Exception:
            if self._spine_executor is not None:
                self._spine_executor.shutdown(wait=True)
                self._spine_executor = None
            if self.aux_spine_fast is not None:
                self.aux_spine_fast.close()
                self.aux_spine_fast = None
            if self._owns_dspark_fast and self.dspark_fast is not None:
                self.dspark_fast.close()
                self.dspark_fast = None
            if self.tp8 is not None:
                self.tp8.close()
                self.tp8 = None
            for b in self.spine_bridges:
                b.close()
            self.spine_bridges.clear()
            raise

        self._global_reader = SafetensorsShardReader(self.global_path)
        self._layer_readers: dict[int, SafetensorsShardReader] = {}
        # 小規模 1D/Conv1d/Norm/ResProj テンソルのホスト FP32 キャッシュ (全 93 層計 ~40 MiB、reader.close() 後も参照可)
        self._small_f32_cache: dict[str, np.ndarray] = {}
        self._pinned_layers: set[int] = set()
        self.resident_spine_summary: dict[str, Any] = {}
        self._prev_layer_exps: dict[int, np.ndarray] = {}
        self._moe_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1) if (self.overlap_shared_moe and not self.spine_tp8) else None
        )
        self.lm_head_resident_int8 = False
        self.kda_states_resident = False
        self.kda_local_fused = False
        self.fused_kda_layers_count = 0
        self.fused_dsa_layers_count = 0
        if resident_lm_head_int8:
            self.lm_head_resident_int8 = self.dspark_fast.register_resident_int8_bf16_weight(
                self._global_reader, "language_model.lm_head"
            )
        if self.spine_tp8:
            tp8_summary = self.tp8.load_all_spine_layers(
                self.spine_dir,
                self._global_reader,
                self._small_f32_cache,
                spine_quant_profile=self.tp8_spine_quant_profile,
            )
            self._pinned_layers = set(self.tp8._registered_layers)
            self.resident_spine_summary = tp8_summary
            self.kda_states_resident = True
            self.kda_local_fused = True
            self.fused_kda_layers_count = int(tp8_summary.get("fused_kda_layers", 0))
            self.fused_dsa_layers_count = int(tp8_summary.get("fused_dsa_layers", 0))
            # Wave V7-B (#1): オプトイン独立 C++ 93 層シングルループ (`libkimi_v7_tp8_loop.so`) 初期化
            if self.tp8_c_loop:
                if self.tp8_c_loop_lib_path.exists():
                    from kimi_v7_tp8_loop_bridge import Tp8LoopOrchestrator

                    orch = Tp8LoopOrchestrator.from_bridges(
                        self.tp8_c_loop_lib_path,
                        self.tp8,
                        self.moe,
                        moe_evict_pagecache=self.moe_evict_pagecache,
                        spec_prefetch=self.spec_prefetch,
                    )
                    try:
                        n_cfg = orch.configure_all_layers_from_runner(self, layers=sorted(self._pinned_layers))
                        self._tp8_c_loop = orch
                        self._tp8_c_loop_scout_buf = orch.create_scout_buffer()
                    except Exception:
                        orch.close()
                        raise
                    loop_info = self._tp8_c_loop.get_info()
                    self.resident_spine_summary["c_loop_enabled"] = True
                    self.resident_spine_summary["c_loop_configured_layers"] = int(n_cfg)
                    print(
                        f"[TP8-C-LOOP] Activated C++ single-loop orchestrator: layers={n_cfg}/{kNumLayersTotal}, "
                        f"moe_gpus={loop_info['n_moe_gpus']}, pinned_dma={loop_info['pinned_buffer_count']}/"
                        f"{loop_info['total_buffer_count']} ({loop_info['total_dma_bytes'] / kBytesPerMib:.1f} MiB)",
                        flush=True,
                    )
                else:
                    self.resident_spine_summary["c_loop_enabled"] = False
                    print(
                        f"[TP8-C-LOOP][WARN] Requested --tp8-c-loop but library not found at "
                        f"{self.tp8_c_loop_lib_path}; falling back to Python TP8 loop.",
                        flush=True,
                    )
        else:
            if self.gb10_l2_pin_mib > 0:
                pin_results = [sb.enable_gb10_l2_pin(self.gb10_l2_pin_mib) for sb in self.spine_bridges]
                self.gb10_l2_pin_enabled = any(pin_results)
            if self.resident_spine:
                self._pin_all_spine_layers()
                self._enable_fused_spine_blocks()
                if self.single_gpu_c_loop:
                    self._activate_single_gpu_c_loop()

    def _activate_single_gpu_c_loop(self) -> bool:
        """Wave V7.3 Track 1: 単一 GPU 常駐 Spine (GB10 等) を `libkimi_v7_tp8_loop.so` と直結する。
        前提: `len(self.spine_bridges) == 1`, 全ピン留め層が融合 KDA/DSA + MoE 登録可能であること。
        条件未達時は例外にせず Python 単一 GPU ループへ安全フォールバックする。"""
        if len(self.spine_bridges) != 1:
            print(
                f"[SINGLE-C-LOOP][WARN] Requires 1 Spine GPU (got {len(self.spine_bridges)}); "
                "falling back to Python loop.",
                flush=True,
            )
            self.resident_spine_summary["c_loop_enabled"] = False
            return False
        if not self.fast.has_single_loop_abi:
            print(
                "[SINGLE-C-LOOP][WARN] libkimi_v7_fast_engine.so lacks kimi_fast_single_* ABI; "
                "falling back to Python loop.",
                flush=True,
            )
            self.resident_spine_summary["c_loop_enabled"] = False
            return False
        if not self.tp8_c_loop_lib_path.exists():
            print(
                f"[SINGLE-C-LOOP][WARN] Loop library not found at {self.tp8_c_loop_lib_path}; "
                "falling back to Python loop.",
                flush=True,
            )
            self.resident_spine_summary["c_loop_enabled"] = False
            return False

        pinned_sorted = sorted(self._pinned_layers)
        if not pinned_sorted:
            self.resident_spine_summary["c_loop_enabled"] = False
            return False

        # 全ピン留め層の小規模 Norm スラブと Dense/MoE 重み参照を GPU へ登録 (重み自体は追加 VRAM 0 B)
        for il in pinned_sorted:
            p_l = f"language_model.model.layers.{il}"
            rn_w = self._small_f32_cache.get(f"{p_l}.block_sparse_moe.routed_expert_norm.weight") if il >= 1 else None
            ok_norm = self.fast.register_single_loop_layer_norms(
                il,
                self._small_f32_cache[f"{p_l}.self_attention_res_norm.weight"],
                self._small_f32_cache[f"{p_l}.self_attention_res_proj.weight"],
                self._small_f32_cache[f"{p_l}.input_layernorm.weight"],
                self._small_f32_cache[f"{p_l}.mlp_res_norm.weight"],
                self._small_f32_cache[f"{p_l}.mlp_res_proj.weight"],
                self._small_f32_cache[f"{p_l}.post_attention_layernorm.weight"],
                routed_expert_norm=rn_w,
            )
            if not ok_norm:
                print(
                    f"[SINGLE-C-LOOP][WARN] Layer {il} norm registration failed; falling back to Python loop.",
                    flush=True,
                )
                self.resident_spine_summary["c_loop_enabled"] = False
                return False
            if il == 0:
                ok_mlp = self.fast.register_single_loop_dense_mlp(0, f"{p_l}.mlp")
            else:
                ok_mlp = self.fast.register_single_loop_moe_layer(il, f"{p_l}.block_sparse_moe")
            if not ok_mlp:
                print(
                    f"[SINGLE-C-LOOP][WARN] Layer {il} MLP/MoE weight binding failed; falling back to Python loop.",
                    flush=True,
                )
                self.resident_spine_summary["c_loop_enabled"] = False
                return False

        ok_out = self.fast.register_single_loop_output_norms(
            self._read_small_f32(self._global_reader, "language_model.model.output_attn_res_norm.weight"),
            self._read_small_f32(self._global_reader, "language_model.model.output_attn_res_proj.weight"),
            self._read_small_f32(self._global_reader, "language_model.model.norm.weight"),
        )
        if not ok_out:
            print(
                "[SINGLE-C-LOOP][WARN] Output head norm registration failed; falling back to Python loop.",
                flush=True,
            )
            self.resident_spine_summary["c_loop_enabled"] = False
            return False

        from kimi_v7_tp8_loop_bridge import Tp8LoopOrchestrator

        orch = Tp8LoopOrchestrator.from_single_gpu_bridges(
            self.tp8_c_loop_lib_path,
            self.fast,
            self.moe,
            moe_evict_pagecache=self.moe_evict_pagecache,
            spec_prefetch=self.spec_prefetch,
        )
        try:
            n_cfg = orch.configure_all_layers_from_runner(self, layers=pinned_sorted)
            self._tp8_c_loop = orch
            self._tp8_c_loop_scout_buf = orch.create_scout_buffer()
            if self._tp8_h_normed_buf is None:
                self._tp8_h_normed_buf = np.empty((kMaxStepTokens, kHiddenSize), dtype=np.float32)
        except Exception:
            orch.close()
            raise

        loop_info = self._tp8_c_loop.get_info()
        st_b, nm_b = self.fast.get_single_loop_vram_bytes()
        self.resident_spine_summary["c_loop_enabled"] = True
        self.resident_spine_summary["c_loop_mode"] = "single_gpu"
        self.resident_spine_summary["c_loop_configured_layers"] = int(n_cfg)
        print(
            f"[SINGLE-C-LOOP] Activated C++ single-loop orchestrator (single-GPU): layers={n_cfg}/{kNumLayersTotal}, "
            f"moe_gpus={loop_info['n_moe_gpus']}, pinned_dma={loop_info['pinned_buffer_count']}/"
            f"{loop_info['total_buffer_count']} ({loop_info['total_dma_bytes'] / kBytesPerMib:.1f} MiB), "
            f"gpu_norms={nm_b / kBytesPerMib:.2f} MiB, gpu_state={st_b / kBytesPerMib:.2f} MiB",
            flush=True,
        )
        return True

    def sync_tp8_c_loop_moe_pool(self) -> bool:
        """`_maybe_activate_moe_lru` 後の最新 `owner_lut` / ハンドル列を C++ 93 層ループへ同期する。"""
        orch = getattr(self, "_tp8_c_loop", None)
        if orch is None:
            return False
        orch.sync_moe_pool(
            self.moe,
            moe_evict_pagecache=self.moe_evict_pagecache,
            spec_prefetch=self.spec_prefetch,
        )
        return True

    def reset_cache(self, decay_moe_shift: int | None = None) -> None:
        """主 GPU および全ローカル KDA/DSA ピア GPU の増分状態とステップ計数を同期リセットする。
        `decay_moe_shift` 指定時は話題切替時の W-TinyLFU 頻度減衰 (`self.moe.decay_lru_freq`) も安全実行する。"""
        self.fast.reset_cache()
        self._forward_step_count = 0
        orch = getattr(self, "_tp8_c_loop", None)
        if orch is not None:
            orch.reset_prefetch_history()
        if decay_moe_shift is not None and hasattr(self, "moe") and hasattr(self.moe, "decay_lru_freq"):
            self.moe.decay_lru_freq(int(decay_moe_shift))


    def set_tail_probe_capture_layer(self, start_layer: int) -> bool:
        """Pass-1 で `start_layer` 直前の AttnRes 状態を退避するよう C++ ループへ設定する (`<0` で解除)。"""
        c_loop = getattr(self, "_tp8_c_loop", None)
        tp8 = getattr(self, "tp8", None)
        if c_loop is None or tp8 is None or not hasattr(tp8, "get_save_tail_probe_fn_addr"):
            return False
        fn_addr = tp8.get_save_tail_probe_fn_addr() if start_layer >= 0 else 0
        if start_layer >= 0 and fn_addr == 0:
            return False
        c_loop.set_tail_probe_capture_layer(int(start_layer), int(fn_addr))
        return True

    def prefetch_full_sq4_token(self, tok_idx: int) -> int:
        """Pass-1 で記録した `tok_idx` の全 92 層 Top-16 SQ2+Fine を非同期 `posix_fadvise` 先読みする。"""
        c_loop = getattr(self, "_tp8_c_loop", None)
        if c_loop is None or not hasattr(c_loop, "prefetch_full_sq4_token"):
            return 0
        return int(c_loop.prefetch_full_sq4_token(int(tok_idx)))

    def forward_tail_probe_tier0_drop(
        self,
        start_layer: int,
        n_tok: int,
        anchor_token_id: int,
        tree_plan: Any | None = None,
        *,
        active_k_override: int | None = None,
        cache_bias_override: float | None = None,
        max_cold_override: int | None = None,
        allow_cold_cap: bool | None = None,
        spec_branch_pool_cap_override: int | None = None,
        tier0_drop: bool = True,
        phase_theta_rad: float = 0.0,
        sub_ff: int = 0,
    ) -> np.ndarray:
        """STATE 1 (PROBE): `start_layer..92` のみを Tier-0 遮断 + 非破壊読取専用モードで 1 回バッチ実行し、
        全ノードの変調ロジット `[n_tok, vocab]` (FP32) を返す。

        不変条件:
          - 確定 KV/KDA 状態、Pass-1 投機ツリー履歴 (`kda_hist_pool`, `d_dsa_kv_cmpr`),
            `d_aux_hidden`, `cur_ctx_len`, `kv_generation_id`, `_forward_step_count` を一切変更しない。
          - 例外発生時も `finally` で `probe_readonly=False` / `tier0_drop=False` を必ず復元する。
        """
        tp8 = getattr(self, "tp8", None)
        c_loop = getattr(self, "_tp8_c_loop", None)
        if tp8 is None or c_loop is None:
            raise RuntimeError("forward_tail_probe_tier0_drop requires TP8 Spine + C++ tp8_loop")
        if start_layer < 1 or start_layer >= kNumLayersTotal:
            raise ValueError(f"start_layer out of range [1..{kNumLayersTotal - 1}]: {start_layer}")

        from kimi_v7_tp8_loop_bridge import make_route_config

        eff_max_cold = self.nozo_max_cold_experts_per_layer if max_cold_override is None else int(max_cold_override)
        explicit_unlimited_cold = max_cold_override is not None and int(max_cold_override) < 0
        eff_cold_anchor_only = (
            False if explicit_unlimited_cold else self._effective_cold_anchor_only(tree_plan, True)
        )
        eff_cold_score_margin = (
            0.0 if explicit_unlimited_cold else self._effective_cold_score_margin(tree_plan, True)
        )
        eff_k_active = (
            self.nozo_active_experts
            if active_k_override is None
            else max(1, min(int(active_k_override), kActiveExpertsTopK))
        )
        eff_cache_bias = self.nozo_cache_bias if cache_bias_override is None else float(cache_bias_override)
        use_cold_cap = (self._forward_step_count > 0) if allow_cold_cap is None else bool(allow_cold_cap)

        route_cfg = make_route_config(
            n_experts=kNumExpertsTotal,
            k_active=eff_k_active,
            cache_bias=eff_cache_bias,
            max_cold_experts=eff_max_cold,
            allow_cold_cap=use_cold_cap,
            cold_anchor_only=eff_cold_anchor_only,
            cold_score_margin=eff_cold_score_margin,
            m_active_override=0,
        )
        tail_layers = list(range(int(start_layer), kNumLayersTotal))
        h_normed_view = self._tp8_h_normed_buf[:n_tok]

        restore_pool_cap: tuple[int, list[int] | None] | None = None
        if spec_branch_pool_cap_override is not None and hasattr(c_loop, "set_spec_ffn_approx"):
            prev_cap = int(getattr(c_loop, "_spec_branch_pool_cap", 0))
            prev_skip = getattr(c_loop, "_spec_layer_skip_indices", None)
            if prev_cap != int(spec_branch_pool_cap_override):
                c_loop.set_spec_ffn_approx(
                    branch_expert_pool_cap=int(spec_branch_pool_cap_override),
                    layer_skip_indices=prev_skip,
                )
                restore_pool_cap = (prev_cap, prev_skip)

        tp8.restore_tail_probe_state()
        tp8.set_probe_readonly(True)
        if hasattr(self.moe, "set_sq2_scratch_only_miss"):
            self.moe.set_sq2_scratch_only_miss(True)
        if tier0_drop:
            self.moe.set_tier0_drop(True)
        if float(phase_theta_rad) != 0.0:
            self.moe.set_phase_mod(float(phase_theta_rad))
        if int(sub_ff) > 0:
            self.moe.set_probe_sub_ff(int(sub_ff))
        try:
            c_loop.run_step(
                None,
                tail_layers,
                int(anchor_token_id),
                route_cfg,
                tree_plan=tree_plan,
                save_snapshot=False,
                export_dsa_layer=-1,
                custom_aux_slots=None,
                run_lm_head=True,
                last_token_only=False,
                scout_buffer=None,
                out_h_normed=h_normed_view,
                n_tok_override=int(n_tok),
            )
            probe_logits = self.dspark_fast.linear_f32(
                h_normed_view, self._global_reader, "language_model.lm_head"
            )
            return np.array(probe_logits, dtype=np.float32, copy=True)
        finally:
            if int(sub_ff) > 0:
                self.moe.set_probe_sub_ff(0)
            if float(phase_theta_rad) != 0.0:
                self.moe.set_phase_mod(0.0)
            if tier0_drop:
                self.moe.set_tier0_drop(False)
            if hasattr(self.moe, "set_sq2_scratch_only_miss"):
                self.moe.set_sq2_scratch_only_miss(False)
            tp8.set_probe_readonly(False)
            if restore_pool_cap is not None:
                c_loop.set_spec_ffn_approx(
                    branch_expert_pool_cap=restore_pool_cap[0],
                    layer_skip_indices=restore_pool_cap[1],
                )

    def forward_exact_full_sq4_single_token(
        self,
        token_id: int,
        avail_layers: list[int],
        *,
        aux_layer_ids: tuple[int, ...] | list[int] | None = None,
        fine_ff: int = 0,
        delta_layer_range: tuple[int, int] = (1, 92),
        active_k_override: int | None = None,
        cache_bias_override: float = 0.0,
        max_cold_override: int = -1,
    ) -> dict[str, Any]:
        """STATE 2 (CORRECT): 単一トークンを非破壊オンデマンド SQ4 補正で再計算する。
        - `fine_ff <= 0` または `fine_ff >= 3072`: Strict Full 4-bit Nested H64-SQ4
          (全 3,072 ニューロン) を `delta_layer_range=[start, end]` (1..92) に適用。
          `delta_layer_range=(1, 92), active_k_override=16` で pure Full-SQ4 と bit_diffs=0。
        - `1 <= fine_ff < 3072` (例: 512 / 1024): 高速階層ハイブリッド補正。
          V8MB ホットエキスパートは VRAM 上位 1,024 4-bit をそのまま活用 (NVMe I/O 0 B)、
          非 V8MB エキスパートのみ動的上位 `fine_ff` ニューロンの Fine SQ4 を NVMe 読込する。
        - 不変条件: 高速 V8MB VRAM LRU キャッシュ (`d_sq2_cache`) は 1 スロットも解放・汚染しない。
        """
        k_full_sq4_ffn_neurons = 3072
        k_first_moe_layer = 1
        k_last_moe_layer = 92
        d_start = max(k_first_moe_layer, min(k_last_moe_layer, int(delta_layer_range[0])))
        d_end = max(k_first_moe_layer, min(k_last_moe_layer, int(delta_layer_range[1])))
        eff_k = (
            kActiveExpertsTopK
            if active_k_override is None or int(active_k_override) <= 0
            else max(1, min(int(active_k_override), kActiveExpertsTopK))
        )
        eff_fine_ff = int(fine_ff)
        use_strict_full_sq4 = (eff_fine_ff <= 0) or (eff_fine_ff >= k_full_sq4_ffn_neurons)

        c_loop = getattr(self, "_tp8_c_loop", None)
        prev_cap_layer = getattr(self, "_active_tail_probe_layer", -1)
        if prev_cap_layer >= 0 and c_loop is not None:
            self.set_tail_probe_capture_layer(-1)

        is_partial_delta = (d_start > k_first_moe_layer) or (d_end < k_last_moe_layer)
        s2_coproc = getattr(self, "_state2_coproc_pool", None)
        use_s2_coproc = bool(use_strict_full_sq4 and s2_coproc is not None and c_loop is not None)
        layer_m_sched: dict[int, int] | None = None
        if use_s2_coproc:
            # 異種混合 2x RTX 3090 STATE-2 コプロセッサへ切替 (10x V100 HBM2 退避ゼロ!)
            c_loop.set_state2_pool_active(True, d_start, d_end)
        elif use_strict_full_sq4:
            self.moe.set_ondemand_full_sq4_layers(d_start, d_end)
            self.moe.set_ondemand_full_sq4(True)
        else:
            layer_m_sched = {
                il: (eff_fine_ff if d_start <= il <= d_end else 0)
                for il in range(k_first_moe_layer, k_last_moe_layer + 1)
            }
        if is_partial_delta and c_loop is not None and hasattr(c_loop, "set_delta_route_range"):
            c_loop.set_delta_route_range(
                True,
                d_start,
                d_end,
                float(self.nozo_cache_bias),
                int(self.nozo_max_cold_experts_per_layer),
                int(self.nozo_active_experts),
            )
        try:
            return self.forward_step(
                [int(token_id)],
                avail_layers,
                save_snapshot=False,
                compute_logits_all_tokens=True,
                aux_layer_ids=aux_layer_ids,
                active_k_override=eff_k,
                cache_bias_override=float(cache_bias_override),
                max_cold_override=int(max_cold_override),
                m_active_override=0,
                layer_m_schedule_override=layer_m_sched,
                allow_cold_cap=(int(max_cold_override) >= 0),
                sq2_active_neurons_override=0,
                sq2_layer_schedule_override={},
                sq2_scratch_only_miss=True,
                spec_branch_pool_cap_override=0,
            )
        finally:
            if is_partial_delta and c_loop is not None and hasattr(c_loop, "set_delta_route_range"):
                c_loop.set_delta_route_range(False, k_first_moe_layer, k_last_moe_layer, 0.0, -1, 0)
            if use_s2_coproc:
                c_loop.set_state2_pool_active(False, k_first_moe_layer, k_last_moe_layer)
            elif use_strict_full_sq4:
                self.moe.set_ondemand_full_sq4(False)
                self.moe.set_ondemand_full_sq4_layers(k_first_moe_layer, k_last_moe_layer)
            if prev_cap_layer >= 0 and c_loop is not None:
                self.set_tail_probe_capture_layer(prev_cap_layer)

    def attach_state2_coprocessor_pool(self, pool: Any | None) -> None:
        """2x RTX 3090 STATE-2 Full-SQ4 コプロセッサプールを C++ TP8 ループへ接続する (V100 退避ゼロ)。"""
        self._state2_coproc_pool = pool
        c_loop = getattr(self, "_tp8_c_loop", None)
        if c_loop is None or not hasattr(c_loop, "set_state2_moe_pool"):
            return
        if pool is None:
            c_loop.set_state2_moe_pool([], np.zeros((0,), dtype=np.int32))
            return
        handles = [int(b.handle) for b in pool.bridges]
        n_g = len(handles)
        lut = (np.arange(kNumExpertsTotal, dtype=np.int32) % n_g).astype(np.int32)
        c_loop.set_state2_moe_pool(handles, lut)

    def rollback(self, target_ctx_len: int, new_anchor_token_id: int = -1) -> None:
        """主 GPU および全ローカル KDA ピア GPU を `target_ctx_len` へ同期ロールバックする。"""
        self.fast.rollback(target_ctx_len, new_anchor_token_id)

    def commit_tree_path(self, winner_nodes: list[int], new_anchor_token_id: int = -1) -> None:
        """主 GPU および全ローカル KDA ピア GPU (または TP8 全 GPU) へ勝者経路 `winner_nodes` を同期コミットする。"""
        self.fast.commit_tree_path(winner_nodes, new_anchor_token_id)

    def commit_tree_path_split(
        self,
        split_layer: int,
        pre_winner_nodes: list[int],
        post_winner_nodes: list[int],
        new_anchor_token_id: int = -1,
    ) -> None:
        """Wave V8 (Item 4): L55 早期枝刈り境界を跨いで全 93 層の KV/KDA 状態を厳密コミットする。"""
        self.fast.commit_tree_path_split(split_layer, pre_winner_nodes, post_winner_nodes, new_anchor_token_id)

    def copy_aux_hidden_host(self, tok_index: int) -> np.ndarray:
        """DSpark 向け `aux_hidden_states[tok_index]` (`[5, 7168]` FP32) をホストへ読み出す。"""
        if self.tp8 is not None:
            return self.tp8.copy_aux_hidden_host(tok_index)
        return self.fast.copy_aux_hidden_host(tok_index)

    def get_dspark_export_view(self) -> tuple[KisnDsparkTargetExportView, list[int]]:
        """最新の `KisnDsparkTargetExportView` と選択ページ一覧を返す (TP8 / Wave V3 共通)。"""
        if self.tp8 is not None:
            return self.tp8.get_dspark_export()
        return self.fast.get_dspark_export()

    def _enable_fused_spine_blocks(self) -> None:
        """93 層常駐 Spine 登録完了後に、局所 GPU 常駐 1-Call 融合 KDA + 融合 DSA 射影を有効化する。
        いずれかの GPU で空き不足または旧 `.so` の場合は既存 69 層主 GPU 常駐経路へ安全フォールバックする。"""
        pinned_kda = [il for il in sorted(self._pinned_layers) if il not in kDsaLayers0Indexed]
        pinned_dsa = [il for il in sorted(self._pinned_layers) if il in kDsaLayers0Indexed]

        # 1) 局所 GPU 所有 KDA 常駐 + 1-Call 完全融合 KDA 登録 (~136 MiB/GPU, 中間ホスト往復ゼロ)
        #    全層が 8 射影すべて常駐登録済みかを事前検査し、二次 GPU -> 主 GPU の順で確保することで
        #    万一の空き不足時も主 GPU (`self.fast`) の 69 層一括フォールバックを汚染しない。
        kda_proj_names = ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj")
        per_bridge_kda: list[list[int]] = [
            [il for il in pinned_kda if self._layer_owner[il] == b_idx]
            for b_idx in range(len(self.spine_bridges))
        ]
        local_kda_ok = bool(pinned_kda) and all(sb._has_fused_kda_abi for sb in self.spine_bridges)
        if local_kda_ok:
            for b_idx, sb in enumerate(self.spine_bridges):
                for il in per_bridge_kda[b_idx]:
                    p = f"language_model.model.layers.{il}.self_attn"
                    if any(sb._resolve_resident_weight_ref(f"{p}.{pn}")[0] <= kWeightKindNone for pn in kda_proj_names):
                        local_kda_ok = False
                        break
                if not local_kda_ok:
                    break
        if local_kda_ok:
            alloc_order = list(range(len(self.spine_bridges) - 1, -1, -1))
            for b_idx in alloc_order:
                if not self.spine_bridges[b_idx].enable_local_kda_resident_layers(per_bridge_kda[b_idx]):
                    local_kda_ok = False
                    break

        if local_kda_ok:
            n_kda_reg = 0
            for b_idx, sb in enumerate(self.spine_bridges):
                owned_kda = per_bridge_kda[b_idx]
                if b_idx > 0 and owned_kda:
                    self.fast.add_kda_peer_bridge(sb)
                for il in owned_kda:
                    p = f"language_model.model.layers.{il}.self_attn"
                    ok = sb.register_kda_fused_layer(
                        il,
                        p,
                        self._small_f32_cache[f"{p}.q_conv1d.weight"],
                        self._small_f32_cache[f"{p}.k_conv1d.weight"],
                        self._small_f32_cache[f"{p}.v_conv1d.weight"],
                        self._small_f32_cache[f"{p}.o_norm.weight"],
                        self._small_f32_cache[f"{p}.dt_bias"],
                        self._small_f32_cache[f"{p}.A_log"],
                        gate_lower_bound=kKdaGateLowerBound,
                    )
                    if ok:
                        n_kda_reg += 1
            self.kda_states_resident = True
            self.kda_local_fused = n_kda_reg > 0
            self.fused_kda_layers_count = n_kda_reg
            print(
                f"[KDA-FUSED] Enabled local GPU-resident KDA across {len(self.spine_bridges)} GPUs: "
                f"{n_kda_reg}/{len(pinned_kda)} KDA layers 1-call fused "
                f"(peer_sync_gpus={len(self.fast._kda_peer_bridges)})",
                flush=True,
            )
        else:
            # フォールバック: 主 GPU へ 69 層一括常駐 (828+58 MiB)
            self.kda_states_resident = self.fast.enable_resident_kda_states()
            dev0 = self.fast.get_device_info()
            print(
                f"[KDA-RESIDENT] GPU {self.fast.gpu_idx}: enabled={self.kda_states_resident} "
                f"(69L S+conv fallback, free={dev0['free_mib'] / 1024.0:.2f}/{dev0['total_mib'] / 1024.0:.2f} GiB)",
                flush=True,
            )

        # 2) DSA 共有入力融合射影登録 + 局所 GPU 所有圧縮 KV (各二次 GPU 2〜3 層 = ~13.5 MiB/GPU)
        n_dsa_reg = 0
        for il in pinned_dsa:
            sb = self._layer_spine_bridge(il)
            if not sb._has_fused_dsa_abi:
                continue
            p = f"language_model.model.layers.{il}.self_attn"
            ok = sb.register_dsa_fused_layer(
                il,
                p,
                self._small_f32_cache[f"{p}.q_a_layernorm.weight"],
                self._small_f32_cache[f"{p}.kv_a_layernorm.weight"],
                self._small_f32_cache[f"{p}.indexer.k_norm.weight"],
                self._small_f32_cache[f"{p}.indexer.k_norm.bias"],
            )
            if ok:
                n_dsa_reg += 1
        self.fused_dsa_layers_count = n_dsa_reg

        n_local_dsa_enabled = 0
        if n_dsa_reg > 0:
            for b_idx, sb in enumerate(self.spine_bridges):
                owned_dsa = [il for il in pinned_dsa if self._layer_owner[il] == b_idx and sb.has_fused_dsa_layer(il)]
                if owned_dsa and sb.enable_local_dsa_resident_layers(owned_dsa, self._max_ctx_len):
                    n_local_dsa_enabled += len(owned_dsa)
                    if b_idx > 0:
                        self.fast.add_state_peer_bridge(sb)
            print(
                f"[DSA-FUSED] Enabled fused pre/post projections for {n_dsa_reg}/{len(pinned_dsa)} DSA layers "
                f"(local_gpu_kv={n_local_dsa_enabled}/{len(pinned_dsa)}, peer_sync_gpus={len(self.fast._kda_peer_bridges)})",
                flush=True,
            )

        # 3) MoE 層 `routed_expert_norm.weight` (14 KiB/層) の GPU VRAM 事前登録 (Post-MoE 0 H2D)
        n_moe_norm_reg = 0
        n_moe_fused_ready = 0
        for il in sorted(self._pinned_layers):
            if il == 0:
                continue
            sb = self._layer_spine_bridge(il)
            p_l = f"language_model.model.layers.{il}"
            nw = self._small_f32_cache.get(f"{p_l}.block_sparse_moe.routed_expert_norm.weight")
            if nw is not None and sb.register_moe_routed_norm(il, nw):
                n_moe_norm_reg += 1
            if sb.can_fused_moe_layer(p_l):
                n_moe_fused_ready += 1
        if n_moe_fused_ready > 0:
            print(
                f"[MOE-SPINE-FUSED] Enabled 1-call Pre/Post-MoE + 0-PCIe Cached-Cur Shared MLP on "
                f"{n_moe_fused_ready} layers (gpu_routed_norm={n_moe_norm_reg})",
                flush=True,
            )

        self.resident_spine_summary["kda_states_resident"] = self.kda_states_resident
        self.resident_spine_summary["kda_local_fused"] = self.kda_local_fused
        self.resident_spine_summary["fused_kda_layers"] = self.fused_kda_layers_count
        self.resident_spine_summary["fused_dsa_layers"] = self.fused_dsa_layers_count
        self.resident_spine_summary["local_dsa_kv_layers"] = n_local_dsa_enabled
        self.resident_spine_summary["fused_moe_spine_layers"] = n_moe_fused_ready

    def _layer_spine_bridge(self, il: int) -> FastSpineBridge:
        """層 `il` の Spine 重みを所有する `FastSpineBridge` を返す。"""
        return self.spine_bridges[self._layer_owner[il]]

    def _pin_all_spine_layers(self) -> dict[str, Any]:
        """利用可能な全 Spine 層 (`layer_00..92_spine.safetensors`) を担当 GPU VRAM へ一括ピン留めし、
        全小規模 1D/Conv1d/Norm テンソルを `_small_f32_cache` へ退避した直後に各 safetensors mmap を
        close することでホスト RAM の Spine ページキャッシュ消費を 0 GiB へ解放する。"""
        t0 = time.monotonic()
        n_available = 0
        n_pinned_layers = 0
        n_mxfp8 = 0
        n_nvfp4 = 0
        n_bf16 = 0
        n_int8 = 0
        n_f32_2d = 0
        n_small = 0
        failed_layers: list[int] = []

        spine_bf16_as_int8 = bool(getattr(self, "spine_bf16_as_int8", False))
        spine_mxfp8_as_nvfp4 = bool(getattr(self, "spine_mxfp8_as_nvfp4", False))
        spine_quant_profile = str(getattr(self, "spine_quant_profile", "balanced"))
        gb10_l2_pin_mib = int(getattr(self, "gb10_l2_pin_mib", 0))
        gb10_l2_pin_enabled = bool(getattr(self, "gb10_l2_pin_enabled", False))

        for il in range(kNumLayersTotal):
            sp_path = self.spine_dir / f"layer_{il:02d}_spine.safetensors"
            if not sp_path.exists():
                continue
            n_available += 1
            sb = self._layer_spine_bridge(il)
            layer_ok = True
            reader = SafetensorsShardReader(sp_path)
            try:
                for key, meta in reader.header.items():
                    if key == "__metadata__" or key.endswith(".weight_scale"):
                        continue
                    dtype_str = meta["dtype"]
                    shape = [int(d) for d in meta["shape"]]
                    if _is_small_host_f32_tensor(key, shape):
                        self._small_f32_cache[key] = reader.read_f32(key)
                        n_small += 1
                    elif dtype_str == "F8_E4M3" and len(shape) == 2 and key.endswith(".weight"):
                        prefix = key[: -len(".weight")]
                        want_nvfp4 = (
                            spine_mxfp8_as_nvfp4
                            and sb._has_resident_nvfp4_abi
                            and not is_spine_weight_protected_from_quant(il, key, spine_quant_profile)
                        )
                        if want_nvfp4:
                            if sb.register_resident_nvfp4_from_mxfp8_weight(reader, prefix):
                                n_nvfp4 += 1
                            else:
                                layer_ok = False
                        else:
                            if sb.register_resident_mxfp8_weight(reader, prefix):
                                n_mxfp8 += 1
                            else:
                                layer_ok = False
                    elif dtype_str == "BF16" and len(shape) in (2, 3):
                        want_int8 = (
                            spine_bf16_as_int8
                            and len(shape) == 2
                            and key.endswith(".weight")
                            and (shape[1] % kResidentInt8GroupSize) == 0
                            and not is_spine_weight_protected_from_quant(il, key, spine_quant_profile)
                        )
                        if want_int8:
                            prefix = key[: -len(".weight")]
                            if sb.register_resident_int8_bf16_weight(reader, prefix):
                                n_int8 += 1
                            else:
                                layer_ok = False
                        else:
                            if sb.register_resident_bf16_weight(reader, key):
                                n_bf16 += 1
                            else:
                                layer_ok = False
                    elif dtype_str in ("F32", "F16") and len(shape) == 2:
                        if sb.register_resident_f32_weight(reader, key):
                            n_f32_2d += 1
                        else:
                            layer_ok = False
                    elif dtype_str in ("F32", "BF16", "F16"):
                        self._small_f32_cache[key] = reader.read_f32(key)
                        n_small += 1
                    else:
                        layer_ok = False
            finally:
                # 常駐登録完了後すぐに mmap を閉じ、Linux では POSIX_FADV_DONTNEED で生 Spine 68 GiB の PageCache も即時解放
                reader.close()
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        _sp_fd = os.open(str(sp_path), os.O_RDONLY)
                        try:
                            os.posix_fadvise(_sp_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        finally:
                            os.close(_sp_fd)
                    except OSError:
                        pass

            if layer_ok:
                self._pinned_layers.add(il)
                n_pinned_layers += 1
            else:
                failed_layers.append(il)
                print(
                    f"[SPINE-PIN][WARN] Layer {il:02d} failed to pin completely on GPU {sb.gpu_idx} "
                    f"(will fall back to streaming if supported)",
                    flush=True,
                )

        elapsed_s = time.monotonic() - t0
        per_gpu_stats: list[dict[str, Any]] = []
        for b_idx, sb in enumerate(self.spine_bridges):
            st = sb.get_resident_stats()
            dev = sb.get_device_info()
            owned = [il for il in sorted(self._pinned_layers) if self._layer_owner[il] == b_idx]
            span = f"L{owned[0]:02d}..L{owned[-1]:02d} ({len(owned)}L)" if owned else "0L"
            mx_gib = st["mxfp8_bytes"] / kBytesPerGib
            n4_gib = st.get("nvfp4_bytes", 0) / kBytesPerGib
            bf_gib = st["bf16_bytes"] / kBytesPerGib
            i8_gib = st["int8_bytes"] / kBytesPerGib
            f32_gib = st.get("f32_bytes", 0) / kBytesPerGib
            tot_gib = st["total_bytes"] / kBytesPerGib
            free_gib = dev["free_mib"] / 1024.0
            total_vram_gib = dev["total_mib"] / 1024.0
            print(
                f"[SPINE-PIN] GPU {sb.gpu_idx} ({dev['sm']}) {span}: "
                f"MXFP8={mx_gib:.2f} GiB + NVFP4={n4_gib:.2f} GiB + BF16={bf_gib:.2f} GiB + INT8={i8_gib:.2f} GiB "
                f"(total={tot_gib:.2f} GiB) | free={free_gib:.2f}/{total_vram_gib:.2f} GiB",
                flush=True,
            )
            per_gpu_stats.append({
                "gpu_idx": sb.gpu_idx,
                "sm": dev["sm"],
                "layers_pinned": len(owned),
                "mxfp8_gib": round(mx_gib, 3),
                "nvfp4_gib": round(n4_gib, 3),
                "bf16_gib": round(bf_gib, 3),
                "int8_gib": round(i8_gib, 3),
                "f32_gib": round(f32_gib, 3),
                "total_pinned_gib": round(tot_gib, 3),
                "free_vram_gib": round(free_gib, 3),
                "total_vram_gib": round(total_vram_gib, 3),
            })

        summary = {
            "available_layers": n_available,
            "pinned_layers": n_pinned_layers,
            "failed_layers": failed_layers,
            "mxfp8_matrices": n_mxfp8,
            "nvfp4_matrices": n_nvfp4,
            "bf16_matrices": n_bf16,
            "int8_matrices": n_int8,
            "f32_2d_matrices": n_f32_2d,
            "small_f32_tensors": n_small,
            "spine_bf16_as_int8": spine_bf16_as_int8,
            "spine_mxfp8_as_nvfp4": spine_mxfp8_as_nvfp4,
            "spine_quant_profile": spine_quant_profile,
            "gb10_l2_pin_mib": gb10_l2_pin_mib,
            "gb10_l2_pin_enabled": gb10_l2_pin_enabled,
            "open_layer_readers": len(self._layer_readers),
            "pin_elapsed_seconds": round(elapsed_s, 2),
            "per_gpu": per_gpu_stats,
        }
        self.resident_spine_summary = summary
        print(
            f"[SPINE-PIN] Completed {n_pinned_layers}/{n_available} layers in {elapsed_s:.1f}s "
            f"(MXFP8={n_mxfp8}, NVFP4={n_nvfp4}, BF16={n_bf16}, INT8={n_int8}, F32_2D={n_f32_2d}, "
            f"small_F32={n_small}, open_layer_readers={len(self._layer_readers)})",
            flush=True,
        )
        return summary

    def close(self) -> None:
        # C++ 93 層オーケストレータは tp8 / moe ハンドルを参照するため最優先で解放する
        orch = getattr(self, "_tp8_c_loop", None)
        if orch is not None:
            orch.close()
            self._tp8_c_loop = None
            self._tp8_c_loop_scout_buf = None
        if self._moe_executor is not None:
            self._moe_executor.shutdown(wait=True)
            self._moe_executor = None
        if self._spine_executor is not None:
            self._spine_executor.shutdown(wait=True)
            self._spine_executor = None
        self._small_f32_cache.clear()
        self._pinned_layers.clear()
        for r in self._layer_readers.values():
            r.close()
        self._layer_readers.clear()
        self._global_reader.close()
        self.moe.close()
        if self.aux_spine_fast is not None:
            self.aux_spine_fast.close()
            self.aux_spine_fast = None
        if self._owns_dspark_fast and self.dspark_fast is not None:
            self.dspark_fast.close()
            self.dspark_fast = None
        if self.tp8 is not None:
            self.tp8.close()
            self.tp8 = None
        for b in self.spine_bridges:
            b.close()
        self.spine_bridges.clear()

    def _read_small_f32(self, r: SafetensorsShardReader | None, key: str) -> np.ndarray:
        arr = self._small_f32_cache.get(key)
        if arr is None:
            if r is None:
                raise RuntimeError(f"Small FP32 tensor {key} not in cache while layer reader is closed")
            arr = r.read_f32(key)
            self._small_f32_cache[key] = arr
        return arr

    def __enter__(self) -> "KimiV7FastRunner":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def list_available_layers(self) -> list[int]:
        avail: list[int] = []
        for il in range(kNumLayersTotal):
            sp = self.spine_dir / f"layer_{il:02d}_spine.safetensors"
            if not sp.exists():
                continue
            if il == 0 or (
                (self.moe_dir / f"layer_{il:02d}_h64sq2.bin").exists()
                and (self.moe_dir / f"layer_{il:02d}_h64sq4_fine.bin").exists()
            ):
                avail.append(il)
        return avail

    def _get_layer_reader(self, il: int) -> SafetensorsShardReader:
        r = self._layer_readers.get(il)
        if r is None:
            r = SafetensorsShardReader(self.spine_dir / f"layer_{il:02d}_spine.safetensors")
            self._layer_readers[il] = r
        return r

    def _forward_kda_fast(
        self,
        x: np.ndarray,
        r: SafetensorsShardReader | None,
        layer_idx: int,
        save_snapshot: bool,
        tree_plan: KisnTreeVerifyPlan | None = None,
    ) -> np.ndarray:
        p = f"language_model.model.layers.{layer_idx}.self_attn"
        t_len = int(x.shape[0])
        sb = self._layer_spine_bridge(layer_idx)
        use_aux_parallel = (
            self.aux_spine_fast is not None
            and self._spine_executor is not None
            and layer_idx not in self._pinned_layers
            and sb is self.fast
        )
        # 1-Call 完全融合 KDA 経路 (ローカル所有 GPU VRAM 完結: 1 H2D + 0 中間同期 + 1 D2H)
        if not use_aux_parallel and sb.has_fused_kda_layer(layer_idx):
            if tree_plan is not None:
                return sb.kda_layer_fused_tree_step(layer_idx, tree_plan, x)
            return sb.kda_layer_fused_step(layer_idx, x, save_snapshot=save_snapshot)
        if use_aux_parallel:
            # 2-GPU 並列 PCIe Gen4 射影: 主 Spine GPU (q/k/f_a/f_b) ∥ 補助 Spine GPU (v/b/g)
            aux = self.aux_spine_fast
            assert aux is not None and self._spine_executor is not None

            def _run_vbg() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                v_r = aux.linear_f32(x, r, f"{p}.v_proj")
                b_r = sigmoid(aux.linear_f32(x, r, f"{p}.b_proj"))
                g2_r = aux.linear_f32(x, r, f"{p}.g_proj")
                return v_r, b_r, g2_r

            fut_vbg = self._spine_executor.submit(_run_vbg)
            q_raw = sb.linear_f32(x, r, f"{p}.q_proj")
            k_raw = sb.linear_f32(x, r, f"{p}.k_proj")
            f_a = sb.linear_f32(x, r, f"{p}.f_a_proj")
            f_b = sb.linear_f32(f_a, r, f"{p}.f_b_proj")
            v_raw, beta, g2 = fut_vbg.result()
        else:
            q_raw = sb.linear_f32(x, r, f"{p}.q_proj")
            k_raw = sb.linear_f32(x, r, f"{p}.k_proj")
            v_raw = sb.linear_f32(x, r, f"{p}.v_proj")
            f_a = sb.linear_f32(x, r, f"{p}.f_a_proj")
            f_b = sb.linear_f32(f_a, r, f"{p}.f_b_proj")
            beta = sigmoid(sb.linear_f32(x, r, f"{p}.b_proj"))
            g2 = sb.linear_f32(x, r, f"{p}.g_proj")

        dt_bias = self._read_small_f32(r, f"{p}.dt_bias")
        a_log = self._read_small_f32(r, f"{p}.A_log")[:kNumHeads]
        g_raw = (f_b + dt_bias[None, :]).reshape(t_len, kNumHeads, kKdaHeadDim)
        g1 = (kKdaGateLowerBound * sigmoid(np.exp(a_log)[None, :, None] * g_raw)).reshape(t_len, kNumHeads * kKdaHeadDim)

        # KDA 状態再帰 (ロールバック / ツリーコミット整合) は常に主 Spine GPU (`self.fast`) が単一所有
        if tree_plan is not None:
            gated = self.fast.kda_tree_step(
                layer_idx,
                tree_plan,
                q_raw, k_raw, v_raw,
                self._read_small_f32(r, f"{p}.q_conv1d.weight"),
                self._read_small_f32(r, f"{p}.k_conv1d.weight"),
                self._read_small_f32(r, f"{p}.v_conv1d.weight"),
                g1, beta,
                self._read_small_f32(r, f"{p}.o_norm.weight"),
                g2,
            )
        else:
            gated = self.fast.kda_step(
                layer_idx,
                q_raw, k_raw, v_raw,
                self._read_small_f32(r, f"{p}.q_conv1d.weight"),
                self._read_small_f32(r, f"{p}.k_conv1d.weight"),
                self._read_small_f32(r, f"{p}.v_conv1d.weight"),
                g1, beta,
                self._read_small_f32(r, f"{p}.o_norm.weight"),
                g2,
                save_snapshot=save_snapshot,
            )
        return sb.linear_f32(gated, r, f"{p}.o_proj")

    def _forward_dsa_fast(
        self,
        x: np.ndarray,
        r: SafetensorsShardReader | None,
        layer_idx: int,
        is_export_layer: bool,
        anchor_token_id: int,
        tree_plan: KisnTreeVerifyPlan | None = None,
        need_agg_indexer: bool = False,
    ) -> np.ndarray:
        p = f"language_model.model.layers.{layer_idx}.self_attn"
        t_len = int(x.shape[0])
        inp_gate = x
        kvb_key = f"{p}.kv_b_proj.weight"
        sb = self._layer_spine_bridge(layer_idx)
        use_aux_parallel = (
            self.aux_spine_fast is not None
            and self._spine_executor is not None
            and layer_idx not in self._pinned_layers
            and sb is self.fast
        )
        # Wave V3 1-Call 完全融合ローカル GPU DSA (非エクスポート 23/24 層: `q_cat` 3.54MB / `ctx_lat` 3.15MB 往復ゼロ!)
        # エクスポート層 (`L92`, `is_export_layer=True`) は従来通り主 GPU (`self.fast`) のゼロコピー契約を厳守。
        if not use_aux_parallel and not is_export_layer and sb.has_local_fused_dsa_layer(layer_idx):
            if tree_plan is not None:
                attn_out, iq, ik, iw = sb.dsa_layer_fused_tree_step(
                    layer_idx, tree_plan, x, return_indexer=need_agg_indexer
                )
            else:
                attn_out, iq, ik, iw = sb.dsa_layer_fused_step(
                    layer_idx, x, return_indexer=need_agg_indexer
                )
            if need_agg_indexer and iq is not None and ik is not None:
                if iw is None:
                    iw = sb.linear_f32(x, r, f"{p}.indexer.weights_proj") / math.sqrt(float(kIdxHeadDim * kIdxNumHeads))
                self.fast.dsa_record_indexer_only(
                    layer_idx,
                    iq,
                    ik,
                    iw,
                    is_tree_step=(tree_plan is not None),
                    advance_ctx=(sb is not self.fast),
                )
            return attn_out

        # 融合 DSA Pre/Post-Attention 経路 (エクスポート層 L92 向け: 12 往復 -> 3 往復, `g_sig` VRAM 常駐保持)
        if not use_aux_parallel and t_len <= kMaxStepTokens and sb.has_fused_dsa_layer(layer_idx):
            q_cat, kv_cmpr, k_pe, iq, ik, iw = sb.dsa_pre_attn_fused(layer_idx, x)
            if iw is None:
                iw = sb.linear_f32(x, r, f"{p}.indexer.weights_proj") / math.sqrt(float(kIdxHeadDim * kIdxNumHeads))
            if tree_plan is not None:
                ctx_lat = self.fast.dsa_tree_step(
                    layer_idx, tree_plan, q_cat, kv_cmpr, k_pe, iq, ik, iw,
                    is_export_layer=is_export_layer,
                )
            else:
                ctx_lat = self.fast.dsa_step(
                    layer_idx, q_cat, kv_cmpr, k_pe, iq, ik, iw,
                    is_export_layer=is_export_layer,
                    anchor_token_id=anchor_token_id,
                )
            return sb.dsa_post_attn_fused(layer_idx, ctx_lat)

        if use_aux_parallel:
            # 2-GPU 並列 DSA 射影: 主 GPU (q_a -> q_b -> q_abs + iq) ∥ 補助 GPU (kv_a + ik + iw + g_proj)
            aux = self.aux_spine_fast
            assert aux is not None and self._spine_executor is not None

            def _run_dsa_aux() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                kv_a_r = aux.linear_f32(x, r, f"{p}.kv_a_proj_with_mqa")
                kvc_r = rms_norm(kv_a_r[:, :kMlaKvLoraRank], self._read_small_f32(r, f"{p}.kv_a_layernorm.weight"))
                kpe_r = kv_a_r[:, kMlaKvLoraRank:]
                ik_r = layer_norm_1d(
                    aux.linear_f32(x, r, f"{p}.indexer.wk"),
                    self._read_small_f32(r, f"{p}.indexer.k_norm.weight"),
                    self._read_small_f32(r, f"{p}.indexer.k_norm.bias"),
                )
                iw_r = aux.linear_f32(x, r, f"{p}.indexer.weights_proj") / math.sqrt(float(kIdxHeadDim * kIdxNumHeads))
                g_r = sigmoid(aux.linear_f32(inp_gate, r, f"{p}.g_proj"))
                return kvc_r, kpe_r, ik_r, iw_r, g_r

            fut_aux = self._spine_executor.submit(_run_dsa_aux)
            qr = rms_norm(sb.linear_f32(x, r, f"{p}.q_a_proj"), self._read_small_f32(r, f"{p}.q_a_layernorm.weight"))
            q_full = sb.linear_f32(qr, r, f"{p}.q_b_proj").reshape(t_len, kNumHeads, kMlaQkNopeDim + kMlaQkRopeDim)
            q_nope = q_full[:, :, :kMlaQkNopeDim]
            q_pe = q_full[:, :, kMlaQkNopeDim:]
            iq = sb.linear_f32(qr, r, f"{p}.indexer.wq_b").reshape(t_len, kIdxNumHeads, kIdxHeadDim)
            q_abs = sb.dsa_kvb_qabs(q_nope, r, kvb_key)
            kv_cmpr, k_pe, ik, iw, g = fut_aux.result()
        else:
            qr = rms_norm(sb.linear_f32(x, r, f"{p}.q_a_proj"), self._read_small_f32(r, f"{p}.q_a_layernorm.weight"))
            q_full = sb.linear_f32(qr, r, f"{p}.q_b_proj").reshape(t_len, kNumHeads, kMlaQkNopeDim + kMlaQkRopeDim)
            q_nope = q_full[:, :, :kMlaQkNopeDim]
            q_pe = q_full[:, :, kMlaQkNopeDim:]
            kv_a = sb.linear_f32(x, r, f"{p}.kv_a_proj_with_mqa")
            kv_cmpr = rms_norm(kv_a[:, :kMlaKvLoraRank], self._read_small_f32(r, f"{p}.kv_a_layernorm.weight"))
            k_pe = kv_a[:, kMlaKvLoraRank:]
            iq = sb.linear_f32(qr, r, f"{p}.indexer.wq_b").reshape(t_len, kIdxNumHeads, kIdxHeadDim)
            ik = layer_norm_1d(
                sb.linear_f32(x, r, f"{p}.indexer.wk"),
                self._read_small_f32(r, f"{p}.indexer.k_norm.weight"),
                self._read_small_f32(r, f"{p}.indexer.k_norm.bias"),
            )
            iw = sb.linear_f32(x, r, f"{p}.indexer.weights_proj") / math.sqrt(float(kIdxHeadDim * kIdxNumHeads))
            q_abs = sb.dsa_kvb_qabs(q_nope, r, kvb_key)
            g = None

        q_cat = np.concatenate([q_abs, q_pe], axis=-1)

        # DSA 圧縮 KV キャッシュと DSpark ゼロコピーエクスポートは常に主 Spine GPU (`self.fast`) が単一所有
        if tree_plan is not None:
            ctx_lat = self.fast.dsa_tree_step(
                layer_idx, tree_plan, q_cat, kv_cmpr, k_pe, iq, ik, iw,
                is_export_layer=is_export_layer,
            )
        else:
            ctx_lat = self.fast.dsa_step(
                layer_idx, q_cat, kv_cmpr, k_pe, iq, ik, iw,
                is_export_layer=is_export_layer,
                anchor_token_id=anchor_token_id,
            )
        out = sb.dsa_kvb_vout(ctx_lat, r, kvb_key).reshape(t_len, kNumHeads * kMlaVHeadDim)
        if g is None:
            g = sigmoid(sb.linear_f32(inp_gate, r, f"{p}.g_proj"))
        return sb.linear_f32(out * g, r, f"{p}.o_proj")

    def _effective_cold_anchor_only(
        self,
        tree_plan: KisnTreeVerifyPlan | None,
        compute_logits_all_tokens: bool,
    ) -> bool:
        """投機検証ステップ時のみ `cold_anchor_only` を有効化する。

        `cold_anchor_only=True` は `t=0` が確定アンカー・`t=1..T-1` が投機枝である検証バッチ専用の
        Zero-Overflow ガードであり、マルチトークン・プリフィル (`tree_plan is None` かつ
        `not compute_logits_all_tokens`) に誤適用するとプロンプトの `t=1..T-1` トークンの冷エキスパートが
        全面遮断されて事実精度が崩壊するため、プリフィル時は必ず `False` とする。
        """
        return bool(self.nozo_cold_anchor_only) and (
            tree_plan is not None or bool(compute_logits_all_tokens)
        )

    def _effective_cold_score_margin(
        self,
        tree_plan: KisnTreeVerifyPlan | None,
        compute_logits_all_tokens: bool,
    ) -> float:
        """投機検証ステップ時のみ `cold_score_margin` を適用し、プリフィル時は 0.0 とする。

        `cold_score_margin` (例: 0.65 sigma) はデコード中の冷ミス救済を極端な外れ値へ絞るための
        閾値であり、プリフィルに掛けると `prefill_max_cold_experts` の予算を使い切る前に話題固有の
        応答切替エキスパートが弾かれてオウム返しを誘発するため、プリフィルでは必ず `0.0` とする。
        """
        if tree_plan is not None or bool(compute_logits_all_tokens):
            return float(self.nozo_cold_score_margin)
        return 0.0

    def _forward_step_tp8_chunk(
        self,
        token_ids: list[int],
        layers: list[int],
        *,
        save_snapshot: bool,
        compute_logits_all_tokens: bool,
        aux_layer_ids: tuple[int, ...],
        m_active_override: int | None,
        tree_plan: KisnTreeVerifyPlan | None,
        allow_cold_cap: bool | None,
        return_layer_outputs: bool,
        run_lm_head: bool,
        neural_scout_collector: Any | None = None,
        max_cold_override: int | None = None,
        active_k_override: int | None = None,
        spec_branch_pool_cap_override: int | None = None,
        cache_bias_override: float | None = None,
        sq2_active_neurons_override: int | None = None,
        sq2_layer_schedule_override: dict[int, int] | None = None,
        layer_m_schedule_override: dict[int, int] | None = None,
        sq2_scratch_only_miss: bool = False,
        logits_stay_on_gpu: bool = False,
        l55_early_prune_probe: Any | None = None,
        tree_token_ids: list[int] | None = None,
        tree_parent_idx: list[int] | None = None,
        tree_draft_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        """Wave V4 TP8 エンジンで 1 チャンク (`n_tok <= kMaxStepTokens=32`) または `tree_plan` を全層実行する。

        重要不変条件:
          - `moe_pre_step(..., launch_shared_async=True)` で 1/N `shared_experts` を非同期投入しつつ
            10/11-GPU `self.moe.forward_layer` と並列実行する。
          - `kimi_tp8_moe_post_step` が C++ 内部で `rms_norm(y_lat, routed_norm_w)` を 1 回だけ適用するため、
            Python 側は生 `y_lat` をそのまま渡す (二重 RMSNorm 禁止)。
          - 再利用連続バッファ (`_tp8_r_logits_buf`, `_tp8_x_lat_buf`, `_tp8_h_normed_buf`) をスライス参照し、
            毎層の Python 配列確保オーバーヘッドをゼロ化する。
        """
        t_step0 = time.monotonic()
        tp8 = self.tp8
        assert self.dspark_fast is not None
        assert self._tp8_h_normed_buf is not None

        if tree_plan is not None:
            token_ids = [int(tree_plan.token_ids[i]) for i in range(int(tree_plan.n_nodes))]
            compute_logits_all_tokens = True
        n_tok = len(token_ids)
        if n_tok <= 0 or n_tok > kMaxStepTokens:
            raise ValueError(f"TP8 chunk n_tok={n_tok} out of range [1, {kMaxStepTokens}]")

        m_use = self.m_active if m_active_override is None else int(m_active_override)
        aux_map = {lid: slot for slot, lid in enumerate(aux_layer_ids)}
        custom_aux = aux_layer_ids != kOfficialDsparkAuxLayerIds
        dsa_in_layers = [il for il in layers if il in kDsaLayers0Indexed]
        export_dsa_layer = dsa_in_layers[-1] if dsa_in_layers else -1
        anchor_tok = int(token_ids[-1])

        eff_max_cold = (
            self.nozo_max_cold_experts_per_layer if max_cold_override is None else int(max_cold_override)
        )
        # Bug #2 修正: 呼び出し側が `max_cold_override=-1` (明示的コールド無制限) を指定した場合、
        # `cold_anchor_only` / `cold_score_margin` が残留して投機枝 t>=1 を 0-Cold 化しないよう同時解除する。
        explicit_unlimited_cold = max_cold_override is not None and int(max_cold_override) < 0
        eff_cold_anchor_only = (
            False
            if explicit_unlimited_cold
            else self._effective_cold_anchor_only(tree_plan, compute_logits_all_tokens)
        )
        eff_cold_score_margin = (
            0.0
            if explicit_unlimited_cold
            else self._effective_cold_score_margin(tree_plan, compute_logits_all_tokens)
        )
        eff_k_active = (
            self.nozo_active_experts
            if active_k_override is None
            else max(1, min(int(active_k_override), kActiveExpertsTopK))
        )
        eff_cache_bias = (
            self.nozo_cache_bias if cache_bias_override is None else float(cache_bias_override)
        )
        need_hot_bitmap = (
            eff_cache_bias > 0.0
            or eff_max_cold >= 0
            or eff_cold_anchor_only
            or eff_cold_score_margin > 0.0
            or neural_scout_collector is not None
        ) and hasattr(self.moe, "get_layer_hot_bitmap")
        use_cold_cap = (self._forward_step_count > 0) if allow_cold_cap is None else bool(allow_cold_cap)

        h_embed = self._global_reader.read_bf16_rows_f32("language_model.model.embed_tokens.weight", token_ids)

        # Wave V7-B (#1): 独立 C++ 93 層シングルループ経路 (Python 層ループ・ctypes 往復を 1 呼出へ集約)
        c_loop = getattr(self, "_tp8_c_loop", None)
        use_c_loop = (
            c_loop is not None
            and not return_layer_outputs
            and (
                neural_scout_collector is None
                or hasattr(neural_scout_collector, "_layer_mass")
                or hasattr(neural_scout_collector, "_round_seen")
            )
        )
        if use_c_loop:
            from kimi_v7_tp8_loop_bridge import (
                kTp8LoopDefaultScoutMinMargin,
                kTp8LoopNumExpertsTotal,
                kTp8LoopNumLayersTotal,
                make_route_config,
            )

            route_cfg = make_route_config(
                n_experts=kNumExpertsTotal,
                k_active=eff_k_active,
                cache_bias=eff_cache_bias,
                max_cold_experts=eff_max_cold,
                allow_cold_cap=use_cold_cap,
                cold_anchor_only=eff_cold_anchor_only,
                cold_score_margin=eff_cold_score_margin,
                m_active_override=(-1 if m_active_override is None else int(m_active_override)),
            )
            scout_buf = None
            if neural_scout_collector is not None:
                scout_buf = getattr(self, "_tp8_c_loop_scout_buf", None)
                min_margin = float(getattr(neural_scout_collector, "min_score_margin", kTp8LoopDefaultScoutMinMargin))
                if scout_buf is None:
                    scout_buf = c_loop.create_scout_buffer(min_score_margin=min_margin)
                    self._tp8_c_loop_scout_buf = scout_buf
                else:
                    scout_buf.reset(min_score_margin=min_margin, n_experts=kNumExpertsTotal)

            last_only = not compute_logits_all_tokens
            out_rows = (1 if last_only else n_tok) if run_lm_head else 0
            h_normed_view = self._tp8_h_normed_buf[:out_rows] if run_lm_head else None
            # 状態依存ルーティング: ラウンド単位で `spec_branch_pool_cap` を O(1) 切替し終了後に原状復帰する
            restore_pool_cap: tuple[int, list[int] | None] | None = None
            if (
                spec_branch_pool_cap_override is not None
                and hasattr(c_loop, "set_spec_ffn_approx")
            ):
                prev_cap = int(getattr(c_loop, "_spec_branch_pool_cap", 0))
                prev_skip = getattr(c_loop, "_spec_layer_skip_indices", None)
                req_cap = max(0, int(spec_branch_pool_cap_override))
                if req_cap != prev_cap:
                    c_loop.set_spec_ffn_approx(branch_expert_pool_cap=req_cap, layer_skip_indices=prev_skip)
                    restore_pool_cap = (prev_cap, prev_skip)
            restore_sq2_active: int | None = None
            if sq2_active_neurons_override is not None and hasattr(self.moe, "set_sq2_active_neurons"):
                prev_sq2_active = int(self.moe.get_sq2_active_neurons())
                req_sq2_active = max(0, int(sq2_active_neurons_override))
                if req_sq2_active != prev_sq2_active:
                    self.moe.set_sq2_active_neurons(req_sq2_active)
                    restore_sq2_active = prev_sq2_active
            restore_sq2_layer_sched = False
            if sq2_layer_schedule_override is not None and hasattr(self.moe, "set_layer_sq2_schedule"):
                self.moe.set_layer_sq2_schedule(sq2_layer_schedule_override)
                restore_sq2_layer_sched = True
            restore_layer_m_sched = False
            if layer_m_schedule_override is not None and hasattr(c_loop, "set_override_layer_m_schedule"):
                c_loop.set_override_layer_m_schedule(layer_m_schedule_override)
                restore_layer_m_sched = True
            restore_scratch_only = False
            if sq2_scratch_only_miss and hasattr(self.moe, "set_sq2_scratch_only_miss"):
                self.moe.set_sq2_scratch_only_miss(True)
                restore_scratch_only = True
            use_gpu_stream_chain = bool(
                run_lm_head
                and logits_stay_on_gpu
                and (self.dspark_fast is self.fast)
                and self.lm_head_resident_int8
                and self.fast.has_single_finalize_to_lm_head_gpu_abi()
                and not bool(getattr(self, "disable_gpu_stream_chain", False))
            )
            l55_prune_meta: dict[str, Any] | None = None
            can_l55_prune = bool(
                l55_early_prune_probe is not None
                and tree_plan is not None
                and tree_token_ids is not None
                and tree_parent_idx is not None
                and n_tok >= 5
                and len(layers) == kNumLayersTotal
                and layers[0] == 0
                and getattr(self.fast, "_has_single_compact_abi", False)
                and getattr(self.fast, "_has_single_read_h_abi", False)
            )
            try:
                if can_l55_prune:
                    split_l = int(getattr(l55_early_prune_probe, "split_layer", 55))
                    layers_part1 = layers[: split_l + 1]
                    layers_part2 = layers[split_l + 1 :]
                    _, st1 = c_loop.run_step(
                        h_embed,
                        layers_part1,
                        anchor_tok,
                        route_cfg,
                        tree_plan=tree_plan,
                        save_snapshot=save_snapshot,
                        export_dsa_layer=-1,
                        custom_aux_slots=(aux_map if custom_aux else None),
                        run_lm_head=False,
                        last_token_only=False,
                        scout_buffer=scout_buf,
                        out_h_normed=None,
                    )
                    h_l55 = self.fast.read_single_h_host(n_tok)
                    l55_prune_meta = l55_early_prune_probe.prune_tree(
                        h_l55,
                        h_embed,
                        tree_token_ids,
                        tree_parent_idx,
                        tree_draft_probs,
                    )
                    if l55_prune_meta.get("pruned"):
                        keep_idx = l55_prune_meta["keep_indices"]
                        self.fast.single_compact_nodes(keep_idx)
                        eff_plan2 = build_tree_verify_plan(
                            l55_prune_meta["compact_token_ids"],
                            l55_prune_meta["compact_parent_idx"],
                        )
                        n_tok = len(keep_idx)
                        eff_anc2 = int(l55_prune_meta["compact_token_ids"][-1])
                        if run_lm_head and not use_gpu_stream_chain:
                            h_normed_view = self._tp8_h_normed_buf[: (1 if last_only else n_tok)]
                    else:
                        eff_plan2 = tree_plan
                        eff_anc2 = anchor_tok
                    _, st2 = c_loop.run_step(
                        None,
                        layers_part2,
                        eff_anc2,
                        route_cfg,
                        tree_plan=eff_plan2,
                        save_snapshot=save_snapshot,
                        export_dsa_layer=export_dsa_layer,
                        custom_aux_slots=(aux_map if custom_aux else None),
                        run_lm_head=(run_lm_head and not use_gpu_stream_chain),
                        last_token_only=last_only,
                        scout_buffer=None,
                        out_h_normed=(None if use_gpu_stream_chain else h_normed_view),
                        n_tok_override=n_tok,
                    )
                    c_step_stats = {
                        k: (st1[k] + st2[k] if isinstance(st1.get(k), (int, float)) and isinstance(st2.get(k), (int, float)) else st2.get(k))
                        for k in st2
                    }
                else:
                    _, c_step_stats = c_loop.run_step(
                        h_embed,
                        layers,
                        anchor_tok,
                        route_cfg,
                        tree_plan=tree_plan,
                        save_snapshot=save_snapshot,
                        export_dsa_layer=export_dsa_layer,
                        custom_aux_slots=(aux_map if custom_aux else None),
                        run_lm_head=(run_lm_head and not use_gpu_stream_chain),
                        last_token_only=last_only,
                        scout_buffer=scout_buf,
                        out_h_normed=(None if use_gpu_stream_chain else h_normed_view),
                    )
            finally:
                if restore_scratch_only:
                    self.moe.set_sq2_scratch_only_miss(False)
                if restore_layer_m_sched:
                    c_loop.set_override_layer_m_schedule(None)
                if restore_sq2_layer_sched:
                    self.moe.set_layer_sq2_schedule(None)
                if restore_sq2_active is not None:
                    self.moe.set_sq2_active_neurons(restore_sq2_active)
                if restore_pool_cap is not None:
                    c_loop.set_spec_ffn_approx(
                        branch_expert_pool_cap=restore_pool_cap[0],
                        layer_skip_indices=restore_pool_cap[1],
                    )

            if scout_buf is not None and neural_scout_collector is not None:
                if hasattr(neural_scout_collector, "_layer_mass"):
                    scout_buf.merge_into_collector(neural_scout_collector)
                    # StatisticalScoutPrior 向け: C++ Scout で観測した高寄与候補を `_layer_all_top_mass` へも反映
                    all_top_map = getattr(neural_scout_collector, "_layer_all_top_mass", None)
                    if isinstance(all_top_map, dict):
                        n_exp = int(scout_buf.struct.n_experts)
                        hits_2d = np.ctypeslib.as_array(scout_buf.struct.layer_hits).reshape(
                            kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
                        )[:, :n_exp]
                        mass_2d = np.ctypeslib.as_array(scout_buf.struct.layer_mass).reshape(
                            kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
                        )[:, :n_exp]
                        nz_l, nz_e = np.nonzero(hits_2d > 0)
                        for il_v, e_v in zip(nz_l.tolist(), nz_e.tolist()):
                            am = all_top_map.setdefault(il_v, {})
                            am[e_v] = am.get(e_v, 0.0) + float(mass_2d[il_v, e_v])
                elif hasattr(neural_scout_collector, "_round_seen"):
                    # Phase 4 DecodeNeuralDriftTracker へのゼロコールバック合流
                    n_exp = int(scout_buf.struct.n_experts)
                    hits_2d = np.ctypeslib.as_array(scout_buf.struct.layer_hits).reshape(
                        kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
                    )[:, :n_exp]
                    mass_2d = np.ctypeslib.as_array(scout_buf.struct.layer_mass).reshape(
                        kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
                    )[:, :n_exp]
                    margin_2d = np.ctypeslib.as_array(scout_buf.struct.layer_max_margin).reshape(
                        kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
                    )[:, :n_exp]
                    nz_l, nz_e = np.nonzero(hits_2d > 0)
                    for il_v, e_v in zip(nz_l.tolist(), nz_e.tolist()):
                        key = (il_v, e_v)
                        neural_scout_collector._round_seen.add(key)
                        neural_scout_collector._mass_sum[key] = (
                            neural_scout_collector._mass_sum.get(key, 0.0) + float(mass_2d[il_v, e_v])
                        )
                        m_val = float(margin_2d[il_v, e_v])
                        prev_m = neural_scout_collector._max_margin.get(key)
                        if prev_m is None or m_val > prev_m:
                            neural_scout_collector._max_margin[key] = m_val

            t_lm0 = time.monotonic()
            d_logits_info: tuple[int, int, int, int] | None = None
            if run_lm_head:
                if use_gpu_stream_chain:
                    d_logits_info = self.fast.single_finalize_to_lm_head_gpu(
                        "language_model.lm_head",
                        last_token_only=last_only,
                        n_tok=n_tok,
                    )
                    if d_logits_info is not None:
                        logits = np.empty((0, 0), dtype=np.float32)
                        h_final = np.empty((0, kHiddenSize), dtype=np.float32)
                    else:
                        # Fallback if GPU stream chain returned None
                        assert h_normed_view is not None
                        self.fast.lib.kimi_fast_single_finalize_hidden(
                            self.fast.handle,
                            h_normed_view.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            1 if last_only else 0,
                        )
                        logits = self.dspark_fast.linear_f32(h_normed_view, self._global_reader, "language_model.lm_head")
                        h_final = h_normed_view.copy()
                else:
                    assert h_normed_view is not None
                    if logits_stay_on_gpu:
                        d_logits_info = self.dspark_fast.linear_f32_gpu_ptr(
                            h_normed_view, "language_model.lm_head"
                        )
                    if d_logits_info is not None:
                        logits = np.empty((0, 0), dtype=np.float32)
                    else:
                        logits = self.dspark_fast.linear_f32(h_normed_view, self._global_reader, "language_model.lm_head")
                    h_final = h_normed_view.copy()
            else:
                h_final = np.empty((0, kHiddenSize), dtype=np.float32)
                logits = np.empty((0, 0), dtype=np.float32)
            lm_ms = (time.monotonic() - t_lm0) * 1000.0

            view, top_pages = self.get_dspark_export_view()
            self._forward_step_count += 1
            res_dict: dict[str, Any] = {
                "h_final": h_final,
                "layer_outputs": {},
                "logits": logits,
                "layer_timings": [],
                "c_loop_stats": c_step_stats,
                "lm_head_ms": round(lm_ms, 2),
                "step_total_ms": round((time.monotonic() - t_step0) * 1000.0, 2),
                "export_view": view,
                "export_pages": top_pages,
            }
            if d_logits_info is not None:
                res_dict["d_logits_ptr"] = d_logits_info[0]
                res_dict["d_logits_stream"] = d_logits_info[1]
                res_dict["d_logits_shape"] = (d_logits_info[2], d_logits_info[3])
            if l55_prune_meta is not None:
                res_dict["l55_prune_meta"] = l55_prune_meta
            return res_dict

        assert tp8 is not None
        assert self._tp8_r_logits_buf is not None
        assert self._tp8_x_lat_buf is not None
        tp8.begin_step(h_embed, anchor_tok)

        # C-contiguous スライスビュー (axis 0 スライスはコピーゼロかつ連続レイアウト保証)
        r_logits_view = self._tp8_r_logits_buf[:n_tok]
        x_lat_view = self._tp8_x_lat_buf[:n_tok]

        layer_timings: list[dict[str, Any]] = []
        layer_outputs: dict[int, np.ndarray] = {}

        for il in layers:
            # 既定の公式 DSpark 5 層 [76,80,84,88,92] は C++ `prepare_attention_layer_inputs` が自動 D2D 記録する。
            # 部分層検証などで独自 `aux_layer_ids` が指定された場合のみ明示スロット記録を行う。
            if custom_aux and il in aux_map:
                tp8.record_aux_hidden_slot(aux_map[il])

            if self.spec_prefetch and il >= 1:
                prev_e = self._prev_layer_exps.get(il)
                if prev_e is not None:
                    self.moe.prefetch_hint(il, prev_e, flags=kKisnPrefetchSq2Only | kKisnPrefetchFadvise)

            t_l0 = time.monotonic()
            t_a0 = t_l0
            if il in kDsaLayers0Indexed:
                is_exp = il == export_dsa_layer
                if tree_plan is not None:
                    tp8.dsa_layer_tree_step(il, tree_plan, is_export_layer=is_exp)
                else:
                    tp8.dsa_layer_step(il, is_export_layer=is_exp, anchor_token_id=anchor_tok)
                attn_kind = "DSA"
            else:
                if tree_plan is not None:
                    tp8.kda_layer_tree_step(il, tree_plan)
                else:
                    tp8.kda_layer_step(il, save_snapshot=save_snapshot)
                attn_kind = "KDA"
            attn_ms = (time.monotonic() - t_a0) * 1000.0

            t_m0 = time.monotonic()
            if il == 0:
                tp8.dense_mlp_step(0)
                moe_stats: dict[str, Any] = {"kind": "dense_mlp_situ_tp8"}
            else:
                tp8.moe_pre_step(il, r_logits_view, x_lat_view, launch_shared_async=True)
                r_probs = sigmoid(r_logits_view)
                r_bias = self._small_f32_cache[
                    f"language_model.model.layers.{il}.block_sparse_moe.gate.e_score_correction_bias"
                ]
                hot_mask = self.moe.get_layer_hot_bitmap(il) if need_hot_bitmap else None
                if neural_scout_collector is not None:
                    neural_scout_collector.observe_layer(il, r_probs, r_bias, hot_mask, self.nozo_active_experts)
                exp_ids, route_w, nozo_route_stats = select_nozo_routed_experts(
                    r_probs=r_probs,
                    r_bias=r_bias,
                    k_active=self.nozo_active_experts,
                    hot_mask=hot_mask,
                    cache_bias=self.nozo_cache_bias,
                    max_cold_experts=eff_max_cold,
                    allow_cold_cap=use_cold_cap,
                    cold_anchor_only=eff_cold_anchor_only,
                    cold_score_margin=eff_cold_score_margin,
                )
                m_layer = (
                    int(m_active_override)
                    if m_active_override is not None
                    else self.nozo_layer_m_schedule.get(il, m_use)
                )
                if self.spec_prefetch:
                    self._prev_layer_exps[il] = np.unique(exp_ids)

                sq2_p = self.moe_dir / f"layer_{il:02d}_h64sq2.bin"
                fine_p = self.moe_dir / f"layer_{il:02d}_h64sq4_fine.bin"
                y_lat, rt_stats = self.moe.forward_layer(sq2_p, fine_p, x_lat_view, exp_ids, route_w, m_layer)
                if self.moe_evict_pagecache:
                    self.moe.evict_layer_pagecache(il)
                # `kimi_tp8_moe_post_step` 内部で 1 回だけ RMSNorm 適用済みのため生 `y_lat` を渡す
                tp8.moe_post_step(il, y_lat, add_cached_shared=True)
                moe_stats = {
                    "kind": f"latent_moe_hybrid_sq4_m{m_layer}_tp8",
                    "unique_experts": int(len(np.unique(exp_ids))),
                    "nozo_m_active": m_layer,
                    **nozo_route_stats,
                    **rt_stats,
                }
            mlp_ms = (time.monotonic() - t_m0) * 1000.0

            if return_layer_outputs:
                layer_outputs[il] = tp8.read_h_host(0, n_tok=n_tok)

            layer_timings.append({
                "layer": il,
                "attn_kind": attn_kind,
                "attn_ms": round(attn_ms, 2),
                "mlp_ms": round(mlp_ms, 2),
                "total_ms": round((time.monotonic() - t_l0) * 1000.0, 2),
                "h_rms": 0.0,
                "finite": True,
                "moe": moe_stats,
            })

        t_lm0 = time.monotonic()
        if run_lm_head:
            last_only = not compute_logits_all_tokens
            out_rows = 1 if last_only else n_tok
            h_normed_view = self._tp8_h_normed_buf[:out_rows]
            tp8.finalize_hidden(h_normed_view, last_token_only=last_only)
            logits = self.dspark_fast.linear_f32(h_normed_view, self._global_reader, "language_model.lm_head")
            h_final = h_normed_view.copy()
        else:
            h_final = np.empty((0, kHiddenSize), dtype=np.float32)
            logits = np.empty((0, 0), dtype=np.float32)
        lm_ms = (time.monotonic() - t_lm0) * 1000.0

        view, top_pages = tp8.get_dspark_export()
        self._forward_step_count += 1
        return {
            "h_final": h_final,
            "layer_outputs": layer_outputs,
            "logits": logits,
            "layer_timings": layer_timings,
            "lm_head_ms": round(lm_ms, 2),
            "step_total_ms": round((time.monotonic() - t_step0) * 1000.0, 2),
            "export_view": view,
            "export_pages": top_pages,
        }

    def _forward_step_tp8(
        self,
        token_ids: list[int],
        layers: list[int],
        *,
        save_snapshot: bool = False,
        compute_logits_all_tokens: bool = False,
        aux_layer_ids: tuple[int, ...] = kOfficialDsparkAuxLayerIds,
        m_active_override: int | None = None,
        tree_plan: KisnTreeVerifyPlan | None = None,
        allow_cold_cap: bool | None = None,
        return_layer_outputs: bool = False,
        neural_scout_collector: Any | None = None,
        max_cold_override: int | None = None,
        active_k_override: int | None = None,
        spec_branch_pool_cap_override: int | None = None,
        cache_bias_override: float | None = None,
        sq2_active_neurons_override: int | None = None,
        sq2_layer_schedule_override: dict[int, int] | None = None,
        layer_m_schedule_override: dict[int, int] | None = None,
        sq2_scratch_only_miss: bool = False,
        logits_stay_on_gpu: bool = False,
        l55_early_prune_probe: Any | None = None,
        tree_token_ids: list[int] | None = None,
        tree_parent_idx: list[int] | None = None,
        tree_draft_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        """TP8 順伝播エントリ: `tree_plan` または 32 トークン超過の直接プリフィルを安全にチャンク処理する。"""
        if tree_plan is not None or len(token_ids) <= kMaxStepTokens:
            return self._forward_step_tp8_chunk(
                token_ids,
                layers,
                save_snapshot=save_snapshot,
                compute_logits_all_tokens=compute_logits_all_tokens,
                aux_layer_ids=aux_layer_ids,
                m_active_override=m_active_override,
                tree_plan=tree_plan,
                allow_cold_cap=allow_cold_cap,
                return_layer_outputs=return_layer_outputs,
                run_lm_head=True,
                neural_scout_collector=neural_scout_collector,
                max_cold_override=max_cold_override,
                active_k_override=active_k_override,
                spec_branch_pool_cap_override=spec_branch_pool_cap_override,
                cache_bias_override=cache_bias_override,
                sq2_active_neurons_override=sq2_active_neurons_override,
                sq2_layer_schedule_override=sq2_layer_schedule_override,
                layer_m_schedule_override=layer_m_schedule_override,
                sq2_scratch_only_miss=sq2_scratch_only_miss,
                logits_stay_on_gpu=logits_stay_on_gpu,
                l55_early_prune_probe=l55_early_prune_probe,
                tree_token_ids=tree_token_ids,
                tree_parent_idx=tree_parent_idx,
                tree_draft_probs=tree_draft_probs,
            )

        t_all0 = time.monotonic()
        total_len = len(token_ids)
        logits_parts: list[np.ndarray] = []
        h_parts: list[np.ndarray] = []
        last_res: dict[str, Any] = {}
        pos = 0
        while pos < total_len:
            chunk = token_ids[pos : pos + kMaxStepTokens]
            is_last = (pos + len(chunk)) >= total_len
            need_head = bool(compute_logits_all_tokens or is_last)
            last_res = self._forward_step_tp8_chunk(
                chunk,
                layers,
                save_snapshot=(save_snapshot and is_last),
                compute_logits_all_tokens=compute_logits_all_tokens,
                aux_layer_ids=aux_layer_ids,
                m_active_override=m_active_override,
                tree_plan=None,
                allow_cold_cap=allow_cold_cap,
                return_layer_outputs=(return_layer_outputs and is_last),
                run_lm_head=need_head,
                neural_scout_collector=neural_scout_collector,
                max_cold_override=max_cold_override,
            )
            if compute_logits_all_tokens:
                logits_parts.append(last_res["logits"])
                h_parts.append(last_res["h_final"])
            pos += len(chunk)

        if compute_logits_all_tokens and logits_parts:
            last_res["logits"] = np.concatenate(logits_parts, axis=0)
            last_res["h_final"] = np.concatenate(h_parts, axis=0)
        last_res["step_total_ms"] = round((time.monotonic() - t_all0) * 1000.0, 2)
        return last_res

    def forward_step(
        self,
        token_ids: list[int],
        layers: list[int],
        save_snapshot: bool = False,
        compute_logits_all_tokens: bool = False,
        aux_layer_ids: tuple[int, ...] = kOfficialDsparkAuxLayerIds,
        m_active_override: int | None = None,
        tree_plan: KisnTreeVerifyPlan | None = None,
        allow_cold_cap: bool | None = None,
        return_layer_outputs: bool = False,
        neural_scout_collector: Any | None = None,
        max_cold_override: int | None = None,
        active_k_override: int | None = None,
        spec_branch_pool_cap_override: int | None = None,
        cache_bias_override: float | None = None,
        sq2_active_neurons_override: int | None = None,
        sq2_layer_schedule_override: dict[int, int] | None = None,
        layer_m_schedule_override: dict[int, int] | None = None,
        sq2_scratch_only_miss: bool = False,
        logits_stay_on_gpu: bool = False,
        l55_early_prune_probe: Any | None = None,
        tree_token_ids: list[int] | None = None,
        tree_parent_idx: list[int] | None = None,
        tree_draft_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        """増分キャッシュを用いて `token_ids` (`T>=1`) または `tree_plan` (オプトイン) を全指定層で順伝播する。"""
        c_loop = getattr(self, "_tp8_c_loop", None)
        use_single_c_loop = (
            not self.spine_tp8
            and c_loop is not None
            and not return_layer_outputs
            and (
                neural_scout_collector is None
                or hasattr(neural_scout_collector, "_layer_mass")
                or hasattr(neural_scout_collector, "_round_seen")
            )
        )
        if self.spine_tp8 or use_single_c_loop:
            return self._forward_step_tp8(
                token_ids,
                layers,
                save_snapshot=save_snapshot,
                compute_logits_all_tokens=compute_logits_all_tokens,
                aux_layer_ids=aux_layer_ids,
                m_active_override=m_active_override,
                tree_plan=tree_plan,
                allow_cold_cap=allow_cold_cap,
                return_layer_outputs=return_layer_outputs,
                neural_scout_collector=neural_scout_collector,
                max_cold_override=max_cold_override,
                active_k_override=active_k_override,
                spec_branch_pool_cap_override=spec_branch_pool_cap_override,
                cache_bias_override=cache_bias_override,
                sq2_active_neurons_override=sq2_active_neurons_override,
                sq2_layer_schedule_override=sq2_layer_schedule_override,
                layer_m_schedule_override=layer_m_schedule_override,
                sq2_scratch_only_miss=sq2_scratch_only_miss,
                logits_stay_on_gpu=logits_stay_on_gpu,
                l55_early_prune_probe=l55_early_prune_probe,
                tree_token_ids=tree_token_ids,
                tree_parent_idx=tree_parent_idx,
                tree_draft_probs=tree_draft_probs,
            )
        t_step0 = time.monotonic()
        if tree_plan is not None:
            token_ids = [int(tree_plan.token_ids[i]) for i in range(int(tree_plan.n_nodes))]
            compute_logits_all_tokens = True
        m_use = self.m_active if m_active_override is None else int(m_active_override)
        aux_map = {lid: slot for slot, lid in enumerate(aux_layer_ids)}
        dsa_in_layers = [il for il in layers if il in kDsaLayers0Indexed]
        export_dsa_layer = dsa_in_layers[-1] if dsa_in_layers else -1
        # 直近最大 4 DSA 層 (本番: L83/L87/L91 + L92) の集約ページ選出用に直前 3 層をマーク
        agg_indexer_dsa_layers = set(dsa_in_layers[-kDsparkTopPageAggLayers:-1]) if len(dsa_in_layers) > 1 else set()
        anchor_tok = int(token_ids[-1])

        h = self._global_reader.read_bf16_rows_f32("language_model.model.embed_tokens.weight", token_ids)
        resi_stack: list[np.ndarray] = []
        layer_timings: list[dict[str, Any]] = []
        layer_outputs: dict[int, np.ndarray] = {}

        for il in layers:
            # DSpark 公式契約: `dflash.target_layers = [76, 80, 84, 88, 92]` は層 il へ入る `inpL`
            if il in aux_map:
                self.fast.record_aux_hidden(aux_map[il], h)

            # オプトイン投機先読み: 注意計算 (~50ms) の裏で前ステップ同層アクティブエキスパートを OS 先読み
            if self.spec_prefetch and il >= 1:
                prev_e = self._prev_layer_exps.get(il)
                if prev_e is not None:
                    self.moe.prefetch_hint(il, prev_e, flags=kKisnPrefetchSq2Only | kKisnPrefetchFadvise)

            t_l0 = time.monotonic()
            sb = self._layer_spine_bridge(il)
            r: SafetensorsShardReader | None = None if il in self._pinned_layers else self._get_layer_reader(il)
            p_l = f"language_model.model.layers.{il}"
            prefix_sum = h
            cur = attn_res_mix(
                prefix_sum,
                resi_stack,
                self._read_small_f32(r, f"{p_l}.self_attention_res_norm.weight"),
                self._read_small_f32(r, f"{p_l}.self_attention_res_proj.weight"),
            )
            banked = False
            if il % kAttnResBlockSize == 0:
                resi_stack.append(prefix_sum.copy())
                banked = True

            # オプトイン Pre-Attention Self-Router 直接ピン留め非同期 SQ2 先読み:
            # Attention 実行 (~65 ms) の直前に同層ルータ `gate` を `<1 ms` 適用し、予測 Top-16
            # エキスパート (実 Kimi L01..L16 平均再現率 71.4%、深層 L15 で 97.8%) をピン留め RAM へ先読み開始。
            if self.preattn_prefetch and il >= 1:
                p_g_pre = f"{p_l}.block_sparse_moe.gate"
                pre_m = rms_norm(
                    attn_res_mix(
                        prefix_sum,
                        resi_stack,
                        self._read_small_f32(r, f"{p_l}.mlp_res_norm.weight"),
                        self._read_small_f32(r, f"{p_l}.mlp_res_proj.weight"),
                    ),
                    self._read_small_f32(r, f"{p_l}.post_attention_layernorm.weight"),
                )
                rp_pre = sigmoid(sb.linear_f32(pre_m, r, p_g_pre))
                sel_pre = rp_pre + self._read_small_f32(r, f"{p_g_pre}.e_score_correction_bias")[None, :]
                k_pre = self.nozo_active_experts
                pred_exps = np.argpartition(sel_pre, -k_pre, axis=-1)[:, -k_pre:].astype(np.int32)
                self.moe.start_sq2_prefetch(self.moe_dir / f"layer_{il:02d}_h64sq2.bin", pred_exps)

            cur = rms_norm(cur, self._read_small_f32(r, f"{p_l}.input_layernorm.weight"))
            t_a0 = time.monotonic()
            if il in kDsaLayers0Indexed:
                attn_out = self._forward_dsa_fast(
                    cur, r, il, is_export_layer=(il == export_dsa_layer), anchor_token_id=anchor_tok,
                    tree_plan=tree_plan, need_agg_indexer=(il in agg_indexer_dsa_layers),
                )
                attn_kind = "DSA"
            else:
                attn_out = self._forward_kda_fast(
                    cur, r, il, save_snapshot=save_snapshot, tree_plan=tree_plan
                )
                attn_kind = "KDA"
            attn_ms = (time.monotonic() - t_a0) * 1000.0

            prefix_sum = attn_out if banked else (prefix_sum + attn_out)
            cur = attn_res_mix(
                prefix_sum,
                resi_stack,
                self._read_small_f32(r, f"{p_l}.mlp_res_norm.weight"),
                self._read_small_f32(r, f"{p_l}.mlp_res_proj.weight"),
            )
            cur = rms_norm(cur, self._read_small_f32(r, f"{p_l}.post_attention_layernorm.weight"))

            t_m0 = time.monotonic()
            if il == 0:
                use_aux_l0 = (
                    self.aux_spine_fast is not None
                    and self._spine_executor is not None
                    and il not in self._pinned_layers
                    and sb is self.fast
                )
                if use_aux_l0:
                    assert self.aux_spine_fast is not None and self._spine_executor is not None
                    fut_u = self._spine_executor.submit(self.aux_spine_fast.linear_f32, cur, r, f"{p_l}.mlp.up_proj")
                    g = sb.linear_f32(cur, r, f"{p_l}.mlp.gate_proj")
                    u = fut_u.result()
                    ffn_out = sb.linear_f32(situ_glu(g, u), r, f"{p_l}.mlp.down_proj")
                else:
                    ffn_out = sb.resident_shared_mlp_f32(
                        cur, r, f"{p_l}.mlp.gate_proj", f"{p_l}.mlp.up_proj", f"{p_l}.mlp.down_proj"
                    )
                moe_stats: dict[str, Any] = {"kind": "dense_mlp_situ"}
            else:
                # Router gate + routed_expert_down_proj + Shared Experts + Routed MoE + Post-MoE
                p_g = f"{p_l}.block_sparse_moe.gate"
                p_down = f"{p_l}.block_sparse_moe.routed_expert_down_proj"
                p_up = f"{p_l}.block_sparse_moe.routed_expert_up_proj"
                p_sh = f"{p_l}.block_sparse_moe.shared_experts"
                routed_norm_w = self._read_small_f32(r, f"{p_l}.block_sparse_moe.routed_expert_norm.weight")
                use_fused_moe = (
                    il in self._pinned_layers
                    and int(cur.shape[0]) <= kMaxStepTokens
                    and sb.can_fused_moe_layer(p_l)
                )

                if use_fused_moe:
                    # Wave V3 1-Call 融合 Pre-MoE: `cur` 1 回 H2D 保持 -> gate + routed_down を 1 パック D2H
                    r_logits_opt, x_lat = sb.moe_pre_proj_fused(cur, p_g, p_down)
                    r_logits = r_logits_opt if r_logits_opt is not None else sb.linear_f32(cur, r, p_g)
                else:
                    r_logits = sb.linear_f32(cur, r, p_g)
                    x_lat = None  # 下流で取得

                r_probs = sigmoid(r_logits)
                r_bias = self._read_small_f32(r, f"{p_g}.e_score_correction_bias")
                eff_max_cold = (
                    self.nozo_max_cold_experts_per_layer if max_cold_override is None else int(max_cold_override)
                )
                explicit_unlimited_cold = max_cold_override is not None and int(max_cold_override) < 0
                eff_cold_anchor_only = (
                    False
                    if explicit_unlimited_cold
                    else self._effective_cold_anchor_only(tree_plan, compute_logits_all_tokens)
                )
                eff_cold_score_margin = (
                    0.0
                    if explicit_unlimited_cold
                    else self._effective_cold_score_margin(tree_plan, compute_logits_all_tokens)
                )
                eff_k_active = (
                    self.nozo_active_experts
                    if active_k_override is None
                    else max(1, min(int(active_k_override), kActiveExpertsTopK))
                )
                eff_cache_bias = (
                    self.nozo_cache_bias if cache_bias_override is None else float(cache_bias_override)
                )
                need_hot_bitmap = (
                    eff_cache_bias > 0.0
                    or eff_max_cold >= 0
                    or eff_cold_anchor_only
                    or eff_cold_score_margin > 0.0
                    or neural_scout_collector is not None
                ) and hasattr(self.moe, "get_layer_hot_bitmap")
                hot_mask = self.moe.get_layer_hot_bitmap(il) if need_hot_bitmap else None
                if neural_scout_collector is not None:
                    neural_scout_collector.observe_layer(il, r_probs, r_bias, hot_mask, eff_k_active)
                use_cold_cap = (self._forward_step_count > 0) if allow_cold_cap is None else bool(allow_cold_cap)
                exp_ids, route_w, nozo_route_stats = select_nozo_routed_experts(
                    r_probs=r_probs,
                    r_bias=r_bias,
                    k_active=eff_k_active,
                    hot_mask=hot_mask,
                    cache_bias=eff_cache_bias,
                    max_cold_experts=eff_max_cold,
                    allow_cold_cap=use_cold_cap,
                    cold_anchor_only=eff_cold_anchor_only,
                    cold_score_margin=eff_cold_score_margin,
                )

                # Kimi-Nozo 深度適応 `m_active` スケジュール (`m_active_override` 指定時は明示上書きを優先)
                m_layer = (
                    int(m_active_override)
                    if m_active_override is not None
                    else self.nozo_layer_m_schedule.get(il, m_use)
                )

                if self.spec_prefetch:
                    self._prev_layer_exps[il] = np.unique(exp_ids)

                sq2_p = self.moe_dir / f"layer_{il:02d}_h64sq2.bin"
                fine_p = self.moe_dir / f"layer_{il:02d}_h64sq4_fine.bin"

                if use_fused_moe:
                    assert x_lat is not None
                    # 0-PCIe 非同期 Shared-Expert 起動 (`d_moe_cur_buf` 直読 -> `d_moe_shared_buf` 保持, ~15 us 投入):
                    # 10-GPU `self.moe.forward_layer` の裏でハードウェア並列実行し ThreadPool 起動コストもゼロ化!
                    sb.resident_shared_mlp_cached_cur(
                        f"{p_sh}.gate_proj",
                        f"{p_sh}.up_proj",
                        f"{p_sh}.down_proj",
                        int(cur.shape[0]),
                        sync_stream=False,
                    )
                    y_lat, rt_stats = self.moe.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, m_layer)
                    if self.moe_evict_pagecache:
                        self.moe.evict_layer_pagecache(il)
                    # Wave V3 1-Call 融合 Post-MoE: `y_lat` 1 H2D -> GPU RMSNorm -> `up_proj` -> `+ d_moe_shared_buf` -> 1 D2H
                    ffn_out = sb.moe_post_proj_fused(
                        y_lat, p_up, routed_norm_w, norm_layer_idx=il, add_cached_shared=True
                    )
                else:
                    x_lat = sb.linear_f32(cur, r, p_down)
                    # 従来経路: オプトイン並列実行 (`_moe_executor`) または逐次実行
                    if self._moe_executor is not None:
                        fut_moe = self._moe_executor.submit(
                            self.moe.forward_layer, sq2_p, fine_p, x_lat, exp_ids, route_w, m_layer
                        )
                        y_shared = sb.resident_shared_mlp_f32(
                            cur, r, f"{p_sh}.gate_proj", f"{p_sh}.up_proj", f"{p_sh}.down_proj"
                        )
                        y_lat, rt_stats = fut_moe.result()
                    else:
                        y_lat, rt_stats = self.moe.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, m_layer)
                        y_shared = sb.resident_shared_mlp_f32(
                            cur, r, f"{p_sh}.gate_proj", f"{p_sh}.up_proj", f"{p_sh}.down_proj"
                        )
                    if self.moe_evict_pagecache:
                        self.moe.evict_layer_pagecache(il)
                    y_routed = sb.linear_f32(rms_norm(y_lat, routed_norm_w), r, p_up)
                    ffn_out = y_routed + y_shared

                moe_stats = {
                    "kind": f"latent_moe_hybrid_sq4_m{m_layer}",
                    "unique_experts": int(len(np.unique(exp_ids))),
                    "nozo_m_active": m_layer,
                    **nozo_route_stats,
                    **rt_stats,
                }
            mlp_ms = (time.monotonic() - t_m0) * 1000.0
            h = prefix_sum + ffn_out
            layer_outputs[il] = h
            layer_timings.append({
                "layer": il,
                "attn_kind": attn_kind,
                "attn_ms": round(attn_ms, 2),
                "mlp_ms": round(mlp_ms, 2),
                "total_ms": round((time.monotonic() - t_l0) * 1000.0, 2),
                "h_rms": round(float(np.sqrt(np.mean(h * h))), 5),
                "finite": bool(np.all(np.isfinite(h))),
                "moe": moe_stats,
            })

        # Global Output Head (output_attn_res -> model.norm -> lm_head)
        # 3-GPU ハイブリッド時は常駐 INT8-g128 の V100 GPU 8 (`self.dspark_fast`) で lm_head を ~12 ms 実行
        t_lm0 = time.monotonic()
        h_final = attn_res_mix(
            h,
            resi_stack,
            self._read_small_f32(self._global_reader, "language_model.model.output_attn_res_norm.weight"),
            self._read_small_f32(self._global_reader, "language_model.model.output_attn_res_proj.weight"),
        )
        h_head_in = h_final if compute_logits_all_tokens else h_final[-1:]
        h_normed = rms_norm(h_head_in, self._read_small_f32(self._global_reader, "language_model.model.norm.weight"))
        lm_bridge = self.dspark_fast if self.lm_head_resident_int8 else self.fast
        logits = lm_bridge.linear_f32(h_normed, self._global_reader, "language_model.lm_head")
        lm_ms = (time.monotonic() - t_lm0) * 1000.0

        view, top_pages = self.fast.get_dspark_export()
        self._forward_step_count += 1
        return {
            "h_final": h_final,
            "layer_outputs": layer_outputs,
            "logits": logits,
            "layer_timings": layer_timings,
            "lm_head_ms": round(lm_ms, 2),
            "step_total_ms": round((time.monotonic() - t_step0) * 1000.0, 2),
            "export_view": view,
            "export_pages": top_pages,
        }


def run_python_fp32_reference(
    runner: KimiV7FastRunner, token_ids: list[int], layers: list[int]
) -> dict[str, Any]:
    """封印済み `kimi_v7_inference_proto.py` 参照パスで同一層・同一入力を FP32 計算する。"""
    t0 = time.monotonic()
    h = runner._global_reader.read_bf16_rows_f32("language_model.model.embed_tokens.weight", token_ids)
    resi_stack: list[np.ndarray] = []
    layer_outputs: dict[int, np.ndarray] = {}
    for il in layers:
        r = runner._get_layer_reader(il)
        p_l = f"language_model.model.layers.{il}"
        prefix_sum = h
        cur = attn_res_mix(
            prefix_sum,
            resi_stack,
            r.read_f32(f"{p_l}.self_attention_res_norm.weight"),
            r.read_f32(f"{p_l}.self_attention_res_proj.weight"),
        )
        banked = False
        if il % kAttnResBlockSize == 0:
            resi_stack.append(prefix_sum.copy())
            banked = True
        cur = rms_norm(cur, r.read_f32(f"{p_l}.input_layernorm.weight"))
        if il in kDsaLayers0Indexed:
            attn_out, _ = forward_dsa_layer(cur, r, il)
        else:
            attn_out = forward_kda_layer(cur, r, il)
        prefix_sum = attn_out if banked else (prefix_sum + attn_out)
        cur = attn_res_mix(
            prefix_sum,
            resi_stack,
            r.read_f32(f"{p_l}.mlp_res_norm.weight"),
            r.read_f32(f"{p_l}.mlp_res_proj.weight"),
        )
        cur = rms_norm(cur, r.read_f32(f"{p_l}.post_attention_layernorm.weight"))
        if il == 0:
            g = r.linear_f32(cur, f"{p_l}.mlp.gate_proj")
            u = r.linear_f32(cur, f"{p_l}.mlp.up_proj")
            ffn_out = r.linear_f32(situ_glu(g, u), f"{p_l}.mlp.down_proj")
        else:
            exp_ids, route_w = route_top16(cur, r, il)
            x_lat = r.linear_f32(cur, f"{p_l}.block_sparse_moe.routed_expert_down_proj")
            sq2_p = runner.moe_dir / f"layer_{il:02d}_h64sq2.bin"
            fine_p = runner.moe_dir / f"layer_{il:02d}_h64sq4_fine.bin"
            y_lat, _ = runner.moe.forward_layer(sq2_p, fine_p, x_lat, exp_ids, route_w, runner.m_active)
            routed_norm_w = r.read_f32(f"{p_l}.block_sparse_moe.routed_expert_norm.weight")
            y_routed = r.linear_f32(rms_norm(y_lat, routed_norm_w), f"{p_l}.block_sparse_moe.routed_expert_up_proj")
            sh_g = r.linear_f32(cur, f"{p_l}.block_sparse_moe.shared_experts.gate_proj")
            sh_u = r.linear_f32(cur, f"{p_l}.block_sparse_moe.shared_experts.up_proj")
            y_shared = r.linear_f32(situ_glu(sh_g, sh_u), f"{p_l}.block_sparse_moe.shared_experts.down_proj")
            ffn_out = y_routed + y_shared
        h = prefix_sum + ffn_out
        layer_outputs[il] = h

    h_final = attn_res_mix(
        h,
        resi_stack,
        runner._global_reader.read_f32("language_model.model.output_attn_res_norm.weight"),
        runner._global_reader.read_f32("language_model.model.output_attn_res_proj.weight"),
    )
    h_last = rms_norm(h_final[-1:], runner._global_reader.read_f32("language_model.model.norm.weight"))
    logits = runner._global_reader.linear_f32(h_last, "language_model.lm_head")
    return {
        "h_final": h_final,
        "layer_outputs": layer_outputs,
        "logits": logits,
        "total_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def run_synthetic_long_ctx_export_test(fast: FastSpineBridge) -> dict[str, Any]:
    """256 トークン (16 ページ) + 4 DSA 層 (L83/L87/L91/L92) 合成テストで
    Multi-DSA Top-8 (+ p+1 隣接・page 0 シンク・末尾) およびロールバック整合性を厳密検証する。"""
    fast.reset_cache()
    rng = np.random.default_rng(42)
    dsa_4 = [83, 87, 91, 92]
    n_prefill = 250  # pages 0..15 (page 15 = 240..249)
    n_verify = 6     # total 256 -> page 15 = 240..255
    needle_page = 5  # tokens 80..95

    # 4 DSA 層のうち L83/L87/L91 が needle_page=5 を強く指し、L92 単体は別ページ 10 を指す状況を構築
    # -> 4 層集約が有効なら page 5 および隣接 page 6 (p+1) が必ず選出される!
    for idx_l, lid in enumerate(dsa_4):
        q_cat = rng.standard_normal((n_prefill, kNumHeads, kMlaKvLoraRank + kMlaQkRopeDim)).astype(np.float32) * 0.05
        kv_cmpr = rng.standard_normal((n_prefill, kMlaKvLoraRank)).astype(np.float32) * 0.05
        k_pe = rng.standard_normal((n_prefill, kMlaQkRopeDim)).astype(np.float32) * 0.05
        ik = np.zeros((n_prefill, kIdxHeadDim), dtype=np.float32)
        ik[:, 0] = 0.01
        if lid != 92:
            ik[needle_page * 16 + 4, 1] = 10.0  # needle on page 5
        else:
            ik[10 * 16 + 2, 1] = 5.0            # L92-only distractor on page 10
        iq = np.zeros((n_prefill, kIdxNumHeads, kIdxHeadDim), dtype=np.float32)
        iq[:, :, 1] = 1.0
        iw = np.ones((n_prefill, kIdxNumHeads), dtype=np.float32)
        fast.dsa_step(lid, q_cat, kv_cmpr, k_pe, iq, ik, iw, is_export_layer=(lid == 92), anchor_token_id=777)

    v_pre, pages_pre = fast.get_dspark_export()
    gen_pre = int(v_pre.kv_generation_id)

    # 6 トークン投機検証 (250 -> 256) を流し、先頭 2 トークン採択で 252 へロールバック
    for lid in dsa_4:
        q_v = rng.standard_normal((n_verify, kNumHeads, kMlaKvLoraRank + kMlaQkRopeDim)).astype(np.float32) * 0.05
        kc_v = rng.standard_normal((n_verify, kMlaKvLoraRank)).astype(np.float32) * 0.05
        kp_v = rng.standard_normal((n_verify, kMlaQkRopeDim)).astype(np.float32) * 0.05
        ik_v = np.zeros((n_verify, kIdxHeadDim), dtype=np.float32)
        ik_v[5, 2] = 50.0  # 棄却されるはずの 6 トークン目に強いダミースパイク
        iq_v = np.zeros((n_verify, kIdxNumHeads, kIdxHeadDim), dtype=np.float32)
        iq_v[:2, :, 1] = 1.0   # 採択トークンは needle (dim 1) を指す
        iq_v[5, :, 2] = 1.0    # 棄却トークンは dim 2 を指す
        iw_v = np.ones((n_verify, kIdxNumHeads), dtype=np.float32)
        fast.dsa_step(lid, q_v, kc_v, kp_v, iq_v, ik_v, iw_v, is_export_layer=(lid == 92), anchor_token_id=999)

    v_ver, pages_ver = fast.get_dspark_export()
    gen_ver = int(v_ver.kv_generation_id)
    fast.rollback(252, new_anchor_token_id=888)
    v_rb, pages_rb = fast.get_dspark_export()
    gen_rb = int(v_rb.kv_generation_id)

    ok_multi_dsa = (
        len(pages_pre) == 8
        and 0 in pages_pre
        and 15 in pages_pre
        and needle_page in pages_pre
        and (needle_page + 1) in pages_pre
        and pages_pre == sorted(set(pages_pre))
    )
    ok_rb = (
        gen_rb > gen_ver > gen_pre
        and int(v_rb.ctx_len) == 252
        and int(v_rb.anchor_pos) == 251
        and int(v_rb.anchor_token_id) == 888
        and needle_page in pages_rb
        and (needle_page + 1) in pages_rb
        and all(0 <= p <= 15 for p in pages_rb)
    )
    return {
        "pass": bool(ok_multi_dsa and ok_rb),
        "pages_prefill_250": pages_pre,
        "pages_verify_256": pages_ver,
        "pages_after_rollback_252": pages_rb,
        "gen_pre": gen_pre,
        "gen_ver": gen_ver,
        "gen_rb": gen_rb,
        "export_view_after_rollback": v_rb.to_summary_dict(pages_rb),
    }


def run_verify_fast_suite(args: argparse.Namespace) -> dict[str, Any]:
    tok = PureTiktokenBPE(args.tok_model)
    token_ids = tok.encode(args.prompt, add_bos=True)
    # 最低 13 トークン確保（10 + 3 分割・10 + 6 ロールバック試験用）
    extra_ids = tok.encode(" Jupiter is famous for its Great Red Spot.", add_bos=False)
    long_ids = (token_ids + extra_ids)[:16]
    prefill_ids = long_ids[:13]

    moe_gpus_parsed = (
        [int(x) for x in args.moe_gpu_indices.split(",") if x.strip()]
        if args.moe_gpu_indices
        else None
    )
    spine_gpus_parsed = (
        [int(x) for x in args.spine_gpu_indices.split(",") if x.strip()]
        if args.spine_gpu_indices
        else None
    )
    with KimiV7FastRunner(
        store_root=args.store_root,
        fast_lib_path=args.fast_lib,
        moe_lib_path=args.moe_lib,
        m_active=args.m_active,
        io_threads=args.threads,
        gpu_idx=args.spine_gpu_idx,
        moe_gpu_idx=args.moe_gpu_idx,
        moe_gpu_indices=moe_gpus_parsed,
        dspark_gpu_idx=args.dspark_gpu_idx,
        aux_spine_gpu_idx=args.aux_spine_gpu_idx,
        resident_lm_head_int8=args.resident_int8,
        overlap_shared_moe=args.overlap_shared_moe,
        spec_prefetch=args.spec_prefetch,
        preattn_prefetch=args.preattn_prefetch,
        moe_evict_pagecache=args.moe_evict_pagecache,
        spine_gpu_indices=spine_gpus_parsed,
        resident_spine=args.resident_spine,
        spine_min_free_mib=args.spine_min_free_mib,
        spine_bf16_as_int8=getattr(args, "spine_bf16_as_int8", False),
        spine_mxfp8_as_nvfp4=getattr(args, "spine_mxfp8_as_nvfp4", False),
        spine_quant_profile=getattr(args, "spine_quant_profile", "balanced"),
        gb10_l2_pin_mib=getattr(args, "gb10_l2_pin_mib", 0),
        spine_tp8=getattr(args, "spine_tp8", False),
        spine_tp8_lib_path=getattr(args, "spine_tp8_lib", kDefaultSpineTp8LibPath),
        tp8_spine_quant_profile=getattr(args, "tp8_spine_quant_profile", "none"),
        tp8_c_loop=getattr(args, "tp8_c_loop", False),
        tp8_c_loop_lib_path=getattr(args, "tp8_c_loop_lib", kDefaultTp8LoopLibPath),
    ) as runner:
        dev_info = runner.fast.get_device_info()
        print(
            f"[VERIFY] Spine GPUs={runner.spine_gpu_indices} (primary={runner.spine_gpu_idx} {dev_info['sm']}, "
            f"free={dev_info['free_mib']} MiB, spine_tp8={runner.spine_tp8}, resident_spine={runner.resident_spine} "
            f"pinned={len(runner._pinned_layers)}L open_readers={len(runner._layer_readers)}) | "
            f"MoE GPUs={runner.moe_gpu_indices} (total_max_unique={runner.moe.max_unique_experts}) | "
            f"DSpark/LM GPU idx={runner.dspark_gpu_idx} | lm_head_int8={runner.lm_head_resident_int8} | "
            f"overlap={runner.overlap_shared_moe} | spec_prefetch={runner.spec_prefetch}",
            flush=True,
        )
        avail = runner.list_available_layers()
        # 連続先頭層（最低 L0..L3 を含む）を最大 args.max_verify_layers 層で検証
        verify_layers = avail[: args.max_verify_layers]
        if 0 not in verify_layers or not any(l in kDsaLayers0Indexed for l in verify_layers):
            raise RuntimeError(f"Need at least L0 and one DSA layer for verification, got {verify_layers}")
        print(f"[VERIFY] Verifying {len(verify_layers)} real layers: {verify_layers} (avail={len(avail)}/93)", flush=True)

        # ---- Check 1: Exact Python FP32 Reference vs Fast CUDA Engine Prefill Parity ----
        print("[CHECK 1] Running sealed Python FP32 reference vs Fast CUDA Engine...", flush=True)
        ref = run_python_fp32_reference(runner, prefill_ids, verify_layers)
        runner.fast.reset_cache()
        test_aux_ids = tuple(verify_layers[-5:]) if len(verify_layers) >= 5 else tuple(verify_layers)
        fast_pre = runner.forward_step(
            prefill_ids, verify_layers, aux_layer_ids=test_aux_ids, return_layer_outputs=runner.spine_tp8
        )

        layer_parity: list[dict[str, Any]] = []
        min_layer_cos = 1.0
        for il in verify_layers:
            c = vec_cos(ref["layer_outputs"][il], fast_pre["layer_outputs"][il])
            m = float(np.max(np.abs(ref["layer_outputs"][il] - fast_pre["layer_outputs"][il])))
            min_layer_cos = min(min_layer_cos, c)
            layer_parity.append({"layer": il, "cos": round(c, 8), "max_abs_diff": round(m, 6)})
        logits_cos = vec_cos(ref["logits"], fast_pre["logits"])
        logits_max_diff = float(np.max(np.abs(ref["logits"] - fast_pre["logits"])))
        ref_top1 = int(np.argmax(ref["logits"][0]))
        fast_top1 = int(np.argmax(fast_pre["logits"][0]))
        layer_cos_thresh = 0.9999 if runner.spine_tp8 else 0.99999
        logits_cos_thresh = 0.9999 if (runner.lm_head_resident_int8 or runner.spine_tp8) else 0.99999
        check1_pass = (min_layer_cos >= layer_cos_thresh) and (logits_cos >= logits_cos_thresh) and (ref_top1 == fast_top1)
        print(
            f"[CHECK 1] PASS={check1_pass} | min_layer_cos={min_layer_cos:.8f} | "
            f"logits_cos={logits_cos:.8f} | logits_max_diff={logits_max_diff:.5f} | "
            f"ref_ms={ref['total_ms']:.1f} vs fast_ms={fast_pre['step_total_ms']:.1f} "
            f"({ref['total_ms'] / max(fast_pre['step_total_ms'], 1e-3):.1f}x faster!)",
            flush=True,
        )

        # ---- Check 2: Incremental Cache Parity (13-tok vs 10+1+1+1 and 10+3) ----
        print("[CHECK 2] Checking incremental KV/KDA cache parity (10+1+1+1 and 10+3)...", flush=True)
        runner.fast.reset_cache()
        runner.forward_step(prefill_ids[:10], verify_layers, aux_layer_ids=test_aux_ids)
        dec_out = None
        for t_idx in range(10, 13):
            dec_out = runner.forward_step([prefill_ids[t_idx]], verify_layers, aux_layer_ids=test_aux_ids)
        assert dec_out is not None
        inc_1x3_h_cos = vec_cos(fast_pre["h_final"][-1:], dec_out["h_final"])
        inc_1x3_h_max = float(np.max(np.abs(fast_pre["h_final"][-1:] - dec_out["h_final"])))
        inc_1x3_l_cos = vec_cos(fast_pre["logits"], dec_out["logits"])

        runner.fast.reset_cache()
        runner.forward_step(prefill_ids[:10], verify_layers, aux_layer_ids=test_aux_ids)
        ver3_out = runner.forward_step(prefill_ids[10:13], verify_layers, save_snapshot=True, aux_layer_ids=test_aux_ids)
        inc_blk3_h_cos = vec_cos(fast_pre["h_final"][-1:], ver3_out["h_final"][-1:])
        inc_blk3_h_max = float(np.max(np.abs(fast_pre["h_final"][-1:] - ver3_out["h_final"][-1:])))
        inc_blk3_l_cos = vec_cos(fast_pre["logits"], ver3_out["logits"])

        inc_h_max_thresh = 1e-3 if runner.spine_tp8 else 1e-4
        check2_pass = (
            inc_1x3_h_cos >= 0.999999
            and inc_1x3_h_max <= inc_h_max_thresh
            and inc_blk3_h_cos >= 0.999999
            and inc_blk3_h_max <= inc_h_max_thresh
        )
        print(
            f"[CHECK 2] PASS={check2_pass} | 10+1+1+1: h_cos={inc_1x3_h_cos:.8f} max={inc_1x3_h_max:.2e} | "
            f"10+3: h_cos={inc_blk3_h_cos:.8f} max={inc_blk3_h_max:.2e}",
            flush=True,
        )

        # ---- Check 3: Speculative Partial-Accept Rollback + Stale-Generation Test ----
        print("[CHECK 3] Checking speculative T=6 verify -> accept 2 -> rollback(12) + next step...", flush=True)
        # Clean baseline: 12-tok prefill + 1-tok decode (pos 12)
        runner.fast.reset_cache()
        runner.forward_step(long_ids[:12], verify_layers, aux_layer_ids=test_aux_ids)
        clean_pos12 = runner.forward_step([long_ids[12]], verify_layers, aux_layer_ids=test_aux_ids)

        # Speculative path: 10-tok prefill -> 6-tok verify (pos 10..15, save_snapshot=True) -> rollback(12) -> decode pos 12
        runner.fast.reset_cache()
        pre10 = runner.forward_step(long_ids[:10], verify_layers, aux_layer_ids=test_aux_ids)
        gen_0 = int(pre10["export_view"].kv_generation_id)
        ver6 = runner.forward_step(long_ids[10:16], verify_layers, save_snapshot=True, aux_layer_ids=test_aux_ids)
        gen_ver6 = int(ver6["export_view"].kv_generation_id)

        # Verify aux_hidden readback works on accepted token index 1 (pos 11)
        aux_tok1 = runner.fast.copy_aux_hidden_host(1)
        aux_finite = bool(np.all(np.isfinite(aux_tok1)))

        runner.fast.rollback(12, new_anchor_token_id=long_ids[11])
        rb_view, rb_pages = runner.fast.get_dspark_export()
        gen_rb = int(rb_view.kv_generation_id)

        after_rb_pos12 = runner.forward_step([long_ids[12]], verify_layers, aux_layer_ids=test_aux_ids)
        rb_h_cos = vec_cos(clean_pos12["h_final"], after_rb_pos12["h_final"])
        rb_h_max = float(np.max(np.abs(clean_pos12["h_final"] - after_rb_pos12["h_final"])))
        rb_l_cos = vec_cos(clean_pos12["logits"], after_rb_pos12["logits"])
        check3_pass = (
            (gen_rb > gen_ver6 > gen_0)
            and int(rb_view.ctx_len) == 12
            and int(rb_view.anchor_pos) == 11
            and int(rb_view.anchor_token_id) == int(long_ids[11])
            and aux_finite
            and rb_h_cos >= 0.999999
            and rb_h_max <= inc_h_max_thresh
        )
        print(
            f"[CHECK 3] PASS={check3_pass} | gen={gen_0}->{gen_ver6}->{gen_rb} | "
            f"after-rollback pos12 h_cos={rb_h_cos:.8f} max={rb_h_max:.2e} logits_cos={rb_l_cos:.8f}",
            flush=True,
        )

        # ---- Check 4: Multi-DSA Long-Context KisnDsparkTargetExportView Test ----
        if isinstance(runner.fast, FastSpineBridge):
            print("[CHECK 4] Checking 256-tok Multi-DSA (L83/L87/L91/L92) Top-8 (+ p+1) export & rollback...", flush=True)
            check4 = run_synthetic_long_ctx_export_test(runner.fast)
            print(
                f"[CHECK 4] PASS={check4['pass']} | pre250={check4['pages_prefill_250']} | rb252={check4['pages_after_rollback_252']}",
                flush=True,
            )
        else:
            check4 = {
                "pass": True,
                "skipped_reason": "FastSpineBridge synthetic test N/A in TP8 mode (verified by test_kimi_v7_v100_spine_tp8_gpu)",
            }
            print("[CHECK 4] SKIPPED (TP8 mode — covered by standalone test_kimi_v7_v100_spine_tp8_gpu)", flush=True)

        # ---- Check 4B: MoE True Batch-Union Dedup Parity + Non-blocking Prefetch Hint Test ----
        print("[CHECK 4B] Checking T=8 Batch-Union Fine(e,u) dedup parity & prefetch_hint safety on real L1...", flush=True)
        rng_moe = np.random.default_rng(123)
        x_bu = rng_moe.standard_normal((8, 3584)).astype(np.float32) * 0.1
        # 投機トークン間のエキスパート共有（重複あり）を模擬した T=8 ルーティング
        shared_pool = np.arange(0, 32, dtype=np.int32)
        exp_bu = np.stack([rng_moe.choice(shared_pool, size=kActiveExpertsTopK, replace=False) for _ in range(8)], axis=0)
        w_bu = np.full((8, kActiveExpertsTopK), 1.0 / float(kActiveExpertsTopK), dtype=np.float32)
        sq2_l1 = runner.moe_dir / "layer_01_h64sq2.bin"
        fine_l1 = runner.moe_dir / "layer_01_h64sq4_fine.bin"
        y_seq_list = []
        for t_i in range(8):
            yt, _ = runner.moe.forward_layer(sq2_l1, fine_l1, x_bu[t_i : t_i + 1], exp_bu[t_i : t_i + 1], w_bu[t_i : t_i + 1], 256)
            y_seq_list.append(yt)
        y_seq_8 = np.concatenate(y_seq_list, axis=0)
        # Prefetch hint: 正常・Fine付き・範囲外ID・未存在層すべて非ブロッキング 0 返却であること
        rc_pf1 = runner.moe.prefetch_hint(1, exp_bu[0], flags=kKisnPrefetchSq2Only | kKisnPrefetchFadvise)
        rc_pf2 = runner.moe.prefetch_hint(
            1, exp_bu[0, :4], neuron_ids=np.tile(np.arange(16, dtype=np.int32), (4, 1)),
            flags=kKisnPrefetchSq2Only | kKisnPrefetchFine | kKisnPrefetchFadvise,
        )
        rc_pf_oob = runner.moe.prefetch_hint(99, np.array([-5, 9999], dtype=np.int32), flags=kKisnPrefetchSq2Only)
        y_bu_8, bu_stats = runner.moe.forward_layer(sq2_l1, fine_l1, x_bu, exp_bu, w_bu, 256)
        bu_cos = vec_cos(y_seq_8, y_bu_8)
        bu_max = float(np.max(np.abs(y_seq_8 - y_bu_8)))
        check4b_pass = (
            bu_cos >= 0.999999
            and bu_max <= 1e-4
            and int(bu_stats["moe_batch_calls"]) == 1
            and int(bu_stats["fine_unique_records"]) < int(bu_stats["fine_total_slots"])
            and rc_pf1 == 0
            and rc_pf2 == 0
            and rc_pf_oob == 0
        )
        check4b = {
            "pass": bool(check4b_pass),
            "moe_max_unique_slots": runner.moe.max_unique_experts,
            "moe_gpu_indices": runner.moe_gpu_indices,
            "t8_vs_8x_t1_cos": round(bu_cos, 8),
            "t8_vs_8x_t1_max_abs_diff": round(bu_max, 7),
            "batch_union_stats": bu_stats,
            "prefetch_hint_rcs": {"sq2": rc_pf1, "sq2_and_fine": rc_pf2, "oob_fault_tolerant": rc_pf_oob},
        }
        # 複数 MoE GPU 構成時は単一 GPU 参照 (`bridges[0]`) との厳密一致 (cos>=0.999999, max<=1e-5) も追加検証
        if len(runner.moe.bridges) > 1:
            y_single_8, _ = runner.moe.bridges[0].forward_layer(sq2_l1, fine_l1, x_bu, exp_bu, w_bu, 256)
            mg_cos = vec_cos(y_single_8, y_bu_8)
            mg_max = float(np.max(np.abs(y_single_8 - y_bu_8)))
            mg_ok = (mg_cos >= 0.999999) and (mg_max <= 1e-5)
            check4b["multi_gpu_vs_single_gpu_cos"] = round(mg_cos, 8)
            check4b["multi_gpu_vs_single_gpu_max_diff"] = round(mg_max, 7)
            check4b["multi_gpu_parity_pass"] = bool(mg_ok)
            check4b_pass = bool(check4b_pass and mg_ok)
            check4b["pass"] = check4b_pass
        print(
            f"[CHECK 4B] PASS={check4b_pass} | cos={bu_cos:.8f} max={bu_max:.2e} | "
            f"calls={bu_stats['moe_batch_calls']} | fine_unique={bu_stats['fine_unique_records']}/{bu_stats['fine_total_slots']} "
            f"({bu_stats['fine_unique_ratio']:.3f}) | moe_gpus={runner.moe_gpu_indices}",
            flush=True,
        )

        all_correctness_pass = bool(check1_pass and check2_pass and check3_pass and check4["pass"] and check4b_pass)
        if not all_correctness_pass:
            raise RuntimeError("Correctness/rollback suite FAILED; refusing to report throughput benchmarks!")

        # ---- Check 5: Measured Spine + MoE Throughput (T=1 Decode & T=8 DSpark Verify) ----
        print("[CHECK 5] Benchmarking real layers T=1 decode and T=8 DSpark verify...", flush=True)
        bench_results: dict[str, Any] = {}
        for m_val in (256, 512):
            runner.fast.reset_cache()
            runner.forward_step(long_ids[:16], verify_layers, m_active_override=m_val)
            # T=1 warm decode (3 reps)
            t1_runs = []
            for rep in range(3):
                r1 = runner.forward_step([long_ids[rep % len(long_ids)]], verify_layers, m_active_override=m_val)
                t1_runs.append(r1)
            # T=8 DSpark verify block (2 reps)
            t8_runs = []
            for rep in range(2):
                r8 = runner.forward_step(long_ids[:8], verify_layers, save_snapshot=True, m_active_override=m_val)
                t8_runs.append(r8)
                runner.fast.rollback(16 + 3, new_anchor_token_id=long_ids[2])

            def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
                kda_ms = [lt["total_ms"] for r in runs for lt in r["layer_timings"] if lt["attn_kind"] == "KDA" and lt["layer"] > 0]
                dsa_ms = [lt["total_ms"] for r in runs for lt in r["layer_timings"] if lt["attn_kind"] == "DSA"]
                l0_ms = [lt["total_ms"] for r in runs for lt in r["layer_timings"] if lt["layer"] == 0]
                lm_ms = [r["lm_head_ms"] for r in runs]
                moe_ms = [lt["mlp_ms"] for r in runs for lt in r["layer_timings"] if lt["layer"] > 0]
                sq2_ms = [lt["moe"]["sq2_pread_ms"] for r in runs for lt in r["layer_timings"] if lt["layer"] > 0]
                fine_ms = [lt["moe"]["fine_pread_ms"] for r in runs for lt in r["layer_timings"] if lt["layer"] > 0]
                gpu_moe_ms = [lt["moe"]["gpu4_compute_and_h2d_ms"] for r in runs for lt in r["layer_timings"] if lt["layer"] > 0]
                bu_calls = [lt["moe"]["moe_batch_calls"] for r in runs for lt in r["layer_timings"] if lt["layer"] > 0]
                f_ratio = [lt["moe"]["fine_unique_ratio"] for r in runs for lt in r["layer_timings"] if lt["layer"] > 0]
                mean_kda = float(np.mean(kda_ms)) if kda_ms else 0.0
                mean_dsa = float(np.mean(dsa_ms)) if dsa_ms else 0.0
                mean_l0 = float(np.mean(l0_ms)) if l0_ms else 0.0
                mean_lm = float(np.mean(lm_ms)) if lm_ms else 0.0
                # 93-layer projection (68 MoE-KDA + 24 MoE-DSA + 1 Dense L0 + LM Head)
                est_93l_ms = mean_l0 + 68.0 * mean_kda + 24.0 * mean_dsa + mean_lm
                return {
                    "mean_l0_ms": round(mean_l0, 2),
                    "mean_kda_moe_layer_ms": round(mean_kda, 2),
                    "mean_dsa_moe_layer_ms": round(mean_dsa, 2),
                    "mean_moe_plus_shared_ms": round(float(np.mean(moe_ms)) if moe_ms else 0.0, 2),
                    "mean_sq2_pread_ms": round(float(np.mean(sq2_ms)) if sq2_ms else 0.0, 2),
                    "mean_fine_pread_ms": round(float(np.mean(fine_ms)) if fine_ms else 0.0, 2),
                    "mean_gpu_moe_ms": round(float(np.mean(gpu_moe_ms)) if gpu_moe_ms else 0.0, 2),
                    "mean_moe_batch_calls": round(float(np.mean(bu_calls)) if bu_calls else 0.0, 2),
                    "mean_fine_unique_ratio": round(float(np.mean(f_ratio)) if f_ratio else 1.0, 4),
                    "mean_lm_head_ms": round(mean_lm, 2),
                    "projected_93L_step_ms_note_component_extrapolation": round(est_93l_ms, 1),
                }

            bench_results[f"m_{m_val}"] = {
                "decode_T1": summarize_runs(t1_runs),
                "verify_T8": summarize_runs(t8_runs),
            }
            print(f"[BENCH M={m_val}] {json.dumps(bench_results[f'm_{m_val}'], indent=2)}", flush=True)

        report = {
            "verified_real_layers": verify_layers,
            "available_layers_count": len(avail),
            "all_correctness_pass": all_correctness_pass,
            "check1_prefill_parity": {
                "pass": check1_pass,
                "min_layer_cos": round(min_layer_cos, 8),
                "logits_cos": round(logits_cos, 8),
                "logits_max_abs_diff": round(logits_max_diff, 6),
                "ref_top1_id": ref_top1,
                "fast_top1_id": fast_top1,
                "python_ref_ms": ref["total_ms"],
                "fast_cuda_ms": fast_pre["step_total_ms"],
                "measured_subset_speedup_x": round(ref["total_ms"] / max(fast_pre["step_total_ms"], 1e-3), 2),
                "layers": layer_parity,
            },
            "check2_incremental_cache_parity": {
                "pass": check2_pass,
                "decode_10_plus_1x3_h_cos": round(inc_1x3_h_cos, 8),
                "decode_10_plus_1x3_h_max_diff": round(inc_1x3_h_max, 7),
                "decode_10_plus_1x3_logits_cos": round(inc_1x3_l_cos, 8),
                "verify_10_plus_3_h_cos": round(inc_blk3_h_cos, 8),
                "verify_10_plus_3_h_max_diff": round(inc_blk3_h_max, 7),
                "verify_10_plus_3_logits_cos": round(inc_blk3_l_cos, 8),
            },
            "check3_speculative_rollback": {
                "pass": check3_pass,
                "kv_generation_ids": {"after_pre10": gen_0, "after_ver6": gen_ver6, "after_rollback12": gen_rb},
                "aux_hidden_readback_finite": aux_finite,
                "export_after_rollback": rb_view.to_summary_dict(rb_pages),
                "next_step_pos12_h_cos": round(rb_h_cos, 8),
                "next_step_pos12_h_max_diff": round(rb_h_max, 7),
                "next_step_pos12_logits_cos": round(rb_l_cos, 8),
            },
            "check4_long_ctx_multi_dsa_export": check4,
            "check4b_moe_batch_union_and_prefetch": check4b,
            "check5_throughput_benchmarks": bench_results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[DONE] Saved fast engine verification report to {args.out_json}", flush=True)
        return report


def run_fast_generate(args: argparse.Namespace) -> dict[str, Any]:
    """全 93 層変換完了後の高速増分自己回帰生成 (全ラウンド完全出力・EOG 境界分離保存)。"""
    tok = PureTiktokenBPE(args.tok_model)
    prompt_ids = tok.encode(args.prompt, add_bos=True)
    t_all0 = time.monotonic()
    moe_gpus_parsed = (
        [int(x) for x in args.moe_gpu_indices.split(",") if x.strip()]
        if args.moe_gpu_indices
        else None
    )
    spine_gpus_parsed = (
        [int(x) for x in args.spine_gpu_indices.split(",") if x.strip()]
        if args.spine_gpu_indices
        else None
    )
    with KimiV7FastRunner(
        store_root=args.store_root,
        fast_lib_path=args.fast_lib,
        moe_lib_path=args.moe_lib,
        m_active=args.m_active,
        io_threads=args.threads,
        gpu_idx=args.spine_gpu_idx,
        moe_gpu_idx=args.moe_gpu_idx,
        moe_gpu_indices=moe_gpus_parsed,
        dspark_gpu_idx=args.dspark_gpu_idx,
        aux_spine_gpu_idx=args.aux_spine_gpu_idx,
        resident_lm_head_int8=args.resident_int8,
        overlap_shared_moe=args.overlap_shared_moe,
        spec_prefetch=args.spec_prefetch,
        preattn_prefetch=args.preattn_prefetch,
        moe_evict_pagecache=args.moe_evict_pagecache,
        spine_gpu_indices=spine_gpus_parsed,
        resident_spine=args.resident_spine,
        spine_min_free_mib=args.spine_min_free_mib,
        spine_bf16_as_int8=getattr(args, "spine_bf16_as_int8", False),
        spine_mxfp8_as_nvfp4=getattr(args, "spine_mxfp8_as_nvfp4", False),
        spine_quant_profile=getattr(args, "spine_quant_profile", "balanced"),
        gb10_l2_pin_mib=getattr(args, "gb10_l2_pin_mib", 0),
        spine_tp8=getattr(args, "spine_tp8", False),
        spine_tp8_lib_path=getattr(args, "spine_tp8_lib", kDefaultSpineTp8LibPath),
        tp8_spine_quant_profile=getattr(args, "tp8_spine_quant_profile", "none"),
        tp8_c_loop=getattr(args, "tp8_c_loop", False),
        tp8_c_loop_lib_path=getattr(args, "tp8_c_loop_lib", kDefaultTp8LoopLibPath),
    ) as runner:
        dev_info = runner.fast.get_device_info()
        print(
            f"[VERIFY] Spine GPUs={runner.spine_gpu_indices} (primary={runner.spine_gpu_idx} {dev_info['sm']}, "
            f"free={dev_info['free_mib']} MiB, spine_tp8={runner.spine_tp8}, resident_spine={runner.resident_spine} "
            f"pinned={len(runner._pinned_layers)}L open_readers={len(runner._layer_readers)}) | "
            f"MoE GPUs={runner.moe_gpu_indices} (total_max_unique={runner.moe.max_unique_experts}) | "
            f"DSpark/LM GPU idx={runner.dspark_gpu_idx} | lm_head_int8={runner.lm_head_resident_int8} | "
            f"overlap={runner.overlap_shared_moe} | spec_prefetch={runner.spec_prefetch}",
            flush=True,
        )
        avail = runner.list_available_layers()
        if len(avail) != kNumLayersTotal:
            raise RuntimeError(f"--generate-steps requires all {kNumLayersTotal} layers, found {len(avail)}")
        pre = runner.forward_step(prompt_ids, avail)
        next_tok = int(np.argmax(pre["logits"][0]))
        gen_ids: list[int] = []
        rounds: list[dict[str, Any]] = []
        for r_idx in range(1, args.generate_steps + 1):
            t_r0 = time.monotonic()
            gen_ids.append(next_tok)
            eog_pos = gen_ids.index(kEosTokenId) if kEosTokenId in gen_ids else None
            ans_ids = gen_ids[:eog_pos] if eog_pos is not None else gen_ids
            post_eog = gen_ids[eog_pos + 1 :] if eog_pos is not None else []
            decoded = tok.decode(ans_ids)
            rec = {
                "round": r_idx,
                "elapsed_seconds": round(time.monotonic() - t_all0, 3),
                "step_seconds": round(time.monotonic() - t_r0, 3),
                "raw_generated_ids": list(gen_ids),
                "eog_boundary_index": eog_pos,
                "post_eog_diagnostic_ids": list(post_eog),
                "complete": eog_pos is not None,
                "decoded_answer": decoded,
            }
            rounds.append(rec)
            lbl = "COMPLETE(EOG)" if eog_pos is not None else "INCOMPLETE"
            print(f"[ROUND {r_idx:03d} | {lbl} | t={rec['elapsed_seconds']:.2f}s] {decoded!r}", flush=True)
            if eog_pos is not None or r_idx == args.generate_steps:
                break
            st = runner.forward_step([next_tok], avail)
            next_tok = int(np.argmax(st["logits"][0]))
        out = {
            "prompt": args.prompt,
            "prompt_token_ids": prompt_ids,
            "m_active": args.m_active,
            "prefill_ms": pre["step_total_ms"],
            "rounds": rounds,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Kimi-K3.1-Pro V7 Fast CUDA Spine + Incremental KV/KDA Verification & Runner")
    ap.add_argument("--store-root", type=Path, default=kDefaultStoreRoot)
    ap.add_argument("--tok-model", type=Path, default=kDefaultTokModel)
    ap.add_argument("--fast-lib", type=Path, default=kDefaultFastEngineLibPath)
    ap.add_argument("--moe-lib", type=Path, default=kDefaultMoeLibPath)
    ap.add_argument("--prompt", default="The capital of Japan is Tokyo, and the largest planet is")
    ap.add_argument("--m-active", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--spine-gpu-idx", type=int, default=0, help="Logical CUDA device index for Spine/KV (e.g. 0=GPU 9 PCIe Gen4)")
    ap.add_argument("--spine-gpu-indices", type=str, default="", help="Opt-in comma-separated logical GPU indices for Multi-GPU Sharded Spine (e.g. '0,1,2,3,4,5,6,7')")
    ap.add_argument("--spine-tp8", action="store_true", help="Opt-in Wave V4: run all 93 Spine layers in 1/N Full-Mesh Tensor Parallelism via libkimi_v7_v100_spine_tp8.so")
    ap.add_argument("--spine-tp8-lib", type=Path, default=kDefaultSpineTp8LibPath, help="Path to libkimi_v7_v100_spine_tp8.so (used with --spine-tp8)")
    ap.add_argument("--tp8-spine-quant-profile", choices=kValidTp8SpineQuantProfiles, default="none", help="Opt-in Wave V7-A (#2): TP8 Spine quantization profile (none|option_a|balanced|maxspeed)")
    ap.add_argument("--tp8-c-loop", action="store_true", help="Opt-in Wave V7-B (#1): run all 93 TP8 layers in 1 C++ call via libkimi_v7_tp8_loop.so")
    ap.add_argument("--tp8-c-loop-lib", type=Path, default=kDefaultTp8LoopLibPath, help="Path to libkimi_v7_tp8_loop.so (used with --tp8-c-loop)")
    ap.add_argument("--resident-spine", action="store_true", help="Opt-in: pin all available Spine layers (MXFP8+BF16+kv_b_proj) in GPU VRAM and close mmap readers")
    ap.add_argument("--spine-min-free-mib", type=int, default=kDefaultSpineMinFreeMib, help="Opt-in safety headroom MiB kept free per Spine GPU (0 = default guard; e.g. 384 on dedicated 8xV100)")
    ap.add_argument("--spine-bf16-as-int8", action="store_true", help="Opt-in (GB10 Option A): quantize non-protected 2D BF16 Spine weights to INT8-g128 on pin (-11 GiB)")
    ap.add_argument("--spine-mxfp8-as-nvfp4", action="store_true", help="Opt-in (GB10 Option B): quantize non-protected 2D MXFP8 Spine weights to NVFP4 block-16 on pin (-18 GiB, 2x BW)")
    ap.add_argument("--spine-quant-profile", choices=kValidSpineQuantProfiles, default="balanced", help="Protection whitelist for Spine quant ('balanced' protects L0/L92/kv_b/gate/q_a/kv_a/o; 'maxspeed' protects L0/L92/kv_b/gate)")
    ap.add_argument("--gb10-l2-pin-mib", type=int, default=0, help="Opt-in (GB10 sm>=80): pin activation buffer up to N MiB in persisting L2 cache (0 = OFF)")
    ap.add_argument("--moe-gpu-idx", type=int, default=0, help="Logical CUDA device index for single MoE Runtime")
    ap.add_argument("--moe-gpu-indices", type=str, default="", help="Opt-in comma-separated logical GPU indices for Multi-GPU Sharded MoE (e.g. '1,2,3')")
    ap.add_argument("--dspark-gpu-idx", type=int, default=None, help="Opt-in dedicated logical GPU for resident INT8 DSpark+lm_head (e.g. 2=V100 GPU 8)")
    ap.add_argument("--aux-spine-gpu-idx", type=int, default=None, help="Opt-in second PCIe Gen4 GPU for parallel KDA/DSA projections (e.g. GPU 4 alongside GPU 9)")
    ap.add_argument("--resident-int8", action="store_true", help="Opt-in: pin lm_head as INT8-g128 in HBM2 (for V100 GPU 8)")
    ap.add_argument("--overlap-shared-moe", action="store_true", help="Opt-in: overlap shared_experts on Spine GPU with routed MoE on MoE GPU")
    ap.add_argument("--spec-prefetch", action="store_true", help="Opt-in: issue non-blocking prev-step expert prefetch_hint before each MoE layer")
    ap.add_argument("--preattn-prefetch", action="store_true", help="Opt-in: run same-layer Pre-Attention Self-Router to async-prefetch SQ2 into pinned RAM during Attention")
    ap.add_argument("--moe-evict-pagecache", action="store_true", help="Opt-in: evict MoE packs after read to keep 67.7 GiB Spine pinned in 111 GiB RAM")
    ap.add_argument("--max-verify-layers", type=int, default=6)
    ap.add_argument("--verify-fast-suite", action="store_true")
    ap.add_argument("--generate-steps", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=Path("./kimi_v7_fast_spine_verify.json"))
    args = ap.parse_args()

    if args.verify_fast_suite:
        run_verify_fast_suite(args)
        return 0
    if args.generate_steps > 0:
        run_fast_generate(args)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
