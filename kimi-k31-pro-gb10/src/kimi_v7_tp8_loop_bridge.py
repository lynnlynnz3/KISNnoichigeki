#!/usr/bin/env python3
"""KISNnoichigeki V7 — Wave V7-B (#1): Independent C++ 93-Layer TP8 Single-Loop Bridge.

責務 (Responsibility):
  - 独立 C++17 共有ライブラリ `libkimi_v7_tp8_loop.so` (`kimi_v7_tp8_loop.h`) の
    全 C ABI 構造体・関数を `ctypes` で厳密写像し、Python 側 (`Tp8SpineBridge` +
    `MultiGpuMoePool` / `Gpu4MoeBridge`) から 1 回の C 呼び出しで全 93 層を実行する。
  - `libkimi_v7_spine_tp8.so` や `libkimi_v7_moe.so` へのリンク依存を持たず、
    既に Python がロード済みの `ctypes.CDLL` シンボルアドレスを `KimiTp8LoopSpineApi` /
    `KimiTp8LoopMoeApi` 関数ポインタテーブルへ渡す。これにより Spine v2 / v3 (NVFP4) /
    multi-GPU / CPU モックすべてにリコンパイルなしで透過対応する。
  - C++ 内蔵 Neural Scout コレクタ (`KimiTp8LoopScoutStats`) のゼロコールバック累積結果を
    既存の `kimi_v7_neural_scout.NeuralScoutCollector` へ透過統合するヘルパを提供する。

所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
  - `Tp8LoopOrchestrator` は `kimi_tp8_loop_create` が返したネイティブハンドルを単独所有し、
    `close()` / `__exit__` で確実に `kimi_tp8_loop_destroy` (およびピン留め解除) を呼ぶ。
  - `spine_handle` と `moe_handles[]` の所有権は呼び出し元のブリッジが保持する。
    本クラスが保持する関数ポインタや `CFUNCTYPE` コールバックが解放されないよう
    `self._keepalive_refs` で参照を維持する。
  - `close()` 後の呼び出しや、未設定層・範囲外トークン数での実行は例外を送出する。

ここでは扱わないこと (Out of Scope):
  - 重みロード・safetensors 読み込み (`Tp8SpineBridge` が担当)。
  - `lm_head` 実行・DSpark ドラフター実行 (`KimiV7FastRunner` / `kimi_v7_dspark_bridge.py` が担当)。
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kimi_v7_inference_proto import (
    kActiveExpertsTopK,
    kDsaLayers0Indexed,
    kHiddenSize,
    kLatentDim,
    kNumExpertsTotal,
    kNumLayersTotal,
)

# ---- Wave V7-B (#1) C ABI 定数 (`kimi_v7_tp8_loop.h` と 1 対 1 一致・単位付き) ----
kDefaultTp8LoopLibName = "libkimi_v7_tp8_loop.so"
kDefaultTp8LoopLibPath = Path("./build") / kDefaultTp8LoopLibName

kTp8LoopNumLayersTotal = kNumLayersTotal  # 93 [layers]
kTp8LoopNumExpertsTotal = kNumExpertsTotal  # 896 [experts]
kTp8LoopMaxExperts = 896
kTp8LoopHiddenDim = kHiddenSize  # 7168 [elements]
kTp8LoopLatentDim = kLatentDim  # 3584 [elements]
kTp8LoopMaxStepTokens = 32  # [tokens]
kTp8LoopMaxMoeSubbatchTokens = 16  # [tokens]
kTp8LoopMaxActiveK = kActiveExpertsTopK  # 16 [experts/token]
kTp8LoopMaxMoeGpus = 16  # [gpus]
kTp8LoopMaxTreeNodes = 16  # [nodes]
kTp8LoopBufferAlignBytes = 256  # [bytes]
kTp8LoopDefaultScoutMinMargin = 0.15  # [sel_std 倍数]
kTp8LoopBgQueueCapacity = 512  # 裏 I/O 先読みリングキュー最大ジョブ数 [jobs]
kTp8LoopBgMaxExpsPerJob = 64  # 1 層ジョブあたり最大先読みエキスパート数 [experts]
kTp8LoopNeuralLinkMaxHops = 3  # 層間 NeuralLink 先読みホップ上限 (`L+1..L+3`) [layers]
kTp8LoopDefaultBgMaxExpertsPerLayer = 5  # 裏先読み既定上限 [experts/layer]
kTp8LoopDefaultBgMinNeuralMass = 0.05  # 裏先読み既定最小無バイアス質量 [probability mass]
kTp8LoopDefaultNeuralLinkMaxPerLayer = 6  # NeuralLink CSR 先読み既定上限 [experts/layer]
kTp8LoopDefaultNeuralLinkMinWeight = 1e-4  # NeuralLink CSR 最小採用スコア閾値

_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_F64_P = ctypes.POINTER(ctypes.c_double)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_VP_P = ctypes.POINTER(ctypes.c_void_p)


# ---- `kimi_v7_tp8_loop.h` バイナリ厳密一致 ctypes 構造体群 ----
class KimiTp8LoopTreeVerifyPlan(ctypes.Structure):
    """`kimi_v7_dspark_export.h::KisnTreeVerifyPlan` とバイナリ完全一致する 228 B 構造体。"""

    _fields_ = [
        ("n_nodes", ctypes.c_int32),
        ("token_ids", ctypes.c_int32 * kTp8LoopMaxTreeNodes),
        ("parent_idx", ctypes.c_int32 * kTp8LoopMaxTreeNodes),
        ("pos_offset", ctypes.c_int32 * kTp8LoopMaxTreeNodes),
        ("ancestor_mask", ctypes.c_uint16 * kTp8LoopMaxTreeNodes),
    ]


class KimiTp8LoopSpineApi(ctypes.Structure):
    """TP8 Spine 関数ポインタテーブル (`kimi_v7_tp8_loop.h::KimiTp8LoopSpineApi`)。"""

    _fields_ = [
        ("spine_handle", ctypes.c_void_p),
        ("begin_step", ctypes.c_void_p),
        ("record_aux_hidden_slot", ctypes.c_void_p),
        ("kda_layer_step", ctypes.c_void_p),
        ("kda_layer_tree_step", ctypes.c_void_p),
        ("dsa_layer_step", ctypes.c_void_p),
        ("dsa_layer_tree_step", ctypes.c_void_p),
        ("dense_mlp_step", ctypes.c_void_p),
        ("moe_pre_step", ctypes.c_void_p),
        ("moe_post_step", ctypes.c_void_p),
        ("finalize_hidden", ctypes.c_void_p),
    ]


class KimiTp8LoopMoeApi(ctypes.Structure):
    """MoE ランタイム関数ポインタテーブル (`kimi_v7_tp8_loop.h::KimiTp8LoopMoeApi`)。"""

    _fields_ = [
        ("multi_gpu_forward", ctypes.c_void_p),
        ("single_gpu_forward", ctypes.c_void_p),
        ("get_layer_hot_bitmap", ctypes.c_void_p),
        ("evict_layer_pagecache", ctypes.c_void_p),
        ("prefetch_hint", ctypes.c_void_p),
        ("warm_dram_sq2_layer", ctypes.c_void_p),  # 末尾追加 (後方互換・NULL 許容)
    ]


class KimiTp8LoopRouteConfig(ctypes.Structure):
    """ルーティング設定構造体 (`kimi_v7_tp8_loop.h::KimiTp8LoopRouteConfig`)。"""

    _fields_ = [
        ("n_experts", ctypes.c_int32),
        ("k_active", ctypes.c_int32),
        ("cache_bias", ctypes.c_float),
        ("max_cold_experts", ctypes.c_int32),
        ("allow_cold_cap", ctypes.c_int32),
        ("cold_anchor_only", ctypes.c_int32),
        ("cold_score_margin", ctypes.c_float),
        ("m_active_override", ctypes.c_int32),
    ]


class KimiTp8LoopStepStats(ctypes.Structure):
    """1 ステップ計測・ルーティング統計出力 (`kimi_v7_tp8_loop.h::KimiTp8LoopStepStats`)。"""

    _fields_ = [
        ("attn_ms", ctypes.c_double),
        ("dense_mlp_ms", ctypes.c_double),
        ("moe_pre_ms", ctypes.c_double),
        ("router_ms", ctypes.c_double),
        ("moe_fwd_ms", ctypes.c_double),
        ("moe_post_ms", ctypes.c_double),
        ("finalize_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("moe_sq2_io_ms", ctypes.c_double),
        ("moe_fine_io_ms", ctypes.c_double),
        ("moe_gpu_compute_ms", ctypes.c_double),
        ("total_unique_experts", ctypes.c_int32),
        ("total_cold_experts", ctypes.c_int32),
        ("total_hot_experts", ctypes.c_int32),
        ("moe_subbatch_fallbacks", ctypes.c_int32),
        ("moe_total_subbatch_calls", ctypes.c_int32),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "attn_ms": round(float(self.attn_ms), 3),
            "dense_mlp_ms": round(float(self.dense_mlp_ms), 3),
            "moe_pre_ms": round(float(self.moe_pre_ms), 3),
            "router_ms": round(float(self.router_ms), 3),
            "moe_fwd_ms": round(float(self.moe_fwd_ms), 3),
            "moe_post_ms": round(float(self.moe_post_ms), 3),
            "finalize_ms": round(float(self.finalize_ms), 3),
            "total_ms": round(float(self.total_ms), 3),
            "moe_sq2_io_ms": round(float(self.moe_sq2_io_ms), 3),
            "moe_fine_io_ms": round(float(self.moe_fine_io_ms), 3),
            "moe_gpu_compute_ms": round(float(self.moe_gpu_compute_ms), 3),
            "total_unique_experts": int(self.total_unique_experts),
            "total_cold_experts": int(self.total_cold_experts),
            "total_hot_experts": int(self.total_hot_experts),
            "moe_subbatch_fallbacks": int(self.moe_subbatch_fallbacks),
            "moe_total_subbatch_calls": int(self.moe_total_subbatch_calls),
        }


class KimiTp8LoopScoutStats(ctypes.Structure):
    """C++ 内蔵 Neural Scout 累積コレクタ (`kimi_v7_tp8_loop.h::KimiTp8LoopScoutStats`)。"""

    _fields_ = [
        ("min_score_margin", ctypes.c_float),
        ("n_experts", ctypes.c_int32),
        ("total_hot_mass", ctypes.c_double),
        ("total_mass", ctypes.c_double),
        ("observed_calls", ctypes.c_int32),
        ("_reserved_pad", ctypes.c_int32),
        ("layer_mass", ctypes.c_double * (kTp8LoopNumLayersTotal * kTp8LoopNumExpertsTotal)),
        ("layer_hits", ctypes.c_int32 * (kTp8LoopNumLayersTotal * kTp8LoopNumExpertsTotal)),
        ("layer_max_margin", ctypes.c_float * (kTp8LoopNumLayersTotal * kTp8LoopNumExpertsTotal)),
    ]


class KimiTp8LoopInfo(ctypes.Structure):
    """オーケストレータ状態・ピン留め DMA 情報 (`kimi_v7_tp8_loop.h::KimiTp8LoopInfo`)。"""

    _fields_ = [
        ("n_experts", ctypes.c_int32),
        ("pinned_buffer_count", ctypes.c_int32),
        ("total_buffer_count", ctypes.c_int32),
        ("n_configured_layers", ctypes.c_int32),
        ("n_moe_gpus", ctypes.c_int32),
        ("moe_evict_pagecache", ctypes.c_int32),
        ("spec_prefetch", ctypes.c_int32),
        ("_reserved_pad", ctypes.c_int32),
        ("total_dma_bytes", ctypes.c_int64),
    ]


class KimiTp8LoopAbiSizes(ctypes.Structure):
    """C++ vs Python ctypes 構造体サイズ一致検査用 (`kimi_v7_tp8_loop.h::KimiTp8LoopAbiSizes`)。"""

    _fields_ = [
        ("sizeof_tree_verify_plan", ctypes.c_int64),
        ("sizeof_spine_api", ctypes.c_int64),
        ("sizeof_moe_api", ctypes.c_int64),
        ("sizeof_route_config", ctypes.c_int64),
        ("sizeof_step_stats", ctypes.c_int64),
        ("sizeof_scout_stats", ctypes.c_int64),
        ("sizeof_info", ctypes.c_int64),
    ]


def extract_symbol_address(lib_or_fn: Any, symbol_name: str | None = None, *, required: bool = False) -> int:
    """ロード済み `ctypes.CDLL` または `CFUNCTYPE` コールバックから生 C 関数アドレス (`int`) を抽出する。

    `required=False` かつシンボル未存在時は 0 (NULL) を返す。
    """
    if lib_or_fn is None:
        if required:
            raise ValueError(f"Required symbol {symbol_name!r} requested from None library")
        return 0
    if isinstance(lib_or_fn, int):
        if required and lib_or_fn == 0:
            raise ValueError(f"Required function address for {symbol_name!r} is 0 (NULL)")
        return int(lib_or_fn)
    target = lib_or_fn
    if symbol_name is not None:
        if not hasattr(lib_or_fn, symbol_name):
            if required:
                raise AttributeError(f"Library {lib_or_fn!r} does not export required symbol {symbol_name!r}")
            return 0
        target = getattr(lib_or_fn, symbol_name)
    if target is None:
        if required:
            raise ValueError(f"Symbol {symbol_name!r} resolved to None")
        return 0
    addr = ctypes.cast(target, ctypes.c_void_p).value
    if not addr:
        if required:
            raise ValueError(f"Symbol {symbol_name!r} resolved to NULL address")
        return 0
    return int(addr)


def build_spine_api_from_cdll(spine_lib: Any, spine_handle: int) -> KimiTp8LoopSpineApi:
    """`libkimi_v7_spine_tp8.so` (`ctypes.CDLL`) から `KimiTp8LoopSpineApi` テーブルを構築する。"""
    if not spine_handle:
        raise ValueError("spine_handle must be non-null")
    return KimiTp8LoopSpineApi(
        spine_handle=ctypes.c_void_p(int(spine_handle)),
        begin_step=extract_symbol_address(spine_lib, "kimi_tp8_begin_step", required=True),
        record_aux_hidden_slot=extract_symbol_address(spine_lib, "kimi_tp8_record_aux_hidden_slot", required=False),
        kda_layer_step=extract_symbol_address(spine_lib, "kimi_tp8_kda_layer_step", required=True),
        kda_layer_tree_step=extract_symbol_address(spine_lib, "kimi_tp8_kda_layer_tree_step", required=False),
        dsa_layer_step=extract_symbol_address(spine_lib, "kimi_tp8_dsa_layer_step", required=True),
        dsa_layer_tree_step=extract_symbol_address(spine_lib, "kimi_tp8_dsa_layer_tree_step", required=False),
        dense_mlp_step=extract_symbol_address(spine_lib, "kimi_tp8_dense_mlp_step", required=True),
        moe_pre_step=extract_symbol_address(spine_lib, "kimi_tp8_moe_pre_step", required=True),
        moe_post_step=extract_symbol_address(spine_lib, "kimi_tp8_moe_post_step", required=True),
        finalize_hidden=extract_symbol_address(spine_lib, "kimi_tp8_finalize_hidden", required=False),
    )


def build_single_gpu_spine_api_from_cdll(fast_lib: Any, fast_handle: int) -> KimiTp8LoopSpineApi:
    """`libkimi_v7_fast_engine.so` (`ctypes.CDLL`) の単一 GPU 93 層 ABI から `KimiTp8LoopSpineApi` を構築する。"""
    if not fast_handle:
        raise ValueError("fast_handle must be non-null")
    return KimiTp8LoopSpineApi(
        spine_handle=ctypes.c_void_p(int(fast_handle)),
        begin_step=extract_symbol_address(fast_lib, "kimi_fast_single_begin_step", required=True),
        record_aux_hidden_slot=extract_symbol_address(
            fast_lib, "kimi_fast_single_record_aux_hidden_slot", required=False
        ),
        kda_layer_step=extract_symbol_address(fast_lib, "kimi_fast_single_kda_layer_step", required=True),
        kda_layer_tree_step=extract_symbol_address(fast_lib, "kimi_fast_single_kda_layer_tree_step", required=False),
        dsa_layer_step=extract_symbol_address(fast_lib, "kimi_fast_single_dsa_layer_step", required=True),
        dsa_layer_tree_step=extract_symbol_address(fast_lib, "kimi_fast_single_dsa_layer_tree_step", required=False),
        dense_mlp_step=extract_symbol_address(fast_lib, "kimi_fast_single_dense_mlp_step", required=True),
        moe_pre_step=extract_symbol_address(fast_lib, "kimi_fast_single_moe_pre_step", required=True),
        moe_post_step=extract_symbol_address(fast_lib, "kimi_fast_single_moe_post_step", required=True),
        finalize_hidden=extract_symbol_address(fast_lib, "kimi_fast_single_finalize_hidden", required=False),
    )


def build_moe_api_from_cdll(moe_lib: Any) -> KimiTp8LoopMoeApi:
    """`libkimi_v7_moe.so` (`ctypes.CDLL`) から `KimiTp8LoopMoeApi` テーブルを構築する。"""
    multi_fn = extract_symbol_address(moe_lib, "kimi_v7_moe_multi_gpu_forward", required=False)
    single_fn = extract_symbol_address(moe_lib, "kimi_v7_moe_forward_layer", required=False)
    if multi_fn == 0 and single_fn == 0:
        raise AttributeError(
            "MoE library must export at least one of 'kimi_v7_moe_multi_gpu_forward' or 'kimi_v7_moe_forward_layer'"
        )
    return KimiTp8LoopMoeApi(
        multi_gpu_forward=multi_fn,
        single_gpu_forward=single_fn,
        get_layer_hot_bitmap=extract_symbol_address(moe_lib, "kimi_v7_moe_get_layer_hot_bitmap", required=False),
        evict_layer_pagecache=extract_symbol_address(moe_lib, "kimi_v7_moe_evict_layer_pagecache", required=False),
        prefetch_hint=extract_symbol_address(moe_lib, "kimi_v7_moe_prefetch_hint", required=False),
        warm_dram_sq2_layer=extract_symbol_address(moe_lib, "kimi_v7_moe_warm_dram_sq2_layer", required=False),
    )


def make_route_config(
    *,
    n_experts: int = kTp8LoopNumExpertsTotal,
    k_active: int = kTp8LoopMaxActiveK,
    cache_bias: float = 0.0,
    max_cold_experts: int = -1,
    allow_cold_cap: bool = True,
    cold_anchor_only: bool = False,
    cold_score_margin: float = 0.0,
    m_active_override: int = -1,
) -> KimiTp8LoopRouteConfig:
    """`KimiTp8LoopRouteConfig` を型・範囲検証付きで構築する。"""
    if int(n_experts) <= 0 or int(n_experts) > kTp8LoopMaxExperts:
        raise ValueError(f"n_experts must be in [1, {kTp8LoopMaxExperts}], got {n_experts}")
    if int(k_active) <= 0 or int(k_active) > kTp8LoopMaxActiveK or int(k_active) > int(n_experts):
        raise ValueError(f"k_active must be in [1, {min(kTp8LoopMaxActiveK, int(n_experts))}], got {k_active}")
    if float(cache_bias) < 0.0:
        raise ValueError(f"cache_bias must be >= 0.0, got {cache_bias}")
    if float(cold_score_margin) < 0.0:
        raise ValueError(f"cold_score_margin must be >= 0.0, got {cold_score_margin}")
    return KimiTp8LoopRouteConfig(
        n_experts=int(n_experts),
        k_active=int(k_active),
        cache_bias=float(cache_bias),
        max_cold_experts=int(max_cold_experts),
        allow_cold_cap=1 if allow_cold_cap else 0,
        cold_anchor_only=1 if cold_anchor_only else 0,
        cold_score_margin=float(cold_score_margin),
        m_active_override=int(m_active_override),
    )


class Tp8LoopScoutBuffer:
    """C++ 内蔵 Neural Scout 累積結果 (`KimiTp8LoopScoutStats`) の安全な Python ラッパ。

    ゼロコピー NumPy ビューで `layer_hits > 0` の候補だけを読み出し、
    既存の `kimi_v7_neural_scout.NeuralScoutCollector` と 100% 互換な形式へ変換できる。
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        min_score_margin: float = kTp8LoopDefaultScoutMinMargin,
        n_experts: int = kTp8LoopNumExpertsTotal,
    ) -> None:
        self._lib = lib
        self.struct = KimiTp8LoopScoutStats()
        self.reset(min_score_margin=min_score_margin, n_experts=n_experts)

    def reset(
        self,
        min_score_margin: float = kTp8LoopDefaultScoutMinMargin,
        n_experts: int = kTp8LoopNumExpertsTotal,
    ) -> None:
        self._lib.kimi_tp8_loop_scout_stats_reset(
            ctypes.byref(self.struct),
            ctypes.c_float(float(min_score_margin)),
            ctypes.c_int32(int(n_experts)),
        )

    @property
    def total_hot_mass(self) -> float:
        return float(self.struct.total_hot_mass)

    @property
    def total_mass(self) -> float:
        return float(self.struct.total_mass)

    @property
    def observed_calls(self) -> int:
        return int(self.struct.observed_calls)

    @property
    def hot_coverage_pct(self) -> float:
        tot = float(self.struct.total_mass)
        if tot <= 0.0:
            return 100.0
        return 100.0 * float(self.struct.total_hot_mass) / tot

    def extract_layer_candidates(
        self,
        layer_idx: int,
        min_neural_mass: float = 0.0,
    ) -> list[Any]:
        """指定層 `layer_idx` の候補を `NeuralScoutCandidate` 降順リストとして返す。"""
        from kimi_v7_neural_scout import NeuralScoutCandidate

        il = int(layer_idx)
        if il < 0 or il >= kTp8LoopNumLayersTotal:
            raise ValueError(f"layer_idx out of range [0, {kTp8LoopNumLayersTotal - 1}]: {il}")
        n_exp = int(self.struct.n_experts)
        base = il * kTp8LoopNumExpertsTotal
        hits_arr = np.ctypeslib.as_array(self.struct.layer_hits)[base : base + n_exp]
        mass_arr = np.ctypeslib.as_array(self.struct.layer_mass)[base : base + n_exp]
        margin_arr = np.ctypeslib.as_array(self.struct.layer_max_margin)[base : base + n_exp]

        min_m = float(min_neural_mass)
        cand_ids = np.flatnonzero((hits_arr > 0) & (mass_arr >= min_m))
        if cand_ids.size == 0:
            return []
        cands = [
            NeuralScoutCandidate(
                exp_id=int(e),
                neural_mass=float(mass_arr[e]),
                token_hits=int(hits_arr[e]),
                max_margin=float(margin_arr[e]),
            )
            for e in cand_ids.tolist()
        ]
        cands.sort(key=lambda c: (-c.neural_mass, -c.token_hits, -c.max_margin, c.exp_id))
        return cands

    def merge_into_collector(self, collector: Any) -> None:
        """累積観測値を既存 `kimi_v7_neural_scout.NeuralScoutCollector` へ O(非ゼロ候補数) で合流させる。"""
        n_exp = int(self.struct.n_experts)
        hits_2d = np.ctypeslib.as_array(self.struct.layer_hits).reshape(
            kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
        )[:, :n_exp]
        mass_2d = np.ctypeslib.as_array(self.struct.layer_mass).reshape(
            kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
        )[:, :n_exp]
        margin_2d = np.ctypeslib.as_array(self.struct.layer_max_margin).reshape(
            kTp8LoopNumLayersTotal, kTp8LoopNumExpertsTotal
        )[:, :n_exp]

        collector._total_hot_mass += float(self.struct.total_hot_mass)
        collector._total_mass += float(self.struct.total_mass)
        collector._observed_calls += int(self.struct.observed_calls)

        nz_layers, nz_exps = np.nonzero(hits_2d > 0)
        for il_v, e_v in zip(nz_layers.tolist(), nz_exps.tolist()):
            mass_map = collector._layer_mass.setdefault(il_v, {})
            hits_map = collector._layer_hits.setdefault(il_v, {})
            margin_map = collector._layer_max_margin.setdefault(il_v, {})
            mass_map[e_v] = mass_map.get(e_v, 0.0) + float(mass_2d[il_v, e_v])
            hits_map[e_v] = hits_map.get(e_v, 0) + int(hits_2d[il_v, e_v])
            m_val = float(margin_2d[il_v, e_v])
            prev_m = margin_map.get(e_v)
            if prev_m is None or m_val > prev_m:
                margin_map[e_v] = m_val


class Tp8LoopOrchestrator:
    """`libkimi_v7_tp8_loop.so` の所有権付き Python ブリッジ。

    使い方:
      1. `Tp8LoopOrchestrator.from_bridges(loop_lib, tp8_bridge, moe_pool)` または直接 `__init__`
      2. `configure_layer(...)` (または `configure_all_layers_from_runner(runner)`) で全 93 層を一度だけ登録
      3. `run_step(...)` で 1 回の C 呼び出しによる全 93 層実行
      4. `close()` / `with` 抜出でピン留め DMA バッファ含め完全解放
    """

    def __init__(
        self,
        lib_path: Path = kDefaultTp8LoopLibPath,
        spine_api: KimiTp8LoopSpineApi | None = None,
        moe_api: KimiTp8LoopMoeApi | None = None,
        *,
        n_experts: int = kTp8LoopNumExpertsTotal,
        keepalive_refs: list[Any] | None = None,
    ) -> None:
        if spine_api is None or moe_api is None:
            raise ValueError("Both spine_api and moe_api must be provided")
        self.lib_path = Path(lib_path)
        self.n_experts = int(n_experts)
        self.handle: int | None = None
        self._keepalive_refs: list[Any] = list(keepalive_refs) if keepalive_refs else []
        self._spine_api = spine_api
        self._moe_api = moe_api

        self.lib = ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()
        self.verify_abi_layout()

        raw_h = self.lib.kimi_tp8_loop_create(
            ctypes.byref(self._spine_api),
            ctypes.byref(self._moe_api),
            ctypes.c_int32(self.n_experts),
        )
        if not raw_h:
            raise RuntimeError(
                f"kimi_tp8_loop_create failed (lib={self.lib_path}, n_experts={self.n_experts})"
            )
        self.handle = int(raw_h)
        self._reusable_h_normed = np.empty((kTp8LoopMaxStepTokens, kTp8LoopHiddenDim), dtype=np.float32)

    @classmethod
    def from_bridges(
        cls,
        lib_path: Path,
        tp8_bridge: Any,
        moe_pool: Any,
        *,
        moe_evict_pagecache: bool = False,
        spec_prefetch: bool = False,
        n_experts: int = kTp8LoopNumExpertsTotal,
    ) -> "Tp8LoopOrchestrator":
        """既存の `Tp8SpineBridge` と `MultiGpuMoePool` / `Gpu4MoeBridge` から自動配線して生成する。"""
        spine_api = build_spine_api_from_cdll(tp8_bridge.lib, int(tp8_bridge.handle))
        if hasattr(moe_pool, "bridges"):
            if not moe_pool.bridges:
                raise ValueError("moe_pool.bridges must be non-empty")
            moe_lib = moe_pool.bridges[0].lib
            moe_handles = [int(b.handle) for b in moe_pool.bridges]
            owner_lut = np.ascontiguousarray(moe_pool._expert_owner_lut, dtype=np.int32)
        else:
            moe_lib = moe_pool.lib
            moe_handles = [int(moe_pool.handle)]
            owner_lut = np.zeros(int(n_experts), dtype=np.int32)
        moe_api = build_moe_api_from_cdll(moe_lib)
        orch = cls(
            lib_path=lib_path,
            spine_api=spine_api,
            moe_api=moe_api,
            n_experts=n_experts,
            keepalive_refs=[tp8_bridge, moe_pool, tp8_bridge.lib, moe_lib],
        )
        try:
            orch.configure_moe_pool(
                moe_handles=moe_handles,
                owner_lut=owner_lut,
                moe_evict_pagecache=moe_evict_pagecache,
                spec_prefetch=spec_prefetch,
            )
            dram_fn = extract_symbol_address(moe_lib, "kimi_v7_moe_get_layer_dram_bitmap", required=False)
            if dram_fn != 0:
                orch.set_dram_bitmap_fn(dram_fn)
        except Exception:
            orch.close()
            raise
        return orch

    @classmethod
    def from_single_gpu_bridges(
        cls,
        lib_path: Path,
        fast_bridge: Any,
        moe_pool: Any,
        *,
        moe_evict_pagecache: bool = False,
        spec_prefetch: bool = False,
        n_experts: int = kTp8LoopNumExpertsTotal,
        spine_bridges: list[Any] | None = None,
        layer_owner_map: dict[int, int] | list[int] | None = None,
    ) -> "Tp8LoopOrchestrator":
        """単一 GPU またはマルチ GPU パイプライン常駐 `FastSpineBridge` と MoE プールから
        C++ 93 層シングルループを自動配線する。"""
        spine_api = build_single_gpu_spine_api_from_cdll(fast_bridge.lib, int(fast_bridge.handle))
        if hasattr(moe_pool, "bridges"):
            if not moe_pool.bridges:
                raise ValueError("moe_pool.bridges must be non-empty")
            moe_lib = moe_pool.bridges[0].lib
            moe_handles = [int(b.handle) for b in moe_pool.bridges]
            owner_lut = np.ascontiguousarray(moe_pool._expert_owner_lut, dtype=np.int32)
        else:
            moe_lib = moe_pool.lib
            moe_handles = [int(moe_pool.handle)]
            owner_lut = np.zeros(int(n_experts), dtype=np.int32)
        moe_api = build_moe_api_from_cdll(moe_lib)
        keepalive: list[Any] = [fast_bridge, moe_pool, fast_bridge.lib, moe_lib]
        if spine_bridges:
            keepalive.extend(spine_bridges)
        orch = cls(
            lib_path=lib_path,
            spine_api=spine_api,
            moe_api=moe_api,
            n_experts=n_experts,
            keepalive_refs=keepalive,
        )
        try:
            orch.configure_moe_pool(
                moe_handles=moe_handles,
                owner_lut=owner_lut,
                moe_evict_pagecache=moe_evict_pagecache,
                spec_prefetch=spec_prefetch,
            )
            dram_fn = extract_symbol_address(moe_lib, "kimi_v7_moe_get_layer_dram_bitmap", required=False)
            if dram_fn != 0:
                orch.set_dram_bitmap_fn(dram_fn)
            if spine_bridges is not None and len(spine_bridges) > 1:
                if layer_owner_map is None:
                    raise ValueError("layer_owner_map is required when len(spine_bridges) > 1")
                if isinstance(layer_owner_map, dict):
                    layer_handles = [
                        int(spine_bridges[int(layer_owner_map.get(il, 0))].handle)
                        for il in range(kTp8LoopNumLayersTotal)
                    ]
                else:
                    layer_handles = [
                        int(spine_bridges[int(layer_owner_map[il]) if il < len(layer_owner_map) else 0].handle)
                        for il in range(kTp8LoopNumLayersTotal)
                    ]
                handoff_addr = extract_symbol_address(
                    fast_bridge.lib, "kimi_fast_single_handoff_state", required=True
                )
                sync_aux_addr = extract_symbol_address(
                    fast_bridge.lib, "kimi_fast_single_sync_aux_to", required=False
                )
                orch.configure_pipeline_spine(
                    layer_spine_handles=layer_handles,
                    handoff_fn_addr=handoff_addr,
                    sync_aux_fn_addr=sync_aux_addr,
                )
        except Exception:
            orch.close()
            raise
        return orch

    def _bind_signatures(self) -> None:
        lib = self.lib
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32

        lib.kimi_tp8_loop_create.argtypes = [
            ctypes.POINTER(KimiTp8LoopSpineApi),
            ctypes.POINTER(KimiTp8LoopMoeApi),
            c_i32,
        ]
        lib.kimi_tp8_loop_create.restype = c_vp

        lib.kimi_tp8_loop_destroy.argtypes = [c_vp]
        lib.kimi_tp8_loop_destroy.restype = None

        lib.kimi_tp8_loop_get_info.argtypes = [c_vp, ctypes.POINTER(KimiTp8LoopInfo)]
        lib.kimi_tp8_loop_get_info.restype = c_i32

        lib.kimi_tp8_loop_get_abi_sizes.argtypes = [ctypes.POINTER(KimiTp8LoopAbiSizes)]
        lib.kimi_tp8_loop_get_abi_sizes.restype = c_i32

        lib.kimi_tp8_loop_get_pinned_io_ptrs.argtypes = [c_vp, ctypes.POINTER(_C_F32_P), ctypes.POINTER(_C_F32_P)]
        lib.kimi_tp8_loop_get_pinned_io_ptrs.restype = c_i32

        lib.kimi_tp8_loop_configure_moe_pool.argtypes = [
            c_vp, _C_VP_P, c_i32, _C_I32_P, c_i32, c_i32, c_i32,
        ]
        lib.kimi_tp8_loop_configure_moe_pool.restype = c_i32

        if hasattr(lib, "kimi_tp8_loop_configure_pipeline_spine"):
            lib.kimi_tp8_loop_configure_pipeline_spine.argtypes = [
                c_vp, _C_VP_P, c_i32, c_vp, c_vp,
            ]
            lib.kimi_tp8_loop_configure_pipeline_spine.restype = c_i32

        lib.kimi_tp8_loop_configure_layer.argtypes = [
            c_vp, c_i32, c_i32, _C_F32_P, ctypes.c_char_p, ctypes.c_char_p, c_i32,
        ]
        lib.kimi_tp8_loop_configure_layer.restype = c_i32

        lib.kimi_tp8_loop_reset_prefetch_history.argtypes = [c_vp]
        lib.kimi_tp8_loop_reset_prefetch_history.restype = c_i32

        lib.kimi_tp8_loop_set_scout_bg_preload.argtypes = [c_vp, c_i32, c_i32, ctypes.c_float]
        lib.kimi_tp8_loop_set_scout_bg_preload.restype = c_i32

        lib.kimi_tp8_loop_flush_bg_preload.argtypes = [c_vp, _C_I32_P, _C_I32_P, _C_I32_P, _C_F64_P]
        lib.kimi_tp8_loop_flush_bg_preload.restype = c_i32

        lib.kimi_tp8_loop_set_neural_link_csr.argtypes = [
            c_vp,
            _C_I32_P,
            c_i32,
            _C_I32_P,
            _C_I32_P,
            _C_F32_P,
            c_i32,
            c_i32,
            ctypes.c_float,
        ]
        lib.kimi_tp8_loop_set_neural_link_csr.restype = c_i32

        if hasattr(lib, "kimi_tp8_loop_set_spec_ffn_approx"):
            lib.kimi_tp8_loop_set_spec_ffn_approx.argtypes = [c_vp, c_i32, _C_U8_P]
            lib.kimi_tp8_loop_set_spec_ffn_approx.restype = c_i32

        if hasattr(lib, "kimi_tp8_loop_set_dram_bitmap_fn"):
            lib.kimi_tp8_loop_set_dram_bitmap_fn.argtypes = [c_vp, c_vp]
            lib.kimi_tp8_loop_set_dram_bitmap_fn.restype = c_i32

        if hasattr(lib, "kimi_tp8_loop_set_prefill_harq_config"):
            lib.kimi_tp8_loop_set_prefill_harq_config.argtypes = [
                c_vp,
                c_i32,
                ctypes.c_float,
                ctypes.c_float,
                c_i32,
                c_i32,
            ]
            lib.kimi_tp8_loop_set_prefill_harq_config.restype = c_i32

        if hasattr(lib, "kimi_tp8_loop_reset_prefill_harq_prompt_budget"):
            lib.kimi_tp8_loop_reset_prefill_harq_prompt_budget.argtypes = [c_vp]
            lib.kimi_tp8_loop_reset_prefill_harq_prompt_budget.restype = c_i32

        if hasattr(lib, "kimi_tp8_loop_get_prefill_harq_stats"):
            c_i64_p = ctypes.POINTER(ctypes.c_int64)
            lib.kimi_tp8_loop_get_prefill_harq_stats.argtypes = [
                c_vp,
                c_i64_p,
                c_i64_p,
                c_i64_p,
                c_i64_p,
            ]
            lib.kimi_tp8_loop_get_prefill_harq_stats.restype = c_i32

        lib.kimi_tp8_loop_run_step.argtypes = [
            c_vp,
            _C_F32_P,
            c_i32,
            c_i32,
            _C_I32_P,
            c_i32,
            ctypes.POINTER(KimiTp8LoopTreeVerifyPlan),
            c_i32,
            c_i32,
            _C_I32_P,
            c_i32,
            c_i32,
            _C_F32_P,
            ctypes.POINTER(KimiTp8LoopRouteConfig),
            ctypes.POINTER(KimiTp8LoopScoutStats),
            ctypes.POINTER(KimiTp8LoopStepStats),
        ]
        lib.kimi_tp8_loop_run_step.restype = c_i32

        lib.kimi_tp8_loop_scout_stats_reset.argtypes = [
            ctypes.POINTER(KimiTp8LoopScoutStats),
            ctypes.c_float,
            c_i32,
        ]
        lib.kimi_tp8_loop_scout_stats_reset.restype = None

        lib.kimi_tp8_loop_select_routed_experts.argtypes = [
            _C_F32_P,
            _C_F32_P,
            _C_U8_P,
            c_i32,
            ctypes.POINTER(KimiTp8LoopRouteConfig),
            _C_I32_P,
            _C_F32_P,
            _C_I32_P,
            _C_I32_P,
            _C_I32_P,
        ]
        lib.kimi_tp8_loop_select_routed_experts.restype = c_i32

        lib.kimi_tp8_loop_scout_observe_layer.argtypes = [
            ctypes.POINTER(KimiTp8LoopScoutStats),
            c_i32,
            _C_F32_P,
            _C_F32_P,
            _C_U8_P,
            c_i32,
            c_i32,
        ]
        lib.kimi_tp8_loop_scout_observe_layer.restype = c_i32

    def _require_handle(self) -> int:
        if not self.handle:
            raise RuntimeError("Tp8LoopOrchestrator handle is closed")
        return self.handle

    def close(self) -> None:
        """ネイティブハンドルとピン留め DMA バッファを冪等に解放する。"""
        h = getattr(self, "handle", None)
        if h:
            self.handle = None
            self.lib.kimi_tp8_loop_destroy(ctypes.c_void_p(h))
        if hasattr(self, "_keepalive_refs"):
            self._keepalive_refs.clear()

    def __enter__(self) -> "Tp8LoopOrchestrator":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def get_abi_sizes(self) -> dict[str, int]:
        """C++ 側の各構造体 `sizeof` を取得する。"""
        sz = KimiTp8LoopAbiSizes()
        rc = int(self.lib.kimi_tp8_loop_get_abi_sizes(ctypes.byref(sz)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_get_abi_sizes failed rc={rc}")
        return {
            "KimiTp8LoopTreeVerifyPlan": int(sz.sizeof_tree_verify_plan),
            "KimiTp8LoopSpineApi": int(sz.sizeof_spine_api),
            "KimiTp8LoopMoeApi": int(sz.sizeof_moe_api),
            "KimiTp8LoopRouteConfig": int(sz.sizeof_route_config),
            "KimiTp8LoopStepStats": int(sz.sizeof_step_stats),
            "KimiTp8LoopScoutStats": int(sz.sizeof_scout_stats),
            "KimiTp8LoopInfo": int(sz.sizeof_info),
        }

    def verify_abi_layout(self) -> None:
        """C++ と Python ctypes の全構造体サイズ一致を起動時に厳密検証する。"""
        cpp_sizes = self.get_abi_sizes()
        py_sizes = {
            "KimiTp8LoopTreeVerifyPlan": ctypes.sizeof(KimiTp8LoopTreeVerifyPlan),
            "KimiTp8LoopSpineApi": ctypes.sizeof(KimiTp8LoopSpineApi),
            "KimiTp8LoopMoeApi": ctypes.sizeof(KimiTp8LoopMoeApi),
            "KimiTp8LoopRouteConfig": ctypes.sizeof(KimiTp8LoopRouteConfig),
            "KimiTp8LoopStepStats": ctypes.sizeof(KimiTp8LoopStepStats),
            "KimiTp8LoopScoutStats": ctypes.sizeof(KimiTp8LoopScoutStats),
            "KimiTp8LoopInfo": ctypes.sizeof(KimiTp8LoopInfo),
        }
        mismatches = {
            name: (cpp_sizes[name], py_sizes[name])
            for name in py_sizes
            if cpp_sizes[name] != py_sizes[name]
        }
        if mismatches:
            raise RuntimeError(f"C++/ctypes ABI size mismatch detected: {mismatches}")

    def get_info(self) -> dict[str, Any]:
        h = self._require_handle()
        info = KimiTp8LoopInfo()
        rc = int(self.lib.kimi_tp8_loop_get_info(ctypes.c_void_p(h), ctypes.byref(info)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_get_info failed rc={rc}")
        return {
            "n_experts": int(info.n_experts),
            "pinned_buffer_count": int(info.pinned_buffer_count),
            "total_buffer_count": int(info.total_buffer_count),
            "n_configured_layers": int(info.n_configured_layers),
            "n_moe_gpus": int(info.n_moe_gpus),
            "moe_evict_pagecache": bool(info.moe_evict_pagecache),
            "spec_prefetch": bool(info.spec_prefetch),
            "total_dma_bytes": int(info.total_dma_bytes),
        }

    def get_pinned_io_views(self) -> tuple[np.ndarray, np.ndarray]:
        """C++ 所有の 256 B 整列ピン留め `[32, 7168]` I/O バッファへの NumPy ビュー `(h_embed, h_normed)` を返す。

        所有権: `self.close()` まで有効。解放後にこのビューへアクセスしてはならない。
        """
        h = self._require_handle()
        p_emb = _C_F32_P()
        p_norm = _C_F32_P()
        rc = int(
            self.lib.kimi_tp8_loop_get_pinned_io_ptrs(
                ctypes.c_void_p(h), ctypes.byref(p_emb), ctypes.byref(p_norm)
            )
        )
        if rc != 0 or not p_emb or not p_norm:
            raise RuntimeError(f"kimi_tp8_loop_get_pinned_io_ptrs failed rc={rc}")
        shape = (kTp8LoopMaxStepTokens, kTp8LoopHiddenDim)
        emb_view = np.ctypeslib.as_array(p_emb, shape=shape)
        norm_view = np.ctypeslib.as_array(p_norm, shape=shape)
        return emb_view, norm_view

    def configure_pipeline_spine(
        self,
        *,
        layer_spine_handles: list[int],
        handoff_fn_addr: int,
        sync_aux_fn_addr: int = 0,
    ) -> None:
        """マルチ GPU パイプライン Spine の層別ハンドル表と状態引継コールバックを C++ ループへ登録する。"""
        h = self._require_handle()
        if not hasattr(self.lib, "kimi_tp8_loop_configure_pipeline_spine"):
            raise RuntimeError(
                "libkimi_v7_tp8_loop.so lacks kimi_tp8_loop_configure_pipeline_spine ABI (rebuild required)"
            )
        if not layer_spine_handles or len(layer_spine_handles) > kTp8LoopNumLayersTotal:
            raise ValueError(f"layer_spine_handles length out of range: {len(layer_spine_handles)}")
        if not handoff_fn_addr:
            raise ValueError("handoff_fn_addr must be non-null")
        h_arr = (ctypes.c_void_p * len(layer_spine_handles))(*[ctypes.c_void_p(int(x)) for x in layer_spine_handles])
        rc = int(
            self.lib.kimi_tp8_loop_configure_pipeline_spine(
                ctypes.c_void_p(h),
                h_arr,
                ctypes.c_int32(len(layer_spine_handles)),
                ctypes.c_void_p(int(handoff_fn_addr)),
                ctypes.c_void_p(int(sync_aux_fn_addr)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_configure_pipeline_spine failed rc={rc}")

    def configure_moe_pool(
        self,
        moe_handles: list[int],
        owner_lut: np.ndarray,
        *,
        moe_evict_pagecache: bool = False,
        spec_prefetch: bool = False,
    ) -> None:
        h = self._require_handle()
        n_g = len(moe_handles)
        if n_g <= 0 or n_g > kTp8LoopMaxMoeGpus:
            raise ValueError(f"n_moe_gpus must be in [1, {kTp8LoopMaxMoeGpus}], got {n_g}")
        lut_c = np.ascontiguousarray(owner_lut.reshape(-1), dtype=np.int32)
        if int(lut_c.size) != self.n_experts:
            raise ValueError(f"owner_lut size ({lut_c.size}) != n_experts ({self.n_experts})")
        h_arr = (ctypes.c_void_p * n_g)(*[ctypes.c_void_p(int(x)) for x in moe_handles])
        rc = int(
            self.lib.kimi_tp8_loop_configure_moe_pool(
                ctypes.c_void_p(h),
                h_arr,
                ctypes.c_int32(n_g),
                lut_c.ctypes.data_as(_C_I32_P),
                ctypes.c_int32(self.n_experts),
                ctypes.c_int32(1 if moe_evict_pagecache else 0),
                ctypes.c_int32(1 if spec_prefetch else 0),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_configure_moe_pool failed rc={rc}")

    def sync_moe_pool(
        self,
        moe_pool: Any,
        *,
        moe_evict_pagecache: bool = False,
        spec_prefetch: bool = False,
    ) -> None:
        """LRU 自動重み再計算後などに `moe_pool` の最新 `owner_lut` / ハンドル列を再同期する。"""
        if hasattr(moe_pool, "bridges"):
            moe_handles = [int(b.handle) for b in moe_pool.bridges]
            owner_lut = np.ascontiguousarray(moe_pool._expert_owner_lut, dtype=np.int32)
        else:
            moe_handles = [int(moe_pool.handle)]
            owner_lut = np.zeros(self.n_experts, dtype=np.int32)
        self.configure_moe_pool(
            moe_handles=moe_handles,
            owner_lut=owner_lut,
            moe_evict_pagecache=moe_evict_pagecache,
            spec_prefetch=spec_prefetch,
        )

    def configure_layer(
        self,
        layer_idx: int,
        *,
        is_dsa: bool,
        r_bias: np.ndarray | None = None,
        sq2_path: Path | str | None = None,
        fine_path: Path | str | None = None,
        default_m_active: int = 0,
    ) -> None:
        h = self._require_handle()
        il = int(layer_idx)
        if il == 0:
            bias_ptr = _C_F32_P()
            sq2_b = None
            fine_b = None
        else:
            if r_bias is None or sq2_path is None:
                raise ValueError(f"MoE layer {il} requires non-null r_bias and sq2_path")
            bias_c = np.ascontiguousarray(r_bias.reshape(-1), dtype=np.float32)
            if int(bias_c.size) != self.n_experts:
                raise ValueError(f"Layer {il} r_bias size ({bias_c.size}) != n_experts ({self.n_experts})")
            bias_ptr = bias_c.ctypes.data_as(_C_F32_P)
            sq2_b = str(sq2_path).encode("utf-8")
            fine_b = str(fine_path).encode("utf-8") if fine_path is not None else b""
        rc = int(
            self.lib.kimi_tp8_loop_configure_layer(
                ctypes.c_void_p(h),
                ctypes.c_int32(il),
                ctypes.c_int32(1 if is_dsa else 0),
                bias_ptr,
                sq2_b,
                fine_b,
                ctypes.c_int32(int(default_m_active)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_configure_layer failed rc={rc} for layer {il}")

    def configure_all_layers_from_runner(
        self,
        runner: Any,
        layers: list[int] | None = None,
    ) -> int:
        """`KimiV7FastRunner` の `_small_f32_cache` / `moe_dir` / `nozo_layer_m_schedule` から全層を一括登録する。"""
        target_layers = list(range(kTp8LoopNumLayersTotal)) if layers is None else [int(x) for x in layers]
        for il in target_layers:
            is_dsa = il in kDsaLayers0Indexed
            if il == 0:
                self.configure_layer(0, is_dsa=is_dsa, default_m_active=0)
            else:
                bias_key = f"language_model.model.layers.{il}.block_sparse_moe.gate.e_score_correction_bias"
                r_bias = runner._small_f32_cache[bias_key]
                m_def = int(runner.nozo_layer_m_schedule.get(il, runner.m_active))
                self.configure_layer(
                    il,
                    is_dsa=is_dsa,
                    r_bias=r_bias,
                    sq2_path=runner.moe_dir / f"layer_{il:02d}_h64sq2.bin",
                    fine_path=runner.moe_dir / f"layer_{il:02d}_h64sq4_fine.bin",
                    default_m_active=m_def,
                )
        return len(target_layers)

    def reset_prefetch_history(self) -> None:
        h = self._require_handle()
        rc = int(self.lib.kimi_tp8_loop_reset_prefetch_history(ctypes.c_void_p(h)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_reset_prefetch_history failed rc={rc}")

    @property
    def has_bg_preload_backend(self) -> bool:
        """`libkimi_v7_moe.so` が純 CPU DRAM 先読み関数 `kimi_v7_moe_warm_dram_sq2_layer` を公開しているか。"""
        return bool(self._moe_api.warm_dram_sq2_layer)

    def set_scout_bg_preload(
        self,
        enabled: bool,
        max_experts_per_layer: int = kTp8LoopDefaultBgMaxExpertsPerLayer,
        min_neural_mass: float = kTp8LoopDefaultBgMinNeuralMass,
    ) -> None:
        """Phase 1 スカウト時の裏 CPU スレッド DRAM 先読み（オートマトン先読み）を設定する。

        `moe_api.warm_dram_sq2_layer == 0` (旧 `.so`) ではスレッドを起動せず安全に無効動作する。
        """
        h = self._require_handle()
        if int(max_experts_per_layer) < 0:
            raise ValueError(f"max_experts_per_layer must be >= 0, got {max_experts_per_layer}")
        if float(min_neural_mass) < 0.0:
            raise ValueError(f"min_neural_mass must be >= 0.0, got {min_neural_mass}")
        rc = int(
            self.lib.kimi_tp8_loop_set_scout_bg_preload(
                ctypes.c_void_p(h),
                ctypes.c_int32(1 if enabled else 0),
                ctypes.c_int32(int(max_experts_per_layer)),
                ctypes.c_float(float(min_neural_mass)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_set_scout_bg_preload failed rc={rc}")

    def flush_bg_preload(self) -> dict[str, Any]:
        """裏 I/O キュー残ジョブの完了を待機し、累積先読み統計を返してカウンタを初期化する。"""
        h = self._require_handle()
        c_enq = ctypes.c_int32(0)
        c_ld = ctypes.c_int32(0)
        c_cached = ctypes.c_int32(0)
        c_bg_ms = ctypes.c_double(0.0)
        t0 = time.perf_counter()
        rc = int(
            self.lib.kimi_tp8_loop_flush_bg_preload(
                ctypes.c_void_p(h),
                ctypes.byref(c_enq),
                ctypes.byref(c_ld),
                ctypes.byref(c_cached),
                ctypes.byref(c_bg_ms),
            )
        )
        flush_wait_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_flush_bg_preload failed rc={rc}")
        return {
            "enqueued": int(c_enq.value),
            "loaded": int(c_ld.value),
            "already_cached": int(c_cached.value),
            "bg_ms": round(float(c_bg_ms.value), 3),
            "flush_wait_ms": round(float(flush_wait_ms), 3),
        }

    def set_spec_ffn_approx(
        self,
        branch_expert_pool_cap: int = 0,
        layer_skip_indices: Sequence[int] | None = None,
    ) -> int:
        """投機ツリー検証時の FFN 近似（枝エキスパート共有プール圧縮・層別 Routed-MoE スキップ）を設定する。"""
        h = self._require_handle()
        if not hasattr(self.lib, "kimi_tp8_loop_set_spec_ffn_approx"):
            return 0
        mask_arr: np.ndarray | None = None
        mask_ptr = ctypes.POINTER(ctypes.c_uint8)()
        if layer_skip_indices is not None:
            mask_arr = np.zeros(kTp8LoopNumLayersTotal, dtype=np.uint8)
            for lid in layer_skip_indices:
                il = int(lid)
                if 1 <= il < kTp8LoopNumLayersTotal:
                    mask_arr[il] = 1
            mask_ptr = mask_arr.ctypes.data_as(_C_U8_P)
        rc = int(
            self.lib.kimi_tp8_loop_set_spec_ffn_approx(
                ctypes.c_void_p(h),
                int(branch_expert_pool_cap),
                mask_ptr,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_set_spec_ffn_approx failed rc={rc}")
        self._spec_branch_pool_cap = int(branch_expert_pool_cap)
        self._spec_layer_skip_indices = (
            [int(x) for x in layer_skip_indices] if layer_skip_indices is not None else None
        )
        return rc

    def set_dram_bitmap_fn(self, fn_addr: int) -> int:
        """Prefill-HARQ 第 2 階層 Host DRAM ビットマップ取得関数ポインタを登録する。"""
        h = self._require_handle()
        if not hasattr(self.lib, "kimi_tp8_loop_set_dram_bitmap_fn"):
            return 0
        rc = int(self.lib.kimi_tp8_loop_set_dram_bitmap_fn(ctypes.c_void_p(h), ctypes.c_void_p(int(fn_addr))))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_set_dram_bitmap_fn failed rc={rc}")
        return rc

    def set_prefill_harq_config(
        self,
        *,
        enabled: bool,
        exposure_thresh: float = 0.22,
        mid_exposure_thresh: float = 0.38,
        dram_free_enabled: bool = True,
        prompt_cap_per_layer: int = 4,
    ) -> int:
        """Prefill-HARQ 方式 A (層内露出ゲート + DRAM 2 段ホット + プロンプト単位上限) を設定する。"""
        h = self._require_handle()
        if not hasattr(self.lib, "kimi_tp8_loop_set_prefill_harq_config"):
            return 0
        rc = int(
            self.lib.kimi_tp8_loop_set_prefill_harq_config(
                ctypes.c_void_p(h),
                1 if enabled else 0,
                ctypes.c_float(float(exposure_thresh)),
                ctypes.c_float(float(mid_exposure_thresh)),
                1 if dram_free_enabled else 0,
                int(prompt_cap_per_layer),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_set_prefill_harq_config failed rc={rc}")
        return rc

    def reset_prefill_harq_prompt_budget(self) -> int:
        """プロンプト先頭で Prefill-HARQ 方式 A の層別累積コールド使用数を 0 リセットする。"""
        h = self._require_handle()
        if not hasattr(self.lib, "kimi_tp8_loop_reset_prefill_harq_prompt_budget"):
            return 0
        rc = int(self.lib.kimi_tp8_loop_reset_prefill_harq_prompt_budget(ctypes.c_void_p(h)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_reset_prefill_harq_prompt_budget failed rc={rc}")
        return rc

    def get_prefill_harq_stats(self) -> dict[str, int]:
        """Prefill-HARQ 方式 A の累積 ACK/NACK 層数・DRAM ヒット数・NVMe コールド読込数を取得する。"""
        h = self._require_handle()
        if not hasattr(self.lib, "kimi_tp8_loop_get_prefill_harq_stats"):
            return {
                "layers_ack": 0,
                "layers_nack": 0,
                "dram_free_hits": 0,
                "nvme_cold_loaded": 0,
            }
        ack = ctypes.c_int64(0)
        nack = ctypes.c_int64(0)
        dram_hits = ctypes.c_int64(0)
        nvme_cold = ctypes.c_int64(0)
        rc = int(
            self.lib.kimi_tp8_loop_get_prefill_harq_stats(
                ctypes.c_void_p(h),
                ctypes.byref(ack),
                ctypes.byref(nack),
                ctypes.byref(dram_hits),
                ctypes.byref(nvme_cold),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_get_prefill_harq_stats failed rc={rc}")
        return {
            "layers_ack": int(ack.value),
            "layers_nack": int(nack.value),
            "dram_free_hits": int(dram_hits.value),
            "nvme_cold_loaded": int(nvme_cold.value),
        }

    def set_neural_link_csr(
        self,
        csr: Any | None = None,
        *,
        indptr: np.ndarray | None = None,
        dst_layers: np.ndarray | None = None,
        dst_exps: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        max_lookahead_exps_per_layer: int = kTp8LoopDefaultNeuralLinkMaxPerLayer,
        min_weight: float = kTp8LoopDefaultNeuralLinkMinWeight,
    ) -> int:
        """`NeuralLinkAutomaton.export_compact_csr()` または生配列から C++ 層間先読み CSR を登録・解除する。

        入力:
          - `csr`: `CompactLinkCsr` (`row_ptr, dst_layer, dst_exp, weight_f32`) または `None` (解除)。
          - もしくは `indptr`, `dst_layers`, `dst_exps`, `weights` の直接指定。
        戻り値:
          - 登録した辺数 `nnz` (解除時は `0`)。
        """
        h = self._require_handle()
        if int(max_lookahead_exps_per_layer) < 0:
            raise ValueError(
                f"max_lookahead_exps_per_layer must be >= 0, got {max_lookahead_exps_per_layer}"
            )
        if float(min_weight) < 0.0:
            raise ValueError(f"min_weight must be >= 0.0, got {min_weight}")

        if csr is not None:
            indptr = csr.row_ptr
            dst_layers = csr.dst_layer
            dst_exps = csr.dst_exp
            weights = csr.weight_f32

        if indptr is None:
            rc = int(
                self.lib.kimi_tp8_loop_set_neural_link_csr(
                    ctypes.c_void_p(h),
                    _C_I32_P(),
                    ctypes.c_int32(0),
                    _C_I32_P(),
                    _C_I32_P(),
                    _C_F32_P(),
                    ctypes.c_int32(0),
                    ctypes.c_int32(int(max_lookahead_exps_per_layer)),
                    ctypes.c_float(float(min_weight)),
                )
            )
            if rc != 0:
                raise RuntimeError(f"kimi_tp8_loop_set_neural_link_csr(clear) failed rc={rc}")
            return 0

        indptr_c = np.ascontiguousarray(indptr.reshape(-1), dtype=np.int32)
        nnz = 0 if dst_exps is None else int(np.asarray(dst_exps).size)
        if nnz == 0:
            rc = int(
                self.lib.kimi_tp8_loop_set_neural_link_csr(
                    ctypes.c_void_p(h),
                    _C_I32_P(),
                    ctypes.c_int32(0),
                    _C_I32_P(),
                    _C_I32_P(),
                    _C_F32_P(),
                    ctypes.c_int32(0),
                    ctypes.c_int32(int(max_lookahead_exps_per_layer)),
                    ctypes.c_float(float(min_weight)),
                )
            )
            if rc != 0:
                raise RuntimeError(f"kimi_tp8_loop_set_neural_link_csr(empty) failed rc={rc}")
            return 0

        if dst_layers is None or dst_exps is None or weights is None:
            raise ValueError("dst_layers, dst_exps, and weights are required when nnz > 0")
        dl_c = np.ascontiguousarray(np.asarray(dst_layers).reshape(-1), dtype=np.int32)
        de_c = np.ascontiguousarray(np.asarray(dst_exps).reshape(-1), dtype=np.int32)
        w_c = np.ascontiguousarray(np.asarray(weights).reshape(-1), dtype=np.float32)
        if int(dl_c.size) != nnz or int(de_c.size) != nnz or int(w_c.size) != nnz:
            raise ValueError(
                f"CSR array length mismatch: dst_layers={dl_c.size}, dst_exps={de_c.size}, weights={w_c.size}"
            )
        rc = int(
            self.lib.kimi_tp8_loop_set_neural_link_csr(
                ctypes.c_void_p(h),
                indptr_c.ctypes.data_as(_C_I32_P),
                ctypes.c_int32(int(indptr_c.size)),
                dl_c.ctypes.data_as(_C_I32_P),
                de_c.ctypes.data_as(_C_I32_P),
                w_c.ctypes.data_as(_C_F32_P),
                ctypes.c_int32(nnz),
                ctypes.c_int32(int(max_lookahead_exps_per_layer)),
                ctypes.c_float(float(min_weight)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_set_neural_link_csr failed rc={rc} (nnz={nnz})")
        return nnz

    def clear_neural_link_csr(self) -> None:
        """登録済みの C++ 層間 NeuralLink CSR 先読みテーブルを安全に解除する。"""
        self.set_neural_link_csr(None)

    def create_scout_buffer(
        self,
        min_score_margin: float = kTp8LoopDefaultScoutMinMargin,
    ) -> Tp8LoopScoutBuffer:
        """ゼロコールバック C++ Neural Scout コレクタ用バッファを生成する。"""
        return Tp8LoopScoutBuffer(self.lib, min_score_margin=min_score_margin, n_experts=self.n_experts)

    def run_step(
        self,
        h_embed: np.ndarray,
        layer_ids: list[int] | np.ndarray,
        anchor_token_id: int,
        route_cfg: KimiTp8LoopRouteConfig,
        *,
        tree_plan: Any | None = None,
        save_snapshot: bool = False,
        export_dsa_layer: int = -1,
        custom_aux_slots: dict[int, int] | list[int] | np.ndarray | None = None,
        run_lm_head: bool = True,
        last_token_only: bool = True,
        scout_buffer: Tp8LoopScoutBuffer | None = None,
        out_h_normed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """1 回の C 呼び出しで全指定層を実行し `(h_normed, step_stats_dict)` を返す。"""
        h = self._require_handle()
        emb_c = np.ascontiguousarray(h_embed, dtype=np.float32)
        if emb_c.ndim != 2 or int(emb_c.shape[1]) != kTp8LoopHiddenDim:
            raise ValueError(f"h_embed must have shape [T, {kTp8LoopHiddenDim}], got {emb_c.shape}")
        n_tok = int(emb_c.shape[0])
        if n_tok <= 0 or n_tok > kTp8LoopMaxStepTokens:
            raise ValueError(f"n_tok={n_tok} out of range [1, {kTp8LoopMaxStepTokens}]")

        layers_c = np.ascontiguousarray(layer_ids, dtype=np.int32).reshape(-1)
        if int(layers_c.size) <= 0 or int(layers_c.size) > kTp8LoopNumLayersTotal:
            raise ValueError(f"n_layers={layers_c.size} out of range [1, {kTp8LoopNumLayersTotal}]")

        # `KisnTreeVerifyPlan` または `KimiTp8LoopTreeVerifyPlan` のどちらでもバイナリ互換で受理
        tree_ptr: Any = ctypes.POINTER(KimiTp8LoopTreeVerifyPlan)()
        if tree_plan is not None:
            if ctypes.sizeof(tree_plan) != ctypes.sizeof(KimiTp8LoopTreeVerifyPlan):
                raise ValueError(
                    f"tree_plan sizeof ({ctypes.sizeof(tree_plan)}) != {ctypes.sizeof(KimiTp8LoopTreeVerifyPlan)}"
                )
            tree_ptr = ctypes.cast(ctypes.byref(tree_plan), ctypes.POINTER(KimiTp8LoopTreeVerifyPlan))

        aux_arr: np.ndarray | None = None
        aux_ptr = _C_I32_P()
        if custom_aux_slots is not None:
            if isinstance(custom_aux_slots, dict):
                aux_arr = np.full(kTp8LoopNumLayersTotal, -1, dtype=np.int32)
                for lid, slot in custom_aux_slots.items():
                    aux_arr[int(lid)] = int(slot)
            else:
                aux_arr = np.ascontiguousarray(custom_aux_slots, dtype=np.int32).reshape(-1)
                if int(aux_arr.size) != kTp8LoopNumLayersTotal:
                    raise ValueError(
                        f"custom_aux_slots length ({aux_arr.size}) must be {kTp8LoopNumLayersTotal}"
                    )
            aux_ptr = aux_arr.ctypes.data_as(_C_I32_P)

        out_rows = (1 if last_token_only else n_tok) if run_lm_head else 0
        if run_lm_head:
            if out_h_normed is not None:
                if (
                    out_h_normed.dtype != np.float32
                    or not out_h_normed.flags.c_contiguous
                    or out_h_normed.shape != (out_rows, kTp8LoopHiddenDim)
                ):
                    raise ValueError(
                        f"out_h_normed must be C-contiguous float32[({out_rows}, {kTp8LoopHiddenDim})], "
                        f"got dtype={out_h_normed.dtype} shape={out_h_normed.shape}"
                    )
                out_view = out_h_normed
            else:
                out_view = self._reusable_h_normed[:out_rows]
            out_ptr = out_view.ctypes.data_as(_C_F32_P)
        else:
            out_view = np.empty((0, kTp8LoopHiddenDim), dtype=np.float32)
            out_ptr = _C_F32_P()

        scout_ptr = (
            ctypes.byref(scout_buffer.struct)
            if scout_buffer is not None
            else ctypes.POINTER(KimiTp8LoopScoutStats)()
        )
        stats = KimiTp8LoopStepStats()

        rc = int(
            self.lib.kimi_tp8_loop_run_step(
                ctypes.c_void_p(h),
                emb_c.ctypes.data_as(_C_F32_P),
                ctypes.c_int32(n_tok),
                ctypes.c_int32(int(anchor_token_id)),
                layers_c.ctypes.data_as(_C_I32_P),
                ctypes.c_int32(int(layers_c.size)),
                tree_ptr,
                ctypes.c_int32(1 if save_snapshot else 0),
                ctypes.c_int32(int(export_dsa_layer)),
                aux_ptr,
                ctypes.c_int32(1 if run_lm_head else 0),
                ctypes.c_int32(1 if last_token_only else 0),
                out_ptr,
                ctypes.byref(route_cfg),
                scout_ptr,
                ctypes.byref(stats),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_run_step failed rc={rc} (n_tok={n_tok}, n_layers={layers_c.size})")
        return (out_view.copy() if (run_lm_head and out_h_normed is None) else out_view), stats.to_dict()

    def select_routed_experts(
        self,
        r_probs: np.ndarray,
        r_bias: np.ndarray,
        route_cfg: KimiTp8LoopRouteConfig,
        hot_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
        """単体検証用: C++ ルータ (`kimi_tp8_loop_select_routed_experts`) を直接呼び出す。"""
        p_c = np.ascontiguousarray(r_probs, dtype=np.float32)
        b_c = np.ascontiguousarray(r_bias.reshape(-1), dtype=np.float32)
        n_tok = int(p_c.shape[0])
        k_use = int(route_cfg.k_active)
        if hot_mask is not None:
            hm_c = np.ascontiguousarray(hot_mask.reshape(-1), dtype=np.uint8)
            hm_ptr = hm_c.ctypes.data_as(_C_U8_P)
        else:
            hm_c = None
            hm_ptr = _C_U8_P()
        exp_ids = np.empty((n_tok, k_use), dtype=np.int32)
        route_w = np.empty((n_tok, k_use), dtype=np.float32)
        c_hot = ctypes.c_int32(0)
        c_cold = ctypes.c_int32(0)
        c_uniq = ctypes.c_int32(0)
        rc = int(
            self.lib.kimi_tp8_loop_select_routed_experts(
                p_c.ctypes.data_as(_C_F32_P),
                b_c.ctypes.data_as(_C_F32_P),
                hm_ptr,
                ctypes.c_int32(n_tok),
                ctypes.byref(route_cfg),
                exp_ids.ctypes.data_as(_C_I32_P),
                route_w.ctypes.data_as(_C_F32_P),
                ctypes.byref(c_hot),
                ctypes.byref(c_cold),
                ctypes.byref(c_uniq),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_select_routed_experts failed rc={rc}")
        return exp_ids, route_w, {
            "nozo_hot_selected": int(c_hot.value),
            "nozo_cold_selected": int(c_cold.value),
            "unique_selected": int(c_uniq.value),
        }

    def scout_observe_layer(
        self,
        scout_buffer: Tp8LoopScoutBuffer,
        layer_idx: int,
        r_probs: np.ndarray,
        r_bias: np.ndarray,
        k_active: int,
        hot_mask: np.ndarray | None = None,
    ) -> None:
        """単体検証用: C++ 内蔵 Neural Scout 観測器 (`kimi_tp8_loop_scout_observe_layer`) を直接呼び出す。"""
        p_c = np.ascontiguousarray(r_probs, dtype=np.float32)
        b_c = np.ascontiguousarray(r_bias.reshape(-1), dtype=np.float32)
        if hot_mask is not None:
            hm_c = np.ascontiguousarray(hot_mask.reshape(-1), dtype=np.uint8)
            hm_ptr = hm_c.ctypes.data_as(_C_U8_P)
        else:
            hm_c = None
            hm_ptr = _C_U8_P()
        rc = int(
            self.lib.kimi_tp8_loop_scout_observe_layer(
                ctypes.byref(scout_buffer.struct),
                ctypes.c_int32(int(layer_idx)),
                p_c.ctypes.data_as(_C_F32_P),
                b_c.ctypes.data_as(_C_F32_P),
                hm_ptr,
                ctypes.c_int32(int(p_c.shape[0])),
                ctypes.c_int32(int(k_active)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_loop_scout_observe_layer failed rc={rc}")
