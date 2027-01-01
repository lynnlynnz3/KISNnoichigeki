#!/usr/bin/env python3
"""KISNnoichigeki V7 — Wave V4: 8xV100 Full-Mesh Spine Tensor Parallelism (TP8) Python Bridge.

責務 (Responsibility):
  - 独立 CUDA ライブラリ `libkimi_v7_v100_spine_tp8.so` (`kimi_v7_v100_spine_tp8.h`) の
    全 C ABI 構造体・関数を `ctypes` で厳密写像し、Python 側 (`KimiV7FastRunner`) から安全に駆動する。
  - Kimi-K3.1-Pro (2.78T) 全 93 層 (`layer_00..92_spine.safetensors` + `global_spine.safetensors`) を
    各重みの正しいシャーディング方針 (`Replicated` / `Row` / `Col` / `KvbHeads` / `Gpu0Only`) で
    1..8 基の明示指定 GPU (`gpu_indices`) へ一括常駐ロードし、各層 safetensors mmap を即座に閉じて
    ホスト RAM ページキャッシュ消費を 0 GiB へ解放する。
  - 既存 `FastSpineBridge` と同一の状態管理・エクスポート契約 (`reset_cache`, `rollback`,
    `commit_tree_path`, `get_dspark_export`, `copy_aux_hidden_host`, `get_device_info`) を提供し、
    `kimi_v7_dspark_bridge.py` および `kimi_nozo_server.py` と透過的に接続する。

所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
  - `Tp8SpineBridge` は `kimi_tp8_create` で得たネイティブハンドルを単独所有し、`close()` で解放する。
  - `register_weight_from_reader` は `SafetensorsShardReader` の mmap ビューへ ctypes 循環参照を残さぬよう
    整数アドレス (`int(arr.ctypes.data)`) のみを同期 C 呼び出しへ渡し、返却前にビュー参照を破棄する。
  - `gpu_indices` は明示指定 (1/2/4/8 基、96 ヘッド約数) のみ受理し、RTX 3090 や `sm_86` を一切仮定しない。

ここでは扱わないこと (Out of Scope):
  - Routed MoE エキスパート実行 (`MultiGpuMoePool` / `libkimi_v7_moe.so` が担当)。
  - `lm_head` および公式 `OfficialDSparkDrafter` 実行 (専用 `dspark_fast` スリムブリッジが担当)。
"""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from kimi_v7_fast_proto import (
    KisnDsparkTargetExportView,
    KisnTreeCommitPlan,
    KisnTreeVerifyPlan,
    build_tree_commit_plan,
)
from kimi_v7_inference_proto import (
    SafetensorsShardReader,
    kDsaLayers0Indexed,
    kHiddenSize,
    kKdaConvKernel,
    kKdaGateLowerBound,
    kKdaHeadDim,
    kLatentDim,
    kMlaKvLoraRank,
    kMlaQLoraRank,
    kMxfp8GroupSize,
    kNumHeads,
    kNumLayersTotal,
)

# ---- Wave V4 TP8 C ABI 定数 (`kimi_v7_v100_spine_tp8.h` と 1 対 1 一致・単位付き) ----
kDefaultSpineTp8LibPath = Path(__file__).resolve().parent.parent / "build" / "libkimi_v7_v100_spine_tp8.so"

kTp8MaxGpus = 8
kTp8AllowedGpuCounts: tuple[int, ...] = (1, 2, 4, 8)  # 96 heads / 896 experts / 3584 latent / 896 uint4 AllReduce すべての公約数
kTp8NumLayersTotal = kNumLayersTotal  # 93
kTp8NumKdaLayers = 69
kTp8NumDsaLayers = 24
kTp8HiddenDim = kHiddenSize           # 7168
kTp8NumHeads = kNumHeads              # 96
kTp8KdaHeadDim = kKdaHeadDim          # 128
kTp8KdaInnerDim = kTp8NumHeads * kTp8KdaHeadDim  # 12,288
kTp8KdaConvKernel = kKdaConvKernel    # 4
kTp8MlaQLoraRank = kMlaQLoraRank      # 1536
kTp8MlaKvLoraRank = kMlaKvLoraRank    # 512
kTp8MlaKPeDim = 64
kTp8MlaQkNopeDim = 128
kTp8MlaQHeadFullDim = kTp8MlaQkNopeDim + kTp8MlaKPeDim  # 192
kTp8MlaQCatDim = kTp8MlaKvLoraRank + kTp8MlaKPeDim      # 576
kTp8DsaKvbPerHeadRows = 256
kTp8IdxNumHeads = 32
kTp8IdxHeadDim = 128
kTp8AttnResBlockSize = 12
kTp8MaxResiStackSlots = 12
kTp8MaxStepTokens = 32
kTp8DefaultMinFreeMib = 384
kTp8DsparkAuxLayerCount = 5
kTp8TopPageAggLayers = 4

# 重み形式識別子 (既存 0..3 は 100% 後方互換、4..5 は Wave V7-A オプトイン量子化)
kTp8WeightKindNone = 0
kTp8WeightKindMxfp8 = 1
kTp8WeightKindBf16 = 2
kTp8WeightKindF32 = 3
kTp8WeightKindInt8G128FromBf16 = 4
kTp8WeightKindNvfp4B16FromMxfp8 = 5
kTp8WeightKindInt8G128 = kTp8WeightKindInt8G128FromBf16
kTp8WeightKindNvfp4B16 = kTp8WeightKindNvfp4B16FromMxfp8

kTp8Int8GroupSize = 128
kTp8ValidSpineQuantProfiles: tuple[str, ...] = (
    "none",
    "option_a",
    "balanced",
    "maxspeed",
    "calibrated_v8",
    "calibrated_v8_dsa_int8",
)

# TP シャーディング方針識別子
kTp8ShardReplicated = 0
kTp8ShardRow = 1
kTp8ShardCol = 2
kTp8ShardKvbHeads = 3
kTp8ShardGpu0Only = 4

kBytesPerMib = 1024.0 * 1024.0
kBytesPerGib = 1024.0 * 1024.0 * 1024.0

# 公開 C ポインタ型エイリアス
_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_F64_P = ctypes.POINTER(ctypes.c_double)


# ---- `kimi_v7_v100_spine_tp8.h` バイナリ厳密一致 ctypes 構造体 ----
class KimiTp8WeightDesc(ctypes.Structure):
    """重み登録記述子 (`kimi_v7_v100_spine_tp8.h::KimiTp8WeightDesc`)。"""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("shard_mode", ctypes.c_int32),
        ("full_out_dim", ctypes.c_int32),
        ("full_in_dim", ctypes.c_int32),
        ("w_host", ctypes.c_void_p),
        ("s_host", ctypes.c_void_p),
    ]


class KimiTp8KdaLayerDesc(ctypes.Structure):
    """KDA 1 層登録記述子 (`kimi_v7_v100_spine_tp8.h::KimiTp8KdaLayerDesc`)。"""

    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("fa_wid", ctypes.c_int32),
        ("q_wid", ctypes.c_int32),
        ("k_wid", ctypes.c_int32),
        ("v_wid", ctypes.c_int32),
        ("fb_wid", ctypes.c_int32),
        ("b_wid", ctypes.c_int32),
        ("g_wid", ctypes.c_int32),
        ("o_wid", ctypes.c_int32),
        ("gate_lower_bound", ctypes.c_float),
        ("res_norm_w", _C_F32_P),
        ("res_proj_w", _C_F32_P),
        ("input_norm_w", _C_F32_P),
        ("q_conv_w", _C_F32_P),
        ("k_conv_w", _C_F32_P),
        ("v_conv_w", _C_F32_P),
        ("o_norm_w", _C_F32_P),
        ("dt_bias", _C_F32_P),
        ("a_log", _C_F32_P),
    ]


class KimiTp8DsaLayerDesc(ctypes.Structure):
    """DSA 1 層登録記述子 (`kimi_v7_v100_spine_tp8.h::KimiTp8DsaLayerDesc`)。"""

    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("qa_wid", ctypes.c_int32),
        ("qb_wid", ctypes.c_int32),
        ("kva_wid", ctypes.c_int32),
        ("kvb_wid", ctypes.c_int32),
        ("g_wid", ctypes.c_int32),
        ("o_wid", ctypes.c_int32),
        ("enable_indexer", ctypes.c_int32),
        ("wqb_wid", ctypes.c_int32),
        ("wk_wid", ctypes.c_int32),
        ("wp_wid", ctypes.c_int32),
        ("res_norm_w", _C_F32_P),
        ("res_proj_w", _C_F32_P),
        ("input_norm_w", _C_F32_P),
        ("qa_norm_w", _C_F32_P),
        ("kva_norm_w", _C_F32_P),
        ("ik_norm_w", _C_F32_P),
        ("ik_norm_b", _C_F32_P),
    ]


class KimiTp8DenseMlpDesc(ctypes.Structure):
    """Layer 0 Dense SiTU-GLU MLP 登録記述子 (`kimi_v7_v100_spine_tp8.h::KimiTp8DenseMlpDesc`)。"""

    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("gate_wid", ctypes.c_int32),
        ("up_wid", ctypes.c_int32),
        ("down_wid", ctypes.c_int32),
        ("res_norm_w", _C_F32_P),
        ("res_proj_w", _C_F32_P),
        ("post_norm_w", _C_F32_P),
    ]


class KimiTp8MoeSpineLayerDesc(ctypes.Structure):
    """MoE 92 層 Spine 登録記述子 (`kimi_v7_v100_spine_tp8.h::KimiTp8MoeSpineLayerDesc`)。"""

    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("gate_wid", ctypes.c_int32),
        ("routed_down_wid", ctypes.c_int32),
        ("routed_up_wid", ctypes.c_int32),
        ("shared_gate_wid", ctypes.c_int32),
        ("shared_up_wid", ctypes.c_int32),
        ("shared_down_wid", ctypes.c_int32),
        ("res_norm_w", _C_F32_P),
        ("res_proj_w", _C_F32_P),
        ("post_norm_w", _C_F32_P),
        ("routed_norm_w", _C_F32_P),
    ]


class KimiTp8VramStats(ctypes.Structure):
    """VRAM テレメトリ構造体 (`kimi_v7_v100_spine_tp8.h::KimiTp8VramStats`)。"""

    _fields_ = [
        ("n_gpus", ctypes.c_int32),
        ("p2p_pairs_enabled", ctypes.c_int32),
        ("gpu_indices", ctypes.c_int32 * kTp8MaxGpus),
        ("weight_bytes", ctypes.c_int64 * kTp8MaxGpus),
        ("free_bytes", ctypes.c_int64 * kTp8MaxGpus),
        ("total_bytes", ctypes.c_int64 * kTp8MaxGpus),
    ]


def _parse_layer_idx_from_prefix(weight_prefix: str) -> int | None:
    """重みプレフィックス (`...layers.<L>...`) から 0 始まり層番号を抽出する (未該当時は None)。"""
    marker = ".layers."
    pos = weight_prefix.find(marker)
    if pos < 0:
        return None
    rest = weight_prefix[pos + len(marker) :]
    dot = rest.find(".")
    tok = rest[:dot] if dot >= 0 else rest
    if tok.isdigit():
        return int(tok)
    return None


def validate_tp8_spine_quant_profile(profile: str) -> str:
    """Wave V7-A / V7.0.1 TP8 Spine 量子化プロファイルを検証・正規化する。"""
    norm = str(profile or "none").strip().lower()
    if norm not in kTp8ValidSpineQuantProfiles:
        raise ValueError(
            f"Unsupported TP8 spine_quant_profile={profile!r}; expected one of {kTp8ValidSpineQuantProfiles}"
        )
    return norm


def resolve_tp8_weight_target_kind(
    *,
    role: str,
    weight_prefix: str,
    src_dtype: str,
    shard_mode: int,
    full_in_dim: int,
    n_gpus: int,
    profile: str = "none",
) -> int:
    """TP8 重み 1 本の登録ターゲット形式を精度保護ポリシーとアライメント条件から厳密決定する。

    保護契約:
      - `kv_b_proj` (`role == "kvb"` / `kTp8ShardKvbHeads`): 全プロファイルで常に原 BF16 保護。
      - MoE ルータ `gate` (`role == "moe_gate"` / `.block_sparse_moe.gate`): 全プロファイル
        で常に原形式保護 (70 MiB/GPU と極小ながらエキスパート選択精度に直結)。
      - `"none"`: 全テンソル原形式 (`MXFP8` / `BF16` / `F32`)。
      - `"option_a"`: 非 `kv_b_proj` の全 BF16 -> `INT8-g128`、MXFP8 は原形式。
      - `"balanced"`: `pipeline_3gpu` の `"balanced"` 保護契約と完全一致 — 境界層 `L0`/`L92`、
        `kv_b_proj`、`indexer`、ルータ `gate`、DSA `q_a_proj`/`kv_a_proj*`、`o_proj`、`routed_up`
        をすべて原形式 (`BF16`/`MXFP8`) 保護し、残余の中間層 BF16 を `INT8-g128`、MXFP8 を `NVFP4-b16` 化。
      - `"calibrated_v8_dsa_int8"`: V7.0.1 活性監査契約 — `L0`/`L92` と KDA `o_proj` と `kv_b`/`gate`/`indexer`
        を原形式保護し、23 DSA 層 `o_proj`/`q_a`/`kv_a` 等を INT8-g128、残余 L1..91 MXFP8 を NVFP4-b16。
      - `"calibrated_v8"`: V7.0.1 活性監査契約 — `L0`/`L92`・`kv_b`・`gate`・`indexer` を原形式保護し、
        L1..91 の 23 DSA (`INT8-g128`) と 68 KDA `o_proj` 含む L1..91 MXFP8 (`NVFP4-b16`) を圧縮。
      - `"maxspeed"`: 非 `kv_b_proj` / 非 `indexer` の BF16 -> `INT8-g128`、ルータ `gate` と `indexer` を除く
        全 MXFP8 (`L0`/`L92`/`o_proj`/`routed_up` 含む) -> `NVFP4-b16`。
    """
    prof = validate_tp8_spine_quant_profile(profile)
    sh_in = (int(full_in_dim) // int(n_gpus)) if int(shard_mode) == kTp8ShardCol else int(full_in_dim)
    layer_idx = _parse_layer_idx_from_prefix(weight_prefix)
    is_boundary_layer = (layer_idx is not None) and (layer_idx <= 0 or layer_idx >= (kTp8NumLayersTotal - 1))
    is_kvb = (role == "kvb") or (int(shard_mode) == kTp8ShardKvbHeads) or (".kv_b_proj" in weight_prefix)
    is_router_gate = (
        (role == "moe_gate")
        or weight_prefix.endswith(".block_sparse_moe.gate")
        or (".block_sparse_moe.gate." in weight_prefix)
    )
    is_indexer = (
        (role in ("wqb", "wk", "wp"))
        or (int(shard_mode) == kTp8ShardGpu0Only)
        or (".indexer." in weight_prefix)
    )
    is_balanced_attn_proj = (
        role in ("qa", "kva", "o")
        or weight_prefix.endswith(".q_a_proj")
        or ".kv_a_proj" in weight_prefix
        or weight_prefix.endswith(".o_proj")
    )
    is_calibrated_v8 = prof in ("calibrated_v8", "calibrated_v8_dsa_int8")

    if src_dtype == "F8_E4M3":
        if prof in ("none", "option_a") or is_router_gate or is_indexer or is_kvb:
            return kTp8WeightKindMxfp8
        if (is_calibrated_v8 or prof == "balanced") and is_boundary_layer:
            return kTp8WeightKindMxfp8
        if prof == "calibrated_v8_dsa_int8" and (
            layer_idx is not None
            and (layer_idx not in kDsaLayers0Indexed)
            and (role == "o" or weight_prefix.endswith(".o_proj"))
        ):
            return kTp8WeightKindMxfp8
        if prof == "balanced" and (
            is_balanced_attn_proj
            or role == "routed_up"
            or weight_prefix.endswith(".routed_expert_up_proj")
        ):
            return kTp8WeightKindMxfp8
        if sh_in >= kMxfp8GroupSize and (sh_in % kMxfp8GroupSize) == 0:
            return kTp8WeightKindNvfp4B16FromMxfp8
        return kTp8WeightKindMxfp8

    if src_dtype == "BF16":
        if prof == "none" or is_kvb or is_router_gate:
            return kTp8WeightKindBf16
        if (is_calibrated_v8 or prof == "balanced") and is_boundary_layer:
            return kTp8WeightKindBf16
        if prof == "balanced" and is_balanced_attn_proj:
            return kTp8WeightKindBf16
        if prof in ("balanced", "maxspeed", "calibrated_v8", "calibrated_v8_dsa_int8") and is_indexer:
            return kTp8WeightKindBf16
        if sh_in >= kTp8Int8GroupSize and (sh_in % kTp8Int8GroupSize) == 0:
            return kTp8WeightKindInt8G128FromBf16
        return kTp8WeightKindBf16

    if src_dtype in ("F32", "F16"):
        return kTp8WeightKindF32

    raise ValueError(f"Unsupported weight dtype={src_dtype!r} for {weight_prefix} in TP8 loader")


def validate_tp8_gpu_indices(gpu_indices: list[int]) -> list[int]:
    """TP8 用 GPU インデックス配列を検証して正規化する (`kTp8AllowedGpuCounts = (1, 2, 4, 8)`・重複禁止)。"""
    cleaned = [int(x) for x in gpu_indices]
    n = len(cleaned)
    if n not in kTp8AllowedGpuCounts:
        raise ValueError(
            f"TP8 requires n_gpus in {kTp8AllowedGpuCounts} "
            f"(divides 96 heads, 896 experts, 3584 latent, and 896 uint4 AllReduce; "
            f"e.g. --spine-gpu-indices 0,1,2,3,5,6,7,8), got {n}: {cleaned}"
        )
    if len(set(cleaned)) != n:
        raise ValueError(f"Duplicate GPU indices in TP8 spine_gpu_indices: {cleaned}")
    return cleaned


def resolve_tp8_indexer_layers(layers: list[int]) -> set[int]:
    """利用可能な DSA 層のうち、Multi-DSA Top-K 集約 (末尾最大 4 層、全 93 層時は L83/L87/L91/L92) を返す。"""
    dsa_sorted = sorted(int(il) for il in layers if int(il) in kDsaLayers0Indexed)
    return set(dsa_sorted[-kTp8TopPageAggLayers:])


def build_tp8_layer_weight_specs(
    layer_idx: int,
    enable_indexer: bool = False,
) -> list[tuple[str, str, int]]:
    """層 `layer_idx` (0..92) で登録する全線形重みの `(役割名, safetensors プレフィックス, shard_mode)` 一覧を返す。

    不変条件:
      - プレフィックスは Kimi-K3.1-Pro `layer_XX_spine.safetensors` の実テンソルキーと 100% 一致する。
      - `enable_indexer=False` の DSA 層 (L03..L79 の 20 層) は未使用 Indexer 3 行列を省略して VRAM を節約する。
    """
    il = int(layer_idx)
    if il < 0 or il >= kTp8NumLayersTotal:
        raise ValueError(f"layer_idx out of range [0, {kTp8NumLayersTotal - 1}]: {il}")
    p_l = f"language_model.model.layers.{il}"
    p_a = f"{p_l}.self_attn"
    specs: list[tuple[str, str, int]] = []

    if il in kDsaLayers0Indexed:
        specs.extend([
            ("qa", f"{p_a}.q_a_proj", kTp8ShardReplicated),
            ("qb", f"{p_a}.q_b_proj", kTp8ShardRow),
            ("kva", f"{p_a}.kv_a_proj_with_mqa", kTp8ShardReplicated),
            ("kvb", f"{p_a}.kv_b_proj", kTp8ShardKvbHeads),
            ("g", f"{p_a}.g_proj", kTp8ShardRow),
            ("o", f"{p_a}.o_proj", kTp8ShardCol),
        ])
        if enable_indexer:
            specs.extend([
                ("wqb", f"{p_a}.indexer.wq_b", kTp8ShardGpu0Only),
                ("wk", f"{p_a}.indexer.wk", kTp8ShardGpu0Only),
                ("wp", f"{p_a}.indexer.weights_proj", kTp8ShardGpu0Only),
            ])
    else:
        specs.extend([
            ("fa", f"{p_a}.f_a_proj", kTp8ShardReplicated),
            ("q", f"{p_a}.q_proj", kTp8ShardRow),
            ("k", f"{p_a}.k_proj", kTp8ShardRow),
            ("v", f"{p_a}.v_proj", kTp8ShardRow),
            ("fb", f"{p_a}.f_b_proj", kTp8ShardRow),
            ("b", f"{p_a}.b_proj", kTp8ShardRow),
            ("g", f"{p_a}.g_proj", kTp8ShardRow),
            ("o", f"{p_a}.o_proj", kTp8ShardCol),
        ])

    if il == 0:
        specs.extend([
            ("mlp_gate", f"{p_l}.mlp.gate_proj", kTp8ShardRow),
            ("mlp_up", f"{p_l}.mlp.up_proj", kTp8ShardRow),
            ("mlp_down", f"{p_l}.mlp.down_proj", kTp8ShardCol),
        ])
    else:
        p_m = f"{p_l}.block_sparse_moe"
        specs.extend([
            ("moe_gate", f"{p_m}.gate", kTp8ShardRow),
            ("routed_down", f"{p_m}.routed_expert_down_proj", kTp8ShardRow),
            ("routed_up", f"{p_m}.routed_expert_up_proj", kTp8ShardCol),
            ("shared_gate", f"{p_m}.shared_experts.gate_proj", kTp8ShardRow),
            ("shared_up", f"{p_m}.shared_experts.up_proj", kTp8ShardRow),
            ("shared_down", f"{p_m}.shared_experts.down_proj", kTp8ShardCol),
        ])
    return specs


def _as_flat_f32(arr: np.ndarray, expected_size: int, label: str) -> np.ndarray:
    """小規模 FP32 ベクトルを連続 1D 配列へ正規化し要素数を厳密検査する。"""
    flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    if int(flat.size) != int(expected_size):
        raise ValueError(f"Expected {expected_size} floats for {label}, got shape={arr.shape} (size={flat.size})")
    return flat


def _f32_ptr(arr: np.ndarray) -> Any:
    """循環参照を避けつつ C 関数へ渡す `const float*` を生成する (呼出側は `arr` を同期完了まで保持すること)。"""
    return ctypes.cast(int(arr.ctypes.data), _C_F32_P)


class Tp8SpineBridge:
    """`libkimi_v7_v100_spine_tp8.so` への所有権付き ctypes ブリッジ。

    責務:
      - 1/2/4/8 基の明示指定 GPU (8xV100 フルメッシュ 56/56 P2P 含む) の TP8 ハンドルを生成・解放する。
      - 93 層 Spine 重み・小規模 norm/conv/dt_bias/A_log・出力ヘッド norm を一括登録する。
      - `begin_step -> (kda/dsa) -> (dense_mlp / moe_pre + moe_post) -> finalize_hidden` を
        層間ホスト同期ゼロで実行し、`FastSpineBridge` 互換のキャッシュ／ロールバック／DSpark エクスポート API を提供する。
    """

    def __init__(
        self,
        lib_path: Path = kDefaultSpineTp8LibPath,
        gpu_indices: list[int] | None = None,
        max_ctx_len: int = 4096,
        min_free_mib: int = kTp8DefaultMinFreeMib,
        spine_quant_profile: str = "none",
        _lib_override: Any = None,
    ) -> None:
        self.lib_path = Path(lib_path)
        self.gpu_indices = validate_tp8_gpu_indices(gpu_indices if gpu_indices is not None else [0])
        self.n_gpus = len(self.gpu_indices)
        self.gpu_idx = self.gpu_indices[0]
        self.max_ctx_len = int(max_ctx_len)
        self.min_free_mib = int(min_free_mib) if int(min_free_mib) > 0 else kTp8DefaultMinFreeMib
        self.spine_quant_profile = validate_tp8_spine_quant_profile(spine_quant_profile)

        self.lib = _lib_override if _lib_override is not None else ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()

        gpu_arr = (ctypes.c_int32 * self.n_gpus)(*self.gpu_indices)
        self.handle = self.lib.kimi_tp8_create(
            gpu_arr,
            ctypes.c_int32(self.n_gpus),
            ctypes.c_int32(self.max_ctx_len),
            ctypes.c_int32(self.min_free_mib),
        )
        if not self.handle:
            raise RuntimeError(
                f"kimi_tp8_create failed for gpu_indices={self.gpu_indices} "
                f"(max_ctx_len={self.max_ctx_len}, min_free_mib={self.min_free_mib}). "
                f"Check 56/56 full-mesh P2P support and per-GPU VRAM headroom."
            )

        self._registered_layers: set[int] = set()
        self._indexer_layers: set[int] = set()
        self._output_norms_registered: bool = False
        self._weight_counts: dict[str, int] = {"mxfp8": 0, "nvfp4": 0, "bf16": 0, "int8": 0, "f32": 0}
        self._last_step_n_tok: int = 0
        self.load_summary: dict[str, Any] = {}

    def _bind_signatures(self) -> None:
        """`kimi_v7_v100_spine_tp8.h` の公開 C ABI 全関数へ厳密な `argtypes` / `restype` を設定する。"""
        lib = self.lib
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32

        # ライフサイクル・情報取得
        lib.kimi_tp8_create.argtypes = [_C_I32_P, c_i32, c_i32, c_i32]
        lib.kimi_tp8_create.restype = c_vp
        lib.kimi_tp8_destroy.argtypes = [c_vp]
        lib.kimi_tp8_destroy.restype = None
        lib.kimi_tp8_get_n_gpus.argtypes = [c_vp]
        lib.kimi_tp8_get_n_gpus.restype = c_i32
        lib.kimi_tp8_get_vram_stats.argtypes = [c_vp, ctypes.POINTER(KimiTp8VramStats)]
        lib.kimi_tp8_get_vram_stats.restype = c_i32
        lib.kimi_tp8_sync_all.argtypes = [c_vp]
        lib.kimi_tp8_sync_all.restype = c_i32

        # 重み・層パラメータ登録
        lib.kimi_tp8_register_weight.argtypes = [c_vp, ctypes.POINTER(KimiTp8WeightDesc)]
        lib.kimi_tp8_register_weight.restype = c_i32
        lib.kimi_tp8_register_kda_layer.argtypes = [c_vp, ctypes.POINTER(KimiTp8KdaLayerDesc)]
        lib.kimi_tp8_register_kda_layer.restype = c_i32
        lib.kimi_tp8_register_dsa_layer.argtypes = [c_vp, ctypes.POINTER(KimiTp8DsaLayerDesc)]
        lib.kimi_tp8_register_dsa_layer.restype = c_i32
        lib.kimi_tp8_register_dense_mlp_layer.argtypes = [c_vp, ctypes.POINTER(KimiTp8DenseMlpDesc)]
        lib.kimi_tp8_register_dense_mlp_layer.restype = c_i32
        lib.kimi_tp8_register_moe_spine_layer.argtypes = [c_vp, ctypes.POINTER(KimiTp8MoeSpineLayerDesc)]
        lib.kimi_tp8_register_moe_spine_layer.restype = c_i32
        lib.kimi_tp8_register_output_head_norms.argtypes = [c_vp, _C_F32_P, _C_F32_P, _C_F32_P]
        lib.kimi_tp8_register_output_head_norms.restype = c_i32

        # GPU 常駐 93 層ステップ実行
        lib.kimi_tp8_begin_step.argtypes = [c_vp, _C_F32_P, c_i32, c_i32]
        lib.kimi_tp8_begin_step.restype = c_i32
        lib.kimi_tp8_record_aux_hidden_slot.argtypes = [c_vp, c_i32]
        lib.kimi_tp8_record_aux_hidden_slot.restype = c_i32
        lib.kimi_tp8_kda_layer_step.argtypes = [c_vp, c_i32, c_i32]
        lib.kimi_tp8_kda_layer_step.restype = c_i32
        lib.kimi_tp8_kda_layer_tree_step.argtypes = [c_vp, c_i32, ctypes.POINTER(KisnTreeVerifyPlan)]
        lib.kimi_tp8_kda_layer_tree_step.restype = c_i32
        lib.kimi_tp8_dsa_layer_step.argtypes = [c_vp, c_i32, c_i32, c_i32]
        lib.kimi_tp8_dsa_layer_step.restype = c_i32
        lib.kimi_tp8_dsa_layer_tree_step.argtypes = [c_vp, c_i32, ctypes.POINTER(KisnTreeVerifyPlan), c_i32]
        lib.kimi_tp8_dsa_layer_tree_step.restype = c_i32
        lib.kimi_tp8_dense_mlp_step.argtypes = [c_vp, c_i32]
        lib.kimi_tp8_dense_mlp_step.restype = c_i32
        lib.kimi_tp8_moe_pre_step.argtypes = [c_vp, c_i32, _C_F32_P, _C_F32_P, c_i32]
        lib.kimi_tp8_moe_pre_step.restype = c_i32
        lib.kimi_tp8_moe_post_step.argtypes = [c_vp, c_i32, _C_F32_P, c_i32]
        lib.kimi_tp8_moe_post_step.restype = c_i32
        lib.kimi_tp8_finalize_hidden.argtypes = [c_vp, _C_F32_P, c_i32]
        lib.kimi_tp8_finalize_hidden.restype = c_i32

        # 増分キャッシュ管理・ロールバック・ツリーコミット・DSpark エクスポート
        lib.kimi_tp8_reset_cache.argtypes = [c_vp]
        lib.kimi_tp8_reset_cache.restype = c_i32
        self._has_tail_probe_abi = (
            hasattr(lib, "kimi_tp8_save_tail_probe_state")
            and hasattr(lib, "kimi_tp8_restore_tail_probe_state")
            and hasattr(lib, "kimi_tp8_set_probe_readonly")
        )
        if self._has_tail_probe_abi:
            lib.kimi_tp8_save_tail_probe_state.argtypes = [c_vp]
            lib.kimi_tp8_save_tail_probe_state.restype = c_i32
            lib.kimi_tp8_restore_tail_probe_state.argtypes = [c_vp]
            lib.kimi_tp8_restore_tail_probe_state.restype = c_i32
            lib.kimi_tp8_set_probe_readonly.argtypes = [c_vp, c_i32]
            lib.kimi_tp8_set_probe_readonly.restype = c_i32
        lib.kimi_tp8_rollback.argtypes = [c_vp, c_i32, c_i32]
        lib.kimi_tp8_rollback.restype = c_i32
        lib.kimi_tp8_commit_tree_path.argtypes = [c_vp, ctypes.POINTER(KisnTreeCommitPlan), c_i32]
        lib.kimi_tp8_commit_tree_path.restype = c_i32
        lib.kimi_tp8_get_dspark_export_view.argtypes = [c_vp, ctypes.POINTER(KisnDsparkTargetExportView)]
        lib.kimi_tp8_get_dspark_export_view.restype = c_i32
        lib.kimi_tp8_copy_aux_hidden_host.argtypes = [c_vp, c_i32, _C_F32_P]
        lib.kimi_tp8_copy_aux_hidden_host.restype = c_i32

        # 診断用リードバック
        lib.kimi_tp8_read_h_host.argtypes = [c_vp, c_i32, _C_F32_P]
        lib.kimi_tp8_read_h_host.restype = c_i32
        if hasattr(lib, "kimi_tp8_read_prefix_sum_host"):
            lib.kimi_tp8_read_prefix_sum_host.argtypes = [c_vp, c_i32, _C_F32_P]
            lib.kimi_tp8_read_prefix_sum_host.restype = c_i32
        if hasattr(lib, "kimi_tp8_allreduce_bench_us"):
            lib.kimi_tp8_allreduce_bench_us.argtypes = [c_vp, c_i32, c_i32, c_i32, _C_F64_P]
            lib.kimi_tp8_allreduce_bench_us.restype = c_i32
        if hasattr(lib, "kimi_tp8_set_allreduce_mode"):
            lib.kimi_tp8_set_allreduce_mode.argtypes = [c_vp, c_i32]
            lib.kimi_tp8_set_allreduce_mode.restype = c_i32
        if hasattr(lib, "kimi_tp8_get_allreduce_mode"):
            lib.kimi_tp8_get_allreduce_mode.argtypes = [c_vp]
            lib.kimi_tp8_get_allreduce_mode.restype = c_i32

    def close(self) -> None:
        if self.handle:
            self.lib.kimi_tp8_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "Tp8SpineBridge":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ---- テレメトリ・同期 ----
    def get_vram_stats(self) -> dict[str, Any]:
        """全 TP GPU の重み占有量・残余空き VRAM・P2P 有効ペア数を返す。"""
        st = KimiTp8VramStats()
        rc = int(self.lib.kimi_tp8_get_vram_stats(self.handle, ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_get_vram_stats failed rc={rc}")
        n = int(st.n_gpus)
        per_gpu: list[dict[str, Any]] = []
        for g in range(n):
            per_gpu.append({
                "rank": g,
                "gpu_idx": int(st.gpu_indices[g]),
                "weight_bytes": int(st.weight_bytes[g]),
                "weight_gib": round(int(st.weight_bytes[g]) / kBytesPerGib, 3),
                "free_bytes": int(st.free_bytes[g]),
                "free_vram_gib": round(int(st.free_bytes[g]) / kBytesPerGib, 3),
                "total_bytes": int(st.total_bytes[g]),
                "total_vram_gib": round(int(st.total_bytes[g]) / kBytesPerGib, 3),
            })
        return {
            "n_gpus": n,
            "p2p_pairs_enabled": int(st.p2p_pairs_enabled),
            "total_weight_gib": round(sum(x["weight_bytes"] for x in per_gpu) / kBytesPerGib, 3),
            "per_gpu": per_gpu,
        }

    def get_device_info(self) -> dict[str, Any]:
        """`FastSpineBridge.get_device_info()` 互換のサマリ辞書を返す (rank 0 基準 + TP 全体情報)。"""
        vs = self.get_vram_stats()
        g0 = vs["per_gpu"][0] if vs["per_gpu"] else {"free_bytes": 0, "total_bytes": 0}
        return {
            "sm": f"tp{self.n_gpus}",
            "free_mib": round(g0["free_bytes"] / kBytesPerMib, 1),
            "total_mib": round(g0["total_bytes"] / kBytesPerMib, 1),
            "p2p_pairs_enabled": vs["p2p_pairs_enabled"],
            "gpu_indices": list(self.gpu_indices),
        }

    def sync_all(self) -> None:
        rc = int(self.lib.kimi_tp8_sync_all(self.handle))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_sync_all failed rc={rc}")

    # ---- 重み・93 層一括ロード ----
    def register_weight_from_reader(
        self,
        reader: SafetensorsShardReader,
        weight_prefix: str,
        shard_mode: int,
        *,
        role: str = "",
        spine_quant_profile: str | None = None,
    ) -> int:
        """safetensors から重み 1 本 (MXFP8/NVFP4-b16 / BF16/INT8-g128 / F32-F16) を指定 `shard_mode` で TP 登録する。

        重要不変条件:
          - mmap 参照 (`reader._mm`) へ循環参照を残さないため `int(arr.ctypes.data)` のみを C 構造体へ渡し、
            同期転送完了直後にローカル NumPy ビューを破棄してから返却する。
          - `spine_quant_profile == "none"` (既定) では既存 MXFP8/BF16/F32 原形式と 100% 同一。
        """
        eff_profile = validate_tp8_spine_quant_profile(
            self.spine_quant_profile if spine_quant_profile is None else spine_quant_profile
        )
        w_key = f"{weight_prefix}.weight"
        s_key = f"{weight_prefix}.weight_scale"
        meta = reader.header.get(w_key)
        if meta is None:
            raise KeyError(f"Missing weight tensor {w_key!r} in {reader.path}")
        dtype_str = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        beg, end = meta["data_offsets"]

        desc = KimiTp8WeightDesc()
        desc.shard_mode = int(shard_mode)

        if dtype_str == "F8_E4M3" and s_key in reader.header:
            if len(shape) != 2:
                raise ValueError(f"Expected 2D MXFP8 weight for {w_key}, got shape={shape}")
            out_dim, in_dim = shape[0], shape[1]
            if (in_dim % kMxfp8GroupSize) != 0:
                raise ValueError(f"MXFP8 in_dim={in_dim} not divisible by {kMxfp8GroupSize} for {w_key}")
            target_kind = resolve_tp8_weight_target_kind(
                role=role,
                weight_prefix=weight_prefix,
                src_dtype="F8_E4M3",
                shard_mode=shard_mode,
                full_in_dim=in_dim,
                n_gpus=self.n_gpus,
                profile=eff_profile,
            )
            w_u8 = np.ascontiguousarray(reader.read_raw_u8(w_key), dtype=np.uint8)
            s_u8 = np.ascontiguousarray(reader.read_raw_u8(s_key), dtype=np.uint8)
            try:
                desc.kind = target_kind
                desc.full_out_dim = out_dim
                desc.full_in_dim = in_dim
                desc.w_host = int(w_u8.ctypes.data)
                desc.s_host = int(s_u8.ctypes.data)
                wid = int(self.lib.kimi_tp8_register_weight(self.handle, ctypes.byref(desc)))
            finally:
                del w_u8, s_u8
            if wid < 0:
                kind_lbl = "NVFP4-b16" if target_kind == kTp8WeightKindNvfp4B16FromMxfp8 else "MXFP8"
                raise RuntimeError(
                    f"kimi_tp8_register_weight({kind_lbl}) failed rc={wid} for {w_key} "
                    f"shape={shape} shard_mode={shard_mode}"
                )
            if target_kind == kTp8WeightKindNvfp4B16FromMxfp8:
                self._weight_counts["nvfp4"] += 1
            else:
                self._weight_counts["mxfp8"] += 1
            return wid

        if dtype_str == "BF16":
            if len(shape) == 2:
                out_dim, in_dim = shape[0], shape[1]
            elif len(shape) == 3:
                # DSA kv_b_proj.weight は safetensors 上で [96, 256, 512] 3D の場合があるため [24576, 512] へ平坦化
                out_dim, in_dim = shape[0] * shape[1], shape[2]
            else:
                raise ValueError(f"Expected 2D/3D BF16 weight for {w_key}, got shape={shape}")
            target_kind = resolve_tp8_weight_target_kind(
                role=role,
                weight_prefix=weight_prefix,
                src_dtype="BF16",
                shard_mode=shard_mode,
                full_in_dim=in_dim,
                n_gpus=self.n_gpus,
                profile=eff_profile,
            )
            raw_u16 = np.frombuffer(
                reader._mm, dtype=np.uint16, count=(end - beg) // 2, offset=reader.data_base + beg
            )
            w_u16 = np.ascontiguousarray(raw_u16, dtype=np.uint16)
            try:
                desc.kind = target_kind
                desc.full_out_dim = out_dim
                desc.full_in_dim = in_dim
                desc.w_host = int(w_u16.ctypes.data)
                desc.s_host = None
                wid = int(self.lib.kimi_tp8_register_weight(self.handle, ctypes.byref(desc)))
            finally:
                del w_u16, raw_u16
            if wid < 0:
                kind_lbl = "INT8-g128" if target_kind == kTp8WeightKindInt8G128FromBf16 else "BF16"
                raise RuntimeError(
                    f"kimi_tp8_register_weight({kind_lbl}) failed rc={wid} for {w_key} "
                    f"shape={shape} shard_mode={shard_mode}"
                )
            if target_kind == kTp8WeightKindInt8G128FromBf16:
                self._weight_counts["int8"] += 1
            else:
                self._weight_counts["bf16"] += 1
            return wid

        if dtype_str in ("F32", "F16"):
            if len(shape) != 2:
                raise ValueError(f"Expected 2D {dtype_str} weight for {w_key}, got shape={shape}")
            out_dim, in_dim = shape[0], shape[1]
            w_f32 = np.ascontiguousarray(reader.read_f32(w_key), dtype=np.float32)
            try:
                desc.kind = kTp8WeightKindF32
                desc.full_out_dim = out_dim
                desc.full_in_dim = in_dim
                desc.w_host = int(w_f32.ctypes.data)
                desc.s_host = None
                wid = int(self.lib.kimi_tp8_register_weight(self.handle, ctypes.byref(desc)))
            finally:
                del w_f32
            if wid < 0:
                raise RuntimeError(
                    f"kimi_tp8_register_weight(F32) failed rc={wid} for {w_key} "
                    f"shape={shape} shard_mode={shard_mode}"
                )
            self._weight_counts["f32"] += 1
            return wid

        raise ValueError(f"Unsupported weight dtype={dtype_str!r} for {w_key} in TP8 loader")

    def load_layer_from_reader(
        self,
        layer_idx: int,
        reader: SafetensorsShardReader,
        enable_indexer: bool = False,
        small_f32_cache: dict[str, np.ndarray] | None = None,
        spine_quant_profile: str | None = None,
    ) -> None:
        """単一層 `layer_idx` の全重み・Attention・MLP/MoE Spine パラメータを TP8 エンジンへ登録する。"""
        il = int(layer_idx)
        p_l = f"language_model.model.layers.{il}"
        p_a = f"{p_l}.self_attn"

        # 1) 全線形重みを指定 shard_mode と量子化プロファイルで TP 登録
        wids: dict[str, int] = {}
        for role, prefix, shard_mode in build_tp8_layer_weight_specs(il, enable_indexer=enable_indexer):
            wids[role] = self.register_weight_from_reader(
                reader,
                prefix,
                shard_mode,
                role=role,
                spine_quant_profile=spine_quant_profile,
            )

        # 2) Attention 層登録 (DSA or KDA)
        attn_res_norm = _as_flat_f32(
            reader.read_f32(f"{p_l}.self_attention_res_norm.weight"), kTp8HiddenDim, f"{p_l}.self_attention_res_norm"
        )
        attn_res_proj = _as_flat_f32(
            reader.read_f32(f"{p_l}.self_attention_res_proj.weight"), kTp8HiddenDim, f"{p_l}.self_attention_res_proj"
        )
        input_norm = _as_flat_f32(
            reader.read_f32(f"{p_l}.input_layernorm.weight"), kTp8HiddenDim, f"{p_l}.input_layernorm"
        )

        if il in kDsaLayers0Indexed:
            qa_norm = _as_flat_f32(
                reader.read_f32(f"{p_a}.q_a_layernorm.weight"), kTp8MlaQLoraRank, f"{p_a}.q_a_layernorm"
            )
            kva_norm = _as_flat_f32(
                reader.read_f32(f"{p_a}.kv_a_layernorm.weight"), kTp8MlaKvLoraRank, f"{p_a}.kv_a_layernorm"
            )
            ik_norm_w: np.ndarray | None = None
            ik_norm_b: np.ndarray | None = None
            if enable_indexer:
                ik_norm_w = _as_flat_f32(
                    reader.read_f32(f"{p_a}.indexer.k_norm.weight"), kTp8IdxHeadDim, f"{p_a}.indexer.k_norm.weight"
                )
                ik_norm_b = _as_flat_f32(
                    reader.read_f32(f"{p_a}.indexer.k_norm.bias"), kTp8IdxHeadDim, f"{p_a}.indexer.k_norm.bias"
                )
            dsa_desc = KimiTp8DsaLayerDesc(
                layer_idx=il,
                qa_wid=wids["qa"],
                qb_wid=wids["qb"],
                kva_wid=wids["kva"],
                kvb_wid=wids["kvb"],
                g_wid=wids["g"],
                o_wid=wids["o"],
                enable_indexer=1 if enable_indexer else 0,
                wqb_wid=wids.get("wqb", -1),
                wk_wid=wids.get("wk", -1),
                wp_wid=wids.get("wp", -1),
                res_norm_w=_f32_ptr(attn_res_norm),
                res_proj_w=_f32_ptr(attn_res_proj),
                input_norm_w=_f32_ptr(input_norm),
                qa_norm_w=_f32_ptr(qa_norm),
                kva_norm_w=_f32_ptr(kva_norm),
                ik_norm_w=_f32_ptr(ik_norm_w) if ik_norm_w is not None else ctypes.cast(0, _C_F32_P),
                ik_norm_b=_f32_ptr(ik_norm_b) if ik_norm_b is not None else ctypes.cast(0, _C_F32_P),
            )
            rc = int(self.lib.kimi_tp8_register_dsa_layer(self.handle, ctypes.byref(dsa_desc)))
            if rc != 0:
                raise RuntimeError(f"kimi_tp8_register_dsa_layer failed rc={rc} at layer {il}")
            if enable_indexer:
                self._indexer_layers.add(il)
        else:
            conv_elems = kTp8KdaInnerDim * kTp8KdaConvKernel
            q_conv = _as_flat_f32(reader.read_f32(f"{p_a}.q_conv1d.weight"), conv_elems, f"{p_a}.q_conv1d.weight")
            k_conv = _as_flat_f32(reader.read_f32(f"{p_a}.k_conv1d.weight"), conv_elems, f"{p_a}.k_conv1d.weight")
            v_conv = _as_flat_f32(reader.read_f32(f"{p_a}.v_conv1d.weight"), conv_elems, f"{p_a}.v_conv1d.weight")
            o_norm = _as_flat_f32(reader.read_f32(f"{p_a}.o_norm.weight"), kTp8KdaHeadDim, f"{p_a}.o_norm.weight")
            dt_bias = _as_flat_f32(reader.read_f32(f"{p_a}.dt_bias"), kTp8KdaInnerDim, f"{p_a}.dt_bias")
            a_log_raw = np.ascontiguousarray(reader.read_f32(f"{p_a}.A_log").reshape(-1), dtype=np.float32)
            if int(a_log_raw.size) < kTp8NumHeads:
                raise ValueError(f"Expected >= {kTp8NumHeads} floats for {p_a}.A_log, got {a_log_raw.size}")
            a_log = np.ascontiguousarray(a_log_raw[:kTp8NumHeads], dtype=np.float32)
            kda_desc = KimiTp8KdaLayerDesc(
                layer_idx=il,
                fa_wid=wids["fa"],
                q_wid=wids["q"],
                k_wid=wids["k"],
                v_wid=wids["v"],
                fb_wid=wids["fb"],
                b_wid=wids["b"],
                g_wid=wids["g"],
                o_wid=wids["o"],
                gate_lower_bound=ctypes.c_float(float(kKdaGateLowerBound)),
                res_norm_w=_f32_ptr(attn_res_norm),
                res_proj_w=_f32_ptr(attn_res_proj),
                input_norm_w=_f32_ptr(input_norm),
                q_conv_w=_f32_ptr(q_conv),
                k_conv_w=_f32_ptr(k_conv),
                v_conv_w=_f32_ptr(v_conv),
                o_norm_w=_f32_ptr(o_norm),
                dt_bias=_f32_ptr(dt_bias),
                a_log=_f32_ptr(a_log),
            )
            rc = int(self.lib.kimi_tp8_register_kda_layer(self.handle, ctypes.byref(kda_desc)))
            if rc != 0:
                raise RuntimeError(f"kimi_tp8_register_kda_layer failed rc={rc} at layer {il}")

        # 3) MLP / MoE Spine 登録
        mlp_res_norm = _as_flat_f32(
            reader.read_f32(f"{p_l}.mlp_res_norm.weight"), kTp8HiddenDim, f"{p_l}.mlp_res_norm"
        )
        mlp_res_proj = _as_flat_f32(
            reader.read_f32(f"{p_l}.mlp_res_proj.weight"), kTp8HiddenDim, f"{p_l}.mlp_res_proj"
        )
        post_norm = _as_flat_f32(
            reader.read_f32(f"{p_l}.post_attention_layernorm.weight"), kTp8HiddenDim, f"{p_l}.post_attention_layernorm"
        )

        if il == 0:
            dense_desc = KimiTp8DenseMlpDesc(
                layer_idx=il,
                gate_wid=wids["mlp_gate"],
                up_wid=wids["mlp_up"],
                down_wid=wids["mlp_down"],
                res_norm_w=_f32_ptr(mlp_res_norm),
                res_proj_w=_f32_ptr(mlp_res_proj),
                post_norm_w=_f32_ptr(post_norm),
            )
            rc = int(self.lib.kimi_tp8_register_dense_mlp_layer(self.handle, ctypes.byref(dense_desc)))
            if rc != 0:
                raise RuntimeError(f"kimi_tp8_register_dense_mlp_layer failed rc={rc} at layer {il}")
        else:
            p_m = f"{p_l}.block_sparse_moe"
            routed_norm = _as_flat_f32(
                reader.read_f32(f"{p_m}.routed_expert_norm.weight"), kLatentDim, f"{p_m}.routed_expert_norm"
            )
            moe_desc = KimiTp8MoeSpineLayerDesc(
                layer_idx=il,
                gate_wid=wids["moe_gate"],
                routed_down_wid=wids["routed_down"],
                routed_up_wid=wids["routed_up"],
                shared_gate_wid=wids["shared_gate"],
                shared_up_wid=wids["shared_up"],
                shared_down_wid=wids["shared_down"],
                res_norm_w=_f32_ptr(mlp_res_norm),
                res_proj_w=_f32_ptr(mlp_res_proj),
                post_norm_w=_f32_ptr(post_norm),
                routed_norm_w=_f32_ptr(routed_norm),
            )
            rc = int(self.lib.kimi_tp8_register_moe_spine_layer(self.handle, ctypes.byref(moe_desc)))
            if rc != 0:
                raise RuntimeError(f"kimi_tp8_register_moe_spine_layer failed rc={rc} at layer {il}")
            # Python 側 Nozo ルータが参照する `e_score_correction_bias` ([896] = 3.5 KiB) のみ退避
            bias_key = f"{p_m}.gate.e_score_correction_bias"
            if small_f32_cache is not None:
                small_f32_cache[bias_key] = np.ascontiguousarray(reader.read_f32(bias_key).reshape(-1), dtype=np.float32)

        self._registered_layers.add(il)

    def register_output_head_norms(self, global_reader: SafetensorsShardReader) -> None:
        """グローバル出力ヘッド (`output_attn_res_norm`, `output_attn_res_proj`, `norm`) を GPU 0 へ登録する。"""
        out_res_norm = _as_flat_f32(
            global_reader.read_f32("language_model.model.output_attn_res_norm.weight"),
            kTp8HiddenDim,
            "output_attn_res_norm.weight",
        )
        out_res_proj = _as_flat_f32(
            global_reader.read_f32("language_model.model.output_attn_res_proj.weight"),
            kTp8HiddenDim,
            "output_attn_res_proj.weight",
        )
        final_norm = _as_flat_f32(
            global_reader.read_f32("language_model.model.norm.weight"),
            kTp8HiddenDim,
            "model.norm.weight",
        )
        rc = int(
            self.lib.kimi_tp8_register_output_head_norms(
                self.handle,
                _f32_ptr(out_res_norm),
                _f32_ptr(out_res_proj),
                _f32_ptr(final_norm),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_register_output_head_norms failed rc={rc}")
        self._output_norms_registered = True

    def load_all_spine_layers(
        self,
        spine_dir: Path,
        global_reader: SafetensorsShardReader,
        small_f32_cache: dict[str, np.ndarray],
        layers: list[int] | None = None,
        spine_quant_profile: str | None = None,
    ) -> dict[str, Any]:
        """利用可能な全 Spine 層 (`layer_XX_spine.safetensors`) を TP8 へ一括ロードし、全 mmap を即座に解放する。"""
        eff_profile = validate_tp8_spine_quant_profile(
            self.spine_quant_profile if spine_quant_profile is None else spine_quant_profile
        )
        self.spine_quant_profile = eff_profile
        t0 = time.monotonic()
        cand_layers = list(range(kTp8NumLayersTotal)) if layers is None else [int(x) for x in layers]
        avail_layers = [il for il in cand_layers if (spine_dir / f"layer_{il:02d}_spine.safetensors").exists()]
        indexer_layers = resolve_tp8_indexer_layers(avail_layers)

        for il in avail_layers:
            sp_path = spine_dir / f"layer_{il:02d}_spine.safetensors"
            reader = SafetensorsShardReader(sp_path)
            try:
                self.load_layer_from_reader(
                    il,
                    reader,
                    enable_indexer=(il in indexer_layers),
                    small_f32_cache=small_f32_cache,
                    spine_quant_profile=eff_profile,
                )
            finally:
                # 常駐登録完了直後に mmap を閉じ、Linux では POSIX_FADV_DONTNEED で生 Spine 68 GiB の PageCache も即時解放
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

        self.register_output_head_norms(global_reader)
        elapsed_s = time.monotonic() - t0
        vstats = self.get_vram_stats()

        n_kda = sum(1 for il in avail_layers if il not in kDsaLayers0Indexed)
        n_dsa = sum(1 for il in avail_layers if il in kDsaLayers0Indexed)
        n_moe = sum(1 for il in avail_layers if il >= 1)

        for g in vstats["per_gpu"]:
            print(
                f"[SPINE-TP{self.n_gpus}] rank={g['rank']} GPU {g['gpu_idx']}: "
                f"weights={g['weight_gib']:.2f} GiB | free={g['free_vram_gib']:.2f}/{g['total_vram_gib']:.2f} GiB",
                flush=True,
            )
        print(
            f"[SPINE-TP{self.n_gpus}] Loaded {len(avail_layers)}/{kTp8NumLayersTotal} layers in {elapsed_s:.1f}s "
            f"(profile={eff_profile}, P2P={vstats['p2p_pairs_enabled']}/{self.n_gpus * (self.n_gpus - 1)}, "
            f"NVFP4={self._weight_counts['nvfp4']}, INT8={self._weight_counts['int8']}, "
            f"MXFP8={self._weight_counts['mxfp8']}, BF16={self._weight_counts['bf16']}, "
            f"F32={self._weight_counts['f32']}, indexer_DSA={sorted(self._indexer_layers)}, "
            f"total_weights={vstats['total_weight_gib']:.2f} GiB, open_layer_readers=0)",
            flush=True,
        )

        summary: dict[str, Any] = {
            "mode": "tp8",
            "spine_quant_profile": eff_profile,
            "n_gpus": self.n_gpus,
            "gpu_indices": list(self.gpu_indices),
            "p2p_pairs_enabled": vstats["p2p_pairs_enabled"],
            "available_layers": len(avail_layers),
            "pinned_layers": len(self._registered_layers),
            "failed_layers": [],
            "fused_kda_layers": n_kda,
            "fused_dsa_layers": n_dsa,
            "local_dsa_kv_layers": n_dsa,
            "fused_moe_spine_layers": n_moe,
            "indexer_dsa_layers": sorted(self._indexer_layers),
            "nvfp4_matrices": self._weight_counts["nvfp4"],
            "int8_matrices": self._weight_counts["int8"],
            "mxfp8_matrices": self._weight_counts["mxfp8"],
            "bf16_matrices": self._weight_counts["bf16"],
            "f32_2d_matrices": self._weight_counts["f32"],
            "open_layer_readers": 0,
            "pin_elapsed_seconds": round(elapsed_s, 2),
            "total_weight_gib": vstats["total_weight_gib"],
            "per_gpu": vstats["per_gpu"],
        }
        self.load_summary = summary
        return summary

    # ---- GPU 常駐 93 層ステップ実行 API ----
    def begin_step(self, h_embed: np.ndarray, anchor_token_id: int) -> None:
        h_c = np.ascontiguousarray(h_embed, dtype=np.float32)
        n_tok = int(h_c.shape[0])
        if n_tok <= 0 or n_tok > kTp8MaxStepTokens:
            raise ValueError(f"TP8 begin_step n_tok={n_tok} out of range [1, {kTp8MaxStepTokens}]")
        rc = int(self.lib.kimi_tp8_begin_step(self.handle, _f32_ptr(h_c), n_tok, int(anchor_token_id)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_begin_step failed rc={rc} (n_tok={n_tok})")
        self._last_step_n_tok = n_tok

    def record_aux_hidden_slot(self, aux_slot: int) -> None:
        rc = int(self.lib.kimi_tp8_record_aux_hidden_slot(self.handle, int(aux_slot)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_record_aux_hidden_slot failed rc={rc} (slot={aux_slot})")

    def kda_layer_step(self, layer_idx: int, save_snapshot: bool = False) -> None:
        rc = int(self.lib.kimi_tp8_kda_layer_step(self.handle, int(layer_idx), 1 if save_snapshot else 0))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_kda_layer_step failed rc={rc} at layer {layer_idx}")

    def kda_layer_tree_step(self, layer_idx: int, plan: KisnTreeVerifyPlan) -> None:
        rc = int(self.lib.kimi_tp8_kda_layer_tree_step(self.handle, int(layer_idx), ctypes.byref(plan)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_kda_layer_tree_step failed rc={rc} at layer {layer_idx}")

    def dsa_layer_step(self, layer_idx: int, is_export_layer: bool, anchor_token_id: int) -> None:
        rc = int(
            self.lib.kimi_tp8_dsa_layer_step(
                self.handle,
                int(layer_idx),
                1 if is_export_layer else 0,
                int(anchor_token_id),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_dsa_layer_step failed rc={rc} at layer {layer_idx}")

    def dsa_layer_tree_step(self, layer_idx: int, plan: KisnTreeVerifyPlan, is_export_layer: bool) -> None:
        rc = int(
            self.lib.kimi_tp8_dsa_layer_tree_step(
                self.handle,
                int(layer_idx),
                ctypes.byref(plan),
                1 if is_export_layer else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_dsa_layer_tree_step failed rc={rc} at layer {layer_idx}")

    def dense_mlp_step(self, layer_idx: int = 0) -> None:
        rc = int(self.lib.kimi_tp8_dense_mlp_step(self.handle, int(layer_idx)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_dense_mlp_step failed rc={rc} at layer {layer_idx}")

    def moe_pre_step(
        self,
        layer_idx: int,
        out_r_logits: np.ndarray,
        out_x_lat: np.ndarray,
        launch_shared_async: bool = True,
    ) -> None:
        """1/N Pre-MoE (`gate` + `routed_down`) を事前確保済み連続配列へ D2H しつつ `shared_experts` を非同期投入する。"""
        if not (out_r_logits.dtype == np.float32 and out_r_logits.flags.c_contiguous):
            raise ValueError("out_r_logits must be C-contiguous float32")
        if not (out_x_lat.dtype == np.float32 and out_x_lat.flags.c_contiguous):
            raise ValueError("out_x_lat must be C-contiguous float32")
        rc = int(
            self.lib.kimi_tp8_moe_pre_step(
                self.handle,
                int(layer_idx),
                _f32_ptr(out_r_logits),
                _f32_ptr(out_x_lat),
                1 if launch_shared_async else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_moe_pre_step failed rc={rc} at layer {layer_idx}")

    def moe_post_step(
        self,
        layer_idx: int,
        y_lat: np.ndarray,
        add_cached_shared: bool = True,
    ) -> None:
        """1/N Post-MoE: 生 `y_lat` を受け取り C++ 内部で 1 回だけ `rms_norm(y_lat, routed_norm_w)` 後に
        `routed_up + d_shared_part -> AllReduce -> d_h` を実行する (Python 側での二重 RMSNorm 厳禁!)。"""
        y_c = np.ascontiguousarray(y_lat, dtype=np.float32)
        rc = int(
            self.lib.kimi_tp8_moe_post_step(
                self.handle,
                int(layer_idx),
                _f32_ptr(y_c),
                1 if add_cached_shared else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_moe_post_step failed rc={rc} at layer {layer_idx}")

    def finalize_hidden(self, out_h_normed: np.ndarray, last_token_only: bool = False) -> np.ndarray:
        """`output_attn_res -> final_norm` を GPU 0 で実行し事前確保配列 `out_h_normed` へ 1 回だけ D2H する。"""
        if not (out_h_normed.dtype == np.float32 and out_h_normed.flags.c_contiguous):
            raise ValueError("out_h_normed must be C-contiguous float32")
        rc = int(
            self.lib.kimi_tp8_finalize_hidden(
                self.handle,
                _f32_ptr(out_h_normed),
                1 if last_token_only else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_finalize_hidden failed rc={rc}")
        return out_h_normed

    def read_h_host(self, rank: int = 0, n_tok: int | None = None) -> np.ndarray:
        """診断・検証用: 指定 rank の `d_h` (`[n_tok, 7168]`) をホストへ読み出す (本番推論ループでは不使用)。"""
        rows = self._last_step_n_tok if n_tok is None else int(n_tok)
        out = np.empty((rows, kTp8HiddenDim), dtype=np.float32)
        rc = int(self.lib.kimi_tp8_read_h_host(self.handle, int(rank), _f32_ptr(out)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_read_h_host failed rc={rc} (rank={rank})")
        return out

    # ---- FastSpineBridge 互換の状態管理・ロールバック・ツリーコミット・DSpark エクスポート ----
    def get_save_tail_probe_fn_addr(self) -> int:
        """`kimi_tp8_save_tail_probe_state` のネイティブ関数アドレスを返す (未対応時は 0)。"""
        if not getattr(self, "_has_tail_probe_abi", False):
            return 0
        return int(ctypes.cast(self.lib.kimi_tp8_save_tail_probe_state, ctypes.c_void_p).value or 0)

    def save_tail_probe_state(self) -> None:
        if not getattr(self, "_has_tail_probe_abi", False):
            raise RuntimeError("libkimi_v7_v100_spine_tp8.so does not export kimi_tp8_save_tail_probe_state")
        rc = int(self.lib.kimi_tp8_save_tail_probe_state(self.handle))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_save_tail_probe_state failed rc={rc}")

    def restore_tail_probe_state(self) -> None:
        if not getattr(self, "_has_tail_probe_abi", False):
            raise RuntimeError("libkimi_v7_v100_spine_tp8.so does not export kimi_tp8_restore_tail_probe_state")
        rc = int(self.lib.kimi_tp8_restore_tail_probe_state(self.handle))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_restore_tail_probe_state failed rc={rc}")

    def set_probe_readonly(self, enabled: bool) -> None:
        if not getattr(self, "_has_tail_probe_abi", False):
            if enabled:
                raise RuntimeError("libkimi_v7_v100_spine_tp8.so does not export kimi_tp8_set_probe_readonly")
            return
        rc = int(self.lib.kimi_tp8_set_probe_readonly(self.handle, 1 if enabled else 0))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_set_probe_readonly({enabled}) failed rc={rc}")

    def reset_cache(self) -> None:
        rc = int(self.lib.kimi_tp8_reset_cache(self.handle))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_reset_cache failed rc={rc}")

    def rollback(self, target_ctx_len: int, new_anchor_token_id: int = -1) -> None:
        rc = int(self.lib.kimi_tp8_rollback(self.handle, int(target_ctx_len), int(new_anchor_token_id)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_rollback failed rc={rc} (target_ctx_len={target_ctx_len})")

    def commit_tree_path(self, winner_nodes: list[int], new_anchor_token_id: int = -1) -> None:
        cplan = build_tree_commit_plan(winner_nodes)
        rc = int(
            self.lib.kimi_tp8_commit_tree_path(
                self.handle,
                ctypes.byref(cplan),
                int(new_anchor_token_id),
            )
        )
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_commit_tree_path failed rc={rc} (winner={winner_nodes})")

    def get_dspark_export(self) -> tuple[KisnDsparkTargetExportView, list[int]]:
        """GPU 0 上の `KisnDsparkTargetExportView` を取得する (`FastSpineBridge.get_dspark_export` と同一戻り値型)。"""
        view = KisnDsparkTargetExportView()
        rc = int(self.lib.kimi_tp8_get_dspark_export_view(self.handle, ctypes.byref(view)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_get_dspark_export_view failed rc={rc}")
        return view, []

    def copy_aux_hidden_host(self, tok_index: int) -> np.ndarray:
        """GPU 0 上の `d_aux_hidden[tok_index]` を `[5, 7168]` FP32 へ読み出す。"""
        out = np.empty((kTp8DsparkAuxLayerCount, kTp8HiddenDim), dtype=np.float32)
        rc = int(self.lib.kimi_tp8_copy_aux_hidden_host(self.handle, int(tok_index), _f32_ptr(out)))
        if rc != 0:
            raise RuntimeError(f"kimi_tp8_copy_aux_hidden_host failed rc={rc} (tok_index={tok_index})")
        return out
