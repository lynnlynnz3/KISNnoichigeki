#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
LingSante-3.1-flash (560B, bailingmoe3) 68-Layer Deterministic KTR3/KTR4 Encoder & Bitmap Tool.

責務 (Responsibility):
  1. `LingSante-3.1-flash` (`LLM_ARCH_BAILINGMOE3`, 全 72 層: L00..L03 Dense + L04..L71 の 68 MoE 層,
     `E=512`, `top_k=8`, `D=4096`, `M=1280 = 5x256`, `FWHT1024 / FWHT256`) の
     KTR3 ビットマップ生成（均一初期版または `LLAMA_TRELLIS_DUMP_ROUTING_COUNTS` 実測ルーティング校正版）
     および GPU Viterbi (`L=10`) 決定論エンコードを提供する。
  2. 2 つの入力ソースに対応:
       - `--source-mode hf` (推奨): 元無劣化 HF MXFP4 safetensors (`gate/up/down_proj.weight` + `weight_scale_inv`)
         から `os.pread` で直接読み込み、`W_down` の二重量子化を回避する。
       - `--source-mode pack`: R853 8 KiB ページ整列 Exact-MXFP4 パック (`hot-04..71.bin`, 10 MiB/exp) から読み込む。
  3. `bailingmoe3` の層別 SwiGLU クランプ (`L04..L64`: 無クランプ, `L65..L71`: `10.0`) を厳密に反映する。
  4. `os.posix_fadvise(POSIX_FADV_DONTNEED)` と `.bin.tmp` 原子 rename により、Swap = 0 B 衛生と
     安全な中断再開 (`--reuse-dir` ブロック再利用対応) を保証する。
  5. `--gate1` / `--dry-run` / `--generate-bitmap` は PyTorch・GPU 不要（純 Python + NumPy）で動作する。

ここでは扱わないこと (Out of Scope):
  - `llama-server` ビルド (`scripts/build_ktr4_gb10.py` / `scripts/build_llama_ktr3.sh` の責務)。
  - 推論サーバ起動 (`scripts/run_server_ktr4_lingsante_*.sh` の責務)。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ============================================================================
# LingSante-3.1-flash (bailingmoe3) モデル・KTR3 バイナリ定数（すべて単位付き）
# ============================================================================
kModelName: str = "LingSante-3.1-flash"
kModelArch: str = "bailingmoe3"
kTotalLayers: int = 72              # L00..L71 [layers]
kFirstMoeLayer: int = 4             # L00..L03 は Dense FFN (intermediate_size=10240)
kLastMoeLayer: int = 71             # L04..L71 が MoE 68 層
kNumMoeLayers: int = 68             # [layers]
kNumExperts: int = 512              # [experts/layer]
kTopK: int = 8                      # [active experts/token]
kHiddenDim: int = 4096              # D [elements]
kExpertFfnDim: int = 1280           # M = 5 * 256 (KTR3 パディングゼロ) [neurons]
kBlockNeurons: int = 256            # KTR3 1 ブロック幅 [neurons]
kBlocksPerExpert: int = kExpertFfnDim // kBlockNeurons  # 5 [blocks/expert]
kFwhtInSize: int = 1024             # 入力側直交 FWHT ブロック幅 [elements]
kFwhtMidSize: int = 256             # 中間側直交 FWHT ブロック幅 [elements]
kSwigluClampStartLayer: int = 65    # L65..L71 のみ 10.0 クランプ、L04..L64 は無クランプ (0.0)
kSwigluClampValue: float = 10.0     # [activation units]

# KTR3 バイナリフォーマット定数 (C++ kisn_trellis_v3_runtime.cuh と厳密一致)
kKtr3FileMagic: int = 0x4B545233    # "KTR3"
kKtr3FileVersion: int = 3
kKtr3LayerHeaderBytes: int = 32768  # 32 KiB 固定層ヘッダ [bytes]
kKtr3ExpertHeaderBytes: int = 256   # 256 B 固定エキスパートヘッダ [bytes]
kKtr3MaxExperts: int = 1024         # ヘッダ配列上限 [experts]
kMaxBlocksPerExpert: int = 16       # ヘッダブロック上限 [blocks]
kKtr3PrunedOffset: int = 0xFFFFFFFF
kStripRows: int = 128               # [rows]
kVDimUnified: int = 2               # [elements]
kWarpSize: int = 32                 # [lanes]
kAlignBytes: int = 128              # [bytes]

kModePruned0Bit: int = 0
kMode1p00Bit: int = 10
kMode1p50Bit: int = 15
kMode2p00Bit: int = 20
kMode2p50Bit: int = 25
kMode3p00Bit: int = 30
kModeToKBits: dict[int, int] = {
    kModePruned0Bit: 0,
    kMode1p00Bit: 2,
    kMode1p50Bit: 3,
    kMode2p00Bit: 4,
    kMode2p50Bit: 5,
    kMode3p00Bit: 6,
}

# MXFP4 / R853 8 KiB Exact-Pack 定数（すべて単位付き）
kMxfp4BlockElems: int = 32
kMxfp4BlocksPerHidden: int = kHiddenDim // kMxfp4BlockElems  # 128 [blocks/row]
kMxfp4BlockBytes: int = 17                                   # 1 B E8M0 + 16 B FP4 nibbles [bytes]
kPackRowBytes: int = kMxfp4BlocksPerHidden * kMxfp4BlockBytes  # 2,176 [bytes]
kPackRecordBytes: int = 8192                                 # 8 KiB ページ整列レコード [bytes]
kPackExpertBytes: int = kExpertFfnDim * kPackRecordBytes     # 10,485,760 B = 10.0 MiB [bytes]
kE8m0Bias: int = 127
kShrinkagePriorTokens: float = 64.0
kLdlDampingRel: float = 0.50
kFadviseFlushEveryExperts: int = 32

kFp4E2m1LutNp: np.ndarray = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
kExp2E8m0HfLutNp: np.ndarray = np.array(
    [0.0 if s == 255 else float(2.0 ** (s - kE8m0Bias)) for s in range(256)],
    dtype=np.float32,
)
kExp2E8m0PackLutNp: np.ndarray = np.array(
    [0.0 if (s == 0 or s == 255) else float(2.0 ** (s - kE8m0Bias)) for s in range(256)],
    dtype=np.float32,
)


@dataclass(frozen=True)
class LingSantePreset:
    """ハードウェアメモリ枠ごとの LingSante 68 層 KTR3 ティア設計（全 5/5 ブロック無剪定）。"""

    name: str
    description: str
    hot_count: int
    warm_count: int
    hot_modes: tuple[int, ...]
    warm_modes: tuple[int, ...]
    cold_modes: tuple[int, ...]
    recommended_exact_max_bits: float


kPresets: dict[str, LingSantePreset] = {
    "dgx_spark_82g_ktr4_zerossd": LingSantePreset(
        name="dgx_spark_82g_ktr4_zerossd",
        description="1x DGX Spark 128 GB UMA (ECC-KTR4 推奨: 80.10 GiB KTR3 + 16.6 GiB Spine + 2.3 GiB KDA + 3.5-6 GiB Exact UMA)",
        hot_count=32,
        warm_count=96,
        hot_modes=(25, 25, 25, 20, 20),
        warm_modes=(20, 15, 15, 15, 15),
        cold_modes=(10, 10, 10, 10, 10),
        recommended_exact_max_bits=1.20,
    ),
    "dgx_spark_87g_zerossd": LingSantePreset(
        name="dgx_spark_87g_zerossd",
        description="1x DGX Spark 128 GB UMA (高ビット KTR3 Zero-SSD: 85.28 GiB KTR3 + 16.6 GiB Spine + 3.5 GiB Exact UMA)",
        hot_count=32,
        warm_count=96,
        hot_modes=(30, 25, 25, 20, 20),
        warm_modes=(20, 15, 15, 15, 15),
        cold_modes=(15, 10, 10, 10, 10),
        recommended_exact_max_bits=1.20,
    ),
    "orchestra_106g_ep": LingSantePreset(
        name="orchestra_106g_ep",
        description="4x V100 32GB + 2x RTX 3090 24GB (176 GiB VRAM EP Zero-SSD: 100.22 GiB KTR3 + 32 GiB Host DRAM Exact Cache)",
        hot_count=48,
        warm_count=112,
        hot_modes=(30, 30, 25, 25, 20),
        warm_modes=(20, 20, 15, 15, 15),
        cold_modes=(15, 15, 15, 10, 10),
        recommended_exact_max_bits=1.35,
    ),
}


def swiglu_clamp_for_layer(il: int) -> float:
    """LingSante-3.1-flash (bailingmoe3) 層別 SwiGLU クランプ上限を返す (L04..L64=0.0, L65..L71=10.0)。"""
    return kSwigluClampValue if il >= kSwigluClampStartLayer else 0.0


def matrix_layout_total_bytes(out_dim: int, in_dim: int, mode: int) -> int:
    """`kisn_trellis::make_matrix_layout` と 1 バイト単位で一致するサブ行列バイト長を返す。"""
    if mode == kModePruned0Bit:
        return 0
    k_bits = kModeToKBits[mode]
    assert out_dim % kStripRows == 0
    assert in_dim % (kVDimUnified * kWarpSize) == 0
    n_row_strips = out_dim // kStripRows
    n_col_warps = (in_dim // kVDimUnified) // kWarpSize
    words_per_strip = (kStripRows * k_bits) // 32
    scales_bytes = n_row_strips * n_col_warps * kWarpSize * 2
    words_offset = (scales_bytes + (kAlignBytes - 1)) & ~(kAlignBytes - 1)
    words_bytes = n_row_strips * n_col_warps * words_per_strip * kWarpSize * 4
    return (words_offset + words_bytes + (kAlignBytes - 1)) & ~(kAlignBytes - 1)


def ktr3_expert_bytes(hidden_dim: int, block_modes: list[int] | tuple[int, ...]) -> int:
    """KTR3 1 エキスパート (256 B ヘッダ + 非ゼロブロックの W1/W3/W2) の厳密バイト長を返す。"""
    total = kKtr3ExpertHeaderBytes
    for md in block_modes:
        if md == kModePruned0Bit:
            continue
        sz_gu = matrix_layout_total_bytes(kBlockNeurons, hidden_dim, md)
        sz_dn = matrix_layout_total_bytes(hidden_dim, kBlockNeurons, md)
        total += 2 * sz_gu + sz_dn
    return total


def build_ktr3_layer_header_bytes(
    layer_idx: int,
    expert_pin_flags: list[int],
    all_block_modes: list[list[int]],
    expert_offsets: list[int],
) -> bytes:
    """C++ `TrellisLayerFileHeaderV3` (32 KiB 固定) と 1 バイト単位で一致する層ヘッダを構築する。"""
    assert len(expert_pin_flags) == kNumExperts
    assert len(all_block_modes) == kNumExperts
    assert len(expert_offsets) == kNumExperts + 1
    buf = bytearray(kKtr3LayerHeaderBytes)
    struct.pack_into(
        "<2I8i",
        buf,
        0,
        kKtr3FileMagic,
        kKtr3FileVersion,
        layer_idx,
        kNumExperts,
        kHiddenDim,
        kExpertFfnDim,
        kBlockNeurons,
        kBlocksPerExpert,
        kFwhtInSize,
        kFwhtMidSize,
    )
    off = 40
    for e in range(kNumExperts):
        buf[off + e] = int(expert_pin_flags[e]) & 0xFF
    off += kKtr3MaxExperts
    for e in range(kNumExperts):
        row = all_block_modes[e]
        assert len(row) == kBlocksPerExpert
        base = off + e * kMaxBlocksPerExpert
        for b in range(kBlocksPerExpert):
            buf[base + b] = int(row[b]) & 0xFF
    off += kKtr3MaxExperts * kMaxBlocksPerExpert
    for e in range(kNumExperts + 1):
        struct.pack_into("<Q", buf, off + e * 8, int(expert_offsets[e]))
    return bytes(buf)


def compute_layer_offsets(all_block_modes: list[list[int]]) -> list[int]:
    offsets = [kKtr3LayerHeaderBytes]
    for e in range(kNumExperts):
        offsets.append(offsets[-1] + ktr3_expert_bytes(kHiddenDim, all_block_modes[e]))
    return offsets


def parse_layer_range(spec: str) -> list[int]:
    """`"4-71"` や `"4,5,65-71"` を昇順重複なしの LingSante MoE 層番号リストへ展開する。"""
    layers: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid layer range: {tok}")
            for il in range(lo, hi + 1):
                layers.add(il)
        else:
            layers.add(int(tok))
    out = sorted(layers)
    for il in out:
        if il < kFirstMoeLayer or il > kLastMoeLayer:
            raise ValueError(f"Layer {il} out of LingSante MoE range [{kFirstMoeLayer}, {kLastMoeLayer}]")
    return out


def parse_routing_counts_file(path: Path) -> dict[int, list[int]]:
    """`LLAMA_TRELLIS_DUMP_ROUTING_COUNTS` が出力した `L04 c0 c1 ... c511` 形式を読み込む。"""
    counts: dict[int, list[int]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not parts[0].startswith("L"):
            continue
        il = int(parts[0][1:])
        vals = [int(x) for x in parts[1:]]
        if len(vals) != kNumExperts:
            raise ValueError(f"Layer L{il:02d} expected {kNumExperts} counts, got {len(vals)}")
        counts[il] = vals
    return counts


def generate_lingsante_bitmap(
    preset_name: str,
    routing_counts: dict[int, list[int]] | None = None,
) -> dict[str, Any]:
    """LingSante 68 層 (`L04..L71`) の KTR3 ビットマップ JSON を決定論的に生成する。"""
    if preset_name not in kPresets:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {sorted(kPresets)}")
    preset = kPresets[preset_name]
    layers_dict: dict[str, Any] = {}
    total_bytes = 0

    for il in range(kFirstMoeLayer, kLastMoeLayer + 1):
        if routing_counts is not None and il in routing_counts:
            cnt = routing_counts[il]
            order = sorted(range(kNumExperts), key=lambda e: (-cnt[e], e))
        else:
            # 初期ブートストラップ（ルーティング未計測時）: 決定論的な添字順
            order = list(range(kNumExperts))

        block_modes: list[list[int]] = [list(preset.cold_modes) for _ in range(kNumExperts)]
        pin_flags: list[int] = [1 for _ in range(kNumExperts)]
        for rank, e in enumerate(order):
            if rank < preset.hot_count:
                block_modes[e] = list(preset.hot_modes)
                # 255..192: ホット帯優先度
                pin_flags[e] = max(192, 255 - (rank * 63) // max(1, preset.hot_count - 1))
            elif rank < preset.hot_count + preset.warm_count:
                block_modes[e] = list(preset.warm_modes)
                w_rank = rank - preset.hot_count
                pin_flags[e] = max(64, 191 - (w_rank * 127) // max(1, preset.warm_count - 1))
            else:
                block_modes[e] = list(preset.cold_modes)
                c_rank = rank - (preset.hot_count + preset.warm_count)
                cold_cnt = kNumExperts - (preset.hot_count + preset.warm_count)
                pin_flags[e] = max(1, 63 - (c_rank * 62) // max(1, cold_cnt - 1))

        layer_bytes = compute_layer_offsets(block_modes)[-1]
        total_bytes += layer_bytes
        layers_dict[str(il)] = {
            "layer_idx": il,
            "swiglu_clamp": swiglu_clamp_for_layer(il),
            "pin_flags": pin_flags,
            "block_modes": block_modes,
            "layer_bytes": layer_bytes,
        }

    return {
        "model": kModelName,
        "arch": kModelArch,
        "preset": preset.name,
        "description": preset.description,
        "recommended_exact_max_bits": preset.recommended_exact_max_bits,
        "routing_calibrated": routing_counts is not None,
        "first_moe_layer": kFirstMoeLayer,
        "last_moe_layer": kLastMoeLayer,
        "n_moe_layers": kNumMoeLayers,
        "n_experts": kNumExperts,
        "top_k": kTopK,
        "hidden_dim": kHiddenDim,
        "ffn_dim": kExpertFfnDim,
        "block_neurons": kBlockNeurons,
        "n_blocks": kBlocksPerExpert,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024.0 ** 3), 4),
        "layers": layers_dict,
    }


def dequant_hf_mxfp4_np(packed_u8: np.ndarray, scale_e8m0: np.ndarray) -> np.ndarray:
    """HF safetensors 形式 MXFP4 (`[R, C/2]` u8, `[R, C/32]` u8) を float32 `[R, C]` へ展開する。"""
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    n_blk = cols // kMxfp4BlockElems
    codes = np.empty((rows, cols), dtype=np.uint8)
    codes[:, 0::2] = packed_u8 & 0x0F
    codes[:, 1::2] = packed_u8 >> 4
    scales = kExp2E8m0HfLutNp[scale_e8m0.reshape(rows, n_blk)]
    vals = kFp4E2m1LutNp[codes].reshape(rows, n_blk, kMxfp4BlockElems) * scales[:, :, None]
    return vals.reshape(rows, cols).astype(np.float32, copy=False)


def dequant_pack_row_mxfp4_np(raw_rows_u8: np.ndarray, is_down_matrix: bool = False) -> np.ndarray:
    """R853 8 KiB パック行 (`[R, 2176]` u8: `128 B scale | 2048 B ggml split-half qs`) を float32 `[R, 4096]` へ展開する。"""
    rows = raw_rows_u8.shape[0]
    sc_u8 = raw_rows_u8[:, :kMxfp4BlocksPerHidden]
    qs_u8 = raw_rows_u8[:, kMxfp4BlocksPerHidden:kPackRowBytes].reshape(rows, kMxfp4BlocksPerHidden, 16)
    codes = np.concatenate([qs_u8 & 0x0F, qs_u8 >> 4], axis=2)
    lut = kExp2E8m0PackLutNp if is_down_matrix else kExp2E8m0HfLutNp
    scales = lut[sc_u8]
    vals = kFp4E2m1LutNp[codes] * scales[:, :, None]
    return vals.reshape(rows, kHiddenDim).astype(np.float32, copy=False)


def lingsante_swiglu_clamp_np(gate: np.ndarray, up: np.ndarray, clamp_limit: float) -> np.ndarray:
    """ランタイム CUDA カーネル (`kernel_swiglu_clamp_f32` / `kernel_mxfp4_*`) と一致する層別 SwiGLU。

    - L04..L64 (`clamp_limit <= 0`): 無クランプ `silu(g) * u`
    - L65..L71 (`clamp_limit = 10.0`): `silu(min(g, 10.0)) * clamp(u, -10.0, 10.0)`
    """
    g64 = gate.astype(np.float64)
    u64 = up.astype(np.float64)
    if np.isfinite(clamp_limit) and clamp_limit > 0.0:
        g64 = np.minimum(g64, clamp_limit)
        u64 = np.clip(u64, -clamp_limit, clamp_limit)
    sig = 1.0 / (1.0 + np.exp(-np.clip(g64, -60.0, 60.0)))
    return ((g64 * sig) * u64).astype(np.float32)


class HfSafetensorsExpertReader:
    """HF safetensors シャードから指定エキスパートの `(W1, W3, W2)` を `os.pread` で低メモリ読込する。"""

    def __init__(self, hf_dir: Path) -> None:
        self.hf_dir = hf_dir
        index_path = hf_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing safetensors index: {index_path}")
        self.weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        self._headers: dict[str, tuple[dict[str, Any], int]] = {}
        self._fds: dict[str, int] = {}

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def _raw_u8(self, tensor_name: str) -> np.ndarray:
        shard = self.weight_map[tensor_name]
        if shard not in self._headers:
            shard_path = self.hf_dir / shard
            with shard_path.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            self._headers[shard] = (hdr, 8 + hdr_len)
            self._fds[shard] = os.open(str(shard_path), os.O_RDONLY)
        hdr, data_start = self._headers[shard]
        entry = hdr[tensor_name]
        off_a, off_b = entry["data_offsets"]
        raw = os.pread(self._fds[shard], off_b - off_a, data_start + off_a)
        return np.frombuffer(raw, dtype=np.uint8).reshape(entry["shape"])

    def read_expert_f32(self, il: int, expert_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pfx = f"model.layers.{il}.mlp.experts.{expert_id}."
        w1 = dequant_hf_mxfp4_np(
            self._raw_u8(pfx + "gate_proj.weight"),
            self._raw_u8(pfx + "gate_proj.weight_scale_inv"),
        )
        w3 = dequant_hf_mxfp4_np(
            self._raw_u8(pfx + "up_proj.weight"),
            self._raw_u8(pfx + "up_proj.weight_scale_inv"),
        )
        w2 = dequant_hf_mxfp4_np(
            self._raw_u8(pfx + "down_proj.weight"),
            self._raw_u8(pfx + "down_proj.weight_scale_inv"),
        )
        return w1, w3, w2

    def drop_page_cache(self) -> None:
        if not hasattr(os, "posix_fadvise"):
            return
        for fd in self._fds.values():
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass


def read_pack_expert_f32(pack_fd: int, expert_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R853 `hot-LL.bin` から 1 エキスパートを読み `(w1[1280,4096], w3[1280,4096], w2[4096,1280])` を返す。"""
    raw_b = os.pread(pack_fd, kPackExpertBytes, expert_id * kPackExpertBytes)
    if len(raw_b) != kPackExpertBytes:
        raise IOError(f"Short pread for expert {expert_id}: {len(raw_b)}/{kPackExpertBytes}")
    arr = np.frombuffer(raw_b, dtype=np.uint8).reshape(kExpertFfnDim, kPackRecordBytes)
    w1 = dequant_pack_row_mxfp4_np(arr[:, 0:kPackRowBytes], is_down_matrix=False)
    w3 = dequant_pack_row_mxfp4_np(arr[:, kPackRowBytes : 2 * kPackRowBytes], is_down_matrix=False)
    w2 = dequant_pack_row_mxfp4_np(arr[:, 2 * kPackRowBytes : 3 * kPackRowBytes], is_down_matrix=True).T.copy()
    return w1, w3, w2


def open_reuse_ktr3_layer(reuse_path: Path, expected_layer: int) -> tuple[int, list[list[int]], list[int]] | None:
    """既存 LingSante KTR3 層ファイルを開き、ジオメトリ一致を確認して再利用情報を返す。"""
    if not reuse_path.is_file():
        return None
    fd = os.open(str(reuse_path), os.O_RDONLY)
    hdr_b = os.pread(fd, kKtr3LayerHeaderBytes, 0)
    magic, ver, il, n_exp, hdim, fdim, bneu, n_blk, fin, fmid = struct.unpack_from("<2I8i", hdr_b, 0)
    if (
        magic != kKtr3FileMagic
        or ver != kKtr3FileVersion
        or il != expected_layer
        or n_exp != kNumExperts
        or hdim != kHiddenDim
        or fdim != kExpertFfnDim
        or bneu != kBlockNeurons
        or n_blk != kBlocksPerExpert
        or fin != kFwhtInSize
        or fmid != kFwhtMidSize
    ):
        os.close(fd)
        return None
    off = 40 + kKtr3MaxExperts
    old_bmodes: list[list[int]] = []
    for e in range(n_exp):
        base = off + e * kMaxBlocksPerExpert
        old_bmodes.append([int(hdr_b[base + b]) for b in range(n_blk)])
    off += kKtr3MaxExperts * kMaxBlocksPerExpert
    old_offsets = list(struct.unpack_from(f"<{n_exp + 1}Q", hdr_b, off))
    return fd, old_bmodes, old_offsets


def extract_reuse_blocks_from_blob(
    old_blob: bytes,
    old_modes_e: list[int],
    new_modes_e: list[int],
) -> dict[int, tuple[bytes, bytes, bytes]]:
    """既存 1 エキスパートバイナリから、新旧モードが一致するブロックの `(W1, W3, W2)` をビット抽出する。"""
    unpacked = struct.unpack_from("<16B4I16I16I16I8I", old_blob, 0)
    hdr_modes = unpacked[0:16]
    w1_offs = unpacked[20:36]
    w3_offs = unpacked[36:52]
    w2_offs = unpacked[52:68]
    reuse: dict[int, tuple[bytes, bytes, bytes]] = {}
    for b, (om, nm) in enumerate(zip(old_modes_e, new_modes_e)):
        if om != nm or om == kModePruned0Bit:
            continue
        if int(hdr_modes[b]) != om:
            raise ValueError(f"Reuse header mode mismatch at block {b}: {hdr_modes[b]} != {om}")
        sz_gu = matrix_layout_total_bytes(kBlockNeurons, kHiddenDim, om)
        sz_dn = matrix_layout_total_bytes(kHiddenDim, kBlockNeurons, om)
        p_w1 = old_blob[w1_offs[b] : w1_offs[b] + sz_gu]
        p_w3 = old_blob[w3_offs[b] : w3_offs[b] + sz_gu]
        p_w2 = old_blob[w2_offs[b] : w2_offs[b] + sz_dn]
        if len(p_w1) != sz_gu or len(p_w3) != sz_gu or len(p_w2) != sz_dn:
            raise ValueError(f"Truncated reuse block {b}")
        reuse[b] = (p_w1, p_w3, p_w2)
    return reuse


def encode_layer_gpu(
    il: int,
    bitmap_entry: dict[str, Any],
    source_mode: str,
    source_dir: Path,
    out_dir: Path,
    trace_dir: Path | None = None,
    reuse_dir: Path | None = None,
) -> dict[str, Any]:
    """1 層 (`trellis-LXX.bin`) を GPU Viterbi L=10 で量子化し原子書き出しする。"""
    import torch
    import torch.nn.functional as F

    enc_dir = Path(__file__).resolve().parent
    if str(enc_dir) not in sys.path:
        sys.path.insert(0, str(enc_dir))
    import ktr3_codec as k3  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_flags = [int(x) for x in bitmap_entry["pin_flags"]]
    all_bmodes = [[int(m) for m in row] for row in bitmap_entry["block_modes"]]
    offsets = compute_layer_offsets(all_bmodes)
    expected_bytes = offsets[-1]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"trellis-L{il:02d}.bin"
    if out_file.is_file() and out_file.stat().st_size == expected_bytes:
        print(f"[SKIP] L{il:02d} already valid ({expected_bytes / (1024**3):.3f} GiB)", flush=True)
        return {"layer": il, "skipped": True, "bytes": expected_bytes}

    t0 = time.monotonic()
    clamp_lim = swiglu_clamp_for_layer(il)

    x_cal = None
    cal_rows_by_exp: list[list[int]] = [[] for _ in range(kNumExperts)]
    if trace_dir is not None and (trace_dir / f"act_L{il:02d}.f16").is_file():
        manifest = json.loads((trace_dir / "manifest.json").read_text(encoding="utf-8"))
        cal_end = int(manifest["cal_end_row"])
        top_k = int(manifest["top_k"])
        act_all = np.fromfile(trace_dir / f"act_L{il:02d}.f16", dtype=np.float16).reshape(-1, kHiddenDim)
        ids_all = np.fromfile(trace_dir / f"ids_L{il:02d}.i32", dtype=np.int32).reshape(-1, top_k)
        x_cal = torch.from_numpy(act_all[:cal_end].astype(np.float32)).to(device)
        for t_i in range(cal_end):
            for k_i in range(top_k):
                eid = int(ids_all[t_i, k_i])
                if 0 <= eid < kNumExperts:
                    cal_rows_by_exp[eid].append(t_i)
        h_layer = (x_cal.T @ x_cal) / float(cal_end)
        l_layer_w1 = k3.compute_block_ldl_gpu32(h_layer, kFwhtInSize, k3.kLdlBlockCols, kLdlDampingRel)
    else:
        h_layer = None
        l_layer_w1 = torch.zeros((kHiddenDim, kHiddenDim), dtype=torch.float32, device=device)

    l_ident_w2 = torch.zeros((kExpertFfnDim, kExpertFfnDim), dtype=torch.float32, device=device)
    cbs = {md: k3.build_gaussian_codebook_v3_f16_matched(md, device) for md in k3.kActiveModes}

    reuse_info = open_reuse_ktr3_layer(reuse_dir / f"trellis-L{il:02d}.bin", il) if reuse_dir else None
    reuse_fd = reuse_info[0] if reuse_info else -1
    old_bmodes = reuse_info[1] if reuse_info else None
    old_offsets = reuse_info[2] if reuse_info else None

    hf_reader = HfSafetensorsExpertReader(source_dir) if source_mode == "hf" else None
    pack_fd = os.open(str(source_dir / f"hot-{il:02d}.bin"), os.O_RDONLY) if source_mode == "pack" else -1
    tmp_file = out_file.with_suffix(".bin.tmp")
    stat_full_copy = 0
    stat_reused_blks = 0
    stat_encoded_blks = 0

    try:
        with tmp_file.open("wb") as fh:
            hdr = build_ktr3_layer_header_bytes(il, pin_flags, all_bmodes, offsets)
            fh.write(hdr)

            for e_id in range(kNumExperts):
                new_m = all_bmodes[e_id]
                reuse_blocks: dict[int, tuple[bytes, bytes, bytes]] | None = None
                if reuse_fd >= 0 and old_bmodes is not None and old_offsets is not None:
                    old_m = old_bmodes[e_id]
                    if old_m == new_m:
                        old_sz = old_offsets[e_id + 1] - old_offsets[e_id]
                        blob = os.pread(reuse_fd, old_sz, old_offsets[e_id])
                        assert len(blob) == (offsets[e_id + 1] - offsets[e_id])
                        fh.write(blob)
                        stat_full_copy += 1
                        stat_reused_blks += sum(1 for m in new_m if m != 0)
                        if (e_id + 1) % kFadviseFlushEveryExperts == 0 and hasattr(os, "posix_fadvise"):
                            os.posix_fadvise(reuse_fd, 0, old_offsets[e_id + 1], os.POSIX_FADV_DONTNEED)
                            fh.flush()
                            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        continue
                    n_same = sum(1 for a, b in zip(old_m, new_m) if a == b and a != 0)
                    if n_same > 0:
                        old_sz = old_offsets[e_id + 1] - old_offsets[e_id]
                        old_blob = os.pread(reuse_fd, old_sz, old_offsets[e_id])
                        reuse_blocks = extract_reuse_blocks_from_blob(old_blob, old_m, new_m)

                if hf_reader is not None:
                    w1_np, w3_np, w2_np = hf_reader.read_expert_f32(il, e_id)
                else:
                    w1_np, w3_np, w2_np = read_pack_expert_f32(pack_fd, e_id)

                w1 = torch.from_numpy(w1_np).to(device=device, dtype=torch.float32)
                w3 = torch.from_numpy(w3_np).to(device=device, dtype=torch.float32)
                w2 = torch.from_numpy(w2_np).to(device=device, dtype=torch.float32)

                # ニューロンエネルギー降順へ恒等置換 (W1 行, W3 行, W2 列を同時置換 -> 数学的恒等変換)
                if x_cal is not None and h_layer is not None:
                    rows_e = cal_rows_by_exp[e_id]
                    n_e = len(rows_e)
                    if n_e >= 8:
                        xe = x_cal[rows_e]
                        alpha = float(n_e) / (float(n_e) + kShrinkagePriorTokens)
                        h_exp = (xe.T @ xe) / float(n_e)
                        h_shrunk = alpha * h_exp + (1.0 - alpha) * h_layer
                        l_w1 = k3.compute_block_ldl_gpu32(h_shrunk, kFwhtInSize, k3.kLdlBlockCols, kLdlDampingRel)
                        g_e = F.linear(xe, w1)
                        u_e = F.linear(xe, w3)
                        if clamp_lim > 0.0:
                            g_e = torch.clamp(g_e, max=clamp_lim)
                            u_e = torch.clamp(u_e, min=-clamp_lim, max=clamp_lim)
                        a_e = F.silu(g_e) * u_e
                        h_mid = (a_e.T @ a_e) / float(n_e)
                        n_energy = torch.mean(a_e * a_e, dim=0) * torch.sum(w2 * w2, dim=0)
                    else:
                        l_w1 = l_layer_w1
                        g_e = F.linear(x_cal, w1)
                        u_e = F.linear(x_cal, w3)
                        if clamp_lim > 0.0:
                            g_e = torch.clamp(g_e, max=clamp_lim)
                            u_e = torch.clamp(u_e, min=-clamp_lim, max=clamp_lim)
                        a_e = F.silu(g_e) * u_e
                        h_mid = (a_e.T @ a_e) / float(x_cal.shape[0])
                        n_energy = torch.mean(a_e * a_e, dim=0) * torch.sum(w2 * w2, dim=0)
                    perm = torch.argsort(n_energy, descending=True)
                    w1 = w1.index_select(0, perm).contiguous()
                    w3 = w3.index_select(0, perm).contiguous()
                    w2 = w2.index_select(1, perm).contiguous()
                    h_mid_p = h_mid.index_select(0, perm).index_select(1, perm).contiguous()
                    l_w2 = k3.compute_block_ldl_gpu32(h_mid_p, kFwhtMidSize, k3.kLdlBlockCols, kLdlDampingRel)
                else:
                    # 校正トレースなし時: 静的列ノルム積 (||W1_i|| * ||W3_i|| * ||W2_:,i||) で決定論ソート
                    n_energy = (
                        torch.linalg.norm(w1, dim=1)
                        * torch.linalg.norm(w3, dim=1)
                        * torch.linalg.norm(w2, dim=0)
                    )
                    perm = torch.argsort(n_energy, descending=True)
                    w1 = w1.index_select(0, perm).contiguous()
                    w3 = w3.index_select(0, perm).contiguous()
                    w2 = w2.index_select(1, perm).contiguous()
                    l_w1 = l_layer_w1
                    l_w2 = l_ident_w2

                blob = k3.encode_expert_ktr3(
                    w1=w1,
                    w3=w3,
                    w2=w2,
                    block_modes=new_m,
                    l_w1=l_w1,
                    l_w2=l_w2,
                    fwht_in_size=kFwhtInSize,
                    fwht_mid_size=kFwhtMidSize,
                    cbs=cbs,
                    reuse_blocks=reuse_blocks,
                )
                assert len(blob) == (offsets[e_id + 1] - offsets[e_id])
                fh.write(blob)
                if reuse_blocks:
                    stat_reused_blks += len(reuse_blocks)
                    stat_encoded_blks += sum(1 for m in new_m if m != 0) - len(reuse_blocks)
                else:
                    stat_encoded_blks += sum(1 for m in new_m if m != 0)

                if (e_id + 1) % kFadviseFlushEveryExperts == 0:
                    fh.flush()
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        if pack_fd >= 0:
                            os.posix_fadvise(pack_fd, 0, (e_id + 1) * kPackExpertBytes, os.POSIX_FADV_DONTNEED)
                    if hf_reader is not None:
                        hf_reader.drop_page_cache()
                if (e_id + 1) % 128 == 0 or (e_id + 1) == kNumExperts:
                    print(
                        f"  [LingSante KTR3 L{il:02d}] {e_id + 1:3d}/{kNumExperts} "
                        f"({time.monotonic() - t0:5.1f}s | full_copy={stat_full_copy} "
                        f"reuse_blk={stat_reused_blks} enc_blk={stat_encoded_blks})",
                        flush=True,
                    )
            fh.flush()
            os.fsync(fh.fileno())
        tmp_file.replace(out_file)
    finally:
        if hf_reader is not None:
            hf_reader.close()
        if pack_fd >= 0:
            os.close(pack_fd)
        if reuse_fd >= 0:
            os.close(reuse_fd)

    elapsed = time.monotonic() - t0
    print(f"[DONE] L{il:02d} -> {out_file} ({expected_bytes / (1024**3):.3f} GiB in {elapsed:.1f}s)", flush=True)
    return {"layer": il, "skipped": False, "bytes": expected_bytes, "elapsed_s": elapsed}


def run_gate1_cpu_selftest() -> None:
    """PyTorch/GPU 不要の CPU Gate-1 単体自己検証を実行し、全 6 不変条件を確認する。"""
    print("[GATE-1] Running LingSante-3.1-flash (bailingmoe3) KTR3/KTR4 CPU self-test...", flush=True)

    # 1. All 3 hardware presets: geometry, 0 pruned blocks, exact size budget
    expected_bounds = {
        "dgx_spark_82g_ktr4_zerossd": (79.0, 82.0),
        "dgx_spark_87g_zerossd": (84.0, 88.0),
        "orchestra_106g_ep": (98.0, 106.0),
    }
    for name, (lo_gib, hi_gib) in expected_bounds.items():
        bm = generate_lingsante_bitmap(name)
        assert bm["n_moe_layers"] == kNumMoeLayers == 68
        assert bm["first_moe_layer"] == 4 and bm["last_moe_layer"] == 71
        assert bm["n_experts"] == 512 and bm["hidden_dim"] == 4096 and bm["ffn_dim"] == 1280
        gib = float(bm["total_gib"])
        assert lo_gib <= gib <= hi_gib, f"Preset {name} size {gib} GiB outside [{lo_gib}, {hi_gib}]"
        for il in range(kFirstMoeLayer, kLastMoeLayer + 1):
            entry = bm["layers"][str(il)]
            assert len(entry["block_modes"]) == kNumExperts
            for row in entry["block_modes"]:
                assert len(row) == kBlocksPerExpert and all(m > 0 for m in row)
        print(f"  [PASS 1/6] Preset {name}: {gib:.2f} GiB (68L x 512E x 5/5 blocks, exact_max_bits={bm['recommended_exact_max_bits']})")

    # 2. Exact 32 KiB header binary contract matches C++ TrellisLayerFileHeaderV3
    bm0 = generate_lingsante_bitmap("dgx_spark_82g_ktr4_zerossd")
    e4 = bm0["layers"]["4"]
    offs4 = compute_layer_offsets(e4["block_modes"])
    hdr_b = build_ktr3_layer_header_bytes(4, e4["pin_flags"], e4["block_modes"], offs4)
    assert len(hdr_b) == kKtr3LayerHeaderBytes == 32768
    magic, ver, il, n_exp, hdim, fdim, bneu, n_blk, fin, fmid = struct.unpack_from("<2I8i", hdr_b, 0)
    assert (magic, ver, il, n_exp, hdim, fdim, bneu, n_blk, fin, fmid) == (
        kKtr3FileMagic, 3, 4, 512, 4096, 1280, 256, 5, 1024, 256
    )
    print("  [PASS 2/6] 32 KiB KTR3 layer header binary contract matches TrellisLayerFileHeaderV3")

    # 3. Synthetic HF MXFP4 <-> R853 8 KiB pack round-trip exact 0.0 error
    rng = np.random.default_rng(20261219)
    n_test_rows = 8
    codes = rng.integers(0, 16, size=(n_test_rows, kHiddenDim), dtype=np.uint8)
    scales_e8m0 = rng.integers(120, 134, size=(n_test_rows, kMxfp4BlocksPerHidden), dtype=np.uint8)
    hf_packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    y_hf = dequant_hf_mxfp4_np(hf_packed, scales_e8m0)
    # Convert to R853 ggml split-half layout [128B scale | 128x16B split-half qs]
    c3 = codes.reshape(n_test_rows, kMxfp4BlocksPerHidden, 32)
    qs_pack = (c3[:, :, :16] & 0x0F) | ((c3[:, :, 16:] & 0x0F) << 4)
    raw_pack = np.concatenate([scales_e8m0, qs_pack.reshape(n_test_rows, -1)], axis=1)
    y_pack = dequant_pack_row_mxfp4_np(raw_pack, is_down_matrix=False)
    max_err = float(np.max(np.abs(y_hf - y_pack)))
    assert max_err == 0.0, f"HF vs Pack MXFP4 mismatch: max_err={max_err}"
    print(f"  [PASS 3/6] HF safetensors vs R853 8 KiB pack MXFP4 exact parity (max_err={max_err:.1e})")

    # 4. Per-layer SwiGLU clamp (L04..L64 unclamped vs L65..L71 clamp=10.0)
    assert swiglu_clamp_for_layer(4) == 0.0 and swiglu_clamp_for_layer(64) == 0.0
    assert swiglu_clamp_for_layer(65) == 10.0 and swiglu_clamp_for_layer(71) == 10.0
    g_arr = np.array([15.0, -3.0, 5.0], dtype=np.float32)
    u_arr = np.array([20.0, -25.0, 4.0], dtype=np.float32)
    y_unclamped = lingsante_swiglu_clamp_np(g_arr, u_arr, 0.0)
    y_clamped = lingsante_swiglu_clamp_np(g_arr, u_arr, 10.0)
    assert y_unclamped[0] > 299.0, "L04..L64 unclamped layer must NOT clamp/zero large activations"
    assert abs(float(y_clamped[0]) - (10.0 / (1.0 + np.exp(-10.0))) * 10.0) < 1e-4
    print("  [PASS 4/6] Per-layer SwiGLU clamp (L04..L64 unclamped, L65..L71=10.0) exact parity")

    # 5. Routing counts parser & frequency-ranked tier assignment
    with tempfile.TemporaryDirectory() as td:
        rc_path = Path(td) / "counts.txt"
        lines = ["# self_routing_counts tokens=1024 n_layers=68 n_experts=512 top_k=8"]
        for il in range(kFirstMoeLayer, kLastMoeLayer + 1):
            # Make expert 511 the hottest, expert 510 second hottest, ..., expert 0 coldest
            row = [e for e in range(kNumExperts)]
            lines.append(f"L{il:02d} " + " ".join(str(x) for x in row))
        rc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        parsed = parse_routing_counts_file(rc_path)
        assert len(parsed) == kNumMoeLayers
        bm_cal = generate_lingsante_bitmap("orchestra_106g_ep", routing_counts=parsed)
        l71 = bm_cal["layers"]["71"]
        assert l71["block_modes"][511] == list(kPresets["orchestra_106g_ep"].hot_modes)
        assert l71["block_modes"][0] == list(kPresets["orchestra_106g_ep"].cold_modes)
        assert l71["pin_flags"][511] == 255 and l71["pin_flags"][0] == 1
        print("  [PASS 5/6] Routing-counts calibration parser & Hot/Warm/Cold ranking verified")

        # 6. Synthetic KTR3 layer file write + open_reuse_ktr3_layer + extract_reuse_blocks_from_blob
        synth_file = Path(td) / "trellis-L65.bin"
        modes_e0 = [25, 25, 25, 20, 20]
        all_m = [modes_e0 if e == 0 else [10, 10, 10, 10, 10] for e in range(kNumExperts)]
        offs = compute_layer_offsets(all_m)
        with synth_file.open("wb") as fh:
            fh.write(build_ktr3_layer_header_bytes(65, [255] + [1] * (kNumExperts - 1), all_m, offs))
            # Build exact valid 256 B expert header + deterministic payload for expert 0
            ehdr = bytearray(kKtr3ExpertHeaderBytes)
            cur_off = kKtr3ExpertHeaderBytes
            w1_offs = [kKtr3PrunedOffset] * kMaxBlocksPerExpert
            w3_offs = [kKtr3PrunedOffset] * kMaxBlocksPerExpert
            w2_offs = [kKtr3PrunedOffset] * kMaxBlocksPerExpert
            payload_parts: list[bytes] = []
            for b, md in enumerate(modes_e0):
                sz_gu = matrix_layout_total_bytes(kBlockNeurons, kHiddenDim, md)
                sz_dn = matrix_layout_total_bytes(kHiddenDim, kBlockNeurons, md)
                w1_offs[b] = cur_off
                payload_parts.append(bytes([b + 1]) * sz_gu)
                cur_off += sz_gu
                w3_offs[b] = cur_off
                payload_parts.append(bytes([b + 11]) * sz_gu)
                cur_off += sz_gu
                w2_offs[b] = cur_off
                payload_parts.append(bytes([b + 21]) * sz_dn)
                cur_off += sz_dn
            padded_modes = modes_e0 + [0] * (kMaxBlocksPerExpert - kBlocksPerExpert)
            struct.pack_into(
                "<16B4I16I16I16I8I",
                ehdr,
                0,
                *padded_modes,
                0x1F, kBlocksPerExpert, kHiddenDim, kExpertFfnDim,
                *w1_offs,
                *w3_offs,
                *w2_offs,
                *([0] * 8),
            )
            e0_blob = bytes(ehdr) + b"".join(payload_parts)
            assert len(e0_blob) == offs[1] - offs[0]
            fh.write(e0_blob)
            fh.truncate(offs[-1])

        reuse_info = open_reuse_ktr3_layer(synth_file, 65)
        assert reuse_info is not None
        rfd, old_bm, old_offs = reuse_info
        try:
            read_e0 = os.pread(rfd, old_offs[1] - old_offs[0], old_offs[0])
            extracted = extract_reuse_blocks_from_blob(read_e0, old_bm[0], [30, 25, 25, 20, 15])
            assert sorted(extracted.keys()) == [1, 2, 3], f"expected blocks [1,2,3], got {sorted(extracted.keys())}"
            assert extracted[1][0][0] == 2 and extracted[1][1][0] == 12 and extracted[1][2][0] == 22
        finally:
            os.close(rfd)
        print("  [PASS 6/6] Synthetic KTR3 L65 layer write & block-level reuse extraction verified")

    print("ALL 6/6 LINGSANTE KTR3/KTR4 ENCODER GATE-1 CHECKS PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="LingSante-3.1-flash (560B, bailingmoe3) 68-Layer KTR3/KTR4 Bitmap & Encoder"
    )
    ap.add_argument("--gate1", action="store_true", help="Run CPU-only Gate-1 verification (no PyTorch/GPU needed)")
    ap.add_argument("--generate-bitmap", type=Path, default=None, help="Write LingSante 68-layer bitmap JSON and exit")
    ap.add_argument("--preset", choices=sorted(kPresets.keys()), default="dgx_spark_82g_ktr4_zerossd")
    ap.add_argument("--routing-counts", type=Path, default=None, help="Optional LLAMA_TRELLIS_DUMP_ROUTING_COUNTS file")
    ap.add_argument("--bitmap", type=Path, default=None, help="Input bitmap JSON for encoding or --dry-run")
    ap.add_argument("--source-mode", choices=("hf", "pack"), default="hf")
    ap.add_argument("--source-dir", type=Path, default=None, help="HF safetensors dir or R853 pack dir")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for trellis-L04..71.bin")
    ap.add_argument("--trace-dir", type=Path, default=None, help="Optional activation calibration trace dir")
    ap.add_argument("--reuse-dir", type=Path, default=None, help="Optional existing LingSante KTR3 dir for block reuse")
    ap.add_argument("--layers", type=str, default=f"{kFirstMoeLayer}-{kLastMoeLayer}", help='Layer range, e.g. "4-71"')
    ap.add_argument("--dry-run", action="store_true", help="Print layer plan & total GiB without encoding")
    args = ap.parse_args()

    if args.gate1:
        run_gate1_cpu_selftest()
        return 0

    if args.generate_bitmap is not None:
        rc = parse_routing_counts_file(args.routing_counts) if args.routing_counts else None
        bm = generate_lingsante_bitmap(args.preset, routing_counts=rc)
        args.generate_bitmap.parent.mkdir(parents=True, exist_ok=True)
        args.generate_bitmap.write_text(json.dumps(bm, indent=2), encoding="utf-8")
        print(
            f"[BITMAP] Wrote {args.generate_bitmap} | preset={bm['preset']} | "
            f"total={bm['total_gib']:.2f} GiB | calibrated={bm['routing_calibrated']} | "
            f"recommended LLAMA_KTR4_EXACT_MAX_BITS={bm['recommended_exact_max_bits']}",
            flush=True,
        )
        return 0

    layers = parse_layer_range(args.layers)
    if args.bitmap is not None:
        bm = json.loads(args.bitmap.read_text(encoding="utf-8"))
    else:
        rc = parse_routing_counts_file(args.routing_counts) if args.routing_counts else None
        bm = generate_lingsante_bitmap(args.preset, routing_counts=rc)

    sel_bytes = sum(compute_layer_offsets(bm["layers"][str(il)]["block_modes"])[-1] for il in layers)
    print(
        f"[PLAN] LingSante-3.1-flash ({bm['preset']}) | layers={len(layers)} (L{layers[0]:02d}..L{layers[-1]:02d}) | "
        f"size={sel_bytes / (1024**3):.2f} GiB | source={args.source_mode}",
        flush=True,
    )
    if args.dry_run:
        return 0

    if args.source_dir is None or args.out_dir is None:
        raise ValueError("--source-dir and --out-dir are required unless --gate1, --generate-bitmap, or --dry-run is set")

    t_all = time.monotonic()
    for il in layers:
        encode_layer_gpu(
            il=il,
            bitmap_entry=bm["layers"][str(il)],
            source_mode=args.source_mode,
            source_dir=args.source_dir,
            out_dir=args.out_dir,
            trace_dir=args.trace_dir,
            reuse_dir=args.reuse_dir,
        )
    print(f"[ALL DONE] Encoded {len(layers)} LingSante layers in {time.monotonic() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
