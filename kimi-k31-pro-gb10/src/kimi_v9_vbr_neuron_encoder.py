#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""KISN V9 — Variable-Bitrate (VBR) & 4D Vector-Quantized Neuron Encoder Prototype.

このファイルの責務 (Responsibility):
  1. 実 Kimi-K3.1-Pro (2.78T) 4-bit 重み展開で実証した 2 種類の「平均 ~2.00 bpp で一様 Q2 を
     上回るニューロン符号化」を、実バイト列へのシリアライズ／デシリアライズ込みで提供する:
       - 方式 A (`KISNV9VQ`): **4D ベクトル量子化 (256 重心・厳密 2.000 bpp 固定長)**。
         4 重み = 1 バイトの完全固定長かつ 4 KB コードブック LUT のみのため、
         GPU Shared Memory 上で完全並列ランダムアクセスが可能 (隠れメタデータ 0)。
       - 方式 B (`KISNV9DZ`): **Dead-Zone 7 段階 VBR (0="ない" を 1 bit で明示符号化)**。
         ゼロ近傍を 1 bit、中値を 2〜3 bit、外れ値 (±2σ, ±3σ) を 4〜6 bit とする完全接頭符号
         (Kraft 和 = 1.0) で実ビット列へパックし、行オフセット表により GPU ニューロン単位の
         並列復号を可能にする。
  2. 全方式について、シリアライズ後の「実測総バイト数 / 重み数 (`actual_bpp`)」および
     「シャノンエントロピー下限 (`entropy_bpp`)」を一切の隠しメタデータなしで報告する。

ここでは扱わないこと (Out of Scope):
  - 既存の本番 `h64sq2.bin` / `v8mb.bin` バイナリフォーマットの上書き。
  - CUDA カーネルの直接実行 (まず CPU/NumPy 参照エンコーダ＆デコーダで Gate-1 厳密性を確定する)。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Any

import numpy as np

# ---- 名前付き定数（単位付き） ----
kV9VqMagic: bytes = b"KISNV9VQ"
kV9DzMagic: bytes = b"KISNV9DZ"
kV9FormatVersion: int = 1
kHadamardBlockElems: int = 64                       # H64 ブロック長 [elements]
kVq4dDim: int = 4                                   # 4D ベクトル量子化次元 [elements/code]
kVq4dCodebookSize: int = 256                        # 1 バイト固定長コードブック重心数 [centroids]
kDefaultVqKmeansIters: int = 12                     # 4D-VQ Lloyd-Max 反復回数 [iterations]
kDefaultVqSampleMaxVecs: int = 120000               # 学習用 4D ベクトル上限 [vectors]
kDefaultDeadZoneDelta: float = 1.09                 # Dead-Zone 7 段階ステップ幅 (連続ガウスでも厳密 H < 2.00 bpp) [sigma]
kDeadZoneMinLevel: int = -3
kDeadZoneMaxLevel: int = 3
kDeadZoneNumLevels: int = 7                         # {-3, -2, -1, 0, +1, +2, +3}
kMinBlockSigma: float = 1e-8                        # ゼロ除算防止スケール下限 [weight_unit]

# Dead-Zone 7 段階の完全接頭符号表 (Kraft 和 = 1/2 + 1/4 + 1/8 + 1/16 + 1/32 + 1/64 + 1/64 = 1.0)
# 記号順序: 0 -> 1bit, +1 -> 2bit, -1 -> 3bit, +2 -> 4bit, -2 -> 5bit, +3 -> 6bit, -3 -> 6bit
# 配列インデックスは (level + 3) in 0..6 (level=-3 -> idx=0, level=0 -> idx=3, level=+3 -> idx=6)
_kDzLevelOrder: tuple[int, ...] = (0, 1, -1, 2, -2, 3, -3)
_kDzBitLengthsByIdx: tuple[int, ...] = (6, 5, 3, 1, 2, 4, 6)
_kDzCodeBitsByIdx: tuple[int, ...] = (
    0b111111,  # idx=0, level=-3 (6 bits)
    0b11110,   # idx=1, level=-2 (5 bits)
    0b110,     # idx=2, level=-1 (3 bits)
    0b0,       # idx=3, level= 0 (1 bit: 「ない/0」を最小 1 bit で明示)
    0b10,      # idx=4, level=+1 (2 bits)
    0b1110,    # idx=5, level=+2 (4 bits)
    0b111110,  # idx=6, level=+3 (6 bits)
)


@dataclass(frozen=True)
class V9EncodedStats:
    format_name: str
    rows: int
    cols: int
    payload_bytes: int
    code_only_bpp: float
    total_serialized_bpp: float
    shannon_entropy_bpp: float


def compute_h64_block_scales(w_f32: np.ndarray, block_size: int = kHadamardBlockElems) -> np.ndarray:
    """2D 行列 `[rows, cols]` の各 `block_size` ブロック標準偏差 (FP16 量子化済み) を返す。"""
    arr = np.asarray(w_f32, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % block_size) != 0:
        raise ValueError(f"Expected 2D array with cols divisible by {block_size}, got {arr.shape}")
    rows, cols = arr.shape
    nb = cols // block_size
    wb = arr.reshape(rows, nb, block_size)
    sig = np.sqrt(np.mean(wb * wb, axis=2, dtype=np.float64)).astype(np.float16).astype(np.float32)
    return sig


def encode_matrix_4d_vq(
    w_f32: np.ndarray,
    *,
    scales: np.ndarray | None = None,
    kmeans_iters: int = kDefaultVqKmeansIters,
    seed: int = 7,
) -> tuple[bytes, V9EncodedStats]:
    """2D 重み行列を 4D ベクトル量子化 (256 重心・厳密 2.000 bpp 固定長) でバイナリ化する。

    バイナリレイアウト (`KISNV9VQ`):
      - Header (24 B): magic(8B) + version(u32) + rows(u32) + cols(u32) + block_size(u32)
      - Codebook (4,096 B): float32[256, 4] (GPU Shared Memory 4 KB に丸ごと常駐可能)
      - Scales (`rows * nb * 2 B`): float16[rows, nb]
      - Codes (`rows * (cols / 4) B`): uint8[rows, cols // 4] (厳密 2.000 bpp 固定長)
    """
    arr = np.asarray(w_f32, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % kHadamardBlockElems) != 0:
        raise ValueError(f"Expected 2D matrix with cols % {kHadamardBlockElems} == 0, got {arr.shape}")
    rows, cols = arr.shape
    nb = cols // kHadamardBlockElems
    sc = compute_h64_block_scales(arr) if scales is None else np.asarray(scales, dtype=np.float16).astype(np.float32)
    if sc.shape != (rows, nb):
        raise ValueError(f"scales shape {sc.shape} != {(rows, nb)}")

    wb = arr.reshape(rows, nb, kHadamardBlockElems)
    sb = np.maximum(sc[:, :, None], kMinBlockSigma)
    z = (wb / sb).reshape(-1, kVq4dDim)

    # 256 重心の Lloyd-Max k-means (決定論 seed)
    rng = np.random.default_rng(int(seed))
    n_vec = z.shape[0]
    n_samp = min(n_vec, kDefaultVqSampleMaxVecs)
    samp = z if n_samp == n_vec else z[rng.choice(n_vec, size=n_samp, replace=False)]
    init_idx = rng.choice(samp.shape[0], size=min(kVq4dCodebookSize, samp.shape[0]), replace=False)
    codebook = np.zeros((kVq4dCodebookSize, kVq4dDim), dtype=np.float32)
    codebook[: init_idx.size] = samp[init_idx]

    batch_s = 32768
    for _ in range(max(1, int(kmeans_iters))):
        c2 = np.sum(codebook * codebook, axis=1)[None, :]
        asgn = np.empty(samp.shape[0], dtype=np.int32)
        for i in range(0, samp.shape[0], batch_s):
            si = samp[i : i + batch_s]
            asgn[i : i + batch_s] = np.argmin(c2 - 2.0 * (si @ codebook.T), axis=1)
        for k in range(kVq4dCodebookSize):
            mk = asgn == k
            if np.any(mk):
                codebook[k] = samp[mk].mean(axis=0)

    # 全 4D ベクトルを 1 バイト固定長コードへ量子化
    c2 = np.sum(codebook * codebook, axis=1)[None, :]
    codes = np.empty(n_vec, dtype=np.uint8)
    for i in range(0, n_vec, 65536):
        zi = z[i : i + 65536]
        codes[i : i + 65536] = np.argmin(c2 - 2.0 * (zi @ codebook.T), axis=1).astype(np.uint8)

    hist = np.bincount(codes, minlength=kVq4dCodebookSize).astype(np.float64)
    probs = hist[hist > 0] / float(codes.size)
    ent_per_vec = float(-np.sum(probs * np.log2(probs)))
    ent_bpp = ent_per_vec / float(kVq4dDim)

    header = struct.pack("<8sIIII", kV9VqMagic, kV9FormatVersion, rows, cols, kHadamardBlockElems)
    blob = header + codebook.astype(np.float32).tobytes() + sc.astype(np.float16).tobytes() + codes.tobytes()
    n_elems = rows * cols
    stats = V9EncodedStats(
        format_name="KISNV9VQ_4D256",
        rows=rows,
        cols=cols,
        payload_bytes=len(blob),
        code_only_bpp=8.0 * float(codes.size) / float(n_elems),
        total_serialized_bpp=8.0 * float(len(blob)) / float(n_elems),
        shannon_entropy_bpp=ent_bpp,
    )
    return blob, stats


def decode_matrix_4d_vq(blob: bytes) -> np.ndarray:
    """`encode_matrix_4d_vq` のバイナリ列を FP32 行列 `[rows, cols]` へ復号する。"""
    if len(blob) < 24:
        raise ValueError("Truncated KISNV9VQ header")
    magic, ver, rows, cols, blk = struct.unpack_from("<8sIIII", blob, 0)
    if magic != kV9VqMagic or ver != kV9FormatVersion or blk != kHadamardBlockElems:
        raise ValueError(f"Invalid KISNV9VQ header: magic={magic!r} ver={ver} blk={blk}")
    off = 24
    cb_bytes = kVq4dCodebookSize * kVq4dDim * 4
    codebook = np.frombuffer(blob, dtype=np.float32, count=kVq4dCodebookSize * kVq4dDim, offset=off).reshape(
        kVq4dCodebookSize, kVq4dDim
    )
    off += cb_bytes
    nb = cols // blk
    sc = np.frombuffer(blob, dtype=np.float16, count=rows * nb, offset=off).astype(np.float32).reshape(rows, nb)
    off += rows * nb * 2
    n_codes = rows * (cols // kVq4dDim)
    codes = np.frombuffer(blob, dtype=np.uint8, count=n_codes, offset=off)
    z_rec = codebook[codes].reshape(rows, nb, blk)
    return (z_rec * sc[:, :, None]).reshape(rows, cols).astype(np.float32)


def _pack_dz_row_bits(idx_row: np.ndarray) -> bytes:
    """1 行分の Dead-Zone 記号インデックス (`0..6`) を MSB-first 完全接頭ビット列へパックする。"""
    out = bytearray()
    acc = 0
    nbits = 0
    lens = _kDzBitLengthsByIdx
    bits = _kDzCodeBitsByIdx
    for idx in idx_row.tolist():
        bl = lens[idx]
        acc = (acc << bl) | bits[idx]
        nbits += bl
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        out.append((acc << (8 - nbits)) & 0xFF)
    return bytes(out)


def _unpack_dz_row_bits(raw: bytes, cols: int) -> np.ndarray:
    """MSB-first 完全接頭ビット列から `cols` 個の Dead-Zone 記号インデックス (`0..6`) を復号する。"""
    out = np.empty(cols, dtype=np.uint8)
    pos = 0
    ones = 0
    # 符号木: 0 -> idx=3(lv 0); 10 -> idx=4(+1); 110 -> idx=2(-1); 1110 -> idx=5(+2);
    #         11110 -> idx=1(-2); 111110 -> idx=6(+3); 111111 -> idx=0(-3)
    term_map = (3, 4, 2, 5, 1, 6)
    for byte in raw:
        for shift in (7, 6, 5, 4, 3, 2, 1, 0):
            if pos >= cols:
                return out
            bit = (byte >> shift) & 1
            if bit == 0:
                out[pos] = term_map[ones]
                pos += 1
                ones = 0
            else:
                ones += 1
                if ones == 6:
                    out[pos] = 0  # level=-3 (111111)
                    pos += 1
                    ones = 0
    if pos != cols:
        raise ValueError(f"DeadZone bitstream truncated: decoded {pos} < {cols}")
    return out


def encode_matrix_deadzone7_vbr(
    w_f32: np.ndarray,
    *,
    scales: np.ndarray | None = None,
    delta: float = kDefaultDeadZoneDelta,
) -> tuple[bytes, V9EncodedStats]:
    """2D 重み行列を Dead-Zone 7 段階 VBR (0="ない" を 1 bit 明示) で実ビット列へパックする。

    バイナリレイアウト (`KISNV9DZ`):
      - Header (24 B): magic(8B) + version(u32) + rows(u32) + cols(u32) + block_size(u32)
      - Centroids (28 B): float32[7] (各レベル -3..+3 の最適代表値、level=0 は厳密 0.0)
      - Scales (`rows * nb * 2 B`): float16[rows, nb]
      - RowOffsets (`(rows + 1) * 4 B`): uint32[rows + 1] (各ニューロン行のビット列開始オフセット)
      - Bitstream (`RowOffsets[-1] B`): 接頭符号パック済み実バイト列
    """
    arr = np.asarray(w_f32, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % kHadamardBlockElems) != 0:
        raise ValueError(f"Expected 2D matrix with cols % {kHadamardBlockElems} == 0, got {arr.shape}")
    rows, cols = arr.shape
    nb = cols // kHadamardBlockElems
    sc = compute_h64_block_scales(arr) if scales is None else np.asarray(scales, dtype=np.float16).astype(np.float32)
    if sc.shape != (rows, nb):
        raise ValueError(f"scales shape {sc.shape} != {(rows, nb)}")

    wb = arr.reshape(rows, nb, kHadamardBlockElems)
    sb = np.maximum(sc[:, :, None], kMinBlockSigma)
    z = wb / sb
    k = np.clip(np.rint(z / float(delta)), kDeadZoneMinLevel, kDeadZoneMaxLevel).astype(np.int32)
    idx_mat = (k - kDeadZoneMinLevel).astype(np.uint8).reshape(rows, cols)

    centroids = np.zeros(kDeadZoneNumLevels, dtype=np.float32)
    hist = np.bincount(idx_mat.ravel(), minlength=kDeadZoneNumLevels).astype(np.float64)
    for lv in range(kDeadZoneMinLevel, kDeadZoneMaxLevel + 1):
        li = lv - kDeadZoneMinLevel
        if lv == 0:
            centroids[li] = 0.0
        elif hist[li] > 0:
            centroids[li] = float(np.mean(z[k == lv]))

    probs = hist[hist > 0] / float(idx_mat.size)
    ent_bpp = float(-np.sum(probs * np.log2(probs)))

    row_offsets = np.zeros(rows + 1, dtype=np.uint32)
    chunks: list[bytes] = []
    cur_off = 0
    for r in range(rows):
        packed = _pack_dz_row_bits(idx_mat[r])
        chunks.append(packed)
        cur_off += len(packed)
        row_offsets[r + 1] = cur_off
    bitstream = b"".join(chunks)

    header = struct.pack("<8sIIII", kV9DzMagic, kV9FormatVersion, rows, cols, kHadamardBlockElems)
    blob = (
        header
        + centroids.tobytes()
        + sc.astype(np.float16).tobytes()
        + row_offsets.tobytes()
        + bitstream
    )
    n_elems = rows * cols
    stats = V9EncodedStats(
        format_name=f"KISNV9DZ_d{delta:.2f}",
        rows=rows,
        cols=cols,
        payload_bytes=len(blob),
        code_only_bpp=8.0 * float(len(bitstream)) / float(n_elems),
        total_serialized_bpp=8.0 * float(len(blob)) / float(n_elems),
        shannon_entropy_bpp=ent_bpp,
    )
    return blob, stats


def decode_matrix_deadzone7_vbr(blob: bytes) -> np.ndarray:
    """`encode_matrix_deadzone7_vbr` の実ビット列を FP32 行列 `[rows, cols]` へ厳密復号する。"""
    if len(blob) < 24:
        raise ValueError("Truncated KISNV9DZ header")
    magic, ver, rows, cols, blk = struct.unpack_from("<8sIIII", blob, 0)
    if magic != kV9DzMagic or ver != kV9FormatVersion or blk != kHadamardBlockElems:
        raise ValueError(f"Invalid KISNV9DZ header: magic={magic!r} ver={ver} blk={blk}")
    off = 24
    centroids = np.frombuffer(blob, dtype=np.float32, count=kDeadZoneNumLevels, offset=off)
    off += kDeadZoneNumLevels * 4
    nb = cols // blk
    sc = np.frombuffer(blob, dtype=np.float16, count=rows * nb, offset=off).astype(np.float32).reshape(rows, nb)
    off += rows * nb * 2
    row_offsets = np.frombuffer(blob, dtype=np.uint32, count=rows + 1, offset=off)
    off += (rows + 1) * 4
    bitstream = memoryview(blob)[off:]

    idx_mat = np.empty((rows, cols), dtype=np.uint8)
    for r in range(rows):
        b0 = int(row_offsets[r])
        b1 = int(row_offsets[r + 1])
        idx_mat[r] = _unpack_dz_row_bits(bytes(bitstream[b0:b1]), cols)

    z_rec = centroids[idx_mat].reshape(rows, nb, blk)
    return (z_rec * sc[:, :, None]).reshape(rows, cols).astype(np.float32)
