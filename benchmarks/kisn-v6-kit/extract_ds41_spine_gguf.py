#!/usr/bin/env python3
"""KISNnoichigeki V6.1 — Pure-Python DS41 Spine-Only GGUF Extractor & Engram Manifest Builder.

責務 (Responsibility):
  - 44 分割の DeepSeek-V4.1 MXFP4 GGUF シャード（約 335 GiB）をバイナリ直接解析し、
    全メタデータ（split.* キーは単一ファイル化のため除外）と Spine テンソルのみを
    ビット完全一致で抽出した単一 GGUF（`ds41_spine_only.gguf`, 約 5.38 GiB）を生成する。
  - ルーティング MoE 重み (`ffn_{gate,up,down}_exps.weight`, 約 269 GiB; H64-VQ で代替) と
    巨大 Engram テーブル (`engram_embd.weight`, 約 60.4 GiB; リモート Engram サーバで代替) を除外し、
    Engram テーブルの正確なシャードパス・絶対ファイルオフセット・形状・量子化型・検証ハッシュを
    `ds41_engram_manifest.json` へ書き出す。
  - 外部 `gguf` パッケージの enum 制限（`GGML_TYPE_MXFP4 = 39` 等）に依存せず、
    GGUF v3 バイナリ仕様を直接解析し、各テンソルの計算バイト数と実オフセット差を全件照合する。

ここでは扱わないこと (Out of Scope):
  - 重みの再量子化・変換、推論実行、ネットワーク配信（`serve_engram_rows_v6.py` の責務）。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

# ---- GGUF v3 バイナリ仕様定数 ----
kGgufMagic = b"GGUF"
kGgufExpectedVersion = 3
kDefaultAlignmentBytes = 32
kCopyChunkBytes = 16 * 1024 * 1024  # 16 MiB ストリーミングコピー単位
kFingerprintSampleRows = 4

# GGUF メタデータ値型 ID
kGgufValUInt8 = 0
kGgufValInt8 = 1
kGgufValUInt16 = 2
kGgufValInt16 = 3
kGgufValUInt32 = 4
kGgufValInt32 = 5
kGgufValFloat32 = 6
kGgufValBool = 7
kGgufValString = 8
kGgufValArray = 9
kGgufValUInt64 = 10
kGgufValInt64 = 11
kGgufValFloat64 = 12

kFixedValSizesBytes: dict[int, int] = {
    kGgufValUInt8: 1,
    kGgufValInt8: 1,
    kGgufValUInt16: 2,
    kGgufValInt16: 2,
    kGgufValUInt32: 4,
    kGgufValInt32: 4,
    kGgufValFloat32: 4,
    kGgufValBool: 1,
    kGgufValUInt64: 8,
    kGgufValInt64: 8,
    kGgufValFloat64: 8,
}

# GGML 量子化型 -> (block_elements, block_bytes)
# ggml.h の enum ggml_type と完全一致。未知の型はシャード内オフセット差検証でフェイルクローズする。
kGgmlTypeTraits: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 64),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4 (32 E2M1 nibbles = 16 B + 1 B E8M0 scale)
}

kDropSplitMetaKeys = {"split.no", "split.count", "split.tensors.count"}


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def read_exact(f: Any, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Expected {n} bytes, got {len(buf)} at offset {f.tell()}")
    return buf


def read_gguf_string(f: Any) -> str:
    (slen,) = struct.unpack("<Q", read_exact(f, 8))
    return read_exact(f, slen).decode("utf-8")


def skip_and_capture_kv_value(f: Any, vtype: int) -> tuple[bytes, Any]:
    """KV 値の生バイト列を無変換でキャプチャし、必要に応じてスカラー値（alignment 等）も返す。"""
    if vtype in kFixedValSizesBytes:
        raw = read_exact(f, kFixedValSizesBytes[vtype])
        val: Any = None
        if vtype == kGgufValUInt32:
            (val,) = struct.unpack("<I", raw)
        elif vtype == kGgufValUInt64:
            (val,) = struct.unpack("<Q", raw)
        return raw, val
    if vtype == kGgufValString:
        len_raw = read_exact(f, 8)
        (slen,) = struct.unpack("<Q", len_raw)
        s_raw = read_exact(f, slen)
        return len_raw + s_raw, s_raw.decode("utf-8", errors="replace")
    if vtype == kGgufValArray:
        hdr_raw = read_exact(f, 12)
        elem_type, count = struct.unpack("<IQ", hdr_raw)
        chunks = [hdr_raw]
        if elem_type in kFixedValSizesBytes:
            chunks.append(read_exact(f, kFixedValSizesBytes[elem_type] * count))
        else:
            for _ in range(count):
                sub_raw, _ = skip_and_capture_kv_value(f, elem_type)
                chunks.append(sub_raw)
        return b"".join(chunks), None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def compute_tensor_nbytes(dims: list[int], ggml_type: int) -> tuple[int, int]:
    """(row_bytes, total_bytes) を計算する。ne[0] がブロック境界に整合することを検証する。"""
    if ggml_type not in kGgmlTypeTraits:
        raise ValueError(f"Unknown ggml_type={ggml_type}; add exact trait before extracting")
    block_elems, block_bytes = kGgmlTypeTraits[ggml_type]
    ne0 = dims[0]
    if ne0 % block_elems != 0:
        raise ValueError(f"ne[0]={ne0} not divisible by block_elems={block_elems} for ggml_type={ggml_type}")
    row_bytes = (ne0 // block_elems) * block_bytes
    n_rows_total = 1
    for d in dims[1:]:
        n_rows_total *= d
    return row_bytes, row_bytes * n_rows_total


def parse_gguf_shard(shard_path: str, capture_kv: bool) -> dict[str, Any]:
    """単一 GGUF シャードのヘッダと全テンソル記述子を読み取り、オフセット整合を検証する。"""
    real_path = os.path.realpath(shard_path)
    file_size = os.path.getsize(real_path)
    raw_kvs: list[tuple[str, int, bytes]] = []
    alignment = kDefaultAlignmentBytes

    with open(real_path, "rb") as f:
        magic = read_exact(f, 4)
        if magic != kGgufMagic:
            raise ValueError(f"Bad GGUF magic in {shard_path}: {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(f, 20))
        if version != kGgufExpectedVersion:
            raise ValueError(f"Expected GGUF v{kGgufExpectedVersion}, got v{version} in {shard_path}")

        for _ in range(n_kv):
            key = read_gguf_string(f)
            (vtype,) = struct.unpack("<I", read_exact(f, 4))
            val_raw, scalar_val = skip_and_capture_kv_value(f, vtype)
            if key == "general.alignment" and isinstance(scalar_val, int) and scalar_val > 0:
                alignment = scalar_val
            if capture_kv and key not in kDropSplitMetaKeys:
                raw_kvs.append((key, vtype, val_raw))

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", read_exact(f, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", read_exact(f, 8 * n_dims)))
            ggml_type, rel_offset = struct.unpack("<IQ", read_exact(f, 12))
            row_bytes, nbytes = compute_tensor_nbytes(dims, ggml_type)
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "rel_offset": rel_offset,
                    "row_bytes": row_bytes,
                    "nbytes": nbytes,
                    "shard_path": real_path,
                }
            )

        data_offset = align_up(f.tell(), alignment)

    # 計算バイト数とシャード内実レイアウトの厳密クロスチェック（破損・型誤認を即検出）
    by_off = sorted(tensors, key=lambda t: t["rel_offset"])
    for idx, t in enumerate(by_off):
        abs_off = data_offset + t["rel_offset"]
        t["abs_offset"] = abs_off
        end_off = abs_off + t["nbytes"]
        if end_off > file_size:
            raise ValueError(
                f"Tensor {t['name']} in {shard_path} overflows EOF: end={end_off} > file_size={file_size}"
            )
        if idx + 1 < len(by_off):
            next_abs = data_offset + by_off[idx + 1]["rel_offset"]
            aligned_end = align_up(end_off, alignment)
            if aligned_end != next_abs:
                raise ValueError(
                    f"Offset mismatch for {t['name']} in {shard_path}: "
                    f"aligned_end={aligned_end} != next_abs={next_abs} (nbytes={t['nbytes']})"
                )

    return {
        "shard_path": real_path,
        "alignment": alignment,
        "data_offset": data_offset,
        "raw_kvs": raw_kvs,
        "tensors": tensors,
    }


def is_excluded_moe_weight(name: str) -> bool:
    return (
        name.endswith("ffn_gate_exps.weight")
        or name.endswith("ffn_up_exps.weight")
        or name.endswith("ffn_down_exps.weight")
    )


def is_engram_table(name: str) -> bool:
    return "engram_embd.weight" in name


def fingerprint_engram_table(t: dict[str, Any]) -> dict[str, Any]:
    """Engram テーブル先頭・末尾サンプル行の SHA-256 を記録し、リモート配信側との一致検証に使う。"""
    n_rows = int(t["dims"][1])
    row_bytes = int(t["row_bytes"])
    abs_off = int(t["abs_offset"])
    sample_ids = sorted(
        set(list(range(min(kFingerprintSampleRows, n_rows))) + list(range(max(0, n_rows - kFingerprintSampleRows), n_rows)))
    )
    h = hashlib.sha256()
    with open(t["shard_path"], "rb") as f:
        for rid in sample_ids:
            f.seek(abs_off + rid * row_bytes)
            h.update(read_exact(f, row_bytes))
    return {"sample_row_ids": sample_ids, "sha256": h.hexdigest()}


def write_gguf_string(f: Any, text: str) -> None:
    enc = text.encode("utf-8")
    f.write(struct.pack("<Q", len(enc)))
    f.write(enc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract DS41 Spine-Only GGUF + Engram manifest from 44-shard GGUF.")
    ap.add_argument("--gguf-dir", required=True, help="Directory containing 44-shard GGUF files")
    ap.add_argument("--out-spine", required=True, help="Output single-file spine GGUF path (~5.38 GiB)")
    ap.add_argument("--out-manifest", required=True, help="Output Engram manifest JSON path")
    ap.add_argument("--dry-run", action="store_true", help="Audit shards and print sizes without writing spine GGUF")
    args = ap.parse_args()

    t0 = time.perf_counter()
    shards = sorted(glob.glob(os.path.join(args.gguf_dir, "*.gguf")))
    if not shards:
        raise SystemExit(f"No .gguf files found in {args.gguf_dir}")

    print(f"[SPINE-EXTRACT] Scanning {len(shards)} GGUF shards in {args.gguf_dir}...", flush=True)
    master_kvs: list[tuple[str, int, bytes]] = []
    alignment = kDefaultAlignmentBytes
    spine_tensors: list[dict[str, Any]] = []
    engram_tables: list[dict[str, Any]] = []
    skipped_moe_bytes = 0
    skipped_moe_count = 0

    for idx, sp in enumerate(shards):
        parsed = parse_gguf_shard(sp, capture_kv=(idx == 0))
        if idx == 0:
            master_kvs = parsed["raw_kvs"]
            alignment = parsed["alignment"]
        for t in parsed["tensors"]:
            if is_engram_table(t["name"]):
                engram_tables.append(t)
            elif is_excluded_moe_weight(t["name"]):
                skipped_moe_bytes += t["nbytes"]
                skipped_moe_count += 1
            else:
                spine_tensors.append(t)

    spine_bytes = sum(t["nbytes"] for t in spine_tensors)
    engram_bytes = sum(t["nbytes"] for t in engram_tables)
    print(
        f"[SPINE-EXTRACT] Audit PASSED (all tensor offsets verified):\n"
        f"  alignment      : {alignment} B\n"
        f"  metadata KVs   : {len(master_kvs)} (split.* stripped)\n"
        f"  spine tensors  : {len(spine_tensors)} ({spine_bytes / 1024**3:.3f} GiB)\n"
        f"  skipped MoE    : {skipped_moe_count} ({skipped_moe_bytes / 1024**3:.3f} GiB)\n"
        f"  engram tables  : {len(engram_tables)} ({engram_bytes / 1024**3:.3f} GiB)",
        flush=True,
    )

    # Engram テーブルを層番号順 (blk.N.engram_embd.weight) に並べてマニフェスト構築
    def layer_num_of(name: str) -> int:
        parts = name.split(".")
        return int(parts[1]) if len(parts) >= 2 and parts[0] == "blk" and parts[1].isdigit() else 9999

    engram_tables.sort(key=lambda t: layer_num_of(t["name"]))
    manifest_entries: list[dict[str, Any]] = []
    for eg_idx, et in enumerate(engram_tables):
        fp = fingerprint_engram_table(et)
        entry = {
            "eg_index": eg_idx,
            "layer_idx": layer_num_of(et["name"]),
            "name": et["name"],
            "shard_path": et["shard_path"],
            "abs_offset": int(et["abs_offset"]),
            "ggml_type": int(et["ggml_type"]),
            "key_len": int(et["dims"][0]),
            "n_rows": int(et["dims"][1]),
            "row_bytes": int(et["row_bytes"]),
            "total_bytes": int(et["nbytes"]),
            "fingerprint": fp,
        }
        manifest_entries.append(entry)
        print(
            f"  engram[{eg_idx}] {entry['name']}: type={entry['ggml_type']} "
            f"key_len={entry['key_len']} n_rows={entry['n_rows']} row_bytes={entry['row_bytes']} "
            f"off={entry['abs_offset']} sha256={fp['sha256'][:12]}...",
            flush=True,
        )

    manifest = {
        "format": "kisn_v6_engram_manifest_v1",
        "source_gguf_dir": os.path.realpath(args.gguf_dir),
        "n_shards": len(shards),
        "alignment": alignment,
        "spine_tensor_count": len(spine_tensors),
        "spine_payload_bytes": spine_bytes,
        "engram_tables": manifest_entries,
    }
    Path(args.out_manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[SPINE-EXTRACT] Wrote Engram manifest: {args.out_manifest}", flush=True)

    if args.dry_run:
        print(f"[SPINE-EXTRACT] Dry-run complete in {time.perf_counter() - t0:.2f}s", flush=True)
        return

    # 出力テンソル相対オフセットを計算
    cur_rel = 0
    for t in spine_tensors:
        t["out_rel_offset"] = cur_rel
        cur_rel = align_up(cur_rel + t["nbytes"], alignment)

    out_path = Path(args.out_spine)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".gguf.tmp")

    with open(tmp_path, "wb") as out_f:
        out_f.write(kGgufMagic)
        out_f.write(struct.pack("<IQQ", kGgufExpectedVersion, len(spine_tensors), len(master_kvs)))
        for key, vtype, val_raw in master_kvs:
            write_gguf_string(out_f, key)
            out_f.write(struct.pack("<I", vtype))
            out_f.write(val_raw)
        for t in spine_tensors:
            write_gguf_string(out_f, t["name"])
            dims = t["dims"]
            out_f.write(struct.pack("<I", len(dims)))
            out_f.write(struct.pack(f"<{len(dims)}Q", *dims))
            out_f.write(struct.pack("<IQ", t["ggml_type"], t["out_rel_offset"]))

        hdr_end = out_f.tell()
        data_start = align_up(hdr_end, alignment)
        if data_start > hdr_end:
            out_f.write(b"\x00" * (data_start - hdr_end))

        # シャードごとにオープンをキャッシュしてコピー
        open_shards: dict[str, Any] = {}
        written_bytes = 0
        try:
            for idx, t in enumerate(spine_tensors):
                expected_pos = data_start + t["out_rel_offset"]
                cur_pos = out_f.tell()
                if expected_pos > cur_pos:
                    out_f.write(b"\x00" * (expected_pos - cur_pos))
                elif expected_pos != cur_pos:
                    raise RuntimeError(f"Output offset drift at {t['name']}: {cur_pos} != {expected_pos}")

                sp = t["shard_path"]
                if sp not in open_shards:
                    open_shards[sp] = open(sp, "rb")
                src_f = open_shards[sp]
                src_f.seek(t["abs_offset"])
                remaining = t["nbytes"]
                while remaining > 0:
                    chunk = src_f.read(min(kCopyChunkBytes, remaining))
                    if not chunk:
                        raise EOFError(f"Short read while copying {t['name']} from {sp}")
                    out_f.write(chunk)
                    remaining -= len(chunk)
                written_bytes += t["nbytes"]
                if (idx + 1) % 200 == 0 or (idx + 1) == len(spine_tensors):
                    print(
                        f"  copied {idx + 1}/{len(spine_tensors)} tensors "
                        f"({written_bytes / 1024**3:.3f} GiB)...",
                        flush=True,
                    )
        finally:
            for fh in open_shards.values():
                fh.close()

    os.replace(tmp_path, out_path)
    # 書き出した単一ファイル自身を再パースしてヘッダ・オフセット完全性を自己検証
    verify = parse_gguf_shard(str(out_path), capture_kv=False)
    if len(verify["tensors"]) != len(spine_tensors):
        raise RuntimeError(f"Self-verify tensor count mismatch: {len(verify['tensors'])} != {len(spine_tensors)}")
    dt = time.perf_counter() - t0
    print(
        f"[SPINE-EXTRACT] SUCCESS & SELF-VERIFIED: {out_path} "
        f"({os.path.getsize(out_path) / 1024**3:.3f} GiB, {len(spine_tensors)} tensors) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
