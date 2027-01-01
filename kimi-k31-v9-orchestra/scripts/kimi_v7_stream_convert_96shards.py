#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""KISNnoichigeki V9.2 — Kimi-K3.1-Pro (2.78T) 96-Shard Streaming Converter & Spine Extractor.

責務 (Responsibility):
  - NVIDIA 公式 `nvidia/Kimi-K3.1-Pro-NVFP4` 全 96 シャード (1,494.89 GiB) を
    ストレージ空き容量を溢れさせずに逐次（またはローカル配置済みシャードからオフラインで）変換する:
      1) 空き容量安全ガード (`--min-free-gb`, 既定 150 GiB + 36 GiB 一時余裕) を各シャード開始前に検証
      2) `--reuse-dir` に既存シャードがあればダウンロードせず再利用（絶対に削除しない）。
         無い場合のみ 1 シャードずつ `curl -C -` でレジューム取得し、HF API 厳密バイト長を照合
      3) ルーティング MoE 以外の全 Spine テンソル (Dense L0 / KDA / DSA / Latent 射影 /
         Shared Expert MXFP8 / Router / AttnRes / Emb / LM Head) をビット無変換で
         `spine/*.safetensors` へ抽出し SHA256 で検証
      4) MoE 層 (Layer 1..92, 各 896 experts) を `kimi_v7_pack_converter` (CPU OpenMP) で
         Base 2-bit H64-SQ2 (`KISNV7S2`, 7.757 GiB/層) + Fine 2-bit Nested H64-SQ4
         (`KISNV7R2`, 6.891 GiB/層) へ変換し、実 SiTU-GLU MoE 出力コサイン検証 PASS を確認
      5) チェックポイント (`checkpoint.json`) を fsync 永続化した後にのみ、一時ダウンロード済み
         16.2 GiB 生シャードを削除する（`--reuse-dir` 内原本や `--keep-raw-shards` は削除しない）
  - `--dry-run` により、全 96 シャード実行時のディスク残量推移を事前検証できる。

ここでは扱わないこと (Out of Scope):
  - 推論実行 (`kimi_nozo_server.py` / CUDA エンジンが担当)。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

# ---- Kimi-K3.1-Pro (2.78T) モデル・ストレージ安全定数（単位付き） ----
kHfRepoId = "nvidia/Kimi-K3.1-Pro-NVFP4"
kHfTreeApiUrl = f"https://huggingface.co/api/models/{kHfRepoId}/tree/main?limit=200"
kHfResolveBaseUrl = f"https://huggingface.co/{kHfRepoId}/resolve/main"

kScriptRootDir = Path(__file__).resolve().parent.parent
kDefaultConverterBin = kScriptRootDir / "build" / "kimi_v7_pack_converter"

kTotalShards = 96
kExpertsPerMoeLayer = 896
kHeaderBytes = 64
kSq2ExpertStrideBytes = 9_295_872
kFineExpertStrideBytes = 8_257_536
kExpectedSq2LayerBytes = kHeaderBytes + kExpertsPerMoeLayer * kSq2ExpertStrideBytes    # 8,329,101,376 B (~7.757 GiB)
kExpectedFineLayerBytes = kHeaderBytes + kExpertsPerMoeLayer * kFineExpertStrideBytes  # 7,398,752,320 B (~6.891 GiB)

# ディスク溢れ防止安全下限 (bytes)
kMinFreeDiskFloorBytes = 150 * (1024**3)       # 150 GiB 絶対維持フロア
kTransientScratchBytes = 36 * (1024**3)        # Raw 16.2 GiB + 変換 .tmp 15 GiB + 余裕
kCopyChunkBytes = 16 * 1024 * 1024             # 16 MiB ストリーミング I/O 単位

# 変換品質の最低合格ライン (未達時は元シャード削除禁止・異常停止)
kMinVerifiedHybrid256Cos = 0.90
kMinVerifiedW1Sq4Cos = 0.990

kLayerExpertRe = re.compile(r"layers\.(\d+)\.(?:block_sparse_moe|mlp)\.experts\.(\d+)\.")
kLayerRe = re.compile(r"layers\.(\d+)\.")


def build_hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "kimi-v9-stream-converter/1.0"}
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_or_load_index_json(index_path: Path) -> Path:
    """model.safetensors.index.json が未配置の場合は HF から自動取得する。"""
    if index_path.exists() and index_path.stat().st_size > 0:
        return index_path
    url = f"{kHfResolveBaseUrl}/model.safetensors.index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=build_hf_headers())
    print(f"[META] Downloading model.safetensors.index.json -> {index_path}", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    tmp = index_path.with_suffix(".json.tmp")
    tmp.write_bytes(raw)
    tmp.replace(index_path)
    return index_path


def fetch_or_load_hf_sizes(cache_path: Path, reuse_dir: Path | None) -> dict[str, int]:
    """HF API（または既存ローカルシャード群）から全 96 シャードの厳密バイト長を取得する。"""
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) >= kTotalShards:
            return {str(k): int(v) for k, v in data.items()}
    if reuse_dir is not None and reuse_dir.is_dir():
        local_sizes = {
            p.name: p.stat().st_size
            for p in sorted(reuse_dir.glob("model-*-of-000096.safetensors"))
        }
        if len(local_sizes) == kTotalShards:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(local_sizes, indent=2, sort_keys=True), encoding="utf-8")
            return local_sizes
    req = urllib.request.Request(kHfTreeApiUrl, headers=build_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        tree = json.loads(resp.read().decode("utf-8"))
    sizes = {
        str(item["path"]): int(item["size"])
        for item in tree
        if item.get("type") == "file" and str(item.get("path", "")).endswith(".safetensors")
    }
    if len(sizes) != kTotalShards:
        raise RuntimeError(f"Expected {kTotalShards} safetensors shards on HF, found {len(sizes)}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(sizes, indent=2, sort_keys=True), encoding="utf-8")
    return sizes


def classify_shards(index_json: Path) -> dict[str, dict[str, Any]]:
    """model.safetensors.index.json から各シャードの種別 (dense/moe/global/vision) と担当層を確定する。"""
    idx = json.loads(index_json.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    by_shard: dict[str, dict[str, Any]] = {}
    for key, shard_name in wm.items():
        info = by_shard.setdefault(
            shard_name,
            {"shard": shard_name, "layers": set(), "expert_count": 0, "spine_keys": [], "kind": "unknown"},
        )
        m_exp = kLayerExpertRe.search(key)
        if m_exp:
            info["layers"].add(int(m_exp.group(1)))
            info["expert_count"] += 1
        else:
            info["spine_keys"].append(key)
            m_l = kLayerRe.search(key)
            if m_l:
                info["layers"].add(int(m_l.group(1)))

    out: dict[str, dict[str, Any]] = {}
    for sh, info in sorted(by_shard.items()):
        layers = sorted(info["layers"])
        if info["expert_count"] > 0:
            if len(layers) != 1:
                raise RuntimeError(f"Shard {sh} spans multiple MoE layers: {layers}")
            kind = "moe"
            layer_id = layers[0]
        elif layers == [0]:
            kind = "dense_l0"
            layer_id = 0
        elif any("vision_tower" in k or "mm_projector" in k for k in info["spine_keys"]):
            kind = "vision"
            layer_id = -2
        else:
            kind = "global_spine"
            layer_id = -1
        out[sh] = {
            "shard": sh,
            "kind": kind,
            "layer_id": layer_id,
            "n_expert_tensors": info["expert_count"],
            "n_spine_tensors": len(info["spine_keys"]),
        }
    return out


def build_execution_order(
    shard_meta: dict[str, dict[str, Any]],
    order_mode: str,
    include_vision: bool,
    only_shards: set[str] | None,
) -> list[dict[str, Any]]:
    """処理順序を確定する。prototype-first は Global -> L0 -> L1 -> L2 -> L3(初DSA) -> L4..92。"""
    items = list(shard_meta.values())
    if not include_vision:
        items = [x for x in items if x["kind"] != "vision"]
    if only_shards is not None:
        items = [x for x in items if x["shard"] in only_shards]

    if order_mode == "sequential":
        items.sort(key=lambda x: x["shard"])
        return items

    def proto_priority(x: dict[str, Any]) -> tuple[int, int, str]:
        if x["kind"] == "global_spine":
            return (0, 0, x["shard"])
        if x["kind"] == "dense_l0":
            return (1, 0, x["shard"])
        if x["kind"] == "moe":
            return (2, int(x["layer_id"]), x["shard"])
        return (3, 0, x["shard"])

    items.sort(key=proto_priority)
    return items


def load_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))
    return {"model": kHfRepoId, "mode": "progressive-h64sq4", "completed_shards": {}}


def save_checkpoint_atomic(ckpt_path: Path, data: dict[str, Any]) -> None:
    """チェックポイントを .tmp へ書き fsync してから原子的リネームする。"""
    tmp = ckpt_path.with_suffix(".json.tmp")
    raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(ckpt_path)


def check_free_space_guard(target_dir: Path, required_bytes: int, min_free_bytes: int) -> int:
    """空き容量が安全フロア + 必要作業領域を下回る場合は例外で停止する。"""
    free_b = shutil.disk_usage(target_dir).free
    if free_b < min_free_bytes + required_bytes:
        raise RuntimeError(
            f"[DISK GUARD] Refusing to proceed: free={free_b / 1024**3:.2f} GiB < "
            f"floor({min_free_bytes / 1024**3:.1f}) + req({required_bytes / 1024**3:.1f}) GiB"
        )
    return free_b


def download_shard_resumable(shard_name: str, expected_bytes: int, dest_path: Path) -> None:
    """HF から単一シャードを curl レジューム取得し、厳密バイト長を照合して確定する。"""
    if dest_path.exists() and dest_path.stat().st_size == expected_bytes:
        return
    part_path = dest_path.with_suffix(".safetensors.part")
    url = f"{kHfResolveBaseUrl}/{shard_name}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-fSL",
        "-C", "-",
        "--retry", "8",
        "--retry-delay", "3",
        "--connect-timeout", "20",
    ]
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        cmd.extend(["-H", f"Authorization: Bearer {token}"])
    cmd.extend(["-o", str(part_path), url])
    print(f"[DL] Fetching {shard_name} ({expected_bytes / 1024**3:.2f} GiB) -> {part_path}", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    got = part_path.stat().st_size
    if got != expected_bytes:
        raise RuntimeError(f"Downloaded size mismatch for {shard_name}: got {got}, expected {expected_bytes}")
    part_path.replace(dest_path)
    dt = max(1e-3, time.monotonic() - t0)
    print(f"[DL] Verified {shard_name} in {dt:.1f}s ({(got / 1024**2) / dt:.1f} MiB/s)", flush=True)


def extract_spine_safetensors(
    raw_shard_path: Path,
    out_spine_path: Path,
) -> dict[str, Any]:
    """生シャードから非 routed-expert テンソルのみをビット完全一致で safetensors 抽出し SHA256 検証する。"""
    out_spine_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_spine_path.with_suffix(".safetensors.tmp")

    with raw_shard_path.open("rb") as f_in:
        hdr_len = struct.unpack("<Q", f_in.read(8))[0]
        raw_hdr = json.loads(f_in.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        spine_items: list[tuple[str, dict[str, Any]]] = []
        for k, meta in sorted(raw_hdr.items()):
            if k == "__metadata__":
                continue
            if ".experts." in k:
                continue
            spine_items.append((k, meta))

        if not spine_items:
            raise RuntimeError(f"No Spine tensors found in {raw_shard_path}")

        new_hdr: dict[str, Any] = {
            "__metadata__": {
                "source_shard": raw_shard_path.name,
                "extractor": "kimi_v7_stream_convert_96shards.py",
                "lossless_bit_exact": "true",
            }
        }
        cur_off = 0
        copy_plan: list[tuple[str, int, int, str, list[int]]] = []
        for k, meta in spine_items:
            beg, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = end - beg
            new_hdr[k] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "data_offsets": [cur_off, cur_off + nbytes],
            }
            copy_plan.append((k, beg, nbytes, meta["dtype"], meta["shape"]))
            cur_off += nbytes

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        # safetensors ヘッダを 8 バイト境界パディング
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad

        tensor_manifest: dict[str, Any] = {}
        with mmap.mmap(f_in.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            with tmp_path.open("wb") as f_out:
                f_out.write(struct.pack("<Q", len(hdr_bytes)))
                f_out.write(hdr_bytes)
                for k, beg, nbytes, dtype_str, shape in copy_plan:
                    h = hashlib.sha256()
                    written = 0
                    while written < nbytes:
                        take = min(kCopyChunkBytes, nbytes - written)
                        chunk = mm[data_base + beg + written : data_base + beg + written + take]
                        f_out.write(chunk)
                        h.update(chunk)
                        written += take
                    tensor_manifest[k] = {
                        "file": out_spine_path.name,
                        "dtype": dtype_str,
                        "shape": shape,
                        "nbytes": nbytes,
                        "sha256": h.hexdigest(),
                    }
                f_out.flush()
                os.fsync(f_out.fileno())

        # 書き出した .tmp のサイズと全テンソル SHA256 を再読込照合
        expected_total = 8 + len(hdr_bytes) + cur_off
        actual_total = tmp_path.stat().st_size
        if actual_total != expected_total:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Spine size mismatch on {tmp_path}: {actual_total} != {expected_total}")

        with tmp_path.open("rb") as f_ver:
            v_hlen = struct.unpack("<Q", f_ver.read(8))[0]
            v_hdr = json.loads(f_ver.read(v_hlen).decode("utf-8"))
            v_base = 8 + v_hlen
            with mmap.mmap(f_ver.fileno(), 0, access=mmap.ACCESS_READ) as vmm:
                for k, meta in tensor_manifest.items():
                    vbeg, vend = v_hdr[k]["data_offsets"]
                    vh = hashlib.sha256()
                    pos = 0
                    sz = vend - vbeg
                    while pos < sz:
                        take = min(kCopyChunkBytes, sz - pos)
                        vh.update(vmm[v_base + vbeg + pos : v_base + vbeg + pos + take])
                        pos += take
                    if vh.hexdigest() != meta["sha256"]:
                        raise RuntimeError(f"Spine SHA256 mismatch after write for {k}")

    tmp_path.replace(out_spine_path)
    return {
        "spine_file": str(out_spine_path),
        "spine_bytes": actual_total,
        "n_tensors": len(tensor_manifest),
        "tensors": tensor_manifest,
    }


def main() -> int:
    default_out = os.environ.get("KIMI_STORE_DIR", "").strip()
    ap = argparse.ArgumentParser(
        description="Kimi-K3.1-Pro (2.78T) V9.2 96-Shard Streaming NVFP4 -> H64-SQ2 + Nested H64-SQ4 Converter"
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=Path(default_out) if default_out else None,
        help="Output store directory (or set KIMI_STORE_DIR env var)",
    )
    ap.add_argument(
        "--reuse-dir",
        type=Path,
        default=None,
        help="Optional local dir containing pre-downloaded nvidia/Kimi-K3.1-Pro-NVFP4 shards (never deleted)",
    )
    ap.add_argument(
        "--index-json",
        type=Path,
        default=None,
        help="Path to model.safetensors.index.json (auto-located in --reuse-dir or downloaded from HF if omitted)",
    )
    ap.add_argument("--converter-bin", type=Path, default=kDefaultConverterBin)
    ap.add_argument("--order", choices=("prototype-first", "sequential"), default="prototype-first")
    ap.add_argument("--include-vision", action="store_true")
    ap.add_argument("--only-shards", default="", help="Comma-separated shard indices (1..96), e.g. 94,1,2,3,4")
    ap.add_argument("--keep-raw-shards", default="", help="Comma-separated shard indices (1..96) to never delete")
    ap.add_argument("--min-free-gb", type=float, default=150.0, help="Safety free-disk floor in GiB (default: 150)")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) - 2), help="CPU OpenMP threads for converter")
    ap.add_argument("--dry-run", action="store_true", help="Print full 96-shard plan and disk headroom trajectory without downloading")
    args = ap.parse_args()

    if args.out_root is None:
        ap.error("--out-root (or KIMI_STORE_DIR env var) is required.")

    out_root: Path = args.out_root
    min_free_bytes = int(args.min_free_gb * (1024**3))
    spine_dir = out_root / "spine"
    moe_dir = out_root / "moe"
    raw_dir = out_root / "raw_staging"
    rep_dir = out_root / "reports"
    ckpt_path = out_root / "checkpoint.json"
    spine_index_path = spine_dir / "spine_index.json"
    hf_sizes_cache = out_root / "hf_shard_sizes.json"

    if args.index_json is not None:
        index_json = args.index_json
    elif args.reuse_dir is not None and (args.reuse_dir / "model.safetensors.index.json").exists():
        index_json = args.reuse_dir / "model.safetensors.index.json"
    else:
        index_json = fetch_or_load_index_json(out_root / "model.safetensors.index.json")

    hf_sizes = fetch_or_load_hf_sizes(hf_sizes_cache, args.reuse_dir)
    shard_meta = classify_shards(index_json)

    only_set: set[str] | None = None
    if args.only_shards.strip():
        only_set = {f"model-{int(x.strip()):05d}-of-000096.safetensors" for x in args.only_shards.split(",") if x.strip()}
    keep_set = {f"model-{int(x.strip()):05d}-of-000096.safetensors" for x in args.keep_raw_shards.split(",") if x.strip()}

    plan = build_execution_order(shard_meta, args.order, args.include_vision, only_set)
    ckpt = load_checkpoint(ckpt_path) if ckpt_path.exists() else {"model": kHfRepoId, "mode": "progressive-h64sq4", "completed_shards": {}}

    # Dry-run: 全シャードの容量シミュレーションと溢れチェック
    usage_path = out_root if out_root.exists() else out_root.parent
    while not usage_path.exists() and usage_path != usage_path.parent:
        usage_path = usage_path.parent
    cur_free = shutil.disk_usage(usage_path).free
    if args.dry_run:
        sim_free = cur_free
        min_free = sim_free
        tot_out = 0
        tot_dl = 0
        print(f"=== KIMI-K3.1 V9.2 STREAMING CONVERSION DRY-RUN ({len(plan)} shards, order={args.order}) ===")
        print(f"Current free on {usage_path}: {cur_free / 1024**3:.2f} GiB | Safety floor: {min_free_bytes / 1024**3:.1f} GiB")
        for idx_i, item in enumerate(plan, 1):
            sh = item["shard"]
            raw_b = hf_sizes[sh]
            done = sh in ckpt["completed_shards"] and ckpt["completed_shards"][sh].get("verified", False)
            if done:
                continue
            if item["kind"] == "moe":
                out_b = int(0.68 * 1024**3) + kExpectedSq2LayerBytes + kExpectedFineLayerBytes
                peak_need = raw_b + out_b
            else:
                out_b = raw_b
                peak_need = raw_b + out_b
            reused = args.reuse_dir is not None and (args.reuse_dir / sh).exists()
            if not reused:
                tot_dl += raw_b
            peak_free = sim_free - (out_b if reused else peak_need)
            min_free = min(min_free, peak_free)
            sim_free -= out_b
            tot_out += out_b
            if idx_i <= 6 or idx_i > len(plan) - 3:
                print(
                    f"  [{idx_i:2d}/{len(plan)}] {sh} ({item['kind']:12s} L={item['layer_id']:2d}) | "
                    f"raw={raw_b/1024**3:5.2f} GiB -> out={out_b/1024**3:5.2f} GiB | "
                    f"peak_free={peak_free/1024**3:7.2f} GiB | end_free={sim_free/1024**3:7.2f} GiB"
                )
        verdict = "SAFE (ZERO OVERFLOW)" if min_free >= min_free_bytes else "OVERFLOW RISK!"
        print(
            f"Summary: total_dl={tot_dl/1024**3:.2f} GiB | total_out={tot_out/1024**3:.2f} GiB | "
            f"min_peak_free={min_free/1024**3:.2f} GiB | final_free={sim_free/1024**3:.2f} GiB -> {verdict}"
        )
        return 0 if min_free >= min_free_bytes else 2

    if not args.converter_bin.exists():
        raise FileNotFoundError(f"Converter binary not found: {args.converter_bin} (run 'make all' first)")

    for d in (spine_dir, moe_dir, raw_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)
    spine_index: dict[str, Any] = (
        json.loads(spine_index_path.read_text(encoding="utf-8")) if spine_index_path.exists() else {"tensors": {}, "shards": {}}
    )

    for idx_i, item in enumerate(plan, 1):
        sh = item["shard"]
        kind = item["kind"]
        layer_id = int(item["layer_id"])
        expected_raw_b = hf_sizes[sh]

        prev = ckpt["completed_shards"].get(sh)
        if prev and prev.get("verified", False):
            print(f"[SKIP] [{idx_i}/{len(plan)}] {sh} already verified.", flush=True)
            continue

        print(f"\n=== [{idx_i}/{len(plan)}] Processing {sh} (kind={kind}, layer={layer_id}) ===", flush=True)
        # 1) 空き容量ガード
        free_now = check_free_space_guard(out_root, kTransientScratchBytes, min_free_bytes)
        print(f"[GUARD] Free disk on {out_root}: {free_now / 1024**3:.2f} GiB (OK)", flush=True)

        # 2) 生シャード取得（既存 reuse-dir にあればダウンロードせず再利用し、絶対に消さない）
        reused_path = (args.reuse_dir / sh) if args.reuse_dir is not None else None
        is_reused = reused_path is not None and reused_path.exists() and reused_path.stat().st_size == expected_raw_b
        if is_reused:
            raw_path = reused_path
            print(f"[REUSE] Using existing raw shard (protected): {raw_path}", flush=True)
        else:
            raw_path = raw_dir / sh
            download_shard_resumable(sh, expected_raw_b, raw_path)

        # 3) Spine 無変換抽出 + SHA256 検証
        if kind == "global_spine":
            spine_out = spine_dir / "global_spine.safetensors"
        elif kind == "vision":
            spine_out = spine_dir / f"vision_{sh}"
        else:
            spine_out = spine_dir / f"layer_{layer_id:02d}_spine.safetensors"

        t_sp = time.monotonic()
        sp_res = extract_spine_safetensors(raw_path, spine_out)
        print(
            f"[SPINE] Extracted {sp_res['n_tensors']} tensors ({sp_res['spine_bytes']/1024**2:.2f} MiB) "
            f"with SHA256 PASS in {time.monotonic() - t_sp:.1f}s -> {spine_out.name}",
            flush=True,
        )
        spine_index["tensors"].update(sp_res["tensors"])
        spine_index["shards"][sh] = {
            "kind": kind,
            "layer_id": layer_id,
            "spine_file": spine_out.name,
            "spine_bytes": sp_res["spine_bytes"],
            "n_tensors": sp_res["n_tensors"],
        }

        # 4) MoE 層の場合は C++ OpenMP コンバータで H64-SQ2 + Nested H64-SQ4 変換＆実 cos 検証
        moe_record: dict[str, Any] = {}
        if kind == "moe":
            sq2_out = moe_dir / f"layer_{layer_id:02d}_h64sq2.bin"
            fine_out = moe_dir / f"layer_{layer_id:02d}_h64sq4_fine.bin"
            rep_out = rep_dir / f"layer_{layer_id:02d}_report.json"
            cmd = [
                str(args.converter_bin),
                "--shard", str(raw_path),
                "--layer", str(layer_id),
                "--n-experts", str(kExpertsPerMoeLayer),
                "--out-sq2", str(sq2_out),
                "--out-fine", str(fine_out),
                "--threads", str(args.threads),
                "--report-json", str(rep_out),
            ]
            print(f"[MOE] Running C++ OpenMP converter on Layer {layer_id} (896 experts, {args.threads}T)...", flush=True)
            subprocess.run(cmd, check=True)

            rep = json.loads(rep_out.read_text(encoding="utf-8"))
            if not rep.get("verified", False):
                raise RuntimeError(f"Converter report not verified for Layer {layer_id}")
            if sq2_out.stat().st_size != kExpectedSq2LayerBytes:
                raise RuntimeError(f"SQ2 size mismatch on {sq2_out}")
            if fine_out.stat().st_size != kExpectedFineLayerBytes:
                raise RuntimeError(f"Fine size mismatch on {fine_out}")
            if float(rep["hybrid_256_nested_sq4_delta_cos"]) < kMinVerifiedHybrid256Cos:
                raise RuntimeError(f"Hybrid SQ4 cos too low on Layer {layer_id}: {rep}")
            if float(rep["w1_nested_sq4_weight_cos"]) < kMinVerifiedW1Sq4Cos:
                raise RuntimeError(f"W1 SQ4 weight cos too low on Layer {layer_id}: {rep}")
            moe_record = rep

        # 5) Spine インデックスおよびチェックポイントを fsync 永続化
        save_checkpoint_atomic(spine_index_path, spine_index)
        ckpt["completed_shards"][sh] = {
            "kind": kind,
            "layer_id": layer_id,
            "spine_file": spine_out.name,
            "spine_bytes": sp_res["spine_bytes"],
            "moe_report": moe_record,
            "verified": True,
            "completed_at_unix": round(time.time(), 2),
        }
        save_checkpoint_atomic(ckpt_path, ckpt)

        # 6) 全検証・永続化 PASS 後にのみ、一時ダウンロードした生シャードを削除
        if (not is_reused) and (sh not in keep_set) and raw_path.exists():
            raw_path.unlink()
            print(f"[CLEAN] Verified & deleted temporary raw shard {raw_path.name}", flush=True)
        else:
            print(f"[KEEP] Preserved raw shard {raw_path}", flush=True)

    print(f"\n[DONE] Completed {len(plan)} scheduled shards. Free disk: {shutil.disk_usage(out_root).free / 1024**3:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
