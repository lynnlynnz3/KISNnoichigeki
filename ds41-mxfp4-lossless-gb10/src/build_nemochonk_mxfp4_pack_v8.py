#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
===============================================================================
KISNnoichigeki V8 — NemoChonk-Flash-422B-A24B Native MXFP4 Exact-Pack Builder
===============================================================================
責務 (Responsibility):
  - Orchestra SSD RAID (`/mnt/nvme0/nemochonk-flash-422b`) 上の公式 safetensors から、
    36 個のインターリーブ MoE 層 (512 experts/層, 11,698,176 B = 2856 x 4 KiB 整列)
    を **一切再量子化せず 100% ビット完全無改変のまま** `hot-LL.bin` へパックする。
  - 生成先も必ず Orchestra SSD RAID (`/mnt/nvme0/nemochonk_v8_pack`) とし、
    GB10 ローカル SSD は 0 B 使用。
  - 同時に 36 層すべての実ルータ (`layers.L.gate.weight` BF16 + `router_biases` F32) を
    `'ZR72'` バイナリ (`/mnt/nvme0/nemochonk_exact_routers.bin`) へ抽出する。
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

kSrcDir = Path("/mnt/nvme0/nemochonk-flash-422b")
kOutDir = Path("/mnt/nvme0/nemochonk_v8_pack")
kRoutersOut = Path("/mnt/nvme0/nemochonk_exact_routers.bin")
kExpBytes = 11698176  # 5505024 + 344064 + 5505024 + 344064 = exact multiple of 4096!
kNumExperts = 512


def pack_one_layer(args: tuple[int, int, Path, Path, dict[str, str]]) -> tuple[int, int, float, int]:
    meg_il, out_il, src_dir, out_dir, weight_map = args
    t0 = time.perf_counter()
    out_file = out_dir / f"hot-{out_il:02d}.bin"
    # Group needed shards for this layer
    headers: dict[str, tuple[int, dict]] = {}
    fps: dict[str, object] = {}

    def read_raw(key: str) -> bytes:
        sf = weight_map[key]
        if sf not in headers:
            fp = open(src_dir / sf, "rb")
            hl = struct.unpack("<Q", fp.read(8))[0]
            headers[sf] = (8 + hl, json.loads(fp.read(hl)))
            fps[sf] = fp
        base, h = headers[sf]
        off0, off1 = h[key]["data_offsets"]
        fp = fps[sf]
        fp.seek(base + off0)
        return fp.read(off1 - off0)

    try:
        with open(out_file, "wb", buffering=16 * 1024 * 1024) as out_fp:
            for e in range(kNumExperts):
                b1 = read_raw(f"layers.{meg_il}.experts.{e}.w1.weight")
                s1 = read_raw(f"layers.{meg_il}.experts.{e}.w1.weight_scale")
                b2 = read_raw(f"layers.{meg_il}.experts.{e}.w2.weight")
                s2 = read_raw(f"layers.{meg_il}.experts.{e}.w2.weight_scale")
                chunk = b1 + s1 + b2 + s2
                assert len(chunk) == kExpBytes, f"L{meg_il} E{e}: len={len(chunk)} != {kExpBytes}"
                out_fp.write(chunk)
    finally:
        for fp in fps.values():
            fp.close()
    dt = time.perf_counter() - t0
    return meg_il, out_il, dt, out_file.stat().st_size


def extract_routers(moe_layers: list[int], src_dir: Path, routers_out: Path, weight_map: dict[str, str]) -> None:
    headers: dict[str, tuple[int, dict]] = {}
    W_list, B_list = [], []
    for il in moe_layers:
        for key, is_bf16 in [(f"layers.{il}.gate.weight", True), (f"layers.{il}.router_biases", False)]:
            sf = weight_map[key]
            p = src_dir / sf
            if sf not in headers:
                with open(p, "rb") as fp:
                    hl = struct.unpack("<Q", fp.read(8))[0]
                    headers[sf] = (8 + hl, json.loads(fp.read(hl)))
            base, h = headers[sf]
            off0, off1 = h[key]["data_offsets"]
            with open(p, "rb") as fp:
                fp.seek(base + off0)
                raw = fp.read(off1 - off0)
            if is_bf16:
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                W_list.append(u16.view(np.float32).reshape(512, 5632).astype(np.float16))
            else:
                B_list.append(np.frombuffer(raw, dtype=np.float32).reshape(512).copy())
    W = np.stack(W_list, axis=0)
    B = np.stack(B_list, axis=0)
    with routers_out.open("wb") as fp:
        fp.write(struct.pack("<5I", 0x3237525A, 1, len(moe_layers), 512, 5632))
        fp.write(W.tobytes())
        fp.write(B.tobytes())
    print(f"[NEMOCHONK-ZR72] Wrote {routers_out} ({routers_out.stat().st_size / (1024*1024):.1f} MiB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=kSrcDir)
    ap.add_argument("--out-dir", type=Path, default=kOutDir)
    ap.add_argument("--routers-out", type=Path, default=None)
    ap.add_argument("--gguf-bid", action="store_true", help="Name hot-XX.bin using llama.cpp GGUF block IDs (0..51)")
    args = ap.parse_args()

    src_dir = args.src_dir
    out_dir = args.out_dir
    routers_out = args.routers_out or (out_dir.parent / "nemochonk_exact_routers.bin")
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    moe_layers = sorted(set(int(k.split(".")[1]) for k in idx if k.startswith("layers.") and ".experts." in k))

    if args.gguf_bid:
        hp = json.loads((src_dir / "params.json").read_text())
        blocks = re.findall(r"[M*][-E]?", hp["hybrid_layer_pattern"])
        block_ids = [bid for bid, b in enumerate(blocks) for _ in b]
        layer_pairs = [(m, block_ids[m]) for m in moe_layers]
    else:
        layer_pairs = [(m, m) for m in moe_layers]

    print(f"[NEMOCHONK-PACK] Packing {len(layer_pairs)} real MXFP4 MoE layers -> {out_dir} (gguf_bid={args.gguf_bid})", flush=True)
    extract_routers(moe_layers, src_dir, routers_out, idx)
    t0 = time.perf_counter()
    done = 0
    tot_bytes = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(pack_one_layer, (m, o, src_dir, out_dir, idx)) for m, o in layer_pairs]
        for f in as_completed(futs):
            meg_il, out_il, dt, sz = f.result()
            done += 1
            tot_bytes += sz
            print(f"  [{done:2d}/{len(layer_pairs)}] hot-{out_il:02d}.bin (meg={meg_il:02d}) = {sz/(1024**3):.2f} GiB in {dt:.1f}s", flush=True)
    tot_dt = time.perf_counter() - t0
    print(f"[NEMOCHONK-PACK] DONE: {tot_bytes/(1024**3):.2f} GiB in {tot_dt:.1f}s ({tot_bytes/(1024**3)/tot_dt:.2f} GiB/s)", flush=True)


if __name__ == "__main__":
    main()
