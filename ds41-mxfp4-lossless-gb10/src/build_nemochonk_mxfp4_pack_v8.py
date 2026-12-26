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

import json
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


def pack_one_layer(args: tuple[int, dict[str, str]]) -> tuple[int, float, int]:
    il, weight_map = args
    t0 = time.perf_counter()
    out_file = kOutDir / f"hot-{il:02d}.bin"
    # Group needed shards for this layer
    headers: dict[str, tuple[int, dict]] = {}
    fps: dict[str, object] = {}

    def read_raw(key: str) -> bytes:
        sf = weight_map[key]
        if sf not in headers:
            fp = open(kSrcDir / sf, "rb")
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
                b1 = read_raw(f"layers.{il}.experts.{e}.w1.weight")
                s1 = read_raw(f"layers.{il}.experts.{e}.w1.weight_scale")
                b2 = read_raw(f"layers.{il}.experts.{e}.w2.weight")
                s2 = read_raw(f"layers.{il}.experts.{e}.w2.weight_scale")
                chunk = b1 + s1 + b2 + s2
                assert len(chunk) == kExpBytes, f"L{il} E{e}: len={len(chunk)} != {kExpBytes}"
                out_fp.write(chunk)
    finally:
        for fp in fps.values():
            fp.close()
    dt = time.perf_counter() - t0
    return il, dt, out_file.stat().st_size


def extract_routers(moe_layers: list[int], weight_map: dict[str, str]) -> None:
    headers: dict[str, tuple[int, dict]] = {}
    W_list, B_list = [], []
    for il in moe_layers:
        for key, is_bf16 in [(f"layers.{il}.gate.weight", True), (f"layers.{il}.router_biases", False)]:
            sf = weight_map[key]
            p = kSrcDir / sf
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
    with kRoutersOut.open("wb") as fp:
        fp.write(struct.pack("<5I", 0x3237525A, 1, len(moe_layers), 512, 5632))
        fp.write(W.tobytes())
        fp.write(B.tobytes())
    print(f"[NEMOCHONK-ZR72] Wrote {kRoutersOut} ({kRoutersOut.stat().st_size / (1024*1024):.1f} MiB)", flush=True)


def main() -> None:
    kOutDir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((kSrcDir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    moe_layers = sorted(set(int(k.split(".")[1]) for k in idx if k.startswith("layers.") and ".experts." in k))
    print(f"[NEMOCHONK-PACK] Packing {len(moe_layers)} real MXFP4 MoE layers -> {kOutDir} (100% bit-exact unmodified)", flush=True)
    extract_routers(moe_layers, idx)
    t0 = time.perf_counter()
    done = 0
    tot_bytes = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(pack_one_layer, (il, idx)) for il in moe_layers]
        for f in as_completed(futs):
            il, dt, sz = f.result()
            done += 1
            tot_bytes += sz
            print(f"  [{done:2d}/{len(moe_layers)}] hot-{il:02d}.bin = {sz/(1024**3):.2f} GiB in {dt:.1f}s", flush=True)
    tot_dt = time.perf_counter() - t0
    print(f"[NEMOCHONK-PACK] DONE: {tot_bytes/(1024**3):.2f} GiB in {tot_dt:.1f}s ({tot_bytes/(1024**3)/tot_dt:.2f} GiB/s)", flush=True)


if __name__ == "__main__":
    main()
