"""KISNnoichigeki (R819): Build per-layer unit-level MXFP4+FP8 pack files from official DeepSeek-V4.1-Flash-1017 experts.
(Note: After building this initial 10,576 B pack, run repack_down_mxfp4_r844.py to produce the
final 8,192 B = 4 KB x 2 page-aligned zero-copy DMA pack used by R846a.)

R819：公式の DeepSeek-V4.1-Flash-1017 の expert（MXFP4）から、全ユニットの pack を作る（R803 の MXFP4 版）。
1 ユニット（record、RECORD 10,576 B）:
  gate の行（E8M0 の scale × 160 = 160 B、続いて 4 bit の値 2,560 B）| up の行（同じ）| down の列（FP8 E4M3 × 5,120 = 5,120 B）| 列の scale（E8M0 1 B）| 0 埋め 15 B
  行の中は scale をまとめて先に置き、値は 32 値の塊ごとに 16 B（ggml の block_mxfp4 と同じ詰め方：qs[j] = v[j] | v[j+16] << 4）。
  GPU が 16 B ずつそろった位置から読めるようにするため（R822、17 B の塊のままだと 1 B ずつ読むことになる）。
gate・up は元の FP4 の値と scale をそのまま（ggml の並びに入れ替えるだけ、劣化なし）。
down は元が行ごと（32 列ずつ）の scale なので、列を取り出すと値ごとに scale が違う。列の最大の指数 − DOWN_HEADROOM を列の scale にし、
値（FP4 × 2^(行の指数 − 列の scale)）を FP8 E4M3 で持つ。指数の幅が DOWN_EXACT_SPAN 以内の値は元と完全に同じ。外れる値は丸め、数を数える。
並びは R803 と同じ（層ごと・expert ごとに hot-units-LL.u16 の順位）。索引の形式も R803 と同じなので、実行系は record の大きさだけ読み替える。
出力: 出力dir/hot-LL.bin・hot-units-LL.u16・meta.json・lossy.json
使い方: python3 build_mxfp4_pack_r819.py 公式dir R803のpackdir 出力dir [層...]
"""
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

N_EXPERT, N_FF, N_EMBD = 384, 2304, 5120
BLOCK = 32
BLOCK_BYTES = 17
ROW_BYTES = N_EMBD // BLOCK * BLOCK_BYTES        # 2720
DOWN_BYTES = N_EMBD                              # FP8 per value
DOWN_SCALE_BYTES = 1
RECORD_ALIGN = 16
RECORD = -(-(2 * ROW_BYTES + DOWN_BYTES + DOWN_SCALE_BYTES) // RECORD_ALIGN) * RECORD_ALIGN   # 10,576
DOWN_HEADROOM = 6        # FP4 の最大 6 = 1.5·2^2、E4M3 の最大 448 = 1.75·2^8 → 指数の差 6 まで入る
DOWN_EXACT_SPAN = 14     # 列の最大の指数から 14 下まで（E4M3 の subnormal の 2^-9 まで）は完全に表せる
FP4_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
E8M0_BIAS = 127


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


class Source:
    def __init__(self, official):
        index = json.loads((official / "model.safetensors.index.json").read_text())["weight_map"]
        self.official, self.index, self.headers, self.fds = official, index, {}, {}

    def raw(self, name):
        shard = self.index[name]
        if shard not in self.headers:
            self.headers[shard] = read_header(self.official / shard)
            self.fds[shard] = os.open(self.official / shard, os.O_RDONLY)
        header, start = self.headers[shard]
        e = header[name]
        a, b = e["data_offsets"]
        return np.frombuffer(os.pread(self.fds[shard], b - a, start + a), np.uint8).reshape(e["shape"])


def ggml_mxfp4_rows(codes_packed, scale):
    """official [rows, cols/2] bytes (2k low, 2k+1 high) + E8M0 [rows, cols/32] -> [rows, scales (cols/32) | qs (cols/2)], qs per block in ggml order."""
    rows, half_cols = codes_packed.shape
    nblk = half_cols * 2 // BLOCK
    raw = codes_packed.reshape(rows, nblk, BLOCK // 2)
    codes = np.empty((rows, nblk, BLOCK), np.uint8)
    codes[:, :, 0::2] = raw & 15
    codes[:, :, 1::2] = raw >> 4
    qs = codes[:, :, :BLOCK // 2] | (codes[:, :, BLOCK // 2:] << 4)
    return np.concatenate([scale.reshape(rows, nblk), qs.reshape(rows, nblk * BLOCK // 2)], axis=1)


def down_columns(codes_packed, scale):
    """w2 [N_EMBD rows, N_FF/2] + scale [N_EMBD, N_FF/32] -> FP8 columns [N_FF, N_EMBD] (bytes), column E8M0 [N_FF], lossy count."""
    codes = np.empty((N_EMBD, N_FF), np.uint8)
    codes[:, 0::2] = codes_packed & 15
    codes[:, 1::2] = codes_packed >> 4
    exp_row = np.repeat(scale.astype(np.int32), BLOCK, axis=1)            # [N_EMBD, N_FF]
    nonzero = (codes & 7) != 0
    col_max = np.where(nonzero, exp_row, -1).max(axis=0)                  # [N_FF]
    col_scale = np.clip(col_max - DOWN_HEADROOM, 0, 254)
    shift = exp_row - col_scale[None, :]
    values = FP4_VALUES[codes] * np.exp2(shift.astype(np.float32))
    lossy = int((nonzero & (exp_row < (col_max[None, :] - DOWN_EXACT_SPAN))).sum())
    fp8 = torch.from_numpy(np.ascontiguousarray(values.T)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return fp8, col_scale.astype(np.uint8), lossy


def main():
    official, r803, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    layers = [int(x) for x in sys.argv[4:]] or list(range(40))
    out.mkdir(parents=True, exist_ok=True)
    src = Source(official)
    lossy_path = out / "lossy.json"
    lossy = json.loads(lossy_path.read_text()) if lossy_path.exists() else {}
    for il in layers:
        path = out / f"hot-{il:02d}.bin"
        if path.exists():
            continue
        t0 = time.time()
        shutil.copy(r803 / f"hot-units-{il:02d}.u16", out / f"hot-units-{il:02d}.u16")
        order = np.fromfile(r803 / f"hot-units-{il:02d}.u16", dtype=np.uint16).reshape(N_EXPERT, -1)
        assert order.shape[1] == N_FF
        tmp = path.with_suffix(".tmp")
        n_lossy = 0
        with open(tmp, "wb") as fh:
            for e in range(N_EXPERT):
                p = f"layers.{il}.ffn.experts.{e}."
                gate = ggml_mxfp4_rows(src.raw(p + "w1.weight"), src.raw(p + "w1.scale"))
                up = ggml_mxfp4_rows(src.raw(p + "w3.weight"), src.raw(p + "w3.scale"))
                down, col_scale, lz = down_columns(src.raw(p + "w2.weight"), src.raw(p + "w2.scale"))
                n_lossy += lz
                rec = np.zeros((N_FF, RECORD), np.uint8)
                rec[:, :ROW_BYTES] = gate
                rec[:, ROW_BYTES:2 * ROW_BYTES] = up
                rec[:, 2 * ROW_BYTES:2 * ROW_BYTES + DOWN_BYTES] = down
                rec[:, 2 * ROW_BYTES + DOWN_BYTES] = col_scale
                fh.write(rec[order[e].astype(np.int64)].tobytes())
        tmp.rename(path)
        lossy[str(il)] = n_lossy
        lossy_path.write_text(json.dumps(lossy) + "\n")
        print(f"layer {il}: {path.stat().st_size / 1e9:.2f} GB, down values not exact {n_lossy} "
              f"({n_lossy / (N_EXPERT * N_FF * N_EMBD):.2e}), {time.time() - t0:.0f} s", flush=True)
    (out / "meta.json").write_text(json.dumps({"h": N_FF, "experts": N_EXPERT, "ff": N_FF, "record": RECORD, "format": "mxfp4-split-r819",
                                                "gate_row": ROW_BYTES, "up_row": ROW_BYTES, "down_unit": DOWN_BYTES + DOWN_SCALE_BYTES,
                                                "down_format": "fp8_e4m3 column + e8m0 column scale",
                                                "down_headroom": DOWN_HEADROOM}) + "\n")
    print("done")


if __name__ == "__main__":
    main()
