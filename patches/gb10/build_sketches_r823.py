"""R823（GB10）：公式の重み（R819 の MXFP4 pack）から、ユニットの予測に使うスケッチ（各 expert の gate・up の低 rank 近似）を作る。
並び・meta.json は R795 と同じ（R822 の実行系がそのまま読む）：1 層 1 ファイル sketch-LL.bin、
  gate の Vh int8 [E][R][EMBD]、scale f32 [E][R]、gate の U·S int8 [E][FF][R]、scale f32 [E][FF]、同じ並びで up。
pack の record から gate・up の行（ggml の block_mxfp4）を GPU で値に戻し、ユニットの番号の順に並べ直して、上位 R 本を乱択の SVD で求める。
使い方: python3 build_sketches_r823.py packdir 出力dir [rank] [層 ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

N_EXPERT, N_FF, N_EMBD = 384, 2304, 5120
BLOCK, BLOCK_BYTES = 32, 17
NBLK = N_EMBD // BLOCK
ROW_BYTES = NBLK * BLOCK_BYTES
DEFAULT_RANK = 128
OVERSAMPLE = 16
POWER_ITERS = 4
INT8_MAX = 127.0
SCALE_FLOOR = 1e-12
E8M0_BIAS = 127
DEV = "cuda"
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32, device=DEV)


def rows_to_float(rows):
    """[n, ROW_BYTES] uint8 (scales [NBLK] then qs [NBLK][16], qs[j] = v[j] | v[j+16] << 4) -> [n, N_EMBD] float32."""
    scale = torch.exp2(rows[:, :NBLK].float() - E8M0_BIAS)
    qs = rows[:, NBLK:].reshape(-1, NBLK, BLOCK // 2).long()
    vals = torch.cat([FP4[qs & 15], FP4[qs >> 4]], dim=2)          # [n, NBLK, 32]: j and j + 16
    return (vals * scale[:, :, None]).reshape(-1, N_EMBD)


def to_int8(m):
    scale = m.abs().amax(dim=-1).clamp_min(SCALE_FLOOR) / INT8_MAX
    q = torch.round(m / scale[..., None]).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q.cpu().numpy(), scale.float().cpu().numpy()


def main():
    pack, out = Path(sys.argv[1]), Path(sys.argv[2])
    rank = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_RANK
    layers = [int(x) for x in sys.argv[4:]] or list(range(40))
    record = json.loads((pack / "meta.json").read_text())["record"]
    out.mkdir(parents=True, exist_ok=True)
    for il in layers:
        path = out / f"sketch-{il:02d}.bin"
        if path.exists():
            continue
        t0 = time.time()
        order = np.fromfile(pack / f"hot-units-{il:02d}.u16", dtype=np.uint16).reshape(N_EXPERT, N_FF).astype(np.int64)
        data = np.memmap(pack / f"hot-{il:02d}.bin", dtype=np.uint8, mode="r").reshape(N_EXPERT, N_FF, record)
        parts = {w: {"vh": [], "vhs": [], "us": [], "uss": []} for w in ("gate", "up")}
        for e in range(N_EXPERT):
            rec = torch.from_numpy(np.ascontiguousarray(data[e, :, :2 * ROW_BYTES])).to(DEV)
            inv = torch.empty(N_FF, dtype=torch.long, device=DEV)
            inv[torch.from_numpy(order[e]).to(DEV)] = torch.arange(N_FF, device=DEV)   # unit u -> rank
            for w, off in (("gate", 0), ("up", ROW_BYTES)):
                m = rows_to_float(rec[:, off:off + ROW_BYTES].contiguous())[inv]       # [FF, EMBD] in unit order
                U, S, V = torch.svd_lowrank(m, q=rank + OVERSAMPLE, niter=POWER_ITERS)
                vh, vhs = to_int8(V[:, :rank].T.contiguous())                           # [R, EMBD]
                us, uss = to_int8(U[:, :rank] * S[None, :rank])                         # [FF, R]
                p = parts[w]
                p["vh"].append(vh); p["vhs"].append(vhs); p["us"].append(us); p["uss"].append(uss)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for w in ("gate", "up"):
                for key in ("vh", "vhs", "us", "uss"):
                    f.write(np.ascontiguousarray(np.stack(parts[w][key])).tobytes())
        tmp.rename(path)
        print(f"layer {il}: {path.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)
    (out / "meta.json").write_text(json.dumps({"experts": N_EXPERT, "ff": N_FF, "embd": N_EMBD, "rank": rank, "layers": 40,
                                                "source": "official MXFP4 pack (R819)"}) + "\n")


if __name__ == "__main__":
    main()
