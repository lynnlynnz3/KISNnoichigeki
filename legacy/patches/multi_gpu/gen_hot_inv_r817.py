"""R817: gguf-chat0 の ffn_hot_map（元の expert 番号 → hot の番号、cold は 0 の expert の番号）から、
hot の番号 → 元の expert 番号の表を作る（R817 のスケッチを hot の番号で引くため）。
出力: int32 の [層数, 横幅] の前に (層数, 横幅) の 2 つ。hot でない枠は -1。
hot の数は「hot の tensor の expert 数 − 1 語あたりの expert 数（0 の expert）」。
使い方: python3 gen_hot_inv_r817.py gguf_dir 出力.bin
"""
import glob
import sys

import numpy as np
from gguf import GGUFReader

N_EXPERT_USED = 6
STRIDE = 512


def main():
    gguf_dir, out = sys.argv[1], sys.argv[2]
    hot_map, n_hot_tensor = {}, {}
    for f in sorted(glob.glob(f"{gguf_dir}/*.gguf")):
        for t in GGUFReader(f).tensors:
            parts = t.name.split(".")
            if len(parts) < 3 or parts[0] != "blk":
                continue
            il = int(parts[1])
            if parts[2] == "ffn_hot_map":
                hot_map[il] = np.array(t.data, dtype=np.float32)
            elif parts[2] == "ffn_up_exps":
                n_hot_tensor[il] = int(t.shape[2])
    n_layer = max(hot_map) + 1
    inv = np.full((n_layer, STRIDE), -1, dtype=np.int32)
    for il in range(n_layer):
        n_hot = n_hot_tensor[il] - N_EXPERT_USED
        for e, h in enumerate(hot_map[il].astype(np.int64)):
            if h < n_hot:
                assert inv[il, h] == -1, (il, h)
                inv[il, h] = e
        assert (inv[il, :n_hot] >= 0).all(), il
    with open(out, "wb") as f:
        np.array([n_layer, STRIDE], dtype=np.int32).tofile(f)
        inv.tofile(f)
    print(f"wrote {out}: {n_layer} layers, hot {[(inv[il] >= 0).sum() for il in range(min(3, n_layer))]} ...")


if __name__ == "__main__":
    main()
