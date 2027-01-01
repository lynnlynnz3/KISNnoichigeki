"""R850（Node-B (11-GPU)）：gguf-chat0 の ffn_cold_map（元の expert 番号 → cold の番号、hot は 0 の expert の番号）から、
cold の番号 → 元の expert 番号の逆引き表を作る（DRAM 側 cold expert のユニット単位 MoE 用）。

責務：
  - 指定 GGUF ディレクトリから各層の ffn_cold_map と ffn_up_exps_cold の形状を読み取る。
  - [n_layer, STRIDE] の int32 逆引き表（未使用枠は -1）をバイナリ出力する。
  - 既存の hot-inv-r817.bin や GGUF ファイルには一切書き込まない。

使い方:
  python3 gen_cold_inv_r850.py GGUF_DIR OUT_BIN
"""
import glob
import sys

import numpy as np
from gguf import GGUFReader

N_EXPERT_USED_PER_TOKEN = 6
INV_TABLE_STRIDE = 512


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 gen_cold_inv_r850.py GGUF_DIR OUT_BIN")
    gguf_dir, out_path = sys.argv[1], sys.argv[2]

    cold_map = {}
    n_cold_tensor = {}
    for gguf_file in sorted(glob.glob(f"{gguf_dir}/*.gguf")):
        for tensor in GGUFReader(gguf_file).tensors:
            parts = tensor.name.split(".")
            if len(parts) < 3 or parts[0] != "blk":
                continue
            layer_idx = int(parts[1])
            if parts[2] == "ffn_cold_map":
                cold_map[layer_idx] = np.array(tensor.data, dtype=np.float32)
            elif parts[2] == "ffn_up_exps_cold":
                n_cold_tensor[layer_idx] = int(tensor.shape[2])

    if not cold_map:
        raise SystemExit(f"No ffn_cold_map tensors found under {gguf_dir}")

    n_layer = max(cold_map) + 1
    inv = np.full((n_layer, INV_TABLE_STRIDE), -1, dtype=np.int32)
    for layer_idx in range(n_layer):
        # R755 仕様: cold テンソル末尾にはゼロパディング用 expert が N_EXPERT_USED_PER_TOKEN 個付く。
        n_cold = n_cold_tensor[layer_idx] - N_EXPERT_USED_PER_TOKEN
        for orig_e, cold_idx in enumerate(cold_map[layer_idx].astype(np.int64)):
            if 0 <= cold_idx < n_cold:
                assert inv[layer_idx, cold_idx] == -1, (layer_idx, cold_idx)
                inv[layer_idx, cold_idx] = orig_e
        assert (inv[layer_idx, :n_cold] >= 0).all(), layer_idx

    with open(out_path, "wb") as f:
        np.array([n_layer, INV_TABLE_STRIDE], dtype=np.int32).tofile(f)
        inv.tofile(f)

    sample_counts = [int((inv[il] >= 0).sum()) for il in range(min(3, n_layer))]
    print(f"wrote {out_path}: {n_layer} layers, cold_per_layer={sample_counts} ...")


if __name__ == "__main__":
    main()
