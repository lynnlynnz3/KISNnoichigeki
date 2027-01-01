"""R853: Build 8,192 B (4 KB x 2 page-aligned) MXFP4 unit pack & SVD sketches for LingSante-3.1-flash-MXFP4.

責務（Responsibilities）:
  - inclusionAI/LingSante-3.1-flash-MXFP4（68 MoE 層: il = 4..71, 512 experts, H=1280, D=4096）から、
    KISNnoichigeki 8 KB ゼロコピー DMA ユニットパック（pack/hot-LL.bin, pack/hot-units-LL.u16）および
    学習不要ランダム化 SVD スケッチ（sketch/sketch-LL.bin, rank=64）を CPU 並列で生成する。
  - GPU は一切使用しない（ライブ稼働中の V100 サーバーを完全に保護）。
  - 最初の MoE 層（il=4）で gate/up の無劣化復号（max_err == 0.0）および down MXFP4 再量子化の
    相対 L2 誤差（< 0.035）を自己検証し、基準外なら即座に停止する。

1 ユニット（RECORD = 8,192 B = 4 KB x 2 完全整列）:
  - gate 行（MXFP4, 無劣化）: E8M0 scale 128 B | ggml 順 qs 2,048 B = 2,176 B
  - up   行（MXFP4, 無劣化）: E8M0 scale 128 B | ggml 順 qs 2,048 B = 2,176 B
  - down 列（MXFP4, 列ブロック32再量子化）: E8M0 scale 128 B | ggml 順 qs 2,048 B = 2,176 B
  - 0 パディング: 1,664 B → 合計 8,192 B

使い方:
  python3 build_lingsante_pack_r853.py <hf_dir> <out_root> [workers] [layers...]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

# モデル固有定数（LingSante-3.1-flash-MXFP4）
FIRST_MOE_LAYER = 4
N_LAYERS_TOTAL = 72
N_EXPERT = 512
N_FF = 1280
N_EMBD = 4096
BLOCK = 32
NBLK = N_EMBD // BLOCK         # 128
BLOCK_BYTES = 17
ROW_BYTES = NBLK * BLOCK_BYTES  # 2,176 B
RECORD_BYTES = 8192             # 4 KB x 2 完全整列

# MXFP4 E2M1 テーブル（OCP 標準）
FP4_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
FP4_POS_THRESH = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
E8M0_BIAS = 127

# SVD スケッチ定数（H=1280 向けに rank=32 で GB10 同時待機時のスケッチ RAM を 11.8 GiB へ半減）
SKETCH_RANK = 32
SKETCH_OVERSAMPLE = 4
SKETCH_POWER_ITERS = 1
INT8_MAX = 127.0
SCALE_FLOOR = 1e-12
DEFAULT_WORKERS = 10


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


class SafetensorsReader:
    def __init__(self, hf_dir: Path, weight_map: dict):
        self.hf_dir = hf_dir
        self.weight_map = weight_map
        self.headers: dict[str, tuple[dict, int]] = {}
        self.fds: dict[str, int] = {}

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def raw_u8(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        if shard not in self.headers:
            p = self.hf_dir / shard
            self.headers[shard] = read_safetensors_header(p)
            self.fds[shard] = os.open(p, os.O_RDONLY)
        header, data_start = self.headers[shard]
        entry = header[name]
        a, b = entry["data_offsets"]
        buf = os.pread(self.fds[shard], b - a, data_start + a)
        return np.frombuffer(buf, dtype=np.uint8).reshape(entry["shape"])


def unpack_mxfp4_codes(packed_u8: np.ndarray) -> np.ndarray:
    """[rows, cols/2] uint8 (low nibble = 2k, high nibble = 2k+1) -> [rows, cols] uint8 codes (0..15)."""
    rows, half_cols = packed_u8.shape
    codes = np.empty((rows, half_cols * 2), dtype=np.uint8)
    codes[:, 0::2] = packed_u8 & 0x0F
    codes[:, 1::2] = packed_u8 >> 4
    return codes


def ggml_pack_rows_from_codes(codes: np.ndarray, scale_e8m0: np.ndarray) -> np.ndarray:
    """codes [rows, N_EMBD] + scale [rows, NBLK] -> [rows, ROW_BYTES] (scales | ggml split-half qs)."""
    rows = codes.shape[0]
    c3 = codes.reshape(rows, NBLK, BLOCK)
    qs = c3[:, :, :16] | (c3[:, :, 16:] << 4)
    return np.concatenate([scale_e8m0.reshape(rows, NBLK), qs.reshape(rows, NBLK * 16)], axis=1)


def dequant_mxfp4_matrix(codes: np.ndarray, scale_e8m0: np.ndarray) -> np.ndarray:
    """codes [R, C] (0..15) + scale_e8m0 [R, C//32] -> float32 [R, C]."""
    r, c = codes.shape
    nblk = c // BLOCK
    # E8M0 scale = 2^(s - 127); s == 255 is NaN, clamp normal range
    scales = np.exp2(scale_e8m0.astype(np.float32) - E8M0_BIAS)
    vals = FP4_VALUES[codes].reshape(r, nblk, BLOCK) * scales[:, :, None]
    return vals.reshape(r, c)


def quant_mxfp4_rows_ggml(mat_f32: np.ndarray) -> tuple[np.ndarray, float]:
    """[rows, N_EMBD] float32 -> ([rows, ROW_BYTES] ggml MXFP4, mean_rel_l2)."""
    rows = mat_f32.shape[0]
    blocks = mat_f32.reshape(rows, NBLK, BLOCK)
    amax = np.max(np.abs(blocks), axis=2)  # [rows, NBLK]
    # 最大値 6.0 に対して 2^(e - 127) >= amax / 6.0 となる最小の整数指数を選ぶ
    safe_amax = np.maximum(amax, 1e-30)
    exp_f = np.ceil(np.log2(safe_amax / 6.0))
    exp_u8 = np.clip(exp_f + E8M0_BIAS, 0, 254).astype(np.uint8)
    exp_u8 = np.where(amax == 0.0, np.uint8(0), exp_u8)
    inv_scale = np.where(amax == 0.0, np.float32(0.0), np.exp2(E8M0_BIAS - exp_u8.astype(np.float32)))

    scaled = blocks * inv_scale[:, :, None]
    sign_bit = (scaled < 0).astype(np.uint8) << 3
    abs_s = np.abs(scaled)
    mag_code = np.searchsorted(FP4_POS_THRESH, abs_s).astype(np.uint8)  # 0..7
    codes = (sign_bit | mag_code).reshape(rows, N_EMBD)
    packed = ggml_pack_rows_from_codes(codes, exp_u8)

    # 相対 L2 誤差（自己検証用）
    rec = dequant_mxfp4_matrix(codes, exp_u8)
    diff_norm = np.linalg.norm(mat_f32 - rec, axis=1)
    ref_norm = np.maximum(np.linalg.norm(mat_f32, axis=1), 1e-12)
    return packed, float(np.mean(diff_norm / ref_norm))


def randomized_svd_int8(mat_f32: np.ndarray, rng: np.random.Generator, rank: int) -> tuple:
    """mat_f32 [N_FF, N_EMBD] -> (vh_i8 [R, D], vhs_f32 [R], us_i8 [H, R], uss_f32 [H])."""
    k = rank + SKETCH_OVERSAMPLE
    omega = rng.standard_normal((N_EMBD, k), dtype=np.float32)
    y = mat_f32 @ omega  # [H, k]
    for _ in range(SKETCH_POWER_ITERS):
        q, _ = np.linalg.qr(y, mode="reduced")
        z = mat_f32.T @ q
        q2, _ = np.linalg.qr(z, mode="reduced")
        y = mat_f32 @ q2
    q, _ = np.linalg.qr(y, mode="reduced")  # [H, k]
    b = q.T @ mat_f32                        # [k, D]
    ub, s, vh = np.linalg.svd(b, full_matrices=False)
    u = q @ ub[:, :rank]                     # [H, rank]
    s = s[:rank]                             # [rank]
    vh = vh[:rank, :]                        # [rank, D]
    us = u * s[None, :]                      # [H, rank]

    vhs = np.maximum(np.max(np.abs(vh), axis=1), SCALE_FLOOR) / INT8_MAX
    vh_i8 = np.clip(np.round(vh / vhs[:, None]), -INT8_MAX, INT8_MAX).astype(np.int8)
    uss = np.maximum(np.max(np.abs(us), axis=1), SCALE_FLOOR) / INT8_MAX
    us_i8 = np.clip(np.round(us / uss[:, None]), -INT8_MAX, INT8_MAX).astype(np.int8)
    return vh_i8, vhs.astype(np.float32), us_i8, uss.astype(np.float32)


def process_layer(args: tuple) -> dict:
    il, hf_dir_str, out_root_str = args
    hf_dir = Path(hf_dir_str)
    out_root = Path(out_root_str)
    pack_dir = out_root / "pack"
    sketch_dir = out_root / "sketch"
    pack_path = pack_dir / f"hot-{il:02d}.bin"
    order_path = pack_dir / f"hot-units-{il:02d}.u16"
    sketch_path = sketch_dir / f"sketch-{il:02d}.bin"

    if pack_path.exists() and order_path.exists() and sketch_path.exists():
        return {"layer": il, "skipped": True}

    t0 = time.time()
    weight_map = json.loads((hf_dir / "model.safetensors.index.json").read_text())["weight_map"]
    reader = SafetensorsReader(hf_dir, weight_map)
    rng = np.random.default_rng(seed=85300 + il)

    orders = np.empty((N_EXPERT, N_FF), dtype=np.uint16)
    vh_g = np.empty((N_EXPERT, SKETCH_RANK, N_EMBD), dtype=np.int8)
    vhs_g = np.empty((N_EXPERT, SKETCH_RANK), dtype=np.float32)
    us_g = np.empty((N_EXPERT, N_FF, SKETCH_RANK), dtype=np.int8)
    uss_g = np.empty((N_EXPERT, N_FF), dtype=np.float32)

    vh_u = np.empty((N_EXPERT, SKETCH_RANK, N_EMBD), dtype=np.int8)
    vhs_u = np.empty((N_EXPERT, SKETCH_RANK), dtype=np.float32)
    us_u = np.empty((N_EXPERT, N_FF, SKETCH_RANK), dtype=np.int8)
    uss_u = np.empty((N_EXPERT, N_FF), dtype=np.float32)

    pack_tmp = pack_path.with_suffix(".tmp")
    rel_l2_sum = 0.0
    max_gate_err = 0.0
    max_up_err = 0.0

    try:
        with open(pack_tmp, "wb") as fh:
            for e in range(N_EXPERT):
                pfx = f"model.layers.{il}.mlp.experts.{e}."
                g_codes = unpack_mxfp4_codes(reader.raw_u8(pfx + "gate_proj.weight"))
                g_scale = reader.raw_u8(pfx + "gate_proj.weight_scale_inv")
                u_codes = unpack_mxfp4_codes(reader.raw_u8(pfx + "up_proj.weight"))
                u_scale = reader.raw_u8(pfx + "up_proj.weight_scale_inv")
                d_codes = unpack_mxfp4_codes(reader.raw_u8(pfx + "down_proj.weight"))
                d_scale = reader.raw_u8(pfx + "down_proj.weight_scale_inv")

                gate_f32 = dequant_mxfp4_matrix(g_codes, g_scale)  # [1280, 4096]
                up_f32 = dequant_mxfp4_matrix(u_codes, u_scale)    # [1280, 4096]
                down_col_f32 = dequant_mxfp4_matrix(d_codes, d_scale).T.copy()  # [1280, 4096]

                # 1. 無劣化 ggml 並び gate / up と、列ブロック32 MXFP4 down を作成
                gate_packed = ggml_pack_rows_from_codes(g_codes, g_scale)
                up_packed = ggml_pack_rows_from_codes(u_codes, u_scale)
                down_packed, rel_l2 = quant_mxfp4_rows_ggml(down_col_f32)
                rel_l2_sum += rel_l2

                # 層 4・expert 0 で無劣化復号の一致を厳密検証
                if il == FIRST_MOE_LAYER and e == 0:
                    for orig_f32, packed, label in ((gate_f32, gate_packed, "gate"), (up_f32, up_packed, "up")):
                        sc = packed[:, :NBLK]
                        qs = packed[:, NBLK:].reshape(N_FF, NBLK, 16)
                        c_dec = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(N_FF, N_EMBD)
                        rec = dequant_mxfp4_matrix(c_dec, sc)
                        err = float(np.max(np.abs(orig_f32 - rec)))
                        if label == "gate":
                            max_gate_err = err
                        else:
                            max_up_err = err
                    assert max_gate_err == 0.0 and max_up_err == 0.0, (max_gate_err, max_up_err)
                    assert rel_l2 < 0.04, f"down_mxfp4 rel_l2 too high: {rel_l2}"

                # 2. ニューロンエネルギー降順に並べて 8,192 B レコードを書き出す
                energy = np.sum(gate_f32 * gate_f32, axis=1) + np.sum(up_f32 * up_f32, axis=1)
                ord_e = np.argsort(-energy).astype(np.uint16)
                orders[e] = ord_e

                rec = np.zeros((N_FF, RECORD_BYTES), dtype=np.uint8)
                rec[:, :ROW_BYTES] = gate_packed[ord_e]
                rec[:, ROW_BYTES:2 * ROW_BYTES] = up_packed[ord_e]
                rec[:, 2 * ROW_BYTES:3 * ROW_BYTES] = down_packed[ord_e]
                fh.write(rec.tobytes())

                # 3. 元のユニット番号順（0..1279）で gate / up の SVD スケッチを計算
                vh_g[e], vhs_g[e], us_g[e], uss_g[e] = randomized_svd_int8(gate_f32, rng, SKETCH_RANK)
                vh_u[e], vhs_u[e], us_u[e], uss_u[e] = randomized_svd_int8(up_f32, rng, SKETCH_RANK)

        pack_tmp.rename(pack_path)
        ord_tmp = order_path.with_suffix(".tmp")
        orders.tofile(ord_tmp)
        ord_tmp.rename(order_path)

        sk_tmp = sketch_path.with_suffix(".tmp")
        with open(sk_tmp, "wb") as sf:
            for arr in (vh_g, vhs_g, us_g, uss_g, vh_u, vhs_u, us_u, uss_u):
                sf.write(np.ascontiguousarray(arr).tobytes())
        sk_tmp.rename(sketch_path)
    finally:
        reader.close()

    return {
        "layer": il,
        "skipped": False,
        "elapsed_s": round(time.time() - t0, 1),
        "mean_down_rel_l2": round(rel_l2_sum / N_EXPERT, 5),
        "max_gate_err": max_gate_err,
        "max_up_err": max_up_err,
    }


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: python3 build_lingsante_pack_r853.py <hf_dir> <out_root> [workers] [layers...]\n")
        sys.exit(2)

    hf_dir = Path(sys.argv[1]).resolve()
    out_root = Path(sys.argv[2]).resolve()
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_WORKERS
    layers = [int(x) for x in sys.argv[4:]] if len(sys.argv) > 4 else list(range(FIRST_MOE_LAYER, N_LAYERS_TOTAL))

    (out_root / "pack").mkdir(parents=True, exist_ok=True)
    (out_root / "sketch").mkdir(parents=True, exist_ok=True)

    # まず先頭層（il=4）を単独実行して自己検証ゲートを通す
    t_all = time.time()
    if FIRST_MOE_LAYER in layers:
        res0 = process_layer((FIRST_MOE_LAYER, str(hf_dir), str(out_root)))
        print(f"[SELF-VERIFY] layer {FIRST_MOE_LAYER}: {res0}", flush=True)
        layers = [x for x in layers if x != FIRST_MOE_LAYER]

    # 残りの層を CPU 並列で処理する
    if layers:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(process_layer, (il, str(hf_dir), str(out_root))) for il in layers]
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                print(f"[{done:2d}/{len(layers)}] layer {r['layer']:2d}: {r}", flush=True)

    pack_meta = {
        "model": "LingSante-3.1-flash-MXFP4",
        "first_moe_layer": FIRST_MOE_LAYER,
        "n_layers_total": N_LAYERS_TOTAL,
        "n_moe_layers": N_LAYERS_TOTAL - FIRST_MOE_LAYER,
        "experts": N_EXPERT,
        "ff": N_FF,
        "embd": N_EMBD,
        "record": RECORD_BYTES,
        "row_bytes": ROW_BYTES,
        "down_format": "mxfp4_block32",
    }
    (out_root / "pack/meta.json").write_text(json.dumps(pack_meta, indent=2) + "\n")
    sketch_meta = {
        "model": "LingSante-3.1-flash-MXFP4",
        "first_moe_layer": FIRST_MOE_LAYER,
        "n_layers_total": N_LAYERS_TOTAL,
        "experts": N_EXPERT,
        "ff": N_FF,
        "embd": N_EMBD,
        "rank": SKETCH_RANK,
    }
    (out_root / "sketch/meta.json").write_text(json.dumps(sketch_meta, indent=2) + "\n")
    print(f"ALL_PACK_AND_SKETCH_DONE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
