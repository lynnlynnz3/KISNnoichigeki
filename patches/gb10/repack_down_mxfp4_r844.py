"""R844（GB10）：既存の R819 ユニットパック（10,576 B/unit、gate/up=MXFP4, down=FP8）の
down 列を 32 要素ブロック MXFP4 に GPU で再量子化し、1 ユニットぴったり 8,192 B（8 KB、
4 KB ページ境界に完全整列）のユニットパックを生成する。

責務：
  - gate / up 行（計 5,440 B）は元パックから 1 バイトも変えず無劣化コピーする。
  - down 列（FP8 E4M3 × 5,120 + 列 E8M0 scale 1 B = 5,121 B）を 32 要素ごとの
    MXFP4（E8M0 scale 160 B + ggml 並び 4 bit 値 2,560 B = 2,720 B）へ変換する。
  - 末尾に 32 B の 0 パディングを置き、1 レコード = 8,192 B（4 KB × 2）にする。
    これにより単発 O_DIRECT リードが平均 14.3 KB -> 常に 8.0 KB（-44%）となり、
    さらに arena スロットへのゼロコピー直接 DMA とキャッシュ収容数 +29% が可能になる。
  - 各層ごとに変換前後の相対 L2 誤差を自動検査し、異常値があれば rename せず中断する。

扱わないこと：
  - 元の R819 パックの削除（既定は別ディレクトリへ安全に出力）。
  - 510 GB safetensors の読み込み（R819 パックの FP8 down は元重みと完全一致のため不要）。

使い方:
  別ディレクトリへ出力（既定・元パック不変）:
    python3 repack_down_mxfp4_r844.py 元packdir 出力dir [層番号 ...]
  空きディスク不足時の安全な 1 層ずつインプレース置換（--inplace 明示時のみ）:
    python3 repack_down_mxfp4_r844.py --inplace packdir [層番号 ...]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

N_EXPERT = 384
N_FF = 2304
N_EMBD = 5120
BLOCK = 32
NBLK = N_EMBD // BLOCK                     # 160
BLOCK_BYTES = 17                           # 1 B scale + 16 B qs
ROW_BYTES = NBLK * BLOCK_BYTES             # 2,720 B
SRC_DOWN_OFF = 2 * ROW_BYTES               # 5,440 B
SRC_DOWN_SCALE_OFF = SRC_DOWN_OFF + N_EMBD # 10,560 B
SRC_RECORD_BYTES = 10576
DST_RECORD_BYTES = 8192                    # 2720 * 3 + 32 = 8192 B (exact 2 x 4KB pages)
E8M0_BIAS = 127
FP4_MAX_VAL = 6.0
MAX_REL_L2_ERR_THRESHOLD = 0.06            # 異常変換検知ガード（実測は約 0.028）
EXPERTS_PER_GPU_BATCH = 4
DEV = "cuda"

# 正の FP4 表現値（index 0..7）と符号付き 16 値（検証用）
FP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=DEV)
FP4_ALL = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32, device=DEV)


def pack_down_mxfp4_gpu(down_fp8_u8: torch.Tensor, col_scale_u8: torch.Tensor) -> tuple[torch.Tensor, float]:
    """[N, N_EMBD] FP8(uint8) + [N] E8M0 scale -> [N, ROW_BYTES] uint8 (scales[160] | ggml qs[2560]), rel_l2_err."""
    dsc = torch.exp2(col_scale_u8.float() - E8M0_BIAS)                           # [N]
    vals = down_fp8_u8.view(torch.float8_e4m3fn).float() * dsc[:, None]          # [N, N_EMBD]
    x = vals.reshape(-1, NBLK, BLOCK)                                            # [N, 160, 32]

    amax = x.abs().amax(dim=-1, keepdim=True)                                    # [N, 160, 1]
    # amax == 0 のブロックは指数 0（最小）にして 0 コードへ落とす
    safe_amax = amax.clamp_min(1e-30)
    exp_f = torch.ceil(torch.log2(safe_amax / FP4_MAX_VAL)).clamp(-126.0, 127.0)
    exp_u8 = torch.where(amax > 0.0, (exp_f + E8M0_BIAS).to(torch.uint8), torch.zeros_like(exp_f, dtype=torch.uint8))
    scale = torch.exp2(exp_u8.float() - E8M0_BIAS)                               # [N, 160, 1]

    scaled = torch.where(amax > 0.0, x / scale, torch.zeros_like(x))
    sign_bit = (scaled < 0.0).to(torch.uint8) << 3                               # 0 or 8
    mag = scaled.abs().unsqueeze(-1)                                             # [N, 160, 32, 1]
    mag_idx = (mag - FP4_POS).abs().argmin(dim=-1).to(torch.uint8)               # 0..7
    codes = torch.where(mag_idx == 0, torch.zeros_like(mag_idx), sign_bit | mag_idx)  # [N, 160, 32]

    # ggml block_mxfp4 の詰め方：qs[j] = code[j] | (code[j + 16] << 4)
    half = BLOCK // 2
    qs = codes[:, :, :half] | (codes[:, :, half:] << 4)                          # [N, 160, 16]
    packed = torch.cat([exp_u8.squeeze(-1), qs.reshape(-1, NBLK * half)], dim=1) # [N, 2720]

    # 変換品質チェック（逆量子化して元の FP8 値と比較）
    recon = (FP4_ALL[codes.long()] * scale).reshape(-1, N_EMBD)
    rel_err = ((recon - vals).norm() / vals.norm().clamp_min(1e-12)).item()
    return packed, rel_err


EXPECTED_8K_LAYER_BYTES = N_EXPERT * N_FF * DST_RECORD_BYTES   # 7,247,757,312 B


def convert_layer(src_dir: Path, dst_dir: Path, il: int, inplace: bool) -> None:
    src_bin = src_dir / f"hot-{il:02d}.bin"
    dst_bin = dst_dir / f"hot-{il:02d}.bin"
    if inplace:
        if src_bin.stat().st_size == EXPECTED_8K_LAYER_BYTES:
            print(f"layer {il:02d}: skip (already 8KB format)", flush=True)
            return
    elif dst_bin.exists() and dst_bin.stat().st_size == EXPECTED_8K_LAYER_BYTES:
        print(f"layer {il:02d}: skip (exists)", flush=True)
        return
    t0 = time.time()
    if not inplace:
        shutil.copy2(src_dir / f"hot-units-{il:02d}.u16", dst_dir / f"hot-units-{il:02d}.u16")

    mm = np.memmap(src_bin, dtype=np.uint8, mode="r").reshape(N_EXPERT, N_FF, SRC_RECORD_BYTES)
    tmp_bin = dst_bin.with_suffix(".r844tmp")
    err_sum = 0.0
    err_cnt = 0

    with open(tmp_bin, "wb") as fh:
        for e0 in range(0, N_EXPERT, EXPERTS_PER_GPU_BATCH):
            e1 = min(N_EXPERT, e0 + EXPERTS_PER_GPU_BATCH)
            chunk = np.ascontiguousarray(mm[e0:e1]).reshape(-1, SRC_RECORD_BYTES)
            n = chunk.shape[0]

            down_fp8 = torch.from_numpy(chunk[:, SRC_DOWN_OFF:SRC_DOWN_OFF + N_EMBD].copy()).to(DEV)
            col_sc = torch.from_numpy(chunk[:, SRC_DOWN_SCALE_OFF].copy()).to(DEV)
            packed_down, rel_err = pack_down_mxfp4_gpu(down_fp8, col_sc)
            if rel_err > MAX_REL_L2_ERR_THRESHOLD:
                raise RuntimeError(f"layer {il} experts {e0}..{e1}: rel_err={rel_err:.4f} exceeds guard {MAX_REL_L2_ERR_THRESHOLD}")
            err_sum += rel_err
            err_cnt += 1

            out = np.zeros((n, DST_RECORD_BYTES), dtype=np.uint8)
            out[:, :2 * ROW_BYTES] = chunk[:, :2 * ROW_BYTES]
            out[:, 2 * ROW_BYTES:3 * ROW_BYTES] = packed_down.cpu().numpy()
            fh.write(out.tobytes())
        fh.flush()
        os.fsync(fh.fileno())

    del mm
    if tmp_bin.stat().st_size != EXPECTED_8K_LAYER_BYTES:
        raise RuntimeError(f"layer {il}: unexpected size {tmp_bin.stat().st_size} != {EXPECTED_8K_LAYER_BYTES}")
    tmp_bin.replace(dst_bin)
    print(f"layer {il:02d}: {dst_bin.stat().st_size / 1e9:.2f} GB, mean_rel_l2={err_sum / err_cnt:.4f}, {time.time() - t0:.1f} s",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inplace", action="store_true", help="1 層ずつ変換・誤差検証後に元ファイルを atomic 置換する")
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    if args.inplace:
        src_dir = dst_dir = Path(args.paths[0])
        layers = [int(x) for x in args.paths[1:]] or list(range(40))
    else:
        if len(args.paths) < 2:
            sys.exit("usage: python3 repack_down_mxfp4_r844.py src_pack_dir dst_pack_dir [layers...]")
        src_dir, dst_dir = Path(args.paths[0]), Path(args.paths[1])
        layers = [int(x) for x in args.paths[2:]] or list(range(40))
        dst_dir.mkdir(parents=True, exist_ok=True)
    for il in layers:
        convert_layer(src_dir, dst_dir, il, args.inplace)
    # 全 40 層が 8 KB 形式になったことを確認してから meta.json を更新する
    all_8k = all((dst_dir / f"hot-{il:02d}.bin").exists() and
                 (dst_dir / f"hot-{il:02d}.bin").stat().st_size == EXPECTED_8K_LAYER_BYTES
                 for il in range(40))
    if all_8k:
        (dst_dir / "meta.json").write_text(json.dumps({
            "h": N_FF,
            "experts": N_EXPERT,
            "ff": N_FF,
            "record": DST_RECORD_BYTES,
            "format": "mxfp4-8k-r844",
            "gate_row": ROW_BYTES,
            "up_row": ROW_BYTES,
            "down_unit": ROW_BYTES,
            "down_format": "mxfp4 column (scales[160] | ggml qs[2560]) + 32 B pad",
        }, indent=2) + "\n")
    print(f"done (all_8k={all_8k})", flush=True)


if __name__ == "__main__":
    main()
