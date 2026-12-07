"""KISNnoichigeki v2 (R851): Build 12 KB page-aligned lossless FP8-down unit pack.

責務（Responsibilities）:
  - 公式 DeepSeek-V4.1-Flash-1017 の safetensors（MXFP4 routed experts）と、
    既存のユニット頻度順（hot-units-LL.u16）から、40 層分のユニットパックを構築する。
  - 1 ユニットのレコードを 12,288 B（4,096 B × 3 ページ完全整列）に整列し、
    NVMe RAID0（Tier-3）→ Pinned DRAM（Tier-2）のゼロコピー O_DIRECT + io_uring DMA を可能にする。
  - 有効ペイロードは先頭 10,576 B（gate MXFP4 2,720 B + up MXFP4 2,720 B +
    down FP8 E4M3 5,120 B + down 列 E8M0 スケール 1 B + 16 B 整列余白 15 B）で、
    Tier-1 RTX 3090 VRAM へ昇格する際は先頭 10,576 B のみ詰めて配置できる。

ここでは扱わないこと（Out of Scope）:
  - Dense / Attention / Engram の GGUF 変換や SVD スケッチ生成は行わない。

安全性・検証（Verification Invariant）:
  - 各層は .tmp へ完全書き出し後に原子リネームし、再開時にサイズ一致済みの層のみスキップする。
  - 層 0 に対してパック書き戻し値と元 safetensors デコード値の数値一致検査を実施し、
    gate / up の相対 L2 誤差 == 0.0、down の相対 L2 誤差 < 1e-4 を確認する。
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time

import numpy as np
import torch

# モデル固有定数（DeepSeek-V4.1-Flash-1017）
MODEL_NUM_LAYERS = 40
MODEL_NUM_EXPERTS = 384
MODEL_FFN_DIM = 2304
MODEL_HIDDEN_DIM = 5120

# 量子化・レコード配置定数（単位付き）
MXFP4_BLOCK_ELEMENTS = 32
MXFP4_BLOCK_BYTES = 17
MXFP4_ROW_BYTES = (MODEL_HIDDEN_DIM // MXFP4_BLOCK_ELEMENTS) * MXFP4_BLOCK_BYTES  # 2,720 B
DOWN_FP8_BYTES = MODEL_HIDDEN_DIM                                                 # 5,120 B
DOWN_SCALE_BYTES = 1                                                              # 1 B
COMPACT_ALIGN_BYTES = 16
COMPACT_RECORD_BYTES = (
    ((2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES + DOWN_SCALE_BYTES) + COMPACT_ALIGN_BYTES - 1)
    // COMPACT_ALIGN_BYTES
) * COMPACT_ALIGN_BYTES                                                           # 10,576 B
PAGE_ALIGN_BYTES = 4096
PACKED_RECORD_BYTES = (
    (COMPACT_RECORD_BYTES + PAGE_ALIGN_BYTES - 1) // PAGE_ALIGN_BYTES
) * PAGE_ALIGN_BYTES                                                              # 12,288 B (4 KB x 3)
EXPECTED_LAYER_FILE_BYTES = MODEL_NUM_EXPERTS * MODEL_FFN_DIM * PACKED_RECORD_BYTES

# FP4 -> FP8 E4M3 無劣化列変換の指数範囲定数
# FP4 最大値 6 = 1.5 * 2^2、E4M3 最大値 448 = 1.75 * 2^8 -> 指数差 6 までオーバーフローせず格納可能。
DOWN_HEADROOM_EXP = 6
# 列最大指数から 14 下（E4M3 subnormal 2^-9）までは丸め誤差なしで表現可能。
DOWN_EXACT_SPAN_EXP = 14
E8M0_MAX_CODE = 254
E8M0_BIAS = 127
SAFETENSORS_HEADER_LEN_BYTES = 8
FP4_DECODE_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# 実行・検証既定値
DEFAULT_PARALLEL_WORKERS = 6
VERIFY_EXPERT_INDICES = (0, 191, 383)
VERIFY_UNIT_INDICES = (0, 17, 1023, 2303)
VERIFY_MAX_DOWN_REL_L2 = 1e-4


def read_safetensors_header(path: Path):
    """safetensors の JSON ヘッダとデータ開始オフセット（バイト）を返す。"""
    with open(path, "rb") as fh:
        header_len_bytes = struct.unpack("<Q", fh.read(SAFETENSORS_HEADER_LEN_BYTES))[0]
        header = json.loads(fh.read(header_len_bytes))
    return header, SAFETENSORS_HEADER_LEN_BYTES + header_len_bytes


class OfficialShardReader:
    """単一ワーカープロセス内で safetensors シャードを遅延オープンして pread するリーダー。"""

    def __init__(self, official_dir: Path, weight_map: dict):
        self.official_dir = official_dir
        self.weight_map = weight_map
        self.headers = {}
        self.fds = {}

    def read_u8_tensor(self, tensor_name: str) -> np.ndarray:
        shard_name = self.weight_map[tensor_name]
        if shard_name not in self.headers:
            shard_path = self.official_dir / shard_name
            self.headers[shard_name] = read_safetensors_header(shard_path)
            self.fds[shard_name] = os.open(shard_path, os.O_RDONLY)
        header, data_start_bytes = self.headers[shard_name]
        entry = header[tensor_name]
        off_start_bytes, off_end_bytes = entry["data_offsets"]
        raw = os.pread(
            self.fds[shard_name],
            off_end_bytes - off_start_bytes,
            data_start_bytes + off_start_bytes,
        )
        return np.frombuffer(raw, dtype=np.uint8).reshape(entry["shape"])

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


def pack_ggml_mxfp4_rows(codes_packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """公式 MXFP4 行 [rows, cols/2] + E8M0 [rows, cols/32] を ggml 並びの行パックへ変換する（無劣化）。"""
    rows, half_cols = codes_packed.shape
    num_blocks = (half_cols * 2) // MXFP4_BLOCK_ELEMENTS
    raw = codes_packed.reshape(rows, num_blocks, MXFP4_BLOCK_ELEMENTS // 2)
    codes = np.empty((rows, num_blocks, MXFP4_BLOCK_ELEMENTS), dtype=np.uint8)
    codes[:, :, 0::2] = raw & 0x0F
    codes[:, :, 1::2] = raw >> 4
    half_blk = MXFP4_BLOCK_ELEMENTS // 2
    qs = codes[:, :, :half_blk] | (codes[:, :, half_blk:] << 4)
    return np.concatenate(
        [scale.reshape(rows, num_blocks), qs.reshape(rows, num_blocks * half_blk)],
        axis=1,
    )


def pack_lossless_fp8_down_columns(codes_packed: np.ndarray, scale: np.ndarray):
    """公式 MXFP4 w2 [HIDDEN, FFN/2] + E8M0 [HIDDEN, FFN/32] を列単位 FP8 E4M3 へ変換する。"""
    codes = np.empty((MODEL_HIDDEN_DIM, MODEL_FFN_DIM), dtype=np.uint8)
    codes[:, 0::2] = codes_packed & 0x0F
    codes[:, 1::2] = codes_packed >> 4
    exp_row = np.repeat(scale.astype(np.int32), MXFP4_BLOCK_ELEMENTS, axis=1)
    nonzero_mask = (codes & 0x07) != 0
    col_max_exp = np.where(nonzero_mask, exp_row, -1).max(axis=0)
    col_scale = np.clip(col_max_exp - DOWN_HEADROOM_EXP, 0, E8M0_MAX_CODE)
    exp_shift = exp_row - col_scale[None, :]
    scaled_values = FP4_DECODE_TABLE[codes] * np.exp2(exp_shift.astype(np.float32))
    lossy_count = int(
        (nonzero_mask & (exp_row < (col_max_exp[None, :] - DOWN_EXACT_SPAN_EXP))).sum()
    )
    fp8_cols = (
        torch.from_numpy(np.ascontiguousarray(scaled_values.T))
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .numpy()
    )
    return fp8_cols, col_scale.astype(np.uint8), lossy_count


def decode_packed_mxfp4_row(row_bytes: np.ndarray) -> np.ndarray:
    """検証用：パック済み ggml 並び MXFP4 行（2,720 B）を float32 [5120] へ復号する。"""
    num_blocks = MODEL_HIDDEN_DIM // MXFP4_BLOCK_ELEMENTS
    half_blk = MXFP4_BLOCK_ELEMENTS // 2
    scales = row_bytes[:num_blocks].astype(np.int32)
    qs = row_bytes[num_blocks : num_blocks + num_blocks * half_blk].reshape(num_blocks, half_blk)
    codes = np.empty((num_blocks, MXFP4_BLOCK_ELEMENTS), dtype=np.uint8)
    codes[:, :half_blk] = qs & 0x0F
    codes[:, half_blk:] = qs >> 4
    mult = np.exp2((scales - E8M0_BIAS).astype(np.float32))[:, None]
    return (FP4_DECODE_TABLE[codes] * mult).reshape(MODEL_HIDDEN_DIM)


def decode_official_mxfp4_matrix(codes_packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """検証用：公式 safetensors の MXFP4 行列を float32 へ復号する。"""
    rows, half_cols = codes_packed.shape
    cols = half_cols * 2
    codes = np.empty((rows, cols), dtype=np.uint8)
    codes[:, 0::2] = codes_packed & 0x0F
    codes[:, 1::2] = codes_packed >> 4
    exp_full = np.repeat(scale.astype(np.int32) - E8M0_BIAS, MXFP4_BLOCK_ELEMENTS, axis=1)
    return FP4_DECODE_TABLE[codes] * np.exp2(exp_full.astype(np.float32))


def verify_layer_pack(layer_idx: int, official_dir: Path, weight_map: dict, out_dir: Path) -> dict:
    """生成済み hot-LL.bin を再読込し、公式 safetensors デコード値との数値一致を検証する。"""
    pack_path = out_dir / f"hot-{layer_idx:02d}.bin"
    order_path = out_dir / f"hot-units-{layer_idx:02d}.u16"
    actual_size = pack_path.stat().st_size
    if actual_size != EXPECTED_LAYER_FILE_BYTES:
        raise RuntimeError(
            f"Layer {layer_idx}: size mismatch {actual_size} != {EXPECTED_LAYER_FILE_BYTES}"
        )

    order = np.fromfile(order_path, dtype=np.uint16).reshape(MODEL_NUM_EXPERTS, MODEL_FFN_DIM)
    reader = OfficialShardReader(official_dir, weight_map)
    max_gate_rel = 0.0
    max_up_rel = 0.0
    max_down_rel = 0.0
    try:
        with open(pack_path, "rb") as fh:
            for exp_idx in VERIFY_EXPERT_INDICES:
                prefix = f"layers.{layer_idx}.ffn.experts.{exp_idx}."
                ref_gate = decode_official_mxfp4_matrix(
                    reader.read_u8_tensor(prefix + "w1.weight"),
                    reader.read_u8_tensor(prefix + "w1.scale"),
                )
                ref_up = decode_official_mxfp4_matrix(
                    reader.read_u8_tensor(prefix + "w3.weight"),
                    reader.read_u8_tensor(prefix + "w3.scale"),
                )
                ref_down = decode_official_mxfp4_matrix(
                    reader.read_u8_tensor(prefix + "w2.weight"),
                    reader.read_u8_tensor(prefix + "w2.scale"),
                )
                for rank_pos in VERIFY_UNIT_INDICES:
                    orig_unit = int(order[exp_idx, rank_pos])
                    file_offset = (
                        (exp_idx * MODEL_FFN_DIM + rank_pos) * PACKED_RECORD_BYTES
                    )
                    fh.seek(file_offset)
                    rec = np.frombuffer(fh.read(PACKED_RECORD_BYTES), dtype=np.uint8)
                    got_gate = decode_packed_mxfp4_row(rec[:MXFP4_ROW_BYTES])
                    got_up = decode_packed_mxfp4_row(rec[MXFP4_ROW_BYTES : 2 * MXFP4_ROW_BYTES])
                    down_fp8_u8 = rec[2 * MXFP4_ROW_BYTES : 2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES]
                    down_col_scale = int(rec[2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES])
                    got_down = (
                        torch.from_numpy(down_fp8_u8.copy())
                        .view(torch.float8_e4m3fn)
                        .to(torch.float32)
                        .numpy()
                        * np.exp2(float(down_col_scale - E8M0_BIAS))
                    )
                    # 末尾のゼロパディング領域がすべて 0 であることも確認する。
                    pad_tail = rec[2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES + DOWN_SCALE_BYTES :]
                    if np.any(pad_tail != 0):
                        raise RuntimeError(
                            f"Layer {layer_idx} exp {exp_idx} rank {rank_pos}: non-zero padding"
                        )

                    exp_gate = ref_gate[orig_unit]
                    exp_up = ref_up[orig_unit]
                    exp_down = ref_down[:, orig_unit]
                    gate_rel = float(np.linalg.norm(got_gate - exp_gate) / (np.linalg.norm(exp_gate) + 1e-12))
                    up_rel = float(np.linalg.norm(got_up - exp_up) / (np.linalg.norm(exp_up) + 1e-12))
                    down_rel = float(np.linalg.norm(got_down - exp_down) / (np.linalg.norm(exp_down) + 1e-12))
                    max_gate_rel = max(max_gate_rel, gate_rel)
                    max_up_rel = max(max_up_rel, up_rel)
                    max_down_rel = max(max_down_rel, down_rel)
    finally:
        reader.close()

    if max_gate_rel != 0.0 or max_up_rel != 0.0 or max_down_rel > VERIFY_MAX_DOWN_REL_L2:
        raise RuntimeError(
            f"Layer {layer_idx} verification FAILED: "
            f"gate={max_gate_rel:.3e}, up={max_up_rel:.3e}, down={max_down_rel:.3e}"
        )
    return {
        "layer": layer_idx,
        "max_gate_rel_l2": max_gate_rel,
        "max_up_rel_l2": max_up_rel,
        "max_down_rel_l2": max_down_rel,
        "status": "PASS",
    }


def build_single_layer(
    layer_idx: int,
    official_dir_str: str,
    order_dir_str: str,
    out_dir_str: str,
    weight_map: dict,
):
    """1 層分の 12 KB 整列 FP8-down パックを構築して原子リネームする。"""
    t0_seconds = time.time()
    official_dir = Path(official_dir_str)
    order_dir = Path(order_dir_str)
    out_dir = Path(out_dir_str)

    out_path = out_dir / f"hot-{layer_idx:02d}.bin"
    out_order_path = out_dir / f"hot-units-{layer_idx:02d}.u16"
    src_order_path = order_dir / f"hot-units-{layer_idx:02d}.u16"

    if out_path.exists() and out_path.stat().st_size == EXPECTED_LAYER_FILE_BYTES:
        if not out_order_path.exists():
            shutil.copy2(src_order_path, out_order_path)
        return layer_idx, 0, 0.0, True

    shutil.copy2(src_order_path, out_order_path)
    order = np.fromfile(out_order_path, dtype=np.uint16).reshape(MODEL_NUM_EXPERTS, MODEL_FFN_DIM)
    tmp_path = out_path.with_suffix(".tmp")

    # マルチプロセス並列時の CPU スレッド過飽和を避けるため、各ワーカー内 PyTorch は 1 スレッド固定。
    torch.set_num_threads(1)
    reader = OfficialShardReader(official_dir, weight_map)
    layer_lossy_count = 0
    rec_buf = np.zeros((MODEL_FFN_DIM, PACKED_RECORD_BYTES), dtype=np.uint8)
    try:
        with open(tmp_path, "wb", buffering=4 * 1024 * 1024) as fh:
            for exp_idx in range(MODEL_NUM_EXPERTS):
                prefix = f"layers.{layer_idx}.ffn.experts.{exp_idx}."
                gate_rows = pack_ggml_mxfp4_rows(
                    reader.read_u8_tensor(prefix + "w1.weight"),
                    reader.read_u8_tensor(prefix + "w1.scale"),
                )
                up_rows = pack_ggml_mxfp4_rows(
                    reader.read_u8_tensor(prefix + "w3.weight"),
                    reader.read_u8_tensor(prefix + "w3.scale"),
                )
                down_cols, col_scale, exp_lossy = pack_lossless_fp8_down_columns(
                    reader.read_u8_tensor(prefix + "w2.weight"),
                    reader.read_u8_tensor(prefix + "w2.scale"),
                )
                layer_lossy_count += exp_lossy
                rec_buf[:, :MXFP4_ROW_BYTES] = gate_rows
                rec_buf[:, MXFP4_ROW_BYTES : 2 * MXFP4_ROW_BYTES] = up_rows
                rec_buf[:, 2 * MXFP4_ROW_BYTES : 2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES] = down_cols
                rec_buf[:, 2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES] = col_scale
                # パディング領域（10,561..12,288）は初期化時の 0 のまま不変。
                fh.write(rec_buf[order[exp_idx]].tobytes())
        os.replace(tmp_path, out_path)
    finally:
        reader.close()

    elapsed_seconds = time.time() - t0_seconds
    return layer_idx, layer_lossy_count, elapsed_seconds, False


def main():
    parser = argparse.ArgumentParser(
        description="Build 12 KB page-aligned lossless FP8-down unit pack for KISNnoichigeki v2."
    )
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--order-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_PARALLEL_WORKERS)
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    parser.add_argument("--verify-layer", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_data = json.loads((args.official_dir / "model.safetensors.index.json").read_text())
    weight_map = index_data["weight_map"]
    target_layers = args.layers if args.layers else list(range(MODEL_NUM_LAYERS))

    lossy_path = args.out_dir / "lossy.json"
    lossy_map = json.loads(lossy_path.read_text()) if lossy_path.exists() else {}

    t_start_seconds = time.time()
    print(
        f"[R851] Building 12 KB page-aligned FP8-down pack: {len(target_layers)} layers, "
        f"record={PACKED_RECORD_BYTES} B (compact={COMPACT_RECORD_BYTES} B), workers={args.workers}",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                build_single_layer,
                layer_idx,
                str(args.official_dir),
                str(args.order_dir),
                str(args.out_dir),
                weight_map,
            ): layer_idx
            for layer_idx in target_layers
        }
        completed = 0
        for fut in as_completed(futures):
            layer_idx, layer_lossy, elapsed_s, skipped = fut.result()
            completed += 1
            if not skipped:
                lossy_map[str(layer_idx)] = layer_lossy
                lossy_path.write_text(json.dumps(lossy_map, indent=2, sort_keys=True))
            tag = "SKIP" if skipped else f"{elapsed_s:.1f}s lossy={layer_lossy}"
            print(
                f"  [{completed:2d}/{len(target_layers):2d}] layer {layer_idx:02d}: {tag}",
                flush=True,
            )

    # メタデータ出力（既存 R844/R845 と互換の record フィールドに加え、compact / page_align を明記）
    meta = {
        "format": "mxfp4-fp8down-12k-r851",
        "down_format": "fp8_e4m3",
        "layers": MODEL_NUM_LAYERS,
        "experts": MODEL_NUM_EXPERTS,
        "n_ff": MODEL_FFN_DIM,
        "n_embd": MODEL_HIDDEN_DIM,
        "record": PACKED_RECORD_BYTES,
        "compact_record": COMPACT_RECORD_BYTES,
        "page_align_bytes": PAGE_ALIGN_BYTES,
        "row_bytes": MXFP4_ROW_BYTES,
        "down_off": 2 * MXFP4_ROW_BYTES,
        "down_bytes": DOWN_FP8_BYTES,
        "down_scale_off": 2 * MXFP4_ROW_BYTES + DOWN_FP8_BYTES,
        "down_headroom_exp": DOWN_HEADROOM_EXP,
        "down_exact_span_exp": DOWN_EXACT_SPAN_EXP,
        "official_source": str(args.official_dir),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    if args.verify_layer in target_layers:
        verify_result = verify_layer_pack(
            args.verify_layer, args.official_dir, weight_map, args.out_dir
        )
        (args.out_dir / "verify_layer0.json").write_text(
            json.dumps(verify_result, indent=2) + "\n"
        )
        print(f"[R851] VERIFY {verify_result}", flush=True)

    total_s = time.time() - t_start_seconds
    print(f"[R851] DONE all {len(target_layers)} layers in {total_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
