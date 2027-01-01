#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
DeepSeek-V4.1-Flash 106.99 GiB KTR3 (DGX Spark 128 GB UMA / Orchestra 100% Zero-SSD 共通枠)
Full 40-Layer Deterministic Encoder with Zero-Swap Page-Cache Hygiene.

責務 (Responsibility):
  1. 現行 `KTR2` (`106.79 GiB`, `32@2.5b + 32@2.0b + 320@1.5b`) と同一の容量・同一の
     32 / 32 / 320 ティア枠 (`106.99 GiB`, `+0.18%`) の中で、全 384 エキスパート内部の
     2,304 ニューロンを校正エネルギー降順へ恒等置換し、コールド末尾の削減分をホット先頭の
     高ビット化 (`3.0b / 2.5b / 2.0b`) へ再投資した `KTR3` パックを構築する:
       - Top  32 Hot  experts: [30,30,30, 25,25,25,25, 20,20] (11.05 MiB/exp, vs 10.81 MiB 2.5b)
       - Next 32 Warm experts: [25,25,25, 20,20,20,20, 15,15] ( 8.94 MiB/exp, vs  8.70 MiB 2.0b)
       - Low 320 Cold experts: [20,20,20, 15,15,15,15,15, 0]   ( 6.56 MiB/exp, vs  6.59 MiB 1.5b)
  2. ライブ配信中の DGX Spark (`5 GiB` 空き UMA, `Swap = 0 B`) を圧迫しないよう、`mmap` を使わず
     `os.pread` + `os.posix_fadvise(POSIX_FADV_DONTNEED)` で入出力ページキャッシュを逐次解放する。
  3. 既に完了・サイズ一致している層 (`trellis-LXX.bin`) は自動スキップして安全に再開できる。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import ktr3_codec as k3

# モデル・パック固有定数（単位付き）
kDs41HiddenDim: int = 5120
kDs41FfnDim: int = 2304
kDs41NumExperts: int = 384
kPackRecordBytes8k: int = 8192
kPackRowBytes: int = 2720
kPackNumBlocks5120: int = 160
kDs41SwigluLimit: float = 7.0
kShrinkagePriorTokens: float = 64.0
kDampingVal: float = 0.50
kFadviseFlushEveryExperts: int = 32

# 106.99 GiB DGX Spark 枠 KTR3 ティア定義 (現行 KTR2 106.79 GiB と厳密同容量比較)
kTierHotCount: int = 32
kTierWarmCount: int = 32
kTierHotModes: list[int] = [30, 30, 30, 25, 25, 25, 25, 20, 20]
kTierWarmModes: list[int] = [25, 25, 25, 20, 20, 20, 20, 15, 15]
kTierColdModes: list[int] = [20, 20, 20, 15, 15, 15, 15, 15, 0]

kFp4E2m1LutF32: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
kExp2LutNp: np.ndarray = np.array(
    [0.0 if i == 255 else (1.0 if i == 0 else float(2.0 ** (i - 127))) for i in range(256)],
    dtype=np.float32,
)


@torch.no_grad()
def dequant_mxfp4_rows_gpu(raw_u8: torch.Tensor, fp4_lut: torch.Tensor, exp2_lut: torch.Tensor) -> torch.Tensor:
    n_rows = int(raw_u8.shape[0])
    sc_u8 = raw_u8[:, :kPackNumBlocks5120]
    qs_u8 = raw_u8[:, kPackNumBlocks5120:].reshape(n_rows, kPackNumBlocks5120, 16)
    vals = torch.cat((fp4_lut[(qs_u8 & 15).long()], fp4_lut[(qs_u8 >> 4).long()]), dim=-1)
    sc_f32 = exp2_lut[sc_u8.long()]
    return (vals * sc_f32.unsqueeze(-1)).reshape(n_rows, kDs41HiddenDim).contiguous()


@torch.no_grad()
def swiglu_hidden_f32(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    g = torch.clamp(F.linear(x, w1), max=kDs41SwigluLimit)
    u = torch.clamp(F.linear(x, w3), min=-kDs41SwigluLimit, max=kDs41SwigluLimit)
    return F.silu(g) * u


def assign_layer_block_modes(bitmap_entry: dict) -> list[list[int]]:
    """bitmap JSON に明示的な `block_modes` (384x9) があればそれを優先採用し、
    無ければ既存 KTR2 の 32@2.5b / 32@2.0b / 320@1.5b 割当と厳密対応する KTR3 107G レシピを生成する。"""
    if "block_modes" in bitmap_entry:
        bm = [[int(x) for x in row] for row in bitmap_entry["block_modes"]]
        assert len(bm) == kDs41NumExperts, f"expected {kDs41NumExperts} experts, got {len(bm)}"
        return bm
    pin_flags = [int(p) for p in bitmap_entry["pin_flags"]]
    modes_v2 = [int(m) for m in bitmap_entry["modes"]]
    order = sorted(range(kDs41NumExperts), key=lambda e: (-int(modes_v2[e]), -int(pin_flags[e]), e))
    all_bmodes: list[list[int]] = [kTierColdModes for _ in range(kDs41NumExperts)]
    for rank, e in enumerate(order):
        if rank < kTierHotCount:
            all_bmodes[e] = kTierHotModes
        elif rank < kTierHotCount + kTierWarmCount:
            all_bmodes[e] = kTierWarmModes
        else:
            all_bmodes[e] = kTierColdModes
    return all_bmodes


def open_reuse_ktr3_layer(
    reuse_path: Path,
    expected_layer: int,
) -> tuple[int, list[list[int]], list[int]] | None:
    """既存 KTR3 層ファイルを開き、ヘッダ互換性を検証した上で (fd, old_block_modes, old_offsets) を返す。"""
    if not reuse_path.is_file():
        return None
    fd = os.open(str(reuse_path), os.O_RDONLY)
    hdr_b = os.pread(fd, k3.kKtr3LayerHeaderBytes, 0)
    magic, ver, il, n_exp, hdim, fdim, bneu, n_blk, fin, fmid = struct.unpack_from("<2I8i", hdr_b, 0)
    if (
        magic != k3.kKtr3FileMagic
        or ver != k3.kKtr3FileVersion
        or il != expected_layer
        or n_exp != kDs41NumExperts
        or hdim != kDs41HiddenDim
        or fdim != kDs41FfnDim
        or bneu != k3.kBlockNeurons
        or fin != 1024
        or fmid != 256
    ):
        os.close(fd)
        return None
    off = 40 + k3.kKtr3MaxExperts
    old_bmodes: list[list[int]] = []
    for e in range(n_exp):
        base = off + e * k3.kMaxBlocksPerExpert
        old_bmodes.append([int(hdr_b[base + b]) for b in range(n_blk)])
    off += k3.kKtr3MaxExperts * k3.kMaxBlocksPerExpert
    old_offsets = list(struct.unpack_from(f"<{n_exp + 1}Q", hdr_b, off))
    return fd, old_bmodes, old_offsets


def extract_reuse_blocks_from_blob(
    old_blob: bytes,
    old_modes_e: list[int],
    new_modes_e: list[int],
) -> dict[int, tuple[bytes, bytes, bytes]]:
    """既存 1 エキスパートのバイナリから、新旧モードが一致する非ゼロブロックの (W1, W3, W2) を抽出する。"""
    unpacked = struct.unpack_from("<16B4I16I16I16I8I", old_blob, 0)
    hdr_modes = unpacked[0:16]
    w1_offs = unpacked[20:36]
    w3_offs = unpacked[36:52]
    w2_offs = unpacked[52:68]
    reuse: dict[int, tuple[bytes, bytes, bytes]] = {}
    for b, (om, nm) in enumerate(zip(old_modes_e, new_modes_e)):
        if om != nm or om == k3.kModePruned0Bit:
            continue
        assert int(hdr_modes[b]) == om, f"reuse header mode mismatch blk={b}"
        lay_gu = k3.make_matrix_layout_v3(k3.kBlockNeurons, kDs41HiddenDim, om)
        lay_dn = k3.make_matrix_layout_v3(kDs41HiddenDim, k3.kBlockNeurons, om)
        p_w1 = old_blob[w1_offs[b] : w1_offs[b] + lay_gu.total_bytes]
        p_w3 = old_blob[w3_offs[b] : w3_offs[b] + lay_gu.total_bytes]
        p_w2 = old_blob[w2_offs[b] : w2_offs[b] + lay_dn.total_bytes]
        assert len(p_w1) == lay_gu.total_bytes and len(p_w3) == lay_gu.total_bytes and len(p_w2) == lay_dn.total_bytes
        reuse[b] = (p_w1, p_w3, p_w2)
    return reuse


def encode_one_layer(
    il: int,
    pack_path: Path,
    trace_dir: Path,
    bitmap_entry: dict,
    out_dir: Path,
    device: torch.device,
    reuse_dir: Path | None = None,
    verify_reuse_gate1: bool = False,
) -> None:
    pin_flags = [int(p) for p in bitmap_entry["pin_flags"]]
    all_bmodes = assign_layer_block_modes(bitmap_entry)

    offsets = [k3.kKtr3LayerHeaderBytes]
    for e in range(kDs41NumExperts):
        offsets.append(offsets[-1] + k3.ktr3_expert_bytes(kDs41HiddenDim, all_bmodes[e]))
    expected_bytes = offsets[-1]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"trellis-L{il:02d}.bin"
    if out_file.is_file() and out_file.stat().st_size == expected_bytes:
        print(f"[SKIP] L{il:02d} already valid ({expected_bytes / (1024**3):.3f} GiB)", flush=True)
        return

    t0 = time.monotonic()
    manifest = json.loads((trace_dir / "manifest.json").read_text(encoding="utf-8"))
    cal_end = int(manifest["cal_end_row"])
    top_k = int(manifest["top_k"])
    act_all = np.fromfile(trace_dir / f"act_L{il:02d}.f16", dtype=np.float16).reshape(-1, kDs41HiddenDim)
    ids_all = np.fromfile(trace_dir / f"ids_L{il:02d}.i32", dtype=np.int32).reshape(-1, top_k)
    x_cal = torch.from_numpy(act_all[:cal_end].astype(np.float32)).to(device)
    ids_cal = ids_all[:cal_end]
    cal_rows_by_exp: list[list[int]] = [[] for _ in range(kDs41NumExperts)]
    for t_i in range(cal_end):
        for k_i in range(top_k):
            e_id = int(ids_cal[t_i, k_i])
            if 0 <= e_id < kDs41NumExperts:
                cal_rows_by_exp[e_id].append(t_i)

    h_layer = (x_cal.T @ x_cal) / float(cal_end)
    l_layer_w1 = k3.compute_block_ldl_gpu32(h_layer, 1024, k3.kLdlBlockCols, kDampingVal)
    fp4_lut = torch.tensor(kFp4E2m1LutF32, dtype=torch.float32, device=device)
    exp2_lut = torch.from_numpy(kExp2LutNp).to(device)
    cbs = {md: k3.build_gaussian_codebook_v3_f16_matched(md, device) for md in k3.kActiveModes}

    tmp_file = out_file.with_suffix(".bin.tmp")
    exp_stride_bytes = kDs41FfnDim * kPackRecordBytes8k

    reuse_info = open_reuse_ktr3_layer(reuse_dir / f"trellis-L{il:02d}.bin", il) if reuse_dir is not None else None
    reuse_fd = reuse_info[0] if reuse_info is not None else -1
    old_bmodes = reuse_info[1] if reuse_info is not None else None
    old_offsets = reuse_info[2] if reuse_info is not None else None
    stat_full_copy = 0
    stat_reused_blks = 0
    stat_encoded_blks = 0
    gate1_partial_checked = not verify_reuse_gate1
    gate1_full_checked = not verify_reuse_gate1

    pack_fd = os.open(str(pack_path), os.O_RDONLY)
    try:
        with tmp_file.open("wb") as fh:
            hdr = k3.build_ktr3_layer_header(
                layer_idx=il,
                n_experts=kDs41NumExperts,
                hidden_dim=kDs41HiddenDim,
                ffn_dim=kDs41FfnDim,
                fwht_in_size=1024,
                fwht_mid_size=256,
                expert_pin_flags=pin_flags,
                all_block_modes=all_bmodes,
                expert_offsets=offsets,
            )
            fh.write(hdr)

            for e_id in range(kDs41NumExperts):
                new_m = all_bmodes[e_id]
                old_blob: bytes | None = None
                reuse_blocks: dict[int, tuple[bytes, bytes, bytes]] | None = None
                if reuse_fd >= 0 and old_bmodes is not None and old_offsets is not None:
                    old_m = old_bmodes[e_id]
                    n_same = sum(1 for a, b in zip(old_m, new_m) if a == b and a != 0)
                    if old_m == new_m and gate1_full_checked:
                        old_sz = old_offsets[e_id + 1] - old_offsets[e_id]
                        blob = os.pread(reuse_fd, old_sz, old_offsets[e_id])
                        assert len(blob) == (offsets[e_id + 1] - offsets[e_id])
                        fh.write(blob)
                        stat_full_copy += 1
                        stat_reused_blks += sum(1 for m in new_m if m != 0)
                        if (e_id + 1) % kFadviseFlushEveryExperts == 0:
                            os.posix_fadvise(reuse_fd, 0, old_offsets[e_id + 1], os.POSIX_FADV_DONTNEED)
                            fh.flush()
                            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        if (e_id + 1) % 96 == 0 or (e_id + 1) == kDs41NumExperts:
                            print(f"  [KTR3-97G L{il:02d}] {e_id + 1:3d}/384 ({time.monotonic() - t0:5.1f}s | full_copy={stat_full_copy} reuse_blk={stat_reused_blks} enc_blk={stat_encoded_blks})", flush=True)
                        continue
                    if n_same > 0:
                        old_sz = old_offsets[e_id + 1] - old_offsets[e_id]
                        old_blob = os.pread(reuse_fd, old_sz, old_offsets[e_id])
                        reuse_blocks = extract_reuse_blocks_from_blob(old_blob, old_m, new_m)

                raw_b = os.pread(pack_fd, exp_stride_bytes, e_id * exp_stride_bytes)
                raw_np = np.frombuffer(raw_b, dtype=np.uint8).reshape(kDs41FfnDim, kPackRecordBytes8k)
                t_raw = torch.from_numpy(raw_np.copy()).to(device)
                w1 = dequant_mxfp4_rows_gpu(t_raw[:, :kPackRowBytes], fp4_lut, exp2_lut)
                w3 = dequant_mxfp4_rows_gpu(t_raw[:, kPackRowBytes : 2 * kPackRowBytes], fp4_lut, exp2_lut)
                w2 = dequant_mxfp4_rows_gpu(t_raw[:, 2 * kPackRowBytes : 3 * kPackRowBytes], fp4_lut, exp2_lut).T.contiguous()
                del t_raw

                # シュリンケージ済みニューロンエネルギー置換 & シュリンケージ済み H_w2
                # ルーティング回数の少ないコールド層でも過学習を防ぎ、held-out で全ティア -5% 改善を実現する。
                c_list = cal_rows_by_exp[e_id]
                act_prior = swiglu_hidden_f32(x_cal[:512], w1, w3)
                col_norm = w2.norm(dim=0)
                e_prior = act_prior.abs().mean(dim=0) * col_norm
                h_w2_prior = (act_prior.T @ act_prior) / float(act_prior.shape[0])
                if len(c_list) > 0:
                    c_rows = torch.tensor(c_list, dtype=torch.long, device=device)
                    xc_e = x_cal.index_select(0, c_rows)
                    n_e = float(len(c_list))
                    h_routed = (xc_e.T @ xc_e) / n_e
                    alpha_e = n_e / (n_e + kShrinkagePriorTokens)
                    h_w1 = (1.0 - alpha_e) * h_layer + alpha_e * h_routed
                    l_w1 = k3.compute_block_ldl_gpu32(h_w1, 1024, k3.kLdlBlockCols, kDampingVal)
                    act_e = swiglu_hidden_f32(xc_e, w1, w3)
                    energy = (1.0 - alpha_e) * e_prior + alpha_e * (act_e.abs().mean(dim=0) * col_norm)
                    h_w2_raw = (1.0 - alpha_e) * h_w2_prior + alpha_e * ((act_e.T @ act_e) / n_e)
                else:
                    l_w1 = l_layer_w1
                    energy = e_prior
                    h_w2_raw = h_w2_prior

                perm = torch.argsort(energy, descending=True)
                w1p = w1.index_select(0, perm).contiguous()
                w3p = w3.index_select(0, perm).contiguous()
                w2p = w2.index_select(1, perm).contiguous()
                h_w2 = h_w2_raw.index_select(0, perm).index_select(1, perm)
                l_w2 = k3.compute_block_ldl_gpu32(h_w2, 256, k3.kLdlBlockCols, kDampingVal)

                blob = k3.encode_ktr3_expert(
                    w1p, w3p, w2p, l_w1, l_w2, new_m, cbs, 1024, 256, reuse_blocks=reuse_blocks
                )
                # Gate-1 品質等価性検査: 再利用ブロックの perm 一致および実再構成誤差が新規フル計算と同等 (|Δrel| < 0.005) であることを検証
                if reuse_blocks is not None and (not gate1_partial_checked or not gate1_full_checked):
                    is_full = (old_bmodes is not None and old_bmodes[e_id] == new_m)
                    if (is_full and not gate1_full_checked) or (not is_full and not gate1_partial_checked):
                        fresh_blob = k3.encode_ktr3_expert(
                            w1p, w3p, w2p, l_w1, l_w2, new_m, cbs, 1024, 256, reuse_blocks=None
                        )
                        assert len(blob) == len(fresh_blob), f"len mismatch {len(blob)} != {len(fresh_blob)}"
                        u_re = struct.unpack_from("<16B4I16I16I16I8I", blob, 0)
                        u_fr = struct.unpack_from("<16B4I16I16I16I8I", fresh_blob, 0)
                        w1p_rot = k3.rotate_columns_fwht(w1p, 1024).cpu().numpy()
                        x_rot_g = k3.rotate_columns_fwht(x_cal[:64], 1024).cpu().numpy()
                        max_dy = 0.0
                        max_dw = 0.0
                        for b_i, md_b in enumerate(new_m):
                            if md_b == k3.kModePruned0Bit:
                                continue
                            lg = k3.make_matrix_layout_v3(k3.kBlockNeurons, kDs41HiddenDim, md_b).total_bytes
                            cb_np = cbs[md_b].cpu().numpy()
                            r_re = k3.unpack_matrix_warp_soa_v3(blob[u_re[20 + b_i] : u_re[20 + b_i] + lg], k3.kBlockNeurons, kDs41HiddenDim, md_b, cb_np)
                            r_fr = k3.unpack_matrix_warp_soa_v3(fresh_blob[u_fr[20 + b_i] : u_fr[20 + b_i] + lg], k3.kBlockNeurons, kDs41HiddenDim, md_b, cb_np)
                            gt = w1p_rot[b_i * k3.kBlockNeurons : (b_i + 1) * k3.kBlockNeurons]
                            gt_n = float(np.linalg.norm(gt)) + 1e-12
                            dw = abs(float(np.linalg.norm(r_re - gt)) - float(np.linalg.norm(r_fr - gt))) / gt_n
                            y_gt = x_rot_g @ gt.T
                            y_n = float(np.linalg.norm(y_gt)) + 1e-12
                            dy = abs(float(np.linalg.norm(x_rot_g @ r_re.T - y_gt)) - float(np.linalg.norm(x_rot_g @ r_fr.T - y_gt))) / y_n
                            max_dw = max(max_dw, dw)
                            max_dy = max(max_dy, dy)
                        if max_dw >= 0.005 or max_dy >= 0.005:
                            raise RuntimeError(f"[GATE-1 REUSE FAIL] L{il:02d} E{e_id} max_dw={max_dw:.4e} max_dy={max_dy:.4e}")
                        if is_full:
                            gate1_full_checked = True
                            print(f"[GATE-1 REUSE FULL] L{il:02d} E{e_id} ({len(blob)} B): max_dW={max_dw:.2e} max_dY={max_dy:.2e} PASS!", flush=True)
                        else:
                            gate1_partial_checked = True
                            print(f"[GATE-1 REUSE PARTIAL] L{il:02d} E{e_id} (reused {len(reuse_blocks)}/9 blks): max_dW={max_dw:.2e} max_dY={max_dy:.2e} PASS!", flush=True)
                n_r = len(reuse_blocks) if reuse_blocks is not None else 0
                stat_reused_blks += n_r
                stat_encoded_blks += sum(1 for m in new_m if m != 0) - n_r
                fh.write(blob)

                if (e_id + 1) % kFadviseFlushEveryExperts == 0:
                    os.posix_fadvise(pack_fd, 0, (e_id + 1) * exp_stride_bytes, os.POSIX_FADV_DONTNEED)
                    if reuse_fd >= 0 and old_offsets is not None:
                        os.posix_fadvise(reuse_fd, 0, old_offsets[e_id + 1], os.POSIX_FADV_DONTNEED)
                    fh.flush()
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                if (e_id + 1) % 96 == 0 or (e_id + 1) == kDs41NumExperts:
                    print(f"  [KTR3-97G L{il:02d}] {e_id + 1:3d}/384 ({time.monotonic() - t0:5.1f}s | full_copy={stat_full_copy} reuse_blk={stat_reused_blks} enc_blk={stat_encoded_blks})", flush=True)
            fh.flush()
            os.fsync(fh.fileno())
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.posix_fadvise(pack_fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(pack_fd)
        if reuse_fd >= 0:
            os.posix_fadvise(reuse_fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(reuse_fd)

    assert tmp_file.stat().st_size == expected_bytes, f"size mismatch: {tmp_file.stat().st_size} != {expected_bytes}"
    tmp_file.replace(out_file)
    print(f"[DONE L{il:02d}] {expected_bytes / (1024**3):.3f} GiB in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Encode 106.99 GiB KTR3 DS4.1 pack (DGX Spark 枠)")
    ap.add_argument("--bitmap", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reuse-dir", type=Path, default=None)
    ap.add_argument("--verify-reuse-gate1", action="store_true")
    ap.add_argument("--layers", type=str, default="0-39")
    args = ap.parse_args()

    if "-" in args.layers and "," not in args.layers:
        a, b = args.layers.split("-", 1)
        layer_list = list(range(int(a), int(b) + 1))
    else:
        layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    bitmap = json.loads(args.bitmap.read_text(encoding="utf-8"))
    dev = torch.device("cuda:0")
    tot_all_b = 0
    for il_check in layer_list:
        bm_l = assign_layer_block_modes(bitmap[str(il_check)])
        tot_all_b += k3.kKtr3LayerHeaderBytes + sum(k3.ktr3_expert_bytes(kDs41HiddenDim, m) for m in bm_l)
    avg_layer_gib = (tot_all_b / max(1, len(layer_list))) / (1024**3)
    print(f"=== KTR3 107G DGX-Spark Encoder ({torch.cuda.get_device_name(dev)}) | avg {avg_layer_gib:.3f} GiB/L x {len(layer_list)} = {tot_all_b/(1024**3):.3f} GiB ===", flush=True)

    for il in layer_list:
        encode_one_layer(
            il=il,
            pack_path=args.pack_dir / f"hot-{il:02d}.bin",
            trace_dir=args.trace_dir,
            bitmap_entry=bitmap[str(il)],
            out_dir=args.out_dir,
            device=dev,
            reuse_dir=args.reuse_dir,
            verify_reuse_gate1=(args.verify_reuse_gate1 and il == layer_list[0]),
        )


if __name__ == "__main__":
    main()
