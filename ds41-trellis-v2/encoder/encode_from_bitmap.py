#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Deterministic Unified v=2 Bitshift Trellis Encoder (`KTR2` binary builder).

Responsibility:
  1. Read the fixed per-layer rate & priority recipe (`configs/bitmap_flagship_106g.json`),
     8KB MXFP4 expert pack files (`hot-00..39.bin`), and optional activation covariance traces.
  2. Encode all 384 experts per layer via LDLQ + L=10 Viterbi into Warp-SOA `trellis-L00..39.bin`
     files 100% bit-compatible with `runtime/kisn_trellis_v2_runtime.cuh` (sm_70 and sm_121a).

Out of Scope:
  - Offline rate-allocation / recipe generation (takes a pre-built bitmap JSON).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from trellis_v2_codec import (
    build_gaussian_codebook_v2_f16_matched,
    compute_block_ldl_gpu64,
    expert_bytes_v2,
    kAllModes,
    kDs41ExpertsPerLayer,
    kDs41FfnDim,
    kDs41HiddenDim,
    kFwhtW1Size,
    kFwhtW2Size,
    kLdlBlockCols,
    quantize_matrix_ldlq_v2,
)

kTrellisFileMagic: int = 0x4B545232  # "KTR2"
kTrellisFileVersion: int = 2
kTrellisHeaderBytes: int = 4096
kPackRecordBytes8k: int = 8192
kPackRowBytes: int = 2720
kPackNumBlocks5120: int = 160
kExpectedPackLayerBytes: int = kDs41ExpertsPerLayer * kDs41FfnDim * kPackRecordBytes8k
kDs41SwigluLimit: float = 7.0
kShrinkagePriorTokens: float = 64.0
kDampingVal: float = 0.50

kFp4E2m1LutF32: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@torch.no_grad()
def dequant_ggml_mxfp4_rows_gpu(raw_rows_u8: torch.Tensor, fp4_lut: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXFP4 rows `[N, 2720]` (`scales[160] | qs[160, 16]`) to FP32 `[N, 5120]`."""
    n_rows = int(raw_rows_u8.shape[0])
    sc_u8 = raw_rows_u8[:, :kPackNumBlocks5120]
    qs_u8 = raw_rows_u8[:, kPackNumBlocks5120:].reshape(n_rows, kPackNumBlocks5120, 16)
    vals = torch.cat((fp4_lut[(qs_u8 & 15).long()], fp4_lut[(qs_u8 >> 4).long()]), dim=-1)
    sc_f32 = torch.where(
        sc_u8 == 255,
        torch.zeros_like(sc_u8, dtype=torch.float32),
        torch.where(
            sc_u8 == 0,
            torch.ones_like(sc_u8, dtype=torch.float32),
            torch.exp2(sc_u8.to(torch.float32) - 127.0),
        ),
    )
    return (vals * sc_f32.unsqueeze(-1)).reshape(n_rows, kDs41HiddenDim).contiguous()


@torch.no_grad()
def load_expert_from_pack_mmap(
    pack_mmap: np.ndarray,
    expert_id: int,
    fp4_lut: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode one expert `(w1, w3, w2)` from `hot-XX.bin` memmap `[384, 2304, 8192]`."""
    rec = torch.from_numpy(np.array(pack_mmap[expert_id], copy=True)).to(device=device, dtype=torch.uint8)
    w1 = dequant_ggml_mxfp4_rows_gpu(rec[:, 0:kPackRowBytes], fp4_lut)
    w3 = dequant_ggml_mxfp4_rows_gpu(rec[:, kPackRowBytes : 2 * kPackRowBytes], fp4_lut)
    w2 = dequant_ggml_mxfp4_rows_gpu(rec[:, 2 * kPackRowBytes : 3 * kPackRowBytes], fp4_lut).T.contiguous()
    return w1, w3, w2


@torch.no_grad()
def swiglu_hidden_f32(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """Compute clamped SwiGLU activation `silu(clamp(W1 x, <=7)) * clamp(W3 x, [-7, 7])`."""
    g = torch.clamp(F.linear(x, w1), max=kDs41SwigluLimit)
    u = torch.clamp(F.linear(x, w3), min=-kDs41SwigluLimit, max=kDs41SwigluLimit)
    return F.silu(g) * u


def pack_layer_header_bytes(
    layer_idx: int,
    modes: list[int],
    pin_flags: list[int],
    offsets: list[int],
) -> bytes:
    """Pack the 4 KiB `TrellisLayerFileHeader` matching `runtime/kisn_trellis_v2_runtime.cuh`."""
    hdr = bytearray(kTrellisHeaderBytes)
    struct.pack_into(
        "<IIiiiiII", hdr, 0,
        kTrellisFileMagic, kTrellisFileVersion, layer_idx,
        kDs41ExpertsPerLayer, kDs41HiddenDim, kDs41FfnDim, 0, 0,
    )
    hdr[32 : 32 + 384] = bytes(modes)
    hdr[32 + 384 : 32 + 768] = bytes(pin_flags)
    struct.pack_into("<385Q", hdr, 32 + 768, *offsets)
    return bytes(hdr)


def is_valid_trellis_file(path: Path, layer_idx: int) -> bool:
    """Verify existing `trellis-LXX.bin` header and exact payload length."""
    if not path.is_file() or path.stat().st_size < kTrellisHeaderBytes:
        return False
    with path.open("rb") as fh:
        raw = fh.read(kTrellisHeaderBytes)
    magic, ver, il, n_exp, d_h, d_f = struct.unpack_from("<IIiiii", raw, 0)
    end_off = struct.unpack_from("<Q", raw, 32 + 768 + 384 * 8)[0]
    return (magic, ver, il, n_exp, d_h, d_f) == (
        kTrellisFileMagic, kTrellisFileVersion, layer_idx, kDs41ExpertsPerLayer, kDs41HiddenDim, kDs41FfnDim
    ) and int(path.stat().st_size) == int(end_off)


def encode_layer_deterministic(
    layer_idx: int,
    pack_path: Path,
    bitmap_entry: dict[str, Any],
    trace_dir: Path | None,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Encode one layer (384 experts) strictly following the fixed bitmap modes & pin priorities."""
    out_file = out_dir / f"trellis-L{layer_idx:02d}.bin"
    if is_valid_trellis_file(out_file, layer_idx):
        print(f"[SKIP] L{layer_idx:02d} already valid ({out_file.stat().st_size / (1024**3):.3f} GiB)", flush=True)
        return

    t0 = time.monotonic()
    assert pack_path.stat().st_size == kExpectedPackLayerBytes, f"Unexpected pack size: {pack_path}"
    modes = [int(m) for m in bitmap_entry["modes"]]
    pin_flags = [int(p) for p in bitmap_entry["pin_flags"]]
    assert len(modes) == kDs41ExpertsPerLayer and len(pin_flags) == kDs41ExpertsPerLayer

    # Optional activation trace for covariance-weighted LDLQ; falls back cleanly to identity covariance if omitted.
    x_cal: torch.Tensor | None = None
    h_layer: torch.Tensor | None = None
    cal_rows_by_exp: list[list[int]] = [[] for _ in range(kDs41ExpertsPerLayer)]
    if trace_dir is not None and (trace_dir / f"act_L{layer_idx:02d}.f16").is_file():
        manifest = json.loads((trace_dir / "manifest.json").read_text(encoding="utf-8"))
        cal_end = int(manifest["cal_end_row"])
        top_k = int(manifest["top_k"])
        act_all = np.fromfile(trace_dir / f"act_L{layer_idx:02d}.f16", dtype=np.float16).reshape(-1, kDs41HiddenDim)
        ids_all = np.fromfile(trace_dir / f"ids_L{layer_idx:02d}.i32", dtype=np.int32).reshape(-1, top_k)
        x_cal = torch.from_numpy(act_all[:cal_end].astype(np.float32)).to(device)
        ids_cal = ids_all[:cal_end]
        for t_i in range(cal_end):
            for k_i in range(top_k):
                e_id = int(ids_cal[t_i, k_i])
                if 0 <= e_id < kDs41ExpertsPerLayer:
                    cal_rows_by_exp[e_id].append(t_i)
        h_layer = (x_cal.T @ x_cal) / float(cal_end)
        l_layer_w1 = compute_block_ldl_gpu64(h_layer, kFwhtW1Size, kLdlBlockCols, kDampingVal)
    else:
        l_layer_w1 = torch.eye(kDs41HiddenDim, dtype=torch.float32, device=device)

    l_eye_w2 = torch.eye(kDs41FfnDim, dtype=torch.float32, device=device)
    fp4_lut = torch.tensor(kFp4E2m1LutF32, dtype=torch.float32, device=device)
    codebooks = {m: build_gaussian_codebook_v2_f16_matched(m, device) for m in kAllModes}
    pack_mmap = np.memmap(pack_path, dtype=np.uint8, mode="r", shape=(kDs41ExpertsPerLayer, kDs41FfnDim, kPackRecordBytes8k))

    offsets = [kTrellisHeaderBytes]
    for e_id in range(kDs41ExpertsPerLayer):
        offsets.append(offsets[-1] + expert_bytes_v2(modes[e_id]))

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(".bin.tmp")
    with tmp_file.open("wb") as fh:
        fh.write(pack_layer_header_bytes(layer_idx, modes, pin_flags, offsets))
        for e_id in range(kDs41ExpertsPerLayer):
            w1, w3, w2 = load_expert_from_pack_mmap(pack_mmap, e_id, fp4_lut, device)
            c_list = cal_rows_by_exp[e_id]
            if x_cal is not None and h_layer is not None and len(c_list) > 0:
                c_rows = torch.tensor(c_list, dtype=torch.long, device=device)
                xc_e = x_cal.index_select(0, c_rows)
                n_e = float(len(c_list))
                h_routed = (xc_e.T @ xc_e) / n_e
                alpha_e = n_e / (n_e + kShrinkagePriorTokens)
                h_w1 = (1.0 - alpha_e) * h_layer + alpha_e * h_routed
                l_w1 = compute_block_ldl_gpu64(h_w1, kFwhtW1Size, kLdlBlockCols, kDampingVal)
                z_e = swiglu_hidden_f32(xc_e, w1, w3)
                h_w2 = (z_e.T @ z_e) / n_e
                l_w2 = compute_block_ldl_gpu64(h_w2, kFwhtW2Size, kLdlBlockCols, kDampingVal)
            elif x_cal is not None:
                l_w1 = l_layer_w1
                z_fb = swiglu_hidden_f32(x_cal[:256], w1, w3)
                h_w2 = (z_fb.T @ z_fb) / 256.0
                l_w2 = compute_block_ldl_gpu64(h_w2, kFwhtW2Size, kLdlBlockCols, kDampingVal)
            else:
                l_w1, l_w2 = l_layer_w1, l_eye_w2

            cb = codebooks[modes[e_id]]
            _, b_w1 = quantize_matrix_ldlq_v2(w1, l_w1, kFwhtW1Size, modes[e_id], cb, return_packed=True)
            _, b_w3 = quantize_matrix_ldlq_v2(w3, l_w1, kFwhtW1Size, modes[e_id], cb, return_packed=True)
            _, b_w2 = quantize_matrix_ldlq_v2(w2, l_w2, kFwhtW2Size, modes[e_id], cb, return_packed=True)
            assert b_w1 is not None and b_w3 is not None and b_w2 is not None
            fh.write(b_w1)
            fh.write(b_w3)
            fh.write(b_w2)
            if (e_id + 1) % 128 == 0 or (e_id + 1) == kDs41ExpertsPerLayer:
                print(f"  [ENC L{layer_idx:02d}] {e_id + 1:3d}/384 ({time.monotonic() - t0:5.1f}s)", flush=True)
        fh.flush()
        os.fsync(fh.fileno())

    assert tmp_file.stat().st_size == offsets[-1]
    tmp_file.replace(out_file)
    print(f"[DONE L{layer_idx:02d}] {offsets[-1] / (1024**3):.3f} GiB in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    warnings.simplefilter("error")
    warnings.filterwarnings("ignore", message="Can't initialize NVML", category=UserWarning)
    ap = argparse.ArgumentParser(description="Deterministic Unified v=2 Trellis Encoder")
    ap.add_argument("--bitmap", type=Path, required=True, help="Fixed 40-layer bitmap JSON (e.g. configs/bitmap_flagship_106g.json)")
    ap.add_argument("--pack-dir", type=Path, required=True, help="Directory containing hot-00..39.bin")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for trellis-L00..39.bin")
    ap.add_argument("--layers", type=str, default="0-39", help="Layer range/list, e.g. '0-39' or '0,1,2'")
    ap.add_argument("--trace-dir", type=Path, default=None, help="Optional calibration activation trace dir for covariance-weighted LDLQ")
    args = ap.parse_args()

    if "-" in args.layers and "," not in args.layers:
        a, b = args.layers.split("-", 1)
        layer_list = list(range(int(a), int(b) + 1))
    else:
        layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    bitmap = json.loads(args.bitmap.read_text(encoding="utf-8"))
    device = torch.device("cuda:0")
    print(f"=== KISN Unified v=2 Encoder ({torch.cuda.get_device_name(device)}) | layers={layer_list} ===", flush=True)
    for il in layer_list:
        encode_layer_deterministic(
            layer_idx=il,
            pack_path=args.pack_dir / f"hot-{il:02d}.bin",
            bitmap_entry=bitmap[str(il)],
            trace_dir=args.trace_dir,
            out_dir=args.out_dir,
            device=device,
        )


if __name__ == "__main__":
    main()
