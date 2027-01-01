#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Deterministic generator for KISNH64V shape-metadata stub files (`ds41_h64vq_L00.bin..L39.bin`).

In V8 / V8.1 Pure MXFP4 Lossless mode (`LLAMA_UNIT_GPU_RESIDUAL_M=-1`), the engine reads
100% unmodified 4-bit MXFP4 weights exclusively from `EXACT_PACK` (`hot-00.bin..hot-39.bin`).
The `KISNH64V` stub directory (~532 KiB total for DS41-552B) contains zero weights; it only
provides the 64-byte layer shape header (`n_experts`, `n_ff`, `n_embd`, `group_size`, MoE
layer indices) so the generic multi-model runtime configures itself without hardcoded shapes.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

kMagicKisnH64V: bytes = b"KISNH64V"
kHeaderVersion: int = 1
kMode2p00Bit: int = 20
kNumCodes2p00: int = 256
kVecDim: int = 4
kHalfBytes: int = 2
kNumLutMatrices: int = 3  # gate, up, down


def generate_h64_meta_stub(
    out_dir: Path,
    prefix: str,
    first_layer: int,
    num_layers: int,
    n_experts: int,
    n_ff: int,
    n_embd: int,
    group_size: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    lut_bytes = kNumCodes2p00 * kVecDim * kHalfBytes
    meta_bytes = n_embd + n_ff + kNumLutMatrices * lut_bytes
    zero_payload = bytes(meta_bytes)

    for layer_idx in range(first_layer, first_layer + num_layers):
        header = struct.pack(
            "<8s14I",
            kMagicKisnH64V,
            kHeaderVersion,
            layer_idx,
            kMode2p00Bit,
            n_experts,
            n_ff,
            n_embd,
            group_size,
            meta_bytes,
            0, 0, 0, 0, 0, 0,
        )
        dst = out_dir / f"{prefix}{layer_idx:02d}.bin"
        dst.write_bytes(header + zero_payload)

    return 64 + meta_bytes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate KISNH64V shape-metadata stub files for V8/V8.1 Pure MXFP4 mode."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory (e.g. /opt/ds41-mxfp4-lossless/models/ds41_1214_meta_h64_stub)",
    )
    parser.add_argument("--prefix", type=str, default="ds41_h64vq_L")
    parser.add_argument("--first-layer", type=int, default=0)
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--n-experts", type=int, default=384)
    parser.add_argument("--n-ff", type=int, default=2304)
    parser.add_argument("--n-embd", type=int, default=5120)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    bytes_per_layer = generate_h64_meta_stub(
        out_dir=args.out_dir,
        prefix=args.prefix,
        first_layer=args.first_layer,
        num_layers=args.num_layers,
        n_experts=args.n_experts,
        n_ff=args.n_ff,
        n_embd=args.n_embd,
        group_size=args.group_size,
    )
    total_kib = (bytes_per_layer * args.num_layers) / 1024.0
    print(
        f"Generated {args.num_layers} KISNH64V stub files "
        f"({bytes_per_layer} B/layer, {total_kib:.1f} KiB total) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
