#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Compact official DS41-1214 DSpark GGUF (`7.43 GiB` -> `4.79 GiB`) by quantizing ONLY
the 9 routed MoE expert tensors (`blk.{0,1,2}.ffn_{gate,up,down}_exps.weight`) to Q2_K
while preserving all 69 dense, attention, shared-expert, hyper-connection, and Markov/confidence
tensors in their exact original precision (Q8_0 / BF16 / F32).

Frees +2.64 GiB of unified memory on 1x DGX Spark (128 GiB) so the target 4-bit MXFP4
Exact CLOCK-LRU cache can expand to 95.0-96.5 GiB with Swap = 0 B.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
from pathlib import Path

kGgufTypeNames = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16", 39: "MXFP4"}


def build_tensor_type_file(src_gguf: Path, out_txt: Path, expert_type: str = "Q2_K") -> int:
    with src_gguf.open("rb") as f:
        _magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def skip_val(t: int) -> None:
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t in fixed:
                f.read(fixed[t])
            elif t == 8:
                read_str()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(et)

        for _ in range(n_kv):
            read_str()
            (t,) = struct.unpack("<I", f.read(4))
            skip_val(t)

        lines: list[str] = []
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            f.read(8 * nd)
            tt, _off = struct.unpack("<IQ", f.read(12))
            esc = name.replace(".", r"\.")
            qt = expert_type if "_exps" in name else kGgufTypeNames[tt]
            lines.append(f"^{esc}$={qt}")

    out_txt.write_text("\n".join(lines) + "\n")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize DS41-1214 DSpark routed experts only to Q2_K.")
    parser.add_argument("--quantize-bin", type=Path, required=True, help="Path to llama-quantize binary")
    parser.add_argument("--src", type=Path, required=True, help="Input official dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
    parser.add_argument("--dst", type=Path, required=True, help="Output compact Q2_K DSpark GGUF (~4.79 GiB)")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    types_txt = args.dst.with_suffix(".types.txt")
    n = build_tensor_type_file(args.src, types_txt, "Q2_K")
    print(f"Generated {n} tensor-type rules -> {types_txt}", flush=True)
    cmd = [
        str(args.quantize_bin),
        "--allow-requantize",
        "--tensor-type-file", str(types_txt),
        str(args.src),
        str(args.dst),
        "Q2_K",
        str(args.threads),
    ]
    # Ensure bundled shared libraries (e.g. libllama-quantize-impl.so in ../lib)
    # are always discoverable even when the caller did not export LD_LIBRARY_PATH.
    env = os.environ.copy()
    quantize_bin_resolved = args.quantize_bin.resolve()
    candidate_lib_dirs = [
        str(quantize_bin_resolved.parent.parent / "lib"),
        str(quantize_bin_resolved.parent),
    ]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    lib_search_entries = [d for d in candidate_lib_dirs if os.path.isdir(d)]
    if existing_ld:
        lib_search_entries.append(existing_ld)
    if lib_search_entries:
        env["LD_LIBRARY_PATH"] = ":".join(lib_search_entries)

    subprocess.run(cmd, check=True, env=env)
    print(f"Done -> {args.dst} ({args.dst.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
