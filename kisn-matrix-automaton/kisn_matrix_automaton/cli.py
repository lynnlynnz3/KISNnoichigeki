"""kmac — KISN Matrix Automaton Compiler CLI.

Compiles human-/AI-readable `.kma` automaton descriptions into portable,
branchless GPU/FPGA neural weight binaries with automatic Gate-1 equivalence
verification.

Usage:
    kmac compile examples/ecc_ktr4_default.kma -o build/ecc_ktr4
    kmac inspect build/ecc_ktr4
    kmac sim examples/ecc_ktr4_default.kma --inputs BACKTICK,BACKTICK,BACKTICK,NORMAL_TEXT
    kmac emit-default -o examples/ecc_ktr4_default.kma
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .compiler import compile_spec_to_matrices, verify_compiled_equivalence
from .dsl import default_ecc_ktr4_spec, format_spec_as_kma, load_kma_file


def _cmd_compile(args: argparse.Namespace) -> int:
    spec = load_kma_file(args.source)
    obfuscate = not args.no_obfuscate
    compiled = compile_spec_to_matrices(
        spec,
        obfuscate=obfuscate,
        seed=args.seed,
        steepness=args.steepness,
    )

    if not args.no_verify:
        report = verify_compiled_equivalence(
            spec,
            compiled,
            recurrent_steps=args.recurrent_steps,
        )
        if not report["passed"]:
            print(f"[kmac] ERROR: Gate-1 equivalence verification FAILED: {report}", file=sys.stderr)
            return 1
        compiled.metadata["gate1_verified"] = report
        print(
            f"[kmac] Gate-1 PASS: {report['grid_points']} grid pts "
            f"(FP32={report['fp32_exact_pct']:.2f}%, FPGA Q8.8={report['q88_exact_pct']:.2f}%) | "
            f"{report['recurrent_steps']}-step zero-drift={report['recurrent_zero_drift']} | "
            f"dense_basis={report['dense_basis_pct']:.1f}%"
        )

    paths = compiled.export_model_and_fpga_bram(args.out)
    bram_bytes = compiled.metadata["fpga_q88_bram_bytes"]
    bram_blocks = (bram_bytes + 4607) // 4608  # 36 Kb = 4,608 B per Xilinx/AMD BRAM36
    print(
        f"[kmac] Compiled `{spec.name}` ({spec.num_states} states x {spec.num_inputs} inputs x "
        f"{spec.num_routers} routers) -> dims=({compiled.d_in} -> {compiled.d_h1} -> "
        f"{compiled.d_h2} -> {compiled.d_out}) | {compiled.metadata['total_params']} params "
        f"({bram_bytes / 1024:.2f} KiB Q8.8 = {bram_blocks}x 36Kb BRAM)"
    )
    print(f"[kmac] Output directory: {Path(args.out).resolve()}")
    for k in ("kmab", "npz", "safetensors", "c_header", "sv_header", "manifest"):
        if k in paths:
            print(f"  - {k}: {paths[k]}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    od = Path(args.artifact_dir)
    manifest_p = od / "manifest.json"
    npz_p = od / "kisn_matrix_automaton_fp32.npz"
    if not manifest_p.is_file() or not npz_p.is_file():
        print(f"[kmac] Missing manifest.json or .npz in {od}", file=sys.stderr)
        return 1
    meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    data = np.load(npz_p)
    W1 = data["W1"]
    ns = int(meta.get("num_states", data["s0_rot"].shape[0]))
    active_rows = np.any(np.abs(W1[:, :ns]) > 1e-6, axis=1)
    opacity = float(
        np.mean(np.abs(W1[active_rows, :ns] - np.rint(W1[active_rows, :ns])) > 0.05)
    ) if np.any(active_rows) else 0.0
    print(json.dumps({
        "automaton_name": meta.get("automaton_name"),
        "dims": meta.get("dims"),
        "total_params": meta.get("total_params"),
        "fpga_q88_bram_bytes": meta.get("fpga_q88_bram_bytes"),
        "basis_rotated": meta.get("basis_rotated", meta.get("obfuscated")),
        "dense_basis_non_integer_pct": round(opacity * 100.0, 1),
        "weights_stored": sorted(list(data.files)),
        "contains_decode_key_Q_state": "Q_state" in data.files,
        "gate1_verified": meta.get("gate1_verified"),
    }, indent=2))
    return 0


def _cmd_sim(args: argparse.Namespace) -> int:
    spec = load_kma_file(args.source)
    compiled = compile_spec_to_matrices(spec, obfuscate=True, seed=args.seed)
    qw = compiled.quantize_q88()

    tokens = [tok.strip() for tok in args.inputs.split(",") if tok.strip()]
    cur_ref = spec.initial_state
    s_fp32 = compiled.s0_rot.copy()
    s_q88 = qw["s0_rot"].copy()

    print(
        f"[kmac sim] `{spec.name}` | initial={spec.states[cur_ref]} | "
        f"margin={args.margin}, exposure={args.exposure}, ngram={args.ngram}"
    )
    for idx, tok in enumerate(tokens):
        c = spec.input_index(tok)
        ref = spec.step_reference(cur_ref, c, args.margin, args.exposure, args.ngram)
        s_fp32, tr_f, _, rb_f = compiled.step_fp32(
            s_fp32, c, args.margin, args.exposure, args.ngram
        )
        s_q88, tr_q, _, _ = compiled.step_q88_cycle_exact(
            s_q88, c, args.margin, args.exposure, args.ngram, q_weights=qw
        )
        st_f = compiled.decode_state_debug(s_fp32)
        st_q = compiled.decode_state_debug(s_q88.astype(np.float32) / 256.0)
        match = (st_f == ref.next_state == st_q) and (tr_f == ref.harq_trigger == tr_q)
        bias_str = ", ".join(
            f"{spec.routers[r]}={rb_f[r]:.2f}" for r in range(spec.num_routers)
        )
        print(
            f"  step {idx:02d}: {spec.states[cur_ref]} + {tok} -> {spec.states[ref.next_state]} "
            f"| HARQ={'YES' if tr_f else 'no '} | bias=[{bias_str}] | exact_fp32_q88={'OK' if match else 'DIFF!'}"
        )
        cur_ref = ref.next_state
    return 0


def _cmd_emit_default(args: argparse.Namespace) -> int:
    text = format_spec_as_kma(default_ecc_ktr4_spec())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[kmac] Wrote default .kma spec to {args.out}")
    else:
        print(text, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kmac",
        description="KISN Matrix Automaton Compiler (.kma DSL -> branchless GPU/FPGA weight binary)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser("compile", help="Compile a .kma file into GPU/FPGA weight binaries")
    p_comp.add_argument("source", help="Path to .kma source file")
    p_comp.add_argument("-o", "--out", required=True, help="Output directory for compiled binary")
    p_comp.add_argument("--seed", type=int, default=20261219, help="Orthogonal basis rotation PRNG seed")
    p_comp.add_argument("--steepness", type=float, default=32.0, help="Step ramp steepness beta")
    p_comp.add_argument("--no-rotate-basis", "--no-obfuscate", dest="no_obfuscate", action="store_true", help="Disable orthogonal basis rotation")
    p_comp.add_argument("--no-verify", action="store_true", help="Skip automatic Gate-1 proof")
    p_comp.add_argument("--recurrent-steps", type=int, default=200, help="Zero-drift test length")
    p_comp.set_defaults(func=_cmd_compile)

    p_insp = sub.add_parser("inspect", help="Inspect a compiled matrix automaton directory")
    p_insp.add_argument("artifact_dir", help="Compiled output directory")
    p_insp.set_defaults(func=_cmd_inspect)

    p_sim = sub.add_parser("sim", help="Simulate a .kma file side-by-side against compiled FP32 & Q8.8")
    p_sim.add_argument("source", help="Path to .kma source file")
    p_sim.add_argument("--inputs", required=True, help="Comma-separated input class names")
    p_sim.add_argument("--margin", type=float, default=0.50, help="Constant logit margin for trace")
    p_sim.add_argument("--exposure", type=float, default=0.20, help="Constant low-bit exposure")
    p_sim.add_argument("--ngram", type=int, default=0, help="Constant 2-gram hit flag (0/1)")
    p_sim.add_argument("--seed", type=int, default=20261219, help="Orthogonal basis rotation PRNG seed")
    p_sim.set_defaults(func=_cmd_sim)

    p_def = sub.add_parser("emit-default", help="Emit the built-in ECC-KTR4 spec as .kma source")
    p_def.add_argument("-o", "--out", default="", help="Optional output file path (stdout if omitted)")
    p_def.set_defaults(func=_cmd_emit_default)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
