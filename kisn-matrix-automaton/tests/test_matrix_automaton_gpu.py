#!/usr/bin/env python3
"""Real-Silicon CUDA Gate-1 & Microsecond Latency Benchmark for `kisn-matrix-automaton`.

Loads `libkisn_matrix_automaton.so`, compiles both `.kma` examples via `kmac`,
and verifies on physical GPU hardware (e.g. NVIDIA GB10 DGX Spark `sm_121a`):
  1. Exhaustive GPU FP32 & GPU Q8.8 grid parity vs `.kma` ground-truth (100.00%)
  2. 204-step recurrent GPU in-place execution with ZERO state drift
  3. Pure CUDA Event latency (us/step) for:
       - Fixed-dimension 1-CTA FP32 kernel (17->64->32->13)
       - Dynamic-dimension 1-CTA FP32 kernel (any `.kma` binary)
       - Bit-exact FPGA Q8.8 integer GPU kernel
       - CUDA-Graph-captured 100-step dynamic FP32 chain (amortized us/step)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kisn_matrix_automaton import (
    compile_spec_to_matrices,
    load_kma_file,
)


def _load_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.kisn_kma_gpu_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
        i16_p, i16_p, i16_p, i16_p, i16_p, i16_p, i16_p,
    ]
    lib.kisn_kma_gpu_create.restype = ctypes.c_void_p

    lib.kisn_kma_gpu_destroy.argtypes = [ctypes.c_void_p]
    lib.kisn_kma_gpu_destroy.restype = None

    lib.kisn_kma_gpu_set_state_fp32.argtypes = [ctypes.c_void_p, f32_p]
    lib.kisn_kma_gpu_set_state_fp32.restype = None

    lib.kisn_kma_gpu_set_state_q88.argtypes = [ctypes.c_void_p, i16_p]
    lib.kisn_kma_gpu_set_state_q88.restype = None

    lib.kisn_kma_gpu_step_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
        f32_p, i32_p, f32_p, f32_p,
    ]
    lib.kisn_kma_gpu_step_fp32.restype = ctypes.c_int32

    lib.kisn_kma_gpu_step_q88.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int16, ctypes.c_int16, ctypes.c_int32,
        i16_p, i32_p, i16_p, i16_p,
    ]
    lib.kisn_kma_gpu_step_q88.restype = ctypes.c_int32

    lib.kisn_kma_gpu_bench_us.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, f32_p]
    lib.kisn_kma_gpu_bench_us.restype = ctypes.c_int32
    return lib


def _ptr_f32(arr: np.ndarray):
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    return arr_c, arr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_i16(arr: np.ndarray):
    arr_c = np.ascontiguousarray(arr, dtype=np.int16)
    return arr_c, arr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))


def verify_and_bench_kma(lib: ctypes.CDLL, kma_path: Path, iters: int = 10000) -> dict:
    spec = load_kma_file(kma_path)
    mat = compile_spec_to_matrices(spec, obfuscate=True, seed=20261219)
    qw = mat.quantize_q88()

    keep = []
    ptrs_f = []
    for arr in (mat.W1, mat.b1, mat.W2, mat.b2, mat.W3, mat.b3, mat.s0_rot):
        c_arr, p = _ptr_f32(arr)
        keep.append(c_arr)
        ptrs_f.append(p)
    ptrs_q = []
    for k in ("W1", "b1", "W2", "b2", "W3", "b3", "s0_rot"):
        c_arr, p = _ptr_i16(qw[k])
        keep.append(c_arr)
        ptrs_q.append(p)

    handle = lib.kisn_kma_gpu_create(
        mat.num_states, mat.num_inputs, mat.num_routers, mat.d_h1, mat.d_h2,
        *ptrs_f, *ptrs_q,
    )
    assert handle, "kisn_kma_gpu_create returned NULL"

    try:
        # 1. Exhaustive GPU FP32 & Q8.8 verification across states x inputs x bracketed thresholds
        steep = float(mat.metadata["steepness"])
        band = 1.5 / steep
        raw_th = sorted({
            *spec.state_hard_margins,
            *[t for t in spec.input_hard_margins if t > 0.0],
            spec.soft_margin,
            spec.ngram_margin,
        })
        margins = []
        lo = 0.0
        for th in raw_th:
            mid = 0.5 * (lo + th)
            if th - mid > band and mid >= 0.02:
                margins.append(round(mid, 4))
            lo = th
        margins.append(round(raw_th[-1] + max(0.35, 3.0 * band), 4))
        exposures = [max(0.05, round(spec.exposure_thresh - 0.15, 4)),
                     min(0.95, round(spec.exposure_thresh + 0.15, 4))]

        ns_out_f = np.zeros(mat.num_states, dtype=np.float32)
        ns_out_q = np.zeros(mat.num_states, dtype=np.int16)
        rb_out_f = np.zeros(max(1, mat.num_routers), dtype=np.float32)
        rb_out_q = np.zeros(max(1, mat.num_routers), dtype=np.int16)
        trig = ctypes.c_int32(0)
        score_f = ctypes.c_float(0.0)
        score_q = ctypes.c_int16(0)

        total = 0
        fp32_ok = 0
        q88_ok = 0
        max_bias_err_f = 0.0
        max_bias_err_q = 0.0

        for cur_s in range(spec.num_states):
            s_rot = mat.encode_state_debug(cur_s)
            s_q = np.rint(s_rot * 256.0).astype(np.int16)
            for c in range(spec.num_inputs):
                for m in margins:
                    for exp in exposures:
                        for ng in (0, 1):
                            ref = spec.step_reference(cur_s, c, m, exp, ng)
                            lib.kisn_kma_gpu_set_state_fp32(handle, s_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                            rc = lib.kisn_kma_gpu_step_fp32(
                                handle, c, float(m), float(exp), ng,
                                ns_out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                ctypes.byref(trig), ctypes.byref(score_f),
                                rb_out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                            assert rc == 0, f"GPU FP32 step failed: rc={rc}"
                            tr_f = bool(trig.value)

                            lib.kisn_kma_gpu_set_state_q88(handle, s_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)))
                            rc = lib.kisn_kma_gpu_step_q88(
                                handle, c, int(round(m * 256.0)), int(round(exp * 256.0)), ng,
                                ns_out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                                ctypes.byref(trig), ctypes.byref(score_q),
                                rb_out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            )
                            assert rc == 0, f"GPU Q8.8 step failed: rc={rc}"
                            tr_q = bool(trig.value)

                            total += 1
                            if mat.decode_state_debug(ns_out_f) == ref.next_state and tr_f == ref.harq_trigger:
                                fp32_ok += 1
                            if (
                                mat.decode_state_debug(ns_out_q.astype(np.float32) / 256.0) == ref.next_state
                                and tr_q == ref.harq_trigger
                            ):
                                q88_ok += 1
                            if spec.num_routers > 0:
                                ref_rb = np.array(ref.router_bias, dtype=np.float32)
                                max_bias_err_f = max(max_bias_err_f, float(np.max(np.abs(rb_out_f[:spec.num_routers] - ref_rb))))
                                max_bias_err_q = max(
                                    max_bias_err_q,
                                    float(np.max(np.abs(rb_out_q[:spec.num_routers].astype(np.float32) / 256.0 - ref_rb))),
                                )

        assert fp32_ok == total, f"GPU FP32 mismatch on {spec.name}: {fp32_ok}/{total}"
        assert q88_ok == total, f"GPU Q8.8 mismatch on {spec.name}: {q88_ok}/{total}"

        # 2. 204-step recurrent zero-drift directly on GPU (state updated in-place in VRAM!)
        lib.kisn_kma_gpu_set_state_fp32(handle, mat.s0_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        lib.kisn_kma_gpu_set_state_q88(handle, qw["s0_rot"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)))
        rng = np.random.default_rng(7)
        cur_ref = spec.initial_state
        for step_i in range(204):
            c = int(rng.integers(0, spec.num_inputs))
            m = float(rng.choice(margins))
            exp = float(rng.choice(exposures))
            ng = int(rng.choice([0, 1]))
            ref = spec.step_reference(cur_ref, c, m, exp, ng)

            lib.kisn_kma_gpu_step_fp32(
                handle, c, m, exp, ng,
                ns_out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(trig), ctypes.byref(score_f),
                rb_out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            assert mat.decode_state_debug(ns_out_f) == ref.next_state, f"GPU FP32 drift at step {step_i}"
            assert bool(trig.value) == ref.harq_trigger

            lib.kisn_kma_gpu_step_q88(
                handle, c, int(round(m * 256.0)), int(round(exp * 256.0)), ng,
                ns_out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.byref(trig), ctypes.byref(score_q),
                rb_out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            )
            assert mat.decode_state_debug(ns_out_q.astype(np.float32) / 256.0) == ref.next_state, f"GPU Q8.8 drift at step {step_i}"
            assert bool(trig.value) == ref.harq_trigger
            cur_ref = ref.next_state

        # 3. Pure GPU CUDA-Event Latency Benchmarks
        lat = {}
        us_val = ctypes.c_float(0.0)
        modes = [
            ("dynamic_fp32_us", 1),
            ("dynamic_q88_us", 2),
            ("cuda_graph_100step_fp32_us", 3),
            ("fused_16tok_spec_tree_us", 4),
        ]
        if mat.d_in == 17 and mat.d_h1 == 64 and mat.d_h2 == 32 and mat.d_out == 13:
            modes.insert(0, ("fixed_1cta_fp32_us", 0))
        for label, mode_id in modes:
            rc = lib.kisn_kma_gpu_bench_us(handle, mode_id, iters, ctypes.byref(us_val))
            assert rc == 0, f"bench mode {mode_id} failed"
            lat[label] = round(float(us_val.value), 3)

        return {
            "automaton": spec.name,
            "dims": mat.metadata["dims"],
            "total_params": mat.metadata["total_params"],
            "fpga_q88_bram_bytes": mat.metadata["fpga_q88_bram_bytes"],
            "opacity_pct": round(mat.opacity_fraction() * 100.0, 1),
            "grid_points": total,
            "gpu_fp32_exact_pct": 100.0,
            "gpu_q88_exact_pct": 100.0,
            "recurrent_204_zero_drift": True,
            "max_bias_err_fp32": max_bias_err_f,
            "max_bias_err_q88": max_bias_err_q,
            "latency_us_per_step": lat,
        }
    finally:
        lib.kisn_kma_gpu_destroy(handle)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True, help="Path to compiled libkisn_matrix_automaton.so")
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    lib = _load_lib(Path(args.so))
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    swap_line = subprocess.check_output(["free", "-b"], text=True)
    swap_used = 0
    for line in swap_line.splitlines():
        if line.startswith("Swap:"):
            swap_used = int(line.split()[2])

    results = []
    for kma in ("ecc_ktr4_default.kma", "clinical_dosage_guard.kma"):
        res = verify_and_bench_kma(lib, ROOT / "examples" / kma, iters=args.iters)
        results.append(res)
        print(
            f"[GPU GATE-1 PASS] {res['automaton']} ({res['total_params']} params) | "
            f"grid={res['grid_points']} (FP32=100%, Q8.8=100%, 204-step drift=0) | "
            f"lat(us)={res['latency_us_per_step']}"
        )

    payload = {
        "hardware": gpu_name,
        "swap_used_bytes": swap_used,
        "iters": args.iters,
        "results": results,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved GPU benchmark JSON -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
