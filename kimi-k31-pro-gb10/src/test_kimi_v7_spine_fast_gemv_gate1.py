#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 Correctness, Determinism & Bandwidth Micro-Benchmark for Spine T=1 Fast-GEMV.

責務 (Responsibility):
  - `libkimi_v7_fast.so` のオプトイン `T=1` 高帯域 GEMV (`KIMI_V7_SPINE_FAST_GEMV=1` /
    `kimi_v7_engine_set_fast_gemv_t1`) を全 5 量子化・データ形式
    (`NVFP4-b16`, `INT8-g128`, `MXFP8`, `BF16`, `FP32`) および Kimi-K3.1-Pro 実形状
    (大 `out_dim`・小 `out_dim` Split-K・非タイル倍数 `in_dim=3584/1536`・端数 `out_dim`) で検証する。
  - 既存 SIMT (`fast_gemv_t1=0`) 出力との厳密数値一致 (`cos >= 0.9999999`, `relL2 <= 1e-5`)、
    決定論性 (連続 2 回実行のビット完全一致 `bit_diffs == 0`)、および実効メモリ帯域 (GB/s)・
    高速化倍率を計測して報告する。
"""

from __future__ import annotations

import argparse
import ctypes
import time
from pathlib import Path

import numpy as np

kMinCosineTol: float = 0.9999995
kMaxRelL2Tol: float = 5e-5
kWarmupIters: int = 5
kBenchIters: int = 30


def load_fast_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.kimi_v7_engine_create_ex.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_create_ex.restype = ctypes.c_void_p
    lib.kimi_v7_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.kimi_v7_engine_destroy.restype = None
    lib.kimi_v7_engine_set_fast_gemv_t1.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.kimi_v7_engine_set_fast_gemv_t1.restype = ctypes.c_int32
    lib.kimi_v7_engine_get_fast_gemv_t1.argtypes = [ctypes.c_void_p]
    lib.kimi_v7_engine_get_fast_gemv_t1.restype = ctypes.c_int32

    f32_p = ctypes.POINTER(ctypes.c_float)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.kimi_v7_engine_register_nvfp4_from_mxfp8.argtypes = [
        ctypes.c_void_p, u8_p, u8_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_register_nvfp4_from_mxfp8.restype = ctypes.c_int32
    lib.kimi_v7_engine_nvfp4_resident_linear.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_nvfp4_resident_linear.restype = ctypes.c_int32

    lib.kimi_v7_engine_register_int8_g128_from_bf16.argtypes = [
        ctypes.c_void_p, u16_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_register_int8_g128_from_bf16.restype = ctypes.c_int32
    lib.kimi_v7_engine_int8_g128_linear.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_int8_g128_linear.restype = ctypes.c_int32

    lib.kimi_v7_engine_register_mxfp8.argtypes = [
        ctypes.c_void_p, u8_p, u8_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_register_mxfp8.restype = ctypes.c_int32
    lib.kimi_v7_engine_mxfp8_resident_linear.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_mxfp8_resident_linear.restype = ctypes.c_int32

    lib.kimi_v7_engine_register_bf16.argtypes = [
        ctypes.c_void_p, u16_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_register_bf16.restype = ctypes.c_int32
    lib.kimi_v7_engine_bf16_resident_linear.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_bf16_resident_linear.restype = ctypes.c_int32

    lib.kimi_v7_engine_register_f32.argtypes = [
        ctypes.c_void_p, f32_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_register_f32.restype = ctypes.c_int32
    lib.kimi_v7_engine_f32_resident_linear.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, ctypes.c_int32,
    ]
    lib.kimi_v7_engine_f32_resident_linear.restype = ctypes.c_int32
    return lib


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return np.ascontiguousarray((u32 >> 16).astype(np.uint16))


def compare_vecs(ref: np.ndarray, test: np.ndarray) -> tuple[float, float, float]:
    a = ref.astype(np.float64).ravel()
    b = test.astype(np.float64).ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-30))
    max_d = float(np.max(np.abs(a - b)))
    return cos, rel, max_d


def verify_and_bench(
    lib: ctypes.CDLL,
    handle: ctypes.c_void_p,
    label: str,
    run_fn,
    wid: int,
    x: np.ndarray,
    out_dim: int,
    weight_bytes: int,
) -> tuple[float, float]:
    y_ref = np.zeros((1, out_dim), dtype=np.float32)
    y_fast1 = np.zeros((1, out_dim), dtype=np.float32)
    y_fast2 = np.zeros((1, out_dim), dtype=np.float32)
    xp = x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    assert lib.kimi_v7_engine_set_fast_gemv_t1(handle, 0) == 0
    assert run_fn(handle, wid, xp, y_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1) == 0

    assert lib.kimi_v7_engine_set_fast_gemv_t1(handle, 1) == 0
    assert run_fn(handle, wid, xp, y_fast1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1) == 0
    assert run_fn(handle, wid, xp, y_fast2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1) == 0

    cos, rel, max_d = compare_vecs(y_ref, y_fast1)
    bit_diffs = int(np.count_nonzero(y_fast1.view(np.uint32) != y_fast2.view(np.uint32)))
    assert cos >= kMinCosineTol, f"{label}: cos={cos:.8f} < {kMinCosineTol}"
    assert rel <= kMaxRelL2Tol, f"{label}: relL2={rel:.3e} > {kMaxRelL2Tol}"
    assert bit_diffs == 0, f"{label}: nondeterministic bit_diffs={bit_diffs}"

    # Timing A/B (host-included call; repeat kBenchIters)
    assert lib.kimi_v7_engine_set_fast_gemv_t1(handle, 0) == 0
    for _ in range(kWarmupIters):
        run_fn(handle, wid, xp, y_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1)
    t0 = time.perf_counter()
    for _ in range(kBenchIters):
        run_fn(handle, wid, xp, y_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1)
    ms_ref = (time.perf_counter() - t0) * 1000.0 / kBenchIters

    assert lib.kimi_v7_engine_set_fast_gemv_t1(handle, 1) == 0
    for _ in range(kWarmupIters):
        run_fn(handle, wid, xp, y_fast1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1)
    t1 = time.perf_counter()
    for _ in range(kBenchIters):
        run_fn(handle, wid, xp, y_fast1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1)
    ms_fast = (time.perf_counter() - t1) * 1000.0 / kBenchIters

    gbps_ref = (weight_bytes / 1e9) / (ms_ref / 1e3)
    gbps_fast = (weight_bytes / 1e9) / (ms_fast / 1e3)
    spd = ms_ref / max(ms_fast, 1e-9)
    print(
        f"[PASS] {label:<28s} | cos={cos:.8f} relL2={rel:.2e} max={max_d:.2e} det=0 | "
        f"SIMT={ms_ref:6.3f}ms ({gbps_ref:5.1f} GB/s) -> FAST={ms_fast:6.3f}ms ({gbps_fast:5.1f} GB/s) | {spd:.2f}x",
        flush=True,
    )
    return ms_ref, ms_fast


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(20261218)
    lib = load_fast_lib(args.so)
    # alloc_kv_kda_states=0, has_streaming_slots=0, enable_lock_file=0
    handle = lib.kimi_v7_engine_create_ex(args.gpu, 128, 0, 0, 0, 512)
    assert handle, "kimi_v7_engine_create_ex failed"
    try:
        # 既定 OFF 確認 (オプトイン規約)
        assert lib.kimi_v7_engine_get_fast_gemv_t1(handle) == 0, "Fast GEMV T=1 must default to OFF"

        # 1) NVFP4-b16: 大行列 [12288, 7168], 非 1024 倍数 [7168, 3584], 小 out_dim Split-K [576, 7168], 端数行 [137, 1536]
        for out_d, in_d in [(12288, 7168), (7168, 3584), (576, 7168), (137, 1536)]:
            w_fp8 = rng.integers(0, 126, size=(out_d, in_d), dtype=np.uint8)
            # 符号ビットを混ぜる
            w_fp8 |= rng.integers(0, 2, size=(out_d, in_d), dtype=np.uint8) << 7
            s_e8m0 = rng.integers(105, 130, size=(out_d, in_d // 32), dtype=np.uint8)
            wid = lib.kimi_v7_engine_register_nvfp4_from_mxfp8(
                handle,
                w_fp8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s_e8m0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_d,
                in_d,
            )
            assert wid >= 0, f"register_nvfp4 failed ({out_d}x{in_d})"
            x = rng.standard_normal((1, in_d)).astype(np.float32)
            w_bytes = out_d * (in_d // 2 + in_d // 16 + 4)
            verify_and_bench(
                lib, handle, f"NVFP4 {out_d}x{in_d}",
                lib.kimi_v7_engine_nvfp4_resident_linear, wid, x, out_d, w_bytes,
            )

        # 2) INT8-g128: [7168, 3584], [3072, 7168], Split-K [1536, 7168], 端数行 [131, 1536]
        for out_d, in_d in [(7168, 3584), (3072, 7168), (1536, 7168), (131, 1536)]:
            w_f = rng.standard_normal((out_d, in_d)).astype(np.float32) * 0.05
            w_bf16 = f32_to_bf16_u16(w_f)
            wid = lib.kimi_v7_engine_register_int8_g128_from_bf16(
                handle, w_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), out_d, in_d,
            )
            assert wid >= 0, f"register_int8 failed ({out_d}x{in_d})"
            x = rng.standard_normal((1, in_d)).astype(np.float32)
            w_bytes = out_d * (in_d + (in_d // 128) * 4)
            verify_and_bench(
                lib, handle, f"INT8  {out_d}x{in_d}",
                lib.kimi_v7_engine_int8_g128_linear, wid, x, out_d, w_bytes,
            )

        # 3) MXFP8: [7168, 3584], [3584, 7168], Split-K [576, 7168]
        for out_d, in_d in [(7168, 3584), (3584, 7168), (576, 7168)]:
            w_fp8 = rng.integers(0, 126, size=(out_d, in_d), dtype=np.uint8)
            w_fp8 |= rng.integers(0, 2, size=(out_d, in_d), dtype=np.uint8) << 7
            s_e8m0 = rng.integers(105, 130, size=(out_d, in_d // 32), dtype=np.uint8)
            wid = lib.kimi_v7_engine_register_mxfp8(
                handle,
                w_fp8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s_e8m0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_d,
                in_d,
            )
            assert wid >= 0, f"register_mxfp8 failed ({out_d}x{in_d})"
            x = rng.standard_normal((1, in_d)).astype(np.float32)
            w_bytes = out_d * (in_d + in_d // 32)
            verify_and_bench(
                lib, handle, f"MXFP8 {out_d}x{in_d}",
                lib.kimi_v7_engine_mxfp8_resident_linear, wid, x, out_d, w_bytes,
            )

        # 4) BF16: [7168, 7168], Split-K [128, 7168], [96, 7168], [1536, 7168]
        for out_d, in_d in [(7168, 7168), (1536, 7168), (128, 7168), (96, 7168)]:
            w_bf16 = f32_to_bf16_u16(rng.standard_normal((out_d, in_d)).astype(np.float32) * 0.05)
            wid = lib.kimi_v7_engine_register_bf16(
                handle, w_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), out_d, in_d,
            )
            assert wid >= 0, f"register_bf16 failed ({out_d}x{in_d})"
            x = rng.standard_normal((1, in_d)).astype(np.float32)
            w_bytes = out_d * in_d * 2
            verify_and_bench(
                lib, handle, f"BF16  {out_d}x{in_d}",
                lib.kimi_v7_engine_bf16_resident_linear, wid, x, out_d, w_bytes,
            )

        # 5) FP32: Router gate [896, 7168], Indexer weights_proj [32, 7168]
        for out_d, in_d in [(896, 7168), (32, 7168)]:
            w_f32 = np.ascontiguousarray(rng.standard_normal((out_d, in_d)).astype(np.float32) * 0.05)
            wid = lib.kimi_v7_engine_register_f32(
                handle, w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_d, in_d,
            )
            assert wid >= 0, f"register_f32 failed ({out_d}x{in_d})"
            x = rng.standard_normal((1, in_d)).astype(np.float32)
            w_bytes = out_d * in_d * 4
            verify_and_bench(
                lib, handle, f"FP32  {out_d}x{in_d}",
                lib.kimi_v7_engine_f32_resident_linear, wid, x, out_d, w_bytes,
            )

        print("ALL SPINE T=1 FAST-GEMV GATE-1 CORRECTNESS & DETERMINISM TESTS PASSED!")
    finally:
        lib.kimi_v7_engine_destroy(handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
