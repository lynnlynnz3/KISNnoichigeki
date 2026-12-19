#!/usr/bin/env python3
"""GPU Gate-1 Equivalence Test for Same-Layer Hot Compute || Cold Stream Overlap + DRAM Bitmap.

責務 (Responsibility):
  - 実 `libkimi_v7_moe.so` と実 Kimi Layer 1 重み (`layer_01_h64sq2.bin`) を使い、
    1) `kimi_v7_moe_get_layer_dram_bitmap` が Host DRAM キャッシュ常駐エキスパートを正確に返すこと、
    2) `kimi_v7_moe_set_hot_cold_overlap(1)` が `overlap=0` (直列基準) と
       Hot+Cold 混在バッチで数値厳密一致 (`cos >= 0.999999`, `max_abs_diff < 1e-4`) すること
    を検証する。
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np

kSrcDir = Path(__file__).resolve().parent
if str(kSrcDir) not in sys.path:
    sys.path.insert(0, str(kSrcDir))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe-lib", type=Path, required=True)
    ap.add_argument("--sq2-path", type=Path, required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    args = ap.parse_args()

    lib = ctypes.CDLL(str(args.moe_lib))
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.kimi_v7_moe_create.argtypes = [c_i32, c_i32, c_i32]
    lib.kimi_v7_moe_create.restype = c_vp
    lib.kimi_v7_moe_destroy.argtypes = [c_vp]
    lib.kimi_v7_moe_destroy.restype = None
    lib.kimi_v7_moe_init_expert_lru_cache.argtypes = [c_vp, c_i32, c_i32]
    lib.kimi_v7_moe_init_expert_lru_cache.restype = c_i32
    lib.kimi_v7_moe_init_dram_sq2_cache.argtypes = [c_i32]
    lib.kimi_v7_moe_init_dram_sq2_cache.restype = c_i32
    lib.kimi_v7_moe_warm_dram_sq2_layer.argtypes = [
        c_vp, ctypes.c_char_p, c_i32, c_i32_p, c_i32, c_i32_p, c_i32_p
    ]
    lib.kimi_v7_moe_warm_dram_sq2_layer.restype = c_i32
    lib.kimi_v7_moe_get_layer_dram_bitmap.argtypes = [c_vp, c_i32, c_u8_p]
    lib.kimi_v7_moe_get_layer_dram_bitmap.restype = c_i32
    lib.kimi_v7_moe_preload_hot_experts.argtypes = [
        c_vp, ctypes.c_char_p, c_i32, c_i32_p, c_i32, c_i32_p, c_i32_p, c_f64_p, c_f64_p
    ]
    lib.kimi_v7_moe_preload_hot_experts.restype = c_i32
    lib.kimi_v7_moe_set_hot_cold_overlap.argtypes = [c_vp, c_i32]
    lib.kimi_v7_moe_set_hot_cold_overlap.restype = c_i32
    lib.kimi_v7_moe_get_hot_cold_overlap_batches.argtypes = [c_vp]
    lib.kimi_v7_moe_get_hot_cold_overlap_batches.restype = c_i64
    lib.kimi_v7_moe_forward_layer.argtypes = [
        c_vp, ctypes.c_char_p, ctypes.c_char_p,
        c_f32_p, c_i32_p, c_f32_p,
        c_f32_p, c_i32, c_i32, c_i32,
        c_f64_p,
    ]
    lib.kimi_v7_moe_forward_layer.restype = c_i32

    sq2_b = str(args.sq2_path).encode("utf-8")
    assert lib.kimi_v7_moe_init_dram_sq2_cache(64) == 0

    def _run_once(overlap_flag: int) -> tuple[np.ndarray, int]:
        h = lib.kimi_v7_moe_create(int(args.gpu_idx), 32, 4)
        assert h, "kimi_v7_moe_create failed"
        try:
            assert lib.kimi_v7_moe_init_expert_lru_cache(h, 48, 0) == 0
            # Test 1: Warm DRAM with experts [50, 51] and confirm dram_bitmap marks them
            dram_exps = np.array([50, 51], dtype=np.int32)
            c_l = c_i32(0)
            c_c = c_i32(0)
            assert lib.kimi_v7_moe_warm_dram_sq2_layer(
                h, sq2_b, 1, dram_exps.ctypes.data_as(c_i32_p), 2, ctypes.byref(c_l), ctypes.byref(c_c)
            ) == 0
            bm = np.zeros(896, dtype=np.uint8)
            assert lib.kimi_v7_moe_get_layer_dram_bitmap(h, 1, bm.ctypes.data_as(c_u8_p)) == 0
            assert bm[50] == 1 and bm[51] == 1 and bm[52] == 0, f"DRAM bitmap mismatch: {bm[50:53]}"

            # Preload hot experts [0..7] into VRAM, leaving [8..11] cold!
            hot_exps = np.arange(8, dtype=np.int32)
            c_hl = c_i32(0)
            c_ha = c_i32(0)
            c_io = ctypes.c_double(0.0)
            c_h2d = ctypes.c_double(0.0)
            assert lib.kimi_v7_moe_preload_hot_experts(
                h, sq2_b, 1, hot_exps.ctypes.data_as(c_i32_p), 8,
                ctypes.byref(c_hl), ctypes.byref(c_ha), ctypes.byref(c_io), ctypes.byref(c_h2d)
            ) == 0

            assert lib.kimi_v7_moe_set_hot_cold_overlap(h, int(overlap_flag)) == 0

            rng = np.random.default_rng(20261219)
            n_tok = 4
            k_act = 8
            x_lat = rng.standard_normal((n_tok, 3584)).astype(np.float32) * 0.25
            # Each token mixes 4 HOT experts [0..7] and 4 COLD experts [8..11]
            exp_ids = np.array(
                [
                    [0, 1, 2, 3, 8, 9, 10, 11],
                    [2, 3, 4, 5, 8, 9, 10, 11],
                    [4, 5, 6, 7, 8, 9, 10, 11],
                    [0, 2, 4, 6, 8, 9, 10, 11],
                ],
                dtype=np.int32,
            )
            route_w = np.full((n_tok, k_act), 1.0 / k_act, dtype=np.float32)
            y_out = np.zeros((n_tok, 3584), dtype=np.float32)
            out_stats = np.zeros(8, dtype=np.float64)
            rc = lib.kimi_v7_moe_forward_layer(
                h, sq2_b, None,
                x_lat.ctypes.data_as(c_f32_p),
                exp_ids.ctypes.data_as(c_i32_p),
                route_w.ctypes.data_as(c_f32_p),
                y_out.ctypes.data_as(c_f32_p),
                n_tok, k_act, 0,
                out_stats.ctypes.data_as(c_f64_p),
            )
            assert rc == 0, f"forward_layer failed rc={rc}"
            ov_batches = int(lib.kimi_v7_moe_get_hot_cold_overlap_batches(h))
            return y_out, ov_batches
        finally:
            lib.kimi_v7_moe_destroy(h)

    y_serial, ov0 = _run_once(0)
    y_overlap, ov1 = _run_once(1)
    assert ov0 == 0, f"Expected 0 overlap batches when OFF, got {ov0}"
    assert ov1 == 1, f"Expected 1 overlap batch when ON, got {ov1}"

    diff = np.abs(y_serial - y_overlap)
    max_abs = float(diff.max())
    cos = float(np.dot(y_serial.ravel(), y_overlap.ravel()) / (
        np.linalg.norm(y_serial.ravel()) * np.linalg.norm(y_overlap.ravel()) + 1e-12
    ))
    print(f"[GPU GATE-1] DRAM bitmap=PASS | overlap_batches={ov1} | cos={cos:.8f} | max_abs_diff={max_abs:.3e}")
    assert cos >= 0.999999, f"Cosine mismatch: {cos}"
    assert max_abs < 1e-4, f"Max abs diff too large: {max_abs}"
    print("[GPU GATE-1] PASS (Same-Layer Hot||Cold Overlap is numerically exact!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
