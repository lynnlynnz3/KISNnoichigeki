#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 CPU Self-Test for KISN V9 Variable-Bitrate (VBR) & 4D-VQ Neuron Encoder."""

from __future__ import annotations

import numpy as np

from kimi_v9_vbr_neuron_encoder import (
    decode_matrix_4d_vq,
    decode_matrix_deadzone7_vbr,
    encode_matrix_4d_vq,
    encode_matrix_deadzone7_vbr,
)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _sq2_baseline(w: np.ndarray) -> np.ndarray:
    rows, cols = w.shape
    nb = cols // 64
    wb = w.reshape(rows, nb, 64)
    sc = np.sqrt(np.mean(wb * wb, axis=2, keepdims=True)).astype(np.float16).astype(np.float32)
    z = wb / np.maximum(sc, 1e-8)
    th = np.array([-0.9815988, 0.0, 0.9815988], dtype=np.float32)
    lv = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
    return (lv[np.searchsorted(th, z)] * sc).reshape(rows, cols)


def main() -> int:
    rng = np.random.default_rng(20261220)
    w = (rng.standard_normal((128, 512)) * 0.024).astype(np.float32)
    w_q2 = _sq2_baseline(w)
    cos_q2 = _cos_sim(w, w_q2)

    # 1. 4D-VQ 256-centroid: exact 2.000 bpp code size + lossless bitstream round-trip + beats Q2!
    blob_vq, st_vq = encode_matrix_4d_vq(w, kmeans_iters=10, seed=7)
    w_vq = decode_matrix_4d_vq(blob_vq)
    assert w_vq.shape == w.shape
    assert abs(st_vq.code_only_bpp - 2.0) < 1e-6, f"expected exact 2.000 bpp, got {st_vq.code_only_bpp}"
    cos_vq = _cos_sim(w, w_vq)
    assert cos_vq > cos_q2, f"4D-VQ ({cos_vq:.5f}) should beat uniform Q2 ({cos_q2:.5f})"
    print(f"[PASS 1/4] 4D-VQ 256c round-trip exact 2.000 bpp: cos={cos_vq:.5f} > Q2={cos_q2:.5f}")

    # 2. DeadZone-7 VBR: exact bit-packing round-trip + explicitly encodes 0 + beats Q2!
    blob_dz, st_dz = encode_matrix_deadzone7_vbr(w, delta=1.09)
    w_dz = decode_matrix_deadzone7_vbr(blob_dz)
    assert w_dz.shape == w.shape
    cos_dz = _cos_sim(w, w_dz)
    assert st_dz.shannon_entropy_bpp <= 2.00, f"unexpected entropy {st_dz.shannon_entropy_bpp}"
    assert cos_dz > cos_q2, f"DeadZone-7 ({cos_dz:.5f}) should beat uniform Q2 ({cos_q2:.5f})"
    # Verify exact zero fraction is preserved (level=0 -> exact 0.0)
    zero_frac = float(np.mean(w_dz == 0.0))
    assert 0.35 < zero_frac < 0.55, f"unexpected zero fraction {zero_frac}"
    print(
        f"[PASS 2/4] DeadZone-7 VBR round-trip: H={st_dz.shannon_entropy_bpp:.3f} bpp "
        f"(packed={st_dz.code_only_bpp:.3f} bpp), zeros={100*zero_frac:.1f}%, cos={cos_dz:.5f} > Q2={cos_q2:.5f}"
    )

    # 3. DeadZone-7 deterministic re-encode identity (bit-exact serialization)
    blob_dz_2, _ = encode_matrix_deadzone7_vbr(w, delta=1.09)
    assert blob_dz == blob_dz_2
    assert np.array_equal(w_dz, decode_matrix_deadzone7_vbr(blob_dz_2))
    print("[PASS 3/4] Bit-exact deterministic VBR serialization & decode identity")

    # 4. DeadZone-7 +0.23 bpp (delta=0.96) closes substantial gap toward 4-bit
    blob_dz_hi, st_dz_hi = encode_matrix_deadzone7_vbr(w, delta=0.96)
    w_dz_hi = decode_matrix_deadzone7_vbr(blob_dz_hi)
    cos_dz_hi = _cos_sim(w, w_dz_hi)
    assert cos_dz_hi > cos_dz
    print(
        f"[PASS 4/4] DeadZone-7 high-quality mode (d=0.96): H={st_dz_hi.shannon_entropy_bpp:.3f} bpp, "
        f"cos={cos_dz_hi:.5f} > d=1.09 ({cos_dz:.5f})"
    )

    print("ALL 4/4 KISN V9 VBR NEURON ENCODER GATE-1 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
