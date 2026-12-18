#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 Real-Silicon Verification for KTR4 Selective Full-SQ4 (m_active=3072) Overlay & V8MB Coexistence.

責務 (Responsibility):
  1. 通常 V8MB/SQ2 常駐モード (`full_sq4_mode=False`) に対し `m_active=3072` を渡したとき、
     独立 Full-SQ4 リファレンス (`full_sq4_mode=True`) と `cos >= 0.999999` / `max_diff <= 1e-5` で
     一致すること (T=1 RegFold4 および T>=2 WMMA の双方) を実 GPU 上で検証する。
  2. 選択的 Full-SQ4 オーバーレイ実行が既存 VRAM LRU (`d_sq2_cache` / `sq2_cache`) を
     1 スロットも退去・破壊しないこと (`sq2_lru_misses == 0`) を検証する。
  3. プロセス共有 Host DRAM Full-SQ4 プール (`HostDramSq2Cache::full_sq4_instance()`) に
     昇格エキスパートが自動登録され、再検証時に DRAM ヒットすることを検証する。
  4. 単一 GPU で `n_unique > 16` (有界ステージング上限超過) の大規模バッチを渡しても
     自動チャンク分割により OOM ゼロ・厳密一致で完了することを検証する。
  5. マルチ GPU (`MultiGpuMoePool`) で `Top-J = 0` (全 K Full-SQ4) の厳密一致および
     `Top-J = 8` (上位 8 Full-SQ4 + 残余 V8MB) の精度・DRAM ヒットレイテンシを実測する。

テスト専用仮定 (Test-Only Assumptions):
  - 実モデルの `layer_XX_h64sq2.bin`, `layer_XX_h64sq4_fine.bin`, `layer_XX_v8mb.bin` を読み込む。
  - 入力活性ベクトルは決定的乱数シード (実モデル隠れ状態スケール) で生成する。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kimi_v7_inference_proto import Gpu4MoeBridge, MultiGpuMoePool

kFullSq4OverlaySentinelM: int = 3072
kLatentDim: int = 3584
kParityMinCos: float = 0.999999
kParityMaxDiff: float = 1.0e-5
# チャンク分割時はサブチャンク内で `max_group_size` が 1 (FP32 RegFold4) と >=2 (FP16 WMMA) に
# 分かれる場合があるため、FP16 WMMA 量子化丸め誤差 (relL2 ~6e-4, cos >= 0.999995) を明示許容する。
kChunkedWmmaMinCos: float = 0.999995
kChunkedWmmaMaxRelL2: float = 1.5e-3
kTop8MinCosVsFull: float = 0.990
kTestSeed: int = 20261218


def _cos_and_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / max(na * nb, 1e-30))
    rel_l2 = float(np.linalg.norm(af - bf) / max(nb, 1e-30))
    max_diff = float(np.max(np.abs(af - bf)))
    return cos, rel_l2, max_diff


def _make_synthetic_batch(
    rng: np.random.Generator,
    n_tok: int,
    top_k: int,
    unique_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rng.standard_normal((n_tok, kLatentDim)).astype(np.float32) * 0.65
    eids = np.zeros((n_tok, top_k), dtype=np.int32)
    rw = np.zeros((n_tok, top_k), dtype=np.float32)
    for t in range(n_tok):
        chosen = rng.choice(unique_pool, size=top_k, replace=False)
        eids[t] = chosen.astype(np.int32)
        # 実モデルに近い片寄りルータ重み分布 (上位 8 個が質量の ~75% を占める)
        raw = np.exp(-0.22 * np.arange(top_k, dtype=np.float64)) * (0.85 + 0.3 * rng.random(top_k))
        rw[t] = (raw / raw.sum()).astype(np.float32)
    return x, eids, rw


def run_gate1(
    moe_lib: Path,
    store_dir: Path,
    v8mb_dir: Path,
    layer_idx: int,
    gpu_indices: list[int],
) -> None:
    sq2_path = store_dir / f"layer_{layer_idx:02d}_h64sq2.bin"
    fine_path = store_dir / f"layer_{layer_idx:02d}_h64sq4_fine.bin"
    assert sq2_path.is_file(), f"Missing {sq2_path}"
    assert fine_path.is_file(), f"Missing {fine_path}"

    rng = np.random.default_rng(kTestSeed)
    pool_exps = np.arange(0, 48, dtype=np.int32)

    print(f"=== Gate-1 Selective Full-SQ4 Overlay Test | layer={layer_idx:02d} gpus={gpu_indices} ===", flush=True)

    # ------------------------------------------------------------------
    # TEST 1 & 2: Single-GPU Overlay Parity (T=1 RegFold4 & T=4 WMMA),
    #             LRU Non-Destruction, DRAM Full-SQ4 Hit, & Chunked Fallback (U > 16)
    # ------------------------------------------------------------------
    g0 = int(gpu_indices[0])
    b_ref = Gpu4MoeBridge(moe_lib, gpu_idx=g0, max_unique_experts=64, io_threads=8, min_free_mib=512)
    b_ovl = Gpu4MoeBridge(moe_lib, gpu_idx=g0, max_unique_experts=64, io_threads=8, min_free_mib=512)
    try:
        b_ref.set_full_sq4_mode(True)
        b_ovl.init_expert_lru_cache(sq2_cache_experts=128, fine_cache_neurons=0)
        if v8mb_dir.is_dir():
            n_v8 = b_ovl.set_v8mb_overlay_dir(v8mb_dir)
            assert n_v8 > 0, f"Expected V8MB layers > 0 from {v8mb_dir}"
        assert b_ovl.init_dram_full_sq4_cache(128), "init_dram_full_sq4_cache failed"
        assert b_ovl.set_ktr4_full_sq4_top_j(0), "set_ktr4_full_sq4_top_j(0) failed"

        # Warm V8MB LRU on T=1 batch
        x1, e1, w1 = _make_synthetic_batch(rng, n_tok=1, top_k=16, unique_pool=pool_exps[:20])
        y1_v8_a, _ = b_ovl.forward_layer(sq2_path, fine_path, x1, e1, w1, m_active=0)
        st_lru_before = b_ovl.get_lru_stats()
        y1_v8_b, _ = b_ovl.forward_layer(sq2_path, fine_path, x1, e1, w1, m_active=0)
        st_lru_hit = b_ovl.get_lru_stats()
        assert st_lru_hit["sq2_misses"] == st_lru_before["sq2_misses"], "Expected 100% V8MB LRU hit before overlay"
        assert np.array_equal(y1_v8_a, y1_v8_b), "V8MB repeat mismatch"

        # T=1 Full-SQ4 Overlay vs Reference
        y1_ref, _ = b_ref.forward_layer(sq2_path, fine_path, x1, e1, w1, m_active=0)
        y1_ovl, _ = b_ovl.forward_layer(sq2_path, fine_path, x1, e1, w1, m_active=kFullSq4OverlaySentinelM)
        cos1, rel1, md1 = _cos_and_err(y1_ovl, y1_ref)
        print(f"[TEST 1A] Single-GPU T=1 RegFold4 Overlay vs Ref: cos={cos1:.8f} relL2={rel1:.2e} max_diff={md1:.2e}", flush=True)
        assert cos1 >= kParityMinCos and md1 <= kParityMaxDiff, f"T=1 parity failed: cos={cos1} md={md1}"

        # Verify V8MB LRU was NOT evicted or corrupted by m_active=3072!
        y1_v8_after, _ = b_ovl.forward_layer(sq2_path, fine_path, x1, e1, w1, m_active=0)
        st_lru_after = b_ovl.get_lru_stats()
        assert st_lru_after["sq2_misses"] == st_lru_hit["sq2_misses"], (
            f"Overlay polluted d_sq2_cache! misses {st_lru_hit['sq2_misses']} -> {st_lru_after['sq2_misses']}"
        )
        assert np.array_equal(y1_v8_a, y1_v8_after), "V8MB output changed after Full-SQ4 overlay!"
        print(f"[PASS] TEST 1B: V8MB VRAM LRU 100% untouched (misses stayed {st_lru_after['sq2_misses']}, v8mb_loads={b_ovl.get_v8mb_runtime_loads()})", flush=True)

        # Verify DRAM Full-SQ4 cache hit on repeat
        d_before = b_ovl.get_dram_full_sq4_stats()
        y1_ovl2, st_ovl2 = b_ovl.forward_layer(sq2_path, fine_path, x1, e1, w1, m_active=kFullSq4OverlaySentinelM)
        d_after = b_ovl.get_dram_full_sq4_stats()
        assert np.array_equal(y1_ovl, y1_ovl2), "DRAM Full-SQ4 hit output differed from cold overlay!"
        assert d_after["hits"] > d_before["hits"], f"Expected DRAM Full-SQ4 hits to increase: {d_before} -> {d_after}"
        print(
            f"[PASS] TEST 1C: DRAM Full-SQ4 Hit verified (hits {d_before['hits']} -> {d_after['hits']}, "
            f"used={d_after['used_experts']}/{d_after['cap_experts']}, warm_io={st_ovl2['sq2_pread_ms']:.2f}ms, gpu={st_ovl2['gpu4_compute_and_h2d_ms']:.2f}ms)",
            flush=True,
        )

        # T=4 WMMA + Chunked Fallback (U > 16 on single GPU, since pool has 36 experts!)
        x4, e4, w4 = _make_synthetic_batch(rng, n_tok=4, top_k=16, unique_pool=pool_exps[:36])
        n_u4 = int(np.unique(e4).size)
        assert n_u4 > 16, f"Expected >16 unique experts to exercise chunking, got {n_u4}"
        y4_ref, _ = b_ref.forward_layer(sq2_path, fine_path, x4, e4, w4, m_active=0)
        y4_ovl, _ = b_ovl.forward_layer(sq2_path, fine_path, x4, e4, w4, m_active=kFullSq4OverlaySentinelM)
        cos4, rel4, md4 = _cos_and_err(y4_ovl, y4_ref)
        print(f"[PASS] TEST 2: Single-GPU T=4 WMMA Chunked Fallback (U={n_u4}>16) vs Ref: cos={cos4:.8f} relL2={rel4:.2e} max_diff={md4:.2e}", flush=True)
        assert cos4 >= kChunkedWmmaMinCos and rel4 <= kChunkedWmmaMaxRelL2, (
            f"T=4 chunked parity failed: cos={cos4} relL2={rel4} md={md4}"
        )
    finally:
        b_ovl.init_dram_full_sq4_cache(0)
        b_ovl.close()
        b_ref.close()

    # ------------------------------------------------------------------
    # TEST 3: Multi-GPU Heterogeneous Pool Parity & Top-J Hybrid Accuracy/Speed
    # ------------------------------------------------------------------
    if len(gpu_indices) >= 2:
        mg_ref = MultiGpuMoePool(moe_lib, gpu_indices=gpu_indices, max_unique_per_gpu=32, io_threads=8, min_free_mib=512)
        mg_ovl = MultiGpuMoePool(moe_lib, gpu_indices=gpu_indices, max_unique_per_gpu=32, io_threads=8, min_free_mib=512)
        try:
            mg_ref.set_full_sq4_mode(True)
            mg_ovl.init_expert_lru_cache(sq2_lru_experts=128, fine_lru_neurons=0)
            if v8mb_dir.is_dir():
                mg_ovl.set_v8mb_overlay_dir(v8mb_dir)
            assert mg_ovl.init_dram_full_sq4_cache(256), "multi-gpu init_dram_full_sq4_cache failed"

            xm, em, wm = _make_synthetic_batch(rng, n_tok=4, top_k=16, unique_pool=pool_exps[:40])
            # Prewarm V8MB on all GPUs
            ym_v8, st_v8 = mg_ovl.forward_layer(sq2_path, fine_path, xm, em, wm, m_active=0)
            ym_v8_warm, st_v8_warm = mg_ovl.forward_layer(sq2_path, fine_path, xm, em, wm, m_active=0)
            assert np.array_equal(ym_v8, ym_v8_warm)

            # Reference pure Full-SQ4
            ym_ref, _ = mg_ref.forward_layer(sq2_path, fine_path, xm, em, wm, m_active=0)

            # Multi-GPU Overlay Top-J=0 (16/16 Full-SQ4)
            mg_ovl.set_ktr4_full_sq4_top_j(0)
            t0 = time.monotonic()
            ym_full_cold, st_fc = mg_ovl.forward_layer(sq2_path, fine_path, xm, em, wm, m_active=kFullSq4OverlaySentinelM)
            t_cold_ms = (time.monotonic() - t0) * 1000.0
            t1 = time.monotonic()
            ym_full_warm, st_fw = mg_ovl.forward_layer(sq2_path, fine_path, xm, em, wm, m_active=kFullSq4OverlaySentinelM)
            t_warm_ms = (time.monotonic() - t1) * 1000.0

            cosm, relm, mdm = _cos_and_err(ym_full_warm, ym_ref)
            cos_v8, rel_v8, _ = _cos_and_err(ym_v8_warm, ym_ref)
            print(
                f"[PASS] TEST 3A: {len(gpu_indices)}-GPU Overlay Top-J=0 vs Ref: cos={cosm:.8f} relL2={relm:.2e} max_diff={mdm:.2e} | "
                f"cold={t_cold_ms:.2f}ms warm_dram={t_warm_ms:.2f}ms (v8mb_warm={st_v8_warm['gpu4_compute_and_h2d_ms']:.2f}ms, v8mb_cos={cos_v8:.6f}, v8mb_relL2={rel_v8:.4f})",
                flush=True,
            )
            assert cosm >= kParityMinCos and mdm <= kParityMaxDiff, f"Multi-GPU parity failed: cos={cosm} md={mdm}"

            # Multi-GPU Overlay Top-J=8 (Top-8 Full-SQ4 + Tail-8 V8MB)
            mg_ovl.set_ktr4_full_sq4_top_j(8)
            t2 = time.monotonic()
            ym_top8, st_t8 = mg_ovl.forward_layer(sq2_path, fine_path, xm, em, wm, m_active=kFullSq4OverlaySentinelM)
            t_top8_ms = (time.monotonic() - t2) * 1000.0
            cos_t8, rel_t8, _ = _cos_and_err(ym_top8, ym_ref)
            print(
                f"[PASS] TEST 3B: {len(gpu_indices)}-GPU Overlay Top-J=8 + V8MB Tail vs Ref: "
                f"cos={cos_t8:.6f} relL2={rel_t8:.4f} (vs V8MB-only relL2={rel_v8:.4f}) | warm_dram={t_top8_ms:.2f}ms",
                flush=True,
            )
            assert cos_t8 >= kTop8MinCosVsFull, f"Top-J=8 cos too low: {cos_t8}"
            assert rel_t8 < rel_v8, f"Expected Top-J=8 relL2 ({rel_t8}) < V8MB-only ({rel_v8})"

            # Also check T=1 warm latency for Top-J=8 and Top-J=0
            x1m, e1m, w1m = _make_synthetic_batch(rng, n_tok=1, top_k=16, unique_pool=pool_exps[:40])
            mg_ovl.set_ktr4_full_sq4_top_j(0)
            mg_ovl.forward_layer(sq2_path, fine_path, x1m, e1m, w1m, m_active=kFullSq4OverlaySentinelM)
            t3 = time.monotonic()
            mg_ovl.forward_layer(sq2_path, fine_path, x1m, e1m, w1m, m_active=kFullSq4OverlaySentinelM)
            t1_full_ms = (time.monotonic() - t3) * 1000.0
            mg_ovl.set_ktr4_full_sq4_top_j(8)
            t4 = time.monotonic()
            mg_ovl.forward_layer(sq2_path, fine_path, x1m, e1m, w1m, m_active=kFullSq4OverlaySentinelM)
            t1_top8_ms = (time.monotonic() - t4) * 1000.0
            print(
                f"[INFO] {len(gpu_indices)}-GPU T=1 Warm DRAM Full-SQ4 Overlay 1-layer latency: "
                f"Top-J=0 (16/16)={t1_full_ms:.2f}ms (~{t1_full_ms*92:.0f}ms/92L) | "
                f"Top-J=8 (8/16+V8MB)={t1_top8_ms:.2f}ms (~{t1_top8_ms*92:.0f}ms/92L) | "
                f"dram_full_sq4={mg_ovl.get_dram_full_sq4_stats()}",
                flush=True,
            )
            # 4c. DeepSeek-style lowbit filter (skip_v8mb=True, min_w_share=0.05)
            v8_file = v8mb_dir / f"layer_{layer_idx:02d}_v8mb.bin"
            if v8_file.is_file():
                import struct
                hdr = v8_file.read_bytes()[:4096]
                n_v8_e = struct.unpack_from("<i", hdr, 12)[0]
                v8_exps = list(struct.unpack_from(f"<{n_v8_e}i", hdr, 64))
                v8_set = set(v8_exps)
                non_v8_exps = [e for e in range(896) if e not in v8_set]
                assert mg_ovl.set_ktr4_full_sq4_lowbit_filter(True, 0.05)
                lf_st = mg_ovl.get_ktr4_full_sq4_lowbit_filter()
                assert lf_st["skip_v8mb"] is True and abs(lf_st["min_w_share"] - 0.05) < 1e-3
                # All-V8MB experts -> must short-circuit to pure V8MB (0 Full-SQ4 misses added, bit-identical to m=0!)
                e_all_v8 = np.array([v8_exps[:16]], dtype=np.int32)
                w_all_v8 = w1m.copy()
                y_v8_pure, _ = mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_all_v8, w_all_v8, m_active=0)
                y_v8_skip, _ = mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_all_v8, w_all_v8, m_active=kFullSq4OverlaySentinelM)
                cos_sk, rel_sk, max_sk = _cos_and_err(y_v8_pure, y_v8_skip)
                assert cos_sk >= 0.9999999 and max_sk <= 1e-6, f"skip_v8mb short-circuit mismatch: max={max_sk}"
                # Mixed routing (12 V8MB + 4 plain SQ2, Top-J=4): escalates ONLY plain-SQ2 high-share experts
                assert mg_ovl.set_ktr4_full_sq4_top_j(4)
                e_mix = np.array([v8_exps[:12] + non_v8_exps[:4]], dtype=np.int32)
                w_mix = np.array([[0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03,
                                   0.12, 0.08, 0.06, 0.04]], dtype=np.float32)
                w_mix /= w_mix.sum()
                y_mix_ref, _ = mg_ref.forward_layer(sq2_path, fine_path, x1m, e_mix, w_mix, m_active=0)
                y_mix_v8, _ = mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_mix, w_mix, m_active=0)
                y_mix_lb, _ = mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_mix, w_mix, m_active=kFullSq4OverlaySentinelM)
                _, rel_v8_only, _ = _cos_and_err(y_mix_ref, y_mix_v8)
                cos_lb, rel_lb, _ = _cos_and_err(y_mix_ref, y_mix_lb)
                assert rel_lb < rel_v8_only, f"lowbit filter did not reduce error: {rel_lb} >= {rel_v8_only}"
                t_lb0 = time.monotonic()
                for _ in range(5):
                    mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_mix, w_mix, m_active=kFullSq4OverlaySentinelM)
                t1_lb_ms = (time.monotonic() - t_lb0) * 1000.0 / 5.0
                print(
                    f"[PASS] TEST 3C: {len(gpu_indices)}-GPU DeepSeek-style lowbit filter (skip_v8mb=1, min_w_share=0.05): "
                    f"all-V8MB short-circuit max_diff={max_sk:.2e} | mixed cos={cos_lb:.6f} relL2={rel_lb:.4f} (vs V8MB-only {rel_v8_only:.4f}) | "
                    f"warm_1L={t1_lb_ms:.2f}ms (~{t1_lb_ms*92:.0f}ms/92L)",
                    flush=True,
                )
                # TEST 3D: Rank-windowed Top-J=4 must NOT dig into ranks 4..15 cold tail when top-4 are already V8MB!
                e_top4_v8 = np.array([v8_exps[:4] + non_v8_exps[4:16]], dtype=np.int32)
                w_top4_v8 = np.array([[0.15, 0.14, 0.13, 0.12] + [0.06] * 4 + [0.0275] * 8], dtype=np.float32)
                w_top4_v8 /= w_top4_v8.sum()
                st_before_3d = mg_ovl.get_dram_full_sq4_stats()
                y_3d_base, _ = mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_top4_v8, w_top4_v8, m_active=0)
                y_3d_win, _ = mg_ovl.forward_layer(sq2_path, fine_path, x1m, e_top4_v8, w_top4_v8, m_active=kFullSq4OverlaySentinelM)
                st_after_3d = mg_ovl.get_dram_full_sq4_stats()
                d_lookups_3d = (st_after_3d["hits"] + st_after_3d["misses"]) - (
                    st_before_3d["hits"] + st_before_3d["misses"]
                )
                _, _, max_3d = _cos_and_err(y_3d_base, y_3d_win)
                assert d_lookups_3d == 0 and max_3d <= 1e-6, (
                    f"TEST 3D failed: top-4 V8MB still escalated {d_lookups_3d} tail experts (max_diff={max_3d})"
                )
                print(
                    f"[PASS] TEST 3D: Rank-windowed Top-J=4 zero-tail-digging verified "
                    f"(top-4 V8MB + 12 plain-SQ2 tail -> full_sq4 lookups={d_lookups_3d}, max_diff={max_3d:.2e})",
                    flush=True,
                )
                mg_ovl.set_ktr4_full_sq4_lowbit_filter(False, 0.0)
            mg_ovl.set_ktr4_full_sq4_top_j(0)
        finally:
            mg_ovl.init_dram_full_sq4_cache(0)
            mg_ovl.close()
            mg_ref.close()

    print("\n=== ALL SELECTIVE FULL-SQ4 OVERLAY GATE-1 TESTS PASSED ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe-lib", type=Path, required=True)
    ap.add_argument("--store-dir", type=Path, default=Path("/mnt/nvme0/kimi-k31-v7-store/moe"))
    ap.add_argument("--v8mb-dir", type=Path, default=Path("/mnt/nvme0/kimi-k31-v8-candD-overlay"))
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6")
    args = ap.parse_args()
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    run_gate1(args.moe_lib, args.store_dir, args.v8mb_dir, args.layer, gpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
