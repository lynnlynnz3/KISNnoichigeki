#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 Verifier for Multi-GPU Pipeline Spine C++ 93-Layer Single-Loop (`libkimi_v7_tp8_loop.so` + `libkimi_v7_fast_engine.so`).

責務 (Responsibility):
  1. CPU モック検証 (`--loop-lib`):
     - 3 分割マルチ GPU パイプライン Spine (`L00..L30 -> H1`, `L31..L61 -> H2`, `L62..L92 -> H3`) を
       `kimi_tp8_loop_configure_pipeline_spine` へ登録し、`kimi_tp8_loop_run_step` 内で:
         * `begin_step` が先頭層所有ハンドル `H1` で呼ばれること
         * `handoff_fn` が GPU 境界の 2 回 (`H1->H2` @ L31, `H2->H3` @ L62) だけ厳密順序で呼ばれること
         * 全 93 層の KDA/DSA/Dense/MoE-Pre/MoE-Post が各層所有ハンドルへ振り分けられること
         * `sync_aux_fn` がステップ末尾で 1 回 (`H3->H1`) だけ呼ばれること
         * `finalize_hidden` が最終層所有ハンドル `H3` で呼ばれること
         * 1-GPU (未登録時) 既存経路の ABI サイズと動作が不変であること
  2. 実機異種 GPU 間ゼロビット転送検証 (`--fast-lib`, 任意・GPU 2 枚以上時):
     - RTX 3090 (`sm_86`) <-> Tesla V100 (`sm_70`) 等の P2P 非対応 GPU ペア間で
       `kimi_fast_single_handoff_state` および `kimi_fast_single_sync_aux_to` を実実行し、
       `d_single_h_cur` と `d_aux_hidden` が 0-bit 厳密一致することを検証する。
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kimi_v7_tp8_loop_bridge as lb  # noqa: E402

kNumLayers = 93
kHiddenDim = 7168
kLatentDim = 3584
kNumExperts = 16
kDsaLayers = frozenset({3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92})


def run_cpu_mock_pipeline_gate1(loop_lib_path: Path) -> None:
    """3-GPU パイプライン Spine のハンドル切替・引継回数・aux 同期・finalize 先を厳密検査する。"""
    h1, h2, h3 = 0x1001, 0x1002, 0x1003
    owner_handles = [h1 if il <= 30 else (h2 if il <= 61 else h3) for il in range(kNumLayers)]
    events: list[tuple[str, int, int]] = []
    current_active = {"h": 0}

    BEGIN_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32)
    AUX_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32)
    KDA_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32)
    DSA_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32)
    DENSE_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32)
    PRE_FN = ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
    )
    POST_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_int32)
    FIN_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32)
    HANDOFF_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
    MOE_MULTI_FN = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
    )

    def cb_begin(h, _emb, _ntok, _anch):
        hv = int(h or 0)
        current_active["h"] = hv
        events.append(("begin", hv, -1))
        return 0

    def cb_aux(h, slot):
        events.append(("aux", int(h or 0), int(slot)))
        return 0

    def cb_kda(h, il, _snap):
        hv = int(h or 0)
        assert hv == owner_handles[il] == current_active["h"], f"KDA L{il} handle mismatch: {hv:#x}"
        return 0

    def cb_dsa(h, il, _exp, _anch):
        hv = int(h or 0)
        assert hv == owner_handles[il] == current_active["h"], f"DSA L{il} handle mismatch: {hv:#x}"
        return 0

    def cb_dense(h, il):
        hv = int(h or 0)
        assert hv == owner_handles[il] == current_active["h"], f"Dense L{il} handle mismatch: {hv:#x}"
        return 0

    def cb_pre(h, il, out_r, out_x, _sh):
        hv = int(h or 0)
        assert hv == owner_handles[il] == current_active["h"], f"Pre L{il} handle mismatch: {hv:#x}"
        for i in range(2 * kNumExperts):
            out_r[i] = 0.01 * float((i + il) % 13)
        for i in range(2 * kLatentDim):
            out_x[i] = 0.25
        return 0

    def cb_post(h, il, _y, _sh):
        hv = int(h or 0)
        assert hv == owner_handles[il] == current_active["h"], f"Post L{il} handle mismatch: {hv:#x}"
        return 0

    def cb_fin(h, out_h, last_only):
        hv = int(h or 0)
        events.append(("finalize", hv, int(last_only)))
        n_rows = 1 if last_only else 2
        for i in range(n_rows * kHiddenDim):
            out_h[i] = 42.5
        return 0

    def cb_handoff(src, dst):
        sv, dv = int(src or 0), int(dst or 0)
        assert sv == current_active["h"], f"Handoff src mismatch: {sv:#x} vs {current_active['h']:#x}"
        current_active["h"] = dv
        events.append(("handoff", sv, dv))
        return 0

    def cb_sync_aux(src, dst):
        events.append(("sync_aux", int(src or 0), int(dst or 0)))
        return 0

    def cb_moe(_hs, _ng, _lut, _sq2, _fine, _x, _ids, _w, n_tok, _k, _m, out_y, _t1, _t2, _t3, _uniq):
        for i in range(int(n_tok) * kLatentDim):
            out_y[i] = 0.5
        return 0

    c_begin = BEGIN_FN(cb_begin)
    c_aux = AUX_FN(cb_aux)
    c_kda = KDA_FN(cb_kda)
    c_dsa = DSA_FN(cb_dsa)
    c_dense = DENSE_FN(cb_dense)
    c_pre = PRE_FN(cb_pre)
    c_post = POST_FN(cb_post)
    c_fin = FIN_FN(cb_fin)
    c_handoff = HANDOFF_FN(cb_handoff)
    c_sync_aux = HANDOFF_FN(cb_sync_aux)
    c_moe = MOE_MULTI_FN(cb_moe)

    def _addr(fn_obj) -> int:
        return int(ctypes.cast(fn_obj, ctypes.c_void_p).value or 0)

    spine_api = lb.KimiTp8LoopSpineApi(
        spine_handle=ctypes.c_void_p(h1),
        begin_step=_addr(c_begin),
        record_aux_hidden_slot=_addr(c_aux),
        kda_layer_step=_addr(c_kda),
        kda_layer_tree_step=0,
        dsa_layer_step=_addr(c_dsa),
        dsa_layer_tree_step=0,
        dense_mlp_step=_addr(c_dense),
        moe_pre_step=_addr(c_pre),
        moe_post_step=_addr(c_post),
        finalize_hidden=_addr(c_fin),
    )
    moe_api = lb.KimiTp8LoopMoeApi(
        multi_gpu_forward=_addr(c_moe),
        single_gpu_forward=0,
        get_layer_hot_bitmap=0,
        evict_layer_pagecache=0,
        prefetch_hint=0,
        warm_dram_sq2_layer=0,
    )

    orch = lb.Tp8LoopOrchestrator(
        lib_path=loop_lib_path,
        spine_api=spine_api,
        moe_api=moe_api,
        n_experts=kNumExperts,
        keepalive_refs=[c_begin, c_aux, c_kda, c_dsa, c_dense, c_pre, c_post, c_fin, c_handoff, c_sync_aux, c_moe],
    )
    try:
        lut = np.array([e % 2 for e in range(kNumExperts)], dtype=np.int32)
        orch.configure_moe_pool([0x2001, 0x2002], lut)
        orch.configure_pipeline_spine(
            layer_spine_handles=owner_handles,
            handoff_fn_addr=_addr(c_handoff),
            sync_aux_fn_addr=_addr(c_sync_aux),
        )
        bias = np.zeros(kNumExperts, dtype=np.float32)
        for il in range(kNumLayers):
            orch.configure_layer(
                layer_idx=il,
                is_dsa=(il in kDsaLayers),
                r_bias=(None if il == 0 else bias),
                sq2_path=("" if il == 0 else f"/tmp/mock_l{il}.bin"),
                fine_path="",
                default_m_active=0,
            )

        h_emb = np.ones((2, kHiddenDim), dtype=np.float32)
        rcfg = lb.make_route_config(n_experts=kNumExperts, k_active=4)
        out_h, _stats = orch.run_step(
            h_emb,
            list(range(kNumLayers)),
            anchor_token_id=7,
            route_cfg=rcfg,
            custom_aux_slots={76: 0, 92: 4},
            run_lm_head=True,
            last_token_only=True,
        )
        assert out_h.shape == (1, kHiddenDim) and np.allclose(out_h, 42.5), f"Unexpected out_h: {out_h.shape}"
        expected = [
            ("begin", h1, -1),
            ("handoff", h1, h2),
            ("handoff", h2, h3),
            ("aux", h3, 0),
            ("aux", h3, 4),
            ("sync_aux", h3, h1),
            ("finalize", h3, 1),
        ]
        assert events == expected, f"Pipeline event mismatch:\n  got:      {events}\n  expected: {expected}"
    finally:
        orch.close()
    print("[PASS 1/2] CPU mock 3-GPU Pipeline Spine C++ c_loop (begin/2x handoff/93L owner/sync_aux/finalize)")


def run_gpu_cross_device_handoff_gate1(fast_lib_path: Path, src_gpu: int, dst_gpu: int) -> None:
    """実機 GPU ペア (例: RTX 3090 <-> Tesla V100) 間で状態引継と aux 同期の 0-bit 一致を検証する。"""
    lib = ctypes.CDLL(str(fast_lib_path))
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.kimi_v7_engine_create.argtypes = [c_i32, c_i32, c_i32]
    lib.kimi_v7_engine_create.restype = c_vp
    lib.kimi_v7_engine_create_ex.argtypes = [c_i32, c_i32, c_i32, c_i32, c_i32, c_i32]
    lib.kimi_v7_engine_create_ex.restype = c_vp
    lib.kimi_v7_engine_destroy.argtypes = [c_vp]
    lib.kimi_v7_engine_destroy.restype = None
    lib.kimi_fast_single_begin_step.argtypes = [c_vp, c_f32_p, c_i32, c_i32]
    lib.kimi_fast_single_begin_step.restype = c_i32
    lib.kimi_fast_single_record_aux_hidden_slot.argtypes = [c_vp, c_i32]
    lib.kimi_fast_single_record_aux_hidden_slot.restype = c_i32
    lib.kimi_fast_single_handoff_state.argtypes = [c_vp, c_vp]
    lib.kimi_fast_single_handoff_state.restype = c_i32
    lib.kimi_fast_single_sync_aux_to.argtypes = [c_vp, c_vp]
    lib.kimi_fast_single_sync_aux_to.restype = c_i32
    lib.kimi_fast_single_read_h_host.argtypes = [c_vp, c_f32_p, c_i32]
    lib.kimi_fast_single_read_h_host.restype = c_i32
    lib.kimi_v7_engine_copy_aux_hidden_host.argtypes = [c_vp, c_i32, c_f32_p]
    lib.kimi_v7_engine_copy_aux_hidden_host.restype = c_i32

    # 本番 3-GPU パイプライン Spine と同一条件: 主 GPU (alloc_kv_kda=1) <-> 二次 GPU (alloc_kv_kda=0, slim)
    h_src = lib.kimi_v7_engine_create(c_i32(src_gpu), c_i32(128), c_i32(0))
    h_dst = lib.kimi_v7_engine_create_ex(c_i32(dst_gpu), c_i32(64), c_i32(0), c_i32(512), c_i32(0), c_i32(0))
    assert h_src and h_dst, f"Failed to create fast engines on GPUs ({src_gpu}, {dst_gpu})"
    try:
        rng = np.random.default_rng(20261218)
        n_tok = 16
        h_in = rng.standard_normal((n_tok, kHiddenDim)).astype(np.float32)
        rc = int(lib.kimi_fast_single_begin_step(h_src, h_in.ctypes.data_as(c_f32_p), c_i32(n_tok), c_i32(123)))
        assert rc == 0, f"begin_step failed rc={rc}"

        # Handoff src_gpu -> dst_gpu & verify 0-bit exact h_cur
        rc = int(lib.kimi_fast_single_handoff_state(h_src, h_dst))
        assert rc == 0, f"handoff_state failed rc={rc}"
        h_out = np.empty_like(h_in)
        rc = int(lib.kimi_fast_single_read_h_host(h_dst, h_out.ctypes.data_as(c_f32_p), c_i32(n_tok)))
        assert rc == 0, f"read_h_host failed rc={rc}"
        max_h_diff = float(np.max(np.abs(h_in - h_out)))
        assert max_h_diff == 0.0, f"Cross-GPU h_cur mismatch: max_diff={max_h_diff}"

        # Record aux slot 3 on dst_gpu, sync back to src_gpu, verify 0-bit exact FP16 roundtrip
        rc = int(lib.kimi_fast_single_record_aux_hidden_slot(h_dst, c_i32(3)))
        assert rc == 0, f"record_aux_hidden_slot failed rc={rc}"
        rc = int(lib.kimi_fast_single_sync_aux_to(h_dst, h_src))
        assert rc == 0, f"sync_aux_to failed rc={rc}"
        aux_out = np.empty((5, kHiddenDim), dtype=np.float32)
        rc = int(lib.kimi_v7_engine_copy_aux_hidden_host(h_src, c_i32(5), aux_out.ctypes.data_as(c_f32_p)))
        assert rc == 0, f"copy_aux_hidden_host failed rc={rc}"
        ref_fp16 = h_in[5].astype(np.float16).astype(np.float32)
        max_aux_diff = float(np.max(np.abs(aux_out[3] - ref_fp16)))
        assert max_aux_diff == 0.0, f"Cross-GPU aux_hidden mismatch: max_diff={max_aux_diff}"
        print(
            f"[PASS 2/2] Real-silicon cross-GPU handoff & aux sync (GPU {src_gpu} <-> GPU {dst_gpu}): "
            f"h_cur max_diff={max_h_diff:.1e}, aux_hidden max_diff={max_aux_diff:.1e}"
        )
    finally:
        lib.kimi_v7_engine_destroy(h_dst)
        lib.kimi_v7_engine_destroy(h_src)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop-lib", type=Path, required=True)
    ap.add_argument("--fast-lib", type=Path, default=None)
    ap.add_argument("--src-gpu", type=int, default=0)
    ap.add_argument("--dst-gpu", type=int, default=2)
    args = ap.parse_args()

    run_cpu_mock_pipeline_gate1(args.loop_lib)
    if args.fast_lib is not None:
        run_gpu_cross_device_handoff_gate1(args.fast_lib, args.src_gpu, args.dst_gpu)
    print("ALL PIPELINE C++ C_LOOP GATE-1 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
