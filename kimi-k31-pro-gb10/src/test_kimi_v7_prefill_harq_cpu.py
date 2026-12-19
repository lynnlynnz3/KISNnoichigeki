#!/usr/bin/env python3
"""Gate-1 Unit Tests for KISN Prefill-HARQ (Method A Online + Method B Speculative + Hybrid).

責務 (Responsibility):
  - `kimi_v7_prefill_harq.py` の方式 A (`online`) / 方式 B (`spec`) / ハイブリッド (`hybrid`) の
    判定論理・並列バースト・KV リセット不変条件・統計出力を CPU のみで厳密検証する。
  - `--loop-lib` 指定時はネイティブ C++ `libkimi_v7_tp8_loop.so` の方式 A
    (露出 ACK/NACK・2 段階予算・DRAM 第 2 ホット階層・プロンプト単位累積上限) を実機検証する。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

kSrcDir = Path(__file__).resolve().parent
if str(kSrcDir) not in sys.path:
    sys.path.insert(0, str(kSrcDir))

from kimi_v7_prefill_harq import (  # noqa: E402
    PrefillHarqConfig,
    PrefillHarqController,
    compute_top1_top2_margin_1d,
    detect_strict_domain_prompt,
    evaluate_speculative_prefill_harq,
    select_burst_experts_from_collector,
)


class _MockCollector:
    """テスト専用 Scout コレクタ (実 `NeuralScoutCollector` の最小互換契約)。"""

    def __init__(self, min_score_margin: float = 0.05) -> None:
        self.min_score_margin = float(min_score_margin)
        self.observed_calls = 0
        self.hot_coverage_pct = 100.0
        self._layer_mass: dict[int, dict[int, float]] = {}


class _MockMoe:
    """並列 DRAM バーストと直列 VRAM 昇格の呼び出し契約を検証するモック。"""

    def __init__(self) -> None:
        self.has_warm_dram_abi = True
        self.dram_calls: list[tuple[int, list[int], int]] = []
        self.vram_calls: list[tuple[int, list[int]]] = []
        self._lock = threading.Lock()
        self.bridges: list[Any] = []

    def warm_dram_sq2_layer(self, _sq2_path: Path, layer_idx: int, exp_ids: list[int]) -> dict[str, Any]:
        tid = threading.get_ident()
        with self._lock:
            self.dram_calls.append((int(layer_idx), [int(e) for e in exp_ids], tid))
        return {"supported": True, "loaded": len(exp_ids), "already_cached": 0}

    def preload_hot_experts(self, _sq2_path: Path, layer_idx: int, exp_ids: list[int]) -> dict[str, Any]:
        self.vram_calls.append((int(layer_idx), [int(e) for e in exp_ids]))
        return {"supported": True, "loaded": len(exp_ids), "already_hot": 0}


class _MockCLoop:
    def __init__(self) -> None:
        self.cfg_calls: list[dict[str, Any]] = []
        self.reset_budget_calls = 0
        self.stats = {
            "layers_ack": 0,
            "layers_nack": 0,
            "dram_free_hits": 0,
            "nvme_cold_loaded": 0,
        }

    def set_prefill_harq_config(self, **kwargs: Any) -> int:
        self.cfg_calls.append(dict(kwargs))
        return 0

    def reset_prefill_harq_prompt_budget(self) -> int:
        self.reset_budget_calls += 1
        return 0

    def get_prefill_harq_stats(self) -> dict[str, int]:
        return dict(self.stats)


class _MockRunner:
    def __init__(self) -> None:
        self.moe = _MockMoe()
        self.moe_dir = Path("/tmp/mock_moe_dir")
        self._tp8_c_loop = _MockCLoop()
        self.reset_calls: list[int] = []

    def reset_cache(self, decay_moe_shift: int = 0) -> None:
        self.reset_calls.append(int(decay_moe_shift))


class _MockDrafter:
    def __init__(self) -> None:
        self.reset_kv_calls = 0

    def reset_kv(self) -> None:
        self.reset_kv_calls += 1


def test_1_decision_and_strict_detection() -> None:
    assert detect_strict_domain_prompt("Write a CUDA warp reduction kernel using __shfl_down_sync.")
    assert detect_strict_domain_prompt("Compute 7^2026 mod 100 using Euler's totient theorem.")
    assert not detect_strict_domain_prompt("明日の晩ごはんは何がいいかな？ラーメンと寿司どっち？")

    logits = np.array([1.0, 2.5, 4.0, 3.2], dtype=np.float32)
    assert abs(compute_top1_top2_margin_1d(logits) - 0.8) < 1e-5

    cfg = PrefillHarqConfig(mode="hybrid", ack_hot_cov_prose_pct=82.0, ack_hot_cov_strict_pct=90.0)
    d_ack = evaluate_speculative_prefill_harq(
        hot_coverage_pct=85.0, first_token_margin=0.9, is_strict_prompt=False, cfg=cfg
    )
    assert d_ack.is_ack and d_ack.reason == "ack_hot_and_confident"

    d_nack_strict = evaluate_speculative_prefill_harq(
        hot_coverage_pct=85.0, first_token_margin=0.9, is_strict_prompt=True, cfg=cfg
    )
    assert (not d_nack_strict.is_ack) and d_nack_strict.reason == "nack_low_hot_coverage"

    d_nack_margin = evaluate_speculative_prefill_harq(
        hot_coverage_pct=95.0, first_token_margin=0.20, is_strict_prompt=False, cfg=cfg
    )
    assert (not d_nack_margin.is_ack) and d_nack_margin.reason == "nack_low_first_tok_margin"
    print("[TEST 1] PASS (decision logic + strict domain detection + margin)")


def test_2_burst_selection_ranking() -> None:
    col = _MockCollector()
    col._layer_mass = {
        1: {10: 0.45, 20: 0.25, 30: 0.01},
        2: {5: 0.80, 6: 0.15, 7: 0.12},
        3: {99: 0.60},
    }
    sel = select_burst_experts_from_collector(col, max_per_layer=2, max_total=4, min_neural_mass=0.05)
    # 上位 4 件: (2,5:0.80), (3,99:0.60), (1,10:0.45), (1,20:0.25)
    assert sel == {1: [10, 20], 2: [5], 3: [99]}, f"unexpected selection: {sel}"
    print("[TEST 2] PASS (cross-layer top-mass burst selection)")


def test_3_spec_ack_fast_path() -> None:
    runner = _MockRunner()
    drafter = _MockDrafter()
    ctrl = PrefillHarqController(PrefillHarqConfig(mode="spec"))
    calls: list[dict[str, Any]] = []

    def mock_prefill(**kwargs: Any) -> tuple[dict[str, Any], float, int]:
        calls.append(kwargs)
        col = kwargs.get("neural_scout_collector")
        assert col is not None
        col.observed_calls = 92
        col.hot_coverage_pct = 91.5
        return {"logits": np.array([[0.1, 2.5, 0.2]], dtype=np.float32)}, 0.5, 1

    out, rep = ctrl.run_prefill(
        runner=runner,
        drafter=drafter,
        prompt_ids=[1, 2, 3, 4],
        prompt_text="今日はいい天気ですね",
        layers=[0, 1, 2],
        aux_layer_ids=(0, 1),
        prefill_fn=mock_prefill,
        collector_cls=_MockCollector,
        allow_cold_cap=True,
        max_cold_override=4,
    )
    assert rep.decision == "ack"
    assert rep.passes_executed == 1
    assert len(calls) == 1
    assert calls[0]["max_cold_override"] == 0
    assert runner.reset_calls == []
    assert drafter.reset_kv_calls == 0
    assert runner.moe.dram_calls == []
    assert runner.moe.vram_calls == []
    assert out["logits"].shape == (1, 3)
    print("[TEST 3] PASS (Method B ACK -> 1-pass 0-Cold, zero reset, zero SSD burst)")


def test_4_hybrid_nack_burst_and_method_a_pass2() -> None:
    runner = _MockRunner()
    drafter = _MockDrafter()
    ctrl = PrefillHarqController(
        PrefillHarqConfig(mode="hybrid", burst_max_total_experts=8, burst_max_per_layer=2, burst_io_threads=2)
    )
    ctrl.configure_runtime(runner)
    assert runner._tp8_c_loop.cfg_calls and runner._tp8_c_loop.cfg_calls[-1]["enabled"] is True

    calls: list[dict[str, Any]] = []

    def mock_prefill(**kwargs: Any) -> tuple[dict[str, Any], float, int]:
        calls.append(kwargs)
        if len(calls) == 1:
            col = kwargs["neural_scout_collector"]
            col.observed_calls = 92
            col.hot_coverage_pct = 61.0
            col._layer_mass = {
                1: {101: 0.55, 102: 0.20},
                2: {201: 0.40},
                5: {501: 0.70, 502: 0.30},
            }
            return {"logits": np.array([[1.0, 1.05, 0.2]], dtype=np.float32)}, 0.5, 1
        # Pass 2 (Method A active)
        runner._tp8_c_loop.stats["layers_ack"] += 85
        runner._tp8_c_loop.stats["layers_nack"] += 7
        runner._tp8_c_loop.stats["dram_free_hits"] += 12
        runner._tp8_c_loop.stats["nvme_cold_loaded"] += 9
        return {"logits": np.array([[0.1, 4.2, 0.2]], dtype=np.float32)}, 0.5, 1

    _, rep = ctrl.run_prefill(
        runner=runner,
        drafter=drafter,
        prompt_ids=[10, 20, 30, 40],
        prompt_text="Write a CUDA kernel using __shfl_down_sync.",
        layers=[0, 1, 2, 5],
        aux_layer_ids=(0, 1),
        prefill_fn=mock_prefill,
        collector_cls=_MockCollector,
        allow_cold_cap=True,
        max_cold_override=4,
    )
    assert rep.decision == "nack"
    assert rep.is_strict_prompt is True
    assert rep.passes_executed == 2
    assert len(calls) == 2
    assert calls[0]["max_cold_override"] == 0
    assert calls[1]["max_cold_override"] == 4  # hybrid keeps Method A cold budget on Pass 2
    assert runner.reset_calls == [0]  # decay_moe_shift=0 preserves freshly promoted experts
    assert drafter.reset_kv_calls == 1
    assert runner._tp8_c_loop.reset_budget_calls == 2  # start of prompt + start of Pass 2
    assert rep.burst_selected_experts == 5
    assert rep.burst_dram_loaded == 5
    assert rep.burst_vram_loaded == 5
    assert rep.method_a_layers_ack_delta == 85
    assert rep.method_a_layers_nack_delta == 7
    assert rep.method_a_dram_free_hits_delta == 12
    assert rep.method_a_nvme_cold_delta == 9
    print("[TEST 4] PASS (Hybrid NACK -> Parallel RAID burst + decay=0 reset + Method A Pass 2)")


def test_5_online_method_a_single_pass() -> None:
    runner = _MockRunner()
    drafter = _MockDrafter()
    ctrl = PrefillHarqController(PrefillHarqConfig(mode="online"))
    calls: list[dict[str, Any]] = []

    def mock_prefill(**kwargs: Any) -> tuple[dict[str, Any], float, int]:
        calls.append(kwargs)
        runner._tp8_c_loop.stats["layers_ack"] += 70
        runner._tp8_c_loop.stats["layers_nack"] += 22
        runner._tp8_c_loop.stats["nvme_cold_loaded"] += 30
        return {"logits": np.array([[0.1, 3.0, 0.2]], dtype=np.float32)}, 0.5, 1

    _, rep = ctrl.run_prefill(
        runner=runner,
        drafter=drafter,
        prompt_ids=[1, 2, 3],
        prompt_text="Explain PostgreSQL DENSE_RANK().",
        layers=[0, 1, 2],
        aux_layer_ids=(0, 1),
        prefill_fn=mock_prefill,
        collector_cls=_MockCollector,
        allow_cold_cap=True,
        max_cold_override=4,
    )
    assert rep.decision == "online_1pass"
    assert rep.passes_executed == 1
    assert len(calls) == 1
    assert calls[0]["max_cold_override"] == 4
    assert rep.method_a_layers_ack_delta == 70
    assert rep.method_a_layers_nack_delta == 22
    assert rep.method_a_nvme_cold_delta == 30
    print("[TEST 5] PASS (Method A Online 1-pass telemetry + budget reset)")


def test_6_native_cpp_method_a_gate1(loop_lib: Path) -> None:
    """実 C++ `libkimi_v7_tp8_loop.so` の方式 A (ACK/NACK・DRAM 無料ホット・プロンプト上限) を直接検証する。"""
    import ctypes
    from kimi_v7_tp8_loop_bridge import (
        KimiTp8LoopMoeApi,
        KimiTp8LoopSpineApi,
        Tp8LoopOrchestrator,
        make_route_config,
    )

    n_exp = 64
    k_use = 4
    n_tok = 4
    r_logits_by_layer: dict[int, np.ndarray] = {}
    vram_hot_by_layer: dict[int, set[int]] = {
        1: {0, 1, 2, 3, 4, 5},         # L1: VRAM hot covers ~95% -> ACK (0 cold)
        2: {0, 1, 2, 3},               # L2: DRAM has {10,11} -> combined hot covers ~95% -> ACK + DRAM hits!
        3: {0, 1, 2, 3},               # L3: NVMe cold {20,21,22,23} dominate (>50%) -> Tier-2 NACK -> loads up to cap!
    }
    dram_hot_by_layer: dict[int, set[int]] = {
        1: set(),
        2: {10, 11},
        3: set(),
    }

    # Build deterministic router logits so sigmoid(logits) produces exact desired exposure
    for il in (1, 2, 3):
        arr = np.full((n_tok, n_exp), -6.0, dtype=np.float32)
        if il == 1:
            arr[:, [0, 1, 2, 3]] = 4.0  # all in VRAM -> cold exposure = 0.0 -> ACK
        elif il == 2:
            arr[:, [0, 1, 10, 11]] = 4.0  # 10,11 in DRAM -> with DRAM-free: cold exposure = 0.0 -> ACK!
        elif il == 3:
            arr[:, [20, 21, 22, 23]] = 4.0  # all NVMe cold -> cold exposure = 1.0 -> NACK!
        r_logits_by_layer[il] = arr

    recorded_exps: dict[int, list[list[int]]] = {1: [], 2: [], 3: []}

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32)
    def cb_begin(_h: int, _e: Any, _n: int, _a: int) -> int:
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32)
    def cb_kda(_h: int, _il: int, _s: int) -> int:
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32)
    def cb_dsa(_h: int, _il: int, _e: int, _a: int) -> int:
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32)
    def cb_dense(_h: int, _il: int) -> int:
        return 0

    @ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
    )
    def cb_moe_pre(_h: int, il: int, out_r: Any, out_x: Any, _async: int) -> int:
        src = r_logits_by_layer[int(il)]
        dst = np.ctypeslib.as_array(out_r, shape=(n_tok, n_exp))
        dst[:] = src
        x_dst = np.ctypeslib.as_array(out_x, shape=(n_tok, 3584))
        x_dst.fill(0.0)
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_int32)
    def cb_moe_post(_h: int, _il: int, _y: Any, _add: int) -> int:
        return 0

    @ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    )
    def cb_moe_fwd(
        _h: int, sq2_p: bytes, _fp: Any, _x: Any, e_ptr: Any, _w: Any,
        y_ptr: Any, nt: int, tk: int, _m: int, out_stats: Any,
    ) -> int:
        name = sq2_p.decode("utf-8")
        il = int(name.split("_")[1])
        eids = sorted(set(int(x) for x in np.ctypeslib.as_array(e_ptr, shape=(nt * tk,))))
        recorded_exps[il].append(eids)
        np.ctypeslib.as_array(y_ptr, shape=(nt, 3584)).fill(0.0)
        if out_stats:
            for j in range(5):
                out_stats[j] = 0.0
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8))
    def cb_hot(_h: int, il: int, out_bm: Any) -> int:
        bm = np.ctypeslib.as_array(out_bm, shape=(n_exp,))
        for eid in vram_hot_by_layer.get(int(il), set()):
            bm[eid] = 1
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8))
    def cb_dram(_h: int, il: int, out_bm: Any) -> int:
        bm = np.ctypeslib.as_array(out_bm, shape=(n_exp,))
        for eid in dram_hot_by_layer.get(int(il), set()):
            bm[eid] = 1
        return 0

    spine_api = KimiTp8LoopSpineApi(
        spine_handle=1,
        begin_step=ctypes.cast(cb_begin, ctypes.c_void_p).value,
        record_aux_hidden_slot=0,
        kda_layer_step=ctypes.cast(cb_kda, ctypes.c_void_p).value,
        kda_layer_tree_step=0,
        dsa_layer_step=ctypes.cast(cb_dsa, ctypes.c_void_p).value,
        dsa_layer_tree_step=0,
        dense_mlp_step=ctypes.cast(cb_dense, ctypes.c_void_p).value,
        moe_pre_step=ctypes.cast(cb_moe_pre, ctypes.c_void_p).value,
        moe_post_step=ctypes.cast(cb_moe_post, ctypes.c_void_p).value,
        finalize_hidden=0,
    )
    moe_api = KimiTp8LoopMoeApi(
        multi_gpu_forward=0,
        single_gpu_forward=ctypes.cast(cb_moe_fwd, ctypes.c_void_p).value,
        get_layer_hot_bitmap=ctypes.cast(cb_hot, ctypes.c_void_p).value,
        evict_layer_pagecache=0,
        prefetch_hint=0,
        warm_dram_sq2_layer=0,
    )
    keep = [cb_begin, cb_kda, cb_dsa, cb_dense, cb_moe_pre, cb_moe_post, cb_moe_fwd, cb_hot, cb_dram]
    with Tp8LoopOrchestrator(
        lib_path=loop_lib, spine_api=spine_api, moe_api=moe_api, n_experts=n_exp, keepalive_refs=keep
    ) as orch:
        orch.configure_moe_pool(moe_handles=[1], owner_lut=np.zeros(n_exp, dtype=np.int32))
        orch.set_dram_bitmap_fn(int(ctypes.cast(cb_dram, ctypes.c_void_p).value))
        orch.set_prefill_harq_config(
            enabled=True,
            exposure_thresh=0.22,
            mid_exposure_thresh=0.38,
            dram_free_enabled=True,
            prompt_cap_per_layer=2,
        )
        for il in (1, 2, 3):
            orch.configure_layer(
                layer_idx=il,
                is_dsa=False,
                default_m_active=0,
                r_bias=np.zeros(n_exp, dtype=np.float32),
                sq2_path=f"/tmp/layer_{il:02d}_h64sq2.bin",
                fine_path="",
            )
        rcfg = make_route_config(
            n_experts=n_exp,
            k_active=k_use,
            cache_bias=0.0,
            max_cold_experts=4,
            allow_cold_cap=True,
        )
        h_emb = np.zeros((n_tok, 7168), dtype=np.float32)

        # Chunk 1 of prompt
        orch.reset_prefill_harq_prompt_budget()
        orch.run_step(h_emb, [1, 2, 3], 0, rcfg, run_lm_head=False)
        # L1: ACK (all VRAM), L2: ACK + DRAM-free {10,11} picked!, L3: NACK capped at prompt_cap=2 ({20,21})!
        assert recorded_exps[1][-1] == [0, 1, 2, 3], f"L1 unexpected: {recorded_exps[1][-1]}"
        assert recorded_exps[2][-1] == [0, 1, 10, 11], f"L2 DRAM-free failed: {recorded_exps[2][-1]}"
        l3_cold_c1 = [e for e in recorded_exps[3][-1] if e not in vram_hot_by_layer[3]]
        assert len(l3_cold_c1) == 2, f"L3 prompt cap=2 violated in chunk 1: {recorded_exps[3][-1]}"

        # Chunk 2 of SAME prompt (no budget reset) -> L3 prompt budget exhausted -> ACK (0 cold)!
        orch.run_step(h_emb, [1, 2, 3], 0, rcfg, run_lm_head=False)
        l3_cold_c2 = [e for e in recorded_exps[3][-1] if e not in vram_hot_by_layer[3]]
        assert len(l3_cold_c2) == 0, f"L3 prompt cap exhausted should yield 0 cold: {recorded_exps[3][-1]}"

        st = orch.get_prefill_harq_stats()
        assert st["layers_ack"] == 5, f"expected 5 ACK layers across 2 chunks, got {st}"
        assert st["layers_nack"] == 1, f"expected 1 NACK layer across 2 chunks, got {st}"
        assert st["dram_free_hits"] == 4, f"expected 4 DRAM-free hits (2/chunk x 2 chunks), got {st}"
        assert st["nvme_cold_loaded"] == 2, f"expected 2 NVMe cold loaded total, got {st}"

        # New prompt budget reset -> L3 can load 2 cold experts again
        orch.reset_prefill_harq_prompt_budget()
        orch.run_step(h_emb, [3], 0, rcfg, run_lm_head=False)
        l3_cold_p2 = [e for e in recorded_exps[3][-1] if e not in vram_hot_by_layer[3]]
        assert len(l3_cold_p2) == 2, f"L3 after reset should allow 2 cold again: {recorded_exps[3][-1]}"

    print("[TEST 6] PASS (Native C++ libkimi_v7_tp8_loop.so Method A: ACK/NACK + DRAM-free + Prompt Cap)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop-lib", type=Path, default=None, help="Optional path to compiled libkimi_v7_tp8_loop.so")
    args = ap.parse_args()

    test_1_decision_and_strict_detection()
    test_2_burst_selection_ranking()
    test_3_spec_ack_fast_path()
    test_4_hybrid_nack_burst_and_method_a_pass2()
    test_5_online_method_a_single_pass()
    if args.loop_lib is not None:
        test_6_native_cpp_method_a_gate1(args.loop_lib)
    print("[ALL PASS] KISN Prefill-HARQ Gate-1 suite passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
