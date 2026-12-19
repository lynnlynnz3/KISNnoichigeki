#!/usr/bin/env python3
"""
Gate-1 exact numerical equivalence & 4x V100 real-silicon speedup A/B for:
  - KIMI_V7_ATTN_FAST=0 (baseline)
  - KIMI_V7_ATTN_FAST=1 (Split-V Register-Resident KDA + Split-KV Multi-Word FlashDecoding DSA)
  - KIMI_V7_DSA_CROSSWORD=1 (Multi-Word x Multi-Dim 64-d Coarse-to-Fine Crossword DSA)
"""
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tmp/kimi_prefill_harq_orch/src")
from kimi_v7_inference_proto import SafetensorsShardReader
from kimi_v7_spine_tp8_bridge import Tp8SpineBridge, KisnTreeVerifyPlan

STORE_ROOT = Path("/mnt/nvme0/kimi-k31-v7-store")
LIB_PATH = Path("/tmp/kimi_prefill_harq_orch/build/libkimi_v7_v100_spine_tp8.so")


def run_mode(attn_fast: int, dsa_cw: int, profile: str = "calibrated_v8") -> dict:
    os.environ["KIMI_V7_SPINE_FAST_GEMV"] = "1"
    os.environ["KIMI_V7_TP8_ALLREDUCE_FUSED"] = "1"
    os.environ["KIMI_V7_ATTN_FAST"] = str(attn_fast)
    os.environ["KIMI_V7_DSA_CROSSWORD"] = str(dsa_cw)

    bridge = Tp8SpineBridge(
        lib_path=LIB_PATH,
        gpu_indices=[0, 1, 2, 3],
        max_ctx_len=4608,
        min_free_mib=512,
        spine_quant_profile=profile,
    )
    global_reader = SafetensorsShardReader(STORE_ROOT / "spine" / "global_spine.safetensors")
    small_cache = {}
    layers = [1, 3, 21, 23]
    try:
        bridge.load_all_spine_layers(
            spine_dir=STORE_ROOT / "spine",
            global_reader=global_reader,
            small_f32_cache=small_cache,
            layers=layers,
            spine_quant_profile=profile,
        )
    finally:
        global_reader.close()

    rng = np.random.default_rng(1234)
    # Deterministic inputs for Gate-1
    h_pre = rng.standard_normal((32, 7168)).astype(np.float32) * 0.05
    h_t1 = rng.standard_normal((1, 7168)).astype(np.float32) * 0.05
    h_t8 = rng.standard_normal((8, 7168)).astype(np.float32) * 0.05
    h_t32 = rng.standard_normal((32, 7168)).astype(np.float32) * 0.05

    def read_hidden(n_tok: int) -> np.ndarray:
        out = np.zeros((n_tok, 7168), dtype=np.float32)
        return bridge.finalize_hidden(out, last_token_only=False)

    # Warmup / fill ctx=1024 deterministically across all 4 layers (32 x 32 = 1024 tokens)
    for chunk in range(32):
        hc = rng.standard_normal((32, 7168)).astype(np.float32) * 0.05
        bridge.begin_step(hc, 1)
        bridge.kda_layer_step(1, False)
        bridge.dsa_layer_step(3, False, 1)
        bridge.kda_layer_step(21, False)
        bridge.dsa_layer_step(23, False, 1)
    bridge.sync_all()

    # Gate-1 check at ctx=1024: T=1, T=8, T=32, and Tree(n=8)
    # NOTE: Must call moe_pre_step + moe_post_step after each Attention layer so d_h receives d_prefix_sum!
    r_logits = np.zeros((32, 896), dtype=np.float32)
    x_lat = np.zeros((32, 3584), dtype=np.float32)
    y_lat = np.zeros((32, 3584), dtype=np.float32)
    def run_4layers(hin: np.ndarray) -> np.ndarray:
        n = hin.shape[0]
        rl = np.ascontiguousarray(r_logits[:n])
        xl = np.ascontiguousarray(x_lat[:n])
        yl = np.ascontiguousarray(y_lat[:n])
        bridge.begin_step(hin, 1)
        bridge.kda_layer_step(1, False)
        bridge.moe_pre_step(1, rl, xl, True)
        bridge.moe_post_step(1, yl, True)
        bridge.dsa_layer_step(3, False, 1)
        bridge.moe_pre_step(3, rl, xl, True)
        bridge.moe_post_step(3, yl, True)
        bridge.kda_layer_step(21, False)
        bridge.moe_pre_step(21, rl, xl, True)
        bridge.moe_post_step(21, yl, True)
        bridge.dsa_layer_step(23, False, 1)
        bridge.moe_pre_step(23, rl, xl, True)
        bridge.moe_post_step(23, yl, True)
        bridge.sync_all()
        return read_hidden(n).copy()

    outs = {}
    for name, hin in [("t1_ctx1024", h_t1), ("t8_ctx1024", h_t8), ("t32_ctx1024", h_t32)]:
        outs[name] = run_4layers(hin)

    # Tree step (n=8: root 0 -> chain 1,2,3 and branch 4,5,6,7)
    plan = KisnTreeVerifyPlan()
    plan.n_nodes = 8
    parents = [-1, 0, 1, 2, 0, 4, 5, 6]
    offsets = [0, 1, 2, 3, 1, 2, 3, 4]
    for i in range(8):
        plan.parent_idx[i] = parents[i]
        plan.pos_offset[i] = offsets[i]
    rl8 = np.ascontiguousarray(r_logits[:8])
    xl8 = np.ascontiguousarray(x_lat[:8])
    yl8 = np.ascontiguousarray(y_lat[:8])
    bridge.begin_step(h_t8, 1)
    bridge.kda_layer_tree_step(1, plan)
    bridge.moe_pre_step(1, rl8, xl8, True)
    bridge.moe_post_step(1, yl8, True)
    bridge.dsa_layer_tree_step(3, plan, False)
    bridge.moe_pre_step(3, rl8, xl8, True)
    bridge.moe_post_step(3, yl8, True)
    bridge.kda_layer_tree_step(21, plan)
    bridge.moe_pre_step(21, rl8, xl8, True)
    bridge.moe_post_step(21, yl8, True)
    bridge.dsa_layer_tree_step(23, plan, False)
    bridge.moe_pre_step(23, rl8, xl8, True)
    bridge.moe_post_step(23, yl8, True)
    bridge.sync_all()
    outs["tree8_ctx1024"] = read_hidden(8).copy()
    bridge.commit_tree_path([0, 1, 2, 3])

    # Speed benchmark at ctx~1072 and ctx~3072
    timings = {}
    def bench_point(label: str, n_tok: int, n_iters: int) -> None:
        hin = h_t1 if n_tok == 1 else (h_t8 if n_tok == 8 else h_t32)
        for _ in range(3):
            bridge.begin_step(hin, 1)
            bridge.kda_layer_step(1, False)
            bridge.dsa_layer_step(3, False, 1)
        bridge.sync_all()

        t_kda = 0.0
        t_dsa = 0.0
        for _ in range(n_iters):
            bridge.begin_step(hin, 1)
            bridge.sync_all()
            t0 = time.perf_counter()
            bridge.kda_layer_step(1, False)
            bridge.kda_layer_step(21, False)
            bridge.sync_all()
            t_kda += (time.perf_counter() - t0) * 1000.0 / 2.0

            t0 = time.perf_counter()
            bridge.dsa_layer_step(3, False, 1)
            bridge.dsa_layer_step(23, False, 1)
            bridge.sync_all()
            t_dsa += (time.perf_counter() - t0) * 1000.0 / 2.0
        kda_ms = t_kda / n_iters
        dsa_ms = t_dsa / n_iters
        timings[f"{label}_T{n_tok}"] = (kda_ms, dsa_ms, 69.0 * kda_ms + 24.0 * dsa_ms)

    bench_point("ctx1024", 1, 20)
    bench_point("ctx1024", 8, 12)
    bench_point("ctx1024", 32, 6)

    # Fill to ctx~3072
    for _ in range(60):
        bridge.begin_step(h_pre, 1)
        bridge.dsa_layer_step(3, False, 1)
        bridge.dsa_layer_step(23, False, 1)
    bridge.sync_all()
    bench_point("ctx3072", 1, 15)
    bench_point("ctx3072", 8, 10)
    bench_point("ctx3072", 32, 5)

    bridge.close()
    return {"outs": outs, "timings": timings}


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


if __name__ == "__main__":
    print("=== Running Baseline (ATTN_FAST=0) ===", flush=True)
    base = run_mode(0, 0)
    print("=== Running ATTN_FAST=1 (Exact Split-V KDA + Split-KV Multi-Word DSA) ===", flush=True)
    fast = run_mode(1, 0)
    print("=== Running ATTN_FAST=1 + DSA_CROSSWORD=1 ===", flush=True)
    cw = run_mode(1, 1)

    print("\n==================== GATE-1 NUMERICAL EQUIVALENCE ====================", flush=True)
    for k in base["outs"]:
        d_f = np.max(np.abs(base["outs"][k] - fast["outs"][k]))
        c_f = cos_sim(base["outs"][k], fast["outs"][k])
        d_c = np.max(np.abs(base["outs"][k] - cw["outs"][k]))
        c_c = cos_sim(base["outs"][k], cw["outs"][k])
        print(f"  {k:14s} | FAST: cos={c_f:.7f} max_diff={d_f:.3e} | CROSSWORD: cos={c_c:.7f} max_diff={d_c:.3e}", flush=True)

    print("\n==================== 4x V100 REAL-SILICON SPEEDUP (69 KDA + 24 DSA = 93L ATTN) ====================", flush=True)
    for k in base["timings"]:
        bk, bd, bt = base["timings"][k]
        fk, fd, ft = fast["timings"][k]
        ck, cd, ct = cw["timings"][k]
        print(
            f"  {k:12s} | BASE: KDA={bk:.3f}ms DSA={bd:.3f}ms ATTN93={bt:6.1f}ms | "
            f"FAST: KDA={fk:.3f}ms ({bk/fk:.2f}x) DSA={fd:.3f}ms ({bd/fd:.2f}x) ATTN93={ft:5.1f}ms ({bt/ft:.2f}x) | "
            f"CW: DSA={cd:.3f}ms ({bd/cd:.2f}x) ATTN93={ct:5.1f}ms ({bt/ct:.2f}x)",
            flush=True,
        )
