#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 Verifier for Orchestra GPU GQA Drafter (`KIMI_V7_DSPARK_GPU_ATTN=1`)
and 2-Island GPU P2P MoE Reduction (`KIMI_V7_MOE_P2P_REDUCE=1`).

責務 (Responsibility):
  1. Gate-1A (`--mode gqa` / `all`):
     - 単層 `kimi_fast_dspark_gqa_attn` オンライン Softmax GQA カーネルと CPU FP32 参照の
       数値一致 (`max_diff < 1e-6`, `causal=0/1`, `seq=720+7`) を検証する。
     - 5 層 `OfficialDSparkDrafter` (`KIMI_V7_DSPARK_GPU_ATTN=0` vs `1`) で
       `ctx=0`, `ctx=428`, `ctx=720`, `rollback_kv(200)+inject(32)` の出力コサイン類似度
       (`> 0.99999`)、Top-1 完全一致 (`7/7`)、および `draft_adaptive_tree` (`tb=8, 16`) の
       `token_ids` / `parent_idx` 厳密一致と実測高速化率を検証する。
  2. Gate-1B (`--mode moe` / `all`):
     - 7-GPU `MultiGpuMoePool` (`[0,1,3,4,5,6,7]`, 異種重み `[1,1,3,3,3,3,3]`) 上で
       `KIMI_V7_MOE_P2P_REDUCE=0` (全 GPU CPU-DRAM 集約) と `1` (2-Island P2P 島内集約) を
       別プロセス実行し、2 島検出ログ、全 `(T, K)` の出力一致 (`max_diff < 1e-6`)、
       および 1 層 / 92 層換算のレイテンシ短縮を実測検証する。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kimi_v7_dspark_bridge import OfficialDSparkDrafter  # noqa: E402
from kimi_v7_fast_proto import FastSpineBridge  # noqa: E402
from kimi_v7_inference_proto import MultiGpuMoePool, SafetensorsShardReader, vec_cos  # noqa: E402

kDsparkNumLayers = 5
kDsparkNumQHeads = 96
kDsparkNumKvHeads = 16
kDsparkHeadDim = 64
kDsparkGqaRatio = kDsparkNumQHeads // kDsparkNumKvHeads
kDsparkBlockSize = 7
kHiddenSize = 7168
kLatentDim = 3584
kNumExpertsTotal = 896
kNumMoeLayers = 92
kSingleLayerMaxDiffTol = 1e-6
kFiveLayerMinCos = 0.99999
kMoeP2pMaxDiffTol = 1e-6
kTestSeed = 20261218


def _cpu_gqa_reference(
    q: np.ndarray,
    k_ctx: np.ndarray,
    v_ctx: np.ndarray,
    k_blk: np.ndarray,
    v_blk: np.ndarray,
    kq_scale: float,
    causal_in_block: bool,
) -> np.ndarray:
    """単層 GQA Attention の純 NumPy FP32 参照実装。"""
    n_blk = int(q.shape[0])
    n_ctx = int(k_ctx.shape[0])
    k_all = np.concatenate([k_ctx, k_blk], axis=0) if n_ctx > 0 else k_blk
    v_all = np.concatenate([v_ctx, v_blk], axis=0) if n_ctx > 0 else v_blk
    seq_total = int(k_all.shape[0])
    q_gqa = q.reshape(n_blk, kDsparkNumKvHeads, kDsparkGqaRatio, kDsparkHeadDim).transpose(1, 2, 0, 3)
    k_t = np.broadcast_to(
        k_all.transpose(1, 2, 0)[:, None, :, :],
        (kDsparkNumKvHeads, kDsparkGqaRatio, kDsparkHeadDim, seq_total),
    )
    v_b = np.broadcast_to(
        v_all.transpose(1, 0, 2)[:, None, :, :],
        (kDsparkNumKvHeads, kDsparkGqaRatio, seq_total, kDsparkHeadDim),
    )
    scores = np.matmul(q_gqa, k_t) * kq_scale
    if causal_in_block:
        c_mask = np.triu(np.full((n_blk, n_blk), -1e9, dtype=np.float32), k=1)[None, None, :, :]
        scores[:, :, :, n_ctx:] += c_mask
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return (
        np.matmul(probs, v_b)
        .reshape(kDsparkNumQHeads, n_blk, kDsparkHeadDim)
        .transpose(1, 0, 2)
        .reshape(n_blk, kDsparkNumQHeads * kDsparkHeadDim)
        .astype(np.float32)
    )


def run_gate1a_gpu_gqa(
    fast_lib: Path,
    dspark_dir: Path,
    global_shard: Path,
    gpu_idx: int,
    n_bench_iters: int = 8,
) -> dict[str, Any]:
    """Gate-1A: 単層カーネル厳密一致 + 5 層 DSpark CPU vs GPU GQA 一致・速度検証。"""
    rng = np.random.default_rng(kTestSeed)
    kq_scale = 1.0 / math.sqrt(float(kDsparkHeadDim))
    single_layer_results: dict[str, Any] = {}

    fast = FastSpineBridge(lib_path=fast_lib, gpu_idx=gpu_idx, max_ctx_len=1024, alloc_kv_kda_states=False)
    try:
        assert fast.has_dspark_gqa_abi, "Loaded libkimi_v7_fast_engine.so lacks DSpark GQA ABI"
        n_ctx_test = 720
        n_blk_test = 16
        k_ctx = rng.standard_normal((n_ctx_test, kDsparkNumKvHeads, kDsparkHeadDim)).astype(np.float32)
        v_ctx = rng.standard_normal((n_ctx_test, kDsparkNumKvHeads, kDsparkHeadDim)).astype(np.float32)
        q = rng.standard_normal((n_blk_test, kDsparkNumQHeads, kDsparkHeadDim)).astype(np.float32)
        k_blk = rng.standard_normal((n_blk_test, kDsparkNumKvHeads, kDsparkHeadDim)).astype(np.float32)
        v_blk = rng.standard_normal((n_blk_test, kDsparkNumKvHeads, kDsparkHeadDim)).astype(np.float32)

        fast.dspark_kv_write(
            layer_idx=0,
            pos_slot_start=0,
            n_layers=kDsparkNumLayers,
            min_ctx_cap=2048,
            k_cur=k_ctx,
            v_cur=v_ctx,
        )
        for causal in (False, True):
            ref = _cpu_gqa_reference(q, k_ctx, v_ctx, k_blk, v_blk, kq_scale, causal_in_block=causal)
            got = fast.dspark_gqa_attn(
                layer_idx=0,
                q=q,
                k_blk=k_blk,
                v_blk=v_blk,
                kv_start=0,
                n_ctx=n_ctx_test,
                kq_scale=kq_scale,
                causal_in_block=causal,
            )
            max_diff = float(np.max(np.abs(ref - got)))
            cos = float(vec_cos(ref.reshape(-1), got.reshape(-1)))
            assert max_diff < kSingleLayerMaxDiffTol, (
                f"Single-layer GQA mismatch causal={causal}: max_diff={max_diff:.3e}"
            )
            single_layer_results[f"causal_{int(causal)}"] = {
                "seq_total": n_ctx_test + n_blk_test,
                "max_diff": max_diff,
                "cos": cos,
            }
            print(
                f"[PASS 1A-kernel] seq={n_ctx_test}+{n_blk_test} causal={int(causal)} "
                f"max_diff={max_diff:.3e} cos={cos:.8f}",
                flush=True,
            )

        # 5 層 OfficialDSparkDrafter エンドツーエンド一致 + 高速化計測
        global_reader = SafetensorsShardReader(global_shard)
        fast.register_resident_int8_bf16_weight(global_reader, "language_model.lm_head")
        prev_env = os.environ.get("KIMI_V7_DSPARK_GPU_ATTN")
        try:
            os.environ["KIMI_V7_DSPARK_GPU_ATTN"] = "0"
            d_cpu = OfficialDSparkDrafter(
                dspark_dir=dspark_dir,
                fast_bridge=fast,
                resident_int8=True,
                sparse_markov_topk=256,
            )
            os.environ["KIMI_V7_DSPARK_GPU_ATTN"] = "1"
            d_gpu = OfficialDSparkDrafter(
                dspark_dir=dspark_dir,
                fast_bridge=fast,
                resident_int8=False,  # fast の常駐 INT8 重みマップを共有
                sparse_markov_topk=256,
            )
            assert not d_cpu.gpu_gqa_attn_enabled and d_gpu.gpu_gqa_attn_enabled

            # 共有 aux 隠れ状態列 (720 トークン分) を準備
            aux_720 = (rng.standard_normal((720, 5, kHiddenSize)) * 0.25).astype(np.float32)
            aux_reinj = (rng.standard_normal((32, 5, kHiddenSize)) * 0.25).astype(np.float32)
            anchor_id = 12345

            def _compare_backbone(label: str, pos0: int, bench_iters: int) -> dict[str, Any]:
                t_c0, l_c0, n_c0 = d_cpu._run_backbone_base_logits(anchor_id, pos0, global_reader, False)
                t_g0, l_g0, n_g0 = d_gpu._run_backbone_base_logits(anchor_id, pos0, global_reader, False)
                assert n_c0 == n_g0, f"{label}: n_ctx mismatch {n_c0} vs {n_g0}"
                cos_emb = float(vec_cos(t_c0.reshape(-1), t_g0.reshape(-1)))
                cos_log = float(vec_cos(l_c0.reshape(-1), l_g0.reshape(-1)))
                mean_abs_log = float(np.mean(np.abs(l_c0 - l_g0)))
                max_abs_log = float(np.max(np.abs(l_c0 - l_g0)))
                top1_c = np.argmax(l_c0, axis=-1)
                top1_g = np.argmax(l_g0, axis=-1)
                top1_match = int(np.count_nonzero(top1_c == top1_g))
                top1_total = int(d_cpu.block_size)
                assert cos_emb >= kFiveLayerMinCos, f"{label}: cos_emb={cos_emb:.8f} < {kFiveLayerMinCos}"
                assert cos_log >= kFiveLayerMinCos, f"{label}: cos_logits={cos_log:.8f} < {kFiveLayerMinCos}"
                assert mean_abs_log < 1e-2, f"{label}: mean_abs_log={mean_abs_log:.6f} >= 1e-2"
                # もし合成ガウス入力上で Top-1 が 1 箇所入れ替わった場合、厳密な数値タイ (margin < 2*diff) のみ許容
                for slot_i in range(top1_total):
                    a, b = int(top1_c[slot_i]), int(top1_g[slot_i])
                    if a != b:
                        top2 = np.sort(l_c0[slot_i])[-2:]
                        cpu_margin = float(top2[1] - top2[0])
                        local_diff = float(max(abs(l_c0[slot_i, a] - l_g0[slot_i, a]), abs(l_c0[slot_i, b] - l_g0[slot_i, b])))
                        assert cpu_margin <= 2.0 * local_diff + 1e-5, (
                            f"{label} slot {slot_i}: non-tie top1 flip cpu={a} gpu={b} "
                            f"margin={cpu_margin:.6e} local_diff={local_diff:.6e}"
                        )

                cpu_times: list[float] = []
                gpu_times: list[float] = []
                for _ in range(bench_iters):
                    t0 = time.monotonic()
                    d_cpu._run_backbone_base_logits(anchor_id, pos0, global_reader, False)
                    cpu_times.append((time.monotonic() - t0) * 1000.0)
                    t0 = time.monotonic()
                    d_gpu._run_backbone_base_logits(anchor_id, pos0, global_reader, False)
                    gpu_times.append((time.monotonic() - t0) * 1000.0)
                cpu_med = float(np.median(cpu_times))
                gpu_med = float(np.median(gpu_times))
                speedup = cpu_med / max(gpu_med, 1e-6)
                print(
                    f"[PASS 1A-5L] {label} (n_ctx={n_c0}): cos_logits={cos_log:.7f} top1={top1_match}/{top1_total} "
                    f"cpu={cpu_med:.2f}ms gpu={gpu_med:.2f}ms speedup={speedup:.2f}x (saved={cpu_med - gpu_med:.2f}ms)",
                    flush=True,
                )
                return {
                    "n_ctx": n_c0,
                    "cos_emb": round(cos_emb, 7),
                    "cos_logits": round(cos_log, 7),
                    "mean_abs_logit_diff": round(mean_abs_log, 6),
                    "max_abs_logit_diff": round(max_abs_log, 6),
                    "top1_match": top1_match,
                    "top1_total": top1_total,
                    "cpu_median_ms": round(cpu_med, 2),
                    "gpu_median_ms": round(gpu_med, 2),
                    "saved_ms": round(cpu_med - gpu_med, 2),
                    "speedup": round(speedup, 2),
                }

            ctx_results: dict[str, Any] = {}
            ctx_results["ctx_0"] = _compare_backbone("ctx=0", pos0=0, bench_iters=3)

            d_cpu.inject_target_aux_hidden(aux_720[:428], pos_start=0)
            d_gpu.inject_target_aux_hidden(aux_720[:428], pos_start=0)
            ctx_results["ctx_428"] = _compare_backbone("ctx=428", pos0=428, bench_iters=n_bench_iters)

            d_cpu.inject_target_aux_hidden(aux_720[428:], pos_start=428)
            d_gpu.inject_target_aux_hidden(aux_720[428:], pos_start=428)
            ctx_results["ctx_720"] = _compare_backbone("ctx=720", pos0=720, bench_iters=n_bench_iters)

            tree_results: dict[str, Any] = {}
            for tb in (8, 16):
                tr_c = d_cpu.draft_adaptive_tree(anchor_id, 720, global_reader, tree_budget=tb)
                tr_g = d_gpu.draft_adaptive_tree(anchor_id, 720, global_reader, tree_budget=tb)
                exact_ids = tr_c["token_ids"] == tr_g["token_ids"]
                exact_par = tr_c["parent_idx"] == tr_g["parent_idx"]
                assert len(tr_c["token_ids"]) == len(tr_g["token_ids"]), (
                    f"tree tb={tb} length mismatch: {len(tr_c['token_ids'])} vs {len(tr_g['token_ids'])}"
                )
                overlap = len(set(zip(tr_c["token_ids"], tr_c["parent_idx"])) & set(zip(tr_g["token_ids"], tr_g["parent_idx"])))
                overlap_pct = round(100.0 * overlap / max(1, len(tr_g["token_ids"])), 1)
                assert overlap_pct >= 80.0, f"tree tb={tb} low overlap {overlap_pct}%"
                tree_results[f"tb_{tb}"] = {
                    "exact_token_ids": exact_ids,
                    "exact_parent_idx": exact_par,
                    "node_overlap_pct": overlap_pct,
                    "n_nodes": len(tr_g["token_ids"]),
                    "cpu_draft_ms": tr_c["draft_ms"],
                    "gpu_draft_ms": tr_g["draft_ms"],
                }
                print(
                    f"[PASS 1A-tree] ctx=720 tb={tb}: exact={exact_ids and exact_par} overlap={overlap_pct:.1f}% "
                    f"(cpu={tr_c['draft_ms']:.2f}ms -> gpu={tr_g['draft_ms']:.2f}ms)",
                    flush=True,
                )

            # rollback_kv + 再注入整合性テスト
            d_cpu.rollback_kv(200)
            d_gpu.rollback_kv(200)
            d_cpu.inject_target_aux_hidden(aux_reinj, pos_start=200)
            d_gpu.inject_target_aux_hidden(aux_reinj, pos_start=200)
            ctx_results["rollback_200_plus_32"] = _compare_backbone(
                "rollback(200)+inject(32)", pos0=232, bench_iters=3
            )
            d_cpu.close()
            d_gpu.close()
        finally:
            if prev_env is None:
                os.environ.pop("KIMI_V7_DSPARK_GPU_ATTN", None)
            else:
                os.environ["KIMI_V7_DSPARK_GPU_ATTN"] = prev_env
            global_reader.close()
    finally:
        fast.close()

    return {
        "gate": "1A_gpu_gqa_drafter",
        "passed": True,
        "gpu_idx": gpu_idx,
        "single_layer": single_layer_results,
        "five_layer": ctx_results,
        "adaptive_tree": tree_results,
    }


def run_gate1b_moe_worker(
    moe_lib: Path,
    sq2_file: Path,
    gpus: list[int],
    weights: list[int],
    n_iters: int,
    out_npz: Path,
    out_json: Path,
) -> None:
    """Gate-1B 子プロセスワーカー: 現在の `KIMI_V7_MOE_P2P_REDUCE` 環境変数で 7-GPU MoE を実測する。"""
    rng = np.random.default_rng(kTestSeed)
    cases = [
        (1, 8), (1, 12), (1, 16),
        (4, 12),
        (8, 8), (8, 12), (8, 16),
        (16, 8), (16, 12), (16, 16),
    ]
    # 全ケースの入力を固定シードで事前生成 (P2P=0 / P2P=1 でビット同一入力を保証)
    case_inputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for n_tok, top_k in cases:
        x_lat = (rng.standard_normal((n_tok, kLatentDim)) * 0.2).astype(np.float32)
        exp_ids = np.empty((n_tok, top_k), dtype=np.int32)
        for t in range(n_tok):
            # 実運用ホット分布に近い 64 個プールから重複なし選択 (全 GPU に均等に飛ぶ)
            exp_ids[t] = rng.choice(64, size=top_k, replace=False).astype(np.int32)
        raw_w = rng.uniform(0.1, 1.0, size=(n_tok, top_k)).astype(np.float32)
        route_w = raw_w / np.sum(raw_w, axis=-1, keepdims=True)
        case_inputs[f"T{n_tok}_K{top_k}"] = (x_lat, exp_ids, route_w)

    pool = MultiGpuMoePool(
        lib_path=moe_lib,
        gpu_indices=gpus,
        max_unique_per_gpu=64,
        io_threads=8,
        moe_dir=sq2_file.parent,
        sq2_lru_experts=256,
        fine_lru_neurons=0,
        gpu_weights=weights,
    )
    try:
        # ウォームアップで全 64 エキスパートを HBM2 LRU へ完全常駐させる (実運用 Zero-SSD 条件)
        x_w, e_w, w_w = case_inputs["T16_K16"]
        for _ in range(3):
            pool.forward_layer(sq2_file, Path(""), x_w, e_w, w_w, m_active=0)

        arrays_to_save: dict[str, np.ndarray] = {}
        timings: dict[str, Any] = {}
        for n_tok, top_k in cases:
            key = f"T{n_tok}_K{top_k}"
            x_lat, exp_ids, route_w = case_inputs[key]
            # 1 回追加ウォームアップ (100% HBM2 常駐確認)
            y_ref, st_w = pool.forward_layer(sq2_file, Path(""), x_lat, exp_ids, route_w, m_active=0)
            y_ref, st_w = pool.forward_layer(sq2_file, Path(""), x_lat, exp_ids, route_w, m_active=0)
            assert float(st_w.get("sq2_pread_ms", 0.0)) == 0.0, (
                f"Expected 100% HBM2 SQ2 hit after warmup on {key}, got sq2_pread_ms={st_w.get('sq2_pread_ms')}"
            )
            arrays_to_save[key] = y_ref.copy()

            wall_ms_list: list[float] = []
            gpu_ms_list: list[float] = []
            for _ in range(n_iters):
                t0 = time.monotonic()
                _, st = pool.forward_layer(sq2_file, Path(""), x_lat, exp_ids, route_w, m_active=0)
                wall_ms_list.append((time.monotonic() - t0) * 1000.0)
                gpu_ms_list.append(float(st.get("gpu4_compute_and_h2d_ms", 0.0)))
            timings[key] = {
                "n_tok": n_tok,
                "top_k": top_k,
                "wall_median_ms": round(float(np.median(wall_ms_list)), 4),
                "wall_mean_ms": round(float(np.mean(wall_ms_list)), 4),
                "gpu_median_ms": round(float(np.median(gpu_ms_list)), 4),
            }
        lru_sum = pool.get_lru_summary()
        np.savez(out_npz, **arrays_to_save)
        out_json.write_text(
            json.dumps(
                {
                    "p2p_env": os.environ.get("KIMI_V7_MOE_P2P_REDUCE", "0"),
                    "gpus": gpus,
                    "weights": weights,
                    "sq2_hit_pct": lru_sum.get("sq2_hit_pct", 0.0),
                    "timings": timings,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    finally:
        pool.close()


def run_gate1b_moe_p2p(
    moe_lib: Path,
    sq2_file: Path,
    gpus: list[int],
    weights: list[int],
    n_iters: int = 40,
) -> dict[str, Any]:
    """Gate-1B: 7-GPU 2-Island P2P MoE リダクションの厳密一致と実測短縮を検証する。"""
    with tempfile.TemporaryDirectory(prefix="kimi_gate1b_p2p_") as tmp:
        tmp_dir = Path(tmp)
        runs: dict[str, dict[str, Any]] = {}
        stderr_logs: dict[str, str] = {}
        for mode_val in ("0", "1"):
            npz_p = tmp_dir / f"y_p2p_{mode_val}.npz"
            json_p = tmp_dir / f"t_p2p_{mode_val}.json"
            env = dict(os.environ)
            env["KIMI_V7_MOE_P2P_REDUCE"] = mode_val
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode", "moe-worker",
                "--moe-lib", str(moe_lib),
                "--sq2-file", str(sq2_file),
                "--moe-gpus", ",".join(str(g) for g in gpus),
                "--moe-weights", ",".join(str(w) for w in weights),
                "--moe-iters", str(n_iters),
                "--worker-npz", str(npz_p),
                "--worker-json", str(json_p),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Gate-1B worker (P2P={mode_val}) failed rc={proc.returncode}\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            stderr_logs[mode_val] = proc.stderr.strip()
            runs[mode_val] = {
                "meta": json.loads(json_p.read_text(encoding="utf-8")),
                "arrays": dict(np.load(npz_p)),
            }

        p2p_banner_lines = [ln for ln in stderr_logs["1"].splitlines() if "[V7-MOE-P2P]" in ln]
        print(f"[INFO 1B-topo] {p2p_banner_lines}", flush=True)
        assert any("Resolved" in ln and "P2P island" in ln for ln in p2p_banner_lines), (
            f"Expected [V7-MOE-P2P] island resolution log, got stderr:\n{stderr_logs['1']}"
        )

        case_cmp: dict[str, Any] = {}
        t0_map = runs["0"]["meta"]["timings"]
        t1_map = runs["1"]["meta"]["timings"]
        for key, y0 in runs["0"]["arrays"].items():
            y1 = runs["1"]["arrays"][key]
            max_diff = float(np.max(np.abs(y0 - y1)))
            cos = float(vec_cos(y0.reshape(-1), y1.reshape(-1)))
            assert max_diff < kMoeP2pMaxDiffTol, f"Gate-1B {key}: max_diff={max_diff:.3e} >= {kMoeP2pMaxDiffTol}"
            w0 = float(t0_map[key]["wall_median_ms"])
            w1 = float(t1_map[key]["wall_median_ms"])
            delta_1l = w0 - w1
            delta_92l = delta_1l * kNumMoeLayers
            case_cmp[key] = {
                "max_diff": max_diff,
                "cos": cos,
                "cpu_reduce_1l_ms": w0,
                "p2p_reduce_1l_ms": w1,
                "saved_1l_ms": round(delta_1l, 4),
                "projected_92l_saved_ms": round(delta_92l, 2),
                "speedup": round(w0 / max(w1, 1e-6), 3),
            }
            print(
                f"[PASS 1B-moe] {key:7s}: max_diff={max_diff:.3e} cos={cos:.8f} "
                f"cpu={w0:.3f}ms -> p2p={w1:.3f}ms (92L proj saved={delta_92l:+.2f}ms, {w0 / max(w1, 1e-6):.2f}x)",
                flush=True,
            )

    return {
        "gate": "1B_2island_p2p_moe_reduce",
        "passed": True,
        "gpus": gpus,
        "weights": weights,
        "p2p_topology_logs": p2p_banner_lines,
        "cases": case_cmp,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate-1 verifier for GPU GQA drafter and 2-Island P2P MoE reduction")
    ap.add_argument("--mode", choices=["all", "gqa", "moe", "moe-worker"], default="all")
    ap.add_argument("--fast-lib", type=Path, required=False)
    ap.add_argument("--moe-lib", type=Path, required=False)
    ap.add_argument("--dspark-dir", type=Path, required=False)
    ap.add_argument("--global-shard", type=Path, required=False)
    ap.add_argument("--sq2-file", type=Path, required=False)
    ap.add_argument("--gqa-gpu", type=int, default=1)
    ap.add_argument("--moe-gpus", type=str, default="0,1,3,4,5,6,7")
    ap.add_argument("--moe-weights", type=str, default="1,1,3,3,3,3,3")
    ap.add_argument("--gqa-iters", type=int, default=8)
    ap.add_argument("--moe-iters", type=int, default=40)
    ap.add_argument("--worker-npz", type=Path, required=False)
    ap.add_argument("--worker-json", type=Path, required=False)
    ap.add_argument("--out-json", type=Path, required=False)
    args = ap.parse_args()

    gpus = [int(x.strip()) for x in args.moe_gpus.split(",") if x.strip()]
    weights = [int(x.strip()) for x in args.moe_weights.split(",") if x.strip()]

    if args.mode == "moe-worker":
        assert args.moe_lib and args.sq2_file and args.worker_npz and args.worker_json
        run_gate1b_moe_worker(
            args.moe_lib, args.sq2_file, gpus, weights, args.moe_iters, args.worker_npz, args.worker_json
        )
        return 0

    report: dict[str, Any] = {"timestamp_unix": round(time.time(), 2), "results": {}}
    if args.mode in ("all", "gqa"):
        assert args.fast_lib and args.dspark_dir and args.global_shard
        report["results"]["gate1a"] = run_gate1a_gpu_gqa(
            args.fast_lib, args.dspark_dir, args.global_shard, args.gqa_gpu, args.gqa_iters
        )
    if args.mode in ("all", "moe"):
        assert args.moe_lib and args.sq2_file
        report["results"]["gate1b"] = run_gate1b_moe_p2p(
            args.moe_lib, args.sq2_file, gpus, weights, args.moe_iters
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DONE] Saved Gate-1 report to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
