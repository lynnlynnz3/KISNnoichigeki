#!/usr/bin/env python3
"""Kimi-K3.1-Pro (2.78T) Coarse-Resolution FFN Probe (RTX 3090 CUDA).

責務 (Responsibility):
  - 実モデルの Kimi-K3.1-Pro `blk.1`（実 token_embd + ffn_norm + 実 router top-16 experts、
    3072x3584）に対し、旧手法の SVD rank=128（失敗した Negative Ablation）と、
    新しい「解像度を下げる（Coarse-Resolution）FFN」アプローチを同一条件で実測比較する:
      1. Bit-Resolution Screening: 1-bit / 2-bit 量子化 W_gate (および W_up) で全 3072
         ニューロンを粗く選別し、上位 M 本だけ高精度ロードするプログレッシブ方式。
      2. Spatial-Resolution Mipmap (Super-Neuron Clustering): 方向が似たニューロン同士を
         G=8/16/32 本ずつ球面 k-means で並べ替え・束ねて代表ベクトル（サムネイル）を作り、
         ブロック単位で上位 M/G 塊だけロードするミップマップ方式（並べ替え無しとの比較含む）。
      3. Direct Low-Resolution FFN (中間層向け): 詳細ロード 0 回で 1-bit / 2-bit 重みだけで
         FFN 出力を直接近似したときのコサイン類似度・相対 L2 誤差を測定。

ここでは扱わないこと (Out of Scope):
  - 92 層全体のパック生成や llama.cpp 実行器への組み込み（まず blk.1 実重みで数学的成立性を検証）。
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# ------------------------------------------------------------------ 名前付き定数（単位付き）
EXPORT_DIR = Path("/tmp/kimi_real_x_probe")
OUT_JSON = Path("/tmp/kimi_real_x_probe/coarse_resolution_results.json")
N_TOKENS = 32
N_EXPERTS = 16
HIDDEN_DIM = 3584
FFN_DIM = 3072
M_LIST_NEURONS = [512, 682, 1024, 1365]  # 16.7%, 22.2% (R828 match), 33.3%, 44.4%
KMEANS_ITERS = 25
GROUP_SIZE_BITS = 64  # per-64-element scale for 1-bit / 2-bit coarse screening

# Kimi-K3.1-Pro global scale (92 MoE layers x 896 experts) for storage budget projection
KIMI_TOTAL_EXPERTS_ALL_LAYERS = 92 * 896


def quantize_1bit_rowwise(w: torch.Tensor, group_size: int = GROUP_SIZE_BITS) -> torch.Tensor:
    """1-bit sign + per-group abs-mean scale (XNOR-Net / BitNet style coarse matrix)."""
    # w: [FFN_DIM, HIDDEN_DIM]
    orig_shape = w.shape
    wg = w.reshape(-1, group_size)
    scale = wg.abs().mean(dim=-1, keepdim=True)
    signs = torch.where(wg >= 0, 1.0, -1.0)
    return (signs * scale).reshape(orig_shape)


def quantize_2bit_groupwise(w: torch.Tensor, group_size: int = GROUP_SIZE_BITS) -> torch.Tensor:
    """Symmetric 2-bit (4 levels: -1.5, -0.5, +0.5, +1.5) per-group coarse quantization."""
    orig_shape = w.shape
    wg = w.reshape(-1, group_size)
    rms = torch.sqrt(torch.mean(wg * wg, dim=-1, keepdim=True) + 1e-12)
    # Optimal Lloyd-Max step for Gaussian 2-bit is ~0.9957 * sigma
    step = 0.9957 * rms
    q = torch.clamp(torch.floor(wg / step + 2.0), 0.0, 3.0) - 1.5
    return (q * step).reshape(orig_shape)


def spherical_kmeans_balanced_groups(
    w_norm: torch.Tensor,
    group_size: int,
    iters: int = KMEANS_ITERS,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster FFN_DIM rows into K = FFN_DIM // group_size blocks via cosine k-means + greedy packing.

    Returns:
      centroids: [K, D] mean vector of each super-neuron cluster
      block_indices: [K, group_size] exact disjoint partition of 0..FFN_DIM-1
    """
    n_rows, dim = w_norm.shape
    assert n_rows % group_size == 0
    k_blocks = n_rows // group_size
    gen = torch.Generator(device=w_norm.device).manual_seed(seed)
    init_idx = torch.randperm(n_rows, generator=gen, device=w_norm.device)[:k_blocks]
    centers = F.normalize(w_norm[init_idx].clone(), dim=-1)

    for _ in range(iters):
        sim = w_norm @ centers.T  # [n_rows, K]
        assign = sim.argmax(dim=-1)
        new_centers = torch.zeros_like(centers)
        new_centers.index_add_(0, assign, w_norm)
        norms = new_centers.norm(dim=-1, keepdim=True)
        empty = norms.squeeze(-1) < 1e-6
        if empty.any():
            reseed = torch.randperm(n_rows, generator=gen, device=w_norm.device)[: int(empty.sum().item())]
            new_centers[empty] = w_norm[reseed]
            norms = new_centers.norm(dim=-1, keepdim=True)
        centers = new_centers / norms.clamp_min(1e-8)

    # Order rows by (cluster_id, similarity to cluster center) then slice into equal-sized DMA blocks
    sim_final = w_norm @ centers.T
    best_sim, best_cid = sim_final.max(dim=-1)
    sort_key = best_cid.to(torch.float64) * 10.0 - best_sim.to(torch.float64)
    order = torch.argsort(sort_key)
    block_indices = order.reshape(k_blocks, group_size)
    return centers, block_indices


def eval_selection_metrics(
    pred_scores_all: torch.Tensor,  # [N_TOK, N_EXP, FFN_DIM]
    exact_act_all: torch.Tensor,    # [N_TOK, N_EXP, FFN_DIM]
    down: torch.Tensor,             # [N_EXP, HIDDEN_DIM, FFN_DIM]
    y_exact_all: torch.Tensor,      # [N_TOK, HIDDEN_DIM]
    m_list: list[int],
) -> dict[int, dict[str, float]]:
    """Measure mean recall, captured activation energy%, output cosine, and rel L2 across all tokens."""
    n_tok = exact_act_all.shape[0]
    tot_act_sq = (exact_act_all.double() ** 2).sum(dim=(1, 2))  # [N_TOK]
    y_exact_d = y_exact_all.double()
    y_norm = torch.linalg.norm(y_exact_d, dim=-1).clamp_min(1e-12)

    out: dict[int, dict[str, float]] = {}
    for m_e in m_list:
        true_top = torch.topk(exact_act_all.abs(), k=m_e, dim=-1).indices  # [N_TOK, N_EXP, m_e]
        pred_top = torch.topk(pred_scores_all.abs(), k=m_e, dim=-1).indices

        # Fast exact set-intersection recall via binary masks
        true_mask = torch.zeros_like(exact_act_all, dtype=torch.bool).scatter_(-1, true_top, True)
        pred_mask = torch.zeros_like(exact_act_all, dtype=torch.bool).scatter_(-1, pred_top, True)
        recall = (true_mask & pred_mask).sum(dim=-1).float().mean().item() / float(m_e)

        a_sel = torch.where(pred_mask, exact_act_all, torch.zeros_like(exact_act_all))
        cap_sq = (a_sel.double() ** 2).sum(dim=(1, 2))
        act_e_pct = float((100.0 * cap_sq / tot_act_sq.clamp_min(1e-12)).mean().item())

        # Reconstruct FFN output y_pred: sum_e down[e] @ a_sel[t, e]
        y_pred = torch.einsum("ehf,tef->th", down.double(), a_sel.double())
        cos = float(
            (
                (y_exact_d * y_pred).sum(dim=-1)
                / (y_norm * torch.linalg.norm(y_pred, dim=-1).clamp_min(1e-12))
            )
            .mean()
            .item()
        )
        rel_l2 = float((torch.linalg.norm(y_exact_d - y_pred, dim=-1) / y_norm).mean().item())
        out[m_e] = {
            "recall": round(recall, 4),
            "act_e_pct": round(act_e_pct, 2),
            "y_cos": round(cos, 4),
            "y_rel_l2": round(rel_l2, 4),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Kimi-K3.1-Pro (2.78T) Coarse-Resolution FFN Probe on {device} ===", flush=True)

    xs = torch.from_numpy(np.fromfile(EXPORT_DIR / "real_xs.f32", dtype=np.float32).reshape(N_TOKENS, HIDDEN_DIM)).to(device)
    gate = torch.from_numpy(np.fromfile(EXPORT_DIR / "blk1_top16_gate.f32", dtype=np.float32).reshape(N_EXPERTS, FFN_DIM, HIDDEN_DIM)).to(device)
    up = torch.from_numpy(np.fromfile(EXPORT_DIR / "blk1_top16_up.f32", dtype=np.float32).reshape(N_EXPERTS, FFN_DIM, HIDDEN_DIM)).to(device)
    down = torch.from_numpy(np.fromfile(EXPORT_DIR / "blk1_top16_down.f32", dtype=np.float32).reshape(N_EXPERTS, HIDDEN_DIM, FFN_DIM)).to(device)

    # Exact reference across all 32 real tokens
    g_exact = torch.einsum("efh,th->tef", gate, xs)
    u_exact = torch.einsum("efh,th->tef", up, xs)
    exact_act = F.silu(g_exact) * u_exact
    y_exact = torch.einsum("ehf,tef->th", down.double(), exact_act.double()).float()

    report: dict[str, Any] = {"device": str(device), "n_tokens": N_TOKENS, "n_experts": N_EXPERTS, "methods": {}}

    def record(name: str, desc: str, sketch_gb_92x896: float, scores: torch.Tensor) -> None:
        res = eval_selection_metrics(scores, exact_act, down, y_exact, M_LIST_NEURONS)
        report["methods"][name] = {"desc": desc, "sketch_gb_all_layers": round(sketch_gb_92x896, 2), "metrics": res}
        m682 = res[682]
        m1024 = res[1024]
        print(
            f"[{name:<26}] sketch={sketch_gb_92x896:5.1f}GB | "
            f"M=22.2%(682): rec={m682['recall']:.3f} E={m682['act_e_pct']:5.1f}% cos={m682['y_cos']:.4f} L2={m682['y_rel_l2']:.4f} | "
            f"M=33.3%(1024): rec={m1024['recall']:.3f} cos={m1024['y_cos']:.4f}",
            flush=True,
        )

    # 0. Oracle
    record("0_oracle_exact", "Exact SwiGLU oracle top-M", 0.0, exact_act)

    # 1. Exact W_gate only (upper bound of any gate-only screening without reading W_up!)
    record("1_exact_gate_only", "Exact full-precision SiLU(W_gate*x) only", 0.0, F.silu(g_exact))

    # 2. Old Negative Baseline: SVD rank=128
    g_svd_scores = torch.zeros_like(exact_act)
    for e in range(N_EXPERTS):
        ug, sg, vhg = torch.linalg.svd(gate[e], full_matrices=False)
        uu, su, vhu = torch.linalg.svd(up[e], full_matrices=False)
        gh = (xs @ vhg[:128].T) @ (ug[:, :128] * sg[:128]).T
        uh = (xs @ vhu[:128].T) @ (uu[:, :128] * su[:128]).T
        g_svd_scores[:, e, :] = F.silu(gh) * uh
    # Q4 rank-128 for gate+up across 92*896 experts: ~60.3 GB
    record("2_old_svd_rank128", "Old SVD rank=128 (gate+up)", 60.3, g_svd_scores)

    # 3A. Bit-Resolution: 1-bit W_gate only (1 bit/wt + fp16 scale/64 = 1.25 bit/wt -> 141.9 GB all layers, or 1/3.2 of FP4)
    g1_all = torch.stack([quantize_1bit_rowwise(gate[e], GROUP_SIZE_BITS) for e in range(N_EXPERTS)], dim=0)
    u1_all = torch.stack([quantize_1bit_rowwise(up[e], GROUP_SIZE_BITS) for e in range(N_EXPERTS)], dim=0)
    g1_x = torch.einsum("efh,th->tef", g1_all, xs)
    u1_x = torch.einsum("efh,th->tef", u1_all, xs)
    gb_1bit_1mat = KIMI_TOTAL_EXPERTS_ALL_LAYERS * FFN_DIM * HIDDEN_DIM * (1.25 / 8.0) / 1e9
    record("3a_bitres_1bit_gate", "1-bit sign(W_gate) + grp64 scale", gb_1bit_1mat, F.silu(g1_x))
    record("3b_bitres_1bit_gate_up", "1-bit W_gate + 1-bit W_up SwiGLU", 2.0 * gb_1bit_1mat, F.silu(g1_x) * u1_x)

    # 3C. Bit-Resolution: 2-bit W_gate + 2-bit W_up
    g2_all = torch.stack([quantize_2bit_groupwise(gate[e], GROUP_SIZE_BITS) for e in range(N_EXPERTS)], dim=0)
    u2_all = torch.stack([quantize_2bit_groupwise(up[e], GROUP_SIZE_BITS) for e in range(N_EXPERTS)], dim=0)
    g2_x = torch.einsum("efh,th->tef", g2_all, xs)
    u2_x = torch.einsum("efh,th->tef", u2_all, xs)
    gb_2bit_1mat = KIMI_TOTAL_EXPERTS_ALL_LAYERS * FFN_DIM * HIDDEN_DIM * (2.25 / 8.0) / 1e9
    record("3c_bitres_2bit_gate", "2-bit W_gate + grp64 scale", gb_2bit_1mat, F.silu(g2_x))
    record("3d_bitres_2bit_gate_up", "2-bit W_gate + 2-bit W_up SwiGLU", 2.0 * gb_2bit_1mat, F.silu(g2_x) * u2_x)

    # 4A. Spatial-Resolution Mipmap (Naive unpermuted vs Clustered Super-Neurons, G=16 & G=32!)
    for g_sz in (8, 16, 32):
        k_blk = FFN_DIM // g_sz
        # Storage for Q4 centroids (gate only, or gate+up) across 92*896 experts
        gb_mip_q4_1mat = KIMI_TOTAL_EXPERTS_ALL_LAYERS * k_blk * HIDDEN_DIM * (4.5 / 8.0) / 1e9

        # Naive unpermuted adjacent pooling
        g_naive = gate.reshape(N_EXPERTS, k_blk, g_sz, HIDDEN_DIM).mean(dim=2)
        sc_naive = F.silu(torch.einsum("ekh,th->tek", g_naive, xs)).repeat_interleave(g_sz, dim=-1)
        record(f"4_naive_pool_G{g_sz}", f"Unpermuted adjacent pool G={g_sz}", gb_mip_q4_1mat, sc_naive)

        # Clustered Super-Neuron Mipmap (cosine k-means on W_gate rows -> real block centroids)
        sc_clus_gate = torch.zeros_like(exact_act)
        sc_clus_pos_neg = torch.zeros_like(exact_act)
        mean_intra_cos = []
        for e in range(N_EXPERTS):
            wn = F.normalize(gate[e], dim=-1)
            _, blk_idx = spherical_kmeans_balanced_groups(wn, g_sz)  # [k_blk, g_sz]
            # Real centroid = mean of gate[e] rows in each block
            blk_rows = gate[e][blk_idx]  # [k_blk, g_sz, H]
            cent = blk_rows.mean(dim=1)  # [k_blk, H]
            cent_n = F.normalize(cent, dim=-1)
            intra_c = (F.normalize(blk_rows, dim=-1) * cent_n.unsqueeze(1)).sum(dim=-1).mean().item()
            mean_intra_cos.append(intra_c)

            # Broadcast block score to all g_sz neurons in that contiguous DMA block
            blk_g = xs @ cent.T  # [N_TOK, k_blk]
            blk_sc = F.silu(blk_g)  # [N_TOK, k_blk]
            flat_idx = blk_idx.reshape(-1)
            sc_clus_gate[:, e, flat_idx] = blk_sc.repeat_interleave(g_sz, dim=-1)

            # Also test abs(blk_g) (catches negative-correlated neurons inside block)
            sc_clus_pos_neg[:, e, flat_idx] = blk_g.abs().repeat_interleave(g_sz, dim=-1)

        print(f"   -> G={g_sz} clustered intra-block mean cosine = {np.mean(mean_intra_cos):.4f}", flush=True)
        record(
            f"4_mipmap_clus_G{g_sz}_silu",
            f"Clustered Super-Neuron G={g_sz} (Q4 centroids)",
            gb_mip_q4_1mat,
            sc_clus_gate,
        )

    # 5. Direct Low-Resolution FFN (ZERO high-res reload! For middle layers!)
    print("\n=== Direct Low-Resolution FFN Output Fidelity (ZERO High-Res Reload, Middle-Layer Mode) ===", flush=True)
    d1_all = torch.stack([quantize_1bit_rowwise(down[e], GROUP_SIZE_BITS) for e in range(N_EXPERTS)], dim=0)
    d2_all = torch.stack([quantize_2bit_groupwise(down[e], GROUP_SIZE_BITS) for e in range(N_EXPERTS)], dim=0)
    y_1bit = torch.einsum("ehf,tef->th", d1_all.double(), (F.silu(g1_x) * u1_x).double())
    y_2bit = torch.einsum("ehf,tef->th", d2_all.double(), (F.silu(g2_x) * u2_x).double())
    y_ex_d = y_exact.double()
    yn = torch.linalg.norm(y_ex_d, dim=-1).clamp_min(1e-12)
    direct_res = {}
    for label, yp in [("direct_1bit_all3", y_1bit), ("direct_2bit_all3", y_2bit)]:
        cos = float(((y_ex_d * yp).sum(dim=-1) / (yn * torch.linalg.norm(yp, dim=-1).clamp_min(1e-12))).mean().item())
        l2 = float((torch.linalg.norm(y_ex_d - yp, dim=-1) / yn).mean().item())
        direct_res[label] = {"y_cos": round(cos, 4), "y_rel_l2": round(l2, 4)}
        print(f"  {label:<20}: y_cos={cos:.4f}  y_rel_l2={l2:.4f}", flush=True)
    report["direct_lowres_ffn"] = direct_res
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
