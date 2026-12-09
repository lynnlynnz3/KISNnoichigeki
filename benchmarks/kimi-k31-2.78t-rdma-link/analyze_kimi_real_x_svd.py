"""Apples-to-apples DeepSeek R828 comparison on REAL Kimi-K3.1-Pro token_embd + ffn_norm + router top-16 experts."""

from __future__ import annotations

import numpy as np
from pathlib import Path

EXPORT_DIR = Path("/tmp/kimi_real_x_probe")
N_TOK = 32
N_EXP = 16
H_DIM = 3584
FFN_DIM = 3072


def silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def main() -> None:
    xs = np.fromfile(EXPORT_DIR / "real_xs.f32", dtype=np.float32).reshape(N_TOK, H_DIM)
    gate = np.fromfile(EXPORT_DIR / "blk1_top16_gate.f32", dtype=np.float32).reshape(N_EXP, FFN_DIM, H_DIM)
    up = np.fromfile(EXPORT_DIR / "blk1_top16_up.f32", dtype=np.float32).reshape(N_EXP, FFN_DIM, H_DIM)
    down = np.fromfile(EXPORT_DIR / "blk1_top16_down.f32", dtype=np.float32).reshape(N_EXP, H_DIM, FFN_DIM)

    # Check effective dimensionality (singular spectrum) of REAL Kimi token hidden states vs white noise!
    _, s_x, _ = np.linalg.svd(xs, full_matrices=False)
    tot_x = float(np.sum(s_x ** 2))
    print("=== Real Kimi-K3.1-Pro blk.1 RMSNorm(token_embd) subspace spectrum (32 tokens) ===", flush=True)
    for k in [1, 4, 8, 16]:
        print(f"  top-{k:2d} token directions hold {100.0 * float(np.sum(s_x[:k] ** 2)) / tot_x:5.1f}% energy", flush=True)

    # Check exact singular-value spectrum of blk.1 real routed expert 0
    _, s_g0, _ = np.linalg.svd(gate[0], full_matrices=False)
    _, s_u0, _ = np.linalg.svd(up[0], full_matrices=False)
    print("\n=== Exact SVD spectrum on blk.1 real routed expert 0 ===", flush=True)
    for r in [32, 64, 128, 256]:
        eg = 100.0 * float(np.sum(s_g0[:r] ** 2)) / float(np.sum(s_g0 ** 2))
        eu = 100.0 * float(np.sum(s_u0[:r] ** 2)) / float(np.sum(s_u0 ** 2))
        print(f"  rank={r:3d}: gate_sv_E={eg:5.2f}%  up_sv_E={eu:5.2f}%", flush=True)

    # Compute randomized SVD (rank=128) for all 16 real router-selected experts
    rng = np.random.default_rng(42)
    max_r = 128

    def rsvd(mat: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        omega = rng.standard_normal((mat.shape[1], k + 16), dtype=np.float32)
        y = mat @ omega
        for _ in range(3):
            q, _ = np.linalg.qr(y)
            z = mat.T @ q
            q2, _ = np.linalg.qr(z)
            y = mat @ q2
        q, _ = np.linalg.qr(y)
        b = q.T @ mat
        ub, s, vt = np.linalg.svd(b, full_matrices=False)
        return ((q @ ub[:, :k]) * s[:k]).astype(np.float32), vt[:k].astype(np.float32)

    g_u, g_vt, u_u, u_vt = [], [], [], []
    for e in range(N_EXP):
        gu, gv = rsvd(gate[e], max_r)
        uu, uv = rsvd(up[e], max_r)
        g_u.append(gu)
        g_vt.append(gv)
        u_u.append(uu)
        u_vt.append(uv)

    # Evaluate on x0 (the EXACT real token routed to these top-16 experts!)
    x0 = xs[0]
    exact_act = np.zeros((N_EXP, FFN_DIM), dtype=np.float32)
    y_exact = np.zeros(H_DIM, dtype=np.float64)
    for e in range(N_EXP):
        a = silu(gate[e] @ x0) * (up[e] @ x0)
        exact_act[e] = a
        y_exact += down[e].astype(np.float64) @ a.astype(np.float64)
    y_norm = float(np.linalg.norm(y_exact))

    # DeepSeek R828 evaluated PER-EXPERT M_per_exp (DeepSeek: M=512/2304 = 22.2%, M=1024/2304 = 44.4%).
    # For Kimi (N_FF=3072): 256 (8.3%), 512 (16.7%), 682 (22.2% = exact R828 match!), 1024 (33.3%), 1365 (44.4%).
    m_per_exp_list = [256, 512, 682, 1024, 1365]

    print("\n=== ORACLE (True Top-M per expert) on REAL x0 + REAL router top-16 ===", flush=True)
    for m_e in m_per_exp_list:
        y_ora = np.zeros(H_DIM, dtype=np.float64)
        cap_sq = 0.0
        tot_sq = float(np.sum(exact_act.astype(np.float64) ** 2))
        for e in range(N_EXP):
            idx = np.argsort(np.abs(exact_act[e]))[::-1][:m_e]
            mask = np.zeros(FFN_DIM, dtype=bool)
            mask[idx] = True
            a_m = np.where(mask, exact_act[e], 0.0)
            cap_sq += float(np.sum(a_m.astype(np.float64) ** 2))
            y_ora += down[e].astype(np.float64) @ a_m.astype(np.float64)
        cos = float(np.dot(y_exact, y_ora) / (y_norm * np.linalg.norm(y_ora) + 1e-12))
        rel_l2 = float(np.linalg.norm(y_exact - y_ora) / (y_norm + 1e-12))
        print(
            f"  M/exp={m_e:4d} ({100.0*m_e/FFN_DIM:4.1f}%, {FFN_DIM/m_e:4.2f}x cut): "
            f"act_E={100.0*cap_sq/tot_sq:5.1f}%  y_cos={cos:.4f}  y_rel_l2={rel_l2:.4f}",
            flush=True,
        )

    print("\n=== PURE-WEIGHT SVD SKETCH (DeepSeek R823/R828 identical method) on REAL x0 ===", flush=True)
    print("  (Reference DeepSeek-V4.1 R828 rank=128: M=22.2% -> recall=0.37, M=44.4% -> recall=0.53)", flush=True)
    for r in [32, 64, 128]:
        pred_act = np.zeros((N_EXP, FFN_DIM), dtype=np.float32)
        for e in range(N_EXP):
            dg_hat = g_u[e][:, :r] @ (g_vt[e][:r] @ x0)
            du_hat = u_u[e][:, :r] @ (u_vt[e][:r] @ x0)
            pred_act[e] = silu(dg_hat) * du_hat

        for m_e in m_per_exp_list:
            recalls = []
            y_pred = np.zeros(H_DIM, dtype=np.float64)
            cap_sq = 0.0
            tot_sq = float(np.sum(exact_act.astype(np.float64) ** 2))
            for e in range(N_EXP):
                true_top = set(np.argsort(np.abs(exact_act[e]))[::-1][:m_e].tolist())
                pred_top = np.argsort(np.abs(pred_act[e]))[::-1][:m_e]
                recalls.append(len(true_top.intersection(pred_top.tolist())) / float(m_e))
                mask = np.zeros(FFN_DIM, dtype=bool)
                mask[pred_top] = True
                a_m = np.where(mask, exact_act[e], 0.0)
                cap_sq += float(np.sum(a_m.astype(np.float64) ** 2))
                y_pred += down[e].astype(np.float64) @ a_m.astype(np.float64)
            cos = float(np.dot(y_exact, y_pred) / (y_norm * np.linalg.norm(y_pred) + 1e-12))
            rel_l2 = float(np.linalg.norm(y_exact - y_pred) / (y_norm + 1e-12))
            print(
                f"  rank={r:3d} M/exp={m_e:4d} ({100.0*m_e/FFN_DIM:4.1f}%): "
                f"recall={np.mean(recalls):.3f}  act_E={100.0*cap_sq/tot_sq:5.1f}%  "
                f"y_cos={cos:.4f}  y_rel_l2={rel_l2:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
