#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V8 — Item 4: Mid-Layer L55 Early Tree Pruning Runtime (Pure NumPy, 0 B Extra VRAM)

責務 (Responsibility):
  - `train_kimi_v8_early_prune_probe.py` がエクスポートした `l55_early_prune_probe.npz` をロードし、
    L55 終了時の隠れ状態 `h_l55 [N, 7168]` とツリーノードの入力埋め込み `h_embed [N, 7168]` から
    各投機エッジ `(parent(c) -> c)` の採択確率を `<0.3 ms` (純 NumPy OpenBLAS, 追加 VRAM 0 B) で推論する。
  - 厳密な祖先閉包性 (Ancestor-Closed Subtree: 親が刈られたら子孫も必ず刈り、ルート 0 は常時生存) と
    厳密単調増加 `keep_indices[0] == 0 < keep_indices[1] < ...` を保証し、
    `kimi_fast_single_compact_nodes` + `commit_tree_path_split(split_layer=55)` へ安全に渡す。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

kL55PruneDefaultSplitLayer: int = 55
kL55PruneRmsEps: float = 1e-6
kL55PruneMinNodesToSkipSplit: int = 2  # 2 ノード以上刈れる場合のみ C-Loop 分割圧縮を発動


def _rms_norm_rows(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = 1.0 / np.sqrt(ms + np.float32(kL55PruneRmsEps))
    return (x * inv) * w[None, :]


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-xc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


class L55EarlyPruneProbeRuntime:
    """純 NumPy L55 ペアワイズ早期枝刈りプローブ推論ランタイム (追加 VRAM 0 B)。"""

    def __init__(
        self,
        npz_path: Path | str,
        *,
        thresh_override: float = 0.0,
        min_keep_nodes: int = 3,
        split_layer: int = kL55PruneDefaultSplitLayer,
    ) -> None:
        self.npz_path = Path(npz_path)
        d = np.load(self.npz_path)
        self.h_norm_w = np.ascontiguousarray(d["h_norm_w"], dtype=np.float32)
        self.e_norm_w = np.ascontiguousarray(d["e_norm_w"], dtype=np.float32)
        self.w_h_t = np.ascontiguousarray(d["w_h"].T, dtype=np.float32)        # [7168, 512]
        self.w_e_t = np.ascontiguousarray(d["w_e"].T, dtype=np.float32)        # [7168, 512]
        self.head0_w_t = np.ascontiguousarray(d["head0_w"].T, dtype=np.float32)  # [1536, 256]
        self.head0_b = np.ascontiguousarray(d["head0_b"], dtype=np.float32)
        self.head2_w_t = np.ascontiguousarray(d["head2_w"].T, dtype=np.float32)  # [256, 1]
        self.head2_b = np.ascontiguousarray(d["head2_b"], dtype=np.float32)
        self.tau_calibrated = float(d["tau_fpr_0p5pct"])
        self.use_logit_space = ("tau_logit_0p5pct" in d.files) and (float(thresh_override) <= 0.0)
        self.tau_logit = float(d["tau_logit_0p5pct"]) if "tau_logit_0p5pct" in d.files else -10.0
        self.tau = float(thresh_override) if float(thresh_override) > 0.0 else self.tau_calibrated
        self.min_keep_nodes = max(1, int(min_keep_nodes))
        self.split_layer = int(split_layer)
        # Running telemetry
        self.total_rounds: int = 0
        self.pruned_rounds: int = 0
        self.total_orig_nodes: int = 0
        self.total_kept_nodes: int = 0

    def score_edge_logits(
        self,
        h_l55: np.ndarray,
        h_embed_nodes: np.ndarray,
        parent_idx: list[int],
    ) -> np.ndarray:
        """各非ルートノード `c = 1..N-1` のエッジ `(parent[c] -> c)` 採択ロジット `[N-1]` を返す。"""
        n_nodes = len(parent_idx)
        if n_nodes <= 1:
            return np.empty((0,), dtype=np.float32)
        p_arr = np.asarray(parent_idx[1:], dtype=np.int32)
        h_par = np.ascontiguousarray(h_l55[p_arr], dtype=np.float32)
        e_chd = np.ascontiguousarray(h_embed_nodes[1:n_nodes], dtype=np.float32)
        zh = _silu(_rms_norm_rows(h_par, self.h_norm_w) @ self.w_h_t)
        ze = _silu(_rms_norm_rows(e_chd, self.e_norm_w) @ self.w_e_t)
        feat = np.concatenate([zh, ze, zh * ze], axis=-1)
        h0 = _silu(feat @ self.head0_w_t + self.head0_b)
        return (h0 @ self.head2_w_t + self.head2_b).reshape(-1).astype(np.float32)

    def score_edges(
        self,
        h_l55: np.ndarray,
        h_embed_nodes: np.ndarray,
        parent_idx: list[int],
    ) -> np.ndarray:
        """各非ルートノード `c = 1..N-1` のエッジ `(parent[c] -> c)` 採択確率 `[N-1]` を返す。"""
        logits = self.score_edge_logits(h_l55, h_embed_nodes, parent_idx)
        return _sigmoid(logits).astype(np.float32)

    def prune_tree(
        self,
        h_l55: np.ndarray,
        h_embed_nodes: np.ndarray,
        token_ids: list[int],
        parent_idx: list[int],
        node_draft_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        """祖先閉包性を厳守しつつ死枝を刈り込み、圧縮後ツリー計画情報を返す。"""
        n_nodes = len(token_ids)
        self.total_rounds += 1
        self.total_orig_nodes += n_nodes
        if n_nodes <= self.min_keep_nodes + kL55PruneMinNodesToSkipSplit - 1:
            self.total_kept_nodes += n_nodes
            return {
                "pruned": False,
                "split_layer": self.split_layer,
                "keep_indices": list(range(n_nodes)),
                "compact_token_ids": list(token_ids),
                "compact_parent_idx": list(parent_idx),
                "compact_draft_probs": list(node_draft_probs) if node_draft_probs is not None else None,
                "edge_probs": [],
            }

        logits = self.score_edge_logits(h_l55, h_embed_nodes, parent_idx)
        probs = _sigmoid(logits).astype(np.float32)
        keep_mask = [False] * n_nodes
        keep_mask[0] = True
        for c in range(1, n_nodes):
            p = int(parent_idx[c])
            ok_score = (float(logits[c - 1]) >= self.tau_logit) if self.use_logit_space else (float(probs[c - 1]) >= self.tau)
            if 0 <= p < c and keep_mask[p] and ok_score:
                keep_mask[c] = True

        # Ensure at least `min_keep_nodes` along valid ancestor-closed paths (top-prob surviving children)
        if sum(keep_mask) < self.min_keep_nodes:
            for c in range(1, n_nodes):
                if sum(keep_mask) >= self.min_keep_nodes:
                    break
                p = int(parent_idx[c])
                if not keep_mask[c] and 0 <= p < c and keep_mask[p]:
                    keep_mask[c] = True

        keep_indices = [i for i, k in enumerate(keep_mask) if k]
        n_keep = len(keep_indices)
        if (n_nodes - n_keep) < kL55PruneMinNodesToSkipSplit:
            self.total_kept_nodes += n_nodes
            return {
                "pruned": False,
                "split_layer": self.split_layer,
                "keep_indices": list(range(n_nodes)),
                "compact_token_ids": list(token_ids),
                "compact_parent_idx": list(parent_idx),
                "compact_draft_probs": list(node_draft_probs) if node_draft_probs is not None else None,
                "edge_probs": [round(float(x), 4) for x in probs.tolist()],
            }

        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        comp_toks = [int(token_ids[i]) for i in keep_indices]
        comp_parents = [-1 if int(parent_idx[i]) < 0 else old_to_new[int(parent_idx[i])] for i in keep_indices]
        comp_probs = (
            [float(node_draft_probs[i]) for i in keep_indices]
            if node_draft_probs is not None
            else None
        )
        self.pruned_rounds += 1
        self.total_kept_nodes += n_keep
        return {
            "pruned": True,
            "split_layer": self.split_layer,
            "keep_indices": keep_indices,
            "compact_token_ids": comp_toks,
            "compact_parent_idx": comp_parents,
            "compact_draft_probs": comp_probs,
            "edge_probs": [round(float(x), 4) for x in probs.tolist()],
        }

    def stats(self) -> dict[str, Any]:
        avg_kept = (self.total_kept_nodes / self.total_orig_nodes) if self.total_orig_nodes > 0 else 1.0
        return {
            "tau": round(self.tau, 6),
            "split_layer": self.split_layer,
            "total_rounds": self.total_rounds,
            "pruned_rounds": self.pruned_rounds,
            "avg_kept_ratio": round(avg_kept, 4),
            "avg_pruned_pct": round((1.0 - avg_kept) * 100.0, 2),
        }


def _self_test() -> None:
    import tempfile
    import time

    rng = np.random.default_rng(42)
    h_dim, p_dim, m_dim = 7168, 512, 256
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.npz"
        np.savez(
            p,
            h_norm_w=np.ones(h_dim, dtype=np.float32),
            e_norm_w=np.ones(h_dim, dtype=np.float32),
            w_h=(rng.standard_normal((p_dim, h_dim)) * 0.02).astype(np.float32),
            w_e=(rng.standard_normal((p_dim, h_dim)) * 0.02).astype(np.float32),
            head0_w=(rng.standard_normal((m_dim, p_dim * 3)) * 0.02).astype(np.float32),
            head0_b=np.zeros(m_dim, dtype=np.float32),
            head2_w=(rng.standard_normal((1, m_dim)) * 0.02).astype(np.float32),
            head2_b=np.array([-2.0], dtype=np.float32),
            tau_fpr_0p5pct=np.float32(0.5),
            tau_fpr_1p0pct=np.float32(0.6),
        )
        rt = L55EarlyPruneProbeRuntime(p, min_keep_nodes=3)
        h = rng.standard_normal((16, h_dim)).astype(np.float32)
        e = rng.standard_normal((16, h_dim)).astype(np.float32)
        toks = list(range(100, 116))
        parents = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1, 11, 2, 13, 3]
        t0 = time.monotonic()
        for _ in range(10):
            res = rt.prune_tree(h, e, toks, parents)
        dt_ms = (time.monotonic() - t0) * 100.0
        keep = res["keep_indices"]
        assert keep[0] == 0 and all(keep[i] < keep[i + 1] for i in range(len(keep) - 1))
        assert res["pruned"] and len(keep) == 3
        for ci, cp in enumerate(res["compact_parent_idx"]):
            if ci == 0:
                assert cp == -1
            else:
                assert 0 <= cp < ci
        print(f"[L55-PRUNE SELF-TEST PASS] keep={keep}, avg_latency={dt_ms:.3f} ms/round, stats={rt.stats()}")


if __name__ == "__main__":
    _self_test()
