"""Pure-NumPy BFS Locality Pair Sharding for OCuLink Multi-GPU FlashSfM.

このファイルの責務 / Responsibilities:
  - 候補ペア `(i, j)` の接続グラフを BFS で走査し、空間的に近接する画像ペアを
    同一 GPU シャードへ集約する (`partition_pairs_locality`)。
  - PyTorch や CUDA に依存せず純 NumPy のみで動作するため、Mac 上の単体テストや
    オフライン計画検証でもそのまま実行できる。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class PairShard:
    """単一 GPU に割り当てられた局所クラスタ分割ペアシャード。"""

    rank: int
    orig_indices: np.ndarray  # [P_g] int64 canonical indices in [0, P)
    pairs_global: np.ndarray  # [P_g, 2] int32 global image indices
    unique_images: np.ndarray  # [U_g] int64 sorted unique global image indices touched by this shard
    pairs_local: np.ndarray  # [P_g, 2] int32 remapped to [0, U_g)


def partition_pairs_locality(
    pairs_np: np.ndarray,
    num_images: int,
    num_shards: int,
    use_locality: bool = True,
) -> tuple[list[PairShard], dict[str, float]]:
    """候補ペア集合を G 個のシャードへ分割し、GPU あたりのユニーク画像数を最小化する。

    なぜ BFS 局所性分割が有効か / Why BFS locality sharding works:
      OCuLink Gen3 x4 (P2P なし) では記述子 H2D 転送が主な通信コストとなる。
      接続グラフ上の BFS 順序で画像に番号を振り、ペアを `(min_rank, max_rank)` で
      整列して等分することで、空間的に隣接した写真ペアが同一 GPU へ集まり、
      各 GPU が必要とするユニーク画像集合 `U_g` をランダム分割比で 2x-4x 削減できる。
      同時に各シャードのペア数は `floor/ceil(P / G)` で完全均等に保たれる。
    """
    num_pairs = int(pairs_np.shape[0])
    if num_shards <= 1 or num_pairs == 0:
        uniq = np.unique(pairs_np) if num_pairs > 0 else np.empty((0,), dtype=np.int64)
        remap = np.searchsorted(uniq, pairs_np).astype(np.int32) if num_pairs > 0 else pairs_np.astype(np.int32)
        shard = PairShard(
            rank=0,
            orig_indices=np.arange(num_pairs, dtype=np.int64),
            pairs_global=pairs_np.astype(np.int32, copy=False),
            unique_images=uniq.astype(np.int64, copy=False),
            pairs_local=remap,
        )
        return [shard], {"avg_unique_img_ratio": 1.0, "replication_factor": 1.0}

    if use_locality:
        adj: list[list[int]] = [[] for _ in range(num_images)]
        for a, b in pairs_np:
            ia, ib = int(a), int(b)
            adj[ia].append(ib)
            adj[ib].append(ia)
        bfs_rank = np.full(num_images, -1, dtype=np.int32)
        next_rank = 0
        for start in range(num_images):
            if bfs_rank[start] >= 0:
                continue
            q: deque[int] = deque([start])
            bfs_rank[start] = next_rank
            next_rank += 1
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if bfs_rank[v] < 0:
                        bfs_rank[v] = next_rank
                        next_rank += 1
                        q.append(v)
        ra = bfs_rank[pairs_np[:, 0]]
        rb = bfs_rank[pairs_np[:, 1]]
        lo = np.minimum(ra, rb).astype(np.int64)
        hi = np.maximum(ra, rb).astype(np.int64)
        order = np.argsort(lo * (num_images + 1) + hi, kind="mergesort")
    else:
        order = np.arange(num_pairs, dtype=np.int64)

    shards: list[PairShard] = []
    total_unique_refs = 0
    for rank in range(num_shards):
        s = (num_pairs * rank) // num_shards
        e = (num_pairs * (rank + 1)) // num_shards
        orig_idx = order[s:e]
        pg = pairs_np[orig_idx].astype(np.int32, copy=True)
        if len(pg) > 0:
            uniq, inv = np.unique(pg, return_inverse=True)
            pl = inv.reshape(-1, 2).astype(np.int32)
        else:
            uniq = np.empty((0,), dtype=np.int64)
            pl = np.empty((0, 2), dtype=np.int32)
        total_unique_refs += len(uniq)
        shards.append(
            PairShard(
                rank=rank,
                orig_indices=orig_idx,
                pairs_global=pg,
                unique_images=uniq.astype(np.int64, copy=False),
                pairs_local=pl,
            )
        )

    avg_ratio = total_unique_refs / max(1, num_images * num_shards)
    repl_factor = total_unique_refs / max(1, num_images)
    return shards, {
        "avg_unique_img_ratio": round(avg_ratio, 4),
        "replication_factor": round(repl_factor, 4),
    }
