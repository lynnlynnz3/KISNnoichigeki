"""Low-Communication Expert-Parallel Multi-GPU FlashSfM Engine for OCuLink Clusters.

このファイルの責務 / Responsibilities:
  - PCIe / OCuLink Gen3 x4 (P2P なし, ~3 GB/s per GPU) 環境で通信量を極小化しながら
    FlashSfM 全工程を `1 -> 2 -> 4 -> 8` GPU へスケールさせる。
  - Stage 1 (Image-Parallel SIFT): 画像を G 枚の GPU へ均等分割して並列抽出。抽出中は
    GPU 間通信 0 B。記述子は uint8 のまま保持・転送し、fp16 比で PCIe 通信量を半減する。
  - Stage 1.5 (Distributed Preemptive Voting): O(N^2) の粗投票 (`k=512`) を上三角行の
    インタリーブ分割で全 GPU へ分散し、1 GPU 版とビット単位で同一の投票行列 V を生成する。
  - Stage 2 (Expert-Parallel Match + Focal/Lens Search + 5-pt RANSAC):
    BFS 局所性クラスタリングにより候補ペアを分割し、各 GPU が必要最小限のユニーク画像の
    記述子だけを受信してマッチング・焦点距離推定 (< 4 KB 通信)・2-view RANSAC を並列実行。
    返送は検証済み相対姿勢 + パック済みインライア対応点のみに圧縮する。
  - Stage 3 (Global Solver + Distributed Native-FP64 Schur BA):
    回転平均・トラック構築・LUD/baseline_ratios 位置推定に続き、フル 3D 点群に対する
    Bundle Adjustment (`ba1`, `ba2`) を Volta V100 ネイティブ FP64 分散 Schur BA で実行する。

ここでは扱わないこと / Out of scope:
  - `nvidia-smi` によるトポロジ探索と安全フィルタ（`topology.py` が担当）。
  - 3DGS (InstantGS) 学習。
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import torch

from .distributed_ba import CommTracker, call_fs, distributed_bundle_adjust_fp64
from .sharding import PairShard, partition_pairs_locality

# ---------------------------------------------------------------------------
# 名前付き定数（単位付き） / Named constants with explicit units
# ---------------------------------------------------------------------------
SIFT_BATCH_SIZE_IMAGES: int = 16
SIFT_DESC_DIM: int = 128
SIFT_UINT8_INV_SCALE: float = 1.0 / 512.0
VOTE_COARSE_FEATURES: int = 512
# 16 画像タイル (8192x8192 fp16 = 128 MiB) で Python/GIL 呼び出し回数を 4x 削減し、
# Volta Tensor Core 効率とマルチスレッド並列性を両立する。
VOTE_TILE_IMAGES: int = 16
VOTE_RATIO_TEST: float = 0.8
VOTE_MAX_ANGLE_RAD: float = 0.7
MATCH_MAX_PER_PAIR: int = 1024
MATCH_RATIO_TEST: float = 0.8
MATCH_MAX_ANGLE_RAD: float = 0.7
# 16 GB V100 上で bmm バッチを 4x 拡大 (KM=2048 で tile=16, 128 MiB) し GIL 競合を抑制する。
MATCH_TILE_REF_AREA: int = 8192 * 8192
FOCAL_SEARCH_COARSE_COUNT: int = 28
FOCAL_SEARCH_FINE_COUNT: int = 9
FOCAL_SEARCH_MIN_RATIO: float = 0.35
FOCAL_SEARCH_MAX_RATIO: float = 2.8
MIN_TRACK_OBS_FOR_REG: int = 15
ROTAVG_GPU_THRESHOLD_IMAGES: int = 400
MIN_TRACKS_FOR_DIST_BA: int = 2000

# デバイスごとの SIFT コンテキストキャッシュ（プロセス内再利用）
# 所有権: キー `device_index` の CUDA デバイスが内部バッファを所有する。
_SIFT_CTX_BY_DEVICE: dict[int, tuple[tuple[int, int, int, int], ctypes.c_void_p]] = {}


def _ensure_flashsfm_importable(flashsfm_root: str) -> tuple[Any, Any, Any, Any, ctypes.CDLL]:
    """FlashSfM リポジトリを sys.path に追加し、必要モジュールと C ライブラリを返す。"""
    root_abs = os.path.abspath(flashsfm_root)
    if root_abs not in sys.path:
        sys.path.insert(0, root_abs)
    from flashsfm import backend as B
    from flashsfm import frontend as F
    from flashsfm import lib as L
    from flashsfm import pipeline as P

    return F, B, P, L, L._L


def _get_or_create_sift_ctx(
    lib: ctypes.CDLL,
    device_index: int,
    batch_size: int,
    width: int,
    height: int,
    max_kpts: int,
) -> ctypes.c_void_p:
    """指定 CUDA デバイス専用の SIFT ワークコンテキストを取得・生成する。

    前提条件 / Precondition:
      呼び出しスレッドで `torch.cuda.device(device_index)` および
      `fs_set_device(device_index)` が適用済みであること。
    """
    key = (batch_size, width, height, max_kpts)
    cached = _SIFT_CTX_BY_DEVICE.get(device_index)
    if cached is not None and cached[0] == key:
        return cached[1]
    if cached is not None:
        call_fs(lib, "fs_sift_destroy", cached[1])
    handle = ctypes.c_void_p(call_fs(lib, "fs_sift_create", batch_size, width, height, max_kpts, restype=ctypes.c_void_p))
    _SIFT_CTX_BY_DEVICE[device_index] = (key, handle)
    return handle


def release_sift_contexts(lib: ctypes.CDLL) -> None:
    """キャッシュ済み全デバイスの SIFT コンテキストを安全に解放する。"""
    for dev_idx, (_, handle) in list(_SIFT_CTX_BY_DEVICE.items()):
        with torch.cuda.device(dev_idx):
            call_fs(lib, "fs_set_device", dev_idx)
            call_fs(lib, "fs_sift_destroy", handle)
    _SIFT_CTX_BY_DEVICE.clear()


def _match_on_device(
    lib: ctypes.CDLL,
    desc_fp16: torch.Tensor,
    cnt: torch.Tensor,
    pairs: torch.Tensor,
    K_match: int,
    max_matches: int = MATCH_MAX_PER_PAIR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """現在選択中の CUDA デバイス上で FlashSfM の `fs_match` を実行する。"""
    dev = desc_fp16.device
    P = int(pairs.shape[0])
    if P == 0:
        return (
            torch.zeros((0, max_matches, 2), dtype=torch.int32, device=dev),
            torch.zeros((0,), dtype=torch.int32, device=dev),
        )
    tile = max(1, MATCH_TILE_REF_AREA // (K_match * K_match))
    d = desc_fp16[:, :K_match]
    c = cnt.clamp(max=K_match)
    S = torch.empty((tile, K_match, K_match), dtype=torch.half, device=dev)
    best = torch.empty((tile * K_match,), dtype=torch.int32, device=dev)
    col = torch.empty_like(best)
    m = torch.zeros((P, max_matches, 2), dtype=torch.int32, device=dev)
    nm = torch.zeros((P,), dtype=torch.int32, device=dev)
    pl = pairs.long()
    dt = d.transpose(1, 2)
    for p in range(0, P, tile):
        q = pl[p : p + tile]
        n_batch = int(q.shape[0])
        if tile == 1:
            torch.mm(d[q[0, 0]], dt[q[0, 1]], out=S[0])
        else:
            torch.bmm(d[q[:, 0]], dt[q[:, 1]], out=S[:n_batch])
        call_fs(
            lib,
            "fs_match",
            S,
            K_match,
            n_batch,
            p,
            pairs,
            c,
            best,
            col,
            m,
            nm,
            max_matches,
            MATCH_RATIO_TEST,
            MATCH_MAX_ANGLE_RAD,
        )
    return m, nm


def _two_view_on_device(
    lib: ctypes.CDLL,
    kp: torch.Tensor,
    foc: torch.Tensor,
    pp: torch.Tensor,
    pairs: torch.Tensor,
    m: torch.Tensor,
    nm: torch.Tensor,
    thr: float,
    hyps: int,
    sel: torch.Tensor | None = None,
    fscale: float = 1.0,
    want_inl: bool = True,
    fsv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """現在選択中の CUDA デバイス上で FlashSfM の `fs_twoview` を実行する。"""
    dev = kp.device
    P = int(pairs.shape[0]) if sel is None else int(sel.shape[0])
    K = int(kp.shape[1])
    M = int(m.shape[1])
    R = torch.empty((P, 3, 3), dtype=torch.float32, device=dev)
    t = torch.empty((P, 3), dtype=torch.float32, device=dev)
    n = torch.empty((P,), dtype=torch.int32, device=dev)
    ang = torch.empty((P,), dtype=torch.float32, device=dev)
    sc = torch.empty((P,), dtype=torch.float32, device=dev)
    inl = torch.empty((P, M), dtype=torch.uint8, device=dev) if want_inl else None
    if P > 0:
        call_fs(
            lib,
            "fs_twoview",
            kp,
            foc,
            pp,
            pairs,
            m,
            nm,
            P,
            K,
            M,
            float(thr),
            int(hyps),
            R,
            t,
            n,
            ang,
            sc,
            inl,
            sel,
            float(fscale),
            fsv,
        )
    return R, t, n, ang, sc, inl


def _undistort_kp(kp: torch.Tensor, pp: torch.Tensor, kn: float, half_side: float) -> torch.Tensor:
    """正規化放射歪みパラメータ `kn` でキーポイント座標を補正する。"""
    d = kp[..., :2] - pp[:, None]
    q = (d * d).sum(-1, keepdim=True) / (half_side * half_side)
    return torch.cat([pp[:, None] + d / (1.0 + kn * q), kp[..., 2:]], -1).contiguous()


def run_parallel_sfm(
    images: Any,
    device_indices: list[int],
    *,
    flashsfm_root: str = "/mnt/nvme0/flashsfm_v100_work/FlashSfM",
    enable_distributed_vote: bool = True,
    enable_distributed_ba: bool = True,
    ba_precision: str = "fp64",
    locality_pair_sharding: bool = True,
    **sfm_kwargs: Any,
) -> Any:
    """低通信 Expert-Parallel マルチ GPU FlashSfM パイプラインを実行する。

    入力 / Inputs:
      - `images`: `flashsfm.io.Images` インスタンス（pinned host バッファに画像を保持）
      - `device_indices`: 使用する PyTorch CUDA デバイス番号のリスト（`CUDA_VISIBLE_DEVICES` 内の論理番号）
      - `ba_precision`: `"fp64"` (Volta ネイティブ FP64 Schur BA) または `"fp32"` (元 FlashSfM FP32 BA)
      - `sfm_kwargs`: FlashSfM `pipeline.CFG` の任意の上書き引数 (`opt_k`, `aspect`, `KM`, `KW` 等)
    出力 / Output:
      FlashSfM `pipeline.run` と互換の `SimpleNamespace`（`R`, `c`, `intr`, `fxy`, `ci`, `pp`, `X`,
      `tracks`, `reg`, `names`, `T`, `log`, `size`, `comm`, `ba_stats`）。
    """
    F, B, P_mod, _, lib = _ensure_flashsfm_importable(flashsfm_root)
    C = NS(**{**P_mod.CFG, **sfm_kwargs})

    num_gpus = len(device_indices)
    root_idx = device_indices[0]
    root_dev = torch.device(f"cuda:{root_idx}")
    comm = CommTracker()
    stage_times: dict[str, float] = {}
    log: dict[str, Any] = {
        "num_gpus": num_gpus,
        "device_indices": list(device_indices),
        "ba_precision": ba_precision,
        "enable_distributed_ba": enable_distributed_ba and num_gpus > 1,
        "enable_distributed_vote": enable_distributed_vote and num_gpus > 1,
        "locality_pair_sharding": locality_pair_sharding,
    }

    def _sync_all() -> None:
        for dev_idx in device_indices:
            torch.cuda.synchronize(dev_idx)

    _sync_all()
    t_pipeline_start = time.perf_counter()
    t_stage = t_pipeline_start

    def _lap(name: str) -> None:
        nonlocal t_stage
        _sync_all()
        now = time.perf_counter()
        stage_times[name] = stage_times.get(name, 0.0) + (now - t_stage)
        t_stage = now

    N = len(images.names)
    H, W = int(images.H), int(images.W)
    every = False
    for most, K_small, KM_small in C.small:
        if N * (N - 1) // 2 <= most:
            every = True
            C.K = max(C.K, K_small)
            C.KM = max(C.KM, KM_small)
            C.KW = max(C.KW, KM_small)

    size_np = images.size.astype(np.int32, copy=False)
    pp_np = (
        (size_np / 2.0).astype(np.float32)
        if getattr(images, "pp", None) is None
        else np.asarray(images.pp, dtype=np.float32)
    )
    wh = size_np.max(axis=1)
    _, ci_np = np.unique(size_np, axis=0, return_inverse=True)
    G_cam = int(ci_np.max()) + 1
    ci_np = ci_np.reshape(-1).astype(np.int32)
    if G_cam > 4:
        ci_np = np.zeros_like(ci_np)
        G_cam = 1

    with torch.cuda.device(root_idx):
        call_fs(lib, "fs_set_device", root_idx)
        pp_root = torch.from_numpy(pp_np).to(root_dev).contiguous()
        ci_root = torch.from_numpy(ci_np).to(root_dev).contiguous()

    pool = ThreadPoolExecutor(max_workers=num_gpus) if num_gpus > 1 else None
    try:
        # =====================================================================
        # STAGE 1: Image-Parallel SIFT (0 B GPU-to-GPU comm during extraction)
        # =====================================================================
        img_ranges: list[tuple[int, int]] = [
            ((N * r) // num_gpus, (N * (r + 1)) // num_gpus) for r in range(num_gpus)
        ]

        def _sift_worker(rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            dev_idx = device_indices[rank]
            dev = torch.device(f"cuda:{dev_idx}")
            a_img, b_img = img_ranges[rank]
            n_local = b_img - a_img
            with torch.cuda.device(dev_idx):
                call_fs(lib, "fs_set_device", dev_idx)
                handle = _get_or_create_sift_ctx(lib, dev_idx, SIFT_BATCH_SIZE_IMAGES, W, H, C.K)
                kp_g = torch.zeros((n_local, C.K, 4), dtype=torch.float32, device=dev)
                de_g = torch.zeros((n_local, C.K, SIFT_DESC_DIM), dtype=torch.uint8, device=dev)
                cn_g = torch.zeros((n_local,), dtype=torch.int32, device=dev)
                sz_g = torch.from_numpy(size_np[a_img:b_img]).to(dev, non_blocking=True)
                keep_refs: list[torch.Tensor] = []
                for local_i in range(0, n_local, SIFT_BATCH_SIZE_IMAGES):
                    g_a = a_img + local_i
                    g_b = min(b_img, g_a + SIFT_BATCH_SIZE_IMAGES)
                    images.wait(g_b)
                    gray_chunk = images.buf[g_a:g_b].to(dev, non_blocking=True)
                    keep_refs.append(gray_chunk)
                    call_fs(
                        lib,
                        "fs_sift_run",
                        handle,
                        gray_chunk,
                        sz_g[local_i:],
                        int(gray_chunk.shape[0]),
                        local_i,
                        kp_g,
                        de_g,
                        cn_g,
                        float(C.peak),
                        10.0,
                        2,
                    )
                    if len(keep_refs) > 4:
                        keep_refs.pop(0)
                cn_g.clamp_(max=C.K)
                order_g = torch.argsort(kp_g[..., 2], dim=1, descending=True)
                kp_g = torch.gather(kp_g, 1, order_g[..., None].expand(-1, -1, 4)).contiguous()
                de_g = torch.gather(de_g, 1, order_g[..., None].expand(-1, -1, SIFT_DESC_DIM)).contiguous()
                torch.cuda.synchronize(dev_idx)
                return kp_g, de_g, cn_g

        sift_results = list(pool.map(_sift_worker, range(num_gpus))) if pool is not None else [_sift_worker(0)]
        _lap("sift")

        # =====================================================================
        # STAGE 1.5: Distributed Preemptive Voting (O(N^2), exact bit parity)
        # =====================================================================
        # 記述子は uint8 で収集・配信し、各 GPU 上で fp16 へ変換することで PCIe 通信量を半減。
        if num_gpus == 1:
            kp_root = sift_results[0][0]
            desc_u8_root = sift_results[0][1]
            cnt_root = sift_results[0][2]
            desc_fp16_root = desc_u8_root.half().mul_(SIFT_UINT8_INV_SCALE)
            if every:
                pairs_root = torch.triu_indices(N, N, 1, device=root_dev).t().int().contiguous()
            else:
                with torch.cuda.device(root_idx):
                    call_fs(lib, "fs_set_device", root_idx)
                    V_root = F.vote(desc_fp16_root, cnt_root)
                    pairs_root = F.select_pairs(V_root, C.nbr, C.minv, C.always)
        else:
            # 1) 全画像の粗記述子 [:512] (uint8) とキーポイント数 cnt を pinned ホストへ並列収集
            k_vote = min(VOTE_COARSE_FEATURES, C.K)
            desc_vote_pin = torch.empty((N, k_vote, SIFT_DESC_DIM), dtype=torch.uint8, pin_memory=True)
            cnt_pin = torch.empty((N,), dtype=torch.int32, pin_memory=True)

            def _gather_vote_desc(rank: int) -> None:
                a_img, b_img = img_ranges[rank]
                _, de_g, cn_g = sift_results[rank]
                comm.copy_to_host_pinned(de_g[:, :k_vote].contiguous(), desc_vote_pin[a_img:b_img], "vote_desc_gather")
                comm.copy_to_host_pinned(cn_g, cnt_pin[a_img:b_img], "vote_desc_gather")

            list(pool.map(_gather_vote_desc, range(num_gpus)))

            if every:
                with torch.cuda.device(root_idx):
                    pairs_root = torch.triu_indices(N, N, 1, device=root_dev).t().int().contiguous()
                    cnt_root = comm.copy_to_device(cnt_pin, root_dev, "vote_desc_bcast")
            elif enable_distributed_vote:
                a_starts = list(range(0, N, VOTE_TILE_IMAGES))
                V_partials_pin = [torch.empty((N, N), dtype=torch.int32, pin_memory=True) for _ in range(num_gpus)]

                def _vote_worker(rank: int) -> torch.Tensor | None:
                    dev_idx = device_indices[rank]
                    dev = torch.device(f"cuda:{dev_idx}")
                    with torch.cuda.device(dev_idx):
                        call_fs(lib, "fs_set_device", dev_idx)
                        d_u8 = comm.copy_to_device(desc_vote_pin, dev, "vote_desc_bcast")
                        c_dev = comm.copy_to_device(cnt_pin, dev, "vote_desc_bcast").clamp(max=k_vote)
                        d_fp16 = d_u8.half().mul_(SIFT_UINT8_INV_SCALE)
                        full = d_fp16.reshape(N * k_vote, SIFT_DESC_DIM)
                        V_g = torch.zeros((N, N), dtype=torch.int32, device=dev)
                        S_tile = torch.empty(
                            (VOTE_TILE_IMAGES * k_vote, VOTE_TILE_IMAGES * k_vote),
                            dtype=torch.half,
                            device=dev,
                        )
                        # 上三角タイル行をインタリーブ配分し、三角負荷を均等化する
                        for row_idx in range(rank, len(a_starts), num_gpus):
                            a = a_starts[row_idx]
                            A_blk = full[a * k_vote : (a + VOTE_TILE_IMAGES) * k_vote]
                            na = int(A_blk.shape[0])
                            for b in range(a, N, VOTE_TILE_IMAGES):
                                B_blk = full[b * k_vote : (b + VOTE_TILE_IMAGES) * k_vote]
                                nb = int(B_blk.shape[0])
                                out_tile = S_tile.view(-1)[: na * nb].view(na, nb)
                                torch.mm(A_blk, B_blk.t(), out=out_tile)
                                call_fs(
                                    lib,
                                    "fs_vote",
                                    out_tile,
                                    k_vote,
                                    nb,
                                    na // k_vote,
                                    nb // k_vote,
                                    a,
                                    b,
                                    N,
                                    c_dev,
                                    V_g,
                                    VOTE_RATIO_TEST,
                                    VOTE_MAX_ANGLE_RAD,
                                )
                        torch.cuda.synchronize(dev_idx)
                        if rank == 0:
                            return V_g
                        comm.copy_to_host_pinned(V_g, V_partials_pin[rank], "vote_matrix_reduce")
                        return None

                vote_outs = list(pool.map(_vote_worker, range(num_gpus)))
                with torch.cuda.device(root_idx):
                    call_fs(lib, "fs_set_device", root_idx)
                    V_root = vote_outs[0]
                    assert V_root is not None
                    for rank in range(1, num_gpus):
                        V_root.add_(comm.copy_to_device(V_partials_pin[rank], root_dev, "vote_matrix_reduce"))
                    V_root = V_root + V_root.t()
                    pairs_root = F.select_pairs(V_root, C.nbr, C.minv, C.always)
                    cnt_root = cnt_pin.to(root_dev)
            else:
                with torch.cuda.device(root_idx):
                    call_fs(lib, "fs_set_device", root_idx)
                    d_u8 = comm.copy_to_device(desc_vote_pin, root_dev, "vote_desc_bcast")
                    cnt_root = comm.copy_to_device(cnt_pin, root_dev, "vote_desc_bcast")
                    V_root = F.vote(d_u8.half().mul_(SIFT_UINT8_INV_SCALE), cnt_root)
                    pairs_root = F.select_pairs(V_root, C.nbr, C.minv, C.always)

            _lap("vote")

            # 記述子・キーポイントのホストステージング（KM のみ先に取り出し、PCIe 通信を 4x 削減）
            km_stage = C.KM
            kp_km_pin = torch.empty((N, km_stage, 4), dtype=torch.float32, pin_memory=True)
            desc_km_pin = torch.empty((N, km_stage, SIFT_DESC_DIM), dtype=torch.uint8, pin_memory=True)

            def _gather_kp_and_km(rank: int) -> None:
                a_img, b_img = img_ranges[rank]
                kp_g, de_g, _ = sift_results[rank]
                comm.copy_to_host_pinned(kp_g[:, :km_stage].contiguous(), kp_km_pin[a_img:b_img], "sift_kp_stage")
                comm.copy_to_host_pinned(de_g[:, :km_stage].contiguous(), desc_km_pin[a_img:b_img], "match_desc_stage")

            list(pool.map(_gather_kp_and_km, range(num_gpus)))
            with torch.cuda.device(root_idx):
                kp_root = comm.copy_to_device(kp_km_pin, root_dev, "sift_kp_root")
        if num_gpus == 1:
            _lap("vote")

        # =====================================================================
        # STAGE 2: Expert-Parallel Pair Match + Focal Search + 5-pt RANSAC
        # =====================================================================
        pairs_np = pairs_root.cpu().numpy()
        P_init = int(pairs_np.shape[0])

        if num_gpus == 1:
            with torch.cuda.device(root_idx):
                call_fs(lib, "fs_set_device", root_idx)
                m_root, nm_root = _match_on_device(lib, desc_fp16_root, cnt_root, pairs_root, C.KM)
            _lap("match")
            k0, kpu_root, half_side = 0.0, kp_root, float(wh.max()) / 2.0
            with torch.cuda.device(root_idx):
                call_fs(lib, "fs_set_device", root_idx)
                if C.opt_k and C.ks and not C.focal:
                    f0, kn = P_mod.estimate_lens(kp_root, pp_root, pairs_root, m_root, nm_root, 2.0 * half_side, C.thr, C.ks)
                    k0 = kn * (f0 / half_side) ** 2
                    kpu_root = _undistort_kp(kp_root, pp_root, kn, half_side)
                else:
                    f0 = C.focal or P_mod.estimate_focal(kp_root, pp_root, pairs_root, m_root, nm_root, 2.0 * half_side)
            _lap("focal")
            pair_workers_state = None
        else:
            shards, shard_diag = partition_pairs_locality(
                pairs_np, N, num_gpus, use_locality=locality_pair_sharding
            )
            log["pair_sharding"] = shard_diag

            # 各 GPU へ「自分のペアシャードが触るユニーク画像のみ」の uint8 記述子 & kp を転送しマッチング
            pair_workers_state: list[dict[str, Any]] = [{} for _ in range(num_gpus)]
            nm_partials_cpu: list[np.ndarray] = [np.empty((0,), dtype=np.int32) for _ in range(num_gpus)]

            def _match_worker(rank: int) -> None:
                sh = shards[rank]
                dev_idx = device_indices[rank]
                dev = torch.device(f"cuda:{dev_idx}")
                with torch.cuda.device(dev_idx):
                    call_fs(lib, "fs_set_device", dev_idx)
                    u_idx = torch.from_numpy(sh.unique_images)
                    d_u8_loc = comm.copy_to_device(desc_km_pin[u_idx].contiguous(), dev, "match_desc_h2d")
                    kp_loc = comm.copy_to_device(kp_km_pin[u_idx].contiguous(), dev, "match_kp_h2d")
                    cn_loc = comm.copy_to_device(cnt_pin[u_idx].contiguous(), dev, "match_meta_h2d")
                    pp_loc = comm.copy_to_device(torch.from_numpy(pp_np[sh.unique_images]).contiguous(), dev, "match_meta_h2d")
                    pairs_loc = comm.copy_to_device(torch.from_numpy(sh.pairs_local).contiguous(), dev, "match_meta_h2d")

                    d_fp16_loc = d_u8_loc.half().mul_(SIFT_UINT8_INV_SCALE)
                    m_loc, nm_loc = _match_on_device(lib, d_fp16_loc, cn_loc, pairs_loc, C.KM)
                    del d_fp16_loc, d_u8_loc
                    torch.cuda.synchronize(dev_idx)

                    nm_cpu = nm_loc.cpu()
                    comm.record("match_nm_d2h", "d2h", int(nm_cpu.numel() * nm_cpu.element_size()), 0.0)
                    nm_partials_cpu[rank] = nm_cpu.numpy()

                    # canonical pair id -> local index 逆引きマップ（focal 評価で O(1) 参照）
                    orig_to_local = {int(orig): loc_i for loc_i, orig in enumerate(sh.orig_indices)}
                    pair_workers_state[rank] = {
                        "shard": sh,
                        "kp": kp_loc,
                        "pp": pp_loc,
                        "pairs": pairs_loc,
                        "m": m_loc,
                        "nm": nm_loc,
                        "orig_to_local": orig_to_local,
                    }

            list(pool.map(_match_worker, range(num_gpus)))
            nm_all_np = np.empty((P_init,), dtype=np.int32)
            for rank, sh in enumerate(shards):
                nm_all_np[sh.orig_indices] = nm_partials_cpu[rank]
            _lap("match")

            # 分散 estimate_focal / estimate_lens（各 GPU に常駐中の m_loc を直接評価、通信は < 4 KB!）
            half_side = float(wh.max()) / 2.0
            base_focal = 2.0 * half_side

            def _eval_focal_distributed(
                fs_np: np.ndarray,
                q_canon_np: np.ndarray,
                kn_val: float | None = None,
            ) -> np.ndarray:
                n_fs = len(fs_np)

                def _focal_worker(rank: int) -> np.ndarray:
                    ws = pair_workers_state[rank]
                    dev_idx = device_indices[rank]
                    dev = torch.device(f"cuda:{dev_idx}")
                    o2l = ws["orig_to_local"]
                    q_loc_list = [o2l[int(p)] for p in q_canon_np if int(p) in o2l]
                    if not q_loc_list:
                        return np.zeros((n_fs,), dtype=np.float64)
                    with torch.cuda.device(dev_idx):
                        call_fs(lib, "fs_set_device", dev_idx)
                        kp_use = (
                            _undistort_kp(ws["kp"], ws["pp"], kn_val, half_side)
                            if kn_val is not None
                            else ws["kp"]
                        )
                        q_loc = torch.tensor(q_loc_list, dtype=torch.int32, device=dev)
                        fs_t = torch.from_numpy(fs_np.astype(np.float32)).to(dev)
                        one_t = torch.ones((kp_use.shape[0],), dtype=torch.float32, device=dev)
                        sc_g = _two_view_on_device(
                            lib,
                            kp_use,
                            one_t,
                            ws["pp"],
                            ws["pairs"],
                            ws["m"],
                            ws["nm"],
                            C.thr if kn_val is not None else 1.0,
                            1,
                            sel=q_loc.repeat(n_fs).contiguous(),
                            fscale=1.0,
                            want_inl=False,
                            fsv=fs_t.repeat_interleave(len(q_loc_list)).contiguous(),
                        )[4].view(n_fs, len(q_loc_list))
                        scores_g = (sc_g / ws["nm"][q_loc.long()].clamp(min=1)).sum(dim=1).double().cpu().numpy()
                        comm.record("focal_score_d2h", "d2h", int(scores_g.nbytes), 0.0)
                        return scores_g

                parts = list(pool.map(_focal_worker, range(num_gpus)))
                return np.sum(parts, axis=0)

            order_nm = np.argsort(-nm_all_np, kind="stable")
            k0 = 0.0
            if C.opt_k and C.ks and not C.focal:
                sel_top = order_nm[: min(512, P_init)]
                fs_coarse = base_focal * np.logspace(
                    math.log10(FOCAL_SEARCH_MIN_RATIO), math.log10(FOCAL_SEARCH_MAX_RATIO), FOCAL_SEARCH_COARSE_COUNT
                )
                q_c = sel_top[np.linspace(0, len(sel_top) - 1, min(64, len(sel_top))).astype(np.int64)]
                s_grid = np.stack([_eval_focal_distributed(fs_coarse, q_c, kn_val=float(kv)) for kv in C.ks], axis=0)
                a_idx, i_idx = divmod(int(s_grid.argmax()), len(fs_coarse))
                lo_f = fs_coarse[max(0, i_idx - 1)]
                hi_f = fs_coarse[min(len(fs_coarse) - 1, i_idx + 1)]
                fs_fine = np.exp(np.linspace(math.log(float(lo_f)), math.log(float(hi_f)), FOCAL_SEARCH_FINE_COUNT))
                dk = C.ks[1] - C.ks[0]
                k_fine = [C.ks[a_idx] - dk / 2.0, C.ks[a_idx], C.ks[a_idx] + dk / 2.0]
                q_f = sel_top[np.linspace(0, len(sel_top) - 1, min(128, len(sel_top))).astype(np.int64)]
                s_fine = np.stack([_eval_focal_distributed(fs_fine, q_f, kn_val=float(kv)) for kv in k_fine], axis=0)
                a2, i2 = divmod(int(s_fine.argmax()), len(fs_fine))
                f0 = float(fs_fine[i2])
                kn = float(k_fine[a2])
                k0 = kn * (f0 / half_side) ** 2
                with torch.cuda.device(root_idx):
                    kpu_root = _undistort_kp(kp_root, pp_root, kn, half_side)
            elif C.focal:
                f0 = float(C.focal)
                kpu_root = kp_root
            else:
                top_n = min(512, P_init, max(8, int((nm_all_np >= 50).sum())))
                fs_coarse = base_focal * np.logspace(
                    math.log10(FOCAL_SEARCH_MIN_RATIO), math.log10(FOCAL_SEARCH_MAX_RATIO), FOCAL_SEARCH_COARSE_COUNT
                )
                q_c = order_nm[np.linspace(0, top_n - 1, min(128, top_n)).astype(np.int64)]
                i_idx = int(_eval_focal_distributed(fs_coarse, q_c, kn_val=None).argmax())
                lo_f = fs_coarse[max(0, i_idx - 1)]
                hi_f = fs_coarse[min(len(fs_coarse) - 1, i_idx + 1)]
                fs_fine = np.exp(np.linspace(math.log(float(lo_f)), math.log(float(hi_f)), FOCAL_SEARCH_FINE_COUNT))
                q_f = order_nm[np.linspace(0, top_n - 1, min(256, top_n)).astype(np.int64)]
                f0 = float(fs_fine[int(_eval_focal_distributed(fs_fine, q_f, kn_val=None).argmax())])
                kpu_root = kp_root
            _lap("focal")

        # ---------------------------------------------------------------------
        # 2-view RANSAC + 検証済みインライア圧縮集約ヘルパ
        # ---------------------------------------------------------------------
        def _run_twoview_and_gather_verified(
            f_est: float,
            k_est: float,
            kpu_cur: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """全 GPU で 5-pt RANSAC を並列実行し、検証済みペア＋圧縮インライアのみを GPU 0 へ集約。"""
            if num_gpus == 1:
                with torch.cuda.device(root_idx):
                    call_fs(lib, "fs_set_device", root_idx)
                    foc_r = torch.full((N,), f_est, dtype=torch.float32, device=root_dev)
                    Rr, tr_, ni, ang, sc, inl = _two_view_on_device(
                        lib, kpu_cur, foc_r, pp_root, pairs_root, m_root, nm_root, C.thr, C.hyps, want_inl=True
                    )
                    return pairs_root, m_root, nm_root, Rr, tr_, ni, ang, sc, inl

            kn_cur = (k_est * (half_side / f_est) ** 2) if (C.opt_k and k_est != 0.0) else None

            def _tv_worker(rank: int) -> dict[str, Any]:
                ws = pair_workers_state[rank]
                sh = ws["shard"]
                dev_idx = device_indices[rank]
                dev = torch.device(f"cuda:{dev_idx}")
                with torch.cuda.device(dev_idx):
                    call_fs(lib, "fs_set_device", dev_idx)
                    kp_use = _undistort_kp(ws["kp"], ws["pp"], kn_cur, half_side) if kn_cur is not None else ws["kp"]
                    foc_loc = torch.full((kp_use.shape[0],), f_est, dtype=torch.float32, device=dev)
                    Rr_g, tr_g, ni_g, ang_g, sc_g, inl_g = _two_view_on_device(
                        lib, kp_use, foc_loc, ws["pp"], ws["pairs"], ws["m"], ws["nm"], C.thr, C.hyps, want_inl=True
                    )
                    # ローカルで検証済みペアのみに絞り、スロット番号も各 GPU 上で並列計算してから返送する
                    # （ホスト CPU 上での数百万要素 argsort を完全に排除する）
                    ok_g = (ni_g >= C.min_inl) & (ni_g > 0.25 * ws["nm"])
                    mask_g = ok_g[:, None] & inl_g.bool()
                    p_loc_idx, s_loc_idx = mask_g.nonzero(as_tuple=True)
                    counts_loc = mask_g.sum(dim=1)
                    max_slot_g = int(counts_loc.max().item()) if counts_loc.numel() > 0 else 0
                    if p_loc_idx.numel() > 0:
                        starts_loc = torch.cumsum(counts_loc, dim=0) - counts_loc
                        slots_loc = (torch.arange(p_loc_idx.numel(), device=dev) - starts_loc[p_loc_idx]).int()
                        orig_map_dev = torch.from_numpy(sh.orig_indices).to(dev)
                        packed_p = orig_map_dev[p_loc_idx].int()
                        packed_m = ws["m"][p_loc_idx, s_loc_idx]  # [total_inl_g, 2] int32
                    else:
                        slots_loc = torch.empty((0,), dtype=torch.int32, device=dev)
                        packed_p = torch.empty((0,), dtype=torch.int32, device=dev)
                        packed_m = torch.empty((0, 2), dtype=torch.int32, device=dev)
                    torch.cuda.synchronize(dev_idx)

                    t0 = time.perf_counter()
                    Rr_c = Rr_g.cpu()
                    tr_c = tr_g.cpu()
                    ni_c = ni_g.cpu()
                    ang_c = ang_g.cpu()
                    sc_c = sc_g.cpu()
                    pp_c = packed_p.cpu()
                    ps_c = slots_loc.cpu()
                    pm_c = packed_m.cpu()
                    d2h_ms = (time.perf_counter() - t0) * 1000.0
                    pose_bytes = sum(t.numel() * t.element_size() for t in (Rr_c, tr_c, ni_c, ang_c, sc_c))
                    inl_bytes = int(
                        pp_c.numel() * pp_c.element_size()
                        + ps_c.numel() * ps_c.element_size()
                        + pm_c.numel() * pm_c.element_size()
                    )
                    comm.record("twoview_poses_d2h", "d2h", pose_bytes, d2h_ms * 0.2)
                    comm.record("twoview_inliers_d2h", "d2h", inl_bytes, d2h_ms * 0.8)
                    return {
                        "orig_indices": sh.orig_indices,
                        "Rr": Rr_c.numpy(),
                        "tr": tr_c.numpy(),
                        "ni": ni_c.numpy(),
                        "ang": ang_c.numpy(),
                        "sc": sc_c.numpy(),
                        "packed_p": pp_c,
                        "packed_s": ps_c,
                        "packed_m": pm_c,
                        "max_slot": max_slot_g,
                    }

            tv_parts = list(pool.map(_tv_worker, range(num_gpus)))

            # 全ペアのコンパクトメタ情報を元順序へ結合（60 B/pair）
            Rr_all = np.empty((P_init, 3, 3), dtype=np.float32)
            tr_all = np.empty((P_init, 3), dtype=np.float32)
            ni_all = np.empty((P_init,), dtype=np.int32)
            ang_all = np.empty((P_init,), dtype=np.float32)
            sc_all = np.empty((P_init,), dtype=np.float32)
            max_inl_slot = 1
            for part in tv_parts:
                idx = part["orig_indices"]
                Rr_all[idx] = part["Rr"]
                tr_all[idx] = part["tr"]
                ni_all[idx] = part["ni"]
                ang_all[idx] = part["ang"]
                sc_all[idx] = part["sc"]
                if part["max_slot"] > max_inl_slot:
                    max_inl_slot = part["max_slot"]

            # 圧縮インライアを GPU 0 上のコンパクト検証済み配列へ直接散乱（CPU argsort ゼロ）
            with torch.cuda.device(root_idx):
                call_fs(lib, "fs_set_device", root_idx)
                Rr_r = comm.copy_to_device(torch.from_numpy(Rr_all), root_dev, "twoview_poses_h2d")
                tr_r = comm.copy_to_device(torch.from_numpy(tr_all), root_dev, "twoview_poses_h2d")
                ni_r = comm.copy_to_device(torch.from_numpy(ni_all), root_dev, "twoview_poses_h2d")
                ang_r = comm.copy_to_device(torch.from_numpy(ang_all), root_dev, "twoview_poses_h2d")
                sc_r = comm.copy_to_device(torch.from_numpy(sc_all), root_dev, "twoview_poses_h2d")
                nm_r = comm.copy_to_device(torch.from_numpy(nm_all_np), root_dev, "twoview_poses_h2d")

                m_compact = torch.zeros((P_init, max_inl_slot, 2), dtype=torch.int32, device=root_dev)
                inl_compact = torch.zeros((P_init, max_inl_slot), dtype=torch.uint8, device=root_dev)
                for part in tv_parts:
                    if part["packed_p"].numel() == 0:
                        continue
                    p_dev = comm.copy_to_device(part["packed_p"], root_dev, "twoview_inliers_h2d").long()
                    s_dev = comm.copy_to_device(part["packed_s"], root_dev, "twoview_inliers_h2d").long()
                    m_dev = comm.copy_to_device(part["packed_m"], root_dev, "twoview_inliers_h2d")
                    m_compact[p_dev, s_dev] = m_dev
                    inl_compact[p_dev, s_dev] = 1
                return pairs_root, m_compact, nm_r, Rr_r, tr_r, ni_r, ang_r, sc_r, inl_compact

        # ---------------------------------------------------------------------
        # STAGE 3: Global Solver + Distributed Native-FP64 Schur BA
        # ---------------------------------------------------------------------
        ba_run_stats: list[dict[str, Any]] = []

        def _run_geometry(f_cur: float, k_cur: float, kpu_cur: torch.Tensor, again_left: int, first_pass: bool = True) -> Any:
            nonlocal kp_root
            log.setdefault("start", []).append((round(f_cur, 1), round(k_cur, 4)))
            log["f0"] = log["start"][-1]

            pairs_cur, m_cur, nm_cur, Rr, tr_, ni, ang, sc, inl = _run_twoview_and_gather_verified(f_cur, k_cur, kpu_cur)
            _lap("twoview")

            with torch.cuda.device(root_idx):
                call_fs(lib, "fs_set_device", root_idx)
                foc_root = torch.full((N,), f_cur, dtype=torch.float32, device=root_dev)
                good = lambda ni_t, nm_t: (ni_t >= C.min_inl) & (ni_t > 0.25 * nm_t)
                RA = B.rotation_averaging_gpu if N > ROTAVG_GPU_THRESHOLD_IMAGES else B.rotation_averaging
                first_ra = None
                log["cohesion"] = P_mod.cohesion(N, pairs_cur, good(ni, nm_cur)) if C.loose else 1.0
                loose = log["cohesion"] < C.loose

                if loose:
                    # 疎連結シーン向け追加マッチング (grow / sample):
                    # 全ワーカーへの G 倍ブロードキャスト (G * 553 MB) は OCuLink 帯域を圧迫するため、
                    # オンデマンド集約は 1 回だけ (ランク 0 または上位 2 GPU まで) に抑え、
                    # 通信量と計算時間のバランスを最適化する。
                    desc_kw_pin: torch.Tensor | None = None
                    kp_kw_pin: torch.Tensor | None = None
                    grow_gpu_cache: list[dict[str, Any] | None] = [None] * num_gpus
                    grow_workers = min(num_gpus, 2)
                    if num_gpus > 1:
                        desc_kw_pin = torch.empty((N, C.KW, SIFT_DESC_DIM), dtype=torch.uint8, pin_memory=True)
                        kp_kw_pin = torch.empty((N, C.KW, 4), dtype=torch.float32, pin_memory=True)

                        def _gather_kw(rank: int) -> None:
                            a_img, b_img = img_ranges[rank]
                            comm.copy_to_host_pinned(
                                sift_results[rank][1][:, : C.KW].contiguous(),
                                desc_kw_pin[a_img:b_img],
                                "loose_grow_desc_stage",
                            )
                            comm.copy_to_host_pinned(
                                sift_results[rank][0][:, : C.KW].contiguous(),
                                kp_kw_pin[a_img:b_img],
                                "loose_grow_kp_stage",
                            )

                        list(pool.map(_gather_kw, range(num_gpus)))
                        kp_root = comm.copy_to_device(kp_kw_pin, root_dev, "loose_grow_kp_root")
                        kn_cur_l = (k_cur * (half_side / f_cur) ** 2) if (C.opt_k and k_cur != 0.0) else None
                        kpu_cur = _undistort_kp(kp_root, pp_root, kn_cur_l, half_side) if kn_cur_l is not None else kp_root

                        # grow/sample は合計 ~2,000 ペア規模のため、上位 2 GPU のみへ KW キャッシュを配信し
                        # 4x/8x での過剰ブロードキャストを回避する。
                        def _stage_grow_cache(rank: int) -> None:
                            dev_idx = device_indices[rank]
                            dev = torch.device(f"cuda:{dev_idx}")
                            with torch.cuda.device(dev_idx):
                                call_fs(lib, "fs_set_device", dev_idx)
                                d_fp16 = comm.copy_to_device(desc_kw_pin, dev, "loose_grow_h2d").half().mul_(SIFT_UINT8_INV_SCALE)
                                kp_d = kp_root if rank == 0 else comm.copy_to_device(kp_kw_pin, dev, "loose_grow_h2d")
                                pp_d = pp_root if rank == 0 else comm.copy_to_device(torch.from_numpy(pp_np), dev, "loose_grow_h2d")
                                cn_d = cnt_root if rank == 0 else comm.copy_to_device(cnt_pin, dev, "loose_grow_h2d")
                                kpu_d = kpu_cur if rank == 0 else (_undistort_kp(kp_d, pp_d, kn_cur_l, half_side) if kn_cur_l is not None else kp_d)
                                foc_d = torch.full((N,), f_cur, dtype=torch.float32, device=dev)
                                grow_gpu_cache[rank] = {
                                    "desc": d_fp16,
                                    "kpu": kpu_d,
                                    "pp": pp_d,
                                    "cnt": cn_d,
                                    "foc": foc_d,
                                }
                                torch.cuda.synchronize(dev_idx)

                        list(pool.map(_stage_grow_cache, range(grow_workers)))

                    def _add_extra(new_pairs: torch.Tensor, km_val: int) -> float:
                        nonlocal pairs_cur, m_cur, nm_cur, Rr, tr_, ni, ang, sc, inl
                        n_new = int(new_pairs.shape[0])
                        if n_new == 0:
                            return 0.0
                        if num_gpus == 1 or n_new < num_gpus * 8:
                            with torch.cuda.device(root_idx):
                                call_fs(lib, "fs_set_device", root_idx)
                                if num_gpus == 1:
                                    d_use = desc_fp16_root
                                else:
                                    assert desc_kw_pin is not None
                                    u_new_np, inv_new = np.unique(new_pairs.cpu().numpy(), return_inverse=True)
                                    u_t = torch.from_numpy(u_new_np)
                                    d_use = comm.copy_to_device(desc_kw_pin[u_t, :km_val].contiguous(), root_dev, "loose_grow_h2d").half().mul_(SIFT_UINT8_INV_SCALE)
                                    kp_u = kpu_cur[u_t.to(root_dev), :km_val].contiguous()
                                    pp_u = pp_root[u_t.to(root_dev)].contiguous()
                                    cn_u = cnt_root[u_t.to(root_dev)].contiguous()
                                    pr_u = torch.from_numpy(inv_new.reshape(-1, 2).astype(np.int32)).to(root_dev)
                                    m_new, nm_new = _match_on_device(lib, d_use, cn_u, pr_u, km_val)
                                    tv_new = _two_view_on_device(lib, kp_u, torch.full((len(u_new_np),), f_cur, device=root_dev), pp_u, pr_u, m_new, nm_new, C.thr, C.hyps)
                                    k_mask = good(tv_new[2], nm_new)
                                    log.setdefault("grow", []).append((n_new, int(k_mask.sum())))
                                    tried[new_pairs[:, 0].long(), new_pairs[:, 1].long()] = True
                                    if k_mask.any():
                                        max_slot = max(m_cur.shape[1], m_new.shape[1])
                                        if m_cur.shape[1] < max_slot:
                                            pad = max_slot - m_cur.shape[1]
                                            m_cur = torch.cat([m_cur, torch.zeros((m_cur.shape[0], pad, 2), dtype=torch.int32, device=root_dev)], dim=1)
                                            inl = torch.cat([inl, torch.zeros((inl.shape[0], pad), dtype=torch.uint8, device=root_dev)], dim=1)
                                        if m_new.shape[1] < max_slot:
                                            pad = max_slot - m_new.shape[1]
                                            m_new = torch.cat([m_new, torch.zeros((m_new.shape[0], pad, 2), dtype=torch.int32, device=root_dev)], dim=1)
                                            tv_inl = torch.cat([tv_new[5], torch.zeros((tv_new[5].shape[0], pad), dtype=torch.uint8, device=root_dev)], dim=1)
                                        else:
                                            tv_inl = tv_new[5]
                                        pairs_cur = torch.cat([pairs_cur, new_pairs[k_mask]]).contiguous()
                                        m_cur = torch.cat([m_cur, m_new[k_mask]]).contiguous()
                                        nm_cur = torch.cat([nm_cur, nm_new[k_mask]]).contiguous()
                                        Rr = torch.cat([Rr, tv_new[0][k_mask]]).contiguous()
                                        tr_ = torch.cat([tr_, tv_new[1][k_mask]]).contiguous()
                                        ni = torch.cat([ni, tv_new[2][k_mask]]).contiguous()
                                        ang = torch.cat([ang, tv_new[3][k_mask]]).contiguous()
                                        sc = torch.cat([sc, tv_new[4][k_mask]]).contiguous()
                                        inl = torch.cat([inl, tv_inl[k_mask]]).contiguous()
                                    return float(k_mask.float().mean())
                                m_new, nm_new = _match_on_device(lib, d_use, cnt_root, new_pairs, km_val)
                                tv_new = _two_view_on_device(lib, kpu_cur, foc_root, pp_root, new_pairs, m_new, nm_new, C.thr, C.hyps)
                                k_mask = good(tv_new[2], nm_new)
                                log.setdefault("grow", []).append((n_new, int(k_mask.sum())))
                                tried[new_pairs[:, 0].long(), new_pairs[:, 1].long()] = True
                                if k_mask.any():
                                    max_slot = max(m_cur.shape[1], m_new.shape[1])
                                    if m_cur.shape[1] < max_slot:
                                        pad = max_slot - m_cur.shape[1]
                                        m_cur = torch.cat([m_cur, torch.zeros((m_cur.shape[0], pad, 2), dtype=torch.int32, device=root_dev)], dim=1)
                                        inl = torch.cat([inl, torch.zeros((inl.shape[0], pad), dtype=torch.uint8, device=root_dev)], dim=1)
                                    if m_new.shape[1] < max_slot:
                                        pad = max_slot - m_new.shape[1]
                                        m_new = torch.cat([m_new, torch.zeros((m_new.shape[0], pad, 2), dtype=torch.int32, device=root_dev)], dim=1)
                                        tv_inl = torch.cat([tv_new[5], torch.zeros((tv_new[5].shape[0], pad), dtype=torch.uint8, device=root_dev)], dim=1)
                                    else:
                                        tv_inl = tv_new[5]
                                    pairs_cur = torch.cat([pairs_cur, new_pairs[k_mask]]).contiguous()
                                    m_cur = torch.cat([m_cur, m_new[k_mask]]).contiguous()
                                    nm_cur = torch.cat([nm_cur, nm_new[k_mask]]).contiguous()
                                    Rr = torch.cat([Rr, tv_new[0][k_mask]]).contiguous()
                                    tr_ = torch.cat([tr_, tv_new[1][k_mask]]).contiguous()
                                    ni = torch.cat([ni, tv_new[2][k_mask]]).contiguous()
                                    ang = torch.cat([ang, tv_new[3][k_mask]]).contiguous()
                                    sc = torch.cat([sc, tv_new[4][k_mask]]).contiguous()
                                    inl = torch.cat([inl, tv_inl[k_mask]]).contiguous()
                                return float(k_mask.float().mean())

                        # マルチ GPU 分散 grow/sample: 常駐キャッシュ (grow_workers 枚) 上でゼロ追加記述子転送並列処理
                        assert pool is not None
                        new_np = new_pairs.cpu().numpy()
                        g_shards, _ = partition_pairs_locality(new_np, N, grow_workers, use_locality=False)

                        def _grow_worker(rank: int) -> dict[str, Any]:
                            sh = g_shards[rank]
                            if len(sh.pairs_global) == 0:
                                return {"n_ok": 0}
                            gc_entry = grow_gpu_cache[rank]
                            assert gc_entry is not None
                            dev_idx = device_indices[rank]
                            dev = torch.device(f"cuda:{dev_idx}")
                            with torch.cuda.device(dev_idx):
                                call_fs(lib, "fs_set_device", dev_idx)
                                pr_loc = torch.from_numpy(sh.pairs_global).to(dev)
                                m_loc, nm_loc = _match_on_device(lib, gc_entry["desc"], gc_entry["cnt"], pr_loc, km_val)
                                Rr_g, tr_g, ni_g, ang_g, sc_g, inl_g = _two_view_on_device(
                                    lib, gc_entry["kpu"], gc_entry["foc"], gc_entry["pp"], pr_loc, m_loc, nm_loc, C.thr, C.hyps, want_inl=True
                                )
                                ok_g = (ni_g >= C.min_inl) & (ni_g > 0.25 * nm_loc)
                                n_ok = int(ok_g.sum().item())
                                if n_ok == 0:
                                    return {"n_ok": 0}
                                ok_idx = ok_g.nonzero()[:, 0]
                                ok_idx_np = ok_idx.cpu().numpy()
                                p_sel, s_sel = inl_g[ok_idx].bool().nonzero(as_tuple=True)
                                m_ok_packed = m_loc[ok_idx[p_sel], s_sel].cpu().numpy()
                                p_sel_np = p_sel.cpu().numpy()
                                out_d = {
                                    "n_ok": n_ok,
                                    "pairs": sh.pairs_global[ok_idx_np],
                                    "nm": nm_loc[ok_idx].cpu().numpy(),
                                    "Rr": Rr_g[ok_idx].cpu().numpy(),
                                    "tr": tr_g[ok_idx].cpu().numpy(),
                                    "ni": ni_g[ok_idx].cpu().numpy(),
                                    "ang": ang_g[ok_idx].cpu().numpy(),
                                    "sc": sc_g[ok_idx].cpu().numpy(),
                                    "p_sel": p_sel_np,
                                    "m_packed": m_ok_packed,
                                }
                                comm.record("loose_grow_d2h", "d2h", int(m_ok_packed.nbytes + p_sel_np.nbytes + n_ok * 64), 0.0)
                                return out_d

                        parts = [p for p in pool.map(_grow_worker, range(grow_workers)) if p["n_ok"] > 0]
                        total_ok = sum(p["n_ok"] for p in parts)
                        log.setdefault("grow", []).append((n_new, total_ok))
                        tried[new_pairs[:, 0].long(), new_pairs[:, 1].long()] = True
                        if total_ok > 0:
                            pairs_add = np.concatenate([p["pairs"] for p in parts], axis=0)
                            nm_add = np.concatenate([p["nm"] for p in parts], axis=0)
                            Rr_add = np.concatenate([p["Rr"] for p in parts], axis=0)
                            tr_add = np.concatenate([p["tr"] for p in parts], axis=0)
                            ni_add = np.concatenate([p["ni"] for p in parts], axis=0)
                            ang_add = np.concatenate([p["ang"] for p in parts], axis=0)
                            sc_add = np.concatenate([p["sc"] for p in parts], axis=0)

                            p_offs, m_all_add = [], []
                            base_p = 0
                            for p in parts:
                                if len(p["p_sel"]) > 0:
                                    p_offs.append(p["p_sel"] + base_p)
                                    m_all_add.append(p["m_packed"])
                                base_p += p["n_ok"]
                            p_cat = np.concatenate(p_offs, axis=0) if p_offs else np.empty((0,), dtype=np.int64)
                            m_cat = np.concatenate(m_all_add, axis=0) if m_all_add else np.empty((0, 2), dtype=np.int32)
                            cnt_add = np.bincount(p_cat, minlength=total_ok) if len(p_cat) else np.zeros(total_ok, dtype=np.int64)
                            max_s_add = max(1, int(cnt_add.max()))
                            st_add = np.zeros(total_ok, dtype=np.int64)
                            if total_ok > 1:
                                st_add[1:] = np.cumsum(cnt_add[:-1])
                            sl_add = np.arange(len(p_cat), dtype=np.int64) - st_add[p_cat]

                            with torch.cuda.device(root_idx):
                                call_fs(lib, "fs_set_device", root_idx)
                                max_slot = max(m_cur.shape[1], max_s_add)
                                if m_cur.shape[1] < max_slot:
                                    pad = max_slot - m_cur.shape[1]
                                    m_cur = torch.cat([m_cur, torch.zeros((m_cur.shape[0], pad, 2), dtype=torch.int32, device=root_dev)], dim=1)
                                    inl = torch.cat([inl, torch.zeros((inl.shape[0], pad), dtype=torch.uint8, device=root_dev)], dim=1)
                                m_new_r = torch.zeros((total_ok, max_slot, 2), dtype=torch.int32, device=root_dev)
                                inl_new_r = torch.zeros((total_ok, max_slot), dtype=torch.uint8, device=root_dev)
                                if len(p_cat) > 0:
                                    m_new_r[torch.from_numpy(p_cat).to(root_dev), torch.from_numpy(sl_add).to(root_dev)] = torch.from_numpy(m_cat).to(root_dev)
                                    inl_new_r[torch.from_numpy(p_cat).to(root_dev), torch.from_numpy(sl_add).to(root_dev)] = 1
                                pairs_cur = torch.cat([pairs_cur, torch.from_numpy(pairs_add).to(root_dev)]).contiguous()
                                m_cur = torch.cat([m_cur, m_new_r]).contiguous()
                                nm_cur = torch.cat([nm_cur, torch.from_numpy(nm_add).to(root_dev)]).contiguous()
                                Rr = torch.cat([Rr, torch.from_numpy(Rr_add).to(root_dev)]).contiguous()
                                tr_ = torch.cat([tr_, torch.from_numpy(tr_add).to(root_dev)]).contiguous()
                                ni = torch.cat([ni, torch.from_numpy(ni_add).to(root_dev)]).contiguous()
                                ang = torch.cat([ang, torch.from_numpy(ang_add).to(root_dev)]).contiguous()
                                sc = torch.cat([sc, torch.from_numpy(sc_add).to(root_dev)]).contiguous()
                                inl = torch.cat([inl, inl_new_r]).contiguous()
                        return float(total_ok) / float(n_new)

                    tried = torch.zeros((N, N), dtype=torch.bool, device=root_dev)
                    tried[pairs_cur[:, 0].long(), pairs_cur[:, 1].long()] = True
                    for grow_it in range(C.grow if first_pass else 0):
                        new_cands = P_mod.weak_link_candidates(N, pairs_cur, good(ni, nm_cur), tried, C.strong, int(C.gcap * N))
                        if new_cands is None:
                            break
                        if grow_it == 0 and len(new_cands) > N // 2:
                            q_perm = torch.randperm(len(new_cands), device=root_dev, generator=torch.Generator(root_dev).manual_seed(0))
                            if _add_extra(new_cands[q_perm[: N // 2]].contiguous(), C.KW) < 0.1:
                                break
                            new_cands = new_cands[q_perm[N // 2 :]].contiguous()
                        if _add_extra(new_cands, C.KW) < 0.03:
                            break
                    _lap("grow")
                    ok_m = good(ni, nm_cur)
                    wr_t = torch.where(ok_m, ni.clamp(max=1000) / 1000.0, 0.0).float()
                    first_ra = RA(N, pairs_cur.cpu().numpy(), Rr.cpu().numpy(), wr_t.cpu().numpy())
                    err_t = torch.as_tensor(first_ra[2], device=root_dev)
                    seed_c = P_mod.coherent_conflicts(N, pairs_cur, Rr, ok_m, err_t)
                    log["conflicts"] = 0 if seed_c is None else int(seed_c.sum())
                    if log["conflicts"] >= max(10, 0.1 * N):
                        new_ub = P_mod.unbiased_pairs(N, pairs_cur, ok_m, err_t, seed_c, tried, int(C.fair * N))
                        if new_ub is not None and _add_extra(new_ub, C.KM) > 0:
                            first_ra = None
                    # BA 前に一時キャッシュを即解放して VRAM 余裕を最大化
                    grow_gpu_cache.clear()
                    _lap("sample")

                p_np = pairs_cur.cpu().numpy()
                n_np = ni.cpu().numpy()
                r_np = (ni / nm_cur.clamp(min=1)).cpu().numpy()
                ok_np = (n_np >= C.min_inl) & (r_np > 0.25)
                w_np = np.where(ok_np, np.minimum(n_np, 300) / 300.0, 0.0).astype(np.float32)
                Rn_np = Rr.cpu().numpy()
                wr_np = np.where(ok_np, np.minimum(n_np, 1000) / 1000.0, 0.0).astype(np.float32)
                R_np, reg_np, err_np, _ = first_ra or RA(N, p_np, Rn_np, wr_np)
                w_np[err_np > 5.0] = 0.0
                wr_np[err_np > 5.0] = 0.0
                R_np, reg_np, err_np, _ = RA(N, p_np, Rn_np, wr_np)
                use_np = (w_np > 0.0) & (err_np < 5.0)
                _lap("rotavg")

                R_t = torch.from_numpy(R_np).to(root_dev)
                intr_t = torch.tensor([[f_cur, k_cur]] * G_cam, dtype=torch.float32, device=root_dev)
                tr_all = B.build_tracks(kp_root, pairs_cur, m_cur, nm_cur, inl, torch.from_numpy(use_np.astype(np.uint8)).to(root_dev))
                _lap("tracks")

                t3 = B.subset(tr_all, tr_all.len >= 3)
                sub = B.subset(t3, B.pick_subset(t3, N, C.gp_q))
                rg_t = torch.from_numpy(reg_np).to(root_dev)

                def _norm_pos(c_v: torch.Tensor, *xs: torch.Tensor) -> list[torch.Tensor]:
                    mu = c_v[rg_t].median(0)[0]
                    sc_n = (c_v[rg_t] - mu).norm(dim=1).median()
                    return [(a - mu) / sc_n for a in (c_v, *xs)]

                if C.lud:
                    wt_t = torch.from_numpy(w_np * use_np).to(root_dev) * (ang / 0.05).clamp(0.02, 1.0)
                    c0 = B.lud_positions(N, pairs_cur, R_t, tr_, wt_t, rg_t)
                    starts = []
                    if C.ratio:
                        starts = [_norm_pos(c0)[0].contiguous()] if loose else []
                        u_vec = c0[pairs_cur[:, 0].long()] - c0[pairs_cur[:, 1].long()]
                        x0 = u_vec.norm(dim=1).clamp(min=1e-6).log()
                        x_rat, nb_rat = B.baseline_ratios(kpu_cur, foc_root, pp_root, pairs_cur, m_cur, inl, Rr, tr_, wt_t, x0)
                        c0 = B.scaled_positions(N, pairs_cur, R_t, tr_, wt_t * torch.where(nb_rat >= 10, 1.0, 1e-3), rg_t, x_rat.exp())
                    (c0,) = _norm_pos(c0)
                    _lap("lud")
                    c_t = c0.contiguous()
                    X_t = torch.zeros((sub.nt, 3), dtype=torch.float32, device=root_dev)
                else:
                    v_b = B.bearings(sub, R_t, intr_t, ci_root, pp_root)
                    c_t, X_t = B.global_positioning(sub, N, v_b, C.gp_iters)
                _lap("gp")
                c_t, X_t = _norm_pos(c_t, X_t)

                bl: list[Any] = []
                fixk = not C.opt_k
                asp = C.aspect and fixk
                ba_mode_base = int(asp)
                call_fs(lib, "fs_ba_mode", ba_mode_base)

                # Coarse BA: loose シーンで 2 初期解を比較する場合、GPU >= 2 なら GPU 0 と GPU 1 で並列実行
                X_t = B.triangulate(sub, R_t, c_t, intr_t, ci_root, pp_root, C.scales[0])
                for i_sc, sc_val in enumerate(C.scales):
                    if i_sc == 0 and C.lud and starts:
                        X_start0 = B.triangulate(sub, R_t, c_t, intr_t, ci_root, pp_root, sc_val)
                        X_start1 = B.triangulate(sub, R_t, starts[0], intr_t, ci_root, pp_root, sc_val)
                        if num_gpus >= 2 and pool is not None:
                            dev1_idx = device_indices[1]
                            dev1 = torch.device(f"cuda:{dev1_idx}")
                            sub_ptr_1 = sub.ptr.cpu().to(dev1)
                            sub_img_1 = sub.img.cpu().to(dev1)
                            sub_xy_1 = sub.xy.cpu().to(dev1)
                            sub_len_1 = sub.len.cpu().to(dev1)
                            R_1 = R_t.cpu().to(dev1)
                            z_1 = starts[0].cpu().to(dev1)
                            intr_1 = intr_t.cpu().to(dev1)
                            ci_1 = ci_root.cpu().to(dev1)
                            pp_1 = pp_root.cpu().to(dev1)
                            X_1 = X_start1.cpu().to(dev1)

                            def _run_ba0_branch(branch: int) -> tuple[Any, float]:
                                if branch == 0:
                                    r0, c0_b, i0, x0_b, st0 = distributed_bundle_adjust_fp64(
                                        lib, sub.ptr, sub.img, sub.xy, sub.len, R_t, c_t, intr_t, ci_root, pp_root, X_start0,
                                        [root_idx], ba_mode=ba_mode_base, iters=C.it0, scale=sc_val,
                                        fix_k=fixk, fix_f=False, tol=C.tol0, lam=1e-4, fix_R=C.fixr > 0,
                                        comm=None, stage_label="ba0_b0",
                                    )
                                    return (r0, c0_b, i0, x0_b), float(st0["final_cauchy_rms"])
                                r1, c1_b, i1, x1_b, st1 = distributed_bundle_adjust_fp64(
                                    lib, sub_ptr_1, sub_img_1, sub_xy_1, sub_len_1, R_1, z_1, intr_1, ci_1, pp_1, X_1,
                                    [dev1_idx], ba_mode=ba_mode_base, iters=C.it0, scale=sc_val,
                                    fix_k=fixk, fix_f=False, tol=C.tol0, lam=1e-4, fix_R=C.fixr > 0,
                                    comm=None, stage_label="ba0_b1",
                                )
                                return (r1.cpu().to(root_dev), c1_b.cpu().to(root_dev), i1.cpu().to(root_dev), x1_b.cpu().to(root_dev)), float(st1["final_cauchy_rms"])

                            (res_b0, rms_b0), (res_b1, rms_b1) = list(pool.map(_run_ba0_branch, (0, 1)))
                            bl.append((C.it0, rms_b0, []))
                            bl.append((C.it0, rms_b1, []))
                            R_t, c_t, intr_t, X_t = res_b1 if rms_b1 < 0.9 * rms_b0 else res_b0
                        else:
                            L_try = []
                            for z_init, X_init in ((c_t, X_start0), (starts[0], X_start1)):
                                L_try.append(
                                    B.bundle_adjust(
                                        sub, R_t, z_init, intr_t, ci_root, pp_root, X_init,
                                        C.it0, sc_val, fixk, False, tol=C.tol0, log=bl, fix_R=C.fixr > 0,
                                    )
                                )
                            R_t, c_t, intr_t, X_t = L_try[1] if bl[-1][1] < 0.9 * bl[-2][1] else L_try[0]
                        continue
                    R_t, c_t, intr_t, X_t = B.bundle_adjust(
                        sub, R_t, c_t, intr_t, ci_root, pp_root, X_t,
                        C.it0, sc_val, fixk, False, tol=C.tol0, log=bl, fix_R=i_sc < C.fixr,
                    )
                _lap("ba0")

                f1 = float(intr_t[ci_root.long(), 0].median())
                k1 = float(intr_t[ci_root.long(), 1].median()) if C.opt_k else 0.0
                if again_left and not C.focal and 0.3 < f1 / f_cur < 3.0 and abs(f1 / f_cur - 1.0) > C.shift:
                    call_fs(lib, "fs_ba_mode", 0)
                    kpu_next = _undistort_kp(kp_root, pp_root, k1 * (half_side / f1) ** 2, half_side) if C.opt_k else kp_root
                    return _run_geometry(f1, k1, kpu_next, again_left - 1, first_pass=False)

                # Full-scene BA (`ba1`, `ba2`): 3D 点分割・分散ネイティブ FP64 Schur BA
                def _run_full_ba(
                    tr_obj: Any,
                    R_in: torch.Tensor,
                    c_in: torch.Tensor,
                    intr_in: torch.Tensor,
                    X_in: torch.Tensor,
                    iters_n: int,
                    scale_v: float,
                    tol_v: float,
                    mode_v: int,
                    label_v: str,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    use_fp64 = ba_precision == "fp64"
                    use_multi = enable_distributed_ba and num_gpus > 1 and tr_obj.nt >= MIN_TRACKS_FOR_DIST_BA
                    if use_fp64:
                        ba_devs = device_indices if use_multi else [root_idx]
                        R_o, c_o, intr_o, X_o, st = distributed_bundle_adjust_fp64(
                            lib,
                            tr_obj.ptr,
                            tr_obj.img,
                            tr_obj.xy,
                            tr_obj.len,
                            R_in,
                            c_in,
                            intr_in,
                            ci_root,
                            pp_root,
                            X_in,
                            ba_devs,
                            ba_mode=mode_v,
                            iters=iters_n,
                            scale=scale_v,
                            fix_k=fixk and not asp,
                            fix_f=False,
                            tol=tol_v,
                            lam=C.lam,
                            fix_R=False,
                            comm=comm,
                            stage_label=label_v,
                            log=bl,
                        )
                        st["label"] = label_v
                        ba_run_stats.append(st)
                        return R_o, c_o, intr_o, X_o
                    call_fs(lib, "fs_ba_mode", mode_v)
                    return B.bundle_adjust(
                        tr_obj, R_in, c_in, intr_in, ci_root, pp_root, X_in,
                        iters_n, scale_v, fixk and not asp, tol=tol_v, lam=C.lam, log=bl,
                    )

                X_t = B.triangulate(t3, R_t, c_t, intr_t, ci_root, pp_root, 4.0)
                k_m, _, ca_m, _ = B.stats(t3, R_t, c_t, intr_t, ci_root, pp_root, X_t, 8.0)
                full, X_t = t3.filter(k_m, ca_m < math.cos(math.radians(1.0)), 3, X_t)
                X_t = X_t.contiguous()
                R_t, c_t, intr_t, X_t = _run_full_ba(full, R_t, c_t, intr_t, X_t, 8, C.ba_scale, C.tol1, ba_mode_base, "ba1_fp64")
                _lap("ba1")

                if C.opt_pp:
                    mode_pp = ba_mode_base + 2
                    call_fs(lib, "fs_ba_mode", mode_pp)
                    intr_t = torch.cat([intr_t, torch.zeros((G_cam, 2), device=root_dev)], dim=1).contiguous()
                    R_t, c_t, intr_t, X_t = _run_full_ba(full, R_t, c_t, intr_t, X_t, 8, C.ba_scale, C.tol1, mode_pp, "ba1_pp_fp64")
                else:
                    mode_pp = ba_mode_base

                k_m, _, ca_m, _ = B.stats(full, R_t, c_t, intr_t, ci_root, pp_root, X_t, 4.0)
                full, X_t = full.filter(k_m, ca_m < math.cos(math.radians(1.0)), 3, X_t)
                X_t = X_t.contiguous()
                R_t, c_t, intr_t, X_t = _run_full_ba(full, R_t, c_t, intr_t, X_t, C.itf, 1.0, C.tolf, mode_pp, "ba2_fp64")
                _lap("ba2")

                log["ba"] = bl
                nobs = torch.bincount(full.img.long(), minlength=N)
                reg_fin = reg_np & (nobs.cpu().numpy() >= MIN_TRACK_OBS_FOR_REG)
                call_fs(lib, "fs_ba_mode", 0)

                pp_out = pp_root
                intr_out = intr_t
                if C.opt_pp:
                    pp_out = (pp_root + intr_t[ci_root.long(), 2:]).contiguous()
                    intr_out = intr_t[:, :2].contiguous()
                fxy_out = intr_out[:, :1].repeat(1, 2)
                if asp:
                    fxy_out[:, 1] *= 1.0 + intr_out[:, 1]
                    intr_out = intr_out * intr_out.new_tensor([1.0, 0.0])

                # 最終再投影誤差（全登録観測の中央値・平均 px）を算出
                k_eval, _, _, err_track = B.stats(full, R_t, c_t, intr_out, ci_root, pp_out, X_t, 1e6)
                valid_err = err_track[err_track < 1e8]
                med_reproj_px = float(valid_err.median().item()) if valid_err.numel() > 0 else float("nan")
                mean_reproj_px = float(valid_err.mean().item()) if valid_err.numel() > 0 else float("nan")

                total_sfm_s = time.perf_counter() - t_pipeline_start
                stage_times["sfm_total"] = total_sfm_s
                log.update(
                    pairs=len(p_np),
                    used=int(use_np.sum()),
                    tracks=tr_all.nt,
                    t3=t3.nt,
                    sub=(sub.nt, sub.no),
                    full=(full.nt, full.no),
                    nreg=int(reg_fin.sum()),
                    median_reproj_px=round(med_reproj_px, 4),
                    mean_reproj_px=round(mean_reproj_px, 4),
                )
                c_world = c_t * C.world
                X_world = X_t * C.world
                return NS(
                    R=R_t,
                    c=c_world,
                    intr=intr_out,
                    fxy=fxy_out,
                    ci=ci_root,
                    pp=pp_out,
                    X=X_world,
                    tracks=full,
                    reg=reg_fin,
                    names=images.names,
                    T=stage_times,
                    log=log,
                    size=images.size,
                    comm=comm.summary(),
                    ba_stats=ba_run_stats,
                )

        return _run_geometry(f0, k0, kpu_root, C.again, first_pass=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
