"""3D-Point-Sharded Distributed Native-FP64 Schur-Complement Bundle Adjustment for Volta V100.

このファイルの責務 / Responsibilities:
  - 3D トラック (`Tracks`) を長さ降順のままインタリーブ分割 (`t % G == g`) し、
    各 GPU に均等な長トラック・短トラック負荷を配分する。
  - 各 V100 上でネイティブ FP64 カーネル (`fs_ba_build_fp64`) + FP64 DGEMM (`S -= Z Z^T`)
    を並列実行し、3D 点を局所消去した部分 Schur 補行列 `(S_g, rhs_g, diag_g, cost_g)` を得る。
  - OCuLink Gen3 x4 上の通信量を最小化するため、以下 2 つの通信最適化を実装する:
      1. 最初に 8 バイトのスカラー `cost_g` のみを集約し、LM ステップ却下時・収束時・最終反復時は
         `S_g` の転送を完全にスキップする (0 B 転送)。
      2. 受理時のみ `S_g` の下三角要素 `n*(n+1)/2` 個を連続パック (`fs_pack_tril_f64`) して転送し、
         通信量を密行列比 50% に削減する。
  - ランク 0 V100 で FP64 Cholesky 解を求め、カメラ更新ベクトル `dx` (`n * 8 B` のみ) を
    全 GPU へ配信して各 GPU が担当 3D 点を並列に後退代入更新 (`fs_ba_update_pts_fp64`) する。

ここでは扱わないこと / Out of scope:
  - SIFT 抽出・ペアマッチング・回転平均・大域位置推定（`engine.py` が担当）。
  - 単一 GPU FP32 参照 BA（比較用に `flashsfm.backend.bundle_adjust` をそのまま呼ぶ）。
"""

from __future__ import annotations

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch

# デバイスごとの下三角集約 pinned バッファキャッシュ（ba1 -> ba2 間の cudaMallocHost 遅延を解消）
_PINNED_TRIL_CACHE: dict[tuple[int, int, str], dict[str, Any]] = {}


def _get_pinned_reduce_buffers(num_gpus: int, tril_elems: int, n: int, wire_dtype: torch.dtype) -> dict[str, Any]:
    key = (num_gpus, tril_elems, str(wire_dtype))
    cached = _PINNED_TRIL_CACHE.get(key)
    if cached is not None:
        return cached
    _PINNED_TRIL_CACHE.clear()
    bufs = {
        "pack_pins": [None] + [torch.empty((tril_elems,), dtype=wire_dtype, pin_memory=True) for _ in range(1, num_gpus)],
        "rhs_pins": [None] + [torch.empty((n,), dtype=torch.float64, pin_memory=True) for _ in range(1, num_gpus)],
        "diag_pins": [None] + [torch.empty((n,), dtype=torch.float64, pin_memory=True) for _ in range(1, num_gpus)],
        "host_tril_sum": torch.empty((tril_elems,), dtype=wire_dtype, pin_memory=True),
        "host_rhs_sum": torch.empty((n,), dtype=torch.float64, pin_memory=True),
        "host_diag_sum": torch.empty((n,), dtype=torch.float64, pin_memory=True),
    }
    _PINNED_TRIL_CACHE[key] = bufs
    return bufs
BYTES_PER_FLOAT32: int = 4
BYTES_PER_FLOAT64: int = 8
CAM_DOF: int = 6
DENSE_TRACK_LEN_THRESHOLD: int = 10
DENSE_TRACK_TOTAL_CAP: int = 6144
MAX_Z_BUFFER_BYTES_PER_GPU: int = 512 * 1024 * 1024  # 512 MiB cap per GPU for Z factor matrix
SOLVE_DIAG_REL_EPS: float = 1e-8
SOLVE_DIAG_ABS_FLOOR: float = 1e-20
SOLVE_DAMP_FLOOR: float = 1e-6
LM_ACCEPT_DIVISOR: float = 5.0
LM_REJECT_MULTIPLIER: float = 10.0
LM_MIN_LAMBDA: float = 1e-8
LM_MAX_LAMBDA: float = 1e3
# カメラ変数数 n がこの閾値を超える大規模シーンでは、下三角集約のワイヤ転送を FP32 化して
# OCuLink 転送量をさらに半減しつつ、各 GPU 内の Schur 消去・CPU 集約加算・Cholesky 求解は FP64 を維持する。
WIRE_FP32_THRESHOLD_CAM_VARS: int = 2400


@dataclass
class CommEvent:
    """単一のホスト経由 GPU 間転送の記録。"""

    stage: str
    direction: str  # "d2h" or "h2d"
    num_bytes: int
    elapsed_ms: float


@dataclass
class CommTracker:
    """ステージ別の実測通信量（バイト）と通信時間（ミリ秒）を集計するトラッカー。"""

    events: list[CommEvent] = field(default_factory=list)

    def record(self, stage: str, direction: str, num_bytes: int, elapsed_ms: float) -> None:
        if num_bytes > 0:
            self.events.append(CommEvent(stage=stage, direction=direction, num_bytes=num_bytes, elapsed_ms=elapsed_ms))

    def copy_to_host_pinned(self, tensor: torch.Tensor, dst_pinned: torch.Tensor, stage: str) -> torch.Tensor:
        """GPU テンソルを pinned ホストバッファへコピーし、実転送バイト数と時間を記録する。"""
        t0 = time.perf_counter()
        dst_pinned.copy_(tensor, non_blocking=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.record(stage, "d2h", int(tensor.numel() * tensor.element_size()), elapsed_ms)
        return dst_pinned

    def copy_to_device(self, tensor_cpu: torch.Tensor, device: torch.device, stage: str) -> torch.Tensor:
        """CPU テンソルを指定 GPU へ転送し、実転送バイト数と時間を記録する。"""
        t0 = time.perf_counter()
        out = tensor_cpu.to(device, non_blocking=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.record(stage, "h2d", int(tensor_cpu.numel() * tensor_cpu.element_size()), elapsed_ms)
        return out

    def summary(self) -> dict[str, Any]:
        """ステージ別・合計の通信量 (MB) と累計転送時間 (ms) を返す。"""
        by_stage: dict[str, dict[str, float]] = {}
        total_bytes = 0
        total_ms = 0.0
        for ev in self.events:
            total_bytes += ev.num_bytes
            total_ms += ev.elapsed_ms
            entry = by_stage.setdefault(ev.stage, {"bytes": 0, "mb": 0.0, "d2h_mb": 0.0, "h2d_mb": 0.0, "ms": 0.0})
            entry["bytes"] += ev.num_bytes
            mb = ev.num_bytes / (1024.0 * 1024.0)
            entry["mb"] += mb
            if ev.direction == "d2h":
                entry["d2h_mb"] += mb
            else:
                entry["h2d_mb"] += mb
            entry["ms"] += ev.elapsed_ms
        for entry in by_stage.values():
            entry["mb"] = round(entry["mb"], 4)
            entry["d2h_mb"] = round(entry["d2h_mb"], 4)
            entry["h2d_mb"] = round(entry["h2d_mb"], 4)
            entry["ms"] = round(entry["ms"], 3)
        return {
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024.0 * 1024.0), 4),
            "total_transfer_calls": len(self.events),
            "sum_transfer_ms": round(total_ms, 3),
            "by_stage": by_stage,
        }


def _c_arg(val: Any) -> Any:
    """PyTorch テンソルや Python スカラーを ctypes 引数へ変換する。"""
    if isinstance(val, torch.Tensor):
        assert val.is_contiguous(), "CUDA C ABI requires contiguous tensors"
        return ctypes.c_void_p(val.data_ptr())
    if isinstance(val, bool) or isinstance(val, int):
        return ctypes.c_int(val)
    if isinstance(val, float):
        return ctypes.c_float(val)
    return val


def call_fs(lib: ctypes.CDLL, name: str, *args: Any, restype: Any = None) -> Any:
    """`libflashsfm.so` の C API 関数を呼び出す。"""
    fn = getattr(lib, name)
    fn.restype = restype
    return fn(*[_c_arg(a) for a in args])


def _solve_fp64(
    S: torch.Tensor,
    rhs: torch.Tensor,
    diag: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """対角前処理付きネイティブ FP64 Cholesky 求解。

    `torch.linalg.cholesky_ex` はデフォルトで下三角のみを参照するため、
    下三角のみ集約された `S` をそのまま厳密に解ける。
    """
    scale = torch.rsqrt(diag + SOLVE_DIAG_REL_EPS * diag.mean() + SOLVE_DIAG_ABS_FLOOR)
    A = S * scale[:, None] * scale[None, :]
    A.diagonal().add_(lam + SOLVE_DAMP_FLOOR)
    L, info = torch.linalg.cholesky_ex(A)
    dx = torch.cholesky_solve((rhs * scale)[:, None], L)[:, 0] * scale
    return dx.contiguous(), info


@dataclass
class TrackShard:
    """単一 GPU に割り当てられた 3D トラックの CSR シャード。"""

    device: torch.device
    device_index: int
    global_track_indices: torch.Tensor  # [nt_g] on CPU int64
    ptr: torch.Tensor  # [nt_g + 1] int32 on device
    img: torch.Tensor  # [no_g] int32 on device
    xy: torch.Tensor  # [no_g, 2] float32 on device
    X: torch.Tensor  # [nt_g, 3] float32 on device
    nt: int
    no: int
    nd: int


def shard_tracks_interleaved(
    tr_ptr: torch.Tensor,
    tr_img: torch.Tensor,
    tr_xy: torch.Tensor,
    tr_len: torch.Tensor,
    X: torch.Tensor,
    device_indices: list[int],
    n_cam_vars: int,
    comm: CommTracker | None = None,
    stage_label: str = "ba_shard_setup",
) -> list[TrackShard]:
    """長さ降順に並んだ 3D トラックをインタリーブ (`t % G == g`) で各 GPU へ分配する。

    なぜインタリーブ分割が妥当か / Why interleaved sharding is valid:
      FlashSfM の `Tracks` はトラック長降順で整列済みであるため、
      連続分割すると GPU 0 だけが長トラックを背負い深刻な負荷偏りが生じる。
      `t % G == g` のインタリーブ分割により、全 GPU がほぼ同一のトラック本数・
      観測点数・長トラック本数を受け取り、3D 点間の依存は完全に 0 であるため
      数学的等価性が厳密に保たれる。
    """
    num_gpus = len(device_indices)
    nt_total = int(tr_len.shape[0])
    # 観測点ごとのトラック ID を GPU 0 上で一度だけ構築
    tid_all = torch.repeat_interleave(torch.arange(nt_total, device=tr_len.device), tr_len.long())

    max_total_nd = max(
        0,
        min(
            DENSE_TRACK_TOTAL_CAP,
            MAX_Z_BUFFER_BYTES_PER_GPU // max(1, n_cam_vars * 3 * BYTES_PER_FLOAT64),
        ),
    )
    max_nd_per_gpu = max(0, (max_total_nd + num_gpus - 1) // max(1, num_gpus))

    shards: list[TrackShard] = []
    # CPU 経由の並列配置に備え、GPU 0 以外は必要スライスのみを転送する
    for rank, dev_idx in enumerate(device_indices):
        dev = torch.device(f"cuda:{dev_idx}")
        t_idx = torch.arange(rank, nt_total, num_gpus, device=tr_len.device, dtype=torch.long)
        obs_mask = (tid_all % num_gpus) == rank

        len_g = tr_len[t_idx]
        ptr_g = torch.zeros(int(t_idx.shape[0]) + 1, dtype=torch.int32, device=tr_len.device)
        ptr_g[1:] = len_g.cumsum(0, dtype=torch.int32)
        img_g = tr_img[obs_mask].contiguous()
        xy_g = tr_xy[obs_mask].contiguous()
        X_g = X[t_idx].contiguous()
        nd_g = min(int((len_g > DENSE_TRACK_LEN_THRESHOLD).sum().item()), max_nd_per_gpu)

        if dev_idx != tr_len.device.index:
            t0 = time.perf_counter()
            ptr_cpu = ptr_g.cpu()
            img_cpu = img_g.cpu()
            xy_cpu = xy_g.cpu()
            X_cpu = X_g.cpu()
            ptr_d = ptr_cpu.to(dev, non_blocking=False)
            img_d = img_cpu.to(dev, non_blocking=False)
            xy_d = xy_cpu.to(dev, non_blocking=False)
            X_d = X_cpu.to(dev, non_blocking=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if comm is not None:
                nbytes = (
                    ptr_cpu.numel() * ptr_cpu.element_size()
                    + img_cpu.numel() * img_cpu.element_size()
                    + xy_cpu.numel() * xy_cpu.element_size()
                    + X_cpu.numel() * X_cpu.element_size()
                )
                comm.record(stage_label, "d2h", nbytes, elapsed_ms * 0.5)
                comm.record(stage_label, "h2d", nbytes, elapsed_ms * 0.5)
        else:
            ptr_d, img_d, xy_d, X_d = ptr_g, img_g, xy_g, X_g

        shards.append(
            TrackShard(
                device=dev,
                device_index=dev_idx,
                global_track_indices=t_idx.cpu(),
                ptr=ptr_d,
                img=img_d,
                xy=xy_d,
                X=X_d,
                nt=int(t_idx.shape[0]),
                no=int(img_d.shape[0]),
                nd=nd_g,
            )
        )
    return shards


def distributed_bundle_adjust_fp64(
    lib: ctypes.CDLL,
    tr_ptr: torch.Tensor,
    tr_img: torch.Tensor,
    tr_xy: torch.Tensor,
    tr_len: torch.Tensor,
    R: torch.Tensor,
    c: torch.Tensor,
    intr: torch.Tensor,
    ci: torch.Tensor,
    pp: torch.Tensor,
    X: torch.Tensor,
    device_indices: list[int],
    *,
    ba_mode: int = 0,
    iters: int = 10,
    scale: float = 2.0,
    fix_k: bool = True,
    fix_f: bool = False,
    tol: float = 1e-3,
    lam: float = 1e-4,
    fix_R: bool = False,
    comm: CommTracker | None = None,
    stage_label: str = "ba_fp64",
    log: list[Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """3D 点分割・ネイティブ Volta FP64 分散 Schur-Complement Bundle Adjustment。

    前提条件 / Preconditions:
      - `lib` に `fs_set_device`, `fs_ba_build_fp64`, `fs_ba_update_pts_fp64`,
        `fs_ba_update_cam_fp64`, `fs_pack_tril_f64`, `fs_unpack_add_tril_f64` が含まれること。
      - `device_indices[0]` が入力テンソルの存在するコーディネータ GPU であること。
    戻り値 / Returns:
      `(R_opt, c_opt, intr_opt, X_opt, stats_dict)`（全て `device_indices[0]` 上）。
    """
    t_total_start = time.perf_counter()
    num_gpus = len(device_indices)
    root_idx = device_indices[0]
    root_dev = torch.device(f"cuda:{root_idx}")
    N = int(R.shape[0])
    G_cam = int(intr.shape[0])
    ni = int(intr.shape[1])
    n = CAM_DOF * N + ni * G_cam
    tril_elems = n * (n + 1) // 2
    nw = 18 + 3 * ni
    use_fp32_wire = num_gpus > 1 and n > WIRE_FP32_THRESHOLD_CAM_VARS
    wire_dtype = torch.float32 if use_fp32_wire else torch.float64
    wire_elem_bytes = BYTES_PER_FLOAT32 if use_fp32_wire else BYTES_PER_FLOAT64

    t_shard_start = time.perf_counter()
    shards = shard_tracks_interleaved(
        tr_ptr=tr_ptr,
        tr_img=tr_img,
        tr_xy=tr_xy,
        tr_len=tr_len,
        X=X,
        device_indices=device_indices,
        n_cam_vars=n,
        comm=comm,
        stage_label=f"{stage_label}_setup",
    )
    shard_setup_ms = (time.perf_counter() - t_shard_start) * 1000.0

    # 各 GPU の常駐ワークバッファを事前確保（反復ループ内の cudaMalloc を排除）
    # 所有権: worker_state[rank] は rank 担当スレッドおよび device_indices[rank] が所有。
    ci_cpu = ci.cpu() if num_gpus > 1 else None
    pp_cpu = pp.cpu() if num_gpus > 1 else None
    pin_bufs = _get_pinned_reduce_buffers(num_gpus, tril_elems, n, wire_dtype) if num_gpus > 1 else None

    worker_state: list[dict[str, Any]] = []
    for rank, sh in enumerate(shards):
        dev = sh.device
        with torch.cuda.device(sh.device_index):
            call_fs(lib, "fs_set_device", sh.device_index)
            if rank == 0:
                ci_d, pp_d = ci, pp
            else:
                ci_d = ci_cpu.to(dev, non_blocking=False)
                pp_d = pp_cpu.to(dev, non_blocking=False)
                if comm is not None:
                    nb = ci_cpu.numel() * ci_cpu.element_size() + pp_cpu.numel() * pp_cpu.element_size()
                    comm.record(f"{stage_label}_setup", "h2d", nb, 0.0)

            S_local = torch.empty((n, n), dtype=torch.float64, device=dev)
            rhs_local = torch.empty((n,), dtype=torch.float64, device=dev)
            diag_local = torch.empty((n,), dtype=torch.float64, device=dev)
            cost_local = torch.zeros((1,), dtype=torch.float64, device=dev)
            Z_local = (
                torch.empty((n, 3 * sh.nd), dtype=torch.float64, device=dev)
                if sh.nd > 0
                else torch.empty((0,), dtype=torch.float64, device=dev)
            )
            W_bufs = [torch.empty((sh.no, nw), dtype=torch.float64, device=dev) for _ in range(2)]
            Vi_bufs = [torch.empty((sh.nt, 9), dtype=torch.float64, device=dev) for _ in range(2)]
            X_bufs = [sh.X.clone(), torch.empty_like(sh.X)]
            pack_dev = torch.empty((tril_elems,), dtype=wire_dtype, device=dev) if rank > 0 else None
            pack_pin = pin_bufs["pack_pins"][rank] if (pin_bufs is not None and rank > 0) else None
            rhs_pin = pin_bufs["rhs_pins"][rank] if (pin_bufs is not None and rank > 0) else None
            diag_pin = pin_bufs["diag_pins"][rank] if (pin_bufs is not None and rank > 0) else None

            worker_state.append(
                {
                    "shard": sh,
                    "ci": ci_d,
                    "pp": pp_d,
                    "S": S_local,
                    "rhs": rhs_local,
                    "diag": diag_local,
                    "cost": cost_local,
                    "Z": Z_local,
                    "W": W_bufs,
                    "Vi": Vi_bufs,
                    "X": X_bufs,
                    "pack_dev": pack_dev,
                    "pack_pin": pack_pin,
                    "rhs_pin": rhs_pin,
                    "diag_pin": diag_pin,
                }
            )

    # ランク 0 の受理/候補用ダブルバッファ（ステップ却下時に再計算なしで lambda 増加再求解するため）
    with torch.cuda.device(root_idx):
        call_fs(lib, "fs_set_device", root_idx)
        root_S_bufs = [torch.empty((n, n), dtype=torch.float64, device=root_dev) for _ in range(2)]
        root_rhs_bufs = [torch.empty((n,), dtype=torch.float64, device=root_dev) for _ in range(2)]
        root_diag_bufs = [torch.empty((n,), dtype=torch.float64, device=root_dev) for _ in range(2)]
        unpack_scratch = torch.empty((tril_elems,), dtype=wire_dtype, device=root_dev) if num_gpus > 1 else None
        host_tril_sum = pin_bufs["host_tril_sum"] if pin_bufs is not None else None
        host_rhs_sum = pin_bufs["host_rhs_sum"] if pin_bufs is not None else None
        host_diag_sum = pin_bufs["host_diag_sum"] if pin_bufs is not None else None

        fixed_list: list[int] = []
        if fix_R:
            fixed_list.extend(
                (torch.arange(N, device=root_dev)[:, None] * CAM_DOF + torch.arange(3, device=root_dev))
                .reshape(-1)
                .tolist()
            )
        if fix_k:
            fixed_list.extend([CAM_DOF * N + ni * g + 1 for g in range(G_cam)])
        if fix_f:
            fixed_list.extend([CAM_DOF * N + ni * g for g in range(G_cam)])
        fixed_t = torch.tensor(fixed_list, dtype=torch.long, device=root_dev) if fixed_list else None

    # 候補・受理カメラ状態（ランク 0 上）
    cand_cam = (R.contiguous(), c.contiguous(), intr.contiguous())
    acc_cam = cand_cam
    best_cost: float | None = None
    cur_slot = 0  # 受理済みバッファ番号 (0 or 1); 候補評価は 1 - cur_slot に書く
    cand_X_slot = 0  # 現在の候補 X が置かれているスロット
    acc_X_slot = 0
    cost_history: list[float] = []

    compute_ms = 0.0
    reduce_ms = 0.0
    solve_ms = 0.0
    update_ms = 0.0
    accepted_steps = 0
    rejected_steps = 0

    pool = ThreadPoolExecutor(max_workers=num_gpus) if num_gpus > 1 else None
    try:
        for it in range(iters + 1):
            write_slot = 1 - cur_slot
            # 1. カメラパラメータ (R, c, intr) を各ワーカーへ配信（~10-55 KB と極小）
            R_cand, c_cand, intr_cand = cand_cam
            cam_per_gpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [(R_cand, c_cand, intr_cand)]
            if num_gpus > 1:
                t_bcast = time.perf_counter()
                R_cpu = R_cand.cpu()
                c_cpu = c_cand.cpu()
                intr_cpu = intr_cand.cpu()
                cam_bytes = (
                    R_cpu.numel() * R_cpu.element_size()
                    + c_cpu.numel() * c_cpu.element_size()
                    + intr_cpu.numel() * intr_cpu.element_size()
                )
                for rank in range(1, num_gpus):
                    dev = shards[rank].device
                    cam_per_gpu.append((R_cpu.to(dev), c_cpu.to(dev), intr_cpu.to(dev)))
                bcast_ms = (time.perf_counter() - t_bcast) * 1000.0
                reduce_ms += bcast_ms
                if comm is not None:
                    comm.record(stage_label, "d2h", cam_bytes, bcast_ms * 0.2)
                    comm.record(stage_label, "h2d", cam_bytes * (num_gpus - 1), bcast_ms * 0.8)

            # 2. 全 V100 で並列にネイティブ FP64 Schur 補行列を構築
            t_comp = time.perf_counter()

            def _build_worker(rank: int) -> float:
                ws = worker_state[rank]
                sh = ws["shard"]
                Rg, cg, ig = cam_per_gpu[rank]
                S_dst = root_S_bufs[write_slot] if rank == 0 else ws["S"]
                rhs_dst = root_rhs_bufs[write_slot] if rank == 0 else ws["rhs"]
                diag_dst = root_diag_bufs[write_slot] if rank == 0 else ws["diag"]
                with torch.cuda.device(sh.device_index):
                    call_fs(lib, "fs_set_device", sh.device_index)
                    call_fs(
                        lib,
                        "fs_ba_build_fp64",
                        sh.ptr,
                        sh.img,
                        sh.xy,
                        Rg,
                        cg,
                        ig,
                        ws["ci"],
                        ws["pp"],
                        ws["X"][cand_X_slot],
                        sh.nt,
                        N,
                        n,
                        float(lam),
                        float(scale),
                        int(ba_mode),
                        S_dst,
                        rhs_dst,
                        diag_dst,
                        ws["W"][write_slot],
                        ws["Vi"][write_slot],
                        ws["cost"],
                        ws["Z"],
                        sh.nd,
                    )
                    if sh.nd > 0:
                        S_dst.addmm_(ws["Z"], ws["Z"].t(), alpha=-1.0)
                    torch.cuda.synchronize(sh.device_index)
                    return float(ws["cost"].item())

            if pool is not None:
                costs = list(pool.map(_build_worker, range(num_gpus)))
            else:
                costs = [_build_worker(0)]
            compute_ms += (time.perf_counter() - t_comp) * 1000.0

            total_cost = sum(costs)
            if comm is not None and num_gpus > 1:
                comm.record(stage_label, "d2h", (num_gpus - 1) * BYTES_PER_FLOAT64, 0.0)

            # 3. スカラー cost だけでステップ採否・収束判定を行う（却下・終了時は S 転送を 0 B に抑制）
            accepted = best_cost is None or total_cost < best_cost
            done = False
            if accepted:
                done = best_cost is not None and (best_cost - total_cost) < tol * best_cost
                cost_history.append(total_cost)
                best_cost = total_cost
                acc_cam = cand_cam
                acc_X_slot = cand_X_slot
                cur_slot = write_slot
                lam = max(lam / LM_ACCEPT_DIVISOR, LM_MIN_LAMBDA)
                accepted_steps += 1
            else:
                lam = min(lam * LM_REJECT_MULTIPLIER, LM_MAX_LAMBDA)
                rejected_steps += 1

            if done or it == iters:
                break

            # 4. ステップが受理された場合のみ、ワーカー 1..G-1 から下三角 S_g + rhs_g + diag_g を並列 D2H ->
            #    CPU 並列加算 -> GPU 0 へ 1 本だけ H2D 転送（GPU 0 側の直列 H2D ボトルネックを解消）
            if accepted and num_gpus > 1:
                t_red = time.perf_counter()

                def _pack_and_d2h(rank: int) -> None:
                    ws = worker_state[rank]
                    sh = ws["shard"]
                    with torch.cuda.device(sh.device_index):
                        call_fs(lib, "fs_set_device", sh.device_index)
                        if use_fp32_wire:
                            call_fs(lib, "fs_pack_tril_f64_to_f32", ws["S"], ws["pack_dev"], n)
                        else:
                            call_fs(lib, "fs_pack_tril_f64", ws["S"], ws["pack_dev"], n)
                        ws["pack_pin"].copy_(ws["pack_dev"], non_blocking=False)
                        ws["rhs_pin"].copy_(ws["rhs"], non_blocking=False)
                        ws["diag_pin"].copy_(ws["diag"], non_blocking=False)

                list(pool.map(_pack_and_d2h, range(1, num_gpus)))

                # ホスト側で (G-1) 枚分を 1 つの pinned バッファへ合算（GPU 0 への H2D 量を 1/(G-1) へ圧縮）
                assert host_tril_sum is not None and host_rhs_sum is not None and host_diag_sum is not None
                host_tril_sum.copy_(worker_state[1]["pack_pin"])
                host_rhs_sum.copy_(worker_state[1]["rhs_pin"])
                host_diag_sum.copy_(worker_state[1]["diag_pin"])
                for rank in range(2, num_gpus):
                    host_tril_sum.add_(worker_state[rank]["pack_pin"])
                    host_rhs_sum.add_(worker_state[rank]["rhs_pin"])
                    host_diag_sum.add_(worker_state[rank]["diag_pin"])

                with torch.cuda.device(root_idx):
                    call_fs(lib, "fs_set_device", root_idx)
                    S_acc = root_S_bufs[cur_slot]
                    rhs_acc = root_rhs_bufs[cur_slot]
                    diag_acc = root_diag_bufs[cur_slot]
                    unpack_scratch.copy_(host_tril_sum, non_blocking=False)
                    if use_fp32_wire:
                        call_fs(lib, "fs_unpack_add_tril_f32_to_f64", unpack_scratch, S_acc, n)
                    else:
                        call_fs(lib, "fs_unpack_add_tril_f64", unpack_scratch, S_acc, n)
                    rhs_acc.add_(host_rhs_sum.to(root_dev, non_blocking=False))
                    diag_acc.add_(host_diag_sum.to(root_dev, non_blocking=False))
                    torch.cuda.synchronize(root_idx)

                red_elapsed = (time.perf_counter() - t_red) * 1000.0
                reduce_ms += red_elapsed
                if comm is not None:
                    per_worker_bytes = tril_elems * wire_elem_bytes + 2 * n * BYTES_PER_FLOAT64
                    comm.record(stage_label, "d2h", per_worker_bytes * (num_gpus - 1), red_elapsed * 0.5)
                    # ホスト合算により GPU 0 への H2D は常に 1 枚分のみ
                    comm.record(stage_label, "h2d", per_worker_bytes, red_elapsed * 0.5)

            # 5. ランク 0 V100 でネイティブ FP64 Cholesky 求解
            t_sol = time.perf_counter()
            with torch.cuda.device(root_idx):
                call_fs(lib, "fs_set_device", root_idx)
                S_use = root_S_bufs[cur_slot]
                rhs_use = root_rhs_bufs[cur_slot]
                diag_use = root_diag_bufs[cur_slot]
                if fixed_t is not None:
                    # 受理済み S_use を壊さないよう、固定行・列のみコピーではなく一時マスク適用
                    # （却下再求解では同じ fixed_t なので直接 0 化しても不変）
                    S_use[fixed_t, :] = 0.0
                    S_use[:, fixed_t] = 0.0
                    S_use[fixed_t, fixed_t] = 1.0
                    rhs_use[fixed_t] = 0.0
                    diag_use[fixed_t] = 1.0
                dx_root, _ = _solve_fp64(S_use, rhs_use, diag_use, lam)
                torch.cuda.synchronize(root_idx)
            solve_ms += (time.perf_counter() - t_sol) * 1000.0

            # 6. 極小の更新ベクトル dx (n * 8 B) を全 GPU へ配信し、カメラ＆担当 3D 点を並列更新
            t_upd = time.perf_counter()
            next_X_slot = 1 - acc_X_slot
            dx_per_gpu: list[torch.Tensor] = [dx_root]
            if num_gpus > 1:
                dx_cpu = dx_root.cpu()
                for rank in range(1, num_gpus):
                    dx_per_gpu.append(dx_cpu.to(shards[rank].device))
                if comm is not None:
                    dx_bytes = n * BYTES_PER_FLOAT64
                    comm.record(stage_label, "d2h", dx_bytes, 0.0)
                    comm.record(stage_label, "h2d", dx_bytes * (num_gpus - 1), 0.0)

            R_acc, c_acc, intr_acc = acc_cam
            R_next = torch.empty_like(R_acc)
            c_next = torch.empty_like(c_acc)
            intr_next = torch.empty_like(intr_acc)

            def _update_worker(rank: int) -> None:
                ws = worker_state[rank]
                sh = ws["shard"]
                with torch.cuda.device(sh.device_index):
                    call_fs(lib, "fs_set_device", sh.device_index)
                    call_fs(
                        lib,
                        "fs_ba_update_pts_fp64",
                        sh.ptr,
                        sh.img,
                        ws["ci"],
                        sh.nt,
                        N,
                        int(ba_mode),
                        dx_per_gpu[rank],
                        ws["W"][cur_slot],
                        ws["Vi"][cur_slot],
                        ws["X"][acc_X_slot],
                        ws["X"][next_X_slot],
                    )
                    if rank == 0:
                        call_fs(
                            lib,
                            "fs_ba_update_cam_fp64",
                            N,
                            G_cam,
                            int(ba_mode),
                            dx_per_gpu[0],
                            R_acc,
                            c_acc,
                            intr_acc,
                            R_next,
                            c_next,
                            intr_next,
                        )
                    torch.cuda.synchronize(sh.device_index)

            if pool is not None:
                list(pool.map(_update_worker, range(num_gpus)))
            else:
                _update_worker(0)
            update_ms += (time.perf_counter() - t_upd) * 1000.0
            cand_cam = (R_next, c_next, intr_next)
            cand_X_slot = next_X_slot
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # 7. 各 GPU の最終 3D 点シャードをランク 0 上の元順序へ集約
    t_gather = time.perf_counter()
    with torch.cuda.device(root_idx):
        call_fs(lib, "fs_set_device", root_idx)
        X_out = torch.empty_like(X)
        for rank, ws in enumerate(worker_state):
            sh = ws["shard"]
            X_fin = ws["X"][acc_X_slot]
            if rank == 0:
                X_out[sh.global_track_indices.to(root_dev)] = X_fin
            else:
                X_fin_cpu = X_fin.cpu()
                X_out[sh.global_track_indices.to(root_dev)] = X_fin_cpu.to(root_dev)
                if comm is not None:
                    nb = X_fin_cpu.numel() * X_fin_cpu.element_size()
                    comm.record(f"{stage_label}_gather", "d2h", nb, 0.0)
                    comm.record(f"{stage_label}_gather", "h2d", nb, 0.0)
        torch.cuda.synchronize(root_idx)
    gather_ms = (time.perf_counter() - t_gather) * 1000.0

    R_fin, c_fin, intr_fin = acc_cam
    no_total = max(1, int(tr_img.shape[0]))
    final_rms = ((best_cost or 0.0) / no_total) ** 0.5
    if log is not None:
        log.append((it, final_rms, [round(v / no_total, 4) for v in cost_history]))

    stats = {
        "num_gpus": num_gpus,
        "nt": int(tr_len.shape[0]),
        "no": int(tr_img.shape[0]),
        "n_cam_vars": n,
        "iters_run": it,
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "final_cauchy_rms": round(final_rms, 5),
        "shard_setup_ms": round(shard_setup_ms, 2),
        "compute_ms": round(compute_ms, 2),
        "reduce_ms": round(reduce_ms, 2),
        "solve_ms": round(solve_ms, 2),
        "update_ms": round(update_ms, 2),
        "gather_ms": round(gather_ms, 2),
        "total_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2),
    }
    return R_fin, c_fin, intr_fin, X_out, stats
