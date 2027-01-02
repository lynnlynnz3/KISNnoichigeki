"""Command-line interface for kisn-sfm-ep (topology | bench | reconstruct).

このファイルの責務 / Responsibilities:
  - `python3 -m kisn_sfm_ep topology`: PCI_BUS_ID 自動認識・ECC/温度フィルタ・プリセット一覧表示
  - `python3 -m kisn_sfm_ep reconstruct`: 実写真フォルダに対するマルチ GPU FlashSfM 再構成 + COLMAP 出力
  - `python3 -m kisn_sfm_ep bench`: 1x -> 2x -> 4x -> 8x スケーリング・通信量・精度一致・安全検査ベンチマーク
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .topology import (
    DEFAULT_MAX_IDLE_TEMP_C,
    DEFAULT_MIN_FREE_MIB,
    SfMEngineConfig,
    build_sfm_parallel_plan,
    preview_all_presets,
)


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw or raw.strip().lower() == "auto":
        return None
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip().isdigit()]


def _parse_str_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _cmd_topology(args: argparse.Namespace) -> int:
    report = preview_all_presets(
        exclude_pci_indices=_parse_int_list(args.exclude_gpus) or [],
        exclude_pci_bus_ids=_parse_str_list(args.exclude_bus_ids),
        max_idle_temp_c=args.max_idle_temp_c,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    # 安全のため CUDA 初期化前に PCI_BUS_ID と健全性フィルタを確定する
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    cfg = SfMEngineConfig(
        preset=args.preset,
        gpu_indices=_parse_int_list(args.gpus),
        exclude_pci_indices=_parse_int_list(args.exclude_gpus) or [],
        exclude_pci_bus_ids=_parse_str_list(args.exclude_bus_ids),
        min_free_mib=args.min_free_mib,
        max_idle_temp_c=args.max_idle_temp_c,
        ba_precision=args.ba_precision,
        enable_distributed_ba=not args.no_dist_ba,
        enable_distributed_vote=not args.no_dist_vote,
        locality_pair_sharding=not args.no_locality_sharding,
    )
    plan = build_sfm_parallel_plan(cfg)
    # 重要: torch を import する前に CUDA_VISIBLE_DEVICES を選定 GPU だけへ限定し、
    # 除外 GPU（例: サーマル異常の GPU 5）が一切 0 MiB のまま触られないことを保証する。
    os.environ["CUDA_VISIBLE_DEVICES"] = plan.cuda_visible_devices_uuid

    import torch

    from .engine import run_parallel_sfm

    sys.path.insert(0, os.path.abspath(args.flashsfm_root))
    from flashsfm.export import write_colmap
    from flashsfm.io import Images

    logical_devs = list(range(len(plan.selected_gpus)))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    imgs = Images(args.images)
    imgs.wait()
    t_decode = time.perf_counter() - t0

    sfm_kw: dict[str, Any] = {}
    if args.camera_model == "simple_radial":
        sfm_kw.update(opt_k=True, aspect=False)
    if args.fine:
        sfm_kw.update(K=8192, KM=4096, KW=8192)

    res = run_parallel_sfm(
        imgs,
        logical_devs,
        flashsfm_root=args.flashsfm_root,
        enable_distributed_vote=plan.enable_distributed_vote,
        enable_distributed_ba=plan.enable_distributed_ba,
        ba_precision=plan.ba_precision,
        locality_pair_sharding=plan.locality_pair_sharding,
        **sfm_kw,
    )
    if args.out_colmap:
        write_colmap(res, args.out_colmap)

    summary = {
        "plan": plan.to_dict(),
        "images_dir": os.path.abspath(args.images),
        "num_images": len(imgs.names),
        "decode_s": round(t_decode, 4),
        "sfm_s": round(res.T["sfm_total"], 4),
        "total_s": round(t_decode + res.T["sfm_total"], 4),
        "stage_times_s": {k: round(v, 4) for k, v in res.T.items()},
        "n_registered": int(res.reg.sum()),
        "n_points3d": int(res.X.shape[0]),
        "median_reproj_px": res.log.get("median_reproj_px"),
        "mean_reproj_px": res.log.get("mean_reproj_px"),
        "comm": res.comm,
        "ba_stats": res.ba_stats,
    }
    txt = json.dumps(summary, indent=2, ensure_ascii=False)
    print(txt)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .benchmark import run_scaling_benchmark_suite

    res = run_scaling_benchmark_suite(
        scene_dir=args.images,
        gt_images_bin=args.gt_images_bin or None,
        gpu_pool=_parse_int_list(args.gpus),
        preset=args.preset,
        gpu_counts=[int(x) for x in args.gpu_counts.split(",") if x.strip().isdigit()],
        exclude_pci_indices=_parse_int_list(args.exclude_gpus) or [],
        exclude_pci_bus_ids=_parse_str_list(args.exclude_bus_ids),
        max_idle_temp_c=args.max_idle_temp_c,
        flashsfm_root=args.flashsfm_root,
        camera_model=args.camera_model,
        ba_precision=args.ba_precision,
        repeats=args.repeats,
        fine=args.fine,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    print(txt)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import run_sfm_http_server

    run_sfm_http_server(
        host=args.host,
        port=args.port,
        auth_token=args.auth_token,
        max_upload_mb=args.max_upload_mb,
        idle_release_sec=args.idle_release_sec,
        flashsfm_root=args.flashsfm_root,
        default_preset=args.preset,
        gpu_pool=_parse_int_list(args.gpus),
        exclude_pci_indices=_parse_int_list(args.exclude_gpus) or [],
        exclude_pci_bus_ids=_parse_str_list(args.exclude_bus_ids),
        max_idle_temp_c=args.max_idle_temp_c,
    )
    return 0


def _cmd_client(args: argparse.Namespace) -> int:
    from .client import run_remote_reconstruct

    run_remote_reconstruct(
        images_dir=args.images,
        out_dir=args.out,
        server_url=args.server,
        n_gpus=args.n_gpus,
        mode=args.mode,
        camera_model=args.camera_model,
        ba_precision=args.ba_precision,
        preset=args.preset,
        auth_token=args.auth_token,
        timeout_sec=args.timeout,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kisn-sfm-ep",
        description="Low-Communication Expert-Parallel Multi-GPU FlashSfM Engine for Volta V100 & OCuLink Clusters",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # topology
    p_top = sub.add_parser("topology", help="Detect GPUs in PCI_BUS_ID order and preview safe presets")
    p_top.add_argument("--exclude-gpus", default="")
    p_top.add_argument("--exclude-bus-ids", default="")
    p_top.add_argument("--max-idle-temp-c", type=int, default=DEFAULT_MAX_IDLE_TEMP_C)

    # reconstruct
    p_rec = sub.add_parser("reconstruct", help="Run multi-GPU parallel FlashSfM on an image folder")
    p_rec.add_argument("images", help="Path to folder containing input photos")
    p_rec.add_argument("--preset", default="auto", choices=["auto", "v100_only", "v100_4", "max_speed", "custom"])
    p_rec.add_argument("--gpus", default="auto", help="Comma-separated PCI GPU indices or 'auto'")
    p_rec.add_argument("--exclude-gpus", default="")
    p_rec.add_argument("--exclude-bus-ids", default="")
    p_rec.add_argument("--min-free-mib", type=int, default=DEFAULT_MIN_FREE_MIB)
    p_rec.add_argument("--max-idle-temp-c", type=int, default=DEFAULT_MAX_IDLE_TEMP_C)
    p_rec.add_argument("--ba-precision", default="auto", choices=["auto", "fp64", "fp32"])
    p_rec.add_argument("--camera-model", default="pinhole", choices=["pinhole", "simple_radial"])
    p_rec.add_argument("--fine", action="store_true")
    p_rec.add_argument("--no-dist-ba", action="store_true")
    p_rec.add_argument("--no-dist-vote", action="store_true")
    p_rec.add_argument("--no-locality-sharding", action="store_true")
    p_rec.add_argument("--flashsfm-root", default="/mnt/nvme0/flashsfm_v100_work/FlashSfM")
    p_rec.add_argument("--out-colmap", default="")
    p_rec.add_argument("--out-json", default="")

    # bench
    p_b = sub.add_parser("bench", help="Run isolated 1x/2x/4x/8x scaling + parity + safety benchmark")
    p_b.add_argument("images", help="Path to folder containing input photos")
    p_b.add_argument("--gt-images-bin", default="", help="Optional COLMAP ground-truth images.bin")
    p_b.add_argument("--preset", default="v100_only", choices=["auto", "v100_only", "v100_4", "max_speed", "custom"])
    p_b.add_argument("--gpus", default="auto", help="Comma-separated PCI GPU pool or 'auto'")
    p_b.add_argument("--gpu-counts", default="1,2,4,8", help="Scaling counts to benchmark")
    p_b.add_argument("--exclude-gpus", default="")
    p_b.add_argument("--exclude-bus-ids", default="")
    p_b.add_argument("--max-idle-temp-c", type=int, default=DEFAULT_MAX_IDLE_TEMP_C)
    p_b.add_argument("--ba-precision", default="fp64", choices=["auto", "fp64", "fp32"])
    p_b.add_argument("--camera-model", default="pinhole", choices=["pinhole", "simple_radial"])
    p_b.add_argument("--repeats", type=int, default=3)
    p_b.add_argument("--fine", action="store_true")
    p_b.add_argument("--flashsfm-root", default="/mnt/nvme0/flashsfm_v100_work/FlashSfM")
    p_b.add_argument("--out-json", default="")

    # serve
    p_srv = sub.add_parser("serve", help="Launch idle-power-friendly HTTP compute server on Orchestra")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1; use 0.0.0.0 to expose on LAN)")
    p_srv.add_argument("--port", type=int, default=18510)
    p_srv.add_argument("--auth-token", default=os.environ.get("KISN_SFM_AUTH_TOKEN", ""))
    p_srv.add_argument("--max-upload-mb", type=int, default=2048)
    p_srv.add_argument("--idle-release-sec", type=float, default=60.0)
    p_srv.add_argument("--preset", default="v100_4", choices=["auto", "v100_only", "v100_4", "max_speed", "custom"])
    p_srv.add_argument("--gpus", default="auto")
    p_srv.add_argument("--exclude-gpus", default="")
    p_srv.add_argument("--exclude-bus-ids", default="")
    p_srv.add_argument("--max-idle-temp-c", type=int, default=DEFAULT_MAX_IDLE_TEMP_C)
    p_srv.add_argument("--flashsfm-root", default="/mnt/nvme0/flashsfm_v100_work/FlashSfM")

    # client
    p_cli = sub.add_parser("client", help="Send local photo folder to remote Orchestra HTTP server")
    p_cli.add_argument("images", help="Local folder containing .jpg/.jpeg/.png photos")
    p_cli.add_argument("--server", default="http://127.0.0.1:18510")
    p_cli.add_argument("--n-gpus", type=int, default=4)
    p_cli.add_argument("--preset", default="")
    p_cli.add_argument("--mode", default="fastest", choices=["fastest", "fine"])
    p_cli.add_argument("--camera-model", default="pinhole", choices=["pinhole", "simple_radial"])
    p_cli.add_argument("--ba-precision", default="auto", choices=["auto", "fp64", "fp32"])
    p_cli.add_argument("--auth-token", default=os.environ.get("KISN_SFM_AUTH_TOKEN", ""))
    p_cli.add_argument("--out", required=True)
    p_cli.add_argument("--timeout", type=float, default=600.0)

    args = ap.parse_args(argv)
    if args.cmd == "topology":
        return _cmd_topology(args)
    if args.cmd == "reconstruct":
        return _cmd_reconstruct(args)
    if args.cmd == "bench":
        return _cmd_bench(args)
    if args.cmd == "serve":
        return _cmd_serve(args)
    if args.cmd == "client":
        return _cmd_client(args)
    return 1
