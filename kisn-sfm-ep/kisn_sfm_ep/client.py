#!/usr/bin/env python3
"""Zero-Dependency Remote Client for kisn-sfm-ep (runs on Mac with Python 3 stdlib only).

このファイルの責務 / Responsibilities:
  - 追加 pip パッケージ一切不要（Python 3 標準ライブラリのみ）で Mac (192.168.1.7) 等から
    ローカル写真フォルダを無圧縮 zip (`ZIP_STORED`) 化して Orchestra の `kisn-sfm-ep serve` へ送信する。
  - 再構成完了後、返却された zip から `poses.json`, `transforms.json`, COLMAP `cameras.txt` /
    `images.txt` / `points3D.txt` + `sparse/0/*.bin`, `metrics.json` を `--out` へ安全に展開し、
    各ステージの V100 実行時間・通信量・GPU 温度を表示する。

使い方 / Usage:
  python3 kisn_sfm_client.py /path/to/photos --server http://192.168.100.11:18510 --n-gpus 4 --out ./sfm_out
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 名前付き定数（単位付き） / Named constants with explicit units
# ---------------------------------------------------------------------------
ALLOWED_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
DEFAULT_SERVER_URL: str = "http://127.0.0.1:18510"
DEFAULT_REQUEST_TIMEOUT_SECONDS: float = 600.0
BYTES_PER_MB: float = 1024.0 * 1024.0


def _collect_image_paths(folder: str) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Photo directory not found: {folder}")
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS)
    if len(files) < 2:
        raise ValueError(f"Need at least 2 photos (.jpg/.jpeg/.png) in {folder}, found {len(files)}")
    return files


def _build_photo_zip(files: list[Path]) -> bytes:
    """JPEG/PNG は既に圧縮済みのため ZIP_STORED で高速に無圧縮アーカイブ化する。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in files:
            zf.write(path, arcname=path.name)
    return buf.getvalue()


def _safe_unpack_zip(zip_bytes: bytes, out_dir: str) -> list[str]:
    out_root = os.path.abspath(out_dir)
    os.makedirs(out_root, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = os.path.abspath(os.path.join(out_root, info.filename))
            if not target.startswith(out_root + os.sep):
                raise ValueError(f"Unsafe zip member path rejected: {info.filename}")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as fh:
                fh.write(zf.read(info))
            extracted.append(info.filename)
    return extracted


def run_remote_reconstruct(
    *,
    images_dir: str,
    out_dir: str,
    server_url: str = DEFAULT_SERVER_URL,
    n_gpus: int = 4,
    mode: str = "fastest",
    camera_model: str = "pinhole",
    ba_precision: str = "auto",
    preset: str = "",
    auth_token: str = "",
    timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """ローカル写真フォルダをリモート Orchestra サーバへ送信し、結果を `--out` へ展開する。"""
    files = _collect_image_paths(images_dir)
    t0 = time.perf_counter()
    zip_payload = _build_photo_zip(files)
    t_pack = time.perf_counter() - t0
    upload_mb = len(zip_payload) / BYTES_PER_MB
    print(
        f"[kisn-sfm-client] Packed {len(files)} photos ({upload_mb:.2f} MB) in {t_pack:.3f}s -> {server_url}",
        flush=True,
    )

    query: dict[str, str] = {
        "n_gpus": str(n_gpus),
        "mode": mode,
        "camera_model": camera_model,
        "ba_precision": ba_precision,
    }
    if preset:
        query["preset"] = preset

    endpoint = f"{server_url.rstrip('/')}/v1/sfm/reconstruct?{urllib.parse.urlencode(query)}"
    headers = {
        "Content-Type": "application/zip",
        "Content-Length": str(len(zip_payload)),
    }
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    req = urllib.request.Request(endpoint, data=zip_payload, headers=headers, method="POST")
    t_req0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            resp_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Server returned HTTP {exc.code}: {body}") from exc
    t_roundtrip = time.perf_counter() - t_req0

    extracted = _safe_unpack_zip(resp_bytes, out_dir)
    metrics_path = os.path.join(out_dir, "metrics.json")
    metrics: dict[str, Any] = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as fh:
            metrics = json.load(fh)

    metrics["client_pack_s"] = round(t_pack, 4)
    metrics["client_roundtrip_s"] = round(t_roundtrip, 4)
    metrics["client_upload_mb"] = round(upload_mb, 3)
    metrics["client_download_mb"] = round(len(resp_bytes) / BYTES_PER_MB, 3)
    metrics["extracted_files"] = extracted

    # 分かりやすい進捗・タイミング・温度サマリを表示
    temps = metrics.get("safety_after", {}).get("cool_v100_temps_c", {})
    comm_mb = metrics.get("comm", {}).get("total_mb", 0.0)
    print(
        f"[kisn-sfm-client] DONE in {t_roundtrip:.3f}s round-trip "
        f"(server compute={metrics.get('total_compute_s')}s, sfm={metrics.get('sfm_s')}s, "
        f"inter-GPU={comm_mb} MB)",
        flush=True,
    )
    print(
        f"[kisn-sfm-client] Registered={metrics.get('n_registered')}/{metrics.get('num_images')}, "
        f"3D points={metrics.get('n_points3d')}, median reproj={metrics.get('median_reproj_px')} px",
        flush=True,
    )
    print(f"[kisn-sfm-client] Per-stage s: {metrics.get('stages_s')}", flush=True)
    print(
        f"[kisn-sfm-client] V100 GPUs used={metrics.get('selected_pci_gpus')}, "
        f"temps_C={temps}, GPU5_MiB={metrics.get('safety_after', {}).get('gpu5_used_mib')}",
        flush=True,
    )
    print(f"[kisn-sfm-client] Unpacked {len(extracted)} files to {os.path.abspath(out_dir)}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kisn-sfm-client",
        description="Zero-dependency Mac/Linux client for remote Orchestra Multi-V100 FlashSfM",
    )
    ap.add_argument("images", help="Local directory containing .jpg/.jpeg/.png photos")
    ap.add_argument("--server", default=DEFAULT_SERVER_URL, help="Remote server URL (e.g. http://192.168.100.11:18510)")
    ap.add_argument("--n-gpus", type=int, default=4, help="Number of cool V100 GPUs to borrow (default: 4)")
    ap.add_argument("--preset", default="", help="Optional server preset override (e.g. v100_4, v100_only)")
    ap.add_argument("--mode", default="fastest", choices=["fastest", "fine"])
    ap.add_argument("--camera-model", default="pinhole", choices=["pinhole", "simple_radial"])
    ap.add_argument("--ba-precision", default="auto", choices=["auto", "fp64", "fp32"])
    ap.add_argument("--auth-token", default=os.environ.get("KISN_SFM_AUTH_TOKEN", ""))
    ap.add_argument("--out", required=True, help="Local output directory for transforms.json + COLMAP sparse outputs")
    ap.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_SECONDS)
    args = ap.parse_args(argv)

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


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
