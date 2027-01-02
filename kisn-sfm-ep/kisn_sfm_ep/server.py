"""Idle-Power-Friendly HTTP Compute Server for Remote Multi-V100 FlashSfM (`serve`).

このファイルの責務 / Responsibilities:
  - Mac クライアント (例: 192.168.1.7) から送信された写真アーカイブ (zip / tar / multipart) を
    受け取り、Orchestra のクール V100 群 (例: 4x V100 `0,1,2,3`, GPU 5 は厳格除外) で
    並列 SfM 再構成を実行し、`poses.json` / `transforms.json` / COLMAP `*.txt` + `sparse/0/*.bin` /
    `metrics.json` を含む zip を返す。
  - セキュリティ既定値: デフォルト待受 `127.0.0.1:18510` (`--host 0.0.0.0` 明示で外部公開)、
    任意 `--auth-token` (Bearer / `X-Auth-Token`)、最大アップロード容量制限 (`--max-upload-mb`,
    既定 `2048` MB)、アーカイブ展開時のパストラバーサル防止。
  - アイドル電力最適化 (`--idle-release-sec`, 既定 `60` 秒):
    HTTP サーバ本体は CUDA を一切初期化せず、ジョブ到着時のみ選定 GPU だけを見せた
    ワーカーサブプロセスを起動する。`idle_release_sec` 経過後にワーカーを終了し、
    全 V100 の CUDA プライマリコンテキストを閉じて `36 W @ 1312 MHz -> 19 W @ 135 MHz (0 MiB)`
    へ戻す。
"""

from __future__ import annotations

import hmac
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import zipfile
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .benchmark import check_system_safety
from .topology import (
    DEFAULT_MAX_IDLE_TEMP_C,
    DEFAULT_MIN_FREE_MIB,
    SfMEngineConfig,
    build_sfm_parallel_plan,
    preview_all_presets,
)

# ---------------------------------------------------------------------------
# 名前付き定数（単位付き） / Named constants with explicit units
# ---------------------------------------------------------------------------
DEFAULT_SERVER_HOST: str = "127.0.0.1"
DEFAULT_SERVER_PORT: int = 18510
DEFAULT_MAX_UPLOAD_MB: int = 2048
DEFAULT_IDLE_RELEASE_SECONDS: float = 60.0
BYTES_PER_MB: int = 1024 * 1024
STREAM_CHUNK_BYTES: int = 1024 * 1024
WATCHDOG_POLL_SECONDS: float = 2.0
WORKER_READY_TIMEOUT_SECONDS: float = 60.0
ALLOWED_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png")

# 常駐ワーカーサブプロセス本体（stdin で 1 行 JSON ジョブを受け、stdout で 1 行 JSON 結果を返す）
_PERSISTENT_WORKER_CODE = r"""
import gc, json, os, sys, time
import torch

init_cfg = json.loads(sys.argv[1])
sys.path.insert(0, init_cfg["pkg_parent"])
sys.path.insert(0, init_cfg["flashsfm_root"])

from flashsfm.io import Images
from flashsfm.export import write_colmap
from kisn_sfm_ep.engine import run_parallel_sfm
from kisn_sfm_ep.export_formats import export_all_formats

logical_devs = list(range(init_cfg["num_gpus"]))
# 起動確認シグナルを返す
print(json.dumps({"event": "ready", "num_gpus": len(logical_devs)}), flush=True)

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "shutdown":
        break
    try:
        gc.collect()
        torch._C._host_emptyCache()
        for d in logical_devs:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(d)
                torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        im = Images(req["images_dir"])
        im.wait()
        t_decode = time.perf_counter() - t0

        sfm_kw = {}
        if req.get("camera_model") == "simple_radial":
            sfm_kw.update(opt_k=True, aspect=False)
        if req.get("mode") == "fine":
            sfm_kw.update(K=8192, KM=4096, KW=8192)

        res = run_parallel_sfm(
            im,
            logical_devs,
            flashsfm_root=init_cfg["flashsfm_root"],
            enable_distributed_vote=len(logical_devs) > 1,
            enable_distributed_ba=len(logical_devs) > 1,
            ba_precision=req.get("ba_precision", init_cfg["ba_precision"]),
            locality_pair_sharding=True,
            **sfm_kw,
        )
        t_export0 = time.perf_counter()
        export_all_formats(res, req["out_dir"], write_colmap_bin_fn=write_colmap)
        t_export = time.perf_counter() - t_export0
        peak_vram_gb = [round(torch.cuda.max_memory_allocated(d) / 1e9, 3) for d in logical_devs]

        metrics = {
            "status": "ok",
            "num_images": len(im.names),
            "n_registered": int(res.reg.sum()),
            "n_points3d": int(res.X.shape[0]),
            "n_observations": int(res.tracks.no),
            "median_reproj_px": res.log.get("median_reproj_px"),
            "mean_reproj_px": res.log.get("mean_reproj_px"),
            "decode_s": round(t_decode, 4),
            "sfm_s": round(res.T["sfm_total"], 4),
            "export_s": round(t_export, 4),
            "total_compute_s": round(t_decode + res.T["sfm_total"] + t_export, 4),
            "stages_s": {k: round(v, 4) for k, v in res.T.items()},
            "comm": res.comm,
            "ba_stats": res.ba_stats,
            "peak_vram_gb_per_gpu": peak_vram_gb,
        }
        print(json.dumps(metrics), flush=True)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}), flush=True)
"""


class IdleReleaseWorkerManager:
    """要求 GPU 構成ごとのワーカーサブプロセスを管理し、アイドル時に CUDA コンテキストを解放する。

    所有権と同期 / Ownership & Synchronization:
      `_lock` がワーカーの生成・ジョブ送信・アイドル解放を直列化し、
      GPU 競合や二重解放（use-after-kill）を防ぐ。
    """

    def __init__(
        self,
        *,
        flashsfm_root: str,
        default_preset: str = "v100_4",
        gpu_pool: list[int] | None = None,
        exclude_pci_indices: list[int] | None = None,
        exclude_pci_bus_ids: list[str] | None = None,
        max_idle_temp_c: int = DEFAULT_MAX_IDLE_TEMP_C,
        idle_release_sec: float = DEFAULT_IDLE_RELEASE_SECONDS,
    ) -> None:
        self.flashsfm_root = os.path.abspath(flashsfm_root)
        self.pkg_parent = str(Path(__file__).resolve().parent.parent)
        self.default_preset = default_preset
        self.gpu_pool = gpu_pool
        self.exclude_pci_indices = list(exclude_pci_indices or [])
        self.exclude_pci_bus_ids = list(exclude_pci_bus_ids or [])
        self.max_idle_temp_c = max_idle_temp_c
        self.idle_release_sec = float(idle_release_sec)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active_key: tuple[int, ...] | None = None
        self._active_plan_dict: dict[str, Any] | None = None
        self._last_used_monotonic: float = 0.0
        self._busy: bool = False
        self._stop_event = threading.Event()
        self._watchdog = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(WATCHDOG_POLL_SECONDS):
            with self._lock:
                if (
                    self._proc is not None
                    and not self._busy
                    and self.idle_release_sec > 0
                    and (time.monotonic() - self._last_used_monotonic) >= self.idle_release_sec
                ):
                    self._terminate_locked()

    def _terminate_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=5.0)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
            except Exception:
                pass
        finally:
            self._proc = None
            self._active_key = None
            self._active_plan_dict = None

    def close(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._terminate_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            idle_for = round(time.monotonic() - self._last_used_monotonic, 1) if alive and not self._busy else 0.0
            return {
                "worker_alive": alive,
                "busy": self._busy,
                "active_pci_gpus": list(self._active_key) if (alive and self._active_key) else [],
                "idle_for_sec": idle_for,
                "idle_release_sec": self.idle_release_sec,
            }

    def run_job(
        self,
        *,
        images_dir: str,
        out_dir: str,
        n_gpus: int | None = None,
        preset: str | None = None,
        mode: str = "fastest",
        camera_model: str = "pinhole",
        ba_precision: str = "auto",
    ) -> dict[str, Any]:
        with self._lock:
            self._busy = True
            try:
                use_preset = preset or self.default_preset
                # 既に同一構成のワーカーが稼働中なら既存選定を維持し、新規起動時のみ再探索
                plan = build_sfm_parallel_plan(
                    SfMEngineConfig(
                        preset=use_preset,  # type: ignore[arg-type]
                        gpu_indices=self.gpu_pool,
                        exclude_pci_indices=self.exclude_pci_indices,
                        exclude_pci_bus_ids=self.exclude_pci_bus_ids,
                        min_free_mib=DEFAULT_MIN_FREE_MIB,
                        max_idle_temp_c=self.max_idle_temp_c if self._proc is None else 70,
                        ba_precision=ba_precision,  # type: ignore[arg-type]
                    )
                )
                chosen_gpus = plan.selected_gpus[:n_gpus] if (n_gpus and n_gpus > 0) else plan.selected_gpus
                chosen_pci = tuple(g.pci_index for g in chosen_gpus)
                chosen_vis = (
                    ",".join(g.uuid for g in chosen_gpus)
                    if all(g.uuid for g in chosen_gpus)
                    else ",".join(str(i) for i in chosen_pci)
                )
                if not chosen_pci:
                    raise RuntimeError("No healthy GPUs matched the request.")

                if self._proc is None or self._proc.poll() is not None or self._active_key != chosen_pci:
                    self._terminate_locked()
                    env = os.environ.copy()
                    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                    env["CUDA_VISIBLE_DEVICES"] = chosen_vis
                    init_cfg = {
                        "pkg_parent": self.pkg_parent,
                        "flashsfm_root": self.flashsfm_root,
                        "num_gpus": len(chosen_pci),
                        "ba_precision": plan.ba_precision,
                    }
                    self._proc = subprocess.Popen(
                        [sys.executable, "-c", _PERSISTENT_WORKER_CODE, json.dumps(init_cfg)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        text=True,
                        bufsize=1,
                    )
                    assert self._proc.stdout is not None
                    ready_line = self._proc.stdout.readline()
                    if not ready_line:
                        err_txt = self._proc.stderr.read() if self._proc.stderr else ""
                        self._terminate_locked()
                        raise RuntimeError(f"Worker failed to start: {err_txt}")
                    ready_msg = json.loads(ready_line)
                    if ready_msg.get("event") != "ready":
                        self._terminate_locked()
                        raise RuntimeError(f"Unexpected worker ready payload: {ready_msg}")
                    self._active_key = chosen_pci
                    self._active_plan_dict = plan.to_dict()

                req_payload = {
                    "images_dir": images_dir,
                    "out_dir": out_dir,
                    "mode": mode,
                    "camera_model": camera_model,
                    "ba_precision": plan.ba_precision if ba_precision == "auto" else ba_precision,
                }
                assert self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps(req_payload) + "\n")
                self._proc.stdin.flush()
                resp_line = self._proc.stdout.readline()
                if not resp_line:
                    err_txt = self._proc.stderr.read() if self._proc.stderr else ""
                    self._terminate_locked()
                    raise RuntimeError(f"Worker crashed during reconstruction: {err_txt}")
                metrics = json.loads(resp_line)
                if metrics.get("status") != "ok":
                    raise RuntimeError(metrics.get("error", "Unknown worker error"))
                metrics["selected_pci_gpus"] = list(chosen_pci)
                metrics["safety_after"] = check_system_safety()
                self._last_used_monotonic = time.monotonic()
                return metrics
            finally:
                self._busy = False
                self._last_used_monotonic = time.monotonic()


def _safe_extract_images_from_archive(raw_bytes: bytes, content_type: str, dst_dir: str) -> tuple[int, dict[str, str]]:
    """アップロードされた zip / tar / multipart ボディから安全に画像ファイルだけを抽出する。"""
    params: dict[str, str] = {}
    count = 0

    def _save_image(name: str, data: bytes) -> None:
        nonlocal count
        base = os.path.basename(name.replace("\\", "/"))
        if not base or base.startswith(".") or not base.lower().endswith(ALLOWED_IMAGE_EXTS):
            return
        # 同名衝突を防ぎつつ安全な単一階層ファイル名で保存
        target = os.path.join(dst_dir, base)
        if os.path.exists(target):
            stem, ext = os.path.splitext(base)
            target = os.path.join(dst_dir, f"{stem}_{count:05d}{ext}")
        with open(target, "wb") as fh:
            fh.write(data)
        count += 1

    ct_low = (content_type or "").lower()
    if "multipart/form-data" in ct_low:
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        msg = BytesParser(policy=email_policy).parsebytes(header + raw_bytes)
        for part in msg.iter_parts():
            fname = part.get_filename()
            field_name = part.get_param("name", header="content-disposition") or ""
            payload = part.get_payload(decode=True) or b""
            if fname:
                if fname.lower().endswith(".zip"):
                    c_sub, _ = _safe_extract_images_from_archive(payload, "application/zip", dst_dir)
                    count += c_sub
                elif fname.lower().endswith((".tar", ".tar.gz", ".tgz")):
                    c_sub, _ = _safe_extract_images_from_archive(payload, "application/x-tar", dst_dir)
                    count += c_sub
                else:
                    _save_image(fname, payload)
            elif field_name:
                params[field_name] = payload.decode("utf-8", errors="ignore").strip()
        return count, params

    # Zip 判定（マジックバイト PK\x03\x04）
    if raw_bytes[:4] == b"PK\x03\x04" or "zip" in ct_low:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                _save_image(info.filename, zf.read(info))
        return count, params

    # Tar 判定
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fobj = tf.extractfile(member)
            if fobj is not None:
                _save_image(member.name, fobj.read())
    return count, params


def _pack_directory_to_zip_bytes(src_dir: str) -> bytes:
    """出力ディレクトリ配下の全ファイルを zip バイト列へ梱包する。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src_dir):
            for fname in sorted(files):
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, src_dir)
                zf.write(full_path, arcname=rel_path)
    return buf.getvalue()


def run_sfm_http_server(
    *,
    host: str = DEFAULT_SERVER_HOST,
    port: int = DEFAULT_SERVER_PORT,
    auth_token: str = "",
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB,
    idle_release_sec: float = DEFAULT_IDLE_RELEASE_SECONDS,
    flashsfm_root: str = "/mnt/nvme0/flashsfm_v100_work/FlashSfM",
    default_preset: str = "v100_4",
    gpu_pool: list[int] | None = None,
    exclude_pci_indices: list[int] | None = None,
    exclude_pci_bus_ids: list[str] | None = None,
    max_idle_temp_c: int = DEFAULT_MAX_IDLE_TEMP_C,
) -> None:
    """Orchestra マルチ V100 SfM HTTP コンピュートサーバを起動する。"""
    max_upload_bytes = max_upload_mb * BYTES_PER_MB
    manager = IdleReleaseWorkerManager(
        flashsfm_root=flashsfm_root,
        default_preset=default_preset,
        gpu_pool=gpu_pool,
        exclude_pci_indices=exclude_pci_indices,
        exclude_pci_bus_ids=exclude_pci_bus_ids,
        max_idle_temp_c=max_idle_temp_c,
        idle_release_sec=idle_release_sec,
    )

    class SfMRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            hdr_auth = self.headers.get("Authorization", "")
            hdr_tok = self.headers.get("X-Auth-Token", "")
            supplied = hdr_auth[7:].strip() if hdr_auth.lower().startswith("bearer ") else hdr_tok.strip()
            if hmac.compare_digest(supplied, auth_token):
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized: missing or invalid auth token"})
            return False

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "kisn-sfm-ep",
                        "worker": manager.status(),
                        "safety": check_system_safety(),
                    },
                )
                return
            if not self._check_auth():
                return
            if parsed.path == "/v1/topology":
                topo = preview_all_presets(
                    exclude_pci_indices=exclude_pci_indices,
                    exclude_pci_bus_ids=exclude_pci_bus_ids,
                    max_idle_temp_c=max_idle_temp_c,
                )
                topo["worker"] = manager.status()
                topo["safety"] = check_system_safety()
                self._send_json(HTTPStatus.OK, topo)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/v1/sfm/reconstruct":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})
                return
            if not self._check_auth():
                return

            content_len_raw = self.headers.get("Content-Length")
            if content_len_raw is None or not content_len_raw.isdigit():
                self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length header is required"})
                return
            content_len = int(content_len_raw)
            if content_len > max_upload_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Upload {content_len / BYTES_PER_MB:.1f} MB exceeds limit {max_upload_mb} MB"},
                )
                return

            t_recv0 = time.perf_counter()
            chunks: list[bytes] = []
            remaining = content_len
            while remaining > 0:
                chunk = self.rfile.read(min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw_body = b"".join(chunks)
            recv_s = time.perf_counter() - t_recv0

            qs = urllib.parse.parse_qs(parsed.query)
            qget = lambda k, default="": qs.get(k, [default])[0]

            tmp_root = tempfile.mkdtemp(prefix="kisn_sfm_job_")
            try:
                img_dir = os.path.join(tmp_root, "images")
                out_dir = os.path.join(tmp_root, "out")
                os.makedirs(img_dir, exist_ok=True)
                os.makedirs(out_dir, exist_ok=True)

                n_imgs, form_params = _safe_extract_images_from_archive(
                    raw_body, self.headers.get("Content-Type", ""), img_dir
                )
                if n_imgs < 2:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Expected >= 2 images, got {n_imgs}"})
                    return

                n_gpus_str = form_params.get("n_gpus") or qget("n_gpus", "4")
                n_gpus = int(n_gpus_str) if n_gpus_str.isdigit() else 4
                mode = (form_params.get("mode") or qget("mode", "fastest")).strip().lower()
                camera_model = (form_params.get("camera_model") or qget("camera_model", "pinhole")).strip().lower()
                ba_precision = (form_params.get("ba_precision") or qget("ba_precision", "auto")).strip().lower()
                preset = (form_params.get("preset") or qget("preset", "")).strip() or None

                metrics = manager.run_job(
                    images_dir=img_dir,
                    out_dir=out_dir,
                    n_gpus=n_gpus,
                    preset=preset,
                    mode=mode,
                    camera_model=camera_model,
                    ba_precision=ba_precision,
                )
                metrics["server_upload_mb"] = round(len(raw_body) / BYTES_PER_MB, 3)
                metrics["server_recv_s"] = round(recv_s, 4)

                with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
                    json.dump(metrics, fh, indent=2)

                resp_zip = _pack_directory_to_zip_bytes(out_dir)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(resp_zip)))
                self.send_header("X-Kisn-SfM-Registered", str(metrics["n_registered"]))
                self.send_header("X-Kisn-SfM-Compute-Sec", str(metrics["total_compute_s"]))
                self.end_headers()
                self.wfile.write(resp_zip)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            finally:
                shutil.rmtree(tmp_root, ignore_errors=True)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[kisn-sfm-ep serve] {self.address_string()} - {fmt % args}\n")

    httpd = ThreadingHTTPServer((host, port), SfMRequestHandler)
    print(
        f"[kisn-sfm-ep serve] Listening on http://{host}:{port} "
        f"(preset={default_preset}, max_upload_mb={max_upload_mb}, idle_release_sec={idle_release_sec}, "
        f"auth={'enabled' if auth_token else 'disabled'})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        manager.close()
