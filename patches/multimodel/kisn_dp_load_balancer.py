#!/usr/bin/env python3
"""KISNnoichigeki — Least-Inflight Data-Parallel Load Balancer for Multi-Replica llama-server.

責務（Responsibilities）:
  - 同一モデルの複数レプリカ（例: 静穏 2x V100 x 3 レプリカ = :18326, :18327, :18328）を
    単一の OpenAI 互換ポート（:18325）の背後に束ね、最小同時実行数（Least-Inflight）＋
    ラウンドロビンタイブレークでリクエストを均等分散する。
  - 1 ユーザーの Parallel-SoT（6〜16 セクション並列）やマルチユーザー同時リクエストを
    独立した GPU ペアへ完全分散し、1 プロセスあたりの MTP 逐次ドラフト上限（~145 tok/s）を突破する。
  - SSE ストリーミング応答および非ストリーミング JSON 応答の双方をそのまま透過転送する。

ここでは扱わないこと（Out of Scope）:
  - モデル切替や弾性アリーナ管理（それは GB10 側の kisn_multimodel_router.py の責務）。
  - TLS 終端・認証（LAN 内ローカル運用前提）。
"""
from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import sys
import threading
import time
import urllib.parse

DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 18325
DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 600.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 2.0
STREAM_CHUNK_BYTES = 4096


@dataclass
class ReplicaNode:
    """1 つのデータ並列レプリカ上流（例: 2x V100 上の llama-server）。"""

    url: str
    host: str
    port: int
    active_requests: int = 0
    total_requests: int = 0
    error_count: int = 0


class LeastInflightPool:
    """レプリカ群の同時実行数をロック保護下で管理し、最も空いているノードを払い出す。"""

    def __init__(self, upstream_urls: list[str]) -> None:
        if not upstream_urls:
            raise ValueError("At least one upstream replica URL is required")
        self.nodes: list[ReplicaNode] = []
        for url in upstream_urls:
            parsed = urllib.parse.urlsplit(url)
            self.nodes.append(
                ReplicaNode(
                    url=url,
                    host=parsed.hostname or "127.0.0.1",
                    port=parsed.port or 80,
                )
            )
        # 複数スレッドからの active_requests 更新とラウンドロビン指標の競合を防ぐロック
        self._lock = threading.Lock()
        self._rr_cursor = 0

    def acquire(self) -> ReplicaNode:
        """active_requests が最小のレプリカを選択し、カウンタをインクリメントして返す。"""
        with self._lock:
            n = len(self.nodes)
            best_idx = self._rr_cursor % n
            best_active = self.nodes[best_idx].active_requests
            for offset in range(1, n):
                idx = (self._rr_cursor + offset) % n
                if self.nodes[idx].active_requests < best_active:
                    best_idx = idx
                    best_active = self.nodes[idx].active_requests
            node = self.nodes[best_idx]
            node.active_requests += 1
            node.total_requests += 1
            self._rr_cursor = (best_idx + 1) % n
            return node

    def release(self, node: ReplicaNode, had_error: bool = False) -> None:
        """処理完了後に active_requests を確実にデクリメントする。"""
        with self._lock:
            node.active_requests = max(0, node.active_requests - 1)
            if had_error:
                node.error_count += 1

    def check_health(self) -> tuple[bool, list[dict]]:
        """全レプリカの /health を検査し、(1台以上生存か, レプリカ詳細) を返す。"""
        details = []
        any_ok = False
        for node in self.nodes:
            ok = False
            try:
                conn = http.client.HTTPConnection(node.host, node.port, timeout=DEFAULT_HEALTH_TIMEOUT_SECONDS)
                try:
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    raw = resp.read()
                    ok = resp.status == 200 and b"ok" in raw
                finally:
                    conn.close()
            except OSError:
                ok = False
            any_ok = any_ok or ok
            details.append(
                {
                    "url": node.url,
                    "ok": ok,
                    "active_requests": node.active_requests,
                    "total_requests": node.total_requests,
                    "error_count": node.error_count,
                }
            )
        return any_ok, details


def make_handler(pool: LeastInflightPool):
    """LeastInflightPool に紐づいた HTTP リクエストハンドラを生成する。"""

    class LoadBalancerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[kisn-dp-lb] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/health":
                any_ok, details = pool.check_health()
                ready_count = sum(1 for d in details if d["ok"])
                self._send_json(
                    200 if any_ok else 503,
                    {"status": "ok" if any_ok else "loading", "ready_replicas": ready_count, "total_replicas": len(details)},
                )
                return
            if path == "/kisn/dp_status":
                any_ok, details = pool.check_health()
                self._send_json(200, {"ok": any_ok, "replicas": details, "ts": int(time.time())})
                return

            # /v1/models 等の GET は空きレプリカへ透過転送する
            node = pool.acquire()
            had_error = False
            try:
                conn = http.client.HTTPConnection(node.host, node.port, timeout=DEFAULT_UPSTREAM_TIMEOUT_SECONDS)
                try:
                    conn.request("GET", self.path)
                    resp = conn.getresponse()
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                finally:
                    conn.close()
            except OSError as exc:
                had_error = True
                self._send_json(502, {"error": f"Replica GET error ({node.url}): {exc}"})
            finally:
                pool.release(node, had_error=had_error)

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            is_stream = False
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
                is_stream = bool(parsed_body.get("stream"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

            node = pool.acquire()
            had_error = False
            try:
                conn = http.client.HTTPConnection(node.host, node.port, timeout=DEFAULT_UPSTREAM_TIMEOUT_SECONDS)
                try:
                    conn.request(
                        "POST",
                        self.path,
                        body=raw_body,
                        headers={
                            "Content-Type": self.headers.get("Content-Type", "application/json"),
                            "Content-Length": str(len(raw_body)),
                        },
                    )
                    resp = conn.getresponse()
                    ctype = resp.getheader("Content-Type", "application/json")
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    if "text/event-stream" in ctype or is_stream:
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read(STREAM_CHUNK_BYTES)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        data = resp.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(data)
                finally:
                    conn.close()
            except OSError as exc:
                had_error = True
                self._send_json(502, {"error": f"Replica POST error ({node.url}): {exc}"})
            finally:
                pool.release(node, had_error=had_error)

    return LoadBalancerHandler


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: python3 kisn_dp_load_balancer.py <listen_port> <replica_url_1> [replica_url_2 ...]\n")
        sys.exit(2)
    port = int(sys.argv[1])
    upstreams = sys.argv[2:]
    pool = LeastInflightPool(upstreams)
    server = ThreadingHTTPServer((DEFAULT_LISTEN_HOST, port), make_handler(pool))
    print(f"[kisn-dp-lb] listening on http://{DEFAULT_LISTEN_HOST}:{port} -> {len(upstreams)} replicas: {', '.join(upstreams)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
