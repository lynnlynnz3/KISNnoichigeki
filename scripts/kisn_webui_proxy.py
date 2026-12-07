#!/usr/bin/env python3
"""KISNnoichigeki — Lightweight OpenAI-Compatible Proxy for Open WebUI.

Responsibilities (責務):
  1. Strip auto-injected built-in `tools` / `tool_choice` from `/v1/chat/completions`
     when `KISN_STRIP_TOOLS=1` (default). Newer Open WebUI (`main`) injects agent
     tools such as `search_notes` by default, which can trap local DeepSeek-V4.1
     servers in an infinite tool-call loop until context fills.
  2. Inject `chat_template_kwargs.enable_thinking = False` when
     `KISN_DISABLE_THINKING=1` (default) so interactive users see immediate answers
     instead of long hidden `<think>` blocks.
  3. Transparently stream Server-Sent Events (SSE) and non-streaming responses to
     and from an upstream `llama-server`.

Out of scope (扱わないこと):
  - Model inference, authentication, or public-internet TLS termination
    (intended for local workstation / LAN evaluation behind Open WebUI).

Usage (使い方):
  KISN_UPSTREAM=http://127.0.0.1:18305 KISN_LISTEN_PORT=18306 \\
      python3 scripts/kisn_webui_proxy.py
"""

import http.client
import json
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------------------
# Configuration (named constants with units; override via environment)
# ---------------------------------------------------------------------------
DEFAULT_UPSTREAM_URL = "http://127.0.0.1:18305"
DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 18306
UPSTREAM_TIMEOUT_SECONDS = 600
STREAM_CHUNK_BYTES = 4096

UPSTREAM_URL = os.environ.get("KISN_UPSTREAM", DEFAULT_UPSTREAM_URL)
LISTEN_HOST = os.environ.get("KISN_LISTEN_HOST", DEFAULT_LISTEN_HOST)
LISTEN_PORT = int(os.environ.get("KISN_LISTEN_PORT", str(DEFAULT_LISTEN_PORT)))
DISABLE_THINKING = os.environ.get("KISN_DISABLE_THINKING", "1") == "1"
STRIP_TOOLS = os.environ.get("KISN_STRIP_TOOLS", "1") == "1"

PARSED_UPSTREAM = urllib.parse.urlparse(UPSTREAM_URL)
UPSTREAM_HOST = PARSED_UPSTREAM.hostname or "127.0.0.1"
UPSTREAM_PORT = PARSED_UPSTREAM.port or 80

HOP_BY_HOP_REQUEST_HEADERS = frozenset(
    ("host", "content-length", "connection", "accept-encoding")
)
HOP_BY_HOP_RESPONSE_HEADERS = frozenset(("transfer-encoding", "connection"))


def rewrite_chat_payload(raw_body: bytes) -> bytes:
    """Normalize a `/v1/chat/completions` JSON request body before forwarding.

    On invalid JSON, returns `raw_body` unchanged so the upstream server can
    return its standard validation error.
    """
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (ValueError, TypeError):
        return raw_body

    if not isinstance(payload, dict):
        return raw_body

    if STRIP_TOOLS:
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
        payload.pop("parallel_tool_calls", None)

    if DISABLE_THINKING:
        template_kwargs = payload.get("chat_template_kwargs")
        if not isinstance(template_kwargs, dict):
            template_kwargs = {}
        template_kwargs.setdefault("enable_thinking", False)
        payload["chat_template_kwargs"] = template_kwargs

    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class ProxyHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 streaming reverse-proxy handler for OpenAI-compatible routes."""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        # Suppress per-request stderr noise during interactive chat streaming.
        return

    def _send_bad_gateway(self, message: str) -> None:
        error_bytes = json.dumps({"error": message}).encode("utf-8")
        self.send_response(502)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(error_bytes)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(error_bytes)

    def _forward(self, method: str) -> None:
        content_length_bytes = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length_bytes) if content_length_bytes > 0 else b""

        if method == "POST" and self.path.startswith("/v1/chat/completions") and body:
            body = rewrite_chat_payload(body)

        conn = http.client.HTTPConnection(
            UPSTREAM_HOST, UPSTREAM_PORT, timeout=UPSTREAM_TIMEOUT_SECONDS
        )
        try:
            fwd_headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in HOP_BY_HOP_REQUEST_HEADERS
            }
            fwd_headers["Host"] = f"{UPSTREAM_HOST}:{UPSTREAM_PORT}"
            if body:
                fwd_headers["Content-Length"] = str(len(body))

            conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "")
            for key, value in resp.getheaders():
                lower_key = key.lower()
                if lower_key in HOP_BY_HOP_RESPONSE_HEADERS:
                    continue
                if is_sse and lower_key == "content-length":
                    continue
                self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()

            if is_sse:
                # Flush line-by-line so tokens appear immediately in Open WebUI.
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            else:
                while True:
                    chunk = resp.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except Exception as exc:
            self._send_bad_gateway(str(exc))
        finally:
            conn.close()

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")

    def do_OPTIONS(self) -> None:
        self._forward("OPTIONS")


def main() -> None:
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    print(
        f"kisn_webui_proxy listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_URL} "
        f"(strip_tools={STRIP_TOOLS}, disable_thinking={DISABLE_THINKING})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
