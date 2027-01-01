#!/usr/bin/env python3
"""KISNnoichigeki — Real-Time Internal Pipeline Visualizer & Demo Chat UI.

Responsibilities (責務):
  - Serve a single-page dark-mode web UI (zero external JS/CSS dependencies) that
    visualizes KISNnoichigeki's real-time internal execution on a single-node UMA
    workstation (e.g., Lenovo ThinkStation PGX / NVIDIA GB10):
      * Left pane: live streaming chat wired to the local OpenAI-compatible proxy
        with 1-click demo prompts and a real-time per-token tok/s counter.
      * Right pane: real-time animated data-flow pipeline (NVMe 8 KB O_DIRECT DMA
        -> 72 GiB 2 MB-hugepage GCLOCK Arena -> GB10 GPU Pass 0 / ffn_shexp /
        Pass 1 / Segmented CUDA Graphs), live NVMe Read MB/s & IOPS & avg KB/read
        sparklines, GPU util/power sparklines, UMA/Swap=0 B bar, and parsed R822 /
        R841 / R843 runtime telemetry from the llama-server log.
  - Zero inference overhead: runs in a separate lightweight Python process and
    reads /proc/diskstats, /proc/meminfo, nvidia-smi, and log tail only.
  - Never exposes hostnames, LAN IPs, or personal directory paths in the UI.

Usage (使い方):
  KISN_UPSTREAM=http://127.0.0.1:18306 \\
  KISN_LOG=/path/to/webui-gb10.log \\
  KISN_VIZ_PORT=8098 \\
    python3 scripts/kisn_visualizer.py
"""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------------------
# Configuration (named constants with units)
# ---------------------------------------------------------------------------
LISTEN_HOST = os.environ.get("KISN_VIZ_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("KISN_VIZ_PORT", "8098"))
UPSTREAM_URL = os.environ.get("KISN_UPSTREAM", "http://127.0.0.1:18306")
SERVER_LOG = os.environ.get("KISN_LOG", "")
NVME_DEV = os.environ.get("NVME_DEV", "nvme0n1")
SAMPLE_INTERVAL_SECONDS = 0.25
UPSTREAM_TIMEOUT_SECONDS = 600
SECTOR_BYTES = 512

# Public 公開モード用の安全ガード設定（KISN_PUBLIC_MODE=1 で有効化、すべて単位付き定数）
PUBLIC_MODE = os.environ.get("KISN_PUBLIC_MODE", "0") == "1"
PUBLIC_CHAT_ENABLED = os.environ.get("KISN_PUBLIC_CHAT", "1") == "1"
PUBLIC_MAX_BODY_BYTES = int(os.environ.get("KISN_PUBLIC_MAX_BODY_BYTES", "65536"))
PUBLIC_MAX_CONCURRENT_CHATS = int(os.environ.get("KISN_PUBLIC_MAX_CONCURRENT", "3"))
PUBLIC_RATE_PER_MINUTE = int(os.environ.get("KISN_PUBLIC_RPM", "6"))
PUBLIC_RATE_PER_HOUR = int(os.environ.get("KISN_PUBLIC_RPH", "40"))
PUBLIC_MAX_TOKENS = int(os.environ.get("KISN_PUBLIC_MAX_TOKENS", "1024"))
PUBLIC_SOT_MAX_TOKENS = int(os.environ.get("KISN_PUBLIC_SOT_MAX_TOKENS", "2048"))
PUBLIC_MAX_PROMPT_CHARS = int(os.environ.get("KISN_PUBLIC_MAX_PROMPT_CHARS", "2000"))
PUBLIC_MAX_HISTORY_MESSAGES = int(os.environ.get("KISN_PUBLIC_MAX_MESSAGES", "8"))
PUBLIC_MAX_TRACKED_IPS = 4096
RATE_WINDOW_MINUTE_SECONDS = 60.0
RATE_WINDOW_HOUR_SECONDS = 3600.0
DEFAULT_PUBLIC_ALLOWED_MODELS = (
    "kisn-parallel-sot,"
    "Qwen4-35B-A3B-FP16-V100x7,"
    "LingSante-3.1-flash-MXFP4,"
    "kisn-orchestra-auto,"
    "kisn-orchestra-debate"
)
PUBLIC_ALLOWED_MODELS = {
    m.strip()
    for m in os.environ.get("KISN_PUBLIC_MODELS", DEFAULT_PUBLIC_ALLOWED_MODELS).split(",")
    if m.strip()
}

PARSED_UPSTREAM = urllib.parse.urlparse(UPSTREAM_URL)
UPSTREAM_HOST = PARSED_UPSTREAM.hostname or "127.0.0.1"
UPSTREAM_PORT = PARSED_UPSTREAM.port or 80

RE_R822 = re.compile(
    r"R822:\s+calls\s+(\d+),\s+units\s+(\d+),\s+read\s+(\d+)\s+\(hit rate\s+([0-9.]+),\s+skipped\s+(\d+)\)"
)
RE_R841 = re.compile(
    r"R841 engram\[(\d+)\]:\s+calls=(\d+)\s+rows=(\d+)\s+miss=(\d+)\s+\(hit=([0-9.]+)\)\s+avg=([0-9.]+)\s+ms/call"
)
RE_R843 = re.compile(
    r"R843 seg-graph:\s+replays=(\d+)\s+captures=(\d+)\s+direct=(\d+)\s+segs=(\d+)"
)
RE_R822_INIT = re.compile(
    r"R822:\s+(\d+)\s+layers,\s+cache\s+([0-9.]+)\s+GB\s+\((\d+)\s+slots\s+of\s+(\d+)\s+B,\s+down=([^)]+)\),\s+M\s+(\d+)\s+\(demand\s+(\d+).*?sketch rank\s+(\d+)"
)
RE_EVAL = re.compile(
    r"eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs).*?([0-9.]+)\s*tokens per second"
)


class TelemetrySampler:
    """Background daemon that samples OS, NVMe, GPU, and server-log metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._start_bytes = 0
        self._prev_reads = 0
        self._prev_bytes = 0
        self._prev_t = time.monotonic()
        self._last_gpu_t = 0.0
        self._gpu_cache = {"name": "NVIDIA GB10", "util_pct": 0.0, "temp_c": 0.0, "power_w": 0.0}
        self._last_log_t = 0.0
        self._last_orch_t = 0.0
        self._orch_cache = {
            "online": False,
            "models": [],
            "orchestrator": None,
        }
        self._log_cache = {
            "hit_rate": 0.72,
            "units_total": 0,
            "units_read": 0,
            "units_skipped": 0,
            "cache_gb": 56.0,
            "slots": 6835937,
            "m": 448,
            "m_demand": 160,
            "sketch_rank": 32,
            "n_layers": 72,
            "engram_ms": 0.0,
            "engram_hit": 0.0,
            "seg_replays": 0,
            "seg_captures": 0,
            "seg_count": 137,
            "last_tok_s": 0.0,
            "last_tokens": 0,
        }

    def _read_nvme(self) -> tuple[int, int]:
        try:
            with open("/proc/diskstats", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 6 and parts[2] == NVME_DEV:
                        return int(parts[3]), int(parts[5]) * SECTOR_BYTES
        except OSError:
            pass
        return 0, 0

    def _read_mem(self) -> dict:
        info = {}
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
        except OSError:
            pass
        gib = 1024 ** 3
        total = info.get("MemTotal", 0) / gib
        avail = info.get("MemAvailable", 0) / gib
        swap_total = info.get("SwapTotal", 0) / gib
        swap_used = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / gib
        return {
            "total_gib": round(total, 1),
            "used_gib": round(max(0.0, total - avail), 1),
            "avail_gib": round(avail, 1),
            "swap_total_gib": round(swap_total, 2),
            "swap_used_gib": round(max(0.0, swap_used), 2),
        }

    def _poll_gpu(self, now: float) -> dict:
        if now - self._last_gpu_t < 0.5:
            return self._gpu_cache
        self._last_gpu_t = now
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                text=True,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) == 4:
                    self._gpu_cache = {
                        "name": parts[0],
                        "util_pct": float(parts[1]) if parts[1] not in ("N/A", "[N/A]") else 0.0,
                        "temp_c": float(parts[2]) if parts[2] not in ("N/A", "[N/A]") else 0.0,
                        "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else 0.0,
                    }
        except Exception:
            pass
        return self._gpu_cache

    def _poll_log(self, now: float) -> dict:
        if not SERVER_LOG or (now - self._last_log_t < 1.0) or not os.path.exists(SERVER_LOG):
            return self._log_cache
        self._last_log_t = now
        try:
            with open(SERVER_LOG, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 131072))
                tail = f.read().decode("utf-8", errors="ignore")
            engram_ms = {}
            engram_hit = {}
            for line in tail.splitlines():
                m = RE_R822_INIT.search(line)
                if m:
                    self._log_cache["n_layers"] = int(m.group(1))
                    self._log_cache["cache_gb"] = float(m.group(2))
                    self._log_cache["slots"] = int(m.group(3))
                    self._log_cache["m"] = int(m.group(6))
                    self._log_cache["m_demand"] = int(m.group(7))
                    self._log_cache["sketch_rank"] = int(m.group(8))
                    continue
                m = RE_R822.search(line)
                if m:
                    self._log_cache["units_total"] = int(m.group(2))
                    self._log_cache["units_read"] = int(m.group(3))
                    self._log_cache["hit_rate"] = float(m.group(4))
                    self._log_cache["units_skipped"] = int(m.group(5))
                    continue
                m = RE_R841.search(line)
                if m:
                    idx = int(m.group(1))
                    engram_hit[idx] = float(m.group(5))
                    engram_ms[idx] = float(m.group(6))
                    continue
                m = RE_R843.search(line)
                if m:
                    self._log_cache["seg_replays"] = int(m.group(1))
                    self._log_cache["seg_captures"] = int(m.group(2))
                    self._log_cache["seg_count"] = int(m.group(4))
                    continue
                if "prompt eval" not in line:
                    m = RE_EVAL.search(line)
                    if m:
                        self._log_cache["last_tokens"] = int(m.group(2))
                        self._log_cache["last_tok_s"] = round(float(m.group(3)), 2)
            if engram_ms:
                self._log_cache["engram_ms"] = round(sum(engram_ms.values()), 3)
            if engram_hit:
                self._log_cache["engram_hit"] = round(sum(engram_hit.values()) / len(engram_hit), 3)
        except OSError:
            pass
        return self._log_cache

    def _poll_orchestra(self, now: float) -> dict:
        """Poll local kisn_multimodel_router /kisn/status without leaking upstream LAN IPs."""
        if now - self._last_orch_t < 0.75:
            return self._orch_cache
        self._last_orch_t = now
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=1.5)
            try:
                conn.request("GET", "/kisn/status")
                resp = conn.getresponse()
                if resp.status == 200:
                    raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    sanitized_models = []
                    for item in raw.get("models") or []:
                        sanitized_models.append({
                            "id": item.get("id", ""),
                            "mode": item.get("mode", "always_hot"),
                            "elastic_group": item.get("elastic_group", ""),
                            "arena_state": item.get("arena_state", "ACTIVE"),
                            "active_requests": int(item.get("active_requests", 0)),
                            "total_requests": int(item.get("total_requests", 0)),
                            "last_switch_ms": float(item.get("last_switch_ms", 0.0)),
                        })
                    self._orch_cache = {
                        "online": True,
                        "models": sanitized_models,
                        "orchestrator": raw.get("orchestrator"),
                    }
            finally:
                conn.close()
        except Exception:
            self._orch_cache["online"] = False
        return self._orch_cache

    def start(self) -> None:
        self._prev_reads, self._prev_bytes = self._read_nvme()
        self._start_bytes = self._prev_bytes
        self._prev_t = time.monotonic()
        thread = threading.Thread(target=self._loop, daemon=True)
        thread.start()

    def _loop(self) -> None:
        while True:
            time.sleep(SAMPLE_INTERVAL_SECONDS)
            now = time.monotonic()
            dt = max(1e-3, now - self._prev_t)
            cur_reads, cur_bytes = self._read_nvme()
            d_reads = max(0, cur_reads - self._prev_reads)
            d_bytes = max(0, cur_bytes - self._prev_bytes)
            self._prev_reads, self._prev_bytes, self._prev_t = cur_reads, cur_bytes, now

            read_mbps = (d_bytes / (1024 * 1024)) / dt
            read_iops = d_reads / dt
            avg_kb = (d_bytes / 1024.0 / d_reads) if d_reads > 0 else 0.0
            session_gib = (cur_bytes - self._start_bytes) / (1024 ** 3)

            snap = {
                "ts": time.time(),
                "nvme": {
                    "dev": NVME_DEV,
                    "read_mbps": round(read_mbps, 1),
                    "read_iops": round(read_iops, 0),
                    "avg_kb": round(avg_kb, 1),
                    "session_gib": round(session_gib, 3),
                },
                "mem": self._read_mem(),
                "gpu": dict(self._poll_gpu(now)),
                "runtime": dict(self._poll_log(now)),
                "orchestra": dict(self._poll_orchestra(now)),
            }
            with self._lock:
                self._latest = snap

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._latest)


SAMPLER = TelemetrySampler()


class PublicAccessGuard:
    """Public 公開時の IP 別レート制限・同時チャット上限・入力サニタイズを一元管理する。

    同期・安全不変条件:
      - _lock は IP 別タイムスタンプ辞書と _active_chats カウンタの競合を防ぐ。
      - _ip_hits は PUBLIC_MAX_TRACKED_IPS を上限とし、分散アクセスでもメモリ枯渇しない。
      - 同時チャット数を PUBLIC_MAX_CONCURRENT_CHATS 以下に保ち、GB10 Swap=0 B と V100 温度を守る。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ip_hits: dict[str, list[float]] = {}
        self._active_chats = 0

    def try_acquire_chat(self, client_ip: str) -> tuple[bool, int, str]:
        """チャット実行枠と IP レート枠を原子的に検査・確保する。"""
        if not PUBLIC_MODE:
            return True, 200, ""
        if not PUBLIC_CHAT_ENABLED:
            return False, 503, "Public demo is currently in monitor-only mode."

        now = time.monotonic()
        with self._lock:
            if self._active_chats >= PUBLIC_MAX_CONCURRENT_CHATS:
                return (
                    False,
                    429,
                    f"Demo busy ({self._active_chats}/{PUBLIC_MAX_CONCURRENT_CHATS} active). Please retry in a few seconds.",
                )
            history = [ts for ts in self._ip_hits.get(client_ip, []) if now - ts < RATE_WINDOW_HOUR_SECONDS]
            recent_min = sum(1 for ts in history if now - ts < RATE_WINDOW_MINUTE_SECONDS)
            if recent_min >= PUBLIC_RATE_PER_MINUTE:
                return False, 429, f"Rate limit exceeded ({PUBLIC_RATE_PER_MINUTE} req/min per IP). Please wait."
            if len(history) >= PUBLIC_RATE_PER_HOUR:
                return False, 429, f"Hourly demo limit reached ({PUBLIC_RATE_PER_HOUR} req/hour per IP)."

            if client_ip not in self._ip_hits and len(self._ip_hits) >= PUBLIC_MAX_TRACKED_IPS:
                # 最も古いエントリを破棄してメモリ上限を維持する
                oldest_ip = min(self._ip_hits, key=lambda k: self._ip_hits[k][-1] if self._ip_hits[k] else 0.0)
                self._ip_hits.pop(oldest_ip, None)

            history.append(now)
            self._ip_hits[client_ip] = history
            self._active_chats += 1
            return True, 200, ""

    def release_chat(self) -> None:
        if not PUBLIC_MODE:
            return
        with self._lock:
            self._active_chats = max(0, self._active_chats - 1)

    def sanitize_chat_payload(self, raw_body: bytes) -> tuple[bytes | None, int, str]:
        """Public モード時にモデル許可リスト・max_tokens・文字数・履歴長を強制クリップする。"""
        if not PUBLIC_MODE:
            return raw_body, 200, ""
        try:
            obj = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, 400, "Invalid JSON payload."
        if not isinstance(obj, dict):
            return None, 400, "JSON body must be an object."

        model = str(obj.get("model") or "kisn-parallel-sot")
        if model not in PUBLIC_ALLOWED_MODELS:
            return None, 403, f"Model '{model}' is not enabled in public demo mode."

        raw_msgs = obj.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return None, 400, "Missing messages list."

        clean_msgs = []
        for msg in raw_msgs[-PUBLIC_MAX_HISTORY_MESSAGES:]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user")
            if role not in ("user", "assistant"):
                continue
            content = str(msg.get("content") or "")[:PUBLIC_MAX_PROMPT_CHARS]
            if content.strip():
                clean_msgs.append({"role": role, "content": content})
        if not clean_msgs or clean_msgs[-1]["role"] != "user":
            return None, 400, "Last message must be a non-empty user prompt."

        cap_tokens = PUBLIC_SOT_MAX_TOKENS if model == "kisn-parallel-sot" else PUBLIC_MAX_TOKENS
        try:
            req_tok = int(obj.get("max_tokens") or 512)
        except (TypeError, ValueError):
            req_tok = 512
        clamped_tok = max(16, min(cap_tokens, req_tok))

        sanitized = {
            "model": model,
            "messages": clean_msgs,
            "stream": bool(obj.get("stream", True)),
            "temperature": 0.0,
            "max_tokens": clamped_tok,
            "stream_options": {"include_usage": True},
        }
        return json.dumps(sanitized, ensure_ascii=False).encode("utf-8"), 200, ""


PUBLIC_GUARD = PublicAccessGuard()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="theme-color" content="#080e1a" />
<title>KISNnoichigeki — Live Internal Visualizer</title>
<style>
  :root {
    --bg: #080e1a;
    --panel: #0f172a;
    --card: #131f38;
    --border: #1e2f52;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #22d3ee;
    --teal: #14b8a6;
    --blue: #3b82f6;
    --amber: #f59e0b;
    --green: #10b981;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Hiragino Sans", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    height: 100dvh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    -webkit-text-size-adjust: 100%;
  }
  header {
    background: linear-gradient(90deg, #0b162c 0%, #102544 60%, #0b2436 100%);
    border-bottom: 1px solid var(--border);
    padding: 10px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .brand h1 { font-size: 20px; letter-spacing: 0.4px; color: #fff; display: flex; align-items: center; gap: 10px; }
  .brand .tag { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: rgba(34,211,238,0.14); color: var(--cyan); border: 1px solid rgba(34,211,238,0.35); font-weight: 600; }
  .brand p { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .header-stats { display: flex; align-items: center; gap: 14px; }
  .pill {
    padding: 5px 12px;
    border-radius: 8px;
    background: rgba(15,23,42,0.85);
    border: 1px solid var(--border);
    text-align: right;
  }
  .pill .lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .pill .val { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--cyan); }
  .pill.green .val { color: var(--green); }
  .pill.amber .val { color: var(--amber); }
  .status-dot {
    width: 9px; height: 9px; border-radius: 50%; display: inline-block; margin-right: 5px;
    background: #475569;
  }
  .status-dot.active { background: var(--green); box-shadow: 0 0 10px var(--green); }

  main {
    flex: 1;
    display: grid;
    grid-template-columns: 42% 58%;
    gap: 12px;
    padding: 12px;
    min-height: 0;
  }
  .pane {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .pane-title {
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: var(--cyan);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .pane-title span.sub { color: var(--muted); font-weight: 500; text-transform: none; }

  /* Chat pane */
  .presets {
    display: flex; gap: 6px; padding: 8px 12px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
    background: rgba(19,31,56,0.5);
  }
  .preset-btn {
    font-size: 11px; padding: 5px 10px; border-radius: 6px;
    border: 1px solid #29416e; background: #162544; color: #cbd5e1;
    cursor: pointer; transition: 0.15s;
  }
  .preset-btn:hover { background: #1e3a6e; color: #fff; border-color: var(--cyan); }
  #chatLog {
    flex: 1;
    overflow-y: auto;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    font-size: 13.5px;
    line-height: 1.55;
  }
  .msg { padding: 10px 12px; border-radius: 10px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { background: #172a4f; border: 1px solid #27447a; align-self: flex-end; max-width: 92%; }
  .msg.assistant { background: #0c1528; border: 1px solid #1e3154; align-self: stretch; }
  .msg .meta { font-size: 11px; color: var(--cyan); margin-top: 6px; font-variant-numeric: tabular-nums; }
  .composer {
    display: flex; gap: 8px; padding: 10px 12px; border-top: 1px solid var(--border); background: #0c1424;
  }
  .composer input {
    flex: 1; background: #131f38; border: 1px solid #273d66; color: #fff; border-radius: 8px;
    padding: 9px 12px; font-size: 13px; outline: none;
  }
  .composer input:focus { border-color: var(--cyan); }
  .composer button {
    background: linear-gradient(135deg, #06b6d4, #2563eb); color: #fff; border: none;
    border-radius: 8px; padding: 0 18px; font-weight: 700; font-size: 13px; cursor: pointer;
  }
  .composer button:disabled { opacity: 0.5; cursor: not-allowed; }

  /* Visualizer pane */
  .viz-body {
    flex: 1;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-height: 0;
  }
  .canvas-box {
    background: #0a1222;
    border: 1px solid var(--border);
    border-radius: 10px;
    position: relative;
    overflow: hidden;
  }
  #pipeCanvas { width: 100%; height: 215px; display: block; }
  .charts-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .chart-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
  }
  .chart-head {
    display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px;
    font-size: 11px;
  }
  .chart-head .title { color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
  .chart-head .num { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--cyan); }
  .chart-sub { font-size: 11px; color: var(--muted); margin-top: 3px; display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; }
  .spark { width: 100%; height: 78px; display: block; }

  .cards-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
  }
  .kpi .k { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .v { font-size: 16px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; color: #fff; }
  .kpi .s { font-size: 10.5px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .uma-bar {
    height: 8px; border-radius: 999px; background: #1e293b; overflow: hidden; display: flex; margin-top: 5px;
  }
  .uma-cache { background: var(--teal); }
  .uma-other { background: var(--blue); }
  .orch-strip {
    display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 7px 10px; font-size: 11px;
  }
  .orch-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 9px; border-radius: 999px;
    background: rgba(15,23,42,0.85); border: 1px solid #29416e; color: #e2e8f0;
    font-variant-numeric: tabular-nums;
  }
  .orch-pill.busy { border-color: var(--cyan); box-shadow: 0 0 8px rgba(34,211,238,0.28); }
  .orch-pill.parked { opacity: 0.65; border-color: #475569; }
  .orch-badge {
    font-size: 9.5px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
    background: rgba(16,185,129,0.18); color: var(--green);
  }
  .orch-badge.parked { background: rgba(148,163,184,0.18); color: var(--muted); }
  .orch-badge.cs { background: rgba(167,139,250,0.2); color: var(--purple); }
  .model-select {
    background: #131f38; border: 1px solid #273d66; color: #e2e8f0;
    border-radius: 6px; padding: 3px 8px; font-size: 11px; font-weight: 600; outline: none;
  }

  /* Mobile tab bar (desktop では非表示、スマートフォン幅 <= 900px のみ表示) */
  .mobile-tabs {
    display: none;
    background: #0b1324;
    border-bottom: 1px solid var(--border);
    padding: 6px 10px;
    gap: 8px;
  }
  .mob-tab {
    flex: 1;
    border: 1px solid #243b66;
    background: #111d35;
    color: var(--muted);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }
  .mob-tab.active {
    background: linear-gradient(135deg, rgba(6,182,212,0.22), rgba(37,99,235,0.28));
    border-color: var(--cyan);
    color: #fff;
  }

  /* Tablet / medium desktop */
  @media (max-width: 1180px) {
    .cards-grid { grid-template-columns: repeat(2, 1fr); }
    .brand p { font-size: 11px; }
  }

  /* Smartphone responsive layout (<= 900px) */
  @media (max-width: 900px) {
    header {
      flex-direction: column;
      align-items: stretch;
      padding: 8px 10px;
      padding-top: calc(8px + env(safe-area-inset-top));
      gap: 6px;
    }
    .brand h1 {
      font-size: 15px;
      gap: 6px;
      flex-wrap: wrap;
    }
    .brand .tag { font-size: 9.5px; padding: 2px 6px; }
    .brand p { display: none; }
    .header-stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 6px;
    }
    .pill {
      padding: 4px 6px;
      text-align: center;
    }
    .pill .lbl { font-size: 8.5px; letter-spacing: 0.3px; }
    .pill .val { font-size: 13px !important; white-space: nowrap; }

    .mobile-tabs { display: flex; }

    main {
      display: flex;
      flex-direction: column;
      padding: 8px;
      gap: 0;
      flex: 1;
      min-height: 0;
    }
    .pane {
      flex: 1;
      min-height: 0;
    }
    body.mob-view-chat #vizPane { display: none; }
    body.mob-view-viz #chatPane { display: none; }

    .pane-title {
      flex-wrap: wrap;
      gap: 6px;
      padding: 8px 10px;
      font-size: 11px;
    }
    .pane-title > div {
      width: 100%;
      justify-content: space-between;
    }
    .model-select {
      flex: 1;
      min-width: 0;
      max-width: 100%;
      font-size: 13px;
      padding: 6px 8px;
    }
    .presets {
      flex-wrap: nowrap;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: none;
      padding: 7px 10px;
      gap: 6px;
    }
    .presets::-webkit-scrollbar { display: none; }
    .preset-btn {
      flex: 0 0 auto;
      white-space: nowrap;
      font-size: 12px;
      padding: 6px 11px;
    }
    #chatLog {
      padding: 10px;
      font-size: 14px;
      -webkit-overflow-scrolling: touch;
    }
    .msg { padding: 9px 11px; }
    .msg.user { max-width: 96%; }
    .composer {
      padding: 8px 10px;
      padding-bottom: calc(8px + env(safe-area-inset-bottom));
      gap: 6px;
      flex-wrap: nowrap;
    }
    /* iOS Safari の入力フォーカス時自動ズームを防ぐため 16px 以上にする */
    .composer input {
      min-width: 0;
      font-size: 16px;
      padding: 9px 10px;
    }
    .composer select {
      font-size: 13px !important;
      padding: 0 6px !important;
      flex-shrink: 0;
    }
    .composer button {
      padding: 0 14px;
      min-height: 40px;
      font-size: 14px;
      flex-shrink: 0;
    }

    /* Monitor tab scrollable content on smartphone */
    .viz-body {
      overflow-y: auto;
      -webkit-overflow-scrolling: touch;
      padding: 8px;
      padding-bottom: calc(14px + env(safe-area-inset-bottom));
      gap: 8px;
    }
    .canvas-box {
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }
    #pipeCanvas {
      width: 100%;
      min-width: 560px;
      height: auto;
      aspect-ratio: 840 / 196;
    }
    .charts-row {
      grid-template-columns: 1fr;
      gap: 8px;
    }
    .spark { height: 72px; }
    .cards-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .kpi .v { font-size: 14.5px; }
    .kpi .s { font-size: 10px; }
    .orch-strip { font-size: 10.5px; padding: 6px 8px; }
  }
</style>
</head>
<body class="mob-view-chat">
<header>
  <div class="brand">
    <h1>KISNnoichigeki v2 <span class="tag">MULTI-MODEL COMPRESSED ORCHESTRATION</span></h1>
    <p>GB10 117 GiB UMA (560B LingSante-3.1-flash MXFP4 8 KB DMA, Swap 0 B) &harr; Quiet 7&times; V100 (Qwen4-35B FP16) &bull; KISN-CS + Prefix KV</p>
  </div>
  <div class="header-stats">
    <div class="pill green">
      <div class="lbl">Status</div>
      <div class="val" style="font-size:14px;"><span id="statusDot" class="status-dot"></span><span id="statusTxt">IDLE</span></div>
    </div>
    <div class="pill">
      <div class="lbl">Live Speed</div>
      <div class="val" id="liveToks">0.0 <span style="font-size:11px;font-weight:500;">tok/s</span></div>
    </div>
    <div class="pill amber">
      <div class="lbl">NVMe Read</div>
      <div class="val" id="hdrNvme">0 <span style="font-size:11px;font-weight:500;">MB/s</span></div>
    </div>
    <div class="pill" style="border-color:rgba(167,139,250,0.45);">
      <div class="lbl">KISN-CS</div>
      <div class="val" id="hdrCsRatio" style="color:#a78bfa;">-- <span style="font-size:11px;font-weight:500;">x</span></div>
    </div>
  </div>
</header>

<nav class="mobile-tabs" aria-label="Mobile view switcher">
  <button id="tabChat" type="button" class="mob-tab active" onclick="setMobileTab('chat')">💬 Chat</button>
  <button id="tabViz" type="button" class="mob-tab" onclick="setMobileTab('viz')">📊 Monitor</button>
</nav>

<main>
  <!-- Left: Interactive Streaming Chat -->
  <section id="chatPane" class="pane">
    <div class="pane-title">
      <span>Live Multi-Model Orchestra</span>
      <div style="display:flex;align-items:center;gap:8px;">
        <select id="modelSelect" class="model-select" title="Active target model / orchestrator">
          <option value="kisn-parallel-sot">kisn-parallel-sot (3-Replica V100 MXFP4, ~300 tok/s)</option>
          <option value="Qwen4-35B-A3B-FP16-V100x7">Qwen4-35B-MXFP4 (3x 2V100 DP, ~105 tok/s)</option>
          <option value="kisn-orchestra-debate">kisn-orchestra-debate (KISN-CS)</option>
          <option value="kisn-orchestra-auto">kisn-orchestra-auto (Auto Router)</option>
          <option value="LingSante-3.1-flash-MXFP4">LingSante-3.1-flash-MXFP4 (560B GB10)</option>
        </select>
        <span class="sub" id="chatStats">Ready</span>
      </div>
    </div>
    <div class="presets">
      <button class="preset-btn" onclick="sendPresetWithModel('kisn-parallel-sot','ローカルLLM推論における Pipeline Parallelism、Tensor Parallelism、Sparse MoE Expert拡散、Speculative Decoding (MTP)、Skeleton-of-Thought並列生成の違いと使い分けを日本語で詳しく解説してください。', 1024)">⚡ 並列SoT解説 (1K)</button>
      <button class="preset-btn" onclick="sendPresetWithModel('kisn-parallel-sot','オンプレミス異種マルチGPU（V100/3090）と単一UMAワークステーション（GB10 NVMeストリーミング）で500B級MoE LLMを実用運用するための完全技術設計書を、ハードウェア設計・メモリ階層・CUDAカーネル・並列推論・監視運用・障害対策の観点で日本語で詳細に作成してください。', 4096)">🚀 長文24並列レポート (4K)</button>
      <button class="preset-btn" onclick="sendPresetWithModel('kisn-orchestra-debate','65歳男性、心房細動でワルファリン内服中（INR 2.5）。通常の歯科抜歯を予定している場合、継続すべきか中止すべきか根拠と注意点を簡潔に答えてください。')">圧縮議論（ワルファリン抜歯）</button>
      <button class="preset-btn" onclick="sendPresetWithModel('LingSante-3.1-flash-MXFP4','A 58-year-old male presents with crushing substernal chest pain radiating to the left arm and diaphoresis. List immediate first-line diagnostic and management steps concisely.')">560B 臨床推論 (EN)</button>
      <button class="preset-btn" onclick="sendPresetWithModel('kisn-orchestra-auto','Translate \"compressed multi-model orchestration\" to Japanese concisely.')">Auto Fast（翻訳）</button>
      <button class="preset-btn" onclick="sendPresetWithModel('Qwen4-35B-A3B-FP16-V100x7','Explain in 4 concise bullets how 8 KB O_DIRECT DMA + KISN-CS compressed state packets speed up local multi-model orchestration.')">V100x7 解説</button>
      <button class="preset-btn" onclick="clearChat()">Clear</button>
    </div>
    <div id="chatLog">
      <div class="msg assistant">Ready on KISNnoichigeki v2 (GB10 117 GiB UMA Swap 0 B + Quiet 7&times; V100). Select <b>kisn-parallel-sot</b> for multi-section parallel generation on quiet 7&times; V100, <b>kisn-orchestra-debate</b> for 2-round Prefix-KV + KISN-CS compressed peer review, <b>kisn-orchestra-auto</b> for auto-routing, or call <b>LingSante-3.1-flash-MXFP4 (560B)</b> directly.</div>
    </div>
    <form class="composer" onsubmit="onSubmit(event)">
      <input id="promptInput" type="text" placeholder="Ask KISN v2 Multi-Model Compressed Orchestra..." autocomplete="off" />
      <select id="maxTokSelect" title="Max output tokens" style="background:#131f38;border:1px solid #273d66;color:#cbd5e1;border-radius:8px;padding:0 8px;font-size:12px;">
        <option value="256">256 tok</option>
        <option value="512" selected>512 tok</option>
        <option value="1024">1024 tok</option>
        <option value="2048">2048 tok</option>
        <option value="4096">4096 tok</option>
      </select>
      <button id="sendBtn" type="submit">Send</button>
      <button id="stopBtn" type="button" onclick="stopGen()" style="display:none;background:#dc2626;">Stop</button>
    </form>
  </section>

  <!-- Right: Live Internal Pipeline Visualizer -->
  <section id="vizPane" class="pane">
    <div class="pane-title">
      <span>Internal Execution &amp; Multi-Model Orchestra Telemetry</span>
      <span class="sub" id="avgReadBadge">avg -- KB/read &bull; Swap 0.0 GiB</span>
    </div>
    <div class="viz-body">
      <div class="orch-strip" id="orchStrip">
        <span style="color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:0.4px;">Orchestra Nodes:</span>
        <span class="orch-pill">Connecting to router...</span>
      </div>
      <div class="canvas-box">
        <canvas id="pipeCanvas" width="840" height="196"></canvas>
      </div>

      <div class="charts-row">
        <div class="chart-card">
          <div class="chart-head">
            <span class="title">NVMe 8 KB O_DIRECT Stream</span>
            <span class="num" id="nvmeVal">0.0 MB/s</span>
          </div>
          <canvas id="nvmeChart" class="spark" width="380" height="72"></canvas>
          <div class="chart-sub">
            <span id="nvmeIops">0 IOPS</span>
            <span id="nvmeAvgKb">avg 0.0 KB/read</span>
            <span id="nvmeSess">+0.00 GiB</span>
          </div>
        </div>
        <div class="chart-card">
          <div class="chart-head">
            <span class="title">NVIDIA GB10 GPU Util &amp; Power</span>
            <span class="num" id="gpuVal" style="color:#10b981;">0%</span>
          </div>
          <canvas id="gpuChart" class="spark" width="380" height="72"></canvas>
          <div class="chart-sub">
            <span id="gpuPower">0.0 W</span>
            <span id="gpuTemp">0 C</span>
            <span id="lastEval">Last: -- tok/s</span>
          </div>
        </div>
      </div>

      <div class="cards-grid">
        <div class="kpi">
          <div class="k">UMA RAM / Swap</div>
          <div class="v" id="umaVal">-- / -- GiB</div>
          <div class="uma-bar"><div class="uma-cache" id="umaCacheBar" style="width:48%"></div><div class="uma-other" id="umaOtherBar" style="width:27%"></div></div>
          <div class="s" id="swapVal" style="color:#10b981;">Swap: 0.0 / 0.0 GiB</div>
        </div>
        <div class="kpi">
          <div class="k">Elastic GCLOCK Arena</div>
          <div class="v" id="hitVal" style="color:#22d3ee;">--% hit</div>
          <div class="s" id="arenaSlotsLbl">56.0 GB (6.84M &times; 8 KB)</div>
          <div class="s" id="arenaMLbl">M=448 / M_demand=160</div>
        </div>
        <div class="kpi">
          <div class="k">KISN-CS Orchestra</div>
          <div class="v" id="orchVal" style="color:#a78bfa;">Ready</div>
          <div class="s" id="orchSub1">Prefix KV + KISN-CS</div>
          <div class="s" id="orchSub2">0 orchestrated reqs</div>
        </div>
        <div class="kpi">
          <div class="k">Segmented Graphs</div>
          <div class="v" id="segVal" style="color:#f59e0b;">-- replays</div>
          <div class="s" id="segCount">137 segs (69 graphs)</div>
          <div class="s" id="rankLbl">SVD sketch rank=32 dp4a</div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const HISTORY = 72;
const nvmeHist = new Array(HISTORY).fill(0);
const gpuHist = new Array(HISTORY).fill(0);
let latest = null;
let isGenerating = false;
let liveGenToks = 0;
let activeAbort = null;
const chatHistory = [];

// Animated DMA / cache packets driven by real live NVMe IOPS & GPU util
const dmaParticles = [];
const hitParticles = [];
const missParticles = [];
let animTick = 0;

function setMobileTab(tab) {
  const isViz = tab === 'viz';
  document.body.classList.toggle('mob-view-chat', !isViz);
  document.body.classList.toggle('mob-view-viz', isViz);
  const tChat = document.getElementById('tabChat');
  const tViz = document.getElementById('tabViz');
  if (tChat) tChat.classList.toggle('active', !isViz);
  if (tViz) tViz.classList.toggle('active', isViz);
}
function clearChat() {
  stopGen();
  chatHistory.length = 0;
  document.getElementById('chatLog').innerHTML = '';
}
function stopGen() {
  if (activeAbort) {
    activeAbort.abort();
    activeAbort = null;
  }
}
function sendPreset(text) {
  document.getElementById('promptInput').value = text;
  sendMessage(text);
}
function sendPresetWithModel(modelId, text, maxTok) {
  const sel = document.getElementById('modelSelect');
  if (sel) sel.value = modelId;
  const tokSel = document.getElementById('maxTokSelect');
  if (tokSel && maxTok) tokSel.value = String(maxTok);
  sendPreset(text);
}
function onSubmit(e) {
  e.preventDefault();
  const inp = document.getElementById('promptInput');
  const text = inp.value.trim();
  if (!text || isGenerating) return;
  inp.value = '';
  sendMessage(text);
}

async function sendMessage(text) {
  if (isGenerating) return;
  isGenerating = true;
  const btn = document.getElementById('sendBtn');
  const stopBtn = document.getElementById('stopBtn');
  const maxTokens = parseInt(document.getElementById('maxTokSelect').value, 10) || 512;
  const selectedModel = (document.getElementById('modelSelect') && document.getElementById('modelSelect').value) || 'kisn-orchestra-debate';
  btn.disabled = true;
  stopBtn.style.display = 'inline-block';

  const log = document.getElementById('chatLog');
  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = `[${selectedModel}] ${text}`;
  log.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const bodySpan = document.createElement('span');
  const metaDiv = document.createElement('div');
  metaDiv.className = 'meta';
  metaDiv.textContent = `Running ${selectedModel} (max ${maxTokens} tokens)...`;
  aDiv.appendChild(bodySpan);
  aDiv.appendChild(metaDiv);
  log.appendChild(aDiv);
  log.scrollTop = log.scrollHeight;

  const t0 = performance.now();
  let tFirst = 0;
  let tokCount = 0;
  let finalTimings = null;
  activeAbort = new AbortController();
  const reqMessages = chatHistory.concat([{ role: 'user', content: text }]);

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      signal: activeAbort.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: selectedModel,
        messages: reqMessages,
        stream: true,
        temperature: 0.0,
        max_tokens: maxTokens,
        stream_options: { include_usage: true }
      })
    });
    if (!resp.ok) {
      let errMsg = `HTTP ${resp.status}`;
      try {
        const errJson = await resp.json();
        if (errJson && errJson.error) errMsg = errJson.error;
      } catch (_) {}
      bodySpan.textContent = errMsg;
      metaDiv.textContent = `Blocked (${resp.status})`;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (delta && delta.content) {
            if (!tFirst) tFirst = performance.now();
            tokCount += 1;
            bodySpan.textContent += delta.content;
            const genSec = Math.max(0.05, (performance.now() - tFirst) / 1000);
            liveGenToks = tokCount / genSec;
            document.getElementById('liveToks').innerHTML = liveGenToks.toFixed(1) + ' <span style="font-size:11px;font-weight:500;">tok/s</span>';
            document.getElementById('chatStats').textContent = `${tokCount} tokens • ${genSec.toFixed(1)}s`;
            metaDiv.textContent = `Live: ${liveGenToks.toFixed(2)} tok/s (${tokCount} chunks, ${genSec.toFixed(1)}s)`;
            log.scrollTop = log.scrollHeight;
          }
          if (obj.timings) finalTimings = obj.timings;
        } catch (_) {}
      }
    }
    const totalSec = (performance.now() - t0) / 1000;
    const genSec = tFirst ? Math.max(0.05, (performance.now() - tFirst) / 1000) : totalSec;
    const exactTps = finalTimings && finalTimings.predicted_per_second ? finalTimings.predicted_per_second : (tokCount / genSec);
    const exactN = finalTimings && finalTimings.predicted_n ? finalTimings.predicted_n : tokCount;
    liveGenToks = exactTps;
    document.getElementById('liveToks').innerHTML = exactTps.toFixed(2) + ' <span style="font-size:11px;font-weight:500;">tok/s</span>';
    metaDiv.textContent = `Done: ${exactTps.toFixed(2)} tok/s (${exactN} tokens, TTFT ${tFirst ? ((tFirst-t0)/1000).toFixed(2) : '--'}s, total ${totalSec.toFixed(1)}s)`;
    document.getElementById('chatStats').textContent = `Last: ${exactTps.toFixed(2)} tok/s`;
    chatHistory.push({ role: 'user', content: text }, { role: 'assistant', content: bodySpan.textContent });
  } catch (err) {
    if (err.name === 'AbortError') {
      metaDiv.textContent = `Stopped (${tokCount} chunks)`;
    } else {
      metaDiv.textContent = 'Error: ' + err.message;
    }
  } finally {
    activeAbort = null;
    isGenerating = false;
    btn.disabled = false;
    stopBtn.style.display = 'none';
  }
}

async function pollMetrics() {
  try {
    const r = await fetch('/api/metrics');
    const d = await r.json();
    if (!d || !d.nvme) return;
    latest = d;
    nvmeHist.push(d.nvme.read_mbps); nvmeHist.shift();
    gpuHist.push(d.gpu.util_pct); gpuHist.shift();

    const active = isGenerating || d.nvme.read_mbps > 5 || d.gpu.util_pct > 10;
    document.getElementById('statusDot').className = 'status-dot' + (active ? ' active' : '');
    document.getElementById('statusTxt').textContent = active ? 'STREAMING' : 'IDLE';
    document.getElementById('hdrNvme').innerHTML = Math.round(d.nvme.read_mbps) + ' <span style="font-size:11px;font-weight:500;">MB/s</span>';

    document.getElementById('nvmeVal').textContent = d.nvme.read_mbps.toFixed(1) + ' MB/s';
    document.getElementById('nvmeIops').textContent = Math.round(d.nvme.read_iops).toLocaleString() + ' IOPS';
    document.getElementById('nvmeAvgKb').textContent = 'avg ' + d.nvme.avg_kb.toFixed(1) + ' KB/read';
    document.getElementById('nvmeSess').textContent = '+' + d.nvme.session_gib.toFixed(2) + ' GiB';
    document.getElementById('avgReadBadge').textContent =
      `NVMe avg ${d.nvme.avg_kb > 0 ? d.nvme.avg_kb.toFixed(1) : '8.0'} KB/read • Swap ${d.mem.swap_used_gib.toFixed(1)} / ${d.mem.swap_total_gib.toFixed(1)} GiB`;

    document.getElementById('gpuVal').textContent = Math.round(d.gpu.util_pct) + '%';
    document.getElementById('gpuPower').textContent = d.gpu.power_w.toFixed(1) + ' W';
    document.getElementById('gpuTemp').textContent = Math.round(d.gpu.temp_c) + ' C';
    if (d.runtime.last_tok_s > 0) {
      document.getElementById('lastEval').textContent = `Last: ${d.runtime.last_tok_s.toFixed(2)} tok/s`;
      if (!isGenerating && liveGenToks === 0) {
        document.getElementById('liveToks').innerHTML = d.runtime.last_tok_s.toFixed(2) + ' <span style="font-size:11px;font-weight:500;">tok/s</span>';
      }
    }

    const cacheGb = d.runtime.cache_gb || 56.0;
    document.getElementById('umaVal').textContent = `${d.mem.used_gib.toFixed(1)} / ${d.mem.total_gib.toFixed(1)} GiB`;
    const cachePct = Math.min(100, (cacheGb / Math.max(1, d.mem.total_gib)) * 100);
    const otherPct = Math.max(0, ((d.mem.used_gib - cacheGb) / Math.max(1, d.mem.total_gib)) * 100);
    document.getElementById('umaCacheBar').style.width = cachePct.toFixed(1) + '%';
    document.getElementById('umaOtherBar').style.width = otherPct.toFixed(1) + '%';
    document.getElementById('swapVal').textContent = `Swap: ${d.mem.swap_used_gib.toFixed(1)} / ${d.mem.swap_total_gib.toFixed(1)} GiB [FREE]`;

    document.getElementById('hitVal').textContent = (d.runtime.hit_rate * 100).toFixed(1) + '% hit';
    const slotsM = ((d.runtime.slots || 6835937) / 1e6).toFixed(2);
    document.getElementById('arenaSlotsLbl').textContent = `${cacheGb.toFixed(1)} GB (${slotsM}M × 8 KB)`;
    document.getElementById('arenaMLbl').textContent = `M=${d.runtime.m || 448} / M_demand=${d.runtime.m_demand || 160}`;
    document.getElementById('segVal').textContent = d.runtime.seg_replays.toLocaleString() + ' replays';
    document.getElementById('segCount').textContent = `${d.runtime.seg_count || 137} segs (69 graphs)`;
    document.getElementById('rankLbl').textContent = `SVD sketch rank=${d.runtime.sketch_rank || 32} dp4a`;

    // Multi-model orchestra live status
    if (d.orchestra) {
      const strip = document.getElementById('orchStrip');
      const models = d.orchestra.models || [];
      const orch = d.orchestra.orchestrator || null;
      let html = '<span style="color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:0.4px;">Orchestra:</span>';
      if (d.orchestra.online && models.length > 0) {
        models.forEach((m) => {
          const isParked = m.arena_state === 'PARKED';
          const isBusy = m.active_requests > 0;
          const cls = 'orch-pill' + (isBusy ? ' busy' : '') + (isParked ? ' parked' : '');
          const bCls = 'orch-badge' + (isParked ? ' parked' : '');
          const tag = m.mode === 'elastic_standby' ? 'ELASTIC' : 'HOT';
          html += `<span class="${cls}"><span>${m.id}</span><span class="${bCls}">${m.arena_state} · ${tag}</span><span style="color:var(--muted);">req:${m.total_requests}${isBusy ? ' (RUN)' : ''}</span></span>`;
        });
        if (orch && orch.last_orchestration) {
          const lo = orch.last_orchestration;
          const ratioTxt = lo.compression_ratio ? `${lo.compression_ratio.toFixed(2)}x (${lo.total_packet_bytes}B/${lo.total_raw_bytes}B)` : `${lo.route}`;
          html += `<span class="orch-pill"><span class="orch-badge cs">KISN-CS</span><span>${ratioTxt}</span></span>`;
          document.getElementById('orchVal').textContent = lo.compression_ratio ? `${lo.compression_ratio.toFixed(2)}x CS` : `${lo.route.toUpperCase()}`;
          document.getElementById('orchSub1').textContent = lo.compression_ratio ? `${lo.total_packet_bytes}B / ${lo.total_raw_bytes}B (${lo.rounds}R KV)` : `${(lo.targets || []).join(' + ')}`;
          document.getElementById('hdrCsRatio').innerHTML = lo.compression_ratio ? `${lo.compression_ratio.toFixed(2)} <span style="font-size:11px;font-weight:500;">x</span>` : `${lo.route}`;
        }
        if (orch) {
          document.getElementById('orchSub2').textContent = `${orch.total_requests || 0} orchestrated reqs`;
        }
      } else {
        html += '<span class="orch-pill parked">Router offline</span>';
      }
      strip.innerHTML = html;
    }

    drawSpark('nvmeChart', nvmeHist, Math.max(400, ...nvmeHist) * 1.15, '#22d3ee', 'rgba(34,211,238,0.18)');
    drawSpark('gpuChart', gpuHist, 100, '#10b981', 'rgba(16,185,129,0.18)');
  } catch (_) {}
}

function drawSpark(id, data, maxVal, stroke, fill) {
  const c = document.getElementById(id);
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);

  // Subtle horizontal grid
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const y = (h / 4) * i;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  ctx.beginPath();
  data.forEach((v, i) => {
    const x = (i / (data.length - 1)) * w;
    const y = h - Math.max(2, Math.min(h - 2, (v / Math.max(1, maxVal)) * (h - 6) + 2));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawPipeline() {
  animTick++;
  const c = document.getElementById('pipeCanvas');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);

  const mbps = latest ? latest.nvme.read_mbps : 0;
  const iops = latest ? latest.nvme.read_iops : 0;
  const gpuU = latest ? latest.gpu.util_pct : 0;
  const hitR = latest ? latest.runtime.hit_rate : 0.859;

  // Spawn real-rate-scaled packets
  if (mbps > 3 && Math.random() < Math.min(0.85, mbps / 250)) {
    dmaParticles.push({ t: 0, yOff: (Math.random() - 0.5) * 28, speed: 0.022 + Math.random() * 0.014 });
  }
  if ((gpuU > 12 || isGenerating) && Math.random() < 0.75) {
    hitParticles.push({ t: 0, yOff: (Math.random() - 0.5) * 18, speed: 0.032 + Math.random() * 0.012 });
  }
  if (mbps > 3 && Math.random() < Math.min(0.55, mbps / 350)) {
    missParticles.push({ t: 0, yOff: (Math.random() - 0.5) * 14, speed: 0.026 + Math.random() * 0.012 });
  }

  // Boxes geometry
  const b1 = { x: 18,  y: 14, w: 200, h: 168 }; // NVMe SSD
  const b2 = { x: 300, y: 14, w: 225, h: 168 }; // Elastic GCLOCK Arena
  const b3 = { x: 605, y: 14, w: 217, h: 168 }; // GB10 GPU + Orchestra

  // Connectors
  function drawLink(x1, y1, x2, y2, color, label) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.setLineDash([]);
    // arrowhead
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x2, y2); ctx.lineTo(x2 - 8, y2 - 4); ctx.lineTo(x2 - 8, y2 + 4); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(label, (x1 + x2) / 2, y1 - 8);
  }

  drawLink(b1.x + b1.w, 78,  b2.x, 78,  'rgba(34,211,238,0.65)', '8 KB O_DIRECT DMA');
  drawLink(b1.x + b1.w, 144, b2.x, 144, 'rgba(167,139,250,0.55)', 'KISN-CS / Elastic SIG');
  drawLink(b2.x + b2.w, 66,  b3.x, 66,  'rgba(16,185,129,0.75)', `Pass 0 Hits (${(hitR*100).toFixed(0)}%)`);
  drawLink(b2.x + b2.w, 132, b3.x, 132, 'rgba(34,211,238,0.75)', 'Pass 1 Misses (M_demand)');

  // Animate particles
  function stepParticles(arr, x1, x2, yBase, color, radius) {
    for (let i = arr.length - 1; i >= 0; i--) {
      const p = arr[i];
      p.t += p.speed;
      if (p.t >= 1) { arr.splice(i, 1); continue; }
      const px = x1 + (x2 - x1) * p.t;
      const py = yBase + p.yOff * Math.sin(p.t * Math.PI);
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 8;
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }
  stepParticles(dmaParticles,  b1.x + b1.w, b2.x, 78,  '#22d3ee', 3.4);
  stepParticles(hitParticles,  b2.x + b2.w, b3.x, 66,  '#10b981', 3.2);
  stepParticles(missParticles, b2.x + b2.w, b3.x, 132, '#38bdf8', 3.2);

  // Draw Stage 1: NVMe SSD
  roundRect(ctx, b1.x, b1.y, b1.w, b1.h, 10);
  ctx.fillStyle = '#111d35';
  ctx.fill();
  ctx.strokeStyle = mbps > 5 ? '#22d3ee' : '#243a63';
  ctx.lineWidth = mbps > 5 ? 2 : 1.2;
  ctx.stroke();
  ctx.fillStyle = '#22d3ee'; ctx.font = 'bold 12px -apple-system, sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('1. NVMe SSD (560B MoE)', b1.x + 12, b1.y + 22);
  ctx.fillStyle = '#cbd5e1'; ctx.font = '11px -apple-system, sans-serif';
  ctx.fillText('• 341 GiB 8 KB MXFP4 Pack', b1.x + 12, b1.y + 44);
  ctx.fillText('  (68 MoE layers × 512 exp)', b1.x + 12, b1.y + 59);
  ctx.fillText('• 16.6 GiB Q8_0 Spine', b1.x + 12, b1.y + 79);
  ctx.fillText('• 11.8 GiB rank-32 Sketch', b1.x + 12, b1.y + 97);
  // Live badge inside box 1
  roundRect(ctx, b1.x + 10, b1.y + 112, b1.w - 20, 44, 7);
  ctx.fillStyle = 'rgba(34,211,238,0.10)'; ctx.fill();
  ctx.fillStyle = '#22d3ee'; ctx.font = 'bold 13px monospace';
  ctx.fillText(`${mbps.toFixed(1)} MB/s`, b1.x + 18, b1.y + 132);
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px monospace';
  ctx.fillText(`${Math.round(iops).toLocaleString()} IOPS`, b1.x + 18, b1.y + 148);

  // Draw Stage 2: Elastic GCLOCK Arena (UMA)
  const cacheGbVal = (latest && latest.runtime && latest.runtime.cache_gb) ? latest.runtime.cache_gb : 56.0;
  const mVal = (latest && latest.runtime && latest.runtime.m) ? latest.runtime.m : 448;
  roundRect(ctx, b2.x, b2.y, b2.w, b2.h, 10);
  ctx.fillStyle = '#111d35'; ctx.fill();
  ctx.strokeStyle = (mbps > 5 || gpuU > 12) ? '#14b8a6' : '#243a63';
  ctx.lineWidth = (mbps > 5 || gpuU > 12) ? 2 : 1.2;
  ctx.stroke();
  ctx.fillStyle = '#14b8a6'; ctx.font = 'bold 12px -apple-system, sans-serif';
  ctx.fillText(`2. ${cacheGbVal.toFixed(0)} GB ELASTIC ARENA`, b2.x + 12, b2.y + 22);
  ctx.fillStyle = '#cbd5e1'; ctx.font = '11px -apple-system, sans-serif';
  ctx.fillText('2 MB Hugepage • R854 SIGUSR1/2', b2.x + 12, b2.y + 42);
  const gx = b2.x + 14, gy = b2.y + 54, cols = 12, rows = 4, cw = 14, ch = 12, gap = 2.5;
  const hitCells = Math.round(cols * rows * hitR);
  for (let idx = 0; idx < cols * rows; idx++) {
    const r = Math.floor(idx / cols), col = idx % cols;
    const cx = gx + col * (cw + gap), cy = gy + r * (ch + gap);
    if (idx < hitCells) {
      const pulse = (gpuU > 15 && ((idx + animTick) % 19 === 0)) ? '#34d399' : '#0f766e';
      ctx.fillStyle = pulse;
    } else {
      const pulse = (mbps > 5 && ((idx + animTick) % 7 === 0)) ? '#22d3ee' : '#1e3a5f';
      ctx.fillStyle = pulse;
    }
    ctx.fillRect(cx, cy, cw, ch);
  }
  ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px -apple-system, sans-serif';
  ctx.fillText(`■ Teal: Hits (M=${mVal})   ■ Cyan: DMA Misses`, b2.x + 12, b2.y + 128);
  ctx.fillStyle = '#10b981'; ctx.font = 'bold 11.5px monospace';
  ctx.fillText(`Hit Rate: ${(hitR * 100).toFixed(1)}%  |  Swap: 0.0 GiB`, b2.x + 12, b2.y + 151);

  // Draw Stage 3: NVIDIA GB10 GPU + Multi-Model Orchestra
  roundRect(ctx, b3.x, b3.y, b3.w, b3.h, 10);
  ctx.fillStyle = '#111d35'; ctx.fill();
  ctx.strokeStyle = gpuU > 15 ? '#10b981' : '#243a63';
  ctx.lineWidth = gpuU > 15 ? 2 : 1.2;
  ctx.stroke();
  ctx.fillStyle = '#10b981'; ctx.font = 'bold 12px -apple-system, sans-serif';
  ctx.fillText('3. GB10 GPU + 7× V100 ORCH', b3.x + 12, b3.y + 22);
  const stages = [
    { name: 'SVD Sketch (dp4a, rank=32)', col: '#3b82f6' },
    { name: 'Pass 0 Hits + Pass 1 MXFP4', col: '#10b981' },
    { name: '69 Segmented CUDA Graphs', col: '#f59e0b' },
    { name: 'KISN-CS Compressed Debate', col: '#a78bfa' },
  ];
  stages.forEach((st, idx) => {
    const sy = b3.y + 34 + idx * 29;
    roundRect(ctx, b3.x + 10, sy, b3.w - 20, 23, 5);
    const activeStage = gpuU > 15 && ((Math.floor(animTick / 8) % 4) === idx);
    ctx.fillStyle = activeStage ? 'rgba(16,185,129,0.22)' : 'rgba(30,41,59,0.75)';
    ctx.fill();
    ctx.strokeStyle = activeStage ? st.col : '#253657';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = activeStage ? '#ffffff' : '#cbd5e1';
    ctx.font = '10.5px -apple-system, sans-serif';
    ctx.fillText(st.name, b3.x + 18, sy + 15);
  });
  ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px monospace';
  ctx.fillText(`GPU: ${Math.round(gpuU)}% | ${latest ? latest.gpu.power_w.toFixed(1) : '0.0'}W | ${latest ? Math.round(latest.gpu.temp_c) : 0}C`, b3.x + 12, b3.y + 160);

  requestAnimationFrame(drawPipeline);
}

setInterval(pollMetrics, 250);
pollMetrics();
drawPipeline();
</script>
</body>
</html>
"""


class VisualizerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _client_ip(self) -> str:
        cf_ip = (self.headers.get("CF-Connecting-IP") or "").strip()
        if cf_ip:
            return cf_ip
        xff = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        if xff:
            return xff
        return self.client_address[0] if self.client_address else "unknown"

    def _send_json(self, obj: dict, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_security_headers()
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/metrics"):
            self._send_json(SAMPLER.snapshot())
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if not self.path.startswith("/api/chat"):
            self._send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "invalid Content-Length"}, 400)
            return
        if PUBLIC_MODE and (length <= 0 or length > PUBLIC_MAX_BODY_BYTES):
            self._send_json({"error": f"Payload size must be 1..{PUBLIC_MAX_BODY_BYTES} bytes."}, 413)
            return

        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        body, status_code, err_msg = PUBLIC_GUARD.sanitize_chat_payload(raw_body)
        if body is None:
            self._send_json({"error": err_msg}, status_code)
            return

        allowed, gate_status, gate_msg = PUBLIC_GUARD.try_acquire_chat(self._client_ip())
        if not allowed:
            self._send_json({"error": gate_msg}, gate_status)
            return

        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=UPSTREAM_TIMEOUT_SECONDS)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            ctype = resp.getheader("Content-Type") or "text/event-stream"
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self._send_security_headers()
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                line = resp.readline()
                if not line:
                    break
                self.wfile.write(line)
                self.wfile.flush()
        except Exception as exc:
            self._send_json({"error": str(exc)}, 502)
        finally:
            conn.close()
            PUBLIC_GUARD.release_chat()


def main() -> None:
    SAMPLER.start()
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), VisualizerHandler)
    print(
        f"kisn_visualizer listening on http://{LISTEN_HOST}:{LISTEN_PORT} "
        f"(upstream={UPSTREAM_URL}, nvme={NVME_DEV}, public_mode={PUBLIC_MODE}, "
        f"max_concurrent={PUBLIC_MAX_CONCURRENT_CHATS}, rpm={PUBLIC_RATE_PER_MINUTE})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
