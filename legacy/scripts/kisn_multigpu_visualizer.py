#!/usr/bin/env python3
"""KISNnoichigeki — Mission-Control Live Visualizer for Heterogeneous Multi-GPU + DRAM + CPU.

Responsibilities (責務):
  - Serve a sleek, zero-dependency dark-obsidian web dashboard for heterogeneous
    multi-GPU + Host DRAM + CPU inference (e.g., AMD Threadripper PRO 3945WX
    12C/24T + 2x RTX 3090 x16 + 9x Tesla V100 PCIe Gen3 x4 OCuLink + 128 GiB DDR4):
      * Left pane: live streaming chat wired to the local OpenAI proxy with
        preset demo prompts, max_tokens selector (up to 32768), Stop button,
        and live per-token tok/s HUD.
      * Right pane:
          1. Luminous animated Bezier topology canvas showing real-time data flow
             across RTX 3090 #1 -> 9x Tesla V100 OCuLink array -> RTX 3090 #2
             (~10 KB/tok boundary transfer, zero TP AllReduce) and Host DRAM.
          2. 11-GPU live hardware deck (per-GPU util %, VRAM bar, temp, watts,
             PCIe link badge, active neon glow).
          3. 24-thread per-core live CPU equalizer spectrum (/proc/stat) +
             3 live telemetry sparklines (11-GPU Power, CPU %, Host DRAM).
  - Zero inference overhead and public-video-safe (no hostnames, IPs, UUIDs,
    or personal directory paths rendered).

Usage (使い方):
  KISN_UPSTREAM=http://127.0.0.1:8081 \\
  KISN_VIZ_PORT=8098 \\
    python3 scripts/kisn_multigpu_visualizer.py
"""

import http.client
import json
import os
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
UPSTREAM_URL = os.environ.get("KISN_UPSTREAM", "http://127.0.0.1:8081")
MODEL_ALIAS = os.environ.get("KISN_MODEL_ALIAS", "KISNnoichigeki-11GPU-DeepSeek-V4.1")
SAMPLE_INTERVAL_SECONDS = 0.35
UPSTREAM_TIMEOUT_SECONDS = 600
SECTOR_BYTES = 512

PARSED_UPSTREAM = urllib.parse.urlparse(UPSTREAM_URL)
UPSTREAM_HOST = PARSED_UPSTREAM.hostname or "127.0.0.1"
UPSTREAM_PORT = PARSED_UPSTREAM.port or 80


class MultiGpuSampler:
    """Background daemon polling all GPUs, per-thread CPU, Host DRAM, and NVMe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._prev_cpu: dict[str, tuple[int, int]] = {}
        self._prev_nvme_bytes = 0
        self._prev_t = time.monotonic()

    def _read_cpu_map(self) -> dict[str, tuple[int, int]]:
        out: dict[str, tuple[int, int]] = {}
        try:
            with open("/proc/stat", encoding="utf-8") as f:
                for line in f:
                    if not line.startswith("cpu"):
                        break
                    parts = line.split()
                    vals = [int(x) for x in parts[1:]]
                    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                    out[parts[0]] = (sum(vals), idle)
        except Exception:
            pass
        return out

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
        swap_t = info.get("SwapTotal", 0) / gib
        swap_u = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / gib
        return {
            "total_gib": round(total, 1),
            "used_gib": round(max(0.0, total - avail), 1),
            "avail_gib": round(avail, 1),
            "swap_total_gib": round(swap_t, 1),
            "swap_used_gib": round(max(0.0, swap_u), 1),
        }

    def _read_nvme_bytes(self) -> int:
        total = 0
        try:
            with open("/proc/diskstats", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 6 and parts[2].startswith("nvme") and "p" not in parts[2]:
                        total += int(parts[5]) * SECTOR_BYTES
        except OSError:
            pass
        return total

    def _read_gpus(self) -> list[dict]:
        gpus = []
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                text=True,
            ).strip()
            for line in out.splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) != 9:
                    continue
                def fval(s: str) -> float:
                    try:
                        return float(s)
                    except ValueError:
                        return 0.0
                name = p[1]
                is_3090 = "3090" in name
                short = "RTX 3090" if is_3090 else ("V100" if "V100" in name else name[:10])
                gpus.append({
                    "idx": int(p[0]),
                    "name": short,
                    "is_primary": is_3090,
                    "util": fval(p[2]),
                    "mem_used_mib": fval(p[3]),
                    "mem_total_mib": fval(p[4]),
                    "temp_c": fval(p[5]),
                    "power_w": fval(p[6]),
                    "pcie_gen": p[7],
                    "pcie_width": p[8],
                })
        except Exception:
            pass
        return gpus

    def start(self) -> None:
        self._prev_cpu = self._read_cpu_map()
        self._prev_nvme_bytes = self._read_nvme_bytes()
        self._prev_t = time.monotonic()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            time.sleep(SAMPLE_INTERVAL_SECONDS)
            now = time.monotonic()
            dt = max(1e-3, now - self._prev_t)
            cur_cpu = self._read_cpu_map()

            def calc_pct(key: str) -> float:
                c = cur_cpu.get(key)
                p = self._prev_cpu.get(key)
                if not c or not p:
                    return 0.0
                dtot = max(1, c[0] - p[0])
                didle = max(0, c[1] - p[1])
                return round(max(0.0, min(100.0, 100.0 * (1.0 - didle / dtot))), 1)

            cpu_total = calc_pct("cpu")
            core_keys = sorted(
                (k for k in cur_cpu if k != "cpu" and k[3:].isdigit()),
                key=lambda k: int(k[3:]),
            )
            cpu_cores = [calc_pct(k) for k in core_keys]
            self._prev_cpu = cur_cpu

            nvme_b = self._read_nvme_bytes()
            nvme_mbps = max(0.0, (nvme_b - self._prev_nvme_bytes) / (1024 * 1024) / dt)
            self._prev_nvme_bytes = nvme_b
            self._prev_t = now

            gpus = self._read_gpus()
            total_pwr = sum(g["power_w"] for g in gpus)
            avg_util = (sum(g["util"] for g in gpus) / len(gpus)) if gpus else 0.0
            vram_used_gib = sum(g["mem_used_mib"] for g in gpus) / 1024.0
            vram_total_gib = sum(g["mem_total_mib"] for g in gpus) / 1024.0

            snap = {
                "ts": time.time(),
                "cpu_pct": cpu_total,
                "cpu_cores": cpu_cores,
                "nvme_mbps": round(nvme_mbps, 1),
                "mem": self._read_mem(),
                "gpus": gpus,
                "summary": {
                    "gpu_count": len(gpus),
                    "total_power_w": round(total_pwr, 0),
                    "avg_util_pct": round(avg_util, 1),
                    "vram_used_gib": round(vram_used_gib, 1),
                    "vram_total_gib": round(vram_total_gib, 1),
                },
            }
            with self._lock:
                self._latest = snap

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._latest)


SAMPLER = MultiGpuSampler()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>KISNnoichigeki — 11-GPU Heterogeneous Mission Control</title>
<style>
  :root {
    --bg: #040812;
    --panel: rgba(11, 19, 36, 0.92);
    --card: rgba(16, 28, 52, 0.86);
    --border: rgba(56, 189, 248, 0.18);
    --border-hi: rgba(34, 211, 238, 0.55);
    --text: #e2e8f0;
    --muted: #8fa3bf;
    --cyan: #22d3ee;
    --teal: #14b8a6;
    --blue: #3b82f6;
    --amber: #f59e0b;
    --green: #10b981;
    --purple: #a78bfa;
    --rose: #fb7185;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, "Hiragino Sans", sans-serif;
    background:
      radial-gradient(ellipse 80% 50% at 20% 0%, rgba(34,211,238,0.09), transparent 60%),
      radial-gradient(ellipse 70% 50% at 85% 15%, rgba(167,139,250,0.09), transparent 60%),
      var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    background: linear-gradient(90deg, rgba(8,15,32,0.96) 0%, rgba(16,32,64,0.94) 55%, rgba(18,24,52,0.96) 100%);
    border-bottom: 1px solid rgba(34,211,238,0.25);
    padding: 9px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.45);
  }
  .brand h1 {
    font-size: 20px; font-weight: 800; letter-spacing: 0.5px; color: #fff;
    display: flex; align-items: center; gap: 10px;
  }
  .brand .glow-word {
    background: linear-gradient(90deg, #38bdf8, #2dd4bf, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .brand .tag {
    font-size: 10px; padding: 2px 9px; border-radius: 999px;
    background: rgba(34,211,238,0.12); color: var(--cyan);
    border: 1px solid rgba(34,211,238,0.45); font-weight: 700; letter-spacing: 0.7px;
  }
  .brand p { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .hud-strip { display: flex; align-items: center; gap: 10px; }
  .hud-box {
    padding: 5px 12px; border-radius: 10px;
    background: rgba(7, 13, 26, 0.85);
    border: 1px solid var(--border);
    min-width: 108px;
    text-align: right;
  }
  .hud-box.cyan { border-color: rgba(34,211,238,0.45); box-shadow: inset 0 0 14px rgba(34,211,238,0.08); }
  .hud-box .lbl { font-size: 9.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.7px; }
  .hud-box .val { font-size: 18px; font-weight: 800; font-variant-numeric: tabular-nums; color: #fff; }
  .hud-box.cyan .val { color: var(--cyan); text-shadow: 0 0 12px rgba(34,211,238,0.45); }
  .hud-box.purple .val { color: var(--purple); }
  .hud-box.green .val { color: var(--green); }
  .hud-box.amber .val { color: var(--amber); }

  main {
    flex: 1;
    display: grid;
    grid-template-columns: 37% 63%;
    gap: 11px;
    padding: 11px;
    min-height: 0;
  }
  .pane {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
    box-shadow: 0 8px 30px rgba(0,0,0,0.38);
  }
  .pane-title {
    padding: 8px 14px;
    border-bottom: 1px solid var(--border);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    color: var(--cyan);
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(15, 25, 48, 0.65);
  }
  .pane-title .sub { color: var(--muted); font-weight: 500; text-transform: none; letter-spacing: 0; font-size: 11px; }
  .live-dot {
    width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px;
    background: #475569; transition: 0.2s;
  }
  .live-dot.on { background: var(--green); box-shadow: 0 0 10px var(--green); }

  /* Chat pane */
  .presets {
    display: flex; gap: 6px; padding: 7px 10px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
    background: rgba(12, 22, 42, 0.6);
  }
  .preset-btn {
    font-size: 11px; padding: 4px 10px; border-radius: 7px;
    border: 1px solid rgba(56,189,248,0.28); background: rgba(20, 36, 68, 0.85); color: #cbd5e1;
    cursor: pointer; transition: 0.15s;
  }
  .preset-btn:hover { background: rgba(34,211,238,0.2); color: #fff; border-color: var(--cyan); }
  #chatLog {
    flex: 1; overflow-y: auto; padding: 11px 13px;
    display: flex; flex-direction: column; gap: 9px; font-size: 13px; line-height: 1.58;
  }
  .msg { padding: 10px 12px; border-radius: 10px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { background: linear-gradient(135deg, #162c56, #1c3668); border: 1px solid rgba(59,130,246,0.45); align-self: flex-end; max-width: 92%; }
  .msg.assistant { background: rgba(8, 15, 30, 0.88); border: 1px solid rgba(56,189,248,0.18); }
  .msg .meta { font-size: 11px; color: var(--cyan); margin-top: 6px; font-variant-numeric: tabular-nums; }
  .composer {
    display: flex; gap: 7px; padding: 9px 10px; border-top: 1px solid var(--border); background: rgba(7,13,26,0.92);
  }
  .composer input {
    flex: 1; background: #101d36; border: 1px solid rgba(56,189,248,0.25); color: #fff; border-radius: 8px;
    padding: 8px 11px; font-size: 13px; outline: none;
  }
  .composer input:focus { border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(34,211,238,0.15); }
  .composer select {
    background: #101d36; border: 1px solid rgba(56,189,248,0.25); color: #cbd5e1; border-radius: 8px; padding: 0 7px; font-size: 11.5px;
  }
  .composer button {
    background: linear-gradient(135deg, #06b6d4, #2563eb); color: #fff; border: none;
    border-radius: 8px; padding: 0 16px; font-weight: 700; font-size: 12.5px; cursor: pointer;
    box-shadow: 0 2px 10px rgba(6,182,212,0.3);
  }
  .composer button:disabled { opacity: 0.45; cursor: not-allowed; }

  /* Visualizer pane */
  .viz-body {
    flex: 1; padding: 9px 11px; display: flex; flex-direction: column; gap: 8px; min-height: 0; overflow-y: auto;
  }
  .canvas-box {
    background: radial-gradient(circle at 50% 45%, #0e1d3b 0%, #070e1d 100%);
    border: 1px solid rgba(34,211,238,0.24);
    border-radius: 11px;
    overflow: hidden;
  }
  #pipeCanvas { width: 100%; height: 186px; display: block; }

  /* 11-GPU Deck: 2 primary 3090s on top row? Or sleek 6x2 grid with 1 summary card! */
  .gpu-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 6px;
  }
  .gpu-tile {
    background: var(--card);
    border: 1px solid rgba(56,189,248,0.18);
    border-radius: 9px;
    padding: 6px 8px;
    font-variant-numeric: tabular-nums;
    transition: border-color 0.2s, box-shadow 0.2s, transform 0.2s;
  }
  .gpu-tile.primary {
    border-color: rgba(59,130,246,0.6);
    background: linear-gradient(160deg, rgba(23,44,88,0.92), rgba(14,27,56,0.92));
  }
  .gpu-tile.hot {
    border-color: var(--cyan);
    box-shadow: 0 0 12px rgba(34,211,238,0.28), inset 0 0 10px rgba(34,211,238,0.08);
  }
  .gpu-tile.summary-tile {
    background: linear-gradient(160deg, rgba(17,40,46,0.9), rgba(13,26,48,0.9));
    border-color: rgba(16,185,129,0.45);
  }
  .gpu-tile .top { display: flex; justify-content: space-between; align-items: center; font-size: 10.5px; font-weight: 700; }
  .gpu-tile .top .id { color: #fff; }
  .gpu-tile.primary .top .id { color: #7dd3fc; }
  .gpu-tile .top .pcie {
    font-size: 9px; font-weight: 600; padding: 1px 4px; border-radius: 4px;
    background: rgba(148,163,184,0.14); color: #cbd5e1;
  }
  .gpu-tile .top .pcie.warn { background: rgba(245,158,11,0.2); color: var(--amber); }
  .gpu-tile .bar { height: 5px; border-radius: 99px; background: rgba(15,23,42,0.9); overflow: hidden; margin: 5px 0 3px; }
  .gpu-tile .bar > div { height: 100%; background: linear-gradient(90deg, #14b8a6, #22d3ee); transition: width 0.25s; }
  .gpu-tile.primary .bar > div { background: linear-gradient(90deg, #3b82f6, #22d3ee); }
  .gpu-tile .vram-bar { height: 3px; border-radius: 99px; background: rgba(15,23,42,0.9); overflow: hidden; margin-bottom: 4px; }
  .gpu-tile .vram-bar > div { height: 100%; background: linear-gradient(90deg, #8b5cf6, #c084fc); }
  .gpu-tile .stats { display: flex; justify-content: space-between; font-size: 9.5px; color: var(--muted); }
  .gpu-tile .stats .hi { color: #e2e8f0; font-weight: 600; }

  .bottom-row {
    display: grid;
    grid-template-columns: 1.15fr 1fr 1fr;
    gap: 8px;
  }
  .chart-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 7px 10px;
  }
  .chart-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 3px; font-size: 10.5px; }
  .chart-head .title { color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; }
  .chart-head .num { font-size: 13.5px; font-weight: 800; font-variant-numeric: tabular-nums; }
  .spark { width: 100%; height: 58px; display: block; }
  .chart-sub { font-size: 10px; color: var(--muted); margin-top: 3px; display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1><span class="glow-word">KISNnoichigeki</span> <span class="tag">11-GPU HETEROGENEOUS TELEMETRY</span></h1>
    <p>AMD Threadripper PRO 3945WX (12C/24T) &bull; 2&times; RTX 3090 (x16) + 9&times; Tesla V100 (OCuLink Gen3) &bull; 128 GiB DDR4 &bull; 510 GB DeepSeek-V4.1</p>
  </div>
  <div class="hud-strip">
    <div class="hud-box cyan">
      <div class="lbl">Live Speed</div>
      <div class="val" id="liveToks">0.0 <span style="font-size:10.5px;font-weight:500;">tok/s</span></div>
    </div>
    <div class="hud-box purple">
      <div class="lbl">11-GPU VRAM</div>
      <div class="val" id="hdrVram">--/-- <span style="font-size:10px;font-weight:500;">GiB</span></div>
    </div>
    <div class="hud-box green">
      <div class="lbl">Host DRAM</div>
      <div class="val" id="hdrDram">--/-- <span style="font-size:10px;font-weight:500;">GiB</span></div>
    </div>
    <div class="hud-box amber">
      <div class="lbl">Total Power</div>
      <div class="val" id="hdrPower">-- <span style="font-size:10px;font-weight:500;">W</span></div>
    </div>
  </div>
</header>

<main>
  <!-- Left: Interactive Streaming Chat -->
  <section class="pane">
    <div class="pane-title">
      <span><span id="liveDot" class="live-dot"></span>Live Generation (-c 32768)</span>
      <span class="sub" id="chatStats">Ready</span>
    </div>
    <div class="presets">
      <button class="preset-btn" onclick="sendPreset('Explain in 5 concise bullet points why layer + hot-expert placement (~10 KB/tok boundary transfer) avoids Tensor Parallelism AllReduce stalls on mixed RTX 3090 + V100 PCIe Gen3 x4 hardware.')">Demo EN (Layer vs TP)</button>
      <button class="preset-btn" onclick="sendPreset('太宰治『走れメロス』のあらすじを300字程度で簡潔に説明してください。')">デモ JP（走れメロス）</button>
      <button class="preset-btn" onclick="sendPreset('日本の戦国時代から江戸幕府成立までの流れを、主要人物と年号を入れて分かりやすく解説してください。')">長文デモ（日本史）</button>
      <button class="preset-btn" onclick="clearChat()">Clear</button>
    </div>
    <div id="chatLog">
      <div class="msg assistant">Ready on heterogeneous 11-GPU + 128 GiB DDR4 workstation (2× RTX 3090 + 9× Tesla V100, -c 32768). Click a preset or type any prompt to watch all 11 GPUs, 24 CPU threads, and Host DRAM light up live at 20+ tok/s.</div>
    </div>
    <form class="composer" onsubmit="onSubmit(event)">
      <input id="promptInput" type="text" placeholder="Ask 11-GPU DeepSeek-V4.1 (20+ tok/s, up to 32K ctx)..." autocomplete="off" />
      <select id="maxTokSelect" title="Max output tokens">
        <option value="1024">1024 tok</option>
        <option value="2048">2048 tok</option>
        <option value="4096" selected>4096 tok</option>
        <option value="8192">8192 tok</option>
        <option value="16384">16384 tok</option>
        <option value="32768">32768 tok</option>
      </select>
      <button id="sendBtn" type="submit">Send</button>
      <button id="stopBtn" type="button" onclick="stopGen()" style="display:none;background:#dc2626;">Stop</button>
    </form>
  </section>

  <!-- Right: Mission Control Telemetry -->
  <section class="pane">
    <div class="pane-title">
      <span>Real-Time Multi-GPU Topology &bull; 11 GPUs &bull; 24 CPU Threads &bull; 128 GiB DDR4</span>
      <span class="sub" id="subSummary">Layer + Hot-Expert Placement (~10 KB/tok boundary)</span>
    </div>
    <div class="viz-body">
      <div class="canvas-box">
        <canvas id="pipeCanvas" width="920" height="186"></canvas>
      </div>

      <div class="gpu-grid" id="gpuGrid"></div>

      <div class="bottom-row">
        <div class="chart-card">
          <div class="chart-head">
            <span class="title">24-Thread CPU Spectrum (3945WX)</span>
            <span class="num" id="cpuNum" style="color:#22d3ee;">--%</span>
          </div>
          <canvas id="cpuBars" class="spark" width="300" height="58"></canvas>
          <div class="chart-sub">
            <span>Engram + Cold Staging</span>
            <span id="nvmeTxt">NVMe: -- MB/s</span>
          </div>
        </div>
        <div class="chart-card">
          <div class="chart-head">
            <span class="title">11-GPU Power Envelope</span>
            <span class="num" id="pwrNum" style="color:#f59e0b;">-- W</span>
          </div>
          <canvas id="pwrChart" class="spark" width="260" height="58"></canvas>
          <div class="chart-sub">
            <span id="avgUtilTxt">Avg GPU: --%</span>
            <span id="peakTempTxt">Peak: -- C</span>
          </div>
        </div>
        <div class="chart-card">
          <div class="chart-head">
            <span class="title">Host DDR4 Cold Pool</span>
            <span class="num" id="dramNum" style="color:#10b981;">-- GiB</span>
          </div>
          <canvas id="dramChart" class="spark" width="260" height="58"></canvas>
          <div class="chart-sub">
            <span id="dramAvail">Avail: -- GiB</span>
            <span id="swapTxt">Swap: --</span>
          </div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const MODEL_ALIAS = __MODEL_ALIAS_JSON__;
const HISTORY = 64;
const pwrHist = new Array(HISTORY).fill(0);
const dramHist = new Array(HISTORY).fill(0);
let latest = null;
let isGenerating = false;
let activeAbort = null;
const chatHistory = [];
const comets = [];
let tick = 0;

function clearChat() {
  stopGen();
  chatHistory.length = 0;
  document.getElementById('chatLog').innerHTML = '';
}
function stopGen() {
  if (activeAbort) { activeAbort.abort(); activeAbort = null; }
}
function sendPreset(t) {
  document.getElementById('promptInput').value = t;
  sendMessage(t);
}
function onSubmit(e) {
  e.preventDefault();
  const inp = document.getElementById('promptInput');
  const t = inp.value.trim();
  if (!t || isGenerating) return;
  inp.value = '';
  sendMessage(t);
}

async function sendMessage(text) {
  if (isGenerating) return;
  isGenerating = true;
  const btn = document.getElementById('sendBtn');
  const stopBtn = document.getElementById('stopBtn');
  const maxTokens = parseInt(document.getElementById('maxTokSelect').value, 10) || 4096;
  btn.disabled = true;
  stopBtn.style.display = 'inline-block';

  const log = document.getElementById('chatLog');
  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = text;
  log.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const bodySpan = document.createElement('span');
  const metaDiv = document.createElement('div');
  metaDiv.className = 'meta';
  metaDiv.textContent = `Running across 11 GPUs + Host DRAM (max ${maxTokens} tokens)...`;
  aDiv.appendChild(bodySpan);
  aDiv.appendChild(metaDiv);
  log.appendChild(aDiv);
  log.scrollTop = log.scrollHeight;

  const t0 = performance.now();
  let tFirst = 0, tokCount = 0, finalTimings = null;
  activeAbort = new AbortController();
  const reqMessages = chatHistory.concat([{ role: 'user', content: text }]);

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      signal: activeAbort.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: MODEL_ALIAS,
        messages: reqMessages,
        stream: true,
        temperature: 0.0,
        max_tokens: maxTokens,
        stream_options: { include_usage: true }
      })
    });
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
            const tps = tokCount / genSec;
            document.getElementById('liveToks').innerHTML = tps.toFixed(1) + ' <span style="font-size:10.5px;font-weight:500;">tok/s</span>';
            document.getElementById('chatStats').textContent = `${tokCount} chunks • ${genSec.toFixed(1)}s`;
            metaDiv.textContent = `Live: ${tps.toFixed(2)} tok/s (${tokCount} chunks, ${genSec.toFixed(1)}s)`;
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
    document.getElementById('liveToks').innerHTML = exactTps.toFixed(2) + ' <span style="font-size:10.5px;font-weight:500;">tok/s</span>';
    metaDiv.textContent = `Done: ${exactTps.toFixed(2)} tok/s (${exactN} tokens, TTFT ${tFirst ? ((tFirst-t0)/1000).toFixed(2) : '--'}s, total ${totalSec.toFixed(1)}s)`;
    document.getElementById('chatStats').textContent = `Last: ${exactTps.toFixed(2)} tok/s`;
    chatHistory.push({ role: 'user', content: text }, { role: 'assistant', content: bodySpan.textContent });
  } catch (err) {
    metaDiv.textContent = (err.name === 'AbortError') ? `Stopped (${tokCount} chunks)` : ('Error: ' + err.message);
  } finally {
    activeAbort = null;
    isGenerating = false;
    btn.disabled = false;
    stopBtn.style.display = 'none';
  }
}

function renderGpuGrid(gpus, summary, mem) {
  const grid = document.getElementById('gpuGrid');
  if (grid.children.length !== gpus.length + 1) {
    grid.innerHTML = '';
    // Put the 2 RTX 3090 primaries first for clean visual symmetry, followed by 9 V100s + 1 Host DRAM summary tile (= 12 tiles = exact 6x2 grid!)
    const ordered = [...gpus.filter(g => g.is_primary), ...gpus.filter(g => !g.is_primary)];
    ordered.forEach((g) => {
      const div = document.createElement('div');
      div.className = 'gpu-tile' + (g.is_primary ? ' primary' : '');
      div.id = 'gtile-' + g.idx;
      div.innerHTML = `
        <div class="top"><span class="id">GPU${g.idx} ${g.name}</span><span class="pcie" id="gpcie-${g.idx}"></span></div>
        <div class="bar"><div id="gutilb-${g.idx}" style="width:0%"></div></div>
        <div class="vram-bar"><div id="gvramb-${g.idx}" style="width:0%"></div></div>
        <div class="stats"><span class="hi" id="gu-${g.idx}">0%</span><span id="gm-${g.idx}">0G</span><span id="gp-${g.idx}">0W</span><span id="gt-${g.idx}">0C</span></div>
      `;
      grid.appendChild(div);
    });
    const hostTile = document.createElement('div');
    hostTile.className = 'gpu-tile summary-tile';
    hostTile.id = 'gtile-host';
    hostTile.innerHTML = `
      <div class="top"><span class="id" style="color:#34d399;">HOST DRAM</span><span class="pcie">DDR4</span></div>
      <div class="bar"><div id="hdram-b" style="width:0%;background:linear-gradient(90deg,#10b981,#34d399);"></div></div>
      <div class="vram-bar"><div id="hcpu-b" style="width:0%;background:linear-gradient(90deg,#22d3ee,#38bdf8);"></div></div>
      <div class="stats"><span class="hi" id="hdram-u">--G</span><span id="hdram-t">/--G</span><span id="hcpu-u">CPU --%</span></div>
    `;
    grid.appendChild(hostTile);
  }
  gpus.forEach((g) => {
    const tile = document.getElementById('gtile-' + g.idx);
    if (!tile) return;
    tile.className = 'gpu-tile' + (g.is_primary ? ' primary' : '') + (g.util > 12 ? ' hot' : '');
    const pcieEl = document.getElementById('gpcie-' + g.idx);
    pcieEl.textContent = `G${g.pcie_gen}×${g.pcie_width}`;
    pcieEl.className = 'pcie' + ((!g.is_primary && parseInt(g.pcie_width, 10) < 4) ? ' warn' : '');
    document.getElementById('gutilb-' + g.idx).style.width = Math.min(100, g.util).toFixed(0) + '%';
    const vpct = g.mem_total_mib > 0 ? (100 * g.mem_used_mib / g.mem_total_mib) : 0;
    document.getElementById('gvramb-' + g.idx).style.width = Math.min(100, vpct).toFixed(0) + '%';
    document.getElementById('gu-' + g.idx).textContent = `${Math.round(g.util)}%`;
    document.getElementById('gm-' + g.idx).textContent = `${(g.mem_used_mib/1024).toFixed(1)}G`;
    document.getElementById('gp-' + g.idx).textContent = `${Math.round(g.power_w)}W`;
    document.getElementById('gt-' + g.idx).textContent = `${Math.round(g.temp_c)}°`;
  });
  if (mem) {
    const mpct = mem.total_gib > 0 ? (100 * mem.used_gib / mem.total_gib) : 0;
    document.getElementById('hdram-b').style.width = Math.min(100, mpct).toFixed(0) + '%';
    document.getElementById('hcpu-b').style.width = Math.min(100, latest ? latest.cpu_pct : 0).toFixed(0) + '%';
    document.getElementById('hdram-u').textContent = `${mem.used_gib.toFixed(0)}G`;
    document.getElementById('hdram-t').textContent = `/${mem.total_gib.toFixed(0)}G`;
    document.getElementById('hcpu-u').textContent = `CPU ${Math.round(latest ? latest.cpu_pct : 0)}%`;
  }
}

function drawCpuSpectrum(cores) {
  const c = document.getElementById('cpuBars');
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  if (!cores || !cores.length) return;
  const n = cores.length;
  const gap = 2.5;
  const bw = Math.max(4, (w - gap * (n - 1)) / n);
  cores.forEach((v, i) => {
    const bh = Math.max(3, (v / 100) * (h - 6));
    const x = i * (bw + gap);
    const y = h - bh;
    const grad = ctx.createLinearGradient(0, h, 0, y);
    grad.addColorStop(0, '#0284c7');
    grad.addColorStop(0.6, '#22d3ee');
    grad.addColorStop(1, v > 70 ? '#f59e0b' : '#34d399');
    ctx.fillStyle = grad;
    ctx.fillRect(x, y, bw, bh);
  });
}

function drawSpark(id, data, maxVal, stroke, fill) {
  const c = document.getElementById(id);
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148,163,184,0.10)';
  ctx.lineWidth = 1;
  for (let i = 1; i <= 2; i++) {
    const y = (h / 3) * i;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  ctx.beginPath();
  data.forEach((v, i) => {
    const x = (i / (data.length - 1)) * w;
    const y = h - Math.max(2, Math.min(h - 2, (v / Math.max(1, maxVal)) * (h - 6) + 2));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke();
  ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
  ctx.fillStyle = fill; ctx.fill();
}

async function pollMetrics() {
  try {
    const r = await fetch('/api/metrics');
    const d = await r.json();
    if (!d || !d.gpus) return;
    latest = d;
    pwrHist.push(d.summary.total_power_w); pwrHist.shift();
    dramHist.push(d.mem.used_gib); dramHist.shift();

    const active = isGenerating || d.summary.avg_util_pct > 5;
    document.getElementById('liveDot').className = 'live-dot' + (active ? ' on' : '');

    document.getElementById('hdrVram').innerHTML = `${d.summary.vram_used_gib.toFixed(0)}/${d.summary.vram_total_gib.toFixed(0)} <span style="font-size:10px;font-weight:500;">GiB</span>`;
    document.getElementById('hdrDram').innerHTML = `${d.mem.used_gib.toFixed(0)}/${d.mem.total_gib.toFixed(0)} <span style="font-size:10px;font-weight:500;">GiB</span>`;
    document.getElementById('hdrPower').innerHTML = `${Math.round(d.summary.total_power_w)} <span style="font-size:10px;font-weight:500;">W</span>`;

    const peakT = d.gpus.length ? Math.max(...d.gpus.map(g => g.temp_c)) : 0;
    document.getElementById('pwrNum').textContent = `${Math.round(d.summary.total_power_w)} W`;
    document.getElementById('avgUtilTxt').textContent = `Avg GPU: ${d.summary.avg_util_pct.toFixed(1)}%`;
    document.getElementById('peakTempTxt').textContent = `Peak: ${Math.round(peakT)}°C`;

    document.getElementById('cpuNum').textContent = `${d.cpu_pct.toFixed(1)}%`;
    document.getElementById('nvmeTxt').textContent = `NVMe: ${d.nvme_mbps.toFixed(1)} MB/s`;

    document.getElementById('dramNum').textContent = `${d.mem.used_gib.toFixed(1)} GiB`;
    document.getElementById('dramAvail').textContent = `Avail: ${d.mem.avail_gib.toFixed(1)} GiB`;
    document.getElementById('swapTxt').textContent = `Swap: ${d.mem.swap_used_gib.toFixed(1)}/${d.mem.swap_total_gib.toFixed(1)}G`;

    renderGpuGrid(d.gpus, d.summary, d.mem);
    drawCpuSpectrum(d.cpu_cores);
    drawSpark('pwrChart', pwrHist, Math.max(950, ...pwrHist) * 1.12, '#f59e0b', 'rgba(245,158,11,0.18)');
    drawSpark('dramChart', dramHist, Math.max(128, d.mem.total_gib), '#10b981', 'rgba(16,185,129,0.18)');
  } catch (_) {}
}

function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function quadPt(p0, p1, p2, t) {
  const mt = 1 - t;
  return {
    x: mt * mt * p0.x + 2 * mt * t * p1.x + t * t * p2.x,
    y: mt * mt * p0.y + 2 * mt * t * p1.y + t * t * p2.y,
  };
}

function drawPipe() {
  tick++;
  const c = document.getElementById('pipeCanvas');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);

  // Subtle sci-fi coordinate grid
  ctx.strokeStyle = 'rgba(56,189,248,0.04)';
  ctx.lineWidth = 1;
  for (let x = 24; x < W; x += 28) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 24; y < H; y += 28) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  const avgU = latest ? latest.summary.avg_util_pct : 0;
  const active = isGenerating || avgU > 5;

  const p3090a = { x: 18,  y: 18, w: 184, h: 150 };
  const pv100  = { x: 274, y: 18, w: 256, h: 150 };
  const p3090b = { x: 600, y: 18, w: 146, h: 150 };
  const pdram  = { x: 774, y: 18, w: 130, h: 150 };

  const paths = [
    { p0: {x:p3090a.x+p3090a.w, y:62},  p1: {x:238, y:42},  p2: {x:pv100.x, y:62},  col: '#22d3ee', lbl: '~10 KB/tok' },
    { p0: {x:pv100.x+pv100.w,   y:62},  p1: {x:565, y:42},  p2: {x:p3090b.x, y:62}, col: '#38bdf8', lbl: '~10 KB/tok' },
    { p0: {x:p3090a.x+p3090a.w, y:126}, p1: {x:238, y:146}, p2: {x:pv100.x, y:126}, col: '#2dd4bf', lbl: 'Hot Exps' },
    { p0: {x:pv100.x+pv100.w,   y:126}, p1: {x:565, y:146}, p2: {x:p3090b.x, y:126},col: '#a78bfa', lbl: 'L21–39' },
    { p0: {x:pdram.x,           y:94},  p1: {x:760, y:94},  p2: {x:p3090b.x+p3090b.w, y:94}, col: '#10b981', lbl: 'Cold' },
  ];

  // Draw glowing Bezier highways
  paths.forEach((pa) => {
    ctx.strokeStyle = active ? pa.col : 'rgba(100,116,139,0.35)';
    ctx.globalAlpha = active ? 0.55 : 0.4;
    ctx.lineWidth = active ? 2.2 : 1.3;
    ctx.beginPath();
    ctx.moveTo(pa.p0.x, pa.p0.y);
    ctx.quadraticCurveTo(pa.p1.x, pa.p1.y, pa.p2.x, pa.p2.y);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(pa.lbl, pa.p1.x, pa.p1.y - 6);
  });

  // Spawn comet-trail data packets
  if (active && Math.random() < 0.85) {
    comets.push({ pidx: Math.floor(Math.random() * paths.length), t: 0, spd: 0.022 + Math.random() * 0.016 });
  }
  for (let i = comets.length - 1; i >= 0; i--) {
    const cm = comets[i];
    cm.t += cm.spd;
    if (cm.t >= 1) { comets.splice(i, 1); continue; }
    const pa = paths[cm.pidx];
    for (let s = 4; s >= 0; s--) {
      const tt = Math.max(0, cm.t - s * 0.035);
      const pt = quadPt(pa.p0, pa.p1, pa.p2, tt);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, s === 0 ? 3.6 : (3.0 - s * 0.5), 0, Math.PI * 2);
      ctx.fillStyle = pa.col;
      ctx.globalAlpha = s === 0 ? 1 : (0.55 - s * 0.11);
      if (s === 0) { ctx.shadowColor = pa.col; ctx.shadowBlur = 10; }
      ctx.fill();
      ctx.shadowBlur = 0;
    }
    ctx.globalAlpha = 1;
  }

  const gpus = latest ? latest.gpus : [];
  const prim = gpus.filter(g => g.is_primary);
  const v100s = gpus.filter(g => !g.is_primary);

  // Node 1: RTX 3090 #1
  rrect(ctx, p3090a.x, p3090a.y, p3090a.w, p3090a.h, 11);
  ctx.fillStyle = 'rgba(16, 33, 68, 0.92)'; ctx.fill();
  ctx.strokeStyle = (prim[0] && prim[0].util > 12) ? '#38bdf8' : 'rgba(59,130,246,0.55)';
  ctx.lineWidth = (prim[0] && prim[0].util > 12) ? 2.2 : 1.3; ctx.stroke();
  ctx.fillStyle = '#38bdf8'; ctx.font = 'bold 11.5px -apple-system, sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('RTX 3090 #1 (24 GB x16)', p3090a.x + 11, p3090a.y + 22);
  ctx.fillStyle = '#cbd5e1'; ctx.font = '10.5px -apple-system, sans-serif';
  ctx.fillText('• Layers 0–20 Dense + MLA', p3090a.x + 11, p3090a.y + 44);
  ctx.fillText('• Shared Experts + KV (-c 32K)', p3090a.x + 11, p3090a.y + 62);
  ctx.fillText('• Host Cold Staging (1 GB)', p3090a.x + 11, p3090a.y + 80);
  if (prim[0]) {
    rrect(ctx, p3090a.x + 10, p3090a.y + 96, p3090a.w - 20, 42, 7);
    ctx.fillStyle = 'rgba(56,189,248,0.10)'; ctx.fill();
    ctx.fillStyle = '#7dd3fc'; ctx.font = 'bold 12px monospace';
    ctx.fillText(`UTIL ${Math.round(prim[0].util)}%  ${Math.round(prim[0].power_w)}W`, p3090a.x + 18, p3090a.y + 114);
    ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px monospace';
    ctx.fillText(`VRAM ${(prim[0].mem_used_mib/1024).toFixed(1)}G | ${Math.round(prim[0].temp_c)}°C`, p3090a.x + 18, p3090a.y + 130);
  }

  // Node 2: 9x Tesla V100 OCuLink Fabric
  rrect(ctx, pv100.x, pv100.y, pv100.w, pv100.h, 11);
  ctx.fillStyle = 'rgba(13, 28, 52, 0.92)'; ctx.fill();
  ctx.strokeStyle = active ? '#2dd4bf' : 'rgba(20,184,166,0.45)';
  ctx.lineWidth = active ? 2.2 : 1.3; ctx.stroke();
  ctx.fillStyle = '#2dd4bf'; ctx.font = 'bold 11.5px -apple-system, sans-serif';
  ctx.fillText('9× TESLA V100-SXM2 (144 GB HBM2)', pv100.x + 11, pv100.y + 22);
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px -apple-system, sans-serif';
  ctx.fillText('Hot Routed Experts • OCuLink PCIe Gen3 • Zero TP Stall', pv100.x + 11, pv100.y + 39);
  for (let i = 0; i < 9; i++) {
    const col = i % 3, row = Math.floor(i / 3);
    const rx = pv100.x + 12 + col * 80, ry = pv100.y + 49 + row * 31;
    const g = v100s[i];
    const u = g ? g.util : 0;
    rrect(ctx, rx, ry, 72, 24, 5);
    const glow = u > 12;
    ctx.fillStyle = glow ? 'rgba(20,184,166,0.30)' : 'rgba(23,37,68,0.85)';
    ctx.fill();
    ctx.strokeStyle = glow ? '#22d3ee' : 'rgba(56,189,248,0.22)';
    ctx.lineWidth = glow ? 1.4 : 1; ctx.stroke();
    ctx.fillStyle = glow ? '#ffffff' : '#cbd5e1';
    ctx.font = 'bold 10px monospace';
    ctx.fillText(`V${i} ${Math.round(u)}%`, rx + 6, ry + 11);
    ctx.fillStyle = '#94a3b8'; ctx.font = '9px monospace';
    ctx.fillText(g ? `${Math.round(g.power_w)}W ${Math.round(g.temp_c)}°` : '--', rx + 6, ry + 21);
  }

  // Node 3: RTX 3090 #2
  rrect(ctx, p3090b.x, p3090b.y, p3090b.w, p3090b.h, 11);
  ctx.fillStyle = 'rgba(16, 33, 68, 0.92)'; ctx.fill();
  ctx.strokeStyle = (prim[1] && prim[1].util > 12) ? '#a78bfa' : 'rgba(139,92,246,0.55)';
  ctx.lineWidth = (prim[1] && prim[1].util > 12) ? 2.2 : 1.3; ctx.stroke();
  ctx.fillStyle = '#c4b5fd'; ctx.font = 'bold 11.5px -apple-system, sans-serif';
  ctx.fillText('RTX 3090 #2', p3090b.x + 10, p3090b.y + 22);
  ctx.fillStyle = '#cbd5e1'; ctx.font = '10px -apple-system, sans-serif';
  ctx.fillText('• Layers 21–39', p3090b.x + 10, p3090b.y + 44);
  ctx.fillText('• Output LM Head', p3090b.x + 10, p3090b.y + 61);
  ctx.fillText('• Dual Sched=5', p3090b.x + 10, p3090b.y + 78);
  if (prim[1]) {
    rrect(ctx, p3090b.x + 9, p3090b.y + 96, p3090b.w - 18, 42, 7);
    ctx.fillStyle = 'rgba(167,139,250,0.12)'; ctx.fill();
    ctx.fillStyle = '#ddd6fe'; ctx.font = 'bold 11.5px monospace';
    ctx.fillText(`${Math.round(prim[1].util)}%  ${Math.round(prim[1].power_w)}W`, p3090b.x + 15, p3090b.y + 114);
    ctx.fillStyle = '#94a3b8'; ctx.font = '10px monospace';
    ctx.fillText(`${(prim[1].mem_used_mib/1024).toFixed(1)}G | ${Math.round(prim[1].temp_c)}°C`, p3090b.x + 15, p3090b.y + 130);
  }

  // Node 4: Host DRAM + Threadripper CPU
  rrect(ctx, pdram.x, pdram.y, pdram.w, pdram.h, 11);
  ctx.fillStyle = 'rgba(11, 34, 38, 0.92)'; ctx.fill();
  ctx.strokeStyle = active ? '#10b981' : 'rgba(16,185,129,0.45)';
  ctx.lineWidth = active ? 2 : 1.3; ctx.stroke();
  ctx.fillStyle = '#34d399'; ctx.font = 'bold 11px -apple-system, sans-serif';
  ctx.fillText('DRAM + CPU', pdram.x + 10, pdram.y + 22);
  ctx.fillStyle = '#cbd5e1'; ctx.font = '10px -apple-system, sans-serif';
  ctx.fillText('• Cold Experts', pdram.x + 10, pdram.y + 44);
  ctx.fillText('• 64.5G Engram', pdram.x + 10, pdram.y + 61);
  ctx.fillText('• 3945WX 24T', pdram.x + 10, pdram.y + 78);
  rrect(ctx, pdram.x + 9, pdram.y + 96, pdram.w - 18, 42, 7);
  ctx.fillStyle = 'rgba(16,185,129,0.12)'; ctx.fill();
  ctx.fillStyle = '#6ee7b7'; ctx.font = 'bold 11.5px monospace';
  ctx.fillText(latest ? `${latest.mem.used_gib.toFixed(0)}/${latest.mem.total_gib.toFixed(0)}G` : '--', pdram.x + 15, pdram.y + 114);
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px monospace';
  ctx.fillText(latest ? `CPU ${latest.cpu_pct.toFixed(0)}%` : 'CPU --%', pdram.x + 15, pdram.y + 130);

  requestAnimationFrame(drawPipe);
}

setInterval(pollMetrics, 350);
pollMetrics();
drawPipe();
</script>
</body>
</html>
"""


class MultiGpuVizHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, obj: dict, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.replace("__MODEL_ALIAS_JSON__", json.dumps(MODEL_ALIAS)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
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
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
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
            self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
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


def main() -> None:
    SAMPLER.start()
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), MultiGpuVizHandler)
    print(f"kisn_multigpu_visualizer listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_URL}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
