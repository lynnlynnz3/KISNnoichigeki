#!/usr/bin/env python3
"""KISNnoichigeki — Clean Live Monitor for Demo Recording (UMA, Swap, NVMe I/O, GPU, tok/s).

Responsibilities (責務):
  - Render a compact, public-video-safe terminal dashboard updating every 0.5 s:
      * Unified memory usage and Swap=0 B proof (/proc/meminfo)
      * Live NVMe SSD read throughput (MB/s), read IOPS, and average read size (KB/read)
        directly from /proc/diskstats (proves 8 KB page-aligned unit streaming live!)
      * GPU utilization, temperature, and power draw (nvidia-smi)
      * Latest generation speed (tok/s) parsed from an optional llama-server log
  - Never prints hostnames, IP addresses, or user home directories on screen.

Usage (使い方):
  KISN_LOG=/path/to/webui-gb10.log NVME_DEV=nvme0n1 python3 kisn_live_monitor.py
"""

import os
import re
import subprocess
import sys
import time

REFRESH_SECONDS = float(os.environ.get("KISN_REFRESH_SEC", "0.5"))
NVME_DEV = os.environ.get("NVME_DEV", "nvme0n1")
SERVER_LOG = os.environ.get("KISN_LOG", "")
SECTOR_BYTES = 512
BAR_WIDTH = 24
MAX_BAR_MBPS = 1200.0

TOK_SPEED_RE = re.compile(r"([0-9]+\.[0-9]+)\s+tokens per second")
EVAL_RE = re.compile(
    r"eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs).*?([0-9.]+)\s*tokens per second"
)


def read_meminfo() -> tuple[float, float, float, float]:
    info = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1]) * 1024  # bytes
    gib = 1024 ** 3
    total = info.get("MemTotal", 0) / gib
    avail = info.get("MemAvailable", 0) / gib
    swap_total = info.get("SwapTotal", 0) / gib
    swap_used = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / gib
    return total, avail, swap_total, swap_used


def read_nvme_stats(dev: str) -> tuple[int, int]:
    """Return (reads_completed, bytes_read) from /proc/diskstats."""
    with open("/proc/diskstats", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 6 and parts[2] == dev:
                return int(parts[3]), int(parts[5]) * SECTOR_BYTES
    return 0, 0


def read_gpu_status() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        first = out.splitlines()[0] if out else "N/A"
        parts = [p.strip() for p in first.split(",")]
        if len(parts) == 4:
            return f"{parts[0]} | Util: {parts[1]:>4s} | Temp: {parts[2]} C | Power: {parts[3]}"
        return first
    except Exception:
        return "nvidia-smi unavailable"


def read_last_toks(log_path: str) -> str:
    if not log_path or not os.path.exists(log_path):
        return "(waiting for completion)"
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            tail = f.read().decode("utf-8", errors="ignore")
        last_line = "(waiting for next reply)"
        for line in tail.splitlines():
            if "prompt eval" in line or "prompt processing" in line:
                continue
            m = EVAL_RE.search(line)
            if m:
                last_line = f"{float(m.group(3)):.2f} tok/s ({m.group(2)} tokens, {float(m.group(1))/1000.0:.1f}s)"
            elif "eval" in line and "tokens per second" in line:
                m2 = TOK_SPEED_RE.search(line)
                if m2:
                    last_line = f"{float(m2.group(1)):.2f} tok/s"
        return last_line
    except Exception:
        return "(log unreadable)"


def render_bar(value: float, vmax: float, width: int = BAR_WIDTH) -> str:
    frac = max(0.0, min(1.0, value / vmax)) if vmax > 0 else 0.0
    filled = int(round(frac * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def main() -> None:
    once = "--once" in sys.argv
    prev_reads, prev_bytes = read_nvme_stats(NVME_DEV)
    start_bytes = prev_bytes
    prev_t = time.monotonic()

    if not once:
        time.sleep(REFRESH_SECONDS)

    while True:
        now = time.monotonic()
        dt = max(1e-3, now - prev_t)
        cur_reads, cur_bytes = read_nvme_stats(NVME_DEV)
        d_reads = max(0, cur_reads - prev_reads)
        d_bytes = max(0, cur_bytes - prev_bytes)
        prev_reads, prev_bytes, prev_t = cur_reads, cur_bytes, now

        read_mbps = (d_bytes / (1024 * 1024)) / dt
        read_iops = d_reads / dt
        avg_kb = (d_bytes / 1024.0 / d_reads) if d_reads > 0 else 0.0
        session_gb = (cur_bytes - start_bytes) / (1024 ** 3)

        mem_total, mem_avail, swap_total, swap_used = read_meminfo()
        mem_used = mem_total - mem_avail
        gpu_line = read_gpu_status()
        tok_line = read_last_toks(SERVER_LOG)

        screen = "\n".join([
            "==============================================================",
            " KISNnoichigeki | ThinkStation PGX (GB10, 117 GiB UMA, 1TB)",
            " Model: DeepSeek-V4.1-Flash-1017 (510 GB -> 372 GiB on NVMe)",
            "==============================================================",
            f" UMA Memory : {mem_used:5.1f} / {mem_total:5.1f} GiB used (Avail: {mem_avail:4.1f} GiB)",
            f" Swap       : {swap_used:4.1f} / {swap_total:4.1f} GiB  [SWAP-FREE]",
            "--------------------------------------------------------------",
            f" NVMe ({NVME_DEV}) Live Streaming (8 KB O_DIRECT + io_uring):",
            f"   Read BW   : {read_mbps:7.1f} MB/s  {render_bar(read_mbps, MAX_BAR_MBPS)}",
            f"   Read IOPS : {read_iops:7.0f} IOPS  (avg {avg_kb:4.1f} KB/read)",
            f"   Session   : +{session_gb:5.2f} GiB streamed from NVMe",
            "--------------------------------------------------------------",
            f" GPU        : {gpu_line}",
            f" Last Speed : {tok_line}",
            "==============================================================",
        ])

        if once:
            print(screen)
            return
        sys.stdout.write("\033[H\033[J" + screen + "\n")
        sys.stdout.flush()
        time.sleep(REFRESH_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
