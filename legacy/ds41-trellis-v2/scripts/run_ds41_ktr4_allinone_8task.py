#!/usr/bin/env python3
"""DS41 KTR4 v3.1 All-in-One 8-Task Apples-to-Apples Benchmark on 1x DGX Spark.

責務 (Responsibility):
  - KTR3 で 32.78 (Code) / 36.69 (Sequence) / 38.03 tok/s (Vision JSON) を実測した
    `bench8_ktr3_dspark_vision_grouped_gb10.json` と完全同一の 8 課題
    (Code_Python, Sequence_Math, EN_Tech, JA_Science, JA_Chat, Long_Prefill_512,
     Vision_Camera_Panel_JA, Vision_Chart_JSON) を、KTR4 v3.1 (DSpark 二重一致 +
     4.5 MiB io_uring + T=1 72x atomicAdd 削減 + ルータ重み選別) で単機ローカル NVMe 上実行する。
  - `Swap == 0 B`、各課題の `pp`/`tg`/`accept%`/生成全文、および `[KTR4_ECC]`/`[KTR4_PROF]`
    ログを JSON へ保存し、終了時に必ずサーバを停止する。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

kServerBin = "/home/lynn/q397-deepseek41-official-r821/build-r869-h64vq/bin/llama-server"
kKtr4LibDir = "/tmp/ds41_ktr4_live"
kModelGguf = "/media/lynn/storage/ds41_1214_official/gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf"
kDraftGguf = "/media/lynn/storage/ds41_1214_official/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
kMmprojGguf = "/media/lynn/storage/ds41_1214_official/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
kChatTemplate = "/tmp/ktr4_work/ds41_1214.jinja"
kTrellisDir = "/home/lynn/ds41_1214_ktr3_97g"
kExactPackDir = "/home/lynn/ds41_1214_exact_pack"
kH64StubDir = "/home/lynn/ds41_1214_meta_h64_stub"
kDefaultMaxTokens = 128
kImgWidthPx = 640
kImgHeightPx = 360


def read_mem_info() -> dict[str, int]:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])
    return {
        "mem_total_mib": info.get("MemTotal", 0) // 1024,
        "mem_avail_mib": info.get("MemAvailable", 0) // 1024,
        "swap_used_kib": info.get("SwapTotal", 0) - info.get("SwapFree", 0),
    }


def wait_server_ready(proc: subprocess.Popen, port: int, timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"llama-server exited prematurely with rc={rc}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("status") == "ok":
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"llama-server on port {port} timed out after {timeout_s}s")


def _load_font(size_px: int) -> Any:
    from PIL import ImageFont

    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size_px)
    return ImageFont.load_default()


def make_camera_panel_png_b64() -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (kImgWidthPx, kImgHeightPx), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    f_lg = _load_font(36)
    f_md = _load_font(26)
    draw.rectangle([0, 0, kImgWidthPx, 72], fill=(22, 62, 128))
    draw.text((24, 16), "GATE B2  |  PLATFORM 3", fill=(255, 255, 255), font=f_lg)
    draw.ellipse([48, 110, 168, 230], fill=(215, 45, 45), outline=(120, 20, 20), width=4)
    draw.text((62, 245), "ALARM OFF", fill=(40, 40, 40), font=f_md)
    draw.rectangle([450, 110, 570, 230], fill=(35, 165, 75), outline=(20, 100, 45), width=4)
    draw.text((456, 245), "POWER ON", fill=(40, 40, 40), font=f_md)
    draw.text((210, 120), "TEMP: 24.5 C", fill=(20, 20, 20), font=f_md)
    draw.text((210, 168), "TIME: 10:45 AM", fill=(20, 20, 20), font=f_md)
    draw.text((210, 216), "STATUS: NORMAL", fill=(25, 130, 55), font=f_md)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_bar_chart_png_b64() -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (kImgWidthPx, kImgHeightPx), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(28)
    f_lbl = _load_font(22)
    draw.text((160, 16), "SYSTEM MONITOR (%)", fill=(20, 20, 20), font=f_title)
    bars = [
        ("CPU", 42, (52, 120, 214)),
        ("GPU", 88, (220, 72, 60)),
        ("MEM", 65, (46, 160, 92)),
        ("DISK", 31, (230, 155, 35)),
    ]
    base_y, max_h = 300, 200
    draw.line([(60, base_y), (580, base_y)], fill=(40, 40, 40), width=3)
    for idx, (name, pct, color) in enumerate(bars):
        x0, x1 = 95 + idx * 125, 170 + idx * 125
        y0 = base_y - int(max_h * pct / 100.0)
        draw.rectangle([x0, y0, x1, base_y], fill=color, outline=(30, 30, 30), width=2)
        draw.text((x0 + 12, y0 - 30), f"{pct}%", fill=(20, 20, 20), font=f_lbl)
        draw.text((x0 + 12, base_y + 10), name, fill=(20, 20, 20), font=f_lbl)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def post_chat(port: int, messages: list[dict[str, Any]], max_tokens: int, timeout_s: float = 240.0) -> tuple[dict[str, Any], float]:
    payload = json.dumps(
        {
            "model": "ds41-ktr4-dspark-vision",
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18442)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ktr4_work/results"))
    ap.add_argument("--out-tag", type=str, default="v31_nvme")
    ap.add_argument("--trellis-cache-gb", type=str, default="88.5")
    ap.add_argument("--exact-cache-gb", type=str, default="1.5")
    ap.add_argument("--exact-prefill", type=str, default="2")
    ap.add_argument("--exact-prefill-cap", type=int, default=256)
    ap.add_argument("--exact-max-bits", type=float, default=1.20)
    ap.add_argument("--min-router-share", type=float, default=0.16)
    ap.add_argument("--margin-hard", type=float, default=0.45)
    ap.add_argument("--margin-soft", type=float, default=0.95)
    ap.add_argument("--exposure-thresh", type=float, default=0.48)
    ap.add_argument("--dspark-agreed-margin", type=float, default=0.25)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{kKtr4LibDir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["LLAMA_UNIT_GPU"] = "1"
    env["LLAMA_UNIT_GPU_PREFILL"] = "1"
    env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
    env["LLAMA_UNIT_GPU_TRELLIS_DIR"] = kTrellisDir
    env["LLAMA_TRELLIS_CACHE_GB"] = args.trellis_cache_gb
    env["LLAMA_TRELLIS_NUM_LAYERS"] = "40"
    env["LLAMA_TRELLIS_AUTOMATON"] = "0"
    env["LLAMA_TRELLIS_GROUPED_BATCH"] = "1"
    env["LLAMA_ENGRAM_DIRECT"] = "1"
    env["LLAMA_ENGRAM_CACHE_MB"] = "1024"
    env["LLAMA_DSPARK_AUTO_BYPASS"] = "1"
    env["LLAMA_KTR4_ECC"] = "1"
    env["LLAMA_KTR4_EXACT_MODE"] = "lowbit"
    env["LLAMA_KTR4_EXACT_MAX_BITS"] = f"{args.exact_max_bits:.2f}"
    env["LLAMA_KTR4_MIN_ROUTER_SHARE"] = f"{args.min_router_share:.3f}"
    env["LLAMA_KTR4_OVERLAY_HOT_USE"] = "0"
    env["LLAMA_KTR4_EXACT_PREFILL"] = args.exact_prefill
    env["LLAMA_KTR4_EXACT_PREFILL_CAP"] = str(args.exact_prefill_cap)
    env["LLAMA_KTR4_MARGIN_HARD"] = f"{args.margin_hard:.2f}"
    env["LLAMA_KTR4_MARGIN_SOFT"] = f"{args.margin_soft:.2f}"
    env["LLAMA_KTR4_EXPOSURE_THRESH"] = f"{args.exposure_thresh:.2f}"
    env["LLAMA_KTR4_DSPARK_AGREED_MARGIN"] = f"{args.dspark_agreed_margin:.2f}"
    env["LLAMA_KTR4_LOG_EVERY"] = "8"
    env["LLAMA_UNIT_GPU_PACK"] = kExactPackDir
    env["LLAMA_UNIT_GPU_H64_VQ_DIR"] = kH64StubDir
    env["LLAMA_UNIT_GPU_EXACT_CACHE_GB"] = args.exact_cache_gb
    env["LLAMA_UNIT_GPU_H64_RAM_GB"] = "0.0"
    env["LLAMA_UNIT_GPU_RESIDUAL_M"] = "-1"
    env["LLAMA_UNIT_GPU_H64_BG_WARMUP"] = "0"

    cmd = [
        kServerBin,
        "-m", kModelGguf,
        "-ngl", "99",
        "-lm", "mmap",
        "-fit", "off",
        "-nr",
        "--no-host",
        "-ot", "_exps=CPU,engram_embd=CPU",
        "-c", "8192",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "-np", "1",
        "-t", "4",
        "-tb", "16",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-md", kDraftGguf,
        "--spec-type", "draft-dspark",
        "--spec-draft-n-max", "4",
        "-ngld", "99",
        "--mmproj", kMmprojGguf,
        "--no-webui",
        "--no-warmup",
        "--jinja",
        "--chat-template-file", kChatTemplate,
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]

    log_path = args.out_dir / f"bench8_ktr4_{args.out_tag}_server.log"
    log_fp = open(log_path, "w", encoding="utf-8")
    print(f"[RUN] Starting DS41 KTR4 All-in-One (trellis={args.trellis_cache_gb}G, exact={args.exact_cache_gb}G, exact_prefill={args.exact_prefill})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)

    try:
        boot_s = wait_server_ready(proc, args.port)
        mem_boot = read_mem_info()
        print(f"[READY] booted in {boot_s:.1f}s | avail={mem_boot['mem_avail_mib']} MiB | swap={mem_boot['swap_used_kib']} KiB", flush=True)

        _, w_s = post_chat(args.port, [{"role": "user", "content": "Hi"}], max_tokens=8)
        mem_warm = read_mem_info()
        print(f"[WARM] done in {w_s:.1f}s | avail={mem_warm['mem_avail_mib']} MiB | swap={mem_warm['swap_used_kib']} KiB", flush=True)

        long_para = (
            "DeepSeek-V4.1-Flash uses 40 sparse Mixture-of-Experts layers with 384 routed experts per layer, "
            "activating top-6 routed experts plus a dense shared expert on every token. "
            "When compressing all 384 experts without pruning into a 97.44 GiB KTR3 trellis representation on a single "
            "128 GB unified-memory GPU, memory bandwidth governs both single-token autoregressive decoding and multi-token "
            "prompt prefill. Grouping tokens that route to the same expert reduces redundant expert weight reads from DRAM "
            "during prompt processing and multimodal image encoding. "
        )
        long_prompt_512 = (
            "Read the following technical notes carefully and answer in ONE short sentence: "
            "how many routed experts per layer are active on each token?\n\n"
            + (long_para * 5)
        )

        tasks: list[tuple[str, str, list[dict[str, Any]]]] = [
            ("Code_Python", "text", [{"role": "user", "content": "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` with docstring and example usage."}]),
            ("Sequence_Math", "text", [{"role": "user", "content": "List the first 25 Fibonacci numbers starting from 0, 1, separated by commas, then briefly state the recurrence relation."}]),
            ("EN_Tech", "text", [{"role": "user", "content": "Explain in 4 concise sentences how speculative decoding accelerates autoregressive LLM inference on memory-bandwidth-bound GPUs."}]),
            ("JA_Science", "text", [{"role": "user", "content": "空が青く見える理由（レイリー散乱）を、小学生にもわかるように3文で簡潔に説明してください。"}]),
            ("JA_Chat", "text", [{"role": "user", "content": "あなたは3歳の娘ひまりを見守るママです。娘が「きょうこうえんでピンクのおはなをみつけたよ！」と言ったら、2〜3文でやさしく答えてください。"}]),
            ("Long_Prefill_512", "text", [{"role": "user", "content": long_prompt_512}]),
            (
                "Vision_Camera_Panel_JA",
                "vision",
                [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{make_camera_panel_png_b64()}"}},
                        {"type": "text", "text": "このカメラ画像に表示されているゲート名、温度、時刻、ステータス、および左右の図形の色と形を、日本語で簡潔に報告してください。"},
                    ],
                }],
            ),
            (
                "Vision_Chart_JSON",
                "vision",
                [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{make_bar_chart_png_b64()}"}},
                        {"type": "text", "text": 'Read the 4 percentage values (CPU, GPU, MEM, DISK) from this bar chart image and output ONLY a valid JSON object like {"cpu": 0, "gpu": 0, "mem": 0, "disk": 0}.'},
                    ],
                }],
            ),
        ]

        results = []
        for label, kind, msgs in tasks:
            data, wall = post_chat(args.port, msgs, kDefaultMaxTokens)
            tim = data.get("timings", {})
            ans = data["choices"][0]["message"].get("content", "").strip()
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            acc_pct = (100.0 * da / dn) if dn > 0 else 0.0
            rec = {
                "id": label,
                "kind": kind,
                "wall_s": round(wall, 3),
                "pp_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
                "tg_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
                "pred_n": int(tim.get("predicted_n", 0)),
                "draft_acc": da,
                "draft_n": dn,
                "acc_pct": round(acc_pct, 1),
                "answer": ans,
            }
            results.append(rec)
            print(
                f"  [{label:22s}] tg={rec['tg_tps']:6.2f} tok/s | pp={rec['pp_tps']:6.1f} | "
                f"draft={da:3d}/{dn:3d} ({acc_pct:5.1f}%) | {ans.replace(chr(10), ' ')[:85]!r}",
                flush=True,
            )

        mem_end = read_mem_info()
        time.sleep(0.3)
        log_fp.flush()
        ktr4_lines = [
            ln for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if "[KTR4_" in ln or "[KISN_V6]" in ln
        ]
        print(f"[END] avail={mem_end['mem_avail_mib']} MiB | swap={mem_end['swap_used_kib']} KiB", flush=True)
        for ln in ktr4_lines[-10:]:
            print("  LOG:", ln, flush=True)

        out_json = args.out_dir / f"bench8_ktr4_dspark_vision_{args.out_tag}_gb10.json"
        out_json.write_text(
            json.dumps(
                {
                    "config": vars(args) | {"out_dir": str(args.out_dir)},
                    "boot_s": round(boot_s, 2),
                    "mem_boot": mem_boot,
                    "mem_warm": mem_warm,
                    "mem_end": mem_end,
                    "results": results,
                    "ktr4_log_tail": ktr4_lines[-20:],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"[SAVED] {out_json}", flush=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_fp.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
