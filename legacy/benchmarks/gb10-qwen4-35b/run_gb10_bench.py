#!/usr/bin/env python3
"""KISNnoichigeki — Reproducible Single-GB10 Qwen4-35B-A3B Benchmark Suite.

責務（Responsibilities）:
  - 単一 NVIDIA GB10（DGX Spark / ThinkStation PGX）上で、Qwen4-35B-A3B（MXFP4 / ALL4BIT 等）の
    品質ゲート（17*23=391, water->水, GSM8K=$18）、単一ストリーム（B=1 AR / MTP n_max=2,3,4）、
    およびマルチストリーム（C=4, 8, 16）の実測スループットを再現性高く測定・保存する。
  - 実行後に /proc/meminfo の Swap=0 B 不変条件とグラフ再利用数（graphs reused）も併せて記録する。

使い方（Usage）:
  python3 run_gb10_bench.py \
    --server-bin /path/to/llama-server \
    --model /path/to/Qwen4-35B-A3B-ALL4BIT.gguf \
    --mtp-model /path/to/mtp-Qwen4-35B-A3B-ALL4BIT.gguf \
    --out-dir ./results-gb10
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

DEFAULT_PORT = 18339
DEFAULT_HEALTH_TIMEOUT_SECONDS = 120.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180.0
DEFAULT_B1_MAX_TOKENS = 256
DEFAULT_MULTI_MAX_TOKENS = 128
DEFAULT_THREADS = 8

PROMPTS_B1 = [
    (
        "en",
        "Explain in detailed technical prose how unified LPDDR5X memory bandwidth, CUDA Graphs, "
        "and Sparse MoE expert routing interact during single-user LLM decoding on a desktop AI workstation.",
    ),
    (
        "code",
        "Write a complete, well-commented Python asyncio HTTP load generator that measures TTFT, "
        "inter-token latency percentiles (p50/p95/p99), and aggregate tokens per second.",
    ),
    (
        "jp",
        "大規模スパースMoEモデルの推論最適化において、量子化・KVキャッシュ・投機的デコーディング・"
        "並列化戦略がどのように相互作用するかを日本語で詳しく解説してください。",
    ),
]


def read_swap_used_gib() -> float | None:
    """Linux /proc/meminfo から Swap 使用量（GiB）を取得する。"""
    p = Path("/proc/meminfo")
    if not p.exists():
        return None
    kv: dict[str, int] = {}
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            kv[parts[0].rstrip(":")] = int(parts[1])
    used_kib = max(0, kv.get("SwapTotal", 0) - kv.get("SwapFree", 0))
    return round(used_kib / (1024.0 * 1024.0), 3)


def wait_health(port: int, timeout_s: float = DEFAULT_HEALTH_TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200 and b"ok" in resp.read():
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def post_chat(port: int, prompt: str, max_tokens: int) -> tuple[float, int, float, str]:
    body = json.dumps(
        {
            "model": "qwen4-gb10",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    txt = str(data["choices"][0]["message"]["content"] or "").strip()
    timings = data.get("timings") or {}
    toks = int(timings.get("predicted_n") or (data.get("usage") or {}).get("completion_tokens") or 0)
    tps = float(timings.get("predicted_per_second") or (toks / max(1e-3, wall_s)))
    return wall_s, toks, tps, txt


def run_single_config(
    name: str,
    server_bin: str,
    model_path: str,
    out_dir: Path,
    port: int,
    threads: int,
    extra_args: list[str],
    concurrency: int = 1,
) -> dict:
    log_path = out_dir / f"{name}.log"
    env = dict(os.environ)
    bin_dir = str(Path(server_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = bin_dir + ":" + env.get("LD_LIBRARY_PATH", "")

    cmd = [
        server_bin,
        "-m",
        model_path,
        "-ngl",
        "99",
        "-fa",
        "on",
        "-ctxcp",
        "0",
        "-cram",
        "0",
        "--no-cache-idle-slots",
        "-bs",
        "-t",
        str(threads),
        "-b",
        "2048",
        "-ub",
        "512",
        "--jinja",
        "--temp",
        "0",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ] + extra_args

    print(f"\n=== START {name} ===", flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        if not wait_health(port):
            tail = log_path.read_text(errors="replace")[-1200:]
            raise RuntimeError(f"{name} failed to start:\n{tail}")
        load_s = round(time.monotonic() - t0, 1)

        _, _, _, g1 = post_chat(port, "Compute 17 * 23. Answer with only the integer.", 16)
        _, _, _, g2 = post_chat(port, "Translate the English word water into Japanese (one kanji only).", 16)
        _, _, _, g3 = post_chat(
            port,
            "Janet has 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. "
            "She sells the remainder for $2 each. How much does she make per day? End with the final dollar amount.",
            128,
        )
        gate_ok = ("391" in g1) and ("水" in g2) and ("18" in g3)

        result: dict = {
            "name": name,
            "load_s": load_s,
            "gate_ok": gate_ok,
            "gate_math": g1,
            "gate_jp": g2,
            "gate_gsm18": "18" in g3,
            "swap_used_gib": read_swap_used_gib(),
        }

        if concurrency == 1:
            post_chat(port, "Hello.", 16)
            b1: dict[str, dict] = {}
            for tag, prompt in PROMPTS_B1:
                w, n, tps, _ = post_chat(port, prompt, DEFAULT_B1_MAX_TOKENS)
                b1[tag] = {"wall_s": round(w, 3), "toks": n, "tps": round(tps, 2)}
            avg_tps = round(sum(v["tps"] for v in b1.values()) / len(b1), 2)
            result["b1"] = b1
            result["b1_avg_tps"] = avg_tps
            en_t = b1["en"]["tps"]
            co_t = b1["code"]["tps"]
            jp_t = b1["jp"]["tps"]
            print(
                f"[{name}] gate={gate_ok} load={load_s}s swap={result['swap_used_gib']}GiB "
                f"B1_avg={avg_tps} tok/s (EN={en_t}, Code={co_t}, JP={jp_t})",
                flush=True,
            )
        else:
            def _one(idx: int):
                return post_chat(
                    port,
                    f"Topic #{idx}: List key GPU memory hierarchy optimization principles clearly.",
                    DEFAULT_MULTI_MAX_TOKENS,
                )

            t_c0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                outs = list(pool.map(_one, range(concurrency)))
            wall_s = time.monotonic() - t_c0
            tot_toks = sum(x[1] for x in outs)
            agg_tps = round(tot_toks / max(1e-3, wall_s), 2)
            result["multi"] = {
                "concurrency": concurrency,
                "wall_s": round(wall_s, 2),
                "tot_toks": tot_toks,
                "agg_tps": agg_tps,
            }
            print(
                f"[{name}] gate={gate_ok} load={load_s}s swap={result['swap_used_gib']}GiB "
                f"C={concurrency}: {tot_toks} tok in {wall_s:.2f}s = {agg_tps} tok/s",
                flush=True,
            )

        log_txt = log_path.read_text(errors="replace")
        for line in log_txt.splitlines()[-24:]:
            if "draft acceptance" in line or "graphs reused" in line:
                print("  " + line.strip(), flush=True)
        return result
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GB10 Qwen4-35B-A3B Reproducible Benchmark")
    parser.add_argument("--server-bin", required=True, help="Path to SM_121a llama-server binary")
    parser.add_argument("--model", required=True, help="Path to main Qwen4-35B-A3B GGUF")
    parser.add_argument("--mtp-model", default="", help="Optional path to MTP draft GGUF")
    parser.add_argument("--out-dir", default="./results-gb10", help="Directory for logs and summary.json")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    results.append(
        run_single_config("gb10_ar", args.server_bin, args.model, out_dir, args.port, args.threads, ["-np", "1", "-c", "8192"])
    )
    if args.mtp_model:
        for n_max in (1, 2, 3, 4):
            results.append(
                run_single_config(
                    f"gb10_mtp_n{n_max}",
                    args.server_bin,
                    args.model,
                    out_dir,
                    args.port,
                    args.threads,
                    [
                        "-np",
                        "1",
                        "-c",
                        "8192",
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-model",
                        args.mtp_model,
                        "--spec-draft-n-max",
                        str(n_max),
                    ],
                )
            )
    for conc in (4, 8, 16, 32):
        results.append(
            run_single_config(
                f"gb10_multi_c{conc}",
                args.server_bin,
                args.model,
                out_dir,
                args.port,
                args.threads,
                ["-np", str(conc), "-c", "32768"],
                concurrency=conc,
            )
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SAVED SUMMARY: {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
