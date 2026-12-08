#!/usr/bin/env python3
"""KISNnoichigeki — Reproducible Multi-V100 Benchmark Client (B=1, Parallel-SoT, & Multi-Stream).

責務（Responsibilities）:
  - 稼働中の Multi-V100 クラスタ（単一サーバまたは kisn_dp_load_balancer.py 経由の 3/4 レプリカ、
    および任意で kisn_multimodel_router.py の kisn-parallel-sot）に対し、
    品質ゲート（17*23=391, water->水）、B=1 単発速度、マルチストリーム速度、
    および 1-user Parallel-SoT 速度を一括測定する。

使い方（Usage）:
  python3 run_v100_bench.py \
    --base-url http://127.0.0.1:18325 \
    --model Qwen4-35B-A3B-MXFP4 \
    --concurrency 16
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.request

DEFAULT_TIMEOUT_SECONDS = 180.0

PROMPTS_B1 = [
    (
        "en",
        "Explain in detailed technical prose how HBM2 memory bandwidth, PCIe pipeline parallelism, "
        "and Sparse MoE expert fan-out interact during single-user LLM decoding.",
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


def post_chat(base_url: str, model: str, prompt: str, max_tokens: int) -> tuple[float, int, float, str]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT_SECONDS) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    txt = str(data["choices"][0]["message"]["content"] or "").strip()
    timings = data.get("timings") or {}
    toks = int(timings.get("predicted_n") or (data.get("usage") or {}).get("completion_tokens") or 0)
    tps = float(timings.get("predicted_per_second") or (toks / max(1e-3, wall_s)))
    return wall_s, toks, tps, txt


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-V100 Qwen4-35B-A3B Benchmark Client")
    parser.add_argument("--base-url", default="http://127.0.0.1:18325", help="Target llama-server or DP load balancer URL")
    parser.add_argument("--model", default="Qwen4-35B-A3B", help="Model ID to send in requests")
    parser.add_argument("--b1-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=0, help="If >0, also run concurrent batch benchmark")
    parser.add_argument("--batch-tokens", type=int, default=128)
    args = parser.parse_args()

    _, _, _, g1 = post_chat(args.base_url, args.model, "Compute 17 * 23. Answer with only the integer.", 16)
    _, _, _, g2 = post_chat(args.base_url, args.model, "Translate the English word water into Japanese (one kanji only).", 16)
    gate_ok = ("391" in g1) and ("水" in g2)
    print(f"[GATE] ok={gate_ok} math={g1!r} jp={g2!r}", flush=True)

    # Warmup
    post_chat(args.base_url, args.model, "Hello.", 16)

    b1_scores = {}
    for tag, prompt in PROMPTS_B1:
        w, n, tps, _ = post_chat(args.base_url, args.model, prompt, args.b1_tokens)
        b1_scores[tag] = round(tps, 2)
        print(f"[B=1 {tag:4s}] wall={w:.2f}s toks={n} speed={tps:.2f} tok/s", flush=True)
    avg_b1 = round(sum(b1_scores.values()) / len(b1_scores), 2)
    print(f"[B=1 AVG ] {avg_b1:.2f} tok/s ({b1_scores})", flush=True)

    if args.concurrency > 0:
        def _one(idx: int):
            return post_chat(
                args.base_url,
                args.model,
                f"Topic #{idx}: List key GPU memory hierarchy optimization principles clearly.",
                args.batch_tokens,
            )

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            outs = list(pool.map(_one, range(args.concurrency)))
        wall_s = time.monotonic() - t0
        tot_toks = sum(x[1] for x in outs)
        print(
            f"[BATCH C={args.concurrency}] {tot_toks} tok in {wall_s:.2f}s = {tot_toks / max(1e-3, wall_s):.2f} tok/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
