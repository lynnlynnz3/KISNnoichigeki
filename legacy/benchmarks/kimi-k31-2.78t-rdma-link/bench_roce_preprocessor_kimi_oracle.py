"""KISNnoichigeki v4: RoCE-Side Qwen4 Compressed Preprocessor + GB10 2.78T Kimi-K3.1-Pro Knowledge Oracle.

責務:
  ユーザー提案の 2 機構を統合して実機検証する:
    1. RoCE サーバー (storage-node :18325) 上の Qwen4-35B が「プリプロセッサ兼ルーター」として動作し、
       - 簡単な質問は 1〜2 秒でローカル即答 (Kimi 呼び出し 0 回・RDMA 0 B)
       - 長文・難問・専門知識が必要な質問は、300〜450 トークンの入力を 35〜60 トークンの
         「極短ピンポイント知識クエリ」へ圧縮する (Kimi の prefill expert 爆発を防ぐ)。
    2. GB10 上の 2.78T Kimi-K3.1-Pro (`thinking=False`) へ 100GbE 経由で極短クエリのみを照会し、
       20〜40 トークンの権威ある知識コア・結論だけを受け取る。
    3. storage-node Qwen4-35B がその 2.78T 知識コアを根拠に 250〜400 トークンの完全回答へ展開する。
ここでは扱わないこと:
  サーバーの起動・停止、重みの改変。
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

DEFAULT_ORCH_URL = "http://10.0.0.11:18325/v1/chat/completions"
DEFAULT_KIMI_URL = "http://127.0.0.1:18410/v1/chat/completions"
DEFAULT_ORCH_MODEL_NAME = "Qwen4-35B-A3B-FP16-V100x7"
DEFAULT_KIMI_MODEL_NAME = "kimi-k31-pro"
DEFAULT_TIMEOUT_SECONDS = 900
DEFAULT_PREPROC_MAX_TOKENS = 96
DEFAULT_ORACLE_MAX_TOKENS = 32
DEFAULT_EXPAND_MAX_TOKENS = 1024
KIMI_ORACLE_SYSTEM_PROMPT = (
    "You are a 2.78T technical knowledge oracle. "
    "Reply in <=25 words with exact facts, formulas, or core fixes only. No filler."
)
KIB_PER_GIB = 1024.0 * 1024.0
BYTES_PER_KIB = 1024

ORACLE_TASKS = [
    {
        "id": "K00_long_math_distractors",
        "expect_oracle": True,
        "gold": "20",
        "prompt": (
            "背景メモ: 先週の定例会議で鉄道シミュレーション班から複数の要望が上がりました。"
            "画面の色テーマはダークモード優先、ログ出力はJSONL形式、担当窓口は開発2課の佐藤さんです。"
            "なおテスト環境ではGPU温度を70度未満に保つ必要がありますが、今回の計算には直接関係ありません。"
            "本題の仕様確認です: 長さ120メートルの特急列車が時速72キロメートルで一定速度のまま直進しています。"
            "この列車が長さ280メートルの山岳トンネルへ先頭が入った瞬間から、最後尾が完全にトンネルを抜け切るまでに"
            "必要な時間（秒）を正確に求め、根拠となる式と途中計算を含めて日本語でわかりやすく解説してください。"
            "最後に必ず「答え: <秒数>秒」と明記してください。"
        ),
    },
    {
        "id": "K01_long_algo_bug",
        "expect_oracle": True,
        "gold": "[[1, 6], [8, 10], [15, 18]]",
        "prompt": (
            "Our production scheduling service ingests thousands of calendar booking ranges per minute from "
            "three regional API gateways (Tokyo, Frankfurt, Virginia). Before persisting to PostgreSQL we must "
            "merge overlapping [start, end] integer intervals and return them sorted. A junior engineer wrote:\n\n"
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    merged = []\n"
            "    for s, e in intervals:\n"
            "        if merged and s < merged[-1][1]:\n"
            "            merged[-1][1] = e\n"
            "        else:\n"
            "            merged.append([s, e])\n"
            "    return merged\n"
            "```\n\n"
            "It silently corrupts data in production on unsorted inputs, touching endpoints like [1,3]+[3,5], "
            "and nested intervals like [1,10]+[2,4]. Please identify all three bugs, provide a clean fixed "
            "Python function `merge_intervals(intervals)`, and show the exact output for "
            "`[[1, 3], [2, 6], [8, 10], [15, 18]]`."
        ),
    },
    {
        "id": "K02_rdma_lockfree_spec",
        "expect_oracle": True,
        "gold": "release",
        "prompt": (
            "We are designing a high-throughput 100GbE RoCEv2 expert-streaming engine between a storage server "
            "and a Blackwell GPU workstation. On the server side, multiple worker threads write data into "
            "disjoint offsets of a registered RDMA staging buffer, and the main thread posts multiple "
            "IBV_WR_RDMA_WRITE work requests on a single Reliable Connected (RC) Queue Pair followed by a final "
            "signaled write before notifying the client over TCP. Meanwhile, for an in-process SPSC ring buffer "
            "between producer and consumer threads on ARM64 (weakly ordered memory model), we need to choose "
            "C++17 std::atomic memory ordering for publishing the tail index and reading it on the consumer.\n"
            "Please explain: (1) whether RC QP guarantees prior unsignaled RDMA_WRITE payload visibility once "
            "a subsequent signaled RDMA_WRITE CQE completes on the sender, and (2) the exact minimal C++17 "
            "std::memory_order pair required on ARM64 for SPSC tail publish/consume, with a concise C++17 snippet."
        ),
    },
    {
        "id": "K03_easy_local_route",
        "expect_oracle": False,
        "gold": "[::-1]",
        "prompt": "Write a concise Python one-liner to reverse a string `s` and briefly explain how it works.",
    },
]


def read_gb10_meminfo() -> dict[str, float]:
    info: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
    swap_used_kb = info.get("SwapTotal", 0) - info.get("SwapFree", 0)
    return {
        "mem_avail_gib": round(info.get("MemAvailable", 0) / KIB_PER_GIB, 2),
        "swap_used_bytes": int(swap_used_kb * BYTES_PER_KIB),
    }


def post_chat(
    url: str,
    model_name: str,
    messages: list[dict],
    max_tokens: int,
    timeout_s: int,
    template_kwargs: dict | None = None,
) -> dict:
    payload: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if template_kwargs:
        payload["chat_template_kwargs"] = template_kwargs

    raw_req = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw_req,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw_resp = resp.read()
    wall_s = time.perf_counter() - t0

    body = json.loads(raw_resp.decode("utf-8"))
    choice = body["choices"][0]
    msg = choice["message"]
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    return {
        "content": (msg.get("content") or "").strip(),
        "reasoning": (msg.get("reasoning_content") or "").strip(),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0),
        "completion_tokens": int(timings.get("predicted_n") or usage.get("completion_tokens") or 0),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 1),
        "predicted_per_second": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "wall_s": round(wall_s, 3),
        "wire_bytes": len(raw_req) + len(raw_resp),
    }


def parse_preproc_output(text: str) -> tuple[bool, str]:
    """Qwen4 プリプロセッサの返答から (need_oracle, compressed_query) を抽出する。"""
    need_oracle = True
    query = ""
    for ln in text.splitlines():
        s = ln.strip()
        up = s.upper()
        if up.startswith("ROUTE:"):
            need_oracle = "ORACLE" in up
        elif up.startswith("QUERY:"):
            query = s.split(":", 1)[1].strip()
    if need_oracle and not query:
        query = text.strip()[:220]
    return need_oracle, query


def main() -> None:
    parser = argparse.ArgumentParser(description="RoCE Qwen4 Preprocessor + GB10 2.78T Kimi Oracle benchmark")
    parser.add_argument("--orch-url", default=DEFAULT_ORCH_URL)
    parser.add_argument("--kimi-url", default=DEFAULT_KIMI_URL)
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()

    orch_kw = {"enable_thinking": False}
    kimi_kw = {"thinking": False}

    records = []
    passed = 0
    total_wall_s = 0.0
    total_final_tokens = 0
    total_wire_bytes = 0
    max_swap = 0

    for task in ORACLE_TASKS:
        t_start = time.perf_counter()

        # Stage 1 (storage-node RoCE server): Qwen4-35B プリプロセッサ & ルーター
        # 長文ノイズを削ぎ落とし、2.78T Kimi へ投げるべき <=35 語の極短クエリに圧縮する。
        preproc_prompt = (
            "You are a fast edge preprocessor in front of a 2.78T frontier knowledge oracle.\n"
            "Decide if the USER REQUEST is trivial (basic syntax / 1-line helper) or requires the 2.78T oracle "
            "(math/word problem with distractors, multi-bug code audit, or deep systems/concurrency specs).\n"
            "Reply in EXACTLY two lines:\n"
            "ROUTE: LOCAL or ROUTE: ORACLE\n"
            "QUERY: <if ORACLE, distill the core question into <=30 words with zero fluff; if LOCAL, write NONE>\n\n"
            f"USER REQUEST:\n{task['prompt']}"
        )
        preproc = post_chat(
            args.orch_url,
            DEFAULT_ORCH_MODEL_NAME,
            [{"role": "user", "content": preproc_prompt}],
            max_tokens=DEFAULT_PREPROC_MAX_TOKENS,
            timeout_s=args.timeout,
            template_kwargs=orch_kw,
        )
        need_oracle, compressed_query = parse_preproc_output(preproc["content"])

        oracle = None
        if need_oracle:
            # Stage 2 (GB10 2.78T Kimi-K3.1-Pro, thinking=False + shared system prompt KV prefix):
            oracle = post_chat(
                args.kimi_url,
                DEFAULT_KIMI_MODEL_NAME,
                [
                    {"role": "system", "content": KIMI_ORACLE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Q: {compressed_query}"},
                ],
                max_tokens=DEFAULT_ORACLE_MAX_TOKENS,
                timeout_s=args.timeout,
                template_kwargs=kimi_kw,
            )

            # Stage 3 (storage-node Qwen4-35B):
            # 2.78T Kimi の権威ある知識コアを根拠に、ユーザー向けの完全な長文回答＋コードを高速展開。
            expand_prompt = (
                "Using the verified 2.78T expert facts below as authoritative ground truth, write a complete, "
                "clear, accurate response fulfilling EVERY requirement of the USER REQUEST.\n\n"
                f"VERIFIED 2.78T FACTS:\n{oracle['content']}\n\n"
                f"USER REQUEST:\n{task['prompt']}"
            )
            final = post_chat(
                args.orch_url,
                DEFAULT_ORCH_MODEL_NAME,
                [{"role": "user", "content": expand_prompt}],
                max_tokens=DEFAULT_EXPAND_MAX_TOKENS,
                timeout_s=args.timeout,
                template_kwargs=orch_kw,
            )
        else:
            # Easy fast-path: storage-node Qwen4 が Kimi 呼び出しゼロで即答！
            final = post_chat(
                args.orch_url,
                DEFAULT_ORCH_MODEL_NAME,
                [{"role": "user", "content": task["prompt"]}],
                max_tokens=DEFAULT_EXPAND_MAX_TOKENS,
                timeout_s=args.timeout,
                template_kwargs=orch_kw,
            )

        e2e_wall_s = time.perf_counter() - t_start
        mem = read_gb10_meminfo()
        max_swap = max(max_swap, mem["swap_used_bytes"])

        ok = task["gold"].lower() in final["content"].lower()
        if ok:
            passed += 1

        wire_bytes = preproc["wire_bytes"] + final["wire_bytes"] + (oracle["wire_bytes"] if oracle else 0)
        eff_tok_s = final["completion_tokens"] / max(1e-6, e2e_wall_s)
        total_wall_s += e2e_wall_s
        total_final_tokens += final["completion_tokens"]
        total_wire_bytes += wire_bytes

        rec = {
            "id": task["id"],
            "expect_oracle": task["expect_oracle"],
            "used_oracle": need_oracle,
            "route_correct": (need_oracle == task["expect_oracle"]),
            "ok": ok,
            "raw_prompt_tokens": preproc["prompt_tokens"],
            "oracle_prompt_tokens": oracle["prompt_tokens"] if oracle else 0,
            "prompt_compression_x": round(preproc["prompt_tokens"] / max(1, oracle["prompt_tokens"]), 2)
            if oracle
            else 0.0,
            "e2e_wall_s": round(e2e_wall_s, 3),
            "effective_tok_s": round(eff_tok_s, 2),
            "wire_bytes": wire_bytes,
            "mem": mem,
            "preproc": preproc,
            "compressed_query": compressed_query,
            "oracle": oracle,
            "final": final,
        }
        records.append(rec)

        if oracle:
            print(
                f"ORACLE_TASK {task['id']} ok={ok} route=ORACLE(ok={rec['route_correct']}) "
                f"compress={rec['raw_prompt_tokens']}->{rec['oracle_prompt_tokens']}tok ({rec['prompt_compression_x']}x) "
                f"preproc={preproc['wall_s']:.2f}s "
                f"kimi={oracle['wall_s']:.2f}s(pp={oracle['prompt_tokens']}tok/{oracle['prompt_ms']}ms, "
                f"tg={oracle['completion_tokens']}tok/{oracle['predicted_ms']}ms, think={len(oracle['reasoning'])}) "
                f"expand={final['wall_s']:.2f}s({final['completion_tokens']}tok) "
                f"e2e={e2e_wall_s:.2f}s eff={eff_tok_s:.2f}tok/s wire={wire_bytes}B Swap={mem['swap_used_bytes']}B",
                flush=True,
            )
            print(f"  [COMPRESSED_QUERY] {compressed_query}", flush=True)
            print(f"  [KIMI_2.78T_ORACLE] {oracle['content']}", flush=True)
        else:
            print(
                f"ORACLE_TASK {task['id']} ok={ok} route=LOCAL(ok={rec['route_correct']}) "
                f"preproc={preproc['wall_s']:.2f}s kimi=0.00s(SKIPPED!) "
                f"final={final['wall_s']:.2f}s({final['completion_tokens']}tok) "
                f"e2e={e2e_wall_s:.2f}s eff={eff_tok_s:.2f}tok/s wire={wire_bytes}B Swap={mem['swap_used_bytes']}B",
                flush=True,
            )
        print(f"  [FINAL_ANSWER]\n{final['content']}\n", flush=True)

    summary = {
        "passed": passed,
        "total": len(ORACLE_TASKS),
        "total_wall_s": round(total_wall_s, 2),
        "total_final_tokens": total_final_tokens,
        "overall_effective_tok_s": round(total_final_tokens / max(1e-6, total_wall_s), 2),
        "total_wire_bytes": total_wire_bytes,
        "max_swap_bytes": max_swap,
        "records": records,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"ROCE_ORACLE_SUMMARY passed={passed}/{len(ORACLE_TASKS)} "
        f"total_wall={summary['total_wall_s']:.2f}s total_tok={total_final_tokens} "
        f"overall_eff={summary['overall_effective_tok_s']:.2f} tok/s "
        f"wire={total_wire_bytes}B max_swap={max_swap}B",
        flush=True,
    )


if __name__ == "__main__":
    main()
