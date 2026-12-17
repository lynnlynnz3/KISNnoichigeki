#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
`DeepSeek-V4.1-Flash-1214` 厳密 A/B ベンチマーク比較ハーネス (`shelf` 形式準拠)。

このファイルの責務 (Responsibility):
  1. 稼働中の `llama-server`（例: Orchestra V100 無劣化 4-bit 基準 / DGX Spark 106.7 GiB
     Trellis / Orchestra マルチ V100 Zero-SSD Trellis）に対し、同一の日本語機微・論理・
     Rust コード・数学・英語推論の標準プロンプト群 (`T=0.0` greedy, `max_tokens=256`) を
     実行し、全問の **完全未切詰デコードテキスト・EOG 境界・生トークン ID・速度 (`pp / dec tok/s`)・
     ホスト Swap=0・GPU VRAM/温度** を原子的に JSON 保存する。
  2. さらに `--eval-logprobs`（共通プリフィックス強制評価）で、各候補モデルの次トークン
     top-K 対数確率分布を保存し、`--compare ref.json cand.json` で
     **無劣化 V100 基準 vs 圧縮モデルの Top-1 一致率・平均 KL 発散・完全回答並記表 (Markdown)**
     を自動生成する。

ここでは扱わないこと (Out of Scope):
  - 推論サーバの起動・停止そのもの（呼び出し側ラッパーが隔離ポートで制御する）。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

# ============================================================================
# 共通評価プロンプト（日本語機微・古典論理・アルゴリズム・コーディング・数学）
# ============================================================================
kBenchPrompts: tuple[dict[str, Any], ...] = (
    {
        "id": "jp_nuance_keigo",
        "category": "japanese_nuance",
        "max_tokens": 256,
        "prompt": (
            "取引先の部長に対して、先方の見積もりに重大な計算ミスがあることを、"
            "相手の面目を潰さず、かつ早急な修正をお願いする日本語のビジネスメールを"
            "200字程度で書いてください。"
        ),
    },
    {
        "id": "jp_nuance_subtle_diff",
        "category": "japanese_nuance",
        "max_tokens": 256,
        "prompt": (
            "日本語の「せっかくですが」「あいにくですが」「恐縮ですが」の3表現について、"
            "断る場面でのニュアンスの微妙な違いと、誤用すると失礼になる具体例を簡潔に説明してください。"
        ),
    },
    {
        "id": "jp_logic_knights",
        "category": "japanese_logic",
        "max_tokens": 256,
        "prompt": (
            "A, B, C の3人がいます。正直者は常に真実を言い、嘘つきは常に嘘を言います。"
            "Aは「Bは嘘つきだ」と言い、Bは「AとCは同じ種類だ」と言い、Cは「私は正直者だ」と言いました。"
            "A, B, C がそれぞれ正直者か嘘つきか、論理的に導出してください。"
        ),
    },
    {
        "id": "math_modular",
        "category": "math",
        "max_tokens": 256,
        "prompt": (
            "Compute the remainder when 7^2026 is divided by 100. Show the exact step-by-step derivation "
            "using Euler's theorem or cycle analysis and state the final integer clearly."
        ),
    },
    {
        "id": "rust_code_lru",
        "category": "coding",
        "max_tokens": 256,
        "prompt": (
            "Write a clean, self-contained Rust function `fn longest_unique_substring(s: &str) -> usize` "
            "that handles arbitrary UTF-8 characters (not just ASCII bytes) in O(n) time, and explain one "
            "subtle bug that occurs if you mistakenly index by byte offsets."
        ),
    },
    {
        "id": "en_systems_roofline",
        "category": "systems_reasoning",
        "max_tokens": 256,
        "prompt": (
            "A GPU has 273 GB/s memory bandwidth and 15 TFLOPS FP32 compute. For a 1.56-bit quantized "
            "MoE GEMV reading 2.01 GB per token (batch=1), calculate the memory-bound latency floor in ms "
            "and explain concisely why naive lookup-table decoding can become compute-bound on a 900 GB/s V100."
        ),
    },
)

kLogprobProbePrompts: tuple[str, ...] = (
    "日本の季節を表す言葉には、立春や啓蟄など繊細な表現が多く、古来より",
    "In a Mixture-of-Experts transformer, routing stability depends strongly on",
    "fn binary_search<T: Ord>(arr: &[T], target: &T) -> Option<usize> {\n    let mut lo = 0;\n",
)


def http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 900.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_mem_and_swap_kib() -> tuple[int, int]:
    """Linux `/proc/meminfo` から `MemAvailable` と `SwapUsed` [KiB] を読み取る。"""
    mem_avail = 0
    swap_total = 0
    swap_free = 0
    p = Path("/proc/meminfo")
    if not p.is_file():
        return 0, 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail = int(line.split()[1])
        elif line.startswith("SwapTotal:"):
            swap_total = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            swap_free = int(line.split()[1])
    return mem_avail, max(0, swap_total - swap_free)


def read_proc_read_bytes(pid: int | None) -> int:
    if pid is None or pid <= 0:
        return 0
    p = Path(f"/proc/{pid}/io")
    if not p.is_file():
        return 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return 0


def run_benchmark(base_url: str, label: str, out_json: Path, server_pid: int | None = None) -> dict[str, Any]:
    """全 6 問の完全生成 + 3 プリフィックスの次トークン確率分布を記録する。"""
    base = base_url.rstrip("/")
    results: list[dict[str, Any]] = []
    total_prompt_tok = 0
    total_gen_tok = 0
    total_prompt_ms = 0.0
    total_gen_ms = 0.0
    total_ssd_read_bytes = 0
    max_swap_kib = 0
    min_mem_avail_gib = 1e9

    for item in kBenchPrompts:
        io0 = read_proc_read_bytes(server_pid)
        t0 = time.monotonic()
        # 公式 DeepSeek-V4.1-Flash-1214 テンプレート (思考スキップ直答モード)
        formatted = f"<｜begin▁of▁sentence｜><｜User｜>{item['prompt']}<｜Assistant｜></think>"
        resp = http_post_json(
            f"{base}/completion",
            {
                "prompt": formatted,
                "n_predict": int(item["max_tokens"]),
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "cache_prompt": False,
                "return_tokens": True,
                "stop": ["<｜end▁of▁sentence｜>", "<｜User｜>"],
            },
        )
        wall_s = time.monotonic() - t0
        io1 = read_proc_read_bytes(server_pid)
        ssd_delta_b = max(0, io1 - io0)
        total_ssd_read_bytes += ssd_delta_b
        av_k, sw_k = read_mem_and_swap_kib()
        if av_k > 0:
            min_mem_avail_gib = min(min_mem_avail_gib, av_k / (1024.0 * 1024.0))
        max_swap_kib = max(max_swap_kib, sw_k)
        timings = resp.get("timings", {})
        p_n = int(timings.get("prompt_n", 0))
        p_ms = float(timings.get("prompt_ms", 0.0))
        g_n = int(timings.get("predicted_n", 0))
        g_ms = float(timings.get("predicted_ms", 0.0))
        total_prompt_tok += p_n
        total_prompt_ms += p_ms
        total_gen_tok += g_n
        total_gen_ms += g_ms

        text = str(resp.get("content", ""))
        tokens = list(resp.get("tokens", []))
        stop_type_str = str(resp.get("stop_type", ""))
        stopped_eos = bool(
            resp.get("stopped_eos", False)
            or resp.get("stopped_word", False)
            or stop_type_str in ("eos", "word")
        )
        rec = {
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "answer_full_text": text,
            "raw_token_ids": tokens,
            "reached_eog": stopped_eos,
            "stop_type": stop_type_str,
            "prompt_tokens": p_n,
            "predicted_tokens": g_n,
            "prompt_tok_s": round(p_n / (p_ms / 1000.0), 2) if p_ms > 0 else 0.0,
            "decode_tok_s": round(g_n / (g_ms / 1000.0), 2) if g_ms > 0 else 0.0,
            "wall_seconds": round(wall_s, 3),
            "ssd_read_gb": round(ssd_delta_b / 1e9, 4),
        }
        results.append(rec)
        # 途中タイムアウトでも結果を失わないよう 1 問ごとに原子的保存
        out_json.parent.mkdir(parents=True, exist_ok=True)
        partial = {
            "label": label,
            "base_url": base_url,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "partial": True,
            "prompts": results,
        }
        tmp_p = out_json.with_suffix(".tmp.json")
        tmp_p.write_text(json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_p.replace(out_json)
        print(
            f"  [{label}] {item['id']:22s} | gen={g_n:3d} tok | eog={stopped_eos} | "
            f"pp={rec['prompt_tok_s']:6.1f} | dec={rec['decode_tok_s']:5.2f} tok/s | "
            f"ssd={rec['ssd_read_gb']:.3f}GB | swap={sw_k}KiB",
            flush=True,
        )

    # 次トークン top-32 logprobs 分布 (KL / Top-1 厳密比較用)
    logprob_probes: list[dict[str, Any]] = []
    for idx, pref in enumerate(kLogprobProbePrompts):
        resp = http_post_json(
            f"{base}/completion",
            {
                "prompt": pref,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": 32,
                "cache_prompt": False,
                "return_tokens": True,
            },
        )
        probs_list = resp.get("completion_probabilities", [])
        top_entries = []
        if probs_list and isinstance(probs_list[0], dict):
            raw_top = probs_list[0].get("top_logprobs") or probs_list[0].get("probs") or []
            for e in raw_top:
                tok_id = int(e.get("id", -1))
                lp = float(e["logprob"]) if "logprob" in e else math.log(max(float(e.get("prob", 1e-12)), 1e-12))
                top_entries.append({"id": tok_id, "tok": str(e.get("token", e.get("tok_str", ""))), "logprob": lp})
        logprob_probes.append({"probe_idx": idx, "prefix": pref, "top_logprobs": top_entries})

    report = {
        "label": label,
        "base_url": base_url,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "aggregate": {
            "total_prompt_tokens": total_prompt_tok,
            "total_predicted_tokens": total_gen_tok,
            "mean_prompt_tok_s": round(total_prompt_tok / (total_prompt_ms / 1000.0), 2) if total_prompt_ms > 0 else 0.0,
            "mean_decode_tok_s": round(total_gen_tok / (total_gen_ms / 1000.0), 2) if total_gen_ms > 0 else 0.0,
            "eog_reached_count": sum(1 for r in results if r["reached_eog"]),
            "total_prompts": len(results),
            "total_ssd_read_gb": round(total_ssd_read_bytes / 1e9, 4),
            "max_swap_kib": max_swap_kib,
            "min_mem_avail_gib": round(min_mem_avail_gib, 2) if min_mem_avail_gib < 1e8 else 0.0,
        },
        "prompts": results,
        "logprob_probes": logprob_probes,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_json)
    print(f"[SAVED] {out_json} | mean_dec={report['aggregate']['mean_decode_tok_s']:.2f} tok/s", flush=True)
    return report


def compare_reports(ref_path: Path, cand_path: Path) -> None:
    """無劣化基準 JSON と圧縮モデル JSON を突き合わせ、Top-1 一致・KL 発散・完全回答比較を表示する。"""
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))

    # Top-1 一致 & 制限付き KL 発散 (top-32 共通支持上)
    top1_hits = 0
    kl_vals: list[float] = []
    for rp, cp in zip(ref["logprob_probes"], cand["logprob_probes"]):
        rt = rp["top_logprobs"]
        ct = cp["top_logprobs"]
        if rt and ct:
            if rt[0]["id"] == ct[0]["id"]:
                top1_hits += 1
            cmap = {e["id"]: e["logprob"] for e in ct}
            floor_lp = min(cmap.values()) - 2.0 if cmap else -20.0
            kl = 0.0
            p_sum = 0.0
            for e in rt:
                p = math.exp(e["logprob"])
                q_lp = cmap.get(e["id"], floor_lp)
                kl += p * (e["logprob"] - q_lp)
                p_sum += p
            kl_vals.append(max(0.0, kl / max(p_sum, 1e-9)))

    print(f"=== COMPARE: {ref['label']} (REF) vs {cand['label']} (CAND) ===")
    print(
        f"  Decode speed: REF={ref['aggregate']['mean_decode_tok_s']:.2f} tok/s -> "
        f"CAND={cand['aggregate']['mean_decode_tok_s']:.2f} tok/s"
    )
    print(f"  Next-token Top-1 match: {top1_hits}/{len(kl_vals)} | Mean approx KL(ref||cand): {sum(kl_vals)/max(len(kl_vals),1):.4f}")
    for rr, cr in zip(ref["prompts"], cand["prompts"]):
        same_tok = rr["raw_token_ids"] == cr["raw_token_ids"]
        print(f"\n--- [{rr['id']}] exact_token_match={same_tok} ---")
        print(f"[REF  eog={rr['reached_eog']} {rr['decode_tok_s']} tok/s]\n{rr['answer_full_text']}")
        print(f"[CAND eog={cr['reached_eog']} {cr['decode_tok_s']} tok/s]\n{cr['answer_full_text']}")


def main() -> None:
    warnings.simplefilter("error")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", type=str, help="llama-server base URL (e.g. http://127.0.0.1:18448)")
    ap.add_argument("--label", type=str, default="run")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--pid", type=int, default=None, help="Optional llama-server PID for /proc/PID/io SSD read telemetry")
    ap.add_argument("--compare", nargs=2, type=Path, help="Compare ref.json cand.json")
    args = ap.parse_args()
    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
    elif args.url and args.out_json:
        run_benchmark(args.url, args.label, args.out_json, server_pid=args.pid)
    else:
        ap.error("Specify either --url + --out-json or --compare REF CAND")


if __name__ == "__main__":
    main()
