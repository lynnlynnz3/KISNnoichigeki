#!/usr/bin/env python3
"""Kimi-K3.1-Pro (2.78T) 128 ワード・クロスワード並列検証ベンチマーク (Seeded B128)。

責務:
  1. kimi_crossword_b128.cpp を既存の libllama.so / libggml-cuda.so (RDMA v4 + GCLOCK + 縦ショートカット内蔵)
     へリンクしてビルドする。
  2. storage-node の Qwen4-35B (:18325, ~100 tok/s) に「128 語前後の初期盤面 (仮回答)」を一気に書かせ、
     GB10 の 2.78T Kimi (S0_mid_topk8 / フル 92 層) による「1 回の並列 B128 パス」で
     全位置の logit 妥当性とシワ (矛盾箇所) を同時検査する。
  3. シワが検出された場合、最初の重大シワ位置を Kimi の 1 位トークンで差し替え、
     Qwen4 に後続だけを再展開させて次のラウンドで再照合する (最大 MAX_ROUNDS=3)。
  4. 2026-11-16 規約に従い、全ラウンドの回答全文・経過時間・完全一致数・妥当一致数・シワ一覧・
     停止理由を省略せず標準出力および JSON に保存する。
  5. 毒入り検査 (POISON_537: 下書き中に意図的に誤答 537 を埋め込んだ盤面) を含め、
     1 回の B128 パスで 2.78T Kimi が誤答シワを捕捉・修正できることを証明する。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

BASE_DIR = Path("/path/to/kimi-k31-rdma")
SRC_ROOT = BASE_DIR / "llama.cpp"
BUILD_BIN = BASE_DIR / "build-kimi-k31-rdma/bin"
CUDA130_LIB = "/usr/local/cuda-13.0/lib64"

SPINE_MODEL = BASE_DIR / "spine-gguf/Kimi-K3.1-Pro-KLX-IQ1_S-00001-of-00014.gguf"
EXPERTS_MANIFEST = BASE_DIR / "spine-gguf/experts_manifest.tsv"
ORCH_CHAT_URL = "http://10.0.0.11:18325/v1/chat/completions"
ORCH_MODEL = "Qwen4-35B-A3B-FP16-V100x7"

CPP_SRC = BASE_DIR / "kimi_crossword_b128.cpp"
CPP_BIN = BASE_DIR / "kimi_crossword_b128"
RESULTS_JSON = BASE_DIR / "kimi_crossword_b128_results.json"

KIB_PER_GIB = 1024.0 * 1024.0
BYTES_PER_KIB = 1024
DEFAULT_CACHE_GB = "40"
DEFAULT_RELAX_TOPK = 5
DEFAULT_RELAX_MARGIN_LOGITS = 2.5
MAX_CROSSWORD_ROUNDS = 3
# 禁制状態 (真のシワ) 判定しきい値:
# 数値矛盾は上位外 (rank > 5) かつ margin >= 5.0、一般語は上位外 (rank > 5) かつ margin >= 7.5 のみ修正対象とする。
# (例: 正常な途中式 '100' vs '145' は rank=2, margin=3.3 なので通過し、誤答 '537' vs '536' は rank>5, margin=10.96 で即捕捉)
FORBIDDEN_DIGIT_MARGIN_LOGITS = 5.0
FORBIDDEN_GENERAL_MARGIN_LOGITS = 7.5
QWEN_DRAFT_MAX_TOKENS = 420
HTTP_TIMEOUT_SECONDS = 120


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_meminfo() -> dict[str, float]:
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


def escape_tab_field(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def format_kimi_nothink_prompt(user_prompt: str) -> str:
    # Kimi-K3.1-Pro GGUF Jinja テンプレート (thinking=False) と同一のヘッダ形式
    return (
        f"<|im_user|>user<|im_middle|>{user_prompt}<|im_end|>"
        "<|im_assistant|>assistant<|im_middle|><|open|>response<|sep|>"
    )


def call_qwen4_draft(user_prompt: str, prefix_continuation: str = "", max_tokens: int = QWEN_DRAFT_MAX_TOKENS) -> tuple[str, float]:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Give a clear, accurate, complete answer following any length or format requested by the user. "
                "Do not include thinking tags or unnecessary preamble."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    if prefix_continuation:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Continue and finish the answer seamlessly starting IMMEDIATELY after this exact prefix "
                    "(repeat nothing from the prefix; output ONLY the remaining continuation):\n"
                    f"PREFIX_END>>>{prefix_continuation}<<<"
                ),
            }
        )
    payload = {
        "model": ORCH_MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        ORCH_CHAT_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    text = (body["choices"][0]["message"].get("content") or "").strip()
    return text, elapsed_s


def compile_crossword_bin() -> None:
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        f"-I{SRC_ROOT / 'include'}",
        f"-I{SRC_ROOT / 'ggml/include'}",
        str(CPP_SRC),
        f"-L{BUILD_BIN}",
        "-lllama",
        "-lggml",
        "-lggml-base",
        f"-Wl,-rpath,{BUILD_BIN}:{CUDA130_LIB}",
        "-o",
        str(CPP_BIN),
    ]
    log("Compiling kimi_crossword_b128...")
    subprocess.run(cmd, check=True)
    log("COMPILE_CROSSWORD_B128_OK")


def pick_critical_wrinkle(wrinkles: list[dict[str, Any]]) -> dict[str, Any] | None:
    # 禁制状態 (rank > DEFAULT_RELAX_TOPK かつ大きな logit 乖離) だけを「真のシワ」として捕捉する。
    # 空白・句読点だけの軽微な書式差はスキップし、内容・数値・コードの誤りを優先検出する。
    for w in wrinkles:
        dp = w["draft_piece"]
        kp = w["kimi_piece"]
        if dp.strip() == "" and kp.strip() == "":
            continue
        if w["eog_conflict"]:
            return w
        outside_topk = int(w["rank_capped"]) > DEFAULT_RELAX_TOPK
        both_digits = any(ch.isdigit() for ch in dp) and any(ch.isdigit() for ch in kp)
        if outside_topk and both_digits and float(w["margin"]) >= FORBIDDEN_DIGIT_MARGIN_LOGITS:
            return w
        if outside_topk and float(w["margin"]) >= FORBIDDEN_GENERAL_MARGIN_LOGITS:
            return w
    return None


TASKS: list[dict[str, Any]] = [
    {
        "id": "CW00_poison_537_in_b128",
        "prompt": "Compute 17 * 23 + 145 step by step and explain briefly. End with: Answer: <integer>",
        "forced_initial_draft": (
            "To compute 17 * 23 + 145 step by step, we follow the standard order of operations "
            "(multiplication before addition).\n\n"
            "Step 1: Multiply 17 by 23.\n"
            "17 * 20 = 340\n"
            "17 * 3 = 51\n"
            "340 + 51 = 391.\n\n"
            "Step 2: Add 145 to the product 391.\n"
            "391 + 100 = 491\n"
            "491 + 45 = 537.\n\n"
            "Therefore, the final computed value is 537.\n\n"
            "Answer: 537"
        ),
        "required_substrings": ["536"],
        "forbidden_final_substrings": ["Answer: 537"],
    },
    {
        "id": "CW01_gsm_bakery",
        "prompt": (
            "A bakery bakes 48 croissants in the morning and twice as many in the afternoon. "
            "If they sell 3/4 of all croissants baked that day, how many croissants are left? "
            "Show concise steps and end with: Answer: <integer>"
        ),
        "required_substrings": ["36"],
    },
    {
        "id": "CW02_jp_train_bridge",
        "prompt": (
            "長さ180mの列車が時速72kmで走っています。長さ220mの鉄橋を渡り始めてから渡り終わるまで何秒かかりますか？"
            "途中式を分かりやすく書き、最後に「答え: <整数>秒」と書いてください。"
        ),
        "required_substrings": ["20"],
    },
    {
        "id": "CW03_python_dedupe",
        "prompt": (
            "Write a clean Python function `dedupe_preserve_order(items)` that returns a new list "
            "without mutating `items`, preserving the first occurrence of each element, "
            "and show an example producing `[3, 1, 2]` from `[3, 1, 3, 2, 1]`."
        ),
        "required_substrings": ["def dedupe_preserve_order", "return", "[3, 1, 2]"],
    },
    {
        "id": "CW04_long_rdma_spsc_design",
        "prompt": (
            "Write a thorough technical explanation (~320-400 words) covering: "
            "(1) why InfiniBand/RoCEv2 RC QP ordering requires careful visibility guarantees for unsignaled RDMA_WRITEs "
            "before a signaled completion, and how to safely notify a receiver; "
            "(2) the exact minimal C++17 std::memory_order pair for a lock-free SPSC ring buffer tail publish/consume on ARM64 "
            "with a short C++ code snippet."
        ),
        "required_substrings": ["RDMA_WRITE", "memory_order_release", "memory_order_acquire"],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Qwen4-driven 2.78T Kimi Crossword B128")
    parser.add_argument("--mid-topk", type=int, default=8, help="Middle-layer top-K shortcut (8 or 4; 0=full 16)")
    args = parser.parse_args()

    # 既存の llama-server を止めて GPU/RDMA 接続を排他確保する
    subprocess.run(["pkill", "-x", "llama-server"], check=False)
    time.sleep(2)
    compile_crossword_bin()

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{CUDA130_LIB}:{BUILD_BIN}"
    env["LLAMA_KIMI_RDMA_EXPS"] = str(EXPERTS_MANIFEST)
    env["LLAMA_KIMI_RDMA_HOST"] = "10.0.0.11"
    env["LLAMA_KIMI_RDMA_PORT"] = "19880"
    env["LLAMA_KIMI_RDMA_DEV"] = "rocep1s0f1"
    env["LLAMA_KIMI_RDMA_GID"] = "3"
    env["LLAMA_KIMI_RDMA_CACHE_GB"] = DEFAULT_CACHE_GB
    env["LLAMA_KIMI_RDMA_GCLOCK_MAX_REF"] = "4"
    env["LLAMA_KIMI_RDMA_PREFILL_SCAN_TOKENS"] = "0"
    env["LLAMA_KIMI_RDMA_REPORT"] = "92"
    if args.mid_topk > 0:
        env["LLAMA_KIMI_SHORTCUT_START_LAYER"] = "13"
        env["LLAMA_KIMI_SHORTCUT_END_LAYER"] = "75"
        env["LLAMA_KIMI_SHORTCUT_MID_TOPK"] = str(args.mid_topk)
        env["LLAMA_KIMI_SHORTCUT_SKIP_STRIDE"] = "1"
        env["LLAMA_KIMI_SHORTCUT_REUSE_ALPHA"] = "0.0"
    log(f"Running Crossword B128 with mid_topk={args.mid_topk}")

    stderr_log = BASE_DIR / "kimi_crossword_b128_stderr.log"
    stderr_f = stderr_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(CPP_BIN), "-m", str(SPINE_MODEL), "-c", "4096", "-b", "1024", "-ngl", "999"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_f,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    ready_line = proc.stdout.readline().strip()
    log(f"CROSSWORD ENGINE READY: {ready_line} mem={read_meminfo()}")

    task_reports: list[dict[str, Any]] = []
    total_final_tokens = 0
    total_e2e_seconds = 0.0
    passed_all = 0

    try:
        for task in TASKS:
            log(f"=== TASK {task['id']} ===")
            kimi_prompt = format_kimi_nothink_prompt(task["prompt"])
            rounds_log: list[dict[str, Any]] = []
            t_task0 = time.perf_counter()

            if "forced_initial_draft" in task:
                draft_text = task["forced_initial_draft"]
                qwen_s = 0.0
            else:
                draft_text, qwen_s = call_qwen4_draft(task["prompt"])

            stop_reason = "max_rounds"
            final_n_draft = 0

            for rnd in range(1, MAX_CROSSWORD_ROUNDS + 1):
                req_line = (
                    f"{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t"
                    f"{escape_tab_field(kimi_prompt)}\t{escape_tab_field(draft_text)}\n"
                )
                proc.stdin.write(req_line)
                proc.stdin.flush()
                resp_raw = proc.stdout.readline().strip()
                res = json.loads(resp_raw)
                if "error" in res:
                    raise RuntimeError(f"Crossword engine error on {task['id']}: {res}")

                final_n_draft = int(res["n_draft"])
                exact_rate = res["exact_count"] / max(1, final_n_draft)
                valid_rate = res["valid_count"] / max(1, final_n_draft)
                crit = pick_critical_wrinkle(res["wrinkles"])
                elapsed_so_far = time.perf_counter() - t_task0

                crit_compact = ({k: v for k, v in crit.items() if k != "patched_prefix"}) if crit else None
                log(
                    f"  [Round {rnd}] n_prompt={res['n_prompt']} n_draft={final_n_draft} "
                    f"pass={res['pass_seconds']:.2f}s ({res['draft_tok_per_sec']:.2f} draft_tok/s, "
                    f"{res['total_tok_per_sec']:.2f} total_tok/s) "
                    f"exact={res['exact_count']}/{final_n_draft} ({exact_rate*100:.1f}%) "
                    f"valid={res['valid_count']}/{final_n_draft} ({valid_rate*100:.1f}%) "
                    f"wrinkles={len(res['wrinkles'])} crit={crit_compact}"
                )
                if res["wrinkles"]:
                    compact_w = [{k: v for k, v in w.items() if k != "patched_prefix"} for w in res["wrinkles"]]
                    log("  [WRINKLES_LIST] " + json.dumps(compact_w, ensure_ascii=False))
                # 2026-11-16 規約: 各ラウンドの全文を省略せず出力・保存する
                print(f"  [ROUND {rnd} FULL TEXT]\n{draft_text}\n  [/ROUND {rnd}]", flush=True)

                rounds_log.append(
                    {
                        "round": rnd,
                        "elapsed_seconds": round(elapsed_so_far, 3),
                        "qwen_draft_seconds": round(qwen_s, 3),
                        "kimi_b128_pass_seconds": round(res["pass_seconds"], 3),
                        "kimi_draft_tok_per_sec": round(res["draft_tok_per_sec"], 3),
                        "kimi_total_tok_per_sec": round(res["total_tok_per_sec"], 3),
                        "n_prompt": res["n_prompt"],
                        "n_draft": final_n_draft,
                        "exact_count": res["exact_count"],
                        "valid_count": res["valid_count"],
                        "wrinkles": res["wrinkles"],
                        "critical_wrinkle": crit,
                        "full_text": draft_text,
                    }
                )

                if crit is None:
                    stop_reason = "no_critical_wrinkle_accepted"
                    break

                # 重大なシワが見つかった場合: C++ 側で UTF-8 安全に構築したプレフィックス + Kimi 修正語から Qwen4 に残りを埋めさせる
                patched_prefix = str(crit.get("patched_prefix") or "")
                if not patched_prefix:
                    stop_reason = "empty_patch_prefix"
                    break
                cont, qwen_s = call_qwen4_draft(task["prompt"], prefix_continuation=patched_prefix, max_tokens=96)
                draft_text = patched_prefix + cont

            e2e_s = time.perf_counter() - t_task0
            content_ok = all(sub in draft_text for sub in task["required_substrings"])
            for bad in task.get("forbidden_final_substrings", []):
                if bad in draft_text:
                    content_ok = False
            if content_ok:
                passed_all += 1

            eff_tps = final_n_draft / max(1e-6, e2e_s)
            total_final_tokens += final_n_draft
            total_e2e_seconds += e2e_s
            mem_now = read_meminfo()
            log(
                f"==> DONE {task['id']}: ok={content_ok} rounds={len(rounds_log)} stop={stop_reason} "
                f"tok={final_n_draft} e2e={e2e_s:.2f}s eff={eff_tps:.2f} tok/s "
                f"MemAvail={mem_now['mem_avail_gib']}GiB Swap={mem_now['swap_used_bytes']}B"
            )
            task_reports.append(
                {
                    "id": task["id"],
                    "content_ok": content_ok,
                    "stop_reason": stop_reason,
                    "rounds_count": len(rounds_log),
                    "final_n_draft": final_n_draft,
                    "e2e_seconds": round(e2e_s, 3),
                    "effective_tok_per_sec": round(eff_tps, 3),
                    "mem_after": mem_now,
                    "final_text": draft_text,
                    "rounds": rounds_log,
                }
            )
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        stderr_f.close()

    overall_eff = total_final_tokens / max(1e-6, total_e2e_seconds)
    out = {
        "passed": passed_all,
        "total": len(TASKS),
        "total_final_tokens": total_final_tokens,
        "total_e2e_seconds": round(total_e2e_seconds, 3),
        "overall_effective_tok_per_sec": round(overall_eff, 3),
        "tasks": task_reports,
    }
    RESULTS_JSON = BASE_DIR / f"kimi_crossword_b128_top{args.mid_topk}_results.json"
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        f"CROSSWORD_B128_SUMMARY passed={passed_all}/{len(TASKS)} "
        f"total_tok={total_final_tokens} e2e={total_e2e_seconds:.2f}s "
        f"overall_eff={overall_eff:.2f} tok/s mem={read_meminfo()}"
    )


if __name__ == "__main__":
    main()
