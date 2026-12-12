#!/usr/bin/env python3
"""KISNnoichigeki V6.6.1 — ChatGPT Experiment #1: 100 Independent Unseen Prompts Full Token-ID Exact Match.

責務 (Responsibility):
  - ChatGPT 外部監査の要件 ①（Lossless Greedy Speculative Decoding 認定）に基づき、
    公式 6 問・蒸留プロンプトと完全独立な 100 問（10 分野 × 各 10 問）の未使用プロンプトに対し、
    `llama-server /completion` (`temperature=0.0`, `return_tokens=true`) で
    EOS/EOG を含む **全生成トークン ID 列 (`tokens`)** を取得し、
    `AR (T=1)` vs `DSpark` で以下 3 指標の完全ゼロを検証する:
      - `token_mismatch_count = 0`
      - `sequence_mismatch_count = 0`
      - `eos_mismatch_count = 0`
  - Track A (`M=0` 2-bit H64-VQ, 100 問, `max_tokens=512`) に加え、
    Track C (`M=-1` Pure 4-bit MXFP4, 10 分野代表 10 問, `max_tokens=256`) も独立検証する。
  - 出力 JSON にはローカル個人パスを含めず、全生成トークン ID 列と全文を原子的保存する。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

kServerBin = Path(os.environ.get("KISN_LLAMA_SERVER_BIN", "./llama-server"))
kV66LibDir = Path(os.environ.get("KISN_V66_LIB_DIR", "./ds41_v66_lossless"))
kModelGguf = Path(os.environ.get("KISN_MODEL_GGUF", "./DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00044.gguf"))
kPackDir = Path(os.environ.get("KISN_PACK_DIR", "./pack"))
kH64Host = os.environ.get("KISN_H64_VQ_HOST", "127.0.0.1:19996")
kDsparkV652Bit = Path(os.environ.get("KISN_DSPARK_GGUF", "./dspark-v65-2bit.gguf"))


def wrap_ds41(user_msg: str) -> str:
    return f"<｜begin▁of▁sentence｜><｜User｜>{user_msg}<｜Assistant｜></think>"


# 100 independent unseen prompts across 10 domains (10 each; zero overlap with official 6 or distillation set)
kUnseen100Specs: tuple[tuple[str, str, str], ...] = (
    # --- 1. Arithmetic & Word Problems (10) ---
    ("arith_01", "arithmetic", "A bakery sells muffins for $3.50 each and cookies for $1.75 each. If Maya buys 6 muffins and 8 cookies, how much change does she get from $50?"),
    ("arith_02", "arithmetic", "A rectangular garden is 14 meters long and 9 meters wide. A path 1 meter wide is built all around the outside. What is the area of the path alone?"),
    ("arith_03", "arithmetic", "Two pipes fill a tank. Pipe A fills it in 6 hours and Pipe B fills it in 4 hours. How many hours and minutes does it take when both pipes run together?"),
    ("arith_04", "arithmetic", "A jacket originally priced at $160 is discounted by 25%, and then an 8% sales tax is added. What is the final price?"),
    ("arith_05", "arithmetic", "時速45kmで走るバスと、時速60kmで走る乗用車が同時に同じ地点から同じ方向へ出発しました。2時間20分後には何km離れていますか？"),
    ("arith_06", "arithmetic", "食塩水300gに食塩が18g溶けています。これに水を何g加えると濃度が4%になりますか？"),
    ("arith_07", "arithmetic", "A car averages 16 km per liter of fuel. Fuel costs 175 yen per liter. How much does a 400 km round trip cost in yen?"),
    ("arith_08", "arithmetic", "If 5 machines produce 200 widgets in 4 hours, how many widgets can 8 identical machines produce in 6 hours?"),
    ("arith_09", "arithmetic", "An investment grows by 10% in year 1 and loses 10% in year 2. Starting from $1,000, what is the final value?"),
    ("arith_10", "arithmetic", "ある本の全体の3/8を読んだところ、残りは125ページでした。この本は全部で何ページありますか？"),
    # --- 2. Algebra, Number Theory & Proofs (10) ---
    ("math_01", "math", "Solve the quadratic equation 3x^2 - 11x + 6 = 0 and verify both roots."),
    ("math_02", "math", "Prove concisely that the sum of the first n odd positive integers equals n^2."),
    ("math_03", "math", "Find the greatest common divisor of 462 and 1071 using the Euclidean algorithm."),
    ("math_04", "math", "Explain why 0.999... (repeating) is strictly equal to 1 using a short algebraic proof."),
    ("math_05", "math", "Solve the system: 2x + 5y = 19 and 4x - 3y = -1."),
    ("math_06", "math", "Prove that the product of any three consecutive integers is always divisible by 6."),
    ("math_07", "math", "Compute the derivative of f(x) = x^3 * ln(x) for x > 0."),
    ("math_08", "math", "What is the remainder when 2^20 is divided by 7? Show modular arithmetic steps."),
    ("math_09", "math", "等比数列 3, 6, 12, ... の初項から第8項までの和を求めてください。"),
    ("math_10", "math", "Show that log_2(3) is irrational in a few lines."),
    # --- 3. Coding & Debugging (10) ---
    ("code_01", "coding", "Write a concise Python function to merge two sorted lists into one sorted list without using sort()."),
    ("code_02", "coding", "Write a short C++17 function that reverses a std::string in-place without allocating extra memory."),
    ("code_03", "coding", "Write a SQL query to find the second highest distinct salary from an `employees(id, salary)` table."),
    ("code_04", "coding", "Write a concise Python function `lru_dedup(items)` that removes duplicates while preserving first-seen order."),
    ("code_05", "coding", "Explain the bug in C: `char *p = malloc(10); free(p); p[0] = 'a';` and how to avoid it."),
    ("code_06", "coding", "Write a Rust function `gcd(mut a: u64, mut b: u64) -> u64` iteratively."),
    ("code_07", "coding", "Write a Python generator that yields Fibonacci numbers indefinitely and show how to take the first 10."),
    ("code_08", "coding", "Write a bash one-liner (using standard POSIX tools) to count how many `.py` files exist under the current directory."),
    ("code_09", "coding", "Pythonで辞書のキーと値を入れ替える関数を、値が重複した場合の注意点も含めて簡潔に書いてください。"),
    ("code_10", "coding", "Write a concise Python function to check whether a string of brackets `()[]{}` is balanced."),
    # --- 4. Algorithms & Data Structures (10) ---
    ("algo_01", "algorithms", "Compare quicksort and mergesort on worst-case time complexity, space complexity, and stability."),
    ("algo_02", "algorithms", "Explain in 3 concise steps how Dijkstra's shortest-path algorithm works and why negative edge weights break it."),
    ("algo_03", "algorithms", "What is the time complexity of building a binary heap from an unsorted array of n elements, and why is it not O(n log n)?"),
    ("algo_04", "algorithms", "Briefly explain how a Bloom filter works and why it can have false positives but never false negatives."),
    ("algo_05", "algorithms", "Explain the difference between BFS and DFS for finding shortest paths in an unweighted graph."),
    ("algo_06", "algorithms", "What is amortized O(1) insertion in a dynamic array (e.g., std::vector) when doubling capacity?"),
    ("algo_07", "algorithms", "Briefly explain how a Trie accelerates prefix lookup compared to a hash table."),
    ("algo_08", "algorithms", "Explain topological sort and state the necessary and sufficient condition for a directed graph to have one."),
    ("algo_09", "algorithms", "動的計画法（DP）と分割統治法の違いを具体例を1つ挙げて簡潔に説明してください。"),
    ("algo_10", "algorithms", "Explain why consistent hashing minimizes key movement when adding or removing a cache server."),
    # --- 5. Physics, Chemistry & Earth Science (10) ---
    ("sci_01", "science", "Explain concisely why the sky appears blue during the day and reddish at sunset."),
    ("sci_02", "science", "Why does ice float on liquid water, and why is this property important for aquatic life in winter?"),
    ("sci_03", "science", "State Newton's three laws of motion in one crisp sentence each."),
    ("sci_04", "science", "Explain the difference between covalent, ionic, and metallic bonds concisely."),
    ("sci_05", "science", "Why do astronauts appear weightless in low Earth orbit even though Earth's gravity there is ~90% of surface gravity?"),
    ("sci_06", "science", "Explain what a semiconductor p-n junction diode does in forward bias vs reverse bias."),
    ("sci_07", "science", "Why does sound travel faster in water than in air?"),
    ("sci_08", "science", "光合成の明反応と暗反応（カルビン回路）の役割の違いを簡潔に説明してください。"),
    ("sci_09", "science", "What causes Earth's seasons—distance from the Sun or axial tilt? Explain briefly."),
    ("sci_10", "science", "Explain the Doppler effect using an ambulance siren as an example."),
    # --- 6. Computer Architecture, OS & GPU Systems (10) ---
    ("sys_01", "systems", "Explain why floating-point atomicAdd across GPU thread blocks is non-deterministic."),
    ("sys_02", "systems", "Explain the difference between virtual memory paging, page faults, and swap thrashing."),
    ("sys_03", "systems", "What is false sharing in multi-core CPU caches, and how do you fix it?"),
    ("sys_04", "systems", "Briefly explain what `O_DIRECT` and `io_uring` do on Linux for high-throughput NVMe reads."),
    ("sys_05", "systems", "Why is memory bandwidth often a tighter bottleneck than FLOPS during single-batch LLM decoding?"),
    ("sys_06", "systems", "Explain the difference between a process and a thread in Linux."),
    ("sys_07", "systems", "What does `madvise(MADV_DONTNEED)` do to anonymous private pages on Linux?"),
    ("sys_08", "systems", "GPUのL2キャッシュとHBM/DRAMの帯域・レイテンシの違いが推論設計に与える影響を簡潔に述べてください。"),
    ("sys_09", "systems", "Explain why two's-complement integer addition modulo 2^64 is associative and commutative."),
    ("sys_10", "systems", "What is warp divergence on NVIDIA GPUs and how does it impact throughput?"),
    # --- 7. Japanese Reasoning, Grammar & Pragmatics (10) ---
    ("jp_01", "japanese", "「きしゃのきしゃがきしゃできしゃした」を漢字かな交じり文に直し、各「きしゃ」の意味を簡潔に説明してください。"),
    ("jp_02", "japanese", "「ここではきものをぬいでください」の2通りの解釈を示し、それぞれどんな場面か説明してください。"),
    ("jp_03", "japanese", "「役不足」の本来の意味と、よくある誤用との違いを2文で説明してください。"),
    ("jp_04", "japanese", "敬語の「尊敬語」「謙譲語」「丁寧語」の違いを、「見る」を例にして簡潔に示してください。"),
    ("jp_05", "japanese", "「情けは人の為ならず」の正しい意味を簡潔に説明してください。"),
    ("jp_06", "japanese", "「風邪をひく」の「ひく」が他の「ひく」（ピアノを弾く、辞書を引く等）とどう使い分けられるか簡潔に述べてください。"),
    ("jp_07", "japanese", "日本語の助詞「は」と「が」の基本的なニュアンスの違いを例文1組で説明してください。"),
    ("jp_08", "japanese", "「犬も歩けば棒に当たる」の2つの解釈（良い意味・悪い意味）を簡潔に教えてください。"),
    ("jp_09", "japanese", "「おたくのお嬢さん、ピアノ上手になりはりましたなあ」が皮肉になり得る文脈を簡潔に説明してください。"),
    ("jp_10", "japanese", "「すもももももももものうち」の意味を分かりやすく区切って説明してください。"),
    # --- 8. History, Geography & Economics (10) ---
    ("hum_01", "humanities", "Briefly explain the historical significance of the Gutenberg printing press."),
    ("hum_02", "humanities", "Explain the economic concept of opportunity cost with a simple everyday example."),
    ("hum_03", "humanities", "Why did the Meiji Restoration rapidly transform Japan's economy and institutions in the late 19th century?"),
    ("hum_04", "humanities", "What is the difference between GDP and GNP (or GNI) in macroeconomics?"),
    ("hum_05", "humanities", "Explain why the Suez Canal and Panama Canal are strategically critical to global maritime trade."),
    ("hum_06", "humanities", "What is comparative advantage in international trade? Give a concise 2-country illustration."),
    ("hum_07", "humanities", "江戸時代の参勤交代が当時の交通や経済に与えた影響を2点挙げてください。"),
    ("hum_08", "humanities", "Explain the difference between inflation and deflation and why central banks target modest positive inflation."),
    ("hum_09", "humanities", "Why do coastal cities typically have milder seasonal temperature swings than inland continental cities?"),
    ("hum_10", "humanities", "Briefly describe the purpose of the Bretton Woods system established in 1944."),
    # --- 9. Logic, Probability & Combinatorics (10) ---
    ("log_01", "logic", "In the Monty Hall problem with 3 doors, why does switching give a 2/3 chance of winning? Explain concisely."),
    ("log_02", "logic", "You have two fair 6-sided dice. What is the probability that their sum is 7?"),
    ("log_03", "logic", "How many distinct 4-letter strings can be formed from the letters of the word `NOON`?"),
    ("log_04", "logic", "A bag has 3 red balls and 2 blue balls. Two balls are drawn without replacement. What is the probability both are red?"),
    ("log_05", "logic", "Explain the contrapositive of the statement 'If it rains, the street gets wet' and why it is logically equivalent."),
    ("log_06", "logic", "In a room of 5 people, everyone shakes hands with everyone else exactly once. How many handshakes occur?"),
    ("log_07", "logic", "A test for a 1% prevalence disease has 99% sensitivity and 99% specificity. If someone tests positive, what is the probability they actually have the disease?"),
    ("log_08", "logic", "3枚のコインを同時に投げたとき、少なくとも1枚が表になる確率を求めてください。"),
    ("log_09", "logic", "You have 8 identical-looking coins, one of which is heavier. Using a balance scale, what is the minimum number of weighings needed to guarantee finding the heavier coin?"),
    ("log_10", "logic", "Explain the Pigeonhole Principle and give one short example."),
    # --- 10. Structured Writing & EN<->JA Translation (10) ---
    ("wrt_01", "writing", "Translate naturally into Japanese: 'Deterministic execution is essential for reproducing subtle numerical bugs.'"),
    ("wrt_02", "writing", "Translate naturally into English: 'このシステムはスワップを一切発生させずに安定稼働します。'"),
    ("wrt_03", "writing", "Write a polite 3-sentence English email declining a meeting invitation due to a schedule conflict and proposing Tuesday at 10 AM."),
    ("wrt_04", "writing", "Summarize the core principle of speculative decoding in exactly 2 clear sentences."),
    ("wrt_05", "writing", "Rewrite this sentence to be clearer and more concise: 'Due to the fact that the server experienced a sudden increase in traffic, response times became noticeably slower for users.'"),
    ("wrt_06", "writing", "Give 3 practical tips for writing maintainable technical documentation."),
    ("wrt_07", "writing", "次の日本語を自然なビジネス英語に訳してください：「ご指摘いただいた数値の不一致について、原因を特定し修正を完了しました。」"),
    ("wrt_08", "writing", "Convert the following checklist into a valid JSON object with keys `task` and `done`: 1. Run unit tests (done), 2. Deploy service (pending)."),
    ("wrt_09", "writing", "Explain what 'apples-to-apples comparison' means in benchmarking in 2 sentences."),
    ("wrt_10", "writing", "Write a 3-bullet executive summary of why isolating implementation bugs from quantization error matters in LLM evaluation."),
)


def read_mem_and_swap_kib() -> tuple[int, int]:
    avail_kib, sw_tot, sw_free = 0, 0, 0
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            avail_kib = int(line.split()[1])
        elif line.startswith("SwapTotal:"):
            sw_tot = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            sw_free = int(line.split()[1])
    return avail_kib, max(0, sw_tot - sw_free)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 480.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_arm_prompts(
    *,
    arm_name: str,
    prompts: list[tuple[str, str, str]],
    env_overrides: dict[str, str],
    dspark_gguf: Path | None,
    n_max: int,
    p_min: float,
    max_tokens: int,
    port: int,
    checkpoint_cb=None,
) -> dict[str, Any]:
    avail_kib, swap_kib = read_mem_and_swap_kib()
    print(f"\n=== ARM {arm_name} ({len(prompts)} prompts, max_tokens={max_tokens}, MemAvail={avail_kib/1048576:.2f} GiB, Swap={swap_kib} KiB) ===", flush=True)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{kV66LibDir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["LLAMA_UNIT_GPU"] = "1"
    env["LLAMA_UNIT_GPU_PREFILL"] = "1"
    env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
    env["LLAMA_UNIT_GPU_DISCRETE"] = "0"
    env["LLAMA_UNIT_GPU_H64_VQ_HOST"] = kH64Host
    env["LLAMA_UNIT_GPU_H64_BG_WARMUP"] = "0"
    env["LLAMA_UNIT_GPU_PACK"] = str(kPackDir)
    env["LLAMA_ENGRAM_DIRECT"] = "1"
    env["LLAMA_ENGRAM_CACHE_MB"] = "128"
    env["LLAMA_KISN_EXACT_T1_MATCH"] = "1"
    env.pop("GGML_CUDA_GRAPH_SEGMENTS", None)
    env.pop("LLAMA_SPEC_RELAX_TOPK", None)
    env.pop("LLAMA_SPEC_RELAX_MARGIN", None)
    env.update(env_overrides)

    cmd = [
        str(kServerBin),
        "-m", str(kModelGguf),
        "-ngl", "99",
        "-lm", "mmap",
        "-fit", "off",
        "-nr",
        "--no-host",
        "-ot", "_exps=CPU,engram_embd=CPU",
        "-c", "4096",
        "-b", "512",
        "-ub", "256",
        "-fa", "on",
        "-t", "2",
        "-tb", "8",
        "--parallel", "1",
        "--no-webui",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if dspark_gguf is not None and n_max > 0:
        cmd.extend([
            "--spec-type", "draft-dspark",
            "-md", str(dspark_gguf),
            "-ngld", "99",
            "--spec-draft-n-max", str(n_max),
            "--spec-draft-p-min", f"{p_min:.2f}",
        ])

    log_path = Path(f"/tmp/v67_exp1_{arm_name}.log")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    items: list[dict[str, Any]] = []

    try:
        ready = False
        for _ in range(360):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early: {log_path.read_text(errors='replace')[-1500:]}")
            try:
                if http_json(f"{base_url}/health", timeout_s=2.0).get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("llama-server health timeout")

        sum_tok = 0
        sum_dec_s = 0.0
        sum_wall_s = 0.0
        sum_draft = 0
        sum_acc = 0
        min_avail_gib = 999.0
        max_swap_kib = 0

        for idx, (pid, domain, user_msg) in enumerate(prompts):
            t0 = time.perf_counter()
            resp = http_json(
                f"{base_url}/completion",
                {
                    "prompt": wrap_ds41(user_msg),
                    "n_predict": max_tokens,
                    "temperature": 0.0,
                    "top_k": 1,
                    "cache_prompt": False,
                    "return_tokens": True,
                },
                timeout_s=600.0,
            )
            wall_s = time.perf_counter() - t0
            tm = resp.get("timings", {})
            n_pred = int(tm.get("predicted_n", resp.get("tokens_predicted", 0)))
            dec_ms = float(tm.get("predicted_ms", wall_s * 1000.0))
            draft_n = int(tm.get("draft_n", 0))
            draft_acc = int(tm.get("draft_n_accepted", 0))
            raw_tokens = [int(t) for t in resp.get("tokens", [])]
            stop_type = str(resp.get("stop_type", ""))
            content = str(resp.get("content", ""))

            avail_k, swap_k = read_mem_and_swap_kib()
            avail_g = avail_k / 1048576.0
            min_avail_gib = min(min_avail_gib, avail_g)
            max_swap_kib = max(max_swap_kib, swap_k)

            sum_tok += n_pred
            sum_dec_s += dec_ms / 1000.0
            sum_wall_s += wall_s
            sum_draft += draft_n
            sum_acc += draft_acc

            items.append({
                "id": pid,
                "domain": domain,
                "n_gen": n_pred,
                "stop_type": stop_type,
                "tokens": raw_tokens,
                "wall_seconds": round(wall_s, 4),
                "dec_tps": round(n_pred / max(1e-6, dec_ms / 1000.0), 3),
                "e2e_tps": round(n_pred / max(1e-6, wall_s), 3),
                "draft_n": draft_n,
                "draft_accepted": draft_acc,
                "avail_gib": round(avail_g, 2),
                "swap_kib": swap_k,
                "content": content,
            })
            if (idx + 1) % 10 == 0 or (idx + 1) == len(prompts):
                agg_dec = sum_tok / max(1e-6, sum_dec_s)
                agg_e2e = sum_tok / max(1e-6, sum_wall_s)
                acc_pct = (100.0 * sum_acc / sum_draft) if sum_draft > 0 else 0.0
                print(
                    f"  [{arm_name} {idx+1:3d}/{len(prompts)}] tot_tok={sum_tok:6d} "
                    f"agg_dec={agg_dec:5.2f} e2e={agg_e2e:5.2f} acc={acc_pct:4.1f}% "
                    f"min_avail={min_avail_gib:4.1f}G swap={max_swap_kib}K",
                    flush=True,
                )
                if checkpoint_cb is not None:
                    checkpoint_cb(arm_name, items)

        return {
            "arm": arm_name,
            "dspark_gguf": dspark_gguf.name if dspark_gguf is not None else None,
            "n_prompts": len(items),
            "max_tokens": max_tokens,
            "total_tokens": sum_tok,
            "agg_dec_tps": round(sum_tok / max(1e-6, sum_dec_s), 3),
            "agg_e2e_tps": round(sum_tok / max(1e-6, sum_wall_s), 3),
            "agg_acc_pct": round((100.0 * sum_acc / sum_draft) if sum_draft > 0 else 0.0, 2),
            "min_avail_gib": round(min_avail_gib, 2),
            "max_swap_kib": max_swap_kib,
            "items": items,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()


def compare_token_arms(ar_items: list[dict[str, Any]], sd_items: list[dict[str, Any]]) -> dict[str, Any]:
    token_mismatch_count = 0
    sequence_mismatch_count = 0
    eos_mismatch_count = 0
    text_mismatch_count = 0
    total_tokens_compared = 0
    mismatches: list[dict[str, Any]] = []

    for a, b in zip(ar_items, sd_items):
        assert a["id"] == b["id"]
        ta, tb = a["tokens"], b["tokens"]
        total_tokens_compared += max(len(ta), len(tb))
        eos_same = (a["stop_type"] == b["stop_type"]) and (
            (len(ta) == 0 and len(tb) == 0) or (len(ta) > 0 and len(tb) > 0 and ta[-1] == tb[-1])
        )
        if not eos_same:
            eos_mismatch_count += 1
        if a["content"] != b["content"]:
            text_mismatch_count += 1

        first_pos = -1
        pos_diffs = 0
        for i in range(min(len(ta), len(tb))):
            if ta[i] != tb[i]:
                pos_diffs += 1
                if first_pos < 0:
                    first_pos = i
        if len(ta) != len(tb):
            pos_diffs += abs(len(ta) - len(tb))
            if first_pos < 0:
                first_pos = min(len(ta), len(tb))

        if pos_diffs > 0:
            sequence_mismatch_count += 1
            token_mismatch_count += pos_diffs
            mismatches.append({
                "id": a["id"],
                "first_mismatch_pos": first_pos,
                "ar_len": len(ta),
                "sd_len": len(tb),
                "ar_tok": ta[first_pos] if first_pos < len(ta) else None,
                "sd_tok": tb[first_pos] if first_pos < len(tb) else None,
                "ar_stop": a["stop_type"],
                "sd_stop": b["stop_type"],
            })

    n_seq = len(ar_items)
    upper_95_seq = (1.0 - (0.05 ** (1.0 / n_seq))) if (n_seq > 0 and sequence_mismatch_count == 0) else None
    return {
        "n_sequences": n_seq,
        "total_tokens_compared": total_tokens_compared,
        "token_mismatch_count": token_mismatch_count,
        "sequence_mismatch_count": sequence_mismatch_count,
        "eos_mismatch_count": eos_mismatch_count,
        "text_mismatch_count": text_mismatch_count,
        "one_sided_95_upper_bound_if_zero": round(upper_95_seq, 6) if upper_95_seq is not None else None,
        "mismatches": mismatches,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18448)
    ap.add_argument("--n-trackA", type=int, default=100)
    ap.add_argument("--max-tokens-A", type=int, default=512)
    ap.add_argument("--n-trackC", type=int, default=10)
    ap.add_argument("--max-tokens-C", type=int, default=256)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/v67_exp1_100prompts_tokids_gb10.json"))
    args = ap.parse_args()

    prompts_a = list(kUnseen100Specs[:args.n_trackA])
    # 1 representative prompt from each of the 10 domains for Track C Pure 4-bit!
    prompts_c = [kUnseen100Specs[i * 10] for i in range(min(10, args.n_trackC))]

    results: dict[str, Any] = {
        "timestamp_unix": time.time(),
        "trackA_config": {"n_prompts": len(prompts_a), "max_tokens": args.max_tokens_A, "residual_m": 0},
        "trackC_config": {"n_prompts": len(prompts_c), "max_tokens": args.max_tokens_C, "residual_m": -1},
        "arms": {},
        "comparisons": {},
    }

    def ckpt(arm_name: str, items: list[dict[str, Any]]) -> None:
        results["arms"][arm_name] = {"partial": True, "n_done": len(items), "items": items}
        save_atomic(args.out_json, results)

    # 1. Track A (2-bit H64-VQ, M=0): 100 unseen prompts x max_tokens=512
    env_a = {
        "LLAMA_UNIT_GPU_H64_DYNAMIC_RAM": "1",
        "LLAMA_UNIT_GPU_H64_RAM_GB": "80.0",
        "LLAMA_UNIT_GPU_H64_MIN_FREE_GB": "4.0",
        "LLAMA_UNIT_GPU_H64_GROW_FREE_GB": "6.0",
        "LLAMA_UNIT_GPU_H64_SPEC_PRIORITY": "1",
        "LLAMA_UNIT_GPU_EXACT_CACHE_GB": "0",
        "LLAMA_UNIT_GPU_EXACT_UNIT_CACHE_GB": "0",
        "LLAMA_UNIT_GPU_RESIDUAL_M": "0",
    }
    a_ar = run_arm_prompts(
        arm_name="trackA_ar_100", prompts=prompts_a, env_overrides=env_a,
        dspark_gguf=None, n_max=0, p_min=0.0, max_tokens=args.max_tokens_A,
        port=args.port, checkpoint_cb=ckpt,
    )
    results["arms"]["trackA_ar_100"] = a_ar
    save_atomic(args.out_json, results)

    a_sd = run_arm_prompts(
        arm_name="trackA_dspark_100", prompts=prompts_a, env_overrides=env_a,
        dspark_gguf=kDsparkV652Bit, n_max=5, p_min=0.55, max_tokens=args.max_tokens_A,
        port=args.port, checkpoint_cb=ckpt,
    )
    results["arms"]["trackA_dspark_100"] = a_sd
    cmp_a = compare_token_arms(a_ar["items"], a_sd["items"])
    results["comparisons"]["trackA_ar_vs_dspark_100"] = cmp_a
    save_atomic(args.out_json, results)

    # 2. Track C (Pure 4-bit MXFP4, M=-1): 10 domain-representative unseen prompts x max_tokens=256
    if prompts_c:
        env_c = {
            "LLAMA_UNIT_GPU_H64_DYNAMIC_RAM": "0",
            "LLAMA_UNIT_GPU_H64_RAM_GB": "1.0",
            "LLAMA_UNIT_GPU_EXACT_CACHE_GB": "48",
            "LLAMA_UNIT_GPU_EXACT_UNIT_CACHE_GB": "0",
            "LLAMA_UNIT_GPU_RESIDUAL_M": "-1",
        }
        c_ar = run_arm_prompts(
            arm_name="trackC_pure4bit_ar_10", prompts=prompts_c, env_overrides=env_c,
            dspark_gguf=None, n_max=0, p_min=0.0, max_tokens=args.max_tokens_C,
            port=args.port, checkpoint_cb=ckpt,
        )
        results["arms"]["trackC_pure4bit_ar_10"] = c_ar
        save_atomic(args.out_json, results)

        c_sd = run_arm_prompts(
            arm_name="trackC_pure4bit_dspark_10", prompts=prompts_c, env_overrides=env_c,
            dspark_gguf=kDsparkV652Bit, n_max=5, p_min=0.55, max_tokens=args.max_tokens_C,
            port=args.port, checkpoint_cb=ckpt,
        )
        results["arms"]["trackC_pure4bit_dspark_10"] = c_sd
        cmp_c = compare_token_arms(c_ar["items"], c_sd["items"])
        results["comparisons"]["trackC_ar_vs_dspark_10"] = cmp_c
        save_atomic(args.out_json, results)

    print("\n=====================================================================", flush=True)
    print(
        f"V6.6.1 EXP #1 Track A ({cmp_a['n_sequences']} unseen, {cmp_a['total_tokens_compared']} tok): "
        f"token_mm={cmp_a['token_mismatch_count']} seq_mm={cmp_a['sequence_mismatch_count']} "
        f"eos_mm={cmp_a['eos_mismatch_count']} (95% UCB={cmp_a['one_sided_95_upper_bound_if_zero']})",
        flush=True,
    )
    if "trackC_ar_vs_dspark_10" in results["comparisons"]:
        cc = results["comparisons"]["trackC_ar_vs_dspark_10"]
        print(
            f"V6.6.1 EXP #1 Track C ({cc['n_sequences']} unseen, {cc['total_tokens_compared']} tok): "
            f"token_mm={cc['token_mismatch_count']} seq_mm={cc['sequence_mismatch_count']} "
            f"eos_mm={cc['eos_mismatch_count']}",
            flush=True,
        )
    print("=====================================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
