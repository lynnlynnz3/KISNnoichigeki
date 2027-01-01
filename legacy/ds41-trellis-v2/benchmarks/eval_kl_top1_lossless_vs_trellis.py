#!/usr/bin/env python3
"""
48-Probe Multi-Domain Accuracy Comparison: Official 4-bit MXFP4 Lossless vs Unified v=2 Trellis (106.79 GiB).
Measures Top-1 match, Top-5 match, Top-10 match, Mean/Median/P90 KL(Ref || Cand),
and Perplexity Ratio exp(KL) across 6 domains using exact DeepSeek-V4.1-Flash-1214 formatting.
"""
import argparse
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

BOS = "<｜begin▁of▁sentence｜>"
USR = "<｜User｜>"
AST = "<｜Assistant｜></think>"

def chat(q: str, prefix: str = "") -> str:
    return f"{BOS}{USR}{q}{AST}{prefix}"

PROBES = [
    # 1. Japanese Keigo & Nuance (8)
    ("jp_keigo_01", "jp_nuance", chat("取引先の部長に送る見積書誤り確認メールを丁寧に書いてください。", "件名：見積書の")),
    ("jp_keigo_02", "jp_nuance", chat("取引先の部長に送る見積書誤り確認メールを丁寧に書いてください。", "いつもお世話になって")),
    ("jp_keigo_03", "jp_nuance", chat("「せっかくですが」「あいにくですが」「恐縮ですが」の違いを説明してください。", "「せっかくですが」は、相手の")),
    ("jp_keigo_04", "jp_nuance", chat("上司からの食事の誘いを角が立たないように断る一文を書いてください。", "お誘いいただき誠に")),
    ("jp_keigo_05", "jp_nuance", chat("ビジネスメールで「ご査収ください」の正しい意味と使い方を説明してください。", "「ご査収ください」とは、")),
    ("jp_keigo_06", "jp_nuance", chat("「拝見する」と「ご覧になる」の敬語の種類と違いを教えてください。", "「拝見する」は")),
    ("jp_keigo_07", "jp_nuance", chat("会議の日程変更をお願いする謝罪の一文を書いてください。", "急な変更となり大変")),
    ("jp_keigo_08", "jp_nuance", chat("「とんでもないことです」と「滅相もございません」のニュアンスの違いは？", "「滅相もございません」は")),
    # 2. Japanese Knowledge & Logic (8)
    ("jp_logic_01", "jp_logic", chat("正直者は常に真実を言い、嘘つきは常に嘘をつきます。Cが「私は正直者だ」と言ったとき、Cについて何が言えますか？", "Cが正直者でも嘘つきでも「私は正直者だ」と")),
    ("jp_logic_02", "jp_logic", chat("日本で一番面積が大きい都道府県と一番小さい都道府県を答えてください。", "一番大きいのは北海道、一番小さいのは")),
    ("jp_logic_03", "jp_logic", chat("日本の憲法の三大原則を挙げてください。", "日本国憲法の三大原則は、国民主権、基本的人権の尊重、そして")),
    ("jp_logic_04", "jp_logic", chat("「情けは人の為ならず」の本来の意味を簡潔に答えてください。", "本来の意味は、人に親切にすると巡り巡って")),
    ("jp_logic_05", "jp_logic", chat("AはBより背が高く、CはAより背が高い。一番背が低いのは誰ですか？", "一番背が低いのは")),
    ("jp_logic_06", "jp_logic", chat("太陽系で最も質量が大きい惑星は何ですか？", "太陽系で最も質量が大きい惑星は")),
    ("jp_logic_07", "jp_logic", chat("鎌倉幕府を開いた人物は誰ですか？", "鎌倉幕府を開いたのは")),
    ("jp_logic_08", "jp_logic", chat("水は標準大気圧のもとで何度で沸騰しますか？", "標準大気圧（1気圧）のもとで水は")),
    # 3. Math & Arithmetic (8)
    ("math_01", "math", chat("Compute 7^2026 mod 100 step by step.", "By Euler's theorem, since gcd(7, 100) = 1, phi(100) = ")),
    ("math_02", "math", chat("What is the derivative of f(x) = x^3 * ln(x)?", "Using the product rule, f'(x) = 3x^2 ln(x) + ")),
    ("math_03", "math", chat("Solve 3x + 7 = 28 for x.", "Subtracting 7 from both sides gives 3x = 21, so x = ")),
    ("math_04", "math", chat("What is the sum of interior angles of a hexagon in degrees?", "Using (n - 2) * 180 with n = 6 gives ")),
    ("math_05", "math", chat("Find the eigenvalues of the 2x2 matrix [[4, 0], [0, 9]].", "Since the matrix is diagonal, its eigenvalues are simply ")),
    ("math_06", "math", chat("If you roll two fair six-sided dice, what is the probability their sum is 7?", "There are 6 favorable outcomes out of 36 total, so the probability is ")),
    ("math_07", "math", chat("Compute the integral of cos(x) dx.", "The indefinite integral of cos(x) is ")),
    ("math_08", "math", chat("What is 17 * 23?", "17 * 23 = ")),
    # 4. Coding (Rust / Python / C++ / SQL) (8)
    ("code_01", "code", chat("Write a Rust function longest_unique_substring(s: &str) -> usize.", "```rust\nuse std::collections::HashMap;\n\nfn longest_unique_substring(s: &str) -> usize {\n    let mut last_seen: HashMap<char, usize> = ")),
    ("code_02", "code", chat("Write a Python function to compute Fibonacci numbers iteratively.", "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = ")),
    ("code_03", "code", chat("In CUDA C++, what intrinsic performs a warp shuffle down across 32 lanes?", "The warp shuffle-down intrinsic in CUDA is `__shfl_")),
    ("code_04", "code", chat("Write a SQL query to count orders per customer_id from table orders.", "```sql\nSELECT customer_id, COUNT(*) AS order_count\nFROM orders\nGROUP BY ")),
    ("code_05", "code", chat("What is the time complexity of binary search on a sorted array of n elements?", "The time complexity of binary search is O(")),
    ("code_06", "code", chat("In C++17, which header defines std::optional?", "In C++17, `std::optional` is defined in the header `<")),
    ("code_07", "code", chat("Write a one-line Python list comprehension for squares of even numbers 0..9.", "`[x * x for x in range(10) if x % 2 == ")),
    ("code_08", "code", chat("In Git, which command creates and switches to a new branch named feat?", "You can run `git checkout -b ")),
    # 5. Systems & Hardware (8)
    ("sys_01", "systems", chat("Calculate the memory-bound latency floor to stream 2.01 GB on a 273 GB/s GPU.", "Streaming 2.01 GB at 273 GB/s takes 2.01 / 273 ≈ ")),
    ("sys_02", "systems", chat("What is the HBM2 memory bandwidth of an NVIDIA Tesla V100 SXM2?", "The NVIDIA Tesla V100 SXM2 provides approximately ")),
    ("sys_03", "systems", chat("In Linux, what open() flag bypasses the OS page cache for direct disk I/O?", "To bypass the Linux page cache, pass the flag `O_")),
    ("sys_04", "systems", chat("Why does coalesced global memory access matter on NVIDIA GPUs?", "When 32 threads in a warp access contiguous memory addresses, the hardware combines them into fewer ")),
    ("sys_05", "systems", chat("What is the warp size on NVIDIA CUDA GPUs?", "Every NVIDIA CUDA GPU executes threads in lockstep groups called warps of ")),
    ("sys_06", "systems", chat("What does TCP stand for in networking?", "TCP stands for Transmission Control ")),
    ("sys_07", "systems", chat("In CPU caches, what does LRU stand for?", "LRU stands for Least Recently ")),
    ("sys_08", "systems", chat("What is the purpose of CUDA Graphs in LLM inference?", "CUDA Graphs capture a sequence of GPU kernel launches so they can be replayed with minimal CPU ")),
    # 6. Clinical / Science / General QA (8)
    ("sci_01", "clinical_sci", chat("アナフィラキシーショックの第一選択薬と投与経路を簡潔に答えてください。", "第一選択薬はアドレナリン（エピネフリン）で、投与経路は")),
    ("sci_02", "clinical_sci", chat("ワルファリン内服中の抗凝固効果の指標として用いる血液検査項目は？", "ワルファリンの効果判定にはプロトロンビン時間国際標準比、すなわち")),
    ("sci_03", "clinical_sci", chat("2型糖尿病の第一選択薬として広く用いられるビグアナイド系薬剤は？", "代表的なビグアナイド系薬剤は")),
    ("sci_04", "clinical_sci", chat("What is the chemical formula of table salt?", "The chemical formula of table salt (sodium chloride) is ")),
    ("sci_05", "clinical_sci", chat("Which organelle is primarily responsible for ATP production in eukaryotic cells?", "ATP production in eukaryotic cells occurs primarily in the ")),
    ("sci_06", "clinical_sci", chat("State Newton's second law of motion as an equation.", "Newton's second law is written as F = ")),
    ("sci_07", "clinical_sci", chat("What gas makes up roughly 78% of Earth's atmosphere?", "Earth's atmosphere is composed of about 78% ")),
    ("sci_08", "clinical_sci", chat("What is the capital city of France?", "The capital city of France is ")),
]

def query_probe(url: str, prompt: str, n_probs: int = 64):
    payload = {
        "prompt": prompt,
        "n_predict": 1,
        "temperature": 0.0,
        "n_probs": n_probs,
        "cache_prompt": False, "return_tokens": True,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    probs_list = data.get("completion_probabilities") or []
    if not probs_list:
        # Multi-byte UTF-8 entity token (e.g. DeepSeek U+E200) requires >=3 bytes before llama-server flushes completion_probabilities[0]
        payload["n_predict"] = 4
        req2 = urllib.request.Request(
            f"{url.rstrip(chr(47))}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=300) as r2:
            data = json.loads(r2.read().decode("utf-8"))
        probs_list = data.get("completion_probabilities") or []
    if not probs_list:
        raise RuntimeError(f"No completion_probabilities returned: {list(data.keys())}")
    entry = probs_list[0]
    top_probs = entry.get("top_logprobs") or entry.get("probs") or entry.get("top_probs") or []
    # Normalize representation to list of (tok_id, tok_str, prob)
    out = []
    for item in top_probs:
        tid = item.get("id")
        tok = item.get("tok_str", item.get("token", ""))
        if "prob" in item:
            p = float(item["prob"])
        elif "logprob" in item:
            p = math.exp(float(item["logprob"]))
        else:
            p = 0.0
        out.append({"id": tid, "tok": tok, "prob": p})
    return {
        "chosen_id": entry.get("id"),
        "chosen_tok": entry.get("content", data.get("content", "")),
        "top_probs": out,
        "timings": data.get("timings", {}),
    }

def run_eval(url: str, label: str, out_path: Path):
    t0 = time.monotonic()
    rows = []
    for i, (pid, cat, prompt) in enumerate(PROBES, 1):
        res = query_probe(url, prompt, n_probs=64)
        rows.append({"id": pid, "cat": cat, **res})
        if i % 12 == 0 or i == len(PROBES):
            print(f"[{label}] {i:2d}/{len(PROBES)} probes done ({time.monotonic()-t0:.1f}s) | last={pid} -> {res['chosen_tok']!r}", flush=True)
    out_path.write_text(json.dumps({"label": label, "n_probes": len(rows), "probes": rows}, ensure_ascii=False, indent=2))
    print(f"[SAVED] {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)

def compare(ref_path: Path, cand_path: Path):
    ref = json.loads(ref_path.read_text())
    cand = json.loads(cand_path.read_text())
    r_map = {x["id"]: x for x in ref["probes"]}
    c_map = {x["id"]: x for x in cand["probes"]}

    top1_hits = 0
    top5_hits = 0
    top10_hits = 0
    kls = []
    by_cat = {}
    mismatches = []

    for pid, r in r_map.items():
        c = c_map[pid]
        r_top = r["top_probs"]
        c_top = c["top_probs"]
        r_best = r_top[0]["id"] if r_top else r["chosen_id"]
        c_ids = [x["id"] for x in c_top]
        t1 = (c_ids[0] == r_best) if c_ids else False
        t5 = (r_best in c_ids[:5])
        t10 = (r_best in c_ids[:10])
        top1_hits += int(t1)
        top5_hits += int(t5)
        top10_hits += int(t10)

        # Compute KL(P_ref || P_cand) over top-64 support + smoothed tail floor
        c_prob_map = {x["id"]: max(x["prob"], 1e-12) for x in c_top}
        c_tail_mass = max(1e-7, 1.0 - sum(x["prob"] for x in c_top))
        # Floor for tokens missing from candidate top-64: min(c_last_prob, tail_mass/100)
        c_floor = min(c_top[-1]["prob"] if c_top else 1e-6, c_tail_mass / 100.0)
        c_floor = max(c_floor, 1e-9)

        kl = 0.0
        p_sum = 0.0
        for item in r_top:
            p = max(item["prob"], 0.0)
            if p <= 0.0:
                continue
            q = c_prob_map.get(item["id"], c_floor)
            kl += p * math.log(p / q)
            p_sum += p
        if p_sum > 0.0:
            kl = max(0.0, kl / p_sum)
        kls.append(kl)

        cat = r["cat"]
        by_cat.setdefault(cat, {"n": 0, "t1": 0, "t5": 0, "kls": []})
        by_cat[cat]["n"] += 1
        by_cat[cat]["t1"] += int(t1)
        by_cat[cat]["t5"] += int(t5)
        by_cat[cat]["kls"].append(kl)

        if not t1:
            mismatches.append((pid, r_top[0]["tok"], r_top[0]["prob"], c_top[0]["tok"], c_top[0]["prob"], kl))

    n = len(kls)
    mean_kl = sum(kls) / n
    med_kl = statistics.median(kls)
    p90_kl = sorted(kls)[int(0.9 * (n - 1))]
    print(f"=== ACCURACY COMPARE: {ref['label']} (REF) vs {cand['label']} (CAND) | N={n} ===")
    print(f"  Top-1 exact match : {top1_hits}/{n} ({100.0*top1_hits/n:.1f}%)")
    print(f"  Top-5 containment : {top5_hits}/{n} ({100.0*top5_hits/n:.1f}%)")
    print(f"  Top-10 containment: {top10_hits}/{n} ({100.0*top10_hits/n:.1f}%)")
    print(f"  KL(Ref || Cand)   : mean={mean_kl:.4f} nats | median={med_kl:.4f} | p90={p90_kl:.4f} | exp(mean_KL)={math.exp(mean_kl):.3f}x")
    print("  Per-category breakdown:")
    for cat, st in by_cat.items():
        ckl = sum(st["kls"]) / st["n"]
        print(f"    {cat:14s}: Top-1={st['t1']}/{st['n']} ({100.0*st['t1']/st['n']:5.1f}%) | Top-5={st['t5']}/{st['n']} | mean_KL={ckl:.4f}")
    if mismatches:
        print(f"  Top-1 mismatches ({len(mismatches)}):")
        for pid, rt, rp, ct, cp, kl in mismatches[:12]:
            print(f"    {pid:12s}: REF={rt!r}({rp:.2f}) vs CAND={ct!r}({cp:.2f}) | KL={kl:.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", type=str)
    ap.add_argument("--label", type=str)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path)
    args = ap.parse_args()
    if args.compare:
        compare(args.compare[0], args.compare[1])
    else:
        run_eval(args.url, args.label, args.out)
