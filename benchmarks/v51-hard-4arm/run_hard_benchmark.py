#!/usr/bin/env python3
"""Universal 4-Arm Hard Benchmark Runner (GPQA Diamond 20 + AIME 2024 20).

責務 (Responsibility):
  - 同一の公式難問40問（GPQA-Diamond 20問 + AIME-2024 20問）に対し、
    4条件（①Qwen3-30B単独 ②厳密552B/748B全Expert AR ③R862近似純粋AR ④R862 Crossword）を
    同一プロンプト・同一決定論採点器（完全一致）で測定し、全回答・パッチ修正率・フォールバック率・
    実測速度・温度/Swap健全性を改ざん不可な JSON へ保存する。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ 定数（単位付き）
DEFAULT_TIMEOUT_SECONDS = 600
MAX_SAFE_GPU_TEMP_C = 75
COOLDOWN_SECONDS = 0.5


def build_prompt(item: dict[str, Any]) -> str:
    if item["suite"] == "GPQA-Diamond":
        return (
            "Solve the following PhD-level science multiple-choice question concisely. "
            "Show only the key reasoning steps briefly, and end your response with a single line:\n"
            "FINAL_ANSWER: <A, B, C, or D>\n\n"
            f"{item['question']}"
        )
    return (
        "Solve the following AIME mathematics competition problem concisely. "
        "The final answer is an integer from 0 to 999. "
        "Show only the key equations briefly, and end your response with a single line:\n"
        "FINAL_ANSWER: <integer>\n\n"
        f"{item['question']}"
    )


def strip_banner(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    if lines and lines[0].startswith("> **[KISN"):
        return lines[0], "\n".join(lines[1:]).strip()
    return "", text.strip()


def parse_kisn_banner(banner: str) -> dict[str, Any]:
    """Extract rounds, tokens, verify speed, E2E speed, valid%, patches from KISN V5 banner."""
    info: dict[str, Any] = {
        "has_banner": bool(banner),
        "rounds": None,
        "n_draft": None,
        "verify_s": None,
        "verify_total_tps": None,
        "e2e_tps": None,
        "valid_pct": None,
        "patched": False,
        "patch_detail": "",
        "fallback": False,
    }
    if not banner:
        return info
    m_pass = re.search(r"`(\d+)-pass\s+(\d+)\s+tok`", banner)
    if m_pass:
        info["rounds"] = int(m_pass.group(1))
        info["n_draft"] = int(m_pass.group(2))
    m_ver = re.search(
        r"`([0-9.]+)s`\s+(?:510B\s+)?verify(?::\s+\*\*`([0-9.]+)`\s+draft\s*/\s*`([0-9.]+)`\s+total tok/s\*\*|\s+`([0-9.]+)\s+tot/s`)",
        banner,
    )
    if m_ver:
        info["verify_s"] = float(m_ver.group(1))
        info["verify_total_tps"] = float(m_ver.group(3) or m_ver.group(4))
    m_e2e = re.search(r"\*\*E2E\s+`([0-9.]+)\s+tok/s`\*\*", banner)
    if m_e2e:
        info["e2e_tps"] = float(m_e2e.group(1))
    m_val = re.search(r"`([0-9.]+)%`\s+valid", banner)
    if m_val:
        info["valid_pct"] = float(m_val.group(1))
    m_patch = re.search(r"patched:\s*([^)]+)\)", banner)
    if m_patch:
        info["patched"] = True
        info["patch_detail"] = m_patch.group(1).strip()
    return info


def extract_answer(suite: str, body: str) -> str:
    if suite == "GPQA-Diamond":
        # Priority 1: explicit FINAL_ANSWER: X
        m = re.findall(r"FINAL_ANSWER\s*[:=]\s*[\*\(\[]*\s*([A-Da-d])\b", body)
        if m:
            return m[-1].upper()
        # Priority 2: \boxed{X}
        m = re.findall(r"\\boxed\{\s*([A-Da-d])\s*\}", body)
        if m:
            return m[-1].upper()
        # Priority 3: "Answer: X" or "Option X" near the end
        m = re.findall(r"(?:answer|choice|option)\s*(?:is|:)\s*[\*\(\[]*\s*([A-Da-d])\b", body, flags=re.I)
        if m:
            return m[-1].upper()
        # Priority 4: standalone letter on last non-empty line
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if lines:
            m_last = re.search(r"\b([A-Da-d])[\)\.]?$", lines[-1])
            if m_last:
                return m_last.group(1).upper()
        return ""

    # AIME-2024: exact integer 0..999
    m = re.findall(r"FINAL_ANSWER\s*[:=]\s*[\*\$]*\s*(-?\d+)", body)
    if m:
        return str(int(m[-1]))
    m = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", body)
    if m:
        return str(int(m[-1]))
    m = re.findall(r"(?:final\s+answer|answer\s+is)\s*[:=]?\s*[\*\$]*\s*(-?\d+)\b", body, flags=re.I)
    if m:
        return str(int(m[-1]))
    nums = re.findall(r"\b(\d{1,3})\b", body[-120:])
    if nums:
        return str(int(nums[-1]))
    return ""


def check_local_telemetry() -> dict[str, Any] | None:
    """When running on GB10 directly, verify GPU temp < 75C and Swap == 0 B."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    mem: dict[str, int] = {}
    for ln in meminfo.read_text().splitlines():
        k, v = ln.split(":", 1)
        if k in ("MemAvailable", "SwapTotal", "SwapFree"):
            mem[k] = int(v.strip().split()[0])
    swap_kib = mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)
    temp_c = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        temp_c = int(float(out.splitlines()[0]))
    except Exception:  # noqa: BLE001
        pass
    if temp_c is not None and temp_c >= MAX_SAFE_GPU_TEMP_C:
        raise RuntimeError(f"Thermal safety stop: GPU {temp_c}C >= {MAX_SAFE_GPU_TEMP_C}C")
    if swap_kib != 0:
        raise RuntimeError(f"Swap safety stop: swap_used_kib={swap_kib}")
    return {
        "mem_avail_gib": round(mem.get("MemAvailable", 0) / 1024 / 1024, 2),
        "swap_kib": swap_kib,
        "temp_c": temp_c,
    }


def query_endpoint(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_mode: str,
    timeout_s: int,
    disable_thinking: bool = False,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if api_mode == "completion":
        # Raw DS41 /no_think prompt directly to llama-server /completion (pure AR)
        raw_prompt = f"<｜User｜>{prompt}<｜Assistant｜></think>\n"
        payload = {
            "prompt": raw_prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False,
            "stream": False,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_s = time.monotonic() - t0
        content = data.get("content") or ""
        timings = data.get("timings") or {}
        pred_n = int(timings.get("predicted_n") or data.get("tokens_predicted") or 0)
        pred_tps = float(timings.get("predicted_per_second") or 0.0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        return {
            "raw": content,
            "wall_s": round(wall_s, 3),
            "pred_n": pred_n,
            "pred_tps": round(pred_tps, 2),
            "prompt_ms": round(prompt_ms, 1),
        }

    # OpenAI /v1/chat/completions
    sys_msg = (
        "Give a clear, accurate answer. End with FINAL_ANSWER: <answer>."
        if enable_thinking
        else "Give a clear, accurate, concise answer. End with FINAL_ANSWER: <answer>. /no_think"
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": sys_msg,
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if enable_thinking:
        payload["chat_template_kwargs"] = {"thinking": True, "enable_thinking": True}
    elif disable_thinking:
        payload["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    finish_reason = str(data["choices"][0].get("finish_reason") or "stop")
    raw_content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    thinking_closed = True
    if enable_thinking:
        if "</think>" in raw_content:
            r_inline, c_inline = raw_content.split("</think>", 1)
            reasoning_content = r_inline.replace("<think>", "").strip()
            raw_content = c_inline.strip()
            thinking_closed = True
        elif raw_content.lstrip().startswith("<think>") and "</think>" not in raw_content:
            reasoning_content = raw_content.replace("<think>", "").strip()
            raw_content = ""
            thinking_closed = False
        elif not raw_content and reasoning_content:
            thinking_closed = False
    content = raw_content if enable_thinking else (raw_content or reasoning_content)
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    pred_n = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    decode_tps = float(timings.get("decode_per_second") or timings.get("predicted_per_second") or 0.0)
    e2e_tps = pred_n / max(0.05, wall_s)
    return {
        "raw": content,
        "reasoning": reasoning_content,
        "thinking_closed": thinking_closed,
        "finish_reason": finish_reason,
        "wall_s": round(wall_s, 3),
        "pred_n": pred_n,
        "pred_tps": round(e2e_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "kisn_v53": data.get("kisn_v53") or data.get("kisn_v52") or data.get("kisn_v51") or data.get("kisn_v6"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="Arm label (e.g., arm1_qwen30b, arm4_r862_crossword)")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--api-mode", choices=("chat", "completion"), default="chat")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-per-suite", type=int, default=20)
    ap.add_argument("--max-tokens-override", type=int, default=0)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--expect-kisn-banner", action="store_true")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    args = ap.parse_args()

    all_items = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for it in all_items:
        by_suite.setdefault(it["suite"], []).append(it)
    items: list[dict[str, Any]] = []
    for suite_name, s_items in by_suite.items():
        items.extend(s_items[: args.limit_per_suite])

    print(f"=== Running {args.arm} ({len(items)} items) -> {args.url} [{args.api_mode}] ===", flush=True)
    results: list[dict[str, Any]] = []
    max_temp = 0

    for idx, it in enumerate(items, 1):
        prompt = build_prompt(it)
        max_tok = args.max_tokens_override if args.max_tokens_override > 0 else int(it["max_tokens"])
        try:
            resp = query_endpoint(
                args.url,
                args.model,
                prompt,
                max_tok,
                args.api_mode,
                args.timeout,
                disable_thinking=args.disable_thinking,
                enable_thinking=args.enable_thinking,
            )
            err = None
        except Exception as exc:  # noqa: BLE001
            resp = {"raw": "", "wall_s": 0.0, "pred_n": 0, "pred_tps": 0.0, "prompt_ms": 0.0}
            err = str(exc)

        banner, body = strip_banner(resp["raw"])
        binfo = parse_kisn_banner(banner)
        if args.expect_kisn_banner and not binfo["has_banner"]:
            binfo["fallback"] = True

        extracted = extract_answer(it["suite"], body)
        gold = str(it["answer"]).strip().upper() if it["suite"] == "GPQA-Diamond" else str(int(it["answer"]))
        correct = (extracted == gold) and (err is None)

        tel = check_local_telemetry()
        if tel and tel.get("temp_c"):
            max_temp = max(max_temp, int(tel["temp_c"]))

        rec = {
            "id": it["id"],
            "suite": it["suite"],
            "gold": gold,
            "extracted": extracted,
            "correct": correct,
            "wall_s": resp["wall_s"],
            "pred_n": binfo["n_draft"] if binfo["n_draft"] is not None else resp["pred_n"],
            "pred_tps": resp["pred_tps"],
            "decode_tps": resp.get("decode_tps", 0.0),
            "finish_reason": resp.get("finish_reason", "stop"),
            "thinking_closed": resp.get("thinking_closed", True),
            "prompt_ms": resp["prompt_ms"],
            "banner": binfo,
            "kisn_v53": resp.get("kisn_v53"),
            "error": err,
            "telemetry": tel,
            "raw_reply": resp["raw"],
            "reasoning_content": resp.get("reasoning", ""),
        }
        results.append(rec)
        out_path_ckpt = Path(args.out)
        out_path_ckpt.parent.mkdir(parents=True, exist_ok=True)
        out_path_ckpt.write_text(
            json.dumps({"partial": True, "completed": len(results), "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        flag = "PASS" if correct else "FAIL"
        extra = ""
        vm = resp.get("kisn_v53")
        if vm and vm.get("branch"):
            kv_s = " KV=1" if vm.get("kv_reused") else (" KV=0" if vm.get("kv_reused") is False else "")
            kp_s = f" keep={vm.get('kept_prefix_toks')}t" if vm.get("kept_prefix_toks") else ""
            ea_s = " EARLY-ABORT" if vm.get("early_aborted") else ""
            extra = (
                f" | {vm.get('branch')}{kp_s}{kv_s}{ea_s} ({vm.get('reason')}) "
                f"pre={vm.get('prompt_prefill_s', 0)}s ver={vm.get('verify_s')}s "
                f"ar={vm.get('ar_n_gen')}t@{vm.get('ar_decode_tps', vm.get('ar_tps'))}t/s "
                f"e2e={rec['pred_tps']}t/s fin={rec['finish_reason']}"
            )
            if vm.get("branch") == "FALLBACK_UNVERIFIED":
                binfo["fallback"] = True
        elif vm and str(vm.get("mode", "")).startswith("PURE_AR_ARM6"):
            tc_s = "" if not args.enable_thinking else f" think_closed={rec['thinking_closed']}"
            extra = (
                f" | {vm.get('mode')} pre={vm.get('prefill_s')}s "
                f"ar={vm.get('final_toks')}t@{vm.get('ar_decode_tps', vm.get('ar_tps'))}t/s "
                f"e2e={rec['pred_tps']}t/s fin={rec['finish_reason']}{tc_s}"
            )
        elif binfo["has_banner"]:
            extra = f" | {binfo['rounds']}-pass ver={binfo['verify_s']}s({binfo['verify_total_tps']}tot/s) e2e={binfo['e2e_tps']}tok/s"
            if binfo["patched"]:
                extra += f" PATCH[{binfo['patch_detail']}]"
        elif binfo["fallback"]:
            extra = " | FALLBACK!"
        else:
            extra = f" | {rec['pred_n']}tok {rec['pred_tps']}tok/s"
        t_str = f" | {tel['temp_c']}C" if (tel and tel.get("temp_c")) else ""
        print(
            f"[{idx:02d}/{len(items):02d}] {it['id']:<9} {flag} (got={extracted or '-':<4} gold={gold:<4}) "
            f"wall={resp['wall_s']:5.1f}s{extra}{t_str}",
            flush=True,
        )
        time.sleep(COOLDOWN_SECONDS)

    # Summary by suite
    summary: dict[str, Any] = {"arm": args.arm, "total": len(results), "max_temp_c": max_temp}
    for suite_name in ("GPQA-Diamond", "AIME-2024"):
        sub = [r for r in results if r["suite"] == suite_name]
        if sub:
            summary[suite_name] = {
                "correct": sum(1 for r in sub if r["correct"]),
                "total": len(sub),
                "acc_pct": round(100.0 * sum(1 for r in sub if r["correct"]) / len(sub), 1),
                "avg_wall_s": round(sum(r["wall_s"] for r in sub) / len(sub), 2),
            }
    total_out_toks = sum(int(r["pred_n"] or 0) for r in results)
    total_wall_s = sum(float(r["wall_s"] or 0.0) for r in results)
    summary["overall_correct"] = sum(1 for r in results if r["correct"])
    summary["overall_acc_pct"] = round(100.0 * summary["overall_correct"] / max(1, len(results)), 1)
    summary["total_output_tokens"] = total_out_toks
    summary["total_wall_s"] = round(total_wall_s, 2)
    summary["avg_wall_s"] = round(total_wall_s / max(1, len(results)), 2)
    summary["true_e2e_tps"] = round(total_out_toks / max(0.05, total_wall_s), 2)
    summary["avg_e2e_tps"] = round(sum(r["pred_tps"] for r in results) / max(1, len(results)), 2)
    dec_vals = [float(r.get("decode_tps") or 0.0) for r in results if (r.get("decode_tps") or 0.0) > 0]
    summary["avg_decode_only_tps"] = round(sum(dec_vals) / len(dec_vals), 2) if dec_vals else 0.0
    summary["wall_s_per_correct"] = (
        round(total_wall_s / summary["overall_correct"], 2) if summary["overall_correct"] > 0 else None
    )
    summary["length_truncated_count"] = sum(1 for r in results if r.get("finish_reason") == "length")
    summary["patched_count"] = sum(1 for r in results if r["banner"]["patched"])
    summary["fallback_count"] = sum(1 for r in results if r["banner"]["fallback"])
    branches: dict[str, int] = {}
    kv_reused_cnt = 0
    kv_total_ar = 0
    kept_pref_toks_total = 0
    early_aborted_cnt = 0
    for r in results:
        vm = r.get("kisn_v53")
        if vm and vm.get("branch"):
            bname = str(vm["branch"])
            branches[bname] = branches.get(bname, 0) + 1
            if vm.get("kv_reused") is not None:
                kv_total_ar += 1
                if vm.get("kv_reused"):
                    kv_reused_cnt += 1
            kept_pref_toks_total += int(vm.get("kept_prefix_toks") or 0)
            if vm.get("early_aborted"):
                early_aborted_cnt += 1
    if branches:
        summary["branch_counts"] = branches
        summary["kv_reused_count"] = kv_reused_cnt
        summary["kv_ar_total"] = kv_total_ar
        summary["kept_prefix_toks_total"] = kept_pref_toks_total
        summary["early_aborted_count"] = early_aborted_cnt
    ver_list = [r["banner"]["verify_total_tps"] for r in results if r["banner"]["verify_total_tps"]]
    if ver_list:
        summary["avg_verify_total_tps"] = round(sum(ver_list) / len(ver_list), 2)
        summary["peak_verify_total_tps"] = round(max(ver_list), 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
