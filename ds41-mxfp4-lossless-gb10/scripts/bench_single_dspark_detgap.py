#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
DS41-1214 (552B) Standalone 1x DGX Spark (128 GiB UMA, 100% Real Local Gen4 NVMe, Swap = 0 B)
Compact Q2_K DSpark (4.79 GiB) + Pure Official MXFP4 Exact LRU Trade-off & Spec-Admit Benchmark.

Responsibility:
  - Measure single-user 100% unmodified 4-bit MXFP4 lossless throughput when trading a small
    fraction of on-memory Target cache (96 GiB -> 91.5 GiB) for a compact Q2_K DSpark drafter
    (4.79 GiB vs 7.43 GiB original) plus the `LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC=16` fix.
  - Record complete unedited outputs, raw token IDs, elapsed wall/TTFT/decode times,
    acceptance rates, exact cache hit rates, and RAM/Swap telemetry for every arm.

Out of Scope:
  - Retraining/distilling DSpark weights (separate script if zero-shot B=16 shows decay).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

kServerBin = Path("/home/lynn/q397-deepseek41-official-r821/build-r869-h64vq/bin/llama-server")
kSpecOptLibDir = Path("/tmp/ds41_v66_spec_opt")
kModelGguf = Path(
    "/media/lynn/storage/ds41_1214_official/gguf-r843-q4k-mix/"
    "DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf"
)
kPackDir = Path("/home/lynn/ds41_1214_exact_pack")
kH64Stub = Path("/home/lynn/ds41_1214_meta_h64_stub")
kDsparkOrigGguf = Path(
    "/media/lynn/storage/ds41_1214_official/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
)
kDsparkQ2kGguf = Path("/tmp/dspark-1214-exps-q2k.gguf")
kDsparkQ2kB16Gguf = Path("/tmp/dspark-1214-exps-q2k-b16.gguf")
kOutJson = Path("/tmp/ds41_gb10_compact_dspark_tradeoff.json")

kMaxTokens = 128
kWarmupTokens = 16
kBasePort = 18940

kPrompts: list[tuple[str, str]] = [
    (
        "ja_history",
        "<|im_start|>user\n日本の戦国時代における関ヶ原の戦いの年号と主要な勝敗を2文で正確に答えてください。<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "math_gsm8k",
        "<|im_start|>user\nA store sells notebooks for $3 each and pens for $2 each. "
        "If Maya buys 7 notebooks and 9 pens and pays with a $50 bill, how much change does she receive? "
        "Show your steps and final answer clearly.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "code_py",
        "<|im_start|>user\nWrite a concise Python function `is_prime(n: int) -> bool` "
        "that handles n <= 1 and checks divisors up to sqrt(n). Return only the code.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "ja_med",
        "<|im_start|>user\n高血圧の初診患者で確認すべき問診項目を3つ、簡潔に箇条書きで挙げてください。<|im_end|>\n<|im_start|>assistant\n",
    ),
]


def read_mem_swap() -> tuple[float, int]:
    """Return (MemAvailable_GiB, SwapUsed_KiB) from /proc/meminfo."""
    avail_kib = 0
    swap_total = 0
    swap_free = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            avail_kib = int(line.split()[1])
        elif line.startswith("SwapTotal:"):
            swap_total = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            swap_free = int(line.split()[1])
    return avail_kib / 1048576.0, max(0, swap_total - swap_free)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 300.0) -> dict[str, Any]:
    """Perform a simple JSON GET/POST request."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server_ready(port: int, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> None:
    """Wait until llama-server /health returns 200 OK."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            res = http_json(f"http://127.0.0.1:{port}/health", timeout_s=2.0)
            if res.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server failed to become healthy within {timeout_s}s")


def run_arm(
    arm_name: str,
    cache_gb: float,
    dspark_gguf: Path | None,
    n_max: int,
    p_min: float,
    spec_admit_max_tc: int,
    port: int,
) -> dict[str, Any]:
    """Launch llama-server for one arm, warm up, and evaluate all 4 prompts."""
    avail_gib, swap_kib = read_mem_swap()
    print(
        f"\n=== ARM {arm_name}: cache={cache_gb:.1f}G dspark={dspark_gguf.name if dspark_gguf else 'NONE'} "
        f"K={n_max} p_min={p_min:.2f} spec_admit={spec_admit_max_tc} "
        f"(Avail={avail_gib:.2f}G Swap={swap_kib}KiB) ===",
        flush=True,
    )

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{kSpecOptLibDir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["LLAMA_UNIT_GPU"] = "1"
    env["LLAMA_UNIT_GPU_PREFILL"] = "1"
    env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
    env["LLAMA_ENGRAM_DIRECT"] = "1"
    env["LLAMA_ENGRAM_CACHE_MB"] = "256"
    env["LLAMA_UNIT_GPU_PACK"] = str(kPackDir)
    env["LLAMA_UNIT_GPU_H64_VQ_DIR"] = str(kH64Stub)
    env["LLAMA_UNIT_GPU_H64_RAM_GB"] = "0.1"
    env["LLAMA_UNIT_GPU_H64_BG_WARMUP"] = "0"
    env["LLAMA_UNIT_GPU_RESIDUAL_M"] = "-1"
    env["LLAMA_UNIT_GPU_EXACT_CACHE_GB"] = f"{cache_gb:.1f}"
    env["LLAMA_UNIT_GPU_TC_EXACT"] = "1"
    env["LLAMA_UNIT_GPU_TC_MIN_PAIRS"] = "1"
    env["LLAMA_UNIT_GPU_SPEC_ADMIT_MAX_TC"] = str(spec_admit_max_tc)
    env["LLAMA_UNIT_GPU_PREFILL_BYPASS_ADMIT"] = "0"
    env["LLAMA_UNIT_GPU_PREFILL_PROF"] = "1"
    env["LLAMA_KISN_EXACT_T1_MATCH"] = "0"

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
        "-ub", "512",
        "-fa", "on",
        "-t", "4",
        "-tb", "8",
        "--parallel", "1",
        "--no-jinja",
        "--chat-template", "chatml",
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
            "--spec-draft-n-min", "1",
            "--spec-draft-p-min", f"{p_min:.3f}",
        ])

    log_path = Path(f"/tmp/ds41_compact_dspark_{arm_name}.log")
    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, text=True)
        try:
            wait_server_ready(port, proc)
            # Short warmup to initialize CUDA graphs and page tables
            http_json(
                f"http://127.0.0.1:{port}/completion",
                {
                    "prompt": "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
                    "n_predict": kWarmupTokens,
                    "temperature": 0.0,
                    "cache_prompt": False,
                    "return_tokens": True,
                },
            )

            items: list[dict[str, Any]] = []
            tot_tok = 0
            tot_dec_s = 0.0
            tot_wall_s = 0.0
            tot_drafted = 0
            tot_accepted = 0
            min_avail_gib = 999.0
            max_swap_kib = 0

            for name, prompt in kPrompts:
                t0 = time.monotonic()
                res = http_json(
                    f"http://127.0.0.1:{port}/completion",
                    {
                        "prompt": prompt,
                        "n_predict": kMaxTokens,
                        "temperature": 0.0,
                        "cache_prompt": False,
                        "return_tokens": True,
                    },
                )
                wall_s = time.monotonic() - t0
                av, sw = read_mem_swap()
                min_avail_gib = min(min_avail_gib, av)
                max_swap_kib = max(max_swap_kib, sw)

                tim = res.get("timings", {})
                n_pred = int(tim.get("predicted_n", 0))
                ttft_s = float(tim.get("prompt_ms", 0.0)) * 1e-3
                dec_s = float(tim.get("predicted_ms", 0.0)) * 1e-3
                draft_n = int(tim.get("draft_n", 0))
                draft_acc = int(tim.get("draft_n_accepted", 0))
                dec_tps = n_pred / dec_s if dec_s > 0 else 0.0
                e2e_tps = n_pred / wall_s if wall_s > 0 else 0.0
                acc_pct = (100.0 * draft_acc / draft_n) if draft_n > 0 else 0.0

                tot_tok += n_pred
                tot_dec_s += dec_s
                tot_wall_s += wall_s
                tot_drafted += draft_n
                tot_accepted += draft_acc

                print(
                    f"  [{name:10s}] tok={n_pred:3d} ttft={ttft_s:5.2f}s dec={dec_s:5.2f}s "
                    f"dec_tps={dec_tps:5.2f} e2e_tps={e2e_tps:5.2f} "
                    f"draft={draft_acc:3d}/{draft_n:3d} ({acc_pct:5.1f}%) Avail={av:.1f}G Swap={sw}",
                    flush=True,
                )
                items.append({
                    "name": name,
                    "n_pred": n_pred,
                    "ttft_s": ttft_s,
                    "dec_s": dec_s,
                    "wall_s": wall_s,
                    "dec_tps": dec_tps,
                    "e2e_tps": e2e_tps,
                    "draft_n": draft_n,
                    "draft_n_accepted": draft_acc,
                    "accept_pct": acc_pct,
                    "tokens": res.get("tokens", []),
                    "content": res.get("content", ""),
                })

            agg_dec_tps = tot_tok / tot_dec_s if tot_dec_s > 0 else 0.0
            agg_e2e_tps = tot_tok / tot_wall_s if tot_wall_s > 0 else 0.0
            agg_acc_pct = (100.0 * tot_accepted / tot_drafted) if tot_drafted > 0 else 0.0
            print(
                f"  ==> ARM {arm_name} AGG: dec={agg_dec_tps:.2f} tok/s | e2e={agg_e2e_tps:.2f} tok/s | "
                f"acc={agg_acc_pct:.1f}% ({tot_accepted}/{tot_drafted}) | min_avail={min_avail_gib:.2f}G swap={max_swap_kib}",
                flush=True,
            )
            return {
                "arm": arm_name,
                "cache_gb": cache_gb,
                "dspark_gguf": str(dspark_gguf) if dspark_gguf else None,
                "n_max": n_max,
                "p_min": p_min,
                "spec_admit_max_tc": spec_admit_max_tc,
                "tot_tok": tot_tok,
                "agg_dec_tps": agg_dec_tps,
                "agg_e2e_tps": agg_e2e_tps,
                "tot_drafted": tot_drafted,
                "tot_accepted": tot_accepted,
                "agg_accept_pct": agg_acc_pct,
                "min_avail_gib": min_avail_gib,
                "max_swap_kib": max_swap_kib,
                "items": items,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.0)


def main() -> None:
    arms_spec = [
        ("ar_t1_96g",                   96.0, None,              0,  0.00, 16),
        ("dspark_orig_88g_admit_k5",    88.0, kDsparkOrigGguf,   5,  0.00, 16),
        ("dspark_q2k_91g_admit_k5",     91.5, kDsparkQ2kGguf,    5,  0.00, 16),
        ("dspark_q2k_91g_pmin045_k5",   91.5, kDsparkQ2kGguf,    5,  0.45, 16),
        ("dspark_q2k_91g_b16_pmin035",  91.5, kDsparkQ2kB16Gguf, 15, 0.35, 16),
    ]
    results: list[dict[str, Any]] = []
    for idx, (name, cache_gb, dg, n_max, p_min, sa) in enumerate(arms_spec):
        res = run_arm(name, cache_gb, dg, n_max, p_min, sa, kBasePort + idx)
        results.append(res)
        kOutJson.write_text(json.dumps({"arms": results}, ensure_ascii=False, indent=2))
    print(f"\nALL ARMS DONE -> {kOutJson}", flush=True)


if __name__ == "__main__":
    main()
