#!/usr/bin/env python3
"""Kimi-K3.1-Pro (2.78T) KTR4 Automaton HARQ Speed Benchmark Runner on DGX Spark + Orchestra 100GbE RDMA.

責務 (Responsibility):
  - 隔離サーバスクリプト `/tmp/kimi_ktr4_live/kimi_ktr4_server.py` を使い、
    `kimi_v8_baseline` (`--ktr4-ecc` OFF) と `kimi_ktr4_ecc` (`--ktr4-ecc` ON) を
    同一プロンプト・同一 `temperature=0.0` で速度比較し、実測 `tok/s`・速度低下率・
    `verify_round_pct`・`flips_repaired`・`Swap`・生出力テキストを JSON へ保存する。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

kKimiLabDir = "/home/lynn/kimi-nozo-gb10-lab"
kKimiKtr4Server = "/tmp/kimi_ktr4_live/kimi_ktr4_server.py"
kPythonBin = "python3"
kStoreRoot = "/home/lynn/kimi-nozo-gb10-lab/v7-rdma-store"
kTokModel = "/media/lynn/storage/backups/recovery_20261213/03_orchestra_recovery/kimi-k31-pro-tok/tiktoken.model"
kDsparkDir = "/home/lynn/kimi-nozo-gb10-lab/kimi-k31-pro-dflash2-b16"
kWfsaPath = "/home/lynn/kimi-nozo-gb10-lab/kimi_v75_distilled_static.kwfsa"
kHotSnapshot = "/home/lynn/kimi-nozo-gb10-lab/gb10_hot_experts_snapshot.json"

PROMPTS = [
    ("ja_keigo", "取引先の部長に送る、見積書の金額誤りを丁寧にお詫びするビジネスメールを簡潔に書いてください。", 128),
    ("code_cuda", "In CUDA C++, what intrinsic performs a warp shuffle down across 32 lanes? Give a brief explanation and 3-line code snippet.", 128),
    ("code_py", "Write a clean Python function longest_unique_substring(s: str) -> int using a sliding window with brief comments.", 128),
    ("math_logic", "Compute 7^2026 mod 100 step by step using Euler's theorem.", 128),
]


def read_mem_info() -> dict[str, int]:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])
    swap_used_kib = info.get("SwapTotal", 0) - info.get("SwapFree", 0)
    return {
        "mem_total_mib": info.get("MemTotal", 0) // 1024,
        "mem_avail_mib": info.get("MemAvailable", 0) // 1024,
        "swap_used_kib": swap_used_kib,
    }


def wait_ready(proc: subprocess.Popen, port: int, timeout_s: float = 600.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"Kimi server exited prematurely with rc={rc}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Kimi server on port {port} timed out after {timeout_s}s")


def run_chat(port: int, content: str, max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "model": "kimi-3.1-pro-nozo",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    msg = res["choices"][0]["message"]["content"]
    usage = res.get("usage", {})
    metrics = res.get("nozo_metrics") or res.get("metrics") or {}
    return {
        "content": msg,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "wall_s": round(wall_s, 3),
        "metrics": metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["kimi_v8_base", "kimi_ktr4_k16", "kimi_ktr4_k16_fine"])
    ap.add_argument("--port", type=int, default=18455)
    ap.add_argument("--rdma-host", default="192.168.100.11")
    ap.add_argument("--rdma-port", type=int, default=19890)
    ap.add_argument("--prewarm-per-layer", type=int, default=48)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ktr4_work/kimi_results"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_ktr4 = args.arm.startswith("kimi_ktr4_")
    fine_m = 256 if args.arm == "kimi_ktr4_k16_fine" else 0

    env = os.environ.copy()
    env["PYTHONPATH"] = f"/tmp/kimi_ktr4_live:{kKimiLabDir}:{env.get('PYTHONPATH', '')}"
    env["OMP_NUM_THREADS"] = "16"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        kPythonBin, "-u", kKimiKtr4Server,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--store-root", kStoreRoot,
        "--tok-model", kTokModel,
        "--dspark-dir", kDsparkDir,
        "--fast-lib", f"{kKimiLabDir}/libkimi_v7_fast_engine_v3.so",
        "--moe-lib", f"{kKimiLabDir}/libkimi_v7_moe_rdma_v3.so",
        "--single-gpu-c-loop",
        "--tp8-c-loop-lib", f"{kKimiLabDir}/libkimi_v7_tp8_loop.so",
        "--spine-gpu-idx", "0",
        "--spine-gpu-indices", "0",
        "--moe-gpu-idx", "0",
        "--moe-gpu-indices", "0",
        "--moe-gpu-weights", "1",
        "--dspark-gpu-idx", "0",
        "--spine-quant-profile", "balanced",
        "--gb10-l2-pin-mib", "16",
        "--resident-spine",
        "--resident-int8",
        "--overlap-shared-moe",
        "--spine-min-free-mib", "6144",
        "--moe-min-free-mib", "6144",
        "--moe-lru-sq2-slots", "-1",
        "--moe-lru-fine-neurons", "0" if fine_m == 0 else "262144",
        "--nozo-layer-m-schedule", "all:0",
        "--nozo-active-experts", "8",
        "--nozo-cache-bias", "0.20",
        "--nozo-max-cold-experts", "0",
        "--nozo-cold-anchor-only",
        "--nozo-cold-score-margin", "0.65",
        "--prefill-cold-cap",
        "--prefill-max-cold-experts", "20",
        "--topic-decay-shift", "0",
        "--repetition-penalty", "1.0",
        "--adaptive-tree",
        "--tree-budget", "16",
        "--spec-branch-pool-cap", "0",
        "--dspark-sparse-markov-topk", "256",
        "--state-adaptive-routing",
        "--prose-spec-branch-pool-cap", "16",
        "--prose-active-experts", "8",
        "--code-active-experts", "12",
        "--code-cache-bias", "0.05",
        "--code-max-cold-experts", "2",
        "--automaton-drafter",
        "--automaton-logit-guard",
        "--automaton-hippocampus",
        "--automaton-lib", f"{kKimiLabDir}/libkimi_v7_automaton_drafter.so",
        "--automaton-wfsa-path", kWfsaPath,
        "--crossword-margin", "2.0",
        "--crossword-min-prob-ratio", "0.12",
        "--crossword-code-margin", "0.0",
        "--crossword-protect-first-n-gen", "2",
        "--prefix-cache",
        "--hot-experts-snapshot", kHotSnapshot,
        "--prewarm-max-experts-per-layer", str(args.prewarm_per_layer),
        "--moe-rdma-host", args.rdma_host,
        "--moe-rdma-port", str(args.rdma_port),
        "--moe-rdma-dev", "rocep1s0f1",
        "--moe-rdma-gid", "3",
        "--moe-rdma-staging-mib", "256",
    ]
    if use_ktr4:
        cmd.extend([
            "--ktr4-ecc",
            "--ktr4-margin-hard-prose", "0.35",
            "--ktr4-margin-hard-strict", "0.70",
            "--ktr4-margin-soft", "0.75",
            "--ktr4-exposure-thresh", "0.42",
            "--ktr4-verify-active-k", "16",
            "--ktr4-verify-fine-m", str(fine_m),
            "--ktr4-verify-max-cold", "4",
        ])

    log_path = args.out_dir / f"{args.arm}_server.log"
    log_fp = open(log_path, "w", encoding="utf-8")
    print(f"\n[RUN] Starting Kimi arm={args.arm} (rdma={args.rdma_host}:{args.rdma_port}, prewarm={args.prewarm_per_layer}/L)...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)

    try:
        boot_s = wait_ready(proc, args.port)
        mem_boot = read_mem_info()
        print(
            f"[READY] arm={args.arm} booted in {boot_s:.1f}s | avail={mem_boot['mem_avail_mib']} MiB | swap={mem_boot['swap_used_kib']} KiB",
            flush=True,
        )

        # Warmup tiny turn
        _ = run_chat(args.port, "Say OK.", 8)

        results = []
        tot_tok = 0
        tot_gen_s = 0.0
        tot_wall_s = 0.0
        for pid, prompt, max_tok in PROMPTS:
            r = run_chat(args.port, prompt, max_tok)
            m = r["metrics"]
            dt = float(m.get("elapsed_seconds", r["wall_s"]))
            pre_s = float(m.get("prefill_seconds", 0.0))
            gen_s = max(dt - pre_s, 1e-6)
            nt = r["completion_tokens"]
            tot_tok += nt
            tot_gen_s += gen_s
            tot_wall_s += dt
            results.append({"id": pid, **r})
            ktr4_st = m.get("ktr4_ecc", {})
            print(
                f"  [{pid:12s}] decode={nt/gen_s:5.2f} tok/s | e2e={nt/dt:5.2f} tok/s ({nt:3d} tok, tau={m.get('tau')}) | "
                f"ktr4_v={ktr4_st.get('rounds_verified',0)}/{ktr4_st.get('rounds_total',0)} "
                f"chg_r={ktr4_st.get('rounds_with_top1_change',0)} tok_disagree={ktr4_st.get('token_top1_disagreements',0)} | "
                f"{r['content'].replace(chr(10), ' ')[:80]!r}",
                flush=True,
            )

        mem_end = read_mem_info()
        agg_decode = tot_tok / max(tot_gen_s, 1e-6)
        agg_e2e = tot_tok / max(tot_wall_s, 1e-6)
        final_ktr4 = results[-1]["metrics"].get("ktr4_ecc", {}) if results else {}
        print(
            f"[SUMMARY {args.arm}] agg_decode={agg_decode:.2f} tok/s | agg_e2e={agg_e2e:.2f} tok/s ({tot_tok} tok) | "
            f"avail={mem_end['mem_avail_mib']} MiB | swap={mem_end['swap_used_kib']} KiB | ktr4={final_ktr4}",
            flush=True,
        )
        out_json = args.out_dir / f"bench_{args.arm}.json"
        out_json.write_text(
            json.dumps(
                {
                    "arm": args.arm,
                    "boot_s": round(boot_s, 2),
                    "mem_boot": mem_boot,
                    "mem_end": mem_end,
                    "agg_decode_tok_s": round(agg_decode, 3),
                    "agg_e2e_tok_s": round(agg_e2e, 3),
                    "total_tokens": tot_tok,
                    "final_ktr4": final_ktr4,
                    "results": results,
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
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_fp.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
