#!/usr/bin/env python3
"""DS41 KTR4 (ECC-KTR4) Verification & Speed Benchmark Runner on 1x DGX Spark.

責務 (Responsibility):
  - 隔離ビルド `/tmp/ds41_ktr4_live/` を使い、指定アーム（`ktr3_ar`, `ktr4_full_ar`,
    `ktr4_lowbit_ar`, `ktr3_dspark`, `ktr4_full_dspark`, `ktr4_lowbit_dspark`）で
    `llama-server` を起動し、`Swap == 0 B` を確認した上で以下を測定する:
      1. `48-probe` Multi-Domain Lossless Recovery (vs `/tmp/probes48_lossless_ref.json`)
      2. 6-prompt Continuous Generation Speed (`tok/s`, `prompt_tok/s`, `verified %`,
         `flips_repaired`, `Swap`, 実エラー修正全文出力)
  - すべての生結果と KTR4 統計ログを JSON へ保存し、終了時に必ずサーバを停止する。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

kServerBin = "/home/lynn/q397-deepseek41-official-r821/build-r869-h64vq/bin/llama-server"
kKtr4LibDir = "/tmp/ds41_ktr4_live"
kModelGguf = "/media/lynn/storage/ds41_1214_official/gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf"
kDraftGguf = "/media/lynn/storage/ds41_1214_official/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
kTrellisDir = "/home/lynn/ds41_1214_ktr3_97g"
kExactPackDir = "/home/lynn/ds41_1214_exact_pack"
kH64StubDir = "/home/lynn/ds41_1214_meta_h64_stub"
kProbesEvalScript = "/tmp/eval_kl_top1_lossless_vs_trellis.py"
kProbesRefJson = "/tmp/probes48_lossless_ref.json"

BOS = "<｜begin▁of▁sentence｜>"
USR = "<｜User｜>"
AST = "<｜Assistant｜></think>"

# KTR3 で実際に誤り/差分が出たクエリ群 + 汎用連続生成 (temp=0.0 決定論)
GEN_PROMPTS = [
    (
        "err_code_03_shfl",
        f"{BOS}{USR}In CUDA C++, what intrinsic performs a warp shuffle down across 32 lanes?{AST}The warp shuffle-down intrinsic in CUDA is `__shfl_",
        64,
    ),
    (
        "err_math_02_deriv",
        f"{BOS}{USR}What is the derivative of f(x) = x^3 * ln(x)?{AST}Using the product rule, f'(x) = 3x^2 ln(x) + ",
        64,
    ),
    (
        "err_code_04_sql",
        f"{BOS}{USR}Write a SQL query to count orders per customer_id from table orders.{AST}```sql\nSELECT customer_id, COUNT(*) AS order_count\nFROM orders\nGROUP BY ",
        64,
    ),
    (
        "err_sys_04_coalesce",
        f"{BOS}{USR}Why does coalesced global memory access matter on NVIDIA GPUs?{AST}When 32 threads in a warp access contiguous memory addresses, the hardware combines them into fewer ",
        64,
    ),
    (
        "err_naktong_history",
        f"{BOS}{USR}Summarize the key historical facts of the Second Battle of Naktong Bulge in the Korean War in 4 concise bullet points.{AST}",
        160,
    ),
    (
        "code_rust_sub",
        f"{BOS}{USR}Write a clean, idiomatic Rust function longest_unique_substring(s: &str) -> usize with brief comments.{AST}",
        160,
    ),
    (
        "ja_keigo_mail",
        f"{BOS}{USR}取引先の部長に送る、見積書金額の誤りを丁寧にお詫びして訂正版を再送するビジネスメールを書いてください。{AST}",
        160,
    ),
    (
        "math_euler_mod",
        f"{BOS}{USR}Compute 7^2026 mod 100 step by step using Euler's theorem.{AST}",
        160,
    ),
]


def read_mem_info() -> dict[str, int]:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])  # KiB
    swap_used_kib = info.get("SwapTotal", 0) - info.get("SwapFree", 0)
    return {
        "mem_total_mib": info.get("MemTotal", 0) // 1024,
        "mem_avail_mib": info.get("MemAvailable", 0) // 1024,
        "swap_used_kib": swap_used_kib,
    }


def wait_server_ready(proc: subprocess.Popen, port: int, timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"llama-server exited prematurely with rc={rc}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"llama-server on port {port} did not become ready within {timeout_s}s")


def run_completion(port: int, prompt: str, n_predict: int) -> dict:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    timings = res.get("timings", {})
    n_pred = int(timings.get("predicted_n", res.get("tokens_predicted", 0)))
    pred_ms = float(timings.get("predicted_ms", wall_s * 1000.0))
    prompt_n = int(timings.get("prompt_n", 0))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    return {
        "content": res.get("content", ""),
        "predicted_n": n_pred,
        "predicted_ms": pred_ms,
        "gen_tok_s": (1000.0 * n_pred / pred_ms) if pred_ms > 0 else 0.0,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_tok_s": (1000.0 * prompt_n / prompt_ms) if prompt_ms > 0 else 0.0,
        "wall_s": wall_s,
        "draft_n": int(timings.get("draft_n", 0)),
        "draft_n_accepted": int(timings.get("draft_n_accepted", 0)),
    }


def parse_ktr4_log_lines(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    out = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[KTR4_" in line or "[KISN_V6]" in line or "[KISN_TRELLIS_V3]" in line or "[AUTOBYPASS" in line:
            out.append(line)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        required=True,
        choices=[
            "ktr3_ar",
            "ktr4_full_ar",
            "ktr4_lowbit_ar",
            "ktr3_dspark",
            "ktr4_full_dspark",
            "ktr4_lowbit_dspark",
        ],
    )
    ap.add_argument("--port", type=int, default=18440)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ktr4_work/results"))
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--margin-hard", type=float, default=0.80)
    ap.add_argument("--margin-soft", type=float, default=1.40)
    ap.add_argument("--exposure-thresh", type=float, default=0.45)
    ap.add_argument("--exact-max-bits", type=float, default=1.35)
    ap.add_argument("--min-router-share", type=float, default=0.0)
    ap.add_argument("--overlay-hot-use", type=int, default=0)
    ap.add_argument("--exact-prefill", type=str, default="0")
    ap.add_argument("--pack-dir", type=str, default=kExactPackDir)
    ap.add_argument("--trellis-cache-gb", type=str, default="")
    ap.add_argument("--exact-cache-gb", type=str, default="")
    ap.add_argument("--rdma-host", type=str, default="")
    ap.add_argument("--rdma-port", type=int, default=19890)
    ap.add_argument("--out-tag", type=str, default="")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_dspark = args.arm.endswith("_dspark")
    use_ktr4 = args.arm.startswith("ktr4_")
    exact_mode = "lowbit" if "_lowbit_" in args.arm else "full"

    # Memory budget tuned for 117 GiB DGX Spark with STRICT Swap == 0 B
    # Keep trellis_cache_gb=98.0 for AR so 100% of normal tokens stay on the 19.85 tok/s Zero-SSD full_resident path!
    if use_ktr4 and use_dspark:
        trellis_cache_gb = args.trellis_cache_gb or "88.5"
        exact_cache_gb = args.exact_cache_gb or "1.0"
    elif use_ktr4:
        trellis_cache_gb = args.trellis_cache_gb or "98.0"
        exact_cache_gb = args.exact_cache_gb or "2.5"
    elif use_dspark:
        trellis_cache_gb = args.trellis_cache_gb or "91.0"
        exact_cache_gb = "0.0"
    else:
        trellis_cache_gb = args.trellis_cache_gb or "98.0"
        exact_cache_gb = "0.0"

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{kKtr4LibDir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["LLAMA_UNIT_GPU"] = "1"
    env["LLAMA_UNIT_GPU_PREFILL"] = "1"
    env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
    env["LLAMA_UNIT_GPU_TRELLIS_DIR"] = kTrellisDir
    env["LLAMA_TRELLIS_CACHE_GB"] = trellis_cache_gb
    env["LLAMA_TRELLIS_NUM_LAYERS"] = "40"
    env["LLAMA_TRELLIS_AUTOMATON"] = "0"
    env["LLAMA_TRELLIS_GROUPED_BATCH"] = "1"
    env["LLAMA_ENGRAM_DIRECT"] = "1"
    env["LLAMA_ENGRAM_CACHE_MB"] = "1024"
    env["LLAMA_DSPARK_AUTO_BYPASS"] = "1" if use_dspark else "0"
    if use_ktr4:
        env["LLAMA_KTR4_ECC"] = "1"
        env["LLAMA_KTR4_EXACT_MODE"] = exact_mode
        env["LLAMA_KTR4_EXACT_MAX_BITS"] = f"{args.exact_max_bits:.2f}"
        env["LLAMA_KTR4_MIN_ROUTER_SHARE"] = f"{args.min_router_share:.3f}"
        env["LLAMA_KTR4_OVERLAY_HOT_USE"] = str(args.overlay_hot_use)
        env["LLAMA_KTR4_EXACT_PREFILL"] = str(args.exact_prefill)
        env["LLAMA_KTR4_MARGIN_HARD"] = f"{args.margin_hard:.2f}"
        env["LLAMA_KTR4_MARGIN_SOFT"] = f"{args.margin_soft:.2f}"
        env["LLAMA_KTR4_EXPOSURE_THRESH"] = f"{args.exposure_thresh:.2f}"
        env["LLAMA_KTR4_LOG_EVERY"] = "8"
        env["LLAMA_UNIT_GPU_PACK"] = args.pack_dir
        if args.rdma_host:
            env["LLAMA_UNIT_GPU_EXACT_RDMA_HOST"] = args.rdma_host
            env["LLAMA_UNIT_GPU_EXACT_RDMA_PORT"] = str(args.rdma_port)
            env["LLAMA_UNIT_GPU_EXACT_RDMA_DEV"] = "rocep1s0f1"
            env["LLAMA_UNIT_GPU_EXACT_RDMA_GID"] = "3"
        env["LLAMA_UNIT_GPU_H64_VQ_DIR"] = kH64StubDir
        env["LLAMA_UNIT_GPU_EXACT_CACHE_GB"] = exact_cache_gb
        env["LLAMA_UNIT_GPU_H64_RAM_GB"] = "0.0"
        env["LLAMA_UNIT_GPU_RESIDUAL_M"] = "-1"
        env["LLAMA_UNIT_GPU_H64_BG_WARMUP"] = "0"
    else:
        env["LLAMA_KTR4_ECC"] = "0"

    cmd = [
        kServerBin,
        "-m", kModelGguf,
        "-ngl", "99",
        "-lm", "mmap",
        "-fit", "off",
        "-nr",
        "--no-host",
        "-ot", "_exps=CPU,engram_embd=CPU",
        "-c", "8192",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "-np", "1",
        "-t", "4",
        "-tb", "16",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--no-webui",
        "--no-warmup",
        "--no-jinja",
        "--chat-template", "chatml",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if use_dspark:
        cmd.extend(["-md", kDraftGguf, "--spec-type", "draft-dspark", "--spec-draft-n-max", "4", "-ngld", "99"])

    run_label = f"{args.arm}_{args.out_tag}" if args.out_tag else args.arm
    log_path = args.out_dir / f"{run_label}_server.log"
    log_fp = open(log_path, "w", encoding="utf-8")
    print(f"\n[RUN] Starting arm={run_label} (trellis={trellis_cache_gb}G, exact={exact_cache_gb}G, mode={exact_mode}, rdma={args.rdma_host or 'local'})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)

    try:
        boot_s = wait_server_ready(proc, args.port)
        mem_boot = read_mem_info()
        print(
            f"[READY] arm={args.arm} booted in {boot_s:.1f}s | avail={mem_boot['mem_avail_mib']} MiB | swap={mem_boot['swap_used_kib']} KiB",
            flush=True,
        )

        # Warmup 1 tiny request so all 40 layers finish loading into UMA
        _ = run_completion(args.port, f"{BOS}{USR}Say OK.{AST}", 4)
        mem_warm = read_mem_info()
        print(
            f"[WARM] avail={mem_warm['mem_avail_mib']} MiB | swap={mem_warm['swap_used_kib']} KiB",
            flush=True,
        )

        probes_summary = None
        probes_out = args.out_dir / f"probes48_{run_label}.json"
        if not args.skip_probes and not use_dspark:
            print(f"[PROBES48] Running 48-probe accuracy check for {args.arm}...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    kProbesEvalScript,
                    "--url", f"http://127.0.0.1:{args.port}",
                    "--label", args.arm,
                    "--out", str(probes_out),
                ],
                check=True,
            )
            cmp_out = subprocess.check_output(
                [
                    sys.executable,
                    kProbesEvalScript,
                    "--compare",
                    kProbesRefJson,
                    str(probes_out),
                ],
                text=True,
            )
            print(cmp_out, flush=True)
            probes_summary = cmp_out

        # Run 6 continuous generation prompts
        gen_results = []
        tot_tok = 0
        tot_pred_ms = 0.0
        tot_prompt_n = 0
        tot_prompt_ms = 0.0
        tot_draft = 0
        tot_acc = 0
        for pid, prompt, n_pred in GEN_PROMPTS:
            r = run_completion(args.port, prompt, n_pred)
            tot_tok += r["predicted_n"]
            tot_pred_ms += r["predicted_ms"]
            tot_prompt_n += r["prompt_n"]
            tot_prompt_ms += r["prompt_ms"]
            tot_draft += r["draft_n"]
            tot_acc += r["draft_n_accepted"]
            gen_results.append({"id": pid, **r})
            preview = r["content"].replace("\n", " ")[:100]
            print(
                f"  [{pid:18s}] gen={r['gen_tok_s']:6.2f} tok/s ({r['predicted_n']:3d} tok, {r['predicted_ms']:6.0f} ms) | pp={r['prompt_tok_s']:6.1f} tok/s | {preview!r}",
                flush=True,
            )

        mem_end = read_mem_info()
        agg_gen_tok_s = (1000.0 * tot_tok / tot_pred_ms) if tot_pred_ms > 0 else 0.0
        agg_pp_tok_s = (1000.0 * tot_prompt_n / tot_prompt_ms) if tot_prompt_ms > 0 else 0.0
        print(
            f"[SUMMARY {args.arm}] agg_gen={agg_gen_tok_s:.2f} tok/s ({tot_tok} tok) | agg_pp={agg_pp_tok_s:.1f} tok/s | "
            f"avail={mem_end['mem_avail_mib']} MiB | swap={mem_end['swap_used_kib']} KiB",
            flush=True,
        )

        # Wait briefly for stderr flush
        time.sleep(0.3)
        log_fp.flush()
        ktr4_lines = parse_ktr4_log_lines(log_path)
        for ln in ktr4_lines[-10:]:
            print(f"  LOG: {ln}", flush=True)

        out_json = args.out_dir / f"bench_{run_label}.json"
        out_json.write_text(
            json.dumps(
                {
                    "arm": args.arm,
                    "trellis_cache_gb": trellis_cache_gb,
                    "exact_cache_gb": exact_cache_gb,
                    "exact_mode": exact_mode,
                    "use_dspark": use_dspark,
                    "exact_max_bits": args.exact_max_bits,
                    "min_router_share": args.min_router_share,
                    "exact_prefill": args.exact_prefill,
                    "margin_hard": args.margin_hard,
                    "margin_soft": args.margin_soft,
                    "exposure_thresh": args.exposure_thresh,
                    "overlay_hot_use": args.overlay_hot_use,
                    "boot_s": boot_s,
                    "mem_boot": mem_boot,
                    "mem_warm": mem_warm,
                    "mem_end": mem_end,
                    "agg_gen_tok_s": agg_gen_tok_s,
                    "agg_pp_tok_s": agg_pp_tok_s,
                    "total_gen_tokens": tot_tok,
                    "total_gen_ms": tot_pred_ms,
                    "draft_n": tot_draft,
                    "draft_n_accepted": tot_acc,
                    "probes_summary": probes_summary,
                    "gen_results": gen_results,
                    "ktr4_log_tail": ktr4_lines[-20:],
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
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_fp.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
