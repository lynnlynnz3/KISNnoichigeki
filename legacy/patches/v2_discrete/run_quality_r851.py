"""KISNnoichigeki v2 (R851): Quality & throughput harness for discrete RTX 3090 x1-2.

責務（Responsibilities）:
  - build-r851 の llama-server を指定 RTX 3090（単体 4 / デュアル 4,8、PCI_BUS_ID 固定）で起動し、
    eval_mixed.jsonl の先頭 R851_LIMIT 問を順に評価する（GB10 R846a と完全同一設問・採点規則）。
  - 各問の全文・生成トークン数・tok/s・停止理由・正誤を records.jsonl へ省略せず保存する。
  - server.log に R851 の Tier-1 VRAM ヒット率・Tier-2 DRAM ヒット率・RAID0 I/O 統計を残す。

使い方（GPU ロック取得済み環境から）:
  R851_GPUS=0 R851_LIMIT=12 python3 run_quality_r851.py out_dir [K=V ...]
  R851_GPUS=0,1 R851_LIMIT=12 python3 run_quality_r851.py out_dir LLAMA_UNIT_GPU_VRAM_GB=15.5 LLAMA_UNIT_GPU_VRAM_DYNAMIC=1
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# パス・モデル固有定数
WORK_DIR = Path(os.environ.get("R851_WORK_DIR", "./kisn-v2-workspace"))
PROBLEMS_PATH = WORK_DIR / "eval_mixed.jsonl"
DEFAULT_MODEL_PATH = (
    WORK_DIR / "gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-00001-of-00044.gguf"
)
DEFAULT_BIN_DIR = WORK_DIR / "build-r851/bin"
LOCAL_LIB_DIR = WORK_DIR / "lib"

# サーバ・タイムアウト定数（単位付き）
DEFAULT_GPU_LIST = "0"
DEFAULT_PORT = 18315
DEFAULT_MAX_TOKENS = 1500
DEFAULT_CTX_TOKENS = 4096
DEFAULT_BATCH_TOKENS = 32
DEFAULT_CPU_THREADS = "4"
READY_TIMEOUT_SECONDS = 900
REQUEST_TIMEOUT_SECONDS = 3600
HEALTH_POLL_SECONDS = 3

ANSWER_MARK = "答え:"
ANSWER_MARK_FULL = "答え："
THINK_INSTRUCTION = (
    "上の質問について、考えを順に書いてから、最後の行に「答え: …」の形で答えだけを書いてください。"
    "数値の答えなら数値だけを書いてください。"
)

DEFAULT_V2_ENV = {
    "LLAMA_UNIT_GPU": "1",
    "LLAMA_UNIT_GPU_PREFILL": "1",
    "LLAMA_UNIT_GPU_PACK": str(WORK_DIR / "pack-12k-fp8down"),
    "LLAMA_UNIT_GPU_SKETCH": str(WORK_DIR / "sketch"),
    "LLAMA_UNIT_GPU_CORE": str(WORK_DIR / "core.bin"),
    "LLAMA_UNIT_GPU_CACHE_GB": "80",
    "LLAMA_UNIT_GPU_VRAM_GB": "9.0",
    "LLAMA_UNIT_GPU_M": "768",
    "LLAMA_UNIT_GPU_M_DEMAND": "256",
    "LLAMA_UNIT_GPU_W_DEMAND": "1",
    "LLAMA_UNIT_GPU_M_MIN": "64",
    "LLAMA_UNIT_GPU_RANK": "64",
    "LLAMA_UNIT_GPU_INT4_SKETCH": "1",
    "LLAMA_UNIT_GPU_PROJ_DP4A": "1",
    "LLAMA_UNIT_GPU_IO_DEPTH": "128",
    "LLAMA_UNIT_GPU_IO_RINGS": "4",
    "LLAMA_UNIT_GPU_URING_FIXED": "1",
    "LLAMA_UNIT_GPU_OVERLAP_SHEXP": "1",
    "LLAMA_ENGRAM_DIRECT": "1",
    "GGML_CUDA_GRAPH_SEGMENTS": "1",
    "LLAMA_UNIT_GPU_REPORT": "400",
}


def extract_final_answer(text: str) -> str:
    """R827/R841 と完全同一の最終回答抽出規則。"""
    idx, mark_len = text.rfind(ANSWER_MARK), len(ANSWER_MARK)
    if idx < 0:
        idx, mark_len = text.rfind(ANSWER_MARK_FULL), len(ANSWER_MARK_FULL)
    tail = "" if idx < 0 else text[idx + mark_len :].split("\n")[0]
    num = ""
    for ch in tail:
        if ch.isdigit() or (ch == "-" and not num) or (ch == "." and num):
            num += ch
        elif ch == "," and num:
            continue
        elif num:
            break
    num = num.rstrip(".")
    return num if num else tail


def http_post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read())


def is_server_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=HEALTH_POLL_SECONDS
        ) as resp:
            return resp.status == 200
    except OSError:
        return False


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: run_quality_r851.py OUT_DIR [K=V ...]")
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_list = os.environ.get("R851_GPUS", DEFAULT_GPU_LIST)
    port = int(os.environ.get("R851_PORT", str(DEFAULT_PORT)))
    max_tokens = int(os.environ.get("R851_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
    ctx_tokens = int(os.environ.get("R851_CTX", str(DEFAULT_CTX_TOKENS)))
    model_path = Path(os.environ.get("R851_MODEL", str(DEFAULT_MODEL_PATH)))
    bin_dir = Path(os.environ.get("R851_BIN", str(DEFAULT_BIN_DIR)))
    limit = int(os.environ.get("R851_LIMIT", "12"))
    parallel = int(os.environ.get("R851_PARALLEL", "1"))

    env = dict(os.environ)
    env.update(DEFAULT_V2_ENV)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_list
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{LOCAL_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1)
        env[k] = v

    args = [
        str(bin_dir / "llama-server"),
        "-m", str(model_path),
        "-ngl", "99",
        "-ot", "_exps=CPU,engram_embd=CPU",
        "-fa", "on",
        "-t", DEFAULT_CPU_THREADS,
        "-c", str(ctx_tokens),
        "-b", str(DEFAULT_BATCH_TOKENS),
        "-ub", str(DEFAULT_BATCH_TOKENS),
        "--jinja",
        "--temp", "0",
        "-lm", "mmap",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
        "-np", str(parallel),
    ]
    if "," in gpu_list:
        args += ["-sm", "layer"]
    extra = os.environ.get("R851_SERVER_EXTRA", "").split()
    args += extra

    (out_dir / "command.json").write_text(
        json.dumps(
            {
                "args": args,
                "env": {
                    k: v
                    for k, v in env.items()
                    if k.startswith(("LLAMA_", "CUDA_", "GGML_", "R851_"))
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

    log_fh = open(out_dir / "server.log", "w")
    srv = subprocess.Popen(args, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while not is_server_ready(port):
            if srv.poll() is not None or time.time() - t0 > READY_TIMEOUT_SECONDS:
                sys.exit(f"server not ready (rc={srv.poll()})")
            time.sleep(HEALTH_POLL_SECONDS)
        print(f"[R851] server ready in {time.time() - t0:.1f}s (GPUs={gpu_list})", flush=True)

        items = [json.loads(line) for line in open(PROBLEMS_PATH)][:limit]
        lock = threading.Lock()
        t_all = time.time()
        gen_tok_sum = 0
        gen_time_sum = 0.0
        ok_count = 0
        gold_count = 0
        peak_tok_s = 0.0

        with open(out_dir / "records.jsonl", "w") as rec_fh:
            def run_one(idx_item):
                nonlocal gen_tok_sum, gen_time_sum, ok_count, gold_count, peak_tok_s
                i, it = idx_item
                t_req = time.time()
                resp = http_post(
                    port,
                    "/v1/chat/completions",
                    {
                        "messages": [
                            {"role": "user", "content": it["question"] + "\n\n" + THINK_INSTRUCTION}
                        ],
                        "temperature": 0,
                        "max_tokens": max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                ch = resp["choices"][0]
                text = ch["message"].get("content") or ""
                tm = resp.get("timings", {})
                tok_s = float(tm.get("predicted_per_second") or 0.0)
                rec = {
                    "index": i,
                    "domain": it["domain"],
                    "question": it["question"],
                    "gold": it["answer"],
                    "answer": extract_final_answer(text),
                    "finish": ch.get("finish_reason"),
                    "n_gen": resp["usage"]["completion_tokens"],
                    "n_prompt": resp["usage"]["prompt_tokens"],
                    "gen_tok_s": tok_s,
                    "prompt_tok_s": tm.get("prompt_per_second"),
                    "predicted_ms": tm.get("predicted_ms"),
                    "prompt_ms": tm.get("prompt_ms"),
                    "seconds": time.time() - t_req,
                    "text": text,
                }
                ok = (rec["answer"] == it["answer"]) if it["answer"] else None
                with lock:
                    rec_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rec_fh.flush()
                    gen_tok_sum += rec["n_gen"]
                    if rec["predicted_ms"]:
                        gen_time_sum += rec["predicted_ms"] / 1000.0
                    peak_tok_s = max(peak_tok_s, tok_s)
                    if ok is not None:
                        gold_count += 1
                        if ok:
                            ok_count += 1
                    print(
                        f"  Q{i:02d} [{it['domain']}] ans={rec['answer']!r} gold={it['answer']!r} "
                        f"ok={ok} gen={rec['n_gen']} {tok_s:.2f} tok/s finish={rec['finish']} "
                        f"({rec['seconds']:.1f}s)",
                        flush=True,
                    )
                return rec["n_gen"]

            with ThreadPoolExecutor(parallel) as pool:
                n_total = sum(pool.map(run_one, list(enumerate(items))))
            wall = time.time() - t_all
            avg_tgen = gen_tok_sum / gen_time_sum if gen_time_sum > 0 else 0.0
            print(
                f"[R851] SUMMARY: gold={ok_count}/{gold_count} gen_tokens={gen_tok_sum} "
                f"avg_tgen={avg_tgen:.2f} tok/s peak={peak_tok_s:.2f} tok/s "
                f"wall={wall:.1f}s (all_req={n_total / wall:.2f} tok/s)",
                flush=True,
            )
    finally:
        srv.terminate()
        srv.wait()
        log_fh.close()


if __name__ == "__main__":
    main()
