#!/usr/bin/env python3
"""KISNnoichigeki V5 Standalone Single-DGX-Spark Proxy (510B DeepSeek-V4.1-Flash-1017, ZERO RoCE).

Runs 100% locally on ONE NVIDIA DGX Spark (GB10, 117 GiB UMA, Swap = 0 B):
  - Local Drafter:  Qwen4-35B-A3B ALL_MXFP4 + DFlash2 Q8_0 on 127.0.0.1:18399 (~31 GiB UMA)
  - Local Verifier: 510B DeepSeek-V4.1-Flash-1017 (ds41_crossword_b128, 44 GiB GCLOCK Arena, ~66 GiB UMA)
  - Total UMA:      ~97 GiB / 117 GiB -> ~20 GiB free, Swap = 0 B, ZERO network required!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WORKDIR = Path(os.environ.get("KISN_DS41_WORKDIR", "/path/to/deepseek41-work"))
DS41_BIN_DIR = Path(os.environ.get("KISN_DS41_BIN_DIR", str(WORKDIR / "build-r859/bin")))
DS41_MODEL = Path(
    os.environ.get(
        "KISN_DS41_MODEL",
        str(WORKDIR / "gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-00001-of-00044.gguf"),
    )
)
DS41_CW_BIN = Path(os.environ.get("KISN_DS41_CW_BIN", str(WORKDIR / "ds41_crossword_b128")))

DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 18420
DEFAULT_LOCAL_DRAFTER_URL = os.environ.get("KISN_LOCAL_DRAFTER_URL", "http://127.0.0.1:18399/v1/chat/completions")
PUBLIC_MODEL_ID = "KISN-v5-DS41-510B-Single-DGX-Spark"

DEFAULT_ARENA_CACHE_GB = os.environ.get("LLAMA_UNIT_GPU_CACHE_GB", "44")
DEFAULT_RELAX_TOPK = 5
DEFAULT_RELAX_MARGIN_LOGITS = 2.0
OPENING_STYLE_GUARD_POS = 2
FORBIDDEN_DIGIT_MARGIN_LOGITS = 2.5
FORBIDDEN_GENERAL_MARGIN_LOGITS = 7.8
MAX_DRAFT_TOKENS_CAP = 512
MIN_DRAFT_TOKENS = 64
SSE_KEEPALIVE_INTERVAL_SECONDS = 8.0
HTTP_TIMEOUT_SECONDS = 120
MAX_REPAIR_ROUNDS = 2


def escape_tab_field(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\r", "\\r").replace("\n", "\\n")


def format_ds41_nothink_prompt(user_prompt: str) -> str:
    return f"<｜User｜>{user_prompt}<｜Assistant｜></think>\n"


def is_pure_markdown_noise(tok: str) -> bool:
    s = tok.strip()
    return (not s) or all(ch in "#*-_>`~:" for ch in s)


def pick_critical_wrinkle_v51(wrinkles: list[dict[str, Any]]) -> dict[str, Any] | None:
    """V5.1 wrinkle selector: ignore opening phrasing drift (pos <= 2) and pick highest-margin factual conflict."""
    candidates: list[tuple[int, float, dict[str, Any]]] = []
    for w in wrinkles:
        pos = int(w.get("pos", 0))
        dp = str(w.get("draft_piece") or "")
        tp = str(w.get("top1_piece") or "")
        if pos <= OPENING_STYLE_GUARD_POS:
            continue
        if is_pure_markdown_noise(dp) and not any(c.isdigit() for c in tp):
            continue
        if w.get("eog_conflict"):
            candidates.append((3, 99.0, w))
            continue
        rank = int(w.get("rank_capped", 0))
        margin = float(w.get("margin", 0.0))
        has_digit_conflict = any(c.isdigit() for c in dp) and any(c.isdigit() for c in tp) and (dp.strip() != tp.strip())
        if has_digit_conflict and margin >= FORBIDDEN_DIGIT_MARGIN_LOGITS:
            candidates.append((2, margin, w))
            continue
        if rank > DEFAULT_RELAX_TOPK and margin >= FORBIDDEN_GENERAL_MARGIN_LOGITS:
            candidates.append((1, margin, w))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def post_local_drafter(drafter_url: str, messages: list[dict[str, str]], max_tokens: int) -> tuple[str, float]:
    payload = {
        "model": os.environ.get("KISN_DRAFTER_MODEL", "local-drafter"),
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        drafter_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    content = (body["choices"][0]["message"].get("content") or "").strip()
    return content, elapsed_s


class Ds41CrosswordWorker:
    """Thread-safe owner of one persistent 510B ds41_crossword_b128 engine subprocess."""

    def __init__(self, cache_gb: str) -> None:
        self._lock = threading.Lock()
        self._cache_gb = cache_gb
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_f = None
        self._start_process()

    def _start_process(self) -> None:
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["LD_LIBRARY_PATH"] = str(DS41_BIN_DIR)
        env["LLAMA_UNIT_GPU"] = "1"
        env["LLAMA_UNIT_GPU_PREFILL"] = "1"
        env["LLAMA_UNIT_GPU_PACK"] = str(WORKDIR / "pack")
        env["LLAMA_UNIT_GPU_SKETCH"] = str(WORKDIR / "sketch")
        env["LLAMA_UNIT_GPU_CORE"] = str(WORKDIR / "core.bin")
        env["LLAMA_UNIT_GPU_CACHE_GB"] = self._cache_gb
        env["LLAMA_UNIT_GPU_M"] = "768"
        env["LLAMA_UNIT_GPU_M_DEMAND"] = os.environ.get("LLAMA_UNIT_GPU_M_DEMAND", "256")
        env["LLAMA_UNIT_GPU_W_DEMAND"] = "1"
        env["LLAMA_UNIT_GPU_M_MIN"] = "64"
        env["LLAMA_UNIT_GPU_M_DEMAND_PREFILL"] = "1"
        env["LLAMA_UNIT_GPU_RANK"] = "64"
        env["LLAMA_UNIT_GPU_PROJ_DP4A"] = "1"
        env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
        env["LLAMA_UNIT_GPU_PF_EXPERTS"] = "0"
        env["LLAMA_UNIT_GPU_REPORT"] = "256"
        env["LLAMA_ENGRAM_DIRECT"] = "1"
        env["LLAMA_ENGRAM_CACHE_MB"] = "256"
        env["GGML_CUDA_GRAPH_SEGMENTS"] = "0"

        stderr_path = WORKDIR / "ds41_v5_standalone_stderr.log"
        self._stderr_f = stderr_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [str(DS41_CW_BIN), "-m", str(DS41_MODEL), "-c", "4096", "-b", "1024", "-ub", os.environ.get("KISN_DS41_UBATCH", "128"), "-ngl", "99"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_f,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if not ready or '"ready":true' not in ready:
            raise RuntimeError(f"ds41_crossword_b128 failed to start: {ready!r}")
        print(f"[DS41_V5_PROXY] Engine READY (CACHE_GB={self._cache_gb}): {ready}", flush=True)
        # Warm up 2 MB hugepage Arena & SVD sketch once at startup so the first user query is fast
        w0 = self.verify_board("What is 2 + 2?", "2 + 2 = 4.")
        print(f"[DS41_V5_PROXY] Arena warmup done in {w0.get('pass_seconds', 0.0):.1f}s", flush=True)

    def verify_board(self, user_prompt: str, draft_text: str) -> dict[str, Any]:
        ds_prompt = format_ds41_nothink_prompt(user_prompt)
        req_line = (
            f"{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t"
            f"{escape_tab_field(ds_prompt)}\t{escape_tab_field(draft_text)}\n"
        )
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            if self._proc.poll() is not None:
                self._start_process()
            self._proc.stdin.write(req_line)
            self._proc.stdin.flush()
            raw = self._proc.stdout.readline().strip()
            if not raw:
                raise RuntimeError("Empty response from ds41_crossword_b128")
            return json.loads(raw)


def extract_text_and_check_images(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, bool]:
    """Preserve system prompts and OpenAI multipart image_url content for local VLM drafter."""
    sys_msgs = [m for m in messages if m.get("role") == "system"][:1]
    recent_raw = sys_msgs + [m for m in messages[-6:] if m.get("role") in ("user", "assistant")]
    has_images = False
    text_lines: list[str] = []
    for m in recent_raw:
        c = m.get("content")
        if isinstance(c, list):
            parts: list[str] = []
            for item in c:
                if isinstance(item, dict):
                    if item.get("type") == "image_url":
                        has_images = True
                    elif item.get("type") == "text" and item.get("text"):
                        parts.append(str(item["text"]))
            joined = " ".join(parts).strip()
            if joined:
                text_lines.append(f"{m['role']}: {joined}")
        elif isinstance(c, str) and c.strip():
            text_lines.append(f"{m['role']}: {c.strip()}")
    verify_ctx = "\n".join(text_lines[-4:])[-1800:] if text_lines else ""
    return recent_raw, verify_ctx, has_images


def run_standalone_pipeline(
    engine: Ds41CrosswordWorker,
    drafter_url: str,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    recent_raw, verify_ctx, has_images = extract_text_and_check_images(messages)
    draft_cap = min(MAX_DRAFT_TOKENS_CAP, max(MIN_DRAFT_TOKENS, req_max_tokens))

    sys_prompt = (
        "First concisely state the exact visual facts/text/numbers visible in the image, then give a clear, accurate answer in the user's language. No markdown headers. No thinking tags."
        if has_images
        else "Give a clear, accurate, concise answer in the user's language. No markdown headers. No thinking tags."
    )
    draft_msgs = [
        {"role": "system", "content": sys_prompt},
        *(recent_raw if recent_raw else [{"role": "user", "content": verify_ctx}]),
    ]
    draft_text, draft_s = post_local_drafter(drafter_url, draft_msgs, max_tokens=draft_cap)

    rounds_used = 0
    patches: list[str] = []
    last_eval: dict[str, Any] = {}
    clean_user = verify_ctx

    for rnd in range(1, MAX_REPAIR_ROUNDS + 1):
        rounds_used = rnd
        ev = engine.verify_board(verify_ctx, draft_text)
        if "error" in ev:
            return draft_text, {"route": "FALLBACK", "error": ev}
        last_eval = ev
        crit = pick_critical_wrinkle_v51(ev.get("wrinkles") or [])
        if crit is None or rnd == MAX_REPAIR_ROUNDS:
            break
        dp = str(crit.get("draft_piece") or "")
        tp = str(crit.get("top1_piece") or "")
        margin = float(crit.get("margin", 0.0))
        patches.append(f"`{dp}`→`{tp}` (m={margin:.1f})")
        draft_text, rep_s = post_local_drafter(
            drafter_url,
            [
                {"role": "system", "content": "Fix ONLY the flagged mistake and dependent values. Output ONLY the complete corrected answer."},
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{clean_user}\n\nCurrent draft:\n{draft_text}\n\n"
                        f"510B verifier flagged `{dp}` (prefers `{tp}`, logit margin={margin:.2f})."
                    ),
                },
            ],
            max_tokens=draft_cap,
        )
        draft_s += rep_s

    e2e_s = time.perf_counter() - t0
    n_d = int(last_eval.get("n_draft") or 0)
    pass_s = float(last_eval.get("pass_seconds") or 0.0)
    d_tps = float(last_eval.get("draft_tok_per_sec") or 0.0)
    t_tps = float(last_eval.get("total_tok_per_sec") or 0.0)
    val_pct = 100.0 * int(last_eval.get("valid_count") or 0) / max(1, n_d)
    e2e_tps = n_d / max(0.05, e2e_s)
    patch_str = f" | patched: {', '.join(patches)}" if patches else " | 0 wrinkles"

    banner = (
        f"> **[KISN V5 Standalone 1× GB10 | 510B DS41]** "
        f"`{rounds_used}-pass {n_d} tok` (`{pass_s:.2f}s` 510B verify: **`{d_tps:.1f}` draft / `{t_tps:.1f}` total tok/s** | "
        f"**E2E `{e2e_tps:.1f} tok/s`** (`{e2e_s:.1f}s`) | `{val_pct:.1f}%` valid{patch_str})\n\n"
    )
    return banner + draft_text, {
        "route": "DS41_V5_STANDALONE",
        "rounds": rounds_used,
        "n_draft": n_d,
        "e2e_s": round(e2e_s, 3),
        "timings": {"predicted_n": n_d, "predicted_per_second": round(e2e_tps, 2)},
    }


def make_handler(engine: Ds41CrosswordWorker, drafter_url: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": PUBLIC_MODEL_ID})
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(200, {"object": "list", "data": [{"id": PUBLIC_MODEL_ID, "object": "model"}]})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages") or []
            stream = bool(req.get("stream", False))
            max_tok = int(req.get("max_tokens") or 512)
            req_model = str(req.get("model") or PUBLIC_MODEL_ID)
            created = int(time.time())
            cid = f"chatcmpl-kisnv5-ds41-{created}"

            if not stream:
                text, meta = run_standalone_pipeline(engine, drafter_url, messages, max_tok)
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "timings": meta.get("timings"),
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def emit(delta: dict[str, Any], finish_reason: str | None = None, timings: dict[str, Any] | None = None) -> None:
                chunk: dict[str, Any] = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
                if timings is not None:
                    chunk["timings"] = timings
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            emit({"role": "assistant", "content": ""})
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(run_standalone_pipeline, engine, drafter_url, messages, max_tok)
                while True:
                    try:
                        text, meta = fut.result(timeout=SSE_KEEPALIVE_INTERVAL_SECONDS)
                        break
                    except concurrent.futures.TimeoutError:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            for pos in range(0, len(text), 48):
                emit({"content": text[pos : pos + 48]})
            emit({}, finish_reason="stop", timings=meta.get("timings"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="KISN V5 Standalone Single-DGX-Spark Proxy (510B DS41)")
    parser.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--drafter-url", default=DEFAULT_LOCAL_DRAFTER_URL)
    parser.add_argument("--cache-gb", default=DEFAULT_ARENA_CACHE_GB)
    args = parser.parse_args()

    engine = Ds41CrosswordWorker(cache_gb=args.cache_gb)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.drafter_url))
    print(f"[DS41_V5_PROXY] Listening on http://{args.host}:{args.port} (100% single-GB10 standalone)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
