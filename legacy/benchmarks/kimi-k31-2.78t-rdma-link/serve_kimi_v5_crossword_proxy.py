#!/usr/bin/env python3
"""KISNnoichigeki v5 OpenAI-Compatible Proxy: Edge-Seeded 2.78T Kimi B128/B512 Crossword Server.

Responsibilities (責務):
  - Holds one persistent kimi_crossword_b128 process (2.78T Kimi-K3.1-Pro, RDMA v4 + GCLOCK +
    mid_topk=4 vertical hidden shortcut, Swap=0B) guarded by a mutex lock.
  - Exposes OpenAI-compatible /v1/chat/completions (stream=True / False), /v1/models, and /health.
  - Emits 8-second SSE keep-alives during 2.78T board verification to avoid reverse-proxy /
    tunnel idle timeouts.
  - Routes trivial greetings/UI background tasks to the fast edge model (0 B RDMA) and runs
    edge draft -> 2.78T 1-pass parallel crossword verification -> surgical wrinkle repair for
    substantive prompts.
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

BASE_DIR = Path(os.environ.get("KISN_KIMI_WORKDIR", "/path/to/kimi-k31-rdma"))
BUILD_BIN = Path(os.environ.get("KISN_KIMI_BIN_DIR", str(BASE_DIR / "build-kimi-k31-rdma/bin")))
CUDA_LIB_DIR = os.environ.get("KISN_CUDA_LIB_DIR", "/usr/local/cuda/lib64")
SPINE_MODEL = Path(os.environ.get("KISN_KIMI_SPINE_GGUF", str(BASE_DIR / "spine-gguf/Kimi-K3.1-Pro-KLX-IQ1_S-00001-of-00014.gguf")))
EXPERTS_MANIFEST = Path(os.environ.get("KISN_KIMI_MANIFEST", str(BASE_DIR / "spine-gguf/experts_manifest.tsv")))
CROSSWORD_BIN = Path(os.environ.get("KISN_CROSSWORD_BIN", str(BASE_DIR / "kimi_crossword_b128")))

DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 18415
DEFAULT_EDGE_URL = os.environ.get("KISN_EDGE_CHAT_URL", "http://<EDGE_HOST>:18325/v1/chat/completions")
DEFAULT_EDGE_MODEL = os.environ.get("KISN_EDGE_MODEL", "Qwen4-35B-A3B-FP16-V100x7")
DEFAULT_RDMA_HOST = os.environ.get("LLAMA_KIMI_RDMA_HOST", "<STORAGE_IP>")
DEFAULT_RDMA_PORT = os.environ.get("LLAMA_KIMI_RDMA_PORT", "19880")
DEFAULT_RDMA_DEV = os.environ.get("LLAMA_KIMI_RDMA_DEV", "rocep1s0f1")
DEFAULT_RDMA_GID = os.environ.get("LLAMA_KIMI_RDMA_GID", "3")
PUBLIC_MODEL_ID = "KISN-v5-Kimi-2.78T-Crossword-B512"

DEFAULT_CACHE_GB = os.environ.get("LLAMA_KIMI_RDMA_CACHE_GB", "40")
DEFAULT_MID_TOPK = 4
DEFAULT_RELAX_TOPK = 5
DEFAULT_RELAX_MARGIN_LOGITS = 2.5
FORBIDDEN_DIGIT_MARGIN_LOGITS = 5.0
FORBIDDEN_GENERAL_MARGIN_LOGITS = 7.5
MAX_DRAFT_TOKENS_CAP = 512
MIN_DRAFT_TOKENS = 64
SSE_KEEPALIVE_INTERVAL_SECONDS = 8.0
HTTP_TIMEOUT_SECONDS = 180
MAX_REPAIR_ROUNDS = 2


def escape_tab_field(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def format_kimi_nothink_prompt(user_prompt: str) -> str:
    return (
        f"<|im_user|>user<|im_middle|>{user_prompt}<|im_end|>"
        "<|im_assistant|>assistant<|im_middle|><|open|>response<|sep|>"
    )


def is_trivial_local_query(text: str) -> bool:
    stripped = text.strip()
    low = stripped.lower()
    if low.startswith("[kimi]") or low.startswith("/kimi"):
        return False
    if low.startswith("[fast]") or low.startswith("/fast"):
        return True
    if "### task:" in low and ("title" in low or "tags" in low or "follow-up" in low):
        return True
    greetings = (
        "hi", "hello", "hey", "test", "ping", "こんにちは", "おはよう", "こんばんは",
        "ありがとう", "よろしく", "テスト", "元気",
    )
    return len(stripped) <= 24 and any(g in low for g in greetings)


def post_edge_model(
    edge_url: str,
    edge_model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
) -> tuple[str, float]:
    payload = {
        "model": edge_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        edge_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    content = (body["choices"][0]["message"].get("content") or "").strip()
    return content, elapsed_s


def pick_critical_wrinkle(wrinkles: list[dict[str, Any]]) -> dict[str, Any] | None:
    for w in wrinkles:
        dp = str(w.get("draft_piece") or "")
        kp = str(w.get("kimi_piece") or "")
        if dp.strip() == "" and kp.strip() == "":
            continue
        if w.get("eog_conflict"):
            return w
        outside_topk = int(w.get("rank_capped", 0)) > DEFAULT_RELAX_TOPK
        both_digits = any(ch.isdigit() for ch in dp) and any(ch.isdigit() for ch in kp)
        margin = float(w.get("margin", 0.0))
        if outside_topk and both_digits and margin >= FORBIDDEN_DIGIT_MARGIN_LOGITS:
            return w
        if outside_topk and margin >= FORBIDDEN_GENERAL_MARGIN_LOGITS:
            return w
    return None


class CrosswordEngineWorker:
    """Thread-safe owner of one persistent kimi_crossword_b128 engine subprocess."""

    def __init__(self, mid_topk: int) -> None:
        self._lock = threading.Lock()
        self._mid_topk = mid_topk
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_f = None
        self._start_process()

    def _start_process(self) -> None:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{CUDA_LIB_DIR}:{BUILD_BIN}"
        env["LLAMA_KIMI_RDMA_EXPS"] = str(EXPERTS_MANIFEST)
        env["LLAMA_KIMI_RDMA_HOST"] = DEFAULT_RDMA_HOST
        env["LLAMA_KIMI_RDMA_PORT"] = DEFAULT_RDMA_PORT
        env["LLAMA_KIMI_RDMA_DEV"] = DEFAULT_RDMA_DEV
        env["LLAMA_KIMI_RDMA_GID"] = DEFAULT_RDMA_GID
        env["LLAMA_KIMI_RDMA_CACHE_GB"] = DEFAULT_CACHE_GB
        env["LLAMA_KIMI_RDMA_GCLOCK_MAX_REF"] = "4"
        env["LLAMA_KIMI_RDMA_PREFILL_SCAN_TOKENS"] = "0"
        env["LLAMA_KIMI_RDMA_REPORT"] = "92"
        if self._mid_topk > 0:
            env["LLAMA_KIMI_SHORTCUT_START_LAYER"] = "13"
            env["LLAMA_KIMI_SHORTCUT_END_LAYER"] = "75"
            env["LLAMA_KIMI_SHORTCUT_MID_TOPK"] = str(self._mid_topk)
            env["LLAMA_KIMI_SHORTCUT_SKIP_STRIDE"] = "1"
            env["LLAMA_KIMI_SHORTCUT_REUSE_ALPHA"] = "0.0"

        stderr_path = BASE_DIR / "kimi_crossword_live_stderr.log"
        self._stderr_f = stderr_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [str(CROSSWORD_BIN), "-m", str(SPINE_MODEL), "-c", "4096", "-b", "1024", "-ngl", "999"],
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
            raise RuntimeError(f"kimi_crossword_b128 failed to start: {ready!r}")
        print(f"[CROSSWORD_PROXY] Engine READY (mid_topk={self._mid_topk}): {ready}", flush=True)

    def verify_board(self, user_prompt: str, draft_text: str) -> dict[str, Any]:
        kimi_prompt = format_kimi_nothink_prompt(user_prompt)
        req_line = (
            f"{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t"
            f"{escape_tab_field(kimi_prompt)}\t{escape_tab_field(draft_text)}\n"
        )
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            if self._proc.poll() is not None:
                self._start_process()
            self._proc.stdin.write(req_line)
            self._proc.stdin.flush()
            raw = self._proc.stdout.readline().strip()
            if not raw:
                raise RuntimeError("Empty response from kimi_crossword_b128")
            return json.loads(raw)


def run_crossword_pipeline(
    engine: CrosswordEngineWorker,
    edge_url: str,
    edge_model: str,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
    mid_topk: int,
) -> tuple[str, dict[str, Any]]:
    t_total0 = time.perf_counter()
    user_msgs = [m for m in messages if m.get("role") == "user"]
    raw_user = str(user_msgs[-1].get("content") or "") if user_msgs else ""
    clean_user = raw_user.strip()
    for tag in ("[kimi]", "/kimi", "[fast]", "/fast"):
        if clean_user.lower().startswith(tag):
            clean_user = clean_user[len(tag) :].strip()

    if is_trivial_local_query(raw_user):
        edge_msgs = [{"role": m.get("role", "user"), "content": str(m.get("content") or "")} for m in messages[-6:]]
        ans, dt = post_edge_model(edge_url, edge_model, edge_msgs, max_tokens=min(256, max(64, req_max_tokens)))
        banner = f"> **[KISN v5 | LOCAL Edge Model]** `{dt:.2f}s` (`0 B` RDMA)\n\n"
        est_tok = max(1, len(ans) // 3)
        return banner + ans, {
            "route": "LOCAL",
            "e2e_s": round(dt, 3),
            "timings": {"predicted_n": est_tok, "predicted_per_second": round(est_tok / max(0.05, dt), 2)},
        }

    draft_cap = min(MAX_DRAFT_TOKENS_CAP, max(MIN_DRAFT_TOKENS, req_max_tokens))
    draft_msgs = [
        {
            "role": "system",
            "content": (
                "Give a clear, accurate, well-structured answer in the user's language. "
                "Be thorough yet concise enough to fit cleanly within the token limit. No thinking tags."
            ),
        },
        {"role": "user", "content": clean_user},
    ]
    draft_text, edge_s = post_edge_model(edge_url, edge_model, draft_msgs, max_tokens=draft_cap)

    rounds_used = 0
    patches_applied: list[str] = []
    last_eval: dict[str, Any] = {}

    for rnd in range(1, MAX_REPAIR_ROUNDS + 1):
        rounds_used = rnd
        ev = engine.verify_board(clean_user, draft_text)
        if "error" in ev:
            banner = f"> **[KISN v5 | Edge fallback ({ev.get('error')})]** `{edge_s:.2f}s`\n\n"
            return banner + draft_text, {"route": "FALLBACK", "error": ev}

        last_eval = ev
        crit = pick_critical_wrinkle(ev.get("wrinkles") or [])
        if crit is None or rnd == MAX_REPAIR_ROUNDS:
            break

        dp = str(crit.get("draft_piece") or "")
        kp = str(crit.get("kimi_piece") or "")
        margin = float(crit.get("margin", 0.0))
        patches_applied.append(f"`{dp}`→`{kp}` (margin {margin:.1f})")

        repair_msgs = [
            {
                "role": "system",
                "content": (
                    "You are editing a draft answer after a 2.78T verifier caught a specific conflict. "
                    "Fix ONLY the flagged mistake and any downstream numbers/statements that depend on it. "
                    "Keep the rest clean and well-formatted. Output ONLY the complete corrected answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question:\n{clean_user}\n\n"
                    f"Current draft:\n{draft_text}\n\n"
                    f"2.78T Kimi verifier flagged a high-margin conflict around token `{dp}` "
                    f"(strong preference for `{kp}`, logit margin={margin:.2f}). "
                    "Please output the cleanly corrected full answer."
                ),
            },
        ]
        draft_text, rep_s = post_edge_model(edge_url, edge_model, repair_msgs, max_tokens=draft_cap)
        edge_s += rep_s

    e2e_s = time.perf_counter() - t_total0
    n_draft = int(last_eval.get("n_draft") or 0)
    exact_n = int(last_eval.get("exact_count") or 0)
    valid_n = int(last_eval.get("valid_count") or 0)
    pass_s = float(last_eval.get("pass_seconds") or 0.0)
    draft_tps = float(last_eval.get("draft_tok_per_sec") or 0.0)
    total_tps = float(last_eval.get("total_tok_per_sec") or 0.0)
    valid_pct = 100.0 * valid_n / max(1, n_draft)
    exact_pct = 100.0 * exact_n / max(1, n_draft)
    patch_str = f" | patched: {', '.join(patches_applied)}" if patches_applied else " | 0 wrinkles"

    banner = (
        f"> **[KISN v5 | 2.78T Kimi B512 Crossword (`mid_topk={mid_topk}`)]** "
        f"`{rounds_used}-pass {n_draft} tok` (`{pass_s:.1f}s` Kimi pass: **`{draft_tps:.2f}` draft / `{total_tps:.2f}` total tok/s** | "
        f"`{exact_pct:.1f}%` exact / **`{valid_pct:.1f}%` valid**{patch_str} | E2E `{e2e_s:.1f}s`)\n\n"
    )
    e2e_tps = n_draft / max(0.05, e2e_s)
    return banner + draft_text, {
        "route": "CROSSWORD_B512",
        "rounds": rounds_used,
        "n_draft": n_draft,
        "pass_s": round(pass_s, 3),
        "draft_tps": round(draft_tps, 3),
        "total_tps": round(total_tps, 3),
        "e2e_s": round(e2e_s, 3),
        "timings": {"predicted_n": n_draft, "predicted_per_second": round(e2e_tps, 2)},
    }


def make_handler(engine: CrosswordEngineWorker, edge_url: str, edge_model: str, mid_topk: int):
    class CrosswordProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": PUBLIC_MODEL_ID, "mid_topk": mid_topk})
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": PUBLIC_MODEL_ID, "object": "model", "owned_by": "kisnnoichigeki-v5"}]},
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req_obj.get("messages") or []
            stream = bool(req_obj.get("stream", False))
            req_max_tokens = int(req_obj.get("max_tokens") or 512)
            req_model = str(req_obj.get("model") or PUBLIC_MODEL_ID)
            created = int(time.time())
            cid = f"chatcmpl-kisnv5-{created}"

            if not stream:
                try:
                    text, meta = run_crossword_pipeline(engine, edge_url, edge_model, messages, req_max_tokens, mid_topk)
                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                            "timings": meta.get("timings"),
                            "kisn_meta": meta,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def emit_chunk(delta: dict[str, Any], finish_reason: str | None = None, timings: dict[str, Any] | None = None) -> None:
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

            emit_chunk({"role": "assistant", "content": ""})
            meta: dict[str, Any] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(run_crossword_pipeline, engine, edge_url, edge_model, messages, req_max_tokens, mid_topk)
                while True:
                    try:
                        text, meta = fut.result(timeout=SSE_KEEPALIVE_INTERVAL_SECONDS)
                        break
                    except concurrent.futures.TimeoutError:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    except Exception as exc:
                        emit_chunk({"content": f"\n\n[Error: {exc}]"}, finish_reason="stop")
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

            step = 48
            for pos in range(0, len(text), step):
                emit_chunk({"content": text[pos : pos + step]})
            emit_chunk({}, finish_reason="stop", timings=meta.get("timings"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return CrosswordProxyHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="KISN v5 2.78T Kimi B512 Crossword OpenAI Proxy")
    parser.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--edge-url", default=DEFAULT_EDGE_URL)
    parser.add_argument("--edge-model", default=DEFAULT_EDGE_MODEL)
    parser.add_argument("--mid-topk", type=int, default=DEFAULT_MID_TOPK)
    args = parser.parse_args()

    engine = CrosswordEngineWorker(mid_topk=args.mid_topk)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.edge_url, args.edge_model, args.mid_topk))
    print(f"[CROSSWORD_PROXY] Listening on http://{args.host}:{args.port} (model={PUBLIC_MODEL_ID})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
