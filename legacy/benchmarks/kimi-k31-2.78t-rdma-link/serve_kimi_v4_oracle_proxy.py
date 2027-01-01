"""KISNnoichigeki v4 OpenAI-Compatible Proxy: RoCE Qwen4 Preprocessor + GB10 2.78T Kimi-K3.1-Pro Knowledge Oracle.

責務:
  your-webui-host.example (Open WebUI / Visualizer / kisn_multimodel_router) から
  「KISN-v4-Kimi-2.78T-Oracle」を普通の OpenAI 互換チャットモデルとして使えるようにする。
  - Open WebUI の自動タイトル生成や簡単質問は 1〜2 秒で storage-node Qwen4 ローカル即答 (Kimi 0 回)。
  - 難問・長文・専門知識が必要な質問は RoCE 側 Qwen4 が極短クエリへ圧縮 -> GB10 2.78T Kimi
    (`thinking=False`) へ 100GbE 経由でピンポイント照会 -> Qwen4 が完全回答へ展開。
  - Cloudflare Tunnel のアイドルタイムアウトを防ぐため、Kimi 照会中は 8 秒間隔で SSE keep-alive を送出する。
ここでは扱わないこと:
  llama-server 本体の起動・停止、重みファイルの改変。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 18415
DEFAULT_ORCH_URL = "http://10.0.0.11:18325/v1/chat/completions"
DEFAULT_KIMI_URL = "http://127.0.0.1:18410/v1/chat/completions"
DEFAULT_ORCH_MODEL = "Qwen4-35B-A3B-FP16-V100x7"
DEFAULT_KIMI_MODEL = "kimi-k3.1-pro"
PUBLIC_MODEL_ID = "KISN-v4-Kimi-2.78T-Oracle"

PREPROC_MAX_TOKENS = 96
ORACLE_MAX_TOKENS = 52
DEFAULT_EXPAND_MAX_TOKENS = 1024
KIMI_ORACLE_SYSTEM_PROMPT = (
    "You are a 2.78T technical knowledge oracle. "
    "Reply in <=40 words with exact facts, formulas, or core fixes for every part of the query. No filler."
)
HTTP_TIMEOUT_SECONDS = 900
SSE_KEEPALIVE_INTERVAL_SECONDS = 8.0
MAX_USER_HISTORY_TURNS = 6


def post_json(
    url: str,
    model_name: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    template_kwargs: dict | None = None,
) -> dict:
    payload: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if template_kwargs:
        payload["chat_template_kwargs"] = template_kwargs

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    choice = body["choices"][0]
    msg = choice["message"]
    timings = body.get("timings") or {}
    return {
        "content": (msg.get("content") or "").strip(),
        "reasoning": (msg.get("reasoning_content") or "").strip(),
        "prompt_tokens": int(timings.get("prompt_n") or 0),
        "completion_tokens": int(timings.get("predicted_n") or 0),
        "wall_s": round(wall_s, 2),
    }


def extract_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
        return "\n".join(parts)
    return str(content or "")


def is_webui_utility_prompt(user_text: str) -> bool:
    """Open WebUI の自動タイトル・タグ・フォローアップ生成は即座にローカルへ振り分ける。"""
    low = user_text.lower()
    markers = (
        "### task:",
        "generate a concise, 3-5 word title",
        "suggest 3-5 relevant follow-up",
        "generate 1-3 broad tags",
    )
    return any(m in low for m in markers)


def parse_preproc_output(text: str) -> tuple[bool, str]:
    need_oracle = False
    query = ""
    for ln in text.splitlines():
        s = ln.strip()
        up = s.upper()
        if up.startswith("ROUTE:"):
            need_oracle = "ORACLE" in up
        elif up.startswith("QUERY:"):
            query = s.split(":", 1)[1].strip()
    if need_oracle and (not query or query.upper() == "NONE"):
        query = text.strip()[:220]
    return need_oracle, query


def make_sse_chunk(model_id: str, delta_text: str, finish_reason: str | None = None) -> bytes:
    chunk = {
        "id": f"chatcmpl-kisnv4-{int(time.time() * 1000)}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": ({"content": delta_text} if delta_text else {}),
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")


class OracleProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], orch_url: str, kimi_url: str) -> None:
        super().__init__(addr, OracleProxyHandler)
        self.orch_url = orch_url
        self.kimi_url = kimi_url
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)


class OracleProxyHandler(BaseHTTPRequestHandler):
    server: OracleProxyServer

    def log_message(self, fmt: str, *args: object) -> None:
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

    def send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "model": PUBLIC_MODEL_ID})
            return
        if self.path in ("/v1/models", "/models"):
            self.send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": PUBLIC_MODEL_ID,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "kisnnoichigeki-v4",
                        }
                    ],
                },
            )
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self.send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length)
        req_obj = json.loads(raw_body.decode("utf-8"))

        messages = req_obj.get("messages") or []
        stream = bool(req_obj.get("stream", False))
        temperature = float(req_obj.get("temperature", 0.0) or 0.0)
        max_tokens = int(req_obj.get("max_tokens") or DEFAULT_EXPAND_MAX_TOKENS)
        max_tokens = max(64, min(max_tokens, 4096))

        clean_msgs = []
        for m in messages[-MAX_USER_HISTORY_TURNS:]:
            role = m.get("role") or "user"
            if role in ("system", "user", "assistant"):
                clean_msgs.append({"role": role, "content": extract_text_content(m.get("content"))})
        last_user = ""
        for m in reversed(clean_msgs):
            if m["role"] == "user":
                last_user = m["content"]
                break

        if stream:
            self._handle_stream(clean_msgs, last_user, max_tokens, temperature)
        else:
            self._handle_non_stream(clean_msgs, last_user, max_tokens, temperature)

    def _route_and_compress(self, last_user: str) -> tuple[bool, str, float]:
        if not last_user.strip() or is_webui_utility_prompt(last_user):
            return False, "", 0.0
        preproc_prompt = (
            "You are a fast edge preprocessor in front of a 2.78T frontier knowledge oracle.\n"
            "Route simple greetings, translations, basic syntax, or casual chat to LOCAL.\n"
            "Route hard math/reasoning, subtle debugging, deep systems/science/factual verification to ORACLE.\n"
            "Reply in EXACTLY two lines:\n"
            "ROUTE: LOCAL or ROUTE: ORACLE\n"
            "QUERY: <if ORACLE, distill core question into <=30 words with zero fluff; if LOCAL, write NONE>\n\n"
            f"USER REQUEST:\n{last_user}"
        )
        res = post_json(
            self.server.orch_url,
            DEFAULT_ORCH_MODEL,
            [{"role": "user", "content": preproc_prompt}],
            max_tokens=PREPROC_MAX_TOKENS,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        need_oracle, query = parse_preproc_output(res["content"])
        return need_oracle, query, res["wall_s"]

    def _call_kimi_oracle(self, compressed_query: str) -> dict:
        return post_json(
            self.server.kimi_url,
            DEFAULT_KIMI_MODEL,
            [
                {"role": "system", "content": KIMI_ORACLE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Q: {compressed_query}"},
            ],
            max_tokens=ORACLE_MAX_TOKENS,
            temperature=0.0,
            template_kwargs={"thinking": False},
        )

    def _expand_answer(
        self,
        clean_msgs: list[dict],
        oracle_facts: str | None,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        if oracle_facts is None:
            return post_json(
                self.server.orch_url,
                DEFAULT_ORCH_MODEL,
                clean_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                template_kwargs={"enable_thinking": False},
            )

        msgs = list(clean_msgs[:-1])
        last_user = clean_msgs[-1]["content"] if clean_msgs else ""
        msgs.append(
            {
                "role": "user",
                "content": (
                    "Using the verified 2.78T Kimi-K3.1-Pro expert facts below as ground truth, "
                    "write a complete, clear, accurate answer in the user's language.\n\n"
                    f"VERIFIED 2.78T FACTS:\n{oracle_facts}\n\n"
                    f"USER REQUEST:\n{last_user}"
                ),
            }
        )
        return post_json(
            self.server.orch_url,
            DEFAULT_ORCH_MODEL,
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            template_kwargs={"enable_thinking": False},
        )

    def _handle_non_stream(
        self,
        clean_msgs: list[dict],
        last_user: str,
        max_tokens: int,
        temperature: float,
    ) -> None:
        t0 = time.perf_counter()
        need_oracle, query, pre_s = self._route_and_compress(last_user)
        utility = is_webui_utility_prompt(last_user)

        if need_oracle:
            oracle = self._call_kimi_oracle(query)
            final = self._expand_answer(clean_msgs, oracle["content"], max_tokens, temperature)
            header = (
                f"> **[KISN v4 | 2.78T Kimi Oracle]** `preproc {pre_s:.1f}s` · "
                f"`Kimi {oracle['wall_s']:.1f}s ({oracle['prompt_tokens']}→{oracle['completion_tokens']} tok)` · "
                f"`expand {final['wall_s']:.1f}s`\n"
                f"> **Compressed Query:** {query}\n"
                f"> **2.78T Core:** {oracle['content']}\n\n"
            )
            full_text = header + final["content"]
        else:
            final = self._expand_answer(clean_msgs, None, max_tokens, temperature)
            header = "" if utility else f"> **[KISN v4 | LOCAL Qwen4-35B]** `{final['wall_s']:.2f}s` (`0 B` RDMA)\n\n"
            full_text = header + final["content"]

        wall_s = time.perf_counter() - t0
        self.send_json(
            200,
            {
                "id": f"chatcmpl-kisnv4-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": PUBLIC_MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": final["prompt_tokens"],
                    "completion_tokens": final["completion_tokens"],
                    "total_tokens": final["prompt_tokens"] + final["completion_tokens"],
                },
                "timings": {"wall_s": round(wall_s, 2)},
            },
        )

    def _handle_stream(
        self,
        clean_msgs: list[dict],
        last_user: str,
        max_tokens: int,
        temperature: float,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def write_sse(raw: bytes) -> None:
            self.wfile.write(raw)
            self.wfile.flush()

        utility = is_webui_utility_prompt(last_user)
        need_oracle, query, pre_s = self._route_and_compress(last_user)

        if not need_oracle:
            final = self._expand_answer(clean_msgs, None, max_tokens, temperature)
            if not utility:
                write_sse(
                    make_sse_chunk(
                        PUBLIC_MODEL_ID,
                        f"> **[KISN v4 | LOCAL Qwen4-35B]** `{final['wall_s']:.2f}s` (`0 B` RDMA)\n\n",
                    )
                )
            write_sse(make_sse_chunk(PUBLIC_MODEL_ID, final["content"]))
            write_sse(make_sse_chunk(PUBLIC_MODEL_ID, "", finish_reason="stop"))
            write_sse(b"data: [DONE]\n\n")
            return

        # ユーザーへ即座にフィードバックを返しつつ、2.78T Kimi 照会中は 8 秒間隔で keep-alive 送出
        write_sse(
            make_sse_chunk(
                PUBLIC_MODEL_ID,
                f"> **[KISN v4 | 2.78T Kimi-K3.1-Pro Oracle]** `preproc {pre_s:.1f}s` — querying GB10 2.78T over 100GbE...\n"
                f"> **Compressed Query:** {query}\n",
            )
        )

        fut = self.server.pool.submit(self._call_kimi_oracle, query)
        while not fut.done():
            try:
                fut.result(timeout=SSE_KEEPALIVE_INTERVAL_SECONDS)
                break
            except concurrent.futures.TimeoutError:
                write_sse(b": keepalive\n\n")

        oracle = fut.result()
        write_sse(
            make_sse_chunk(
                PUBLIC_MODEL_ID,
                f"> **2.78T Core ({oracle['wall_s']:.1f}s, {oracle['prompt_tokens']}→{oracle['completion_tokens']} tok):** "
                f"{oracle['content']}\n\n",
            )
        )

        final = self._expand_answer(clean_msgs, oracle["content"], max_tokens, temperature)
        write_sse(make_sse_chunk(PUBLIC_MODEL_ID, final["content"]))
        write_sse(make_sse_chunk(PUBLIC_MODEL_ID, "", finish_reason="stop"))
        write_sse(b"data: [DONE]\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="KISNnoichigeki v4 2.78T Kimi Oracle OpenAI proxy")
    parser.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--orch-url", default=DEFAULT_ORCH_URL)
    parser.add_argument("--kimi-url", default=DEFAULT_KIMI_URL)
    args = parser.parse_args()

    srv = OracleProxyServer((args.host, args.port), args.orch_url, args.kimi_url)
    print(
        f"KISN_V4_ORACLE_PROXY_READY http://{args.host}:{args.port} "
        f"orch={args.orch_url} kimi={args.kimi_url}",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
