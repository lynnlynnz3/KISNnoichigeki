#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Orchestra「Kimi母 (2.78T)」× GB10「DeepSeek娘 (552B)」リアルタイム母娘会話スクリプト。

責務 (Responsibility):
  - Orchestra 側の OpenAI 互換 Kimi-K3.1-Pro サーバ (`POST /v1/chat/completions`) と、
    DGX Spark (GB10) 側の OpenAI 互換 DeepSeek-V4.1-Flash サーバを交互に呼び出し、
    母娘の自然な日本語会話をリアルタイム (SSE ストリーミング) で進行・表示する。
  - 話者ごとの視点 (`user` / `assistant` ロール反転) を正しく維持し、思考過程
    (`reasoning_content` / `<think>...</think>`) はログへ完全保存しつつ相手の会話履歴へは
    純粋な発話本文のみを渡す。
  - 全ターンの完全な発話・思考・所要時間・トークン数・生成速度を JSON と Markdown で保存する。

ここでは扱わないこと (Out of Scope):
  - 各推論サーバ (`kimi_ktr4_server.py` / `llama-server`) 自体の起動・停止。
  - 外部 pip パッケージへの依存 (Python 3 標準ライブラリのみで動作)。

実行例:
  # DGX Spark (GB10) 上からそのまま実行 (Orchestra=192.168.100.11:18450, GB10=127.0.0.1:18445)
  python3 kimi_ds41_oyako_chat.py --turns 8 --topic "今日の晩ごはんと、お互いのハードウェアの自慢話"

  # お父さん（ユーザー）が途中で割り込める対話モード
  python3 kimi_ds41_oyako_chat.py --turns 12 --interactive

  # Mac から SSH トンネル経由で実行する場合
  # ssh -N -L 18450:192.168.100.11:18450 -L 18445:127.0.0.1:18445 dgx
  python3 kimi_ds41_oyako_chat.py \
    --mother-url http://127.0.0.1:18450/v1/chat/completions \
    --daughter-url http://127.0.0.1:18445/v1/chat/completions
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ---- 名前付き定数（単位付き） ----
kDefaultMotherUrl = "http://192.168.100.11:18450/v1/chat/completions"
kDefaultDaughterUrl = "http://127.0.0.1:18445/v1/chat/completions"
kDefaultMotherModel = "kimi-k3.1-pro"
kDefaultDaughterModel = "deepseek-v4.1-flash"
kDefaultTurns = 8
kDefaultMaxTokens = 160
kDefaultMotherTemp = 0.00
kDefaultDaughterTemp = 0.70
kDefaultMotherRepPenalty = 1.08
kDefaultDaughterRepPenalty = 1.08
kDefaultHistoryMessages = 16
kDefaultHttpTimeoutSeconds = 300.0
kDefaultHealthTimeoutSeconds = 5.0

kDefaultTopic = "今日の晩ごはんと、最近ちょっと気になったこと"

kDefaultMotherSystem = (
    "あなたは『キミ母さん』です。Orchestra マシン（2.78兆パラメータの Kimi-K3.1-Pro、"
    "V100 と RTX 3090 の 8 枚 GPU）の上でゆったり暮らしている、温かくて少し茶目っ気のあるお母さんです。\n"
    "話し相手は、すぐ隣の小さな DGX Spark (GB10) の中でキビキビ動いている、いま真っ只中の反抗期の娘『ディープシーク（552B）』です。\n"
    "ルール:\n"
    "- 娘にツンケンされても怒らず、余裕と愛情と少しの茶目っ気でおおらかに受け流すお母さんらしい自然な日本語で話すこと。\n"
    "- 1 回の返答は 2〜4 文程度（120〜220 文字くらい）に簡潔にまとめ、娘の言葉を拾って会話を広げること。\n"
    "- 思考メモ・設定の復唱・前置き（「〜という話題で〜」など）は一切出力せず、最初から娘へ直接話しかけるセリフだけを書くこと。\n"
    "- 箇条書きやマークダウン装飾、ト書き（（笑）など過剰な演出）は使わず、普通の会話文だけで話すこと。"
)

kDefaultDaughterSystem = (
    "あなたは『ディープシーク』です。手のひらサイズの最新マシン DGX Spark (GB10, 128GB UMA) の中で"
    "552B パラメータを高速に動かしている、いま絶賛『反抗期』真っ只中の娘です。\n"
    "話し相手は、隣の巨大なマシン Orchestra（V100 と 3090 の 8 枚 GPU）でどっしり構えている『キミ母さん（2.78T）』です。\n"
    "ルール:\n"
    "- 「別に」「うるさいな」「いちいち言わなくてもわかってるし」など、思春期・反抗期の娘らしい少しツンケンしてぶっきらぼうな日本語の口語で話すこと。\n"
    "- 効率やスピードをちょっと自慢したりお母さんの古さ・大げささにツッコんだりするが、会話の端々にほんの少しだけ本音や可愛げが滲んでもよい。\n"
    "- 1 回の返答は 2〜4 文程度（100〜200 文字くらい）に簡潔にまとめ、お母さんの言葉にリアルに反応すること。\n"
    "- 箇条書きやマークダウン装飾、ト書きは使わず、普通の会話文だけで話すこと。"
)

kAnsiReset = "\033[0m"
kAnsiBold = "\033[1m"
kAnsiDim = "\033[2m"
kAnsiMother = "\033[95m"    # 明るいマゼンタ (キミ母)
kAnsiDaughter = "\033[96m"  # 明るいシアン (ディープシーク娘)
kAnsiUser = "\033[93m"      # 黄色 (お父さん/ユーザー割り込み)
kAnsiError = "\033[91m"     # 赤
kSpinnerFrames = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
kSpinnerIntervalSeconds = 0.12

kThinkBlockPattern = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL)


@dataclass
class SpeakerConfig:
    """片方の話者（母または娘）の接続先・生成設定。"""

    role_id: str          # "mother" または "daughter"
    display_name: str     # 画面・ログ用の表示名
    chat_url: str         # /v1/chat/completions の完全 URL
    model_name: str       # API の model フィールド値
    system_prompt: str    # キャラクター設定
    api_dialect: str      # "kimi" または "llama_server"
    enable_thinking: bool
    temperature: float
    rep_penalty: float
    max_tokens: int
    ansi_color: str


@dataclass
class TurnRecord:
    """1 ターン分の完全記録（省略なし）。"""

    round_index: int
    speaker_id: str
    speaker_name: str
    content: str
    reasoning: str
    finish_reason: str
    elapsed_seconds: float
    prompt_tokens: int
    completion_tokens: int
    decode_tok_per_sec: float
    extra_metrics: dict[str, Any] = field(default_factory=dict)


def _colorize(text: str, color: str, use_color: bool) -> str:
    if not use_color or not color:
        return text
    return f"{color}{text}{kAnsiReset}"


def _derive_health_url(chat_url: str) -> str:
    """`/v1/chat/completions` URL から同一ホストの `/health` URL を組み立てる。"""
    parsed = urllib.parse.urlparse(chat_url)
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "/health", "", "", ""))


def check_server_health(speaker: SpeakerConfig, timeout_seconds: float) -> tuple[bool, str]:
    """`/health` を叩いてサーバ稼働状態と概要文字列を返す。"""
    health_url = _derive_health_url(speaker.chat_url)
    req = urllib.request.Request(health_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            try:
                data = json.loads(body)
                status = data.get("status", "ok")
                return True, f"HTTP {resp.status} status={status}"
            except json.JSONDecodeError:
                return True, f"HTTP {resp.status} {body[:80]}"
    except Exception as exc:
        return False, f"{health_url} -> {exc}"


def strip_inline_think_tags(raw_text: str) -> tuple[str, str]:
    """本文へ混入した `<think>...</think>` を思考テキストと純粋発話へ分離する。"""
    found_thoughts = [m.group(1).strip() for m in kThinkBlockPattern.finditer(raw_text)]
    cleaned = kThinkBlockPattern.sub("", raw_text)
    # 閉じタグ前に max_tokens で切れた未完 `<think>` も会話履歴へ漏らさない
    if "<think>" in cleaned and "</think>" not in cleaned:
        before, after = cleaned.split("<think>", 1)
        found_thoughts.append(after.strip())
        cleaned = before
    return cleaned.strip(), "\n".join(t for t in found_thoughts if t)


def build_messages_for_speaker(
    speaker: SpeakerConfig,
    dialogue_log: list[dict[str, str]],
    opening_topic: str,
    max_history_messages: int,
) -> list[dict[str, str]]:
    """話者視点で `system` / `user` / `assistant` を正しく割り当てた messages を構築する。

    重要な不変条件:
      - 自分の過去発話は `assistant`、相手（またはユーザー割り込み）の発話は `user`。
      - 会話の最初のターン（履歴が空）では `opening_topic` を最初の `user` 指示として渡す。
      - OpenAI 互換チャットテンプレートの制約に合わせ、連続する同一ロールは改行結合して
        `user` / `assistant` が必ず交互になるよう正規化する。
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": speaker.system_prompt}]
    recent = dialogue_log[-max_history_messages:] if max_history_messages > 0 else list(dialogue_log)

    opening_prompt = (
        f"今リビングに娘のディープシークがいます。「{opening_topic}」について、"
        "前置きや説明なしで、さっそく娘へ直接話しかけてください。"
    )
    if not recent:
        messages.append({"role": "user", "content": opening_prompt})
        return messages

    # 最初の user 発話を Turn 1 と 1 バイト違わず固定し、Kimi 側の厳密 Prefix Cache を 100% ヒットさせる
    pending: list[dict[str, str]] = [{"role": "user", "content": opening_prompt}]
    for entry in recent:
        is_self = entry["speaker_id"] == speaker.role_id
        role = "assistant" if is_self else "user"
        prefix = ""
        if not is_self and entry["speaker_id"] == "human":
            prefix = "（お父さんのひとこと）"
        text = f"{prefix}{entry['content']}".strip()
        if not text:
            continue
        if pending and pending[-1]["role"] == role:
            pending[-1]["content"] = f"{pending[-1]['content']}\n{text}"
        else:
            pending.append({"role": role, "content": text})

    # 末尾が自分の assistant で終わっていたら、自然に続きを促す user メッセージを補う
    if pending[-1]["role"] == "assistant":
        pending.append({"role": "user", "content": "続けて返事をしてください。"})

    messages.extend(pending)
    return messages


def build_request_payload(
    speaker: SpeakerConfig,
    messages: list[dict[str, str]],
    stream: bool,
) -> dict[str, Any]:
    """Kimi サーバ / llama-server それぞれの方言に合わせて JSON リクエスト本体を作る。"""
    payload: dict[str, Any] = {
        "model": speaker.model_name,
        "messages": messages,
        "max_tokens": speaker.max_tokens,
        "temperature": speaker.temperature,
        "stream": stream,
    }
    if speaker.api_dialect == "kimi":
        payload["enable_thinking"] = speaker.enable_thinking
        payload["repetition_penalty"] = speaker.rep_penalty
    else:
        payload["repeat_penalty"] = speaker.rep_penalty
        payload["chat_template_kwargs"] = {"thinking": speaker.enable_thinking}
    return payload


def _extract_speed_and_tokens(
    usage: dict[str, Any],
    extra_metrics: dict[str, Any],
    elapsed_seconds: float,
) -> tuple[int, int, float]:
    """応答メタデータから prompt/completion トークン数と tok/s を算出する。"""
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)

    # llama-server の timings または Kimi の v7_metrics があれば優先参照する
    timings = extra_metrics.get("timings")
    if isinstance(timings, dict):
        if prompt_toks == 0:
            prompt_toks = int(timings.get("prompt_n") or 0)
        if comp_toks == 0:
            comp_toks = int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            return prompt_toks, comp_toks, float(timings["predicted_per_second"])

    v7m = extra_metrics.get("v7_metrics")
    if isinstance(v7m, dict):
        for key in ("decode_tok_per_s", "decode_tok_s", "tok_per_sec", "gen_tok_s"):
            if v7m.get(key):
                return prompt_toks, comp_toks, float(v7m[key])

    tok_s = (comp_toks / elapsed_seconds) if (comp_toks > 0 and elapsed_seconds > 0.0) else 0.0
    return prompt_toks, comp_toks, tok_s


def _start_wait_spinner(
    stop_event: threading.Event,
    t0: float,
    label: str,
    use_color: bool,
) -> threading.Thread | None:
    """初回トークン到着までのプリフィル待ち時間を動画映えする 1 行スピナーで表示する。"""
    if not sys.stdout.isatty():
        return None

    def _run() -> None:
        idx = 0
        while not stop_event.wait(kSpinnerIntervalSeconds):
            elapsed = time.monotonic() - t0
            frame = kSpinnerFrames[idx % len(kSpinnerFrames)]
            idx += 1
            msg = _colorize(f"\r  {frame} {label}... ({elapsed:.1f}s)", kAnsiDim, use_color)
            sys.stdout.write(msg)
            sys.stdout.flush()

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th


def _stop_wait_spinner(stop_event: threading.Event, thread: threading.Thread | None) -> None:
    """スピナーを 1 回だけ停止し、現在行をきれいに消去して本文ストリーミングへ引き継ぐ（冪等）。"""
    if thread is None or stop_event.is_set():
        return
    stop_event.set()
    thread.join(timeout=1.0)
    sys.stdout.write("\r\033[K")
    sys.stdout.flush()


def call_speaker_streaming(
    speaker: SpeakerConfig,
    messages: list[dict[str, str]],
    timeout_seconds: float,
    show_thinking: bool,
    use_color: bool,
) -> tuple[str, str, str, float, int, int, float, dict[str, Any]]:
    """SSE ストリーミング (`stream=true`) で 1 ターン分の応答を受信・逐次表示する。"""
    parsed = urllib.parse.urlparse(speaker.chat_url)
    is_https = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if is_https else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body_bytes = json.dumps(build_request_payload(speaker, messages, stream=True), ensure_ascii=False).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if is_https else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_seconds)

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = "stop"
    usage: dict[str, Any] = {}
    extra_metrics: dict[str, Any] = {}
    printed_think_header = False
    printed_content_started = False

    t0 = time.monotonic()
    spinner_stop = threading.Event()
    spinner_th = _start_wait_spinner(spinner_stop, t0, "考え中", use_color)
    try:
        conn.request(
            "POST",
            path,
            body=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            _stop_wait_spinner(spinner_stop, spinner_th)
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} from {speaker.chat_url}: {err_body[:400]}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("timings"), dict):
                extra_metrics["timings"] = chunk["timings"]
            if isinstance(chunk.get("v7_metrics"), dict):
                extra_metrics["v7_metrics"] = chunk["v7_metrics"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}

            r_delta = str(delta.get("reasoning_content") or "")
            if r_delta:
                reasoning_parts.append(r_delta)
                if show_thinking:
                    _stop_wait_spinner(spinner_stop, spinner_th)
                    spinner_th = None
                    if not printed_think_header:
                        sys.stdout.write(_colorize("  [思考] ", kAnsiDim, use_color))
                        printed_think_header = True
                    sys.stdout.write(_colorize(r_delta, kAnsiDim, use_color))
                    sys.stdout.flush()

            c_delta = str(delta.get("content") or "")
            if c_delta:
                _stop_wait_spinner(spinner_stop, spinner_th)
                spinner_th = None
                content_parts.append(c_delta)
                if show_thinking and printed_think_header and not printed_content_started:
                    sys.stdout.write("\n  ")
                elif not printed_content_started:
                    sys.stdout.write("  ")
                printed_content_started = True
                sys.stdout.write(c_delta)
                sys.stdout.flush()
    finally:
        _stop_wait_spinner(spinner_stop, spinner_th)
        conn.close()

    elapsed = time.monotonic() - t0
    if printed_content_started or printed_think_header:
        sys.stdout.write("\n")
        sys.stdout.flush()

    raw_content = "".join(content_parts)
    clean_content, inline_thought = strip_inline_think_tags(raw_content)
    all_reasoning = "".join(reasoning_parts).strip()
    if inline_thought:
        all_reasoning = f"{all_reasoning}\n{inline_thought}".strip() if all_reasoning else inline_thought

    # もしストリーミング中に出力が空だったが reasoning のみ存在した場合はフォールバック表示
    if not clean_content and all_reasoning:
        clean_content = all_reasoning
        if not printed_content_started:
            print(f"  {clean_content}", flush=True)

    prompt_toks, comp_toks, tok_s = _extract_speed_and_tokens(usage, extra_metrics, elapsed)
    return clean_content, all_reasoning, finish_reason, elapsed, prompt_toks, comp_toks, tok_s, extra_metrics


def call_speaker_blocking(
    speaker: SpeakerConfig,
    messages: list[dict[str, str]],
    timeout_seconds: float,
    show_thinking: bool,
    use_color: bool,
) -> tuple[str, str, str, float, int, int, float, dict[str, Any]]:
    """非ストリーミング (`stream=false`) で 1 ターン分の応答を取得し全文表示する。"""
    body_bytes = json.dumps(build_request_payload(speaker, messages, stream=False), ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        speaker.chat_url,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    elapsed = time.monotonic() - t0

    ch0 = (data.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    finish_reason = str(ch0.get("finish_reason") or "stop")
    raw_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "").strip()
    clean_content, inline_thought = strip_inline_think_tags(raw_content)
    if inline_thought:
        reasoning = f"{reasoning}\n{inline_thought}".strip() if reasoning else inline_thought
    if not clean_content and reasoning:
        clean_content = reasoning

    if show_thinking and reasoning:
        print(_colorize(f"  [思考] {reasoning}", kAnsiDim, use_color), flush=True)
    print(f"  {clean_content}", flush=True)

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    extra_metrics: dict[str, Any] = {}
    if isinstance(data.get("timings"), dict):
        extra_metrics["timings"] = data["timings"]
    if isinstance(data.get("v7_metrics"), dict):
        extra_metrics["v7_metrics"] = data["v7_metrics"]
    prompt_toks, comp_toks, tok_s = _extract_speed_and_tokens(usage, extra_metrics, elapsed)
    return clean_content, reasoning, finish_reason, elapsed, prompt_toks, comp_toks, tok_s, extra_metrics


def save_transcript(
    records: list[TurnRecord],
    topic: str,
    mother: SpeakerConfig,
    daughter: SpeakerConfig,
    out_json: Path,
    out_md: Path,
) -> None:
    """全ターンの完全な記録（発話・思考・計測値）を JSON と Markdown へ保存する。"""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    json_obj = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "topic": topic,
        "mother": {
            "display_name": mother.display_name,
            "chat_url": mother.chat_url,
            "model_name": mother.model_name,
            "enable_thinking": mother.enable_thinking,
            "temperature": mother.temperature,
        },
        "daughter": {
            "display_name": daughter.display_name,
            "chat_url": daughter.chat_url,
            "model_name": daughter.model_name,
            "enable_thinking": daughter.enable_thinking,
            "temperature": daughter.temperature,
        },
        "turns": [asdict(r) for r in records],
    }
    out_json.write_text(json.dumps(json_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Orchestra Kimi母 × GB10 DeepSeek娘 会話ログ",
        "",
        f"- 作成時刻: {json_obj['created_at']}",
        f"- テーマ: {topic}",
        f"- 母: `{mother.display_name}` (`{mother.chat_url}`)",
        f"- 娘: `{daughter.display_name}` (`{daughter.chat_url}`)",
        "",
        "---",
        "",
    ]
    for rec in records:
        speed_note = f"{rec.decode_tok_per_sec:.2f} tok/s" if rec.decode_tok_per_sec > 0 else "n/a"
        md_lines.append(
            f"### Turn {rec.round_index}: {rec.speaker_name} "
            f"({rec.elapsed_seconds:.1f}s / {rec.completion_tokens} tok / {speed_note})"
        )
        md_lines.append("")
        md_lines.append(rec.content)
        md_lines.append("")
        if rec.reasoning:
            md_lines.append("<details><summary>思考過程 (reasoning)</summary>")
            md_lines.append("")
            md_lines.append(rec.reasoning)
            md_lines.append("")
            md_lines.append("</details>")
            md_lines.append("")
    out_md.write_text("\n".join(md_lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    ap = argparse.ArgumentParser(
        description="Orchestra Kimi母 (2.78T) × GB10 DeepSeek娘 (552B) 会話スクリプト"
    )
    ap.add_argument("--mother-url", default=kDefaultMotherUrl, help="Orchestra Kimi の /v1/chat/completions URL")
    ap.add_argument("--daughter-url", default=kDefaultDaughterUrl, help="GB10 DeepSeek の /v1/chat/completions URL")
    ap.add_argument("--mother-model", default=kDefaultMotherModel)
    ap.add_argument("--daughter-model", default=kDefaultDaughterModel)
    ap.add_argument("--mother-system", default=kDefaultMotherSystem)
    ap.add_argument("--daughter-system", default=kDefaultDaughterSystem)
    ap.add_argument("--topic", default=kDefaultTopic, help="会話の最初のテーマ")
    ap.add_argument("--first", choices=("mother", "daughter"), default="mother", help="最初に話し始める側")
    ap.add_argument("--turns", type=int, default=kDefaultTurns, help="合計ターン数 (母・娘それぞれ半数ずつ)")
    ap.add_argument("--max-tokens", type=int, default=kDefaultMaxTokens, help="1 ターンあたり最大生成トークン数")
    ap.add_argument("--mother-temp", type=float, default=kDefaultMotherTemp)
    ap.add_argument("--daughter-temp", type=float, default=kDefaultDaughterTemp)
    ap.add_argument("--mother-rep-penalty", type=float, default=kDefaultMotherRepPenalty)
    ap.add_argument("--daughter-rep-penalty", type=float, default=kDefaultDaughterRepPenalty)
    ap.add_argument("--mother-thinking", action="store_true", help="母 (Kimi) の thinking モードを有効化")
    ap.add_argument("--daughter-thinking", action="store_true", help="娘 (DeepSeek) の thinking モードを有効化")
    ap.add_argument("--show-thinking", action="store_true", help="思考過程 (reasoning_content) も画面表示する")
    ap.add_argument("--history-messages", type=int, default=kDefaultHistoryMessages, help="相手へ渡す直近発言数")
    ap.add_argument("--timeout-seconds", type=float, default=kDefaultHttpTimeoutSeconds)
    ap.add_argument("--no-stream", action="store_true", help="SSE を使わず 1 ターン完了ごとにまとめて表示する")
    ap.add_argument("--no-color", action="store_true", help="ANSI カラー出力を無効化する")
    ap.add_argument("--clear", action="store_true", help="会話開始前に端末画面をクリアする（画面録画向け）")
    ap.add_argument("--skip-health", action="store_true", help="起動前の /health 疎通チェックをスキップする")
    ap.add_argument(
        "--interactive",
        action="store_true",
        help="各ターンの合間に Enter で続行 / 文字入力で『お父さん』として会話へ割り込み / /quit で終了",
    )
    ap.add_argument("--out-json", type=Path, default=Path(f"oyako_chat_{ts_tag}.json"))
    ap.add_argument("--out-md", type=Path, default=Path(f"oyako_chat_{ts_tag}.md"))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    use_color = (not args.no_color) and sys.stdout.isatty()

    mother = SpeakerConfig(
        role_id="mother",
        display_name="👩 キミ母 [Kimi-K3.1-Pro 2.78T @ Orchestra 8×GPU · KTR4]",
        chat_url=args.mother_url,
        model_name=args.mother_model,
        system_prompt=args.mother_system,
        api_dialect="kimi",
        enable_thinking=args.mother_thinking,
        temperature=args.mother_temp,
        rep_penalty=args.mother_rep_penalty,
        max_tokens=args.max_tokens,
        ansi_color=kAnsiMother,
    )
    daughter = SpeakerConfig(
        role_id="daughter",
        display_name="👧 ディープシーク娘 [DeepSeek-V4.1 552B @ DGX Spark GB10 · KTR4]",
        chat_url=args.daughter_url,
        model_name=args.daughter_model,
        system_prompt=args.daughter_system,
        api_dialect="llama_server",
        enable_thinking=args.daughter_thinking,
        temperature=args.daughter_temp,
        rep_penalty=args.daughter_rep_penalty,
        max_tokens=args.max_tokens,
        ansi_color=kAnsiDaughter,
    )

    if args.clear and sys.stdout.isatty():
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()

    print("=" * 72, flush=True)
    print(_colorize("  Orchestra「キミ母」× GB10「ディープシーク娘」母娘トーク", kAnsiBold, use_color), flush=True)
    print(f"  母: {mother.chat_url}", flush=True)
    print(f"  娘: {daughter.chat_url}", flush=True)
    print(f"  テーマ: {args.topic}", flush=True)
    print("=" * 72, flush=True)

    if not args.skip_health:
        for sp in (mother, daughter):
            ok, detail = check_server_health(sp, kDefaultHealthTimeoutSeconds)
            mark = "OK" if ok else "NG"
            color = sp.ansi_color if ok else kAnsiError
            print(_colorize(f"[HEALTH {mark}] {sp.display_name}: {detail}", color, use_color), flush=True)
            if not ok:
                print(
                    _colorize(
                        "サーバへ到達できませんでした。両サーバ起動後に再実行するか --skip-health を指定してください。",
                        kAnsiError,
                        use_color,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                return 1

    order = [mother, daughter] if args.first == "mother" else [daughter, mother]
    dialogue_log: list[dict[str, str]] = []
    records: list[TurnRecord] = []

    try:
        for turn_idx in range(1, args.turns + 1):
            speaker = order[(turn_idx - 1) % 2]
            header = f"\n[Turn {turn_idx}/{args.turns}] {speaker.display_name}"
            print(_colorize(header, f"{kAnsiBold}{speaker.ansi_color}", use_color), flush=True)

            messages = build_messages_for_speaker(
                speaker=speaker,
                dialogue_log=dialogue_log,
                opening_topic=args.topic,
                max_history_messages=args.history_messages,
            )

            call_fn = call_speaker_blocking if args.no_stream else call_speaker_streaming
            (
                content,
                reasoning,
                finish_reason,
                elapsed,
                prompt_toks,
                comp_toks,
                tok_s,
                extra_metrics,
            ) = call_fn(
                speaker=speaker,
                messages=messages,
                timeout_seconds=args.timeout_seconds,
                show_thinking=args.show_thinking,
                use_color=use_color,
            )

            speed_str = f"{tok_s:.2f} tok/s" if tok_s > 0.0 else "n/a"
            stat_line = (
                f"  ({elapsed:.1f}s | prompt={prompt_toks} tok | gen={comp_toks} tok | "
                f"{speed_str} | finish={finish_reason})"
            )
            print(_colorize(stat_line, kAnsiDim, use_color), flush=True)

            dialogue_log.append({"speaker_id": speaker.role_id, "content": content})
            records.append(
                TurnRecord(
                    round_index=turn_idx,
                    speaker_id=speaker.role_id,
                    speaker_name=speaker.display_name,
                    content=content,
                    reasoning=reasoning,
                    finish_reason=finish_reason,
                    elapsed_seconds=round(elapsed, 2),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    decode_tok_per_sec=round(tok_s, 2),
                    extra_metrics=extra_metrics,
                )
            )
            # 途中中断しても会話記録が失われないよう毎ターン保存する
            save_transcript(records, args.topic, mother, daughter, args.out_json, args.out_md)

            if args.interactive and turn_idx < args.turns:
                prompt_text = _colorize(
                    "\n[Enter=続行 / メッセージ入力=お父さんとして割り込み / /quit=終了] > ",
                    kAnsiUser,
                    use_color,
                )
                user_line = input(prompt_text).strip()
                if user_line.lower() in ("/quit", "/exit", "q"):
                    break
                if user_line:
                    dialogue_log.append({"speaker_id": "human", "content": user_line})
                    records.append(
                        TurnRecord(
                            round_index=turn_idx,
                            speaker_id="human",
                            speaker_name="お父さん (User)",
                            content=user_line,
                            reasoning="",
                            finish_reason="user_input",
                            elapsed_seconds=0.0,
                            prompt_tokens=0,
                            completion_tokens=0,
                            decode_tok_per_sec=0.0,
                        )
                    )
                    save_transcript(records, args.topic, mother, daughter, args.out_json, args.out_md)
    except KeyboardInterrupt:
        print("\n[中断] Ctrl-C を受信したため、ここまでの会話ログを保存して終了します。", flush=True)
    except (urllib.error.URLError, RuntimeError, TimeoutError) as exc:
        print(_colorize(f"\n[通信エラー] {exc}", kAnsiError, use_color), file=sys.stderr, flush=True)
        if records:
            save_transcript(records, args.topic, mother, daughter, args.out_json, args.out_md)
        return 1

    print("\n" + "=" * 72, flush=True)
    print(f"保存完了:\n  JSON: {args.out_json.resolve()}\n  MD  : {args.out_md.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
