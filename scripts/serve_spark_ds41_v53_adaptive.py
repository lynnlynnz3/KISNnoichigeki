#!/usr/bin/env python3
"""KISNnoichigeki v5.3 — Parallel Prefill + Early-Abort Chunked Adaptive Crossword Proxy
(552B MoE Backbone / 748.49B incl. Engram, Extended KV/CSA Self-Test, Fail-Closed HTTP 503).

責務 (Responsibility):
  - 単一 DGX Spark (GB10, Swap=0 B) 上の ds41_crossword_v53 と、Mac MLX ストリーミングドラフタを
    異種ハードウェア並列パイプラインで協調実行する:
      1. 入力到着と同時に Thread A (Mac MLX SSE) と Thread B (GB10 PREFILL_PROMPT) を並列起動。
      2. 先頭チャンク (~96 tok) 到達時に GB10 へ VERIFY_CHUNK を投入（プロンプト再計算 0 回）。
      3. 早期破綻（critical > 0 / valid < 86% / severe >= 5）を検知した瞬間に Mac ドラフトを
         即時打ち切り（Early Abort）し、無駄な 400+ tok ドラフトを省いて Branch 3A/3C へ直行。
      4. 先頭チャンクが健全なら残余チャンクのみ追記検証（VERIFY_CHUNK）し、最終判定を行う。
  - 同一ウォームサーバ上で 3 つのエンドポイントを提供し、厳密なアブレーション比較を可能にする:
      * POST /v1/chat/completions         : Arm 9 (KISN v5.3 Full: 並列 prefill + 早期打ち切り + 3C)
      * POST /v1/no3c/chat/completions    : Arm 7 (Branch 3C 無効アブレーション、他は完全同一)
      * POST /v1/pure_ar/chat/completions : Arm 6 (同条件 Pure AR 対照群、Crossword なし)
  - 厳格 fail-closed: エンジン・ドラフタ・通信・タイムアウト・JSON 不正など全例外を捕捉し、
    未検証ドラフトを HTTP 200 で返さず必ず HTTP 503 Service Unavailable を返す。
  - finish_reason を EOG 到達時は "stop"、トークン上限到達時は "length" として正確に返す。

ここでは扱わないこと (Out of Scope):
  - GGUF/pack/sketch の構築やモデル重みの改変。
"""

from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ 名前付き定数（単位付き）
WORKDIR = Path(os.environ.get("KISN_DS41_WORKDIR", "/path/to/deepseek41-work"))
DS41_BIN_DIR = Path(os.environ.get("KISN_DS41_BIN_DIR", str(WORKDIR / "build-r861/bin")))
DS41_MODEL = Path(
    os.environ.get(
        "KISN_DS41_MODEL",
        str(WORKDIR / "gguf-r843-q4k-mix/DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-00001-of-00044.gguf"),
    )
)
DS41_V53_BIN = Path(os.environ.get("KISN_DS41_V53_BIN", str(WORKDIR / "ds41_crossword_v53")))

DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 18427
DEFAULT_DRAFTER_URL = os.environ.get("KISN_DRAFTER_URL", "http://127.0.0.1:18399/v1/chat/completions")
DEFAULT_DRAFTER_MODEL = os.environ.get("KISN_DRAFTER_MODEL", "mlx-community/Qwen3-30B-A3B-4bit")

PUBLIC_MODEL_ID = "KISN-v5.3-DS41-552B-Parallel-3C"
NO3C_MODEL_ID = "KISN-v5.3-DS41-552B-No3C-Arm7"
PURE_AR_MODEL_ID = "KISN-v5.3-DS41-552B-PureAR-Arm6"

# High-fidelity v5.3 defaults: ZERO routing distortion (MID_TOPK=0, CACHE_BONUS=0.0), M=768, M_DEMAND=256
DEFAULT_ARENA_CACHE_GB = os.environ.get("LLAMA_UNIT_GPU_CACHE_GB", "68")
DEFAULT_UNIT_M = os.environ.get("LLAMA_UNIT_GPU_M", "768")
DEFAULT_UNIT_M_DEMAND = os.environ.get("LLAMA_UNIT_GPU_M_DEMAND", "256")
DEFAULT_UNIT_MID_TOPK = os.environ.get("LLAMA_UNIT_GPU_MID_TOPK", "0")
DEFAULT_UNIT_CACHE_BONUS = os.environ.get("LLAMA_UNIT_GPU_CACHE_BONUS", "0.0")
DEFAULT_UNIT_TC_UNION = os.environ.get("LLAMA_UNIT_GPU_TC_UNION", "3")
DEFAULT_UBATCH_TOKENS = os.environ.get("KISN_DS41_UBATCH", "768")
DEFAULT_RS_SEQ_SNAPSHOTS = os.environ.get("KISN_DS41_RS_SEQ", "576")

# Adaptive Router & Early-Abort thresholds (explicit units)
DEFAULT_RELAX_TOPK = 5
DEFAULT_RELAX_MARGIN_LOGITS = 2.0

EARLY_CHUNK_TRIGGER_TOKENS = 96
EARLY_ABORT_MIN_VALID_PCT = 86.0
EARLY_ABORT_MAX_SEVERE_COUNT = 5

BRANCH1_MIN_VALID_PCT = 90.0
BRANCH1_MAX_SEVERE_BASE_COUNT = 4
BRANCH1_MAX_SEVERE_RATIO = 0.03
BRANCH2_MIN_VALID_PCT = 88.0
BRANCH2_MAX_CRITICAL_COUNT = 1
BRANCH2_MAX_SEVERE_WRINKLES = 5
BRANCH3B_MIN_PREFIX_VALID_PCT = 92.0

DRAFT_MAX_TOKENS_CAP = 512
HTTP_TIMEOUT_SECONDS = 300
ENGINE_CMD_TIMEOUT_SECONDS = 900
DEFAULT_CONTEXT_TOKENS = "8192"


class EngineVerificationError(RuntimeError):
    """Fail-closed exception raised on any verification, AR, or transport failure."""


def escape_tab_field(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\r", "\\r").replace("\n", "\\n")


def format_ds41_official_prompt(system_prompt: str, user_prompt: str, enable_thinking: bool = False) -> str:
    """Bit-identical to DeepSeek-V4.1-Flash-1017 GGUF Jinja chat_template (thinking=false or true)."""
    clean_sys = system_prompt.replace("/no_think", "").strip()
    suffix = "<think>" if enable_thinking else "</think>"
    return f"<｜begin▁of▁sentence｜>{clean_sys}<｜User｜>{user_prompt}<｜Assistant｜>{suffix}"


def format_ds41_official_nothink_prompt(system_prompt: str, user_prompt: str) -> str:
    """Bit-identical to DeepSeek-V4.1-Flash-1017 GGUF Jinja chat_template with thinking=false."""
    return format_ds41_official_prompt(system_prompt, user_prompt, enable_thinking=False)


def compute_branch1_severe_ceiling(n_draft_tokens: int) -> int:
    return max(BRANCH1_MAX_SEVERE_BASE_COUNT, int(n_draft_tokens * BRANCH1_MAX_SEVERE_RATIO))


class StreamingDrafterJob:
    """Streams tokens from Mac MLX in a background thread, supporting early chunk trigger & early abort."""

    def __init__(
        self,
        drafter_url: str,
        drafter_model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        chunk0_trigger_tokens: int,
    ) -> None:
        self._url = drafter_url
        self._model = drafter_model
        self._messages = messages
        self._max_tokens = max_tokens
        self._trigger = chunk0_trigger_tokens

        self._lock = threading.Lock()
        self.chunk0_ready = threading.Event()
        self.done_event = threading.Event()
        self.cancel_event = threading.Event()

        self._pieces: list[str] = []
        self.chunk0_piece_count = 0
        self.finish_reason = "stop"
        self.error: Exception | None = None
        self.t_start = time.perf_counter()
        self.t_chunk0 = 0.0
        self.t_end = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        payload = {
            "model": self._model,
            "messages": self._messages,
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
            "stream": True,
        }
        req = urllib.request.Request(
            self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
                for raw_line in resp:
                    if self.cancel_event.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    delta = ch.get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    fin = ch.get("finish_reason")
                    if fin:
                        self.finish_reason = str(fin)
                    if tok:
                        with self._lock:
                            self._pieces.append(tok)
                            if not self.chunk0_ready.is_set() and len(self._pieces) >= self._trigger:
                                self.chunk0_piece_count = len(self._pieces)
                                self.t_chunk0 = time.perf_counter()
                                self.chunk0_ready.set()
        except Exception as exc:  # noqa: BLE001
            if not self.cancel_event.is_set():
                self.error = exc
        finally:
            self.t_end = time.perf_counter()
            with self._lock:
                if not self.chunk0_ready.is_set():
                    self.chunk0_piece_count = len(self._pieces)
                    self.t_chunk0 = self.t_end
                    self.chunk0_ready.set()
            self.done_event.set()

    def get_chunk0_text(self) -> tuple[str, int, bool]:
        self.chunk0_ready.wait(timeout=HTTP_TIMEOUT_SECONDS)
        if self.error is not None:
            raise EngineVerificationError(f"Drafter stream failed: {self.error}")
        with self._lock:
            n0 = self.chunk0_piece_count
            txt0 = "".join(self._pieces[:n0])
        return txt0, n0, self.done_event.is_set()

    def get_rest_text(self, start_idx: int) -> tuple[str, str]:
        self.done_event.wait(timeout=HTTP_TIMEOUT_SECONDS)
        if self.error is not None:
            raise EngineVerificationError(f"Drafter stream failed: {self.error}")
        with self._lock:
            rest = "".join(self._pieces[start_idx:])
            full = "".join(self._pieces)
        return rest, full

    def abort(self) -> None:
        self.cancel_event.set()


def post_drafter_oneshot(
    drafter_url: str,
    drafter_model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
) -> tuple[str, str, float]:
    """One-shot drafter call used for Branch 2 local repair."""
    payload = {
        "model": drafter_model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        drafter_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    finish_reason = str(choice.get("finish_reason") or "stop")
    return text, finish_reason, elapsed_s


class Ds41AdaptiveV53Worker:
    """Single-process 552B/748.49B worker with select-timeout I/O, parallel prefill & incremental verify."""

    def __init__(
        self,
        cache_gb: str,
        unit_m: str,
        unit_m_demand: str,
        mid_topk: str,
        cache_bonus: str,
        stderr_log: Path,
    ) -> None:
        self._cache_gb = cache_gb
        self._unit_m = unit_m
        self._unit_m_demand = unit_m_demand
        self._mid_topk = mid_topk
        self._cache_bonus = cache_bonus
        self._stderr_log = stderr_log
        self.pipeline_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_f = None
        self.kv_check_result: dict[str, Any] = {}
        self._start_process()

    def _read_line_with_timeout(self, timeout_s: float) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], timeout_s)
        if not ready:
            raise EngineVerificationError(f"ds41_crossword_v53 timed out after {timeout_s:.0f}s")
        line = self._proc.stdout.readline()
        if not line:
            raise EngineVerificationError("ds41_crossword_v53 closed stdout unexpectedly")
        return line.strip()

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
        env["LLAMA_UNIT_GPU_M"] = self._unit_m
        env["LLAMA_UNIT_GPU_M_DEMAND"] = self._unit_m_demand
        env["LLAMA_UNIT_GPU_W_DEMAND"] = "0" if int(self._unit_m_demand) >= int(self._unit_m) else "1"
        env["LLAMA_UNIT_GPU_M_MIN"] = "64" if int(self._unit_m_demand) < int(self._unit_m) else self._unit_m
        env["LLAMA_UNIT_GPU_M_DEMAND_PREFILL"] = "1" if int(self._unit_m_demand) < int(self._unit_m) else "0"
        env["LLAMA_UNIT_GPU_MID_TOPK"] = self._mid_topk
        env["LLAMA_UNIT_GPU_MID_START"] = "6"
        env["LLAMA_UNIT_GPU_MID_END"] = "34"
        env["LLAMA_UNIT_GPU_CACHE_BONUS"] = self._cache_bonus
        env["LLAMA_UNIT_GPU_TC_UNION"] = DEFAULT_UNIT_TC_UNION
        env["LLAMA_UNIT_GPU_TC_UNION_MIN_T"] = "16"
        env["LLAMA_UNIT_GPU_RANK"] = "64"
        env["LLAMA_UNIT_GPU_PROJ_DP4A"] = "1"
        env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
        env["LLAMA_UNIT_GPU_PF_EXPERTS"] = "0"
        env["LLAMA_UNIT_GPU_REPORT"] = "512"
        env["LLAMA_ENGRAM_DIRECT"] = "1"
        env["LLAMA_ENGRAM_CACHE_MB"] = "256"
        env["GGML_CUDA_GRAPH_SEGMENTS"] = "0"

        self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_f = self._stderr_log.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [
                str(DS41_V53_BIN),
                "-m", str(DS41_MODEL),
                "-c", DEFAULT_CONTEXT_TOKENS,
                "-b", "2048",
                "-ub", DEFAULT_UBATCH_TOKENS,
                "--rs-seq", DEFAULT_RS_SEQ_SNAPSHOTS,
                "-ngl", "99",
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_f,
            text=True,
            bufsize=1,
        )
        ready = self._read_line_with_timeout(600.0)
        if '"ready":true' not in ready:
            raise RuntimeError(f"ds41_crossword_v53 failed to start: {ready!r}")
        print(
            f"[DS41_V53_PROXY] Engine READY (CACHE_GB={self._cache_gb}, M={self._unit_m}, "
            f"M_DEMAND={self._unit_m_demand}, MID_TOPK={self._mid_topk}, CACHE_BONUS={self._cache_bonus}, "
            f"TC_UNION={DEFAULT_UNIT_TC_UNION}, ub={DEFAULT_UBATCH_TOKENS}, rs_seq={DEFAULT_RS_SEQ_SNAPSHOTS}): {ready}",
            flush=True,
        )
        t_w0 = time.perf_counter()
        self.kv_check_result = self._send_cmd_unlocked("CHECK_KV_REUSE_EXTENDED\t0\t0\t0\n", timeout_s=600.0)
        print(
            f"[DS41_V53_PROXY] Arena warmup + 5-case Extended KV/CSA gate done in "
            f"{time.perf_counter() - t_w0:.1f}s: {json.dumps(self.kv_check_result)}",
            flush=True,
        )

    def _send_cmd_unlocked(self, cmd_line: str, timeout_s: float = ENGINE_CMD_TIMEOUT_SECONDS) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        if self._proc.poll() is not None:
            raise EngineVerificationError("ds41_crossword_v53 process exited unexpectedly")
        self._proc.stdin.write(cmd_line)
        self._proc.stdin.flush()
        raw = self._read_line_with_timeout(timeout_s)
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise EngineVerificationError(f"Invalid non-dict response from engine: {raw[:120]}")
        return obj

    def prefill_prompt_unlocked(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        ds_prompt = format_ds41_official_nothink_prompt(system_prompt, user_prompt)
        return self._send_cmd_unlocked(f"PREFILL_PROMPT\t0\t{escape_tab_field(ds_prompt)}\t0\n")

    def verify_chunk_unlocked(self, chunk_text: str) -> dict[str, Any]:
        return self._send_cmd_unlocked(
            f"VERIFY_CHUNK\t{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t{escape_tab_field(chunk_text)}\n"
        )

    def verify_board_unlocked(self, system_prompt: str, user_prompt: str, draft_text: str) -> dict[str, Any]:
        ds_prompt = format_ds41_official_nothink_prompt(system_prompt, user_prompt)
        return self._send_cmd_unlocked(
            f"{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t"
            f"{escape_tab_field(ds_prompt)}\t{escape_tab_field(draft_text)}\n"
        )

    def generate_ar_from_verify_unlocked(self, max_tokens: int, keep_draft_tokens: int) -> dict[str, Any]:
        return self._send_cmd_unlocked(f"AR_FROM_VERIFY\t{int(max_tokens)}\t{int(keep_draft_tokens)}\t0\n")

    def generate_clean_ar_unlocked(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        keep_prefix: str = "",
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        ds_prompt = format_ds41_official_prompt(system_prompt, user_prompt, enable_thinking=enable_thinking)
        return self._send_cmd_unlocked(
            f"AR\t{int(max_tokens)}\t{escape_tab_field(ds_prompt)}\t{escape_tab_field(keep_prefix)}\n"
        )


def extract_system_and_user(messages: list[dict[str, Any]]) -> tuple[str, str]:
    sys_parts: list[str] = []
    user_parts: list[str] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if role == "system":
            sys_parts.append(content.strip())
        elif role == "user":
            user_parts.append(content.strip())
    sys_text = "\n".join(sys_parts) if sys_parts else "Give a clear, accurate, concise answer."
    user_text = "\n\n".join(user_parts) if user_parts else ""
    return sys_text, user_text


def run_pure_ar_arm6(
    engine: Ds41AdaptiveV53Worker,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
    enable_thinking: bool = False,
) -> tuple[str, str, str, dict[str, Any]]:
    t0 = time.perf_counter()
    sys_text, user_text = extract_system_and_user(messages)
    ar_cap = max(1, int(req_max_tokens))
    with engine.pipeline_lock:
        ar_res = engine.generate_clean_ar_unlocked(
            sys_text, user_text, max_tokens=ar_cap, keep_prefix="", enable_thinking=enable_thinking
        )
    if "error" in ar_res:
        raise EngineVerificationError(f"Pure AR Arm6 error: {ar_res}")
    e2e_s = time.perf_counter() - t0
    raw_text = str(ar_res.get("text") or "").strip()
    reasoning_text = ""
    thinking_closed = not enable_thinking
    if enable_thinking:
        if "</think>" in raw_text:
            r_part, c_part = raw_text.split("</think>", 1)
            reasoning_text = r_part.strip()
            text = c_part.strip()
            thinking_closed = True
        else:
            reasoning_text = raw_text
            text = ""
            thinking_closed = False
    else:
        text = raw_text
    n_gen = int(ar_res.get("n_gen") or 0)
    hit_eog = bool(ar_res.get("hit_eog"))
    finish_reason = "stop" if hit_eog else "length"
    meta = {
        "version": "v5.3",
        "mode": "PURE_AR_ARM6_THINK" if enable_thinking else "PURE_AR_ARM6",
        "enable_thinking": enable_thinking,
        "thinking_closed": thinking_closed,
        "n_prompt": int(ar_res.get("n_prompt") or 0),
        "final_toks": n_gen,
        "prefill_s": round(float(ar_res.get("prefill_seconds") or 0.0), 3),
        "ar_gen_s": round(float(ar_res.get("gen_seconds") or 0.0), 3),
        "ar_decode_tps": round(float(ar_res.get("ar_tok_per_sec") or 0.0), 2),
        "ar_tps": round(float(ar_res.get("ar_tok_per_sec") or 0.0), 2),
        "ar_hit_eog": hit_eog,
        "finish_reason": finish_reason,
        "e2e_s": round(e2e_s, 3),
        "e2e_tps": round(n_gen / max(0.05, e2e_s), 2),
    }
    return text, reasoning_text, finish_reason, meta


def run_adaptive_v53_pipeline(
    engine: Ds41AdaptiveV53Worker,
    drafter_url: str,
    drafter_model: str,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
    allow_branch_3c: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    t0 = time.perf_counter()
    sys_text, user_text = extract_system_and_user(messages)
    total_budget = max(1, int(req_max_tokens))
    draft_cap = min(DRAFT_MAX_TOKENS_CAP, total_budget)

    drafter_sys = sys_text if "/no_think" in sys_text else f"{sys_text} /no_think"
    draft_msgs = [
        {"role": "system", "content": drafter_sys},
        {"role": "user", "content": user_text},
    ]

    with engine.pipeline_lock:
        # ---- Stage 1: TRUE HETEROGENEOUS PARALLELISM (Mac MLX SSE + GB10 PREFILL_PROMPT) ----
        draft_job = StreamingDrafterJob(
            drafter_url, drafter_model, draft_msgs, max_tokens=draft_cap,
            chunk0_trigger_tokens=EARLY_CHUNK_TRIGGER_TOKENS,
        )
        t_pre0 = time.perf_counter()
        pre_res = engine.prefill_prompt_unlocked(sys_text, user_text)
        prompt_prefill_s = time.perf_counter() - t_pre0
        if "error" in pre_res:
            draft_job.abort()
            raise EngineVerificationError(f"PREFILL_PROMPT failed: {pre_res}")

        # Wait for chunk0 (~96 tok or full short draft)
        chunk0_text, n0_pieces, stream_done_at_c0 = draft_job.get_chunk0_text()
        if not chunk0_text.strip():
            draft_job.abort()
            raise EngineVerificationError("Drafter returned empty text")

        # Verify chunk0 incrementally on top of already-prefilled prompt KV!
        ev = engine.verify_chunk_unlocked(chunk0_text)
        if "error" in ev:
            draft_job.abort()
            raise EngineVerificationError(f"Chunk-0 verify failed: {ev}")

        verify_s = float(ev.get("pass_seconds") or 0.0)
        verify_tot_tps = float(ev.get("total_tok_per_sec") or 0.0)
        verify_draft_tps = float(ev.get("draft_tok_per_sec") or 0.0)

        n_d_c0 = int(ev.get("n_draft") or 0)
        valid_c0 = 100.0 * int(ev.get("valid_count") or 0) / max(1, n_d_c0)
        crit_c0 = int(ev.get("critical_count") or 0)
        sev_c0 = int(ev.get("severe_count") or 0)

        early_aborted = False
        draft_text = chunk0_text
        if (not stream_done_at_c0) and (
            crit_c0 > 0 or valid_c0 < EARLY_ABORT_MIN_VALID_PCT or sev_c0 >= EARLY_ABORT_MAX_SEVERE_COUNT
        ):
            # ---- Stage 2A: EARLY ABORT! Stop wasting 10-20s drafting 400 dead tokens! ----
            early_aborted = True
            draft_job.abort()
            draft_truncated = False
        elif not stream_done_at_c0:
            # ---- Stage 2B: Chunk 0 clean -> let Mac finish suffix (already streaming in parallel!) ----
            rest_text, full_text = draft_job.get_rest_text(n0_pieces)
            draft_text = full_text.strip()
            draft_truncated = (draft_job.finish_reason == "length")
            if rest_text:
                ev_rest = engine.verify_chunk_unlocked(rest_text)
                if "error" in ev_rest:
                    raise EngineVerificationError(f"Chunk-1 verify failed: {ev_rest}")
                ev = ev_rest
                verify_s += float(ev.get("pass_seconds") or 0.0)
                verify_tot_tps = float(ev.get("total_tok_per_sec") or verify_tot_tps)
                verify_draft_tps = float(ev.get("draft_tok_per_sec") or verify_draft_tps)
        else:
            draft_text = chunk0_text.strip()
            draft_truncated = (draft_job.finish_reason == "length")

        draft_s = (draft_job.t_end if draft_job.t_end > 0 else time.perf_counter()) - draft_job.t_start
        n_d1 = int(ev.get("n_draft") or 0)
        valid_pct1 = 100.0 * int(ev.get("valid_count") or 0) / max(1, n_d1)
        severe1 = int(ev.get("severe_count") or 0)
        crit_cnt1 = int(ev.get("critical_count") or 0)
        worst_crit1 = ev.get("worst_critical")
        sev_cap1 = compute_branch1_severe_ceiling(n_d1)
        safe_pref_toks = int(ev.get("safe_prefix_tokens") or 0) if allow_branch_3c else 0
        safe_pref_valid = float(ev.get("safe_prefix_valid_pct") or 0.0)
        safe_pref_text = str(ev.get("safe_prefix_text") or "")

        final_text = draft_text
        final_finish_reason = "length" if draft_truncated else "stop"
        branch = "BRANCH_1_ADOPT"
        reason = "clean_pass1"
        patches: list[str] = []
        rounds_used = 1
        ar_info: dict[str, Any] = {}
        final_valid_pct = valid_pct1
        final_toks = n_d1
        kept_prefix_toks = 0
        kept_prefix_text = ""

        # ---- Stage 3: Adaptive Decision Router ----
        if early_aborted:
            if allow_branch_3c and safe_pref_toks > 0:
                branch = "BRANCH_3C_PARTIAL_AR"
                kept_prefix_toks = safe_pref_toks
                kept_prefix_text = safe_pref_text
                reason = f"early_abort_partial_ar(c0={n_d_c0}t,keep={safe_pref_toks}t,pvalid={safe_pref_valid:.1f}%)"
            else:
                branch = "BRANCH_3A_FULL_AR"
                kept_prefix_toks = 0
                reason = f"early_abort_full_ar(c0={n_d_c0}t,valid={valid_c0:.1f}%,crit={crit_c0},sev={sev_c0})"
        elif (
            not draft_truncated
            and valid_pct1 >= BRANCH1_MIN_VALID_PCT
            and crit_cnt1 == 0
            and severe1 <= sev_cap1
        ):
            branch = "BRANCH_1_ADOPT"
            reason = f"valid={valid_pct1:.1f}%,crit=0,sev={severe1}<={sev_cap1}"
        elif (
            not draft_truncated
            and valid_pct1 >= BRANCH2_MIN_VALID_PCT
            and 1 <= crit_cnt1 <= BRANCH2_MAX_CRITICAL_COUNT
            and severe1 <= BRANCH2_MAX_SEVERE_WRINKLES
            and worst_crit1 is not None
        ):
            dp = str(worst_crit1.get("draft_piece") or "")
            tp = str(worst_crit1.get("top1_piece") or "")
            margin = float(worst_crit1.get("margin", 0.0))
            patches.append(f"`{dp}`→`{tp}` (m={margin:.1f})")
            patched_text, patch_fin, rep_s = post_drafter_oneshot(
                drafter_url,
                drafter_model,
                [
                    {
                        "role": "system",
                        "content": "Fix ONLY the flagged mistake and dependent values. Output ONLY the complete corrected answer. /no_think",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question:\n{user_text}\n\nCurrent draft:\n{draft_text}\n\n"
                            f"552B verifier flagged `{dp}` (prefers `{tp}`, logit margin={margin:.2f})."
                        ),
                    },
                ],
                max_tokens=draft_cap,
            )
            draft_s += rep_s
            rounds_used = 2
            ev2 = engine.verify_board_unlocked(sys_text, user_text, patched_text)
            if "error" in ev2:
                raise EngineVerificationError(f"Pass-2 verify failed: {ev2}")
            verify_s += float(ev2.get("pass_seconds") or 0.0)
            verify_tot_tps = float(ev2.get("total_tok_per_sec") or verify_tot_tps)
            verify_draft_tps = float(ev2.get("draft_tok_per_sec") or verify_draft_tps)
            n_d2 = int(ev2.get("n_draft") or 0)
            valid_pct2 = 100.0 * int(ev2.get("valid_count") or 0) / max(1, n_d2)
            severe2 = int(ev2.get("severe_count") or 0)
            crit_cnt2 = int(ev2.get("critical_count") or 0)
            sev_cap2 = compute_branch1_severe_ceiling(n_d2)
            safe_pref_toks2 = int(ev2.get("safe_prefix_tokens") or 0) if allow_branch_3c else 0
            safe_pref_valid2 = float(ev2.get("safe_prefix_valid_pct") or 0.0)
            safe_pref_text2 = str(ev2.get("safe_prefix_text") or "")

            if (
                patch_fin != "length"
                and valid_pct2 >= BRANCH1_MIN_VALID_PCT
                and crit_cnt2 == 0
                and severe2 <= sev_cap2
            ):
                branch = "BRANCH_2_LOCAL_PATCH"
                reason = f"patched_verified(valid={valid_pct2:.1f}%,crit=0,sev={severe2})"
                final_text = patched_text
                final_finish_reason = "stop"
                final_valid_pct = valid_pct2
                final_toks = n_d2
            elif allow_branch_3c and safe_pref_toks2 > 0:
                branch = "BRANCH_3C_PARTIAL_AR"
                kept_prefix_toks = safe_pref_toks2
                kept_prefix_text = safe_pref_text2
                reason = f"patch_unresolved_partial_ar(keep={safe_pref_toks2}/{n_d2}t,pvalid={safe_pref_valid2:.1f}%)"
            else:
                branch = "BRANCH_3A_FULL_AR"
                kept_prefix_toks = 0
                reason = f"patch_unresolved_full_ar(valid2={valid_pct2:.1f}%,crit2={crit_cnt2},sev2={severe2})"
        else:
            if (
                draft_truncated
                and valid_pct1 >= BRANCH3B_MIN_PREFIX_VALID_PCT
                and crit_cnt1 == 0
                and severe1 <= sev_cap1
            ):
                branch = "BRANCH_3B_PREFIX_CONTINUE"
                kept_prefix_toks = n_d1
                kept_prefix_text = draft_text
                reason = f"truncated_clean_prefix(keep={n_d1}t,valid={valid_pct1:.1f}%)"
            elif allow_branch_3c and safe_pref_toks > 0:
                branch = "BRANCH_3C_PARTIAL_AR"
                kept_prefix_toks = safe_pref_toks
                kept_prefix_text = safe_pref_text
                reason = (
                    f"step_prefix_rollback(keep={safe_pref_toks}/{n_d1}t,"
                    f"pvalid={safe_pref_valid:.1f}%,div_pos={ev.get('first_divergence_pos')})"
                )
            else:
                branch = "BRANCH_3A_FULL_AR"
                kept_prefix_toks = 0
                reason = (
                    f"fundamental_divergence(valid={valid_pct1:.1f}%,crit={crit_cnt1},"
                    f"sev={severe1},trunc={draft_truncated},div_pos={ev.get('first_divergence_pos')})"
                )

        # ---- Stage 4: Branch 3 Execution (KV-Reused In-Process 552B AR, Exact Output-Token Budget) ----
        if branch in ("BRANCH_3A_FULL_AR", "BRANCH_3B_PREFIX_CONTINUE", "BRANCH_3C_PARTIAL_AR"):
            rem_cap = max(1, total_budget - kept_prefix_toks)
            ar_res = engine.generate_ar_from_verify_unlocked(max_tokens=rem_cap, keep_draft_tokens=kept_prefix_toks)
            if "error" in ar_res:
                raise EngineVerificationError(f"Branch 3 AR failed: {ar_res}")
            ar_text = str(ar_res.get("text") or "")
            final_text = (kept_prefix_text + ar_text) if kept_prefix_toks > 0 else ar_text.strip()
            final_toks = kept_prefix_toks + int(ar_res.get("n_gen") or 0)
            final_finish_reason = "stop" if bool(ar_res.get("hit_eog")) else "length"
            ar_info = ar_res

    e2e_s = time.perf_counter() - t0
    e2e_tps = final_toks / max(0.05, e2e_s)

    ar_note = ""
    if ar_info:
        kv_tag = "KV-reused" if ar_info.get("kv_reused") else f"reprefill {ar_info.get('prefill_seconds', 0.0):.1f}s"
        ar_note = (
            f" | 552B AR: `{ar_info.get('n_gen', 0)} tok` (+`{kept_prefix_toks}` kept, {kv_tag}) "
            f"in `{ar_info.get('gen_seconds', 0.0):.1f}s` (`{ar_info.get('ar_tok_per_sec', 0.0):.1f} tok/s`, "
            f"fin={final_finish_reason})"
        )
    ea_note = " | EARLY-ABORT" if early_aborted else ""
    patch_note = f" | patched: {', '.join(patches)}" if patches else ""

    mode_tag = "3-Branch+3C" if allow_branch_3c else "No3C-Arm7"
    banner = (
        f"> **[KISN v5.3 Parallel {mode_tag} | 552B/748.49B DS41]** "
        f"`{branch}` (`{reason}`) | `{rounds_used}-pass {final_toks} tok` "
        f"(`{prompt_prefill_s:.2f}s` par-pre + `{verify_s:.2f}s` ver{ar_note} | "
        f"**E2E `{e2e_tps:.1f} tok/s`** (`{e2e_s:.1f}s`) | `{final_valid_pct:.1f}%` valid{ea_note}{patch_note})\n\n"
    )
    meta = {
        "version": "v5.3",
        "branch": branch,
        "allow_branch_3c": allow_branch_3c,
        "early_aborted": early_aborted,
        "reason": reason,
        "rounds": rounds_used,
        "n_draft_pass1": n_d1,
        "valid_pct_pass1": round(valid_pct1, 2),
        "critical_pass1": crit_cnt1,
        "severe_pass1": severe1,
        "severe_cap_pass1": sev_cap1,
        "first_divergence_pos": ev.get("first_divergence_pos"),
        "kept_prefix_toks": kept_prefix_toks,
        "draft_truncated": draft_truncated,
        "final_toks": final_toks,
        "finish_reason": final_finish_reason,
        "prompt_prefill_s": round(prompt_prefill_s, 3),
        "draft_s": round(draft_s, 3),
        "verify_s": round(verify_s, 3),
        "verify_draft_tps": round(verify_draft_tps, 2),
        "verify_total_tps": round(verify_tot_tps, 2),
        "kv_reused": bool(ar_info.get("kv_reused")) if ar_info else None,
        "ar_prefill_s": round(float(ar_info.get("prefill_seconds") or 0.0), 4) if ar_info else 0.0,
        "ar_n_gen": int(ar_info.get("n_gen") or 0) if ar_info else 0,
        "ar_gen_s": round(float(ar_info.get("gen_seconds") or 0.0), 3) if ar_info else 0.0,
        "ar_decode_tps": round(float(ar_info.get("ar_tok_per_sec") or 0.0), 2) if ar_info else 0.0,
        "ar_tps": round(float(ar_info.get("ar_tok_per_sec") or 0.0), 2) if ar_info else 0.0,
        "ar_hit_eog": bool(ar_info.get("hit_eog")) if ar_info else None,
        "e2e_s": round(e2e_s, 3),
        "e2e_tps": round(e2e_tps, 2),
        "patches": patches,
    }
    return banner + final_text, final_finish_reason, meta


def make_handler(engine: Ds41AdaptiveV53Worker, drafter_url: str, drafter_model: str):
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
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": "v5.3",
                        "model": PUBLIC_MODEL_ID,
                        "kv_check_ext": engine.kv_check_result,
                    },
                )
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": PUBLIC_MODEL_ID, "object": "model"},
                            {"id": NO3C_MODEL_ID, "object": "model"},
                            {"id": PURE_AR_MODEL_ID, "object": "model"},
                        ],
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in (
                "/v1/chat/completions",
                "/chat/completions",
                "/v1/no3c/chat/completions",
                "/v1/pure_ar/chat/completions",
            ):
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages") or []
                req_max_tokens = int(body.get("max_tokens") or 512)
                is_pure_ar = (self.path == "/v1/pure_ar/chat/completions") or (body.get("model") == PURE_AR_MODEL_ID)
                is_no3c = (self.path == "/v1/no3c/chat/completions") or (body.get("model") == NO3C_MODEL_ID)

                ctk = body.get("chat_template_kwargs") or {}
                enable_thinking = bool(ctk.get("enable_thinking", ctk.get("thinking", False)))
                reasoning_text = ""

                if is_pure_ar:
                    full_text, reasoning_text, finish_reason, meta = run_pure_ar_arm6(
                        engine, messages, req_max_tokens, enable_thinking=enable_thinking
                    )
                    model_used = PURE_AR_MODEL_ID
                    prompt_ms = meta["prefill_s"] * 1000.0
                else:
                    full_text, finish_reason, meta = run_adaptive_v53_pipeline(
                        engine, drafter_url, drafter_model, messages, req_max_tokens,
                        allow_branch_3c=not is_no3c,
                    )
                    model_used = NO3C_MODEL_ID if is_no3c else PUBLIC_MODEL_ID
                    prompt_ms = meta["prompt_prefill_s"] * 1000.0
            except Exception as exc:  # noqa: BLE001
                # Strict fail-closed on ALL exceptions (drafter, timeout, JSON, broken pipe, engine error)
                self._send_json(
                    503,
                    {"error": {"type": type(exc).__name__, "message": str(exc)}},
                )
                return

            msg_obj: dict[str, Any] = {"role": "assistant", "content": full_text}
            if reasoning_text:
                msg_obj["reasoning_content"] = reasoning_text
            resp = {
                "id": f"chatcmpl-v53-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_used,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"completion_tokens": meta["final_toks"]},
                "timings": {
                    "predicted_n": meta["final_toks"],
                    "predicted_per_second": meta["e2e_tps"],
                    "decode_per_second": meta.get("ar_decode_tps", 0.0),
                    "prompt_ms": prompt_ms,
                },
                "kisn_v53": meta,
            }
            self._send_json(200, resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[DS41_V53_HTTP] {fmt % args}", flush=True)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="KISNnoichigeki v5.3 Parallel Chunked Adaptive Crossword Proxy")
    ap.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    ap.add_argument("--drafter-url", default=DEFAULT_DRAFTER_URL)
    ap.add_argument("--drafter-model", default=DEFAULT_DRAFTER_MODEL)
    ap.add_argument("--cache-gb", default=DEFAULT_ARENA_CACHE_GB)
    ap.add_argument("--unit-m", default=DEFAULT_UNIT_M)
    ap.add_argument("--unit-m-demand", default=DEFAULT_UNIT_M_DEMAND)
    ap.add_argument("--mid-topk", default=DEFAULT_UNIT_MID_TOPK)
    ap.add_argument("--cache-bonus", default=DEFAULT_UNIT_CACHE_BONUS)
    ap.add_argument("--stderr-log", default="/tmp/r865_v53_adaptive/ds41_v53_engine_stderr.log")
    args = ap.parse_args()

    engine = Ds41AdaptiveV53Worker(
        cache_gb=args.cache_gb,
        unit_m=args.unit_m,
        unit_m_demand=args.unit_m_demand,
        mid_topk=args.mid_topk,
        cache_bonus=args.cache_bonus,
        stderr_log=Path(args.stderr_log),
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(engine, args.drafter_url, args.drafter_model),
    )
    print(
        f"[DS41_V53_PROXY] Listening on http://{args.host}:{args.port} -> drafter={args.drafter_url}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
