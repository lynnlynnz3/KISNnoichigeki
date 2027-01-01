#!/usr/bin/env python3
"""KISNnoichigeki V6.5.1 — Dual DGX Spark "Same-Brain Twin Spark" Testbed.

このファイルの責務 (Responsibility):
  - 2 台の NVIDIA DGX Spark (GB10, 各 128 GB Unified Memory, 200GbE / LAN 接続) を用いた
    「Same-Brain Twin Spark」構成（Spark A = 0 B SSD 2-bit H64-VQ + DSpark 高速ドラフター、
    Spark B = 100% Exact MXFP4 Batch-Union 検証機）を、追加ライブラリ不要（Python 3 標準ライブラリのみ）で
    実機計測できるコミュニティ向けテストベッドを提供する。
  - 3 つの実行モードを提供する:
      1) `--role verifier`         : Spark B 側で `ds41_crossword_v53` を常駐ラップし、
                                     HTTP JSON API（`/health`, `/v1/kisn/prefill`,
                                     `/v1/kisn/verify_chunk`, `/v1/kisn/ar_from_verify`,
                                     `/v1/kisn/clean_ar`）を公開する。
      2) `--role twin-bench`       : Spark A 側（または制御端末）から Spark A ドラフターと
                                     Spark B 検証機を並列パイプライン実行し、公式 6 プロンプトで
                                     Exact / Crossword の実測 tok/s・一致率・200GbE RTT・両ノード
                                     `Swap = 0 KiB`・完全デコード本文を JSON 保存する。
      3) `--role loopback-selftest`: 単体マシン上で決定論的モック（実 TCP/HTTP 通信）を起動し、
                                     Exact 一致・不一致ロールバック・Crossword 数値誤り拒否・
                                     世代番号（session_id）不整合拒否・完全本文保存を自動検証する。

ここでは扱わないこと (Out of Scope):
  - 未実測の 2 台速度の主張や推計値の断定（実測 JSON のみを事実として記録する）。
  - モデル重み・学習トレースの配布、および 3 台以上オンメモリ構成の Tensor Parallel 制御。
  - プライベート環境固有の IP / ホスト名 / ユーザーパスの埋め込み。

読む順番 (Reading Order for New Contributors):
  1. 定数セクション（単位付き定数・モデル固有値・テスト専用値の区別）
  2. メモリ / Swap 監視（`/proc/meminfo` の `SwapUsed` 計測）
  3. Spark B 検証エンジンラッパー（`CrosswordVerifierWorker` + `session_id` 世代保護）
  4. HTTP 検証サーバー（`VerifierHttpServer`）
  5. Spark A 並列パイプライン実行器（`run_twin_prompt` / `run_twin_benchmark`）
  6. 決定論的ループバック自己診断（`run_loopback_selftest`）
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import select
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# 1. Named Constants with Explicit Units (単位付き名前定数)
# ---------------------------------------------------------------------------

# Network / HTTP protocol defaults (tunable)
kDefaultVerifierHost = "0.0.0.0"
kDefaultVerifierPort = 18460
kDefaultDrafterUrl = "http://127.0.0.1:18420"
kDefaultVerifierUrl = "http://127.0.0.1:18460"
kHttpConnectTimeoutSeconds = 10.0
kHttpRequestTimeoutSeconds = 600.0
kEngineStartupTimeoutSeconds = 600.0
kEngineCommandTimeoutSeconds = 600.0

# Decoding / verification defaults (tunable)
kDefaultMaxTokens = 256
kDefaultChunkTokens = 48
kDefaultRelaxTopk = 5
kDefaultRelaxMarginLogits = 2.0
kStrictRelaxTopk = 1
kStrictRelaxMarginLogits = 0.0
kDefaultDrafterTemperature = 0.0
kKibPerGib = 1024.0 * 1024.0
kMsPerSecond = 1000.0
kMinElapsedSeconds = 1e-6

# DeepSeek-V4.1 official prompt framing (model-specific: DeepSeek-V4.1-Flash-1017)
kDs41BosToken = "<｜begin▁of▁sentence｜>"
kDs41UserTag = "<｜User｜>"
kDs41AssistantNothinkTag = "<｜Assistant｜></think>"

# Default ds41_crossword_v53 launch settings (device-specific: 128 GB GB10 Spark B)
kDefaultContextTokens = 4096
kDefaultBatchTokens = 2048
kDefaultUbatchTokens = 768
kDefaultRecurrentSnapshots = 576
kDefaultGpuLayers = 99
kDefaultUnitCacheGib = 44
kDefaultUnitM = 2304
kDefaultUnitMDemand = 2304
kDefaultMidTopk = 8
kDefaultCacheBonus = 0.0

# Self-test constants (test-only assumptions; NOT real 552B speed measurements)
kSelftestChunkTokens = 4
kSelftestMaxTokens = 16
kSelftestPromptCount = 3

# Official 6-prompt evaluation set (matches KISNnoichigeki V6.5.1 single-Spark benchmark)
kOfficialPrompts: tuple[dict[str, str], ...] = (
    {
        "id": "jp_arith",
        "system": "",
        "user": (
            "ある店ではリンゴを1個120円、ミカンを1個80円で売っています。"
            "リンゴとミカンを合わせて15個買い、合計金額は1480円でした。"
            "リンゴとミカンはそれぞれ何個買いましたか？途中計算も簡潔に示してください。"
        ),
    },
    {
        "id": "python_code",
        "system": "",
        "user": (
            "Write a concise Python function `is_prime(n: int) -> bool` "
            "using 6k±1 trial division and briefly explain its time complexity."
        ),
    },
    {
        "id": "math_proof",
        "system": "",
        "user": "Prove concisely why the square root of 2 is irrational.",
    },
    {
        "id": "gsm8k_word",
        "system": "",
        "user": (
            "A train travels 180 km in 2 hours and 15 minutes. "
            "What is its average speed in km/h? Show steps concisely."
        ),
    },
    {
        "id": "en_science",
        "system": "",
        "user": (
            "Explain in 3 concise bullet points why water boils at a lower "
            "temperature on top of Mount Fuji than at sea level."
        ),
    },
    {
        "id": "jp_logic",
        "system": "",
        "user": (
            "A、B、Cの3人がいます。Aは「Bは嘘つきだ」と言い、"
            "Bは「Cは嘘つきだ」と言い、Cは「AとBは両方とも嘘つきだ」と言いました。"
            "正直者と嘘つきが誰か論理的に求めてください。"
        ),
    },
)


# ---------------------------------------------------------------------------
# 2. Memory & Swap Telemetry Helpers (メモリ・Swap=0 KiB 監視)
# ---------------------------------------------------------------------------

def read_local_memory_telemetry() -> dict[str, Any]:
    """Read local RAM and Swap usage; Linux uses `/proc/meminfo` for exact KiB swap checks.

    入力: なし
    出力: `platform`, `mem_total_gib`, `mem_available_gib`, `swap_total_kib`, `swap_used_kib`
    失敗時: 非 Linux 環境（開発機 macOS 等）では `swap_used_kib = None` として明示的に返す。
    """
    meminfo_path = Path("/proc/meminfo")
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "mem_total_gib": None,
        "mem_available_gib": None,
        "swap_total_kib": None,
        "swap_used_kib": None,
    }
    if not meminfo_path.exists():
        return info

    values_kib: dict[str, int] = {}
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            key = parts[0][:-1]
            try:
                values_kib[key] = int(parts[1])
            except ValueError:
                continue

    if "MemTotal" in values_kib:
        info["mem_total_gib"] = round(values_kib["MemTotal"] / kKibPerGib, 2)
    if "MemAvailable" in values_kib:
        info["mem_available_gib"] = round(values_kib["MemAvailable"] / kKibPerGib, 2)
    if "SwapTotal" in values_kib and "SwapFree" in values_kib:
        swap_total_kib = values_kib["SwapTotal"]
        swap_used_kib = max(0, swap_total_kib - values_kib["SwapFree"])
        info["swap_total_kib"] = swap_total_kib
        info["swap_used_kib"] = swap_used_kib
    return info


def format_ds41_prompt(system_text: str, user_text: str) -> str:
    """Format a prompt in DeepSeek-V4.1 official non-thinking framing."""
    return f"{kDs41BosToken}{system_text}{kDs41UserTag}{user_text}{kDs41AssistantNothinkTag}"


def escape_tab_field(text: str) -> str:
    """Escape tabs and newlines for `ds41_crossword_v53` single-line TSV stdin protocol."""
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def http_json_request(
    url: str,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> tuple[dict[str, Any], float]:
    """Send a JSON HTTP GET/POST request and return `(parsed_json, round_trip_ms)`.

    失敗時: HTTP 異常または JSON デコード失敗時に `RuntimeError` を送出する。
    """
    t0 = time.perf_counter()
    if payload is None:
        req = urllib.request.Request(url=url, method="GET")
    else:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed for {url}: {exc}") from exc

    rtt_ms = (time.perf_counter() - t0) * kMsPerSecond
    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed, rtt_ms


# ---------------------------------------------------------------------------
# 3. Spark B Verifier Worker Interface & Subprocess Wrapper (検証機側ワーカー)
# ---------------------------------------------------------------------------

class StaleSessionError(RuntimeError):
    """Raised when a verify/AR call references an outdated generation `session_id`."""


class VerifierBackendProtocol:
    """Abstract interface shared by the real `ds41_crossword_v53` worker and mock self-test worker.

    所有権と同期 (Ownership & Synchronization):
      - 検証機の KV キャッシュは単一セッションのみ保持するため、各実装は内部ロック (`_lock`) で
        `prefill` -> `verify_chunk` -> `ar_from_verify` の直列性を保護する。
      - `session_id` 世代番号により、古いリクエストの遅延到着が別プロンプトの KV キャッシュへ
        誤って追記される事故（stale generation corruption）を防止する。
    """

    def health(self) -> dict[str, Any]:
        raise NotImplementedError

    def prefill(self, prompt_text: str) -> dict[str, Any]:
        raise NotImplementedError

    def verify_chunk(
        self,
        session_id: int,
        chunk_text: str,
        relax_topk: int,
        relax_margin_logits: float,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def ar_from_verify(
        self,
        session_id: int,
        max_tokens: int,
        keep_draft_tokens: int,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def clean_ar(self, prompt_text: str, max_tokens: int) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class VerifierLaunchConfig:
    """Configuration for launching `ds41_crossword_v53` on Spark B."""

    crossword_bin: Path
    lib_dir: Path
    model_gguf: Path
    pack_dir: Path
    sketch_dir: Path
    core_bin: Path
    cache_gib: int = kDefaultUnitCacheGib
    unit_m: int = kDefaultUnitM
    unit_m_demand: int = kDefaultUnitMDemand
    mid_topk: int = kDefaultMidTopk
    cache_bonus: float = kDefaultCacheBonus
    context_tokens: int = kDefaultContextTokens
    batch_tokens: int = kDefaultBatchTokens
    ubatch_tokens: int = kDefaultUbatchTokens
    rs_seq_snapshots: int = kDefaultRecurrentSnapshots
    gpu_layers: int = kDefaultGpuLayers


class CrosswordVerifierWorker(VerifierBackendProtocol):
    """Wraps the verified `ds41_crossword_v53` C++ Batch-Union binary behind a session-guarded API."""

    def __init__(self, config: VerifierLaunchConfig) -> None:
        self._config = config
        # 単一プロセス KV キャッシュの排他制御ロック。並列 HTTP リクエストの混在を防ぐ。
        self._lock = threading.Lock()
        # 世代番号 (`session_id`): `prefill` ごとに単調増加し、古いチャンク到着を拒否する。
        self._active_session_id = 0
        self._proc: subprocess.Popen[str] | None = None
        self._kv_check_result: dict[str, Any] = {}
        self._start_process()

    def _read_line_with_timeout(self, timeout_seconds: float) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], timeout_seconds)
        if not ready:
            raise RuntimeError(f"ds41_crossword_v53 timed out after {timeout_seconds:.1f}s")
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("ds41_crossword_v53 exited unexpectedly (EOF on stdout)")
        return line.strip()

    def _send_cmd_locked(self, cmd_line: str, timeout_seconds: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        if self._proc.poll() is not None:
            raise RuntimeError(f"ds41_crossword_v53 is not running (rc={self._proc.returncode})")
        self._proc.stdin.write(cmd_line)
        self._proc.stdin.flush()
        raw = self._read_line_with_timeout(timeout_seconds)
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise RuntimeError(f"Expected JSON dict from ds41_crossword_v53, got: {raw[:120]}")
        return obj

    def _start_process(self) -> None:
        cfg = self._config
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["LD_LIBRARY_PATH"] = f"{cfg.lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        env["LLAMA_UNIT_GPU"] = "1"
        env["LLAMA_UNIT_GPU_PREFILL"] = "1"
        env["LLAMA_UNIT_GPU_PACK"] = str(cfg.pack_dir)
        env["LLAMA_UNIT_GPU_SKETCH"] = str(cfg.sketch_dir)
        env["LLAMA_UNIT_GPU_CORE"] = str(cfg.core_bin)
        env["LLAMA_UNIT_GPU_CACHE_GB"] = str(cfg.cache_gib)
        env["LLAMA_UNIT_GPU_M"] = str(cfg.unit_m)
        env["LLAMA_UNIT_GPU_M_DEMAND"] = str(cfg.unit_m_demand)
        env["LLAMA_UNIT_GPU_W_DEMAND"] = "0" if cfg.unit_m_demand >= cfg.unit_m else "1"
        env["LLAMA_UNIT_GPU_M_MIN"] = "64" if cfg.unit_m_demand < cfg.unit_m else str(cfg.unit_m)
        env["LLAMA_UNIT_GPU_M_DEMAND_PREFILL"] = "1" if cfg.unit_m_demand < cfg.unit_m else "0"
        env["LLAMA_UNIT_GPU_MID_TOPK"] = str(cfg.mid_topk)
        env["LLAMA_UNIT_GPU_MID_START"] = "6"
        env["LLAMA_UNIT_GPU_MID_END"] = "34"
        env["LLAMA_UNIT_GPU_CACHE_BONUS"] = str(cfg.cache_bonus)
        env["LLAMA_UNIT_GPU_TC_UNION"] = "1"
        env["LLAMA_UNIT_GPU_TC_UNION_MIN_T"] = "16"
        env["LLAMA_UNIT_GPU_RANK"] = "64"
        env["LLAMA_UNIT_GPU_PROJ_DP4A"] = "1"
        env["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "1"
        env["LLAMA_UNIT_GPU_PF_EXPERTS"] = "0"
        env["LLAMA_ENGRAM_DIRECT"] = "1"
        env["LLAMA_ENGRAM_CACHE_MB"] = "256"
        env["GGML_CUDA_GRAPH_SEGMENTS"] = "0"

        self._proc = subprocess.Popen(
            [
                str(cfg.crossword_bin),
                "-m", str(cfg.model_gguf),
                "-c", str(cfg.context_tokens),
                "-b", str(cfg.batch_tokens),
                "-ub", str(cfg.ubatch_tokens),
                "--rs-seq", str(cfg.rs_seq_snapshots),
                "-ngl", str(cfg.gpu_layers),
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        ready_line = self._read_line_with_timeout(kEngineStartupTimeoutSeconds)
        if '"ready":true' not in ready_line:
            raise RuntimeError(f"ds41_crossword_v53 failed readiness check: {ready_line!r}")
        self._kv_check_result = self._send_cmd_locked(
            "CHECK_KV_REUSE_EXTENDED\t0\t0\t0\n",
            timeout_seconds=kEngineStartupTimeoutSeconds,
        )

    def health(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            return {
                "status": "ok" if alive else "down",
                "backend": "ds41_crossword_v53",
                "active_session_id": self._active_session_id,
                "kv_reuse_check": self._kv_check_result,
                "memory": read_local_memory_telemetry(),
            }

    def prefill(self, prompt_text: str) -> dict[str, Any]:
        with self._lock:
            self._active_session_id += 1
            resp = self._send_cmd_locked(
                f"PREFILL_PROMPT\t0\t{escape_tab_field(prompt_text)}\t0\n",
                timeout_seconds=kEngineCommandTimeoutSeconds,
            )
            resp["session_id"] = self._active_session_id
            return resp

    def verify_chunk(
        self,
        session_id: int,
        chunk_text: str,
        relax_topk: int,
        relax_margin_logits: float,
    ) -> dict[str, Any]:
        with self._lock:
            if session_id != self._active_session_id:
                raise StaleSessionError(
                    f"Stale session_id={session_id}; active_session_id={self._active_session_id}"
                )
            resp = self._send_cmd_locked(
                f"VERIFY_CHUNK\t{int(relax_topk)}\t{float(relax_margin_logits):.3f}\t"
                f"{escape_tab_field(chunk_text)}\n",
                timeout_seconds=kEngineCommandTimeoutSeconds,
            )
            resp["session_id"] = self._active_session_id
            return resp

    def ar_from_verify(
        self,
        session_id: int,
        max_tokens: int,
        keep_draft_tokens: int,
    ) -> dict[str, Any]:
        with self._lock:
            if session_id != self._active_session_id:
                raise StaleSessionError(
                    f"Stale session_id={session_id}; active_session_id={self._active_session_id}"
                )
            resp = self._send_cmd_locked(
                f"AR_FROM_VERIFY\t{int(max_tokens)}\t{int(keep_draft_tokens)}\t0\n",
                timeout_seconds=kEngineCommandTimeoutSeconds,
            )
            resp["session_id"] = self._active_session_id
            return resp

    def clean_ar(self, prompt_text: str, max_tokens: int) -> dict[str, Any]:
        with self._lock:
            # AR コマンドは KV キャッシュを初期化するため、既存検証セッション世代を無効化する。
            # `ds41_crossword_v53.cpp` の正規プロトコル: `AR\t<max_tokens>\t<prompt>\t<keep_prefix>\n`
            self._active_session_id += 1
            return self._send_cmd_locked(
                f"AR\t{int(max_tokens)}\t{escape_tab_field(prompt_text)}\t\n",
                timeout_seconds=kEngineCommandTimeoutSeconds,
            )

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            self._proc = None


# ---------------------------------------------------------------------------
# 4. Spark B HTTP Verifier Server (検証機 HTTP サーバー)
# ---------------------------------------------------------------------------

def build_verifier_http_server(
    host: str,
    port: int,
    worker: VerifierBackendProtocol,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP server exposing the Twin Spark verifier protocol."""

    class VerifierRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def _write_json(self, status_code: HTTPStatus, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            if self.path == "/health":
                self._write_json(HTTPStatus.OK, worker.health())
                return
            self._write_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json_body()
                if self.path == "/v1/kisn/prefill":
                    resp = worker.prefill(str(body.get("prompt", "")))
                    self._write_json(HTTPStatus.OK, resp)
                    return
                if self.path == "/v1/kisn/verify_chunk":
                    resp = worker.verify_chunk(
                        session_id=int(body["session_id"]),
                        chunk_text=str(body.get("chunk_text", "")),
                        relax_topk=int(body.get("relax_topk", kDefaultRelaxTopk)),
                        relax_margin_logits=float(
                            body.get("relax_margin_logits", kDefaultRelaxMarginLogits)
                        ),
                    )
                    self._write_json(HTTPStatus.OK, resp)
                    return
                if self.path == "/v1/kisn/ar_from_verify":
                    resp = worker.ar_from_verify(
                        session_id=int(body["session_id"]),
                        max_tokens=int(body.get("max_tokens", kDefaultMaxTokens)),
                        keep_draft_tokens=int(body.get("keep_draft_tokens", 0)),
                    )
                    self._write_json(HTTPStatus.OK, resp)
                    return
                if self.path == "/v1/kisn/clean_ar":
                    resp = worker.clean_ar(
                        prompt_text=str(body.get("prompt", "")),
                        max_tokens=int(body.get("max_tokens", kDefaultMaxTokens)),
                    )
                    self._write_json(HTTPStatus.OK, resp)
                    return
                self._write_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})
            except StaleSessionError as exc:
                self._write_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": "stale_session"})
            except Exception as exc:  # noqa: BLE001
                self._write_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), VerifierRequestHandler)


# ---------------------------------------------------------------------------
# 5. Spark A Twin Pipeline Client & Benchmark Runner (並列ドラフト＋検証実行)
# ---------------------------------------------------------------------------

def request_drafter_chunk(
    drafter_base_url: str,
    prompt_with_prefix: str,
    chunk_tokens: int,
) -> dict[str, Any]:
    """Request one deterministic K-token candidate chunk from Spark A `llama-server /completion`."""
    payload = {
        "prompt": prompt_with_prefix,
        "n_predict": int(chunk_tokens),
        "temperature": kDefaultDrafterTemperature,
        "top_k": 1,
        "cache_prompt": True,
        "stream": False,
    }
    resp, rtt_ms = http_json_request(
        f"{drafter_base_url.rstrip('/')}/completion",
        payload=payload,
        timeout_seconds=kHttpRequestTimeoutSeconds,
    )
    content = str(resp.get("content", ""))
    tokens_predicted = int(
        resp.get("tokens_predicted")
        or (resp.get("timings") or {}).get("predicted_n")
        or 0
    )
    stopped_eos = bool(
        resp.get("stopped_eos")
        or resp.get("stopped_word")
        or resp.get("stop_type") in ("eos", "word")
    )
    return {
        "content": content,
        "tokens_predicted": tokens_predicted,
        "stopped_eos": stopped_eos,
        "rtt_ms": rtt_ms,
        "raw_timings": resp.get("timings") or {},
    }


def run_twin_prompt(
    prompt_spec: dict[str, str],
    drafter_base_url: str,
    verifier_base_url: str,
    verify_mode: str,
    max_tokens: int,
    chunk_tokens: int,
    relax_topk: int,
    relax_margin_logits: float,
) -> dict[str, Any]:
    """Execute one prompt across Spark A (drafter) and Spark B (Batch-Union verifier).

    パイプラインの並列性 (Parallelism Invariant):
      - Stage 0: Spark B の `PREFILL_PROMPT` と Spark A の第 1 チャンク生成を同時実行する。
      - Stage i: Spark B がチャンク i を 1 パス Batch-Union 検証している間、
                 Spark A は次チャンク (i+1) を先行生成する（不一致が出れば Spark A の先行結果を破棄し、
                 Spark B のロールバック済み `AR_FROM_VERIFY` に安全切替する）。
      - 厳格モード (`verify_mode == "exact"`): 1 トークンでも Exact 不一致が起きた時点で
        `keep_draft_tokens = first_exact_mismatch` へ巻き戻し、Exact Verifier 本体の続き生成へ切り替える。
        これにより 100% Exact Verifier 出力契約を守る。
      - Crossword モード (`verify_mode == "crossword"`): 数値/致命的誤り (`critical_count > 0`) または
        重大クラスタ (`first_severe_cluster_pos >= 0`) が出た場合のみ `safe_prefix_tokens` へ巻き戻し、
        安全な言い換え差分は 1 パスで通過させる。
    """
    prompt_text = format_ds41_prompt(prompt_spec["system"], prompt_spec["user"])
    eff_topk = kStrictRelaxTopk if verify_mode == "exact" else relax_topk
    eff_margin = kStrictRelaxMarginLogits if verify_mode == "exact" else relax_margin_logits

    t_start = time.perf_counter()
    network_rtts_ms: list[float] = []
    round_logs: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        # Stage 0: Spark B プロンプト prefill と Spark A チャンク 0 ドラフトを並列実行
        fut_prefill = pool.submit(
            http_json_request,
            f"{verifier_base_url.rstrip('/')}/v1/kisn/prefill",
            {"prompt": prompt_text},
            kHttpRequestTimeoutSeconds,
        )
        fut_chunk = pool.submit(
            request_drafter_chunk,
            drafter_base_url,
            prompt_text,
            min(chunk_tokens, max_tokens),
        )
        prefill_resp, prefill_rtt_ms = fut_prefill.result()
        chunk_res = fut_chunk.result()
        network_rtts_ms.append(prefill_rtt_ms)
        network_rtts_ms.append(chunk_res["rtt_ms"])

        if "error" in prefill_resp:
            raise RuntimeError(f"Verifier prefill error: {prefill_resp}")
        session_id = int(prefill_resp["session_id"])

        accepted_draft_text = ""
        prev_verified_tokens = 0
        drafted_tokens_total = 0
        exact_matched_tokens = 0
        valid_matched_tokens = 0
        final_text = ""
        stop_reason = "incomplete"
        reached_eog = False
        rollback_triggered = False
        rollback_keep_tokens: int | None = None
        ar_tail_tokens = 0
        round_idx = 0

        while True:
            round_idx += 1
            chunk_text = chunk_res["content"]
            chunk_tok_n = chunk_res["tokens_predicted"]
            drafted_tokens_total += chunk_tok_n

            if not chunk_text:
                final_text = accepted_draft_text
                stop_reason = "drafter_eog" if chunk_res["stopped_eos"] else "drafter_empty"
                reached_eog = chunk_res["stopped_eos"]
                break

            tentative_text = accepted_draft_text + chunk_text
            remaining_budget = max_tokens - drafted_tokens_total
            can_prefetch_next = (not chunk_res["stopped_eos"]) and (remaining_budget > 0)

            # Spark B が現チャンクを検証中に、Spark A へ次チャンクを投機的に先行発行する
            fut_verify = pool.submit(
                http_json_request,
                f"{verifier_base_url.rstrip('/')}/v1/kisn/verify_chunk",
                {
                    "session_id": session_id,
                    "chunk_text": chunk_text,
                    "relax_topk": eff_topk,
                    "relax_margin_logits": eff_margin,
                },
                kHttpRequestTimeoutSeconds,
            )
            fut_next_chunk = (
                pool.submit(
                    request_drafter_chunk,
                    drafter_base_url,
                    prompt_text + tentative_text,
                    min(chunk_tokens, remaining_budget),
                )
                if can_prefetch_next
                else None
            )

            verify_resp, verify_rtt_ms = fut_verify.result()
            network_rtts_ms.append(verify_rtt_ms)
            if "error" in verify_resp:
                raise RuntimeError(f"Verifier verify_chunk error: {verify_resp}")

            exact_matched_tokens = int(verify_resp.get("exact_count", 0))
            valid_matched_tokens = int(verify_resp.get("valid_count", 0))
            n_draft_verified = int(verify_resp.get("n_draft", 0))
            first_exact_mismatch = int(verify_resp.get("first_exact_mismatch", -1))
            critical_count = int(verify_resp.get("critical_count", 0))
            first_severe_cluster = int(verify_resp.get("first_severe_cluster_pos", -1))
            end_expects_eog = bool(verify_resp.get("end_expects_eog", False))

            round_logs.append(
                {
                    "round": round_idx,
                    "elapsed_seconds": round(time.perf_counter() - t_start, 4),
                    "chunk_tokens_drafted": chunk_tok_n,
                    "n_draft_verified_total": n_draft_verified,
                    "exact_count": exact_matched_tokens,
                    "valid_count": valid_matched_tokens,
                    "critical_count": critical_count,
                    "first_exact_mismatch": first_exact_mismatch,
                    "verify_rtt_ms": round(verify_rtt_ms, 2),
                    "decoded_text_so_far": tentative_text,
                    "end_expects_eog": end_expects_eog,
                }
            )

            # 判定ロジック: Exact 契約 vs Crossword 緩和契約
            need_rollback = False
            keep_tokens = n_draft_verified
            chosen_prefix_text = ""
            safe_prefix_toks = int(verify_resp.get("safe_prefix_tokens", 0))
            safe_prefix_txt = str(verify_resp.get("safe_prefix_text", ""))
            if verify_mode == "exact":
                if first_exact_mismatch >= 0:
                    need_rollback = True
                    # `ds41_crossword_v53` は任意位置の exact プレフィックス文字列を返さないため、
                    # テキスト欠落を防ぐ安全なロールバック境界（前チャンク確定済 or safe_prefix）を選ぶ。
                    if safe_prefix_toks == first_exact_mismatch and (safe_prefix_toks == 0 or safe_prefix_txt):
                        keep_tokens = safe_prefix_toks
                        chosen_prefix_text = safe_prefix_txt
                    elif 0 < safe_prefix_toks <= first_exact_mismatch and safe_prefix_toks > prev_verified_tokens and safe_prefix_txt:
                        keep_tokens = safe_prefix_toks
                        chosen_prefix_text = safe_prefix_txt
                    else:
                        keep_tokens = min(prev_verified_tokens, first_exact_mismatch)
                        chosen_prefix_text = accepted_draft_text if keep_tokens == prev_verified_tokens else ""
            else:
                if critical_count > 0 or first_severe_cluster >= 0:
                    need_rollback = True
                    if safe_prefix_toks > 0 and safe_prefix_txt:
                        keep_tokens = safe_prefix_toks
                        chosen_prefix_text = safe_prefix_txt
                    else:
                        keep_tokens = prev_verified_tokens
                        chosen_prefix_text = accepted_draft_text

            if need_rollback:
                rollback_triggered = True
                rollback_keep_tokens = keep_tokens
                # 先行ドラフトがあった場合は完了を待って破棄する（サーバー資源リーク防止）
                if fut_next_chunk is not None:
                    try:
                        fut_next_chunk.result()
                    except Exception:  # noqa: BLE001
                        pass

                rem_ar = max(1, max_tokens - keep_tokens)
                ar_resp, ar_rtt_ms = http_json_request(
                    f"{verifier_base_url.rstrip('/')}/v1/kisn/ar_from_verify",
                    {
                        "session_id": session_id,
                        "max_tokens": rem_ar,
                        "keep_draft_tokens": keep_tokens,
                    },
                    kHttpRequestTimeoutSeconds,
                )
                network_rtts_ms.append(ar_rtt_ms)
                if "error" in ar_resp:
                    raise RuntimeError(f"Verifier ar_from_verify error: {ar_resp}")
                tail_text = str(ar_resp.get("text", ar_resp.get("generated_text", "")))
                ar_tail_tokens = int(ar_resp.get("n_gen", ar_resp.get("tokens_generated", 0)))
                final_text = chosen_prefix_text + tail_text
                reached_eog = bool(ar_resp.get("hit_eog", ar_resp.get("stopped_eog", True)))
                stop_reason = f"rollback_{verify_mode}_keep_{keep_tokens}"
                break

            accepted_draft_text = tentative_text
            prev_verified_tokens = n_draft_verified

            if chunk_res["stopped_eos"] or end_expects_eog or not can_prefetch_next:
                if fut_next_chunk is not None:
                    try:
                        fut_next_chunk.result()
                    except Exception:  # noqa: BLE001
                        pass
                final_text = accepted_draft_text
                reached_eog = bool(chunk_res["stopped_eos"] or end_expects_eog)
                stop_reason = "verified_eog" if reached_eog else "max_tokens_reached"
                break

            assert fut_next_chunk is not None
            chunk_res = fut_next_chunk.result()
            network_rtts_ms.append(chunk_res["rtt_ms"])

    elapsed_seconds = max(kMinElapsedSeconds, time.perf_counter() - t_start)
    final_tokens = (
        (rollback_keep_tokens if rollback_keep_tokens is not None else drafted_tokens_total)
        + ar_tail_tokens
    )
    true_e2e_tok_s = final_tokens / elapsed_seconds
    exact_match_pct = (
        100.0 * exact_matched_tokens / max(1, drafted_tokens_total)
        if drafted_tokens_total > 0
        else 0.0
    )
    valid_match_pct = (
        100.0 * valid_matched_tokens / max(1, drafted_tokens_total)
        if drafted_tokens_total > 0
        else 0.0
    )

    return {
        "prompt_id": prompt_spec["id"],
        "verify_mode": verify_mode,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "final_tokens": final_tokens,
        "true_e2e_tok_s": round(true_e2e_tok_s, 3),
        "drafted_tokens_total": drafted_tokens_total,
        "exact_matched_tokens": exact_matched_tokens,
        "exact_match_pct": round(exact_match_pct, 2),
        "valid_matched_tokens": valid_matched_tokens,
        "valid_match_pct": round(valid_match_pct, 2),
        "rollback_triggered": rollback_triggered,
        "rollback_keep_tokens": rollback_keep_tokens,
        "ar_tail_tokens": ar_tail_tokens,
        "reached_eog": reached_eog,
        "stop_reason": stop_reason,
        "mean_http_rtt_ms": round(sum(network_rtts_ms) / max(1, len(network_rtts_ms)), 2),
        "max_http_rtt_ms": round(max(network_rtts_ms) if network_rtts_ms else 0.0, 2),
        "complete_decoded_answer": final_text,
        "rounds": round_logs,
    }


def run_twin_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run the official 6-prompt Twin Spark benchmark and write an atomic JSON report."""
    verifier_health, health_rtt_ms = http_json_request(
        f"{args.verifier_url.rstrip('/')}/health",
        payload=None,
        timeout_seconds=kHttpConnectTimeoutSeconds,
    )
    drafter_mem_before = read_local_memory_telemetry()

    results: list[dict[str, Any]] = []
    ar_baselines: list[dict[str, Any]] = []

    for spec in kOfficialPrompts:
        print(f"\n=== [TWIN {args.verify_mode.upper()}] {spec['id']} ===", flush=True)
        res = run_twin_prompt(
            prompt_spec=spec,
            drafter_base_url=args.drafter_url,
            verifier_base_url=args.verifier_url,
            verify_mode=args.verify_mode,
            max_tokens=args.max_tokens,
            chunk_tokens=args.chunk_tokens,
            relax_topk=args.relax_topk,
            relax_margin_logits=args.relax_margin,
        )
        results.append(res)
        print(
            f"  -> {res['true_e2e_tok_s']:.2f} tok/s | exact={res['exact_match_pct']:.1f}% | "
            f"valid={res['valid_match_pct']:.1f}% | rollback={res['rollback_triggered']} | "
            f"stop={res['stop_reason']} | rtt={res['mean_http_rtt_ms']:.2f} ms",
            flush=True,
        )
        # 規約準拠: 完全デコード本文を省略せず表示する
        print(f"  [COMPLETE DECODED ANSWER]\n{res['complete_decoded_answer']}\n", flush=True)

        if args.also_run_verifier_ar:
            t0 = time.perf_counter()
            ar_resp, ar_rtt_ms = http_json_request(
                f"{args.verifier_url.rstrip('/')}/v1/kisn/clean_ar",
                {
                    "prompt": format_ds41_prompt(spec["system"], spec["user"]),
                    "max_tokens": args.max_tokens,
                },
                timeout_seconds=kHttpRequestTimeoutSeconds,
            )
            dt = max(kMinElapsedSeconds, time.perf_counter() - t0)
            ar_toks = int(ar_resp.get("n_gen", ar_resp.get("tokens_generated", 0)))
            ar_entry = {
                "prompt_id": spec["id"],
                "elapsed_seconds": round(dt, 4),
                "tokens": ar_toks,
                "true_e2e_tok_s": round(ar_toks / dt, 3),
                "http_rtt_ms": round(ar_rtt_ms, 2),
                "complete_decoded_answer": str(ar_resp.get("text", "")),
            }
            ar_baselines.append(ar_entry)
            print(
                f"  -> [VERIFIER PURE AR] {ar_entry['true_e2e_tok_s']:.2f} tok/s ({ar_toks} tok)",
                flush=True,
            )

    verifier_health_after, _ = http_json_request(
        f"{args.verifier_url.rstrip('/')}/health",
        payload=None,
        timeout_seconds=kHttpConnectTimeoutSeconds,
    )
    drafter_mem_after = read_local_memory_telemetry()

    mean_e2e_tok_s = sum(r["true_e2e_tok_s"] for r in results) / max(1, len(results))
    mean_exact_pct = sum(r["exact_match_pct"] for r in results) / max(1, len(results))
    mean_valid_pct = sum(r["valid_match_pct"] for r in results) / max(1, len(results))

    report = {
        "benchmark": "kisn_v651_dual_dgx_spark_twin_testbed",
        "timestamp_unix": time.time(),
        "verify_mode": args.verify_mode,
        "max_tokens": args.max_tokens,
        "chunk_tokens": args.chunk_tokens,
        "relax_topk": args.relax_topk,
        "relax_margin_logits": args.relax_margin,
        "verifier_health_rtt_ms": round(health_rtt_ms, 2),
        "drafter_node_memory_before": drafter_mem_before,
        "drafter_node_memory_after": drafter_mem_after,
        "verifier_node_health_before": verifier_health,
        "verifier_node_health_after": verifier_health_after,
        "summary": {
            "prompt_count": len(results),
            "mean_true_e2e_tok_s": round(mean_e2e_tok_s, 3),
            "mean_exact_match_pct": round(mean_exact_pct, 2),
            "mean_valid_match_pct": round(mean_valid_pct, 2),
            "verifier_ar_mean_e2e_tok_s": (
                round(
                    sum(b["true_e2e_tok_s"] for b in ar_baselines) / max(1, len(ar_baselines)),
                    3,
                )
                if ar_baselines
                else None
            ),
        },
        "prompts": results,
        "verifier_ar_baselines": ar_baselines,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n[SAVED] Twin Spark benchmark report -> {out_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# 6. Deterministic Loopback Self-Test (テスト専用モックによるプロトコル検証)
# ---------------------------------------------------------------------------

class _MockVerifierBackend(VerifierBackendProtocol):
    """Test-only deterministic verifier simulating Exact, Crossword synonym, and numeric error cases."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_session_id = 0
        self._prompt = ""
        self._chunks: list[str] = []

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "mock_loopback_selftest_only",
            "active_session_id": self._active_session_id,
            "memory": read_local_memory_telemetry(),
        }

    def prefill(self, prompt_text: str) -> dict[str, Any]:
        with self._lock:
            self._active_session_id += 1
            self._prompt = prompt_text
            self._chunks = []
            return {
                "mode": "PREFILL_PROMPT",
                "session_id": self._active_session_id,
                "n_prompt": len(prompt_text.split()),
                "prefill_seconds": 0.001,
            }

    def verify_chunk(
        self,
        session_id: int,
        chunk_text: str,
        relax_topk: int,
        relax_margin_logits: float,
    ) -> dict[str, Any]:
        with self._lock:
            if session_id != self._active_session_id:
                raise StaleSessionError(f"Stale session_id={session_id}")
            self._chunks.append(chunk_text)
            full_draft = "".join(self._chunks)
            words = full_draft.split()
            n_draft = len(words)

            # Case 1: Exact match (no markers)
            exact_count = n_draft
            valid_count = n_draft
            critical_count = 0
            first_exact_mismatch = -1
            safe_prefix_tokens = n_draft
            safe_prefix_text = full_draft

            # Case 2: Safe synonym variation ("SYNONYM_OK") -> fails exact, passes Crossword
            if "SYNONYM_OK" in words:
                idx = words.index("SYNONYM_OK")
                exact_count = idx
                first_exact_mismatch = idx
                if relax_topk <= 1 or relax_margin_logits <= 0.0:
                    valid_count = idx
                    safe_prefix_tokens = idx
                    safe_prefix_text = " ".join(words[:idx]) + (" " if idx > 0 else "")

            # Case 3: Numeric / factual error ("WRONG_999") -> rejected even under Crossword!
            if "WRONG_999" in words:
                idx = words.index("WRONG_999")
                exact_count = min(exact_count, idx)
                valid_count = min(valid_count, idx)
                first_exact_mismatch = idx if first_exact_mismatch < 0 else min(first_exact_mismatch, idx)
                critical_count = 1
                safe_prefix_tokens = idx
                safe_prefix_text = " ".join(words[:idx]) + (" " if idx > 0 else "")

            return {
                "mode": "VERIFY_CHUNK",
                "session_id": self._active_session_id,
                "n_draft": n_draft,
                "exact_count": exact_count,
                "valid_count": valid_count,
                "severe_count": critical_count,
                "critical_count": critical_count,
                "first_exact_mismatch": first_exact_mismatch,
                "first_severe_cluster_pos": -1,
                "safe_prefix_tokens": safe_prefix_tokens,
                "safe_prefix_text": safe_prefix_text,
                "end_expects_eog": "EOG_END" in words,
                "kv_reuse_ready": True,
            }

    def ar_from_verify(
        self,
        session_id: int,
        max_tokens: int,
        keep_draft_tokens: int,
    ) -> dict[str, Any]:
        with self._lock:
            if session_id != self._active_session_id:
                raise StaleSessionError(f"Stale session_id={session_id}")
            words = "".join(self._chunks).split()
            kept = " ".join(words[:keep_draft_tokens]) + (" " if keep_draft_tokens > 0 else "")
            # 実 `ds41_crossword_v53.cpp` と完全同一のキーのみ返す（`kept_exact_prefix_text` は返さない）。
            return {
                "mode": "AR",
                "session_id": self._active_session_id,
                "n_keep_prefix": keep_draft_tokens,
                "text": "CORRECTED_EXACT_1480 EOG_END",
                "n_gen": 2,
                "hit_eog": True,
            }

    def clean_ar(self, prompt_text: str, max_tokens: int) -> dict[str, Any]:
        with self._lock:
            self._active_session_id += 1
            return {
                "mode": "AR",
                "text": "CLEAN_AR_BASELINE EOG_END",
                "n_gen": 2,
                "stopped_eog": True,
            }


def _build_mock_drafter_server(scripted_chunks: dict[str, list[str]]) -> ThreadingHTTPServer:
    """Create a test-only mock `/completion` server returning deterministic chunk sequences."""
    call_counters: dict[str, int] = {}
    lock = threading.Lock()

    class MockDrafterHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt_str = str(body.get("prompt", ""))

            matched_key = "default"
            for key in scripted_chunks:
                if key in prompt_str:
                    matched_key = key
                    break

            with lock:
                seq = scripted_chunks[matched_key]
                idx = call_counters.get(matched_key, 0)
                call_counters[matched_key] = idx + 1
            chunk = seq[idx] if idx < len(seq) else ""
            stopped_eos = (idx >= len(seq) - 1) or ("EOG_END" in chunk)

            resp_bytes = json.dumps(
                {
                    "content": chunk,
                    "tokens_predicted": len(chunk.split()),
                    "stopped_eos": stopped_eos,
                }
            ).encode("utf-8")
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    return ThreadingHTTPServer(("127.0.0.1", 0), MockDrafterHandler)


def run_loopback_selftest() -> None:
    """Run deterministic TCP/HTTP self-tests verifying all protocol and safety invariants.

    検証項目 (Verified Invariants — テスト専用モックであり実機 2-Spark 速度ではない):
      1) Exact モードで完全一致ドラフトがロールバック無し・100% Exact で受理されること。
      2) Exact モードで同義語差分 (`SYNONYM_OK`) を検知し、厳密ロールバック＋補正へ切替ること。
      3) Crossword モードで安全な同義語 (`SYNONYM_OK`) は 1 パス受理する一方、
         数値/致命的誤り (`WRONG_999`) は必ず拒否して Exact Verifier 補正へロールバックすること。
      4) 古い世代番号 (`session_id`) での `verify_chunk` が HTTP 409 (`stale_session`) で拒否されること。
    """
    mock_verifier = _MockVerifierBackend()
    verifier_server = build_verifier_http_server("127.0.0.1", 0, mock_verifier)
    scripted = {
        "CASE_EXACT": ["alpha beta gamma ", "delta EOG_END"],
        "CASE_SYNONYM_EXACT": ["chunk0_ok ", "step1 SYNONYM_OK EOG_END"],
        "CASE_SYNONYM_CROSSWORD": ["step1 SYNONYM_OK ", "tail EOG_END"],
        "CASE_NUMERIC_ERROR": ["price is WRONG_999 ", "yen EOG_END"],
    }
    drafter_server = _build_mock_drafter_server(scripted)

    t_v = threading.Thread(target=verifier_server.serve_forever, daemon=True)
    t_d = threading.Thread(target=drafter_server.serve_forever, daemon=True)
    t_v.start()
    t_d.start()

    v_url = f"http://127.0.0.1:{verifier_server.server_port}"
    d_url = f"http://127.0.0.1:{drafter_server.server_port}"

    try:
        # Test 1: Exact 100% match -> zero rollback
        r1 = run_twin_prompt(
            {"id": "selftest_exact_ok", "system": "", "user": "CASE_EXACT"},
            d_url, v_url, "exact", kSelftestMaxTokens, kSelftestChunkTokens,
            kDefaultRelaxTopk, kDefaultRelaxMarginLogits,
        )
        assert not r1["rollback_triggered"], f"Expected no rollback on exact match: {r1}"
        assert r1["exact_match_pct"] == 100.0, f"Expected 100% exact match: {r1}"
        assert r1["complete_decoded_answer"] == "alpha beta gamma delta EOG_END"

        # Test 2: Exact mode MUST roll back on synonym mismatch without dropping accepted prefix text
        r2 = run_twin_prompt(
            {"id": "selftest_synonym_strict", "system": "", "user": "CASE_SYNONYM_EXACT"},
            d_url, v_url, "exact", kSelftestMaxTokens, kSelftestChunkTokens,
            kDefaultRelaxTopk, kDefaultRelaxMarginLogits,
        )
        assert r2["rollback_triggered"], f"Exact mode must roll back on synonym: {r2}"
        assert r2["rollback_keep_tokens"] == 2, f"Expected keep_tokens=2: {r2}"
        assert r2["complete_decoded_answer"].startswith("chunk0_ok "), f"Lost exact prefix text: {r2}"
        assert "CORRECTED_EXACT_1480" in r2["complete_decoded_answer"]

        # Test 3: Crossword mode accepts safe synonym without rollback
        r3 = run_twin_prompt(
            {"id": "selftest_synonym_crossword", "system": "", "user": "CASE_SYNONYM_CROSSWORD"},
            d_url, v_url, "crossword", kSelftestMaxTokens, kSelftestChunkTokens,
            kDefaultRelaxTopk, kDefaultRelaxMarginLogits,
        )
        assert not r3["rollback_triggered"], f"Crossword should accept safe synonym: {r3}"
        assert r3["valid_match_pct"] == 100.0

        # Test 4: Crossword mode MUST reject numeric/factual error and roll back to exact verifier
        r4 = run_twin_prompt(
            {"id": "selftest_numeric_reject", "system": "", "user": "CASE_NUMERIC_ERROR"},
            d_url, v_url, "crossword", kSelftestMaxTokens, kSelftestChunkTokens,
            kDefaultRelaxTopk, kDefaultRelaxMarginLogits,
        )
        assert r4["rollback_triggered"], f"Crossword must reject numeric error: {r4}"
        assert r4["rollback_keep_tokens"] == 2, f"Expected keep_tokens=2: {r4}"
        assert "WRONG_999" not in r4["complete_decoded_answer"]
        assert "CORRECTED_EXACT_1480" in r4["complete_decoded_answer"]

        # Test 5: Stale generation `session_id` rejection (HTTP 409)
        p_resp, _ = http_json_request(f"{v_url}/v1/kisn/prefill", {"prompt": "new_gen"}, 5.0)
        stale_id = int(p_resp["session_id"]) - 1
        stale_rejected = False
        try:
            http_json_request(
                f"{v_url}/v1/kisn/verify_chunk",
                {"session_id": stale_id, "chunk_text": "stale"},
                5.0,
            )
        except RuntimeError as exc:
            stale_rejected = "HTTP 409" in str(exc) and "stale_session" in str(exc)
        assert stale_rejected, "Stale session_id was NOT rejected with HTTP 409!"

        print(
            "[SELFTEST PASS] All 5 Dual DGX Spark Twin protocol & safety invariants passed "
            "(exact_accept, exact_rollback, crossword_synonym_accept, crossword_numeric_reject, "
            "stale_session_409). NOTE: synthetic loopback mock only — NOT a 2-Spark speed claim.",
            flush=True,
        )
    finally:
        verifier_server.shutdown()
        drafter_server.shutdown()
        verifier_server.server_close()
        drafter_server.server_close()


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (コマンドライン入口)
# ---------------------------------------------------------------------------

def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KISNnoichigeki V6.5.1 — Dual DGX Spark Same-Brain Twin Testbed"
    )
    parser.add_argument(
        "--role",
        choices=("verifier", "twin-bench", "loopback-selftest"),
        required=True,
        help="Run mode: Spark B verifier HTTP daemon, Spark A twin benchmark, or local self-test.",
    )
    # Verifier role options (Spark B)
    parser.add_argument("--host", default=kDefaultVerifierHost)
    parser.add_argument("--port", type=int, default=kDefaultVerifierPort)
    parser.add_argument("--crossword-bin", type=Path, default=None)
    parser.add_argument("--lib-dir", type=Path, default=None)
    parser.add_argument("--model-gguf", type=Path, default=None)
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--sketch-dir", type=Path, default=None)
    parser.add_argument("--core-bin", type=Path, default=None)
    parser.add_argument("--cache-gib", type=int, default=kDefaultUnitCacheGib)
    parser.add_argument("--unit-m", type=int, default=kDefaultUnitM)
    parser.add_argument("--unit-m-demand", type=int, default=kDefaultUnitMDemand)

    # Twin-bench role options (Spark A / controller)
    parser.add_argument("--drafter-url", default=kDefaultDrafterUrl)
    parser.add_argument("--verifier-url", default=kDefaultVerifierUrl)
    parser.add_argument("--verify-mode", choices=("exact", "crossword"), default="exact")
    parser.add_argument("--max-tokens", type=int, default=kDefaultMaxTokens)
    parser.add_argument("--chunk-tokens", type=int, default=kDefaultChunkTokens)
    parser.add_argument("--relax-topk", type=int, default=kDefaultRelaxTopk)
    parser.add_argument("--relax-margin", type=float, default=kDefaultRelaxMarginLogits)
    parser.add_argument("--also-run-verifier-ar", action="store_true")
    parser.add_argument("--output", default="twin_spark_v651_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()
    if args.role == "loopback-selftest":
        run_loopback_selftest()
        return

    if args.role == "verifier":
        required_paths = (
            args.crossword_bin,
            args.lib_dir,
            args.model_gguf,
            args.pack_dir,
            args.sketch_dir,
            args.core_bin,
        )
        if any(p is None for p in required_paths):
            raise SystemExit(
                "--role verifier requires --crossword-bin, --lib-dir, --model-gguf, "
                "--pack-dir, --sketch-dir, and --core-bin."
            )
        worker = CrosswordVerifierWorker(
            VerifierLaunchConfig(
                crossword_bin=args.crossword_bin,
                lib_dir=args.lib_dir,
                model_gguf=args.model_gguf,
                pack_dir=args.pack_dir,
                sketch_dir=args.sketch_dir,
                core_bin=args.core_bin,
                cache_gib=args.cache_gib,
                unit_m=args.unit_m,
                unit_m_demand=args.unit_m_demand,
            )
        )
        server = build_verifier_http_server(args.host, args.port, worker)
        print(
            f"[TWIN_VERIFIER] Listening on http://{args.host}:{args.port} "
            f"(KV check passed: {worker.health()['kv_reuse_check'].get('kv_reuse_enabled')})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            worker.close()
        return

    if args.role == "twin-bench":
        run_twin_benchmark(args)


if __name__ == "__main__":
    main()
