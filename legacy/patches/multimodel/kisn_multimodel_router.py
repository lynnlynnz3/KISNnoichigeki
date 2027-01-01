"""KISNnoichigeki (R854) — Multi-Model SSD Streaming Router & Elastic Standby Orchestrator.

責務（Responsibilities）:
  - 単一の OpenAI 互換エンドポイント（例: :18306 -> Open WebUI :8097）の裏側で、
    複数の大規模モデル（SSD ストリーミング勢＋常駐 GPU 勢）を同時待機・ルーティングする。
  - 以下の 2 つの常駐モードを混在サポートする：
      1. always_hot:
         背骨＋キャッシュをそのまま常駐させ、他モデルと完全並列で同時推論する
         （例: 静穏 V100 x7 上の Qwen4-35B-F16 や、28 GB ずつ分割キャッシュした 2 モデル同時稼働）。
      2. elastic_standby（elastic_group で共有 RAM プールを指定）:
         複数の 500 GB 級 SSD ストリーミングモデル（例: DeepSeek-V4.1 + LingSante-3.1-flash）の
         背骨＋スケッチ＋core.bin をメモリに常駐させたまま、動的 GCLOCK アリーナ（50〜65 GiB）だけを
         SIGUSR1（park）／SIGUSR2（unpark）で <100 ms で受け渡し、切替待ち 0 秒級とフル速度を両立する。
  - Swap=0 B の安全不変条件を守るため、unpark 前に必ず /proc/meminfo の MemAvailable が
    min_free_gib 以上であることを確認し、不足時はフェイルセーフ（HTTP 503）で安全に拒否する。

ここでは扱わないこと（Out of Scope）:
  - llama-server 自体の学習・量子化・CUDA カーネル演算。
  - 認証・TLS 終端（LAN 内ローカル運用またはリバースプロキシ前提）。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import queue
import re
import signal
import sys
import threading
import time
import urllib.parse

# デフォルト定数（単位付き）
DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 18306
DEFAULT_PARK_TIMEOUT_SECONDS = 5.0
DEFAULT_STATE_POLL_SECONDS = 0.01
DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 600.0
DEFAULT_MIN_FREE_GIB = 16.0
STREAM_CHUNK_BYTES = 4096

# リバースプロキシ（Cloudflare 100s 読取タイムアウト等）の切断を防ぐ SSE keep-alive 間隔（秒）
DEFAULT_SSE_KEEPALIVE_SECONDS = 10.0

# 並列 Skeleton-of-Thought（kisn-parallel-sot）の既定値（回答長に応じた 3 段階自動切替）
# 静穏 7x V100 サーバ（-np 32, draft-mtp n_max=3）では 32 slots x 4 tok = 128 となり、
# Volta Tensor Core の MoE 融合カーネル（mmf.cu: src1_ncols <= 128）+ CUDA Graph 上限に一致する。
DEFAULT_SOT_MODEL_ID = "kisn-parallel-sot"
DEFAULT_SOT_DIRECT_MAX_TOKENS = 256
DEFAULT_SOT_HIERARCHICAL_MIN_TOKENS = 1800
DEFAULT_SOT_MAX_SECTIONS = 8
DEFAULT_SOT_HIER_MAX_CHAPTERS = 4
DEFAULT_SOT_HIER_SUBS_PER_CHAPTER = 4
DEFAULT_SOT_HIER_MAX_SECTIONS = 24
DEFAULT_SOT_PLAN_MAX_TOKENS = 128
DEFAULT_SOT_SUBPLAN_MAX_TOKENS = 96
DEFAULT_SOT_TOTAL_MAX_TOKENS = 1280
DEFAULT_SOT_LONG_FALLBACK_TOKENS = 3072
MIN_SOT_SECTION_TOKENS = 96
MAX_SOT_SECTION_TOKENS = 384
SOT_SECTION_HEADROOM_FACTOR = 1.6
SOT_PLAN_USER_PREVIEW_CHARS = 1600


@dataclass
class ModelEntry:
    model_id: str
    upstream: str                      # 例: "http://127.0.0.1:18305"
    mode: str = "always_hot"           # "always_hot" | "elastic_standby"
    elastic_group: str = ""            # elastic_standby 時に同一 RAM プールを共有するグループ名
    pid: int = 0                       # SIGUSR1 / SIGUSR2 送信先 PID（state_file からも自動解決可）
    state_file: str = ""               # kisn_elastic_arena.cuh が出力する JSON 状態ファイル
    min_free_gib: float = DEFAULT_MIN_FREE_GIB
    strip_tools: bool = True           # Open WebUI 自動注入ツール除去
    default_disable_thinking: bool = False
    upstream_model: str = ""           # 上流へ渡す model 名（空なら model_id をそのまま使用）

    # 実行時状態（Orchestrator がロック保護下で更新）
    active_requests: int = 0
    arena_state: str = "ACTIVE"        # "ACTIVE" | "PARKED"
    last_switch_ms: float = 0.0
    total_requests: int = 0
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)


def read_host_memory_gib() -> dict:
    """Linux の /proc/meminfo から MemAvailable と SwapUsed（GiB）を読み取る。非 Linux は None。"""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return {"mem_available_gib": None, "swap_used_gib": None}
    vals_kib = {}
    for line in meminfo.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            vals_kib[parts[0].rstrip(":")] = int(parts[1])
    avail_kib = vals_kib.get("MemAvailable", 0)
    swap_total = vals_kib.get("SwapTotal", 0)
    swap_free = vals_kib.get("SwapFree", 0)
    return {
        "mem_available_gib": round(avail_kib / (1024.0 * 1024.0), 3),
        "swap_used_gib": round(max(0, swap_total - swap_free) / (1024.0 * 1024.0), 3),
    }


def read_state_file(path: str) -> dict:
    """ElasticArenaController が出力した原子的状態 JSON を読み取る。"""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


@dataclass
class SpecialistSpec:
    model_id: str
    role: str
    description: str


@dataclass
class OrchestratorConfig:
    model_id: str = "kisn-orchestra-auto"
    debate_model_id: str = "kisn-orchestra-debate"
    sot_model_id: str = DEFAULT_SOT_MODEL_ID
    sot_worker_model: str = ""
    sot_direct_max_tokens: int = DEFAULT_SOT_DIRECT_MAX_TOKENS
    sot_hierarchical_min_tokens: int = DEFAULT_SOT_HIERARCHICAL_MIN_TOKENS
    sot_max_sections: int = DEFAULT_SOT_MAX_SECTIONS
    sot_hier_max_chapters: int = DEFAULT_SOT_HIER_MAX_CHAPTERS
    sot_hier_subs_per_chapter: int = DEFAULT_SOT_HIER_SUBS_PER_CHAPTER
    sot_hier_max_sections: int = DEFAULT_SOT_HIER_MAX_SECTIONS
    sot_plan_max_tokens: int = DEFAULT_SOT_PLAN_MAX_TOKENS
    sot_subplan_max_tokens: int = DEFAULT_SOT_SUBPLAN_MAX_TOKENS
    sot_total_max_tokens: int = DEFAULT_SOT_TOTAL_MAX_TOKENS
    planner_model: str = ""
    fallback_model: str = ""
    specialists: list[SpecialistSpec] = field(default_factory=list)
    show_route_header: bool = True
    plan_max_tokens: int = 96
    specialist_max_tokens: int = 768
    debate_round_max_tokens: int = 384
    debate_rounds: int = 2
    synth_max_tokens: int = 1024


def post_json_to_upstream(entry: ModelEntry, path: str, body: dict) -> tuple[int, dict]:
    """指定モデルの上流へ非ストリーミング JSON POST を送り、(status, response_dict) を返す。"""
    payload = dict(body)
    payload["stream"] = False
    if entry.strip_tools:
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
    if entry.default_disable_thinking:
        kwargs = dict(payload.get("chat_template_kwargs") or {})
        kwargs.setdefault("enable_thinking", False)
        payload["chat_template_kwargs"] = kwargs
    payload["model"] = entry.upstream_model or entry.model_id

    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    parsed = urllib.parse.urlsplit(entry.upstream)
    conn = http.client.HTTPConnection(
        parsed.hostname,
        parsed.port or 80,
        timeout=DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
    )
    try:
        conn.request(
            "POST",
            path,
            body=encoded,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(encoded)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw": raw}
        return resp.status, data
    finally:
        conn.close()


def _salvage_partial_json_fields(raw_clean: str) -> dict:
    """max_tokens で末尾が途切れた JSON から verdict / facts / caveat / confidence を安全救出する。"""
    out: dict = {}
    m_v = re.search(r'"(?:verdict|claim)"\s*:\s*"([^"]+)', raw_clean)
    if m_v:
        out["verdict"] = m_v.group(1).strip()
    m_f = re.search(r'"facts"\s*:\s*\[([^\]]*)', raw_clean, flags=re.DOTALL)
    if m_f:
        items = re.findall(r'"([^"]{4,})"', m_f.group(1))
        if items:
            out["facts"] = items
    m_c = re.search(r'"(?:caveat|delta)"\s*:\s*"([^"]+)', raw_clean)
    if m_c:
        out["caveat"] = m_c.group(1).strip()
    m_p = re.search(r'"confidence"\s*:\s*([0-9.]+)', raw_clean)
    if m_p:
        try:
            out["confidence"] = float(m_p.group(1))
        except ValueError:
            pass
    return out


def compress_state_packet(model_id: str, raw_text: str, max_chars: int = 160) -> tuple[str, dict]:
    """モデル出力から超圧縮のモデル間交換パケット（KISN-CS）を生成し、圧縮統計を返す。

    モデルが JSON 形式（verdict/facts/caveat/confidence）を返した場合（途中切れ含む）は
    核心フィールドだけを抽出して極小 JSON（<= ~220 chars）へ圧縮する。
    自然言語だった場合もマークダウン記号・重複空白を削り、要旨文へ圧縮する。
    """
    raw_clean = raw_text.strip()
    obj = extract_json_object(raw_clean)
    if not obj:
        obj = _salvage_partial_json_fields(raw_clean)

    # 短縮モデルタグ（帯域削減）
    short_m = model_id.split("-")[0][:10]
    if obj and any(k in obj for k in ("claim", "facts", "verdict", "caveat", "delta")):
        facts_raw = obj.get("facts") if isinstance(obj.get("facts"), list) else []
        compact_facts = []
        seen_f = set()
        for x in facts_raw:
            s = re.sub(r"\s+", " ", str(x)).strip()[:64]
            if s and s not in seen_f:
                seen_f.add(s)
                compact_facts.append(s)
            if len(compact_facts) >= 2:
                break
        compact_obj = {
            "m": short_m,
            "v": re.sub(r"\s+", " ", str(obj.get("verdict") or obj.get("claim") or "")).strip()[:100],
            "f": compact_facts,
            "c": re.sub(r"\s+", " ", str(obj.get("caveat") or obj.get("delta") or "")).strip()[:60],
            "p": obj.get("confidence", None),
        }
        compact_obj = {k: v for k, v in compact_obj.items() if v not in ("", [], None)}
        packet = json.dumps(compact_obj, ensure_ascii=False, separators=(",", ":"))
    else:
        stripped = re.sub(r"```[a-zA-Z]*|```|\*\*|#+", " ", raw_clean)
        normalized = re.sub(r"\s+", " ", stripped).strip()
        snippet = normalized[:max_chars] + ("…" if len(normalized) > max_chars else "")
        packet = json.dumps({"m": short_m, "v": snippet}, ensure_ascii=False, separators=(",", ":"))

    raw_bytes = max(1, len(raw_clean.encode("utf-8")))
    pkt_bytes = max(1, len(packet.encode("utf-8")))
    stats = {
        "raw_chars": len(raw_clean),
        "packet_chars": len(packet),
        "raw_bytes": raw_bytes,
        "packet_bytes": pkt_bytes,
        "compression_ratio": round(raw_bytes / pkt_bytes, 2),
    }
    return packet, stats


def extract_assistant_text(resp_json: dict) -> str:
    choices = resp_json.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def extract_json_object(text: str) -> dict:
    """モデル出力から最初の JSON オブジェクトを安全に抽出する。"""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def extract_completion_tokens(resp_json: dict) -> int:
    """OpenAI / llama-server 応答から実測の生成トークン数を取り出す（不明時は 0）。"""
    usage = resp_json.get("usage")
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        try:
            return max(0, int(usage["completion_tokens"]))
        except (TypeError, ValueError):
            pass
    timings = resp_json.get("timings")
    if isinstance(timings, dict) and timings.get("predicted_n") is not None:
        try:
            return max(0, int(timings["predicted_n"]))
        except (TypeError, ValueError):
            pass
    return 0


def parse_sot_skeleton(raw_text: str, max_sections: int) -> tuple[str, list[str]]:
    """Skeleton-of-Thought 計画出力から (mode, section_titles) を抽出する。

    入力:
      - raw_text: 司令塔モデルが出力した JSON（末尾途切れや番号付き箇条書きも救出対象）
      - max_sections: 並列実行スロット上限（通常 8）
    出力:
      - mode: "direct" または "parallel"
      - sections: 重複除去・見出し記号整形済みの独立セクション名リスト
    """
    cleaned = raw_text.strip()
    obj = extract_json_object(cleaned)
    mode = str(obj.get("mode") or "").strip().lower()
    raw_sections: list[str] = []

    if isinstance(obj.get("sections"), list):
        raw_sections = [str(item) for item in obj["sections"]]
    else:
        # max_tokens 到達で JSON の閉じ括弧が切れた場合も部分救出する
        m_mode = re.search(r'"mode"\s*:\s*"(direct|parallel)"', cleaned, flags=re.IGNORECASE)
        if m_mode:
            mode = m_mode.group(1).lower()
        m_sec = re.search(r'"sections"\s*:\s*\[([^\]]*)', cleaned, flags=re.DOTALL)
        if m_sec:
            raw_sections = re.findall(r'"([^"]{2,})"', m_sec.group(1))
        elif mode != "direct":
            for line in cleaned.splitlines():
                m_line = re.match(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$", line)
                if m_line:
                    raw_sections.append(m_line.group(1))

    sections: list[str] = []
    seen_lower: set[str] = set()
    limit = max(2, int(max_sections))
    for item in raw_sections:
        title = re.sub(r"^\s*(?:#+\s*|\d+[.)]\s*|[-*•]\s*)", "", item).strip()
        title = re.sub(r"\s+", " ", title).strip(" \"'「」")
        key = title.lower()
        if title and key not in seen_lower:
            seen_lower.add(key)
            sections.append(title)
        if len(sections) >= limit:
            break

    if mode not in ("direct", "parallel"):
        mode = "parallel" if len(sections) >= 2 else "direct"
    if len(sections) < 2:
        mode = "direct"
    return mode, sections


def extract_sot_scale(raw_text: str) -> str:
    """計画 JSON から回答規模ヒント（short / medium / long）を安全に抽出する。"""
    cleaned = raw_text.strip()
    obj = extract_json_object(cleaned)
    scale = str(obj.get("scale") or "").strip().lower()
    if scale in ("short", "medium", "long"):
        return scale
    m = re.search(r'"scale"\s*:\s*"(short|medium|long)"', cleaned, flags=re.IGNORECASE)
    return m.group(1).lower() if m else ""


def strip_redundant_section_heading(section_body: str, section_title: str, section_index: str | int) -> str:
    """各並列ワーカーが本文先頭へ重複出力したセクション見出しを取り除く。"""
    lines = section_body.strip().splitlines()
    if not lines:
        return ""
    first_raw = lines[0].strip()
    first_norm = re.sub(r"^[#*\s`]+|[#*\s`:：]+$", "", first_raw)
    idx_pat = re.escape(str(section_index))
    first_norm = re.sub(rf"^{idx_pat}\s*[.):：]?\s*", "", first_norm).strip()
    title_norm = re.sub(r"\s+", " ", section_title).strip()
    if first_norm.lower() == title_norm.lower():
        return "\n".join(lines[1:]).lstrip()
    return section_body.strip()


def trim_truncated_sentence(text: str, finish_reason: str) -> str:
    """max_tokens 打ち切り（finish_reason=='length'）時のみ末尾の途中切れ文を最後の句点まで整形する。

    finish_reason=='stop' の自然終了テキストには一切手を加えない。
    """
    cleaned = text.strip()
    if finish_reason != "length" or not cleaned:
        return cleaned
    if cleaned[-1] in "。.!?！？`)]）」】":
        return cleaned
    # 末尾から最後の終端記号（。 / . / ! / ? / 改行前の完結文）を探して安全に切り戻す
    last_end = -1
    for m in re.finditer(r"[。！？]|(?<!\d)\.(?=\s|$)|[!?](?=\s|$)", cleaned):
        last_end = m.end()
    if last_end >= max(40, len(cleaned) // 3):
        return cleaned[:last_end].rstrip()
    return cleaned


def _build_sse_chunk(
    completion_id: str,
    created_ts: int,
    model_id: str,
    delta: dict,
    finish_reason: str | None = None,
    timings: dict | None = None,
    usage: dict | None = None,
) -> bytes:
    """OpenAI 互換の 1 SSE data イベントを UTF-8 バイト列へ整形する。"""
    payload: dict = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_ts,
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if timings is not None:
        payload["timings"] = timings
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


class MultiModelOrchestrator:
    """複数モデルの状態遷移・弾性アリーナ切替・機能別自動オーケストレーションを統括する。"""

    def __init__(
        self,
        models: list[ModelEntry],
        mem_reader=read_host_memory_gib,
        park_timeout_s: float = DEFAULT_PARK_TIMEOUT_SECONDS,
        orchestrator_cfg: OrchestratorConfig | None = None,
    ) -> None:
        self.models: dict[str, ModelEntry] = {m.model_id: m for m in models}
        self.default_model_id: str = models[0].model_id if models else ""
        self.mem_reader = mem_reader
        self.park_timeout_s = park_timeout_s
        self.orch_cfg = orchestrator_cfg
        self.orchestrated_requests: int = 0
        self.last_orchestration: dict | None = None
        # elastic_group ごとに切替ロックを持つ（別グループや always_hot は一切ブロックしない）
        self._group_locks: dict[str, threading.Lock] = {}
        for m in models:
            if m.mode == "elastic_standby":
                grp = m.elastic_group or "default"
                m.elastic_group = grp
                self._group_locks.setdefault(grp, threading.Lock())
                st = read_state_file(m.state_file)
                if st.get("state") in ("ACTIVE", "PARKED"):
                    m.arena_state = st["state"]

    def _resolve_pid(self, entry: ModelEntry) -> int:
        if entry.pid > 0:
            return entry.pid
        st = read_state_file(entry.state_file)
        return int(st.get("pid") or 0)

    def _wait_for_state(self, entry: ModelEntry, want_state: str) -> bool:
        deadline = time.monotonic() + self.park_timeout_s
        while time.monotonic() < deadline:
            st = read_state_file(entry.state_file)
            if st.get("state") == want_state:
                return True
            time.sleep(DEFAULT_STATE_POLL_SECONDS)
        return False

    def _park_entry(self, entry: ModelEntry) -> float:
        """進行中リクエストの完了を待ってから SIGUSR1 で動的アリーナを解放させる。"""
        with entry._cond:
            while entry.active_requests > 0:
                entry._cond.wait(timeout=0.05)
        t0 = time.monotonic()
        pid = self._resolve_pid(entry)
        if pid > 0:
            os.kill(pid, signal.SIGUSR1)
            if entry.state_file and not self._wait_for_state(entry, "PARKED"):
                raise RuntimeError(f"Timeout waiting for {entry.model_id} (pid={pid}) to reach PARKED state")
        entry.arena_state = "PARKED"
        dt_ms = (time.monotonic() - t0) * 1000.0
        entry.last_switch_ms = round(dt_ms, 2)
        return dt_ms

    def _unpark_entry(self, entry: ModelEntry) -> float:
        """MemAvailable 安全不変条件を検証してから SIGUSR2 で動的アリーナを再有効化する。"""
        mem = self.mem_reader()
        avail = mem.get("mem_available_gib")
        if avail is not None and avail < entry.min_free_gib:
            raise MemoryError(
                f"Refusing to unpark {entry.model_id}: MemAvailable={avail:.2f} GiB "
                f"< required min_free_gib={entry.min_free_gib:.2f} GiB"
            )
        t0 = time.monotonic()
        pid = self._resolve_pid(entry)
        if pid > 0:
            os.kill(pid, signal.SIGUSR2)
            if entry.state_file and not self._wait_for_state(entry, "ACTIVE"):
                raise RuntimeError(f"Timeout waiting for {entry.model_id} (pid={pid}) to reach ACTIVE state")
        entry.arena_state = "ACTIVE"
        dt_ms = (time.monotonic() - t0) * 1000.0
        entry.last_switch_ms = round(dt_ms, 2)
        return dt_ms

    def acquire_model(self, model_id: str) -> ModelEntry:
        """要求モデルを使用可能状態にして active_requests をインクリメントする。"""
        entry = self.models.get(model_id) or self.models.get(self.default_model_id)
        if entry is None:
            raise KeyError(f"Unknown model: {model_id!r}")

        if entry.mode == "always_hot":
            with entry._cond:
                entry.active_requests += 1
                entry.total_requests += 1
            return entry

        # elastic_standby: 同一 elastic_group 内の他モデルを安全に park してから unpark する
        grp_lock = self._group_locks[entry.elastic_group]
        with grp_lock:
            for other in self.models.values():
                if (
                    other.model_id != entry.model_id
                    and other.mode == "elastic_standby"
                    and other.elastic_group == entry.elastic_group
                    and other.arena_state != "PARKED"
                ):
                    self._park_entry(other)
            if entry.arena_state != "ACTIVE":
                self._unpark_entry(entry)
            with entry._cond:
                entry.active_requests += 1
                entry.total_requests += 1
        return entry

    def release_model(self, entry: ModelEntry) -> None:
        with entry._cond:
            entry.active_requests = max(0, entry.active_requests - 1)
            if entry.active_requests == 0:
                entry._cond.notify_all()

    def call_model_once(self, model_id: str, path: str, body: dict) -> tuple[int, dict]:
        """モデルを安全に確保して 1 回の非ストリーミング推論を行い、確実に解放する。"""
        entry = self.acquire_model(model_id)
        try:
            return post_json_to_upstream(entry, path, body)
        finally:
            self.release_model(entry)

    def run_debate_chat(self, body: dict, debaters: list[str] | None = None, reason: str = "compressed KV-cached debate") -> dict:
        """複数モデルが各自の Prefix KV キャッシュ（cache_prompt=True）を保持しつつ、
        モデル間通信を超圧縮状態パケット（KISN-CS）に圧縮して自律議論・相互検証・最終統合する。"""
        cfg = self.orch_cfg
        assert cfg is not None
        self.orchestrated_requests += 1
        messages = body.get("messages") or []
        user_prompt = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_prompt = str(msg.get("content") or "")
                break

        planner_id = cfg.planner_model if cfg.planner_model in self.models else self.default_model_id
        if debaters and len(debaters) >= 2:
            chosen = [m for m in debaters if m in self.models][:3]
        else:
            # 既定では司令塔＋専門モデル（最大2〜3体）で多角議論する
            chosen = []
            for mid in [planner_id] + [s.model_id for s in cfg.specialists] + list(self.models.keys()):
                if mid in self.models and mid not in chosen:
                    chosen.append(mid)
                if len(chosen) >= 2:
                    break

        if len(chosen) < 2:
            return self.run_orchestrated_chat(body)

        temp = body.get("temperature", 0)
        round_max_tok = min(int(body.get("max_tokens") or cfg.debate_round_max_tokens), cfg.debate_round_max_tokens)
        n_rounds = max(2, int(cfg.debate_rounds))

        # 各モデル固有の会話履歴を保持（cache_prompt=True により Round 2 以降は圧縮差分のみ prefill）
        histories: dict[str, list[dict]] = {
            mid: [
                {
                    "role": "system",
                    "content": (
                        f"You are specialist model [{mid}] in a compressed multi-model peer review. "
                        "Emit ONLY compact strict JSON with keys: "
                        '{"verdict":"concise core answer","facts":["key fact 1","key fact 2"],'
                        '"caveat":"uncertainty or critique of peer","confidence":0.0-1.0}. '
                        "Be ultra-dense and factual. Use the user's language."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            for mid in chosen
        }
        transcript: list[dict] = []
        total_raw_bytes = 0
        total_pkt_bytes = 0
        t_all0 = time.monotonic()

        for r_idx in range(1, n_rounds + 1):
            t_r0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
                futs = {
                    mid: pool.submit(
                        self.call_model_once,
                        mid,
                        "/v1/chat/completions",
                        {
                            "messages": histories[mid],
                            "temperature": temp,
                            "max_tokens": round_max_tok,
                            "cache_prompt": True,
                        },
                    )
                    for mid in chosen
                }
                round_outputs = {mid: extract_assistant_text(f.result()[1]) for mid, f in futs.items()}
            round_ms = round((time.monotonic() - t_r0) * 1000.0, 1)

            # モデル出力を超圧縮パケット（KISN-CS）へ変換して帯域を削減する
            packets: dict[str, str] = {}
            pkt_stats: dict[str, dict] = {}
            for mid, txt in round_outputs.items():
                pkt, st = compress_state_packet(mid, txt)
                packets[mid] = pkt
                pkt_stats[mid] = st
                total_raw_bytes += st["raw_bytes"]
                total_pkt_bytes += st["packet_bytes"]

            transcript.append({
                "round": r_idx,
                "elapsed_ms": round_ms,
                "outputs": round_outputs,
                "compressed_packets": packets,
                "compression_stats": pkt_stats,
            })

            # 各モデルの Prefix KV を活かしたまま相手モデルの圧縮パケットだけを差分注入する
            for mid in chosen:
                histories[mid].append({"role": "assistant", "content": round_outputs[mid]})
                if r_idx < n_rounds:
                    peer_packets = "\n".join(packets[other] for other in chosen if other != mid)
                    histories[mid].append(
                        {
                            "role": "user",
                            "content": (
                                f"Peer compressed state packet(s) [KISN-CS Round {r_idx}]:\n{peer_packets}\n"
                                "Verify facts, flag any contradiction or omission, and emit your updated compact JSON."
                            ),
                        }
                    )

        # 最終統合（司令塔モデルが全ラウンドの圧縮パケット群から最終回答を復元・統合する）
        t_s0 = time.monotonic()
        compressed_bundle = "\n".join(
            f"R{entry['round']}: " + " | ".join(entry["compressed_packets"].values())
            for entry in transcript
        )
        synth_prompt = (
            "You are moderating a compressed multi-model peer-review debate. Expand and synthesize the "
            "compressed state packets (KISN-CS) below into one clear, accurate, complete answer for the user. "
            "Reply in the same language as the user's request.\n\n"
            f"User request:\n{user_prompt}\n\nCompressed debate packets:\n{compressed_bundle}"
        )
        _, synth_resp = self.call_model_once(
            planner_id,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": synth_prompt}],
                "temperature": 0,
                "max_tokens": cfg.synth_max_tokens,
                "cache_prompt": True,
            },
        )
        synth_ms = round((time.monotonic() - t_s0) * 1000.0, 1)
        total_ms = round((time.monotonic() - t_all0) * 1000.0, 1)
        agg_ratio = round(total_raw_bytes / max(1, total_pkt_bytes), 2)
        final_text = extract_assistant_text(synth_resp)
        if not final_text:
            # 上流コンテキスト超過等の万が一の空応答時は最終ラウンドの圧縮パケット群をフォールバック表示
            last_pkts = transcript[-1]["compressed_packets"] if transcript else {}
            final_text = "Synthesis fallback (latest compressed consensus):\n" + "\n".join(
                f"- {mid}: {pkt}" for mid, pkt in last_pkts.items()
            )

        if cfg.show_route_header:
            header = (
                f"> *[KISN Compressed Orchestra ({n_rounds} rounds, prefix-KV + KISN-CS {agg_ratio:.2f}x): "
                f"{' <-> '.join(chosen)} | {total_pkt_bytes}B/{total_raw_bytes}B | total {total_ms:.0f} ms | {reason}]*\n\n"
            )
            final_text = header + final_text

        meta_summary = {
            "route": "debate",
            "planner": planner_id,
            "targets": chosen,
            "rounds": n_rounds,
            "prefix_kv_cached": True,
            "compressed_state_protocol": "KISN-CS",
            "total_raw_bytes": total_raw_bytes,
            "total_packet_bytes": total_pkt_bytes,
            "compression_ratio": agg_ratio,
            "synth_ms": synth_ms,
            "total_ms": total_ms,
            "reason": reason,
            "ts": int(time.time()),
        }
        self.last_orchestration = meta_summary
        return {
            "id": f"chatcmpl-kisn-debate-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": cfg.debate_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": final_text},
                    "finish_reason": "stop",
                }
            ],
            "kisn_orchestration": dict(meta_summary, transcript=transcript),
        }

    def run_orchestrated_chat(self, body: dict) -> dict:
        """司令塔モデルで質問を分類し、fast / single / parallel のいずれかで自動回答する。"""
        cfg = self.orch_cfg
        assert cfg is not None
        self.orchestrated_requests += 1
        messages = body.get("messages") or []
        user_prompt = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_prompt = str(msg.get("content") or "")
                break

        available_specs = [s for s in cfg.specialists if s.model_id in self.models]
        planner_id = cfg.planner_model if cfg.planner_model in self.models else self.default_model_id
        fallback_id = cfg.fallback_model if cfg.fallback_model in self.models else planner_id

        # 1. 高速司令塔モデルでルーティング判定（fast / single / parallel）
        spec_lines = "\n".join(
            f'- "{s.model_id}" (role={s.role}): {s.description}' for s in available_specs
        )
        plan_prompt = (
            "You are a fast routing orchestrator. Choose the best execution plan for the user's request.\n"
            f"Fast local model: \"{planner_id}\" (greetings, simple translation, short definitions).\n"
            f"Available specialist models:\n{spec_lines or '- (none)'}\n\n"
            "Respond ONLY with strict JSON:\n"
            '{"route":"fast|single|parallel","targets":["model_id"],"reason":"short phrase"}\n'
            'Rules: use "fast" for trivial/quick queries; "single" for one specialist; '
            '"parallel" only when combining 2+ distinct domains or when a second opinion adds clear value.\n\n'
            f"User request: {user_prompt[:1200]}"
        )
        t_plan0 = time.monotonic()
        _, plan_resp = self.call_model_once(
            planner_id,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": plan_prompt}],
                "temperature": 0,
                "max_tokens": cfg.plan_max_tokens,
            },
        )
        plan_ms = (time.monotonic() - t_plan0) * 1000.0
        plan_obj = extract_json_object(extract_assistant_text(plan_resp))
        route = str(plan_obj.get("route") or "single").lower()
        reason = str(plan_obj.get("reason") or "auto").strip()
        raw_targets = plan_obj.get("targets") if isinstance(plan_obj.get("targets"), list) else []
        valid_targets = [t for t in raw_targets if isinstance(t, str) and t in self.models]

        max_tokens = int(body.get("max_tokens") or cfg.specialist_max_tokens)
        temp = body.get("temperature", 0)

        # 2. ルートに応じて単発または並列実行する
        if route == "fast" or not available_specs:
            chosen = [planner_id]
            _, ans_resp = self.call_model_once(
                planner_id,
                "/v1/chat/completions",
                {"messages": messages, "temperature": temp, "max_tokens": max_tokens},
            )
            final_text = extract_assistant_text(ans_resp)
            used_route = "fast"
        elif route == "debate" and len(valid_targets) >= 2:
            return self.run_debate_chat(body, debaters=valid_targets, reason=reason)
        elif route == "parallel" and len(valid_targets) >= 2:
            chosen = valid_targets[:3]
            with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
                futs = {
                    mid: pool.submit(
                        self.call_model_once,
                        mid,
                        "/v1/chat/completions",
                        {"messages": messages, "temperature": temp, "max_tokens": min(max_tokens, cfg.specialist_max_tokens)},
                    )
                    for mid in chosen
                }
                specialist_outputs = {
                    mid: extract_assistant_text(f.result()[1]) for mid, f in futs.items()
                }
            # 司令塔モデルで全スペシャリスト出力を統合する
            bundle = "\n\n".join(
                f"=== Specialist [{mid}] ===\n{txt}" for mid, txt in specialist_outputs.items()
            )
            synth_prompt = (
                "Synthesize a single accurate, clear, well-structured answer for the user by combining "
                "the specialist responses below. Reply in the same language as the user's request.\n\n"
                f"User request:\n{user_prompt}\n\n{bundle}"
            )
            _, synth_resp = self.call_model_once(
                planner_id,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": synth_prompt}],
                    "temperature": 0,
                    "max_tokens": cfg.synth_max_tokens,
                },
            )
            final_text = extract_assistant_text(synth_resp)
            used_route = "parallel"
        else:
            target_id = valid_targets[0] if valid_targets else fallback_id
            chosen = [target_id]
            _, ans_resp = self.call_model_once(
                target_id,
                "/v1/chat/completions",
                {"messages": messages, "temperature": temp, "max_tokens": max_tokens},
            )
            final_text = extract_assistant_text(ans_resp)
            used_route = "single"

        if cfg.show_route_header:
            header = f"> *[KISN Orchestra: `{used_route}` -> {', '.join(chosen)} | plan {plan_ms:.0f} ms | {reason}]*\n\n"
            final_text = header + final_text

        orch_meta = {
            "route": used_route,
            "planner": planner_id,
            "targets": chosen,
            "plan_ms": round(plan_ms, 1),
            "reason": reason,
            "ts": int(time.time()),
        }
        self.last_orchestration = orch_meta
        return {
            "id": f"chatcmpl-kisn-orch-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": cfg.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": final_text},
                    "finish_reason": "stop",
                }
            ],
            "kisn_orchestration": orch_meta,
        }

    def run_parallel_sot_chat(self, body: dict, on_chunk=None) -> dict:
        """回答の長さ・規模に応じて並列度を 3 段階自動切替する Skeleton-of-Thought 生成器。

        3 段階の自動ギアチェンジ:
          1. 短文（max_tokens <= sot_direct_max_tokens、または単純質問）-> K=1 直答（計画 0 ms / MTP ~80 tok/s）
          2. 中文（通常解説、500〜1,500 tok 帯）-> K=3..8（1 段目次並列 SoT、~125–145 tok/s）
          3. 長文（詳細レポート、max_tokens >= sot_hierarchical_min_tokens または scale="long"）
             -> K=12..32（2 段階層並列 Tree-SoT：親 4〜6 章を計画後、子 3〜4 節を並列計画し、
                最大 32 葉セクションを同時展開する。直列目次 14 秒の壁を ~1.5 秒へ短縮）
        同期・所有権:
          - on_chunk はこのメソッドの呼び出し元スレッドからのみ順序通りに呼ぶ。
            ThreadPoolExecutor 内のワーカースレッドは上流推論のみを行いソケットには触れない。
        """
        cfg = self.orch_cfg
        assert cfg is not None
        self.orchestrated_requests += 1

        messages = body.get("messages") or []
        user_prompt = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_prompt = str(msg.get("content") or "")
                break

        planner_id = cfg.planner_model if cfg.planner_model in self.models else self.default_model_id
        worker_id = cfg.sot_worker_model if cfg.sot_worker_model in self.models else planner_id
        temp = body.get("temperature", 0)
        req_max_tokens = body.get("max_tokens")
        explicit_budget = int(req_max_tokens) if req_max_tokens is not None else None
        total_budget = explicit_budget if explicit_budget is not None else cfg.sot_total_max_tokens
        max_sections = max(2, int(cfg.sot_max_sections))

        t_all0 = time.monotonic()

        def _finish_direct(plan_ms_val: float, plan_toks_val: int, direct_reason: str) -> dict:
            t_dir0 = time.monotonic()
            _, ans_resp = self.call_model_once(
                worker_id,
                "/v1/chat/completions",
                {
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": total_budget,
                    "cache_prompt": True,
                },
            )
            direct_ms = round((time.monotonic() - t_dir0) * 1000.0, 1)
            total_ms = round((time.monotonic() - t_all0) * 1000.0, 1)
            answer_tokens = extract_completion_tokens(ans_resp)
            answer_text = extract_assistant_text(ans_resp)
            eff_tps = round(answer_tokens / max(1e-3, total_ms / 1000.0), 2) if answer_tokens > 0 else 0.0
            header = ""
            if cfg.show_route_header:
                header = (
                    f"> *[KISN Parallel-SoT: `direct` ({direct_reason}) -> {worker_id} | "
                    f"plan {plan_ms_val:.0f} ms | total {total_ms:.0f} ms]*\n\n"
                )
            final_text = header + answer_text
            if on_chunk is not None and final_text:
                on_chunk(final_text)

            sot_meta = {
                "route": "sot_direct",
                "tier": "short",
                "reason": direct_reason,
                "planner": worker_id,
                "targets": [worker_id],
                "sections_count": 1,
                "plan_ms": plan_ms_val,
                "parallel_ms": direct_ms,
                "total_ms": total_ms,
                "plan_tokens": plan_toks_val,
                "sections_tokens": answer_tokens,
                "effective_tok_s": eff_tps,
                "ts": int(time.time()),
            }
            self.last_orchestration = sot_meta
            return {
                "id": f"chatcmpl-kisn-sot-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": cfg.sot_model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": final_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": answer_tokens},
                "timings": {
                    "predicted_n": answer_tokens,
                    "predicted_ms": total_ms,
                    "predicted_per_second": eff_tps,
                },
                "kisn_orchestration": sot_meta,
            }

        # Tier 1 ファストパス: 明示的に短い max_tokens（<= 256）なら目次生成を省略して K=1 即答する
        if explicit_budget is not None and explicit_budget <= cfg.sot_direct_max_tokens:
            return _finish_direct(0.0, 0, f"max_tokens={explicit_budget}<=direct_threshold")

        want_hierarchical = total_budget >= cfg.sot_hierarchical_min_tokens
        top_limit = max(2, int(cfg.sot_hier_max_chapters)) if want_hierarchical else max_sections
        top_min = 4 if want_hierarchical else 3

        # Stage 1a: 親目次（または通常目次）を作成し、direct / medium / long を判定する
        plan_prompt = (
            "You are a fast outline planner for length-adaptive parallel generation (Skeleton-of-Thought).\n"
            f"Decide whether the user request should be answered directly or split into {top_min} to "
            f"{top_limit} independent top-level sections/chapters.\n"
            "Respond ONLY with strict JSON:\n"
            '{"mode":"direct|parallel","scale":"short|medium|long","sections":["Title 1","Title 2",...]}\n'
            "Rules:\n"
            '- Use "direct" (scale:"short", sections:[]) for greetings, single-fact Q&A, short math, or 1-line translation.\n'
            '- Use "parallel" with ULTRA-SHORT, non-overlapping titles (3-8 words / <=15 chars each) in the user\'s exact language.\n'
            '- Set scale:"long" ONLY when the user explicitly requests an exhaustive, comprehensive, or multi-chapter deep-dive report.\n\n'
            f"User request:\n{user_prompt[:SOT_PLAN_USER_PREVIEW_CHARS]}"
        )
        t_plan0 = time.monotonic()
        _, plan_resp = self.call_model_once(
            worker_id,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": plan_prompt}],
                "temperature": 0,
                "max_tokens": cfg.sot_plan_max_tokens,
                "cache_prompt": True,
            },
        )
        plan_stage1_ms = round((time.monotonic() - t_plan0) * 1000.0, 1)
        plan_tokens = extract_completion_tokens(plan_resp)
        plan_text = extract_assistant_text(plan_resp)
        mode, sections = parse_sot_skeleton(plan_text, max_sections=top_limit)
        detected_scale = extract_sot_scale(plan_text)

        # 分割不要または 2 セクション未満なら単発直答へフォールバックする
        if mode == "direct" or len(sections) < 2:
            return _finish_direct(plan_stage1_ms, plan_tokens, "planner_direct")

        # max_tokens 未指定でも「詳細レポート」と判定された場合は自動で Tier 3（2段階層並列）へ昇格する
        if explicit_budget is None and detected_scale == "long":
            want_hierarchical = True
            total_budget = max(total_budget, DEFAULT_SOT_LONG_FALLBACK_TOKENS)

        # Stage 1b（Tier 3 長文のみ）: 各親章の子節リストを完全並列で生成する（計画時間を ~0.7s 追加に抑える）
        subplan_ms = 0.0
        leaf_tasks: list[dict] = []
        if want_hierarchical:
            chapters = sections[: max(2, int(cfg.sot_hier_max_chapters))]
            hier_cap = max(len(chapters), int(cfg.sot_hier_max_sections))
            desired_leaves = min(hier_cap, max(len(chapters) * 2, total_budget // 160))
            subs_per_chap = max(
                2,
                min(
                    int(cfg.sot_hier_subs_per_chapter),
                    max(2, round(desired_leaves / len(chapters))),
                ),
            )
            chap_outline_text = "\n".join(f"{ci}. {ct}" for ci, ct in enumerate(chapters, start=1))
            subplan_prefix = [
                {
                    "role": "system",
                    "content": (
                        "You are planning sub-sections for ONE chapter of a long structured report. "
                        'Respond ONLY with strict JSON: {"sections":["Sub 1","Sub 2",...]}. '
                        "Use the user's exact language. Keep EVERY title ultra-short (3-6 words / <=12 chars) "
                        "and strictly inside your assigned chapter."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original user request:\n{user_prompt[:SOT_PLAN_USER_PREVIEW_CHARS]}\n\n"
                        f"All chapters (planned in parallel):\n{chap_outline_text}"
                    ),
                },
            ]

            def _plan_chapter_subs(chap_idx: int, chap_title: str) -> tuple[list[str], int]:
                sub_msgs = list(subplan_prefix)
                sub_msgs.append(
                    {
                        "role": "user",
                        "content": (
                            f'Split Chapter {chap_idx} ("{chap_title}") into {subs_per_chap} concise, '
                            "non-overlapping sub-section titles."
                        ),
                    }
                )
                _, sub_resp = self.call_model_once(
                    worker_id,
                    "/v1/chat/completions",
                    {
                        "messages": sub_msgs,
                        "temperature": 0,
                        "max_tokens": cfg.sot_subplan_max_tokens,
                        "cache_prompt": True,
                    },
                )
                _, sub_titles = parse_sot_skeleton(
                    extract_assistant_text(sub_resp),
                    max_sections=subs_per_chap,
                )
                return sub_titles, extract_completion_tokens(sub_resp)

            t_sub0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(chapters)) as sub_pool:
                sub_futs = [
                    (ci, ct, sub_pool.submit(_plan_chapter_subs, ci, ct))
                    for ci, ct in enumerate(chapters, start=1)
                ]
                for ci, ct, sfut in sub_futs:
                    sub_titles, stoks = sfut.result()
                    plan_tokens += stoks
                    if len(sub_titles) < 2:
                        sub_titles = [ct]
                    for si, stitle in enumerate(sub_titles, start=1):
                        if len(leaf_tasks) >= hier_cap:
                            break
                        leaf_tasks.append(
                            {
                                "chapter_index": ci,
                                "chapter_title": ct,
                                "sub_index": si,
                                "label": f"{ci}.{si}" if len(sub_titles) >= 2 else str(ci),
                                "title": stitle,
                                "is_first_in_chapter": si == 1,
                            }
                        )
            subplan_ms = round((time.monotonic() - t_sub0) * 1000.0, 1)
        else:
            for idx, title in enumerate(sections, start=1):
                leaf_tasks.append(
                    {
                        "chapter_index": 0,
                        "chapter_title": "",
                        "sub_index": idx,
                        "label": str(idx),
                        "title": title,
                        "is_first_in_chapter": False,
                    }
                )

        plan_ms = round(plan_stage1_ms + subplan_ms, 1)

        # Stage 2: 葉セクションごとに必要最小限の目次（階層時は自章の子節のみ）を渡し、
        # K スロット合計の prefill トークン爆発を防ぎつつ全葉を並列生成する。
        chapter_sibling_outlines: dict[int, str] = {}
        if want_hierarchical:
            by_chap: dict[int, list[dict]] = {}
            for t in leaf_tasks:
                by_chap.setdefault(t["chapter_index"], []).append(t)
            for ci, items in by_chap.items():
                chapter_sibling_outlines[ci] = "\n".join(f"{x['label']} {x['title']}" for x in items)
        flat_outline_text = "\n".join(f"{t['label']}. {t['title']}" for t in leaf_tasks)
        leaf_system_prompt = (
            "You are writing ONE assigned section of a structured answer in parallel. "
            "Match the user's language. Write dense, accurate, directly useful content ONLY for your "
            "assigned section using concise paragraphs or bullet points. "
            "Do NOT emit markdown headings (# or ###), do NOT repeat the section title, "
            "do NOT cover other sections, and ALWAYS finish cleanly with a complete sentence."
        )
        target_section_tokens = max(
            MIN_SOT_SECTION_TOKENS,
            min(MAX_SOT_SECTION_TOKENS, max(1, total_budget // len(leaf_tasks))),
        )
        # 文途中で max_tokens 打ち切りになるのを防ぐため、指示目標より余裕を持たせた上限を渡す
        per_section_max_tokens = int(target_section_tokens * SOT_SECTION_HEADROOM_FACTOR)

        tier_name = "long_hierarchical" if want_hierarchical else "medium"
        route_name = "parallel_sot_hierarchical" if want_hierarchical else "parallel_sot"

        # 目次確定の瞬間にヘッダを先行配信し、体感 TTFT を短縮する
        assembled_parts: list[str] = []
        if cfg.show_route_header:
            plan_detail = (
                f"plan {plan_ms:.0f} ms ({plan_stage1_ms:.0f}+{subplan_ms:.0f} ms)"
                if want_hierarchical
                else f"plan {plan_ms:.0f} ms"
            )
            header = (
                f"> *[KISN Parallel-SoT ({tier_name}): {len(leaf_tasks)} sections in parallel -> {worker_id} | "
                f"{plan_detail} | target ~{target_section_tokens} tok/section]*\n\n"
            )
            assembled_parts.append(header)
            if on_chunk is not None:
                on_chunk(header)

        def _run_one_leaf(task: dict) -> dict:
            t_s0 = time.monotonic()
            if want_hierarchical:
                scope_outline = chapter_sibling_outlines.get(task["chapter_index"], "")
                chap_ctx = f' under Chapter {task["chapter_index"]} ("{task["chapter_title"]}")'
                outline_label = "Sibling sections in this chapter (written in parallel)"
            else:
                scope_outline = flat_outline_text
                chap_ctx = ""
                outline_label = "Full agreed outline (other sections are written in parallel)"
            sec_messages = [
                {"role": "system", "content": leaf_system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Original user request:\n{user_prompt}\n\n"
                        f"{outline_label}:\n{scope_outline}\n\n"
                        f'Write ONLY the body for Section {task["label"]}: "{task["title"]}"{chap_ctx}. '
                        f"Keep it concise (~{max(60, int(target_section_tokens * 0.75))} tokens, 3-5 tight bullets or "
                        "2 short paragraphs), no subheadings, and end cleanly with a complete sentence."
                    ),
                },
            ]
            _, sec_resp = self.call_model_once(
                worker_id,
                "/v1/chat/completions",
                {
                    "messages": sec_messages,
                    "temperature": temp,
                    "max_tokens": per_section_max_tokens,
                    "cache_prompt": True,
                },
            )
            sec_ms = round((time.monotonic() - t_s0) * 1000.0, 1)
            choices = sec_resp.get("choices") or []
            sec_finish = str(choices[0].get("finish_reason") or "stop") if choices else "stop"
            raw_body = extract_assistant_text(sec_resp)
            clean_body = strip_redundant_section_heading(raw_body, task["title"], task["label"])
            clean_body = trim_truncated_sentence(clean_body, sec_finish)
            return {
                "chapter_index": task["chapter_index"],
                "chapter_title": task["chapter_title"],
                "is_first_in_chapter": task["is_first_in_chapter"],
                "index": task["label"],
                "title": task["title"],
                "body": clean_body,
                "finish_reason": sec_finish,
                "tokens": extract_completion_tokens(sec_resp),
                "elapsed_ms": sec_ms,
            }

        t_par0 = time.monotonic()
        section_records: list[dict] = []
        sections_tokens = 0
        with ThreadPoolExecutor(max_workers=len(leaf_tasks)) as pool:
            futures = [pool.submit(_run_one_leaf, task) for task in leaf_tasks]
            # 読みやすさのため、1..K の順で完了し次第ストリームへ順次送出する
            for fut in futures:
                rec = fut.result()
                section_records.append(rec)
                sections_tokens += rec["tokens"]
                prefix_chap = (
                    f"## {rec['chapter_index']}. {rec['chapter_title']}\n\n"
                    if want_hierarchical and rec["is_first_in_chapter"] and rec["chapter_title"]
                    else ""
                )
                sep = " " if want_hierarchical and "." in rec["index"] else ". "
                block = f"{prefix_chap}### {rec['index']}{sep}{rec['title']}\n{rec['body']}\n\n"
                assembled_parts.append(block)
                if on_chunk is not None:
                    on_chunk(block)

        parallel_ms = round((time.monotonic() - t_par0) * 1000.0, 1)
        total_ms = round((time.monotonic() - t_all0) * 1000.0, 1)
        # 計画時間も含めた実測壁時計スループット（誇張なしのエンドツーエンド値）
        effective_tok_s = round(sections_tokens / max(1e-3, total_ms / 1000.0), 2) if sections_tokens > 0 else 0.0
        parallel_phase_tok_s = (
            round(sections_tokens / max(1e-3, parallel_ms / 1000.0), 2) if sections_tokens > 0 else 0.0
        )

        footer = (
            f"\n---\n*Parallel-SoT ({tier_name}) summary: {len(leaf_tasks)} parallel slots | "
            f"{sections_tokens} tokens in {total_ms / 1000.0:.2f}s wall "
            f"(plan {plan_ms:.0f} ms + parallel {parallel_ms:.0f} ms) = "
            f"**{effective_tok_s:.1f} tok/s** wall ({parallel_phase_tok_s:.1f} tok/s parallel phase)*"
        )
        if cfg.show_route_header and sections_tokens > 0:
            assembled_parts.append(footer)
            if on_chunk is not None:
                on_chunk(footer)

        final_text = "".join(assembled_parts).strip()
        sot_meta = {
            "route": route_name,
            "tier": tier_name,
            "planner": worker_id,
            "targets": [worker_id],
            "sections_count": len(leaf_tasks),
            "sections": [
                {
                    "index": r["index"],
                    "title": r["title"],
                    "finish_reason": r["finish_reason"],
                    "tokens": r["tokens"],
                    "elapsed_ms": r["elapsed_ms"],
                }
                for r in section_records
            ],
            "plan_ms": plan_ms,
            "plan_stage1_ms": plan_stage1_ms,
            "subplan_ms": subplan_ms,
            "parallel_ms": parallel_ms,
            "total_ms": total_ms,
            "plan_tokens": plan_tokens,
            "sections_tokens": sections_tokens,
            "effective_tok_s": effective_tok_s,
            "parallel_phase_tok_s": parallel_phase_tok_s,
            "ts": int(time.time()),
        }
        self.last_orchestration = sot_meta
        return {
            "id": f"chatcmpl-kisn-sot-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": cfg.sot_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": final_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": sections_tokens},
            "timings": {
                "predicted_n": sections_tokens,
                "predicted_ms": total_ms,
                "predicted_per_second": effective_tok_s,
            },
            "kisn_orchestration": sot_meta,
        }

    def build_models_payload(self) -> dict:
        now = int(time.time())
        data = []
        if self.orch_cfg is not None:
            data.append({
                "id": self.orch_cfg.model_id,
                "object": "model",
                "created": now,
                "owned_by": "kisnnoichigeki",
                "kisn_mode": "orchestrator",
                "kisn_arena_state": "ACTIVE",
            })
            if self.orch_cfg.debate_model_id:
                data.append({
                    "id": self.orch_cfg.debate_model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "kisnnoichigeki",
                    "kisn_mode": "orchestrator_debate",
                    "kisn_arena_state": "ACTIVE",
                })
            if self.orch_cfg.sot_model_id:
                data.append({
                    "id": self.orch_cfg.sot_model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "kisnnoichigeki",
                    "kisn_mode": "orchestrator_parallel_sot",
                    "kisn_arena_state": "ACTIVE",
                })
        for m in self.models.values():
            data.append({
                "id": m.model_id,
                "object": "model",
                "created": now,
                "owned_by": "kisnnoichigeki",
                "kisn_mode": m.mode,
                "kisn_arena_state": m.arena_state,
            })
        return {"object": "list", "data": data}

    def build_status_payload(self) -> dict:
        return {
            "host_memory": self.mem_reader(),
            "orchestrator": (
                {
                    "id": self.orch_cfg.model_id,
                    "debate_id": self.orch_cfg.debate_model_id,
                    "sot_id": self.orch_cfg.sot_model_id,
                    "planner_model": self.orch_cfg.planner_model,
                    "specialists": [s.model_id for s in self.orch_cfg.specialists],
                    "total_requests": self.orchestrated_requests,
                    "last_orchestration": self.last_orchestration,
                }
                if self.orch_cfg is not None
                else None
            ),
            "models": [
                {
                    "id": m.model_id,
                    "upstream": m.upstream,
                    "mode": m.mode,
                    "elastic_group": m.elastic_group,
                    "arena_state": m.arena_state,
                    "active_requests": m.active_requests,
                    "total_requests": m.total_requests,
                    "last_switch_ms": m.last_switch_ms,
                }
                for m in self.models.values()
            ],
        }


def make_handler(orchestrator: MultiModelOrchestrator):
    """MultiModelOrchestrator に紐づいた HTTP リクエストハンドラを生成する。"""

    class RouterHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[kisn-router] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, {"status": "ok"})
            elif path == "/v1/models":
                self._send_json(200, orchestrator.build_models_payload())
            elif path == "/kisn/status":
                self._send_json(200, orchestrator.build_status_payload())
            else:
                self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            req_model = str(body.get("model") or orchestrator.default_model_id)

            # 仮想オーケストレータモデル（auto / debate / parallel-sot）へのリクエスト処理
            is_auto = orchestrator.orch_cfg is not None and req_model == orchestrator.orch_cfg.model_id
            is_debate = (
                orchestrator.orch_cfg is not None
                and bool(orchestrator.orch_cfg.debate_model_id)
                and req_model == orchestrator.orch_cfg.debate_model_id
            )
            is_sot = (
                orchestrator.orch_cfg is not None
                and bool(orchestrator.orch_cfg.sot_model_id)
                and req_model == orchestrator.orch_cfg.sot_model_id
            )
            if is_auto or is_debate or is_sot:
                if body.get("stream"):
                    # 先に SSE ヘッダを返し、待機中は `: keep-alive` を定期送信して
                    # Cloudflare 等の 100 秒読取タイムアウト（Error 524）を防ぐ。
                    # ソケットへの書き込みはこの HTTP ハンドラスレッド単独が所有し、
                    # ワーカースレッドは queue へ不変タプルを積むだけとする。
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    event_q: queue.Queue = queue.Queue()
                    stream_id = f"chatcmpl-kisn-stream-{int(time.time() * 1000)}"
                    created_ts = int(time.time())

                    def _run_virtual() -> None:
                        try:
                            if is_debate:
                                res = orchestrator.run_debate_chat(body)
                            elif is_sot:
                                res = orchestrator.run_parallel_sot_chat(
                                    body,
                                    on_chunk=lambda txt: event_q.put(("chunk", txt)),
                                )
                            else:
                                res = orchestrator.run_orchestrated_chat(body)
                            event_q.put(("done", res))
                        except Exception as exc:
                            event_q.put(("error", str(exc)))

                    worker_th = threading.Thread(target=_run_virtual, daemon=True)
                    worker_th.start()

                    emitted_any = False
                    while True:
                        try:
                            kind, payload = event_q.get(timeout=DEFAULT_SSE_KEEPALIVE_SECONDS)
                        except queue.Empty:
                            try:
                                self.wfile.write(b": keep-alive\n\n")
                                self.wfile.flush()
                            except OSError:
                                return
                            continue

                        if kind == "chunk":
                            delta = {"content": payload}
                            if not emitted_any:
                                delta = {"role": "assistant", "content": payload}
                                emitted_any = True
                            try:
                                self.wfile.write(_build_sse_chunk(stream_id, created_ts, req_model, delta))
                                self.wfile.flush()
                            except OSError:
                                return
                        elif kind == "done":
                            result = payload
                            cid = result.get("id", stream_id)
                            cts = int(result.get("created", created_ts))
                            cmodel = result.get("model", req_model)
                            try:
                                if not emitted_any:
                                    content = extract_assistant_text(result)
                                    self.wfile.write(
                                        _build_sse_chunk(
                                            cid,
                                            cts,
                                            cmodel,
                                            {"role": "assistant", "content": content},
                                        )
                                    )
                                self.wfile.write(
                                    _build_sse_chunk(
                                        cid,
                                        cts,
                                        cmodel,
                                        {},
                                        finish_reason="stop",
                                        timings=result.get("timings"),
                                        usage=result.get("usage"),
                                    )
                                )
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                return
                            break
                        elif kind == "error":
                            try:
                                self.wfile.write(
                                    _build_sse_chunk(
                                        stream_id,
                                        created_ts,
                                        req_model,
                                        {"role": "assistant", "content": f"\n[Orchestration error: {payload}]"},
                                        finish_reason="stop",
                                    )
                                )
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                return
                            break
                    worker_th.join(timeout=1.0)
                    return

                try:
                    if is_debate:
                        result = orchestrator.run_debate_chat(body)
                    elif is_sot:
                        result = orchestrator.run_parallel_sot_chat(body)
                    else:
                        result = orchestrator.run_orchestrated_chat(body)
                except MemoryError as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(502, {"error": f"Orchestration error: {exc}"})
                    return

                self._send_json(200, result)
                return

            try:
                entry = orchestrator.acquire_model(req_model)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except MemoryError as exc:
                self._send_json(503, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(504, {"error": str(exc)})
                return

            try:
                if entry.strip_tools:
                    body.pop("tools", None)
                    body.pop("tool_choice", None)
                if entry.default_disable_thinking:
                    kwargs = body.setdefault("chat_template_kwargs", {})
                    if isinstance(kwargs, dict):
                        kwargs.setdefault("enable_thinking", False)
                if entry.upstream_model:
                    body["model"] = entry.upstream_model

                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                parsed = urllib.parse.urlsplit(entry.upstream)
                conn = http.client.HTTPConnection(
                    parsed.hostname,
                    parsed.port or 80,
                    timeout=DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
                )
                try:
                    conn.request(
                        "POST",
                        self.path,
                        body=encoded,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Length": str(len(encoded)),
                        },
                    )
                    resp = conn.getresponse()
                    self.send_response(resp.status)
                    ctype = resp.getheader("Content-Type", "application/json")
                    self.send_header("Content-Type", ctype)
                    if "text/event-stream" in ctype or body.get("stream"):
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read(STREAM_CHUNK_BYTES)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        data = resp.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(data)
                finally:
                    conn.close()
            except OSError as exc:
                self._send_json(502, {"error": f"Upstream error ({entry.model_id}): {exc}"})
            finally:
                orchestrator.release_model(entry)

    return RouterHandler


def load_config(config_path: Path) -> tuple[str, int, list[ModelEntry], OrchestratorConfig | None]:
    cfg = json.loads(config_path.read_text())
    host = str(cfg.get("listen_host", DEFAULT_LISTEN_HOST))
    port = int(cfg.get("listen_port", DEFAULT_LISTEN_PORT))
    models = []
    for item in cfg.get("models", []):
        models.append(
            ModelEntry(
                model_id=str(item["id"]),
                upstream=str(item["upstream"]),
                mode=str(item.get("mode", "always_hot")),
                elastic_group=str(item.get("elastic_group", "")),
                pid=int(item.get("pid", 0)),
                state_file=str(item.get("state_file", "")),
                min_free_gib=float(item.get("min_free_gib", DEFAULT_MIN_FREE_GIB)),
                strip_tools=bool(item.get("strip_tools", True)),
                default_disable_thinking=bool(item.get("default_disable_thinking", False)),
                upstream_model=str(item.get("upstream_model", "")),
            )
        )
    if not models:
        raise ValueError(f"No models defined in {config_path}")

    orch_raw = cfg.get("orchestrator")
    orch_cfg = None
    if isinstance(orch_raw, dict):
        specs = [
            SpecialistSpec(
                model_id=str(s["id"]),
                role=str(s.get("role", "specialist")),
                description=str(s.get("description", "")),
            )
            for s in orch_raw.get("specialists", [])
        ]
        orch_cfg = OrchestratorConfig(
            model_id=str(orch_raw.get("id", "kisn-orchestra-auto")),
            debate_model_id=str(orch_raw.get("debate_id", "kisn-orchestra-debate")),
            sot_model_id=str(orch_raw.get("sot_id", DEFAULT_SOT_MODEL_ID)),
            sot_worker_model=str(orch_raw.get("sot_worker_model", "")),
            sot_direct_max_tokens=int(orch_raw.get("sot_direct_max_tokens", DEFAULT_SOT_DIRECT_MAX_TOKENS)),
            sot_hierarchical_min_tokens=int(
                orch_raw.get("sot_hierarchical_min_tokens", DEFAULT_SOT_HIERARCHICAL_MIN_TOKENS)
            ),
            sot_max_sections=int(orch_raw.get("sot_max_sections", DEFAULT_SOT_MAX_SECTIONS)),
            sot_hier_max_chapters=int(orch_raw.get("sot_hier_max_chapters", DEFAULT_SOT_HIER_MAX_CHAPTERS)),
            sot_hier_subs_per_chapter=int(
                orch_raw.get("sot_hier_subs_per_chapter", DEFAULT_SOT_HIER_SUBS_PER_CHAPTER)
            ),
            sot_hier_max_sections=int(orch_raw.get("sot_hier_max_sections", DEFAULT_SOT_HIER_MAX_SECTIONS)),
            sot_plan_max_tokens=int(orch_raw.get("sot_plan_max_tokens", DEFAULT_SOT_PLAN_MAX_TOKENS)),
            sot_subplan_max_tokens=int(orch_raw.get("sot_subplan_max_tokens", DEFAULT_SOT_SUBPLAN_MAX_TOKENS)),
            sot_total_max_tokens=int(orch_raw.get("sot_total_max_tokens", DEFAULT_SOT_TOTAL_MAX_TOKENS)),
            planner_model=str(orch_raw.get("planner_model", models[0].model_id)),
            fallback_model=str(orch_raw.get("fallback_model", models[0].model_id)),
            specialists=specs,
            show_route_header=bool(orch_raw.get("show_route_header", True)),
            plan_max_tokens=int(orch_raw.get("plan_max_tokens", 96)),
            specialist_max_tokens=int(orch_raw.get("specialist_max_tokens", 768)),
            debate_round_max_tokens=int(orch_raw.get("debate_round_max_tokens", 384)),
            debate_rounds=int(orch_raw.get("debate_rounds", 2)),
            synth_max_tokens=int(orch_raw.get("synth_max_tokens", 1024)),
        )
    return host, port, models, orch_cfg


def main() -> None:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: python3 kisn_multimodel_router.py <models_config.json>\n")
        sys.exit(2)
    host, port, models, orch_cfg = load_config(Path(sys.argv[1]))
    orchestrator = MultiModelOrchestrator(models, orchestrator_cfg=orch_cfg)
    server = ThreadingHTTPServer((host, port), make_handler(orchestrator))
    orch_note = f" + orchestrator({orch_cfg.model_id})" if orch_cfg else ""
    print(
        f"[kisn-router] listening on http://{host}:{port} with {len(models)} models{orch_note}: "
        + ", ".join(f"{m.model_id}({m.mode})" for m in models),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
