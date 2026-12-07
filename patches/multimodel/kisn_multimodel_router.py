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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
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

            # 仮想オーケストレータモデル（kisn-orchestra-auto / kisn-orchestra-debate）へのリクエスト処理
            is_auto = orchestrator.orch_cfg is not None and req_model == orchestrator.orch_cfg.model_id
            is_debate = (
                orchestrator.orch_cfg is not None
                and bool(orchestrator.orch_cfg.debate_model_id)
                and req_model == orchestrator.orch_cfg.debate_model_id
            )
            if is_auto or is_debate:
                try:
                    result = (
                        orchestrator.run_debate_chat(body)
                        if is_debate
                        else orchestrator.run_orchestrated_chat(body)
                    )
                except MemoryError as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(502, {"error": f"Orchestration error: {exc}"})
                    return

                if body.get("stream"):
                    content = extract_assistant_text(result)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunk = {
                        "id": result["id"],
                        "object": "chat.completion.chunk",
                        "created": result["created"],
                        "model": result["model"],
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
                    }
                    end_chunk = {
                        "id": result["id"],
                        "object": "chat.completion.chunk",
                        "created": result["created"],
                        "model": result["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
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
