#!/usr/bin/env python3
"""KISNnoichigeki v5.1 — 3-Branch Adaptive Crossword Proxy (552B MoE / 748.49B incl. Engram).

責務 (Responsibility):
  - 単一 DGX Spark (GB10, Swap=0 B) 上の ds41_crossword_v51（同一プロセス内で並列検証と
    直接 AR エスカレーションの両方を実行）と、外部/ローカル小型ドラフタを接続し、
    3 分岐 Adaptive Crossword を OpenAI 互換 API (/v1/chat/completions) として提供する:
      * BRANCH_1_ADOPT           : 矛盾なし (valid% >= 90%, critical=None, severe <= ceiling, 非途中切れ) -> ドラフト即採用
      * BRANCH_2_LOCAL_PATCH     : 局所矛盾 (valid% >= 88%, 少数乖離) -> 小型局所修正 -> 552B 再検証
      * BRANCH_3A_FULL_AR        : 根本矛盾 / パッチ未解消 -> 552B 自身が先頭から直接 AR 再推論
      * BRANCH_3B_PREFIX_CONTINUE: 高忠実ドラフトの途中切れ -> 検証済み prefix から 552B が続きを AR 生成
  - V5 の弱点であった「修正上限到達時に未解消のドラフトをそのまま返す」挙動を廃止し、
    未解消時は必ず Branch 3 (552B 直接 AR, 追加メモリ 0 B) へ昇格させる。
  - デフォルト設定ではルーティング歪みを完全に無効化 (MID_TOPK=0, CACHE_BONUS=0.0) し、
    SM_121a Full-TC MXFP4 Batch-Union (TC_UNION=3) と M=768 / M_DEMAND=256 で
    高精度（552B 本来の推論能力回復）と実用速度（Branch 1/2 並列高速 + Branch 3 ~14–15 tok/s AR）を両立する。

ここでは扱わないこと (Out of Scope):
  - GGUF/pack/sketch の構築やモデル重みの改変。

所有権と同期不変条件 (Ownership & Synchronization Invariants):
  - Ds41AdaptiveV51Worker._lock が stdin/stdout パイプへのアクセスを直列化する。
  - HTTP サーバは並列受信可能だが、552B エンジン呼び出しは必ず 1 リクエストずつ実行される。
"""

from __future__ import annotations

import argparse
import json
import os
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
DS41_V51_BIN = Path(os.environ.get("KISN_DS41_V51_BIN", str(WORKDIR / "ds41_crossword_v51")))

DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 18427
DEFAULT_DRAFTER_URL = os.environ.get("KISN_DRAFTER_URL", "http://127.0.0.1:18399/v1/chat/completions")
DEFAULT_DRAFTER_MODEL = os.environ.get("KISN_DRAFTER_MODEL", "mlx-community/Qwen3-30B-A3B-4bit")
PUBLIC_MODEL_ID = "KISN-v5.1-DS41-552B-Adaptive-3Branch"

# High-fidelity v5.1 defaults: ZERO routing distortion (MID_TOPK=0, CACHE_BONUS=0.0), M=768, M_DEMAND=256
DEFAULT_ARENA_CACHE_GB = os.environ.get("LLAMA_UNIT_GPU_CACHE_GB", "68")
DEFAULT_UNIT_M = os.environ.get("LLAMA_UNIT_GPU_M", "768")
DEFAULT_UNIT_M_DEMAND = os.environ.get("LLAMA_UNIT_GPU_M_DEMAND", "256")
DEFAULT_UNIT_MID_TOPK = os.environ.get("LLAMA_UNIT_GPU_MID_TOPK", "0")
DEFAULT_UNIT_CACHE_BONUS = os.environ.get("LLAMA_UNIT_GPU_CACHE_BONUS", "0.0")
DEFAULT_UNIT_TC_UNION = os.environ.get("LLAMA_UNIT_GPU_TC_UNION", "3")
DEFAULT_UBATCH_TOKENS = os.environ.get("KISN_DS41_UBATCH", "512")

# 3-Branch Router thresholds (explicit units)
DEFAULT_RELAX_TOPK = 5
DEFAULT_RELAX_MARGIN_LOGITS = 2.0
OPENING_STYLE_GUARD_POS = 2
CRITICAL_DIGIT_MARGIN_LOGITS = 2.5
CRITICAL_GENERAL_MARGIN_LOGITS = 6.5

BRANCH1_MIN_VALID_PCT = 90.0
BRANCH1_MAX_SEVERE_BASE_COUNT = 4
BRANCH1_MAX_SEVERE_RATIO = 0.03
BRANCH2_MIN_VALID_PCT = 88.0
BRANCH2_MAX_SEVERE_WRINKLES = 5
BRANCH3B_MIN_PREFIX_VALID_PCT = 92.0

DRAFT_MAX_TOKENS_CAP = 512
MIN_DRAFT_TOKENS = 64
AR_ESCALATION_MIN_TOKENS = 1024
AR_ESCALATION_MAX_TOKENS = 1536
HTTP_TIMEOUT_SECONDS = 180


def escape_tab_field(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\r", "\\r").replace("\n", "\\n")


def format_ds41_official_nothink_prompt(system_prompt: str, user_prompt: str) -> str:
    """Bit-identical to DeepSeek-V4.1-Flash-1017 GGUF Jinja chat_template with thinking=false."""
    clean_sys = system_prompt.replace("/no_think", "").strip()
    return f"<｜begin▁of▁sentence｜>{clean_sys}<｜User｜>{user_prompt}<｜Assistant｜></think>"


def is_pure_markdown_noise(tok: str) -> bool:
    s = tok.strip()
    return (not s) or all(ch in "#*-_>`~:" for ch in s)


def compute_branch1_severe_ceiling(n_draft_tokens: int) -> int:
    """Proportional ceiling for non-critical style wrinkles so long clean drafts adopt cleanly."""
    return max(BRANCH1_MAX_SEVERE_BASE_COUNT, int(n_draft_tokens * BRANCH1_MAX_SEVERE_RATIO))


def pick_critical_wrinkle_v51(wrinkles: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select highest-severity factual/numeric/structural conflict for Branch 2 or Branch 3 routing."""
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
        if has_digit_conflict and margin >= CRITICAL_DIGIT_MARGIN_LOGITS:
            candidates.append((2, margin, w))
            continue
        if rank > DEFAULT_RELAX_TOPK and margin >= CRITICAL_GENERAL_MARGIN_LOGITS:
            candidates.append((1, margin, w))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def post_drafter(
    drafter_url: str,
    drafter_model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
) -> tuple[str, str, float]:
    """Call fast drafter endpoint and return (text, finish_reason, wall_seconds)."""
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


class Ds41AdaptiveV51Worker:
    """Single-process 552B/748.49B worker supporting BOTH parallel verify and direct AR escalation (Swap=0 B)."""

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
        self._lock = threading.Lock()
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
                str(DS41_V51_BIN),
                "-m", str(DS41_MODEL),
                "-c", "4096",
                "-b", "2048",
                "-ub", DEFAULT_UBATCH_TOKENS,
                "-ngl", "99",
            ],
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
            raise RuntimeError(f"ds41_crossword_v51 failed to start: {ready!r}")
        print(
            f"[DS41_V51_PROXY] Engine READY (CACHE_GB={self._cache_gb}, M={self._unit_m}, "
            f"M_DEMAND={self._unit_m_demand}, MID_TOPK={self._mid_topk}, CACHE_BONUS={self._cache_bonus}, "
            f"TC_UNION={DEFAULT_UNIT_TC_UNION}): {ready}",
            flush=True,
        )
        w0 = self.verify_board("Answer concisely.", "What is 2 + 2?", "4")
        print(f"[DS41_V51_PROXY] Arena warmup done in {w0.get('pass_seconds', 0.0):.1f}s", flush=True)

    def _send_cmd(self, cmd_line: str) -> dict[str, Any]:
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            if self._proc.poll() is not None:
                self._start_process()
            self._proc.stdin.write(cmd_line)
            self._proc.stdin.flush()
            raw = self._proc.stdout.readline().strip()
            if not raw:
                raise RuntimeError("Empty response from ds41_crossword_v51")
            return json.loads(raw)

    def verify_board(self, system_prompt: str, user_prompt: str, draft_text: str) -> dict[str, Any]:
        ds_prompt = format_ds41_official_nothink_prompt(system_prompt, user_prompt)
        req_line = (
            f"{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t"
            f"{escape_tab_field(ds_prompt)}\t{escape_tab_field(draft_text)}\n"
        )
        return self._send_cmd(req_line)

    def generate_ar(self, system_prompt: str, user_prompt: str, max_tokens: int, keep_prefix: str = "") -> dict[str, Any]:
        ds_prompt = format_ds41_official_nothink_prompt(system_prompt, user_prompt)
        req_line = (
            f"AR\t{int(max_tokens)}\t"
            f"{escape_tab_field(ds_prompt)}\t{escape_tab_field(keep_prefix)}\n"
        )
        return self._send_cmd(req_line)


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


def run_adaptive_v51_pipeline(
    engine: Ds41AdaptiveV51Worker,
    drafter_url: str,
    drafter_model: str,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    sys_text, user_text = extract_system_and_user(messages)
    draft_cap = min(DRAFT_MAX_TOKENS_CAP, max(MIN_DRAFT_TOKENS, req_max_tokens))

    # Ensure Qwen3 MLX drafter receives /no_think cleanly
    drafter_sys = sys_text if "/no_think" in sys_text else f"{sys_text} /no_think"
    draft_msgs = [
        {"role": "system", "content": drafter_sys},
        {"role": "user", "content": user_text},
    ]
    draft_text, finish_reason, draft_s = post_drafter(drafter_url, drafter_model, draft_msgs, max_tokens=draft_cap)
    draft_truncated = (finish_reason == "length")

    # Pass 1: Parallel 552B/748.49B Crossword Verification
    ev1 = engine.verify_board(sys_text, user_text, draft_text)
    if "error" in ev1:
        return draft_text, {"branch": "FALLBACK_UNVERIFIED", "error": ev1}

    n_d1 = int(ev1.get("n_draft") or 0)
    valid_pct1 = 100.0 * int(ev1.get("valid_count") or 0) / max(1, n_d1)
    severe1 = int(ev1.get("severe_count") or 0)
    sev_cap1 = compute_branch1_severe_ceiling(n_d1)
    crit1 = pick_critical_wrinkle_v51(ev1.get("wrinkles") or [])
    verify_s = float(ev1.get("pass_seconds") or 0.0)
    verify_tot_tps = float(ev1.get("total_tok_per_sec") or 0.0)
    verify_draft_tps = float(ev1.get("draft_tok_per_sec") or 0.0)

    final_text = draft_text
    branch = "BRANCH_1_ADOPT"
    reason = "clean_pass1"
    patches: list[str] = []
    rounds_used = 1
    ar_info: dict[str, Any] = {}
    final_valid_pct = valid_pct1
    final_toks = n_d1

    # ---- 3-Branch Decision Router (KISN v5.1 Adaptive Crossword) ----
    if (
        not draft_truncated
        and valid_pct1 >= BRANCH1_MIN_VALID_PCT
        and crit1 is None
        and severe1 <= sev_cap1
    ):
        # Branch 1: Clean agreement -> adopt verified draft immediately
        branch = "BRANCH_1_ADOPT"
        reason = f"valid={valid_pct1:.1f}%,sev={severe1}<={sev_cap1}"
    elif (
        not draft_truncated
        and valid_pct1 >= BRANCH2_MIN_VALID_PCT
        and crit1 is not None
        and severe1 <= BRANCH2_MAX_SEVERE_WRINKLES
    ):
        # Branch 2: Isolated local contradiction -> 1 drafter patch + mandatory 552B re-verify
        dp = str(crit1.get("draft_piece") or "")
        tp = str(crit1.get("top1_piece") or "")
        margin = float(crit1.get("margin", 0.0))
        patches.append(f"`{dp}`→`{tp}` (m={margin:.1f})")
        patched_text, patch_fin, rep_s = post_drafter(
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
        ev2 = engine.verify_board(sys_text, user_text, patched_text)
        if "error" not in ev2:
            verify_s += float(ev2.get("pass_seconds") or 0.0)
            verify_tot_tps = float(ev2.get("total_tok_per_sec") or verify_tot_tps)
            verify_draft_tps = float(ev2.get("draft_tok_per_sec") or verify_draft_tps)
            n_d2 = int(ev2.get("n_draft") or 0)
            valid_pct2 = 100.0 * int(ev2.get("valid_count") or 0) / max(1, n_d2)
            severe2 = int(ev2.get("severe_count") or 0)
            sev_cap2 = compute_branch1_severe_ceiling(n_d2)
            crit2 = pick_critical_wrinkle_v51(ev2.get("wrinkles") or [])
            if (
                patch_fin != "length"
                and valid_pct2 >= BRANCH1_MIN_VALID_PCT
                and crit2 is None
                and severe2 <= sev_cap2
            ):
                branch = "BRANCH_2_LOCAL_PATCH"
                reason = f"patched_verified(valid={valid_pct2:.1f}%,sev={severe2})"
                final_text = patched_text
                final_valid_pct = valid_pct2
                final_toks = n_d2
            else:
                # Patch failed to satisfy 552B -> Escalate to Branch 3A (Clean-Slate 552B AR)!
                branch = "BRANCH_3A_FULL_AR"
                reason = f"patch_unresolved(valid2={valid_pct2:.1f}%,sev2={severe2})"
        else:
            branch = "BRANCH_3A_FULL_AR"
            reason = "patch_verify_error"
    else:
        # Fundamental contradiction OR truncated draft -> Branch 3!
        if (
            draft_truncated
            and valid_pct1 >= BRANCH3B_MIN_PREFIX_VALID_PCT
            and crit1 is None
            and severe1 <= sev_cap1
        ):
            branch = "BRANCH_3B_PREFIX_CONTINUE"
            reason = f"truncated_clean_prefix(valid={valid_pct1:.1f}%,sev={severe1})"
        else:
            branch = "BRANCH_3A_FULL_AR"
            reason = (
                f"fundamental_divergence(valid={valid_pct1:.1f}%,sev={severe1},"
                f"trunc={draft_truncated},crit={crit1 is not None})"
            )

    # Execute Branch 3 (In-Process 552B/748.49B Direct AR Escalation, 0 extra memory) if selected
    if branch in ("BRANCH_3A_FULL_AR", "BRANCH_3B_PREFIX_CONTINUE"):
        ar_cap = min(AR_ESCALATION_MAX_TOKENS, max(AR_ESCALATION_MIN_TOKENS, req_max_tokens))
        if branch == "BRANCH_3B_PREFIX_CONTINUE":
            rem_cap = max(256, ar_cap - n_d1)
            ar_res = engine.generate_ar(sys_text, user_text, max_tokens=rem_cap, keep_prefix=draft_text)
            if "error" not in ar_res:
                final_text = draft_text + str(ar_res.get("text") or "")
                final_toks = n_d1 + int(ar_res.get("n_gen") or 0)
                ar_info = ar_res
            else:
                branch = "FALLBACK_UNVERIFIED"
                reason = f"ar_error:{ar_res.get('error')}"
        else:
            ar_res = engine.generate_ar(sys_text, user_text, max_tokens=ar_cap, keep_prefix="")
            if "error" not in ar_res:
                final_text = str(ar_res.get("text") or "").strip()
                final_toks = int(ar_res.get("n_gen") or 0)
                ar_info = ar_res
            else:
                branch = "FALLBACK_UNVERIFIED"
                reason = f"ar_error:{ar_res.get('error')}"

    e2e_s = time.perf_counter() - t0
    e2e_tps = final_toks / max(0.05, e2e_s)

    ar_note = ""
    if ar_info:
        ar_note = (
            f" | 552B AR: `{ar_info.get('n_gen', 0)} tok` in `{ar_info.get('gen_seconds', 0.0):.1f}s` "
            f"(`{ar_info.get('ar_tok_per_sec', 0.0):.1f} tok/s`, eog={ar_info.get('hit_eog')})"
        )
    patch_note = f" | patched: {', '.join(patches)}" if patches else ""

    banner = (
        f"> **[KISN v5.1 Adaptive 3-Branch | 552B/748.49B DS41]** "
        f"`{branch}` (`{reason}`) | `{rounds_used}-pass {final_toks} tok` "
        f"(`{verify_s:.2f}s` verify: **`{verify_draft_tps:.1f}` draft / `{verify_tot_tps:.1f}` total tok/s**{ar_note} | "
        f"**E2E `{e2e_tps:.1f} tok/s`** (`{e2e_s:.1f}s`) | `{final_valid_pct:.1f}%` valid{patch_note})\n\n"
    )
    meta = {
        "version": "v5.1",
        "branch": branch,
        "reason": reason,
        "rounds": rounds_used,
        "n_draft_pass1": n_d1,
        "valid_pct_pass1": round(valid_pct1, 2),
        "severe_pass1": severe1,
        "severe_cap_pass1": sev_cap1,
        "draft_truncated": draft_truncated,
        "final_toks": final_toks,
        "draft_s": round(draft_s, 3),
        "verify_s": round(verify_s, 3),
        "verify_draft_tps": round(verify_draft_tps, 2),
        "verify_total_tps": round(verify_tot_tps, 2),
        "ar_n_gen": int(ar_info.get("n_gen") or 0) if ar_info else 0,
        "ar_gen_s": round(float(ar_info.get("gen_seconds") or 0.0), 3) if ar_info else 0.0,
        "ar_tps": round(float(ar_info.get("ar_tok_per_sec") or 0.0), 2) if ar_info else 0.0,
        "ar_hit_eog": bool(ar_info.get("hit_eog")) if ar_info else None,
        "e2e_s": round(e2e_s, 3),
        "e2e_tps": round(e2e_tps, 2),
        "patches": patches,
    }
    return banner + final_text, meta


def make_handler(engine: Ds41AdaptiveV51Worker, drafter_url: str, drafter_model: str):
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
                self._send_json(200, {"status": "ok", "version": "v5.1", "model": PUBLIC_MODEL_ID})
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(200, {"object": "list", "data": [{"id": PUBLIC_MODEL_ID, "object": "model"}]})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages") or []
            req_max_tokens = int(body.get("max_tokens") or 512)
            full_text, meta = run_adaptive_v51_pipeline(
                engine, drafter_url, drafter_model, messages, req_max_tokens
            )
            resp = {
                "id": f"chatcmpl-v51-{int(time.time() * 1000)}",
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
                "usage": {"completion_tokens": meta["final_toks"]},
                "timings": {"predicted_n": meta["final_toks"], "predicted_per_second": meta["e2e_tps"]},
                "kisn_v51": meta,
            }
            self._send_json(200, resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[DS41_V51_HTTP] {fmt % args}", flush=True)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="KISNnoichigeki v5.1 3-Branch Adaptive Crossword Proxy")
    ap.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    ap.add_argument("--drafter-url", default=DEFAULT_DRAFTER_URL)
    ap.add_argument("--drafter-model", default=DEFAULT_DRAFTER_MODEL)
    ap.add_argument("--cache-gb", default=DEFAULT_ARENA_CACHE_GB)
    ap.add_argument("--unit-m", default=DEFAULT_UNIT_M)
    ap.add_argument("--unit-m-demand", default=DEFAULT_UNIT_M_DEMAND)
    ap.add_argument("--mid-topk", default=DEFAULT_UNIT_MID_TOPK)
    ap.add_argument("--cache-bonus", default=DEFAULT_UNIT_CACHE_BONUS)
    ap.add_argument("--stderr-log", default="/tmp/kisn_v51/ds41_v51_engine_stderr.log")
    args = ap.parse_args()

    engine = Ds41AdaptiveV51Worker(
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
        f"[DS41_V51_PROXY] Listening on http://{args.host}:{args.port} -> drafter={args.drafter_url}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
