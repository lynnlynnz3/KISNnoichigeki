#!/usr/bin/env python3
"""KISNnoichigeki v5.2 — 3-Branch Adaptive Crossword + Branch 3C Step-Level Partial AR Proxy
(552B MoE Backbone / 748.49B incl. Engram, Zero-Reprefill KV/CSA Reuse, Fail-Closed).

責務 (Responsibility):
  - 単一 DGX Spark (GB10, Swap=0 B) 上の ds41_crossword_v52（同一プロセス内で並列検証・
    KV/CSA ロールバック再利用 AR・純粋 AR を実行）と小型ドラフタを接続し、以下を提供する:
      * POST /v1/chat/completions          : KISN v5.2 Adaptive 3-Branch (+ 3C Partial AR)
          - BRANCH_1_ADOPT            : 矛盾なし -> 検証済みドラフト即採用
          - BRANCH_2_LOCAL_PATCH      : 単一孤立矛盾 -> 小型局所修正 -> 552B 必須再検証
          - BRANCH_3B_PREFIX_CONTINUE : 高忠実ドラフトの途中切れ -> KV 再利用で続きを 552B AR 生成
          - BRANCH_3C_PARTIAL_AR      : ステップ境界まで前半が妥当 -> 乖離直前のステップ境界へ
                                        KV/CSA ロールバックし、後半のみ 552B 直接 AR 再推論
          - BRANCH_3A_FULL_AR         : 冒頭からの根本矛盾 -> プロンプト KV 再利用で先頭から 552B AR
      * POST /v1/pure_ar/chat/completions  : Arm 6 対照実験用（同一エンジン・同一カーネル設定・
                                             同一プロンプト・同一 max_tokens の純粋 552B AR）
  - 厳格 fail-closed 設計 (allow_unverified_fallback=False): 検証エラーまたは AR エラー時は
    未検証ドラフトを HTTP 200 で返さず、必ず HTTP 503 Service Unavailable を返す。

ここでは扱わないこと (Out of Scope):
  - GGUF/pack/sketch の構築やモデル重みの改変。

所有権と同期不変条件 (Ownership & Synchronization Invariants):
  - Ds41AdaptiveV52Worker._lock が stdin/stdout パイプおよび直前 VERIFY の KV 状態を
    パイプライン単位で排他所有する（VERIFY → AR_FROM_VERIFY の間に別リクエストが割り込まない）。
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
DS41_V52_BIN = Path(os.environ.get("KISN_DS41_V52_BIN", str(WORKDIR / "ds41_crossword_v52")))

DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 18427
DEFAULT_DRAFTER_URL = os.environ.get("KISN_DRAFTER_URL", "http://127.0.0.1:18399/v1/chat/completions")
DEFAULT_DRAFTER_MODEL = os.environ.get("KISN_DRAFTER_MODEL", "mlx-community/Qwen3-30B-A3B-4bit")
PUBLIC_MODEL_ID = "KISN-v5.2-DS41-552B-Adaptive-3C"
PURE_AR_MODEL_ID = "KISN-v5.2-DS41-552B-PureAR-Arm6"

# High-fidelity v5.2 defaults: ZERO routing distortion (MID_TOPK=0, CACHE_BONUS=0.0), M=768, M_DEMAND=256
DEFAULT_ARENA_CACHE_GB = os.environ.get("LLAMA_UNIT_GPU_CACHE_GB", "68")
DEFAULT_UNIT_M = os.environ.get("LLAMA_UNIT_GPU_M", "768")
DEFAULT_UNIT_M_DEMAND = os.environ.get("LLAMA_UNIT_GPU_M_DEMAND", "256")
DEFAULT_UNIT_MID_TOPK = os.environ.get("LLAMA_UNIT_GPU_MID_TOPK", "0")
DEFAULT_UNIT_CACHE_BONUS = os.environ.get("LLAMA_UNIT_GPU_CACHE_BONUS", "0.0")
DEFAULT_UNIT_TC_UNION = os.environ.get("LLAMA_UNIT_GPU_TC_UNION", "3")
DEFAULT_UBATCH_TOKENS = os.environ.get("KISN_DS41_UBATCH", "768")
DEFAULT_RS_SEQ_SNAPSHOTS = os.environ.get("KISN_DS41_RS_SEQ", "576")

# Adaptive Router thresholds (explicit units)
DEFAULT_RELAX_TOPK = 5
DEFAULT_RELAX_MARGIN_LOGITS = 2.0

BRANCH1_MIN_VALID_PCT = 90.0
BRANCH1_MAX_SEVERE_BASE_COUNT = 4
BRANCH1_MAX_SEVERE_RATIO = 0.03
BRANCH2_MIN_VALID_PCT = 88.0
BRANCH2_MAX_CRITICAL_COUNT = 1
BRANCH2_MAX_SEVERE_WRINKLES = 5
BRANCH3B_MIN_PREFIX_VALID_PCT = 92.0

DRAFT_MAX_TOKENS_CAP = 512
MIN_DRAFT_TOKENS = 64
HTTP_TIMEOUT_SECONDS = 180


class EngineVerificationError(RuntimeError):
    """Fail-closed exception raised when 552B verify or AR fails (never returns unverified text)."""


def escape_tab_field(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\r", "\\r").replace("\n", "\\n")


def format_ds41_official_nothink_prompt(system_prompt: str, user_prompt: str) -> str:
    """Bit-identical to DeepSeek-V4.1-Flash-1017 GGUF Jinja chat_template with thinking=false."""
    clean_sys = system_prompt.replace("/no_think", "").strip()
    return f"<｜begin▁of▁sentence｜>{clean_sys}<｜User｜>{user_prompt}<｜Assistant｜></think>"


def compute_branch1_severe_ceiling(n_draft_tokens: int) -> int:
    """Proportional ceiling for non-critical style wrinkles so long clean drafts adopt cleanly."""
    return max(BRANCH1_MAX_SEVERE_BASE_COUNT, int(n_draft_tokens * BRANCH1_MAX_SEVERE_RATIO))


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


class Ds41AdaptiveV52Worker:
    """Single-process 552B/748.49B worker supporting VERIFY, KV-reused AR_FROM_VERIFY, and Pure AR (Swap=0 B)."""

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
                str(DS41_V52_BIN),
                "-m", str(DS41_MODEL),
                "-c", "4096",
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
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if not ready or '"ready":true' not in ready:
            raise RuntimeError(f"ds41_crossword_v52 failed to start: {ready!r}")
        print(
            f"[DS41_V52_PROXY] Engine READY (CACHE_GB={self._cache_gb}, M={self._unit_m}, "
            f"M_DEMAND={self._unit_m_demand}, MID_TOPK={self._mid_topk}, CACHE_BONUS={self._cache_bonus}, "
            f"TC_UNION={DEFAULT_UNIT_TC_UNION}, ub={DEFAULT_UBATCH_TOKENS}, rs_seq={DEFAULT_RS_SEQ_SNAPSHOTS}): {ready}",
            flush=True,
        )
        # Warmup Arena + run mathematical self-test of DSV4 KV/CSA seq_rm rollback exactness!
        t_w0 = time.perf_counter()
        self.kv_check_result = self._send_cmd_unlocked("CHECK_KV_REUSE\t0\t0\t0\n")
        print(
            f"[DS41_V52_PROXY] Arena warmup + KV/CSA rollback exactness gate done in "
            f"{time.perf_counter() - t_w0:.1f}s: {json.dumps(self.kv_check_result)}",
            flush=True,
        )

    def _send_cmd_unlocked(self, cmd_line: str) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        if self._proc.poll() is not None:
            self._start_process()
        self._proc.stdin.write(cmd_line)
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline().strip()
        if not raw:
            raise EngineVerificationError("Empty response from ds41_crossword_v52")
        return json.loads(raw)

    def verify_board_unlocked(self, system_prompt: str, user_prompt: str, draft_text: str) -> dict[str, Any]:
        ds_prompt = format_ds41_official_nothink_prompt(system_prompt, user_prompt)
        req_line = (
            f"{DEFAULT_RELAX_TOPK}\t{DEFAULT_RELAX_MARGIN_LOGITS}\t"
            f"{escape_tab_field(ds_prompt)}\t{escape_tab_field(draft_text)}\n"
        )
        return self._send_cmd_unlocked(req_line)

    def generate_ar_from_verify_unlocked(self, max_tokens: int, keep_draft_tokens: int) -> dict[str, Any]:
        req_line = f"AR_FROM_VERIFY\t{int(max_tokens)}\t{int(keep_draft_tokens)}\t0\n"
        return self._send_cmd_unlocked(req_line)

    def generate_clean_ar_unlocked(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        keep_prefix: str = "",
    ) -> dict[str, Any]:
        ds_prompt = format_ds41_official_nothink_prompt(system_prompt, user_prompt)
        req_line = (
            f"AR\t{int(max_tokens)}\t"
            f"{escape_tab_field(ds_prompt)}\t{escape_tab_field(keep_prefix)}\n"
        )
        return self._send_cmd_unlocked(req_line)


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
    engine: Ds41AdaptiveV52Worker,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Controlled Arm 6: Pure 552B/748.49B AR on the exact same engine, kernel knobs, prompt, and max_tokens."""
    t0 = time.perf_counter()
    sys_text, user_text = extract_system_and_user(messages)
    ar_cap = max(1, int(req_max_tokens))
    with engine.pipeline_lock:
        ar_res = engine.generate_clean_ar_unlocked(sys_text, user_text, max_tokens=ar_cap, keep_prefix="")
    if "error" in ar_res:
        raise EngineVerificationError(f"Pure AR Arm6 error: {ar_res}")
    e2e_s = time.perf_counter() - t0
    text = str(ar_res.get("text") or "").strip()
    n_gen = int(ar_res.get("n_gen") or 0)
    meta = {
        "version": "v5.2",
        "mode": "PURE_AR_ARM6",
        "n_prompt": int(ar_res.get("n_prompt") or 0),
        "final_toks": n_gen,
        "prefill_s": round(float(ar_res.get("prefill_seconds") or 0.0), 3),
        "ar_gen_s": round(float(ar_res.get("gen_seconds") or 0.0), 3),
        "ar_tps": round(float(ar_res.get("ar_tok_per_sec") or 0.0), 2),
        "ar_hit_eog": bool(ar_res.get("hit_eog")),
        "e2e_s": round(e2e_s, 3),
        "e2e_tps": round(n_gen / max(0.05, e2e_s), 2),
    }
    return text, meta


def run_adaptive_v52_pipeline(
    engine: Ds41AdaptiveV52Worker,
    drafter_url: str,
    drafter_model: str,
    messages: list[dict[str, Any]],
    req_max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    sys_text, user_text = extract_system_and_user(messages)
    total_budget = max(MIN_DRAFT_TOKENS, int(req_max_tokens))
    draft_cap = min(DRAFT_MAX_TOKENS_CAP, total_budget)

    # Ensure Qwen3 MLX drafter receives /no_think cleanly
    drafter_sys = sys_text if "/no_think" in sys_text else f"{sys_text} /no_think"
    draft_msgs = [
        {"role": "system", "content": drafter_sys},
        {"role": "user", "content": user_text},
    ]
    draft_text, finish_reason, draft_s = post_drafter(drafter_url, drafter_model, draft_msgs, max_tokens=draft_cap)
    draft_truncated = (finish_reason == "length")

    # Serialize VERIFY + optional Branch 3 KV-reused AR so KV state cannot be clobbered by another request
    with engine.pipeline_lock:
        ev1 = engine.verify_board_unlocked(sys_text, user_text, draft_text)
        if "error" in ev1:
            raise EngineVerificationError(f"Pass-1 verify failed (fail-closed): {ev1}")

        n_d1 = int(ev1.get("n_draft") or 0)
        valid_pct1 = 100.0 * int(ev1.get("valid_count") or 0) / max(1, n_d1)
        severe1 = int(ev1.get("severe_count") or 0)
        crit_cnt1 = int(ev1.get("critical_count") or 0)
        worst_crit1 = ev1.get("worst_critical")
        sev_cap1 = compute_branch1_severe_ceiling(n_d1)
        safe_pref_toks = int(ev1.get("safe_prefix_tokens") or 0)
        safe_pref_valid = float(ev1.get("safe_prefix_valid_pct") or 0.0)
        safe_pref_text = str(ev1.get("safe_prefix_text") or "")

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
        kept_prefix_toks = 0
        kept_prefix_text = ""

        # ---- Adaptive Router (Branch 1 / 2 / 3B / 3C / 3A, Full-Sequence Critical Gate) ----
        if (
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
            # Branch 2: Single isolated critical conflict -> 1 drafter patch + mandatory 552B Pass-2 re-verify
            dp = str(worst_crit1.get("draft_piece") or "")
            tp = str(worst_crit1.get("top1_piece") or "")
            margin = float(worst_crit1.get("margin", 0.0))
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
            ev2 = engine.verify_board_unlocked(sys_text, user_text, patched_text)
            if "error" in ev2:
                raise EngineVerificationError(f"Pass-2 verify failed (fail-closed): {ev2}")

            verify_s += float(ev2.get("pass_seconds") or 0.0)
            verify_tot_tps = float(ev2.get("total_tok_per_sec") or verify_tot_tps)
            verify_draft_tps = float(ev2.get("draft_tok_per_sec") or verify_draft_tps)
            n_d2 = int(ev2.get("n_draft") or 0)
            valid_pct2 = 100.0 * int(ev2.get("valid_count") or 0) / max(1, n_d2)
            severe2 = int(ev2.get("severe_count") or 0)
            crit_cnt2 = int(ev2.get("critical_count") or 0)
            sev_cap2 = compute_branch1_severe_ceiling(n_d2)
            safe_pref_toks2 = int(ev2.get("safe_prefix_tokens") or 0)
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
                final_valid_pct = valid_pct2
                final_toks = n_d2
            elif safe_pref_toks2 > 0:
                branch = "BRANCH_3C_PARTIAL_AR"
                kept_prefix_toks = safe_pref_toks2
                kept_prefix_text = safe_pref_text2
                reason = f"patch_unresolved_partial_ar(keep={safe_pref_toks2}/{n_d2}t,pvalid={safe_pref_valid2:.1f}%)"
            else:
                branch = "BRANCH_3A_FULL_AR"
                kept_prefix_toks = 0
                reason = f"patch_unresolved_full_ar(valid2={valid_pct2:.1f}%,crit2={crit_cnt2},sev2={severe2})"
        else:
            # Escalate to Branch 3 (3B prefix continue / 3C step-level partial AR / 3A full AR)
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
            elif safe_pref_toks > 0:
                branch = "BRANCH_3C_PARTIAL_AR"
                kept_prefix_toks = safe_pref_toks
                kept_prefix_text = safe_pref_text
                reason = (
                    f"step_prefix_rollback(keep={safe_pref_toks}/{n_d1}t,"
                    f"pvalid={safe_pref_valid:.1f}%,div_pos={ev1.get('first_divergence_pos')})"
                )
            else:
                branch = "BRANCH_3A_FULL_AR"
                kept_prefix_toks = 0
                reason = (
                    f"fundamental_divergence(valid={valid_pct1:.1f}%,crit={crit_cnt1},"
                    f"sev={severe1},trunc={draft_truncated},div_pos={ev1.get('first_divergence_pos')})"
                )

        # Execute Branch 3 (KV-Reused In-Process 552B/748.49B Direct AR, Exact Token-Budget Parity)
        if branch in ("BRANCH_3A_FULL_AR", "BRANCH_3B_PREFIX_CONTINUE", "BRANCH_3C_PARTIAL_AR"):
            rem_cap = max(1, total_budget - kept_prefix_toks)
            ar_res = engine.generate_ar_from_verify_unlocked(max_tokens=rem_cap, keep_draft_tokens=kept_prefix_toks)
            if "error" in ar_res:
                raise EngineVerificationError(f"Branch 3 AR failed (fail-closed): {ar_res}")
            ar_text = str(ar_res.get("text") or "")
            if kept_prefix_toks > 0:
                final_text = kept_prefix_text + ar_text
            else:
                final_text = ar_text.strip()
            final_toks = kept_prefix_toks + int(ar_res.get("n_gen") or 0)
            ar_info = ar_res

    e2e_s = time.perf_counter() - t0
    e2e_tps = final_toks / max(0.05, e2e_s)

    ar_note = ""
    if ar_info:
        kv_tag = "KV-reused" if ar_info.get("kv_reused") else f"reprefill {ar_info.get('prefill_seconds', 0.0):.1f}s"
        ar_note = (
            f" | 552B AR: `{ar_info.get('n_gen', 0)} tok` (+`{kept_prefix_toks}` kept, {kv_tag}) "
            f"in `{ar_info.get('gen_seconds', 0.0):.1f}s` (`{ar_info.get('ar_tok_per_sec', 0.0):.1f} tok/s`, "
            f"eog={ar_info.get('hit_eog')})"
        )
    patch_note = f" | patched: {', '.join(patches)}" if patches else ""

    banner = (
        f"> **[KISN v5.2 Adaptive 3-Branch+3C | 552B/748.49B DS41]** "
        f"`{branch}` (`{reason}`) | `{rounds_used}-pass {final_toks} tok` "
        f"(`{verify_s:.2f}s` verify: **`{verify_draft_tps:.1f}` draft / `{verify_tot_tps:.1f}` total tok/s**{ar_note} | "
        f"**E2E `{e2e_tps:.1f} tok/s`** (`{e2e_s:.1f}s`) | `{final_valid_pct:.1f}%` valid{patch_note})\n\n"
    )
    meta = {
        "version": "v5.2",
        "branch": branch,
        "reason": reason,
        "rounds": rounds_used,
        "n_draft_pass1": n_d1,
        "valid_pct_pass1": round(valid_pct1, 2),
        "critical_pass1": crit_cnt1,
        "severe_pass1": severe1,
        "severe_cap_pass1": sev_cap1,
        "first_divergence_pos": ev1.get("first_divergence_pos"),
        "kept_prefix_toks": kept_prefix_toks,
        "draft_truncated": draft_truncated,
        "final_toks": final_toks,
        "draft_s": round(draft_s, 3),
        "verify_s": round(verify_s, 3),
        "verify_draft_tps": round(verify_draft_tps, 2),
        "verify_total_tps": round(verify_tot_tps, 2),
        "kv_reused": bool(ar_info.get("kv_reused")) if ar_info else None,
        "ar_prefill_s": round(float(ar_info.get("prefill_seconds") or 0.0), 4) if ar_info else 0.0,
        "ar_n_gen": int(ar_info.get("n_gen") or 0) if ar_info else 0,
        "ar_gen_s": round(float(ar_info.get("gen_seconds") or 0.0), 3) if ar_info else 0.0,
        "ar_tps": round(float(ar_info.get("ar_tok_per_sec") or 0.0), 2) if ar_info else 0.0,
        "ar_hit_eog": bool(ar_info.get("hit_eog")) if ar_info else None,
        "e2e_s": round(e2e_s, 3),
        "e2e_tps": round(e2e_tps, 2),
        "patches": patches,
    }
    return banner + final_text, meta


def make_handler(engine: Ds41AdaptiveV52Worker, drafter_url: str, drafter_model: str):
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
                        "version": "v5.2",
                        "model": PUBLIC_MODEL_ID,
                        "kv_check": engine.kv_check_result,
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
                "/v1/pure_ar/chat/completions",
            ):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages") or []
            req_max_tokens = int(body.get("max_tokens") or 512)
            is_pure_ar = (self.path == "/v1/pure_ar/chat/completions") or (body.get("model") == PURE_AR_MODEL_ID)

            try:
                if is_pure_ar:
                    full_text, meta = run_pure_ar_arm6(engine, messages, req_max_tokens)
                    model_used = PURE_AR_MODEL_ID
                    pred_tps = meta["ar_tps"]
                    prompt_ms = meta["prefill_s"] * 1000.0
                else:
                    full_text, meta = run_adaptive_v52_pipeline(
                        engine, drafter_url, drafter_model, messages, req_max_tokens
                    )
                    model_used = PUBLIC_MODEL_ID
                    pred_tps = meta["e2e_tps"]
                    prompt_ms = 0.0
            except EngineVerificationError as exc:
                # Strict fail-closed: NEVER return an unverified draft as HTTP 200!
                self._send_json(503, {"error": {"type": "verification_unavailable", "message": str(exc)}})
                return

            resp = {
                "id": f"chatcmpl-v52-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_used,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": meta["final_toks"]},
                "timings": {
                    "predicted_n": meta["final_toks"],
                    "predicted_per_second": pred_tps,
                    "prompt_ms": prompt_ms,
                },
                "kisn_v52": meta,
            }
            self._send_json(200, resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[DS41_V52_HTTP] {fmt % args}", flush=True)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="KISNnoichigeki v5.2 Adaptive 3-Branch+3C Crossword Proxy")
    ap.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    ap.add_argument("--drafter-url", default=DEFAULT_DRAFTER_URL)
    ap.add_argument("--drafter-model", default=DEFAULT_DRAFTER_MODEL)
    ap.add_argument("--cache-gb", default=DEFAULT_ARENA_CACHE_GB)
    ap.add_argument("--unit-m", default=DEFAULT_UNIT_M)
    ap.add_argument("--unit-m-demand", default=DEFAULT_UNIT_M_DEMAND)
    ap.add_argument("--mid-topk", default=DEFAULT_UNIT_MID_TOPK)
    ap.add_argument("--cache-bonus", default=DEFAULT_UNIT_CACHE_BONUS)
    ap.add_argument("--stderr-log", default="/tmp/r865_v52_adaptive/ds41_v52_engine_stderr.log")
    args = ap.parse_args()

    engine = Ds41AdaptiveV52Worker(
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
        f"[DS41_V52_PROXY] Listening on http://{args.host}:{args.port} -> drafter={args.drafter_url}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
