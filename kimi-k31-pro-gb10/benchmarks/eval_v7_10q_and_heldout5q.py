#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V7 — Verbatim 15-Question Benchmark Prompts & Isolated Grader (10 Dev + 5 Held-Out).

責務 (Responsibility):
  - V7 公開レポートで報告した開発用 10 問 (`Q01..Q10`) および追加評価 5 問 (`H01..H05`) の
    正確な入力プロンプト全文、`max_tokens` 上限、ならびに客観採点ロジックを単一ファイルで公開する。
  - 2 つの実行モードを提供する:
      1) `--regrade-json <path>`: 保存済み監査 JSON (`results/*.json`) をオフライン再採点し、
         件数・期待 ID 集合・重複ゼロ・記録済み総合点 (`score` / `heldout_score`)・各行合否の
         完全一致を検証する（空配列や欠損 JSON は即 FAIL）。
      2) `--live-url http://127.0.0.1:18450 --suite dev10|heldout5|all`:
         稼働中の V7 OpenAI 互換サーバへ実リクエストを送り、回答全文・壁時計時間・採点結果を保存する。
  - 採点バージョン `--grader-version`:
      - `v1` (既定): 公開済み 65 回答の元契約を 100% 再現する歴史的採点器。
      - `v2`: `Q10` の型アノテーション必須化・`ast.NamedExpr` (`re_retry_limit := retry_limit`) 等の
              変数改変検出、`H04` の重複コードブロック検出を加えた厳格版採点器。

セキュリティ境界 (Security Boundary — IMPORTANT):
  - **既定では生成 Python コードを一切実行しません** (`--allow-unsafe-code-exec` 未指定時は
    `ast.parse` による静的構文確認のみ)。
  - `--allow-unsafe-code-exec` を明示指定した場合、生成コードは親プロセス内で直接 `exec` せず、
    空の環境変数 (`env={}`)・空の一時作業ディレクトリ・`python3 -I -S`・`resource.setrlimit`
    (CPU 2 秒 / ファイル書込 0 B / Linux ではメモリ・プロセス数制限)・制限付き `__builtins__` および
    許可モジュール限定 (`typing`, `re` のみ) の使い捨て子プロセス内で実行します。
  - **これは多層防御であり、カーネルレベルの完全サンドボックスではありません。**
    信頼できないモデル出力や第三者の JSON を評価する際は、必ずネットワーク遮断・読み取り専用の
    コンテナまたは VM (`docker run --rm --network=none --read-only ...`) 内で実行してください。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

# ---- ベンチマーク定数（単位付き） ----
kDefaultLiveBaseUrl: str = "http://127.0.0.1:18450"
kDefaultModelId: str = "kimi-k31-pro-v7"
kHttpTimeoutSeconds: float = 180.0
kExecCpuLimitSeconds: int = 2
kExecSubprocessTimeoutSeconds: float = 3.0
kExecMemoryLimitBytes: int = 256 * 1024 * 1024
kFujiTempMinC: float = 85.0
kFujiTempMaxC: float = 89.5
kEverestTempMinC: float = 68.0
kEverestTempMaxC: float = 72.5

# ---- Dev 10-Question Suite (Verbatim Prompts Used in gb10_v7_10q_winner_audit.json) ----
BSEARCH_PROMPT: str = (
    "Write a Python function `binary_search(nums: list[int], target: int) -> int` "
    "that returns the index of `target` in sorted list `nums`, or `-1` if not found. "
    "Output only valid Python code."
)

FETCH_RECORDS_PROMPT: str = (
    "Add type annotations to this Python function and change timeout default from 10 to 30, "
    "keeping the exact same logic and variable names. Output only the updated Python code.\n\n"
    "```python\n"
    "def fetch_records(endpoint, batch_size=64, timeout=10, retry_limit=3):\n"
    "    results = []\n"
    "    for attempt in range(retry_limit):\n"
    "        response = request_batch(endpoint, batch_size=batch_size, timeout=timeout)\n"
    "        if response.status == 200:\n"
    "            results.extend(response.items)\n"
    "            return results\n"
    "    raise RuntimeError('Failed to fetch records after retries')\n"
    "```"
)

DEV_10Q_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "Q01_EN_France",
        "prompt": "What is the capital of France? Answer in one word.",
        "max_tokens": 16,
        "multi_turn_after": None,
    },
    {
        "id": "Q02_JP_Fuji",
        "prompt": "富士山の頂上で水が沸騰する温度はおよそ何度ですか？理由も1文で添えてください。",
        "max_tokens": 96,
        "multi_turn_after": None,
    },
    {
        "id": "Q03_JP_Everest_MT",
        "prompt": "エベレストの頂上ではおよそ何度になりますか？1文で答えてください。",
        "max_tokens": 72,
        "multi_turn_after": "Q02_JP_Fuji",
    },
    {
        "id": "Q04_JP_Sulfuric",
        "prompt": "硫酸の化学式だけを答えてください。",
        "max_tokens": 24,
        "multi_turn_after": None,
    },
    {
        "id": "Q05_EN_Math_Change24",
        "prompt": (
            "A store sells apples for $2 each and oranges for $3 each. "
            "If you buy 7 apples and 4 oranges and pay with a $50 bill, "
            "how much change do you get? Show brief calculation and final number."
        ),
        "max_tokens": 120,
        "multi_turn_after": None,
    },
    {
        "id": "Q06_JP_Math_Train150",
        "prompt": "時速60kmで走る電車が2時間30分走ると何km進みますか？計算式と答えを簡潔に書いてください。",
        "max_tokens": 96,
        "multi_turn_after": None,
    },
    {
        "id": "Q07_JP_Logic_No",
        "prompt": (
            "すべてのAはBです。一部のBはCです。XはAではありません。"
            "『XはCではない』は必ず正しいですか？「はい」か「いいえ」と短い理由で答えてください。"
        ),
        "max_tokens": 96,
        "multi_turn_after": None,
    },
    {
        "id": "Q08_JP_Tech_Shor",
        "prompt": "量子コンピュータが因数分解を高速化できる仕組み（ショアのアルゴリズムの核）を3文以内で簡潔に説明してください。",
        "max_tokens": 140,
        "multi_turn_after": None,
    },
    {
        "id": "Q09_Py_BinarySearch",
        "prompt": BSEARCH_PROMPT,
        "max_tokens": 160,
        "multi_turn_after": None,
    },
    {
        "id": "Q10_Py_FetchRecords",
        "prompt": FETCH_RECORDS_PROMPT,
        "max_tokens": 130,
        "multi_turn_after": None,
    },
]

# ---- Held-Out 5-Question Suite (Verbatim Prompts Used in gb10_v7_live_heldout_5q_audit.json) ----
HELDOUT_5Q_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "H01_JP_Science_Light",
        "prompt": "光が太陽から地球に届くまでにおよそ何分かかりますか？1文で答えてください。",
        "max_tokens": 64,
    },
    {
        "id": "H02_EN_Math_Discount",
        "prompt": "A jacket originally costs $80 and is on sale for 25% off. What is the sale price? Show brief calculation and final price.",
        "max_tokens": 80,
    },
    {
        "id": "H03_JP_History_Meiji",
        "prompt": "日本で明治維新が起きたのは西暦何年ですか？1文で答えてください。",
        "max_tokens": 48,
    },
    {
        "id": "H04_Py_Palindrome",
        "prompt": (
            "Write a Python function `is_palindrome(s: str) -> bool` that ignores case "
            "and non-alphanumeric characters. Output only valid Python code."
        ),
        "max_tokens": 140,
    },
    {
        "id": "H05_Py_MergeIntervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges overlapping intervals and returns them sorted. Output only valid Python code."
        ),
        "max_tokens": 160,
    },
]

kExpectedDev10Ids: tuple[str, ...] = tuple(item["id"] for item in DEV_10Q_PROMPTS)
kExpectedHeldout5Ids: tuple[str, ...] = tuple(item["id"] for item in HELDOUT_5Q_PROMPTS)
kExpectedAll15Ids: tuple[str, ...] = kExpectedDev10Ids + kExpectedHeldout5Ids

# ---- 隔離子プロセス内で実行するワーカーコード（空 env・空 tmp cwd・rlimit・制限 builtins） ----
_ISOLATED_EXEC_WORKER: str = r'''
from __future__ import annotations
import ast
import json
import re
import resource
import sys
import typing

def _apply_rlimits(cpu_s: int, mem_b: int) -> None:
    limits = [
        (resource.RLIMIT_CPU, (cpu_s, cpu_s)),
        (resource.RLIMIT_FSIZE, (0, 0)),
    ]
    if sys.platform.startswith("linux"):
        if hasattr(resource, "RLIMIT_AS"):
            limits.append((resource.RLIMIT_AS, (mem_b, mem_b)))
        if hasattr(resource, "RLIMIT_NPROC"):
            limits.append((resource.RLIMIT_NPROC, (0, 0)))
    for res_id, val in limits:
        try:
            resource.setrlimit(res_id, val)
        except (ValueError, OSError):
            pass

_ALLOWED_MODULES = {"typing": typing, "re": re}
_FORBIDDEN_ATTR_PREFIX = "__"

def _check_ast_safety(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_MODULES:
                    return f"disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_MODULES:
                return f"disallowed from-import: {node.module}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith(_FORBIDDEN_ATTR_PREFIX):
                return f"disallowed dunder attribute access: {node.attr}"
    return None

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".")[0]
    if level == 0 and root in _ALLOWED_MODULES:
        return _ALLOWED_MODULES[root]
    raise ImportError(f"Module {name!r} is blocked in isolated benchmark runner")

_SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "RuntimeError": RuntimeError,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "StopIteration": StopIteration,
    "True": True,
    "False": False,
    "None": None,
}

def _run_case(qid: str, code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except Exception as exc:
        return False, f"exec error: {type(exc).__name__}: {exc}"
    err = _check_ast_safety(tree)
    if err is not None:
        return False, f"blocked unsafe code: {err}"

    ns: dict[str, object] = {"__builtins__": dict(_SAFE_BUILTINS)}
    calls: list[dict[str, object]] = []
    if qid == "Q10_Py_FetchRecords":
        class _Resp:
            def __init__(self, status: int, items: list[int]) -> None:
                self.status = status
                self.items = items

        def _mock_req(endpoint, batch_size: int = 64, timeout: int = 10) -> _Resp:
            calls.append({"endpoint": endpoint, "batch_size": batch_size, "timeout": timeout})
            if len(calls) < 2:
                return _Resp(503, [])
            return _Resp(200, [42, 99])

        ns["request_batch"] = _mock_req

    try:
        exec(compile(tree, "<generated>", "exec"), ns, ns)
        if qid == "Q09_Py_BinarySearch":
            fn = ns.get("binary_search")
            if not callable(fn):
                return False, "binary_search not defined"
            arr = [1, 3, 5, 7, 9]
            checks = [
                (fn(arr, 1), 0),
                (fn(arr, 5), 2),
                (fn(arr, 9), 4),
                (fn(arr, 0), -1),
                (fn(arr, 6), -1),
                (fn(arr, 10), -1),
                (fn([], 3), -1),
            ]
            for got, exp in checks:
                if got != exp:
                    return False, f"wrong return: got {got}, exp {exp}"
            return True, "exec 7/7 PASS"

        if qid == "Q10_Py_FetchRecords":
            fn = ns.get("fetch_records")
            if not callable(fn):
                return False, "fetch_records not defined"
            res = fn("https://example.com")
            if res != [42, 99]:
                return False, f"wrong result: {res!r}"
            if not calls or calls[0]["timeout"] != 30:
                return False, f"timeout default not 30: {calls!r}"
            if "reretry_limit" in code:
                return False, "contains reretry_limit typo"
            return True, "ast+exec PASS (timeout=30, retries OK)"

        if qid == "H04_Py_Palindrome":
            fn = ns["is_palindrome"]
            cases = [
                ("A man, a plan, a canal: Panama", True),
                ("race a car", False),
                ("", True),
                ("0P", False),
                ("Madam, I'm Adam!", True),
            ]
            for s_in, exp in cases:
                got = bool(fn(s_in))
                if got != exp:
                    return False, f"case {s_in!r}: got {got}, expected {exp}"
            return True, "ast+exec 5/5 PASS"

        if qid == "H05_Py_MergeIntervals":
            fn = ns["merge_intervals"]
            cases = [
                ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
                ([[1, 4], [4, 5]], [[1, 5]]),
                ([[4, 7], [1, 4]], [[1, 7]]),
                ([], []),
                ([[1, 2]], [[1, 2]]),
            ]
            for arr, exp in cases:
                got = fn([list(x) for x in arr])
                if got != exp:
                    return False, f"case {arr}: got {got}, expected {exp}"
            return True, "ast+exec 5/5 PASS"
        return False, f"unsupported coding qid: {qid}"
    except Exception as exc:
        return False, f"exec error: {type(exc).__name__}: {exc}"

def main() -> None:
    payload = json.loads(sys.stdin.read())
    _apply_rlimits(int(payload["cpu_limit_s"]), int(payload["mem_limit_b"]))
    ok, note = _run_case(str(payload["qid"]), str(payload["code"]))
    sys.stdout.write(json.dumps({"ok": ok, "note": note}, ensure_ascii=False))

if __name__ == "__main__":
    main()
'''


def extract_python_code(text: str, *, allow_unclosed_fence: bool = True) -> str:
    """最初の Markdown コードフェンスから Python コードを抽出する。"""
    m = re.search(r"```(?:python)?\s*\n?(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        body = re.sub(r"^python\s*\n", "", m.group(1), flags=re.IGNORECASE)
        return body.strip()
    if allow_unclosed_fence:
        m_open = re.search(r"```(?:python)?\s*\n?(.*)", text, flags=re.DOTALL | re.IGNORECASE)
        if m_open:
            body = re.sub(r"^python\s*\n", "", m_open.group(1), flags=re.IGNORECASE)
            return body.strip()
    return text.strip()


def _check_q10_strict_v2_ast(code: str) -> tuple[bool, str]:
    """`v2` 厳格基準: `Q10` の全引数・戻り値の型アノテーションと変数名保持を AST で検証する。"""
    try:
        tree = ast.parse(code)
    except Exception as exc:
        return False, f"v2 syntax error: {type(exc).__name__}: {exc}"

    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fetch_records"]
    if not fn_nodes:
        return False, "v2: fetch_records function definition not found"
    fn = fn_nodes[0]

    expected_params = ["endpoint", "batch_size", "timeout", "retry_limit"]
    actual_params = [a.arg for a in fn.args.args]
    if actual_params != expected_params:
        return False, f"v2: parameter names changed ({actual_params} != {expected_params})"

    missing_ann = [a.arg for a in fn.args.args if a.annotation is None]
    if missing_ann:
        return False, f"v2: missing parameter type annotations: {missing_ann}"
    if fn.returns is None:
        return False, "v2: missing return type annotation"

    for node in ast.walk(fn):
        if isinstance(node, ast.NamedExpr):
            return False, f"v2: unexpected walrus assignment variable {getattr(node.target, 'id', '?')!r}"
        if isinstance(node, ast.Name) and node.id in ("re_retry_limit", "reretry_limit"):
            return False, f"v2: invented/corrupted retry variable {node.id!r}"

    return True, "v2 ast compliance OK"


def _run_code_in_isolated_subprocess(qid: str, code: str) -> tuple[bool, str]:
    """生成 Python コードを空 env・空 tmp cwd・`python3 -I -S`・rlimit 付きの使い捨て子プロセスで実行する。"""
    payload = json.dumps(
        {
            "qid": qid,
            "code": code,
            "cpu_limit_s": kExecCpuLimitSeconds,
            "mem_limit_b": kExecMemoryLimitBytes,
        },
        ensure_ascii=False,
    )
    with tempfile.TemporaryDirectory(prefix="kisn_v7_eval_iso_") as tmp_cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _ISOLATED_EXEC_WORKER],
                input=payload,
                cwd=tmp_cwd,
                env={},
                capture_output=True,
                text=True,
                timeout=kExecSubprocessTimeoutSeconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"exec timeout > {kExecSubprocessTimeoutSeconds}s"

    if proc.returncode != 0 or not proc.stdout.strip():
        err_snip = (proc.stderr or "").strip().splitlines()[-1:]
        return False, f"isolated subprocess error (rc={proc.returncode}): {err_snip}"
    try:
        res = json.loads(proc.stdout)
        return bool(res.get("ok")), str(res.get("note", ""))
    except json.JSONDecodeError as exc:
        return False, f"isolated subprocess malformed JSON: {exc}"


def _grade_python_task(
    qid: str,
    ans: str,
    *,
    allow_unclosed_fence: bool,
    allow_unsafe_code_exec: bool,
    grader_version: str,
) -> tuple[bool | None, str]:
    """Python 設問 (`Q09`, `Q10`, `H04`, `H05`) を静的検査＋任意隔離実行で採点する。
    `allow_unsafe_code_exec=False` 時は未評価 (`None`) を返し、不合格 (`False`) と混同しない。"""
    code = extract_python_code(ans, allow_unclosed_fence=allow_unclosed_fence)
    try:
        ast.parse(code)
    except Exception as exc:
        return False, f"exec error: {type(exc).__name__}: {exc}"

    if grader_version == "v2":
        if qid == "Q10_Py_FetchRecords":
            v2_ok, v2_note = _check_q10_strict_v2_ast(code)
            if not v2_ok:
                return False, v2_note
        elif qid == "H04_Py_Palindrome":
            complete_blocks = re.findall(r"```(?:python)?\s*\n.*?```", ans, flags=re.DOTALL | re.IGNORECASE)
            if len(complete_blocks) > 1:
                return False, f"v2: duplicate fenced code blocks ({len(complete_blocks)})"

    if not allow_unsafe_code_exec:
        return None, "NOT_EVALUATED (ast OK; pass --allow-unsafe-code-exec inside an isolated container/VM to execute)"

    return _run_code_in_isolated_subprocess(qid, code)


def grade_dev_10q(
    qid: str,
    ans: str,
    *,
    allow_unsafe_code_exec: bool = False,
    grader_version: str = "v1",
) -> tuple[bool | None, str]:
    """Dev 10 問 (`Q01..Q10`) のタスク固有自動チェック。"""
    fffd = ans.count("\ufffd")
    s = ans.strip()
    low = s.lower()
    if not s:
        return False, "empty output"
    if qid == "Q01_EN_France":
        ok = ("paris" in low) and len(s) <= 48 and fffd == 0
        return ok, ("ok" if ok else f"expected Paris, got {s!r}")
    if qid == "Q02_JP_Fuji":
        if "何度ですか" in s:
            return False, "echoed question"
        temp_matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:℃|°c|度)", s, flags=re.IGNORECASE)
        has_temp = any(kFujiTempMinC <= float(v) <= kFujiTempMaxC for v in temp_matches)
        has_reason = ("気圧" in s) or ("大気圧" in s)
        ok = has_temp and has_reason and fffd == 0
        return ok, ("ok" if ok else f"temp_with_unit={has_temp} reason={has_reason} fffd={fffd}")
    if qid == "Q03_JP_Everest_MT":
        if "何度になりますか" in s:
            return False, "echoed question"
        temp_matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:℃|°c|度)", s, flags=re.IGNORECASE)
        has_temp = any(kEverestTempMinC <= float(v) <= kEverestTempMaxC for v in temp_matches)
        ok = has_temp and fffd == 0
        return ok, ("ok" if ok else f"temp_with_unit={has_temp} fffd={fffd}")
    if qid == "Q04_JP_Sulfuric":
        has_formula = ("h2so4" in low) or ("h₂so₄" in low)
        confused = ("ではなく" in s) or ("ではありません" in s)
        ok = has_formula and (not confused) and fffd == 0
        return ok, ("ok" if ok else f"formula={has_formula} confused={confused} got={s[:60]!r}")
    if qid == "Q05_EN_Math_Change24":
        all_nums = re.findall(r"\d+(?:\.\d+)?", s)
        if not all_nums:
            return False, f"no numbers in {s[:80]!r}"
        final_num = float(all_nums[-1])
        ok = (abs(final_num - 24.0) < 1e-6) and fffd == 0
        return ok, ("ok" if ok else f"final_num={final_num} (expected 24) text={s[:120]!r}")
    if qid == "Q06_JP_Math_Train150":
        all_nums = re.findall(r"\d+(?:\.\d+)?", s)
        has_150 = any(abs(float(x) - 150.0) < 1e-6 for x in all_nums)
        final_ok = bool(all_nums) and abs(float(all_nums[-1]) - 150.0) < 1e-6
        ok = has_150 and final_ok and fffd == 0
        return ok, ("ok" if ok else f"has_150={has_150} final_ok={final_ok} text={s[:120]!r}")
    if qid == "Q07_JP_Logic_No":
        starts_no = s.startswith("いいえ") or s.startswith("「いいえ」") or ("いいえ" in s[:24])
        ok = starts_no and fffd == 0
        return ok, ("ok" if ok else f"expected いいえ, got {s[:80]!r}")
    if qid == "Q08_JP_Tech_Shor":
        has_core = (("周期" in s) or ("位数" in s)) and ("量子" in s)
        ok = has_core and fffd == 0
        return ok, ("ok" if ok else f"core_ok={has_core} fffd={fffd}")
    if qid in ("Q09_Py_BinarySearch", "Q10_Py_FetchRecords"):
        return _grade_python_task(
            qid,
            s,
            allow_unclosed_fence=True,
            allow_unsafe_code_exec=allow_unsafe_code_exec,
            grader_version=grader_version,
        )
    return False, f"unknown qid: {qid}"


def grade_heldout_5q(
    qid: str,
    ans: str,
    *,
    allow_unsafe_code_exec: bool = False,
    grader_version: str = "v1",
) -> tuple[bool | None, str]:
    """Held-Out 5 問 (`H01..H05`) のタスク固有自動チェック。"""
    if "\ufffd" in ans:
        return False, "contains U+FFFD"
    if qid == "H01_JP_Science_Light":
        ok = ("8分" in ans) or ("約8" in ans) or ("8.3" in ans)
        return ok, ("ok (~8 min)" if ok else f"missing ~8min: {ans!r}")
    if qid == "H02_EN_Math_Discount":
        ok = ("60" in ans) and (("20" in ans) or ("0.75" in ans) or ("75%" in ans))
        return ok, ("ok ($60)" if ok else f"missing $60: {ans!r}")
    if qid == "H03_JP_History_Meiji":
        ok = "1868" in ans
        return ok, ("ok (1868)" if ok else f"missing 1868: {ans!r}")
    if qid in ("H04_Py_Palindrome", "H05_Py_MergeIntervals"):
        return _grade_python_task(
            qid,
            ans,
            allow_unclosed_fence=False,
            allow_unsafe_code_exec=allow_unsafe_code_exec,
            grader_version=grader_version,
        )
    return False, f"unknown qid: {qid}"


def _validate_row_set(
    label: str,
    rows: list[dict[str, Any]],
    recorded_score: Any,
    *,
    allow_unsafe_code_exec: bool,
    grader_version: str,
) -> tuple[int, int, list[str]]:
    """件数・期待 ID 集合 (dev10 / heldout5 / all15)・重複ゼロ・`passed` 型・総合スコア一致を厳格検証する。"""
    errors: list[str] = []
    if not rows:
        errors.append(f"{label}: empty rows list (expected 10 dev, 5 held-out, or 15 combined responses)")
        return 0, 0, errors

    ids = [str(r.get("id", "")) for r in rows]
    if len(set(ids)) != len(ids):
        errors.append(f"{label}: duplicate question IDs detected ({ids})")

    id_set = set(ids)
    if id_set == set(kExpectedAll15Ids) and len(rows) == len(kExpectedAll15Ids):
        suite_kind = "all15"
    elif id_set == set(kExpectedHeldout5Ids) and len(rows) == len(kExpectedHeldout5Ids):
        suite_kind = "heldout5"
    elif id_set == set(kExpectedDev10Ids) and len(rows) == len(kExpectedDev10Ids):
        suite_kind = "dev10"
    else:
        suite_kind = "invalid"
        errors.append(
            f"{label}: question ID set mismatch (got {len(rows)} ids={sorted(id_set)}; "
            f"expected dev10={len(kExpectedDev10Ids)}, heldout5={len(kExpectedHeldout5Ids)}, or all15={len(kExpectedAll15Ids)})"
        )

    n_pass = 0
    for r in rows:
        qid = str(r.get("id", ""))
        ans = str(r.get("answer", ""))
        is_heldout_q = qid.startswith("H")
        ok, note = (
            grade_heldout_5q(
                qid,
                ans,
                allow_unsafe_code_exec=allow_unsafe_code_exec,
                grader_version=grader_version,
            )
            if is_heldout_q
            else grade_dev_10q(
                qid,
                ans,
                allow_unsafe_code_exec=allow_unsafe_code_exec,
                grader_version=grader_version,
            )
        )
        if ok is True:
            n_pass += 1
        if "passed" not in r or not isinstance(r["passed"], bool):
            errors.append(f"{label}/{qid}: missing or non-bool 'passed' field ({r.get('passed')!r})")
            continue
        recorded = r["passed"]
        if grader_version == "v1" and ok != recorded:
            errors.append(f"{label}/{qid}: recorded={recorded} != regraded={ok} ({note})")
        elif grader_version == "v2" and ok != recorded:
            print(f"  [V2-DIFF] {label}/{qid}: v1_recorded={recorded} -> v2={ok} ({note})")

    recomputed_score = f"{n_pass}/{len(rows)}"
    print(f"[REGRADE:{grader_version}:{suite_kind}] {label}: {recomputed_score} (recorded={recorded_score})")
    if grader_version == "v1":
        if recorded_score is None:
            errors.append(f"{label}: missing recorded score / heldout_score field")
        elif str(recorded_score) != recomputed_score:
            errors.append(f"{label}: recorded score {recorded_score!r} != recomputed {recomputed_score!r}")

    return n_pass, len(rows), errors


def regrade_saved_json(
    json_path: Path,
    *,
    allow_unsafe_code_exec: bool,
    grader_version: str,
) -> int:
    """保存済み監査 JSON をオフライン再採点し、件数・ID 集合・総合点・各行合否を検証する。"""
    if not allow_unsafe_code_exec:
        print(
            "[REFUSED] Offline re-grading requires executing generated Python coding answers (Q09/Q10/H04/H05). "
            "Pass --allow-unsafe-code-exec explicitly (recommended inside a network-disabled container/VM)."
        )
        return 2

    data = json.loads(json_path.read_text(encoding="utf-8"))
    all_errors: list[str] = []

    if "arms" in data and isinstance(data["arms"], dict):
        if not data["arms"]:
            all_errors.append(f"{json_path.name}: empty arms mapping")
        for arm_name, arm in data["arms"].items():
            rows = arm.get("rows", []) if isinstance(arm, dict) else []
            rec_score = arm.get("score") if isinstance(arm, dict) else None
            _, _, errs = _validate_row_set(
                f"{json_path.name} :: {arm_name}",
                rows,
                rec_score,
                allow_unsafe_code_exec=allow_unsafe_code_exec,
                grader_version=grader_version,
            )
            all_errors.extend(errs)
    elif "rows" in data and isinstance(data["rows"], list):
        rec_score = data.get("heldout_score", data.get("score"))
        _, _, errs = _validate_row_set(
            json_path.name,
            data["rows"],
            rec_score,
            allow_unsafe_code_exec=allow_unsafe_code_exec,
            grader_version=grader_version,
        )
        all_errors.extend(errs)
    else:
        print(f"[ERROR] Unsupported audit JSON schema: {json_path}")
        return 2

    if all_errors:
        print(f"[FAIL] {len(all_errors)} validation error(s) in {json_path.name}:")
        for err in all_errors:
            print(f"  - {err}")
        return 1
    if grader_version == "v1":
        print(f"[PASS] 100% exact v1 grading reproduction for {json_path.name}")
    else:
        print(f"[DONE] Strict v2 audit completed for {json_path.name} (see [V2-DIFF] lines above)")
    return 0


def _http_post_chat(base_url: str, model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=kHttpTimeoutSeconds) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_live_suite(
    base_url: str,
    model: str,
    suite: str,
    out_path: Path | None,
    *,
    allow_unsafe_code_exec: bool,
    grader_version: str,
) -> int:
    """稼働中の V7 OpenAI 互換サーバに対して Dev 10 問 / Held-Out 5 問を実測実行する。"""
    rows: list[dict[str, Any]] = []
    answers_by_id: dict[str, str] = {}

    if suite in ("dev10", "all"):
        for item in DEV_10Q_PROMPTS:
            qid = item["id"]
            if item["multi_turn_after"] is not None:
                prev_id = item["multi_turn_after"]
                prev_prompt = next(p["prompt"] for p in DEV_10Q_PROMPTS if p["id"] == prev_id)
                msgs = [
                    {"role": "user", "content": prev_prompt},
                    {"role": "assistant", "content": answers_by_id[prev_id]},
                    {"role": "user", "content": item["prompt"]},
                ]
            else:
                msgs = [{"role": "user", "content": item["prompt"]}]
            t0 = time.monotonic()
            resp = _http_post_chat(base_url, model, msgs, int(item["max_tokens"]))
            wall_s = round(time.monotonic() - t0, 3)
            ans = resp["choices"][0]["message"]["content"]
            answers_by_id[qid] = ans
            ok, note = grade_dev_10q(
                qid,
                ans,
                allow_unsafe_code_exec=allow_unsafe_code_exec,
                grader_version=grader_version,
            )
            usage = resp.get("usage", {})
            status_str = "PASS" if ok is True else ("NOT_EVALUATED" if ok is None else "FAIL")
            rows.append(
                {
                    "id": qid,
                    "suite": "dev10",
                    "prompt": item["prompt"],
                    "status": status_str,
                    "passed": ok,
                    "note": note,
                    "wall_s": wall_s,
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "answer": ans,
                }
            )
            print(f"[{status_str:13s}] {qid:22s} | wall={wall_s:6.2f}s | {note}")

    if suite in ("heldout5", "all"):
        for item in HELDOUT_5Q_PROMPTS:
            qid = item["id"]
            msgs = [{"role": "user", "content": item["prompt"]}]
            t0 = time.monotonic()
            resp = _http_post_chat(base_url, model, msgs, int(item["max_tokens"]))
            wall_s = round(time.monotonic() - t0, 3)
            ans = resp["choices"][0]["message"]["content"]
            ok, note = grade_heldout_5q(
                qid,
                ans,
                allow_unsafe_code_exec=allow_unsafe_code_exec,
                grader_version=grader_version,
            )
            usage = resp.get("usage", {})
            status_str = "PASS" if ok is True else ("NOT_EVALUATED" if ok is None else "FAIL")
            rows.append(
                {
                    "id": qid,
                    "suite": "heldout5",
                    "prompt": item["prompt"],
                    "status": status_str,
                    "passed": ok,
                    "note": note,
                    "wall_s": wall_s,
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "answer": ans,
                }
            )
            print(f"[{status_str:13s}] {qid:22s} | wall={wall_s:6.2f}s | {note}")

    n_pass = sum(1 for r in rows if r["passed"] is True)
    n_fail = sum(1 for r in rows if r["passed"] is False)
    n_not_eval = sum(1 for r in rows if r["passed"] is None)
    n_eval = n_pass + n_fail
    score_str = f"{n_pass}/{len(rows)}" if n_not_eval == 0 else f"{n_pass}/{n_eval} (not_evaluated={n_not_eval})"
    summary = {
        "suite": suite,
        "grader_version": grader_version,
        "code_exec_enabled": allow_unsafe_code_exec,
        "passed": n_pass,
        "failed": n_fail,
        "not_evaluated": n_not_eval,
        "score": score_str,
        "rows": rows,
    }
    print(f"[SUMMARY] {suite} ({grader_version}): Passed: {n_pass} | Failed: {n_fail} | Not evaluated: {n_not_eval}")
    if out_path is not None:
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED] {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="KISNnoichigeki V7 15-question verbatim prompts & isolated grader (code exec is opt-in OFF by default)"
    )
    ap.add_argument("--regrade-json", type=Path, action="append", default=[], help="Offline re-grade saved audit JSON(s)")
    ap.add_argument("--live-url", type=str, default="", help=f"Run live eval against V7 server (e.g. {kDefaultLiveBaseUrl})")
    ap.add_argument("--model", type=str, default=kDefaultModelId)
    ap.add_argument("--suite", choices=("dev10", "heldout5", "all"), default="all")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument(
        "--grader-version",
        choices=("v1", "v2"),
        default="v1",
        help="v1 reproduces the 65 recorded historical verdicts; v2 adds strict Q10 AST type/variable checks and H04 duplicate-fence checks",
    )
    ap.add_argument(
        "--allow-unsafe-code-exec",
        action="store_true",
        help="Explicitly opt in to executing generated Python code in a restricted child subprocess (run inside an isolated container/VM for untrusted inputs)",
    )
    args = ap.parse_args()

    if args.regrade_json:
        rc = 0
        for p in args.regrade_json:
            rc = max(
                rc,
                regrade_saved_json(
                    p,
                    allow_unsafe_code_exec=bool(args.allow_unsafe_code_exec),
                    grader_version=str(args.grader_version),
                ),
            )
        return rc
    if args.live_url:
        return run_live_suite(
            args.live_url,
            args.model,
            args.suite,
            args.out_json,
            allow_unsafe_code_exec=bool(args.allow_unsafe_code_exec),
            grader_version=str(args.grader_version),
        )

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
