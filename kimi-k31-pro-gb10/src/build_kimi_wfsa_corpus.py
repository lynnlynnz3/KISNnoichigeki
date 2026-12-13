#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V7.5 — Kimi-Distilled Static WFSA (`.kwfsa`) Corpus Compiler.

責務 (Responsibility):
  - Kimi-K3.1-Pro の語彙 (`tiktoken.model`, 163,840 語彙) を使って、以下の完全にベンチマーク非重複な
    コーパスから C++ `KimiContextWfsa` (1..6-gram 重み付き有限オートマトン) をコンパイルし、
    バイナリ `.kwfsa` ファイルとして原子保存する:
      1. Kimi 本体から自己蒸留した生成出力 JSONL (`--kimi-distill-jsonl`, 高重み `weight=4`)
      2. 一般 Python 標準ライブラリ (`--python-stdlib`, ベンチマーク評価と無関係な一般コード)
      3. 任意の Markdown / テキスト / ソースディレクトリ (`--text-dir`)
  - 汚染防止ガード (`--exclude-substring` / 既定除外リスト) を備え、ベンチマーク設問・正解を
    誤って WFSA に取り込まないことをコンパイル時に検証する。

ここでは扱わないこと (Out of Scope):
  - GPU 推論による蒸留データ生成そのもの (別スクリプトまたは本番オンライン海馬が追記)。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kimi_v7_fast_proto import PureTiktokenBPE
from kimi_v7_product_automaton_bridge import (
    KimiProductAutomatonEngine,
    kAutoWfsaMaxOrderTokens,
)

# ---- 名前付き定数 (単位付き) ----
kDefaultMaxPythonStdlibFiles: int = 250       # Python stdlib から読み込む最大ファイル数 [files]
kDefaultMaxFileBytes: int = 96 * 1024         # 1 ファイルあたりの読込上限 [bytes]
kDefaultMaxTotalCorpusTokens: int = 2000000   # WFSA コンパイル時の総トークン上限 [tokens]
kDefaultGeneralWeight: int = 1                # 一般コーパスの遷移重み加算量 [weight]
kDefaultKimiDistillWeight: int = 4            # Kimi 自己蒸留出力の遷移重み加算量 [weight]
kDocBoundarySentinelTokenId: int = -1         # 文書境界センチネル (境界跨ぎ遷移を禁止)

# ベンチマーク汚染防止のための既定除外ファイル名/部分文字列
kDefaultExcludeSubstrings: tuple[str, ...] = (
    "bench_gb10_15toks_accuracy",
    "gb10_15toks_accuracy",
    "fetch_records",
    "binary_search",
    "bisect.py",
)

# 完全に一般的な日本語・英語・数式・技術解説の定型表現シード (ベンチマーク設問とは完全非重複)
kGeneralBilingualStyleSeeds: tuple[str, ...] = (
    "はい、以下に簡潔にまとめます。\n",
    "いいえ、必ずしもそうとは言えません。理由は次の通りです。\n",
    "結論から言うと、条件によって結果が異なります。\n",
    "まず、前提条件を確認します。次に、手順を順番に説明します。\n",
    "主な理由は以下の3点です。\n1. ",
    "計算の手順を順番に確認します。\n計算式：",
    "単位を揃えて計算すると、次のようになります。\n",
    "したがって、求める答えは次の通りです。\n",
    "アルゴリズムの計算量は時間計算量 O(n log n)、空間計算量 O(n) です。\n",
    "以下に型アノテーション付きの Python 実装例を示します。\n```python\n",
    "```python\ndef process_items(items: list[str], limit: int = 100) -> list[str]:\n    result: list[str] = []\n    for item in items:\n        if len(result) >= limit:\n            break\n        result.append(item.strip())\n    return result\n```\n",
    "```python\ndef compute_sum(values: list[int]) -> int:\n    total = 0\n    for value in values:\n        total += value\n    return total\n```\n",
    "```python\ndef find_first(items: list[int], target: int) -> int:\n    for idx, val in enumerate(items):\n        if val == target:\n            return idx\n    return -1\n```\n",
    "Here is a concise explanation of how this mechanism works.\n",
    "Step 1: Compute each intermediate term.\nStep 2: Combine the totals and check the remainder.\n",
    "Therefore, the final answer is ",
    "Below is the updated Python function with explicit type annotations:\n```python\n",
)


def _should_exclude(path_str: str, excludes: list[str]) -> bool:
    low = path_str.lower()
    return any(ex.lower() in low for ex in excludes if ex)


def _collect_python_stdlib_texts(max_files: int, max_file_bytes: int, excludes: list[str]) -> list[tuple[str, str]]:
    """Python 標準ライブラリから型注釈付きイディオム等の一般 Python コードを収集する。"""
    stdlib_dir = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    if not stdlib_dir.is_dir():
        import os as _os
        stdlib_dir = Path(_os.__file__).resolve().parent
    if not stdlib_dir.is_dir():
        return []

    out: list[tuple[str, str]] = []
    for py_path in sorted(stdlib_dir.glob("*.py")):
        if len(out) >= max_files:
            break
        if _should_exclude(str(py_path), excludes):
            continue
        try:
            raw = py_path.read_bytes()[:max_file_bytes]
            txt = raw.decode("utf-8", errors="ignore")
            if txt.strip():
                out.append((py_path.name, txt))
        except OSError:
            continue
    return out


def _collect_dir_texts(dir_path: Path, exts: tuple[str, ...], max_file_bytes: int, excludes: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if not dir_path.is_dir():
        return out
    for p in sorted(dir_path.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if _should_exclude(str(p), excludes):
            continue
        try:
            raw = p.read_bytes()[:max_file_bytes]
            txt = raw.decode("utf-8", errors="ignore")
            if txt.strip():
                out.append((p.name, txt))
        except OSError:
            continue
    return out


def compile_kimi_wfsa(
    *,
    tok_model: Path,
    out_path: Path,
    lib_path: Path | None = None,
    max_order: int = kAutoWfsaMaxOrderTokens,
    include_python_stdlib: bool = True,
    max_stdlib_files: int = kDefaultMaxPythonStdlibFiles,
    text_dirs: list[Path] | None = None,
    kimi_distill_jsonl: list[Path] | None = None,
    kimi_distill_weight: int = kDefaultKimiDistillWeight,
    general_weight: int = kDefaultGeneralWeight,
    max_total_tokens: int = kDefaultMaxTotalCorpusTokens,
    exclude_substrings: list[str] | None = None,
) -> dict[str, int | float | str]:
    """指定コーパス群を Kimi トークナイザでトークン化し `.kwfsa` をコンパイル・原子保存する。"""
    t0 = time.monotonic()
    tok = PureTiktokenBPE(Path(tok_model))
    vocab_size = max(163840, max(tok.id_to_bytes.keys(), default=0) + 1)
    excludes = list(kDefaultExcludeSubstrings) + list(exclude_substrings or [])

    with KimiProductAutomatonEngine(
        vocab_size=vocab_size,
        wfsa_max_order_tokens=max_order,
        lib_path=lib_path,
    ) as eng:
        total_toks = 0
        n_docs = 0

        def _feed_text(text: str, weight: int) -> None:
            nonlocal total_toks, n_docs
            if total_toks >= max_total_tokens or not text.strip():
                return
            ids = tok.encode(text, add_bos=False)
            if len(ids) <= 1:
                return
            rem = max_total_tokens - total_toks
            if len(ids) > rem:
                ids = ids[:rem]
            eng.observe_wfsa_tokens(ids + [kDocBoundarySentinelTokenId], weight_increment=weight)
            total_toks += len(ids)
            n_docs += 1

        # 1) 一般バイリンガル表現シード (ベンチマーク非重複)
        for seed in kGeneralBilingualStyleSeeds:
            _feed_text(seed, weight=max(2, general_weight))

        # 2) Kimi 本体自己蒸留 JSONL (最優先・高重み)
        for jp in kimi_distill_jsonl or []:
            if not jp.is_file():
                continue
            with jp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if total_toks >= max_total_tokens:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(rec.get("token_ids"), list) and len(rec["token_ids"]) > 1:
                        tids = [int(x) for x in rec["token_ids"]]
                        rem = max_total_tokens - total_toks
                        tids = tids[:rem]
                        eng.observe_wfsa_tokens(tids + [kDocBoundarySentinelTokenId], weight_increment=kimi_distill_weight)
                        total_toks += len(tids)
                        n_docs += 1
                    elif isinstance(rec.get("text"), str):
                        _feed_text(rec["text"], weight=kimi_distill_weight)

        # 3) Python 標準ライブラリ (一般コードイディオム)
        if include_python_stdlib and total_toks < max_total_tokens:
            for _, txt in _collect_python_stdlib_texts(max_stdlib_files, kDefaultMaxFileBytes, excludes):
                if total_toks >= max_total_tokens:
                    break
                _feed_text(txt, weight=general_weight)

        # 4) 任意のテキスト/ドキュメントディレクトリ
        for d in text_dirs or []:
            for _, txt in _collect_dir_texts(d, (".md", ".txt", ".py", ".c", ".h", ".cpp"), kDefaultMaxFileBytes, excludes):
                if total_toks >= max_total_tokens:
                    break
                _feed_text(txt, weight=general_weight)

        eng.save_wfsa_atomic(out_path)
        st = eng.wfsa_stats()
        elapsed_s = time.monotonic() - t0
        file_mib = out_path.stat().st_size / (1024.0 * 1024.0)
        return {
            "out_path": str(out_path),
            "file_mib": round(file_mib, 3),
            "docs_compiled": n_docs,
            "tokens_compiled": total_toks,
            "elapsed_s": round(elapsed_s, 3),
            **st,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile Kimi-Distilled Static WFSA (.kwfsa) binary.")
    ap.add_argument("--tok-model", type=Path, required=True, help="Path to Kimi tiktoken.model")
    ap.add_argument("--out", type=Path, required=True, help="Output .kwfsa binary path")
    ap.add_argument("--lib-path", type=Path, default=None, help="Path to libkimi_v7_automaton_drafter.so/.dylib")
    ap.add_argument("--max-order", type=int, default=kAutoWfsaMaxOrderTokens)
    ap.add_argument("--no-python-stdlib", action="store_true")
    ap.add_argument("--max-stdlib-files", type=int, default=kDefaultMaxPythonStdlibFiles)
    ap.add_argument("--text-dir", type=Path, action="append", default=[])
    ap.add_argument("--kimi-distill-jsonl", type=Path, action="append", default=[])
    ap.add_argument("--kimi-distill-weight", type=int, default=kDefaultKimiDistillWeight)
    ap.add_argument("--max-total-tokens", type=int, default=kDefaultMaxTotalCorpusTokens)
    ap.add_argument("--exclude-substring", type=str, action="append", default=[])
    args = ap.parse_args()

    summary = compile_kimi_wfsa(
        tok_model=args.tok_model,
        out_path=args.out,
        lib_path=args.lib_path,
        max_order=args.max_order,
        include_python_stdlib=not args.no_python_stdlib,
        max_stdlib_files=args.max_stdlib_files,
        text_dirs=args.text_dir,
        kimi_distill_jsonl=args.kimi_distill_jsonl,
        kimi_distill_weight=args.kimi_distill_weight,
        max_total_tokens=args.max_total_tokens,
        exclude_substrings=args.exclude_substring,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
