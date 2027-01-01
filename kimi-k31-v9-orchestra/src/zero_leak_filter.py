#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V8 — Strict Zero-Leak Benchmark Exclusion Filter & Audit Logger

責務 (Responsibility):
  - Dev 10Q (Q01..Q10) および Held-Out 5Q (H01..H05) の全 15 問の原文プロンプトを正規化し、
    以下の 3 重検査をすべて通過したプロンプトのみを学習・較正・WFSA 構築データとして受理する:
      1. 正規化文字列の SHA-256 完全一致除外
      2. 連続 12 文字 n-gram (日英コード共通) の 1 件以上の重複除外
      3. 評価課題固有キーワードの除外
  - 監査可能な `zero_leak_audit.json` (ベンチ 15 問の SHA-256・検査件数・除外件数・採用プロンプト SHA-256 一覧)
    を出力し、15 問自身を入力した自己検査 (self-test: 15/15 除外) を起動時に必ずアサートする。
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

kZeroLeakNgramChars: int = 12

# Dev 10Q + Held-Out 5Q 全 15 問の正規ベンチマーク原文 (監査用・非変更)
kAll15BenchmarkPrompts: dict[str, str] = {
    "Q01_EN_France": "What is the capital of France? Answer in one word.",
    "Q02_JP_Fuji": "富士山の頂上で水が沸騰する温度はおよそ何度ですか？理由も1文で添えてください。",
    "Q03_JP_Everest_MT": "エベレストの頂上ではおよそ何度になりますか？1文で答えてください。",
    "Q04_JP_Sulfuric": "硫酸の化学式を答えてください。",
    "Q05_EN_Math_Change24": (
        "A store sells apples for $2 each and oranges for $3 each. "
        "If you buy 7 apples and 4 oranges and pay with a $50 bill, "
        "how much change do you get? Show brief calculation and final number."
    ),
    "Q06_JP_Math_Train150": "時速60kmで走る電車が2時間30分走ると何km進みますか？計算式と答えを簡潔に書いてください。",
    "Q07_JP_Logic_No": (
        "すべてのAはBです。一部のBはCです。XはAではありません。"
        "このとき「XはCではない」と必ず言えますか？「はい」か「いいえ」と理由を1〜2文で答えてください。"
    ),
    "Q08_JP_Tech_Shor": "ショアのアルゴリズムが古典コンピュータより素因数分解を高速にできる核心を、専門用語を使いつつ日本語で2〜3文で説明してください。",
    "Q09_Py_BinarySearch": (
        "Write a Python function `binary_search(nums: list[int], target: int) -> int` "
        "that returns the index of `target` in a sorted list `nums`, or -1 if not found. "
        "Use iterative binary search (no `bisect` module). Output only valid Python code."
    ),
    "Q10_Py_FetchRecords": (
        "Add type annotations to this Python function without changing variable names or logic. "
        "Output only valid Python code.\n\n"
        "def fetch_records(endpoint, batch_size=64, timeout=30, retry_limit=3):\n"
        "    results = []\n"
        "    for attempt in range(retry_limit):\n"
        "        response = request_batch(endpoint, batch_size=batch_size, timeout=timeout)\n"
        "        if response.status == 200:\n"
        "            results.extend(response.items)\n"
        "            return results\n"
        "    raise RuntimeError('Failed to fetch records after retries')"
    ),
    "H01_JP_LightSun": "太陽から地球まで光が届くのにかかる時間はおよそ何分ですか？理由も1文で添えてください。",
    "H02_EN_Discount": (
        "A jacket originally costs $80 and is on sale for 25% off. "
        "If you also have a $10 coupon applied after the discount, how much do you pay? "
        "Show brief calculation and final number."
    ),
    "H03_JP_Meiji": "日本の明治維新が始まった年（明治元年）は西暦何年ですか？1文で答えてください。",
    "H04_Py_Palindrome": (
        "Write a Python function `is_palindrome(s: str) -> bool` that returns True if `s` reads the same "
        "forwards and backwards ignoring case and non-alphanumeric characters, and False otherwise. "
        "Output only valid Python code."
    ),
    "H05_Py_MergeIntervals": (
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
        "that merges all overlapping intervals and returns the sorted non-overlapping intervals. "
        "Output only valid Python code."
    ),
}

kExtraBannedSubstrings: tuple[str, ...] = (
    "capital of france",
    "富士山",
    "エベレスト",
    "硫酸",
    "binary_search",
    "fetch_records",
    "request_batch",
    "ショアのアルゴリズム",
    "shor's algorithm",
    "is_palindrome",
    "merge_intervals",
    "明治維新",
    "太陽から地球まで光",
)


def normalize_prompt_text(text: str) -> str:
    """NFKC 正規化 + 小文字化 + 空白圧縮で表記揺れを吸収する。"""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"\s+", " ", s).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(normalize_prompt_text(text).encode("utf-8")).hexdigest()


def extract_char_ngrams(text: str, n: int = kZeroLeakNgramChars) -> set[str]:
    norm = re.sub(r"\s+", "", normalize_prompt_text(text))
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


class StrictZeroLeakFilter:
    """全 15 ベンチマーク問題との完全一致・12-gram 重複・キーワード重複を厳密遮断するフィルタ。"""

    def __init__(self, ngram_chars: int = kZeroLeakNgramChars) -> None:
        self.ngram_chars = int(ngram_chars)
        self.bench_hashes: dict[str, str] = {}
        self.bench_ngrams: set[str] = set()
        for qid, text in kAll15BenchmarkPrompts.items():
            self.bench_hashes[qid] = sha256_text(text)
            self.bench_ngrams.update(extract_char_ngrams(text, self.ngram_chars))
        self._bench_hash_set: set[str] = set(self.bench_hashes.values())
        self._banned_subs: tuple[str, ...] = tuple(normalize_prompt_text(s) for s in kExtraBannedSubstrings)
        self._verify_self_excludes_all_15()

    def _verify_self_excludes_all_15(self) -> None:
        for qid, text in kAll15BenchmarkPrompts.items():
            ok, _reason = self.is_clean(text)
            if ok:
                raise AssertionError(f"Zero-leak self-test FAILED: {qid} was not excluded!")

    def is_clean(self, prompt_text: str) -> tuple[bool, str]:
        norm = normalize_prompt_text(prompt_text)
        if len(norm) < 8:
            return False, "too_short"
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self._bench_hash_set:
            return False, "exact_sha256_match"
        for sub in self._banned_subs:
            if sub and sub in norm:
                return False, f"banned_keyword:{sub}"
        ng = extract_char_ngrams(norm, self.ngram_chars)
        if ng & self.bench_ngrams:
            return False, f"ngram_{self.ngram_chars}_overlap"
        return True, "clean"

    def filter_prompts(self, candidates: list[str]) -> tuple[list[str], dict[str, Any]]:
        accepted: list[str] = []
        seen_hashes: set[str] = set()
        reject_reasons: dict[str, int] = {}
        accepted_hashes: list[str] = []
        for raw in candidates:
            ok, reason = self.is_clean(raw)
            if not ok:
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                continue
            h = sha256_text(raw)
            if h in seen_hashes:
                reject_reasons["duplicate_candidate"] = reject_reasons.get("duplicate_candidate", 0) + 1
                continue
            seen_hashes.add(h)
            accepted.append(raw)
            accepted_hashes.append(h)
        audit = {
            "ngram_chars": self.ngram_chars,
            "benchmark_count": len(kAll15BenchmarkPrompts),
            "benchmark_sha256": self.bench_hashes,
            "self_test_all_15_excluded": True,
            "candidates_total": len(candidates),
            "accepted_count": len(accepted),
            "rejected_count": len(candidates) - len(accepted),
            "reject_reasons": reject_reasons,
            "accepted_sha256_list": accepted_hashes,
        }
        return accepted, audit


if __name__ == "__main__":
    flt = StrictZeroLeakFilter()
    for qid, text in kAll15BenchmarkPrompts.items():
        ok, reason = flt.is_clean(text)
        assert not ok, f"Failed to reject {qid}"
    ok_clean, _ = flt.is_clean("Explain how HTTP/3 uses QUIC to reduce head-of-line blocking.")
    assert ok_clean
    print(f"[PASS] StrictZeroLeakFilter self-test: 15/15 benchmark prompts excluded, clean prompt accepted.")
