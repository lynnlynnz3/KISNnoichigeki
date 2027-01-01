#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
DeepSeek-V4.1-Flash-1214 GGUF Tokenizer -> O(1) GPU Vocab Action Map (`ds41_vocab_auto_lut.bin`).

責務 (Responsibility):
  - GGUF メタデータヘッダから `tokenizer.ggml.tokens` (全語彙文字列) と `tokenizer.ggml.token_type`
    を読み取り、各トークン ID を 1 バイトのビットフラグへ事前コンパイルしたフラット配列 (`uint8[vocab_size]`)
    を出力する。
  - 実行時は GPU 上の `kernel_auto_margin_stage2` が `d_vocab_lut[top1_token_id]` を O(1) 1 命令で
    引くだけで `CODE_SYNTAX / MATH_FACT / CODE_FENCE / STRUCT` をホスト同期ゼロ・CPU デコードゼロで判定できる。

ビット定義 (`kisn_universal_automaton.cuh` と厳密一致):
  - bit0 (0x01): kVocabFlagCodeSyntax      ({ } [ ] ; () -> :: def class return など)
  - bit1 (0x02): kVocabFlagMathFact        (数字 0-9, = + ^ % $ ° ℃ など -> 数トークン Dense 維持)
  - bit2 (0x04): kVocabFlagCodeFenceToggle (``` コードブロック境界トグル)
  - bit3 (0x08): kVocabFlagStructSpecial   (特殊制御・<think>・DSML/Tool タグ -> 即 Dense)
"""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

kVocabFlagCodeSyntax: int = 0x01
kVocabFlagMathFact: int = 0x02
kVocabFlagCodeFenceToggle: int = 0x04
kVocabFlagStructSpecial: int = 0x08

kCodeKeywords: frozenset[str] = frozenset({
    "def", "class", "return", "import", "from", "elif", "lambda", "async", "await",
    "struct", "typedef", "constexpr", "template", "typename", "nullptr", "namespace",
    "uint8", "uint16", "uint32", "uint64", "int32", "int64", "float32", "float16",
    "sizeof", "malloc", "calloc", "printf", "fprintf", "include", "pragma", "define",
    "function", "const", "export", "interface", "println", "fn", "impl", "pub",
})
kCodePunctRe = re.compile(r"[{}\[\];]|->|=>|::|==|!=|<=|>=|<<|>>|//|/\*|\*/|__")
kMathRe = re.compile(r"[0-9=%+$^±≈≤≥√∑∫°℃℉]")
kStructRe = re.compile(r"<[｜|/]|</|think>|tool_call|dsml", re.IGNORECASE)

# GGUF scalar byte sizes (GGUF v3 spec)
kGgufScalarSizes: dict[int, int] = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}


def read_gguf_tokens(gguf_path: Path) -> tuple[list[str], list[int]]:
    tokens: list[str] = []
    token_types: list[int] = []
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {magic!r}"
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver in (2, 3), f"Unsupported GGUF version {ver}"

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vtype: int) -> None:
            if vtype == 8:
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
            elif vtype == 9:
                etype, cnt = struct.unpack("<IQ", f.read(12))
                if etype in kGgufScalarSizes:
                    f.seek(kGgufScalarSizes[etype] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(etype)
            else:
                f.seek(kGgufScalarSizes[vtype], 1)

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens" and vtype == 9:
                etype, cnt = struct.unpack("<IQ", f.read(12))
                assert etype == 8, f"unexpected token etype {etype}"
                tokens = [read_str() for _ in range(cnt)]
            elif key == "tokenizer.ggml.token_type" and vtype == 9:
                etype, cnt = struct.unpack("<IQ", f.read(12))
                assert etype == 5, f"unexpected token_type etype {etype}"
                token_types = list(struct.unpack(f"<{cnt}i", f.read(4 * cnt)))
            else:
                skip_val(vtype)
            if tokens and token_types:
                break
    assert len(tokens) > 0, "tokenizer.ggml.tokens not found"
    return tokens, token_types


def classify_token(raw_tok: str, tok_type: int) -> int:
    # BPE スペース置換文字 (Ġ / ▁) を通常スペースへ正規化
    s = raw_tok.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
    flags = 0
    # GGUF token_type: 3=CONTROL, 4=USER_DEFINED (special tags)
    if tok_type in (3, 4) or kStructRe.search(s):
        flags |= kVocabFlagStructSpecial | kVocabFlagCodeSyntax
    if "```" in s:
        flags |= kVocabFlagCodeFenceToggle | kVocabFlagCodeSyntax
    if kMathRe.search(s):
        flags |= kVocabFlagMathFact
    stripped = s.strip()
    if kCodePunctRe.search(s) or stripped in kCodeKeywords:
        flags |= kVocabFlagCodeSyntax
    return flags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tokens, ttypes = read_gguf_tokens(args.gguf)
    if len(ttypes) != len(tokens):
        ttypes = [1] * len(tokens)

    lut = bytearray(len(tokens))
    cnt_code = cnt_math = cnt_fence = cnt_struct = cnt_prose = 0
    for idx, (tok, tt) in enumerate(zip(tokens, ttypes)):
        fl = classify_token(tok, tt)
        lut[idx] = fl
        if fl == 0:
            cnt_prose += 1
        if fl & kVocabFlagCodeSyntax:
            cnt_code += 1
        if fl & kVocabFlagMathFact:
            cnt_math += 1
        if fl & kVocabFlagCodeFenceToggle:
            cnt_fence += 1
        if fl & kVocabFlagStructSpecial:
            cnt_struct += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bytes(lut))
    n = len(tokens)
    print(f"Wrote {args.out} ({n} tokens = {n / 1024.0:.1f} KiB)")
    print(f"  PROSE (0x00) : {cnt_prose:6d} ({100.0 * cnt_prose / n:.1f}%)")
    print(f"  CODE  (0x01) : {cnt_code:6d} ({100.0 * cnt_code / n:.1f}%)")
    print(f"  MATH  (0x02) : {cnt_math:6d} ({100.0 * cnt_math / n:.1f}%)")
    print(f"  FENCE (0x04) : {cnt_fence:6d} ({100.0 * cnt_fence / n:.2f}%)")
    print(f"  STRUCT(0x08) : {cnt_struct:6d} ({100.0 * cnt_struct / n:.2f}%)")


if __name__ == "__main__":
    main()
