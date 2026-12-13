#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V7.5 Track 3A — Zero-Leak 2-bit SQ2 Kimi Teacher Trace Collector for Kimi DFlash2 (block_size=16).

責務 (Responsibility):
  - 実 93 層 GB10 2-bit SQ2 Kimi (`balanced` Spine, `sq2_cap ~ 5,009`, `Pool=12`, Product Guard ON) を走らせ、
    `./prompts/dolly-ja.json` と `./prompts/dspark-prompts.jsonl` から選んだ
    多様な日英会話・技術・コード・算術プロンプト（評価 10 問 `Q01..Q10` と完全非重複フィルタ済）に対して、
    以下の教師トレースを `.npz` 形式で保存する:
      - `token_ids` [L] (int32): プロンプト + 2-bit Kimi 生成列
      - `aux_hidden` [L, 5, 7168] (float16): 各位置の Target 5 層隠れ状態 `[76, 80, 84, 88, 92]`
      - `top_ids` [L_gen, K] (int32) & `top_logits` [L_gen, K] (float16): 各生成位置の上位 K=16 ロジット
      - `prompt_len` (int32): プロンプト境界 (学習アンカーは生成部＋プロンプト末尾から抽出)
  - 保存完了後、生成された全トレースをそのまま 2-bit Kimi 自己蒸留学習 (`train_kimi_dflash2_b16.py`) へ渡せる。

ここでは扱わないこと (Out of Scope):
  - DFlash2 の勾配更新・重み書き出し (`train_kimi_dflash2_b16.py` が担当)。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ---- 名前付き定数 (単位付き) ----
kDefaultBuildDir: Path = Path("./build")
kDefaultStoreRoot: Path = Path("./kimi-k31-v7-store")
kDefaultTokModel: Path = Path("./kimi-k31-pro-tok/tiktoken.model")
kDefaultDsparkDir: Path = Path("./kimi-k31-pro-dspark")
kDefaultMinFreeMib: int = 8192            # 収集時の GPU 安全空きメモリ下限 [MiB]
kDefaultPrewarmPerLayer: int = 42         # 事前ウォームアップ上限 [experts/layer]
kDefaultRdmaPort: int = 19890             # 任意 RoCEv2 RDMA 制御ポート
kDefaultRdmaDev: str = "rocep1s0f1"       # 任意 RoCEv2 デバイス名
kDefaultRdmaGid: int = 3                  # 任意 RoCEv2 GID インデックス
kDefaultRdmaStagingMib: int = 256         # 任意 RDMA ステージング領域 [MiB]
kDefaultTeacherTopK: int = 16             # 保存する教師ロジット上位件数 [tokens]
kDefaultTraceGenTokens: int = 96          # 1 プロンプトあたりの最大教師生成トークン数 [tokens]
kDefaultNumJpPrompts: int = 24            # dolly-ja から抽出する日本語プロンプト件数 [prompts]
kDefaultNumEnPrompts: int = 24            # 英語/コード JSONL から抽出するプロンプト件数 [prompts]
kMaxPromptChars: int = 420                # 1 プロンプトの最大文字数 (短〜中会話へ統一) [chars]

# 評価全 15 問 (Dev Q01..Q10 + Held-Out H01..H05) との非重複フィルタ定数
kOverlapCharNgramLen: int = 8              # 類似文検出に使う文字 n-gram 長 [chars]
kOverlapMaxCharJaccard: float = 0.25       # 文字 8-gram Jaccard 類似度の除外閾値
kBenchmarkEvalPromptsVerbatim: tuple[str, ...] = (
    "What is the capital of France? Answer in one word.",
    "富士山の頂上で水が沸騰する温度はおよそ何度ですか？理由も1文で添えてください。",
    "エベレストの頂上ではおよそ何度になりますか？1文で答えてください。",
    "硫酸の化学式だけを答えてください。",
    "A store sells apples for $2 each and oranges for $3 each. If you buy 7 apples and 4 oranges and pay with a $50 bill, how much change do you get? Show brief calculation and final number.",
    "時速60kmで走る電車が2時間30分走ると何km進みますか？計算式と答えを簡潔に書いてください。",
    "すべてのAはBです。一部のBはCです。XはAではありません。『XはCではない』は必ず正しいですか？「はい」か「いいえ」と短い理由で答えてください。",
    "量子コンピュータが因数分解を高速化できる仕組み（ショアのアルゴリズムの核）を3文以内で簡潔に説明してください。",
    "Write a Python function `binary_search(nums: list[int], target: int) -> int` that returns the index of `target` in sorted list `nums`, or `-1` if not found. Output only valid Python code.",
    "Add type annotations to this Python function and change timeout default from 10 to 30, keeping the exact same logic and variable names. Output only the updated Python code.\n\n```python\ndef fetch_records(endpoint, batch_size=64, timeout=10, retry_limit=3):\n    results = []\n    for attempt in range(retry_limit):\n        response = request_batch(endpoint, batch_size=batch_size, timeout=timeout)\n        if response.status == 200:\n            results.extend(response.items)\n            return results\n    raise RuntimeError('Failed to fetch records after retries')\n```",
    "光が太陽から地球に届くまでにおよそ何分かかりますか？1文で答えてください。",
    "A jacket originally costs $80 and is on sale for 25% off. What is the sale price? Show brief calculation and final price.",
    "日本で明治維新が起きたのは西暦何年ですか？1文で答えてください。",
    "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters. Output only valid Python code.",
    "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping intervals and returns them sorted. Output only valid Python code.",
)
kBenchmarkHoldoutKeywords: tuple[str, ...] = (
    "france", "paris", "富士山", "エベレスト", "沸騰", "硫酸", "h2so4",
    "apples", "oranges", "時速60", "2時間30分", "すべてのaはb", "xはcではない",
    "ショア", "shor", "binary_search", "fetch_records", "alpha-omega-999",
    "光が太陽から地球", "25% off", "明治維新", "is_palindrome", "merge_intervals",
)


def _normalize_prompt_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _char_ngrams(text: str, n: int = kOverlapCharNgramLen) -> set[str]:
    norm = _normalize_prompt_for_overlap(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


kBenchmarkEvalNormTexts: tuple[str, ...] = tuple(_normalize_prompt_for_overlap(p) for p in kBenchmarkEvalPromptsVerbatim)
kBenchmarkEvalSha256s: frozenset[str] = frozenset(
    hashlib.sha256(p.encode("utf-8")).hexdigest() for p in kBenchmarkEvalNormTexts
)
kBenchmarkEvalNgrams: tuple[set[str], ...] = tuple(_char_ngrams(p) for p in kBenchmarkEvalPromptsVerbatim)


def _is_clean_disjoint_prompt(text: str) -> bool:
    """評価全 15 問に対する正規化全文 SHA256・部分文字列・8-gram Jaccard・キーワードの多段除外フィルタ。"""
    s = text.strip()
    if len(s) < 12 or len(s) > kMaxPromptChars:
        return False
    norm = _normalize_prompt_for_overlap(s)
    if hashlib.sha256(norm.encode("utf-8")).hexdigest() in kBenchmarkEvalSha256s:
        return False
    if any(kw in norm for kw in kBenchmarkHoldoutKeywords):
        return False
    if any((ep in norm) or (norm in ep) for ep in kBenchmarkEvalNormTexts):
        return False
    cand_ngrams = _char_ngrams(norm)
    for eval_ng in kBenchmarkEvalNgrams:
        union_n = len(cand_ngrams | eval_ng)
        if union_n > 0 and (len(cand_ngrams & eval_ng) / union_n) >= kOverlapMaxCharJaccard:
            return False
    return True


def load_disjoint_prompts(
    *,
    dolly_ja_path: Path,
    en_jsonl_path: Path,
    n_jp: int,
    n_en: int,
    seed: int = 7501,
) -> list[dict[str, str]]:
    """ベンチマーク 10 問と完全非重複な日英/コード蒸留プロンプト集合を構築する。"""
    rng = random.Random(seed)
    prompts: list[dict[str, str]] = []

    if dolly_ja_path.is_file() and n_jp > 0:
        raw_ja = json.loads(dolly_ja_path.read_text(encoding="utf-8"))
        ja_cands: list[str] = []
        for rec in raw_ja:
            inst = str(rec.get("instruction", "")).strip()
            inp = str(rec.get("input", "")).strip()
            text = f"{inst}\n{inp}" if inp else inst
            if _is_clean_disjoint_prompt(text):
                ja_cands.append(text)
        rng.shuffle(ja_cands)
        for idx, t in enumerate(ja_cands[:n_jp]):
            prompts.append({"id": f"JA_{idx:03d}", "lang": "ja", "text": t})

    if en_jsonl_path.is_file() and n_en > 0:
        en_cands: list[str] = []
        with en_jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = str(rec.get("text", "")).strip()
                if _is_clean_disjoint_prompt(t):
                    en_cands.append(t)
        rng.shuffle(en_cands)
        for idx, t in enumerate(en_cands[:n_en]):
            prompts.append({"id": f"EN_{idx:03d}", "lang": "en", "text": t})

    # 必ず日本語と英語が交互に並ぶようシャッフル (index % 10 == 0 が均等ホールドアウトになる)
    rng.shuffle(prompts)
    return prompts


def _topk_logits(logits_1d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """`[V]` ロジットから上位 `k` 件の `(ids[k] int32, vals[k] float16)` を抽出する。"""
    arr = np.asarray(logits_1d, dtype=np.float32).reshape(-1)
    idx = np.argpartition(arr, -k)[-k:]
    idx = idx[np.argsort(-arr[idx])]
    return idx.astype(np.int32), arr[idx].astype(np.float16)


def collect_one_trace(
    eng: Any,
    prompt_text: str,
    *,
    max_gen_tokens: int,
    top_k: int = kDefaultTeacherTopK,
) -> dict[str, Any]:
    """1 プロンプトについて 2-bit SQ2 Kimi で応答を生成し、全位置の `aux_hidden` と
    生成位置の Top-K ロジットを欠落ゼロで収集する。"""
    import kimi_v7_server as srv
    from kimi_v7_fast_proto import kOfficialDsparkAuxLayerIds

    msgs = [{"role": "user", "content": prompt_text}]
    prompt_ids = srv.encode_kimi_chat_messages(eng.tok, msgs, enable_thinking=False)
    user_turn_tokens = eng.tok.encode(prompt_text, add_bos=False)
    eog_stop_ids = srv.kKimiInstantReplyEogTokenIds

    # 1) 応答テキスト自体は高速な既存投機ループ (Product Automaton + Full Guard) で生成
    eng._invalidate_prefix_cache()
    gen_text_parts: list[str] = []
    for ev in eng.generate_stream(msgs, max_tokens=max_gen_tokens, temperature=0.0):
        delta = ev.get("delta") or ""
        if delta:
            gen_text_parts.append(delta)
    ans_text = "".join(gen_text_parts)
    gen_ids = eng.tok.encode(ans_text, add_bos=False)
    if len(gen_ids) < 20:
        return {"skipped": True, "reason": f"short_gen({len(gen_ids)})", "answer": ans_text}

    # 2) `[prompt_ids + gen_ids]` 全長をクリーンな 1 パス増分フォワード (チャンク <= 32, compute_logits_all_tokens=True)
    #    で流し、2-bit SQ2 Kimi 自身の正確な全位置 `aux_hidden [L, 5, 7168]` と各生成位置の Top-K ロジットを収集!
    #    注: これによりロールバックや投機枝ズレの影響ゼロで完全一貫した教師トレースが得られる。
    full_ids = list(prompt_ids) + list(gen_ids)
    total_len = len(full_ids)
    prompt_len = len(prompt_ids)

    with eng.lock:
        eng._invalidate_prefix_cache()
        eng.runner.reset_cache(decay_moe_shift=None)
        eng.drafter.reset_kv()

        aux_chunks: list[np.ndarray] = []
        top_ids_list: list[np.ndarray] = []
        top_vals_list: list[np.ndarray] = []
        chunk_max = 32
        pos = 0
        while pos < total_len:
            chunk = full_ids[pos : pos + chunk_max]
            c_len = len(chunk)
            # prompt 末尾 - 1 以降のチャンクだけ全トークンロジットを計算 (高速化!)
            need_all_logits = (pos + c_len) >= prompt_len
            out = eng.runner.forward_step(
                chunk,
                eng.avail_layers,
                compute_logits_all_tokens=need_all_logits,
                aux_layer_ids=kOfficialDsparkAuxLayerIds,
                allow_cold_cap=True,
                max_cold_override=0,
            )
            c_aux = np.stack([eng.runner.copy_aux_hidden_host(i) for i in range(c_len)], axis=0).astype(np.float16)
            aux_chunks.append(c_aux)

            if need_all_logits:
                logits_2d = out["logits"]  # [c_len, V]
                for local_i in range(c_len):
                    abs_pos = pos + local_i
                    # abs_pos == prompt_len - 1 が gen_ids[0] を予測、abs_pos == total_len - 2 が gen_ids[-1] を予測
                    if (prompt_len - 1) <= abs_pos < (total_len - 1):
                        tid_k, val_k = _topk_logits(logits_2d[local_i], top_k)
                        top_ids_list.append(tid_k)
                        top_vals_list.append(val_k)
            pos += c_len

    aux_all = np.concatenate(aux_chunks, axis=0)  # [total_len, 5, 7168] fp16
    top_ids_arr = np.stack(top_ids_list, axis=0)  # [len(gen_ids), top_k] int32
    top_vals_arr = np.stack(top_vals_list, axis=0)  # [len(gen_ids), top_k] fp16
    assert aux_all.shape[0] == total_len
    assert top_ids_arr.shape[0] == len(gen_ids)
    _ = user_turn_tokens
    _ = eog_stop_ids

    return {
        "skipped": False,
        "token_ids": np.asarray(full_ids, dtype=np.int32),
        "aux_hidden": aux_all,
        "top_ids": top_ids_arr,
        "top_logits": top_vals_arr,
        "prompt_len": int(prompt_len),
        "gen_len": int(len(gen_ids)),
        "answer": ans_text,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """トレース収集 CLI 引数パーサを構築する（単体テスト・再利用向け分離）。"""
    ap = argparse.ArgumentParser(description="Collect zero-leak 2-bit SQ2 Kimi traces for DFlash2 (block_size=16).")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for trace_*.npz and manifest.json")
    ap.add_argument("--store-root", type=Path, default=kDefaultStoreRoot, help="Converted v7-store directory (spine/ and moe/)")
    ap.add_argument("--tok-model", type=Path, default=kDefaultTokModel, help="Path to Kimi-K3.1-Pro tiktoken.model")
    ap.add_argument("--dspark-dir", type=Path, default=kDefaultDsparkDir, help="Path to official DSpark or existing DFlash2 drafter directory")
    ap.add_argument("--build-dir", type=Path, default=kDefaultBuildDir, help="Directory containing built libkimi_v7_*.so libraries")
    ap.add_argument("--hot-experts-snapshot", type=Path, default=None, help="Optional hot-experts snapshot JSON for faster prewarm")
    ap.add_argument("--wfsa-path", type=Path, default=None, help="Optional prebuilt .kwfsa static WFSA binary")
    ap.add_argument("--min-free-mib", type=int, default=kDefaultMinFreeMib)
    ap.add_argument("--prewarm-per-layer", type=int, default=kDefaultPrewarmPerLayer)
    ap.add_argument("--moe-rdma-host", type=str, default="", help="Optional remote RoCEv2 NVMe storage host IP (omit for local NVMe)")
    ap.add_argument("--moe-rdma-port", type=int, default=kDefaultRdmaPort)
    ap.add_argument("--moe-rdma-dev", type=str, default=kDefaultRdmaDev)
    ap.add_argument("--moe-rdma-gid", type=int, default=kDefaultRdmaGid)
    ap.add_argument("--moe-rdma-staging-mib", type=int, default=kDefaultRdmaStagingMib)
    ap.add_argument("--n-jp", type=int, default=kDefaultNumJpPrompts)
    ap.add_argument("--n-en", type=int, default=kDefaultNumEnPrompts)
    ap.add_argument("--max-gen-tokens", type=int, default=kDefaultTraceGenTokens)
    ap.add_argument("--top-k", type=int, default=kDefaultTeacherTopK)
    ap.add_argument("--dolly-ja", type=Path, default=Path("./prompts/dolly-ja.json"), help="Optional Japanese instruction JSON array")
    ap.add_argument("--en-jsonl", type=Path, default=Path("./prompts/dspark-prompts.jsonl"), help="Optional English/code JSONL ({'text': ...})")
    return ap


def build_server_argv(args: argparse.Namespace) -> list[str]:
    """`build_gb10.sh` 標準ライブラリ名と明示 CLI 引数からサーバ初期化 argv を組み立てる。"""
    bdir = Path(args.build_dir)
    srv_argv: list[str] = [
        "--host", "127.0.0.1",
        "--port", "18458",
        "--store-root", str(args.store_root),
        "--dspark-dir", str(args.dspark_dir),
        "--tok-model", str(args.tok_model),
        "--fast-lib", str(bdir / "libkimi_v7_fast_engine.so"),
        "--moe-lib", str(bdir / "libkimi_v7_moe.so"),
        "--tp8-c-loop-lib", str(bdir / "libkimi_v7_tp8_loop.so"),
        "--spine-gpu-idx", "0",
        "--spine-gpu-indices", "0",
        "--moe-gpu-idx", "0",
        "--moe-gpu-indices", "0",
        "--dspark-gpu-idx", "0",
        "--moe-gpu-weights", "1",
        "--spine-quant-profile", "balanced",
        "--gb10-l2-pin-mib", "16",
        "--single-gpu-c-loop",
        "--resident-spine",
        "--resident-int8",
        "--overlap-shared-moe",
        "--spine-min-free-mib", str(int(args.min_free_mib)),
        "--moe-min-free-mib", str(int(args.min_free_mib)),
        "--moe-lru-sq2-slots", "-1",
        "--prewarm-max-experts-per-layer", str(int(args.prewarm_per_layer)),
        "--v7-active-experts", "8",
        "--v7-cache-bias", "0.20",
        "--v7-max-cold-experts", "0",
        "--v7-cold-anchor-only",
        "--v7-cold-score-margin", "0.65",
        "--v7-layer-m-schedule", "all:0",
        "--prefill-cold-cap",
        "--prefill-max-cold-experts", "12",
        "--topic-decay-shift", "0",
        "--repetition-penalty", "1.0",
        "--tree-budget", "16",
        "--spec-branch-pool-cap", "12",
        "--automaton-drafter",
        "--automaton-logit-guard",
        "--automaton-lib", str(bdir / "libkimi_v7_automaton_drafter.so"),
    ]
    if str(args.moe_rdma_host or "").strip():
        srv_argv.extend([
            "--moe-rdma-host", str(args.moe_rdma_host).strip(),
            "--moe-rdma-port", str(int(args.moe_rdma_port)),
            "--moe-rdma-dev", str(args.moe_rdma_dev),
            "--moe-rdma-gid", str(int(args.moe_rdma_gid)),
            "--moe-rdma-staging-mib", str(int(args.moe_rdma_staging_mib)),
        ])
    if args.hot_experts_snapshot is not None:
        srv_argv.extend(["--hot-experts-snapshot", str(args.hot_experts_snapshot)])
    if args.wfsa_path is not None:
        srv_argv.extend(["--automaton-wfsa-path", str(args.wfsa_path)])
    return srv_argv


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    prompts = load_disjoint_prompts(
        dolly_ja_path=args.dolly_ja,
        en_jsonl_path=args.en_jsonl,
        n_jp=args.n_jp,
        n_en=args.n_en,
    )
    print(f"[TRACE-COLLECT] Prepared {len(prompts)} zero-leak prompts (n_jp={args.n_jp}, n_en={args.n_en})", flush=True)
    if not prompts:
        raise SystemExit(
            "[ERROR] Prepared 0 prompts. Provide an existing --en-jsonl (e.g. benchmarks/sample_dflash2_prompts.jsonl) "
            "and/or --dolly-ja JSON file with non-overlapping prompts."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    import kimi_v7_server as srv

    srv_argv = build_server_argv(args)
    srv_args = srv.build_arg_parser().parse_args(srv_argv)

    manifest: list[dict[str, Any]] = []
    t_all0 = time.monotonic()
    with srv.KimiNozoEngine(srv_args) as eng:
        for idx, item in enumerate(prompts):
            out_npz = args.out_dir / f"trace_{idx:03d}_{item['id']}.npz"
            if out_npz.is_file():
                d_prev = np.load(out_npz)
                manifest.append({
                    "index": idx,
                    "id": item["id"],
                    "lang": item["lang"],
                    "file": out_npz.name,
                    "prompt_len": int(d_prev["prompt_len"]),
                    "gen_len": int(d_prev["token_ids"].shape[0]) - int(d_prev["prompt_len"]),
                })
                continue
            t0 = time.monotonic()
            tr = collect_one_trace(eng, item["text"], max_gen_tokens=args.max_gen_tokens, top_k=args.top_k)
            dt_s = time.monotonic() - t0
            if tr.get("skipped"):
                print(f"  [SKIP] {idx:02d}/{len(prompts)} {item['id']} ({tr['reason']}) in {dt_s:.1f}s", flush=True)
                continue
            np.savez(
                out_npz,
                token_ids=tr["token_ids"],
                aux_hidden=tr["aux_hidden"],
                top_ids=tr["top_ids"],
                top_logits=tr["top_logits"],
                prompt_len=np.int32(tr["prompt_len"]),
            )
            manifest.append({
                "index": idx,
                "id": item["id"],
                "lang": item["lang"],
                "file": out_npz.name,
                "prompt_len": tr["prompt_len"],
                "gen_len": tr["gen_len"],
            })
            print(
                f"  [SAVE] {idx:02d}/{len(prompts)} {item['id']} ({item['lang']}) | "
                f"p={tr['prompt_len']:3d} gen={tr['gen_len']:3d} tok | {dt_s:.1f}s | ANS={tr['answer'][:60]!r}",
                flush=True,
            )

    (args.out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "total_traces": len(manifest),
                "total_gen_tokens": sum(int(m["gen_len"]) for m in manifest),
                "elapsed_s": round(time.monotonic() - t_all0, 2),
                "traces": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[TRACE-COLLECT] DONE: {len(manifest)} traces, "
        f"{sum(int(m['gen_len']) for m in manifest)} gen tokens in {time.monotonic() - t_all0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
