#!/usr/bin/env python3
"""KISNnoichigeki V6.5.1 — 7.5-Minute 2-Bit H64-VQ Self-Distillation Pipeline (Pure MIT Script).

このファイルの責務 (Responsibility):
  - 重みファイルやトレースデータを配布せず、ユーザー自身の環境上で以下 3 工程を再現実行し、
    2-bit H64-VQ 圧縮モデル専用の自己蒸留済み DSpark ドラフター GGUF を生成する:
      1) `prep-prompts`: 公開 6 問ベンチマークとは完全独立（ホールドアウト）の自前 MIT
                         キャリブレーション用プロンプト JSONL を生成する。
      2) `dump-traces` : ユーザー自身の 2-bit H64-VQ モデル (`LLAMA_UNIT_GPU_RESIDUAL_M=0`,
                         `LLAMA_UNIT_GPU_H64_DYNAMIC_RAM=1`) で `dspark-dump` を実行し、
                         約 5 分間の隠れ状態＋ターゲットトークン軌跡を採取する。
      3) `train-gguf`  : ユーザー自身の公式 `dspark-official-f16.gguf`（`deepseek41_dspark_export_official_r830.py`
                         で抽出済み）から 128 エキスパートを凍結したまま密層・Attention・Markov・Confidence
                         ヘッドの 69 テンソル（6.36 億パラメータ）のみを約 2.5 分で自己蒸留し、
                         元型（Q8_0 / BF16 / F32）のまま新 GGUF へ書き戻す。

ここでは扱わないこと (Out of Scope):
  - 学習済み重み・差分バイナリ・隠れ状態トレースの配布（MIT コードのみ配布する方針）。
  - 公式モデル本体のダウンロードおよび safetensors からの初回抽出（`deepseek41_dspark_export_official_r830.py` 側の責務）。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

# ---- 単位付き名前定数（公開 6 問ベンチマークとは重複しない自前キャリブレーション設定） ----
kDefaultDumpMaxTokens = 256
kDefaultDumpParallel = 1
kDefaultTrainMaxSteps = 260
kDefaultTrainMaxMinutes = 4.5
kDefaultMinFreeRamGib = 2.5
kDefaultGrowFreeRamGib = 3.5

# 公式 6 問ベンチマーク（jp_arith / python_code / math_proof / gsm8k_word / en_science / jp_logic）と
# 一切重複しない多様な自己蒸留用プロンプト（コード・数学・日本語解説・英語科学・論理・JSON 構造化）。
kCalibrationPrompts: tuple[str, ...] = (
    "Write a concise Python function `merge_intervals(intervals)` and explain its O(n log n) complexity.",
    "Implement binary search in C++17 using `std::vector<int>` without recursion and handle empty input.",
    "Write a Python LRU cache class using `collections.OrderedDict` with `get` and `put` methods.",
    "Explain why TCP uses a three-way handshake and what SYN cookies defend against in 4 bullet points.",
    "Solve the linear system: 2x + 3y = 19 and 5x - y = 5. Show each step clearly.",
    "Prove that the sum of the first n odd positive integers equals n^2 by mathematical induction.",
    "A cyclist rides 45 km at 18 km/h and returns along the same route at 15 km/h. Compute the average speed.",
    "Explain the difference between virtual memory reservation with mmap and physical RSS commitment on Linux.",
    "Summarize how RoCEv2 RDMA bypasses the kernel TCP stack to achieve sub-10 microsecond latency.",
    "日本語で、データベースのB木インデックスとハッシュインデックスの使い分けを簡潔に3点で説明してください。",
    "日本語で、HTTP/2の多重化とHTTP/3（QUIC）がヘッドオブラインブロッキングをどう解決するか説明してください。",
    "ある工場では製品Aを1時間あたり18個、製品Bを1時間あたり24個生産できます。合計5時間で102個作るとき、各時間を求めてください。",
    "日本語で、Linuxのmadvise(MADV_DONTNEED)が匿名メモリページに与える影響を分かりやすく解説してください。",
    "Write a clean bash one-liner using `awk` to compute the average of column 3 in a CSV file.",
    "Explain why speculative decoding preserves the exact target distribution under lossless rejection sampling.",
    "Give a compact JSON schema describing a benchmark run with fields: model, tok_per_sec, swap_kib, and passed.",
    "Write a short Rust function that reverses words in a string slice without allocating intermediate vectors.",
    "Explain why half-precision FP16 can overflow at 65504 while BF16 preserves FP32 dynamic range.",
    "日本語で、再帰関数を末尾再帰またはループへ書き換える利点とスタックオーバーフロー防止について説明してください。",
    "Derive the closed-form derivative of f(x) = x^2 * exp(-3x) and find its critical points.",
)

kDs41Bos = "<｜begin▁of▁sentence｜>"
kDs41User = "<｜User｜>"
kDs41Assistant = "<｜Assistant｜></think>"


def cmd_prep_prompts(out_jsonl: Path) -> None:
    """Write self-authored calibration prompts strictly disjoint from the 6 official eval prompts."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for idx, text in enumerate(kCalibrationPrompts):
            row = {
                "id": f"calib_{idx:03d}",
                "prompt": f"{kDs41Bos}{kDs41User}{text}{kDs41Assistant}",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[PREP_OK] Wrote {len(kCalibrationPrompts)} disjoint calibration prompts -> {out_jsonl}")


def cmd_dump_traces(args: argparse.Namespace) -> None:
    """Run `dspark-dump` against the user's 2-bit H64-VQ model (Dynamic Elastic UMA enabled)."""
    args.dump_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if args.lib_dir is not None:
        env["LD_LIBRARY_PATH"] = f"{args.lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["LLAMA_UNIT_GPU"] = "1"
    env["LLAMA_UNIT_GPU_PREFILL"] = "1"
    env["LLAMA_UNIT_GPU_RESIDUAL_M"] = "0"
    env["LLAMA_UNIT_GPU_H64_DYNAMIC_RAM"] = "1"
    env["LLAMA_UNIT_GPU_H64_MIN_FREE_GB"] = f"{args.min_free_gb:.2f}"
    env["LLAMA_UNIT_GPU_H64_GROW_FREE_GB"] = f"{args.grow_free_gb:.2f}"
    env["LLAMA_UNIT_GPU_H64_BG_WARMUP"] = "0"
    if args.h64_dir is not None:
        env["LLAMA_UNIT_GPU_H64_VQ_DIR"] = str(args.h64_dir)
    if args.h64_host is not None:
        env["LLAMA_UNIT_GPU_H64_VQ_HOST"] = str(args.h64_host)

    cmd = [
        str(args.dspark_dump_bin),
        "-m", str(args.model_gguf),
        "-ngl", "99",
        "-c", "4096",
        "-ot", "_exps=CPU,engram_embd=CPU",
        "--prompts", str(args.prompts_jsonl),
        "--out-dir", str(args.dump_dir),
        "--max-tokens", str(args.max_tokens),
        "--parallel", str(args.parallel),
    ]
    print("[DUMP_CMD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def cmd_train_gguf(args: argparse.Namespace) -> None:
    """Delegate fine-tuning and lossless GGUF writeback to `dspark_distill_r849.py`."""
    script_dir = Path(__file__).resolve().parent
    distill_script = script_dir / "dspark_distill_r849.py"
    if not distill_script.exists():
        raise SystemExit(f"Required companion script missing: {distill_script}")
    cmd = [
        sys.executable,
        "-u",
        str(distill_script),
        "train",
        str(args.workdir),
        str(args.dump_dir),
        str(args.out_dir),
        str(args.max_steps),
        f"{args.max_minutes:.2f}",
    ]
    print("[TRAIN_CMD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KISNnoichigeki V6.5.1 — 2-Bit H64-VQ Self-Distillation Pipeline (Pure MIT)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prep-prompts", help="Generate disjoint self-authored calibration prompts")
    p_prep.add_argument("--out-jsonl", type=Path, required=True)

    p_dump = sub.add_parser("dump-traces", help="Dump 2-bit H64-VQ hidden-state + token traces")
    p_dump.add_argument("--dspark-dump-bin", type=Path, required=True)
    p_dump.add_argument("--lib-dir", type=Path, default=None)
    p_dump.add_argument("--model-gguf", type=Path, required=True)
    p_dump.add_argument("--h64-dir", type=Path, default=None)
    p_dump.add_argument("--h64-host", type=str, default=None)
    p_dump.add_argument("--prompts-jsonl", type=Path, required=True)
    p_dump.add_argument("--dump-dir", type=Path, required=True)
    p_dump.add_argument("--max-tokens", type=int, default=kDefaultDumpMaxTokens)
    p_dump.add_argument("--parallel", type=int, default=kDefaultDumpParallel)
    p_dump.add_argument("--min-free-gb", type=float, default=kDefaultMinFreeRamGib)
    p_dump.add_argument("--grow-free-gb", type=float, default=kDefaultGrowFreeRamGib)

    p_train = sub.add_parser("train-gguf", help="Self-distill official DSpark GGUF on 2-bit traces")
    p_train.add_argument("--workdir", type=Path, required=True)
    p_train.add_argument("--dump-dir", type=Path, required=True)
    p_train.add_argument("--out-dir", type=Path, required=True)
    p_train.add_argument("--max-steps", type=int, default=kDefaultTrainMaxSteps)
    p_train.add_argument("--max-minutes", type=float, default=kDefaultTrainMaxMinutes)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prep-prompts":
        cmd_prep_prompts(args.out_jsonl)
    elif args.command == "dump-traces":
        cmd_dump_traces(args)
    elif args.command == "train-gguf":
        cmd_train_gguf(args)


if __name__ == "__main__":
    main()
