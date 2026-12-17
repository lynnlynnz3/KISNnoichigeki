#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
1x DGX Spark 上の `KTR3 (384/384無剪定) + Unsloth GPU DSpark (n_max=4) + Auto-Bypass + BF16 Vision` 総合実測。

責務 (Responsibility):
  - テキスト 5 課題（Code, Sequence, EN_Tech, JA_Science, JA_Chat）を実行し、
    バイパス OFF 時との回答一致（完全ロスレス性）と日本語/低採択の速度回復を検証する。
  - カメラ解析を模擬した 2 枚の画像（看板/状態パネルの日本語解析、メトリクス棒グラフの JSON 抽出）を
    生成し、OpenAI 互換 `image_url` (base64 PNG) で Vision 推論の正確性と速度を検証する。

ここでは扱わないこと (Out of Scope):
  - サーバプロセスの起動・停止 (`run_ktr3_dspark_vision_bench.sh` が担当)。
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

# ---- 名前付き定数 (単位付き) ----
kApiUrl: str = "http://127.0.0.1:18420/v1/chat/completions"
kModelName: str = "ds41-ktr3-dspark-vision"
kDefaultMaxTokens: int = 128            # 1 課題の最大生成トークン数 [tokens]
kWarmupTimeoutSeconds: float = 240.0    # 初回 KTR3 キャッシュ展開を含むウォームアップ上限 [seconds]
kRequestTimeoutSeconds: float = 180.0   # 各課題の HTTP タイムアウト [seconds]
kImgWidthPx: int = 640                  # テスト画像幅 [pixels]
kImgHeightPx: int = 360                 # テスト画像高 [pixels]


def _load_font(size_px: int) -> Any:
    from PIL import ImageFont
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size_px)
    return ImageFont.load_default()


def make_camera_panel_png_b64() -> str:
    """カメラ撮影の計器/案内パネルを模擬した鮮明なテスト PNG を base64 で返す。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (kImgWidthPx, kImgHeightPx), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    f_lg = _load_font(36)
    f_md = _load_font(26)

    # 上部ヘッダバー
    draw.rectangle([0, 0, kImgWidthPx, 72], fill=(22, 62, 128))
    draw.text((24, 16), "GATE B2  |  PLATFORM 3", fill=(255, 255, 255), font=f_lg)

    # 左: 赤い丸インジケータ、右: 緑の四角インジケータ
    draw.ellipse([48, 110, 168, 230], fill=(215, 45, 45), outline=(120, 20, 20), width=4)
    draw.text((62, 245), "ALARM OFF", fill=(40, 40, 40), font=f_md)

    draw.rectangle([450, 110, 570, 230], fill=(35, 165, 75), outline=(20, 100, 45), width=4)
    draw.text((456, 245), "POWER ON", fill=(40, 40, 40), font=f_md)

    # 中央テキスト情報
    draw.text((210, 120), "TEMP: 24.5 C", fill=(20, 20, 20), font=f_md)
    draw.text((210, 168), "TIME: 10:45 AM", fill=(20, 20, 20), font=f_md)
    draw.text((210, 216), "STATUS: NORMAL", fill=(25, 130, 55), font=f_md)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_bar_chart_png_b64() -> str:
    """4 本の数値棒グラフ (CPU 42%, GPU 88%, MEM 65%, DISK 31%) PNG を base64 で返す。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (kImgWidthPx, kImgHeightPx), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(28)
    f_lbl = _load_font(22)

    draw.text((160, 16), "SYSTEM MONITOR (%)", fill=(20, 20, 20), font=f_title)
    bars = [
        ("CPU", 42, (52, 120, 214)),
        ("GPU", 88, (220, 72, 60)),
        ("MEM", 65, (46, 160, 92)),
        ("DISK", 31, (230, 155, 35)),
    ]
    base_y = 300
    max_h = 200
    draw.line([(60, base_y), (580, base_y)], fill=(40, 40, 40), width=3)
    for idx, (name, pct, color) in enumerate(bars):
        x0 = 95 + idx * 125
        x1 = x0 + 75
        h = int(max_h * pct / 100.0)
        y0 = base_y - h
        draw.rectangle([x0, y0, x1, base_y], fill=color, outline=(30, 30, 30), width=2)
        draw.text((x0 + 12, y0 - 30), f"{pct}%", fill=(20, 20, 20), font=f_lbl)
        draw.text((x0 + 12, base_y + 10), name, fill=(20, 20, 20), font=f_lbl)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def post_chat(messages: list[dict[str, Any]], max_tokens: int, timeout_s: float) -> tuple[dict[str, Any], float]:
    payload = json.dumps({
        "model": kModelName,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(kApiUrl, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.monotonic() - t0


def main() -> None:
    # 1) 初回キャッシュ展開ウォームアップ
    _, w_s = post_chat([{"role": "user", "content": "Hi"}], max_tokens=8, timeout_s=kWarmupTimeoutSeconds)
    print(f"WARMUP_DONE in {w_s:.2f}s", flush=True)

    long_para = (
        "DeepSeek-V4.1-Flash uses 40 sparse Mixture-of-Experts layers with 384 routed experts per layer, "
        "activating top-6 routed experts plus a dense shared expert on every token. "
        "When compressing all 384 experts without pruning into a 97.44 GiB KTR3 trellis representation on a single "
        "128 GB unified-memory GPU, memory bandwidth governs both single-token autoregressive decoding and multi-token "
        "prompt prefill. Grouping tokens that route to the same expert reduces redundant expert weight reads from DRAM "
        "during prompt processing and multimodal image encoding. "
    )
    long_prompt_512 = (
        "Read the following technical notes carefully and answer in ONE short sentence: "
        "how many routed experts per layer are active on each token?\n\n"
        + (long_para * 5)
    )

    text_tests = [
        ("Code_Python", "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` with docstring and example usage."),
        ("Sequence_Math", "List the first 25 Fibonacci numbers starting from 0, 1, separated by commas, then briefly state the recurrence relation."),
        ("EN_Tech", "Explain in 4 concise sentences how speculative decoding accelerates autoregressive LLM inference on memory-bandwidth-bound GPUs."),
        ("JA_Science", "空が青く見える理由（レイリー散乱）を、小学生にもわかるように3文で簡潔に説明してください。"),
        ("JA_Chat", "あなたは3歳の娘ひまりを見守るママです。娘が「きょうこうえんでピンクのおはなをみつけたよ！」と言ったら、2〜3文でやさしく答えてください。"),
        ("Long_Prefill_512", long_prompt_512),
    ]

    results: list[dict[str, Any]] = []
    for label, prompt in text_tests:
        data, wall = post_chat([{"role": "user", "content": prompt}], kDefaultMaxTokens, kRequestTimeoutSeconds)
        tim = data.get("timings", {})
        ans = data["choices"][0]["message"].get("content", "").strip()
        dn = int(tim.get("draft_n", 0))
        da = int(tim.get("draft_n_accepted", 0))
        acc_pct = (100.0 * da / dn) if dn > 0 else 0.0
        rec = {
            "id": label,
            "kind": "text",
            "wall_s": round(wall, 3),
            "pp_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
            "tg_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
            "pred_n": int(tim.get("predicted_n", 0)),
            "draft_acc": da,
            "draft_n": dn,
            "acc_pct": round(acc_pct, 1),
            "answer": ans,
        }
        results.append(rec)
        print(
            f"\n[{label}] wall={wall:.2f}s | pp={rec['pp_tps']:.1f} | tg={rec['tg_tps']:.2f} tok/s | "
            f"pred={rec['pred_n']} | draft={da}/{dn} ({acc_pct:.1f}%)",
            flush=True,
        )
        print("  ANS:", ans.replace("\n", " "), flush=True)

    # 2) カメラ/画像解析 2 課題 (BF16 Vision mmproj)
    panel_b64 = make_camera_panel_png_b64()
    chart_b64 = make_bar_chart_png_b64()
    vision_tests = [
        (
            "Vision_Camera_Panel_JA",
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{panel_b64}"},
                        },
                        {
                            "type": "text",
                            "text": "このカメラ画像に表示されているゲート名、温度、時刻、ステータス、および左右の図形の色と形を、日本語で簡潔に報告してください。",
                        },
                    ],
                }
            ],
        ),
        (
            "Vision_Chart_JSON",
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{chart_b64}"},
                        },
                        {
                            "type": "text",
                            "text": "Read the 4 percentage values (CPU, GPU, MEM, DISK) from this bar chart image and output ONLY a valid JSON object like {\"cpu\": 0, \"gpu\": 0, \"mem\": 0, \"disk\": 0}.",
                        },
                    ],
                }
            ],
        ),
    ]

    for label, msgs in vision_tests:
        data, wall = post_chat(msgs, kDefaultMaxTokens, kRequestTimeoutSeconds)
        tim = data.get("timings", {})
        ans = data["choices"][0]["message"].get("content", "").strip()
        dn = int(tim.get("draft_n", 0))
        da = int(tim.get("draft_n_accepted", 0))
        acc_pct = (100.0 * da / dn) if dn > 0 else 0.0
        rec = {
            "id": label,
            "kind": "vision",
            "wall_s": round(wall, 3),
            "pp_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
            "tg_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
            "pred_n": int(tim.get("predicted_n", 0)),
            "draft_acc": da,
            "draft_n": dn,
            "acc_pct": round(acc_pct, 1),
            "answer": ans,
        }
        results.append(rec)
        print(
            f"\n[{label}] wall={wall:.2f}s | pp={rec['pp_tps']:.1f} | tg={rec['tg_tps']:.2f} tok/s | "
            f"pred={rec['pred_n']} | draft={da}/{dn} ({acc_pct:.1f}%)",
            flush=True,
        )
        print("  ANS:", ans.replace("\n", " "), flush=True)

    out_path = Path("/tmp/ktr3_dspark_vision_autobypass_results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
