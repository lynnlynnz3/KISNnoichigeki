#!/usr/bin/env python3
"""Fetch ALL 198 official GPQA-Diamond questions + ALL 30 official AIME-2024 problems.

Sources (official Hugging Face datasets-server API):
  - fingertap/GPQA-Diamond (split=test, 198 rows in pages of 100)
  - HuggingFaceH4/aime_2024 (split=train, 30 rows)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

HTTP_TIMEOUT_SECONDS = 60


def fetch_rows(dataset: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
    )
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read().decode("utf-8"))["rows"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch Full GPQA-Diamond (198) + AIME-2024 (30).")
    ap.add_argument("--out", default="full_gpqa198_aime30.json")
    args = ap.parse_args()

    items: list[dict[str, Any]] = []
    gpqa_rows = fetch_rows("fingertap/GPQA-Diamond", "test", 0, 100) + fetch_rows(
        "fingertap/GPQA-Diamond", "test", 100, 100
    )
    for idx, r in enumerate(gpqa_rows, 1):
        row = r["row"]
        items.append({
            "id": f"GPQA_{idx:03d}",
            "suite": "GPQA-Diamond",
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip().upper(),
            "max_tokens": 1024,
        })

    aime_rows = fetch_rows("HuggingFaceH4/aime_2024", "train", 0, 100)
    for idx, r in enumerate(aime_rows, 1):
        row = r["row"]
        items.append({
            "id": f"AIME24_{idx:02d}",
            "suite": "AIME-2024",
            "question": str(row["problem"]).strip(),
            "answer": str(int(row["answer"])),
            "max_tokens": 1024,
        })

    out_path = Path(args.out)
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(gpqa_rows)} GPQA-Diamond + {len(aime_rows)} AIME-2024 = {len(items)} problems -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
