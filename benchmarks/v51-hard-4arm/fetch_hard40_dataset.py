#!/usr/bin/env python3
"""Fetch official GPQA-Diamond (first 20) + AIME-2024 (first 20) into hard40_dataset.json.

Sources (official Hugging Face datasets-server API):
  - fingertap/GPQA-Diamond (config=default, split=test, offset=0, length=20)
  - HuggingFaceH4/aime_2024 (config=default, split=train, offset=0, length=20)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

GPQA_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=fingertap/GPQA-Diamond&config=default&split=test&offset=0&length=20"
)
AIME_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=HuggingFaceH4/aime_2024&config=default&split=train&offset=0&length=20"
)
HTTP_TIMEOUT_SECONDS = 60


def fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Download Hard-40 (GPQA-Diamond 20 + AIME-2024 20).")
    ap.add_argument("--out", default="hard40_dataset.json")
    args = ap.parse_args()

    items: list[dict[str, Any]] = []
    gpqa = fetch_json(GPQA_API_URL)["rows"]
    for idx, r in enumerate(gpqa, 1):
        row = r["row"]
        items.append({
            "id": f"GPQA_{idx:02d}",
            "suite": "GPQA-Diamond",
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip().upper(),
            "max_tokens": 256,
        })

    aime = fetch_json(AIME_API_URL)["rows"]
    for idx, r in enumerate(aime, 1):
        row = r["row"]
        items.append({
            "id": f"AIME24_{idx:02d}",
            "suite": "AIME-2024",
            "question": str(row["problem"]).strip(),
            "answer": str(int(row["answer"])),
            "max_tokens": 384,
        })

    out_path = Path(args.out)
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} official hard benchmark problems -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
