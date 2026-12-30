#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-18445}"
echo "=== /health ==="
curl -sf "http://127.0.0.1:${PORT}/health"; echo ""
echo "=== /v1/models ==="
curl -sf "http://127.0.0.1:${PORT}/v1/models"; echo ""
echo "=== Chat smoke test ==="
curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"DS41-552B-TIEQ-v3\",\"messages\":[{\"role\":\"user\",\"content\":\"DGX Spark 1台で552Bモデルが動いています。一言どうぞ。\"}],\"max_tokens\":80,\"temperature\":0.0}"
echo ""
echo "=== Memory / Swap check ==="
free -h
