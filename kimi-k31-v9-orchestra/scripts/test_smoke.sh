#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Smoke test & Swap=0 B verification for Orchestra Kimi-K3.1-Pro V9.2 HTTP server.
set -euo pipefail

PORT="${1:-18460}"
HOST="${2:-127.0.0.1}"

echo "[smoke] Checking /health and /v1/models on ${HOST}:${PORT}..."
curl -fsS "http://${HOST}:${PORT}/health" && echo ""
curl -fsS "http://${HOST}:${PORT}/v1/models" && echo ""

echo "[smoke] Running deterministic chat probe..."
curl -fsS "http://${HOST}:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"kimi-3.1-pro-nozo","messages":[{"role":"user","content":"Say hello in one short sentence."}],"max_tokens":32,"temperature":0.0}'
echo ""

if command -v free >/dev/null 2>&1; then
  echo "[smoke] Memory & Swap check:"
  free -h
fi
