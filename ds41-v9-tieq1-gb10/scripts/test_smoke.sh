#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-18445}"
curl -sf "http://127.0.0.1:${PORT}/health"
echo ""
curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"ds41-tieq1","messages":[{"role":"user","content":"Compute 47 * 89 + 202. Give the final integer clearly."}],"max_tokens":128,"temperature":0.0}'
echo ""
free -h | grep -E "Mem:|Swap:"
