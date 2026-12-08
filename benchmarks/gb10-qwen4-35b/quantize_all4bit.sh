#!/usr/bin/env bash
# KISNnoichigeki — Bandwidth-Matched ALL-4BIT (MXFP4 MoE + Q4_K Dense/SSM/Output + Q4_0 PLE) Quantizer
#
# 責務:
#   - Qwen4-35B-A3B-F16.gguf と mtp-Qwen4-35B-A3B-F16.gguf を、
#     NVFP4 (4.50 bpw) と同帯域クラスの 4-bit 構成（約 4.4 bpw）へ量子化する:
#       * MoE experts (*_exps.weight): MXFP4 (4.25 bpw)
#       * Dense / Attention / Gated DeltaNet / Hyper-Connection / Output / Embed: Q4_K (4.50 bpw)
#       * CPU PLE 3-gram table (per_layer_token_embd.weight): Q4_0 (メモリ・読込量を半減)
#
# 使い方:
#   QUANT_BIN=/path/to/llama-quantize \
#   MAIN_F16=/path/to/Qwen4-35B-A3B-F16.gguf \
#   MTP_F16=/path/to/mtp-Qwen4-35B-A3B-F16.gguf \
#   OUT_DIR=/path/to/out \
#     bash quantize_all4bit.sh
set -euo pipefail

QUANT_BIN="${QUANT_BIN:-./gb10-qwen4-work/build-sm121a/bin/llama-quantize}"
MAIN_F16="${MAIN_F16:?Set MAIN_F16=/path/to/Qwen4-35B-A3B-F16.gguf}"
MTP_F16="${MTP_F16:?Set MTP_F16=/path/to/mtp-Qwen4-35B-A3B-F16.gguf}"
OUT_DIR="${OUT_DIR:-$(dirname "${MAIN_F16}")}"
THREADS="${THREADS:-$(nproc)}"

export LD_LIBRARY_PATH="$(dirname "${QUANT_BIN}"):${LD_LIBRARY_PATH:-}"
mkdir -p "${OUT_DIR}"

MAIN_OUT="${OUT_DIR}/Qwen4-35B-A3B-ALL4BIT.gguf"
MTP_OUT="${OUT_DIR}/mtp-Qwen4-35B-A3B-ALL4BIT.gguf"

echo "[1/2] Quantizing MTP draft -> ${MTP_OUT} (MXFP4 MoE + Q4_K Dense/Output)"
"${QUANT_BIN}" \
  --tensor-type '.*_exps\.weight=mxfp4' \
  --tensor-type 'output\.weight=q4_k' \
  --tensor-type 'token_embd\.weight=q4_k' \
  "${MTP_F16}" "${MTP_OUT}" Q4_K_S "${THREADS}"

echo "[2/2] Quantizing Main 35B model -> ${MAIN_OUT} (MXFP4 MoE + Q4_K Dense/SSM/HC/Output + Q4_0 PLE)"
"${QUANT_BIN}" \
  --tensor-type '.*_exps\.weight=mxfp4' \
  --tensor-type 'per_layer_token_embd\.weight=q4_0' \
  --tensor-type 'output\.weight=q4_k' \
  --tensor-type 'token_embd\.weight=q4_k' \
  "${MAIN_F16}" "${MAIN_OUT}" Q4_K_S "${THREADS}"

echo "[DONE] Quantized GGUFs:"
ls -lh "${MAIN_OUT}" "${MTP_OUT}"
