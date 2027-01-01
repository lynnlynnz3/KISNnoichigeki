#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command installer for DeepSeek-V4.1-Flash (552B) Synapse-Direct V8.1
# 100% Unmodified Official 4-bit MXFP4 Lossless on 1x NVIDIA DGX Spark (ARM64 sm_121a)
set -euo pipefail

INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/ds41-mxfp4-lossless}"
RELEASE_TAG="${RELEASE_TAG:-ds41-mxfp4-lossless-gb10-v8.1}"
TARBALL_NAME="ds41-mxfp4-lossless-gb10-v8.1-synapse-direct-arm64.tar.gz"
RELEASE_URL="https://github.com/lynnlynnz3/KISNnoichigeki/releases/download/${RELEASE_TAG}/${TARBALL_NAME}"
RELEASE_TARBALL="${RELEASE_TARBALL:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== DS41-552B Pure MXFP4 Synapse-Direct V8.1 Installer (1x DGX Spark ARM64 sm_121a) ==="
ARCH="$(uname -m)"
if [[ "${ARCH}" != "aarch64" ]]; then
  echo "WARNING: Expected aarch64 (DGX Spark GB10), found ${ARCH}. Prebuilt binaries require ARM64 CUDA 13.0 sm_121a."
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Install NVIDIA CUDA 13.0+ driver first."
  exit 1
fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

mkdir -p "${INSTALL_PREFIX}"/{bin,lib,scripts,models,asch/synapse_direct_v81}

if [[ -z "${RELEASE_TARBALL}" ]]; then
  RELEASE_TARBALL="/tmp/${TARBALL_NAME}"
  echo "Downloading V8.1 ARM64 release tarball from GitHub Releases..."
  echo "  ${RELEASE_URL}"
  curl -fL --retry 3 -o "${RELEASE_TARBALL}" "${RELEASE_URL}"
fi

if [[ ! -f "${RELEASE_TARBALL}" ]]; then
  echo "ERROR: Release tarball not found: ${RELEASE_TARBALL}"
  exit 1
fi

echo "Extracting ${RELEASE_TARBALL} -> ${INSTALL_PREFIX} ..."
tar -xzf "${RELEASE_TARBALL}" -C "${INSTALL_PREFIX}"

cp -f "${SCRIPT_DIR}"/*.sh "${SCRIPT_DIR}"/*.py "${INSTALL_PREFIX}/scripts/" 2>/dev/null || true
chmod +x "${INSTALL_PREFIX}/scripts/"*.sh "${INSTALL_PREFIX}/scripts/"*.py "${INSTALL_PREFIX}/bin/"* 2>/dev/null || true

if [[ ! -f "${INSTALL_PREFIX}/models/ds41_1214_meta_h64_stub/ds41_h64vq_L00.bin" ]]; then
  python3 "${INSTALL_PREFIX}/scripts/gen_h64_meta_stub.py" \
    --out-dir "${INSTALL_PREFIX}/models/ds41_1214_meta_h64_stub"
fi

echo ""
echo "=== Synapse-Direct V8.1 Install Complete (${INSTALL_PREFIX}) ==="
echo "Included:"
echo "  - Prebuilt ARM64 sm_121a V8.1 Pure MXFP4 engine (libggml-cuda.so.0.24.0, standalone local NVMe)"
echo "  - Pinned DS41 libllama.so.0.4.1 (MD5 8ce3bf22bdc9fa6ce6ac7c8829e90945, DSpark 80-91% accept)"
echo "  - Direct-Coupled Residual Router (models/ds41_synapse_direct_routers.bin) + Hot Manifest"
echo "  - DS41-552B shape-metadata stub (models/ds41_1214_meta_h64_stub, 532 KiB, auto-selected by launchers)"
echo "  - Precompiled Gen4 (4.6 GiB/s) & Gen5 (10.0 GiB/s) 'ASCH' schedules"
echo ""
echo "Next steps:"
echo "  1. Prepare official DeepSeek-V4.1-Flash-1214 MXFP4 GGUF shards (from Hugging Face:"
echo "     https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 ) and generate the 271 GiB"
echo "     unmodified 4-bit MXFP4 exact pack (hot-00.bin..hot-39.bin) on local NVMe:"
echo "       ${INSTALL_PREFIX}/scripts/build_ds41_exact_pack.sh \\"
echo "         /path/to/ds41_mxfp4_gguf_dir /path/to/ds41_1214_exact_pack 16"
echo "  2. Compact official DSpark experts to Q2_K (~4.8 GiB, ~43 s):"
echo "       python3 ${INSTALL_PREFIX}/scripts/quantize_dspark_q2k.py \\"
echo "         --quantize-bin ${INSTALL_PREFIX}/bin/llama-quantize \\"
echo "         --src /path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \\"
echo "         --dst ${INSTALL_PREFIX}/models/dspark-1214-exps-q2k.gguf"
echo "  3. Launch OpenAI-compatible server (H64_STUB defaults to ${INSTALL_PREFIX}/models/ds41_1214_meta_h64_stub):"
echo "     - Local Gen4 NVMe (GB10 Measured: 10.12 COLD / 9.91 WARM / 25.97 tok/s same-ctx, Swap=0 B):"
echo "         INSTALL_ROOT=${INSTALL_PREFIX} \\"
echo "         MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-00001-of-00044.gguf \\"
echo "         EXACT_PACK=/path/to/ds41_1214_exact_pack \\"
echo "           ${INSTALL_PREFIX}/scripts/run_single_v81_synapse_direct_gen4.sh"
echo "     - Local Gen5 NVMe (~10 GiB/s sustained, uses automaton_schedule_gen5_10g.asch):"
echo "         INSTALL_ROOT=${INSTALL_PREFIX} \\"
echo "         MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-00001-of-00044.gguf \\"
echo "         EXACT_PACK=/path/to/ds41_1214_exact_pack \\"
echo "           ${INSTALL_PREFIX}/scripts/run_single_v81_synapse_direct_gen5.sh"
