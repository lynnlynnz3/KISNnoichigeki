#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command installer for DS41-1214 (552B) 100% Official 4-bit MXFP4 Lossless Engine on 1x NVIDIA DGX Spark (ARM64 sm_121a)
set -euo pipefail

INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/ds41-mxfp4-lossless}"
RELEASE_TARBALL="${RELEASE_TARBALL:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== DS41-1214 Pure Official 4-bit MXFP4 Lossless Installer (1x DGX Spark ARM64 sm_121a) ==="
ARCH="$(uname -m)"
if [[ "${ARCH}" != "aarch64" ]]; then
  echo "WARNING: Expected aarch64 (DGX Spark GB10), found ${ARCH}. Prebuilt binaries require ARM64 CUDA 13.0 sm_121a."
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Install NVIDIA CUDA 13.0+ driver first."
  exit 1
fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

mkdir -p "${INSTALL_PREFIX}/bin" "${INSTALL_PREFIX}/lib" "${INSTALL_PREFIX}/scripts" "${INSTALL_PREFIX}/models"

if [[ -n "${RELEASE_TARBALL}" && -f "${RELEASE_TARBALL}" ]]; then
  echo "Extracting prebuilt ARM64 sm_121a release tarball: ${RELEASE_TARBALL}"
  tar -xzf "${RELEASE_TARBALL}" -C "${INSTALL_PREFIX}"
else
  echo "No RELEASE_TARBALL supplied; installing launch scripts only into ${INSTALL_PREFIX}/scripts."
  echo "Download ds41-mxfp4-lossless-gb10-v1.0-arm64.tar.gz from GitHub Releases and re-run with:"
  echo "  RELEASE_TARBALL=/path/to/ds41-mxfp4-lossless-gb10-v1.0-arm64.tar.gz $0"
fi

cp -f "${SCRIPT_DIR}"/*.sh "${SCRIPT_DIR}"/*.py "${INSTALL_PREFIX}/scripts/" 2>/dev/null || true
chmod +x "${INSTALL_PREFIX}/scripts/"*.sh "${INSTALL_PREFIX}/scripts/"*.py 2>/dev/null || true

echo ""
echo "=== Install Complete (${INSTALL_PREFIX}) ==="
echo "Next steps:"
echo "  1. Place your DS41-1214 MXFP4 exact pack (hot-00.bin..hot-39.bin) on local Gen4 NVMe."
echo "  2. (Recommended for Single-User 9.6-11.3 tok/s) Quantize official DSpark experts to Q2_K (~4.8 GiB):"
echo "       python3 ${INSTALL_PREFIX}/scripts/quantize_dspark_q2k.py \\"
echo "         --quantize-bin ${INSTALL_PREFIX}/bin/llama-quantize \\"
echo "         --src /path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \\"
echo "         --dst ${INSTALL_PREFIX}/models/dspark-1214-exps-q2k.gguf"
echo "  3. Launch OpenAI-compatible server:"
echo "     - Single-User Champion (9.6-11.3 tok/s, Swap=0 B):"
echo "         MODEL_GGUF=/path/to/ds41-00001.gguf EXACT_PACK=/path/to/ds41_1214_exact_pack \\"
echo "         ${INSTALL_PREFIX}/scripts/run_single_q2k_dspark_detgap.sh"
echo "     - Multi-Sequence B=32 Throughput (26.4-29.4 tok/s aggregate, Swap=0 B):"
echo "         MODEL_GGUF=/path/to/ds41-00001.gguf EXACT_PACK=/path/to/ds41_1214_exact_pack \\"
echo "         PARALLEL=32 CACHE_GB=94.0 ${INSTALL_PREFIX}/scripts/run_llama_server_mxfp4.sh"
