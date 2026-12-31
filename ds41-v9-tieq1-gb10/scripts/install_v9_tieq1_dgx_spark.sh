#!/usr/bin/env bash
# ==============================================================================
# KISNnoichigeki V9 (Pure TIEQ1 + TXDR-TIEQ1 + PM6_Sim) Turnkey Installer
# Target: 1x NVIDIA DGX Spark (GB10, ARM64 sm_121a)
# Installs prebuilt MIT binaries + scripts from GitHub Release v9.0-tieq1-pm6.
# No model weights are downloaded or redistributed.
# ==============================================================================
set -euo pipefail

REPO="${REPO:-lynnlynnz3/KISNnoichigeki}"
TAG="${TAG:-v9.0-tieq1-pm6}"
TARBALL="ds41-v9-tieq1-gb10-arm64.tar.gz"
URL="https://github.com/${REPO}/releases/download/${TAG}/${TARBALL}"
INSTALL_DIR="${INSTALL_DIR:-/opt/ds41-v9-tieq1}"

echo "[install] Downloading ${TARBALL} (${TAG}) -> ${INSTALL_DIR}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

curl -fL --progress-bar "${URL}" -o "${TMP_DIR}/${TARBALL}"
if curl -fsL "${URL}.sha256" -o "${TMP_DIR}/${TARBALL}.sha256"; then
  (cd "${TMP_DIR}" && sha256sum -c "${TARBALL}.sha256")
fi

tar -xzf "${TMP_DIR}/${TARBALL}" -C "${TMP_DIR}"
mkdir -p "${INSTALL_DIR}"
cp -a "${TMP_DIR}/ds41-v9-tieq1-gb10-arm64/." "${INSTALL_DIR}/"
# Provide build/ symlink so bundled launch scripts resolve build/sd_server cleanly
ln -sfn "${INSTALL_DIR}/bin" "${INSTALL_DIR}/build"

echo ""
echo "[install] Installed KISNnoichigeki V9 Pure TIEQ1 to ${INSTALL_DIR}"
ls -lh "${INSTALL_DIR}/bin"
echo ""
echo "Quick launch (standalone local SSD, Swap=0 B):"
echo "  GGUF_DIR=/path/to/ds41_gguf \\"
echo "  TIEQ1_DIR=/path/to/ds41_tieq1_153b_pack \\"
echo "  TXDR_DIR=/path/to/ds41_txdr_tieq1_pack \\"
echo "  DSPARK_GGUF=/path/to/dspark-1214-exps-q2k.gguf \\"
echo "  ${INSTALL_DIR}/scripts/run_ds41_v9_tieq1_local.sh"
