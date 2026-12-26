#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# KISNnoichigeki V8 — Zero-Install Node-2 NVMe-oF over 200G RoCE Helper
# Turns a second DGX Spark (or Linux host with spare RAM/NVMe + ConnectX-7 RoCE)
# into a ~20 GB/s remote NVMe block device for Node-1's ASCH engine WITHOUT
# installing llama.cpp or syncing distributed GPU graphs on Node-2.
#
# Usage:
#   # On Node-2 (Storage / Spare RAM Host, e.g. 2nd Spark):
#   sudo bash setup_roce_nvmeof_pool.sh target --ip 10.10.10.2 --backing /dev/nvme0n1p2
#   # Or backed by 112 GiB RAM block device (brd) for ~22 GB/s remote DRAM experts:
#   sudo bash setup_roce_nvmeof_pool.sh target-ram --ip 10.10.10.2 --ram-gb 112
#
#   # On Node-1 (Inference DGX Spark):
#   sudo bash setup_roce_nvmeof_pool.sh connect --ip 10.10.10.2 --mount /mnt/roce_experts
set -euo pipefail

NQN="${NVMEOF_NQN:-nqn.2026-12.io.kisn:v8-mxfp4-experts}"
PORT_NUM="${NVMEOF_PORT:-4420}"

cmd="${1:-help}"
shift || true

IP=""
BACKING=""
RAM_GB="112"
MOUNT_DIR="/mnt/roce_experts"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ip) IP="$2"; shift 2 ;;
    --backing) BACKING="$2"; shift 2 ;;
    --ram-gb) RAM_GB="$2"; shift 2 ;;
    --mount) MOUNT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

case "${cmd}" in
  target|target-ram)
    [[ -n "${IP}" ]] || { echo "Error: --ip <roce-ip> is required" >&2; exit 1; }
    modprobe nvmet nvmet-rdma
    if [[ "${cmd}" == "target-ram" ]]; then
      modprobe brd rd_nr=1 rd_size=$((RAM_GB * 1024 * 1024))
      BACKING="/dev/ram0"
      echo "[ROCE-TARGET] Created ${RAM_GB} GiB RAM block device at ${BACKING}"
    else
      [[ -n "${BACKING}" ]] || { echo "Error: --backing <block-dev> is required" >&2; exit 1; }
    fi
    SUBSYS="/sys/kernel/config/nvmet/subsystems/${NQN}"
    mkdir -p "${SUBSYS}/namespaces/1"
    echo 1 > "${SUBSYS}/attr_allow_any_host"
    echo -n "${BACKING}" > "${SUBSYS}/namespaces/1/device_path"
    echo 1 > "${SUBSYS}/namespaces/1/enable"
    PORT="/sys/kernel/config/nvmet/ports/1"
    mkdir -p "${PORT}"
    echo "${IP}" > "${PORT}/addr_traddr"
    echo "rdma" > "${PORT}/addr_trtype"
    echo "${PORT_NUM}" > "${PORT}/addr_trsvcid"
    echo "ipv4" > "${PORT}/addr_adrfam"
    ln -sf "${SUBSYS}" "${PORT}/subsystems/${NQN}"
    echo "[ROCE-TARGET] Exporting ${BACKING} over RoCE RDMA at ${IP}:${PORT_NUM} (${NQN})"
    ;;
  connect)
    [[ -n "${IP}" ]] || { echo "Error: --ip <target-roce-ip> is required" >&2; exit 1; }
    modprobe nvme-rdma
    nvme connect -t rdma -n "${NQN}" -a "${IP}" -s "${PORT_NUM}" --nr-io-queues=8 --queue-size=128
    echo "[ROCE-CLIENT] Connected to ${IP}:${PORT_NUM} (${NQN}). Check 'nvme list' and mount at ${MOUNT_DIR}."
    echo "[ROCE-CLIENT] Then run KISNnoichigeki V8 with EXACT_PACK=${MOUNT_DIR}/ds41_1214_exact_pack"
    echo "[ROCE-CLIENT] ASCH v1.1 Self-Profiler will auto-detect ~18-23 GiB/s -> zr_k=3..4, wrap_pf_k=12, miss_batch=8!"
    ;;
  *)
    echo "Usage: $0 {target|target-ram|connect} --ip <roce-ip> [--backing /dev/...] [--ram-gb 112] [--mount /mnt/roce_experts]"
    ;;
esac
