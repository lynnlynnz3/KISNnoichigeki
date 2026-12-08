#!/usr/bin/env bash
# KISNnoichigeki — Multi-V100 Data-Parallel Replica Launcher (3x 2V100-16GB or 4x 1V100-32GB)
#
# 責務:
#   - Qwen4-35B-A3B-MXFP4_MOE.gguf + mtp-Qwen4-35B-A3B-Q8_0.gguf を複数の独立レプリカとして起動し、
#     Least-Inflight ロードバランサ（kisn_dp_load_balancer.py）の背後に束ねる。
#   - mmap（既定）により CPU 常駐の PLE 3-gram テーブル（~20.7 GiB）を全レプリカ間で Linux ページキャッシュ共有し、
#     ホスト RAM を節約する。
#   - -ctxcp 0 -cram 0 --no-cache-idle-slots -bs により、Gated DeltaNet ハイブリッド層の
#     チェックポイント D2H スラッシング（R852b で 4.39x の速度差要因と判明）を抑止する。
#
# 使い方（例: 16 GB V100 x 6 枚 = 3 レプリカ）:
#   MODEL=/path/to/Qwen4-35B-A3B-MXFP4_MOE.gguf \
#   MTP_MODEL=/path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
#   BIN_DIR=/path/to/build-sm70/bin \
#   REPLICA_GPU_GROUPS="0,1;2,3;5,7" \
#   LB_PORT=18325 \
#     bash serve_v100_3replica_dp.sh
#
# 使い方（例: 32 GB V100 x 4 枚 = 4 レプリカ・PCIe ホップ 0 回）:
#   REPLICA_GPU_GROUPS="0;1;2;3" bash serve_v100_3replica_dp.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LB_SCRIPT="${LB_SCRIPT:-${REPO_ROOT}/patches/multimodel/kisn_dp_load_balancer.py}"

BIN_DIR="${BIN_DIR:-./v100-qwen4-work/build-sm70/bin}"
MODEL="${MODEL:?Set MODEL=/path/to/Qwen4-35B-A3B-MXFP4_MOE.gguf}"
MTP_MODEL="${MTP_MODEL:-}"
REPLICA_GPU_GROUPS="${REPLICA_GPU_GROUPS:-0,1;2,3;5,7}"
LB_PORT="${LB_PORT:-18325}"
BASE_REPLICA_PORT="${BASE_REPLICA_PORT:-18326}"
SLOTS_PER_REPLICA="${SLOTS_PER_REPLICA:-8}"
CTX_PER_REPLICA="${CTX_PER_REPLICA:-32768}"
THREADS_PER_REPLICA="${THREADS_PER_REPLICA:-6}"
MTP_N_MAX="${MTP_N_MAX:-3}"
LOG_DIR="${LOG_DIR:-./v100-dp-logs}"

export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "${LOG_DIR}"

IFS=';' read -ra GROUPS <<< "${REPLICA_GPU_GROUPS}"
URLS=()

for i in "${!GROUPS[@]}"; do
  gpus="${GROUPS[$i]}"
  rport=$((BASE_REPLICA_PORT + i))
  URLS+=("http://127.0.0.1:${rport}")
  ARGS=(
    -m "${MODEL}"
    -ngl 99 -sm layer -fa on -lzm off
    -ctxcp 0 -cram 0 --no-cache-idle-slots -bs
    -t "${THREADS_PER_REPLICA}"
    -np "${SLOTS_PER_REPLICA}"
    -c "${CTX_PER_REPLICA}"
    -b 2048 -ub 512
    --jinja --temp 0 --no-webui
    --host 127.0.0.1 --port "${rport}"
  )
  if [ -n "${MTP_MODEL}" ]; then
    ARGS+=(--spec-type draft-mtp --spec-draft-model "${MTP_MODEL}" --spec-draft-n-max "${MTP_N_MAX}")
  fi
  echo "[REPLICA $((i + 1))] GPUs=${gpus} -> 127.0.0.1:${rport} (log: ${LOG_DIR}/replica$((i + 1)).log)"
  CUDA_VISIBLE_DEVICES="${gpus}" setsid "${BIN_DIR}/llama-server" "${ARGS[@]}" \
    > "${LOG_DIR}/replica$((i + 1)).log" 2>&1 < /dev/null &
done

echo "[LOAD BALANCER] 0.0.0.0:${LB_PORT} -> ${URLS[*]}"
setsid python3 "${LB_SCRIPT}" "${LB_PORT}" "${URLS[@]}" \
  > "${LOG_DIR}/dp_lb.log" 2>&1 < /dev/null &

echo "[DONE] Cluster launched. Check status via: curl -s http://127.0.0.1:${LB_PORT}/kisn/dp_status"
