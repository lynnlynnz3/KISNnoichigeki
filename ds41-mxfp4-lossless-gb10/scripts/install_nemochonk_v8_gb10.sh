#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# =============================================================================
# KISNnoichigeki V8 — Turnkey Installer for NemoChonk-Flash (422B-A24B) &
# NemoChonk-Nano (95B-A7B) on NVIDIA DGX Spark (GB10) / CUDA Workstations
# =============================================================================
# What this installer does (zero model weights redistributed):
#   1. Clones latest upstream ggml-org/llama.cpp (native Mistral 5 / NemoChonk
#      Gated DeltaProduct + DSA Sparse-MQA + 3-Stream Wide Residual + MTP-3).
#   2. Patches in KISN V8 100% Lossless MXFP4 Latent-MoE CUDA engine
#      (kisn_v8_nemochonk_moe.cu: Blackwell sm_121a cvt.rn.f16x2.e2m1x2,
#      exact relu(16*tanh(x/16))^2, UMA ExactPool Swap=0 B, local O_DIRECT
#      + optional Zero-Sudo 100G/200G RoCEv2).
#   3. Builds llama-server, llama-quantize, llama-cli (+ RoCEv2 server if
#      libibverbs is installed).
#   4. Optionally converts an official HF NemoChonk-Flash-422B checkpoint into:
#        - NemoChonk-Flash-422B-spine-q8_0.gguf (~22 GiB, Spine-only)
#        - NemoChonk-Flash-422B-mtp-q8_0.gguf   (~3.5 GiB, built-in MTP-3)
#        - nemochonk_v8_pack_gguf_bid/hot-XX.bin (200.81 GiB unmodified MXFP4)
#   5. Generates ready-to-run OpenWebUI-compatible launchers:
#        - <INSTALL_DIR>/start_nemochonk_flash_v8.sh (:18447)
#        - <INSTALL_DIR>/start_nemochonk_nano_v8.sh  (:18448)
#
# Usage:
#   # Build engine only (fast, ~5 min):
#   ./install_nemochonk_v8_gb10.sh --install-dir /opt/kisn-v8-nemochonk
#
#   # Build engine + convert local HF NemoChonk-Flash-422B checkpoint:
#   ./install_nemochonk_v8_gb10.sh \
#     --install-dir /opt/kisn-v8-nemochonk \
#     --hf-dir /mnt/nvme0/nemochonk-flash-422b \
#     --out-dir /mnt/nvme0/nemochonk_v8_ready
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
V8_SRC_DIR="${V8_SRC_DIR:-$(cd "${SCRIPT_DIR}/../src" && pwd)}"
INSTALL_DIR="/opt/kisn-v8-nemochonk"
HF_DIR=""
OUT_DIR=""
CUDA_ARCH="${CUDA_ARCH:-121a-real}"
CUDA_COMPILER="${CUDA_COMPILER:-}"
JOBS="${JOBS:-4}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-dir) INSTALL_DIR="$2"; shift 2 ;;
    --hf-dir)      HF_DIR="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --cuda-arch)   CUDA_ARCH="$2"; shift 2 ;;
    --nvcc)        CUDA_COMPILER="$2"; shift 2 ;;
    --jobs|-j)     JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,35p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${CUDA_COMPILER}" ]]; then
  if [[ -x /usr/local/cuda-13.0/bin/nvcc ]]; then
    CUDA_COMPILER="/usr/local/cuda-13.0/bin/nvcc"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    CUDA_COMPILER="/usr/local/cuda/bin/nvcc"
  else
    CUDA_COMPILER="$(command -v nvcc)"
  fi
fi

echo "=== [KISN-V8-NEMOCHONK] Installing to ${INSTALL_DIR} (arch=${CUDA_ARCH}, nvcc=${CUDA_COMPILER}, jobs=${JOBS}) ==="
mkdir -p "${INSTALL_DIR}"
LLAMA_DIR="${INSTALL_DIR}/llama.cpp"

if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
else
  git -C "${LLAMA_DIR}" checkout -- .
fi

python3 "${V8_SRC_DIR}/patch_llama_nemochonk_v8.py" "${LLAMA_DIR}" "${V8_SRC_DIR}"

cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="${CUDA_COMPILER}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "${LLAMA_DIR}/build" --target llama-server llama-quantize llama-cli -j "${JOBS}"

if [[ -f "${V8_SRC_DIR}/kisn_v8_roce_pack_server.cpp" ]] && ldconfig -p 2>/dev/null | grep -q libibverbs; then
  g++ -O3 -std=c++17 "${V8_SRC_DIR}/kisn_v8_roce_pack_server.cpp" -libverbs -lpthread \
    -o "${LLAMA_DIR}/build/bin/kisn_v8_roce_pack_server"
  echo "[KISN-V8] Built Zero-Sudo RoCEv2 + Tier-2 RAM Cache server: ${LLAMA_DIR}/build/bin/kisn_v8_roce_pack_server"
fi

# Optional conversion of official HF NemoChonk-Flash-422B checkpoint
if [[ -n "${HF_DIR}" ]]; then
  OUT_DIR="${OUT_DIR:-${INSTALL_DIR}/nemochonk_flash_v8}"
  mkdir -p "${OUT_DIR}/gguf" "${OUT_DIR}/pack_gguf_bid"
  echo "=== [KISN-V8] Converting NemoChonk-Flash-422B Spine-only + MTP GGUF -> ${OUT_DIR}/gguf ==="
  PYTHONPATH="${LLAMA_DIR}/gguf-py" KISN_SPINE_ONLY=1 python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" \
    "${HF_DIR}" --no-mtp --outtype bf16 --outfile "${OUT_DIR}/gguf/NemoChonk-Flash-422B-spine-bf16.gguf"
  "${LLAMA_DIR}/build/bin/llama-quantize" \
    "${OUT_DIR}/gguf/NemoChonk-Flash-422B-spine-bf16.gguf" \
    "${OUT_DIR}/gguf/NemoChonk-Flash-422B-spine-q8_0.gguf" Q8_0
  rm -f "${OUT_DIR}/gguf/NemoChonk-Flash-422B-spine-bf16.gguf"

  PYTHONPATH="${LLAMA_DIR}/gguf-py" python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" \
    "${HF_DIR}" --mtp --outtype bf16 --outfile "${OUT_DIR}/gguf/NemoChonk-Flash-422B-mtp-bf16.gguf"
  "${LLAMA_DIR}/build/bin/llama-quantize" \
    "${OUT_DIR}/gguf/NemoChonk-Flash-422B-mtp-bf16.gguf" \
    "${OUT_DIR}/gguf/NemoChonk-Flash-422B-mtp-q8_0.gguf" Q8_0
  rm -f "${OUT_DIR}/gguf/NemoChonk-Flash-422B-mtp-bf16.gguf"

  echo "=== [KISN-V8] Packing 36 bit-exact MXFP4 MoE layers indexed by GGUF bid -> ${OUT_DIR}/pack_gguf_bid ==="
  python3 "${V8_SRC_DIR}/build_nemochonk_mxfp4_pack_v8.py" \
    --src-dir "${HF_DIR}" --out-dir "${OUT_DIR}/pack_gguf_bid" --gguf-bid
fi

# Generate turnkey OpenWebUI-compatible launchers
cat > "${INSTALL_DIR}/start_nemochonk_flash_v8.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
BIN_DIR="${LLAMA_DIR}/build/bin"
export LD_LIBRARY_PATH="\${BIN_DIR}:\${LD_LIBRARY_PATH:-}"
export KISN_V8_NEMOCHONK=1
export KISN_V8_EXACT_CACHE_GB="\${KISN_V8_EXACT_CACHE_GB:-86.0}"
# Set EITHER KISN_V8_NEMOCHONK_PACK=/path/to/pack_gguf_bid (local NVMe)
# OR KISN_V8_ROCE_HOST=192.168.100.11 (Zero-Sudo 100G/200G RoCEv2, 0 B local SSD!)
SPINE_GGUF="\${SPINE_GGUF:?Set SPINE_GGUF to NemoChonk-Flash-422B-spine-q8_0.gguf}"
MTP_ARGS=()
if [[ -n "\${MTP_GGUF:-}" && -f "\${MTP_GGUF}" ]]; then
  MTP_ARGS+=(--spec-type mtp -md "\${MTP_GGUF}" -ngld 99 --spec-draft-n-max 3)
fi
exec "\${BIN_DIR}/llama-server" \\
  -m "\${SPINE_GGUF}" -ngl 99 -lm mmap -fit off -fa on --special \\
  -c "\${CTX_SIZE:-16384}" -b 512 -ub 512 -t 4 -tb 8 --parallel 1 \\
  --jinja --metrics --no-webui --no-warmup \\
  --alias "NemoChonk-Flash-422B-V8-MXFP4" \\
  --host "\${HOST:-0.0.0.0}" --port "\${PORT:-18447}" \\
  "\${MTP_ARGS[@]}"
EOF
chmod +x "${INSTALL_DIR}/start_nemochonk_flash_v8.sh"

cat > "${INSTALL_DIR}/start_nemochonk_nano_v8.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
BIN_DIR="${LLAMA_DIR}/build/bin"
export LD_LIBRARY_PATH="\${BIN_DIR}:\${LD_LIBRARY_PATH:-}"
NANO_GGUF="\${NANO_GGUF:?Set NANO_GGUF to NemoChonk-Nano-95B-A7B-Preview MXFP4 GGUF}"
exec "\${BIN_DIR}/llama-server" \\
  -m "\${NANO_GGUF}" -ngl 99 -lm mmap -fit off -fa on --special \\
  -c "\${CTX_SIZE:-32768}" -b 2048 -ub 2048 -t 4 -tb 8 --parallel 1 \\
  --jinja --metrics --no-webui --no-warmup \\
  --alias "NemoChonk-Nano-95B-MXFP4" \\
  --host "\${HOST:-0.0.0.0}" --port "\${PORT:-18448}"
EOF
chmod +x "${INSTALL_DIR}/start_nemochonk_nano_v8.sh"

echo "=== [KISN-V8-NEMOCHONK] INSTALL COMPLETE ==="
echo "  Flash-422B launcher: ${INSTALL_DIR}/start_nemochonk_flash_v8.sh"
echo "  Nano-95B   launcher: ${INSTALL_DIR}/start_nemochonk_nano_v8.sh"
