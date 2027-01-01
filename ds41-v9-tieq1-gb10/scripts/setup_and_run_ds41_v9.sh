#!/usr/bin/env bash
# ==============================================================================
# SPDX-License-Identifier: MIT
# KISNnoichigeki V9 (ds41-tieq) — All-in-One Setup, Build, Convert & Run Script
# ==============================================================================
# Orchestrates the entire DeepSeek-V4.1-Flash-1214 (552B MoE) pipeline in one
# resumable, zero-hardcode command:
#   Stage 1: Preflight check (CUDA / GPU / disk) + Build all 13 binaries
#   Stage 2: Download official deepseek-ai/DeepSeek-V4.1-Flash-1214 safetensors
#   Stage 3: Convert safetensors -> MXFP4-experts + Q2_K Engram GGUF (+ DSpark)
#   Stage 4: Encode GGUF -> Pure TIEQ1 (97.03 GiB) + EB64 (2.40 GiB) + TXDR (183 GiB)
#   Stage 5: Safe handover of any running sd_server on PORT + Launch (+ smoke test)
#
# Every stage auto-skips when its verified outputs already exist.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---- Configurable paths (all optional via CLI flags or env vars; zero hardcode) ----
WORK_DIR="${WORK_DIR:-}"
HF_DIR="${HF_DIR:-}"
GGUF_DIR="${GGUF_DIR:-}"
MXFP4_DIR="${MXFP4_DIR:-}"
TIEQ1_DIR="${TIEQ1_DIR:-}"
EB64_DIR="${EB64_DIR:-}"
TXDR_DIR="${TXDR_DIR:-}"
DSPARK_GGUF="${DSPARK_GGUF:-}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"

# ---- Build & runtime knobs ----
SM_ARCH="${SM_ARCH:-sm_121a}"
PORT="${PORT:-18445}"
CACHE_GB="${CACHE_GB:-}"
TXDR_SECONDARY="${TXDR_SECONDARY:-}"
PM_ANGLE="${PM_ANGLE:-0.45}"
PM_SUB_FF="${PM_SUB_FF:-1152}"
KL_LAYER="${KL_LAYER:-30}"
LOG_FILE="${LOG_FILE:-}"

USE_PREBUILT=0
FORCE_REBUILD=0
NO_TXDR=0
NO_DSPARK=0
ORIG_TIEQ_V1=0
REPLACE_EXISTING=0
DAEMON_MODE=0
BUILD_ONLY=0
NO_START=0
DRY_RUN=0
EXTRA_SERVER_ARGS=()

usage() {
  cat <<'EOF'
Usage: setup_and_run_ds41_v9.sh [options] [-- extra sd_server args...]

Two main ways to use this script:

  1) Existing model packs already on disk (Preflight -> Build -> Launch):
     ./scripts/setup_and_run_ds41_v9.sh \
       --gguf-dir  /path/to/ds41_gguf \
       --tieq1-dir /path/to/ds41_tieq1_153b_pack \
       --txdr-dir  /path/to/ds41_txdr_tieq1_pack \
       --dspark    /path/to/dspark-1214-exps-q2k.gguf \
       --replace

  2) Full from-scratch pipeline (Download -> GGUF -> TIEQ1+EB64+TXDR -> Launch):
     ./scripts/setup_and_run_ds41_v9.sh \
       --work-dir      /path/to/ds41_workspace \
       --llama-cpp-dir /path/to/llama.cpp

Path options:
  --work-dir DIR         Base directory to derive default subdirs (hf/, gguf/, mxfp4/, tieq1/, txdr/, dspark/)
  --hf-dir DIR           Directory for official deepseek-ai/DeepSeek-V4.1-Flash-1214 safetensors
  --gguf-dir DIR         Directory for MXFP4-experts + Q2_K Engram GGUF shards
  --mxfp4-dir DIR        Temporary Stage-1 8 KiB MXFP4 staging dir (~271 GiB)
  --tieq1-dir DIR        Output/existing Pure TIEQ1 pack dir (97.03 GiB; auto-loads eb64_u.bin if present)
  --eb64-dir DIR         Optional separate Rank-64 Eigen-Bypass EB64 pack dir (2.40 GiB; sets SD_EIGEN_BYPASS_DIR)
  --txdr-dir DIR         Output/existing Bit-Exact TXDR-TIEQ1 residual pack dir (183.05 GiB)
  --dspark FILE          Path to DSpark Q2_K GGUF (optional; omit or pass --no-dspark to skip)
  --llama-cpp-dir DIR    Path to llama.cpp checkout (needed only if GGUF conversion runs)

Mode options:
  --sm-arch ARCH         CUDA arch for make (default: sm_121a; e.g. sm_86, sm_89, sm_90, sm_120)
  --prebuilt             Install prebuilt ARM64 sm_121a binaries instead of compiling from source
  --rebuild              Force clean rebuild even if build/sd_server already exists
  --orig-tieq-v1         Encode/use faithful Original TIEQ v1 (97.25 GiB, implies --no-txdr)
  --no-txdr              Skip TXDR residual encoding/loading (base RAM-resident only)
  --no-dspark            Skip DSpark drafter export/loading (--no-dspark)
  --dual tcp://IP:PORT   Enable Dual-Path TXDR (Local NVMe + 100GbE sendfile peer)
  --port PORT            HTTP server port (default: 18445)
  --cache-gb GB          Override --cache-gb (default: 91.5 with TXDR, 96.5 without TXDR)
  --replace              Gracefully stop an existing sd_server on --port before launching
  --daemon               Launch sd_server in background, wait for /health, and run test_smoke.sh
  --log-file FILE        Log file path when using --daemon (default: /tmp/ds41_v9_<port>.log)
  --build-only           Run preflight + build only, then exit
  --no-start             Run through asset preparation/encoding only, without starting sd_server
  --dry-run              Print the exact stage plan (SKIP/RUN) and commands without executing
  -h, --help             Show this help
EOF
}

need_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "[ERROR] Option '$1' requires a value." >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir)      need_arg "$1" "$#"; WORK_DIR="$2"; shift 2 ;;
    --hf-dir)        need_arg "$1" "$#"; HF_DIR="$2"; shift 2 ;;
    --gguf-dir)      need_arg "$1" "$#"; GGUF_DIR="$2"; shift 2 ;;
    --mxfp4-dir)     need_arg "$1" "$#"; MXFP4_DIR="$2"; shift 2 ;;
    --tieq1-dir)     need_arg "$1" "$#"; TIEQ1_DIR="$2"; shift 2 ;;
    --eb64-dir)      need_arg "$1" "$#"; EB64_DIR="$2"; shift 2 ;;
    --txdr-dir)      need_arg "$1" "$#"; TXDR_DIR="$2"; shift 2 ;;
    --dspark)        need_arg "$1" "$#"; DSPARK_GGUF="$2"; shift 2 ;;
    --llama-cpp-dir) need_arg "$1" "$#"; LLAMA_CPP_DIR="$2"; shift 2 ;;
    --sm-arch)       need_arg "$1" "$#"; SM_ARCH="$2"; shift 2 ;;
    --prebuilt)      USE_PREBUILT=1; shift ;;
    --rebuild)       FORCE_REBUILD=1; shift ;;
    --orig-tieq-v1)  ORIG_TIEQ_V1=1; NO_TXDR=1; shift ;;
    --no-txdr)       NO_TXDR=1; shift ;;
    --no-dspark)     NO_DSPARK=1; DSPARK_GGUF=""; shift ;;
    --dual)          need_arg "$1" "$#"; TXDR_SECONDARY="$2"; shift 2 ;;
    --port)          need_arg "$1" "$#"; PORT="$2"; shift 2 ;;
    --cache-gb)      need_arg "$1" "$#"; CACHE_GB="$2"; shift 2 ;;
    --replace|--replace-existing) REPLACE_EXISTING=1; shift ;;
    --daemon)        DAEMON_MODE=1; shift ;;
    --log-file)      need_arg "$1" "$#"; LOG_FILE="$2"; shift 2 ;;
    --build-only)    BUILD_ONLY=1; shift ;;
    --no-start)      NO_START=1; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    --)              shift; EXTRA_SERVER_ARGS+=("$@"); break ;;
    *)               echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Derive default subpaths from --work-dir when provided
if [[ -n "${WORK_DIR}" ]]; then
  HF_DIR="${HF_DIR:-${WORK_DIR}/hf-ds41-1214}"
  GGUF_DIR="${GGUF_DIR:-${WORK_DIR}/ds41_1214_gguf}"
  MXFP4_DIR="${MXFP4_DIR:-${WORK_DIR}/staging_mxfp4_exact_pack}"
  TIEQ1_DIR="${TIEQ1_DIR:-${WORK_DIR}/ds41_tieq1_153b_pack}"
  if [[ "${NO_TXDR}" -eq 0 ]]; then
    TXDR_DIR="${TXDR_DIR:-${WORK_DIR}/ds41_txdr_tieq1_pack}"
  fi
  if [[ "${NO_DSPARK}" -eq 0 && -z "${DSPARK_GGUF}" ]]; then
    DSPARK_GGUF="${WORK_DIR}/dspark/dspark-1214-exps-q2k.gguf"
  fi
fi

if [[ -z "${LOG_FILE}" ]]; then
  LOG_FILE="/tmp/ds41_v9_${PORT}.log"
fi

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

dir_has_gguf() {
  local d="$1"
  [[ -n "${d}" && -d "${d}" ]] && compgen -G "${d}/*.gguf" >/dev/null
}

tieq1_pack_ready() {
  local d="$1"
  [[ -n "${d}" && -s "${d}/hot-00.bin" && -s "${d}/hot-39.bin" ]] || return 1
  if [[ "${ORIG_TIEQ_V1}" -eq 1 ]]; then
    [[ -s "${d}/meta-00.bin" && -s "${d}/meta-39.bin" ]]
  else
    [[ -s "${d}/tieq1x3_m.bin" ]]
  fi
}

txdr_pack_ready() {
  local d="$1"
  [[ -n "${d}" && -s "${d}/hot-00.bin" && -s "${d}/hot-39.bin" ]]
}

hf_dir_ready() {
  local d="$1"
  [[ -n "${d}" && -s "${d}/config.json" ]] && compgen -G "${d}/*.safetensors" >/dev/null
}

free_gib_for_path() {
  local p="$1"
  while [[ -n "${p}" && ! -e "${p}" && "${p}" != "/" ]]; do
    p="$(dirname "${p}")"
  done
  [[ -z "${p}" ]] && p="."
  df -BG --output=avail "${p}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo "0"
}

check_disk_min_gib() {
  local p="$1"
  local need="$2"
  local label="$3"
  local avail
  avail="$(free_gib_for_path "${p}")"
  if [[ "${avail}" -lt "${need}" ]]; then
    echo "[ERROR] Insufficient free disk space for ${label}: have ${avail} GiB, need >= ${need} GiB (path: ${p})" >&2
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      exit 1
    fi
  else
    echo "[OK] Free disk for ${label}: ${avail} GiB (need >= ${need} GiB)"
  fi
}

# ---- Determine stage plan ----
BIN_DIR="${ROOT_DIR}/build"
if [[ "${USE_PREBUILT}" -eq 1 && -x "${ROOT_DIR}/bin/sd_server" ]]; then
  BIN_DIR="${ROOT_DIR}/bin"
fi

NEED_BUILD=1
if [[ "${FORCE_REBUILD}" -eq 0 && -x "${BIN_DIR}/sd_server" && -x "${BIN_DIR}/convert_txdr_tieq1" && -x "${BIN_DIR}/convert_eb64_bypass" ]]; then
  if [[ "${ORIG_TIEQ_V1}" -eq 0 || -x "${BIN_DIR}/convert_mxfp4_to_tieq_v1_e8" ]]; then
    NEED_BUILD=0
  fi
fi

NEED_GGUF=0
NEED_HF=0
NEED_ENCODE=0
NEED_DSPARK_EXPORT=0

if [[ "${BUILD_ONLY}" -eq 0 ]]; then
  if [[ -z "${GGUF_DIR}" || -z "${TIEQ1_DIR}" ]]; then
    echo "[ERROR] Specify --work-dir OR both --gguf-dir and --tieq1-dir (or pass --build-only)." >&2
    usage >&2
    exit 2
  fi
  if [[ "${NO_TXDR}" -eq 0 && -z "${TXDR_DIR}" ]]; then
    echo "[ERROR] Specify --txdr-dir (or --work-dir, or --no-txdr)." >&2
    exit 2
  fi

  if ! dir_has_gguf "${GGUF_DIR}"; then
    NEED_GGUF=1
  fi
  if ! tieq1_pack_ready "${TIEQ1_DIR}"; then
    NEED_ENCODE=1
  fi
  if [[ "${NO_TXDR}" -eq 0 ]] && ! txdr_pack_ready "${TXDR_DIR}"; then
    NEED_ENCODE=1
  fi
  if [[ "${NO_DSPARK}" -eq 0 && -n "${DSPARK_GGUF}" && ! -s "${DSPARK_GGUF}" ]]; then
    if [[ "${NEED_GGUF}" -eq 1 || -n "${HF_DIR}" ]]; then
      NEED_DSPARK_EXPORT=1
    else
      echo "[WARN] --dspark file not found (${DSPARK_GGUF}) and no --hf-dir provided -> disabling DSpark."
      DSPARK_GGUF=""
    fi
  fi
  if [[ "${NEED_GGUF}" -eq 1 || "${NEED_DSPARK_EXPORT}" -eq 1 ]]; then
    if ! hf_dir_ready "${HF_DIR}"; then
      NEED_HF=1
    fi
  fi
fi

echo "=============================================================================="
echo "KISNnoichigeki V9 (ds41-tieq) — All-in-One Setup & Run Plan"
echo "  ROOT_DIR       : ${ROOT_DIR}"
echo "  SM_ARCH        : ${SM_ARCH} (prebuilt=${USE_PREBUILT}, rebuild=${FORCE_REBUILD})"
echo "  Stage 1 Build  : $( [[ ${NEED_BUILD} -eq 1 ]] && echo RUN || echo SKIP\ \(already\ built\) )"
if [[ "${BUILD_ONLY}" -eq 1 ]]; then
  echo "  Mode           : --build-only"
else
  echo "  Stage 2 HF DL  : $( [[ ${NEED_HF} -eq 1 ]] && echo RUN\ \(${HF_DIR}\) || echo SKIP )"
  echo "  Stage 3 GGUF   : $( [[ ${NEED_GGUF} -eq 1 ]] && echo RUN\ \(${GGUF_DIR}\) || echo SKIP\ \(existing\ GGUF\) )"
  echo "  Stage 3b DSpark: $( [[ ${NEED_DSPARK_EXPORT} -eq 1 ]] && echo RUN\ \(${DSPARK_GGUF}\) || echo SKIP )"
  echo "  Stage 4 Encode : $( [[ ${NEED_ENCODE} -eq 1 ]] && echo RUN\ \(${TIEQ1_DIR}\) || echo SKIP\ \(existing\ packs\) )"
  echo "  Stage 5 Launch : $( [[ ${NO_START} -eq 1 ]] && echo SKIP\ \(--no-start\) || echo RUN\ \(port=${PORT},\ daemon=${DAEMON_MODE},\ replace=${REPLACE_EXISTING}\) )"
  echo "  GGUF_DIR       : ${GGUF_DIR}"
  echo "  TIEQ1_DIR      : ${TIEQ1_DIR}"
  echo "  EB64_DIR       : ${EB64_DIR:-<auto-detect in TIEQ1_DIR>}"
  echo "  TXDR_DIR       : ${TXDR_DIR:-<disabled>}"
  echo "  DSPARK_GGUF    : ${DSPARK_GGUF:-<disabled>}"
  echo "  TXDR_SECONDARY : ${TXDR_SECONDARY:-<standalone local SSD>}"
fi
echo "=============================================================================="

# ==============================================================================
# Preflight Check: Toolchain & GPU
# ==============================================================================
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/[GPU] /'
else
  echo "[WARN] nvidia-smi not found in PATH."
fi

if [[ "${NEED_BUILD}" -eq 1 && "${USE_PREBUILT}" -eq 0 ]]; then
  NVCC_BIN=""
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
    export PATH="/usr/local/cuda/bin:${PATH}"
  elif command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
  fi
  if [[ -z "${NVCC_BIN}" ]]; then
    echo "[ERROR] nvcc not found. Install CUDA Toolkit (12.8/13.0) or pass --prebuilt on DGX Spark ARM64." >&2
    exit 1
  fi
  for tool in g++ make; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
      echo "[ERROR] Required build tool missing: ${tool}" >&2
      exit 1
    fi
  done
  echo "[OK] Build toolchain: ${NVCC_BIN} ($("${NVCC_BIN}" --version | grep -oE 'release [0-9.]+' || true))"
fi

# ==============================================================================
# Stage 1: Build (or Prebuilt Install)
# ==============================================================================
if [[ "${NEED_BUILD}" -eq 1 ]]; then
  if [[ "${USE_PREBUILT}" -eq 1 ]]; then
    echo "[Stage 1/5] Installing prebuilt ARM64 sm_121a binaries (SHA256 verified)..."
    run_cmd "${SCRIPT_DIR}/install_v9_tieq1_dgx_spark.sh"
    BIN_DIR="${ROOT_DIR}/bin"
  else
    echo "[Stage 1/5] Building all 13 binaries from source (SM_ARCH=${SM_ARCH})..."
    JOBS="$(nproc 2>/dev/null || echo 8)"
    if [[ "${FORCE_REBUILD}" -eq 1 ]]; then
      run_cmd make -C "${ROOT_DIR}" clean
    fi
    run_cmd make -C "${ROOT_DIR}" -j"${JOBS}" SM_ARCH="${SM_ARCH}" all
    BIN_DIR="${ROOT_DIR}/build"
  fi
else
  echo "[Stage 1/5] Binaries already present in ${BIN_DIR} (pass --rebuild to force)."
fi

if [[ "${BUILD_ONLY}" -eq 1 ]]; then
  echo "[DONE] --build-only complete."
  exit 0
fi

# ==============================================================================
# Stage 2: Download Official safetensors (only if needed)
# ==============================================================================
if [[ "${NEED_HF}" -eq 1 ]]; then
  if [[ -z "${HF_DIR}" ]]; then
    echo "[ERROR] --hf-dir (or --work-dir) is required to download official safetensors." >&2
    exit 1
  fi
  check_disk_min_gib "${HF_DIR}" 540 "Stage 2 HF safetensors download"
  HF_CLI=""
  if command -v hf >/dev/null 2>&1; then
    HF_CLI="hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CLI="huggingface-cli"
  else
    echo "[ERROR] Neither 'hf' nor 'huggingface-cli' found. Install huggingface_hub first." >&2
    exit 1
  fi
  echo "[Stage 2/5] Downloading deepseek-ai/DeepSeek-V4.1-Flash-1214 -> ${HF_DIR}"
  run_cmd mkdir -p "${HF_DIR}"
  run_cmd "${HF_CLI}" download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir "${HF_DIR}"
else
  echo "[Stage 2/5] Skipped (GGUF/HF assets already available)."
fi

# ==============================================================================
# Stage 3: safetensors -> MXFP4-Experts + Q2_K Engram GGUF (+ optional DSpark)
# ==============================================================================
if [[ "${NEED_GGUF}" -eq 1 || "${NEED_DSPARK_EXPORT}" -eq 1 ]]; then
  if [[ -z "${LLAMA_CPP_DIR}" ]]; then
    echo "[ERROR] --llama-cpp-dir is required for Stage 3 safetensors -> GGUF conversion." >&2
    exit 1
  fi
  CONVERT_PY="${LLAMA_CPP_DIR}/convert_hf_to_gguf.py"
  QUANT_BIN="${LLAMA_CPP_DIR}/build/bin/llama-quantize"
  if [[ ! -f "${CONVERT_PY}" || ! -x "${QUANT_BIN}" ]]; then
    echo "[ERROR] Expected ${CONVERT_PY} and built ${QUANT_BIN} under --llama-cpp-dir." >&2
    if [[ "${DRY_RUN}" -eq 0 ]]; then exit 1; fi
  fi

  if [[ "${NEED_GGUF}" -eq 1 ]]; then
    check_disk_min_gib "${GGUF_DIR}" 520 "Stage 3 MXFP4 GGUF conversion"
    RAW_GGUF_DIR="${GGUF_DIR}_raw_tmp"
    RAW_GGUF="${RAW_GGUF_DIR}/ds41-1214-mxfp4-raw.gguf"
    OUT_GGUF="${GGUF_DIR}/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0.gguf"
    echo "[Stage 3/5] Converting official safetensors -> MXFP4-experts + Q2_K Engram GGUF..."
    run_cmd mkdir -p "${RAW_GGUF_DIR}" "${GGUF_DIR}"
    # Note: DeepseekV41ForCausalLM automatically skips mtp.* (DSpark) and vision_tower by default; do NOT pass --no-nextn.
    run_cmd python3 "${CONVERT_PY}" "${HF_DIR}" --outtype q8_0 --outfile "${RAW_GGUF}"
    run_cmd "${QUANT_BIN}" --allow-requantize \
      --tensor-type '(per_layer_token_embd|engram_embd)\.weight=q2_K' \
      --tensor-type 'ffn_gate_inp\.weight=bf16' \
      --tensor-type 'attn_compressor_(kv|gate)\.weight=bf16' \
      --tensor-type 'indexer\.(attn_k|proj)\.weight=bf16' \
      --tensor-type 'hc_(attn|ffn)_fn\.weight=f32' \
      "${RAW_GGUF}" "${OUT_GGUF}.tmp" MXFP4_MOE
    run_cmd mv -f "${OUT_GGUF}.tmp" "${OUT_GGUF}"
    run_cmd rm -rf "${RAW_GGUF_DIR}"
  fi

  if [[ "${NEED_DSPARK_EXPORT}" -eq 1 ]]; then
    DSPARK_DIR="$(dirname "${DSPARK_GGUF}")"
    DSPARK_RAW="${DSPARK_DIR}/dspark-1214-q8_0.raw.gguf"
    echo "[Stage 3b/5] Exporting & quantizing official DSpark drafter -> ${DSPARK_GGUF}"
    run_cmd mkdir -p "${DSPARK_DIR}"
    run_cmd python3 "${CONVERT_PY}" "${HF_DIR}" --dspark --outtype q8_0 --outfile "${DSPARK_RAW}"
    run_cmd "${QUANT_BIN}" --allow-requantize \
      --tensor-type 'blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=q2_K' \
      --tensor-type 'markov_w[12]\.weight=bf16' \
      "${DSPARK_RAW}" "${DSPARK_GGUF}.tmp" Q8_0
    run_cmd mv -f "${DSPARK_GGUF}.tmp" "${DSPARK_GGUF}"
    run_cmd rm -f "${DSPARK_RAW}"
  fi
else
  echo "[Stage 3/5] Skipped (existing GGUF verified in ${GGUF_DIR})."
fi

# ==============================================================================
# Stage 4: GGUF -> Pure TIEQ1 + EB64 + TXDR-TIEQ1
# ==============================================================================
if [[ "${NEED_ENCODE}" -eq 1 ]]; then
  if [[ -z "${MXFP4_DIR}" ]]; then
    MXFP4_DIR="${TIEQ1_DIR}_staging_mxfp4"
  fi
  NEED_GIB=390
  if [[ "${NO_TXDR}" -eq 0 ]]; then
    NEED_GIB=570
  fi
  check_disk_min_gib "${TIEQ1_DIR}" "${NEED_GIB}" "Stage 4 TIEQ1+EB64+TXDR encoding"
  ENC_ARGS=(
    --bin-dir   "${BIN_DIR}"
    --gguf-dir  "${GGUF_DIR}"
    --mxfp4-dir "${MXFP4_DIR}"
    --tieq1-dir "${TIEQ1_DIR}"
  )
  if [[ "${ORIG_TIEQ_V1}" -eq 1 ]]; then
    ENC_ARGS+=(--orig-tieq-v1)
  elif [[ "${NO_TXDR}" -eq 1 ]]; then
    ENC_ARGS+=(--skip-txdr)
  else
    ENC_ARGS+=(--txdr-dir "${TXDR_DIR}")
  fi
  echo "[Stage 4/5] Running encode_ds41_v9_tieq1.sh..."
  run_cmd "${SCRIPT_DIR}/encode_ds41_v9_tieq1.sh" "${ENC_ARGS[@]}"
else
  echo "[Stage 4/5] Skipped (existing TIEQ1/EB64/TXDR packs verified)."
fi

if [[ "${NO_START}" -eq 1 ]]; then
  echo "[DONE] --no-start specified; all build & model preparation stages complete."
  exit 0
fi

# ==============================================================================
# Stage 5: Safe Existing-Server Handover + Launch (+ optional Smoke Test)
# ==============================================================================
find_port_pids() {
  local p="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp "sport = :${p}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true
  elif command -v lsof >/dev/null 2>&1; then
    lsof -tiTCP:"${p}" -sTCP:LISTEN 2>/dev/null | sort -u || true
  fi
}

EXISTING_PIDS="$(find_port_pids "${PORT}")"
if [[ -n "${EXISTING_PIDS}" ]]; then
  EXISTING_PIDS_ONE_LINE="$(echo "${EXISTING_PIDS}" | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  echo "[Stage 5/5] Port ${PORT} is currently in use by PID(s): ${EXISTING_PIDS_ONE_LINE}"
  for pid in ${EXISTING_PIDS}; do
    COMM="$(ps -p "${pid}" -o comm= 2>/dev/null | tr -d ' ' || true)"
    echo "  - PID ${pid}: ${COMM}"
    if [[ "${REPLACE_EXISTING}" -eq 0 ]]; then
      echo "[ERROR] Refusing to stop existing server without --replace (or choose another --port)." >&2
      if [[ "${DRY_RUN}" -eq 0 ]]; then exit 1; fi
    elif [[ "${COMM}" != "sd_server" ]]; then
      echo "[ERROR] Port ${PORT} is owned by '${COMM}' (not sd_server); stop it manually or choose another --port." >&2
      if [[ "${DRY_RUN}" -eq 0 ]]; then exit 1; fi
    else
      echo "  -> Sending SIGTERM to existing sd_server (PID ${pid})..."
      run_cmd kill -TERM "${pid}"
    fi
  done
  if [[ "${DRY_RUN}" -eq 0 && "${REPLACE_EXISTING}" -eq 1 ]]; then
    for _ in $(seq 1 30); do
      if [[ -z "$(find_port_pids "${PORT}")" ]]; then break; fi
      sleep 0.5
    done
    if [[ -n "$(find_port_pids "${PORT}")" ]]; then
      echo "[ERROR] Timed out waiting for port ${PORT} to become free." >&2
      exit 1
    fi
    echo "[OK] Previous sd_server stopped cleanly and port ${PORT} is free."
  fi
fi

# Resolve launcher script & cache budget
if [[ -z "${CACHE_GB}" ]]; then
  if [[ "${NO_TXDR}" -eq 0 && -n "${TXDR_DIR}" ]]; then
    CACHE_GB="91.5"
  else
    CACHE_GB="96.5"
  fi
fi

LAUNCHER="${SCRIPT_DIR}/run_ds41_v9_tieq1_local.sh"
if [[ -n "${TXDR_SECONDARY}" && "${NO_TXDR}" -eq 0 ]]; then
  LAUNCHER="${SCRIPT_DIR}/run_ds41_v9_tieq1_dual.sh"
fi

ENV_VARS=(
  "GGUF_DIR=${GGUF_DIR}"
  "TIEQ1_DIR=${TIEQ1_DIR}"
  "TXDR_DIR=$( [[ ${NO_TXDR} -eq 0 ]] && echo "${TXDR_DIR}" || echo "" )"
  "DSPARK_GGUF=${DSPARK_GGUF}"
  "TXDR_SECONDARY=${TXDR_SECONDARY}"
  "PORT=${PORT}"
  "CACHE_GB=${CACHE_GB}"
  "PM_ANGLE=${PM_ANGLE}"
  "PM_SUB_FF=${PM_SUB_FF}"
  "KL_LAYER=${KL_LAYER}"
  "SD_SERVER_BIN=${BIN_DIR}/sd_server"
)
if [[ -n "${EB64_DIR}" ]]; then
  ENV_VARS+=("SD_EIGEN_BYPASS_DIR=${EB64_DIR}")
fi

echo "[Stage 5/5] Launching via $(basename "${LAUNCHER}") on port ${PORT} (CACHE_GB=${CACHE_GB})..."
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "+ env ${ENV_VARS[*]} ${LAUNCHER} ${EXTRA_SERVER_ARGS[*]:-}"
  exit 0
fi

if [[ "${DAEMON_MODE}" -eq 1 ]]; then
  nohup env "${ENV_VARS[@]}" "${LAUNCHER}" ${EXTRA_SERVER_ARGS[@]+"${EXTRA_SERVER_ARGS[@]}"} > "${LOG_FILE}" 2>&1 < /dev/null &
  SRV_PID=$!
  echo "[Stage 5/5] Started sd_server in background (PID=${SRV_PID}, log=${LOG_FILE}). Waiting for /health..."
  READY=0
  for _ in $(seq 1 180); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      echo "[ERROR] sd_server exited early. Last 30 log lines:" >&2
      tail -n 30 "${LOG_FILE}" >&2 || true
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 1
  done
  if [[ "${READY}" -ne 1 ]]; then
    echo "[ERROR] Timed out waiting for http://127.0.0.1:${PORT}/health (log: ${LOG_FILE})." >&2
    exit 1
  fi
  echo "[OK] sd_server is READY on :${PORT} (PID=${SRV_PID}). Running smoke test..."
  "${SCRIPT_DIR}/test_smoke.sh" "${PORT}"
else
  exec env "${ENV_VARS[@]}" "${LAUNCHER}" ${EXTRA_SERVER_ARGS[@]+"${EXTRA_SERVER_ARGS[@]}"}
fi
