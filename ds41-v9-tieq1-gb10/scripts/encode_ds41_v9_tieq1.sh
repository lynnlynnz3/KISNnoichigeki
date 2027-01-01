#!/usr/bin/env bash
# ==============================================================================
# KISNnoichigeki V9 — End-to-End Pure TIEQ1 + TXDR-TIEQ1 Encoder Script
# ==============================================================================
# Converts DeepSeek-V4.1-Flash-1214 (552B MoE) MXFP4 GGUF shards into:
#   1. Exact 8 KiB MXFP4 Pack   (hot-{00..39}.bin, ~271 GiB, optional staging)
#   2. 40-Layer Calibration     (calib40.bin, 4-domain balanced 512 tokens)
#   3. SynapseDirect-TIEQ1 Pack (hot-{00..39}.bin + tieq1x3_m.bin, 97.03 GiB, 1.531 bpw)
#   4. TXDR-TIEQ1 Lossless Pack (hot-{00..39}.bin, 183.05 GiB, 0 / 543.6B weight errors)
#
# All stages are resumable (existing complete outputs are skipped automatically)
# and write atomically via *.tmp -> rename.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -d "${ROOT_DIR}/bin" && -x "${ROOT_DIR}/bin/convert_mxfp4_to_tieq1x3" ]]; then
  BIN_DIR="${BIN_DIR:-${ROOT_DIR}/bin}"
else
  BIN_DIR="${BIN_DIR:-${ROOT_DIR}/build}"
fi

GGUF_DIR="${GGUF_DIR:-}"
MXFP4_DIR="${MXFP4_DIR:-}"
CALIB_FILE="${CALIB_FILE:-}"
TIEQ1_DIR="${TIEQ1_DIR:-}"
TXDR_DIR="${TXDR_DIR:-}"

START_LAYER=0
END_LAYER=40
USE_LDLQ=1
USE_EB64=1
USE_ORIG_V1=0
SKIP_MXFP4=0
SKIP_CALIB=0
SKIP_TIEQ1=0
SKIP_TXDR=0
VERIFY_TXDR=1
CACHE_GB="88.0"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Required paths (via flags or env vars):
  --gguf-dir DIR       DS41 MXFP4 GGUF directory (required unless --skip-mxfp4 --skip-calib)
  --mxfp4-dir DIR      Staging directory for exact 8 KiB MXFP4 hot-{00..39}.bin (~271 GiB)
  --calib FILE         Path for 40-layer calibration file (default: <tieq1-dir>/ds41_tieq1_calib40.bin)
  --tieq1-dir DIR      Output directory for SynapseDirect-TIEQ1 pack (97.03 GiB)
  --txdr-dir DIR       Output directory for Bit-Exact TXDR-TIEQ1 residual pack (183.05 GiB)

Optional flags:
  --bin-dir DIR        Directory containing compiled binaries (default: auto bin/ or build/)
  --start-layer N      First layer index inclusive (default: 0)
  --end-layer N        Last layer index exclusive (default: 40)
  --ldlq               Use Block-LDLQ base encoder (DEFAULT)
  --no-ldlq            Use faster non-LDLQ TIEQ1x3 base encoder
  --no-eb64            Skip Stage 3B Rank-64 Gate/Up INT4 Eigen-Bypass (enabled by DEFAULT, +2.40 GiB)
  --orig-tieq-v1       Encode faithful Original TIEQ v1 (Q_L * blockdiag(H_64) + exact DP {4b LM, 2b E_8, 1b Sign}, ZERO Trellis, ZERO LDLQ, 97.25 GiB = 1.534 bpp eff)
  --cache-gb F         RAM cache budget for calibration collection (default: 88.0)
  --no-verify          Skip inline GPU 0-error verification in Stage 4 (not recommended)
  --skip-mxfp4         Skip Stage 1 (reuse existing --mxfp4-dir)
  --skip-calib         Skip Stage 2 (reuse existing --calib)
  --skip-tieq1         Skip Stage 3 (reuse existing --tieq1-dir)
  --skip-txdr          Skip Stage 4 (only build TIEQ1 base pack)
  --dry-run            Print commands without executing
  -h, --help           Show this help

Example (full from-scratch conversion on DGX Spark GB10):
  $(basename "$0") \\
    --gguf-dir  /path/to/ds41_1214_gguf \\
    --mxfp4-dir /path/to/ds41_mxfp4_exact_pack \\
    --tieq1-dir /path/to/ds41_tieq1_153b_pack \\
    --txdr-dir  /path/to/ds41_txdr_tieq1_pack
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
    --gguf-dir)    need_arg "$1" "$#"; GGUF_DIR="$2"; shift 2 ;;
    --mxfp4-dir)   need_arg "$1" "$#"; MXFP4_DIR="$2"; shift 2 ;;
    --calib)       need_arg "$1" "$#"; CALIB_FILE="$2"; shift 2 ;;
    --tieq1-dir)   need_arg "$1" "$#"; TIEQ1_DIR="$2"; shift 2 ;;
    --txdr-dir)    need_arg "$1" "$#"; TXDR_DIR="$2"; shift 2 ;;
    --bin-dir)     need_arg "$1" "$#"; BIN_DIR="$2"; shift 2 ;;
    --start-layer) need_arg "$1" "$#"; START_LAYER="$2"; shift 2 ;;
    --end-layer)   need_arg "$1" "$#"; END_LAYER="$2"; shift 2 ;;
    --cache-gb)    need_arg "$1" "$#"; CACHE_GB="$2"; shift 2 ;;
    --orig-tieq-v1) USE_ORIG_V1=1; USE_EB64=0; SKIP_TXDR=1; shift ;;
    --ldlq)        USE_LDLQ=1; shift ;;
    --no-ldlq)     USE_LDLQ=0; shift ;;
    --no-eb64)     USE_EB64=0; shift ;;
    --no-verify)   VERIFY_TXDR=0; shift ;;
    --skip-mxfp4)  SKIP_MXFP4=1; shift ;;
    --skip-calib)  SKIP_CALIB=1; shift ;;
    --skip-tieq1)  SKIP_TIEQ1=1; shift ;;
    --skip-txdr)   SKIP_TXDR=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${MXFP4_DIR}" || -z "${TIEQ1_DIR}" ]]; then
  echo "[ERROR] --mxfp4-dir and --tieq1-dir are required." >&2
  usage
  exit 1
fi
if [[ "${SKIP_TXDR}" -eq 0 && -z "${TXDR_DIR}" ]]; then
  echo "[ERROR] --txdr-dir is required unless --skip-txdr is set." >&2
  usage
  exit 1
fi
if [[ ( "${SKIP_MXFP4}" -eq 0 || "${SKIP_CALIB}" -eq 0 ) && -z "${GGUF_DIR}" ]]; then
  echo "[ERROR] --gguf-dir is required for Stage 1 / Stage 2." >&2
  usage
  exit 1
fi
if [[ -z "${CALIB_FILE}" ]]; then
  CALIB_FILE="${TIEQ1_DIR}/ds41_tieq1_calib40.bin"
fi

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

require_bin() {
  local b="${BIN_DIR}/$1"
  if [[ ! -x "${b}" ]]; then
    echo "[ERROR] Missing executable: ${b} (run 'make all' first)" >&2
    exit 1
  fi
}

echo "=============================================================================="
echo "KISNnoichigeki V9 Pure TIEQ1 + TXDR-TIEQ1 Encoder"
echo "  BIN_DIR    : ${BIN_DIR}"
echo "  GGUF_DIR   : ${GGUF_DIR:-<skipped>}"
echo "  MXFP4_DIR  : ${MXFP4_DIR}"
echo "  CALIB_FILE : ${CALIB_FILE}"
MODE_LABEL="TIEQ1x3"
if [[ "${USE_ORIG_V1}" -eq 1 ]]; then
  MODE_LABEL="Original-TIEQ-v1 (Q_L * H_64 + E8/LM/1b, ZERO Trellis)"
elif [[ "${USE_LDLQ}" -eq 1 && "${USE_EB64}" -eq 1 ]]; then
  MODE_LABEL="V9-Default (Block-LDLQ + Rank-64 Eigen-Bypass EB64 + TXDR-TIEQ1)"
elif [[ "${USE_LDLQ}" -eq 1 ]]; then
  MODE_LABEL="TIEQ1x3-LDLQ"
fi
echo "  TIEQ1_DIR  : ${TIEQ1_DIR} (mode=${MODE_LABEL})"
echo "  TXDR_DIR   : ${TXDR_DIR:-<skipped>} (verify=${VERIFY_TXDR})"
echo "  LAYERS     : [${START_LAYER} .. ${END_LAYER})"
echo "=============================================================================="

run_cmd mkdir -p "${MXFP4_DIR}" "${TIEQ1_DIR}"
if [[ "${SKIP_TXDR}" -eq 0 ]]; then
  run_cmd mkdir -p "${TXDR_DIR}"
fi

# ------------------------------------------------------------------------------
# Stage 1: GGUF -> Exact 8 KiB MXFP4 Pack (zero re-quantization on gate/up)
# ------------------------------------------------------------------------------
if [[ "${SKIP_MXFP4}" -eq 0 ]]; then
  require_bin gguf_to_ds41_exact_pack
  echo "[Stage 1/4] Unpacking MXFP4 GGUF shards -> ${MXFP4_DIR}"
  run_cmd "${BIN_DIR}/gguf_to_ds41_exact_pack" "${GGUF_DIR}" "${MXFP4_DIR}" "${START_LAYER}" "${END_LAYER}"
else
  echo "[Stage 1/4] Skipped (--skip-mxfp4)"
fi

# ------------------------------------------------------------------------------
# Stage 2: Collect 40-Layer Activation Calibration (4 balanced domains)
# ------------------------------------------------------------------------------
if [[ "${SKIP_CALIB}" -eq 0 ]]; then
  if [[ -s "${CALIB_FILE}" ]]; then
    echo "[Stage 2/4] Reusing existing calibration file: ${CALIB_FILE}"
  else
    require_bin bench_collect_tieq1_calib
    echo "[Stage 2/4] Collecting 40-layer calibration -> ${CALIB_FILE}"
    run_cmd "${BIN_DIR}/bench_collect_tieq1_calib" \
      --gguf-dir "${GGUF_DIR}" \
      --pack-dir "${MXFP4_DIR}" \
      --cache-gb "${CACHE_GB}" \
      --out "${CALIB_FILE}.tmp"
    run_cmd mv -f "${CALIB_FILE}.tmp" "${CALIB_FILE}"
  fi
else
  echo "[Stage 2/4] Skipped (--skip-calib)"
fi

# ------------------------------------------------------------------------------
# Stage 3: MXFP4 -> Original TIEQ v1 (1.534 bpp) OR SynapseDirect-TIEQ1x3 (1.531 bpw)
# ------------------------------------------------------------------------------
if [[ "${SKIP_TIEQ1}" -eq 0 ]]; then
  if [[ "${USE_ORIG_V1}" -eq 1 ]]; then
    require_bin convert_mxfp4_to_tieq_v1_e8
    echo "[Stage 3/4] Encoding Original TIEQ v1 (Q_L * H_64 + E_8/LM/1b) -> ${TIEQ1_DIR}"
    for (( il = START_LAYER; il < END_LAYER; ++il )); do
      LSTR=$(printf "%02d" "${il}")
      IN_MX="${MXFP4_DIR}/hot-${LSTR}.bin"
      OUT_T1="${TIEQ1_DIR}/hot-${LSTR}.bin"
      OUT_M="${TIEQ1_DIR}/meta-${LSTR}.bin"
      if [[ -s "${OUT_T1}" && -s "${OUT_M}" ]]; then
        echo "  [L${LSTR}] Already encoded, skipping."
        continue
      fi
      run_cmd "${BIN_DIR}/convert_mxfp4_to_tieq_v1_e8" \
        --layer "${il}" \
        --mx-bin "${IN_MX}" \
        --calib-bin "${CALIB_FILE}" \
        --out-dir "${TIEQ1_DIR}"
    done
    if [[ "${START_LAYER}" -eq 0 && "${END_LAYER}" -eq 40 ]]; then
      echo "  [Stage 3/4] Finalizing ${TIEQ1_DIR}/tieq_v1_meta.bin and ${TIEQ1_DIR}/ql_int8.bin"
      run_cmd "${BIN_DIR}/convert_mxfp4_to_tieq_v1_e8" \
        --finalize-meta \
        --out-dir "${TIEQ1_DIR}"
    fi
  else
  CONV_BIN="convert_mxfp4_to_tieq1x3"
  if [[ "${USE_LDLQ}" -eq 1 ]]; then
    CONV_BIN="convert_tieq1x3_ldlq"
  fi
  require_bin "${CONV_BIN}"
  echo "[Stage 3/4] Encoding TIEQ1 1.531 bpw (${CONV_BIN}) -> ${TIEQ1_DIR}"
  for (( il = START_LAYER; il < END_LAYER; ++il )); do
    LSTR=$(printf "%02d" "${il}")
    IN_MX="${MXFP4_DIR}/hot-${LSTR}.bin"
    OUT_T1="${TIEQ1_DIR}/hot-${LSTR}.bin"
    OUT_M="${TIEQ1_DIR}/m-${LSTR}.bin"
    if [[ -s "${OUT_T1}" && -s "${OUT_M}" ]]; then
      echo "  [L${LSTR}] Already encoded, skipping."
      continue
    fi
    run_cmd "${BIN_DIR}/${CONV_BIN}" "${il}" "${CALIB_FILE}" "${IN_MX}" "${OUT_T1}.tmp" "${OUT_M}.tmp"
    run_cmd mv -f "${OUT_T1}.tmp" "${OUT_T1}"
    run_cmd mv -f "${OUT_M}.tmp" "${OUT_M}"
  done

  # Merge/update per-layer m-{START..END-1}.bin (384 B each) into tieq1x3_m.bin (15,360 B)
  # 部分レイヤ実行 (--start-layer / --end-layer) でも Stage 4 がすぐ実行できるよう該当スライスを書き込む。
  echo "  [Stage 3/4] Updating ${TIEQ1_DIR}/tieq1x3_m.bin for layers [${START_LAYER}..${END_LAYER})"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ ! -f "${TIEQ1_DIR}/tieq1x3_m.bin" || "$(wc -c < "${TIEQ1_DIR}/tieq1x3_m.bin")" -ne 15360 ]]; then
      dd if=/dev/zero of="${TIEQ1_DIR}/tieq1x3_m.bin.tmp" bs=384 count=40 status=none
    else
      cp "${TIEQ1_DIR}/tieq1x3_m.bin" "${TIEQ1_DIR}/tieq1x3_m.bin.tmp"
    fi
    for (( il = START_LAYER; il < END_LAYER; ++il )); do
      LSTR=$(printf "%02d" "${il}")
      M_BYTES=$(wc -c < "${TIEQ1_DIR}/m-${LSTR}.bin")
      if [[ "${M_BYTES}" -ne 384 ]]; then
        echo "[ERROR] Expected 384 bytes in m-${LSTR}.bin, got ${M_BYTES}" >&2
        rm -f "${TIEQ1_DIR}/tieq1x3_m.bin.tmp"
        exit 1
      fi
      dd if="${TIEQ1_DIR}/m-${LSTR}.bin" of="${TIEQ1_DIR}/tieq1x3_m.bin.tmp" bs=384 seek="${il}" conv=notrunc status=none
    done
    mv -f "${TIEQ1_DIR}/tieq1x3_m.bin.tmp" "${TIEQ1_DIR}/tieq1x3_m.bin"
    BYTES=$(wc -c < "${TIEQ1_DIR}/tieq1x3_m.bin")
    if [[ "${BYTES}" -ne 15360 ]]; then
      echo "[ERROR] Expected 15360 bytes in tieq1x3_m.bin, got ${BYTES}" >&2
      exit 1
    fi
  fi
  fi
else
  echo "[Stage 3/4] Skipped (--skip-tieq1)"
fi

# ------------------------------------------------------------------------------
# Stage 3B (Default for V9): Rank-64 Gate/Up INT4 Eigen-Residual Bypass (+2.40 GiB)
#   Outputs eb64_u.bin + eb64-{00..39}.bin directly inside TIEQ1_DIR so sd_server
#   auto-enables EB64 and auto-deducts 2.40 GiB from --cache-gb (Swap = 0 B!).
# ------------------------------------------------------------------------------
if [[ "${USE_ORIG_V1}" -eq 0 && "${USE_EB64}" -eq 1 ]]; then
  require_bin convert_eb64_bypass
  echo "[Stage 3B/4] Encoding Rank-64 Gate/Up INT4 Eigen-Bypass (EB64, +2.40 GiB) -> ${TIEQ1_DIR}"
  for (( il = START_LAYER; il < END_LAYER; ++il )); do
    LSTR=$(printf "%02d" "${il}")
    OUT_EB="${TIEQ1_DIR}/eb64-${LSTR}.bin"
    OUT_U="${TIEQ1_DIR}/eb64_u-${LSTR}.bin"
    if [[ -s "${OUT_EB}" && -s "${OUT_U}" ]]; then
      echo "  [EB64 L${LSTR}] Already encoded, skipping."
      continue
    fi
    run_cmd "${BIN_DIR}/convert_eb64_bypass" \
      --layer "${il}" \
      --mxfp4-dir "${MXFP4_DIR}" \
      --tieq1-dir "${TIEQ1_DIR}" \
      --calib "${CALIB_FILE}" \
      --out-dir "${TIEQ1_DIR}"
  done
  if [[ "${START_LAYER}" -eq 0 && "${END_LAYER}" -eq 40 ]]; then
    run_cmd "${BIN_DIR}/convert_eb64_bypass" --finalize-u --out-dir "${TIEQ1_DIR}"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: MXFP4 - TIEQ1 -> Bit-Exact Lossless TXDR-TIEQ1 Residual (183.05 GiB)
# ------------------------------------------------------------------------------
if [[ "${SKIP_TXDR}" -eq 0 ]]; then
  require_bin convert_txdr_tieq1
  echo "[Stage 4/4] Encoding Bit-Exact TXDR-TIEQ1 (inline 0-error verify=${VERIFY_TXDR}) -> ${TXDR_DIR}"
  for (( il = START_LAYER; il < END_LAYER; ++il )); do
    LSTR=$(printf "%02d" "${il}")
    OUT_TX="${TXDR_DIR}/hot-${LSTR}.bin"
    if [[ -s "${OUT_TX}" ]]; then
      echo "  [L${LSTR}] Already encoded, skipping."
      continue
    fi
    run_cmd "${BIN_DIR}/convert_txdr_tieq1" \
      --layer "${il}" \
      --max-exps 384 \
      --mxfp4-dir "${MXFP4_DIR}" \
      --tieq1-dir "${TIEQ1_DIR}" \
      --calib "${CALIB_FILE}" \
      --verify "${VERIFY_TXDR}" \
      --out "${OUT_TX}.tmp"
    run_cmd mv -f "${OUT_TX}.tmp" "${OUT_TX}"
  done
else
  echo "[Stage 4/4] Skipped (--skip-txdr)"
fi

echo "=============================================================================="
echo "[ALL DONE] Pure TIEQ1 + TXDR-TIEQ1 packs are ready!"
echo "  TIEQ1 Base (RAM 97.03 GiB) : ${TIEQ1_DIR}"
echo "  TXDR Residual (SSD 183 GiB): ${TXDR_DIR:-<skipped>}"
echo "  You may now remove staging ${MXFP4_DIR} to reclaim 271 GiB SSD."
echo "=============================================================================="
