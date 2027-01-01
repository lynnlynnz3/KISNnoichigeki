#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN Trellis v3 (KTR3) + 汎用 GPU オートマトン `llama-server` ビルドスクリプト
#
# このファイルの責務 (Responsibility):
#   1. `unit-gpu-r822.cu` へ KTR2/KTR3 統一ランタイムフック (`kisn_trellis_rt`) と
#      C リンケージ観測シンボル (`KISN_TRELLIS_DEFINE_C_HOOKS`) を冪等適用する。
#   2. `ggml-cuda.cu` の `GGML_OP_MUL_MAT` (`result_output`) へ GPU ロジット観測フック
#      (`kisn_trellis_observe_gpu_logits_c`) を冪等適用する (AUTOMATON=0 時は即 return)。
#   3. 指定アーキテクチャ (`70;86` / `70` / `121a`) で `llama-server` をビルドし、
#      `libggml-cuda.so` のエクスポートシンボルを検証して未定義リンク事故を防ぐ。
#
# 使い方:
#   ./scripts/build_llama_ktr3.sh --src /path/to/llama-src --build ./build-ktr3 --arch "70;86"
#   ./scripts/build_llama_ktr3.sh --src /path/to/llama-src --build ./build-gb10 --arch 121a
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR=""
BUILD_DIR=""
CUDA_ARCH="70;86"
JOBS="$(nproc 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)   SRC_DIR="$2"; shift 2 ;;
    --build) BUILD_DIR="$2"; shift 2 ;;
    --arch)  CUDA_ARCH="$2"; shift 2 ;;
    -j)      JOBS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${SRC_DIR}" || -z "${BUILD_DIR}" ]]; then
  echo "Usage: $0 --src <llama-src-dir> --build <build-dir> [--arch \"70;86\"|70|121a] [-j N]" >&2
  exit 1
fi

NVCC_BIN="${NVCC_BIN:-}"
if [[ -z "${NVCC_BIN}" ]]; then
  if [[ "${CUDA_ARCH}" == *"121a"* ]]; then
    DRV_CUDA=""
    if command -v nvidia-smi >/dev/null 2>&1; then
      DRV_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    fi
    for cand in \
      ${DRV_CUDA:+"/usr/local/cuda-${DRV_CUDA}/bin/nvcc"} \
      /usr/local/cuda/bin/nvcc \
      "$(command -v nvcc || true)" \
      /usr/local/cuda-13.0/bin/nvcc \
      /usr/local/cuda-13.1/bin/nvcc \
      /usr/local/cuda-13.2/bin/nvcc; do
      if [[ -n "${cand}" && -x "${cand}" ]]; then
        NVCC_BIN="${cand}"
        break
      fi
    done
  else
    NVCC_BIN="$(command -v nvcc || true)"
  fi
fi
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found." >&2
  exit 1
fi
CMAKE_HOST_CXX_ARGS=()
NVCC_HOST_CXX="${NVCC_HOST_CXX:-}"
if [[ -z "${NVCC_HOST_CXX}" ]] && command -v g++ >/dev/null 2>&1 && command -v g++-13 >/dev/null 2>&1; then
  GCC_MAJOR="$(g++ -dumpversion | cut -d. -f1)"
  if [[ "${GCC_MAJOR}" =~ ^[0-9]+$ ]] && [[ "${GCC_MAJOR}" -ge 15 ]]; then
    NVCC_HOST_CXX="g++-13"
  fi
fi
if [[ -n "${NVCC_HOST_CXX}" ]]; then
  CMAKE_HOST_CXX_ARGS+=("-DCMAKE_CUDA_HOST_COMPILER=${NVCC_HOST_CXX}")
fi

CUDA_ROOT_DIR="$(cd "$(dirname "${NVCC_BIN}")/.." && pwd)"
CUDATKT_ARGS=()
if [[ -d "${CUDA_ROOT_DIR}/include" ]]; then
  CUDATKT_ARGS+=("-DCUDAToolkit_ROOT=${CUDA_ROOT_DIR}")
fi
echo "[BUILD] PKG_ROOT=${PKG_ROOT} | ARCH=${CUDA_ARCH} | NVCC=${NVCC_BIN} | CUDA_ROOT=${CUDA_ROOT_DIR} | JOBS=${JOBS}"
mkdir -p "${BUILD_DIR}"

# 1. unit-gpu-r822.cu へ KTR3 統一ランタイムフックを冪等適用
UNIT_CU="${SRC_DIR}/ggml/src/ggml-cuda/unit-gpu-r822.cu"
GGML_CUDA_CU="${SRC_DIR}/ggml/src/ggml-cuda/ggml-cuda.cu"
if [[ ! -f "${UNIT_CU}" || ! -f "${GGML_CUDA_CU}" ]]; then
  echo "[ERROR] Expected ${UNIT_CU} and ${GGML_CUDA_CU}" >&2
  exit 1
fi

python3 - "${UNIT_CU}" "${GGML_CUDA_CU}" <<'PY'
import sys
from pathlib import Path

unit_p = Path(sys.argv[1])
cuda_p = Path(sys.argv[2])

# (A) unit-gpu-r822.cu: KTR3 ランタイム + C リンケージシンボル定義
u_txt = unit_p.read_text(encoding="utf-8")
if "KISN_TRELLIS_DEFINE_C_HOOKS" not in u_txt:
    if '#include "runtime/kisn_trellis_v2_runtime.cuh"' in u_txt:
        u_txt = u_txt.replace(
            '#include "runtime/kisn_trellis_v2_runtime.cuh"',
            '#define KISN_TRELLIS_DEFINE_C_HOOKS\n#include "runtime/kisn_trellis_v3_runtime.cuh"',
            1,
        )
    elif '#include "runtime/kisn_trellis_v3_runtime.cuh"' in u_txt:
        u_txt = u_txt.replace(
            '#include "runtime/kisn_trellis_v3_runtime.cuh"',
            '#define KISN_TRELLIS_DEFINE_C_HOOKS\n#include "runtime/kisn_trellis_v3_runtime.cuh"',
            1,
        )
    else:
        u_txt = '#define KISN_TRELLIS_DEFINE_C_HOOKS\n#include "runtime/kisn_trellis_v3_runtime.cuh"\n' + u_txt

if "kisn_trellis_rt::is_enabled()" not in u_txt:
    hook = """    if (kisn_trellis_rt::is_enabled()) {
        const int il = ggml_get_op_params_i32(dst, 0);
        float limit = 0.0f;
        std::memcpy(&limit, reinterpret_cast<const int32_t*>(dst->op_params) + 1, sizeof(float));
        limit = kisn_ktr4::normalize_swiglu_clamp_limit(limit);
        const int phase = ggml_get_op_params_i32(dst, 2);
        cudaStream_t st = ctx.stream();
        if (phase == kisn_v6::kPhaseEnd) {
            const ggml_tensor* begin_out = dst->src[0];
            kisn_trellis_rt::finish_layer_end(
                ctx.device, il,
                begin_out != nullptr ? begin_out->data : nullptr,
                dst->data, ggml_nbytes(dst), st);
            return;
        }
        const ggml_tensor* x = dst->src[0];
        const ggml_tensor* ids = dst->src[1];
        kisn_trellis_rt::launch_layer(
            ctx.device, il,
            static_cast<const float*>(x->data),
            static_cast<const int32_t*>(ids->data),
            static_cast<float*>(dst->data),
            static_cast<int>(ids->ne[1]),
            static_cast<int>(ids->ne[0]),
            limit, st, phase);
        return;
    }
"""
    anc_v1 = "void ggml_cuda_unit_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {\n"
    anc_v2 = "void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
    if u_txt.count(anc_v1) == 1:
        u_txt = u_txt.replace(anc_v1, anc_v1 + hook, 1)
    elif u_txt.count(anc_v2) == 1:
        u_txt = u_txt.replace(anc_v2, anc_v2 + hook, 1)
    else:
        raise AssertionError(f"Hook anchor not unique in {unit_p}")
    print("[PATCH] Inserted opt-in KTR3 kisn_trellis_rt hook into", unit_p)
else:
    print("[PATCH] KTR3 hook already present in", unit_p)
unit_p.write_text(u_txt, encoding="utf-8")

# (B) ggml-cuda.cu: 最終ロジット GPU 直接観測フック (0 B D2H, AUTOMATON=0 時は即 return)
c_txt = cuda_p.read_text(encoding="utf-8")
decl = 'extern "C" void kisn_trellis_observe_gpu_logits_c(int dev_id, const float * d_logits, int32_t vocab_size, int32_t n_outputs, cudaStream_t st);\n'
if "kisn_trellis_observe_gpu_logits_c" not in c_txt:
    c_txt = decl + c_txt
    anc_mm = "        case GGML_OP_MUL_MAT:\n            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);\n"
    assert c_txt.count(anc_mm) == 1, f"GGML_OP_MUL_MAT anchor not unique in {cuda_p}"
    obs = (
        anc_mm
        + '            if (dst->type == GGML_TYPE_F32 && std::strcmp(dst->name, "result_output") == 0) {\n'
        + "                kisn_trellis_observe_gpu_logits_c(\n"
        + "                    ctx.device, static_cast<const float *>(dst->data),\n"
        + "                    static_cast<int32_t>(dst->ne[0]), static_cast<int32_t>(dst->ne[1]), ctx.stream());\n"
        + "            }\n"
    )
    c_txt = c_txt.replace(anc_mm, obs, 1)
    cuda_p.write_text(c_txt, encoding="utf-8")
    print("[PATCH] Inserted GPU logit automaton hook into", cuda_p)
else:
    print("[PATCH] GPU logit hook already present in", cuda_p)
PY

# 2. liburing-dev 検出（導入時は -luring 自動リンク、非導入環境は安全 pread フォールバックスタブ）
STUB_INC=""
URING_LINK=""
if [[ -f /usr/include/liburing.h ]]; then
  URING_LINK="-luring"
else
  STUB_DIR="${BUILD_DIR}/compat_inc"
  mkdir -p "${STUB_DIR}"
  cat > "${STUB_DIR}/liburing.h" <<'EOF'
#pragma once
#include <cstdint>
#include <cerrno>
struct io_uring { int dummy; };
struct io_uring_sqe { int dummy; };
struct io_uring_cqe { int res; uint64_t user_data; };
static inline int io_uring_queue_init(unsigned, struct io_uring*, unsigned) { return -ENOSYS; }
static inline void io_uring_queue_exit(struct io_uring*) {}
static inline struct io_uring_sqe* io_uring_get_sqe(struct io_uring*) { return nullptr; }
static inline void io_uring_prep_read(struct io_uring_sqe*, int, void*, unsigned, uint64_t) {}
static inline void io_uring_sqe_set_data64(struct io_uring_sqe*, uint64_t) {}
static inline int io_uring_submit(struct io_uring*) { return -ENOSYS; }
static inline int io_uring_wait_cqe(struct io_uring*, struct io_uring_cqe**) { return -ENOSYS; }
static inline uint64_t io_uring_cqe_get_data64(const struct io_uring_cqe* c) { return c ? c->user_data : 0; }
static inline void io_uring_cq_advance(struct io_uring*, unsigned) {}
#define io_uring_for_each_cqe(ring, head, cqe) for ((head) = 0, (cqe) = nullptr; false; )
EOF
  STUB_INC="-I${STUB_DIR}"
fi

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" \
  "-DCMAKE_CUDA_COMPILER=${NVCC_BIN}" \
  "${CUDATKT_ARGS[@]}" \
  "${CMAKE_HOST_CXX_ARGS[@]}" \
  "-DCMAKE_CUDA_FLAGS=-I${SRC_DIR}/ggml/src/ggml-cuda -I${PKG_ROOT} -DKISN_TRELLIS_DEFINE_C_HOOKS ${STUB_INC}" \
  "-DCMAKE_CXX_FLAGS=${STUB_INC}" \
  "-DCMAKE_CXX_STANDARD_LIBRARIES=${URING_LINK} -ldl" \
  "-DCMAKE_CUDA_STANDARD_LIBRARIES=${URING_LINK} -ldl" \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  "-DCMAKE_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_CURL=OFF

cmake --build "${BUILD_DIR}" --target llama-server -j "${JOBS}"

# 3. ビルド後のエクスポートシンボル検査 (実行時 Undefined Symbol 防止; pipefail 下の SIGPIPE 回避)
CUDA_SO="$(find "${BUILD_DIR}/bin" -maxdepth 1 -name 'libggml-cuda.so*' -type f | head -n 1 || true)"
if [[ -n "${CUDA_SO}" ]]; then
  NM_OUT="$(nm -D "${CUDA_SO}")"
  if ! grep -Fq " T kisn_trellis_observe_gpu_logits_c" <<< "${NM_OUT}"; then
    echo "[ERROR] Missing exported symbol kisn_trellis_observe_gpu_logits_c in ${CUDA_SO}" >&2
    exit 1
  fi
  echo "[CHECK] Verified exported symbol kisn_trellis_observe_gpu_logits_c in ${CUDA_SO}"
  if grep -Fq "kisn_ktr4_begin_step_c" "${UNIT_CU}"; then
    if ! grep -Fq " T kisn_ktr4_begin_step_c" <<< "${NM_OUT}"; then
      echo "[ERROR] Missing exported KTR4 symbol kisn_ktr4_begin_step_c in ${CUDA_SO}" >&2
      exit 1
    fi
    echo "[CHECK] Verified exported KTR4 symbol kisn_ktr4_begin_step_c in ${CUDA_SO}"
  fi
fi

echo "[DONE] Built KTR3 llama-server at ${BUILD_DIR}/bin/llama-server"
