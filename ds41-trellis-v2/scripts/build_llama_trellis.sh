#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# KISN Unified v=2 Bitshift Trellis `llama-server` ビルドスクリプト
#   使い方:
#     ./scripts/build_llama_trellis.sh --src /path/to/llama-src --build ./build-v100 --arch 70
#     ./scripts/build_llama_trellis.sh --src /path/to/llama-src --build ./build-v100-3090 --arch "70;86"
#     ./scripts/build_llama_trellis.sh --src /path/to/llama-src --build ./build-gb10 --arch 121a
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR=""
BUILD_DIR=""
CUDA_ARCH="70"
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
  echo "Usage: $0 --src <llama-src-dir> --build <build-dir> [--arch 70|121a] [-j N]" >&2
  exit 1
fi

echo "[BUILD] PKG_ROOT=${PKG_ROOT} | ARCH=sm_${CUDA_ARCH} | JOBS=${JOBS}"

# 1. 単体 Gate-1 カーネル検証バイナリのビルド＆実行 (CUDA 13.x があれば優先)
NVCC_BIN="$(command -v nvcc || true)"
if [[ "${CUDA_ARCH}" == "121a" ]]; then
  for cand in /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda-13.1/bin/nvcc /usr/local/cuda-13.0/bin/nvcc; do
    if [[ -x "${cand}" ]]; then
      NVCC_BIN="${cand}"
      break
    fi
  done
fi
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found." >&2
  exit 1
fi
mkdir -p "${BUILD_DIR}"
GENCODE_FLAGS=()
IFS=';' read -ra ARCH_LIST <<< "${CUDA_ARCH}"
for a in "${ARCH_LIST[@]}"; do
  GENCODE_FLAGS+=(-gencode "arch=compute_${a%a},code=sm_${a}")
done
echo "[GATE-1] Compiling standalone unified v=2 kernel test with ${NVCC_BIN} (${GENCODE_FLAGS[*]})..."
"${NVCC_BIN}" -O3 -std=c++17 "${GENCODE_FLAGS[@]}" --use_fast_math \
  "${PKG_ROOT}/cuda/test_kisn_trellis_v2.cu" \
  -o "${BUILD_DIR}/test_kisn_trellis_v2"

# 2. unit-gpu-r822.cu へ opt-in フックを冪等適用 (未設定時は元の無劣化パスを完全維持)
UNIT_CU="${SRC_DIR}/ggml/src/ggml-cuda/unit-gpu-r822.cu"
if [[ ! -f "${UNIT_CU}" ]]; then
  echo "[ERROR] ${UNIT_CU} not found" >&2
  exit 1
fi
python3 - "${UNIT_CU}" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
if "kisn_trellis_rt::is_enabled()" not in txt:
    hook = """    if (kisn_trellis_rt::is_enabled()) {
        const int il = ggml_get_op_params_i32(dst, 0);
        float limit = 0.0f;
        std::memcpy(&limit, reinterpret_cast<const int32_t*>(dst->op_params) + 1, sizeof(float));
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
    anc = "void ggml_cuda_unit_moe(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {\n"
    assert txt.count(anc) == 1, f"Hook anchor not unique in {p}"
    txt = '#include "runtime/kisn_trellis_v2_runtime.cuh"\n' + txt.replace(anc, anc + hook, 1)
    p.write_text(txt, encoding="utf-8")
    print("[PATCH] Inserted opt-in kisn_trellis_rt hook into", p)
else:
    print("[PATCH] Hook already present in", p)
PY

# 3. liburing-dev 非導入環境用の安全 pread フォールバックスタブ
STUB_INC=""
if [[ ! -f /usr/include/liburing.h ]]; then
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
  "-DCMAKE_CUDA_FLAGS=-I${PKG_ROOT} ${STUB_INC}" \
  "-DCMAKE_CXX_FLAGS=${STUB_INC}" \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_CURL=OFF

cmake --build "${BUILD_DIR}" --target llama-server -j "${JOBS}"
echo "[DONE] Built ${BUILD_DIR}/bin/llama-server and ${BUILD_DIR}/test_kisn_trellis_v2"
