"""Apply surgical Kimi-K3.1-Pro 100GbE RDMA expert-streaming hooks to upstream llama.cpp.

All hooks are strictly opt-in via ``LLAMA_KIMI_RDMA_EXPS=/path/to/experts_manifest.tsv``.
When unset, llama.cpp behavior is 100% identical to upstream.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def patch_once(path: Path, old: str, new: str, marker: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"SKIP (already patched): {path}")
        return
    if old not in text:
        raise RuntimeError(f"anchor not found in {path}:\n{old[:200]}")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"anchor matched {count} times in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"PATCHED: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Kimi-K3.1 RDMA expert hooks")
    parser.add_argument("--root", required=True, help="Path to llama.cpp source tree")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    # 1. src/llama-model-loader.h: add rdma_exps flag to ctx_key
    patch_once(
        root / "src/llama-model-loader.h",
        old="""    // lazy tensors need dedicated context
    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;
        }
    };""",
        new="""    // lazy and RDMA-streamed expert tensors need dedicated contexts
    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
        bool rdma_exps = false; // KIMI_RDMA_EXPS_HOOK
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            if (lhs.rdma_exps != rhs.rdma_exps) {
                return lhs.rdma_exps < rhs.rdma_exps;
            }
            return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;
        }
    };""",
        marker="KIMI_RDMA_EXPS_HOOK",
    )

    # 2. src/llama-model-loader.cpp: route *_exps.weight into rdma_exps context when enabled
    patch_once(
        root / "src/llama-model-loader.cpp",
        old="""    // set below, before buft_for_tensor() runs
    bool is_lazy = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };""",
        new="""    // set below, before buft_for_tensor() runs
    bool is_lazy = false;
    bool is_rdma_exps = false; // KIMI_RDMA_EXPS_HOOK

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy, is_rdma_exps };""",
        marker="KIMI_RDMA_EXPS_HOOK",
    )

    patch_once(
        root / "src/llama-model-loader.cpp",
        old="""    if (flags & TENSOR_READ_LAZY) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }""",
        new="""    if (flags & TENSOR_READ_LAZY) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }
    {
        // KIMI_RDMA_EXPS_DETECT
        const char * rdma_env = getenv("LLAMA_KIMI_RDMA_EXPS");
        if (rdma_env && rdma_env[0] != '\\0') {
            const std::string tname = tn.str();
            if (tname.size() > 12 && tname.compare(tname.size() - 12, 12, "_exps.weight") == 0) {
                is_rdma_exps = true;
            }
        }
    }""",
        marker="KIMI_RDMA_EXPS_DETECT",
    )

    # 3. src/llama-model.cpp: allocate 0-byte dummy CUDA buffer & tag extra, skip disk load
    patch_once(
        root / "src/llama-model.cpp",
        old="""        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }""",
        new="""        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc || ctx_key.rdma_exps) { // KIMI_RDMA_EXPS_ALLOC
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                    if (ctx_key.rdma_exps) {
                        t->extra = (void *) (uintptr_t) 0x52444D415F455850ULL;
                        t->data  = (void *) (uintptr_t) 0x1000ULL;
                    }
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }""",
        marker="KIMI_RDMA_EXPS_ALLOC",
    )

    patch_once(
        root / "src/llama-model.cpp",
        old="""    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }""",
        new="""    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        // KIMI_RDMA_EXPS_SKIP_LOAD
        ggml_tensor * first_t = ggml_get_first_tensor(ctx);
        if (first_t && first_t->extra == (void *) (uintptr_t) 0x52444D415F455850ULL) {
            LLAMA_LOG_INFO("%s: skipping local load for RDMA-streamed expert context\\n", __func__);
            continue;
        }
        if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }""",
        marker="KIMI_RDMA_EXPS_SKIP_LOAD",
    )

    # 4. ggml/src/ggml-cuda/ggml-cuda.cu: include rdma_exps_cuda.h and intercept mul_mat_id
    patch_once(
        root / "ggml/src/ggml-cuda/ggml-cuda.cu",
        old='#include "ggml-cuda/common.cuh"',
        new='#include "ggml-cuda/common.cuh"\n#include "ggml-cuda/rdma_exps_cuda.h" // KIMI_RDMA_EXPS_INC',
        marker="KIMI_RDMA_EXPS_INC",
    )

    patch_once(
        root / "ggml/src/ggml-cuda/ggml-cuda.cu",
        old="""static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];""",
        new="""static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    if (ggml_cuda_rdma_exps_is_placeholder(src0)) { // KIMI_RDMA_EXPS_SYNC
        return true;
    }""",
        marker="KIMI_RDMA_EXPS_SYNC",
    )

    patch_once(
        root / "ggml/src/ggml-cuda/ggml-cuda.cu",
        old="""static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];""",
        new="""static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_rdma_exps_is_placeholder(dst->src[0])) { // KIMI_RDMA_EXPS_DISPATCH
        ggml_tensor fake_src0;
        ggml_tensor fake_ids;
        ggml_cuda_rdma_exps_prepare(ctx, dst, fake_src0, fake_ids);
        ggml_tensor fake_dst = *dst;
        fake_dst.src[0] = &fake_src0;
        fake_dst.src[2] = &fake_ids;
        return ggml_cuda_mul_mat_id(ctx, &fake_dst);
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];""",
        marker="KIMI_RDMA_EXPS_DISPATCH",
    )

    # 5. ggml/src/ggml-cuda/fusion.cu: block fusion on RDMA placeholder tensors
    fusion_path = root / "ggml/src/ggml-cuda/fusion.cu"
    patch_once(
        fusion_path,
        old='#include "fusion.cuh"',
        new='#include "fusion.cuh"\n#include "rdma_exps_cuda.h" // KIMI_RDMA_EXPS_NOFUSE',
        marker="KIMI_RDMA_EXPS_NOFUSE",
    )
    patch_once(
        fusion_path,
        old="""    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {""",
        new="""    if (ggml_cuda_rdma_exps_is_placeholder(src0)) { // KIMI_RDMA_EXPS_NOFUSE1
        return false;
    }
    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {""",
        marker="KIMI_RDMA_EXPS_NOFUSE1",
    )
    patch_once(
        fusion_path,
        old="""    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];""",
        new="""    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    if (ggml_cuda_rdma_exps_is_placeholder(x_up)) { // KIMI_RDMA_EXPS_NOFUSE2
        return false;
    }""",
        marker="KIMI_RDMA_EXPS_NOFUSE2",
    )

    # 6. ggml/src/ggml-cuda/CMakeLists.txt: link ibverbs into ggml-cuda
    cmake_path = root / "ggml/src/ggml-cuda/CMakeLists.txt"
    cmake_text = cmake_path.read_text(encoding="utf-8")
    if "KIMI_RDMA_EXPS_LINK" not in cmake_text:
        patch_once(
            cmake_path,
            old="target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})",
            new="target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS} ibverbs) # KIMI_RDMA_EXPS_LINK",
            marker="KIMI_RDMA_EXPS_LINK",
        )

    # 7. src/models/kimi-k31.cpp: expose per-layer input hidden states (prefix_sum) for DSpark drafting.
    # DSpark ドラフタ (Inferact/Kimi-K3.1-Pro-DSpark) は aux_hidden_state_layer_ids=[76,80,84,88,92] の
    # 層入力 (AttnRes 合成前の prefix_sum) を抽出する。embeddings_layer_inp が無効な通常実行ではゼロコスト。
    patch_once(
        root / "src/models/kimi-k31.cpp",
        old="""        cur = use_attn_res ? res_mix(prefix_sum, layer.attn_res_score, n_tokens, il)
                           : prefix_sum;""",
        new="""        cur = use_attn_res ? res_mix(prefix_sum, layer.attn_res_score, n_tokens, il)
                           : prefix_sum;

        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) { // KIMI_DSPARK_LAYER_INP
            res->t_layer_inp[il] = prefix_sum;
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }""",
        marker="KIMI_DSPARK_LAYER_INP",
    )

    print("ALL_KIMI_RDMA_PATCHES_APPLIED_OK")


if __name__ == "__main__":
    main()
