#!/usr/bin/env python3
"""KISNnoichigeki V6.6 / V6.6.1 — MIT Source Patcher for 5 Oracle- & Boundary-Caught Numerical & Cache Bugs.

Responsibility:
  Apply the 5 exact, non-heuristic bug fixes discovered via 4-bit Oracle Hidden, node-level
  quantization-boundary auditing, and exhaustive KV-cache boundary straddle verification
  (`oracle hiddenによる量子境界バグフィックス` + `V6.6.1` multi-step DSV4 rollback plane shift):
    1. `src/models/deepseek41.cpp`: R841 Engram 2-way set-associative intra-batch collision fix
       (`slot_pinned` + `overflow_data`; eliminates silent overwrite on 3-way+ set collisions).
    2. `ggml/src/ggml-cuda/{mmvq.cu,mmvf.cu,ggml-cuda.cu}`: Opt-in single-pass deterministic T=1..8
       parity (`LLAMA_KISN_EXACT_T1_MATCH=1`, uniform `nwarps=4`, 2D/3D `mmvf`, and non-contiguous
       `cublasGemmStridedBatchedEx` `strideC` guard).
    3. `ggml/src/ggml-cuda/{fattn.cu,fattn-common.cuh}`: `Q->ne[1]==1` query slice AND disabling
       `K->ne[1]` 256-cell padding-boundary `stream-K` / `parallel_blocks` split under exact mode
       (eliminates 1-ULP `pos=255|256` straddle divergence in Layer 0 FlashAttention).
    4. `unit_gpu` (`--unit-gpu` optional): OCP MX v1.0 E8M0 boundary fix (`e==0 -> 2^-127`,
       `e==255 -> NaN`), deterministic `kernel_group_pairs` scatter, `[0..31]` sequential dot
       order in `t1_fused`, associative Q33.30 64-bit integer fixed-point superaccumulator
       eliminating FP32 `atomicAdd` / cache hit-miss nondeterminism for Track B (`M=256`) and
       Track C (`M=-1` Pure 4-bit MXFP4), and opt-in 40-layer Oracle audit C hooks.

    5. `src/llama-kv-cache-dsv4.cpp` (V6.6.1 Bug #5): Multi-step DSV4 CSA/HCA rollback snapshot
       plane shift fix (`prev_plane = rollback + (d - n_seq_tokens)` when `d > n_seq_tokens`;
       eliminates multi-step `T=1` `seq_rm` state overwrite across all 128..32768 KV boundaries).

Out of Scope:
  - Building binaries or redistributing model weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path


kHelperBlock = """
// Opt-in deterministic T=1..8 parity switch (default 0 = disabled).
// 0: V6.5.1 baseline CUDA kernels.
// 1: Single-pass deterministic T=1..8 (uniform nwarps=4 mmvq + 2D/3D mmvf + fattn Q-slice + no T==1-only fusion).
// 2: Diagnostic column-slice mode (also slices 2D/3D mul_mat into ne11==1 calls).
// 3: A/B mode (mode 2 without fattn Q-slice).
static int kisn_exact_t1_match_mode() {
    static const int kMode = []() {
        const char * env = std::getenv("LLAMA_KISN_EXACT_T1_MATCH");
        return env ? std::atoi(env) : 0;
    }();
    return kMode;
}
"""


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence for {label}, found {count}")
    return text.replace(old, new, 1)


def patch_mmvf(src_text: str) -> str:
    anchor_inc = '#include "convert.cuh"\n'
    src_text = replace_once(
        src_text,
        anchor_inc,
        anchor_inc + "#include <cstdlib>\n" + kHelperBlock,
        "mmvf.cu helper insert",
    )
    anchor_sw = "    switch (type) {\n"
    inject = """    // 日本語: LLAMA_KISN_EXACT_T1_MATCH >= 1 時は F32/F16/BF16 の全 2D/3D (ne11<=8) を
    //         単一パス mmvf へ統一する。mmvf の block_size_best は ncols_dst 非依存のため 1 パスで T=1 とビット一致する。
    if (kisn_exact_t1_match_mode() >= 1) {
        if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        }
        return false;
    }

    switch (type) {
"""
    return replace_once(src_text, anchor_sw, inject, "mmvf.cu dispatch override")


def patch_mmvq(src_text: str) -> str:
    # 1. Insert helper block BEFORE ggml_cuda_should_use_mmvq (line ~315) so all functions below see it
    anchor_fn = "bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {\n"
    src_text = replace_once(
        src_text,
        anchor_fn,
        "#include <cstdlib>\n" + kHelperBlock + "\n" + anchor_fn,
        "mmvq.cu helper insert before should_use_mmvq",
    )

    anchor_calc = "static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {\n"
    inject_calc = (
        "// 日本語: exact_t1_uniform=true 時は ncols_dst=1..8 すべて nwarps=4 に揃え、\n"
        "//         K 軸リダクション順序 (blocks_per_iter) を T=1 とビット完全一致させる。\n"
        "static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false, bool exact_t1_uniform = false) {\n"
        "    if (exact_t1_uniform && (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GB10)) {\n"
        "        return (ncols_dst >= 1 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) ? 4 : 1;\n"
        "    }\n"
    )
    src_text = replace_once(src_text, anchor_calc, inject_calc, "mmvq.cu calc_nwarps uniform")

    # 2. Propagate exact_t1_uniform template parameter into mul_mat_vec_q, calc_launch_params, mul_mat_vec_q_switch_fusion
    src_text = replace_once(
        src_text,
        """template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(""",
        """template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool exact_t1_uniform = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters, exact_t1_uniform)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(""",
        "mmvq.cu kernel template signature",
    )
    src_text = replace_once(
        src_text,
        "    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);\n",
        "    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, exact_t1_uniform);\n",
        "mmvq.cu kernel nwarps constexpr",
    )
    src_text = replace_once(
        src_text,
        """static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);""",
        """static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false, const bool exact_t1_uniform = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, exact_t1_uniform);""",
        "mmvq.cu calc_launch_params",
    )
    src_text = replace_once(
        src_text,
        "template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>\nstatic void mul_mat_vec_q_switch_fusion(",
        "template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool exact_t1_uniform = false>\nstatic void mul_mat_vec_q_switch_fusion(",
        "mmvq.cu switch_fusion signature",
    )
    src_text = replace_once(
        src_text,
        "            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,",
        "            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, exact_t1_uniform>, launch_params,",
        "mmvq.cu switch_fusion launch true",
    )
    src_text = replace_once(
        src_text,
        "    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,",
        "    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, exact_t1_uniform>, launch_params,",
        "mmvq.cu switch_fusion launch false",
    )

    # 3. Disable BOTH T==1 small_k (1-warp/row for K < 4096) AND halve_iters (8-warp promotion)
    #    when exact T=1 match is enabled, so ALL ncols_dst=1..8 share identical nwarps=4 reduction order!
    anchor_sk = """    const auto should_use_small_k = [&](int c_ncols_dst) {
"""
    inject_sk = """    const bool use_exact_t1_uniform = (kisn_exact_t1_match_mode() >= 1);
    const auto should_use_small_k = [&](int c_ncols_dst) {
        if (use_exact_t1_uniform) {
            return false;
        }
"""
    src_text = replace_once(src_text, anchor_sk, inject_sk, "mmvq.cu should_use_small_k disable")

    anchor_hi = """    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }
"""
    inject_hi = """    const auto should_halve_iters = [&] {
        if (use_exact_t1_uniform || table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }
"""
    src_text = replace_once(src_text, anchor_hi, inject_hi, "mmvq.cu should_halve_iters disable")

    # 4. For ncols_dst = 5..8, dispatch exact_t1_uniform=true (nwarps=4) when mode >= 1
    for nc in (5, 6, 7, 8):
        old_case = f"""        case {nc}: {{
            constexpr int c_ncols_dst = {nc};
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        }} break;"""
        # Handle potential CRLF line ending in case 5
        if old_case not in src_text:
            old_case_crlf = old_case.replace(
                "stride_col_dst,\n", "stride_col_dst,\r\n"
            )
            if old_case_crlf in src_text:
                old_case = old_case_crlf
        new_case = f"""        case {nc}: {{
            constexpr int c_ncols_dst = {nc};
            if (use_exact_t1_uniform) {{
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                     dims.first, dims.second, 0, ids_stride, stream);
            }} else {{
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                     dims.first, dims.second, 0, ids_stride, stream);
            }}
        }} break;"""
        src_text = replace_once(src_text, old_case, new_case, f"mmvq.cu case {nc} uniform nwarps=4")

    # 5. Force mmvq for all quantized types when ne11 <= MMVQ_MAX_BATCH_SIZE in exact mode
    anchor_guard = """    if (!ggml_is_quantized(type)) {
        return false;
    }
"""
    inject_guard = anchor_guard + """    if (kisn_exact_t1_match_mode() >= 1) {
        return ne11 <= MMVQ_MAX_BATCH_SIZE;
    }
"""
    return replace_once(src_text, anchor_guard, inject_guard, "mmvq.cu dispatch override")


def patch_ggml_cuda(src_text: str) -> str:
    # 1. Fix cublasGemmStridedBatchedEx strideC assumption when dst dim 2 is non-contiguous (e.g. sliced col)
    anchor_cublas = "    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {\n"
    inject_cublas = """    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2 &&
               nbd2 == static_cast<size_t>(ne1) * static_cast<size_t>(ne0) * sizeof(float) &&
               (ne13 == 1 || nbd3 == static_cast<size_t>(ne12) * nbd2)) {
"""
    src_text = replace_once(src_text, anchor_cublas, inject_cublas, "ggml-cuda.cu cublas is_dst_cont_2 fix")

    # 2. Disable T==1-only RMSNorm+MMV fusion under exact T=1 parity mode
    anchor_fuse_f = "static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {\n"
    inject_fuse_f = kHelperBlock + "\n" + anchor_fuse_f + """    if (kisn_exact_t1_match_mode() >= 1) {
        return false;
    }
"""
    src_text = replace_once(src_text, anchor_fuse_f, inject_fuse_f, "ggml-cuda.cu fuse_f disable")

    anchor_fuse_q = "static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {\n"
    inject_fuse_q = anchor_fuse_q + """    if (kisn_exact_t1_match_mode() >= 1) {
        return false;
    }
"""
    src_text = replace_once(src_text, anchor_fuse_q, inject_fuse_q, "ggml-cuda.cu fuse_q disable")

    # 3. Place exact T=1 dispatch AFTER GGML_HINT_SRC0_IS_HADAMARD so FWHT is never intercepted.
    #    - mode == 1: single-pass mmvf/mmvq (zero 6x weight re-read!), slice ONLY bad_padding_clear (cuBLAS).
    #    - mode >= 2: diagnostic full column slice for 2D/3D mmvf/mmvq/bad_padding_clear.
    anchor_after_fwht = """    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }
"""
    inject_after_fwht = anchor_after_fwht + """
    const int kisn_t1_mode = kisn_exact_t1_match_mode();
    if (kisn_t1_mode >= 1 && ne11 > 1 && ne11 <= MMVQ_MAX_BATCH_SIZE && ne3 == 1 && ne13 == 1) {
        const bool is_2d = (ne2 == 1 && ne12 == 1);
        const bool is_bad_pad = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
            && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
        const bool need_cublas_slice = is_bad_pad || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32;
        const int cc_t1 = ggml_cuda_info().devices[ctx.device].cc;
        const bool can_slice_3d_mmv = !is_2d && !need_cublas_slice &&
            (ggml_cuda_should_use_mmvf(src0->type, cc_t1, src0->ne, src0->nb, 1) ||
             ggml_cuda_should_use_mmvq(src0->type, cc_t1, 1));
        const bool do_slice = (kisn_t1_mode == 1)
            ? need_cublas_slice
            : (is_2d || can_slice_3d_mmv || need_cublas_slice);
        if (do_slice) {
            for (int64_t col = 0; col < ne11; ++col) {
                ggml_tensor src1_col = *src1;
                ggml_tensor dst_col  = *dst;
                src1_col.ne[1] = 1;
                dst_col.ne[1]  = 1;
                if (is_2d) {
                    src1_col.nb[2] = src1_col.nb[1];
                    src1_col.nb[3] = src1_col.nb[1];
                    dst_col.nb[2]  = dst_col.nb[1];
                    dst_col.nb[3]  = dst_col.nb[1];
                }
                src1_col.data = static_cast<char *>(src1->data) + static_cast<size_t>(col) * src1->nb[1];
                dst_col.data  = static_cast<char *>(dst->data)  + static_cast<size_t>(col) * dst->nb[1];
                ggml_cuda_mul_mat(ctx, src0, &src1_col, &dst_col);
            }
            return;
        }
    }
"""
    src_text = replace_once(src_text, anchor_after_fwht, inject_after_fwht, "ggml-cuda.cu post-fwht exact mode")

    # 4. Keep opt-in node-by-node Oracle Tensor Probe (LLAMA_KISN_ORACLE_DUMP, default OFF)
    anchor_gc = """static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
"""
    inject_gc = """static void kisn_oracle_log_tensor(
        FILE * fp, cudaStream_t st, int node_idx, const char * op_label,
        const ggml_tensor * t, int oracle_nt, int oracle_col, std::vector<uint8_t> & host_buf) {
    if (!fp || !t || !t->data) {
        return;
    }
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes == 0) {
        return;
    }
    if (host_buf.size() < nbytes) {
        host_buf.resize(nbytes);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(host_buf.data(), t->data, nbytes, cudaMemcpyDeviceToHost));

    const bool simple_elem =
        (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 ||
         t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_I32);
    const size_t elem_sz = simple_elem ? ggml_type_size(t->type) : 0;

    int slice_dim = 0;
    int64_t i1_lo = 0, i1_hi = t->ne[1];
    int64_t i2_lo = 0, i2_hi = t->ne[2];
    int64_t i3_lo = 0, i3_hi = t->ne[3];
    if (oracle_nt <= 1) {
        slice_dim = -1;
    } else if (t->ne[1] == oracle_nt && oracle_col >= 0 && oracle_col < t->ne[1]) {
        slice_dim = 1; i1_lo = oracle_col; i1_hi = oracle_col + 1;
    } else if (t->ne[2] == oracle_nt && oracle_col >= 0 && oracle_col < t->ne[2]) {
        slice_dim = 2; i2_lo = oracle_col; i2_hi = oracle_col + 1;
    } else if (t->ne[3] == oracle_nt && oracle_col >= 0 && oracle_col < t->ne[3]) {
        slice_dim = 3; i3_lo = oracle_col; i3_hi = oracle_col + 1;
    } else if (t->ne[2] == 1 && t->ne[3] == 1 && t->ne[1] > oracle_nt &&
               t->ne[1] % oracle_nt == 0 && (t->ne[1] / oracle_nt) <= 16) {
        const int64_t top_k = t->ne[1] / oracle_nt;
        slice_dim = 10;
        i1_lo = static_cast<int64_t>(oracle_col) * top_k;
        i1_hi = i1_lo + top_k;
    }

    uint64_t fnv = 14695981039346656037ULL;
    auto fnv_feed = [&](const uint8_t * ptr, size_t len) {
        for (size_t k = 0; k < len; ++k) {
            fnv ^= static_cast<uint64_t>(ptr[k]);
            fnv *= 1099511628211ULL;
        }
    };

    double sum_sq = 0.0;
    double max_abs = 0.0;
    double first_val = 0.0;
    size_t n_elems = 0;

    if (simple_elem && elem_sz > 0) {
        for (int64_t i3 = i3_lo; i3 < i3_hi; ++i3) {
            for (int64_t i2 = i2_lo; i2 < i2_hi; ++i2) {
                for (int64_t i1 = i1_lo; i1 < i1_hi; ++i1) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                        const size_t off =
                            static_cast<size_t>(i0) * t->nb[0] +
                            static_cast<size_t>(i1) * t->nb[1] +
                            static_cast<size_t>(i2) * t->nb[2] +
                            static_cast<size_t>(i3) * t->nb[3];
                        if (off + elem_sz > nbytes) {
                            continue;
                        }
                        const uint8_t * p = host_buf.data() + off;
                        fnv_feed(p, elem_sz);
                        double v = 0.0;
                        if (t->type == GGML_TYPE_F32) {
                            float f = 0.0f; std::memcpy(&f, p, sizeof(f)); v = f;
                        } else if (t->type == GGML_TYPE_I32) {
                            int32_t iv = 0; std::memcpy(&iv, p, sizeof(iv)); v = static_cast<double>(iv);
                        } else if (t->type == GGML_TYPE_F16) {
                            ggml_fp16_t h = 0; std::memcpy(&h, p, sizeof(h)); v = ggml_fp16_to_fp32(h);
                        } else if (t->type == GGML_TYPE_BF16) {
                            uint16_t b = 0; std::memcpy(&b, p, sizeof(b));
                            uint32_t u = static_cast<uint32_t>(b) << 16;
                            float f = 0.0f; std::memcpy(&f, &u, sizeof(f)); v = f;
                        }
                        if (n_elems == 0) first_val = v;
                        sum_sq += v * v;
                        const double av = std::fabs(v);
                        if (av > max_abs) max_abs = av;
                        ++n_elems;
                    }
                }
            }
        }
    } else {
        fnv_feed(host_buf.data(), nbytes);
        n_elems = nbytes;
    }

    const char * tname = (t->name[0] != '\\0') ? t->name : "(unnamed)";
    std::fprintf(
        fp, "%d\\t%s\\t%s\\t%s\\t%lld\\t%lld\\t%lld\\t%lld\\t%d\\t%zu\\t%016llx\\t%.8e\\t%.8e\\t%.8e\\n",
        node_idx, op_label, tname, ggml_type_name(t->type),
        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
        slice_dim, n_elems, (unsigned long long) fnv,
        std::sqrt(sum_sq), max_abs, first_val);
}

static enum ggml_status kisn_run_oracle_dump_graph(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const char * dump_path) {
    const char * nt_env  = std::getenv("LLAMA_KISN_ORACLE_NT");
    const char * col_env = std::getenv("LLAMA_KISN_ORACLE_COL");
    const int oracle_nt  = nt_env  ? std::atoi(nt_env)  : 1;
    const int oracle_col = col_env ? std::atoi(col_env) : 0;

    FILE * fp = std::fopen(dump_path, "a");
    std::vector<uint8_t> host_buf;
    cudaStream_t st = cuda_ctx->stream();
    if (fp) {
        std::fprintf(fp, "#GRAPH\\tn_nodes=%d\\n", cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
        if (nodes_to_skip != 0) {
            const int last_idx = i + nodes_to_skip;
            ggml_tensor * out_node = cgraph->nodes[last_idx];
            std::string fused_label = std::string("FUSED_") + ggml_op_name(out_node->op);
            kisn_oracle_log_tensor(fp, st, last_idx, fused_label.c_str(), out_node, oracle_nt, oracle_col, host_buf);
            i += nodes_to_skip;
            continue;
        }
        bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: op not supported %s (%s)\\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
        kisn_oracle_log_tensor(fp, st, i, ggml_op_name(node->op), node, oracle_nt, oracle_col, host_buf);
    }

    if (fp) {
        std::fclose(fp);
    }
    return GGML_STATUS_SUCCESS;
}

""" + anchor_gc + """    if (const char * oracle_dump_path = std::getenv("LLAMA_KISN_ORACLE_DUMP");
            oracle_dump_path != nullptr && oracle_dump_path[0] != '\\0') {
        return kisn_run_oracle_dump_graph(cuda_ctx, cgraph, oracle_dump_path);
    }
"""
    return replace_once(src_text, anchor_gc, inject_gc, "ggml-cuda.cu opt-in oracle dump hook")


def patch_fattn(src_text: str) -> str:
    anchor_fn = "void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
    inject = """#include <cstdlib>
""" + kHelperBlock + """
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Opt-in deterministic T=1..8 FlashAttention parity (mode 1 or 2; mode 3 skips fattn slice for A/B):
    // Slice small verification batches (2 <= Q->ne[1] <= 8, single sequence) into exact Q->ne[1] == 1
    // calls so ncols1, stream-K split boundaries, and online-softmax accumulation order are
    // bit-identical to T=1 autoregressive execution while keeping FlashAttention enabled (-fa on).
    const int fa_t1_mode = kisn_exact_t1_match_mode();
    if ((fa_t1_mode == 1 || fa_t1_mode == 2) && dst != nullptr && dst->src[0] != nullptr) {
        const ggml_tensor * Q    = dst->src[0];
        const ggml_tensor * mask = dst->src[3];
        if (Q->ne[1] > 1 && Q->ne[1] <= 8 && Q->ne[3] == 1 && dst->ne[3] == 1 && dst->ne[2] == Q->ne[1]) {
            const int64_t n_q = Q->ne[1];
            for (int64_t q = 0; q < n_q; ++q) {
                ggml_tensor q_row   = *Q;
                ggml_tensor dst_row = *dst;
                ggml_tensor mask_row;
                q_row.ne[1]   = 1;
                q_row.data    = static_cast<char *>(Q->data) + static_cast<size_t>(q) * Q->nb[1];
                dst_row.ne[2] = 1;
                dst_row.data  = static_cast<char *>(dst->data) + static_cast<size_t>(q) * dst->nb[2];
                dst_row.src[0] = &q_row;
                if (mask != nullptr) {
                    mask_row = *mask;
                    if (mask->ne[1] >= n_q) {
                        mask_row.ne[1] = 1;
                        mask_row.data  = static_cast<char *>(mask->data) + static_cast<size_t>(q) * mask->nb[1];
                    }
                    dst_row.src[3] = &mask_row;
                }
                ggml_cuda_flash_attn_ext(ctx, &dst_row);
            }
            return;
        }
    }
"""
    return replace_once(src_text, anchor_fn, inject, "fattn.cu exact T=1 query slice")


def patch_fattn_common(src_text: str) -> str:
    """Disable K->ne[1]-dependent stream-K / split-K reduction splits for Q->ne[1]==1 under exact mode."""
    anchor_inc = '#include "common.cuh"\n'
    helper = """#include <cstdlib>
static int kisn_fattn_common_exact_t1_mode() {
    static const int kMode = []() {
        const char * env = std::getenv("LLAMA_KISN_EXACT_T1_MATCH");
        return env ? std::atoi(env) : 0;
    }();
    return kMode;
}
"""
    src_text = replace_once(src_text, anchor_inc, anchor_inc + helper, "fattn-common.cuh helper insert")

    old_sk = """        const int  max_blocks   = max_blocks_per_sm*nsm;
        const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);"""
    new_sk = """        const int  max_blocks   = max_blocks_per_sm*nsm;
        // 日本語: LLAMA_KISN_EXACT_T1_MATCH >= 1 かつ Q->ne[1] == 1 のとき、KV キャッシュの 256 パディング境界
        //         (pos=255|256 跨ぎで K->ne[1] が 256 -> 512 へ増える) に依存する stream-K 分割を無効化し、
        //         1 タイル = 1 ブロックの単調オンラインソフトマックスへ揃えて 0-ULP ビット完全一致を保証する。
        const bool kisn_no_split_k = (kisn_fattn_common_exact_t1_mode() >= 1 && Q->ne[1] == 1);
        const bool use_stream_k = !kisn_no_split_k && should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);"""
    src_text = replace_once(src_text, old_sk, new_sk, "fattn-common.cuh disable stream_k for exact T=1")

    old_else = """    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }"""
    new_else = """    } else {
        const bool kisn_no_split_k = (kisn_fattn_common_exact_t1_mode() >= 1 && Q->ne[1] == 1);
        if (kisn_no_split_k) {
            parallel_blocks = 1;
        } else {
            // parallel_blocks must not be larger than what the tensor size allows:
            parallel_blocks = std::min(parallel_blocks, ntiles_KV);

            // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
            // Test whether parallel_blocks can be set to a higher value for better efficiency.
            const int blocks_per_wave = nsm * max_blocks_per_sm;
            int nwaves_best = 0;
            int efficiency_percent_best = 0;
            for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
                const int nblocks_total = ntiles_dst * parallel_blocks_test;
                const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
                const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

                // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
                if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                    break;
                }

                if (efficiency_percent > efficiency_percent_best) {
                    nwaves_best = nwaves;
                    efficiency_percent_best = efficiency_percent;
                    parallel_blocks = parallel_blocks_test;
                }
            }
        }"""
    return replace_once(src_text, old_else, new_else, "fattn-common.cuh disable parallel_blocks split for exact T=1")


def patch_unit_gpu(src_text: str) -> str:
    # 0. Insert V6.6 deterministic Q33.30 superaccumulator helpers & opt-in 40L Oracle capture typedef
    anchor_state = "struct EngineState {\n"
    det_helpers = """// V6.6 Track B (M=256) / Track C (M=-1 Pure 4-bit) 決定性 Q33.30 固定小数点スーパーアキュムレータ。
// LLAMA_KISN_EXACT_T1_MATCH >= 1 時に有効化し、FP32 atomicAdd の非決定性・Hit/Miss 分割差・T=1/T>1 差を 0 ビット化する。
static constexpr double kDetFixedScale = 1073741824.0;          // 2^30 (LSB = 9.31e-10, 128x finer than FP32 at 1.0)
static constexpr double kDetFixedInvScale = 1.0 / 1073741824.0;
static constexpr double kDetFixedClampLimit = 4.0e15;           // INT64_MAX / 2304 以下に安全クランプ

typedef void (*kisn_oracle_capture_cb_t)(
    int il, const float* d_x, const int32_t* d_ids, const float* d_out,
    int n_tokens, int top_k, float limit, cudaStream_t st);

static bool kisn_unit_gpu_det_accum_enabled() {
    static const bool kEnabled = []() {
        const char* env = std::getenv("LLAMA_KISN_EXACT_T1_MATCH");
        return env != nullptr && std::atoi(env) >= 1;
    }();
    return kEnabled;
}

// Device-side Q33.30 anomaly counters: [0] = non-finite (NaN/Inf), [1] = clamped (|v*2^30| > kDetFixedClampLimit).
// Normal finite values within range take zero atomic operations.
__device__ unsigned long long g_det_q30_anomalies[2] = {0ULL, 0ULL};

__device__ __forceinline__ int64_t det_f64_to_q30(double v) {
    if (!isfinite(v)) {
        atomicAdd(&g_det_q30_anomalies[0], 1ULL);
        return 0LL;
    }
    const double scaled = v * kDetFixedScale;
    if (scaled > kDetFixedClampLimit || scaled < -kDetFixedClampLimit) {
        atomicAdd(&g_det_q30_anomalies[1], 1ULL);
        return static_cast<int64_t>(llrint(fmax(-kDetFixedClampLimit, fmin(kDetFixedClampLimit, scaled))));
    }
    return static_cast<int64_t>(llrint(scaled));
}

__global__ void kernel_add_det_i64_to_f32(
    const int64_t* __restrict__ d_det_i64,
    float* __restrict__ d_out,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        const int64_t acc = d_det_i64[idx];
        if (acc != 0LL) {
            d_out[idx] += static_cast<float>(static_cast<double>(acc) * kDetFixedInvScale);
        }
    }
}

""" + anchor_state
    src_text = replace_once(src_text, anchor_state, det_helpers, "unit_gpu det helpers before EngineState")

    # 0b. Add d_det_i64_accum & oracle_capture_cb fields to EngineState and free in destructor
    anchor_stat_sc = "    std::atomic<uint64_t> stat_scalar_units{0};\n"
    inject_fields = anchor_stat_sc + """
    // V6.6 Track B/C 決定性 Q33.30 アキュムレータ & 40 層オラクル監査コールバック（既定 nullptr）
    int64_t* d_det_i64_accum = nullptr;
    size_t det_i64_cap_elems = 0;
    std::atomic<kisn_oracle_capture_cb_t> oracle_capture_cb{nullptr};
"""
    src_text = replace_once(src_text, anchor_stat_sc, inject_fields, "unit_gpu EngineState det fields")

    anchor_dtor = """        for (int b = 0; b < kResidualBankCount; ++b) {
            if (res_bank_done[b] != nullptr) {
                cudaEventDestroy(res_bank_done[b]);
                res_bank_done[b] = nullptr;
            }
        }
    }"""
    inject_dtor = """        for (int b = 0; b < kResidualBankCount; ++b) {
            if (res_bank_done[b] != nullptr) {
                cudaEventDestroy(res_bank_done[b]);
                res_bank_done[b] = nullptr;
            }
        }
        if (d_det_i64_accum != nullptr) {
            cudaFree(d_det_i64_accum);
            d_det_i64_accum = nullptr;
            det_i64_cap_elems = 0;
        }
    }"""
    src_text = replace_once(src_text, anchor_dtor, inject_dtor, "unit_gpu EngineState dtor free d_det_i64")

    anchor_es_fn = """static EngineState& engine_state() {
    static EngineState s;
    return s;
}"""
    inject_es_fn = anchor_es_fn + """

static int64_t* ensure_det_i64_accum(EngineState& s, size_t need_elems, cudaStream_t st) {
    if (need_elems > s.det_i64_cap_elems) {
        if (s.d_det_i64_accum != nullptr) {
            V6_CUDA_CHECK(cudaStreamSynchronize(st));
            V6_CUDA_CHECK(cudaFree(s.d_det_i64_accum));
            s.d_det_i64_accum = nullptr;
            s.det_i64_cap_elems = 0;
        }
        V6_CUDA_CHECK(cudaMalloc(&s.d_det_i64_accum, need_elems * sizeof(int64_t)));
        s.det_i64_cap_elems = need_elems;
    }
    V6_CUDA_CHECK(cudaMemsetAsync(s.d_det_i64_accum, 0, need_elems * sizeof(int64_t), st));
    return s.d_det_i64_accum;
}"""
    src_text = replace_once(src_text, anchor_es_fn, inject_es_fn, "unit_gpu ensure_det_i64_accum")

    # 1. OCP MX v1.0 / ggml exact E8M0 boundary fix (e == 0 -> 2^-127 subnormal, e == 255 -> NaN)
    old_e8m0 = """__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}"""
    new_e8m0 = """// OCP MX v1.0 & ggml_e8m0_to_fp32 準拠:
//   e == 0   -> 2^-127 (FP32 subnormal 0x00400000)
//   1..254   -> 2^(e - 127)
//   e == 255 -> NaN (0x7fc00000)
__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);
    if (e == 255) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}"""
    src_text = replace_once(src_text, old_e8m0, new_e8m0, "unit_gpu e8m0_to_f32 OCP fix")

    # 1b. Make kernel_group_pairs sorted_pairs scatter deterministic ascending order (n_pairs <= 512)
    old_gp_scatter = """    for (int p = tid; p < n_pairs; p += blockDim.x) {
        int e = ids[p];
        if (e >= 0 && e < n_experts) sorted_pairs[atomicAdd(&s_cur[e], 1)] = p;
    }"""
    new_gp_scatter = """    if (tid == 0) {
        for (int p = 0; p < n_pairs; ++p) {
            int e = ids[p];
            if (e >= 0 && e < n_experts) sorted_pairs[s_cur[e]++] = p;
        }
    }"""
    src_text = replace_once(src_text, old_gp_scatter, new_gp_scatter, "unit_gpu kernel_group_pairs deterministic scatter")

    # 2. Add optional d_det_i64 Q33.30 superaccumulator path to kernel_mxfp4_residual_add
    src_text = replace_once(
        src_text,
        "    int n_embd, int top_k, float clamp_limit, float* __restrict__ d_out) {",
        "    int n_embd, int top_k, float clamp_limit, float* __restrict__ d_out, int64_t* __restrict__ d_det_i64) {",
        "unit_gpu kernel_mxfp4_residual_add signature",
    )
    old_res_add = """    for (int m = 0; m < cnt; ++m) {
        const float a = s_act[m];
        if (a == 0.0f) continue;
        float* ob = d_out + static_cast<size_t>(sorted_pairs[desc.exp_start + m]) * n_embd + b * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], a * wd[i]);
    }"""
    new_res_add = """    for (int m = 0; m < cnt; ++m) {
        const float a = s_act[m];
        if (a == 0.0f) continue;
        const size_t pair_off = static_cast<size_t>(sorted_pairs[desc.exp_start + m]) * n_embd + b * 32;
        if (d_det_i64 != nullptr) {
            unsigned long long* ob64 = reinterpret_cast<unsigned long long*>(d_det_i64 + pair_off);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int64_t q = det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd[i]));
                atomicAdd(&ob64[i], static_cast<unsigned long long>(q));
            }
        } else {
            float* ob = d_out + pair_off;
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], a * wd[i]);
        }
    }"""
    src_text = replace_once(src_text, old_res_add, new_res_add, "unit_gpu kernel_mxfp4_residual_add det i64 path")

    # 3. Template kernel_mxfp4_residual_add_t1_fused<bool kDetI64> + sequential [0..31] dot order + Q33.30 register accum
    src_text = replace_once(
        src_text,
        "__global__ void kernel_mxfp4_residual_add_t1_fused(\n",
        "template <bool kDetI64>\n__global__ void kernel_mxfp4_residual_add_t1_fused(\n",
        "unit_gpu t1_fused template header",
    )
    src_text = replace_once(
        src_text,
        "    float clamp_limit,\n    float* __restrict__ d_out) {",
        "    float clamp_limit,\n    float* __restrict__ d_out,\n    int64_t* __restrict__ d_det_i64) {",
        "unit_gpu t1_fused det signature",
    )
    src_text = replace_once(
        src_text,
        """    float acc_out[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc_out[i] = 0.0f;""",
        """    float acc_out[kDetI64 ? 1 : 32];
    int64_t acc_i64[kDetI64 ? 32 : 1];
    if constexpr (kDetI64) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_i64[i] = 0LL;
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_out[i] = 0.0f;
    }""",
        "unit_gpu t1_fused register accum declaration",
    )

    old_t1_dot = """        float dg = 0.0f, du = 0.0f;
        if (use_shfl_lut) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t gb = gq_reg[i], ub = uq_reg[i];
                dg = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(gb & 0x0Fu)) * sg, xv_reg[i], dg);
                dg = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((gb >> 4) & 0x0Fu)) * sg, xv_reg[i + 16], dg);
                du = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(ub & 0x0Fu)) * su, xv_reg[i], du);
                du = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((ub >> 4) & 0x0Fu)) * su, xv_reg[i + 16], du);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t gb = gq_reg[i], ub = uq_reg[i];
                dg = fmaf(kDevFp4Lut[gb & 0x0Fu] * sg, xv_reg[i], dg);
                dg = fmaf(kDevFp4Lut[(gb >> 4) & 0x0Fu] * sg, xv_reg[i + 16], dg);
                du = fmaf(kDevFp4Lut[ub & 0x0Fu] * su, xv_reg[i], du);
                du = fmaf(kDevFp4Lut[(ub >> 4) & 0x0Fu] * su, xv_reg[i + 16], du);
            }
        }"""
    new_t1_dot = """        // 日本語: kernel_mxfp4_residual_add と同一の 0..31 連続加算順へ揃え、
        //         T=1 融合経路と T>1 スカラー経路の FP32 FMA 丸め差を根絶する。
        float wg_reg[32], wu_reg[32];
        if (use_shfl_lut) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t gb = gq_reg[i], ub = uq_reg[i];
                wg_reg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(gb & 0x0Fu)) * sg;
                wg_reg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((gb >> 4) & 0x0Fu)) * sg;
                wu_reg[i]      = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(ub & 0x0Fu)) * su;
                wu_reg[i + 16] = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((ub >> 4) & 0x0Fu)) * su;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t gb = gq_reg[i], ub = uq_reg[i];
                wg_reg[i]      = kDevFp4Lut[gb & 0x0Fu] * sg;
                wg_reg[i + 16] = kDevFp4Lut[(gb >> 4) & 0x0Fu] * sg;
                wu_reg[i]      = kDevFp4Lut[ub & 0x0Fu] * su;
                wu_reg[i + 16] = kDevFp4Lut[(ub >> 4) & 0x0Fu] * su;
            }
        }
        float dg = 0.0f, du = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            dg = fmaf(wg_reg[i], xv_reg[i], dg);
            du = fmaf(wu_reg[i], xv_reg[i], du);
        }"""
    src_text = replace_once(src_text, old_t1_dot, new_t1_dot, "unit_gpu t1_fused sequential dot order fix")

    old_t1_down = """            const float asd = a * sd;
            if (use_shfl_lut) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint8_t db = dq_reg[i];
                    acc_out[i]      = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)), asd, acc_out[i]);
                    acc_out[i + 16] = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)), asd, acc_out[i + 16]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint8_t db = dq_reg[i];
                    acc_out[i]      = fmaf(kDevFp4Lut[db & 0x0Fu], asd, acc_out[i]);
                    acc_out[i + 16] = fmaf(kDevFp4Lut[(db >> 4) & 0x0Fu], asd, acc_out[i + 16]);
                }
            }"""
    new_t1_down = """            if constexpr (kDetI64) {
                if (use_shfl_lut) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        const float wd_lo = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)) * sd;
                        const float wd_hi = __shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)) * sd;
                        acc_i64[i]      += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_lo));
                        acc_i64[i + 16] += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_hi));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        const float wd_lo = kDevFp4Lut[db & 0x0Fu] * sd;
                        const float wd_hi = kDevFp4Lut[(db >> 4) & 0x0Fu] * sd;
                        acc_i64[i]      += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_lo));
                        acc_i64[i + 16] += det_f64_to_q30(static_cast<double>(a) * static_cast<double>(wd_hi));
                    }
                }
            } else {
                const float asd = a * sd;
                if (use_shfl_lut) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        acc_out[i]      = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>(db & 0x0Fu)), asd, acc_out[i]);
                        acc_out[i + 16] = fmaf(__shfl_sync(0xFFFFFFFFu, my_fp4_lut, static_cast<int>((db >> 4) & 0x0Fu)), asd, acc_out[i + 16]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t db = dq_reg[i];
                        acc_out[i]      = fmaf(kDevFp4Lut[db & 0x0Fu], asd, acc_out[i]);
                        acc_out[i + 16] = fmaf(kDevFp4Lut[(db >> 4) & 0x0Fu], asd, acc_out[i + 16]);
                    }
                }
            }"""
    src_text = replace_once(src_text, old_t1_down, new_t1_down, "unit_gpu t1_fused down det i64")

    old_t1_emit = """    if (any_nonzero) {
        float* ob = d_out + static_cast<size_t>(pair_idx) * n_embd + b * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_out[i]);
    }"""
    new_t1_emit = """    if (any_nonzero) {
        const size_t pair_off = static_cast<size_t>(pair_idx) * n_embd + b * 32;
        if constexpr (kDetI64) {
            unsigned long long* ob64 = reinterpret_cast<unsigned long long*>(d_det_i64 + pair_off);
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob64[i], static_cast<unsigned long long>(acc_i64[i]));
        } else {
            float* ob = d_out + pair_off;
#pragma unroll
            for (int i = 0; i < 32; ++i) atomicAdd(&ob[i], acc_out[i]);
        }
    }"""
    src_text = replace_once(src_text, old_t1_emit, new_t1_emit, "unit_gpu t1_fused emit det i64")

    # 4. Thread det_i64_accum through dispatch_exact_scalar_units & dispatch_exact_unit_list
    src_text = replace_once(
        src_text,
        "    const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st, int& next_bank) {",
        "    const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st, int& next_bank, int64_t* det_i64_accum) {",
        "unit_gpu dispatch_exact_scalar_units sig",
    )
    old_sc_launch = """            kernel_mxfp4_residual_add_t1_fused<<<n_groups, cta_threads, 0, st>>>(
                s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                s.m_res_desc_bank[bank], m_t1_starts[bank], m_t1_counts[bank],
                s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk);
        } else {
            kernel_mxfp4_residual_add<<<static_cast<int>(chunk_u), cta_threads, 0, st>>>(
                s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                s.m_res_desc_bank[bank], s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk);
        }"""
    new_sc_launch = """            if (det_i64_accum != nullptr) {
                kernel_mxfp4_residual_add_t1_fused<true><<<n_groups, cta_threads, 0, st>>>(
                    s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                    s.m_res_desc_bank[bank], m_t1_starts[bank], m_t1_counts[bank],
                    s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk, det_i64_accum);
            } else {
                kernel_mxfp4_residual_add_t1_fused<false><<<n_groups, cta_threads, 0, st>>>(
                    s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                    s.m_res_desc_bank[bank], m_t1_starts[bank], m_t1_counts[bank],
                    s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk, nullptr);
            }
        } else {
            kernel_mxfp4_residual_add<<<static_cast<int>(chunk_u), cta_threads, 0, st>>>(
                s.d_res_bank[bank], exact_pool_base, exact_slot_stride_units,
                s.m_res_desc_bank[bank], s.m_sorted_pairs, x_chunk, s.n_embd, top_k, limit, out_chunk, det_i64_accum);
        }"""
    src_text = replace_once(src_text, old_sc_launch, new_sc_launch, "unit_gpu dispatch_exact_scalar_units launches")

    src_text = replace_once(
        src_text,
        "    bool x_fp8_ready, const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st, int& next_bank) {",
        "    bool x_fp8_ready, const float* x_chunk, int top_k, float limit, float* out_chunk, cudaStream_t st, int& next_bank, int64_t* det_i64_accum = nullptr) {",
        "unit_gpu dispatch_exact_unit_list sig",
    )
    src_text = replace_once(
        src_text,
        "    if (x_fp8_ready && s.tc_exact_enabled) {",
        "    if (x_fp8_ready && s.tc_exact_enabled && det_i64_accum == nullptr) {",
        "unit_gpu dispatch_exact_unit_list disable tc in det mode",
    )
    src_text = replace_once(
        src_text,
        """        dispatch_exact_scalar_units(s, fd, scalar_units, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                    x_chunk, top_k, limit, out_chunk, st, next_bank);
        return;
    }
#endif
    dispatch_exact_scalar_units(s, fd, units, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                x_chunk, top_k, limit, out_chunk, st, next_bank);""",
        """        dispatch_exact_scalar_units(s, fd, scalar_units, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                    x_chunk, top_k, limit, out_chunk, st, next_bank, det_i64_accum);
        return;
    }
#endif
    dispatch_exact_scalar_units(s, fd, units, needs_nvme_read, exact_pool_base, exact_slot_stride_units,
                                x_chunk, top_k, limit, out_chunk, st, next_bank, det_i64_accum);""",
        "unit_gpu dispatch_exact_unit_list forward det_i64",
    )

    # 5. Wire Q33.30 superaccumulator into full_exact_only (Track C M=-1) and m_corr > 0 (Track B M=256)
    old_full_init = """            V6_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd) * sizeof(float), st));
            bool x_fp8_ready = false;
#if KISN_V6_HAVE_FP8
            if (s.tc_exact_enabled && tc >= kTcExactMinPairs) {"""
    new_full_init = """            const size_t out_elems = static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd);
            V6_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, out_elems * sizeof(float), st));
            const bool use_det_i64 = kisn_unit_gpu_det_accum_enabled();
            int64_t* det_i64 = use_det_i64 ? ensure_det_i64_accum(s, out_elems, st) : nullptr;
            bool x_fp8_ready = false;
#if KISN_V6_HAVE_FP8
            if (!use_det_i64 && s.tc_exact_enabled && tc >= kTcExactMinPairs) {"""
    src_text = replace_once(src_text, old_full_init, new_full_init, "unit_gpu full_exact_only det_i64 init")

    for label, old_call, new_call in (
        (
            "full_exact hit_units",
            "                    dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_pool.d_base, s.n_ff,\n"
            "                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                    dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_pool.d_base, s.n_ff,\n"
            "                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
        (
            "full_exact unit_readonly",
            "                    dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_unit_pool.d_base, 0,\n"
            "                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                    dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_unit_pool.d_base, 0,\n"
            "                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
        (
            "full_exact miss batch_units",
            "                        dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_pool.d_base, s.n_ff,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                        dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_pool.d_base, s.n_ff,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
        (
            "full_exact stream_units",
            "                    dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_pool.d_base, s.n_ff,\n"
            "                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                    dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_pool.d_base, s.n_ff,\n"
            "                                             x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
    ):
        src_text = replace_once(src_text, old_call, new_call, f"unit_gpu {label}")

    old_full_sync = """                // この層の全 GPU 参照が完了してからキャッシュスロットのピン留めを解除する。
                sync_all_res_banks(s);"""
    new_full_sync = """                if (det_i64 != nullptr) {
                    const int grid_fin = static_cast<int>((out_elems + 255) / 256);
                    kernel_add_det_i64_to_f32<<<grid_fin, 256, 0, st>>>(det_i64, out_chunk, out_elems);
                }
                // この層の全 GPU 参照が完了してからキャッシュスロットのピン留めを解除する。
                sync_all_res_banks(s);"""
    src_text = replace_once(src_text, old_full_sync, new_full_sync, "unit_gpu full_exact_only finalize det_i64")

    old_hyb_init = """                if (m_corr > 0) {
                    bool x_fp8_ready = false;
#if KISN_V6_HAVE_FP8
                    if (s.tc_exact_enabled && tc >= kTcExactMinPairs) {"""
    new_hyb_init = """                if (m_corr > 0) {
                    const size_t out_elems = static_cast<size_t>(n_pairs) * static_cast<size_t>(s.n_embd);
                    const bool use_det_i64 = kisn_unit_gpu_det_accum_enabled();
                    int64_t* det_i64 = use_det_i64 ? ensure_det_i64_accum(s, out_elems, st) : nullptr;
                    bool x_fp8_ready = false;
#if KISN_V6_HAVE_FP8
                    if (!use_det_i64 && s.tc_exact_enabled && tc >= kTcExactMinPairs) {"""
    src_text = replace_once(src_text, old_hyb_init, new_hyb_init, "unit_gpu hybrid m_corr det_i64 init")

    for label, old_call, new_call in (
        (
            "hybrid unit_pool hit_units",
            "                        dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_unit_pool.d_base, 0,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                        dispatch_exact_unit_list(s, fd, hit_units, false, s.exact_unit_pool.d_base, 0,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
        (
            "hybrid unit_pool miss batch_units",
            "                                dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_unit_pool.d_base, 0,\n"
            "                                                         x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                                dispatch_exact_unit_list(s, fd, batch_units, false, s.exact_unit_pool.d_base, 0,\n"
            "                                                         x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
        (
            "hybrid unit_pool stream_units",
            "                            dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_unit_pool.d_base, 0,\n"
            "                                                     x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                            dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_unit_pool.d_base, 0,\n"
            "                                                     x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
        (
            "hybrid legacy cached_units",
            "                        dispatch_exact_unit_list(s, fd, cached_units, false, s.exact_pool.d_base, s.n_ff,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);\n"
            "                        dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_pool.d_base, s.n_ff,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank);",
            "                        dispatch_exact_unit_list(s, fd, cached_units, false, s.exact_pool.d_base, s.n_ff,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);\n"
            "                        dispatch_exact_unit_list(s, fd, stream_units, true, s.exact_pool.d_base, s.n_ff,\n"
            "                                                 x_fp8_ready, x_chunk, k, limit, out_chunk, st, next_bank, det_i64);",
        ),
    ):
        src_text = replace_once(src_text, old_call, new_call, f"unit_gpu {label}")

    old_hyb_sync1 = """                        sync_all_res_banks(s);
                        for (int32_t sl : unit_pinned) s.exact_unit_pool.pinned[sl] = 0;"""
    new_hyb_sync1 = """                        if (det_i64 != nullptr) {
                            const int grid_fin = static_cast<int>((out_elems + 255) / 256);
                            kernel_add_det_i64_to_f32<<<grid_fin, 256, 0, st>>>(det_i64, out_chunk, out_elems);
                        }
                        sync_all_res_banks(s);
                        for (int32_t sl : unit_pinned) s.exact_unit_pool.pinned[sl] = 0;"""
    src_text = replace_once(src_text, old_hyb_sync1, new_hyb_sync1, "unit_gpu hybrid unit_pool finalize det_i64")

    old_hyb_sync2 = """                        sync_all_res_banks(s);
                        for (int32_t sl : exact_pinned) s.exact_pool.pinned[sl] = 0;"""
    new_hyb_sync2 = """                        if (det_i64 != nullptr) {
                            const int grid_fin = static_cast<int>((out_elems + 255) / 256);
                            kernel_add_det_i64_to_f32<<<grid_fin, 256, 0, st>>>(det_i64, out_chunk, out_elems);
                        }
                        sync_all_res_banks(s);
                        for (int32_t sl : exact_pinned) s.exact_pool.pinned[sl] = 0;"""
    src_text = replace_once(src_text, old_hyb_sync2, new_hyb_sync2, "unit_gpu hybrid legacy finalize det_i64")

    # 6. Export opt-in 40-layer Oracle Hidden audit hooks (0 overhead when callback is nullptr)
    old_reset_end = """    s.stat_exact_unit_stream_fallbacks.store(0, std::memory_order_relaxed);
}"""
    new_reset_end = old_reset_end + """

extern "C" void kisn_h64vq_get_det_anomaly_counts(uint64_t* out_nonfinite, uint64_t* out_clamped);
extern "C" void kisn_h64vq_get_det_anomaly_counts(uint64_t* out_nonfinite, uint64_t* out_clamped) {
    unsigned long long vals[2] = {0ULL, 0ULL};
    cudaMemcpyFromSymbol(vals, kisn_v6::g_det_q30_anomalies, sizeof(vals));
    if (out_nonfinite) *out_nonfinite = static_cast<uint64_t>(vals[0]);
    if (out_clamped) *out_clamped = static_cast<uint64_t>(vals[1]);
}

extern "C" void kisn_h64vq_set_oracle_capture_cb(kisn_v6::kisn_oracle_capture_cb_t cb);
extern "C" void kisn_h64vq_set_oracle_capture_cb(kisn_v6::kisn_oracle_capture_cb_t cb) {
    kisn_v6::engine_state().oracle_capture_cb.store(cb, std::memory_order_release);
}

extern "C" void kisn_h64vq_eval_layer_oracle(
    int il, const float* h_x, const int32_t* h_ids,
    int n_tokens, int top_k, float limit, float* h_out);
extern "C" void kisn_h64vq_eval_layer_oracle(
    int il, const float* h_x, const int32_t* h_ids,
    int n_tokens, int top_k, float limit, float* h_out) {
    using namespace kisn_v6;
    auto& s = engine_state();
    ensure_initialized();
    const size_t x_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(s.n_embd) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k) * sizeof(int32_t);
    const size_t out_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k) * static_cast<size_t>(s.n_embd) * sizeof(float);
    float *d_x = nullptr, *d_out = nullptr;
    int32_t *d_ids = nullptr;
    V6_CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    V6_CUDA_CHECK(cudaMalloc(&d_ids, ids_bytes));
    V6_CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    V6_CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice));
    V6_CUDA_CHECK(cudaMemcpy(d_ids, h_ids, ids_bytes, cudaMemcpyHostToDevice));
    launch_layer_moe(il, d_x, d_ids, d_out, n_tokens, top_k, limit, 0);
    V6_CUDA_CHECK(cudaDeviceSynchronize());
    V6_CUDA_CHECK(cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_out);
}"""
    src_text = replace_once(src_text, old_reset_end, new_reset_end, "unit_gpu oracle audit C exports")

    old_launch_call = """    launch_layer_moe(il, static_cast<const float*>(x->data), static_cast<const int32_t*>(ids->data),
                     static_cast<float*>(dst->data), static_cast<int>(ids->ne[1]), static_cast<int>(ids->ne[0]), limit, st);"""
    new_launch_call = old_launch_call + """
    if (auto cb = s.oracle_capture_cb.load(std::memory_order_acquire); cb != nullptr) {
        cb(il, static_cast<const float*>(x->data), static_cast<const int32_t*>(ids->data),
           static_cast<const float*>(dst->data), static_cast<int>(ids->ne[1]),
           static_cast<int>(ids->ne[0]), limit, st);
    }"""
    src_text = replace_once(src_text, old_launch_call, new_launch_call, "unit_gpu ggml_cuda_unit_moe oracle capture hook")
    return src_text


def patch_deepseek41_engram(src_text: str) -> str:
    """Fix R841 Engram 2-way intra-batch set-collision silent overwrite bug."""
    # 1. Add <unordered_map> include
    anchor_inc = "#include <vector>\n"
    src_text = replace_once(
        src_text,
        anchor_inc,
        anchor_inc + "#include <unordered_map>\n",
        "deepseek41.cpp unordered_map include",
    )

    # 2. Add slot_pinned array to engram_direct_table & initialize it
    old_struct = """    std::vector<int32_t> tag;      // [n_sets * kEngramDirectWays]、-1 は空き
    std::vector<uint8_t> victim;   // [n_sets]、次に追い出す way (0 or 1)
    std::vector<uint8_t> data;     // [n_sets * kEngramDirectWays * row_bytes]"""
    new_struct = """    std::vector<int32_t> tag;         // [n_sets * kEngramDirectWays]、-1 は空き
    std::vector<uint8_t> victim;      // [n_sets]、次に追い出す way (0 or 1)
    std::vector<uint8_t> slot_pinned; // [n_sets * kEngramDirectWays]、同一バッチ内で参照中のスロットを追い出し禁止にする
    std::vector<uint8_t> data;        // [n_sets * kEngramDirectWays * row_bytes]"""
    src_text = replace_once(src_text, old_struct, new_struct, "deepseek41.cpp slot_pinned field")

    old_init = """    t.tag.assign(static_cast<size_t>(t.n_sets * kEngramDirectWays), -1);
    t.victim.assign(static_cast<size_t>(t.n_sets), 0);
    t.data.resize(static_cast<size_t>(t.n_sets * kEngramDirectWays * t.row_bytes));"""
    new_init = """    t.tag.assign(static_cast<size_t>(t.n_sets * kEngramDirectWays), -1);
    t.victim.assign(static_cast<size_t>(t.n_sets), 0);
    t.slot_pinned.assign(static_cast<size_t>(t.n_sets * kEngramDirectWays), 0);
    t.data.resize(static_cast<size_t>(t.n_sets * kEngramDirectWays * t.row_bytes));"""
    src_text = replace_once(src_text, old_init, new_init, "deepseek41.cpp slot_pinned init")

    # 3. Replace fetch_engram_rows_f32 Steps 1..4 with zero-collision pinned + overflow algorithm
    start_marker = "    out_f32.resize(n_req * static_cast<size_t>(key_len));\n    std::vector<const uint8_t *> row_ptrs(n_req, nullptr);"
    end_marker = "    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();"
    i0 = src_text.find(start_marker)
    i1 = src_text.find(end_marker)
    if i0 < 0 or i1 < 0 or i1 <= i0:
        raise RuntimeError("Failed to locate fetch_engram_rows_f32 body markers in deepseek41.cpp")

    fixed_body = """    out_f32.resize(n_req * static_cast<size_t>(key_len));

    // 日本語: V6.6 修正 — 2-way セット連想キャッシュの同一バッチ内 3-way+ 衝突による
    //         サイレント上書き破壊を根絶する。参照中スロットは必ず slot_pinned で保護し、
    //         両 way が既に使用中の 3 件目以降はキャッシュを追い出さず overflow_data へ退避する。
    //         overflow_data の再確保によるポインタ無効化を防ぐため、Step 1 ではインデックスのみ保持し、
    //         Step 2〜4 で実ポインタを解決する。
    struct req_loc {
        bool    is_overflow;
        int64_t slot;
    };
    struct miss_item {
        int32_t row_id;
        int64_t slot;
        bool    is_overflow;
    };
    std::vector<req_loc> req_locs(n_req);
    std::vector<miss_item> misses;
    misses.reserve(n_req);
    std::vector<int64_t> touched_slots;
    touched_slots.reserve(n_req);
    std::unordered_map<int32_t, int64_t> overflow_idx_of;
    int64_t n_overflow_rows = 0;

    // 1. キャッシュ参照（O(1)）・ピン留め・miss 収集（同一バッチ内の重複 row_id は 1 回だけ読む）
    for (size_t i = 0; i < n_req; ++i) {
        const int32_t rid = row_ids[i];
        GGML_ASSERT(rid >= 0 && rid < t.n_rows);
        const int64_t set = engram_set_index(rid, set_mask);
        const int64_t base_slot = set * kEngramDirectWays;
        int64_t hit_slot = -1;
        for (int w = 0; w < kEngramDirectWays; ++w) {
            if (t.tag[static_cast<size_t>(base_slot + w)] == rid) {
                hit_slot = base_slot + w;
                t.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - w);
                break;
            }
        }
        if (hit_slot >= 0) {
            if (t.slot_pinned[static_cast<size_t>(hit_slot)] == 0) {
                t.slot_pinned[static_cast<size_t>(hit_slot)] = 1;
                touched_slots.push_back(hit_slot);
            }
            req_locs[i] = { false, hit_slot };
            continue;
        }
        if (!overflow_idx_of.empty()) {
            const auto it = overflow_idx_of.find(rid);
            if (it != overflow_idx_of.end()) {
                req_locs[i] = { true, it->second };
                continue;
            }
        }
        // 未ピン留めの way を優先選択（まず victim、ダメなら相方 way）
        const uint8_t pref_w = t.victim[static_cast<size_t>(set)];
        int chosen_w = -1;
        if (t.slot_pinned[static_cast<size_t>(base_slot + pref_w)] == 0) {
            chosen_w = pref_w;
        } else if (t.slot_pinned[static_cast<size_t>(base_slot + (1 - pref_w))] == 0) {
            chosen_w = 1 - pref_w;
        }
        if (chosen_w >= 0) {
            t.victim[static_cast<size_t>(set)] = static_cast<uint8_t>(1 - chosen_w);
            const int64_t slot = base_slot + chosen_w;
            t.tag[static_cast<size_t>(slot)] = rid;
            t.slot_pinned[static_cast<size_t>(slot)] = 1;
            touched_slots.push_back(slot);
            req_locs[i] = { false, slot };
            misses.push_back({ rid, slot, false });
        } else {
            // 両 way とも同一バッチ内で参照中（3-way+ セット衝突）-> 退去せず専用 overflow へ逃がす
            const int64_t ov_slot = n_overflow_rows++;
            overflow_idx_of.emplace(rid, ov_slot);
            req_locs[i] = { true, ov_slot };
            misses.push_back({ rid, ov_slot, true });
        }
    }

    std::vector<uint8_t> overflow_data(static_cast<size_t>(n_overflow_rows * row_bytes));
    auto dst_ptr_for = [&](bool is_ov, int64_t slot) -> uint8_t * {
        return is_ov
            ? (overflow_data.data() + static_cast<size_t>(slot * row_bytes))
            : (t.data.data() + static_cast<size_t>(slot * row_bytes));
    };

    // 2. miss を一斉並列読み込み（O_DIRECT + io_uring）
    if (!misses.empty()) {
#if defined(__linux__)
        if (t.direct_io_ok && t.uring_ok) {
            size_t next = 0;
            size_t done = 0;
            const size_t total = misses.size();
            std::vector<int> free_buf;
            free_buf.reserve(kEngramDirectIoDepth);
            for (unsigned b = 0; b < kEngramDirectIoDepth; ++b) {
                free_buf.push_back(static_cast<int>(b));
            }
            struct inflight_entry {
                size_t  miss_idx;
                int64_t inner_off;
                int     expected_bytes;
            };
            std::vector<inflight_entry> inflight(kEngramDirectIoDepth);
            bool io_failed = false;

            while (done < total && !io_failed) {
                int queued = 0;
                while (next < total && !free_buf.empty()) {
                    const int bi = free_buf.back();
                    free_buf.pop_back();
                    const int64_t file_off = t.file_base + static_cast<int64_t>(misses[next].row_id) * row_bytes;
                    const int64_t abegin   = (file_off / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                    const int64_t aend     = ((file_off + row_bytes + kEngramDirectAlignBytes - 1) / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                    const int     read_len = static_cast<int>(aend - abegin);
                    GGML_ASSERT(static_cast<size_t>(read_len) <= kEngramDirectBufBytes);

                    struct io_uring_sqe * sqe = io_uring_get_sqe(&t.ring);
                    GGML_ASSERT(sqe != nullptr);
                    io_uring_prep_read(sqe, t.fd, t.rbuf[static_cast<size_t>(bi)], static_cast<unsigned>(read_len), abegin);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(bi));
                    inflight[static_cast<size_t>(bi)] = { next, file_off - abegin, read_len };
                    ++next;
                    ++queued;
                }
                if (queued > 0) {
                    const int sr = io_uring_submit(&t.ring);
                    if (sr < 0) {
                        io_failed = true;
                        break;
                    }
                }
                struct io_uring_cqe * cqe = nullptr;
                if (io_uring_wait_cqe(&t.ring, &cqe) < 0) {
                    io_failed = true;
                    break;
                }
                unsigned head = 0;
                unsigned n_cqe = 0;
                io_uring_for_each_cqe(&t.ring, head, cqe) {
                    const int bi = static_cast<int>(io_uring_cqe_get_data64(cqe));
                    const auto & ent = inflight[static_cast<size_t>(bi)];
                    if (cqe->res != ent.expected_bytes) {
                        io_failed = true;
                    } else {
                        const auto & m = misses[ent.miss_idx];
                        std::memcpy(dst_ptr_for(m.is_overflow, m.slot),
                                    static_cast<const uint8_t *>(t.rbuf[static_cast<size_t>(bi)]) + ent.inner_off,
                                    static_cast<size_t>(row_bytes));
                    }
                    free_buf.push_back(bi);
                    ++done;
                    ++n_cqe;
                }
                io_uring_cq_advance(&t.ring, n_cqe);
            }
            GGML_ASSERT(!io_failed && "R841: engram io_uring read failed");
        } else if (t.direct_io_ok) {
            void * tmp_buf = nullptr;
            GGML_ASSERT(posix_memalign(&tmp_buf, kEngramDirectAlignBytes, kEngramDirectBufBytes) == 0);
            for (const auto & m : misses) {
                const int64_t file_off = t.file_base + static_cast<int64_t>(m.row_id) * row_bytes;
                const int64_t abegin   = (file_off / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                const int64_t aend     = ((file_off + row_bytes + kEngramDirectAlignBytes - 1) / kEngramDirectAlignBytes) * kEngramDirectAlignBytes;
                const ssize_t got      = pread(t.fd, tmp_buf, static_cast<size_t>(aend - abegin), abegin);
                GGML_ASSERT(got == static_cast<ssize_t>(aend - abegin));
                std::memcpy(dst_ptr_for(m.is_overflow, m.slot),
                            static_cast<const uint8_t *>(tmp_buf) + (file_off - abegin),
                            static_cast<size_t>(row_bytes));
            }
            std::free(tmp_buf);
        } else
#endif
        {
            for (const auto & m : misses) {
                std::memcpy(dst_ptr_for(m.is_overflow, m.slot),
                            t.mmap_base + static_cast<size_t>(m.row_id) * static_cast<size_t>(row_bytes),
                            static_cast<size_t>(row_bytes));
            }
        }
    }

    // 3. opt-in ビット同一検証（LLAMA_ENGRAM_DIRECT_VERIFY=1 指定時）
    const int verify_budget = engram_direct_verify_budget();
    if (verify_budget > 0 && t.verified < verify_budget && t.mmap_base != nullptr) {
        for (size_t i = 0; i < n_req; ++i) {
            const uint8_t * got_ptr = dst_ptr_for(req_locs[i].is_overflow, req_locs[i].slot);
            const uint8_t * ref_ptr = t.mmap_base + static_cast<size_t>(row_ids[i]) * static_cast<size_t>(row_bytes);
            GGML_ASSERT(std::memcmp(got_ptr, ref_ptr, static_cast<size_t>(row_bytes)) == 0 &&
                        "R841: engram O_DIRECT bytes differ from mmap reference");
        }
        ++t.verified;
        if (t.verified == verify_budget) {
            std::fprintf(stderr, "R841 engram[%d]: byte-exact verification PASSED (%d calls, overflow_rows=%lld)\\n",
                         eg, t.verified, (long long) n_overflow_rows);
        }
    }

    // 4. F32 展開（ggml_get_rows の CPU 実装と同一の to_float を使用するためビット同一）
    const ggml_type_traits * traits = ggml_get_type_traits(t.dtype);
    for (size_t i = 0; i < n_req; ++i) {
        const uint8_t * got_ptr = dst_ptr_for(req_locs[i].is_overflow, req_locs[i].slot);
        float * dst = out_f32.data() + i * static_cast<size_t>(key_len);
        if (t.dtype == GGML_TYPE_F32) {
            std::memcpy(dst, got_ptr, static_cast<size_t>(key_len) * sizeof(float));
        } else {
            GGML_ASSERT(traits != nullptr && traits->to_float != nullptr);
            traits->to_float(got_ptr, dst, key_len);
        }
    }

    // 5. この呼び出しでピン留めしたスロットをすべて解除（O(n_req)）
    for (const int64_t sl : touched_slots) {
        t.slot_pinned[static_cast<size_t>(sl)] = 0;
    }

"""
    return src_text[:i0] + fixed_body + src_text[i1:]


def patch_llama_kv_cache_dsv4(src_text: str) -> str:
    """V6.6.1 Bug #5: Preserve prior rollback snapshot planes when d > n_seq_tokens.

    日本語:
      複数ステップの逐次 T=1 デコード後に `llama_memory_seq_rm` で過去位置へ巻き戻す際、
      `d > n_seq_tokens` のスナップショット面 (d=1..n_rs_seq) を Plane 0 から誤上書きせず、
      直前の有効スナップショット面 `prev_plane = min(n_rs_seq, rollback + (d - n_seq_tokens))`
      からシフト継承することで、128..32768 全 KV 境界での完全ビット一致を保証する。
    """
    return replace_once(
        src_text,
        """            for (uint32_t d = 1; d <= n_rs_seq; ++d) {
                const int64_t dst_plane = (int64_t) d*state_rows;
                const uint32_t prefix = d <= n_seq_tokens ? n_seq_tokens - d : 0;

                for (uint32_t r = 0; r < state_size; ++r) {
                    int32_t src = (int32_t) (stream_off + r);""",
        """            for (uint32_t d = 1; d <= n_rs_seq; ++d) {
                const int64_t dst_plane = (int64_t) d*state_rows;
                const bool from_ubatch = (d <= n_seq_tokens);
                const uint32_t prefix = from_ubatch ? (n_seq_tokens - d) : 0;
                const uint32_t prev_plane = from_ubatch
                    ? 0u
                    : std::min<uint32_t>(n_rs_seq, rollback + (d - n_seq_tokens));

                for (uint32_t r = 0; r < state_size; ++r) {
                    int32_t src = (int32_t) ((int64_t) prev_plane*state_rows + stream_off + r);""",
        "llama-kv-cache-dsv4.cpp Bug #5 multi-step snapshot shift",
    )


def apply_if_needed(path: Path, marker: str, patch_fn, dry_run: bool) -> str:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return "already_patched"
    patched = patch_fn(text)
    if not dry_run:
        path.write_text(patched, encoding="utf-8")
    return "would_patch" if dry_run else "patched"


def run_self_test() -> int:
    # Verify helper replacement semantics and Bug #5 DSV4 rollback plane shift transformation
    sample = "alpha\nbeta\ngamma\n"
    assert replace_once(sample, "beta", "BETA", "test") == "alpha\nBETA\ngamma\n"
    try:
        replace_once("a a", "a", "b", "dup_test")
        raise AssertionError("Expected duplicate failure")
    except RuntimeError:
        pass
    dsv4_stub = """            for (uint32_t d = 1; d <= n_rs_seq; ++d) {
                const int64_t dst_plane = (int64_t) d*state_rows;
                const uint32_t prefix = d <= n_seq_tokens ? n_seq_tokens - d : 0;

                for (uint32_t r = 0; r < state_size; ++r) {
                    int32_t src = (int32_t) (stream_off + r);
"""
    dsv4_patched = patch_llama_kv_cache_dsv4(dsv4_stub)
    assert "prev_plane" in dsv4_patched
    assert "rollback + (d - n_seq_tokens)" in dsv4_patched
    assert "(int64_t) prev_plane*state_rows + stream_off + r" in dsv4_patched
    print("[SELF-TEST] apply_v66_oracle_parity_fixes.py PASS (incl. Bug #5 DSV4 rollback shift)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply KISNnoichigeki V6.6 / V6.6.1 Oracle- & boundary-caught parity bug fixes.")
    ap.add_argument("--llama-src", type=Path, help="Path to llama.cpp source tree")
    ap.add_argument("--unit-gpu", type=Path, help="Optional path to unit_gpu_v651_dynamic_lru.cu (or compatible)")
    ap.add_argument("--dry-run", action="store_true", help="Verify all patch anchors without writing files")
    ap.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.llama_src and not args.unit_gpu:
        ap.error("Specify --llama-src, --unit-gpu, or --self-test")

    if args.llama_src:
        cuda_dir = args.llama_src / "ggml/src/ggml-cuda"
        targets = (
            (cuda_dir / "mmvf.cu", "kisn_exact_t1_match_mode", patch_mmvf),
            (cuda_dir / "mmvq.cu", "exact_t1_uniform", patch_mmvq),
            (cuda_dir / "ggml-cuda.cu", "kisn_exact_t1_match_mode", patch_ggml_cuda),
            (cuda_dir / "fattn.cu", "kisn_exact_t1_match_mode", patch_fattn),
            (cuda_dir / "fattn-common.cuh", "kisn_no_split_k", patch_fattn_common),
            (args.llama_src / "src/models/deepseek41.cpp", "slot_pinned", patch_deepseek41_engram),
            (args.llama_src / "src/llama-kv-cache-dsv4.cpp", "prev_plane", patch_llama_kv_cache_dsv4),
        )
        for path, marker, fn in targets:
            status = apply_if_needed(path, marker, fn, args.dry_run)
            print(f"[{status}] {path}")

    if args.unit_gpu:
        status = apply_if_needed(args.unit_gpu, "kDetFixedScale", patch_unit_gpu, args.dry_run)
        print(f"[{status}] {args.unit_gpu}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
