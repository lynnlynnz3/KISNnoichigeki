"""R845（GB10）：Router 重み（weights [1, n_used, T]）を GGML_OP_UNIT_MOE の src[2] として渡し、
expert ごとの重要度に応じた動的 M_demand 配分（LLAMA_UNIT_GPU_W_DEMAND=1）を可能にするパッチ。

責務：
  - ggml.h / ggml.c：ggml_unit_moe / ggml_unit_moe_begin にオプション引数 weights（src[2]）を追加。
  - llama-graph.cpp：build_moe_ffn 内の weights（ggml_cont で 2D 化）を unit_moe へ渡す。
  - LLAMA_UNIT_GPU_W_DEMAND 未指定時は従来通り全 expert 均一 M_demand。

使い方: python3 apply_r845_wdemand.py SRC_DIR
"""
import sys
from pathlib import Path

MARK = ".r845-wdemand-patched"

PATCHES = {
    "ggml/include/ggml.h": [
        (
            "    GGML_API struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit);\n"
            "    // R842: 2-phase split so shared expert GPU compute overlaps background SSD unit reads (phase 1 = begin, phase 2 = end)\n"
            "    GGML_API struct ggml_tensor * ggml_unit_moe_begin(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit);\n",
            "    GGML_API struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, struct ggml_tensor * weights, int il, float limit);\n"
            "    // R842 / R845: 2-phase split + optional router weights (src[2]) for dynamic per-expert M_demand\n"
            "    GGML_API struct ggml_tensor * ggml_unit_moe_begin(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, struct ggml_tensor * weights, int il, float limit);\n",
        ),
    ],
    "ggml/src/ggml.c": [
        (
            "static struct ggml_tensor * ggml_unit_moe_impl(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit, int phase) {\n"
            "    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(x) && ggml_is_contiguous(ids));\n"
            "    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x->ne[0], ids->ne[0], ids->ne[1]);\n"
            "    int32_t params[3] = { il, 0, phase };\n"
            "    memcpy(&params[1], &limit, sizeof(float));\n"
            "    ggml_set_op_params(result, params, sizeof(params));\n"
            "    result->op     = GGML_OP_UNIT_MOE;\n"
            "    result->src[0] = x;\n"
            "    result->src[1] = ids;\n"
            "    return result;\n"
            "}\n\n"
            "struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit) {\n"
            "    return ggml_unit_moe_impl(ctx, x, ids, il, limit, 0);\n"
            "}\n\n"
            "struct ggml_tensor * ggml_unit_moe_begin(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit) {\n"
            "    return ggml_unit_moe_impl(ctx, x, ids, il, limit, 1);\n"
            "}\n",
            "static struct ggml_tensor * ggml_unit_moe_impl(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, struct ggml_tensor * weights, int il, float limit, int phase) {\n"
            "    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(x) && ggml_is_contiguous(ids));\n"
            "    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x->ne[0], ids->ne[0], ids->ne[1]);\n"
            "    int32_t params[3] = { il, 0, phase };\n"
            "    memcpy(&params[1], &limit, sizeof(float));\n"
            "    ggml_set_op_params(result, params, sizeof(params));\n"
            "    result->op     = GGML_OP_UNIT_MOE;\n"
            "    result->src[0] = x;\n"
            "    result->src[1] = ids;\n"
            "    result->src[2] = weights;\n"
            "    return result;\n"
            "}\n\n"
            "struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, struct ggml_tensor * weights, int il, float limit) {\n"
            "    return ggml_unit_moe_impl(ctx, x, ids, weights, il, limit, 0);\n"
            "}\n\n"
            "struct ggml_tensor * ggml_unit_moe_begin(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, struct ggml_tensor * weights, int il, float limit) {\n"
            "    return ggml_unit_moe_impl(ctx, x, ids, weights, il, limit, 1);\n"
            "}\n",
        ),
    ],
    "src/llama-graph.cpp": [
        (
            "static ggml_tensor * llama_unit_stream_ffn(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, ggml_tensor * ids, ggml_tensor * shexp_overlap, int il, float limit) {\n"
            "    if (getenv(\"LLAMA_UNIT_GPU\") && il >= 0) {   // R822 / R842: all compute on the GPU, the CPU only reads units\n"
            "        static const bool gpu_prefill = getenv(\"LLAMA_UNIT_GPU_PREFILL\") != nullptr;\n"
            "        static const bool overlap_shexp = getenv(\"LLAMA_UNIT_GPU_OVERLAP_SHEXP\") != nullptr && atoi(getenv(\"LLAMA_UNIT_GPU_OVERLAP_SHEXP\")) != 0;\n"
            "        if (ids->ne[1] >= RULESET_PREFILL_MIN_TOKENS && !gpu_prefill) return nullptr;\n"
            "        ggml_tensor * x2d = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0], ids->ne[1]);\n"
            "        ggml_tensor * ids2d = ggml_cont(ctx, ids);\n"
            "        const float eff_limit = limit > 0.0f ? limit : INFINITY;\n"
            "        if (overlap_shexp && shexp_overlap != nullptr && gf != nullptr) {\n"
            "            // R842: BEGIN（lookup+pass0+非同期I/O起動）-> ffn_shexp（共有expert GPU計算）-> END（I/O待ち+pass1）の順を強制する\n"
            "            ggml_tensor * begin = ggml_unit_moe_begin(ctx, x2d, ids2d, il, eff_limit);\n"
            "            ggml_build_forward_expand(gf, begin);\n"
            "            ggml_build_forward_expand(gf, shexp_overlap);\n"
            "            return ggml_unit_moe_end(ctx, begin, shexp_overlap, il, eff_limit);\n"
            "        }\n"
            "        return ggml_unit_moe(ctx, x2d, ids2d, il, eff_limit);\n"
            "    }\n",
            "static ggml_tensor * llama_unit_stream_ffn(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor * shexp_overlap, int il, float limit) {\n"
            "    if (getenv(\"LLAMA_UNIT_GPU\") && il >= 0) {   // R822 / R842 / R845: all compute on the GPU, the CPU only reads units\n"
            "        static const bool gpu_prefill = getenv(\"LLAMA_UNIT_GPU_PREFILL\") != nullptr;\n"
            "        static const bool overlap_shexp = getenv(\"LLAMA_UNIT_GPU_OVERLAP_SHEXP\") != nullptr && atoi(getenv(\"LLAMA_UNIT_GPU_OVERLAP_SHEXP\")) != 0;\n"
            "        if (ids->ne[1] >= RULESET_PREFILL_MIN_TOKENS && !gpu_prefill) return nullptr;\n"
            "        ggml_tensor * x2d = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0], ids->ne[1]);\n"
            "        ggml_tensor * ids2d = ggml_cont(ctx, ids);\n"
            "        ggml_tensor * w2d = (weights != nullptr) ? ggml_reshape_2d(ctx, ggml_cont(ctx, weights), ids->ne[0], ids->ne[1]) : nullptr;\n"
            "        const float eff_limit = limit > 0.0f ? limit : INFINITY;\n"
            "        if (overlap_shexp && shexp_overlap != nullptr && gf != nullptr) {\n"
            "            // R842: BEGIN（lookup+pass0+非同期I/O起動）-> ffn_shexp（共有expert GPU計算）-> END（I/O待ち+pass1）の順を強制する\n"
            "            ggml_tensor * begin = ggml_unit_moe_begin(ctx, x2d, ids2d, w2d, il, eff_limit);\n"
            "            ggml_build_forward_expand(gf, begin);\n"
            "            ggml_build_forward_expand(gf, shexp_overlap);\n"
            "            return ggml_unit_moe_end(ctx, begin, shexp_overlap, il, eff_limit);\n"
            "        }\n"
            "        return ggml_unit_moe(ctx, x2d, ids2d, w2d, il, eff_limit);\n"
            "    }\n",
        ),
        (
            "    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, current_shexp_overlap, il,\n"
            "                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801 / R842\n",
            "    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, weights, current_shexp_overlap, il,\n"
            "                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801 / R842 / R845\n",
        ),
    ],
}


def main():
    src = Path(sys.argv[1])
    mark = src / MARK
    if mark.exists():
        print("already patched (R845 wdemand)")
        return
    for rel, edits in PATCHES.items():
        p = src / rel
        text = p.read_text()
        for old, new in edits:
            cnt = text.count(old)
            assert cnt == 1, f"{rel}: expected 1 match, got {cnt} for:\n{old[:120]}"
            text = text.replace(old, new, 1)
        p.write_text(text)
        print("patched", p)
    mark.write_text("r845-wdemand\n")


if __name__ == "__main__":
    main()
