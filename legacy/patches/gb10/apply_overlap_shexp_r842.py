"""R842（GB10）：GGML_OP_UNIT_MOE を 2 フェーズ（begin / end）に分割し、
共有 expert（ffn_shexp）の GPU 計算と FFN ユニットの SSD 読み込みを並列に重ねる
opt-in パス（LLAMA_UNIT_GPU_OVERLAP_SHEXP=1）を追加するパッチ。

責務：
  - ggml.h / ggml.c：ggml_unit_moe_begin（phase=1）および ggml_unit_moe_end（phase=2）を追加。
    既存の ggml_unit_moe（phase=0）はそのまま維持。
  - llama-graph.h / llama-graph.cpp：moe_shexp_overlap_scope を追加し、
    LLAMA_UNIT_GPU_OVERLAP_SHEXP=1 のとき UNIT_MOE_BEGIN -> ffn_shexp -> UNIT_MOE_END の順で
    計算グラフへ展開する。
  - deepseek41.cpp：ffn_shexp ノードを先に構築して moe_shexp_overlap_scope で build_moe_ffn へ渡す。

扱わないこと：
  - LLAMA_UNIT_GPU_OVERLAP_SHEXP 未指定時の挙動変更（従来と完全同一）。
  - モデル重みや数値定義の変更（共有 expert と routed expert は入力 cur から独立であり、順序入れ替えによる数値変化なし）。

使い方: python3 apply_overlap_shexp_r842.py SRC_DIR
"""
import sys
from pathlib import Path

MARK = ".r842-overlap-patched"

PATCHES = {
    "ggml/include/ggml.h": [
        (
            "    // R822: routed experts computed unit by unit on the GPU, reading units from the SSD (x [n_embd, T], ids [n_used, T] -> [n_embd, n_used, T])\n"
            "    GGML_API struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit);\n",
            "    // R822 / R842: routed experts computed unit by unit on the GPU, reading units from the SSD (x [n_embd, T], ids [n_used, T] -> [n_embd, n_used, T])\n"
            "    GGML_API struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit);\n"
            "    // R842: 2-phase split so shared expert GPU compute overlaps background SSD unit reads (phase 1 = begin, phase 2 = end)\n"
            "    GGML_API struct ggml_tensor * ggml_unit_moe_begin(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit);\n"
            "    GGML_API struct ggml_tensor * ggml_unit_moe_end(struct ggml_context * ctx, struct ggml_tensor * begin_out, struct ggml_tensor * shexp_dep, int il, float limit);\n",
        ),
    ],
    "ggml/src/ggml.c": [
        (
            "// R822\n"
            "struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit) {\n"
            "    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(x) && ggml_is_contiguous(ids));\n"
            "    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x->ne[0], ids->ne[0], ids->ne[1]);\n"
            "    int32_t params[2] = { il, 0 };\n"
            "    memcpy(&params[1], &limit, sizeof(float));\n"
            "    ggml_set_op_params(result, params, sizeof(params));\n"
            "    result->op     = GGML_OP_UNIT_MOE;\n"
            "    result->src[0] = x;\n"
            "    result->src[1] = ids;\n"
            "    return result;\n"
            "}\n",
            "// R822 / R842: op_params[2] = phase (0: oneshot, 1: begin + async I/O kick, 2: wait I/O + pass 1)\n"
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
            "}\n\n"
            "struct ggml_tensor * ggml_unit_moe_end(struct ggml_context * ctx, struct ggml_tensor * begin_out, struct ggml_tensor * shexp_dep, int il, float limit) {\n"
            "    GGML_ASSERT(begin_out->type == GGML_TYPE_F32 && shexp_dep != NULL);\n"
            "    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, begin_out->ne[0], begin_out->ne[1], begin_out->ne[2]);\n"
            "    int32_t params[3] = { il, 0, 2 };\n"
            "    memcpy(&params[1], &limit, sizeof(float));\n"
            "    ggml_set_op_params(result, params, sizeof(params));\n"
            "    result->op     = GGML_OP_UNIT_MOE;\n"
            "    result->src[0] = begin_out;\n"
            "    result->src[1] = shexp_dep;\n"
            "    return result;\n"
            "}\n",
        ),
    ],
    "src/llama-graph.h": [
        (
            "    static thread_local const moe_expert_split * current_expert_split;\n"
            "    struct moe_expert_split_scope {\n"
            "        explicit moe_expert_split_scope(const moe_expert_split * split) { current_expert_split = split; }\n"
            "        ~moe_expert_split_scope() { current_expert_split = nullptr; }\n"
            "    };\n",
            "    static thread_local const moe_expert_split * current_expert_split;\n"
            "    struct moe_expert_split_scope {\n"
            "        explicit moe_expert_split_scope(const moe_expert_split * split) { current_expert_split = split; }\n"
            "        ~moe_expert_split_scope() { current_expert_split = nullptr; }\n"
            "    };\n\n"
            "    // R842: 共有 expert テンソルを build_moe_ffn へ渡し、UNIT_MOE_BEGIN と UNIT_MOE_END の間に展開して I/O と重ねる\n"
            "    static thread_local ggml_tensor * current_shexp_overlap;\n"
            "    struct moe_shexp_overlap_scope {\n"
            "        explicit moe_shexp_overlap_scope(ggml_tensor * shexp) { current_shexp_overlap = shexp; }\n"
            "        ~moe_shexp_overlap_scope() { current_shexp_overlap = nullptr; }\n"
            "    };\n",
        ),
    ],
    "src/llama-graph.cpp": [
        (
            "static ggml_tensor * llama_unit_stream_ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ids, int il, float limit) {\n"
            "    if (getenv(\"LLAMA_UNIT_GPU\") && il >= 0) {   // R822: all compute on the GPU, the CPU only reads units\n"
            "        static const bool gpu_prefill = getenv(\"LLAMA_UNIT_GPU_PREFILL\") != nullptr;\n"
            "        if (ids->ne[1] >= RULESET_PREFILL_MIN_TOKENS && !gpu_prefill) return nullptr;\n"
            "        return ggml_unit_moe(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0], ids->ne[1]), ggml_cont(ctx, ids), il, limit > 0.0f ? limit : INFINITY);\n"
            "    }\n",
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
        ),
        (
            "    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, cur, selected_experts, il,\n"
            "                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801\n",
            "    ggml_tensor * r801_out = llama_unit_stream_ffn(ctx0, gf, cur, selected_experts, current_shexp_overlap, il,\n"
            "                                                    il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f);   // R801 / R842\n",
        ),
        (
            "thread_local const llm_graph_context::moe_expert_split * llm_graph_context::current_expert_split = nullptr;   // R755\n",
            "thread_local const llm_graph_context::moe_expert_split * llm_graph_context::current_expert_split = nullptr;   // R755\n"
            "thread_local ggml_tensor * llm_graph_context::current_shexp_overlap = nullptr;                                // R842\n",
        ),
    ],
    "src/models/deepseek41.cpp": [
        (
            "        // R755: the split GGUF computes cold experts separately (see build_moe_ffn)\n"
            "        const llm_graph_context::moe_expert_split expert_split = {\n"
            "            layer.ffn_hot_map, layer.ffn_cold_map, layer.ffn_up_exps_cold, layer.ffn_gate_exps_cold, layer.ffn_down_exps_cold };\n"
            "        const llm_graph_context::moe_expert_split_scope split_scope(layer.ffn_cold_map ? &expert_split : nullptr);\n"
            "        ggml_tensor * moe_out = build_moe_ffn(cur,\n"
            "                layer.ffn_gate_inp,\n"
            "                layer.ffn_up_exps,\n"
            "                layer.ffn_gate_exps,\n"
            "                layer.ffn_down_exps,\n"
            "                exp_probs_b,\n"
            "                n_expert, hparams.n_expert_used(),\n"
            "                LLM_FFN_SILU, hparams.expert_weights_norm,\n"
            "                hparams.expert_weights_scale,\n"
            "                (llama_expert_gating_func_type) hparams.expert_gating_func,\n"
            "                il);\n"
            "        cb(moe_out, \"ffn_moe_out\", il);\n"
            "\n"
            "        ggml_tensor * ffn_shexp = build_ffn(cur,\n"
            "                layer.ffn_up_shexp, nullptr, nullptr,\n"
            "                layer.ffn_gate_shexp, nullptr, nullptr,\n"
            "                layer.ffn_down_shexp, nullptr, nullptr,\n"
            "                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);\n"
            "        cb(ffn_shexp, \"ffn_shexp\", il);\n",
            "        // R842: 共有 expert ノードを先に DAG 構築しておき、LLAMA_UNIT_GPU_OVERLAP_SHEXP=1 のときは\n"
            "        // build_moe_ffn 内の UNIT_MOE_BEGIN と UNIT_MOE_END の間に展開して SSD 読み込みと重ねる。\n"
            "        ggml_tensor * ffn_shexp = build_ffn(cur,\n"
            "                layer.ffn_up_shexp, nullptr, nullptr,\n"
            "                layer.ffn_gate_shexp, nullptr, nullptr,\n"
            "                layer.ffn_down_shexp, nullptr, nullptr,\n"
            "                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);\n"
            "        cb(ffn_shexp, \"ffn_shexp\", il);\n"
            "\n"
            "        // R755: the split GGUF computes cold experts separately (see build_moe_ffn)\n"
            "        const llm_graph_context::moe_expert_split expert_split = {\n"
            "            layer.ffn_hot_map, layer.ffn_cold_map, layer.ffn_up_exps_cold, layer.ffn_gate_exps_cold, layer.ffn_down_exps_cold };\n"
            "        const llm_graph_context::moe_expert_split_scope split_scope(layer.ffn_cold_map ? &expert_split : nullptr);\n"
            "        const llm_graph_context::moe_shexp_overlap_scope shexp_scope(ffn_shexp);\n"
            "        ggml_tensor * moe_out = build_moe_ffn(cur,\n"
            "                layer.ffn_gate_inp,\n"
            "                layer.ffn_up_exps,\n"
            "                layer.ffn_gate_exps,\n"
            "                layer.ffn_down_exps,\n"
            "                exp_probs_b,\n"
            "                n_expert, hparams.n_expert_used(),\n"
            "                LLM_FFN_SILU, hparams.expert_weights_norm,\n"
            "                hparams.expert_weights_scale,\n"
            "                (llama_expert_gating_func_type) hparams.expert_gating_func,\n"
            "                il);\n"
            "        cb(moe_out, \"ffn_moe_out\", il);\n",
        ),
    ],
}


def main():
    src = Path(sys.argv[1])
    mark = src / MARK
    if mark.exists():
        print("already patched (R842 overlap)")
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
    mark.write_text("r842-overlap\n")


if __name__ == "__main__":
    main()
