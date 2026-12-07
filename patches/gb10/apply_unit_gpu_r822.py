"""R822: R803 の source（R801 の CPU の unit streaming まで）に、GPU だけで計算する unit streaming の op（GGML_OP_UNIT_MOE）を足す。
  ggml.h / ggml.c : GGML_OP_UNIT_MOE と ggml_unit_moe(x, ids, il, limit)（出力 [n_embd, n_used, T]、op_params = il, limit）
  ggml-cpu        : この op は CPU では扱わない（supports_op で false）
  ggml-cuda       : unit-gpu-r822.cu（scripts/unit_gpu_r822.cu の写し）で計算。CUDA Graph には入れない（層ごとに同期するため）
  llama-graph.cpp : LLAMA_UNIT_GPU があれば、R801 の差し込み口（llama_unit_stream_ffn）で ggml_unit_moe を返す
                    （問いの読み込みは LLAMA_UNIT_GPU_PREFILL のときだけ。無ければ元の経路）
使い方: python3 apply_unit_gpu_r822.py SRC_DIR スクリプトのdir
"""
import shutil
import sys
from pathlib import Path

MARK = ".r822-patched"
OP_COUNT_OLD, OP_COUNT_NEW = 101, 102

PATCHES = {
    "ggml/include/ggml.h": [
        ("        GGML_OP_GLU,\n\n        GGML_OP_COUNT,\n",
         "        GGML_OP_GLU,\n\n        GGML_OP_UNIT_MOE,   // R822\n\n        GGML_OP_COUNT,\n"),
        ("    GGML_API struct ggml_tensor * ggml_custom_4d(\n",
         "    // R822: routed experts computed unit by unit on the GPU, reading units from the SSD (x [n_embd, T], ids [n_used, T] -> [n_embd, n_used, T])\n"
         "    GGML_API struct ggml_tensor * ggml_unit_moe(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * ids, int il, float limit);\n\n"
         "    GGML_API struct ggml_tensor * ggml_custom_4d(\n"),
    ],
    "ggml/src/ggml.c": [
        ("    \"GLU\",\n};\n\nstatic_assert(GGML_OP_COUNT == 101, \"GGML_OP_COUNT != 101\");\n",
         "    \"GLU\",\n\n    \"UNIT_MOE\",\n};\n\nstatic_assert(GGML_OP_COUNT == 102, \"GGML_OP_COUNT != 102\");\n"),
        ("    \"glu(x)\",\n};\n\nstatic_assert(GGML_OP_COUNT == 101, \"GGML_OP_COUNT != 101\");\n",
         "    \"glu(x)\",\n\n    \"unit_moe(x)\",\n};\n\nstatic_assert(GGML_OP_COUNT == 102, \"GGML_OP_COUNT != 102\");\n"),
        ("struct ggml_tensor * ggml_custom_4d(\n",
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
         "}\n\n"
         "struct ggml_tensor * ggml_custom_4d(\n"),
    ],
    "ggml/src/ggml-cpu/ggml-cpu.cpp": [
        ("    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {\n        return true;\n    }\n",
         "    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {\n        return true;\n    }\n\n"
         "    if (op->op == GGML_OP_UNIT_MOE) {\n        return false;   // R822: GPU only\n    }\n"),
    ],
    "ggml/src/ggml-cuda/ggml-cuda.cu": [
        ("#include \"ggml-cuda/upscale.cuh\"\n", "#include \"ggml-cuda/upscale.cuh\"\n#include \"ggml-cuda/unit-gpu-r822.cuh\"   // R822\n"),
        ("            }\n            break;\n        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(dst)) {\n",
         "            }\n            break;\n        case GGML_OP_UNIT_MOE:   // R822\n            ggml_cuda_unit_moe(ctx, dst);\n            break;\n"
         "        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(dst)) {\n"),
        ("            }\n            break;\n        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(op)) {\n",
         "            }\n            break;\n        case GGML_OP_UNIT_MOE:   // R822\n            return true;\n"
         "        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(op)) {\n"),
        ("        ggml_tensor * node = cgraph->nodes[i];\n\n        if (ggml_cuda_is_view_or_noop(node)) {\n            continue;\n        }\n\n        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n",
         "        ggml_tensor * node = cgraph->nodes[i];\n\n        if (ggml_cuda_is_view_or_noop(node)) {\n            continue;\n        }\n\n"
         "        if (node->op == GGML_OP_UNIT_MOE) {   // R822: synchronizes the stream to read the misses\n            use_cuda_graph = false;\n            break;\n        }\n\n"
         "        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n"),
    ],
    "src/llama-graph.cpp": [
        ("static ggml_tensor * llama_unit_stream_ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ids, int il, float limit) {\n",
         "static ggml_tensor * llama_unit_stream_ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ids, int il, float limit) {\n"
         "    if (getenv(\"LLAMA_UNIT_GPU\") && il >= 0) {   // R822: all compute on the GPU, the CPU only reads units\n"
         "        static const bool gpu_prefill = getenv(\"LLAMA_UNIT_GPU_PREFILL\") != nullptr;\n"
         "        if (ids->ne[1] >= RULESET_PREFILL_MIN_TOKENS && !gpu_prefill) return nullptr;\n"
         "        return ggml_unit_moe(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0], ids->ne[1]), ggml_cont(ctx, ids), il, limit > 0.0f ? limit : INFINITY);\n"
         "    }\n"),
    ],
}


def main():
    src, scripts = Path(sys.argv[1]), Path(sys.argv[2])
    if (src / MARK).exists():
        print("already patched")
        return
    cuda = src / "ggml/src/ggml-cuda"
    shutil.copy(scripts / "unit_gpu_r822.cu", cuda / "unit-gpu-r822.cu")
    (cuda / "unit-gpu-r822.cuh").write_text(
        "// R822: unit-streamed routed experts, all compute on the GPU (see unit-gpu-r822.cu)\n#pragma once\n#include \"common.cuh\"\n\n"
        "void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);\n")
    for rel, edits in PATCHES.items():
        path = src / rel
        text = path.read_text()
        for old, new in edits:
            n = text.count(old)
            if n != 1:
                raise SystemExit(f"{rel}: anchor found {n} times: {old[:70]!r}")
            text = text.replace(old, new, 1)
        path.write_text(text)
    (src / MARK).write_text("R822\n")
    print("patched")


if __name__ == "__main__":
    main()
