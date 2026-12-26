#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
===============================================================================
KISNnoichigeki V8 — Upstream llama.cpp Patcher for NemoChonk-Flash-422B-A24B
===============================================================================
責務 (Responsibility):
  - 最新公式 ggml-org/llama.cpp へ最小限のオプトイン経路 (KISN_V8_NEMOCHONK=1)
    を適用し、NemoChonk-Flash-422B (Mistral 5 Flash) の 36 インターリーブ MoE 層
    (200.81 GiB 公式 MXFP4) をローカル NVMe O_DIRECT または 100GbE/200GbE
    RoCEv2 経由で 100% 無劣化実行できるようにする。
  - KISN_V8_NEMOCHONK 未設定時・および MTP 層 (il >= n_layer) や他アーキテクチャ
    (NemoChonk-Nano-95B 等) には一切影響しない（ゼロ回帰）。
  - 同時に conversion/nemochonk.py に KISN_SPINE_ONLY=1 オプションを追加し、
    Spine-only GGUF (~22 GiB Q8_0 / ~14 GiB Q4_K_M) の高速生成を可能にする。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] expected 1 match, found {cnt}")
    return text.replace(old, new, 1)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: patch_llama_nemochonk_v8.py <llama_cpp_root> <v8_src_dir>", file=sys.stderr)
        raise SystemExit(1)

    root = Path(sys.argv[1]).resolve()
    src_dir = Path(sys.argv[2]).resolve()

    # 0. Copy V8 NemoChonk CUDA engine + RoCEv2 client header into ggml/src/ggml-cuda/
    cuda_dir = root / "ggml/src/ggml-cuda"
    shutil.copy2(src_dir / "kisn_v8_nemochonk_moe.cu", cuda_dir / "kisn_v8_nemochonk_moe.cu")
    shutil.copy2(src_dir / "kisn_v8_roce_pack_client.hpp", cuda_dir / "kisn_v8_roce_pack_client.hpp")
    (cuda_dir / "kisn_v8_nemochonk_moe.cuh").write_text(
        "#pragma once\n#include \"common-context.cuh\"\n#include \"ggml.h\"\n"
        "void ggml_cuda_op_kisn_v8_nemochonk_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);\n",
        encoding="utf-8",
    )

    # 1. ggml/include/ggml.h: add GGML_OP_KISN_V8_NEMOCHONK_MOE + declaration
    p = root / "ggml/include/ggml.h"
    t = p.read_text(encoding="utf-8")
    if "GGML_OP_KISN_V8_NEMOCHONK_MOE" not in t:
        t = replace_once(
            t,
            "        GGML_OP_SIGMOID_BACK,\n\n        GGML_OP_COUNT,",
            "        GGML_OP_SIGMOID_BACK,\n        GGML_OP_KISN_V8_NEMOCHONK_MOE,\n\n        GGML_OP_COUNT,",
            "ggml.h enum",
        )
        t = replace_once(
            t,
            "    GGML_API struct ggml_tensor * ggml_dsv4_hc_comb(",
            "    GGML_API struct ggml_tensor * ggml_kisn_v8_nemochonk_moe(\n"
            "            struct ggml_context * ctx,\n"
            "            struct ggml_tensor  * latent,\n"
            "            struct ggml_tensor  * ids,\n"
            "            struct ggml_tensor  * weights,\n"
            "            int32_t               il,\n"
            "            int32_t               n_ff_exp,\n"
            "            int32_t               n_expert,\n"
            "            float                 relu_clamp);\n\n"
            "    GGML_API struct ggml_tensor * ggml_dsv4_hc_comb(",
            "ggml.h decl",
        )
        p.write_text(t, encoding="utf-8")

    # 2. ggml/src/ggml.c: name, symbol, static_assert, implementation
    p = root / "ggml/src/ggml.c"
    t = p.read_text(encoding="utf-8")
    if "GGML_OP_KISN_V8_NEMOCHONK_MOE" not in t:
        t = replace_once(
            t,
            '    "SIGMOID_BACK",\n};\n\nstatic_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT != 101");',
            '    "SIGMOID_BACK",\n    "KISN_V8_NEMOCHONK_MOE",\n};\n\nstatic_assert(GGML_OP_COUNT == 102, "GGML_OP_COUNT != 102");',
            "ggml.c GGML_OP_NAME",
        )
        t = replace_once(
            t,
            '    "sigmoid_back(x)",\n};\n\nstatic_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT != 101");',
            '    "sigmoid_back(x)",\n    "kisn_v8_nemochonk_moe(x)",\n};\n\nstatic_assert(GGML_OP_COUNT == 102, "GGML_OP_COUNT != 102");',
            "ggml.c GGML_OP_SYMBOL",
        )
        t = replace_once(
            t,
            "struct ggml_tensor * ggml_dsv4_hc_comb(",
            "struct ggml_tensor * ggml_kisn_v8_nemochonk_moe(\n"
            "        struct ggml_context * ctx,\n"
            "        struct ggml_tensor  * latent,\n"
            "        struct ggml_tensor  * ids,\n"
            "        struct ggml_tensor  * weights,\n"
            "        int32_t               il,\n"
            "        int32_t               n_ff_exp,\n"
            "        int32_t               n_expert,\n"
            "        float                 relu_clamp) {\n"
            "    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent->ne[0], latent->ne[1]);\n"
            "    ggml_set_op_params_i32(result, 0, il);\n"
            "    ggml_set_op_params_i32(result, 1, n_ff_exp);\n"
            "    ggml_set_op_params_i32(result, 2, n_expert);\n"
            "    ggml_set_op_params_f32(result, 3, relu_clamp);\n"
            "    result->op     = GGML_OP_KISN_V8_NEMOCHONK_MOE;\n"
            "    result->src[0] = latent;\n"
            "    result->src[1] = ids;\n"
            "    result->src[2] = weights;\n"
            "    return result;\n"
            "}\n\n"
            "struct ggml_tensor * ggml_dsv4_hc_comb(",
            "ggml.c impl",
        )
        p.write_text(t, encoding="utf-8")

    # 3. ggml/src/ggml-cpu/ggml-cpu.c: abort cleanly if mistakenly routed to CPU
    p = root / "ggml/src/ggml-cpu/ggml-cpu.c"
    t = p.read_text(encoding="utf-8")
    if "GGML_OP_KISN_V8_NEMOCHONK_MOE" not in t:
        t = replace_once(
            t,
            "        case GGML_OP_DSV4_HC_COMB:\n            {\n                ggml_compute_forward_dsv4_hc_comb(params, tensor);\n            } break;",
            "        case GGML_OP_DSV4_HC_COMB:\n            {\n                ggml_compute_forward_dsv4_hc_comb(params, tensor);\n            } break;\n"
            "        case GGML_OP_KISN_V8_NEMOCHONK_MOE:\n            {\n                GGML_ABORT(\"GGML_OP_KISN_V8_NEMOCHONK_MOE requires CUDA backend\");\n            } break;",
            "ggml-cpu.c forward",
        )
        t = replace_once(
            t,
            "        case GGML_OP_GATED_DELTA_NET:\n        case GGML_OP_DSV4_HC_COMB:",
            "        case GGML_OP_GATED_DELTA_NET:\n        case GGML_OP_KISN_V8_NEMOCHONK_MOE:\n        case GGML_OP_DSV4_HC_COMB:",
            "ggml-cpu.c n_tasks",
        )
        p.write_text(t, encoding="utf-8")

    # 4. ggml/src/ggml-backend-meta.cpp
    p = root / "ggml/src/ggml-backend-meta.cpp"
    t = p.read_text(encoding="utf-8")
    if "GGML_OP_KISN_V8_NEMOCHONK_MOE" not in t:
        t = replace_once(
            t,
            "            case GGML_OP_DSV4_HC_COMB:",
            "            case GGML_OP_KISN_V8_NEMOCHONK_MOE:\n            case GGML_OP_DSV4_HC_COMB:",
            "ggml-backend-meta.cpp",
        )
        p.write_text(t, encoding="utf-8")

    # 5. ggml/src/ggml-cuda/ggml-cuda.cu & CMakeLists.txt
    p = root / "ggml/src/ggml-cuda/ggml-cuda.cu"
    t = p.read_text(encoding="utf-8")
    if "GGML_OP_KISN_V8_NEMOCHONK_MOE" not in t:
        t = replace_once(
            t,
            '#include "ggml-cuda/dsv4-hc.cuh"',
            '#include "ggml-cuda/dsv4-hc.cuh"\n#include "ggml-cuda/kisn_v8_nemochonk_moe.cuh"',
            "ggml-cuda.cu include",
        )
        t = replace_once(
            t,
            "        case GGML_OP_DSV4_HC_COMB:\n            ggml_cuda_op_dsv4_hc_comb(ctx, dst);\n            break;",
            "        case GGML_OP_DSV4_HC_COMB:\n            ggml_cuda_op_dsv4_hc_comb(ctx, dst);\n            break;\n"
            "        case GGML_OP_KISN_V8_NEMOCHONK_MOE:\n            ggml_cuda_op_kisn_v8_nemochonk_moe(ctx, dst);\n            break;",
            "ggml-cuda.cu dispatch",
        )
        t = replace_once(
            t,
            "        case GGML_OP_GATED_DELTA_NET:\n            return ggml_are_same_stride(op->src[0], op->src[1]);\n        case GGML_OP_DSV4_HC_COMB:",
            "        case GGML_OP_GATED_DELTA_NET:\n            return ggml_are_same_stride(op->src[0], op->src[1]);\n"
            "        case GGML_OP_KISN_V8_NEMOCHONK_MOE:\n"
            "            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 &&\n"
            "                   op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;\n"
            "        case GGML_OP_DSV4_HC_COMB:",
            "ggml-cuda.cu supports_op",
        )
        p.write_text(t, encoding="utf-8")

    p = root / "ggml/src/ggml-cuda/CMakeLists.txt"
    t = p.read_text(encoding="utf-8")
    if "KISN_V8_HAVE_ROCE" not in t:
        t = replace_once(
            t,
            "target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})",
            "target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})\n"
            "find_library(KISN_IBVERBS_LIB ibverbs)\n"
            "if (KISN_IBVERBS_LIB)\n"
            "    message(STATUS \"[KISN-V8] Enabling Zero-Sudo 100G/200G RoCEv2 support (${KISN_IBVERBS_LIB})\")\n"
            "    target_compile_definitions(ggml-cuda PRIVATE KISN_V8_HAVE_ROCE=1)\n"
            "    target_link_libraries(ggml-cuda PRIVATE ${KISN_IBVERBS_LIB})\n"
            "endif()",
            "ggml-cuda CMakeLists ibverbs",
        )
        p.write_text(t, encoding="utf-8")

    # 6. src/models/nemochonk.cpp: make ffn_up_exps & ffn_down_exps optional for trunk when KISN_V8_NEMOCHONK=1
    p = root / "src/models/nemochonk.cpp"
    t = p.read_text(encoding="utf-8")
    if "KISN_V8_NEMOCHONK" not in t:
        t = "#include <cstdlib>\n" + t
        t = replace_once(
            t,
            '            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);\n'
            '            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);',
            '            const int exp_flags = (!draft && std::getenv("KISN_V8_NEMOCHONK") && std::atoi(std::getenv("KISN_V8_NEMOCHONK")) != 0)\n'
            '                ? (flags | TENSOR_NOT_REQUIRED) : flags;\n'
            '            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, exp_flags);\n'
            '            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, exp_flags);',
            "nemochonk.cpp TENSOR_NOT_REQUIRED",
        )
        p.write_text(t, encoding="utf-8")

    # 7. src/llama-graph.cpp: route NemoChonk spine-only MoE directly to GGML_OP_KISN_V8_NEMOCHONK_MOE
    p = root / "src/llama-graph.cpp"
    t = p.read_text(encoding="utf-8")
    if "ggml_kisn_v8_nemochonk_moe" not in t:
        t = replace_once(
            t,
            "    //call early so that topk-moe can be used\n    ggml_build_forward_expand(gf, weights);",
            "    //call early so that topk-moe can be used\n    ggml_build_forward_expand(gf, weights);\n\n"
            "    if (arch == LLM_ARCH_NEMOCHONK && up_exps == nullptr && std::getenv(\"KISN_V8_NEMOCHONK\") && std::atoi(std::getenv(\"KISN_V8_NEMOCHONK\")) != 0) {\n"
            "        ggml_tensor * x2d   = ggml_reshape_2d(ctx0, ggml_cont(ctx0, cur), cur->ne[0], selected_experts->ne[1]);\n"
            "        ggml_tensor * ids2d = ggml_cont(ctx0, selected_experts);\n"
            "        ggml_tensor * w2d   = ggml_reshape_2d(ctx0, ggml_cont(ctx0, weights), selected_experts->ne[0], selected_experts->ne[1]);\n"
            "        ggml_tensor * out   = ggml_kisn_v8_nemochonk_moe(ctx0, x2d, ids2d, w2d, il,\n"
            "                                                         static_cast<int32_t>(hparams.n_ff_exp(il)),\n"
            "                                                         static_cast<int32_t>(n_expert),\n"
            "                                                         hparams.relu_clamp);\n"
            "        cb(out, \"ffn_moe_out\", il);\n"
            "        return out;\n"
            "    }",
            "llama-graph.cpp KISN_V8_NEMOCHONK hook",
        )
        p.write_text(t, encoding="utf-8")

    # 8. conversion/nemochonk.py: opt-in KISN_SPINE_ONLY=1 to skip 200.8 GiB routed experts
    p = root / "conversion/nemochonk.py"
    t = p.read_text(encoding="utf-8")
    if "KISN_SPINE_ONLY" not in t:
        t = "import os\n" + t
        t = replace_once(
            t,
            '            if "E" not in block:\n                continue\n            prefix = f"layers.{bid}.experts."',
            '            if "E" not in block:\n                continue\n'
            '            if os.environ.get("KISN_SPINE_ONLY") == "1" and not (self.has_mtp and bid == self.block_count - 1):\n'
            '                prefix = f"layers.{bid}.experts."\n'
            '                for proj in ("w1", "w2"):\n'
            '                    for eid in range(self.hparams["moe"]["num_experts"]):\n'
            '                        self.model_tensors.pop(f"{prefix}{eid}.{proj}.weight", None)\n'
            '                        self.model_tensors.pop(f"{prefix}{eid}.{proj}.weight_scale", None)\n'
            '                continue\n'
            '            prefix = f"layers.{bid}.experts."',
            "conversion/nemochonk.py KISN_SPINE_ONLY",
        )
        p.write_text(t, encoding="utf-8")

    print(f"[PATCH-OK] Successfully patched upstream llama.cpp at {root} for KISN V8 NemoChonk-422B!")


if __name__ == "__main__":
    main()
