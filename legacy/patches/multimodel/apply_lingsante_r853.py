"""KISNnoichigeki (R853): Patch upstream llama.cpp HEAD (bailingmoe3) for LingSante-3.1-flash-MXFP4 8 KB unit streaming.

責務（Responsibilities）:
  - 上流 llama.cpp（commit a9d9b7e 以降、bailingmoe3.cpp 搭載）へ以下を一括・冪等に組み込む：
      1. GGML_OP_UNIT_MOE（ggml.h / ggml.c / ggml-cpu.cpp / ggml-cuda.cu）＋
         LingSante-3.1-flash-MXFP4 向けパラメータ化 unit-gpu-r822.cu
         （D=4096, H=1280, E=512, k=8, 72 層中 il=4..71 の 68 MoE 層, sketch file rank=32,
          8 KB ゼロコピー DMA + Router 重み比例 M_demand + R854 弾性アリーナ待機対応）
      2. src/models/bailingmoe3.cpp:
         - LLAMA_UNIT_GPU=1 設定時、ffn_gate_exps / ffn_up_exps / ffn_down_exps を
           TENSOR_NOT_REQUIRED 扱いにして 16.58 GiB の背骨 GGUF のみでロード可能にする。
         - routed expert が欠落（背骨 GGUF）かつ LLAMA_UNIT_GPU=1 のとき、
           2-phase 共有 Expert オーバーラップ（BEGIN -> ffn_shexp -> END）付きで
           GGML_OP_UNIT_MOE を呼び出し、router weights を掛けて合算する。
      3. src/llama-graph.cpp:
         - LLAMA_UNIT_GPU=1 かつ routed expert テンソルが nullptr の場合に
           GGML_OP_UNIT_MOE（oneshot）へフォールバックする安全経路を追加する。
  - R843 区間 CUDA Graph パッチ（apply_segment_graph_r843.py）ともそのまま併用可能。

使い方:
  python3 apply_lingsante_r853.py <llama_cpp_src_dir> <gb10_patches_dir> <r854_dir>
"""
from pathlib import Path
import shutil
import sys

MARK = ".r853-lingsante-patched"


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"{path}: expected 1 occurrence, found {cnt} for anchor:\n{old[:160]}")
    path.write_text(text.replace(old, new, 1))


def adapt_unit_gpu_for_lingsante(src_unit_gpu: Path, dst_unit_gpu: Path, r854_dir: Path) -> None:
    """unit_gpu_r845.cu を LingSante-3.1-flash（D=4096, H=1280, E=512, L=72, il=4..71, rank=32）＋R854 へ適合させる。"""
    text = src_unit_gpu.read_text()

    dim_edits = [
        ("static constexpr int UG_EMBD = 5120;", "static constexpr int UG_EMBD = 4096;"),
        ("static constexpr int UG_FF = 2304;", "static constexpr int UG_FF = 1280;"),
        ("static constexpr int UG_EXPERTS = 384;", "static constexpr int UG_EXPERTS = 512;"),
        ("static constexpr int UG_LAYERS = 64;", "static constexpr int UG_LAYERS = 72;"),
        ("static constexpr int UG_SKETCH_FILE_RANK = 128;", "static constexpr int UG_SKETCH_FILE_RANK = 32;"),
        ("static constexpr int UG_DEFAULT_RANK = 64;", "static constexpr int UG_DEFAULT_RANK = 32;"),
        ("static constexpr int UG_DEFAULT_M = 256;", "static constexpr int UG_DEFAULT_M = 448;"),
        ("static constexpr int UG_DEFAULT_PF_EXPERTS = 6;", "static constexpr int UG_DEFAULT_PF_EXPERTS = 8;"),
    ]
    for old, new in dim_edits:
        assert text.count(old) == 1, f"Missing constant in unit_gpu_r845.cu: {old}"
        text = text.replace(old, new, 1)

    # Dense 先頭 4 層（il=0..3）は pack/sketch が存在しないため、欠落層は fd=-1・空 rank でスキップし
    # MoE 層（il=4..71）のみを開いてロードするよう対応（meta.json の "ff" / "h" 両キーを受理）
    meta_check_old = (
        '    GGML_ASSERT((s.record == UG_RECORD_FP8 || s.record == UG_RECORD_8K) '
        '&& ug_meta_int(meta, "h") == UG_FF && ug_meta_int(meta, "experts") == UG_EXPERTS);'
    )
    meta_check_new = (
        '    const int meta_ff = meta.find("\\"h\\"") != std::string::npos ? ug_meta_int(meta, "h") : ug_meta_int(meta, "ff");\n'
        '    GGML_ASSERT((s.record == UG_RECORD_FP8 || s.record == UG_RECORD_8K) '
        '&& meta_ff == UG_FF && ug_meta_int(meta, "experts") == UG_EXPERTS);'
    )
    assert text.count(meta_check_old) == 1, "Missing meta check anchor in unit_gpu_r845.cu"
    text = text.replace(meta_check_old, meta_check_new, 1)

    open_old = """    for (int il = 0; il < UG_LAYERS; ++il) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/hot-%02d.bin", pack, il);
        const int fd = open(p, O_RDONLY | O_DIRECT);
        if (fd < 0) break;
        s.pack_fd.push_back(fd);
        snprintf(p, sizeof(p), "%s/hot-units-%02d.u16", pack, il);
        std::vector<uint16_t> order((size_t) UG_EXPERTS * UG_FF), rank((size_t) UG_EXPERTS * UG_FF);
        const int uf = open(p, O_RDONLY);
        GGML_ASSERT(uf >= 0 && ug_read_all(uf, order.data(), order.size() * 2, 0));
        close(uf);
        for (int e = 0; e < UG_EXPERTS; ++e) for (int r = 0; r < UG_FF; ++r) rank[(size_t) e * UG_FF + order[(size_t) e * UG_FF + r]] = (uint16_t) r;
        s.rank_of.push_back(std::move(rank));
    }
    s.n_layers = (int) s.pack_fd.size();
    GGML_ASSERT(s.n_layers > 0);"""
    open_new = """    int n_moe_layers = 0;
    for (int il = 0; il < UG_LAYERS; ++il) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/hot-%02d.bin", pack, il);
        const int fd = open(p, O_RDONLY | O_DIRECT);
        if (fd < 0) {
            // R853: 先頭 Dense 層（LingSante il=0..3）は pack なしのため -1 / 空 rank で埋めて層番号を保つ
            s.pack_fd.push_back(-1);
            s.rank_of.emplace_back();
            continue;
        }
        s.pack_fd.push_back(fd);
        snprintf(p, sizeof(p), "%s/hot-units-%02d.u16", pack, il);
        std::vector<uint16_t> order((size_t) UG_EXPERTS * UG_FF), rank((size_t) UG_EXPERTS * UG_FF);
        const int uf = open(p, O_RDONLY);
        GGML_ASSERT(uf >= 0 && ug_read_all(uf, order.data(), order.size() * 2, 0));
        close(uf);
        for (int e = 0; e < UG_EXPERTS; ++e) for (int r = 0; r < UG_FF; ++r) rank[(size_t) e * UG_FF + order[(size_t) e * UG_FF + r]] = (uint16_t) r;
        s.rank_of.push_back(std::move(rank));
        ++n_moe_layers;
    }
    s.n_layers = (int) s.pack_fd.size();
    GGML_ASSERT(s.n_layers == UG_LAYERS && n_moe_layers > 0);"""
    assert text.count(open_old) == 1, "Missing layer open loop anchor in unit_gpu_r845.cu"
    text = text.replace(open_old, open_new, 1)

    sketch_old = "    for (int il = 0; il < s.n_layers; ++il) ug_load_sketch(s, il, sketch);"
    sketch_new = "    for (int il = 0; il < s.n_layers; ++il) if (s.pack_fd[il] >= 0) ug_load_sketch(s, il, sketch);"
    assert text.count(sketch_old) == 1, "Missing ug_load_sketch loop anchor in unit_gpu_r845.cu"
    text = text.replace(sketch_old, sketch_new, 1)

    core_old = "            if (il >= s.n_layers || n_core >= s.n_slots / 2) continue;"
    core_new = "            if (il >= s.n_layers || s.pack_fd[il] < 0 || n_core >= s.n_slots / 2) continue;"
    assert text.count(core_old) == 1, "Missing core skip anchor in unit_gpu_r845.cu"
    text = text.replace(core_old, core_new, 1)

    call_chk_old = "    GGML_ASSERT(il < s.n_layers && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && x->ne[0] == UG_EMBD);"
    call_chk_new = "    GGML_ASSERT(il >= 0 && il < s.n_layers && s.pack_fd[il] >= 0 && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && x->ne[0] == UG_EMBD);"
    assert text.count(call_chk_old) == 1, "Missing call check anchor in unit_gpu_r845.cu"
    text = text.replace(call_chk_old, call_chk_new, 1)

    # bailingmoe3 の SwiGLU clamp: clamp(silu(g), -inf, limit) * clamp(u, -limit, limit)
    clamp_old = (
        "        const float gg = fminf(g, limit), uu = fmaxf(-limit, fminf(u, limit));\n"
        "        act[j] = gg / (1.0f + __expf(-gg)) * uu;"
    )
    clamp_new = (
        "        const float g_act = fminf(g / (1.0f + __expf(-g)), limit);\n"
        "        const float uu = fmaxf(-limit, fminf(u, limit));\n"
        "        act[j] = g_act * uu;"
    )
    assert text.count(clamp_old) == 1, "Missing ug_gate_up clamp anchor"
    text = text.replace(clamp_old, clamp_new, 1)

    clamp_miss_old = (
        "        const float gg = fminf(g, limit), uu = fmaxf(-limit, fminf(u, limit));\n"
        "        act_miss[i] = gg / (1.0f + __expf(-gg)) * uu;"
    )
    clamp_miss_new = (
        "        const float g_act = fminf(g / (1.0f + __expf(-g)), limit);\n"
        "        const float uu = fmaxf(-limit, fminf(u, limit));\n"
        "        act_miss[i] = g_act * uu;"
    )
    assert text.count(clamp_miss_old) == 1, "Missing ug_gate_up_miss clamp anchor"
    text = text.replace(clamp_miss_old, clamp_miss_new, 1)

    # R854 Elastic Arena 組み込み（LLAMA_UNIT_GPU_ELASTIC=1 で opt-in 有効化）
    shutil.copy2(r854_dir / "kisn_elastic_arena.cuh", dst_unit_gpu.parent / "kisn_elastic_arena.cuh")
    text = text.replace(
        '#include "unit-gpu-r822.cuh"\n',
        '#include "unit-gpu-r822.cuh"\n#include "kisn_elastic_arena.cuh"  // R854\n'
        'static kisn::ElasticArenaController g_kisn_elastic_ctrl;\n'
        'static bool g_kisn_elastic_enabled = false;\n',
        1,
    )
    text = text.replace(
        "    s.hand = n_core;\n",
        "    s.hand = n_core;\n"
        "    if (const char * ev = getenv(\"LLAMA_UNIT_GPU_ELASTIC\"); ev && atoi(ev) != 0) {\n"
        "        kisn::ElasticArenaConfig ecfg;\n"
        "        ecfg.arena_base = s.arena;\n"
        "        ecfg.n_slots = s.n_slots;\n"
        "        ecfg.core_slots = n_core;\n"
        "        ecfg.slot_bytes = s.slot_bytes;\n"
        "        ecfg.use_mlock = true;\n"
        "        ecfg.prefault_on_unpark = false;\n"
        "        if (const char * sf = getenv(\"LLAMA_UNIT_GPU_STATE_FILE\")) ecfg.state_file = sf;\n"
        "        g_kisn_elastic_enabled = g_kisn_elastic_ctrl.init(\n"
        "            ecfg, s.slot_of, table, s.slot_key.data(), s.ref, &s.hand);\n"
        "    }\n",
        1,
    )
    text = text.replace(
        "    if (!s.ok) ug_init(s);\n",
        "    if (!s.ok) ug_init(s);\n"
        "    std::unique_lock<std::mutex> kisn_elastic_guard;\n"
        "    if (g_kisn_elastic_enabled) kisn_elastic_guard = g_kisn_elastic_ctrl.acquire_active_lock();\n",
        1,
    )

    dst_unit_gpu.write_text(text)


def patch_repo(src_dir: Path, gb10_dir: Path, r854_dir: Path) -> None:
    if (src_dir / MARK).exists():
        print("R853 already patched")
        return

    cuda_dir = src_dir / "ggml/src/ggml-cuda"
    (cuda_dir / "unit-gpu-r822.cuh").write_text(
        '// R853: unit-streamed routed experts (LingSante-3.1-flash-MXFP4)\n#pragma once\n#include "common.cuh"\n\n'
        "void ggml_cuda_unit_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);\n"
    )
    adapt_unit_gpu_for_lingsante(gb10_dir / "unit_gpu_r845.cu", cuda_dir / "unit-gpu-r822.cu", r854_dir)

    # 1. ggml.h / ggml.c: GGML_OP_UNIT_MOE + ggml_unit_moe_w
    replace_once(
        src_dir / "ggml/include/ggml.h",
        "        GGML_OP_SIGMOID_BACK,\n\n        GGML_OP_COUNT,\n",
        "        GGML_OP_SIGMOID_BACK,\n\n        GGML_OP_UNIT_MOE,   // R853\n\n        GGML_OP_COUNT,\n",
    )
    replace_once(
        src_dir / "ggml/include/ggml.h",
        "    GGML_API struct ggml_tensor * ggml_custom_4d(\n",
        "    // R853: unit-streamed routed experts with optional router weights & 2-phase overlap\n"
        "    GGML_API struct ggml_tensor * ggml_unit_moe_w(\n"
        "            struct ggml_context * ctx,\n"
        "            struct ggml_tensor  * x,\n"
        "            struct ggml_tensor  * ids,\n"
        "            struct ggml_tensor  * weights,\n"
        "            int il, float limit, int phase);\n\n"
        "    GGML_API struct ggml_tensor * ggml_custom_4d(\n",
    )
    replace_once(
        src_dir / "ggml/src/ggml.c",
        '    "SIGMOID_BACK",\n};\n\nstatic_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT != 101");\n',
        '    "SIGMOID_BACK",\n\n    "UNIT_MOE",\n};\n\nstatic_assert(GGML_OP_COUNT == 102, "GGML_OP_COUNT != 102");\n',
    )
    replace_once(
        src_dir / "ggml/src/ggml.c",
        '    "sigmoid_back(x)",\n};\n\nstatic_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT != 101");\n',
        '    "sigmoid_back(x)",\n\n    "unit_moe(x)",\n};\n\nstatic_assert(GGML_OP_COUNT == 102, "GGML_OP_COUNT != 102");\n',
    )
    replace_once(
        src_dir / "ggml/src/ggml.c",
        "struct ggml_tensor * ggml_custom_4d(\n",
        "// R853\n"
        "struct ggml_tensor * ggml_unit_moe_w(\n"
        "        struct ggml_context * ctx,\n"
        "        struct ggml_tensor  * x,\n"
        "        struct ggml_tensor  * ids,\n"
        "        struct ggml_tensor  * weights,\n"
        "        int il, float limit, int phase) {\n"
        "    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);\n"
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
        "struct ggml_tensor * ggml_custom_4d(\n",
    )

    # 2. ggml-cpu.cpp: UNIT_MOE は GPU 専用
    replace_once(
        src_dir / "ggml/src/ggml-cpu/ggml-cpu.cpp",
        "    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {\n        return true;\n    }\n",
        "    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {\n        return true;\n    }\n"
        "    if (op->op == GGML_OP_UNIT_MOE) {\n        return false;\n    }\n",
    )

    # 3. ggml-cuda.cu: UNIT_MOE ディスパッチ + supports_op + CUDA Graph 境界
    replace_once(
        src_dir / "ggml/src/ggml-cuda/ggml-cuda.cu",
        '#include "ggml-cuda/upscale.cuh"\n',
        '#include "ggml-cuda/upscale.cuh"\n#include "ggml-cuda/unit-gpu-r822.cuh"  // R853\n',
    )
    replace_once(
        src_dir / "ggml/src/ggml-cuda/ggml-cuda.cu",
        "        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(dst)) {\n",
        "        case GGML_OP_UNIT_MOE:\n            ggml_cuda_unit_moe(ctx, dst);\n            break;\n"
        "        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(dst)) {\n",
    )
    replace_once(
        src_dir / "ggml/src/ggml-cuda/ggml-cuda.cu",
        "        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(op)) {\n",
        "        case GGML_OP_UNIT_MOE:\n            return true;\n"
        "        case GGML_OP_GLU:\n            switch (ggml_get_glu_op(op)) {\n",
    )
    replace_once(
        src_dir / "ggml/src/ggml-cuda/ggml-cuda.cu",
        "        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n",
        "        if (node->op == GGML_OP_UNIT_MOE) {\n            use_cuda_graph = false;\n            break;\n        }\n\n"
        "        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n",
    )

    # 4. bailingmoe3.cpp: LLAMA_UNIT_GPU=1 時に routed experts を TENSOR_NOT_REQUIRED にする
    replace_once(
        src_dir / "src/models/bailingmoe3.cpp",
        "            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, \"weight\", il), { n_embd, hparams.n_ff_exp(), n_expert }, trunk_flags);\n"
        "            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, \"weight\", il), { n_embd, hparams.n_ff_exp(), n_expert }, trunk_flags);\n"
        "            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, \"weight\", il), { hparams.n_ff_exp(), n_embd, n_expert }, trunk_flags);\n",
        "            const int exp_flags = trunk_flags | (getenv(\"LLAMA_UNIT_GPU\") ? TENSOR_NOT_REQUIRED : 0);\n"
        "            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, \"weight\", il), { n_embd, hparams.n_ff_exp(), n_expert }, exp_flags);\n"
        "            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, \"weight\", il), { n_embd, hparams.n_ff_exp(), n_expert }, exp_flags);\n"
        "            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, \"weight\", il), { hparams.n_ff_exp(), n_embd, n_expert }, exp_flags);\n",
    )

    # 5. llama-graph.cpp: build_moe_ffn 内で LLAMA_UNIT_GPU=1 かつ routed experts 欠落（背骨 GGUF）時に GGML_OP_UNIT_MOE を実行
    replace_once(
        src_dir / "src/llama-graph.cpp",
        "    //call early so that topk-moe can be used\n    ggml_build_forward_expand(gf, weights);\n",
        "    //call early so that topk-moe can be used\n"
        "    ggml_build_forward_expand(gf, weights);\n\n"
        "    // R853: KISNnoichigeki 8 KB GPU unit streaming path (spine-only GGUF)\n"
        "    if (getenv(\"LLAMA_UNIT_GPU\") && il >= 0 && up_exps == nullptr && gate_exps == nullptr && down_exps == nullptr) {\n"
        "        const float swiglu_lim = (hparams.swiglu_clamp_exp[il] > 1e-6f) ? hparams.swiglu_clamp_exp[il] : INFINITY;\n"
        "        ggml_tensor * x2d = ggml_reshape_2d(ctx0, ggml_cont(ctx0, cur), n_embd, n_tokens);\n"
        "        ggml_tensor * ids2d = ggml_cont(ctx0, selected_experts);\n"
        "        ggml_tensor * w2d = ggml_reshape_2d(ctx0, ggml_cont(ctx0, weights), n_expert_used, n_tokens);\n"
        "        ggml_tensor * experts = ggml_unit_moe_w(ctx0, x2d, ids2d, w2d, il, swiglu_lim, 0);\n"
        "        experts = ggml_mul(ctx0, experts, weights);\n"
        "        ggml_tensor * out = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], 0);\n"
        "        for (int64_t j = 1; j < n_expert_used; ++j) {\n"
        "            ggml_tensor * sl = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], j * experts->nb[1]);\n"
        "            out = ggml_add(ctx0, out, sl);\n"
        "        }\n"
        "        cb(out, \"ffn_moe_out\", il);\n"
        "        return out;\n"
        "    }\n",
    )

    (src_dir / MARK).write_text("ok\n")
    print(f"R853 LingSante-3.1-flash KISNnoichigeki patch applied to {src_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.stderr.write("Usage: python3 apply_lingsante_r853.py <llama_cpp_src_dir> <gb10_patches_dir> <r854_dir>\n")
        sys.exit(2)
    patch_repo(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
