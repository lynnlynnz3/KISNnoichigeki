#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
`r869` の `libmtmd.so.0.4.1` へ公式 `deepseek41v` (DeepSeek-V4.1-Flash-1214 Vision Projector)
サポートを非破壊コピーでバックポートし、`/tmp/ds41_ktr3_live/libmtmd.so.0.4.1` をビルドする。

責務 (Responsibility):
  - 既存封印ビルド (`/home/lynn/q397-deepseek41-official-r821/src-r869-h64vq`) を一切変更せず、
    `/tmp/ds41_ktr3_live/mtmd_src/` へ対象 6 ファイルをコピーして `PROJECTOR_TYPE_DEEPSEEK41V`
    (`deepseek41v`) を移植・コンパイル・リンクする。
  - `clip-impl.h`, `models/deepseek4v.cpp`, `clip.cpp`, `mtmd-image.h`, `mtmd-image.cpp`, `mtmd.cpp`
    のみを再コンパイルし、残りの全 `.o` は `build-r869-h64vq/tools/mtmd/` から再利用して約 15 秒で完了する。

ここでは扱わないこと (Out of Scope):
  - `llama-server` 起動や画像ベンチマーク実行。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# ---- 名前付き定数 ----
kSrcMtmdDir: Path = Path("/home/lynn/q397-deepseek41-official-r821/src-r869-h64vq/tools/mtmd")
kBuildMtmdDir: Path = Path("/home/lynn/q397-deepseek41-official-r821/build-r869-h64vq/tools/mtmd")
kLiveDir: Path = Path("/tmp/ds41_ktr3_live")
kWorkDir: Path = kLiveDir / "mtmd_src"


def patch_clip_impl_h(txt: str) -> str:
    # CRITICAL ABI INVARIANT: PROJECTOR_TYPE_UNKNOWN の後ろへ追加し、既存全 enum 整数値を 100% 不変に保つ
    a1 = "    PROJECTOR_TYPE_UNKNOWN,\n};"
    assert txt.count(a1) == 1
    txt = txt.replace(a1, "    PROJECTOR_TYPE_UNKNOWN,\n    PROJECTOR_TYPE_DEEPSEEK41V,\n};", 1)

    a2 = '    { PROJECTOR_TYPE_DEEPSEEK4V,        "deepseek4v"},\n'
    assert txt.count(a2) == 1
    txt = txt.replace(a2, a2 + '    { PROJECTOR_TYPE_DEEPSEEK41V,       "deepseek41v"},\n', 1)

    a3 = "    bl.n_out    = lead_pad + 1 + bl.rows * bl.row_len + bl.pad_last + 1;\n    return bl;\n}"
    assert txt.count(a3) == 1
    add3 = (
        "\n\n// deepseek41v: [START] ([IMAGE]*n_llm_w [NEWLINE])*n_llm_h [END]\n"
        "static inline int dsv41_n_block_tokens(int n_llm_w, int n_llm_h) {\n"
        "    return n_llm_h * (n_llm_w + 1) + 2;\n"
        "}"
    )
    txt = txt.replace(a3, a3 + add3, 1)
    return txt


def patch_deepseek4v_cpp(txt: str) -> str:
    # CUDA contiguous kernel view fix (avoids CPU im2col fallback on CUDA)
    a1 = "        ggml_tensor * kernel = ggml_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2], 0, 0, 0);"
    assert txt.count(a1) == 1
    r1 = (
        "        const size_t esz = ggml_element_size(cur);\n"
        "        ggml_tensor * kernel = ggml_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2],\n"
        "                                            n_merge*esz, n_merge*n_merge*esz, 0);"
    )
    txt = txt.replace(a1, r1, 1)

    # deepseek41v: no IMAGE_PAD sentinel, plain reading order token count
    a2 = """        // rows n_grid + 0..3, keep in sync with the index computation in set_input
        ggml_tensor * sentinels[] = {
            model.token_embd_img_start,
            model.token_embd_img_end,
            model.image_newline,
            model.token_embd_img_pad,
        };
        for (ggml_tensor * tok : sentinels) {
            cur = ggml_concat(ctx0, cur, ggml_reshape_2d(ctx0, tok, n_embd_out, 1), 1);
        }

        const int n_llm_w = CLIP_ALIGN(n_patches_x, n_merge) / n_merge;
        const int n_llm_h = CLIP_ALIGN(n_patches_y, n_merge) / n_merge;
        const int n_out   = dsv4_get_block_layout(n_llm_w, n_llm_h, img.lead_pad).n_out;"""
    assert txt.count(a2) == 1
    r2 = """        // rows n_grid + 0..3 (or 0..2 for deepseek41v), keep in sync with set_input
        const bool is_v41 = proj_type == PROJECTOR_TYPE_DEEPSEEK41V;
        ggml_tensor * sentinels[] = {
            model.token_embd_img_start,
            model.token_embd_img_end,
            model.image_newline,
            is_v41 ? nullptr : model.token_embd_img_pad,
        };
        for (ggml_tensor * tok : sentinels) {
            if (tok) {
                cur = ggml_concat(ctx0, cur, ggml_reshape_2d(ctx0, tok, n_embd_out, 1), 1);
            }
        }

        const int n_llm_w = CLIP_ALIGN(n_patches_x, n_merge) / n_merge;
        const int n_llm_h = CLIP_ALIGN(n_patches_y, n_merge) / n_merge;
        const int n_out   = is_v41 ? dsv41_n_block_tokens(n_llm_w, n_llm_h)
                                   : dsv4_get_block_layout(n_llm_w, n_llm_h, img.lead_pad).n_out;"""
    txt = txt.replace(a2, r2, 1)
    return txt


def patch_clip_cpp(txt: str) -> str:
    # 1) Graph dispatch
    a1 = "        case PROJECTOR_TYPE_DEEPSEEK4V:\n            {\n                builder = std::make_unique<clip_graph_deepseek4v>(ctx, img);\n            } break;"
    assert txt.count(a1) == 1
    txt = txt.replace(
        a1,
        "        case PROJECTOR_TYPE_DEEPSEEK4V:\n        case PROJECTOR_TYPE_DEEPSEEK41V:\n            {\n                builder = std::make_unique<clip_graph_deepseek4v>(ctx, img);\n            } break;",
        1,
    )

    # 2) Hparams loading (vision_max_n_token=1024, no wh ratio clamp)
    a2 = """                        // avoid OOM on warmup
                        const int warmup_side = (int) std::sqrt((double) std::min(256, hparams.dsv4_max_n_token));
                        hparams.set_warmup_n_tokens(warmup_side * warmup_side);
                    } break;"""
    assert txt.count(a2) == 1
    add2 = """
                case PROJECTOR_TYPE_DEEPSEEK41V:
                    {
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.image_pad_color   = {127, 127, 127};
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge);
                        get_u32(KEY_IMAGE_MIN_PIXELS,  hparams.image_min_pixels);
                        hparams.dsv4_max_n_token  = 1024;
                        hparams.dsv4_max_wh_ratio = 0;
                        const int patch_area = hparams.patch_size * hparams.patch_size * hparams.n_merge * hparams.n_merge;
                        if (hparams.custom_image_min_tokens > 0) {
                            hparams.image_min_pixels = hparams.custom_image_min_tokens * patch_area;
                        }
                        if (hparams.custom_image_max_tokens > 0) {
                            hparams.dsv4_max_n_token = std::max(hparams.custom_image_max_tokens, 16);
                        }
                        hparams.image_max_pixels = hparams.dsv4_max_n_token * patch_area;
                        hparams.image_min_pixels = std::min(hparams.image_min_pixels, hparams.image_max_pixels);
                        const int warmup_side = (int) std::sqrt((double) std::min(256, hparams.dsv4_max_n_token));
                        hparams.set_warmup_n_tokens(warmup_side * warmup_side);
                    } break;"""
    txt = txt.replace(a2, a2 + add2, 1)

    # 3) Tensor loading (no token_embd_img_pad)
    a3 = """                    model.token_embd_img_end   = get_tensor(TN_TOK_IMG_END);
                    model.token_embd_img_pad   = get_tensor(TN_TOK_IMG_PAD);
                } break;"""
    assert txt.count(a3) == 1
    add3 = """
            case PROJECTOR_TYPE_DEEPSEEK41V:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                    model.image_newline        = get_tensor(TN_IMAGE_NEWLINE);
                    model.token_embd_img_start = get_tensor(TN_TOK_IMG_START);
                    model.token_embd_img_end   = get_tensor(TN_TOK_IMG_END);
                } break;"""
    txt = txt.replace(a3, a3 + add3, 1)

    # 4) n_output_tokens
    a4 = """                n_patches = dsv4_get_block_layout(n_llm_w, n_llm_h, img->lead_pad).n_out;
            } break;"""
    assert txt.count(a4) == 1
    add4 = """
        case PROJECTOR_TYPE_DEEPSEEK41V:
            {
                const int out_patch_size = params.patch_size * params.n_merge;
                const int n_llm_w = CLIP_ALIGN(img->nx(), out_patch_size) / out_patch_size;
                const int n_llm_h = CLIP_ALIGN(img->ny(), out_patch_size) / out_patch_size;
                n_patches = dsv41_n_block_tokens(n_llm_w, n_llm_h);
            } break;"""
    txt = txt.replace(a4, a4 + add4, 1)

    # 5) set_input layout_idx (plain reading order)
    a5 = """                idx.push_back(idx_end);
                set_input_i32("layout_idx", idx);
            } break;"""
    assert txt.count(a5) == 1
    add5 = """
        case PROJECTOR_TYPE_DEEPSEEK41V:
            {
                int n_patches_per_row = image_size_width / patch_size;
                std::vector<int32_t> positions(n_pos * 4, 0);
                for (int i = 0; i < n_pos; i++) {
                    positions[i]         = i / n_patches_per_row;
                    positions[n_pos + i] = i % n_patches_per_row;
                }
                set_input_i32("positions", positions);

                const int n_merge = hparams.n_merge;
                const int n_llm_w = CLIP_ALIGN(pos_w, n_merge) / n_merge;
                const int n_llm_h = CLIP_ALIGN(pos_h, n_merge) / n_merge;
                const int n_grid  = n_llm_w * n_llm_h;
                std::vector<int32_t> idx;
                idx.reserve(dsv41_n_block_tokens(n_llm_w, n_llm_h));
                idx.push_back(n_grid);         // IMAGE_START
                for (int r = 0; r < n_llm_h; r++) {
                    for (int c = 0; c < n_llm_w; c++) {
                        idx.push_back(r * n_llm_w + c);
                    }
                    idx.push_back(n_grid + 2); // IMAGE_NEW_LINE
                }
                idx.push_back(n_grid + 1);     // IMAGE_END
                set_input_i32("layout_idx", idx);
            } break;"""
    txt = txt.replace(a5, a5 + add5, 1)

    # 6) clip_n_mmproj_embd
    a6 = "        case PROJECTOR_TYPE_DEEPSEEK4V:\n            return ctx->model.mm_2_w->ne[1];"
    assert txt.count(a6) == 1
    txt = txt.replace(
        a6,
        "        case PROJECTOR_TYPE_DEEPSEEK4V:\n        case PROJECTOR_TYPE_DEEPSEEK41V:\n            return ctx->model.mm_2_w->ne[1];",
        1,
    )
    return txt


def patch_mtmd_image_h(txt: str) -> str:
    a1 = "struct mtmd_image_preprocessor_deepseek4v : mtmd_image_preprocessor {"
    assert txt.count(a1) == 1
    # Insert right before deepseek4v or after its closing brace; put right before deepseek4v cleanly
    decl = """struct mtmd_image_preprocessor_deepseek41v : mtmd_image_preprocessor {
    mtmd_image_preprocessor_deepseek41v(const clip_ctx * ctx) : mtmd_image_preprocessor(ctx) {}
    mtmd_image_preproc_out preprocess(const clip_image_u8 & img) const override;
    static void plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                          int & best_width, int & best_height);
};

"""
    return txt.replace(a1, decl + a1, 1)


def patch_mtmd_image_cpp(txt: str) -> str:
    a1 = "mtmd_image_preproc_out mtmd_image_preprocessor_deepseekocr::preprocess"
    assert txt.count(a1) == 1
    impl = """// DeepSeek-V4.1-Flash (deepseek41v) image preprocessor
void mtmd_image_preprocessor_deepseek41v::plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                                                    int & best_width, int & best_height) {
    auto n_tokens = [&](int bh, int bw) {
        const int n_llm_h = ((bh / p) + r - 1) / r;
        const int n_llm_w = ((bw / p) + r - 1) / r;
        return n_llm_h * (n_llm_w + 1) + 2;
    };
    if (min_pixels > 0 && (int64_t) width * height > 0 && (int64_t) width * height < min_pixels) {
        const double ratio = std::sqrt((double) min_pixels / ((double) width * (double) height));
        width  = (int) (width  * ratio);
        height = (int) (height * ratio);
    }
    best_width  = CLIP_ALIGN(width,  p);
    best_height = CLIP_ALIGN(height, p);
    if (n_tokens(best_height, best_width) > max_n_token) {
        const double ratio   = (double) height / width;
        const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        const int cell = p * r;
        if (max_w_f < 1.0) {
            best_height = (max_n_token - 2) / 2 * cell;
            best_width  = cell;
        } else if (max_h_f < 1.0) {
            best_height = cell;
            best_width  = (max_n_token - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * cell / width, std::floor(max_h_f) * cell / height);
            best_height = (int) std::floor(height * beta / p) * p;
            best_width  = (int) std::floor(width  * beta / p) * p;
        }
        GGML_ASSERT(n_tokens(best_height, best_width) <= max_n_token);
    }
}

mtmd_image_preproc_out mtmd_image_preprocessor_deepseek41v::preprocess(const clip_image_u8 & img) const {
    mtmd_image_preproc_out out;
    const int p = hparams.patch_size;
    const clip_image_size orig = img.get_size();
    int best_width = 0, best_height = 0;
    plan_grid(orig.width, orig.height, p, hparams.n_merge, hparams.dsv4_max_n_token, hparams.image_min_pixels,
              best_width, best_height);

    // PIL ImageOps.pad(color=127): ImageOps.contain then centered paste (matches official V4.1 image_processor.py)
    auto round_half_even = [](double x) { return (int) std::nearbyint(x); };
    int new_w = best_width;
    int new_h = best_height;
    const double im_ratio   = (double) orig.width / orig.height;
    const double dest_ratio = (double) best_width / best_height;
    if (im_ratio != dest_ratio) {
        if (im_ratio > dest_ratio) {
            new_h = round_half_even((double) orig.height / orig.width * best_width);
        } else {
            new_w = round_half_even((double) orig.width / orig.height * best_height);
        }
    }
    clip_image_u8 resized;
    img_tool::resize(img, resized, {new_w, new_h}, hparams.image_resize_algo, PAD_NONE);

    clip_image_u8 padded;
    if (new_w == best_width && new_h == best_height) {
        padded = std::move(resized);
    } else {
        padded.set_size({best_width, best_height}, img.is_placeholder());
        if (!img.is_placeholder()) {
            img_tool::fill(padded, hparams.image_pad_color);
            const int off_x = round_half_even((best_width  - new_w) * 0.5);
            const int off_y = round_half_even((best_height - new_h) * 0.5);
            img_tool::composite(padded, resized, off_x, off_y);
        }
    }

    out.append(hparams, padded);
    for (auto & e : out.entries) {
        std::vector<float> buf = e.get_ro_buf();
        for (float & v : buf) {
            v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
        }
        e.cpy_buf(buf);
    }
    return out;
}

"""
    return txt.replace(a1, impl + a1, 1)


def patch_mtmd_cpp(txt: str) -> str:
    a1 = """            case PROJECTOR_TYPE_DEEPSEEK4V:
                {
                    // no vocab tokens are added; the start/end/newline markers are learned embeddings emitted by the encoder
                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek4v>(ctx_v);
                } break;"""
    assert txt.count(a1) == 1
    add1 = """
            case PROJECTOR_TYPE_DEEPSEEK41V:
                {
                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek41v>(ctx_v);
                } break;"""
    txt = txt.replace(a1, a1 + add1, 1)
    # CRITICAL: DeepSeek-V4.1 (deepseek41v) uses CAUSAL attention on image tokens (unlike V4.0 non-causal).
    # Do NOT add PROJECTOR_TYPE_DEEPSEEK41V to mtmd_decode_use_non_causal().
    return txt


def main() -> None:
    if kWorkDir.exists():
        shutil.rmtree(kWorkDir)
    (kWorkDir / "models").mkdir(parents=True, exist_ok=True)

    # Copy headers and 4 target translation units into isolated workdir
    for hdr in ("clip-impl.h", "clip.h", "clip-graph.h", "clip-model.h", "mtmd.h", "mtmd-image.h", "mtmd-internal.h", "mtmd-audio.h", "mtmd-helper.h", "mtmd-helper-common.h"):
        shutil.copy2(kSrcMtmdDir / hdr, kWorkDir / hdr)
    shutil.copy2(kSrcMtmdDir / "models" / "models.h", kWorkDir / "models" / "models.h")

    (kWorkDir / "clip-impl.h").write_text(patch_clip_impl_h((kSrcMtmdDir / "clip-impl.h").read_text()), encoding="utf-8")
    (kWorkDir / "mtmd-image.h").write_text(patch_mtmd_image_h((kSrcMtmdDir / "mtmd-image.h").read_text()), encoding="utf-8")
    (kWorkDir / "models" / "deepseek4v.cpp").write_text(patch_deepseek4v_cpp((kSrcMtmdDir / "models" / "deepseek4v.cpp").read_text()), encoding="utf-8")
    (kWorkDir / "clip.cpp").write_text(patch_clip_cpp((kSrcMtmdDir / "clip.cpp").read_text()), encoding="utf-8")
    (kWorkDir / "mtmd-image.cpp").write_text(patch_mtmd_image_cpp((kSrcMtmdDir / "mtmd-image.cpp").read_text()), encoding="utf-8")
    (kWorkDir / "mtmd.cpp").write_text(patch_mtmd_cpp((kSrcMtmdDir / "mtmd.cpp").read_text()), encoding="utf-8")
    print("[PATCH] Patched 6 mtmd files cleanly for PROJECTOR_TYPE_DEEPSEEK41V", flush=True)

    flags_txt = (kBuildMtmdDir / "CMakeFiles" / "mtmd.dir" / "flags.make").read_text(encoding="utf-8")
    cxx_defines = cxx_includes = cxx_flags = ""
    for line in flags_txt.splitlines():
        if line.startswith("CXX_DEFINES = "):
            cxx_defines = line.split(" = ", 1)[1]
        elif line.startswith("CXX_INCLUDES = "):
            cxx_includes = line.split(" = ", 1)[1]
        elif line.startswith("CXX_FLAGS = "):
            cxx_flags = line.split(" = ", 1)[1]

    # Compile ONLY the 4 modified .cpp files (-I kWorkDir FIRST so patched headers win!)
    targets = [
        ("models/deepseek4v.cpp", kWorkDir / "deepseek4v.cpp.o", "CMakeFiles/mtmd.dir/models/deepseek4v.cpp.o"),
        ("clip.cpp",              kWorkDir / "clip.cpp.o",       "CMakeFiles/mtmd.dir/clip.cpp.o"),
        ("mtmd-image.cpp",        kWorkDir / "mtmd-image.cpp.o", '"CMakeFiles/mtmd.dir/mtmd-image.cpp.o"'),
        ("mtmd.cpp",              kWorkDir / "mtmd.cpp.o",       "CMakeFiles/mtmd.dir/mtmd.cpp.o"),
    ]
    for rel_src, dst_obj, _ in targets:
        src_p = kWorkDir / rel_src
        cmd = (
            f"/usr/bin/c++ {cxx_defines} -I{kWorkDir} -I{kWorkDir}/models {cxx_includes} {cxx_flags} "
            f"-o {dst_obj} -c {src_p}"
        )
        print(f"[COMPILE] {rel_src} ...", flush=True)
        subprocess.run(cmd, shell=True, check=True, cwd=str(kBuildMtmdDir))

    # Link into /tmp/ds41_ktr3_live/libmtmd.so.0.4.1
    dst_so = kLiveDir / "libmtmd.so.0.4.1"
    link_txt = (kBuildMtmdDir / "CMakeFiles" / "mtmd.dir" / "link.txt").read_text(encoding="utf-8").strip()
    link_cmd = link_txt.replace("../../bin/libmtmd.so.0.4.1", str(dst_so))
    for _, dst_obj, orig_tok in targets:
        assert orig_tok in link_cmd, f"Missing link token: {orig_tok}"
        link_cmd = link_cmd.replace(orig_tok, str(dst_obj), 1)

    for name in ("libmtmd.so.0.4.1", "libmtmd.so.0", "libmtmd.so"):
        p = kLiveDir / name
        if p.is_symlink() or p.exists():
            p.unlink()

    print("[LINK] libmtmd.so.0.4.1 ...", flush=True)
    subprocess.run(link_cmd, shell=True, check=True, cwd=str(kBuildMtmdDir))
    (kLiveDir / "libmtmd.so.0").symlink_to("libmtmd.so.0.4.1")
    (kLiveDir / "libmtmd.so").symlink_to("libmtmd.so.0")
    print(f"[DONE] Built {dst_so} ({dst_so.stat().st_size / 1e6:.2f} MB) with deepseek41v support", flush=True)


if __name__ == "__main__":
    main()
