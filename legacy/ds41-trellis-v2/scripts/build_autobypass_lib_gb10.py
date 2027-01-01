#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
`speculative.cpp` へオプトイン DSpark 自動純 AR バイパス (`kisn_dspark_autobypass.h`) を
非破壊コピーで適用し、`libllama-common.so.0.4.1` を `/tmp/ds41_ktr3_live` へ差分ビルドする。

責務 (Responsibility):
  - 既存の封印済みビルド (`/home/lynn/q397-deepseek41-official-r821` および `ds41_v65`) を一切書き換えず、
    `/tmp/ds41_ktr3_live/src/speculative_autobypass.cpp` へコピーして 5 箇所の最小フックを冪等適用する。
  - 1 ファイルのみコンパイルし、既存オブジェクト群とリンクして `/tmp/ds41_ktr3_live/libllama-common.so.0.4.1`
    を生成・シンボル検証する。

ここでは扱わないこと (Out of Scope):
  - サーバ起動・ベンチマーク実行。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

# ---- 名前付き定数 ----
kSrcSpecCpp: Path = Path("/home/lynn/q397-deepseek41-official-r821/src-r869-h64vq/common/speculative.cpp")
kBuildCommonDir: Path = Path("/home/lynn/q397-deepseek41-official-r821/build-r869-h64vq/common")
kV65SamplingObj: Path = Path("/home/lynn/kisn-v6-builds/ds41_v65/sampling.cpp.o")
kLiveDir: Path = Path("/tmp/ds41_ktr3_live")
kHeaderPath: Path = Path("/tmp/ds41_ktr3_live/src/kisn_dspark_autobypass.h")


def patch_speculative_cpp(src_text: str) -> str:
    """`speculative.cpp` へ `kisn_dspark::AutoBypassController` フックを厳密アンカー一致で挿入する。"""
    out = src_text

    # 1) Include header right after #include "speculative.h"
    anc1 = '#include "speculative.h"\n'
    assert out.count(anc1) == 1, "Anchor 1 (#include speculative.h) not unique"
    out = out.replace(anc1, anc1 + '#include "kisn_dspark_autobypass.h"\n', 1)

    # 2) Add controller + target model pointer inside struct common_speculative
    anc2 = "    std::vector<double> synth_probs;\n};"
    assert out.count(anc2) == 1, "Anchor 2 (struct common_speculative) not unique"
    rep2 = (
        "    std::vector<double> synth_probs;\n"
        "    const llama_model * model_tgt_for_bypass = nullptr;\n"
        "    kisn_dspark::AutoBypassController auto_bypass;\n"
        "};"
    )
    out = out.replace(anc2, rep2, 1)

    # 3) Initialize controller in common_speculative_init
    anc3 = "        /* .synth_probs = */ {},\n    });"
    assert out.count(anc3) == 1, "Anchor 3 (new common_speculative) not unique"
    rep3 = (
        "        /* .synth_probs = */ {},\n"
        "        /* .model_tgt_for_bypass = */ (params.draft.ctx_tgt != nullptr) ? llama_get_model(params.draft.ctx_tgt) : nullptr,\n"
        "        /* .auto_bypass = */ kisn_dspark::AutoBypassController(n_seq),\n"
        "    });\n"
        "    if (result->auto_bypass.is_enabled()) {\n"
        "        const auto & bc = result->auto_bypass.config();\n"
        "        SPC_INF(\"KISN DSpark Auto-Bypass enabled | min_ema_acc=%.2f | cooldown=%u tok | warmup=%u | jp_kana_min=%zu\\n\",\n"
        "                bc.min_ema_accepted_tokens, bc.cooldown_tokens, bc.warmup_calls, bc.jp_kana_min_count);\n"
        "    }"
    )
    out = out.replace(anc3, rep3, 1)

    # 4) Hook common_speculative_begin (extract prompt tail UTF-8 for Japanese text-only fast-path)
    anc4 = """void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }"""
    assert out.count(anc4) == 1, "Anchor 4 (common_speculative_begin) not unique"
    rep4 = (
        anc4
        + """
    if (spec->auto_bypass.is_enabled()) {
        std::string tail_utf8;
        if (spec->model_tgt_for_bypass != nullptr) {
            const llama_vocab * vocab = llama_model_get_vocab(spec->model_tgt_for_bypass);
            const size_t n_tok = prompt.size();
            const size_t beg = (n_tok > 256) ? (n_tok - 256) : 0;
            tail_utf8.reserve(1024);
            for (size_t i = beg; i < n_tok; ++i) {
                char buf[128];
                const int len = llama_token_to_piece(vocab, prompt[i], buf, sizeof(buf), 0, false);
                if (len > 0) {
                    tail_utf8.append(buf, static_cast<size_t>(std::min<int>(len, sizeof(buf))));
                }
            }
            if (tail_utf8.size() > kisn_dspark::kPromptTailScanBytes) {
                tail_utf8.erase(0, tail_utf8.size() - kisn_dspark::kPromptTailScanBytes);
            }
        }
        spec->auto_bypass.on_begin_turn(seq_id, tail_utf8);
    }"""
    )
    out = out.replace(anc4, rep4, 1)

    # 5) Hook common_speculative_process (detect multimodal/camera embeddings batch.embd != nullptr)
    anc5 = """bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }"""
    assert out.count(anc5) == 1, "Anchor 5 (common_speculative_process) not unique"
    rep5 = (
        anc5
        + """
    if (spec->auto_bypass.is_enabled() && batch.embd != nullptr && batch.n_tokens > 0 && batch.seq_id != nullptr) {
        for (int32_t k = 0; k < batch.n_tokens; ++k) {
            if (batch.n_seq_id != nullptr && batch.n_seq_id[k] > 0 && batch.seq_id[k] != nullptr) {
                spec->auto_bypass.on_process_batch(batch.seq_id[k][0], true);
            }
        }
    }"""
    )
    out = out.replace(anc5, rep5, 1)

    # 6) Hook common_speculative_draft (skip drafting cleanly when bypassed, record emitted draft)
    anc6 = """        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }"""
    assert out.count(anc6) == 1, "Anchor 6 (common_speculative_draft gate) not unique"
    rep6 = """        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting && spec->auto_bypass.should_bypass_draft(seq_id)) {
                dp.drafting = false;
                spec->impl_last[seq_id] = nullptr;
                continue;
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }"""
    out = out.replace(anc6, rep6, 1)

    anc6b = "                    spec->impl_last[seq_id] = impl.get();"
    assert out.count(anc6b) == 1, "Anchor 6b (impl_last set) not unique"
    out = out.replace(anc6b, anc6b + "\n                    spec->auto_bypass.on_draft_emitted(seq_id);", 1)

    # 7) Hook common_speculative_accept
    anc7 = "        impl->accept(seq_id, n_accepted, false);"
    assert out.count(anc7) == 1, "Anchor 7 (impl->accept) not unique"
    out = out.replace(anc7, anc7 + "\n        spec->auto_bypass.on_accept(seq_id, n_accepted);", 1)

    # 8) Hook common_speculative_print_stats
    anc8 = """void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }"""
    assert out.count(anc8) == 1, "Anchor 8 (print_stats) not unique"
    rep8 = (
        anc8
        + """
    if (spec->auto_bypass.is_enabled()) {
        const auto & st = spec->auto_bypass.stats();
        SPC_INF("KISN DSpark Auto-Bypass stats | bypassed_steps=%llu | jp_fastpath=%llu | low_acc=%llu | probe_reenter=%llu | probe_resume=%llu | vision_exempt=%llu\\n",
                (unsigned long long) st.bypassed_steps,
                (unsigned long long) st.jp_fastpath_triggers,
                (unsigned long long) st.low_acc_triggers,
                (unsigned long long) st.probe_reenter_count,
                (unsigned long long) st.probe_resume_count,
                (unsigned long long) st.vision_exempt_turns);
    }"""
    )
    out = out.replace(anc8, rep8, 1)
    return out


def main() -> None:
    assert kSrcSpecCpp.is_file(), f"Missing {kSrcSpecCpp}"
    assert kHeaderPath.is_file(), f"Missing {kHeaderPath}"

    dst_cpp = kLiveDir / "src" / "speculative_autobypass.cpp"
    dst_obj = kLiveDir / "speculative_autobypass.cpp.o"
    dst_so = kLiveDir / "libllama-common.so.0.4.1"

    patched = patch_speculative_cpp(kSrcSpecCpp.read_text(encoding="utf-8"))
    dst_cpp.write_text(patched, encoding="utf-8")
    print(f"[PATCH] Wrote {dst_cpp}", flush=True)

    # flags.make からコンパイルフラグ抽出
    flags_txt = (kBuildCommonDir / "CMakeFiles" / "llama-common.dir" / "flags.make").read_text(encoding="utf-8")
    cxx_defines = ""
    cxx_includes = ""
    cxx_flags = ""
    for line in flags_txt.splitlines():
        if line.startswith("CXX_DEFINES = "):
            cxx_defines = line.split(" = ", 1)[1]
        elif line.startswith("CXX_INCLUDES = "):
            cxx_includes = line.split(" = ", 1)[1]
        elif line.startswith("CXX_FLAGS = "):
            cxx_flags = line.split(" = ", 1)[1]

    compile_cmd = (
        f"/usr/bin/c++ {cxx_defines} -I{kLiveDir}/src {cxx_includes} {cxx_flags} "
        f"-Wall -Wextra -o {dst_obj} -c {dst_cpp}"
    )
    print("[COMPILE] speculative_autobypass.cpp ...", flush=True)
    subprocess.run(compile_cmd, shell=True, check=True, cwd=str(kBuildCommonDir))

    # link.txt をベースに speculative.cpp.o -> dst_obj、sampling.cpp.o -> ds41_v65/sampling.cpp.o、出力 -> dst_so へ置換
    link_txt = (kBuildCommonDir / "CMakeFiles" / "llama-common.dir" / "link.txt").read_text(encoding="utf-8").strip()
    link_cmd = link_txt.replace("../bin/libllama-common.so.0.4.1", str(dst_so))
    link_cmd = link_cmd.replace('"CMakeFiles/llama-common.dir/speculative.cpp.o"', str(dst_obj))
    if kV65SamplingObj.is_file():
        link_cmd = link_cmd.replace('"CMakeFiles/llama-common.dir/sampling.cpp.o"', str(kV65SamplingObj))

    # 既存 symlink ではなく新規実体へ置き換えるため先に unlink
    for name in ("libllama-common.so.0.4.1", "libllama-common.so.0", "libllama-common.so"):
        p = kLiveDir / name
        if p.is_symlink() or p.exists():
            p.unlink()

    print("[LINK] libllama-common.so.0.4.1 ...", flush=True)
    subprocess.run(link_cmd, shell=True, check=True, cwd=str(kBuildCommonDir))

    (kLiveDir / "libllama-common.so.0").symlink_to("libllama-common.so.0.4.1")
    (kLiveDir / "libllama-common.so").symlink_to("libllama-common.so.0")
    print(f"[DONE] Built {dst_so} ({dst_so.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
