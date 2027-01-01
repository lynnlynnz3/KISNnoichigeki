#!/usr/bin/env python3
"""Kimi-K3.1-Pro 向けに「中間層の仮 hidden 合成＋終盤の元行列仕上げ」を opt-in 追加するパッチ。

責務:
  src/models/kimi-k31.cpp に以下の 2 系統のショートカット機構を opt-in で追加する。
  環境変数 LLAMA_KIMI_SHORTCUT_END_LAYER (< 0 または未設定) のとき、計算グラフは上流と 100% 同一。

  1. 中間層 top-K 有意方向絞り込み (LLAMA_KIMI_SHORTCUT_MID_TOPK):
     start_layer <= il <= end_layer の層で routed MoE の top-16 を上位 K 個へ絞り、
     正規化済みルータ重みで仮 hidden を合成する。序盤 (1..start-1) と終盤 (end+1..92) は
     フル top-16 の元行列で収束・仕上げを行う。
  2. 中間層 MoE スキップ＋漸化式残差合成 (LLAMA_KIMI_SHORTCUT_SKIP_STRIDE,
     LLAMA_KIMI_SHORTCUT_REUSE_ALPHA):
     start_layer <= il <= end_layer かつ (il - start_layer) % skip_stride != 0 の層で
     routed MoE (100GbE/NVMe 読出) を完全に飛ばし、GPU 常駐の Shared Expert 出力に
     直近実行層の routed MoE 出力を reuse_alpha 倍で加算して仮 hidden を合成する。

安全不変条件:
  - DSpark が参照する層 [76, 80, 84, 88, 92] を保護するため、既定テストでは end_layer <= 75 を推奨。
  - prev_routed_moe_out は同一 ggml グラフ内で直前層が生成した [n_embd, n_tokens] テンソルのみ参照する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

MARKER = "KIMI_HIDDEN_SHORTCUT_OPTIN"
GRAPH_MARKER = "KIMI_HIDDEN_SHORTCUT_TOPK_BOUND"

OLD_GRAPH_AGG = "    const uint32_t n_expert_used_il = hparams.n_expert_used(il);"
NEW_GRAPH_AGG = (
    "    // KIMI_HIDDEN_SHORTCUT_TOPK_BOUND: caller が n_expert_used < hparams.n_expert_used(il) を渡した際も範囲外 view を防ぐ\n"
    "    const uint32_t n_expert_used_il = std::min<uint32_t>(hparams.n_expert_used(il), static_cast<uint32_t>(n_expert_used));"
)

OLD_CALL_SITE = """    ggml_tensor * prev_sel = nullptr;

    for (int il = 0; il < n_layer; ++il) {"""

NEW_CALL_SITE = """    ggml_tensor * prev_sel = nullptr;
    ggml_tensor * prev_routed_moe = nullptr; // KIMI_HIDDEN_SHORTCUT_OPTIN: 漸化式合成用の直前層 routed MoE 出力

    // KIMI_HIDDEN_SHORTCUT_OPTIN: 中間層の仮 hidden 合成ショートカット設定 (未設定時は完全無効)
    struct kimi_hidden_shortcut_config {
        int   start_layer = 0;
        int   end_layer   = -1;
        int   mid_topk    = 0;
        int   skip_stride = 1;
        float reuse_alpha = 0.0f;
    };
    static const kimi_hidden_shortcut_config sc_cfg = [] {
        constexpr int   kDisabledEndLayer = -1;
        constexpr int   kDefaultStride    = 1;
        constexpr float kDefaultAlpha     = 0.0f;
        kimi_hidden_shortcut_config c;
        c.end_layer   = kDisabledEndLayer;
        c.skip_stride = kDefaultStride;
        c.reuse_alpha = kDefaultAlpha;
        const char * env_s = std::getenv("LLAMA_KIMI_SHORTCUT_START_LAYER");
        const char * env_e = std::getenv("LLAMA_KIMI_SHORTCUT_END_LAYER");
        const char * env_k = std::getenv("LLAMA_KIMI_SHORTCUT_MID_TOPK");
        const char * env_t = std::getenv("LLAMA_KIMI_SHORTCUT_SKIP_STRIDE");
        const char * env_a = std::getenv("LLAMA_KIMI_SHORTCUT_REUSE_ALPHA");
        if (env_s && env_s[0]) { c.start_layer = std::max(0, std::atoi(env_s)); }
        if (env_e && env_e[0]) { c.end_layer   = std::atoi(env_e); }
        if (env_k && env_k[0]) { c.mid_topk    = std::max(0, std::atoi(env_k)); }
        if (env_t && env_t[0]) { c.skip_stride = std::max(1, std::atoi(env_t)); }
        if (env_a && env_a[0]) { c.reuse_alpha = static_cast<float>(std::atof(env_a)); }
        if (c.end_layer >= c.start_layer && (c.mid_topk > 0 || c.skip_stride > 1)) {
            std::fprintf(
                stderr,
                "KIMI_HIDDEN_SHORTCUT: enabled layers=[%d..%d] mid_topk=%d skip_stride=%d reuse_alpha=%.3f\\n",
                c.start_layer, c.end_layer, c.mid_topk, c.skip_stride, c.reuse_alpha);
        }
        return c;
    }();

    for (int il = 0; il < n_layer; ++il) {"""

OLD_MOE_DISPATCH = """        } else {
            cur = build_latent_moe(cur, layer, n_embd_latent, il);
        }"""

NEW_MOE_DISPATCH = """        } else {
            const bool in_shortcut_band = (sc_cfg.end_layer >= sc_cfg.start_layer) &&
                                          (il >= sc_cfg.start_layer) &&
                                          (il <= sc_cfg.end_layer);
            const bool skip_routed_moe = in_shortcut_band &&
                                         (sc_cfg.skip_stride > 1) &&
                                         (((il - sc_cfg.start_layer) % sc_cfg.skip_stride) != 0);
            if (skip_routed_moe) {
                // 中間層の routed MoE (RDMA/NVMe) を省略し、常駐 Shared Expert + 直前層 MoE の漸化式で仮 hidden 差分を合成
                ggml_tensor * synth_out = nullptr;
                if (layer.ffn_gate_shexp) {
                    ggml_tensor * g = build_lora_mm(layer.ffn_gate_shexp, cur);
                    ggml_tensor * u = build_lora_mm(layer.ffn_up_shexp,   cur);
                    ggml_tensor * sh = kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta);
                    sh = build_lora_mm(layer.ffn_down_shexp, sh);
                    cb(sh, "ffn_shexp", il);
                    synth_out = sh;
                }
                if (prev_routed_moe != nullptr && sc_cfg.reuse_alpha != 0.0f) {
                    ggml_tensor * reused = ggml_scale(ctx0, prev_routed_moe, sc_cfg.reuse_alpha);
                    synth_out = synth_out ? ggml_add(ctx0, synth_out, reused) : reused;
                }
                GGML_ASSERT(synth_out != nullptr && "shortcutted MoE layer requires shexp or prev_routed_moe");
                cb(synth_out, "ffn_out", il);
                cur = synth_out;
            } else {
                const int64_t eff_topk = (in_shortcut_band && sc_cfg.mid_topk > 0)
                    ? std::min<int64_t>(sc_cfg.mid_topk, hparams.n_expert_used())
                    : static_cast<int64_t>(hparams.n_expert_used());

                ggml_tensor * identity = cur;
                ggml_tensor * routed_in = layer.ffn_routed_down
                    ? build_lora_mm(layer.ffn_routed_down, cur)
                    : cur;
                ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, identity);
                cb(logits, "ffn_moe_logits", il);

                ggml_tensor * moe_out = build_moe_ffn(routed_in,
                    nullptr,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    hparams.n_expert,
                    eff_topk,
                    LLM_FFN_SITU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    logits);
                cb(moe_out, "ffn_moe_out", il);

                if (layer.ffn_routed_norm) {
                    moe_out = build_norm(moe_out, layer.ffn_routed_norm, NULL, LLM_NORM_RMS, il);
                }
                if (layer.ffn_routed_up) {
                    moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
                }
                prev_routed_moe = moe_out;

                if (layer.ffn_gate_shexp) {
                    ggml_tensor * g = build_lora_mm(layer.ffn_gate_shexp, identity);
                    ggml_tensor * u = build_lora_mm(layer.ffn_up_shexp,   identity);
                    ggml_tensor * sh = kimi_k31_situ(ctx0, g, u, hparams.situ_beta, hparams.situ_linear_beta);
                    sh = build_lora_mm(layer.ffn_down_shexp, sh);
                    cb(sh, "ffn_shexp", il);
                    moe_out = ggml_add(ctx0, moe_out, sh);
                }
                cb(moe_out, "ffn_out", il);
                cur = moe_out;
            }
        }"""


def patch_kimi_model(root: Path) -> None:
    path = root / "src" / "models" / "kimi-k31.cpp"
    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"SKIP (already patched): {path}")
        return
    if "#include <cstdio>" not in text:
        text = "#include <cstdio>\n" + text
    if "#include <cstdlib>" not in text:
        text = "#include <cstdlib>\n" + text
    if text.count(OLD_CALL_SITE) != 1:
        raise RuntimeError(f"Expected 1 call-site anchor in {path}, found {text.count(OLD_CALL_SITE)}")
    if text.count(OLD_MOE_DISPATCH) != 1:
        raise RuntimeError(f"Expected 1 MoE dispatch anchor in {path}, found {text.count(OLD_MOE_DISPATCH)}")
    text = text.replace(OLD_CALL_SITE, NEW_CALL_SITE, 1)
    text = text.replace(OLD_MOE_DISPATCH, NEW_MOE_DISPATCH, 1)
    path.write_text(text, encoding="utf-8")
    print(f"PATCHED: {path}")


def patch_llama_graph(root: Path) -> None:
    path = root / "src" / "llama-graph.cpp"
    text = path.read_text(encoding="utf-8")
    if GRAPH_MARKER in text:
        print(f"SKIP (already patched): {path}")
        return
    count = text.count(OLD_GRAPH_AGG)
    if count != 1:
        raise RuntimeError(f"Expected 1 n_expert_used_il anchor in {path}, found {count}")
    text = text.replace(OLD_GRAPH_AGG, NEW_GRAPH_AGG, 1)
    path.write_text(text, encoding="utf-8")
    print(f"PATCHED: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply opt-in Kimi-K3.1 provisional hidden shortcut patch")
    parser.add_argument("--root", required=True, help="Path to llama.cpp source tree")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    patch_kimi_model(root)
    patch_llama_graph(root)
    print("KIMI_HIDDEN_SHORTCUT_PATCH_OK")


if __name__ == "__main__":
    main()
