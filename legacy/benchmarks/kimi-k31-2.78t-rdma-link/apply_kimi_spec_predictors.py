#!/usr/bin/env python3
"""Kimi-K3.1-Pro 向けにワークツリーの既検証予測器 (R689 + R665/R714) を opt-in 適用するパッチ。

責務:
  1. common/sampling.cpp に R689 の「緩い受理 (Relaxed Acceptance)」を opt-in 追加する。
     - LLAMA_SPEC_RELAX_TOPK と LLAMA_SPEC_RELAX_MARGIN の両方が指定されたときのみ有効。
     - EOG (終了トークン) の不一致は安全のため絶対に緩めない。
  2. common/speculative.cpp の DSpark draft ループに R665/R714 相当の
     「確信度連動の動的ブロック長制御 (Confidence-Gated DSpark Truncation)」を opt-in 追加する。
     - LLAMA_DSPARK_MIN_P_CHAIN (> 0) が指定されたときのみ有効。
     - DSpark の top-10 候補 logit から各位置の局所 softmax 確信度 p_top1 を計算し、
       累積積 p_chain がしきい値を下回った時点で残りの低確信度スロットを打ち切る。
     - 2.78T Kimi では余分なドラフト 1 トークンごとに 92 層の RDMA/NVMe 読出が増えるため、
       低確信度のときは基本長 (LLAMA_DSPARK_BASE_TOKENS) に抑え、高確信度のときだけ
       ネイティブ最大 block_size=7 まで同時確定を狙う。

ここでは扱わないこと:
  - モデルの重み変更、RDMA 転送経路の変更、ベンチマークの実行。
  - 環境変数が未設定の通常実行の挙動は 100% 変えない。
"""

from __future__ import annotations

import argparse
from pathlib import Path

SAMPLING_MARKER = "KIMI_SPEC_RELAX_R689"
SPECULATIVE_MARKER = "KIMI_DSPARK_CONF_GATE_R665"

SAMPLING_FUNC = (
    "std::vector<llama_token> common_sampler_sample_and_accept_n("
    "struct common_sampler * gsmpl, struct llama_context * ctx, "
    "const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {"
)

SAMPLING_OLD_LOOP = """    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);"""

SAMPLING_NEW_LOOP = """    for (; i < draft.size(); i++) {
        llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (id != draft[i] && kimi_spec_relax_accepts(ctx, vocab, idxs[i], id, draft[i])) {
            id = draft[i]; // KIMI_SPEC_RELAX_R689: 本体が僅差で許容する draft を受理して同時確定を伸ばす
        }

        common_sampler_accept(gsmpl, id, true);"""

SAMPLING_HELPER = r"""// KIMI_SPEC_RELAX_R689: R689 の緩い受理を opt-in で提供する補助関数。
// 環境変数 LLAMA_SPEC_RELAX_TOPK (> 1) と LLAMA_SPEC_RELAX_MARGIN (>= 0) の両方が設定されたときだけ有効。
// 安全不変条件: 本体 1 位または draft のいずれかが EOG トークンのときは、誤終了や停止漏れを防ぐため絶対に緩めない。
struct kimi_spec_relax_config {
    int   top_k_rank_limit = 0;
    float max_logit_margin = 0.0f;
};

static const kimi_spec_relax_config & kimi_spec_relax_get_config() {
    static const kimi_spec_relax_config cfg = [] {
        constexpr int kDefaultDisabledTopK = 0;
        constexpr float kDefaultDisabledMargin = 0.0f;
        kimi_spec_relax_config out;
        out.top_k_rank_limit = kDefaultDisabledTopK;
        out.max_logit_margin = kDefaultDisabledMargin;
        const char * env_k = std::getenv("LLAMA_SPEC_RELAX_TOPK");
        const char * env_m = std::getenv("LLAMA_SPEC_RELAX_MARGIN");
        if (env_k != nullptr && env_k[0] != '\0' && env_m != nullptr && env_m[0] != '\0') {
            out.top_k_rank_limit = std::atoi(env_k);
            out.max_logit_margin = static_cast<float>(std::atof(env_m));
            std::fprintf(
                stderr,
                "KIMI_SPEC_RELAX_R689: enabled top_k=%d max_logit_margin=%.3f\n",
                out.top_k_rank_limit,
                out.max_logit_margin);
        }
        return out;
    }();
    return cfg;
}

static bool kimi_spec_relax_accepts(
    struct llama_context * ctx,
    const struct llama_vocab * vocab,
    int idx,
    llama_token target_top1_token,
    llama_token draft_token) {
    const kimi_spec_relax_config & cfg = kimi_spec_relax_get_config();
    if (cfg.top_k_rank_limit <= 1 || cfg.max_logit_margin < 0.0f) {
        return false;
    }
    if (llama_vocab_is_eog(vocab, target_top1_token) || llama_vocab_is_eog(vocab, draft_token)) {
        return false;
    }
    const float * logits = llama_get_logits_ith(ctx, idx);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (logits == nullptr || draft_token < 0 || draft_token >= n_vocab) {
        return false;
    }
    const float draft_logit = logits[draft_token];
    float best_logit = draft_logit;
    int higher_count = 0;
    for (int v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (lv > draft_logit) {
            higher_count += 1;
            if (higher_count >= cfg.top_k_rank_limit) {
                return false;
            }
            if (lv > best_logit) {
                best_logit = lv;
            }
        }
    }
    return (best_logit - draft_logit) <= cfg.max_logit_margin;
}

"""

SPEC_OLD_BLOCK = """            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }"""

SPEC_NEW_BLOCK = """            // KIMI_DSPARK_CONF_GATE_R665: R665/R714 の確信度連動ドラフト長制御 (opt-in)。
            // LLAMA_DSPARK_MIN_P_CHAIN > 0 が設定されたとき、top-k 候補 logit から局所 softmax の
            // top-1 確率積 p_chain を追跡し、低確信度スロットを 2.78T 検証前に打ち切る。
            struct kimi_dspark_gate_config {
                int32_t base_tokens = 0;
                float   min_p_chain = 0.0f;
                bool    all_or_none = false;
            };
            static const kimi_dspark_gate_config gate_cfg = [] {
                constexpr int32_t kDefaultBaseTokens = 0;
                constexpr float   kDefaultMinPChain  = 0.0f;
                kimi_dspark_gate_config c;
                c.base_tokens = kDefaultBaseTokens;
                c.min_p_chain = kDefaultMinPChain;
                const char * env_p = std::getenv("LLAMA_DSPARK_MIN_P_CHAIN");
                const char * env_b = std::getenv("LLAMA_DSPARK_BASE_TOKENS");
                const char * env_a = std::getenv("LLAMA_DSPARK_ALL_OR_NONE");
                if (env_p != nullptr && env_p[0] != '\\0') {
                    c.min_p_chain = static_cast<float>(std::atof(env_p));
                }
                if (env_b != nullptr && env_b[0] != '\\0') {
                    c.base_tokens = std::max<int32_t>(0, std::atoi(env_b));
                }
                if (env_a != nullptr && env_a[0] != '\\0') {
                    c.all_or_none = (std::atoi(env_a) != 0);
                }
                if (c.min_p_chain > 0.0f) {
                    LOG_INF("KIMI_DSPARK_CONF_GATE_R665: enabled base_tokens=%d min_p_chain=%.3f all_or_none=%d\\n",
                            c.base_tokens, c.min_p_chain, c.all_or_none ? 1 : 0);
                }
                return c;
            }();

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            float p_chain = 1.0f;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                // R714 と同様に追加直後に確信度積を判定する（次の低確信度スロットを送らない）。
                if (gate_cfg.min_p_chain > 0.0f && cur_p->size > 0) {
                    const float top1_logit = cur_p->data[0].logit;
                    float exp_sum = 0.0f;
                    for (size_t k = 0; k < cur_p->size; ++k) {
                        exp_sum += std::exp(cur_p->data[k].logit - top1_logit);
                    }
                    const float p_top1 = exp_sum > 0.0f ? (1.0f / exp_sum) : 0.0f;
                    p_chain *= p_top1;

                    const int32_t n_now = static_cast<int32_t>(result.size());
                    const bool at_decision = gate_cfg.all_or_none
                        ? (n_now == gate_cfg.base_tokens)
                        : (n_now >= gate_cfg.base_tokens);
                    if (at_decision && p_chain < gate_cfg.min_p_chain) {
                        break;
                    }
                }
            }"""


def patch_sampling(root: Path) -> None:
    path = root / "common" / "sampling.cpp"
    text = path.read_text(encoding="utf-8")
    if SAMPLING_MARKER in text:
        print(f"SKIP (already patched): {path}")
        return
    if text.count(SAMPLING_FUNC) != 1:
        raise RuntimeError(f"Expected 1 occurrence of sampling function in {path}")
    func_pos = text.index(SAMPLING_FUNC)
    if text.count(SAMPLING_OLD_LOOP, func_pos) < 1:
        raise RuntimeError(f"Expected accept loop after function header in {path}")
    loop_pos = text.index(SAMPLING_OLD_LOOP, func_pos)
    if loop_pos - func_pos > 600:
        raise RuntimeError(f"Accept loop unexpectedly far from function header in {path}")

    if "#include <cstdio>" not in text:
        text = "#include <cstdio>\n" + text
    if "#include <cstdlib>" not in text:
        text = "#include <cstdlib>\n" + text

    func_pos = text.index(SAMPLING_FUNC)
    text = text[:func_pos] + SAMPLING_HELPER + text[func_pos:]
    func_pos = text.index(SAMPLING_FUNC)
    loop_pos = text.index(SAMPLING_OLD_LOOP, func_pos)
    text = text[:loop_pos] + SAMPLING_NEW_LOOP + text[loop_pos + len(SAMPLING_OLD_LOOP) :]
    path.write_text(text, encoding="utf-8")
    print(f"PATCHED: {path}")


def patch_speculative(root: Path) -> None:
    path = root / "common" / "speculative.cpp"
    text = path.read_text(encoding="utf-8")
    if SPECULATIVE_MARKER in text:
        print(f"SKIP (already patched): {path}")
        return
    count = text.count(SPEC_OLD_BLOCK)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence of DSpark draft loop in {path}, found {count}")
    text = text.replace(SPEC_OLD_BLOCK, SPEC_NEW_BLOCK, 1)
    path.write_text(text, encoding="utf-8")
    print(f"PATCHED: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply opt-in R689 relaxed acceptance and R665/R714 DSpark confidence gating"
    )
    parser.add_argument("--root", required=True, help="Path to llama.cpp source tree")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    patch_sampling(root)
    patch_speculative(root)
    print("ALL_KIMI_SPEC_PREDICTOR_PATCHES_APPLIED_OK")


if __name__ == "__main__":
    main()
