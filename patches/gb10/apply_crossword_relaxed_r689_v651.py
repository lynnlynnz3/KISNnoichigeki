#!/usr/bin/env python3
"""KISNnoichigeki V6.5.1 — Opt-In Crossword Relaxed Acceptance Patch (`R689`) for `llama.cpp`.

このファイルの責務 (Responsibility):
  - `llama.cpp` の `common/sampling.cpp` (`common_sampler_sample_and_accept_n`) に対して、
    Crossword 緩和受理（opt-in）を適用する。
  - 環境変数 `LLAMA_SPEC_RELAX_TOPK`（例: `5`）および `LLAMA_SPEC_RELAX_MARGIN`（例: `2.0` logits）
    の**両方が設定されている場合のみ**有効化し、未設定時は元の 100% 厳密一致（Lossless）と完全同一動作を保つ。
  - 終了トークン（EOG / EOS）の誤通過を防ぐ安全ガード (`!llama_vocab_is_eog`) を内蔵する。

ここでは扱わないこと (Out of Scope):
  - 意味的妥当性の最終監査や数値誤りの外部再検証（上位プロキシ／`ds41_crossword_v53` の責務）。
  - 既定値での動作変更（新機能は必ず opt-in）。

使い方:
  python3 apply_crossword_relaxed_r689_v651.py /path/to/llama.cpp
"""

from __future__ import annotations

import argparse
from pathlib import Path

kPatchMarker = "KISN_V651_R689_RELAX"
kTargetFunc = (
    "std::vector<llama_token> common_sampler_sample_and_accept_n("
    "struct common_sampler * gsmpl, struct llama_context * ctx, "
    "const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {"
)
kOldLoop = """    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
"""
kNewLoop = """    for (; i < draft.size(); i++) {
        llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (!grammar_first && id != draft[i] && kisn_spec_relax_accepts(ctx, idxs[i], id, draft[i])) {
            id = draft[i];  // KISN_V651_R689_RELAX: opt-in Crossword relaxed acceptance (never bypasses grammar)
        }
"""

kHelperCode = r"""// KISN_V651_R689_RELAX: Opt-in Crossword relaxed acceptance for speculative decoding.
// Both LLAMA_SPEC_RELAX_TOPK (> 1) and LLAMA_SPEC_RELAX_MARGIN (>= 0.0 logits) must be set;
// otherwise strict lossless acceptance is preserved unchanged.
struct kisn_spec_relax_config {
    int   top_k         = 0;     // Max 1-based rank allowed for draft token (0/1 = disabled)
    float margin_logits = 0.0f;  // Max logit gap (best_logit - draft_logit) allowed
};

static const kisn_spec_relax_config & kisn_spec_relax_from_env() {
    static const kisn_spec_relax_config cfg = [] {
        kisn_spec_relax_config c;
        const char * k_str = std::getenv("LLAMA_SPEC_RELAX_TOPK");
        const char * m_str = std::getenv("LLAMA_SPEC_RELAX_MARGIN");
        if (k_str && m_str) {
            c.top_k         = std::atoi(k_str);
            c.margin_logits = static_cast<float>(std::atof(m_str));
        }
        return c;
    }();
    return cfg;
}

static bool kisn_spec_relax_accepts(
        struct llama_context * ctx,
        int idx,
        llama_token target_best_token,
        llama_token draft_token) {
    const kisn_spec_relax_config & cfg = kisn_spec_relax_from_env();
    if (cfg.top_k <= 1 || cfg.margin_logits < 0.0f) {
        return false;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    // Safety invariant: never relax across an EOG/EOS boundary.
    if (llama_vocab_is_eog(vocab, target_best_token) || llama_vocab_is_eog(vocab, draft_token)) {
        return false;
    }
    const float * logits = llama_get_logits_ith(ctx, idx);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (!logits || draft_token < 0 || draft_token >= n_vocab) {
        return false;
    }
    const float draft_logit = logits[draft_token];
    float best_logit = draft_logit;
    int higher_count = 0;  // Number of tokens with strictly higher logit (= 1-based rank - 1)
    for (int v = 0; v < n_vocab; ++v) {
        if (logits[v] > draft_logit) {
            if (++higher_count >= cfg.top_k) {
                return false;
            }
            best_logit = std::max(best_logit, logits[v]);
        }
    }
    return (best_logit - draft_logit) <= cfg.margin_logits;
}

"""


def apply_patch(src_text: str) -> str:
    """Apply KISN V6.5.1 R689 relaxed acceptance patch idempotently."""
    if kPatchMarker in src_text or "R689" in src_text:
        return src_text
    if src_text.count(kTargetFunc) != 1:
        raise RuntimeError(f"Expected 1 occurrence of target function, found {src_text.count(kTargetFunc)}")
    start = src_text.index(kTargetFunc)
    if src_text.count(kOldLoop, start) < 1 or (src_text.index(kOldLoop, start) - start) > 400:
        raise RuntimeError("Target acceptance loop not found immediately after function header")

    patched = src_text[:start] + kHelperCode + src_text[start:]
    start2 = patched.index(kTargetFunc)
    loop_pos = patched.index(kOldLoop, start2)
    patched = patched[:loop_pos] + kNewLoop + patched[loop_pos + len(kOldLoop) :]
    if "#include <cstdlib>" not in patched:
        patched = "#include <cstdlib>\n" + patched
    if "#include <algorithm>" not in patched:
        patched = "#include <algorithm>\n" + patched
    return patched


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply KISN V6.5.1 R689 Crossword Relaxed Acceptance patch")
    parser.add_argument("llama_src_dir", type=Path, help="Path to llama.cpp source root")
    args = parser.parse_args()

    sampling_cpp = args.llama_src_dir / "common" / "sampling.cpp"
    original = sampling_cpp.read_text(encoding="utf-8")
    updated = apply_patch(original)
    if updated == original:
        print(f"[PATCH_SKIP] Already applied: {sampling_cpp}")
        return
    sampling_cpp.write_text(updated, encoding="utf-8")
    print(f"[PATCH_OK] Applied KISN V6.5.1 R689 Crossword Relaxed Acceptance -> {sampling_cpp}")


if __name__ == "__main__":
    main()
