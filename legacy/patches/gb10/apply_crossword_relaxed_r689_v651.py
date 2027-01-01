#!/usr/bin/env python3
"""KISNnoichigeki V6.5.1 — Opt-In Crossword Relaxed Acceptance Patch (`R689`) for `llama.cpp`.

このファイルの責務 (Responsibility):
  - `llama.cpp` の `common/sampling.cpp` (`common_sampler_sample_and_accept_n`) に対して、
    Crossword 緩和受理（opt-in）を適用する。
  - 環境変数 `LLAMA_SPEC_RELAX_TOPK`（例: `5`）および `LLAMA_SPEC_RELAX_MARGIN`（例: `2.0` logits）
    の**両方が設定されている場合のみ**有効化し、未設定時は元の厳密受理（Strict Acceptance）と完全同一動作を保つ。
  - 終了トークン（EOG / EOS）の誤通過を防ぐ安全ガード (`!llama_vocab_is_eog`) および、
    **Grammar 制約（事前・事後検証・lazy grammar を含む `gsmpl->grmr != nullptr`）と
    Reasoning Budget（`gsmpl->rbudget != nullptr`）が有効な場合は緩和受理を完全無効化する**安全ガードを内蔵する。
    *(2026-12-12 監査修正: 初期版の `!grammar_first` 単独検査は `grammar_first == false` 時の
    事後 Grammar 検証経路を迂回するリスクが指摘されたため、`gsmpl->grmr == nullptr` 必須検査へ強化。)*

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
kHardenedGuardMarker = "KISN_V651_R689_RELAX_V2_GRMR_GUARD"
kTargetFunc = (
    "std::vector<llama_token> common_sampler_sample_and_accept_n("
    "struct common_sampler * gsmpl, struct llama_context * ctx, "
    "const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {"
)
kOldLoop = """    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
"""
kLegacyWeakGuardLine = (
    "        if (!grammar_first && id != draft[i] && kisn_spec_relax_accepts(ctx, idxs[i], id, draft[i])) {\n"
    "            id = draft[i];  // KISN_V651_R689_RELAX: opt-in Crossword relaxed acceptance (never bypasses grammar)\n"
    "        }\n"
)


def _build_new_loop(has_rbudget: bool) -> str:
    """Build hardened loop disabling relaxation whenever any grammar or reasoning budget is configured."""
    constraint_guard = (
        "gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first"
        if has_rbudget
        else "gsmpl->grmr == nullptr && !grammar_first"
    )
    return (
        "    for (; i < draft.size(); i++) {\n"
        "        llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);\n"
        f"        // {kHardenedGuardMarker}: disable relaxation whenever ANY grammar (pre/post/lazy) or rbudget exists\n"
        f"        if ({constraint_guard} && id != draft[i] && kisn_spec_relax_accepts(ctx, idxs[i], id, draft[i])) {{\n"
        f"            id = draft[i];  // {kPatchMarker}: opt-in Crossword relaxed acceptance\n"
        "        }\n"
    )


def _build_hardened_guard_block(has_rbudget: bool) -> str:
    """Replacement guard lines when upgrading a legacy !grammar_first-only patched file."""
    constraint_guard = (
        "gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first"
        if has_rbudget
        else "gsmpl->grmr == nullptr && !grammar_first"
    )
    return (
        f"        // {kHardenedGuardMarker}: disable relaxation whenever ANY grammar (pre/post/lazy) or rbudget exists\n"
        f"        if ({constraint_guard} && id != draft[i] && kisn_spec_relax_accepts(ctx, idxs[i], id, draft[i])) {{\n"
        f"            id = draft[i];  // {kPatchMarker}: opt-in Crossword relaxed acceptance\n"
        "        }\n"
    )

kHelperCode = r"""// KISN_V651_R689_RELAX: Opt-in Crossword relaxed acceptance for speculative decoding.
// Both LLAMA_SPEC_RELAX_TOPK (> 1) and LLAMA_SPEC_RELAX_MARGIN (>= 0.0 logits) must be set;
// otherwise strict target sampler acceptance is preserved unchanged.
// Relaxation is additionally disabled whenever gsmpl->grmr != nullptr (pre/post/lazy grammar)
// or gsmpl->rbudget != nullptr (reasoning budget).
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
    """Apply KISN V6.5.1 R689 relaxed acceptance patch idempotently (and upgrade legacy guard)."""
    has_rbudget = ("->rbudget" in src_text) or ("* rbudget;" in src_text)
    if kHardenedGuardMarker in src_text:
        return src_text
    if kLegacyWeakGuardLine in src_text:
        return src_text.replace(kLegacyWeakGuardLine, _build_hardened_guard_block(has_rbudget), 1)
    if kPatchMarker in src_text or "R689" in src_text:
        raise RuntimeError(
            "Found an unrecognized pre-existing R689/KISN patch without the hardened grammar guard; "
            "inspect common/sampling.cpp manually before upgrading."
        )
    if src_text.count(kTargetFunc) != 1:
        raise RuntimeError(f"Expected 1 occurrence of target function, found {src_text.count(kTargetFunc)}")
    start = src_text.index(kTargetFunc)
    if src_text.count(kOldLoop, start) < 1 or (src_text.index(kOldLoop, start) - start) > 400:
        raise RuntimeError("Target acceptance loop not found immediately after function header")

    patched = src_text[:start] + kHelperCode + src_text[start:]
    start2 = patched.index(kTargetFunc)
    loop_pos = patched.index(kOldLoop, start2)
    patched = patched[:loop_pos] + _build_new_loop(has_rbudget) + patched[loop_pos + len(kOldLoop) :]
    if "#include <cstdlib>" not in patched:
        patched = "#include <cstdlib>\n" + patched
    if "#include <algorithm>" not in patched:
        patched = "#include <algorithm>\n" + patched
    return patched


def run_self_test() -> None:
    """Verify fresh patching, idempotency, rbudget detection, and legacy-guard upgrade."""
    sample_with_rbudget = (
        "struct common_sampler {\n"
        "    struct llama_sampler * grmr;\n"
        "    struct llama_sampler * rbudget;\n"
        "};\n\n"
        + kTargetFunc + "\n"
        "    size_t i = 0;\n"
        + kOldLoop
        + "        common_sampler_accept(gsmpl, id, true);\n"
        "    }\n}\n"
    )
    out1 = apply_patch(sample_with_rbudget)
    assert "gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first" in out1
    assert apply_patch(out1) == out1, "Idempotency check failed (with rbudget)"

    sample_no_rbudget = sample_with_rbudget.replace("    struct llama_sampler * rbudget;\n", "")
    out2 = apply_patch(sample_no_rbudget)
    assert "gsmpl->grmr == nullptr && !grammar_first" in out2
    assert "gsmpl->rbudget == nullptr" not in out2
    assert apply_patch(out2) == out2, "Idempotency check failed (without rbudget)"

    legacy_patched = (
        "struct common_sampler { struct llama_sampler * grmr; struct llama_sampler * rbudget; };\n"
        + kHelperCode
        + kTargetFunc + "\n"
        "    for (; i < draft.size(); i++) {\n"
        "        llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);\n"
        + kLegacyWeakGuardLine
        + "    }\n}\n"
    )
    upgraded = apply_patch(legacy_patched)
    assert kHardenedGuardMarker in upgraded
    assert "gsmpl->grmr == nullptr && gsmpl->rbudget == nullptr && !grammar_first" in upgraded
    assert kLegacyWeakGuardLine not in upgraded
    assert apply_patch(upgraded) == upgraded, "Idempotency check failed (upgraded)"
    print("[SELF_TEST_PASS] R689 hardened grammar/rbudget guard verified (3/3 cases PASS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply KISN V6.5.1 R689 Crossword Relaxed Acceptance patch")
    parser.add_argument("llama_src_dir", nargs="?", type=Path, help="Path to llama.cpp source root")
    parser.add_argument("--self-test", action="store_true", help="Run built-in patch verification tests")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.llama_src_dir is None:
        parser.error("llama_src_dir is required unless --self-test is passed")

    sampling_cpp = args.llama_src_dir / "common" / "sampling.cpp"
    original = sampling_cpp.read_text(encoding="utf-8")
    updated = apply_patch(original)
    if updated == original:
        print(f"[PATCH_SKIP] Already applied (hardened V2 guard): {sampling_cpp}")
        return
    sampling_cpp.write_text(updated, encoding="utf-8")
    print(f"[PATCH_OK] Applied KISN V6.5.1 R689 Crossword Relaxed Acceptance (hardened V2 guard) -> {sampling_cpp}")


if __name__ == "__main__":
    main()
