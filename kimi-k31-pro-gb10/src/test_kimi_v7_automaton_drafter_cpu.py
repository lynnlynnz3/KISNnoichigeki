#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Gate-1 CPU Verification Suite for KISNnoichigeki V7.5 C++ Product Automaton Drafter & Logit Guard.

検証項目 (9 Contracts):
  1. UTF-8 8 状態 RFC-3629 DFA (3 バイト漢字の途中崩壊 0% 保証)
  2. Anti-Echo DFA (ユーザー質問先頭の丸コピー遮断・正当回答とコード編集の無誤検知)
  3. Periodic Cycle-Breaker DFA (while=while / 2.30時間= / 11-tok 周期の遮断・インデント/罫線の無誤検知)
  4. Code-Fence Syntax PDA (Q09 `list[int, target: int)` と Q10 未閉単一行クォート改行の阻止・正常 Python 保護)
  5. Aho-Corasick Policy DFA (トークン境界を跨ぐ禁止語遷移の完全遮断)
  6. Static + Online Hippocampus Kimi-WFSA (.kwfsa 原子保存・再読込・マージ一致・高次バックオフ優先)
  7. Hybrid DSpark-Guided Fusion & Pure Automaton Mode (トポロジ順・合意ノード・strict_mask・エコー枝刈り)
  8. All-Masked Deadlock Safety Invariant (全候補違反時の安全フォールバック)
  9. Full Kimi 163,840-Vocab Latency Gate (登録・ツリー生成・T=16 ロジットマスク実測)
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kimi_v7_product_automaton_bridge import (
    KimiProductAutomatonEngine,
    kAutoGuardAllBits,
    kAutoGuardAntiEchoBit,
    kAutoGuardCycleBreakerBit,
    kAutoGuardPolicyDfaBit,
    kAutoGuardSyntaxPdaBit,
    kAutoGuardUtf8Bit,
    kAutoModeHybridDsparkGuided,
    kAutoModePureAutomaton,
    kAutoNodeSrcConsensus,
    kAutoNodeSrcSam,
    kAutoNodeSrcWfsa,
)


def _compile_test_library() -> Path:
    """テスト対象の C++ ライブラリを `-Wall -Wextra -Werror` ゼロ警告でコンパイルする。"""
    src = THIS_DIR / "kimi_v7_automaton_drafter.cpp"
    is_mac = sys.platform == "darwin"
    out_path = Path("/tmp/libkimi_v7_automaton_drafter_test.dylib" if is_mac else "/tmp/libkimi_v7_automaton_drafter_test.so")

    if is_mac:
        compiler = "/Library/Developer/CommandLineTools/usr/bin/clang++"
        if not Path(compiler).exists():
            compiler = "clang++"
        cmd = [
            compiler,
            "-isysroot",
            "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(out_path),
        ]
    else:
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(out_path),
        ]
    subprocess.run(cmd, check=True)
    return out_path


def _build_toy_vocab() -> tuple[dict[int, bytes], dict[str, int]]:
    """テスト用の明確なミニ語彙テーブル `(id_to_bytes, str_to_id)` を構築する。"""
    b_futsu = "沸".encode("utf-8")  # E6 B2 B8
    entries: list[tuple[str, bytes]] = [
        ("a", b"a"),
        ("futsu_b0", b_futsu[:1]),
        ("futsu_b1", b_futsu[1:2]),
        ("futsu_b2", b_futsu[2:3]),
        ("space", b" "),
        ("cont_80", b"\x80"),
        ("fence", b"```"),
        ("bt1", b"`"),
        ("bt2", b"``"),
        ("py_nl", b"python\n"),
        ("def_bs", b"def binary_search("),
        ("nums_list", b"nums: list["),
        ("int_arg", b"int, target: int"),
        ("rparen", b")"),
        ("rbrack", b"]"),
        ("colon_nl", b":\n"),
        ("raise_str", b"raise RuntimeError('Failed to fetch records after retries"),
        ("nl", b"\n"),
        ("squote_rparen", b"')\n"),
        ("comment_bad", b"# don't break ) [\n"),
        ("comment_open", b"# "),
        ("triple_dquote", b'"""'),
        ("nums_mid", b"nums[mid"),
        ("esc_squote", b"\\'"),
        ("squote", b"'"),
        ("while", b"while"),
        ("eq", b" = "),
        ("indent4", b"    "),
        ("md_sep", b"|---"),
        ("FORB", b"FORB"),
        ("IDDEN_", b"IDDEN_"),
        ("SECRET", b"SECRET"),
        ("SAFE", b"SAFE"),
        ("q0", "富士山".encode("utf-8")),
        ("q1", "の".encode("utf-8")),
        ("q2", "頂上".encode("utf-8")),
        ("q3", "で".encode("utf-8")),
        ("q4", "水".encode("utf-8")),
        ("q5", "が".encode("utf-8")),
        ("q6", "沸騰".encode("utf-8")),
        ("q7", "する".encode("utf-8")),
        ("q8", "温度".encode("utf-8")),
        ("ans_alt", "は約87℃です。".encode("utf-8")),
        ("t_ha", "は".encode("utf-8")),
        ("t_kiatsu", "気圧".encode("utf-8")),
        ("t_low", "が低いため、".encode("utf-8")),
        ("t_boil", "沸点は約87℃です。".encode("utf-8")),
        ("temp_86", "86℃".encode("utf-8")),
        ("temp_87", "87℃".encode("utf-8")),
        ("dot", b"."),
        ("d5", b"5"),
        ("eog", b""),
    ]
    id_to_b: dict[int, bytes] = {}
    name_to_id: dict[str, int] = {}
    for idx, (name, raw) in enumerate(entries):
        id_to_b[idx] = raw
        name_to_id[name] = idx
    return id_to_b, name_to_id


def test_1_utf8_dfa(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        # Ground state: continuation byte 0x80 must be masked even with logit=99.0
        lg0 = np.full((V,), -5.0, dtype=np.float32)
        lg0[m["cont_80"]] = 99.0
        lg0[m["space"]] = 5.0
        out0 = eng.mask_single_logits_1d(lg0, guard_flags=kAutoGuardUtf8Bit)
        assert int(np.argmax(out0)) == m["space"] and out0[m["cont_80"]] < -1e8

        # Tree [E6 -> B2]: node 0 (after E6) must reject ASCII space (99.0) and accept B2;
        # node 1 (after B2) must reject ASCII 'a' (99.0) and accept B8 to finish '沸'!
        lg_t = np.full((2, V), -5.0, dtype=np.float32)
        lg_t[0, m["space"]] = 99.0
        lg_t[0, m["futsu_b1"]] = 8.0
        lg_t[1, m["a"]] = 99.0
        lg_t[1, m["futsu_b2"]] = 7.0
        masked, st = eng.mask_tree_logits(lg_t, [m["futsu_b0"], m["futsu_b1"]], [-1, 0], guard_flags=kAutoGuardUtf8Bit)
        assert int(np.argmax(masked[0])) == m["futsu_b1"], f"UTF-8 state 3 failed: {int(np.argmax(masked[0]))}"
        assert int(np.argmax(masked[1])) == m["futsu_b2"], f"UTF-8 state 1 failed: {int(np.argmax(masked[1]))}"
        assert st["utf8_masked_nodes"] == 2
    print("[PASS] TEST 1: UTF-8 8-state RFC-3629 DFA")


def test_2_anti_echo_dfa(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    user_q = [m["q0"], m["q1"], m["q2"], m["q3"], m["q4"], m["q5"], m["q6"], m["q7"], m["q8"]]
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        # After echoing 6 tokens (q0..q5), logit for q6 (next echo token) must be masked!
        lg = np.full((1, V), -5.0, dtype=np.float32)
        lg[0, m["q6"]] = 20.0
        lg[0, m["ans_alt"]] = 10.0
        masked, st = eng.mask_tree_logits(
            lg,
            [m["q5"]],
            [-1],
            generated_prefix_tokens=user_q[:5],
            user_turn_tokens=user_q,
            guard_flags=kAutoGuardAntiEchoBit | kAutoGuardSyntaxPdaBit,
            anti_echo_min_match_tokens=6,
        )
        assert int(np.argmax(masked[0])) == m["ans_alt"], "Anti-Echo failed to block 7th echoed token"
        assert st["anti_echo_banned_tokens"] == 1

        # Inside code fence, copying prompt tokens must NOT be falsely blocked!
        masked_code, st_code = eng.mask_tree_logits(
            lg,
            [m["q5"]],
            [-1],
            generated_prefix_tokens=[m["fence"], m["py_nl"]] + user_q[:5],
            user_turn_tokens=user_q,
            guard_flags=kAutoGuardAntiEchoBit | kAutoGuardSyntaxPdaBit,
            anti_echo_min_match_tokens=6,
        )
        assert int(np.argmax(masked_code[0])) == m["q6"], "Anti-Echo falsely blocked tokens inside code fence"
        assert st_code["anti_echo_banned_tokens"] == 0
    print("[PASS] TEST 2: Anti-Echo DFA (blocks verbatim question echo, preserves code blocks)")


def test_3_cycle_breaker_dfa(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        # "while = while\n" repeated twice (period 4) -> 3rd "while" MUST be banned!
        blk = [m["while"], m["eq"], m["while"], m["nl"]]
        gen_pfx = blk + blk[:-1]  # plus anchor = m["nl"] -> full 2 copies!
        lg = np.full((1, V), -5.0, dtype=np.float32)
        lg[0, m["while"]] = 25.0
        lg[0, m["SAFE"]] = 5.0
        masked, st = eng.mask_tree_logits(
            lg,
            [m["nl"]],
            [-1],
            generated_prefix_tokens=gen_pfx,
            guard_flags=kAutoGuardCycleBreakerBit,
            cycle_max_period_tokens=16,
        )
        assert int(np.argmax(masked[0])) == m["SAFE"], "Cycle-Breaker failed to stop 'while = while\\n' loop"
        assert st["cycle_banned_tokens"] >= 1

        # Indentation ("    " x 4) and Markdown divider ("|---" x 4) must NOT be falsely blocked!
        lg_ind = np.full((1, V), -5.0, dtype=np.float32)
        lg_ind[0, m["indent4"]] = 20.0
        lg_ind[0, m["SAFE"]] = 5.0
        m_ind, st_ind = eng.mask_tree_logits(
            lg_ind,
            [m["indent4"]],
            [-1],
            generated_prefix_tokens=[m["indent4"]] * 4,
            guard_flags=kAutoGuardCycleBreakerBit,
        )
        assert int(np.argmax(m_ind[0])) == m["indent4"] and st_ind["cycle_banned_tokens"] == 0

        # Backtick fence loop (``` x 4) MUST be caught (fixes Q09 backtick runaway)!
        lg_bt = np.full((1, V), -5.0, dtype=np.float32)
        lg_bt[0, m["fence"]] = 20.0
        lg_bt[0, m["SAFE"]] = 5.0
        m_bt, st_bt = eng.mask_tree_logits(
            lg_bt,
            [m["fence"]],
            [-1],
            generated_prefix_tokens=[m["fence"]] * 3,
            guard_flags=kAutoGuardCycleBreakerBit,
        )
        assert int(np.argmax(m_bt[0])) == m["SAFE"] and st_bt["cycle_banned_tokens"] >= 1
    print("[PASS] TEST 3: Periodic Cycle-Breaker DFA (kills loops, protects indentation & Markdown)")


def test_4_syntax_pda(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        # Q09 regression: ```python\ndef binary_search(nums: list[int, target: int  -> ')' MUST be banned, ']' allowed!
        q09_prefix = [m["fence"], m["py_nl"], m["def_bs"], m["nums_list"]]
        lg_q09 = np.full((1, V), -5.0, dtype=np.float32)
        lg_q09[0, m["rparen"]] = 30.0  # Illegal ')' closing '['
        lg_q09[0, m["rbrack"]] = 12.0  # Legal ']' closing '['
        m_q09, st_q09 = eng.mask_tree_logits(
            lg_q09,
            [m["int_arg"]],
            [-1],
            generated_prefix_tokens=q09_prefix,
            guard_flags=kAutoGuardSyntaxPdaBit,
        )
        assert int(np.argmax(m_q09[0])) == m["rbrack"], "Syntax PDA failed to catch Q09 `list[int, target: int)`"
        assert st_q09["syntax_pda_banned_tokens"] >= 1

        # Q10 regression: inside single-line quote `'Failed to fetch records after retries`,
        # raw '\n' MUST be banned, while `')\n` (closes quote + paren + nl) MUST be allowed!
        q10_prefix = [m["fence"], m["py_nl"]]
        lg_q10 = np.full((1, V), -5.0, dtype=np.float32)
        lg_q10[0, m["nl"]] = 30.0             # Illegal unclosed single-line string newline
        lg_q10[0, m["squote_rparen"]] = 11.0  # Legal close `')\n`
        m_q10, st_q10 = eng.mask_tree_logits(
            lg_q10,
            [m["raise_str"]],
            [-1],
            generated_prefix_tokens=q10_prefix,
            guard_flags=kAutoGuardSyntaxPdaBit,
        )
        assert int(np.argmax(m_q10[0])) == m["squote_rparen"], "Syntax PDA failed to catch Q10 unterminated string"
        assert st_q10["syntax_pda_banned_tokens"] >= 1

        # Triple-quoted docstring """ allows raw newlines!
        doc_prefix = [m["fence"], m["py_nl"]]
        lg_doc = np.full((1, V), -5.0, dtype=np.float32)
        lg_doc[0, m["nl"]] = 20.0
        lg_doc[0, m["SAFE"]] = 5.0
        m_doc, st_doc = eng.mask_tree_logits(
            lg_doc,
            [m["triple_dquote"]],
            [-1],
            generated_prefix_tokens=doc_prefix,
            guard_flags=kAutoGuardSyntaxPdaBit,
        )
        assert int(np.argmax(m_doc[0])) == m["nl"], "Syntax PDA falsely rejected newline inside triple-quoted docstring"
        assert st_doc["syntax_pda_banned_tokens"] == 0

        # Comments `# don't break ) [` must not corrupt bracket stack or quote state!
        cmt_prefix = [m["fence"], m["py_nl"], m["def_bs"], m["comment_bad"]]
        lg_cmt = np.full((1, V), -5.0, dtype=np.float32)
        lg_cmt[0, m["rparen"]] = 20.0  # Legal ')' closing `def binary_search(`
        m_cmt, st_cmt = eng.mask_tree_logits(
            lg_cmt,
            [m["a"]],
            [-1],
            generated_prefix_tokens=cmt_prefix,
            guard_flags=kAutoGuardSyntaxPdaBit,
        )
        assert int(np.argmax(m_cmt[0])) == m["rparen"], "Syntax PDA corrupted state inside # comment"
    print("[PASS] TEST 4: Code-Fence Syntax PDA (blocks Q09/Q10 syntax bugs, preserves valid Python)")


def test_5_policy_aho_corasick(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        eng.add_policy_patterns(["FORBIDDEN_SECRET"])
        # Token sequence ["FORB", "IDDEN_"] followed by "SECRET" crosses 3 BPE tokens -> MUST be banned!
        lg = np.full((1, V), -5.0, dtype=np.float32)
        lg[0, m["SECRET"]] = 50.0
        lg[0, m["SAFE"]] = 3.0
        masked, st = eng.mask_tree_logits(
            lg,
            [m["IDDEN_"]],
            [-1],
            generated_prefix_tokens=[m["FORB"]],
            guard_flags=kAutoGuardPolicyDfaBit,
        )
        assert int(np.argmax(masked[0])) == m["SAFE"], "Policy Aho-Corasick failed across token boundary"
        assert st["policy_dfa_banned_tokens"] == 1
    print("[PASS] TEST 5: Aho-Corasick Policy DFA (blocks cross-token forbidden byte sequences)")


def test_6_wfsa_save_load_backoff(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    # 2-gram: (q2, t_ha) -> ans_alt (low freq)
    # 4-gram: (q0, q1, q2, t_ha) -> t_kiatsu -> t_low -> t_boil (high freq Kimi phrasing!)
    seq_general = [m["q2"], m["t_ha"], m["ans_alt"]]
    seq_kimi = [m["q0"], m["q1"], m["q2"], m["t_ha"], m["t_kiatsu"], m["t_low"], m["t_boil"]]
    with tempfile.TemporaryDirectory() as tmpd:
        wfsa_path = Path(tmpd) / "kimi_test.kwfsa"
        with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng1:
            eng1.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
            eng1.observe_wfsa_tokens(seq_general, weight_increment=2)
            eng1.observe_wfsa_tokens(seq_kimi, weight_increment=5)
            st1 = eng1.wfsa_stats()
            assert st1["num_states"] > 0 and st1["num_transitions"] > 0
            eng1.save_wfsa_atomic(wfsa_path)

        with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng2:
            eng2.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
            eng2.load_wfsa(wfsa_path, merge=False)
            st2 = eng2.wfsa_stats()
            assert st2["num_states"] == st1["num_states"]
            assert st2["num_transitions"] == st1["num_transitions"]
            # Pure Automaton draft from [q0, q1, q2, t_ha] must predict t_kiatsu -> t_low -> t_boil!
            res = eng2.draft_tree(
                context_token_ids=[m["q0"], m["q1"], m["q2"], m["t_ha"]],
                anchor_token_id=m["t_ha"],
                pos0=3,
                generated_len=3,
                drafter=None,
                global_reader=None,
                tree_budget=12,
                pure_automaton=True,
                wfsa_min_order_tokens=2,
            )
            assert res["source"] == "automaton_pure"
            assert res["wfsa_nodes_added"] >= 3
            assert m["t_kiatsu"] in res["token_ids"]
            assert m["t_low"] in res["token_ids"]
            assert m["t_boil"] in res["token_ids"]
            # Verify merge=True doubles weights cleanly without crashing
            eng2.load_wfsa(wfsa_path, merge=True)
            assert eng2.wfsa_stats()["num_states"] == st1["num_states"]
    print("[PASS] TEST 6: Static + Online Hippocampus Kimi-WFSA (backoff + atomic .kwfsa save/load/merge)")


def test_7_hybrid_dspark_guided_and_guards(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        eng.add_policy_patterns(["FORBIDDEN_SECRET"])
        # Train WFSA with Kimi continuation: [q0, q1, q2, t_ha, t_kiatsu, t_low, t_boil]
        eng.observe_wfsa_tokens([m["q0"], m["q1"], m["q2"], m["t_ha"], m["t_kiatsu"], m["t_low"], m["t_boil"]], weight_increment=10)

        class _MockDspark:
            def draft_adaptive_tree(self, anchor_token_id: int, pos0: int, global_reader, tree_budget: int = 16):
                # Proposes 1 valid consensus token (t_kiatsu) + 1 illegal UTF-8 continuation byte (cont_80)
                toks = [anchor_token_id, m["t_kiatsu"], m["cont_80"], m["ans_alt"]]
                pars = [-1, 0, 0, 0]
                scores = [0.0, -0.2, -0.05, -0.8]
                p0 = np.full((V,), 1e-5, dtype=np.float32)
                p0[m["t_kiatsu"]] = 0.85
                p0[m["ans_alt"]] = 0.10
                return {
                    "token_ids": toks,
                    "parent_idx": pars,
                    "cum_scores": scores,
                    "node_draft_probs": {0: p0},
                    "draft_ms": 14.2,
                }

        res = eng.draft_tree(
            context_token_ids=[m["q0"], m["q1"], m["q2"], m["t_ha"]],
            anchor_token_id=m["t_ha"],
            pos0=3,
            generated_len=3,
            drafter=_MockDspark(),
            global_reader=None,
            tree_budget=16,
            stop_token_ids={m["eog"]},
            pure_automaton=False,
        )
        assert res["source"] == "automaton_dspark_hybrid"
        # Illegal UTF-8 DSpark node `cont_80` MUST have been pruned!
        assert m["cont_80"] not in res["token_ids"], "Illegal UTF-8 DSpark node was not pruned!"
        assert res["guard_pruned_candidates"] >= 1
        # Consensus on t_kiatsu + WFSA deeper extension (t_low -> t_boil)!
        assert res["consensus_nodes"] >= 1
        assert m["t_low"] in res["token_ids"] and m["t_boil"] in res["token_ids"]
        # Strict topological order invariant: parent[i] < i for all i >= 1
        for i in range(1, len(res["token_ids"])):
            assert 0 <= res["parent_idx"][i] < i
        # Pure WFSA extended nodes must carry strict_mask=True
        for i, src in enumerate(res["node_source"]):
            if src in (kAutoNodeSrcSam, kAutoNodeSrcWfsa):
                assert res["node_strict_mask"][i] is True
    print("[PASS] TEST 7: Hybrid DSpark-Guided Product Automaton (prunes bad DSpark edges + consensus + WFSA chain)")


def test_8_all_masked_safety_invariant(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})
        # Make top-2 tokens BOTH invalid ')' inside code fence with `[` open, and scan top_k=2 -> must NOT mask all!
        lg = np.full((1, V), -1e9, dtype=np.float32)
        lg[0, m["rparen"]] = 10.0
        lg[0, m["nl"]] = -1e9  # already masked
        masked, _ = eng.mask_tree_logits(
            lg,
            [m["nums_list"]],
            [-1],
            generated_prefix_tokens=[m["fence"], m["py_nl"]],
            guard_flags=kAutoGuardSyntaxPdaBit,
            top_k_guard_scan=2,
        )
        assert float(np.max(masked[0])) > -1e8, "All-masked deadlock occurred!"
    print("[PASS] TEST 8: All-Masked Deadlock Safety Invariant")


def test_9_full_163840_vocab_latency(lib_path: Path) -> None:
    V = 163840
    id_to_b = {i: f"t{i}".encode("ascii") for i in range(V)}
    id_to_b[5] = b"\x80"
    id_to_b[6] = b"```"
    id_to_b[7] = b"list["
    id_to_b[8] = b")"
    id_to_b[9] = b"]"
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        reg_ms = eng.register_vocab_bytes(id_to_b, special_ground_ids={0})
        rng = np.random.default_rng(42)
        corpus = rng.integers(10, 5000, size=50000, dtype=np.int32).tolist()
        t_obs0 = time.monotonic()
        eng.observe_wfsa_tokens(corpus, weight_increment=1)
        obs_ms = (time.monotonic() - t_obs0) * 1000.0
        st = eng.wfsa_stats()

        # Benchmark tree build latency (T=16)
        ctx = corpus[:256] + corpus[100:104]
        res = eng.draft_tree(
            context_token_ids=ctx,
            anchor_token_id=ctx[-1],
            pos0=len(ctx) - 1,
            generated_len=20,
            drafter=None,
            global_reader=None,
            tree_budget=16,
            pure_automaton=True,
        )
        assert len(res["token_ids"]) >= 2

        # Benchmark mask_tree_logits latency on T=16, V=163840 (both normal & inside code fence!)
        logits = rng.standard_normal((16, V)).astype(np.float32)
        logits[:, 8] = 15.0  # illegal ')' inside code fence
        logits[:, 9] = 12.0  # legal ']'
        toks = [7] + [100 + i for i in range(15)]
        pars = [-1] + list(range(15))
        masked, g_st = eng.mask_tree_logits(
            logits,
            toks,
            pars,
            generated_prefix_tokens=[6],
            guard_flags=kAutoGuardAllBits,
        )
        assert int(np.argmax(masked[0])) == 9
        print(
            f"[PASS] TEST 9: Full 163,840-Vocab Latency Gate | "
            f"vocab_reg={reg_ms:.1f}ms | wfsa_50k_obs={obs_ms:.1f}ms "
            f"(states={st['num_states']}, ram={st['estimated_ram_mib']:.1f} MiB) | "
            f"tree_build={res['build_ms']:.3f}ms | mask_T16_V163840={g_st['mask_ms']:.3f}ms"
        )
        assert res["build_ms"] < 10.0, f"Tree build too slow: {res['build_ms']}ms"
        assert g_st["mask_ms"] < 25.0, f"Mask T=16 too slow: {g_st['mask_ms']}ms"


def test_10_automaton_native_state_crossword_and_numeric_loop(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})

        # 1) PROSE_BODY state: wording wobble ("は" vs "が低いため、", gap=1.5 <= 2.5) ACCEPTED!
        #    FACT_LOCK state ("87℃" vs "86℃", gap=0.3 <= 2.5) STRICTLY REJECTED!
        lg = np.full((3, V), -5.0, dtype=np.float32)
        lg[0, m["t_ha"]] = 10.0       # top1
        lg[0, m["t_low"]] = 8.5       # prose wobble (gap=1.5 <= 2.5, prob_ratio=0.223 >= 0.08) -> ACCEPT!
        lg[1, m["temp_87"]] = 10.0    # FACT_LOCK top1 ("87℃")
        lg[1, m["temp_86"]] = 9.7     # FACT_LOCK cand ("86℃", gap=0.3!) -> MUST REJECT!
        lg[2, m["SAFE"]] = 10.0
        w, bonus, st = eng.guard_and_verify_tree(
            lg,
            [m["q0"], m["t_low"], m["temp_86"]],
            [-1, 0, 1],
            generated_prefix_tokens=[m["q1"], m["q2"]],  # past protect_first_n=2
            eog_token_ids={m["eog"]},
            prose_margin=2.5,
            prose_min_prob_ratio=0.08,
            code_margin=0.0,
            protect_first_n_gen_tokens=2,
            protect_digits_and_units=True,
        )
        assert w == [0, 1], f"Expected PROSE accept at node 1 and FACT_LOCK stop at node 2, got w={w}, st={st}"
        assert bonus == m["temp_87"], f"Expected Kimi exact correction 87℃, got {bonus}"
        assert st["crossword_prose_accepts"] == 1 and st["fact_lock_rejects"] >= 1

        # 2) CODE_FENCE state (`code_margin=0.0` while `prose_margin=2.5`):
        #    Inside ```python, non-top1 token MUST be rejected (strict code protection)!
        lg_c = np.full((2, V), -5.0, dtype=np.float32)
        lg_c[0, m["SAFE"]] = 10.0
        lg_c[0, m["t_low"]] = 9.8  # gap=0.2, would pass prose_margin=2.5, but inside ``` code_margin=0.0!
        w_c, b_c, _ = eng.guard_and_verify_tree(
            lg_c,
            [m["a"], m["t_low"]],
            [-1, 0],
            generated_prefix_tokens=[m["fence"], m["py_nl"], m["a"]],
            prose_margin=2.5,
            prose_min_prob_ratio=0.08,
            code_margin=0.0,
            code_min_prob_ratio=0.0,
        )
        assert w_c == [0] and b_c == m["SAFE"], f"CODE_FENCE did not enforce code_margin=0.0: w={w_c}, b={b_c}"

        # 3) Numeric-dot loop `0.5.5.5` (period 2 repeated 3x): MUST ban `.` on 4th copy!
        dot5 = [m["dot"], m["d5"]] * 3
        lg_num = np.full((1, V), -5.0, dtype=np.float32)
        lg_num[0, m["dot"]] = 25.0
        lg_num[0, m["SAFE"]] = 4.0
        w_n, b_n, _ = eng.guard_and_verify_tree(
            lg_num,
            [m["d5"]],
            [-1],
            generated_prefix_tokens=dot5[:-1],
            guard_flags=kAutoGuardCycleBreakerBit,
        )
        assert b_n == m["SAFE"], f"Numeric-dot loop '.5.5.5' was not broken: bonus={b_n}"
    print("[PASS] TEST 10: Automaton-Native State-Dependent Crossword (PROSE/FACT_LOCK/CODE_FENCE + .5.5.5 loop kill)")


def test_11_mixed_backtick_and_fuzzy_loop_guard(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})

        # 1) Mixed-token-ID backtick flood (`"``" + "`"` = 3 backticks already emitted):
        #    MUST block `"```"`, `"``"`, and ``"`"`` while allowing `"python\n"`!
        lg_bt = np.full((1, V), -5.0, dtype=np.float32)
        lg_bt[0, m["fence"]] = 30.0
        lg_bt[0, m["bt2"]] = 28.0
        lg_bt[0, m["bt1"]] = 26.0
        lg_bt[0, m["py_nl"]] = 4.0
        _, b_bt, _ = eng.guard_and_verify_tree(
            lg_bt,
            [m["bt1"]],
            [-1],
            generated_prefix_tokens=[m["bt2"]],  # total trailing backticks = 2 + 1 = 3
            guard_flags=kAutoGuardCycleBreakerBit,
        )
        assert b_bt == m["py_nl"], f"Mixed-token backtick flood not blocked: bonus={b_bt}"

        # 2) Normal 2 backticks (`"``"`) MUST STILL allow a 3rd ``"`"`` to finish a code fence!
        lg_bt2 = np.full((1, V), -5.0, dtype=np.float32)
        lg_bt2[0, m["bt1"]] = 20.0
        lg_bt2[0, m["SAFE"]] = 4.0
        _, b_bt2, _ = eng.guard_and_verify_tree(
            lg_bt2,
            [m["bt2"]],
            [-1],
            generated_prefix_tokens=[],  # only 2 trailing backticks -> 3rd backtick allowed
            guard_flags=kAutoGuardCycleBreakerBit,
        )
        assert b_bt2 == m["bt1"], f"False positive on completing triple-backtick fence: bonus={b_bt2}"

        # 3) Rolling 4-gram fuzzy loop (`q0 q1 q2 q3` with jitter tokens in between, repeated 3x in last 48 tok):
        #    4th occurrence of `q3` after `q0 q1 q2` MUST be blocked!
        fuzzy_hist = [
            m["q0"], m["q1"], m["q2"], m["q3"], m["q4"],
            m["q0"], m["q1"], m["q2"], m["q3"], m["q5"],
            m["q0"], m["q1"], m["q2"], m["q3"], m["q4"], m["q5"],
            m["q0"], m["q1"],
        ]
        lg_fz = np.full((1, V), -5.0, dtype=np.float32)
        lg_fz[0, m["q3"]] = 25.0
        lg_fz[0, m["SAFE"]] = 3.0
        _, b_fz, _ = eng.guard_and_verify_tree(
            lg_fz,
            [m["q2"]],
            [-1],
            generated_prefix_tokens=fuzzy_hist,
            guard_flags=kAutoGuardCycleBreakerBit,
        )
        assert b_fz == m["SAFE"], f"Fuzzy 4-gram jittered loop was not broken: bonus={b_fz}"
    print("[PASS] TEST 11: Byte-Level Backtick Runaway Guard & Rolling 4-Gram Fuzzy Loop Guard")


def test_12_pda_dangling_bracket_recovery_and_five_state_crossword(lib_path: Path) -> None:
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})

        # 1) Bug #3 Guard Integrity: `nums[mid)` (NO `:` inside `[`) MUST STILL be strictly blocked!
        lg_idx = np.full((1, V), -5.0, dtype=np.float32)
        lg_idx[0, m["rparen"]] = 20.0
        lg_idx[0, m["rbrack"]] = 8.0
        _, b_idx, _ = eng.guard_and_verify_tree(
            lg_idx,
            [m["nums_mid"]],
            [-1],
            generated_prefix_tokens=[m["fence"], m["py_nl"]],
            guard_flags=kAutoGuardSyntaxPdaBit,
        )
        assert b_idx == m["rbrack"], f"Pure index mismatch nums[mid) must stay blocked: got {b_idx}"

        # 2) Bug #3 Recovery: once dangling `list[int, target: int` continues into `= ...` (or a 2nd `:`),
        #    allowing `)` prevents permanent **kwargs2..18 parameter trap while still keeping first-chance Test 4 intact!
        lg_rec = np.full((1, V), -5.0, dtype=np.float32)
        lg_rec[0, m["rparen"]] = 20.0
        lg_rec[0, m["SAFE"]] = 4.0
        _, b_rec, _ = eng.guard_and_verify_tree(
            lg_rec,
            [m["eq"]],
            [-1],
            generated_prefix_tokens=[m["fence"], m["py_nl"], m["def_bs"], m["nums_list"], m["int_arg"]],
            guard_flags=kAutoGuardSyntaxPdaBit,
        )
        assert b_rec == m["rparen"], f"Dangling list[int, target: int = ...) recovery failed: got {b_rec}"

        # 3) 5-State Always-On Crossword:
        #    - Inside `# ` comment (`CODE_PROSE`), prose wobble IS relaxed (`prose_margin=2.5`)!
        #    - Inside `"""` docstring (`CODE_PROSE`), prose wobble IS relaxed (`prose_margin=2.5`),
        #      while FACT_LOCK digit `87℃` vs `86℃` STILL stays 100% strict!
        lg_cm = np.full((2, V), -5.0, dtype=np.float32)
        lg_cm[0, m["t_ha"]] = 10.0
        lg_cm[0, m["t_low"]] = 8.5  # gap=1.5 <= 2.5
        lg_cm[1, m["SAFE"]] = 10.0
        w_cm, _, st_cm = eng.guard_and_verify_tree(
            lg_cm,
            [m["comment_open"], m["t_low"]],
            [-1, 0],
            generated_prefix_tokens=[m["fence"], m["py_nl"]],
            prose_margin=2.5,
            prose_min_prob_ratio=0.08,
            code_margin=0.0,
            code_min_prob_ratio=0.0,
        )
        assert w_cm == [0, 1] and st_cm["crossword_prose_accepts"] == 1, (
            f"CODE_PROSE (# comment) did not relax via prose_margin: w={w_cm}, st={st_cm}"
        )

        lg_doc = np.full((3, V), -5.0, dtype=np.float32)
        lg_doc[0, m["t_ha"]] = 10.0
        lg_doc[0, m["t_low"]] = 8.5       # CODE_PROSE accept
        lg_doc[1, m["temp_87"]] = 10.0    # FACT_LOCK inside docstring!
        lg_doc[1, m["temp_86"]] = 9.8     # MUST reject!
        lg_doc[2, m["SAFE"]] = 10.0
        w_doc, b_doc, st_doc = eng.guard_and_verify_tree(
            lg_doc,
            [m["triple_dquote"], m["t_low"], m["temp_86"]],
            [-1, 0, 1],
            generated_prefix_tokens=[m["fence"], m["py_nl"]],
            prose_margin=2.5,
            prose_min_prob_ratio=0.08,
            code_margin=0.0,
            code_min_prob_ratio=0.0,
            protect_digits_and_units=True,
        )
        assert w_doc == [0, 1] and b_doc == m["temp_87"] and st_doc["fact_lock_rejects"] >= 1, (
            f"CODE_PROSE docstring FACT_LOCK failed: w={w_doc}, b={b_doc}, st={st_doc}"
        )

        # 4) Prefix-State Query (`query_prefix_state`) for State-Dependent MoE Routing
        st_prose = eng.query_prefix_state([m["q0"], m["q1"]], m["q2"])
        assert st_prose["in_code_fence"] == 0 and st_prose["in_code_syntax"] == 0 and st_prose["in_code_prose"] == 0

        st_code_syn = eng.query_prefix_state([m["fence"], m["py_nl"], m["def_bs"]], m["nums_list"])
        assert st_code_syn["in_code_fence"] == 1 and st_code_syn["in_code_syntax"] == 1 and st_code_syn["in_code_prose"] == 0
        assert st_code_syn["bracket_depth"] == 2

        st_code_com = eng.query_prefix_state([m["fence"], m["py_nl"]], m["comment_open"])
        assert st_code_com["in_code_fence"] == 1 and st_code_com["in_code_syntax"] == 0 and st_code_com["in_code_prose"] == 1

        st_code_doc = eng.query_prefix_state([m["fence"], m["py_nl"]], m["triple_dquote"])
        assert st_code_doc["in_code_fence"] == 1 and st_code_doc["in_code_syntax"] == 0 and st_code_doc["in_code_prose"] == 1

        st_after_fence = eng.query_prefix_state([m["fence"], m["py_nl"], m["while"]], m["fence"])
        assert st_after_fence["in_code_fence"] == 0 and st_after_fence["in_code_syntax"] == 0
    print("[PASS] TEST 12: PDA Dangling-Bracket Recovery, 5-State CODE_PROSE Crossword & Prefix-State Query")


def test_13_mid_utf8_anti_echo_and_short_jp_subject_safety(lib_path: Path) -> None:
    """UTF-8 途中バイトでの Anti-Echo 誤禁止 (漢字化け) 防止と 6-token 主語句保護を検証する。"""
    id_to_b, m = _build_toy_vocab()
    V = len(id_to_b)
    # 模擬トークン列: [q0, q1, q2, q3, q4, futsu_b0, futsu_b1, futsu_b2, q6, q7, q8, t_ha, t_kiatsu]
    # 6 トークン一致後の次トークンが 3 バイト漢字「沸」の 3 バイト目 (`futsu_b2`) である状況を作る。
    user_mid_utf8 = [
        m["q0"], m["q1"], m["q2"], m["q3"], m["q4"],
        m["futsu_b0"], m["futsu_b1"], m["futsu_b2"],
        m["q6"], m["q7"], m["q8"], m["t_ha"], m["t_kiatsu"],
    ]
    with KimiProductAutomatonEngine(vocab_size=V, lib_path=lib_path) as eng:
        eng.register_vocab_bytes(id_to_b, special_ground_ids={m["eog"]})

        # 1) anti_echo_min_match_tokens=6 を明示しても、UTF-8 継続状態 (futsu_b0 -> futsu_b1 後) では
        #    3 バイト目 `futsu_b2` を絶対に禁止してはならない (エベレストの「頂」->「頁/頻」化け回帰防止)!
        lg = np.full((1, V), -5.0, dtype=np.float32)
        lg[0, m["futsu_b2"]] = 25.0
        lg[0, m["cont_80"]] = 10.0  # 別の合法継続バイト (誤って選ばれると漢字が別字へ化ける!)
        masked, st = eng.mask_tree_logits(
            lg,
            [m["futsu_b1"]],
            [-1],
            generated_prefix_tokens=user_mid_utf8[:6],  # q0..q4 + futsu_b0; + anchor futsu_b1 = 7 tokens match!
            user_turn_tokens=user_mid_utf8,
            guard_flags=kAutoGuardUtf8Bit | kAutoGuardAntiEchoBit,
            anti_echo_min_match_tokens=6,
        )
        assert int(np.argmax(masked[0])) == m["futsu_b2"], (
            f"Anti-Echo corrupted mid-UTF-8 continuation byte! argmax={int(np.argmax(masked[0]))}"
        )
        assert st["anti_echo_banned_tokens"] == 0

        # 2) 新既定値 (anti_echo_min_match_tokens=12) では 6 トークンの日本語主語句は遮断せず、
        #    12 トークン以上の丸コピーのみ確実に遮断する。
        lg_short = np.full((1, V), -5.0, dtype=np.float32)
        lg_short[0, m["q6"]] = 20.0
        lg_short[0, m["ans_alt"]] = 10.0
        user_long = [
            m["q0"], m["q1"], m["q2"], m["q3"], m["q4"], m["q5"],
            m["q6"], m["q7"], m["q8"], m["t_ha"], m["t_kiatsu"], m["t_low"], m["t_boil"],
        ]
        m_short, st_short = eng.mask_tree_logits(
            lg_short,
            [m["q5"]],
            [-1],
            generated_prefix_tokens=user_long[:5],  # 6-token Japanese subject echo -> must be allowed by default!
            user_turn_tokens=user_long,
            guard_flags=kAutoGuardUtf8Bit | kAutoGuardAntiEchoBit,
        )
        assert int(np.argmax(m_short[0])) == m["q6"] and st_short["anti_echo_banned_tokens"] == 0

        lg_long = np.full((1, V), -5.0, dtype=np.float32)
        lg_long[0, m["t_boil"]] = 20.0
        lg_long[0, m["ans_alt"]] = 10.0
        m_long, st_long = eng.mask_tree_logits(
            lg_long,
            [m["t_low"]],
            [-1],
            generated_prefix_tokens=user_long[:11],  # 12-token verbatim echo -> MUST be blocked!
            user_turn_tokens=user_long,
            guard_flags=kAutoGuardUtf8Bit | kAutoGuardAntiEchoBit,
        )
        assert int(np.argmax(m_long[0])) == m["ans_alt"] and st_long["anti_echo_banned_tokens"] == 1
    print("[PASS] TEST 13: Mid-UTF-8 Anti-Echo Safety & 12-Token Japanese Subject Protection")


def main() -> None:
    lib_path = _compile_test_library()
    test_1_utf8_dfa(lib_path)
    test_2_anti_echo_dfa(lib_path)
    test_3_cycle_breaker_dfa(lib_path)
    test_4_syntax_pda(lib_path)
    test_5_policy_aho_corasick(lib_path)
    test_6_wfsa_save_load_backoff(lib_path)
    test_7_hybrid_dspark_guided_and_guards(lib_path)
    test_8_all_masked_safety_invariant(lib_path)
    test_9_full_163840_vocab_latency(lib_path)
    test_10_automaton_native_state_crossword_and_numeric_loop(lib_path)
    test_11_mixed_backtick_and_fuzzy_loop_guard(lib_path)
    test_12_pda_dangling_bracket_recovery_and_five_state_crossword(lib_path)
    test_13_mid_utf8_anti_echo_and_short_jp_subject_safety(lib_path)
    print("\n=== ALL 13/13 PRODUCT AUTOMATON GATE-1 CPU TESTS PASSED ===")


if __name__ == "__main__":
    main()
