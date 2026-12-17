#!/usr/bin/env python3
"""Isolated Patcher for Kimi-K3.1-Pro KTR4 Automaton Margin-Lock Server on DGX Spark.

責務 (Responsibility):
  - 既存の `/home/lynn/kimi-nozo-gb10-lab/kimi_nozo_server.py` を無変更のまま保ち、
    隔離コピー `/tmp/kimi_ktr4_live/kimi_ktr4_server.py` を生成する。
  - オプトイン CLI 引数 `--ktr4-ecc` (既定 OFF) を追加し、有効時のみ
    Product Automaton の `guard_and_verify_tree` 直後・`commit_tree_path` 直前へ
    `KimiKtr4EccController` (KV ロールバックゼロ HARQ 再送 + 2-gram 反転記憶 +
    100GbE RDMA 動的昇格) を組み込む。
  - `/health` およびレスポンス `metrics` に `ktr4_ecc` 統計を出力する。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

kOrigServer = Path("/home/lynn/kimi-nozo-gb10-lab/kimi_nozo_server.py")
kWorkDir = Path("/tmp/ktr4_work")
kOutDir = Path("/tmp/kimi_ktr4_live")


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    cnt = src.count(target)
    if cnt != 1:
        raise RuntimeError(f"Anchor '{label}' expected 1 match, found {cnt}")
    return src.replace(target, replacement, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=kOrigServer)
    ap.add_argument("--dst", type=Path, default=kOutDir / "kimi_ktr4_server.py")
    args = ap.parse_args()

    out_dir = args.dst.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ecc_src = Path(__file__).resolve().parent / "kimi_ktr4_automaton_ecc.py"
    if not ecc_src.exists():
        ecc_src = kWorkDir / "kimi_ktr4_automaton_ecc.py"
    if ecc_src.exists() and ecc_src.resolve() != (out_dir / "kimi_ktr4_automaton_ecc.py").resolve():
        shutil.copy2(ecc_src, out_dir / "kimi_ktr4_automaton_ecc.py")

    src = args.src.read_text(encoding="utf-8")

    # 1. Import KTR4 Automaton controller & build_tree_verify_plan
    src = replace_once(
        src,
        "    parse_nozo_layer_m_schedule,\n",
        "    build_tree_verify_plan,\n"
        "    parse_nozo_layer_m_schedule,\n",
        "import build_tree_verify_plan",
    )
    src = replace_once(
        src,
        "from kimi_v7_neural_link_automaton import (  # noqa: E402\n",
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "from kimi_ktr4_automaton_ecc import (  # noqa: E402\n"
        "    KimiKtr4Config,\n"
        "    KimiKtr4EccController,\n"
        "    compute_top1_top2_margin_np,\n"
        "    estimate_round_exposure,\n"
        ")\n"
        "from kimi_v7_neural_link_automaton import (  # noqa: E402\n",
        "import kimi_ktr4_automaton_ecc",
    )

    # 2. Initialize self._ktr4_ctrl inside engine __init__
    src = replace_once(
        src,
        "        self._product_automaton: Any | None = None\n",
        "        self._product_automaton: Any | None = None\n"
        "        self._ktr4_ctrl: KimiKtr4EccController = KimiKtr4EccController(\n"
        "            KimiKtr4Config(\n"
        "                enabled=bool(getattr(args, 'ktr4_ecc', False)),\n"
        "                margin_hard_prose=float(getattr(args, 'ktr4_margin_hard_prose', 0.80)),\n"
        "                margin_hard_strict=float(getattr(args, 'ktr4_margin_hard_strict', 1.40)),\n"
        "                margin_soft=float(getattr(args, 'ktr4_margin_soft', 2.00)),\n"
        "                exposure_thresh=float(getattr(args, 'ktr4_exposure_thresh', 0.25)),\n"
        "                verify_active_k=int(getattr(args, 'ktr4_verify_active_k', 16)),\n"
        "                verify_fine_m=int(getattr(args, 'ktr4_verify_fine_m', 0)),\n"
        "                verify_max_cold=int(getattr(args, 'ktr4_verify_max_cold', -1)),\n"
        "            )\n"
        "        )\n"
        "        if self._ktr4_ctrl.cfg.enabled:\n"
        "            print(\n"
        "                f'[KIMI-KTR4] Enabled Automaton Margin-Lock HARQ | '\n"
        "                f'prose_hard={self._ktr4_ctrl.cfg.margin_hard_prose:.2f} '\n"
        "                f'strict_hard={self._ktr4_ctrl.cfg.margin_hard_strict:.2f} '\n"
        "                f'soft={self._ktr4_ctrl.cfg.margin_soft:.2f} '\n"
        "                f'verify_k={self._ktr4_ctrl.cfg.verify_active_k} '\n"
        "                f'verify_fine_m={self._ktr4_ctrl.cfg.verify_fine_m} '\n"
        "                f'verify_max_cold={self._ktr4_ctrl.cfg.verify_max_cold}',\n"
        "                flush=True,\n"
        "            )\n",
        "init self._ktr4_ctrl",
    )

    # 3. Include ktr4_ecc stats in _build_metrics
    src = replace_once(
        src,
        '                        "cum_lru_sq2_hit_pct": round(float(cur_lru.get("cum_sq2_hit_pct", last_round_lru_pct)), 2),\n'
        "                    }",
        '                        "cum_lru_sq2_hit_pct": round(float(cur_lru.get("cum_sq2_hit_pct", last_round_lru_pct)), 2),\n'
        '                        "ktr4_ecc": self._ktr4_ctrl.stats_dict(),\n'
        "                    }",
        "metrics ktr4_ecc",
    )

    # 4. Track p_st safely before forward_step so KTR4 hook always sees automaton state
    src = replace_once(
        src,
        "                        fwd_state_kwargs: dict[str, Any] = {}\n"
        "                        if getattr(self, \"state_adaptive_routing\", False) and prod_auto is not None:\n"
        "                            p_st = prod_auto.query_prefix_state(gen_ids, anchor_tok)",
        "                        fwd_state_kwargs: dict[str, Any] = {}\n"
        "                        p_st: dict[str, Any] = {}\n"
        "                        if getattr(self, \"state_adaptive_routing\", False) and prod_auto is not None:\n"
        "                            p_st = prod_auto.query_prefix_state(gen_ids, anchor_tok)",
        "init p_st dict",
    )

    # 5. Insert zero-rollback KTR4 HARQ Margin-Lock re-verify right before commit_tree_path!
    anchor_commit = (
        '                        committed = [int(tree_res["token_ids"][w]) for w in winner_nodes]\n'
        "                        n_commit = len(committed)\n"
        "                        self.runner.commit_tree_path(winner_nodes, new_anchor_token_id=committed[-1])\n"
    )
    ktr4_hook = (
        "                        if self._ktr4_ctrl.cfg.enabled and temp == 0.0:\n"
        "                            is_strict_st = bool(p_st.get('in_code_syntax', 0)) or (len(gen_ids) < 4)\n"
        "                            cur_k = int(fwd_state_kwargs.get('active_k_override', self.runner.nozo_active_experts))\n"
        "                            cur_mc = int(fwd_state_kwargs.get('max_cold_override', self.runner.nozo_max_cold_experts_per_layer))\n"
        "                            exp_sc = estimate_round_exposure(\n"
        "                                active_k=cur_k,\n"
        "                                max_cold=cur_mc,\n"
        "                                fine_m=int(self.runner.m_active),\n"
        "                                round_lru_sq2_hit_pct=last_round_lru_pct,\n"
        "                            )\n"
        "                            k_dec = self._ktr4_ctrl.evaluate_winner_path(\n"
        "                                ver_logits=ver_logits,\n"
        "                                winner_nodes=winner_nodes,\n"
        "                                tree_token_ids=tree_res['token_ids'],\n"
        "                                committed_prefix_tail=committed_ids,\n"
        "                                exposure=exp_sc,\n"
        "                                strict_state=is_strict_st,\n"
        "                            )\n"
        "                            if k_dec.should_verify:\n"
        "                                mini_toks = [int(tree_res['token_ids'][w]) for w in winner_nodes]\n"
        "                                mini_parents = [-1] + list(range(len(mini_toks) - 1))\n"
        "                                mini_plan = build_tree_verify_plan(mini_toks, mini_parents)\n"
        "                                t_kv0 = time.monotonic()\n"
        "                                ver_ex = self.runner.forward_step(\n"
        "                                    [],\n"
        "                                    self.avail_layers,\n"
        "                                    aux_layer_ids=kOfficialDsparkAuxLayerIds,\n"
        "                                    tree_plan=mini_plan,\n"
        "                                    active_k_override=self._ktr4_ctrl.cfg.verify_active_k,\n"
        "                                    cache_bias_override=0.0,\n"
        "                                    max_cold_override=self._ktr4_ctrl.cfg.verify_max_cold,\n"
        "                                    spec_branch_pool_cap_override=0,\n"
        "                                    m_active_override=(self._ktr4_ctrl.cfg.verify_fine_m if self._ktr4_ctrl.cfg.verify_fine_m > 0 else None),\n"
        "                                )\n"
        "                                kv_ms = (time.monotonic() - t_kv0) * 1000.0\n"
        "                                ex_logits = apply_tree_repetition_penalty(\n"
        "                                    ver_ex['logits'], mini_toks, mini_parents, gen_ids, rep_pen\n"
        "                                )\n"
        "                                if use_auto_logit_guard:\n"
        "                                    winner_ex, bonus_ex, _ = prod_auto.guard_and_verify_tree(\n"
        "                                        ex_logits,\n"
        "                                        mini_toks,\n"
        "                                        mini_parents,\n"
        "                                        node_strict_mask=[1] * len(mini_toks),\n"
        "                                        generated_prefix_tokens=gen_ids,\n"
        "                                        user_turn_tokens=user_turn_tokens,\n"
        "                                        eog_token_ids=crossword_protect_ids | eog_stop_ids,\n"
        "                                        prose_margin=0.0,\n"
        "                                        prose_min_prob_ratio=0.0,\n"
        "                                        code_margin=0.0,\n"
        "                                        code_min_prob_ratio=0.0,\n"
        "                                        protect_first_n_gen_tokens=0,\n"
        "                                        protect_digits_and_units=True,\n"
        "                                        in_place=True,\n"
        "                                    )\n"
        "                                else:\n"
        "                                    winner_ex, bonus_ex = verify_tree_greedy(\n"
        "                                        mini_toks,\n"
        "                                        mini_parents,\n"
        "                                        ex_logits,\n"
        "                                        crossword_margin=0.0,\n"
        "                                        crossword_min_prob_ratio=0.0,\n"
        "                                        tok=self.tok,\n"
        "                                        eog_ids=crossword_protect_ids | eog_stop_ids,\n"
        "                                        protect_digits=True,\n"
        "                                    )\n"
        "                                ex_top1s = [compute_top1_top2_margin_np(ex_logits[i])[0] for i in range(len(mini_toks))]\n"
        "                                self._ktr4_ctrl.record_verify_result(\n"
        "                                    committed_prefix_tail=committed_ids,\n"
        "                                    winner_token_ids=mini_toks,\n"
        "                                    fast_top1_tokens=k_dec.fast_top1_tokens,\n"
        "                                    exact_top1_tokens=ex_top1s,\n"
        "                                    min_margin_fast=k_dec.min_margin,\n"
        "                                    exposure=exp_sc,\n"
        "                                    reason=k_dec.reason,\n"
        "                                    strict_state=is_strict_st,\n"
        "                                    verify_ms=kv_ms,\n"
        "                                )\n"
        "                                if self._ktr4_ctrl.rounds_verified == 1 or (self._ktr4_ctrl.rounds_verified % 4) == 0:\n"
        "                                    kst = self._ktr4_ctrl.stats_dict()\n"
        "                                    print(f'[KIMI-KTR4] rounds={kst[\"rounds_total\"]} verified={kst[\"rounds_verified\"]} ({kst[\"verify_round_pct\"]:.1f}%) chg_rounds={kst[\"rounds_with_top1_change\"]}/{kst[\"rounds_verified\"]} ({kst[\"round_top1_change_rate_pct\"]:.1f}%) tok_disagree={kst[\"token_top1_disagreements\"]}/{kst[\"tokens_verified\"]} avg_v={kst[\"avg_verify_ms\"]:.1f}ms reason={k_dec.reason}', flush=True)\n"
        "                                ver = ver_ex\n"
        "                                tree_res = {'token_ids': mini_toks, 'parent_idx': mini_parents}\n"
        "                                winner_nodes = winner_ex\n"
        "                                bonus_tok = bonus_ex\n"
        + anchor_commit
    )
    src = replace_once(src, anchor_commit, ktr4_hook, "insert KTR4 verify before commit_tree_path")

    # 6. Add opt-in CLI arguments to argparse
    anchor_arg = '    ap.add_argument(\n        "--automaton-hippocampus",'
    ktr4_args = (
        '    ap.add_argument("--ktr4-ecc", action="store_true", help="Opt-in KTR4 Automaton Margin-Lock HARQ re-verify (default OFF)")\n'
        '    ap.add_argument("--ktr4-margin-hard-prose", type=float, default=0.80)\n'
        '    ap.add_argument("--ktr4-margin-hard-strict", type=float, default=1.40)\n'
        '    ap.add_argument("--ktr4-margin-soft", type=float, default=2.00)\n'
        '    ap.add_argument("--ktr4-exposure-thresh", type=float, default=0.25)\n'
        '    ap.add_argument("--ktr4-verify-active-k", type=int, default=16)\n'
        '    ap.add_argument("--ktr4-verify-fine-m", type=int, default=0)\n'
        '    ap.add_argument("--ktr4-verify-max-cold", type=int, default=-1)\n'
        + anchor_arg
    )
    src = replace_once(src, anchor_arg, ktr4_args, "add KTR4 CLI args")

    out_server = args.dst
    out_server.write_text(src, encoding="utf-8")
    print(f"[DONE] Generated isolated Kimi KTR4 server at {out_server}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
