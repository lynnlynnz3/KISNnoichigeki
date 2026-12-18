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
        "        # オプトイン: オートマトン動的投機ゲーティング (既定 0.0 = 無効 / 従来ツリー常時使用)\n"
        "        # 異種マルチ GPU (例: Orchestra 8xGPU) では T=1 (118ms) が高速なため、実測 tau が\n"
        "        # 損益分岐閾値未満の区間のみ T=1 Direct AR へ自動切替し、コード区間や周期プローブで\n"
        "        # T=16 ツリーへ自動復帰する (100.0 以上指定時は最初から T=1 Direct AR 固定)。\n"
        "        self._ktr4_auto_ar_tau_thresh: float = max(0.0, float(getattr(args, 'ktr4_auto_ar_tau_thresh', 0.0)))\n"
        "        self._ktr4_auto_ar_probe_interval: int = max(4, int(getattr(args, 'ktr4_auto_ar_probe_interval', 24)))\n"
        "        if self._ktr4_ctrl.cfg.enabled or self._ktr4_auto_ar_tau_thresh > 0.0:\n"
        "            print(\n"
        "                f'[KIMI-KTR4] Enabled Automaton Margin-Lock HARQ={self._ktr4_ctrl.cfg.enabled} | '\n"
        "                f'prose_hard={self._ktr4_ctrl.cfg.margin_hard_prose:.2f} '\n"
        "                f'strict_hard={self._ktr4_ctrl.cfg.margin_hard_strict:.2f} '\n"
        "                f'soft={self._ktr4_ctrl.cfg.margin_soft:.2f} '\n"
        "                f'verify_k={self._ktr4_ctrl.cfg.verify_active_k} '\n"
        "                f'verify_fine_m={self._ktr4_ctrl.cfg.verify_fine_m} '\n"
        "                f'verify_max_cold={self._ktr4_ctrl.cfg.verify_max_cold} '\n"
        "                f'auto_ar_tau_thresh={self._ktr4_auto_ar_tau_thresh:.2f} '\n"
        "                f'probe_interval={self._ktr4_auto_ar_probe_interval}',\n"
        "                flush=True,\n"
        "            )\n",
        "init self._ktr4_ctrl",
    )

    # 3. Include ktr4_ecc + auto-AR telemetry in _build_metrics & init per-request auto-AR state
    src = replace_once(
        src,
        "                gen_ids: list[int] = []\n"
        "                verify_rounds = 0\n",
        "                gen_ids: list[int] = []\n"
        "                verify_rounds = 0\n"
        "                auto_ar_tau_thresh = float(getattr(self, '_ktr4_auto_ar_tau_thresh', 0.0))\n"
        "                auto_ar_probe_interval = int(getattr(self, '_ktr4_auto_ar_probe_interval', 24))\n"
        "                auto_ar_recent_taus: list[int] = []\n"
        "                auto_ar_direct_mode: bool = (auto_ar_tau_thresh >= 100.0)\n"
        "                auto_ar_tokens_since_probe: int = 0\n"
        "                auto_ar_direct_steps: int = 0\n",
        "init per-request auto-AR state",
    )
    src = replace_once(
        src,
        '                        "cum_lru_sq2_hit_pct": round(float(cur_lru.get("cum_sq2_hit_pct", last_round_lru_pct)), 2),\n'
        "                    }",
        '                        "cum_lru_sq2_hit_pct": round(float(cur_lru.get("cum_sq2_hit_pct", last_round_lru_pct)), 2),\n'
        '                        "auto_ar_direct_steps": int(auto_ar_direct_steps),\n'
        '                        "auto_ar_tau_thresh": round(auto_ar_tau_thresh, 2),\n'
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
        + "                        if 0.0 < auto_ar_tau_thresh < 100.0:\n"
        "                            if float(n_commit) >= auto_ar_tau_thresh:\n"
        "                                auto_ar_recent_taus = [int(n_commit)]\n"
        "                            else:\n"
        "                                auto_ar_recent_taus.append(int(n_commit))\n"
        "                                if len(auto_ar_recent_taus) > 4:\n"
        "                                    auto_ar_recent_taus.pop(0)\n"
        "                            if (\n"
        "                                len(auto_ar_recent_taus) >= 3\n"
        "                                and (sum(auto_ar_recent_taus) / float(len(auto_ar_recent_taus))) < auto_ar_tau_thresh\n"
        "                                and not bool(p_st.get('in_code_syntax', 0))\n"
        "                            ):\n"
        "                                auto_ar_direct_mode = True\n"
        "                                auto_ar_tokens_since_probe = 0\n"
    )
    src = replace_once(src, anchor_commit, ktr4_hook, "insert KTR4 verify before commit_tree_path")

    # 5b. Insert Automaton Dynamic Direct-AR (T=1) branch right before `if self.adaptive_tree and remaining_ctx >= 2:`
    anchor_adapt_if = "                    if self.adaptive_tree and remaining_ctx >= 2:\n"
    direct_ar_branch = (
        "                    run_direct_ar_step = False\n"
        "                    if auto_ar_tau_thresh > 0.0:\n"
        "                        in_code_now = False\n"
        "                        if prod_auto is not None and getattr(self, 'state_adaptive_routing', False):\n"
        "                            in_code_now = bool(prod_auto.query_prefix_state(gen_ids, anchor_tok).get('in_code_syntax', 0))\n"
        "                        if auto_ar_direct_mode and auto_ar_tau_thresh < 100.0:\n"
        "                            if in_code_now or auto_ar_tokens_since_probe >= auto_ar_probe_interval:\n"
        "                                auto_ar_direct_mode = False\n"
        "                                auto_ar_tokens_since_probe = 0\n"
        "                        run_direct_ar_step = bool(auto_ar_direct_mode)\n"
        "                    if run_direct_ar_step:\n"
        "                        if drift_tracker is not None:\n"
        "                            drift_tracker.begin_round()\n"
        "                        fwd_state_kwargs = {}\n"
        "                        p_st = {}\n"
        "                        if getattr(self, 'state_adaptive_routing', False) and prod_auto is not None:\n"
        "                            p_st = prod_auto.query_prefix_state(gen_ids, anchor_tok)\n"
        "                            if p_st.get('in_code_syntax', 0):\n"
        "                                fwd_state_kwargs['spec_branch_pool_cap_override'] = 0\n"
        "                                c_k = int(getattr(self, 'code_active_experts', 0))\n"
        "                                fwd_state_kwargs['active_k_override'] = c_k if c_k > 0 else self.runner.nozo_active_experts\n"
        "                                c_bias = float(getattr(self, 'code_cache_bias', -1.0))\n"
        "                                if c_bias >= 0.0:\n"
        "                                    fwd_state_kwargs['cache_bias_override'] = c_bias\n"
        "                                c_cold = int(getattr(self, 'code_max_cold_experts', -2))\n"
        "                                if c_cold >= -1:\n"
        "                                    fwd_state_kwargs['max_cold_override'] = c_cold\n"
        "                            else:\n"
        "                                fwd_state_kwargs['spec_branch_pool_cap_override'] = int(getattr(self, 'prose_spec_branch_pool_cap', 0))\n"
        "                                p_k = int(getattr(self, 'prose_active_experts', 0))\n"
        "                                fwd_state_kwargs['active_k_override'] = p_k if p_k > 0 else self.runner.nozo_active_experts\n"
        "                        need_ktr4_snap = bool(self._ktr4_ctrl.cfg.enabled and temp == 0.0)\n"
        "                        ver = self.runner.forward_step(\n"
        "                            [int(anchor_tok)],\n"
        "                            self.avail_layers,\n"
        "                            save_snapshot=need_ktr4_snap,\n"
        "                            compute_logits_all_tokens=True,\n"
        "                            aux_layer_ids=kOfficialDsparkAuxLayerIds,\n"
        "                            neural_scout_collector=drift_tracker,\n"
        "                            **fwd_state_kwargs,\n"
        "                        )\n"
        "                        if drift_tracker is not None:\n"
        "                            drift_tracker.end_round()\n"
        "                        ar_toks = [int(anchor_tok)]\n"
        "                        ar_parents = [-1]\n"
        "                        ver_logits = apply_tree_repetition_penalty(\n"
        "                            ver['logits'], ar_toks, ar_parents, gen_ids, rep_pen\n"
        "                        )\n"
        "                        if temp > 0.0:\n"
        "                            if use_auto_logit_guard:\n"
        "                                ver_logits, _ = prod_auto.mask_tree_logits(\n"
        "                                    ver_logits, ar_toks, ar_parents,\n"
        "                                    generated_prefix_tokens=gen_ids, user_turn_tokens=user_turn_tokens,\n"
        "                                )\n"
        "                            elif utf8_dfa is not None:\n"
        "                                base_utf8_st = utf8_dfa.compute_sequence_state(gen_ids)\n"
        "                                ver_logits = utf8_dfa.mask_tree_logits_2d(\n"
        "                                    ver_logits, ar_toks, ar_parents, base_state=base_utf8_st,\n"
        "                                )\n"
        "                            winner_nodes, bonus_tok = verify_tree_specinfer_stochastic(\n"
        "                                ar_toks, ar_parents, {}, ver_logits, temperature=temp, rng=rng\n"
        "                            )\n"
        "                        else:\n"
        "                            if use_auto_logit_guard:\n"
        "                                winner_nodes, bonus_tok, _ = prod_auto.guard_and_verify_tree(\n"
        "                                    ver_logits, ar_toks, ar_parents,\n"
        "                                    node_strict_mask=[1],\n"
        "                                    generated_prefix_tokens=gen_ids, user_turn_tokens=user_turn_tokens,\n"
        "                                    eog_token_ids=crossword_protect_ids | eog_stop_ids,\n"
        "                                    prose_margin=0.0, prose_min_prob_ratio=0.0,\n"
        "                                    code_margin=0.0, code_min_prob_ratio=0.0,\n"
        "                                    protect_first_n_gen_tokens=0, protect_digits_and_units=True, in_place=True,\n"
        "                                )\n"
        "                            else:\n"
        "                                if utf8_dfa is not None:\n"
        "                                    base_utf8_st = utf8_dfa.compute_sequence_state(gen_ids)\n"
        "                                    ver_logits = utf8_dfa.mask_tree_logits_2d(\n"
        "                                        ver_logits, ar_toks, ar_parents, base_state=base_utf8_st,\n"
        "                                    )\n"
        "                                winner_nodes, bonus_tok = verify_tree_greedy(\n"
        "                                    ar_toks, ar_parents, ver_logits,\n"
        "                                    crossword_margin=0.0, crossword_min_prob_ratio=0.0,\n"
        "                                    tok=self.tok, eog_ids=crossword_protect_ids | eog_stop_ids,\n"
        "                                    protect_digits=True, node_strict_mask=[1],\n"
        "                                )\n"
        "                        if need_ktr4_snap:\n"
        "                            is_strict_st = bool(p_st.get('in_code_syntax', 0)) or (len(gen_ids) < 4)\n"
        "                            cur_k = int(fwd_state_kwargs.get('active_k_override', self.runner.nozo_active_experts))\n"
        "                            cur_mc = int(fwd_state_kwargs.get('max_cold_override', self.runner.nozo_max_cold_experts_per_layer))\n"
        "                            exp_sc = estimate_round_exposure(\n"
        "                                active_k=cur_k, max_cold=cur_mc,\n"
        "                                fine_m=int(self.runner.m_active), round_lru_sq2_hit_pct=last_round_lru_pct,\n"
        "                            )\n"
        "                            k_dec = self._ktr4_ctrl.evaluate_winner_path(\n"
        "                                ver_logits=ver_logits, winner_nodes=[0], tree_token_ids=ar_toks,\n"
        "                                committed_prefix_tail=committed_ids, exposure=exp_sc, strict_state=is_strict_st,\n"
        "                            )\n"
        "                            if k_dec.should_verify:\n"
        "                                self.runner.rollback(n_ctx, new_anchor_token_id=int(anchor_tok))\n"
        "                                t_kv0 = time.monotonic()\n"
        "                                ver_ex = self.runner.forward_step(\n"
        "                                    ar_toks, self.avail_layers,\n"
        "                                    save_snapshot=False, compute_logits_all_tokens=True,\n"
        "                                    aux_layer_ids=kOfficialDsparkAuxLayerIds,\n"
        "                                    active_k_override=self._ktr4_ctrl.cfg.verify_active_k,\n"
        "                                    cache_bias_override=0.0,\n"
        "                                    max_cold_override=self._ktr4_ctrl.cfg.verify_max_cold,\n"
        "                                    spec_branch_pool_cap_override=0,\n"
        "                                    m_active_override=(self._ktr4_ctrl.cfg.verify_fine_m if self._ktr4_ctrl.cfg.verify_fine_m > 0 else None),\n"
        "                                )\n"
        "                                kv_ms = (time.monotonic() - t_kv0) * 1000.0\n"
        "                                ex_logits = apply_tree_repetition_penalty(\n"
        "                                    ver_ex['logits'], ar_toks, ar_parents, gen_ids, rep_pen\n"
        "                                )\n"
        "                                if use_auto_logit_guard:\n"
        "                                    _, bonus_ex, _ = prod_auto.guard_and_verify_tree(\n"
        "                                        ex_logits, ar_toks, ar_parents, node_strict_mask=[1],\n"
        "                                        generated_prefix_tokens=gen_ids, user_turn_tokens=user_turn_tokens,\n"
        "                                        eog_token_ids=crossword_protect_ids | eog_stop_ids,\n"
        "                                        prose_margin=0.0, prose_min_prob_ratio=0.0,\n"
        "                                        code_margin=0.0, code_min_prob_ratio=0.0,\n"
        "                                        protect_first_n_gen_tokens=0, protect_digits_and_units=True, in_place=True,\n"
        "                                    )\n"
        "                                else:\n"
        "                                    _, bonus_ex = verify_tree_greedy(\n"
        "                                        ar_toks, ar_parents, ex_logits,\n"
        "                                        crossword_margin=0.0, crossword_min_prob_ratio=0.0,\n"
        "                                        tok=self.tok, eog_ids=crossword_protect_ids | eog_stop_ids,\n"
        "                                        protect_digits=True, node_strict_mask=[1],\n"
        "                                    )\n"
        "                                ex_top1s = [compute_top1_top2_margin_np(ex_logits[0])[0]]\n"
        "                                self._ktr4_ctrl.record_verify_result(\n"
        "                                    committed_prefix_tail=committed_ids, winner_token_ids=ar_toks,\n"
        "                                    fast_top1_tokens=k_dec.fast_top1_tokens, exact_top1_tokens=ex_top1s,\n"
        "                                    min_margin_fast=k_dec.min_margin, exposure=exp_sc,\n"
        "                                    reason=k_dec.reason, strict_state=is_strict_st, verify_ms=kv_ms,\n"
        "                                )\n"
        "                                if self._ktr4_ctrl.rounds_verified == 1 or (self._ktr4_ctrl.rounds_verified % 4) == 0:\n"
        "                                    kst = self._ktr4_ctrl.stats_dict()\n"
        "                                    print(f'[KIMI-KTR4] rounds={kst[\"rounds_total\"]} verified={kst[\"rounds_verified\"]} ({kst[\"verify_round_pct\"]:.1f}%) chg_rounds={kst[\"rounds_with_top1_change\"]}/{kst[\"rounds_verified\"]} ({kst[\"round_top1_change_rate_pct\"]:.1f}%) tok_disagree={kst[\"token_top1_disagreements\"]}/{kst[\"tokens_verified\"]} avg_v={kst[\"avg_verify_ms\"]:.1f}ms reason={k_dec.reason} [T1-AR]', flush=True)\n"
        "                                ver = ver_ex\n"
        "                                bonus_tok = bonus_ex\n"
        "                        committed = [int(anchor_tok)]\n"
        "                        n_commit = 1\n"
        "                        acc_aux = np.stack([self.runner.copy_aux_hidden_host(0)], axis=0)\n"
        "                        self.drafter.inject_target_aux_hidden(acc_aux, pos_start=n_ctx)\n"
        "                        last_raw_logits = np.array(ver['logits'][0], dtype=np.float32, copy=True)\n"
        "                        auto_ar_tokens_since_probe += 1\n"
        "                        auto_ar_direct_steps += 1\n"
        "                    elif self.adaptive_tree and remaining_ctx >= 2:\n"
    )
    src = replace_once(src, anchor_adapt_if, direct_ar_branch, "insert Direct-AR branch before adaptive_tree")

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
        '    ap.add_argument("--ktr4-auto-ar-tau-thresh", type=float, default=0.0, help="Opt-in Automaton break-even tau threshold to switch to T=1 Direct AR (0=OFF, >=100=always T=1 AR)")\n'
        '    ap.add_argument("--ktr4-auto-ar-probe-interval", type=int, default=24, help="Tokens in Direct AR before probing 1 speculative tree round")\n'
        + anchor_arg
    )
    src = replace_once(src, anchor_arg, ktr4_args, "add KTR4 CLI args")

    out_server = args.dst
    out_server.write_text(src, encoding="utf-8")
    print(f"[DONE] Generated isolated Kimi KTR4 server at {out_server}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
