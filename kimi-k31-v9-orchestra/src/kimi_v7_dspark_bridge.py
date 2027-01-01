#!/usr/bin/env python3
"""KISNnoichigeki V7 — Phase 1 Official DSpark (block_size=7) + Target V7 T=8 Speculative Bridge.

責務 (Responsibility):
  - 公式 `kimi-k31-pro-dspark` (`model.safetensors`, 5 層 Qwen3 + Vanilla Markov rank=512 +
    Confidence Head, `block_size=7`, `sample_from_anchor=true`, `aux_hidden_state_layer_ids=[76,80,84,88,92]`)
    を PyTorch 依存ゼロかつ `libkimi_v7_fast_engine.so` (GPU 4 BF16 線形カーネル) で高速実行する。
  - `KimiV7FastRunner` (Target V7) と接続し、以下の完全な投機的デコード周期を実装する:
      1. Target `aux_hidden_states` (`[n, 5, 7168]`) を `fc + hidden_norm` で射影し DSpark KV へ注入
      2. DSpark が `[anchor_tok, MASK x 6]` の 7 トークン拡散ブロック + Markov/Confidence Head で
         最大 7 トークンを提案
      3. Target V7 が `[anchor_tok] + draft_tokens` (`T <= 8`) を `save_snapshot=True` で一括検証
      4. 厳密貪欲一致数 `n_accept` + ボーナストークン確定 -> Target KDA/DSA キャッシュおよび
         DSpark KV キャッシュを `target_ctx_len` へ厳密ロールバック、`kv_generation_id` 単調増加を確認
  - Phase 2 (Zero-Copy Target-KV-Sharing) 向け `KisnDsparkTargetExportView` の read-only 読出し・
    `kv_generation_id` 整合検証フックを内蔵する。

ここでは扱わないこと (Out of Scope):
  - Phase 2 学習済み Target-KV-Sharing アダプタ重みの学習 (`scripts/kisn_dspark_v1/` 側が担当)。
"""

from __future__ import annotations

import argparse
import heapq
import inspect
import json
import math
import shlex
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kimi_v7_fast_proto import (
    FastSpineBridge,
    KimiV7FastRunner,
    KisnTreeVerifyPlan,
    build_tree_verify_plan,
    kDefaultFastEngineLibPath,
    kKimiTreeMaxNodes,
    kOfficialDsparkAuxLayerIds,
    parse_nozo_layer_m_schedule,
)
from kimi_v7_inference_proto import (
    PureTiktokenBPE,
    SafetensorsShardReader,
    kDefaultMoeLibPath,
    kDefaultStoreRoot,
    kDefaultTokModel,
    kEosTokenId,
    kHiddenSize,
    kMoeAutoSlimGpuThreshold,
    kMoeRuntimeSlimMaxBatchSlots,
    kNumLayersTotal,
    rms_norm,
    sigmoid,
    silu,
    vec_cos,
)

# ---- 公式 kimi-k31-pro-dspark 定数（単位付き） ----
kDefaultDsparkDir = Path(os.environ.get("KIMI_DSPARK_DIR", "./kimi-k31-pro-dspark"))
kDsparkNumLayers = 5
kDsparkNumQHeads = 96
kDsparkNumKvHeads = 16
kDsparkHeadDim = 64
kDsparkGqaRatio = kDsparkNumQHeads // kDsparkNumKvHeads  # 6
kDsparkBlockSize = 7
kDsparkMaskTokenId = 163839
kDsparkMarkovRank = 512
kDsparkRmsNormEps = 1e-5
kDsparkRopeTheta = 10000.0
kDsparkSlidingWindow = 2048
# DSpark 事前確保連続 KV バッファの初期容量 (トークン数、超過時は自動倍増)
kDsparkKvInitialCapacity = 2048
# NEON_KIMI_NEXT_DECISION.md Section 3C 実証済み Adaptive Tree Best-First 展開定数
kAdaptiveTreeDefaultBudget = 8
kAdaptiveTreeDepth1TopK = 6
kAdaptiveTreeChildTopK = 3
kAdaptiveTreeDefaultMarkovAlpha = 1.0
kSparseMarkovRowChunkSize = 8192       # 起動時 INT8 行量子化のチャンク行数 [rows] (一時 RAM <= 16 MiB)
kSparseMarkovInt8Max = 127.0           # 対称 INT8 最大絶対値
kSparseMarkovScaleFloor = 1e-8         # ゼロ行の除算防止スケール下限
kSparseMarkovRootTopKExport = 64       # C++ 直積オートマトン融合へ渡すルート確率上位件数 [tokens]
# Kimi-K3.1 公式 EOG トークン集合 (`config.json` eos_token_id=163586 `<|end_of_msg|>` + `tokenizer_config.json` 163585 `[EOS]`)
kAltEosTokenId = 163585
kDefaultEogTokenIds = frozenset({kAltEosTokenId, kEosTokenId})
# `kimi_v7_fast_engine.cu::kMaxStepTokens` と一致するプリフィル分割チャンク上限 (トークン数)。
# 長プロンプト (>32 tok) でも GPU `d_aux_hidden` 上限 (32) と MoE バッチ容量を超過させず、
# 全トークンの aux_hidden を欠落ゼロで DSpark KV へ順次注入する。
kPrefillChunkMaxTokens = 32
# MoE ホストピン留めステージング既定値: >= 6 GPU 時は自動で 32 スロット (284 MiB/GPU)、未満は 128 スロット
kDefaultMoeBatchStagingSlots = 128
# Kimi-Nozo Crossword 数値・単位・数式保護文字集合 (事実数値 `86°C` / `86℃` / `3,776` 等は必ず厳密 Target argmax を強制)
kCrosswordProtectedChars = frozenset("0123456789.%°℃℉+-=/*¥$€£")
kDefaultNozoActiveExperts = 16


def is_crossword_protected_token(
    token_id: int,
    tok: Any,
    eog_ids: set[int] | frozenset[int] = kDefaultEogTokenIds,
    protect_digits: bool = True,
) -> bool:
    """EOG トークン・不完全 UTF-8 バイト断片 (`\\ufffd`)・ASCII 数字／単位／数式／通貨記号を Crossword 緩和から保護する。"""
    tid = int(token_id)
    if tid in eog_ids:
        return True
    if tok is None:
        return False
    decoded = tok.decode([tid])
    # 多バイト文字（日本語など）の途中バイト断片を緩和すると不正 UTF-8 (U+FFFD) で文脈崩壊するため常時厳密保護
    if "\ufffd" in decoded:
        return True
    if not protect_digits:
        return False
    return any(ch in kCrosswordProtectedChars for ch in decoded)


def prefill_prompt_chunked(
    runner: Any,
    drafter: Any,
    prompt_ids: list[int],
    layers: list[int],
    aux_layer_ids: tuple[int, ...],
    chunk_max_tokens: int = kPrefillChunkMaxTokens,
    verify_generation_guard: bool = False,
) -> tuple[dict[str, Any], float, int]:
    """任意長プロンプトを `chunk_max_tokens` (既定 32) トークン単位で増分プリフィルし、
    各チャンクの Target `aux_hidden_states` を欠落ゼロで DSpark KV へ順次注入する。

    前提条件:
      - `prompt_ids` は 1 トークン以上、`chunk_max_tokens >= 1`。
      - KDA/DSA キャッシュが増分的に更新されるため、チャンク分割前後で因果的状態と
        最終トークンの `logits` は数学的に同一。
    戻り値:
      - `(last_step_out, total_inject_ms, n_chunks)`
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty for prefill_prompt_chunked")
    if chunk_max_tokens <= 0:
        raise ValueError(f"chunk_max_tokens must be >= 1, got {chunk_max_tokens}")

    last_out: dict[str, Any] = {}
    total_inject_ms = 0.0
    n_chunks = 0
    pos = 0
    total_len = len(prompt_ids)
    # 長プロンプト複数チャンクや連続マルチプロンプト時でも、全プリフィルチャンクで新ドメインの
    # エキスパートを VRAM キャッシュへウォームできるよう `allow_cold_cap=False` を明示指定する。
    try:
        _fwd_params = inspect.signature(runner.forward_step).parameters
        _supports_cold_cap = "allow_cold_cap" in _fwd_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in _fwd_params.values()
        )
    except (TypeError, ValueError):
        _supports_cold_cap = False
    while pos < total_len:
        chunk_ids = prompt_ids[pos : pos + chunk_max_tokens]
        chunk_len = len(chunk_ids)
        if _supports_cold_cap:
            last_out = runner.forward_step(chunk_ids, layers, aux_layer_ids=aux_layer_ids, allow_cold_cap=False)
        else:
            last_out = runner.forward_step(chunk_ids, layers, aux_layer_ids=aux_layer_ids)
        gen_before: int | None = None
        if verify_generation_guard:
            view_pre, _ = runner.fast.get_dspark_export()
            gen_before = int(view_pre.kv_generation_id)
        chunk_aux = np.stack([runner.fast.copy_aux_hidden_host(i) for i in range(chunk_len)], axis=0)
        if verify_generation_guard:
            view_check, _ = runner.fast.get_dspark_export()
            if int(view_check.kv_generation_id) != gen_before:
                raise RuntimeError(
                    f"Stale generation detected during chunked aux read at pos={pos}: "
                    f"before={gen_before}, after={int(view_check.kv_generation_id)}"
                )
        total_inject_ms += float(drafter.inject_target_aux_hidden(chunk_aux, pos_start=pos))
        pos += chunk_len
        n_chunks += 1
    return last_out, total_inject_ms, n_chunks


def log_softmax_1d(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """数値安定な log_softmax と確率分布を返す (`[V]` -> `(log_p, p)`)。"""
    m = float(np.max(logits))
    shifted = logits - m
    ex = np.exp(shifted)
    sum_ex = float(np.sum(ex))
    log_z = m + math.log(max(sum_ex, 1e-30))
    return (logits - log_z).astype(np.float32), (ex / max(sum_ex, 1e-30)).astype(np.float32)


def verify_tree_greedy(
    token_ids: list[int],
    parent_idx: list[int],
    target_logits: np.ndarray,
    *,
    crossword_margin: float = 0.0,
    crossword_min_prob_ratio: float = 0.0,
    tok: Any = None,
    eog_ids: set[int] | frozenset[int] = kDefaultEogTokenIds,
    protect_digits: bool = True,
    node_strict_mask: Sequence[bool] | None = None,
    crossword_protect_first_n_gen: int = 0,
    gen_tokens_so_far: int = 0,
    stats_out: dict[str, int] | None = None,
) -> tuple[list[int], int]:
    """厳密貪欲ツリー検証 + オプトイン Digit/UTF8-Protected Crossword 緩和検証。

    契約:
      - `crossword_margin <= 0.0` かつ `crossword_min_prob_ratio <= 0.0` 時は完全厳密貪欲検証。
      - Crossword 有効時は、保護対象外 (非 EOG・非不完全 UTF-8 断片・非数値/単位/数式トークン) の
        `top1_id` および `cand` に対し、指定 logit マージン内かつ確率比下限以上の候補枝も採択可能とし、
        最長採択経路 (同長時は厳密一致数優先 -> 累積 logit 差最小優先) を選出する。
      - `node_strict_mask[ch] == True` のノード (Prompt Lookup / Suffix Automaton 由来延長枝など) は
        Crossword 有効時でも必ず厳密 Top-1 一致のみ採択し、オウム返し誤採択を完全阻止する。
    """
    n_nodes = len(token_ids)
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for i in range(1, n_nodes):
        children[parent_idx[i]].append(i)

    crossword_enabled = (float(crossword_margin) > 0.0) or (float(crossword_min_prob_ratio) > 0.0)
    if not crossword_enabled:
        winner_nodes = [0]
        cur = 0
        while True:
            pred_tok = int(np.argmax(target_logits[cur]))
            matched_child = -1
            for ch in children[cur]:
                if int(token_ids[ch]) == pred_tok:
                    matched_child = ch
                    break
            if matched_child >= 0:
                winner_nodes.append(matched_child)
                cur = matched_child
            else:
                if stats_out is not None:
                    stats_out["strict_accepts"] = len(winner_nodes) - 1
                    stats_out["crossword_relaxed_accepts"] = 0
                return winner_nodes, pred_tok

    top1_ids = [int(np.argmax(target_logits[u])) for u in range(n_nodes)]
    top1_logits = [float(target_logits[u, top1_ids[u]]) for u in range(n_nodes)]
    top1_protected = [
        is_crossword_protected_token(top1_ids[u], tok=tok, eog_ids=eog_ids, protect_digits=protect_digits)
        for u in range(n_nodes)
    ]
    cand_protected = [
        is_crossword_protected_token(int(token_ids[u]), tok=tok, eog_ids=eog_ids, protect_digits=protect_digits)
        for u in range(n_nodes)
    ]
    strict_flags = [
        bool(node_strict_mask[u]) if (node_strict_mask is not None and u < len(node_strict_mask)) else False
        for u in range(n_nodes)
    ]
    # 応答冒頭 N トークンを厳密保護 (言語切替や独り言モードへの暴走を防止しつつ、中盤以降の会話言い回しを緩和)
    protect_prefix_limit = max(0, int(crossword_protect_first_n_gen))
    base_gen_len = max(0, int(gen_tokens_so_far))

    # DFS で最長採択経路を厳密探索 (n_nodes <= 16 のため O(1) 時間で完了)
    best_path: list[int] = [0]
    best_strict = 0
    best_neg_gap = 0.0

    def _dfs(cur: int, path: list[int], strict_cnt: int, tot_gap: float) -> None:
        nonlocal best_path, best_strict, best_neg_gap
        cur_rank = (len(path), strict_cnt, -tot_gap, -cur)
        best_rank = (len(best_path), best_strict, best_neg_gap, -best_path[-1])
        if cur_rank > best_rank:
            best_path = list(path)
            best_strict = strict_cnt
            best_neg_gap = -tot_gap

        t1 = top1_ids[cur]
        t1_l = top1_logits[cur]
        is_prot = top1_protected[cur] or ((base_gen_len + len(path)) <= protect_prefix_limit)
        for ch in children[cur]:
            cand = int(token_ids[ch])
            if cand == t1:
                path.append(ch)
                _dfs(ch, path, strict_cnt + 1, tot_gap)
                path.pop()
                continue
            if is_prot or cand_protected[ch] or strict_flags[ch] or cand in eog_ids:
                continue
            cand_l = float(target_logits[cur, cand])
            gap = t1_l - cand_l
            if float(crossword_margin) > 0.0 and gap > float(crossword_margin):
                continue
            if float(crossword_min_prob_ratio) > 0.0:
                prob_ratio = math.exp(min(0.0, cand_l - t1_l))
                if prob_ratio < float(crossword_min_prob_ratio):
                    continue
            path.append(ch)
            _dfs(ch, path, strict_cnt, tot_gap + max(0.0, gap))
            path.pop()

    _dfs(0, [0], 0, 0.0)
    bonus_tok = top1_ids[best_path[-1]]
    if stats_out is not None:
        stats_out["strict_accepts"] = int(best_strict)
        stats_out["crossword_relaxed_accepts"] = int((len(best_path) - 1) - best_strict)
    return best_path, bonus_tok


def verify_tree_specinfer_stochastic(
    token_ids: list[int],
    parent_idx: list[int],
    node_draft_probs: dict[int, np.ndarray],
    target_logits: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """100% Lossless SpecInfer 残差分布サンプリングによる確率的ツリー検証 (`temperature > 0`)。
    各親ノード `cur` の兄弟枝を順に採択判定し、全て棄却された場合は残差分布からボーナスをサンプルする。"""
    n_nodes = len(token_ids)
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for i in range(1, n_nodes):
        children[parent_idx[i]].append(i)

    winner_nodes = [0]
    cur = 0
    inv_temp = 1.0 / max(float(temperature), 1e-5)
    while True:
        _, p_target = log_softmax_1d(target_logits[cur] * inv_temp)
        p_rem = p_target.copy()
        q_dist = node_draft_probs.get(cur)
        accepted_child = -1
        if q_dist is not None:
            for ch in children[cur]:
                tok = int(token_ids[ch])
                p_t = float(p_rem[tok])
                q_t = max(float(q_dist[tok]), 1e-12)
                if float(rng.random()) < min(1.0, p_t / q_t):
                    accepted_child = ch
                    break
                # 棄却された兄弟トークン `tok` の確率質量だけを差し引いて残差分布を更新
                p_rem[tok] = max(0.0, p_t - q_t)
                s_rem = float(np.sum(p_rem))
                if s_rem <= 1e-12:
                    p_rem = p_target.copy()
                    break
                p_rem /= s_rem
        if accepted_child >= 0:
            winner_nodes.append(accepted_child)
            cur = accepted_child
        else:
            p_rem /= max(float(np.sum(p_rem)), 1e-12)
            bonus_tok = int(rng.choice(len(p_rem), p=p_rem))
            return winner_nodes, bonus_tok


def apply_neox_rope(x: np.ndarray, positions: np.ndarray, theta: float = kDsparkRopeTheta) -> np.ndarray:
    """Qwen3 / NeoX 規約の半分割 RoPE を `[T, n_heads, head_dim]` へ適用する。"""
    head_dim = int(x.shape[-1])
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / float(head_dim)))
    angles = positions.astype(np.float32)[:, None] * inv_freq[None, :]  # [T, half]
    cos_a = np.cos(angles)[:, None, :]  # [T, 1, half]
    sin_a = np.sin(angles)[:, None, :]
    x0 = x[:, :, :half]
    x1 = x[:, :, half:]
    out0 = x0 * cos_a - x1 * sin_a
    out1 = x0 * sin_a + x1 * cos_a
    return np.concatenate([out0, out1], axis=-1).astype(np.float32)


def quantize_f32_rows_int8(mat_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2 次元 FP32 行列 `[R, D]` を行単位対称 INT8 (`int8[R, D]`, `float32[R]`) へ量子化する。"""
    arr = np.asarray(mat_f32, dtype=np.float32)
    abs_max = np.max(np.abs(arr), axis=1)
    scales = np.maximum(abs_max / kSparseMarkovInt8Max, kSparseMarkovScaleFloor).astype(np.float32)
    q_i8 = np.clip(np.rint(arr / scales[:, None]), -kSparseMarkovInt8Max, kSparseMarkovInt8Max).astype(np.int8)
    return q_i8, scales


def quantize_reader_weight_rows_int8(
    reader: Any,
    tensor_key: str,
    chunk_rows: int = kSparseMarkovRowChunkSize,
) -> tuple[np.ndarray, np.ndarray]:
    """`SafetensorsShardReader` 上の巨大重み (`markov_w2` `[163840, 512]`) を省メモリで CPU INT8 常駐化する。

    一時 FP32 バッファを `chunk_rows` 行分 (`<= 16 MiB`) に抑えつつ、163,840 行の BF16 mmap を
    ベクトル化一括変換して `~80.6 MiB` の CPU INT8 行列＋スケールへ収める (GPU VRAM 0 B)。
    """
    meta = reader.header[tensor_key]
    n_rows, dim = int(meta["shape"][0]), int(meta["shape"][1])
    dtype_str = str(meta["dtype"])
    beg, _ = meta["data_offsets"]
    q_all = np.empty((n_rows, dim), dtype=np.int8)
    s_all = np.empty((n_rows,), dtype=np.float32)

    if dtype_str == "BF16" and hasattr(reader, "_mm") and hasattr(reader, "data_base"):
        row_bytes = dim * 2
        for r0 in range(0, n_rows, chunk_rows):
            cnt = min(chunk_rows, n_rows - r0)
            u16 = np.frombuffer(
                reader._mm,
                dtype=np.uint16,
                count=cnt * dim,
                offset=reader.data_base + beg + r0 * row_bytes,
            )
            blk = (u16.astype(np.uint32) << 16).view(np.float32).reshape(cnt, dim)
            q_blk, s_blk = quantize_f32_rows_int8(blk)
            q_all[r0 : r0 + cnt] = q_blk
            s_all[r0 : r0 + cnt] = s_blk
        return q_all, s_all

    full_f32 = reader.read_f32(tensor_key).reshape(n_rows, dim)
    for r0 in range(0, n_rows, chunk_rows):
        cnt = min(chunk_rows, n_rows - r0)
        q_blk, s_blk = quantize_f32_rows_int8(full_f32[r0 : r0 + cnt])
        q_all[r0 : r0 + cnt] = q_blk
        s_all[r0 : r0 + cnt] = s_blk
    return q_all, s_all


def sparse_markov_select_topk(
    base_row_f32: np.ndarray,
    w1_vec_f32: np.ndarray,
    w2_i8: np.ndarray,
    w2_scale: np.ndarray,
    *,
    top_k: int,
    markov_alpha: float,
    inv_temp: float,
    cached_candidates: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """`base_logits[depth]` の上位 `top_k` 行のみに CPU INT8 `markov_w2` を適用し log-softmax を返す。

    `163,840 -> 256` 行 (`640x` 削減) へ絞ることで、毎ラウンド最大 15 回走っていた
    `80 MiB` GPU GEMV と `163,840` 要素 CPU `np.exp` を `< 0.1 ms` に圧縮する。
    """
    vocab_n = int(base_row_f32.shape[0])
    eff_k = max(1, min(int(top_k), vocab_n))
    if cached_candidates is None:
        if eff_k < vocab_n:
            cand_ids = np.argpartition(base_row_f32, -eff_k)[-eff_k:].astype(np.int32, copy=False)
        else:
            cand_ids = np.arange(vocab_n, dtype=np.int32)
        base_sub = np.ascontiguousarray(base_row_f32[cand_ids], dtype=np.float32)
        cached_candidates = (cand_ids, base_sub)
    else:
        cand_ids, base_sub = cached_candidates

    # [eff_k, 512] int8 -> float32 @ [512] -> [eff_k] (GPU 呼出 0 回・約 0.02 ms)
    bias_sub = (w2_i8[cand_ids].astype(np.float32) @ w1_vec_f32) * w2_scale[cand_ids]
    logits_sub = (base_sub + float(markov_alpha) * bias_sub) * float(inv_temp)
    logp_sub, prob_sub = log_softmax_1d(logits_sub)
    return cand_ids, logp_sub, prob_sub, cached_candidates


class OfficialDSparkDrafter:
    """公式 `kimi-k31-pro-dspark` (`model.safetensors`) ドラフター（GPU 8 V100 HBM2 INT8-g128 常駐 / BF16 共有両対応）。"""

    def __init__(
        self,
        dspark_dir: Path,
        fast_bridge: FastSpineBridge,
        resident_int8: bool = False,
        sparse_markov_topk: int = 0,
    ) -> None:
        self.dspark_dir = dspark_dir
        self.fast = fast_bridge
        self.config = json.loads((dspark_dir / "config.json").read_text(encoding="utf-8"))
        self.reader = SafetensorsShardReader(dspark_dir / "model.safetensors")

        self.block_size = int(self.config.get("block_size", kDsparkBlockSize))
        self.mask_token_id = int(self.config.get("mask_token_id", kDsparkMaskTokenId))
        self.sample_from_anchor = bool(self.config.get("sample_from_anchor", True))
        self.aux_layer_ids = tuple(int(x) for x in self.config.get("aux_hidden_state_layer_ids", kOfficialDsparkAuxLayerIds))
        tc = self.config["transformer_layer_config"]
        self.n_layers = int(tc["num_hidden_layers"])
        self.n_q_heads = int(tc["num_attention_heads"])
        self.n_kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        self.gqa_ratio = self.n_q_heads // self.n_kv_heads
        self.rms_eps = float(tc.get("rms_norm_eps", kDsparkRmsNormEps))
        self.rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", kDsparkRopeTheta))
        self.sliding_window = int(tc.get("sliding_window", kDsparkSlidingWindow))

        # 5 層分の事前確保連続 Target 特徴 KV キャッシュ (自動倍増・スライスゼロコピー・ロールバック O(1))
        self.kv_cap: int = kDsparkKvInitialCapacity
        self.kv_len: int = 0
        self.kv_k_buf: list[np.ndarray] = [
            np.empty((self.kv_cap, self.n_kv_heads, self.head_dim), dtype=np.float32)
            for _ in range(self.n_layers)
        ]
        self.kv_v_buf: list[np.ndarray] = [
            np.empty((self.kv_cap, self.n_kv_heads, self.head_dim), dtype=np.float32)
            for _ in range(self.n_layers)
        ]
        self.kv_pos_buf: np.ndarray = np.empty((self.kv_cap,), dtype=np.int32)

        # 小規模パラメータのみ先読み (毎ドラフトステップでの BF16->FP32 再復号を排除)
        self.hidden_norm_w = self.reader.read_f32("hidden_norm.weight")
        self.final_norm_w = self.reader.read_f32("norm.weight")
        self.conf_proj_w = self.reader.read_f32("confidence_head.proj.weight")  # [1, 7680]
        self.conf_proj_b = self.reader.read_f32("confidence_head.proj.bias")    # [1]
        self._layer_in_norm_w = [
            self.reader.read_f32(f"layers.{il}.input_layernorm.weight") for il in range(self.n_layers)
        ]
        self._layer_q_norm_w = [
            self.reader.read_f32(f"layers.{il}.self_attn.q_norm.weight")[None, None, :] for il in range(self.n_layers)
        ]
        self._layer_k_norm_w = [
            self.reader.read_f32(f"layers.{il}.self_attn.k_norm.weight")[None, None, :] for il in range(self.n_layers)
        ]
        self._layer_post_norm_w = [
            self.reader.read_f32(f"layers.{il}.post_attention_layernorm.weight") for il in range(self.n_layers)
        ]

        # オプトイン: Sparse Top-K CPU INT8 `markov_w2` (80 MiB CPU RAM / 0 B GPU VRAM)
        # 有効時は GPU 側の `markov_head.markov_w2` 常駐登録 (80 MiB VRAM) もスキップして SQ2 枠を拡充する。
        self.sparse_markov_topk: int = max(0, int(sparse_markov_topk))
        self._sparse_markov_w2_i8: np.ndarray | None = None
        self._sparse_markov_w2_scale: np.ndarray | None = None
        self.sparse_markov_load_ms: float = 0.0
        if self.sparse_markov_topk > 0 and "markov_head.markov_w2.weight" in self.reader.header:
            t_sm0 = time.monotonic()
            self._sparse_markov_w2_i8, self._sparse_markov_w2_scale = quantize_reader_weight_rows_int8(
                self.reader, "markov_head.markov_w2.weight"
            )
            self.sparse_markov_load_ms = round((time.monotonic() - t_sm0) * 1000.0, 2)

        # オプトイン: V100 GPU 8 HBM2 (900 GB/s) / GB10 へ DSpark 線形重みを INT8-g128 常駐登録
        self.resident_int8_registered = 0
        self.resident_int8_total_targets = 0
        self.resident_int8_load_ms = 0.0
        if resident_int8:
            t_reg0 = time.monotonic()
            prefixes = ["fc"]
            if self._sparse_markov_w2_i8 is None:
                prefixes.append("markov_head.markov_w2")
            for il in range(self.n_layers):
                prefixes.extend([
                    f"layers.{il}.self_attn.q_proj",
                    f"layers.{il}.self_attn.k_proj",
                    f"layers.{il}.self_attn.v_proj",
                    f"layers.{il}.self_attn.o_proj",
                    f"layers.{il}.mlp.gate_proj",
                    f"layers.{il}.mlp.up_proj",
                    f"layers.{il}.mlp.down_proj",
                ])
            self.resident_int8_total_targets = len(prefixes)
            for pfx in prefixes:
                if self.fast.register_resident_int8_bf16_weight(self.reader, pfx):
                    self.resident_int8_registered += 1
            self.resident_int8_load_ms = round((time.monotonic() - t_reg0) * 1000.0, 2)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "OfficialDSparkDrafter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @property
    def kv_positions(self) -> list[int]:
        """後方互換プロパティ: 注入済み位置座標のリストビューを返す。"""
        return self.kv_pos_buf[: self.kv_len].tolist()

    def _ensure_kv_capacity(self, needed: int) -> None:
        """事前確保 KV バッファ容量が不足した場合に自動倍増リサイズする。"""
        if needed <= self.kv_cap:
            return
        new_cap = self.kv_cap
        while new_cap < needed:
            new_cap *= 2
        new_pos = np.empty((new_cap,), dtype=np.int32)
        if self.kv_len > 0:
            new_pos[: self.kv_len] = self.kv_pos_buf[: self.kv_len]
        self.kv_pos_buf = new_pos
        for il in range(self.n_layers):
            new_k = np.empty((new_cap, self.n_kv_heads, self.head_dim), dtype=np.float32)
            new_v = np.empty((new_cap, self.n_kv_heads, self.head_dim), dtype=np.float32)
            if self.kv_len > 0:
                new_k[: self.kv_len] = self.kv_k_buf[il][: self.kv_len]
                new_v[: self.kv_len] = self.kv_v_buf[il][: self.kv_len]
            self.kv_k_buf[il] = new_k
            self.kv_v_buf[il] = new_v
        self.kv_cap = new_cap

    def reset_kv(self) -> None:
        self.kv_len = 0

    def rollback_kv(self, target_ctx_len: int) -> None:
        """DSpark 自身の注入 KV キャッシュを `pos < target_ctx_len` のみ残して O(1) 切り戻す。"""
        if self.kv_len == 0:
            return
        pos_view = self.kv_pos_buf[: self.kv_len]
        if int(pos_view[self.kv_len - 1]) < int(target_ctx_len):
            # 典型ケース: 全座標が target_ctx_len 未満なら変更不要
            return
        below = pos_view < int(target_ctx_len)
        if not bool(np.all(below)):
            self.kv_len = int(np.argmin(below))

    def inject_target_aux_hidden(self, aux_f32: np.ndarray, pos_start: int) -> float:
        """
        Target の多層隠れ状態 `aux_f32` (`[n_tok, 5, 7168]` または `[n_tok, 35840]`) を
        `fc + hidden_norm` 経由で各層の `(K, V)` へ射影し、位置 `pos_start..pos_start+n_tok-1` へ注入する。
        """
        t0 = time.monotonic()
        n_tok = int(aux_f32.shape[0])
        if n_tok <= 0:
            return 0.0
        flat = np.ascontiguousarray(aux_f32.reshape(n_tok, -1), dtype=np.float32)  # [n_tok, 35840]
        positions = np.arange(pos_start, pos_start + n_tok, dtype=np.int32)

        # inp_g = RMSNorm(flat @ fc.T, hidden_norm)
        inp_g = rms_norm(self.fast.linear_f32(flat, self.reader, "fc"), self.hidden_norm_w, eps=self.rms_eps)

        end_old = self.kv_len
        end_new = end_old + n_tok
        self._ensure_kv_capacity(end_new)

        kv_prefixes: list[str] = []
        for il in range(self.n_layers):
            p = f"layers.{il}.self_attn"
            kv_prefixes.append(f"{p}.k_proj")
            kv_prefixes.append(f"{p}.v_proj")
        kv_batched = (
            self.fast.int8_multi_linear_f32(inp_g, kv_prefixes)
            if hasattr(self.fast, "int8_multi_linear_f32")
            else None
        )
        for il in range(self.n_layers):
            p = f"layers.{il}.self_attn"
            if kv_batched is not None:
                k_raw = kv_batched[2 * il]
                v_raw = kv_batched[2 * il + 1]
            else:
                k_raw = self.fast.linear_f32(inp_g, self.reader, f"{p}.k_proj")
                v_raw = self.fast.linear_f32(inp_g, self.reader, f"{p}.v_proj")
            k_cur = k_raw.reshape(n_tok, self.n_kv_heads, self.head_dim)
            v_cur = v_raw.reshape(n_tok, self.n_kv_heads, self.head_dim)
            k_cur = rms_norm(k_cur, self._layer_k_norm_w[il], eps=self.rms_eps)
            k_cur = apply_neox_rope(k_cur, positions, theta=self.rope_theta)
            self.kv_k_buf[il][end_old:end_new] = k_cur
            self.kv_v_buf[il][end_old:end_new] = v_cur
        self.kv_pos_buf[end_old:end_new] = positions
        self.kv_len = end_new
        return (time.monotonic() - t0) * 1000.0

    def _resolve_sliding_window_start(self, min_pos: int) -> int:
        """スライディング窓下限 `min_pos` 以上の連続スライス開始添字を O(log N) で求める。"""
        if self.kv_len == 0 or min_pos <= 0:
            return 0
        pos_view = self.kv_pos_buf[: self.kv_len]
        if int(pos_view[0]) >= min_pos:
            return 0
        return int(np.searchsorted(pos_view, int(min_pos), side="left"))

    def draft_block(
        self,
        anchor_token_id: int,
        pos0: int,
        global_reader: SafetensorsShardReader,
        p_min: float = 0.0,
        causal_in_block: bool = False,
    ) -> dict[str, Any]:
        """
        `[anchor_token_id, MASK, ..., MASK]` (長さ `block_size=7`, 座標 `pos0..pos0+6`) を
        5 層 Qwen3 + Target `lm_head` + Vanilla Markov + Confidence Head で一括ドラフトする。
        """
        t0 = time.monotonic()
        n_blk = self.block_size
        t_embd, base_logits, n_ctx = self._run_backbone_base_logits(
            anchor_token_id, pos0, global_reader, causal_in_block=causal_in_block
        )

        # DSpark Vanilla Markov + Confidence Head (`dspark.cpp::build_dspark_markov_head` と完全一致)
        i_beg = 0 if self.sample_from_anchor else 1
        prev_tok = int(anchor_token_id)
        draft_tokens: list[int] = []
        confidences: list[float] = []
        markov_deltas: list[float] = []
        final_logits_list: list[np.ndarray] = []

        for i in range(i_beg, n_blk):
            w1_prev = self.reader.read_bf16_rows_f32("markov_head.markov_w1.weight", [prev_tok])  # [1, 512]
            bias = self.fast.linear_f32(w1_prev, self.reader, "markov_head.markov_w2")[0]        # [163840]
            logits_i = base_logits[i] + bias
            final_logits_list.append(logits_i)
            markov_deltas.append(float(np.mean(np.abs(bias))))

            feat = np.concatenate([t_embd[i], w1_prev[0]], axis=0)  # [7680]
            conf_logit = float(np.dot(self.conf_proj_w[0], feat) + self.conf_proj_b[0])
            conf_i = float(sigmoid(np.array([conf_logit], dtype=np.float32))[0])
            confidences.append(round(conf_i, 5))

            tok_i = int(np.argmax(logits_i))
            if p_min > 0.0 and conf_i < p_min:
                break
            draft_tokens.append(tok_i)
            prev_tok = tok_i

        return {
            "draft_tokens": draft_tokens,
            "confidences": confidences,
            "markov_bias_abs_mean": [round(x, 5) for x in markov_deltas],
            "final_logits": np.stack(final_logits_list, axis=0) if final_logits_list else base_logits[:0],
            "base_logits": base_logits,
            "n_ctx_attended": n_ctx,
            "draft_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def _run_backbone_base_logits(
        self,
        anchor_token_id: int,
        pos0: int,
        global_reader: SafetensorsShardReader,
        causal_in_block: bool = False,
        lm_head_max_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """5 層 Qwen3 バックボーン + Target 共有 lm_head を 1 回だけ実行し `(t_embd, base_logits, n_ctx)` を返す。
        事前確保連続 KV スライス + ゼロコピー GQA ブロードキャストにより、長文時も `np.stack` / `np.repeat` ゼロで
        旧実装と 100% ビット同一の注意計算を行う。"""
        n_blk = self.block_size
        blk_tokens = [int(anchor_token_id)] + [self.mask_token_id] * (n_blk - 1)
        blk_pos = np.arange(pos0, pos0 + n_blk, dtype=np.int32)
        h = global_reader.read_bf16_rows_f32("language_model.model.embed_tokens.weight", blk_tokens)

        min_pos = max(0, pos0 - self.sliding_window)
        start_idx = self._resolve_sliding_window_start(min_pos)
        n_ctx = self.kv_len - start_idx
        seq_total = n_ctx + n_blk
        # 末尾 `[kv_len : kv_len + n_blk]` を一時スクラッチ領域として利用し `np.concatenate` すらゼロ化 (kv_len は不変)
        self._ensure_kv_capacity(self.kv_len + n_blk)
        kq_scale = 1.0 / math.sqrt(float(self.head_dim))
        c_mask = (
            np.triu(np.full((n_blk, n_blk), -1e9, dtype=np.float32), k=1)[None, None, :, :]
            if causal_in_block
            else None
        )

        for il in range(self.n_layers):
            lp = f"layers.{il}"
            sp = f"{lp}.self_attn"
            x_norm = rms_norm(h, self._layer_in_norm_w[il], eps=self.rms_eps)
            qkv_batched = (
                self.fast.int8_multi_linear_f32(x_norm, [f"{sp}.q_proj", f"{sp}.k_proj", f"{sp}.v_proj"])
                if hasattr(self.fast, "int8_multi_linear_f32")
                else None
            )
            if qkv_batched is not None:
                q = qkv_batched[0].reshape(n_blk, self.n_q_heads, self.head_dim)
                k_blk = qkv_batched[1].reshape(n_blk, self.n_kv_heads, self.head_dim)
                v_blk = qkv_batched[2].reshape(n_blk, self.n_kv_heads, self.head_dim)
            else:
                q = self.fast.linear_f32(x_norm, self.reader, f"{sp}.q_proj").reshape(n_blk, self.n_q_heads, self.head_dim)
                k_blk = self.fast.linear_f32(x_norm, self.reader, f"{sp}.k_proj").reshape(n_blk, self.n_kv_heads, self.head_dim)
                v_blk = self.fast.linear_f32(x_norm, self.reader, f"{sp}.v_proj").reshape(n_blk, self.n_kv_heads, self.head_dim)
            q = rms_norm(q, self._layer_q_norm_w[il], eps=self.rms_eps)
            k_blk = rms_norm(k_blk, self._layer_k_norm_w[il], eps=self.rms_eps)
            q = apply_neox_rope(q, blk_pos, theta=self.rope_theta)
            k_blk = apply_neox_rope(k_blk, blk_pos, theta=self.rope_theta)

            self.kv_k_buf[il][self.kv_len : self.kv_len + n_blk] = k_blk
            self.kv_v_buf[il][self.kv_len : self.kv_len + n_blk] = v_blk
            k_all = self.kv_k_buf[il][start_idx : self.kv_len + n_blk]  # [S, 16, 64] ゼロコピー参照
            v_all = self.kv_v_buf[il][start_idx : self.kv_len + n_blk]  # [S, 16, 64] ゼロコピー参照

            # Contiguous 16-head GQA matmul: [16, 6*n_blk, 64] @ [16, 64, S] (zero stride-0 broadcast, 6x fewer BLAS calls!)
            q_flat = np.ascontiguousarray(
                q.reshape(n_blk, self.n_kv_heads, self.gqa_ratio, self.head_dim)
                .transpose(1, 2, 0, 3)
                .reshape(self.n_kv_heads, self.gqa_ratio * n_blk, self.head_dim)
            )
            k_t = k_all.transpose(1, 2, 0)  # [16, 64, S]
            v_t = v_all.transpose(1, 0, 2)  # [16, S, 64]
            scores = np.matmul(q_flat, k_t) * kq_scale  # [16, 6*n_blk, S]
            if c_mask is not None:
                scores = scores.reshape(self.n_kv_heads, self.gqa_ratio, n_blk, seq_total)
                scores[:, :, :, n_ctx:] += c_mask
                scores = scores.reshape(self.n_kv_heads, self.gqa_ratio * n_blk, seq_total)
            scores -= np.max(scores, axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= np.sum(scores, axis=-1, keepdims=True)
            attn_out = (
                np.matmul(scores, v_t)
                .reshape(self.n_q_heads, n_blk, self.head_dim)
                .transpose(1, 0, 2)
                .reshape(n_blk, self.n_q_heads * self.head_dim)
            )
            h = h + self.fast.linear_f32(attn_out, self.reader, f"{sp}.o_proj")
            f_norm = rms_norm(h, self._layer_post_norm_w[il], eps=self.rms_eps)
            mlp_fused = (
                self.fast.int8_swiglu_mlp_f32(
                    f_norm, f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj", f"{lp}.mlp.down_proj"
                )
                if hasattr(self.fast, "int8_swiglu_mlp_f32")
                else None
            )
            if mlp_fused is not None:
                h = h + mlp_fused
            else:
                gate = self.fast.linear_f32(f_norm, self.reader, f"{lp}.mlp.gate_proj")
                up = self.fast.linear_f32(f_norm, self.reader, f"{lp}.mlp.up_proj")
                h = h + self.fast.linear_f32(silu(gate) * up, self.reader, f"{lp}.mlp.down_proj")

        t_embd = rms_norm(h, self.final_norm_w, eps=self.rms_eps)
        t_lm = t_embd[: int(lm_head_max_rows)] if (lm_head_max_rows is not None and int(lm_head_max_rows) < t_embd.shape[0]) else t_embd
        base_logits = self.fast.linear_f32(t_lm, global_reader, "language_model.lm_head")
        return t_embd, base_logits, n_ctx

    def draft_adaptive_tree(
        self,
        anchor_token_id: int,
        pos0: int,
        global_reader: SafetensorsShardReader,
        tree_budget: int = kAdaptiveTreeDefaultBudget,
        k1_width: int = kAdaptiveTreeDepth1TopK,
        k2_width: int = kAdaptiveTreeChildTopK,
        markov_alpha: float = kAdaptiveTreeDefaultMarkovAlpha,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """NEON_KIMI_NEXT_DECISION.md Section 3C 準拠の 1-pass Best-First Adaptive Markov Tree 構築。

        設計理由 (`tree_budget=16` & 2-Block 非採用の根拠):
          - 追加 Transformer 順伝播ゼロ (1-pass `block_size=7`) のまま、高確信領域は深く
            (`max_depth <= 7`)、低確信領域は幅広 (`k1_width=6`, `k2_width=3`, 最大 `kKimiTreeMaxNodes=16`
            ノード) に自動変形し、WMMA 16×16×16 タイル 1 回分で多分岐仮説を検証できる。
          - DSpark 5 層バックボーンはプレフィックス KV に Target 5 層 `aux_hidden_states` を前提に
            学習されているため、Target aux 無しで Block 2 (`pos0+7..pos0+13`) を擬似連結すると
            分布乖離と 2 倍のドラフト遅延を招く。そのため本関数は 1-pass に徹し、深さ `8..15` の
            長距離線形ドラフトは GPU コスト 0 の `kimi_v7_prompt_lookup.py` へ委ねる。
        """
        t0 = time.monotonic()
        budget = max(2, min(int(tree_budget), kKimiTreeMaxNodes))
        t_bb0 = time.monotonic()
        i_beg = 0 if self.sample_from_anchor else 1
        eff_max_lm_rows = min(self.block_size, i_beg + min(8, max(2, budget - 1)))
        t_embd, base_logits, n_ctx = self._run_backbone_base_logits(
            anchor_token_id, pos0, global_reader, causal_in_block=False, lm_head_max_rows=eff_max_lm_rows
        )
        backbone_ms = (time.monotonic() - t_bb0) * 1000.0
        max_depth = min(self.block_size - i_beg, int(base_logits.shape[0]) - i_beg)
        inv_temp = (1.0 / max(float(temperature), 1e-5)) if temperature > 0.0 else 1.0

        def _select_top_k_indices(logp: np.ndarray, width: int) -> np.ndarray:
            vocab_n = int(logp.shape[0])
            eff_w = max(1, min(int(width), vocab_n))
            if eff_w >= vocab_n:
                return np.argsort(-logp)
            top_idx = np.argpartition(logp, -eff_w)[-eff_w:]
            return top_idx[np.argsort(-logp[top_idx])]

        # node 0 = 直近確定アンカー
        token_ids: list[int] = [int(anchor_token_id)]
        parent_idx: list[int] = [-1]
        depths: list[int] = [0]
        cum_scores: list[float] = [0.0]
        node_draft_probs: dict[int, np.ndarray] = {}
        root_top_ids: np.ndarray | None = None
        root_top_probs: np.ndarray | None = None
        markov_calls = 0
        t_mk0 = time.monotonic()

        sparse_topk = int(getattr(self, "sparse_markov_topk", 0))
        sparse_w2_i8 = getattr(self, "_sparse_markov_w2_i8", None)
        sparse_w2_scale = getattr(self, "_sparse_markov_w2_scale", None)
        use_sparse_markov = (
            sparse_topk > 0
            and sparse_w2_i8 is not None
            and sparse_w2_scale is not None
            and float(temperature) == 0.0
        )

        if use_sparse_markov:
            assert sparse_w2_i8 is not None
            assert sparse_w2_scale is not None
            w1_cache: dict[int, np.ndarray] = {}
            depth_cand_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def get_w1(tok_id: int) -> np.ndarray:
                cached = w1_cache.get(tok_id)
                if cached is not None:
                    return cached
                w1 = self.reader.read_bf16_rows_f32("markov_head.markov_w1.weight", [int(tok_id)])[0]
                w1_cache[tok_id] = w1
                return w1

            # 深さ 1 (i_beg) の上位 K1 件を Sparse Top-K CPU INT8 Markov で抽出
            w1_root = get_w1(int(anchor_token_id))
            markov_calls += 1
            c_ids_d1, logp_d1, prob_d1, cached_d1 = sparse_markov_select_topk(
                base_logits[i_beg],
                w1_root,
                sparse_w2_i8,
                sparse_w2_scale,
                top_k=sparse_topk,
                markov_alpha=float(markov_alpha),
                inv_temp=inv_temp,
                cached_candidates=depth_cand_cache.get(i_beg),
            )
            depth_cand_cache[i_beg] = cached_d1
            export_k = min(kSparseMarkovRootTopKExport, int(logp_d1.shape[0]))
            export_ord = _select_top_k_indices(logp_d1, export_k)
            root_top_ids = np.ascontiguousarray(c_ids_d1[export_ord], dtype=np.int32)
            root_top_probs = np.ascontiguousarray(prob_d1[export_ord], dtype=np.float32)

            feat0 = np.concatenate([t_embd[i_beg], w1_root], axis=0)
            root_conf = float(
                sigmoid(np.array([float(np.dot(self.conf_proj_w[0], feat0) + self.conf_proj_b[0])], dtype=np.float32))[0]
            )

            heap: list[tuple[float, int, int, int, int]] = []
            seq_id = 0
            top_k1_local = export_ord[: max(1, min(int(k1_width), int(export_ord.shape[0])))]
            for loc_i in top_k1_local.tolist():
                seq_id += 1
                heapq.heappush(heap, (-float(logp_d1[loc_i]), seq_id, 1, 0, int(c_ids_d1[loc_i])))

            while len(token_ids) < budget and heap:
                neg_sc, _, dep, par, tid = heapq.heappop(heap)
                sc = -neg_sc
                nid = len(token_ids)
                token_ids.append(tid)
                parent_idx.append(par)
                depths.append(dep)
                cum_scores.append(sc)

                if dep < max_depth and len(token_ids) < budget:
                    d_slot = i_beg + dep
                    w1_u = get_w1(tid)
                    markov_calls += 1
                    c_ids_u, logp_u, _, cached_u = sparse_markov_select_topk(
                        base_logits[d_slot],
                        w1_u,
                        sparse_w2_i8,
                        sparse_w2_scale,
                        top_k=sparse_topk,
                        markov_alpha=float(markov_alpha),
                        inv_temp=inv_temp,
                        cached_candidates=depth_cand_cache.get(d_slot),
                    )
                    depth_cand_cache[d_slot] = cached_u
                    top_k2_local = _select_top_k_indices(logp_u, k2_width)
                    for loc_j in top_k2_local.tolist():
                        seq_id += 1
                        heapq.heappush(
                            heap,
                            (-(sc + float(logp_u[loc_j])), seq_id, dep + 1, nid, int(c_ids_u[loc_j])),
                        )
        else:
            markov_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def get_markov(tok_id: int) -> tuple[np.ndarray, np.ndarray]:
                nonlocal markov_calls
                cached = markov_cache.get(tok_id)
                if cached is not None:
                    return cached
                markov_calls += 1
                w1 = self.reader.read_bf16_rows_f32("markov_head.markov_w1.weight", [int(tok_id)])
                bias = self.fast.linear_f32(w1, self.reader, "markov_head.markov_w2")[0]
                markov_cache[tok_id] = (w1[0], bias)
                return w1[0], bias

            # 深さ 1 (i_beg) の上位 K1 個を優先度キュー (max-heap -> 負の累積 log P) へ投入
            w1_root, bias_root = get_markov(int(anchor_token_id))
            logits_d1 = (base_logits[i_beg] + float(markov_alpha) * bias_root) * inv_temp
            logp_d1, prob_d1 = log_softmax_1d(logits_d1)
            node_draft_probs[0] = prob_d1
            feat0 = np.concatenate([t_embd[i_beg], w1_root], axis=0)
            root_conf = float(
                sigmoid(np.array([float(np.dot(self.conf_proj_w[0], feat0) + self.conf_proj_b[0])], dtype=np.float32))[0]
            )

            # Max-heap item: (-cum_score, tie_breaker, depth, parent_node_idx, tok_id)
            heap = []
            seq_id = 0
            top_k1 = _select_top_k_indices(logp_d1, k1_width)
            for tid in top_k1.tolist():
                seq_id += 1
                heapq.heappush(heap, (-float(logp_d1[tid]), seq_id, 1, 0, int(tid)))

            while len(token_ids) < budget and heap:
                neg_sc, _, dep, par, tid = heapq.heappop(heap)
                sc = -neg_sc
                nid = len(token_ids)
                token_ids.append(tid)
                parent_idx.append(par)
                depths.append(dep)
                cum_scores.append(sc)

                # 深さ dep+1 の候補を展開 (追加 Transformer 順伝播は不要、base_logits[i_beg + dep] を再利用)
                if dep < max_depth and len(token_ids) < budget:
                    _, bias_u = get_markov(tid)
                    logits_next = (base_logits[i_beg + dep] + float(markov_alpha) * bias_u) * inv_temp
                    logp_next, prob_next = log_softmax_1d(logits_next)
                    node_draft_probs[nid] = prob_next
                    top_k2 = _select_top_k_indices(logp_next, k2_width)
                    for child_tok in top_k2.tolist():
                        seq_id += 1
                        heapq.heappush(heap, (-(sc + float(logp_next[child_tok])), seq_id, dep + 1, nid, int(child_tok)))

        markov_ms = (time.monotonic() - t_mk0) * 1000.0
        plan = build_tree_verify_plan(token_ids, parent_idx)
        depth1_width = sum(1 for d in depths if d == 1)
        out_dict: dict[str, Any] = {
            "plan": plan,
            "token_ids": token_ids,
            "parent_idx": parent_idx,
            "depths": depths,
            "cum_scores": [round(s, 5) for s in cum_scores],
            "max_depth": max(depths),
            "depth1_width": depth1_width,
            "root_confidence": round(root_conf, 5),
            "node_draft_probs": node_draft_probs,
            "source": "dspark_adaptive_tree",
            "n_ctx_attended": n_ctx,
            "backbone_ms": round(backbone_ms, 2),
            "markov_ms": round(markov_ms, 2),
            "markov_calls": int(markov_calls),
            "draft_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }
        if root_top_ids is not None and root_top_probs is not None:
            out_dict["root_top_ids"] = root_top_ids
            out_dict["root_top_probs"] = root_top_probs
        return out_dict


def _parse_moe_gpu_indices(raw: str) -> list[int] | None:
    return [int(x) for x in raw.split(",") if x.strip()] if raw else None


def parse_moe_gpu_weights(raw: str) -> list[int] | str | None:
    """`--moe-gpu-weights` を解析する (`""` -> None, `"auto"` -> `"auto"`, `"1,1,2,2"` -> `[1,1,2,2]`)。"""
    norm = raw.strip() if raw else ""
    if not norm:
        return None
    if norm.lower() == "auto":
        return "auto"
    weights = [int(x.strip()) for x in norm.split(",") if x.strip()]
    if any(w < 1 for w in weights):
        raise ValueError(f"--moe-gpu-weights values must all be >= 1, got {weights}")
    return weights


def resolve_moe_batch_staging_slots(moe_batch_staging_slots: int, moe_gpus: list[int] | None) -> int:
    """`--moe-batch-staging-slots` 未指定 (0) 時に 6 GPU 以上なら 32、未満なら 128 を自動選択する。"""
    if int(moe_batch_staging_slots) > 0:
        return int(moe_batch_staging_slots)
    if moe_gpus and len(moe_gpus) >= kMoeAutoSlimGpuThreshold:
        return kMoeRuntimeSlimMaxBatchSlots
    return kDefaultMoeBatchStagingSlots


def build_fast_runner_kwargs(
    args: argparse.Namespace,
    runner_cls: Any = KimiV7FastRunner,
) -> dict[str, Any]:
    """CLI 引数から `KimiV7FastRunner` コンストラクタ引数を構築する。

    互換性方針:
      - 兄弟機能フラグ (`--spine-gpu-indices`, `--resident-spine`, `--spine-min-free-mib`) は
        明示指定時のみ転送し、未指定時は既存デフォルト動作を 100% 維持する。
      - MoE ヘッドルーム引数は `runner_cls.__init__` が受理する場合に直接渡し、
        LRU キャッシュ本体は `_maybe_activate_moe_lru()` で Spine・DSpark 常駐完了後に安全確保する。
    """
    moe_gpus = _parse_moe_gpu_indices(getattr(args, "moe_gpu_indices", ""))
    staging_slots = resolve_moe_batch_staging_slots(
        int(getattr(args, "moe_batch_staging_slots", 0)), moe_gpus
    )
    kwargs: dict[str, Any] = {
        "store_root": args.store_root,
        "fast_lib_path": args.fast_lib,
        "moe_lib_path": args.moe_lib,
        "m_active": args.m_active,
        "io_threads": args.threads,
        "gpu_idx": args.spine_gpu_idx,
        "moe_gpu_idx": args.moe_gpu_idx,
        "moe_gpu_indices": moe_gpus,
        "dspark_gpu_idx": args.dspark_gpu_idx,
        "aux_spine_gpu_idx": args.aux_spine_gpu_idx,
        "max_unique_experts": staging_slots,
        "resident_lm_head_int8": args.resident_int8,
        "overlap_shared_moe": args.overlap_shared_moe,
        "spec_prefetch": args.spec_prefetch,
        "preattn_prefetch": args.preattn_prefetch,
        "moe_evict_pagecache": args.moe_evict_pagecache,
    }

    # 兄弟機能: 明示指定時のみ転送 (既存コマンドと 100% 後方互換)
    spine_gpus_raw = getattr(args, "spine_gpu_indices", "")
    if spine_gpus_raw:
        kwargs["spine_gpu_indices"] = _parse_moe_gpu_indices(spine_gpus_raw)
    if bool(getattr(args, "resident_spine", False)):
        kwargs["resident_spine"] = True
    spine_min_free_mib = int(getattr(args, "spine_min_free_mib", 0))
    if spine_min_free_mib > 0:
        kwargs["spine_min_free_mib"] = spine_min_free_mib

    # `KimiV7FastRunner.__init__` が MoE ヘッドルーム引数を直接受け取る場合は合わせて転送
    try:
        sig = inspect.signature(runner_cls.__init__)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = False

    moe_min_free_mib = int(getattr(args, "moe_min_free_mib", 0))
    if moe_min_free_mib > 0 and (accepts_var_kw or "moe_min_free_mib" in params):
        kwargs["moe_min_free_mib"] = moe_min_free_mib

    moe_weights_parsed = parse_moe_gpu_weights(getattr(args, "moe_gpu_weights", ""))
    if moe_weights_parsed is not None and (accepts_var_kw or "moe_gpu_weights" in params):
        kwargs["moe_gpu_weights"] = moe_weights_parsed

    # Kimi-Nozo オプトイン引数 (既定値と異なる場合のみ転送し後方互換性を完全保持)
    nozo_k = int(getattr(args, "nozo_active_experts", kDefaultNozoActiveExperts))
    if nozo_k != kDefaultNozoActiveExperts and (accepts_var_kw or "nozo_active_experts" in params):
        kwargs["nozo_active_experts"] = nozo_k
    nozo_bias = float(getattr(args, "nozo_cache_bias", 0.0))
    if nozo_bias > 0.0 and (accepts_var_kw or "nozo_cache_bias" in params):
        kwargs["nozo_cache_bias"] = nozo_bias
    nozo_max_cold = int(getattr(args, "nozo_max_cold_experts", -1))
    if nozo_max_cold >= 0 and (accepts_var_kw or "nozo_max_cold_experts_per_layer" in params):
        kwargs["nozo_max_cold_experts_per_layer"] = nozo_max_cold
    nozo_m_sched = str(getattr(args, "nozo_layer_m_schedule", "") or "").strip()
    if nozo_m_sched and (accepts_var_kw or "nozo_layer_m_schedule" in params):
        kwargs["nozo_layer_m_schedule"] = parse_nozo_layer_m_schedule(nozo_m_sched)

    return kwargs


def _maybe_activate_moe_lru(runner: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Spine・DSpark 常駐完了後の残余空き VRAM を使って MoE Hot-Expert LRU キャッシュと
    異種 GPU シャーディング重み (`--moe-gpu-weights`) を有効化する。

    重要不変条件:
      - Spine (`--resident-spine`) および DSpark (`--resident-int8`) 確保完了後に実行することで、
        `-1` 自動確保が残余空き VRAM を正確に測定し、Spine/DSpark の領域を圧迫しない。
      - `--moe-gpu-weights auto` は各 GPU の確保済み `sq2_cap` から重みを自動算出するため、
        LRU 確保完了直後に適用する。
    """
    sq2_slots = int(getattr(args, "moe_lru_sq2_slots", 0))
    fine_neurons = int(getattr(args, "moe_lru_fine_neurons", 0))
    min_free_mib = int(getattr(args, "moe_min_free_mib", 0))
    weights_parsed = parse_moe_gpu_weights(getattr(args, "moe_gpu_weights", ""))
    if not hasattr(runner, "moe") or not hasattr(runner.moe, "get_lru_summary"):
        return {"enabled": False}
    cur = runner.moe.get_lru_summary()
    if (sq2_slots != 0 or fine_neurons != 0) and not cur.get("enabled", False):
        cur = runner.moe.init_expert_lru_cache(
            sq2_lru_experts=sq2_slots,
            fine_lru_neurons=fine_neurons,
            min_free_mib=(min_free_mib if min_free_mib > 0 else None),
        )
    if weights_parsed is not None and hasattr(runner.moe, "set_gpu_weights"):
        runner.moe.set_gpu_weights(weights_parsed)
        cur = runner.moe.get_lru_summary()
    if cur.get("enabled", False) or weights_parsed is not None:
        is_full_sq4 = bool(hasattr(runner.moe, "get_full_sq4_mode") and runner.moe.get_full_sq4_mode())
        expert_size_mib = (17547264.0 / (1024.0 * 1024.0)) if is_full_sq4 else (9295872.0 / (1024.0 * 1024.0))
        cap_label = "full_sq4_cap" if is_full_sq4 else "sq2_cap"
        print(
            f"[MOE-LRU] Ready across {cur['gpu_count']} GPU(s) (weights={cur.get('gpu_weights', [])}): "
            f"{cap_label}={cur['sq2_total_cap_experts']} experts "
            f"({cur['sq2_total_cap_experts'] * expert_size_mib / 1024.0:.2f} GiB), "
            f"fine_cap={cur['fine_total_cap_neurons']} neurons "
            f"({cur['fine_total_cap_neurons'] * 2688 / (1024.0 ** 3):.2f} GiB), "
            f"min_free_mib={min_free_mib}",
            flush=True,
        )
    return cur


def compute_round_moe_lru_delta(prev_summary: dict[str, Any], cur_summary: dict[str, Any]) -> dict[str, Any]:
    """前後スナップショット差分から 1 ラウンドの MoE VRAM LRU ヒット率と累積値を算出する。"""
    d_sq2_h = int(cur_summary.get("sq2_hits", 0)) - int(prev_summary.get("sq2_hits", 0))
    d_sq2_m = int(cur_summary.get("sq2_misses", 0)) - int(prev_summary.get("sq2_misses", 0))
    d_fine_h = int(cur_summary.get("fine_hits", 0)) - int(prev_summary.get("fine_hits", 0))
    d_fine_m = int(cur_summary.get("fine_misses", 0)) - int(prev_summary.get("fine_misses", 0))
    sq2_tot = d_sq2_h + d_sq2_m
    fine_tot = d_fine_h + d_fine_m
    return {
        "enabled": bool(cur_summary.get("enabled", False)),
        "sq2_hit_pct": round(100.0 * d_sq2_h / sq2_tot, 2) if sq2_tot > 0 else 0.0,
        "fine_hit_pct": round(100.0 * d_fine_h / fine_tot, 2) if fine_tot > 0 else 0.0,
        "round_sq2_hits": d_sq2_h,
        "round_sq2_misses": d_sq2_m,
        "round_fine_hits": d_fine_h,
        "round_fine_misses": d_fine_m,
        "cum_sq2_hit_pct": float(cur_summary.get("sq2_hit_pct", 0.0)),
        "cum_fine_hit_pct": float(cur_summary.get("fine_hit_pct", 0.0)),
        "sq2_total_cap_experts": int(cur_summary.get("sq2_total_cap_experts", 0)),
        "fine_total_cap_neurons": int(cur_summary.get("fine_total_cap_neurons", 0)),
    }


def run_dspark_unit_verify(args: argparse.Namespace) -> dict[str, Any]:
    """実公式 DSpark 重み + 実 Target V7 利用可能層で Phase 1 接続・ロールバック・Export View を完全検証する。"""
    tok = PureTiktokenBPE(args.tok_model)
    prompt_ids = tok.encode(args.prompt, add_bos=True)
    print(f"[DSPARK-VERIFY] Prompt ({len(prompt_ids)} tok): {args.prompt!r}", flush=True)

    with KimiV7FastRunner(**build_fast_runner_kwargs(args)) as runner:
        avail = runner.list_available_layers()
        verify_layers = avail[: args.max_verify_layers]
        # 部分層テスト用に利用可能層の末尾 5 層を aux スロット 0..4 に割り当て (全 93 層時は [76,80,84,88,92])
        is_full_93 = len(avail) == kNumLayersTotal
        aux_ids = kOfficialDsparkAuxLayerIds if is_full_93 else tuple((verify_layers * 5)[:5])
        print(f"[DSPARK-VERIFY] Target layers={verify_layers} (full_93={is_full_93}), aux_ids={aux_ids}", flush=True)

        # 3-GPU ハイブリッド対応: DSpark と lm_head は専用 V100 GPU 8 (`runner.dspark_fast`) へ常駐
        with OfficialDSparkDrafter(args.dspark_dir, runner.dspark_fast, resident_int8=args.resident_int8) as drafter:
            _maybe_activate_moe_lru(runner, args)
            dev_info = runner.dspark_fast.get_device_info()
            # オプトイン INT8-g128 常駐時は BF16 ストリーミング参照との lm_head 一致を事前検査
            int8_parity: dict[str, Any] = {"enabled": bool(args.resident_int8)}
            if args.resident_int8:
                rng_p = np.random.default_rng(77)
                x_test = rng_p.standard_normal((2, kHiddenSize)).astype(np.float32) * 0.1
                y_bf16 = runner.dspark_fast.linear_f32(x_test, runner._global_reader, "language_model.lm_head", bypass_resident=True)
                y_i8 = runner.dspark_fast.linear_f32(x_test, runner._global_reader, "language_model.lm_head", bypass_resident=False)
                lm_cos = vec_cos(y_bf16, y_i8)
                lm_top1_match = bool(np.array_equal(np.argmax(y_bf16, axis=-1), np.argmax(y_i8, axis=-1)))
                int8_parity = {
                    "enabled": True,
                    "device": dev_info,
                    "lm_head_resident_int8": runner.lm_head_resident_int8,
                    "dspark_resident_tensors": f"{drafter.resident_int8_registered}/{drafter.resident_int8_total_targets}",
                    "dspark_resident_load_ms": drafter.resident_int8_load_ms,
                    "lm_head_bf16_vs_int8_cos": round(lm_cos, 8),
                    "lm_head_bf16_vs_int8_top1_exact": lm_top1_match,
                }
                if lm_cos < 0.9995 or not lm_top1_match:
                    raise RuntimeError(f"INT8-g128 lm_head parity FAILED: cos={lm_cos}, top1_match={lm_top1_match}")
            # 1) Prefill Target V7 + read aux_hidden_states (chunked <=32 tok) with kv_generation_id guard
            n_pre = len(prompt_ids)
            pre, inj_ms, _ = prefill_prompt_chunked(
                runner=runner,
                drafter=drafter,
                prompt_ids=prompt_ids,
                layers=verify_layers,
                aux_layer_ids=aux_ids,
                verify_generation_guard=True,
            )
            view_pre, pages_pre = runner.fast.get_dspark_export()
            gen_before = int(view_pre.kv_generation_id)
            gen_after_read = gen_before

            # 2) Draft 7 tokens from real official DSpark weights after chunked KV injection
            anchor_tok = int(np.argmax(pre["logits"][0]))
            draft_res = drafter.draft_block(anchor_tok, pos0=n_pre, global_reader=runner._global_reader, p_min=0.0)
            draft_toks = draft_res["draft_tokens"]
            print(
                f"[DSPARK-VERIFY] inject={inj_ms:.1f} ms | draft_7={draft_res['draft_ms']:.1f} ms | "
                f"anchor={anchor_tok} ({tok.decode([anchor_tok])!r}) | "
                f"draft_ids={draft_toks} | conf={draft_res['confidences']} | "
                f"markov_abs_mean={draft_res['markov_bias_abs_mean']}",
                flush=True,
            )

            # 3) Target V7 T=8 verify block ([anchor_tok] + 7 draft tokens) -> partial accept -> rollback!
            verify_block = [anchor_tok] + draft_toks
            ver_out = runner.forward_step(
                verify_block,
                verify_layers,
                save_snapshot=True,
                compute_logits_all_tokens=True,
                aux_layer_ids=aux_ids,
            )
            gen_after_ver = int(ver_out["export_view"].kv_generation_id)

            # Greedy verification
            n_accept = 0
            target_preds = [int(np.argmax(ver_out["logits"][j])) for j in range(len(verify_block))]
            for j, dt in enumerate(draft_toks):
                if target_preds[j] == dt:
                    n_accept += 1
                else:
                    break
            bonus_tok = target_preds[n_accept]
            # Rollback試験を強制的に部分採択 (例: 採択長 = min(max(n_accept, 2), 6) の仮想ロールバック検証も別実施)
            n_commit = 1 + n_accept
            new_ctx = n_pre + n_commit
            accepted_seq = verify_block[:n_commit]
            acc_aux = np.stack([runner.fast.copy_aux_hidden_host(j) for j in range(n_commit)], axis=0)
            runner.fast.rollback(new_ctx, new_anchor_token_id=accepted_seq[-1])
            view_rb, pages_rb = runner.fast.get_dspark_export()
            gen_after_rb = int(view_rb.kv_generation_id)

            # 4) DSpark KV rollback exact parity test:
            #    inject(acc_aux) + inject(dummy 3 tokens) -> rollback_kv(new_ctx) vs clean inject(acc_aux)
            drafter.inject_target_aux_hidden(acc_aux, pos_start=n_pre)
            draft_clean = drafter.draft_block(bonus_tok, pos0=new_ctx, global_reader=runner._global_reader)
            dummy_aux = np.ones((3, 5, kHiddenSize), dtype=np.float32) * 0.1
            drafter.inject_target_aux_hidden(dummy_aux, pos_start=new_ctx)
            drafter.rollback_kv(new_ctx)
            draft_after_rb = drafter.draft_block(bonus_tok, pos0=new_ctx, global_reader=runner._global_reader)
            dspark_rb_cos = vec_cos(draft_clean["final_logits"], draft_after_rb["final_logits"])
            dspark_rb_exact_ids = draft_clean["draft_tokens"] == draft_after_rb["draft_tokens"]

            all_finite = (
                bool(np.all(np.isfinite(draft_res["final_logits"])))
                and bool(np.all(np.isfinite(draft_after_rb["final_logits"])))
                and all(0.0 <= c <= 1.0 for c in draft_res["confidences"])
                and len(draft_toks) == drafter.block_size
                and all(x > 0.0 for x in draft_res["markov_bias_abs_mean"])
                and (gen_after_rb > gen_after_ver > gen_before)
                and int(view_rb.ctx_len) == new_ctx
                and dspark_rb_cos >= 0.999999
                and dspark_rb_exact_ids
            )
            report = {
                "pass": bool(all_finite),
                "dspark_weights_file": str(args.dspark_dir / "model.safetensors"),
                "dspark_n_tensors": len([k for k in drafter.reader.header if k != "__metadata__"]),
                "dspark_block_size": drafter.block_size,
                "dspark_aux_layer_ids_official": list(drafter.aux_layer_ids),
                "target_layers_used": verify_layers,
                "full_93_layers": is_full_93,
                "inject_prefill_ms": round(inj_ms, 2),
                "draft_7_tokens_cold_ms": draft_res["draft_ms"],
                "draft_7_tokens_warm_ms": draft_clean["draft_ms"],
                "target_verify_T8_ms": ver_out["step_total_ms"],
                "draft_tokens_step1": draft_toks,
                "draft_confidences_step1": draft_res["confidences"],
                "markov_bias_abs_mean_step1": draft_res["markov_bias_abs_mean"],
                "greedy_accept_count_partial_layers_note": n_accept,
                "kv_generation_ids": {
                    "after_prefill": gen_before,
                    "after_verify_T8": gen_after_ver,
                    "after_rollback": gen_after_rb,
                },
                "dspark_kv_rollback_logits_cos": round(dspark_rb_cos, 8),
                "dspark_kv_rollback_exact_token_match": dspark_rb_exact_ids,
                "resident_int8_hbm2_audit": int8_parity,
                "moe_lru_summary": runner.moe.get_lru_summary(),
                "phase2_export_view_after_rollback": view_rb.to_summary_dict(pages_rb),
            }
            print("[DSPARK-VERIFY RESULT] " + json.dumps(report, indent=2), flush=True)
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            if not all_finite:
                raise RuntimeError("DSpark bridge unit verification FAILED!")
            return report


def run_adaptive_tree_verify(args: argparse.Namespace) -> dict[str, Any]:
    """NEON_KIMI_NEXT_DECISION.md Section 3B/3C 必須セルフテスト:
      1. 任意分岐ツリー (B=8, 深さ 3) 全 8 ノードの 1-pass 出力 vs 各葉までの逐次 AR 厳密一致 (cos>=0.999999, top1 100%)
      2. 非連続勝者経路 [0, 1, 4, 7] の commit_tree_path 圧縮 + kv_generation_id 単調増加 + 次トークン逐次一致
      3. 公式 DSpark 1-pass Best-First Adaptive Tree (B=8 / B=16) 生成 -> Target 検証 -> コミット E2E"""
    tok = PureTiktokenBPE(args.tok_model)
    prompt_ids = tok.encode(args.prompt, add_bos=True)
    extra_ids = tok.encode(" Jupiter is famous for its Great Red Spot.", add_bos=False)
    tree_tok_pool = (extra_ids + prompt_ids)[:16]

    with KimiV7FastRunner(**build_fast_runner_kwargs(args)) as runner:
        _maybe_activate_moe_lru(runner, args)
        avail = runner.list_available_layers()
        verify_layers = avail[: args.max_verify_layers]
        is_full_93 = len(avail) == kNumLayersTotal
        aux_ids = kOfficialDsparkAuxLayerIds if is_full_93 else tuple((verify_layers * 5)[:5])
        print(f"[TREE-VERIFY] Layers={verify_layers} (avail={len(avail)}/93), aux_ids={aux_ids}", flush=True)

        # ---- Test 1A: M=0 (離散 Top-M 境界なし) でツリー状態伝播そのものの厳密一致 (max <= 1e-5) を検証 ----
        branch_tokens = [int(x) for x in tree_tok_pool[:8]]
        branch_parents = [-1, 0, 0, 0, 1, 1, 2, 4]
        plan = build_tree_verify_plan(branch_tokens, branch_parents)

        runner.fast.reset_cache()
        runner.forward_step(prompt_ids, verify_layers, aux_layer_ids=aux_ids, m_active_override=0)
        tree_m0 = runner.forward_step([], verify_layers, aux_layer_ids=aux_ids, tree_plan=plan, m_active_override=0)
        m0_max_diff = 0.0
        m0_min_cos = 1.0
        for nid in range(8):
            path_m0: list[int] = []
            c = nid
            while c >= 0:
                path_m0.append(c)
                c = branch_parents[c]
            path_m0.reverse()
            runner.fast.reset_cache()
            runner.forward_step(prompt_ids, verify_layers, aux_layer_ids=aux_ids, m_active_override=0)
            seq_m0 = runner.forward_step(
                [branch_tokens[idx] for idx in path_m0], verify_layers, aux_layer_ids=aux_ids, m_active_override=0
            )
            m0_min_cos = min(m0_min_cos, vec_cos(tree_m0["h_final"][nid : nid + 1], seq_m0["h_final"][-1:]))
            m0_max_diff = max(m0_max_diff, float(np.max(np.abs(tree_m0["h_final"][nid : nid + 1] - seq_m0["h_final"][-1:]))))
        test1a_pass = (m0_min_cos >= 0.999999) and (m0_max_diff <= 1e-5)

        # ---- Test 1B: フル Hybrid MoE (M=256) の任意分岐 B=8 ツリー全 8 ノード vs 逐次 AR 一致 ----
        runner.fast.reset_cache()
        pre = runner.forward_step(prompt_ids, verify_layers, aux_layer_ids=aux_ids)
        gen_pre = int(pre["export_view"].kv_generation_id)
        tree_out = runner.forward_step([], verify_layers, aux_layer_ids=aux_ids, tree_plan=plan)
        gen_tree = int(tree_out["export_view"].kv_generation_id)
        # 勝者経路 [0, 1, 4, 7] の aux_hidden をコミット前に退避して圧縮一致も確認
        pre_commit_winner = [0, 1, 4, 7]
        expected_winner_aux = np.stack([runner.fast.copy_aux_hidden_host(w) for w in pre_commit_winner], axis=0)

        # ---- Test 2: Commit non-contiguous winning path [0, 1, 4, 7] + next decode token ----
        next_tok = int(tree_tok_pool[8])
        runner.fast.commit_tree_path(pre_commit_winner, new_anchor_token_id=branch_tokens[pre_commit_winner[-1]])
        view_commit, pages_commit = runner.fast.get_dspark_export()
        gen_commit = int(view_commit.kv_generation_id)
        compacted_aux = np.stack([runner.fast.copy_aux_hidden_host(k) for k in range(len(pre_commit_winner))], axis=0)
        aux_compact_cos = vec_cos(expected_winner_aux.reshape(len(pre_commit_winner), -1), compacted_aux.reshape(len(pre_commit_winner), -1))
        aux_compact_max = float(np.max(np.abs(expected_winner_aux - compacted_aux)))
        after_commit_next = runner.forward_step([next_tok], verify_layers, aux_layer_ids=aux_ids)

        # Compare EVERY SINGLE NODE (0..7) against clean sequential AR of its exact ancestor path!
        node_checks: list[dict[str, Any]] = []
        min_node_h_cos = 1.0
        max_node_h_diff = 0.0
        min_node_l_cos = 1.0
        all_top1_exact = True
        for nid in range(8):
            path: list[int] = []
            c = nid
            while c >= 0:
                path.append(c)
                c = branch_parents[c]
            path.reverse()
            seq_toks = [branch_tokens[idx] for idx in path]
            runner.fast.reset_cache()
            runner.forward_step(prompt_ids, verify_layers, aux_layer_ids=aux_ids)
            seq_out = runner.forward_step(seq_toks, verify_layers, compute_logits_all_tokens=True, aux_layer_ids=aux_ids)
            h_cos = vec_cos(tree_out["h_final"][nid : nid + 1], seq_out["h_final"][-1:])
            h_diff = float(np.max(np.abs(tree_out["h_final"][nid : nid + 1] - seq_out["h_final"][-1:])))
            l_cos = vec_cos(tree_out["logits"][nid : nid + 1], seq_out["logits"][-1:])
            t_top1 = int(np.argmax(tree_out["logits"][nid]))
            s_top1 = int(np.argmax(seq_out["logits"][-1]))
            min_node_h_cos = min(min_node_h_cos, h_cos)
            max_node_h_diff = max(max_node_h_diff, h_diff)
            min_node_l_cos = min(min_node_l_cos, l_cos)
            if t_top1 != s_top1:
                all_top1_exact = False
            node_checks.append({
                "node": nid,
                "path": path,
                "h_cos": round(h_cos, 8),
                "h_max_diff": round(h_diff, 7),
                "logits_cos": round(l_cos, 8),
                "top1_exact": t_top1 == s_top1,
            })

        # Clean sequential baseline for Test 2 (prompt + winner_path + next_tok)
        winner_seq = [branch_tokens[w] for w in pre_commit_winner]
        runner.fast.reset_cache()
        runner.forward_step(prompt_ids + winner_seq, verify_layers, aux_layer_ids=aux_ids)
        clean_next = runner.forward_step([next_tok], verify_layers, aux_layer_ids=aux_ids)
        commit_next_h_cos = vec_cos(clean_next["h_final"], after_commit_next["h_final"])
        commit_next_h_diff = float(np.max(np.abs(clean_next["h_final"] - after_commit_next["h_final"])))
        commit_next_l_cos = vec_cos(clean_next["logits"], after_commit_next["logits"])
        commit_next_top1_exact = int(np.argmax(clean_next["logits"][0])) == int(np.argmax(after_commit_next["logits"][0]))

        # ---- Test 3: Official DSpark 1-pass Best-First Adaptive Tree (B=8 & B=16) E2E ----
        with OfficialDSparkDrafter(args.dspark_dir, runner.dspark_fast, resident_int8=args.resident_int8) as drafter:
            runner.fast.reset_cache()
            n_pre = len(prompt_ids)
            pre_d, _, _ = prefill_prompt_chunked(
                runner=runner,
                drafter=drafter,
                prompt_ids=prompt_ids,
                layers=verify_layers,
                aux_layer_ids=aux_ids,
            )
            anchor_tok = int(np.argmax(pre_d["logits"][0]))

            tree_b8 = drafter.draft_adaptive_tree(anchor_tok, pos0=n_pre, global_reader=runner._global_reader, tree_budget=8)
            tree_b16 = drafter.draft_adaptive_tree(anchor_tok, pos0=n_pre, global_reader=runner._global_reader, tree_budget=16)
            ver_b8 = runner.forward_step([], verify_layers, aux_layer_ids=aux_ids, tree_plan=tree_b8["plan"])
            win_nodes, bonus_tok = verify_tree_greedy(tree_b8["token_ids"], tree_b8["parent_idx"], ver_b8["logits"])
            runner.fast.commit_tree_path(win_nodes, new_anchor_token_id=tree_b8["token_ids"][win_nodes[-1]])
            view_b8, _ = runner.fast.get_dspark_export()
            win_aux = np.stack([runner.fast.copy_aux_hidden_host(k) for k in range(len(win_nodes))], axis=0)
            drafter.inject_target_aux_hidden(win_aux, pos_start=n_pre)

        # NEON_KIMI_NEXT_DECISION.md Section 3B 契約:
        #   - Test 1A (M=0): 状態伝播自体の厳密一致 (cos >= 0.999999, max <= 1e-5)
        #   - Test 1B (M=256): フル Hybrid MoE で cos >= 0.99999 かつ全 8 ノード top1 100% 一致
        test1b_pass = (min_node_h_cos >= 0.99999) and (min_node_l_cos >= 0.99999) and all_top1_exact
        test2_pass = (
            (gen_commit > gen_tree > gen_pre)
            and int(view_commit.ctx_len) == (len(prompt_ids) + len(pre_commit_winner))
            and aux_compact_cos >= 0.999999
            and aux_compact_max <= 1e-5
            and commit_next_h_cos >= 0.99999
            and commit_next_l_cos >= 0.99999
            and commit_next_top1_exact
        )
        test3_pass = (
            len(tree_b8["token_ids"]) == 8
            and len(tree_b16["token_ids"]) == 16
            and int(view_b8.ctx_len) == (n_pre + len(win_nodes))
            and bool(np.all(np.isfinite(ver_b8["logits"])))
        )
        all_pass = bool(test1a_pass and test1b_pass and test2_pass and test3_pass)
        report = {
            "pass": all_pass,
            "verified_layers": verify_layers,
            "test1a_m0_exact_tree_state_parity": {
                "pass": test1a_pass,
                "min_h_cos": round(m0_min_cos, 8),
                "max_h_diff": round(m0_max_diff, 8),
            },
            "test1b_m256_all_8_nodes_ar_parity": {
                "pass": test1b_pass,
                "min_h_cos": round(min_node_h_cos, 8),
                "max_h_diff": round(max_node_h_diff, 7),
                "min_logits_cos": round(min_node_l_cos, 8),
                "all_top1_exact": all_top1_exact,
                "nodes": node_checks,
            },
            "test2_noncontiguous_commit_and_next_step": {
                "pass": test2_pass,
                "winner_nodes": pre_commit_winner,
                "kv_generation_ids": {"pre": gen_pre, "tree": gen_tree, "commit": gen_commit},
                "aux_compact_cos": round(aux_compact_cos, 8),
                "aux_compact_max_diff": round(aux_compact_max, 7),
                "next_step_h_cos": round(commit_next_h_cos, 8),
                "next_step_h_max_diff": round(commit_next_h_diff, 7),
                "next_step_logits_cos": round(commit_next_l_cos, 8),
                "next_step_top1_exact": commit_next_top1_exact,
                "export_after_commit": view_commit.to_summary_dict(pages_commit),
            },
            "test3_official_dspark_adaptive_tree_e2e": {
                "pass": test3_pass,
                "b8_parent_idx": tree_b8["parent_idx"],
                "b8_max_depth": tree_b8["max_depth"],
                "b8_depth1_width": tree_b8["depth1_width"],
                "b8_draft_ms": tree_b8["draft_ms"],
                "b8_target_verify_ms": ver_b8["step_total_ms"],
                "b8_winner_nodes": win_nodes,
                "b8_bonus_tok": bonus_tok,
                "b16_parent_idx": tree_b16["parent_idx"],
                "b16_max_depth": tree_b16["max_depth"],
                "b16_depth1_width": tree_b16["depth1_width"],
                "b16_draft_ms": tree_b16["draft_ms"],
            },
            "moe_lru_summary": runner.moe.get_lru_summary(),
        }
        print("[TREE-VERIFY RESULT] " + json.dumps(report, indent=2), flush=True)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not all_pass:
            raise RuntimeError("Adaptive Tree verification FAILED!")
        return report


def _parse_int_set(raw: str, base_ids: set[int]) -> set[int]:
    out = set(base_ids)
    if raw and raw.strip():
        for part in raw.split(","):
            part = part.strip()
            if part:
                out.add(int(part))
    return out


def _find_first_eog_boundary(token_ids: list[int], eog_ids: set[int]) -> tuple[int | None, int | None]:
    """生成トークン列から最初の EOG 境界 `(index, token_id)` を返す（未到達なら `(None, None)`）。"""
    for idx, tid in enumerate(token_ids):
        if int(tid) in eog_ids:
            return idx, int(tid)
    return None, None


def _summarize_round_moe_telemetry(layer_timings: list[dict[str, Any]]) -> dict[str, Any]:
    """1 検証ラウンドの MoE I/O・GPU 計算・先読みヒット統計を集約する。"""
    sq2_ms: list[float] = []
    fine_ms: list[float] = []
    gpu_ms: list[float] = []
    tot_hits = 0
    tot_uexp = 0
    for rec in layer_timings:
        if int(rec.get("layer", 0)) < 1:
            continue
        m = rec.get("moe", {})
        sq2_ms.append(float(m.get("sq2_pread_ms", 0.0)))
        fine_ms.append(float(m.get("fine_pread_ms", 0.0)))
        gpu_ms.append(float(m.get("gpu4_compute_and_h2d_ms", 0.0)))
        tot_hits += int(m.get("sq2_prefetch_hits", 0))
        tot_uexp += int(m.get("unique_experts", 0))
    return {
        "mean_sq2_pread_ms": round(float(np.mean(sq2_ms)) if sq2_ms else 0.0, 2),
        "mean_fine_pread_ms": round(float(np.mean(fine_ms)) if fine_ms else 0.0, 2),
        "mean_gpu_moe_ms": round(float(np.mean(gpu_ms)) if gpu_ms else 0.0, 2),
        "total_sq2_prefetch_hits": tot_hits,
        "total_unique_experts": tot_uexp,
        "mean_sq2_prefetch_hit_rate": round((tot_hits / tot_uexp) if tot_uexp > 0 else 0.0, 4),
    }


def _run_content_review(
    mode: str,
    review_cmd: str,
    prompt: str,
    round_idx: int,
    decoded_answer: str,
    eog_reached: bool,
    n_answer_tokens: int,
    min_review_tokens: int,
) -> tuple[bool, str, float, float]:
    """AGENTS.md (2026-11-16) 準拠のオプトイン内容レビュー停止フック。

    戻り値: `(accepted, reviewer_basis, auto_review_seconds, human_review_seconds)`
    - 数値収束 (`tau` 等) や文字列一致とは独立した内容妥当性の停止根拠を記録する。
    - `interactive` モードの人間レビュー時間は `human_review_seconds` として分離計上し、
      自動スループット主張から厳密除外する。
    """
    if mode == "none" or n_answer_tokens < max(1, int(min_review_tokens)):
        return False, "not_invoked", 0.0, 0.0

    if mode == "interactive":
        t_h0 = time.monotonic()
        print(
            f"[CONTENT-REVIEW ROUND {round_idx:02d}] Accept this answer as adequate and complete? "
            f"(enter 'y <basis>' to accept & stop, or press Enter to continue): ",
            end="",
            flush=True,
        )
        try:
            line = input().strip()
        except EOFError:
            line = ""
        h_sec = time.monotonic() - t_h0
        if line.lower().startswith("y"):
            basis = line[1:].strip() or "human_reviewer_accepted_adequate_complete"
            return True, basis, 0.0, h_sec
        return False, (line or "human_reviewer_continue"), 0.0, h_sec

    if mode == "command":
        if not review_cmd.strip():
            return False, "command_review_skipped_empty_cmd", 0.0, 0.0
        payload = json.dumps({
            "prompt": prompt,
            "round": round_idx,
            "decoded_answer": decoded_answer,
            "eog_reached": eog_reached,
            "n_answer_tokens": n_answer_tokens,
        }, ensure_ascii=False)
        t_a0 = time.monotonic()
        proc = subprocess.run(
            shlex.split(review_cmd),
            input=payload,
            text=True,
            capture_output=True,
            check=False,
        )
        a_sec = time.monotonic() - t_a0
        if proc.returncode != 0:
            return False, f"command_review_error_rc_{proc.returncode}", a_sec, 0.0
        try:
            res = json.loads(proc.stdout.strip() or "{}")
            accepted = bool(res.get("accept", False))
            basis = str(res.get("basis", "external_content_reviewer"))
            return accepted, basis, a_sec, 0.0
        except json.JSONDecodeError:
            return False, "command_review_invalid_json", a_sec, 0.0

    return False, f"unknown_review_mode_{mode}", 0.0, 0.0


def run_speculative_generate(args: argparse.Namespace) -> dict[str, Any]:
    """全 93 層変換完了後の本番 Kimi-K3.1 V7 + 公式 DSpark (`block_size=7`) 投機生成ループ。

    AGENTS.md (2026-11-16) 契約:
      - 全完了ラウンドの完全デコード回答（未変化ラウンド含む）を順番通り省略せず表示・保存する。
      - 生トークン ID・EOG 境界・post-EOG 診断トークン（回答本文から分離）を厳密記録する。
      - 数値収束診断と内容レビュー停止根拠 (`stop_reason` / `reviewer_basis`) を分離記録する。
      - デコード・表示・レビュー費用を壁時間へ含め、人間レビュー時間のみ自動スループットから分離報告する。
    """
    tok = PureTiktokenBPE(args.tok_model)
    eog_ids = _parse_int_set(args.extra_eog_ids, set(kDefaultEogTokenIds))
    prompt_ids = tok.encode(args.prompt, add_bos=True)
    t_all0 = time.monotonic()

    with KimiV7FastRunner(**build_fast_runner_kwargs(args)) as runner:
        avail = runner.list_available_layers()
        if len(avail) != kNumLayersTotal:
            raise RuntimeError(f"--speculative-generate requires all {kNumLayersTotal} layers, found {len(avail)}")
        with OfficialDSparkDrafter(args.dspark_dir, runner.dspark_fast, resident_int8=args.resident_int8) as drafter:
            _maybe_activate_moe_lru(runner, args)
            t_pre0 = time.monotonic()
            n_ctx = len(prompt_ids)
            pre, _, _ = prefill_prompt_chunked(
                runner=runner,
                drafter=drafter,
                prompt_ids=prompt_ids,
                layers=avail,
                aux_layer_ids=kOfficialDsparkAuxLayerIds,
                verify_generation_guard=True,
            )
            rng = np.random.default_rng(int(args.seed))
            if args.temperature > 0.0:
                _, p_init = log_softmax_1d(pre["logits"][0] / max(float(args.temperature), 1e-6))
                anchor_tok = int(rng.choice(len(p_init), p=p_init))
            else:
                anchor_tok = int(np.argmax(pre["logits"][0]))
            prefill_seconds = time.monotonic() - t_pre0

            gen_ids: list[int] = []
            rounds: list[dict[str, Any]] = []
            total_accepted_draft = 0
            total_strict_accepts = 0
            total_crossword_relaxed_accepts = 0
            total_verify_rounds = 0
            total_decode_display_s = 0.0
            total_auto_review_s = 0.0
            total_human_review_s = 0.0
            stop_reason = "max_new_tokens_incomplete"
            final_reviewer_basis = "none (token budget exhausted before EOG)"
            prev_lru_summary = runner.moe.get_lru_summary()
            cw_margin = float(getattr(args, "crossword_margin", 0.0))
            cw_min_ratio = float(getattr(args, "crossword_min_prob_ratio", 0.0))
            cw_protect_digits = not bool(getattr(args, "crossword_no_protect_digits", False))
            crossword_active = (cw_margin > 0.0) or (cw_min_ratio > 0.0)
            nozo_active = (
                int(getattr(args, "nozo_active_experts", kDefaultNozoActiveExperts)) != kDefaultNozoActiveExperts
                or float(getattr(args, "nozo_cache_bias", 0.0)) > 0.0
                or int(getattr(args, "nozo_max_cold_experts", -1)) >= 0
                or bool(str(getattr(args, "nozo_layer_m_schedule", "") or "").strip())
            )
            if crossword_active:
                verification_mode = "kimi_nozo_crossword_relaxed"
            elif nozo_active:
                verification_mode = "kimi_nozo_pruned_greedy" if args.temperature <= 0.0 else "kimi_nozo_pruned_stochastic"
            elif args.temperature > 0.0:
                verification_mode = "specinfer_stochastic_lossless"
            else:
                verification_mode = "strict_greedy_exact"

            while len(gen_ids) < args.max_new_tokens:
                t_r0 = time.monotonic()
                total_verify_rounds += 1
                verify_stats: dict[str, int] = {"strict_accepts": 0, "crossword_relaxed_accepts": 0}
                if args.adaptive_tree:
                    tree_res = drafter.draft_adaptive_tree(
                        anchor_tok,
                        pos0=n_ctx,
                        global_reader=runner._global_reader,
                        tree_budget=args.tree_budget,
                        temperature=args.temperature,
                    )
                    ver = runner.forward_step(
                        [],
                        avail,
                        aux_layer_ids=kOfficialDsparkAuxLayerIds,
                        tree_plan=tree_res["plan"],
                    )
                    if args.temperature > 0.0:
                        winner_nodes, bonus_tok = verify_tree_specinfer_stochastic(
                            tree_res["token_ids"],
                            tree_res["parent_idx"],
                            tree_res["node_draft_probs"],
                            ver["logits"],
                            temperature=args.temperature,
                            rng=rng,
                        )
                        verify_stats["strict_accepts"] = len(winner_nodes) - 1
                    else:
                        winner_nodes, bonus_tok = verify_tree_greedy(
                            tree_res["token_ids"],
                            tree_res["parent_idx"],
                            ver["logits"],
                            crossword_margin=cw_margin,
                            crossword_min_prob_ratio=cw_min_ratio,
                            tok=tok,
                            eog_ids=eog_ids,
                            protect_digits=cw_protect_digits,
                            stats_out=verify_stats,
                        )
                    committed = [tree_res["token_ids"][w] for w in winner_nodes]
                    n_commit = len(committed)
                    n_acc = n_commit - 1
                    n_drafted = len(tree_res["token_ids"]) - 1
                    draft_ms = tree_res["draft_ms"]
                    runner.fast.commit_tree_path(winner_nodes, new_anchor_token_id=committed[-1])
                    acc_aux = np.stack([runner.fast.copy_aux_hidden_host(j) for j in range(n_commit)], axis=0)
                    drafter.inject_target_aux_hidden(acc_aux, pos_start=n_ctx)
                else:
                    draft_res = drafter.draft_block(
                        anchor_tok, pos0=n_ctx, global_reader=runner._global_reader, p_min=args.p_min
                    )
                    draft_toks = draft_res["draft_tokens"]
                    verify_blk = [anchor_tok] + draft_toks
                    ver = runner.forward_step(
                        verify_blk,
                        avail,
                        save_snapshot=True,
                        compute_logits_all_tokens=True,
                        aux_layer_ids=kOfficialDsparkAuxLayerIds,
                    )
                    chain_parents = [-1] + list(range(len(draft_toks)))
                    winner_nodes, bonus_tok = verify_tree_greedy(
                        verify_blk,
                        chain_parents,
                        ver["logits"],
                        crossword_margin=cw_margin,
                        crossword_min_prob_ratio=cw_min_ratio,
                        tok=tok,
                        eog_ids=eog_ids,
                        protect_digits=cw_protect_digits,
                        stats_out=verify_stats,
                    )
                    n_acc = len(winner_nodes) - 1
                    n_commit = 1 + n_acc
                    committed = verify_blk[:n_commit]
                    n_drafted = len(draft_toks)
                    draft_ms = draft_res["draft_ms"]
                    acc_aux = np.stack([runner.fast.copy_aux_hidden_host(j) for j in range(n_commit)], axis=0)
                    runner.fast.rollback(n_ctx + n_commit, new_anchor_token_id=committed[-1])
                    drafter.inject_target_aux_hidden(acc_aux, pos_start=n_ctx)

                n_ctx += n_commit
                gen_ids.extend(committed)
                total_accepted_draft += n_acc
                total_strict_accepts += int(verify_stats["strict_accepts"])
                total_crossword_relaxed_accepts += int(verify_stats["crossword_relaxed_accepts"])
                anchor_tok = bonus_tok

                t_dd0 = time.monotonic()
                eog_pos, eog_tid = _find_first_eog_boundary(gen_ids, eog_ids)
                ans_ids = gen_ids[:eog_pos] if eog_pos is not None else gen_ids
                post_eog = gen_ids[eog_pos + 1 :] if eog_pos is not None else []
                decoded = tok.decode(ans_ids)
                post_eog_text = tok.decode(post_eog) if post_eog else ""
                moe_telem = _summarize_round_moe_telemetry(ver["layer_timings"])
                cur_lru_summary = runner.moe.get_lru_summary()
                round_lru_rate = compute_round_moe_lru_delta(prev_lru_summary, cur_lru_summary)
                prev_lru_summary = cur_lru_summary
                lru_log_suffix = (
                    f" | lru_sq2={round_lru_rate['sq2_hit_pct']:.1f}%(cum={round_lru_rate['cum_sq2_hit_pct']:.1f}%) "
                    f"lru_fine={round_lru_rate['fine_hit_pct']:.1f}%(cum={round_lru_rate['cum_fine_hit_pct']:.1f}%)"
                    if round_lru_rate["enabled"]
                    else ""
                )
                cw_log_suffix = (
                    f" | cw_acc={verify_stats['strict_accepts']}s+{verify_stats['crossword_relaxed_accepts']}r"
                    if crossword_active
                    else ""
                )
                lbl_pre_review = "COMPLETE(EOG)" if eog_pos is not None else "INCOMPLETE"
                elapsed_before_review = time.monotonic() - t_all0
                print(
                    f"[SPEC ROUND {total_verify_rounds:02d} | {lbl_pre_review} | +{n_commit} tok "
                    f"(tau={len(gen_ids) / total_verify_rounds:.2f}) | sq2={moe_telem['mean_sq2_pread_ms']:.1f}ms "
                    f"fine={moe_telem['mean_fine_pread_ms']:.1f}ms hits={moe_telem['total_sq2_prefetch_hits']}/{moe_telem['total_unique_experts']}"
                    f"{lru_log_suffix}{cw_log_suffix} | t={elapsed_before_review:.2f}s]\n{decoded}",
                    flush=True,
                )
                if post_eog:
                    print(
                        f"  [DIAGNOSTIC POST-EOG ONLY (not part of user answer)] ids={post_eog} text={post_eog_text!r}",
                        flush=True,
                    )
                dd_sec = time.monotonic() - t_dd0
                total_decode_display_s += dd_sec

                review_accepted = False
                reviewer_basis = "eog_boundary_reached" if eog_pos is not None else "not_invoked"
                auto_rev_s = 0.0
                human_rev_s = 0.0
                if eog_pos is None and args.content_review_mode != "none":
                    review_accepted, reviewer_basis, auto_rev_s, human_rev_s = _run_content_review(
                        mode=args.content_review_mode,
                        review_cmd=args.content_review_cmd,
                        prompt=args.prompt,
                        round_idx=total_verify_rounds,
                        decoded_answer=decoded,
                        eog_reached=False,
                        n_answer_tokens=len(ans_ids),
                        min_review_tokens=args.min_review_tokens,
                    )
                    total_auto_review_s += auto_rev_s
                    total_human_review_s += human_rev_s

                status_label = (
                    "COMPLETE(EOG)"
                    if eog_pos is not None
                    else ("COMPLETE(CONTENT_REVIEW)" if review_accepted else "INCOMPLETE")
                )
                rec = {
                    "round": total_verify_rounds,
                    "elapsed_seconds": round(time.monotonic() - t_all0, 3),
                    "round_seconds": round(time.monotonic() - t_r0, 3),
                    "decode_and_display_seconds": round(dd_sec, 4),
                    "auto_review_seconds": round(auto_rev_s, 4),
                    "human_review_seconds": round(human_rev_s, 4),
                    "draft_ms": draft_ms,
                    "verify_ms": ver["step_total_ms"],
                    "moe_telemetry": moe_telem,
                    "moe_lru_hit_rate": round_lru_rate,
                    "n_drafted": n_drafted,
                    "n_accepted_draft": n_acc,
                    "strict_accepts": int(verify_stats["strict_accepts"]),
                    "crossword_relaxed_accepts": int(verify_stats["crossword_relaxed_accepts"]),
                    "tokens_committed_this_round": n_commit,
                    "raw_generated_ids": list(gen_ids),
                    "eog_boundary_index": eog_pos,
                    "eog_token_id": eog_tid,
                    "post_eog_diagnostic_ids": list(post_eog),
                    "post_eog_diagnostic_text": post_eog_text,
                    "complete": (eog_pos is not None) or review_accepted,
                    "status_label": status_label,
                    "content_review_accepted": review_accepted,
                    "reviewer_basis": reviewer_basis,
                    "decoded_answer": decoded,
                }
                rounds.append(rec)
                if eog_pos is not None:
                    stop_reason = "eog_token"
                    final_reviewer_basis = f"eog_token_id={eog_tid} at index {eog_pos}"
                    break
                if review_accepted:
                    stop_reason = "content_review_accepted"
                    final_reviewer_basis = reviewer_basis
                    break

            wall_total_s = max(time.monotonic() - t_all0, 1e-6)
            auto_wall_s = max(wall_total_s - total_human_review_s, 1e-6)
            final_eog_pos, final_eog_tid = _find_first_eog_boundary(gen_ids, eog_ids)
            final_ans_ids = gen_ids[:final_eog_pos] if final_eog_pos is not None else gen_ids
            final_post_eog = gen_ids[final_eog_pos + 1 :] if final_eog_pos is not None else []
            out = {
                "prompt": args.prompt,
                "config": {
                    "m_active": args.m_active,
                    "p_min": args.p_min,
                    "adaptive_tree": bool(args.adaptive_tree),
                    "tree_budget": int(args.tree_budget) if args.adaptive_tree else (1 + kDsparkBlockSize),
                    "temperature": float(args.temperature),
                    "seed": int(args.seed),
                    "resident_int8": bool(args.resident_int8),
                    "overlap_shared_moe": bool(args.overlap_shared_moe),
                    "preattn_prefetch": bool(args.preattn_prefetch),
                    "moe_evict_pagecache": bool(args.moe_evict_pagecache),
                    "moe_gpu_indices": runner.moe_gpu_indices,
                    "moe_gpu_weights": list(getattr(runner.moe, "weights", [1] * len(runner.moe_gpu_indices))),
                    "spine_gpu_indices": _parse_moe_gpu_indices(args.spine_gpu_indices),
                    "resident_spine": bool(args.resident_spine),
                    "spine_min_free_mib": int(args.spine_min_free_mib),
                    "moe_min_free_mib": int(args.moe_min_free_mib),
                    "moe_lru_sq2_slots": int(args.moe_lru_sq2_slots),
                    "moe_lru_fine_neurons": int(args.moe_lru_fine_neurons),
                    "moe_batch_staging_slots": resolve_moe_batch_staging_slots(
                        args.moe_batch_staging_slots, runner.moe_gpu_indices
                    ),
                    "nozo_active_experts": int(getattr(args, "nozo_active_experts", kDefaultNozoActiveExperts)),
                    "nozo_cache_bias": float(getattr(args, "nozo_cache_bias", 0.0)),
                    "nozo_max_cold_experts": int(getattr(args, "nozo_max_cold_experts", -1)),
                    "nozo_layer_m_schedule": str(getattr(args, "nozo_layer_m_schedule", "") or ""),
                    "crossword_margin": cw_margin,
                    "crossword_min_prob_ratio": cw_min_ratio,
                    "crossword_protect_digits": cw_protect_digits,
                    "verification_mode": verification_mode,
                    "eog_token_ids": sorted(eog_ids),
                    "content_review_mode": args.content_review_mode,
                },
                "verification_mode": verification_mode,
                "moe_lru_summary": runner.moe.get_lru_summary(),
                "stop_reason": stop_reason,
                "reviewer_basis": final_reviewer_basis,
                "final_complete": stop_reason in ("eog_token", "content_review_accepted"),
                "final_decoded_answer": tok.decode(final_ans_ids),
                "final_eog_boundary_index": final_eog_pos,
                "final_eog_token_id": final_eog_tid,
                "final_post_eog_diagnostic_ids": list(final_post_eog),
                "numerical_diagnostics": {
                    "verification_mode": verification_mode,
                    "total_verify_rounds": total_verify_rounds,
                    "total_accepted_draft_tokens": total_accepted_draft,
                    "total_strict_accepts": total_strict_accepts,
                    "total_crossword_relaxed_accepts": total_crossword_relaxed_accepts,
                    "mean_tokens_per_verify_tau": round(len(gen_ids) / max(total_verify_rounds, 1), 3),
                    "total_generated_tokens_including_eog": len(gen_ids),
                    "total_answer_tokens_before_eog": len(final_ans_ids),
                },
                "timing_summary": {
                    "prefill_seconds": round(prefill_seconds, 3),
                    "decode_and_display_seconds_total": round(total_decode_display_s, 4),
                    "auto_review_seconds_total": round(total_auto_review_s, 4),
                    "human_review_seconds_total": round(total_human_review_s, 4),
                    "automatic_wall_seconds": round(auto_wall_s, 3),
                    "wall_seconds_total": round(wall_total_s, 3),
                    "automatic_end_to_end_tok_per_s": round(len(gen_ids) / auto_wall_s, 3),
                    "wall_tok_per_s_including_human_review": round(len(gen_ids) / wall_total_s, 3),
                },
                "rounds": rounds,
            }
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
            return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Kimi-K3.1-Pro V7 + Official DSpark (block_size=7) Bridge")
    ap.add_argument("--store-root", type=Path, default=kDefaultStoreRoot)
    ap.add_argument("--tok-model", type=Path, default=kDefaultTokModel)
    ap.add_argument("--fast-lib", type=Path, default=kDefaultFastEngineLibPath)
    ap.add_argument("--moe-lib", type=Path, default=kDefaultMoeLibPath)
    ap.add_argument("--dspark-dir", type=Path, default=kDefaultDsparkDir)
    ap.add_argument("--prompt", default="The capital of Japan is Tokyo, and the largest planet is")
    ap.add_argument("--m-active", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--spine-gpu-idx", type=int, default=0, help="Logical CUDA device index for Spine/KV (e.g. 0=GPU 9 PCIe Gen4)")
    ap.add_argument("--spine-gpu-indices", type=str, default="", help="Opt-in comma-separated logical GPU indices for multi-GPU Spine (e.g. '0,1,2,3,4,5,6,7')")
    ap.add_argument("--resident-spine", action="store_true", help="Opt-in: pin 93L Spine linear weights into HBM2 across spine GPUs")
    ap.add_argument("--spine-min-free-mib", type=int, default=0, help="Optional Spine GPU free VRAM safety floor in MiB (0 = default guard)")
    ap.add_argument("--moe-gpu-idx", type=int, default=0, help="Logical CUDA device index for single MoE Runtime")
    ap.add_argument("--moe-gpu-indices", type=str, default="", help="Opt-in comma-separated logical GPU indices for Multi-GPU Sharded MoE (e.g. '1,2,3')")
    ap.add_argument("--moe-gpu-weights", type=str, default="", help="Optional heterogeneous MoE shard weights matching --moe-gpu-indices (e.g. '1,1,1,1,1,1,1,1,2,2' or 'auto' by SQ2 VRAM cap)")
    ap.add_argument("--moe-min-free-mib", type=int, default=0, help="Optional MoE GPU free VRAM safety floor in MiB (0 = default guard, e.g. 384 on dedicated 8xV100)")
    ap.add_argument("--moe-lru-sq2-slots", type=int, default=0, help="Opt-in per-GPU SQ2 VRAM LRU slots (0=off, -1=auto-fill remaining free VRAM)")
    ap.add_argument("--moe-lru-fine-neurons", type=int, default=0, help="Opt-in per-GPU Fine VRAM LRU neurons (0=off, -1=auto-fill remaining free VRAM)")
    ap.add_argument("--moe-batch-staging-slots", type=int, default=0, help="Per-GPU host pinned batch staging slots (0=auto: 32 for >=6 GPUs else 128)")
    ap.add_argument("--nozo-active-experts", type=int, default=kDefaultNozoActiveExperts, help="Opt-in Kimi-Nozo active Top-K experts per token (1..16, default 16=strict)")
    ap.add_argument("--nozo-cache-bias", type=float, default=0.0, help="Opt-in Kimi-Nozo cache-aware routing bonus in score std units (e.g. 0.15; 0.0=off)")
    ap.add_argument("--nozo-max-cold-experts", type=int, default=-1, help="Opt-in Kimi-Nozo max cold SSD experts per layer after prefill (-1=unlimited, 0=zero-overflow)")
    ap.add_argument("--nozo-layer-m-schedule", type=str, default="", help="Opt-in Kimi-Nozo depth-adaptive m_active schedule (e.g. '1-59:64,60-92:0' or 'all:0')")
    ap.add_argument("--crossword-margin", type=float, default=0.0, help="Opt-in Crossword relaxed logit margin in nats (e.g. 1.5 or 2.5; 0.0=strict greedy)")
    ap.add_argument("--crossword-min-prob-ratio", type=float, default=0.0, help="Opt-in Crossword min exp(logit_cand - logit_top1) ratio (e.g. 0.15; 0.0=off)")
    ap.add_argument("--crossword-no-protect-digits", action="store_true", help="Disable Crossword digit/math/unit token protection (NOT recommended; default protects digits)")
    ap.add_argument("--dspark-gpu-idx", type=int, default=None, help="Opt-in dedicated logical GPU for resident INT8 DSpark+lm_head (e.g. 2=V100 GPU 8)")
    ap.add_argument("--aux-spine-gpu-idx", type=int, default=None, help="Opt-in second PCIe Gen4 GPU for parallel KDA/DSA projections (e.g. GPU 4 alongside GPU 9)")
    ap.add_argument("--resident-int8", action="store_true", help="Opt-in: pin DSpark + lm_head as INT8-g128 in V100 GPU 8 HBM2")
    ap.add_argument("--overlap-shared-moe", action="store_true", help="Opt-in: overlap shared_experts on Spine GPU with routed MoE on MoE GPU")
    ap.add_argument("--spec-prefetch", action="store_true", help="Opt-in: issue non-blocking prev-step expert prefetch_hint before each MoE layer")
    ap.add_argument("--preattn-prefetch", action="store_true", help="Opt-in: run same-layer Pre-Attention Self-Router to async-prefetch SQ2 into pinned RAM during Attention")
    ap.add_argument("--moe-evict-pagecache", action="store_true", help="Opt-in: evict MoE packs after read to keep 67.7 GiB Spine pinned in RAM")
    ap.add_argument("--max-verify-layers", type=int, default=5)
    ap.add_argument("--p-min", type=float, default=0.0, help="Confidence head early-cutoff threshold (0.0 = always draft 7)")
    ap.add_argument("--adaptive-tree", action="store_true", help="Opt-in 1-pass Best-First Adaptive Markov Tree verify")
    ap.add_argument("--tree-budget", type=int, default=kAdaptiveTreeDefaultBudget, help="Adaptive Tree node budget (8 or 16)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0.0=strict greedy, >0.0=100%% lossless SpecInfer stochastic")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for stochastic sampling")
    ap.add_argument("--extra-eog-ids", type=str, default="", help="Optional comma-separated extra EOG token IDs (in addition to kEosTokenId)")
    ap.add_argument("--content-review-mode", choices=["none", "interactive", "command"], default="none", help="Opt-in content-review stopping hook (AGENTS.md 2026-11-16)")
    ap.add_argument("--content-review-cmd", type=str, default="", help="Command for --content-review-mode command (JSON stdin -> {accept, basis} stdout)")
    ap.add_argument("--min-review-tokens", type=int, default=8, help="Minimum answer tokens before invoking content-review hook")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--verify-dspark-unit", action="store_true")
    ap.add_argument("--verify-adaptive-tree", action="store_true")
    ap.add_argument("--speculative-generate", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("./kimi_v7_dspark_bridge_verify.json"))
    args = ap.parse_args()

    if args.verify_dspark_unit:
        run_dspark_unit_verify(args)
        return 0
    if args.verify_adaptive_tree:
        run_adaptive_tree_verify(args)
        return 0
    if args.speculative_generate:
        run_speculative_generate(args)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
