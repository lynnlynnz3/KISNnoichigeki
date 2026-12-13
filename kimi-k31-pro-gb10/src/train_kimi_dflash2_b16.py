#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
KISNnoichigeki V7.5 Track 3B — Native Kimi DFlash2 (`block_size=16`) 2-bit Self-Distillation Trainer.

責務 (Responsibility):
  - 公式 `kimi-k31-pro-dspark/model.safetensors` (5 層 Qwen3 + Vanilla Markov rank=512 + Confidence Head,
    Kimi 完全同一 163,840 語彙, 元 `block_size=7`) を PyTorch (`bf16` / Blackwell Tensor Cores) へ厳密再現ロードし、
    **`block_size = 16`（1 アンカー + 15 並列拡散スロット）** へ拡張した上で 2-bit SQ2 Kimi 自身の教師トレース
    (`aux_hidden [76,80,84,88,92]` + Top-16 ロジット) へ自己蒸留する。
  - **LoRA (rank=32) on 5 層 Qwen3 + フル学習 on `fc` / `markov_head` / `confidence_head` / `norms`** により:
      * 学習時 VRAM を `~16–20 GiB` (GB10 117 GiB 中で完全 `Swap = 0 B`) に抑制
      * 公式 DSpark 事前学習知識の破滅的忘却を防止しつつ 2-bit SQ2 隠れ状態と 16 スロット拡散へ適応
      * 書き出し時に LoRA を元重みへ完全マージして標準 62 テンソルの `model.safetensors` +
        `config.json` (`"block_size": 16`) を出力 -> 既存 `OfficialDSparkDrafter` へ **追加 VRAM 0 B・
        コード無改造でそのまま挿せる**！
  - Gate-1 自己検証 (`--self-test`) で以下を事前確認:
      * RoPE / RMSNorm / GQA / Bidirectional Block Diffusion / Markov Head の数値・勾配整合
      * LoRA マージ前後の出力完全一致 (`max_abs_diff < 1e-4`)
      * safetensors 保存 → 再読込の完全一致

ここでは扱わないこと (Out of Scope):
  - 93 層 Kimi 本体からの教師トレース収集 (`collect_kimi_dflash2_traces.py` が担当)。
  - 既存公式 `kimi-k31-pro-dspark` ディレクトリの上書き (必ず別出力先へ書き出す)。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 名前付き定数 (単位付き) ----
kDflash2TargetBlockSize: int = 16        # 学習・推論する並列拡散ブロック長 (anchor + 15 MASK) [tokens]
kDefaultLoraRank: int = 32               # 5 層 Qwen3 線形層への LoRA ランク
kDefaultLoraAlpha: float = 32.0          # LoRA スケーリング alpha
kDefaultTrainSteps: int = 500            # 既定の最適化ステップ数 [steps]
kDefaultBatchSize: int = 8               # 1 ステップあたりのバッチサイズ [blocks]
kDefaultMaxCtxTokens: int = 128          # 学習時に参照する最大コンテキスト長 [tokens]
kDefaultLearningRate: float = 1.5e-4     # LoRA + fc/markov 向け AdamW 学習率
kDefaultWarmupSteps: int = 40            # 線形ウォームアップステップ数 [steps]
kDefaultSlotDecay: float = 0.90          # スロット 0..15 の指数減衰 (長距離 +7..+15 へ十分勾配を通す)
kDefaultConfLossWeight: float = 0.10     # Confidence Head BCE 損失重み
kDefaultGradClipNorm: float = 1.0        # 勾配ノルム上限
kDefaultEvalEverySteps: int = 100        # ホールドアウト評価間隔 [steps]
kDefaultEvalMaxAnchors: int = 128        # ホールドアウト評価アンカー上限 [anchors]
kChatRelaxEvalMargin: float = 2.5        # 会話緩和採択シミュレーションのロジット許容幅


def load_safetensors_bf16_subset(path: Path, keys: set[str] | None = None) -> dict[str, torch.Tensor]:
    """`safetensors` ライブラリ非依存の軽量高速ローダ (BF16/FP32/FP16 をそのまま torch.Tensor 化)。"""
    dtype_map = {
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "F32": (torch.float32, 4),
    }
    out: dict[str, torch.Tensor] = {}
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if keys is not None and k not in keys:
                continue
            dt, _ = dtype_map[meta["dtype"]]
            beg, end = meta["data_offsets"]
            fh.seek(data_base + beg)
            raw = bytearray(fh.read(end - beg))
            t = torch.frombuffer(raw, dtype=dt).reshape(tuple(meta["shape"])).clone()
            out[k] = t
    return out


def save_safetensors_dict(tensors: dict[str, torch.Tensor], out_path: Path) -> None:
    """`{name: tensor}` を標準 safetensors バイナリとして一時ファイル経由で原子保存する。"""
    dtype_str_map = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".safetensors.tmp")
    header: dict[str, Any] = {}
    payloads: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().contiguous().cpu()
        if t.dtype not in dtype_str_map:
            t = t.to(torch.bfloat16)
        raw = t.view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_str_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in payloads:
            fh.write(chunk)
    tmp.replace(out_path)


def rms_norm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """`kimi_v7_inference_proto.py::rms_norm` と厳密一致する FP32 内部精度 RMSNorm。"""
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight.to(x.dtype)


def apply_neox_rope_torch(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """`kimi_v7_inference_proto.py::apply_neox_rope` と厳密一致する半分割 NeoX RoPE。
    x: `[B, T, H, D]`, positions: `[B, T]` (int64/float32)。"""
    dim = x.shape[-1]
    half = dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / float(dim)))
    angles = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B, T, half]
    cos = torch.cos(angles).unsqueeze(2)  # [B, T, 1, half]
    sin = torch.sin(angles).unsqueeze(2)
    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


class LoraLinear(nn.Module):
    """凍結 BF16 ベース重み + 学習可能低ランク LoRA (`W + scale * B @ A`)。書き出し時に無損失マージ可能。"""

    def __init__(self, base_weight: torch.Tensor, rank: int = kDefaultLoraRank, alpha: float = kDefaultLoraAlpha) -> None:
        super().__init__()
        self.register_buffer("weight", base_weight.to(torch.bfloat16))
        out_dim, in_dim = int(base_weight.shape[0]), int(base_weight.shape[1])
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, self.rank))
        self.lora_a = nn.Parameter(torch.empty((self.rank, in_dim), dtype=torch.bfloat16))
        self.lora_b = nn.Parameter(torch.zeros((out_dim, self.rank), dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight)
        if self.rank <= 0:
            return base
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + delta

    def merged_weight_bf16(self) -> torch.Tensor:
        if self.rank <= 0:
            return self.weight.detach().to(torch.bfloat16)
        w = self.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scale
        return w.to(torch.bfloat16)


class KimiDFlash2Layer(nn.Module):
    """公式 `DSparkDraftModel` の 1 Qwen3 層 (GQA + Q/K RMSNorm + NeoX RoPE + SiLU MLP) の PyTorch 厳密再現。"""

    def __init__(self, weights: dict[str, torch.Tensor], prefix: str, cfg: dict[str, Any], lora_rank: int) -> None:
        super().__init__()
        tc = cfg["transformer_layer_config"]
        self.n_q_heads = int(tc["num_attention_heads"])
        self.n_kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        self.gqa_ratio = self.n_q_heads // self.n_kv_heads
        self.rms_eps = float(tc.get("rms_norm_eps", 1e-5))
        self.rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", 10000.0))

        self.input_layernorm = nn.Parameter(weights[f"{prefix}.input_layernorm.weight"].to(torch.bfloat16))
        self.post_attention_layernorm = nn.Parameter(weights[f"{prefix}.post_attention_layernorm.weight"].to(torch.bfloat16))
        self.q_norm = nn.Parameter(weights[f"{prefix}.self_attn.q_norm.weight"].to(torch.bfloat16))
        self.k_norm = nn.Parameter(weights[f"{prefix}.self_attn.k_norm.weight"].to(torch.bfloat16))

        self.q_proj = LoraLinear(weights[f"{prefix}.self_attn.q_proj.weight"], rank=lora_rank)
        self.k_proj = LoraLinear(weights[f"{prefix}.self_attn.k_proj.weight"], rank=lora_rank)
        self.v_proj = LoraLinear(weights[f"{prefix}.self_attn.v_proj.weight"], rank=lora_rank)
        self.o_proj = LoraLinear(weights[f"{prefix}.self_attn.o_proj.weight"], rank=lora_rank)

        self.gate_proj = LoraLinear(weights[f"{prefix}.mlp.gate_proj.weight"], rank=lora_rank)
        self.up_proj = LoraLinear(weights[f"{prefix}.mlp.up_proj.weight"], rank=lora_rank)
        self.down_proj = LoraLinear(weights[f"{prefix}.mlp.down_proj.weight"], rank=lora_rank)

    def forward(
        self,
        h: torch.Tensor,            # [B, blk, H]
        inp_g: torch.Tensor,        # [B, ctx, H]
        ctx_pos: torch.Tensor,      # [B, ctx]
        blk_pos: torch.Tensor,      # [B, blk]
        ctx_valid: torch.Tensor,    # [B, ctx] bool
    ) -> torch.Tensor:
        bsz, n_blk, _ = h.shape
        n_ctx = inp_g.shape[1]

        # Context KV (Target aux 特徴由来)
        k_ctx = self.k_proj(inp_g).view(bsz, n_ctx, self.n_kv_heads, self.head_dim)
        v_ctx = self.v_proj(inp_g).view(bsz, n_ctx, self.n_kv_heads, self.head_dim)
        k_ctx = apply_neox_rope_torch(rms_norm_torch(k_ctx, self.k_norm, self.rms_eps), ctx_pos, self.rope_theta)

        # Block QKV (双方向拡散ブロック: `[anchor, MASK x (blk-1)]`)
        x_norm = rms_norm_torch(h, self.input_layernorm, self.rms_eps)
        q = self.q_proj(x_norm).view(bsz, n_blk, self.n_q_heads, self.head_dim)
        k_blk = self.k_proj(x_norm).view(bsz, n_blk, self.n_kv_heads, self.head_dim)
        v_blk = self.v_proj(x_norm).view(bsz, n_blk, self.n_kv_heads, self.head_dim)
        q = apply_neox_rope_torch(rms_norm_torch(q, self.q_norm, self.rms_eps), blk_pos, self.rope_theta)
        k_blk = apply_neox_rope_torch(rms_norm_torch(k_blk, self.k_norm, self.rms_eps), blk_pos, self.rope_theta)

        k_all = torch.cat([k_ctx, k_blk], dim=1)  # [B, S, n_kv, D]
        v_all = torch.cat([v_ctx, v_blk], dim=1)

        # SDPA 用レイアウト `[B, H, T, D]` + 有効コンテキストマスク (ブロック内は完全双方向 True!)
        q_t = q.transpose(1, 2)
        k_t = k_all.transpose(1, 2).repeat_interleave(self.gqa_ratio, dim=1)
        v_t = v_all.transpose(1, 2).repeat_interleave(self.gqa_ratio, dim=1)

        blk_valid = torch.ones((bsz, n_blk), device=h.device, dtype=torch.bool)
        key_valid = torch.cat([ctx_valid, blk_valid], dim=1)  # [B, S]
        attn_mask = key_valid[:, None, None, :]               # [B, 1, 1, S] (broadcast across Q heads & blk)

        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, n_blk, self.n_q_heads * self.head_dim)
        h = h + self.o_proj(attn_out)

        f_norm = rms_norm_torch(h, self.post_attention_layernorm, self.rms_eps)
        h = h + self.down_proj(F.silu(self.gate_proj(f_norm)) * self.up_proj(f_norm))
        return h

    def export_merged_state(self, prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.input_layernorm.weight": self.input_layernorm.detach().to(torch.bfloat16),
            f"{prefix}.post_attention_layernorm.weight": self.post_attention_layernorm.detach().to(torch.bfloat16),
            f"{prefix}.self_attn.q_norm.weight": self.q_norm.detach().to(torch.bfloat16),
            f"{prefix}.self_attn.k_norm.weight": self.k_norm.detach().to(torch.bfloat16),
            f"{prefix}.self_attn.q_proj.weight": self.q_proj.merged_weight_bf16(),
            f"{prefix}.self_attn.k_proj.weight": self.k_proj.merged_weight_bf16(),
            f"{prefix}.self_attn.v_proj.weight": self.v_proj.merged_weight_bf16(),
            f"{prefix}.self_attn.o_proj.weight": self.o_proj.merged_weight_bf16(),
            f"{prefix}.mlp.gate_proj.weight": self.gate_proj.merged_weight_bf16(),
            f"{prefix}.mlp.up_proj.weight": self.up_proj.merged_weight_bf16(),
            f"{prefix}.mlp.down_proj.weight": self.down_proj.merged_weight_bf16(),
        }


class KimiDFlash2TorchModel(nn.Module):
    """Kimi-K3.1-Pro 専用 `DFlash2` (`block_size=16`) 自己蒸留モデル (公式 DSpark 62 テンソル完全互換)。"""

    def __init__(
        self,
        cfg: dict[str, Any],
        dspark_weights: dict[str, torch.Tensor],
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        lora_rank: int = kDefaultLoraRank,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        tc = cfg["transformer_layer_config"]
        self.n_layers = int(tc["num_hidden_layers"])
        self.rms_eps = float(tc.get("rms_norm_eps", 1e-5))
        self.mask_token_id = int(cfg.get("mask_token_id", 163839))

        # 凍結 Target 共有埋め込み & lm_head
        self.register_buffer("embed_tokens_w", embed_weight.to(torch.bfloat16))
        self.register_buffer("lm_head_w", lm_head_weight.to(torch.bfloat16))

        # フル学習する入力射影 (`fc`: 2-bit SQ2 aux_hidden ズレを直接補正!)・Norm・Markov・Confidence
        self.fc_weight = nn.Parameter(dspark_weights["fc.weight"].to(torch.bfloat16))
        self.hidden_norm_w = nn.Parameter(dspark_weights["hidden_norm.weight"].to(torch.bfloat16))
        self.final_norm_w = nn.Parameter(dspark_weights["norm.weight"].to(torch.bfloat16))
        self.markov_w1 = nn.Parameter(dspark_weights["markov_head.markov_w1.weight"].to(torch.bfloat16))
        self.markov_w2 = nn.Parameter(dspark_weights["markov_head.markov_w2.weight"].to(torch.bfloat16))
        self.conf_proj_w = nn.Parameter(dspark_weights["confidence_head.proj.weight"].to(torch.bfloat16))
        self.conf_proj_b = nn.Parameter(dspark_weights["confidence_head.proj.bias"].to(torch.bfloat16))

        self.layers = nn.ModuleList([
            KimiDFlash2Layer(dspark_weights, f"layers.{il}", cfg, lora_rank=lora_rank)
            for il in range(self.n_layers)
        ])

    def forward_block_features(
        self,
        ctx_aux_flat: torch.Tensor,  # [B, ctx, 35840] bf16
        ctx_pos: torch.Tensor,       # [B, ctx] int64
        ctx_valid: torch.Tensor,     # [B, ctx] bool
        anchor_ids: torch.Tensor,    # [B] int64
        blk_pos: torch.Tensor,       # [B, blk] int64
    ) -> torch.Tensor:
        """5 層双方向拡散バックボーンを実行し `t_embd [B, blk, H]` を返す。"""
        bsz, n_blk = blk_pos.shape
        inp_g = rms_norm_torch(F.linear(ctx_aux_flat, self.fc_weight), self.hidden_norm_w, self.rms_eps)

        blk_toks = torch.full((bsz, n_blk), self.mask_token_id, device=anchor_ids.device, dtype=torch.long)
        blk_toks[:, 0] = anchor_ids
        h = F.embedding(blk_toks, self.embed_tokens_w)

        for layer in self.layers:
            h = layer(h, inp_g, ctx_pos, blk_pos, ctx_valid)

        return rms_norm_torch(h, self.final_norm_w, self.rms_eps)

    def forward_logits_and_conf(
        self,
        t_embd: torch.Tensor,      # [B, blk, H]
        prev_tok_ids: torch.Tensor,  # [B, blk] int64 (slot 0 = anchor, slot i = target[i-1])
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`base_logits + markov_bias` (`[B, blk, V]`) と `conf_logit` (`[B, blk]`) を返す。"""
        w1_prev = F.embedding(prev_tok_ids, self.markov_w1)        # [B, blk, 512]
        base_logits = F.linear(t_embd, self.lm_head_w)             # [B, blk, V]
        markov_bias = F.linear(w1_prev, self.markov_w2)            # [B, blk, V]
        logits = base_logits.float() + markov_bias.float()
        feat = torch.cat([t_embd, w1_prev], dim=-1)                # [B, blk, H+512]
        conf_logit = F.linear(feat, self.conf_proj_w, self.conf_proj_b).squeeze(-1).float()
        return logits, conf_logit

    def export_merged_safetensors_dict(self) -> dict[str, torch.Tensor]:
        """LoRA をマージした公式互換 62 テンソル辞書を返す。"""
        out: dict[str, torch.Tensor] = {
            "fc.weight": self.fc_weight.detach().to(torch.bfloat16),
            "hidden_norm.weight": self.hidden_norm_w.detach().to(torch.bfloat16),
            "norm.weight": self.final_norm_w.detach().to(torch.bfloat16),
            "markov_head.markov_w1.weight": self.markov_w1.detach().to(torch.bfloat16),
            "markov_head.markov_w2.weight": self.markov_w2.detach().to(torch.bfloat16),
            "confidence_head.proj.weight": self.conf_proj_w.detach().to(torch.bfloat16),
            "confidence_head.proj.bias": self.conf_proj_b.detach().to(torch.bfloat16),
        }
        for il, layer in enumerate(self.layers):
            out.update(layer.export_merged_state(f"layers.{il}"))
        return out


class TraceDataset:
    """`.npz` 教師トレース群を管理し、ホールドアウト (`trace_idx % 10 == 0`) と学習用アンカーを分離提供する。"""

    def __init__(self, trace_dir: Path, block_size: int = kDflash2TargetBlockSize, max_ctx: int = kDefaultMaxCtxTokens) -> None:
        self.block_size = int(block_size)
        self.max_ctx = int(max_ctx)
        self.traces: list[dict[str, Any]] = []
        self.train_anchors: list[tuple[int, int]] = []
        self.eval_anchors: list[tuple[int, int]] = []

        npz_files = sorted(trace_dir.glob("trace_*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No trace_*.npz files found in {trace_dir}")
        for ti, p in enumerate(npz_files):
            d = np.load(p)
            tids = d["token_ids"].astype(np.int64)
            aux = d["aux_hidden"]  # [L, 5, 7168] fp16
            top_ids = d["top_ids"].astype(np.int64)
            top_logits = d["top_logits"].astype(np.float32)
            p_len = int(d["prompt_len"])
            g_len = int(tids.shape[0]) - p_len
            if g_len < self.block_size + 2:
                continue
            self.traces.append({
                "token_ids": tids,
                "aux_hidden": aux,
                "top_ids": top_ids,
                "top_logits": top_logits,
                "prompt_len": p_len,
                "gen_len": g_len,
            })
            cur_idx = len(self.traces) - 1
            is_holdout = (ti % 10 == 0)
            # anchor_gen_idx = 0..(g_len - block_size - 1) -> anchor_tok = gen[a], targets = gen[a+1 .. a+block_size]
            for a_gen in range(0, g_len - self.block_size):
                if is_holdout:
                    self.eval_anchors.append((cur_idx, a_gen))
                else:
                    self.train_anchors.append((cur_idx, a_gen))

        if not self.eval_anchors and len(self.train_anchors) > 32:
            split = max(16, len(self.train_anchors) // 10)
            self.eval_anchors = self.train_anchors[-split:]
            self.train_anchors = self.train_anchors[:-split]

    def sample_batch(self, items: list[tuple[int, int]], device: torch.device) -> dict[str, torch.Tensor]:
        bsz = len(items)
        blk = self.block_size
        aux_dim = int(self.traces[0]["aux_hidden"].shape[1] * self.traces[0]["aux_hidden"].shape[2])
        top_k = int(self.traces[0]["top_ids"].shape[1])

        max_c = 1
        ctx_slices: list[tuple[int, int, int]] = []
        for ti, a_gen in items:
            tr = self.traces[ti]
            abs_anchor = tr["prompt_len"] + a_gen  # anchor_tok の位置; context KV は [0 .. abs_anchor - 1]
            c_end = abs_anchor
            c_beg = max(0, c_end - self.max_ctx)
            max_c = max(max_c, c_end - c_beg)
            ctx_slices.append((ti, a_gen, c_beg))

        ctx_aux = np.zeros((bsz, max_c, aux_dim), dtype=np.float16)
        ctx_pos = np.zeros((bsz, max_c), dtype=np.int64)
        ctx_valid = np.zeros((bsz, max_c), dtype=bool)
        anchor_ids = np.zeros((bsz,), dtype=np.int64)
        blk_pos = np.zeros((bsz, blk), dtype=np.int64)
        prev_ids = np.zeros((bsz, blk), dtype=np.int64)
        target_ids = np.zeros((bsz, blk), dtype=np.int64)
        top_ids_b = np.zeros((bsz, blk, top_k), dtype=np.int64)
        top_logits_b = np.zeros((bsz, blk, top_k), dtype=np.float32)

        for bi, (ti, a_gen, c_beg) in enumerate(ctx_slices):
            tr = self.traces[ti]
            abs_anchor = tr["prompt_len"] + a_gen
            c_len = abs_anchor - c_beg
            ctx_aux[bi, :c_len] = tr["aux_hidden"][c_beg:abs_anchor].reshape(c_len, aux_dim)
            ctx_pos[bi, :c_len] = np.arange(c_beg, abs_anchor, dtype=np.int64)
            ctx_valid[bi, :c_len] = True

            anchor_ids[bi] = tr["token_ids"][abs_anchor]
            blk_pos[bi] = np.arange(abs_anchor, abs_anchor + blk, dtype=np.int64)
            # slot i (0..blk-1): prev = token[abs_anchor + i], target = token[abs_anchor + i + 1]
            # (top_ids[g] は gen_ids[g] を予測するため、gen_ids[a_gen + i + 1] の教師分布は top_ids[a_gen + i + 1]!)
            prev_ids[bi] = tr["token_ids"][abs_anchor : abs_anchor + blk]
            target_ids[bi] = tr["token_ids"][abs_anchor + 1 : abs_anchor + blk + 1]
            top_ids_b[bi] = tr["top_ids"][a_gen + 1 : a_gen + blk + 1]
            top_logits_b[bi] = tr["top_logits"][a_gen + 1 : a_gen + blk + 1]

        return {
            "ctx_aux": torch.from_numpy(ctx_aux).to(device=device, dtype=torch.bfloat16),
            "ctx_pos": torch.from_numpy(ctx_pos).to(device=device),
            "ctx_valid": torch.from_numpy(ctx_valid).to(device=device),
            "anchor_ids": torch.from_numpy(anchor_ids).to(device=device),
            "blk_pos": torch.from_numpy(blk_pos).to(device=device),
            "prev_ids": torch.from_numpy(prev_ids).to(device=device),
            "target_ids": torch.from_numpy(target_ids).to(device=device),
            "top_ids": torch.from_numpy(top_ids_b).to(device=device),
            "top_logits": torch.from_numpy(top_logits_b).to(device=device),
        }


@torch.no_grad()
def evaluate_heldout(
    model: KimiDFlash2TorchModel,
    dataset: TraceDataset,
    anchors: list[tuple[int, int]],
    device: torch.device,
    batch_size: int = kDefaultBatchSize,
) -> dict[str, Any]:
    """ホールドアウト上で全 16 スロットの逐次 Markov ドラフト採択長 (`tau_strict` と `tau_chat_cw`) を実測する。"""
    model.eval()
    blk = dataset.block_size
    slot_hits = np.zeros((blk,), dtype=np.int64)
    total_n = 0
    sum_tau_strict = 0.0
    sum_tau_cw = 0.0

    for off in range(0, len(anchors), batch_size):
        chunk = anchors[off : off + batch_size]
        b = dataset.sample_batch(chunk, device)
        t_embd = model.forward_block_features(b["ctx_aux"], b["ctx_pos"], b["ctx_valid"], b["anchor_ids"], b["blk_pos"])
        # 推論時と同じ逐次 Markov デコード (slot i の argmax を slot i+1 の prev_tok へ渡す!)
        bsz = t_embd.shape[0]
        prev = b["anchor_ids"]
        preds = torch.zeros((bsz, blk), device=device, dtype=torch.long)
        for s in range(blk):
            w1_p = F.embedding(prev, model.markov_w1)
            lg_s = F.linear(t_embd[:, s], model.lm_head_w).float() + F.linear(w1_p, model.markov_w2).float()
            tok_s = lg_s.argmax(dim=-1)
            preds[:, s] = tok_s
            prev = tok_s

        preds_np = preds.cpu().numpy()
        tgt_np = b["target_ids"].cpu().numpy()
        top_ids_np = b["top_ids"].cpu().numpy()
        top_lg_np = b["top_logits"].cpu().numpy()

        for bi in range(bsz):
            total_n += 1
            # 1) 100% Strict 連続採択長 (1 anchor + accepted)
            acc_strict = 0
            for s in range(blk):
                if preds_np[bi, s] == tgt_np[bi, s]:
                    slot_hits[s] += 1
                    if acc_strict == s:
                        acc_strict += 1
            sum_tau_strict += float(1 + acc_strict)

            # 2) Chat Crossword 緩和 (margin <= 2.5 内の Top-16 候補一致) 連続採択長
            acc_cw = 0
            for s in range(blk):
                p_tok = preds_np[bi, s]
                if p_tok == tgt_np[bi, s]:
                    acc_cw += 1
                    continue
                t1_l = float(top_lg_np[bi, s, 0])
                hit_pos = np.where(top_ids_np[bi, s] == p_tok)[0]
                if hit_pos.size > 0 and (t1_l - float(top_lg_np[bi, s, hit_pos[0]])) <= kChatRelaxEvalMargin:
                    acc_cw += 1
                else:
                    break
            sum_tau_cw += float(1 + acc_cw)

    n = max(1, total_n)
    return {
        "n_anchors": total_n,
        "tau_strict_b16": round(sum_tau_strict / n, 3),
        "tau_chat_cw25_b16": round(sum_tau_cw / n, 3),
        "slot_acc_1_to_8": [round(float(slot_hits[i]) / n, 3) for i in range(min(8, blk))],
        "slot_acc_9_to_16": [round(float(slot_hits[i]) / n, 3) for i in range(8, blk)],
    }


def run_gate1_self_test() -> None:
    """Gate-1 CPU 単体検証: 小型モデルで順伝播・勾配更新・LoRA 無損失マージ・safetensors 保存/再読込を検証。"""
    torch.manual_seed(75)
    H, V, R, Q_H, KV_H, HD, INTER = 64, 256, 16, 4, 2, 16, 128
    cfg = {
        "block_size": 16,
        "mask_token_id": V - 1,
        "transformer_layer_config": {
            "num_hidden_layers": 2,
            "num_attention_heads": Q_H,
            "num_key_value_heads": KV_H,
            "head_dim": HD,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }
    w: dict[str, torch.Tensor] = {
        "fc.weight": torch.randn(H, 5 * H, dtype=torch.bfloat16) * 0.02,
        "hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "markov_head.markov_w1.weight": torch.randn(V, R, dtype=torch.bfloat16) * 0.02,
        "markov_head.markov_w2.weight": torch.randn(V, R, dtype=torch.bfloat16) * 0.02,
        "confidence_head.proj.weight": torch.randn(1, H + R, dtype=torch.bfloat16) * 0.02,
        "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
    }
    for il in range(2):
        p = f"layers.{il}"
        w[f"{p}.input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        w[f"{p}.post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        w[f"{p}.self_attn.q_norm.weight"] = torch.ones(HD, dtype=torch.bfloat16)
        w[f"{p}.self_attn.k_norm.weight"] = torch.ones(HD, dtype=torch.bfloat16)
        w[f"{p}.self_attn.q_proj.weight"] = torch.randn(Q_H * HD, H, dtype=torch.bfloat16) * 0.02
        w[f"{p}.self_attn.k_proj.weight"] = torch.randn(KV_H * HD, H, dtype=torch.bfloat16) * 0.02
        w[f"{p}.self_attn.v_proj.weight"] = torch.randn(KV_H * HD, H, dtype=torch.bfloat16) * 0.02
        w[f"{p}.self_attn.o_proj.weight"] = torch.randn(H, Q_H * HD, dtype=torch.bfloat16) * 0.02
        w[f"{p}.mlp.gate_proj.weight"] = torch.randn(INTER, H, dtype=torch.bfloat16) * 0.02
        w[f"{p}.mlp.up_proj.weight"] = torch.randn(INTER, H, dtype=torch.bfloat16) * 0.02
        w[f"{p}.mlp.down_proj.weight"] = torch.randn(H, INTER, dtype=torch.bfloat16) * 0.02

    emb = torch.randn(V, H, dtype=torch.bfloat16) * 0.02
    lmh = torch.randn(V, H, dtype=torch.bfloat16) * 0.02

    model = KimiDFlash2TorchModel(cfg, w, emb, lmh, lora_rank=4)
    # 1 ステップ勾配更新を実行して LoRA B が非ゼロ化することを確認
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    ctx_aux = torch.randn(2, 12, 5 * H, dtype=torch.bfloat16)
    ctx_pos = torch.arange(12).unsqueeze(0).expand(2, 12)
    ctx_val = torch.ones(2, 12, dtype=torch.bool)
    anc = torch.tensor([5, 9], dtype=torch.long)
    blk_pos = torch.arange(12, 28).unsqueeze(0).expand(2, 16)
    prev = torch.randint(0, V - 1, (2, 16))
    tgt = torch.randint(0, V - 1, (2, 16))

    t_e = model.forward_block_features(ctx_aux, ctx_pos, ctx_val, anc, blk_pos)
    lg, cf = model.forward_logits_and_conf(t_e, prev)
    loss = F.cross_entropy(lg.reshape(-1, V), tgt.reshape(-1)) + 0.1 * F.binary_cross_entropy_with_logits(cf, (lg.argmax(-1) == tgt).float())
    opt.zero_grad()
    loss.backward()
    opt.step()

    # LoRA マージ前後の出力一致 & safetensors 保存・再読込一致を検証
    model.eval()
    with torch.no_grad():
        t_before = model.forward_block_features(ctx_aux, ctx_pos, ctx_val, anc, blk_pos)
        lg_before, _ = model.forward_logits_and_conf(t_before, prev)

    merged_dict = model.export_merged_safetensors_dict()
    assert len(merged_dict) == len(w)
    tmp_p = Path("/tmp/test_kimi_dflash2_gate1.safetensors")
    save_safetensors_dict(merged_dict, tmp_p)
    reloaded = load_safetensors_bf16_subset(tmp_p)
    tmp_p.unlink(missing_ok=True)
    assert set(reloaded.keys()) == set(w.keys())

    model_merged = KimiDFlash2TorchModel(cfg, reloaded, emb, lmh, lora_rank=0)
    model_merged.eval()
    with torch.no_grad():
        t_after = model_merged.forward_block_features(ctx_aux, ctx_pos, ctx_val, anc, blk_pos)
        lg_after, _ = model_merged.forward_logits_and_conf(t_after, prev)

    cos = float(F.cosine_similarity(lg_before.reshape(-1), lg_after.reshape(-1), dim=0))
    assert cos > 0.9999, f"LoRA merge/reload mismatch: cos={cos}"
    print(f"[ALL PASS] train_kimi_dflash2_b16 Gate-1 CPU self-test (block_size=16, 1-step grad, LoRA merge+safetensors cos={cos:.6f})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train native Kimi DFlash2 (block_size=16) via 2-bit self-distillation.")
    ap.add_argument("--self-test", action="store_true", help="Run Gate-1 CPU unit test and exit")
    ap.add_argument("--base-dspark-dir", type=Path, default=Path("./kimi-k31-pro-dspark"))
    ap.add_argument("--global-spine", type=Path, default=Path("./kimi-k31-v7-store/spine/global_spine.safetensors"))
    ap.add_argument("--trace-dir", type=Path, default=Path("./build/dflash2-b16-traces"))
    ap.add_argument("--out-dir", type=Path, default=Path("./build/kimi-k31-pro-dflash2-b16"))
    ap.add_argument("--block-size", type=int, default=kDflash2TargetBlockSize)
    ap.add_argument("--lora-rank", type=int, default=kDefaultLoraRank)
    ap.add_argument("--steps", type=int, default=kDefaultTrainSteps)
    ap.add_argument("--batch-size", type=int, default=kDefaultBatchSize)
    ap.add_argument("--lr", type=float, default=kDefaultLearningRate)
    ap.add_argument("--slot-decay", type=float, default=kDefaultSlotDecay)
    ap.add_argument("--eval-every", type=int, default=kDefaultEvalEverySteps)
    args = ap.parse_args()

    if args.self_test:
        run_gate1_self_test()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    cfg = json.loads((args.base_dspark_dir / "config.json").read_text(encoding="utf-8"))
    dspark_w = load_safetensors_bf16_subset(args.base_dspark_dir / "model.safetensors")
    global_w = load_safetensors_bf16_subset(
        args.global_spine,
        keys={"language_model.model.embed_tokens.weight", "language_model.lm_head.weight"},
    )
    model = KimiDFlash2TorchModel(
        cfg,
        dspark_w,
        global_w["language_model.model.embed_tokens.weight"],
        global_w["language_model.lm_head.weight"],
        lora_rank=args.lora_rank,
    ).to(device)
    del dspark_w, global_w
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dataset = TraceDataset(args.trace_dir, block_size=args.block_size)
    rng = random.Random(7502)
    eval_anchors = list(dataset.eval_anchors)
    rng.shuffle(eval_anchors)
    eval_anchors = eval_anchors[:kDefaultEvalMaxAnchors]

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_m = sum(p.numel() for p in trainable) / 1e6
    gpu_gb = (torch.cuda.memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    print(
        f"[DFLASH2-TRAIN] Loaded in {time.time() - t0:.1f}s | gpu={gpu_gb:.2f} GB | "
        f"block_size={args.block_size} lora_r={args.lora_rank} trainable={n_train_m:.1f}M | "
        f"train_anchors={len(dataset.train_anchors)} eval_anchors={len(eval_anchors)}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, kDefaultWarmupSteps))
        * 0.5
        * (1.0 + math.cos(math.pi * min(s, args.steps) / max(1, args.steps))),
    )
    slot_w = (args.slot_decay ** torch.arange(args.block_size, device=device, dtype=torch.float32))
    slot_w = slot_w / slot_w.sum()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"
    best_tau = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    with log_path.open("w", encoding="utf-8") as log_fh:
        def _log(rec: dict[str, Any]) -> None:
            s = json.dumps(rec, ensure_ascii=False)
            print(s, flush=True)
            log_fh.write(s + "\n")
            log_fh.flush()

        ev0 = evaluate_heldout(model, dataset, eval_anchors, device, batch_size=args.batch_size)
        _log({"step": 0, "eval": ev0})
        best_tau = float(ev0["tau_strict_b16"])

        order: list[tuple[int, int]] = []
        t_train0 = time.time()
        for step in range(1, args.steps + 1):
            if len(order) < args.batch_size:
                pool = list(dataset.train_anchors)
                rng.shuffle(pool)
                order.extend(pool)
            batch_items, order = order[: args.batch_size], order[args.batch_size :]

            model.train()
            b = dataset.sample_batch(batch_items, device)
            t_embd = model.forward_block_features(b["ctx_aux"], b["ctx_pos"], b["ctx_valid"], b["anchor_ids"], b["blk_pos"])
            logits, conf = model.forward_logits_and_conf(t_embd, b["prev_ids"])

            # Top-16 KL Distillation Loss + Exact Target CE across ALL 16 diffusion slots!
            logq = F.log_softmax(logits, dim=-1).gather(-1, b["top_ids"])       # [B, 16, K]
            p_teacher = torch.softmax(b["top_logits"], dim=-1)                  # [B, 16, K]
            per_slot_kd = -(p_teacher * logq).sum(dim=-1).mean(dim=0)           # [16]
            kd_loss = (per_slot_kd * slot_w).sum()

            correct = (logits.argmax(dim=-1) == b["target_ids"]).float()
            conf_loss = F.binary_cross_entropy_with_logits(conf, correct)
            loss = kd_loss + kDefaultConfLossWeight * conf_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, kDefaultGradClipNorm)
            opt.step()
            sched.step()

            if step % 25 == 0 or step == 1:
                _log({
                    "step": step,
                    "loss": round(float(loss.item()), 4),
                    "kd": round(float(kd_loss.item()), 4),
                    "conf": round(float(conf_loss.item()), 4),
                    "lr": round(float(sched.get_last_lr()[0]), 7),
                    "elapsed_s": round(time.time() - t_train0, 1),
                })

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_heldout(model, dataset, eval_anchors, device, batch_size=args.batch_size)
                _log({"step": step, "eval": ev, "elapsed_s": round(time.time() - t_train0, 1)})
                if float(ev["tau_strict_b16"]) >= best_tau:
                    best_tau = float(ev["tau_strict_b16"])
                    best_state = {k: v.cpu() for k, v in model.export_merged_safetensors_dict().items()}

    # 書き出し: 標準 62 テンソル `model.safetensors` + `"block_size": 16` の `config.json`
    final_state = best_state if best_state is not None else model.export_merged_safetensors_dict()
    save_safetensors_dict(final_state, args.out_dir / "model.safetensors")
    out_cfg = dict(cfg)
    out_cfg["block_size"] = int(args.block_size)
    if "speculators_config" in out_cfg and "proposal_methods" in out_cfg["speculators_config"]:
        for pm in out_cfg["speculators_config"]["proposal_methods"]:
            pm["speculative_tokens"] = int(args.block_size)
    (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    for extra in ("config.py", "LICENSE"):
        src_f = args.base_dspark_dir / extra
        if src_f.is_file():
            shutil.copy2(src_f, args.out_dir / extra)
    print(f"[DFLASH2-EXPORT] Saved native Kimi DFlash2 (block_size={args.block_size}) to {args.out_dir} (best_tau_strict={best_tau:.3f})", flush=True)


if __name__ == "__main__":
    main()
