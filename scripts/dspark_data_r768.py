"""R768: dspark_dump_r768.cpp が書いた材料を読み、DSpark の学習・評価の batch を作る。

材料の 1 本（seq-NNNNNN）：
  tok.i32      [N]               問い＋回答の token
  feat.bf16    [N-1 または N, 3, dim]  位置 p の本体の層 38・39・40 の入力（hc 平均）
  topk_id.i32 / topk_lp.f16 [R, K]   回答の位置の本体の上位 K 個（行 r は位置 n_prompt + r の token の分布）
anchor n（確定済みの最後の token の位置）について：
  文脈 = 位置 max(0, n-WINDOW) .. n-1 の feat、block = [tok[n], MASK ×4]（位置 n .. n+4）、
  slot i の正解 = tok[n+1+i]、教師の分布 = topk の行 n+1+i-n_prompt。
"""
import json
from pathlib import Path

import numpy as np
import torch

from dspark_torch_r768 import BLOCK, N_TARGET_TAPS, WINDOW

HOLDOUT_EVERY = 10          # doc 番号が 10 の倍数の問いは評価用（学習に使わない）


class DumpSet:
    def __init__(self, root, dim):
        self.root = Path(root)
        self.dim = dim
        self.docs = [json.loads(line) for line in (self.root / 'index.jsonl').read_text().splitlines() if line]
        self.seqs = {}
        for d in self.docs:
            base = self.root / f"seq-{d['doc']:06d}"
            tok = np.fromfile(f'{base}.tok.i32', np.int32)
            feat = np.memmap(f'{base}.feat.bf16', np.uint16, 'r').reshape(-1, N_TARGET_TAPS * dim)
            top_id = np.fromfile(f'{base}.topk_id.i32', np.int32)
            top_lp = np.fromfile(f'{base}.topk_lp.f16', np.float16)
            k = top_id.size // max(1, d['n_new'] + 1)
            self.seqs[d['doc']] = dict(tok=tok, feat=feat, top_id=top_id.reshape(-1, k), top_lp=top_lp.reshape(-1, k),
                                       n_prompt=d['n_prompt'])

    def anchors(self, holdout):
        out = []
        for doc, s in self.seqs.items():
            if (doc % HOLDOUT_EVERY == 0) != holdout:
                continue
            n_tok, rows, n_prompt = len(s['tok']), len(s['top_id']), s['n_prompt']
            first = max(n_prompt - 1, 1)
            last = min(n_tok - 1 - BLOCK, n_prompt + rows - 1 - BLOCK, len(s['feat']))
            out += [(doc, n) for n in range(first, last + 1)]
        return out

    def batch(self, items, device):
        B = len(items)
        feats = np.zeros((B, WINDOW, N_TARGET_TAPS * self.dim), np.uint16)
        ctx_pos = np.zeros((B, WINDOW), np.int64)
        valid = np.zeros((B, WINDOW), bool)
        anchor = np.zeros(B, np.int64)
        block_pos = np.zeros((B, BLOCK), np.int64)
        target = np.zeros((B, BLOCK), np.int64)      # slot i の正解 tok[n+1+i]
        prev = np.zeros((B, BLOCK), np.int64)        # teacher forcing の Markov の prev = tok[n+i]
        ids_l, lps_l = [], []
        for b, (doc, n) in enumerate(items):
            s = self.seqs[doc]
            lo = max(0, n - WINDOW)
            c = n - lo
            feats[b, WINDOW - c:] = s['feat'][lo:n]
            ctx_pos[b, WINDOW - c:] = np.arange(lo, n)
            valid[b, WINDOW - c:] = True
            anchor[b] = s['tok'][n]
            block_pos[b] = np.arange(n, n + BLOCK)
            target[b] = s['tok'][n + 1:n + 1 + BLOCK]
            prev[b] = s['tok'][n:n + BLOCK]
            r0 = n + 1 - s['n_prompt']
            ids_l.append(s['top_id'][r0:r0 + BLOCK])
            lps_l.append(s['top_lp'][r0:r0 + BLOCK])
        top_id = np.stack(ids_l).astype(np.int64)
        top_lp = np.stack(lps_l).astype(np.float32)
        t = lambda a: torch.from_numpy(a).to(device)                           # noqa: E731
        ctx = torch.from_numpy(feats.view(np.int16)).view(torch.bfloat16).to(device)
        return dict(ctx_feats=ctx, ctx_pos=t(ctx_pos), ctx_valid=t(valid), anchor=t(anchor), block_pos=t(block_pos),
                    target=t(target), prev=t(prev), top_id=t(top_id), top_lp=t(top_lp))
