"""R768: PyTorch 版 DSpark の確認。評価用の問い（doc が 10 の倍数）の anchor で次を測る。
  - slot ごとの上位1位の一致（teacher forcing の Markov）
  - 推論と同じ greedy の連鎖で、本体の token と先頭から一致した数（＝1 回の draft で受理される数）の平均
元の重みで slot 0 の一致が 0 に近ければ移植の誤り。llama.cpp の DSpark の受理（R85：42/419 採用ほか）と大きく違えば要調査。
使い方（GB10）: python3 dspark_eval_r768.py 材料dir [anchor の数] [checkpoint.pt]
"""
import json
import os
import random
import sys
import time

import torch

from dspark_data_r768 import DumpSet
from dspark_torch_r768 import BLOCK, DSpark

ROOT = os.environ.get('DSPARK_ROOT', './dspark-work')
GGUF = os.environ.get('DSPARK_BASE_GGUF', f'{ROOT}/weights/dspark-official-f16.gguf')
EVAL_GGUF_ENV = 'DSPARK_GGUF'   # 評価だけ別の GGUF（書き戻したもの）で行うとき
HEAD = os.environ.get('DSPARK_HEAD_DIR', f'{ROOT}/target-head')
DEFAULT_ANCHORS = 256
BATCH = 8
SEED = 768


def evaluate(model, data, anchors, device):
    hit = torch.zeros(BLOCK)
    accepted = 0
    accepted_hist = torch.zeros(BLOCK + 1)
    n = 0
    with torch.no_grad():
        for i in range(0, len(anchors), BATCH):
            b = data.batch(anchors[i:i + BATCH], device)
            base, xc = model(b['ctx_feats'], b['ctx_pos'], b['ctx_valid'], b['anchor'], b['block_pos'])
            logits, _ = model.markov(base, xc, b['prev'])
            hit += (logits.argmax(-1) == b['target']).float().sum(0).cpu()
            toks, _ = model.greedy_chain(base, xc, b['anchor'])
            match = (toks == b['target']).int().cumprod(1).sum(1).cpu()
            accepted += int(match.sum())
            accepted_hist += torch.bincount(match, minlength=BLOCK + 1).float()
            n += len(match)
    return dict(n=n, slot_top1=[round(float(h) / n, 3) for h in hit], mean_accepted=round(accepted / n, 3),
                accepted_hist=[int(x) for x in accepted_hist])


def main():
    device = 'cuda'
    t0 = time.time()
    model = DSpark(os.environ.get(EVAL_GGUF_ENV, GGUF), HEAD, device)
    if len(sys.argv) > 3:
        model.load_state_dict(torch.load(sys.argv[3], map_location=device), strict=False)
    print(f'load {time.time() - t0:.0f}s', flush=True)
    data = DumpSet(sys.argv[1], model.cfg.dim)
    anchors = data.anchors(holdout=True)
    random.Random(SEED).shuffle(anchors)
    anchors = anchors[:int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_ANCHORS]
    t0 = time.time()
    r = evaluate(model, data, anchors, device)
    r['seconds'] = round(time.time() - t0, 1)
    r['gpu_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    print(json.dumps(r))


if __name__ == '__main__':
    main()
