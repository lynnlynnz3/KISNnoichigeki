"""R849（GB10）：公式版 DeepSeek-V4.1-Flash-1017 の DSpark（dspark-r830/dspark-official-f16.gguf）を
GB10 上で再蒸留し、高受理率の draft GGUF（dspark-official-r849.gguf）を生成する統合スクリプト。

責務：
  - prep サブコマンド：
      * gguf-r843-q4k-mix の 00001 / 00042 分割から token_embd.weight / output.weight / output_norm.weight を
        dspark-r849/target-head/ へ生バイト書き出し（meta.json 付）。
      * 学習用プロンプト集 prompts-r849.jsonl を作成（eval_mixed.jsonl の先頭 36 問 [Q0..Q35] は一切含めず完全ホールドアウト）。
  - train サブコマンド：
      * dspark_torch_r768.DSpark を用いて expert 凍結・密層 6.36 億パラメータを蒸留学習（AdamW）。
      * 学習完了後、元 dspark-official-f16.gguf の写しへ学習済み 69 テンソルのみ元型（Q8_0/BF16/F32）で上書きし、
        dspark-official-r849.gguf を出力する。元 GGUF は一切変更しない。

扱わないこと：
  - dspark-dump による教師データ生成（別途 build-r847 バイナリで GPU ロック下に実行）。
  - 既存の R768 / R830 証跡や元モデルの書き換え。

使い方：
  python3 dspark_distill_r849.py prep WORKDIR
  python3 dspark_distill_r849.py train WORKDIR DUMP_DIR OUT_DIR [MAX_STEPS] [MAX_MINUTES]
"""
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MAX_STEPS = 600
DEFAULT_MAX_MINUTES = 15.0
TRAIN_BATCH_SIZE = 16
TRAIN_LR = 2e-5
TRAIN_WARMUP_STEPS = 50
TRAIN_WEIGHT_DECAY = 0.0
TRAIN_SLOT_DECAY = 0.8
TRAIN_CONF_WEIGHT = 0.1
TRAIN_GRAD_CLIP = 1.0
EVAL_EVERY_STEPS = 200
EVAL_ANCHOR_COUNT = 256
LOG_EVERY_STEPS = 20
SECONDS_PER_MINUTE = 60.0
HELD_OUT_EVAL_PREFIX = 36         # eval_mixed.jsonl の Q0..Q35 はテスト専用とし学習へ混ぜない
ULTRACHAT_PROMPT_COUNT = 36
MIXED_TRAIN_PROMPT_COUNT = 24
THINK_INSTRUCTION = (
    "上の質問について、考えを順に書いてから、最後の行に「答え: …」の形で答えだけを書いてください。"
    "数値の答えなら数値だけを書いてください。"
)

TOP_TENSOR_MAP = {
    "fc": "fc.weight",
    "enc_norm": "enc.output_norm.weight",
    "out_norm": "output_norm.weight",
    "markov_w1": "markov_w1.weight",
    "markov_w2": "markov_w2.weight",
    "conf_proj": "conf_proj.weight",
}
LAYER_TENSOR_MAP = {
    "attn_norm": "attn_norm.weight",
    "ffn_norm": "ffn_norm.weight",
    "sinks": "attn_sinks.weight",
    "wq_a": "attn_q_a.weight",
    "q_norm": "attn_q_a_norm.weight",
    "wq_b": "attn_q_b.weight",
    "wkv": "attn_kv.weight",
    "kv_norm": "attn_kv_a_norm.weight",
    "wo_a": "attn_output_a.weight",
    "wo_b": "attn_output_b.weight",
    "gate_inp": "ffn_gate_inp.weight",
    "exp_bias": "exp_probs_b.bias",
    "sh_gate": "ffn_gate_shexp.weight",
    "sh_up": "ffn_up_shexp.weight",
    "sh_down": "ffn_down_shexp.weight",
    "hc_attn.0": "hc_attn_fn.weight",
    "hc_attn.1": "hc_attn_scale.weight",
    "hc_attn.2": "hc_attn_base.weight",
    "hc_ffn.0": "hc_ffn_fn.weight",
    "hc_ffn.1": "hc_ffn_scale.weight",
    "hc_ffn.2": "hc_ffn_base.weight",
}


def setup_gguf_path(workdir: Path) -> None:
    gguf_py = workdir / "src-r847/gguf-py"
    if str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    if str(workdir) not in sys.path:
        sys.path.insert(0, str(workdir))


def cmd_prep(workdir: Path) -> None:
    setup_gguf_path(workdir)
    from gguf import GGUFReader

    r849_dir = workdir / "dspark-r849"
    head_dir = r849_dir / "target-head"
    head_dir.mkdir(parents=True, exist_ok=True)

    # 1. token_embd / output / output_norm を生バイトで抽出
    meta = {}
    gguf_dir = workdir / "gguf-r843-q4k-mix"
    wanted = {"token_embd.weight", "output.weight", "output_norm.weight"}
    for split in ("00001", "00042"):
        p = gguf_dir / f"DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819-{split}-of-00044.gguf"
        r = GGUFReader(str(p))
        for t in r.tensors:
            if t.name in wanted:
                raw_path = head_dir / f"{t.name}.raw"
                np.asarray(t.data).tofile(raw_path)
                meta[t.name] = {
                    "type": t.tensor_type.name,
                    "shape": [int(x) for x in t.shape],
                    "n_bytes": int(t.n_bytes),
                }
                print(f"extracted {t.name}: {t.tensor_type.name} {meta[t.name]['shape']} ({t.n_bytes} B)", flush=True)
    assert set(meta.keys()) == wanted, f"missing tensors: {wanted - set(meta.keys())}"
    (head_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # 2. 学習用プロンプト集を作成（eval_mixed.jsonl の Q0..Q35 は完全除外）
    prompts = []
    mixed_path = workdir / "eval_mixed.jsonl"
    mixed_items = [json.loads(line) for line in mixed_path.read_text().splitlines() if line]
    train_mixed = mixed_items[HELD_OUT_EVAL_PREFIX : HELD_OUT_EVAL_PREFIX + MIXED_TRAIN_PROMPT_COUNT]
    for it in train_mixed:
        prompts.append({"text": it["question"] + "\n\n" + THINK_INSTRUCTION})

    uc_path = Path("${HOME}/models/dspark-prompts-r768.jsonl")
    if uc_path.exists():
        uc_lines = [json.loads(line) for line in uc_path.read_text().splitlines() if line]
        # 英語と日本語が混在するよう等間隔サンプリング
        stride = max(1, len(uc_lines) // ULTRACHAT_PROMPT_COUNT)
        for item in uc_lines[::stride][:ULTRACHAT_PROMPT_COUNT]:
            prompts.append({"text": item["text"]})

    # doc % 10 == 0 がホールドアウトになるよう多様なドメインを混ぜて配置
    rng = random.Random(849)
    rng.shuffle(prompts)
    out_prompts = r849_dir / "prompts-r849.jsonl"
    out_prompts.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n")
    print(f"wrote {len(prompts)} prompts to {out_prompts}", flush=True)


def export_trained_gguf(base_gguf: Path, state: dict, out_gguf: Path) -> None:
    from gguf import GGMLQuantizationType, GGUFReader, quants

    writable = (GGMLQuantizationType.Q8_0, GGMLQuantizationType.BF16, GGMLQuantizationType.F32)
    tmp_gguf = out_gguf.with_suffix(".gguf.tmp")
    shutil.copyfile(base_gguf, tmp_gguf)
    reader = GGUFReader(str(tmp_gguf))
    tensors = {t.name: t for t in reader.tensors}
    worst_err = 0.0
    n_written = 0
    with open(tmp_gguf, "r+b") as fh:
        for key, value in state.items():
            if key in TOP_TENSOR_MAP:
                tname = TOP_TENSOR_MAP[key]
            else:
                _, il, rest = key.split(".", 2)
                tname = f"blk.{il}.{LAYER_TENSOR_MAP[rest]}"
            t = tensors[tname]
            assert t.tensor_type in writable, f"{t.name}: unsupported write type {t.tensor_type.name}"
            orig = np.array(quants.dequantize(t.data, t.tensor_type), copy=True)
            new_arr = value.float().numpy().reshape(orig.shape).astype(np.float32)
            packed = quants.quantize(new_arr, t.tensor_type)
            assert packed.nbytes == t.n_bytes, f"{t.name}: size mismatch {packed.nbytes} != {t.n_bytes}"
            fh.seek(t.data_offset)
            fh.write(packed.tobytes())
            back = quants.dequantize(packed, t.tensor_type)
            err = float(np.abs(back - new_arr).max() / (np.abs(new_arr).max() + 1e-12))
            worst_err = max(worst_err, err)
            n_written += 1
    tmp_gguf.replace(out_gguf)
    print(f"exported {out_gguf} (tensors={n_written}, worst_rel_quant_err={worst_err:.2e})", flush=True)


def cmd_train(workdir: Path, dump_dir: Path, out_dir: Path, max_steps: int, max_minutes: float) -> None:
    setup_gguf_path(workdir)
    import torch
    import torch.nn.functional as F
    from dspark_data_r768 import DumpSet
    from dspark_eval_r768 import SEED, evaluate
    from dspark_torch_r768 import BLOCK, DSpark

    out_dir.mkdir(parents=True, exist_ok=True)
    base_gguf = workdir / "dspark-r830/dspark-official-f16.gguf"
    head_dir = workdir / "dspark-r849/target-head"
    device = "cuda"

    t0 = time.time()
    model = DSpark(str(base_gguf), str(head_dir), device, preload_experts=True)
    print(f"loaded DSpark in {time.time() - t0:.1f}s, gpu={torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    data = DumpSet(str(dump_dir), model.cfg.dim)
    train_anchors = data.anchors(holdout=False)
    held_anchors = data.anchors(holdout=True)
    rng = random.Random(SEED)
    rng.shuffle(held_anchors)
    held_anchors = held_anchors[:EVAL_ANCHOR_COUNT]

    params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"train_anchors={len(train_anchors)} eval_anchors={len(held_anchors)} "
        f"trainable={sum(p.numel() for p in params) / 1e6:.0f}M",
        flush=True,
    )
    opt = torch.optim.AdamW(params, lr=TRAIN_LR, weight_decay=TRAIN_WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / TRAIN_WARMUP_STEPS)
        * 0.5
        * (1.0 + math.cos(math.pi * min(s, max_steps) / max_steps)),
    )

    log_fh = open(out_dir / "train.jsonl", "w")

    def record(row: dict) -> None:
        line = json.dumps(row)
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    model.eval()
    record({"step": 0, "eval": evaluate(model, data, held_anchors, device)})

    order = []
    step = 0
    max_seconds = max_minutes * SECONDS_PER_MINUTE
    t_start = time.time()
    while step < max_steps and (time.time() - t_start) < max_seconds:
        if len(order) < TRAIN_BATCH_SIZE:
            order += rng.sample(train_anchors, len(train_anchors))
        items, order = order[:TRAIN_BATCH_SIZE], order[TRAIN_BATCH_SIZE:]

        model.train()
        b = data.batch(items, device)
        base, xc = model(b["ctx_feats"], b["ctx_pos"], b["ctx_valid"], b["anchor"], b["block_pos"])
        logits, conf = model.markov(base, xc, b["prev"])
        logq = F.log_softmax(logits, -1).gather(-1, b["top_id"])
        p = torch.softmax(b["top_lp"], -1)
        per_slot = -(p * logq).sum(-1).mean(0)
        w = TRAIN_SLOT_DECAY ** torch.arange(BLOCK, device=logits.device, dtype=torch.float32)
        kd = (per_slot * w).sum() / w.sum()
        correct = (logits.argmax(-1) == b["target"]).float()
        conf_loss = F.binary_cross_entropy_with_logits(conf, correct)
        loss = kd + TRAIN_CONF_WEIGHT * conf_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, TRAIN_GRAD_CLIP)
        opt.step()
        sched.step()
        step += 1

        if step % LOG_EVERY_STEPS == 0:
            record({
                "step": step,
                "kd": round(kd.item(), 4),
                "conf": round(conf_loss.item(), 4),
                "slot_acc": [round(a, 3) for a in correct.mean(0).tolist()],
                "lr": sched.get_last_lr()[0],
                "sec": round(time.time() - t_start, 1),
            })
        if step % EVAL_EVERY_STEPS == 0:
            model.eval()
            record({"step": step, "eval": evaluate(model, data, held_anchors, device)})

    model.eval()
    record({
        "step": step,
        "final_eval": evaluate(model, data, held_anchors, device),
        "sec": round(time.time() - t_start, 1),
        "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    })
    log_fh.close()

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt_path = out_dir / "dspark-r849.pt"
    torch.save(state, ckpt_path)
    out_gguf = workdir / "dspark-r849/dspark-official-r849.gguf"
    export_trained_gguf(base_gguf, state, out_gguf)


def main() -> None:
    cmd = sys.argv[1]
    workdir = Path(sys.argv[2])
    if cmd == "prep":
        cmd_prep(workdir)
    elif cmd == "train":
        dump_dir = Path(sys.argv[3])
        out_dir = Path(sys.argv[4])
        max_steps = int(sys.argv[5]) if len(sys.argv) > 5 else DEFAULT_MAX_STEPS
        max_minutes = float(sys.argv[6]) if len(sys.argv) > 6 else DEFAULT_MAX_MINUTES
        cmd_train(workdir, dump_dir, out_dir, max_steps, max_minutes)
    else:
        sys.exit(f"unknown subcommand: {cmd}")


if __name__ == "__main__":
    main()
