#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
===============================================================================
DS41-552B Model-Co-Located Rank-64 Lookahead Router Heads & Hot Manifest Trainer
===============================================================================
責務 (Responsibility):
  - GB10 上で実機キャプチャした `/tmp/ds41_router_trace.bin`（実モデルの隠れ状態
    `x[il]` とルーティング Top-K エキスパート集合）から：
      1. Pillar 1B: 層別不均等・静的ホット優先度マニフェスト `/tmp/ds41_hot_manifest.bin`
      2. Pillar 2B: 全 40 層合計 28.0 MiB (FP16) の Rank-64 先読みルータヘッド
         `/tmp/ds41_lookahead_heads.bin`
         - Layer 0..38: `h[il]` -> Layer `il+1` のアクティブエキスパートを予測
           （特に `ds41-fast` がスキップしている L0->L1, L1->L2, L15->L16, L16->L17 を検証！）
         - Layer 39:    `h[39]` -> 次ステップ `L0` のアクティブエキスパートを予測
  - 厳密なホールドアウト（後半 20% ステップ・リークなし）で Recall@6 / Recall@8 /
    Precision@4 を頻度ベースラインと比較し、JSON レポートへ保存する。
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

kTracePath = Path("/tmp/ds41_router_trace.bin")
kHeadsOut = Path("/tmp/ds41_lookahead_heads.bin")
kManifestOut = Path("/tmp/ds41_hot_manifest.bin")
kReportOut = Path("/tmp/ds41_lookahead_heads_report.json")

kLayers = 40
kEmbd = 5120
kExperts = 384
kRank = 64
kRecBytes = 4 + 8 + 128 + kEmbd * 2  # step_id(4) + hdr(8) + 64*u16(128) + 5120*f16(10240) = 10380
kLookaheadMagic = 0x3936564C
kHotManifestMagic = 0x4D544F48


def load_trace(path: Path) -> tuple[dict[int, dict[int, tuple[np.ndarray, np.ndarray]]], np.ndarray]:
    raw = path.read_bytes()
    n_rec = len(raw) // kRecBytes
    print(f"[TRACE] Loaded {n_rec} records ({len(raw) / (1024*1024):.1f} MiB) from {path}", flush=True)
    steps: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    freq = np.zeros((kLayers, kExperts), dtype=np.int64)
    mv = memoryview(raw)
    for i in range(n_rec):
        off = i * kRecBytes
        step_id = struct.unpack_from("<I", mv, off)[0]
        il, _tc, n_act, _pad = struct.unpack_from("<HHHH", mv, off + 4)
        if il >= kLayers:
            continue
        eids = np.frombuffer(mv[off + 12 : off + 12 + n_act * 2], dtype=np.uint16).copy()
        x_f16 = np.frombuffer(mv[off + 140 : off + 140 + kEmbd * 2], dtype=np.float16).copy()
        freq[il, eids] += 1
        if step_id not in steps:
            steps[step_id] = {}
        steps[step_id][il] = (x_f16, eids)
    return steps, freq


def export_hot_manifest(freq: np.ndarray, out_path: Path) -> None:
    # Sort all (layer, expert) pairs globally by frequency descending (naturally nonuniform per layer!)
    flat = []
    for il in range(kLayers):
        for e in range(kExperts):
            if freq[il, e] > 0:
                flat.append((int(freq[il, e]), il, e))
    flat.sort(key=lambda t: (-t[0], t[1], t[2]))
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<II", kHotManifestMagic, len(flat)))
        for _, il, e in flat:
            fp.write(struct.pack("<HH", il, e))
    # Print per-layer top-5000 slot distribution
    top5k = flat[:5000]
    per_l = np.zeros(kLayers, dtype=np.int32)
    for _, il, _ in top5k:
        per_l[il] += 1
    print(
        f"[MANIFEST] Exported {len(flat)} hot entries -> {out_path} | "
        f"top5000 per-layer min={int(per_l.min())} max={int(per_l.max())} avg={per_l.mean():.1f}",
        flush=True,
    )


def train_one_layer(
    src_il: int,
    X_np: np.ndarray,
    Y_np: np.ndarray,
    device: torch.device,
    epochs: int = 35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    n = X_np.shape[0]
    split = max(1, int(n * 0.80))
    X_tr = torch.from_numpy(X_np[:split]).to(device=device, dtype=torch.float32)
    Y_tr = torch.from_numpy(Y_np[:split]).to(device=device, dtype=torch.float32)
    X_va = torch.from_numpy(X_np[split:]).to(device=device, dtype=torch.float32)
    Y_va = torch.from_numpy(Y_np[split:]).to(device=device, dtype=torch.float32)

    # Normalize input RMS (matches RMSNorm scale stability)
    X_tr = X_tr / (X_tr.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)
    X_va = X_va / (X_va.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)

    # Frequency baseline on train split
    train_freq = Y_tr.mean(dim=0)
    top8_freq = torch.topk(train_freq, 8).indices
    top4_freq = torch.topk(train_freq, 4).indices

    # Low-rank head: x[N,5120] @ U.T[5120,64] @ V.T[64,384] + b[384]
    model = nn.Sequential(
        nn.Linear(kEmbd, kRank, bias=False),
        nn.Linear(kRank, kExperts, bias=True),
    ).to(device)
    nn.init.normal_(model[0].weight, std=0.02)
    nn.init.normal_(model[1].weight, std=0.02)
    nn.init.constant_(model[1].bias, -3.5)

    pos_rate = float(Y_tr.mean().item())
    pos_weight = torch.tensor([min(12.0, max(2.0, (1.0 - pos_rate) / max(1e-4, pos_rate) * 0.35))], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    bs = 128
    for _ in range(epochs):
        perm = torch.randperm(X_tr.shape[0], device=device)
        for b0 in range(0, X_tr.shape[0], bs):
            idx = perm[b0 : b0 + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(X_tr[idx])
            loss = loss_fn(logits, Y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

    with torch.no_grad():
        # Fold RMS normalization scale into eval directly; wait: at inference kernel uses raw x!
        # Let's check raw-x vs norm-x: actually train directly on RAW x_f16 so CUDA kernel needs ZERO extra norm pass!
        pass

    # Re-train directly on RAW x (no norm mismatch at CUDA inference time!)
    X_tr_raw = torch.from_numpy(X_np[:split]).to(device=device, dtype=torch.float32)
    X_va_raw = torch.from_numpy(X_np[split:]).to(device=device, dtype=torch.float32)
    x_rms = float(X_tr_raw.pow(2).mean().sqrt().item()) + 1e-5

    model = nn.Sequential(
        nn.Linear(kEmbd, kRank, bias=False),
        nn.Linear(kRank, kExperts, bias=True),
    ).to(device)
    nn.init.normal_(model[0].weight, std=0.02 / x_rms)
    nn.init.normal_(model[1].weight, std=0.02)
    nn.init.constant_(model[1].bias, -3.5)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3 / max(1.0, x_rms), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        perm = torch.randperm(X_tr_raw.shape[0], device=device)
        for b0 in range(0, X_tr_raw.shape[0], bs):
            idx = perm[b0 : b0 + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_tr_raw[idx]), Y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

    with torch.no_grad():
        val_logits = model(X_va_raw)
        val_probs = torch.sigmoid(val_logits)
        n_va = Y_va.shape[0]
        # Metrics: Precision@4, Recall@6, Recall@8, Recall@12 vs Frequency baseline!
        def eval_topk(scores: torch.Tensor, k: int) -> tuple[float, float]:
            idx = torch.topk(scores, k, dim=-1).indices
            hits = torch.gather(Y_va, 1, idx).sum(dim=-1)
            prec = float((hits / float(k)).mean().item())
            rec = float((hits / Y_va.sum(dim=-1).clamp(min=1.0)).mean().item())
            return prec, rec

        p4, r4 = eval_topk(val_probs, 4)
        p6, r6 = eval_topk(val_probs, 6)
        p8, r8 = eval_topk(val_probs, 8)
        _, r12 = eval_topk(val_probs, 12)

        freq_scores = train_freq.unsqueeze(0).expand(n_va, -1)
        fp4, _ = eval_topk(freq_scores, 4)
        _, fr8 = eval_topk(freq_scores, 8)

        # Also measure COLD-only Precision@4 assuming top-130 frequent experts are RAM-resident (like GB10 34% cache!)
        hot_mask = torch.zeros(kExperts, dtype=torch.bool, device=device)
        hot_mask[torch.topk(train_freq, 130).indices] = True
        cold_Y = Y_va.clone()
        cold_Y[:, hot_mask] = 0.0
        cold_scores = val_probs.clone()
        cold_scores[:, hot_mask] = -1.0
        c_idx = torch.topk(cold_scores, 4, dim=-1).indices
        c_hits = torch.gather(cold_Y, 1, c_idx).sum(dim=-1)
        cold_p4 = float((c_hits / 4.0).mean().item())
        cold_r4 = float((c_hits / cold_Y.sum(dim=-1).clamp(min=1.0)).mean().item())

        U_f16 = model[0].weight.detach().to(torch.float16).cpu().numpy()  # [64, 5120]
        V_f16 = model[1].weight.detach().to(torch.float16).cpu().numpy()  # [384, 64]
        b_f32 = model[1].bias.detach().to(torch.float32).cpu().numpy()    # [384]

    metrics = {
        "src_layer": src_il,
        "tgt_layer": (src_il + 1) % kLayers,
        "n_train": split,
        "n_val": n - split,
        "neural_p4": round(p4 * 100, 1),
        "neural_r6": round(r6 * 100, 1),
        "neural_r8": round(r8 * 100, 1),
        "neural_r12": round(r12 * 100, 1),
        "freq_p4": round(fp4 * 100, 1),
        "freq_r8": round(fr8 * 100, 1),
        "cold_p4_after_130hot": round(cold_p4 * 100, 1),
        "cold_r4_after_130hot": round(cold_r4 * 100, 1),
    }
    return U_f16, V_f16, b_f32, metrics


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Using device={device}", flush=True)
    steps, freq = load_trace(kTracePath)
    export_hot_manifest(freq, kManifestOut)

    sorted_sids = sorted(steps.keys())
    print(f"[TRAIN] Total decode steps={len(sorted_sids)}", flush=True)

    all_U = np.zeros((kLayers, kRank, kEmbd), dtype=np.float16)
    all_V = np.zeros((kLayers, kExperts, kRank), dtype=np.float16)
    all_b = np.zeros((kLayers, kExperts), dtype=np.float32)
    reports = []

    for src_il in range(kLayers):
        Xs = []
        Ys = []
        if src_il < kLayers - 1:
            tgt_il = src_il + 1
            for sid in sorted_sids:
                st = steps[sid]
                if src_il in st and tgt_il in st:
                    Xs.append(st[src_il][0])
                    y = np.zeros(kExperts, dtype=np.uint8)
                    y[st[tgt_il][1]] = 1
                    Ys.append(y)
        else:
            # L39(t) -> L0(t+1) wrap-gap predictor!
            for idx in range(len(sorted_sids) - 1):
                sid0 = sorted_sids[idx]
                sid1 = sorted_sids[idx + 1]
                if sid1 != sid0 + 1:
                    continue
                if 39 in steps[sid0] and 0 in steps[sid1]:
                    Xs.append(steps[sid0][39][0])
                    y = np.zeros(kExperts, dtype=np.uint8)
                    y[steps[sid1][0][1]] = 1
                    Ys.append(y)

        X_np = np.stack(Xs, axis=0)
        Y_np = np.stack(Ys, axis=0)
        U_f16, V_f16, b_f32, m = train_one_layer(src_il, X_np, Y_np, device)
        all_U[src_il] = U_f16
        all_V[src_il] = V_f16
        all_b[src_il] = b_f32
        reports.append(m)
        if src_il in (0, 1, 15, 16, 20, 38, 39):
            tag = "SKIP_IN_DS41FAST" if src_il in (0, 1, 15, 16) else ("WRAP_GAP_L39->L0" if src_il == 39 else "NORMAL")
            print(
                f"  [L{src_il:02d}->L{m['tgt_layer']:02d} {tag:16s}] "
                f"Neural P@4={m['neural_p4']:5.1f}% R@8={m['neural_r8']:5.1f}% (vs Freq P@4={m['freq_p4']:5.1f}% R@8={m['freq_r8']:5.1f}%) | "
                f"Cold@130 P@4={m['cold_p4_after_130hot']:4.1f}% R@4={m['cold_r4_after_130hot']:4.1f}%",
                flush=True,
            )

    with kHeadsOut.open("wb") as fp:
        fp.write(struct.pack("<IIII", kLookaheadMagic, kLayers, kEmbd, kExperts))
        fp.write(all_U.tobytes())
        fp.write(all_V.tobytes())
        fp.write(all_b.tobytes())

    avg_p4 = float(np.mean([r["neural_p4"] for r in reports[:39]]))
    avg_fp4 = float(np.mean([r["freq_p4"] for r in reports[:39]]))
    avg_r8 = float(np.mean([r["neural_r8"] for r in reports[:39]]))
    avg_fr8 = float(np.mean([r["freq_r8"] for r in reports[:39]]))
    skip_p4 = float(np.mean([reports[i]["neural_p4"] for i in (0, 1, 15, 16)]))
    skip_fp4 = float(np.mean([reports[i]["freq_p4"] for i in (0, 1, 15, 16)]))
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "heads_mib": round(kHeadsOut.stat().st_size / (1024 * 1024), 2),
        "avg_l0_38_neural_p4": round(avg_p4, 1),
        "avg_l0_38_freq_p4": round(avg_fp4, 1),
        "avg_l0_38_neural_r8": round(avg_r8, 1),
        "avg_l0_38_freq_r8": round(avg_fr8, 1),
        "ds41fast_skipped_layers_neural_p4": round(skip_p4, 1),
        "ds41fast_skipped_layers_freq_p4": round(skip_fp4, 1),
        "wrap_l39_to_l0": reports[39],
        "layers": reports,
    }
    kReportOut.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Saved {kHeadsOut} ({summary['heads_mib']} MiB) in {summary['elapsed_s']}s\n"
        f"  AVG L0..38: Neural P@4={avg_p4:.1f}% vs Freq {avg_fp4:.1f}% | R@8={avg_r8:.1f}% vs Freq {avg_fr8:.1f}%\n"
        f"  ds41-fast SKIPPED (L0,L1,L15,L16): Neural P@4={skip_p4:.1f}% vs Freq {skip_fp4:.1f}%\n"
        f"  WRAP GAP (L39->L0): Neural P@4={reports[39]['neural_p4']:.1f}% vs Freq {reports[39]['freq_p4']:.1f}% | Cold P@4={reports[39]['cold_p4_after_130hot']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
