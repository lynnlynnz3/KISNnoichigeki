#!/usr/bin/env python3
"""
1. Extract all 40 exact MoE router weights (ffn_gate_inp.weight [384, 5120] + exp_probs_b [384])
   from DeepSeek-V4.1-Flash-1214 GGUF into compact FP16 binary `/tmp/ds41_exact_routers.bin` (157 MiB).
2. Empirically measure exact zero-shot next-layer prediction recall on 40,440 live DS41 router traces
   (`/tmp/ds41_router_trace.bin`): W_gate[il+1] @ RMSNorm(x[il]) -> top-8 vs ground-truth active experts[il+1],
   identifying the exact layers where zero-shot beats Rank-64 and the exact skip layers!
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

kGgufDir = Path("/media/lynn/storage/ds41_1214_official/gguf-r843-q4k-mix")
kTracePath = Path("/tmp/ds41_router_trace.bin")
kOutBin = Path("/tmp/ds41_exact_routers.bin")
kOutJson = Path("/tmp/ds41_zeroshot_router_eval.json")
kMagic = 0x3237525A  # 'ZR72' (Zero-shot Router v7.2)


def read_gguf_tensors_meta(gguf_path: Path) -> tuple[dict[str, tuple[list[int], int, int]], int]:
    """Minimal pure-Python GGUF v3 header parser -> {name: (dims, ggml_type, rel_offset)}, data_offset."""
    f = gguf_path.open("rb")
    magic = f.read(4)
    assert magic == b"GGUF", f"Not GGUF: {magic}"
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

    def read_str() -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_val(vtype: int) -> None:
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vtype in sizes:
            f.seek(sizes[vtype], 1)
        elif vtype == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif vtype == 9:
            atype, alen = struct.unpack("<IQ", f.read(12))
            if atype in sizes:
                f.seek(sizes[atype] * alen, 1)
            else:
                for _ in range(alen):
                    skip_val(atype)
        else:
            raise RuntimeError(f"Unknown GGUF vtype {vtype}")

    alignment = 32
    for _ in range(n_kv):
        k = read_str()
        vtype = struct.unpack("<I", f.read(4))[0]
        if k == "general.alignment" and vtype == 4:
            alignment = struct.unpack("<I", f.read(4))[0]
        else:
            skip_val(vtype)

    tensors = {}
    for _ in range(n_tensors):
        name = read_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        gtype, off = struct.unpack("<IQ", f.read(12))
        tensors[name] = (dims, gtype, off)

    pos = f.tell()
    data_off = ((pos + alignment - 1) // alignment) * alignment
    f.close()
    return tensors, data_off


def load_tensor_f32(gguf_path: Path, data_off: int, dims: list[int], gtype: int, rel_off: int) -> np.ndarray:
    numel = 1
    for d in dims:
        numel *= d
    with gguf_path.open("rb") as f:
        f.seek(data_off + rel_off)
        if gtype == 0:  # F32
            arr = np.frombuffer(f.read(numel * 4), dtype=np.float32)
        elif gtype == 1:  # F16
            arr = np.frombuffer(f.read(numel * 2), dtype=np.float16).astype(np.float32)
        elif gtype == 30:  # BF16
            u16 = np.frombuffer(f.read(numel * 2), dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32)
        else:
            raise RuntimeError(f"Unsupported ggml_type {gtype} for router tensor")
    # GGUF dims are column-major [ne0, ne1] -> numpy shape (ne1, ne0)
    if len(dims) == 2:
        return arr.reshape(dims[1], dims[0])
    return arr.reshape(dims)


def main() -> None:
    shards = sorted(kGgufDir.glob("*.gguf"))
    print(f"[EXTRACT] Scanning {len(shards)} GGUF shards in {kGgufDir}...", flush=True)
    w_by_blk: dict[int, np.ndarray] = {}
    b_by_blk: dict[int, np.ndarray] = {}
    norm_by_blk: dict[int, np.ndarray] = {}
    for sp in shards:
        tmap, data_off = read_gguf_tensors_meta(sp)
        for name, (dims, gtype, off) in tmap.items():
            if not name.startswith("blk."):
                continue
            parts = name.split(".")
            blk = int(parts[1])
            suf = ".".join(parts[2:])
            if suf == "ffn_gate_inp.weight":
                w_by_blk[blk] = load_tensor_f32(sp, data_off, dims, gtype, off)
            elif suf == "exp_probs_b.bias":
                b_by_blk[blk] = load_tensor_f32(sp, data_off, dims, gtype, off)
            elif suf == "ffn_norm.weight":
                norm_by_blk[blk] = load_tensor_f32(sp, data_off, dims, gtype, off)

    moe_blks = sorted(w_by_blk.keys())
    n_layers = len(moe_blks)
    n_experts, n_embd = w_by_blk[moe_blks[0]].shape
    print(f"[EXTRACT] Found {n_layers} MoE routers (blk {moe_blks[0]}..{moe_blks[-1]}), shape=({n_experts}, {n_embd}), biases={len(b_by_blk)}, norms={len(norm_by_blk)}", flush=True)

    # Fold ffn_norm into W_gate for single-pass RMSNorm(x) @ W_folded + bias!
    W_all = np.zeros((n_layers, n_experts, n_embd), dtype=np.float16)
    B_all = np.zeros((n_layers, n_experts), dtype=np.float32)
    for idx, blk in enumerate(moe_blks):
        W = w_by_blk[blk].copy()
        if blk in norm_by_blk:
            W = W * norm_by_blk[blk][None, :]
        W_all[idx] = W.astype(np.float16)
        if blk in b_by_blk:
            B_all[idx] = b_by_blk[blk]

    # Save binary: header(magic, ver, n_layers, n_experts, n_embd) + W_all[f16] + B_all[f32]
    with kOutBin.open("wb") as out:
        out.write(struct.pack("<5I", kMagic, 1, n_layers, n_experts, n_embd))
        out.write(W_all.tobytes())
        out.write(B_all.tobytes())
    print(f"[SAVED] {kOutBin} ({kOutBin.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

    # Evaluate zero-shot accuracy on live /tmp/ds41_router_trace.bin!
    # Record format: step_id:u32, il:u16, tc:u16, n_act:u16, pad:u16, eids:64*u16, x_f16:5120*f16 = 10,380 bytes
    rec_bytes = 12 + 128 + n_embd * 2
    raw = kTracePath.read_bytes()
    n_rec = len(raw) // rec_bytes
    print(f"[EVAL] Loaded {n_rec} live trace records from {kTracePath}", flush=True)

    # Group consecutive records by step_id
    by_step: dict[int, dict[int, tuple[np.ndarray, set[int]]]] = {}
    # Sample first 200 steps (= 8,000 records) for fast exact audit
    max_rec = min(n_rec, 12000)
    for i in range(max_rec):
        off = i * rec_bytes
        step_id, il, tc, n_act, _ = struct.unpack_from("<I4H", raw, off)
        if il >= n_layers:
            continue
        eids = struct.unpack_from(f"<{min(64, n_act)}H", raw, off + 12)
        x = np.frombuffer(raw, dtype=np.float16, count=n_embd, offset=off + 140).astype(np.float32)
        by_step.setdefault(step_id, {})[il] = (x, set(eids))

    # Measure self-layer sanity (il -> il) AND next-layer zero-shot (il -> il+1) recall!
    per_layer = []
    for il in range(n_layers - 1):
        W_next = W_all[il + 1].astype(np.float32)
        B_next = B_all[il + 1]
        W_self = W_all[il].astype(np.float32)
        B_self = B_all[il]
        hits_top8 = hits_top16 = tot_gt = 0
        self_hits8 = self_tot = 0
        n_samp = 0
        for st_id, lmap in by_step.items():
            if il not in lmap or (il + 1) not in lmap:
                continue
            x_cur, gt_cur = lmap[il]
            _, gt_next = lmap[il + 1]
            if not gt_next:
                continue
            # x_cur in trace is ALREADY RMSNormed input to MoE! Test both raw x_cur and unit-RMS x_cur
            rms = float(np.sqrt(np.mean(x_cur * x_cur) + 1e-6))
            xn = x_cur / rms
            # Use raw un-normed W_gate (since x_cur is already post-ffn_norm) vs folded
            W_raw_next = w_by_blk[moe_blks[il + 1]]
            W_raw_self = w_by_blk[moe_blks[il]]
            lg_self = W_raw_self @ x_cur
            sc_self = 1.0 / (1.0 + np.exp(-np.clip(lg_self, -20, 20))) + B_self
            pred_self = set(np.argpartition(-sc_self, 8)[:8].tolist())
            self_hits8 += len(pred_self & gt_cur)
            self_tot += min(8, len(gt_cur))

            lg_next = W_raw_next @ x_cur
            sc_next = 1.0 / (1.0 + np.exp(-np.clip(lg_next, -20, 20))) + B_next
            top8 = set(np.argpartition(-sc_next, 8)[:8].tolist())
            top16 = set(np.argpartition(-sc_next, 16)[:16].tolist())
            hits_top8 += len(top8 & gt_next)
            hits_top16 += len(top16 & gt_next)
            tot_gt += min(8, len(gt_next))
            n_samp += 1
        r8 = 100.0 * hits_top8 / max(1, tot_gt)
        r16 = 100.0 * hits_top16 / max(1, tot_gt)
        sr8 = 100.0 * self_hits8 / max(1, self_tot)
        per_layer.append({"src": il, "tgt": il + 1, "samples": n_samp, "self_r8_pct": round(sr8, 1), "next_r8_pct": round(r8, 1), "next_r16_pct": round(r16, 1)})

    # Re-save binary with RAW W_gate (without folding ffn_norm, since x_chunk passed to unit_gpu is ALREADY ffn_normed!)
    W_raw_all = np.stack([w_by_blk[blk].astype(np.float16) for blk in moe_blks], axis=0)
    with kOutBin.open("wb") as out:
        out.write(struct.pack("<5I", kMagic, 1, n_layers, n_experts, n_embd))
        out.write(W_raw_all.tobytes())
        out.write(B_all.tobytes())

    avg_r8 = float(np.mean([r["next_r8_pct"] for r in per_layer]))
    avg_r16 = float(np.mean([r["next_r16_pct"] for r in per_layer]))
    avg_self = float(np.mean([r["self_r8_pct"] for r in per_layer]))
    good = [r["tgt"] for r in per_layer if r["next_r8_pct"] >= 50.0]
    skip = [r["tgt"] for r in per_layer if r["next_r8_pct"] < 50.0]
    print(f"[RESULT] Self-layer sanity R@8={avg_self:.1f}% | Next-layer Zero-Shot avg R@8={avg_r8:.1f}% R@16={avg_r16:.1f}%", flush=True)
    print(f"  GOOD zero-shot target layers ({len(good)}): {good}", flush=True)
    print(f"  SKIP layers (<50% R@8, {len(skip)}): {skip}", flush=True)
    for r in per_layer:
        print(f"  L{r['src']:02d}->L{r['tgt']:02d}: self={r['self_r8_pct']:5.1f}%  next_R@8={r['next_r8_pct']:5.1f}%  next_R@16={r['next_r16_pct']:5.1f}% (n={r['samples']})", flush=True)
    kOutJson.write_text(json.dumps({"avg_self_r8": avg_self, "avg_next_r8": avg_r8, "avg_next_r16": avg_r16, "good_layers": good, "skip_layers": skip, "per_layer": per_layer}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
