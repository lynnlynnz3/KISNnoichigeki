#!/usr/bin/env python3
"""KISNnoichigeki V6 — Universal 1-Command H64-VQ Self-Drafter Converter.

責務 (Responsibility):
  - 任意の 8 KiB MXFP4 パックディレクトリ (`meta.json` + `hot-LL.bin`) を自動検出し、
    DeepSeek-V4.1 (552B) / LingSante-3.1-flash (560B) / その他任意の 64 倍数次元 MoE モデルの
    KISNH64V バイナリパック（自己ドラフター重み）を 1 コマンドで生成する。
  - 各層ごとに (1) 2-pass 最小二乗 FP16 スケール最適化、(2) Expert 0 の実 SwiGLU 出力 `y_cos`
    検証、(3) 原子的ファイル配置 (.tmp -> .bin) と完了済み層の自動スキップを行う。
  - `--quiet` モード時は RTX 3090 / NVMe 温度監視＋チャンク休止により深夜でも静音稼働する。

ここでは扱わないこと (Out of Scope):
  - 生 GGUF からの 8 KiB MXFP4 パック生成（既存 pack builder の責務）。
  - 推論ランタイム実行（`unit_gpu_v6_h64vq_lru.cu` / `kisn_v6_self_crossword.cpp` の責務）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

kMagicBytes = b"KISNH64V"
kFormatVersion = 1
kHeaderBytes = 64
kHadamardBlockSize = 64
kVecDim = 4
kGroupSizeWeights = 256
kMxfp4BlockElems = 32
kMxfp4BlockBytes = 17
kE8m0Bias = 127

kDefaultChunkExperts = 8
kDefaultSampleExperts = 24
kKmeansIters = 35
kKmeansSampleVecs = 196608
kCoordRefinePasses = 2
kMinVerifyCosMode20 = 0.82
kMinVerifyCosMode15 = 0.72
kThermalPollSeconds = 2.0
kSeedBase = 600870

kHotFileRe = re.compile(r"^hot-(\d+)\.bin$")

kFp4ValuesHalf = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def align64(n: int) -> int:
    return (n + 63) & ~63


def read_max_gpu_temp_c() -> int | None:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3.0,
        )
        temps = [int(x.strip()) for x in raw.splitlines() if x.strip().isdigit()]
        return max(temps) if temps else None
    except Exception:  # noqa: BLE001
        return None


def read_max_nvme_temp_c() -> float | None:
    temps = []
    for p in Path("/sys/class/nvme").glob("nvme*/hwmon*/temp1_input"):
        try:
            temps.append(int(p.read_text(encoding="utf-8").strip()) / 1000.0)
        except OSError:
            pass
    return max(temps) if temps else None


def wait_thermal_window(max_gpu_c: int, resume_gpu_c: int, max_ssd_c: int) -> None:
    if max_gpu_c <= 0 and max_ssd_c <= 0:
        return
    gt = read_max_gpu_temp_c()
    st = read_max_nvme_temp_c()
    over_g = max_gpu_c > 0 and gt is not None and gt >= max_gpu_c
    over_s = max_ssd_c > 0 and st is not None and st >= float(max_ssd_c)
    if not (over_g or over_s):
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    while True:
        time.sleep(kThermalPollSeconds)
        gt = read_max_gpu_temp_c()
        st = read_max_nvme_temp_c()
        g_ok = (max_gpu_c <= 0) or (gt is None) or (gt <= resume_gpu_c)
        s_ok = (max_ssd_c <= 0) or (st is None) or (st <= float(max_ssd_c - 3))
        if g_ok and s_ok:
            return


def make_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def decode_mxfp4_chunk_gpu(raw_u8: torch.Tensor, fp4_lut: torch.Tensor, n_embd: int) -> torch.Tensor:
    b_exp, n_rows, _ = raw_u8.shape
    n_blocks = n_embd // kMxfp4BlockElems
    row_bytes = n_blocks * kMxfp4BlockBytes
    scales_u8 = raw_u8[:, :, :n_blocks]
    qs = raw_u8[:, :, n_blocks:row_bytes].reshape(b_exp, n_rows, n_blocks, 16)
    codes = torch.cat([(qs & 0x0F).long(), (qs >> 4).long()], dim=-1)
    scale = torch.where(
        scales_u8 > 0,
        torch.exp2(scales_u8.float() - float(kE8m0Bias)),
        torch.zeros_like(scales_u8, dtype=torch.float32),
    ).unsqueeze(-1)
    return (fp4_lut[codes] * scale).reshape(b_exp, n_rows, n_embd)


def read_experts_gpu(
    fd: int,
    expert_ids: list[int],
    n_ff: int,
    n_embd: int,
    record_bytes: int,
    device: torch.device,
    fp4_lut: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_bytes = (n_embd // kMxfp4BlockElems) * kMxfp4BlockBytes
    exp_bytes = n_ff * record_bytes
    bufs = [os.pread(fd, exp_bytes, e * exp_bytes) for e in expert_ids]
    raw_np = np.frombuffer(b"".join(bufs), dtype=np.uint8).copy()
    arr = torch.from_numpy(raw_np).to(device).reshape(len(expert_ids), n_ff, record_bytes)
    wg = decode_mxfp4_chunk_gpu(arr[:, :, 0:row_bytes], fp4_lut, n_embd)
    wu = decode_mxfp4_chunk_gpu(arr[:, :, row_bytes : 2 * row_bytes], fp4_lut, n_embd)
    wd = decode_mxfp4_chunk_gpu(arr[:, :, 2 * row_bytes : 3 * row_bytes], fp4_lut, n_embd).transpose(1, 2).contiguous()
    del arr
    return wg, wu, wd


def apply_block_hadamard(w: torch.Tensor, h64: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    orig = w.shape
    dim = orig[-1]
    ws = (w * signs).reshape(-1, dim // kHadamardBlockSize, kHadamardBlockSize)
    return torch.matmul(ws, h64).reshape(orig)


def train_shared_codebook(w_rot_sample: torch.Tensor, n_codes: int, gen: torch.Generator) -> torch.Tensor:
    wg = w_rot_sample.reshape(-1, kGroupSizeWeights)
    g_scale = torch.sqrt((wg * wg).mean(dim=-1, keepdim=True) + 1e-12)
    wn = (wg / g_scale).reshape(-1, kVecDim)
    v_weights = (g_scale * g_scale).expand(-1, kGroupSizeWeights // kVecDim).reshape(-1)

    n_vecs = wn.shape[0]
    sub_n = min(kKmeansSampleVecs, n_vecs)
    sub_idx = torch.randint(0, n_vecs, (sub_n,), generator=gen, device=wn.device)
    sample = wn[sub_idx]
    sw = v_weights[sub_idx]

    probs = sw / sw.sum().clamp_min(1e-12)
    cb = sample[torch.multinomial(probs, n_codes, replacement=False, generator=gen)].clone()
    for _ in range(kKmeansIters):
        dist = (sample * sample).sum(-1, keepdim=True) + (cb * cb).sum(-1).unsqueeze(0) - 2.0 * (sample @ cb.T)
        assign = dist.argmin(dim=-1)
        new_cb = torch.zeros_like(cb)
        wsum = torch.zeros(n_codes, device=wn.device, dtype=torch.float32)
        new_cb.index_add_(0, assign, sample * sw.unsqueeze(-1))
        wsum.index_add_(0, assign, sw)
        valid = wsum > 1e-12
        cb[valid] = new_cb[valid] / wsum[valid].unsqueeze(-1)
    return cb.to(torch.float16).float()


def encode_chunk_2pass(w_rot: torch.Tensor, cb_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b_exp, n_rows, n_cols = w_rot.shape
    n_groups = n_cols // kGroupSizeWeights
    wg = w_rot.reshape(-1, kGroupSizeWeights)
    cur_scale = torch.sqrt((wg * wg).mean(dim=-1, keepdim=True) + 1e-12)
    cb_sq = (cb_f32 * cb_f32).sum(-1).unsqueeze(0)

    n_vecs = wg.numel() // kVecDim
    idx_all = torch.empty(n_vecs, dtype=torch.uint8, device=w_rot.device)
    recon_v = torch.empty((n_vecs, kVecDim), dtype=torch.float32, device=w_rot.device)
    chunk_v = 262144

    for _ in range(kCoordRefinePasses):
        wn = (wg / cur_scale.clamp_min(1e-12)).reshape(-1, kVecDim)
        for s0 in range(0, n_vecs, chunk_v):
            blk = wn[s0 : s0 + chunk_v]
            idx = ((blk * blk).sum(-1, keepdim=True) + cb_sq - 2.0 * (blk @ cb_f32.T)).argmin(dim=-1)
            idx_all[s0 : s0 + chunk_v] = idx.to(torch.uint8)
            recon_v[s0 : s0 + chunk_v] = cb_f32[idx]
        recon_g = recon_v.reshape(-1, kGroupSizeWeights)
        num = (wg * recon_g).sum(dim=-1, keepdim=True)
        den = (recon_g * recon_g).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        cur_scale = (num / den).to(torch.float16).float()

    recon_full = (recon_v.reshape(-1, kGroupSizeWeights) * cur_scale).reshape(b_exp, n_rows, n_cols)
    return (
        idx_all.reshape(b_exp, n_rows, n_cols // kVecDim),
        cur_scale.to(torch.float16).reshape(b_exp, n_rows, n_groups),
        recon_full,
    )


def pack_1p50bit_planes(codes_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b_exp, n_rows, n_codes_row = codes_u8.shape
    c8 = codes_u8.reshape(b_exp, n_rows, n_codes_row // 8, 8)
    lo = (c8 & 0x0F).to(torch.int64)
    lo_u32 = sum(lo[..., j] << (4 * j) for j in range(8)).to(torch.uint32)
    hi = ((c8 >> 4) & 0x03).to(torch.int32)
    hi_u16 = sum(hi[..., j] << (2 * j) for j in range(8)).to(torch.uint16)
    return lo_u32, hi_u16


def compute_layer_layout(mode: int, n_experts: int, n_ff: int, n_embd: int) -> dict[str, tuple[int, int]]:
    n_codes = 256 if mode == 20 else 64
    meta_bytes = align64(n_embd + n_ff + 3 * (n_codes * kVecDim * 2))
    off = kHeaderBytes + meta_bytes
    layout: dict[str, tuple[int, int]] = {"meta": (kHeaderBytes, meta_bytes)}

    def add(name: str, n_bytes: int) -> None:
        nonlocal off
        layout[name] = (off, n_bytes)
        off += align64(n_bytes)

    if mode == 20:
        gu_c = n_experts * n_ff * (n_embd // 4)
        gu_s = n_experts * n_ff * (n_embd // kGroupSizeWeights) * 2
        dn_c = n_experts * n_embd * (n_ff // 4)
        dn_s = n_experts * n_embd * (n_ff // kGroupSizeWeights) * 2
        add("gate_codes", gu_c); add("gate_sc", gu_s)
        add("up_codes", gu_c);   add("up_sc", gu_s)
        add("down_codes", dn_c); add("down_sc", dn_s)
    else:
        gu_lo = n_experts * n_ff * (n_embd // 8)
        gu_hi = n_experts * n_ff * (n_embd // 32) * 2
        gu_s = n_experts * n_ff * (n_embd // kGroupSizeWeights) * 2
        dn_lo = n_experts * n_embd * (n_ff // 8)
        dn_hi = n_experts * n_embd * (n_ff // 32) * 2
        dn_s = n_experts * n_embd * (n_ff // kGroupSizeWeights) * 2
        add("gate_lo4", gu_lo); add("gate_hi2", gu_hi); add("gate_sc", gu_s)
        add("up_lo4", gu_lo);   add("up_hi2", gu_hi);   add("up_sc", gu_s)
        add("down_lo4", dn_lo); add("down_hi2", dn_hi); add("down_sc", dn_s)

    layout["total"] = (0, off)
    return layout


def detect_pack_geometry(pack_dir: Path) -> dict[str, Any]:
    meta = json.loads((pack_dir / "meta.json").read_text(encoding="utf-8"))
    n_experts = int(meta["experts"])
    n_ff = int(meta.get("ff", meta.get("h")))
    record_bytes = int(meta["record"])
    if "embd" in meta:
        n_embd = int(meta["embd"])
    elif "row_bytes" in meta:
        n_embd = (int(meta["row_bytes"]) // kMxfp4BlockBytes) * kMxfp4BlockElems
    else:
        n_embd = 5120
    if (n_ff % kHadamardBlockSize) != 0 or (n_embd % kHadamardBlockSize) != 0:
        raise ValueError(f"Model dims must be multiples of 64: ff={n_ff}, embd={n_embd}")
    layers = sorted(int(m.group(1)) for p in pack_dir.iterdir() if (m := kHotFileRe.match(p.name)))
    return {
        "model": str(meta.get("model", pack_dir.name)),
        "n_experts": n_experts,
        "n_ff": n_ff,
        "n_embd": n_embd,
        "record_bytes": record_bytes,
        "layers": layers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KISNnoichigeki V6 Universal H64-VQ Self-Drafter Converter")
    parser.add_argument("--src-pack", required=True, help="Source 8KB MXFP4 pack dir (with meta.json & hot-LL.bin)")
    parser.add_argument("--out-dir", required=True, help="Output KISNH64V pack dir")
    parser.add_argument("--prefix", default="h64vq_L", help="Output filename prefix (e.g. h64vq_L)")
    parser.add_argument("--mode", type=int, default=20, choices=[15, 20], help="20=2.00-bit (default), 15=1.50-bit")
    parser.add_argument("--boundary-20", default="", help="Optional comma-separated boundary layers forced to mode=20")
    parser.add_argument("--chunk-experts", type=int, default=kDefaultChunkExperts)
    parser.add_argument("--quiet", action="store_true", help="Silent overnight thermal-clamped mode (GPU<=51C, SSD<=52C)")
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()

    src_dir = Path(args.src_pack)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    geom = detect_pack_geometry(src_dir)

    n_experts = geom["n_experts"]
    n_ff = geom["n_ff"]
    n_embd = geom["n_embd"]
    record_bytes = geom["record_bytes"]
    bnd20 = {int(x) for x in args.boundary_20.split(",") if x.strip()}

    max_gpu_c = 51 if args.quiet else 0
    resume_gpu_c = 46
    max_ssd_c = 52 if args.quiet else 0
    chunk_sleep_s = 1.6 if args.quiet else 0.0
    layer_sleep_s = 6.0 if args.quiet else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp4_lut = torch.tensor(kFp4ValuesHalf, dtype=torch.float32, device=device)
    h64 = make_hadamard(kHadamardBlockSize, device)

    print(
        f"=== KISNnoichigeki V6 Universal Converter | model={geom['model']} | "
        f"layers={len(geom['layers'])} (L{geom['layers'][0]:02d}..L{geom['layers'][-1]:02d}) | "
        f"E={n_experts} FF={n_ff} D={n_embd} | mode={args.mode} | quiet={args.quiet} ===",
        flush=True,
    )

    stats = []
    t_all = time.perf_counter()
    for il in geom["layers"]:
        mode = 20 if (args.mode == 20 or il in bnd20) else 15
        layout = compute_layer_layout(mode, n_experts, n_ff, n_embd)
        total_bytes = layout["total"][1]
        meta_bytes = layout["meta"][1]
        payload_bytes = total_bytes - (kHeaderBytes + meta_bytes)
        final_path = out_dir / f"{args.prefix}{il:02d}.bin"
        tmp_path = out_dir / f"{args.prefix}{il:02d}.bin.tmp"

        if (not args.no_skip) and final_path.exists() and final_path.stat().st_size == total_bytes:
            gib = round(total_bytes / (1024.0 ** 3), 3)
            print(f"  [L{il:02d}] SKIP ({gib:.3f} GiB) -> {final_path.name}", flush=True)
            stats.append({"layer": il, "mode": mode, "gib": gib, "skipped": True})
            continue

        t0 = time.perf_counter()
        n_codes = 256 if mode == 20 else 64
        gen = torch.Generator(device=device).manual_seed(kSeedBase + il * 19)
        signs_in = torch.where(torch.randint(0, 2, (n_embd,), generator=gen, device=device) == 0, 1.0, -1.0)
        signs_mid = torch.where(torch.randint(0, 2, (n_ff,), generator=gen, device=device) == 0, 1.0, -1.0)

        fd_src = os.open(str(src_dir / f"hot-{il:02d}.bin"), os.O_RDONLY)
        try:
            wait_thermal_window(max_gpu_c, resume_gpu_c, max_ssd_c)
            sample_ids = [int(i * n_experts // kDefaultSampleExperts) for i in range(kDefaultSampleExperts)]
            wg_s, wu_s, wd_s = read_experts_gpu(fd_src, sample_ids, n_ff, n_embd, record_bytes, device, fp4_lut)
            cb_g = train_shared_codebook(apply_block_hadamard(wg_s, h64, signs_in), n_codes, gen); del wg_s
            cb_u = train_shared_codebook(apply_block_hadamard(wu_s, h64, signs_in), n_codes, gen); del wu_s
            cb_d = train_shared_codebook(apply_block_hadamard(wd_s, h64, signs_mid), n_codes, gen); del wd_s
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            fd_dst = os.open(str(tmp_path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
            try:
                os.ftruncate(fd_dst, total_bytes)
                hdr = struct.pack(
                    "<8sIIIIIIIQQ12s",
                    kMagicBytes, kFormatVersion, il, mode,
                    n_experts, n_ff, n_embd, kGroupSizeWeights,
                    meta_bytes, payload_bytes, b"\x00" * 12,
                )
                os.pwrite(fd_dst, hdr, 0)
                meta_blob = (
                    signs_in.to(torch.int8).cpu().numpy().tobytes()
                    + signs_mid.to(torch.int8).cpu().numpy().tobytes()
                    + cb_g.to(torch.float16).cpu().numpy().tobytes()
                    + cb_u.to(torch.float16).cpu().numpy().tobytes()
                    + cb_d.to(torch.float16).cpu().numpy().tobytes()
                )
                meta_blob += b"\x00" * (meta_bytes - len(meta_blob))
                os.pwrite(fd_dst, meta_blob, kHeaderBytes)

                y_cos_e0 = 0.0
                w_cos_sum = 0.0
                chunk_e = args.chunk_experts
                n_chunks = (n_experts + chunk_e - 1) // chunk_e
                for c_idx in range(n_chunks):
                    wait_thermal_window(max_gpu_c, resume_gpu_c, max_ssd_c)
                    e0 = c_idx * chunk_e
                    e_ids = list(range(e0, min(n_experts, e0 + chunk_e)))
                    wg, wu, wd = read_experts_gpu(fd_src, e_ids, n_ff, n_embd, record_bytes, device, fp4_lut)
                    wg_r = apply_block_hadamard(wg, h64, signs_in)
                    cg, sg, wg_rq = encode_chunk_2pass(wg_r, cb_g)
                    wu_r = apply_block_hadamard(wu, h64, signs_in)
                    cu, su, wu_rq = encode_chunk_2pass(wu_r, cb_u)
                    wd_r = apply_block_hadamard(wd, h64, signs_mid)
                    cd, sd, wd_rq = encode_chunk_2pass(wd_r, cb_d)

                    w_cos_sum += float((wg_r * wg_rq).sum(dtype=torch.float64).item()) / max(
                        1e-12,
                        math.sqrt(
                            float((wg_r * wg_r).sum(dtype=torch.float64).item())
                            * float((wg_rq * wg_rq).sum(dtype=torch.float64).item())
                        ),
                    )
                    if c_idx == 0:
                        x_test = torch.randn((64, n_embd), generator=gen, device=device)
                        x_test = x_test / torch.sqrt((x_test * x_test).mean(-1, keepdim=True) + 1e-6)
                        x_rot = apply_block_hadamard(x_test, h64, signs_in)
                        y_ref = (F.silu(x_test @ wg[0].T) * (x_test @ wu[0].T)) @ wd[0].T
                        a_q = F.silu(x_rot @ wg_rq[0].T) * (x_rot @ wu_rq[0].T)
                        y_q = apply_block_hadamard(a_q, h64, signs_mid) @ wd_rq[0].T
                        y_cos_e0 = float(
                            (
                                (y_ref.double() * y_q.double()).sum(-1)
                                / (y_ref.double().norm(dim=-1).clamp_min(1e-12) * y_q.double().norm(dim=-1).clamp_min(1e-12))
                            ).mean().item()
                        )
                        min_c = kMinVerifyCosMode20 if mode == 20 else kMinVerifyCosMode15
                        if (not math.isfinite(y_cos_e0)) or y_cos_e0 < min_c:
                            raise RuntimeError(f"L{il:02d} E0 SwiGLU verify FAIL: y_cos={y_cos_e0:.4f} < {min_c}")

                    def write_arr(name: str, tensor: torch.Tensor) -> None:
                        base_off, tot_b = layout[name]
                        per_e = tot_b // n_experts
                        os.pwrite(fd_dst, tensor.contiguous().cpu().numpy().tobytes(), base_off + e0 * per_e)

                    if mode == 20:
                        write_arr("gate_codes", cg); write_arr("gate_sc", sg)
                        write_arr("up_codes", cu);   write_arr("up_sc", su)
                        write_arr("down_codes", cd); write_arr("down_sc", sd)
                    else:
                        glo, ghi = pack_1p50bit_planes(cg)
                        ulo, uhi = pack_1p50bit_planes(cu)
                        dlo, dhi = pack_1p50bit_planes(cd)
                        write_arr("gate_lo4", glo); write_arr("gate_hi2", ghi); write_arr("gate_sc", sg)
                        write_arr("up_lo4", ulo);   write_arr("up_hi2", uhi);   write_arr("up_sc", su)
                        write_arr("down_lo4", dlo); write_arr("down_hi2", dhi); write_arr("down_sc", sd)

                    del wg, wu, wd, wg_r, wu_r, wd_r, cg, sg, wg_rq, cu, su, wu_rq, cd, sd, wd_rq
                    if chunk_sleep_s > 0.0:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        time.sleep(chunk_sleep_s)
            finally:
                os.close(fd_dst)
            os.replace(tmp_path, final_path)
        finally:
            os.close(fd_src)

        if layer_sleep_s > 0.0:
            time.sleep(layer_sleep_s)
        dt = round(time.perf_counter() - t0, 2)
        gib = round(total_bytes / (1024.0 ** 3), 3)
        w_cos = round(w_cos_sum / n_chunks, 4)
        print(
            f"  [L{il:02d}] mode={mode} ({gib:.3f} GiB) | w_cos={w_cos:.4f} | e0_y_cos={y_cos_e0:.4f} | {dt:5.1f}s -> {final_path.name}",
            flush=True,
        )
        stats.append({"layer": il, "mode": mode, "gib": gib, "w_cos": w_cos, "e0_y_cos": round(y_cos_e0, 4), "sec": dt})

    tot_s = round(time.perf_counter() - t_all, 1)
    tot_gib = round(sum(float(x["gib"]) for x in stats), 2)
    (out_dir / "v6_pack_manifest.json").write_text(
        json.dumps({"geometry": geom, "total_gib": tot_gib, "elapsed_s": tot_s, "layers": stats}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"=== V6 CONVERSION COMPLETE: {tot_gib} GiB in {tot_s}s ===", flush=True)


if __name__ == "__main__":
    main()
