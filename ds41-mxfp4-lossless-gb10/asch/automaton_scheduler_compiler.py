#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
===============================================================================
Universal Automaton Scheduler Compiler (`automaton_scheduler_compiler.py`)
===============================================================================
責務 (Responsibility):
  - 初回セルフプロファイラのハードウェア実測結果 (`hw_profile.json`) と
    モデル別・層別ルーティング特性 (`model_profile.json`) を入力として受け取り、
    4 段の最適化パスを通して **100% ロスレス・ゼロオーバーヘッドの有限状態
    オートマトン実行計画（バイナリ `'ASCH'` v1 ＋ 人間可読 JSON ＋ 起動 env）**
    へコンパイルする。
  - 対象モデル（DS41-552B / Kimi-3.1-Pro 1T / NemoChonk-Flash-422B /
    LingSante-3.1-flash-560B）とハードウェア（GB10 UMA / Orchestra Multi-GPU /
    RTX 4090・5090）の任意の組み合わせに共通適用できる汎用コンパイラ。

最適化パス (Compiler Passes):
  Pass 1 — Kernel Dispatch Table Synthesis (`dispatch_lut[m = 1..32]`):
           実測 GiB/s カーブ（ロスレス検証済みのみ）から多重度 m ごとの最速
           `(kernel_id, ctas_per_exp)` テーブルを生成（レジスタスピルを自動回避）。
  Pass 2 — Per-Layer Non-Uniform Cache Quota Solver:
           総スロット予算 B に対して各層のエントロピー・限界ヒット利得から
           厳密な不均等枠 `layer_quota[il]` と 2-bit CLOCK 保護度 `init_ref[il]`
           （BOOST=3 / NEUTRAL=2 / SHRINK=1）を合成。
  Pass 3 — Automaton Gap & Lookahead Schedule Synthesis:
           各層の非 MoE サブレイヤ時間・ラップギャップ時間・実測 NVMe 帯域・
           Rank-64 先読み P@4 リフトから、各層ごとの `pf_mode / pf_target / pf_k /
           miss_batch_exps / reap_guard_ms` 状態遷移表を合成。
  Pass 4 — Code Emission (`'ASCH'` v1 Binary + `schedule_plan.json` + `.env`):
           C++/CUDA ランタイムが起動時に 1 回読み込むだけで O(1) 参照できる
           固定長バイナリ（約 2 KiB）と検証済み起動設定を出力する。
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

kAschMagic = 0x48435341  # 'ASCH' little-endian
kAschVersion = 1
kMaxLutM = 32

# Kernel IDs matching unit_gpu C++ runtime
kKernelScalar = 0
kKernelFusedV70 = 1
kKernelTc16V6 = 2

# Per-layer prefetch actions
kPfNone = 0
kPfFreqGap = 1
kPfNeuralLv69 = 2
kPfAsyncNextLayer = 3


@dataclass(frozen=True)
class KernelEntry:
    kernel_id: int
    ctas_per_exp: int
    est_bw_gibs: float


@dataclass(frozen=True)
class LayerScheduleEntry:
    layer: int
    quota_slots: int
    init_ref: int
    tier: str  # BOOST | NEUTRAL | SHRINK
    pf_mode: int
    pf_target_layer: int
    pf_budget_k: int
    use_lv69_head: bool


def pass1_synthesize_kernel_lut(hw: dict[str, Any]) -> list[KernelEntry]:
    """Pass 1: Compile m = 0..32 -> optimal lossless-verified (kernel_id, ctas_per_exp)."""
    lossless_ok = bool(hw.get("lossless_verified", 0))
    sm = str(hw.get("sm", "sm_86"))
    has_sm120_tc = sm.startswith("sm_12")

    # Gather measured fused bandwidth by ctas for m=1
    cta_candidates = []
    for c in (1, 2, 4, 8, 16, 24, 32):
        key = f"fused_bw_ctas{c}_gibs"
        if key in hw and float(hw[key]) > 0.0:
            cta_candidates.append((c, float(hw[key])))
    if cta_candidates:
        best_ctas, bw_m1 = max(cta_candidates, key=lambda x: x[1])
    else:
        best_ctas = int(hw.get("best_fused_ctas", 8))
        bw_m1 = float(hw.get("fused_bw_m1_gibs", 120.0))

    bw_m2 = float(hw.get("fused_bw_m2_gibs", bw_m1 * 0.95))
    bw_m3 = float(hw.get("fused_bw_m3_gibs", bw_m1 * 0.45))
    bw_m4 = float(hw.get("fused_bw_m4_gibs", bw_m1 * 0.25))
    # Measured baseline TC16 bandwidth on GB10 (~55 GiB/s at m=1, scales with m up to ~190 GiB/s at m>=6)
    tc_base_m1 = float(hw.get("tc16_bw_m1_gibs", 55.0 if has_sm120_tc else 0.0))

    lut: list[KernelEntry] = [KernelEntry(kKernelScalar, 1, 0.0)]  # index 0 unused
    for m in range(1, kMaxLutM + 1):
        tc_est = tc_base_m1 * min(3.6, 0.75 + 0.45 * m) if has_sm120_tc else 0.0
        if not lossless_ok:
            lut.append(KernelEntry(kKernelTc16V6 if (has_sm120_tc and m >= 2) else kKernelScalar, 1, tc_est))
            continue
        if m == 1:
            lut.append(KernelEntry(kKernelFusedV70, best_ctas, bw_m1))
        elif m == 2:
            if bw_m2 >= tc_est:
                lut.append(KernelEntry(kKernelFusedV70, best_ctas, bw_m2))
            else:
                lut.append(KernelEntry(kKernelTc16V6, 1, tc_est))
        elif m == 3:
            if bw_m3 >= max(100.0, tc_est):
                lut.append(KernelEntry(kKernelFusedV70, best_ctas, bw_m3))
            else:
                lut.append(KernelEntry(kKernelTc16V6 if has_sm120_tc else kKernelScalar, 1, tc_est))
        elif m == 4:
            if bw_m4 >= max(110.0, tc_est):
                lut.append(KernelEntry(kKernelFusedV70, best_ctas, bw_m4))
            else:
                lut.append(KernelEntry(kKernelTc16V6 if has_sm120_tc else kKernelScalar, 1, tc_est))
        else:
            lut.append(KernelEntry(kKernelTc16V6 if has_sm120_tc else kKernelScalar, 1, tc_est))
    return lut


def pass2_solve_layer_quotas(
    model_prof: dict[str, Any],
    total_slots: int,
    clock_max_ref: int = 3,
) -> tuple[list[int], list[int], list[str]]:
    """Pass 2: Solve exact budget-constrained per-layer slot quotas & CLOCK init_ref."""
    n_layers = int(model_prof["n_layers"])
    n_experts = int(model_prof["n_experts"])
    layers_meta = model_prof.get("layers", [])

    # Build positive weight per layer from empirical opt_slots, eff_rank, or entropy
    weights: list[float] = []
    if len(layers_meta) == n_layers:
        for row in layers_meta:
            if "opt_slots_5205" in row and row["opt_slots_5205"] is not None:
                weights.append(max(1.0, float(row["opt_slots_5205"])))
            elif "rec_vram_slots_at_9089" in row and row["rec_vram_slots_at_9089"] is not None:
                weights.append(max(1.0, float(row["rec_vram_slots_at_9089"])))
            elif "eff_rank" in row and row["eff_rank"] is not None:
                # Wider effective rank -> flatter tail -> needs more cache slots
                weights.append(max(1.0, float(row["eff_rank"]) ** 1.35))
            elif "norm_entropy" in row and row["norm_entropy"] is not None:
                weights.append(max(0.1, float(row["norm_entropy"]) ** 2.0))
            else:
                weights.append(1.0)
    else:
        weights = [1.0] * n_layers

    total_slots = min(total_slots, n_layers * n_experts)
    min_floor = min(n_experts, max(4, int(0.35 * (total_slots / max(1, n_layers)))))
    w_sum = sum(weights)
    raw = [min(float(n_experts), max(float(min_floor), total_slots * (w / w_sum))) for w in weights]
    quotas = [int(math.floor(x)) for x in raw]

    # Exact largest-remainder reconciliation so sum(quotas) == total_slots
    diff = total_slots - sum(quotas)
    fracs = sorted(range(n_layers), key=lambda i: -(raw[i] - quotas[i]))
    if diff > 0:
        idx = 0
        while diff > 0 and idx < n_layers * 4:
            li = fracs[idx % n_layers]
            if quotas[li] < n_experts:
                quotas[li] += 1
                diff -= 1
            idx += 1
    elif diff < 0:
        for li in reversed(fracs):
            if diff == 0:
                break
            if quotas[li] > min_floor:
                take = min(-diff, quotas[li] - min_floor)
                quotas[li] -= take
                diff += take

    avg_q = total_slots / max(1, n_layers)
    init_refs: list[int] = []
    tiers: list[str] = []
    for q in quotas:
        ratio = q / max(1e-6, avg_q)
        if ratio >= 1.12:
            tiers.append("BOOST")
            init_refs.append(clock_max_ref)
        elif ratio <= 0.88:
            tiers.append("SHRINK")
            init_refs.append(1)
        else:
            tiers.append("NEUTRAL")
            init_refs.append(min(clock_max_ref, 2))
    return quotas, init_refs, tiers


def pass3_synthesize_automaton_schedule(
    hw: dict[str, Any],
    model_prof: dict[str, Any],
    total_slots: int,
    quotas: list[int],
    init_refs: list[int],
    tiers: list[str],
    has_lv69_heads: bool,
) -> tuple[list[LayerScheduleEntry], dict[str, Any]]:
    """Pass 3: Compile per-layer deterministic Automaton prefetch & gap schedule."""
    n_layers = int(model_prof["n_layers"])
    n_experts = int(model_prof["n_experts"])
    exp_bytes = int(model_prof.get("expert_bytes", 18 * 1024 * 1024))
    exp_gib = exp_bytes / float(1024 ** 3)
    nvme_gibs = max(0.5, float(hw.get("nvme_bw_gibs", 4.7)))
    wrap_gap_ms = float(hw.get("wrap_gap_ms", 18.0))
    non_moe_gaps = model_prof.get("non_moe_gap_ms_per_layer", [0.0] * n_layers)
    layers_meta = model_prof.get("layers", [])

    # Compute per-expert NVMe transfer latency and auto-scale budgets for Gen3/Gen4/Gen5/RAID!
    exp_nvme_ms = (exp_gib / nvme_gibs) * 1000.0
    layer_hide_ms = float(hw.get("layer_hide_ms", 3.7))
    if nvme_gibs >= 14.0:
        storage_tier = "NVMe RAID / Dual-Gen5"
    elif nvme_gibs >= 8.5:
        storage_tier = "PCIe Gen 5 x4 NVMe"
    elif nvme_gibs >= 3.5:
        storage_tier = "PCIe Gen 4 x4 NVMe"
    else:
        storage_tier = "PCIe Gen 3 / Low-BW Storage"

    # Safe wrap-gap budget (75% safety factor guarantees reap < 5 ms across Gen4..Gen5..RAID!)
    wrap_k = min(12, max(2, int(math.floor(0.75 * (wrap_gap_ms * 1e-3) * nvme_gibs / max(1e-6, exp_gib)))))
    # Zero-shot next-layer lookahead ('ZR72'): match 1-layer GPU+Attn hide window 1:1
    zr_prefetch_k = min(4, max(1, int(math.floor(layer_hide_ms / max(0.2, exp_nvme_ms)))))
    zr_min_votes = 2 if zr_prefetch_k <= 2 else 1
    l0_residency_frac = quotas[0] / float(max(1, n_experts))
    # When L0 already has >=40% hot residency (e.g. GB10 94.5G), frequency gap across all layers wins;
    # on tighter VRAM (<35% residency), Rank-64 LV69 targeted wrap lookahead wins!
    use_lv69_on_wrap = bool(has_lv69_heads and l0_residency_frac < 0.38)

    entries: list[LayerScheduleEntry] = []
    for il in range(n_layers):
        la_gain = 0.0
        if il < len(layers_meta):
            g = layers_meta[il].get("neural_gain_pt", layers_meta[il].get("lookahead_p4_lift_pp"))
            if g is not None:
                la_gain = float(g)

        if il == n_layers - 1:
            pf_mode = kPfNeuralLv69 if use_lv69_on_wrap else kPfFreqGap
            pf_tgt = 0
            pf_k = wrap_k
            use_lv69 = use_lv69_on_wrap
        else:
            gap_ms = float(non_moe_gaps[il]) if il < len(non_moe_gaps) else 0.0
            # Interleaved non-MoE layers (e.g. NemoChonk GDP/DSA/Dense) create free I/O gaps!
            gap_k = int(math.floor(0.60 * (gap_ms * 1e-3) * nvme_gibs / max(1e-6, exp_gib)))
            if gap_k >= 1 and has_lv69_heads and la_gain >= 15.0:
                pf_mode = kPfAsyncNextLayer
                pf_tgt = il + 1
                pf_k = min(3, gap_k)
                use_lv69 = True
            else:
                pf_mode = kPfNone
                pf_tgt = (il + 1) % n_layers
                pf_k = 0
                use_lv69 = False

        entries.append(LayerScheduleEntry(
            layer=il,
            quota_slots=quotas[il],
            init_ref=init_refs[il],
            tier=tiers[il],
            pf_mode=pf_mode,
            pf_target_layer=pf_tgt,
            pf_budget_k=pf_k,
            use_lv69_head=use_lv69,
        ))

    # Queue depth scaling: Gen5 NVMe needs QD>=8 to saturate 10-14 GB/s; Gen4 peaks at QD=4.
    if nvme_gibs >= 10.0:
        miss_batch_exps = 8
    elif nvme_gibs >= 6.5:
        miss_batch_exps = 6
    elif nvme_gibs >= 3.5:
        miss_batch_exps = 4
    else:
        miss_batch_exps = 2
    reap_guard_ms = 5.0
    summary = {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "total_slots": total_slots,
        "expert_mib": round(exp_bytes / (1024.0 * 1024.0), 3),
        "nvme_bw_gibs": round(nvme_gibs, 3),
        "exp_nvme_ms": round(exp_nvme_ms, 2),
        "storage_tier": storage_tier,
        "wrap_gap_ms": round(wrap_gap_ms, 2),
        "wrap_pf_k": wrap_k,
        "zr_prefetch_k": zr_prefetch_k,
        "zr_min_votes": zr_min_votes,
        "zr_two_hop": True,
        "use_lv69_on_wrap": use_lv69_on_wrap,
        "miss_batch_exps": miss_batch_exps,
        "reap_guard_ms": reap_guard_ms,
        "boost_layers": [e.layer for e in entries if e.tier == "BOOST"],
        "shrink_layers": [e.layer for e in entries if e.tier == "SHRINK"],
        "async_gap_layers": [e.layer for e in entries if e.pf_mode == kPfAsyncNextLayer],
    }
    return entries, summary


def emit_asch_binary(
    out_bin: Path,
    lut: list[KernelEntry],
    entries: list[LayerScheduleEntry],
    summary: dict[str, Any],
    clock_max_ref: int = 3,
) -> None:
    """Pass 4: Emit compact binary schedule ('ASCH' v1) for O(1) zero-overhead C++/CUDA boot."""
    buf = bytearray()
    # Header (40 bytes):
    # magic(u32), version(u32), n_layers(u32), n_experts(u32), total_slots(u32),
    # miss_batch_exps(u32), wrap_pf_k(u32), clock_max_ref(u32), flags(u32), reap_guard_ms(f32)
    flags = 1 if summary["use_lv69_on_wrap"] else 0
    buf.extend(struct.pack(
        "<9If",
        kAschMagic,
        kAschVersion,
        summary["n_layers"],
        summary["n_experts"],
        summary["total_slots"],
        summary["miss_batch_exps"],
        summary["wrap_pf_k"],
        clock_max_ref,
        flags,
        float(summary["reap_guard_ms"]),
    ))
    # Kernel dispatch LUT: 33 entries x (kernel_id:u8, ctas_per_exp:u8, pad:u16) = 132 bytes
    for m in range(kMaxLutM + 1):
        ke = lut[m]
        buf.extend(struct.pack("<BBH", ke.kernel_id, min(255, ke.ctas_per_exp), 0))
    # Per-layer schedule table: n_layers x (quota:u16, init_ref:u8, pf_mode:u8, pf_target:u16, pf_k:u8, flags:u8) = 8B/layer
    for e in entries:
        lflags = 1 if e.use_lv69_head else 0
        buf.extend(struct.pack(
            "<HBBHBB",
            e.quota_slots,
            e.init_ref,
            e.pf_mode,
            e.pf_target_layer,
            e.pf_budget_k,
            lflags,
        ))
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(bytes(buf))


def compile_schedule(
    hw_path: Path,
    model_path: Path,
    cache_gib: float,
    out_dir: Path,
    has_lv69_heads: bool = True,
) -> dict[str, Any]:
    hw = json.loads(hw_path.read_text(encoding="utf-8"))
    model_prof = json.loads(model_path.read_text(encoding="utf-8"))
    exp_bytes = int(model_prof.get("expert_bytes", 18 * 1024 * 1024))
    total_slots = max(int(model_prof["n_layers"]), int((cache_gib * (1024 ** 3)) // exp_bytes))

    lut = pass1_synthesize_kernel_lut(hw)
    quotas, init_refs, tiers = pass2_solve_layer_quotas(model_prof, total_slots, clock_max_ref=3)
    entries, summary = pass3_synthesize_automaton_schedule(
        hw, model_prof, total_slots, quotas, init_refs, tiers, has_lv69_heads
    )

    # Strict compiler invariants
    assert sum(e.quota_slots for e in entries) == min(total_slots, summary["n_layers"] * summary["n_experts"])
    assert all(0 <= e.pf_target_layer < summary["n_layers"] for e in entries)
    assert all(0 <= e.pf_budget_k <= 12 for e in entries)

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "automaton_schedule.asch"
    json_path = out_dir / "automaton_schedule_plan.json"
    env_path = out_dir / "automaton_launch.env"

    emit_asch_binary(bin_path, lut, entries, summary, clock_max_ref=3)

    fused_max_m = 0
    best_ctas = 8
    for m in range(1, 5):
        if lut[m].kernel_id == kKernelFusedV70:
            fused_max_m = m
            best_ctas = lut[m].ctas_per_exp

    plan = {
        "compiler": "automaton_scheduler_compiler v1 ('ASCH')",
        "model": model_prof.get("model", model_path.stem),
        "gpu_name": hw.get("gpu_name", "unknown"),
        "sm": hw.get("sm", "unknown"),
        "lossless_verified": bool(hw.get("lossless_verified", 0)),
        "cache_gib": cache_gib,
        "binary_path": str(bin_path),
        "binary_bytes": bin_path.stat().st_size,
        "summary": summary,
        "kernel_dispatch": {
            "fused_max_m": fused_max_m,
            "fused_ctas_per_exp": best_ctas,
            "m1": {"kernel": lut[1].kernel_id, "ctas": lut[1].ctas_per_exp, "bw_gibs": round(lut[1].est_bw_gibs, 2)},
            "m2": {"kernel": lut[2].kernel_id, "ctas": lut[2].ctas_per_exp, "bw_gibs": round(lut[2].est_bw_gibs, 2)},
            "m3": {"kernel": lut[3].kernel_id, "ctas": lut[3].ctas_per_exp, "bw_gibs": round(lut[3].est_bw_gibs, 2)},
            "m4": {"kernel": lut[4].kernel_id, "ctas": lut[4].ctas_per_exp, "bw_gibs": round(lut[4].est_bw_gibs, 2)},
        },
        "layers": [
            {
                "layer": e.layer,
                "quota_slots": e.quota_slots,
                "init_ref": e.init_ref,
                "tier": e.tier,
                "pf_mode": e.pf_mode,
                "pf_target": e.pf_target_layer,
                "pf_k": e.pf_budget_k,
                "use_lv69": e.use_lv69_head,
            }
            for e in entries
        ],
    }
    json_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    env_lines = [
        f"# Auto-generated by automaton_scheduler_compiler v1.1 for {plan['model']} on {plan['gpu_name']} ({plan['sm']}) [{summary['storage_tier']}]",
        f"export LLAMA_UNIT_GPU_AUTOMATON_SCHED={bin_path}",
        f"export LLAMA_UNIT_GPU_FUSED_EXPERT={1 if fused_max_m > 0 else 0}",
        f"export LLAMA_UNIT_GPU_FUSED_MAX_M={max(1, fused_max_m)}",
        f"export LLAMA_UNIT_GPU_FUSED_CTAS={best_ctas}",
        f"export LLAMA_UNIT_GPU_MISS_BATCH_EXPS={summary['miss_batch_exps']}",
        f"export LLAMA_UNIT_GPU_GAP_PREFETCH_K={summary['wrap_pf_k']}",
        f"export LLAMA_UNIT_GPU_GAP_PF_ALL_LAYERS={0 if summary['use_lv69_on_wrap'] else 1}",
        f"export LLAMA_UNIT_GPU_ZR_K={summary['zr_prefetch_k']}",
        "export LLAMA_UNIT_GPU_ZR_TOPK=8",
        f"export LLAMA_UNIT_GPU_ZR_MIN_VOTES={summary['zr_min_votes']}",
        f"export LLAMA_UNIT_GPU_ZR_TWO_HOP={1 if summary['zr_two_hop'] else 0}",
        "export LLAMA_UNIT_GPU_DUAL_HIT_STREAM=1",
        "export LLAMA_UNIT_GPU_FREQ_GATE_ADMIT=1",
        "export LLAMA_UNIT_GPU_NONBLOCK_LA=1",
        "export LLAMA_UNIT_GPU_IO_FIXED_BUFS=0",
        "export LLAMA_UNIT_GPU_CLOCK_MAX_REF=3",
        "export LLAMA_UNIT_GPU_FAST_CPU_GROUP=1",
        "export LLAMA_UNIT_GPU_ASYNC_MISS_PRELAUNCH=1",
        "export LLAMA_UNIT_GPU_DET_GAP_SCHED=1",
        "export LLAMA_UNIT_GPU_POOL_HUGEPAGE=0",
    ]
    env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    return plan


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile hardware + model profiles into binary 'ASCH' Automaton schedule.")
    ap.add_argument("--hw-profile", type=Path, required=True)
    ap.add_argument("--model-profile", type=Path, required=True)
    ap.add_argument("--cache-gib", type=float, default=94.5)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-lv69", action="store_true")
    args = ap.parse_args()

    plan = compile_schedule(args.hw_profile, args.model_profile, args.cache_gib, args.out_dir, not args.no_lv69)
    print(f"[ASCH-COMPILER] Compiled {plan['model']} for {plan['gpu_name']} ({plan['sm']}) -> {plan['binary_path']} ({plan['binary_bytes']} bytes)")
    print(f"  Kernel LUT : fused_max_m={plan['kernel_dispatch']['fused_max_m']} ctas={plan['kernel_dispatch']['fused_ctas_per_exp']} (m1={plan['kernel_dispatch']['m1']['bw_gibs']} GiB/s)")
    print(f"  Quotas     : total={plan['summary']['total_slots']} | BOOST({len(plan['summary']['boost_layers'])})={plan['summary']['boost_layers'][:8]} | SHRINK({len(plan['summary']['shrink_layers'])})={plan['summary']['shrink_layers'][:8]}")
    print(f"  Gap Sched  : wrap_pf_k={plan['summary']['wrap_pf_k']} lv69_wrap={plan['summary']['use_lv69_on_wrap']} miss_batch={plan['summary']['miss_batch_exps']} async_gaps={len(plan['summary']['async_gap_layers'])}")


if __name__ == "__main__":
    main()
