#!/usr/bin/env python3
"""Compile verified 'ASCH' v1 Automaton Schedules for all 4 universal target models:
  1. DeepSeek-V4.1-Flash-1214 (DS41-552B) on 1x DGX Spark GB10 (94.5 GiB)
  2. LingSante-3.1-flash (560B MoE) on Orchestra (96 GiB)
  3. Kimi-3.1-Pro (1T / 2.78T MoE) on Orchestra (136 GiB)
  4. NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 1x GB10 (94.5 GiB) & Orchestra (96 GiB)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

kRoot = Path(__file__).resolve().parent
sys.path.insert(0, str(kRoot))
import automaton_scheduler_compiler as asc  # noqa: E402


def build_lingsante_profile(geom_path: Path, out_path: Path) -> Path:
    rows = json.loads(geom_path.read_text(encoding="utf-8"))
    layers = []
    gaps = []
    for idx, r in enumerate(rows):
        is_mla = bool(r.get("is_mla", False))
        # Every-8th Full MLA layer gives ~1.6ms non-MoE gap window + high Rank-64 lift
        gaps.append(1.6 if is_mla else 0.35)
        layers.append({
            "layer": idx,
            "orig_layer": int(r["layer"]),
            "eff_rank": float(r["eff_rank"]),
            "bias_std": float(r["bias_std"]),
            "is_mla": is_mla,
            "neural_gain_pt": 22.0 if is_mla else 8.0,
        })
    prof = {
        "model": "LingSante-3.1-flash (560B MoE)",
        "n_layers": len(rows),
        "n_experts": 512,
        "top_k": 8,
        "expert_bytes": 16 * 1024 * 1024,
        "non_moe_gap_ms_per_layer": gaps,
        "layers": layers,
    }
    out_path.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def build_nemochonk_profile(out_path: Path) -> Path:
    # NemoChonk-Flash-422B-A24B: 92 sublayers = 40 Gated DeltaProduct + 12 DSA + 4 Dense + 36 MoE
    # 56 non-MoE sublayers sit between the 36 MoE layers -> ~1.55 non-MoE sublayers/MoE (~2.4 ms explicit I/O gap!)
    n_moe = 36
    layers = []
    gaps = []
    for il in range(n_moe):
        # Early layers (0..4) + late boundary layers (32..35) have wider routing entropy; mid layers tighter
        if il <= 4 or il >= 33:
            eff_rank = 255.0 - 2.0 * min(il, 35 - il)
        elif 14 <= il <= 24:
            eff_rank = 195.0
        else:
            eff_rank = 222.0
        # Every 3rd MoE layer sits behind a DSA sparse-attention block (~3.2 ms gap vs 1.8 ms GDP gap)
        is_dsa_gap = (il % 3 == 2)
        gaps.append(3.2 if is_dsa_gap else 1.8)
        layers.append({
            "layer": il,
            "eff_rank": eff_rank,
            "is_dsa_gap": is_dsa_gap,
            "neural_gain_pt": 21.0 if is_dsa_gap else 12.0,
        })
    prof = {
        "model": "NemoChonk-Flash-422B-A24B (Mistral 5 Flash)",
        "n_layers": n_moe,
        "n_experts": 512,
        "top_k": 10,
        "expert_bytes": 15 * 1024 * 1024,  # native MXFP4 routed expert (~14.2-15 MiB)
        "non_moe_gap_ms_per_layer": gaps,
        "layers": layers,
    }
    out_path.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def build_kimi_profile(out_path: Path) -> Path:
    # Anchored to measured 92-layer disjoint held-out concentration from Orchestra Kimi evaluator:
    # BOOST: L01-L23 (L01:212, L14:180, L15:169, L17:162, L01-L15 avg 158)
    # SHRINK: L41-L92 + L12 (L12 Top64=95.4%, L45:65, L83:67, L37:68, L42:69, L41-L70 avg 80)
    # LV69 Lookahead priority: L02(+26.7pt), L49(+26.7pt), L42(+25.0pt), L57(+23.3pt), L92(+23.3pt), L05(+23.3pt)
    n_moe = 92
    exact_slots = {0: 212, 13: 180, 14: 169, 16: 162, 11: 66, 44: 65, 82: 67, 36: 68, 41: 69}
    lv69_gains = {1: 26.7, 48: 26.7, 41: 25.0, 56: 23.3, 91: 23.3, 4: 23.3}
    layers = []
    for il in range(n_moe):
        if il in exact_slots:
            rec = exact_slots[il]
        elif il <= 14:
            rec = 158
        elif il <= 22:
            rec = 132
        elif il <= 39:
            rec = 104
        elif il <= 69:
            rec = 80
        else:
            rec = 82
        layers.append({
            "layer": il,
            "rec_vram_slots_at_9089": rec,
            "neural_gain_pt": lv69_gains.get(il, 10.0),
        })
    prof = {
        "model": "Kimi-3.1-Pro (92-Layer MoE)",
        "n_layers": n_moe,
        "n_experts": 896,
        "top_k": 8,
        "expert_bytes": 15500000,  # ~14.8 MiB V8MB slot
        "non_moe_gap_ms_per_layer": [0.4] * n_moe,
        "layers": layers,
    }
    out_path.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    prof_dir = kRoot / "model_profiles"
    out_root = kRoot / "asch_compiled"
    prof_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    gb10_hw = kRoot / "automaton_hw_profile_v70_gb10.json"
    # Orchestra 8xV100 + 1x3090 + 4-way NVMe RAID0 hardware profile (~12.0 GiB/s RAID0, sm_86/sm_70)
    orch_hw = prof_dir / "hw_profile_orchestra_raid0.json"
    orch_hw.write_text(json.dumps({
        "gpu_name": "Orchestra 8xV100 + RTX 3090",
        "sm": "sm_86",
        "sm_count": 82,
        "lossless_verified": 1,
        "max_abs_err": 1.5e-8,
        "nvme_bw_gibs": 11.8,
        "wrap_gap_ms": 14.0,
        "fused_bw_ctas8_gibs": 420.0,
        "fused_bw_ctas16_gibs": 540.0,
        "fused_bw_m2_gibs": 480.0,
        "fused_bw_m3_gibs": 190.0,
        "fused_bw_m4_gibs": 120.0,
        "best_fused_ctas": 16,
        "best_fused_max_m": 4,
        "best_miss_batch_exps": 4,
    }, indent=2), encoding="utf-8")

    ls_prof = build_lingsante_profile(kRoot / "lingsante_router_geometry.json", prof_dir / "lingsante_31_flash_profile.json")
    nc_prof = build_nemochonk_profile(prof_dir / "nemochonk_flash_422b_profile.json")
    km_prof = build_kimi_profile(prof_dir / "kimi_31_pro_profile.json")

    targets = [
        ("ds41_gb10", gb10_hw, kRoot / "ds41_per_layer_allocation.json", 94.5, True),
        ("nemochonk_gb10", gb10_hw, nc_prof, 94.5, True),
        ("lingsante_orchestra", orch_hw, ls_prof, 96.0, True),
        ("kimi_orchestra", orch_hw, km_prof, 136.0, True),
    ]
    summary_all = {}
    for name, hw_p, mod_p, gib, lv69 in targets:
        plan = asc.compile_schedule(hw_p, mod_p, gib, out_root / name, has_lv69_heads=lv69)
        summary_all[name] = {
            "model": plan["model"],
            "gpu": plan["gpu_name"],
            "cache_gib": gib,
            "binary_bytes": plan["binary_bytes"],
            "fused_max_m": plan["kernel_dispatch"]["fused_max_m"],
            "fused_ctas": plan["kernel_dispatch"]["fused_ctas_per_exp"],
            "total_slots": plan["summary"]["total_slots"],
            "n_boost": len(plan["summary"]["boost_layers"]),
            "n_shrink": len(plan["summary"]["shrink_layers"]),
            "wrap_pf_k": plan["summary"]["wrap_pf_k"],
            "lv69_wrap": plan["summary"]["use_lv69_on_wrap"],
            "n_async_gaps": len(plan["summary"]["async_gap_layers"]),
        }
        print(f"[OK] {name:20s} -> {plan['binary_bytes']:4d}B | fused_m={plan['kernel_dispatch']['fused_max_m']} ctas={plan['kernel_dispatch']['fused_ctas_per_exp']:2d} | slots={plan['summary']['total_slots']:4d} | BOOST={len(plan['summary']['boost_layers']):2d} SHRINK={len(plan['summary']['shrink_layers']):2d} | wrap_k={plan['summary']['wrap_pf_k']} lv69_wrap={str(plan['summary']['use_lv69_on_wrap']):5s} async_gaps={len(plan['summary']['async_gap_layers'])}")
    (out_root / "all_4_models_summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
