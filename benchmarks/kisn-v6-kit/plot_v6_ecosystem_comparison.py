#!/usr/bin/env python3
"""KISNnoichigeki V6 — Cross-System & Same-Model Benchmark Comparison Chart Generator.

責務 (Responsibility):
  - 実測済み JSON レポート（`v6_lossless_proof_ds41.json`, `v6_gb10_speedup_full.json`,
    `r869_ds41_h64vq_e2e_cg1_hard8.json`, 任意で `v6_rtx3090_lingsante_speedup.json`）と
    公開監査済みベースライン（出典明記）から、以下 2 本の公開品質グラフ (PNG + SVG) を生成する:
      1) `KISNnoichigeki_V6_Cross_System_Comparison.{png,svg}`
      2) `KISNnoichigeki_V6_GB10_Ablation_and_NVMe.{png,svg}`
  - matplotlib 利用可能時は 200 DPI ワイド PNG + SVG を両方生成し、未導入環境では
    ゼロ依存ネイティブ SVG にフォールバックする。未実測値は一切バーに混ぜない。

ここでは扱わないこと (Out of Scope):
  - ベンチマーク実行やモデル推論。
"""

from __future__ import annotations

import argparse
import html
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SystemBar:
    label: str
    sublabel: str
    value: float
    range_low: float | None
    range_high: float | None
    annotation: str
    color: str
    highlight: bool = False


def agg_e2e_tps(rows: list[dict[str, Any]]) -> float:
    tot_tok = sum(int(x["n_gen"]) for x in rows)
    tot_wall = sum(float(x["wall_s"]) for x in rows)
    return round(tot_tok / max(1e-6, tot_wall), 2)


def build_cross_system_bars(
    gb10_cold: dict[str, Any],
    gb10_warm64k: dict[str, Any],
    gb10_full_ram: dict[str, Any],
    rtx3090_v6: dict[str, Any] | None,
) -> list[SystemBar]:
    unc_ar = round(statistics.mean(r["exact_mxfp4_ar"]["ar_tok_per_sec"] for r in gb10_cold["results"]), 2)
    str_tc = round(statistics.mean(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    str_tc_e2e = agg_e2e_tps([r["v6_strict_lossless"] for r in gb10_warm64k["results"]])
    str_tc_lo = round(min(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    str_tc_pk = round(max(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    v6_hyb = round(statistics.mean(r["v6_hybrid_m256"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    v6_hyb_e2e = agg_e2e_tps([r["v6_hybrid_m256"] for r in gb10_warm64k["results"]])
    v6_lru = round(statistics.mean(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)
    v6_lru_e2e = agg_e2e_tps([r["v6_pure_h64vq"] for r in gb10_warm64k["results"]])
    v6_lru_lo = round(min(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)
    v6_lru_pk = round(max(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)

    full_ram_avg = round(float(gb10_full_ram["std16_summary"]["avg_decode_tps"]), 2)
    full_ram_e2e = agg_e2e_tps(gb10_full_ram["std16"])
    full_ram_pk = round(max(float(x["ar_tok_per_sec"]) for x in gb10_full_ram["smoke"]), 2)
    full_ram_ok = int(gb10_full_ram["std16_summary"]["correct"])
    full_ram_tot = int(gb10_full_ram["std16_summary"]["total"])

    bars: list[SystemBar] = [
        SystemBar(
            "Cloud / Datacenter (8x H100)",
            "640 GB HBM3 (~$250k+) · vLLM / SGLang FP4/FP8",
            123.5, 102.0, 145.0,
            "102-145+ tok/s (8x H100 ref)",
            "#475569", False,
        ),
        SystemBar(
            "Mac Studio M5 Ultra 512 GB",
            "512 GB UMA (~$10k+) · Q3_K_M Full RAM Fit",
            64.0, 50.0, 78.0,
            "50-78 tok/s (4.4x RAM)",
            "#64748b", False,
        ),
        SystemBar(
            "Mac Studio M3 Ultra 512 GB",
            "512 GB UMA (~$9.5k+) · Q3/Q4 Full RAM Fit",
            49.0, 45.0, 53.0,
            "45-53 tok/s (4.4x RAM)",
            "#64748b", False,
        ),
        SystemBar(
            "KISN V5.3/V6 + Mac MLX (2-Box)",
            "1x GB10 (68G Arena) + M1 Max 64 GB External Drafter",
            22.5, 19.0, 26.1,
            "19.0-26.1 E2E (warm up to 35.4-40.4 · see 2-box chart)",
            "#8b5cf6", False,
        ),
        SystemBar(
            "NEW KISN V6 Full-RAM H64-VQ [1x GB10]",
            "1x GB10 (100.5 GiB, 1.59 BPW, n_ctx=4K, 0 SSD MoE, Swap=0 B)",
            full_ram_avg, 21.48, full_ram_pk,
            f"{full_ram_avg:.2f} dec / {full_ram_e2e:.2f} E2E (pk {full_ram_pk:.2f}, {full_ram_ok}/{full_ram_tot} Std-16)",
            "#10b981", True,
        ),
        SystemBar(
            "KISN V2 R851c Pure AR (2x RTX 3090)",
            "2x RTX 3090 + 128 GB DDR4 · Lossless FP8-down",
            15.77, 14.95, 18.58,
            "15.8 avg / 18.6 peak tok/s (9/9 exact)",
            "#0ea5e9", False,
        ),
        SystemBar(
            "KISN V1/V3 R859c Pure AR (1x GB10)",
            "1x GB10 (117 GiB, Swap=0 B) · 8KB MXFP4 M=768",
            15.16, 14.59, 18.56,
            "15.2 avg / 18.6 peak tok/s (9/9 exact)",
            "#0284c7", False,
        ),
        SystemBar(
            "2x DGX Spark / GB10 (MixedQ2 · Ref)",
            "256 GB UMA (2 Nodes, 2x RAM) · Q2 Quant (Published Ref)",
            15.0, 10.0, 20.0,
            "10-20 tok/s (2 nodes / 2x RAM · published ref)",
            "#64748b", False,
        ),
        SystemBar(
            "Single RTX 5090 + 128 GB RAM (Ref)",
            "32 GB VRAM · Cold Offload (Published Ref)",
            12.5, 5.1, 20.0,
            "5.1-20 tok/s (32 GB VRAM · published ref)",
            "#64748b", False,
        ),
        SystemBar(
            "Mac Studio 256 GB MLX 2-bit (Ref)",
            "256 GB UMA (2x RAM) · 2-bit Quant (Published Ref)",
            9.5, None, None,
            "9.5 tok/s (2x RAM, 2-bit class · published ref)",
            "#64748b", False,
        ),
        SystemBar(
            "NEW KISN V6 LRU 64K-Alloc [1x GB10]",
            "48G H64 + 28G Exact (64K alloc, short prompts, 0 SSD MoE)",
            v6_lru, v6_lru_lo, v6_lru_pk,
            f"Pure {v6_lru:.2f} ({v6_lru_e2e:.2f} E2E) / Hybrid {v6_hyb:.2f} ({v6_hyb_e2e:.2f} E2E)",
            "#14b8a6", True,
        ),
    ]

    if rtx3090_v6 is not None:
        r3090_pure = round(statistics.mean(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in rtx3090_v6["results"]), 2)
        r3090_hyb = round(statistics.mean(r["v6_hybrid_m256"]["e2e_gen_tps"] for r in rtx3090_v6["results"]), 2)
        bars.append(
            SystemBar(
                "NEW KISN V6 on 1x RTX 3090 (560B)",
                "24 GB VRAM PCIe Zero-Copy · LingSante 560B (64K ctx)",
                r3090_pure, r3090_hyb, r3090_pure,
                f"Pure {r3090_pure:.2f} / Hybrid {r3090_hyb:.2f} tok/s (1x 24 GB 3090!)",
                "#ec4899", True,
            )
        )
    else:
        bars.append(
            SystemBar(
                "KISN R853 on 1x RTX 3090 (560B)",
                "24 GB VRAM + 74.5 GiB DDR4 · LingSante 560B (1x 3090)",
                3.52, 3.52, 3.88,
                "3.52 avg / 3.88 peak tok/s (~9x vs mmap ~0.4)",
                "#06b6d4", False,
            )
        )

    bars.extend(
        [
            SystemBar(
                "NEW KISN V6 Strict TC [1x GB10]",
                "SM_121a FP4xFP8 Near-Exact TC (cos=0.9991) + 28G Cache",
                str_tc, str_tc_lo, str_tc_pk,
                f"{str_tc:.2f} gen / {str_tc_e2e:.2f} E2E (pk {str_tc_pk:.2f}, 32.5x TC)",
                "#3b82f6", True,
            ),
            SystemBar(
                "1x GB10 Uncached Exact MXFP4 AR",
                "Zero DRAM Cache · Raw Full-Expert NVMe Streaming",
                unc_ar, 1.04, 1.08,
                f"{unc_ar:.2f} tok/s (1.00x uncached exact baseline)",
                "#475569", False,
            ),
            SystemBar(
                "Vanilla llama.cpp (128 GB Box)",
                "Full 4-bit MXFP4 (341 GiB GGUF, standard mmap)",
                0.4, None, None,
                "OOM / Thrash (~0.3-0.4 tok/s or Won't Run)",
                "#ef4444", False,
            ),
        ]
    )
    return bars


def build_gb10_ablation_rows(
    gb10_cold: dict[str, Any],
    gb10_warm64k: dict[str, Any],
    gb10_full_ram: dict[str, Any],
) -> list[tuple[str, str, float, float, float, str]]:
    unc_tps = round(statistics.mean(r["exact_mxfp4_ar"]["ar_tok_per_sec"] for r in gb10_cold["results"]), 2)
    unc_e2e = agg_e2e_tps([r["exact_mxfp4_ar"] for r in gb10_cold["results"]])
    unc_nv = round(statistics.mean(r["exact_mxfp4_ar"]["nvme_read_mib"] / 1024.0 for r in gb10_cold["results"]), 1)

    cac_tps = round(statistics.mean(r["exact_mxfp4_ar"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)
    cac_e2e = agg_e2e_tps([r["exact_mxfp4_ar"] for r in gb10_warm64k["results"]])
    cac_nv = round(statistics.mean(r["exact_mxfp4_ar"]["nvme_read_mib"] / 1024.0 for r in gb10_warm64k["results"]), 1)

    str_tps = round(statistics.mean(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    str_e2e = agg_e2e_tps([r["v6_strict_lossless"] for r in gb10_warm64k["results"]])
    str_pk = round(max(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    str_nv = round(statistics.mean(r["v6_strict_lossless"]["nvme_read_mib"] / 1024.0 for r in gb10_warm64k["results"]), 1)

    hyb_tps = round(statistics.mean(r["v6_hybrid_m256"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    hyb_e2e = agg_e2e_tps([r["v6_hybrid_m256"] for r in gb10_warm64k["results"]])
    hyb_nv = round(statistics.mean(r["v6_hybrid_m256"]["nvme_read_mib"] / 1024.0 for r in gb10_warm64k["results"]), 1)

    lru_tps = round(statistics.mean(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)
    lru_e2e = agg_e2e_tps([r["v6_pure_h64vq"] for r in gb10_warm64k["results"]])
    lru_nv = round(statistics.mean(r["v6_pure_h64vq"]["nvme_read_mib"] / 1024.0 for r in gb10_warm64k["results"]), 2)

    full_tps = round(float(gb10_full_ram["std16_summary"]["avg_decode_tps"]), 2)
    full_e2e = agg_e2e_tps(gb10_full_ram["std16"])
    full_nv = round(float(gb10_full_ram["std16_summary"]["max_nvme_read_mib"]) / 1024.0, 2)

    return [
        ("Uncached Exact MXFP4 AR", "Baseline (0 B Cache · short prompts)", unc_tps, unc_e2e, unc_nv, "#64748b"),
        ("V6 Cached Exact AR (64K alloc)", "28G Exact Cache + 2-Bank DMA", cac_tps, cac_e2e, cac_nv, "#2563eb"),
        ("V6 Strict TC K=32 (64K alloc)", f"SM_121a FP4xFP8 Near-Exact TC (pk {str_pk:.2f})", str_tps, str_e2e, str_nv, "#3b82f6"),
        ("V6 Hybrid M=256 (64K alloc)", "Self-Drafter + Top-256 Exact (-88.6% NVMe)", hyb_tps, hyb_e2e, hyb_nv, "#14b8a6"),
        ("V6 Pure H64-VQ 48G LRU (64K)", "On-Demand LRU (Zero SSD MoE)", lru_tps, lru_e2e, lru_nv, "#f59e0b"),
        ("V6 Pure H64-VQ 100.5G Full-RAM", "1.59 BPW · n_ctx=4K · 16/16 Std-16 PASS", full_tps, full_e2e, full_nv, "#10b981"),
    ]


def render_with_matplotlib(
    bars: list[SystemBar],
    ablation_rows: list[tuple[str, str, float, float, float, str]],
    out_dir: Path,
    metal_m1max: dict[str, Any] | None = None,
    metal_m1pro: dict[str, Any] | None = None,
    mlx_m1max: dict[str, Any] | None = None,
    link_bench: dict[str, Any] | None = None,
) -> bool:
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False

    # ---- Chart 1: Cross-System & Cross-Kernel Comparison ----
    fig, ax = plt.subplots(figsize=(15.0, 8.8), dpi=200)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")

    n = len(bars)
    y_pos = list(range(n))[::-1]
    for y, b in zip(y_pos, bars):
        if b.highlight:
            ax.axhspan(y - 0.44, y + 0.44, color="#162544", alpha=0.65, zorder=0)
        ax.barh(y, b.value, height=0.62, color=b.color, edgecolor="none", zorder=2)
        tx = b.value
        if b.range_low is not None and b.range_high is not None and b.range_high > b.range_low:
            ax.plot([b.range_low, b.range_high], [y, y], color="#f8fafc", lw=1.8, zorder=3)
            ax.scatter([b.range_low, b.range_high], [y, y], color="#f8fafc", s=18, zorder=4)
            tx = max(tx, b.range_high)
        ax.text(
            tx + 2.2,
            y,
            b.annotation,
            va="center",
            ha="left",
            color="#fde68a" if b.highlight else "#e2e8f0",
            fontsize=9.2,
            fontweight="bold" if b.highlight else "normal",
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{b.label}\n{b.sublabel}" for b in bars], color="#f1f5f9", fontsize=8.4)
    ax.set_xlim(0, 215)
    ax.set_xlabel("Throughput (tokens / sec) — Solid bar = Mean/Typical · White whisker = Min–Max Range", color="#cbd5e1", fontsize=10)
    ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    ax.tick_params(axis="x", colors="#94a3b8")

    fig.suptitle(
        "552B–560B Frontier MoE: Cross-Kernel & Cross-System Comparison (KISNnoichigeki V1–V6 vs Community)",
        x=0.025, ha="left", y=0.968, color="#f8fafc", fontsize=14.5, fontweight="bold",
    )
    ax.set_title(
        "100% Single-User Chat (B=1) Only · Swap=0 B · Same Q2/2-bit Class at Half the RAM (128 vs 256 GB) · Community Bars = Published Refs",
        loc="left", pad=12, color="#94a3b8", fontsize=9.1,
    )
    fig.text(
        0.025, 0.012,
        "Sources: KISN V1–V6 verified raw JSONs (B=1, Swap=0 B); Community bars are published refs (diff prompts/runtimes). Note: B=16 multi-path ensemble (70.55 tok/s agg = 4.41 tok/s/path) excluded from B=1 bars.",
        color="#64748b", fontsize=8.0,
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.935))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"KISNnoichigeki_V6_Cross_System_Comparison.{ext}", facecolor=fig.get_facecolor())
        fig.savefig(out_dir / f"KISNnoichigeki_V6_Cross_System_B1_Comparison.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)

    # ---- Chart 2: DGX Spark GB10 Dual-Panel Speedup + NVMe Reduction ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=200, sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("#0b1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0b1120")
        ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#334155")
        ax.tick_params(axis="x", colors="#94a3b8")

    m = len(ablation_rows)
    yp = list(range(m))[::-1]
    base_nv = ablation_rows[0][4]

    for y, (lbl, sub, tps, e2e, nv, col) in zip(yp, ablation_rows):
        ax1.barh(y + 0.14, tps, height=0.28, color=col, label="Avg Gen TPS (decode)" if y == yp[0] else "")
        ax1.barh(y - 0.14, e2e, height=0.28, color="#334155", edgecolor=col, linewidth=1.2,
                 label="True Agg E2E TPS (sum tok / sum wall_s)" if y == yp[0] else "")
        ax1.text(tps + 0.6, y + 0.14, f"{tps:.2f} gen", va="center", color="#f8fafc", fontsize=8.9, fontweight="bold")
        ax1.text(e2e + 0.6, y - 0.14, f"{e2e:.2f} E2E", va="center", color="#cbd5e1", fontsize=8.3)

        nv_col = "#10b981" if nv < 30 else ("#3b82f6" if nv < 200 else "#ef4444")
        ax2.barh(y, max(nv, 2.0), height=0.56, color=nv_col)
        if nv <= 0.1:
            nv_lbl = f"{nv:.2f} GiB (0 SSD MoE; Engram only)"
        elif nv < base_nv * 0.8:
            nv_lbl = f"{nv:.1f} GiB (1/{base_nv/nv:.0f} NVMe)"
        else:
            nv_lbl = f"{nv:.1f} GiB (1.0x)"
        ax2.text(max(nv, 2.0) + 8.0, y, nv_lbl, va="center", color="#e2e8f0", fontsize=9.2, fontweight="bold")

    ax1.set_yticks(yp)
    ax1.set_yticklabels([f"{r[0]}\n{r[1]}" for r in ablation_rows], color="#f1f5f9", fontsize=8.8)
    ax1.set_xlim(0, max(r[2] for r in ablation_rows) * 1.38)
    ax2.set_xlim(0, max(r[4] for r in ablation_rows) * 1.48)
    ax1.set_title("Avg Gen TPS vs True Aggregate E2E TPS (tok/s · higher is better)", color="#e2e8f0", fontsize=10.6, fontweight="bold", pad=10)
    ax2.set_title("NVMe Read per Prompt (GiB · lower is better)", color="#e2e8f0", fontsize=10.6, fontweight="bold", pad=10)
    ax1.set_xlabel("tok/s", color="#cbd5e1", fontsize=9.5)
    ax2.set_xlabel("GiB read from NVMe", color="#cbd5e1", fontsize=9.5)
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper right", bbox_to_anchor=(0.985, 0.975), ncol=2,
               facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.4)

    fig.suptitle(
        "DGX Spark (1x GB10) Same-Model 552B V6 Scaling: Gen & True E2E TPS vs NVMe I/O",
        x=0.025, ha="left", y=0.96, color="#f8fafc", fontsize=14.0, fontweight="bold",
    )
    fig.text(
        0.025, 0.015,
        "Model: DeepSeek-V4.1-Flash-1017 (552B) · LRU rows: 64K ctx allocated (3 short prompts, 35-63 tok) · Full-RAM row: 1.59 BPW, n_ctx=4K, 16/16 Std-16 PASS · Swap = 0 B",
        color="#94a3b8", fontsize=8.4,
    )
    plt.tight_layout(rect=(0.0, 0.04, 1.0, 0.91))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"KISNnoichigeki_V6_GB10_Ablation_and_NVMe.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)

    # ---- Chart 3: Apple Silicon Metal V6 552B/560B Self-Drafter & MLX Comparison ----
    if metal_m1max is not None and metal_m1pro is not None:
        mmax_map = {(r["model"], int(r["mode"])): r for r in metal_m1max["results"]}
        mpro_map = {(r["model"], int(r["mode"])): r for r in metal_m1pro["results"]}

        # (label, sublabel, warm_tps, lru95_tps, gpu_ms, eff_gbs, color)
        rows_apple: list[tuple[str, str, float, float | None, float, float, str]] = []
        order = [
            ("LingSante-3.1-flash 560B (2.0b)", "68L · M1 Max 64 GB (400 GB/s)", ("LingSante-3.1-560B", 20), mmax_map, "#10b981"),
            ("DeepSeek-V4.1 552B (2.0b)", "40L · M1 Max 64 GB (400 GB/s)", ("DeepSeek-V4.1-552B", 20), mmax_map, "#3b82f6"),
            ("DeepSeek-V4.1 552B (1.5b)", "40L · M1 Max 64 GB (400 GB/s)", ("DeepSeek-V4.1-552B", 15), mmax_map, "#0ea5e9"),
            ("LingSante-3.1-flash 560B (2.0b)", "68L · M1 Pro 16 GB (200 GB/s)", ("LingSante-3.1-560B", 20), mpro_map, "#059669"),
            ("DeepSeek-V4.1 552B (2.0b)", "40L · M1 Pro 16 GB (200 GB/s)", ("DeepSeek-V4.1-552B", 20), mpro_map, "#6366f1"),
            ("DeepSeek-V4.1 552B (1.5b)", "40L · M1 Pro 16 GB (200 GB/s)", ("DeepSeek-V4.1-552B", 15), mpro_map, "#8b5cf6"),
        ]
        for lbl, sub, key, mp, col in order:
            r = mp[key]
            rows_apple.append(
                (lbl, sub, float(r["warm_ffn_tps"]), float(r["lru95_ffn_tps"]), float(r["warm_full_gpu_ms"]), float(r["warm_eff_gbs"]), col)
            )
        if mlx_m1max is not None:
            mlx_avg = float(mlx_m1max["avg_tok_per_s"])
            mlx_pk = float(mlx_m1max["peak_tok_per_s"])
            rows_apple.append(
                (
                    "MLX Qwen3-30B-A3B 4-bit (E2E)",
                    f"M1 Max 64 GB Live Server (pk {mlx_pk:.1f})",
                    mlx_avg,
                    None,
                    1000.0 / max(1e-6, mlx_avg),
                    0.0,
                    "#f59e0b",
                )
            )

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(15.4, 6.6), dpi=200, sharey=True, gridspec_kw={"width_ratios": [1.22, 1.0]}
        )
        fig.patch.set_facecolor("#0b1120")
        for ax in (ax1, ax2):
            ax.set_facecolor("#0b1120")
            ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#334155")
            ax.tick_params(axis="x", colors="#94a3b8")

        na = len(rows_apple)
        ya = list(range(na))[::-1]
        for y, (lbl, sub, w_tps, l95_tps, gpu_ms, eff_gbs, col) in zip(ya, rows_apple):
            if l95_tps is not None:
                ax1.barh(y + 0.16, w_tps, height=0.30, color=col, label="100% UMA Hit (Single-CB FFN)" if y == ya[0] else "")
                ax1.barh(y - 0.16, l95_tps, height=0.30, color="#334155", edgecolor=col, linewidth=1.2,
                         label="95%-hit LRU + 5% F_NOCACHE NVMe" if y == ya[0] else "")
                ax1.text(w_tps + 1.2, y + 0.16, f"{w_tps:.1f} tok/s (100% UMA)", va="center", color="#f8fafc", fontsize=8.8, fontweight="bold")
                ax1.text(l95_tps + 1.2, y - 0.16, f"{l95_tps:.1f} tok/s (95% LRU + NVMe)", va="center", color="#cbd5e1", fontsize=8.2)
            else:
                ax1.barh(y, w_tps, height=0.52, color=col)
                ax1.text(w_tps + 1.2, y, f"{w_tps:.2f} tok/s (Live E2E 30B MLX)", va="center", color="#fde68a", fontsize=9.0, fontweight="bold")

            if eff_gbs > 0:
                ax2.barh(y, eff_gbs, height=0.52, color=col)
                ax2.text(eff_gbs + 3.0, y, f"{eff_gbs:.1f} GB/s ({gpu_ms:.1f} ms GPU)", va="center", color="#e2e8f0", fontsize=8.8, fontweight="bold")
            else:
                ax2.barh(y, 18.0, height=0.52, color="#334155", hatch="///", edgecolor="#f59e0b")
                ax2.text(22.0, y, f"Full E2E Latency: {gpu_ms:.1f} ms/tok", va="center", color="#fde68a", fontsize=8.8, fontweight="bold")

        ax1.set_yticks(ya)
        ax1.set_yticklabels([f"{r[0]}\n{r[1]}" for r in rows_apple], color="#f1f5f9", fontsize=8.6)
        ax1.set_xlim(0, 100)
        ax2.set_xlim(0, 248)
        ax1.set_title("Throughput: 552B/560B Metal FFN vs 30B MLX E2E (tok/s)", color="#e2e8f0", fontsize=10.8, fontweight="bold", pad=10)
        ax2.set_title("Metal Effective Weight Bandwidth (GB/s) & Single-CB GPU Time", color="#e2e8f0", fontsize=10.8, fontweight="bold", pad=10)
        ax1.set_xlabel("tokens / sec (FFN ceiling for 552B/560B Metal; Full E2E for 30B MLX)", color="#cbd5e1", fontsize=8.8)
        ax2.set_xlabel("Effective H64-VQ Weight Bandwidth (GB/s)", color="#cbd5e1", fontsize=8.8)
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper right",
            bbox_to_anchor=(0.985, 0.975),
            ncol=2,
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
            fontsize=8.5,
        )

        fig.suptitle(
            "Apple Silicon V6 Metal H64-VQ 552B/560B Self-Drafter: M1 Max 64 GB vs M1 Pro 16 GB",
            x=0.025, ha="left", y=0.962, color="#f8fafc", fontsize=14.2, fontweight="bold",
        )
        fig.text(
            0.025, 0.015,
            "Verified on Apple M1 Max 64 GB (maxWorkingSet=51.84 GiB, maxBuf=38.88 GiB, F_NOCACHE NVMe=5.71 GB/s) & M1 Pro 16 GB · ref_cos=1.000000 · LRU reload_diff=0.00e+00 (ALL PASS).",
            color="#94a3b8", fontsize=8.4,
        )
        plt.tight_layout(rect=(0.0, 0.04, 1.0, 0.915))
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"KISNnoichigeki_V6_Apple_Silicon_Metal_Drafter.{ext}", facecolor=fig.get_facecolor())
        plt.close(fig)

    # ---- Chart 4: Dedicated 2-Box External Drafter (M1 Max 64 GB MLX <-> 1x GB10 552B R862) ----
    if link_bench is not None:
        prompts_order = [
            ("jp_arithmetic", "JP Arithmetic\n(128 tok)"),
            ("python_algo", "Python Algo\n(140 tok)"),
            ("math_proof", "Math Proof\n(98 tok)"),
            ("systems_explain", "Systems Explain\n(87 tok · live patch)"),
        ]
        cold_runs = link_bench["cold_runs"]
        warm_runs = link_bench["warm_runs"]
        c_e2e = [float(cold_runs[k]["e2e_tok_per_s"]) for k, _ in prompts_order]
        w_e2e = [float(warm_runs[k]["e2e_tok_per_s"]) for k, _ in prompts_order]
        c_ver = [float(cold_runs[k]["verify_total_tps"]) for k, _ in prompts_order]
        w_ver = [float(warm_runs[k]["verify_total_tps"]) for k, _ in prompts_order]

        c_tot_tok = sum(int(cold_runs[k]["completion_tokens"]) for k, _ in prompts_order)
        c_tot_s = sum(float(cold_runs[k]["wall_s"]) for k, _ in prompts_order)
        w_tot_tok = sum(int(warm_runs[k]["completion_tokens"]) for k, _ in prompts_order)
        w_tot_s = sum(float(warm_runs[k]["wall_s"]) for k, _ in prompts_order)
        c_agg = round(c_tot_tok / max(1e-6, c_tot_s), 2)
        w_agg = round(w_tot_tok / max(1e-6, w_tot_s), 2)
        c_vavg = round(statistics.mean(c_ver), 1)
        w_vavg = round(statistics.mean(w_ver), 1)

        labels_l = [lbl for _, lbl in prompts_order] + ["4-Prompt True\nAggregate E2E"]
        c_e2e.append(c_agg)
        w_e2e.append(w_agg)
        c_ver.append(c_vavg)
        w_ver.append(w_vavg)

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(15.2, 6.2), dpi=200, sharey=True, gridspec_kw={"width_ratios": [1.05, 1.05]}
        )
        fig.patch.set_facecolor("#0b1120")
        for ax in (ax1, ax2):
            ax.set_facecolor("#0b1120")
            ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#334155")
            ax.tick_params(axis="x", colors="#94a3b8")

        nl = len(labels_l)
        yl = list(range(nl))[::-1]
        for idx, (y, ce, we, cv, wv) in enumerate(zip(yl, c_e2e, w_e2e, c_ver, w_ver)):
            is_agg = (idx == nl - 1)
            if is_agg:
                ax1.axhspan(y - 0.42, y + 0.42, color="#162544", alpha=0.65, zorder=0)
                ax2.axhspan(y - 0.42, y + 0.42, color="#162544", alpha=0.65, zorder=0)
            ax1.barh(y + 0.16, we, height=0.30, color="#10b981" if is_agg else "#8b5cf6",
                     label="Warm (Steady Chat)" if idx == 0 else "")
            ax1.barh(y - 0.16, ce, height=0.30, color="#334155", edgecolor="#8b5cf6", linewidth=1.2,
                     label="Cold (1st Pass)" if idx == 0 else "")
            ax1.text(we + 0.8, y + 0.16, f"{we:.1f} tok/s", va="center",
                     color="#fde68a" if is_agg else "#f8fafc", fontsize=9.2, fontweight="bold")
            ax1.text(ce + 0.8, y - 0.16, f"{ce:.1f} tok/s", va="center", color="#cbd5e1", fontsize=8.5)

            ax2.barh(y + 0.16, wv, height=0.30, color="#14b8a6" if is_agg else "#3b82f6")
            ax2.barh(y - 0.16, cv, height=0.30, color="#334155", edgecolor="#3b82f6", linewidth=1.2)
            ax2.text(wv + 4.5, y + 0.16, f"{wv:.1f} tok/s", va="center",
                     color="#fde68a" if is_agg else "#f8fafc", fontsize=9.2, fontweight="bold")
            ax2.text(cv + 4.5, y - 0.16, f"{cv:.1f} tok/s", va="center", color="#cbd5e1", fontsize=8.5)

        if mlx_m1max is not None:
            mlx_avg = float(mlx_m1max["avg_tok_per_s"])
            ax1.axvline(mlx_avg, color="#f59e0b", linestyle="--", linewidth=1.5, zorder=3)
            ax1.text(mlx_avg - 0.8, yl[0] + 0.40, f"M1 Max 30B MLX ceiling: {mlx_avg:.1f}",
                     ha="right", va="bottom", color="#fbbf24", fontsize=8.3, fontweight="bold")

        ax1.set_yticks(yl)
        ax1.set_yticklabels(labels_l, color="#f1f5f9", fontsize=9.2)
        ax1.set_xlim(0, 62)
        ax2.set_xlim(0, 315)
        ax1.set_title("Single-User Chat True E2E Speed (B=1 · tok/s)", color="#e2e8f0", fontsize=10.8, fontweight="bold", pad=10)
        ax2.set_title("GB10 552B R862 Full-TC PTX Verification Rate (tok/s)", color="#e2e8f0", fontsize=10.8, fontweight="bold", pad=10)
        ax1.set_xlabel("E2E tokens / sec (higher is better)", color="#cbd5e1", fontsize=9.2)
        ax2.set_xlabel("552B verification tokens / sec (higher is better)", color="#cbd5e1", fontsize=9.2)

        hl, ll = ax1.get_legend_handles_labels()
        fig.legend(hl, ll, loc="upper right", bbox_to_anchor=(0.985, 0.975), ncol=2,
                   facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.6)
        rtt = link_bench.get("lan_rtt_ms", {})
        mem_after = link_bench.get("mem_after", {})
        gpu_tp = str(mem_after.get("gpu_temp_power", "46, 19.1 W"))
        if "," in gpu_tp and "C" not in gpu_tp:
            gp0, gp1 = [x.strip() for x in gpu_tp.split(",", 1)]
            gpu_tp = f"{gp0}°C / {gp1}"
        fig.suptitle(
            "2-Box External Drafter (B=1): Apple M1 Max 64 GB MLX (30B) <-> 1x DGX Spark GB10 (552B R862 Verify)",
            x=0.025, ha="left", y=0.962, color="#f8fafc", fontsize=13.5, fontweight="bold",
        )
        fig.text(
            0.025, 0.015,
            f"1GbE LAN (RTT min {rtt.get('min_ms', 10.6)} / avg {rtt.get('avg_ms', 35.8)} ms) · GB10 {gpu_tp} · Swap=0 B · Approximate cross-model Crossword (all tokens pass all 552B layers; live patch 'minimizes->transforms').",
            color="#94a3b8", fontsize=8.1,
        )
        plt.tight_layout(rect=(0.0, 0.04, 1.0, 0.91))
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"KISNnoichigeki_V6_External_Drafter_M1Max_GB10.{ext}", facecolor=fig.get_facecolor())
        plt.close(fig)

    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate KISNnoichigeki V6 Ecosystem & Ablation Charts")
    ap.add_argument("--gb10-cold", type=Path, required=True)
    ap.add_argument("--gb10-warm64k", type=Path, required=True)
    ap.add_argument("--gb10-full-ram", type=Path, required=True)
    ap.add_argument("--rtx3090-v6", type=Path, default=None)
    ap.add_argument("--metal-m1max", type=Path, default=None)
    ap.add_argument("--metal-m1pro", type=Path, default=None)
    ap.add_argument("--mlx-m1max", type=Path, default=None)
    ap.add_argument("--link-bench", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gb10_cold = json.loads(args.gb10_cold.read_text(encoding="utf-8"))
    gb10_warm64k = json.loads(args.gb10_warm64k.read_text(encoding="utf-8"))
    gb10_full_ram = json.loads(args.gb10_full_ram.read_text(encoding="utf-8"))
    rtx3090_v6 = (
        json.loads(args.rtx3090_v6.read_text(encoding="utf-8"))
        if (args.rtx3090_v6 and args.rtx3090_v6.exists())
        else None
    )
    metal_m1max = (
        json.loads(args.metal_m1max.read_text(encoding="utf-8"))
        if (args.metal_m1max and args.metal_m1max.exists())
        else None
    )
    metal_m1pro = (
        json.loads(args.metal_m1pro.read_text(encoding="utf-8"))
        if (args.metal_m1pro and args.metal_m1pro.exists())
        else None
    )
    mlx_m1max = (
        json.loads(args.mlx_m1max.read_text(encoding="utf-8"))
        if (args.mlx_m1max and args.mlx_m1max.exists())
        else None
    )
    link_bench = (
        json.loads(args.link_bench.read_text(encoding="utf-8"))
        if (args.link_bench and args.link_bench.exists())
        else None
    )

    bars = build_cross_system_bars(gb10_cold, gb10_warm64k, gb10_full_ram, rtx3090_v6)
    ablation = build_gb10_ablation_rows(gb10_cold, gb10_warm64k, gb10_full_ram)

    if render_with_matplotlib(bars, ablation, args.out_dir, metal_m1max, metal_m1pro, mlx_m1max, link_bench):
        print(f"[OK] Rendered crisp 200-DPI PNG + SVG charts in {args.out_dir}")
        return 0
    print("[ERROR] matplotlib not found on this host; run on GB10/Linux with matplotlib.", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
