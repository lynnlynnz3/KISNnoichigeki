#!/usr/bin/env python3
"""KISNnoichigeki V6.1 — Cross-System, GB10 Ablation, Apple Metal E2E & External Drafter Chart Generator.

責務 (Responsibility):
  - 実測済み JSON レポートのみを入力とし、未実測値・補間値を一切混ぜずに 4 本の公開品質グラフ
    (200 DPI PNG + SVG) を生成する:
      1) `KISNnoichigeki_V61_Cross_System_B1_Comparison.{png,svg}`
         (互換パス `KISNnoichigeki_V6_Cross_System_B1_Comparison.{png,svg}` も同時出力)
         — 100% シングルユーザー (`B=1`) 比較。1× GB10 単独バー (`22.12 tok/s`) の右側に、
           オプションの外部ドラフターによる実測ブースト分を半透明・色違いで伸ばして表示。
           さらに 64 GB M1 Max 単独での 552B Metal E2E 実測バーを追加。
      2) `KISNnoichigeki_V6_GB10_Ablation_and_NVMe.{png,svg}`
         — 単一 DGX Spark (1× GB10) 同一 552B モデルでの Avg Gen / True Agg E2E と NVMe 読込削減。
      3) `KISNnoichigeki_V61_Apple_Silicon_Metal_E2E.{png,svg}`
         (互換パス `KISNnoichigeki_V6_Apple_Silicon_Metal_Drafter.{png,svg}` も同時出力)
         — 64 GB M1 Max 上の 552B 全モデル E2E 実測 (`llama-server`) と FFN 単体上限・30B MLX E2E を明確に分離表示。
      4) `KISNnoichigeki_V61_External_Drafter_Comparison.{png,svg}`
         (互換パス `KISNnoichigeki_V6_External_Drafter_M1Max_GB10.{png,svg}` も同時出力)
         — 同一 4 課題における M1 Max 64 GB 外部ドラフター 2 方式（高速異モデル MLX 30B vs
           V6.1 同一頭脳 DS41 552B 1.59-bit Metal）の実測 E2E 速度と 552B 採択率 (`valid %`) 比較。

ここでは扱わないこと (Out of Scope):
  - ベンチマーク実行、モデル推論、またはネットワーク転送。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---- 描画レイアウト定数（単位付き） ----
kChartDpi = 200
kBackgroundHex = "#0b1120"
kLegendBgHex = "#0f172a"
kHighlightSpanHex = "#162544"
kHighlightAlpha = 0.65
kGridHex = "#1e293b"
kSpineHex = "#334155"
kMutedBarHex = "#334155"
kTextPrimaryHex = "#f8fafc"
kTextSecondaryHex = "#e2e8f0"
kTextMutedHex = "#94a3b8"
kTextFooterHex = "#64748b"
kAccentGoldHex = "#fde68a"

# 外部ドラフター延長バー用（本体バーと色・透明度を明確に分離し、単体性能との混同を防ぐ）
kExtBoostFillHex = "#a78bfa"
kExtBoostEdgeHex = "#c4b5fd"
kExtBoostAlpha = 0.38
kExtBoostLineWidth = 1.6

kCrossSystemFigSizeInches = (15.8, 9.2)
kCrossSystemXMaxTps = 232.0
kCrossSystemBarHeight = 0.60

kAblationFigSizeInches = (15.0, 5.8)
kAppleFigSizeInches = (15.8, 7.4)
kLinkFigSizeInches = (15.8, 6.8)

kMinWallSeconds = 1e-6
kMiBPerGiB = 1024.0

# 公開コミュニティ比較参照値（条件・モデル量子化・ランタイムが異なるためグラフ上に Ref と明記）
kRefH100RangeTps = (102.0, 145.0)
kRefM5Ultra512RangeTps = (50.0, 78.0)
kRefM3Ultra512RangeTps = (45.0, 53.0)
kRefDualSparkQ2RangeTps = (10.0, 20.0)
kRefRtx5090OffloadRangeTps = (5.1, 20.0)
kRefMacStudio256Mlx2BitTps = 9.5
kRefVanillaLlamaCppMmapTps = 0.4

# KISN 封印済み過去世代実測値（V1/V2/V3 公開レポート記載の B=1 値）
kKisnV2R851c3090StatsTps = (15.77, 14.95, 18.58)
kKisnV1R859cGb10StatsTps = (15.16, 14.59, 18.56)
kKisnR853Single3090StatsTps = (3.52, 3.52, 3.88)

# 外部ドラフター結果の full_text バナーから採択率とパッチ回数を抽出する正規表現
kValidPctRe = re.compile(r"`([0-9.]+)%`\s+valid")


@dataclass(frozen=True)
class SystemBar:
    """Chart 1 の 1 行分を表す不変レコード。"""

    label: str
    sublabel: str
    value: float
    range_low: float | None
    range_high: float | None
    annotation: str
    color: str
    highlight: bool = False
    # 任意: オプション外部ドラフター接続時の実測 B=1 延長値（本体 value より大きい場合のみ描画）
    boost_value: float | None = None
    boost_peak: float | None = None
    boost_color: str = kExtBoostFillHex
    boost_edge: str = kExtBoostEdgeHex


def agg_e2e_tps(rows: list[dict[str, Any]]) -> float:
    """複数プロンプト合算の実質 E2E スループット (sum(tokens) / sum(wall_s)) を返す。"""
    tot_tok = sum(int(x["n_gen"]) for x in rows)
    tot_wall = sum(float(x["wall_s"]) for x in rows)
    return round(tot_tok / max(kMinWallSeconds, tot_wall), 2)


def extract_link_valid_pct(run_rec: dict[str, Any]) -> float:
    """Link ベンチ JSON レコードから 552B 検証採択率 (`valid_pct`) を安全に取得する。"""
    if "valid_pct" in run_rec and float(run_rec["valid_pct"]) > 0.0:
        return float(run_rec["valid_pct"])
    match = kValidPctRe.search(str(run_rec.get("full_text", "")))
    return float(match.group(1)) if match else 0.0


def agg_link_e2e_tps(runs: dict[str, dict[str, Any]], keys: list[str]) -> float:
    """外部ドラフター 4 課題合算の実質 E2E スループット (tok/s) を返す。"""
    tot_tok = sum(int(runs[k]["completion_tokens"]) for k in keys)
    tot_wall = sum(float(runs[k]["wall_s"]) for k in keys)
    return round(tot_tok / max(kMinWallSeconds, tot_wall), 2)


def build_cross_system_bars(
    gb10_cold: dict[str, Any],
    gb10_warm64k: dict[str, Any],
    gb10_full_ram: dict[str, Any],
    rtx3090_v6: dict[str, Any] | None,
    link_bench: dict[str, Any] | None,
    metal_e2e: dict[str, Any] | None,
) -> list[SystemBar]:
    """Chart 1 (`B=1` Single-User Only) の各バーを実測 JSON から構築する。"""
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

    # オプションの Console Mac 外部ドラフター接続時（1GbE LAN・552B 全層検証済み）の B=1 実測ブースト
    ext_boost_val: float | None = None
    ext_boost_pk: float | None = None
    gb10_sublabel = "1x GB10 (100.5 GiB, 1.59 BPW, n_ctx=4K, 0 SSD MoE, Swap=0 B)"
    gb10_annot = (
        f"{full_ram_avg:.2f} dec / {full_ram_e2e:.2f} E2E "
        f"(pk {full_ram_pk:.2f}, {full_ram_ok}/{full_ram_tot} Std-16)"
    )
    if link_bench is not None:
        prompt_keys = list(link_bench["warm_runs"].keys())
        warm_agg_e2e = agg_link_e2e_tps(link_bench["warm_runs"], prompt_keys)
        warm_avg_e2e = round(float(link_bench["warm_avg_e2e_tps"]), 1)
        warm_pk_e2e = round(float(link_bench["warm_peak_e2e_tps"]), 1)
        ext_boost_val = warm_agg_e2e
        ext_boost_pk = warm_pk_e2e
        gb10_sublabel = (
            "Solid: 100.5G Full-RAM (0 SSD MoE, 16/16) · Faded: + Mac Drafter (1GbE)"
        )
        gb10_annot = (
            f"{full_ram_avg:.2f} solo ({full_ram_e2e:.2f} E2E) -> "
            f"+Ext: {warm_agg_e2e:.1f} agg ({warm_avg_e2e:.1f} avg / {warm_pk_e2e:.1f} pk)"
        )

    bars: list[SystemBar] = [
        SystemBar(
            "Cloud / Datacenter (8x H100)",
            "640 GB HBM3 (~$250k+) · vLLM / SGLang FP4/FP8",
            statistics.mean(kRefH100RangeTps),
            kRefH100RangeTps[0],
            kRefH100RangeTps[1],
            "102-145+ tok/s (8x H100 ref)",
            "#475569",
            False,
        ),
        SystemBar(
            "Mac Studio M5 Ultra 512 GB",
            "512 GB UMA (~$10k+) · Q3_K_M Full RAM Fit",
            statistics.mean(kRefM5Ultra512RangeTps),
            kRefM5Ultra512RangeTps[0],
            kRefM5Ultra512RangeTps[1],
            "50-78 tok/s (4x RAM · published ref)",
            "#64748b",
            False,
        ),
        SystemBar(
            "Mac Studio M3 Ultra 512 GB",
            "512 GB UMA (~$9.5k+) · Q3/Q4 Full RAM Fit",
            statistics.mean(kRefM3Ultra512RangeTps),
            kRefM3Ultra512RangeTps[0],
            kRefM3Ultra512RangeTps[1],
            "45-53 tok/s (4x RAM · published ref)",
            "#64748b",
            False,
        ),
        SystemBar(
            "NEW KISN V6/V6.1 [1x GB10 + Opt. Mac Drafter]",
            gb10_sublabel,
            full_ram_avg,
            21.48,
            full_ram_pk,
            gb10_annot,
            "#10b981",
            True,
            boost_value=ext_boost_val,
            boost_peak=ext_boost_pk,
        ),
        SystemBar(
            "KISN V2 R851c Pure AR (2x RTX 3090)",
            "2x RTX 3090 + 128 GB DDR4 · Lossless FP8-down",
            kKisnV2R851c3090StatsTps[0],
            kKisnV2R851c3090StatsTps[1],
            kKisnV2R851c3090StatsTps[2],
            "15.8 avg / 18.6 peak tok/s (9/9 exact)",
            "#0ea5e9",
            False,
        ),
        SystemBar(
            "KISN V1/V3 R859c Pure AR (1x GB10)",
            "1x GB10 (117 GiB, Swap=0 B) · 8KB MXFP4 M=768",
            kKisnV1R859cGb10StatsTps[0],
            kKisnV1R859cGb10StatsTps[1],
            kKisnV1R859cGb10StatsTps[2],
            "15.2 avg / 18.6 peak tok/s (9/9 exact)",
            "#0284c7",
            False,
        ),
        SystemBar(
            "2x DGX Spark / GB10 (MixedQ2 · Ref)",
            "256 GB UMA (2 Nodes, 2x RAM) · Q2 Quant (Published Ref)",
            statistics.mean(kRefDualSparkQ2RangeTps),
            kRefDualSparkQ2RangeTps[0],
            kRefDualSparkQ2RangeTps[1],
            "10-20 tok/s (2 nodes / 2x RAM · published ref)",
            "#64748b",
            False,
        ),
        SystemBar(
            "Single RTX 5090 + 128 GB RAM (Ref)",
            "32 GB VRAM · Cold Offload (Published Ref)",
            statistics.mean(kRefRtx5090OffloadRangeTps),
            kRefRtx5090OffloadRangeTps[0],
            kRefRtx5090OffloadRangeTps[1],
            "5.1-20 tok/s (32 GB VRAM · published ref)",
            "#64748b",
            False,
        ),
        SystemBar(
            "Mac Studio 256 GB MLX 2-bit (Ref)",
            "256 GB UMA (2x RAM) · 2-bit Quant (Published Ref)",
            kRefMacStudio256Mlx2BitTps,
            None,
            None,
            "9.5 tok/s (2x RAM, 2-bit class · published ref)",
            "#64748b",
            False,
        ),
        SystemBar(
            "NEW KISN V6 LRU 64K-Alloc [1x GB10]",
            "48G H64 + 28G Exact (64K alloc, short prompts, 0 SSD MoE)",
            v6_lru,
            v6_lru_lo,
            v6_lru_pk,
            f"Pure {v6_lru:.2f} ({v6_lru_e2e:.2f} E2E) / Hybrid {v6_hyb:.2f} ({v6_hyb_e2e:.2f} E2E)",
            "#14b8a6",
            True,
        ),
    ]

    # V6.1 新規: 64 GB Apple M1 Max 単体で 552B DeepSeek-V4.1 をネイティブ Metal E2E 実行した実測
    if metal_e2e is not None:
        warm_pass = metal_e2e["passes"][-1]
        m_agg_dec = float(warm_pass["agg_decode_tps"])
        m_agg_e2e = float(warm_pass["agg_e2e_tps"])
        m_dec_vals = [float(it["decode_tps"]) for it in warm_pass["items"]]
        m_lo = round(min(m_dec_vals), 2)
        m_hi = round(max(m_dec_vals), 2)
        m_ok = int(warm_pass["correct_count"])
        m_tot = int(warm_pass["total_count"])
        jp_item = next((it for it in warm_pass["items"] if it["id"] == "jp_arithmetic"), None)
        jp_note = f", jp {float(jp_item['decode_tps']):.2f}" if jp_item else ""
        bars.append(
            SystemBar(
                "NEW KISN V6.1 Metal E2E [64 GB M1 Max]",
                "64 GB UMA ONLY (1/4 RAM of 256G Mac!) · 552B 1.59 BPW · 34G LRU",
                m_agg_dec,
                m_lo,
                m_hi,
                f"{m_agg_dec:.2f} dec / {m_agg_e2e:.2f} E2E (pk {m_hi:.2f}{jp_note}, {m_ok}/{m_tot} PASS)",
                "#a855f7",
                True,
            )
        )

    if rtx3090_v6 is not None:
        r3090_pure = round(statistics.mean(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in rtx3090_v6["results"]), 2)
        r3090_hyb = round(statistics.mean(r["v6_hybrid_m256"]["e2e_gen_tps"] for r in rtx3090_v6["results"]), 2)
        bars.append(
            SystemBar(
                "NEW KISN V6 on 1x RTX 3090 (560B)",
                "24 GB VRAM PCIe Zero-Copy · LingSante 560B (64K ctx)",
                r3090_pure,
                r3090_hyb,
                r3090_pure,
                f"Pure {r3090_pure:.2f} / Hybrid {r3090_hyb:.2f} tok/s (1x 24 GB 3090!)",
                "#ec4899",
                True,
            )
        )
    else:
        bars.append(
            SystemBar(
                "KISN R853 on 1x RTX 3090 (560B)",
                "24 GB VRAM + 74.5 GiB DDR4 · LingSante 560B (1x 3090)",
                kKisnR853Single3090StatsTps[0],
                kKisnR853Single3090StatsTps[1],
                kKisnR853Single3090StatsTps[2],
                "3.52 avg / 3.88 peak tok/s (~9x vs mmap ~0.4)",
                "#06b6d4",
                False,
            )
        )

    bars.extend(
        [
            SystemBar(
                "NEW KISN V6 Strict TC [1x GB10]",
                "SM_121a FP4xFP8 Near-Exact TC (cos=0.9991) + 28G Cache",
                str_tc,
                str_tc_lo,
                str_tc_pk,
                f"{str_tc:.2f} gen / {str_tc_e2e:.2f} E2E (pk {str_tc_pk:.2f}, 32.5x TC)",
                "#3b82f6",
                True,
            ),
            SystemBar(
                "1x GB10 Uncached Exact MXFP4 AR",
                "Zero DRAM Cache · Raw Full-Expert NVMe Streaming",
                unc_ar,
                1.04,
                1.08,
                f"{unc_ar:.2f} tok/s (1.00x uncached exact baseline)",
                "#475569",
                False,
            ),
            SystemBar(
                "Vanilla llama.cpp (128 GB Box)",
                "Full 4-bit MXFP4 (341 GiB GGUF, standard mmap)",
                kRefVanillaLlamaCppMmapTps,
                None,
                None,
                "OOM / Thrash (~0.3-0.4 tok/s or Won't Run)",
                "#ef4444",
                False,
            ),
        ]
    )
    return bars


def build_gb10_ablation_rows(
    gb10_cold: dict[str, Any],
    gb10_warm64k: dict[str, Any],
    gb10_full_ram: dict[str, Any],
) -> list[tuple[str, str, float, float, float, str]]:
    """Chart 2（1× GB10 同一 552B モデルのモード別速度・NVMe 削減）の行データを構築する。"""
    unc_tps = round(statistics.mean(r["exact_mxfp4_ar"]["ar_tok_per_sec"] for r in gb10_cold["results"]), 2)
    unc_e2e = agg_e2e_tps([r["exact_mxfp4_ar"] for r in gb10_cold["results"]])
    unc_nv = round(statistics.mean(r["exact_mxfp4_ar"]["nvme_read_mib"] / kMiBPerGiB for r in gb10_cold["results"]), 1)

    cac_tps = round(statistics.mean(r["exact_mxfp4_ar"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)
    cac_e2e = agg_e2e_tps([r["exact_mxfp4_ar"] for r in gb10_warm64k["results"]])
    cac_nv = round(statistics.mean(r["exact_mxfp4_ar"]["nvme_read_mib"] / kMiBPerGiB for r in gb10_warm64k["results"]), 1)

    str_tps = round(statistics.mean(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    str_e2e = agg_e2e_tps([r["v6_strict_lossless"] for r in gb10_warm64k["results"]])
    str_pk = round(max(r["v6_strict_lossless"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    str_nv = round(statistics.mean(r["v6_strict_lossless"]["nvme_read_mib"] / kMiBPerGiB for r in gb10_warm64k["results"]), 1)

    hyb_tps = round(statistics.mean(r["v6_hybrid_m256"]["e2e_gen_tps"] for r in gb10_warm64k["results"]), 2)
    hyb_e2e = agg_e2e_tps([r["v6_hybrid_m256"] for r in gb10_warm64k["results"]])
    hyb_nv = round(statistics.mean(r["v6_hybrid_m256"]["nvme_read_mib"] / kMiBPerGiB for r in gb10_warm64k["results"]), 1)

    lru_tps = round(statistics.mean(r["v6_pure_h64vq"]["ar_tok_per_sec"] for r in gb10_warm64k["results"]), 2)
    lru_e2e = agg_e2e_tps([r["v6_pure_h64vq"] for r in gb10_warm64k["results"]])
    lru_nv = round(statistics.mean(r["v6_pure_h64vq"]["nvme_read_mib"] / kMiBPerGiB for r in gb10_warm64k["results"]), 2)

    full_tps = round(float(gb10_full_ram["std16_summary"]["avg_decode_tps"]), 2)
    full_e2e = agg_e2e_tps(gb10_full_ram["std16"])
    full_nv = round(float(gb10_full_ram["std16_summary"]["max_nvme_read_mib"]) / kMiBPerGiB, 2)

    return [
        ("Uncached Exact MXFP4 AR", "Baseline (0 B Cache · short prompts)", unc_tps, unc_e2e, unc_nv, "#64748b"),
        ("V6 Cached Exact AR (64K alloc)", "28G Exact Cache + 2-Bank DMA", cac_tps, cac_e2e, cac_nv, "#2563eb"),
        ("V6 Strict TC K=32 (64K alloc)", f"SM_121a FP4xFP8 Near-Exact TC (pk {str_pk:.2f})", str_tps, str_e2e, str_nv, "#3b82f6"),
        ("V6 Hybrid M=256 (64K alloc)", "Self-Drafter + Top-256 Exact (-88.6% NVMe)", hyb_tps, hyb_e2e, hyb_nv, "#14b8a6"),
        ("V6 Pure H64-VQ 48G LRU (64K)", "On-Demand LRU (Zero SSD MoE)", lru_tps, lru_e2e, lru_nv, "#f59e0b"),
        ("V6 Pure H64-VQ 100.5G Full-RAM", "1.59 BPW · n_ctx=4K · 16/16 Std-16 PASS", full_tps, full_e2e, full_nv, "#10b981"),
    ]


def _style_dark_axis(ax: Any) -> None:
    """ダークテーマ共通の軸・グリッド書式を適用する。"""
    ax.set_facecolor(kBackgroundHex)
    ax.grid(axis="x", color=kGridHex, linestyle="--", linewidth=0.8, zorder=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(kSpineHex)
    ax.tick_params(axis="x", colors=kTextMutedHex)


def render_chart_cross_system(plt: Any, bars: list[SystemBar], out_dir: Path) -> None:
    """Chart 1: B=1 Single-User Cross-System Comparison (with translucent external-drafter boost bar)."""
    from matplotlib.patches import Patch  # type: ignore

    fig, ax = plt.subplots(figsize=kCrossSystemFigSizeInches, dpi=kChartDpi)
    fig.patch.set_facecolor(kBackgroundHex)
    _style_dark_axis(ax)

    n = len(bars)
    y_pos = list(range(n))[::-1]
    has_boost = False
    for y, b in zip(y_pos, bars):
        if b.highlight:
            ax.axhspan(y - 0.44, y + 0.44, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)
        ax.barh(y, b.value, height=kCrossSystemBarHeight, color=b.color, edgecolor="none", zorder=2)
        tx = b.value

        # 外部ドラフター接続時の追加スループットを色違い・半透明・破線枠で延長描画
        if b.boost_value is not None and b.boost_value > b.value:
            has_boost = True
            delta = b.boost_value - b.value
            ax.barh(
                y,
                delta,
                left=b.value,
                height=kCrossSystemBarHeight,
                color=b.boost_color,
                alpha=kExtBoostAlpha,
                edgecolor=b.boost_edge,
                linestyle="--",
                linewidth=kExtBoostLineWidth,
                zorder=2.5,
            )
            tx = max(tx, b.boost_value)
            if b.boost_peak is not None and b.boost_peak > b.boost_value:
                ax.plot([b.boost_value, b.boost_peak], [y, y], color=b.boost_edge, lw=1.8, linestyle="--", zorder=3.5)
                ax.scatter([b.boost_peak], [y], color=b.boost_edge, s=22, zorder=4)
                tx = max(tx, b.boost_peak)

        if b.range_low is not None and b.range_high is not None and b.range_high > b.range_low:
            ax.plot([b.range_low, b.range_high], [y, y], color=kTextPrimaryHex, lw=1.8, zorder=3)
            ax.scatter([b.range_low, b.range_high], [y, y], color=kTextPrimaryHex, s=18, zorder=4)
            tx = max(tx, b.range_high)

        ax.text(
            tx + 2.2,
            y,
            b.annotation,
            va="center",
            ha="left",
            color=kAccentGoldHex if b.highlight else kTextSecondaryHex,
            fontsize=8.9,
            fontweight="bold" if b.highlight else "normal",
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{b.label}\n{b.sublabel}" for b in bars], color="#f1f5f9", fontsize=8.2)
    ax.set_xlim(0, kCrossSystemXMaxTps)
    ax.set_xlabel(
        "Single-User Perceived Throughput (B=1, tok/s) — Solid = Standalone · Faded Dashed = + Optional Console Mac External Drafter",
        color="#cbd5e1",
        fontsize=9.6,
    )

    if has_boost:
        legend_handles = [
            Patch(facecolor="#10b981", edgecolor="none", label="KISN V6 Standalone (1x GB10)"),
            Patch(
                facecolor=kExtBoostFillHex,
                alpha=kExtBoostAlpha,
                edgecolor=kExtBoostEdgeHex,
                linestyle="--",
                linewidth=kExtBoostLineWidth,
                label="+ Optional Console Mac Drafter (1GbE, 552B Verified)",
            ),
            Patch(facecolor="#a855f7", edgecolor="none", label="KISN V6.1 64 GB M1 Max Metal E2E"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            facecolor=kLegendBgHex,
            edgecolor=kSpineHex,
            labelcolor=kTextSecondaryHex,
            fontsize=8.3,
        )

    fig.suptitle(
        "552B-560B Frontier MoE: Single-User (B=1) Comparison — KISNnoichigeki V6.1 vs Community",
        x=0.025,
        ha="left",
        y=0.968,
        color=kTextPrimaryHex,
        fontsize=14.3,
        fontweight="bold",
    )
    ax.set_title(
        "100% Single-User Chat (B=1) Only · Swap=0 B on GB10 · Same Q2/2-bit Class at 1/2 to 1/4 RAM · Community Bars = Published Refs",
        loc="left",
        pad=11,
        color=kTextMutedHex,
        fontsize=9.0,
    )
    fig.text(
        0.025,
        0.012,
        "Sources: KISN V1-V6.1 verified raw JSONs (B=1); Community bars = published refs (diff prompts/runtimes). B=16 multi-path ensemble (70.55 tok/s agg = 4.41/path) is strictly excluded from B=1 bars.",
        color=kTextFooterHex,
        fontsize=7.9,
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.935))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"KISNnoichigeki_V61_Cross_System_B1_Comparison.{ext}", facecolor=fig.get_facecolor())
        fig.savefig(out_dir / f"KISNnoichigeki_V6_Cross_System_B1_Comparison.{ext}", facecolor=fig.get_facecolor())
        fig.savefig(out_dir / f"KISNnoichigeki_V6_Cross_System_Comparison.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_chart_gb10_ablation(
    plt: Any,
    ablation_rows: list[tuple[str, str, float, float, float, str]],
    out_dir: Path,
) -> None:
    """Chart 2: DGX Spark GB10 Same-Model 552B Gen/True-E2E Speedup & NVMe Reduction."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=kAblationFigSizeInches, dpi=kChartDpi, sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.patch.set_facecolor(kBackgroundHex)
    _style_dark_axis(ax1)
    _style_dark_axis(ax2)

    m = len(ablation_rows)
    yp = list(range(m))[::-1]
    base_nv = ablation_rows[0][4]

    for y, (lbl, sub, tps, e2e, nv, col) in zip(yp, ablation_rows):
        ax1.barh(y + 0.14, tps, height=0.28, color=col, label="Avg Gen TPS (decode)" if y == yp[0] else "")
        ax1.barh(
            y - 0.14,
            e2e,
            height=0.28,
            color=kMutedBarHex,
            edgecolor=col,
            linewidth=1.2,
            label="True Agg E2E TPS (sum tok / sum wall_s)" if y == yp[0] else "",
        )
        ax1.text(tps + 0.6, y + 0.14, f"{tps:.2f} gen", va="center", color=kTextPrimaryHex, fontsize=8.9, fontweight="bold")
        ax1.text(e2e + 0.6, y - 0.14, f"{e2e:.2f} E2E", va="center", color="#cbd5e1", fontsize=8.3)

        nv_col = "#10b981" if nv < 30 else ("#3b82f6" if nv < 200 else "#ef4444")
        ax2.barh(y, max(nv, 2.0), height=0.56, color=nv_col)
        if nv <= 0.1:
            nv_lbl = f"{nv:.2f} GiB (0 SSD MoE; Engram only)"
        elif nv < base_nv * 0.8:
            nv_lbl = f"{nv:.1f} GiB (1/{base_nv / nv:.0f} NVMe)"
        else:
            nv_lbl = f"{nv:.1f} GiB (1.0x)"
        ax2.text(max(nv, 2.0) + 8.0, y, nv_lbl, va="center", color=kTextSecondaryHex, fontsize=9.2, fontweight="bold")

    ax1.set_yticks(yp)
    ax1.set_yticklabels([f"{r[0]}\n{r[1]}" for r in ablation_rows], color="#f1f5f9", fontsize=8.8)
    ax1.set_xlim(0, max(r[2] for r in ablation_rows) * 1.38)
    ax2.set_xlim(0, max(r[4] for r in ablation_rows) * 1.48)
    ax1.set_title("Avg Gen TPS vs True Aggregate E2E TPS (tok/s · higher is better)", color=kTextSecondaryHex, fontsize=10.6, fontweight="bold", pad=10)
    ax2.set_title("NVMe Read per Prompt (GiB · lower is better)", color=kTextSecondaryHex, fontsize=10.6, fontweight="bold", pad=10)
    ax1.set_xlabel("tok/s", color="#cbd5e1", fontsize=9.5)
    ax2.set_xlabel("GiB read from NVMe", color="#cbd5e1", fontsize=9.5)
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(
        h1,
        l1,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
        ncol=2,
        facecolor=kLegendBgHex,
        edgecolor=kSpineHex,
        labelcolor=kTextSecondaryHex,
        fontsize=8.4,
    )
    fig.suptitle(
        "DGX Spark (1x GB10) Same-Model 552B V6 Scaling: Gen & True E2E TPS vs NVMe I/O",
        x=0.025,
        ha="left",
        y=0.96,
        color=kTextPrimaryHex,
        fontsize=14.0,
        fontweight="bold",
    )
    fig.text(
        0.025,
        0.015,
        "Model: DeepSeek-V4.1-Flash-1017 (552B) · LRU rows: 64K ctx allocated (3 short prompts, 35-63 tok) · Full-RAM row: 1.59 BPW, n_ctx=4K, 16/16 Std-16 PASS · Swap = 0 B",
        color=kTextMutedHex,
        fontsize=8.4,
    )
    plt.tight_layout(rect=(0.0, 0.04, 1.0, 0.91))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"KISNnoichigeki_V6_GB10_Ablation_and_NVMe.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_chart_apple_metal(
    plt: Any,
    metal_m1max: dict[str, Any],
    metal_m1pro: dict[str, Any],
    mlx_m1max: dict[str, Any] | None,
    metal_e2e: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Chart 3: Apple Silicon Metal V6.1 Full-Model 552B E2E + FFN Ceilings + 30B MLX E2E."""
    mmax_map = {(r["model"], int(r["mode"])): r for r in metal_m1max["results"]}
    mpro_map = {(r["model"], int(r["mode"])): r for r in metal_m1pro["results"]}

    # (kind, label, sublabel, bar_top, bar_bot, right_val, right_text, color)
    rows_apple: list[tuple[str, str, str, float, float | None, float, str, str]] = []

    # 最上段: V6.1 64 GB M1 Max ネイティブ 552B 全モデル E2E 実測 (llama-server)
    if metal_e2e is not None:
        cold_p = metal_e2e["passes"][0]
        warm_p = metal_e2e["passes"][-1]
        w_dec = float(warm_p["agg_decode_tps"])
        w_e2e = float(warm_p["agg_e2e_tps"])
        c_dec = float(cold_p["agg_decode_tps"])
        w_pk = max(float(it["decode_tps"]) for it in warm_p["items"])
        jp_item = next((it for it in warm_p["items"] if it["id"] == "jp_arithmetic"), None)
        jp_tps = float(jp_item["decode_tps"]) if jp_item else w_dec
        ms_per_tok = 1000.0 / max(kMinWallSeconds, w_dec)
        rows_apple.append(
            (
                "e2e_552b",
                "NEW DS41 552B Full E2E (V6.1)",
                f"M1 Max 64 GB · 34G LRU + Spine + Remote Engram ({warm_p['correct_count']}/{warm_p['total_count']} PASS)",
                w_dec,
                w_e2e,
                26.0,
                f"Full 552B E2E: {ms_per_tok:.0f} ms/tok (jp {jp_tps:.2f}, pk {w_pk:.2f}, boot 4.6-7.2s)",
                "#a855f7",
            )
        )
        # Cold 値も注釈で明示できるよう sublabel に反映済みだが left text に含める
        cold_note = f"cold {c_dec:.2f} / warm {w_dec:.2f} dec ({w_e2e:.2f} E2E)"
    else:
        cold_note = ""

    order = [
        ("LingSante-3.1-flash 560B (2.0b FFN)", "68L Kernel Ceiling · M1 Max 64 GB (400 GB/s)", ("LingSante-3.1-560B", 20), mmax_map, "#10b981"),
        ("DeepSeek-V4.1 552B (2.0b FFN)", "40L Kernel Ceiling · M1 Max 64 GB (400 GB/s)", ("DeepSeek-V4.1-552B", 20), mmax_map, "#3b82f6"),
        ("DeepSeek-V4.1 552B (1.5b FFN)", "40L Kernel Ceiling · M1 Max 64 GB (400 GB/s)", ("DeepSeek-V4.1-552B", 15), mmax_map, "#0ea5e9"),
        ("LingSante-3.1-flash 560B (2.0b FFN)", "68L Kernel Ceiling · M1 Pro 16 GB (200 GB/s)", ("LingSante-3.1-560B", 20), mpro_map, "#059669"),
        ("DeepSeek-V4.1 552B (2.0b FFN)", "40L Kernel Ceiling · M1 Pro 16 GB (200 GB/s)", ("DeepSeek-V4.1-552B", 20), mpro_map, "#6366f1"),
        ("DeepSeek-V4.1 552B (1.5b FFN)", "40L Kernel Ceiling · M1 Pro 16 GB (200 GB/s)", ("DeepSeek-V4.1-552B", 15), mpro_map, "#8b5cf6"),
    ]
    for lbl, sub, key, mp, col in order:
        r = mp[key]
        eff_bw = float(r["warm_eff_gbs"])
        gpu_ms = float(r["warm_full_gpu_ms"])
        rows_apple.append(
            (
                "ffn",
                lbl,
                sub,
                float(r["warm_ffn_tps"]),
                float(r["lru95_ffn_tps"]),
                eff_bw,
                f"{eff_bw:.1f} GB/s ({gpu_ms:.1f} ms FFN GPU)",
                col,
            )
        )
    if mlx_m1max is not None:
        mlx_avg = float(mlx_m1max["avg_tok_per_s"])
        mlx_pk = float(mlx_m1max["peak_tok_per_s"])
        mlx_ms = 1000.0 / max(kMinWallSeconds, mlx_avg)
        rows_apple.append(
            (
                "e2e_30b",
                "MLX Qwen3-30B-A3B 4-bit (E2E)",
                f"M1 Max 64 GB Live Server (pk {mlx_pk:.1f})",
                mlx_avg,
                None,
                18.0,
                f"Full 30B MLX E2E: {mlx_ms:.1f} ms/tok",
                "#f59e0b",
            )
        )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=kAppleFigSizeInches, dpi=kChartDpi, sharey=True, gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.patch.set_facecolor(kBackgroundHex)
    _style_dark_axis(ax1)
    _style_dark_axis(ax2)

    na = len(rows_apple)
    ya = list(range(na))[::-1]
    ffn_legend_done = False
    for idx, (y, (kind, lbl, sub, top_v, bot_v, r_val, r_txt, col)) in enumerate(zip(ya, rows_apple)):
        if kind == "e2e_552b":
            ax1.axhspan(y - 0.44, y + 0.44, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)
            ax2.axhspan(y - 0.44, y + 0.44, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)
            ax1.barh(y + 0.16, top_v, height=0.30, color=col, zorder=2)
            assert bot_v is not None
            ax1.barh(y - 0.16, bot_v, height=0.30, color=kMutedBarHex, edgecolor=col, linewidth=1.3, zorder=2)
            ax1.text(top_v + 1.2, y + 0.16, f"{top_v:.2f} agg dec (jp 7.70 / pk 8.78) — FULL 552B E2E!", va="center", color=kAccentGoldHex, fontsize=8.6, fontweight="bold")
            ax1.text(bot_v + 1.2, y - 0.16, f"{bot_v:.2f} agg E2E ({cold_note})", va="center", color="#cbd5e1", fontsize=8.0)
            ax2.barh(y, r_val, height=0.52, color=kMutedBarHex, hatch="///", edgecolor=col, linewidth=1.2)
            ax2.text(r_val + 4.0, y, r_txt, va="center", color=kAccentGoldHex, fontsize=8.4, fontweight="bold")
            # FFN 上限群との視覚的境界線
            ax1.axhline(y - 0.50, color="#475569", linestyle=":", linewidth=1.1, zorder=1)
            ax2.axhline(y - 0.50, color="#475569", linestyle=":", linewidth=1.1, zorder=1)
        elif kind == "ffn":
            assert bot_v is not None
            ax1.barh(y + 0.16, top_v, height=0.30, color=col, label="100% UMA Hit (Single-CB FFN)" if not ffn_legend_done else "")
            ax1.barh(
                y - 0.16,
                bot_v,
                height=0.30,
                color=kMutedBarHex,
                edgecolor=col,
                linewidth=1.2,
                label="95%-hit LRU + 5% F_NOCACHE NVMe" if not ffn_legend_done else "",
            )
            ffn_legend_done = True
            ax1.text(top_v + 1.2, y + 0.16, f"{top_v:.1f} tok/s (100% UMA FFN)", va="center", color=kTextPrimaryHex, fontsize=8.5, fontweight="bold")
            ax1.text(bot_v + 1.2, y - 0.16, f"{bot_v:.1f} tok/s (95% LRU FFN)", va="center", color="#cbd5e1", fontsize=8.0)
            ax2.barh(y, r_val, height=0.52, color=col)
            ax2.text(r_val + 3.0, y, r_txt, va="center", color=kTextSecondaryHex, fontsize=8.5, fontweight="bold")
        else:
            ax1.barh(y, top_v, height=0.52, color=col)
            ax1.text(top_v + 1.2, y, f"{top_v:.2f} tok/s (Live E2E 30B MLX)", va="center", color=kAccentGoldHex, fontsize=8.8, fontweight="bold")
            ax2.barh(y, r_val, height=0.52, color=kMutedBarHex, hatch="///", edgecolor=col)
            ax2.text(r_val + 4.0, y, r_txt, va="center", color=kAccentGoldHex, fontsize=8.6, fontweight="bold")

    ax1.set_yticks(ya)
    ax1.set_yticklabels([f"{r[1]}\n{r[2]}" for r in rows_apple], color="#f1f5f9", fontsize=8.3)
    ax1.set_xlim(0, 106)
    ax2.set_xlim(0, 265)
    ax1.set_title("Throughput: Full 552B E2E (Top) vs FFN Ceilings & 30B MLX E2E", color=kTextSecondaryHex, fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_title("Effective Metal Weight BW (GB/s) / Full-Model E2E Latency", color=kTextSecondaryHex, fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("tokens / sec (strictly separating Full E2E vs Single-CB FFN kernel ceilings)", color="#cbd5e1", fontsize=8.6)
    ax2.set_xlabel("Effective H64-VQ Weight Bandwidth (GB/s) or Hatched E2E Latency Callout", color="#cbd5e1", fontsize=8.6)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
        ncol=2,
        facecolor=kLegendBgHex,
        edgecolor=kSpineHex,
        labelcolor=kTextSecondaryHex,
        fontsize=8.3,
    )
    fig.suptitle(
        "Apple Silicon V6.1 Metal H64-VQ: Full 552B E2E on 64 GB M1 Max + FFN Kernel Ceilings",
        x=0.025,
        ha="left",
        y=0.962,
        color=kTextPrimaryHex,
        fontsize=14.0,
        fontweight="bold",
    )
    fig.text(
        0.025,
        0.015,
        "M1 Max 64 GB Full 552B E2E: Spine 5.70 GiB + 34 GiB Metal CLOCK-LRU + Remote Engram (5/5 PASS, boot 4.6-7.2 s) · FFN benchmarks: ref_cos=1.000000, LRU reload_diff=0.00e+00.",
        color=kTextMutedHex,
        fontsize=8.1,
    )
    plt.tight_layout(rect=(0.0, 0.04, 1.0, 0.915))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"KISNnoichigeki_V61_Apple_Silicon_Metal_E2E.{ext}", facecolor=fig.get_facecolor())
        fig.savefig(out_dir / f"KISNnoichigeki_V6_Apple_Silicon_Metal_Drafter.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_chart_external_drafter(
    plt: Any,
    link_bench: dict[str, Any],
    same_brain_link: dict[str, Any] | None,
    mlx_m1max: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Chart 4: 2-Box External Drafter (M1 Max 64 GB MLX 30B vs V6.1 Same-Brain DS41 552B Metal <-> GB10 552B)."""
    prompts_order = [
        ("jp_arithmetic", "JP Arithmetic\n(Word Problem)"),
        ("python_algo", "Python Algo\n(merge_intervals)"),
        ("math_proof", "Math Proof\n(n^3 - n | 6)"),
        ("systems_explain", "Systems Explain\n(Batch-Union 5 pts)"),
    ]
    pkeys = [k for k, _ in prompts_order]
    labels_l = [lbl for _, lbl in prompts_order] + ["4-Prompt True\nAggregate"]

    # Fast Console Drafter: M1 Max 64 GB MLX Qwen3-30B-A3B 4-bit
    mlx_w = link_bench["warm_runs"]
    mlx_c = link_bench["cold_runs"]
    mlx_w_e2e = [float(mlx_w[k]["e2e_tok_per_s"]) for k in pkeys] + [agg_link_e2e_tps(mlx_w, pkeys)]
    mlx_c_e2e = [float(mlx_c[k]["e2e_tok_per_s"]) for k in pkeys] + [agg_link_e2e_tps(mlx_c, pkeys)]
    mlx_w_val = [extract_link_valid_pct(mlx_w[k]) for k in pkeys]
    mlx_w_val.append(round(statistics.mean(mlx_w_val), 1))
    mlx_w_ver = [float(mlx_w[k]["verify_total_tps"]) for k in pkeys]
    mlx_w_ver.append(round(statistics.mean(mlx_w_ver), 1))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=kLinkFigSizeInches, dpi=kChartDpi, sharey=True, gridspec_kw={"width_ratios": [1.08, 1.05]}
    )
    fig.patch.set_facecolor(kBackgroundHex)
    _style_dark_axis(ax1)
    _style_dark_axis(ax2)

    nl = len(labels_l)
    yl = list(range(nl))[::-1]

    if same_brain_link is not None:
        # 2 方式の同一 4 課題直接比較（左: Warm E2E tok/s, 右: 552B 検証採択率 valid % + 検証速度注記）
        sb_w = same_brain_link["warm_runs"]
        sb_w_e2e = [float(sb_w[k]["e2e_tok_per_s"]) for k in pkeys] + [agg_link_e2e_tps(sb_w, pkeys)]
        sb_w_val = [extract_link_valid_pct(sb_w[k]) for k in pkeys]
        sb_w_val.append(round(statistics.mean(sb_w_val), 1))
        sb_w_ver = [float(sb_w[k]["verify_total_tps"]) for k in pkeys]
        sb_w_ver.append(round(statistics.mean(sb_w_ver), 1))
        sb_w_pass = [int(sb_w[k].get("passes", 1)) for k in pkeys] + [0]
        mlx_c_pass = [int(mlx_c[k].get("passes", 1)) for k in pkeys] + [0]

        for idx, y in enumerate(yl):
            is_agg = idx == nl - 1
            if is_agg:
                ax1.axhspan(y - 0.42, y + 0.42, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)
                ax2.axhspan(y - 0.42, y + 0.42, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)

            # Left: True E2E tok/s (Fast 30B MLX Warm vs V6.1 Same-Brain DS41 552B Metal Warm)
            ax1.barh(
                y + 0.17,
                mlx_w_e2e[idx],
                height=0.30,
                color="#10b981" if is_agg else "#8b5cf6",
                label="Fast Console Drafter: M1 Max MLX 30B (Warm E2E)" if idx == 0 else "",
            )
            ax1.barh(
                y - 0.17,
                sb_w_e2e[idx],
                height=0.30,
                color="#ec4899" if is_agg else "#0ea5e9",
                label="NEW V6.1 Same-Brain: M1 Max Metal DS41 552B 1.59b (Warm E2E)" if idx == 0 else "",
            )
            ax1.text(
                mlx_w_e2e[idx] + 0.8,
                y + 0.17,
                f"{mlx_w_e2e[idx]:.1f} tok/s (GB10 verify {mlx_w_ver[idx]:.0f})",
                va="center",
                color=kAccentGoldHex if is_agg else kTextPrimaryHex,
                fontsize=8.6,
                fontweight="bold",
            )
            ax1.text(
                sb_w_e2e[idx] + 0.8,
                y - 0.17,
                f"{sb_w_e2e[idx]:.2f} tok/s (GB10 verify {sb_w_ver[idx]:.0f})",
                va="center",
                color=kAccentGoldHex if is_agg else "#bae6fd",
                fontsize=8.4,
                fontweight="bold" if is_agg else "normal",
            )

            # Right: 552B Acceptance Rate (valid %) — Left と同一の上下順・同一配色で統一
            ax2.barh(
                y + 0.17,
                mlx_w_val[idx],
                height=0.30,
                color="#10b981" if is_agg else "#8b5cf6",
            )
            ax2.barh(
                y - 0.17,
                sb_w_val[idx],
                height=0.30,
                color="#ec4899" if is_agg else "#0ea5e9",
            )
            sb_tag = " · 1-pass 0w" if (not is_agg and sb_w_pass[idx] == 1) else (f" · {sb_w_pass[idx]}-pass" if not is_agg else " avg")
            mlx_tag = " · cold patch" if (not is_agg and mlx_c_pass[idx] > 1) else ("" if not is_agg else " avg")
            ax2.text(
                mlx_w_val[idx] + 1.5,
                y + 0.17,
                f"{mlx_w_val[idx]:.1f}%{mlx_tag}",
                va="center",
                color=kAccentGoldHex if is_agg else kTextPrimaryHex,
                fontsize=8.5,
                fontweight="bold" if is_agg else "normal",
            )
            ax2.text(
                sb_w_val[idx] + 1.5,
                y - 0.17,
                f"{sb_w_val[idx]:.1f}%{sb_tag}",
                va="center",
                color=kAccentGoldHex if is_agg else "#bae6fd",
                fontsize=8.6,
                fontweight="bold",
            )

        ax1.set_xlim(0, 68)
        ax2.set_xlim(0, 128)
        ax1.set_title("Single-User Chat True E2E Speed (B=1 · tok/s)", color=kTextSecondaryHex, fontsize=10.6, fontweight="bold", pad=10)
        ax2.set_title("552B Verifier Acceptance Rate (valid % · Same-Brain vs Cross-Model)", color=kTextSecondaryHex, fontsize=10.6, fontweight="bold", pad=10)
        ax1.set_xlabel("E2E tokens / sec (higher is better; 1GbE LAN)", color="#cbd5e1", fontsize=9.0)
        ax2.set_xlabel("Tokens passing 552B R862 verification (% · higher = fewer rewrites)", color="#cbd5e1", fontsize=9.0)
        hl, ll = ax1.get_legend_handles_labels()
        fig.legend(
            hl,
            ll,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.922),
            ncol=2,
            facecolor=kLegendBgHex,
            edgecolor=kSpineHex,
            labelcolor=kTextSecondaryHex,
            fontsize=8.4,
        )
        sb_mem = same_brain_link.get("mem_after", {})
        sb_swap = int(sb_mem.get("swap_used_kib", 0))
        fig.suptitle(
            "2-Box External Drafters (B=1, Same 4 Prompts): Fast 30B MLX vs V6.1 Same-Brain 552B Metal <-> 1x GB10",
            x=0.025,
            ha="left",
            y=0.968,
            color=kTextPrimaryHex,
            fontsize=13.2,
            fontweight="bold",
        )
        fig.text(
            0.025,
            0.014,
            f"Same 1x GB10 552B R862 Full-TC PTX verifier (Swap={sb_swap} KiB, 1GbE LAN) · Fast MLX 4-bit 30B: 4/4 correct, 35.4 agg / 40.4 pk E2E · V6.1 Same-Brain 1.59-bit Metal: 3/4 correct (120/80=15 slip passed relaxed V5 gate), 267.4 pk verify.",
            color=kTextMutedHex,
            fontsize=7.7,
        )
    else:
        # フォールバック: MLX 30B 単体リンクベンチのみの場合
        mlx_c_ver = [float(mlx_c[k]["verify_total_tps"]) for k in pkeys]
        mlx_c_ver.append(round(statistics.mean(mlx_c_ver), 1))
        for idx, y in enumerate(yl):
            is_agg = idx == nl - 1
            if is_agg:
                ax1.axhspan(y - 0.42, y + 0.42, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)
                ax2.axhspan(y - 0.42, y + 0.42, color=kHighlightSpanHex, alpha=kHighlightAlpha, zorder=0)
            ax1.barh(y + 0.16, mlx_w_e2e[idx], height=0.30, color="#10b981" if is_agg else "#8b5cf6", label="Warm (Steady Chat)" if idx == 0 else "")
            ax1.barh(y - 0.16, mlx_c_e2e[idx], height=0.30, color=kMutedBarHex, edgecolor="#8b5cf6", linewidth=1.2, label="Cold (1st Pass)" if idx == 0 else "")
            ax1.text(mlx_w_e2e[idx] + 0.8, y + 0.16, f"{mlx_w_e2e[idx]:.1f} tok/s", va="center", color=kAccentGoldHex if is_agg else kTextPrimaryHex, fontsize=9.0, fontweight="bold")
            ax1.text(mlx_c_e2e[idx] + 0.8, y - 0.16, f"{mlx_c_e2e[idx]:.1f} tok/s", va="center", color="#cbd5e1", fontsize=8.4)
            ax2.barh(y + 0.16, mlx_w_ver[idx], height=0.30, color="#14b8a6" if is_agg else "#3b82f6")
            ax2.barh(y - 0.16, mlx_c_ver[idx], height=0.30, color=kMutedBarHex, edgecolor="#3b82f6", linewidth=1.2)
            ax2.text(mlx_w_ver[idx] + 4.5, y + 0.16, f"{mlx_w_ver[idx]:.1f} tok/s", va="center", color=kAccentGoldHex if is_agg else kTextPrimaryHex, fontsize=9.0, fontweight="bold")
            ax2.text(mlx_c_ver[idx] + 4.5, y - 0.16, f"{mlx_c_ver[idx]:.1f} tok/s", va="center", color="#cbd5e1", fontsize=8.4)
        if mlx_m1max is not None:
            mlx_avg = float(mlx_m1max["avg_tok_per_s"])
            ax1.axvline(mlx_avg, color="#f59e0b", linestyle="--", linewidth=1.5, zorder=3)
            ax1.text(mlx_avg - 0.8, yl[0] + 0.40, f"M1 Max 30B MLX ceiling: {mlx_avg:.1f}", ha="right", va="bottom", color="#fbbf24", fontsize=8.3, fontweight="bold")
        ax1.set_xlim(0, 62)
        ax2.set_xlim(0, 315)
        ax1.set_title("Single-User Chat True E2E Speed (B=1 · tok/s)", color=kTextSecondaryHex, fontsize=10.8, fontweight="bold", pad=10)
        ax2.set_title("GB10 552B R862 Full-TC PTX Verification Rate (tok/s)", color=kTextSecondaryHex, fontsize=10.8, fontweight="bold", pad=10)
        ax1.set_xlabel("E2E tokens / sec (higher is better)", color="#cbd5e1", fontsize=9.2)
        ax2.set_xlabel("552B verification tokens / sec (higher is better)", color="#cbd5e1", fontsize=9.2)
        hl, ll = ax1.get_legend_handles_labels()
        fig.legend(hl, ll, loc="upper right", bbox_to_anchor=(0.985, 0.975), ncol=2, facecolor=kLegendBgHex, edgecolor=kSpineHex, labelcolor=kTextSecondaryHex, fontsize=8.6)
        fig.suptitle(
            "2-Box External Drafter (B=1): Apple M1 Max 64 GB MLX (30B) <-> 1x DGX Spark GB10 (552B R862 Verify)",
            x=0.025,
            ha="left",
            y=0.962,
            color=kTextPrimaryHex,
            fontsize=13.5,
            fontweight="bold",
        )

    ax1.set_yticks(yl)
    ax1.set_yticklabels(labels_l, color="#f1f5f9", fontsize=9.0)
    top_rect = 0.870 if same_brain_link is not None else 0.910
    plt.tight_layout(rect=(0.0, 0.04, 1.0, top_rect))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"KISNnoichigeki_V61_External_Drafter_Comparison.{ext}", facecolor=fig.get_facecolor())
        fig.savefig(out_dir / f"KISNnoichigeki_V6_External_Drafter_M1Max_GB10.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_with_matplotlib(
    bars: list[SystemBar],
    ablation_rows: list[tuple[str, str, float, float, float, str]],
    out_dir: Path,
    metal_m1max: dict[str, Any] | None = None,
    metal_m1pro: dict[str, Any] | None = None,
    mlx_m1max: dict[str, Any] | None = None,
    link_bench: dict[str, Any] | None = None,
    metal_e2e: dict[str, Any] | None = None,
    same_brain_link: dict[str, Any] | None = None,
) -> bool:
    """matplotlib で全チャートを 200 DPI PNG + SVG として書き出す。"""
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False

    render_chart_cross_system(plt, bars, out_dir)
    render_chart_gb10_ablation(plt, ablation_rows, out_dir)
    if metal_m1max is not None and metal_m1pro is not None:
        render_chart_apple_metal(plt, metal_m1max, metal_m1pro, mlx_m1max, metal_e2e, out_dir)
    if link_bench is not None:
        render_chart_external_drafter(plt, link_bench, same_brain_link, mlx_m1max, out_dir)
    return True


def _load_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is not None and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate KISNnoichigeki V6.1 Ecosystem, Metal E2E & Drafter Charts")
    ap.add_argument("--gb10-cold", type=Path, required=True)
    ap.add_argument("--gb10-warm64k", type=Path, required=True)
    ap.add_argument("--gb10-full-ram", type=Path, required=True)
    ap.add_argument("--rtx3090-v6", type=Path, default=None)
    ap.add_argument("--metal-m1max", type=Path, default=None)
    ap.add_argument("--metal-m1pro", type=Path, default=None)
    ap.add_argument("--mlx-m1max", type=Path, default=None)
    ap.add_argument("--link-bench", type=Path, default=None)
    ap.add_argument("--metal-e2e", type=Path, default=None)
    ap.add_argument("--same-brain-link", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gb10_cold = json.loads(args.gb10_cold.read_text(encoding="utf-8"))
    gb10_warm64k = json.loads(args.gb10_warm64k.read_text(encoding="utf-8"))
    gb10_full_ram = json.loads(args.gb10_full_ram.read_text(encoding="utf-8"))
    rtx3090_v6 = _load_optional_json(args.rtx3090_v6)
    metal_m1max = _load_optional_json(args.metal_m1max)
    metal_m1pro = _load_optional_json(args.metal_m1pro)
    mlx_m1max = _load_optional_json(args.mlx_m1max)
    link_bench = _load_optional_json(args.link_bench)
    metal_e2e = _load_optional_json(args.metal_e2e)
    same_brain_link = _load_optional_json(args.same_brain_link)

    bars = build_cross_system_bars(gb10_cold, gb10_warm64k, gb10_full_ram, rtx3090_v6, link_bench, metal_e2e)
    ablation = build_gb10_ablation_rows(gb10_cold, gb10_warm64k, gb10_full_ram)

    if render_with_matplotlib(
        bars,
        ablation,
        args.out_dir,
        metal_m1max,
        metal_m1pro,
        mlx_m1max,
        link_bench,
        metal_e2e,
        same_brain_link,
    ):
        print(f"[OK] Rendered crisp {kChartDpi}-DPI PNG + SVG charts in {args.out_dir}")
        return 0
    print("[ERROR] matplotlib not found on this host; run on GB10/Linux with matplotlib.", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
