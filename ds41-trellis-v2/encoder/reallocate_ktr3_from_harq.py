#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Closed-Loop HARQ-Guided Zero-Sum Bit Reallocation for KTR3 (`+0 B` extra memory).

責務 (Responsibility):
  1. 既存の Round-0 KTR3 層バイナリ (`trellis-L00..L39.bin`) のヘッダから全エキスパートの
     ブロック別ビット幅 `block_modes[il][e][b]` と厳密な総バイト数 `M_0` を読み取る。
  2. Disjoint Calibration 実行で収集した:
       - `LLAMA_TRELLIS_DUMP_ROUTING_COUNTS` (実測ルーティング発火回数)
       - `LLAMA_KTR4_DUMP_FLIP_STATS` (HARQ 再検証時の低ビット露出・Top-1 フリップ責任度)
     から、**未観測コールド体を一切傷つけず、総バイト数 <= M_0 (+0 B)** のまま
     ビット再配分した Round-1 ビットマップ (`bitmap_r1_closedloop.json`) を生成する。
  3. 再配分ポリシー（安全・ゼロサム・無剪定保証）:
       - 昇格候補 (Promote): 低ビット (`avg_bits <= promote_max_bits`, 例 <= 1.20b) かつ
         実測フリップを起こしたエキスパート (`flip_count >= min_flips`) を
         `flip_weight` 降順に上位へ昇格（例: `0.78b / 1.11b -> 1.50b` または `2.06b`）。
       - 回収候補 (Demote): **十分に観測済み (`routing_count >= min_safe_obs`) かつ
         フリップ 0 回 (`flip_count == 0`) の高ビット安全組 (`avg_bits >= 2.00b`)** のみから、
         1 段階だけ降格 (`2.56b -> 2.06b` または `2.06b -> 1.50b`, 降格後も常に `>= 1.50b` で
         HARQ 閾値 `1.20b` を上回る安全圏を維持!) して厳密に同額以上のバイトを回収する。
       - 未観測のコールド体 (`routing_count < min_safe_obs`) は 1 bit も下げず、0-bit 剪定もしない。
  4. `--gate1` 単体自己検証を内蔵し、ゼロサム容量保証・未観測保護・昇格/回収の厳密性を検証する。
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

# KTR3 header constants (matching kisn_trellis_v3_runtime.cuh & ktr3_codec.py)
kKtr3FileMagic: int = 0x4B545233
kKtr3FileVersion: int = 3
kKtr3LayerHeaderBytes: int = 32768
kKtr3MaxExperts: int = 1024
kMaxBlocksPerExpert: int = 16
kBlockNeurons: int = 256
kHiddenDimDs41: int = 5120
kStripRows: int = 128
kAlignBytes: int = 128

# Mode -> K bits/weight*2 (10 -> 1.0b, 15 -> 1.5b, 20 -> 2.0b, 25 -> 2.5b, 30 -> 3.0b)
kModeToKBits: dict[int, int] = {0: 0, 10: 2, 15: 3, 20: 4, 25: 5, 30: 6}

# Standard DS41 107G 6-tier block-mode palette (exact match to Round-0 headers)
kTier0: tuple[int, ...] = (15, 15, 10, 10, 10, 10, 0, 0, 0)      # avg 0.78 bpw
kTier1: tuple[int, ...] = (20, 15, 15, 15, 15, 10, 10, 0, 0)     # avg 1.11 bpw
kTier2: tuple[int, ...] = (20, 20, 20, 15, 15, 15, 15, 15, 0)    # avg 1.50 bpw (above 1.20b HARQ!)
kTier3: tuple[int, ...] = (25, 25, 25, 20, 20, 20, 20, 15, 15)   # avg 2.06 bpw
kTier4: tuple[int, ...] = (30, 30, 30, 25, 25, 25, 25, 20, 20)   # avg 2.56 bpw
kTier5: tuple[int, ...] = (30, 30, 30, 30, 30, 30, 30, 30, 30)   # avg 3.00 bpw


def _align_up(val: int, align: int = kAlignBytes) -> int:
    return (val + align - 1) & ~(align - 1)


def block_bytes_ds41(mode: int, hidden_dim: int = kHiddenDimDs41) -> int:
    """1 ブロック (W1 + W3 + W2) の厳密なバイトサイズを返す (ktr3_codec.make_matrix_layout_v3 と一致)。"""
    if mode == 0:
        return 0
    k_bits = kModeToKBits[mode]
    # W1, W3: [256, hidden_dim], W2: [hidden_dim, 256]
    # Each strip is 128 rows; per strip: bitstreams + scales (fp16 per row) aligned to 128B.
    def _mat_bytes(out_dim: int, in_dim: int) -> int:
        n_strips = (out_dim + kStripRows - 1) // kStripRows
        n_groups_per_row = in_dim // 256
        # k_bits bits per 2 elements -> (in_dim / 2) * k_bits bits per row -> (in_dim * k_bits) // 16 bytes/row
        row_code_bytes = (in_dim * k_bits) // 16
        strip_code_bytes = _align_up(kStripRows * row_code_bytes)
        strip_scale_bytes = _align_up(kStripRows * 2)
        strip_sign_bytes = _align_up(n_groups_per_row * 0)  # no extra sign array in KTR3
        return n_strips * (strip_code_bytes + strip_scale_bytes + strip_sign_bytes)

    return 2 * _mat_bytes(kBlockNeurons, hidden_dim) + _mat_bytes(hidden_dim, kBlockNeurons)


def expert_bytes(modes: tuple[int, ...] | list[int], hidden_dim: int = kHiddenDimDs41) -> int:
    return 256 + sum(block_bytes_ds41(int(m), hidden_dim) for m in modes)


def avg_bits(modes: tuple[int, ...] | list[int]) -> float:
    if not modes:
        return 0.0
    return sum(int(m) for m in modes) / (10.0 * len(modes))


def read_ktr3_dir_headers(ktr3_dir: Path, n_layers: int = 40) -> tuple[list[list[list[int]]], int, int]:
    """全層の KTR3 ヘッダから block_modes[il][e][b] を読み出す。"""
    all_modes: list[list[list[int]]] = []
    n_experts_out = 0
    hidden_dim_out = 0
    for il in range(n_layers):
        p = ktr3_dir / f"trellis-L{il:02d}.bin"
        with p.open("rb") as f:
            hdr_b = f.read(kKtr3LayerHeaderBytes)
        magic, ver, hdr_il, n_exp, hdim, _fdim, _bneu, n_blk, _fin, _fmid = struct.unpack_from("<2I8i", hdr_b, 0)
        if magic != kKtr3FileMagic or ver != kKtr3FileVersion or hdr_il != il:
            raise ValueError(f"Invalid KTR3 header in {p}")
        n_experts_out = n_exp
        hidden_dim_out = hdim
        off = 40 + kKtr3MaxExperts
        layer_modes: list[list[int]] = []
        for e in range(n_exp):
            base = off + e * kMaxBlocksPerExpert
            layer_modes.append([int(hdr_b[base + b]) for b in range(n_blk)])
        all_modes.append(layer_modes)
    return all_modes, n_experts_out, hidden_dim_out


def load_routing_counts(path: Path, n_layers: int, n_experts: int) -> list[list[int]]:
    counts = [[0] * n_experts for _ in range(n_layers)]
    if not path.is_file():
        return counts
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if not parts[0].startswith("L"):
            continue
        il = int(parts[0][1:])
        if 0 <= il < n_layers:
            for e, val in enumerate(parts[1 : 1 + n_experts]):
                counts[il][e] = int(val)
    return counts


def load_flip_stats(path: Path, n_layers: int, n_experts: int) -> dict[str, list[list]]:
    """ktr4_flip_stats_v2 (11列) または v1 (6列) を読み込み、全 6 統計配列を返す。"""
    v_cnt = [[0] * n_experts for _ in range(n_layers)]
    v_wt = [[0.0] * n_experts for _ in range(n_layers)]
    f_cnt = [[0] * n_experts for _ in range(n_layers)]
    f_wt = [[0.0] * n_experts for _ in range(n_layers)]
    kl_wt = [[0.0] * n_experts for _ in range(n_layers)]
    ms_wt = [[0.0] * n_experts for _ in range(n_layers)]
    a_cnt = [[0] * n_experts for _ in range(n_layers)]
    a_fcnt = [[0] * n_experts for _ in range(n_layers)]
    a_kl = [[0.0] * n_experts for _ in range(n_layers)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 6:
            continue
        il = int(parts[0])
        e = int(parts[1])
        if 0 <= il < n_layers and 0 <= e < n_experts:
            v_cnt[il][e] = int(parts[2])
            v_wt[il][e] = float(parts[3])
            f_cnt[il][e] = int(parts[4])
            f_wt[il][e] = float(parts[5])
            if len(parts) >= 11:
                kl_wt[il][e] = float(parts[6])
                ms_wt[il][e] = float(parts[7])
                a_cnt[il][e] = int(parts[8])
                a_fcnt[il][e] = int(parts[9])
                a_kl[il][e] = float(parts[10])
    return {
        "verify_count": v_cnt,
        "verify_weight": v_wt,
        "flip_count": f_cnt,
        "flip_weight": f_wt,
        "kl_gain_weight": kl_wt,
        "verify_ms_weight": ms_wt,
        "audit_count": a_cnt,
        "audit_flip_count": a_fcnt,
        "audit_kl_weight": a_kl,
    }


def reallocate_zero_sum(
    old_modes: list[list[list[int]]],
    routing_counts: list[list[int]],
    flip_counts: list[list[int]],
    flip_weights: list[list[float]],
    verify_weights: list[list[float]],
    *,
    kl_gain_weights: list[list[float]] | None = None,
    verify_ms_weights: list[list[float]] | None = None,
    audit_counts: list[list[int]] | None = None,
    audit_flip_counts: list[list[int]] | None = None,
    audit_kl_weights: list[list[float]] | None = None,
    promote_max_bits: float = 1.25,
    min_flips: int = 1,
    min_safe_obs: int = 5,
    max_audit_kl_for_demote: float = 0.05,
    max_promote_per_layer: int = 24,
    promote_target_tier: tuple[int, ...] = kTier2,
    hidden_dim: int = kHiddenDimDs41,
) -> tuple[list[list[list[int]]], dict]:
    """
    Selection Bias 対策済みゼロサム再配分 (+0 B 厳守・未観測保護):
      - 昇格優先度: 単純な発動回数ではなく、実測 Top-1 フリップ責任度 (`flip_weight`) +
        高精度化による KL 改善量 (`kl_gain_weight`) + 削減可能時間コスト (`verify_ms_weight`) を
        複合評価して低ビット問題児を昇格。
      - 安全回収ゲート: 観測済み (`routing >= min_safe_obs`) かつ HARQ フリップ 0 回かつ
        無作為監査フリップ 0 回かつ無作為監査平均 KL < `max_audit_kl_for_demote` の高ビット安全組のみ
        1 段降格 (`>= 1.50b` 維持)。
    """
    n_layers = len(old_modes)
    n_experts = len(old_modes[0])
    if kl_gain_weights is None:
        kl_gain_weights = [[0.0] * n_experts for _ in range(n_layers)]
    if verify_ms_weights is None:
        verify_ms_weights = [[0.0] * n_experts for _ in range(n_layers)]
    if audit_counts is None:
        audit_counts = [[0] * n_experts for _ in range(n_layers)]
    if audit_flip_counts is None:
        audit_flip_counts = [[0] * n_experts for _ in range(n_layers)]
    if audit_kl_weights is None:
        audit_kl_weights = [[0.0] * n_experts for _ in range(n_layers)]
    new_modes = [[list(old_modes[il][e]) for e in range(n_experts)] for il in range(n_layers)]

    bytes_r0 = sum(expert_bytes(old_modes[il][e], hidden_dim) for il in range(n_layers) for e in range(n_experts))

    total_promoted = 0
    total_demoted = 0
    promoted_flip_mass = 0.0
    promoted_kl_mass = 0.0
    promoted_ms_mass = 0.0
    total_flip_mass = sum(flip_weights[il][e] for il in range(n_layers) for e in range(n_experts))
    total_kl_mass = sum(kl_gain_weights[il][e] for il in range(n_layers) for e in range(n_experts))
    total_ms_mass = sum(verify_ms_weights[il][e] for il in range(n_layers) for e in range(n_experts))
    per_layer_stats: list[dict] = []

    for il in range(n_layers):
        # 1) 昇格候補: 低ビットかつ (実測フリップ >= min_flips または KL 改善 > 0.05 nats)
        #    優先スコア = (flip_weight + 2.0 * kl_gain_weight + 0.002 * verify_ms_weight) / cost_mb
        #    ※単純な発動回数ではなく、実際に Top-1 修復・KL 改善・遅延削減に寄与した度合いでランク付け!
        prom_cands: list[tuple[float, float, float, float, int]] = []
        for e in range(n_experts):
            cur = tuple(old_modes[il][e])
            if avg_bits(cur) <= promote_max_bits and (flip_counts[il][e] >= min_flips or kl_gain_weights[il][e] >= 0.05):
                cost = expert_bytes(promote_target_tier, hidden_dim) - expert_bytes(cur, hidden_dim)
                if cost > 0:
                    cost_mb = cost / (1024.0 * 1024.0)
                    benefit = (
                        flip_weights[il][e]
                        + 2.0 * kl_gain_weights[il][e]
                        + 0.002 * verify_ms_weights[il][e]
                    ) / max(0.5, cost_mb)
                    prom_cands.append((benefit, flip_weights[il][e], kl_gain_weights[il][e], verify_ms_weights[il][e], e))
        prom_cands.sort(key=lambda t: (-t[0], -t[1], -t[2], t[4]))
        prom_cands = prom_cands[:max_promote_per_layer]

        # 2) 回収候補: 観測済み (routing >= min_safe_obs) + HARQ flip==0 + 無作為監査 flip==0 + 監査 KL 低い安全組のみ
        #    監査済み (a_c > 0) を未監査 (a_c == 0) より厳密に優先し、未監査を KL=0.0 扱いする抜け穴を塞ぐ
        dem_cands: list[tuple[int, float, int, int, tuple[int, ...], int]] = []
        for e in range(n_experts):
            if flip_counts[il][e] != 0 or audit_flip_counts[il][e] != 0:
                continue
            if routing_counts[il][e] < min_safe_obs:
                continue
            a_c = audit_counts[il][e]
            if a_c > 0:
                a_kl_mean = audit_kl_weights[il][e] / float(a_c)
                if a_kl_mean > max_audit_kl_for_demote:
                    continue
                audit_tier = 0  # 実監査で安全確認済み -> 最優先
            else:
                a_kl_mean = max_audit_kl_for_demote
                audit_tier = 1  # 未監査 -> 監査済みが尽きた場合のフォールバックのみ
            cur = tuple(old_modes[il][e])
            if cur == kTier4:
                tgt = kTier3
            elif cur == kTier3:
                tgt = kTier2
            elif cur == kTier5:
                tgt = kTier4
            else:
                continue
            saved = expert_bytes(cur, hidden_dim) - expert_bytes(tgt, hidden_dim)
            if saved > 0:
                dem_cands.append((audit_tier, a_kl_mean, routing_counts[il][e], e, tgt, saved))
        dem_cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

        layer_prom = 0
        layer_dem = 0
        dem_idx = 0
        credit_bytes = 0

        for _ben, fw, klw, msw, e_prom in prom_cands:
            cur_p = tuple(new_modes[il][e_prom])
            need = expert_bytes(promote_target_tier, hidden_dim) - expert_bytes(cur_p, hidden_dim)
            staged_dems: list[tuple[int, tuple[int, ...], int]] = []
            temp_credit = credit_bytes
            temp_idx = dem_idx
            while temp_credit < need and temp_idx < len(dem_cands):
                _at, _akl, _rc, e_dem, tgt_dem, saved = dem_cands[temp_idx]
                staged_dems.append((e_dem, tgt_dem, saved))
                temp_credit += saved
                temp_idx += 1
            if temp_credit < need:
                break
            for e_dem, tgt_dem, _saved in staged_dems:
                new_modes[il][e_dem] = list(tgt_dem)
                layer_dem += 1
            new_modes[il][e_prom] = list(promote_target_tier)
            layer_prom += 1
            promoted_flip_mass += fw
            promoted_kl_mass += klw
            promoted_ms_mass += msw
            credit_bytes = temp_credit - need
            dem_idx = temp_idx

        total_promoted += layer_prom
        total_demoted += layer_dem
        per_layer_stats.append({"layer": il, "promoted": layer_prom, "demoted": layer_dem, "saved_slack_bytes": credit_bytes})

    bytes_r1 = sum(expert_bytes(new_modes[il][e], hidden_dim) for il in range(n_layers) for e in range(n_experts))
    assert bytes_r1 <= bytes_r0, f"Zero-sum budget violated: r1={bytes_r1} > r0={bytes_r0}"

    summary = {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "bytes_r0": bytes_r0,
        "bytes_r1": bytes_r1,
        "delta_bytes": bytes_r1 - bytes_r0,
        "total_promoted": total_promoted,
        "total_demoted": total_demoted,
        "total_changed": total_promoted + total_demoted,
        "changed_pct": round(100.0 * (total_promoted + total_demoted) / float(n_layers * n_experts), 2),
        "promoted_flip_mass_pct": round(100.0 * promoted_flip_mass / max(1e-9, total_flip_mass), 2),
        "promoted_kl_mass_pct": round(100.0 * promoted_kl_mass / max(1e-9, total_kl_mass), 2),
        "promoted_ms_mass_pct": round(100.0 * promoted_ms_mass / max(1e-9, total_ms_mass), 2),
        "per_layer": per_layer_stats,
    }
    return new_modes, summary


def run_gate1() -> int:
    """CPU 単体 Gate-1: ゼロサム容量保証・未観測保護・無作為監査安全ゲート・KL/Flip複合優先順位を検証。"""
    n_l, n_e = 2, 12
    old_modes = []
    for _ in range(n_l):
        layer = [list(kTier4)] * 2 + [list(kTier3)] * 4 + [list(kTier1)] * 3 + [list(kTier0)] * 3
        old_modes.append(layer)
    # e=0,1 unobserved; e=2 has random-audit flip (MUST be protected from demotion!); e=3..5 safe observed
    rc = [[0, 0, 12, 20, 30, 40, 15, 2, 0, 10, 0, 0] for _ in range(n_l)]
    fc = [[0, 0, 0, 0, 0, 0, 4, 2, 0, 5, 0, 0] for _ in range(n_l)]
    fw = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.4, 0.0, 1.5, 0.0, 0.0] for _ in range(n_l)]
    vw = [[0.0] * n_e for _ in range(n_l)]
    klw = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.2, 0.0, 1.1, 0.0, 0.0] for _ in range(n_l)]
    msw = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 120.0, 40.0, 0.0, 200.0, 0.0, 0.0] for _ in range(n_l)]
    ac = [[0, 0, 3, 5, 5, 5, 0, 0, 0, 0, 0, 0] for _ in range(n_l)]
    afc = [[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0] for _ in range(n_l)]  # e=2 failed random audit!
    akl = [[0.0, 0.0, 0.12, 0.005, 0.004, 0.003, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(n_l)]

    new_modes, summ = reallocate_zero_sum(
        old_modes, rc, fc, fw, vw,
        kl_gain_weights=klw, verify_ms_weights=msw,
        audit_counts=ac, audit_flip_counts=afc, audit_kl_weights=akl,
        min_safe_obs=5,
    )
    assert summ["delta_bytes"] <= 0, f"delta_bytes > 0: {summ}"
    assert summ["total_promoted"] > 0 and summ["total_demoted"] > 0, f"no reallocation: {summ}"
    for il in range(n_l):
        # Unobserved (0,1,8,10,11) AND random-audit-flagged e=2 MUST be untouched!
        for e_prot in (0, 1, 2, 8, 10, 11):
            assert new_modes[il][e_prot] == old_modes[il][e_prot], f"protected expert {e_prot} mutated!"
        assert tuple(new_modes[il][9]) == kTier2, f"top offender not promoted: {new_modes[il][9]}"
        for e_hi in range(6):
            assert avg_bits(new_modes[il][e_hi]) >= 1.50 - 1e-6, "safe expert dropped below 1.50b!"
    print(f"[GATE-1 PASS] reallocate_ktr3_from_harq v2 (6-stat): promoted={summ['total_promoted']} demoted={summ['total_demoted']} delta_bytes={summ['delta_bytes']}B kl_mass={summ['promoted_kl_mass_pct']}%")
    flags_b = build_harq_expert_flags_bitmap(new_modes, fc, klw, base_max_bits=1.20)
    assert len(flags_b) == (n_l * n_e + 7) // 8
    # Promoted offender e=9 (now 1.50b > 1.20b!) MUST retain its 1-bit HARQ eligibility flag -> eliminates Middle-Tier Blind Spot!
    bit_idx = 0 * n_e + 9
    assert ((flags_b[bit_idx >> 3] >> (bit_idx & 7)) & 1) == 1, "promoted middle-tier offender lost HARQ flag!"
    print(f"[GATE-1 PASS] 1-bit per-expert HARQ flag bitmap ({len(flags_b)} B) preserves promoted middle-tier offenders")
    return 0


def build_harq_expert_flags_bitmap(
    modes: list[list[list[int]]],
    flip_counts: list[list[int]],
    kl_gain_weights: list[list[float]],
    base_max_bits: float = 1.20,
) -> bytes:
    """Pack 1-bit per-expert HARQ eligibility flags (15,360 experts -> 1,920 bytes).

    Decouples static resident bit-width from dynamic HARQ eligibility, structurally
    eliminating the Middle-Tier Blind Spot when offenders are promoted into 1.50b.
    """
    n_l = len(modes)
    n_e = len(modes[0]) if n_l > 0 else 0
    buf = bytearray((n_l * n_e + 7) // 8)
    for il in range(n_l):
        for e in range(n_e):
            if avg_bits(modes[il][e]) <= base_max_bits + 1e-4 or flip_counts[il][e] > 0 or kl_gain_weights[il][e] >= 0.05:
                b = il * n_e + e
                buf[b >> 3] |= (1 << (b & 7))
    return bytes(buf)


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-loop HARQ-guided +0 B KTR3 bit reallocation")
    ap.add_argument("--gate1", action="store_true", help="Run CPU Gate-1 self-test and exit")
    ap.add_argument("--r0-dir", type=Path, help="Round-0 KTR3 layer directory (trellis-L00..L39.bin)")
    ap.add_argument("--routing-counts", type=Path, help="Calibration LLAMA_TRELLIS_DUMP_ROUTING_COUNTS file")
    ap.add_argument("--flip-stats", type=Path, help="Calibration LLAMA_KTR4_DUMP_FLIP_STATS file")
    ap.add_argument("--out-bitmap", type=Path, help="Output Round-1 bitmap JSON for encode_ktr3_from_bitmap.py")
    ap.add_argument("--out-harq-flags", type=Path, help="Optional 1-bit per-expert HARQ flag bitmap (LLAMA_KTR4_EXPERT_FLAG_FILE)")
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--min-flips", type=int, default=1)
    ap.add_argument("--min-safe-obs", type=int, default=5)
    ap.add_argument("--max-promote-per-layer", type=int, default=24)
    ap.add_argument("--target-tier", choices=["tier2", "tier3"], default="tier2")
    args = ap.parse_args()

    if args.gate1:
        return run_gate1()

    if not (args.r0_dir and args.routing_counts and args.flip_stats and args.out_bitmap):
        ap.error("--r0-dir, --routing-counts, --flip-stats, and --out-bitmap are required")

    old_modes, n_exp, hdim = read_ktr3_dir_headers(args.r0_dir, args.n_layers)
    rc = load_routing_counts(args.routing_counts, args.n_layers, n_exp)
    fs = load_flip_stats(args.flip_stats, args.n_layers, n_exp)
    tgt = kTier2 if args.target_tier == "tier2" else kTier3

    new_modes, summary = reallocate_zero_sum(
        old_modes,
        rc,
        fs["flip_count"],
        fs["flip_weight"],
        fs["verify_weight"],
        kl_gain_weights=fs["kl_gain_weight"],
        verify_ms_weights=fs["verify_ms_weight"],
        audit_counts=fs["audit_count"],
        audit_flip_counts=fs["audit_flip_count"],
        audit_kl_weights=fs["audit_kl_weight"],
        min_flips=args.min_flips,
        min_safe_obs=args.min_safe_obs,
        max_promote_per_layer=args.max_promote_per_layer,
        promote_target_tier=tgt,
        hidden_dim=hdim,
    )

    out_doc: dict[str, object] = {
        "_schema": "kisn_ktr3_closedloop_bitmap_v1",
        "_r0_dir": str(args.r0_dir),
        "_summary": summary,
    }
    for il in range(args.n_layers):
        out_doc[str(il)] = {
            "layer": il,
            "pin_flags": [1] * n_exp,
            "block_modes": new_modes[il],
        }
    args.out_bitmap.parent.mkdir(parents=True, exist_ok=True)
    args.out_bitmap.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    if args.out_harq_flags:
        fb = build_harq_expert_flags_bitmap(new_modes, fs["flip_count"], fs["kl_gain_weight"], base_max_bits=1.20)
        args.out_harq_flags.parent.mkdir(parents=True, exist_ok=True)
        args.out_harq_flags.write_bytes(fb)
        print(f"[SAVED] {args.out_harq_flags} ({len(fb)} bytes)")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_layer"}, indent=2))
    print(f"[SAVED] {args.out_bitmap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
