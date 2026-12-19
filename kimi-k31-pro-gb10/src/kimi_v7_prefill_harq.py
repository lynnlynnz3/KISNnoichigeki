#!/usr/bin/env python3
"""KISNnoichigeki — Prefill-HARQ Controller (Method A Online + Method B Speculative + Hybrid).

責務 (Responsibility):
  - Kimi-K3.1-Pro (2.78T) のプリフィル TTFT を短縮するため、Decode 側 `ECC-KTR4` と同じ
    Type-II HARQ (高速常駐パス -> 必要箇所のみ選択再送) をプリフィル段階へ拡張する。
  - 4 モードを提供する (既定 `off` = 既存プリフィルと完全同一):
      1. `off`    : 既存プリフィル (`PREFILL_MAX_COLD` 固定) を無改変実行。
      2. `online` : 方式 A (1-Pass 層内露出 HARQ + Host DRAM 第 2 階層ホット +
                    プロンプト単位累積上限 + 同一層 Hot 演算 || Cold ストリーミング並列)。
      3. `spec`   : 方式 B (2-Pass 投機的 Prefill-HARQ)。Pass 1 を完全 0-Cold (VRAM のみ) で
                    走り、ホット被覆率・先頭トークンマージン・ドメイン厳格度で ACK/NACK 判定。
                    ACK 時は SSD 読込 0 B で即確定、NACK 時のみ全 92 層の不足上位 Expert を
                    マルチスレッド並列 NVMe RAID バーストで一括投入してから Pass 2 を実行する。
      4. `hybrid` : 方式 B (Pass 1 0-Cold 投機 + 並列 RAID バースト) と
                    方式 A (Pass 2 層内露出 HARQ + Hot||Cold 並列) を結合する。

所有権・同期・失敗条件 (Ownership / Sync / Failure Invariants):
  - `runner` と `drafter` の所有権は呼び出し側 (`KimiV7ServerEngine`) が保持する。
  - 並列 RAID バースト (`warm_dram_sq2_layer`) は純 CPU + ミューテックス保護された
    `HostDramSq2Cache` への書込のみ並列化し、GPU VRAM 昇格 (`preload_hot_experts`) は
    メインスレッドから層順に呼ぶことで CUDA ストリーム競合を構造的に排除する。
  - NACK による Pass 2 実行前には必ず `runner.reset_cache(decay_moe_shift=0)` と
    `drafter.reset_kv()` を呼び、直前に昇格したホット Expert を保持したまま KV/KDA のみ
    清浄な初期状態へ戻す。

ここでは扱わないこと (Out of Scope):
  - Decode ループの KTR4 4-bit 再検証 (`kimi_ktr4_automaton_ecc.py` が担当)。
  - C++ 層内露出判定カーネル本体 (`kimi_v7_tp8_loop.cpp` / `kimi_v7_moe_runtime.cu` が担当)。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

# ---- 名前付き定数 (単位明記・既定 OFF オプトイン規約) ----
kPrefillHarqModeOff = "off"
kPrefillHarqModeOnline = "online"
kPrefillHarqModeSpec = "spec"
kPrefillHarqModeHybrid = "hybrid"
kValidPrefillHarqModes = frozenset(
    {
        kPrefillHarqModeOff,
        kPrefillHarqModeOnline,
        kPrefillHarqModeSpec,
        kPrefillHarqModeHybrid,
    }
)

# 方式 A (1-Pass 層内露出 HARQ) 既定値
kDefaultOnlineExposureThresh = 0.22        # [probability mass ratio] これ未満なら層 ACK (NVMe 0)
kDefaultOnlineMidExposureThresh = 0.38     # [probability mass ratio] Tier-1 / Tier-2 NACK 境界
kDefaultOnlinePromptCapPerLayer = 4        # [experts/layer] 1 プロンプト全チャンク通算の層あたり上限

# 方式 B (2-Pass 投機的 Prefill-HARQ) 既定値
kDefaultAckHotCoverageProsePct = 82.0      # [percent] 通常対話で Pass 1 ACK を許可する最小ホット被覆率
kDefaultAckHotCoverageStrictPct = 90.0     # [percent] コード・数式プロンプトで ACK を許可する最小ホット被覆率
kDefaultAckMarginProse = 0.35              # [logit units] 通常対話で ACK を許可する先頭トークン Top1-Top2 差
kDefaultAckMarginStrict = 0.65             # [logit units] コード・数式で ACK を許可する先頭トークン Top1-Top2 差
kDefaultBurstMaxTotalExperts = 256         # [experts] NACK 時の全 92 層合計並列バースト上限 (~2.2 GiB)
kDefaultBurstMaxPerLayer = 6               # [experts/layer] NACK 時の 1 層あたりバースト上限
kDefaultBurstIoThreads = 4                 # [threads] 並列 NVMe -> DRAM バースト用ワーカ数
kDefaultBurstMinNeuralMass = 0.04          # [probability mass] バースト候補へ採択する最小無バイアス質量
kDefaultScoutMinScoreMargin = 0.05         # [sel_std 倍数] Scout 記録時の最小冷候補マージン


@dataclass(frozen=True)
class PrefillHarqConfig:
    """Prefill-HARQ 制御設定 (不変値オブジェクト)。"""

    mode: str = kPrefillHarqModeOff
    # 方式 A (C++ 層内露出ゲート + Hot||Cold 並列)
    online_exposure_thresh: float = kDefaultOnlineExposureThresh
    online_mid_exposure_thresh: float = kDefaultOnlineMidExposureThresh
    online_dram_free: bool = True
    online_prompt_cap_per_layer: int = kDefaultOnlinePromptCapPerLayer
    hot_cold_overlap: bool = True
    # 方式 B (2-Pass 投機的 Prefill-HARQ + 並列 RAID バースト)
    ack_hot_cov_prose_pct: float = kDefaultAckHotCoverageProsePct
    ack_hot_cov_strict_pct: float = kDefaultAckHotCoverageStrictPct
    ack_margin_prose: float = kDefaultAckMarginProse
    ack_margin_strict: float = kDefaultAckMarginStrict
    burst_max_total_experts: int = kDefaultBurstMaxTotalExperts
    burst_max_per_layer: int = kDefaultBurstMaxPerLayer
    burst_io_threads: int = kDefaultBurstIoThreads
    burst_min_neural_mass: float = kDefaultBurstMinNeuralMass
    scout_min_score_margin: float = kDefaultScoutMinScoreMargin
    burst_promote_vram: bool = True

    def normalized_mode(self) -> str:
        m = str(self.mode or kPrefillHarqModeOff).strip().lower()
        if m not in kValidPrefillHarqModes:
            raise ValueError(f"Unsupported prefill_harq mode={self.mode!r}; expected one of {sorted(kValidPrefillHarqModes)}")
        return m

    @property
    def enabled(self) -> bool:
        return self.normalized_mode() != kPrefillHarqModeOff

    @property
    def uses_method_a(self) -> bool:
        return self.normalized_mode() in (kPrefillHarqModeOnline, kPrefillHarqModeHybrid)

    @property
    def uses_method_b(self) -> bool:
        return self.normalized_mode() in (kPrefillHarqModeSpec, kPrefillHarqModeHybrid)


@dataclass
class PrefillHarqDecision:
    """方式 B Pass 1 終了後の ACK / NACK 判定結果。"""

    is_ack: bool
    reason: str
    is_strict_prompt: bool
    hot_coverage_pct: float
    first_token_margin: float
    required_hot_cov_pct: float
    required_margin: float


@dataclass
class PrefillHarqReport:
    """1 プロンプトの Prefill-HARQ 実測レポート (JSON メトリクスへそのまま出力可能)。"""

    mode: str
    decision: str  # "ack" | "nack" | "online_1pass" | "off"
    reason: str
    is_strict_prompt: bool
    passes_executed: int
    pass1_ms: float
    burst_dram_ms: float
    burst_vram_ms: float
    pass2_ms: float
    total_ms: float
    hot_coverage_pass1_pct: float
    first_token_margin_pass1: float
    burst_selected_experts: int
    burst_dram_loaded: int
    burst_vram_loaded: int
    method_a_layers_ack_delta: int = 0
    method_a_layers_nack_delta: int = 0
    method_a_dram_free_hits_delta: int = 0
    method_a_nvme_cold_delta: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "decision": self.decision,
            "reason": self.reason,
            "is_strict_prompt": bool(self.is_strict_prompt),
            "passes_executed": int(self.passes_executed),
            "pass1_ms": round(float(self.pass1_ms), 2),
            "burst_dram_ms": round(float(self.burst_dram_ms), 2),
            "burst_vram_ms": round(float(self.burst_vram_ms), 2),
            "pass2_ms": round(float(self.pass2_ms), 2),
            "total_ms": round(float(self.total_ms), 2),
            "hot_coverage_pass1_pct": round(float(self.hot_coverage_pass1_pct), 2),
            "first_token_margin_pass1": round(float(self.first_token_margin_pass1), 4),
            "burst_selected_experts": int(self.burst_selected_experts),
            "burst_dram_loaded": int(self.burst_dram_loaded),
            "burst_vram_loaded": int(self.burst_vram_loaded),
            "method_a_layers_ack_delta": int(self.method_a_layers_ack_delta),
            "method_a_layers_nack_delta": int(self.method_a_layers_nack_delta),
            "method_a_dram_free_hits_delta": int(self.method_a_dram_free_hits_delta),
            "method_a_nvme_cold_delta": int(self.method_a_nvme_cold_delta),
        }


def compute_top1_top2_margin_1d(logits: np.ndarray) -> float:
    """1 次元ロジット配列から `top1 - top2` マージンを O(V) で算出する。"""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        return 0.0
    top2_idx = np.argpartition(arr, -2)[-2:]
    v0 = float(arr[top2_idx[0]])
    v1 = float(arr[top2_idx[1]])
    return abs(v1 - v0)


def detect_strict_domain_prompt(prompt_text: str) -> bool:
    """プロンプト文からコード・数式・SQL・臨床用量など厳格ドメインかを軽量判定する (< 20 us)。"""
    if not prompt_text:
        return False
    low = prompt_text.lower()
    strict_markers = (
        "```",
        "__shfl",
        "cuda",
        "kernel",
        "def ",
        "fn ",
        "select ",
        "dense_rank",
        "postgresql",
        "mod ",
        "totient",
        "euler",
        "equation",
        "theorem",
        "mg/kg",
        "warfarin",
        "cyp3a",
        "方程式",
        "証明",
        "計算",
        "コード",
        "実装",
        "アルゴリズム",
    )
    if any(m in low for m in strict_markers):
        return True
    # 演算記号・コード記号の出現数で判定
    sym_hits = sum(prompt_text.count(ch) for ch in ("^", "{", "}", "()", "==", "->", ";"))
    return sym_hits >= 2


def evaluate_speculative_prefill_harq(
    *,
    hot_coverage_pct: float,
    first_token_margin: float,
    is_strict_prompt: bool,
    cfg: PrefillHarqConfig,
) -> PrefillHarqDecision:
    """方式 B Pass 1 (0-Cold 投機プリフィル) の観測値から ACK / NACK を決定論的に判定する。"""
    req_cov = float(cfg.ack_hot_cov_strict_pct if is_strict_prompt else cfg.ack_hot_cov_prose_pct)
    req_margin = float(cfg.ack_margin_strict if is_strict_prompt else cfg.ack_margin_prose)
    cov = float(hot_coverage_pct)
    margin = float(first_token_margin)

    if cov >= req_cov and margin >= req_margin:
        return PrefillHarqDecision(
            is_ack=True,
            reason="ack_hot_and_confident",
            is_strict_prompt=is_strict_prompt,
            hot_coverage_pct=cov,
            first_token_margin=margin,
            required_hot_cov_pct=req_cov,
            required_margin=req_margin,
        )
    if cov < req_cov and margin < req_margin:
        reason = "nack_low_cov_and_low_margin"
    elif cov < req_cov:
        reason = "nack_low_hot_coverage"
    else:
        reason = "nack_low_first_tok_margin"
    return PrefillHarqDecision(
        is_ack=False,
        reason=reason,
        is_strict_prompt=is_strict_prompt,
        hot_coverage_pct=cov,
        first_token_margin=margin,
        required_hot_cov_pct=req_cov,
        required_margin=req_margin,
    )


def select_burst_experts_from_collector(
    collector: Any,
    *,
    max_per_layer: int,
    max_total: int,
    min_neural_mass: float,
) -> dict[int, list[int]]:
    """`NeuralScoutCollector` の全 92 層冷候補を無バイアス質量降順で選抜し `{layer_idx: [exp_ids]}` を返す。"""
    layer_mass = getattr(collector, "_layer_mass", None)
    if not isinstance(layer_mass, dict) or max_total <= 0 or max_per_layer <= 0:
        return {}
    ranked: list[tuple[float, int, int]] = []
    for il_raw, exp_map in layer_mass.items():
        il = int(il_raw)
        if il < 1 or not isinstance(exp_map, dict):
            continue
        per_layer_items = [
            (float(mass), int(eid))
            for eid, mass in exp_map.items()
            if float(mass) >= float(min_neural_mass)
        ]
        per_layer_items.sort(key=lambda kv: (-kv[0], kv[1]))
        for mass, eid in per_layer_items[: int(max_per_layer)]:
            ranked.append((mass, il, eid))

    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected: dict[int, list[int]] = {}
    for _, il, eid in ranked[: int(max_total)]:
        selected.setdefault(il, []).append(eid)
    for il in selected:
        selected[il].sort()
    return selected


def execute_parallel_raid_burst(
    *,
    runner: Any,
    layer_to_exps: dict[int, list[int]],
    io_threads: int,
    promote_vram: bool,
) -> tuple[int, int, float, float]:
    """全層の不足 Expert 群を 2 段階並列バースト (Stage 1: 多層並列 NVMe->DRAM, Stage 2: DRAM->VRAM) で投入する。

    戻り値: `(dram_loaded, vram_loaded, dram_burst_ms, vram_burst_ms)`。
    """
    if not layer_to_exps:
        return 0, 0, 0.0, 0.0
    moe = getattr(runner, "moe", None)
    moe_dir = getattr(runner, "moe_dir", None)
    if moe is None or moe_dir is None:
        return 0, 0, 0.0, 0.0
    moe_root = Path(moe_dir)

    ordered_jobs: list[tuple[int, Path, list[int]]] = []
    for il in sorted(layer_to_exps.keys()):
        exps = layer_to_exps[il]
        if not exps:
            continue
        sq2_path = moe_root / f"layer_{il:02d}_h64sq2.bin"
        ordered_jobs.append((il, sq2_path, exps))
    if not ordered_jobs:
        return 0, 0, 0.0, 0.0

    # Stage 1: 純 CPU の `warm_dram_sq2_layer` を複数層並列で走らせ、NVMe RAID-0 キュー深度を飽和させる
    dram_loaded = 0
    t_dram0 = time.monotonic()
    has_warm_dram = bool(getattr(moe, "has_warm_dram_abi", False)) and hasattr(moe, "warm_dram_sq2_layer")
    if has_warm_dram:
        n_workers = max(1, min(int(io_threads), len(ordered_jobs)))
        if n_workers == 1:
            for il, sq2_path, exps in ordered_jobs:
                res = moe.warm_dram_sq2_layer(sq2_path, il, exps)
                dram_loaded += int(res.get("loaded", 0))
        else:
            def _warm_one(job: tuple[int, Path, list[int]]) -> int:
                il_j, p_j, e_j = job
                res_j = moe.warm_dram_sq2_layer(p_j, il_j, e_j)
                return int(res_j.get("loaded", 0))

            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="kisn-prefill-raid") as ex:
                for cnt in ex.map(_warm_one, ordered_jobs):
                    dram_loaded += int(cnt)
    dram_burst_ms = (time.monotonic() - t_dram0) * 1000.0

    # Stage 2: VRAM Protected Hot Zone へ高速 DMA 昇格 (DRAM 命中時は SSD 読込 0 回の PCIe 転送のみ)
    vram_loaded = 0
    t_vram0 = time.monotonic()
    if promote_vram and hasattr(moe, "preload_hot_experts"):
        for il, sq2_path, exps in ordered_jobs:
            res = moe.preload_hot_experts(sq2_path, il, exps)
            vram_loaded += int(res.get("loaded", res.get("loaded_count", 0)))
    vram_burst_ms = (time.monotonic() - t_vram0) * 1000.0
    return dram_loaded, vram_loaded, dram_burst_ms, vram_burst_ms


class PrefillHarqController:
    """方式 A (オンライン層内露出 HARQ) + 方式 B (2-Pass 投機的 Prefill-HARQ) 統合コントローラ。"""

    def __init__(self, cfg: PrefillHarqConfig) -> None:
        self.cfg = cfg
        self.mode = cfg.normalized_mode()
        self.prompts_total: int = 0
        self.prompts_ack: int = 0
        self.prompts_nack: int = 0
        self.total_burst_experts: int = 0
        self.total_pass1_ms: float = 0.0
        self.total_burst_ms: float = 0.0
        self.total_pass2_ms: float = 0.0
        self.last_report: PrefillHarqReport | None = None

    def configure_runtime(self, runner: Any) -> None:
        """起動時に C++ `c_loop` (方式 A) および CUDA `moe` (Hot||Cold 並列) へ設定を反映する。"""
        c_loop = getattr(runner, "_tp8_c_loop", None)
        if c_loop is not None and hasattr(c_loop, "set_prefill_harq_config"):
            c_loop.set_prefill_harq_config(
                enabled=self.cfg.uses_method_a,
                exposure_thresh=self.cfg.online_exposure_thresh,
                mid_exposure_thresh=self.cfg.online_mid_exposure_thresh,
                dram_free_enabled=self.cfg.online_dram_free,
                prompt_cap_per_layer=self.cfg.online_prompt_cap_per_layer,
            )
        moe = getattr(runner, "moe", None)
        if moe is not None and self.cfg.hot_cold_overlap and self.cfg.enabled:
            bridges = getattr(moe, "bridges", [moe])
            for b in bridges:
                lib = getattr(b, "lib", None)
                h = getattr(b, "handle", None)
                if lib is not None and h is not None and hasattr(lib, "kimi_v7_moe_set_hot_cold_overlap"):
                    import ctypes
                    lib.kimi_v7_moe_set_hot_cold_overlap.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                    lib.kimi_v7_moe_set_hot_cold_overlap.restype = ctypes.c_int32
                    lib.kimi_v7_moe_set_hot_cold_overlap(ctypes.c_void_p(int(h)), 1)

    def _snapshot_method_a_stats(self, runner: Any) -> dict[str, int]:
        c_loop = getattr(runner, "_tp8_c_loop", None)
        if c_loop is not None and hasattr(c_loop, "get_prefill_harq_stats"):
            return dict(c_loop.get_prefill_harq_stats())
        return {"layers_ack": 0, "layers_nack": 0, "dram_free_hits": 0, "nvme_cold_loaded": 0}

    def run_prefill(
        self,
        *,
        runner: Any,
        drafter: Any,
        prompt_ids: list[int],
        prompt_text: str,
        layers: list[int],
        aux_layer_ids: tuple[int, ...],
        prefill_fn: Callable[..., tuple[dict[str, Any], float, int]],
        collector_cls: Any,
        allow_cold_cap: bool,
        max_cold_override: int | None,
        pos_start: int = 0,
    ) -> tuple[dict[str, Any], PrefillHarqReport]:
        """設定モード (`online` / `spec` / `hybrid`) に従ってプリフィルを実行し `(pre_out, report)` を返す。"""
        t_all0 = time.monotonic()
        c_loop = getattr(runner, "_tp8_c_loop", None)
        if c_loop is not None and hasattr(c_loop, "reset_prefill_harq_prompt_budget"):
            c_loop.reset_prefill_harq_prompt_budget()

        st_before = self._snapshot_method_a_stats(runner)
        is_strict = detect_strict_domain_prompt(prompt_text)

        # ---- 1) 方式 A 単体 (`online`) ----
        if self.mode == kPrefillHarqModeOnline or pos_start > 0:
            t_p1 = time.monotonic()
            pre_out, _, _ = prefill_fn(
                runner=runner,
                drafter=drafter,
                token_ids=prompt_ids,
                pos_start=pos_start,
                layers=layers,
                aux_layer_ids=aux_layer_ids,
                verify_generation_guard=True,
                allow_cold_cap=allow_cold_cap,
                max_cold_override=max_cold_override,
            )
            p1_ms = (time.monotonic() - t_p1) * 1000.0
            st_after = self._snapshot_method_a_stats(runner)
            margin1 = compute_top1_top2_margin_1d(pre_out["logits"][0]) if "logits" in pre_out else 0.0
            rep = PrefillHarqReport(
                mode=self.mode,
                decision="online_1pass",
                reason="method_a_online_exposure_gate",
                is_strict_prompt=is_strict,
                passes_executed=1,
                pass1_ms=p1_ms,
                burst_dram_ms=0.0,
                burst_vram_ms=0.0,
                pass2_ms=0.0,
                total_ms=(time.monotonic() - t_all0) * 1000.0,
                hot_coverage_pass1_pct=100.0,
                first_token_margin_pass1=margin1,
                burst_selected_experts=0,
                burst_dram_loaded=0,
                burst_vram_loaded=0,
                method_a_layers_ack_delta=st_after["layers_ack"] - st_before["layers_ack"],
                method_a_layers_nack_delta=st_after["layers_nack"] - st_before["layers_nack"],
                method_a_dram_free_hits_delta=st_after["dram_free_hits"] - st_before["dram_free_hits"],
                method_a_nvme_cold_delta=st_after["nvme_cold_loaded"] - st_before["nvme_cold_loaded"],
            )
            self._record_report(rep)
            return pre_out, rep

        # ---- 2) 方式 B (`spec`) または ハイブリッド (`hybrid`): Pass 1 は完全 0-Cold 投機プリフィル ----
        collector = collector_cls(min_score_margin=self.cfg.scout_min_score_margin)
        t_p1 = time.monotonic()
        pre_p1, _, _ = prefill_fn(
            runner=runner,
            drafter=drafter,
            token_ids=prompt_ids,
            pos_start=0,
            layers=layers,
            aux_layer_ids=aux_layer_ids,
            verify_generation_guard=True,
            allow_cold_cap=True,
            max_cold_override=0,
            neural_scout_collector=collector,
        )
        p1_ms = (time.monotonic() - t_p1) * 1000.0

        hot_cov_p1 = float(collector.hot_coverage_pct) if getattr(collector, "observed_calls", 0) > 0 else 100.0
        margin_p1 = compute_top1_top2_margin_1d(pre_p1["logits"][0]) if "logits" in pre_p1 else 0.0
        dec = evaluate_speculative_prefill_harq(
            hot_coverage_pct=hot_cov_p1,
            first_token_margin=margin_p1,
            is_strict_prompt=is_strict,
            cfg=self.cfg,
        )

        if dec.is_ack:
            st_after = self._snapshot_method_a_stats(runner)
            rep = PrefillHarqReport(
                mode=self.mode,
                decision="ack",
                reason=dec.reason,
                is_strict_prompt=is_strict,
                passes_executed=1,
                pass1_ms=p1_ms,
                burst_dram_ms=0.0,
                burst_vram_ms=0.0,
                pass2_ms=0.0,
                total_ms=(time.monotonic() - t_all0) * 1000.0,
                hot_coverage_pass1_pct=hot_cov_p1,
                first_token_margin_pass1=margin_p1,
                burst_selected_experts=0,
                burst_dram_loaded=0,
                burst_vram_loaded=0,
                method_a_layers_ack_delta=st_after["layers_ack"] - st_before["layers_ack"],
                method_a_layers_nack_delta=st_after["layers_nack"] - st_before["layers_nack"],
                method_a_dram_free_hits_delta=st_after["dram_free_hits"] - st_before["dram_free_hits"],
                method_a_nvme_cold_delta=st_after["nvme_cold_loaded"] - st_before["nvme_cold_loaded"],
            )
            self._record_report(rep)
            return pre_p1, rep

        # ---- NACK: Pass 1 で収集した全 92 層の不足上位 Expert を並列 RAID バースト投入 -> Pass 2 実行 ----
        burst_map = select_burst_experts_from_collector(
            collector,
            max_per_layer=self.cfg.burst_max_per_layer,
            max_total=self.cfg.burst_max_total_experts,
            min_neural_mass=self.cfg.burst_min_neural_mass,
        )
        burst_selected = sum(len(v) for v in burst_map.values())
        dram_loaded, vram_loaded, dram_ms, vram_ms = execute_parallel_raid_burst(
            runner=runner,
            layer_to_exps=burst_map,
            io_threads=self.cfg.burst_io_threads,
            promote_vram=self.cfg.burst_promote_vram,
        )

        # 昇格したばかりのホット Expert 頻度を維持 (`decay_moe_shift=0`) しつつ KV/KDA のみ清浄リセット
        runner.reset_cache(decay_moe_shift=0)
        drafter.reset_kv()
        if c_loop is not None and hasattr(c_loop, "reset_prefill_harq_prompt_budget"):
            c_loop.reset_prefill_harq_prompt_budget()

        # Pass 2:
        #   - `spec`   : バースト投入済みホット群を 0-Cold (VRAM のみ) で高速再プリフィル
        #   - `hybrid` : 方式 A (層内露出 HARQ + DRAM 2 段 + Hot||Cold 並列) を有効にして
        #                Pass 1 の浅い層修復後に深い層で生じた二次ルーティング移動まで捕捉
        p2_max_cold = max_cold_override if self.mode == kPrefillHarqModeHybrid else 0
        t_p2 = time.monotonic()
        pre_p2, _, _ = prefill_fn(
            runner=runner,
            drafter=drafter,
            token_ids=prompt_ids,
            pos_start=0,
            layers=layers,
            aux_layer_ids=aux_layer_ids,
            verify_generation_guard=True,
            allow_cold_cap=True,
            max_cold_override=p2_max_cold,
        )
        p2_ms = (time.monotonic() - t_p2) * 1000.0
        st_after = self._snapshot_method_a_stats(runner)
        rep = PrefillHarqReport(
            mode=self.mode,
            decision="nack",
            reason=dec.reason,
            is_strict_prompt=is_strict,
            passes_executed=2,
            pass1_ms=p1_ms,
            burst_dram_ms=dram_ms,
            burst_vram_ms=vram_ms,
            pass2_ms=p2_ms,
            total_ms=(time.monotonic() - t_all0) * 1000.0,
            hot_coverage_pass1_pct=hot_cov_p1,
            first_token_margin_pass1=margin_p1,
            burst_selected_experts=burst_selected,
            burst_dram_loaded=dram_loaded,
            burst_vram_loaded=vram_loaded,
            method_a_layers_ack_delta=st_after["layers_ack"] - st_before["layers_ack"],
            method_a_layers_nack_delta=st_after["layers_nack"] - st_before["layers_nack"],
            method_a_dram_free_hits_delta=st_after["dram_free_hits"] - st_before["dram_free_hits"],
            method_a_nvme_cold_delta=st_after["nvme_cold_loaded"] - st_before["nvme_cold_loaded"],
        )
        self._record_report(rep)
        return pre_p2, rep

    def _record_report(self, rep: PrefillHarqReport) -> None:
        self.prompts_total += 1
        if rep.decision == "ack":
            self.prompts_ack += 1
        elif rep.decision == "nack":
            self.prompts_nack += 1
        self.total_burst_experts += rep.burst_selected_experts
        self.total_pass1_ms += rep.pass1_ms
        self.total_burst_ms += rep.burst_dram_ms + rep.burst_vram_ms
        self.total_pass2_ms += rep.pass2_ms
        self.last_report = rep

    def stats_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "enabled": bool(self.cfg.enabled),
            "prompts_total": int(self.prompts_total),
            "prompts_ack": int(self.prompts_ack),
            "prompts_nack": int(self.prompts_nack),
            "ack_rate_pct": round(
                (100.0 * self.prompts_ack / self.prompts_total) if self.prompts_total > 0 else 0.0, 2
            ),
            "total_burst_experts": int(self.total_burst_experts),
            "avg_pass1_ms": round(
                (self.total_pass1_ms / self.prompts_total) if self.prompts_total > 0 else 0.0, 2
            ),
            "avg_burst_ms": round(
                (self.total_burst_ms / self.prompts_nack) if self.prompts_nack > 0 else 0.0, 2
            ),
            "avg_pass2_ms": round(
                (self.total_pass2_ms / self.prompts_nack) if self.prompts_nack > 0 else 0.0, 2
            ),
            "last": self.last_report.to_dict() if self.last_report is not None else None,
        }
