"""Topology-Aware GPU Discovery, ECC/Thermal Health Filter, and Parallel SfM Planner.

このファイルの責務 / Responsibilities:
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` 固定で全 GPU の PCI バス番号、計算能力 (`sm_70` / `sm_86` 等)、
    空き VRAM、温度、未訂正 ECC エラー数、使用中 VRAM を取得する。
  - ECC 異常・高温 (サーマル異常カード含む)・空き VRAM 不足の GPU を自動除外し、
    不健全 GPU への CUDA コンテキスト作成（メモリ確保）を未然に防ぐ。
  - ユーザー選択可能なプリセット (`auto`, `v100_only`, `max_speed`, `custom`) から
    マルチ GPU SfM 実行計画 (`SfMParallelPlan`) を構築する。

ここでは扱わないこと / Out of scope:
  - CUDA カーネルの起動および PyTorch GPU コンテキストの初期化（本モジュールは
    `nvidia-smi` の読み取りのみを行い、除外 GPU へ一切触れない）。
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

PresetName = Literal["auto", "v100_only", "v100_4", "max_speed", "custom"]
BAPrecisionChoice = Literal["auto", "fp64", "fp32"]

# ---------------------------------------------------------------------------
# 名前付き定数（単位付き） / Named constants with explicit units
# ---------------------------------------------------------------------------
NVIDIA_SMI_TIMEOUT_SECONDS: float = 10.0
DEFAULT_MIN_FREE_MIB: int = 4096
DEFAULT_MAX_IDLE_TEMP_C: int = 42
DEFAULT_MAX_OPERATING_TEMP_C: int = 72
DEFAULT_MAX_EXISTING_USED_MIB: int = 12288
MIN_NATIVE_FP64_MAJOR_VOLTA: int = 7
MIN_NATIVE_FP64_MINOR_VOLTA: int = 0
MIB_PER_GIB: float = 1024.0
ESTIMATED_OCULINK_GEN3_X4_GBPS: float = 3.0

# 既知のサーマル異常 PCI バス ID を環境変数で追加除外できるようにする。
# Unhealthy / thermal-fault PCI bus IDs can also be passed via environment variable.
ENV_EXCLUDE_PCI_INDICES: str = "KISN_SFM_EXCLUDE_GPUS"
ENV_EXCLUDE_PCI_BUS_IDS: str = "KISN_SFM_EXCLUDE_BUS_IDS"
ENV_MAX_IDLE_TEMP_C: str = "KISN_SFM_MAX_IDLE_TEMP_C"


@dataclass(frozen=True)
class GPUInfo:
    """PCI バス順での単一物理 GPU のハードウェア情報および健全性状態。"""

    pci_index: int
    torch_index: int
    pci_bus_id: str
    name: str
    compute_major: int
    compute_minor: int
    total_mib: int
    free_mib: int
    used_mib: int = 0
    temperature_c: int = 0
    ecc_uncorrected: int = 0
    healthy: bool = True
    health_reason: str = "ok"
    est_fp16_tflops: float = 0.0
    est_fp64_tflops: float = 0.0
    est_bw_gbps: float = 0.0
    uuid: str = ""

    @property
    def arch_str(self) -> str:
        """Return CUDA SM architecture string (e.g., 'sm_70', 'sm_86')."""
        return f"sm_{self.compute_major}{self.compute_minor}"

    @property
    def is_v100(self) -> bool:
        """Return True if this device is a Volta Tesla V100 (sm_70)."""
        return (
            self.compute_major == MIN_NATIVE_FP64_MAJOR_VOLTA
            and self.compute_minor == MIN_NATIVE_FP64_MINOR_VOLTA
            and "V100" in self.name.upper()
        )

    @property
    def has_high_rate_fp64(self) -> bool:
        """Return True on workstation/datacenter GPUs with 1:2 FP64:FP32 throughput."""
        upper = self.name.upper()
        return any(tag in upper for tag in ("V100", "A100", "H100", "H200", "B200"))

    def to_dict(self) -> dict[str, Any]:
        """Serialize GPU descriptor to JSON-compatible dictionary."""
        data = asdict(self)
        data["arch"] = self.arch_str
        data["is_v100"] = self.is_v100
        data["has_high_rate_fp64"] = self.has_high_rate_fp64
        return data


@dataclass
class SfMEngineConfig:
    """マルチ GPU FlashSfM 実行のユーザー選択構成。

    User-selectable configuration passed from CLI or Python callers.
    """

    preset: PresetName = "auto"
    gpu_indices: list[int] | None = None
    exclude_pci_indices: list[int] = field(default_factory=list)
    exclude_pci_bus_ids: list[str] = field(default_factory=list)
    min_free_mib: int = DEFAULT_MIN_FREE_MIB
    max_idle_temp_c: int = DEFAULT_MAX_IDLE_TEMP_C
    max_existing_used_mib: int = DEFAULT_MAX_EXISTING_USED_MIB
    ba_precision: BAPrecisionChoice = "auto"
    enable_distributed_ba: bool = True
    enable_distributed_vote: bool = True
    locality_pair_sharding: bool = True
    coordinator_gpu_pci: int = -1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SfMParallelPlan:
    """確定済みマルチ GPU SfM 実行計画（安全フィルタ結果と通信戦略を含む）。"""

    preset: str
    selected_gpus: list[GPUInfo]
    excluded_gpus: list[GPUInfo]
    coordinator_gpu_pci: int
    cuda_visible_devices_pci: str
    cuda_visible_devices_uuid: str
    ba_precision: Literal["fp64", "fp32"]
    ba_precision_reason: str
    enable_distributed_ba: bool
    enable_distributed_vote: bool
    locality_pair_sharding: bool
    total_vram_gib: float
    aggregate_fp16_tflops: float
    aggregate_fp64_tflops: float
    est_aggregate_pcie_gbps: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "num_selected_gpus": len(self.selected_gpus),
            "selected_pci_indices": [g.pci_index for g in self.selected_gpus],
            "excluded_pci_indices": [g.pci_index for g in self.excluded_gpus],
            "coordinator_gpu_pci": self.coordinator_gpu_pci,
            "cuda_visible_devices_pci": self.cuda_visible_devices_pci,
            "cuda_visible_devices_uuid": self.cuda_visible_devices_uuid,
            "ba_precision": self.ba_precision,
            "ba_precision_reason": self.ba_precision_reason,
            "enable_distributed_ba": self.enable_distributed_ba,
            "enable_distributed_vote": self.enable_distributed_vote,
            "locality_pair_sharding": self.locality_pair_sharding,
            "total_vram_gib": round(self.total_vram_gib, 2),
            "aggregate_fp16_tflops": round(self.aggregate_fp16_tflops, 1),
            "aggregate_fp64_tflops": round(self.aggregate_fp64_tflops, 1),
            "est_aggregate_pcie_gbps": round(self.est_aggregate_pcie_gbps, 1),
            "selected_gpus": [g.to_dict() for g in self.selected_gpus],
            "excluded_gpus": [g.to_dict() for g in self.excluded_gpus],
            "notes": self.notes,
        }


def _estimate_gpu_specs(name: str, major: int, minor: int) -> tuple[float, float, float]:
    """GPU 名称・世代から保守的な (FP16 TFLOPS, FP64 TFLOPS, メモリ帯域 GB/s) を返す。"""
    upper = name.upper()
    if "V100" in upper:
        return (112.0, 7.8, 900.0)
    if "3090" in upper:
        return (71.0, 0.56, 936.0)
    if "4090" in upper:
        return (165.0, 1.29, 1008.0)
    if "5090" in upper:
        return (209.0, 1.64, 1792.0)
    if "A100" in upper:
        return (312.0, 9.7, 1935.0)
    if "H100" in upper or "H200" in upper:
        return (750.0, 34.0, 3350.0)
    if major >= 9:
        return (300.0, 10.0, 2000.0)
    if major == 8:
        return (70.0, 0.5, 760.0)
    return (50.0, 1.0, 500.0)


def _normalize_bus_id(bus_id: str) -> str:
    """PCI バス ID 文字列を小文字の標準形式へ正規化する。"""
    return bus_id.strip().lower()


def _parse_int_or_zero(token: str) -> int:
    """nvidia-smi の数値項目（[N/A] 等を含む）を安全に整数へ変換する。"""
    clean = token.strip()
    if clean.isdigit():
        return int(clean)
    return 0


def query_nvidia_smi_rows() -> list[dict[str, Any]]:
    """`CUDA_DEVICE_ORDER=PCI_BUS_ID` で nvidia-smi から物理 GPU 一覧（UUID 含む）を取得する。

    重要な耐障害性 / Resilience invariant:
      マルチ OCuLink 構成で 1 枚の GPU がバス脱落 (Xid 79 / Unknown Error) しても、
      `nvidia-smi` は残りの健全 GPU の CSV 行を標準出力へ出すため `check=False` で
      全健全行を安全に読み取り、エラー行に現れた脱落 GPU は `off_bus=True` として
      除外リストへ自動登録する。
    """
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    query_fields = ",".join(
        [
            "index",
            "pci.bus_id",
            "uuid",
            "name",
            "memory.total",
            "memory.free",
            "memory.used",
            "compute_cap",
            "temperature.gpu",
            "ecc.errors.uncorrected.aggregate.device_memory",
        ]
    )
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"],
            env=env,
            text=True,
            capture_output=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for line in combined.splitlines():
        sline = line.strip()
        if not sline:
            continue
        # 例: "Unable to determine the device handle for GPU9: 0000:63:00.0: Unknown Error"
        if "Unable to determine the device handle for GPU" in sline:
            try:
                after_gpu = sline.split("GPU", 1)[1]
                idx_str, rest = after_gpu.split(":", 1)
                pci_idx = int(idx_str.strip())
                bus_tok = rest.strip().split(": Unknown")[0].strip()
                if len(bus_tok.split(":")[0]) == 4:
                    bus_tok = "0000" + bus_tok
                rows.append(
                    {
                        "pci_index": pci_idx,
                        "pci_bus_id": bus_tok,
                        "uuid": "",
                        "name": "OFF_BUS_GPU",
                        "total_mib": 0,
                        "free_mib": 0,
                        "used_mib": 0,
                        "compute_major": 0,
                        "compute_minor": 0,
                        "temperature_c": 999,
                        "ecc_uncorrected": 0,
                        "off_bus": True,
                    }
                )
            except Exception:
                pass
            continue

        parts = [p.strip() for p in sline.split(",")]
        if len(parts) < 10:
            continue
        try:
            pci_idx = int(parts[0])
            total_mib = int(parts[4])
            free_mib = int(parts[5])
            used_mib = int(parts[6])
            cc_tokens = parts[7].split(".")
            major = int(cc_tokens[0])
            minor = int(cc_tokens[1]) if len(cc_tokens) > 1 else 0
            temp_c = _parse_int_or_zero(parts[8])
            ecc_unc = _parse_int_or_zero(parts[9])
        except ValueError:
            continue
        rows.append(
            {
                "pci_index": pci_idx,
                "pci_bus_id": parts[1],
                "uuid": parts[2],
                "name": parts[3],
                "total_mib": total_mib,
                "free_mib": free_mib,
                "used_mib": used_mib,
                "compute_major": major,
                "compute_minor": minor,
                "temperature_c": temp_c,
                "ecc_uncorrected": ecc_unc,
                "off_bus": False,
            }
        )
    rows.sort(key=lambda r: r["pci_index"])
    return rows


def _evaluate_gpu_health(
    *,
    pci_index: int,
    pci_bus_id: str,
    free_mib: int,
    used_mib: int,
    temperature_c: int,
    ecc_uncorrected: int,
    excluded_indices: set[int],
    excluded_bus_ids: set[str],
    min_free_mib: int,
    max_idle_temp_c: int,
    max_existing_used_mib: int,
) -> tuple[bool, str]:
    """単一 GPU の安全・健全性判定を行う。

    重要 / Safety invariant:
      ECC エラー・サーマル異常（高温アイドル）・他ジョブ占有中 GPU を
      CUDA 初期化より前に除外することで、異常カード (例: 0000:41:00.0) を
      0 MiB のまま完全に保護する。
    """
    if pci_index in excluded_indices:
        return (False, "excluded_by_user_index")
    if _normalize_bus_id(pci_bus_id) in excluded_bus_ids:
        return (False, f"excluded_by_bus_id={pci_bus_id}")
    if ecc_uncorrected > 0:
        return (False, f"ecc_uncorrected={ecc_uncorrected}")
    if temperature_c > max_idle_temp_c:
        return (False, f"thermal_guard_temp_c={temperature_c}>{max_idle_temp_c}")
    if used_mib > max_existing_used_mib:
        return (False, f"busy_used_mib={used_mib}>{max_existing_used_mib}")
    if free_mib < min_free_mib:
        return (False, f"free_mib={free_mib}<{min_free_mib}")
    return (True, "ok")


def detect_gpu_topology(
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
    max_idle_temp_c: int | None = None,
    max_existing_used_mib: int = DEFAULT_MAX_EXISTING_USED_MIB,
    exclude_pci_indices: list[int] | None = None,
    exclude_pci_bus_ids: list[str] | None = None,
    mock_gpus: list[GPUInfo] | None = None,
) -> list[GPUInfo]:
    """全 GPU を検出し、ECC・温度・VRAM の健全性フィルタ結果と torch 番号を返す。

    テスト用途 / Test-only parameter:
      `mock_gpus` を渡した場合は nvidia-smi を呼ばず、単体テスト用の仮想構成で判定する。
    """
    env_temp = os.environ.get(ENV_MAX_IDLE_TEMP_C, "").strip()
    if max_idle_temp_c is None:
        effective_max_temp_c = int(env_temp) if env_temp.isdigit() else DEFAULT_MAX_IDLE_TEMP_C
    else:
        effective_max_temp_c = max_idle_temp_c

    excluded_indices: set[int] = set(exclude_pci_indices or [])
    raw_excl_idx = os.environ.get(ENV_EXCLUDE_PCI_INDICES, "").strip()
    if raw_excl_idx:
        for tok in raw_excl_idx.split(","):
            if tok.strip().isdigit():
                excluded_indices.add(int(tok.strip()))

    excluded_bus_ids: set[str] = {_normalize_bus_id(b) for b in (exclude_pci_bus_ids or []) if b.strip()}
    raw_excl_bus = os.environ.get(ENV_EXCLUDE_PCI_BUS_IDS, "").strip()
    if raw_excl_bus:
        for tok in raw_excl_bus.split(","):
            if tok.strip():
                excluded_bus_ids.add(_normalize_bus_id(tok))

    if mock_gpus is not None:
        evaluated: list[GPUInfo] = []
        next_torch_idx = 0
        for gpu in mock_gpus:
            healthy, reason = _evaluate_gpu_health(
                pci_index=gpu.pci_index,
                pci_bus_id=gpu.pci_bus_id,
                free_mib=gpu.free_mib,
                used_mib=gpu.used_mib,
                temperature_c=gpu.temperature_c,
                ecc_uncorrected=gpu.ecc_uncorrected,
                excluded_indices=excluded_indices,
                excluded_bus_ids=excluded_bus_ids,
                min_free_mib=min_free_mib,
                max_idle_temp_c=effective_max_temp_c,
                max_existing_used_mib=max_existing_used_mib,
            )
            fp16_tf, fp64_tf, bw_gbps = _estimate_gpu_specs(gpu.name, gpu.compute_major, gpu.compute_minor)
            evaluated.append(
                GPUInfo(
                    pci_index=gpu.pci_index,
                    torch_index=next_torch_idx if healthy else -1,
                    pci_bus_id=gpu.pci_bus_id,
                    name=gpu.name,
                    compute_major=gpu.compute_major,
                    compute_minor=gpu.compute_minor,
                    total_mib=gpu.total_mib,
                    free_mib=gpu.free_mib,
                    used_mib=gpu.used_mib,
                    temperature_c=gpu.temperature_c,
                    ecc_uncorrected=gpu.ecc_uncorrected,
                    healthy=healthy,
                    health_reason=reason,
                    est_fp16_tflops=gpu.est_fp16_tflops or fp16_tf,
                    est_fp64_tflops=gpu.est_fp64_tflops or fp64_tf,
                    est_bw_gbps=gpu.est_bw_gbps or bw_gbps,
                )
            )
            if healthy:
                next_torch_idx += 1
        return evaluated

    rows = query_nvidia_smi_rows()
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    vis_tokens: list[str] | None = [tok.strip() for tok in vis_env.split(",") if tok.strip()] if vis_env else None

    result: list[GPUInfo] = []
    for row in rows:
        pci_idx = row["pci_index"]
        if row.get("off_bus"):
            healthy, reason = False, "bus_fault_off_bus_xid79"
        else:
            healthy, reason = _evaluate_gpu_health(
                pci_index=pci_idx,
                pci_bus_id=row["pci_bus_id"],
                free_mib=row["free_mib"],
                used_mib=row["used_mib"],
                temperature_c=row["temperature_c"],
                ecc_uncorrected=row["ecc_uncorrected"],
                excluded_indices=excluded_indices,
                excluded_bus_ids=excluded_bus_ids,
                min_free_mib=min_free_mib,
                max_idle_temp_c=effective_max_temp_c,
                max_existing_used_mib=max_existing_used_mib,
            )

        if vis_tokens is not None:
            uuid_str = row.get("uuid", "")
            if uuid_str and uuid_str in vis_tokens:
                torch_idx = vis_tokens.index(uuid_str)
            elif str(pci_idx) in vis_tokens:
                torch_idx = vis_tokens.index(str(pci_idx))
            else:
                torch_idx = -1
                if healthy:
                    healthy, reason = False, "masked_by_CUDA_VISIBLE_DEVICES"
        else:
            torch_idx = pci_idx if healthy else -1

        fp16_tf, fp64_tf, bw_gbps = _estimate_gpu_specs(row["name"], row["compute_major"], row["compute_minor"])
        result.append(
            GPUInfo(
                pci_index=pci_idx,
                torch_index=torch_idx,
                pci_bus_id=row["pci_bus_id"],
                name=row["name"],
                compute_major=row["compute_major"],
                compute_minor=row["compute_minor"],
                total_mib=row["total_mib"],
                free_mib=row["free_mib"],
                used_mib=row["used_mib"],
                temperature_c=row["temperature_c"],
                ecc_uncorrected=row["ecc_uncorrected"],
                healthy=healthy,
                health_reason=reason,
                est_fp16_tflops=fp16_tf,
                est_fp64_tflops=fp64_tf,
                est_bw_gbps=bw_gbps,
                uuid=row.get("uuid", ""),
            )
        )
    return result


def _choose_ba_precision(
    selected_gpus: list[GPUInfo],
    requested: BAPrecisionChoice,
) -> tuple[Literal["fp64", "fp32"], str]:
    """Volta V100 等の高速 FP64 GPU が揃う場合はネイティブ FP64 Schur BA を自動選択する。"""
    all_high_fp64 = all(g.has_high_rate_fp64 for g in selected_gpus)
    if requested == "auto":
        if all_high_fp64:
            return (
                "fp64",
                "Auto-selected native FP64 Schur-complement BA (all selected GPUs have 1:2 FP64 hardware, e.g. V100)",
            )
        return (
            "fp32",
            "Auto-selected FP32 Schur-complement BA (heterogeneous/consumer GPUs with 1:64 FP64 detected)",
        )
    return (requested, f"User-selected {requested} Schur-complement BA")


def build_sfm_parallel_plan(
    config: SfMEngineConfig,
    detected_gpus: list[GPUInfo] | None = None,
) -> SfMParallelPlan:
    """ハードウェア検出結果とユーザー設定からマルチ GPU SfM 実行計画を構築する。

    出力 / Output:
      選定 GPU、除外 GPU、推奨 `CUDA_VISIBLE_DEVICES` 文字列、BA 精度、
      分散ステージ有効化フラグを含む `SfMParallelPlan`。
    失敗時の扱い / Failure handling:
      健全な GPU が 0 枚の場合は `RuntimeError` を送出し、異常 GPU での強行実行を防ぐ。
    """
    all_gpus = (
        detected_gpus
        if detected_gpus is not None
        else detect_gpu_topology(
            min_free_mib=config.min_free_mib,
            max_idle_temp_c=config.max_idle_temp_c,
            max_existing_used_mib=config.max_existing_used_mib,
            exclude_pci_indices=config.exclude_pci_indices,
            exclude_pci_bus_ids=config.exclude_pci_bus_ids,
        )
    )
    healthy = [g for g in all_gpus if g.healthy]
    excluded = [g for g in all_gpus if not g.healthy]

    if config.gpu_indices is not None:
        req_set = set(config.gpu_indices)
        selected = [g for g in healthy if g.pci_index in req_set]
        for g in healthy:
            if g.pci_index not in req_set:
                excluded.append(
                    GPUInfo(**{**asdict(g), "healthy": False, "health_reason": "not_in_user_gpu_indices"})
                )
    elif config.preset in ("v100_only", "v100_4"):
        v100_healthy = sorted([g for g in healthy if g.is_v100], key=lambda g: (g.temperature_c, g.pci_index))
        if config.preset == "v100_4":
            selected = sorted(v100_healthy[:4], key=lambda g: g.pci_index)
            selected_ids = {g.pci_index for g in selected}
            for g in healthy:
                if g.pci_index not in selected_ids:
                    reason = "filtered_by_v100_4_cap" if g.is_v100 else "filtered_by_v100_4_preset"
                    excluded.append(GPUInfo(**{**asdict(g), "healthy": False, "health_reason": reason}))
        else:
            selected = sorted(v100_healthy, key=lambda g: g.pci_index)
            for g in healthy:
                if not g.is_v100:
                    excluded.append(
                        GPUInfo(**{**asdict(g), "healthy": False, "health_reason": "filtered_by_v100_only_preset"})
                    )
    else:
        selected = list(healthy)

    if not selected:
        raise RuntimeError(
            f"No healthy GPUs available for preset='{config.preset}' "
            f"(detected={len(all_gpus)}, excluded={len(excluded)}). "
            "Check CUDA_VISIBLE_DEVICES, temperature/ECC health, or --gpus."
        )

    # プリセットに応じて並べ替え（max_speed はスループット優先、その他は PCI 順）
    if config.preset == "max_speed":
        selected = sorted(selected, key=lambda g: (-g.est_fp16_tflops, g.pci_index))
    else:
        selected = sorted(selected, key=lambda g: g.pci_index)

    if config.coordinator_gpu_pci >= 0 and any(g.pci_index == config.coordinator_gpu_pci for g in selected):
        coordinator_pci = config.coordinator_gpu_pci
    else:
        coordinator_pci = max(selected, key=lambda g: (g.free_mib, g.est_fp64_tflops, -g.pci_index)).pci_index

    ba_precision, ba_reason = _choose_ba_precision(selected, config.ba_precision)
    total_vram_gib = sum(g.free_mib for g in selected) / MIB_PER_GIB
    agg_fp16 = sum(g.est_fp16_tflops for g in selected)
    agg_fp64 = sum(g.est_fp64_tflops for g in selected)
    agg_pcie = len(selected) * ESTIMATED_OCULINK_GEN3_X4_GBPS
    cuda_vis = ",".join(str(g.pci_index) for g in selected)
    cuda_vis_uuid = ",".join(g.uuid for g in selected if g.uuid) if all(g.uuid for g in selected) else cuda_vis

    notes = [
        f"Selected {len(selected)} healthy GPU(s) in PCI_BUS_ID order: [{cuda_vis}]",
        f"Stage 1 (Image-Parallel SIFT): 0 B GPU-to-GPU communication during extraction; uint8 descriptor compression (2x PCIe reduction)",
        f"Stage 2 (Expert-Parallel Vote/Match/5-pt RANSAC): locality-aware pair sharding; returns compact verified poses + packed inliers only",
        f"Stage 3 (Global Solver + Distributed {ba_precision.upper()} Schur BA): interleaved 3D-track sharding across {len(selected)} GPU(s)",
    ]
    if excluded:
        excl_summary = ", ".join(f"GPU {g.pci_index} ({g.health_reason})" for g in excluded)
        notes.append(f"Safely excluded {len(excluded)} GPU(s): {excl_summary}")

    return SfMParallelPlan(
        preset=config.preset,
        selected_gpus=selected,
        excluded_gpus=excluded,
        coordinator_gpu_pci=coordinator_pci,
        cuda_visible_devices_pci=cuda_vis,
        cuda_visible_devices_uuid=cuda_vis_uuid,
        ba_precision=ba_precision,
        ba_precision_reason=ba_reason,
        enable_distributed_ba=config.enable_distributed_ba and len(selected) > 1,
        enable_distributed_vote=config.enable_distributed_vote and len(selected) > 1,
        locality_pair_sharding=config.locality_pair_sharding,
        total_vram_gib=total_vram_gib,
        aggregate_fp16_tflops=agg_fp16,
        aggregate_fp64_tflops=agg_fp64,
        est_aggregate_pcie_gbps=agg_pcie,
        notes=notes,
    )


def preview_all_presets(
    detected_gpus: list[GPUInfo] | None = None,
    exclude_pci_indices: list[int] | None = None,
    exclude_pci_bus_ids: list[str] | None = None,
    max_idle_temp_c: int = DEFAULT_MAX_IDLE_TEMP_C,
) -> dict[str, Any]:
    """全プリセット (`auto`, `v100_only`, `max_speed`) の実行計画を一覧生成する。"""
    gpus = (
        detected_gpus
        if detected_gpus is not None
        else detect_gpu_topology(
            max_idle_temp_c=max_idle_temp_c,
            exclude_pci_indices=exclude_pci_indices,
            exclude_pci_bus_ids=exclude_pci_bus_ids,
        )
    )
    presets: dict[str, Any] = {}
    for preset_name in ("auto", "v100_only", "v100_4", "max_speed"):
        try:
            plan = build_sfm_parallel_plan(
                SfMEngineConfig(
                    preset=preset_name,
                    exclude_pci_indices=list(exclude_pci_indices or []),
                    exclude_pci_bus_ids=list(exclude_pci_bus_ids or []),
                    max_idle_temp_c=max_idle_temp_c,
                ),
                detected_gpus=gpus,
            )
            presets[preset_name] = plan.to_dict()
        except Exception as exc:
            presets[preset_name] = {"error": str(exc)}
    return {
        "detected_gpus": [g.to_dict() for g in gpus],
        "presets": presets,
    }
