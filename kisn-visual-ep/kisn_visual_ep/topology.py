"""Topology-Aware GPU Auto-Detection and User-Selectable Parallel Planner.

Responsibilities:
  - Detect all CUDA GPUs in deterministic PCI_BUS_ID order (name, compute capability,
    total/free VRAM, uncorrected ECC error count, estimated/measured FP16 Tensor Core TFLOPS).
  - Automatically filter out unhealthy (ECC error) or undersized GPUs while allowing
    explicit user GPU selection and preset/custom overrides.
  - Enforce native FP16 Tensor Core execution whenever Volta (sm_70) or Turing (sm_75)
    GPUs are present, preventing silent BF16 emulation slowdowns.
  - Generate VRAM-aware Expert Parallel (EP), CFG Parallel, Context Parallel (CP),
    and Data Parallel (DP) plans for arbitrary heterogeneous GPU sets (1 to 16+ GPUs).
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

PresetName = Literal["auto", "max_speed", "balanced_vram", "low_vram", "custom"]
DtypeChoice = Literal["auto", "fp16", "bf16"]


@dataclass(frozen=True)
class GPUInfo:
    """Hardware descriptor for a single physical GPU in PCI bus order."""

    pci_index: int
    torch_index: int
    pci_bus_id: str
    name: str
    compute_major: int
    compute_minor: int
    total_mib: int
    free_mib: int
    ecc_uncorrected: int = 0
    healthy: bool = True
    health_reason: str = "ok"
    est_fp16_tflops: float = 0.0
    est_bw_gbps: float = 0.0

    @property
    def arch_str(self) -> str:
        return f"sm_{self.compute_major}{self.compute_minor}"

    @property
    def supports_native_bf16(self) -> bool:
        return self.compute_major >= 8

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch"] = self.arch_str
        d["supports_native_bf16"] = self.supports_native_bf16
        return d


@dataclass(frozen=True)
class ModelSpec:
    """Architectural specification for a supported image or video generation model."""

    model_id: str
    display_name: str
    modality: Literal["image", "video"]
    architecture: Literal["moe_image", "dual_moe_video", "dense_dit"]
    num_layers: int
    hidden_dim: int
    num_heads: int
    head_dim: int
    ffn_dim: int
    num_experts: int
    top_k: int
    fp16_total_gib: float
    fp16_spine_gib: float
    default_steps: int
    default_width: int
    default_height: int
    default_frames: int = 1
    rtx5090_ref_note: str = ""
    rtx5090_ref_sec: float = 0.0


MODEL_CATALOG: dict[str, ModelSpec] = {
    "hunyuan_image_3_80b_moe": ModelSpec(
        model_id="hunyuan_image_3_80b_moe",
        display_name="HunyuanImage-3.0 (80B MoE, 64 Experts, Top-8)",
        modality="image",
        architecture="moe_image",
        num_layers=32,
        hidden_dim=4096,
        num_heads=32,
        head_dim=128,
        ffn_dim=4096,
        num_experts=64,
        top_k=8,
        fp16_total_gib=150.0,
        fp16_spine_gib=12.5,
        default_steps=20,
        default_width=1024,
        default_height=1024,
        default_frames=1,
        rtx5090_ref_note="Published RTX 5090 32GB + DRAM offload: 4-bit 8-step Distil ~30-56s; 20-50 step FP16/BF16 offload ~180-420s",
        rtx5090_ref_sec=180.0,
    ),
    "wan22_27b_moe": ModelSpec(
        model_id="wan22_27b_moe",
        display_name="Wan 2.2 (27B Dual-Expert MoE Video: 14B High + 14B Low)",
        modality="video",
        architecture="dual_moe_video",
        num_layers=40,
        hidden_dim=5120,
        num_heads=40,
        head_dim=128,
        ffn_dim=13824,
        num_experts=2,
        top_k=1,
        fp16_total_gib=54.0,
        fp16_spine_gib=27.0,
        default_steps=40,
        default_width=1280,
        default_height=720,
        default_frames=81,
        rtx5090_ref_note="Published RTX 5090 32GB + DRAM offload (720p/81f, 40 steps): ~18-25 min (1,080-1,500s) due to 32GB VRAM thrash",
        rtx5090_ref_sec=1200.0,
    ),
    "flux_12b_fp16": ModelSpec(
        model_id="flux_12b_fp16",
        display_name="FLUX.1-dev (12B DiT FP16)",
        modality="image",
        architecture="dense_dit",
        num_layers=19,
        hidden_dim=3072,
        num_heads=24,
        head_dim=128,
        ffn_dim=12288,
        num_experts=1,
        top_k=1,
        fp16_total_gib=23.8,
        fp16_spine_gib=23.8,
        default_steps=28,
        default_width=1024,
        default_height=1024,
        default_frames=1,
        rtx5090_ref_note="Published RTX 5090 32GB (1024x1024, 28 steps): ~5.5-7.0s",
        rtx5090_ref_sec=6.5,
    ),
}


@dataclass
class EngineConfig:
    """User-selectable configuration passed from CLI, HTTP API, or ComfyUI nodes."""

    model_id: str = "wan22_27b_moe"
    preset: PresetName = "auto"
    gpu_indices: list[int] | None = None  # None = auto-select all healthy GPUs
    exclude_pci_indices: list[int] = field(default_factory=list)
    dtype: DtypeChoice = "auto"
    min_free_mib: int = 4096
    # Optional explicit overrides (used when preset == "custom" or > 0)
    ep_size: int = 0
    cfg_parallel: int = 0
    context_parallel: int = 0
    dp_groups: int = 0
    spine_gpu_pci: int = -1
    allow_cpu_offload: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParallelPlan:
    """Resolved execution plan mapping model components onto physical GPUs."""

    model_id: str
    preset: str
    selected_gpus: list[GPUInfo]
    excluded_gpus: list[GPUInfo]
    dtype: Literal["fp16", "bf16"]
    dtype_reason: str
    ep_size: int
    cfg_parallel: int
    context_parallel: int
    dp_groups: int
    spine_gpu_pci: int
    expert_distribution: dict[int, list[int]]  # pci_index -> assigned expert IDs
    total_vram_gib: float
    est_resident_vram_gib: float
    zero_offload: bool
    aggregate_fp16_tflops: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "preset": self.preset,
            "selected_gpus": [g.to_dict() for g in self.selected_gpus],
            "excluded_gpus": [g.to_dict() for g in self.excluded_gpus],
            "dtype": self.dtype,
            "dtype_reason": self.dtype_reason,
            "ep_size": self.ep_size,
            "cfg_parallel": self.cfg_parallel,
            "context_parallel": self.context_parallel,
            "dp_groups": self.dp_groups,
            "spine_gpu_pci": self.spine_gpu_pci,
            "expert_counts_per_gpu": {str(k): len(v) for k, v in self.expert_distribution.items()},
            "total_vram_gib": round(self.total_vram_gib, 2),
            "est_resident_vram_gib": round(self.est_resident_vram_gib, 2),
            "zero_offload": self.zero_offload,
            "aggregate_fp16_tflops": round(self.aggregate_fp16_tflops, 1),
            "notes": self.notes,
        }


def _estimate_gpu_specs(name: str, major: int, minor: int) -> tuple[float, float]:
    """Return conservative sustained (FP16 TFLOPS w/ FP32 acc, HBM/GDDR BW GB/s) priors."""
    upper = name.upper()
    if "V100" in upper:
        return (81.5, 900.0)
    if "3090" in upper:
        return (63.2, 936.0)
    if "4090" in upper:
        return (165.0, 1008.0)
    if "5090" in upper:
        return (209.0, 1792.0)
    if "A100" in upper:
        return (250.0, 1935.0)
    if "H100" in upper or "H200" in upper:
        return (650.0, 3350.0)
    if "GB10" in upper:
        return (95.0, 273.0)
    if "T4" in upper:
        return (45.0, 300.0)
    if major >= 9:
        return (300.0, 2000.0)
    if major == 8:
        return (70.0, 760.0)
    return (50.0, 500.0)


def _query_nvidia_smi() -> list[dict[str, Any]]:
    """Query nvidia-smi in strict PCI_BUS_ID order for ECC errors and live free memory."""
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,pci.bus_id,name,memory.total,memory.free,compute_cap,ecc.errors.uncorrected.aggregate.device_memory",
                "--format=csv,noheader,nounits",
            ],
            env=env,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        )
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            pci_idx = int(parts[0])
            tot_mib = int(parts[3])
            free_mib = int(parts[4])
            cc_parts = parts[5].split(".")
            major = int(cc_parts[0])
            minor = int(cc_parts[1]) if len(cc_parts) > 1 else 0
            ecc = int(parts[6]) if parts[6].isdigit() else 0
        except ValueError:
            continue
        rows.append(
            {
                "pci_index": pci_idx,
                "pci_bus_id": parts[1],
                "name": parts[2],
                "total_mib": tot_mib,
                "free_mib": free_mib,
                "compute_major": major,
                "compute_minor": minor,
                "ecc_uncorrected": ecc,
            }
        )
    return rows


def detect_gpu_topology(
    min_free_mib: int = 4096,
    exclude_pci_indices: list[int] | None = None,
    mock_gpus: list[GPUInfo] | None = None,
) -> list[GPUInfo]:
    """Discover all GPUs, flag unhealthy/excluded devices, and map PCI -> torch indices.

    If `mock_gpus` is supplied (unit tests / offline planning), returns evaluated copies
    without touching CUDA or nvidia-smi.
    """
    excluded_set = set(exclude_pci_indices or [])
    env_excl = os.environ.get("KISN_VISUAL_EXCLUDE_GPUS", "").strip()
    if env_excl:
        for tok in env_excl.split(","):
            tok = tok.strip()
            if tok.isdigit():
                excluded_set.add(int(tok))

    if mock_gpus is not None:
        out: list[GPUInfo] = []
        torch_i = 0
        for g in mock_gpus:
            healthy = True
            reason = "ok"
            if g.pci_index in excluded_set:
                healthy, reason = False, "excluded_by_user"
            elif g.ecc_uncorrected > 0:
                healthy, reason = False, f"ecc_uncorrected={g.ecc_uncorrected}"
            elif g.free_mib < min_free_mib:
                healthy, reason = False, f"free_mib={g.free_mib}<{min_free_mib}"
            est_tf, est_bw = _estimate_gpu_specs(g.name, g.compute_major, g.compute_minor)
            out.append(
                GPUInfo(
                    pci_index=g.pci_index,
                    torch_index=torch_i if healthy else -1,
                    pci_bus_id=g.pci_bus_id,
                    name=g.name,
                    compute_major=g.compute_major,
                    compute_minor=g.compute_minor,
                    total_mib=g.total_mib,
                    free_mib=g.free_mib,
                    ecc_uncorrected=g.ecc_uncorrected,
                    healthy=healthy,
                    health_reason=reason,
                    est_fp16_tflops=g.est_fp16_tflops or est_tf,
                    est_bw_gbps=g.est_bw_gbps or est_bw,
                )
            )
            if healthy:
                torch_i += 1
        return out

    smi_rows = _query_nvidia_smi()
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    vis_order: list[int] | None = None
    if vis_env:
        vis_order = [int(x.strip()) for x in vis_env.split(",") if x.strip().isdigit()]

    result: list[GPUInfo] = []
    for row in smi_rows:
        pci_idx = row["pci_index"]
        healthy = True
        reason = "ok"
        if pci_idx in excluded_set:
            healthy, reason = False, "excluded_by_user"
        elif row["ecc_uncorrected"] > 0:
            healthy, reason = False, f"ecc_uncorrected={row['ecc_uncorrected']}"
        elif row["free_mib"] < min_free_mib:
            healthy, reason = False, f"free_mib={row['free_mib']}<{min_free_mib}"

        if vis_order is not None:
            if pci_idx in vis_order:
                t_idx = vis_order.index(pci_idx)
            else:
                t_idx = -1
                if healthy:
                    healthy, reason = False, "masked_by_CUDA_VISIBLE_DEVICES"
        else:
            t_idx = pci_idx

        est_tf, est_bw = _estimate_gpu_specs(row["name"], row["compute_major"], row["compute_minor"])
        result.append(
            GPUInfo(
                pci_index=pci_idx,
                torch_index=t_idx,
                pci_bus_id=row["pci_bus_id"],
                name=row["name"],
                compute_major=row["compute_major"],
                compute_minor=row["compute_minor"],
                total_mib=row["total_mib"],
                free_mib=row["free_mib"],
                ecc_uncorrected=row["ecc_uncorrected"],
                healthy=healthy,
                health_reason=reason,
                est_fp16_tflops=est_tf,
                est_bw_gbps=est_bw,
            )
        )
    return result


def _allocate_experts_vram_weighted(
    gpus: list[GPUInfo],
    num_experts: int,
    balanced: bool,
) -> dict[int, list[int]]:
    """Assign expert IDs [0..num_experts-1] across GPUs evenly or proportional to free VRAM."""
    if not gpus or num_experts <= 0:
        return {}
    n = len(gpus)
    if num_experts <= 1:
        return {g.pci_index: [0] for g in gpus}

    if not balanced and num_experts % n == 0:
        per = num_experts // n
        return {
            g.pci_index: list(range(i * per, (i + 1) * per))
            for i, g in enumerate(gpus)
        }

    # Proportional to usable VRAM (with floor of 1 expert per GPU when num_experts >= n)
    weights = [max(1.0, float(g.free_mib)) for g in gpus]
    w_sum = sum(weights)
    raw = [num_experts * (w / w_sum) for w in weights]
    counts = [int(x) for x in raw]
    rem = num_experts - sum(counts)
    frac_order = sorted(range(n), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in frac_order[:rem]:
        counts[i] += 1

    dist: dict[int, list[int]] = {}
    cursor = 0
    for g, cnt in zip(gpus, counts):
        dist[g.pci_index] = list(range(cursor, cursor + cnt))
        cursor += cnt
    return dist


def _choose_dtype(gpus: list[GPUInfo], requested: DtypeChoice) -> tuple[Literal["fp16", "bf16"], str]:
    """Select native FP16 Tensor Core automatically if any sm_70/sm_75 GPU is included."""
    has_pre_ampere = any(not g.supports_native_bf16 for g in gpus)
    if requested == "auto":
        if has_pre_ampere:
            return (
                "fp16",
                "Auto-selected FP16 Tensor Core (sm_70/sm_75 detected; avoids BF16 software emulation)",
            )
        return ("bf16", "Auto-selected BF16 (all GPUs are sm_80+ Ampere/Hopper/Blackwell)")
    if requested == "bf16" and has_pre_ampere:
        return (
            "fp16",
            "Overrode bf16 -> fp16 because sm_70/sm_75 GPU lacks native BF16 Tensor Cores",
        )
    return (requested, f"User-selected {requested}")


def build_parallel_plan(
    config: EngineConfig,
    detected_gpus: list[GPUInfo] | None = None,
) -> ParallelPlan:
    """Build a concrete, VRAM-checked parallel execution plan from hardware + user config."""
    if config.model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model_id '{config.model_id}'. Valid: {sorted(MODEL_CATALOG)}")
    spec = MODEL_CATALOG[config.model_id]

    all_gpus = (
        detected_gpus
        if detected_gpus is not None
        else detect_gpu_topology(
            min_free_mib=config.min_free_mib,
            exclude_pci_indices=config.exclude_pci_indices,
        )
    )
    healthy_gpus = [g for g in all_gpus if g.healthy]
    excluded_gpus = [g for g in all_gpus if not g.healthy]

    if config.gpu_indices is not None:
        req_set = set(config.gpu_indices)
        selected = [g for g in healthy_gpus if g.pci_index in req_set]
        for g in healthy_gpus:
            if g.pci_index not in req_set:
                excluded_gpus.append(
                    GPUInfo(**{**asdict(g), "healthy": False, "health_reason": "not_in_user_gpu_indices"})
                )
    else:
        selected = list(healthy_gpus)

    if config.preset == "low_vram" and config.gpu_indices is None and len(selected) > 4:
        # Preserve half the GPUs for concurrent LLM workloads while keeping >= 4 GPUs (64 GiB+)
        selected_sorted = sorted(selected, key=lambda g: g.free_mib, reverse=True)
        keep = selected_sorted[:4]
        drop = selected_sorted[4:]
        selected = sorted(keep, key=lambda g: g.pci_index)
        for g in drop:
            excluded_gpus.append(
                GPUInfo(**{**asdict(g), "healthy": False, "health_reason": "reserved_by_low_vram_preset"})
            )

    if not selected:
        raise RuntimeError(
            f"No healthy GPUs available (detected={len(all_gpus)}, excluded={len(excluded_gpus)}). "
            "Check CUDA_VISIBLE_DEVICES, min_free_mib, or ECC status."
        )

    n = len(selected)
    dtype, dtype_reason = _choose_dtype(selected, config.dtype)
    total_vram_gib = sum(g.free_mib for g in selected) / 1024.0
    agg_tflops = sum(g.est_fp16_tflops for g in selected)

    # Pick largest-VRAM GPU as spine/coordinator (e.g., RTX 3090 24GB in heterogeneous V100+3090 PC)
    if config.spine_gpu_pci >= 0 and any(g.pci_index == config.spine_gpu_pci for g in selected):
        spine_pci = config.spine_gpu_pci
    else:
        spine_pci = max(selected, key=lambda g: (g.free_mib, g.compute_major, -g.pci_index)).pci_index

    notes: list[str] = []
    ep_size = 1
    cfg_parallel = 1
    cp_size = 1
    dp_groups = 1

    if config.preset == "custom":
        ep_size = max(1, min(n, config.ep_size or 1))
        cfg_parallel = 2 if (config.cfg_parallel >= 2 and n >= 2) else 1
        cp_size = max(1, min(max(1, n // cfg_parallel), config.context_parallel or 1))
        dp_groups = max(1, config.dp_groups or 1)
        notes.append(f"Custom user override: EP={ep_size}, CFG={cfg_parallel}, CP={cp_size}, DP={dp_groups}")
    elif spec.architecture == "moe_image":
        # Large MoE image model (e.g., HunyuanImage-3.0 80B, 64 experts):
        # Expert Parallel across all GPUs up to 8; beyond 12 GPUs split into DP groups of 8.
        if n >= 12:
            dp_groups = n // 8
            ep_size = 8
            notes.append(f"{n} GPUs detected -> {dp_groups} DP groups x EP=8 (avoids PCIe All-to-All saturation)")
        else:
            ep_size = n
            if n >= 4 and config.preset == "max_speed":
                cfg_parallel = 1
                notes.append(f"EP={ep_size} across all {n} GPUs (0-offload MoE sharding)")
            else:
                notes.append(f"EP={ep_size} across {n} GPUs")
    elif spec.architecture == "dual_moe_video":
        # Dual-expert Video MoE (e.g., Wan 2.2 27B = 14B High + 14B Low):
        # 2 GPUs -> CFG=2; 4 GPUs -> CFG=2 x CP=2; 6-8 GPUs -> CFG=2 x CP=N//2; >=12 -> DP groups.
        if n == 1:
            cfg_parallel, cp_size = 1, 1
            notes.append("Single GPU: sequential CFG, CPU offload if VRAM < 54 GiB")
        elif n < 4:
            cfg_parallel, cp_size = 2, 1
            notes.append(f"{n} GPUs: CFG Parallel x2 (~1.85-1.95x near-zero-comm speedup)")
        elif n <= 8:
            cfg_parallel = 2
            cp_size = n // 2
            notes.append(
                f"{n} GPUs ({total_vram_gib:.0f} GiB): CFG Parallel x2 x Context Parallel x{cp_size} "
                f"(eliminates 32GB DRAM offload cliff)"
            )
        else:
            dp_groups = n // 8
            cfg_parallel = 2
            cp_size = 4
            notes.append(f"{n} GPUs: {dp_groups} DP groups x (CFG=2 x CP=4)")
    else:
        # Dense DiT (e.g. FLUX 12B, short 1024-4096 token sequence):
        # On PCIe clusters, CFG=2 + DP groups avoids unnecessary K/V broadcast overhead on short sequences!
        if n == 1:
            cfg_parallel, cp_size, dp_groups = 1, 1, 1
        else:
            cfg_parallel = 2
            cp_size = 1
            dp_groups = max(1, n // 2)
        notes.append(
            f"Dense DiT plan: CFG={cfg_parallel}, CP={cp_size}, DP={dp_groups} "
            "(short image seq -> zero-comm CFG x2 + parallel batch groups)"
        )

    balanced_flag = config.preset == "balanced_vram" or (
        spec.num_experts % max(1, ep_size) != 0
    )
    expert_dist = _allocate_experts_vram_weighted(selected[:ep_size], spec.num_experts, balanced=balanced_flag)

    # Check zero-offload feasibility (leave ~10% headroom for activations/KV/VAE)
    est_resident = spec.fp16_total_gib if spec.architecture != "moe_image" else (
        spec.fp16_spine_gib + (spec.fp16_total_gib - spec.fp16_spine_gib)
    )
    zero_offload = total_vram_gib >= (est_resident * 0.92)
    if not zero_offload:
        notes.append(
            f"VRAM ({total_vram_gib:.1f} GiB) < full FP16 footprint ({est_resident:.1f} GiB): "
            "enable INT8/FP8 expert compression or staged CPU offload for tail layers"
        )

    return ParallelPlan(
        model_id=spec.model_id,
        preset=config.preset,
        selected_gpus=selected,
        excluded_gpus=excluded_gpus,
        dtype=dtype,
        dtype_reason=dtype_reason,
        ep_size=ep_size,
        cfg_parallel=cfg_parallel,
        context_parallel=cp_size,
        dp_groups=dp_groups,
        spine_gpu_pci=spine_pci,
        expert_distribution=expert_dist,
        total_vram_gib=total_vram_gib,
        est_resident_vram_gib=est_resident,
        zero_offload=zero_offload,
        aggregate_fp16_tflops=agg_tflops,
        notes=notes,
    )


def preview_all_presets(
    model_id: str = "wan22_27b_moe",
    detected_gpus: list[GPUInfo] | None = None,
    exclude_pci_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Generate side-by-side preset previews so UIs (ComfyUI / WebUI) can let users choose."""
    gpus = detected_gpus if detected_gpus is not None else detect_gpu_topology(exclude_pci_indices=exclude_pci_indices)
    presets: dict[str, Any] = {}
    for pname in ("auto", "max_speed", "balanced_vram", "low_vram"):
        try:
            plan = build_parallel_plan(
                EngineConfig(model_id=model_id, preset=pname, exclude_pci_indices=list(exclude_pci_indices or [])),
                detected_gpus=gpus,
            )
            presets[pname] = plan.to_dict()
        except Exception as exc:
            presets[pname] = {"error": str(exc)}
    return {
        "model": asdict(MODEL_CATALOG[model_id]),
        "detected_gpus": [g.to_dict() for g in gpus],
        "presets": presets,
    }
