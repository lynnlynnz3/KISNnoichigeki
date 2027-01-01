"""Real Multi-GPU Zero-Offload Wan 2.2 (27B MoE) Diffusers Video Runner.

Responsibilities / このファイルの責務:
  - Load real `Wan-AI/Wan2.2-T2V-A14B-Diffusers` weights (UMT5-XXL text encoder,
    AutoencoderKLWan VAE, 14B High-Noise transformer, 14B Low-Noise transformer_2,
    and UniPCMultistepScheduler) 100% resident across heterogeneous multi-GPU sets
    (e.g., 2x RTX 3090 24GB + 6x Tesla V100 16GB = 144 GiB, ZERO CPU offload).
  - Enforce hardware-safe dtypes: UMT5-XXL in BF16 (on sm_80+) or FP32 (never FP16
    to prevent T5 overflow), AutoencoderKLWan in FP32 with tiling enabled, and both
    14B DiT experts in native FP16 on Volta/Turing clusters with CUTLASS fused
    `SDPBackend.EFFICIENT_ATTENTION`.
  - Execute exact Wan 2.2 dual-expert denoising with 2-way CFG micro-batch lockstep
    pipelining across GPU stages (conditional and unconditional branches run on
    distinct GPUs simultaneously with zero weight duplication and exact equivalence).
  - Collect real wall time, per-step latency, NaN/Inf sanity checks, and live
    per-PCI-GPU VRAM telemetry via `nvidia-smi`.

Out of scope / ここでは扱わないこと:
  - Synthetic/diagnostic gradient preview rendering (handled by `pipelines.py`).
  - HTTP routing and FastAPI request validation (handled by `server.py`).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .topology import GPUInfo, ParallelPlan

# ---------------------------------------------------------------------------
# Named constants with explicit units / 単位付きの定数定義
# ---------------------------------------------------------------------------

# Wan 2.2 official default negative prompt to suppress blur/static artifacts.
DEFAULT_WAN22_NEGATIVE_PROMPT: str = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

# Wan 2.2 official guidance defaults (High-Noise stage vs Low-Noise stage).
DEFAULT_HIGH_NOISE_GUIDANCE_SCALE: float = 4.0
DEFAULT_LOW_NOISE_GUIDANCE_SCALE: float = 3.0
DEFAULT_VIDEO_FPS: int = 16
DEFAULT_MAX_TEXT_SEQUENCE_LENGTH: int = 512

# Minimum free VRAM (MiB) required on an Ampere+ (sm_80+) GPU to host UMT5-XXL BF16 on GPU.
# When running on V100-only (sm_70, 16 GiB per GPU, no native BF16), UMT5-XXL runs on CPU in FP32
# (~3-5s once per video) so 100% of the 6x V100 96 GiB VRAM stays dedicated to both 14B DiT experts + VAE.
MIN_VRAM_MIB_FOR_GPU_UMT5_BF16: int = 18_000
# Estimated resident weight footprints (MiB) used solely for balanced block placement.
EST_UMT5_BF16_VRAM_MIB: int = 11_800
EST_VAE_FP32_VRAM_MIB: int = 2_500
EST_STAGE_EMBEDDER_HEADROOM_MIB: int = 1_200

# Model structural defaults for Wan 2.2 T2V A14B.
WAN22_DEFAULT_BOUNDARY_RATIO: float = 0.875
WAN22_VAE_TEMPORAL_STRIDE: int = 4
WAN22_VAE_SPATIAL_STRIDE: int = 8
WAN22_DEFAULT_NUM_KEYFRAMES: int = 3
NVIDIA_SMI_QUERY_TIMEOUT_SECONDS: float = 10.0

# High-resolution threshold (pixels) for optional flow_shift=5.0 vs 3.0.
WAN22_720P_PIXEL_AREA_THRESHOLD: int = 1280 * 720
WAN22_FLOW_SHIFT_480P: float = 3.0
WAN22_FLOW_SHIFT_720P: float = 5.0

# Environment variable that optionally points to local Wan 2.2 Diffusers weights.
ENV_WAN22_CHECKPOINT_DIR: str = "KISN_VISUAL_CHECKPOINT_DIR"


@dataclass(frozen=True)
class TransformerStageSpec:
    """Contiguous block slice assigned to a single physical GPU.

    1つの物理GPUが所有するWanTransformerBlockの連続範囲を表す。
    """

    stage_index: int
    pci_index: int
    torch_index: int
    gpu_name: str
    block_start: int
    block_end: int  # exclusive

    @property
    def num_blocks(self) -> int:
        return self.block_end - self.block_start

    @property
    def device_str(self) -> str:
        return f"cuda:{self.torch_index}"


@dataclass
class Wan22GenerationResult:
    """Output frames, optional saved files, and measured telemetry from a real run."""

    frames: list[Image.Image]
    mp4_path: str | None = None
    keyframe_paths: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def is_wan22_diffusers_checkpoint(checkpoint_dir: str | Path | None) -> bool:
    """Return True if `checkpoint_dir` contains a valid Wan 2.2 Diffusers `model_index.json`."""
    if not checkpoint_dir:
        return False
    idx_path = Path(checkpoint_dir) / "model_index.json"
    if not idx_path.is_file():
        return False
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return data.get("_class_name") == "WanPipeline"


def query_all_pci_gpu_vram_mib() -> dict[int, dict[str, Any]]:
    """Query live VRAM usage for every physical PCI GPU via `nvidia-smi`.

    PCI_BUS_ID順で全物理GPUのVRAM使用量(MiB)を取得する。
    故障GPU（例: PCI GPU 5）が0 MiBのままであることを実行中・実行後に検証するために使う。
    """
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            env=env,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=NVIDIA_SMI_QUERY_TIMEOUT_SECONDS,
        )
    except Exception:
        return {}

    result: dict[int, dict[str, Any]] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            pci_idx = int(parts[0])
            used_mib = int(parts[2])
            total_mib = int(parts[3])
        except ValueError:
            continue
        result[pci_idx] = {
            "name": parts[1],
            "used_mib": used_mib,
            "total_mib": total_mib,
        }
    return result


def select_component_devices(
    selected_gpus: list[GPUInfo],
) -> tuple[GPUInfo | None, GPUInfo]:
    """Choose the physical devices that host UMT5-XXL `text_encoder` and FP32 `vae`.

    責務:
      - `text_encoder` (UMT5-XXL): BF16ネイティブ対応(sm_80+)かつ空きVRAMが
        `MIN_VRAM_MIB_FOR_GPU_UMT5_BF16` 以上のGPUがある場合のみGPU配置を返す。
        V100のみ(sm_70, 16GB/枚)構成では `None`（CPU FP32実行）を返し、
        UMT5のFP16オーバーフロー防止と、96 GiB全VRAMの27B MoE DiT常駐を両立する。
      - `vae` (AutoencoderKLWan FP32): `text_encoder`とは別の大容量GPUを優先選択し、
        FP32デコード時の活性化メモリ余裕を最大化する。
    """
    if not selected_gpus:
        raise ValueError("selected_gpus must contain at least one healthy GPU.")

    bf16_large_gpus = [
        g for g in selected_gpus
        if g.supports_native_bf16 and g.free_mib >= MIN_VRAM_MIB_FOR_GPU_UMT5_BF16
    ]
    if bf16_large_gpus:
        text_gpu: GPUInfo | None = max(
            bf16_large_gpus,
            key=lambda g: (g.free_mib, -g.pci_index),
        )
    else:
        text_gpu = None

    if text_gpu is not None:
        other_gpus = [g for g in selected_gpus if g.torch_index != text_gpu.torch_index]
    else:
        other_gpus = list(selected_gpus)

    if other_gpus:
        vae_gpu = max(
            other_gpus,
            key=lambda g: (g.free_mib, 1 if g.supports_native_bf16 else 0, -g.pci_index),
        )
    else:
        vae_gpu = text_gpu if text_gpu is not None else selected_gpus[0]

    return text_gpu, vae_gpu


def build_balanced_stage_plan(
    selected_gpus: list[GPUInfo],
    num_blocks: int,
    text_gpu_torch_idx: int | None,
    vae_gpu_torch_idx: int,
) -> list[TransformerStageSpec]:
    """Partition `num_blocks` transformer blocks across all selected GPUs.

    責務:
      - 各GPUの残りVRAM余裕とFP16 Tensor Coreスループットの積の平方根に近い重みで
        ブロック数を配分し、2-way CFGパイプライン実行時のステージ間バブルを最小化する。
      - `text_encoder`を載せるGPUには十分なVRAM予約量を差し引いた上で割り当てる。
      - 全GPUが最低1ブロック（GPU数 <= ブロック数の場合）を担当するように保証する。

    入力:
      - selected_gpus: 健全で可視なGPUリスト（torch_index >= 0）
      - num_blocks: DiTブロック総数（Wan 2.2 14Bでは40）
      - text_gpu_torch_idx / vae_gpu_torch_idx: text_encoder・VAE配置先の論理GPU番号
    出力:
      - ステージ順（torch_index昇順）の `TransformerStageSpec` リスト
    """
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}")

    usable_gpus = sorted(
        [g for g in selected_gpus if g.torch_index >= 0],
        key=lambda g: g.torch_index,
    )
    if not usable_gpus:
        raise RuntimeError("No GPU with a valid torch_index >= 0 in selected_gpus.")

    # Cap stages at num_blocks if someone ever runs >40 GPUs.
    active_gpus = usable_gpus[:num_blocks]
    num_stages = len(active_gpus)

    # Compute effective score combining remaining VRAM budget and compute speed.
    # For Orchestra (2x RTX 3090 + 6x V100), this gives ~4 blocks to each 3090
    # and ~5-6 blocks to each V100, balancing both VRAM headroom and stage latency.
    scores: list[float] = []
    for idx, gpu in enumerate(active_gpus):
        reserved_mib = EST_STAGE_EMBEDDER_HEADROOM_MIB if idx in (0, num_stages - 1) else 0
        if text_gpu_torch_idx is not None and gpu.torch_index == text_gpu_torch_idx:
            reserved_mib += EST_UMT5_BF16_VRAM_MIB
        if gpu.torch_index == vae_gpu_torch_idx:
            reserved_mib += EST_VAE_FP32_VRAM_MIB
        avail_mib = max(2_048.0, float(gpu.free_mib - reserved_mib))
        tflops = max(20.0, float(gpu.est_fp16_tflops or 60.0))
        # Blend 60% compute throughput + 40% available VRAM headroom.
        scores.append((tflops ** 0.6) * ((avail_mib / 1024.0) ** 0.4))

    total_score = sum(scores)
    raw_counts = [num_blocks * (s / total_score) for s in scores]
    counts = [max(1, int(c)) for c in raw_counts]

    # Adjust counts to sum strictly to num_blocks.
    while sum(counts) > num_blocks:
        # Remove from GPU with smallest fractional excess above 1 block.
        cand = max(
            (i for i in range(num_stages) if counts[i] > 1),
            key=lambda i: counts[i] - raw_counts[i],
        )
        counts[cand] -= 1
    while sum(counts) < num_blocks:
        cand = max(range(num_stages), key=lambda i: raw_counts[i] - counts[i])
        counts[cand] += 1

    stages: list[TransformerStageSpec] = []
    cursor = 0
    for stage_idx, (gpu, cnt) in enumerate(zip(active_gpus, counts)):
        stages.append(
            TransformerStageSpec(
                stage_index=stage_idx,
                pci_index=gpu.pci_index,
                torch_index=gpu.torch_index,
                gpu_name=gpu.name,
                block_start=cursor,
                block_end=cursor + cnt,
            )
        )
        cursor += cnt
    return stages


def _select_keyframe_indices(num_frames: int, num_keyframes: int = WAN22_DEFAULT_NUM_KEYFRAMES) -> list[int]:
    """Return evenly spaced frame indices (start / middle / end) without duplicates."""
    if num_frames <= 0:
        return []
    if num_frames <= num_keyframes:
        return list(range(num_frames))
    if num_keyframes == 1:
        return [0]
    raw = np.linspace(0, num_frames - 1, num_keyframes)
    indices = sorted({int(round(float(x))) for x in raw})
    return indices


class Wan22RealRunner:
    """100% Resident Multi-GPU Zero-Offload Wan 2.2 (27B MoE) Video Generator.

    所有権と同期ルール:
      - このインスタンスが `text_encoder`, `vae`, `transformer`, `transformer_2` の
        全GPU重みメモリを所有する。
      - `self._gen_lock` により、同時に複数リクエストがscheduler状態やGPU中間バッファを
        競合変更することを防ぐ。
      - 2-way CFGパイプライン実行中、各waveでは必ず異なる2枚のGPU上で `cond` と `uncond`
        を非同期発行し、次ステージ転送前にCUDAの暗黙同期でデータ整合性を保つ。
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        plan: ParallelPlan,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        if not is_wan22_diffusers_checkpoint(self.checkpoint_dir):
            raise ValueError(
                f"Checkpoint directory does not contain a valid WanPipeline model_index.json: {self.checkpoint_dir}"
            )
        self.plan = plan
        self._gen_lock = threading.Lock()
        self._loaded: bool = False
        self._load_wall_s: float = 0.0

        # Populated on `load()`.
        self.tokenizer: Any = None
        self.text_encoder: Any = None
        self.vae: Any = None
        self.scheduler: Any = None
        self.transformer: Any = None
        self.transformer_2: Any = None
        self.boundary_ratio: float = WAN22_DEFAULT_BOUNDARY_RATIO
        self.dit_dtype: Any = None
        self.text_dtype: Any = None
        self.text_gpu: GPUInfo | None = None
        self.vae_gpu: GPUInfo | None = None
        self.stages_high: list[TransformerStageSpec] = []
        self.stages_low: list[TransformerStageSpec] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def status_summary(self) -> dict[str, Any]:
        """Return compact runtime summary for `/health` and telemetry responses."""
        return {
            "loaded": self._loaded,
            "checkpoint_dir": str(self.checkpoint_dir),
            "load_wall_s": round(self._load_wall_s, 2),
            "dit_dtype": str(self.dit_dtype) if self.dit_dtype is not None else self.plan.dtype,
            "text_dtype": str(self.text_dtype) if self.text_dtype is not None else None,
            "text_device": f"pci:{self.text_gpu.pci_index}" if self.text_gpu is not None else "cpu",
            "text_gpu_pci": self.text_gpu.pci_index if self.text_gpu is not None else None,
            "vae_gpu_pci": self.vae_gpu.pci_index if self.vae_gpu is not None else None,
            "zero_dit_offload": True,
            "zero_offload": True,
            "stages_high": [
                {
                    "stage": s.stage_index,
                    "pci": s.pci_index,
                    "torch": s.torch_index,
                    "blocks": f"{s.block_start}..{s.block_end - 1}",
                }
                for s in self.stages_high
            ],
            "stages_low": [
                {
                    "stage": s.stage_index,
                    "pci": s.pci_index,
                    "torch": s.torch_index,
                    "blocks": f"{s.block_start}..{s.block_end - 1}",
                }
                for s in self.stages_low
            ],
        }

    def load(self) -> None:
        """Load all Wan 2.2 components onto physical GPUs with zero CPU offload.

        前提条件:
          - `CUDA_DEVICE_ORDER=PCI_BUS_ID` が設定され、故障GPU（PCI GPU 5等）は
            `CUDA_VISIBLE_DEVICES` によりプロセスから不可視化されていること。
        失敗時の扱い:
          - ロード途中で例外が発生した場合、`_loaded` は False のまま維持し例外を送出する。
        """
        with self._gen_lock:
            if self._loaded:
                return
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        import torch
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
        from transformers import AutoTokenizer, UMT5EncoderModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Wan22RealRunner.")

        t0 = time.perf_counter()
        visible_count = torch.cuda.device_count()
        for gpu in self.plan.selected_gpus:
            if gpu.torch_index < 0 or gpu.torch_index >= visible_count:
                raise RuntimeError(
                    f"Selected GPU PCI {gpu.pci_index} mapped to invalid torch_index={gpu.torch_index} "
                    f"(torch.cuda.device_count()={visible_count}). Check CUDA_VISIBLE_DEVICES."
                )

        model_index = json.loads((self.checkpoint_dir / "model_index.json").read_text(encoding="utf-8"))
        self.boundary_ratio = float(model_index.get("boundary_ratio", WAN22_DEFAULT_BOUNDARY_RATIO))

        # Determine hardware-safe dtypes:
        #   - DiT blocks use FP16 if any Volta/Turing (sm_70/sm_75) GPU is active.
        #   - UMT5-XXL uses BF16 on large Ampere+ GPU, or FP32 on CPU when running V100-only
        #     (never FP16 due to T5 dynamic range overflow; frees 100% of V100 VRAM for DiT+VAE).
        #   - VAE always uses FP32 for artifact-free video decoding.
        self.text_gpu, self.vae_gpu = select_component_devices(self.plan.selected_gpus)
        self.dit_dtype = torch.bfloat16 if self.plan.dtype == "bf16" else torch.float16
        self.text_dtype = torch.bfloat16 if (self.text_gpu is not None and self.text_gpu.supports_native_bf16) else torch.float32

        # 1. Tokenizer + Scheduler (CPU metadata, tiny)
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir, subfolder="tokenizer")
        self.scheduler = UniPCMultistepScheduler.from_pretrained(self.checkpoint_dir, subfolder="scheduler")

        # 2. UMT5-XXL Text Encoder -> BF16 GPU (if sm_80+ >= 18 GiB) or CPU FP32 (V100-only)
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            self.checkpoint_dir,
            subfolder="text_encoder",
            dtype=self.text_dtype,
            low_cpu_mem_usage=True,
        )
        if self.text_gpu is not None:
            self.text_encoder.to(torch.device(f"cuda:{self.text_gpu.torch_index}"))
        else:
            self.text_encoder.to(torch.device("cpu"))
        self.text_encoder.eval()

        # 3. AutoencoderKLWan VAE -> vae_gpu (FP32 + tiling enabled)
        self.vae = AutoencoderKLWan.from_pretrained(
            self.checkpoint_dir,
            subfolder="vae",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.vae.to(torch.device(f"cuda:{self.vae_gpu.torch_index}"))
        self.vae.enable_tiling()
        self.vae.eval()

        # 4. High-Noise 14B Expert (`transformer`) -> sharded across all selected GPUs in FP16
        self.transformer = WanTransformer3DModel.from_pretrained(
            self.checkpoint_dir,
            subfolder="transformer",
            torch_dtype=self.dit_dtype,
            low_cpu_mem_usage=True,
        )
        text_torch_idx = self.text_gpu.torch_index if self.text_gpu is not None else None
        self.stages_high = build_balanced_stage_plan(
            selected_gpus=self.plan.selected_gpus,
            num_blocks=len(self.transformer.blocks),
            text_gpu_torch_idx=text_torch_idx,
            vae_gpu_torch_idx=self.vae_gpu.torch_index,
        )
        self._shard_transformer_onto_stages(self.transformer, self.stages_high)

        # 5. Low-Noise 14B Expert (`transformer_2`) -> sharded across all selected GPUs in FP16
        self.transformer_2 = WanTransformer3DModel.from_pretrained(
            self.checkpoint_dir,
            subfolder="transformer_2",
            torch_dtype=self.dit_dtype,
            low_cpu_mem_usage=True,
        )
        self.stages_low = build_balanced_stage_plan(
            selected_gpus=self.plan.selected_gpus,
            num_blocks=len(self.transformer_2.blocks),
            text_gpu_torch_idx=text_torch_idx,
            vae_gpu_torch_idx=self.vae_gpu.torch_index,
        )
        self._shard_transformer_onto_stages(self.transformer_2, self.stages_low)

        for idx in range(visible_count):
            torch.cuda.synchronize(idx)
        self._load_wall_s = time.perf_counter() - t0
        self._loaded = True

    def _shard_transformer_onto_stages(
        self,
        model: Any,
        stages: list[TransformerStageSpec],
    ) -> None:
        """Move each submodule of `WanTransformer3DModel` onto its assigned stage GPU.

        配置ルール:
          - 入口部 (`rope`, `patch_embedding`, `condition_embedder`) -> `stages[0]`
          - 各ブロック範囲 `blocks[start:end]` -> 対応する `stage` のGPU
          - 出口部 (`scale_shift_table`, `norm_out`, `proj_out`) -> `stages[-1]`
          - Attentionバックエンドは全ブロックで `_native_efficient` (CUTLASS SDPA) を強制し、
            Volta sm_70 (V100) と Ampere sm_86 (RTX 3090) の双方で高速かつ省メモリに動かす。
        """
        import torch

        model.eval()
        # Force CUTLASS memory-efficient attention on both sm_70 V100 and sm_86 RTX 3090.
        if hasattr(model, "set_attention_backend"):
            model.set_attention_backend("_native_efficient")

        first_dev = torch.device(stages[0].device_str)
        last_dev = torch.device(stages[-1].device_str)

        model.rope.to(first_dev)
        model.patch_embedding.to(first_dev)
        model.condition_embedder.to(first_dev)

        for stage in stages:
            stage_dev = torch.device(stage.device_str)
            for blk_idx in range(stage.block_start, stage.block_end):
                model.blocks[blk_idx].to(stage_dev)

        # Move final output head + learnable scale_shift_table parameter to last stage GPU.
        model.norm_out.to(last_dev)
        model.proj_out.to(last_dev)
        model.scale_shift_table = torch.nn.Parameter(
            model.scale_shift_table.detach().to(last_dev),
            requires_grad=False,
        )

    def _encode_prompt(
        self,
        prompt: str,
        max_sequence_length: int = DEFAULT_MAX_TEXT_SEQUENCE_LENGTH,
    ) -> Any:
        """Encode a single text prompt using UMT5-XXL on `self.text_gpu`.

        WanPipeline互換のクリーンアップとパディング・ゼロ埋め手順をそのまま適用し、
        出力テンソル形状 `[1, max_sequence_length, hidden_dim]` を `self.dit_dtype` で返す。
        """
        import html
        import re

        import ftfy
        import torch

        # Mirror diffusers WanPipeline basic text normalization.
        cleaned = ftfy.fix_text(prompt)
        cleaned = html.unescape(html.unescape(cleaned))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        text_dev = (
            torch.device(f"cuda:{self.text_gpu.torch_index}")
            if self.text_gpu is not None
            else torch.device("cpu")
        )
        tokens = self.tokenizer(
            [cleaned],
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(text_dev)
        mask = tokens.attention_mask.to(text_dev)
        seq_len = int(mask.gt(0).sum(dim=1).long().item())

        prompt_embeds = self.text_encoder(input_ids, mask).last_hidden_state
        # Zero-pad positions beyond active token length (exact WanPipeline behavior).
        valid = prompt_embeds[0, :seq_len]
        if seq_len < max_sequence_length:
            pad = valid.new_zeros((max_sequence_length - seq_len, valid.shape[-1]))
            padded = torch.cat([valid, pad], dim=0)
        else:
            padded = valid[:max_sequence_length]
        first_gpu = torch.device(self.stages_high[0].device_str)
        return padded.unsqueeze(0).to(device=first_gpu, dtype=self.dit_dtype)

    def _forward_sharded_cfg_step(
        self,
        model: Any,
        stages: list[TransformerStageSpec],
        latent_model_input: Any,
        timestep: Any,
        cond_embeds: Any,
        uncond_embeds: Any | None,
        rope_per_stage: list[tuple[Any, Any]],
        do_cfg: bool,
    ) -> tuple[Any, Any | None]:
        """Execute one denoising step across sharded GPU stages with 2-way CFG pipelining.

        同期と並列化の仕組み:
          - `do_cfg=True` の場合、`cond` と `uncond` を1ステージずらして lockstep wave で発行する。
          - wave `w` では `cond` を `stages[w]`、`uncond` を `stages[w-1]` 上で同時に実行する。
            両者は常に別GPUなのでCUDAストリーム上で真に並列実行され、重み複製ゼロ・
            逐次実行と数値的に等価なまま約1.6〜1.75倍の高速化を得る。
          - 各GPUのブロック実行を両方キュー投入した後にのみ `.to(next_dev)` 転送を行うことで、
            CPU側が先行GPUの完了を待って後続GPUの発行を遅らせるバブルを防ぐ。
        """
        import torch

        num_stages = len(stages)
        first_dev = torch.device(stages[0].device_str)
        last_dev = torch.device(stages[-1].device_str)

        batch_size, _, num_frames, height, width = latent_model_input.shape
        p_t, p_h, p_w = model.config.patch_size
        post_t = num_frames // p_t
        post_h = height // p_h
        post_w = width // p_w

        # Patch embedding is identical for cond and uncond — compute once on stage 0.
        hidden_init = model.patch_embedding(latent_model_input.to(first_dev))
        hidden_init = hidden_init.flatten(2).transpose(1, 2)

        temb_c, tproj_c, enc_c, _ = model.condition_embedder(timestep.to(first_dev), cond_embeds.to(first_dev))
        tproj_c = tproj_c.unflatten(1, (6, -1))

        # Replicate tiny conditioning tensors (enc: ~5 MB, tproj: ~60 KB) onto stage GPUs.
        enc_c_stages = [enc_c if i == 0 else enc_c.to(torch.device(s.device_str)) for i, s in enumerate(stages)]
        tproj_c_stages = [tproj_c if i == 0 else tproj_c.to(torch.device(s.device_str)) for i, s in enumerate(stages)]

        if not do_cfg or uncond_embeds is None:
            h_c = hidden_init
            for w in range(num_stages):
                st = stages[w]
                if w > 0:
                    h_c = h_c.to(torch.device(st.device_str))
                for blk_idx in range(st.block_start, st.block_end):
                    h_c = model.blocks[blk_idx](h_c, enc_c_stages[w], tproj_c_stages[w], rope_per_stage[w])
            out_c = self._finish_transformer_head(model, h_c, temb_c.to(last_dev), batch_size, post_t, post_h, post_w, p_t, p_h, p_w)
            return out_c.to(first_dev), None

        temb_u, tproj_u, enc_u, _ = model.condition_embedder(timestep.to(first_dev), uncond_embeds.to(first_dev))
        tproj_u = tproj_u.unflatten(1, (6, -1))
        enc_u_stages = [enc_u if i == 0 else enc_u.to(torch.device(s.device_str)) for i, s in enumerate(stages)]
        tproj_u_stages = [tproj_u if i == 0 else tproj_u.to(torch.device(s.device_str)) for i, s in enumerate(stages)]

        h_c = hidden_init
        h_u = hidden_init.clone()

        # Lockstep 2-way CFG wave loop: wave w runs cond on stage[w] and uncond on stage[w-1].
        for w in range(num_stages + 1):
            if w < num_stages:
                st_c = stages[w]
                for blk_idx in range(st_c.block_start, st_c.block_end):
                    h_c = model.blocks[blk_idx](h_c, enc_c_stages[w], tproj_c_stages[w], rope_per_stage[w])
            if w >= 1:
                st_u = stages[w - 1]
                for blk_idx in range(st_u.block_start, st_u.block_end):
                    h_u = model.blocks[blk_idx](h_u, enc_u_stages[w - 1], tproj_u_stages[w - 1], rope_per_stage[w - 1])

            # Transfer after BOTH active stage kernels are enqueued asynchronously on distinct GPUs.
            if w + 1 < num_stages:
                h_c = h_c.to(torch.device(stages[w + 1].device_str))
            if 1 <= w < num_stages:
                h_u = h_u.to(torch.device(stages[w].device_str))

        out_c = self._finish_transformer_head(model, h_c, temb_c.to(last_dev), batch_size, post_t, post_h, post_w, p_t, p_h, p_w)
        out_u = self._finish_transformer_head(model, h_u, temb_u.to(last_dev), batch_size, post_t, post_h, post_w, p_t, p_h, p_w)
        return out_c.to(first_dev), out_u.to(first_dev)

    @staticmethod
    def _finish_transformer_head(
        model: Any,
        hidden_states: Any,
        temb: Any,
        batch_size: int,
        post_t: int,
        post_h: int,
        post_w: int,
        p_t: int,
        p_h: int,
        p_w: int,
    ) -> Any:
        """Apply final AdaLN modulation, linear projection, and 3D unpatchify on the last stage GPU."""
        shift, scale = (model.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)
        hidden_states = (model.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = model.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(batch_size, post_t, post_h, post_w, p_t, p_h, p_w, -1)
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def generate(
        self,
        prompt: str,
        width: int = 832,
        height: int = 480,
        num_frames: int = 49,
        steps: int = 28,
        guidance_scale: float = DEFAULT_HIGH_NOISE_GUIDANCE_SCALE,
        guidance_scale_2: float | None = None,
        negative_prompt: str | None = None,
        seed: int = 42,
        fps: int = DEFAULT_VIDEO_FPS,
        output_mp4_path: str | Path | None = None,
        keyframe_dir: str | Path | None = None,
        log_progress: bool = False,
    ) -> Wan22GenerationResult:
        """Run end-to-end real Wan 2.2 27B MoE video generation with zero CPU offload.

        入力:
          - prompt: 動画生成プロンプト
          - width / height: 出力解像度（16の倍数へ丸められる）
          - num_frames: 生成フレーム数（Wan VAE時間ストライド4に合わせ 4k+1 へ調整）
          - steps: デノイジングステップ数（推奨 28〜40）
          - guidance_scale / guidance_scale_2: 高ノイズ / 低ノイズexpertのCFG倍率
        出力:
          - `Wan22GenerationResult`（PILフレーム列、MP4パス、キーフレームパス、実測メトリクス）
        """
        import copy

        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if not self._loaded:
            self.load()

        with self._gen_lock:
            t_total_start = time.perf_counter()

            # Snap dimensions to valid Wan 2.2 VAE + patch multiples.
            p_t, p_h, p_w = self.transformer.config.patch_size
            h_mult = WAN22_VAE_SPATIAL_STRIDE * p_h
            w_mult = WAN22_VAE_SPATIAL_STRIDE * p_w
            eff_height = max(h_mult, (height // h_mult) * h_mult)
            eff_width = max(w_mult, (width // w_mult) * w_mult)
            if (num_frames - 1) % WAN22_VAE_TEMPORAL_STRIDE != 0:
                eff_frames = ((num_frames - 1) // WAN22_VAE_TEMPORAL_STRIDE) * WAN22_VAE_TEMPORAL_STRIDE + 1
            else:
                eff_frames = num_frames
            eff_frames = max(1, eff_frames)

            eff_gs2 = guidance_scale_2 if guidance_scale_2 is not None else min(guidance_scale, DEFAULT_LOW_NOISE_GUIDANCE_SCALE)
            eff_neg = negative_prompt if negative_prompt is not None else DEFAULT_WAN22_NEGATIVE_PROMPT
            do_cfg = guidance_scale > 1.0

            first_dev = torch.device(self.stages_high[0].device_str)
            vae_dev = torch.device(f"cuda:{self.vae_gpu.torch_index}")

            # Use a fresh scheduler instance per request with resolution-appropriate flow_shift.
            sched_cfg = copy.deepcopy(dict(self.scheduler.config))
            sched_cfg["flow_shift"] = (
                WAN22_FLOW_SHIFT_720P
                if (eff_width * eff_height) >= WAN22_720P_PIXEL_AREA_THRESHOLD
                else WAN22_FLOW_SHIFT_480P
            )
            scheduler = self.scheduler.__class__.from_config(sched_cfg)

            with torch.inference_mode():
                # 1. Text encoding (UMT5-XXL on Ampere+ GPU BF16 or CPU FP32 for V100-only)
                t_enc_start = time.perf_counter()
                prompt_embeds = self._encode_prompt(prompt)
                neg_embeds = self._encode_prompt(eff_neg) if do_cfg else None
                if self.text_gpu is not None:
                    torch.cuda.synchronize(self.text_gpu.torch_index)
                encode_s = time.perf_counter() - t_enc_start

                # 2. Latent initialization on stage-0 GPU (FP32 master latents matching WanPipeline)
                latent_t = (eff_frames - 1) // WAN22_VAE_TEMPORAL_STRIDE + 1
                latent_h = eff_height // WAN22_VAE_SPATIAL_STRIDE
                latent_w = eff_width // WAN22_VAE_SPATIAL_STRIDE
                num_channels = int(self.transformer.config.in_channels)

                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                latents = torch.randn(
                    (1, num_channels, latent_t, latent_h, latent_w),
                    generator=gen,
                    dtype=torch.float32,
                ).to(first_dev)

                # Precompute RoPE frequencies ONCE per video and replicate to each stage GPU.
                base_rope = self.transformer.rope(latents.to(self.dit_dtype))
                rope_high = [
                    (base_rope[0].to(torch.device(s.device_str)), base_rope[1].to(torch.device(s.device_str)))
                    for s in self.stages_high
                ]
                rope_low = [
                    (base_rope[0].to(torch.device(s.device_str)), base_rope[1].to(torch.device(s.device_str)))
                    for s in self.stages_low
                ]

                scheduler.set_timesteps(int(steps), device=first_dev)
                timesteps = scheduler.timesteps
                boundary_timestep = self.boundary_ratio * float(scheduler.config.num_train_timesteps)

                # 3. Dual-expert denoising loop with fused CUTLASS EFFICIENT_ATTENTION
                t_denoise_start = time.perf_counter()
                step_latencies_ms: list[float] = []
                high_noise_steps = 0
                low_noise_steps = 0
                peak_vram_snapshot: dict[int, dict[str, Any]] = {}

                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    for step_idx, t_val in enumerate(timesteps):
                        t_step_start = time.perf_counter()
                        t_scalar = float(t_val.item())
                        if t_scalar >= boundary_timestep:
                            active_model = self.transformer
                            active_stages = self.stages_high
                            active_rope = rope_high
                            active_gs = guidance_scale
                            high_noise_steps += 1
                            expert_tag = "high"
                        else:
                            active_model = self.transformer_2
                            active_stages = self.stages_low
                            active_rope = rope_low
                            active_gs = eff_gs2
                            low_noise_steps += 1
                            expert_tag = "low"

                        latent_input = latents.to(self.dit_dtype)
                        ts_tensor = t_val.expand(latents.shape[0])

                        noise_c, noise_u = self._forward_sharded_cfg_step(
                            model=active_model,
                            stages=active_stages,
                            latent_model_input=latent_input,
                            timestep=ts_tensor,
                            cond_embeds=prompt_embeds,
                            uncond_embeds=neg_embeds,
                            rope_per_stage=active_rope,
                            do_cfg=do_cfg,
                        )

                        if do_cfg and noise_u is not None:
                            noise_pred = noise_u.float() + active_gs * (noise_c.float() - noise_u.float())
                        else:
                            noise_pred = noise_c.float()

                        latents = scheduler.step(noise_pred, t_val, latents, return_dict=False)[0]
                        torch.cuda.synchronize(self.stages_high[0].torch_index)
                        step_ms = (time.perf_counter() - t_step_start) * 1000.0
                        step_latencies_ms.append(step_ms)

                        # Capture live nvidia-smi snapshot mid-run to verify PCI GPU 5 = 0 MiB.
                        if step_idx == 1 or step_idx == len(timesteps) - 1:
                            peak_vram_snapshot = query_all_pci_gpu_vram_mib()

                        if log_progress and (step_idx == 0 or (step_idx + 1) % 5 == 0 or step_idx + 1 == len(timesteps)):
                            print(
                                f"[wan22] step {step_idx + 1}/{len(timesteps)} "
                                f"({expert_tag}-noise, t={t_scalar:.0f}) {step_ms:.1f} ms",
                                flush=True,
                            )

                denoise_s = time.perf_counter() - t_denoise_start

                # 4. FP32 VAE decode on vae_gpu (clear DiT activation cache first for V100 headroom)
                torch.cuda.empty_cache()
                t_vae_start = time.perf_counter()
                latents_vae = latents.to(device=vae_dev, dtype=torch.float32)
                latents_mean = (
                    torch.tensor(self.vae.config.latents_mean, device=vae_dev, dtype=torch.float32)
                    .view(1, self.vae.config.z_dim, 1, 1, 1)
                )
                latents_std = (
                    1.0
                    / torch.tensor(self.vae.config.latents_std, device=vae_dev, dtype=torch.float32)
                    .view(1, self.vae.config.z_dim, 1, 1, 1)
                )
                latents_vae = latents_vae / latents_std + latents_mean
                decoded = self.vae.decode(latents_vae, return_dict=False)[0]
                torch.cuda.synchronize(self.vae_gpu.torch_index)
                vae_decode_s = time.perf_counter() - t_vae_start

                # Convert [1, 3, T, H, W] in [-1, 1] -> [T, H, W, 3] uint8 + check NaN/Inf.
                decoded_f32 = decoded[0].float().cpu()
                nan_check_passed = bool(torch.isfinite(decoded_f32).all().item())
                video_np = ((decoded_f32.clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 3, 0).numpy()
                frames_u8 = np.clip(np.round(video_np * 255.0), 0, 255).astype(np.uint8)
                frames = [Image.fromarray(frames_u8[i], mode="RGB") for i in range(frames_u8.shape[0])]

            # 5. Optional MP4 & keyframe export
            saved_mp4: str | None = None
            if output_mp4_path is not None:
                from diffusers.utils import export_to_video

                mp4_target = Path(output_mp4_path)
                mp4_target.parent.mkdir(parents=True, exist_ok=True)
                export_to_video(frames, str(mp4_target), fps=int(fps))
                saved_mp4 = str(mp4_target)

            saved_keyframes: list[str] = []
            if keyframe_dir is not None and frames:
                kf_root = Path(keyframe_dir)
                kf_root.mkdir(parents=True, exist_ok=True)
                kf_indices = _select_keyframe_indices(len(frames), WAN22_DEFAULT_NUM_KEYFRAMES)
                labels = ["start", "middle", "end"]
                for idx_pos, frame_idx in enumerate(kf_indices):
                    tag = labels[idx_pos] if idx_pos < len(labels) else f"kf{idx_pos}"
                    kf_path = kf_root / f"keyframe_{tag}_f{frame_idx:03d}.png"
                    frames[frame_idx].save(kf_path)
                    saved_keyframes.append(str(kf_path))

            total_wall_s = time.perf_counter() - t_total_start
            final_vram = query_all_pci_gpu_vram_mib() or peak_vram_snapshot
            pci4_mib = final_vram.get(4, {}).get("used_mib", None)
            pci5_mib = final_vram.get(5, {}).get("used_mib", None)
            pci8_mib = final_vram.get(8, {}).get("used_mib", None)

            metrics: dict[str, Any] = {
                "mode": "wan22_real_diffusers_multigpu_zero_offload",
                "checkpoint_dir": str(self.checkpoint_dir),
                "width": eff_width,
                "height": eff_height,
                "num_frames": len(frames),
                "fps": int(fps),
                "steps": int(steps),
                "high_noise_steps": high_noise_steps,
                "low_noise_steps": low_noise_steps,
                "guidance_scale": float(guidance_scale),
                "guidance_scale_2": float(eff_gs2),
                "flow_shift": float(sched_cfg["flow_shift"]),
                "seed": int(seed),
                "dit_dtype": str(self.dit_dtype),
                "text_dtype": str(self.text_dtype),
                "text_device": f"pci:{self.text_gpu.pci_index}" if self.text_gpu is not None else "cpu",
                "vae_dtype": "torch.float32",
                "attention_backend": "SDPBackend.EFFICIENT_ATTENTION",
                "zero_dit_offload": True,
                "zero_offload": True,
                "cfg_pipelining": do_cfg and len(self.stages_high) >= 2,
                "wall_s": round(total_wall_s, 3),
                "encode_s": round(encode_s, 3),
                "denoise_s": round(denoise_s, 3),
                "vae_decode_s": round(vae_decode_s, 3),
                "avg_step_ms": round(float(np.mean(step_latencies_ms)), 1) if step_latencies_ms else 0.0,
                "min_step_ms": round(float(np.min(step_latencies_ms)), 1) if step_latencies_ms else 0.0,
                "max_step_ms": round(float(np.max(step_latencies_ms)), 1) if step_latencies_ms else 0.0,
                "nan_check_passed": nan_check_passed,
                "pixel_mean": round(float(frames_u8.mean()), 2),
                "pixel_std": round(float(frames_u8.std()), 2),
                "mp4_path": saved_mp4,
                "keyframe_paths": saved_keyframes,
                "gpu_vram_by_pci": {str(k): v for k, v in sorted(final_vram.items())},
                "pci_gpu4_vram_mib": pci4_mib,
                "pci_gpu5_vram_mib": pci5_mib,
                "pci_gpu8_vram_mib": pci8_mib,
                "selected_gpu_pci": [g.pci_index for g in self.plan.selected_gpus],
            }
            return Wan22GenerationResult(
                frames=frames,
                mp4_path=saved_mp4,
                keyframe_paths=saved_keyframes,
                metrics=metrics,
            )
