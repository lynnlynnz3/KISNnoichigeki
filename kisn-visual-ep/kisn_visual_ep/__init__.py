"""kisn-visual-ep: Universal Heterogeneous Multi-GPU FP16 Tensor Core Engine for Image & Video Generation."""

from .topology import (
    EngineConfig,
    GPUInfo,
    ModelSpec,
    MODEL_CATALOG,
    ParallelPlan,
    build_parallel_plan,
    detect_gpu_topology,
    preview_all_presets,
)
from .pipelines import VisualEPEngine
from .wan22_real_runner import (
    TransformerStageSpec,
    Wan22GenerationResult,
    Wan22RealRunner,
    build_balanced_stage_plan,
    is_wan22_diffusers_checkpoint,
)

__all__ = [
    "EngineConfig",
    "GPUInfo",
    "ModelSpec",
    "MODEL_CATALOG",
    "ParallelPlan",
    "TransformerStageSpec",
    "VisualEPEngine",
    "Wan22GenerationResult",
    "Wan22RealRunner",
    "build_balanced_stage_plan",
    "build_parallel_plan",
    "detect_gpu_topology",
    "is_wan22_diffusers_checkpoint",
    "preview_all_presets",
]
__version__ = "0.1.0"
