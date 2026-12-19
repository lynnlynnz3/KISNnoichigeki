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

__all__ = [
    "EngineConfig",
    "GPUInfo",
    "ModelSpec",
    "MODEL_CATALOG",
    "ParallelPlan",
    "VisualEPEngine",
    "build_parallel_plan",
    "detect_gpu_topology",
    "preview_all_presets",
]
__version__ = "0.1.0"
