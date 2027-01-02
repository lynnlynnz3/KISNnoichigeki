"""kisn-sfm-ep: Low-Communication Expert-Parallel Multi-GPU SfM Engine.

このパッケージの責務 / Package responsibility:
  - PCI_BUS_ID 順の自動 GPU 検出と ECC・温度ヘルスフィルタ (`topology.py`)
  - OCuLink Gen3 x4 (P2P なし) 向けの低通信マルチ GPU FlashSfM 実行 (`engine.py`)
  - Volta V100 ネイティブ FP64 分散 Schur-Complement Bundle Adjustment (`distributed_ba.py`)
  - 1x/2x/4x/8x スケーリングおよび精度一致検証ベンチマーク (`benchmark.py`)
  - CLI サブコマンド `topology` / `bench` / `reconstruct` (`cli.py`)

ここでは扱わないこと / Out of scope:
  - 3D Gaussian Splatting (InstantGS) の学習・描画
  - システムサービス・電力制限・カーネル設定の変更
"""

from __future__ import annotations

from .topology import (
    DEFAULT_MAX_IDLE_TEMP_C,
    DEFAULT_MIN_FREE_MIB,
    GPUInfo,
    SfMEngineConfig,
    SfMParallelPlan,
    build_sfm_parallel_plan,
    detect_gpu_topology,
    preview_all_presets,
)

__all__ = [
    "DEFAULT_MAX_IDLE_TEMP_C",
    "DEFAULT_MIN_FREE_MIB",
    "GPUInfo",
    "SfMEngineConfig",
    "SfMParallelPlan",
    "build_sfm_parallel_plan",
    "detect_gpu_topology",
    "preview_all_presets",
]

__version__ = "0.1.0"
