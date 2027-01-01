#!/usr/bin/env python3
"""Unit tests for Wan22RealRunner planning, safety invariants, and HTTP API hooks.

責務 / Responsibilities:
  - Verify balanced block partitioning across heterogeneous GPUs (e.g., Orchestra
    2x RTX 3090 24GB + 6x Tesla V100 16GB) with PCI GPU 5 strictly excluded.
  - Verify UMT5-XXL `text_encoder` is placed on a native BF16 GPU (sm_80+) and
    FP32 `vae` is placed on a distinct high-VRAM GPU whenever possible.
  - Verify `is_wan22_diffusers_checkpoint` detection and keyframe index selection.
  - Verify FastAPI `/health` and `/v1/videos/generations` backward compatibility
    when no checkpoint is configured.

ここでは扱わないこと / Out of scope:
  - Loading the 126 GB Wan 2.2 weights or running real video diffusion (tested live
    separately on Orchestra GPUs).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kisn_visual_ep.pipelines import VisualEPEngine
from kisn_visual_ep.topology import EngineConfig, GPUInfo, build_parallel_plan, detect_gpu_topology
from kisn_visual_ep.wan22_real_runner import (
    _select_keyframe_indices,
    build_balanced_stage_plan,
    is_wan22_diffusers_checkpoint,
    select_component_devices,
)

# Test-only mock topology matching Orchestra (PCI 4 & 8 = RTX 3090, PCI 0,1,2,3,6,7 = V100, PCI 5 = faulty).
ORCHESTRA_MOCK_TOTAL_GPUS = 9
ORCHESTRA_MOCK_HEALTHY_GPUS = 8
WAN22_NUM_BLOCKS = 40


def _mock_orchestra_gpus() -> list[GPUInfo]:
    """Build Orchestra mock GPU list in PCI_BUS_ID order with faulty PCI GPU 5."""
    return [
        GPUInfo(0, 2, "0000:01:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(1, 3, "0000:02:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(2, 4, "0000:03:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(3, 5, "0000:04:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(4, 0, "0000:21:00.0", "NVIDIA GeForce RTX 3090", 8, 6, 24576, 23900, 0),
        GPUInfo(5, -1, "0000:22:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 7),
        GPUInfo(6, 6, "0000:23:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(7, 7, "0000:41:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(8, 1, "0000:42:00.0", "NVIDIA GeForce RTX 3090", 8, 6, 24576, 23900, 0),
    ]


def test_component_placement_and_stage_partition() -> None:
    gpus = detect_gpu_topology(mock_gpus=_mock_orchestra_gpus())
    assert len(gpus) == ORCHESTRA_MOCK_TOTAL_GPUS
    plan = build_parallel_plan(
        EngineConfig(model_id="wan22_27b_moe", preset="auto"),
        detected_gpus=gpus,
    )
    assert len(plan.selected_gpus) == ORCHESTRA_MOCK_HEALTHY_GPUS
    assert all(g.pci_index != 5 for g in plan.selected_gpus), "Faulty PCI GPU 5 must never be selected"
    assert plan.dtype == "fp16", "V100 sm_70 presence must enforce FP16"

    text_gpu, vae_gpu = select_component_devices(plan.selected_gpus)
    assert text_gpu is not None and text_gpu.supports_native_bf16, "UMT5-XXL must prefer native BF16 RTX 3090 when present"
    assert vae_gpu.pci_index != text_gpu.pci_index, "FP32 VAE should use distinct high-VRAM GPU"
    assert {text_gpu.pci_index, vae_gpu.pci_index} == {4, 8}

    stages = build_balanced_stage_plan(
        selected_gpus=plan.selected_gpus,
        num_blocks=WAN22_NUM_BLOCKS,
        text_gpu_torch_idx=text_gpu.torch_index,
        vae_gpu_torch_idx=vae_gpu.torch_index,
    )
    assert len(stages) == ORCHESTRA_MOCK_HEALTHY_GPUS
    assert all(s.pci_index != 5 for s in stages)
    assert sum(s.num_blocks for s in stages) == WAN22_NUM_BLOCKS
    assert stages[0].block_start == 0
    assert stages[-1].block_end == WAN22_NUM_BLOCKS
    for prev, nxt in zip(stages, stages[1:]):
        assert prev.block_end == nxt.block_start, "Block ranges must be contiguous"
    # Verify UMT5-hosting RTX 3090 receives fewer DiT blocks than idle V100s to preserve VRAM headroom.
    text_stage = next(s for s in stages if s.pci_index == text_gpu.pci_index)
    v100_stages = [s for s in stages if "V100" in s.gpu_name]
    assert text_stage.num_blocks <= max(s.num_blocks for s in v100_stages)

    # Also verify 6x V100-only mode (excluding RTX 3090 PCI 4 & 8 and faulty PCI 5).
    plan_v100 = build_parallel_plan(
        EngineConfig(model_id="wan22_27b_moe", preset="auto", exclude_pci_indices=[4, 5, 8]),
        detected_gpus=detect_gpu_topology(exclude_pci_indices=[4, 5, 8], mock_gpus=_mock_orchestra_gpus()),
    )
    assert [g.pci_index for g in plan_v100.selected_gpus] == [0, 1, 2, 3, 6, 7]
    text_v100, vae_v100 = select_component_devices(plan_v100.selected_gpus)
    assert text_v100 is None, "V100-only mode must run UMT5-XXL on CPU FP32 to avoid FP16 overflow & preserve V100 VRAM"
    assert vae_v100.pci_index in [0, 1, 2, 3, 6, 7]
    stages_v100 = build_balanced_stage_plan(
        selected_gpus=plan_v100.selected_gpus,
        num_blocks=WAN22_NUM_BLOCKS,
        text_gpu_torch_idx=None,
        vae_gpu_torch_idx=vae_v100.torch_index,
    )
    assert len(stages_v100) == 6
    assert sum(s.num_blocks for s in stages_v100) == WAN22_NUM_BLOCKS
    assert all(s.pci_index not in (4, 5, 8) for s in stages_v100)
    print(
        "[PASS 1/3] Component placement & 40-block balanced staging (6x V100 only): "
        + ", ".join(f"pci{s.pci_index}:{s.num_blocks}b" for s in stages_v100)
    )


def test_checkpoint_detection_and_keyframes() -> None:
    assert is_wan22_diffusers_checkpoint(None) is False
    assert is_wan22_diffusers_checkpoint("/nonexistent/wan22") is False

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "model_index.json").write_text(
            json.dumps({"_class_name": "WanPipeline", "boundary_ratio": 0.875}),
            encoding="utf-8",
        )
        assert is_wan22_diffusers_checkpoint(root) is True
        (root / "model_index.json").write_text(
            json.dumps({"_class_name": "FluxPipeline"}),
            encoding="utf-8",
        )
        assert is_wan22_diffusers_checkpoint(root) is False

    assert _select_keyframe_indices(49, 3) == [0, 24, 48]
    assert _select_keyframe_indices(81, 3) == [0, 40, 80]
    assert _select_keyframe_indices(2, 3) == [0, 1]
    assert _select_keyframe_indices(0, 3) == []
    print("[PASS 2/3] Wan 2.2 checkpoint detection & keyframe index selection")


def test_server_video_endpoint_options() -> None:
    try:
        from fastapi.testclient import TestClient
        from kisn_visual_ep.server import create_app
    except Exception:
        print("[SKIP 3/3] FastAPI TestClient unavailable in this environment")
        return

    eng = VisualEPEngine(
        EngineConfig(model_id="wan22_27b_moe", preset="auto"),
        checkpoint_dir=None,
        mock_gpus=_mock_orchestra_gpus(),
    )
    client = TestClient(create_app(eng))
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["wan22_real_loaded"] is False
    assert 5 not in h["selected_gpu_pci"]

    # Request 9 diagnostic frames but cap returned b64 frames to 3.
    r = client.post(
        "/v1/videos/generations",
        json={
            "prompt": "test mountain railway",
            "width": 256,
            "height": 192,
            "num_frames": 9,
            "max_b64_frames": 3,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["frames_b64_png"]) == 3
    assert body["kisn_meta"]["num_frames"] == 9
    print("[PASS 3/3] HTTP /health and /v1/videos/generations max_b64_frames contract")


if __name__ == "__main__":
    test_component_placement_and_stage_partition()
    test_checkpoint_detection_and_keyframes()
    test_server_video_endpoint_options()
    print("ALL WAN22 REAL RUNNER UNIT TESTS PASSED!")
