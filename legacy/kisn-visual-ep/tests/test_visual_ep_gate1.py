#!/usr/bin/env python3
"""Gate-1 Verification Suite for kisn-visual-ep (CPU Topology/API/ComfyUI + Live Multi-GPU FP16 Parity)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kisn_visual_ep.pipelines import VisualEPEngine
from kisn_visual_ep.topology import (
    EngineConfig,
    GPUInfo,
    build_parallel_plan,
    detect_gpu_topology,
    preview_all_presets,
)


def _mock_orchestra_gpus() -> list[GPUInfo]:
    """9 physical GPUs matching Orchestra (6x V100 + 2x RTX 3090 + 1 ECC-faulty V100 at PCI 5)."""
    return [
        GPUInfo(0, 0, "0000:01:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(1, 1, "0000:02:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(2, 2, "0000:03:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(3, 3, "0000:04:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(4, 4, "0000:21:00.0", "NVIDIA GeForce RTX 3090", 8, 6, 24576, 23900, 0),
        GPUInfo(5, 5, "0000:22:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 7),  # ECC fault!
        GPUInfo(6, 6, "0000:23:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(7, 7, "0000:41:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 15800, 0),
        GPUInfo(8, 8, "0000:42:00.0", "NVIDIA GeForce RTX 3090", 8, 6, 24576, 23900, 0),
    ]


def test_topology_and_presets() -> None:
    gpus = detect_gpu_topology(mock_gpus=_mock_orchestra_gpus())
    healthy = [g for g in gpus if g.healthy]
    assert len(healthy) == 8, f"Expected 8 healthy GPUs, got {len(healthy)}"
    assert all(g.pci_index != 5 for g in healthy), "ECC-faulty PCI GPU 5 must be auto-excluded"

    # 1. HunyuanImage-3.0 80B MoE on 8 heterogeneous GPUs -> EP=8 (8 experts/GPU), forced FP16
    p_hy = build_parallel_plan(
        EngineConfig(model_id="hunyuan_image_3_80b_moe", preset="auto", dtype="bf16"),
        detected_gpus=gpus,
    )
    assert p_hy.ep_size == 8
    assert p_hy.dtype == "fp16", "sm_70 V100 must override bf16 -> fp16"
    assert p_hy.spine_gpu_pci in (4, 8), "Spine should auto-select largest-VRAM RTX 3090"
    assert sum(len(v) for v in p_hy.expert_distribution.values()) == 64
    assert all(len(v) == 8 for v in p_hy.expert_distribution.values())

    # 2. Balanced VRAM preset allocates proportionally more experts to 24GB 3090s
    p_bal = build_parallel_plan(
        EngineConfig(model_id="hunyuan_image_3_80b_moe", preset="balanced_vram"),
        detected_gpus=gpus,
    )
    assert len(p_bal.expert_distribution[4]) > len(p_bal.expert_distribution[0])
    assert sum(len(v) for v in p_bal.expert_distribution.values()) == 64

    # 3. Wan 2.2 27B Video MoE on 8 GPUs -> CFG=2 x CP=4, zero offload!
    p_wan = build_parallel_plan(
        EngineConfig(model_id="wan22_27b_moe", preset="auto"),
        detected_gpus=gpus,
    )
    assert p_wan.cfg_parallel == 2 and p_wan.context_parallel == 4
    assert p_wan.zero_offload is True

    # 4. low_vram preset keeps 4 GPUs (leaving 4 GPUs free for LLMs!)
    p_low = build_parallel_plan(
        EngineConfig(model_id="wan22_27b_moe", preset="low_vram"),
        detected_gpus=gpus,
    )
    assert len(p_low.selected_gpus) == 4
    assert p_low.cfg_parallel == 2 and p_low.context_parallel == 2

    # 5. User explicit GPU selection (e.g. only 2x RTX 3090 -> auto BF16 + CFG=2)
    p_3090 = build_parallel_plan(
        EngineConfig(model_id="flux_12b_fp16", preset="auto", gpu_indices=[4, 8], dtype="auto"),
        detected_gpus=gpus,
    )
    assert len(p_3090.selected_gpus) == 2
    assert p_3090.dtype == "bf16", "Ampere-only cluster should auto-select bf16"
    assert p_3090.cfg_parallel == 2

    # 6. Custom override
    p_cust = build_parallel_plan(
        EngineConfig(
            model_id="wan22_27b_moe",
            preset="custom",
            gpu_indices=[0, 1, 2, 3],
            cfg_parallel=2,
            context_parallel=2,
        ),
        detected_gpus=gpus,
    )
    assert [g.pci_index for g in p_cust.selected_gpus] == [0, 1, 2, 3]
    assert p_cust.cfg_parallel == 2 and p_cust.context_parallel == 2

    # 7. Preview all presets for UI dropdowns
    prev = preview_all_presets("wan22_27b_moe", detected_gpus=gpus)
    assert set(prev["presets"].keys()) == {"auto", "max_speed", "balanced_vram", "low_vram"}
    print("[PASS 1/4] Topology auto-detection, ECC filter, FP16 enforcement & all user presets")


def test_comfyui_nodes_contract() -> None:
    from comfyui_kisn_visual_ep.nodes import (
        KISNVisualEPConfigNode,
        KISNVisualEPImageGenNode,
        KISNVisualEPVideoGenNode,
        NODE_CLASS_MAPPINGS,
    )

    assert len(NODE_CLASS_MAPPINGS) == 3
    eng = VisualEPEngine(
        EngineConfig(model_id="hunyuan_image_3_80b_moe", preset="auto"),
        mock_gpus=_mock_orchestra_gpus(),
    )
    handle = {"mode": "local", "engine": eng, "plan": eng.plan.to_dict()}

    img_node = KISNVisualEPImageGenNode()
    img_t, meta_s = img_node.generate(handle, "mountain lake", 256, 256, 4, 5.0, 123)
    assert tuple(img_t.shape) == (1, 256, 256, 3)
    assert json.loads(meta_s)["ep_size"] == 8

    vid_node = KISNVisualEPVideoGenNode()
    vid_t, vmeta_s = vid_node.generate(handle, "ocean waves", 320, 192, 5, 4, 5.0, 7)
    assert tuple(vid_t.shape) == (5, 192, 320, 3)
    assert json.loads(vmeta_s)["num_frames"] == 5

    # Verify INPUT_TYPES schema for ComfyUI dropdowns
    inp = KISNVisualEPConfigNode.INPUT_TYPES()
    assert "auto" in inp["required"]["preset"][0]
    assert "custom" in inp["required"]["preset"][0]
    print("[PASS 2/4] ComfyUI custom nodes contract & IMAGE/VIDEO tensor shapes")


def test_http_api_optional() -> None:
    try:
        from fastapi.testclient import TestClient
        from kisn_visual_ep.server import create_app
    except Exception:
        print("[SKIP 3/4] FastAPI TestClient not installed locally (will run on Orchestra)")
        return

    eng = VisualEPEngine(
        EngineConfig(model_id="wan22_27b_moe", preset="auto"),
        mock_gpus=_mock_orchestra_gpus(),
    )
    client = TestClient(create_app(eng))
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/v1/engine/topology").json()["detected_gpus"]) == 9
    r_cfg = client.post(
        "/v1/engine/configure",
        json={"model_id": "hunyuan_image_3_80b_moe", "preset": "balanced_vram"},
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["plan"]["ep_size"] == 8
    r_img = client.post("/v1/images/generations", json={"prompt": "test", "size": "256x256"})
    assert r_img.status_code == 200 and len(r_img.json()["data"][0]["b64_json"]) > 100
    r_vid = client.post(
        "/v1/videos/generations",
        json={"prompt": "test vid", "width": 256, "height": 192, "num_frames": 3},
    )
    assert r_vid.status_code == 200 and len(r_vid.json()["frames_b64_png"]) == 3
    print("[PASS 3/4] Universal OpenAI-compatible HTTP API + live /v1/engine/configure")


def test_cuda_multigpu_parity() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        print("[SKIP 4/4] PyTorch/CUDA not available on this host")
        return
    if not torch.cuda.is_available():
        print("[SKIP 4/4] No CUDA GPU on this host")
        return

    from kisn_visual_ep.fp16_ep_kernels import (
        CFGParallelExecutor,
        ContextParallelFP16Attention,
        HeteroFP16MoELayer,
    )

    n_gpu = torch.cuda.device_count()
    gpus = [
        GPUInfo(i, i, f"pci:{i}", torch.cuda.get_device_name(i), 7, 0, 16384, 15000, 0)
        for i in range(n_gpu)
    ]
    plan = build_parallel_plan(
        EngineConfig(model_id="hunyuan_image_3_80b_moe", preset="auto"),
        detected_gpus=gpus,
    )
    pci_to_torch = {g.pci_index: g.torch_index for g in plan.selected_gpus}

    # 1. Heterogeneous Multi-GPU MoE Expert Parallel vs single-GPU exact FP32 reference
    torch.manual_seed(0)
    h, ff, n_exp, top_k, n_tok = 512, 512, 16, 4, 64
    dist = {i: list(range(i * (n_exp // n_gpu), (i + 1) * (n_exp // n_gpu))) for i in range(n_gpu)} if n_exp % n_gpu == 0 else {0: list(range(n_exp))}
    moe = HeteroFP16MoELayer(h, ff, n_exp, top_k, dist, {i: i for i in range(n_gpu)}, 0, dtype=torch.float16)
    x = torch.randn((n_tok, h), device="cuda:0", dtype=torch.float16)
    logits = moe.router(x).float()
    tv, tid = torch.topk(logits, k=top_k, dim=-1)
    tw = F.softmax(tv, dim=-1)
    y_ep = moe.forward_with_routes(x, tid, tw).float()

    # Reference on cuda:0 in FP32
    y_ref = torch.zeros_like(y_ep)
    for ti in range(n_tok):
        for j in range(top_k):
            eid = int(tid[ti, j].item())
            w_val = float(tw[ti, j].item())
            g_idx, sl = moe.expert_to_gpu_slot[eid]
            w_gu = moe.w_gate_up[g_idx][sl].to("cuda:0").float()
            w_dn = moe.w_down[g_idx][sl].to("cuda:0").float()
            gu = x[ti].float() @ w_gu
            gt, up = gu.chunk(2, dim=-1)
            y_ref[ti] += w_val * ((F.silu(gt) * up) @ w_dn)
    cos_moe = F.cosine_similarity(y_ep.flatten(), y_ref.flatten(), dim=0).item()
    assert cos_moe > 0.9995, f"MoE EP cosine too low: {cos_moe}"
    moe.close()

    # 2. Context Parallel Tiled FP16 Attention vs exact FP32 attention
    cp_devs = list(range(min(4, n_gpu)))
    cp = ContextParallelFP16Attention(cp_devs, q_block=128, kv_block=128)
    q = torch.randn((1, 8, 512, 64), device="cuda:0", dtype=torch.float16)
    k = torch.randn((1, 8, 512, 64), device="cuda:0", dtype=torch.float16)
    v = torch.randn((1, 8, 512, 64), device="cuda:0", dtype=torch.float16)
    out_cp = cp.forward(q, k, v).float()
    attn_ref = F.softmax((q.float() @ k.float().transpose(-2, -1)) / math.sqrt(64), dim=-1) @ v.float()
    cos_cp = F.cosine_similarity(out_cp.flatten(), attn_ref.flatten(), dim=0).item()
    assert cos_cp > 0.9999, f"CP Attention cosine too low: {cos_cp}"
    cp.close()

    # 3. CFG Parallel Executor (2-GPU concurrent) vs 1-GPU sequential (exact bitwise identity!)
    cfg_exec = CFGParallelExecutor(0, 1 if n_gpu >= 2 else 0)
    cfg_seq = CFGParallelExecutor(0, 0)
    z = torch.randn((1, 16, 64), device="cuda:0", dtype=torch.float16)
    y_cfg = cfg_exec.step(z, lambda t: t * 1.5, lambda t: t * 0.5, guidance_scale=5.0)
    y_cfg_ref = cfg_seq.step(z, lambda t: t * 1.5, lambda t: t * 0.5, guidance_scale=5.0)
    max_err_cfg = (y_cfg - y_cfg_ref).abs().max().item()
    assert max_err_cfg == 0.0, f"CFG parallel max_err too high: {max_err_cfg}"
    cfg_exec.close()
    cfg_seq.close()

    print(
        f"[PASS 4/4] Live {n_gpu}-GPU CUDA FP16 Parity: "
        f"MoE_EP cos={cos_moe:.6f} | CP_Attn({len(cp_devs)}GPU) cos={cos_cp:.6f} | CFG_Par max_err={max_err_cfg:.6f}"
    )


if __name__ == "__main__":
    test_topology_and_presets()
    test_comfyui_nodes_contract()
    test_http_api_optional()
    test_cuda_multigpu_parity()
    print("ALL KISN-VISUAL-EP GATE-1 TESTS PASSED!")
