"""Universal HTTP API Server for kisn-visual-ep (OpenAI Images/Video compatible + Live Topology Picker).

Endpoints:
  - GET  /health                   : Liveness + active parallel plan summary
  - GET  /v1/engine/topology       : Detected GPUs, ECC health, VRAM, and all preset previews
  - POST /v1/engine/configure      : Switch model, GPU selection, preset, or custom EP/CFG/CP live
  - POST /v1/engine/benchmark      : Run live multi-GPU FP16 architecture benchmark vs RTX 5090 ref
  - POST /v1/images/generations    : OpenAI-compatible image generation (works with Open WebUI / apps)
  - POST /v1/videos/generations    : Video generation returning PNG frames (base64) + timing metadata
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipelines import VisualEPEngine, pil_to_base64_png
from .topology import EngineConfig, MODEL_CATALOG
from .wan22_real_runner import DEFAULT_VIDEO_FPS, _select_keyframe_indices


class ConfigureRequest(BaseModel):
    model_id: str = "wan22_27b_moe"
    preset: str = "auto"
    gpu_indices: list[int] | None = None
    exclude_pci_indices: list[int] = Field(default_factory=list)
    dtype: str = "auto"
    min_free_mib: int = 4096
    ep_size: int = 0
    cfg_parallel: int = 0
    context_parallel: int = 0
    dp_groups: int = 0
    spine_gpu_pci: int = -1


class ImageGenRequest(BaseModel):
    model: str | None = None
    prompt: str
    size: str = "1024x1024"
    steps: int = 20
    guidance_scale: float = 5.0
    seed: int = 42
    response_format: str = "b64_json"


class VideoGenRequest(BaseModel):
    model: str | None = None
    prompt: str
    negative_prompt: str | None = None
    width: int = 1280
    height: int = 720
    num_frames: int = 17
    steps: int = 20
    guidance_scale: float = 4.0
    guidance_scale_2: float | None = None
    seed: int = 42
    fps: int = DEFAULT_VIDEO_FPS
    output_mp4_path: str | None = None
    keyframe_dir: str | None = None
    return_frames_b64: bool = True
    max_b64_frames: int = 0


class BenchmarkRequest(BaseModel):
    model_id: str | None = None
    steps: int | None = None
    seq_len_override: int | None = None


def create_app(engine: VisualEPEngine | None = None) -> FastAPI:
    eng = engine if engine is not None else VisualEPEngine()
    app = FastAPI(
        title="KISN-Visual-EP Universal Multi-GPU FP16 Engine",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        backend_status = eng.real_backend_status()
        return {
            "status": "ok",
            "model_id": eng.plan.model_id,
            "preset": eng.plan.preset,
            "dtype": eng.plan.dtype,
            "selected_gpu_pci": [g.pci_index for g in eng.plan.selected_gpus],
            "total_vram_gib": round(eng.plan.total_vram_gib, 2),
            "ep_size": eng.plan.ep_size,
            "cfg_parallel": eng.plan.cfg_parallel,
            "context_parallel": eng.plan.context_parallel,
            "zero_offload": eng.plan.zero_offload,
            "checkpoint_dir": eng.checkpoint_dir,
            "wan22_real_loaded": bool(backend_status.get("loaded", False)),
            "wan22_backend": backend_status,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "owned_by": "kisn-visual-ep", "modality": spec.modality}
                for mid, spec in MODEL_CATALOG.items()
            ],
        }

    @app.get("/v1/engine/topology")
    def get_topology(model_id: str | None = None) -> dict[str, Any]:
        if model_id is not None and model_id not in MODEL_CATALOG:
            raise HTTPException(status_code=400, detail=f"Unknown model_id '{model_id}'")
        return eng.topology_report(model_id=model_id)

    @app.post("/v1/engine/configure")
    def configure_engine(req: ConfigureRequest) -> dict[str, Any]:
        try:
            plan = eng.configure(
                EngineConfig(
                    model_id=req.model_id,
                    preset=req.preset,  # type: ignore[arg-type]
                    gpu_indices=req.gpu_indices,
                    exclude_pci_indices=req.exclude_pci_indices,
                    dtype=req.dtype,  # type: ignore[arg-type]
                    min_free_mib=req.min_free_mib,
                    ep_size=req.ep_size,
                    cfg_parallel=req.cfg_parallel,
                    context_parallel=req.context_parallel,
                    dp_groups=req.dp_groups,
                    spine_gpu_pci=req.spine_gpu_pci,
                )
            )
            return {"status": "ok", "plan": plan.to_dict()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/engine/benchmark")
    def run_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        try:
            return eng.benchmark_fp16_architecture(
                model_id=req.model_id,
                steps=req.steps,
                seq_len_override=req.seq_len_override,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/images/generations")
    def generate_image(req: ImageGenRequest) -> dict[str, Any]:
        try:
            w_s, h_s = req.size.lower().split("x")
            w, h = int(w_s), int(h_s)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid size '{req.size}', expected WxH") from exc
        img, meta = eng.generate_image(
            prompt=req.prompt,
            width=w,
            height=h,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
        )
        return {
            "created": int(time.time()),
            "data": [{"b64_json": pil_to_base64_png(img), "revised_prompt": req.prompt}],
            "kisn_meta": meta,
        }

    @app.post("/v1/videos/generations")
    def generate_video(req: VideoGenRequest) -> dict[str, Any]:
        """Run video generation (real Wan 2.2 when checkpoint is configured, else preview).

        実動画生成では `output_mp4_path` へのMP4保存と、`max_b64_frames` による
        代表キーフレームのみbase64返却（JSON肥大防止）に対応する。
        """
        try:
            frames, meta = eng.generate_video(
                prompt=req.prompt,
                width=req.width,
                height=req.height,
                num_frames=req.num_frames,
                steps=req.steps,
                guidance_scale=req.guidance_scale,
                guidance_scale_2=req.guidance_scale_2,
                negative_prompt=req.negative_prompt,
                seed=req.seed,
                fps=req.fps,
                output_mp4_path=req.output_mp4_path,
                keyframe_dir=req.keyframe_dir,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not req.return_frames_b64:
            encoded_frames: list[str] = []
        elif req.max_b64_frames > 0 and len(frames) > req.max_b64_frames:
            indices = _select_keyframe_indices(len(frames), req.max_b64_frames)
            encoded_frames = [pil_to_base64_png(frames[i]) for i in indices]
        else:
            encoded_frames = [pil_to_base64_png(f) for f in frames]

        return {
            "created": int(time.time()),
            "frames_b64_png": encoded_frames,
            "mp4_path": meta.get("mp4_path"),
            "keyframe_paths": meta.get("keyframe_paths", []),
            "kisn_meta": meta,
        }

    return app
