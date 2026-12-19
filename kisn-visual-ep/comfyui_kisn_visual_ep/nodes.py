"""Drop-in ComfyUI Custom Nodes backed by the universal kisn-visual-ep engine.

Users can choose GPU indices, parallel preset (`auto`, `max_speed`, `balanced_vram`,
`low_vram`, `custom`), precision (`auto`, `fp16`, `bf16`), and either run in-process
or connect to a remote `kisn-visual-ep serve` HTTP server (e.g., Orchestra 8-GPU PC
controlled from a laptop running ComfyUI!).
"""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from typing import Any

import numpy as np
from PIL import Image

from kisn_visual_ep.pipelines import VisualEPEngine
from kisn_visual_ep.topology import EngineConfig, MODEL_CATALOG


def _pil_to_comfy_tensor(images: list[Image.Image]) -> Any:
    """Convert PIL RGB image(s) to ComfyUI IMAGE tensor [B, H, W, 3] float32 in [0, 1]."""
    arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images], axis=0)
    try:
        import torch  # type: ignore

        return torch.from_numpy(arr)
    except Exception:
        return arr


class KISNVisualEPConfigNode:
    """User-selectable multi-GPU topology & preset picker node for ComfyUI."""

    CATEGORY = "KISN-Visual-EP"
    RETURN_TYPES = ("KISN_EP_HANDLE", "STRING")
    RETURN_NAMES = ("engine", "plan_json")
    FUNCTION = "configure"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_id": (sorted(MODEL_CATALOG.keys()), {"default": "wan22_27b_moe"}),
                "preset": (["auto", "max_speed", "balanced_vram", "low_vram", "custom"], {"default": "auto"}),
                "gpu_indices": ("STRING", {"default": "auto", "multiline": False}),
                "exclude_pci_indices": ("STRING", {"default": "", "multiline": False}),
                "dtype": (["auto", "fp16", "bf16"], {"default": "auto"}),
            },
            "optional": {
                "backend_url": ("STRING", {"default": "", "multiline": False}),
                "checkpoint_dir": ("STRING", {"default": "", "multiline": False}),
                "ep_size": ("INT", {"default": 0, "min": 0, "max": 16}),
                "cfg_parallel": ("INT", {"default": 0, "min": 0, "max": 2}),
                "context_parallel": ("INT", {"default": 0, "min": 0, "max": 8}),
            },
        }

    def configure(
        self,
        model_id: str,
        preset: str,
        gpu_indices: str,
        exclude_pci_indices: str,
        dtype: str,
        backend_url: str = "",
        checkpoint_dir: str = "",
        ep_size: int = 0,
        cfg_parallel: int = 0,
        context_parallel: int = 0,
    ) -> tuple[dict[str, Any], str]:
        g_list = (
            None
            if not gpu_indices.strip() or gpu_indices.strip().lower() == "auto"
            else [int(x.strip()) for x in gpu_indices.split(",") if x.strip().isdigit()]
        )
        excl_list = [int(x.strip()) for x in exclude_pci_indices.split(",") if x.strip().isdigit()]

        if backend_url.strip():
            url = backend_url.strip().rstrip("/")
            payload = json.dumps(
                {
                    "model_id": model_id,
                    "preset": preset,
                    "gpu_indices": g_list,
                    "exclude_pci_indices": excl_list,
                    "dtype": dtype,
                    "ep_size": ep_size,
                    "cfg_parallel": cfg_parallel,
                    "context_parallel": context_parallel,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{url}/v1/engine/configure",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            handle = {"mode": "http", "backend_url": url, "plan": body["plan"]}
            return (handle, json.dumps(body["plan"], indent=2, ensure_ascii=False))

        cfg = EngineConfig(
            model_id=model_id,
            preset=preset,  # type: ignore[arg-type]
            gpu_indices=g_list,
            exclude_pci_indices=excl_list,
            dtype=dtype,  # type: ignore[arg-type]
            ep_size=ep_size,
            cfg_parallel=cfg_parallel,
            context_parallel=context_parallel,
        )
        eng = VisualEPEngine(cfg, checkpoint_dir=checkpoint_dir.strip() or None)
        handle = {"mode": "local", "engine": eng, "plan": eng.plan.to_dict()}
        return (handle, json.dumps(eng.plan.to_dict(), indent=2, ensure_ascii=False))


class KISNVisualEPImageGenNode:
    """Generate an IMAGE tensor using the configured KISN-Visual-EP engine."""

    CATEGORY = "KISN-Visual-EP"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "meta_json")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "engine": ("KISN_EP_HANDLE",),
                "prompt": ("STRING", {"default": "A cinematic landscape at dawn", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            }
        }

    def generate(
        self,
        engine: dict[str, Any],
        prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance_scale: float,
        seed: int,
    ) -> tuple[Any, str]:
        if engine["mode"] == "http":
            payload = json.dumps(
                {
                    "prompt": prompt,
                    "size": f"{width}x{height}",
                    "steps": steps,
                    "guidance_scale": guidance_scale,
                    "seed": seed,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{engine['backend_url']}/v1/images/generations",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = base64.b64decode(body["data"][0]["b64_json"])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            return (_pil_to_comfy_tensor([img]), json.dumps(body.get("kisn_meta", {}), indent=2))

        eng: VisualEPEngine = engine["engine"]
        img, meta = eng.generate_image(
            prompt=prompt, width=width, height=height, steps=steps, guidance_scale=guidance_scale, seed=seed
        )
        return (_pil_to_comfy_tensor([img]), json.dumps(meta, indent=2))


class KISNVisualEPVideoGenNode:
    """Generate a video frame batch (ComfyUI IMAGE [F, H, W, 3]) via KISN-Visual-EP."""

    CATEGORY = "KISN-Visual-EP"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "meta_json")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "engine": ("KISN_EP_HANDLE",),
                "prompt": ("STRING", {"default": "Ocean waves rolling onto a rocky coast, slow motion", "multiline": True}),
                "width": ("INT", {"default": 1280, "min": 256, "max": 1920, "step": 64}),
                "height": ("INT", {"default": 720, "min": 256, "max": 1080, "step": 64}),
                "num_frames": ("INT", {"default": 17, "min": 1, "max": 161, "step": 4}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            }
        }

    def generate(
        self,
        engine: dict[str, Any],
        prompt: str,
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        guidance_scale: float,
        seed: int,
    ) -> tuple[Any, str]:
        if engine["mode"] == "http":
            payload = json.dumps(
                {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "num_frames": num_frames,
                    "steps": steps,
                    "guidance_scale": guidance_scale,
                    "seed": seed,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{engine['backend_url']}/v1/videos/generations",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            frames = [
                Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                for b64 in body["frames_b64_png"]
            ]
            return (_pil_to_comfy_tensor(frames), json.dumps(body.get("kisn_meta", {}), indent=2))

        eng: VisualEPEngine = engine["engine"]
        frames, meta = eng.generate_video(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        return (_pil_to_comfy_tensor(frames), json.dumps(meta, indent=2))


NODE_CLASS_MAPPINGS = {
    "KISNVisualEPConfig": KISNVisualEPConfigNode,
    "KISNVisualEPImageGen": KISNVisualEPImageGenNode,
    "KISNVisualEPVideoGen": KISNVisualEPVideoGenNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KISNVisualEPConfig": "KISN Visual-EP Multi-GPU Config",
    "KISNVisualEPImageGen": "KISN Visual-EP Image Generate",
    "KISNVisualEPVideoGen": "KISN Visual-EP Video Generate",
}
