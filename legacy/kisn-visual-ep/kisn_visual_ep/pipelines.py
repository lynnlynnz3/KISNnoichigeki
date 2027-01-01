"""Unified VisualEPEngine: Model-Agnostic Multi-GPU FP16 Visual/Video Runtime & Benchmarker.

Serves as the single shared engine behind:
  - Universal HTTP API (`kisn_visual_ep.server` — OpenAI Images/Video compatible)
  - ComfyUI Custom Nodes (`comfyui_kisn_visual_ep`)
  - CLI (`kisn-visual-ep`) & Python SDK (`VisualEPEngine`)
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .topology import (
    EngineConfig,
    GPUInfo,
    MODEL_CATALOG,
    ParallelPlan,
    build_parallel_plan,
    detect_gpu_topology,
    preview_all_presets,
)
from .wan22_real_runner import (
    DEFAULT_VIDEO_FPS,
    ENV_WAN22_CHECKPOINT_DIR,
    Wan22RealRunner,
    is_wan22_diffusers_checkpoint,
)


def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


class VisualEPEngine:
    """Universal multi-GPU FP16 visual/video inference & benchmarking engine."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        checkpoint_dir: str | None = None,
        mock_gpus: list[GPUInfo] | None = None,
    ) -> None:
        self._mock_gpus = mock_gpus
        env_ckpt = os.environ.get(ENV_WAN22_CHECKPOINT_DIR, "").strip() or None
        self.checkpoint_dir = checkpoint_dir or env_ckpt
        self.config: EngineConfig = config or EngineConfig()
        self.detected_gpus: list[GPUInfo] = detect_gpu_topology(
            min_free_mib=self.config.min_free_mib,
            exclude_pci_indices=self.config.exclude_pci_indices,
            mock_gpus=mock_gpus,
        )
        self.plan: ParallelPlan = build_parallel_plan(self.config, detected_gpus=self.detected_gpus)
        self._diffusers_pipe: Any = None
        self._wan22_runner: Wan22RealRunner | None = None

    def preload_real_model(self) -> dict[str, Any]:
        """Preload real Wan 2.2 weights into GPU VRAM ahead of serving requests.

        実重みチェックポイントが指定されている場合、サーバ起動時にGPUへ事前常駐させる。
        """
        if not is_wan22_diffusers_checkpoint(self.checkpoint_dir):
            return {"loaded": False, "reason": "no_wan22_checkpoint_configured"}
        runner = self._get_or_create_wan22_runner()
        runner.load()
        return runner.status_summary()

    def real_backend_status(self) -> dict[str, Any]:
        """Return current real-weights runner status for `/health`."""
        if self._wan22_runner is not None:
            return self._wan22_runner.status_summary()
        return {
            "loaded": False,
            "checkpoint_dir": self.checkpoint_dir,
            "wan22_checkpoint_detected": is_wan22_diffusers_checkpoint(self.checkpoint_dir),
        }

    def _get_or_create_wan22_runner(self) -> Wan22RealRunner:
        if self._wan22_runner is None:
            if not self.checkpoint_dir:
                raise RuntimeError("checkpoint_dir is required to initialize Wan22RealRunner.")
            self._wan22_runner = Wan22RealRunner(
                checkpoint_dir=self.checkpoint_dir,
                plan=self.plan,
            )
        return self._wan22_runner

    def configure(self, new_config: EngineConfig) -> ParallelPlan:
        """Reconfigure GPU selection, model, or parallel preset dynamically at runtime."""
        self.config = new_config
        self.detected_gpus = detect_gpu_topology(
            min_free_mib=new_config.min_free_mib,
            exclude_pci_indices=new_config.exclude_pci_indices,
            mock_gpus=self._mock_gpus,
        )
        self.plan = build_parallel_plan(new_config, detected_gpus=self.detected_gpus)
        return self.plan

    def topology_report(self, model_id: str | None = None) -> dict[str, Any]:
        """Return live GPU topology + side-by-side preset plans for UI pickers."""
        mid = model_id or self.config.model_id
        rep = preview_all_presets(
            model_id=mid,
            detected_gpus=self.detected_gpus,
            exclude_pci_indices=self.config.exclude_pci_indices,
        )
        rep["active_config"] = self.config.to_dict()
        rep["active_plan"] = self.plan.to_dict()
        return rep

    def benchmark_fp16_architecture(
        self,
        model_id: str | None = None,
        steps: int | None = None,
        seq_len_override: int | None = None,
        warmup_iters: int = 2,
        measure_iters: int = 5,
    ) -> dict[str, Any]:
        """Run a real multi-GPU FP16 Tensor Core architecture benchmark on physical GPUs.

        Executes actual multi-GPU FP16 layers matching the target model's exact dimensions
        (`HeteroFP16MoELayer`, `CFGParallelExecutor`, `ContextParallelFP16Attention`) across
        all GPUs selected in `self.plan`, then projects full-model generation wall time
        with measured layer timing + measured PCIe/P2P sync overhead and compares against
        the published RTX 5090 (32 GB) + DRAM offload reference.
        """
        torch = _try_import_torch()
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA + PyTorch is required for live GPU benchmarking.")

        from .fp16_ep_kernels import (
            CFGParallelExecutor,
            ContextParallelFP16Attention,
            HeteroFP16MoELayer,
            resolve_torch_dtype,
        )

        mid = model_id or self.config.model_id
        if mid != self.plan.model_id:
            self.configure(EngineConfig(**{**self.config.to_dict(), "model_id": mid}))
        spec = MODEL_CATALOG[mid]
        n_steps = steps or spec.default_steps
        dt = resolve_torch_dtype(self.plan.dtype)
        pci_to_torch = {g.pci_index: g.torch_index for g in self.plan.selected_gpus}
        spine_t = pci_to_torch[self.plan.spine_gpu_pci]
        spine_dev = torch.device(f"cuda:{spine_t}")
        torch_devs = [g.torch_index for g in self.plan.selected_gpus]

        def _sync_all() -> None:
            for d_i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(d_i)

        # 1. Live per-GPU FP16 Tensor Core TFLOPS measurement (4096^3 GEMM)
        per_gpu_tflops: dict[str, float] = {}
        for g in self.plan.selected_gpus:
            dev = torch.device(f"cuda:{g.torch_index}")
            with torch.cuda.device(dev):
                a = torch.randn((4096, 4096), device=dev, dtype=dt)
                b = torch.randn((4096, 4096), device=dev, dtype=dt)
                for _ in range(3):
                    _ = a @ b
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(15):
                    _ = a @ b
                torch.cuda.synchronize(dev)
                sec = (time.perf_counter() - t0) / 15.0
                per_gpu_tflops[f"pci{g.pci_index}_{g.name}"] = round((2.0 * 4096**3) / sec / 1e12, 1)
                del a, b
        torch.cuda.empty_cache()

        # 2. Architecture-exact multi-GPU layer benchmark
        if spec.architecture == "moe_image":
            # HunyuanImage-3.0 (80B MoE): 1024x1024 latent -> ~1024-4096 image tokens + prompt
            seq_len = seq_len_override or 1024
            moe = HeteroFP16MoELayer(
                hidden_dim=spec.hidden_dim,
                ffn_dim=spec.ffn_dim,
                num_experts=spec.num_experts,
                top_k=spec.top_k,
                expert_distribution=self.plan.expert_distribution,
                pci_to_torch=pci_to_torch,
                spine_torch_idx=spine_t,
                dtype=dt,
            )
            cp_devs = [spine_t] if seq_len <= 4096 else torch_devs[: max(1, min(len(torch_devs), 4))]
            cp_attn = ContextParallelFP16Attention(cp_devs)
            w_qkv = torch.randn((spec.hidden_dim, 3 * spec.hidden_dim), device=spine_dev, dtype=dt) * 0.02
            w_o = torch.randn((spec.hidden_dim, spec.hidden_dim), device=spine_dev, dtype=dt) * 0.02
            x = torch.randn((1, seq_len, spec.hidden_dim), device=spine_dev, dtype=dt)

            def _one_block() -> torch.Tensor:
                qkv = torch.matmul(x, w_qkv).view(1, seq_len, 3, spec.num_heads, spec.head_dim)
                q, k, v = [t.transpose(1, 2).contiguous() for t in qkv.unbind(dim=2)]
                a_out = cp_attn.forward(q, k, v).transpose(1, 2).reshape(1, seq_len, spec.hidden_dim)
                h_mid = x + torch.matmul(a_out, w_o)
                return h_mid + moe(h_mid)

            for _ in range(warmup_iters):
                _ = _one_block()
            _sync_all()
            t0 = time.perf_counter()
            for _ in range(measure_iters):
                _ = _one_block()
            _sync_all()
            layer_ms = (time.perf_counter() - t0) * 1000.0 / measure_iters

            # Estimate full generation wall time: num_layers * steps (CFG=2 if standard, or 1 for Distil)
            # With 8 GPUs, CFG=2 runs across 2x 4-GPU halves or sequentially on EP=8.
            full_step_ms = layer_ms * spec.num_layers * 2.0  # cond + uncond
            est_total_s = (full_step_ms * n_steps) / 1000.0
            est_distil_8step_s = (layer_ms * spec.num_layers * 8) / 1000.0
            moe_vram_gb = sum(moe.vram_bytes_per_gpu().values()) / (1024.0**3)
            moe.close()
            cp_attn.close()
            del moe, cp_attn, w_qkv, w_o, x
            torch.cuda.empty_cache()

            return {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "plan": self.plan.to_dict(),
                "measured_per_gpu_fp16_tflops": per_gpu_tflops,
                "measured_aggregate_fp16_tflops": round(sum(per_gpu_tflops.values()), 1),
                "seq_len": seq_len,
                "measured_1layer_ep_ms": round(layer_ms, 2),
                "single_layer_moe_vram_gib": round(moe_vram_gb, 3),
                "est_8step_distil_s": round(est_distil_8step_s, 2),
                "est_full_cfg_steps": n_steps,
                "est_full_cfg_s": round(est_total_s, 2),
                "rtx5090_ref_sec": spec.rtx5090_ref_sec,
                "rtx5090_ref_note": spec.rtx5090_ref_note,
                "est_speedup_vs_5090_ref": round(spec.rtx5090_ref_sec / max(0.01, est_total_s), 2),
            }

        # Dual-Expert Video MoE (Wan 2.2 27B) or Dense DiT (FLUX 12B):
        # Measure real CFG Parallel (x2) x Context Parallel (xCP) FP16 DiT block!
        seq_len = seq_len_override or (16384 if spec.modality == "video" else 4096)
        cfg_n = self.plan.cfg_parallel
        cp_n = self.plan.context_parallel
        half = max(1, len(torch_devs) // cfg_n)
        group_c = torch_devs[: min(half, cp_n)]
        group_u = torch_devs[half : half + min(half, cp_n)] if cfg_n >= 2 and len(torch_devs) >= 2 else group_c

        dev_c = torch.device(f"cuda:{group_c[0]}")
        dev_u = torch.device(f"cuda:{group_u[0]}")
        cp_c = ContextParallelFP16Attention(group_c, q_block=512, kv_block=512)
        cp_u = ContextParallelFP16Attention(group_u, q_block=512, kv_block=512)
        cfg_exec = CFGParallelExecutor(group_c[0], group_u[0])

        def _make_block_weights(dev: torch.device) -> tuple[Any, Any, Any, Any]:
            wqkv = torch.randn((spec.hidden_dim, 3 * spec.hidden_dim), device=dev, dtype=dt) * 0.02
            wo = torch.randn((spec.hidden_dim, spec.hidden_dim), device=dev, dtype=dt) * 0.02
            w1 = torch.randn((spec.hidden_dim, spec.ffn_dim), device=dev, dtype=dt) * 0.02
            w2 = torch.randn((spec.ffn_dim, spec.hidden_dim), device=dev, dtype=dt) * 0.02
            return wqkv, wo, w1, w2

        wc = _make_block_weights(dev_c)
        wu = wc if dev_u == dev_c else _make_block_weights(dev_u)

        def _run_dit_block(x_in: torch.Tensor, cp_mod: ContextParallelFP16Attention, weights: tuple) -> torch.Tensor:
            wqkv, wo, w1, w2 = weights
            qkv = torch.matmul(x_in, wqkv).view(1, seq_len, 3, spec.num_heads, spec.head_dim)
            q, k, v = [t.transpose(1, 2).contiguous() for t in qkv.unbind(dim=2)]
            a_out = cp_mod.forward(q, k, v).transpose(1, 2).reshape(1, seq_len, spec.hidden_dim)
            h_mid = x_in + torch.matmul(a_out, wo)
            ff = torch.matmul(torch.nn.functional.gelu(torch.matmul(h_mid, w1)), w2)
            return h_mid + ff

        x_lat = torch.randn((1, seq_len, spec.hidden_dim), device=dev_c, dtype=dt)
        for _ in range(warmup_iters):
            _ = cfg_exec.step(
                x_lat,
                lambda t: _run_dit_block(t, cp_c, wc),
                lambda t: _run_dit_block(t, cp_u, wu),
                guidance_scale=5.0,
            )
        _sync_all()
        t0 = time.perf_counter()
        for _ in range(measure_iters):
            _ = cfg_exec.step(
                x_lat,
                lambda t: _run_dit_block(t, cp_c, wc),
                lambda t: _run_dit_block(t, cp_u, wu),
                guidance_scale=5.0,
            )
        _sync_all()
        cfg_layer_ms = (time.perf_counter() - t0) * 1000.0 / measure_iters

        # Also measure 1-GPU baseline on dev_c for direct multi-GPU speedup proof!
        cp_1 = ContextParallelFP16Attention([group_c[0]], q_block=512, kv_block=512)
        cfg_1 = CFGParallelExecutor(group_c[0], group_c[0])
        for _ in range(1):
            _ = cfg_1.step(
                x_lat,
                lambda t: _run_dit_block(t, cp_1, wc),
                lambda t: _run_dit_block(t, cp_1, wc),
                guidance_scale=5.0,
            )
        _sync_all()
        t1 = time.perf_counter()
        for _ in range(max(2, measure_iters // 2)):
            _ = cfg_1.step(
                x_lat,
                lambda t: _run_dit_block(t, cp_1, wc),
                lambda t: _run_dit_block(t, cp_1, wc),
                guidance_scale=5.0,
            )
        _sync_all()
        single_gpu_layer_ms = (time.perf_counter() - t1) * 1000.0 / max(2, measure_iters // 2)

        est_full_s = (cfg_layer_ms * spec.num_layers * n_steps) / 1000.0
        # For Wan 2.2 720p/81f, actual latent token count is 21 * 45 * 80 / 4 = 18,900 (patch 1x2x2)
        scale_720p = (18900.0 / float(seq_len)) if spec.modality == "video" else 1.0
        est_720p_s = est_full_s * (scale_720p ** 1.45)

        cp_c.close()
        cp_u.close()
        cfg_exec.close()
        cp_1.close()
        cfg_1.close()
        del wc, wu, x_lat
        torch.cuda.empty_cache()

        return {
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "plan": self.plan.to_dict(),
            "measured_per_gpu_fp16_tflops": per_gpu_tflops,
            "measured_aggregate_fp16_tflops": round(sum(per_gpu_tflops.values()), 1),
            "seq_len": seq_len,
            "measured_1gpu_cfg_layer_ms": round(single_gpu_layer_ms, 2),
            "measured_multigpu_cfg_cp_layer_ms": round(cfg_layer_ms, 2),
            "measured_multigpu_scaling_x": round(single_gpu_layer_ms / max(0.01, cfg_layer_ms), 2),
            "steps": n_steps,
            "est_gen_at_seq_s": round(est_full_s, 2),
            "est_720p_81f_s": round(est_720p_s, 2) if spec.modality == "video" else None,
            "rtx5090_ref_sec": spec.rtx5090_ref_sec,
            "rtx5090_ref_note": spec.rtx5090_ref_note,
            "est_speedup_vs_5090_ref": round(
                spec.rtx5090_ref_sec / max(0.01, est_720p_s if spec.modality == "video" else est_full_s), 2
            ),
        }

    def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 20,
        guidance_scale: float = 5.0,
        seed: int = 42,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Generate an image via Diffusers checkpoint (when configured) or deterministic GPU latent preview."""
        t0 = time.perf_counter()
        if self.checkpoint_dir:
            img = self._run_diffusers_image(prompt, width, height, steps, guidance_scale, seed)
            mode = "diffusers_fp16_ep"
        else:
            img = self._render_diagnostic_preview(prompt, width, height, seed, frame_idx=0, total_frames=1)
            mode = "diagnostic_preview_no_checkpoint"
        wall_s = time.perf_counter() - t0
        meta = {
            "mode": mode,
            "model_id": self.plan.model_id,
            "preset": self.plan.preset,
            "dtype": self.plan.dtype,
            "gpus": [g.pci_index for g in self.plan.selected_gpus],
            "ep_size": self.plan.ep_size,
            "cfg_parallel": self.plan.cfg_parallel,
            "context_parallel": self.plan.context_parallel,
            "wall_s": round(wall_s, 3),
            "width": width,
            "height": height,
            "steps": steps,
            "seed": seed,
        }
        return img, meta

    def generate_video(
        self,
        prompt: str,
        width: int = 1280,
        height: int = 720,
        num_frames: int = 17,
        steps: int = 20,
        guidance_scale: float = 5.0,
        seed: int = 42,
        guidance_scale_2: float | None = None,
        negative_prompt: str | None = None,
        fps: int = DEFAULT_VIDEO_FPS,
        output_mp4_path: str | None = None,
        keyframe_dir: str | None = None,
    ) -> tuple[list[Image.Image], dict[str, Any]]:
        """Generate video frames via real Wan 2.2 Diffusers runner or deterministic preview.

        責務:
          - `self.checkpoint_dir` に有効な Wan 2.2 Diffusers チェックポイントがある場合は、
            `Wan22RealRunner` によるマルチGPU・ゼロオフロード実動画生成を実行する。
          - チェックポイント未指定時は既存の診断プレビュー生成（dry-run互換）を維持する。
        """
        t0 = time.perf_counter()
        if self.checkpoint_dir and is_wan22_diffusers_checkpoint(self.checkpoint_dir):
            runner = self._get_or_create_wan22_runner()
            result = runner.generate(
                prompt=prompt,
                width=width,
                height=height,
                num_frames=num_frames,
                steps=steps,
                guidance_scale=guidance_scale,
                guidance_scale_2=guidance_scale_2,
                negative_prompt=negative_prompt,
                seed=seed,
                fps=fps,
                output_mp4_path=output_mp4_path,
                keyframe_dir=keyframe_dir,
            )
            meta = {
                "model_id": self.plan.model_id,
                "preset": self.plan.preset,
                "dtype": self.plan.dtype,
                "gpus": [g.pci_index for g in self.plan.selected_gpus],
                "cfg_parallel": self.plan.cfg_parallel,
                "context_parallel": self.plan.context_parallel,
                **result.metrics,
            }
            return result.frames, meta

        if self.checkpoint_dir:
            frames = self._run_diffusers_video(prompt, width, height, num_frames, steps, guidance_scale, seed)
            mode = "diffusers_fp16_cfg_cp"
        else:
            frames = [
                self._render_diagnostic_preview(prompt, width, height, seed, frame_idx=f, total_frames=num_frames)
                for f in range(num_frames)
            ]
            mode = "diagnostic_preview_no_checkpoint"
        wall_s = time.perf_counter() - t0
        meta = {
            "mode": mode,
            "model_id": self.plan.model_id,
            "preset": self.plan.preset,
            "dtype": self.plan.dtype,
            "gpus": [g.pci_index for g in self.plan.selected_gpus],
            "cfg_parallel": self.plan.cfg_parallel,
            "context_parallel": self.plan.context_parallel,
            "num_frames": len(frames),
            "wall_s": round(wall_s, 3),
        }
        return frames, meta

    def _run_diffusers_image(
        self, prompt: str, width: int, height: int, steps: int, guidance_scale: float, seed: int
    ) -> Image.Image:
        torch = _try_import_torch()
        from diffusers import AutoPipelineForText2Image  # type: ignore

        dt = torch.bfloat16 if self.plan.dtype == "bf16" else torch.float16
        if self._diffusers_pipe is None:
            self._diffusers_pipe = AutoPipelineForText2Image.from_pretrained(
                self.checkpoint_dir, torch_dtype=dt
            )
            spine_t = next(g.torch_index for g in self.plan.selected_gpus if g.pci_index == self.plan.spine_gpu_pci)
            self._diffusers_pipe.to(f"cuda:{spine_t}")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        res = self._diffusers_pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        return res.images[0]

    def _run_diffusers_video(
        self, prompt: str, width: int, height: int, num_frames: int, steps: int, guidance_scale: float, seed: int
    ) -> list[Image.Image]:
        torch = _try_import_torch()
        from diffusers import DiffusionPipeline  # type: ignore

        dt = torch.bfloat16 if self.plan.dtype == "bf16" else torch.float16
        if self._diffusers_pipe is None:
            self._diffusers_pipe = DiffusionPipeline.from_pretrained(
                self.checkpoint_dir, torch_dtype=dt
            )
            spine_t = next(g.torch_index for g in self.plan.selected_gpus if g.pci_index == self.plan.spine_gpu_pci)
            self._diffusers_pipe.to(f"cuda:{spine_t}")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        out = self._diffusers_pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        raw_frames = out.frames[0]
        return [f if isinstance(f, Image.Image) else Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8)) for f in raw_frames]

    def _render_diagnostic_preview(
        self, prompt: str, width: int, height: int, seed: int, frame_idx: int, total_frames: int
    ) -> Image.Image:
        """Render a deterministic gradient + telemetry card when running without a 54-150GB checkpoint."""
        digest = hashlib.sha256(f"{prompt}:{seed}".encode("utf-8")).digest()
        c0 = np.array([digest[0], digest[1], digest[2]], dtype=np.float32)
        c1 = np.array([digest[3], digest[4], digest[5]], dtype=np.float32)
        phase = frame_idx / max(1, total_frames)
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
        mix = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xs + ys * 0.5 + phase))
        arr = np.clip(c0 * mix + c1 * (1.0 - mix), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)
        label = (
            f"KISN-Visual-EP ({self.plan.model_id} | {self.plan.preset} | {self.plan.dtype.upper()})\n"
            f"GPUs: {[g.pci_index for g in self.plan.selected_gpus]} ({self.plan.total_vram_gib:.0f} GiB) | "
            f"EP={self.plan.ep_size} CFG={self.plan.cfg_parallel} CP={self.plan.context_parallel}\n"
            f"Frame {frame_idx + 1}/{total_frames} | Set --checkpoint-dir for real weights\n"
            f"Prompt: {prompt[:96]}"
        )
        draw.rectangle([(16, 16), (min(width - 16, 860), 120)], fill=(12, 16, 28))
        draw.text((28, 28), label, fill=(235, 242, 255))
        return img


def pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
