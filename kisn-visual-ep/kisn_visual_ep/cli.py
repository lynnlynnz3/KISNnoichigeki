"""Command-line interface for kisn-visual-ep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipelines import VisualEPEngine
from .topology import EngineConfig, MODEL_CATALOG


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw or raw.strip().lower() == "auto":
        return None
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip().isdigit()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kisn-visual-ep",
        description="Universal Heterogeneous Multi-GPU FP16 Tensor Core Engine for Image & Video Generation",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # topology
    p_top = sub.add_parser("topology", help="Detect GPUs and preview all user-selectable parallel presets")
    p_top.add_argument("--model", default="wan22_27b_moe", choices=sorted(MODEL_CATALOG))
    p_top.add_argument("--exclude-gpus", default="")
    p_top.add_argument("--min-free-mib", type=int, default=4096)

    # bench
    p_b = sub.add_parser("bench", help="Run real multi-GPU FP16 Tensor Core architecture benchmark")
    p_b.add_argument("--model", default="wan22_27b_moe", choices=sorted(MODEL_CATALOG))
    p_b.add_argument("--preset", default="auto", choices=["auto", "max_speed", "balanced_vram", "low_vram", "custom"])
    p_b.add_argument("--gpus", default="auto", help="Comma-separated PCI GPU indices or 'auto'")
    p_b.add_argument("--exclude-gpus", default="")
    p_b.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    p_b.add_argument("--ep-size", type=int, default=0)
    p_b.add_argument("--cfg-parallel", type=int, default=0)
    p_b.add_argument("--context-parallel", type=int, default=0)
    p_b.add_argument("--steps", type=int, default=0)
    p_b.add_argument("--seq-len", type=int, default=0)
    p_b.add_argument("--out-json", default="")

    # serve
    p_s = sub.add_parser("serve", help="Launch OpenAI Images/Video compatible HTTP API server")
    p_s.add_argument("--host", default="0.0.0.0")
    p_s.add_argument("--port", type=int, default=18500)
    p_s.add_argument("--model", default="wan22_27b_moe", choices=sorted(MODEL_CATALOG))
    p_s.add_argument("--preset", default="auto", choices=["auto", "max_speed", "balanced_vram", "low_vram", "custom"])
    p_s.add_argument("--gpus", default="auto")
    p_s.add_argument("--exclude-gpus", default="")
    p_s.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    p_s.add_argument("--checkpoint-dir", default="")
    p_s.add_argument(
        "--preload",
        action="store_true",
        help="Preload real Wan 2.2 weights into GPU VRAM during server startup.",
    )

    args = ap.parse_args(argv)
    excl = _parse_int_list(getattr(args, "exclude_gpus", "")) or []

    if args.cmd == "topology":
        eng = VisualEPEngine(
            EngineConfig(model_id=args.model, exclude_pci_indices=excl, min_free_mib=args.min_free_mib)
        )
        print(json.dumps(eng.topology_report(args.model), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "bench":
        cfg = EngineConfig(
            model_id=args.model,
            preset=args.preset,
            gpu_indices=_parse_int_list(args.gpus),
            exclude_pci_indices=excl,
            dtype=args.dtype,
            ep_size=args.ep_size,
            cfg_parallel=args.cfg_parallel,
            context_parallel=args.context_parallel,
        )
        eng = VisualEPEngine(cfg)
        res = eng.benchmark_fp16_architecture(
            model_id=args.model,
            steps=args.steps or None,
            seq_len_override=args.seq_len or None,
        )
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        print(txt)
        if args.out_json:
            Path(args.out_json).write_text(txt, encoding="utf-8")
        return 0

    if args.cmd == "serve":
        import uvicorn

        from .server import create_app

        cfg = EngineConfig(
            model_id=args.model,
            preset=args.preset,
            gpu_indices=_parse_int_list(args.gpus),
            exclude_pci_indices=excl,
            dtype=args.dtype,
        )
        eng = VisualEPEngine(cfg, checkpoint_dir=args.checkpoint_dir or None)
        if args.preload and eng.checkpoint_dir:
            status = eng.preload_real_model()
            print(f"[kisn-visual-ep] Preloaded real backend: {json.dumps(status, ensure_ascii=False)}", flush=True)
        app = create_app(eng)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
