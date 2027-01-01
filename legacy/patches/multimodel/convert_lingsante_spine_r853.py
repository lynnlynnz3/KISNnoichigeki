"""R853: Convert inclusionAI/LingSante-3.1-flash-MXFP4 non-expert spine to native bailingmoe3 GGUF.

責務（Responsibilities）:
  - 上流 llama.cpp の conversion/bailingmoe3.py（BailingMoeV3Model）をそのまま再利用し、
    routed expert（.mlp.experts.*、280 GiB）だけを除外して背骨（embeddings, lm_head,
    Dense 4 層, KDA 63 層, Gated MLA 9 層, Shared Expert 68 層, Router 68 層）のみの
    Q8_0 GGUF（約 13〜15 GiB）を数分で生成する。
  - GPU を一切使わず CPU のみで実行する（稼働中の V100 サーバーに無影響）。

使い方:
  python3 convert_lingsante_spine_r853.py <llama_cpp_dir> <hf_dir> <out_gguf>
"""
from pathlib import Path
import sys


def main() -> None:
    if len(sys.argv) != 4:
        sys.stderr.write("Usage: python3 convert_lingsante_spine_r853.py <llama_cpp_dir> <hf_dir> <out_gguf>\n")
        sys.exit(2)

    llama_dir = Path(sys.argv[1]).resolve()
    hf_dir = Path(sys.argv[2]).resolve()
    out_gguf = Path(sys.argv[3]).resolve()
    out_gguf.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(llama_dir))
    sys.path.insert(0, str(llama_dir / "gguf-py"))

    import convert_hf_to_gguf  # noqa: E402
    from conversion.bailingmoe3 import BailingMoeV3Model  # noqa: E402

    # routed expert（.mlp.experts.*）だけをスキップして背骨 GGUF のみを高速生成する
    orig_filter = BailingMoeV3Model.filter_tensors.__func__

    @classmethod
    def spine_only_filter(cls, item):
        name, _gen = item
        if ".mlp.experts." in name:
            return None
        return orig_filter(cls, item)

    BailingMoeV3Model.filter_tensors = spine_only_filter

    sys.argv = [
        str(llama_dir / "convert_hf_to_gguf.py"),
        str(hf_dir),
        "--outfile",
        str(out_gguf),
        "--outtype",
        "q8_0",
        "--no-mtp",
    ]
    convert_hf_to_gguf.main()
    print(f"SPINE_GGUF_DONE: {out_gguf} ({out_gguf.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
