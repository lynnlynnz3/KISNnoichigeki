"""R817: R777e の source（R760・R772・R774・R777 まで当てたもの）に、hot expert の gate・up をユニット単位で計算する道を足す。
足すファイル：ggml/src/ggml-cuda/unit-moe-r817.cu・.cuh（scripts/unit_moe_r817.cu・.cuh の写し）。
ggml-cuda.cu の変更（GGML_CUDA_UNIT_MOE が無ければ元と同じ）：
  - mul_mat_id の入口で、ユニット単位の対象（ffn_moe_up-/ffn_moe_gate-、VRAM の IQ3_XXS）ならそちらで計算して戻る
  - 対象の行列は host に ids を写すので、CUDA Graph を使わない側（needs_sync）に回す
  - up・gate・glu をまとめる fused の道には入れない
使い方: python3 apply_unit_moe_r817.py SRC_DIR スクリプトのdir
"""
import shutil
import sys
from pathlib import Path

MARK = ".r817-patched"
REL = "ggml/src/ggml-cuda/ggml-cuda.cu"
PATCHES = [
    ("#include <unordered_map>   // R777\n",
     "#include <unordered_map>   // R777\n#include \"unit-moe-r817.cuh\"   // R817\n"),
    ("                                          const ggml_tensor * ffn_gate_scale = nullptr) {\n",
     "                                          const ggml_tensor * ffn_gate_scale = nullptr) {\n"
     "    if (ggml_cuda_unit_moe_applies(ffn_up) || ggml_cuda_unit_moe_applies(ffn_gate)) {\n"
     "        return false;   // R817: computed unit by unit, not fused\n"
     "    }\n"),
    ("static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {\n",
     "static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {\n"
     "    if (ggml_cuda_unit_moe_applies(dst)) {\n"
     "        return true;   // R817: copies ids to the host\n"
     "    }\n"),
    ("    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;\n\n    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n",
     "    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;\n\n"
     "    if (ggml_cuda_unit_moe_applies(dst)) {   // R817\n"
     "        ggml_cuda_unit_moe_mul_mat_id(ctx, dst);\n"
     "        return;\n"
     "    }\n\n    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n"),
]


def main():
    src, scripts = Path(sys.argv[1]), Path(sys.argv[2])
    if (src / MARK).exists():
        print("already patched")
        return
    cuda_dir = src / "ggml/src/ggml-cuda"
    # Prefer upgraded R850 (int4 sketch + DRAM cold Unit-MoE) when present in scripts dir.
    cu_src = scripts / "unit_moe_r850.cu"
    if not cu_src.exists():
        cu_src = scripts / "unit_moe_r817.cu"
    shutil.copy(cu_src, cuda_dir / "unit-moe-r817.cu")
    shutil.copy(scripts / "unit_moe_r817.cuh", cuda_dir / "unit-moe-r817.cuh")
    path = src / REL
    text = path.read_text()
    for old, new in PATCHES:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"anchor found {n} times: {old[:60]!r}")
        text = text.replace(old, new, 1)
    path.write_text(text)
    (src / MARK).write_text("R817\n")
    print("patched")


if __name__ == "__main__":
    main()
