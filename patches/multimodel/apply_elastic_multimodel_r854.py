"""KISNnoichigeki (R854): Patch unit-gpu-r822.cu (GB10 UMA) with opt-in Elastic Arena standby.

責務（Responsibilities）:
  - LLAMA_UNIT_GPU_ELASTIC=1 設定時にのみ有効となる弾性ユニットキャッシュ制御
    （kisn_elastic_arena.cuh）を unit-gpu-r822.cu へ冪等に組み込む。
  - デフォルト（LLAMA_UNIT_GPU_ELASTIC 未設定）では動作・性能とも 100% 不変。
  - LLAMA_UNIT_GPU_ELASTIC=1 + LLAMA_UNIT_GPU_STATE_FILE=/tmp/model.state 設定時は、
    SIGUSR1 で動的キャッシュ（50〜65 GiB）を即座に OS へ返却（core.bin は完全保持）し、
    SIGUSR2 または次回推論時に自動で再有効化する。

使い方:
  python3 apply_elastic_multimodel_r854.py <llama_cpp_src_dir> <r854_dir>
"""
from pathlib import Path
import shutil
import sys

MARK = ".r854-elastic-patched"


def patch_unit_gpu(src_dir: Path, r854_dir: Path) -> None:
    cuda_dir = src_dir / "ggml/src/ggml-cuda"
    target = cuda_dir / "unit-gpu-r822.cu"
    if not target.exists():
        raise FileNotFoundError(f"Expected {target} (apply R822..R845 first)")

    shutil.copy2(r854_dir / "kisn_elastic_arena.cuh", cuda_dir / "kisn_elastic_arena.cuh")

    if (src_dir / MARK).exists():
        print("R854 already patched")
        return

    text = target.read_text()

    inc_old = '#include "unit-gpu-r822.cuh"\n'
    inc_new = (
        '#include "unit-gpu-r822.cuh"\n'
        '#include "kisn_elastic_arena.cuh"  // R854: opt-in elastic multi-model standby\n'
        'static kisn::ElasticArenaController g_kisn_elastic_ctrl;\n'
        'static bool g_kisn_elastic_enabled = false;\n'
    )
    assert text.count(inc_old) == 1, "Failed to locate unit-gpu-r822.cuh include"
    text = text.replace(inc_old, inc_new, 1)

    init_old = "    s.hand = n_core;\n"
    init_new = (
        "    s.hand = n_core;\n"
        "    // R854: opt-in elastic arena standby (SIGUSR1 park / SIGUSR2 unpark)\n"
        "    if (const char * ev = getenv(\"LLAMA_UNIT_GPU_ELASTIC\"); ev && atoi(ev) != 0) {\n"
        "        kisn::ElasticArenaConfig ecfg;\n"
        "        ecfg.arena_base = s.arena;\n"
        "        ecfg.n_slots = s.n_slots;\n"
        "        ecfg.core_slots = n_core;\n"
        "        ecfg.slot_bytes = s.slot_bytes;\n"
        "        ecfg.use_mlock = true;\n"
        "        ecfg.prefault_on_unpark = false;\n"
        "        if (const char * sf = getenv(\"LLAMA_UNIT_GPU_STATE_FILE\")) ecfg.state_file = sf;\n"
        "        g_kisn_elastic_enabled = g_kisn_elastic_ctrl.init(\n"
        "            ecfg, s.slot_of, table, s.slot_key.data(), s.ref, &s.hand);\n"
        "        fprintf(stderr, \"R854: elastic multi-model standby enabled=%d (state=%s)\\n\",\n"
        "                (int) g_kisn_elastic_enabled, ecfg.state_file.c_str());\n"
        "    }\n"
    )
    assert text.count(init_old) == 1, "Failed to locate s.hand = n_core"
    text = text.replace(init_old, init_new, 1)

    entry_old = "    if (!s.ok) ug_init(s);\n"
    entry_new = (
        "    if (!s.ok) ug_init(s);\n"
        "    std::unique_lock<std::mutex> kisn_elastic_guard;\n"
        "    if (g_kisn_elastic_enabled) kisn_elastic_guard = g_kisn_elastic_ctrl.acquire_active_lock();\n"
    )
    assert text.count(entry_old) == 1, "Failed to locate ug_init(s) call"
    text = text.replace(entry_old, entry_new, 1)

    target.write_text(text)
    (src_dir / MARK).write_text("ok\n")
    print(f"Patched {target} with R854 elastic multi-model standby")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: python3 apply_elastic_multimodel_r854.py <llama_cpp_src_dir> <r854_dir>\n")
        sys.exit(2)
    patch_unit_gpu(Path(sys.argv[1]), Path(sys.argv[2]))
