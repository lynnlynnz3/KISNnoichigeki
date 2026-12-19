#!/usr/bin/env python3
"""Gate-1 CPU Verification Suite for Wave V4 TP8 Python Bridge & Server Integration.

責務 (Responsibility):
  - ローカル Mac CPU (GPU / SSH 不使用) 上で以下 4 群の厳密単体・結合検証を行う:
      1. `clang++ -std=c++17 -Wall -Wextra -Werror` で `kimi_v7_v100_spine_tp8.h` をコンパイルし、
         全 6 種 TP8 構造体 + 3 種 DSpark/Tree 構造体の `sizeof` および全フィールド `offsetof` が
         Python `ctypes.Structure` 定義と 1 バイトの狂いもなく一致することを検証する。
      2. 全 93 層 (`0..92`) のキー写像・シャーディング方針・分割整除性 (`N=1,2,4,8`) および、
         実一時 `.safetensors` (`global_spine` + KDA/L0 + KDA/MoE + DSA非Indexer + DSA Indexer with
         3D BF16 `kv_b_proj [96, 256, 512]`, `[12288, 1, 4]` conv1d, `[1, 7168]` res_proj, `[1, 96, 1, 1]` A_log)
         からのロード＋即 `reader.close()` (mmap `BufferError` ゼロ) を検証する。
      3. モック `Tp8SpineBridge` + `KimiV7FastRunner` 結合往復テスト:
         - 通常 `forward_step` (`T=4` および `T=40` 自動 32-tok チャンク分割)
         - 再利用連続バッファ (`_tp8_r_logits_buf`, `_tp8_x_lat_buf`, `_tp8_h_normed_buf`) のポインタ不変確認
         - `moe_post_step` へ生 `y_lat` がビット同一のまま渡されること (二重 RMSNorm ゼロ確認!)
         - `lm_head` が `dspark_fast` で実行されること
         - `tree_plan` (`KisnTreeVerifyPlan`) -> `commit_tree_path` -> `rollback` ->
           `copy_aux_hidden_host` -> `get_dspark_export_view` -> `reset_cache(decay_moe_shift=1)` 整合。
      4. `kimi_nozo_server.py` の `--spine-tp8` / `--spine-tp8-lib` CLI 解析・`/health` の
         `spine.mode == "tp8" / "resident" / "streaming"` 応答・全編集 Python ファイルの `py_compile`。

ここでは扱わないこと (Out of Scope):
  - 実 8xV100 ハードウェアでの 93 層モデル読み込み・推論速度計測 (Orchestra Gate-2/3 担当)。
"""

from __future__ import annotations

import ctypes
import json
import py_compile
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

kScriptDir = Path(__file__).resolve().parent
if str(kScriptDir) not in sys.path:
    sys.path.insert(0, str(kScriptDir))

import kimi_nozo_server as nozo_srv  # noqa: E402
import kimi_v7_fast_proto as fast_proto  # noqa: E402
import kimi_v7_inference_proto as infer_proto  # noqa: E402
import kimi_v7_spine_tp8_bridge as tp8_bridge  # noqa: E402

kTp8HeaderPath = kScriptDir / "kimi_v7_v100_spine_tp8.h"


def _resolve_clangxx_cmd() -> list[str]:
    clt_clang = Path("/Library/Developer/CommandLineTools/usr/bin/clang++")
    clt_sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
    if clt_clang.exists():
        cmd = [str(clt_clang)]
        if clt_sdk.exists():
            cmd.extend(["-isysroot", str(clt_sdk)])
        return cmd
    found = shutil.which("clang++") or shutil.which("g++")
    if not found:
        raise RuntimeError("No C++17 compiler (clang++ or g++) found")
    return [found]


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """最小限かつ厳密仕様準拠の `.safetensors` ファイルを生成する (テスト専用ヘルパ)。"""
    header: dict[str, Any] = {}
    body_parts: list[bytes] = []
    offset = 0
    for name, (dtype_str, shape, raw_bytes) in tensors.items():
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw_bytes)],
        }
        body_parts.append(raw_bytes)
        offset += len(raw_bytes)
    h_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(h_bytes)))
        fp.write(h_bytes)
        for chunk in body_parts:
            fp.write(chunk)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u16 = (u32 >> 16).astype(np.uint16)
    return u16.tobytes()


def test_c_struct_sizeof_and_offsets_vs_clang() -> None:
    """Test 1: 全 9 種 C 構造体の `sizeof` と全フィールド `offsetof` を `clang++` 実測値と 1 バイト厳密照合。"""
    structs: list[tuple[str, type[ctypes.Structure]]] = [
        ("KimiTp8WeightDesc", tp8_bridge.KimiTp8WeightDesc),
        ("KimiTp8KdaLayerDesc", tp8_bridge.KimiTp8KdaLayerDesc),
        ("KimiTp8DsaLayerDesc", tp8_bridge.KimiTp8DsaLayerDesc),
        ("KimiTp8DenseMlpDesc", tp8_bridge.KimiTp8DenseMlpDesc),
        ("KimiTp8MoeSpineLayerDesc", tp8_bridge.KimiTp8MoeSpineLayerDesc),
        ("KimiTp8VramStats", tp8_bridge.KimiTp8VramStats),
        ("KisnTreeVerifyPlan", fast_proto.KisnTreeVerifyPlan),
        ("KisnTreeCommitPlan", fast_proto.KisnTreeCommitPlan),
        ("KisnDsparkTargetExportView", fast_proto.KisnDsparkTargetExportView),
    ]

    lines = [
        '#include "kimi_v7_v100_spine_tp8.h"',
        "#include <cstddef>",
        "#include <cstdio>",
        "int main() {",
        '    std::printf("{\\n");',
    ]
    for s_idx, (cname, cls) in enumerate(structs):
        lines.append(f'    std::printf("  \\"{cname}\\": {{\\"sizeof\\": %zu, \\"offsets\\": {{", sizeof({cname}));')
        fields = [f[0] for f in cls._fields_]
        for f_idx, fname in enumerate(fields):
            comma = "," if (f_idx + 1 < len(fields)) else ""
            lines.append(
                f'    std::printf("\\"{fname}\\": %zu{comma}", offsetof({cname}, {fname}));'
            )
        end_comma = "," if (s_idx + 1 < len(structs)) else ""
        lines.append(f'    std::printf("}}}}{end_comma}\\n");')
    lines.append('    std::printf("}\\n");')
    lines.append("    return 0;")
    lines.append("}")

    with tempfile.TemporaryDirectory(prefix="kimi_tp8_abi_check_") as td:
        td_p = Path(td)
        # macOS CPU には CUDA ヘッダがないため、`kimi_v7_dspark_export.h` 用の最小 __half スタブを配置
        (td_p / "cuda_fp16.h").write_text(
            "#pragma once\n#include <cstdint>\nstruct __half { uint16_t raw; };\nusing half = __half;\n",
            encoding="utf-8",
        )
        src = td_p / "abi_layout_probe.cpp"
        exe = td_p / "abi_layout_probe"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = _resolve_clangxx_cmd() + [
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{td_p}",
            f"-I{kScriptDir}",
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        assert comp.returncode == 0, f"clang++ probe compile failed:\n{comp.stdout}\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        c_layout = json.loads(run.stdout)

    total_fields = 0
    for cname, cls in structs:
        c_sz = int(c_layout[cname]["sizeof"])
        py_sz = ctypes.sizeof(cls)
        assert py_sz == c_sz, f"sizeof({cname}) mismatch: ctypes={py_sz} vs C++={c_sz}"
        for fname, _ in cls._fields_:
            c_off = int(c_layout[cname]["offsets"][fname])
            py_off = int(getattr(cls, fname).offset)
            assert py_off == c_off, f"offsetof({cname}.{fname}) mismatch: ctypes={py_off} vs C++={c_off}"
            total_fields += 1

    print(
        f"[TEST 1] PASS (All {len(structs)} C ABI structs / {total_fields} fields match clang++ sizeof & offsetof bit-for-bit)",
        flush=True,
    )


class _FakeFn:
    """`argtypes` / `restype` 属性を許容するテスト用 C ABI 関数ラッパ。"""

    def __init__(self, impl: Any) -> None:
        self._impl = impl
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self._impl(*args)


class _MockTp8Lib:
    """`libkimi_v7_v100_spine_tp8.so` の全 23 C ABI 関数を CPU 上で厳密検証・記録するモック。"""

    def __init__(self) -> None:
        self.created_gpus: list[int] = []
        self.destroyed: bool = False
        self.weights: list[dict[str, Any]] = []
        self.kda_layers: dict[int, dict[str, Any]] = {}
        self.dsa_layers: dict[int, dict[str, Any]] = {}
        self.dense_layers: dict[int, dict[str, Any]] = {}
        self.moe_layers: dict[int, dict[str, Any]] = {}
        self.output_norms: dict[str, np.ndarray] = {}
        self.events: list[tuple[str, Any]] = []
        self.post_step_y_lat_received: dict[int, np.ndarray] = {}
        self.pre_step_ptr_log: list[tuple[int, int, int, int]] = []
        self.cur_n_tok: int = 0
        self.cur_ctx_len: int = 0
        self.anchor_token_id: int = -1
        self.kv_generation_id: int = 1

        self.kimi_tp8_create = _FakeFn(self._create)
        self.kimi_tp8_destroy = _FakeFn(self._destroy)
        self.kimi_tp8_get_n_gpus = _FakeFn(lambda _h: len(self.created_gpus))
        self.kimi_tp8_get_vram_stats = _FakeFn(self._get_vram_stats)
        self.kimi_tp8_sync_all = _FakeFn(lambda _h: 0)
        self.kimi_tp8_register_weight = _FakeFn(self._register_weight)
        self.kimi_tp8_register_kda_layer = _FakeFn(self._register_kda_layer)
        self.kimi_tp8_register_dsa_layer = _FakeFn(self._register_dsa_layer)
        self.kimi_tp8_register_dense_mlp_layer = _FakeFn(self._register_dense_mlp_layer)
        self.kimi_tp8_register_moe_spine_layer = _FakeFn(self._register_moe_spine_layer)
        self.kimi_tp8_register_output_head_norms = _FakeFn(self._register_output_head_norms)
        self.kimi_tp8_begin_step = _FakeFn(self._begin_step)
        self.kimi_tp8_record_aux_hidden_slot = _FakeFn(self._record_aux_hidden_slot)
        self.kimi_tp8_kda_layer_step = _FakeFn(self._kda_layer_step)
        self.kimi_tp8_kda_layer_tree_step = _FakeFn(self._kda_layer_tree_step)
        self.kimi_tp8_dsa_layer_step = _FakeFn(self._dsa_layer_step)
        self.kimi_tp8_dsa_layer_tree_step = _FakeFn(self._dsa_layer_tree_step)
        self.kimi_tp8_dense_mlp_step = _FakeFn(self._dense_mlp_step)
        self.kimi_tp8_moe_pre_step = _FakeFn(self._moe_pre_step)
        self.kimi_tp8_moe_post_step = _FakeFn(self._moe_post_step)
        self.kimi_tp8_finalize_hidden = _FakeFn(self._finalize_hidden)
        self.kimi_tp8_reset_cache = _FakeFn(self._reset_cache)
        self.kimi_tp8_rollback = _FakeFn(self._rollback)
        self.kimi_tp8_commit_tree_path = _FakeFn(self._commit_tree_path)
        self.kimi_tp8_get_dspark_export_view = _FakeFn(self._get_dspark_export_view)
        self.kimi_tp8_copy_aux_hidden_host = _FakeFn(self._copy_aux_hidden_host)
        self.kimi_tp8_read_h_host = _FakeFn(self._read_h_host)

    @staticmethod
    def _unwrap_struct(arg: Any) -> Any:
        return arg._obj if hasattr(arg, "_obj") else arg

    @staticmethod
    def _ptr_to_f32_copy(ptr: Any, count: int) -> np.ndarray:
        addr = ctypes.cast(ptr, ctypes.c_void_p).value
        assert addr and addr != 0
        arr = (ctypes.c_float * count).from_address(addr)
        return np.ctypeslib.as_array(arr).copy()

    def _create(self, gpu_arr: Any, n_gpus: Any, _max_ctx: Any, _min_free: Any) -> int:
        n = int(n_gpus.value if hasattr(n_gpus, "value") else n_gpus)
        self.created_gpus = [int(gpu_arr[i]) for i in range(n)]
        return 0x12345678

    def _destroy(self, _h: Any) -> None:
        self.destroyed = True

    def _get_vram_stats(self, _h: Any, out_ptr: Any) -> int:
        st = self._unwrap_struct(out_ptr)
        n = len(self.created_gpus)
        st.n_gpus = n
        st.p2p_pairs_enabled = n * (n - 1)
        for i, gid in enumerate(self.created_gpus):
            st.gpu_indices[i] = gid
            st.weight_bytes[i] = int(8.1 * (1024**3))
            st.free_bytes[i] = int(7.2 * (1024**3))
            st.total_bytes[i] = int(16.0 * (1024**3))
        return 0

    def _register_weight(self, _h: Any, desc_ptr: Any) -> int:
        d = self._unwrap_struct(desc_ptr)
        assert d.w_host is not None and int(d.w_host) != 0
        if int(d.kind) in (tp8_bridge.kTp8WeightKindMxfp8, tp8_bridge.kTp8WeightKindNvfp4B16FromMxfp8):
            assert d.s_host is not None and int(d.s_host) != 0
        wid = len(self.weights)
        self.weights.append({
            "wid": wid,
            "kind": int(d.kind),
            "shard_mode": int(d.shard_mode),
            "full_out_dim": int(d.full_out_dim),
            "full_in_dim": int(d.full_in_dim),
        })
        return wid

    def _register_kda_layer(self, _h: Any, desc_ptr: Any) -> int:
        d = self._unwrap_struct(desc_ptr)
        il = int(d.layer_idx)
        self.kda_layers[il] = {
            "fa_wid": int(d.fa_wid),
            "q_wid": int(d.q_wid),
            "o_wid": int(d.o_wid),
            "gate_lower_bound": float(d.gate_lower_bound),
            "res_norm": self._ptr_to_f32_copy(d.res_norm_w, tp8_bridge.kTp8HiddenDim),
            "res_proj": self._ptr_to_f32_copy(d.res_proj_w, tp8_bridge.kTp8HiddenDim),
            "q_conv": self._ptr_to_f32_copy(d.q_conv_w, tp8_bridge.kTp8KdaInnerDim * tp8_bridge.kTp8KdaConvKernel),
            "a_log": self._ptr_to_f32_copy(d.a_log, tp8_bridge.kTp8NumHeads),
        }
        return 0

    def _register_dsa_layer(self, _h: Any, desc_ptr: Any) -> int:
        d = self._unwrap_struct(desc_ptr)
        il = int(d.layer_idx)
        en = int(d.enable_indexer)
        if en:
            _ = self._ptr_to_f32_copy(d.ik_norm_w, tp8_bridge.kTp8IdxHeadDim)
            _ = self._ptr_to_f32_copy(d.ik_norm_b, tp8_bridge.kTp8IdxHeadDim)
        self.dsa_layers[il] = {
            "kvb_wid": int(d.kvb_wid),
            "enable_indexer": en,
            "wqb_wid": int(d.wqb_wid),
            "qa_norm": self._ptr_to_f32_copy(d.qa_norm_w, tp8_bridge.kTp8MlaQLoraRank),
            "kva_norm": self._ptr_to_f32_copy(d.kva_norm_w, tp8_bridge.kTp8MlaKvLoraRank),
        }
        return 0

    def _register_dense_mlp_layer(self, _h: Any, desc_ptr: Any) -> int:
        d = self._unwrap_struct(desc_ptr)
        self.dense_layers[int(d.layer_idx)] = {
            "gate_wid": int(d.gate_wid),
            "up_wid": int(d.up_wid),
            "down_wid": int(d.down_wid),
        }
        return 0

    def _register_moe_spine_layer(self, _h: Any, desc_ptr: Any) -> int:
        d = self._unwrap_struct(desc_ptr)
        self.moe_layers[int(d.layer_idx)] = {
            "gate_wid": int(d.gate_wid),
            "routed_down_wid": int(d.routed_down_wid),
            "routed_up_wid": int(d.routed_up_wid),
            "routed_norm": self._ptr_to_f32_copy(d.routed_norm_w, infer_proto.kLatentDim),
        }
        return 0

    def _register_output_head_norms(self, _h: Any, rn: Any, rp: Any, fn: Any) -> int:
        self.output_norms["res_norm"] = self._ptr_to_f32_copy(rn, tp8_bridge.kTp8HiddenDim)
        self.output_norms["res_proj"] = self._ptr_to_f32_copy(rp, tp8_bridge.kTp8HiddenDim)
        self.output_norms["final_norm"] = self._ptr_to_f32_copy(fn, tp8_bridge.kTp8HiddenDim)
        return 0

    def _begin_step(self, _h: Any, _h_embed: Any, n_tok: int, anchor_tok: int) -> int:
        self.cur_n_tok = int(n_tok)
        self.anchor_token_id = int(anchor_tok)
        self.events.append(("begin_step", (self.cur_n_tok, self.anchor_token_id)))
        return 0

    def _record_aux_hidden_slot(self, _h: Any, slot: int) -> int:
        self.events.append(("record_aux", int(slot)))
        return 0

    def _kda_layer_step(self, _h: Any, il: int, save_snap: int) -> int:
        self.events.append(("kda_step", (int(il), int(save_snap))))
        self.kv_generation_id += 1
        return 0

    def _kda_layer_tree_step(self, _h: Any, il: int, plan_ptr: Any) -> int:
        plan = self._unwrap_struct(plan_ptr)
        self.events.append(("kda_tree", (int(il), int(plan.n_nodes))))
        self.kv_generation_id += 1
        return 0

    def _dsa_layer_step(self, _h: Any, il: int, is_exp: int, anchor_tok: int) -> int:
        self.events.append(("dsa_step", (int(il), int(is_exp), int(anchor_tok))))
        if int(is_exp):
            self.cur_ctx_len += self.cur_n_tok
        self.kv_generation_id += 1
        return 0

    def _dsa_layer_tree_step(self, _h: Any, il: int, plan_ptr: Any, is_exp: int) -> int:
        plan = self._unwrap_struct(plan_ptr)
        self.events.append(("dsa_tree", (int(il), int(plan.n_nodes), int(is_exp))))
        if int(is_exp):
            self.cur_ctx_len += int(plan.n_nodes)
        self.kv_generation_id += 1
        return 0

    def _dense_mlp_step(self, _h: Any, il: int) -> int:
        self.events.append(("dense_mlp", int(il)))
        return 0

    def _moe_pre_step(self, _h: Any, il: int, out_r_ptr: Any, out_x_ptr: Any, launch_shared: int) -> int:
        r_addr = int(ctypes.cast(out_r_ptr, ctypes.c_void_p).value or 0)
        x_addr = int(ctypes.cast(out_x_ptr, ctypes.c_void_p).value or 0)
        self.pre_step_ptr_log.append((int(il), r_addr, x_addr, int(launch_shared)))
        r_arr = np.ctypeslib.as_array((ctypes.c_float * (self.cur_n_tok * infer_proto.kNumExpertsTotal)).from_address(r_addr))
        x_arr = np.ctypeslib.as_array((ctypes.c_float * (self.cur_n_tok * infer_proto.kLatentDim)).from_address(x_addr))
        r_arr[:] = np.linspace(-0.5, 0.5, r_arr.size, dtype=np.float32)
        x_arr[:] = np.float32(0.125)
        self.events.append(("moe_pre", (int(il), int(launch_shared))))
        return 0

    def _moe_post_step(self, _h: Any, il: int, y_lat_ptr: Any, add_shared: int) -> int:
        y_copy = self._ptr_to_f32_copy(y_lat_ptr, self.cur_n_tok * infer_proto.kLatentDim).reshape(
            self.cur_n_tok, infer_proto.kLatentDim
        )
        self.post_step_y_lat_received[int(il)] = y_copy
        self.events.append(("moe_post", (int(il), int(add_shared))))
        return 0

    def _finalize_hidden(self, _h: Any, out_ptr: Any, last_only: int) -> int:
        rows = 1 if int(last_only) else self.cur_n_tok
        addr = int(ctypes.cast(out_ptr, ctypes.c_void_p).value or 0)
        out_arr = np.ctypeslib.as_array((ctypes.c_float * (rows * tp8_bridge.kTp8HiddenDim)).from_address(addr))
        out_arr[:] = np.float32(0.25)
        self.events.append(("finalize_hidden", (rows, int(last_only))))
        return 0

    def _reset_cache(self, _h: Any) -> int:
        self.cur_ctx_len = 0
        self.kv_generation_id += 1
        self.events.append(("reset_cache", None))
        return 0

    def _rollback(self, _h: Any, target_ctx: int, new_anchor: int) -> int:
        self.cur_ctx_len = int(target_ctx)
        self.anchor_token_id = int(new_anchor)
        self.kv_generation_id += 1
        self.events.append(("rollback", (int(target_ctx), int(new_anchor))))
        return 0

    def _commit_tree_path(self, _h: Any, cplan_ptr: Any, new_anchor: int) -> int:
        cp = self._unwrap_struct(cplan_ptr)
        winners = [int(cp.winner_nodes[i]) for i in range(int(cp.n_winner_nodes))]
        self.anchor_token_id = int(new_anchor)
        self.kv_generation_id += 1
        self.events.append(("commit_tree", (winners, int(new_anchor))))
        return 0

    def _get_dspark_export_view(self, _h: Any, out_ptr: Any) -> int:
        v = self._unwrap_struct(out_ptr)
        v.aux_hidden_states = 0xAA00
        v.n_step_tokens = self.cur_n_tok
        v.l92_kv_cmpr = 0xBB00
        v.l92_k_pe = 0xCC00
        v.ctx_len = self.cur_ctx_len
        v.l92_top_page_ids = 0xDD00
        v.n_selected_pages = 2
        v.page_size_tokens = 16
        v.anchor_pos = max(0, self.cur_ctx_len - 1)
        v.anchor_token_id = self.anchor_token_id
        v.kv_generation_id = self.kv_generation_id
        return 0

    def _copy_aux_hidden_host(self, _h: Any, tok_idx: int, out_ptr: Any) -> int:
        addr = int(ctypes.cast(out_ptr, ctypes.c_void_p).value or 0)
        arr = np.ctypeslib.as_array((ctypes.c_float * (5 * tp8_bridge.kTp8HiddenDim)).from_address(addr))
        arr[:] = np.float32(tok_idx + 1.5)
        self.events.append(("copy_aux", int(tok_idx)))
        return 0

    def _read_h_host(self, _h: Any, rank: int, out_ptr: Any) -> int:
        addr = int(ctypes.cast(out_ptr, ctypes.c_void_p).value or 0)
        arr = np.ctypeslib.as_array((ctypes.c_float * (self.cur_n_tok * tp8_bridge.kTp8HiddenDim)).from_address(addr))
        arr[:] = np.float32(0.5 + rank)
        return 0


def _build_synthetic_layer_safetensors(layer_idx: int, path: Path) -> None:
    """実 Kimi-K3.1-Pro 形状・dtype (MXFP8 + 3D BF16 kv_b_proj + F32 gate + 1D/3D conv/res_proj) の層ファイルを生成。"""
    p_l = f"language_model.model.layers.{layer_idx}"
    p_a = f"{p_l}.self_attn"
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def add_f32(key: str, shape: list[int], val: float = 1.0) -> None:
        arr = np.full(shape, val, dtype=np.float32)
        tensors[key] = ("F32", shape, arr.tobytes())

    def add_mxfp8(prefix: str, out_d: int, in_d: int) -> None:
        w = np.full((out_d, in_d), 0x38, dtype=np.uint8)
        s = np.full((out_d, in_d // 32), 127, dtype=np.uint8)
        tensors[f"{prefix}.weight"] = ("F8_E4M3", [out_d, in_d], w.tobytes())
        tensors[f"{prefix}.weight_scale"] = ("U8", [out_d, in_d // 32], s.tobytes())

    def add_bf16(key: str, shape: list[int]) -> None:
        arr = np.full(shape, 0.01, dtype=np.float32)
        tensors[key] = ("BF16", shape, _f32_to_bf16_bytes(arr))

    # 実 Kimi-K3.1 と同じく res_proj は 2D `[1, 7168]` 形状を模擬して平坦化耐性を検査
    add_f32(f"{p_l}.self_attention_res_norm.weight", [7168], 1.0)
    add_f32(f"{p_l}.self_attention_res_proj.weight", [1, 7168], 0.1)
    add_f32(f"{p_l}.input_layernorm.weight", [7168], 1.0)
    add_f32(f"{p_l}.mlp_res_norm.weight", [7168], 1.0)
    add_f32(f"{p_l}.mlp_res_proj.weight", [1, 7168], 0.1)
    add_f32(f"{p_l}.post_attention_layernorm.weight", [7168], 1.0)

    if layer_idx in infer_proto.kDsaLayers0Indexed:
        add_bf16(f"{p_a}.q_a_proj.weight", [1536, 7168])
        add_mxfp8(f"{p_a}.q_b_proj", 18432, 1536)
        add_bf16(f"{p_a}.kv_a_proj_with_mqa.weight", [576, 7168])
        # 3D BF16 [96, 256, 512] 形状の平坦化 [24576, 512] を厳密検証!
        add_bf16(f"{p_a}.kv_b_proj.weight", [96, 256, 512])
        add_mxfp8(f"{p_a}.g_proj", 12288, 7168)
        add_mxfp8(f"{p_a}.o_proj", 7168, 12288)
        add_bf16(f"{p_a}.indexer.wq_b.weight", [4096, 1536])
        add_bf16(f"{p_a}.indexer.wk.weight", [128, 7168])
        add_f32(f"{p_a}.indexer.weights_proj.weight", [32, 7168], 0.02)
        add_f32(f"{p_a}.q_a_layernorm.weight", [1536], 1.0)
        add_f32(f"{p_a}.kv_a_layernorm.weight", [512], 1.0)
        add_f32(f"{p_a}.indexer.k_norm.weight", [128], 1.0)
        add_f32(f"{p_a}.indexer.k_norm.bias", [128], 0.0)
    else:
        add_bf16(f"{p_a}.f_a_proj.weight", [128, 7168])
        add_mxfp8(f"{p_a}.q_proj", 12288, 7168)
        add_mxfp8(f"{p_a}.k_proj", 12288, 7168)
        add_mxfp8(f"{p_a}.v_proj", 12288, 7168)
        add_bf16(f"{p_a}.f_b_proj.weight", [12288, 128])
        add_bf16(f"{p_a}.b_proj.weight", [96, 7168])
        add_mxfp8(f"{p_a}.g_proj", 12288, 7168)
        add_mxfp8(f"{p_a}.o_proj", 7168, 12288)
        # 実 Kimi-K3.1 の 3D conv1d `[12288, 1, 4]` と 4D `A_log [1, 96, 1, 1]` を模擬!
        add_f32(f"{p_a}.q_conv1d.weight", [12288, 1, 4], 0.25)
        add_f32(f"{p_a}.k_conv1d.weight", [12288, 1, 4], 0.25)
        add_f32(f"{p_a}.v_conv1d.weight", [12288, 1, 4], 0.25)
        add_f32(f"{p_a}.o_norm.weight", [128], 1.0)
        add_f32(f"{p_a}.dt_bias", [12288], -0.5)
        add_f32(f"{p_a}.A_log", [1, 96, 1, 1], -1.0)

    if layer_idx == 0:
        # L0 Dense MLP (テスト高速化のため軽量 inter=1024, 1024/8=128 % 32 == 0)
        add_mxfp8(f"{p_l}.mlp.gate_proj", 1024, 7168)
        add_mxfp8(f"{p_l}.mlp.up_proj", 1024, 7168)
        add_mxfp8(f"{p_l}.mlp.down_proj", 7168, 1024)
    else:
        p_m = f"{p_l}.block_sparse_moe"
        add_f32(f"{p_m}.gate.weight", [896, 7168], 0.01)
        add_f32(f"{p_m}.gate.e_score_correction_bias", [896], 0.005)
        add_mxfp8(f"{p_m}.routed_expert_down_proj", 3584, 7168)
        add_mxfp8(f"{p_m}.routed_expert_up_proj", 7168, 3584)
        add_f32(f"{p_m}.routed_expert_norm.weight", [3584], 1.0)
        # shared_experts (テスト軽量 inter=512, 512/8=64 % 32 == 0)
        add_mxfp8(f"{p_m}.shared_experts.gate_proj", 512, 7168)
        add_mxfp8(f"{p_m}.shared_experts.up_proj", 512, 7168)
        add_mxfp8(f"{p_m}.shared_experts.down_proj", 7168, 512)

    _write_safetensors(path, tensors)


def test_93_layer_key_mapping_sharding_and_mmap_close() -> None:
    """Test 2: 全 93 層キー写像・シャーディング整合・実 safetensors ロード＆mmap 解放 (`BufferError` ゼロ)。"""
    all_layers = list(range(tp8_bridge.kTp8NumLayersTotal))
    idx_set = tp8_bridge.resolve_tp8_indexer_layers(all_layers)
    assert idx_set == {83, 87, 91, 92}, f"Unexpected 93L indexer DSA set: {idx_set}"

    n_kda = 0
    n_dsa = 0
    total_weights = 0
    for il in all_layers:
        en_idx = il in idx_set
        specs = tp8_bridge.build_tp8_layer_weight_specs(il, enable_indexer=en_idx)
        roles = [r for r, _, _ in specs]
        total_weights += len(specs)
        if il in infer_proto.kDsaLayers0Indexed:
            n_dsa += 1
            assert {"qa", "qb", "kva", "kvb", "g", "o"}.issubset(set(roles))
            assert ({"wqb", "wk", "wp"}.issubset(set(roles))) == en_idx
            kvb_mode = dict((r, m) for r, _, m in specs)["kvb"]
            assert kvb_mode == tp8_bridge.kTp8ShardKvbHeads
        else:
            n_kda += 1
            assert {"fa", "q", "k", "v", "fb", "b", "g", "o"}.issubset(set(roles))
        if il == 0:
            assert {"mlp_gate", "mlp_up", "mlp_down"}.issubset(set(roles))
        else:
            assert {"moe_gate", "routed_down", "routed_up", "shared_gate", "shared_up", "shared_down"}.issubset(set(roles))

    assert n_kda == 69 and n_dsa == 24
    # GPU 検証 (1, 2, 4, 8 受理 / 10・0・重複拒否)
    for valid_g in ([0], [0, 1], [0, 1, 2, 3], [0, 1, 2, 3, 5, 6, 7, 8], [0, 1, 2, 3, 4, 5, 6, 7]):
        assert tp8_bridge.validate_tp8_gpu_indices(valid_g) == valid_g
    for bad_g in ([], [0, 1, 2], list(range(10)), [0, 1, 2, 2]):
        try:
            tp8_bridge.validate_tp8_gpu_indices(bad_g)
            raise AssertionError(f"Expected ValueError for {bad_g}")
        except ValueError:
            pass

    # 実一時 safetensors (L0 KDA+Dense, L1 KDA+MoE, L3 DSA非Indexer+MoE, L92 DSA Indexer+MoE + global_spine)
    with tempfile.TemporaryDirectory(prefix="kimi_tp8_st_") as td:
        td_p = Path(td)
        global_p = td_p / "global_spine.safetensors"
        _write_safetensors(
            global_p,
            {
                "language_model.model.embed_tokens.weight": (
                    "BF16",
                    [64, 7168],
                    _f32_to_bf16_bytes(np.full((64, 7168), 0.05, dtype=np.float32)),
                ),
                "language_model.model.output_attn_res_norm.weight": ("F32", [7168], np.ones(7168, dtype=np.float32).tobytes()),
                "language_model.model.output_attn_res_proj.weight": ("F32", [1, 7168], np.full((1, 7168), 0.1, dtype=np.float32).tobytes()),
                "language_model.model.norm.weight": ("F32", [7168], np.ones(7168, dtype=np.float32).tobytes()),
            },
        )
        for il in (0, 1, 3, 92):
            _build_synthetic_layer_safetensors(il, td_p / f"layer_{il:02d}_spine.safetensors")

        mock_lib = _MockTp8Lib()
        small_cache: dict[str, np.ndarray] = {}
        with infer_proto.SafetensorsShardReader(global_p) as g_reader:
            with tp8_bridge.Tp8SpineBridge(
                gpu_indices=[0, 1, 2, 3, 5, 6, 7, 8],
                max_ctx_len=1024,
                min_free_mib=384,
                _lib_override=mock_lib,
            ) as bridge:
                summary = bridge.load_all_spine_layers(td_p, g_reader, small_cache, layers=[0, 1, 3, 92])
                assert summary["mode"] == "tp8"
                assert summary["n_gpus"] == 8
                assert summary["p2p_pairs_enabled"] == 56
                assert summary["pinned_layers"] == 4
                assert summary["open_layer_readers"] == 0
                assert summary["fused_kda_layers"] == 2
                assert summary["fused_dsa_layers"] == 2
                assert summary["fused_moe_spine_layers"] == 3
                # 3D BF16 kv_b_proj [96, 256, 512] が [24576, 512] へ正しく平坦登録されたことを確認
                kvb_wid_92 = mock_lib.dsa_layers[92]["kvb_wid"]
                kvb_rec = mock_lib.weights[kvb_wid_92]
                assert kvb_rec["kind"] == tp8_bridge.kTp8WeightKindBf16
                assert kvb_rec["shard_mode"] == tp8_bridge.kTp8ShardKvbHeads
                assert kvb_rec["full_out_dim"] == 24576 and kvb_rec["full_in_dim"] == 512
                # L1/L3/L92 の e_score_correction_bias が small_cache に退避されていること
                for il in (1, 3, 92):
                    k_b = f"language_model.model.layers.{il}.block_sparse_moe.gate.e_score_correction_bias"
                    assert k_b in small_cache and small_cache[k_b].shape == (896,)
                assert "final_norm" in mock_lib.output_norms
        assert mock_lib.destroyed is True

    print(
        f"[TEST 2] PASS (93L key/shard map={total_weights} weights, 3D kv_b_proj flatten, real mmap reader.close() 0 leaks)",
        flush=True,
    )


def test_runner_tp8_roundtrip_tree_rollback_and_no_double_rmsnorm() -> None:
    """Test 3: `KimiV7FastRunner` TP8 往復 (通常・>32自動チャンク・Tree・Rollback・Commit・生y_lat無二重正規化)。"""
    with tempfile.TemporaryDirectory(prefix="kimi_tp8_run_") as td:
        td_p = Path(td)
        global_p = td_p / "global_spine.safetensors"
        _write_safetensors(
            global_p,
            {
                "language_model.model.embed_tokens.weight": (
                    "BF16",
                    [64, 7168],
                    _f32_to_bf16_bytes(np.full((64, 7168), 0.05, dtype=np.float32)),
                ),
            },
        )
        mock_lib = _MockTp8Lib()
        bridge = tp8_bridge.Tp8SpineBridge(
            gpu_indices=[0, 1, 2, 3, 5, 6, 7, 8],
            max_ctx_len=1024,
            min_free_mib=384,
            _lib_override=mock_lib,
        )

        # モック DSpark/LM ブリッジとモック MoE プール
        lm_calls: list[tuple[str, tuple[int, ...]]] = []
        raw_y_lat_sent: dict[int, np.ndarray] = {}
        moe_decay_calls: list[int] = []

        class _MockDsparkFast:
            def linear_f32(self, x: np.ndarray, _reader: Any, prefix: str) -> np.ndarray:
                lm_calls.append((prefix, tuple(x.shape)))
                return np.full((x.shape[0], 64), 0.75, dtype=np.float32)

            def close(self) -> None:
                pass

        class _MockMoePool:
            def forward_layer(
                self, _sq2: Path, _fine: Path, x_lat: np.ndarray, exp_ids: np.ndarray, _w: np.ndarray, m: int
            ) -> tuple[np.ndarray, dict[str, Any]]:
                # 意図的に非正規化スケール (mean_sq != 1.0) の独特な値を返し、二重 RMSNorm を即検出する!
                y = np.linspace(3.0, 11.0, x_lat.shape[0] * infer_proto.kLatentDim, dtype=np.float32).reshape(
                    x_lat.shape[0], infer_proto.kLatentDim
                )
                il_guess = int(str(_sq2.name).split("_")[1])
                raw_y_lat_sent[il_guess] = y.copy()
                return y, {"sq2_pread_ms": 0.0, "fine_pread_ms": 0.0, "gpu4_compute_and_h2d_ms": 1.2, "moe_batch_calls": 1, "fine_unique_ratio": 0.5}

            def get_layer_hot_bitmap(self, _il: int) -> np.ndarray:
                mask = np.zeros(infer_proto.kNumExpertsTotal, dtype=bool)
                mask[:64] = True
                return mask

            def decay_lru_freq(self, shift: int) -> None:
                moe_decay_calls.append(int(shift))

            def close(self) -> None:
                pass

        # KimiV7FastRunner をモック部品で構成
        runner = object.__new__(fast_proto.KimiV7FastRunner)
        runner.store_root = td_p
        runner.spine_dir = td_p
        runner.moe_dir = td_p
        runner.m_active = 0
        runner.spine_tp8 = True
        runner.resident_spine = True
        runner.spine_gpu_indices = [0, 1, 2, 3, 5, 6, 7, 8]
        runner.dspark_gpu_idx = 9
        runner.tp8 = bridge
        runner.fast = bridge
        runner.dspark_fast = _MockDsparkFast()  # type: ignore[assignment]
        runner._owns_dspark_fast = True
        runner.spine_bridges = []
        runner.aux_spine_fast = None
        runner._spine_executor = None
        runner._moe_executor = None
        runner.moe = _MockMoePool()  # type: ignore[assignment]
        runner._global_reader = infer_proto.SafetensorsShardReader(global_p)
        runner._layer_readers = {}
        runner._small_f32_cache = {
            f"language_model.model.layers.{il}.block_sparse_moe.gate.e_score_correction_bias": np.zeros(
                infer_proto.kNumExpertsTotal, dtype=np.float32
            )
            for il in (1, 3)
        }
        runner._pinned_layers = {0, 1, 3}
        runner._prev_layer_exps = {}
        runner._forward_step_count = 0
        runner.nozo_active_experts = 8
        runner.nozo_cache_bias = 0.25
        runner.nozo_max_cold_experts_per_layer = 1
        runner.nozo_cold_anchor_only = True
        runner.nozo_cold_score_margin = 0.35
        runner.nozo_layer_m_schedule = {1: 0, 3: 0}
        runner.spec_prefetch = False
        runner.moe_evict_pagecache = False
        runner._tp8_r_logits_buf = np.empty((tp8_bridge.kTp8MaxStepTokens, infer_proto.kNumExpertsTotal), dtype=np.float32)
        runner._tp8_x_lat_buf = np.empty((tp8_bridge.kTp8MaxStepTokens, infer_proto.kLatentDim), dtype=np.float32)
        runner._tp8_h_normed_buf = np.empty((tp8_bridge.kTp8MaxStepTokens, tp8_bridge.kTp8HiddenDim), dtype=np.float32)

        try:
            test_layers = [0, 1, 3]
            # 3A) 通常ステップ (T=4) + 二重 RMSNorm ゼロ検査 + 再利用バッファアドレス検査
            out4 = runner.forward_step([1, 2, 3, 4], test_layers, save_snapshot=True, return_layer_outputs=True)
            assert out4["logits"].shape == (1, 64)
            assert out4["h_final"].shape == (1, 7168)
            assert set(out4["layer_outputs"].keys()) == {0, 1, 3}
            assert lm_calls[-1] == ("language_model.lm_head", (1, 7168))
            # 生 y_lat が 1 ビットも改変・再正規化されず moe_post_step へ渡っていること!
            for il in (1, 3):
                assert np.array_equal(mock_lib.post_step_y_lat_received[il], raw_y_lat_sent[il])
            # 再利用バッファの同一ベースアドレスを全 MoE 層で使い回していること
            exp_r_addr = int(runner._tp8_r_logits_buf.ctypes.data)
            exp_x_addr = int(runner._tp8_x_lat_buf.ctypes.data)
            assert all(r_a == exp_r_addr and x_a == exp_x_addr and sh == 1 for _, r_a, x_a, sh in mock_lib.pre_step_ptr_log)

            # 3B) 32 トークン超過 (T=40) の自動チャンク分割 (`32 + 8`)
            out40 = runner.forward_step(list(range(1, 41)), test_layers, compute_logits_all_tokens=True)
            assert out40["logits"].shape == (40, 64)
            assert out40["h_final"].shape == (40, 7168)

            # 3C) Adaptive Tree Verify + Commit + Aux Readback + Rollback + Reset Cache
            plan = fast_proto.build_tree_verify_plan([5, 6, 7, 8], [-1, 0, 0, 1])
            gen_before = int(runner.get_dspark_export_view()[0].kv_generation_id)
            out_tree = runner.forward_step([], test_layers, tree_plan=plan)
            assert out_tree["logits"].shape == (4, 64)
            assert ("kda_tree", (0, 4)) in mock_lib.events
            assert ("dsa_tree", (3, 4, 1)) in mock_lib.events

            runner.commit_tree_path([0, 1, 3], new_anchor_token_id=8)
            aux0 = runner.copy_aux_hidden_host(0)
            assert aux0.shape == (5, 7168) and float(aux0[0, 0]) == 1.5
            view_c, pages_c = runner.get_dspark_export_view()
            assert int(view_c.anchor_token_id) == 8 and int(view_c.kv_generation_id) > gen_before and pages_c == []

            gen_mid = int(view_c.kv_generation_id)
            runner.rollback(10, new_anchor_token_id=9)
            view_rb, _ = runner.get_dspark_export_view()
            assert int(view_rb.ctx_len) == 10 and int(view_rb.anchor_token_id) == 9 and int(view_rb.kv_generation_id) > gen_mid

            runner.reset_cache(decay_moe_shift=1)
            assert moe_decay_calls == [1]
            assert runner._forward_step_count == 0
        finally:
            runner.close()
        assert mock_lib.destroyed is True

    print(
        "[TEST 3] PASS (TP8 runner linear/40-tok-chunk/tree/commit/rollback/reset + raw y_lat no-double-norm + reusable buffers)",
        flush=True,
    )


def test_server_cli_health_and_py_compile() -> None:
    """Test 4: `kimi_nozo_server.py` CLI (`--spine-tp8`) + `/health` `spine.mode` + `py_compile`。"""
    # 4A) CLI 既定値 (Wave V3 後方互換維持: spine_tp8 == False) と TP8 オプトイン
    parser = nozo_srv.build_arg_parser()
    args_def = parser.parse_args([])
    assert args_def.spine_tp8 is False
    assert args_def.spine_tp8_lib == fast_proto.kDefaultSpineTp8LibPath

    args_tp8 = parser.parse_args([
        "--spine-tp8",
        "--spine-gpu-indices", "0,1,2,3,5,6,7,8",
        "--dspark-gpu-idx", "9",
        "--spine-tp8-lib", "/tmp/libkimi_v7_v100_spine_tp8.so",
    ])
    assert args_tp8.spine_tp8 is True
    assert args_tp8.spine_gpu_indices == "0,1,2,3,5,6,7,8"
    assert args_tp8.dspark_gpu_idx == 9
    assert args_tp8.spine_tp8_lib == Path("/tmp/libkimi_v7_v100_spine_tp8.so")

    # 4B) KimiNozoEngine.get_health_dict() の spine.mode 判定 ("tp8" / "resident" / "streaming")
    class _StubMoe:
        def get_lru_summary(self) -> dict[str, Any]:
            return {"enabled": True, "gpu_count": 10, "sq2_total_cap_experts": 11520, "fine_total_cap_neurons": 0, "sq2_hit_pct": 99.6, "fine_hit_pct": 0.0}

    class _StubRunner:
        def __init__(self, spine_tp8: bool, resident_spine: bool) -> None:
            self.spine_tp8 = spine_tp8
            self.resident_spine = resident_spine
            self.spine_gpu_indices = [0, 1, 2, 3, 5, 6, 7, 8] if spine_tp8 else list(range(10))
            self.resident_spine_summary = {
                "pinned_layers": 93,
                "fused_kda_layers": 69,
                "fused_dsa_layers": 24,
                "local_dsa_kv_layers": 24,
                "fused_moe_spine_layers": 92,
                "p2p_pairs_enabled": 56 if spine_tp8 else 0,
            }
            self.moe = _StubMoe()
            self.nozo_active_experts = 8
            self.nozo_cache_bias = 0.25
            self.nozo_max_cold_experts_per_layer = 1
            self.nozo_cold_anchor_only = True
            self.nozo_cold_score_margin = 0.35

    eng = object.__new__(nozo_srv.KimiNozoEngine)
    eng.ready = True
    eng.model_id = nozo_srv.kDefaultModelId
    eng.avatar_bytes = None
    eng.max_ctx_len = 4096
    eng.started_at = 1765584000.0
    eng.startup_seconds = 18.2
    eng.crossword_margin = 1.8
    eng.crossword_min_prob_ratio = 0.12
    eng.adaptive_tree = True
    eng.tree_budget = 16
    eng.default_repetition_penalty = 1.05
    eng.total_requests = 0
    eng.last_tok_per_s = 0.0
    eng.last_elapsed_seconds = 0.0
    eng.last_completion_tokens = 0
    eng.last_lru_sq2_hit_pct = 0.0

    eng.runner = _StubRunner(spine_tp8=True, resident_spine=True)  # type: ignore[assignment]
    h_tp8 = eng.get_health_dict()
    assert h_tp8["spine"]["mode"] == "tp8"
    assert h_tp8["spine"]["resident"] is True
    assert h_tp8["spine"]["gpu_count"] == 8
    assert h_tp8["spine"]["p2p_pairs_enabled"] == 56

    eng.runner = _StubRunner(spine_tp8=False, resident_spine=True)  # type: ignore[assignment]
    assert eng.get_health_dict()["spine"]["mode"] == "resident"

    eng.runner = _StubRunner(spine_tp8=False, resident_spine=False)  # type: ignore[assignment]
    assert eng.get_health_dict()["spine"]["mode"] == "streaming"

    # 4C) 全対象 Python ファイルの構文バイトコンパイル確認
    for fname in (
        "kimi_v7_spine_tp8_bridge.py",
        "kimi_v7_fast_proto.py",
        "kimi_nozo_server.py",
        "test_kimi_v7_spine_tp8_bridge_cpu.py",
    ):
        py_compile.compile(str(kScriptDir / fname), doraise=True)

    print("[TEST 4] PASS (Server --spine-tp8 CLI + /health spine.mode='tp8' + py_compile all 4 files)", flush=True)


def test_wave_v7a_quant_profiles_and_protection_contract() -> None:
    """Test 5: Wave V7-A TP8 量子化プロファイル (`none/option_a/balanced/maxspeed`) と保護契約を厳密検証。"""
    assert tp8_bridge.kTp8WeightKindInt8G128FromBf16 == 4
    assert tp8_bridge.kTp8WeightKindNvfp4B16FromMxfp8 == 5

    # 不正プロファイル拒否
    try:
        tp8_bridge.validate_tp8_spine_quant_profile("invalid_profile")
        raise AssertionError("Expected ValueError for invalid_profile")
    except ValueError:
        pass

    # 保護契約ユニットテスト (kv_b_proj / ルータ gate / indexer / o_proj / routed_up)
    for prof in ("none", "option_a", "balanced", "maxspeed"):
        # kv_b_proj は全プロファイルで常に BF16 保護
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role="kvb",
            weight_prefix="language_model.model.layers.3.self_attn.kv_b_proj",
            src_dtype="BF16",
            shard_mode=tp8_bridge.kTp8ShardKvbHeads,
            full_in_dim=512,
            n_gpus=8,
            profile=prof,
        ) == tp8_bridge.kTp8WeightKindBf16
        # ルータ gate は maxspeed を含む全プロファイルで絶対に量子化しない (F32/BF16/MXFP8 原形式保護!)
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role="moe_gate",
            weight_prefix="language_model.model.layers.1.block_sparse_moe.gate",
            src_dtype="F8_E4M3",
            shard_mode=tp8_bridge.kTp8ShardRow,
            full_in_dim=7168,
            n_gpus=8,
            profile=prof,
        ) == tp8_bridge.kTp8WeightKindMxfp8
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role="moe_gate",
            weight_prefix="language_model.model.layers.1.block_sparse_moe.gate",
            src_dtype="BF16",
            shard_mode=tp8_bridge.kTp8ShardRow,
            full_in_dim=7168,
            n_gpus=8,
            profile=prof,
        ) == tp8_bridge.kTp8WeightKindBf16

    # balanced では o_proj と routed_up は MXFP8 保護、maxspeed では NVFP4-b16 化!
    for role, suffix, full_in in (
        ("o", "self_attn.o_proj", 12288),
        ("routed_up", "block_sparse_moe.routed_expert_up_proj", 3584),
    ):
        pfx = f"language_model.model.layers.1.{suffix}"
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role=role, weight_prefix=pfx, src_dtype="F8_E4M3",
            shard_mode=tp8_bridge.kTp8ShardCol, full_in_dim=full_in, n_gpus=8, profile="balanced",
        ) == tp8_bridge.kTp8WeightKindMxfp8
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role=role, weight_prefix=pfx, src_dtype="F8_E4M3",
            shard_mode=tp8_bridge.kTp8ShardCol, full_in_dim=full_in, n_gpus=8, profile="maxspeed",
        ) == tp8_bridge.kTp8WeightKindNvfp4B16FromMxfp8

    # balanced は pipeline_3gpu と同じく L0/L92 境界層 + DSA q_a/kv_a/o_proj も原形式保護!
    for boundary_il in (0, 92):
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role="q", weight_prefix=f"language_model.model.layers.{boundary_il}.self_attn.q_proj",
            src_dtype="F8_E4M3", shard_mode=tp8_bridge.kTp8ShardRow, full_in_dim=7168, n_gpus=4, profile="balanced",
        ) == tp8_bridge.kTp8WeightKindMxfp8
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role="fa", weight_prefix=f"language_model.model.layers.{boundary_il}.self_attn.f_a_proj",
            src_dtype="BF16", shard_mode=tp8_bridge.kTp8ShardReplicated, full_in_dim=7168, n_gpus=4, profile="balanced",
        ) == tp8_bridge.kTp8WeightKindBf16
    for role, suffix in (("qa", "self_attn.q_a_proj"), ("kva", "self_attn.kv_a_proj_with_mqa"), ("o", "self_attn.o_proj")):
        assert tp8_bridge.resolve_tp8_weight_target_kind(
            role=role, weight_prefix=f"language_model.model.layers.3.{suffix}",
            src_dtype="BF16", shard_mode=tp8_bridge.kTp8ShardReplicated, full_in_dim=7168, n_gpus=4, profile="balanced",
        ) == tp8_bridge.kTp8WeightKindBf16

    # 非アライメント BF16 (sh_in=64 < 128) は安全に原 BF16 へフォールバック
    assert tp8_bridge.resolve_tp8_weight_target_kind(
        role="fa", weight_prefix="language_model.model.layers.1.self_attn.f_a_proj",
        src_dtype="BF16", shard_mode=tp8_bridge.kTp8ShardReplicated,
        full_in_dim=64, n_gpus=8, profile="maxspeed",
    ) == tp8_bridge.kTp8WeightKindBf16

    # 実一時 safetensors (L0, L1, L3, L92) で全 4 プロファイルの実際の登録種別カウントを完全検証!
    with tempfile.TemporaryDirectory(prefix="kimi_tp8_qprof_") as td:
        td_p = Path(td)
        global_p = td_p / "global_spine.safetensors"
        _write_safetensors(
            global_p,
            {
                "language_model.model.output_attn_res_norm.weight": ("F32", [7168], np.ones(7168, dtype=np.float32).tobytes()),
                "language_model.model.output_attn_res_proj.weight": ("F32", [1, 7168], np.full((1, 7168), 0.1, dtype=np.float32).tobytes()),
                "language_model.model.norm.weight": ("F32", [7168], np.ones(7168, dtype=np.float32).tobytes()),
            },
        )
        for il in (0, 1, 3, 92):
            _build_synthetic_layer_safetensors(il, td_p / f"layer_{il:02d}_spine.safetensors")

        results: dict[str, dict[str, Any]] = {}
        with infer_proto.SafetensorsShardReader(global_p) as g_reader:
            for prof in ("none", "option_a", "balanced", "maxspeed"):
                mlib = _MockTp8Lib()
                scache: dict[str, np.ndarray] = {}
                with tp8_bridge.Tp8SpineBridge(
                    gpu_indices=[0, 1, 2, 3, 5, 6, 7, 8],
                    max_ctx_len=1024,
                    min_free_mib=384,
                    spine_quant_profile=prof,
                    _lib_override=mlib,
                ) as br:
                    summ = br.load_all_spine_layers(td_p, g_reader, scache, layers=[0, 1, 3, 92])
                    results[prof] = summ
                    # kv_b_proj は全プロファイルで必ず原 BF16!
                    for dsa_il in (3, 92):
                        kvb_rec = mlib.weights[mlib.dsa_layers[dsa_il]["kvb_wid"]]
                        assert kvb_rec["kind"] == tp8_bridge.kTp8WeightKindBf16
                    # ルータ gate は全プロファイルで原 F32!
                    for moe_il in (1, 3, 92):
                        gate_rec = mlib.weights[mlib.moe_layers[moe_il]["gate_wid"]]
                        assert gate_rec["kind"] == tp8_bridge.kTp8WeightKindF32

        # 4層 (L0 KDA+Dense, L1 KDA+MoE, L3 DSA+Idx+MoE, L92 DSA+Idx+MoE) の厳密マトリクス数検証:
        #   元: MXFP8=34 (L0:5+3=8, L1:5+5=10, L3:3+5=8, L92:3+5=8),
        #       BF16=16 (L0:3, L1:3, L3:3+2idx=5, L92:3+2idx=5; うち kv_b=2, indexer_bf16=4),
        #       F32=5   (moe_gate x3 + indexer.wp x2)
        assert results["none"]["nvfp4_matrices"] == 0 and results["none"]["int8_matrices"] == 0
        assert results["none"]["mxfp8_matrices"] == 34 and results["none"]["bf16_matrices"] == 16

        # option_a: 非 kv_b_proj の全 BF16 (16 - 2 = 14) が INT8、MXFP8 は 0 NVFP4
        assert results["option_a"]["nvfp4_matrices"] == 0 and results["option_a"]["mxfp8_matrices"] == 34
        assert results["option_a"]["int8_matrices"] == 14 and results["option_a"]["bf16_matrices"] == 2

        # balanced: pipeline_3gpu と完全一致の保護契約 (L0/L92 境界層 + kv_b + indexer + q_a/kv_a + o_proj + routed_up):
        #   - BF16 (16本): L0(3) + L92(5) + L3(5) = 13 本が BF16 保護、L1 の非保護 BF16 (3本) のみ INT8!
        #   - MXFP8 (34本): L0(8) + L92(8) + L1(o+routed_up=2) + L3(o+routed_up=2) = 20 本が MXFP8 保護、14 本が NVFP4!
        assert results["balanced"]["int8_matrices"] == 3 and results["balanced"]["bf16_matrices"] == 13
        assert results["balanced"]["nvfp4_matrices"] == 14 and results["balanced"]["mxfp8_matrices"] == 20

        # maxspeed: 非 kv_b & 非 indexer BF16 (10本) が INT8、全 34 本の MXFP8 が NVFP4! (ルータ gate は保護)
        assert results["maxspeed"]["int8_matrices"] == 10 and results["maxspeed"]["bf16_matrices"] == 6
        assert results["maxspeed"]["nvfp4_matrices"] == 34 and results["maxspeed"]["mxfp8_matrices"] == 0

    print(
        "[TEST 5] PASS (Wave V7-A profiles none/option_a/balanced/maxspeed: kv_b_proj + router gate + indexer protection exact)",
        flush=True,
    )


def main() -> int:
    test_c_struct_sizeof_and_offsets_vs_clang()
    test_93_layer_key_mapping_sharding_and_mmap_close()
    test_runner_tp8_roundtrip_tree_rollback_and_no_double_rmsnorm()
    test_server_cli_health_and_py_compile()
    test_wave_v7a_quant_profiles_and_protection_contract()
    print("\n=== ALL 5 TP8 BRIDGE GATE-1 CPU TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
