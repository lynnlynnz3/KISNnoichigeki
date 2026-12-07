"""R843（GB10）：品質と速度の両立を狙った混合精度 GGUF（Q8_0 + Q4_K）を作成する。
R840 の一律 Q4_0 と異なり、サイズ実測と過去検証に基づき以下を分離する：
  - 高ビット維持（Q8_0 のまま）：
      * attn_kv.weight（全層計 112 MB：MLA KV 圧縮ボトルネック）
      * attn_q_a.weight（全層計 278 MB：MLA Q 圧縮ボトルネック）
      * 入口・出口層（blk.0, 1, 38, 39）の全テンソル
      * ffn_gate_inp (BF16), hc_* (F32), output.weight (Q6_K), norm (F32), token_embd (Q8_0)
  - Q4_K 化（4.50 bit/elem、Q4_0 と同一サイズながらスーパーブロック scale/min で高精度）：
      * 中間層（blk.2 .. blk.37）の大きい 6 行列
        (attn_q_b, attn_output_a, attn_output_b, ffn_up_shexp, ffn_gate_shexp, ffn_down_shexp)

責務：
  - 元の gguf ディレクトリは変更せず、新しいディレクトリへ出力する（無変更分割は symlink）。
  - expert テンソルは元と同じく sparse hole のまま維持する。
  - libggml-base.so の ggml_quantize_chunk(GGML_TYPE_Q4_K) を使用して正確な Q4_K ブロックを生成する。

使い方: python3 requant_mix_r843.py 元のgguf_dir 出力dir [libggml_base_so]
"""
import ctypes
import os
import re
import sys
from pathlib import Path

import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType
from gguf.quants import dequantize

TARGET = re.compile(r"blk\.(\d+)\.(attn_q_b|attn_output_a|attn_output_b|ffn_(up|gate|down)_shexp)\.weight$")
HOLE = re.compile(r"_exps\.weight$")
PROTECTED_LAYERS = {0, 1, 38, 39}   # 入口・出口 2 層ずつは Q8_0 維持
Q4_K_BLOCK_SIZE = 256
Q4_K_BLOCK_BYTES = 144
ELEMENT_SHAPE = np.float32
DEFAULT_LIBGGML = "${KISN_WORKDIR}/build-r822/bin/libggml-base.so"


def load_ggml_quantizer(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    if hasattr(lib, "ggml_quantize_init"):
        lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        lib.ggml_quantize_init.restype = None
        lib.ggml_quantize_init(int(GGMLQuantizationType.Q4_K))
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    return lib


def quantize_q4_k(lib, arr_f32: np.ndarray) -> np.ndarray:
    """2 次元 float32 配列 [nrows, ncols] を ggml_quantize_chunk で Q4_K バイト列へ変換する。"""
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    nrows, ncols = arr.shape
    assert ncols % Q4_K_BLOCK_SIZE == 0, f"ncols={ncols} not divisible by {Q4_K_BLOCK_SIZE}"
    out_bytes = nrows * (ncols // Q4_K_BLOCK_SIZE) * Q4_K_BLOCK_BYTES
    out = np.empty(out_bytes, dtype=np.uint8)
    written = lib.ggml_quantize_chunk(
        int(GGMLQuantizationType.Q4_K),
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.c_void_p),
        0,
        nrows,
        ncols,
        None,
    )
    assert written == out_bytes, f"written={written} != expected={out_bytes}"
    return out


def should_quantize(name: str) -> bool:
    m = TARGET.match(name)
    if not m:
        return False
    layer = int(m.group(1))
    return layer not in PROTECTED_LAYERS


def copy_kv(r: GGUFReader, w: GGUFWriter):
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == gguf.Keys.General.ARCHITECTURE:
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            sub = f.types[-1]
            if sub == gguf.GGUFValueType.STRING:
                val = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
            else:
                val = [f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(f.name, val, vt, sub_type=sub)
        elif vt == gguf.GGUFValueType.STRING:
            w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode("utf-8"), vt)
        else:
            w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], vt)


def ti_offset(w: GGUFWriter, name: str) -> int:
    off = 0
    for n, ti in w.tensors[0].items():
        if n == name:
            return off
        off += ti.nbytes + (-ti.nbytes) % w.data_alignment
    raise KeyError(name)


def rewrite(lib, src: Path, dst: Path):
    qtype = GGMLQuantizationType.Q4_K
    r = GGUFReader(src)
    arch = bytes(r.fields[gguf.Keys.General.ARCHITECTURE].parts[-1]).decode("utf-8")
    w = GGUFWriter(str(dst), arch)
    copy_kv(r, w)
    plan = []
    for t in r.tensors:
        shape = [int(x) for x in t.shape]
        if should_quantize(t.name) and t.tensor_type != qtype:
            f32 = dequantize(np.asarray(t.data), t.tensor_type).reshape(list(reversed(shape)))
            qdata = quantize_q4_k(lib, f32)
            plan.append((t.name, qdata, qtype, False))
            w.add_tensor_info(t.name, list(reversed(shape)), ELEMENT_SHAPE, qdata.nbytes, raw_dtype=qtype)
        else:
            plan.append((t.name, t, t.tensor_type, bool(HOLE.search(t.name))))
            w.add_tensor_info(t.name, list(reversed(shape)), ELEMENT_SHAPE, int(t.n_bytes), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    fout = w.fout[0]
    fout.flush()
    base = fout.tell()
    base += (-base) % w.data_alignment
    end = base
    for (name, data, _, hole), ti in zip(plan, w.tensors[0].values()):
        off = base + ti_offset(w, name)
        n = ti.nbytes
        end = max(end, off + n)
        if hole:
            continue
        buf = np.asarray(data.data if hasattr(data, "tensor_type") else data).tobytes()
        assert len(buf) == n, (name, len(buf), n)
        fout.seek(off)
        fout.write(buf)
    fout.truncate(end)
    fout.close()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    lib_path = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_LIBGGML
    lib = load_ggml_quantizer(lib_path)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.gguf")):
        dst = out / f.name
        if dst.exists() or dst.is_symlink():
            print("skip", f.name, flush=True)
            continue
        r = GGUFReader(f)
        if not any(should_quantize(t.name) for t in r.tensors):
            os.symlink(f.resolve(), dst)
            print("link", f.name, flush=True)
            continue
        del r
        tmp = dst.with_suffix(".partial")
        rewrite(lib, f, tmp)
        tmp.rename(dst)
        print("wrote", f.name, os.path.getsize(dst), "bytes (apparent)", flush=True)


if __name__ == "__main__":
    main()
