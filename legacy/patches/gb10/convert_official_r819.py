"""KISNnoichigeki (R819): Convert official DeepSeek-V4.1-Flash-1017 safetensors into 44-shard GGUF.

R819：公式の DeepSeek-V4.1-Flash-1017（abliterated でない版）を GGUF にする。
以前の変換計画（model-plan.json：1,046 tensor の名前・形・型・元の safetensors の名前と scale）を型紙にし、
中身を公式の safetensors から入れる。tensor の位置は計画の offset ではなく、公式の shard の header から名前で引く。
  - expert（計画では IQ3_XXS）：MXFP4（ggml の型 39）。元の FP4 の値と E8M0 の scale をそのまま並べ替えるだけで、劣化なし
    （公式は 1 バイトに 2k・2k+1 番目、ggml は 32 値の塊の中で j・j+16 番目）。
    --expert-holes のときは中身を書かず、ファイルの穴にする（ユニットパックから読む実行系用）。
  - それ以外：計画と同じ型（Q8_0・F32・BF16・Q2_K・Q6_K）。量子化は quant_core.py（ggml の関数）。
出力は計画と同じ 44 個の split。
使い方:
  R819_PLAN=/path/to/model-plan.json R819_PORTS=/path/to/ports R819_GGUF_PY=/path/to/llama.cpp/gguf-py \\
    python3 convert_official_r819.py OFFICIAL_DIR OUT_DIR [--expert-holes] [--only N]
"""
import argparse
import importlib.util
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# Override via environment variables for your local llama.cpp / conversion workspace
PLAN = Path(os.environ.get("R819_PLAN", "./model-plan.json"))
PORTS = Path(os.environ.get("R819_PORTS", "./ports/deepseek41"))
GGUF_PY = Path(os.environ.get("R819_GGUF_PY", "./llama.cpp/gguf-py"))
MODEL_NAME = "DeepSeek-V4.1-Flash-1017-MXFP4-experts-r819"
REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
IQ3_XXS = 18
MXFP4 = 39
MXFP4_BLOCK = 32
MXFP4_BLOCK_BYTES = 17
EXPERT_ROWS_PER_CHUNK = 256
CPU_WORKERS = 8
SAFETENSORS_HEADER_LEN = 8

sys.path.insert(0, str(GGUF_PY))
import gguf  # noqa: E402


def load_core():
    spec = importlib.util.spec_from_file_location("quant_core_r819", PORTS / "quant_core.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(SAFETENSORS_HEADER_LEN))[0]
        header = json.loads(f.read(n))
    return header, SAFETENSORS_HEADER_LEN + n


def locate(part, official, headers):
    """Replace the planned offsets with those of the same tensor (and scale) in the official shard."""
    shard = part["shard"]
    if shard not in headers:
        headers[shard] = read_header(official / shard)
    header, data_start = headers[shard]
    entry = header[part["name"]]
    if entry["dtype"] != part["dtype"] or list(entry["shape"]) != list(part["shape"]):
        raise SystemExit(f"{part['name']}: official {entry['dtype']} {entry['shape']} != plan {part['dtype']} {part['shape']}")
    out = dict(part, data_offsets=entry["data_offsets"], data_start=data_start)
    if "scale" in part:
        sh = part["scale"]["shard"]
        if sh not in headers:
            headers[sh] = read_header(official / sh)
        sheader, sstart = headers[sh]
        sentry = sheader[part["scale_name"]]
        out["scale"] = dict(part["scale"], data_offsets=sentry["data_offsets"], data_start=sstart)
    return out


def mxfp4_rows(part, fd, first, count):
    """Official FP4 rows (I8 [rows, cols/2], E8M0 scale [rows, cols/32]) -> ggml block_mxfp4 bytes (e, qs[16]) per 32 values."""
    rows_bytes = part["shape"][1]
    cols = rows_bytes * 2
    raw = np.frombuffer(os.pread(fd, count * rows_bytes, part["data_start"] + part["data_offsets"][0] + first * rows_bytes),
                        np.uint8).reshape(count, cols // MXFP4_BLOCK, MXFP4_BLOCK // 2)
    sc = part["scale"]
    nblk = cols // MXFP4_BLOCK
    scale = np.frombuffer(os.pread(fd, count * nblk, sc["data_start"] + sc["data_offsets"][0] + first * nblk),
                          np.uint8).reshape(count, nblk, 1)
    codes = np.empty((count, nblk, MXFP4_BLOCK), np.uint8)
    codes[:, :, 0::2] = raw & 15
    codes[:, :, 1::2] = raw >> 4
    half = MXFP4_BLOCK // 2
    qs = codes[:, :, :half] | (codes[:, :, half:] << 4)
    return np.concatenate([scale, qs], axis=2).tobytes()


def write_expert_tensor(tensor, official, headers, stream, holes):
    if holes:
        stream.seek(tensor["bytes"], os.SEEK_CUR)
        return
    for part in tensor["parts"]:
        p = locate(part, official, headers)
        fd = os.open(official / p["shard"], os.O_RDONLY)
        try:
            rows = p["shape"][0]
            for first in range(0, rows, EXPERT_ROWS_PER_CHUNK):
                stream.write(mxfp4_rows(p, fd, first, min(EXPERT_ROWS_PER_CHUNK, rows - first)))
        finally:
            os.close(fd)


def write_other_tensor(tensor, official, headers, stream, pool, quantizer, core):
    futures = []
    fds = {}
    try:
        for part in tensor["parts"]:
            p = locate(part, official, headers)
            if p["shard"] not in fds:
                fds[p["shard"]] = os.open(official / p["shard"], os.O_RDONLY)
            for first, count in core.row_ranges(p["logical_shape"]):
                futures.append(pool.submit(quantizer.convert, p, fds[p["shard"]], first, count, tensor["qtype"]))
        written = 0
        for f in futures:
            data, _ = f.result()
            stream.write(data)
            written += len(data)
        if written != tensor["bytes"]:
            raise SystemExit(f"{tensor['name']}: wrote {written} != {tensor['bytes']}")
    finally:
        for fd in fds.values():
            os.close(fd)


def metadata_value(value):
    import base64
    if isinstance(value, dict):
        return base64.b64decode(value["bytes_base64"], validate=True)
    if isinstance(value, list):
        return [metadata_value(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("official", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--expert-holes", action="store_true")
    ap.add_argument("--only", type=int, help="write only this split (1-based), for a test")
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text())
    core = load_core()
    quantizer = core.Quantizer()
    args.out.mkdir(parents=True, exist_ok=True)
    shards = plan["output_source_shards"]
    count = len(shards)
    tensors_all = []
    for t in plan["tensors"]:
        t = dict(t)
        if t["type"] == IQ3_XXS:
            rows = 1
            for d in t["shape"][:-1]:
                rows *= d
            t["type"], t["qtype"] = MXFP4, "MXFP4"
            t["bytes"] = rows * t["shape"][-1] // MXFP4_BLOCK * MXFP4_BLOCK_BYTES
        tensors_all.append(t)
    headers = {}
    with ThreadPoolExecutor(CPU_WORKERS) as pool:
        for index, shard in enumerate(shards):
            if args.only and index + 1 != args.only:
                continue
            tensors = [t for t in tensors_all if t["source_shard"] == shard]
            path = args.out / f"{MODEL_NAME}-{index + 1:05d}-of-{count:05d}.gguf"
            if path.exists():
                print(f"skip {path.name} (exists)", flush=True)
                continue
            partial = path.with_name(path.name + ".partial")
            t0 = time.monotonic()
            writer = gguf.GGUFWriter(path=None, arch="deepseek41")
            writer.kv_data[0].clear()
            for name, item in plan["metadata"].items():
                value = metadata_value(item["value"])
                if name == "general.name":
                    value = MODEL_NAME
                subtype = gguf.GGUFValueType(item["sub_type"]) if item["sub_type"] is not None else None
                writer.add_key_value(name, value, gguf.GGUFValueType(item["type"]), subtype)
            writer.add_uint16("split.no", index)
            writer.add_uint16("split.count", count)
            writer.add_int32("split.tensors.count", len(tensors_all))
            writer.add_string("q397.source.repo", REPO)
            writer.add_string("q397.source.revision", REVISION)
            writer.add_string("q397.experts", "holes" if args.expert_holes else "MXFP4")
            for t in tensors:
                writer.add_tensor_info(t["name"], t["shape"], np.dtype(np.float32), t["bytes"], raw_dtype=gguf.GGMLQuantizationType(t["type"]))
            writer.write_header_to_file(partial)
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            stream = writer.fout[0]
            stream.write(b"\0" * (-stream.tell() % writer.data_alignment))
            for t in tensors:
                if t["type"] == MXFP4:
                    write_expert_tensor(t, args.official, headers, stream, args.expert_holes)
                else:
                    write_other_tensor(t, args.official, headers, stream, pool, quantizer, core)
                pad = -t["bytes"] % writer.data_alignment
                stream.write(b"\0" * pad) if pad else None
            stream.truncate()
            writer.flush()
            writer.close()
            partial.rename(path)
            print(f"wrote {path.name}: {len(tensors)} tensors, {path.stat().st_size / 1e9:.1f} GB apparent, "
                  f"{os.stat(path).st_blocks * 512 / 1e9:.1f} GB on disk, {time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
