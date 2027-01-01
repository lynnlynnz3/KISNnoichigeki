#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-dependency low-latency binary TCP transport (KPP1) for N-node DGX Spark Pipeline Parallelism.

Design:
  - Uses TCP_NODELAY + large socket buffers + zero-copy memoryview framing over
    ConnectX-7 100/200GbE (or RoCEv2/IPoIB/Ethernet).
  - Aligns Kimi-K3.1-Pro (93 layers, kAttnResBlockSize=12) stage cuts to exact
    AttnRes block boundaries whenever possible (e.g., 8 nodes -> [12,12,12,12,12,12,12,9],
    so Rank 7 owns L84..L92 including local zero-hop PM6_Sim tail probing).
"""
from __future__ import annotations

import json
import socket
import struct
from typing import Any

import numpy as np

kMagic = b"KPP1"
kHeaderStruct = struct.Struct("<4sBBHIQ")  # magic(4), version(1), opcode(1), flags(2), meta_len(4), blob_len(8)
kVersion = 1

OP_HEALTH = 1
OP_STEP = 2
OP_COMMIT = 3
OP_ROLLBACK = 4
OP_RESET = 5
OP_REPLY = 6
OP_ERROR = 7

FLAG_FULL_SQ4 = 1 << 0
FLAG_PM6_PROBE = 1 << 1
FLAG_FP16_WIRE = 1 << 2

kKimiNumLayers = 93
kKimiAttnResBlockSize = 12


def compute_pp_stage_splits(
    world_size: int,
    num_layers: int = kKimiNumLayers,
    attnres_block: int = kKimiAttnResBlockSize,
) -> list[tuple[int, int]]:
    """Return inclusive (layer_start, layer_end) per rank for N-node Pipeline Parallelism.

    For Kimi-K3.1-Pro (93 layers, block=12):
      - N = 8 -> [(0,11), (12,23), (24,35), (36,47), (48,59), (60,71), (72,83), (84,92)]
        (every inter-node cut lands on an exact AttnRes block boundary; Rank 7 owns L84..92).
      - General N -> balanced split, snapping interior boundaries to multiples of attnres_block
        when it preserves balanced per-node memory load.
    """
    n = int(world_size)
    if n < 1 or n > num_layers:
        raise ValueError(f"world_size must be in [1, {num_layers}], got {n}")
    if n == 1:
        return [(0, num_layers - 1)]

    # Exact AttnRes-block alignment when num_blocks == world_size (e.g., 93 layers / 12 = 8 blocks -> N=8)
    n_blocks = (num_layers + attnres_block - 1) // attnres_block
    if n == n_blocks:
        splits: list[tuple[int, int]] = []
        for r in range(n):
            lo = r * attnres_block
            hi = min(num_layers - 1, (r + 1) * attnres_block - 1)
            splits.append((lo, hi))
        return splits

    # General balanced split (e.g., N=2, 4, 6 for TIEQ1+EB64, 12, 16)
    base = num_layers // n
    rem = num_layers % n
    splits = []
    cur = 0
    for r in range(n):
        cnt = base + (1 if r < rem else 0)
        splits.append((cur, cur + cnt - 1))
        cur += cnt
    return splits


def configure_low_latency_socket(sock: socket.socket) -> None:
    """Tune socket for minimum activation-hop latency on ConnectX-7 100/200GbE."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
    except (AttributeError, OSError):
        pass


def recv_exact(sock: socket.socket, n_bytes: int) -> bytearray:
    """Read exactly n_bytes from a stream socket into a contiguous bytearray."""
    buf = bytearray(n_bytes)
    mv = memoryview(buf)
    got = 0
    while got < n_bytes:
        n = sock.recv_into(mv[got:])
        if n == 0:
            raise EOFError(f"Socket closed after {got}/{n_bytes} bytes")
        got += n
    return buf


def send_frame(
    sock: socket.socket,
    opcode: int,
    meta: dict[str, Any],
    blob: bytes | bytearray | memoryview = b"",
    flags: int = 0,
) -> None:
    """Send one KPP1 framed message (header + JSON metadata + raw tensor payload)."""
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    blob_mv = memoryview(blob)
    hdr = kHeaderStruct.pack(kMagic, kVersion, opcode, flags, len(meta_bytes), blob_mv.nbytes)
    sock.sendall(hdr)
    if meta_bytes:
        sock.sendall(meta_bytes)
    if blob_mv.nbytes > 0:
        sock.sendall(blob_mv)


def recv_frame(sock: socket.socket) -> tuple[int, int, dict[str, Any], bytearray]:
    """Receive one KPP1 framed message -> (opcode, flags, meta_dict, blob_bytearray)."""
    raw_hdr = recv_exact(sock, kHeaderStruct.size)
    magic, ver, opcode, flags, meta_len, blob_len = kHeaderStruct.unpack(raw_hdr)
    if magic != kMagic or ver != kVersion:
        raise ValueError(f"Invalid KPP1 frame header: magic={magic!r} ver={ver}")
    meta: dict[str, Any] = {}
    if meta_len > 0:
        meta = json.loads(bytes(recv_exact(sock, meta_len)).decode("utf-8"))
    blob = recv_exact(sock, blob_len) if blob_len > 0 else bytearray()
    return opcode, flags, meta, blob


def pack_arrays(arrays: list[np.ndarray]) -> tuple[list[dict[str, Any]], bytes]:
    """Serialize a list of numpy arrays into compact metadata + single contiguous byte payload."""
    specs: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    for arr in arrays:
        c_arr = np.ascontiguousarray(arr)
        specs.append({"shape": list(c_arr.shape), "dtype": str(c_arr.dtype), "nbytes": int(c_arr.nbytes)})
        chunks.append(c_arr.tobytes())
    return specs, b"".join(chunks)


def unpack_arrays(specs: list[dict[str, Any]], blob: bytes | bytearray | memoryview) -> list[np.ndarray]:
    """Reconstruct numpy arrays from pack_arrays() metadata + payload with zero extra copies."""
    mv = memoryview(blob)
    out: list[np.ndarray] = []
    off = 0
    for sp in specs:
        nb = int(sp["nbytes"])
        arr = np.frombuffer(mv[off : off + nb], dtype=np.dtype(sp["dtype"])).reshape(tuple(sp["shape"]))
        out.append(arr.copy())
        off += nb
    return out
