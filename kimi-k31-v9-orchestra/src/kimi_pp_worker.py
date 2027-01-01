#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""N-Node DGX Spark Pipeline-Parallel (PP) Stage Worker for Kimi-K3.1-Pro (2.78T).

Each DGX Spark node runs one instance of kimi_pp_worker.py owning a contiguous
slice of layers [layer_start .. layer_end] (e.g., 12 layers per Spark on an
8-node 100% in-memory cluster, ~80-97 GiB UMA/node, Swap=0 B, 0 B fast-path SSD I/O).

Communication flow (ring/chain over ConnectX-7 100/200GbE):
  Rank 0 -> Rank 1 -> ... -> Rank N-1 -> returns final output back to Rank 0.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from kimi_pp_transport import (
    FLAG_FP16_WIRE,
    OP_COMMIT,
    OP_ERROR,
    OP_HEALTH,
    OP_REPLY,
    OP_RESET,
    OP_ROLLBACK,
    OP_STEP,
    compute_pp_stage_splits,
    configure_low_latency_socket,
    kKimiAttnResBlockSize,
    kKimiNumLayers,
    pack_arrays,
    recv_frame,
    send_frame,
    unpack_arrays,
)


def read_mem_stats_gib() -> tuple[float, int]:
    """Read Linux RSS/MemUsed GiB and SwapUsed bytes (/proc/meminfo)."""
    mem_total = mem_avail = swap_total = swap_free = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                k, v = parts[0], int(parts[1]) * 1024
                if k == "MemTotal:":
                    mem_total = v
                elif k == "MemAvailable:":
                    mem_avail = v
                elif k == "SwapTotal:":
                    swap_total = v
                elif k == "SwapFree:":
                    swap_free = v
    except OSError:
        return 0.0, 0
    used_gib = max(0.0, (mem_total - mem_avail) / (1024.0**3))
    swap_used = max(0, swap_total - swap_free)
    return round(used_gib, 2), int(swap_used)


class DeterministicMockStage:
    """Exact deterministic multi-layer residual + AttnRes + KV stage for Gate-1 verification.

    Implements the exact layer-loop, AttnRes 12-layer block boundary accumulation,
    and KV commit/rollback semantics so an N-rank TCP cluster can be verified to
    0.000000 max abs diff against a single-process 93-layer reference.
    """

    def __init__(self, layer_start: int, layer_end: int, hidden_dim: int = 256) -> None:
        self.layer_start = int(layer_start)
        self.layer_end = int(layer_end)
        self.hidden_dim = int(hidden_dim)
        self.kv_len = 0
        self.kv_history: list[np.ndarray] = []
        self._pending_kv: list[np.ndarray] = []
        # Precompute deterministic lightweight per-layer weights from layer_idx seed
        self._w_scale: dict[int, np.ndarray] = {}
        self._w_bias: dict[int, np.ndarray] = {}
        for il in range(self.layer_start, self.layer_end + 1):
            rng = np.random.default_rng(10007 + il * 97)
            self._w_scale[il] = (0.015 * rng.standard_normal(self.hidden_dim)).astype(np.float32)
            self._w_bias[il] = (0.002 * rng.standard_normal(self.hidden_dim)).astype(np.float32)

    def forward_stage(
        self,
        h: np.ndarray,
        attnres_blocks: np.ndarray,
        partial_block: np.ndarray,
        pos_start: int,
        flags: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cur_h = h.astype(np.float32, copy=True)
        blocks = list(attnres_blocks.astype(np.float32, copy=False)) if attnres_blocks.size > 0 else []
        part = partial_block.astype(np.float32, copy=True) if partial_block.size > 0 else np.zeros_like(cur_h)
        m = cur_h.shape[0]
        sq4_gain = 1.001 if (flags & 1) else 1.0

        self._pending_kv = []
        for il in range(self.layer_start, self.layer_end + 1):
            # AttnRes block boundary (exact il % 12 == 0)
            if il > 0 and (il % kKimiAttnResBlockSize == 0):
                blocks.append(part.copy())
                part = np.zeros_like(cur_h)
                # Lightweight deterministic AttnRes mix across completed blocks
                if blocks:
                    cur_h = cur_h + 0.01 * blocks[-1]

            # Deterministic KV-coupled residual update
            pos_vec = (np.arange(pos_start, pos_start + m, dtype=np.float32)[:, None] + 1.0) * 1e-4
            kv_ctx = float(self.kv_len) * 1e-5
            delta = np.tanh(cur_h * self._w_scale[il] + self._w_bias[il] + pos_vec + kv_ctx) * (0.05 * sq4_gain)
            cur_h = cur_h + delta
            part = part + delta

        self._pending_kv = [cur_h[i].copy() for i in range(m)]
        out_blocks = np.stack(blocks, axis=0) if blocks else np.zeros((0, m, self.hidden_dim), dtype=np.float32)
        return cur_h, out_blocks, part

    def commit(self, winner_nodes: list[int]) -> int:
        for w in winner_nodes:
            if 0 <= w < len(self._pending_kv):
                self.kv_history.append(self._pending_kv[w])
        self.kv_len = len(self.kv_history)
        self._pending_kv = []
        return self.kv_len

    def rollback(self, target_ctx_len: int) -> int:
        tgt = max(0, min(int(target_ctx_len), len(self.kv_history)))
        del self.kv_history[tgt:]
        self.kv_len = len(self.kv_history)
        self._pending_kv = []
        return self.kv_len

    def reset(self) -> int:
        self.kv_history.clear()
        self._pending_kv.clear()
        self.kv_len = 0
        return 0


class PpWorkerServer:
    """Persistent TCP worker servicing one Pipeline-Parallel stage on a DGX Spark node."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        layer_start: int,
        layer_end: int,
        listen_host: str,
        listen_port: int,
        next_peer: str | None,
        mock_stage: bool = False,
        mock_dim: int = 256,
        store_root: str = "",
        fp16_wire: bool = False,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.layer_start = int(layer_start)
        self.layer_end = int(layer_end)
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.next_peer = next_peer
        self.fp16_wire = bool(fp16_wire)
        self._next_sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._last_stage_ms = 0.0
        self._stop_ev = threading.Event()

        if mock_stage:
            self.stage: Any = DeterministicMockStage(layer_start, layer_end, hidden_dim=mock_dim)
            self.mode = "mock"
        else:
            # Real DGX Spark GB10 stage loader: binds only layers [layer_start..layer_end] into local UMA
            # via KimiV7FastRunner (full local resident MoE + Spine slice, Swap=0 B).
            if not store_root:
                raise ValueError("--store-root is required when --mock-stage is not set")
            self.stage = self._init_real_stage(store_root)
            self.mode = "gb10_live"

    def _init_real_stage(self, store_root: str) -> Any:
        # Lazy import so --mock-stage works on any host without CUDA
        src_dir = str(Path(__file__).resolve().parent)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from kimi_v7_fast_proto import KimiV7FastRunner  # type: ignore

        build_dir = Path(__file__).resolve().parent.parent / "build"
        runner = KimiV7FastRunner(
            store_root=Path(store_root),
            fast_lib=build_dir / "libkimi_v7_fast_engine.so",
            moe_lib=build_dir / "libkimi_v7_moe.so",
            spine_gpu_idx=0,
            moe_gpu_idx=0,
            resident_spine=True,
            layer_subset=list(range(self.layer_start, self.layer_end + 1)),
        )
        return runner

    def _get_next_sock(self) -> socket.socket:
        if self._next_sock is not None:
            return self._next_sock
        assert self.next_peer is not None
        host, port_s = self.next_peer.rsplit(":", 1)
        last_err: Exception | None = None
        for _ in range(100):
            try:
                s = socket.create_connection((host, int(port_s)), timeout=15.0)
                configure_low_latency_socket(s)
                self._next_sock = s
                return s
            except OSError as e:
                last_err = e
                time.sleep(0.1)
        raise RuntimeError(f"Rank {self.rank} failed connecting to next peer {self.next_peer}: {last_err}")

    def _forward_downstream(self, opcode: int, meta: dict[str, Any], blob: bytes = b"", flags: int = 0) -> tuple[dict[str, Any], bytearray]:
        s = self._get_next_sock()
        send_frame(s, opcode, meta, blob, flags=flags)
        r_op, _r_flags, r_meta, r_blob = recv_frame(s)
        if r_op == OP_ERROR:
            raise RuntimeError(f"Downstream error from peer {self.next_peer}: {r_meta}")
        return r_meta, r_blob

    def _handle_message(self, opcode: int, flags: int, meta: dict[str, Any], blob: bytearray) -> tuple[int, dict[str, Any], bytes]:
        if opcode == OP_HEALTH:
            mem_gib, swap_b = read_mem_stats_gib()
            info: dict[str, Any] = {
                "rank": self.rank,
                "world_size": self.world_size,
                "layers": [self.layer_start, self.layer_end],
                "mode": self.mode,
                "mem_used_gib": mem_gib,
                "swap_bytes": swap_b,
                "last_stage_ms": round(self._last_stage_ms, 3),
            }
            if self.next_peer is not None:
                d_meta, _ = self._forward_downstream(OP_HEALTH, {})
                chain = [info] + list(d_meta.get("chain", []))
            else:
                chain = [info]
            return OP_REPLY, {"ok": True, "chain": chain}, b""

        if opcode == OP_STEP:
            t0 = time.perf_counter()
            arrs = unpack_arrays(meta["arrays"], blob)
            h_in, blocks_in, part_in = arrs[0], arrs[1], arrs[2]
            pos_start = int(meta.get("pos_start", 0))
            h_out, blocks_out, part_out = self.stage.forward_stage(h_in, blocks_in, part_in, pos_start, flags)
            self._last_stage_ms = (time.perf_counter() - t0) * 1000.0

            wire_dtype = np.float16 if (self.fp16_wire or (flags & FLAG_FP16_WIRE)) else np.float32
            if self.next_peer is not None:
                specs, payload = pack_arrays([
                    h_out.astype(wire_dtype, copy=False),
                    blocks_out.astype(wire_dtype, copy=False),
                    part_out.astype(wire_dtype, copy=False),
                ])
                next_meta = dict(meta)
                next_meta["arrays"] = specs
                r_meta, r_blob = self._forward_downstream(OP_STEP, next_meta, payload, flags=flags)
                stage_ms_list = [round(self._last_stage_ms, 3)] + list(r_meta.get("stage_ms", []))
                r_meta["stage_ms"] = stage_ms_list
                return OP_REPLY, r_meta, bytes(r_blob)
            else:
                # Final rank returns final hidden/logits back up the pipeline
                specs, payload = pack_arrays([h_out.astype(wire_dtype, copy=False)])
                return OP_REPLY, {"arrays": specs, "stage_ms": [round(self._last_stage_ms, 3)]}, payload

        if opcode == OP_COMMIT:
            kv_len = self.stage.commit(list(meta.get("winner_nodes", [])))
            if self.next_peer is not None:
                self._forward_downstream(OP_COMMIT, meta)
            return OP_REPLY, {"ok": True, "kv_len": kv_len}, b""

        if opcode == OP_ROLLBACK:
            kv_len = self.stage.rollback(int(meta.get("target_ctx_len", 0)))
            if self.next_peer is not None:
                self._forward_downstream(OP_ROLLBACK, meta)
            return OP_REPLY, {"ok": True, "kv_len": kv_len}, b""

        if opcode == OP_RESET:
            self.stage.reset()
            if self.next_peer is not None:
                self._forward_downstream(OP_RESET, meta)
            return OP_REPLY, {"ok": True, "kv_len": 0}, b""

        return OP_ERROR, {"error": f"Unknown opcode {opcode}"}, b""

    def _serve_conn(self, conn: socket.socket) -> None:
        configure_low_latency_socket(conn)
        try:
            while not self._stop_ev.is_set():
                opcode, flags, meta, blob = recv_frame(conn)
                with self._lock:
                    r_op, r_meta, r_blob = self._handle_message(opcode, flags, meta, blob)
                send_frame(conn, r_op, r_meta, r_blob)
        except EOFError:
            pass
        except Exception as exc:
            try:
                send_frame(conn, OP_ERROR, {"error": str(exc)})
            except Exception:
                pass
        finally:
            conn.close()

    def serve_forever(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_host, self.listen_port))
        srv.listen(8)
        print(
            f"[KIMI-PP-WORKER] rank={self.rank}/{self.world_size} "
            f"layers=L{self.layer_start}..L{self.layer_end} ({self.layer_end - self.layer_start + 1}L) "
            f"listen={self.listen_host}:{self.listen_port} next={self.next_peer or 'FINAL'} mode={self.mode}",
            flush=True,
        )
        try:
            while not self._stop_ev.is_set():
                conn, _addr = srv.accept()
                t = threading.Thread(target=self._serve_conn, args=(conn,), daemon=True)
                t.start()
        finally:
            srv.close()
            if self._next_sock is not None:
                self._next_sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Kimi-K3.1-Pro N-Node DGX Spark PP Worker")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--layer-start", type=int, default=-1)
    ap.add_argument("--layer-end", type=int, default=-1)
    ap.add_argument("--listen-host", type=str, default="0.0.0.0")
    ap.add_argument("--listen-port", type=int, required=True)
    ap.add_argument("--next-peer", type=str, default="")
    ap.add_argument("--store-root", type=str, default="")
    ap.add_argument("--mock-stage", action="store_true")
    ap.add_argument("--mock-dim", type=int, default=256)
    ap.add_argument("--fp16-wire", action="store_true")
    args = ap.parse_args()

    splits = compute_pp_stage_splits(args.world_size, kKimiNumLayers, kKimiAttnResBlockSize)
    lo, hi = splits[args.rank]
    if args.layer_start >= 0:
        lo = args.layer_start
    if args.layer_end >= 0:
        hi = args.layer_end

    worker = PpWorkerServer(
        rank=args.rank,
        world_size=args.world_size,
        layer_start=lo,
        layer_end=hi,
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        next_peer=(args.next_peer.strip() or None),
        mock_stage=args.mock_stage,
        mock_dim=args.mock_dim,
        store_root=args.store_root,
        fp16_wire=args.fp16_wire,
    )
    worker.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
