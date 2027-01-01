#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rank-0 Coordinator Client for N-Node DGX Spark Pipeline-Parallel (PP) Kimi-K3.1-Pro Cluster."""
from __future__ import annotations

import socket
import time
from typing import Any

import numpy as np

from kimi_pp_transport import (
    OP_COMMIT,
    OP_ERROR,
    OP_HEALTH,
    OP_RESET,
    OP_ROLLBACK,
    OP_STEP,
    configure_low_latency_socket,
    pack_arrays,
    recv_frame,
    send_frame,
    unpack_arrays,
)


class KimiPpClusterClient:
    """Drives an N-node DGX Spark PP chain via Rank-0 entry socket over ConnectX-7 TCP."""

    def __init__(self, entry_peer: str, timeout_s: float = 30.0) -> None:
        self.entry_peer = entry_peer
        host, port_s = entry_peer.rsplit(":", 1)
        last_err: Exception | None = None
        for _ in range(100):
            try:
                sock = socket.create_connection((host, int(port_s)), timeout=timeout_s)
                configure_low_latency_socket(sock)
                self._sock = sock
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.05)
        raise RuntimeError(f"Failed connecting to PP entry peer {entry_peer}: {last_err}")

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> "KimiPpClusterClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _rpc(self, opcode: int, meta: dict[str, Any], blob: bytes = b"", flags: int = 0) -> tuple[dict[str, Any], bytearray]:
        send_frame(self._sock, opcode, meta, blob, flags=flags)
        r_op, _rf, r_meta, r_blob = recv_frame(self._sock)
        if r_op == OP_ERROR:
            raise RuntimeError(f"PP cluster error: {r_meta}")
        return r_meta, r_blob

    def health(self) -> dict[str, Any]:
        meta, _ = self._rpc(OP_HEALTH, {})
        return meta

    def forward_step(self, h_in: np.ndarray, pos_start: int = 0, flags: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one forward step across all N DGX Spark stages (prefill M>1, decode M=1, or tree)."""
        m, d = h_in.shape
        empty_blocks = np.zeros((0, m, d), dtype=h_in.dtype)
        empty_part = np.zeros((m, d), dtype=h_in.dtype)
        specs, payload = pack_arrays([h_in, empty_blocks, empty_part])
        t0 = time.perf_counter()
        r_meta, r_blob = self._rpc(OP_STEP, {"arrays": specs, "pos_start": int(pos_start)}, payload, flags=flags)
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        out_arrs = unpack_arrays(r_meta["arrays"], r_blob)
        r_meta["total_rtt_ms"] = round(rtt_ms, 3)
        return out_arrs[0], r_meta

    def commit(self, winner_nodes: list[int]) -> int:
        meta, _ = self._rpc(OP_COMMIT, {"winner_nodes": [int(w) for w in winner_nodes]})
        return int(meta.get("kv_len", 0))

    def rollback(self, target_ctx_len: int) -> int:
        meta, _ = self._rpc(OP_ROLLBACK, {"target_ctx_len": int(target_ctx_len)})
        return int(meta.get("kv_len", 0))

    def reset(self) -> None:
        self._rpc(OP_RESET, {})
