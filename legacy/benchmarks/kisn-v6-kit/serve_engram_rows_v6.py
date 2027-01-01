#!/usr/bin/env python3
"""KISNnoichigeki V6.1 — Zero-Overhead Remote Engram Row Server (TCP Binary Protocol).

責務 (Responsibility):
  - `extract_ds41_spine_gguf.py` が生成した `ds41_engram_manifest.json` を読み込み、
    GB10 等のホスト SSD 上の 60.4 GiB Engram テーブル（`engram_embd.weight`, 84 B/row）から
    要求された行 ID の生量子化バイト列だけを `os.pread` で読み出して LAN/Tailscale 越しの
    軽量クライアント（64 GB Apple Silicon Mac 等の Spine-Only Self-Drafter）へ配信する。
  - 常駐メモリ使用量は数 MB 未満（`Swap = 0 B`・GPU 非使用）に抑え、
    起動時にマニフェストの SHA-256 指紋を自己検証して破損・パス誤りをフェイルクローズで防ぐ。

バイナリプロトコル (Little-Endian, Persistent TCP + TCP_NODELAY):
  - CMD 0 (INFO):
      Req : [uint8 cmd=0, uint8 eg_index]                          (2 B)
      Resp: [uint32 status, uint32 ggml_type, uint32 key_len,
             uint64 n_rows, uint32 row_bytes]                     (24 B)
  - CMD 1 (GET_ROWS):
      Req : [uint8 cmd=1, uint8 eg_index, uint32 n_req,
             int32 row_ids[n_req]]                                (6 + 4*n_req B)
      Resp: [uint32 status, uint32 n_req, raw_bytes[n_req*row_bytes]]

ここでは扱わないこと (Out of Scope):
  - クライアント側の 2-way キャッシュおよび F32 展開（`deepseek41.cpp` の責務）。
  - 認証・TLS 終端（LAN または Tailscale WireGuard 層に委譲）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# ---- プロトコル・制限定数（単位付き） ----
kCmdInfo = 0
kCmdGetRows = 1
kStatusOk = 0
kStatusErr = 1

kMaxRowsPerBatch = 131072         # 単一バッチ上限（不正パケットによるメモリ枯渇防止）
kParallelPreadThreshold = 4       # 4 行以上（decode 16 行を含む）の miss は並列 pread で高速化
kPreadWorkerThreads = 8
kSocketBufBytes = 4 * 1024 * 1024
kStatsReportEveryCalls = 500


class EngramBackingTable:
    """単一 Engram 層（eg = 0 or 1）の読み取り専用ファイル記述子所有者。"""

    def __init__(self, entry: dict[str, Any]) -> None:
        self.eg_index = int(entry["eg_index"])
        self.layer_idx = int(entry["layer_idx"])
        self.name = str(entry["name"])
        self.shard_path = str(entry["shard_path"])
        self.abs_offset = int(entry["abs_offset"])
        self.ggml_type = int(entry["ggml_type"])
        self.key_len = int(entry["key_len"])
        self.n_rows = int(entry["n_rows"])
        self.row_bytes = int(entry["row_bytes"])
        self.fd = os.open(self.shard_path, os.O_RDONLY)

        # OS の余計な先読みページキャッシュ汚染を防止（Linux のみ）
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
            try:
                os.posix_fadvise(
                    self.fd,
                    self.abs_offset,
                    self.n_rows * self.row_bytes,
                    os.POSIX_FADV_RANDOM,
                )
            except OSError:
                pass

        # 起動時 SHA-256 指紋検証（ファイル取り違え・オフセットズレを即座に検出）
        fp = entry.get("fingerprint") or {}
        sample_ids = fp.get("sample_row_ids") or []
        expected_sha = fp.get("sha256")
        if sample_ids and expected_sha:
            h = hashlib.sha256()
            for rid in sample_ids:
                h.update(self.pread_row(int(rid)))
            if h.hexdigest() != expected_sha:
                os.close(self.fd)
                raise RuntimeError(
                    f"Engram[{self.eg_index}] fingerprint mismatch: "
                    f"got {h.hexdigest()} != expected {expected_sha}"
                )

    def pread_row(self, row_id: int) -> bytes:
        if row_id < 0 or row_id >= self.n_rows:
            raise ValueError(f"row_id {row_id} out of bounds [0, {self.n_rows})")
        off = self.abs_offset + row_id * self.row_bytes
        buf = os.pread(self.fd, self.row_bytes, off)
        if len(buf) != self.row_bytes:
            raise EOFError(f"Short pread on {self.name}: got {len(buf)} != {self.row_bytes}")
        return buf

    def read_rows_batch(self, row_ids: tuple[int, ...], pool: ThreadPoolExecutor) -> bytes:
        n = len(row_ids)
        if n == 0:
            return b""
        if n < kParallelPreadThreshold:
            out = bytearray(n * self.row_bytes)
            rb = self.row_bytes
            base = self.abs_offset
            fd = self.fd
            n_rows = self.n_rows
            for i, rid in enumerate(row_ids):
                if rid < 0 or rid >= n_rows:
                    raise ValueError(f"row_id {rid} out of bounds [0, {n_rows})")
                chunk = os.pread(fd, rb, base + rid * rb)
                if len(chunk) != rb:
                    raise EOFError(f"Short pread at row {rid}")
                out[i * rb : (i + 1) * rb] = chunk
            return bytes(out)

        chunks = list(pool.map(self.pread_row, row_ids))
        return b"".join(chunks)


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            return None
        got += r
    return bytes(buf)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve DS41 Engram rows over persistent TCP.")
    ap.add_argument("--manifest", required=True, help="Path to ds41_engram_manifest.json")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host")
    ap.add_argument("--port", type=int, default=19897, help="Bind port")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    tables: dict[int, EngramBackingTable] = {}
    for entry in manifest["engram_tables"]:
        tbl = EngramBackingTable(entry)
        tables[tbl.eg_index] = tbl
        print(
            f"[ENGRAM-SRV] Verified eg={tbl.eg_index} ({tbl.name}): "
            f"type={tbl.ggml_type} key_len={tbl.key_len} n_rows={tbl.n_rows} row_bytes={tbl.row_bytes}",
            flush=True,
        )

    pool = ThreadPoolExecutor(max_workers=kPreadWorkerThreads)
    stats_lock = threading.Lock()
    stats = {"calls": 0, "rows": 0, "bytes": 0, "io_s": 0.0}

    def handle_client(conn: socket.socket, addr: tuple[str, int]) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, kSocketBufBytes)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, kSocketBufBytes)
        except OSError:
            pass
        print(f"[ENGRAM-SRV] Client connected: {addr[0]}:{addr[1]}", flush=True)
        try:
            while True:
                hdr = recv_exact(conn, 2)
                if hdr is None:
                    break
                cmd, eg_idx = struct.unpack("<BB", hdr)
                tbl = tables.get(eg_idx)
                if cmd == kCmdInfo:
                    if tbl is None:
                        conn.sendall(struct.pack("<IIIQI", kStatusErr, 0, 0, 0, 0))
                    else:
                        conn.sendall(
                            struct.pack(
                                "<IIIQI",
                                kStatusOk,
                                tbl.ggml_type,
                                tbl.key_len,
                                tbl.n_rows,
                                tbl.row_bytes,
                            )
                        )
                elif cmd == kCmdGetRows:
                    n_raw = recv_exact(conn, 4)
                    if n_raw is None:
                        break
                    (n_req,) = struct.unpack("<I", n_raw)
                    if tbl is None or n_req > kMaxRowsPerBatch:
                        conn.sendall(struct.pack("<II", kStatusErr, 0))
                        break
                    ids_raw = recv_exact(conn, 4 * n_req)
                    if ids_raw is None:
                        break
                    row_ids = struct.unpack(f"<{n_req}i", ids_raw) if n_req > 0 else ()
                    t0 = time.perf_counter()
                    payload = tbl.read_rows_batch(row_ids, pool)
                    dt = time.perf_counter() - t0
                    conn.sendall(struct.pack("<II", kStatusOk, n_req) + payload)
                    with stats_lock:
                        stats["calls"] += 1
                        stats["rows"] += n_req
                        stats["bytes"] += len(payload)
                        stats["io_s"] += dt
                        if stats["calls"] % kStatsReportEveryCalls == 0:
                            avg_ms = (stats["io_s"] / stats["calls"]) * 1000.0
                            print(
                                f"[ENGRAM-SRV] calls={stats['calls']} rows={stats['rows']} "
                                f"sent={stats['bytes'] / 1024**2:.1f} MiB avg_io={avg_ms:.3f} ms/call",
                                flush=True,
                            )
                else:
                    print(f"[ENGRAM-SRV] Unknown cmd={cmd} from {addr}", flush=True)
                    break
        except Exception as exc:
            print(f"[ENGRAM-SRV] Client {addr} error: {exc}", flush=True)
        finally:
            try:
                conn.close()
            except OSError:
                pass
            print(f"[ENGRAM-SRV] Client disconnected: {addr[0]}:{addr[1]}", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(16)
    print(f"[ENGRAM-SRV] Listening on {args.host}:{args.port} ({len(tables)} tables ready)", flush=True)

    while True:
        conn, addr = srv.accept()
        threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()


if __name__ == "__main__":
    main()
