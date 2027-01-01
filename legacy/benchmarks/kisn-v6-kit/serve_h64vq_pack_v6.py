#!/usr/bin/env python3
"""KISNnoichigeki V6 — Model-Agnostic 100GbE Expert-On-Demand H64-VQ Server.

責務 (Responsibility):
  - 任意の KISNH64V パックディレクトリ (`ds41_h64vq_L*.bin`, `lingsante_h64vq_L*.bin`,
    `h64vq_L*.bin` 等) を起動時に自動検出し、各層の 64 B ヘッダからモデル幾何
    (`n_experts`, `n_ff`, `n_embd`, `group_size`, `mode`) を動的解析する。
  - 単一バイナリプロトコルで以下 2 要求に応答する:
      1) `kOpMetaFlag | layer_idx` (4 B):
         - MoE 層が存在する場合: `uint64(64 + meta_bytes)` + ヘッダ＆メタデータ生バイトを返却。
         - Dense 層（ファイル不在）の場合: `uint64(0)` を返却（クライアントは正常スキップ）。
      2) `kOpExpertFlag | layer_idx`, `expert_id` (8 B):
         - 指定 Expert 1 体分の全配列を連続結合して `uint64(exp_bytes)` + 本体バイトを返却。

ここでは扱わないこと (Out of Scope):
  - 認証・TLS（プライベート 100GbE 閉域リンク専用）。
  - パック変換処理（`build_lingsante_h64vq_pack_3090.py` 等の責務）。
"""

from __future__ import annotations

import argparse
import os
import re
import socket
import struct
import threading
from pathlib import Path

kMagicBytes = b"KISNH64V"
kHeaderFormat = "<8sIIIIIIIQQ12s"
kHeaderBytes = 64
kMode1p50Bit = 15
kMode2p00Bit = 20

kOpMask = 0xFFFF0000
kLayerMask = 0x0000FFFF
kOpMetaFlag = 0x10000
kOpExpertFlag = 0x20000

kSocketBufferBytes = 16 * 1024 * 1024
kLayerFilenameRe = re.compile(r".*_L(\d+)\.bin$")


def align64(n: int) -> int:
    return (n + 63) & ~63


class LayerFile:
    """1 MoE 層分の KISNH64V バイナリファイルと Expert スライス定義。"""

    def __init__(self, layer_idx: int, path: Path) -> None:
        self.layer_idx = layer_idx
        self.path = path
        self.fd = os.open(str(path), os.O_RDONLY)
        hdr_raw = os.pread(self.fd, kHeaderBytes, 0)
        magic, ver, lidx, mode, n_exp, n_ff, n_embd, gsz, meta_b, payload_b, _ = struct.unpack(
            kHeaderFormat, hdr_raw
        )
        if magic != kMagicBytes or ver != 1 or lidx != layer_idx:
            raise ValueError(f"Invalid KISNH64V header in {path}")
        self.mode = mode
        self.n_experts = n_exp
        self.n_ff = n_ff
        self.n_embd = n_embd
        self.group_size = gsz
        self.meta_blob = os.pread(self.fd, kHeaderBytes + meta_b, 0)

        self.slices: list[tuple[int, int]] = []
        off = kHeaderBytes + meta_b

        def add_slice(per_exp_bytes: int) -> None:
            nonlocal off
            self.slices.append((off, per_exp_bytes))
            off += align64(n_exp * per_exp_bytes)

        if mode == kMode2p00Bit:
            gu_c = n_ff * (n_embd // 4)
            gu_s = n_ff * (n_embd // gsz) * 2
            dn_c = n_embd * (n_ff // 4)
            dn_s = n_embd * (n_ff // gsz) * 2
            add_slice(gu_c); add_slice(gu_s)
            add_slice(gu_c); add_slice(gu_s)
            add_slice(dn_c); add_slice(dn_s)
        elif mode == kMode1p50Bit:
            gu_lo = n_ff * (n_embd // 8)
            gu_hi = n_ff * (n_embd // 32) * 2
            gu_s = n_ff * (n_embd // gsz) * 2
            dn_lo = n_embd * (n_ff // 8)
            dn_hi = n_embd * (n_ff // 32) * 2
            dn_s = n_embd * (n_ff // gsz) * 2
            add_slice(gu_lo); add_slice(gu_hi); add_slice(gu_s)
            add_slice(gu_lo); add_slice(gu_hi); add_slice(gu_s)
            add_slice(dn_lo); add_slice(dn_hi); add_slice(dn_s)
        else:
            raise ValueError(f"Unsupported mode {mode} in {path}")

        self.exp_bytes = sum(sz for _, sz in self.slices)

    def read_expert(self, expert_id: int) -> bytes:
        chunks = [os.pread(self.fd, sz, base + expert_id * sz) for base, sz in self.slices]
        return b"".join(chunks)


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def handle_client(conn: socket.socket, layers: dict[int, LayerFile]) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, kSocketBufferBytes)
    try:
        while True:
            head = recv_exact(conn, 4)
            if head is None:
                return
            (word0,) = struct.unpack("<I", head)
            op = word0 & kOpMask
            il = word0 & kLayerMask
            if op == kOpMetaFlag:
                lf = layers.get(il)
                if lf is None:
                    conn.sendall(struct.pack("<Q", 0))
                else:
                    conn.sendall(struct.pack("<Q", len(lf.meta_blob)) + lf.meta_blob)
            elif op == kOpExpertFlag:
                e_raw = recv_exact(conn, 4)
                if e_raw is None:
                    return
                (e_id,) = struct.unpack("<I", e_raw)
                lf = layers.get(il)
                if lf is None or e_id >= lf.n_experts:
                    conn.sendall(struct.pack("<Q", 0))
                else:
                    blob = lf.read_expert(e_id)
                    conn.sendall(struct.pack("<Q", len(blob)) + blob)
            else:
                return
    except OSError:
        return
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="KISNnoichigeki V6 Universal 100GbE H64-VQ Pack Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=19897)
    parser.add_argument("--dir", required=True, help="Directory containing KISNH64V layer .bin files")
    args = parser.parse_args()

    pack_dir = Path(args.dir)
    layers: dict[int, LayerFile] = {}
    for p in sorted(pack_dir.glob("*.bin")):
        m = kLayerFilenameRe.match(p.name)
        if not m:
            continue
        il = int(m.group(1))
        layers[il] = LayerFile(il, p)

    if not layers:
        raise RuntimeError(f"No KISNH64V *_L*.bin files found in {pack_dir}")

    sample = next(iter(layers.values()))
    print(
        f"=== KISNnoichigeki V6 100GbE H64-VQ Server on {args.host}:{args.port} ===\n"
        f"  dir={pack_dir} | MoE layers={len(layers)} (L{min(layers):02d}..L{max(layers):02d}) | "
        f"E={sample.n_experts} FF={sample.n_ff} D={sample.n_embd} | mode={sample.mode} ({sample.exp_bytes/(1024*1024):.2f} MiB/exp)",
        flush=True,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(64)
    while True:
        conn, _addr = srv.accept()
        threading.Thread(target=handle_client, args=(conn, layers), daemon=True).start()


if __name__ == "__main__":
    main()
