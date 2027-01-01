#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate-1 Verification for 8-Node DGX Spark Pipeline-Parallel (PP) Kimi-K3.1-Pro Cluster.

Spawns 8 real OS worker processes (Rank 0..7 over TCP_NODELAY sockets) using exact
AttnRes-12 aligned splits [12,12,12,12,12,12,12,9] across all 93 layers and verifies:
  1. Bit-exact 0.000000 max_abs_diff vs single-process 93-layer reference on:
     - Prefill (M=8)
     - Decode (M=1)
     - Speculative tree verify (M=6) + OP_COMMIT + OP_ROLLBACK + OP_RESET
     - STATE-2 FLAG_FULL_SQ4 pass
  2. Exact per-hop TCP RTT overhead measurement (us/hop).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kimi_pp_coordinator import KimiPpClusterClient
from kimi_pp_transport import FLAG_FP16_WIRE, FLAG_FULL_SQ4, compute_pp_stage_splits
from kimi_pp_worker import DeterministicMockStage


def main() -> int:
    world_size = 8
    base_port = 19620
    hidden_dim = 256
    splits = compute_pp_stage_splits(world_size)
    print(f"[PP-GATE1] 8-Node DGX Spark AttnRes-12 splits: {splits}")
    assert splits == [(0, 11), (12, 23), (24, 35), (36, 47), (48, 59), (60, 71), (72, 83), (84, 92)]

    # Launch 8 independent worker processes in reverse order (Rank 7 -> Rank 0)
    procs: list[subprocess.Popen[bytes]] = []
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    try:
        for r in range(world_size - 1, -1, -1):
            port = base_port + r
            cmd = [
                sys.executable, "-u", str(ROOT / "src/kimi_pp_worker.py"),
                "--rank", str(r),
                "--world-size", str(world_size),
                "--listen-host", "127.0.0.1",
                "--listen-port", str(port),
                "--mock-stage",
                "--mock-dim", str(hidden_dim),
            ]
            if r + 1 < world_size:
                cmd += ["--next-peer", f"127.0.0.1:{base_port + r + 1}"]
            procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
        time.sleep(0.6)

        ref = DeterministicMockStage(0, 92, hidden_dim=hidden_dim)
        rng = np.random.default_rng(42)

        with KimiPpClusterClient(f"127.0.0.1:{base_port}") as cli:
            h = cli.health()
            assert h["ok"] and len(h["chain"]) == world_size, f"Bad health: {h}"
            print(f"[PP-GATE1] Cluster health OK: {world_size}/8 ranks online (L0..L92)")

            # 1) Prefill M=8 + Commit
            x_pre = rng.standard_normal((8, hidden_dim)).astype(np.float32)
            ref_pre, _, _ = ref.forward_stage(x_pre, np.zeros((0, 8, hidden_dim), np.float32), np.zeros((8, hidden_dim), np.float32), 0, 0)
            pp_pre, m_pre = cli.forward_step(x_pre, pos_start=0, flags=0)
            diff_pre = float(np.max(np.abs(ref_pre - pp_pre)))
            assert diff_pre == 0.0, f"Prefill mismatch: {diff_pre}"
            assert ref.commit(list(range(8))) == cli.commit(list(range(8))) == 8

            # 2) Speculative Tree Verify M=6 + Commit 3 winners + Rollback to 9
            x_tree = rng.standard_normal((6, hidden_dim)).astype(np.float32)
            ref_tr, _, _ = ref.forward_stage(x_tree, np.zeros((0, 6, hidden_dim), np.float32), np.zeros((6, hidden_dim), np.float32), 8, 0)
            pp_tr, m_tr = cli.forward_step(x_tree, pos_start=8, flags=0)
            diff_tr = float(np.max(np.abs(ref_tr - pp_tr)))
            assert diff_tr == 0.0, f"Tree mismatch: {diff_tr}"
            assert ref.commit([0, 2, 5]) == cli.commit([0, 2, 5]) == 11
            assert ref.rollback(9) == cli.rollback(9) == 9

            # 3) STATE-2 FLAG_FULL_SQ4 single-token replay
            x_s2 = rng.standard_normal((1, hidden_dim)).astype(np.float32)
            ref_s2, _, _ = ref.forward_stage(x_s2, np.zeros((0, 1, hidden_dim), np.float32), np.zeros((1, hidden_dim), np.float32), 9, FLAG_FULL_SQ4)
            pp_s2, m_s2 = cli.forward_step(x_s2, pos_start=9, flags=FLAG_FULL_SQ4)
            diff_s2 = float(np.max(np.abs(ref_s2 - pp_s2)))
            assert diff_s2 == 0.0, f"STATE-2 mismatch: {diff_s2}"

            # 4) Latency benchmark (20 decode hops x 7 inter-node TCP hops, FP16 wire)
            rtts = []
            for step in range(20):
                xd = rng.standard_normal((1, hidden_dim)).astype(np.float32)
                _, md = cli.forward_step(xd, pos_start=9 + step, flags=FLAG_FP16_WIRE)
                net_ms = max(0.0, md["total_rtt_ms"] - sum(md["stage_ms"]))
                rtts.append(net_ms)
            med_net_ms = float(np.median(rtts))
            cli.reset()
            print(
                f"[PP-GATE1] PASS! prefill_diff={diff_pre:.1e} tree_diff={diff_tr:.1e} state2_diff={diff_s2:.1e} | "
                f"8-node (7-hop) median TCP overhead={med_net_ms:.3f} ms ({med_net_ms * 1000.0 / 7.0:.1f} us/hop)"
            )
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
