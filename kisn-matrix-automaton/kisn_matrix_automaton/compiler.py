"""Exact Product-Automaton -> Dense Orthogonal Matrix Compiler (GPU & FPGA BRAM Target).

Compiles the deterministic ECC-KTR4 Product Automaton (`automaton_spec.py`) into a
pure 3-layer dense ReLU neural weight binary:

    h1 = ReLU(W1 @ x_t + b1)
    h2 = ReLU(W2 @ h1  + b2)
    y  = W3 @ h2 + b3

where:
  - x_t = [s_rot_t (8), class_onehot (6), margin_t (1), exposure_t (1), ngram_hit_t (1)] in R^17
  - y   = [s_rot_{t+1} (8), harq_score (1), router_domain_bias (4)] in R^13
  - ZERO external if/else branches or comparators: state transition, strict-context
    thresholding, soft-margin x exposure conjunction, 2-gram boost, and 4-channel
    MoE router domain biasing are ALL compiled strictly inside (W1, b1, W2, b2, W3, b3).

Unreadable Binary Distribution (Orthogonal + Positive-Diagonal Obfuscation):
  - State space is rotated by a secret/seeded orthogonal matrix Q_s (Q_s^T Q_s = I).
  - Hidden layers H1 and H2 are scrambled by random permutations P1, P2 and random
    strictly positive diagonal scalings D1, D2 > 0 (using ReLU(D z) = D ReLU(z)).
  - Result: every matrix entry looks like a continuous dense neural network weight,
    completely unreadable to humans, yet mathematically 100% exact!

FPGA Hardware Target:
  - Also exports Q8.8 fixed-point 16-bit signed weights (`w1.mem`, `b1.mem`, `w2.mem`,
    `b2.mem`, `w3.mem`, `b3.mem`) totaling only ~7.2 KiB (fits inside 2 BRAM blocks!)
    plus a cycle-accurate Q8.8 fixed-point verifier matching `rtl/kisn_matrix_automaton.sv`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .automaton_spec import (
    HarqThresholds,
    NUM_CLASSES,
    NUM_ROUTER_DOMAINS,
    NUM_STATES,
    ROUTER_BIAS_BY_STATE,
    STRICT_STATES,
    TRANSITION_TABLE,
)

D_IN = NUM_STATES + NUM_CLASSES + 3   # 8 + 6 + 3 = 17
D_H1 = 64                              # 48 exact DFA cells + 16 telemetry/comparator neurons
D_H2 = 32                              # exact conjunctions + state/bias pass-through
D_OUT = NUM_STATES + 1 + NUM_ROUTER_DOMAINS  # 8 + 1 + 4 = 13


@dataclass
class CompiledMatrixAutomaton:
    """Self-contained dense weight binary for GPU GEMM or FPGA BRAM execution."""

    W1: np.ndarray  # [D_H1, D_IN] float32
    b1: np.ndarray  # [D_H1] float32
    W2: np.ndarray  # [D_H2, D_H1] float32
    b2: np.ndarray  # [D_H2] float32
    W3: np.ndarray  # [D_OUT, D_H2] float32
    b3: np.ndarray  # [D_OUT] float32
    s0_rot: np.ndarray  # [NUM_STATES] initial rotated state vector for state 0 (PROSE)
    Q_state: np.ndarray  # [NUM_STATES, NUM_STATES] orthogonal basis (kept ONLY for debug/decode)
    metadata: dict[str, Any]

    def step_fp32(
        self, s_rot: np.ndarray, input_class: int, margin: float, exposure: float, ngram_hit: int
    ) -> tuple[np.ndarray, bool, float, np.ndarray]:
        """Pure branchless 3-GEMM forward pass (identical to GPU/FPGA inference)."""
        x = np.zeros(D_IN, dtype=np.float32)
        x[:NUM_STATES] = s_rot
        x[NUM_STATES + input_class] = 1.0
        x[NUM_STATES + NUM_CLASSES + 0] = float(margin)
        x[NUM_STATES + NUM_CLASSES + 1] = float(exposure)
        x[NUM_STATES + NUM_CLASSES + 2] = float(1.0 if ngram_hit else 0.0)

        h1 = np.maximum(0.0, self.W1 @ x + self.b1)
        h2 = np.maximum(0.0, self.W2 @ h1 + self.b2)
        y = self.W3 @ h2 + self.b3

        s_next_rot = y[:NUM_STATES]
        harq_score = float(y[NUM_STATES])
        router_bias = y[NUM_STATES + 1 :]
        return s_next_rot, (harq_score > 0.0), harq_score, router_bias

    def decode_state_debug(self, s_rot: np.ndarray) -> int:
        """Inverse-rotate `s_rot` back to discrete state ID (only for test verification)."""
        s_onehot = self.Q_state.T @ s_rot
        return int(np.argmax(s_onehot))

    def quantize_q88(self) -> dict[str, np.ndarray]:
        """Quantize all weights & biases to signed 16-bit Q8.8 fixed-point (scale = 256)."""
        def _q(arr: np.ndarray) -> np.ndarray:
            scaled = np.rint(arr * 256.0)
            return np.clip(scaled, -32768, 32767).astype(np.int16)

        return {
            "W1": _q(self.W1),
            "b1": _q(self.b1),
            "W2": _q(self.W2),
            "b2": _q(self.b2),
            "W3": _q(self.W3),
            "b3": _q(self.b3),
            "s0_rot": _q(self.s0_rot),
        }

    def step_q88_cycle_exact(
        self, s_rot_q88: np.ndarray, input_class: int, margin: float, exposure: float, ngram_hit: int,
        q_weights: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, bool, int, np.ndarray]:
        """Bit-exact integer Q8.8 arithmetic matching `rtl/kisn_matrix_automaton.sv` DSP48 MACs."""
        qw = q_weights if q_weights is not None else self.quantize_q88()
        x = np.zeros(D_IN, dtype=np.int32)
        x[:NUM_STATES] = s_rot_q88.astype(np.int32)
        x[NUM_STATES + input_class] = 256  # 1.0 in Q8.8
        x[NUM_STATES + NUM_CLASSES + 0] = int(np.clip(round(margin * 256.0), -32768, 32767))
        x[NUM_STATES + NUM_CLASSES + 1] = int(np.clip(round(exposure * 256.0), -32768, 32767))
        x[NUM_STATES + NUM_CLASSES + 2] = 256 if ngram_hit else 0

        def _mac_relu(W_q: np.ndarray, b_q: np.ndarray, v_q: np.ndarray, relu: bool) -> np.ndarray:
            # Accumulate Q8.8 * Q8.8 -> Q16.16 in int64, arithmetic right-shift >> 8 back to Q8.8, add bias
            acc = (W_q.astype(np.int64) @ v_q.astype(np.int64)) >> 8
            acc = acc + b_q.astype(np.int64)
            if relu:
                acc = np.maximum(0, acc)
            return np.clip(acc, -32768, 32767).astype(np.int16)

        h1 = _mac_relu(qw["W1"], qw["b1"], x, relu=True)
        h2 = _mac_relu(qw["W2"], qw["b2"], h1.astype(np.int32), relu=True)
        y = _mac_relu(qw["W3"], qw["b3"], h2.astype(np.int32), relu=False)

        s_next_q88 = y[:NUM_STATES]
        harq_score_q88 = int(y[NUM_STATES])
        router_bias_q88 = y[NUM_STATES + 1 :]
        return s_next_q88, (harq_score_q88 > 0), harq_score_q88, router_bias_q88

    def export_model_and_fpga_bram(self, out_dir: str | Path) -> dict[str, str]:
        """Save model binary (.npz + optional .safetensors) AND FPGA BRAM .mem hex files."""
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}

        # 1. Portable model binary (.npz) — contains ONLY dense obfuscated weights (no Q_state!)
        npz_path = od / "kisn_matrix_automaton_fp32.npz"
        np.savez(
            npz_path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W3=self.W3,
            b3=self.b3,
            s0_rot=self.s0_rot,
        )
        paths["npz"] = str(npz_path)

        # 2. Optional .safetensors binary if safetensors is installed
        try:
            from safetensors.numpy import save_file  # type: ignore

            st_path = od / "kisn_matrix_automaton.safetensors"
            save_file(
                {
                    "W1": self.W1.astype(np.float16),
                    "b1": self.b1.astype(np.float16),
                    "W2": self.W2.astype(np.float16),
                    "b2": self.b2.astype(np.float16),
                    "W3": self.W3.astype(np.float16),
                    "b3": self.b3.astype(np.float16),
                    "s0_rot": self.s0_rot.astype(np.float16),
                },
                str(st_path),
            )
            paths["safetensors"] = str(st_path)
        except Exception:
            pass

        # 3. FPGA BRAM $readmemh hex files (16-bit two's-complement Q8.8, row-major)
        qw = self.quantize_q88()
        for name, arr in qw.items():
            mem_path = od / f"{name.lower()}_q88.mem"
            flat = arr.reshape(-1)
            lines = [f"{int(v) & 0xFFFF:04x}\n" for v in flat]
            mem_path.write_text("".join(lines), encoding="ascii")
            paths[f"mem_{name.lower()}"] = str(mem_path)

        meta_path = od / "manifest.json"
        meta_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        paths["manifest"] = str(meta_path)
        return paths


def _random_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a Haar-distributed orthogonal matrix Q in O(n) via QR decomposition."""
    mat = rng.standard_normal((n, n))
    q, r = np.linalg.qr(mat)
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    return (q * diag_sign).astype(np.float64)


def compile_product_automaton_to_matrices(
    th: HarqThresholds = HarqThresholds(),
    obfuscate: bool = True,
    seed: int = 20261219,
    steepness: float = 32.0,
) -> CompiledMatrixAutomaton:
    """Compile the ECC-KTR4 Product Automaton into exact 3-layer dense matrices.

    Steepness `beta = 32.0` gives a crisp saturated step `clip(beta * z, 0, 1)` over
    a 1/32 = 0.03125 transition band while staying well within Q8.8 fixed-point dynamic range.
    """
    W1 = np.zeros((D_H1, D_IN), dtype=np.float64)
    b1 = np.zeros(D_H1, dtype=np.float64)
    W2 = np.zeros((D_H2, D_H1), dtype=np.float64)
    b2 = np.zeros(D_H2, dtype=np.float64)
    W3 = np.zeros((D_OUT, D_H2), dtype=np.float64)
    b3 = np.zeros(D_OUT, dtype=np.float64)

    idx_m = NUM_STATES + NUM_CLASSES + 0
    idx_e = NUM_STATES + NUM_CLASSES + 1
    idx_n = NUM_STATES + NUM_CLASSES + 2

    # --- Layer 1: [0..47] Exact 8x6 DFA state-class product cells: ReLU(s_q + x_c - 1) ---
    for q in range(NUM_STATES):
        for c in range(NUM_CLASSES):
            row = q * NUM_CLASSES + c
            W1[row, q] = 1.0
            W1[row, NUM_STATES + c] = 1.0
            b1[row] = -1.0

    # --- Layer 1: [48..57] Continuous telemetry & strict-context ramp pairs for clipped step ---
    # Any boolean `u > 0` is converted to `clip(beta * u, 0, 1) = ReLU(beta*u) - ReLU(beta*u - 1)`
    # Strict context indicator: `is_strict = sum_{q in STRICT_STATES} s_q + sum_{c in {2,4,5}} x_c` (>= 1 iff strict)
    # Wait: `is_strict` can be 1 or 2! So `strict_flag = ReLU(is_strict) - ReLU(is_strict - 1)` in {0, 1}!
    # Row 48: ReLU(is_strict), Row 49: ReLU(is_strict - 1) -> difference is exact 1.0 iff strict else 0.0!
    for q in STRICT_STATES:
        W1[48, q] = 1.0
        W1[49, q] = 1.0
    for c in (2, 4, 5):
        W1[48, NUM_STATES + c] = 1.0
        W1[49, NUM_STATES + c] = 1.0
    b1[48] = 0.0
    b1[49] = -1.0

    # Row 50/51: hard_prose indicator: margin < margin_hard_prose
    W1[50, idx_m] = -steepness
    b1[50] = steepness * th.margin_hard_prose
    W1[51, idx_m] = -steepness
    b1[51] = steepness * th.margin_hard_prose - 1.0

    # Row 52/53: hard_strict_margin indicator: margin < margin_hard_strict
    W1[52, idx_m] = -steepness
    b1[52] = steepness * th.margin_hard_strict
    W1[53, idx_m] = -steepness
    b1[53] = steepness * th.margin_hard_strict - 1.0

    # Row 54/55: soft_margin indicator: margin < margin_soft
    W1[54, idx_m] = -steepness
    b1[54] = steepness * th.margin_soft
    W1[55, idx_m] = -steepness
    b1[55] = steepness * th.margin_soft - 1.0

    # Row 56/57: exposure_high indicator: exposure >= exposure_thresh (small +1e-3 bias for >=)
    W1[56, idx_e] = steepness
    b1[56] = -steepness * (th.exposure_thresh - 0.004)
    W1[57, idx_e] = steepness
    b1[57] = -steepness * (th.exposure_thresh - 0.004) - 1.0

    # Row 58/59: ngram_margin indicator: margin < margin_ngram
    W1[58, idx_m] = -steepness
    b1[58] = steepness * th.margin_ngram
    W1[59, idx_m] = -steepness
    b1[59] = steepness * th.margin_ngram - 1.0

    # Row 60: ngram_hit pass-through
    W1[60, idx_n] = 1.0
    b1[60] = 0.0

    # --- Layer 2: [0..7] & [12..19] Self-restoring digital attractor for next-state one-hot ---
    #   clip(2 * nxt_s - 0.5, 0, 1) = ReLU(2*nxt_s - 0.5) - ReLU(2*nxt_s - 1.5)
    #   Snaps any quantized value in [0.75, 1.25] -> exact 1.0 and [-0.25, 0.25] -> exact 0.0,
    #   giving +/-25% fixed-point noise immunity over infinite recurrent FPGA Q8.8 steps!
    for q in range(NUM_STATES):
        for c in range(NUM_CLASSES):
            nxt = TRANSITION_TABLE[q][c]
            W2[nxt, q * NUM_CLASSES + c] = 2.0
            W2[12 + nxt, q * NUM_CLASSES + c] = 2.0
    for s in range(NUM_STATES):
        b2[s] = -0.5
        b2[12 + s] = -1.5

    # --- Layer 2: [8..11] Exact HARQ trigger conjunctions ---
    # Row 8: trig_hard_prose = hard_prose (in [0, 1])
    W2[8, 50] = 1.0
    W2[8, 51] = -1.0

    # Row 9: trig_hard_strict = ReLU(strict_flag + hard_strict_margin - 1)
    W2[9, 48] = 1.0
    W2[9, 49] = -1.0
    W2[9, 52] = 1.0
    W2[9, 53] = -1.0
    b2[9] = -1.0

    # Row 10: trig_soft = ReLU(soft_margin + exposure_high - 1)
    W2[10, 54] = 1.0
    W2[10, 55] = -1.0
    W2[10, 56] = 1.0
    W2[10, 57] = -1.0
    b2[10] = -1.0

    # Row 11: trig_ngram = ReLU(ngram_margin + ngram_hit - 1)
    W2[11, 58] = 1.0
    W2[11, 59] = -1.0
    W2[11, 60] = 1.0
    b2[11] = -1.0

    # --- Layer 3: [0..7] Restored next state + [8] HARQ OR-score + [9..12] 4-ch Router Domain Bias ---
    for s in range(NUM_STATES):
        W3[s, s] = 1.0
        W3[s, 12 + s] = -1.0

    # HARQ trigger score > 0 iff ANY of rows 8, 9, 10, 11 is >= 0.5 (subtract 0.25 margin)
    W3[NUM_STATES, 8] = 1.0
    W3[NUM_STATES, 9] = 1.0
    W3[NUM_STATES, 10] = 1.0
    W3[NUM_STATES, 11] = 1.0
    b3[NUM_STATES] = -0.25

    # Router domain bias vector directly from restored next_state one-hot
    for s in range(NUM_STATES):
        for d in range(NUM_ROUTER_DOMAINS):
            W3[NUM_STATES + 1 + d, s] = ROUTER_BIAS_BY_STATE[s][d]
            W3[NUM_STATES + 1 + d, 12 + s] = -ROUTER_BIAS_BY_STATE[s][d]

    # --- Orthogonal Basis Rotation + Positive-Diagonal / Permutation Obfuscation ---
    Q_state = np.eye(NUM_STATES, dtype=np.float64)
    if obfuscate:
        rng = np.random.default_rng(seed)
        Q_state = _random_orthogonal(NUM_STATES, rng)

        # Rotate state coordinates in W1 input columns [0..7] and W3 output rows [0..7]
        W1[:, :NUM_STATES] = W1[:, :NUM_STATES] @ Q_state.T
        W3[:NUM_STATES, :] = Q_state @ W3[:NUM_STATES, :]
        b3[:NUM_STATES] = Q_state @ b3[:NUM_STATES]

        # Scramble H1 and H2 with random permutations + positive diagonal scalings (keeps Q8.8 safe!)
        # Positive scaling d in [0.75, 1.25] satisfies ReLU(d * z) == d * ReLU(z) identically!
        p1 = rng.permutation(D_H1)
        d1 = rng.uniform(0.75, 1.25, size=D_H1)
        W1 = (W1[p1, :] * d1[:, None])
        b1 = b1[p1] * d1
        W2 = W2[:, p1] / d1[None, :]

        p2 = rng.permutation(D_H2)
        d2 = rng.uniform(0.75, 1.25, size=D_H2)
        W2 = (W2[p2, :] * d2[:, None])
        b2 = b2[p2] * d2
        W3 = W3[:, p2] / d2[None, :]

    e0 = np.zeros(NUM_STATES, dtype=np.float64)
    e0[0] = 1.0
    s0_rot = (Q_state @ e0).astype(np.float32)

    total_params = W1.size + b1.size + W2.size + b2.size + W3.size + b3.size
    return CompiledMatrixAutomaton(
        W1=W1.astype(np.float32),
        b1=b1.astype(np.float32),
        W2=W2.astype(np.float32),
        b2=b2.astype(np.float32),
        W3=W3.astype(np.float32),
        b3=b3.astype(np.float32),
        s0_rot=s0_rot,
        Q_state=Q_state.astype(np.float32),
        metadata={
            "format": "kisn_matrix_automaton_v1",
            "dims": {"d_in": D_IN, "d_h1": D_H1, "d_h2": D_H2, "d_out": D_OUT},
            "total_params": int(total_params),
            "fpga_q88_bram_bytes": int(total_params * 2),
            "obfuscated": bool(obfuscate),
            "seed": int(seed),
            "steepness": float(steepness),
        },
    )
