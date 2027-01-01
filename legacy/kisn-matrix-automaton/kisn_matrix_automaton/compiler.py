"""Exact Product-Automaton -> Dense Orthogonal Matrix Compiler (GPU & FPGA BRAM Target).

Compiles ANY validated `AutomatonSpec` (authored in human-/AI-readable `.kma` DSL
or built programmatically) into a pure 3-layer dense ReLU neural weight binary:

    h1 = ReLU(W1 @ x_t + b1)
    h2 = ReLU(W2 @ h1  + b2)
    y  = W3 @ h2 + b3

where:
  - x_t = [s_rot_t (S), class_onehot (C), margin_t (1), exposure_t (1), ngram_hit_t (1)]
  - y   = [s_rot_{t+1} (S), harq_score (1), router_domain_bias (R)]
  - ZERO external if/else branches or comparators: state transition, arbitrary
    multi-tier per-state/per-input HARQ thresholding, soft-margin x exposure
    conjunction, 2-gram boost, and R-channel MoE router domain biasing are ALL
    compiled strictly inside (W1, b1, W2, b2, W3, b3).

Basis-Invariant Dense Representation (Orthogonal + Positive-Diagonal Similarity):
  - State space can be represented in any Haar orthogonal basis Q_s (Q_s^T Q_s = I),
    and hidden layers H1/H2 under permutations P1, P2 and positive diagonal scalings
    D1, D2 > 0 (using ReLU(D z) = D ReLU(z)), proving the exact dynamics do not rely
    on axis-aligned sparse one-hot coordinates and deploy as a standard weight binary.

FPGA Hardware Target:
  - Exports Q8.8 fixed-point 16-bit signed weights (`*_q88.mem`), C/SystemVerilog
    dimension headers (`kisn_kma_dims.h`, `kisn_kma_dims.vh`), and provides a
    cycle-accurate Q8.8 fixed-point verifier matching `rtl/kisn_matrix_automaton.sv`.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .automaton_spec import (
    HarqThresholds,
    NUM_CLASSES,
    NUM_ROUTER_DOMAINS,
    NUM_STATES,
)
from .dsl import AutomatonSpec, default_ecc_ktr4_spec

# Backward-compatible constants for the default 8-state x 6-input x 4-router ECC-KTR4 spec
D_IN = NUM_STATES + NUM_CLASSES + 3          # 17
D_H1 = 64
D_H2 = 32
D_OUT = NUM_STATES + 1 + NUM_ROUTER_DOMAINS  # 13


def _align_up(n: int, align: int = 16) -> int:
    return ((n + align - 1) // align) * align


@dataclass
class CompiledMatrixAutomaton:
    """Self-contained dense weight binary for GPU GEMM or FPGA BRAM execution."""

    W1: np.ndarray        # [d_h1, d_in] float32
    b1: np.ndarray        # [d_h1] float32
    W2: np.ndarray        # [d_h2, d_h1] float32
    b2: np.ndarray        # [d_h2] float32
    W3: np.ndarray        # [d_out, d_h2] float32
    b3: np.ndarray        # [d_out] float32
    s0_rot: np.ndarray    # [num_states] initial rotated state vector
    Q_state: np.ndarray   # [num_states, num_states] orthogonal basis (kept ONLY for verification/sleep)
    metadata: dict[str, Any]

    @property
    def num_states(self) -> int:
        return int(self.s0_rot.shape[0])

    @property
    def num_inputs(self) -> int:
        return int(self.W1.shape[1]) - self.num_states - 3

    @property
    def num_routers(self) -> int:
        return int(self.W3.shape[0]) - self.num_states - 1

    @property
    def d_in(self) -> int:
        return int(self.W1.shape[1])

    @property
    def d_h1(self) -> int:
        return int(self.W1.shape[0])

    @property
    def d_h2(self) -> int:
        return int(self.W2.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.W3.shape[0])

    def encode_state_debug(self, state_id: int) -> np.ndarray:
        """Encode discrete state ID into rotated continuous state vector (for testing/training)."""
        e_s = np.zeros(self.num_states, dtype=np.float32)
        e_s[state_id] = 1.0
        return (self.Q_state @ e_s).astype(np.float32)

    def decode_state_debug(self, s_rot: np.ndarray) -> int:
        """Inverse-rotate `s_rot` back to discrete state ID (only for test verification)."""
        s_onehot = self.Q_state.T @ s_rot
        return int(np.argmax(s_onehot))

    def step_fp32(
        self, s_rot: np.ndarray, input_class: int, margin: float, exposure: float, ngram_hit: int
    ) -> tuple[np.ndarray, bool, float, np.ndarray]:
        """Pure branchless 3-GEMM forward pass (identical to GPU/FPGA inference)."""
        ns = self.num_states
        nc = self.num_inputs
        x = np.zeros(self.d_in, dtype=np.float32)
        x[:ns] = s_rot
        x[ns + input_class] = 1.0
        x[ns + nc + 0] = float(margin)
        x[ns + nc + 1] = float(exposure)
        x[ns + nc + 2] = float(1.0 if ngram_hit else 0.0)

        h1 = np.maximum(0.0, self.W1 @ x + self.b1)
        h2 = np.maximum(0.0, self.W2 @ h1 + self.b2)
        y = self.W3 @ h2 + self.b3

        s_next_rot = y[:ns]
        harq_score = float(y[ns])
        router_bias = y[ns + 1 :]
        return s_next_rot, (harq_score > 0.0), harq_score, router_bias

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
        self,
        s_rot_q88: np.ndarray,
        input_class: int,
        margin: float,
        exposure: float,
        ngram_hit: int,
        q_weights: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, bool, int, np.ndarray]:
        """Bit-exact integer Q8.8 arithmetic matching `rtl/kisn_matrix_automaton.sv` DSP48 MACs."""
        qw = q_weights if q_weights is not None else self.quantize_q88()
        ns = self.num_states
        nc = self.num_inputs
        x = np.zeros(self.d_in, dtype=np.int32)
        x[:ns] = s_rot_q88.astype(np.int32)
        x[ns + input_class] = 256  # 1.0 in Q8.8
        x[ns + nc + 0] = int(np.clip(round(margin * 256.0), -32768, 32767))
        x[ns + nc + 1] = int(np.clip(round(exposure * 256.0), -32768, 32767))
        x[ns + nc + 2] = 256 if ngram_hit else 0

        def _mac_relu(W_q: np.ndarray, b_q: np.ndarray, v_q: np.ndarray, relu: bool) -> np.ndarray:
            acc = (W_q.astype(np.int64) @ v_q.astype(np.int64)) >> 8
            acc = acc + b_q.astype(np.int64)
            if relu:
                acc = np.maximum(0, acc)
            return np.clip(acc, -32768, 32767).astype(np.int16)

        h1 = _mac_relu(qw["W1"], qw["b1"], x, relu=True)
        h2 = _mac_relu(qw["W2"], qw["b2"], h1.astype(np.int32), relu=True)
        y = _mac_relu(qw["W3"], qw["b3"], h2.astype(np.int32), relu=False)

        s_next_q88 = y[:ns]
        harq_score_q88 = int(y[ns])
        router_bias_q88 = y[ns + 1 :]
        return s_next_q88, (harq_score_q88 > 0), harq_score_q88, router_bias_q88

    def opacity_fraction(self) -> float:
        """Fraction of active W1 state-block entries that are non-integer (dense basis check)."""
        ns = self.num_states
        active_rows = np.any(np.abs(self.W1[:, :ns]) > 1e-6, axis=1)
        if not np.any(active_rows):
            return 0.0
        sub = self.W1[active_rows, :ns]
        return float(np.mean(np.abs(sub - np.rint(sub)) > 0.05))

    def export_model_and_fpga_bram(self, out_dir: str | Path) -> dict[str, str]:
        """Save portable model binary (.kmab/.npz/.safetensors), FPGA BRAM .mem, and headers."""
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}

        # 1. Portable model binary (.npz) — runtime weights only (no debug Q_state required)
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

        # 1b. Zero-dependency flat C/CUDA runtime binary (.kmab) — magic "KMAB", v1, dims, FP32 weights
        kmab_path = od / "kisn_kma_runtime.kmab"
        hdr = struct.pack(
            "<4sIiiiiii",
            b"KMAB",
            1,
            self.num_states,
            self.num_inputs,
            self.num_routers,
            self.d_h1,
            self.d_h2,
            0,
        )
        with kmab_path.open("wb") as f:
            f.write(hdr)
            for arr in (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.s0_rot):
                f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        paths["kmab"] = str(kmab_path)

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

        # 4. Auto-generated C/CUDA and SystemVerilog dimension headers for compiled target
        c_hdr = od / "kisn_kma_dims.h"
        c_hdr.write_text(
            "// Auto-generated by kmac (KISN Matrix Automaton Compiler)\n"
            "#pragma once\n"
            f"#define KISN_KMA_NUM_STATES   {self.num_states}\n"
            f"#define KISN_KMA_NUM_INPUTS   {self.num_inputs}\n"
            f"#define KISN_KMA_NUM_ROUTERS  {self.num_routers}\n"
            f"#define KISN_KMA_D_IN         {self.d_in}\n"
            f"#define KISN_KMA_D_H1         {self.d_h1}\n"
            f"#define KISN_KMA_D_H2         {self.d_h2}\n"
            f"#define KISN_KMA_D_OUT        {self.d_out}\n",
            encoding="ascii",
        )
        paths["c_header"] = str(c_hdr)

        sv_hdr = od / "kisn_kma_dims.vh"
        sv_hdr.write_text(
            "// Auto-generated by kmac (KISN Matrix Automaton Compiler)\n"
            f"localparam int KMA_NUM_STATES  = {self.num_states};\n"
            f"localparam int KMA_NUM_INPUTS  = {self.num_inputs};\n"
            f"localparam int KMA_NUM_ROUTERS = {self.num_routers};\n"
            f"localparam int KMA_D_IN        = {self.d_in};\n"
            f"localparam int KMA_D_H1        = {self.d_h1};\n"
            f"localparam int KMA_D_H2        = {self.d_h2};\n"
            f"localparam int KMA_D_OUT       = {self.d_out};\n",
            encoding="ascii",
        )
        paths["sv_header"] = str(sv_hdr)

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


def compile_spec_to_matrices(
    spec: AutomatonSpec,
    obfuscate: bool = True,
    seed: int = 20261219,
    steepness: float = 32.0,
) -> CompiledMatrixAutomaton:
    """Compile any `AutomatonSpec` (from `.kma` DSL or code) into 3 exact dense matrices."""
    ns = spec.num_states
    nc = spec.num_inputs
    nr = spec.num_routers
    tau_min, tiers = spec.distinct_hard_margin_tiers()
    num_tiers = len(tiers)

    d_in = ns + nc + 3
    h1_active = ns * nc + 9 + 4 * num_tiers
    h2_active = 2 * ns + 3 + num_tiers
    d_h1 = _align_up(h1_active, 16)
    d_h2 = _align_up(h2_active, 16)
    d_out = ns + 1 + nr

    W1 = np.zeros((d_h1, d_in), dtype=np.float64)
    b1 = np.zeros(d_h1, dtype=np.float64)
    W2 = np.zeros((d_h2, d_h1), dtype=np.float64)
    b2 = np.zeros(d_h2, dtype=np.float64)
    W3 = np.zeros((d_out, d_h2), dtype=np.float64)
    b3 = np.zeros(d_out, dtype=np.float64)

    idx_m = ns + nc + 0
    idx_e = ns + nc + 1
    idx_n = ns + nc + 2

    # --- Layer 1: [0 .. ns*nc - 1] Exact DFA state-input product cells: ReLU(s_q + x_c - 1) ---
    for q in range(ns):
        for c in range(nc):
            row = q * nc + c
            W1[row, q] = 1.0
            W1[row, ns + c] = 1.0
            b1[row] = -1.0

    cursor_h1 = ns * nc

    def _add_lt_ramp(col: int, thresh: float) -> tuple[int, int]:
        nonlocal cursor_h1
        r0, r1 = cursor_h1, cursor_h1 + 1
        cursor_h1 += 2
        W1[r0, col] = -steepness
        b1[r0] = steepness * thresh
        W1[r1, col] = -steepness
        b1[r1] = steepness * thresh - 1.0
        return r0, r1

    def _add_ge_ramp(col: int, thresh: float, eps: float = 0.004) -> tuple[int, int]:
        nonlocal cursor_h1
        r0, r1 = cursor_h1, cursor_h1 + 1
        cursor_h1 += 2
        W1[r0, col] = steepness
        b1[r0] = -steepness * (thresh - eps)
        W1[r1, col] = steepness
        b1[r1] = -steepness * (thresh - eps) - 1.0
        return r0, r1

    # Base hard margin ramp: margin < tau_min
    r_base_0, r_base_1 = _add_lt_ramp(idx_m, tau_min)

    # Higher hard margin tiers: (in_tier_k AND margin < tau_k)
    tier_h1_rows: list[tuple[int, int, int, int]] = []
    for tau_k, st_ids, in_ids in tiers:
        in0, in1 = cursor_h1, cursor_h1 + 1
        cursor_h1 += 2
        for q in st_ids:
            W1[in0, q] = 1.0
            W1[in1, q] = 1.0
        for c in in_ids:
            W1[in0, ns + c] = 1.0
            W1[in1, ns + c] = 1.0
        b1[in0] = 0.0
        b1[in1] = -1.0
        m0, m1 = _add_lt_ramp(idx_m, tau_k)
        tier_h1_rows.append((in0, in1, m0, m1))

    # Soft margin x exposure & 2-gram ramps
    r_soft_0, r_soft_1 = _add_lt_ramp(idx_m, spec.soft_margin)
    r_exp_0, r_exp_1 = _add_ge_ramp(idx_e, spec.exposure_thresh)
    r_ngm_0, r_ngm_1 = _add_lt_ramp(idx_m, spec.ngram_margin)
    r_nghit = cursor_h1
    cursor_h1 += 1
    W1[r_nghit, idx_n] = 1.0
    b1[r_nghit] = 0.0

    # --- Layer 2: [0..ns-1] & [ns..2*ns-1] Self-restoring digital attractor for next-state ---
    #   clip(2 * nxt_s - 0.5, 0, 1) = ReLU(2*nxt_s - 0.5) - ReLU(2*nxt_s - 1.5)
    #   Gives +/-25% fixed-point noise immunity -> ZERO drift over infinite Q8.8 steps!
    for q in range(ns):
        for c in range(nc):
            nxt = spec.transitions[q][c]
            W2[nxt, q * nc + c] = 2.0
            W2[ns + nxt, q * nc + c] = 2.0
    for s in range(ns):
        b2[s] = -0.5
        b2[ns + s] = -1.5

    # --- Layer 2: Exact HARQ trigger conjunctions ---
    cursor_h2 = 2 * ns
    harq_h2_rows: list[int] = []

    # 1. Base hard margin trigger
    row_base = cursor_h2
    cursor_h2 += 1
    W2[row_base, r_base_0] = 1.0
    W2[row_base, r_base_1] = -1.0
    harq_h2_rows.append(row_base)

    # 2. Per-tier strict hard margin triggers
    for in0, in1, m0, m1 in tier_h1_rows:
        row_t = cursor_h2
        cursor_h2 += 1
        W2[row_t, in0] = 1.0
        W2[row_t, in1] = -1.0
        W2[row_t, m0] = 1.0
        W2[row_t, m1] = -1.0
        b2[row_t] = -1.0
        harq_h2_rows.append(row_t)

    # 3. Soft margin AND exposure trigger
    row_soft = cursor_h2
    cursor_h2 += 1
    W2[row_soft, r_soft_0] = 1.0
    W2[row_soft, r_soft_1] = -1.0
    W2[row_soft, r_exp_0] = 1.0
    W2[row_soft, r_exp_1] = -1.0
    b2[row_soft] = -1.0
    harq_h2_rows.append(row_soft)

    # 4. N-gram hit AND ngram margin trigger
    row_ng = cursor_h2
    cursor_h2 += 1
    W2[row_ng, r_ngm_0] = 1.0
    W2[row_ng, r_ngm_1] = -1.0
    W2[row_ng, r_nghit] = 1.0
    b2[row_ng] = -1.0
    harq_h2_rows.append(row_ng)

    # --- Layer 3: [0..ns-1] Restored next state + [ns] HARQ OR-score + [ns+1..ns+nr] Router Bias ---
    for s in range(ns):
        W3[s, s] = 1.0
        W3[s, ns + s] = -1.0

    for h_row in harq_h2_rows:
        W3[ns, h_row] = 1.0
    b3[ns] = -0.25

    for s in range(ns):
        for d in range(nr):
            W3[ns + 1 + d, s] = spec.router_bias[s][d]
            W3[ns + 1 + d, ns + s] = -spec.router_bias[s][d]

    # --- Orthogonal Basis Rotation + Positive-Diagonal / Permutation Obfuscation ---
    Q_state = np.eye(ns, dtype=np.float64)
    if obfuscate:
        rng = np.random.default_rng(seed)
        Q_state = _random_orthogonal(ns, rng)

        W1[:, :ns] = W1[:, :ns] @ Q_state.T
        W3[:ns, :] = Q_state @ W3[:ns, :]
        b3[:ns] = Q_state @ b3[:ns]

        p1 = rng.permutation(d_h1)
        d1 = rng.uniform(0.75, 1.25, size=d_h1)
        W1 = W1[p1, :] * d1[:, None]
        b1 = b1[p1] * d1
        W2 = W2[:, p1] / d1[None, :]

        p2 = rng.permutation(d_h2)
        d2 = rng.uniform(0.75, 1.25, size=d_h2)
        W2 = W2[p2, :] * d2[:, None]
        b2 = b2[p2] * d2
        W3 = W3[:, p2] / d2[None, :]

    e0 = np.zeros(ns, dtype=np.float64)
    e0[spec.initial_state] = 1.0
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
            "automaton_name": spec.name,
            "num_states": ns,
            "num_inputs": nc,
            "num_routers": nr,
            "initial_state": spec.initial_state,
            "dims": {"d_in": d_in, "d_h1": d_h1, "d_h2": d_h2, "d_out": d_out},
            "total_params": int(total_params),
            "fpga_q88_bram_bytes": int(total_params * 2),
            "basis_rotated": bool(obfuscate),
            "obfuscated": bool(obfuscate),
            "seed": int(seed),
            "steepness": float(steepness),
        },
    )


def compile_product_automaton_to_matrices(
    th: HarqThresholds = HarqThresholds(),
    obfuscate: bool = True,
    seed: int = 20261219,
    steepness: float = 32.0,
) -> CompiledMatrixAutomaton:
    """Backward-compatible helper compiling the built-in 8x6 ECC-KTR4 Product Automaton."""
    return compile_spec_to_matrices(
        default_ecc_ktr4_spec(th),
        obfuscate=obfuscate,
        seed=seed,
        steepness=steepness,
    )


def verify_compiled_equivalence(
    spec: AutomatonSpec,
    compiled: CompiledMatrixAutomaton,
    recurrent_steps: int = 200,
    seq_seed: int = 7,
) -> dict[str, Any]:
    """Automatic Gate-1 compiler proof: checks FP32 + FPGA Q8.8 equivalence and zero drift.

    Evaluates a margin grid that brackets every distinct threshold in `spec` with safe
    clearance outside the 1/steepness transition band, verifying 100.00% agreement.
    """
    steepness = float(compiled.metadata.get("steepness", 32.0))
    band = 1.5 / steepness  # safe clearance outside [tau - 1/beta, tau]

    # Build probe margins strictly away from every threshold transition band
    raw_thresholds = sorted(
        {
            *spec.state_hard_margins,
            *[t for t in spec.input_hard_margins if t > 0.0],
            spec.soft_margin,
            spec.ngram_margin,
        }
    )
    probe_margins: list[float] = []
    lo = 0.0
    for th in raw_thresholds:
        mid = 0.5 * (lo + th)
        if th - mid > band and mid >= 0.02:
            probe_margins.append(round(mid, 4))
        lo = th
    probe_margins.append(round(raw_thresholds[-1] + max(0.35, 3.0 * band), 4))

    exp_lo = max(0.05, round(spec.exposure_thresh - max(0.15, 3.0 * band), 4))
    exp_hi = min(0.95, round(spec.exposure_thresh + max(0.15, 3.0 * band), 4))
    probe_exposures = [exp_lo, exp_hi]

    qw = compiled.quantize_q88()
    total = 0
    fp32_ok = 0
    q88_ok = 0
    max_bias_fp32 = 0.0
    max_bias_q88 = 0.0

    for cur_s in range(spec.num_states):
        s_rot = compiled.encode_state_debug(cur_s)
        s_q88 = np.rint(s_rot * 256.0).astype(np.int16)
        for c in range(spec.num_inputs):
            for m in probe_margins:
                for exp in probe_exposures:
                    for ng in (0, 1):
                        ref = spec.step_reference(cur_s, c, m, exp, ng)
                        s_n, tr_f, _, rb_f = compiled.step_fp32(s_rot, c, m, exp, ng)
                        s_nq, tr_q, _, rb_q = compiled.step_q88_cycle_exact(
                            s_q88, c, m, exp, ng, q_weights=qw
                        )
                        total += 1
                        if compiled.decode_state_debug(s_n) == ref.next_state and tr_f == ref.harq_trigger:
                            fp32_ok += 1
                        if (
                            compiled.decode_state_debug(s_nq.astype(np.float32) / 256.0) == ref.next_state
                            and tr_q == ref.harq_trigger
                        ):
                            q88_ok += 1
                        if spec.num_routers > 0:
                            ref_rb = np.array(ref.router_bias, dtype=np.float32)
                            max_bias_fp32 = max(max_bias_fp32, float(np.max(np.abs(rb_f - ref_rb))))
                            max_bias_q88 = max(
                                max_bias_q88,
                                float(np.max(np.abs(rb_q.astype(np.float32) / 256.0 - ref_rb))),
                            )

    # Recurrent zero-drift stress test
    rng = np.random.default_rng(seq_seed)
    cur_ref = spec.initial_state
    s_fp32 = compiled.s0_rot.copy()
    s_q88 = qw["s0_rot"].copy()
    drift_ok = True
    for _ in range(recurrent_steps):
        c = int(rng.integers(0, spec.num_inputs))
        m = float(rng.choice(probe_margins))
        exp = float(rng.choice(probe_exposures))
        ng = int(rng.choice([0, 1]))
        ref = spec.step_reference(cur_ref, c, m, exp, ng)
        s_fp32, tr_f, _, _ = compiled.step_fp32(s_fp32, c, m, exp, ng)
        s_q88, tr_q, _, _ = compiled.step_q88_cycle_exact(s_q88, c, m, exp, ng, q_weights=qw)
        if (
            compiled.decode_state_debug(s_fp32) != ref.next_state
            or compiled.decode_state_debug(s_q88.astype(np.float32) / 256.0) != ref.next_state
            or tr_f != ref.harq_trigger
            or tr_q != ref.harq_trigger
        ):
            drift_ok = False
            break
        cur_ref = ref.next_state

    passed = (
        fp32_ok == total
        and q88_ok == total
        and drift_ok
        and max_bias_fp32 < 1e-4
        and max_bias_q88 < 0.04
    )
    return {
        "passed": passed,
        "grid_points": total,
        "fp32_exact_pct": 100.0 * fp32_ok / max(1, total),
        "q88_exact_pct": 100.0 * q88_ok / max(1, total),
        "recurrent_steps": recurrent_steps,
        "recurrent_zero_drift": drift_ok,
        "max_bias_err_fp32": max_bias_fp32,
        "max_bias_err_q88": max_bias_q88,
        "dense_basis_pct": round(100.0 * compiled.opacity_fraction(), 1),
        "opacity_pct": round(100.0 * compiled.opacity_fraction(), 1),
    }
