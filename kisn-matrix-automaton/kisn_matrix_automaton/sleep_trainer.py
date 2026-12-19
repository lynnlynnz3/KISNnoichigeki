"""Phase 2: Differentiable Sleep-Phase Adaptation for the Dense Matrix Automaton.

Fine-tunes the HARQ decision row of W3 (and b3) via binary cross-entropy on logged
empirical flip events (from ECC-KTR4 6-stat telemetry) while keeping the orthogonal
state-transition rows 0..7 frozen so deterministic syntax/context tracking has ZERO drift.
Updated weights export directly to FPGA BRAM `.mem` files with ZERO FPGA resynthesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .automaton_spec import NUM_CLASSES, NUM_STATES
from .compiler import CompiledMatrixAutomaton, D_IN


@dataclass(frozen=True)
class SleepSample:
    """Single empirical observation collected during daytime HARQ inference."""

    state_id: int
    input_class: int
    margin: float
    exposure: float
    ngram_hit: int
    true_flip: int  # 1 if exact 4-bit verification flipped top-1 token, else 0


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def sleep_phase_finetune(
    model: CompiledMatrixAutomaton,
    samples: list[SleepSample],
    epochs: int = 120,
    lr: float = 0.08,
    pos_weight: float = 2.5,
    l2_anchor: float = 1e-3,
) -> tuple[CompiledMatrixAutomaton, dict[str, Any]]:
    """Adapt the HARQ trigger row in W3/b3 during idle sleep phase without touching state rows.

    Returns a new `CompiledMatrixAutomaton` (non-destructive) and before/after metrics.
    """
    if not samples:
        raise ValueError("samples must be non-empty")

    n = len(samples)
    X = np.zeros((n, D_IN), dtype=np.float32)
    y_true = np.zeros(n, dtype=np.float32)

    for i, smp in enumerate(samples):
        e_s = np.zeros(NUM_STATES, dtype=np.float32)
        e_s[smp.state_id] = 1.0
        X[i, :NUM_STATES] = model.Q_state @ e_s
        X[i, NUM_STATES + smp.input_class] = 1.0
        X[i, NUM_STATES + NUM_CLASSES + 0] = float(smp.margin)
        X[i, NUM_STATES + NUM_CLASSES + 1] = float(smp.exposure)
        X[i, NUM_STATES + NUM_CLASSES + 2] = float(1.0 if smp.ngram_hit else 0.0)
        y_true[i] = float(1.0 if smp.true_flip else 0.0)

    # Forward through frozen W1/W2 to obtain exact hidden representation H2 [n, D_H2]
    H1 = np.maximum(0.0, X @ model.W1.T + model.b1[None, :])
    H2 = np.maximum(0.0, H1 @ model.W2.T + model.b2[None, :])

    w_init = model.W3[NUM_STATES].copy().astype(np.float64)
    b_init = float(model.b3[NUM_STATES])

    def _eval_metrics(w_vec: np.ndarray, b_val: float) -> dict[str, float]:
        logits = H2.astype(np.float64) @ w_vec + b_val
        pred = (logits > 0.0).astype(np.float64)
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        fn = float(np.sum((pred == 0) & (y_true == 1)))
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
        trig_rate = float(np.mean(pred))
        return {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "trigger_rate": round(trig_rate, 4),
            "fp_count": int(fp),
            "fn_count": int(fn),
        }

    before = _eval_metrics(w_init, b_init)

    # Adam optimizer on HARQ row (W3[NUM_STATES], b3[NUM_STATES]) with anchor regularization
    w = w_init.copy()
    b = b_init
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = 0.0
    vb = 0.0
    y64 = y_true.astype(np.float64)
    h64 = H2.astype(np.float64)
    sample_w = np.where(y64 > 0.5, pos_weight, 1.0)

    for step in range(1, epochs + 1):
        logits = h64 @ w + b
        probs = _sigmoid(logits)
        # Weighted BCE gradient
        d_logit = sample_w * (probs - y64) / float(n)
        gw = h64.T @ d_logit + l2_anchor * (w - w_init)
        gb = float(np.sum(d_logit)) + l2_anchor * (b - b_init)

        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * (gw * gw)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb * gb)

        mw_hat = mw / (1.0 - 0.9**step)
        vw_hat = vw / (1.0 - 0.999**step)
        mb_hat = mb / (1.0 - 0.9**step)
        vb_hat = vb / (1.0 - 0.999**step)

        w -= lr * mw_hat / (np.sqrt(vw_hat) + 1e-8)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    after = _eval_metrics(w, b)

    W3_new = model.W3.copy()
    b3_new = model.b3.copy()
    W3_new[NUM_STATES] = w.astype(np.float32)
    b3_new[NUM_STATES] = np.float32(b)

    updated = CompiledMatrixAutomaton(
        W1=model.W1.copy(),
        b1=model.b1.copy(),
        W2=model.W2.copy(),
        b2=model.b2.copy(),
        W3=W3_new,
        b3=b3_new,
        s0_rot=model.s0_rot.copy(),
        Q_state=model.Q_state.copy(),
        metadata={
            **model.metadata,
            "sleep_adapted": True,
            "sleep_samples": n,
            "sleep_before": before,
            "sleep_after": after,
        },
    )
    return updated, {"before": before, "after": after}
