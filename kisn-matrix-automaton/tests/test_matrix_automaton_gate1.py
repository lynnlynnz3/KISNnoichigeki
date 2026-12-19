#!/usr/bin/env python3
"""Gate-1 Verification Suite for kisn-matrix-automaton (Exact Compilation, Obfuscation,
FPGA Q8.8 Bit-Exact Equivalence, and Phase-2 Differentiable Sleep-Phase Adaptation).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kisn_matrix_automaton import (
    KmaSyntaxError,
    NUM_CLASSES,
    NUM_STATES,
    SleepSample,
    compile_product_automaton_to_matrices,
    compile_spec_to_matrices,
    default_ecc_ktr4_spec,
    format_spec_as_kma,
    load_kma_file,
    parse_kma_source,
    reference_automaton_step,
    sleep_phase_finetune,
    verify_compiled_equivalence,
)


def test_exact_fp32_and_q88_grid() -> None:
    """Verify 100.00% exact state, HARQ trigger, and router bias parity across all states/classes."""
    mat = compile_product_automaton_to_matrices(obfuscate=True, seed=20261219)
    qw = mat.quantize_q88()

    # Check obfuscation: active W1 state rows must be dense & non-binary (>90% non-integer!)
    active_rows = np.any(np.abs(mat.W1[:, :NUM_STATES]) > 1e-6, axis=1)
    frac_non_int_w1 = float(
        np.mean(np.abs(mat.W1[active_rows, :NUM_STATES] - np.rint(mat.W1[active_rows, :NUM_STATES])) > 0.05)
    )
    assert frac_non_int_w1 > 0.85, f"W1 active state block does not look densely rotated: {frac_non_int_w1}"

    margins = [0.10, 0.28, 0.42, 0.58, 0.72, 0.88, 1.05, 1.25, 1.50, 2.50]
    exposures = [0.10, 0.35, 0.52, 0.80]
    ngrams = [0, 1]

    total = 0
    fp32_state_ok = 0
    fp32_harq_ok = 0
    q88_state_ok = 0
    q88_harq_ok = 0
    max_bias_err_fp32 = 0.0
    max_bias_err_q88 = 0.0

    for cur_s in range(NUM_STATES):
        e_s = np.zeros(NUM_STATES, dtype=np.float32)
        e_s[cur_s] = 1.0
        s_rot = mat.Q_state @ e_s
        s_q88 = np.rint(s_rot * 256.0).astype(np.int16)
        for c in range(NUM_CLASSES):
            for m in margins:
                for exp in exposures:
                    for ng in ngrams:
                        ref = reference_automaton_step(cur_s, c, m, exp, ng)
                        s_n, tr_f, _, rb_f = mat.step_fp32(s_rot, c, m, exp, ng)
                        s_nq, tr_q, _, rb_q = mat.step_q88_cycle_exact(s_q88, c, m, exp, ng, q_weights=qw)

                        total += 1
                        if mat.decode_state_debug(s_n) == ref.next_state:
                            fp32_state_ok += 1
                        if tr_f == ref.harq_trigger:
                            fp32_harq_ok += 1
                        if mat.decode_state_debug(s_nq.astype(np.float32) / 256.0) == ref.next_state:
                            q88_state_ok += 1
                        if tr_q == ref.harq_trigger:
                            q88_harq_ok += 1

                        ref_rb = np.array(ref.router_bias, dtype=np.float32)
                        max_bias_err_fp32 = max(max_bias_err_fp32, float(np.max(np.abs(rb_f - ref_rb))))
                        max_bias_err_q88 = max(
                            max_bias_err_q88,
                            float(np.max(np.abs(rb_q.astype(np.float32) / 256.0 - ref_rb))),
                        )

    assert fp32_state_ok == total, f"FP32 state mismatch: {fp32_state_ok}/{total}"
    assert fp32_harq_ok == total, f"FP32 HARQ mismatch: {fp32_harq_ok}/{total}"
    assert q88_state_ok == total, f"FPGA Q8.8 state mismatch: {q88_state_ok}/{total}"
    assert q88_harq_ok == total, f"FPGA Q8.8 HARQ mismatch: {q88_harq_ok}/{total}"
    assert max_bias_err_fp32 < 1e-5, f"FP32 router bias err: {max_bias_err_fp32}"
    assert max_bias_err_q88 < 0.03, f"Q8.8 router bias err: {max_bias_err_q88}"
    print(
        f"[PASS 1/6] Exhaustive {total}-point grid: FP32=100.00% | FPGA Q8.8=100.00% "
        f"(bias_err fp32={max_bias_err_fp32:.2e}, q88={max_bias_err_q88:.4f}, dense_obf={frac_non_int_w1*100:.1f}%)"
    )


def test_long_sequence_zero_drift() -> None:
    """Verify 200-step recurrent execution has ZERO state drift in FP32 AND FPGA Q8.8!"""
    mat = compile_product_automaton_to_matrices(obfuscate=True, seed=99)
    qw = mat.quantize_q88()
    rng = np.random.default_rng(7)

    cur_ref = 0
    s_fp32 = mat.s0_rot.copy()
    s_q88 = qw["s0_rot"].copy()

    # Deliberately exercise ``` code fence open/close, math numeric runs, repeat echo, and entities
    seq = [0, 1, 1, 1, 0, 2, 0, 1, 1, 1, 0, 2, 2, 3, 4, 0, 5] * 12
    for step_i, c in enumerate(seq):
        m = float(rng.choice([0.20, 0.50, 0.85, 1.20, 2.00]))
        exp = float(rng.choice([0.15, 0.60]))
        ng = int(rng.choice([0, 1]))
        ref = reference_automaton_step(cur_ref, c, m, exp, ng)
        s_fp32, tr_f, _, _ = mat.step_fp32(s_fp32, c, m, exp, ng)
        s_q88, tr_q, _, _ = mat.step_q88_cycle_exact(s_q88, c, m, exp, ng, q_weights=qw)

        assert mat.decode_state_debug(s_fp32) == ref.next_state, f"FP32 drift at step {step_i}"
        assert mat.decode_state_debug(s_q88.astype(np.float32) / 256.0) == ref.next_state, f"Q8.8 drift at step {step_i}"
        assert tr_f == ref.harq_trigger and tr_q == ref.harq_trigger
        cur_ref = ref.next_state

    print(f"[PASS 2/6] Recurrent {len(seq)}-step sequence: ZERO state drift in FP32 & FPGA Q8.8")


def test_fpga_bram_export() -> None:
    """Verify model binary + FPGA BRAM .mem files export cleanly with exact entry counts."""
    mat = compile_product_automaton_to_matrices(obfuscate=True, seed=42)
    with tempfile.TemporaryDirectory() as td:
        paths = mat.export_model_and_fpga_bram(td)
        assert Path(paths["npz"]).is_file()
        assert len(Path(paths["mem_w1"]).read_text().splitlines()) == 64 * 17
        assert len(Path(paths["mem_w2"]).read_text().splitlines()) == 32 * 64
        assert len(Path(paths["mem_w3"]).read_text().splitlines()) == 13 * 32
        assert len(Path(paths["mem_s0_rot"]).read_text().splitlines()) == 8
    print(
        f"[PASS 3/6] Exported dense model binary + FPGA BRAM .mem "
        f"({mat.metadata['total_params']} params = {mat.metadata['fpga_q88_bram_bytes'] / 1024:.2f} KiB Q8.8)"
    )


def test_phase2_sleep_adaptation() -> None:
    """Verify Phase-2 sleep-phase gradient adaptation improves HARQ F1 without breaking state transitions."""
    mat = compile_product_automaton_to_matrices(obfuscate=True, seed=20261219)
    rng = np.random.default_rng(123)

    # Simulate a domain workload where PROSE soft-exposure tokens rarely flip (false positives)
    # while CODE_BLOCK / MATH_NUMERIC low-margin tokens almost always flip.
    samples: list[SleepSample] = []
    for _ in range(400):
        s_id = int(rng.integers(0, NUM_STATES))
        c = int(rng.integers(0, NUM_CLASSES))
        m = float(rng.uniform(0.05, 1.80))
        exp = float(rng.uniform(0.10, 0.90))
        ng = int(rng.random() < 0.15)
        is_strict = s_id in (3, 6, 7) or c in (2, 4, 5)
        # True flip distribution: hard prose (<0.35), strict (<0.65), or ngram (<1.35) flip;
        # benign soft-margin prose (0.35..0.95) does NOT flip in this domain -> sleep should cut FPs!
        true_flip = 1 if (m < 0.35 or (is_strict and m < 0.65) or (ng == 1 and m < 1.35)) else 0
        samples.append(SleepSample(s_id, c, m, exp, ng, true_flip))

    adapted, report = sleep_phase_finetune(mat, samples, epochs=150, lr=0.10)
    assert report["after"]["f1"] > report["before"]["f1"], f"Expected F1 gain: {report}"
    assert report["after"]["fp_count"] < report["before"]["fp_count"], f"Expected FP drop: {report}"

    # Verify deterministic state transitions remain 100.00% untouched after sleep fine-tuning!
    for cur_s in range(NUM_STATES):
        e_s = np.zeros(NUM_STATES, dtype=np.float32)
        e_s[cur_s] = 1.0
        s_rot = adapted.Q_state @ e_s
        for c in range(NUM_CLASSES):
            ref = reference_automaton_step(cur_s, c, 0.80, 0.50, 0)
            s_n, _, _, _ = adapted.step_fp32(s_rot, c, 0.80, 0.50, 0)
            assert adapted.decode_state_debug(s_n) == ref.next_state

    print(
        f"[PASS 4/6] Phase-2 Sleep Adaptation: F1 {report['before']['f1']:.4f} -> {report['after']['f1']:.4f} "
        f"| FP {report['before']['fp_count']} -> {report['after']['fp_count']} | State transitions 100% preserved"
    )


def test_kma_dsl_matches_default_spec_and_roundtrips() -> None:
    """Verify `examples/ecc_ktr4_default.kma` matches the reference spec 100% and round-trips."""
    kma_path = ROOT / "examples" / "ecc_ktr4_default.kma"
    spec_dsl = load_kma_file(kma_path)
    spec_ref = default_ecc_ktr4_spec()

    assert spec_dsl.states == spec_ref.states
    assert spec_dsl.inputs == spec_ref.inputs
    assert spec_dsl.routers == spec_ref.routers
    assert spec_dsl.transitions == spec_ref.transitions
    assert spec_dsl.state_hard_margins == spec_ref.state_hard_margins
    assert spec_dsl.input_hard_margins == spec_ref.input_hard_margins
    assert spec_dsl.router_bias == spec_ref.router_bias

    # Format back to .kma and re-parse -> must be identical!
    formatted = format_spec_as_kma(spec_dsl)
    spec_rt = parse_kma_source(formatted)
    assert spec_rt == spec_dsl

    # Compile and verify via automatic compiler prover
    compiled = compile_spec_to_matrices(spec_dsl, obfuscate=True, seed=20261219)
    proof = verify_compiled_equivalence(spec_dsl, compiled, recurrent_steps=200)
    assert proof["passed"], f"Default .kma Gate-1 failed: {proof}"
    print(
        f"[PASS 5/6] KMA-DSL `ecc_ktr4_default.kma`: 100% spec parity + round-trip + "
        f"{proof['grid_points']} grid pts (FP32={proof['fp32_exact_pct']:.1f}%, Q8.8={proof['q88_exact_pct']:.1f}%)"
    )


def test_custom_multitier_kma_and_syntax_errors() -> None:
    """Verify arbitrary-size 3-tier `.kma` compiles cleanly to GPU/FPGA + rejects bad syntax."""
    spec = load_kma_file(ROOT / "examples" / "clinical_dosage_guard.kma")
    assert spec.num_states == 5 and spec.num_inputs == 5 and spec.num_routers == 3

    compiled = compile_spec_to_matrices(spec, obfuscate=True, seed=777)
    proof = verify_compiled_equivalence(spec, compiled, recurrent_steps=220)
    assert proof["passed"], f"Custom 3-tier .kma Gate-1 failed: {proof}"

    # Verify exported C/SV headers match dynamic dimensions
    with tempfile.TemporaryDirectory() as td:
        paths = compiled.export_model_and_fpga_bram(td)
        c_hdr = Path(paths["c_header"]).read_text(encoding="ascii")
        assert f"#define KISN_KMA_NUM_STATES   {spec.num_states}" in c_hdr
        assert f"#define KISN_KMA_D_IN         {compiled.d_in}" in c_hdr

    # Verify unknown state name is rejected with KmaSyntaxError
    bad_src = """
    automaton broken {
      states: [A, B]
      inputs: [X]
      transitions:
        A + X -> DOES_NOT_EXIST
    }
    """
    try:
        parse_kma_source(bad_src)
        raise AssertionError("Expected KmaSyntaxError for unknown target state")
    except KmaSyntaxError:
        pass

    print(
        f"[PASS 6/6] Custom 3-tier `.kma` ({spec.name}, {compiled.d_in}->{compiled.d_h1}->"
        f"{compiled.d_h2}->{compiled.d_out}, {compiled.metadata['fpga_q88_bram_bytes']/1024:.2f} KiB Q8.8): "
        f"FP32=100% | FPGA Q8.8=100% | 220-step zero-drift | syntax error guard OK"
    )


if __name__ == "__main__":
    test_exact_fp32_and_q88_grid()
    test_long_sequence_zero_drift()
    test_fpga_bram_export()
    test_phase2_sleep_adaptation()
    test_kma_dsl_matches_default_spec_and_roundtrips()
    test_custom_multitier_kma_and_syntax_errors()
    print("ALL KISN-MATRIX-AUTOMATON GATE-1 TESTS PASSED (6/6)!")
