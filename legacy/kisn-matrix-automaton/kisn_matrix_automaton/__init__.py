"""kisn-matrix-automaton: KMA-DSL -> Exact Dense Orthogonal Matrix Compiler (GPU & FPGA)."""

from .automaton_spec import (
    AutomatonStepResult,
    CLASS_NAMES,
    HarqThresholds,
    NUM_CLASSES,
    NUM_ROUTER_DOMAINS,
    NUM_STATES,
    STATE_NAMES,
    reference_automaton_step,
)
from .compiler import (
    CompiledMatrixAutomaton,
    D_H1,
    D_H2,
    D_IN,
    D_OUT,
    compile_product_automaton_to_matrices,
    compile_spec_to_matrices,
    verify_compiled_equivalence,
)
from .dsl import (
    AutomatonSpec,
    KmaSyntaxError,
    default_ecc_ktr4_spec,
    format_spec_as_kma,
    load_kma_file,
    parse_kma_source,
)
from .sleep_trainer import SleepSample, sleep_phase_finetune

__all__ = [
    "AutomatonSpec",
    "AutomatonStepResult",
    "CLASS_NAMES",
    "CompiledMatrixAutomaton",
    "D_H1",
    "D_H2",
    "D_IN",
    "D_OUT",
    "HarqThresholds",
    "KmaSyntaxError",
    "NUM_CLASSES",
    "NUM_ROUTER_DOMAINS",
    "NUM_STATES",
    "STATE_NAMES",
    "SleepSample",
    "compile_product_automaton_to_matrices",
    "compile_spec_to_matrices",
    "default_ecc_ktr4_spec",
    "format_spec_as_kma",
    "load_kma_file",
    "parse_kma_source",
    "reference_automaton_step",
    "sleep_phase_finetune",
    "verify_compiled_equivalence",
]
