"""kisn-matrix-automaton: Exact Product-Automaton -> Dense Orthogonal Matrix Compiler (GPU & FPGA)."""

from .automaton_spec import (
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
)
from .sleep_trainer import SleepSample, sleep_phase_finetune

__all__ = [
    "CLASS_NAMES",
    "CompiledMatrixAutomaton",
    "D_H1",
    "D_H2",
    "D_IN",
    "D_OUT",
    "HarqThresholds",
    "NUM_CLASSES",
    "NUM_ROUTER_DOMAINS",
    "NUM_STATES",
    "STATE_NAMES",
    "SleepSample",
    "compile_product_automaton_to_matrices",
    "reference_automaton_step",
    "sleep_phase_finetune",
]
