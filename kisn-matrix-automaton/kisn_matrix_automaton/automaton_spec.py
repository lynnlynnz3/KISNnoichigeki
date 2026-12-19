"""Reference ECC-KTR4 Product Automaton Specification (Ground Truth for Exact Matrix Compilation).

Combines:
  - 8 deterministic context/syntax states (PROSE, CODE_FENCE_1/2, CODE_BLOCK,
    CODE_CLOSE_1/2, MATH_NUMERIC, ECHO_WARN)
  - 6 input token classes (NORMAL, BACKTICK, DIGIT_MATH, NEWLINE_PUNCT, REPEAT, ENTITY)
  - 3 continuous telemetry inputs (logit margin Delta_t, low-bit exposure E_t, 2-gram hit n_t)
  - Outputs:
      * next_state in {0..7}
      * harq_trigger in {0, 1}
      * 4-channel MoE router domain bias [prose, code, math, entity]
"""

from __future__ import annotations

from dataclasses import dataclass

NUM_STATES = 8
NUM_CLASSES = 6
NUM_ROUTER_DOMAINS = 4

STATE_NAMES = [
    "PROSE",          # 0
    "CODE_FENCE_1",   # 1
    "CODE_FENCE_2",   # 2
    "CODE_BLOCK",     # 3
    "CODE_CLOSE_1",   # 4
    "CODE_CLOSE_2",   # 5
    "MATH_NUMERIC",   # 6
    "ECHO_WARN",      # 7
]

CLASS_NAMES = [
    "NORMAL_TEXT",    # 0
    "BACKTICK",       # 1
    "DIGIT_MATH",     # 2
    "NEWLINE_PUNCT",  # 3
    "REPEAT_TOKEN",   # 4
    "CLINICAL_ENTITY",# 5
]

# Strict states require higher top-1/top-2 logit margin before trusting low-bit KTR3/V8MB
STRICT_STATES = {3, 6, 7}  # CODE_BLOCK, MATH_NUMERIC, ECHO_WARN

# Deterministic transition table: TRANSITION[cur_state][input_class] -> next_state
TRANSITION_TABLE: list[list[int]] = [
    # NORMAL, BACKTICK, DIGIT_MATH, NEWLINE_PUNCT, REPEAT, ENTITY
    [0, 1, 6, 0, 7, 0],  # 0: PROSE
    [0, 2, 6, 0, 7, 0],  # 1: CODE_FENCE_1
    [0, 3, 6, 0, 7, 0],  # 2: CODE_FENCE_2 -> ``` opens CODE_BLOCK
    [3, 4, 3, 3, 7, 3],  # 3: CODE_BLOCK
    [3, 5, 3, 3, 7, 3],  # 4: CODE_CLOSE_1
    [3, 0, 3, 3, 7, 3],  # 5: CODE_CLOSE_2 -> ``` closes back to PROSE
    [6, 1, 6, 0, 7, 6],  # 6: MATH_NUMERIC -> newline/punct returns to PROSE
    [0, 1, 6, 0, 7, 0],  # 7: ECHO_WARN -> non-repeat recovers
]

# 4-channel MoE router domain bias vector per next_state: [prose, code, math, entity]
ROUTER_BIAS_BY_STATE: list[list[float]] = [
    [0.25, 0.00, 0.00, 0.05],  # 0: PROSE
    [0.10, 0.15, 0.00, 0.00],  # 1: CODE_FENCE_1
    [0.00, 0.25, 0.00, 0.00],  # 2: CODE_FENCE_2
    [0.00, 0.50, 0.10, 0.00],  # 3: CODE_BLOCK
    [0.05, 0.35, 0.05, 0.00],  # 4: CODE_CLOSE_1
    [0.15, 0.20, 0.00, 0.00],  # 5: CODE_CLOSE_2
    [0.00, 0.10, 0.50, 0.05],  # 6: MATH_NUMERIC
    [0.10, 0.10, 0.10, 0.20],  # 7: ECHO_WARN
]


@dataclass(frozen=True)
class HarqThresholds:
    margin_hard_prose: float = 0.35
    margin_hard_strict: float = 0.65
    margin_soft: float = 0.95
    exposure_thresh: float = 0.45
    margin_ngram: float = 1.35


@dataclass(frozen=True)
class AutomatonStepResult:
    next_state: int
    harq_trigger: bool
    router_bias: tuple[float, float, float, float]


def reference_automaton_step(
    cur_state: int,
    input_class: int,
    margin: float,
    exposure: float,
    ngram_hit: int,
    th: HarqThresholds = HarqThresholds(),
) -> AutomatonStepResult:
    """Exact ground-truth reference step (human-readable if/else specification)."""
    nxt = TRANSITION_TABLE[cur_state][input_class]
    is_strict = cur_state in STRICT_STATES or input_class in (2, 4, 5)
    tau_hard = th.margin_hard_strict if is_strict else th.margin_hard_prose

    trig_hard = margin < tau_hard
    trig_soft = (margin < th.margin_soft) and (exposure >= th.exposure_thresh)
    trig_ngram = (ngram_hit != 0) and (margin < th.margin_ngram)
    trigger = trig_hard or trig_soft or trig_ngram

    rb = ROUTER_BIAS_BY_STATE[nxt]
    return AutomatonStepResult(
        next_state=nxt,
        harq_trigger=trigger,
        router_bias=(rb[0], rb[1], rb[2], rb[3]),
    )
