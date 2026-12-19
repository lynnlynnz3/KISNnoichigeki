"""KMA-DSL: Human- and AI-Readable Automaton Description Language (.kma) Parser.

Lets humans and LLMs author, diff, and review finite-state Product Automata +
HARQ gating policies + MoE router domain biases in a concise declarative text
format (`.kma`), which `kmac` then compiles into a portable, branchless dense
neural weight binary (`.kmab` / `.npz` / `.safetensors` / FPGA Q8.8 `.mem`).

Example `.kma` source:
    automaton mini_guard {
      states:  [PROSE, CODE, MATH]
      initial: PROSE
      inputs:  [TEXT, TICK, DIGIT]
      routers: [r_prose, r_code, r_math]

      transitions:
        * + * -> self
        PROSE + TICK  -> CODE
        CODE  + TICK  -> PROSE
        PROSE + DIGIT -> MATH
        MATH  + TEXT  -> PROSE

      harq_gate:
        hard_margin default = 0.35
        hard_margin states(CODE, MATH) = 0.65
        hard_margin inputs(DIGIT) = 0.65
        soft_margin = 0.95 when exposure >= 0.45
        ngram_margin = 1.35

      router_bias:
        PROSE -> r_prose=0.25
        CODE  -> r_code=0.50
        MATH  -> r_math=0.50
    }
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .automaton_spec import (
    AutomatonStepResult,
    CLASS_NAMES,
    HarqThresholds,
    ROUTER_BIAS_BY_STATE,
    STATE_NAMES,
    STRICT_STATES,
    TRANSITION_TABLE,
)


class KmaSyntaxError(ValueError):
    """Raised when a `.kma` description file contains invalid syntax or unknown symbols."""


@dataclass(frozen=True)
class AutomatonSpec:
    """Validated, size-independent Product Automaton + HARQ + Router-Bias specification."""

    name: str
    states: tuple[str, ...]
    initial_state: int
    inputs: tuple[str, ...]
    routers: tuple[str, ...]
    transitions: tuple[tuple[int, ...], ...]         # [num_states][num_inputs] -> next_state
    state_hard_margins: tuple[float, ...]            # [num_states] hard margin threshold
    input_hard_margins: tuple[float, ...]            # [num_inputs] optional input hard margin override
    soft_margin: float
    exposure_thresh: float
    ngram_margin: float
    router_bias: tuple[tuple[float, ...], ...]       # [num_states][num_routers]

    @property
    def num_states(self) -> int:
        return len(self.states)

    @property
    def num_inputs(self) -> int:
        return len(self.inputs)

    @property
    def num_routers(self) -> int:
        return len(self.routers)

    def state_index(self, name: str) -> int:
        try:
            return self.states.index(name)
        except ValueError as exc:
            raise KmaSyntaxError(f"Unknown state '{name}'. Valid states: {list(self.states)}") from exc

    def input_index(self, name: str) -> int:
        try:
            return self.inputs.index(name)
        except ValueError as exc:
            raise KmaSyntaxError(f"Unknown input '{name}'. Valid inputs: {list(self.inputs)}") from exc

    def step_reference(
        self,
        cur_state: int,
        input_class: int,
        margin: float,
        exposure: float,
        ngram_hit: int,
    ) -> AutomatonStepResult:
        """Exact ground-truth semantics for this specification (reference oracle for Gate-1)."""
        nxt = self.transitions[cur_state][input_class]
        tau_hard = max(self.state_hard_margins[cur_state], self.input_hard_margins[input_class])
        trig_hard = margin < tau_hard
        trig_soft = (margin < self.soft_margin) and (exposure >= self.exposure_thresh)
        trig_ngram = (ngram_hit != 0) and (margin < self.ngram_margin)
        rb = self.router_bias[nxt]
        return AutomatonStepResult(
            next_state=nxt,
            harq_trigger=(trig_hard or trig_soft or trig_ngram),
            router_bias=rb,  # type: ignore[arg-type]
        )

    def distinct_hard_margin_tiers(self) -> tuple[float, list[tuple[float, list[int], list[int]]]]:
        """Decompose arbitrary per-state/per-input hard margins into exact monotonic OR tiers.

        Because `max(tau_s[q], tau_c[c]) >= tau_k` iff `(tau_s[q] >= tau_k) OR (tau_c[c] >= tau_k)`,
        any set of per-state and per-input thresholds decomposes without combinatorial blow-up into:
          - base floor `tau_min = min(state_hard_margins)` (always active)
          - one OR-tier `(tau_k, states_ge_k, inputs_ge_k)` per distinct threshold `tau_k > tau_min`.
        """
        tau_min = min(self.state_hard_margins)
        all_levels = sorted(
            {t for t in (*self.state_hard_margins, *self.input_hard_margins) if t > tau_min + 1e-9}
        )
        tiers: list[tuple[float, list[int], list[int]]] = []
        for tau_k in all_levels:
            st_ids = [q for q, t in enumerate(self.state_hard_margins) if t >= tau_k - 1e-9]
            in_ids = [c for c, t in enumerate(self.input_hard_margins) if t >= tau_k - 1e-9]
            tiers.append((tau_k, st_ids, in_ids))
        return tau_min, tiers


def default_ecc_ktr4_spec(th: HarqThresholds = HarqThresholds()) -> AutomatonSpec:
    """Return the built-in 8-state x 6-input ECC-KTR4 Product Automaton as an `AutomatonSpec`."""
    state_hard = tuple(
        th.margin_hard_strict if q in STRICT_STATES else th.margin_hard_prose
        for q in range(len(STATE_NAMES))
    )
    input_hard = tuple(
        th.margin_hard_strict if c in (2, 4, 5) else 0.0
        for c in range(len(CLASS_NAMES))
    )
    return AutomatonSpec(
        name="ecc_ktr4_default",
        states=tuple(STATE_NAMES),
        initial_state=0,
        inputs=tuple(CLASS_NAMES),
        routers=("prose", "code", "math", "entity"),
        transitions=tuple(tuple(row) for row in TRANSITION_TABLE),
        state_hard_margins=state_hard,
        input_hard_margins=input_hard,
        soft_margin=th.margin_soft,
        exposure_thresh=th.exposure_thresh,
        ngram_margin=th.margin_ngram,
        router_bias=tuple(tuple(row) for row in ROUTER_BIAS_BY_STATE),
    )


def _strip_comment(line: str) -> str:
    """Strip `#` or `//` end-of-line comments cleanly."""
    for marker in ("#", "//"):
        idx = line.find(marker)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _parse_bracket_list(raw: str, lineno: int, field: str) -> list[str]:
    m = re.fullmatch(r"\[(.*)\]", raw.strip())
    if not m:
        raise KmaSyntaxError(f"Line {lineno}: `{field}:` expects a bracketed list `[A, B, ...]`")
    inner = m.group(1).strip()
    if not inner:
        return []
    items = [tok.strip() for tok in inner.split(",")]
    for item in items:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item):
            raise KmaSyntaxError(f"Line {lineno}: invalid identifier '{item}' in `{field}`")
    if len(set(items)) != len(items):
        raise KmaSyntaxError(f"Line {lineno}: duplicate identifier in `{field}`: {items}")
    return items


def _resolve_selector(expr: str, valid_names: Sequence[str], lineno: int, kind: str) -> list[int]:
    """Resolve `*` or `A | B | C` into a list of integer indices."""
    expr = expr.strip()
    if expr == "*":
        return list(range(len(valid_names)))
    indices: list[int] = []
    for part in expr.split("|"):
        tok = part.strip()
        if tok not in valid_names:
            raise KmaSyntaxError(
                f"Line {lineno}: unknown {kind} '{tok}'. Valid {kind}s: {list(valid_names)}"
            )
        indices.append(valid_names.index(tok))
    return indices


def parse_kma_source(source: str) -> AutomatonSpec:
    """Parse a `.kma` automaton description string into a validated `AutomatonSpec`."""
    raw_lines = source.splitlines()
    # Extract header: `automaton <name> {` ... closing `}`
    cleaned: list[tuple[int, str]] = []
    for lineno, raw in enumerate(raw_lines, start=1):
        line = _strip_comment(raw)
        if line:
            cleaned.append((lineno, line))

    if not cleaned:
        raise KmaSyntaxError("Empty .kma source")

    first_lineno, first_line = cleaned[0]
    hdr = re.fullmatch(r"automaton\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", first_line)
    if not hdr:
        raise KmaSyntaxError(
            f"Line {first_lineno}: expected `automaton <name> {{`, got `{first_line}`"
        )
    name = hdr.group(1)

    last_lineno, last_line = cleaned[-1]
    if last_line != "}":
        raise KmaSyntaxError(f"Line {last_lineno}: expected closing `}}` at end of automaton block")

    body = cleaned[1:-1]

    states: list[str] | None = None
    initial_name: str | None = None
    inputs: list[str] | None = None
    routers: list[str] = []

    transition_rules: list[tuple[int, str]] = []
    harq_rules: list[tuple[int, str]] = []
    bias_rules: list[tuple[int, str]] = []

    section: str | None = None
    for lineno, line in body:
        if line in ("transitions:", "harq_gate:", "router_bias:"):
            section = line[:-1]
            continue

        if section is None:
            if line.startswith("states:"):
                states = _parse_bracket_list(line[len("states:") :], lineno, "states")
            elif line.startswith("initial:"):
                initial_name = line[len("initial:") :].strip()
            elif line.startswith("inputs:"):
                inputs = _parse_bracket_list(line[len("inputs:") :], lineno, "inputs")
            elif line.startswith("routers:"):
                routers = _parse_bracket_list(line[len("routers:") :], lineno, "routers")
            else:
                raise KmaSyntaxError(f"Line {lineno}: unexpected top-level directive `{line}`")
        elif section == "transitions":
            transition_rules.append((lineno, line))
        elif section == "harq_gate":
            harq_rules.append((lineno, line))
        elif section == "router_bias":
            bias_rules.append((lineno, line))

    if not states or len(states) < 2:
        raise KmaSyntaxError("`states:` must declare at least 2 states")
    if not inputs or len(inputs) < 1:
        raise KmaSyntaxError("`inputs:` must declare at least 1 input class")

    if initial_name is None:
        initial_state = 0
    else:
        if initial_name not in states:
            raise KmaSyntaxError(f"Unknown `initial:` state '{initial_name}'. Valid: {states}")
        initial_state = states.index(initial_name)

    num_s = len(states)
    num_c = len(inputs)
    num_r = len(routers)

    # Default transitions: self-loop on every (state, input) unless overridden
    trans = [[q for _ in range(num_c)] for q in range(num_s)]
    for lineno, line in transition_rules:
        m = re.fullmatch(r"(.+?)\+(.+?)->(.+)", line)
        if not m:
            raise KmaSyntaxError(
                f"Line {lineno}: invalid transition rule `{line}` "
                "(expected `<state_expr> + <input_expr> -> <target_state|self>`)"
            )
        s_expr, c_expr, dst_raw = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        s_ids = _resolve_selector(s_expr, states, lineno, "state")
        c_ids = _resolve_selector(c_expr, inputs, lineno, "input")
        if dst_raw == "self":
            for q in s_ids:
                for c in c_ids:
                    trans[q][c] = q
        else:
            if dst_raw not in states:
                raise KmaSyntaxError(f"Line {lineno}: unknown target state '{dst_raw}'")
            dst_idx = states.index(dst_raw)
            for q in s_ids:
                for c in c_ids:
                    trans[q][c] = dst_idx

    # HARQ gate defaults
    default_hard = 0.35
    state_hard_overrides: dict[int, float] = {}
    input_hard = [0.0 for _ in range(num_c)]
    soft_margin = 0.95
    exposure_thresh = 0.45
    ngram_margin = 1.35

    for lineno, line in harq_rules:
        m_def = re.fullmatch(r"hard_margin\s+default\s*=\s*([0-9]+(?:\.[0-9]+)?)", line)
        m_st = re.fullmatch(
            r"hard_margin\s+states\(([^)]+)\)\s*=\s*([0-9]+(?:\.[0-9]+)?)", line
        )
        m_in = re.fullmatch(
            r"hard_margin\s+inputs\(([^)]+)\)\s*=\s*([0-9]+(?:\.[0-9]+)?)", line
        )
        m_soft = re.fullmatch(
            r"soft_margin\s*=\s*([0-9]+(?:\.[0-9]+)?)\s+when\s+exposure\s*>=\s*([0-9]+(?:\.[0-9]+)?)",
            line,
        )
        m_ng = re.fullmatch(r"ngram_margin\s*=\s*([0-9]+(?:\.[0-9]+)?)", line)

        if m_def:
            default_hard = float(m_def.group(1))
        elif m_st:
            val = float(m_st.group(2))
            for tok in [t.strip() for t in m_st.group(1).split(",")]:
                if tok not in states:
                    raise KmaSyntaxError(f"Line {lineno}: unknown state '{tok}' in `hard_margin`")
                state_hard_overrides[states.index(tok)] = val
        elif m_in:
            val = float(m_in.group(2))
            for tok in [t.strip() for t in m_in.group(1).split(",")]:
                if tok not in inputs:
                    raise KmaSyntaxError(f"Line {lineno}: unknown input '{tok}' in `hard_margin`")
                input_hard[inputs.index(tok)] = val
        elif m_soft:
            soft_margin = float(m_soft.group(1))
            exposure_thresh = float(m_soft.group(2))
        elif m_ng:
            ngram_margin = float(m_ng.group(1))
        else:
            raise KmaSyntaxError(f"Line {lineno}: invalid `harq_gate` directive `{line}`")

    state_hard = [state_hard_overrides.get(q, default_hard) for q in range(num_s)]

    # Router domain biases
    rb = [[0.0 for _ in range(num_r)] for _ in range(num_s)]
    for lineno, line in bias_rules:
        m = re.fullmatch(r"(.+?)->(.+)", line)
        if not m:
            raise KmaSyntaxError(
                f"Line {lineno}: invalid `router_bias` rule `{line}` "
                "(expected `<state_expr> -> channel=val, ...`)"
            )
        s_ids = _resolve_selector(m.group(1).strip(), states, lineno, "state")
        assigns = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if not assigns:
            raise KmaSyntaxError(f"Line {lineno}: empty router bias assignment")
        for assign in assigns:
            am = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)", assign)
            if not am:
                raise KmaSyntaxError(f"Line {lineno}: invalid bias term `{assign}`")
            ch_name, val = am.group(1), float(am.group(2))
            if ch_name not in routers:
                raise KmaSyntaxError(
                    f"Line {lineno}: unknown router channel '{ch_name}'. Valid: {routers}"
                )
            ch_idx = routers.index(ch_name)
            for q in s_ids:
                rb[q][ch_idx] = val

    return AutomatonSpec(
        name=name,
        states=tuple(states),
        initial_state=initial_state,
        inputs=tuple(inputs),
        routers=tuple(routers),
        transitions=tuple(tuple(row) for row in trans),
        state_hard_margins=tuple(state_hard),
        input_hard_margins=tuple(input_hard),
        soft_margin=soft_margin,
        exposure_thresh=exposure_thresh,
        ngram_margin=ngram_margin,
        router_bias=tuple(tuple(row) for row in rb),
    )


def load_kma_file(path: str | Path) -> AutomatonSpec:
    """Read and parse a `.kma` source file from disk."""
    p = Path(path)
    return parse_kma_source(p.read_text(encoding="utf-8"))


def format_spec_as_kma(spec: AutomatonSpec) -> str:
    """Format any `AutomatonSpec` back into clean, human-readable `.kma` source text."""
    lines: list[str] = [
        f"# Auto-formatted KMA-DSL source for `{spec.name}`",
        f"automaton {spec.name} {{",
        f"  states:  [{', '.join(spec.states)}]",
        f"  initial: {spec.states[spec.initial_state]}",
        f"  inputs:  [{', '.join(spec.inputs)}]",
        f"  routers: [{', '.join(spec.routers)}]",
        "",
        "  transitions:",
    ]
    for q, s_name in enumerate(spec.states):
        for c, c_name in enumerate(spec.inputs):
            dst = spec.transitions[q][c]
            dst_str = "self" if dst == q else spec.states[dst]
            lines.append(f"    {s_name} + {c_name} -> {dst_str}")

    tau_min, tiers = spec.distinct_hard_margin_tiers()
    lines.extend([
        "",
        "  harq_gate:",
        f"    hard_margin default = {tau_min:.4g}",
    ])
    # Emit exact per-level assignments for states & inputs > tau_min
    by_state_val: dict[float, list[str]] = {}
    for q, val in enumerate(spec.state_hard_margins):
        if val > tau_min + 1e-9:
            by_state_val.setdefault(val, []).append(spec.states[q])
    for val, s_list in sorted(by_state_val.items()):
        lines.append(f"    hard_margin states({', '.join(s_list)}) = {val:.4g}")

    by_in_val: dict[float, list[str]] = {}
    for c, val in enumerate(spec.input_hard_margins):
        if val > tau_min + 1e-9:
            by_in_val.setdefault(val, []).append(spec.inputs[c])
    for val, c_list in sorted(by_in_val.items()):
        lines.append(f"    hard_margin inputs({', '.join(c_list)}) = {val:.4g}")

    lines.append(
        f"    soft_margin = {spec.soft_margin:.4g} when exposure >= {spec.exposure_thresh:.4g}"
    )
    lines.append(f"    ngram_margin = {spec.ngram_margin:.4g}")

    if spec.num_routers > 0:
        lines.extend(["", "  router_bias:"])
        for q, s_name in enumerate(spec.states):
            terms = [
                f"{spec.routers[r]}={spec.router_bias[q][r]:.4g}"
                for r in range(spec.num_routers)
                if abs(spec.router_bias[q][r]) > 1e-9
            ]
            if terms:
                lines.append(f"    {s_name} -> {', '.join(terms)}")

    lines.append("}")
    return "\n".join(lines) + "\n"
