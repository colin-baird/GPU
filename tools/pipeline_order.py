"""Timing-model module order: the layout order and the evaluation order.

`MODULE_ORDER` lists every timing-model module in dataflow order, front
to back: frontend stages first, execution units, the memory subsystem,
the writeback arbiter, and the control-cluster orchestrators last. It is
a layout order, consumed by:

  - `diagram_extract_ast.py` — module render order within and across
    clusters.
  - `lint_timing_naming.py` — the set of known pipeline modules.

`derive_evaluation_order()` reads the order the simulator actually
evaluates in: the `TickStage` stage arrays in
`sim/src/timing/timing_model.cpp` that `tick()` passes to
`evaluate_stage()`, and the member each stage's `evaluate_stage()` case
calls. `lint_timing_naming.py` checks every cross-module `next_*` read
against those real positions (producer evaluates before reader).

`CONTROL_MODULES` are the orchestrator modules (`PanicController`,
`TimingModel`). They sit at the end of `MODULE_ORDER` purely as a
layout sink; they observe arbitrary module state, so the lint exempts
their reads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import comment_strip

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMING_MODEL_CPP = REPO_ROOT / "sim" / "src" / "timing" / "timing_model.cpp"
TIMING_MODEL_H = (REPO_ROOT / "sim" / "include" / "gpu_sim" / "timing"
                  / "timing_model.h")

# Pipeline dataflow order, front to back. Frozen as a tuple so callers
# cannot mutate the shared list; callers that need a list build their own.
MODULE_ORDER: tuple[str, ...] = (
    "FetchStage",
    "DecodeStage",
    "WarpScheduler",
    "Scoreboard",
    "BranchShadowTracker",
    "OperandCollector",
    "ALUUnit",
    "MultiplyUnit",
    "DivideUnit",
    "SfuUnit",
    "LdStUnit",
    "CoalescingUnit",
    "LoadGatherBufferFile",
    "SharedMemoryUnit",
    # The tensor unit and the copy engine own the scratchpad's read and
    # write ports (spec §5.7), so they lay out after the scratchpad unit.
    "TensorUnit",
    "CopyEngine",
    "L1Cache",
    "ExternalMemoryInterface",
    "WritebackArbiter",
    "PanicController",
    "TimingModel",
)

# Orchestrator modules. They observe arbitrary module state from
# orchestration methods (`TimingModel::tick`, `record_cycle_trace`,
# `PanicController::evaluate`) and are not part of the linear pipeline
# dataflow, so the lint exempts their reads.
CONTROL_MODULES: frozenset[str] = frozenset({"PanicController", "TimingModel"})


def module_index(name: str) -> int:
    """Return the layout index of `name`, or -1 if it is not a known
    pipeline module."""
    try:
        return MODULE_ORDER.index(name)
    except ValueError:
        return -1


class OrderParseError(ValueError):
    """The stage arrays or `evaluate_stage()` did not parse as expected."""


@dataclass
class EvaluationOrder:
    """Where each class evaluates in each evaluate sweep.

    `sweeps` maps a stage-array name (`kNormalEvaluate`) to its stage
    names in order. `steps[sweep][cls]` lists `(position, method)` for
    every stage whose `evaluate_stage()` case calls `method` on a member
    of class `cls`; a stage that calls no member belongs to
    `TimingModel` with method `None`.
    """

    sweeps: dict[str, list[str]] = field(default_factory=dict)
    steps: dict[str, dict[str, list[tuple[int, str | None]]]] = field(
        default_factory=dict)


def _code(text: str) -> str:
    """C++ text with comments removed, one line per source line."""
    return "\n".join(comment_strip.split(text, "cpp")[0])


def _braced_body(text: str, open_brace: int) -> str:
    depth = 0
    for i in range(open_brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace + 1:i]
    raise OrderParseError("unbalanced braces")


def parse_tick_stages(cpp: str) -> list[str]:
    m = re.search(r"enum\s+class\s+TickStage\b[^{;]*\{(.*?)\}\s*;", cpp,
                  re.DOTALL)
    if not m:
        raise OrderParseError("enum class TickStage not found")
    return [s.split("=")[0].strip() for s in m.group(1).split(",")
            if s.strip()]


def parse_stage_arrays(cpp: str) -> dict[str, list[str]]:
    """Name -> stages of every `constexpr TickStage kX[]` array, also
    through a `using A = TickStage;` alias."""
    types = {"TickStage"} | set(
        re.findall(r"\busing\s+(\w+)\s*=\s*TickStage\s*;", cpp))
    arrays: dict[str, list[str]] = {}
    for m in re.finditer(
            r"constexpr\s+(\w+)\s+(k\w+)\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;", cpp,
            re.DOTALL):
        if m.group(1) not in types:
            continue
        entries = [e.strip() for e in m.group(3).split(",") if e.strip()]
        arrays[m.group(2)] = [
            e.split("::", 1)[1] if e.split("::", 1)[0] in types else e
            for e in entries]
    return arrays


def parse_evaluate_sweeps(cpp: str) -> list[str]:
    """The stage arrays `tick()` iterates with `evaluate_stage()`."""
    return re.findall(
        r"for\s*\(\s*(?:const\s+)?TickStage\s*&?\s*\w+\s*:\s*(k\w+)\s*\)"
        r"\s*evaluate_stage\s*\(", cpp)


def parse_member_types(header: str) -> dict[str, str]:
    """Member name -> class for `T m_;`, `T* m_;` and `unique_ptr<T> m_;`."""
    types: dict[str, str] = {}
    for m in re.finditer(
            r"^\s*(?:std::unique_ptr\s*<\s*(?P<u>\w+)\s*>|(?P<t>\w+)\s*\*?)"
            r"\s+(?P<m>\w+_)\s*(?:=[^;]*)?;", header, re.MULTILINE):
        types[m.group("m")] = m.group("u") or m.group("t")
    return types


def parse_stage_calls(cpp: str, member_types: dict[str, str]
                      ) -> dict[str, list[tuple[str, str | None]]]:
    """Stage -> [(class, method)] from the `evaluate_stage()` switch: each
    statement-level `member_->method();` call in the stage's case."""
    m = re.search(r"TimingModel::evaluate_stage\s*\([^)]*\)\s*\{", cpp)
    if not m:
        raise OrderParseError("TimingModel::evaluate_stage() not found")
    body = _braced_body(cpp, m.end() - 1)
    calls: dict[str, list[tuple[str, str | None]]] = {}
    parts = re.split(r"\bcase\s+TickStage::(\w+)\s*:", body)
    for stage, segment in zip(parts[1::2], parts[2::2]):
        found: list[tuple[str, str | None]] = []
        for member, method in re.findall(
                r"(?:^|[;{}:)]|\belse)\s*(\w+_)\s*(?:->|\.)\s*(\w+)\s*\(\s*\)\s*;",
                segment):
            if member not in member_types:
                raise OrderParseError(
                    f"evaluate_stage case {stage}: member {member} has no "
                    f"declaration in timing_model.h")
            found.append((member_types[member], method))
        calls[stage] = found or [("TimingModel", None)]
    return calls


def derive_evaluation_order(cpp_text: str, header_text: str) -> EvaluationOrder:
    cpp = _code(cpp_text)
    stages = set(parse_tick_stages(cpp))
    arrays = parse_stage_arrays(cpp)
    for name, entries in arrays.items():
        unknown = [s for s in entries if s not in stages]
        if unknown:
            raise OrderParseError(
                f"{name} names {unknown}, not TickStage members")
    sweeps = parse_evaluate_sweeps(cpp)
    if not sweeps:
        raise OrderParseError("no `for (TickStage s : kX) evaluate_stage(s)` loop")
    calls = parse_stage_calls(
        cpp, parse_member_types(_code(header_text)))
    order = EvaluationOrder()
    for sweep in sweeps:
        if sweep not in arrays:
            raise OrderParseError(f"evaluate sweep {sweep} has no stage array")
        order.sweeps[sweep] = list(arrays[sweep])
        per_class: dict[str, list[tuple[int, str | None]]] = {}
        for pos, stage in enumerate(arrays[sweep]):
            if stage not in calls:
                raise OrderParseError(
                    f"{sweep} evaluates {stage}, which has no "
                    f"evaluate_stage() case")
            for cls, method in calls[stage]:
                per_class.setdefault(cls, []).append((pos, method))
        order.steps[sweep] = per_class
    return order


def load_evaluation_order(cpp_path: Path = TIMING_MODEL_CPP,
                          header_path: Path = TIMING_MODEL_H) -> EvaluationOrder:
    return derive_evaluation_order(cpp_path.read_text(), header_path.read_text())
