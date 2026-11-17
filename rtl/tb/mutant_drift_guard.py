#!/usr/bin/env python3
"""Mutant-copy drift guard for the L1 mutation gates.

Each mutation-gated unit ships a deliberately broken FULL COPY of itself under
`rtl/tb/<unit>/mutants/<unit>_mut.sv`. The copy's value rests entirely on it
being the unit outside its `ifdef MUT_*` points: a copy that has drifted turns
every expect-fail arm vacuous -- the arm still fails, but for the wrong reason,
and nothing in the suite says so. The mutant baseline CTest catches drift only
where the scenarios happen to look; this guard catches it mechanically.

WHAT IT CHECKS. The copy's module region -- from its `module <unit>_mut` line
through the closing `endmodule` -- must hold the SAME CODE as the real unit's
module region after three normalizations:

  1. every `ifdef MUT_* / `elsif MUT_* / `else / `endif construct is collapsed
     to its final ``else`` arm (the verbatim original clause), or to nothing
     when the construct has no ``else`` arm and therefore only ADDS mutation
     code;
  2. the module name `<unit>_mut` is rewritten to `<unit>`;
  3. comments and blank lines are dropped and whitespace inside a line is
     collapsed (`tools/comment_strip.py`).

Comments do not count: a mutation arm is vacuous when the copy's CODE has
drifted, and a comment cannot make it so. The two files' PROLOGUES
(everything above the `module` keyword) do not count either: the real unit
carries its design header there and the copy carries the mutation catalogue.

THE ENCODING THE GUARD OBLIGES. A mutation is written as

    `ifdef MUT_NAME
        <the broken clause>
    `else
        <the original clause, character for character>
    `endif

or, for a mutation that only adds code, as an `ifdef with no `else. Chained
arms use `elsif MUT_OTHER. Anything else -- a conditional that is not
`MUT_`-prefixed, a nested conditional, an unterminated construct -- is
reported as an error rather than guessed at, because a construct the guard
cannot collapse is a construct that could hide drift.

Exit status: 0 when every checked pair matches, 1 on a mismatch or an
unsupported construct. Deterministic; reads only the two files it is given.
"""

import argparse
import difflib
import os
import re
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))

from comment_strip import code_only  # noqa: E402

_COND_OPEN = re.compile(r"^\s*`(ifdef|ifndef)\s+(\w+)\s*$")
_COND_ANY = re.compile(r"^\s*`(ifdef|ifndef)\b")
_ELSIF = re.compile(r"^\s*`elsif\s+(\w+)\s*$")
_ELSE = re.compile(r"^\s*`else\s*$")
_ENDIF = re.compile(r"^\s*`endif\b")


class GuardError(Exception):
    """A construct the guard refuses to interpret, or a missing region."""


def module_region(lines, module_name, path):
    """The `module <name>` .. `endmodule` slice, prologue excluded."""
    start = None
    opener = re.compile(r"^module\s+" + re.escape(module_name) + r"\b")
    for i, line in enumerate(lines):
        if opener.match(line):
            start = i
            break
    if start is None:
        raise GuardError(f"{path}: no `module {module_name}` declaration found")
    end = None
    for i in range(len(lines) - 1, start, -1):
        if re.match(r"^endmodule\b", lines[i]):
            end = i
            break
    if end is None:
        raise GuardError(f"{path}: no closing `endmodule` after the declaration")
    return lines[start:end + 1]


def collapse_mutations(lines, path):
    """Drop every MUT_ conditional arm, keeping each construct's `else` arm."""
    out = []
    i = 0
    n = len(lines)
    while i < n:
        opened = _COND_OPEN.match(lines[i])
        if opened is None:
            if _COND_ANY.match(lines[i]) or _ELSIF.match(lines[i]) or \
                    _ELSE.match(lines[i]) or _ENDIF.match(lines[i]):
                raise GuardError(
                    f"{path}:{i + 1}: a preprocessor directive outside a "
                    f"`MUT_` construct: {lines[i].strip()}")
            out.append(lines[i])
            i += 1
            continue
        if not opened.group(2).startswith("MUT_"):
            raise GuardError(
                f"{path}:{i + 1}: only `MUT_`-prefixed conditionals may appear "
                f"in a mutant copy, found {opened.group(2)}")
        open_line = i + 1
        i += 1
        arms = [[]]
        arm_is_else = [False]
        closed = False
        while i < n:
            line = lines[i]
            if _COND_ANY.match(line):
                raise GuardError(
                    f"{path}:{i + 1}: nested conditionals are not supported; "
                    f"one mutation construct per clause")
            if _ENDIF.match(line):
                i += 1
                closed = True
                break
            if _ELSE.match(line):
                arms.append([])
                arm_is_else.append(True)
                i += 1
                continue
            elsif = _ELSIF.match(line)
            if elsif is not None:
                if not elsif.group(1).startswith("MUT_"):
                    raise GuardError(
                        f"{path}:{i + 1}: only `MUT_`-prefixed conditionals may "
                        f"appear in a mutant copy, found {elsif.group(1)}")
                arms.append([])
                arm_is_else.append(False)
                i += 1
                continue
            arms[-1].append(line)
            i += 1
        if not closed:
            raise GuardError(
                f"{path}:{open_line}: unterminated `ifdef construct")
        if arm_is_else[-1]:
            out.extend(arms[-1])
    return out


def check(unit, core_path, mutant_path):
    with open(core_path, encoding="utf-8") as handle:
        core_lines = handle.read().splitlines()
    with open(mutant_path, encoding="utf-8") as handle:
        mutant_lines = handle.read().splitlines()

    core_body = module_region(core_lines, unit, core_path)
    mutant_body = module_region(mutant_lines, unit + "_mut", mutant_path)
    mutant_body = collapse_mutations(mutant_body, mutant_path)
    mutant_body = [line.replace(unit + "_mut", unit) for line in mutant_body]

    core_body = code_only("\n".join(core_body), "sv")
    mutant_body = code_only("\n".join(mutant_body), "sv")
    if core_body == mutant_body:
        return True

    diff = difflib.unified_diff(
        core_body, mutant_body,
        fromfile=f"{core_path} (module code)",
        tofile=f"{mutant_path} (module code, mutations collapsed)",
        lineterm="")
    print(f"mutant_drift_guard: {unit}: the mutant copy is no longer the unit "
          f"outside its mutation points.", file=sys.stderr)
    print("Regenerate rtl/tb/%s/mutants/%s_mut.sv from rtl/core/%s.sv and "
          "re-choose the mutation set against the current microarchitecture; a "
          "stale copy makes every expect-fail arm for this unit vacuous."
          % (unit, unit, unit), file=sys.stderr)
    for line in diff:
        print(line, file=sys.stderr)
    return False


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True,
                        help="module name of the real unit, e.g. tensor_seq")
    parser.add_argument("--core", required=True,
                        help="path to rtl/core/<unit>.sv")
    parser.add_argument("--mutant", required=True,
                        help="path to rtl/tb/<unit>/mutants/<unit>_mut.sv")
    args = parser.parse_args(argv)
    try:
        ok = check(args.unit, args.core, args.mutant)
    except GuardError as err:
        print(f"mutant_drift_guard: {err}", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
