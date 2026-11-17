#!/usr/bin/env python3
"""Lint: a source file's comment budget never grows.

    tools/lint_comment_budget.py [--repo-root DIR] [--roots DIR ...]
                                 [--budget-file PATH] [--git-ref REF]
                                 [--update | --tighten]

Four values are measured per `.sv .svh .h .hpp .cpp` file under the roots:

  header         SystemVerilog: comment-bearing lines above the first
                 `module` / `package` / `interface` keyword (all comment lines
                 above the first code line when the file has none). C++: 0.
  longest_block  the longest run of consecutive comment-only lines (a line
                 with a comment and no code). In SystemVerilog the header is
                 measured on its own, so only runs below the keyword count.
                 A blank line ends a run.
  comment_words  the number of words in comments, a word being a `\\w+` run,
                 so packing comment lines to a wider column does not lower it.
  ratio          comment words over total words.

`tools/comment_budget.json` holds each listed file's ceilings on the first
three. The ratio is a limit for unlisted files only, so deleting code from a
listed file never fails the check.

    {"files": {"rtl/core/foo.sv": {"header": 58, "longest_block": 9,
                                   "comment_words": 3121}, ...}}

MODES
  (default)  check. A value over its ceiling fails. A file the JSON does not
             list fails when it exceeds the new-file limits:
               header         60 under rtl/core; 30 under rtl/common and
                              rtl/prim and for any *_pkg.sv; 60 elsewhere
               longest_block  12
               ratio          0.35 for .sv .svh .h .hpp; 0.30 for .cpp
             JSON entries for files that no longer exist are reported, not
             failed.
  --update   write the JSON from the current tree (every scanned file at its
             current values). Raising a ceiling is an owner decision; this is
             the mode that takes a baseline.
  --tighten  lower each ceiling to the current value and never raise one;
             drop entries for files that no longer exist; add unlisted files
             that are within the new-file limits at their current values.

Exit status: 0 when the check passes or the JSON was written, 1 on a budget
violation, 2 on a usage error.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from comment_strip import DEFAULT_ROOTS, language_of, open_tree, split  # noqa: E402

DEFAULT_BUDGET = os.path.join("tools", "comment_budget.json")
# The ratcheted values (the JSON's keys), and every value a limit may name.
METRICS = ("header", "longest_block", "comment_words")
ALL_VALUES = METRICS + ("ratio",)
RATIO_DIGITS = 4

NEW_LONGEST_BLOCK = 12
NEW_HEADER_UNIT = 60
NEW_HEADER_SMALL = 30
SMALL_HEADER_PREFIXES = ("rtl/common/", "rtl/prim/")
NEW_RATIO_CPP = 0.30
NEW_RATIO_OTHER = 0.35

_SV_UNIT_RE = re.compile(
    r"^(?:(?:virtual|static|automatic|extern)\s+)*(?:module|macromodule|package|interface)\b")
_WORD_RE = re.compile(r"\w+")


def measure(rel, text):
    """{'header', 'longest_block', 'comment_words', 'ratio'} for one file's text."""
    lang = language_of(rel)
    code_lines, comments = split(text, lang)
    comment_at = {idx: c for idx, c in comments}

    body_start = 0
    header = 0
    if lang == "sv":
        unit_line = next((i for i, c in enumerate(code_lines) if _SV_UNIT_RE.match(c)), None)
        if unit_line is None:
            unit_line = next((i for i, c in enumerate(code_lines) if c), len(code_lines))
        header = sum(1 for idx in comment_at if idx < unit_line)
        body_start = unit_line

    longest = run = 0
    for i in range(body_start, len(code_lines)):
        if i in comment_at and not code_lines[i]:
            run += 1
            longest = max(longest, run)
        else:
            run = 0

    comment_words = sum(len(_WORD_RE.findall(c)) for c in comment_at.values())
    code_words = sum(len(_WORD_RE.findall(c)) for c in code_lines)
    total = comment_words + code_words
    ratio = round(comment_words / total, RATIO_DIGITS) if total else 0.0
    return {"header": header, "longest_block": longest, "comment_words": comment_words,
            "ratio": ratio}


def new_file_limits(rel):
    base = os.path.basename(rel)
    if rel.startswith(SMALL_HEADER_PREFIXES) or base.endswith("_pkg.sv"):
        header = NEW_HEADER_SMALL
    else:
        header = NEW_HEADER_UNIT
    ratio = NEW_RATIO_CPP if rel.endswith(".cpp") else NEW_RATIO_OTHER
    return {"header": header, "longest_block": NEW_LONGEST_BLOCK, "ratio": ratio}


def over(values, ceilings):
    """[(metric, value, ceiling)] for each value above its ceiling."""
    out = []
    for m in ALL_VALUES:
        ceiling = ceilings.get(m)
        if ceiling is None:
            continue
        if values[m] > ceiling + (1e-9 if m == "ratio" else 0):
            out.append((m, values[m], ceiling))
    return out


def load_budget(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        data = json.load(f)
    files = data.get("files")
    if not isinstance(files, dict):
        raise SystemExit(f"{path}: expected an object with a 'files' map")
    return files


def write_budget(path, files):
    data = {"files": {k: {m: files[k][m] for m in METRICS} for k in sorted(files)}}
    with open(path, "w") as f:
        json.dump(data, f, indent=1, sort_keys=False)
        f.write("\n")


def check(current, budget):
    """Return (violations, stale) where violations is [(path, [(m, v, c)], is_new)]."""
    violations = []
    for rel in sorted(current):
        values = current[rel]
        if rel in budget:
            bad = over(values, budget[rel])
            if bad:
                violations.append((rel, bad, False))
        else:
            bad = over(values, new_file_limits(rel))
            if bad:
                violations.append((rel, bad, True))
    stale = sorted(set(budget) - set(current))
    return violations, stale


def tighten(current, budget):
    """Return (new_budget, changes) where changes is a list of printable lines."""
    new = {}
    changes = []
    for rel in sorted(budget):
        if rel not in current:
            changes.append(f"{rel}: dropped (file no longer exists)")
            continue
        entry = {}
        for m in METRICS:
            ceiling = budget[rel].get(m)
            value = current[rel][m]
            if ceiling is None:
                entry[m] = value
                changes.append(f"{rel}: {m} set to {value}")
            elif value < ceiling:
                entry[m] = value
                changes.append(f"{rel}: {m} {ceiling} -> {value}")
            else:
                entry[m] = ceiling
        new[rel] = entry
    for rel in sorted(set(current) - set(budget)):
        if not over(current[rel], new_file_limits(rel)):
            new[rel] = {m: current[rel][m] for m in METRICS}
            changes.append(f"{rel}: added at its current values")
    return new, changes


def _fmt(m, v, c):
    return f"{m} {v} > {c}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root",
                        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="repository root (default: parent of this script's directory)")
    parser.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS,
                        help="directories to scan, relative to the repository root")
    parser.add_argument("--budget-file", default=None,
                        help=f"ceilings JSON (default: <repo-root>/{DEFAULT_BUDGET})")
    parser.add_argument("--git-ref", default=None,
                        help="measure every file at this git ref instead of the working tree")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true",
                      help="write the JSON from the current tree")
    mode.add_argument("--tighten", action="store_true",
                      help="lower ceilings to current values; never raise one")
    args = parser.parse_args(argv)

    budget_path = args.budget_file or os.path.join(args.repo_root, DEFAULT_BUDGET)
    tree = open_tree(args.repo_root, args.git_ref)
    current = {rel: measure(rel, tree.read(rel)) for rel in tree.sources(args.roots)}

    if args.update:
        write_budget(budget_path, current)
        print(f"comment budget: wrote {len(current)} file(s) to {budget_path}")
        return 0

    budget = load_budget(budget_path)
    if args.tighten:
        if budget is None:
            print(f"error: {budget_path} does not exist; take a baseline with --update",
                  file=sys.stderr)
            return 2
        new, changes = tighten(current, budget)
        for line in changes:
            print(line)
        write_budget(budget_path, new)
        print(f"comment budget: {len(changes)} change(s); {len(new)} file(s) in {budget_path}")
        return 0

    if budget is None:
        print(f"note: {budget_path} does not exist; every file is held to the new-file limits")
        budget = {}
    violations, stale = check(current, budget)
    for rel, bad, is_new in violations:
        what = "new file over the new-file limits" if is_new else "over its ceiling"
        print(f"{rel}: {what}: " + ", ".join(_fmt(*b) for b in bad))
    for rel in stale:
        print(f"note: {rel} is in the budget but no longer exists (run --tighten to drop it)")
    print(f"comment budget: {len(current)} file(s) checked, {len(violations)} over budget")
    if violations:
        print("A change may not raise a file's comment budget; move the prose to the spec, "
              "the unit's design note or the commit message.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
