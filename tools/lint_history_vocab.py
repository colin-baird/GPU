#!/usr/bin/env python3
"""Lint: source comments must not carry history, measurements or plan ids.

    tools/lint_history_vocab.py [--repo-root DIR] [--roots DIR ...]
                                [--git-ref REF] [--report-only]
                                [--report-tier2] [--summary]

Comments describe the code as it is. How the code got here (rounds, probe
ids, ledger and defect ids, dates), what a fit measured (slack, resource
counts), line-number citations that rot, and plan tracks belong in the fit
results, the commit message, the design note or UNTESTED.md, never in source.
rtl/prim is outside the default roots (`--roots rtl/prim` scans it).

Only comment text is scanned (`comment_strip.split` separates it from code),
in `.sv .svh .h .hpp .cpp` files under the scan roots. Each hit is printed as

    path:line: [kind] comment text

FAILING TIER (exit 1 on any hit unless --report-only):
  round       `round 30`, `Round-4b`
  probe-id    `P48`, `P14a` (not `P1 = ...`, `P2[...]`, `P3(...)`, `P4:`)
  ledger-id   `defect D6`, `ledger #12`, `decision 2`, and a bare `D1`
  date        `2026-08-31`, `2026-08`
  fit-figure  `fit-confirmed`, `WNS`, a signed `-0.65 ns`, a count of
              ALM / M10K / MLAB / LUT, `measured ... ns|MHz|%`,
              `USER-AUTHORIZED`
  line-cite   `foo.sv:120`
  plan-track  `Track B1`, `Phase 3 of`

REPORT-ONLY TIER (--report-tier2; never affects the exit status):
  evolution   previously, no longer, formerly, originally, `is now`, ...
  future      future, `until X lands`, does not exist, PROVISIONAL,
              TB-driven (the elaboration-guard idiom "module that does not
              exist" is excluded)
  device      Cyclone, Quartus, M10K, MLAB, ALM, altsyncram, adaptive LUT,
              HPS, outside `rtl/prim`

ALLOWLIST. A hit is suppressed when the comment on its line contains
`history-ok: <reason>`, or when `tools/history_vocab_allow.txt` holds a
`path:regex` line whose path (an fnmatch pattern, relative to the repository
root) matches the file and whose regex is found in the comment text of the
line. Blank lines and `#` lines in that file are ignored. The lint prints the
number of allowlist entries on every run.

--git-ref REF reads every file from REF instead of the working tree (read-only
`git` plumbing), so a count can be taken against a fixed commit while the
working tree is being edited.
"""

import argparse
import fnmatch
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from comment_strip import DEFAULT_ROOTS as SHARED_ROOTS  # noqa: E402
from comment_strip import language_of, open_tree, split  # noqa: E402

DEFAULT_ROOTS = [r for r in SHARED_ROOTS if r != "rtl/prim"]
ALLOWLIST_PATH = os.path.join("tools", "history_vocab_allow.txt")
INLINE_ALLOW_RE = re.compile(r"\bhistory-ok:")

# (kind, regex). Every regex of a kind is tried; a line reports a kind once.
TIER1 = [
    ("round", re.compile(r"\b[Rr]ounds?[ -]?\d+[a-z]?\b")),
    ("probe-id", re.compile(r"(?<![\w.])P\d{1,2}[a-z]?\b(?!\s*[=\[\(:])")),
    ("ledger-id", re.compile(
        r"\b(?i:ledger|defect|divergence|deliverable|finding|decision)\s+#?[A-Z]{0,2}\d+\b")),
    ("ledger-id", re.compile(r"\bD\d{1,2}\b")),
    ("date", re.compile(r"\b20[2-3]\d-[01]\d(?:-[0-3]\d)?\b")),
    ("fit-figure", re.compile(r"\bfit-(?:verified|confirmed|proven)\b", re.IGNORECASE)),
    ("fit-figure", re.compile(r"\bWNS\b")),
    ("fit-figure", re.compile(r"(?<![\w.])[+\-−]\d+\.\d+\s?ns\b")),
    ("fit-figure", re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?\s?(?:ALMs?|M10Ks?|MLABs?|LUTs?)\b")),
    ("fit-figure", re.compile(r"\bmeasured\b[^.;]{0,80}?\d[\d.,]*\s?(?:ns|MHz|%)", re.IGNORECASE)),
    ("fit-figure", re.compile(r"\bUSER-AUTHORIZED\b")),
    ("line-cite", re.compile(r"\b[\w/]+\.(?:sv|svh|h|hpp|cpp|md|py|f):\d+")),
    ("plan-track", re.compile(r"\bTrack [A-Z]\d?\b")),
    ("plan-track", re.compile(r"\bPhase \d+ of\b")),
]

TIER2 = [
    ("evolution", re.compile(
        r"\b(?:previously|formerly|originally|no longer|used to be|has since|have since"
        r"|the old|replaced by|was replaced|were replaced)\b", re.IGNORECASE)),
    ("evolution", re.compile(
        r"\b(?:is|are|was|were|has|have|it|this|that)\s+now\b|\bnow that\b", re.IGNORECASE)),
    ("future", re.compile(
        r"\bfuture\b|\buntil\b[^.;]{0,60}?\blands?\b|\bdo(?:es)? not exist\b|\bdoesn't exist\b"
        r"|\bPROVISIONAL\b|\bTB-driven\b", re.IGNORECASE)),
    ("device", re.compile(
        r"Cyclone|Quartus|M10K|MLAB|\bALMs?\b|altsyncram|adaptive LUT|\bHPS\b")),
]

# A tier-2 match that falls inside one of these spans is not reported.
TIER2_EXCLUDE = {
    "future": [re.compile(r"\bmodules?\s+(?:that|which)\s+do(?:es)?\s+not\s+exist\b",
                          re.IGNORECASE)],
}

# The device tier does not apply under these roots.
DEVICE_EXEMPT_PREFIXES = ("rtl/prim/",)


def load_allowlist(repo_root):
    """[(path_glob, compiled_regex)] from tools/history_vocab_allow.txt."""
    path = os.path.join(repo_root, ALLOWLIST_PATH)
    entries = []
    if not os.path.isfile(path):
        return entries
    with open(path, errors="replace") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            glob, sep, regex = line.partition(":")
            if not sep or not glob or not regex:
                raise SystemExit(f"{ALLOWLIST_PATH}:{lineno}: expected 'path:regex', got {line!r}")
            try:
                entries.append((glob, re.compile(regex)))
            except re.error as exc:
                raise SystemExit(f"{ALLOWLIST_PATH}:{lineno}: bad regex: {exc}")
    return entries


def _root_of(path, roots):
    best = ""
    for r in roots:
        if (path == r or path.startswith(r + "/")) and len(r) > len(best):
            best = r
    return best or path.split("/")[0]


def _first_hit(patterns, text, excludes=()):
    for regex in patterns:
        for m in regex.finditer(text):
            if any(ex_m.start() <= m.start() < ex_m.end()
                   for ex in excludes for ex_m in ex.finditer(text)):
                continue
            return m.group(0)
    return None


def _grouped(table):
    kinds = []
    by_kind = {}
    for kind, regex in table:
        if kind not in by_kind:
            kinds.append(kind)
            by_kind[kind] = []
        by_kind[kind].append(regex)
    return [(k, by_kind[k]) for k in kinds]


TIER1_KINDS = _grouped(TIER1)
TIER2_KINDS = _grouped(TIER2)


def scan_text(rel, text, allowlist, tier2=False):
    """Return (tier1_hits, tier2_hits), each a list of (line, kind, token, comment)."""
    file_allow = [rx for glob, rx in allowlist if fnmatch.fnmatchcase(rel, glob)]
    _, comments = split(text, language_of(rel))
    tier1_hits, tier2_hits = [], []
    device_ok = tier2 and not rel.startswith(DEVICE_EXEMPT_PREFIXES)
    for idx, comment in comments:
        if INLINE_ALLOW_RE.search(comment) or any(rx.search(comment) for rx in file_allow):
            continue
        for kind, patterns in TIER1_KINDS:
            token = _first_hit(patterns, comment)
            if token is not None:
                tier1_hits.append((idx + 1, kind, token, comment.strip()))
        if not tier2:
            continue
        for kind, patterns in TIER2_KINDS:
            if kind == "device" and not device_ok:
                continue
            token = _first_hit(patterns, comment, TIER2_EXCLUDE.get(kind, ()))
            if token is not None:
                tier2_hits.append((idx + 1, kind, token, comment.strip()))
    return tier1_hits, tier2_hits


def _print_summary(title, hits_by_root, roots, kinds):
    print(f"\n{title}")
    width = max([len(k) for k in kinds] + [5])
    cols = [r for r in roots]
    print("  " + "kind".ljust(width) + "".join(f"  {c:>12}" for c in cols) + f"  {'total':>7}")
    for kind in kinds + ["lines"]:
        counts = []
        for c in cols:
            hits = hits_by_root.get(c, [])
            if kind == "lines":
                counts.append(len({(h[0], h[1]) for h in hits}))
            else:
                counts.append(sum(1 for h in hits if h[2] == kind))
        print("  " + kind.ljust(width) + "".join(f"  {n:>12}" for n in counts)
              + f"  {sum(counts):>7}")
    files = {h[0] for hits in hits_by_root.values() for h in hits}
    print(f"  files with hits: {len(files)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root",
                        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="repository root (default: parent of this script's directory)")
    parser.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS,
                        help="directories to scan, relative to the repository root")
    parser.add_argument("--git-ref", default=None,
                        help="read every file from this git ref instead of the working tree")
    parser.add_argument("--report-only", action="store_true",
                        help="print findings but always exit 0")
    parser.add_argument("--report-tier2", action="store_true",
                        help="also report the evolution / future / device vocabulary (never fails)")
    parser.add_argument("--summary", action="store_true",
                        help="print hit counts per directory and per pattern kind")
    args = parser.parse_args(argv)

    allowlist = load_allowlist(args.repo_root)
    print(f"history-vocab allowlist: {len(allowlist)} entr{'y' if len(allowlist) == 1 else 'ies'}"
          f" ({ALLOWLIST_PATH})")

    t1_by_root, t2_by_root = {}, {}
    t1_lines = []
    t2_lines = []
    roots = [r.strip("/") for r in args.roots]
    tree = open_tree(args.repo_root, args.git_ref)
    for rel in tree.sources(roots):
        root = _root_of(rel, roots)
        t1, t2 = scan_text(rel, tree.read(rel), allowlist, tier2=args.report_tier2)
        for line, kind, token, comment in t1:
            t1_by_root.setdefault(root, []).append((rel, line, kind))
            t1_lines.append(f"{rel}:{line}: [{kind}] {comment}")
        for line, kind, token, comment in t2:
            t2_by_root.setdefault(root, []).append((rel, line, kind))
            t2_lines.append(f"{rel}:{line}: [{kind}] {comment}")

    for entry in t1_lines:
        print(entry)
    if args.report_tier2 and t2_lines:
        print("\nreport-only vocabulary (does not fail):")
        for entry in t2_lines:
            print(entry)

    if args.summary:
        _print_summary("failing tier:", t1_by_root, roots, [k for k, _ in TIER1_KINDS])
        if args.report_tier2:
            _print_summary("report-only tier:", t2_by_root, roots, [k for k, _ in TIER2_KINDS])

    if t1_lines:
        print(f"\n{len(t1_lines)} history / measurement reference(s) in comments. State the "
              f"code as it is; measurements go to the fit results, history to the commit "
              f"message. Suppress a deliberate one with '// history-ok: <reason>'.",
              file=sys.stderr)
        return 0 if args.report_only else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
