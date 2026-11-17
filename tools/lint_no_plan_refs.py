#!/usr/bin/env python3
"""Lint: source files must not reference project-plan documents.

Comments describe the code as it is today; design history lives in the plan
docs under project-plans/ (archived/ once closed) and in git history. Any
source-tree mention of a plan document is drift waiting to happen -- plans
move to archived/ and their phase numbering means nothing without the doc.

A finding is any line in a scanned source file that contains:
  * the path prefix  "project-plans/",
  * a plan basename with its .md extension (e.g. "firmly-braiding-finch.md"),
  * a bare whimsical plan coinage (the "adverbly-verbing-noun" naming pattern,
    e.g. "boldly-rebasing-heron"), which never collides with domain terms.

Plan basenames are read live from project-plans/ and project-plans/archived/,
so newly created plans are covered without touching this script. Descriptive
plan names that double as domain phrases (e.g. "registered-tag-array") are
only flagged with their .md extension, to avoid false positives on ordinary
technical prose.

Exit status: 0 when clean, 1 when findings exist (or 0 with --report-only).

--report-extended also reports, without affecting the exit status:
  * the same plan references in `.f .tcl .xdc .json .vlt .cmake` files,
  * defect ids ("defect D6") and contract-section citations ("contract sec 3",
    "contract §5") in every scanned file type.
"""

import argparse
import os
import re
import sys

SCAN_ROOTS = ["sim", "runner", "kernel_cc", "tools", "tests", "rtl"]
SCAN_EXTS = {".c", ".cpp", ".h", ".hpp", ".S", ".s", ".sv", ".svh", ".py", ".sh"}
SCAN_BASENAMES = {"CMakeLists.txt"}
SKIP_DIR_PARTS = {"vendor", "third_party", "build", ".git"}
EXTENDED_EXTS = {".f", ".tcl", ".xdc", ".json", ".vlt", ".cmake"}
EXTENDED_RE = re.compile(r"\bdefect\s+D\d+\b|\bcontract\s+(?:sec\b|\u00a7)", re.IGNORECASE)

# The whimsical coinage pattern used for plan-doc names ("boldly-rebasing-heron",
# "i-want-to-plan-vectorized-treasure"). Bare mentions of these are always plan
# references; no domain term looks like this.
WHIMSY_RE = re.compile(r"^(?:[a-z]+ly-[a-z]+ing-[a-z]+|i-(?:want|think)-[a-z-]+)$")


def plan_patterns(repo_root):
    names = set()
    for d in ("project-plans", os.path.join("project-plans", "archived")):
        full = os.path.join(repo_root, d)
        if not os.path.isdir(full):
            continue
        for entry in os.listdir(full):
            if entry.endswith(".md"):
                names.add(entry[: -len(".md")])
    parts = [re.escape("project-plans/")]
    parts += [re.escape(n) + r"\.md\b" for n in sorted(names)]
    parts += [r"\b" + re.escape(n) + r"\b" for n in sorted(names) if WHIMSY_RE.match(n)]
    return re.compile("|".join(parts))


def scan_file(path, pattern):
    findings = []
    try:
        with open(path, errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                m = pattern.search(line)
                if m:
                    findings.append((lineno, m.group(0), line.rstrip()))
    except OSError as e:
        print(f"warning: cannot read {path}: {e}", file=sys.stderr)
    return findings


def _excerpt(text, token, width=160):
    """`text` stripped, cut to about `width` characters around `token`."""
    text = text.strip()
    if len(text) <= width:
        return text
    at = max(text.find(token), 0)
    start = max(at - width // 2, 0)
    return "..." + text[start:start + width] + "..."


def extended_findings(repo_root, pattern, this_script):
    """Findings the default scan does not make: plan references in
    EXTENDED_EXTS files, and EXTENDED_RE in every scanned file type."""
    findings = []
    for root in SCAN_ROOTS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(repo_root, root)):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_PARTS]
            for fn in sorted(filenames):
                ext = os.path.splitext(fn)[1]
                extended_type = ext in EXTENDED_EXTS
                if not extended_type and ext not in SCAN_EXTS and fn not in SCAN_BASENAMES:
                    continue
                path = os.path.join(dirpath, fn)
                if os.path.abspath(path) == this_script:
                    continue
                rel = os.path.relpath(path, repo_root)
                if extended_type:
                    for lineno, token, text in scan_file(path, pattern):
                        findings.append(f"{rel}:{lineno}: plan reference '{token}': "
                                        f"{_excerpt(text, token)}")
                for lineno, token, text in scan_file(path, EXTENDED_RE):
                    findings.append(f"{rel}:{lineno}: defect/contract id '{token}': "
                                    f"{_excerpt(text, token)}")
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="repository root (default: parent of this script's directory)")
    parser.add_argument("--report-only", action="store_true",
                        help="print findings but exit 0")
    parser.add_argument("--report-extended", action="store_true",
                        help="also report plan references in build/constraint/data files and "
                             "defect / contract-section ids (never changes the exit status)")
    args = parser.parse_args()

    pattern = plan_patterns(args.repo_root)
    this_script = os.path.abspath(__file__)
    findings = []
    for root in SCAN_ROOTS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(args.repo_root, root)):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_PARTS]
            for fn in filenames:
                if os.path.splitext(fn)[1] not in SCAN_EXTS and fn not in SCAN_BASENAMES:
                    continue
                path = os.path.join(dirpath, fn)
                if os.path.abspath(path) == this_script:
                    continue
                for lineno, token, text in scan_file(path, pattern):
                    rel = os.path.relpath(path, args.repo_root)
                    findings.append(f"{rel}:{lineno}: plan reference '{token}': {text.strip()}")

    for f in findings:
        print(f)
    if args.report_extended:
        extended = extended_findings(args.repo_root, pattern, this_script)
        if extended:
            print("\nextended report (does not affect the exit status):")
            for f in extended:
                print(f)
        print(f"extended report: {len(extended)} finding(s)", file=sys.stderr)
    if findings:
        print(f"\n{len(findings)} plan-document reference(s) found. Comments must be "
              f"timeless: state the rationale in place or cite the architectural spec.",
              file=sys.stderr)
        return 0 if args.report_only else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
