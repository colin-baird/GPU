#!/usr/bin/env python3
"""Harvest a Quartus fit/STA report pair into JSON and assert expectations.

Usage:
    parse_fit.py --fit <rev>.fit.summary [--sta <rev>.sta.summary]
                 [--fit-rpt <rev>.fit.rpt] [--expected expected.json]

The fit SUMMARY carries the headline resources (ALMs, registers, DSP, M10K,
pins). The full fit REPORT additionally carries the LUTRAM figures, which have
no summary line at all: MLABs surface as LABs and ALMs spent as memory rather
than as blocks, so a probe asserting on an `rtl/prim/` MLAB wrapper needs
--fit-rpt to have anything to assert on. Keys appear only when their line is
found, so passing --fit-rpt for a design with no LUTRAM is harmless.

Prints the harvested numbers as JSON. With --expected, checks each key
against its constraint object and exits nonzero on any violation:
    {"dsp": {"eq": 86}, "m10k": {"eq": 0}, "worst_setup_slack_ns": {"ge": 0}}
Constraint operators: eq / le / ge. An "expect" key is informational only
(reported as a warning on mismatch, never a failure).
"""

import argparse
import json
import os
import re
import sys


def parse_fit_summary(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    patterns = {
        "alm": r"Logic utilization \(in ALMs\)\s*:\s*([\d,]+)\s*/",
        "registers": r"Total registers\s*:\s*([\d,]+)",
        "dsp": r"Total DSP Blocks\s*:\s*([\d,]+)\s*/",
        "m10k": r"Total RAM Blocks\s*:\s*([\d,]+)\s*/",
        "pins": r"Total pins\s*:\s*([\d,]+)\s*/",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[key] = int(m.group(1).replace(",", ""))
    m = re.search(r"Fitter Status\s*:\s*(\S+)", text)
    out["fitter_status"] = m.group(1) if m else "UNKNOWN"
    return out


def parse_fit_report(path):
    """LUTRAM figures from <rev>.fit.rpt's Fitter Resource Usage Summary.

    None of these appear in the fit summary: an MLAB is a LAB spent as memory,
    so it is counted in the ALM/LAB ledger rather than under "Total RAM Blocks"
    (which counts M10K only).
    """
    text = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    patterns = {
        # The MLAB count: LABs configured as memory.
        "mlab": r"--\s*Memory LABs \(up to half of total LABs\)\s*;\s*([\d,]+)",
        # Their ALM cost -- ten ALMs per MLAB.
        "alm_memory": (r"\[d\] ALMs used for memory "
                       r"\(up to half of total ALMs\)\s*;\s*([\d,]+)"),
        "mlab_bits": r"Total MLAB memory bits\s*;\s*([\d,]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[key] = int(m.group(1).replace(",", ""))
    return out


def parse_sta_summary(path):
    """Worst setup slack across all clocks/corners in <rev>.sta.summary."""
    text = open(path, encoding="utf-8", errors="replace").read()
    worst = None
    for block in re.split(r"\n\s*\n", text):
        type_m = re.search(r"Type\s*:\s*(.+)", block)
        slack_m = re.search(r"Slack\s*:\s*(-?[\d.]+)", block)
        if type_m and slack_m and "Setup" in type_m.group(1):
            slack = float(slack_m.group(1))
            if worst is None or slack < worst:
                worst = slack
    return {"worst_setup_slack_ns": worst} if worst is not None else {}


def check(results, expected):
    failures = []
    for key, constraint in expected.items():
        got = results.get(key)
        if got is None:
            failures.append(f"{key}: missing from reports")
            continue
        for op, want in constraint.items():
            ok = {
                "eq": lambda g, w: g == w,
                "le": lambda g, w: g <= w,
                "ge": lambda g, w: g >= w,
            }.get(op)
            if ok is None:
                if op == "expect":
                    if got != want:
                        print(f"WARNING {key}: expected ~{want}, got {got}",
                              file=sys.stderr)
                    continue
                failures.append(f"{key}: unknown operator {op!r}")
                continue
            if not ok(got, want):
                failures.append(f"{key}: {got} violates {op} {want}")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--sta")
    ap.add_argument("--fit-rpt")
    ap.add_argument("--expected")
    args = ap.parse_args()

    results = parse_fit_summary(args.fit)
    if args.fit_rpt and os.path.exists(args.fit_rpt):
        results.update(parse_fit_report(args.fit_rpt))
    if args.sta:
        results.update(parse_sta_summary(args.sta))
    print(json.dumps(results, indent=2))

    if results.get("fitter_status") not in ("Successful", "UNKNOWN"):
        print(f"FAIL fitter_status: {results['fitter_status']}", file=sys.stderr)
        return 1
    if args.expected:
        failures = check(results, json.load(open(args.expected)))
        for f in failures:
            print(f"FAIL {f}", file=sys.stderr)
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
