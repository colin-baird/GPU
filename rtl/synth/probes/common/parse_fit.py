#!/usr/bin/env python3
"""Harvest a Quartus fit/STA report pair into JSON and assert expectations.

Usage:
    parse_fit.py --fit <rev>.fit.summary [--sta <rev>.sta.summary]
                 [--expected expected.json]

Prints the harvested numbers as JSON. With --expected, checks each key
against its constraint object and exits nonzero on any violation:
    {"dsp": {"eq": 86}, "m10k": {"eq": 0}, "worst_setup_slack_ns": {"ge": 0}}
Constraint operators: eq / le / ge. An "expect" key is informational only
(reported as a warning on mismatch, never a failure).
"""

import argparse
import json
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
    ap.add_argument("--expected")
    args = ap.parse_args()

    results = parse_fit_summary(args.fit)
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
