#!/usr/bin/env python3
"""Harvest a Vivado implementation's reports into JSON and assert expectations.

Usage:
    parse_vivado.py --metrics <rev>.metrics.txt [--util <rev>.util.rpt]
                    [--route <rev>.route.rpt] [--expected expected.json]

The peer of the Quartus flow's `common/parse_fit.py`, with the SAME constraint
vocabulary -- `eq` / `le` / `ge` for gates, `expect` for informational prose --
so an assertion file reads the same whichever tool produced the numbers, and
the diagnosis a round leaves behind lives beside the constraint either way.

Where the numbers come from, and why they are split across three files:

  * `metrics.txt` is written by `build.tcl` from the timing engine's own
    properties (`get_property SLACK`). Slack is what a gate turns on, so it is
    never scraped back out of a formatted report -- a report-layout change must
    not be able to move a gate silently. Its last line is also the flow's
    completion proof (the harvest checks the file's presence for that reason).
  * `util.rpt` carries the resource counts, which have no Tcl-property form.
  * `route.rpt` carries the routing verdict.

RESOURCE KEYS ARE XILINX KEYS, NOT TRANSLATED ALTERA ONES. `lut` is not `alm`
and there is no honest conversion between them: an ALM is a fractured 8-input
adaptive cell, a CLB LUT is a 6-input one, and the ratio moves with the design.
An expected.json for a Vivado job therefore carries `lut` / `ff` / `bram_tile`
/ `dsp` and states its own numbers; comparing a Vivado round against a Quartus
round is comparing device mappings, not units.
"""

import argparse
import json
import os
import re
import sys

# Rows of `report_utilization`'s section tables. The trailing `*` some rows
# carry (a footnote marker) is optional, and the "(CLB LUTs)"-style
# parenthetical suffixes on the LUT breakdown rows are matched loosely so a
# minor report reformat does not silently drop a key.
UTIL_ROWS = {
    "lut":         r"CLB LUTs",
    "lut_logic":   r"LUT as Logic",
    "lut_mem":     r"LUT as Memory",
    "ff":          r"CLB Registers",
    "carry8":      r"CARRY8",
    "bram_tile":   r"Block RAM Tile",
    "bram36":      r"RAMB36/FIFO",
    "bram18":      r"RAMB18",
    "uram":        r"URAM",
    "dsp":         r"DSPs",
    "io":          r"Bonded IOB",
}


def parse_metrics(path):
    """key=value lines written by build.tcl; numeric values become numbers."""
    out = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "=" not in line:
                continue
            key, _, val = line.strip().partition("=")
            try:
                out[key] = float(val) if "." in val or "e" in val.lower() else int(val)
            except ValueError:
                out[key] = val
    return out


def parse_util(path):
    """Used-column counts from report_utilization's site-type tables."""
    text = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for key, label in UTIL_ROWS.items():
        m = re.search(r"^\|\s*" + label + r"[^|]*\|\s*([\d,]+)\s*\|",
                      text, re.MULTILINE)
        if m:
            out[key] = int(m.group(1).replace(",", ""))
    return out


def parse_route(path):
    """The routing verdict from report_route_status.

    `impl_status` is the Vivado analogue of the Quartus `fitter_status` gate:
    "Successful" only when the router left nothing unrouted and no net carries
    a routing error. Anything else is the hard failure -- the design did not
    implement, and no other number in the set means anything.
    """
    text = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for key, label in (("unrouted_nets", "unrouted nets"),
                       ("nets_with_routing_errors", "nets with routing errors")):
        m = re.search(r"#\s*of\s*" + label + r"\.*\s*:?\s*([\d,]+)",
                      text, re.IGNORECASE)
        if m:
            out[key] = int(m.group(1).replace(",", ""))
    bad = out.get("unrouted_nets", 0) + out.get("nets_with_routing_errors", 0)
    out["impl_status"] = "Successful" if out and bad == 0 else "Failed"
    return out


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
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--util")
    ap.add_argument("--route")
    ap.add_argument("--expected")
    args = ap.parse_args()

    results = parse_metrics(args.metrics)
    for path, parser in ((args.util, parse_util), (args.route, parse_route)):
        if path and os.path.exists(path):
            results.update(parser(path))
    print(json.dumps(results, indent=2, sort_keys=True))

    if results.get("impl_status", "Successful") != "Successful":
        print(f"FAIL impl_status: {results['impl_status']}", file=sys.stderr)
        return 1
    if args.expected:
        failures = check(results, json.load(open(args.expected)))
        for f in failures:
            print(f"FAIL {f}", file=sys.stderr)
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
