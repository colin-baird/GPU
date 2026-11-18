#!/usr/bin/env python3
"""Harvest a Vivado implementation's reports into JSON and assert expectations.

Usage:
    parse_vivado.py --metrics <rev>.metrics.txt [--util <rev>.util.rpt]
                    [--route <rev>.route.rpt] [--expected expected.json]
                    [--job <job> [--provenance provenance.txt]
                     [--summary summary.json] [--index results_index.tsv]
                     [--allow-dirty]]

`--summary` writes the results, verdict and provenance as JSON. `--index`
upserts the job's row in the tracked index, and refuses (with a message, the
exit status unchanged) when provenance.txt is missing or records a dirty
tree, unless `--allow-dirty`.

An expected.json is `{"checks": {key: {op: value}}, "note": "..."}`: the gates
in the Quartus flow's `eq` / `le` / `ge` vocabulary, and a note of at most 200
characters. The reasons behind each number live in the probe registry and the
census in rtl/synth/vivado/README.md, not in the assertion file.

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

# results_index.tsv: one row per job, the latest harvest's verdict and
# headline numbers with the commit its sources were staged from.
INDEX_RESULT_COLUMNS = ["clock_period_ns", "worst_setup_slack_ns", "worst_hold_slack_ns",
                        "impl_status", "lut", "ff", "lut_mem", "bram_tile", "uram", "dsp"]
INDEX_COLUMNS = (["job", "rev", "verdict", "commit", "dirty", "xdc"]
                 + INDEX_RESULT_COLUMNS + ["staged"])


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


OPS = {
    "eq": lambda g, w: g == w,
    "le": lambda g, w: g <= w,
    "ge": lambda g, w: g >= w,
}
NOTE_MAX = 200


def check(results, expected):
    """Failures of an expected.json: {"checks": {key: {op: value}}, "note": str}.

    A key whose constraint is {} asserts only that the reports carry it.
    """
    failures = []
    stray = sorted(set(expected) - {"checks", "note"})
    if stray:
        failures.append(f"expected.json: unknown top-level keys {stray}")
    if len(expected.get("note", "")) > NOTE_MAX:
        failures.append(f"expected.json: note longer than {NOTE_MAX} characters")
    for key, constraint in expected.get("checks", {}).items():
        got = results.get(key)
        if got is None:
            failures.append(f"{key}: missing from reports")
            continue
        for op, want in constraint.items():
            ok = OPS.get(op)
            if ok is None:
                failures.append(f"{key}: unknown operator {op!r}")
            elif not ok(got, want):
                failures.append(f"{key}: {got} violates {op} {want}")
    return failures


def parse_provenance(path):
    """key=value lines of the job's provenance.txt; {} when there is none."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        return dict(line.strip().partition("=")[::2] for line in fh if "=" in line)


def index_row(job, verdict, results, prov):
    row = {"job": job, "rev": results.get("rev", ""), "verdict": verdict}
    row.update({k: prov.get(k, "") for k in ("commit", "dirty", "xdc")})
    row.update({k: results.get(k, "") for k in INDEX_RESULT_COLUMNS})
    row["staged"] = prov.get("staged", "")
    return row


def upsert_index(path, row):
    """Replaces the job's row in the tracked index (or adds it), rows sorted."""
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        if not lines or lines[0].split("\t") != INDEX_COLUMNS:
            raise SystemExit(f"{path}: header is not {INDEX_COLUMNS}")
        rows = {line.split("\t", 1)[0]: line for line in lines[1:] if line}
    rows[row["job"]] = "\t".join(str(row[c]) for c in INDEX_COLUMNS)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\t".join(INDEX_COLUMNS) + "\n")
        fh.writelines(rows[job] + "\n" for job in sorted(rows))
    os.replace(tmp, path)


def record(args, results, failures):
    """Writes summary.json and upserts the index row, as the flags ask."""
    verdict = "FAIL" if failures else "PASS"
    prov = parse_provenance(args.provenance)
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump({"job": args.job, "verdict": verdict, "failures": failures,
                       "provenance": prov, "results": results},
                      fh, indent=2, sort_keys=True)
            fh.write("\n")
    if not args.index:
        return
    if prov.get("dirty") != "0" and not args.allow_dirty:
        print(f"index NOT updated: {args.job}'s sources were not staged from a clean "
              f"commit (dirty={prov.get('dirty', 'no provenance.txt')}); "
              "rerun with --allow-dirty to record it anyway", file=sys.stderr)
        return
    upsert_index(args.index, index_row(args.job, verdict, results, prov))
    print(f"index: {args.job} {verdict} recorded in {args.index}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--util")
    ap.add_argument("--route")
    ap.add_argument("--expected")
    ap.add_argument("--job", help="job name; required with --summary or --index")
    ap.add_argument("--provenance", help="the job's provenance.txt")
    ap.add_argument("--summary", help="write the results and verdict here as JSON")
    ap.add_argument("--index", help="upsert the job's row in this TSV index")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="update the index even when provenance is dirty or missing")
    args = ap.parse_args()
    if (args.summary or args.index) and not args.job:
        ap.error("--summary and --index need --job")

    results = parse_metrics(args.metrics)
    for path, parser in ((args.util, parse_util), (args.route, parse_route)):
        if path and os.path.exists(path):
            results.update(parser(path))
    print(json.dumps(results, indent=2, sort_keys=True))

    if results.get("impl_status", "Successful") != "Successful":
        failures = [f"impl_status: {results['impl_status']}"]
    elif args.expected:
        failures = check(results, json.load(open(args.expected)))
    else:
        failures = []
    for f in failures:
        print(f"FAIL {f}", file=sys.stderr)
    record(args, results, failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
