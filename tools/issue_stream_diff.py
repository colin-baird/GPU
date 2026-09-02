#!/usr/bin/env python3
"""Compare two ISSUE/WRITEBACK boundary-capture traces record for record.

Both the perf_sim backend and the RTL backend of `gpu_sim` write the same
line-oriented stream under `--issue-boundary-trace=<path>` (schema:
resources/trace_and_perf_counters.md section 4.8): one `ISSUE` record per
operand-collector presentation, one `WB` record per writeback-port grant, one
`WB_STALL` record per frozen cycle. A whole-run cycle count says the two
schedules differ; this tool says WHERE they first differ and by how much,
which is the input a realignment pass needs.

Cycle origins differ by construction -- the RTL stream counts from the launch
pulse, the simulator from its own first tick -- so the two are aligned on
their first `ISSUE` record (or on `--offset N`) and every RTL cycle is
reported normalized (RTL - offset). The RTL run also carries a settle tail
after its last event; the total-cycle delta is therefore reported alongside
the LAST-EVENT delta, which is the number that survives the tail.

Comparison strategy. The streams are matched by SEQUENCE, not by cycle: per
warp, the k-th `ISSUE` on one side is expected to be the same instruction
(pc, unit, operands) as the k-th on the other, and likewise the k-th `WB`
(client, destination). A sequence mismatch is an IDENTITY divergence (a
different instruction ran, or one side dropped/duplicated an event); a
matched pair at different normalized cycles is a TIMING divergence, and its
drift (rtl - sim) is what the per-warp/per-unit tables accumulate. An event is
identified by (warp, pc, unit) for `ISSUE` and (client, unit, warp, rd) for
`WB`; the remaining fields (has_rd, rd, rs1, rs2, mask, tier) are compared on
every matched pair and a difference there is a FIELD divergence -- reported,
but not allowed to break the sequence match, so a representational
difference in a decode sideband cannot hide the timing comparison behind it
(`--ignore-field` silences a named one). The global cross-warp issue order is
checked separately, so a scheduler picking a different warp shows up as an
ORDER divergence rather than as unexplained per-warp drift.

Exit status: 0 when the streams agree exactly, 1 on any divergence, 2 on a
usage or parse error.
"""

import argparse
import collections
import json
import sys

UNITS = ("ALU", "MULTIPLY", "DIVIDE", "LDST", "SFU", "SYSTEM", "TENSOR", "COPY")

ISSUE_FIELDS = ("warp", "pc", "unit", "has_rd", "rd", "rs1", "rs2", "mask")
WB_FIELDS = ("src_idx", "unit", "tier", "warp", "rd", "mask")

# The fields that IDENTIFY an event for sequence matching -- which instruction
# issued, which client retired which register. The remaining fields (decode
# sidebands, masks, the winning tier) are compared on every matched pair and
# reported as FIELD divergences, but a difference there does not break the
# sequence match: a representational difference in, say, an unused rs2 field
# must not hide the timing comparison behind it.
ISSUE_KEY = ("warp", "pc", "unit")
WB_KEY = ("src_idx", "unit", "warp", "rd")


class Record:
    """One parsed trace line: its kind, cycle, fields and source position."""

    __slots__ = ("kind", "cycle", "fields", "line_no", "text")

    def __init__(self, kind, cycle, fields, line_no, text):
        self.kind = kind
        self.cycle = cycle
        self.fields = fields
        self.line_no = line_no
        self.text = text

    def key(self):
        keys = ISSUE_KEY if self.kind == "ISSUE" else WB_KEY
        return tuple(self.fields[k] for k in keys)

    def identity(self, ignore):
        """Every field minus `ignore` -- the full-record equality test."""
        return tuple((k, v) for k, v in self.fields.items() if k not in ignore)

    def differing_fields(self, other, ignore):
        return ["%s(sim %s, rtl %s)" % (k, self.fields[k], other.fields[k])
                for k in self.fields if k not in ignore
                and self.fields[k] != other.fields.get(k)]

    def label(self):
        f = self.fields
        if self.kind == "ISSUE":
            return "ISSUE w%d pc=0x%x %s rd=%s" % (
                f["warp"], f["pc"], f["unit"], f["rd"] if f["has_rd"] else "-")
        if self.kind == "WB":
            return "WB w%d %s src%d %s rd=%d" % (
                f["warp"], f["unit"], f["src_idx"], f["tier"], f["rd"])
        return "WB_STALL"


class Trace:
    """A parsed trace file: header, config, and the three record streams."""

    def __init__(self, path):
        self.path = path
        self.config = {}
        self.anchor = None
        self.records = []
        self.lines = []
        self._parse()

    def _parse(self):
        with open(self.path, "r", encoding="utf-8") as f:
            self.lines = f.read().split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()
        for idx, line in enumerate(self.lines):
            line_no = idx + 1
            if not line or line.startswith("#"):
                continue
            tok = line.split()
            kind = tok[0]
            try:
                if kind == "CONFIG":
                    for kv in tok[1:]:
                        k, v = kv.split("=", 1)
                        self.config[k] = int(v)
                elif kind == "ANCHOR":
                    self.anchor = int(tok[1].split("=", 1)[1])
                elif kind == "ISSUE":
                    vals = [int(x) if i != 2 else x for i, x in enumerate(tok[2:])]
                    if len(vals) != len(ISSUE_FIELDS):
                        raise ValueError("ISSUE field count")
                    fields = collections.OrderedDict(zip(ISSUE_FIELDS, vals))
                    self.records.append(Record(kind, int(tok[1]), fields, line_no, line))
                elif kind == "WB":
                    vals = [x if i in (1, 2) else int(x) for i, x in enumerate(tok[2:])]
                    if len(vals) != len(WB_FIELDS):
                        raise ValueError("WB field count")
                    fields = collections.OrderedDict(zip(WB_FIELDS, vals))
                    self.records.append(Record(kind, int(tok[1]), fields, line_no, line))
                elif kind == "WB_STALL":
                    self.records.append(Record(kind, int(tok[1]), {}, line_no, line))
                else:
                    raise ValueError("unknown record kind %r" % kind)
            except (ValueError, IndexError) as e:
                raise SystemExit("%s:%d: cannot parse %r (%s)" % (self.path, line_no, line, e))

    def stream(self, kind):
        return [r for r in self.records if r.kind == kind]

    def context(self, line_no, n):
        lo = max(0, line_no - 1 - n)
        hi = min(len(self.lines), line_no + n)
        return [(i + 1, self.lines[i]) for i in range(lo, hi)]


def per_warp(records):
    out = collections.defaultdict(list)
    for r in records:
        out[r.fields["warp"]].append(r)
    return out


class Divergence:
    """The earliest point at which two matched streams stop agreeing."""

    def __init__(self, category, stream, warp, index, sim_rec, rtl_rec, detail):
        self.category = category  # identity | field | timing | order | count
        self.stream = stream      # ISSUE | WB | WB_STALL
        self.warp = warp
        self.index = index
        self.sim_rec = sim_rec
        self.rtl_rec = rtl_rec
        self.detail = detail

    def sort_key(self):
        # Earliest by the sim's cycle; a missing side sorts by whichever exists.
        c = None
        if self.sim_rec is not None:
            c = self.sim_rec.cycle
        elif self.rtl_rec is not None:
            c = self.rtl_rec.cycle
        return (c if c is not None else 1 << 62, self.stream, self.index)


def compare_sequences(kind, sim_by_warp, rtl_by_warp, offset, ignore):
    """Per-warp sequence match. Returns (divergences, drift_rows).

    drift_rows: one row per matched pair -- (warp, index, unit, sim_cycle,
    rtl_cycle_normalized, drift, sim_rec, rtl_rec).
    """
    divergences = []
    drift_rows = []
    warps = sorted(set(sim_by_warp) | set(rtl_by_warp))
    for w in warps:
        s = sim_by_warp.get(w, [])
        r = rtl_by_warp.get(w, [])
        first_identity = None
        first_field = None
        first_timing = None
        n = min(len(s), len(r))
        for i in range(n):
            a, b = s[i], r[i]
            if a.key() != b.key():
                first_identity = Divergence(
                    "identity", kind, w, i, a, b,
                    "warp %d event #%d differs: sim %s vs rtl %s -- fields: %s"
                    % (w, i, a.label(), b.label(),
                       ", ".join(a.differing_fields(b, ignore))))
                break
            if first_field is None and a.identity(ignore) != b.identity(ignore):
                first_field = Divergence(
                    "field", kind, w, i, a, b,
                    "warp %d event #%d (%s): same event, differing fields: %s"
                    % (w, i, a.label(), ", ".join(a.differing_fields(b, ignore))))
            drift = (b.cycle - offset) - a.cycle
            unit = a.fields.get("unit", "-")
            drift_rows.append((w, i, unit, a.cycle, b.cycle - offset, drift, a, b))
            if drift != 0 and first_timing is None:
                first_timing = Divergence(
                    "timing", kind, w, i, a, b,
                    "warp %d event #%d (%s) at sim cycle %d, rtl cycle %d "
                    "(normalized): drift %+d"
                    % (w, i, a.label(), a.cycle, b.cycle - offset, drift))
        if first_identity is not None:
            divergences.append(first_identity)
        if first_field is not None:
            divergences.append(first_field)
        if first_timing is not None:
            divergences.append(first_timing)
        if first_identity is None and len(s) != len(r):
            longer = "sim" if len(s) > len(r) else "rtl"
            extra = (s if len(s) > len(r) else r)[n]
            divergences.append(Divergence(
                "count", kind, w, n,
                extra if longer == "sim" else None,
                extra if longer == "rtl" else None,
                "warp %d: sim has %d %s events, rtl has %d; first extra on %s: %s"
                % (w, len(s), kind, len(r), longer, extra.label())))
    return divergences, drift_rows


def compare_global_order(sim_issues, rtl_issues, ignore):
    """The cross-warp issue order, independent of cycles."""
    n = min(len(sim_issues), len(rtl_issues))
    for i in range(n):
        a, b = sim_issues[i], rtl_issues[i]
        if a.key() != b.key():
            return Divergence(
                "order", "ISSUE", a.fields["warp"], i, a, b,
                "global issue #%d: sim issued %s, rtl issued %s -- fields: %s"
                % (i, a.label(), b.label(), ", ".join(a.differing_fields(b, ignore))))
    return None


def compare_stalls(sim_stalls, rtl_stalls, offset):
    n = min(len(sim_stalls), len(rtl_stalls))
    for i in range(n):
        a, b = sim_stalls[i], rtl_stalls[i]
        if (b.cycle - offset) != a.cycle:
            return Divergence(
                "timing", "WB_STALL", None, i, a, b,
                "WB_STALL #%d: sim cycle %d, rtl cycle %d (normalized), drift %+d"
                % (i, a.cycle, b.cycle - offset, (b.cycle - offset) - a.cycle))
    if len(sim_stalls) != len(rtl_stalls):
        longer = "sim" if len(sim_stalls) > len(rtl_stalls) else "rtl"
        extra = (sim_stalls if longer == "sim" else rtl_stalls)[n]
        return Divergence(
            "count", "WB_STALL", None, n,
            extra if longer == "sim" else None, extra if longer == "rtl" else None,
            "sim has %d WB_STALL records, rtl has %d; first extra on %s at cycle %d"
            % (len(sim_stalls), len(rtl_stalls), longer, extra.cycle))
    return None


def issue_to_wb_latency(issues, wbs):
    """For each ISSUE with a destination, the cycles until the next WB that
    retires (warp, rd) from the same unit's client. Returns {unit: [lat...]}.

    A load's WB comes from the gather file (src 4) or the SMEM unit (src 5),
    both typed LDST, so the join is on unit type, not registration index.
    """
    by_key = collections.defaultdict(list)
    for r in wbs:
        by_key[(r.fields["warp"], r.fields["rd"], r.fields["unit"])].append(r.cycle)
    for k in by_key:
        by_key[k].sort()
    out = collections.defaultdict(list)
    for r in issues:
        f = r.fields
        if not f["has_rd"] or f["rd"] == 0:
            continue
        key = (f["warp"], f["rd"], f["unit"])
        cycles = by_key.get(key)
        if not cycles:
            continue
        # First WB strictly after the issue.
        lo, hi = 0, len(cycles)
        while lo < hi:
            mid = (lo + hi) // 2
            if cycles[mid] <= r.cycle:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(cycles):
            out[f["unit"]].append(cycles[lo] - r.cycle)
            del cycles[lo]
    return out


def histogram(values):
    c = collections.Counter(values)
    return ", ".join("%d×%d" % (k, c[k]) for k in sorted(c))


def summarize_drift(drift_rows):
    """Per (warp, unit): count, first/last/min/max drift, and the gap-delta
    histogram grouped by the unit of the PREVIOUS same-warp event -- the
    instruction whose latency the gap usually reflects."""
    per_wu = collections.OrderedDict()
    prev_by_warp = {}
    gap_after = collections.defaultdict(list)   # unit of previous event -> gap deltas
    gap_into = collections.defaultdict(list)    # unit of this event -> gap deltas
    for (w, i, unit, sc, rc, drift, a, b) in drift_rows:
        key = (w, unit)
        entry = per_wu.setdefault(key, {"n": 0, "first": drift, "last": drift,
                                        "min": drift, "max": drift})
        entry["n"] += 1
        entry["last"] = drift
        entry["min"] = min(entry["min"], drift)
        entry["max"] = max(entry["max"], drift)
        prev = prev_by_warp.get(w)
        if prev is not None:
            p_unit, p_drift = prev
            delta = drift - p_drift
            gap_after[p_unit].append(delta)
            gap_into[unit].append(delta)
        prev_by_warp[w] = (unit, drift)
    return per_wu, gap_after, gap_into


def print_context(title, trace, rec, n):
    print("    %s (%s):" % (title, trace.path))
    if rec is None:
        print("      (no record on this side)")
        return
    for line_no, text in trace.context(rec.line_no, n):
        marker = ">>" if line_no == rec.line_no else "  "
        print("      %s %6d: %s" % (marker, line_no, text))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_trace", help="the perf_sim backend's --issue-boundary-trace file")
    ap.add_argument("rtl_trace", help="the rtl backend's --issue-boundary-trace file")
    ap.add_argument("--offset", default="auto",
                    help="cycle-origin offset (rtl cycle - sim cycle); 'auto' anchors on "
                         "the first ISSUE record of each side (default)")
    ap.add_argument("--context", type=int, default=6,
                    help="records of context to print around the first divergence")
    ap.add_argument("--total-cycles-sim", type=int, default=None,
                    help="the sim run's reported 'Total cycles', for the total delta")
    ap.add_argument("--total-cycles-rtl", type=int, default=None,
                    help="the rtl run's reported 'Total cycles', for the total delta")
    ap.add_argument("--ignore-field", action="append", default=[],
                    help="exclude a record field (e.g. mask) from identity matching; repeatable")
    ap.add_argument("--drift-samples", type=int, default=12,
                    help="rows per warp in the drift-over-time table")
    ap.add_argument("--json", default=None, help="also write a machine-readable summary here")
    args = ap.parse_args()

    ignore = set(args.ignore_field)
    sim = Trace(args.sim_trace)
    rtl = Trace(args.rtl_trace)

    print("issue-stream diff")
    print("  sim: %s  (%d records)" % (sim.path, len(sim.records)))
    print("  rtl: %s  (%d records)" % (rtl.path, len(rtl.records)))

    config_mismatch = {k: (sim.config.get(k), rtl.config.get(k))
                       for k in sorted(set(sim.config) | set(rtl.config))
                       if sim.config.get(k) != rtl.config.get(k)}
    if config_mismatch:
        print("  WARNING: CONFIG differs -- the geometries are not the same machine:")
        for k, (a, b) in config_mismatch.items():
            print("    %s: sim=%s rtl=%s" % (k, a, b))

    sim_issues = sim.stream("ISSUE")
    rtl_issues = rtl.stream("ISSUE")
    sim_wbs = sim.stream("WB")
    rtl_wbs = rtl.stream("WB")
    sim_stalls = sim.stream("WB_STALL")
    rtl_stalls = rtl.stream("WB_STALL")

    # ---- cycle-origin normalization -------------------------------------
    if args.offset == "auto":
        # Anchor on the first ISSUE of the warp the SIM issues first, matched
        # to that same warp's first ISSUE on the RTL side -- not on the first
        # record of each file, which would fold a different first-pick warp
        # (an ORDER divergence, reported as such) into the offset.
        sim_w = per_warp(sim_issues)
        rtl_w = per_warp(rtl_issues)
        anchor_warp = sim_issues[0].fields["warp"] if sim_issues else None
        if anchor_warp is None or anchor_warp not in rtl_w:
            print("  cannot anchor: no ISSUE records for a common warp (sim %d, rtl %d "
                  "records)" % (len(sim_issues), len(rtl_issues)))
            offset = 0
        else:
            a0, b0 = sim_w[anchor_warp][0], rtl_w[anchor_warp][0]
            offset = b0.cycle - a0.cycle
            print("  cycle-origin offset: rtl = sim %+d  (anchored on warp %d's first ISSUE: "
                  "sim cycle %d, rtl cycle %d; %s)"
                  % (offset, anchor_warp, a0.cycle, b0.cycle,
                     "the same instruction" if a0.key() == b0.key()
                     else "DIFFERENT instructions"))
            if rtl_issues[0].fields["warp"] != anchor_warp:
                print("  note: the rtl's first ISSUE overall is warp %d at its cycle %d "
                      "(sim's is warp %d) -- see the ORDER divergence"
                      % (rtl_issues[0].fields["warp"], rtl_issues[0].cycle, anchor_warp))
    else:
        offset = int(args.offset, 0)
        print("  cycle-origin offset: rtl = sim %+d  (given)" % offset)
    print("  (every rtl cycle below is reported normalized: rtl - %d)" % offset)

    # ---- the comparisons ---------------------------------------------------
    divergences = []
    d_issue, issue_drift = compare_sequences(
        "ISSUE", per_warp(sim_issues), per_warp(rtl_issues), offset, ignore)
    divergences += d_issue
    d_wb, wb_drift = compare_sequences(
        "WB", per_warp(sim_wbs), per_warp(rtl_wbs), offset, ignore)
    divergences += d_wb
    d_order = compare_global_order(sim_issues, rtl_issues, ignore)
    if d_order is not None:
        divergences.append(d_order)
    d_stall = compare_stalls(sim_stalls, rtl_stalls, offset)
    if d_stall is not None:
        divergences.append(d_stall)
    divergences.sort(key=lambda d: d.sort_key())

    # ---- first divergence ----------------------------------------------------
    print()
    if not divergences:
        print("FIRST DIVERGENCE: none -- the two streams agree record for record")
    else:
        first = divergences[0]
        print("FIRST DIVERGENCE: %s / %s" % (first.category.upper(), first.stream))
        print("  %s" % first.detail)
        print_context("sim", sim, first.sim_rec, args.context)
        print_context("rtl", rtl, first.rtl_rec, args.context)
        if len(divergences) > 1:
            print("  other first-per-category/stream divergences:")
            for d in divergences[1:]:
                print("    %-8s %-8s %s" % (d.category, d.stream, d.detail))

    # ---- event census --------------------------------------------------------
    print()
    print("EVENT CENSUS")
    print("  %-10s %8s %8s" % ("stream", "sim", "rtl"))
    for name, a, b in (("ISSUE", sim_issues, rtl_issues), ("WB", sim_wbs, rtl_wbs),
                       ("WB_STALL", sim_stalls, rtl_stalls)):
        print("  %-10s %8d %8d" % (name, len(a), len(b)))
    for name, a, b in (("ISSUE", sim_issues, rtl_issues), ("WB", sim_wbs, rtl_wbs)):
        ca = collections.Counter(r.fields["unit"] for r in a)
        cb = collections.Counter(r.fields["unit"] for r in b)
        for u in UNITS:
            if ca[u] or cb[u]:
                print("    %-8s %-8s %8d %8d" % (name, u, ca[u], cb[u]))

    # ---- issue -> writeback latency per unit -----------------------------------
    print()
    print("ISSUE->WB LATENCY (cycles from the ISSUE record to the WB retiring its rd; "
          "histogram value×count)")
    lat_sim = issue_to_wb_latency(sim_issues, sim_wbs)
    lat_rtl = issue_to_wb_latency(rtl_issues, rtl_wbs)
    for u in UNITS:
        if lat_sim.get(u) or lat_rtl.get(u):
            print("  %-8s sim: %s" % (u, histogram(lat_sim.get(u, [])) or "-"))
            print("  %-8s rtl: %s" % ("", histogram(lat_rtl.get(u, [])) or "-"))

    # ---- drift ---------------------------------------------------------------
    per_wu, gap_after, gap_into = summarize_drift(issue_drift)
    print()
    print("ISSUE DRIFT per warp per unit (rtl - sim, normalized; over the matched prefix)")
    print("  %-5s %-9s %6s %7s %7s %7s %7s" % ("warp", "unit", "n", "first", "last", "min", "max"))
    for (w, u), e in per_wu.items():
        print("  %-5d %-9s %6d %+7d %+7d %+7d %+7d"
              % (w, u, e["n"], e["first"], e["last"], e["min"], e["max"]))

    print()
    print("ISSUE GAP GROWTH: how much the issue-to-issue gap (same warp) grew in rtl, "
          "grouped by the unit of the PREVIOUS issue (histogram delta×count)")
    for u in UNITS:
        if gap_after.get(u):
            print("  after %-8s %s" % (u, histogram(gap_after[u])))
    print("  ... and by the unit of the issue the gap leads INTO:")
    for u in UNITS:
        if gap_into.get(u):
            print("  into  %-8s %s" % (u, histogram(gap_into[u])))

    print()
    print("ISSUE DRIFT OVER TIME (sampled per warp)")
    by_warp_rows = collections.defaultdict(list)
    for row in issue_drift:
        by_warp_rows[row[0]].append(row)
    for w in sorted(by_warp_rows):
        rows = by_warp_rows[w]
        step = max(1, len(rows) // max(1, args.drift_samples))
        picks = list(range(0, len(rows), step))
        if picks[-1] != len(rows) - 1:
            picks.append(len(rows) - 1)
        print("  warp %d: %d matched issues" % (w, len(rows)))
        print("    %6s %9s %9s %7s  %s" % ("#", "sim_cyc", "rtl_cyc", "drift", "event"))
        for i in picks:
            (_, idx, unit, sc, rc, drift, a, b) = rows[i]
            print("    %6d %9d %9d %+7d  %s" % (idx, sc, rc, drift, a.label()))

    wb_per_wu, _, _ = summarize_drift(wb_drift)
    print()
    print("WB DRIFT per warp per unit (rtl - sim, normalized; over the matched prefix)")
    print("  %-5s %-9s %6s %7s %7s %7s %7s" % ("warp", "unit", "n", "first", "last", "min", "max"))
    for (w, u), e in wb_per_wu.items():
        print("  %-5d %-9s %6d %+7d %+7d %+7d %+7d"
              % (w, u, e["n"], e["first"], e["last"], e["min"], e["max"]))

    # ---- totals ----------------------------------------------------------------
    print()
    print("TOTALS")
    sim_last = max((r.cycle for r in sim.records), default=None)
    rtl_last = max((r.cycle for r in rtl.records), default=None)
    if sim_last is not None and rtl_last is not None:
        print("  last event:   sim cycle %d, rtl cycle %d (normalized), delta %+d"
              % (sim_last, rtl_last - offset, (rtl_last - offset) - sim_last))
    if args.total_cycles_sim is not None and args.total_cycles_rtl is not None:
        delta = args.total_cycles_rtl - args.total_cycles_sim
        print("  total cycles: sim %d, rtl %d, delta %+d (raw, before any normalization)"
              % (args.total_cycles_sim, args.total_cycles_rtl, delta))
        if rtl_last is not None:
            print("  rtl tail after its last event: %d cycles (launch step + settle window "
                  "+ any un-recorded drain)" % (args.total_cycles_rtl - rtl_last))
        if sim_last is not None:
            print("  sim tail after its last event: %d cycles"
                  % (args.total_cycles_sim - sim_last))

    verdict = "DIVERGED" if divergences else "MATCH"
    print()
    print("VERDICT: %s (%d divergence%s)" % (verdict, len(divergences),
                                             "" if len(divergences) == 1 else "s"))

    if args.json:
        first = divergences[0] if divergences else None
        summary = {
            "verdict": verdict,
            "offset": offset,
            "config_mismatch": config_mismatch,
            "events": {"sim": {"ISSUE": len(sim_issues), "WB": len(sim_wbs),
                               "WB_STALL": len(sim_stalls)},
                       "rtl": {"ISSUE": len(rtl_issues), "WB": len(rtl_wbs),
                               "WB_STALL": len(rtl_stalls)}},
            "first_divergence": None if first is None else {
                "category": first.category, "stream": first.stream,
                "warp": first.warp, "index": first.index, "detail": first.detail,
                "sim_cycle": None if first.sim_rec is None else first.sim_rec.cycle,
                "rtl_cycle": None if first.rtl_rec is None else first.rtl_rec.cycle - offset,
            },
            "issue_drift": [{"warp": w, "unit": u, **e} for (w, u), e in per_wu.items()],
            "wb_drift": [{"warp": w, "unit": u, **e} for (w, u), e in wb_per_wu.items()],
            "issue_to_wb_latency": {
                "sim": {u: dict(collections.Counter(v)) for u, v in lat_sim.items()},
                "rtl": {u: dict(collections.Counter(v)) for u, v in lat_rtl.items()}},
            "last_event": {"sim": sim_last,
                           "rtl": None if rtl_last is None else rtl_last - offset},
            "total_cycles": {"sim": args.total_cycles_sim, "rtl": args.total_cycles_rtl},
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")

    return 1 if divergences else 0


if __name__ == "__main__":
    sys.exit(main())
