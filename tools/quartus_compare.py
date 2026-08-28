#!/usr/bin/env python3
"""Fit-report comparator for the RTL tree: per-entity resource census and diff.

The RTL evaluation axes are gate pass/fail, resource cost and Fmax
(rtl/CLAUDE.md rule 6). This tool reads Quartus fit reports (<rev>.fit.rpt,
as harvested into rtl/synth/probes/results/<job>/) and answers the two
questions an area or timing round asks of them:

  * WHERE are the ALMs / registers / DSPs / block bits in this netlist?
    (the "Fitter Resource Utilization by Entity" table as a tree)
  * WHAT MOVED between two fits, entity by entity?

Usage:
    quartus_compare.py summary <fit.rpt | results-dir>...
        (headline totals, worst setup slack, the routing line -- peak
         interconnect total/H/V, the router's quit region from a sibling
         run.log, virtual-pin cells -- and the DE-10 Nano gap)
    quartus_compare.py entity  <fit.rpt | results-dir> [--depth N] [--min-alm X]
                               [--match SUBSTR] [--sort alm|own|regs|dsp]
    quartus_compare.py diff    <base.fit.rpt | dir> <new.fit.rpt | dir>
                               [--depth N] [--min-delta X] [--match SUBSTR]
    quartus_compare.py census  <results-dir | paths_pairs.rpt>... [--top N]
    ... [--json]

`census` is the timing half of a round's verdict (rtl_timing_closure_playbook.md
§4.1): for each `<rev>.paths_pairs_<corner>.rpt` it groups the worst pairs by
ENDPOINT register with `[index]` and `~DUPLICATE` suffixes stripped, reporting
each family's pair count and worst slack, plus the launch-register census.

A results directory is accepted anywhere a report path is: the tool picks the
single <rev>.fit.rpt inside it and, when present, the sibling <rev>.sta.summary
for the worst setup slack.

Entities are keyed by their INSTANCE path (module names stripped), so a
re-pointed instance -- `fifo_reg:u_simt_fifo` becoming `fifo_mlab:u_simt_fifo`
-- diffs as one row with both module names shown, not as a removal plus an
addition. `alm` is Quartus's "ALMs needed" (inclusive of children); `own` is
the entity's own share, the parenthesised figure in the report. Memory LABs
(MLABs) are ALMs spent as memory and are already inside `alm`; the
`alm_memory` column shows that share.

The DE-10 Nano gap line uses the project target's ceilings
(5CSEBA6: 41,910 ALM / 112 DSP / 553 M10K, resources/fpga_resource_budget.md).
"""

import argparse
import glob
import json
import os
import re
import sys

A6 = {"alm": 41910, "dsp": 112, "m10k": 553}


# --------------------------------------------------------------------------
# Locating and parsing reports
# --------------------------------------------------------------------------

def resolve_report(path):
    """A fit.rpt path, or a directory holding exactly one."""
    if os.path.isdir(path):
        cands = sorted(glob.glob(os.path.join(path, "*.fit.rpt")))
        if len(cands) != 1:
            sys.exit(f"{path}: expected exactly one *.fit.rpt, found {len(cands)}")
        return cands[0]
    if not os.path.exists(path):
        sys.exit(f"{path}: no such file")
    return path


def _int(s):
    s = s.strip().replace(",", "")
    return int(s) if s else 0


def _pair(cell):
    """'75900.6 (2195.0)' -> (75900.6, 2195.0); a bare number -> (n, 0)."""
    m = re.match(r"\s*([\d.,]+)\s*(?:\(([\d.,]+)\))?", cell)
    if not m:
        return 0.0, 0.0
    a = float(m.group(1).replace(",", ""))
    b = float(m.group(2).replace(",", "")) if m.group(2) else 0.0
    return a, b


def parse_headline(text, fit_rpt_path):
    """Totals from the Fitter Summary / Resource Usage Summary sections."""
    out = {}
    pats = {
        "alm": r"ALMs needed \[=A-B\+C\]\s*;\s*([\d,]+)",
        "alm_placed": r"\[A\] ALMs used in final placement \[=a\+b\+c\+d\]\s*;\s*([\d,]+)",
        "alm_memory": r"\[d\] ALMs used for memory \(up to half of total ALMs\)\s*;\s*([\d,]+)",
        "alm_recoverable": r"\[B\] Estimate of ALMs recoverable by dense packing\s*;\s*([\d,]+)",
        "registers": r"Dedicated logic registers\s*;\s*([\d,]+)",
        "mlab": r"--\s*Memory LABs \(up to half of total LABs\)\s*;\s*([\d,]+)",
        "labs": r"Total LABs:\s*partially or completely used\s*;\s*([\d,]+)",
        "m10k": r"M10K blocks\s*;\s*([\d,]+)\s*/",
        "dsp": r"Total DSP Blocks\s*;\s*([\d,]+)\s*/",
        "aluts": r"Combinational ALUT usage for logic\s*;\s*([\d,]+)",
        "block_bits": r"Total block memory bits\s*;\s*([\d,]+)\s*/",
    }
    for key, pat in pats.items():
        m = re.search(pat, text)
        if m:
            out[key] = _int(m.group(1))
    m = re.search(r";\s*Device\s*;\s*(\S+)", text)
    out["device"] = m.group(1) if m else "?"
    m = re.search(r"Fitter Status\s*;\s*(\S+)", text)
    out["fitter_status"] = m.group(1) if m else "?"
    m = re.search(r"Top-level Entity Name\s*;\s*(\S+)", text)
    out["top"] = m.group(1) if m else "?"
    m = re.search(r"Revision Name\s*;\s*(\S+)", text)
    out["rev"] = m.group(1) if m else "?"
    # Routing pressure: the fitter's peak interconnect usage (total / H / V) is
    # the number that separates a routed fit from a router quit -- the vertical
    # channels saturate first around an M10K column stack -- and the virtual
    # pins of a probe top are placed as real cells, so they are counted too.
    m = re.search(r"Peak interconnect usage \(total/H/V\)\s*;\s*([\d.]+)%\s*/\s*([\d.]+)%\s*/\s*([\d.]+)%", text)
    if m:
        out["peak_interconnect"] = tuple(float(v) for v in m.groups())
    m = re.search(r"Total virtual pins\s*;\s*([\d,]+)", text)
    if m:
        out["virtual_pins"] = _int(m.group(1))
    m = re.search(r"ALMs containing virtual pins\s*;\s*([\d,]+)\s*/", text)
    if m:
        out["virtual_pin_alms"] = _int(m.group(1))
    # The router's quit region, from the sibling run.log when the flow kept one.
    log = os.path.join(os.path.dirname(fit_rpt_path), "run.log")
    if os.path.exists(log):
        m = re.search(r"peak interconnect usage is (\d+)% .* from location (\S+) to location (\S+)",
                      open(log, errors="replace").read())
        if m:
            out["router_peak"] = (int(m.group(1)), m.group(2), m.group(3))
    # Worst setup slack from the sibling STA summary, when the flow got there.
    sta = re.sub(r"\.fit\.rpt$", ".sta.summary", fit_rpt_path)
    if os.path.exists(sta):
        worst = None
        for block in re.split(r"\n\s*\n", open(sta, errors="replace").read()):
            t = re.search(r"Type\s*:\s*(.+)", block)
            s = re.search(r"Slack\s*:\s*(-?[\d.]+)", block)
            if t and s and "Setup" in t.group(1):
                v = float(s.group(1))
                worst = v if worst is None else min(worst, v)
        if worst is not None:
            out["worst_setup_slack_ns"] = worst
    return out


def parse_entities(text):
    """The 'Fitter Resource Utilization by Entity' table as a list of dicts.

    Each row: depth, name ('module:instance'), instance path key, module,
    inclusive/own ALM, memory ALMs, ALUTs, registers, block bits, DSP.
    """
    lines = text.split("\n")
    heads = [i for i, l in enumerate(lines)
             if "Fitter Resource Utilization by Entity" in l and l.startswith(";")]
    if not heads:
        return []
    start = heads[0]
    # Column positions come from the header row: report vintages differ (an
    # `M10Ks` column appears in some), so nothing is addressed by position.
    col = {}
    rows = []
    stack = []  # instance names by depth, for the path key
    for l in lines[start + 1:]:
        if l.startswith("+"):
            if rows:
                break
            continue
        if not l.startswith(";"):
            continue
        c = l.split(";")
        if "Compilation Hierarchy Node" in l:
            col = {name.strip(): i for i, name in enumerate(c)}
            continue
        if not col or len(c) < len(col) - 1:
            continue

        def cell(label):
            i = col.get(label)
            return c[i] if i is not None and i < len(c) else ""

        raw = c[1].rstrip()
        depth = (len(raw) - len(raw.lstrip(" "))) // 3
        name = raw.strip().strip("|")
        module, _, inst = name.partition(":")
        if not inst:
            inst, module = module, ""
        del stack[depth:]
        stack.append(inst)
        alm, own = _pair(cell("ALMs needed [=A-B+C]"))
        mem, _ = _pair(cell("ALMs used for memory"))
        aluts, _ = _pair(cell("Combinational ALUTs"))
        regs, regs_own = _pair(cell("Dedicated Logic Registers"))
        bits, _ = _pair(cell("Block Memory Bits"))
        m10k, _ = _pair(cell("M10Ks"))
        dsp, dsp_own = _pair(cell("DSP Blocks"))
        rows.append({
            "depth": depth, "name": name, "key": "/".join(stack),
            "module": module, "inst": inst,
            "alm": alm, "own": own, "alm_memory": mem, "aluts": aluts,
            "regs": regs, "regs_own": regs_own, "block_bits": bits,
            "m10k": m10k, "dsp": dsp, "dsp_own": dsp_own,
        })
    return rows


def load(path):
    rpt = resolve_report(path)
    text = open(rpt, errors="replace").read()
    return {"path": rpt, "headline": parse_headline(text, rpt),
            "entities": parse_entities(text)}


def parse_pairs(path):
    """Family census of one paths_pairs report: (n, families, launches)."""
    fam, launch, n = {}, {}, 0
    for l in open(path, errors="replace").read().split("\n"):
        if not l.startswith(";"):
            continue
        c = [x.strip() for x in l.split(";")]
        if len(c) < 4:
            continue
        try:
            slack = float(c[1])
        except ValueError:
            continue
        dst = re.sub(r"~DUPLICATE.*", "", re.sub(r"\[\d+\]", "", c[3]))
        src = re.sub(r"~.*", "", re.sub(r"\[\d+\]", "", c[2]))
        cnt, worst = fam.get(dst, (0, slack))
        fam[dst] = (cnt + 1, min(worst, slack))
        launch[src] = launch.get(src, 0) + 1
        n += 1
    return n, fam, launch


def census_paths(arg):
    if os.path.isdir(arg):
        return sorted(glob.glob(os.path.join(arg, "*.paths_pairs_*.rpt")))
    return [arg]


def print_census(path, top):
    n, fam, launch = parse_pairs(path)
    print(f"{path}: {n} pairs")
    for d, (cnt, w) in sorted(fam.items(), key=lambda kv: kv[1][1])[:top]:
        print(f"  {w:+8.3f}  x{cnt:<5} {d}")
    heads = sorted(launch.items(), key=lambda kv: -kv[1])[:5]
    print("  launches: " + ", ".join(f"{s.rsplit('|', 1)[-1]} x{c}" for s, c in heads))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def gap_line(h):
    parts = []
    for k in ("alm", "dsp", "m10k"):
        if k in h:
            parts.append(f"{k} {h[k]:,}/{A6[k]:,} ({100.0 * h[k] / A6[k]:.0f}%,"
                         f" {h[k] - A6[k]:+,})")
    return "DE-10 Nano A6 gap: " + "  ".join(parts)


def print_summary(rep):
    h = rep["headline"]
    print(f"{rep['path']}")
    print(f"  {h.get('top', '?')} ({h.get('rev', '?')}) on {h.get('device', '?')}"
          f" -- fitter {h.get('fitter_status', '?')}")
    line = (f"  ALM {h.get('alm', 0):,} (placed {h.get('alm_placed', 0):,},"
            f" memory {h.get('alm_memory', 0):,}, recoverable {h.get('alm_recoverable', 0):,})"
            f"  regs {h.get('registers', 0):,}  ALUTs {h.get('aluts', 0):,}")
    print(line)
    print(f"  M10K {h.get('m10k', 0):,}  MLAB {h.get('mlab', 0):,}  DSP {h.get('dsp', 0):,}"
          f"  block bits {h.get('block_bits', 0):,}"
          + (f"  worst setup {h['worst_setup_slack_ns']:+.3f} ns"
             if "worst_setup_slack_ns" in h else "  (no STA summary)"))
    if "peak_interconnect" in h or "virtual_pins" in h:
        parts = []
        if "peak_interconnect" in h:
            t, hh, v = h["peak_interconnect"]
            parts.append(f"peak interconnect {t:.1f}% (H {hh:.1f}% / V {v:.1f}%)")
        if "router_peak" in h:
            pk, a, b = h["router_peak"]
            verb = "router quit at" if h.get("fitter_status") != "Successful" else "router peak est."
            parts.append(f"{verb} {pk}% in {a}..{b}")
        if "virtual_pins" in h:
            parts.append(f"virtual pins {h['virtual_pins']:,}"
                         + (f" in {h['virtual_pin_alms']:,} ALMs" if "virtual_pin_alms" in h else ""))
        print("  " + "  ".join(parts))
    print("  " + gap_line(h))


def print_entities(rep, depth, min_alm, match, sort_key):
    rows = [r for r in rep["entities"]
            if r["depth"] <= depth and r["alm"] >= min_alm
            and (not match or match in r["key"] or match in r["name"])]
    if sort_key != "tree":
        rows.sort(key=lambda r: -r[sort_key])
    print(f"{'ALM':>9} {'own':>8} {'memALM':>7} {'regs':>8} {'DSP':>4}  entity")
    for r in rows:
        indent = "  " * r["depth"] if sort_key == "tree" else ""
        print(f"{r['alm']:9,.0f} {r['own']:8,.0f} {r['alm_memory']:7,.0f}"
              f" {r['regs']:8,.0f} {r['dsp']:4.0f}  {indent}{r['name']}")


def diff_rows(base, new):
    b = {r["key"]: r for r in base["entities"]}
    n = {r["key"]: r for r in new["entities"]}
    out = []
    for key in sorted(set(b) | set(n)):
        rb, rn = b.get(key), n.get(key)
        z = {"alm": 0.0, "own": 0.0, "regs": 0.0, "dsp": 0.0, "alm_memory": 0.0,
             "block_bits": 0.0, "module": "-", "name": "-", "depth": 0}
        rb = rb or dict(z, depth=(rn or z)["depth"])
        rn = rn or dict(z, depth=rb["depth"])
        row = {"key": key, "depth": max(rb["depth"], rn["depth"]),
               "base_module": rb["module"], "new_module": rn["module"],
               "inst": (rn.get("inst") or rb.get("inst") or key.rsplit("/", 1)[-1])}
        for k in ("alm", "own", "regs", "dsp", "alm_memory", "block_bits"):
            row["base_" + k] = rb[k]
            row["new_" + k] = rn[k]
            row["d_" + k] = rn[k] - rb[k]
        out.append(row)
    return out


def print_diff(base, new, depth, min_delta, match):
    hb, hn = base["headline"], new["headline"]
    print(f"base: {base['path']}\nnew:  {new['path']}")
    for k in ("alm", "alm_memory", "registers", "mlab", "m10k", "dsp"):
        if k in hb or k in hn:
            print(f"  {k:>10}: {hb.get(k, 0):>9,} -> {hn.get(k, 0):>9,}"
                  f"  ({hn.get(k, 0) - hb.get(k, 0):+,})")
    if "worst_setup_slack_ns" in hb or "worst_setup_slack_ns" in hn:
        sb, sn = hb.get("worst_setup_slack_ns"), hn.get("worst_setup_slack_ns")
        fmt = lambda v: f"{v:+.3f}" if v is not None else "n/a"
        d = f" ({sn - sb:+.3f})" if sb is not None and sn is not None else ""
        print(f"  {'setup ns':>10}: {fmt(sb):>9} -> {fmt(sn):>9}{d}")
    print("  new " + gap_line(hn))
    rows = [r for r in diff_rows(base, new)
            if r["depth"] <= depth and abs(r["d_alm"]) >= min_delta
            and (not match or match in r["key"])]
    rows.sort(key=lambda r: -abs(r["d_alm"]))
    print(f"\n{'dALM':>8} {'base':>8} {'new':>8} {'dOwn':>7} {'dRegs':>7} {'dDSP':>5}  entity")
    for r in rows:
        mod = (r["new_module"] if r["new_module"] == r["base_module"]
               else f"{r['base_module'] or '-'}->{r['new_module'] or '-'}")
        label = f"{mod}:{r['inst']}" if mod else r["inst"]
        print(f"{r['d_alm']:+8,.0f} {r['base_alm']:8,.0f} {r['new_alm']:8,.0f}"
              f" {r['d_own']:+7,.0f} {r['d_regs']:+7,.0f} {r['d_dsp']:+5.0f}"
              f"  {label}  [{r['key']}]")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="headline totals per report")
    s.add_argument("reports", nargs="+")
    e = sub.add_parser("entity", help="per-entity tree for one report")
    e.add_argument("report")
    e.add_argument("--depth", type=int, default=3)
    e.add_argument("--min-alm", type=float, default=100)
    e.add_argument("--match")
    e.add_argument("--sort", choices=["tree", "alm", "own", "regs", "dsp"], default="tree")
    d = sub.add_parser("diff", help="entity-by-entity delta between two reports")
    d.add_argument("base")
    d.add_argument("new")
    d.add_argument("--depth", type=int, default=4)
    d.add_argument("--min-delta", type=float, default=25)
    d.add_argument("--match")
    c = sub.add_parser("census", help="endpoint-family census of paths_pairs reports")
    c.add_argument("reports", nargs="+")
    c.add_argument("--top", type=int, default=8)
    for p in (s, e, d, c):
        p.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    if args.cmd == "summary":
        reps = [load(p) for p in args.reports]
        if args.json:
            print(json.dumps([r["headline"] | {"path": r["path"]} for r in reps], indent=2))
        else:
            for r in reps:
                print_summary(r)
    elif args.cmd == "entity":
        rep = load(args.report)
        if args.json:
            print(json.dumps({"headline": rep["headline"], "entities": rep["entities"]}, indent=2))
        else:
            print_summary(rep)
            print()
            print_entities(rep, args.depth, args.min_alm, args.match, args.sort)
    elif args.cmd == "census":
        for arg in args.reports:
            for path in census_paths(arg):
                if args.json:
                    n, fam, launch = parse_pairs(path)
                    print(json.dumps({"path": path, "pairs": n,
                                      "families": {k: {"pairs": v[0], "worst": v[1]} for k, v in fam.items()},
                                      "launches": launch}, indent=2))
                else:
                    print_census(path, args.top)
    else:
        base, new = load(args.base), load(args.new)
        if args.json:
            print(json.dumps({"base": base["headline"], "new": new["headline"],
                              "entities": diff_rows(base, new)}, indent=2))
        else:
            print_diff(base, new, args.depth, args.min_delta, args.match)
    return 0


if __name__ == "__main__":
    sys.exit(main())
