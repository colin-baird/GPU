#!/usr/bin/env python3
"""Summarize .claude/logs/tool_timing.jsonl into a wall-clock breakdown.

Companion to log_tool_timing.py. The logger writes one JSONL line per hook
firing (start/end/stop/submit/subagent_start/subagent_stop); this script
reconstructs each session's timeline and attributes active wall-clock time to
disjoint buckets WITHOUT double-counting.

Why the previous (tree/session-rollup) model was wrong for this log
-------------------------------------------------------------------
Subagent tool calls fire the PARENT's PreToolUse/PostToolUse hooks, so they are
logged under the SAME session_id as the parent, with start/end timestamps that
fall INSIDE the enclosing `Agent` tool interval. Measured on the current log:
2,459 leaf-tool calls are nested inside a same-session `Agent` interval, while
only 1 of 30 sessions ever begins inside another session's `Agent` interval.
Subagents therefore do NOT get their own session_id here; the old assumption
("each agent is its own session_id, roll descendants into a tree") leaves the
`Agent` wrapper undropped, which both double-counts nested tool time in the
per-tool sums AND mislabels subagent model-generation as "tool wait".

The fix: an `Agent` interval is a CONTAINER, not a leaf. Classify every instant
of wall-clock by its INNERMOST active interval, so each instant lands in exactly
one bucket:

  tool execution      a leaf tool (Bash/Read/Edit/...) is active
  human wait          a blocking-on-human tool is active (AskUserQuestion,
                      ExitPlanMode, EnterPlanMode) and no leaf tool is
  subagent generation an `Agent` container is active but no leaf tool is
                      (the subagent is thinking)
  main generation     inside a turn but none of the above is active
                      (the main agent is thinking)
  idle                outside any turn (waiting on the human between prompts)

Tool execution is split into main-agent vs subagent by whether the leaf
interval is contained in an `Agent` interval. The union math is overlap-safe,
so concurrent subagents (this log peaks at 11) never inflate a bucket.

Known limitation: the rare genuinely-separate child session (1 here) is counted
on its own AND as subagent-generation time in the parent's `Agent` interval.
With agent_transcript_path one could attribute it precisely; the magnitude
(~21 events) does not justify it.

Usage:
  python3 summarize_tool_timing.py [--log PATH] [--by-session] [--by-tool]
"""
import argparse
import collections
import json
import os
import re
from pathlib import Path

# Leaf tools that block on the human rather than doing machine work.
HUMAN_WAIT_TOOLS = {"AskUserQuestion", "ExitPlanMode", "EnterPlanMode"}
# Container tools: wrap a whole subagent run.
CONTAINER_TOOLS = {"Agent", "Task"}

# Bash command -> coarse bucket, for the --by-tool view.
BASH_PATTERNS = [
    (re.compile(r"\brun_workload_benchmarks\.sh\b"), "bash:benchmarks"),
    (re.compile(r"\bbench_compare\.py\b"),           "bash:benchmarks"),
    (re.compile(r"\bctest\b"),                       "bash:ctest"),
    (re.compile(r"\bcmake\s+--build\b"),             "bash:cmake-build"),
    (re.compile(r"\bcmake\s+-B\b"),                  "bash:cmake-config"),
    (re.compile(r"\b(rg|grep|find)\b"),              "bash:search"),
    (re.compile(r"\bgit\b"),                         "bash:git"),
    (re.compile(r"/sim/tests/test_"),                "bash:sim-tests"),
]


def bash_bucket(tool_input):
    cmd = (tool_input or {}).get("command", "").strip()
    if not cmd:
        return "bash:other"
    for pat, label in BASH_PATTERNS:
        if pat.search(cmd):
            return label
    return "bash:" + cmd.split()[0]


# ---- interval algebra (lists of (start, end); helpers keep them disjoint) ----

def merge(intervals):
    ivs = sorted((s, e) for s, e in intervals if e > s)
    if not ivs:
        return []
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def length(intervals):
    return sum(e - s for s, e in merge(intervals))


def intersect(a, b):
    a, b = merge(a), merge(b)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(a, b):
    a, b = merge(a), merge(b)
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur:
                continue
            if bs >= e:
                break
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return out


# ---------------------------------- core ----------------------------------

def load(log_path):
    events = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def session_intervals(evs):
    """Match start/end pairs and derive turns for one session's events."""
    evs = sorted(evs, key=lambda x: x["ts"])
    opens = {}
    container, leaves = [], []  # leaves: (start, end, tool, input)
    for e in evs:
        if e["kind"] == "start":
            opens[e.get("tool_use_id", "")] = e
        elif e["kind"] == "end":
            s = opens.pop(e.get("tool_use_id", ""), None)
            if not s or e["ts"] < s["ts"]:
                continue
            tool = s.get("tool", "") or e.get("tool", "") or "?"
            if tool in CONTAINER_TOOLS:
                container.append((s["ts"], e["ts"]))
            else:
                leaves.append((s["ts"], e["ts"], tool, s.get("input", {})))

    merged_container = merge(container)

    def nested(t):
        return any(a <= t <= b for a, b in merged_container)

    leaf_tool, leaf_human, per_tool = [], [], []
    for s, e, tool, inp in leaves:
        is_nested = nested(s)
        per_tool.append((tool, s, e, is_nested, inp))
        (leaf_human if tool in HUMAN_WAIT_TOOLS else leaf_tool).append((s, e))

    # Turns: submit -> stop (tolerate a missing trailing stop and stray stops).
    turns, turn_start = [], None
    last_ts = evs[-1]["ts"] if evs else 0
    for e in evs:
        if e["kind"] == "submit" and turn_start is None:
            turn_start = e["ts"]
        elif e["kind"] == "stop" and turn_start is not None:
            turns.append((turn_start, e["ts"]))
            turn_start = None
    if turn_start is not None:
        turns.append((turn_start, last_ts))

    return {
        "leaf_tool": leaf_tool,
        "leaf_human": leaf_human,
        "container": container,
        "turns": turns,
        "per_tool": per_tool,
        "span": (evs[0]["ts"], last_ts) if evs else None,
        "n_turns": len(turns),
    }


def classify(si):
    """Disjoint bucket lengths (seconds) for one session, innermost wins.

    The five buckets are constructed to partition the in-turn time exactly, so
    they sum to it with no gaps or overlaps. Tool time is split main vs subagent
    by container overlap (a leaf tool overlapping an `Agent` interval is the
    subagent's, since the main agent is blocked while the container runs), not
    by start-timestamp containment -- that keeps the partition consistent with
    the timeline carving below.
    """
    turns = merge(si["turns"])

    # Clip activity to within-turn so stray events can't inflate buckets.
    tool = intersect(si["leaf_tool"], turns)
    human = intersect(si["leaf_human"], turns)
    container = intersect(si["container"], turns)

    human_only = subtract(human, tool)              # human wait, no tool running
    sub_tool = intersect(tool, container)           # leaf tool inside a container
    main_tool = subtract(tool, container)           # leaf tool at top level
    busy = merge(tool + human_only)
    subagent_think = subtract(container, busy)       # container time, nothing leaf
    main_think = subtract(turns, merge(busy + container))

    span = (si["span"][1] - si["span"][0]) if si["span"] else 0
    return {
        "tool_main": length(main_tool),
        "tool_subagent": length(sub_tool),
        "human_wait": length(human_only),
        "subagent_think": length(subagent_think),
        "main_think": length(main_think),
        "idle": max(0.0, span - length(turns)),
    }


def fmt(s):
    h, m, sec = int(s // 3600), int((s % 3600) // 60), s % 60
    if h:
        return f"{h}h {m}m {sec:.0f}s"
    if m:
        return f"{m}m {sec:.0f}s"
    return f"{sec:.1f}s"


def main():
    default_log = Path(
        os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2])
    ) / ".claude" / "logs" / "tool_timing.jsonl"
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(default_log))
    ap.add_argument("--by-session", action="store_true")
    ap.add_argument("--by-tool", action="store_true")
    args = ap.parse_args()

    by_sess = collections.defaultdict(list)
    for e in load(args.log):
        by_sess[e["session"]].append(e)

    agg = collections.Counter()
    per_session, n_turns = {}, 0
    tool_main = collections.defaultdict(lambda: [0.0, 0])
    tool_sub = collections.defaultdict(lambda: [0.0, 0])
    for sess, evs in by_sess.items():
        si = session_intervals(evs)
        n_turns += si["n_turns"]
        c = classify(si)
        per_session[sess] = c
        agg.update(c)
        for tname, s, e, is_nested, inp in si["per_tool"]:
            key = bash_bucket(inp) if tname == "Bash" else tname
            tgt = tool_sub if is_nested else tool_main
            tgt[key][0] += e - s
            tgt[key][1] += 1

    active = (agg["tool_main"] + agg["tool_subagent"] + agg["human_wait"]
              + agg["subagent_think"] + agg["main_think"])
    tool_total = agg["tool_main"] + agg["tool_subagent"]
    think_total = agg["main_think"] + agg["subagent_think"]

    def pct(v):
        return 100 * v / active if active else 0.0

    print(f"Sessions: {len(by_sess)}   Turns (prompts): {n_turns}")
    print()
    print("=== ACTIVE WALL-CLOCK (innermost-activity, no double counting) ===")
    for label, v in [
        ("Model generation - main agent", agg["main_think"]),
        ("Model generation - subagents", agg["subagent_think"]),
        ("Tool execution - main agent", agg["tool_main"]),
        ("Tool execution - subagents", agg["tool_subagent"]),
        ("Human wait (AskUserQuestion/plan)", agg["human_wait"]),
    ]:
        print(f"  {label:36s} {fmt(v):>13}   {pct(v):5.1f}%")
    print(f"  {'-'*36} {'-'*13}")
    print(f"  {'TOTAL ACTIVE':36s} {fmt(active):>13}")
    print()
    print("=== ROLLED UP ===")
    print(f"  Model generation (all):  {fmt(think_total):>13}   {pct(think_total):5.1f}%")
    print(f"  Tool execution (all):    {fmt(tool_total):>13}   {pct(tool_total):5.1f}%")
    print(f"  Human wait:              {fmt(agg['human_wait']):>13}   {pct(agg['human_wait']):5.1f}%")
    print()
    print(f"  Idle between turns (excluded from active): {fmt(agg['idle'])}")

    if args.by_tool:
        print()
        print("=== TOOL EXECUTION BY TOOL (leaf tools; Agent/Task are containers) ===")
        names = set(tool_main) | set(tool_sub)
        order = sorted(names, key=lambda n: -(tool_main[n][0] + tool_sub[n][0]))
        print(f"  {'tool/bucket':22s} {'main':>10} {'subagent':>10} {'calls m/s':>12}")
        for n in order:
            md, mc = tool_main[n]
            sd, sc = tool_sub[n]
            print(f"  {n:22s} {fmt(md):>10} {fmt(sd):>10} {f'{mc}/{sc}':>12}")

    if args.by_session:
        print()
        print("=== PER SESSION (active, sorted desc) ===")
        rows = []
        for sess, c in per_session.items():
            a = (c["tool_main"] + c["tool_subagent"] + c["human_wait"]
                 + c["subagent_think"] + c["main_think"])
            rows.append((a, sess, c))
        for a, sess, c in sorted(rows, reverse=True):
            if a < 1:
                continue
            print(f"  {sess[:8]}  active {fmt(a):>11} | "
                  f"gen {fmt(c['main_think'] + c['subagent_think']):>10} | "
                  f"tool {fmt(c['tool_main'] + c['tool_subagent']):>9} | "
                  f"human {fmt(c['human_wait']):>8}")


if __name__ == "__main__":
    main()
