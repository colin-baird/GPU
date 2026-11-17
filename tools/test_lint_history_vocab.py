#!/usr/bin/env python3
"""Tests for `lint_history_vocab.py`.

Runnable standalone (`python3 tools/test_lint_history_vocab.py`). Every case
runs in-process on synthesised text, in a temporary directory where a tree is
needed.
"""

import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lint_history_vocab as lhv  # noqa: E402


def _kinds(text, rel="rtl/core/x.sv", allowlist=(), tier2=False):
    t1, t2 = lhv.scan_text(rel, text, list(allowlist), tier2=tier2)
    return [k for _, k, _, _ in t1], [k for _, k, _, _ in t2]


def _hits(comment, kind, rel="rtl/core/x.sv"):
    """True when `comment`, as a // comment, reports `kind` in the failing tier."""
    t1, _ = _kinds(f"logic a; // {comment}\n", rel)
    return kind in t1


# (kind, examples that must hit, near misses that must not)
CASES = [
    ("round", ["round 30 cut the path", "Round-4b", "rounds 3+7"],
     ["around 30 cycles", "rounding 3 bits", "round-robin pointer", "a round trip"]),
    ("probe-id", ["closed at P48", "P14a fit", "see (P35)"],
     ["P1 = the first port", "P2[3] is set", "P3(x) applies", "P4: the case", "CP48",
      "obj.P4 field", "P123 entries"]),
    ("ledger-id", ["defect D6", "ledger #12", "decision 2", "Divergence D3", "finding RX02",
                   "the D1 stage"],
     ["the D flip-flop", "D123 entries", "decision to keep", "a divergent branch 3",
      "AD1 code"]),
    ("date", ["harvested 2026-08-31", "since 2026-08"],
     ["1999-08-31", "2026_08_31", "build 20260831"]),
    ("fit-figure", ["fit-confirmed at 32 rows", "Fit-Verified", "WNS is positive",
                    "slack -0.65 ns", "+1.138 ns", "−0.26 ns", "costs 1,234 ALM",
                    "56 MLABs", "64 M10K", "512 LUTs", "measured at 9.2 ns",
                    "measured fanout 122 with 1.1 ns", "measured 15%", "USER-AUTHORIZED"],
     ["fit the line", "a 0.65 ns budget", "one ALM per bit", "WNSX", "measured the cost",
      "M10K storage", "x-0.5 ns"]),
    ("line-cite", ["see opcol.sv:36", "rtl/core/foo.sv:120-130", "gpu.h:7", "notes.md:4"],
     ["see opcol.sv", "a.txt:12", "spec §4.2", "foo.sv :12"]),
    ("plan-track", ["Track B1 of the bring-up", "Track C", "Phase 3 of the plan"],
     ["track the warp", "Phase 3", "phase 3 of the pipe", "Track b1"]),
]


def test_each_failing_pattern_hits_its_examples():
    for kind, hits, _ in CASES:
        for example in hits:
            assert _hits(example, kind), f"{kind}: expected a hit on {example!r}"


def test_each_failing_pattern_skips_near_misses():
    for kind, _, misses in CASES:
        for example in misses:
            assert not _hits(example, kind), f"{kind}: unexpected hit on {example!r}"


def test_cpp_comments_scanned_too():
    text = "int a; // round 3\n/* WNS at\n   P48 */ int b;\n"
    t1, _ = _kinds(text, rel="sim/src/x.cpp")
    assert t1 == ["round", "fit-figure", "probe-id"], t1


def test_code_is_not_scanned():
    sv = 'localparam int P48 = 2026; initial $display("round 3 P48 2026-08-31");\n'
    assert _kinds(sv) == ([], [])
    cpp = 'const char* s = "WNS -0.5 ns, foo.cpp:12"; int D1 = 0;\n'
    assert _kinds(cpp, rel="sim/src/x.cpp") == ([], [])


def test_hit_reports_line_and_text():
    t1, _ = lhv.scan_text("rtl/core/x.sv", "logic a;\n\n// closed at P48\n", [])
    assert t1 == [(3, "probe-id", "P48", "closed at P48")], t1


def test_one_line_reports_each_kind_once():
    t1, _ = _kinds("// P48 and P47 in round 3, round 4\n")
    assert sorted(t1) == ["probe-id", "round"], t1


def test_inline_allowlist():
    assert _kinds("// history-ok: names the vendor errata. P48\n") == ([], [])
    assert _kinds("/* round 3\n   history-ok: quoted */\n")[0] == ["round"]


def test_file_allowlist_matches_path_and_regex():
    allow = [("rtl/core/sfu_*.sv", lhv.re.compile(r"D4 wrap"))]
    assert _kinds("// the D4 wrap\n", rel="rtl/core/sfu_unit.sv", allowlist=allow) == ([], [])
    assert _kinds("// the D4 wrap\n", rel="rtl/core/alu_unit.sv", allowlist=allow)[0] \
        == ["ledger-id"]
    assert _kinds("// ledger D2\n", rel="rtl/core/sfu_unit.sv", allowlist=allow)[0] \
        == ["ledger-id"]


def test_tier2_vocabulary_and_exclusions():
    def t2(comment, rel="rtl/core/x.sv"):
        return _kinds(f"// {comment}\n", rel=rel, tier2=True)[1]
    assert t2("this was previously a FIFO") == ["evolution"]
    assert t2("the count is now two") == ["evolution"]
    assert t2("a future front end") == ["future"]
    assert t2("until the copy engine lands") == ["future"]
    assert t2("the controller does not exist") == ["future"]
    assert t2("PROVISIONAL face") == ["future"]
    assert t2("TB-driven port") == ["future"]
    assert t2("Quartus packs this") == ["device"]
    assert t2("320 ALMs") == ["device"]
    assert t2("an elaboration guard names a module that does not exist") == []
    assert t2("Quartus packs this", rel="rtl/prim/prim_ram.sv") == []
    for word in ("retired", "not yet wired", "the original order", "an A/B arm",
                 "know the time"):
        assert t2(word) == [], word
    assert _kinds("// previously a FIFO\n")[1] == []


def _tree(tmp, files, allow=None):
    for rel, text in files.items():
        path = os.path.join(tmp, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    if allow is not None:
        os.makedirs(os.path.join(tmp, "tools"), exist_ok=True)
        with open(os.path.join(tmp, lhv.ALLOWLIST_PATH), "w") as f:
            f.write(allow)


def _run(args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = lhv.main(args)
    return rc, out.getvalue()


def test_main_exit_status_and_output():
    with tempfile.TemporaryDirectory() as tmp:
        _tree(tmp, {
            "rtl/core/a.sv": "module a; // closed at P48\nendmodule\n",
            "sim/src/b.cpp": "int b; // previously two\n",
            "rtl/core/notes.txt": "P48\n",
        })
        rc, out = _run(["--repo-root", tmp])
        assert rc == 1, out
        assert "rtl/core/a.sv:1: [probe-id] closed at P48" in out, out
        assert "notes.txt" not in out
        assert "history-vocab allowlist: 0 entries" in out, out
        rc, _ = _run(["--repo-root", tmp, "--report-only"])
        assert rc == 0
        rc, out = _run(["--repo-root", tmp, "--roots", "sim/src", "--report-tier2", "--summary"])
        assert rc == 0, out
        assert "sim/src/b.cpp:1: [evolution] previously two" in out, out
        assert "failing tier:" in out and "report-only tier:" in out, out


def test_main_reads_file_allowlist_and_prints_its_size():
    with tempfile.TemporaryDirectory() as tmp:
        _tree(tmp, {"rtl/core/a.sv": "module a; // closed at P48\nendmodule\n"},
              allow="# comment\n\nrtl/core/a.sv:closed at P\\d+\nsim/*:never\n")
        rc, out = _run(["--repo-root", tmp])
        assert rc == 0, out
        assert "history-vocab allowlist: 2 entries" in out, out


def test_summary_counts_per_directory():
    with tempfile.TemporaryDirectory() as tmp:
        _tree(tmp, {
            "rtl/core/a.sv": "// round 3\n// P48\nmodule a; endmodule\n",
            "rtl/common/c.sv": "// 2026-08-31 round 2\nmodule c; endmodule\n",
        })
        rc, out = _run(["--repo-root", tmp, "--roots", "rtl/core", "rtl/common", "--summary",
                        "--report-only"])
        assert rc == 0
        rows = {line.split()[0]: line.split()[1:] for line in out.splitlines()
                if line.startswith("  ") and len(line.split()) == 4}
        assert rows["round"] == ["1", "1", "2"], rows
        assert rows["probe-id"] == ["1", "0", "1"], rows
        assert rows["date"] == ["0", "1", "1"], rows
        assert rows["lines"] == ["2", "1", "3"], rows


def _all_tests():
    return [v for k, v in sorted(globals().items())
            if k.startswith("test_") and callable(v)]


def main():
    failures = 0
    for fn in _all_tests():
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
    total = len(_all_tests())
    print(f"\n{total - failures}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
