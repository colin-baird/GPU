#!/usr/bin/env python3
"""Tests for `lint_comment_budget.py`.

Runnable standalone (`python3 tools/test_lint_comment_budget.py`). Every case
runs in-process on synthesised text, in a temporary directory where a tree and
a budget file are needed.
"""

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lint_comment_budget as lcb  # noqa: E402


def _sv(header_lines, body_block=0, module="module m;"):
    head = "".join(f"// header {i}\n" for i in range(header_lines))
    block = "".join(f"// body {i}\n" for i in range(body_block))
    return f"{head}{module}\n  logic a;\n{block}  logic b;\nendmodule\n"


def _cpp_ratio(comment_words, code_words):
    """C++ text with exactly the given word counts and no comment-only line."""
    lines = []
    for i in range(max(comment_words, code_words)):
        code = "a;" if i < code_words else ";"
        tail = " // w" if i < comment_words else ""
        lines.append(code + tail)
    return "\n".join(lines) + "\n"


def test_measure_sv_header_block_and_ratio():
    text = ("// one\n//\n/* three\n   four */\n`default_nettype none\n"
            "module m (input logic a);  // trailing\n"
            "  // b1\n  // b2\n\n  // c1\n  logic x;  // not a block line\nendmodule\n")
    got = lcb.measure("rtl/core/m.sv", text)
    assert got["header"] == 4, got
    assert got["longest_block"] == 2, got
    # comment words: one, three, four, trailing, b1, b2, c1, not, a, block, line = 11
    # code words: default_nettype none module m input logic a logic x endmodule = 10
    assert got["ratio"] == round(11 / 21, lcb.RATIO_DIGITS), got


def test_measure_sv_package_and_interface_keywords():
    assert lcb.measure("rtl/core/p_pkg.sv", "// a\n// b\npackage p_pkg;\nendpackage\n")["header"] == 2
    assert lcb.measure("rtl/core/i.sv", "// a\ninterface i;\nendinterface\n")["header"] == 1
    assert lcb.measure("rtl/core/x.svh", "// a\n// b\n`define X 1\n// c\n")["header"] == 2


def test_measure_cpp_header_is_zero_and_top_block_counts():
    text = "// a\n// b\n// c\n#include <x>\nint f();  // d\n"
    got = lcb.measure("sim/src/x.cpp", text)
    assert got["header"] == 0 and got["longest_block"] == 3, got


def test_measure_ratio_is_words_not_lines():
    narrow = "a b;\n// w w\n// w w\n"
    wide = "a b;\n// w w w w\n"
    assert lcb.measure("sim/src/x.cpp", narrow)["ratio"] == lcb.measure("sim/src/x.cpp", wide)["ratio"]
    assert lcb.measure("sim/src/x.cpp", _cpp_ratio(30, 70))["ratio"] == 0.30


def test_new_file_limits():
    limits = lcb.new_file_limits
    assert limits("rtl/core/foo.sv")["header"] == 60
    assert limits("rtl/core/foo_pkg.sv")["header"] == 30
    assert limits("rtl/common/fifo.sv")["header"] == 30
    assert limits("rtl/prim/prim_x.sv")["header"] == 30
    assert limits("sim/src/x.cpp")["ratio"] == 0.30
    assert limits("sim/include/x.h")["ratio"] == 0.35
    assert limits("rtl/core/foo.sv")["ratio"] == 0.35
    assert limits("rtl/core/foo.sv")["longest_block"] == 12


def _new_file_fails(rel, text):
    violations, _ = lcb.check({rel: lcb.measure(rel, text)}, {})
    return [m for _, bad, _ in violations for m, _, _ in bad]


def test_new_file_header_limit():
    # Ratio stays legal by padding the body with code words.
    pad = "  logic " + " ".join(f"s{i}" for i in range(400)) + ";\n"
    unit = lambda n: _sv(n, module="module m;\n" + pad)  # noqa: E731
    assert _new_file_fails("rtl/core/m.sv", unit(60)) == []
    assert _new_file_fails("rtl/core/m.sv", unit(61)) == ["header"]
    assert _new_file_fails("rtl/common/m.sv", unit(30)) == []
    assert _new_file_fails("rtl/common/m.sv", unit(31)) == ["header"]
    assert _new_file_fails("rtl/prim/m.sv", unit(31)) == ["header"]
    assert _new_file_fails("rtl/core/m_pkg.sv", unit(31)) == ["header"]


def test_new_file_block_limit():
    pad = "  logic " + " ".join(f"s{i}" for i in range(400)) + ";\n"
    assert _new_file_fails("rtl/core/m.sv", _sv(0, 12, module="module m;\n" + pad)) == []
    assert _new_file_fails("rtl/core/m.sv", _sv(0, 13, module="module m;\n" + pad)) \
        == ["longest_block"]


def test_new_file_ratio_limit():
    assert _new_file_fails("sim/src/x.cpp", _cpp_ratio(30, 70)) == []
    assert _new_file_fails("sim/src/x.cpp", _cpp_ratio(31, 69)) == ["ratio"]
    assert _new_file_fails("sim/include/x.h", _cpp_ratio(31, 69)) == []
    assert _new_file_fails("sim/include/x.h", _cpp_ratio(36, 64)) == ["ratio"]


def test_listed_file_uses_its_ceiling_not_the_new_file_limit():
    rel = "rtl/core/big.sv"
    values = lcb.measure(rel, _sv(200, 30))
    ceilings = {rel: {m: values[m] for m in lcb.METRICS}}
    violations, _ = lcb.check({rel: values}, ceilings)
    assert violations == []
    grown = lcb.measure(rel, _sv(201, 30))
    violations, _ = lcb.check({rel: grown}, ceilings)
    assert [m for _, bad, _ in violations for m, _, _ in bad] == ["header", "comment_words"], \
        violations


def test_deleting_code_at_the_ceiling_passes_adding_a_comment_word_fails():
    rel = "sim/src/x.cpp"
    at_ceiling = _cpp_ratio(10, 40)
    budget = {rel: {m: lcb.measure(rel, at_ceiling)[m] for m in lcb.METRICS}}
    lines = at_ceiling.split("\n")
    shrunk = "\n".join(lines[:20] + lines[21:])
    assert lines[20] == "a;", lines[20]
    values = lcb.measure(rel, shrunk)
    assert values["ratio"] > lcb.measure(rel, at_ceiling)["ratio"]
    assert lcb.check({rel: values}, budget)[0] == []
    grown = at_ceiling.replace("a; // w\n", "a; // w w\n", 1)
    violations, _ = lcb.check({rel: lcb.measure(rel, grown)}, budget)
    assert [m for _, bad, _ in violations for m, _, _ in bad] == ["comment_words"], violations


def test_tighten_never_raises():
    budget = {
        "rtl/core/a.sv": {"header": 10, "longest_block": 5, "comment_words": 500},
        "rtl/core/gone.sv": {"header": 1, "longest_block": 1, "comment_words": 10},
    }
    current = {
        "rtl/core/a.sv": {"header": 12, "longest_block": 3, "comment_words": 400, "ratio": 0.4},
        "rtl/core/new_ok.sv": {"header": 5, "longest_block": 2, "comment_words": 20,
                               "ratio": 0.2},
        "rtl/core/new_big.sv": {"header": 90, "longest_block": 2, "comment_words": 20,
                                "ratio": 0.2},
    }
    new, changes = lcb.tighten(current, budget)
    assert new["rtl/core/a.sv"] == {"header": 10, "longest_block": 3, "comment_words": 400}, new
    assert "rtl/core/gone.sv" not in new
    assert new["rtl/core/new_ok.sv"] == {"header": 5, "longest_block": 2, "comment_words": 20}
    assert "rtl/core/new_big.sv" not in new
    assert any("gone.sv" in c for c in changes), changes


def _write(tmp, rel, text):
    path = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _run(args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = lcb.main(args)
    return rc, out.getvalue()


def test_main_ratchet_update_check_fail_tighten():
    with tempfile.TemporaryDirectory() as tmp:
        budget = os.path.join(tmp, "budget.json")
        base = ["--repo-root", tmp, "--budget-file", budget]
        _write(tmp, "rtl/core/a.sv", _sv(100, 20))
        _write(tmp, "sim/src/b.cpp", _cpp_ratio(10, 90))

        rc, out = _run(base + ["--tighten"])
        assert rc == 2, out
        rc, out = _run(base + ["--update"])
        assert rc == 0 and os.path.isfile(budget), out
        with open(budget) as f:
            data = json.load(f)["files"]
        assert data["rtl/core/a.sv"]["header"] == 100, data
        assert set(data) == {"rtl/core/a.sv", "sim/src/b.cpp"}, data

        rc, out = _run(base)
        assert rc == 0, out

        _write(tmp, "rtl/core/a.sv", _sv(101, 20))
        rc, out = _run(base)
        assert rc == 1, out
        assert "rtl/core/a.sv: over its ceiling: header 101 > 100" in out, out

        # Tightening with a grown file keeps the old ceiling; it still fails.
        rc, out = _run(base + ["--tighten"])
        assert rc == 0, out
        with open(budget) as f:
            assert json.load(f)["files"]["rtl/core/a.sv"]["header"] == 100
        rc, _ = _run(base)
        assert rc == 1

        # Shrinking then tightening lowers the ceiling; regrowing fails.
        _write(tmp, "rtl/core/a.sv", _sv(80, 20))
        rc, _ = _run(base + ["--tighten"])
        assert rc == 0
        with open(budget) as f:
            assert json.load(f)["files"]["rtl/core/a.sv"]["header"] == 80
        _write(tmp, "rtl/core/a.sv", _sv(90, 20))
        rc, _ = _run(base)
        assert rc == 1


def test_main_new_file_and_stale_entry():
    with tempfile.TemporaryDirectory() as tmp:
        budget = os.path.join(tmp, "budget.json")
        base = ["--repo-root", tmp, "--budget-file", budget]
        _write(tmp, "sim/src/b.cpp", _cpp_ratio(10, 90))
        with open(budget, "w") as f:
            json.dump({"files": {"sim/src/gone.cpp":
                                 {"header": 0, "longest_block": 1, "comment_words": 1}}}, f)
        rc, out = _run(base)
        assert rc == 0, out
        assert "sim/src/gone.cpp is in the budget but no longer exists" in out, out

        _write(tmp, "sim/src/c.cpp", _cpp_ratio(40, 60))
        rc, out = _run(base)
        assert rc == 1, out
        assert "sim/src/c.cpp: new file over the new-file limits: ratio 0.4 > 0.3" in out, out


def test_main_without_budget_file_holds_every_file_to_new_limits():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "sim/src/b.cpp", _cpp_ratio(10, 90))
        rc, out = _run(["--repo-root", tmp])
        assert rc == 0 and "does not exist" in out, out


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
