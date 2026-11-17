#!/usr/bin/env python3
"""Tests for `check_sim_rtl_constants.py`.

Runnable standalone (`python3 tools/test_check_sim_rtl_constants.py`). Most
cases run in-process on synthesised packages and headers in a temporary
directory; two read the real tree, and one of those builds a probe with the
system C++ compiler.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_sim_rtl_constants as cc  # noqa: E402

A_PKG = """\
// a_pkg: base geometry.
package a_pkg;
    localparam int unsigned X = 20;         // twenty
    localparam int Y = X / 3, Z = X % 3;    // two in one statement
    localparam logic [4:0] SIZED = 5'd19;
    localparam int HEXV = 'h1_0;
    /* localparam int X = 99; -- commented out, not a declaration */
    function automatic int helper(int v);
        localparam int X = 7;               // local to the function
        return v + X;
    endfunction
    localparam int W = $clog2(X);
    typedef enum logic [1:0] {
        ST_IDLE = 2'd0,
        ST_BUSY,
        ST_DONE = 2'd3
    } state_e;
endpackage
"""

B_PKG = """\
package b_pkg;
    localparam int P = a_pkg::X * 2 + $clog2(a_pkg::X);   // 40 + 5
    localparam int Q = (P - 1) << 1;
    localparam int R = Q >> 2;
    localparam int BAD = a_pkg::X[3:0];
    localparam int LOOP_A = LOOP_B + 1;
    localparam int LOOP_B = LOOP_A + 1;
    localparam int GONE = a_pkg::NOT_THERE;
endpackage
"""

TOP_SV = """\
module top #(
    parameter int unsigned STAGES = 2,
    parameter int unsigned DEPTH  = STAGES * 8
) (
    input logic clk
);
    localparam int unsigned CTL = STAGES;
endmodule
"""

SIM_HEADER = """\
#pragma once
// kStages is not defined here: kStages = 99
constexpr unsigned kStages = 2;
constexpr unsigned kDepth = 16;
enum class State {
    IDLE,
    // a comment between enumerators
    BUSY,
    DONE
};
"""


@contextlib.contextmanager
def _tree(rtl=None, sim=None):
    """A temporary repo with `rtl/core/*.sv` and `sim/include/x.h`."""
    root = tempfile.mkdtemp(prefix="test_sim_rtl_constants_")
    try:
        core = os.path.join(root, "rtl", "core")
        inc = os.path.join(root, "sim", "include")
        os.makedirs(core)
        os.makedirs(inc)
        rtl = rtl if rtl is not None else {"a_pkg.sv": A_PKG, "b_pkg.sv": B_PKG, "top.sv": TOP_SV}
        for name, text in rtl.items():
            with open(os.path.join(core, name), "w", encoding="utf-8") as f:
                f.write(text)
        with open(os.path.join(inc, "x.h"), "w", encoding="utf-8") as f:
            f.write(sim if sim is not None else SIM_HEADER)
        yield root, cc.EnumAwareReader([core], root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _eval(expr, names=None):
    names = names or {}
    return cc.eval_sv_expr(expr, lambda n: names[n])


def _raises(exc_type, fn, *args):
    try:
        fn(*args)
    except exc_type:
        return True
    return False


def test_expression_evaluator():
    assert _eval("1 + 2 * 3") == 7
    assert _eval("(1 + 2) * 3") == 9
    assert _eval("2 * 16 + 3 + 1") == 36
    assert _eval("7 / 2") == 3 and _eval("-7 / 2") == -3
    assert _eval("7 % 3") == 1 and _eval("-7 % 3") == -1
    assert _eval("1 << 4") == 16 and _eval("256 >> 3") == 32 and _eval("1 <<< 2") == 4
    assert _eval("2 ** 3 ** 2") == 512
    assert _eval("A - B - C", {"A": 10, "B": 3, "C": 2}) == 5
    assert _eval("A > 1 ? A : 1", {"A": 4}) == 4
    assert _eval("A > 1 ? A : 1", {"A": 0}) == 1
    assert _eval("5'd19") == 19 and _eval("8'hFF") == 255 and _eval("4'b1010") == 10
    assert _eval("'0") == 0 and _eval("1_024") == 1024
    assert _eval("(3 & 6) | (1 ^ 3)") == 2 | 2
    assert _eval("-(2 + 3)") == -5 and _eval("!0") == 1


def test_evaluator_refuses_what_it_cannot_reduce():
    for expr in ("X[3:0]", "$bits(x)", "'1", "4'bx01", "f(3)", "3 +", "(1", "1 @ 2", "1 / 0"):
        assert _raises(cc.EvalError, _eval, expr, {"X": 1, "x": 1}), expr


def test_clog2():
    assert [cc.clog2(n) for n in (0, 1, 2, 3, 4, 5, 20, 1024, 1025)] == [0, 0, 1, 2, 2, 3, 5, 10, 11]
    assert _eval("$clog2(272 + 2 + 1)") == 9
    with _tree() as (_, reader):
        assert reader.value("a_pkg::W") == 5


def test_package_reader():
    with _tree() as (_, reader):
        assert reader.value("a_pkg::X") == 20
        assert reader.value("a_pkg::Y") == 6 and reader.value("a_pkg::Z") == 2
        assert reader.value("a_pkg::SIZED") == 19 and reader.value("a_pkg::HEXV") == 16
        # The function's local X neither shadows nor duplicates the package's.
        assert reader.constant("a_pkg::X").line == 3
        assert [(n, v) for n, v, _ in reader.enum("a_pkg::state_e")[0]] == [
            ("ST_IDLE", 0), ("ST_BUSY", 1), ("ST_DONE", 3)]
        assert reader.value("a_pkg::ST_BUSY") == 1


def test_cross_package_reference():
    with _tree() as (_, reader):
        assert reader.value("b_pkg::P") == 45
        assert reader.value("b_pkg::Q") == 88
        assert reader.value("b_pkg::R") == 22


def test_module_parameters():
    with _tree() as (_, reader):
        assert reader.value("top::STAGES") == 2
        assert reader.value("top::DEPTH") == 16
        assert reader.value("top::CTL") == 2
        assert reader.constant("top::DEPTH").line == 3


def test_reader_fails_loudly():
    with _tree() as (_, reader):
        assert _raises(cc.EvalError, reader.value, "b_pkg::BAD")
        assert _raises(cc.EvalError, reader.value, "b_pkg::LOOP_A")
        assert _raises(cc.MissingConstant, reader.value, "b_pkg::GONE")
        assert _raises(cc.MissingConstant, reader.value, "a_pkg::NOPE")
        assert _raises(cc.MissingConstant, reader.value, "c_pkg::X")


def _pair(name, sim_symbol, rtl, offset=0):
    return cc.Pair(name, sim_symbol, ("sim/include/x.h", rf"\b{sim_symbol}\s*="), rtl,
                   offset=offset)


def test_matching_pairs_pass():
    with _tree() as (root, reader):
        pairs = [_pair("stages", "kStages", "top::STAGES"), _pair("depth", "kDepth", "top::DEPTH")]
        results = cc.compare(pairs, reader, {"stages": 2, "depth": 16}, {}, root)
        assert [r.status for r in results] == ["ok", "ok"], results
        # Located by name in comment-stripped text: the comment on line 2
        # that mentions `kStages =` is not the definition.
        assert "sim/include/x.h:3" in results[0].text


def test_deliberate_mismatch():
    with _tree() as (root, reader):
        pairs = [_pair("depth", "kDepth", "top::DEPTH")]
        results = cc.compare(pairs, reader, {"depth": 32}, {}, root)
        assert results[0].status == "MISMATCH"
        text = results[0].text
        assert "= 32" in text and "= 16" in text
        assert "sim/include/x.h:4" in text and os.path.join("rtl", "core", "top.sv") + ":3" in text
        assert "0/1 pairs ok" in cc.format_results(results)


def test_documented_offset():
    with _tree() as (root, reader):
        pairs = [_pair("stages", "kStages", "top::STAGES", offset=1)]
        assert cc.compare(pairs, reader, {"stages": 3}, {}, root)[0].status == "ok"
        result = cc.compare(pairs, reader, {"stages": 2}, {}, root)[0]
        assert result.status == "MISMATCH" and "sim == rtl +1" in result.text


def test_missing_constant():
    with _tree() as (root, reader):
        pairs = [
            _pair("rtl_gone", "kStages", "top::NO_SUCH"),
            _pair("scope_gone", "kStages", "nowhere_pkg::STAGES"),
            _pair("sim_gone", "kNoSuch", "top::STAGES"),
            _pair("sim_unbuilt", "kDepth", "top::DEPTH"),
        ]
        values = {"rtl_gone": 2, "scope_gone": 2, "sim_gone": 2}
        problems = {"sim_unbuilt": "`kDepth` does not compile"}
        results = cc.compare(pairs, reader, values, problems, root)
        assert [r.status for r in results] == ["MISSING"] * 4, results
        assert "top::NO_SUCH" in results[0].text
        assert "nowhere_pkg" in results[1].text
        assert "kNoSuch" in results[2].text
        assert "does not compile" in results[3].text


def test_enum_pairs():
    sim = SIM_HEADER.replace("    DONE\n", "    DONE,\n    EXTRA\n")
    with _tree(sim=sim) as (root, reader):
        ep = cc.EnumPair("state", "State", ("sim/include/x.h", r"\benum\s+class\s+State\b"),
                         "a_pkg::state_e", "ST_")
        pairs, problems = cc.expand_enum_pairs([ep], reader, root)
        assert [p.rtl for p in pairs] == ["a_pkg::ST_IDLE", "a_pkg::ST_BUSY", "a_pkg::ST_DONE"]
        assert [name for name, _ in problems] == ["state.EXTRA"]
        results = cc.compare(pairs, reader, {"state.IDLE": 0, "state.BUSY": 1, "state.DONE": 2},
                             {}, root, problems)
        assert [r.status for r in results] == ["ok", "ok", "MISMATCH", "MISSING"], results
        # Each enumerator is located at its own line, past the comment.
        assert "sim/include/x.h:8" in results[1].text


def test_real_tree_rtl_side_resolves():
    reader = cc.EnumAwareReader([os.path.join(cc.REPO, "rtl", "core")], cc.REPO)
    for p in cc.PAIRS:
        reader.value(p.rtl)
    pairs, problems = cc.expand_enum_pairs(cc.ENUM_PAIRS, reader, cc.REPO)
    assert pairs and not problems, problems
    for p in pairs:
        reader.value(p.rtl)


def test_probe_on_real_tree():
    """Builds one probe over a plain constant, a SimConfig default and each
    source snippet, and checks the values the compiler reports."""
    if shutil.which(os.environ.get("CXX") or "c++") is None:
        print("    (no C++ compiler; probe not built)")
        return
    wanted = {"div_max_iter", "cfg.tensor_fifo_depth", "shld_pop_offset", "spacing_ldst",
              "tmma_completion"}
    pairs = [p for p in cc.PAIRS if p.name in wanted]
    assert len(pairs) == len(wanted)
    broken = cc.Pair("broken", "kNoSuchConstant", pairs[0].sim_at, pairs[0].rtl,
                     headers=pairs[0].headers)
    values, problems = cc.sim_values(pairs + [broken])
    assert set(values) == wanted, (values, problems)
    assert list(problems) == ["broken"] and "does not compile" in problems["broken"]
    assert values["div_max_iter"] == 32 and values["cfg.tensor_fifo_depth"] == 128


def test_list_flag():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cc.main(["--list"]) == 0
    text = out.getvalue()
    assert "issue_pkg::WB_OFF_DIVIDE" in text and "sim == rtl +1" in text
    assert "issue_pkg::issue_outcome_e" in text


def _all_tests():
    return [v for k, v in sorted(globals().items())
            if k.startswith("test_") and callable(v)]


def main():
    failures = 0
    for fn in _all_tests():
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001 -- report every failure kind
            failures += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    total = len(_all_tests())
    print(f"\n{total - failures}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
