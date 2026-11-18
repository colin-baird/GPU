#!/usr/bin/env python3
"""Tests for `lint_rtl_style.py`.

Runnable standalone (`python3 tools/test_lint_rtl_style.py`). Every case runs
in-process on synthesised text, in a temporary directory where a tree is
needed.
"""

import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lint_rtl_style as lrs  # noqa: E402


def _found(text, rules=lrs.RULES):
    return [(line, rule) for line, rule, _ in lrs.scan_text("rtl/core/x.sv", text, rules)]


def _names(text):
    return sorted(msg.split("`")[1] for _, rule, msg in
                  lrs.scan_text("rtl/core/x.sv", text, ("q-suffix",)))


def _module(body):
    return "module x (input logic clk, input logic rst_n);\n" + body + "endmodule\n"


def test_q_suffix_targets():
    text = _module(
        "    always_ff @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            st_q <= S_A;\n"
        "            bad <= '0;\n"
        "        end else begin\n"
        "            case (st_q)\n"
        "                S_A: st_q <= S_B;\n"
        "                S_B: other <= 1'b1;\n"
        "                default: ;\n"
        "            endcase\n"
        "            if (a <= b) arr_q[i][j] <= 1'b0;\n"
        "            for (int k = 0; k <= N; k++) begin\n"
        "                rec_q[k].f <= x;\n"
        "                tmp = k;\n"
        "            end\n"
        "            if (c) sel[3:0] <= y; else bad <= z;\n"
        "        end\n"
        "    end\n")
    assert _names(text) == ["bad", "other", "sel"], _names(text)


def test_q_suffix_ignores_continuous_and_comb():
    text = _module(
        "    assign w = a <= b;\n"
        "    always_comb begin\n"
        "        if (a <= b) n = 1'b1;\n"
        "    end\n"
        "    // no-reset: qualified by v_q.\n"
        "    always_ff @(posedge clk) d_q <= w;\n")
    assert _names(text) == [], _names(text)


def test_q_suffix_suffix_variants_hit():
    text = _module(
        "    always_ff @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            x_q2 <= '0;\n"
        "            y_r <= '0;\n"
        "        end\n"
        "    end\n")
    assert _names(text) == ["x_q2", "y_r"], _names(text)


def test_no_reset_needs_reset_first_or_tag():
    untagged = _module(
        "    logic d_q;\n"
        "    always_ff @(posedge clk) begin\n"
        "        if (en) d_q <= x;\n"
        "    end\n")
    assert _found(untagged, ("no-reset",)) == [(3, "no-reset")]
    for reset in ("if (!rst_n)", "if (~rst_n)", "if (!near_rst_n || flush)"):
        text = _module(
            "    always_ff @(posedge clk) begin\n"
            f"        {reset} d_q <= 1'b0;\n"
            "        else d_q <= x;\n"
            "    end\n")
        assert _found(text, ("no-reset",)) == [], reset
    late = _module(
        "    always_ff @(posedge clk) begin\n"
        "        if (en) begin\n"
        "            if (!rst_n) d_q <= 1'b0;\n"
        "        end\n"
        "    end\n")
    assert _found(late, ("no-reset",)) == [(2, "no-reset")]


def test_no_reset_tag_placement():
    above = _module(
        "    // no-reset: consumed only under v_q (reset).\n"
        "    always_ff @(posedge clk) begin\n"
        "        if (en) d_q <= x;\n"
        "    end\n")
    assert _found(above, ("no-reset",)) == []
    over_generate = _module(
        "    // no-reset: consumed only under v_q (reset).\n"
        "    generate\n"
        "    for (genvar g = 0; g < 2; g++) begin : g_r\n"
        "        always_ff @(posedge clk) d_q[g] <= x[g];\n"
        "    end\n"
        "    endgenerate\n")
    assert _found(over_generate, ("no-reset",)) == []
    on_declaration = _module(
        "    // no-reset: consumed only under v_q (reset).\n"
        "    logic a_q;\n"
        "    logic b_q;\n"
        "\n"
        "    always_ff @(posedge clk) begin\n"
        "        if (en) begin\n"
        "            a_q <= x;\n"
        "            b_q <= y;\n"
        "        end\n"
        "    end\n")
    assert _found(on_declaration, ("no-reset",)) == []
    one_untagged = on_declaration.replace("    logic a_q;\n", "    logic a_q;\n\n", 1)
    assert _found(one_untagged, ("no-reset",)) == [(7, "no-reset")]
    shared = _module(
        "    // no-reset: consumed only under v_q (reset).\n"
        "    always_ff @(posedge clk) begin\n"
        "        if (en) d_q <= x;\n"
        "    end\n"
        "    always_ff @(posedge clk) begin\n"
        "        if (en) e_q <= x;\n"
        "    end\n")
    assert _found(shared, ("no-reset",)) == [(6, "no-reset")]
    untagged_wording = _module(
        "    // Unreset: consumed only under v_q (reset).\n"
        "    always_ff @(posedge clk) d_q <= x;\n")
    assert _found(untagged_wording, ("no-reset",)) == [(3, "no-reset")]


def test_macros():
    text = (
        "`define FOO 1\n"                       # 1: define
        "module x;\n"
        "    localparam int A = `FOO;\n"        # 3: macro use
        "    // Quartus Prime Lite 24.1std only.\n"
        "`ifdef ALTERA_RESERVED_QIS\n"          # 5: commented, allowed
        "    localparam int B = 1;\n"
        "`else\n"
        "    localparam int B = 2;\n"
        "`endif\n"
        "`ifndef SYNTHESIS\n"                   # 10: uncommented guard
        "`endif\n"
        "    // `define in a comment is not a directive\n"
        "`include \"x.svh\"\n"                  # 13: include
        "endmodule\n"
        "`undef FOO\n")                         # 15: undef
    assert _found(text, ("macro",)) == [(1, "macro"), (3, "macro"), (10, "macro"),
                                        (13, "macro"), (15, "macro")], _found(text, ("macro",))
    trailing = "module x;\n    logic a; // note\n`ifdef X\n`endif\nendmodule\n"
    assert _found(trailing, ("macro",)) == [(3, "macro")]


def _run(root, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = lrs.main(["--repo-root", root, *args])
    return rc, out.getvalue()


def test_main_roots_exit_and_summary():
    bad_ff = "module m (input logic clk);\n    always_ff @(posedge clk) r <= 1'b0;\nendmodule\n"
    with tempfile.TemporaryDirectory() as root:
        for rel in ("rtl/core/a.sv", "rtl/prim/p.sv", "rtl/tb/t.sv"):
            os.makedirs(os.path.join(root, os.path.dirname(rel)), exist_ok=True)
            with open(os.path.join(root, rel), "w", encoding="utf-8") as fh:
                fh.write(bad_ff)
        rc, out = _run(root, "--summary")
        assert rc == 1, out
        assert "rtl/core/a.sv:2: [q-suffix]" in out and "rtl/core/a.sv:2: [no-reset]" in out, out
        assert "rtl/prim/" not in out and "rtl/tb/" not in out, out
        assert "q-suffix: 1\nno-reset: 1\nmacro: 0\ntotal: 2\n" in out, out
        rc, out = _run(root, "--report-only")
        assert rc == 0 and out.count("\n") == 2, out
        rc, out = _run(root, "--rules", "macro")
        assert rc == 0 and out == "", out
        with open(os.path.join(root, "rtl/prim/p.sv"), "a", encoding="utf-8") as fh:
            fh.write("`define P 1\n")
        rc, out = _run(root, "--rules", "macro")
        assert rc == 1 and out == "rtl/prim/p.sv:4: [macro] `define in synthesizable code\n", out


def main():
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
