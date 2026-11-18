#!/usr/bin/env python3
"""Tests for `gen_rtl_filelists.py`.

Runnable standalone (`python3 tools/test_gen_rtl_filelists.py`). Every case
runs on a synthesised `rtl/` tree in a temporary directory, so the checked-in
lists do not affect the result.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gen_rtl_filelists as gf  # noqa: E402

SOURCES = {
    "core/a_pkg.sv": """\
package a_pkg;
    localparam int W = 8;
endpackage : a_pkg
""",
    "core/b_pkg.sv": """\
// b_pkg builds on a_pkg.
package b_pkg;
    import a_pkg::*;
    typedef logic [W-1:0] word_t;
endpackage
""",
    "prim/prim_ram.sv": """\
module prim_ram #(parameter int D = 4) (input logic clk);
endmodule : prim_ram
""",
    "common/fifo.sv": """\
module fifo (input logic clk);
    prim_ram #(.D(8)) u_ram (.clk(clk));
endmodule
""",
    "core/leaf.sv": """\
module leaf (input logic clk, input b_pkg::word_t d);
    // an unused_unit u_x ( in a comment is no instance, nor is a_pkg::W
endmodule
""",
    "core/unused_unit.sv": """\
module unused_unit (input logic clk);
endmodule
""",
    "core/top.sv": """\
module top
    import a_pkg::*;
(
    input logic clk
);
    fifo u_fifo (.clk(clk));
    leaf u_leaf [2] (.clk(clk), .d('0));
endmodule
""",
    "synth/probes/stub/leaf.sv": """\
module leaf (input logic clk);
endmodule
""",
}

TOP_LIST = ["core/a_pkg.sv", "core/b_pkg.sv", "prim/prim_ram.sv", "common/fifo.sv",
            "core/leaf.sv", "core/top.sv"]


@contextlib.contextmanager
def _tree(lists, waivers=None, sources=None):
    """A temporary `rtl/` with SOURCES and the given {basename: entries}."""
    root = tempfile.mkdtemp(prefix="test_gen_rtl_filelists_")
    saved = gf.WAIVERS
    gf.WAIVERS = waivers or {}
    try:
        for rel, text in (sources or SOURCES).items():
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        for name, entries in lists.items():
            with open(os.path.join(root, name + ".f"), "w", encoding="utf-8") as fh:
                fh.write("# " + name + " - a comment line\n\n" + "\n".join(entries) + "\n")
        yield root
    finally:
        gf.WAIVERS = saved
        shutil.rmtree(root, ignore_errors=True)


def _check(root, order=False):
    out = io.StringIO()
    rc = gf.run_check(root, gf.find_lists(root, []), order, out)
    return rc, out.getvalue()


def _findings(name, entries, sources=None):
    with _tree({}, sources=sources) as root:
        return gf.check_list(gf.Tree(root, entries), name, entries)


def test_exact_list_passes():
    with _tree({"top": TOP_LIST, "fifo": ["prim/prim_ram.sv", "common/fifo.sv"]}) as root:
        rc, text = _check(root)
    assert rc == 0, text
    assert "2 lists, 0 findings, 0 waived, 0 not in canonical order" in text


def test_instantiation_forms_are_dependencies():
    tree_files = None
    with _tree({}) as root:
        tree = gf.Tree(root)
        tree_files = tree.closure("top")
    # `fifo u (`, `leaf u [2] (`, `prim_ram #(` and both package forms.
    assert tree_files == set(TOP_LIST), tree_files


def test_comments_and_definitions_are_not_dependencies():
    with _tree({}) as root:
        tree = gf.Tree(root)
        assert tree.closure("leaf") == {"core/leaf.sv", "core/b_pkg.sv", "core/a_pkg.sv"}
        assert tree.closure("prim_ram") == {"prim/prim_ram.sv"}
        assert tree.closure("unused_unit") == {"core/unused_unit.sv"}


def test_missing_and_surplus():
    entries = [e for e in TOP_LIST if e != "core/leaf.sv"] + ["core/unused_unit.sv"]
    got = {(k, d) for k, d, _ in _findings("top", entries)}
    assert got == {("missing", "core/leaf.sv"), ("surplus", "core/unused_unit.sv")}, got


def test_package_after_user_is_an_order_finding():
    entries = ["core/b_pkg.sv", "core/a_pkg.sv"] + TOP_LIST[2:]
    got = [(k, d) for k, d, _ in _findings("top", entries)]
    assert got == [("order", "core/b_pkg.sv before its package core/a_pkg.sv")], got
    late = TOP_LIST[:1] + TOP_LIST[2:] + ["core/b_pkg.sv"]
    got = [(k, d) for k, d, _ in _findings("top", late)]
    assert got == [("order", "core/leaf.sv before its package core/b_pkg.sv")], got


def test_module_order_alone_is_not_a_finding():
    entries = ["core/a_pkg.sv", "core/b_pkg.sv", "core/top.sv", "core/leaf.sv",
               "common/fifo.sv", "prim/prim_ram.sv"]
    assert _findings("top", entries) == []
    with _tree({"top": entries}) as root:
        rc, text = _check(root, order=True)
    assert rc == 0 and "top.f: order differs from canonical" in text, text


def test_duplicate_absent_and_notop():
    got = {(k, d) for k, d, _ in _findings("top", TOP_LIST + ["core/top.sv", "core/gone.sv"])}
    assert got == {("duplicate", "core/top.sv"), ("absent", "core/gone.sv"),
                   ("surplus", "core/gone.sv")}, got
    got = {(k, d) for k, d, _ in _findings("nothing", ["core/a_pkg.sv"])}
    assert got == {("notop", "nothing")}, got


def test_waiver_suppresses_and_stale_waiver_fails():
    entries = TOP_LIST + ["core/unused_unit.sv"]
    key = ("top", "surplus", "core/unused_unit.sv")
    with _tree({"top": entries}, waivers={key: "kept on purpose"}) as root:
        rc, text = _check(root)
    assert rc == 0, text
    assert "top.f: waived: surplus core/unused_unit.sv: kept on purpose" in text
    with _tree({"top": entries}) as root:
        rc, text = _check(root)
    assert rc == 1 and "top.f: surplus: core/unused_unit.sv" in text, text
    with _tree({"top": TOP_LIST}, waivers={key: "kept on purpose"}) as root:
        rc, text = _check(root)
    assert rc == 1 and "top.f: stale waiver: surplus core/unused_unit.sv" in text, text


def test_listed_alternate_definition_wins():
    alt = [e if e != "core/leaf.sv" else "synth/probes/stub/leaf.sv" for e in TOP_LIST]
    got = {(k, d) for k, d, _ in _findings("top", alt)}
    # The stub imports nothing, so b_pkg falls out of the closure.
    assert got == {("surplus", "core/b_pkg.sv")}, got
    assert _findings("top", TOP_LIST) == []


def test_canonical_order_and_emit():
    with _tree({}) as root:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert gf.main(["--emit", "top", "--rtl-root", root]) == 0
        assert out.getvalue().split() == TOP_LIST, out.getvalue()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert gf.main(["--emit", "nothing", "--rtl-root", root]) == 1


def test_canonical_order_puts_dependencies_first_across_groups():
    sources = dict(SOURCES)
    # A prim that needs a common block still follows it.
    sources["prim/prim_ram.sv"] = "module prim_ram (input logic clk);\n" \
                                  "    sync u_s (.clk(clk));\nendmodule\n"
    sources["common/sync.sv"] = "module sync (input logic clk);\nendmodule\n"
    with _tree({}, sources=sources) as root:
        tree = gf.Tree(root)
        order = tree.canonical(tree.closure("top"))
    assert order.index("common/sync.sv") < order.index("prim/prim_ram.sv"), order
    assert order[:2] == ["core/a_pkg.sv", "core/b_pkg.sv"], order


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
