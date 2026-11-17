#!/usr/bin/env python3
"""Tests for `check_comment_only.py` and `comment_strip.py`.

Runnable standalone (`python3 tools/test_check_comment_only.py`) and
registered with CTest. Every case runs in-process on synthesised text.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_comment_only as cco  # noqa: E402
import comment_strip  # noqa: E402

SV_BASE = """\
// A long header that explains the unit.
// It runs to several lines.
module m (
    input  logic clk,     // the clock
    output logic q_q      /* registered */
);
    // no-reset: q_q is only read when valid_q is set.
    always_ff @(posedge clk) begin
        q_q <= 1'b1;      // verilator lint_off WIDTH
    end
    /* verilator lint_off UNUSED */
    logic unused;
    /* verilator lint_on UNUSED */
    initial $display("// not a comment %s", "/* nor this */");
endmodule
"""

CPP_BASE = """\
// Header prose.
#include <vector>
struct S {
    int* peer_ = nullptr;   // back-pointer
    int limit_ = 1'000;     // config
    char c = '/';           /* a slash, not a comment opener */
    const char* s = "// in a string";
    const char* r = R"x(// raw /* text */)x";
};
int f(int a) {
    return a / 2;  // NOLINT(readability-magic-numbers)
}
"""


def _problems(base, new, lang):
    return cco.compare(base, new, lang)


def test_identity_passes():
    assert not _problems(SV_BASE, SV_BASE, "sv")
    assert not _problems(CPP_BASE, CPP_BASE, "cpp")


def test_comment_edits_pass():
    new = SV_BASE.replace(
        "// A long header that explains the unit.\n// It runs to several lines.\n",
        "// m: one line.\n")
    new = new.replace("     // the clock", "")
    new = new.replace("/* registered */", "// REGISTERED")
    new = new.replace("q_q is only read when valid_q is set.", "consumed under valid_q.")
    assert not _problems(SV_BASE, new, "sv")
    new_cpp = CPP_BASE.replace("// Header prose.\n", "")
    new_cpp = new_cpp.replace("/* a slash, not a comment opener */", "")
    assert not _problems(CPP_BASE, new_cpp, "cpp")


def test_reindent_passes_rewrap_fails():
    reindented = SV_BASE.replace("        q_q <= 1'b1;", "            q_q   <=   1'b1;")
    assert not _problems(SV_BASE, reindented, "sv")
    rewrapped = SV_BASE.replace("    input  logic clk,", "    input\n    logic clk,")
    assert _problems(SV_BASE, rewrapped, "sv")


def test_one_token_change_fails():
    assert _problems(SV_BASE, SV_BASE.replace("1'b1", "1'b0"), "sv")
    assert _problems(CPP_BASE, CPP_BASE.replace("a / 2", "a / 3"), "cpp")
    assert _problems(SV_BASE, SV_BASE.replace("    logic unused;\n", ""), "sv")


def test_string_contents_are_code():
    changed = SV_BASE.replace('"/* nor this */"', '"/* nor that */"')
    assert _problems(SV_BASE, changed, "sv")
    changed = CPP_BASE.replace("// raw /* text */", "// raw /* TEXT */")
    assert _problems(CPP_BASE, changed, "cpp")
    changed = CPP_BASE.replace('"// in a string"', '"// in a strinG"')
    assert _problems(CPP_BASE, changed, "cpp")


def test_dropping_a_tool_tag_fails():
    assert _problems(SV_BASE, SV_BASE.replace("      // verilator lint_off WIDTH", ""), "sv")
    assert _problems(SV_BASE, SV_BASE.replace(
        "    // no-reset: q_q is only read when valid_q is set.\n", ""), "sv")
    assert _problems(CPP_BASE, CPP_BASE.replace("   // back-pointer", ""), "cpp")
    assert _problems(CPP_BASE, CPP_BASE.replace("     // config", ""), "cpp")
    assert _problems(CPP_BASE, CPP_BASE.replace(
        "  // NOLINT(readability-magic-numbers)", ""), "cpp")


def test_changing_or_moving_a_tool_tag_fails():
    assert _problems(SV_BASE, SV_BASE.replace("lint_off WIDTH", "lint_off UNUSED"), "sv")
    moved = SV_BASE.replace("    /* verilator lint_off UNUSED */\n    logic unused;\n",
                            "    logic unused;\n    /* verilator lint_off UNUSED */\n")
    assert _problems(SV_BASE, moved, "sv")
    added = SV_BASE.replace("    logic unused;", "    logic unused;  // verilator public")
    assert _problems(SV_BASE, added, "sv")


def test_prose_mentioning_a_tag_word_is_not_a_tag():
    """`config` is a tag only as the first word of a comment, which is how
    the timing-naming lint reads it."""
    new = CPP_BASE.replace("// Header prose.", "// Header prose about the config block.")
    assert not _problems(CPP_BASE, new, "cpp")


def test_digit_separator_is_not_a_char_literal():
    code = comment_strip.code_only("int x = 1'000; // c\nint y = 2; // d\n", "cpp")
    assert code == ["int x = 1'000;", "int y = 2;"]


def test_sv_tick_is_not_a_literal_delimiter():
    code = comment_strip.code_only("assign a = 1'b0; // x\nassign b = '0; // y\n", "sv")
    assert code == ["assign a = 1'b0;", "assign b = '0;"]


def test_block_comment_spanning_lines():
    text = "a = /* one\n two */ b;\nc;\n"
    assert comment_strip.code_only(text, "sv") == ["a =", "b;", "c;"]
    assert not _problems(text, "a =\n b;\nc;\n", "sv")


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
