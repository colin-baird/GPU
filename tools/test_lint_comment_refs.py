#!/usr/bin/env python3
"""Tests for `lint_comment_refs.py`.

Runnable standalone (`python3 tools/test_lint_comment_refs.py`). Every case
runs in-process on synthesised trees; no repository file is read.
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comment_strip  # noqa: E402
import lint_comment_refs as lcr  # noqa: E402

SPEC = """\
# Spec

## 1. Overview
## 4. Pipeline
### 4.3 Issue
### 4.4 Operand Collection
### 4.5 Dispatch
#### 4.6.1 Tensor
### 4.7 Writeback

```
# 9.9 not a heading, it is inside a code block
```

## Appendix B: Contract
### B.3 Informational Counters
"""

TRACE_DOC = """\
# Trace
## 4. Boundary traces
### 4.8 RTL replay
"""

SIM_HEADER = """\
// gpu_sim cache: CommentOnlyName is not code.
namespace gpu_sim {
class L1Cache {
  public:
    bool line_port_free() const;
    void retire_entry();
    int current_entry_ = 0;
};
class ALUUnit {};
}  // namespace gpu_sim
"""

RTL_PKG = """\
package issue_pkg;
  localparam int WB_OFF_ALU = 8;
endpackage
module alu_unit (input logic clk, output logic busy_q);
  logic grant_line;
endmodule
"""

TB_HARNESS = """\
namespace rtl_tb {
struct SocTopHarness { bool machine_quiet(); };
}
"""


def _tree(extra):
    files = {
        lcr.SPEC_PATH: SPEC,
        "resources/trace_and_perf_counters.md": TRACE_DOC,
        "resources/rtl_coding_standard.md": "# Standard\n## Imports\n",
        "sim/include/gpu_sim/timing/cache.h": SIM_HEADER,
        "sim/src/timing/cache.cpp": "#include \"gpu_sim/timing/cache.h\"\n",
        "rtl/core/issue_pkg.sv": RTL_PKG,
        "rtl/tb/harness.h": TB_HARNESS,
        "rtl/core/wb_arbiter.sv": "module wb_arbiter; endmodule\n",
        "rtl/sm_top.f": "rtl/core/wb_arbiter.sv\n",
        "tests/CMakeLists.txt": "if(EXISTS ${dir}/gpt2_manifest.h)\nendif()\n",
    }
    files.update(extra)
    return comment_strip.dict_tree(files)


def _findings(path, text, kinds=lcr.KINDS):
    tree = _tree({path: text})
    return [(line, kind, cite) for p, line, kind, cite in lcr.scan(tree, kinds=kinds)
            if p == path]


def _cites(path, text, kind):
    return [cite for _, k, cite in _findings(path, text, (kind,)) if k == kind]


# --- section ---------------------------------------------------------------

def test_spec_sections_resolve():
    text = ("// spec §4.7 and §4.6.1's tensor FIFO; spec sec 4.3; sec. 4.5.\n"
            "// §4.4/§4.5 forward; (spec §1) ; Appendix B.3; §B.3; §§4.7\n"
            "int x;  // spec section 4.3, § 4.7\n")
    assert _cites("sim/src/a.cpp", text, "section") == []


def test_missing_spec_sections_reported():
    text = ("// spec §4.10 is gone, §9.9 sits in a code fence, §4.6.2 never existed\n"
            "// spec section 3.9 and sec 4.2; Appendix B.9; Appendix C\n")
    assert _cites("rtl/core/a.sv", text, "section") == [
        "spec §4.10", "§9.9", "§4.6.2", "spec section 3.9", "sec 4.2", "Appendix B.9",
        "Appendix C"]


def test_list_continuations_checked():
    cites = _cites("sim/src/a.cpp", "// sec 4.3/4.8 and sec 4.7, 5.7 here\n", "section")
    assert cites == ["4.8 (after sec 4.3)", "5.7 (after sec 4.7)"]
    # A plain count after a citation is not a continuation.
    assert _cites("sim/src/a.cpp", "// (spec §4.7, 4 stages)\n", "section") == []


def test_other_documents_are_not_the_spec():
    text = ("// (rtl_coding_standard.md § Imports); panic contract §5;\n"
            "// UG-01068 §3.12 says; the vendor guide's section 3.9; schema sec 4.7.4\n"
            "// the trace schema (`resources/trace_and_perf_counters.md` sec 4.8)\n")
    assert _cites("rtl/core/a.sv", text, "section") == []


def test_named_document_sections_are_checked_in_that_document():
    text = "// trace_and_perf_counters.md sec 4.9 is missing\n"
    assert _cites("runner/a.cpp", text, "section") == ["trace_and_perf_counters.md sec 4.9"]


def test_document_name_broken_across_lines():
    text = "// see trace_and_perf_\n// counters.md sec 4.8 for the schema\n"
    assert _cites("runner/a.cpp", text, "section") == []
    text = "// see trace_and_perf_\n// counters.md sec 4.1 for the schema\n"
    assert _cites("runner/a.cpp", text, "section") == ["trace_and_perf_counters.md sec 4.1"]


def test_unprefixed_number_of_a_named_document_is_not_reported():
    text = ("// The schema lives in trace_and_perf_counters.md.\n"
            "int y;\n"
            "// The record carries a line address and nothing else (§4.8).\n")
    assert _cites("sim/src/a.cpp", text, "section") == []


def test_heading_numbers():
    heads = lcr.heading_numbers(SPEC)
    assert {"1", "4", "4.3", "4.6.1", "B", "B.3"} <= heads
    assert "9.9" not in heads
    assert "S" not in heads


# --- path ------------------------------------------------------------------

def test_existing_paths_pass():
    text = ("// see cache.h, gpu_sim/timing/cache.h, sim/src/timing/cache.cpp,\n"
            "// /rtl/core/wb_arbiter.sv, ../core/wb_arbiter.sv, `sm_top.f`, spec.md?\n"
            "// resources/gpu_architectural_spec.md and wb_arbiter.sv's port\n")
    assert _cites("rtl/core/a.sv", text, "path") == ["spec.md"]


def test_missing_paths_reported():
    text = "// moved: cache_old.h and sim/src/timing/tag_array.cpp; tools/x.py\n"
    assert _cites("sim/src/a.cpp", text, "path") == [
        "cache_old.h", "sim/src/timing/tag_array.cpp", "tools/x.py"]


def test_path_suffix_must_align_on_a_slash():
    assert _cites("sim/src/a.cpp", "// timing/cache.h ok, iming/cache.h not\n", "path") == [
        "iming/cache.h"]


def test_unresolvable_tokens_are_skipped():
    text = ("// rtl_*_unit.sv, <unit>.sv, tb_<unit>.cpp, {a,b}.sv, $(DIR)/x.sv\n"
            "// https://example.com/docs/readme.md and #include <elf.h>\n"
            "// verilated.h, Vsm_top.h, Vsm_top___024root.h, hdk/common/lib/hbm.sv\n"
            "//   (pending(t-1))[w][entry.f]\n"
            "// generated: gpt2_manifest.h; the .h and .cpp halves; 0.5f\n")
    assert _cites("sim/src/a.cpp", text, "path") == []


def test_path_broken_across_lines():
    text = "// test_sfu_\n// timing.cpp drives it\n"
    tree = _tree({"sim/src/a.cpp": text, "sim/tests/test_sfu_timing.cpp": ""})
    assert [f for f in lcr.scan(tree, kinds=("path",)) if f[0] == "sim/src/a.cpp"] == []
    assert _cites("sim/src/a.cpp", text, "path") == ["test_sfu_timing.cpp"]


# --- sim-symbol ------------------------------------------------------------

def test_scoped_symbols():
    text = ("// L1Cache::line_port_free() and L1Cache::is_pinned() and\n"
            "// gpu_sim::L1Cache::retire_entry; issue_pkg::WB_OFF_ALU; std::deque;\n"
            "// other_pkg::NAME; rtl_tb::SocTopHarness::machine_quiet(); TagArray::read\n"
            "// lower_ns::thing; ALUUnit::CommentOnlyName\n")
    assert _cites("rtl/core/a.sv", text, "sim-symbol") == [
        "L1Cache::is_pinned()", "TagArray::read", "ALUUnit::CommentOnlyName"]


def test_scoped_symbols_only_in_rtl():
    assert _cites("sim/src/a.cpp", "// L1Cache::is_pinned()\n", "sim-symbol") == []


def test_backticked_symbols_in_a_sim_paragraph():
    text = ("// Sim mirror: `L1Cache` (sim/src/timing/cache.cpp -- `line_port_free()`,\n"
            "// `grant_line_port_gather()`, `current_entry_`, `complete_fill`,\n"
            "// `AluUnit`, `ALUUnit`, `kTmemrdLookahead`, `stale_valid_q`, `grant_line`,\n"
            "// `WB_OFF_ALU`, `prev_C`, `valid`, `Scoreboard`, `CommentOnlyName`).\n"
            "//\n"
            "// Not about the model: `drain_chain_head()` and `stale_name`.\n")
    assert _cites("rtl/core/a.sv", text, "sim-symbol") == [
        "`grant_line_port_gather()`", "`complete_fill`", "`AluUnit`",
        "`kTmemrdLookahead`", "`CommentOnlyName`"]


def test_sim_mentions():
    for phrase in ("the simulator", "the timing model", "the sim", "gpu_sim/types.h",
                   "Sim mirror"):
        text = f"// {phrase} has `drain_chain_head()`.\n"
        assert _cites("rtl/core/a.sv", text, "sim-symbol") == ["`drain_chain_head()`"], phrase
    for phrase in ("Verilator lint/sim only", "SIM/LINT ONLY", "a simulation", "sim-only"):
        text = f"// {phrase} has `drain_chain_head()`.\n"
        assert _cites("rtl/core/a.sv", text, "sim-symbol") == [], phrase


def test_paragraphs():
    comments = [(0, " a"), (1, " b"), (2, ""), (3, " c"), (5, " d")]
    assert lcr.paragraphs(comments) == [[(0, " a"), (1, " b")], [(3, " c")], [(5, " d")]]


# --- driver ----------------------------------------------------------------

def test_output_order_and_kinds_filter():
    text = "// §4.10 at wb_arbiter.sv:3 in gone.h\n"
    found = _findings("rtl/core/a.sv", text)
    assert found == [(1, "section", "§4.10"), (1, "path", "gone.h")]
    assert _findings("rtl/core/a.sv", text, ("path",)) == [(1, "path", "gone.h")]


def test_roots_limit_the_scan():
    tree = _tree({"rtl/core/a.sv": "// §4.10\n", "rtl/tb/b.cpp": "// §4.10\n"})
    assert [f[0] for f in lcr.scan(tree, roots=["rtl/core"])] == ["rtl/core/a.sv"]
    assert [f[0] for f in lcr.scan(tree, roots=["rtl"])] == ["rtl/core/a.sv", "rtl/tb/b.cpp"]


def _run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = lcr.main(argv)
    return code, out.getvalue()


def test_main_on_a_directory():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "resources"))
        os.makedirs(os.path.join(root, "rtl", "core"))
        with open(os.path.join(root, lcr.SPEC_PATH), "w") as f:
            f.write(SPEC)
        with open(os.path.join(root, "rtl", "core", "a.sv"), "w") as f:
            f.write("// §4.7 fine, §4.10 not\nmodule a; endmodule\n")
        code, out = _run_main(["--repo-root", root])
        assert code == 1 and out == "rtl/core/a.sv:1: [section] §4.10\n", (code, out)
        code, out = _run_main(["--repo-root", root, "--report-only", "--summary"])
        assert code == 0
        assert out.splitlines() == ["section: 1", "path: 0", "sim-symbol: 0", "total: 1"]
        code, out = _run_main(["--repo-root", root, "--kinds", "path"])
        assert code == 0 and out == ""
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                lcr.main(["--repo-root", root, "--kinds", "bogus"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("an unknown kind must be a usage error")


def test_git_ref_reader_parses_batch_output():
    blobs = {"rtl/core/a.sv": "// §4.10\n", lcr.SPEC_PATH: SPEC}
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if "ls-tree" in cmd:
            listing = "\0".join(list(blobs) + ["gone.sv"]) + "\0"
            return subprocess.CompletedProcess(cmd, 0, listing.encode(), b"")
        assert "cat-file" in cmd and cmd[cmd.index("-C") + 1] == "/repo"
        out = b""
        for line in kwargs["input"].decode().splitlines():
            ref, path = line.split(":", 1)
            assert ref == "abc123"
            if path in blobs:
                data = blobs[path].encode()
                out += f"{'0' * 40} blob {len(data)}\n".encode() + data + b"\n"
            else:
                out += f"{line} missing\n".encode()
        return subprocess.CompletedProcess(cmd, 0, out, b"")

    real_run = comment_strip.subprocess.run
    comment_strip.subprocess.run = fake_run
    try:
        tree = comment_strip.git_ref_tree("/repo", "abc123")
        assert tree.read("gone.sv") == ""
        assert lcr.scan(tree) == [("rtl/core/a.sv", 1, "section", "§4.10")]
    finally:
        comment_strip.subprocess.run = real_run
    assert any("ls-tree" in c and "abc123" in c for c in calls)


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
