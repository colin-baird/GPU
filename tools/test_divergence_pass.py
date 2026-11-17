#!/usr/bin/env python3
"""Snapshot + verifier + static-check tests for `divergence_pass.py`.

Runnable standalone (`python3 tools/test_divergence_pass.py`) and
discoverable by pytest / registerable with CTest. Every check runs
in-process against the pass module; the assembly checks additionally shell
out to a RISC-V gcc when one is available and skip gracefully otherwise
(matching `AddGpuKernel.cmake`'s no-cross-compiler behavior).

Fixtures live in `tests/divergence_pass/fixtures/`:

  * Positive fixtures have a committed `<name>.expected.s` snapshot,
    regenerated with `--prune-uniform` ON (the default). The pass must
    reproduce it byte-for-byte, `--verify` must accept it, and both the
    input and the instrumented output must assemble.
  * `bad_indirect.s` / `bad_tail.s` / `bad_depth.s` exercise the hard
    static checks (indirect jump, tail call, nesting depth). `bad_depth.s`
    uses genuinely lane-varying guards (lane id + loads) so pruning keeps
    all three regions and the depth check still fires.
  * `call_warn.s` exercises the divergent-region call warning (its guard is
    on the lane id, so it survives pruning).
  * `warp_chain.s` proves a `switch(warp_id)` compare chain is fully pruned;
    `lane_id_branch.s` proves lane-id-derived branches are KEPT (and covers
    inner-first JOIN ordering on the default path); `load_branch.s` proves a
    load-derived condition is KEPT while a sibling uniform branch is pruned.
  * `implicit_bound_loop.s` (real gcc -O2 output) proves CONTROL
    dependence is tracked: a loop bound written with an immediate on both
    arms of a lane-varying `if` is lane-varying after the join, so the
    loop's back-edge is KEPT.
  * `nested_if.noprune.expected.s` is the `--no-prune-uniform` snapshot of
    `nested_if.s`, locking the unpruned instrument-every-branch path.
  * `gemv_kernel.s` (‑O2), `matmul_shared_kernel.s` (‑O2) and
    `matmul_shared_kernel_o1.s` (‑O1, the live kernel_cc build setting) are
    the real kernel_cc kernels, full-scale positive snapshots. Both matmul
    opt levels are warp-uniform throughout (inter-warp divergence only), so
    --prune-uniform proves every branch uniform and emits ZERO SETRPC/JOIN
    -- which is also what lets ‑O1 clear the B-type span limit its uniform
    `switch(warp_id)` compare chain would otherwise blow (span 6664 B).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "divergence_pass" / "fixtures"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import divergence_pass as dp  # noqa: E402

# Positive fixtures: (name, max_depth). Each has a <name>.expected.s
# snapshot the pass must reproduce.
POSITIVE = [
    ("nested_if", dp.DEFAULT_MAX_DEPTH),
    ("loop_exit", dp.DEFAULT_MAX_DEPTH),
    ("multi_ret", dp.DEFAULT_MAX_DEPTH),
    ("ipdom_exit", dp.DEFAULT_MAX_DEPTH),
    ("call_warn", dp.DEFAULT_MAX_DEPTH),
    ("warp_chain", dp.DEFAULT_MAX_DEPTH),
    ("lane_id_branch", dp.DEFAULT_MAX_DEPTH),
    ("load_branch", dp.DEFAULT_MAX_DEPTH),
    ("escaped_slot", dp.DEFAULT_MAX_DEPTH),
    ("implicit_bound_loop", dp.DEFAULT_MAX_DEPTH),
    ("gemv_kernel", dp.DEFAULT_MAX_DEPTH),
    ("matmul_shared_kernel", dp.DEFAULT_MAX_DEPTH),
    ("matmul_shared_kernel_o1", dp.DEFAULT_MAX_DEPTH),
]

RISCV_CC = (shutil.which("riscv64-unknown-elf-gcc")
            or shutil.which("riscv32-unknown-elf-gcc")
            or shutil.which("riscv64-elf-gcc"))
ASM_FLAGS = ["-march=rv32im_zicsr", "-mabi=ilp32", "-c"]


def _instrument(name: str, max_depth: int = dp.DEFAULT_MAX_DEPTH,
                prune_uniform: bool = True):
    src = (FIXTURES / f"{name}.s").read_text()
    inst = dp.Instrumenter(max_depth=max_depth, prune_uniform=prune_uniform)
    return inst, inst.run(src)


def _run_source(src: str):
    """Instrument a synthesised source and check the result verifies."""
    inst = dp.Instrumenter()
    out = inst.run(src)
    assert dp.Verifier().verify(out)
    return inst, out


def _kept(out: str, branch: str) -> bool:
    """True iff the given branch line is immediately preceded by a SETRPC."""
    lines = out.split("\n")
    hits = [i for i, line in enumerate(lines) if line.strip() == branch]
    assert len(hits) == 1, f"expected exactly one {branch!r}, got {len(hits)}"
    return bool(dp.SETRPC_RE.search(lines[hits[0] - 1]))


def _assemble(text: str) -> tuple[bool, str]:
    """Assemble `text` with the RISC-V toolchain. Returns (ok, message).
    Reports ok=True (skipped) when no cross-compiler is present."""
    if not RISCV_CC:
        return True, "skipped (no RISC-V cross-compiler)"
    with tempfile.TemporaryDirectory() as td:
        s = Path(td) / "in.s"
        s.write_text(text)
        obj = Path(td) / "out.o"
        proc = subprocess.run(
            [RISCV_CC, *ASM_FLAGS, str(s), "-o", str(obj)],
            capture_output=True, text=True)
        return proc.returncode == 0, proc.stderr.strip()


# ── Positive snapshot + verify + assemble ──────────────────────────────


def test_positive_snapshots_and_verify():
    for name, max_depth in POSITIVE:
        inst, out = _instrument(name, max_depth)
        expected = (FIXTURES / f"{name}.expected.s").read_text()
        assert out == expected, (
            f"{name}: instrumented output does not match snapshot "
            f"{name}.expected.s (regenerate if the change is intended)")
        assert dp.Verifier().verify(out), (
            f"{name}: --verify rejected freshly instrumented output")


def test_positive_inputs_and_outputs_assemble():
    for name, max_depth in POSITIVE:
        src = (FIXTURES / f"{name}.s").read_text()
        ok_in, msg_in = _assemble(src)
        assert ok_in, f"{name}: input .s failed to assemble: {msg_in}"
        _, out = _instrument(name, max_depth)
        ok_out, msg_out = _assemble(out)
        assert ok_out, (
            f"{name}: instrumented output failed to assemble: {msg_out}")


def test_setrpc_join_counts_balance():
    for name, max_depth in POSITIVE:
        _, out = _instrument(name, max_depth)
        setrpc = out.count("0x0b, 0x5, x0, x0")
        join = out.count("0x0b, 0x6, x0, x0, 0")
        assert setrpc == join, (
            f"{name}: SETRPC count {setrpc} != JOIN count {join}")


# ── Static checks fire on crafted bad inputs ───────────────────────────


def test_indirect_jump_rejected():
    src = (FIXTURES / "bad_indirect.s").read_text()
    try:
        dp.Instrumenter().run(src)
    except dp.PassError as exc:
        assert "indirect jump" in str(exc)
        return
    raise AssertionError("bad_indirect.s was not rejected")


def test_tail_call_rejected():
    src = (FIXTURES / "bad_tail.s").read_text()
    try:
        dp.Instrumenter().run(src)
    except dp.PassError as exc:
        assert "tail call" in str(exc)
        return
    raise AssertionError("bad_tail.s was not rejected")


def test_depth_check_fires_and_relaxes():
    src = (FIXTURES / "bad_depth.s").read_text()
    # bad_depth has 3 nested divergent regions = 3 entries (v3: 1 per
    # region), so --max-depth 2 fires and 4 relaxes.
    try:
        dp.Instrumenter(max_depth=2).run(src)
    except dp.PassError as exc:
        assert "nesting" in str(exc)
    else:
        raise AssertionError("bad_depth.s not rejected at --max-depth 2")
    # Passes with a budget above the region count.
    dp.Instrumenter(max_depth=4).run(src)


def test_matmul_instruments_at_default_depth():
    """Real matmul (‑O2) is warp-uniform throughout, so --prune-uniform
    proves every branch uniform and emits zero SETRPC/JOIN; it instruments
    and verifies clean at the default budget."""
    src = (FIXTURES / "matmul_shared_kernel.s").read_text()
    inst = dp.Instrumenter(max_depth=dp.DEFAULT_MAX_DEPTH)
    out = inst.run(src)  # must not raise
    assert dp.Verifier().verify(out)
    assert inst.kept_branches == 0 and inst.pruned_branches > 0


def test_o1_matmul_instruments_clean():
    """The LIVE case: matmul at ‑O1 (tests/matmul_shared_cc uses ‑O1). With
    instrument-all its uniform switch(warp_id) compare chain blows the
    B-type span (6664 B); --prune-uniform proves the whole kernel uniform,
    emits zero SETRPC/JOIN, and so instruments + verifies + assembles clean
    end-to-end. Without pruning the span check must still fire."""
    src = (FIXTURES / "matmul_shared_kernel_o1.s").read_text()
    inst = dp.Instrumenter(max_depth=dp.DEFAULT_MAX_DEPTH)
    out = inst.run(src)  # must not raise
    assert dp.Verifier().verify(out)
    assert inst.kept_branches == 0
    assert "0x0b, 0x5, x0, x0" not in out  # no SETRPC survived
    ok, msg = _assemble(out)
    assert ok, f"instrumented ‑O1 matmul failed to assemble: {msg}"
    # Instrument-all (no pruning) must still hit the span check it was
    # extended to relieve.
    try:
        dp.Instrumenter(prune_uniform=False).run(src)
    except dp.PassError as exc:
        assert "span" in str(exc)
    else:
        raise AssertionError(
            "‑O1 matmul unexpectedly passed the span check without pruning")


def test_warp_id_compare_chain_pruned():
    """A switch(gpu_warp_id()) compare chain reads only the uniform warp id
    (csrr 0xC00) and immediates, so every branch is pruned: no SETRPC/JOIN,
    output byte-identical to input."""
    inst, out = _instrument("warp_chain")
    assert inst.kept_branches == 0
    assert inst.pruned_branches == 4
    assert "0x0b, 0x5, x0, x0" not in out


def test_lane_id_derived_branches_kept():
    """Branches on the lane id (csrr 0xC01) are genuinely lane-varying and
    must be KEPT (both of the nested pair here)."""
    inst, out = _instrument("lane_id_branch")
    assert inst.kept_branches == 2
    assert inst.pruned_branches == 0
    assert out.count("0x0b, 0x5, x0, x0") == 2


def test_load_derived_branch_kept_uniform_pruned():
    """A branch fed by a memory load off a non-stack base is KEPT (per-lane
    data); a sibling branch on the uniform warp id is pruned. Pins both
    sides of the load taint decision."""
    inst, out = _instrument("load_branch")
    assert inst.kept_branches == 1
    assert inst.pruned_branches == 1
    assert out.count("0x0b, 0x5, x0, x0") == 1


def test_escaped_stack_slot_branches_kept():
    """Audit-finding-2 regression (taint soundness). Function 1: a uniform
    value is spilled to a slot whose ADDRESS escapes into a0 before a call
    -- the callee may store lane-varying data through the pointer, so the
    post-call reload must be tainted and its branch KEPT. Function 2: after
    `addi t0, sp, 20` (frame-address escape), a store through the non-sp
    base t0 may alias any slot, so the reload of 20(sp) is tainted and its
    branch KEPT. Also pins the .insn funct3-literal fix: hex literals like
    the `0x2` in `.insn i 0x0b, 0x2, ...` must NOT lex as x2/sp and fake a
    frame escape (that false trigger would un-prune all of matmul)."""
    inst, out = _instrument("escaped_slot")
    assert inst.kept_branches == 2
    assert inst.pruned_branches == 0
    assert out.count("0x0b, 0x5, x0, x0") == 2
    assert dp.Verifier().verify(out)


def test_no_prune_uniform_snapshot():
    """--no-prune-uniform instruments every branch; --prune-uniform prunes
    the uniform-arg branches. The unpruned path is locked by a snapshot."""
    inst_pruned, out_pruned = _instrument("nested_if")
    assert inst_pruned.kept_branches == 0
    assert "0x0b, 0x5, x0, x0" not in out_pruned

    inst_full, out_full = _instrument("nested_if", prune_uniform=False)
    assert inst_full.kept_branches == 2
    expected = (FIXTURES / "nested_if.noprune.expected.s").read_text()
    assert out_full == expected, (
        "nested_if --no-prune-uniform output does not match "
        "nested_if.noprune.expected.s (regenerate if intended)")
    assert dp.Verifier().verify(out_full)


def test_uniform_stack_reload_pruned_lanevarying_reload_kept():
    """The stack-slot subtlety: a reload of a uniformly-spilled value is
    uniform (pruned); a reload of a lane-varying spill stays tainted
    (kept). Both exercised in one synthesised function."""
    src = (
        "\t.text\n\t.globl f\n\t.type f, @function\nf:\n"
        "\taddi\tsp,sp,-16\n"
        "\tsw\ta0,0(sp)\n"            # spill uniform arg a0
        " #APP\n\tcsrr\tt0,0xC01\n #NO_APP\n"  # lane id -> t0 (tainted)
        "\tsw\tt0,4(sp)\n"           # spill lane-varying value
        "\tlw\ta1,0(sp)\n"          # reload uniform  -> a1 uniform
        "\tbeqz\ta1,.Lu\n"          # PRUNED
        "\tlw\ta2,4(sp)\n"          # reload lane-varying -> a2 tainted
        "\tbeqz\ta2,.Lu\n"          # KEPT
        "\tli\ta0,1\n.Lu:\n"
        "\taddi\tsp,sp,16\n\tret\n"
        "\t.size f, .-f\n")
    inst, _ = _run_source(src)
    assert inst.kept_branches == 1, "lane-varying stack reload must be kept"
    assert inst.pruned_branches == 1, "uniform stack reload must be pruned"


def test_implicit_bound_loop_backedge_kept():
    """Control dependence on real compiler output: the `if` and the loop
    back-edge whose bound it selects are both lane-varying. A data-only
    taint sees `li` on every path into the bound and prunes the back-edge,
    which then panics (cause 0x6) the first time the lanes disagree."""
    inst, out = _instrument("implicit_bound_loop")
    assert inst.kept_branches == 2
    assert inst.pruned_branches == 0
    assert _kept(out, "bgeu\ta5,a0,.L2")
    assert _kept(out, "bne\ta2,a1,.L4")


def test_region_write_taints_at_join_only():
    """The control-dependence rule, both directions. A register written
    with an immediate inside a lane-varying region is lane-varying from the
    region's reconvergence point on (KEPT) -- but INSIDE the region it is
    still uniform among the lanes active there (PRUNED), a register the
    region never writes stays uniform after the join (PRUNED), and a
    full-warp redefinition after the join clears the taint (PRUNED)."""
    src = (
        "\t.text\n\t.globl f\n\t.type f, @function\nf:\n"
        " #APP\n\tcsrr\tt0,0xC01\n #NO_APP\n"
        "\tli\ta1,4\n"
        "\tli\ta2,4\n"
        "\tbeqz\tt0,.Ljoin\n"      # lane id: KEPT
        "\tli\ta1,8\n"            # written under a partial mask
        "\tbeqz\ta1,.Lin\n"       # inside the region: PRUNED
        "\tli\ta3,1\n"
        ".Lin:\n.Ljoin:\n"
        "\tbeqz\ta2,.Lx\n"        # a2 not written in the region: PRUNED
        "\tbnez\ta1,.Lx\n"        # a1 written in the region: KEPT
        "\tli\ta1,0\n"            # every active lane redefines it
        "\tbgtz\ta1,.Lx\n"        # PRUNED
        "\tli\ta0,1\n"
        ".Lx:\n\tret\n"
        "\t.size f, .-f\n")
    inst, out = _run_source(src)
    assert _kept(out, "beqz\tt0,.Ljoin")
    assert not _kept(out, "beqz\ta1,.Lin")
    assert not _kept(out, "beqz\ta2,.Lx")
    assert _kept(out, "bnez\ta1,.Lx"), \
        "a constant written inside a divergent region must taint after the join"
    assert not _kept(out, "bgtz\ta1,.Lx")
    assert (inst.kept_branches, inst.pruned_branches) == (2, 3)


def test_region_store_taints_stack_slot_at_join():
    """The same rule for a tracked stack slot: a uniform value stored to a
    slot under a partial mask leaves the slot holding the old value on the
    masked-off lanes, so its reload after the join is lane-varying."""
    src = (
        "\t.text\n\t.globl g\n\t.type g, @function\ng:\n"
        "\taddi\tsp,sp,-16\n"
        "\tsw\ta0,0(sp)\n"         # slot holds a uniform arg
        " #APP\n\tcsrr\tt0,0xC01\n #NO_APP\n"
        "\tbeqz\tt0,.Lj\n"        # lane id: KEPT
        "\tsw\ta1,0(sp)\n"        # uniform value, partial mask
        ".Lj:\n"
        "\tlw\ta2,0(sp)\n"        # a0 on some lanes, a1 on the rest
        "\tbeqz\ta2,.Lout\n"      # KEPT
        "\tli\ta0,1\n"
        ".Lout:\n"
        "\taddi\tsp,sp,16\n\tret\n"
        "\t.size g, .-g\n")
    inst, out = _run_source(src)
    assert _kept(out, "beqz\tt0,.Lj")
    assert _kept(out, "beqz\ta2,.Lout"), \
        "a slot stored inside a divergent region must taint after the join"
    assert (inst.kept_branches, inst.pruned_branches) == (2, 0)


def test_entry_block_loop_header_merges_backedge():
    """A function whose FIRST block is a loop header re-enters it through
    the back-edge: an argument register that is uniform at entry but
    reloaded from memory inside the loop is lane-varying on re-entry, so a
    branch on it at the top of the function is KEPT."""
    src = (
        "\t.text\n\t.globl h\n\t.type h, @function\nh:\n"
        ".Ltop:\n"
        "\tbeqz\ta1,.Lskip\n"     # uniform on entry, not on re-entry: KEPT
        "\taddi\ta0,a0,1\n"
        ".Lskip:\n"
        "\tlw\ta1,0(a2)\n"        # a1 becomes lane-varying
        "\taddi\ta3,a3,-1\n"
        "\tbnez\ta3,.Ltop\n"      # uniform trip count: PRUNED
        "\tret\n"
        "\t.size h, .-h\n")
    inst, out = _run_source(src)
    assert _kept(out, "beqz\ta1,.Lskip"), \
        "the entry block must merge its back-edge predecessor's taint"
    assert not _kept(out, "bnez\ta3,.Ltop")
    assert (inst.kept_branches, inst.pruned_branches) == (1, 1)


# ── Warnings ───────────────────────────────────────────────────────────


def test_call_in_divergent_region_warns():
    inst, _ = _instrument("call_warn")
    assert any("reachable from inside a divergent region" in w
               for w in inst.warnings), \
        "expected a divergent-region call warning"


# ── Verifier negative ──────────────────────────────────────────────────


def test_verify_rejects_missing_setrpc():
    # lane_id_branch keeps its branches under default pruning, so dropping a
    # SETRPC leaves an orphan JOIN label -> the 1:1 correspondence check
    # fires (a pruned branch legitimately has no SETRPC, but a JOIN without
    # its SETRPC is a real imbalance).
    _, out = _instrument("lane_id_branch")
    lines = out.split("\n")
    tampered = "\n".join(
        l for l in lines
        if "0x0b, 0x5, x0, x0, .Ldiv_join_0" not in l)
    ver = dp.Verifier()
    assert not ver.verify(tampered), \
        "verifier accepted a file with a SETRPC removed"
    assert ver.errors


def test_cli_roundtrip():
    """Smoke-test the CLI entry point (instrument then --verify)."""
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "out.s"
        rc = dp.main([str(FIXTURES / "nested_if.s"), "-o", str(out_path)])
        assert rc == 0
        rc = dp.main([str(out_path), "--verify"])
        assert rc == 0


def test_cli_no_prune_flag():
    """`--no-prune-uniform` on the CLI instruments every branch; the default
    prunes the uniform-arg branches to nothing."""
    with tempfile.TemporaryDirectory() as td:
        default_out = Path(td) / "default.s"
        full_out = Path(td) / "full.s"
        assert dp.main([str(FIXTURES / "nested_if.s"),
                        "-o", str(default_out)]) == 0
        assert dp.main([str(FIXTURES / "nested_if.s"), "--no-prune-uniform",
                        "-o", str(full_out)]) == 0
        assert "0x0b, 0x5, x0, x0" not in default_out.read_text()
        assert full_out.read_text().count("0x0b, 0x5, x0, x0") == 2


# ── Standalone runner ──────────────────────────────────────────────────


def _all_tests():
    return [v for k, v in sorted(globals().items())
            if k.startswith("test_") and callable(v)]


def main() -> int:
    failures = 0
    if not RISCV_CC:
        print("note: no RISC-V cross-compiler found; assembly checks are "
              "skipped", file=sys.stderr)
    for fn in _all_tests():
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {fn.__name__}: {exc!r}")
    total = len(_all_tests())
    print(f"\n{total - failures}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
