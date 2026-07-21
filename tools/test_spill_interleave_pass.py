#!/usr/bin/env python3
"""Snapshot + bail + static-check tests for `spill_interleave_pass.py`.

Runnable standalone (`python3 tools/test_spill_interleave_pass.py`) and
discoverable by pytest / registerable with CTest, mirroring
`tools/test_divergence_pass.py`. Every check runs in-process against the pass
module; the assembly checks additionally shell out to a RISC-V gcc when one is
available and skip gracefully otherwise (matching `AddGpuKernel.cmake`'s
no-cross-compiler behaviour).

Fixtures live in `tests/spill_interleave_pass/fixtures/`:

  * Positive fixtures have a committed `<name>.expected.s` snapshot the pass
    must reproduce byte-for-byte, and both input and output must assemble:
      - `small_frame`  : word spills, small frame (imm12 tp-mirror + N<=2047).
      - `big_frame`    : frame + offsets large enough to force the `li gp`
                         path for both accesses and the tp mirror.
      - `subword`      : lb/lbu/lh/lhu/sh/sb sub-word accesses.
      - `multi_func`   : two functions with callee-saved saves and a `call`
                         (cross-function frame layout survives transparently).
      - `matmul_shared_kernel` / `softmax_kernel` : the real compiler-generated
                         kernel_cc kernels (‑O1 / ‑O2), full-scale snapshots.
  * `bail_addr_taken.s` takes a frame slot's address (`addi a0, sp, 4`); the
    pass must leave the whole file BYTE-IDENTICAL and emit a warning, and
    `--require` must turn that into a non-zero exit.
  * `bad_depth.s` is a call chain whose summed frames (608+608+16 = 1232 B)
    exceed STACK_PER_LANE (1024 B); the depth check is a HARD ERROR.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "spill_interleave_pass" / "fixtures"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import spill_interleave_pass as sip  # noqa: E402

# Positive fixtures: each has a <name>.expected.s snapshot the pass reproduces.
POSITIVE = [
    "small_frame",
    "big_frame",
    "subword",
    "multi_func",
    "matmul_shared_kernel",
    "softmax_kernel",
]

RISCV_CC = (shutil.which("riscv64-unknown-elf-gcc")
            or shutil.which("riscv32-unknown-elf-gcc")
            or shutil.which("riscv64-elf-gcc"))
ASM_FLAGS = ["-march=rv32im_zicsr", "-mabi=ilp32", "-c"]


def _run(name: str, require: bool = False):
    src = (FIXTURES / f"{name}.s").read_text()
    inter = sip.SpillInterleaver()
    return inter, inter.run(src)


def _assemble(text: str) -> tuple[bool, str]:
    """Assemble `text`. Returns (ok, message); ok=True (skipped) with no CC."""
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


# ── Positive snapshots ─────────────────────────────────────────────────


def test_positive_snapshots():
    for name in POSITIVE:
        inter, out = _run(name)
        expected = (FIXTURES / f"{name}.expected.s").read_text()
        assert not inter.bailed, f"{name}: unexpectedly bailed"
        assert out == expected, (
            f"{name}: rewritten output does not match snapshot "
            f"{name}.expected.s (regenerate if the change is intended)")


def test_positive_inputs_and_outputs_assemble():
    for name in POSITIVE:
        src = (FIXTURES / f"{name}.s").read_text()
        ok_in, msg_in = _assemble(src)
        assert ok_in, f"{name}: input .s failed to assemble: {msg_in}"
        _, out = _run(name)
        ok_out, msg_out = _assemble(out)
        assert ok_out, (
            f"{name}: rewritten output failed to assemble: {msg_out}")


def test_no_sp_memory_access_survives_rewrite():
    """After the rewrite no `off(sp)` memory access remains: every spill is
    tp/gp-relative. (The virtual `addi sp,sp,imm` bookkeeping stays.)"""
    import re
    sp_mem = re.compile(r"-?\d*\(sp\)")
    for name in POSITIVE:
        _, out = _run(name)
        for line in out.split("\n"):
            mn = sip._mnemonic(line)
            if mn in sip.ACCESS_OPS:
                assert not sp_mem.search(line), (
                    f"{name}: sp-relative access survived: {line!r}")


def test_frame_adjust_gets_tp_mirror():
    """Every `addi sp,sp,imm` is followed by a tp mirror (addi tp or li gp)."""
    for name in ("small_frame", "big_frame"):
        _, out = _run(name)
        lines = out.split("\n")
        for i, line in enumerate(lines):
            if sip._mnemonic(line) == "addi" and \
                    sip._operands(line)[:2] == ["sp", "sp"]:
                nxt = lines[i + 1].strip()
                assert nxt.startswith("addi\ttp,tp,") or \
                    nxt.startswith("li\tgp,"), (
                        f"{name}: no tp mirror after {line!r}, got {nxt!r}")


def test_li_gp_path_exercised_by_big_frame():
    """big_frame's 64-byte offset -> N=2048 (>2047) and its 128 B frame ->
    Δtp=4096 must both take the `li gp` path; small_frame must not."""
    _, big = _run("big_frame")
    assert "li\tgp,2048" in big, "big_frame N=2048 should use the li gp path"
    assert "li\tgp,-4096" in big and "li\tgp,4096" in big, \
        "big_frame frame adjust should use the li gp mirror"
    _, small = _run("small_frame")
    assert "li\tgp," not in small, "small_frame should stay on the imm12 path"


# ── Bail (all-or-nothing) ──────────────────────────────────────────────


def test_address_taken_bails_byte_identical():
    src = (FIXTURES / "bail_addr_taken.s").read_text()
    inter = sip.SpillInterleaver()
    out = inter.run(src)
    assert inter.bailed, "address-taken fixture should bail"
    assert out == src, "bail must leave the file byte-identical"
    assert "sp" in (inter.bail_reason or ""), \
        "bail reason should name the offending sp use"


def test_require_turns_bail_into_nonzero_exit():
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "out.s"
        # Default: bail copies through, exit 0.
        rc = sip.main([str(FIXTURES / "bail_addr_taken.s"),
                       "-o", str(out_path)])
        assert rc == 0
        assert out_path.read_text() == \
            (FIXTURES / "bail_addr_taken.s").read_text()
        # --require: bail is a non-zero exit.
        rc = sip.main([str(FIXTURES / "bail_addr_taken.s"), "--require",
                       "-o", str(out_path)])
        assert rc == 1


# ── Static depth check (hard error) ────────────────────────────────────


def test_depth_check_is_hard_error():
    src = (FIXTURES / "bad_depth.s").read_text()
    try:
        sip.SpillInterleaver().run(src)
    except sip.PassError as exc:
        assert "stack depth" in str(exc)
        return
    raise AssertionError("bad_depth.s was not rejected by the depth check")


def test_depth_check_passes_within_budget():
    """The real matmul kernel (kernel_main frame 96 -> two leaf functions)
    is well within STACK_PER_LANE and must not trip the depth check."""
    src = (FIXTURES / "matmul_shared_kernel.s").read_text()
    inter = sip.SpillInterleaver()
    inter.run(src)  # must not raise
    assert not inter.bailed


# ── CLI ────────────────────────────────────────────────────────────────


def test_cli_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "out.s"
        rc = sip.main([str(FIXTURES / "small_frame.s"), "-o", str(out_path)])
        assert rc == 0
        assert out_path.read_text() == \
            (FIXTURES / "small_frame.expected.s").read_text()


def test_cli_no_stack_kernel_passthrough():
    """A stack-free positive check via the depth path: a file with no sp use
    round-trips unchanged (no bail, no rewrite)."""
    src = "\t.text\n\t.globl f\n\t.type f, @function\nf:\n\tli\ta0,7\n\tret\n\t.size f, .-f\n"
    inter = sip.SpillInterleaver()
    out = inter.run(src)
    assert not inter.bailed
    assert out == src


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
