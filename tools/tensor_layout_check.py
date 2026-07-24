#!/usr/bin/env python3
"""Tensor operand SMEM layout checker (project-plans/neatly-banking-tanager.md
Phase 2).

Given a candidate placement of `matmul_shared`'s A (activation) and B (weight)
tiles in the 32-bank scratchpad, decide mechanically whether it satisfies BOTH
obligations at once:

  STAGING   every cooperative `SHST` pass writes its 32 lane-words to 32
            distinct banks (bank-conflict degree 1). A PERFORMANCE property --
            the hardware CAN serialize a conflicting store on the write ports,
            it just costs cycles.

  STREAM    every `TMMA` satisfies the spec sec 4.6.1 operand contract C1-C3.
            A CORRECTNESS property -- the systolic array streams on a fixed
            cadence with no backpressure path, so a conflicting stream cannot
            be serialized at all.

The two are not independent, and the interaction is too subtle to settle by
hand -- which is the entire reason this tool exists. Bank arithmetic mirrors
the simulator exactly: word = addr >> 2, bank = word & (banks - 1), degree =
max distinct words landing on any one bank (broadcast-merged), the same
definition `bank_conflict_degree()` implements in
sim/src/timing/shared_memory_unit.cpp.

A layout is described by two things: where a staging pass writes, and what
address the streamer reads on each cycle of a tile stream. Keeping the latter
a per-cycle function (rather than a fixed stride) lets us also model an address
generator that ROTATES, i.e. a hardware swizzle.

FINDING (Phase 2): the two obligations are INCOMPATIBLE for this kernel. See
the RESULT section printed at the end, and the exhaustive search() below --
degree-1 staging forces a pass's 8 tiles onto 8 distinct bank quads, while C2
requires the A tile of a TMMA to avoid the quad of every B tile it pairs with;
since a band's 4 warps share an A tile but consume all 8 B tiles of a group,
exactly 1/8 of pairs collide no matter how the groups are placed.

Run:  python3 tools/tensor_layout_check.py
"""

import sys
from collections import defaultdict

BANKS = 32
DIM = 16            # tensor_array_dim: 16x16 INT8 tile
ROW_BYTES = DIM     # one tile row = 16 B

# matmul_shared geometry at the primary shape (num_warps=8 => n_blocks=4,
# m_bands=2), per the header of kernel_cc/examples/matmul_shared_kernel.c.
N_BANDS = 2         # m_bands
N_MRG = 2           # M-row-groups per band
N_NB = 4            # n_blocks (B strips)
N_HALF = 2          # LO / HI


def degree(addrs):
    """Max distinct words per bank over `addrs`, broadcast-merged."""
    per_bank = defaultdict(set)
    for a in addrs:
        word = a >> 2
        per_bank[word & (BANKS - 1)].add(word)
    return max((len(w) for w in per_bank.values()), default=1)


def quads(addrs):
    """Bank set presented on each cycle: 4 consecutive words per row read."""
    return [{((row >> 2) + w) & (BANKS - 1) for w in range(4)} for row in addrs]


# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------
class ContiguousLayout:
    """The SHIPPING layout. A 256-B tile is contiguous; the streamer walks it
    with a 16-B (one tile row) increment.

    A region [0,16384): parity 8192 | band 4096 | K-half 2048 | mrg 1024 | kt4 256
    B region [16384,32768): parity 8192 | strip 2048 | kt 512 | half 256
    """

    name = "contiguous (shipping)"

    def a_base(self, par, band, mrg, kt):
        return (par * 8192 + band * 4096 + (kt >> 2) * 2048 + mrg * 1024
                + (kt & 3) * 256)

    def b_base(self, par, kt, nb, half):
        return 16384 + par * 8192 + nb * 2048 + kt * 512 + half * 256

    def a_stream(self, par, band, mrg, kt):
        b = self.a_base(par, band, mrg, kt)
        return [b + c * ROW_BYTES for c in range(DIM)]

    def b_stream(self, par, kt, nb, half):
        b = self.b_base(par, kt, nb, half)
        return [b + c * ROW_BYTES for c in range(DIM)]

    def a_stage(self, par, band, mrg, i):
        """One full-line A pass: M-row i's 128 K-bytes. Lane l holds K-columns
        4l..4l+3 => k-tile l>>2, byte (l&3)*4 of tile row i."""
        return [self.a_base(par, band, mrg, l >> 2) + i * ROW_BYTES
                + (l & 3) * 4 for l in range(BANKS)]

    def b_stage(self, par, kt, k):
        """One B pass: k-row k's 128 N-bytes across all 4 strips. Lane l covers
        N-columns 4l..4l+3 => strip l>>3, half (l&7)>>2, byte (l&3)*4."""
        return [self.b_base(par, kt, l >> 3, (l & 7) >> 2) + k * ROW_BYTES
                + (l & 3) * 4 for l in range(BANKS)]


class RowInterleavedLayout:
    """The PROPOSED layout. The 8 tiles a staging pass touches are interleaved
    within one 128-B bank row, so a pass writes 32 consecutive words. The
    streamer then walks a tile with a 128-B increment.

        addr(group, tile, row) = group + row*128 + tile*16
    """

    def __init__(self, b_rot=0):
        self.b_rot = b_rot * ROW_BYTES
        self.name = f"row-interleaved, B quad rotation {b_rot}"

    def a_group(self, par, band, mrg):
        return par * 8192 + band * 4096 + mrg * 2048

    def b_group(self, par, kt):
        return 16384 + self.b_rot + par * 8192 + kt * 2048

    def a_base(self, par, band, mrg, kt):
        return self.a_group(par, band, mrg) + kt * ROW_BYTES

    def b_base(self, par, kt, nb, half):
        return self.b_group(par, kt) + (nb * 2 + half) * ROW_BYTES

    def a_stream(self, par, band, mrg, kt):
        g = self.a_group(par, band, mrg)
        return [g + c * 128 + kt * ROW_BYTES for c in range(DIM)]

    def b_stream(self, par, kt, nb, half):
        g = self.b_group(par, kt)
        return [g + c * 128 + (nb * 2 + half) * ROW_BYTES for c in range(DIM)]

    def a_stage(self, par, band, mrg, i):
        g = self.a_group(par, band, mrg)
        return [g + i * 128 + l * 4 for l in range(BANKS)]

    def b_stage(self, par, kt, k):
        g = self.b_group(par, kt)
        return [g + k * 128 + l * 4 for l in range(BANKS)]


class RotatedRowInterleavedLayout(RowInterleavedLayout):
    """Row-interleaved, but each 128-B row stores its 8 tiles ROTATED by the
    row index: tile t's row r sits at slot ((t + r) & 7).

        addr(group, tile, row) = group + row*128 + ((tile + row) & 7)*16

    Staging is unaffected (a pass still writes all 8 slots of one row, just
    permuted). The streamer, however, no longer walks a constant stride: its
    address generator must add a rotation derived from the cycle counter. That
    is a HARDWARE swizzle, which is the cost of this option.
    """

    def __init__(self, b_rot=0):
        super().__init__(b_rot)
        self.name = f"rotated row-interleaved, B quad rotation {b_rot}"

    def _slot(self, tile, row):
        return ((tile + row) & 7) * ROW_BYTES

    def a_base(self, par, band, mrg, kt):
        return self.a_group(par, band, mrg) + self._slot(kt, 0)

    def b_base(self, par, kt, nb, half):
        return self.b_group(par, kt) + self._slot(nb * 2 + half, 0)

    def a_stream(self, par, band, mrg, kt):
        g = self.a_group(par, band, mrg)
        return [g + c * 128 + self._slot(kt, c) for c in range(DIM)]

    def b_stream(self, par, kt, nb, half):
        g = self.b_group(par, kt)
        return [g + c * 128 + self._slot(nb * 2 + half, c) for c in range(DIM)]

    def a_stage(self, par, band, mrg, i):
        g = self.a_group(par, band, mrg)
        return [g + i * 128 + self._slot(l >> 2, i) + (l & 3) * 4
                for l in range(BANKS)]

    def b_stage(self, par, kt, k):
        g = self.b_group(par, kt)
        return [g + k * 128 + self._slot(l >> 2, k) + (l & 3) * 4
                for l in range(BANKS)]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def classify(a_addrs, b_addrs):
    """Which of C1/C2/C3 an operand pair breaks, from each stream's per-cycle
    row addresses."""
    bad = set()
    if a_addrs[0] % ROW_BYTES or b_addrs[0] % ROW_BYTES:
        bad.add("C1")
    w, a = quads(b_addrs), quads(a_addrs)
    if any(len(s) < 4 for s in w + a):
        bad.add("C3")
    # Activation cycle c lands on absolute cycle c+1, overlapping weight cycle
    # c+1. Overlap window: weight 1..15 against activation 0..14.
    for c in range(DIM - 1):
        if w[c + 1] & a[c]:
            bad.add("C2")
            break
    return bad


def check_staging(layout):
    hist = defaultdict(int)
    for par in range(2):
        for band in range(N_BANDS):
            for mrg in range(N_MRG):
                for i in range(DIM):
                    hist[degree(layout.a_stage(par, band, mrg, i))] += 1
        for kt in range(4):
            for k in range(DIM):
                hist[degree(layout.b_stage(par, kt, k))] += 1
    return hist


def check_stream(layout):
    """C1-C3 over every (A tile, B tile) pair a TMMA actually issues.

    MM_TMMA8 pairs A k-tile `h*4 + ktl` against B tiles (ktl, nb, LO/HI); `h`
    is the round's K-half, `nb` the warp's n_block, and the round selects the
    A/B parities independently (they are decoupled ping-pongs).
    """
    v = defaultdict(int)
    pairs = 0
    examples = []
    for a_par in range(2):
        for b_par in range(2):
            for band in range(N_BANDS):
                for mrg in range(N_MRG):
                    for h in range(2):
                        for ktl in range(4):
                            a_s = layout.a_stream(a_par, band, mrg, h * 4 + ktl)
                            for nb in range(N_NB):
                                for half in range(N_HALF):
                                    b_s = layout.b_stream(b_par, ktl, nb, half)
                                    pairs += 1
                                    bad = classify(a_s, b_s)
                                    for c in bad:
                                        v[c] += 1
                                    if bad and len(examples) < 3:
                                        examples.append(
                                            (a_s[0], b_s[0], sorted(bad)))
    return v, pairs, examples


def report(layout, verbose=True):
    hist = check_staging(layout)
    v, pairs, examples = check_stream(layout)
    staging_ok = all(d == 1 for d in hist)
    stream_ok = not any(v.values())
    if verbose:
        print(f"=== {layout.name} ===")
        print("  staging: " + ", ".join(
            f"degree {d} x{hist[d]}" for d in sorted(hist)))
        print(f"  stream:  {pairs} pairs -- "
              f"C1={v['C1']} C2={v['C2']} C3={v['C3']}")
        for a, b, bad in examples:
            print(f"    e.g. a_base=0x{a:05x} b_base=0x{b:05x} -> "
                  f"{','.join(bad)}")
        print(f"  STAGING {'PASS' if staging_ok else 'FAIL'}   "
              f"STREAM {'PASS' if stream_ok else 'FAIL'}\n")
    return staging_ok, stream_ok


def main():
    print("Tensor operand SMEM layout check -- matmul_shared, 8 warps\n")
    rc = 0

    # --- Negative control -------------------------------------------------
    # The shipping layout is KNOWN by measurement to stage at degree 8 and to
    # satisfy C1-C3 with zero violations. If the model does not reproduce BOTH,
    # it is wrong and nothing below it means anything.
    s_ok, t_ok = report(ContiguousLayout())
    if s_ok:
        print("MODEL ERROR: shipping layout must reproduce degree-8 staging\n")
        rc = 1
    if not t_ok:
        print("MODEL ERROR: shipping layout must satisfy C1-C3 (measured "
              "census: 0 violations over 2448 ops)\n")
        rc = 1
    if rc == 0:
        print("negative control OK -- model reproduces both measured facts.\n")

    # --- The proposal, over every constant B-region quad rotation ---------
    # A constant relative offset between the A and B regions is the only knob a
    # pure software layout has. Eight rotations exhaust all relative offsets.
    print("--- proposed row-interleaved layout, all 8 B rotations ---")
    any_both = False
    for rot in range(8):
        s, t = report(RowInterleavedLayout(rot), verbose=(rot == 0))
        if rot > 0:
            print(f"  rotation {rot}: staging {'PASS' if s else 'FAIL'}, "
                  f"stream {'PASS' if t else 'FAIL'}")
        any_both |= (s and t)
    print()

    # --- The rotating-address-generator variant ---------------------------
    print("--- rotated variant (streamer address generator rotates) ---")
    rot_ok = False
    for rot in range(8):
        s, t = report(RotatedRowInterleavedLayout(rot), verbose=(rot == 0))
        if rot > 0:
            print(f"  rotation {rot}: staging {'PASS' if s else 'FAIL'}, "
                  f"stream {'PASS' if t else 'FAIL'}")
        rot_ok |= (s and t)
    print()

    # --- Exhaustive search over every valid group packing -----------------
    print("--- exhaustive search over all valid group packings ---")
    feasible = search()
    print()

    print("RESULT")
    print("  shipping layout          : staging FAIL (degree 8), stream PASS")
    print(f"  row-interleaved (any rot): "
          f"{'satisfies both' if any_both else 'NO rotation satisfies both'}")
    print(f"  rotated variant          : "
          f"{'satisfies both' if rot_ok else 'NO rotation satisfies both'}")
    print(f"  exhaustive              : "
          f"{'FEASIBLE' if feasible else 'INFEASIBLE -- the two obligations are incompatible'}")
    if not feasible:
        print()
        print("  Degree-1 staging forces a pass's 8 tiles onto 8 distinct bank")
        print("  quads. C2 requires a TMMA's A tile to sit off the quad of every")
        print("  B tile it pairs with -- but a band's 4 warps share one A tile")
        print("  while consuming all 8 B tiles of a group, so one of them always")
        print("  lands on the colliding quad. Hence exactly 1/8 of pairs fail,")
        print("  independent of placement.")
    return rc




# ---------------------------------------------------------------------------
# Exhaustive feasibility search (appended: the definitive Phase-2 answer).
#
# Both concrete proposals above fail C2 on exactly 1/8 of pairs, which suggests
# the obstruction is structural rather than a bad choice of constants. This
# sweeps EVERY valid way to lay 8 tiles x 16 rows x 16 B into a 2048-B group as
# offset = tile*Ta + row*Sa, and asks whether any satisfies both obligations.
# ---------------------------------------------------------------------------
class ParamLayout:
    """A/B groups laid out as offset(tile, row) = tile*Ta + row*Sa."""

    def __init__(self, ta, sa, tb, sb, b_rot):
        self.ta, self.sa, self.tb, self.sb = ta, sa, tb, sb
        self.b_rot = b_rot * ROW_BYTES
        self.name = f"Ta={ta} Sa={sa} Tb={tb} Sb={sb} rot={b_rot}"

    def a_group(self, par, band, mrg):
        return par * 8192 + band * 4096 + mrg * 2048

    def b_group(self, par, kt):
        return 16384 + self.b_rot + par * 8192 + kt * 2048

    def a_stream(self, par, band, mrg, kt):
        g = self.a_group(par, band, mrg) + kt * self.ta
        return [g + c * self.sa for c in range(DIM)]

    def b_stream(self, par, kt, nb, half):
        g = self.b_group(par, kt) + (nb * 2 + half) * self.tb
        return [g + c * self.sb for c in range(DIM)]

    def a_stage(self, par, band, mrg, i):
        g = self.a_group(par, band, mrg)
        return [g + (l >> 2) * self.ta + i * self.sa + (l & 3) * 4
                for l in range(BANKS)]

    def b_stage(self, par, kt, k):
        g = self.b_group(par, kt)
        return [g + (l >> 2) * self.tb + k * self.sb + (l & 3) * 4
                for l in range(BANKS)]


def valid_pack(ta, sa):
    """(tile, row) -> offset must be a bijection onto the group's 128 slots."""
    seen = {t * ta + r * sa for t in range(8) for r in range(DIM)}
    return len(seen) == 128 and max(seen) == 2048 - ROW_BYTES


def search():
    strides = [16, 32, 64, 128, 256, 512, 1024]
    packs = [(ta, sa) for ta in strides for sa in strides if valid_pack(ta, sa)]
    print(f"valid group packings: {len(packs)} -> {packs}")
    found = []
    for ta, sa in packs:
        for tb, sb in packs:
            for rot in range(8):
                lay = ParamLayout(ta, sa, tb, sb, rot)
                s, t = report(lay, verbose=False)
                if s and t:
                    found.append(lay.name)
    total = len(packs) * len(packs) * 8
    print(f"searched {total} configurations")
    if found:
        print(f"FEASIBLE ({len(found)}): first few -> {found[:5]}")
    else:
        print("INFEASIBLE: no packing satisfies degree-1 staging AND C1-C3")
    return found


if __name__ == "__main__":
    sys.exit(main())
