#!/usr/bin/env python3
"""Tensor operand SMEM layout checker (project-plans/neatly-banking-tanager.md).

Validates the SHIPPING `matmul_shared` operand layout -- the Phase-C grouped
regions plus the spec sec 2.2 intra-tile XOR row swizzle -- against the two
obligations, and self-validates against the PRE-SWIZZLE layout as a negative
control so model drift cannot go unnoticed:

  STAGING   every cooperative `SHST` pass's 32 lane-words hit distinct banks
            (bank-conflict degree 1). A PERFORMANCE property -- the hardware
            CAN serialize a conflicting store on the write ports.
            Phase-C claim checked here: full-line A passes and B passes are
            degree 1; the ragged K%128==64 half-line tail is degree 2 (its
            64-B passes touch only 4 tiles at 2 rows, whose swizzled chunks
            share 4 quads -- the documented, accepted limitation).

  FILL      every TMMA operand fill is C1-aligned (bank-row alignment, the one
            surviving clause of the sec 4.6.1 operand contract) and each of its
            two aligned 128-B bank-row reads is conflict-free by construction.
            The swizzle must not break this: it permutes rows only WITHIN the
            tile's two 128-B halves, so the tile stays contiguous and the fill
            reads are unchanged. Also asserts the swizzle is a bijection.

HISTORY. The Phase-2 version of this tool proved the then-proposed
row-interleaved layout infeasible: under the pre-Phase-A direct streamer,
degree-1 staging (8 tiles on 8 distinct quads) and the C2 inter-stream clause
(A tile off every paired B tile's quad) were direct negations -- exactly 1/8 of
TMMA pairs collided for every packing (exhaustive search, 32 configurations).
Phase A's operand staging buffer dissolved C2 (A and B are fetched on separate
cycles), which is what made the Phase-C swizzle affordable: standalone it would
have cost 37.5% C2 violations. The Phase-2 finding is recorded in the plan; the
old C2/C3 stream model is intentionally gone from this tool because the
contract it modelled no longer exists (spec sec 4.6.1).

Bank arithmetic mirrors the simulator exactly: word = addr >> 2, bank =
word & (banks - 1), degree = max distinct words landing on any one bank
(broadcast-merged) -- the definition `bank_conflict_degree()` implements in
sim/src/timing/shared_memory_unit.cpp.

Run:  python3 tools/tensor_layout_check.py     (exit 0 iff all checks pass)
"""

import sys
from collections import defaultdict

BANKS = 32
DIM = 16              # tensor_array_dim: 16x16 INT8 tile
ROW_BYTES = DIM       # one tile row = 16 B
BANK_ROW = BANKS * 4  # 128 B: streamer fill read width / C1 alignment

# matmul_shared geometry at the primary shape (num_warps=8 => n_blocks=4,
# m_bands=2), per the header of kernel_cc/examples/matmul_shared_kernel.c.
N_BANDS = 2           # m_bands
N_MRG = 2             # M-row-groups per band
N_NB = 4              # n_blocks (B strips)
N_HALF = 2            # LO / HI


def degree(addrs):
    """Max distinct words per bank over `addrs`, broadcast-merged."""
    per_bank = defaultdict(set)
    for a in addrs:
        word = a >> 2
        per_bank[word & (BANKS - 1)].add(word)
    return max((len(w) for w in per_bank.values()), default=1)


def swz(row, base):
    """Spec sec 2.2 intra-tile XOR row swizzle: logical row -> stored chunk."""
    return (row & 8) | ((row & 7) ^ ((base >> 8) & 7))


# ---------------------------------------------------------------------------
# Layouts. Each describes tile bases and the address sets of one cooperative
# staging pass; `swizzled` selects whether tile rows are stored permuted.
# ---------------------------------------------------------------------------
class Layout:
    swizzled = False

    def elem(self, tile_base, row, byte):
        r = swz(row, tile_base) if self.swizzled else row
        return tile_base + r * ROW_BYTES + byte

    # -- staging passes (each returns 32 lane addresses) --------------------
    def a_stage_full(self, par, band, mrg, i):
        """Full-line A pass: M-row i's 128 K-bytes. Lane l holds K-columns
        4l..4l+3 => k-tile l>>2, byte (l&3)*4 of tile row i. Identical address
        pattern at every num_warps (only the pass->warp partition differs)."""
        return [self.elem(self.a_base(par, band, mrg, l >> 2), i, (l & 3) * 4)
                for l in range(BANKS)]

    def a_stage_half(self, par, band, mrg, rp):
        """Ragged-tail half-line pass (K%128==64): row-pair 2rp/2rp+1 of
        k-tiles 0..3 only. Lane l -> row 2rp + (l>>4), k-tile (l&15)>>2,
        byte (l&3)*4."""
        return [self.elem(self.a_base(par, band, mrg, (l & 15) >> 2),
                          2 * rp + (l >> 4), (l & 3) * 4)
                for l in range(BANKS)]

    def b_stage(self, par, kt, k):
        """B pass (n_blocks==4, num_warps 4/8): k-row k's 128 N-bytes across
        all 4 strips. Lane l covers N-columns 4l..4l+3 => strip l>>3, half
        (l&7)>>2, byte (l&3)*4."""
        return [self.elem(self.b_base(par, kt, l >> 3, (l & 7) >> 2), k,
                          (l & 3) * 4)
                for l in range(BANKS)]

    def b_stage_narrow(self, par, kt, nb, u):
        """B pass at n_blocks<4 (num_warps 1/2/3): unit u covers strip nb's
        k-rows 4u..4u+3, both halves. Lane l -> row 4u + (l>>3), half
        (l&7)>>2, byte (l&3)*4."""
        return [self.elem(self.b_base(par, kt, nb, (l & 7) >> 2),
                          4 * u + (l >> 3), (l & 3) * 4)
                for l in range(BANKS)]

    # -- streamer fill (2 aligned bank-row reads per tile) -------------------
    def fill_reads(self, tile_base):
        return [[tile_base + half * BANK_ROW + w * 4 for w in range(BANKS)]
                for half in range(2)]

    def all_tile_bases(self):
        out = []
        for par in range(2):
            for band in range(N_BANDS):
                for mrg in range(N_MRG):
                    for kt in range(8):
                        out.append(self.a_base(par, band, mrg, kt))
            for kt in range(4):
                for nb in range(N_NB):
                    for half in range(N_HALF):
                        out.append(self.b_base(par, kt, nb, half))
        return out


class PreSwizzleLayout(Layout):
    """The pre-Phase-C layout (NEGATIVE CONTROL). Plain row-major tiles;
    A: parity 8192 | band 4096 | K-half 2048 | mrg 1024 | kt4 256
    B: parity 8192 | strip 2048 | kt 512 | half 256
    Every tile is 256-B aligned, so all tiles share one bank quad per row:
    measured (Phase 0) and modelled staging degree is 8."""

    name = "pre-swizzle contiguous (negative control)"
    swizzled = False

    def a_base(self, par, band, mrg, kt):
        return (par * 8192 + band * 4096 + (kt >> 2) * 2048 + mrg * 1024
                + (kt & 3) * 256)

    def b_base(self, par, kt, nb, half):
        return 16384 + par * 8192 + nb * 2048 + kt * 512 + half * 256


class ShippingLayout(Layout):
    """The SHIPPING Phase-C layout: grouped regions + XOR row swizzle.
    A: parity 8192 | band 4096 | mrg 2048 | kt 256   (kt = h*4 + kt4, 0..7)
    B: parity 8192 | kt-group 2048 | (nb*2+half) 256
    The 8 tiles of one full-line pass form one contiguous 2048-B group, so
    T = (base>>8)&7 enumerates them 0..7 and the swizzle spreads one row's 8
    chunks across all 8 bank quads."""

    name = "shipping: grouped + XOR row swizzle"
    swizzled = True

    def a_base(self, par, band, mrg, kt):
        return par * 8192 + band * 4096 + mrg * 2048 + kt * 256

    def b_base(self, par, kt, nb, half):
        return 16384 + par * 8192 + kt * 2048 + (nb * 2 + half) * 256


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def staging_histograms(layout):
    """Degree histograms per pass family."""
    full, tail, b_hot, b_narrow = (defaultdict(int) for _ in range(4))
    for par in range(2):
        for band in range(N_BANDS):
            for mrg in range(N_MRG):
                for i in range(DIM):
                    full[degree(layout.a_stage_full(par, band, mrg, i))] += 1
                for rp in range(8):
                    tail[degree(layout.a_stage_half(par, band, mrg, rp))] += 1
        for kt in range(4):
            for k in range(DIM):
                b_hot[degree(layout.b_stage(par, kt, k))] += 1
            for nb in range(N_NB):
                for u in range(4):
                    b_narrow[degree(
                        layout.b_stage_narrow(par, kt, nb, u))] += 1
    return full, tail, b_hot, b_narrow


def check_fill(layout):
    """C1 alignment of every tile base + conflict-free aligned fill reads +
    swizzle bijectivity/contiguity per tile."""
    problems = []
    for base in layout.all_tile_bases():
        if base % BANK_ROW:
            problems.append(f"tile 0x{base:05x} violates C1 alignment")
        for read in layout.fill_reads(base):
            if degree(read) != 1:
                problems.append(f"fill read at 0x{base:05x} conflicts")
        # The stored chunk map must be a bijection onto the tile's own span.
        chunks = {layout.elem(base, r, 0) for r in range(DIM)}
        if chunks != {base + c * ROW_BYTES for c in range(DIM)}:
            problems.append(f"tile 0x{base:05x}: row map is not a bijection "
                            "onto the tile's 256-B span")
    return problems


def show(tag, hist):
    print(f"  {tag}: " + ", ".join(
        f"degree {d} x{hist[d]}" for d in sorted(hist)))


def main():
    print("Tensor operand SMEM layout check -- matmul_shared, 8 warps\n")
    rc = 0

    # --- Negative control: the pre-swizzle layout ------------------------
    # Known by Phase-0 measurement: full-line staging at degree 8, fills
    # clean. If the model does not reproduce BOTH, it is wrong and nothing
    # below it means anything.
    pre = PreSwizzleLayout()
    print(f"=== {pre.name} ===")
    full, tail, b_hot, b_narrow = staging_histograms(pre)
    show("A full-line", full)
    show("A tail     ", tail)
    show("B hot      ", b_hot)
    show("B narrow   ", b_narrow)
    if set(full) != {8} or set(b_hot) != {8}:
        print("MODEL ERROR: pre-swizzle layout must reproduce the measured "
              "degree-8 full-line staging")
        rc = 1
    if set(tail) != {4}:
        print("MODEL ERROR: pre-swizzle tail must be degree 4")
        rc = 1
    fill_problems = check_fill(pre)
    if fill_problems:
        print("MODEL ERROR: pre-swizzle fills must be clean:", fill_problems[:3])
        rc = 1
    print("  negative control", "OK" if rc == 0 else "FAILED")
    print()

    # --- The shipping layout ----------------------------------------------
    ship = ShippingLayout()
    print(f"=== {ship.name} ===")
    full, tail, b_hot, b_narrow = staging_histograms(ship)
    show("A full-line", full)
    show("A tail     ", tail)
    show("B hot      ", b_hot)
    show("B narrow   ", b_narrow)
    ok = True
    if set(full) != {1}:
        print("FAIL: full-line A staging must be degree 1")
        ok = False
    if set(b_hot) != {1}:
        print("FAIL: B staging (n_blocks==4) must be degree 1")
        ok = False
    if set(tail) != {2}:
        print("FAIL: ragged-tail staging expected exactly degree 2 "
              "(the documented limitation)")
        ok = False
    if not all(d <= 2 for d in b_narrow):
        print("FAIL: narrow-B staging must not exceed degree 2")
        ok = False
    fill_problems = check_fill(ship)
    for p in fill_problems[:5]:
        print("FAIL:", p)
    if fill_problems:
        ok = False
    if not ok:
        rc = 1
    print("  shipping layout", "PASS" if ok else "FAIL")
    print()

    print("RESULT")
    print("  pre-swizzle (control): A/B full-line degree 8, tail degree 4")
    print("  shipping (Phase C)   : A/B full-line degree 1, tail degree 2,")
    print("                         all tiles C1-aligned, fills conflict-free,")
    print("                         swizzle bijective per tile")
    print(f"  overall: {'PASS' if rc == 0 else 'FAIL'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
