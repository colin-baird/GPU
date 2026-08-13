// tb_prio_lowest_oh — the mechanical smoke gate for rtl/common/prio_lowest_oh.sv,
// the lowest-set-bit one-hot encoder the LSU's elections and picks are built
// from (rtl/CLAUDE.md's per-new-module rule).
//
// The reference is the module's stated contract, written as arithmetic rather
// than as a second netlist:
//
//     out_oh == in_vec & (~in_vec + 1)      // the lowest set bit, isolated
//     out_oh == 0                           // when in_vec == 0
//
// which is the same function the prefix-zero form computes and shares no
// structure with it — an encoder that got its prefix direction, its inclusive/
// exclusive boundary or its zero case wrong fails against this and could not
// fail against a copy of itself.
//
// Two widths in one binary, because the two are different elaborations and a
// claim about one says nothing about the other: WIDTH 8 is checked
// EXHAUSTIVELY (all 256 inputs, so no pattern class can hide), and WIDTH 32 —
// the widest instantiated anywhere in the tree, the coalescer's seed encodes —
// is checked on every single-bit and every adjacent-pair vector plus a
// randomized sweep, since exhaustive is 2^32.
//
// The module holds no state and has no clock, so `eval()` per vector is the
// whole harness. Both X modes are registered for rule 5 uniformity; with no
// state element in the module they cannot disagree, and the run is what says
// so rather than an argument that they cannot.
#include "catch.hpp"

#include "Vprio_lowest_oh_w32.h"
#include "Vprio_lowest_oh_w8.h"
#include "verilated.h"

#include <cstdint>
#include <random>

namespace {

// The contract, as arithmetic. Two's-complement negation isolates the lowest
// set bit and yields zero for a zero input, which is the module's zero-in/
// zero-out clause too.
uint32_t lowest_set_oh(uint32_t v) {
    return v & (~v + 1u);
}

}  // namespace

TEST_CASE("prio_lowest_oh: width 8 is exhaustively the lowest set bit",
          "[rtl][prio_lowest_oh]") {
    Vprio_lowest_oh_w8 dut;
    for (uint32_t v = 0; v < 256u; ++v) {
        dut.in_vec = static_cast<uint8_t>(v);
        dut.eval();
        const uint32_t want = lowest_set_oh(v);
        const uint32_t got = dut.out_oh;
        if (got != want) {
            FAIL("in_vec=0x" << std::hex << v << " out_oh=0x" << got
                             << " expected 0x" << want);
        }
    }
    SUCCEED("all 256 width-8 inputs encode to their lowest set bit");
}

TEST_CASE("prio_lowest_oh: an all-zero vector encodes to all zero",
          "[rtl][prio_lowest_oh]") {
    // The clause every caller's "is there anything at all" reduction rests on:
    // a zero input must not name bit 0 (or any bit).
    Vprio_lowest_oh_w8 narrow;
    narrow.in_vec = 0;
    narrow.eval();
    CHECK(narrow.out_oh == 0u);

    Vprio_lowest_oh_w32 wide;
    wide.in_vec = 0;
    wide.eval();
    CHECK(wide.out_oh == 0u);
}

TEST_CASE("prio_lowest_oh: width 32 takes the LOWER of two set bits",
          "[rtl][prio_lowest_oh]") {
    // Every single-bit vector, and every adjacent pair: the pair cases are the
    // ones that separate "lowest" from "highest" and from "any", at every
    // position including the two ends.
    Vprio_lowest_oh_w32 dut;
    for (int i = 0; i < 32; ++i) {
        const uint32_t single = 1u << i;
        dut.in_vec = single;
        dut.eval();
        CHECK(dut.out_oh == single);

        if (i < 31) {
            const uint32_t pair = single | (1u << (i + 1));
            dut.in_vec = pair;
            dut.eval();
            CHECK(dut.out_oh == single);
        }
    }

    // The widest span: bit 0 against bit 31.
    dut.in_vec = 0x80000001u;
    dut.eval();
    CHECK(dut.out_oh == 1u);

    // A full vector: the lowest bit wins over 31 others.
    dut.in_vec = 0xFFFFFFFFu;
    dut.eval();
    CHECK(dut.out_oh == 1u);
}

TEST_CASE("prio_lowest_oh: width 32 randomized sweep", "[rtl][prio_lowest_oh]") {
    Vprio_lowest_oh_w32 dut;
    std::mt19937 rng(0xC0A1E5CEu);
    std::uniform_int_distribution<uint32_t> bits(0, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> sparsity(0, 3);

    for (int n = 0; n < 20000; ++n) {
        // Mix dense vectors with sparse ones — a dense vector exercises the
        // prefix chain's early termination, a sparse one its long runs of
        // zeros, and only the sparse tail reaches the high positions at all.
        uint32_t v = bits(rng);
        for (int k = sparsity(rng); k > 0; --k) {
            v &= bits(rng);
        }
        dut.in_vec = v;
        dut.eval();
        const uint32_t want = lowest_set_oh(v);
        const uint32_t got = dut.out_oh;
        if (got != want) {
            FAIL("in_vec=0x" << std::hex << v << " out_oh=0x" << got
                             << " expected 0x" << want);
        }
    }
    SUCCEED("20,000 randomized width-32 vectors encode to their lowest set bit");
}
