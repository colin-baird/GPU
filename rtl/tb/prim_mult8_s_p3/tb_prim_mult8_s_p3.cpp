// Behavioral check of the prim_mult8_s_p3 wrapper against its documented semantics
// (artifact 1 vs artifact 4): p(t) = a(t-3) * w(t-3) over en-high cycles, where w takes b
// only on cycles with b_en high. All 65536 signed products through the 3-stage pipe, en
// freezing every stage together, and b_en holding the weight register alone.
#include "catch.hpp"

#include "Vprim_mult8_s_p3.h"
#include "verilated.h"

#include <cstdint>
#include <deque>
#include <random>

namespace {

void tick(Vprim_mult8_s_p3& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

int16_t product(int a, int b) {
    return static_cast<int16_t>(static_cast<int8_t>(a) * static_cast<int8_t>(b));
}

}  // namespace

TEST_CASE("PrimMult8sP3: exhaustive pipelined product sweep", "[rtl][prim]") {
    Vprim_mult8_s_p3 dut;
    dut.en = 1;
    dut.b_en = 1;
    // A pair applied in iteration k reaches p after three posedges, so after iteration k's
    // tick p shows iteration k-2's product.
    std::deque<int16_t> expect;
    int mismatches = 0;
    int16_t first_expect = 0;
    for (int a = -128; a <= 127; a++) {
        for (int b = -128; b <= 127; b++) {
            dut.a = static_cast<uint8_t>(a);
            dut.b = static_cast<uint8_t>(b);
            tick(dut);
            expect.push_back(product(a, b));
            if (expect.size() == 3) {
                const int16_t got = static_cast<int16_t>(dut.p);
                if (got != expect.front() && mismatches++ == 0) {
                    first_expect = expect.front();
                }
                expect.pop_front();
            }
        }
    }
    INFO("first mismatch at expected product " << first_expect);
    REQUIRE(mismatches == 0);
}

TEST_CASE("PrimMult8sP3: en freezes all three stages together", "[rtl][prim]") {
    Vprim_mult8_s_p3 dut;
    dut.en = 1;
    dut.b_en = 1;
    const int pairs[3][2] = {{7, -3}, {5, 11}, {-128, -128}};
    for (const auto& pr : pairs) {
        dut.a = static_cast<uint8_t>(pr[0]);
        dut.b = static_cast<uint8_t>(pr[1]);
        tick(dut);
    }
    REQUIRE(static_cast<int16_t>(dut.p) == product(7, -3));

    // Frozen: p and both inner stages hold while the inputs change.
    dut.en = 0;
    dut.a = static_cast<uint8_t>(99);
    dut.b = static_cast<uint8_t>(99);
    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(static_cast<int16_t>(dut.p) == product(7, -3));
    }

    // Resumed: the held stages drain in order, then the pair captured on the resume edge.
    dut.en = 1;
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == product(5, 11));
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == product(-128, -128));
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == product(99, 99));
}

// Artifact 4's latency: a pair presented before en edge 1 (which captures it) is on p
// after edge 3 and after no other edge. Zeros on either side make an early or late product visible as a nonzero
// value on the wrong edge rather than as a mismatch absorbed into a continuous stream.
TEST_CASE("PrimMult8sP3: a product reaches p on exactly the third edge", "[rtl][prim]") {
    const int pairs[][2] = {{-128, -128}, {127, -128}, {-1, 1}, {93, -77}};
    for (const auto& pr : pairs) {
        INFO("a=" << pr[0] << " b=" << pr[1]);
        Vprim_mult8_s_p3 dut;
        dut.en = 1;
        dut.b_en = 1;
        dut.a = 0;
        dut.b = 0;
        for (int i = 0; i < 4; i++) {
            tick(dut);
        }
        REQUIRE(static_cast<int16_t>(dut.p) == 0);
        dut.a = static_cast<uint8_t>(pr[0]);
        dut.b = static_cast<uint8_t>(pr[1]);
        tick(dut);  // edge 1: the operand registers capture the pair
        REQUIRE(static_cast<int16_t>(dut.p) == 0);
        dut.a = 0;
        dut.b_en = 0;  // the weight register keeps b; a = 0 zeroes later products
        for (int edge = 2; edge <= 6; edge++) {
            tick(dut);
            INFO("edge " << edge);
            REQUIRE(static_cast<int16_t>(dut.p) == (edge == 3 ? product(pr[0], pr[1]) : 0));
        }
    }
}

// The b register's enable is en && b_en: a frozen edge with b_en high captures nothing,
// so the weight a later en edge multiplies by is the one captured before the freeze.
TEST_CASE("PrimMult8sP3: a frozen edge with b_en high leaves b uncaptured", "[rtl][prim]") {
    Vprim_mult8_s_p3 dut;
    dut.en = 1;
    dut.b_en = 1;
    dut.a = 1;
    dut.b = static_cast<uint8_t>(-7);
    tick(dut);  // w = -7
    dut.en = 0;
    dut.b_en = 1;
    dut.b = static_cast<uint8_t>(55);
    for (int i = 0; i < 3; i++) {
        tick(dut);
    }
    dut.en = 1;
    dut.b_en = 0;
    dut.a = static_cast<uint8_t>(3);
    dut.b = static_cast<uint8_t>(100);
    tick(dut);  // captures a = 3 against the held w
    dut.a = 0;
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == product(1, -7));
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == product(3, -7));
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == 0);
}

TEST_CASE("PrimMult8sP3: b is captured only on en && b_en", "[rtl][prim]") {
    Vprim_mult8_s_p3 dut;
    std::mt19937 rng(0x5EED);
    // Reference model of artifact 4: w holds the last b captured under en && b_en.
    int w = 0;
    bool w_known = false;
    std::deque<int16_t> expect;  // products in flight, one per en edge
    std::deque<bool> known;
    for (int cycle = 0; cycle < 20000; cycle++) {
        const bool en = (rng() % 4) != 0;
        const bool b_en = (rng() % 8) == 0;
        const int a = static_cast<int8_t>(rng());
        const int b = static_cast<int8_t>(rng());
        dut.en = en ? 1 : 0;
        dut.b_en = b_en ? 1 : 0;
        dut.a = static_cast<uint8_t>(a);
        dut.b = static_cast<uint8_t>(b);
        tick(dut);
        if (!en) {
            continue;
        }
        // The edge captures a and (under b_en) b; the product of this capture reaches p two
        // en edges later.
        if (b_en) {
            w = b;
            w_known = true;
        }
        expect.push_back(product(a, w));
        known.push_back(w_known);
        if (expect.size() == 3) {
            if (known.front()) {
                INFO("cycle " << cycle);
                REQUIRE(static_cast<int16_t>(dut.p) == expect.front());
            }
            expect.pop_front();
            known.pop_front();
        }
    }
}
