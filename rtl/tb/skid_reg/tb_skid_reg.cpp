// tb_skid_reg — smoke coverage for rtl/common/skid_reg.sv at WIDTH = 16, against the
// module header's contract: a producer that drives in_valid only while in_stop_q is low
// loses nothing, every accepted output comes out in input order, and out_* hold while
// stalled. The reference is a queue of the words taken, not a second netlist.
#include "catch.hpp"
#include "Vskid_reg.h"
#include "verilated.h"

#include <cstdint>
#include <deque>
#include <random>

namespace {

struct Bench {
    Vskid_reg dut;
    Bench() {
        dut.clk = 0;
        dut.rst_n = 0;
        dut.in_valid = 0;
        dut.in_data = 0;
        dut.out_stall = 0;
        tick();
        tick();
        dut.rst_n = 1;
    }
    void tick() {
        dut.eval();
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        dut.eval();
    }
};

// Runs `cycles` cycles with the producer offering a word with probability
// offer_pct and the consumer stalling with probability stall_pct.
void run_random(unsigned seed, int offer_pct, int stall_pct, int cycles) {
    Bench b;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pct(0, 99);
    std::deque<uint16_t> expect;
    uint16_t next_word = 1;
    bool held_valid = false;
    uint16_t held_word = 0;
    int accepted = 0;

    for (int c = 0; c < cycles; c++) {
        b.dut.in_valid = (!b.dut.in_stop_q && pct(rng) < offer_pct) ? 1 : 0;
        b.dut.in_data = next_word;
        b.dut.out_stall = (pct(rng) < stall_pct) ? 1 : 0;
        b.dut.eval();

        // A stalled output holds its word; only acceptance or emptiness moves it.
        if (held_valid) {
            REQUIRE(b.dut.out_valid_q);
            REQUIRE(b.dut.out_data_q == held_word);
        }
        // Occupancy never exceeds what the two ranks hold.
        REQUIRE(expect.size() <= 2u);
        REQUIRE(static_cast<size_t>(b.dut.out_valid_q) + static_cast<size_t>(b.dut.in_stop_q)
                == expect.size());

        if (b.dut.out_valid_q && !b.dut.out_stall) {
            REQUIRE(!expect.empty());
            REQUIRE(b.dut.out_data_q == expect.front());
            expect.pop_front();
            accepted++;
            held_valid = false;
        } else {
            held_valid = b.dut.out_valid_q;
            held_word = b.dut.out_data_q;
        }
        if (b.dut.in_valid) {
            expect.push_back(next_word);
            next_word++;
        }
        b.tick();
    }
    // Drain: everything taken comes out, in order.
    b.dut.in_valid = 0;
    b.dut.out_stall = 0;
    for (int c = 0; c < 4; c++) {
        b.dut.eval();
        if (b.dut.out_valid_q) {
            REQUIRE(!expect.empty());
            REQUIRE(b.dut.out_data_q == expect.front());
            expect.pop_front();
            accepted++;
        }
        b.tick();
    }
    CHECK(expect.empty());
    CHECK(accepted == next_word - 1);
}

}  // namespace

TEST_CASE("SkidReg: in-order, lossless and stable under random stall", "[rtl][common]") {
    run_random(1u, 90, 50, 4000);
    run_random(2u, 100, 80, 4000);
    run_random(3u, 30, 10, 4000);
}

TEST_CASE("SkidReg: an input taken on a stalled cycle parks and raises the stop", "[rtl][common]") {
    Bench b;
    // Fill the output rank.
    b.dut.in_valid = 1;
    b.dut.in_data = 0x1111;
    b.dut.out_stall = 1;
    b.tick();
    REQUIRE(b.dut.out_valid_q);
    REQUIRE(!b.dut.in_stop_q);
    // A second word under the stall parks in the skid.
    b.dut.in_data = 0x2222;
    b.tick();
    b.dut.in_valid = 0;
    b.dut.eval();
    REQUIRE(b.dut.in_stop_q);
    REQUIRE(b.dut.out_data_q == 0x1111);
    // Release: the output word leaves, the skid word advances, the stop drops.
    b.dut.out_stall = 0;
    b.tick();
    REQUIRE(b.dut.out_valid_q);
    REQUIRE(b.dut.out_data_q == 0x2222);
    REQUIRE(!b.dut.in_stop_q);
    b.tick();
    REQUIRE(!b.dut.out_valid_q);
}
