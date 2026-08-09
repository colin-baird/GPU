// Behavioral TB for the prim_ram_mlab asynchronous-read LUTRAM wrapper: the
// model (artifact 1) checked against its documented Cyclone V MLAB semantics
// (artifact 4) — power-up contents read through an unregistered output
// (CV-52002 Table 2-4, MLAB / output registers Bypassed: "Read memory
// contents", over cells the tool zero-fills), the synchronous rising-edge
// write, and above all the ASYNCHRONOUS read: rdata is a combinational
// function of raddr and the array, with no register, no read enable
// (UG-01068 Table 8 marks read-enable unsupported on MLAB) and therefore no
// hold behavior of any kind.
//
// Built two ways (rtl/CMakeLists.txt): --x-assign 0 and --x-assign unique.
// That pair is contract rule 5's double-run — the wrapper's power-up `initial`
// block is what makes the two agree, and the power-up test below is what
// proves it. There is no OUTPUT_REG axis: this wrapper has no output register,
// which is its reason for existing.
//
// NOT tested, deliberately: the value read when raddr == waddr while wen is
// high. Artifact 4 states that case as an INPUT contract — a consumer must
// never present it — and the device leaves it undefined with a metastability
// hazard attached: for an unregistered MLAB output, CV-52002 Table 2-3 offers
// only "don't care" and "constrained don't care" ("old data" and "new data"
// are each "available only if the output is registered"), and its "don't care"
// entry names the tool option whose text is "Metastability issues are
// prevented by never writing and reading at the same address at the same
// time". The model's incidental answer there is old data, a consequence of the
// nonblocking write and nothing more. Asserting it would turn a documented
// non-promise into a test the RTL must keep — exactly the artifact-1 vs
// artifact-4 divergence rule 2 calls the highest-severity bug class. What IS
// tested is everything the contract does promise, including that a write is
// visible to a read of that address from the cycle AFTER its edge onward, and
// that a write never disturbs any other address.
#include "catch.hpp"

#include "Vprim_ram_mlab.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kWidth = 32;
constexpr int kDepth = 8;

void tick(Vprim_ram_mlab& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Park the write port. The read port has no idle state — raddr always selects
// something and rdata always presents it.
void no_write(Vprim_ram_mlab& dut) {
    dut.wen = 0;
}

// The asynchronous read, in its entirety: present the address, settle, look.
// No edge, no enable, no latency.
uint32_t read_at(Vprim_ram_mlab& dut, int addr) {
    dut.raddr = static_cast<uint8_t>(addr);
    dut.eval();
    return dut.rdata;
}

// One write. Leaves the write port parked.
void write_at(Vprim_ram_mlab& dut, int addr, uint32_t data) {
    no_write(dut);
    dut.wen = 1;
    dut.waddr = static_cast<uint8_t>(addr);
    dut.wdata = data;
    tick(dut);
    no_write(dut);
}

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x5EEDA1AB};
}

// Cheap deterministic PRNG so the TB has no <random> version dependence.
uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

}  // namespace

TEST_CASE("PrimRamMlab: powers up presenting all-zero contents",
          "[rtl][prim]") {
    Vprim_ram_mlab dut;
    no_write(dut);
    dut.clk = 0;
    dut.raddr = 0;
    dut.eval();
    // An unregistered output has no register to clear, so the power-up value
    // of rdata is the array's contents (CV-52002 Table 2-4, MLAB / Bypassed:
    // "Read memory contents") — zero, because that is what the tool writes
    // into the cells by default and what artifact 4 pins. Under --x-assign
    // unique this is the whole point: an uninitialized model would return
    // garbage here and the two X-mode builds would disagree.
    REQUIRE(dut.rdata == 0u);

    // ...at every address, and without a single clock edge having occurred:
    // reading is not an operation the array performs, it is a value it
    // presents.
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == 0u);
    }
}

TEST_CASE("PrimRamMlab: the read follows raddr within the cycle",
          "[rtl][prim]") {
    Vprim_ram_mlab dut;
    no_write(dut);
    // Seed every location with a distinguishable value.
    std::vector<uint32_t> model(kDepth);
    uint32_t rng = seed();
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }

    // THE contract point: with the clock parked low and no edge anywhere in
    // sight, changing raddr changes rdata. A registered read port — the
    // prim_ram_sdp behavior — would hold the previous location's data here and
    // would still pass a test that only ever sampled after edges.
    dut.clk = 0;
    for (int i = 0; i < kDepth * 4; i++) {
        const int addr = (i * 3 + 1) % kDepth;
        dut.raddr = static_cast<uint8_t>(addr);
        dut.eval();
        INFO("address " << addr);
        REQUIRE(dut.rdata == model[addr]);
    }

    // The same with the clock parked HIGH: the read path is combinational, so
    // the clock level is not one of its inputs.
    dut.clk = 1;
    for (int addr = kDepth - 1; addr >= 0; addr--) {
        dut.raddr = static_cast<uint8_t>(addr);
        dut.eval();
        INFO("address " << addr);
        REQUIRE(dut.rdata == model[addr]);
    }
}

TEST_CASE("PrimRamMlab: a write is visible to a read the cycle after its edge",
          "[rtl][prim]") {
    Vprim_ram_mlab dut;
    no_write(dut);
    constexpr uint32_t kBefore = 0x0BADF00Du;
    constexpr uint32_t kAfter = 0xC0FFEE01u;

    for (int addr = 0; addr < kDepth; addr++) {
        write_at(dut, addr, kBefore);
        // Hold the read address on the location being written, one address
        // away from the write, so this is a legal (non-colliding) cycle.
        const int other = (addr + 1) % kDepth;
        dut.raddr = static_cast<uint8_t>(other);
        dut.eval();

        dut.wen = 1;
        dut.waddr = static_cast<uint8_t>(addr);
        dut.wdata = kAfter;
        tick(dut);
        no_write(dut);

        // The very next observation — no further edge — sees the new value.
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == kAfter);
    }

    // And a write that does not happen changes nothing: wen low is not a
    // write, whatever waddr and wdata say.
    uint32_t rng = seed() ^ 0x2468ACE0u;
    for (int i = 0; i < 64; i++) {
        dut.wen = 0;
        dut.waddr = static_cast<uint8_t>(next_rand(rng) % kDepth);
        dut.wdata = next_rand(rng);
        tick(dut);
    }
    no_write(dut);
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == kAfter);
    }
}

TEST_CASE("PrimRamMlab: addresses are independent", "[rtl][prim]") {
    Vprim_ram_mlab dut;
    no_write(dut);
    uint32_t rng = seed() ^ 0x9E3779B9u;
    std::vector<uint32_t> model(kDepth, 0u);

    // Hammer one location while its neighbours hold: a write selects an
    // address and nothing else, so a wrapper whose write leaked across the
    // decode is caught here rather than showing up as merely stale data.
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }
    const int hot = 3;
    for (int i = 0; i < 64; i++) {
        model[hot] = next_rand(rng);
        write_at(dut, hot, model[hot]);
        for (int addr = 0; addr < kDepth; addr++) {
            INFO("iteration " << i << " address " << addr);
            REQUIRE(read_at(dut, addr) == model[addr]);
        }
    }

    // A long random stream, read back out of order (stride coprime with the
    // depth) so a model that merely echoed the last write would fail.
    for (int i = 0; i < 2000; i++) {
        const int addr = static_cast<int>(next_rand(rng) % kDepth);
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }
    for (int i = 0; i < kDepth; i++) {
        const int addr = (i * 3 + 5) % kDepth;
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}

TEST_CASE("PrimRamMlab: one write and one non-colliding read every cycle",
          "[rtl][prim]") {
    Vprim_ram_mlab dut;
    no_write(dut);
    uint32_t rng = seed() ^ 0x13579BDFu;
    std::vector<uint32_t> model(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }

    // The simple-dual-port obligation, driven the way a consumer drives it:
    // the read address trails the write address so raddr != waddr in every
    // cycle (the input contract), and the read is sampled BEFORE the edge —
    // that is when an asynchronous read is consumed.
    for (int i = 0; i < kDepth * 8; i++) {
        const int waddr = i % kDepth;
        const int raddr = (waddr + 1) % kDepth;
        const uint32_t data = next_rand(rng);

        dut.wen = 1;
        dut.waddr = static_cast<uint8_t>(waddr);
        dut.wdata = data;
        dut.raddr = static_cast<uint8_t>(raddr);
        dut.clk = 0;
        dut.eval();
        INFO("cycle " << i << " read " << raddr << " write " << waddr);
        REQUIRE(dut.rdata == model[raddr]);  // served combinationally

        dut.clk = 1;
        dut.eval();
        model[waddr] = data;
        no_write(dut);
    }

    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}

TEST_CASE("PrimRamMlab: the read port has no state of its own",
          "[rtl][prim]") {
    Vprim_ram_mlab dut;
    no_write(dut);
    write_at(dut, 2, 0x11111111u);
    write_at(dut, 5, 0x22222222u);

    // There is no read enable to deassert and no register to hold, so nothing
    // a consumer does can make rdata stale: it is whatever the array holds at
    // the address currently presented. Park raddr and run edges — the value
    // must track every write to THAT address and ignore writes to others,
    // with no cycle of lag.
    dut.raddr = 2;
    dut.eval();
    REQUIRE(dut.rdata == 0x11111111u);

    uint32_t rng = seed() ^ 0x0BADC0DEu;
    uint32_t expect = 0x11111111u;
    for (int i = 0; i < 40; i++) {
        const bool hit_two = (i % 3) == 0;
        const uint32_t data = next_rand(rng);
        dut.wen = 1;
        dut.waddr = static_cast<uint8_t>(hit_two ? 2 : (3 + (i % 2)));
        dut.wdata = data;
        // raddr stays on 2, and the write targets 2 only on hit_two cycles —
        // never a collision, because raddr is moved off 2 for those.
        if (hit_two) {
            dut.raddr = 5;
        }
        tick(dut);
        no_write(dut);
        if (hit_two) {
            expect = data;
            dut.raddr = 2;
        }
        dut.eval();
        INFO("cycle " << i);
        REQUIRE(dut.rdata == expect);
    }
    REQUIRE(read_at(dut, 5) == 0x22222222u);
}
