// Behavioral TB for the prim_ram_sdp simple-dual-port RAM wrapper: the
// model (artifact 1) checked against its documented Cyclone V M10K
// semantics (artifact 4) — power-up all-zeros, one-write/one-read per cycle
// to different addresses, the OUTPUT_REG read-latency table, and the
// "rdata_q only ever moves on an accepted read" hold rule.
//
// Built four ways (rtl/CMakeLists.txt): OUTPUT_REG 0 and 1 crossed with
// --x-assign 0 and --x-assign unique. The X-mode pair is contract rule 5's
// double-run — the wrapper's power-up `initial` block is what makes the two
// agree, and the power-up test below is what proves it.
//
// NOT tested, deliberately: the value read when ren and wen hit the SAME
// address in the same cycle. Cyclone V mixed-port read-during-write is
// "don't care" by default (CV-52002 Table 2-3 / UG-01068 §3.12: the RAM
// outputs "don't care" or "unknown", and Quartus does not even analyze the
// timing path), so that value is UNDEFINED by the wrapper's contract.
// Asserting the model's incidental old-data answer would turn a documented
// non-promise into a test the RTL must keep — exactly the artifact-1
// vs artifact-4 divergence rule 2 calls the highest-severity bug class.
// What IS tested is the part the contract does promise: the write lands.
#include "catch.hpp"

#include "Vprim_ram_sdp.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

#ifndef TB_OUTPUT_REG
#define TB_OUTPUT_REG 1
#endif

namespace {

constexpr int kOutputReg = TB_OUTPUT_REG;
// Artifact-4 timing table: OUTPUT_REG=0 -> 1-cycle read (block output
// register bypassed); OUTPUT_REG=1 -> 2-cycle read (register used).
constexpr int kReadLatency = kOutputReg != 0 ? 2 : 1;
constexpr int kDepth = 256;

void tick(Vprim_ram_sdp& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Park the ports in their idle state (no write, no read accepted).
void idle(Vprim_ram_sdp& dut) {
    dut.wen = 0;
    dut.ren = 0;
}

// One accepted read, drained to the output. Leaves the DUT idle.
uint32_t read_at(Vprim_ram_sdp& dut, int addr) {
    idle(dut);
    dut.ren = 1;
    dut.raddr = static_cast<uint8_t>(addr);
    tick(dut);
    dut.ren = 0;
    for (int i = 1; i < kReadLatency; i++) {
        tick(dut);
    }
    return dut.rdata_q;
}

// One write. Leaves the DUT idle.
void write_at(Vprim_ram_sdp& dut, int addr, uint32_t data) {
    idle(dut);
    dut.wen = 1;
    dut.waddr = static_cast<uint8_t>(addr);
    dut.wdata = data;
    tick(dut);
    dut.wen = 0;
}

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x5EED0A11};
}

// Cheap deterministic PRNG so the TB has no <random> version dependence.
uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

}  // namespace

TEST_CASE("PrimRamSdp: powers up with all-zero contents and output",
          "[rtl][prim]") {
    Vprim_ram_sdp dut;
    idle(dut);
    dut.clk = 0;
    dut.eval();
    // The output register itself powers up cleared (CV-52002 Table 2-4:
    // M10K power-up value is "Zero (cleared)" whether the output register
    // is used or bypassed), before any read is even accepted.
    REQUIRE(dut.rdata_q == 0u);

    // ...and every location reads back zero without having been written.
    // Under --x-assign unique this is the whole point: an uninitialized
    // model would return garbage here and the two X-mode builds would
    // disagree.
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == 0u);
    }
}

TEST_CASE("PrimRamSdp: write-then-read every location", "[rtl][prim]") {
    Vprim_ram_sdp dut;
    idle(dut);
    uint32_t rng = seed();
    std::vector<uint32_t> model(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }
    // Read back out of order (stride coprime with the depth) so a model
    // that merely echoed the last write would fail.
    for (int i = 0; i < kDepth; i++) {
        const int addr = (i * 7 + 13) % kDepth;
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }

    // Overwrite the whole array once more: a second write to a location
    // must supersede the first.
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}

TEST_CASE("PrimRamSdp: same-cycle read and write to different addresses",
          "[rtl][prim]") {
    Vprim_ram_sdp dut;
    idle(dut);
    // Seed two distinct locations.
    write_at(dut, 10, 0xAAAA5555u);
    write_at(dut, 20, 0x12345678u);

    // Read 10 while writing 20 in the SAME cycle: both effects must land —
    // this is the 1R+1W-per-cycle obligation the whole banking scheme
    // (spec §7.1) rests on.
    idle(dut);
    dut.ren = 1;
    dut.raddr = 10;
    dut.wen = 1;
    dut.waddr = 20;
    dut.wdata = 0xDEADBEEFu;
    tick(dut);
    idle(dut);
    for (int i = 1; i < kReadLatency; i++) {
        tick(dut);
    }
    REQUIRE(dut.rdata_q == 0xAAAA5555u);      // the read was served
    REQUIRE(read_at(dut, 20) == 0xDEADBEEFu); // the write landed

    // Sustained 1R+1W: write a fresh value into every location while
    // simultaneously reading the values written on the previous pass.
    uint32_t rng = seed() ^ 0x9E3779B9u;
    std::vector<uint32_t> prev(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        prev[addr] = next_rand(rng);
        write_at(dut, addr, prev[addr]);
    }
    std::vector<uint32_t> next(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        next[addr] = next_rand(rng);
    }
    for (int addr = 0; addr < kDepth; addr++) {
        // Read address trails the write address so the two never collide.
        const int rd = (addr + kDepth - 1) % kDepth;
        idle(dut);
        dut.ren = 1;
        dut.raddr = static_cast<uint8_t>(rd);
        dut.wen = 1;
        dut.waddr = static_cast<uint8_t>(addr);
        dut.wdata = next[addr];
        tick(dut);
        idle(dut);
        for (int i = 1; i < kReadLatency; i++) {
            tick(dut);
        }
        // rd == addr-1 was overwritten on the previous iteration; only the
        // wrap-around read at addr 0 still sees the previous pass.
        const uint32_t expect = (addr == 0) ? prev[rd] : next[rd];
        INFO("write addr " << addr << " read addr " << rd);
        REQUIRE(dut.rdata_q == expect);
    }
}

TEST_CASE("PrimRamSdp: rdata_q holds while ren is low", "[rtl][prim]") {
    Vprim_ram_sdp dut;
    idle(dut);
    write_at(dut, 5, 0xC0FFEE01u);
    write_at(dut, 6, 0x0BADF00Du);
    REQUIRE(read_at(dut, 5) == 0xC0FFEE01u);

    // Nothing but an accepted read may move rdata_q: not a changing raddr,
    // not writes to other locations, not a write to the very location whose
    // data is being held.
    uint32_t rng = seed() ^ 0x1234u;
    for (int i = 0; i < 40; i++) {
        idle(dut);
        dut.raddr = static_cast<uint8_t>(next_rand(rng) % kDepth);
        dut.wen = 1;
        dut.waddr = static_cast<uint8_t>((i % 2 == 0) ? 5 : (i % kDepth));
        dut.wdata = next_rand(rng);
        tick(dut);
        INFO("hold cycle " << i);
        REQUIRE(dut.rdata_q == 0xC0FFEE01u);
    }
    idle(dut);

    // The held value is stale on purpose: location 5 has been rewritten
    // many times above, and only the next accepted read observes that.
    REQUIRE(read_at(dut, 6) == 0x0BADF00Du);
}

TEST_CASE("PrimRamSdp: OUTPUT_REG read latency is exactly as documented",
          "[rtl][prim]") {
    Vprim_ram_sdp dut;
    idle(dut);
    write_at(dut, 42, 0x11111111u);
    write_at(dut, 99, 0x22222222u);
    REQUIRE(read_at(dut, 42) == 0x11111111u);

    // Accept a read of 99 and watch cycle by cycle: rdata_q must still show
    // the previous read's data until exactly kReadLatency edges have passed.
    idle(dut);
    dut.ren = 1;
    dut.raddr = 99;
    tick(dut);
    dut.ren = 0;
    for (int elapsed = 1; elapsed < kReadLatency; elapsed++) {
        INFO("elapsed " << elapsed << " of " << kReadLatency);
        REQUIRE(dut.rdata_q == 0x11111111u);  // not yet
        tick(dut);
    }
    REQUIRE(dut.rdata_q == 0x22222222u);

    // And it stays there — the drained request updates the output once.
    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(dut.rdata_q == 0x22222222u);
    }
}

TEST_CASE("PrimRamSdp: back-to-back streaming reads pipeline correctly",
          "[rtl][prim]") {
    Vprim_ram_sdp dut;
    idle(dut);
    uint32_t rng = seed() ^ 0xABCDu;
    std::vector<uint32_t> model(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }

    // One accepted read every cycle, addresses in a non-sequential order:
    // the output stream must be the address stream delayed by kReadLatency.
    std::vector<int> addrs;
    for (int i = 0; i < kDepth; i++) {
        addrs.push_back((i * 11 + 5) % kDepth);
    }
    idle(dut);
    dut.ren = 1;
    for (size_t i = 0; i < addrs.size() + kReadLatency; i++) {
        if (i < addrs.size()) {
            dut.raddr = static_cast<uint8_t>(addrs[i]);
            dut.ren = 1;
        } else {
            dut.ren = 0;
        }
        tick(dut);
        const size_t emitted = i + 1;
        if (emitted >= static_cast<size_t>(kReadLatency)) {
            const size_t idx = emitted - kReadLatency;
            if (idx < addrs.size()) {
                INFO("beat " << idx << " address " << addrs[idx]);
                REQUIRE(dut.rdata_q == model[addrs[idx]]);
            }
        }
    }
    idle(dut);
}
