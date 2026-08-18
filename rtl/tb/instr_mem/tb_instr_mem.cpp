// Smoke TB for instr_mem (spec §4.1 / §5.5, rtl/core/instr_mem.sv): the SM's
// preloaded instruction BRAM, its load-time write port, and the single fetch
// read port the §4.2 round-robin scan drives.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the front end is in its
// exploration window, so the directed L1 suite + SVA are owed at settle).
//
// Every expectation below is hand-derived from SPEC §4.1/§5.5 -- a preloaded
// BRAM, read-only at runtime, one read port, a second write port used only
// during program loading -- together with the documented Cyclone V M10K
// semantics `prim_ram_sdp` publishes as its artifact 4 (power-up all-zeros,
// the OUTPUT_REG=0 one-cycle read, and "rdata_q moves on an accepted read and
// on nothing else"). It is never read off the DUT and never off the
// simulator's `InstructionMemory`, so it cannot share a mistake either of
// them happens to make.
//
// The contract points the arms below exist to pin:
//
//   1. POWER-UP CONTENTS ARE ZERO, AT THIS DEPTH. Not a wrapper convenience:
//      0x0000_0000 is not a legal RV32 encoding, so a word the host never
//      loaded decodes to `INVALID` -- the same answer the sim's
//      `read_relaxed()` gives for an out-of-range fetch. The whole image is
//      swept, because the wrapper's own TB proves this at 256 deep and this
//      instantiation is 2048 deep across a fitter-cascaded set of blocks.
//
//   2. THE READ IS ONE CYCLE, AND ZERO IS NOT ALLOWED. A word appears on
//      `rdata_q` the cycle AFTER its address is presented, and must NOT be
//      visible during the presenting cycle: a combinational read path would
//      be a working simulation and an unsynthesizable memory, and it would
//      collapse the fetch->decode registered edge §4.2 is built on.
//
//   3. `ren` IS THE BACKPRESSURE HOLD. §4.2's decode backpressure stalls
//      fetch outright; at this boundary that is `ren` low, and the held
//      instruction word must survive it indefinitely -- across a moving
//      `raddr`, across load writes, across the write of the very word being
//      held. The fetch stage stores the word nowhere else, so a hold that
//      leaked would lose an instruction.
//
//   4. ONE FETCH PER CYCLE, SUSTAINED. §4.2's steady state is one fetch every
//      cycle forever; the output stream must be the address stream delayed by
//      exactly one cycle, with no gap and no reordering.
//
//   5. LOAD AND FETCH TO DIFFERENT ADDRESSES ARE INDEPENDENT. The legal
//      concurrent case: the read is served with its own word and the write
//      lands. NOT tested, deliberately: the SAME-address read-during-write
//      case, which the wrapper documents as UNDEFINED (mixed-port RDW is
//      "don't care" on an M10K and Quartus does not analyze the path).
//      §4.1 makes it unreachable anyway -- the write port is idle during
//      execution -- and asserting the model's incidental answer would turn a
//      documented non-promise into a test the RTL must keep.
//
//   6. PER-ADDRESS INDEPENDENCE. A write reaches exactly one word; every
//      other word is untouched.
#include "catch.hpp"

#include "Vinstr_mem.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

// instr_mem's WORDS default: spec §4.1's 8 KB image = 2048 RV32 words.
constexpr int kWords = 2048;
// prim_ram_sdp artifact 4, OUTPUT_REG=0: a read accepted at an edge presents
// its word one cycle later.
constexpr int kReadLatency = 1;

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x1EDC0DE5u};
}

// Cheap deterministic PRNG so the TB has no <random> version dependence.
uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

// A legal-looking instruction word per address, distinct for every address so
// a read serving the wrong word is caught wherever it lands. Never 0 -- 0 is
// the power-up value, and an arm that expected it could not tell a served
// read from an unserved one.
uint32_t word_at(int addr) {
    return (0x0000'0093u ^ (static_cast<uint32_t>(addr) * 2654435761u)) | 1u;
}

void tick(Vinstr_mem& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Park the ports in their idle state (no load write, no read accepted).
void idle(Vinstr_mem& dut) {
    dut.we = 0;
    dut.ren = 0;
}

// One accepted read, drained to the output. Leaves the DUT idle.
uint32_t read_at(Vinstr_mem& dut, int addr) {
    idle(dut);
    dut.ren = 1;
    dut.raddr = static_cast<uint16_t>(addr);
    tick(dut);
    dut.ren = 0;
    for (int i = 1; i < kReadLatency; i++) {
        tick(dut);
    }
    return dut.rdata_q;
}

// One load-port write. Leaves the DUT idle.
void write_at(Vinstr_mem& dut, int addr, uint32_t data) {
    idle(dut);
    dut.we = 1;
    dut.waddr = static_cast<uint16_t>(addr);
    dut.wdata = data;
    tick(dut);
    dut.we = 0;
}

// The load the host performs before launch (§4.1): sequential words from
// address 0, one per cycle, which is the shape the §6.7 DMA engine will drive.
void load_image(Vinstr_mem& dut, const std::vector<uint32_t>& image) {
    idle(dut);
    dut.we = 1;
    for (size_t i = 0; i < image.size(); i++) {
        dut.waddr = static_cast<uint16_t>(i);
        dut.wdata = image[i];
        tick(dut);
    }
    idle(dut);
}

}  // namespace

TEST_CASE("InstrMem: powers up with an all-zero image and an all-zero output",
          "[rtl][instr_mem]") {
    // Contract point 1. An unwritten word must read 0x0000_0000 -- which
    // decodes to INVALID (§2), the same answer the sim's read_relaxed() gives
    // for an out-of-range fetch. Under --x-assign unique this is the whole
    // point of the arm: an uninitialized image would return garbage and the
    // two X-mode builds would disagree.
    Vinstr_mem dut;
    idle(dut);
    dut.clk = 0;
    dut.eval();
    REQUIRE(dut.rdata_q == 0u);

    for (int addr = 0; addr < kWords; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == 0u);
    }
}

TEST_CASE("InstrMem: a loaded word reads back, at both ends of the image",
          "[rtl][instr_mem]") {
    // The image boundaries are called out because they are where an address
    // width off by one bit shows up: address 0 and address WORDS-1 are the
    // first and last words the §4.1 load ever touches.
    Vinstr_mem dut;
    idle(dut);

    write_at(dut, 0, 0xDEAD'0001u);
    write_at(dut, kWords - 1, 0xBEEF'0FFFu);
    write_at(dut, 1, 0x1111'0002u);
    write_at(dut, kWords / 2, 0x2222'0400u);
    write_at(dut, kWords - 2, 0x3333'07FEu);

    CHECK(read_at(dut, 0) == 0xDEAD'0001u);
    CHECK(read_at(dut, kWords - 1) == 0xBEEF'0FFFu);
    CHECK(read_at(dut, 1) == 0x1111'0002u);
    CHECK(read_at(dut, kWords / 2) == 0x2222'0400u);
    CHECK(read_at(dut, kWords - 2) == 0x3333'07FEu);

    // Every other word is still at its power-up value: the five writes above
    // reached five words and no others (contract point 6 in the small).
    CHECK(read_at(dut, 2) == 0u);
    CHECK(read_at(dut, kWords - 3) == 0u);

    // A second write to a word supersedes the first -- the load port is a
    // plain overwrite, with no allocation and no ordering rule of its own.
    write_at(dut, 0, 0x4444'0001u);
    CHECK(read_at(dut, 0) == 0x4444'0001u);
    CHECK(read_at(dut, 1) == 0x1111'0002u);
}

TEST_CASE("InstrMem: the read latency is exactly one cycle, never zero",
          "[rtl][instr_mem]") {
    // Contract point 2, in both directions: the word must NOT be visible on
    // the cycle its address is presented, and it MUST be visible on the next.
    Vinstr_mem dut;
    idle(dut);
    write_at(dut, 42, 0x1111'1111u);
    write_at(dut, 99, 0x2222'2222u);
    REQUIRE(read_at(dut, 42) == 0x1111'1111u);

    // Present the address for 99 and settle combinationally WITHOUT clocking:
    // a combinational read path would show 0x2222'2222 here.
    idle(dut);
    dut.ren = 1;
    dut.raddr = 99;
    dut.eval();
    REQUIRE(dut.rdata_q == 0x1111'1111u);

    // One edge later it is there.
    tick(dut);
    dut.ren = 0;
    REQUIRE(dut.rdata_q == 0x2222'2222u);

    // ...and exactly one update happened: the drained request moves rdata_q
    // once and no later cycle moves it again.
    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(dut.rdata_q == 0x2222'2222u);
    }
}

TEST_CASE("InstrMem: ren low holds the fetched word indefinitely",
          "[rtl][instr_mem]") {
    // Contract point 3 -- §4.2's decode backpressure at this boundary. The
    // held word must survive a moving raddr, load writes elsewhere, and a
    // write to the very address whose data is being held.
    Vinstr_mem dut;
    idle(dut);
    write_at(dut, 5, 0xC0FF'EE01u);
    write_at(dut, 6, 0x0BAD'F00Du);
    REQUIRE(read_at(dut, 5) == 0xC0FF'EE01u);

    uint32_t rng = seed() ^ 0x1234u;
    for (int i = 0; i < 64; i++) {
        idle(dut);
        // raddr walks the whole image while no read is accepted.
        dut.raddr = static_cast<uint16_t>(next_rand(rng) % kWords);
        dut.we = 1;
        // Every other cycle the write targets the very address whose word is
        // being held; the rest scatter across the image.
        const bool over_held = (i % 2 == 0);
        dut.waddr = static_cast<uint16_t>(over_held ? 5 : (i % kWords));
        dut.wdata = over_held ? 0x5AA5'0005u : next_rand(rng);
        tick(dut);
        INFO("hold cycle " << i);
        REQUIRE(dut.rdata_q == 0xC0FF'EE01u);
    }
    idle(dut);

    // The held value is deliberately stale: address 5 was rewritten many
    // times above, and only the next ACCEPTED read observes that.
    CHECK(read_at(dut, 6) == 0x0BAD'F00Du);
    CHECK(read_at(dut, 5) == 0x5AA5'0005u);
}

TEST_CASE("InstrMem: back-to-back reads stream one word per cycle",
          "[rtl][instr_mem]") {
    // Contract point 4: §4.2's steady state is a fetch every cycle. The
    // output stream must be the address stream delayed by exactly one cycle,
    // with no bubble -- a memory that needed a gap between reads would cap
    // the front end at half throughput.
    Vinstr_mem dut;
    idle(dut);
    std::vector<uint32_t> image(kWords);
    for (int addr = 0; addr < kWords; addr++) {
        image[addr] = word_at(addr);
    }
    load_image(dut, image);

    // A non-sequential address order (stride coprime with the image size) so
    // a memory that merely incremented an internal pointer would fail.
    std::vector<int> addrs;
    for (int i = 0; i < kWords; i++) {
        addrs.push_back((i * 11 + 5) % kWords);
    }
    idle(dut);
    for (size_t i = 0; i < addrs.size() + kReadLatency; i++) {
        if (i < addrs.size()) {
            dut.raddr = static_cast<uint16_t>(addrs[i]);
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
                REQUIRE(dut.rdata_q == image[addrs[idx]]);
            }
        }
    }
    idle(dut);
}

TEST_CASE("InstrMem: a load write and a fetch of a different address compose",
          "[rtl][instr_mem]") {
    // Contract point 5, the LEGAL concurrent case. The same-address case is
    // UNDEFINED by the wrapper's contract and unreachable by §4.1 (the write
    // port is idle during execution), so it is not exercised here.
    Vinstr_mem dut;
    idle(dut);
    write_at(dut, 10, 0xAAAA'5555u);
    write_at(dut, 20, 0x1234'5678u);

    idle(dut);
    dut.ren = 1;
    dut.raddr = 10;
    dut.we = 1;
    dut.waddr = 20;
    dut.wdata = 0xDEAD'BEEFu;
    tick(dut);
    idle(dut);
    CHECK(dut.rdata_q == 0xAAAA'5555u);       // the fetch was served
    CHECK(read_at(dut, 20) == 0xDEAD'BEEFu);  // the load landed

    // Sustained: a fetch every cycle while a load rewrites the image behind
    // it. The read address trails the write address by one, so the two never
    // collide and every cycle is a defined one.
    std::vector<uint32_t> first(kWords);
    for (int addr = 0; addr < kWords; addr++) {
        first[addr] = word_at(addr);
    }
    load_image(dut, first);

    std::vector<uint32_t> second(kWords);
    for (int addr = 0; addr < kWords; addr++) {
        second[addr] = word_at(addr) ^ 0x8000'0000u;
    }
    for (int addr = 0; addr < kWords; addr++) {
        const int rd = (addr + kWords - 1) % kWords;
        idle(dut);
        dut.ren = 1;
        dut.raddr = static_cast<uint16_t>(rd);
        dut.we = 1;
        dut.waddr = static_cast<uint16_t>(addr);
        dut.wdata = second[addr];
        tick(dut);
        idle(dut);
        // rd == addr-1 was rewritten on the previous iteration; only the
        // wrap-around read at addr 0 still sees the first image.
        const uint32_t expect = (addr == 0) ? first[rd] : second[rd];
        INFO("write addr " << addr << " read addr " << rd);
        REQUIRE(dut.rdata_q == expect);
    }
    idle(dut);
}

TEST_CASE("InstrMem: a randomized image reads back per-address",
          "[rtl][instr_mem]") {
    // Contract point 6 across the whole image: every word holds what was last
    // written to IT, and the readback order is deliberately not the write
    // order, so a memory that echoed its last write or aliased two addresses
    // together fails.
    Vinstr_mem dut;
    idle(dut);
    uint32_t rng = seed();
    std::vector<uint32_t> model(kWords);
    for (int addr = 0; addr < kWords; addr++) {
        model[addr] = next_rand(rng);
    }
    load_image(dut, model);

    for (int i = 0; i < kWords; i++) {
        const int addr = (i * 7 + 13) % kWords;
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }

    // Scattered rewrites of a subset, then a full re-check: the rewritten
    // words moved and every untouched word did not.
    for (int i = 0; i < 128; i++) {
        const int addr = static_cast<int>(next_rand(rng) % kWords);
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr]);
    }
    for (int addr = 0; addr < kWords; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}
