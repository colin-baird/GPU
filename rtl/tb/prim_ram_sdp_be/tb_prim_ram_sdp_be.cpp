// Behavioral TB for the prim_ram_sdp_be byte-enabled simple-dual-port RAM
// wrapper: the model (artifact 1) checked against its documented Cyclone V
// M10K semantics (artifact 4) — power-up all-zeros, the lane-masking rule
// ("the unwritten bytes retain the values written previously", CV-52002
// "Byte Enable in Embedded Memory Blocks"), the wen/wben interaction, the
// OUTPUT_REG read-latency table, and the "rdata_q only ever moves on an
// accepted read" hold rule.
//
// Built four ways (rtl/CMakeLists.txt): OUTPUT_REG 0 and 1 crossed with
// --x-assign 0 and --x-assign unique. The X-mode pair is contract rule 5's
// double-run — the wrapper's power-up `initial` block is what makes the two
// agree, and the power-up test below is what proves it.
//
// NOT tested, deliberately: the value read when ren and wen hit the SAME
// address in the same cycle, masked lanes included. This wrapper is a simple
// dual-port RAM, so a collision is a MIXED-port read-during-write, which is
// "don't care" by default on Cyclone V (CV-52002 Table 2-3 / UG-01068 §3.12
// and its footnote (8): simple dual-port supports mixed-port RDW only), so
// that value is UNDEFINED by the wrapper's contract. The byte-enable-specific
// masked-lane read modes (NEW_DATA_WITH_NBE_READ / NEW_DATA_NO_NBE_READ) are
// same-port options and do not reach this port pair at all. Asserting the
// model's incidental old-data answer would turn a documented non-promise into
// a test the RTL must keep — exactly the artifact-1 vs artifact-4 divergence
// rule 2 calls the highest-severity bug class. What IS tested is the part the
// contract does promise: which lanes the write landed in.
#include "catch.hpp"

#include "Vprim_ram_sdp_be.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

#ifndef TB_OUTPUT_REG
#define TB_OUTPUT_REG 1
#endif

namespace {

constexpr int kOutputReg = TB_OUTPUT_REG;
// Artifact-4 timing table (inherited unchanged from prim_ram_sdp):
// OUTPUT_REG=0 -> 1-cycle read (block output register bypassed);
// OUTPUT_REG=1 -> 2-cycle read (register used).
constexpr int kReadLatency = kOutputReg != 0 ? 2 : 1;
constexpr int kDepth = 256;
constexpr int kLanes = 4;  // WIDTH 32 at the pinned 8-bit byte size
constexpr uint32_t kAllLanes = 0xFu;

void tick(Vprim_ram_sdp_be& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Park the ports in their idle state (no write, no read accepted).
void idle(Vprim_ram_sdp_be& dut) {
    dut.wen = 0;
    dut.ren = 0;
    dut.wben = 0;
}

// One accepted read, drained to the output. Leaves the DUT idle.
uint32_t read_at(Vprim_ram_sdp_be& dut, int addr) {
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

// One write under a byte-enable mask. Leaves the DUT idle.
void write_at(Vprim_ram_sdp_be& dut, int addr, uint32_t data, uint32_t lanes) {
    idle(dut);
    dut.wen = 1;
    dut.wben = static_cast<uint8_t>(lanes);
    dut.waddr = static_cast<uint8_t>(addr);
    dut.wdata = data;
    tick(dut);
    dut.wen = 0;
    dut.wben = 0;
}

// The lane-masking rule as arithmetic: enabled lanes take the new data,
// masked lanes retain the old.
uint32_t merge(uint32_t old_word, uint32_t new_word, uint32_t lanes) {
    uint32_t mask = 0;
    for (int b = 0; b < kLanes; b++) {
        if ((lanes >> b) & 1u) {
            mask |= 0xFFu << (b * 8);
        }
    }
    return (old_word & ~mask) | (new_word & mask);
}

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x5EED0BE1};
}

// Cheap deterministic PRNG so the TB has no <random> version dependence.
uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

}  // namespace

TEST_CASE("PrimRamSdpBe: powers up with all-zero contents and output",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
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

TEST_CASE("PrimRamSdpBe: full-word writes behave like the plain wrapper",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    uint32_t rng = seed();
    std::vector<uint32_t> model(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr], kAllLanes);
    }
    // Read back out of order (stride coprime with the depth) so a model
    // that merely echoed the last write would fail.
    for (int i = 0; i < kDepth; i++) {
        const int addr = (i * 7 + 13) % kDepth;
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }

    // Overwrite the whole array once more at full width: a second write to
    // a location must supersede the first.
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr], kAllLanes);
    }
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}

TEST_CASE("PrimRamSdpBe: a single enabled lane writes exactly that lane",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    // Each lane gets its own address so a failure names the lane, and the
    // seeded background is non-zero so "retained" is distinguishable from
    // "cleared".
    constexpr uint32_t kBackground = 0xA1B2C3D4u;
    constexpr uint32_t kFresh = 0x5F6E7D8Cu;
    for (int b = 0; b < kLanes; b++) {
        const int addr = 32 + b;
        write_at(dut, addr, kBackground, kAllLanes);
        write_at(dut, addr, kFresh, 1u << b);
        INFO("lane " << b);
        REQUIRE(read_at(dut, addr) == merge(kBackground, kFresh, 1u << b));
    }

    // The same lane written twice in a row keeps only the second value, and
    // still touches nothing else.
    write_at(dut, 64, kBackground, kAllLanes);
    write_at(dut, 64, 0x000000FFu, 0x1u);
    write_at(dut, 64, 0x00000011u, 0x1u);
    REQUIRE(read_at(dut, 64) == ((kBackground & 0xFFFFFF00u) | 0x11u));
}

TEST_CASE("PrimRamSdpBe: mixed byte-enable patterns merge lane by lane",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    uint32_t rng = seed() ^ 0x13579BDFu;

    // Every one of the 16 masks, each applied over a fresh background, at a
    // distinct address. Mask 0 is included on purpose: it is the documented
    // "wen high, nothing enabled" no-op, not a corner.
    for (uint32_t lanes = 0; lanes < 16u; lanes++) {
        const int addr = 100 + static_cast<int>(lanes);
        const uint32_t background = next_rand(rng);
        const uint32_t fresh = next_rand(rng);
        write_at(dut, addr, background, kAllLanes);
        write_at(dut, addr, fresh, lanes);
        INFO("mask " << lanes);
        REQUIRE(read_at(dut, addr) == merge(background, fresh, lanes));
    }

    // A long random stream of masked writes against a software model of the
    // same merge rule: partial writes must compose without ever disturbing a
    // masked lane, including across addresses.
    std::vector<uint32_t> model(kDepth, 0u);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr], kAllLanes);
    }
    for (int i = 0; i < 2000; i++) {
        const int addr = static_cast<int>(next_rand(rng) % kDepth);
        const uint32_t data = next_rand(rng);
        const uint32_t lanes = next_rand(rng) & kAllLanes;
        write_at(dut, addr, data, lanes);
        model[addr] = merge(model[addr], data, lanes);
    }
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}

TEST_CASE("PrimRamSdpBe: wen gates the whole write regardless of wben",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    constexpr uint32_t kKeep = 0x0F1E2D3Cu;
    write_at(dut, 7, kKeep, kAllLanes);

    // wben high, wen low: nothing may land, whatever the mask says.
    uint32_t rng = seed() ^ 0x2468ACE0u;
    for (int i = 0; i < 32; i++) {
        idle(dut);
        dut.wen = 0;
        dut.wben = static_cast<uint8_t>(next_rand(rng) & kAllLanes);
        dut.waddr = 7;
        dut.wdata = next_rand(rng);
        tick(dut);
    }
    idle(dut);
    REQUIRE(read_at(dut, 7) == kKeep);

    // wen high with an empty mask: also nothing, and specifically not a
    // zero-fill of the word.
    write_at(dut, 7, 0xFFFFFFFFu, 0x0u);
    REQUIRE(read_at(dut, 7) == kKeep);
}

TEST_CASE("PrimRamSdpBe: same-cycle read and masked write to different "
          "addresses", "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    write_at(dut, 10, 0xAAAA5555u, kAllLanes);
    write_at(dut, 20, 0x12345678u, kAllLanes);

    // Read 10 while masking a write into 20 in the SAME cycle: both effects
    // must land — this is the 1R+1W-per-cycle obligation the L1 data array
    // rests on, now with the scatter composed inside the block.
    idle(dut);
    dut.ren = 1;
    dut.raddr = 10;
    dut.wen = 1;
    dut.wben = 0x6u;
    dut.waddr = 20;
    dut.wdata = 0xDEADBEEFu;
    tick(dut);
    idle(dut);
    for (int i = 1; i < kReadLatency; i++) {
        tick(dut);
    }
    REQUIRE(dut.rdata_q == 0xAAAA5555u);  // the read was served
    REQUIRE(read_at(dut, 20) == merge(0x12345678u, 0xDEADBEEFu, 0x6u));

    // Sustained 1R+1W under random masks: write every location while
    // simultaneously reading a location the write never touches.
    uint32_t rng = seed() ^ 0x9E3779B9u;
    std::vector<uint32_t> model(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr], kAllLanes);
    }
    for (int addr = 0; addr < kDepth; addr++) {
        // Read address trails the write address so the two never collide.
        const int rd = (addr + kDepth - 1) % kDepth;
        const uint32_t expect = model[rd];
        const uint32_t data = next_rand(rng);
        const uint32_t lanes = next_rand(rng) & kAllLanes;
        idle(dut);
        dut.ren = 1;
        dut.raddr = static_cast<uint8_t>(rd);
        dut.wen = 1;
        dut.wben = static_cast<uint8_t>(lanes);
        dut.waddr = static_cast<uint8_t>(addr);
        dut.wdata = data;
        tick(dut);
        idle(dut);
        for (int i = 1; i < kReadLatency; i++) {
            tick(dut);
        }
        model[addr] = merge(model[addr], data, lanes);
        INFO("write addr " << addr << " read addr " << rd);
        REQUIRE(dut.rdata_q == expect);
    }
    // Every masked write in that loop landed exactly as modelled.
    for (int addr = 0; addr < kDepth; addr++) {
        INFO("address " << addr);
        REQUIRE(read_at(dut, addr) == model[addr]);
    }
}

TEST_CASE("PrimRamSdpBe: rdata_q holds while ren is low", "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    write_at(dut, 5, 0xC0FFEE01u, kAllLanes);
    write_at(dut, 6, 0x0BADF00Du, kAllLanes);
    REQUIRE(read_at(dut, 5) == 0xC0FFEE01u);

    // Nothing but an accepted read may move rdata_q: not a changing raddr,
    // not masked writes to other locations, not a masked write to the very
    // location whose data is being held.
    uint32_t rng = seed() ^ 0x1234u;
    for (int i = 0; i < 40; i++) {
        idle(dut);
        dut.raddr = static_cast<uint8_t>(next_rand(rng) % kDepth);
        dut.wen = 1;
        dut.wben = static_cast<uint8_t>(next_rand(rng) & kAllLanes);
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

TEST_CASE("PrimRamSdpBe: OUTPUT_REG read latency is exactly as documented",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    write_at(dut, 42, 0x11111111u, kAllLanes);
    write_at(dut, 99, 0x22222222u, kAllLanes);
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

TEST_CASE("PrimRamSdpBe: the read output moves only at a clock edge",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    write_at(dut, 12, 0x13579BDFu, kAllLanes);
    write_at(dut, 13, 0x2468ACE0u, kAllLanes);
    REQUIRE(read_at(dut, 12) == 0x13579BDFu);

    // The wrapper's read port is REGISTERED at both OUTPUT_REG settings (1 or
    // 2 cycles, artifact 4's timing table): presenting a new address and
    // asserting ren must not move rdata_q until an edge has passed. A
    // combinational read path would show the new location's data here and
    // would still satisfy the latency test above, which only samples after
    // edges.
    dut.clk = 0;
    dut.ren = 1;
    dut.raddr = 13;
    dut.eval();
    REQUIRE(dut.rdata_q == 0x13579BDFu);
    // ...and neither does a write's data reach the read port combinationally.
    dut.wen = 1;
    dut.wben = static_cast<uint8_t>(kAllLanes);
    dut.waddr = 13;
    dut.wdata = 0xFFFFFFFFu;
    dut.eval();
    REQUIRE(dut.rdata_q == 0x13579BDFu);
    idle(dut);
    dut.eval();
    REQUIRE(dut.rdata_q == 0x13579BDFu);
}

TEST_CASE("PrimRamSdpBe: a masked write is visible to the next accepted read",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    // The tightest case artifact 4 DOES define: a same-address read accepted
    // in the write's own cycle is a mixed-port collision and undefined, but
    // "both are visible to every read accepted at a later edge" is promised —
    // so a read accepted on the very next cycle must see the merged word.
    constexpr uint32_t kBackground = 0x01020304u;
    for (uint32_t lanes = 0; lanes < 16u; lanes++) {
        const int addr = 150 + static_cast<int>(lanes);
        write_at(dut, addr, kBackground, kAllLanes);
        idle(dut);
        dut.wen = 1;
        dut.wben = static_cast<uint8_t>(lanes);
        dut.waddr = static_cast<uint8_t>(addr);
        dut.wdata = 0xF0E0D0C0u;
        tick(dut);
        // Next cycle: the write is committed, and this read is accepted after
        // it rather than with it.
        dut.wen = 0;
        dut.wben = 0;
        dut.ren = 1;
        dut.raddr = static_cast<uint8_t>(addr);
        tick(dut);
        dut.ren = 0;
        for (int i = 1; i < kReadLatency; i++) {
            tick(dut);
        }
        INFO("mask " << lanes);
        REQUIRE(dut.rdata_q == merge(kBackground, 0xF0E0D0C0u, lanes));
    }
}

TEST_CASE("PrimRamSdpBe: a masked write disturbs no neighbouring address",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    uint32_t rng = seed() ^ 0x0BADC0DEu;
    // Seed three adjacent locations, then hammer the middle one with masked
    // writes: the byte enables select LANES, never addresses, so a wrapper
    // whose mask leaked into the address decode is caught here and not by the
    // whole-array model (which would report the neighbour as merely stale).
    const uint32_t below = next_rand(rng);
    const uint32_t above = next_rand(rng);
    uint32_t middle = next_rand(rng);
    write_at(dut, 199, below, kAllLanes);
    write_at(dut, 200, middle, kAllLanes);
    write_at(dut, 201, above, kAllLanes);

    for (int i = 0; i < 64; i++) {
        const uint32_t data = next_rand(rng);
        const uint32_t lanes = next_rand(rng) & kAllLanes;
        write_at(dut, 200, data, lanes);
        middle = merge(middle, data, lanes);
    }
    REQUIRE(read_at(dut, 199) == below);
    REQUIRE(read_at(dut, 200) == middle);
    REQUIRE(read_at(dut, 201) == above);
}

TEST_CASE("PrimRamSdpBe: back-to-back streaming reads pipeline correctly",
          "[rtl][prim]") {
    Vprim_ram_sdp_be dut;
    idle(dut);
    uint32_t rng = seed() ^ 0xABCDu;
    std::vector<uint32_t> model(kDepth);
    for (int addr = 0; addr < kDepth; addr++) {
        model[addr] = next_rand(rng);
        write_at(dut, addr, model[addr], kAllLanes);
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
