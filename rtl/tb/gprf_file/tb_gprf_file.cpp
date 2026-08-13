// Smoke TB for gprf_file (spec §7): 32 lanes x 2 read-port replicas of a
// 256x32 simple-dual-port RAM at bank address {warp[2:0], reg[4:0]}. The
// reference is a flat C++ array, never the DUT and never the simulator, per
// rtl/CLAUDE.md's L1 discipline.
//
// Contract under test: 1-cycle read latency, all-zero power-up, masked
// whole-warp writes, the never-written x0 rows, port-A/port-B replica coherence, the
// rd_data_*_q hold rule while rd_en_* is low, and warp/register addressing
// isolation under randomized 1R+1R+1W traffic.
//
// Driver-side legality constraint (not a DUT property): a read and a write to
// the SAME {warp, reg} in the same cycle are never issued. The wrapper's
// mixed-port read-during-write is UNDEFINED (prim_ram_sdp artifact 4) and the
// architectural scoreboard forbids the collision (spec §7/§8) -- asserting
// any particular value there would test an incidental model answer, not a
// DUT contract.
#include "catch.hpp"

#include "Vgprf_file.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>

using dispatch_tb::get_wide;
using dispatch_tb::LaneVec;
using dispatch_tb::Rng;
using dispatch_tb::set_wide;

namespace {

constexpr int kNumWarps = dispatch_tb::kNumWarps;
constexpr int kNumRegs = dispatch_tb::kNumRegs;
constexpr int kLanes = dispatch_tb::kLanes;

void tick(Vgprf_file& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Park both read ports and the write port idle (no request accepted).
void idle(Vgprf_file& dut) {
    dut.rd_en_a = 0;
    dut.rd_en_b = 0;
    dut.wr_en = 0;
}

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x5EED0A11};
}

// The reference model: one word per {warp, lane, reg}. Never consulted by
// the DUT -- a second, independent statement of the spec's storage shape.
struct Reference {
    uint32_t regs[kNumWarps][kLanes][kNumRegs] = {};

    LaneVec read(int warp, int reg) const {
        LaneVec v;
        for (int lane = 0; lane < kLanes; lane++) v.lane[lane] = regs[warp][lane][reg];
        return v;
    }

    // reg 0 is an input-contract violation on the DUT's write port (the x0
    // discard lives in the write driver, wb_arbiter's gw_en); the reference
    // guards it anyway so a driver bug in this TB surfaces as a comparison
    // failure rather than silently corrupting the image.
    void write(int warp, int reg, uint32_t mask, const LaneVec& data) {
        if (reg == 0) return;
        for (int lane = 0; lane < kLanes; lane++) {
            if ((mask >> lane) & 1u) regs[warp][lane][reg] = data.lane[lane];
        }
    }
};

// Drive one accepted read on port A, ticking the one cycle the RAM's
// OUTPUT_REG=0 shape needs, leaving both ports idle afterward.
LaneVec read_a(Vgprf_file& dut, int warp, int reg) {
    idle(dut);
    dut.rd_en_a = 1;
    dut.rd_warp_a = static_cast<uint8_t>(warp);
    dut.rd_reg_a = static_cast<uint8_t>(reg);
    tick(dut);
    idle(dut);
    return get_wide(dut.rd_data_a_q);
}

LaneVec read_b(Vgprf_file& dut, int warp, int reg) {
    idle(dut);
    dut.rd_en_b = 1;
    dut.rd_warp_b = static_cast<uint8_t>(warp);
    dut.rd_reg_b = static_cast<uint8_t>(reg);
    tick(dut);
    idle(dut);
    return get_wide(dut.rd_data_b_q);
}

// One masked write. Leaves the DUT idle.
void write_at(Vgprf_file& dut, int warp, int reg, uint32_t mask, const LaneVec& data) {
    idle(dut);
    dut.wr_en = 1;
    dut.wr_warp = static_cast<uint8_t>(warp);
    dut.wr_reg = static_cast<uint8_t>(reg);
    dut.wr_mask = mask;
    set_wide(dut.wr_data, data);
    tick(dut);
    idle(dut);
}

LaneVec random_lane_vec(Rng& rng) {
    LaneVec v;
    for (int lane = 0; lane < kLanes; lane++) v.lane[lane] = rng.next();
    return v;
}

}  // namespace

TEST_CASE("GprfFile: powers up with all-zero contents on both ports",
          "[rtl][gprf]") {
    Vgprf_file dut{};
    idle(dut);
    dut.clk = 0;
    dut.eval();

    // A scatter of addresses, including x0 and the top register, on both
    // warp extremes -- before any write has ever been issued.
    const int warps[] = {0, 3, 7};
    const int regs[] = {0, 1, 17, 31};
    for (int warp : warps) {
        for (int reg : regs) {
            INFO("warp " << warp << " reg " << reg);
            LaneVec a = read_a(dut, warp, reg);
            LaneVec b = read_b(dut, warp, reg);
            for (int lane = 0; lane < kLanes; lane++) {
                REQUIRE(a.lane[lane] == 0u);
                REQUIRE(b.lane[lane] == 0u);
            }
        }
    }
}

TEST_CASE("GprfFile: read latency is exactly one cycle", "[rtl][gprf]") {
    Vgprf_file dut{};
    idle(dut);
    Rng rng(seed());
    LaneVec data = random_lane_vec(rng);
    write_at(dut, 2, 9, 0xFFFFFFFFu, data);

    // Present the address and enable at edge N; the prior (zero) output must
    // still be showing until the edge lands, then hold the new value with
    // rd_en_a deasserted -- no second edge required and no drift afterward.
    idle(dut);
    dut.rd_en_a = 1;
    dut.rd_warp_a = 2;
    dut.rd_reg_a = 9;
    tick(dut);
    dut.rd_en_a = 0;
    LaneVec got = get_wide(dut.rd_data_a_q);
    REQUIRE(got == data);

    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(get_wide(dut.rd_data_a_q) == data);
    }
}

TEST_CASE("GprfFile: masked whole-warp write touches only the set lanes",
          "[rtl][gprf]") {
    Vgprf_file dut{};
    idle(dut);
    Reference ref;
    Rng rng(seed() ^ 0x1111u);

    // Seed every lane of {warp 4, reg 6} with a known baseline via a
    // full-mask write.
    LaneVec base = random_lane_vec(rng);
    write_at(dut, 4, 6, 0xFFFFFFFFu, base);
    ref.write(4, 6, 0xFFFFFFFFu, base);
    REQUIRE(read_a(dut, 4, 6) == ref.read(4, 6));

    // Now write a sparse mask: only the odd lanes change.
    LaneVec sparse = random_lane_vec(rng);
    const uint32_t mask = 0xAAAAAAAAu;  // odd lanes (1,3,5,...)
    write_at(dut, 4, 6, mask, sparse);
    ref.write(4, 6, mask, sparse);

    LaneVec got_a = read_a(dut, 4, 6);
    LaneVec got_b = read_b(dut, 4, 6);
    LaneVec expect = ref.read(4, 6);
    for (int lane = 0; lane < kLanes; lane++) {
        INFO("lane " << lane);
        if ((mask >> lane) & 1u) {
            REQUIRE(got_a.lane[lane] == sparse.lane[lane]);
        } else {
            REQUIRE(got_a.lane[lane] == base.lane[lane]);
        }
    }
    REQUIRE(got_a == expect);
    REQUIRE(got_b == expect);
}

TEST_CASE("GprfFile: x0 rows are never written and always read zero",
          "[rtl][gprf]") {
    // The x0 discard is the write DRIVER's obligation (wr_en implies
    // wr_reg != 0, the module's input contract), so this TB never drives a
    // reg-0 write; what the FILE owes is that the never-written rows
    // {warp, 0} read zero forever off the blocks' power-up state — even
    // after heavy legal traffic to every other register.
    Vgprf_file dut{};
    idle(dut);
    Rng rng(seed() ^ 0x2222u);

    for (int i = 0; i < 64; i++) {
        const int warp = static_cast<int>(rng.below(kNumWarps));
        const int reg = 1 + static_cast<int>(rng.below(kNumRegs - 1));
        write_at(dut, warp, reg, rng.next(), random_lane_vec(rng));
    }
    for (int warp = 0; warp < kNumWarps; warp++) {
        INFO("warp " << warp);
        LaneVec a = read_a(dut, warp, 0);
        LaneVec b = read_b(dut, warp, 0);
        for (int lane = 0; lane < kLanes; lane++) {
            REQUIRE(a.lane[lane] == 0u);
            REQUIRE(b.lane[lane] == 0u);
        }
    }
}

TEST_CASE("GprfFile: port A and port B agree on the same address in the same cycle",
          "[rtl][gprf]") {
    Vgprf_file dut{};
    idle(dut);
    Rng rng(seed() ^ 0x3333u);

    LaneVec data = random_lane_vec(rng);
    write_at(dut, 6, 12, 0xFFFFFFFFu, data);

    // Drive both ports at the identical {warp, reg} in one cycle.
    idle(dut);
    dut.rd_en_a = 1;
    dut.rd_warp_a = 6;
    dut.rd_reg_a = 12;
    dut.rd_en_b = 1;
    dut.rd_warp_b = 6;
    dut.rd_reg_b = 12;
    tick(dut);
    idle(dut);

    LaneVec a = get_wide(dut.rd_data_a_q);
    LaneVec b = get_wide(dut.rd_data_b_q);
    REQUIRE(a == data);
    REQUIRE(b == data);
    REQUIRE(a == b);
}

TEST_CASE("GprfFile: rd_data_*_q holds while rd_en_* is low", "[rtl][gprf]") {
    Vgprf_file dut{};
    idle(dut);
    Rng rng(seed() ^ 0x4444u);

    LaneVec held_a = random_lane_vec(rng);
    LaneVec held_b = random_lane_vec(rng);
    write_at(dut, 1, 3, 0xFFFFFFFFu, held_a);
    write_at(dut, 1, 4, 0xFFFFFFFFu, held_b);

    REQUIRE(read_a(dut, 1, 3) == held_a);
    REQUIRE(read_b(dut, 1, 4) == held_b);

    // Nothing but an accepted read on the given port may move its output:
    // not a changing (but unlatched) raddr/rwarp, not writes elsewhere, and
    // not even a write that rewrites the very address whose value is held.
    for (int i = 0; i < 30; i++) {
        idle(dut);
        // Wiggle the address inputs with the enables low -- this must have
        // no effect since the RAM never latches an address without ren.
        dut.rd_warp_a = static_cast<uint8_t>(rng.below(kNumWarps));
        dut.rd_reg_a = static_cast<uint8_t>(rng.below(kNumRegs));
        dut.rd_warp_b = static_cast<uint8_t>(rng.below(kNumWarps));
        dut.rd_reg_b = static_cast<uint8_t>(rng.below(kNumRegs));
        dut.wr_en = 1;
        dut.wr_warp = 1;
        dut.wr_reg = (i % 2 == 0) ? 3 : static_cast<uint8_t>(1 + rng.below(kNumRegs - 1));
        dut.wr_mask = 0xFFFFFFFFu;
        LaneVec scribble = random_lane_vec(rng);
        set_wide(dut.wr_data, scribble);
        tick(dut);
        INFO("hold cycle " << i);
        REQUIRE(get_wide(dut.rd_data_a_q) == held_a);
        REQUIRE(get_wide(dut.rd_data_b_q) == held_b);
    }
    idle(dut);

    // The held value is stale on purpose: {1,3} was rewritten above, and
    // only the next accepted read observes the new contents.
    LaneVec after = read_a(dut, 1, 3);
    REQUIRE_FALSE(after == held_a);
}

TEST_CASE("GprfFile: randomized warp/register addressing isolation",
          "[rtl][gprf]") {
    Vgprf_file dut{};
    idle(dut);
    Reference ref;
    Rng rng(seed() ^ 0x5555u);

    // ~2000 iterations of random legal traffic: masked writes and reads on
    // both ports, every read checked against the independent reference.
    // Legality: a read and a write never target the same {warp, reg} in the
    // same cycle (the driver enforces this, not the DUT).
    for (int iter = 0; iter < 2000; iter++) {
        idle(dut);

        const bool do_write = rng.below(4) != 0;  // writes common, not universal
        const int w_warp = static_cast<int>(rng.below(kNumWarps));
        const int w_reg = 1 + static_cast<int>(rng.below(kNumRegs - 1));
        LaneVec w_data = random_lane_vec(rng);
        const uint32_t w_mask = rng.next();

        // Draw read A/B addresses that avoid colliding with this cycle's
        // write address (retry a handful of times; the space is large
        // enough that this always succeeds quickly).
        int a_warp = 0, a_reg = 0, b_warp = 0, b_reg = 0;
        bool en_a = rng.below(5) != 0;  // read A active most iterations
        bool en_b = rng.below(5) != 0;
        for (int tries = 0; tries < 8; tries++) {
            a_warp = static_cast<int>(rng.below(kNumWarps));
            a_reg = static_cast<int>(rng.below(kNumRegs));
            if (!(do_write && a_warp == w_warp && a_reg == w_reg)) break;
        }
        for (int tries = 0; tries < 8; tries++) {
            b_warp = static_cast<int>(rng.below(kNumWarps));
            b_reg = static_cast<int>(rng.below(kNumRegs));
            if (!(do_write && b_warp == w_warp && b_reg == w_reg)) break;
        }
        // If the retry loop still landed on the write address (vanishingly
        // rare), just disable that port for this cycle rather than risk an
        // illegal collision.
        if (do_write && a_warp == w_warp && a_reg == w_reg) en_a = false;
        if (do_write && b_warp == w_warp && b_reg == w_reg) en_b = false;

        LaneVec expect_a = ref.read(a_warp, a_reg);
        LaneVec expect_b = ref.read(b_warp, b_reg);

        dut.wr_en = do_write ? 1 : 0;
        dut.wr_warp = static_cast<uint8_t>(w_warp);
        dut.wr_reg = static_cast<uint8_t>(w_reg);
        dut.wr_mask = w_mask;
        set_wide(dut.wr_data, w_data);

        dut.rd_en_a = en_a ? 1 : 0;
        dut.rd_warp_a = static_cast<uint8_t>(a_warp);
        dut.rd_reg_a = static_cast<uint8_t>(a_reg);
        dut.rd_en_b = en_b ? 1 : 0;
        dut.rd_warp_b = static_cast<uint8_t>(b_warp);
        dut.rd_reg_b = static_cast<uint8_t>(b_reg);

        tick(dut);

        if (do_write) ref.write(w_warp, w_reg, w_mask, w_data);

        if (en_a) {
            INFO("iter " << iter << " port A warp " << a_warp << " reg " << a_reg);
            REQUIRE(get_wide(dut.rd_data_a_q) == expect_a);
        }
        if (en_b) {
            INFO("iter " << iter << " port B warp " << b_warp << " reg " << b_reg);
            REQUIRE(get_wide(dut.rd_data_b_q) == expect_b);
        }
    }
    idle(dut);
}
