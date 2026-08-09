// Same-byte store-collision contract (spec §5.2), written ADVERSARIALLY
// against the spec text rather than against observed model behavior.
//
// The contract under test:
//   - Two or more active lanes of ONE store naming the same BYTE leave that
//     byte's stored value UNDEFINED — it need not equal any colliding lane's
//     value — UNLESS every colliding lane writes the same value for it, in
//     which case that value is stored.
//   - The rule spans the whole warp store, within a beat and across beats
//     alike (`line_port_beat_lanes` = 8 by default, so lanes 0/1 share a beat,
//     lanes 7/8 straddle a beat boundary, and lanes 0/16 are two beats apart).
//   - Lanes writing DIFFERENT bytes — including different bytes of one word —
//     never collide; every such byte lands exactly.
//   - Inactive lanes (§2.6) write nothing and therefore collide with nothing,
//     even though they carry stale addresses and data from before the
//     divergence.
//   - The functional model applies lane writes in ascending lane order (one
//     legal outcome) and faults fatally on a DIFFERING-value collision, naming
//     the PC, warp, byte address, and the colliding lanes and values.
//
// SELF-CHECK on oracle-carrying. The fault cases bind to "the run is abandoned
// AND flat memory is untouched" — a model that merely applied ascending lane
// order (the pre-contract behavior, and a zero-cost stub of the checker) lands
// the higher lane's bytes and returns normally, so every one of them fails.
// The pass cases bind to exact stored bytes, which a checker that
// over-triggered (ignoring the active mask, treating adjacent bytes as
// overlapping, or ignoring the equal-values carve-out) could not satisfy: it
// would abort before any byte landed. The descending-address case exists
// specifically to drive the full checker rather than the cheap ascending
// disjointness screen, so a screen that silently swallowed real collisions
// still has to answer for the no-false-positive direction.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "rv32_encode.h"

#include <array>
#include <stdexcept>
#include <string>

using namespace gpu_sim;

namespace {

// Flat-memory scratch. `COLLIDE_ADDR` is where the deliberate collisions are
// staged; `SPREAD_BASE` is far enough away that the non-participating lanes
// can never alias it.
constexpr uint32_t COLLIDE_ADDR = 1024;
constexpr uint32_t SPREAD_BASE = 2048;

constexpr uint32_t R_BASE = 1;  // rs1 — per-lane effective address
constexpr uint32_t R_DATA = 2;  // rs2 — per-lane store datum



SimConfig make_config() {
    SimConfig c;
    c.num_warps = 1;
    c.start_pc = 0;
    return c;
}

// One store's per-lane operands. Every lane starts on its own private word in
// the spread region; a test then overrides only the lanes it wants to collide.
struct LaneOperands {
    std::array<uint32_t, WARP_SIZE> addr{};
    std::array<uint32_t, WARP_SIZE> data{};

    LaneOperands() {
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            addr[lane] = SPREAD_BASE + 4u * lane;
            data[lane] = 0xA0000000u + lane;
        }
    }

    void at(uint32_t lane, uint32_t a, uint32_t d) {
        addr[lane] = a;
        data[lane] = d;
    }
};

// Seed warp 0's operand registers and place `instr` at the given byte PC.
void arm(FunctionalModel& model, const LaneOperands& ops, uint32_t instr,
         uint32_t pc) {
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        model.register_file().write(0, lane, R_BASE, ops.addr[lane]);
        model.register_file().write(0, lane, R_DATA, ops.data[lane]);
    }
    model.instruction_memory().write(pc / 4u, instr);
}

// Executes the armed store and returns the fault diagnostic. Fails the test if
// the store completes — a silently-applied collision is the exact failure this
// suite exists to catch.
std::string collision_fault(FunctionalModel& model, uint32_t pc) {
    try {
        model.execute(0, pc);
    } catch (const std::runtime_error& e) {
        return std::string(e.what());
    }
    FAIL("store with a differing-value same-byte collision did not fault");
    return {};
}

bool mentions(const std::string& msg, const std::string& needle) {
    return msg.find(needle) != std::string::npos;
}

}  // namespace

// ===========================================================================
// Test 1 — a differing-value collision within ONE beat is fatal, and the
// diagnostic names the PC, warp, byte address, colliding lanes and values.
// Lanes 0 and 1 share a beat at the default line_port_beat_lanes = 8.
// ===========================================================================
TEST_CASE("Store collision: same-beat lane pair with differing words is fatal",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(0, COLLIDE_ADDR, 0x11223344u);
    ops.at(1, COLLIDE_ADDR, 0x55667788u);
    arm(model, ops, SW(R_DATA, R_BASE, 0), /*pc=*/8);

    const std::string msg = collision_fault(model, /*pc=*/8);

    REQUIRE(mentions(msg, "Same-byte store collision"));
    REQUIRE(mentions(msg, "warp 0"));
    REQUIRE(mentions(msg, "pc=0x8"));
    REQUIRE(mentions(msg, "lanes 0 and 1"));
    // Byte 0x400 is the first differing byte of the two words (0x44 vs 0x88).
    REQUIRE(mentions(msg, "byte 0x400"));
    REQUIRE(mentions(msg, "0x44"));
    REQUIRE(mentions(msg, "0x88"));

    // The check is hoisted above the lane sweep: no byte of the store landed.
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0u);
    REQUIRE(model.memory().read32(SPREAD_BASE) == 0u);
}

// ===========================================================================
// Test 2 — the rule spans BEATS: lanes 0 and 16 are two beats apart and still
// collide. A per-beat-only check would pass this store.
// ===========================================================================
TEST_CASE("Store collision: cross-beat lane pair with differing words is fatal",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(0, COLLIDE_ADDR, 0x0000BEEFu);
    ops.at(16, COLLIDE_ADDR, 0x0000CAFEu);
    arm(model, ops, SW(R_DATA, R_BASE, 0), /*pc=*/0);

    const std::string msg = collision_fault(model, /*pc=*/0);
    REQUIRE(mentions(msg, "lanes 0 and 16"));
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0u);
}

// ===========================================================================
// Test 3 — the beat BOUNDARY pair (lanes 7 and 8) collides too.
// ===========================================================================
TEST_CASE("Store collision: beat-boundary lane pair with differing words is fatal",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(7, COLLIDE_ADDR, 0x00000001u);
    ops.at(8, COLLIDE_ADDR, 0x00000002u);
    arm(model, ops, SW(R_DATA, R_BASE, 0), /*pc=*/0);

    const std::string msg = collision_fault(model, /*pc=*/0);
    REQUIRE(mentions(msg, "lanes 7 and 8"));
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0u);
}

// ===========================================================================
// Test 4 — SUB-WORD: two lanes storing different bytes to ONE byte address is
// a collision. Byte granularity is the rule's unit, not the word.
// ===========================================================================
TEST_CASE("Store collision: SB lane pair on one byte with differing values is fatal",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    // Byte address COLLIDE_ADDR + 1 — deliberately not the word base, so a
    // word-granular check would still have to see it.
    LaneOperands ops;
    ops.at(3, COLLIDE_ADDR + 1u, 0x0000007Eu);
    ops.at(20, COLLIDE_ADDR + 1u, 0x0000005Au);
    arm(model, ops, SB(R_DATA, R_BASE, 0), /*pc=*/0);

    const std::string msg = collision_fault(model, /*pc=*/0);
    REQUIRE(mentions(msg, "lanes 3 and 20"));
    REQUIRE(mentions(msg, "byte 0x401"));
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0u);
}

// ===========================================================================
// Test 5 — SUB-WORD: a halfword store whose two lanes agree on the LOW byte
// and differ only on the HIGH byte still faults. A check comparing whole
// per-lane data words at a shared base would pass; a check comparing only the
// addressed low byte would too.
// ===========================================================================
TEST_CASE("Store collision: SH lane pair differing only in the high byte is fatal",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(2, COLLIDE_ADDR + 2u, 0x000012ABu);
    ops.at(25, COLLIDE_ADDR + 2u, 0x000034ABu);
    arm(model, ops, SH(R_DATA, R_BASE, 0), /*pc=*/0);

    const std::string msg = collision_fault(model, /*pc=*/0);
    REQUIRE(mentions(msg, "lanes 2 and 25"));
    // The low byte (0xAB) agrees; the fault must name the HIGH byte, 0x403.
    REQUIRE(mentions(msg, "byte 0x403"));
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0u);
}

// ===========================================================================
// Test 6 — the EQUAL-VALUES carve-out: colliding lanes that agree are defined,
// and the agreed value is stored.
// ===========================================================================
TEST_CASE("Store collision: equal-value collisions are defined and store the value",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    // Four lanes, spanning three beats, all naming one word with one value.
    LaneOperands ops;
    for (uint32_t lane : {0u, 5u, 8u, 31u}) ops.at(lane, COLLIDE_ADDR, 0xDEADBEEFu);
    arm(model, ops, SW(R_DATA, R_BASE, 0), /*pc=*/0);

    REQUIRE_NOTHROW(model.execute(0, 0));
    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0xDEADBEEFu);
    // Every non-colliding lane still landed exactly.
    for (uint32_t lane : {1u, 2u, 3u, 4u, 6u, 7u, 30u}) {
        REQUIRE(model.memory().read32(SPREAD_BASE + 4u * lane) ==
                0xA0000000u + lane);
    }
}

// ===========================================================================
// Test 7 — the carve-out at BYTE granularity: two lanes whose data words
// differ in bytes they do NOT store, but agree on the byte they do, collide
// legally. Only the addressed byte is compared.
// ===========================================================================
TEST_CASE("Store collision: SB lanes agreeing on the stored byte are defined",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(4, COLLIDE_ADDR, 0xFFFFFF77u);
    ops.at(19, COLLIDE_ADDR, 0x00000077u);
    arm(model, ops, SB(R_DATA, R_BASE, 0), /*pc=*/0);

    REQUIRE_NOTHROW(model.execute(0, 0));
    REQUIRE(model.memory().read8(COLLIDE_ADDR) == 0x77u);
    // The three neighbouring bytes no lane named are untouched.
    REQUIRE(model.memory().read8(COLLIDE_ADDR + 1u) == 0u);
    REQUIRE(model.memory().read8(COLLIDE_ADDR + 2u) == 0u);
    REQUIRE(model.memory().read8(COLLIDE_ADDR + 3u) == 0u);
}

// ===========================================================================
// Test 8 — DIFFERENT bytes of ONE word are not a collision: four lanes fill
// one word byte by byte and all four land.
// ===========================================================================
TEST_CASE("Store collision: four lanes on four bytes of one word all land",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(0, COLLIDE_ADDR + 0u, 0x000000DEu);
    ops.at(1, COLLIDE_ADDR + 1u, 0x000000ADu);
    ops.at(2, COLLIDE_ADDR + 2u, 0x000000BEu);
    ops.at(3, COLLIDE_ADDR + 3u, 0x000000EFu);
    arm(model, ops, SB(R_DATA, R_BASE, 0), /*pc=*/0);

    REQUIRE_NOTHROW(model.execute(0, 0));
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0xEFBEADDEu);
}

// ===========================================================================
// Test 9 — the same four bytes claimed in DESCENDING lane order. The cheap
// ascending-disjointness screen cannot clear this store, so the full checker
// runs — and must still find no collision. This is the no-false-positive arm.
// ===========================================================================
TEST_CASE("Store collision: descending byte order across lanes is still collision-free",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    // Every lane addresses the spread region in reverse, so no pair of lanes
    // is ascending anywhere in the warp.
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        ops.at(lane, SPREAD_BASE + (WARP_SIZE - 1u - lane), 0x000000C0u + lane);
    }
    arm(model, ops, SB(R_DATA, R_BASE, 0), /*pc=*/0);

    REQUIRE_NOTHROW(model.execute(0, 0));
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(model.memory().read8(SPREAD_BASE + (WARP_SIZE - 1u - lane)) ==
                static_cast<uint8_t>(0xC0u + lane));
    }
}

// ===========================================================================
// Test 10 — halfword granularity: the two halves of one word are different
// bytes, so the two lanes claiming them do not collide.
// ===========================================================================
TEST_CASE("Store collision: SH lanes on the two halves of one word both land",
          "[functional][store][collision]") {
    auto config = make_config();
    FunctionalModel model(config);

    LaneOperands ops;
    ops.at(10, COLLIDE_ADDR + 2u, 0x00001234u);
    ops.at(11, COLLIDE_ADDR + 0u, 0x00005678u);
    arm(model, ops, SH(R_DATA, R_BASE, 0), /*pc=*/0);

    REQUIRE_NOTHROW(model.execute(0, 0));
    REQUIRE(model.memory().read32(COLLIDE_ADDR) == 0x12345678u);
}

// ===========================================================================
// Test 11 — INACTIVE lanes never collide. Under divergence the parked lanes
// keep the base and datum they held before the branch; here all sixteen of
// them hold ONE address with sixteen different data words, which would be a
// 16-way differing-value collision if the mask were ignored. The active lanes
// address the region in DESCENDING order so the full checker runs rather than
// the ascending screen.
// ===========================================================================
TEST_CASE("Store collision: inactive lanes carrying a colliding address never fault",
          "[functional][store][collision][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);

    // 0: x1 = lane_id
    // 4: x2 = 16
    // 8: x3 = lane_id                 (the datum, distinct per lane)
    // 12: x5 = COLLIDE_ADDR           (the STALE base — identical on every lane)
    // 16: SETRPC (target never reached)
    // 20: BLT x1, x2 -> divergent; lanes 0-15 park, active = lanes 16-31
    // 24: x7 = x1 ^ 31                (15..0 as lane runs 16..31)
    // 28: x7 <<= 2
    // 32: x5 = x7 + COLLIDE_ADDR      (descending distinct word per active lane)
    // 36: SW x3, 0(x5)
    model.instruction_memory().write(0, CSRRS(1, isa::CSR_LANE_ID));
    model.instruction_memory().write(1, ADDI(2, 0, 16));
    model.instruction_memory().write(2, ADDI(3, 1, 0));
    model.instruction_memory().write(3, ADDI(5, 0, static_cast<int32_t>(COLLIDE_ADDR)));
    model.instruction_memory().write(4, SETRPC(1000));
    model.instruction_memory().write(5, BLT(1, 2, 1000));
    model.instruction_memory().write(6, XORI(7, 1, 31));
    model.instruction_memory().write(7, SLLI(7, 7, 2));
    model.instruction_memory().write(8, ADDI(5, 7, static_cast<int32_t>(COLLIDE_ADDR)));
    model.instruction_memory().write(9, SW(3, 5, 0));

    for (uint32_t word = 0; word < 9; ++word) {
        REQUIRE_NOTHROW(model.execute(0, word * 4u));
    }
    REQUIRE(model.active_mask(0) == 0xFFFF0000u);  // lanes 16-31 only

    REQUIRE_NOTHROW(model.execute(0, 36));
    REQUIRE_FALSE(model.is_panicked());

    // Each active lane landed its own word; lane 31 owns COLLIDE_ADDR itself,
    // which the sixteen parked lanes would have contended for.
    for (uint32_t lane = 16; lane < WARP_SIZE; ++lane) {
        REQUIRE(model.memory().read32(COLLIDE_ADDR + 4u * (lane ^ 31u)) == lane);
    }
}
