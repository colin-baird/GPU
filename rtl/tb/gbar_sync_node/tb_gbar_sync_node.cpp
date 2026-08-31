// Smoke TB for gbar_sync_node, the spec 4.9.1 grid-barrier join.
//
// SMOKE COVERAGE ONLY (rtl/CLAUDE.md's settle-first rule: the grid-barrier
// plane and this node are inside their exploration window). The expectations
// below are hand-derived from spec 4.9.1 and the module's own header -- never
// from the DUT and never from the simulator -- and they cover the four claims
// the composition rests on:
//
//   1. Release fires only when every SM is ready-or-DONE, and only when at
//      least one is genuinely READY: a machine whose SMs have all retired has
//      no epoch boundary to cross and must not pulse. DONE is spec 6.5's
//      residency AND drain, not bare residency -- a retired SM whose stores
//      have not landed must still hold the grid.
//   2. The pulse is ONE cycle, and exactly one per epoch however long the
//      registered readies linger behind it.
//   3. Re-arm requires each SM's ready to have been observed low SINCE the
//      fire, recorded per SM -- so two SMs whose not-ready windows never
//      overlap still re-arm the node.
//   4. Reset leaves the node armed with no release standing.
//
// The full ladder (directed L1 + SVA on the enumerated contract points, L2
// replay, L3 lockstep against the sim's epoch rotation) is owed at settle.
#include "catch.hpp"

#include "Vgbar_sync_node.h"
#include "verilated.h"

#include <cstdint>
#include <vector>

namespace {

constexpr int kNumSms = 2;
constexpr uint32_t kAllSms = (1u << kNumSms) - 1u;

// One cycle with the inputs already driven; returns the release the node
// presents DURING that cycle (its output is registered, so it is the value
// committed at the previous edge).
uint32_t step(Vgbar_sync_node& dut, uint32_t ready, uint32_t inactive,
              uint32_t drained) {
    dut.sm_ready_q = ready;
    dut.sm_inactive = inactive;
    dut.sm_drained_q = drained;
    dut.eval();
    const uint32_t rel = dut.release_q;
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
    return rel;
}

void reset(Vgbar_sync_node& dut) {
    dut.clk = 0;
    dut.rst_n = 0;
    dut.sm_ready_q = 0;
    dut.sm_inactive = 0;
    dut.sm_drained_q = 0;
    dut.eval();
    for (int i = 0; i < 4; i++) step(dut, 0, 0, 0);
    dut.rst_n = 1;
    dut.eval();
}

// Drive a fixed plane triple for `n` cycles and count the release pulses. The
// drain plane defaults to all-SMs-drained, which is the posture every scenario
// except the retired-but-undrained one wants: a drain that is never asserted
// would make every retired arm false and mask the property under test.
int run_and_count(Vgbar_sync_node& dut, int n, uint32_t ready,
                  uint32_t inactive, uint32_t drained = kAllSms) {
    int pulses = 0;
    for (int i = 0; i < n; i++) {
        if (step(dut, ready, inactive, drained) != 0) pulses++;
    }
    return pulses;
}

}  // namespace

TEST_CASE("GbarSyncNode: reset leaves the node armed and silent",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // Nothing ready: no pulse, however long we wait.
    REQUIRE(run_and_count(dut, 16, 0, 0) == 0);
    // The very first all-ready window still fires, which is what "armed out of
    // reset" means.
    REQUIRE(run_and_count(dut, 8, kAllSms, 0) == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: a partial join never releases", "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // SM 0 parked, SM 1 neither ready nor retired -- spec 4.9.1's deadlock
    // case, which is a program contract and must simply hang.
    REQUIRE(run_and_count(dut, 32, 0x1u, 0) == 0);
    dut.final();
}

TEST_CASE("GbarSyncNode: an all-retired machine never releases",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // Every SM has left the join. `&(ready | inactive)` holds, but nobody is
    // parked, so there is no epoch boundary and no pulse.
    REQUIRE(run_and_count(dut, 32, 0, kAllSms) == 0);
    // One SM coming back as parked with the other still retired DOES release:
    // the barrier never waits on an SM that finished the kernel.
    REQUIRE(run_and_count(dut, 8, 0x1u, 0x2u) == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: exactly one pulse per epoch while ready lingers",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // The real SM keeps presenting ready for several cycles after the grant
    // (the release has to travel there, clear the plane, and travel back).
    // A level-AND would fire on every one of them.
    REQUIRE(run_and_count(dut, 24, kAllSms, 0) == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: the release pulse is one cycle wide",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    int high_run = 0;
    int seen = 0;
    for (int i = 0; i < 16; i++) {
        if (step(dut, kAllSms, 0, kAllSms) != 0) {
            seen++;
            high_run++;
        } else if (high_run != 0) {
            break;
        }
    }
    REQUIRE(seen == 1);
    REQUIRE(high_run == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: re-arm needs every SM's ready seen low",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    REQUIRE(run_and_count(dut, 8, kAllSms, 0) == 1);

    // Only SM 0's ready falls. The join is unarmed until SM 1's does too, so
    // SM 0 re-arriving at the next barrier must not produce a second pulse.
    REQUIRE(run_and_count(dut, 8, 0x2u, 0) == 0);
    REQUIRE(run_and_count(dut, 8, kAllSms, 0) == 0);

    // Now SM 1's falls -- on a cycle SM 0 is ALREADY ready again, so the two
    // not-ready windows never overlap. The per-SM sticky record is what makes
    // this re-arm.
    REQUIRE(run_and_count(dut, 4, 0x1u, 0) == 0);
    REQUIRE(run_and_count(dut, 8, kAllSms, 0) == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: a retired SM is cleared at the fire itself",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // SM 1 retires and will never present ready again. The node must still
    // re-arm on SM 0's low alone -- waiting for a low from an SM that is
    // already low forever would deadlock the next epoch.
    REQUIRE(run_and_count(dut, 8, 0x1u, 0x2u) == 1);
    REQUIRE(run_and_count(dut, 4, 0x0u, 0x2u) == 0);
    REQUIRE(run_and_count(dut, 8, 0x1u, 0x2u) == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: successive epochs each release once",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // Three epochs, each a ready window separated by the one-cycle low the
    // SM-side plane guarantees. The narrowest legal gap is what the sync
    // node's re-arm argument rests on.
    for (int epoch = 0; epoch < 3; epoch++) {
        REQUIRE(run_and_count(dut, 8, kAllSms, 0) == 1);
        REQUIRE(run_and_count(dut, 1, 0, 0) == 0);
    }
    dut.final();
}

TEST_CASE("GbarSyncNode: a retired SM holds the grid until it has drained",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // SM 1 has retired (`all_inactive` rises at the ECALL's DISPATCH) but its
    // last stores are still in flight, so its drain bit is low. SM 0 is parked
    // and ready. Releasing here would let SM 0 read past the barrier before
    // SM 1's bytes reached memory -- the exact guarantee the barrier gives --
    // so the node must wait.
    REQUIRE(run_and_count(dut, 32, /*ready=*/0x1u, /*inactive=*/0x2u,
                          /*drained=*/0x1u) == 0);

    // SM 1's transport goes quiet: its retired arm completes and the join
    // fires, exactly once.
    REQUIRE(run_and_count(dut, 16, 0x1u, 0x2u, kAllSms) == 1);

    // And the re-arm is unaffected: the retired SM's ready is low forever, so
    // it was recorded cleared at the fire itself and only SM 0's low is
    // awaited.
    REQUIRE(run_and_count(dut, 4, 0x0u, 0x2u, kAllSms) == 0);
    REQUIRE(run_and_count(dut, 8, 0x1u, 0x2u, kAllSms) == 1);
    dut.final();
}

TEST_CASE("GbarSyncNode: an undrained retired SM cannot fire alone",
          "[rtl][core][gbar]") {
    Vgbar_sync_node dut;
    reset(dut);
    // Both SMs retired, neither drained, then both drained: no SM is parked in
    // either case, so there is no epoch boundary and no pulse. The drain plane
    // must not become a second way to satisfy `|ready`.
    REQUIRE(run_and_count(dut, 16, 0x0u, kAllSms, 0x0u) == 0);
    REQUIRE(run_and_count(dut, 16, 0x0u, kAllSms, kAllSms) == 0);
    dut.final();
}
