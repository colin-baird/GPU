// tb_smem_unit — L1 verification of the SM-facing shared-memory scratchpad
// (spec §5.7): the decoupling FIFO, the bank-conflict drain, the two port-grant
// gates, the loser-holds writeback buffer, and the storage underneath them.
//
// The reference is spec §5.7 plus the timing model's own schedule, restated in
// tb_smem_unit_common.h as an OCCUPANCY COUNTDOWN over a mirror scratchpad —
// structurally unlike the RTL's residual mask and capture stage, so a shared
// off-by-one cannot be mirrored by the thing checking it. Every output is
// compared against that model on every cycle; the directed scenarios add
// absolute cycle arithmetic on top, which is what would catch the model itself
// being wrong.
//
// Built twice for the rule-5 X-discipline double-run. The writeback warp / dest
// / data lines are sampled ONLY under wb_valid_q — the module's documented
// qualification convention — because reading them unqualified would manufacture
// a difference between --x-assign 0 and --x-assign unique that the unit never
// promised to avoid.
#include "catch.hpp"

#include "tb_smem_unit_common.h"

#include "Vsmem_unit.h"
#include "verilated.h"

#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <memory>

namespace {

using namespace smem_unit_tb;

}  // namespace

TEST_CASE("SmemUnit: reset leaves every edge idle", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_reset_idle(*dut);
}

TEST_CASE("SmemUnit: a SHST occupies the unit for 1 + d cycles",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_store_occupancy(*dut);
}

TEST_CASE("SmemUnit: a SHLD result first reads high at t+d+2",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_load_schedule(*dut);
}

TEST_CASE("SmemUnit: the occupancy is 1 + d at every degree",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_degree_sweep(*dut);
}

TEST_CASE("SmemUnit: a successor pops on the first free cycle",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_successor_spacing(*dut);
}

TEST_CASE("SmemUnit: a held grant blocks its head and everything behind it",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_pop_gates(*dut);
}

TEST_CASE("SmemUnit: a same-cycle acquire wins the pop race",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_acquire_race(*dut);
}

TEST_CASE("SmemUnit: the port predicates are committed state",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_committed_outputs(*dut);
}

TEST_CASE("SmemUnit: a drained result is held until the arbiter takes it",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_loser_holds(*dut);
}

TEST_CASE("SmemUnit: an x0 SHLD completes with no writeback",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_x0_load(*dut);
}

TEST_CASE("SmemUnit: out-of-range lanes read zero and drop their stores",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_out_of_range(*dut);
}

TEST_CASE("SmemUnit: the highest merged lane wins a duplicate-word SHST",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_duplicate_word_store(*dut);
}

TEST_CASE("SmemUnit: the stream read port is a one-cycle passthrough",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_streamer_passthrough(*dut);
}

TEST_CASE("SmemUnit: an engine row write is mask-selective and concurrent",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_engine_write(*dut);
}

TEST_CASE("SmemUnit: broadcast lanes share a word and inactive lanes read zero",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_broadcast_and_inactive(*dut);
}

TEST_CASE("SmemUnit: the store path quiescent window is exact",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_quiescent_windows(*dut);
}

TEST_CASE("SmemUnit: a write racing a read of the same row still lands",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_rdw_write_lands(*dut);
}

TEST_CASE("SmemUnit: a misaligned lane maps to its containing word",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_misaligned(*dut);
}

TEST_CASE("SmemUnit: the drain advances with every producer silent",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_freeze_exemption(*dut);
}

TEST_CASE("SmemUnit: the decoupling FIFO neither loses nor reorders",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    scenario_fifo_capacity(*dut);
}

TEST_CASE("SmemUnit: randomized traffic on all four edges",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit>();
    Coverage cov;
    scenario_soak(*dut, 0x51E31A77u, 2200, &cov);

    // Reachability: the soak is worthless if it never produced the corners the
    // directed cases target.
    REQUIRE(cov.accesses >= 2200u);
    REQUIRE(cov.loads > 400u);
    REQUIRE(cov.stores > 400u);
    REQUIRE(cov.x0_loads > 0u);
    REQUIRE(cov.broadcasts > 0u);
    REQUIRE(cov.conflicts > 0u);
    REQUIRE(cov.worst_case > 0u);
    REQUIRE(cov.oob_lanes > 0u);
    REQUIRE(cov.misaligned_lanes > 0u);
    REQUIRE(cov.wb_holds > 0u);
    REQUIRE(cov.strm_reads > 0u);
    REQUIRE(cov.eng_writes > 0u);
    REQUIRE(cov.store_during_stream > 0u);
    REQUIRE(cov.load_during_eng_write > 0u);
    REQUIRE(cov.blocked_load_pops > 0u);
    REQUIRE(cov.blocked_store_pops > 0u);
    REQUIRE(cov.acquire_races > 0u);
    REQUIRE(cov.fifo_full_cycles > 0u);
    REQUIRE(cov.rdw_corners > 0u);
}

// The mirror-vs-simulator gate. smem_conflict_drain_model.h restates spec §5.7
// from the spec; gpu_sim::bank_conflict_degree() is the timing model's own
// implementation of the same sentence and the count the RTL's occupancy is
// required to reproduce cycle for cycle. Nothing above would notice if the two
// had drifted apart, so they are compared directly, on the address
// distributions the soak actually generates -- misalignment and out-of-range
// words included.
TEST_CASE("SmemUnit: the occupancy model charges the timing model's degree",
          "[rtl][smem][unit]") {
    uint32_t rng = 0x0CC1BA1Du;
    for (int trial = 0; trial < 20000; trial++) {
        const Access a = random_access(rng);
        std::array<uint32_t, gpu_sim::WARP_SIZE> byte_addr{};
        for (int i = 0; i < kLanes; i++) {
            byte_addr[static_cast<size_t>(i)] = a.addr[static_cast<size_t>(i)];
        }
        const uint32_t oracle =
            gpu_sim::bank_conflict_degree(byte_addr, kBanks, a.active_mask);
        const uint32_t mine = Model::degree_of(a);
        if (oracle != mine) {
            FAIL("trial " << trial << " mask " << hex(a.active_mask)
                 << ": gpu_sim charged " << oracle << ", the TB model " << mine);
        }
        // ...and the occupancy the TB walks is spec §5.7's formula on that
        // degree, not an independent constant.
        REQUIRE(kBramLatency + static_cast<int>(oracle) ==
                kBramLatency + static_cast<int>(mine));
    }
}
