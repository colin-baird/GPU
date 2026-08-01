// The L1 mutation gate's driver: the SAME scenario suite tb_smem_unit.cpp runs,
// pointed at the deliberately broken copies in
// tb/smem_unit/mutants/smem_unit_mut.sv.
//
// Each mutation arm is registered as an expect-fail CTest naming the scenario
// that must catch it (rtl/CMakeLists.txt); the no-define build of this same
// file is registered as an ordinary passing test, which is what says a failure
// is the injected defect rather than drift between the copy and the unit.
//
// The model-vs-simulator gate is deliberately absent here: it exercises no DUT,
// so it would pass against every mutant and dilute the arms it shares a binary
// with.
#include "catch.hpp"

#include "tb_smem_unit_common.h"

#include "Vsmem_unit_mut.h"
#include "verilated.h"

#include <memory>

namespace {

using namespace smem_unit_tb;

}  // namespace

TEST_CASE("SmemUnit: reset leaves every edge idle (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_reset_idle(*dut);
}

TEST_CASE("SmemUnit: a SHST occupies the unit for 1 + d cycles (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_store_occupancy(*dut);
}

TEST_CASE("SmemUnit: a SHLD result first reads high at t+d+2 (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_load_schedule(*dut);
}

TEST_CASE("SmemUnit: the occupancy is 1 + d at every degree (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_degree_sweep(*dut);
}

TEST_CASE("SmemUnit: a successor pops on the first free cycle (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_successor_spacing(*dut);
}

TEST_CASE("SmemUnit: a held grant blocks its head and everything behind it "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_pop_gates(*dut);
}

TEST_CASE("SmemUnit: a same-cycle acquire wins the pop race (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_acquire_race(*dut);
}

TEST_CASE("SmemUnit: the port predicates are committed state (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_committed_outputs(*dut);
}

TEST_CASE("SmemUnit: a drained result is held until the arbiter takes it "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_loser_holds(*dut);
}

TEST_CASE("SmemUnit: an x0 SHLD completes with no writeback (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_x0_load(*dut);
}

TEST_CASE("SmemUnit: out-of-range lanes read zero and drop their stores "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_out_of_range(*dut);
}

TEST_CASE("SmemUnit: the highest merged lane wins a duplicate-word SHST "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_duplicate_word_store(*dut);
}

TEST_CASE("SmemUnit: the stream read port is a one-cycle passthrough (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_streamer_passthrough(*dut);
}

TEST_CASE("SmemUnit: an engine row write is mask-selective and concurrent "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_engine_write(*dut);
}

TEST_CASE("SmemUnit: broadcast lanes share a word and inactive lanes read zero "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_broadcast_and_inactive(*dut);
}

TEST_CASE("SmemUnit: the store path quiescent window is exact (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_quiescent_windows(*dut);
}

TEST_CASE("SmemUnit: a write racing a read of the same row still lands "
          "(mutant)", "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_rdw_write_lands(*dut);
}

TEST_CASE("SmemUnit: a misaligned lane maps to its containing word (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_misaligned(*dut);
}

TEST_CASE("SmemUnit: the drain advances with every producer silent (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_freeze_exemption(*dut);
}

TEST_CASE("SmemUnit: the decoupling FIFO neither loses nor reorders (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    scenario_fifo_capacity(*dut);
}

TEST_CASE("SmemUnit: randomized traffic on all four edges (mutant)",
          "[rtl][smem][unit]") {
    auto dut = std::make_unique<Vsmem_unit_mut>();
    Coverage cov;
    scenario_soak(*dut, 0x51E31A77u, 300, &cov);
    REQUIRE(cov.conflicts > 0u);
    REQUIRE(cov.broadcasts > 0u);
}
