// The L1 mutation gate's driver: the SAME scenario suite tb_smem_conflict_drain
// .cpp runs, pointed at the deliberately broken copies in
// tb/smem_conflict_drain/mutants/smem_conflict_drain_mut.sv.
//
// Each mutation arm is registered as an expect-fail CTest naming the scenario
// that must catch it (rtl/CMakeLists.txt); the no-define build of the same file
// is registered as an ordinary passing test, which is what says a failure is the
// injected defect rather than drift between the copy and the unit.
//
// The model-vs-simulator gate is deliberately absent here: it exercises no DUT,
// so it would pass against every mutant and dilute the arms it shares a binary
// with.
#include "catch.hpp"

#include "tb_smem_conflict_drain_common.h"

#include "Vsmem_conflict_drain_mut.h"
#include "verilated.h"

namespace {

using namespace smem_drain_tb;

}  // namespace

TEST_CASE("SmemConflictDrain: an empty residual drives nothing (mutant)",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_empty_residual(dut);
}

TEST_CASE("SmemConflictDrain: a stride-1 access retires in one step (mutant)",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_stride1(dut);
}

TEST_CASE("SmemConflictDrain: a fully broadcast access retires in one step "
          "(mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_full_broadcast(dut);
}

TEST_CASE("SmemConflictDrain: a bank's distinct words retire lowest-lane-first "
          "(mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_worst_case_lowest_lane_first(dut);
    scenario_leader_is_lowest_residual_lane(dut);
}

TEST_CASE("SmemConflictDrain: broadcast and conflict compose in one access "
          "(mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_mixed_broadcast_and_conflict(dut);
}

TEST_CASE("SmemConflictDrain: a single active lane retires in one step "
          "(mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_single_active_lane(dut);
}

TEST_CASE("SmemConflictDrain: inactive lanes contribute nothing (mutant)",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_inactive_lanes_are_inert(dut);
}

TEST_CASE("SmemConflictDrain: sparse active masks drain conflict-free (mutant)",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_sparse_masks(dut);
}

TEST_CASE("SmemConflictDrain: out-of-range lanes participate at full word "
          "width (mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_out_of_range_lanes(dut);
}

TEST_CASE("SmemConflictDrain: bank_oob is the elected leader's range verdict "
          "(mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    scenario_bank_oob_is_the_leaders_bit(dut);
}

TEST_CASE("SmemConflictDrain: randomized accesses match the reference drain "
          "(mutant)", "[rtl][smem][drain]") {
    Vsmem_conflict_drain_mut dut;
    Coverage cov;
    scenario_random_sweeps(dut, 0x5E3D0A11u, 500, &cov);
    REQUIRE(cov.broadcast_merges > 0u);
    REQUIRE(cov.deferrals > 0u);
}
