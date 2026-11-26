// The L1 mutation gate's driver: the scenario suite tb_tensor_array.cpp runs, pointed at
// the deliberately broken copies in tb/tensor_array/mutants/ (tensor_array_mut over
// tensor_dpu_mut). Each arm is an expect-fail CTest naming the scenario that must catch
// it (rtl/cmake/tensor_smem.cmake); the no-define build of this file is an ordinary
// passing test, which is what says a failure is the injected defect rather than drift.
// One parameter shape only, the shipped default.
#include "tb_tensor_array_common.h"

#include "Vtensor_array_mut.h"

TENSOR_ARRAY_STALL_REPLICAS(Vtensor_array_mut);

using namespace tensor_array_tb;

namespace {
using Mut = Vtensor_array_mut;
}  // namespace

TEST_CASE("TensorArray: a reset mid-run empties the pipe and restarts at row 0 (mutant)",
          "[rtl][tensor]") {
    scenario_reset_mid_run<Mut, 2>(0xA6);
}
TEST_CASE("TensorArray: rows land at exactly beat plus L and never earlier (mutant)",
          "[rtl][tensor]") {
    scenario_latency_from_idle<Mut, 2>(1);
}
TEST_CASE("TensorArray: back-to-back tiles on rotating slots sustain the cadence (mutant)",
          "[rtl][tensor]") {
    scenario_back_to_back_rotating<Mut, 2>(2);
}
TEST_CASE("TensorArray: tiles from one slot keep the other planes out (mutant)",
          "[rtl][tensor]") {
    scenario_one_slot<Mut, 2>(7);
}
TEST_CASE("TensorArray: abutting runs repeat and change slots (mutant)", "[rtl][tensor]") {
    scenario_slot_patterns<Mut, 2>(9);
}
TEST_CASE("TensorArray: gapped runs re-anchor the commit per tile (mutant)",
          "[rtl][tensor]") {
    scenario_gapped<Mut, 2>(3);
}
TEST_CASE("TensorArray: signed extremes match the reference (mutant)", "[rtl][tensor]") {
    scenario_signed_extremes<Mut, 2>(4);
}
TEST_CASE("TensorArray: lane j of row i sums row i of A against column j of B (mutant)",
          "[rtl][tensor]") {
    scenario_orientation<Mut, 2>(10);
}
TEST_CASE("TensorArray: an abutting seam never mixes two tiles' weights (mutant)",
          "[rtl][tensor]") {
    scenario_seam_isolation<Mut, 2>(11);
}
TEST_CASE("TensorArray: randomized tiles slots and schedules match the reference (mutant)",
          "[rtl][tensor]") {
    scenario_random<Mut, 2>(env_seed(0xF00D), 200);
}
TEST_CASE("TensorArray: stall storms freeze the unit in lockstep (mutant)",
          "[rtl][tensor]") {
    scenario_stall_storm<Mut, 2>(6);
}
TEST_CASE("TensorArray: freezes on commit cycles and tile boundaries (mutant)",
          "[rtl][tensor]") {
    scenario_boundary_freezes<Mut, 2>(8);
}
TEST_CASE("TensorArray: a frozen commit cycle moves both captures to one edge (mutant)",
          "[rtl][tensor]") {
    scenario_frozen_commit<Mut, 2>(12);
}
TEST_CASE("TensorArray: a freeze at any phase neither loses nor duplicates a row (mutant)",
          "[rtl][tensor]") {
    scenario_freeze_phase_sweep<Mut, 2>(13);
}
