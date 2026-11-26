// The L1 mutation gate's driver: the SAME scenario suite tb_tensor_seq.cpp
// runs, pointed at the deliberately broken copies in
// tb/tensor_seq/mutants/tensor_seq_mut.sv.
//
// Each mutation arm is registered as an expect-fail CTest naming the scenario
// that must catch it (rtl/cmake/tensor_smem.cmake); the no-define build of the
// same file is registered as an ordinary passing test, which is what says a
// failure is the injected defect rather than drift between the copy and the
// unit.
//
// One parameterization only -- the shipped default. A mutation that a second
// parameterization would catch and the default would not is a mutation aimed at
// the wrong clause.
#include "tb_tensor_seq_common.h"

#include "Vtensor_seq_mut.h"

namespace {

using namespace tensor_seq_tb;

Params defaults() { return params_of(2); }

}  // namespace

TEST_CASE("TensorSeq: reset leaves the sequencer idle (mutant)",
          "[rtl][tensor][seq]") {
    scenario_reset<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a tile's beat runs and take hang off its commit (mutant)",
          "[rtl][tensor][seq]") {
    scenario_tmma_from_idle<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: the start gate binds the tile start (mutant)",
          "[rtl][tensor][seq]") {
    scenario_start_gate_binds<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: back-to-back tiles run at exactly the array dimension "
          "(mutant)", "[rtl][tensor][seq]") {
    scenario_back_to_back_cadence<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a TMEMZ executes on the prior completion cycle (mutant)",
          "[rtl][tensor][seq]") {
    scenario_tmemz_after_tmma<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a TMEMLD commits at its start and cannot lead (mutant)",
          "[rtl][tensor][seq]") {
    scenario_tmemld_after_tmma<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a TMEMLD is never taken without the committed grant "
          "(mutant)", "[rtl][tensor][seq]") {
    scenario_tmemld_grant_gate<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: consecutive moves cost one cycle each (mutant)",
          "[rtl][tensor][seq]") {
    scenario_move_to_move<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: the head-visibility clamp delays the commit and not the "
          "start (mutant)", "[rtl][tensor][seq]") {
    scenario_residual_lead_clamp<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a move into an empty pipeline writes at accept plus two "
          "(mutant)", "[rtl][tensor][seq]") {
    scenario_empty_pipeline_move<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a completion and the next descriptor share a cycle "
          "(mutant)", "[rtl][tensor][seq]") {
    scenario_done_desc_collision<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: an interleaved move costs a bubble the cadence does not "
          "(mutant)", "[rtl][tensor][seq]") {
    scenario_move_interleave_bubble<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: the run's slot changes on the next run's first beat and "
          "not before (mutant)", "[rtl][tensor][seq]") {
    scenario_slot_changeover<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a freeze at the slot changeover keeps every beat on its "
          "slot (mutant)", "[rtl][tensor][seq]") {
    scenario_slot_changeover_freeze<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a frozen cycle is not a cycle (mutant)",
          "[rtl][tensor][seq]") {
    scenario_freeze_walk<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: a frozen cycle is not a cycle for a move (mutant)",
          "[rtl][tensor][seq]") {
    scenario_freeze_walk_move<Vtensor_seq_mut>(defaults());
}
TEST_CASE("TensorSeq: mixed op classes under contention and freezes (mutant)",
          "[rtl][tensor][seq]") {
    Coverage cov;
    scenario_soak<Vtensor_seq_mut>(defaults(), 0x7E510000u, 24, 15, 90, 8, 8,
                                   &cov);
    scenario_soak<Vtensor_seq_mut>(defaults(), 0x7E5100AAu, 24, 25, 70, 30, 20,
                                   &cov);
    REQUIRE(cov.tmma_starts > 0);
    REQUIRE(cov.frozen > 0);
}
