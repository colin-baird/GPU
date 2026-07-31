// The L1 mutation gate's driver: the SAME scenario suite tb_tensor_stage.cpp
// runs, pointed at the deliberately broken copies in
// tb/tensor_stage/mutants/tensor_stage_mut.sv.
//
// Each mutation arm is registered as an expect-fail CTest naming the scenario
// that must catch it (rtl/CMakeLists.txt); the no-define build of the same file
// is registered as an ordinary passing test, which is what says a failure is
// the injected defect rather than drift between the copy and the unit.
//
// One parameterization only — the shipped defaults. A mutation that a second
// parameterization would catch and the defaults would not is a mutation aimed
// at the wrong clause.
#include "tb_tensor_stage_common.h"

#include "Vtensor_stage_mut.h"

namespace {

using namespace tensor_stage_tb;

Params defaults() {
    Params p;
    p.slots = 2;
    p.admit_depth = 8;
    p.a_reuse = 1;
    return p;
}

}  // namespace

TEST_CASE("TensorStage: reset leaves the streamer idle and unowned (mutant)",
          "[rtl][tensor][stage]") {
    scenario_reset<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: a cold fill walks B then A ascending (mutant)",
          "[rtl][tensor][stage]") {
    scenario_fill_read_order_cold<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: a reuse fill is the B phase alone (mutant)",
          "[rtl][tensor][stage]") {
    scenario_fill_read_order_reuse<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: the start gate opens at fill start plus fetch cycles "
          "(mutant)", "[rtl][tensor][stage]") {
    scenario_start_gate<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: read-out undoes the intra-tile row swizzle (mutant)",
          "[rtl][tensor][stage]") {
    scenario_unpermutation<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: a landing bank row is forwarded to the read-out "
          "(mutant)", "[rtl][tensor][stage]") {
    scenario_rdw_bypass<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: a TMEMLD burst never overlaps a fill (mutant)",
          "[rtl][tensor][stage]") {
    scenario_tmemld_non_overlap<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: the read-port grant is held for a fill and released "
          "between (mutant)", "[rtl][tensor][stage]") {
    scenario_row21a<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: each op class is taken when its contract says (mutant)",
          "[rtl][tensor][stage]") {
    scenario_taken_when<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: a reuse hit serves the resident activation tile "
          "(mutant)", "[rtl][tensor][stage]") {
    scenario_a_store_round_robin<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: a frozen data return keeps its capture pending "
          "(mutant)", "[rtl][tensor][stage]") {
    scenario_freeze_data_return<Vtensor_stage_mut>(defaults());
}
TEST_CASE("TensorStage: mixed traffic under backpressure and freezes (mutant)",
          "[rtl][tensor][stage]") {
    Coverage cov;
    scenario_soak<Vtensor_stage_mut>(defaults(), 0x5A6E0000u, 60, 20, 25, 70, 0,
                                     0, &cov);
    scenario_soak<Vtensor_stage_mut>(defaults(), 0x5A6E00AAu, 60, 5, 45, 35, 20,
                                     20, &cov);
    REQUIRE(cov.fills > 0);
    REQUIRE(cov.frozen > 0);
}
