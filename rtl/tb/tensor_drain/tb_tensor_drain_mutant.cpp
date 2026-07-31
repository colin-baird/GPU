// The L1 mutation gate's driver: the SAME scenario suite tb_tensor_drain.cpp
// runs, pointed at the deliberately broken copies in
// tb/tensor_drain/mutants/tensor_drain_mut.sv.
//
// Each mutation arm is registered as an expect-fail CTest naming the scenario
// that must catch it (rtl/CMakeLists.txt); the no-define build of the same file
// is registered as an ordinary passing test, which is what says a failure is the
// injected defect rather than drift between the copy and the unit.
//
// One parameterization only -- the shipped default. A mutation that a second
// parameterization would catch and the default would not is a mutation aimed at
// the wrong clause.
#include "tb_tensor_drain_common.h"

#include "Vtensor_drain_mut.h"

namespace {

using namespace tensor_drain_tb;

Params defaults() {
    Params p;
    p.desc_depth = 8;
    return p;
}

}  // namespace

TEST_CASE("TensorDrain: reset leaves the tracker idle (mutant)",
          "[rtl][tensor][drain]") {
    scenario_reset<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a tile's accumulate walk lands one row per cycle "
          "(mutant)", "[rtl][tensor][drain]") {
    scenario_tmma_walk<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: back-to-back tiles' accumulate runs abut (mutant)",
          "[rtl][tensor][drain]") {
    scenario_back_to_back<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a sweep past the row port folds onto ROW_OOB (mutant)",
          "[rtl][tensor][drain]") {
    scenario_row_sweep_clamp<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a folded sweep never aliases onto a live row (mutant)",
          "[rtl][tensor][drain]") {
    scenario_sweep_never_aliases<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a TMEMZ drives the overwrite port on its completion "
          "cycle (mutant)", "[rtl][tensor][drain]") {
    scenario_tmemz_write<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a TMEMLD drives the burst payload selector (mutant)",
          "[rtl][tensor][drain]") {
    scenario_tmemld_write<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a zero-lead move is served off its own descriptor "
          "(mutant)", "[rtl][tensor][drain]") {
    scenario_bypass_move<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: completions are serialized in arrival order (mutant)",
          "[rtl][tensor][drain]") {
    scenario_done_order<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: the parity status holds one parity for at most two "
          "cycles (mutant)", "[rtl][tensor][drain]") {
    scenario_parity_seam<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: the parity status is clamp-blind (mutant)",
          "[rtl][tensor][drain]") {
    scenario_parity_clamp_blind<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: a frozen cycle is not a cycle (mutant)",
          "[rtl][tensor][drain]") {
    scenario_freeze_walk<Vtensor_drain_mut>(defaults());
}
TEST_CASE("TensorDrain: mixed op classes across the fold boundary under "
          "freezes (mutant)", "[rtl][tensor][drain]") {
    Coverage cov;
    scenario_soak<Vtensor_drain_mut>(defaults(), 0x7D410000u, 20, 0, &cov);
    scenario_soak<Vtensor_drain_mut>(defaults(), 0x7D4100AAu, 20, 25, &cov);
    REQUIRE(cov.tmma_runs > 0);
    REQUIRE(cov.frozen > 0);
}
