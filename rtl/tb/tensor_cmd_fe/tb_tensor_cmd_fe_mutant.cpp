// tb_tensor_cmd_fe_mutant — the L1 suite run against one deliberately broken
// copy of the unit (tb/tensor_cmd_fe/mutants/tensor_cmd_fe_mut.sv), selected at
// build time by that file's mutation define.
//
// The scenarios are the SAME ones tb_tensor_cmd_fe.cpp runs against the real
// unit, unmodified: what is under test here is the suite's ability to catch a
// wrong implementation, so a mutant-specific scenario would prove nothing.
// Each mutation's CTest runs exactly the scenario that must catch it and
// requires a Catch2 assertion failure (tb/tensor_cmd_fe/expect_tb_failure.sh).
//
// No SVA is bound into these builds. A bound driver assumption or property
// would abort the process on its own terms, and the question here is whether
// the SCENARIO catches the defect.
#include "tb_tensor_cmd_fe_common.h"

#include "Vtensor_cmd_fe_mut.h"

namespace {

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * tensor_cmd_fe_tb::soak_scale());
}

}  // namespace

TEST_CASE("TensorCmdFe: completions leave in arrival order (mutant)",
          "[rtl][tensor][cmdfe][mutant]") {
    tensor_cmd_fe_tb::scenario_in_order_completion<Vtensor_cmd_fe_mut>(128, 8);
}

TEST_CASE("TensorCmdFe: a frozen cycle neither accepts nor retires "
          "(mutant)", "[rtl][tensor][cmdfe][mutant]") {
    tensor_cmd_fe_tb::scenario_freeze<Vtensor_cmd_fe_mut>(128, 8);
}

TEST_CASE("TensorCmdFe: occupancy accessors span both queues (mutant)",
          "[rtl][tensor][cmdfe][mutant]") {
    tensor_cmd_fe_tb::scenario_occupancy<Vtensor_cmd_fe_mut>(128, 8);
}

TEST_CASE("TensorCmdFe: no loss, no duplication, in order under a random storm "
          "(mutant)", "[rtl][tensor][cmdfe][mutant]") {
    tensor_cmd_fe_tb::Coverage cov;
    tensor_cmd_fe_tb::scenario_soak<Vtensor_cmd_fe_mut>(
        128, 8, tensor_cmd_fe_tb::seed_from_env(0xC0FFEEu), 70, 70, 70, 15,
        soak_ops(20000), &cov);
}
