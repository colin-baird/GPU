// The cluster mutation gate's driver: the SAME scenarios tb_tensor_core_cluster.cpp runs,
// pointed at tb/tensor_core_cluster/mutants/tensor_core_cluster_mut.sv. Each arm is an
// expect-fail ctest naming the scenario that must catch it (rtl/cmake/tensor_smem.cmake);
// the no-define build is an ordinary passing test, which is what says a failure is the
// injected defect rather than drift between the copy and the unit. No checker is bound in
// (a property aborting first would hide whether the scenario caught the defect), so every
// kill below is a scenario's own value, schedule or per-cycle monitor check.
#include "Vtensor_core_cluster_mut.h"
#include "Vtensor_core_cluster_mut___024root.h"

#include "tb_tensor_core_cluster_common.h"

template <>
struct rtl_replay::StallReplicas<Vtensor_core_cluster_mut> {
    static constexpr int kBits = rtl_replay::kTensorClusterStallReplicas;
};

namespace tcc_tb {
TCC_DEFINE_PROBE(Vtensor_core_cluster_mut, tensor_core_cluster_mut);
}  // namespace tcc_tb

namespace {
using namespace tcc_tb;
using Dut = Vtensor_core_cluster_mut;
}  // namespace

TEST_CASE("TensorCoreCluster: reset leaves every internal edge idle (mutant)",
          "[rtl][tensor_core_cluster]") {
    scenario_reset<Dut>();
}
TEST_CASE("TensorCoreCluster: a cold TMMA runs the pinned schedule from its fill (mutant)",
          "[rtl][tensor_core_cluster]") {
    scenario_cold_tmma<Dut>();
}
TEST_CASE("TensorCoreCluster: back-to-back tiles run every DIM cycles on alternating slots "
          "(mutant)", "[rtl][tensor_core_cluster]") {
    scenario_back_to_back<Dut>();
}
TEST_CASE("TensorCoreCluster: a freeze around the commit shifts everything by the frozen "
          "count (mutant)", "[rtl][tensor_core_cluster]") {
    scenario_freeze_matrix<Dut>();
}
TEST_CASE("TensorCoreCluster: start-gate-bound tiles commit whole planes at every gap "
          "(mutant)", "[rtl][tensor_core_cluster]") {
    scenario_gap_sweep<Dut>();
}
TEST_CASE("TensorCoreCluster: moves between tiles keep the row phase (mutant)",
          "[rtl][tensor_core_cluster]") {
    scenario_moves_between_tiles<Dut>();
}
TEST_CASE("TensorCoreCluster: a slot is not refilled before its stream ends (mutant)",
          "[rtl][tensor_core_cluster]") {
    scenario_slot_hold<Dut>();
}
TEST_CASE("TensorCoreCluster: clamped rows are presented and dropped in place (mutant)",
          "[rtl][tensor_core_cluster]") {
    scenario_clamped_rows<Dut>();
}
TEST_CASE("TensorCoreCluster: mixed traffic under a freeze storm (mutant)",
          "[rtl][tensor_core_cluster]") {
    scenario_freeze_storm<Dut>();
}
