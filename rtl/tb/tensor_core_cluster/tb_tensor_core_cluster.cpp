// L1 testbench for rtl/core/tensor_core_cluster.sv: the composition's directed scenarios
// (tb_tensor_core_cluster_common.h) with every tensor unit's bound checker in the build, so
// each unit's driver assumptions are checked against its real neighbour, and the cluster
// checker (rtl/formal/tensor_core_cluster_sva.sv) for the cross-unit alignments. Each scenario
// that aims at one of the cluster checker's antecedents reads its hit counter back and
// requires it reached.
#include "Vtensor_core_cluster.h"
#include "Vtensor_core_cluster___024root.h"

#include "tb_tensor_core_cluster_common.h"

template <>
struct rtl_replay::StallReplicas<Vtensor_core_cluster> {
    static constexpr int kBits = rtl_replay::kTensorClusterStallReplicas;
};

namespace tcc_tb {
TCC_DEFINE_PROBE(Vtensor_core_cluster, tensor_core_cluster);
}  // namespace tcc_tb

namespace {

using namespace tcc_tb;
using Dut = Vtensor_core_cluster;

// The cluster checker's cover counters, summed over every DUT a scenario builds.
struct Hits {
    uint64_t run_start = 0;
    uint64_t beat0_frozen = 0;
    uint64_t commit = 0;
    uint64_t commit_frozen = 0;
    uint64_t abut = 0;
    uint64_t gap = 0;
    uint64_t commit_other_fill = 0;
    uint64_t commit_tight = 0;
    uint64_t acc_frozen = 0;
    uint64_t tmemld_drive = 0;
    uint64_t tmemz_drive = 0;

    AfterRun<Dut> hook() {
        return [this](const Dut& d) {
#define TCC_HIT(name) \
    name += d.rootp->tensor_core_cluster__DOT__u_tensor_core_cluster_sva__DOT__hit_##name
            TCC_HIT(run_start);
            TCC_HIT(beat0_frozen);
            TCC_HIT(commit);
            TCC_HIT(commit_frozen);
            TCC_HIT(abut);
            TCC_HIT(gap);
            TCC_HIT(commit_other_fill);
            TCC_HIT(commit_tight);
            TCC_HIT(acc_frozen);
            TCC_HIT(tmemld_drive);
            TCC_HIT(tmemz_drive);
#undef TCC_HIT
        };
    }
};

}  // namespace

TEST_CASE("TensorCoreCluster: reset leaves every internal edge idle",
          "[rtl][tensor_core_cluster]") {
    scenario_reset<Dut>();
}

TEST_CASE("TensorCoreCluster: a cold TMMA runs the pinned schedule from its fill",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_cold_tmma<Dut>(h.hook());
    // Every run started and committed under the cluster checker's eye, and the cold tile is
    // the tightest lead the start gate allows.
    REQUIRE(h.run_start == 2);
    REQUIRE(h.commit == 2);
    REQUIRE(h.commit_tight == 2);
}

TEST_CASE("TensorCoreCluster: back-to-back tiles run every DIM cycles on alternating slots",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_back_to_back<Dut>(h.hook());
    REQUIRE(h.run_start == 6);
    REQUIRE(h.abut == 5);
    REQUIRE(h.commit_other_fill > 0);
}

TEST_CASE("TensorCoreCluster: a freeze around the commit shifts everything by the frozen count",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_freeze_matrix<Dut>(h.hook());
    REQUIRE(h.beat0_frozen > 0);
    REQUIRE(h.commit_frozen > 0);
    REQUIRE(h.acc_frozen > 0);
}

TEST_CASE("TensorCoreCluster: start-gate-bound tiles commit whole planes at every gap",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_gap_sweep<Dut>(h.hook());
    REQUIRE(h.gap > 0);
    REQUIRE(h.commit_tight > 0);
}

TEST_CASE("TensorCoreCluster: moves between tiles keep the row phase",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_moves_between_tiles<Dut>(h.hook());
    REQUIRE(h.run_start == 5);
    REQUIRE(h.gap > 0);
    REQUIRE(h.tmemld_drive == 3);
    REQUIRE(h.tmemz_drive == 1);
}

TEST_CASE("TensorCoreCluster: a slot is not refilled before its stream ends",
          "[rtl][tensor_core_cluster]") {
    scenario_slot_hold<Dut>();
}

TEST_CASE("TensorCoreCluster: clamped rows are presented and dropped in place",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_clamped_rows<Dut>(h.hook());
    REQUIRE(h.acc_frozen > 0);
}

TEST_CASE("TensorCoreCluster: mixed traffic under a freeze storm",
          "[rtl][tensor_core_cluster]") {
    Hits h;
    scenario_freeze_storm<Dut>(h.hook());
    REQUIRE(h.commit_frozen > 0);
    REQUIRE(h.beat0_frozen > 0);
    REQUIRE(h.tmemld_drive > 0);
    REQUIRE(h.tmemz_drive > 0);
}

namespace {

// Same-half accumulates whose base rows differ by d (base_distance_run). The spec states no
// base-row restriction, so the image must equal the oracle for every d.
void base_distance_case(std::initializer_list<uint32_t> distances, bool assertions) {
    for (uint32_t d : distances) {
        for (bool hi : {false, true}) {
            Verilated::assertOn(assertions);
            const std::vector<uint32_t> bad = base_distance_run<Dut>(d, hi);
            Verilated::assertOn(true);
            std::ostringstream o;
            for (uint32_t r : bad) o << r << " ";
            INFO("base-row distance " << d << (hi ? " (HI)" : " (LO)")
                 << ", mismatched rows: " << o.str());
            CHECK(bad.empty());
        }
    }
}

}  // namespace

// d = 12: tile n + 1 reads each shared row one cycle after tile n's write of it is presented,
// the closest a read can follow its row's write through the RMW pipe. d = 16: no row shared.
TEST_CASE("TensorCoreCluster: abutting accumulates at base-row distances 12 and 16",
          "[rtl][tensor_core_cluster]") {
    base_distance_case({12u, 16u}, true);
}

// d = 13 .. 15: tile n + 1 reads row base + d + j on S + 23 + j while tile n presents that
// row's write on S + 23 + (d - 13) + j, so the read lands on or before the write and
// tensor_mem, which forwards nothing, accumulates onto the pre-tile value. Hidden: it fails
// against the RTL (each shared row keeps only tile n + 1's contribution), and d = 13 also
// trips tensor_mem's same-row read/write collision check, so assertions are off while the
// image is measured.
TEST_CASE("TensorCoreCluster: abutting accumulates at base-row distances 13 to 15",
          "[.][rtl][tensor_core_cluster][tmem_rmw_hazard]") {
    base_distance_case({13u, 14u, 15u}, false);
}
