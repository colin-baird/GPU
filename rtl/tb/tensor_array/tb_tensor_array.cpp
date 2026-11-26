// tb_tensor_array — L1 verification of the dot-product-unit array datapath
// (rtl/core/tensor_array.sv), the scenario suite of tb_tensor_array_common.h run at four
// parameter shapes, each a separate Verilated model:
//
//   A_IN_REPL=4 SLOTS=2   the shipped default
//   A_IN_REPL=1           one activation bank feeding all sixteen units
//   A_IN_REPL=16          one bank per unit
//   SLOTS=4               a four-way slot select
//
// The activation banking is invisible at the port, so the three A_IN_REPL shapes run the
// same seeds and must produce the same output streams. rtl/formal/tensor_array_sva.sv is
// bound into every model, so each cycle is also checked against the port-level latency,
// commit and slot properties; the last test proves the slot property fires on an illegal
// driver.
#include "tb_tensor_array_common.h"

#include "Vtensor_array.h"
#include "Vtensor_array_r1.h"
#include "Vtensor_array_r16.h"
#include "Vtensor_array_s4.h"

TENSOR_ARRAY_STALL_REPLICAS(Vtensor_array);
TENSOR_ARRAY_STALL_REPLICAS(Vtensor_array_r1);
TENSOR_ARRAY_STALL_REPLICAS(Vtensor_array_r16);
TENSOR_ARRAY_STALL_REPLICAS(Vtensor_array_s4);

using namespace tensor_array_tb;

#define TENSOR_ARRAY_SUITE(TAG, MODEL, SLOTS)                                               \
    TEST_CASE("TensorArray: a reset mid-run empties the pipe and restarts at row 0 " TAG,  \
              "[rtl][tensor]") {                                                            \
        scenario_reset_mid_run<MODEL, SLOTS>(0xA6);                                         \
    }                                                                                       \
    TEST_CASE("TensorArray: rows land at exactly beat plus L and never earlier " TAG,      \
              "[rtl][tensor]") {                                                            \
        scenario_latency_from_idle<MODEL, SLOTS>(1);                                        \
    }                                                                                       \
    TEST_CASE("TensorArray: back-to-back tiles on rotating slots sustain the cadence " TAG,\
              "[rtl][tensor]") {                                                            \
        scenario_back_to_back_rotating<MODEL, SLOTS>(2);                                    \
    }                                                                                       \
    TEST_CASE("TensorArray: tiles from one slot keep the other planes out " TAG,           \
              "[rtl][tensor]") {                                                            \
        scenario_one_slot<MODEL, SLOTS>(7);                                                 \
    }                                                                                       \
    TEST_CASE("TensorArray: abutting runs repeat and change slots " TAG, "[rtl][tensor]") { \
        scenario_slot_patterns<MODEL, SLOTS>(9);                                            \
    }                                                                                       \
    TEST_CASE("TensorArray: gapped runs re-anchor the commit per tile " TAG,               \
              "[rtl][tensor]") {                                                            \
        scenario_gapped<MODEL, SLOTS>(3);                                                   \
    }                                                                                       \
    TEST_CASE("TensorArray: signed extremes match the reference " TAG, "[rtl][tensor]") {  \
        scenario_signed_extremes<MODEL, SLOTS>(4);                                          \
    }                                                                                       \
    TEST_CASE("TensorArray: lane j of row i sums row i of A against column j of B " TAG,   \
              "[rtl][tensor]") {                                                            \
        scenario_orientation<MODEL, SLOTS>(10);                                             \
    }                                                                                       \
    TEST_CASE("TensorArray: an abutting seam never mixes two tiles' weights " TAG,         \
              "[rtl][tensor]") {                                                            \
        scenario_seam_isolation<MODEL, SLOTS>(11);                                          \
    }                                                                                       \
    TEST_CASE("TensorArray: randomized tiles slots and schedules match the reference " TAG,\
              "[rtl][tensor]") {                                                            \
        scenario_random<MODEL, SLOTS>(env_seed(0xF00D), 200);                               \
    }                                                                                       \
    TEST_CASE("TensorArray: stall storms freeze the unit in lockstep " TAG,                \
              "[rtl][tensor]") {                                                            \
        scenario_stall_storm<MODEL, SLOTS>(6);                                              \
    }                                                                                       \
    TEST_CASE("TensorArray: freezes on commit cycles and tile boundaries " TAG,            \
              "[rtl][tensor]") {                                                            \
        scenario_boundary_freezes<MODEL, SLOTS>(8);                                         \
    }                                                                                       \
    TEST_CASE("TensorArray: a frozen commit cycle moves both captures to one edge " TAG,   \
              "[rtl][tensor]") {                                                            \
        scenario_frozen_commit<MODEL, SLOTS>(12);                                           \
    }                                                                                       \
    TEST_CASE("TensorArray: a freeze at any phase neither loses nor duplicates a row " TAG,\
              "[rtl][tensor]") {                                                            \
        scenario_freeze_phase_sweep<MODEL, SLOTS>(13);                                      \
    }

TENSOR_ARRAY_SUITE("(repl 4 slots 2)", Vtensor_array, 2)
TENSOR_ARRAY_SUITE("(repl 1)", Vtensor_array_r1, 2)
TENSOR_ARRAY_SUITE("(repl 16)", Vtensor_array_r16, 2)
TENSOR_ARRAY_SUITE("(slots 4)", Vtensor_array_s4, 4)

namespace {

// Drives one run of DIM beats with a legal commit, changing the slot from beat
// `change_at` on when `change_at` < DIM, and returns the assertion failures raised.
int checker_errors_for_run(int change_at) {
    VerilatedContext* ctx = Verilated::threadContextp();
    ctx->errorCount(0);
    ctx->errorLimit(1000000);
    std::mt19937 rng(0x51A7);
    const Tile8 a = random_tile(rng);
    const Tile8 b = random_tile(rng);
    ArrayTb<Vtensor_array, 2> tb;
    for (int t = 0; t < kDim + kLat + 2; t++) {
        BeatIn in;
        if (t < kDim) {
            in.a_valid = true;
            in.slot = t >= change_at ? 1 : 0;
            in.a_row = a[t];
        }
        if (t == kInStage) {
            in.commit = true;
            in.commit_slot = 0;
            in.weights = &b;
        }
        tb.drive(in, false);
        rtl_replay::drive_stall(tb.dut, false);
        tb.tick();
    }
    const int errors = ctx->errorCount();
    ctx->errorCount(0);
    ctx->errorLimit(1);
    return errors;
}

}  // namespace

// The slot-constancy property is a driver obligation the cluster build relies on: it must
// hold for a legal driver and fire for one that changes the slot inside a run, including
// on the run's last beat.
TEST_CASE("TensorArray: the bound checker rejects a slot change inside a run",
          "[rtl][tensor][sva]") {
    REQUIRE(checker_errors_for_run(kDim) == 0);
    REQUIRE(checker_errors_for_run(1) > 0);
    REQUIRE(checker_errors_for_run(kDim / 2) > 0);
    REQUIRE(checker_errors_for_run(kDim - 1) > 0);
}
