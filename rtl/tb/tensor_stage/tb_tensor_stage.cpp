// tb_tensor_stage — L1 verification of the tensor orchestrator's operand
// staging buffer and SMEM streamer (rtl/core/tensor_stage.sv).
//
// Reference: the port contract in tensor_stage.sv's header, spec sections 4.6.1
// (staging buffer, alignment contract, the PINNED fill read order, the start
// gate, the TMEMLD non-overlap rule) and 5.7 (the row-21a ownership handshake),
// restated in tb/tensor_stage/tensor_stage_model.h. Two scenarios go past the
// model and pin an explicit expected sequence written from the spec text and
// from isa.h's tensor_tile_row_addr().  Nothing here is derived from observed
// behavior of the DUT or of the C++ timing model.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5), each
// build carrying two parameterizations as separate Verilated models:
//
//   SLOTS=2 ADMIT_DEPTH=8 A_REUSE=1   the shipped defaults (spec 4.6.1's
//                                     tensor_stage_pair_slots and
//                                     tensor_stage_a_reuse)
//   SLOTS=4 ADMIT_DEPTH=5 A_REUSE=0   a wider slot pool with the reuse compare
//                                     switched off, at the MINIMUM admit depth
//                                     the header's sizing note permits
//                                     (2*FETCH_PER_TILE + 1), so both the
//                                     round-robin wrap and the queue boundary
//                                     are reached
//
// rtl/formal/tensor_stage_sva.sv is bound in, so every cycle driven below is
// also checked against a fill engine re-derived from the admit stream alone.
#include "tb_tensor_stage_common.h"

#include "Vtensor_stage_s2a8r1.h"
#include "Vtensor_stage_s4a5r0.h"

namespace {

using namespace tensor_stage_tb;

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * soak_scale());
}

Params params_of(unsigned slots, unsigned admit_depth, unsigned a_reuse) {
    Params p;
    p.slots = slots;
    p.admit_depth = admit_depth;
    p.a_reuse = a_reuse;
    return p;
}

}  // namespace

// Every scenario, at one parameterization. TAG distinguishes the test-case
// names; MODEL is the Verilated class for that (SLOTS, ADMIT_DEPTH, A_REUSE).
#define TENSOR_STAGE_SUITE(TAG, MODEL, S, D, R)                                \
    TEST_CASE("TensorStage: reset leaves the streamer idle and unowned " TAG,  \
              "[rtl][tensor][stage]") {                                        \
        scenario_reset<MODEL>(params_of(S, D, R));                             \
    }                                                                          \
    TEST_CASE("TensorStage: a cold fill walks B then A ascending " TAG,        \
              "[rtl][tensor][stage]") {                                        \
        scenario_fill_read_order_cold<MODEL>(params_of(S, D, R));              \
    }                                                                          \
    TEST_CASE("TensorStage: a reuse fill is the B phase alone " TAG,           \
              "[rtl][tensor][stage]") {                                        \
        scenario_fill_read_order_reuse<MODEL>(params_of(S, D, R));             \
    }                                                                          \
    TEST_CASE("TensorStage: the start gate opens at fill start plus fetch "    \
              "cycles " TAG, "[rtl][tensor][stage]") {                         \
        scenario_start_gate<MODEL>(params_of(S, D, R));                        \
    }                                                                          \
    TEST_CASE("TensorStage: read-out undoes the intra-tile row swizzle " TAG,  \
              "[rtl][tensor][stage]") {                                        \
        scenario_unpermutation<MODEL>(params_of(S, D, R));                     \
    }                                                                          \
    TEST_CASE("TensorStage: a landing bank row is forwarded to the read-out "  \
              TAG, "[rtl][tensor][stage]") {                                   \
        scenario_rdw_bypass<MODEL>(params_of(S, D, R));                        \
    }                                                                          \
    TEST_CASE("TensorStage: a TMEMLD burst never overlaps a fill " TAG,        \
              "[rtl][tensor][stage]") {                                        \
        scenario_tmemld_non_overlap<MODEL>(params_of(S, D, R));                \
    }                                                                          \
    TEST_CASE("TensorStage: the read-port grant is held for a fill and "       \
              "released between " TAG, "[rtl][tensor][stage]") {               \
        scenario_row21a<MODEL>(params_of(S, D, R));                            \
    }                                                                          \
    TEST_CASE("TensorStage: each op class is taken when its contract says "    \
              TAG, "[rtl][tensor][stage]") {                                   \
        scenario_taken_when<MODEL>(params_of(S, D, R));                        \
    }                                                                          \
    TEST_CASE("TensorStage: a reuse hit serves the resident activation tile "  \
              TAG, "[rtl][tensor][stage]") {                                   \
        scenario_a_store_round_robin<MODEL>(params_of(S, D, R));               \
    }                                                                          \
    TEST_CASE("TensorStage: a frozen data return keeps its capture pending "   \
              TAG, "[rtl][tensor][stage]") {                                   \
        scenario_freeze_data_return<MODEL>(params_of(S, D, R));                \
    }                                                                          \
    TEST_CASE("TensorStage: mixed traffic under backpressure and freezes "     \
              TAG, "[rtl][tensor][stage]") {                                   \
        const unsigned n = soak_ops(120);                                       \
        const uint32_t base = seed_from_env(0x5A6E0000u);                      \
        Coverage cov;                                                          \
        for (uint32_t s = 0; s < 4; s++) {                                     \
            const uint32_t seed = base + s * 0x1000193u;                       \
            INFO("seed " << seed);                                             \
            /* reuse-heavy, reuse-free, and overwrite-op-heavy, each with */    \
            /* take-side backpressure and freeze bursts */                     \
            scenario_soak<MODEL>(params_of(S, D, R), seed, n, 20, 25, 70, 0,   \
                                 0, &cov);                                     \
            scenario_soak<MODEL>(params_of(S, D, R), seed ^ 0x55u, n, 30, 10,  \
                                 0, 10, 10, &cov);                             \
            scenario_soak<MODEL>(params_of(S, D, R), seed ^ 0xAAu, n, 5, 45,   \
                                 35, 20, 20, &cov);                            \
        }                                                                      \
        INFO("a sweep that never filled, never read and never froze proved "   \
             "nothing about the corners it exists for");                       \
        REQUIRE(cov.fills > 0);                                                \
        REQUIRE(cov.reads > 0);                                                \
        REQUIRE(cov.takes > 0);                                                \
        REQUIRE(cov.frozen > 0);                                               \
        if (R != 0) REQUIRE(cov.reuse > 0);                                    \
    }                                                                          \
    TEST_CASE("TensorStage: a freeze burst is indistinguishable from no "      \
              "freeze " TAG, "[rtl][tensor][stage]") {                         \
        const uint32_t base = seed_from_env(0x5A6E0000u);                      \
        for (uint32_t s = 0; s < 3; s++) {                                     \
            INFO("seed " << (base + s));                                       \
            scenario_freeze_twin<MODEL>(params_of(S, D, R), base + s,          \
                                        soak_ops(40));                         \
        }                                                                      \
    }

TENSOR_STAGE_SUITE("(slots 2, admit 8, reuse on)", Vtensor_stage_s2a8r1, 2, 8, 1)
TENSOR_STAGE_SUITE("(slots 4, admit 5, reuse off)", Vtensor_stage_s4a5r0, 4, 5, 0)
