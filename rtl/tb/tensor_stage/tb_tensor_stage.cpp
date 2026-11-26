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
//   SLOTS=2 ADMIT_DEPTH=12  the shipped defaults (spec 4.6.1's
//                           tensor_stage_pair_slots)
//   SLOTS=4 ADMIT_DEPTH=10  a wider slot pool at the MINIMUM admit depth the
//                           header's Parameters bound permits (FILL_READS + 2), so
//                           both the round-robin wrap and the queue boundary
//                           are reached
//
// rtl/formal/tensor_stage_sva.sv is bound in, so every cycle driven below is
// also checked against a fill engine re-derived from the admit stream alone.
#include "tb_tensor_stage_common.h"

#include "Vtensor_stage_s2a12.h"
#include "Vtensor_stage_s4a10.h"

// tensor_stage takes the §4.7 freeze as one replica per tile store plus one for
// its control state, so the width follows SLOTS: every drive site below goes
// through drive_stall() rather than assigning the pin, and each Verilated class
// declares its own count.
template <>
struct rtl_replay::StallReplicas<Vtensor_stage_s2a12> {
    static constexpr int kBits = rtl_replay::tensor_stage_stall_replicas(2);
};
template <>
struct rtl_replay::StallReplicas<Vtensor_stage_s4a10> {
    static constexpr int kBits = rtl_replay::tensor_stage_stall_replicas(4);
};

namespace {

using namespace tensor_stage_tb;

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * soak_scale());
}

Params params_of(unsigned slots, unsigned admit_depth) {
    Params p;
    p.slots = slots;
    p.admit_depth = admit_depth;
    return p;
}

}  // namespace

// Every scenario, at one parameterization. TAG distinguishes the test-case
// names; MODEL is the Verilated class for that (SLOTS, ADMIT_DEPTH).
#define TENSOR_STAGE_SUITE(TAG, MODEL, S, D)                                  \
    TEST_CASE("TensorStage: reset leaves the streamer idle and unowned " TAG, \
              "[rtl][tensor][stage]") {                                       \
        scenario_reset<MODEL>(params_of(S, D));                               \
    }                                                                         \
    TEST_CASE("TensorStage: a fill walks B then A ascending " TAG,       \
              "[rtl][tensor][stage]") {                                       \
        scenario_fill_read_order<MODEL>(params_of(S, D));                \
    }                                                                         \
    TEST_CASE("TensorStage: the start gate opens at fill start plus fetch "   \
              "cycles " TAG, "[rtl][tensor][stage]") {                        \
        scenario_start_gate<MODEL>(params_of(S, D));                          \
    }                                                                         \
    TEST_CASE("TensorStage: read-out undoes the intra-tile row swizzle " TAG, \
              "[rtl][tensor][stage]") {                                       \
        scenario_unpermutation<MODEL>(params_of(S, D));                       \
    }                                                                         \
    TEST_CASE("TensorStage: the read-out serves a run begun at the tightest " \
              "lead " TAG, "[rtl][tensor][stage]") {                          \
        scenario_read_out_tightest_lead<MODEL>(params_of(S, D));              \
    }                                                                         \
    TEST_CASE("TensorStage: a TMEMLD burst never overlaps a fill " TAG,       \
              "[rtl][tensor][stage]") {                                       \
        scenario_tmemld_non_overlap<MODEL>(params_of(S, D));                  \
    }                                                                         \
    TEST_CASE("TensorStage: the read-port grant is held for a fill and "      \
              "released between " TAG, "[rtl][tensor][stage]") {              \
        scenario_row21a<MODEL>(params_of(S, D));                              \
    }                                                                         \
    TEST_CASE("TensorStage: each op class is taken when its contract says "   \
              TAG, "[rtl][tensor][stage]") {                                  \
        scenario_taken_when<MODEL>(params_of(S, D));                          \
    }                                                                         \
    TEST_CASE("TensorStage: a frozen data return keeps its capture pending "  \
              TAG, "[rtl][tensor][stage]") {                                  \
        scenario_freeze_data_return<MODEL>(params_of(S, D));                  \
    }                                                                         \
    TEST_CASE("TensorStage: a refilled weight plane lands on schedule and "   \
              "holds through its stream " TAG, "[rtl][tensor][stage]") {      \
        scenario_plane_refill_schedule<MODEL>(params_of(S, D), false);        \
    }                                                                         \
    TEST_CASE("TensorStage: a frozen cycle does not move the weight plane "   \
              TAG, "[rtl][tensor][stage]") {                                  \
        scenario_plane_refill_schedule<MODEL>(params_of(S, D), true);         \
    }                                                                         \
    TEST_CASE("TensorStage: mixed traffic under backpressure and freezes "    \
              TAG, "[rtl][tensor][stage]") {                                  \
        const unsigned n = soak_ops(120);                                     \
        const uint32_t base = seed_from_env(0x5A6E0000u);                     \
        Coverage cov;                                                         \
        for (uint32_t s = 0; s < 4; s++) {                                    \
            const uint32_t seed = base + s * 0x1000193u;                      \
            INFO("seed " << seed);                                            \
            /* repeated-A-base-heavy, all-distinct, and overwrite-op-heavy, */\
            /* each with take-side backpressure and freeze bursts */          \
            scenario_soak<MODEL>(params_of(S, D), seed, n, 20, 25, 70, 0,     \
                                 0, &cov);                                    \
            scenario_soak<MODEL>(params_of(S, D), seed ^ 0x55u, n, 30, 10,    \
                                 0, 10, 10, &cov);                            \
            scenario_soak<MODEL>(params_of(S, D), seed ^ 0xAAu, n, 5, 45,     \
                                 35, 20, 20, &cov);                           \
        }                                                                     \
        INFO("a sweep that never filled, never read and never froze proved "  \
             "nothing about the corners it exists for");                      \
        REQUIRE(cov.fills > 0);                                               \
        REQUIRE(cov.reads > 0);                                               \
        REQUIRE(cov.takes > 0);                                               \
        REQUIRE(cov.frozen > 0);                                              \
    }                                                                         \
    TEST_CASE("TensorStage: a freeze burst is indistinguishable from no "     \
              "freeze " TAG, "[rtl][tensor][stage]") {                        \
        const uint32_t base = seed_from_env(0x5A6E0000u);                     \
        for (uint32_t s = 0; s < 3; s++) {                                    \
            INFO("seed " << (base + s));                                      \
            scenario_freeze_twin<MODEL>(params_of(S, D), base + s,            \
                                        soak_ops(40));                        \
        }                                                                     \
    }

TENSOR_STAGE_SUITE("(slots 2, admit 12)", Vtensor_stage_s2a12, 2, 12)
TENSOR_STAGE_SUITE("(slots 4, admit 10)", Vtensor_stage_s4a10, 4, 10)
