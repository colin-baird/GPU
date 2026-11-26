// tb_tensor_seq — L1 verification of the tensor orchestrator's stream sequencer
// (rtl/core/tensor_seq.sv).
//
// Reference: the port contract in tensor_seq.sv's header and spec section 4.6.1
// (the pipeline-order bounds, the start gate, the strict move ordering with its
// "execute may land ON the prior completion cycle" identity, the uniform
// completion rule, the array feed cadence), restated in
// tb/tensor_seq/tensor_seq_model.h in absolute cycle numbers rather than in the
// unit's two countdowns. The schedule scenarios go past the model and pin an
// EXPLICIT expected cycle set written from that arithmetic alone. Nothing here
// is derived from observed behavior of the DUT or of the C++ timing model.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5), each
// build carrying two parameterizations as separate Verilated models:
//
//   SLOTS=2   the shipped default (spec 4.6.1's tensor_stage_pair_slots)
//   SLOTS=4   a wider slot pool, so the index port's slot leg is more than one
//             bit and a run that carried the wrong slot is visible
//
// DIM is NOT swept: spec section 4.6.1 fixes tensor_array_dim at 16 in v1 (the
// sim's config validates it and tensor_stage's section 2.2 read-out swizzle is
// written for that shape), and tensor_pkg's completion constants are derived
// from the package's own dimension rather than from this module's parameter, so
// a DIM arm would be exercising a schedule the architecture does not define.
//
// rtl/formal/tensor_seq_sva.sv is bound in, so every cycle driven below is also
// checked against a beat-run and take-pipe shadow re-derived from the port
// activity alone.
#include "tb_tensor_seq_common.h"

#include "Vtensor_seq_s2.h"
#include "Vtensor_seq_s4.h"

namespace {

using namespace tensor_seq_tb;

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * soak_scale());
}

}  // namespace

// Every scenario, at one parameterization. TAG distinguishes the test-case
// names; MODEL is the Verilated class for that SLOTS.
#define TENSOR_SEQ_SUITE(TAG, MODEL, S)                                        \
    TEST_CASE("TensorSeq: reset leaves the sequencer idle " TAG,               \
              "[rtl][tensor][seq]") {                                          \
        scenario_reset<MODEL>(params_of(S));                                   \
    }                                                                          \
    TEST_CASE("TensorSeq: a tile's beat runs and take hang off its commit "    \
              TAG, "[rtl][tensor][seq]") {                                     \
        scenario_tmma_from_idle<MODEL>(params_of(S));                          \
    }                                                                          \
    TEST_CASE("TensorSeq: the start gate binds the tile start " TAG,           \
              "[rtl][tensor][seq]") {                                          \
        scenario_start_gate_binds<MODEL>(params_of(S));                        \
    }                                                                          \
    TEST_CASE("TensorSeq: back-to-back tiles run at exactly the array "        \
              "dimension " TAG, "[rtl][tensor][seq]") {                        \
        scenario_back_to_back_cadence<MODEL>(params_of(S));                    \
    }                                                                          \
    TEST_CASE("TensorSeq: a TMEMZ executes on the prior completion cycle "     \
              TAG, "[rtl][tensor][seq]") {                                     \
        scenario_tmemz_after_tmma<MODEL>(params_of(S));                        \
    }                                                                          \
    TEST_CASE("TensorSeq: a TMEMLD commits at its start and cannot lead "      \
              TAG, "[rtl][tensor][seq]") {                                     \
        scenario_tmemld_after_tmma<MODEL>(params_of(S));                       \
    }                                                                          \
    TEST_CASE("TensorSeq: a TMEMLD is never taken without the committed "      \
              "grant " TAG, "[rtl][tensor][seq]") {                            \
        scenario_tmemld_grant_gate<MODEL>(params_of(S));                       \
    }                                                                          \
    TEST_CASE("TensorSeq: consecutive moves cost one cycle each " TAG,         \
              "[rtl][tensor][seq]") {                                          \
        scenario_move_to_move<MODEL>(params_of(S));                            \
    }                                                                          \
    TEST_CASE("TensorSeq: the head-visibility clamp delays the commit and "    \
              "not the start " TAG, "[rtl][tensor][seq]") {                    \
        scenario_residual_lead_clamp<MODEL>(params_of(S));                     \
    }                                                                          \
    TEST_CASE("TensorSeq: a move into an empty pipeline writes at "            \
              "accept plus two " TAG, "[rtl][tensor][seq]") {                  \
        scenario_empty_pipeline_move<MODEL>(params_of(S));                     \
    }                                                                          \
    TEST_CASE("TensorSeq: a completion and the next descriptor share a "       \
              "cycle " TAG, "[rtl][tensor][seq]") {                            \
        scenario_done_desc_collision<MODEL>(params_of(S));                     \
    }                                                                          \
    TEST_CASE("TensorSeq: an interleaved move costs a bubble the cadence "     \
              "does not " TAG, "[rtl][tensor][seq]") {                         \
        scenario_move_interleave_bubble<MODEL>(params_of(S));                  \
    }                                                                          \
    TEST_CASE("TensorSeq: the run's slot changes on the next run's first "    \
              "beat and not before " TAG, "[rtl][tensor][seq]") {              \
        scenario_slot_changeover<MODEL>(params_of(S));                         \
    }                                                                          \
    TEST_CASE("TensorSeq: a freeze at the slot changeover keeps every beat "   \
              "on its slot " TAG, "[rtl][tensor][seq]") {                      \
        scenario_slot_changeover_freeze<MODEL>(params_of(S));                  \
    }                                                                          \
    TEST_CASE("TensorSeq: a frozen cycle is not a cycle " TAG,                 \
              "[rtl][tensor][seq]") {                                          \
        scenario_freeze_walk<MODEL>(params_of(S));                             \
    }                                                                          \
    TEST_CASE("TensorSeq: a frozen cycle is not a cycle for a move " TAG,      \
              "[rtl][tensor][seq]") {                                          \
        scenario_freeze_walk_move<MODEL>(params_of(S));                        \
    }                                                                          \
    TEST_CASE("TensorSeq: a freeze burst is indistinguishable from no "        \
              "freeze " TAG, "[rtl][tensor][seq]") {                           \
        const uint32_t base = seed_from_env(0x7E510000u);                      \
        for (uint32_t s = 0; s < 3; s++) {                                     \
            INFO("seed " << (base + s));                                       \
            scenario_freeze_twin<MODEL>(params_of(S), base + s, soak_ops(32)); \
        }                                                                      \
    }                                                                          \
    TEST_CASE("TensorSeq: mixed op classes under contention and freezes "      \
              TAG, "[rtl][tensor][seq]") {                                     \
        const unsigned n = soak_ops(70);                                       \
        const uint32_t base = seed_from_env(0x7E510000u);                      \
        Coverage cov;                                                          \
        for (uint32_t s = 0; s < 3; s++) {                                     \
            const uint32_t seed = base + s * 0x1000193u;                       \
            INFO("seed " << seed);                                             \
            /* TMMA-dense, move-heavy, and a contended grant, each with */      \
            /* freeze bursts */                                                \
            scenario_soak<MODEL>(params_of(S), seed, n, 15, 90, 8, 8, &cov);   \
            scenario_soak<MODEL>(params_of(S), seed ^ 0x55u, n, 25, 70, 30,    \
                                 20, &cov);                                    \
            scenario_soak<MODEL>(params_of(S), seed ^ 0xAAu, n, 5, 35, 15, 35, \
                                 &cov);                                        \
        }                                                                      \
        INFO("a sweep that never started a tile, never interleaved a move, "   \
             "never clamped one and never froze proved nothing about the "     \
             "corners it exists for");                                         \
        REQUIRE(cov.tmma_starts > 0);                                          \
        REQUIRE(cov.tmemz_starts > 0);                                         \
        REQUIRE(cov.tmemld_starts > 0);                                        \
        REQUIRE(cov.back_to_back > 0);                                         \
        REQUIRE(cov.clamped_moves > 0);                                        \
        REQUIRE(cov.grant_denied > 0);                                         \
        REQUIRE(cov.frozen > 0);                                               \
    }

TENSOR_SEQ_SUITE("(slots 2)", Vtensor_seq_s2, 2)
TENSOR_SEQ_SUITE("(slots 4)", Vtensor_seq_s4, 4)
