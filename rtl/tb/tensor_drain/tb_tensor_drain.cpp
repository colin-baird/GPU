// tb_tensor_drain — L1 verification of the tensor orchestrator's drain tracker
// (rtl/core/tensor_drain.sv).
//
// Reference: the port contract in tensor_drain.sv's header and spec sections
// 4.6.1 (the drain schedule and the uniform completion rule), 7.1 (the
// out-of-range row clamp and the two port-conflict bounds), 2.2
// (wrap-once-then-clamp) and 4.3 (the two-cycles-ahead drain-read parity
// status), restated in tb/tensor_drain/tensor_drain_model.h as an absolute-cycle
// event map rather than as the unit's lead pipe and sweep counter. The schedule
// scenarios go past the model and pin an EXPLICIT expected cycle set written
// from that arithmetic alone. Nothing here is derived from observed behavior of
// the DUT or of the C++ timing model.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5), each
// build carrying two parameterizations as separate Verilated models:
//
//   DESC_DEPTH=8   the shipped default (doubled margin over the header's bound)
//   DESC_DEPTH=4   the header's stated bound at the shipped geometry, so the
//                  queue runs at its documented capacity rather than with slack
//
// DIM is NOT swept: spec 4.6.1 fixes tensor_array_dim at 16 in v1 and
// tensor_pkg's latency constants are derived from the package dimension rather
// than from this module's parameter, so a DIM arm would be exercising a schedule
// the architecture does not define.
//
// rtl/formal/tensor_drain_sva.sv is bound in, so every cycle driven below is
// also checked against a walk, a completion arm, a move queue and a parity
// lookahead re-derived from the port activity alone.
#include "tb_tensor_drain_common.h"

#include "Vtensor_drain_d4.h"
#include "Vtensor_drain_d8.h"

namespace {

using namespace tensor_drain_tb;

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * soak_scale());
}

Params params_of(unsigned desc_depth) {
    Params p;
    p.desc_depth = desc_depth;
    return p;
}

}  // namespace

// Every scenario, at one parameterization. TAG distinguishes the test-case
// names; MODEL is the Verilated class for that DESC_DEPTH.
#define TENSOR_DRAIN_SUITE(TAG, MODEL, D)                                      \
    TEST_CASE("TensorDrain: reset leaves the tracker idle " TAG,               \
              "[rtl][tensor][drain]") {                                        \
        scenario_reset<MODEL>(params_of(D));                                   \
    }                                                                          \
    TEST_CASE("TensorDrain: a tile's accumulate walk lands one row per cycle " \
              TAG, "[rtl][tensor][drain]") {                                   \
        scenario_tmma_walk<MODEL>(params_of(D));                               \
    }                                                                          \
    TEST_CASE("TensorDrain: back-to-back tiles' accumulate runs abut " TAG,    \
              "[rtl][tensor][drain]") {                                        \
        scenario_back_to_back<MODEL>(params_of(D));                            \
    }                                                                          \
    TEST_CASE("TensorDrain: a sweep past the row port folds onto ROW_OOB "     \
              TAG, "[rtl][tensor][drain]") {                                   \
        scenario_row_sweep_clamp<MODEL>(params_of(D));                         \
    }                                                                          \
    TEST_CASE("TensorDrain: a folded sweep never aliases onto a live row "     \
              TAG, "[rtl][tensor][drain]") {                                   \
        scenario_sweep_never_aliases<MODEL>(params_of(D));                     \
    }                                                                          \
    TEST_CASE("TensorDrain: a TMEMZ drives the overwrite port on its "         \
              "completion cycle " TAG, "[rtl][tensor][drain]") {               \
        scenario_tmemz_write<MODEL>(params_of(D));                             \
    }                                                                          \
    TEST_CASE("TensorDrain: a TMEMLD drives the burst payload selector " TAG,  \
              "[rtl][tensor][drain]") {                                        \
        scenario_tmemld_write<MODEL>(params_of(D));                            \
    }                                                                          \
    TEST_CASE("TensorDrain: a zero-lead move is served off its own "           \
              "descriptor " TAG, "[rtl][tensor][drain]") {                     \
        scenario_bypass_move<MODEL>(params_of(D));                             \
    }                                                                          \
    TEST_CASE("TensorDrain: completions are serialized in arrival order "      \
              TAG, "[rtl][tensor][drain]") {                                   \
        scenario_done_order<MODEL>(params_of(D));                              \
    }                                                                          \
    TEST_CASE("TensorDrain: the parity status holds one parity for at most "   \
              "two cycles " TAG, "[rtl][tensor][drain]") {                     \
        scenario_parity_seam<MODEL>(params_of(D));                             \
    }                                                                          \
    TEST_CASE("TensorDrain: the parity status is clamp-blind " TAG,            \
              "[rtl][tensor][drain]") {                                        \
        scenario_parity_clamp_blind<MODEL>(params_of(D));                      \
    }                                                                          \
    TEST_CASE("TensorDrain: a frozen cycle is not a cycle " TAG,               \
              "[rtl][tensor][drain]") {                                        \
        scenario_freeze_walk<MODEL>(params_of(D));                             \
    }                                                                          \
    TEST_CASE("TensorDrain: a freeze burst is indistinguishable from no "      \
              "freeze " TAG, "[rtl][tensor][drain]") {                         \
        const uint32_t base = seed_from_env(0x7D410000u);                      \
        for (uint32_t s = 0; s < 3; s++) {                                     \
            INFO("seed " << (base + s));                                       \
            scenario_freeze_twin<MODEL>(params_of(D), base + s, soak_ops(12)); \
        }                                                                      \
    }                                                                          \
    TEST_CASE("TensorDrain: mixed op classes across the fold boundary under "  \
              "freezes " TAG, "[rtl][tensor][drain]") {                        \
        const unsigned n = soak_ops(24);                                       \
        const uint32_t base = seed_from_env(0x7D410000u);                      \
        Coverage cov;                                                          \
        for (uint32_t s = 0; s < 3; s++) {                                     \
            const uint32_t seed = base + s * 0x1000193u;                       \
            INFO("seed " << seed);                                             \
            scenario_soak<MODEL>(params_of(D), seed, n, 0, &cov);              \
            scenario_soak<MODEL>(params_of(D), seed ^ 0x55u, n, 18, &cov);     \
            scenario_soak<MODEL>(params_of(D), seed ^ 0xAAu, n, 35, &cov);     \
        }                                                                      \
        INFO("a sweep that never walked a tile, never wrote a move's row, "    \
             "never folded a sweep step and never froze proved nothing about " \
             "the corners it exists for");                                     \
        REQUIRE(cov.tmma_runs > 0);                                            \
        REQUIRE(cov.tmemz_writes > 0);                                         \
        REQUIRE(cov.tmemld_writes > 0);                                        \
        REQUIRE(cov.bypass_moves > 0);                                         \
        REQUIRE(cov.abutting_runs > 0);                                        \
        REQUIRE(cov.clamped_beats > 0);                                        \
        REQUIRE(cov.folded_beats > 0);                                         \
        REQUIRE(cov.parity_seams > 0);                                         \
        REQUIRE(cov.frozen > 0);                                               \
    }

TENSOR_DRAIN_SUITE("(desc depth 8)", Vtensor_drain_d8, 8)
TENSOR_DRAIN_SUITE("(desc depth 4)", Vtensor_drain_d4, 4)
