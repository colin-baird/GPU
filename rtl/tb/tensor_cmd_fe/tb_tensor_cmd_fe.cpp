// tb_tensor_cmd_fe — L1 verification of the tensor orchestrator's command
// front-end (rtl/core/tensor_cmd_fe.sv).
//
// Reference: the port contract in tensor_cmd_fe.sv's header and spec section
// 4.6.1, restated as two queues in tb/tensor_cmd_fe/tensor_cmd_fe_model.h.
// Nothing here is derived from observed behavior of the DUT or of the C++
// timing model.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5), each
// build carrying two parameterizations as separate Verilated models:
//
//   DEPTH=128 INFLIGHT_DEPTH=8  the shipped defaults (spec 4.6.1's
//                               tensor_fifo_depth and the taken-but-not-
//                               completed bound)
//   DEPTH=5   INFLIGHT_DEPTH=4  a non-power-of-two arrival queue at the
//                               minimum in-flight depth, so both capacity
//                               boundaries are reached in a handful of cycles
//                               and every scenario runs at them
//
// rtl/formal/tensor_cmd_fe_sva.sv is bound in, so every cycle driven below is
// also checked against the completion port re-derived from the accept stream
// alone; the two sub-FIFOs' own bound checkers come along with them, which is
// what states that this unit honors the queue contracts it is built out of.
#include "tb_tensor_cmd_fe_common.h"

#include "Vtensor_cmd_fe_d128i8.h"
#include "Vtensor_cmd_fe_d5i4.h"

namespace {

// Soak lengths, tier-1 budgeted. RTL_TB_SOAK_SCALE cranks every one of them.
unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * tensor_cmd_fe_tb::soak_scale());
}

}  // namespace

// Every scenario, at one parameterization. TAG distinguishes the test-case
// names; MODEL is the Verilated class for that (DEPTH, INFLIGHT_DEPTH) pair.
#define TENSOR_CMD_FE_SUITE(TAG, MODEL, D, I)                                     \
    TEST_CASE("TensorCmdFe: reset leaves both queues empty and idle " TAG,        \
              "[rtl][tensor][cmdfe]") {                                           \
        tensor_cmd_fe_tb::scenario_reset<MODEL>(D, I);                            \
    }                                                                             \
    TEST_CASE("TensorCmdFe: completions leave in arrival order " TAG,             \
              "[rtl][tensor][cmdfe]") {                                           \
        tensor_cmd_fe_tb::scenario_in_order_completion<MODEL>(D, I);              \
    }                                                                             \
    TEST_CASE("TensorCmdFe: one completion per cycle through the head " TAG,      \
              "[rtl][tensor][cmdfe]") {                                           \
        tensor_cmd_fe_tb::scenario_completion_every_cycle<MODEL>(D, I);           \
    }                                                                             \
    TEST_CASE("TensorCmdFe: the take handoff advances one view at a time " TAG,   \
              "[rtl][tensor][cmdfe]") {                                           \
        tensor_cmd_fe_tb::scenario_take_handoff<MODEL>(D, I);                     \
    }                                                                             \
    TEST_CASE("TensorCmdFe: a frozen cycle neither accepts nor retires "   \
              TAG, "[rtl][tensor][cmdfe]") {                                      \
        tensor_cmd_fe_tb::scenario_freeze<MODEL>(D, I);                           \
    }                                                                             \
    TEST_CASE("TensorCmdFe: occupancy accessors span both queues " TAG,           \
              "[rtl][tensor][cmdfe]") {                                           \
        tensor_cmd_fe_tb::scenario_occupancy<MODEL>(D, I);                        \
    }                                                                             \
    TEST_CASE("TensorCmdFe: no loss, no duplication, in order under a random "    \
              "storm " TAG, "[rtl][tensor][cmdfe]") {                             \
        const unsigned n = soak_ops(30000);                                        \
        const uint32_t base = tensor_cmd_fe_tb::seed_from_env(0xC0FFEEu);         \
        tensor_cmd_fe_tb::Coverage cov;                                           \
        for (uint32_t s = 0; s < 4; s++) {                                        \
            const uint32_t seed = base + s * 0x1000193u;                          \
            INFO("seed " << seed);                                                \
            /* arrival-heavy, drain-heavy, and balanced, each with freezes */     \
            tensor_cmd_fe_tb::scenario_soak<MODEL>(D, I, seed, 90, 40, 35, 15, n, \
                                                   &cov);                         \
            tensor_cmd_fe_tb::scenario_soak<MODEL>(D, I, seed ^ 0x55u, 35, 90, 90,\
                                                   15, n, &cov);                  \
            tensor_cmd_fe_tb::scenario_soak<MODEL>(D, I, seed ^ 0xAAu, 70, 70, 70,\
                                                   15, n, &cov);                  \
        }                                                                         \
        tensor_cmd_fe_tb::require_soak_coverage(cov);                             \
    }                                                                             \
    TEST_CASE("TensorCmdFe: a freeze burst is indistinguishable from no freeze "  \
              TAG, "[rtl][tensor][cmdfe]") {                                      \
        const uint32_t base = tensor_cmd_fe_tb::seed_from_env(0xC0FFEEu);         \
        for (uint32_t s = 0; s < 3; s++) {                                        \
            INFO("seed " << (base + s));                                          \
            tensor_cmd_fe_tb::scenario_freeze_twin<MODEL>(D, I, base + s,         \
                                                          soak_ops(2500));         \
        }                                                                         \
    }

TENSOR_CMD_FE_SUITE("(depth 128, inflight 8)", Vtensor_cmd_fe_d128i8, 128, 8)
TENSOR_CMD_FE_SUITE("(depth 5, inflight 4)", Vtensor_cmd_fe_d5i4, 5, 4)
