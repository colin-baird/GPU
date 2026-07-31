// tb_fifo_reg — L1 verification of the register-file show-ahead FIFO
// (rtl/common/fifo_reg.sv).
//
// Reference: the show-ahead contract in fifo_reg.sv's header — which is stated
// to be IDENTICAL to fifo_ram's — restated as a plain queue in
// rtl/tb/fifo_common/fifo_tb_common.h. The scenarios are literally the same
// template instantiations the fifo_ram TB runs, which is the point: the two
// modules promise interchangeability, so they must satisfy one test suite.
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5), each
// build carrying four parameterizations:
//
//   DEPTH=4   WIDTH=32   minimum legal depth
//   DEPTH=5   WIDTH=8    non-power-of-two
//   DEPTH=16  WIDTH=48   tensor_pkg::TENSOR_CMD_W
//   DEPTH=128 WIDTH=48   the depth at which the fifo_ram sibling takes over,
//                        kept here so the shift datapath is checked at the far
//                        end of its range
//
// rtl/formal/fifo_reg_sva.sv is bound in.
#include "fifo_tb_common.h"

#include "Vfifo_reg_d4w32.h"
#include "Vfifo_reg_d5w8.h"
#include "Vfifo_reg_d16w48.h"
#include "Vfifo_reg_d128w48.h"

namespace {

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * fifo_tb::soak_scale());
}

}  // namespace

#define FIFO_REG_SUITE(TAG, MODEL, W, D)                                             \
    TEST_CASE("FifoReg: reset leaves the queue empty and idle " TAG,                 \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_reset<MODEL>(W, D);                                        \
    }                                                                                \
    TEST_CASE("FifoReg: push to head is 1 cycle when empty " TAG,                    \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_push_to_head_one_cycle<MODEL>(W, D);                       \
    }                                                                                \
    TEST_CASE("FifoReg: pop to next head is 1 cycle at occupancy >= 2 " TAG,         \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_pop_to_next_head_one_cycle<MODEL>(W, D);                   \
    }                                                                                \
    TEST_CASE("FifoReg: full-rate fill and drain with no head bubbles " TAG,         \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_full_rate_drain<MODEL>(W, D);                              \
    }                                                                                \
    TEST_CASE("FifoReg: same-cycle push and pop at every legal occupancy " TAG,      \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_same_cycle_push_pop<MODEL>(W, D);                          \
    }                                                                                \
    TEST_CASE("FifoReg: no loss, no duplication, in order under a random storm "     \
              TAG, "[rtl][common][fifo]") {                                          \
        const unsigned n = soak_ops(18000);                                          \
        const uint32_t base = fifo_tb::seed_from_env(0xF1F0u);                       \
        fifo_tb::Coverage cov;                                                       \
        for (uint32_t s = 0; s < 8; s++) {                                           \
            const uint32_t seed = base + s * 0x1000193u;                             \
            INFO("seed " << seed);                                                   \
            fifo_tb::scenario_soak<MODEL>(W, D, seed, 25, 25, 20, n, &cov);          \
            fifo_tb::scenario_soak<MODEL>(W, D, seed ^ 0x55u, 55, 45, 20, n, &cov);  \
            fifo_tb::scenario_soak<MODEL>(W, D, seed ^ 0xAAu, 92, 88, 20, n, &cov);  \
        }                                                                            \
        fifo_tb::require_soak_coverage(cov);                                         \
    }                                                                                \
    TEST_CASE("FifoReg: a freeze burst is indistinguishable from no freeze " TAG,    \
              "[rtl][common][fifo]") {                                               \
        const uint32_t base = fifo_tb::seed_from_env(0xF1F0u);                       \
        for (uint32_t s = 0; s < 3; s++) {                                           \
            const uint32_t seed = base + s * 0x9E3779B9u;                            \
            INFO("seed " << seed);                                                   \
            fifo_tb::scenario_freeze_twin<MODEL>(W, D, seed, soak_ops(6000));        \
        }                                                                            \
    }

FIFO_REG_SUITE("[D=4 W=32]", Vfifo_reg_d4w32, 32, 4)
FIFO_REG_SUITE("[D=5 W=8]", Vfifo_reg_d5w8, 8, 5)
FIFO_REG_SUITE("[D=16 W=48]", Vfifo_reg_d16w48, 48, 16)
FIFO_REG_SUITE("[D=128 W=48]", Vfifo_reg_d128w48, 48, 128)

TEST_CASE("FifoReg: pushes_q wraps and stays modular-exact [D=4 W=32]",
          "[rtl][common][fifo]") {
    fifo_tb::scenario_pushes_wrap_and_inflight<Vfifo_reg_d4w32>(
        32, 4, fifo_tb::seed_from_env(0x0C0Fu), soak_ops(30000));
}

TEST_CASE("FifoReg: pushes_q wraps and stays modular-exact [D=5 W=8]",
          "[rtl][common][fifo]") {
    fifo_tb::scenario_pushes_wrap_and_inflight<Vfifo_reg_d5w8>(
        8, 5, fifo_tb::seed_from_env(0x0C0Fu), soak_ops(30000));
}

TEST_CASE("FifoReg: pushes_q wraps and stays modular-exact [D=16 W=48]",
          "[rtl][common][fifo]") {
    fifo_tb::scenario_pushes_wrap_and_inflight<Vfifo_reg_d16w48>(
        48, 16, fifo_tb::seed_from_env(0x0C0Fu), soak_ops(40000));
}
