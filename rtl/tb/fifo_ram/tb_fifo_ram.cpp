// tb_fifo_ram — L1 verification of the prim_ram_sdp-backed show-ahead FIFO
// (rtl/common/fifo_ram.sv).
//
// Reference: the show-ahead contract in fifo_ram.sv's header, restated as a
// plain queue in rtl/tb/fifo_common/fifo_tb_common.h. Nothing here is derived
// from observed behavior of the DUT or of the C++ timing model — a generic FIFO
// has no timing-model counterpart, so its own stated semantics are the only
// reference (rtl_coding_standard.md, rtl/common/ reuse rule).
//
// Built in both --x-assign 0 and --x-assign unique (contract rule 5), each
// build carrying four parameterizations so the pointer arithmetic is exercised
// at a non-power-of-two DEPTH and at the 128-entry depth the tensor command
// queue uses:
//
//   DEPTH=4   WIDTH=32   minimum legal depth (the output path alone holds 3)
//   DEPTH=5   WIDTH=8    non-power-of-two: the RAM is rounded up to 8 rows
//   DEPTH=16  WIDTH=48   tensor_pkg::TENSOR_CMD_W, the first customer's record
//   DEPTH=128 WIDTH=48   the tensor orchestrator's command queue (spec 4.6.1)
//
// rtl/formal/fifo_ram_sva.sv is bound in, so every cycle driven below is also
// checked against the structural invariants (the "RAM is never entry #2" rule,
// the slot census, the read/write pointer non-collision) and the two latency
// clauses expressed as properties.
#include "fifo_tb_common.h"

#include "Vfifo_ram_d4w32.h"
#include "Vfifo_ram_d5w8.h"
#include "Vfifo_ram_d16w48.h"
#include "Vfifo_ram_d128w48.h"

namespace {

// Soak lengths, tier-1 budgeted. RTL_TB_SOAK_SCALE cranks every one of them.
unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * fifo_tb::soak_scale());
}

}  // namespace

// Every scenario, at one parameterization. TAG distinguishes the test-case
// names; MODEL is the Verilated class for that (WIDTH, DEPTH) pair.
#define FIFO_RAM_SUITE(TAG, MODEL, W, D)                                             \
    TEST_CASE("FifoRam: reset leaves the queue empty and idle " TAG,                 \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_reset<MODEL>(W, D);                                        \
    }                                                                                \
    TEST_CASE("FifoRam: push to head is 1 cycle when empty " TAG,                    \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_push_to_head_one_cycle<MODEL>(W, D);                       \
    }                                                                                \
    TEST_CASE("FifoRam: pop to next head is 1 cycle at occupancy >= 2 " TAG,         \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_pop_to_next_head_one_cycle<MODEL>(W, D);                   \
    }                                                                                \
    TEST_CASE("FifoRam: full-rate fill and drain with no head bubbles " TAG,         \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_full_rate_drain<MODEL>(W, D);                              \
    }                                                                                \
    TEST_CASE("FifoRam: same-cycle push and pop at every legal occupancy " TAG,      \
              "[rtl][common][fifo]") {                                               \
        fifo_tb::scenario_same_cycle_push_pop<MODEL>(W, D);                          \
    }                                                                                \
    TEST_CASE("FifoRam: no loss, no duplication, in order under a random storm "     \
              TAG, "[rtl][common][fifo]") {                                          \
        const unsigned n = soak_ops(18000);                                          \
        const uint32_t base = fifo_tb::seed_from_env(0xF1F0u);                       \
        fifo_tb::Coverage cov;                                                       \
        for (uint32_t s = 0; s < 8; s++) {                                           \
            const uint32_t seed = base + s * 0x1000193u;                             \
            INFO("seed " << seed);                                                   \
            /* light / medium / heavy request densities, each with freezes */        \
            fifo_tb::scenario_soak<MODEL>(W, D, seed, 25, 25, 20, n, &cov);          \
            fifo_tb::scenario_soak<MODEL>(W, D, seed ^ 0x55u, 55, 45, 20, n, &cov);  \
            fifo_tb::scenario_soak<MODEL>(W, D, seed ^ 0xAAu, 92, 88, 20, n, &cov);  \
        }                                                                            \
        fifo_tb::require_soak_coverage(cov);                                         \
    }                                                                                \
    TEST_CASE("FifoRam: a freeze burst is indistinguishable from no freeze " TAG,    \
              "[rtl][common][fifo]") {                                               \
        const uint32_t base = fifo_tb::seed_from_env(0xF1F0u);                       \
        for (uint32_t s = 0; s < 3; s++) {                                           \
            const uint32_t seed = base + s * 0x9E3779B9u;                            \
            INFO("seed " << seed);                                                   \
            fifo_tb::scenario_freeze_twin<MODEL>(W, D, seed, soak_ops(6000));        \
        }                                                                            \
    }

FIFO_RAM_SUITE("[D=4 W=32]", Vfifo_ram_d4w32, 32, 4)
FIFO_RAM_SUITE("[D=5 W=8]", Vfifo_ram_d5w8, 8, 5)
FIFO_RAM_SUITE("[D=16 W=48]", Vfifo_ram_d16w48, 48, 16)
FIFO_RAM_SUITE("[D=128 W=48]", Vfifo_ram_d128w48, 48, 128)

// pushes_q's WRAPPING contract, in its documented consumer shape. Registered at
// the small depths only: the counter is $clog2(DEPTH+1)+1 bits wide, so a small
// DEPTH is what makes wrapping it many times over cheap.
TEST_CASE("FifoRam: pushes_q wraps and stays modular-exact [D=4 W=32]",
          "[rtl][common][fifo]") {
    fifo_tb::scenario_pushes_wrap_and_inflight<Vfifo_ram_d4w32>(
        32, 4, fifo_tb::seed_from_env(0x0C0Fu), soak_ops(30000));
}

TEST_CASE("FifoRam: pushes_q wraps and stays modular-exact [D=5 W=8]",
          "[rtl][common][fifo]") {
    fifo_tb::scenario_pushes_wrap_and_inflight<Vfifo_ram_d5w8>(
        8, 5, fifo_tb::seed_from_env(0x0C0Fu), soak_ops(30000));
}

TEST_CASE("FifoRam: pushes_q wraps and stays modular-exact [D=16 W=48]",
          "[rtl][common][fifo]") {
    fifo_tb::scenario_pushes_wrap_and_inflight<Vfifo_ram_d16w48>(
        48, 16, fifo_tb::seed_from_env(0x0C0Fu), soak_ops(40000));
}
