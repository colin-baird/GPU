// tb_fifo_equiv — the interchangeability claim, checked directly.
//
// fifo_ram.sv, fifo_reg.sv and fifo_mlab.sv each state that they are
// "port-compatible" with the others: identical WIDTH and DEPTH, identical port
// list, identical semantics, so a queue may be re-pointed between them by
// changing the module name alone. That is a claim about OBSERVABLE EQUALITY,
// not just about each module independently satisfying its own header, and it
// is the one property no unit TB can establish on its own.
//
// Method: one stimulus stream, all three DUTs, every registered output
// compared on every cycle — frozen cycles included. Each is also checked
// against the shared queue reference as it goes, so a divergence names which
// sibling left the contract. The shared parameterization (48 x 16) sits
// inside every sibling's legal envelope, fifo_mlab's power-of-two-at-most-32
// DEPTH constraint included.
//
// All three SVA property files are bound in, so the run doubles as a property
// soak on each module at the shared parameterization.
#include "fifo_tb_common.h"

#include "Vfifo_ram_eq.h"
#include "Vfifo_reg_eq.h"
#include "Vfifo_mlab_eq.h"

namespace {

// tensor_pkg::TENSOR_CMD_W at a depth all three modules are plausible at.
constexpr unsigned kWidth = 48;
constexpr unsigned kDepth = 16;

unsigned soak_ops(unsigned base) {
    return static_cast<unsigned>(base * fifo_tb::soak_scale());
}

}  // namespace

TEST_CASE("FifoCommon: fifo_reg, fifo_ram and fifo_mlab are cycle-identical "
          "under one stimulus",
          "[rtl][common][fifo]") {
    const uint32_t base = fifo_tb::seed_from_env(0xE0F1u);
    const unsigned n = soak_ops(12000);
    for (uint32_t s = 0; s < 3; s++) {
        const uint32_t seed = base + s * 0x1000193u;
        INFO("seed " << seed);
        // Sweep the request density so the comparison covers the empty end, the
        // full end, and the same-cycle push+pop steady state.
        for (unsigned push_pct : {25u, 55u, 92u}) {
            const unsigned pop_pct = push_pct - 4;
            const std::vector<fifo_tb::Op> ops =
                fifo_tb::gen_ops(seed ^ (push_pct << 8), n, kWidth, push_pct, pop_pct);
            // Same stall seed and density on every side: identical stimulus,
            // cycle for cycle, frozen cycles included.
            const std::vector<fifo_tb::Snap> ram =
                fifo_tb::run_ops<Vfifo_ram_eq>(kWidth, kDepth, ops, seed, 25,
                                               "equivalence: fifo_ram", true);
            const std::vector<fifo_tb::Snap> reg =
                fifo_tb::run_ops<Vfifo_reg_eq>(kWidth, kDepth, ops, seed, 25,
                                               "equivalence: fifo_reg", true);
            const std::vector<fifo_tb::Snap> mlab =
                fifo_tb::run_ops<Vfifo_mlab_eq>(kWidth, kDepth, ops, seed, 25,
                                                "equivalence: fifo_mlab", true);
            INFO("push_pct " << push_pct);
            fifo_tb::require_traces_identical(ram, reg, "fifo_ram vs fifo_reg");
            fifo_tb::require_traces_identical(ram, mlab, "fifo_ram vs fifo_mlab");
        }
    }
}

TEST_CASE("FifoCommon: the three siblings agree on the directed corner cases",
          "[rtl][common][fifo]") {
    // The directed scenarios run against each module in its own TB; running
    // them here as a group keeps the corner stimulus in the equivalence build
    // so a future divergence is caught by the cheapest test, not only by the
    // soak.
    fifo_tb::scenario_push_to_head_one_cycle<Vfifo_ram_eq>(kWidth, kDepth);
    fifo_tb::scenario_push_to_head_one_cycle<Vfifo_reg_eq>(kWidth, kDepth);
    fifo_tb::scenario_push_to_head_one_cycle<Vfifo_mlab_eq>(kWidth, kDepth);
    fifo_tb::scenario_pop_to_next_head_one_cycle<Vfifo_ram_eq>(kWidth, kDepth);
    fifo_tb::scenario_pop_to_next_head_one_cycle<Vfifo_reg_eq>(kWidth, kDepth);
    fifo_tb::scenario_pop_to_next_head_one_cycle<Vfifo_mlab_eq>(kWidth, kDepth);
    fifo_tb::scenario_full_rate_drain<Vfifo_ram_eq>(kWidth, kDepth);
    fifo_tb::scenario_full_rate_drain<Vfifo_reg_eq>(kWidth, kDepth);
    fifo_tb::scenario_full_rate_drain<Vfifo_mlab_eq>(kWidth, kDepth);
}
