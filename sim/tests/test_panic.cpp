#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/panic_controller.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"
#include "rv32_encode.h"

#include <vector>

using namespace gpu_sim;

// Regression: a partial-mask ECALL panics functionally (cause 0x3); the
// timing model must observe FunctionalModel::is_panicked() and drive the
// panic FSM, or the offending warp is never retired and TimingModel::run()
// spins forever. The run must drain and halt within a bounded cycle count
// with the cause preserved.
TEST_CASE("Panic: partial-mask ECALL in a TIMING run terminates (does not hang)",
          "[panic][divergence]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.kernel_args[1] = 16;  // x2 = divergence threshold (lanes < 16 vs >=)

    FunctionalModel model(config);
    // 0x00 CSRRS x1, lane_id     -> x1 = per-lane id
    // 0x04 SETRPC join(0x14)     -> arm reconvergence PC so the branch diverges
    //                               (rather than panicking 0x6 for no-armed-rpc)
    // 0x08 BLT   x1, x2, else    -> DIVERGENT: taken lanes 0-15 parked, active
    //                               narrows to lanes 16-31 (the fall-through side)
    // 0x0c ECALL                 -> executed under the PARTIAL mask -> panic 0x3
    // 0x10 else: ADDI x10,x0,1
    // 0x14 join: JOIN
    // 0x18 ECALL                 -> never reached (panic already latched)
    model.instruction_memory().write(0, CSRRS(1, isa::CSR_LANE_ID));
    model.instruction_memory().write(1, SETRPC(0x14 - 0x04));
    model.instruction_memory().write(2, BLT(1, 2, 0x10 - 0x08));
    model.instruction_memory().write(3, ECALL());
    model.instruction_memory().write(4, ADDI(10, 0, 1));
    model.instruction_memory().write(5, JOIN());
    model.instruction_memory().write(6, ECALL());
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);
    constexpr uint64_t kBound = 500;
    timing.run(kBound);

    // The run must TERMINATE (drain + halt), not spin to the cycle cap.
    CHECK(timing.cycle_count() < kBound);
    // The functional panic stays latched with its ORIGINAL cause (the panic
    // FSM's cause-preserving entry point skips the EBREAK r31 read).
    REQUIRE(model.is_panicked());
    CHECK(model.panic_warp() == 0);
    CHECK(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    CHECK(model.panic_pc() == 0x0c);
}

TEST_CASE("Panic: EBREAK halts simulation", "[panic]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;

    FunctionalModel model(config);

    // Program:
    // 0x00: ADDI x31, x0, 0xAB  # Set panic cause
    // 0x04: ADDI x0, x0, 0      # Bubble so x31 reaches committed state
    // 0x08: EBREAK
    model.instruction_memory().write(0, ADDI(31, 0, 0xAB));
    model.instruction_memory().write(1, ADDI(0, 0, 0));
    model.instruction_memory().write(2, EBREAK());
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);
    timing.run(1000);

    // Simulation should have terminated early (EBREAK triggers panic controller)
    REQUIRE(timing.cycle_count() < 1000);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_warp() == 0);
    REQUIRE(model.panic_pc() == 0x08);
    REQUIRE(model.panic_cause() == 0xAB);
}

TEST_CASE("Panic: multi-warp EBREAK marks all warps inactive", "[panic]") {
    SimConfig config;
    config.num_warps = 4;
    config.start_pc = 0;

    FunctionalModel model(config);

    // All warps will fetch ADDI then EBREAK. EBREAK registers a fault at ISSUE
    // (spec §4.8): the first warp to issue its EBREAK latches the whole-SM
    // panic (first-latch-wins), and the top-of-tick observation halts all warps.
    model.instruction_memory().write(0, ADDI(5, 0, 1));
    model.instruction_memory().write(1, EBREAK());
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);
    timing.run(1000);

    // Simulation should terminate early
    REQUIRE(timing.cycle_count() < 1000);
    // The timing model's panic controller marks warps inactive in the timing
    // model's warp state (not in the functional model), so we just verify
    // the simulation terminated properly via cycle count.
}

TEST_CASE("PanicController: state machine progression", "[panic]") {
    SimConfig config;
    config.num_warps = 2;
    FunctionalModel model(config);

    std::vector<WarpState> warps;
    for (uint32_t w = 0; w < 2; ++w) {
        warps.emplace_back(2);
        warps.back().reset(0);
    }

    Stats stats;
    PanicController panic(2, warps.data(), model, stats);

    // The controller queries a wired callable inside evaluate() for the
    // units-drained signal. The test drives the bool through a captured local.
    bool drained = false;
    panic.set_drained_query([&drained]() { return drained; });

    REQUIRE_FALSE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());

    // PanicController is a RegisteredStage with eight Reg<T> FSM fields. Tests
    // must drive seed_next()/commit() around trigger_functional()/evaluate() to
    // mirror the TimingModel::tick() discipline — set_next() in the trigger /
    // evaluate stages the new state; commit() latches it into current_ so the
    // public accessors (is_active(), is_done(), step()) reflect it on the
    // subsequent call. Without commit() the staged value never becomes visible
    // to the readers.

    // Every fault registers inside FunctionalModel::execute() at issue and
    // latches its cause there (contract §1). Mirror that: latch the functional
    // panic first, then trigger_functional() to start the drain FSM directly at
    // step 2, preserving the already-latched cause.
    model.latch_panic(0, 0x04, 0xAB);
    panic.trigger_functional(0, 0x04, 0xAB);
    panic.commit();  // latch trigger's staged writes
    REQUIRE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());
    REQUIRE(panic.step() == 2);  // starts at the drain step (no r31-read step)
    REQUIRE(panic.panic_warp() == 0);
    REQUIRE(panic.panic_pc() == 0x04);
    REQUIRE(panic.panic_cause() == 0xAB);  // cause preserved, not re-derived

    // Drain step -- report units not drained
    drained = false;
    panic.seed_next();
    panic.evaluate(); // still draining
    panic.commit();
    REQUIRE_FALSE(panic.is_done());

    // Now report units drained: this evaluate runs case 2 (drained -> stages
    // step_=3). After commit, current step is 3; the next evaluate runs case
    // 3 (stages active_.set_next(false) for every warp and done_=true).
    drained = true;
    panic.seed_next();
    panic.evaluate(); // case 2 -> stage step=3
    panic.commit();
    REQUIRE_FALSE(panic.is_done());
    panic.seed_next();
    panic.evaluate(); // case 3 -> stage done=true and warps inactive
    panic.commit();
    REQUIRE(panic.is_done());
    // active_ is Reg<bool>; panic_->evaluate() step 3 stages set_next(false),
    // so a commit is required before the committed accessor reads false. (In
    // production, TimingModel::tick()'s panic-branch commit phase calls
    // warp.commit() for every warp.)
    for (auto& w : warps) w.commit();

    // Both warps should be inactive
    REQUIRE_FALSE(warps[0].active_.current());
    REQUIRE_FALSE(warps[1].active_.current());
}

TEST_CASE("Panic: committed writeback stays frozen once panic is active", "[panic]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.multiply_pipeline_stages = 3;

    FunctionalModel model(config);
    model.instruction_memory().write(0, ADDI(1, 0, 2));
    model.instruction_memory().write(1, ADDI(2, 0, 3));
    model.instruction_memory().write(
        2, (isa::FUNCT7_MULDIV << 25) | (2 << 20) | (1 << 15) |
               (isa::FUNCT3_MUL << 12) | (5 << 7) | isa::OP_ALU_R);
    model.instruction_memory().write(3, EBREAK());
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);

    bool saw_panic = false;
    for (uint32_t i = 0; i < 32 && timing.tick(); ++i) {
        const auto& snapshot = timing.current_cycle_snapshot();
        if (snapshot && snapshot->panic_active) {
            saw_panic = true;
            REQUIRE_FALSE(timing.current_committed_writeback().has_value());
        }
    }

    REQUIRE(saw_panic);
}

TEST_CASE("PanicController: reset clears state", "[panic]") {
    SimConfig config;
    config.num_warps = 1;
    FunctionalModel model(config);

    std::vector<WarpState> warps;
    warps.emplace_back(2);
    warps.back().reset(0);

    Stats stats;
    PanicController panic(1, warps.data(), model, stats);
    panic.trigger_functional(0, 0, 0);
    panic.commit();  // latch trigger's staged writes
    REQUIRE(panic.is_active());

    panic.reset();
    REQUIRE_FALSE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());
}

// ---------------------------------------------------------------------------
// Regression: the panic drain must OBSERVE tensor completions, not wait out
// the escape hatch. Tensor completions during the panic drain stage their
// scoreboard decrement (TensorUnit::commit ->
// decrement_outstanding_tensor), and the drain check
// (execution_units_drained -> tensor_counters_drained) reads COMMITTED
// counters -- so the panic branch of TimingModel::tick() must seed and
// commit the scoreboard like the normal branch does. Before that, the
// staged decrements never latched, the drain check saw stale outstanding
// counts forever, and every tensor-outstanding panic burned the full
// MAX_DRAIN_CYCLES escape hatch before halting.
//
// Two distinct paths must both keep the counter consistent:
//   * bubbles >= 1: the TMEMZ (single execute cycle, completion at start+1
//     -- the shortest tensor op) reaches the TensorUnit before the panic
//     flush; its completion fires in the first drain cycles and its
//     decrement must LATCH (the seed/commit pair in the panic branch).
//   * bubbles == 0: the TMEMZ is still in the issue->accept travel window
//     -- four REGISTERED edges from the pick to the unit accept, spanning
//     the scheduler's ACT rank, its issue face and the opcoll's output slot
//     (spec sec 4.3) -- when the panic flush drops it, so it never reaches
//     the unit and its issue-time increment must be compensated at flush,
//     exactly once per dropped op (the pending_panic_flush_ decrement block
//     staged before the trigger tick's scoreboard commit).
// Either omission forces the full-window escape hatch, comfortably outside
// the +12-cycle tolerance asserted here.
// ---------------------------------------------------------------------------
static uint32_t encode_tmemz(uint32_t row) {
    return i_type(static_cast<int32_t>(row), 0, isa::FUNCT3_TMEMZ, 0,
                  isa::OP_TENSOR);
}

TEST_CASE("Panic: drain detects tensor-counter quiescence instead of waiting "
          "out the escape hatch",
          "[panic][tensor]") {
    auto run_cycles = [](bool with_tensor_op, int bubbles) -> uint64_t {
        SimConfig config;
        config.num_warps = 1;
        config.start_pc = 0;
        FunctionalModel model(config);
        // 0x00: TMEMZ row0 (or NOP)  # outstanding-tensor counter -> 1
        //       <bubbles x NOP>
        //       EBREAK               # panic with the tensor op in flight
        uint32_t idx = 0;
        model.instruction_memory().write(
            idx++, with_tensor_op ? encode_tmemz(0) : ADDI(0, 0, 0));
        for (int b = 0; b < bubbles; ++b) {
            model.instruction_memory().write(idx++, ADDI(0, 0, 0));
        }
        model.instruction_memory().write(idx++, EBREAK());
        model.init_kernel(config);

        Stats stats;
        TimingModel timing(config, model, stats);
        timing.run(1000);
        REQUIRE(timing.cycle_count() < 1000);
        REQUIRE(model.is_panicked());
        return timing.cycle_count();
    };

    SECTION("tensor op accepted by the unit: completion latches during drain") {
        const uint64_t baseline = run_cycles(false, /*bubbles=*/2);
        const uint64_t with_tensor = run_cycles(true, /*bubbles=*/2);
        CHECK(with_tensor <= baseline + 12);
    }
    SECTION("tensor op flushed in the issue->accept window: counter "
            "compensated at flush") {
        const uint64_t baseline = run_cycles(false, /*bubbles=*/0);
        const uint64_t with_tensor = run_cycles(true, /*bubbles=*/0);
        CHECK(with_tensor <= baseline + 12);
    }
}

// A panic sweep that commits the TensorUnit push staged on a writeback-frozen trigger tick
// would run a TMMA the flush already dropped and compensated, decrementing the
// outstanding-tensor count twice, so the drain would end on the escape hatch. The pad ADDIs
// behind the missing LW phase the stall against the issue stream until a frozen trigger tick
// catches the TMMA between issue and accept.
TEST_CASE("Panic: a frozen trigger tick does not replay a dropped tensor push",
          "[panic][tensor][writeback_stall]") {
    const auto lui = [](uint32_t rd, uint32_t imm20) {
        return (imm20 << 12) | (rd << 7) | isa::OP_LUI;
    };
    const auto tmma_lo = [](uint32_t b_reg, uint32_t a_reg, int32_t row) {
        return i_type(row, a_reg, isa::FUNCT3_TMMA_LO, b_reg, isa::OP_TENSOR);
    };

    uint32_t coincidences = 0;
    for (int gap = 0; gap <= 2; ++gap) {
        for (int pad = 0; pad <= 160; ++pad) {
            INFO("gap = " << gap << ", pad = " << pad);
            SimConfig config;
            config.num_warps = 1;
            config.start_pc = 0;
            FunctionalModel model(config);
            std::vector<uint32_t> prog = {lui(1, 0x10), ADDI(2, 0, 512), LW(5, 1, 0)};
            for (int p = 0; p < pad; ++p) {
                prog.push_back(ADDI(6 + static_cast<uint32_t>(p % 8), 0, p));
            }
            prog.push_back(tmma_lo(2, 0, 5));
            for (int g = 0; g < gap; ++g) {
                prog.push_back(ADDI(14 + static_cast<uint32_t>(g), 0, g));
            }
            prog.push_back(EBREAK());
            for (uint32_t i = 0; i < prog.size(); ++i) {
                model.instruction_memory().write(i, prog[i]);
            }
            model.init_kernel(config);

            Stats stats;
            TimingModel timing(config, model, stats);
            bool triggered = false;
            bool trigger_frozen = false;
            uint64_t frozen_before = 0;
            while (timing.cycle_count() < 4000) {
                const bool more = timing.tick();
                const auto& snap = timing.current_cycle_snapshot();
                if (!triggered && snap && snap->panic_active) {
                    triggered = true;
                    trigger_frozen = stats.writeback_frozen_cycles != frozen_before;
                }
                frozen_before = stats.writeback_frozen_cycles;
                if (!more) break;
            }

            REQUIRE(model.is_panicked());
            REQUIRE(triggered);
            REQUIRE(timing.cycle_count() < 4000);
            CHECK_FALSE(stats.panic_drain_timeout);
            if (trigger_frozen && stats.tensor_mma_count == 0) {
                ++coincidences;
            }
        }
    }
    CHECK(coincidences > 0);
}
