#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/panic_controller.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"

using namespace gpu_sim;

// Instruction encoding helpers
static uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3,
                        uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}

static uint32_t encode_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}

static uint32_t encode_ebreak() {
    return i_type(1, 0, 0, 0, isa::OP_SYSTEM);
}

static uint32_t encode_ecall() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}

// B-type encoder + the warp-divergence / control ops needed to drive a warp
// into a partial-mask state before it executes a uniform-only op (spec sec
// 2.6). Mirrors the encoders in test_reference_traces.cpp.
static uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3,
                       uint32_t op) {
    uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
    uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (b4_1 << 8) | (b11 << 7) | op;
}
static uint32_t encode_csrrs(uint32_t rd, uint16_t csr) {
    return i_type(csr, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
static uint32_t encode_setrpc(int32_t rpc_offset) {
    return b_type(rpc_offset, 0, 0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
}
static uint32_t encode_join() {
    return i_type(0, 0, isa::FUNCT3_JOIN, 0, isa::OP_TENSOR);
}
static uint32_t encode_blt(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BLT, isa::OP_BRANCH);
}

// Regression for the FIX-1 hang: a partial-mask ECALL panics functionally
// (cause 0x3) but was never observed by the TIMING model, so the offending
// warp was never retired and TimingModel::run() spun forever. TimingModel::tick()
// now observes FunctionalModel::is_panicked() and drives the panic FSM, so the
// run drains and halts within a bounded cycle count with the cause preserved.
TEST_CASE("Panic: partial-mask ECALL in a TIMING run terminates (FIX-1 hang regression)",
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
    model.instruction_memory().write(0, encode_csrrs(1, isa::CSR_LANE_ID));
    model.instruction_memory().write(1, encode_setrpc(0x14 - 0x04));
    model.instruction_memory().write(2, encode_blt(1, 2, 0x10 - 0x08));
    model.instruction_memory().write(3, encode_ecall());
    model.instruction_memory().write(4, encode_addi(10, 0, 1));
    model.instruction_memory().write(5, encode_join());
    model.instruction_memory().write(6, encode_ecall());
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
    model.instruction_memory().write(0, encode_addi(31, 0, 0xAB));
    model.instruction_memory().write(1, encode_addi(0, 0, 0));
    model.instruction_memory().write(2, encode_ebreak());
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

    // All warps will fetch ADDI then EBREAK
    // EBREAK is detected at decode and triggers panic, halting all warps
    model.instruction_memory().write(0, encode_addi(5, 0, 1));
    model.instruction_memory().write(1, encode_ebreak());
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

    PanicController panic(2, warps.data(), model);

    // The controller queries a wired callable inside evaluate() for the
    // units-drained signal. The test drives the bool through a captured local.
    bool drained = false;
    panic.set_drained_query([&drained]() { return drained; });

    REQUIRE_FALSE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());

    // PanicController is a RegisteredStage with seven Reg<T> FSM fields. Tests
    // must drive seed_next()/commit() around trigger()/evaluate() to mirror
    // the TimingModel::tick() discipline — set_next() in trigger / evaluate
    // stages the new state; commit() latches it into current_ so the public
    // accessors (is_active(), is_done(), step()) reflect it on the subsequent
    // call. Without commit() the staged value never becomes visible to the
    // readers.

    // Trigger panic
    panic.trigger(0, 0x04);
    panic.commit();  // latch trigger's staged writes
    REQUIRE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());

    // Decode already consumed cycle 1; the first panic-controller tick latches diagnostics.
    panic.seed_next();
    panic.evaluate(); // step 1 -> 2
    panic.commit();
    REQUIRE_FALSE(panic.is_done());
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_warp() == 0);
    REQUIRE(model.panic_pc() == 0x04);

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
    model.instruction_memory().write(0, encode_addi(1, 0, 2));
    model.instruction_memory().write(1, encode_addi(2, 0, 3));
    model.instruction_memory().write(
        2, (isa::FUNCT7_MULDIV << 25) | (2 << 20) | (1 << 15) |
               (isa::FUNCT3_MUL << 12) | (5 << 7) | isa::OP_ALU_R);
    model.instruction_memory().write(3, encode_ebreak());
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

    PanicController panic(1, warps.data(), model);
    panic.trigger(0, 0);
    panic.commit();  // latch trigger's staged writes
    REQUIRE(panic.is_active());

    panic.reset();
    REQUIRE_FALSE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());
}
