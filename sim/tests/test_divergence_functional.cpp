#include "catch.hpp"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "rv32_encode.h"
#include <array>
#include <vector>

using namespace gpu_sim;

// ---------------------------------------------------------------------------
// Encoding helpers. The core positional encoders (r/i/s/b/j_type) come from
// rv32_encode.h; the file-local encode_* wrappers below layer on top.
// ---------------------------------------------------------------------------

namespace {

// Custom-0 / custom-2 tensor + divergence instruction encoders. The core
// positional encoders (r/i/s/b/j_type) come from rv32_encode.h; the file-local
// encode_* wrappers below layer on top of them.
uint32_t encode_setrpc(int32_t rpc_offset) {
    return b_type(rpc_offset, /*rs2=*/0, /*rs1=*/0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
}
uint32_t encode_join() {
    return i_type(0, /*rs1=*/0, isa::FUNCT3_JOIN, /*rd=*/0, isa::OP_TENSOR);
}
uint32_t encode_tmma(uint32_t rs1, uint32_t rd_field, int32_t tmem_row, bool hi) {
    return i_type(tmem_row, rs1, hi ? isa::FUNCT3_TMMA_HI : isa::FUNCT3_TMMA_LO,
                  rd_field, isa::OP_TENSOR);
}
uint32_t encode_tmemrd(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t encode_tmemz(int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t encode_tmemld(uint32_t rs1, int32_t tmem_row) {
    return i_type(tmem_row, rs1, isa::FUNCT3_TMEMLD, 0, isa::OP_SHLD);
}
uint32_t encode_twait(int32_t imm) {
    return i_type(imm, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}
uint32_t encode_barrier() {
    return i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
}
uint32_t encode_ecall() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}
uint32_t encode_ebreak() {
    return i_type(1, 0, 0, 0, isa::OP_SYSTEM);
}
uint32_t encode_csrrs_lane_id(uint32_t rd) {
    return i_type(isa::CSR_LANE_ID, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
uint32_t encode_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t encode_andi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_AND, rd, isa::OP_ALU_I);
}
uint32_t encode_srli(uint32_t rd, uint32_t rs1, int32_t shamt) {
    return i_type(shamt, rs1, isa::FUNCT3_SRL_SRA, rd, isa::OP_ALU_I);
}
uint32_t encode_slli(uint32_t rd, uint32_t rs1, int32_t shamt) {
    return i_type(shamt, rs1, isa::FUNCT3_SLL, rd, isa::OP_ALU_I);
}
uint32_t encode_add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_R);
}
uint32_t encode_beq(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}
uint32_t encode_bne(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH);
}
uint32_t encode_blt(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BLT, isa::OP_BRANCH);
}
uint32_t encode_bge(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BGE, isa::OP_BRANCH);
}
uint32_t encode_jal(uint32_t rd, int32_t offset) {
    return j_type(offset, rd, isa::OP_JAL);
}
uint32_t encode_jalr(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, /*funct3=*/0, rd, isa::OP_JALR);
}
uint32_t encode_sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}
uint32_t encode_lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD);
}

SimConfig make_config(uint32_t num_warps = 1) {
    SimConfig c;
    c.num_warps = num_warps;
    c.start_pc = 0;
    return c;
}

// Lanes 0..31 as a bitmask helper: bits [lo, hi] inclusive.
uint32_t lane_range_mask(uint32_t lo, uint32_t hi) {
    uint32_t mask = 0;
    for (uint32_t l = lo; l <= hi; ++l) mask |= (1u << l);
    return mask;
}

constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

// Divergence-aware PC-advance, copied verbatim (in structure) from the
// authoritative reference driver runner/src/backends/perf_sim_backend.cpp::
// run_functional_only -- the functional model resolves everything at
// execute() time, in program order; this is how a driver walks the
// TraceEvents it returns (spec sec 2.6 "Design decision"). JOIN_SWITCH
// redirects via div_next_pc; every other outcome (UNIFORM_BRANCH taken,
// DIVERGE_PUSH falling through with branch_taken=false, JOIN_MERGE/JOIN_NOP,
// SETRPC, JAL/JALR) is covered by the generic is_branch/branch_taken check or
// the plain pc+4 fallthrough.
uint32_t next_pc(const TraceEvent& evt, uint32_t pc) {
    if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) {
        return evt.div_next_pc;
    } else if (evt.is_branch && evt.branch_taken) {
        return evt.branch_target;
    } else {
        return pc + 4;
    }
}

// Runs a warp to completion (ECALL/EBREAK/panic) or until max_steps is
// exceeded (a safety valve against a test-program bug hanging the suite).
// Returns every TraceEvent in program (execution) order.
std::vector<TraceEvent> run_warp(FunctionalModel& model, uint32_t start_pc,
                                  WarpId warp = 0, uint32_t max_steps = 300) {
    std::vector<TraceEvent> events;
    uint32_t pc = start_pc;
    for (uint32_t step = 0; step < max_steps; ++step) {
        if (!model.is_warp_active(warp)) break;
        if (model.is_panicked()) break;
        TraceEvent evt = model.execute(warp, pc);
        events.push_back(evt);
        if (model.is_panicked()) break;
        if (evt.is_ecall || evt.is_ebreak) break;
        pc = next_pc(evt, pc);
    }
    return events;
}

// Loads a straight-line word-index-addressed program starting at index 0
// (byte pc 0), matching InstructionMemory::write()'s word-index convention
// (InstructionMemory::read()/execute() take a BYTE pc; write() takes a word
// INDEX -- see sim/include/gpu_sim/functional/memory.h).
void load_program(FunctionalModel& model, const std::vector<uint32_t>& words) {
    for (uint32_t i = 0; i < words.size(); ++i) {
        model.instruction_memory().write(i, words[i]);
    }
}

}  // namespace

// ===========================================================================
// Control-flow (SETRPC/branch/JOIN) semantics tests are written against the
// "armed-rpc" scheme (spec sec 2.6, corrected v3 revision):
//   - SETRPC only arms a per-warp {valid,addr} slot; no stack push, no
//     redirect (DivergenceOutcome::NONE). Any instruction OTHER than SETRPC
//     clears the arm at the end of its execute() -- so SETRPC must be the
//     instruction IMMEDIATELY preceding the branch that consumes it.
//   - A uniform branch (taken_mask == 0 or == active_mask) behaves exactly as
//     the pre-divergence model: no stack effect, UNIFORM_BRANCH, arm-state
//     irrelevant.
//   - A divergent branch with the arm INVALID panics (cause 0x6,
//     PANIC_DIVERGENT_NO_RPC). Otherwise it pushes ONE entry {rpc=armed.addr,
//     other_pc=branch_target, other_mask=taken_mask, restore_mask=active
//     mask at the branch}; active &= ~taken; fall-through (not-taken side)
//     runs first (DIVERGE_PUSH). Overflow -> panic (cause 0x5,
//     PANIC_DIV_STACK_OVERFLOW).
//   - JOIN at address A drains the stack while top.rpc == A: a live entry
//     (other_mask != 0) SWITCHes (active <- other_mask, redirect to
//     other_pc, mark spent, entry STAYS, stop draining); a spent entry
//     (other_mask == 0) MERGEs (active <- restore_mask, pop, keep draining
//     -- several same-rpc entries can merge in one JOIN). Empty stack or
//     top.rpc != A -> JOIN_NOP (never a panic; JOIN can never fail).
// ===========================================================================

// ---------------------------------------------------------------------------
// Uniform-invariance spot check (spec sec 2.6 "Design decision"): a
// divergence-free program (no SETRPC/JOIN/divergent branch anywhere) must
// carry active_mask == FULL_MASK and div_outcome NONE (or UNIFORM_BRANCH for
// the one conditional branch) on every single TraceEvent. This binds the
// "bit-identical to the pre-divergence model" claim directly -- it would fail
// if active_mask ever defaulted to anything but full, or if a branch that
// every lane agrees on were ever misclassified as divergent.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: uniform-invariance -- divergence-free program stays full-mask/NONE",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);

    // 0: x1 = lane_id; 4: x2 = 5; 8: x3 = x1 + x2; 12: BEQ x0,x0,+8 (uniformly
    // taken, skips the dead instruction at 16); 20: x4 = 42; 24: ECALL.
    model.instruction_memory().write(0, encode_csrrs_lane_id(1));
    model.instruction_memory().write(1, encode_addi(2, 0, 5));
    model.instruction_memory().write(2, encode_add(3, 1, 2));
    model.instruction_memory().write(3, encode_beq(0, 0, 8));
    model.instruction_memory().write(4, encode_addi(9, 0, 999));  // dead code
    model.instruction_memory().write(5, encode_addi(4, 0, 42));
    model.instruction_memory().write(6, encode_ecall());

    std::vector<TraceEvent> events;
    uint32_t pc = 0;
    for (int step = 0; step < 20 && model.is_warp_active(0); ++step) {
        TraceEvent evt = model.execute(0, pc);
        events.push_back(evt);
        if (evt.is_ecall) break;
        pc = (evt.is_branch && evt.branch_taken) ? evt.branch_target : pc + 4;
    }

    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(events.size() == 6);  // dead instruction at pc=16 never executed
    for (const auto& evt : events) {
        REQUIRE(evt.active_mask == FULL_MASK);
        bool ok = (evt.div_outcome == DivergenceOutcome::NONE) ||
                  (evt.div_outcome == DivergenceOutcome::UNIFORM_BRANCH);
        REQUIRE(ok);
    }
    // The BEQ itself must be classified UNIFORM_BRANCH (all 32 lanes agree),
    // never DIVERGE_PUSH.
    REQUIRE(events[3].decoded.type == InstructionType::BRANCH);
    REQUIRE(events[3].div_outcome == DivergenceOutcome::UNIFORM_BRANCH);
    // Dead-code proof the uniform branch actually redirected control flow.
    REQUIRE(model.register_file().read(0, 0, 9) == 0);
    REQUIRE(model.register_file().read(0, 0, 4) == 42);
}

// ---------------------------------------------------------------------------
// Inactive lanes have NO architectural effect (spec sec 2.6): register
// writes, memory writes, and the per-lane TraceEvent arrays (results,
// mem_addresses, store_data) must all be zero/unchanged for masked-out
// lanes. Memory is pre-seeded with a sentinel so a masking bug (writing
// anyway) is caught, not masked by "it happened to already be zero".
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: inactive lanes have no architectural effect on regs/memory/trace",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);

    constexpr uint32_t kSentinel = 0xDEADBEEFu;
    for (uint32_t lane = 0; lane < 16; ++lane) {
        model.memory().write32(lane * 4, kSentinel);
    }

    // x1=lane_id; x2=16; x3=777 (store payload); x4=lane_id*4 (per-lane word
    // address); SETRPC arm (target unused, never reached); BLT x1,x2 (divergent:
    // taken=lanes 0-15, active narrows to lanes 16-31 on fallthrough); SW/LW
    // under the narrowed mask.
    model.instruction_memory().write(0, encode_csrrs_lane_id(1));
    model.instruction_memory().write(1, encode_addi(2, 0, 16));
    model.instruction_memory().write(2, encode_addi(3, 0, 777));
    model.instruction_memory().write(3, encode_slli(4, 1, 2));
    model.instruction_memory().write(4, encode_setrpc(1000));
    model.instruction_memory().write(5, encode_blt(1, 2, 1000));
    model.instruction_memory().write(6, encode_sw(3, 4, 0));
    model.instruction_memory().write(7, encode_lw(5, 4, 0));

    for (int i = 0; i < 6; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());
    auto evt_store = model.execute(0, 6 * 4);
    REQUIRE_FALSE(model.is_panicked());
    auto evt_load = model.execute(0, 7 * 4);
    REQUIRE_FALSE(model.is_panicked());

    const uint32_t expect_active = lane_range_mask(16, 31);
    REQUIRE(evt_store.active_mask == expect_active);
    REQUIRE(evt_load.active_mask == expect_active);

    for (uint32_t lane = 16; lane < 32; ++lane) {
        REQUIRE(evt_store.mem_addresses[lane] == lane * 4);
        REQUIRE(evt_store.store_data[lane] == 777);
        REQUIRE(evt_store.mem_size[lane] == 4);
        REQUIRE(model.memory().read32(lane * 4) == 777u);
        REQUIRE(evt_load.results[lane] == 777u);
        REQUIRE(model.register_file().read(0, lane, 5) == 777u);
    }
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(evt_store.mem_addresses[lane] == 0);
        REQUIRE(evt_store.store_data[lane] == 0);
        REQUIRE(evt_store.mem_size[lane] == 0);
        REQUIRE(model.memory().read32(lane * 4) == kSentinel);  // untouched
        REQUIRE(evt_load.results[lane] == 0);
        REQUIRE(model.register_file().read(0, lane, 5) == 0);  // never written
    }
}

// ---------------------------------------------------------------------------
// TMEMRD is explicitly per-lane-maskable (spec sec 2.6): unlike the other
// tensor ops, executing it under a partial mask is allowed and only active
// lanes receive TMEM data. A sentinel pre-loaded into x5 for every lane
// before diverging proves masked lanes are untouched, not coincidentally 0.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: TMEMRD under a partial mask is allowed; masked lanes get no data",
          "[functional][divergence][tensor]") {
    auto config = make_config();
    const uint32_t base = 512;
    config.kernel_args[0] = base;  // x1 = SMEM byte base for TMEMLD
    FunctionalModel model(config);

    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        model.shared_memory().write32(base + 4 * c, 1000 + c);
    }

    // 0: TMEMLD x1, row 5 (full mask, legal); 4: x5=777 sentinel (full mask);
    // 8: x3=lane_id; 12: x4=16; 16: SETRPC arm; 20: BLT (divergent, active
    // narrows to lanes 16-31); 24: TMEMRD x5, row 5 (partial mask, allowed).
    model.instruction_memory().write(0, encode_tmemld(1, 5));
    model.instruction_memory().write(1, encode_addi(5, 0, 777));
    model.instruction_memory().write(2, encode_csrrs_lane_id(3));
    model.instruction_memory().write(3, encode_addi(4, 0, 16));
    model.instruction_memory().write(4, encode_setrpc(1000));
    model.instruction_memory().write(5, encode_blt(3, 4, 1000));

    for (int i = 0; i < 6; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());

    model.instruction_memory().write(6, encode_tmemrd(5, 5));
    auto evt = model.execute(0, 6 * 4);

    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(evt.active_mask == lane_range_mask(16, 31));
    for (uint32_t lane = 16; lane < 32; ++lane) {
        REQUIRE(evt.results[lane] == 1000 + lane);
        REQUIRE(model.register_file().read(0, lane, 5) == 1000 + lane);
    }
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(evt.results[lane] == 0);
        REQUIRE(model.register_file().read(0, lane, 5) == 777u);  // sentinel intact
    }
}

// ---------------------------------------------------------------------------
// Uniform-only ops (spec sec 2.6 / 4.8.3 cause 0x3) panic when executed under
// a partial active mask: TMMA, TMEMLD, TMEMZ, TWAIT, BARRIER. Each SECTION
// diverges the warp identically (lanes 0-15 vs 16-31) then attempts the op.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: uniform-only tensor/sync ops panic under a partial mask (cause 0x3)",
          "[functional][divergence][panic]") {
    auto build_divergent_prefix = [](FunctionalModel& model) {
        // 0: x1=lane_id; 4: x2=16; 8: SETRPC arm; 12: BLT (divergent, active
        // narrows to lanes 16-31 on fallthrough); 16: <op under test>.
        model.instruction_memory().write(0, encode_csrrs_lane_id(1));
        model.instruction_memory().write(1, encode_addi(2, 0, 16));
        model.instruction_memory().write(2, encode_setrpc(1000));
        model.instruction_memory().write(3, encode_blt(1, 2, 1000));
        for (int i = 0; i < 4; ++i) model.execute(0, i * 4);
        REQUIRE_FALSE(model.is_panicked());
    };

    SECTION("TMMA.LO") {
        auto config = make_config();
        FunctionalModel model(config);
        build_divergent_prefix(model);
        model.instruction_memory().write(4, encode_tmma(0, 0, 0, /*hi=*/false));
        auto evt = model.execute(0, 16);
        REQUIRE(evt.decoded.type == InstructionType::TMMA);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
        REQUIRE(model.panic_pc() == 16);
        REQUIRE(model.panic_warp() == 0);
    }
    SECTION("TMEMLD") {
        auto config = make_config();
        FunctionalModel model(config);
        build_divergent_prefix(model);
        model.instruction_memory().write(4, encode_tmemld(0, 0));
        auto evt = model.execute(0, 16);
        REQUIRE(evt.decoded.type == InstructionType::TMEM_LOAD);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    }
    SECTION("TMEMZ") {
        auto config = make_config();
        FunctionalModel model(config);
        build_divergent_prefix(model);
        model.instruction_memory().write(4, encode_tmemz(0));
        auto evt = model.execute(0, 16);
        REQUIRE(evt.decoded.type == InstructionType::TMEM_ZERO);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    }
    SECTION("TWAIT") {
        auto config = make_config();
        FunctionalModel model(config);
        build_divergent_prefix(model);
        model.instruction_memory().write(4, encode_twait(0));
        auto evt = model.execute(0, 16);
        REQUIRE(evt.decoded.type == InstructionType::TWAIT);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    }
    SECTION("BARRIER") {
        auto config = make_config();
        FunctionalModel model(config);
        build_divergent_prefix(model);
        model.instruction_memory().write(4, encode_barrier());
        auto evt = model.execute(0, 16);
        REQUIRE(evt.decoded.type == InstructionType::BARRIER);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    }
}

// ---------------------------------------------------------------------------
// ECALL under a partial mask panics (cause 0x3) instead of retiring the
// warp: the partial-mask gate is a pre-lane-sweep early return, so ECALL's
// normal "mark warp inactive" effect must NOT happen once it panics.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: ECALL under a partial mask panics and does not retire the warp",
          "[functional][divergence][panic]") {
    auto config = make_config();
    FunctionalModel model(config);
    model.instruction_memory().write(0, encode_csrrs_lane_id(1));
    model.instruction_memory().write(1, encode_addi(2, 0, 16));
    model.instruction_memory().write(2, encode_setrpc(1000));
    model.instruction_memory().write(3, encode_blt(1, 2, 1000));
    model.instruction_memory().write(4, encode_ecall());
    for (int i = 0; i < 4; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());

    auto evt = model.execute(0, 16);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    REQUIRE(model.panic_pc() == 16);
    REQUIRE_FALSE(evt.is_ecall);              // never reached the ECALL body
    REQUIRE(model.is_warp_active(0) == true);  // not retired -- panic preempted it
}

// ---------------------------------------------------------------------------
// EBREAK under a partial mask panics with the HARDWARE cause 0x3, not the
// software cause the executing lane's r31 holds -- the partial-mask gate
// preempts EBREAK's own r31 read entirely.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: EBREAK under a partial mask panics with hardware cause 0x3, ignoring r31",
          "[functional][divergence][panic]") {
    auto config = make_config();
    FunctionalModel model(config);
    model.instruction_memory().write(0, encode_addi(31, 0, 999));  // r31 = 999 (decoy)
    model.instruction_memory().write(1, encode_csrrs_lane_id(1));
    model.instruction_memory().write(2, encode_addi(2, 0, 16));
    model.instruction_memory().write(3, encode_setrpc(1000));
    model.instruction_memory().write(4, encode_blt(1, 2, 1000));
    model.instruction_memory().write(5, encode_ebreak());
    for (int i = 0; i < 5; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());

    auto evt = model.execute(0, 20);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);  // 0x3, not 999
    REQUIRE(model.panic_pc() == 20);
    REQUIRE_FALSE(evt.is_ebreak);  // never reached the EBREAK body
}

// ---------------------------------------------------------------------------
// An illegal instruction panics with cause 0x2 under EVERY active mask (spec
// sec 4.8.3): the fault belongs to the instruction's issue on the committed
// path, not to a lane. A registration keyed on one reporting lane would let
// a divergent region whose mask excludes that lane step over an illegal word
// and keep running.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: an illegal instruction panics (cause 0x2) under any active mask",
          "[functional][divergence][panic]") {
    // Opcode 0x7F is unallocated; the word's rd field names x5.
    constexpr uint32_t kIllegalWord = (5u << 7) | 0x7Fu;
    constexpr uint32_t kSentinel = 0x5A5A0000u;

    // 0: x1=lane_id; 4: x2=16; 8: x5=sentinel+lane; 12: SETRPC arm;
    // 16: <branch under test>; 20: the illegal word.
    auto run_to_illegal = [&](FunctionalModel& model, uint32_t branch_word) {
        model.instruction_memory().write(0, encode_csrrs_lane_id(1));
        model.instruction_memory().write(1, encode_addi(2, 0, 16));
        model.instruction_memory().write(2, encode_add(5, 1, 6));
        model.instruction_memory().write(3, encode_setrpc(1000));
        model.instruction_memory().write(4, branch_word);
        model.instruction_memory().write(5, kIllegalWord);
        for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
            model.register_file().write(0, lane, 6, kSentinel);
        }
        for (int i = 0; i < 5; ++i) model.execute(0, i * 4);
        REQUIRE_FALSE(model.is_panicked());
        return model.execute(0, 20);
    };
    auto require_illegal_panic = [&](const FunctionalModel& model, const TraceEvent& evt) {
        REQUIRE(evt.decoded.type == InstructionType::INVALID);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_ILLEGAL_INSTR);
        REQUIRE(model.panic_pc() == 20);
        REQUIRE(model.panic_warp() == 0);
        // The faulting instruction has no architectural effect on any lane.
        for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
            REQUIRE(model.register_file().read(0, lane, 5) == kSentinel + lane);
        }
    };

    auto config = make_config();
    FunctionalModel model(config);

    SECTION("full mask") {
        // BLT x0, x0: never taken on any lane -- uniform, the mask stays full.
        auto evt = run_to_illegal(model, encode_blt(0, 0, 1000));
        REQUIRE(model.active_mask(0) == FULL_MASK);
        require_illegal_panic(model, evt);
    }
    SECTION("partial mask that includes lane 0") {
        // BGE lane, 16: lanes 16-31 take it; the fall-through (lanes 0-15)
        // runs first.
        auto evt = run_to_illegal(model, encode_bge(1, 2, 1000));
        REQUIRE(model.active_mask(0) == lane_range_mask(0, 15));
        require_illegal_panic(model, evt);
    }
    SECTION("partial mask that excludes lane 0") {
        // BLT lane, 16: lanes 0-15 take it; the fall-through (lanes 16-31)
        // runs first, so lane 0 is masked off at the illegal word.
        auto evt = run_to_illegal(model, encode_blt(1, 2, 1000));
        REQUIRE(model.active_mask(0) == lane_range_mask(16, 31));
        require_illegal_panic(model, evt);
    }
}

// ---------------------------------------------------------------------------
// JALR must be uniform (spec sec 2.6, cause 0x4): if active lanes compute
// different targets, the model panics. This needs no divergence at all --
// full-mask lanes computing different targets is already illegal.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: JALR with lane-varying targets panics (cause 0x4)",
          "[functional][divergence][panic]") {
    auto config = make_config();
    FunctionalModel model(config);
    model.instruction_memory().write(0, encode_csrrs_lane_id(1));  // x1 = lane_id (varies)
    model.instruction_memory().write(1, encode_jalr(0, 1, 0));      // target = lane_id
    model.execute(0, 0);
    REQUIRE_FALSE(model.is_panicked());
    model.execute(0, 4);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_NONUNIFORM_JUMP);
    REQUIRE(model.panic_pc() == 4);
    REQUIRE(model.panic_warp() == 0);
}

TEST_CASE("Divergence: JALR with a uniform target does not panic (negative space)",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);
    model.instruction_memory().write(0, encode_addi(1, 0, 100));  // x1 = 100, uniform
    model.instruction_memory().write(1, encode_jalr(0, 1, 0));     // target = 100 for all
    model.execute(0, 0);
    auto evt = model.execute(0, 4);
    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(evt.is_branch);
    REQUIRE(evt.branch_taken);
    REQUIRE(evt.branch_target == 100);
}

// ---------------------------------------------------------------------------
// A divergent branch with NO armed SETRPC panics (cause 0x6,
// PANIC_DIVERGENT_NO_RPC) -- the pass failed to instrument this branch (or
// hand-asm forgot SETRPC). Covers three shapes: no arm at all; an arm
// immediately before (control -- must NOT panic); and an arm that WAS set
// but got cleared by an intervening non-SETRPC instruction (spec sec 2.6:
// "any other instruction clears armed_rpc" -- SETRPC must be the immediately
// preceding instruction, not just "somewhere before").
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: a divergent branch with no armed SETRPC panics (cause 0x6)",
          "[functional][divergence][panic]") {
    SECTION("no SETRPC anywhere before the divergent branch") {
        auto config = make_config();
        FunctionalModel model(config);
        load_program(model, {
            encode_csrrs_lane_id(1),   // 0: x1 = lane_id
            encode_addi(2, 0, 16),     // 4: x2 = 16
            encode_blt(1, 2, 1000),    // 8: divergent, unarmed
        });
        model.execute(0, 0);
        model.execute(0, 4);
        REQUIRE_FALSE(model.is_panicked());
        model.execute(0, 8);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_DIVERGENT_NO_RPC);
        REQUIRE(model.panic_pc() == 8);
    }

    SECTION("SETRPC immediately before the divergent branch -- does NOT panic") {
        auto config = make_config();
        FunctionalModel model(config);
        load_program(model, {
            encode_csrrs_lane_id(1),   // 0
            encode_addi(2, 0, 16),     // 4
            encode_setrpc(1000),       // 8: armed
            encode_blt(1, 2, 1000),    // 12: divergent, armed -- legal
        });
        for (int i = 0; i < 4; ++i) model.execute(0, i * 4);
        REQUIRE_FALSE(model.is_panicked());
    }

    SECTION("an intervening instruction between SETRPC and the branch clears the arm") {
        auto config = make_config();
        FunctionalModel model(config);
        load_program(model, {
            encode_csrrs_lane_id(1),   // 0
            encode_addi(2, 0, 16),     // 4
            encode_setrpc(1000),       // 8: armed
            encode_addi(9, 0, 0),      // 12: unrelated instruction -- clears the arm
            encode_blt(1, 2, 1000),    // 16: divergent, arm was cleared -- panics
        });
        for (int i = 0; i < 4; ++i) model.execute(0, i * 4);
        REQUIRE_FALSE(model.is_panicked());
        model.execute(0, 16);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_DIVERGENT_NO_RPC);
        REQUIRE(model.panic_pc() == 16);
    }
}

// ---------------------------------------------------------------------------
// A uniform branch inside a SETRPC-guarded region has NO stack effect (spec
// sec 2.6): the JOIN it reaches finds nothing tagged with its address (never
// pushed) and is a JOIN_NOP. Binds "uniform overhead is two cheap
// instructions that touch no stack" directly: every event stays full-mask,
// the branch is UNIFORM_BRANCH (never DIVERGE_PUSH), and the JOIN is
// JOIN_NOP (never SWITCH/MERGE).
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: uniform branch inside a SETRPC region has no stack effect",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);
    // 0: SETRPC -> join(16); 4: BEQ x0,x0,+12 (uniformly taken -> 16, skips
    // dead code at 8/12); 16: JOIN (must be a no-op: nothing was pushed);
    // 20: tail; 24: ECALL.
    load_program(model, {
        encode_setrpc(16),          // 0
        encode_beq(0, 0, 12),       // 4  -> target 16
        encode_addi(9, 0, 111),     // 8  dead
        encode_addi(9, 0, 222),     // 12 dead
        encode_join(),              // 16
        encode_addi(10, 0, 55),     // 20
        encode_ecall(),             // 24
    });

    auto events = run_warp(model, 0);
    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(events.size() == 5);  // SETRPC, BEQ, JOIN, ADDI, ECALL (dead code skipped)

    for (const auto& evt : events) {
        REQUIRE(evt.active_mask == FULL_MASK);
    }
    REQUIRE(events[0].decoded.type == InstructionType::SETRPC);
    REQUIRE(events[0].div_outcome == DivergenceOutcome::NONE);
    REQUIRE(events[1].decoded.type == InstructionType::BRANCH);
    REQUIRE(events[1].div_outcome == DivergenceOutcome::UNIFORM_BRANCH);
    REQUIRE(events[1].branch_taken);
    REQUIRE(events[2].decoded.type == InstructionType::JOIN);
    REQUIRE(events[2].div_outcome == DivergenceOutcome::JOIN_NOP);

    REQUIRE(model.register_file().read(0, 0, 9) == 0);    // dead code never ran
    REQUIRE(model.register_file().read(0, 0, 10) == 55);  // tail ran, full mask
}

// ---------------------------------------------------------------------------
// Divergent if/else: not-taken side runs first, then JOIN_SWITCHes to the
// parked taken side, then JOIN_MERGEs back to the full mask. Per-path
// register effects land only in that path's lanes.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: divergent if/else -- not-taken first, JOIN_SWITCH then JOIN_MERGE",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);
    // 0: x1=lane_id; 4: x2=16; 8: SETRPC->join(28); 12: BLT x1,x2->ifblock(24)
    // (divergent: taken=lanes 0-15, active narrows to lanes 16-31 on
    // fallthrough); 16: else body (x3=111); 20: JAL -> join(28); 24: if body
    // (x4=222); 28: JOIN; 32: tail (x5=2*lane_id); 36: ECALL.
    load_program(model, {
        encode_csrrs_lane_id(1),     // 0
        encode_addi(2, 0, 16),       // 4
        encode_setrpc(20),           // 8  -> rpc = 8+20 = 28
        encode_blt(1, 2, 12),        // 12 -> target = 12+12 = 24
        encode_addi(3, 0, 111),      // 16
        encode_jal(0, 8),            // 20 -> target = 20+8 = 28
        encode_addi(4, 0, 222),      // 24
        encode_join(),               // 28
        encode_add(5, 1, 1),         // 32
        encode_ecall(),              // 36
    });

    auto events = run_warp(model, 0);
    REQUIRE_FALSE(model.is_panicked());
    // CSRRS, ADDI, SETRPC, BLT, ADDI(else), JAL, JOIN(switch), ADDI(if),
    // JOIN(merge -- same instruction, second execution), ADD, ECALL. The JAL
    // redirects DIRECTLY to the JOIN, which is what redirects INTO the
    // if-body -- the if-body executes AFTER the first JOIN, not before it.
    REQUIRE(events.size() == 11);

    REQUIRE(events[3].decoded.type == InstructionType::BRANCH);
    REQUIRE(events[3].div_outcome == DivergenceOutcome::DIVERGE_PUSH);
    REQUIRE(events[3].active_mask == FULL_MASK);

    // Not-taken (else) side runs before the parked (if) side -- spec-mandated
    // order, directly observable as execution order here since the test
    // drives PC itself.
    REQUIRE(events[4].pc == 16);
    REQUIRE(events[4].active_mask == lane_range_mask(16, 31));
    REQUIRE(events[7].pc == 24);
    REQUIRE(events[7].active_mask == lane_range_mask(0, 15));

    REQUIRE(events[6].decoded.type == InstructionType::JOIN);
    REQUIRE(events[6].div_outcome == DivergenceOutcome::JOIN_SWITCH);
    REQUIRE(events[6].active_mask == lane_range_mask(16, 31));  // mask AT ENTRY
    REQUIRE(events[6].div_next_pc == 24);

    REQUIRE(events[8].decoded.type == InstructionType::JOIN);
    REQUIRE(events[8].div_outcome == DivergenceOutcome::JOIN_MERGE);
    REQUIRE(events[8].active_mask == lane_range_mask(0, 15));  // mask AT ENTRY
    REQUIRE(events[8].div_next_pc == 32);

    REQUIRE(events[9].active_mask == FULL_MASK);  // fully reconverged tail

    for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t x3 = model.register_file().read(0, lane, 3);
        uint32_t x4 = model.register_file().read(0, lane, 4);
        uint32_t x5 = model.register_file().read(0, lane, 5);
        if (lane < 16) {
            REQUIRE(x3 == 0);
            REQUIRE(x4 == 222);
        } else {
            REQUIRE(x3 == 111);
            REQUIRE(x4 == 0);
        }
        REQUIRE(x5 == 2 * lane);  // reconverged tail computed for every lane
    }
}

// ---------------------------------------------------------------------------
// Compare-chain (spec sec 2.6 worked example 1): b1 diverges (pushes an
// entry tagged J1); on the not-taken side, b2 is uniform (pushes nothing,
// tagged J2). Both paths reconverge through "JOIN J2; JOIN J1". The
// not-taken side's "JOIN J2" is a no-op (top entry is tagged J1, not J2)
// before "JOIN J1" switches to the parked side; the parked side replays the
// same "JOIN J2" no-op before "JOIN J1" finally merges. This is the exact
// CFG shape the armed-rpc scheme was designed to fix (a naive push/pop stack
// desyncs here because the parked path never executed b2's SETRPC).
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: compare-chain -- JOIN no-op when top-of-stack rpc doesn't match",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);
    load_program(model, {
        encode_csrrs_lane_id(1),      // 0
        encode_addi(2, 0, 16),        // 4
        encode_setrpc(28),            // 8  -> J1 = 8+28 = 36
        encode_blt(1, 2, 36),         // 12 -> b1 target = 12+36 = 48 (taken side)
        encode_addi(6, 0, 10),        // 16 marker: reached not-taken side of b1
        encode_setrpc(12),            // 20 -> J2 = 20+12 = 32
        encode_beq(0, 0, 8),          // 24 -> b2 target = 24+8 = 32 (uniform, always taken)
        encode_addi(9, 0, 999),       // 28 dead
        encode_join(),                // 32  [J2]
        encode_join(),                // 36  [J1]
        encode_add(7, 1, 1),          // 40 tail
        encode_ecall(),               // 44
        encode_addi(8, 0, 20),        // 48 marker: reached taken side of b1
        encode_jal(0, -20),           // 52 -> target = 52-20 = 32 (join the shared exit)
    });

    auto events = run_warp(model, 0);
    REQUIRE_FALSE(model.is_panicked());
    // CSRRS,ADDI,SETRPC,BLT(push), ADDI(else marker),SETRPC,BEQ(uniform),
    // JOIN@32(nop),JOIN@36(switch), ADDI(if marker),JAL, JOIN@32(nop),
    // JOIN@36(merge), ADD, ECALL = 15 events.
    REQUIRE(events.size() == 15);

    REQUIRE(events[3].decoded.type == InstructionType::BRANCH);
    REQUIRE(events[3].div_outcome == DivergenceOutcome::DIVERGE_PUSH);

    REQUIRE(events[6].decoded.type == InstructionType::BRANCH);
    REQUIRE(events[6].div_outcome == DivergenceOutcome::UNIFORM_BRANCH);  // b2

    REQUIRE(events[7].pc == 32);
    REQUIRE(events[7].div_outcome == DivergenceOutcome::JOIN_NOP);  // top tagged J1, not J2
    REQUIRE(events[8].pc == 36);
    REQUIRE(events[8].div_outcome == DivergenceOutcome::JOIN_SWITCH);
    REQUIRE(events[8].div_next_pc == 48);

    REQUIRE(events[9].pc == 48);
    REQUIRE(events[9].active_mask == lane_range_mask(0, 15));

    REQUIRE(events[11].pc == 32);
    REQUIRE(events[11].div_outcome == DivergenceOutcome::JOIN_NOP);  // no-op again
    REQUIRE(events[12].pc == 36);
    REQUIRE(events[12].div_outcome == DivergenceOutcome::JOIN_MERGE);
    REQUIRE(events[12].active_mask == lane_range_mask(0, 15));  // mask at entry

    REQUIRE(events[13].active_mask == FULL_MASK);  // reconverged tail

    // The dead instruction after the uniform b2 must NEVER execute -- neither
    // on the not-taken pass (skipped by the uniform branch) nor on the
    // parked-taken pass (which never visits b2 at all).
    REQUIRE(model.register_file().read(0, 0, 9) == 0);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t x6 = model.register_file().read(0, lane, 6);
        uint32_t x8 = model.register_file().read(0, lane, 8);
        uint32_t x7 = model.register_file().read(0, lane, 7);
        if (lane < 16) {
            REQUIRE(x6 == 0);
            REQUIRE(x8 == 20);
        } else {
            REQUIRE(x6 == 10);
            REQUIRE(x8 == 0);
        }
        REQUIRE(x7 == 2 * lane);
    }
}

// ---------------------------------------------------------------------------
// Uniform 64-iteration loop (spec sec 2.6 worked example 2): the in-body
// SETRPC arms every iteration but the loop-continuation branch is uniform
// every single time (all 32 lanes share the same trip count), so NOTHING is
// ever pushed -- stack depth stays 0 for the whole loop. Configured with a
// pathologically small divergence_stack_depth (1) so the exact leak the
// armed-rpc scheme was designed to avoid (one push per iteration that only a
// single terminal JOIN could ever pop) would overflow on iteration 2 if the
// implementation regressed to "SETRPC always pushes."
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: uniform 64-iteration loop keeps stack depth at 0",
          "[functional][divergence]") {
    auto config = make_config();
    config.divergence_stack_depth = 1;
    FunctionalModel model(config);
    // 0: x2=64 (trip); 4: x1=0 (i); .loop(8): x4+=1 (body); 12: x1+=1 (i++);
    // 16: SETRPC->exit(24); 20: BLT x1,x2->loop(8) (uniform every iteration);
    // .exit(24): JOIN; 28: tail; 32: ECALL.
    load_program(model, {
        encode_addi(2, 0, 64),    // 0
        encode_addi(1, 0, 0),     // 4
        encode_addi(4, 4, 1),     // 8   .loop
        encode_addi(1, 1, 1),     // 12
        encode_setrpc(8),         // 16  -> exit = 16+8 = 24
        encode_blt(1, 2, -12),    // 20  -> target = 20-12 = 8
        encode_join(),            // 24  .exit
        encode_add(5, 1, 1),      // 28
        encode_ecall(),           // 32
    });

    auto events = run_warp(model, 0, /*warp=*/0, /*max_steps=*/500);
    REQUIRE_FALSE(model.is_panicked());

    int join_count = 0;
    for (const auto& evt : events) {
        REQUIRE(evt.div_outcome != DivergenceOutcome::DIVERGE_PUSH);
        if (evt.decoded.type == InstructionType::JOIN) {
            ++join_count;
            REQUIRE(evt.div_outcome == DivergenceOutcome::JOIN_NOP);
        }
    }
    REQUIRE(join_count == 1);  // the loop iterates but the exit JOIN fires once

    for (uint32_t lane = 0; lane < 32; ++lane) {
        REQUIRE(model.register_file().read(0, lane, 1) == 64);   // i == 64
        REQUIRE(model.register_file().read(0, lane, 4) == 64);   // body ran 64x
        // x5 = x1 + x1 = 2*i = 128 -- x1 is the (lane-uniform) loop counter
        // here, not lane_id, so this is a constant, not 2*lane.
        REQUIRE(model.register_file().read(0, lane, 5) == 128);
    }
}

// ---------------------------------------------------------------------------
// Ragged loop (spec sec 2.6 worked example 3): lanes exit the loop in
// different iterations. Trip count = lane_id/8 + 1 (groups of 8 lanes exit
// after 1, 2, 3, 4 iterations respectively). Each divergent loop-exit push
// shares the SAME rpc (the exit JOIN's address); the single exit JOIN drains
// them across repeated executions (switch -> re-execute -> merge) until, on
// the last visit, three already-spent entries collapse into ONE JOIN
// execution (the "multiple merges in one JOIN" case the spec calls out).
// Binds: lanes exit at different iterations, final per-lane register state
// is exact, and the mask is full again at the end.
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: ragged loop -- lane-varying trip count drains at one exit JOIN",
          "[functional][divergence]") {
    auto config = make_config();
    FunctionalModel model(config);
    // 0: x1=lane_id; 4: x2=lane_id>>3; 8: x2=x2+1 (trip=1..4); 12: x3=0 (iter);
    // .loop(16): x4+=1 (body); 20: x3+=1 (iter++); 24: SETRPC->exit(32);
    // 28: BLT x3,x2->loop(16); .exit(32): JOIN; 36: tail x5=2*lane; 40: ECALL.
    load_program(model, {
        encode_csrrs_lane_id(1),  // 0
        encode_srli(2, 1, 3),     // 4
        encode_addi(2, 2, 1),     // 8
        encode_addi(3, 0, 0),     // 12
        encode_addi(4, 4, 1),     // 16  .loop
        encode_addi(3, 3, 1),     // 20
        encode_setrpc(8),         // 24  -> exit = 24+8 = 32
        encode_blt(3, 2, -12),    // 28  -> target = 28-12 = 16
        encode_join(),            // 32  .exit
        encode_add(5, 1, 1),      // 36
        encode_ecall(),           // 40
    });

    auto events = run_warp(model, 0, /*warp=*/0, /*max_steps=*/500);
    REQUIRE_FALSE(model.is_panicked());

    std::vector<DivergenceOutcome> branch_outcomes;
    std::vector<DivergenceOutcome> join_outcomes;
    for (const auto& evt : events) {
        if (evt.decoded.type == InstructionType::BRANCH) branch_outcomes.push_back(evt.div_outcome);
        if (evt.decoded.type == InstructionType::JOIN) join_outcomes.push_back(evt.div_outcome);
    }
    // Iterations 1-3 diverge (a wave of lanes exits each time); iteration 4
    // is uniform (every still-active lane exits together).
    REQUIRE(branch_outcomes.size() == 4);
    REQUIRE(branch_outcomes[0] == DivergenceOutcome::DIVERGE_PUSH);
    REQUIRE(branch_outcomes[1] == DivergenceOutcome::DIVERGE_PUSH);
    REQUIRE(branch_outcomes[2] == DivergenceOutcome::DIVERGE_PUSH);
    REQUIRE(branch_outcomes[3] == DivergenceOutcome::UNIFORM_BRANCH);

    // Exit JOIN fires 4 times: three switches (draining one wave at a time
    // back into the loop) and a final merge that collapses all three spent
    // entries in a single execution.
    REQUIRE(join_outcomes.size() == 4);
    REQUIRE(join_outcomes[0] == DivergenceOutcome::JOIN_SWITCH);
    REQUIRE(join_outcomes[1] == DivergenceOutcome::JOIN_SWITCH);
    REQUIRE(join_outcomes[2] == DivergenceOutcome::JOIN_SWITCH);
    REQUIRE(join_outcomes[3] == DivergenceOutcome::JOIN_MERGE);

    // Mask fully restored at the end -- the tail instruction after the exit
    // JOIN must see every lane active.
    bool found_tail = false;
    for (const auto& evt : events) {
        if (evt.decoded.type == InstructionType::ALU_R) {  // the x5 = x1+x1 tail
            REQUIRE(evt.active_mask == FULL_MASK);
            found_tail = true;
        }
    }
    REQUIRE(found_tail);

    for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t expected_trip = (lane / 8) + 1;
        REQUIRE(model.register_file().read(0, lane, 4) == expected_trip);  // body ran exactly trip times
        REQUIRE(model.register_file().read(0, lane, 3) == expected_trip);  // iter counter matches
        REQUIRE(model.register_file().read(0, lane, 5) == 2 * lane);       // reconverged tail
    }
}

// ---------------------------------------------------------------------------
// Reconvergence-stack overflow (spec sec 2.6, cause 0x5): with a
// pathologically small configured depth, the (depth+1)-th divergent push
// panics while the first `depth` succeed -- an exact boundary check, not an
// approximate "eventually panics".
// ---------------------------------------------------------------------------
TEST_CASE("Divergence: reconvergence-stack overflow panics at exactly depth+1 pushes (cause 0x5)",
          "[functional][divergence][panic]") {
    auto config = make_config();
    config.divergence_stack_depth = 2;
    FunctionalModel model(config);
    // Three successive divergent branches, each armed by its own immediately
    // preceding SETRPC, splitting on successive bits of lane_id so each one
    // is genuinely divergent within the currently-active set.
    load_program(model, {
        encode_csrrs_lane_id(1),   // 0:  x1 = lane_id
        encode_andi(2, 1, 1),      // 4:  x2 = bit0
        encode_setrpc(1000),       // 8
        encode_bne(2, 0, 1000),    // 12: divergent on bit0 -- push #1 (depth 1/2)
        encode_srli(3, 1, 1),      // 16: x3 = lane_id >> 1
        encode_andi(4, 3, 1),      // 20: x4 = bit1
        encode_setrpc(1000),       // 24
        encode_bne(4, 0, 1000),    // 28: divergent on bit1 among evens -- push #2 (depth 2/2, at capacity)
        encode_srli(5, 3, 1),      // 32: x5 = lane_id >> 2
        encode_andi(6, 5, 1),      // 36: x6 = bit2
        encode_setrpc(1000),       // 40
        encode_bne(6, 0, 1000),    // 44: divergent on bit2 -- push #3 -- OVERFLOW
    });

    for (int i = 0; i < 8; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());  // exactly 2 pushes so far, at capacity but not over

    for (int i = 8; i < 11; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());

    model.execute(0, 44);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_DIV_STACK_OVERFLOW);
    REQUIRE(model.panic_pc() == 44);
    REQUIRE(model.panic_warp() == 0);
}
