// Full-pipeline integration tests for the SFU rework (spec sec 2.3), phase E.
//
// test_sfu.cpp exercises sfu_evaluate()/the decoder in isolation; test_sfu_
// timing.cpp exercises SfuUnit with hand-built DispatchInput, bypassing
// Decoder::decode() and the scheduler's fetch->issue->operand-collect path
// entirely. Neither runs a real assembled program through
// TimingModel::run() end to end. These tests do: fetch -> decode -> issue
// (warp scheduler) -> operand collect -> SfuUnit -> writeback, on a small
// hand-encoded program, with the bringup image loaded into the lookup table.
//
// Spec oracle: resources/gpu_architectural_spec.md sec 2.3 (formats,
// saturation identities) and sec 4.8.3 (illegal-encoding rules, the
// documented model-divergence caveat for cause 0x2).

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/sfu_descriptor.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/types.h"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace gpu_sim;

#ifndef SFU_BRINGUP_IMAGE_PATH
#error "SFU_BRINGUP_IMAGE_PATH must be defined by the build system"
#endif

namespace {

// SFU function IDs (spec sec 2.3.2 locked table); mirrors test_sfu.cpp.
enum Fid : uint8_t {
    FID_RAW = 0, FID_EXP2NEG = 1, FID_RECIP = 2, FID_RSQRT = 3,
    FID_SILU = 4, FID_GELU = 5, FID_SIGMOID = 6, FID_TANH = 7,
    FID_LOG2 = 8, FID_SIN = 9, FID_COS = 10, FID_RECIP_NORM = 11,
};

std::vector<uint32_t> read_le_u32_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot open ") + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
    if (bytes.size() % 4 != 0) throw std::runtime_error("file size not a multiple of 4");
    std::vector<uint32_t> words(bytes.size() / 4);
    for (size_t i = 0; i < words.size(); ++i) {
        words[i] = static_cast<uint32_t>(bytes[4 * i]) |
                   (static_cast<uint32_t>(bytes[4 * i + 1]) << 8) |
                   (static_cast<uint32_t>(bytes[4 * i + 2]) << 16) |
                   (static_cast<uint32_t>(bytes[4 * i + 3]) << 24);
    }
    return words;
}

// Writes the bringup image into `model`'s lookup table. Must be called AFTER
// init_kernel() -- init_kernel may clear the table (see the identical
// re-write dance in test_integration.cpp's TLOOKUP test).
void load_bringup_image_into(FunctionalModel& model, LookupTable* host_mirror = nullptr) {
    std::vector<uint32_t> words = read_le_u32_file(SFU_BRINGUP_IMAGE_PATH);
    REQUIRE(words.size() == sfu::kImageWords);
    for (uint32_t i = 0; i < words.size(); ++i) {
        model.lookup_table().write(i, words[i]);
        if (host_mirror) host_mirror->write(i, words[i]);
    }
}

// ---- Instruction encoders (mirrors test_integration.cpp / test_sfu_timing.cpp) ----

uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
    uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) |
           (b4_1 << 8) | (b11 << 7) | opcode;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t EBREAK() { return i_type(1, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t TLOOKUP(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_TLOOKUP_RAW, rd, isa::OP_TLOOKUP);
}
uint32_t SFU(uint32_t rd, uint32_t rs1, uint8_t func_id) {
    return i_type(func_id, rs1, isa::FUNCT3_SFU, rd, isa::OP_TLOOKUP);
}
// A "custom-1, illegal" word with an arbitrary reserved funct3 (2..7).
uint32_t SFU_ILLEGAL_FUNCT3(uint32_t rd, uint32_t rs1, uint32_t funct3, int32_t imm) {
    return i_type(imm, rs1, funct3, rd, isa::OP_TLOOKUP);
}
// An SFU word (funct3=1) with a nonzero bit somewhere in imm12[11:4].
uint32_t SFU_NONZERO_UPPER_IMM(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SFU, rd, isa::OP_TLOOKUP);
}
uint32_t encode_csrrs_lane_id(uint32_t rd) {
    return i_type(isa::CSR_LANE_ID, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
uint32_t encode_setrpc(int32_t rpc_offset) {
    return b_type(rpc_offset, 0, 0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
}
uint32_t encode_join() {
    return i_type(0, 0, isa::FUNCT3_JOIN, 0, isa::OP_TENSOR);
}
uint32_t encode_blt(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BLT, isa::OP_BRANCH);
}

uint32_t floor_log2(uint32_t u) {
    uint32_t e = 0;
    while (u > 1u) { u >>= 1; ++e; }
    return e;
}

// Small single-warp fixture, mirroring IntegrationFixture in test_integration.cpp.
struct SfuFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    explicit SfuFixture(uint32_t num_warps = 1) : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 2;
        model = FunctionalModel(config);
    }

    void load_program(const std::vector<uint32_t>& instrs) {
        for (size_t i = 0; i < instrs.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i), instrs[i]);
        }
        model.init_kernel(config);
    }

    uint64_t run(uint64_t max_cycles = 50000) {
        TimingModel timing(config, model, stats);
        timing.run(max_cycles);
        return timing.cycle_count();
    }

    uint32_t reg(uint32_t warp, uint32_t lane, uint32_t r) const {
        return model.register_file().read(warp, lane, r);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// 1. End-to-end mixed-FID program through the full pipeline. Every source
//    operand comes from a real register written by a preceding ADDI (so a
//    wrong operand-collect wiring would show up as a wrong result), and the
//    per-FID Stats counters are populated by SfuUnit::commit() inside the
//    timing model -- NOT by the functional oracle -- so a broken per-FID
//    stat mapping reached through the real decode/dispatch path (as opposed
//    to test_sfu_timing.cpp's hand-built DispatchInput) would be caught here.
// ---------------------------------------------------------------------------
TEST_CASE("SFU integration: mixed-FID program (+ interleaved raw TLOOKUP) matches "
          "the golden evaluator and per-FID counters", "[sfu][integration]") {
    SfuFixture f;

    // Operands are all real ADDI-loaded register values -- a wrong operand-
    // collect wiring shows up as a wrong result. NOTE: ADDI's imm12 is a
    // SIGNED 12-bit immediate (range [-2048, 2047]); every operand below is
    // deliberately kept in-range (unlike a naive "any u32" choice -- an
    // out-of-range literal here would silently truncate at encode time and
    // the test would be comparing against the wrong operand, not exercising
    // a pipeline bug. This is a real trap: an earlier draft of this test used
    // 90000/12345/(5<<11) here and got spurious mismatches from truncation,
    // not from the pipeline.)
    //
    // x1 <- 1024 (EXP2NEG operand); x2 <- SFU(EXP2NEG, x1)
    // x3 <- 1500 (RSQRT operand, generic, non-corner); x4 <- SFU(RSQRT, x3)
    // x5 <- 768 (SILU operand, Q4.11, well below the +-8 overflow bound); x6 <- SFU(SILU, x5)
    // x7 <- 2000 (RECIP_NORM operand, generic); x8 <- SFU(RECIP_NORM, x7)
    // x9 <- 17 (raw TLOOKUP index); x10 <- TLOOKUP[x9 + 0]
    f.load_program({
        ADDI(1, 0, 1024),
        SFU(2, 1, FID_EXP2NEG),
        ADDI(3, 0, 1500),
        SFU(4, 3, FID_RSQRT),
        ADDI(5, 0, 768),
        SFU(6, 5, FID_SILU),
        ADDI(7, 0, 2000),
        SFU(8, 7, FID_RECIP_NORM),
        ADDI(9, 0, 17),
        TLOOKUP(10, 9, 0),
        ECALL(),
    });

    // Host-side mirror of the same image, so the expected values are computed
    // independently of the model's internal table (still the same bytes, but
    // exercised through the public sfu_evaluate() API rather than trusting
    // whatever the model's LookupTable happened to end up holding).
    LookupTable mirror(sfu::kTableWords);
    load_bringup_image_into(f.model, &mirror);

    f.run();

    REQUIRE_FALSE(f.model.is_panicked());
    CHECK(f.reg(0, 0, 2) == sfu_evaluate(mirror, FID_EXP2NEG, 1024));
    CHECK(f.reg(0, 0, 4) == sfu_evaluate(mirror, FID_RSQRT, 1500));
    CHECK(f.reg(0, 0, 6) == sfu_evaluate(mirror, FID_SILU, 768));
    CHECK(f.reg(0, 0, 8) == sfu_evaluate(mirror, FID_RECIP_NORM, 2000));
    CHECK(f.reg(0, 0, 10) == sfu_evaluate(mirror, FID_RAW, 17));

    // Per-FID stats: exactly one instruction landed in each FID's slot, and
    // the raw TLOOKUP landed in slot 0 -- not merged into any of the SFU FIDs.
    CHECK(f.stats.sfu_stats.instructions == 5u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_EXP2NEG] == 1u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_RSQRT] == 1u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_SILU] == 1u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_RECIP_NORM] == 1u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_RAW] == 1u);
    // No stray increments on FIDs never issued.
    CHECK(f.stats.sfu_stats.func_instructions[FID_GELU] == 0u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_SIGMOID] == 0u);
}

// ---------------------------------------------------------------------------
// 2. Documented saturation corners (spec sec 2.3.1: "EXP2NEG(0)", "RECIP(1)",
//    and "RSQRT(1)] all saturate to 65535") plus the RECIP_NORM (e<<16)|mant
//    pack on a power-of-two and a mid-octave input, all through the full
//    pipeline (real ADDI-loaded operands, real writeback).
// ---------------------------------------------------------------------------
TEST_CASE("SFU integration: documented saturation corners through the full model",
          "[sfu][integration]") {
    SfuFixture f;
    // x1<-0; x2<-EXP2NEG(x1)      expect 65535 (Q0.16 output -- the saturated
    //                             mantissa IS the final register value here).
    // x3<-1; x4<-RECIP(x3)        expect 65535 << 15 = 2147450880
    // x5<-1; x6<-RSQRT(x5)        expect 65535 << 15 = 2147450880
    //   RECIP/RSQRT's output format is Q0.31, not Q0.16: spec sec 2.3.1 says
    //   "EXP2NEG(0), RECIP(1), and RSQRT(1) all saturate to 65535", which
    //   describes the shared pre-shift INTERPOLANT/mantissa saturation, not
    //   literally the final register value for every function -- EXP2NEG's
    //   SHR_I keeps the result in Q0.16 (so 65535 the mantissa IS 65535 the
    //   output), but RECIP/RSQRT's SHR_E(_HALF) POST mode then left-shifts
    //   that saturated mantissa into Q0.31: for u=1, e=floor_log2(1)=0, so
    //   SHR_E's sh = e-15 = -15 -> y = interp << 15 = 65535 << 15 =
    //   2147450880 (0x7fff8000). This is exactly the RECIP_NORM/RECIP
    //   identity already cross-checked below (mant << (15-e) at e=0) applied
    //   to the saturated mantissa -- not a re-derivation via sfu_evaluate(),
    //   but the same spec formula (sec 2.3.1's SHR_E definition) worked
    //   through by hand for this specific corner.
    // x7<-256 (2^8, power-of-two); x8<-RECIP_NORM(x7); x9<-RECIP(x7)
    // x10<-300 (mid-octave, between 256 and 512); x11<-RECIP_NORM(x10)
    f.load_program({
        ADDI(1, 0, 0),
        SFU(2, 1, FID_EXP2NEG),
        ADDI(3, 0, 1),
        SFU(4, 3, FID_RECIP),
        ADDI(5, 0, 1),
        SFU(6, 5, FID_RSQRT),
        ADDI(7, 0, 256),
        SFU(8, 7, FID_RECIP_NORM),
        SFU(9, 7, FID_RECIP),
        ADDI(10, 0, 300),
        SFU(11, 10, FID_RECIP_NORM),
        ECALL(),
    });
    load_bringup_image_into(f.model);
    f.run();

    REQUIRE_FALSE(f.model.is_panicked());
    CHECK(f.reg(0, 0, 2) == 65535u);          // EXP2NEG(0): Q0.16, saturation is the output.
    CHECK(f.reg(0, 0, 4) == (65535u << 15));  // RECIP(1): saturated mantissa shifted into Q0.31.
    CHECK(f.reg(0, 0, 6) == (65535u << 15));  // RSQRT(1): same, via SHR_E_HALF at e=0.

    // RECIP_NORM(256): power-of-two, e == 8 exactly, mantissa is RECIP's
    // pre-shift interpolant (RECIP == mant << (15-e) for e <= 15).
    {
        const uint32_t rn = f.reg(0, 0, 8);
        const uint32_t rec = f.reg(0, 0, 9);
        const uint32_t e = rn >> 16;
        const uint32_t mant = rn & 0xFFFFu;
        CHECK(e == floor_log2(256u));
        REQUIRE(e == 8u);
        CHECK(rec == (mant << (15 - e)));
    }
    // RECIP_NORM(300): mid-octave (not a power of two), e == 8 still (300 is
    // in [256, 512)) -- the packed exponent binds to the octave, not the
    // exact value.
    {
        const uint32_t rn = f.reg(0, 0, 11);
        const uint32_t e = rn >> 16;
        CHECK(e == floor_log2(300u));
        REQUIRE(e == 8u);
    }
}

// ---------------------------------------------------------------------------
// 3. Illegal encodings and the panic path (spec sec 4.8.3). IMPORTANT: the
//    spec explicitly documents a model-divergence caveat here -- cause 0x2
//    (illegal instruction) is latched by the FUNCTIONAL model but the TIMING
//    model deliberately does NOT observe it (warp_scheduler.cpp's INVALID
//    handling: "deliberately NOT run through func_model_.execute()... the
//    timing model, by contract, does not raise that panic"). So there are
//    two distinct, correct assertions -- NOT one "full model panics" claim:
//      (a) FunctionalModel::execute() on the illegal word DOES latch cause
//          0x2 (the gap the task description asked to check: existing tests
//          only assert Decoder::decode() type, never that executing it
//          actually panics).
//      (b) A full TimingModel run containing the same illegal word does NOT
//          halt on it -- it retires silently and the run completes normally,
//          matching the documented contract exactly (a regression lock on
//          the documented gap, not evidence of a bug).
// ---------------------------------------------------------------------------
TEST_CASE("SFU integration: SFU word with nonzero imm12[11:4] latches illegal-instruction "
          "panic (cause 0x2) in the FUNCTIONAL model", "[sfu][panic]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel model(config);

    // imm12 = 0x010: bit 4 set, func_id nibble (bits 3:0) = 0 -- decodes
    // illegal per spec sec 2.3/4.8.3 ("imm12[11:4] reserved-zero").
    model.instruction_memory().write(0, SFU_NONZERO_UPPER_IMM(5, 0, 0x010));
    model.init_kernel(config);

    REQUIRE_FALSE(model.is_panicked());
    model.execute(0, 0);
    REQUIRE(model.is_panicked());
    CHECK(model.panic_warp() == 0);
    CHECK(model.panic_cause() == isa::PANIC_ILLEGAL_INSTR);
    CHECK(model.panic_pc() == 0);
}

TEST_CASE("SFU integration: custom-1 funct3 in [2,7] latches illegal-instruction panic "
          "(cause 0x2) in the FUNCTIONAL model", "[sfu][panic]") {
    for (uint32_t f3 = 2; f3 <= 7; ++f3) {
        SimConfig config;
        config.num_warps = 1;
        config.start_pc = 0;
        FunctionalModel model(config);

        model.instruction_memory().write(0, SFU_ILLEGAL_FUNCT3(5, 0, f3, 0));
        model.init_kernel(config);

        INFO("funct3=" << f3);
        model.execute(0, 0);
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_ILLEGAL_INSTR);
    }
}

TEST_CASE("SFU integration: illegal SFU/custom-1 encodings do NOT halt a full TimingModel "
          "run (documented model-divergence gap, spec sec 4.8.3)", "[sfu][integration][panic]") {
    // Same illegal SFU word as above, but run through the FULL pipeline this
    // time, followed by ordinary instructions and an EBREAK. If the timing
    // model ever started observing cause 0x2 (partially fixing the gap
    // without updating this contract), the run would halt at the illegal
    // word's PC instead of reaching the EBREAK -- this test pins the CURRENT
    // documented behavior so such a change is a visible, deliberate decision.
    SfuFixture f;
    f.load_program({
        SFU_NONZERO_UPPER_IMM(5, 0, 0x010),  // illegal: imm12[11:4] != 0
        SFU_ILLEGAL_FUNCT3(6, 0, 4, 0),      // illegal: custom-1 funct3=4
        ADDI(7, 0, 0x42),                    // must still execute afterward
        EBREAK(),
    });

    const uint64_t cycles = f.run(1000);

    CHECK(cycles < 1000);            // reached EBREAK, did not spin
    CHECK(f.reg(0, 0, 7) == 0x42u);  // instructions after the illegal words retired
    // The FUNCTIONAL model's is_panicked() is irrelevant here by design: the
    // scheduler never calls func_model_.execute() on an INVALID-decoded
    // instruction (see warp_scheduler.cpp), so it never gets set by the
    // illegal words in the first place. EBREAK is what ultimately halts the
    // run, exactly as EBREAK would with no illegal words present at all.
}

// ---------------------------------------------------------------------------
// 4. SFU under a divergent active mask (spec sec 2.6: masking applies to all
//    execution units). None of the generic divergence tests
//    (test_divergence_functional.cpp) exercise an SFU op; add a targeted
//    case here: diverge, execute SFU on the taken side, reconverge, and
//    assert the NOT-taken lanes' destination register is untouched.
// ---------------------------------------------------------------------------
TEST_CASE("SFU integration: inactive lanes are not written by an SFU op under a "
          "partial mask", "[sfu][divergence]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.kernel_args[1] = 16;  // threshold: lanes < 16 vs >= 16
    FunctionalModel model(config);

    // 0x00: x1 <- lane_id
    // 0x04: SETRPC join (arm reconvergence so the branch diverges, not panics)
    // 0x08: BLT x1, x2(=16), taken -> lanes 0..15 park; active narrows to 16..31
    // 0x0c: x3 <- 100 (SFU operand, uniform across the still-active lanes)
    // 0x10: x20 <- SFU(EXP2NEG, x3)   -- only lanes 16..31 are active here
    // 0x14: join: JOIN
    LookupTable mirror(sfu::kTableWords);
    {
        std::vector<uint32_t> words = read_le_u32_file(SFU_BRINGUP_IMAGE_PATH);
        for (uint32_t i = 0; i < words.size(); ++i) mirror.write(i, words[i]);
    }

    model.instruction_memory().write(0, encode_csrrs_lane_id(1));
    model.instruction_memory().write(1, encode_setrpc(0x14 - 0x04));
    model.instruction_memory().write(2, encode_blt(1, 2, 0x10 - 0x08));
    model.instruction_memory().write(3, ADDI(3, 0, 100));
    model.instruction_memory().write(4, SFU(20, 3, FID_EXP2NEG));
    model.instruction_memory().write(5, encode_join());
    model.init_kernel(config);
    load_bringup_image_into(model);

    for (int step = 0; step < 6; ++step) {
        uint32_t pc = static_cast<uint32_t>(step) * 4;
        model.execute(0, pc);
    }
    REQUIRE_FALSE(model.is_panicked());

    const uint32_t expected = sfu_evaluate(mirror, FID_EXP2NEG, 100);
    REQUIRE(expected != 0u);  // sanity: a real, nonzero result value
    for (uint32_t lane = 16; lane < 32; ++lane) {
        CHECK(model.register_file().read(0, lane, 20) == expected);
    }
    for (uint32_t lane = 0; lane < 16; ++lane) {
        CHECK(model.register_file().read(0, lane, 20) == 0u);  // never written
    }
}

// ---------------------------------------------------------------------------
// 5. SFU to x0 through the FULL model (test_sfu_timing.cpp and
//    test_x0_no_writeback.cpp both cover this at the unit level with a
//    hand-built DispatchInput; neither runs it through TimingModel::run()).
//    Asserts the destination stays architecturally zero AND that the op does
//    not stall/hang the pipeline (a broken x0 scoreboard-clear could wedge
//    the warp forever waiting on a "pending" x0 destination).
// ---------------------------------------------------------------------------
TEST_CASE("SFU integration: SFU op to x0 completes with no writeback effect through "
          "the full model", "[sfu][integration][x0]") {
    SfuFixture f;
    f.load_program({
        ADDI(1, 0, 1024),
        SFU(0, 1, FID_EXP2NEG),  // rd = x0: discarded
        ADDI(2, 0, 0x99),        // must still execute after the x0 op drains
        ECALL(),
    });
    load_bringup_image_into(f.model);

    const uint64_t cycles = f.run(2000);

    REQUIRE_FALSE(f.model.is_panicked());
    CHECK(cycles < 2000);              // did not hang waiting on x0's scoreboard slot
    CHECK(f.reg(0, 0, 0) == 0u);       // x0 always reads 0
    CHECK(f.reg(0, 0, 2) == 0x99u);    // program continued normally
    CHECK(f.stats.sfu_stats.instructions == 1u);
    CHECK(f.stats.sfu_stats.func_instructions[FID_EXP2NEG] == 1u);
}
