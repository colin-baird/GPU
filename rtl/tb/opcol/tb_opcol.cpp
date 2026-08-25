// Smoke TB for opcol, the single-slot operand-collect stage (spec §4.4):
// the uniform 1-cycle gather's sideband rank and GPRF read drive, and the
// §4.7 writeback-stall freeze. `wb_stall_q` is REGISTERED backward from the
// arbiter: high means THIS cycle's edge is frozen. The reference is a
// two-register mirror hand-derived from the spec's schedule — issue face at
// N+1 drives the read ports combinationally and lands in the dispatch rank at
// N+2 — never the DUT and never the simulator.
//
// Hazards guarded as counterfactuals: a stage that kept its read enables up
// through a frozen cycle would let the banks accept a new address and drop
// the held presentation's operands; a stage that gated its valid but not its
// bundle capture would overwrite a held sideband with the frozen issue
// face's next op after the freeze cleared.
#include "catch.hpp"

#include "Vopcol.h"
#include "verilated.h"

#include "dispatch_tb_common.h"

#include <cstdint>
#include <cstdlib>

namespace {

using dispatch_tb::Bundle;
using dispatch_tb::Rng;
using dispatch_tb::Unit;

void tick(Vopcol& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

void reset(Vopcol& dut) {
    dut.rst_n = 0;
    dut.is_valid_q = 0;
    dut.wb_stall_q = 0;
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
}

void drive_issue(Vopcol& dut, const Bundle& b) {
    uint32_t words[dispatch_tb::kBundleWords];
    dispatch_tb::pack_bundle(b, words);
    for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
        dut.is_bundle_q[i] = words[i];
    }
    dut.is_valid_q = 1;
}

Bundle dp_bundle(Vopcol& dut) {
    uint32_t words[dispatch_tb::kBundleWords];
    for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
        words[i] = dut.dp_bundle_q[i];
    }
    return dispatch_tb::unpack_bundle(words);
}

Bundle random_bundle(Rng& rng) {
    Bundle b;
    b.warp = rng.below(dispatch_tb::kNumWarps);
    b.pc = rng.next();
    b.unit = static_cast<Unit>(rng.below(8));
    b.op = rng.below(1u << 10);
    b.has_rd = (rng.next() & 1) != 0;
    b.rd = rng.below(32);
    b.rs1 = rng.below(32);
    b.rs2 = rng.below(32);
    b.imm = rng.next();
    b.active_mask = rng.next();
    return b;
}

void expect_bundle_eq(const Bundle& got, const Bundle& want) {
    CHECK(got.warp == want.warp);
    CHECK(got.pc == want.pc);
    CHECK(got.unit == want.unit);
    CHECK(got.op == want.op);
    CHECK(got.has_rd == want.has_rd);
    CHECK(got.rd == want.rd);
    CHECK(got.rs1 == want.rs1);
    CHECK(got.rs2 == want.rs2);
    CHECK(got.imm == want.imm);
    CHECK(got.active_mask == want.active_mask);
}

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0xC01Du;
}

}  // namespace

TEST_CASE("opcol: reset leaves the dispatch face invalid") {
    Vopcol dut;
    reset(dut);
    dut.eval();
    CHECK(dut.dp_valid_q == 0);
    CHECK(dut.gr_en_a == 0);
    CHECK(dut.gr_en_b == 0);
}

TEST_CASE("opcol: one issue reads the GPRF this cycle and dispatches next") {
    Vopcol dut;
    reset(dut);

    Bundle b;
    b.warp = 5;
    b.pc = 0x1234;
    b.unit = Unit::kAlu;
    b.has_rd = true;
    b.rd = 7;
    b.rs1 = 3;
    b.rs2 = 19;
    b.active_mask = 0x0F0F0F0Fu;
    drive_issue(dut, b);
    dut.eval();

    // The read drive is combinational off the presented face (§4.4's
    // single-cycle gather): both ports, {warp, rs} addressing.
    CHECK(dut.gr_en_a == 1);
    CHECK(dut.gr_en_b == 1);
    CHECK(dut.gr_warp_a == b.warp);
    CHECK(dut.gr_reg_a == b.rs1);
    CHECK(dut.gr_warp_b == b.warp);
    CHECK(dut.gr_reg_b == b.rs2);
    CHECK(dut.dp_valid_q == 0);

    tick(dut);
    dut.is_valid_q = 0;
    dut.eval();
    CHECK(dut.dp_valid_q == 1);
    expect_bundle_eq(dp_bundle(dut), b);
    CHECK(dut.gr_en_a == 0);

    // No new issue: the presentation falls the following cycle (the sim's
    // re-staged-empty output slot).
    tick(dut);
    dut.eval();
    CHECK(dut.dp_valid_q == 0);
}

TEST_CASE("opcol: back-to-back issues stream at one per cycle") {
    Vopcol dut;
    reset(dut);
    Rng rng(tb_seed());

    Bundle prev;
    bool have_prev = false;
    for (int i = 0; i < 5; i++) {
        Bundle b = random_bundle(rng);
        drive_issue(dut, b);
        dut.eval();
        if (have_prev) {
            CHECK(dut.dp_valid_q == 1);
            expect_bundle_eq(dp_bundle(dut), prev);
        }
        tick(dut);
        prev = b;
        have_prev = true;
    }
    dut.is_valid_q = 0;
    dut.eval();
    CHECK(dut.dp_valid_q == 1);
    expect_bundle_eq(dp_bundle(dut), prev);
}

TEST_CASE("opcol: the writeback stall freezes the rank and the read drive") {
    Vopcol dut;
    reset(dut);
    Rng rng(tb_seed() ^ 0x5711u);

    // Land op1 in the dispatch rank.
    Bundle op1 = random_bundle(rng);
    drive_issue(dut, op1);
    tick(dut);

    // Present op2 under a 3-cycle freeze: the producer (this TB, standing in
    // for the scheduler) holds the face frozen, the stage holds op1 and
    // reads nothing.
    Bundle op2 = random_bundle(rng);
    drive_issue(dut, op2);
    dut.wb_stall_q = 1;
    for (int i = 0; i < 3; i++) {
        dut.eval();
        CHECK(dut.gr_en_a == 0);
        CHECK(dut.gr_en_b == 0);
        CHECK(dut.dp_valid_q == 1);
        expect_bundle_eq(dp_bundle(dut), op1);
        tick(dut);
    }

    // The freeze clears: the held presentation re-reads and dispatches on the
    // normal schedule.
    dut.wb_stall_q = 0;
    dut.eval();
    CHECK(dut.gr_en_a == 1);
    CHECK(dut.gr_reg_a == op2.rs1);
    CHECK(dut.gr_reg_b == op2.rs2);
    expect_bundle_eq(dp_bundle(dut), op1);
    tick(dut);
    dut.is_valid_q = 0;
    dut.eval();
    CHECK(dut.dp_valid_q == 1);
    expect_bundle_eq(dp_bundle(dut), op2);
}

TEST_CASE("opcol: a dispatched SYSTEM op retires its warp beside the face") {
    // §6.5: the hardware marks the warp inactive AT DISPATCH, so the
    // retirement pulse belongs to the dispatch rank — same edge, same freeze,
    // one non-frozen cycle wide. UNIT_SYSTEM identifies ECALL exactly: every
    // other SYSTEM-opcode instruction is issue-consumed by the scheduler
    // (§4.3) and never reaches a dispatch face.
    Vopcol dut;
    reset(dut);

    Bundle e;
    e.warp = 6;
    e.unit = Unit::kSystem;
    e.has_rd = false;
    drive_issue(dut, e);
    dut.eval();
    CHECK(dut.deact_valid_q == 0);   // not yet dispatched

    tick(dut);
    Bundle alu;
    alu.warp = 2;
    alu.unit = Unit::kAlu;
    alu.has_rd = true;
    alu.rd = 4;
    drive_issue(dut, alu);
    dut.eval();
    CHECK(dut.dp_valid_q == 1);
    CHECK(dut.deact_valid_q == 1);
    CHECK(dut.deact_warp_q == e.warp);

    // The freeze holds the rank, so the pulse holds with it — its consumer is
    // frozen by the same wire and consumes it exactly once.
    dut.wb_stall_q = 1;
    for (int i = 0; i < 2; i++) {
        dut.eval();
        CHECK(dut.deact_valid_q == 1);
        CHECK(dut.deact_warp_q == e.warp);
        tick(dut);
    }
    dut.wb_stall_q = 0;
    tick(dut);
    dut.is_valid_q = 0;
    dut.eval();
    // The ALU op dispatched: the face falls with the rank it rides on.
    CHECK(dut.dp_valid_q == 1);
    CHECK(dut.deact_valid_q == 0);
}

TEST_CASE("opcol: randomized issue/stall stream matches the mirror") {
    Vopcol dut;
    reset(dut);
    Rng rng(tb_seed() ^ 0xA11Du);

    // The two-register reference mirror.
    bool ref_valid = false;
    Bundle ref_bundle;

    bool face_valid = false;
    Bundle face_bundle;

    for (int cycle = 0; cycle < 2000; cycle++) {
        // The producer only moves the face on a non-frozen cycle (the
        // scheduler's own freeze rule); the freeze is random.
        const bool stall = rng.below(4) == 0;
        if (!stall) {
            face_valid = rng.below(3) != 0;
            if (face_valid) face_bundle = random_bundle(rng);
        }
        if (face_valid) {
            drive_issue(dut, face_bundle);
        } else {
            dut.is_valid_q = 0;
        }
        dut.wb_stall_q = stall ? 1 : 0;
        dut.eval();

        // Combinational read drive this cycle.
        CHECK(dut.gr_en_a == ((face_valid && !stall) ? 1 : 0));
        if (face_valid && !stall) {
            CHECK(dut.gr_warp_a == face_bundle.warp);
            CHECK(dut.gr_reg_a == face_bundle.rs1);
            CHECK(dut.gr_reg_b == face_bundle.rs2);
        }
        // Registered dispatch face from the mirror.
        CHECK(dut.dp_valid_q == (ref_valid ? 1 : 0));
        if (ref_valid) expect_bundle_eq(dp_bundle(dut), ref_bundle);

        tick(dut);
        if (!stall) {
            ref_valid = face_valid;
            if (face_valid) ref_bundle = face_bundle;
        }
    }
}
