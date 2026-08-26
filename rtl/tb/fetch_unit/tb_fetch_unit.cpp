// Smoke TB for fetch_unit (spec §4.2, rtl/core/fetch_unit.sv): the fetch
// stage's PC file, round-robin eligibility scan, static branch predictor,
// redirect apply and fetch->decode register sideband, driven at the UNIT top
// where decode's committed state (`busy_q` / `pend_oh_q` / `occ_q`) and the
// instruction memory's read port are pins.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the front end is in its
// exploration window, so the directed L1 suite, its SVA and the lockstep
// against `FetchStage` are owed at settle).
//
// Every expectation below is hand-derived from SPEC §4.2 (the round-robin
// scan and its unconditional pointer advance, the eligibility gate with its
// in-flight accounting, the static prediction policy, decode backpressure,
// and the four-part redirect apply), §6.2 step 4 (launch), §6.5 (ECALL
// retirement) and §6.6 (reset leaves warps inactive), together with
// `prim_ram_sdp`'s documented one-cycle registered read. It is never read off
// the DUT and never off the simulator's `FetchStage`, so it cannot share a
// mistake either of them happens to make.
//
// WHY THIS TOP EXISTS BESIDE THE CLUSTER TB. `frontend_cluster` is the real
// composition, but the fetch stage's own eligibility gate reserves a buffer
// slot for every in-flight push, so decode's pending slot never fills there
// and `busy_q` never asserts. The §4.2 backpressure hold and the
// empty-register-refills-anyway corner beside it are therefore presentable
// only here, where `busy_q` is a driven pin.
//
// The contract points the arms below exist to pin:
//
//   1. RESET LEAVES EVERY WARP INACTIVE (§6.6), so nothing is fetched until a
//      launch pulse (§6.2 step 4) arrives. A fetch stage that powered up
//      running would execute whatever the image happened to hold.
//
//   2. THE FETCH DECISION AT N IS THE FETCH REGISTER AT N+1 — exactly one
//      registered edge, which is the instruction memory's own read register.
//      The address presented on cycle N and the sideband that stands on N+1
//      name the same warp and the same PC.
//
//   3. THE ROUND-ROBIN POINTER ADVANCES EVERY CYCLE REGARDLESS -- successful
//      fetch, skip and backpressure hold alike. Observed indirectly, the only
//      way it can be: the pointer is not a pin, so the arms below arrange for
//      the winner of a later scan to differ depending on whether the pointer
//      moved during the intervening skip or hold cycles.
//
//   4. THE BACKPRESSURE HOLD IS GUARDED BY A LIVE WORD. `busy_q` stalls the
//      fetch only when the fetch register holds a word decode has not taken;
//      an EMPTY or redirect-doomed register is refilled even while `busy_q`
//      stands. Held cycles must lose nothing: the sideband and (via `ren`)
//      the word itself both retain.
//
//   5. THE REDIRECT IS SAME-CYCLE AND FOUR-PART (§4.2 point 3). In the cycle
//      `rdr_valid` is asserted the warp's PC takes the resolved target, the
//      warp is skipped by that cycle's scan, its word standing in the fetch
//      register is treated as absent by every term, and the branch-shadow
//      clear goes back one-hot. The redirect beats the arriving word's own PC
//      update.
//
//   6. THE STATIC PREDICTION MAP IS §4.2's, LEGALITY-QUALIFIED. Backward
//      conditional branch taken, forward not taken, JAL taken, JALR
//      fall-through, everything else fall-through -- and a RESERVED BRANCH
//      funct3 is not a branch at all, so it predicts not-taken however its
//      sign bit is set.
//
//   7. THE NEXT-PC BYPASS MAKES BACK-TO-BACK SAME-WARP FETCH EXACT. A warp
//      re-selected on the cycle its own word arrives fetches the predicted
//      next PC, not the stale register -- taken and not-taken alike -- and
//      the register catches up one cycle later.
//
//   8. THE ELIGIBILITY GATE IS THE BUFFER OCCUPANCY BIT §4.2's arithmetic
//      reduces to, indexed by the in-flight count.
#include "catch.hpp"

#include "fetch_tb_common.h"

#include "Vfetch_unit.h"
#include "verilated.h"

#include <cstdint>
#include <vector>

namespace {

using fetch_tb::addi;
using fetch_tb::branch;
using fetch_tb::jal;
using fetch_tb::jalr;
using fetch_tb::predict_next;
using fetch_tb::predict_taken;

// fetch_unit's defaults: spec §3's warp count, §4.2's buffer depth, §4.1's
// 8 KB image.
constexpr int kNumWarps = 8;
constexpr int kDepth = 3;
constexpr int kWords = 2048;

uint32_t occ_of(int warp, int entries) {
    return fetch_tb::occ_of(warp, entries, kDepth);
}

// ---- DUT driver -------------------------------------------------------------
// The instruction memory is modeled TB-side from `prim_ram_sdp`'s documented
// semantics: `rdata_q` takes the addressed word at the edge of an accepted
// read and is updated by nothing else, so it HOLDS across a cycle with `ren`
// low. That hold is the other half of §4.2's backpressure.

class Fu {
public:
    Vfetch_unit dut;
    std::vector<uint32_t> imem;

    Fu() : imem(kWords, addi(1, 0)) { fetch_tb::reset_fetch_unit(dut); }

    // Advance one modeled cycle, carrying the instruction memory's read
    // register with it. Also asserts the two skip pulses' standing relation on
    // every cycle of every arm: they are mutually exclusive, and `im_ren` is
    // exactly their complement -- a fetch happens iff neither skip does.
    void step() {
        dut.eval();
        CHECK(!(dut.skip_backpressure && dut.skip_all_full));
        const bool fetched = dut.im_ren != 0;
        CHECK(fetched == !(dut.skip_backpressure || dut.skip_all_full));
        const uint32_t addr = dut.im_raddr;
        REQUIRE(addr < kWords);
        fetch_tb::tick(dut);
        if (fetched) dut.im_rdata_q = imem[addr];
        dut.eval();
    }

    void launch(uint32_t warp_mask, uint32_t start_pc) {
        fetch_tb::pulse_launch(dut, [this] { step(); }, warp_mask, start_pc);
    }

    void write_word(uint32_t pc, uint32_t instr) { imem[(pc >> 2) & (kWords - 1)] = instr; }

    uint32_t word_addr(uint32_t pc) const { return (pc >> 2) & (kWords - 1); }
};

}  // namespace

TEST_CASE("FetchUnit: reset leaves every warp inactive and nothing is fetched",
          "[rtl][fetch_unit]") {
    // §6.6: "all warps are marked inactive". No launch pulse has arrived, so
    // no warp is eligible and the scan finds nothing -- forever.
    Fu m;
    CHECK(m.dut.active_q == 0u);
    CHECK(m.dut.all_inactive == 1);
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.rdz_clear == 0u);
    for (int i = 0; i < 6; i++) {
        CHECK(m.dut.im_ren == 0);
        CHECK(m.dut.skip_all_full == 1);
        CHECK(m.dut.skip_backpressure == 0);
        CHECK(m.dut.fd_valid_q == 0);
        m.step();
    }
    CHECK(m.dut.all_inactive == 1);
}

TEST_CASE("FetchUnit: a launch starts the warp, and the fetch register is one edge behind",
          "[rtl][fetch_unit]") {
    // Contract points 1 and 2. The launched warp's PC and residency bit both
    // land at the launch pulse's own edge, so the first fetch is the cycle
    // AFTER the pulse and the first fetch REGISTER is the cycle after that.
    Fu m;
    m.write_word(0x100, addi(1, 0x11));
    m.write_word(0x104, addi(2, 0x22));

    m.launch(1u << 5, 0x100);
    // The launch cycle itself fetched nothing: residency was still clear.
    CHECK(m.dut.active_q == (1u << 5));
    CHECK(m.dut.all_inactive == 0);
    CHECK(m.dut.fd_valid_q == 0);

    // Cycle after the pulse: the address goes out, the register is still empty.
    CHECK(m.dut.im_ren == 1);
    CHECK(m.dut.im_raddr == m.word_addr(0x100));
    CHECK(m.dut.fd_valid_q == 0);
    m.step();

    // One edge later: the sideband and the word stand together.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 5);
    CHECK(m.dut.fd_pc_q == 0x100u);
    CHECK(m.dut.pd_taken == 0);
    CHECK(m.dut.pd_next_pc == 0x104u);
}

TEST_CASE("FetchUnit: the scan takes the first eligible warp from the pointer",
          "[rtl][fetch_unit]") {
    // §4.2's scan, with every warp resident and every buffer empty: the
    // pointer starts at 0 and advances every cycle, so the winner is the
    // pointer's own warp and the fetched sequence walks the warps in order.
    // The eighth cycle wraps to warp 0, and the ninth returns to warp 1 --
    // which is the first cycle any warp is picked a SECOND time, and so the
    // first cycle a PC other than START_PC is read.
    Fu m;
    for (uint32_t pc = 0x200; pc < 0x220; pc += 4) m.write_word(pc, addi(1, pc >> 2));

    m.launch(0xFFu, 0x200);
    CHECK(m.dut.active_q == 0xFFu);

    // The pointer was 0 at the launch cycle and is 1 now, so warp 1 goes first.
    const int expect_warp[8] = {1, 2, 3, 4, 5, 6, 7, 0};
    for (int i = 0; i < 8; i++) {
        INFO("scan position " << i);
        CHECK(m.dut.im_ren == 1);
        CHECK(m.dut.im_raddr == m.word_addr(0x200));
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == expect_warp[i]);
        CHECK(m.dut.fd_pc_q == 0x200u);
    }
    // Ninth cycle: the pointer is back at 1 and warp 1's PC has advanced to
    // START_PC + 4 -- read from the register, not the bypass, since the word
    // standing in the fetch register belongs to warp 0.
    CHECK(m.dut.fd_warp_q == 0);
    CHECK(m.dut.im_ren == 1);
    CHECK(m.dut.im_raddr == m.word_addr(0x204));
    m.step();
    CHECK(m.dut.fd_warp_q == 1);
    CHECK(m.dut.fd_pc_q == 0x204u);
}

TEST_CASE("FetchUnit: the round-robin pointer advances through skip cycles",
          "[rtl][fetch_unit]") {
    // Contract point 3. Two resident warps, 2 and 5, both blocked for three
    // cycles; the pointer is not a pin, so the proof is that the winner of the
    // scan AFTER the skips is the one the advanced pointer selects and not the
    // one a frozen pointer would.
    Fu m;
    m.launch(((1u << 2) | (1u << 5)), 0x300);

    // Pointer is 1. Block both warps for cycles 1..3.
    m.dut.occ_q = occ_of(2, kDepth) | occ_of(5, kDepth);
    m.dut.eval();
    for (int i = 0; i < 3; i++) {
        INFO("skip cycle " << i);
        CHECK(m.dut.im_ren == 0);
        CHECK(m.dut.skip_all_full == 1);
        CHECK(m.dut.skip_backpressure == 0);
        m.step();
        CHECK(m.dut.fd_valid_q == 0);
    }

    // Pointer is now 4: the scan runs 4,5 and takes warp 5. A pointer frozen
    // at 1 would have run 1,2 and taken warp 2.
    m.dut.occ_q = 0;
    m.dut.eval();
    CHECK(m.dut.im_ren == 1);
    CHECK(m.dut.im_raddr == m.word_addr(0x300));
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 5);

    // Block again for two cycles, then release with the pointer at 7: the scan
    // runs 7,0,1,2 and takes warp 2 -- the other side of the same discrimination.
    m.dut.occ_q = occ_of(2, kDepth) | occ_of(5, kDepth);
    m.dut.eval();
    for (int i = 0; i < 2; i++) {
        CHECK(m.dut.skip_all_full == 1);
        m.step();
    }
    m.dut.occ_q = 0;
    m.dut.eval();
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 2);
    CHECK(m.dut.fd_pc_q == 0x300u);
}

TEST_CASE("FetchUnit: decode backpressure holds the word and loses nothing",
          "[rtl][fetch_unit]") {
    // Contract point 4, and contract point 3 again through the hold. Warps 0
    // and 4 are resident; warp 4 fetches first, then `busy_q` stands for three
    // cycles. Nothing may move except the pointer.
    Fu m;
    m.write_word(0x400, addi(1, 0x40));
    m.write_word(0x404, addi(2, 0x41));

    m.launch((1u << 0) | (1u << 4), 0x400);
    // Pointer 1: the scan runs 1,2,3,4 and takes warp 4.
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 4);
    CHECK(m.dut.fd_pc_q == 0x400u);

    // Decode goes busy holding an entry for the same warp. The register holds
    // a live word, so this is a hold: no fetch, no change to the sideband.
    m.dut.busy_q = 1;
    m.dut.pend_oh_q = static_cast<uint8_t>(1u << 4);
    for (int i = 0; i < 3; i++) {
        INFO("hold cycle " << i);
        m.dut.eval();
        CHECK(m.dut.skip_backpressure == 1);
        CHECK(m.dut.skip_all_full == 0);
        CHECK(m.dut.im_ren == 0);
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == 4);
        CHECK(m.dut.fd_pc_q == 0x400u);
        CHECK(m.dut.pd_next_pc == 0x404u);
        m.step();
    }
    // The word itself survived the hold: nothing accepted a read, so the
    // memory's read register still presents it and the prediction still reads
    // the same next PC.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x400u);
    CHECK(m.dut.pd_next_pc == 0x404u);

    // Release. The pointer ran 2,3,4 through the hold and stands at 5, so the
    // scan runs 5,6,7,0 and takes warp 0 -- a pointer frozen at 2 would have
    // taken warp 4 again.
    m.dut.busy_q = 0;
    m.dut.pend_oh_q = static_cast<uint8_t>(1u << 0);
    m.dut.eval();
    CHECK(m.dut.im_ren == 1);
    CHECK(m.dut.im_raddr == m.word_addr(0x400));
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 0);

    // Warp 4's PC advanced exactly once across the whole hold: the arrival
    // write repeats with the identical value every held cycle.
    int guard = 0;
    while (!(m.dut.fd_valid_q && m.dut.fd_warp_q == 4) && guard++ < 32) m.step();
    REQUIRE(guard < 32);
    CHECK(m.dut.fd_pc_q == 0x404u);
}

TEST_CASE("FetchUnit: an empty or doomed fetch register refills while decode is busy",
          "[rtl][fetch_unit]") {
    // Contract point 4's guard, the half that costs a fetch slot per bubble if
    // it is missed. `busy_q` stands for the whole arm; the hold applies only
    // on the cycles the register holds a LIVE word.
    Fu m;
    m.write_word(0x500, addi(1, 0x50));

    m.dut.busy_q = 1;
    m.dut.pend_oh_q = static_cast<uint8_t>(1u << 2);
    m.launch((1u << 2) | (1u << 7), 0x500);

    // The register is EMPTY, so `busy_q` does not stall: the scan runs from
    // pointer 1 and takes warp 2, whose one in-flight entry still leaves room
    // in a three-deep buffer.
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.dut.im_ren == 1);
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 2);

    // Now the register holds a live word and the same `busy_q` DOES stall.
    CHECK(m.dut.skip_backpressure == 1);
    CHECK(m.dut.im_ren == 0);

    // A redirect on that warp dooms the word. The register is no longer live,
    // so the stall lifts in the same cycle -- and the redirected warp is
    // skipped, so the scan takes warp 7 instead.
    m.dut.rdr_valid = 1;
    m.dut.rdr_warp = 2;
    m.dut.rdr_target = 0x900;
    m.dut.eval();
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.dut.im_ren == 1);
    CHECK(m.dut.rdz_clear == (1u << 2));
    CHECK(m.dut.im_raddr == m.word_addr(0x500));
    m.step();
    m.dut.rdr_valid = 0;
    m.dut.busy_q = 0;
    m.dut.pend_oh_q = static_cast<uint8_t>(1u << 0);
    m.dut.eval();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 7);
    CHECK(m.dut.fd_pc_q == 0x500u);

    // The redirect beat the doomed word's own PC update: warp 2 resumes at the
    // resolved target, not at START_PC + 4.
    int guard = 0;
    while (!(m.dut.fd_valid_q && m.dut.fd_warp_q == 2) && guard++ < 32) m.step();
    REQUIRE(guard < 32);
    CHECK(m.dut.fd_pc_q == 0x900u);
}

TEST_CASE("FetchUnit: a redirect is same-cycle on the PC, the scan mask and the shadow clear",
          "[rtl][fetch_unit]") {
    // Contract point 5, with the redirected warp the only resident one: the
    // redirect must make it ineligible for its own cycle (its buffer was just
    // flushed and its PC reset), so that cycle fetches nothing at all.
    Fu m;
    m.launch(1u << 3, 0x600);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    REQUIRE(m.dut.fd_warp_q == 3);

    m.dut.rdr_valid = 1;
    m.dut.rdr_warp = 3;
    m.dut.rdr_target = 0x740;
    m.dut.eval();
    CHECK(m.dut.rdz_clear == (1u << 3));
    CHECK(m.dut.im_ren == 0);
    CHECK(m.dut.skip_all_full == 1);
    CHECK(m.dut.skip_backpressure == 0);
    m.step();
    m.dut.rdr_valid = 0;
    m.dut.eval();

    // Fetching resumes at the new PC on the next round-robin slot (§4.2
    // point 4), and the doomed word left no trace.
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.rdz_clear == 0u);
    CHECK(m.dut.im_ren == 1);
    CHECK(m.dut.im_raddr == m.word_addr(0x740));
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x740u);
}

TEST_CASE("FetchUnit: the static prediction map is spec 4.2's, legality-qualified",
          "[rtl][fetch_unit]") {
    // Contract point 6. One resident warp walking a hand-built program, with
    // the predicted next PC checked at the cycle each word stands in the
    // register -- and, because the bypass feeds that value straight back, the
    // very next fetch address is the same prediction acted on.
    struct Arm {
        uint32_t pc;
        uint32_t word;
        const char* what;
    };
    // A forward branch, a backward branch, a JAL, a JALR, a reserved-funct3
    // word whose sign bit is set, and a plain ALU op. The reserved word is the
    // arm that legality qualification exists for: it LOOKS like a backward
    // branch and is an illegal encoding, so it must fall through.
    const Arm arms[] = {
        {0x800, branch(0, 0x40), "forward branch"},
        {0x804, branch(1, -0x80), "backward branch"},
        {0x808, jal(0x100), "JAL"},
        {0x80C, jalr(), "JALR"},
        {0x810, branch(2, -0x40), "reserved-funct3 branch"},
        {0x814, addi(3, 7), "ADDI"},
    };
    for (const Arm& a : arms) {
        INFO(a.what);
        Fu n;
        for (const Arm& b : arms) n.write_word(b.pc, b.word);
        n.launch(1u << 0, a.pc);
        n.step();  // the word arrives in the register
        REQUIRE(n.dut.fd_valid_q == 1);
        REQUIRE(n.dut.fd_pc_q == a.pc);
        CHECK((n.dut.pd_taken != 0) == predict_taken(a.word));
        CHECK(n.dut.pd_next_pc == predict_next(a.pc, a.word));
        // The prediction is what the next fetch acts on, through the bypass.
        CHECK(n.dut.im_ren == 1);
        CHECK(n.dut.im_raddr == n.word_addr(predict_next(a.pc, a.word)));
    }
}

TEST_CASE("FetchUnit: back-to-back same-warp fetch goes through the next-PC bypass",
          "[rtl][fetch_unit]") {
    // Contract point 7. A single resident warp is re-selected every cycle, so
    // every address after the first is a PC the register does not hold yet.
    // Not taken first: a straight-line run must walk consecutive words.
    Fu m;
    for (uint32_t pc = 0xA00; pc <= 0xA10; pc += 4) m.write_word(pc, addi(1, pc >> 2));
    m.launch(1u << 6, 0xA00);

    for (uint32_t pc = 0xA00; pc <= 0xA0C; pc += 4) {
        INFO("pc " << pc);
        CHECK(m.dut.im_ren == 1);
        CHECK(m.dut.im_raddr == m.word_addr(pc));
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == 6);
        CHECK(m.dut.fd_pc_q == pc);
    }

    // Taken: a JAL in the middle of the run must redirect the very next fetch,
    // which is the cycle its own word arrives -- the register still holds the
    // pre-JAL PC at that moment, which is exactly what the bypass covers.
    Fu n;
    for (uint32_t pc = 0xB00; pc <= 0xB10; pc += 4) n.write_word(pc, addi(1, pc >> 2));
    n.write_word(0xB04, jal(0x80));   // 0xB04 -> 0xB84
    n.write_word(0xB84, addi(2, 9));
    n.write_word(0xB88, addi(2, 10));
    n.launch(1u << 6, 0xB00);

    n.step();
    REQUIRE(n.dut.fd_pc_q == 0xB00u);
    CHECK(n.dut.im_raddr == n.word_addr(0xB04));
    n.step();
    REQUIRE(n.dut.fd_pc_q == 0xB04u);
    CHECK(n.dut.pd_taken == 1);
    CHECK(n.dut.pd_next_pc == 0xB84u);
    CHECK(n.dut.im_raddr == n.word_addr(0xB84));
    n.step();
    CHECK(n.dut.fd_pc_q == 0xB84u);
    CHECK(n.dut.im_raddr == n.word_addr(0xB88));
    n.step();
    CHECK(n.dut.fd_pc_q == 0xB88u);
}

TEST_CASE("FetchUnit: eligibility is the buffer occupancy bit the in-flight count indexes",
          "[rtl][fetch_unit]") {
    // Contract point 8, at the exact boundary in each reachable in-flight case.
    // §4.2's gate is `size + inflight + 1 > capacity`, so with capacity 3 the
    // warp is ineligible at size 3 with nothing in flight and at size 2 with
    // one instruction already on its way.
    Fu m;
    m.launch(1u << 1, 0xC00);

    // inflight = 0 (register empty, decode idle): blocked only when full.
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 0, size " << size);
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        CHECK((m.dut.im_ren != 0) == (size < kDepth));
    }

    // inflight = 1 via decode's pending entry: one slot is spoken for, so the
    // boundary moves down by one.
    m.dut.busy_q = 1;
    m.dut.pend_oh_q = static_cast<uint8_t>(1u << 1);
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 1 (pending), size " << size);
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        CHECK((m.dut.im_ren != 0) == (size < kDepth - 1));
    }
    m.dut.busy_q = 0;

    // inflight = 1 via the fetch register instead: the same boundary, reached
    // from the other term. Get a word standing for warp 1 first.
    m.dut.occ_q = 0;
    m.dut.eval();
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    REQUIRE(m.dut.fd_warp_q == 1);
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 1 (fetch register), size " << size);
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        CHECK((m.dut.im_ren != 0) == (size < kDepth - 1));
    }

    // A different warp's occupancy is never consulted: the gate is warp-addressed.
    m.dut.occ_q = occ_of(0, kDepth) | occ_of(7, kDepth);
    m.dut.eval();
    CHECK(m.dut.im_ren == 1);
}

TEST_CASE("FetchUnit: residency is set by launch and cleared by the retirement pulse",
          "[rtl][fetch_unit]") {
    // §6.2 step 4 and §6.5. The retirement is masked into the SAME cycle's
    // scan, not only into the next cycle's residency: the pulse stands on the
    // dispatch's own cycle while the bit commits at the edge, so a fetch stage
    // that read only the register would fetch one instruction too many.
    Fu m;
    m.launch(0x03u, 0xD00);  // warps 0 and 1
    CHECK(m.dut.active_q == 0x03u);
    CHECK(m.dut.all_inactive == 0);

    // Pointer is 1, so warp 1 would win. Retire it in the same cycle: the scan
    // must skip it and take warp 0 instead.
    m.dut.deact_valid_q = 1;
    m.dut.deact_warp_q = 1;
    m.dut.eval();
    CHECK(m.dut.im_ren == 1);
    m.step();
    m.dut.deact_valid_q = 0;
    m.dut.eval();
    CHECK(m.dut.active_q == 0x01u);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 0);

    // Retire the last one: nothing is resident, nothing is fetched, and the
    // §6.5 termination condition stands.
    m.dut.deact_valid_q = 1;
    m.dut.deact_warp_q = 0;
    m.dut.eval();
    CHECK(m.dut.im_ren == 0);
    CHECK(m.dut.skip_all_full == 1);
    m.step();
    m.dut.deact_valid_q = 0;
    m.dut.eval();
    CHECK(m.dut.active_q == 0u);
    CHECK(m.dut.all_inactive == 1);

    // A fresh launch brings a warp back.
    m.launch(1u << 4, 0xE00);
    CHECK(m.dut.active_q == (1u << 4));
    CHECK(m.dut.all_inactive == 0);
}
