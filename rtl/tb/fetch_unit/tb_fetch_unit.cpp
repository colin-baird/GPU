// Smoke TB for fetch_unit (spec §4.2, rtl/core/fetch_unit.sv): the fetch
// stage's next-fetch PC file, round-robin eligibility scan, static branch
// predictor, redirect apply and fetch->decode register sideband, driven at the
// UNIT top where decode's state (`busy_q` / `dq_oh_q` / `pend_oh_q` / `occ_q`)
// and the instruction memory's read port are pins.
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
// WHAT A CYCLE LOOKS LIKE AT THIS FACE.
//
//   - `im_ren` is the backpressure hold's complement and nothing else: a read
//     is accepted on every cycle that is not a hold, INCLUDING cycles on which
//     the scan picked nobody. Such a read lands a word the sideband marks
//     absent. "A warp was picked" is therefore `im_ren && !skip_all_full`,
//     which is what `Fu::go()` reports and what the fetch register's valid
//     equals one edge later.
//   - `occ_q`, `dq_oh_q` and `pend_oh_q` are COMMITTED faces and `hd_pop` is
//     the scheduler's pop pulse. §4.2's capacity gate is evaluated one cycle
//     ahead of the fetch it gates, and the unit gets there by maintaining
//     `size + inflight` across the edge: what a warp holds DURING cycle N,
//     minus what leaves at the edge (a pop, a squashed word) and plus what
//     arrives (a new pick), is what the gate for cycle N+1 answers about. An
//     arm therefore presents the state on the cycle whose edge commits the
//     eligibility it wants to test.
//   - `fd_live` is the fetch register's valid with both dooms masked -- the
//     redirect's, and the squash of a fetch issued off a next-PC guess that
//     the arriving word overturned.
//
// The contract points the arms below exist to pin:
//
//   1. RESET LEAVES EVERY WARP INACTIVE (§6.6), so nothing is fetched until a
//      launch pulse (§6.2 step 4) arrives. A fetch stage that powered up
//      running would execute whatever the image happened to hold.
//
//   2. THE FETCH DECISION AT N IS THE FETCH REGISTER AT N+1 -- exactly one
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
//      an EMPTY or doomed register is refilled even while `busy_q` stands.
//      Held cycles must lose nothing: the sideband and (via `im_ren`) the word
//      itself both retain.
//
//   5. THE REDIRECT IS APPLIED IN THE CYCLE ITS REGISTERED ONE-HOT STANDS
//      (§4.2 point 3). The warp's next-fetch address takes the resolved
//      target, the warp is skipped by that cycle's scan, its word standing in
//      the fetch register is treated as absent by every term, and the
//      branch-shadow clear goes back one-hot. The redirect beats the arriving
//      word's own PC update.
//
//   6. THE STATIC PREDICTION MAP IS §4.2's, LEGALITY-QUALIFIED. Backward
//      conditional branch taken, forward not taken, JAL taken, JALR
//      fall-through, everything else fall-through -- and a RESERVED BRANCH
//      funct3 is not a branch at all, so it predicts not-taken however its
//      sign bit is set. The verdict stands on `arr_taken` / `arr_next_pc` one
//      cycle after the word it describes.
//
//   7. THE FETCH LOOP IS SEQUENTIAL PREFETCH WITH A SQUASH. A warp re-selected
//      while its own word is in flight fetches the sequential guess; when the
//      arriving word turns out taken, that fetch and the one behind it are
//      squashed (`fd_live` low) and the target is fetched two cycles after the
//      arrival. A straight-line run costs nothing at all.
//
//   8. THE ELIGIBILITY GATE IS §4.2's `size + inflight + 1 > capacity`,
//      maintained as a quantity: three in-flight sources (the fetch register,
//      the decode rank and decode's pending slot), a credit for the
//      scheduler's pop and for a squashed word leaving, and a debit for the
//      pick this cycle makes.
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
// 32 KB image.
constexpr int kNumWarps = 8;
constexpr int kDepth = 3;
constexpr int kWords = 8192;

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

    // "The scan picked a warp this cycle": a read is accepted unless the cycle
    // is a hold, and a picked warp is exactly a non-hold cycle that is also not
    // an all-ineligible skip.
    bool go() { dut.eval(); return dut.im_ren && !dut.skip_all_full; }

    // Advance one modeled cycle, carrying the instruction memory's read
    // register with it. Also asserts the standing skip relation on every cycle
    // of every arm: the two pulses are mutually exclusive and the read enable
    // is the backpressure pulse's complement.
    void step() {
        dut.eval();
        CHECK(!(dut.skip_backpressure && dut.skip_all_full));
        CHECK((dut.im_ren != 0) == !dut.skip_backpressure);
        const bool ren = dut.im_ren != 0;
        const uint32_t addr = dut.im_raddr;
        REQUIRE(addr < kWords);
        fetch_tb::tick(dut);
        if (ren) dut.im_rdata_q = imem[addr];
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
    // no warp is eligible and the scan finds nothing -- forever. The image's
    // read enable still stands (it is the hold's complement), and the word it
    // lands is marked absent by `fd_valid_q`.
    Fu m;
    CHECK(m.dut.active_q == 0u);
    CHECK(m.dut.all_inactive == 1);
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.fd_live == 0);
    CHECK(m.dut.rdz_clear == 0u);
    for (int i = 0; i < 6; i++) {
        CHECK(m.go() == false);
        CHECK(m.dut.skip_all_full == 1);
        CHECK(m.dut.skip_backpressure == 0);
        CHECK(m.dut.im_ren == 1);
        CHECK(m.dut.fd_valid_q == 0);
        m.step();
    }
    CHECK(m.dut.all_inactive == 1);
}

TEST_CASE("FetchUnit: a launch starts the warp, and the fetch register is one edge behind",
          "[rtl][fetch_unit]") {
    // Contract points 1 and 2. The launched warp's address, residency bit and
    // eligibility all land at the launch pulse's own edge, so the first fetch
    // is the cycle AFTER the pulse and the first fetch REGISTER is the cycle
    // after that.
    Fu m;
    m.write_word(0x100, addi(1, 0x11));
    m.write_word(0x104, addi(2, 0x22));

    m.launch(1u << 5, 0x100);
    // The launch cycle itself fetched nothing: residency was still clear.
    CHECK(m.dut.active_q == (1u << 5));
    CHECK(m.dut.all_inactive == 0);
    CHECK(m.dut.fd_valid_q == 0);

    // Cycle after the pulse: the address goes out, the register is still empty.
    CHECK(m.go());
    CHECK(m.dut.im_raddr == m.word_addr(0x100));
    CHECK(m.dut.fd_valid_q == 0);
    m.step();

    // One edge later: the sideband and the word stand together.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_live == 1);
    CHECK(m.dut.fd_warp_q == 5);
    CHECK(m.dut.fd_oh_q == (1u << 5));
    CHECK(m.dut.fd_pc_q == 0x100u);
    m.step();

    // And one edge after that the arrival rank's verdict on that word stands.
    CHECK(m.dut.arr_taken == 0);
    CHECK(m.dut.arr_next_pc == 0x104u);
    CHECK(m.dut.fd_pc_q == 0x104u);
}

TEST_CASE("FetchUnit: the scan takes the first eligible warp from the pointer",
          "[rtl][fetch_unit]") {
    // §4.2's scan, with every warp resident and every buffer empty: the
    // pointer starts at 0 and advances every cycle, so the winner is the
    // pointer's own warp and the fetched sequence walks the warps in order.
    // The eighth cycle wraps to warp 0, and the ninth returns to warp 1 --
    // which is the first cycle any warp is picked a SECOND time, and so the
    // first cycle an address other than START_PC is read.
    Fu m;
    for (uint32_t pc = 0x200; pc < 0x220; pc += 4) m.write_word(pc, addi(1, pc >> 2));

    m.launch(0xFFu, 0x200);
    CHECK(m.dut.active_q == 0xFFu);

    // The pointer was 0 at the launch cycle and is 1 now, so warp 1 goes first.
    const int expect_warp[8] = {1, 2, 3, 4, 5, 6, 7, 0};
    for (int i = 0; i < 8; i++) {
        INFO("scan position " << i);
        CHECK(m.go());
        CHECK(m.dut.im_raddr == m.word_addr(0x200));
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == expect_warp[i]);
        CHECK(m.dut.fd_pc_q == 0x200u);
    }
    // Ninth cycle: the pointer is back at 1, and warp 1's next-fetch address
    // advanced by 4 at the edge of its own fetch eight cycles ago.
    CHECK(m.dut.fd_warp_q == 0);
    CHECK(m.go());
    CHECK(m.dut.im_raddr == m.word_addr(0x204));
    m.step();
    CHECK(m.dut.fd_warp_q == 1);
    CHECK(m.dut.fd_pc_q == 0x204u);
}

TEST_CASE("FetchUnit: the round-robin pointer advances through skip cycles",
          "[rtl][fetch_unit]") {
    // Contract point 3. Two resident warps, 2 and 5, both blocked from the
    // launch pulse onward; the pointer is not a pin, so the proof is that the
    // winner of the scan AFTER the skips is the one the advanced pointer
    // selects and not the one a frozen pointer would.
    Fu m;
    // Presented on the launch cycle, so the eligibility committed for the
    // cycle after it already sees both buffers full.
    m.dut.occ_q = occ_of(2, kDepth) | occ_of(5, kDepth);
    m.dut.eval();
    m.launch(((1u << 2) | (1u << 5)), 0x300);

    // Pointer is 1. Both warps are blocked for cycles at pointers 1, 2, 3.
    for (int i = 0; i < 3; i++) {
        INFO("skip cycle " << i);
        CHECK(m.dut.skip_all_full == 1);
        CHECK(m.dut.skip_backpressure == 0);
        CHECK(m.go() == false);
        m.step();
        CHECK(m.dut.fd_valid_q == 0);
    }

    // Pointer is 4. Releasing the occupancy now makes the warps eligible for
    // the NEXT cycle, at pointer 5: the scan runs 5 and takes warp 5. A
    // pointer frozen at 1 would have run 1,2 and taken warp 2.
    m.dut.occ_q = 0;
    m.dut.eval();
    CHECK(m.dut.skip_all_full == 1);
    m.step();
    CHECK(m.go());
    CHECK(m.dut.im_raddr == m.word_addr(0x300));
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 5);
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

    // Decode goes busy. The register holds a live word, so this is a hold: no
    // read is accepted and the sideband does not move.
    m.dut.busy_q = 1;
    for (int i = 0; i < 3; i++) {
        INFO("hold cycle " << i);
        m.dut.eval();
        CHECK(m.dut.skip_backpressure == 1);
        CHECK(m.dut.skip_all_full == 0);
        CHECK(m.dut.im_ren == 0);
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_live == 1);
        CHECK(m.dut.fd_warp_q == 4);
        CHECK(m.dut.fd_pc_q == 0x400u);
        m.step();
    }
    // The word itself survived the hold: nothing accepted a read, so the
    // memory's read register still presents it.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x400u);
    CHECK(m.dut.im_rdata_q == addi(1, 0x40));

    // Release. The pointer ran 2,3,4 through the hold and stands at 5, so the
    // scan runs 5,6,7,0 and takes warp 0 -- a pointer frozen at 2 would have
    // taken warp 4 again.
    m.dut.busy_q = 0;
    CHECK(m.go());
    CHECK(m.dut.im_raddr == m.word_addr(0x400));
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 0);

    // Warp 4's next-fetch address advanced exactly once across the whole hold:
    // the arrival is captured on the cycle the word is NEW and on no other.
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
    m.launch((1u << 2) | (1u << 7), 0x500);

    // The register is EMPTY, so `busy_q` does not stall: the scan runs from
    // pointer 1 and takes warp 2.
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.go());
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 2);

    // Now the register holds a live word and the same `busy_q` DOES stall.
    CHECK(m.dut.skip_backpressure == 1);
    CHECK(m.dut.im_ren == 0);

    // A redirect on that warp dooms the word. The register is no longer live,
    // so the stall lifts in the same cycle. The redirected warp is NOT masked
    // out of this cycle's scan -- the pick was committed before the redirect
    // was known -- so it wins the slot it was already going to win and fetches
    // once more from its stale address. That word is dead as well.
    fetch_tb::drive_redirect(m.dut, 2, 0x900);
    m.dut.eval();
    CHECK(m.dut.fd_live == 0);
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.go());
    CHECK(m.dut.rdz_clear == (1u << 2));
    CHECK(m.dut.im_raddr == m.word_addr(0x504));
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.busy_q = 0;
    m.dut.eval();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 2);
    CHECK(m.dut.fd_pc_q == 0x504u);
    CHECK(m.dut.fd_live == 0);

    // The redirect beat both dead words' PC updates: warp 2's first LIVE word
    // is at the resolved target, not at START_PC + 4 and not at the stale
    // address the redirect cycle fetched.
    int guard = 0;
    while (!(m.dut.fd_live && m.dut.fd_warp_q == 2) && guard++ < 32) m.step();
    REQUIRE(guard < 32);
    CHECK(m.dut.fd_pc_q == 0x900u);
}

TEST_CASE("FetchUnit: a redirect dooms both the standing word and the stale fetch behind it",
          "[rtl][fetch_unit]") {
    // Contract point 5, with the redirected warp the only resident one. The
    // pick for this cycle was committed before the redirect was known, so the
    // warp still wins its slot and issues ONE more fetch from the address the
    // redirect is replacing. Both that word and the one already standing are
    // dead, and neither is ever enrolled; §4.2 point 4's "resumes at the new
    // PC on the next round-robin slot" is met at the same cycle it always was.
    Fu m;
    m.launch(1u << 3, 0x600);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    REQUIRE(m.dut.fd_warp_q == 3);
    REQUIRE(m.dut.fd_pc_q == 0x600u);

    fetch_tb::drive_redirect(m.dut, 3, 0x740);
    m.dut.eval();
    CHECK(m.dut.rdz_clear == (1u << 3));
    CHECK(m.dut.fd_live == 0);          // the standing word is dead
    CHECK(m.go());                      // and the warp still wins the pick
    CHECK(m.dut.skip_all_full == 0);
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.dut.im_raddr == m.word_addr(0x604));   // its stale address
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();

    // The stale fetch stands, dead too -- and the target goes out on this very
    // cycle, so the target's own timing is unchanged.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x604u);
    CHECK(m.dut.fd_live == 0);
    CHECK(m.dut.rdz_clear == 0u);
    CHECK(m.go());
    CHECK(m.dut.im_raddr == m.word_addr(0x740));
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_live == 1);
    CHECK(m.dut.fd_pc_q == 0x740u);
}

TEST_CASE("FetchUnit: the static prediction map is spec 4.2's, legality-qualified",
          "[rtl][fetch_unit]") {
    // Contract point 6. One resident warp walking a hand-built program, with
    // the arrival rank's verdict checked on the cycle after each word stands.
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
        n.step();  // the arrival rank's verdict on it stands
        CHECK((n.dut.arr_taken != 0) == predict_taken(a.word));
        CHECK(n.dut.arr_next_pc == predict_next(a.pc, a.word));
        if (predict_taken(a.word)) {
            // A taken verdict lands in the PC file at this edge, so the target
            // is the address of the fetch TWO cycles after the arrival.
            n.step();
            CHECK(n.dut.im_raddr == n.word_addr(predict_next(a.pc, a.word)));
        } else {
            // A fall-through needs no correction: the sequential guess issued
            // in the arrival cycle already read it.
            CHECK(n.dut.fd_pc_q == a.pc + 4u);
        }
    }
}

TEST_CASE("FetchUnit: sequential prefetch walks a straight line with no dead slots",
          "[rtl][fetch_unit]") {
    // Contract point 7, the free half. A single resident warp is re-selected
    // every cycle; each fetch's address is its own flop plus 4, so the run
    // walks consecutive words and every one of them is live.
    Fu m;
    for (uint32_t pc = 0xA00; pc <= 0xA10; pc += 4) m.write_word(pc, addi(1, pc >> 2));
    m.launch(1u << 6, 0xA00);

    for (uint32_t pc = 0xA00; pc <= 0xA0C; pc += 4) {
        INFO("pc " << pc);
        CHECK(m.go());
        CHECK(m.dut.im_raddr == m.word_addr(pc));
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_live == 1);
        CHECK(m.dut.fd_warp_q == 6);
        CHECK(m.dut.fd_pc_q == pc);
    }
}

TEST_CASE("FetchUnit: a taken word squashes the two fetches issued off the stale guess",
          "[rtl][fetch_unit]") {
    // Contract point 7, the cost half. A JAL in the middle of a single-warp
    // run is only known taken one cycle after it arrives, and its target only
    // reaches the PC file at that edge -- so the fetch issued in the arrival
    // cycle and the one issued while the verdict resolved both used the
    // sequential guess and are both squashed. The word register still
    // advances; `fd_live` is what marks the two as absent.
    Fu m;
    for (uint32_t pc = 0xB00; pc <= 0xB10; pc += 4) m.write_word(pc, addi(1, pc >> 2));
    m.write_word(0xB04, jal(0x80));   // 0xB04 -> 0xB84
    m.write_word(0xB84, addi(2, 9));
    m.write_word(0xB88, addi(2, 10));
    m.launch(1u << 6, 0xB00);

    m.step();
    REQUIRE(m.dut.fd_pc_q == 0xB00u);
    CHECK(m.dut.fd_live == 1);
    m.step();
    REQUIRE(m.dut.fd_pc_q == 0xB04u);   // the JAL itself: fetched off a good guess
    CHECK(m.dut.fd_live == 1);
    m.step();
    // The JAL's verdict stands this cycle; the word behind it was fetched off
    // the guess and is squashed.
    CHECK(m.dut.arr_taken == 1);
    CHECK(m.dut.arr_next_pc == 0xB84u);
    CHECK(m.dut.fd_pc_q == 0xB08u);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_live == 0);
    m.step();
    // And so is the fetch issued while the verdict was resolving.
    CHECK(m.dut.fd_pc_q == 0xB0Cu);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_live == 0);
    m.step();
    // Two cycles after the arrival, the target itself.
    CHECK(m.dut.fd_pc_q == 0xB84u);
    CHECK(m.dut.fd_live == 1);
    m.step();
    CHECK(m.dut.fd_pc_q == 0xB88u);
    CHECK(m.dut.fd_live == 1);
}

TEST_CASE("FetchUnit: eligibility is the buffer occupancy bit the in-flight count indexes",
          "[rtl][fetch_unit]") {
    // Contract point 8, at the exact boundary in each in-flight case. §4.2's
    // gate is `size + inflight + 1 > capacity`, evaluated on the state that
    // will hold when the fetch it gates is taken -- so each arm presents the
    // occupancy and the in-flight one-hots on the cycle BEFORE the fetch whose
    // eligibility they decide.

    // inflight = 0 (register empty, decode idle): blocked only when full.
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 0, size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        m.launch(1u << 1, 0xC00);
        CHECK(m.go() == (size + 1 <= kDepth));
    }

    // inflight = 1 via decode's pending slot, and again via the decode rank:
    // one slot is spoken for either way, so the boundary moves down by one.
    // The pending slot's warp is meaningful only under `busy_q`, so the two
    // travel together.
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 1 (pending slot), size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.busy_q = 1;
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.launch(1u << 1, 0xC00);
        CHECK(m.go() == (size + 2 <= kDepth));
    }
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 1 (decode rank), size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.launch(1u << 1, 0xC00);
        CHECK(m.go() == (size + 2 <= kDepth));
    }

    // inflight = 1 via the fetch register instead: the same boundary, reached
    // from the third term.
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 1 (fetch register), size " << size);
        Fu m;
        m.launch(1u << 1, 0xC00);
        // This cycle picks warp 1, so the fetch register will hold it next
        // cycle and the eligibility committed here counts it.
        REQUIRE(m.go());
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        m.step();
        CHECK(m.go() == (size + 2 <= kDepth));
    }

    // inflight = 2, both decode slots: the boundary moves down by two.
    for (int size = 0; size <= kDepth; size++) {
        INFO("inflight 2 (both decode slots), size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.busy_q = 1;
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.launch(1u << 1, 0xC00);
        CHECK(m.go() == (size + 3 <= kDepth));
    }

    // A different warp's occupancy is never consulted: the gate is
    // warp-addressed.
    {
        Fu m;
        m.dut.occ_q = occ_of(0, kDepth) | occ_of(7, kDepth);
        m.dut.busy_q = 1;
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 0);
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 7);
        m.dut.hd_pop = static_cast<uint8_t>(1u << 7);
        m.dut.eval();
        m.launch(1u << 1, 0xC00);
        CHECK(m.go());
    }
}

TEST_CASE("FetchUnit: a pop in the same cycle credits the warp a buffer slot",
          "[rtl][fetch_unit]") {
    // The `- pop` term of the maintained quantity. §4.2's gate asks what the
    // warp will hold when the fetch it licenses lands, and the scheduler's pop
    // is the one thing that takes an instruction OUT of the front end -- so a
    // warp whose buffer is full is eligible after all if its head is being
    // popped in the same cycle. Without the credit the buffer would appear
    // full for one cycle longer than it is, costing a fetch slot on every pop
    // at the boundary.
    for (int size = 1; size <= kDepth; size++) {
        INFO("size " << size);
        // Without the pop: blocked exactly at a full buffer.
        {
            Fu m;
            m.dut.occ_q = occ_of(1, size);
            m.dut.eval();
            m.launch(1u << 1, 0xC80);
            CHECK(m.go() == (size + 1 <= kDepth));
        }
        // With it: one slot is already leaving, so the boundary moves up by
        // one and a full buffer is eligible.
        {
            Fu m;
            m.dut.occ_q = occ_of(1, size);
            m.dut.hd_pop = static_cast<uint8_t>(1u << 1);
            m.dut.eval();
            m.launch(1u << 1, 0xC80);
            CHECK(m.go());
        }
        // Another warp's pop credits nothing here.
        {
            Fu m;
            m.dut.occ_q = occ_of(1, size) | occ_of(4, kDepth);
            m.dut.hd_pop = static_cast<uint8_t>(1u << 4);
            m.dut.eval();
            m.launch(1u << 1, 0xC80);
            CHECK(m.go() == (size + 1 <= kDepth));
        }
    }
}

TEST_CASE("FetchUnit: residency is set by launch and cleared by the retirement pulse",
          "[rtl][fetch_unit]") {
    // §6.2 step 4 and §6.5. The retirement clears the residency bit at its own
    // edge, and the word the retiring warp still has in flight is dead: the
    // ECALL that retired it is older than that word, so nothing after it will
    // ever execute. The scan is NOT masked -- the pick was committed before
    // the pulse was known -- so the retiring warp can still win one slot, and
    // the word it fetches is dead too.
    Fu m;
    m.launch(0x03u, 0xD00);  // warps 0 and 1
    CHECK(m.dut.active_q == 0x03u);
    CHECK(m.dut.all_inactive == 0);

    // Pointer is 1, so warp 1 wins. Retire it in the same cycle: it still
    // fetches, and the word it fetches is dead.
    fetch_tb::drive_deact(m.dut, 1);
    m.dut.eval();
    CHECK(m.go());
    m.step();
    fetch_tb::clear_deact(m.dut);
    m.dut.eval();
    CHECK(m.dut.active_q == 0x01u);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 1);
    CHECK(m.dut.fd_live == 0);

    // Retire the last one. It is still in this cycle's scan, so it fetches
    // once more -- and that word is dead as well, so nothing of either warp
    // ever reaches decode.
    fetch_tb::drive_deact(m.dut, 0);
    m.dut.eval();
    CHECK(m.go());
    m.step();
    fetch_tb::clear_deact(m.dut);
    m.dut.eval();
    CHECK(m.dut.active_q == 0u);
    CHECK(m.dut.all_inactive == 1);
    CHECK(m.dut.fd_live == 0);
    // From here nothing is resident, so nothing is picked at all.
    CHECK(m.go() == false);
    CHECK(m.dut.skip_all_full == 1);

    // A fresh launch brings a warp back.
    m.launch(1u << 4, 0xE00);
    CHECK(m.dut.active_q == (1u << 4));
    CHECK(m.dut.all_inactive == 0);
}
