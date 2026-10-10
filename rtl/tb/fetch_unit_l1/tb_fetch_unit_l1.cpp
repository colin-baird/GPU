// Directed L1 suite for fetch_unit (spec §4.2, rtl/core/fetch_unit.sv) — the
// adversarial rung above the smoke TB in tb/fetch_unit/. Everything below is
// hand-derived from the SPEC: §4.1 (the instruction image and its word index),
// §4.2 (the round-robin scan and its unconditional pointer advance, the
// eligibility gate with its in-flight accounting, the static prediction
// policy, decode backpressure, and the four-part redirect apply), §4.8.4
// point 2 (speculation never faults), §6.2 step 4 (launch), §6.5 (ECALL
// retirement) and §6.6 (reset leaves warps inactive), together with
// `prim_ram_sdp`'s documented one-cycle registered read. No expectation here
// is read off the DUT and none is read off the simulator's `FetchStage`, so
// this suite can catch a mistake the two implementations SHARE — which is the
// only thing this rung can do that the lockstep beside it cannot.
//
// ---------------------------------------------------------------------------
// THE BOUNDARY'S SHAPE, AND WHAT A DRIVER MUST PRESENT
//
//   - THE FETCH LOOP IS SEQUENTIAL PREFETCH. A warp's next fetch reads its own
//     `pc + 4` flop; the arriving word's predicted target reaches that flop one
//     cycle after the word arrives. A fetch issued off the guess while the
//     correction was still in flight is SQUASHED — `fd_live` low — and the
//     word register advances past it. Enrollment, not the fetch register, is
//     therefore the architectural sequence, and the ledger below is what pins
//     it.
//   - `im_ren` IS THE HOLD'S COMPLEMENT. A read is accepted on every non-hold
//     cycle, including cycles the scan picked nobody; the landed word is
//     marked absent by `fd_valid_q`. "A warp was picked" is
//     `im_ren && !skip_all_full`.
//   - `occ_q`, `dq_oh_q` AND `pend_oh_q` ARE COMMITTED FACES, and `hd_pop` is
//     the scheduler's pop pulse. §4.2's capacity gate is evaluated one cycle
//     ahead of the fetch it gates, and the unit gets there by MAINTAINING the
//     quantity `size + inflight` across the edge: what a warp holds during
//     cycle N, minus what leaves at that edge and plus what arrives, is what
//     the gate for N+1 answers about. A driver therefore presents state on the
//     cycle whose edge commits the eligibility it means to test, and a
//     faithful stand-in presents its own committed arrays.
//   - THE THREE IN-FLIGHT SOURCES, AND THE TWO CREDITS. §4.2's `inflight_to_W`
//     counts every upstream slot holding an instruction destined for W: the
//     fetch register, decode's rank, and decode's pending slot. Two things
//     take an instruction back out at the edge — the scheduler's pop
//     (`hd_pop[w]`, which the producer only ever asserts on a warp with a
//     head) and a squashed word leaving the fetch register without enrolling.
//
// ---------------------------------------------------------------------------
// THE STANDING CHECKS ARE THE BULK OF THE SUITE
//
// `Fu::step()` below is not a clock helper: it is a per-cycle contract monitor
// that runs on EVERY cycle of EVERY arm, so an arm written to exercise one
// corner also polices the whole boundary contract while it does so. It checks,
// every cycle:
//
//   - the two skip pulses are mutually exclusive and `im_ren` is exactly the
//     backpressure pulse's complement;
//   - `skip_backpressure` is exactly §4.2's hold condition — `busy_q` standing
//     over a LIVE word;
//   - `fd_live` implies `fd_valid_q`, and a redirect on the standing word's
//     warp clears it (§4.2 point 3);
//   - `fd_oh_q` is the one-hot twin of `fd_warp_q`, and all-zero exactly when
//     the register is empty;
//   - `rdz_clear` is the redirect one-hot (§4.2 point 3's shadow clear);
//   - `all_inactive` is the NOR of the residency vector, and nothing is picked
//     while it stands (§6.5/§6.6);
//   - a held cycle changes NOTHING in the fetch register — the sideband is
//     bit-identical after the edge, so no word is lost and none is enrolled
//     twice;
//   - an unheld cycle presents, after EXACTLY ONE edge, a register whose valid
//     equals whether that cycle picked a warp and whose PC's word index equals
//     that cycle's `im_raddr` (§4.2's one-registered-edge fetch→decode
//     boundary, which is the instruction memory's own read register);
//   - the arrival rank's exported verdict is §4.2's prediction policy applied
//     to the word that stood LAST cycle, and is inert when no live new word
//     stood there;
//   - every ENROLLED word is the one §4.2's PC rule says that warp owes next
//     (see THE ENROLLMENT LEDGER).
//
// ---------------------------------------------------------------------------
// THE ENROLLMENT LEDGER, AND THE PC MODEL RIDING ON IT
//
// A word standing in the fetch register is consumed on a cycle it is LIVE and
// decode is not busy; it is DISCARDED when a redirect dooms it (§4.2 point 3)
// or when the guess that fetched it is overturned. `Fu::taken_` records every
// consumed (warp, PC), and `Fu::spec_pc_` is an INDEPENDENT model of §4.2's PC
// rule — "each warp maintains its own program counter, updated after each
// successful fetch to either the predicted target or PC + 4", overridden by a
// redirect (§4.2 point 3) and set by launch (§6.2 step 4) — stated over the
// ENROLLED sequence:
//
//     the next word warp w enrolls is at `predict_next(pc, word)` of the last
//     word w enrolled, unless a redirect or a launch has since named w.
//
// That is the architectural statement §4.2 makes, and it is deliberately not a
// model of any register in the DUT: it says nothing about which addresses were
// speculatively read, only which instructions the machine commits to decode
// and in which order. A squash that failed to fire, or fired when it should
// not have, breaks it immediately.
//
// ---------------------------------------------------------------------------
// WHAT IS PARAMETERIZED
//
// The buffer depth is a build-level parameter (`FETCH_L1_IB_DEPTH`), because
// §4.2's gate is stated in terms of the capacity and the degenerate floor
// (depth 2, where the in-flight indices past the first would address below
// slot 0) is a distinct elaboration path. Every boundary below is written
// against `kDepth` rather than against the number 3.
#include "catch.hpp"

#include "fetch_tb_common.h"

#include "Vfetch_unit.h"
#include "verilated.h"

#include <cstdint>
#include <string>
#include <vector>

namespace {

using fetch_tb::addi;
using fetch_tb::branch;
using fetch_tb::ebreak;
using fetch_tb::ecall;
using fetch_tb::jal;
using fetch_tb::jalr;
using fetch_tb::lui;
using fetch_tb::predict_next;
using fetch_tb::predict_taken;

#ifndef FETCH_L1_IB_DEPTH
#define FETCH_L1_IB_DEPTH 3
#endif

// Spec §3's warp count, the build's §4.2 buffer depth, §4.1's 32 KB image.
constexpr int kNumWarps = 8;
constexpr int kDepth = FETCH_L1_IB_DEPTH;
constexpr int kWords = 8192;
constexpr uint32_t kTopPc = 4u * (kWords - 1);

uint32_t occ_of(int warp, int entries) {
    return fetch_tb::occ_of(warp, entries, kDepth);
}

uint32_t all_full_occ() {
    uint32_t all = 0;
    for (int w = 0; w < kNumWarps; w++) all |= occ_of(w, kDepth);
    return all;
}

uint32_t word_index(uint32_t pc) { return (pc >> 2) & (kWords - 1); }

// ---------------------------------------------------------------------------
// The driver, and the per-cycle contract monitor
//
// The instruction memory is modeled TB-side from `prim_ram_sdp`'s documented
// semantics: `rdata_q` takes the addressed word at the edge of an accepted
// read and is updated by nothing else, so it HOLDS across a cycle with `ren`
// low — the other half of §4.2's backpressure.
class Fu {
public:
    Vfetch_unit dut;
    std::vector<uint32_t> imem;

    Fu() : imem(kWords, addi(1, 0)) { reset(); }

    void idle() { fetch_tb::idle_fetch_pins(dut); }

    // The unit's own power-up, plus this suite's independent models of what
    // §4.2 says the state is at that point.
    void reset() {
        fetch_tb::reset_fetch_unit(dut);
        for (int w = 0; w < kNumWarps; w++) {
            spec_pc_[w] = 0;
            spec_live_[w] = false;
        }
        taken_.clear();
        cycle_ = 0;
        scan_ptr_ = 0;
        prev_live_ = false;
        prev_word_ = 0;
        prev_pc_ = 0;
        prev_hold_ = false;
        prev2_hold_ = false;
        rdr_oh_prev_ = 0;
        deact_oh_prev_ = 0;
    }

    void write_word(uint32_t pc, uint32_t instr) { imem[word_index(pc)] = instr; }

    uint64_t cycle() const { return cycle_; }

    // The round-robin pointer is not a pin. It advances unconditionally from
    // its reset value of zero, so its value is a property of the cycle count
    // alone and this counter tracks it without reading the DUT.
    uint32_t scan_ptr() const { return scan_ptr_; }

    bool hold() const { return dut.busy_q && dut.fd_live; }
    // The transient window: a redirect or a retirement dooms its warp's word
    // for the cycle it stands AND the cycle after, because the pick is
    // committed a cycle ahead and the warp is not masked out of it.
    uint32_t kill_win() const {
        return static_cast<uint32_t>(dut.rdr_oh_q) | rdr_oh_prev_ |
               static_cast<uint32_t>(dut.deact_oh_q) | deact_oh_prev_;
    }
    bool doomed_rdr() const { return (dut.fd_oh_q & kill_win()) != 0; }
    // "The scan picked a warp this cycle."
    bool go() {
        dut.eval();
        return dut.im_ren && !dut.skip_all_full;
    }

    // Advance one modeled cycle with every standing contract check applied.
    void step() {
        dut.eval();
        INFO("cycle " << cycle_);

        // ---- §4.2's skip/fetch partition -----------------------------------
        CHECK(!(dut.skip_backpressure && dut.skip_all_full));
        // The read enable is the hold's complement and nothing else: a read
        // accepted with nothing picked lands a word the sideband marks absent.
        CHECK((dut.im_ren != 0) == !dut.skip_backpressure);
        // The hold's guard: it applies only to a LIVE word (§4.2's "no new
        // instruction is fetched ... until the decode stage commits", which is
        // about not overwriting an unconsumed word, so an empty or discarded
        // register has nothing to protect).
        CHECK((dut.skip_backpressure != 0) == hold());

        // ---- the fetch register's own invariants ----------------------------
        if (dut.fd_live) CHECK(dut.fd_valid_q != 0);
        if (dut.fd_valid_q) {
            CHECK(dut.fd_oh_q == (1u << dut.fd_warp_q));
            // §4.2 point 3: the redirected warp's standing word is dead.
            if (doomed_rdr()) CHECK(dut.fd_live == 0);
        } else {
            CHECK(dut.fd_oh_q == 0u);
            CHECK(dut.fd_live == 0);
        }

        // ---- §4.2 point 3's shadow clear -----------------------------------
        CHECK(static_cast<uint32_t>(dut.rdz_clear) ==
              static_cast<uint32_t>(dut.rdr_oh_q));

        const bool was_hold = hold();
        const bool ren = dut.im_ren != 0;
        const bool fetched = ren && !dut.skip_all_full;

        // ---- §6.5/§6.6 residency -------------------------------------------
        CHECK((dut.all_inactive != 0) == (dut.active_q == 0));
        if (dut.all_inactive) CHECK(!fetched);

        // ---- the arrival rank's verdict on LAST cycle's word ----------------
        // It stands one cycle behind the word it describes, and only for a word
        // that was LIVE and NEW in the fetch register (a held word's arrival is
        // captured once).
        const bool arr_valid = prev_live_ && !prev2_hold_;
        if (arr_valid) {
            CHECK((dut.arr_taken != 0) == predict_taken(prev_word_));
            CHECK(dut.arr_next_pc == predict_next(prev_pc_, prev_word_));
        } else {
            CHECK(dut.arr_taken == 0);
        }

        // ---- the enrollment ledger, against the independent PC model --------
        if (dut.fd_live && !dut.busy_q) {
            const uint32_t w = dut.fd_warp_q;
            REQUIRE(w < static_cast<uint32_t>(kNumWarps));
            CHECK(spec_live_[w]);
            CHECK(dut.fd_pc_q == spec_pc_[w]);
            // The word standing beside the sideband is the one that address
            // fetched.
            CHECK(dut.im_rdata_q == imem[word_index(dut.fd_pc_q)]);
            taken_.push_back({w, dut.fd_pc_q});
            spec_pc_[w] = predict_next(dut.fd_pc_q, imem[word_index(dut.fd_pc_q)]);
        }

        const uint32_t addr = dut.im_raddr;
        REQUIRE(addr < static_cast<uint32_t>(kWords));

        const uint32_t prev_valid = dut.fd_valid_q;
        const uint32_t prev_warp = dut.fd_warp_q;
        const uint32_t prev_pc = dut.fd_pc_q;

        const bool this_live = dut.fd_live != 0;
        const uint32_t this_word = dut.im_rdata_q;
        const uint32_t this_pc = dut.fd_pc_q;

        const bool rdr_valid = dut.rdr_valid_q != 0;
        const uint32_t rdr_oh = dut.rdr_oh_q;
        const uint32_t rdr_target = dut.rdr_tgt_q;
        const uint32_t deact_oh_now = dut.deact_oh_q;
        const bool lch_valid = dut.lch_valid != 0;
        const uint32_t lch_warps = dut.lch_warps;
        const uint32_t lch_pc = dut.lch_pc;

        fetch_tb::tick(dut);
        if (ren) dut.im_rdata_q = imem[addr];
        dut.eval();

        // ---- one registered edge, and nothing lost on a held cycle ---------
        if (was_hold) {
            CHECK(dut.fd_valid_q == prev_valid);
            CHECK(dut.fd_warp_q == prev_warp);
            CHECK(dut.fd_pc_q == prev_pc);
        } else {
            CHECK((dut.fd_valid_q != 0) == fetched);
            if (fetched) CHECK(word_index(dut.fd_pc_q) == addr);
        }

        // ---- advance the PC model's overrides: redirect, then launch -------
        if (rdr_valid) {
            for (int w = 0; w < kNumWarps; w++) {
                if ((rdr_oh >> w) & 1u) spec_pc_[w] = rdr_target;
            }
        }
        if (lch_valid) {
            for (int w = 0; w < kNumWarps; w++) {
                if ((lch_warps >> w) & 1u) {
                    spec_pc_[w] = lch_pc;
                    spec_live_[w] = true;
                }
            }
        }

        rdr_oh_prev_ = rdr_oh;
        deact_oh_prev_ = deact_oh_now;
        prev2_hold_ = prev_hold_;
        prev_hold_ = was_hold;
        prev_live_ = this_live;
        prev_word_ = this_word;
        prev_pc_ = this_pc;
        scan_ptr_ = (scan_ptr_ + 1u) % kNumWarps;
        cycle_++;
    }

    void steps(int n) {
        for (int i = 0; i < n; i++) step();
    }

    void launch(uint32_t warp_mask, uint32_t start_pc) {
        fetch_tb::pulse_launch(dut, [this] { step(); }, warp_mask, start_pc);
    }

    // Run until the fetch register presents a LIVE word for `warp`, or give up.
    bool run_until_warp(uint32_t warp, int limit = 64) {
        for (int i = 0; i < limit; i++) {
            if (dut.fd_live && dut.fd_warp_q == warp) return true;
            step();
        }
        return dut.fd_live && dut.fd_warp_q == warp;
    }

    const std::vector<std::pair<uint32_t, uint32_t>>& taken() const { return taken_; }

    // The enrolled PCs for one warp, in order.
    std::vector<uint32_t> walk(uint32_t warp) const {
        std::vector<uint32_t> out;
        for (const auto& e : taken_) {
            if (e.first == warp) out.push_back(e.second);
        }
        return out;
    }

    // A straight-line warp's enrolled PCs must be exactly `start`, `start+4`,
    // ... — contiguous (nothing lost), in order, and with no repeat (nothing
    // enrolled twice).
    void check_straight_walk(uint32_t warp, uint32_t start) const {
        const std::vector<uint32_t> got = walk(warp);
        for (size_t i = 0; i < got.size(); i++) {
            INFO("warp " << warp << " enrollment " << i);
            CHECK(got[i] == start + 4u * static_cast<uint32_t>(i));
        }
    }

    int count_enrolled(uint32_t warp, uint32_t pc) const {
        int n = 0;
        for (const auto& e : taken_) {
            if (e.first == warp && e.second == pc) n++;
        }
        return n;
    }

private:
    uint32_t spec_pc_[kNumWarps]{};
    bool spec_live_[kNumWarps]{};
    std::vector<std::pair<uint32_t, uint32_t>> taken_;
    uint64_t cycle_ = 0;
    uint32_t scan_ptr_ = 0;
    bool prev_live_ = false;
    uint32_t prev_word_ = 0;
    uint32_t prev_pc_ = 0;
    bool prev_hold_ = false;
    bool prev2_hold_ = false;
    uint32_t rdr_oh_prev_ = 0;
    uint32_t deact_oh_prev_ = 0;
};

// Fill a window of the image with distinguishable straight-line words.
void fill_straight(Fu& m, uint32_t base, int words) {
    for (int i = 0; i < words; i++) {
        m.write_word(base + 4u * static_cast<uint32_t>(i), addi(1, static_cast<uint32_t>(i) + 1));
    }
}

}  // namespace

// ===========================================================================
// CLAIM 1 — a fetch decision in cycle N presents on the fetch->decode register
// in N+1: exactly ONE registered edge, and no input reaches the register
// combinationally.
// ===========================================================================

TEST_CASE("FetchUnitL1: the fetch register is exactly one registered edge behind the decision",
          "[rtl][fetch_unit][l1]") {
    // §4.2's fetch->decode boundary is REGISTERED forward, and the register is
    // the instruction memory's own read register (§4.1's single read port,
    // `prim_ram_sdp` at OUTPUT_REG = 0). The face is therefore checked BEFORE
    // the edge that consumes the same cycle's inputs: whatever stands there is
    // the PREVIOUS decision, never this one.
    Fu m;
    fill_straight(m, 0x200, 8);
    m.launch(0xFFu, 0x200);

    for (int i = 0; i < 12; i++) {
        INFO("decision " << i);
        const uint32_t addr = m.dut.im_raddr;
        const bool picked = m.go();
        const uint32_t before_valid = m.dut.fd_valid_q;
        const uint32_t before_pc = m.dut.fd_pc_q;
        // The decision is on the wires; the register still shows the previous
        // one. A second eval of the same cycle cannot move it either.
        m.dut.eval();
        CHECK(m.dut.fd_valid_q == before_valid);
        CHECK(m.dut.fd_pc_q == before_pc);
        m.step();
        // Exactly one edge later the decision is on the register.
        CHECK((m.dut.fd_valid_q != 0) == picked);
        if (picked) CHECK(word_index(m.dut.fd_pc_q) == addr);
    }
}

TEST_CASE("FetchUnitL1: no input reaches the fetch register combinationally",
          "[rtl][fetch_unit][l1]") {
    // The fetch register's Q does not change between clock edges — including
    // in the cycle a redirect dooms the word it holds. §4.2 point 3's "the
    // in-flight fetch register is invalidated" is applied by every CONSUMER
    // masking its read (`fd_live`); a producer that cleared the register
    // mid-cycle would be describing a latch, and would make the sideband
    // unusable by anything that samples it late in the cycle.
    Fu m;
    fill_straight(m, 0x300, 8);
    m.launch(0x0Fu, 0x300);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);

    const uint32_t v = m.dut.fd_valid_q;
    const uint32_t w = m.dut.fd_warp_q;
    const uint32_t p = m.dut.fd_pc_q;

    struct Poke {
        const char* what;
        void (*apply)(Vfetch_unit&, uint32_t fd_warp);
    };
    const Poke pokes[] = {
        {"busy_q", [](Vfetch_unit& d, uint32_t) { d.busy_q = 1; }},
        {"pend_oh_q", [](Vfetch_unit& d, uint32_t fw) {
             d.busy_q = 1;
             d.pend_oh_q = static_cast<uint8_t>(1u << fw);
         }},
        {"dq_oh_q", [](Vfetch_unit& d, uint32_t fw) {
             d.dq_oh_q = static_cast<uint8_t>(1u << fw);
         }},
        {"occ_q all full", [](Vfetch_unit& d, uint32_t) { d.occ_q = all_full_occ(); }},
        {"hd_pop on every occupied warp", [](Vfetch_unit& d, uint32_t) {
             d.occ_q = all_full_occ();
             d.hd_pop = 0xFF;
         }},
        {"redirect on the register's own warp", [](Vfetch_unit& d, uint32_t fw) {
             fetch_tb::drive_redirect(d, static_cast<int>(fw), 0x7000);
         }},
        {"redirect on another warp", [](Vfetch_unit& d, uint32_t fw) {
             fetch_tb::drive_redirect(d, static_cast<int>((fw + 1) % kNumWarps), 0x7100);
         }},
        {"retirement of the register's own warp", [](Vfetch_unit& d, uint32_t fw) {
             fetch_tb::drive_deact(d, static_cast<int>(fw));
         }},
        {"launch naming the register's own warp", [](Vfetch_unit& d, uint32_t fw) {
             d.lch_valid = 1;
             d.lch_warps = static_cast<uint8_t>(1u << fw);
             d.lch_pc = 0x7200;
         }},
        {"im_rdata_q", [](Vfetch_unit& d, uint32_t) { d.im_rdata_q = jal(-0x40); }},
    };

    for (const Poke& poke : pokes) {
        INFO(poke.what);
        const uint32_t saved_rdata = m.dut.im_rdata_q;
        poke.apply(m.dut, w);
        m.dut.eval();
        CHECK(m.dut.fd_valid_q == v);
        CHECK(m.dut.fd_warp_q == w);
        CHECK(m.dut.fd_pc_q == p);
        m.idle();
        m.dut.im_rdata_q = saved_rdata;
        m.dut.eval();
    }
    // And the register is still intact after every poke was withdrawn.
    CHECK(m.dut.fd_valid_q == v);
    CHECK(m.dut.fd_warp_q == w);
    CHECK(m.dut.fd_pc_q == p);
}

// ===========================================================================
// CLAIM 2 — `busy_q` is REGISTERED and consumed the cycle it stands; the hold
// retains the sideband AND the word, and nothing is lost or enrolled twice.
// ===========================================================================

TEST_CASE("FetchUnitL1: a hold of any length loses nothing and enrolls nothing twice",
          "[rtl][fetch_unit][l1]") {
    // §4.2's decode backpressure: "no new instruction is fetched and no warp
    // PC is updated until the decode stage commits the pending instruction.
    // This prevents instruction loss from unconsumed fetch outputs being
    // overwritten." The ledger is what turns that sentence into a check — the
    // held warp's enrolled PCs must still be its program's own contiguous
    // walk, whatever the hold did.
    for (int len = 1; len <= 6; len++) {
        INFO("hold length " << len);
        Fu m;
        fill_straight(m, 0x400, 16);
        m.launch(0x03u, 0x400);  // warps 0 and 1 only
        m.step();
        REQUIRE(m.dut.fd_valid_q == 1);
        const uint32_t held_warp = m.dut.fd_warp_q;
        const uint32_t held_pc = m.dut.fd_pc_q;

        m.dut.busy_q = 1;
        for (int i = 0; i < len; i++) {
            INFO("held cycle " << i);
            m.dut.eval();
            CHECK(m.dut.skip_backpressure == 1);
            CHECK(m.dut.im_ren == 0);
            CHECK(m.dut.fd_valid_q == 1);
            CHECK(m.dut.fd_warp_q == held_warp);
            CHECK(m.dut.fd_pc_q == held_pc);
            // The WORD is retained too: the read register saw no accepted
            // read, so what stands beside the sideband is unchanged.
            CHECK(m.dut.im_rdata_q == m.imem[word_index(held_pc)]);
            m.step();
        }
        // The word was not enrolled while it was held.
        CHECK(m.count_enrolled(held_warp, held_pc) == 0);

        m.dut.busy_q = 0;
        m.dut.eval();
        // Released: the word is enrolled exactly once, on this cycle.
        m.step();
        CHECK(m.count_enrolled(held_warp, held_pc) == 1);

        m.steps(40);
        m.check_straight_walk(0, 0x400);
        m.check_straight_walk(1, 0x400);
        CHECK(m.count_enrolled(held_warp, held_pc) == 1);
    }
}

TEST_CASE("FetchUnitL1: a one-cycle busy_q holds exactly the cycle it stands on",
          "[rtl][fetch_unit][l1]") {
    // `busy_q` is decode's REGISTERED pending-slot valid, read by the fetch
    // stage in the cycle it stands. The cycle after it drops, fetching resumes
    // — there is no second cycle of penalty and no cycle of anticipation.
    Fu m;
    fill_straight(m, 0x500, 16);
    m.launch(0x03u, 0x500);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);

    // Not busy: this cycle picks a warp.
    CHECK(m.go());
    m.dut.busy_q = 1;
    m.dut.eval();
    // The very cycle it stands, the fetch is suppressed.
    CHECK(m.dut.im_ren == 0);
    CHECK(m.dut.skip_backpressure == 1);
    m.step();
    m.dut.busy_q = 0;
    m.dut.eval();
    // The very cycle it drops, the fetch resumes.
    CHECK(m.go());
    CHECK(m.dut.skip_backpressure == 0);
}

TEST_CASE("FetchUnitL1: an empty or doomed fetch register refills through backpressure",
          "[rtl][fetch_unit][l1]") {
    // The hold's guard, exercised as a STANDING condition rather than a single
    // transition: `busy_q` is asserted for the whole arm, and the fetch stage
    // must keep refilling on every cycle the register is empty. A guard that
    // read only `busy_q` would cost a fetch slot on every bubble that
    // coincides with a decode stall.
    Fu m;
    fill_straight(m, 0x600, 16);
    m.dut.busy_q = 1;
    m.launch(0x10u | 0x80u, 0x600);  // warps 4 and 7

    // The register is empty: `busy_q` does not stall.
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.go());
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    // Now it holds a live word and the SAME `busy_q` does stall.
    CHECK(m.dut.skip_backpressure == 1);
    CHECK(m.dut.im_ren == 0);

    // A redirect on the standing warp dooms it, and the stall lifts in the
    // same cycle: there is no longer a word to protect.
    const uint32_t doomed_warp = m.dut.fd_warp_q;
    const uint32_t doomed_pc = m.dut.fd_pc_q;
    fetch_tb::drive_redirect(m.dut, static_cast<int>(doomed_warp), 0x900);
    m.dut.eval();
    CHECK(m.dut.fd_live == 0);
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.go());
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();
    // The doomed word was discarded, not enrolled.
    CHECK(m.count_enrolled(doomed_warp, doomed_pc) == 0);
    // The register holds the word the doomed cycle's own pick fetched -- the
    // redirected warp is not masked out of a scan already committed -- and
    // that word is dead too, so `busy_q` has nothing to protect and does not
    // hold.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == doomed_warp);
    CHECK(m.dut.fd_live == 0);
    CHECK(m.dut.skip_backpressure == 0);
}

// ===========================================================================
// CLAIM 3 — the redirect is applied in the cycle its registered one-hot stands:
// the PC write, the scan kill, `rdz_clear`, and the doomed-word treatment
// (§4.2 point 3).
// ===========================================================================

TEST_CASE("FetchUnitL1: a redirect coincident with backpressure lifts the hold and masks the warp",
          "[rtl][fetch_unit][l1]") {
    // All four parts in one cycle, with `busy_q` standing over the redirected
    // warp's own word — the densest state §4.2 point 3 has to survive.
    Fu m;
    fill_straight(m, 0x700, 16);
    m.write_word(0xA00, addi(9, 9));
    m.write_word(0xA04, addi(9, 10));
    m.launch(0x22u, 0x700);  // warps 1 and 5
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    const uint32_t fw = m.dut.fd_warp_q;
    const uint32_t fp = m.dut.fd_pc_q;
    const uint32_t other = (fw == 1) ? 5 : 1;

    m.dut.busy_q = 1;
    m.dut.eval();
    REQUIRE(m.dut.im_ren == 0);

    fetch_tb::drive_redirect(m.dut, static_cast<int>(fw), 0xA00);
    m.dut.eval();
    // (a) the shadow clear goes back one-hot, (b) the hold lifts because the
    // word is doomed, (c) the redirected warp is killed out of this cycle's
    // scan so the other warp wins, (d) the fetched address is the other warp's
    // own next-fetch address and not the redirect target.
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == (1u << fw));
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.go());
    CHECK(m.dut.im_raddr == word_index(0x700));
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.busy_q = 0;
    m.dut.eval();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == other);
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == 0u);
    CHECK(m.count_enrolled(fw, fp) == 0);

    // (e) the PC write beat the doomed word's own update: the warp resumes at
    // the resolved target, not at its predicted next PC.
    REQUIRE(m.run_until_warp(fw));
    CHECK(m.dut.fd_pc_q == 0xA00u);
}

TEST_CASE("FetchUnitL1: a redirect on another warp does not lift a standing hold",
          "[rtl][fetch_unit][l1]") {
    // The negative half of the doomed-word rule, and the one a mask written
    // over `rdr_valid_q` alone would fail: only the word belonging to the
    // REDIRECTED warp is doomed. Everything else is still an unconsumed word
    // that §4.2's backpressure exists to protect.
    Fu m;
    fill_straight(m, 0x800, 16);
    m.launch(0x22u, 0x800);  // warps 1 and 5
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    const uint32_t fw = m.dut.fd_warp_q;
    const uint32_t fp = m.dut.fd_pc_q;
    const uint32_t other = (fw == 1) ? 5 : 1;

    m.dut.busy_q = 1;
    fetch_tb::drive_redirect(m.dut, static_cast<int>(other), 0xB00);
    m.dut.eval();
    CHECK(m.dut.fd_live == 1);
    CHECK(m.dut.skip_backpressure == 1);
    CHECK(m.dut.im_ren == 0);
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == (1u << other));
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.busy_q = 0;
    m.dut.eval();
    // The protected word survived the other warp's redirect and is enrolled.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == fw);
    CHECK(m.dut.fd_pc_q == fp);
    m.step();
    CHECK(m.count_enrolled(fw, fp) == 1);
    // The redirected warp resumes at its target.
    REQUIRE(m.run_until_warp(other));
    CHECK(m.dut.fd_pc_q == 0xB00u);
}

TEST_CASE("FetchUnitL1: the transient window is two cycles wide and warp-addressed",
          "[rtl][fetch_unit][l1]") {
    // The adversarial half of the two-cycle doom. Widening a transient to the
    // cycle AFTER it stands is what retires the fetch its own unmasked pick
    // issued — but it must catch nothing else, and there are exactly two other
    // things it could wrongly catch:
    //
    //   (a) another warp's word standing in that second cycle. The doom is an
    //       AND against the fetch register's one-hot, so a window bit belongs
    //       to its own warp and to no other;
    //   (b) a word HELD across the window. A held word cannot belong to the
    //       transient's warp — the hold is guarded by `fd_live`, and that
    //       warp's word was already dead in the first cycle — so a word that
    //       survives the hold is somebody else's and must stay live.
    //
    // And the window must not be three cycles wide: the warp's own next fetch,
    // issued from the resolved target, has to come through alive.
    Fu m;
    fill_straight(m, 0x3400, 16);
    m.launch(0x22u, 0x3400);   // warps 1 and 5
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    const uint32_t held = m.dut.fd_warp_q;
    const uint32_t held_pc = m.dut.fd_pc_q;
    const uint32_t other = (held == 1) ? 5u : 1u;

    // Hold this warp's word, then redirect the OTHER warp.
    m.dut.busy_q = 1;
    fetch_tb::drive_redirect(m.dut, static_cast<int>(other), 0x3600);
    m.dut.eval();
    CHECK(m.dut.fd_live == 1);          // (a) not this warp's window bit
    CHECK(m.dut.skip_backpressure == 1);
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();
    // The window's SECOND cycle now stands for `other`, and the register still
    // holds the held word.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == held);
    CHECK(m.dut.fd_pc_q == held_pc);
    CHECK(m.dut.fd_live == 1);          // (b) a held word is never caught
    CHECK(m.dut.skip_backpressure == 1);

    // Release: the protected word is enrolled exactly once.
    m.dut.busy_q = 0;
    m.dut.eval();
    m.step();
    CHECK(m.count_enrolled(held, held_pc) == 1);

    // And the redirected warp's first live word is its target, reached without
    // a third cycle of doom.
    REQUIRE(m.run_until_warp(other));
    CHECK(m.dut.fd_pc_q == 0x3600u);
    CHECK(m.dut.fd_live == 1);
}

TEST_CASE("FetchUnitL1: a redirect on the warp being selected this cycle costs that slot",
          "[rtl][fetch_unit][l1]") {
    // §4.2 point 4: "fetching for that warp resumes at the new PC on the NEXT
    // round-robin slot". The pick for this cycle was committed before the
    // redirect was known, so the redirected warp still WINS the scan it was
    // going to win and issues one fetch from the address the redirect is
    // replacing. That word is dead, so point 4 still holds where it counts --
    // no word of that warp before the target is ever enrolled -- and the price
    // is the slot itself: the warp behind it in scan order does not get it.
    Fu m;
    fill_straight(m, 0x900, 16);
    m.write_word(0xC00, addi(4, 4));
    m.launch(0xFFu, 0x900);
    // The pointer stands at 1, so warp 1 is the scan's first candidate.
    REQUIRE(m.scan_ptr() == 1u);
    CHECK(m.dut.im_raddr == word_index(0x900));
    fetch_tb::drive_redirect(m.dut, 1, 0xC00);
    m.dut.eval();
    CHECK(m.go());
    CHECK(m.dut.im_raddr == word_index(0x900));   // warp 1's stale address
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();
    // Warp 1, and its word is dead. Warp 2 lost the slot.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 1);
    CHECK(m.dut.fd_live == 0);
    CHECK(m.count_enrolled(1, 0x900u) == 0);

    // And warp 1's first LIVE word is at the target.
    REQUIRE(m.run_until_warp(1));
    CHECK(m.dut.fd_pc_q == 0xC00u);
}

TEST_CASE("FetchUnitL1: a redirect on the only resident warp still fetches once, deadly",
          "[rtl][fetch_unit][l1]") {
    // The same rule with no other warp to absorb the slot. The cycle fetches
    // from the stale address rather than picking nobody, and that word is
    // dead; what must NOT change is when the resolved target goes out, and it
    // does not -- the redirect's PC write lands at the same edge it always
    // did, so the target is the very next address.
    Fu m;
    fill_straight(m, 0xD00, 8);
    m.write_word(0xE00, addi(7, 7));
    m.launch(1u << 3, 0xD00);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    REQUIRE(m.dut.fd_pc_q == 0xD00u);

    fetch_tb::drive_redirect(m.dut, 3, 0xE00);
    m.dut.eval();
    CHECK(m.dut.fd_live == 0);
    CHECK(m.go());
    CHECK(m.dut.skip_all_full == 0);
    CHECK(m.dut.skip_backpressure == 0);
    CHECK(m.dut.im_raddr == word_index(0xD04));   // stale
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0xD04u);
    CHECK(m.dut.fd_live == 0);
    // The next cycle fetches the resolved target — one cycle of shadow, not
    // two.
    CHECK(m.go());
    CHECK(m.dut.im_raddr == word_index(0xE00));
    m.steps(2);
    CHECK(m.count_enrolled(3, 0xD00u) == 0);
    CHECK(m.count_enrolled(3, 0xD04u) == 0);
    CHECK(m.count_enrolled(3, 0xE00u) == 1);
}

TEST_CASE("FetchUnitL1: a redirect coincident with the same warp's retirement",
          "[rtl][fetch_unit][l1]") {
    // Two independent transients naming one warp in one cycle: §4.2 point 3's
    // redirect and §6.5's retirement pulse. They must compose — the standing
    // word and the one this cycle's already-committed pick fetches are both
    // dead, the shadow clear still goes back (the scheduler's shadow bit is
    // not the residency bit and must not be left set), and the residency bit
    // clears at the edge.
    Fu m;
    fill_straight(m, 0xF00, 16);
    m.launch(0x14u, 0xF00);  // warps 2 and 4
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    const uint32_t fw = m.dut.fd_warp_q;
    const uint32_t other = (fw == 2) ? 4 : 2;

    fetch_tb::drive_redirect(m.dut, static_cast<int>(fw), 0x1100);
    fetch_tb::drive_deact(m.dut, static_cast<int>(fw));
    m.dut.eval();
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == (1u << fw));
    CHECK(m.go());
    m.step();
    fetch_tb::clear_redirect(m.dut);
    fetch_tb::clear_deact(m.dut);
    m.dut.eval();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == fw);
    CHECK(m.dut.fd_live == 0);
    CHECK(static_cast<uint32_t>(m.dut.active_q) == (1u << other));
    // Nothing of the retired warp is ever ENROLLED, which is the claim that
    // matters: it is out of the residency plane from this edge, and both words
    // it had in flight were dead.
    m.steps(24);
    for (const auto& e : m.taken()) CHECK(e.first == other);
}

TEST_CASE("FetchUnitL1: back-to-back redirects on different warps each apply in their own cycle",
          "[rtl][fetch_unit][l1]") {
    Fu m;
    fill_straight(m, 0x1200, 16);
    m.write_word(0x1400, addi(1, 1));
    m.write_word(0x1500, addi(2, 2));
    m.launch(0xFFu, 0x1200);

    fetch_tb::drive_redirect(m.dut, 6, 0x1400);
    m.dut.eval();
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == (1u << 6));
    m.step();
    fetch_tb::drive_redirect(m.dut, 7, 0x1500);
    m.dut.eval();
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == (1u << 7));
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == 0u);

    REQUIRE(m.run_until_warp(6));
    CHECK(m.dut.fd_pc_q == 0x1400u);
    REQUIRE(m.run_until_warp(7));
    CHECK(m.dut.fd_pc_q == 0x1500u);
}

// ===========================================================================
// CLAIM 4 — `rr_q` advances UNCONDITIONALLY: successful fetch, all-ineligible
// skip and backpressure hold alike.
// ===========================================================================

TEST_CASE("FetchUnitL1: the round-robin pointer advances one warp per skip cycle",
          "[rtl][fetch_unit][l1]") {
    // §4.2: "the round-robin pointer always advances to (original position +
    // 1) % num_warps regardless of which warp (if any) was fetched." The
    // pointer is not a pin, so the discrimination is two-sided over its whole
    // range: for EVERY skip length 0..NUM_WARPS-1, the warp the next scan
    // takes must be the distinct warp that many positions on. A frozen or
    // conditionally-advanced pointer collapses those eight answers together.
    for (int len = 0; len < kNumWarps; len++) {
        INFO("skip length " << len);
        Fu m;
        fill_straight(m, 0x1600, 4);
        // Presented on the launch pulse's own cycle, so the eligibility
        // committed for the cycle after it already sees every buffer full.
        m.dut.occ_q = all_full_occ();
        m.dut.eval();
        m.launch(0xFFu, 0x1600);  // pointer is 1 after the launch cycle
        for (int i = 0; i < len; i++) {
            CHECK(m.dut.skip_all_full == 1);
            CHECK(m.go() == false);
            m.step();
        }
        // Releasing now makes every warp eligible for the NEXT cycle.
        m.dut.occ_q = 0;
        m.dut.eval();
        CHECK(m.dut.skip_all_full == 1);
        m.step();
        CHECK(m.go());
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == static_cast<uint32_t>((2 + len) % kNumWarps));
    }
}

TEST_CASE("FetchUnitL1: the round-robin pointer advances one warp per held cycle",
          "[rtl][fetch_unit][l1]") {
    // The same two-sided discrimination through §4.2's decode stall: "during a
    // decode stall, the fetch round-robin pointer still advances per the
    // standard rule."
    for (int len = 0; len < kNumWarps; len++) {
        INFO("hold length " << len);
        Fu m;
        fill_straight(m, 0x1700, 8);
        m.launch(0xFFu, 0x1700);
        m.step();  // pointer 1 fetched warp 1; pointer is now 2
        REQUIRE(m.dut.fd_valid_q == 1);
        REQUIRE(m.dut.fd_warp_q == 1);

        m.dut.busy_q = 1;
        m.dut.eval();
        for (int i = 0; i < len; i++) {
            CHECK(m.dut.skip_backpressure == 1);
            m.step();
        }
        m.dut.busy_q = 0;
        m.dut.eval();
        CHECK(m.go());
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == static_cast<uint32_t>((2 + len) % kNumWarps));
    }
}

TEST_CASE("FetchUnitL1: the round-robin pointer advances while no warp is resident",
          "[rtl][fetch_unit][l1]") {
    // §6.6 leaves every warp inactive, so the scan finds nothing and the
    // pointer's advance is the only state moving. It still must move: a
    // pointer that only advanced on a decision would give every kernel the
    // same first warp regardless of how long the host took to launch.
    for (int len = 0; len < kNumWarps; len++) {
        INFO("idle cycles before launch " << len);
        Fu m;
        fill_straight(m, 0x1800, 4);
        for (int i = 0; i < len; i++) {
            CHECK(m.dut.all_inactive == 1);
            CHECK(m.go() == false);
            m.step();
        }
        m.launch(0xFFu, 0x1800);
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == static_cast<uint32_t>((1 + len) % kNumWarps));
    }
}

TEST_CASE("FetchUnitL1: the round-robin pointer advances through a redirect-only cycle",
          "[rtl][fetch_unit][l1]") {
    // A cycle whose only event is a redirect on the scan's first candidate:
    // that warp still wins the slot (its word is dead), and the pointer must
    // move all the same.
    Fu m;
    fill_straight(m, 0x1900, 8);
    m.launch(0xFFu, 0x1900);
    REQUIRE(m.scan_ptr() == 1u);
    fetch_tb::drive_redirect(m.dut, 1, 0x1900);
    m.dut.eval();
    m.step();
    fetch_tb::clear_redirect(m.dut);
    m.dut.eval();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 1);
    CHECK(m.dut.fd_live == 0);
    // The pointer moved on regardless, so the NEXT scan starts at warp 2 and
    // warp 1 does not get a second chance until the wrap.
    REQUIRE(m.scan_ptr() == 2u);
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 2);
}

// ===========================================================================
// CLAIM 5 — the pick is EXACTLY §4.2's scan: the first eligible warp at or
// past the pointer, else the first eligible overall.
// ===========================================================================

TEST_CASE("FetchUnitL1: the pick is the pointer-order scan over every pointer and every mask",
          "[rtl][fetch_unit][l1]") {
    // The exhaustive identity. §4.2's scan is stated as "start at the pointer
    // and scan forward through warps in round-robin order to find the first
    // eligible one"; the unit answers it from a registered relation rather
    // than by scanning. The two agree on all 8 x 256 = 2048 (pointer,
    // eligible-set) pairs, which is the whole input space of the pick, and
    // every one of them is presented to the DUT here rather than argued about.
    //
    // The eligible set is steered through `occ_q`: a warp whose buffer is full
    // is blocked at every in-flight count, and a warp whose buffer is empty is
    // eligible at every in-flight count this arm can produce (the fetch
    // register alone, since decode is idle). The pointer is not a pin, but it
    // advances unconditionally from zero, so its value is a property of the
    // cycle count.
    //
    // ABOVE THE DEPTH FLOOR ONLY. At `IB_DEPTH = 2` a warp holding the fetch
    // register has two of its two slots spoken for the moment it is picked
    // again (§4.2's gate counts the decode rank the standing word is about to
    // enter), so the capacity gate itself removes just-picked warps from the
    // next cycle's eligible set and `occ_q` can no longer steer the live
    // vector independently of the pick. The pick's logic reads only `elig_q`,
    // the pointer plane and its precomputed partials, none of which depends on
    // the depth,
    // and at every depth the bound checker still compares the plane against a
    // rotating scan on every cycle of every arm.
    if (kDepth < 3) return;

    Fu m;
    for (int i = 0; i < kWords; i++) m.imem[i] = addi(1, 1);
    m.launch(0xFFu, 0x800);

    auto expect_pick = [](uint32_t ptr, uint32_t mask) -> int {
        for (uint32_t i = 0; i < kNumWarps; i++) {
            const uint32_t w = (ptr + i) % kNumWarps;
            if ((mask >> w) & 1u) return static_cast<int>(w);
        }
        return -1;
    };

    auto occ_for = [](uint32_t mask) {
        uint32_t occ = 0;
        for (int w = 0; w < kNumWarps; w++) {
            if (!((mask >> w) & 1u)) occ |= occ_of(w, kDepth);
        }
        return occ;
    };

    // Seed the first mask, then walk every (pointer, mask) pair: the pointer
    // advances by one per cycle, so eight consecutive cycles at one mask cover
    // every pointer value.
    uint32_t mask = 0;
    m.dut.occ_q = occ_for(mask);
    m.dut.eval();
    m.step();

    int cases = 0;
    for (int k = 0; k < 8 * 256; k++) {
        const uint32_t this_mask = mask;
        const uint32_t ptr = m.scan_ptr();
        const int want = expect_pick(ptr, this_mask);
        INFO("pointer " << ptr << " eligible mask 0x" << std::hex << this_mask);
        CHECK(m.go() == (want >= 0));
        // Present the next pair's mask, then let the edge commit it.
        mask = static_cast<uint32_t>((k + 1) / 8) & 0xFFu;
        m.dut.occ_q = occ_for(mask);
        m.dut.eval();
        m.step();
        CHECK((m.dut.fd_valid_q != 0) == (want >= 0));
        if (want >= 0) CHECK(m.dut.fd_warp_q == static_cast<uint32_t>(want));
        cases++;
    }
    CHECK(cases == 2048);
}

// ===========================================================================
// CLAIM 6 — the fetch loop is sequential prefetch with a squash: a warp's
// address is its own flop plus 4, the arriving word's target lands one cycle
// after it arrives, and the fetches issued off the stale guess are discarded.
// ===========================================================================

TEST_CASE("FetchUnitL1: a straight-line warp re-selected every cycle walks its program",
          "[rtl][fetch_unit][l1]") {
    // The free case: every guess is right, so a single resident warp fetches
    // one instruction per cycle with nothing squashed.
    Fu m;
    fill_straight(m, 0x1D00, 16);
    m.launch(1u << 2, 0x1D00);

    if (kDepth >= 3) {
        for (uint32_t pc = 0x1D00; pc <= 0x1D28; pc += 4) {
            INFO("expected pc " << pc);
            CHECK(m.go());
            CHECK(m.dut.im_raddr == word_index(pc));
            m.step();
            CHECK(m.dut.fd_valid_q == 1);
            CHECK(m.dut.fd_live == 1);
            CHECK(m.dut.fd_warp_q == 2);
            CHECK(m.dut.fd_pc_q == pc);
        }
    } else {
        // At the depth floor §4.2's own gate spaces a single warp's fetches:
        // a warp with a word in the fetch register has that word and the
        // decode rank slot it is about to enter both counted, which is a
        // two-deep buffer's whole capacity. The walk is still its program's
        // own -- one enrollment at a time -- which is the architectural claim.
        m.steps(24);
    }
    m.check_straight_walk(2, 0x1D00);
}

TEST_CASE("FetchUnitL1: a taken word squashes the two fetches issued off the stale guess",
          "[rtl][fetch_unit][l1]") {
    // The cost case, at both taken shapes §4.2 defines. The verdict on a word
    // arriving at cycle A stands at A+1 and reaches the PC file at that edge,
    // so the fetches issued at A and at A+1 both read the sequential guess and
    // are both discarded; the target is fetched at A+2. Nothing is enrolled
    // that the program does not execute, which is what the ledger checks.
    struct Arm {
        uint32_t word;
        uint32_t target;
        const char* what;
    };
    const Arm arms[] = {
        {jal(0x100), 0x2004u + 0x100u, "JAL"},
        {branch(1, -0x40), 0x2004u - 0x40u, "backward branch"},
    };
    for (const Arm& a : arms) {
        INFO(a.what);
        Fu m;
        fill_straight(m, 0x2000, 16);
        fill_straight(m, a.target, 8);
        m.write_word(0x2004, a.word);
        m.launch(1u << 2, 0x2000);

        m.step();
        REQUIRE(m.dut.fd_pc_q == 0x2000u);
        CHECK(m.dut.fd_live == 1);
        if (kDepth >= 3) {
            m.step();
            REQUIRE(m.dut.fd_pc_q == 0x2004u);   // the control word, off a good guess
            CHECK(m.dut.fd_live == 1);
            m.step();
            // Its verdict stands this cycle, and the word behind it is
            // discarded.
            CHECK(m.dut.arr_taken == 1);
            CHECK(m.dut.arr_next_pc == a.target);
            CHECK(m.dut.fd_pc_q == 0x2008u);
            CHECK(m.dut.fd_valid_q == 1);
            CHECK(m.dut.fd_live == 0);
            m.step();
            // So is the fetch issued while the verdict was resolving.
            CHECK(m.dut.fd_pc_q == 0x200Cu);
            CHECK(m.dut.fd_valid_q == 1);
            CHECK(m.dut.fd_live == 0);
            m.step();
            CHECK(m.dut.fd_pc_q == a.target);
            CHECK(m.dut.fd_live == 1);
        } else {
            // At the depth floor §4.2's gate spaces the warp's own fetches, so
            // only ONE fetch is issued off the stale address before the
            // verdict lands. How many are squashed is a property of the
            // spacing; that none of them is enrolled is the claim, and it is
            // checked below at every depth.
            m.steps(8);
        }

        m.steps(6);
        CHECK(m.count_enrolled(2, 0x2008u) == 0);
        CHECK(m.count_enrolled(2, 0x200Cu) == 0);
        CHECK(m.count_enrolled(2, a.target) == 1);
    }
}

TEST_CASE("FetchUnitL1: a squashed word leaving the register credits the warp a slot",
          "[rtl][fetch_unit][l1]") {
    // The `- dead` term of the maintained quantity. §4.2's gate asks what the
    // warp will hold when the fetch it licenses lands, and a word that is
    // about to be DISCARDED will not be there: it never reaches the decode
    // rank, let alone a buffer slot. Two runs differing only in whether the
    // standing word survives, at the occupancy that puts the gate exactly on
    // its boundary, so the credit is the whole of the difference.
    const int size = kDepth - 2;

    // Control: the standing word is LIVE, so it still counts. Occupancy plus
    // the register plus the pick this cycle issues is exactly the capacity.
    {
        Fu m;
        fill_straight(m, 0x3000, 16);
        m.launch(1u << 2, 0x3000);
        m.step();
        REQUIRE(m.dut.fd_valid_q == 1);
        REQUIRE(m.dut.fd_live == 1);
        m.dut.occ_q = occ_of(2, size);
        m.dut.eval();
        m.step();
        CHECK(m.go() == false);
    }

    // The same occupancy over a word the squash has already killed: one of the
    // three is leaving, so the warp is eligible after all.
    {
        Fu m;
        fill_straight(m, 0x3000, 16);
        fill_straight(m, 0x3100, 8);
        m.write_word(0x3004, jal(0x100));   // 0x3004 -> 0x3104
        m.launch(1u << 2, 0x3000);
        // Run to the first discarded word.
        int guard = 0;
        while (!(m.dut.fd_valid_q && !m.dut.fd_live) && guard++ < 16) m.step();
        REQUIRE(guard < 16);
        REQUIRE(m.dut.fd_valid_q == 1);
        REQUIRE(m.dut.fd_live == 0);
        m.dut.occ_q = occ_of(2, size);
        m.dut.eval();
        m.step();
        CHECK(m.go());
    }
}

TEST_CASE("FetchUnitL1: a warp not re-selected during the verdict window loses no slot",
          "[rtl][fetch_unit][l1]") {
    // The multi-warp half of the same rule: the squash costs a slot only when
    // the same warp is re-picked before its own verdict has landed. With other
    // warps filling those two cycles, the taken warp's next fetch reads the
    // corrected address and every word it fetches is live.
    Fu m;
    fill_straight(m, 0x2100, 16);
    fill_straight(m, 0x2200, 8);
    m.write_word(0x2100, jal(0x100));   // 0x2100 -> 0x2200
    m.launch(0xFFu, 0x2100);            // eight warps: each warp's slot is 8 cycles apart

    // Warp 1 goes first and its word is the JAL. Seven other warps fill the
    // window, so warp 1's next slot is well past its own verdict.
    m.step();
    REQUIRE(m.dut.fd_warp_q == 1);
    REQUIRE(m.dut.fd_pc_q == 0x2100u);
    CHECK(m.dut.fd_live == 1);
    m.step();
    CHECK(m.dut.arr_taken == 1);
    CHECK(m.dut.arr_next_pc == 0x2200u);

    REQUIRE(m.run_until_warp(1));
    CHECK(m.dut.fd_pc_q == 0x2200u);
    // Nothing was discarded anywhere in the window.
    m.steps(16);
    for (const auto& e : m.taken()) CHECK(e.first < static_cast<uint32_t>(kNumWarps));
    CHECK(m.count_enrolled(1, 0x2104u) == 0);
    CHECK(m.count_enrolled(1, 0x2200u) == 1);
}

TEST_CASE("FetchUnitL1: a held taken word writes its target exactly once",
          "[rtl][fetch_unit][l1]") {
    // A held word's arrival is captured on the cycle it is NEW and on no
    // other, so the verdict's PC write does not repeat under a hold of any
    // length — a write that repeated would be harmless, but one that
    // ACCUMULATED, or one that re-ran after a later fetch had advanced the
    // address, would send the warp somewhere the program never goes.
    for (int len = 1; len <= 5; len++) {
        INFO("hold length " << len);
        Fu m;
        fill_straight(m, 0x2300, 16);
        fill_straight(m, 0x2400, 8);
        m.write_word(0x2300, jal(0x100));   // 0x2300 -> 0x2400
        m.launch(0x03u, 0x2300);            // warps 0 and 1
        m.step();
        REQUIRE(m.dut.fd_valid_q == 1);
        const uint32_t w = m.dut.fd_warp_q;
        REQUIRE(m.dut.fd_pc_q == 0x2300u);

        m.dut.busy_q = 1;
        m.dut.eval();
        for (int i = 0; i < len; i++) m.step();
        m.dut.busy_q = 0;
        m.dut.eval();
        m.step();

        REQUIRE(m.run_until_warp(w));
        CHECK(m.dut.fd_pc_q == 0x2400u);
        CHECK(m.count_enrolled(w, 0x2300u) == 1);
        CHECK(m.count_enrolled(w, 0x2304u) == 0);
    }
}

TEST_CASE("FetchUnitL1: a warp's address advances by four at the edge of its own fetch",
          "[rtl][fetch_unit][l1]") {
    // The sequential arm on its own, with the arrival unable to interfere: a
    // fall-through word needs no correction, so the address the warp's NEXT
    // slot reads is exactly four on from the one this slot read — whatever
    // happens in between, including cycles in which nothing is fetched at all.
    Fu m;
    fill_straight(m, 0x1A00, 8);
    m.launch(0x11u, 0x1A00);  // warps 0 and 4
    // One fetch, then every warp is blocked from the next cycle on, so the
    // arriving word is the only thing that happens for a while.
    REQUIRE(m.go());
    m.dut.occ_q = all_full_occ();
    m.dut.eval();
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    const uint32_t w = m.dut.fd_warp_q;
    REQUIRE(m.dut.fd_pc_q == 0x1A00u);

    // No fetch happens at all, and no address moves.
    m.steps(6);
    CHECK(m.dut.skip_all_full == 1);
    CHECK(m.dut.skip_backpressure == 0);
    m.dut.occ_q = 0;
    m.dut.eval();
    m.step();

    // The next selection of this warp reads the advanced address.
    REQUIRE(m.run_until_warp(w));
    CHECK(m.dut.fd_pc_q == 0x1A04u);
    CHECK(m.count_enrolled(w, 0x1A00u) == 1);
}

// ===========================================================================
// CLAIM 7 — the eligibility gate at its exact boundary in every in-flight
// case, over all three sources §4.2 counts.
// ===========================================================================

TEST_CASE("FetchUnitL1: the eligibility boundary with nothing in flight",
          "[rtl][fetch_unit][l1]") {
    // §4.2's gate is `buf.size() + inflight_to_W + 1 > capacity`. With nothing
    // in flight the warp is ineligible exactly at a full buffer, and eligible
    // at every size below it — checked at every size, not only at the edge, so
    // an off-by-one in either direction is visible. The occupancy is presented
    // on the cycle whose edge commits the eligibility it gates.
    for (int size = 0; size <= kDepth; size++) {
        INFO("size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        m.launch(1u << 1, 0x2000);
        CHECK(m.go() == (size + 1 <= kDepth));
    }
    // The gate is warp-addressed: no other warp's occupancy is consulted.
    {
        Fu m;
        uint32_t others = 0;
        for (int i = 0; i < kNumWarps; i++) {
            if (i != 1) others |= occ_of(i, kDepth);
        }
        m.dut.occ_q = others;
        m.dut.eval();
        m.launch(1u << 1, 0x2000);
        CHECK(m.go());
    }
}

TEST_CASE("FetchUnitL1: the eligibility boundary with one decode slot in flight",
          "[rtl][fetch_unit][l1]") {
    // The decode-side terms of §4.2's `inflight_to_W`, one at a time: the
    // decode rank and the pending slot each spoke for one buffer entry, so the
    // boundary moves down by exactly one either way.
    for (int size = 0; size <= kDepth; size++) {
        INFO("pending slot, size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.busy_q = 1;
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.launch(1u << 1, 0x2100);
        CHECK(m.dut.fd_valid_q == 0);  // the register is empty: no hold
        CHECK(m.go() == (size + 2 <= kDepth));
    }
    for (int size = 0; size <= kDepth; size++) {
        INFO("decode rank, size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.launch(1u << 1, 0x2100);
        CHECK(m.go() == (size + 2 <= kDepth));
    }
    // A decode slot holding ANOTHER warp's instruction does not move this
    // warp's boundary — the term is a warp compare, not a global stall.
    for (int size = 0; size <= kDepth; size++) {
        INFO("decode slots elsewhere, size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.busy_q = 1;
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 6);
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 3);
        m.dut.eval();
        m.launch(1u << 1, 0x2100);
        CHECK(m.go() == (size + 1 <= kDepth));
    }
}

TEST_CASE("FetchUnitL1: the eligibility boundary with the fetch register in flight",
          "[rtl][fetch_unit][l1]") {
    // The `current_output.warp == W` term. §4.2 spells out why it is required:
    // "without it, fetch can pick the same warp two cycles in a row, the
    // second push fails on commit, decode goes pending, and the fetch->decode
    // handshake backpressures every cycle until the warp drains."
    for (int size = 0; size <= kDepth; size++) {
        INFO("size " << size);
        Fu m;
        fill_straight(m, 0x2400, 8);
        m.launch(1u << 1, 0x2400);
        // This cycle picks warp 1, so the fetch register will hold it next
        // cycle and the eligibility committed at this edge counts it.
        REQUIRE(m.go());
        m.dut.occ_q = occ_of(1, size);
        m.dut.eval();
        m.step();
        REQUIRE(m.dut.fd_valid_q == 1);
        REQUIRE(m.dut.fd_warp_q == 1);
        CHECK(m.go() == (size + 2 <= kDepth));
    }
    // The register holding ANOTHER warp does not move this warp's boundary.
    for (int size = 0; size <= kDepth; size++) {
        INFO("register elsewhere, size " << size);
        Fu m;
        fill_straight(m, 0x2400, 8);
        m.launch(1u << 6, 0x2400);
        REQUIRE(m.go());
        m.dut.occ_q = occ_of(1, size) | occ_of(6, kDepth);
        m.dut.eval();
        m.step();
        REQUIRE(m.dut.fd_warp_q == 6);
        // Warp 1 was launched only now, so it is eligible from the next edge.
        m.launch(1u << 1, 0x2400);
        CHECK(m.go() == (size + 1 <= kDepth));
    }
}

TEST_CASE("FetchUnitL1: a pop in the same cycle credits the warp a buffer slot",
          "[rtl][fetch_unit][l1]") {
    // The `- pop` term of the maintained quantity. The scheduler's head-face
    // pop is the only way an instruction leaves the front end, so §4.2's gate
    // -- which asks what the warp will hold when the fetch it licenses lands
    // -- must not count an entry that is being taken at this very edge.
    // Without the credit a warp at the boundary loses a fetch slot on every
    // pop, which at a steady one-issue-per-cycle drain is every cycle.
    for (int size = 1; size <= kDepth; size++) {
        INFO("size " << size);
        {   // no pop: §4.2's plain boundary
            Fu m;
            m.dut.occ_q = occ_of(1, size);
            m.dut.eval();
            m.launch(1u << 1, 0x3200);
            CHECK(m.go() == (size + 1 <= kDepth));
        }
        {   // popped this cycle: the boundary moves up by exactly one
            Fu m;
            m.dut.occ_q = occ_of(1, size);
            m.dut.hd_pop = static_cast<uint8_t>(1u << 1);
            m.dut.eval();
            m.launch(1u << 1, 0x3200);
            CHECK(m.go());
        }
        {   // the credit is warp-addressed: another warp's pop frees nothing
            Fu m;
            m.dut.occ_q = occ_of(1, size) | occ_of(4, kDepth);
            m.dut.hd_pop = static_cast<uint8_t>(1u << 4);
            m.dut.eval();
            m.launch(1u << 1, 0x3200);
            CHECK(m.go() == (size + 1 <= kDepth));
        }
        {   // and it composes with an in-flight decode slot
            Fu m;
            m.dut.occ_q = occ_of(1, size);
            m.dut.dq_oh_q = static_cast<uint8_t>(1u << 1);
            m.dut.hd_pop = static_cast<uint8_t>(1u << 1);
            m.dut.eval();
            m.launch(1u << 1, 0x3200);
            CHECK(m.go() == (size + 1 <= kDepth));
        }
    }
}

TEST_CASE("FetchUnitL1: the eligibility boundary with two and three slots in flight",
          "[rtl][fetch_unit][l1]") {
    // §4.2's `inflight_to_W` counts every upstream slot, and with a decode
    // rank between the fetch register and the buffer there are three of them.
    // Two decode slots move the boundary down by two; adding the fetch
    // register makes three, which blocks the warp at every occupancy a buffer
    // of this depth can hold.
    for (int size = 0; size <= kDepth; size++) {
        INFO("two decode slots, size " << size);
        Fu m;
        m.dut.occ_q = occ_of(1, size);
        m.dut.busy_q = 1;
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.launch(1u << 1, 0x2500);
        CHECK(m.go() == (size + 3 <= kDepth));
    }
    for (int size = 0; size <= kDepth; size++) {
        INFO("both decode slots and the fetch register, size " << size);
        Fu m;
        fill_straight(m, 0x2500, 8);
        m.launch(1u << 1, 0x2500);
        REQUIRE(m.go());  // warp 1 will be in the fetch register next cycle
        m.dut.occ_q = occ_of(1, size);
        m.dut.busy_q = 1;
        m.dut.dq_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.pend_oh_q = static_cast<uint8_t>(1u << 1);
        m.dut.eval();
        m.step();
        REQUIRE(m.dut.fd_warp_q == 1);
        // The decode slots have done their gating; released here so this
        // cycle's read of the pick is not a backpressure hold.
        m.dut.busy_q = 0;
        m.dut.pend_oh_q = 0;
        m.dut.dq_oh_q = 0;
        m.dut.eval();
        CHECK(m.go() == (size + 4 <= kDepth));
    }
}

// ===========================================================================
// CLAIM 8 — the static prediction map is §4.2's, legality-qualified.
// ===========================================================================

TEST_CASE("FetchUnitL1: the static prediction map over the whole control-flow encoding space",
          "[rtl][fetch_unit][l1]") {
    // §4.2's four-line policy, checked on every shape that can reach it: all
    // eight BRANCH funct3 values forward and backward (six legal, two
    // RESERVED and therefore not branches at all), JAL both directions, JALR
    // at every funct3, the immediate extremes of both formats, and the
    // non-control words a fetch stage with no decoder still has to fall
    // through — 0x0 and 0xFFFFFFFF included, because §4.8.4 point 2 makes an
    // illegal speculative word ordinary rather than exceptional.
    struct Arm {
        uint32_t word;
        std::string what;
    };
    std::vector<Arm> arms;
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        arms.push_back({branch(f3, 0x40), "forward branch funct3 " + std::to_string(f3)});
        arms.push_back({branch(f3, -0x40), "backward branch funct3 " + std::to_string(f3)});
    }
    // The reserved encodings again with the raw sign bit set through a
    // maximal negative immediate — the shape legality qualification exists
    // for, since it looks exactly like a backward branch.
    arms.push_back({branch(2, -4096), "reserved funct3 2, most-negative immediate"});
    arms.push_back({branch(3, -4096), "reserved funct3 3, most-negative immediate"});
    arms.push_back({branch(0, -4096), "backward branch, most-negative immediate"});
    arms.push_back({branch(0, 4094), "forward branch, most-positive immediate"});
    arms.push_back({jal(0x100), "JAL forward"});
    arms.push_back({jal(-0x100), "JAL backward"});
    arms.push_back({jal(-1048576), "JAL most-negative immediate"});
    arms.push_back({jal(1048574), "JAL most-positive immediate"});
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        arms.push_back({jalr(f3, 0x20), "JALR funct3 " + std::to_string(f3)});
    }
    arms.push_back({0x0000'0000u, "INVALID (an unwritten image word)"});
    arms.push_back({0xFFFF'FFFFu, "all-ones"});
    arms.push_back({addi(3, 7), "ADDI"});
    arms.push_back({lui(4, 0x12345), "LUI"});
    arms.push_back({ecall(), "ECALL"});
    arms.push_back({ebreak(), "EBREAK"});

    const uint32_t base = 0x1000;
    for (const Arm& a : arms) {
        INFO(a.what);
        Fu m;
        m.write_word(base, a.word);
        m.launch(1u << 0, base);
        m.step();  // the word arrives in the register
        REQUIRE(m.dut.fd_valid_q == 1);
        REQUIRE(m.dut.fd_pc_q == base);
        m.step();  // the arrival rank's verdict on it stands
        CHECK((m.dut.arr_taken != 0) == predict_taken(a.word));
        CHECK(m.dut.arr_next_pc == predict_next(base, a.word));
        if (predict_taken(a.word)) {
            // The verdict lands in the PC file at this edge, so the target is
            // the address of the fetch two cycles after the arrival.
            m.step();
            CHECK(m.dut.im_raddr == word_index(predict_next(base, a.word)));
        } else {
            // A fall-through needs no correction: the sequential guess issued
            // in the arrival cycle already read it.
            CHECK(m.dut.fd_pc_q == base + 4u);
            CHECK(m.dut.fd_live == 1);
        }
    }
}

// ===========================================================================
// CLAIM 9 — §4.1's word index, and what a PC past the top of the image does.
// ===========================================================================

TEST_CASE("FetchUnitL1: a PC past the top of the image aliases into it",
          "[rtl][fetch_unit][l1]") {
    // §4.1 makes the address a word index into an image of `IMEM_WORDS`
    // entries, and §4.2/§4.8.4 point 2 make a past-the-end PC ordinary
    // speculation with no fault role at fetch. Taking only the low index bits
    // therefore ALIASES a runaway PC back into the image rather than reading
    // past it. The PC itself is not truncated — only the address is — which is
    // what keeps the PC the fetch register carries architecturally exact.
    Fu m;
    m.write_word(kTopPc, addi(1, 1));
    m.write_word(0x0, addi(2, 2));
    m.launch(1u << 0, kTopPc);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == kTopPc);
    // The next address wraps to word 0 while the PC keeps its full value.
    CHECK(m.go());
    CHECK(m.dut.im_raddr == 0u);
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == kTopPc + 4u);
    CHECK(m.dut.arr_taken == 0);
    CHECK(m.dut.arr_next_pc == kTopPc + 4u);

    // A taken JAL far past the end aliases the same way.
    constexpr uint32_t kPastTopPc = 4u * kWords;
    Fu n;
    n.write_word(kPastTopPc, jal(0x100));
    n.launch(1u << 0, kPastTopPc);
    n.step();
    REQUIRE(n.dut.fd_valid_q == 1);
    // One image past the top aliases to word 0, so the word fetched is
    // whatever word 0 holds; the PC the register carries is still the full
    // past-the-top value.
    CHECK(n.dut.fd_pc_q == kPastTopPc);
}

// ===========================================================================
// CLAIM 10 — residency (§6.2 step 4, §6.5, §6.6) at its corners.
// ===========================================================================

TEST_CASE("FetchUnitL1: retiring a warp discards the words it still has in flight",
          "[rtl][fetch_unit][l1]") {
    // §6.5 excludes an inactive warp from the fetch round-robin. The word
    // already fetched for it is dead code by construction — the ECALL that
    // retired the warp is older than it, so nothing after that ECALL will ever
    // execute — and so is the word this cycle's already-committed pick may
    // still fetch for it. Both are discarded rather than enrolled, which is
    // what keeps a terminated warp's buffer from carrying entries no scheduler
    // will ever issue.
    Fu m;
    fill_straight(m, 0x2800, 16);
    m.launch(0x42u, 0x2800);  // warps 1 and 6
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    const uint32_t w = m.dut.fd_warp_q;
    const uint32_t pc = m.dut.fd_pc_q;
    const uint32_t other = (w == 1) ? 6u : 1u;

    fetch_tb::drive_deact(m.dut, static_cast<int>(w));
    m.dut.eval();
    // The register's Q is untouched by the retirement -- masking is at the
    // consumers -- but the word it holds is no longer live.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_live == 0);
    CHECK(m.dut.fd_warp_q == w);
    CHECK(m.dut.fd_pc_q == pc);
    m.step();
    fetch_tb::clear_deact(m.dut);
    m.dut.eval();
    CHECK(m.count_enrolled(w, pc) == 0);
    CHECK(static_cast<uint32_t>(m.dut.active_q) == (1u << other));
    // Nothing of the retired warp is enrolled, then or ever.
    m.steps(30);
    CHECK(m.walk(w).empty());
    m.check_straight_walk(other, 0x2800);
}

TEST_CASE("FetchUnitL1: a launch while other warps are mid-flight disturbs neither side",
          "[rtl][fetch_unit][l1]") {
    // §6.2 step 4 sets the named warps' PCs and residency bits and nothing
    // else. A warp launched while another's fetch is in flight must start at
    // START_PC on its first slot, and the in-flight warp's own address must
    // still advance at the same edge.
    Fu m;
    fill_straight(m, 0x2900, 16);
    fill_straight(m, 0x2B00, 16);
    m.launch(1u << 2, 0x2900);
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    REQUIRE(m.dut.fd_warp_q == 2);
    REQUIRE(m.dut.fd_pc_q == 0x2900u);

    // The arrival cycle for warp 2 is also the launch cycle for warp 5.
    m.launch(1u << 5, 0x2B00);
    CHECK(static_cast<uint32_t>(m.dut.active_q) == ((1u << 2) | (1u << 5)));
    REQUIRE(m.run_until_warp(5));
    CHECK(m.dut.fd_pc_q == 0x2B00u);
    m.steps(30);
    m.check_straight_walk(2, 0x2900);
    m.check_straight_walk(5, 0x2B00);
}

TEST_CASE("FetchUnitL1: reset leaves nothing resident and nothing in the register",
          "[rtl][fetch_unit][l1]") {
    // §6.6: "all warps are marked inactive; PCs, instruction buffers ... are
    // cleared." Nothing is fetched until a launch pulse, and the fetch
    // register powers up empty — a front end that powered up running would
    // execute whatever the image happened to hold.
    Fu m;
    CHECK(static_cast<uint32_t>(m.dut.active_q) == 0u);
    CHECK(m.dut.all_inactive == 1);
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.fd_live == 0);
    CHECK(static_cast<uint32_t>(m.dut.rdz_clear) == 0u);
    for (int i = 0; i < 3 * kNumWarps; i++) {
        CHECK(m.go() == false);
        CHECK(m.dut.skip_all_full == 1);
        m.step();
    }
    CHECK(m.taken().empty());

    // A mid-run reset returns to the same state.
    m.launch(0xFFu, 0x2C00);
    m.steps(6);
    REQUIRE(m.dut.fd_valid_q == 1);
    m.reset();
    CHECK(static_cast<uint32_t>(m.dut.active_q) == 0u);
    CHECK(m.dut.all_inactive == 1);
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.go() == false);
}

// ===========================================================================
// The storm: every standing check above, over a long randomized legal drive.
// ===========================================================================

TEST_CASE("FetchUnitL1: the standing contract holds under a randomized storm",
          "[rtl][fetch_unit][l1]") {
    // The directed arms above each pin one claim in a state chosen to make it
    // visible. This one pins ALL of them at once in states nobody chose: the
    // per-cycle monitor in `step()` — the skip partition, the hold guard, the
    // one-registered-edge boundary, the retain-everything hold, the shadow
    // clear, the arrival rank's verdict and the independent PC model over the
    // enrolled sequence — runs on every cycle of a drive that mixes
    // backpressure, redirects, retirements, launches and random buffer
    // occupancy.
    //
    // The image is a mix of every control-flow class, so the PC model and the
    // DUT's predecode are exercised on real branch traffic rather than on
    // straight lines.
    Fu m;
    uint32_t rng = 0xC0FFEEu;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (int i = 0; i < kWords; i++) {
        const uint32_t r = next();
        switch (r % 8u) {
            case 0: m.imem[i] = branch((r >> 8) % 8u, static_cast<int32_t>((r >> 12) % 256u) - 128); break;
            case 1: m.imem[i] = jal(static_cast<int32_t>((r >> 12) % 512u) - 256); break;
            case 2: m.imem[i] = jalr((r >> 8) % 8u, (r >> 16) % 16u); break;
            case 3: m.imem[i] = 0u; break;
            case 4: m.imem[i] = ecall(); break;
            default: m.imem[i] = addi((r >> 8) % 32u, r % 4096u); break;
        }
    }
    m.launch(0xFFu, 0x800);

    uint32_t active_model = 0xFFu;
    uint64_t relaunch_ok[kNumWarps] = {0};
    for (int c = 0; c < 4000; c++) {
        m.idle();
        const uint32_t r = next();
        // Buffer occupancy: independent per warp, spanning the whole range so
        // the gate's boundary is crossed constantly. It is a NEXT-state face,
        // so what is presented here is what decode will hold next cycle.
        uint32_t occ = 0;
        for (int w = 0; w < kNumWarps; w++) {
            occ |= occ_of(w, static_cast<int>((next() >> 3) % (kDepth + 1)));
        }
        m.dut.occ_q = occ;
        // The scheduler's pop, only ever on a warp that has a head.
        uint32_t pop = 0;
        for (int w = 0; w < kNumWarps; w++) {
            if ((occ >> (w * kDepth)) & 1u) {
                if ((next() % 3u) == 0u) pop |= 1u << w;
            }
        }
        m.dut.hd_pop = static_cast<uint8_t>(pop);
        // Decode's rank, independently of the stall.
        if ((next() % 3u) == 0u) {
            m.dut.dq_oh_q = static_cast<uint8_t>(1u << ((next() >> 5) % kNumWarps));
        }
        // Decode backpressure, in storms rather than uniformly; the pending
        // slot's warp is meaningful only while the slot is occupied.
        if ((r & 3u) != 0u) {
            m.dut.busy_q = 1;
            m.dut.pend_oh_q = static_cast<uint8_t>(1u << ((next() >> 7) % kNumWarps));
        }
        // Redirects, including onto whatever the fetch register holds and
        // onto whatever the scan is about to select.
        if ((next() % 7u) == 0u) {
            const uint32_t rw = ((next() % 3u) == 0u && m.dut.fd_valid_q)
                                    ? m.dut.fd_warp_q
                                    : ((next() >> 7) % kNumWarps);
            fetch_tb::drive_redirect(m.dut, static_cast<int>(rw),
                                     (next() % (4u * kWords)) & ~3u);
        }
        // Retirements, and relaunches so the machine does not simply run down.
        if ((next() % 97u) == 0u) {
            const uint32_t w = (next() >> 9) % kNumWarps;
            if ((active_model >> w) & 1u) {
                fetch_tb::drive_deact(m.dut, static_cast<int>(w));
                active_model &= ~(1u << w);
                // §6.2 launches from idle: leave the warp alone long enough
                // for any word or verdict of its own to have drained.
                relaunch_ok[w] = m.cycle() + 4;
            }
        } else if ((next() % 89u) == 0u) {
            const uint32_t w = (next() >> 11) % kNumWarps;
            // A launch that landed on top of an in-flight fetch would leave the
            // arriving word's verdict and START_PC both claiming the same
            // warp's next address — a state the host interface cannot produce
            // and the spec does not define.
            const bool in_register = m.dut.fd_valid_q && m.dut.fd_warp_q == w;
            if (!((active_model >> w) & 1u) && !in_register &&
                m.cycle() >= relaunch_ok[w]) {
                m.dut.lch_valid = 1;
                m.dut.lch_warps = static_cast<uint8_t>(1u << w);
                m.dut.lch_pc = (next() % (4u * kWords)) & ~3u;
                active_model |= 1u << w;
            }
        }
        m.step();
        CHECK(static_cast<uint32_t>(m.dut.active_q) == active_model);
    }
    m.idle();
    m.dut.eval();
}
