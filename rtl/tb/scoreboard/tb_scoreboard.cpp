// Smoke TB for scoreboard (spec §8, rtl/core/scoreboard.sv): the per-(warp,
// register) GPRF pending plane and the three per-warp outstanding-counter
// families (tensor §4.6.1, copy §4.6.2, LSU §5.2/§5.2.1).
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the issue pair is in
// its exploration window, so the directed L1 + SVA ladder is owed at settle).
//
// The reference model below is hand-derived from SPEC §8 alone -- its set
// rule, its x0 rule, its clear rule, its three counter families and their
// un-gated commit -- never from reading scoreboard.sv's logic and never from
// the simulator's Scoreboard class. It is an independent restatement, so it
// cannot share a mistake the RTL happens to make.
//
// The four contract points the arms below exist to pin:
//
//   1. N+1 VISIBILITY. Every face is presented during cycle N and is visible
//      on the committed planes from N+1 -- §8's "clears are visible to the
//      scheduler at the next cycle boundary", and its peer for sets. Every
//      check here reads the planes BEFORE the edge that consumes the inputs
//      driven on the same cycle, so an implementation that leaked a set
//      combinationally would fail on the presenting cycle.
//   2. x0 ON BOTH FACES. A set naming register 0 does nothing; a clear naming
//      dest 0 does nothing. The clear side matters because `wb_arbiter`
//      pulses `cmt_valid_q` for an x0 winner too -- the dest test belongs to
//      the scoreboard, and a scoreboard that trusted the pulse alone would
//      release a bit that belongs to nobody. Bit 0 of every warp's word is
//      checked to be zero on every single cycle.
//   3. SAME-CYCLE INCREMENT + DECREMENT COMPOSE. §8 requires an issue and an
//      older op's completion for one warp on one cycle to land in the same
//      next value. The LSU family additionally has TWO decrement edges (the
//      gather release and the coalescer entry-retire) which must compose with
//      each other and with an increment.
//   4. THE COMMIT IS UN-GATED. §8 puts this block outside the §4.7 writeback
//      stall freeze: there is no freeze pin on the module at all, so the arm
//      below drives the traffic a FROZEN cycle produces -- completion pulses
//      arriving with no issue behind them, since issue is what the freeze
//      holds -- and asserts each decrement lands on its own cycle rather
//      than being deferred or dropped.
#include "catch.hpp"

#include "Vscoreboard.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>

using dispatch_tb::kNumRegs;
using dispatch_tb::kNumWarps;
using dispatch_tb::Rng;

namespace {

// DEST_W (dispatch_pkg): the width of one warp's slot in the per-warp
// destination-register bus the set face carries.
constexpr uint32_t kDestW = 5;

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x5CB0A2Du};
}

// ---- what the TB presents on one cycle (mirrors the DUT's port groups) -----

struct Stimulus {
    // GPRF pending set face (the scheduler at issue).
    bool set_en = false;
    uint32_t set_warp = 0;
    uint32_t set_reg = 0;

    // GPRF pending clear face (wb_arbiter's committed pulse).
    bool cmt_valid = false;
    uint32_t cmt_warp = 0;
    uint32_t cmt_dest = 0;

    // Outstanding-tensor: issue increment, orchestrator completion.
    bool tinc = false;
    uint32_t tinc_warp = 0;
    bool tdec = false;
    uint32_t tdec_warp = 0;

    // Outstanding-copy: issue increment, engine completion.
    bool cinc = false;
    uint32_t cinc_warp = 0;
    bool cdec = false;
    uint32_t cdec_warp = 0;

    // Outstanding-LSU: issue increment, gather WRITEBACK release, gather x0
    // drop, coalescer entry-retire. Three decrement edges, because a live-lane
    // load to x0 leaves its entry without ever presenting a writeback and so
    // is invisible on the release edge.
    bool linc = false;
    uint32_t linc_warp = 0;
    bool gdec = false;
    uint32_t gdec_warp = 0;
    bool gxd = false;
    uint32_t gxd_warp = 0;
    bool eret = false;
    uint32_t eret_warp = 0;
};

// ---- independent reference model, restated from spec §8 --------------------

struct Ref {
    uint32_t pending[kNumWarps] = {};
    uint8_t tensor[kNumWarps] = {};
    uint8_t copy[kNumWarps] = {};
    uint8_t lsu[kNumWarps] = {};

    // The whole of §8's state transition, applied at the cycle boundary.
    void apply(const Stimulus& s) {
        // Clear first, then set: a same-cycle set and clear of ONE (warp,
        // register) leaves the bit SET, because the clear belongs to the
        // older writer that just committed and the set to the newer writer
        // just issued. §8 does not name this case because §4.3's WAW gate
        // makes it unreachable -- the scheduler scans committed state, so a
        // warp whose rd is pending is ineligible. The stimulus legality check
        // below never generates it; the ordering here exists so the model is
        // total rather than to assert a behavior.
        if (s.cmt_valid && s.cmt_dest != 0) {
            pending[s.cmt_warp] &= ~(1u << s.cmt_dest);
        }
        if (s.set_en && s.set_reg != 0) {
            pending[s.set_warp] |= (1u << s.set_reg);
        }
        // The three counter families. Increments and decrements for one warp
        // compose because they are terms of one sum, not sequenced writes.
        if (s.tinc) tensor[s.tinc_warp]++;
        if (s.tdec) tensor[s.tdec_warp]--;
        if (s.cinc) copy[s.cinc_warp]++;
        if (s.cdec) copy[s.cdec_warp]--;
        if (s.linc) lsu[s.linc_warp]++;
        if (s.gdec) lsu[s.gdec_warp]--;
        if (s.gxd) lsu[s.gxd_warp]--;
        if (s.eret) lsu[s.eret_warp]--;
    }
};

// The stimulus obligations the producers guarantee, checked on the TB's own
// script rather than on the DUT: no decrement may underflow a counter (every
// decrement stands for an op that a previous cycle's increment counted), and
// a set and a clear never name the same (warp, register) -- §4.3's WAW gate
// makes that unreachable in the machine.
void check_stimulus_legal(const Stimulus& s, const Ref& ref) {
    if (s.set_en && s.cmt_valid && s.set_warp == s.cmt_warp &&
        s.set_reg == s.cmt_dest && s.set_reg != 0) {
        FAIL("stimulus set and clear name the same (warp, register)");
    }
    if (s.tdec) REQUIRE(ref.tensor[s.tdec_warp] > 0);
    if (s.cdec) REQUIRE(ref.copy[s.cdec_warp] > 0);
    // The LSU family has three decrement edges and any subset of them can
    // coincide on one warp, so the legality rule is stated as a count: a warp
    // must have at least as many entries outstanding as the edges naming it.
    for (uint32_t w = 0; w < kNumWarps; w++) {
        const uint32_t edges = (s.gdec && s.gdec_warp == w ? 1u : 0u) +
                               (s.gxd && s.gxd_warp == w ? 1u : 0u) +
                               (s.eret && s.eret_warp == w ? 1u : 0u);
        if (edges != 0) {
            REQUIRE(ref.lsu[w] >= edges);
        }
    }
}

// ---- DUT driver + per-cycle checker ----------------------------------------

class Model {
public:
    Vscoreboard dut;
    Ref ref;

    Model() { reset(); }

    // Holds rst_n low for two ticks (the standing reset-hold convention),
    // then settles with rst_n high before any cycle has been presented.
    void reset() {
        ref = Ref{};
        drive(Stimulus{});
        dut.rst_n = 0;
        tick();
        tick();
        dut.rst_n = 1;
        dut.eval();
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    // Driver shim: the stimulus above names one warp per face, the way the
    // producers do; the DUT takes each face per warp, one-hot or zero. A
    // disarmed face drives an all-zero one-hot, and the register field is
    // written into the armed warp's own slot (the others are don't-care by
    // contract, and left at zero so the drive is reproducible).
    static uint32_t warp_oh(bool en, uint32_t warp) {
        return en ? (1u << warp) : 0u;
    }

    void drive(const Stimulus& s) {
        dut.sb_set_oh = warp_oh(s.set_en, s.set_warp);
        dut.sb_set_reg_w =
            s.set_en ? (static_cast<uint64_t>(s.set_reg) << (kDestW * s.set_warp))
                     : uint64_t{0};

        dut.cmt_valid_q = s.cmt_valid;
        dut.cmt_warp_q = s.cmt_warp;
        dut.cmt_dest_q = s.cmt_dest;

        dut.tinc_oh = warp_oh(s.tinc, s.tinc_warp);
        dut.tcomp_valid = s.tdec;
        dut.tcomp_warp = s.tdec_warp;

        dut.cinc_oh = warp_oh(s.cinc, s.cinc_warp);
        dut.ccomp_valid_q = s.cdec;
        dut.ccomp_warp_q = s.cdec_warp;

        dut.linc_oh = warp_oh(s.linc, s.linc_warp);
        dut.gdec_valid = s.gdec;
        dut.gdec_warp = s.gdec_warp;
        dut.gxd_valid_q = s.gxd;
        dut.gxd_warp_q = s.gxd_warp;
        dut.eret_valid_q = s.eret;
        dut.eret_warp_q = s.eret_warp;
    }

    uint32_t pending(uint32_t warp) const { return dut.pending_q[warp]; }

    uint8_t counter(uint64_t plane, uint32_t warp) const {
        return static_cast<uint8_t>((plane >> (8 * warp)) & 0xFFu);
    }

    // Every committed plane must equal the reference's CURRENT state -- the
    // state the previous edge produced. Inputs driven this cycle are not yet
    // visible anywhere (contract point 1).
    void check_committed() const {
        for (uint32_t w = 0; w < kNumWarps; w++) {
            INFO("warp " << w);
            CHECK(pending(w) == ref.pending[w]);
            CHECK((pending(w) & 1u) == 0u);  // x0 never pending
            CHECK(counter(dut.outstanding_tensor_q, w) == ref.tensor[w]);
            CHECK(counter(dut.outstanding_copy_q, w) == ref.copy[w]);
            CHECK(counter(dut.outstanding_lsu_q, w) == ref.lsu[w]);
        }
    }

    // Presents one cycle: checks the committed planes against the reference,
    // then advances both by the same stimulus.
    void step(const Stimulus& s) {
        check_stimulus_legal(s, ref);
        drive(s);
        dut.eval();
        check_committed();
        tick();
        ref.apply(s);
        dut.eval();
    }

    void idle(int cycles = 1) {
        for (int i = 0; i < cycles; i++) step(Stimulus{});
    }
};

Stimulus set_pending(uint32_t warp, uint32_t reg) {
    Stimulus s;
    s.set_en = true;
    s.set_warp = warp;
    s.set_reg = reg;
    return s;
}

Stimulus clear_pending(uint32_t warp, uint32_t dest) {
    Stimulus s;
    s.cmt_valid = true;
    s.cmt_warp = warp;
    s.cmt_dest = dest;
    return s;
}

}  // namespace

TEST_CASE("Scoreboard: reset clears every pending bit and every counter",
          "[rtl][scoreboard]") {
    Model m;
    m.check_committed();  // the reference is all-zero after construction
    for (uint32_t w = 0; w < kNumWarps; w++) {
        CHECK(m.pending(w) == 0u);
    }
    CHECK(m.dut.outstanding_tensor_q == 0u);
    CHECK(m.dut.outstanding_copy_q == 0u);
    CHECK(m.dut.outstanding_lsu_q == 0u);
}

TEST_CASE("Scoreboard: a set is invisible on its own cycle and visible the next",
          "[rtl][scoreboard]") {
    Model m;
    // The set is presented during this cycle; the plane must still read zero
    // (step() checks the committed planes before the edge).
    m.step(set_pending(3, 7));
    CHECK(m.pending(3) == (1u << 7));  // visible now: exactly +1 cycle
    m.idle(2);
    CHECK(m.pending(3) == (1u << 7));  // and it persists with no clear
}

TEST_CASE("Scoreboard: a set naming x0 marks nothing", "[rtl][scoreboard]") {
    Model m;
    m.step(set_pending(5, 0));
    CHECK(m.pending(5) == 0u);
    // ... and a real set to the same warp still works, so the x0 term gates
    // the write rather than the face.
    m.step(set_pending(5, 31));
    CHECK(m.pending(5) == (1u << 31));
}

TEST_CASE("Scoreboard: a commit clears its own bit, one cycle later",
          "[rtl][scoreboard]") {
    Model m;
    m.step(set_pending(2, 12));
    m.step(set_pending(2, 13));
    CHECK(m.pending(2) == ((1u << 12) | (1u << 13)));

    m.step(clear_pending(2, 12));       // presented; not yet applied
    CHECK(m.pending(2) == (1u << 13));  // exactly the one bit released
    m.idle();
    CHECK(m.pending(2) == (1u << 13));
}

TEST_CASE("Scoreboard: an x0 commit pulse releases nothing",
          "[rtl][scoreboard]") {
    // wb_arbiter grants and pulses cmt_valid_q for an x0-destined winner too
    // (only its GPRF write drive is suppressed), so the dest-nonzero test has
    // to live here. A scoreboard that trusted the pulse alone would clear
    // {warp, 0} -- harmless on its own -- but would also mis-handle the
    // general case, so the arm below pins the whole word unchanged.
    Model m;
    m.step(set_pending(6, 4));
    m.step(set_pending(6, 9));
    const uint32_t before = m.pending(6);
    REQUIRE(before == ((1u << 4) | (1u << 9)));

    m.step(clear_pending(6, 0));
    CHECK(m.pending(6) == before);
    CHECK((m.pending(6) & 1u) == 0u);
}

TEST_CASE("Scoreboard: pending bits are per-warp and per-register",
          "[rtl][scoreboard]") {
    // The plane is indexed by the (warp, register) PAIR: a clear naming one
    // warp must not touch the same register in another, which is what makes
    // the eight warps independent schedulers-worth of state.
    Model m;
    m.step(set_pending(1, 20));
    m.step(set_pending(4, 20));
    CHECK(m.pending(1) == (1u << 20));
    CHECK(m.pending(4) == (1u << 20));

    m.step(clear_pending(1, 20));
    CHECK(m.pending(1) == 0u);
    CHECK(m.pending(4) == (1u << 20));
}

TEST_CASE("Scoreboard: each counter family increments, decrements, and composes",
          "[rtl][scoreboard]") {
    SECTION("outstanding-tensor") {
        Model m;
        Stimulus inc;
        inc.tinc = true;
        inc.tinc_warp = 2;
        m.step(inc);
        m.step(inc);
        CHECK(m.counter(m.dut.outstanding_tensor_q, 2) == 2);

        // A same-cycle issue and completion for ONE warp: both land in the
        // same next value, so the counter is unchanged (§8's staged compose).
        Stimulus both = inc;
        both.tdec = true;
        both.tdec_warp = 2;
        m.step(both);
        CHECK(m.counter(m.dut.outstanding_tensor_q, 2) == 2);

        Stimulus dec;
        dec.tdec = true;
        dec.tdec_warp = 2;
        m.step(dec);
        m.step(dec);
        CHECK(m.counter(m.dut.outstanding_tensor_q, 2) == 0);
        // No other warp moved.
        CHECK(m.dut.outstanding_tensor_q == 0u);
    }

    SECTION("outstanding-copy") {
        Model m;
        Stimulus inc;
        inc.cinc = true;
        inc.cinc_warp = 7;
        m.step(inc);
        m.step(inc);
        m.step(inc);
        CHECK(m.counter(m.dut.outstanding_copy_q, 7) == 3);

        Stimulus both = inc;
        both.cdec = true;
        both.cdec_warp = 7;
        m.step(both);
        CHECK(m.counter(m.dut.outstanding_copy_q, 7) == 3);

        // A completion for a DIFFERENT warp than the issuing one: the two
        // must not be confused into one warp's counter.
        Stimulus mixed;
        mixed.cinc = true;
        mixed.cinc_warp = 1;
        mixed.cdec = true;
        mixed.cdec_warp = 7;
        m.step(mixed);
        CHECK(m.counter(m.dut.outstanding_copy_q, 7) == 2);
        CHECK(m.counter(m.dut.outstanding_copy_q, 1) == 1);
    }

    SECTION("outstanding-LSU, all three decrement edges") {
        Model m;
        Stimulus inc;
        inc.linc = true;
        inc.linc_warp = 4;
        for (int i = 0; i < 6; i++) m.step(inc);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 6);

        // The gather WRITEBACK release alone (a load's packet being taken).
        Stimulus g;
        g.gdec = true;
        g.gdec_warp = 4;
        m.step(g);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 5);

        // The gather x0 DROP alone: a live-lane load to x0 assembles in full
        // and is released without ever presenting, so no release edge will
        // ever come for it. Without this arm its entry is never given back and
        // the warp wedges at gather_entries of them.
        Stimulus x;
        x.gxd = true;
        x.gxd_warp = 4;
        m.step(x);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 4);

        // The coalescer's entry-retire alone (a store, or a fully inactive
        // load -- the completion that carries no destination register).
        Stimulus e;
        e.eret = true;
        e.eret_warp = 4;
        m.step(e);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 3);

        // TWO edges on one cycle for one warp: two entries of the same warp
        // ending together must both land, not one. Two entries of one warp
        // are exactly what the ENTRIES-deep gather set exists to allow.
        Stimulus gx;
        gx.gdec = true;
        gx.gdec_warp = 4;
        gx.gxd = true;
        gx.gxd_warp = 4;
        m.step(gx);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 1);

        // ALL THREE on one cycle for one warp: -3 in a single edge. The
        // counter is a sum of independent arms, so nothing about the coding
        // makes the arms exclusive; a priority-encoded rewrite would lose two
        // of these three and the loss would be silent.
        for (int i = 0; i < 3; i++) m.step(inc);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 4);
        Stimulus gxe = gx;
        gxe.eret = true;
        gxe.eret_warp = 4;
        m.step(gxe);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 1);

        // An issue plus all three completions on one cycle: net -2.
        for (int i = 0; i < 3; i++) m.step(inc);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 4);
        Stimulus all = gxe;
        all.linc = true;
        all.linc_warp = 4;
        m.step(all);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 4) == 2);
    }

    SECTION("outstanding-LSU, the three edges on DIFFERENT warps at once") {
        // The one-hot decode per edge is what makes this work, and getting it
        // wrong is not a corner case: three warps can end an entry on the same
        // cycle by construction, since the three edges are three unrelated
        // structures.
        Model m;
        for (uint32_t w = 0; w < 3; w++) {
            Stimulus inc;
            inc.linc = true;
            inc.linc_warp = w;
            for (int i = 0; i < 2; i++) m.step(inc);
        }
        Stimulus s;
        s.gdec = true;
        s.gdec_warp = 0;
        s.gxd = true;
        s.gxd_warp = 1;
        s.eret = true;
        s.eret_warp = 2;
        m.step(s);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 0) == 1);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 1) == 1);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 2) == 1);
        // Untouched warps do not move.
        for (uint32_t w = 3; w < kNumWarps; w++) {
            CHECK(m.counter(m.dut.outstanding_lsu_q, w) == 0);
        }
    }

    SECTION("outstanding-LSU, an x0 drop composes with an increment") {
        // A drop can land on the very cycle the same warp issues its next
        // global op -- the drop is registered inside the gather file and takes
        // no freeze, while issue is a separate face entirely.
        Model m;
        Stimulus inc;
        inc.linc = true;
        inc.linc_warp = 6;
        for (int i = 0; i < 2; i++) m.step(inc);
        Stimulus both;
        both.linc = true;
        both.linc_warp = 6;
        both.gxd = true;
        both.gxd_warp = 6;
        m.step(both);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 6) == 2);
    }

    SECTION("outstanding-LSU, a run of x0 drops frees the whole budget") {
        // The defect this arm closes, read as the thing the machine cares
        // about: gather_entries loads to x0 in flight, all dropped, and the
        // warp's counter must return to zero. Without the arm it stays at
        // gather_entries forever and §4.3 refuses that warp's every later
        // global op.
        constexpr uint32_t kGatherEntries = 4;
        Model m;
        Stimulus inc;
        inc.linc = true;
        inc.linc_warp = 2;
        for (uint32_t i = 0; i < kGatherEntries; i++) m.step(inc);
        CHECK(m.counter(m.dut.outstanding_lsu_q, 2) == kGatherEntries);
        for (uint32_t i = 0; i < kGatherEntries; i++) {
            Stimulus x;
            x.gxd = true;
            x.gxd_warp = 2;
            m.step(x);
        }
        CHECK(m.counter(m.dut.outstanding_lsu_q, 2) == 0);
    }
}

TEST_CASE("Scoreboard: the three families are independent state",
          "[rtl][scoreboard]") {
    // One cycle touching all three counters and the pending plane for one
    // warp: a shared-decode mistake (one warp one-hot reused across families,
    // or one enable driving two) shows up as cross-talk here.
    Model m;
    Stimulus s;
    s.tinc = true;
    s.tinc_warp = 3;
    s.cinc = true;
    s.cinc_warp = 3;
    s.linc = true;
    s.linc_warp = 3;
    s.set_en = true;
    s.set_warp = 3;
    s.set_reg = 17;
    m.step(s);

    CHECK(m.counter(m.dut.outstanding_tensor_q, 3) == 1);
    CHECK(m.counter(m.dut.outstanding_copy_q, 3) == 1);
    CHECK(m.counter(m.dut.outstanding_lsu_q, 3) == 1);
    CHECK(m.pending(3) == (1u << 17));

    // Now retire exactly one family and leave the other two standing.
    Stimulus d;
    d.cdec = true;
    d.cdec_warp = 3;
    m.step(d);
    CHECK(m.counter(m.dut.outstanding_tensor_q, 3) == 1);
    CHECK(m.counter(m.dut.outstanding_copy_q, 3) == 0);
    CHECK(m.counter(m.dut.outstanding_lsu_q, 3) == 1);
    CHECK(m.pending(3) == (1u << 17));
}

TEST_CASE("Scoreboard: commits and decrements land on cycles the freeze holds",
          "[rtl][scoreboard]") {
    // §8 puts this block OUTSIDE the §4.7 writeback-stall freeze, and the
    // module has no freeze pin to express the alternative. The traffic below
    // is what a run of FROZEN cycles produces: completions and commits keep
    // arriving (their producers -- the arbiter, the orchestrator, the copy
    // engine, the memory path -- all keep working through the freeze), while
    // NO increment and NO set appears, because increments and sets happen at
    // issue and issue is exactly what the freeze holds. Every one of these
    // decrements must land on its own cycle: deferring one, or dropping one
    // as already-consumed, would leave the warp's budget short forever.
    //
    // Only the FROZEN cycles are decrement-only. The arbitration cycle that
    // raises the freeze is itself unfrozen, so an increment can coincide with
    // any of these decrements one cycle ahead of the window; that composition
    // is arm 3's obligation, not this one's.
    Model m;

    // Pre-load the state a frozen window would find in flight.
    Stimulus fill;
    fill.set_en = true;
    fill.set_warp = 0;
    fill.set_reg = 11;
    fill.tinc = true;
    fill.tinc_warp = 0;
    fill.cinc = true;
    fill.cinc_warp = 0;
    fill.linc = true;
    fill.linc_warp = 0;
    m.step(fill);
    fill.set_reg = 12;
    m.step(fill);
    fill.set_reg = 13;
    m.step(fill);
    REQUIRE(m.counter(m.dut.outstanding_lsu_q, 0) == 3);

    // Three consecutive frozen cycles: decrement-only traffic.
    Stimulus s1;
    s1.cmt_valid = true;
    s1.cmt_warp = 0;
    s1.cmt_dest = 11;
    s1.tdec = true;
    s1.tdec_warp = 0;
    s1.gdec = true;
    s1.gdec_warp = 0;
    m.step(s1);
    CHECK(m.counter(m.dut.outstanding_tensor_q, 0) == 2);
    CHECK(m.counter(m.dut.outstanding_lsu_q, 0) == 2);
    CHECK(m.pending(0) == ((1u << 12) | (1u << 13)));

    Stimulus s2;
    s2.cmt_valid = true;
    s2.cmt_warp = 0;
    s2.cmt_dest = 12;
    s2.cdec = true;
    s2.cdec_warp = 0;
    s2.eret = true;
    s2.eret_warp = 0;
    m.step(s2);
    CHECK(m.counter(m.dut.outstanding_copy_q, 0) == 2);
    CHECK(m.counter(m.dut.outstanding_lsu_q, 0) == 1);
    CHECK(m.pending(0) == (1u << 13));

    // The x0 drop is the sharpest member of the family on a frozen cycle: it
    // is raised inside the gather file, which carries no freeze pin, and reads
    // the completion level directly rather than any grant. It is consumed
    // exactly once, here as anywhere.
    Stimulus s3;
    s3.cmt_valid = true;
    s3.cmt_warp = 0;
    s3.cmt_dest = 13;
    s3.tdec = true;
    s3.tdec_warp = 0;
    s3.cdec = true;
    s3.cdec_warp = 0;
    s3.gxd = true;
    s3.gxd_warp = 0;
    m.step(s3);
    CHECK(m.counter(m.dut.outstanding_tensor_q, 0) == 1);
    CHECK(m.counter(m.dut.outstanding_copy_q, 0) == 1);
    CHECK(m.counter(m.dut.outstanding_lsu_q, 0) == 0);
    CHECK(m.pending(0) == 0u);
}

TEST_CASE("Scoreboard: randomized legal traffic matches the independent reference",
          "[rtl][scoreboard]") {
    Rng rng(seed() ^ 0xB00Bu);
    Model m;

    // Legality is read off the reference's COMMITTED state, which is exactly
    // what "an op a previous cycle counted" means: a completion presented on
    // cycle N belongs to an op whose increment landed on an earlier edge, so
    // it is already in the committed count. The script never sets a bit that
    // is already pending either (§4.3's WAW gate).
    auto rand_warp = [&]() { return rng.below(static_cast<uint32_t>(kNumWarps)); };
    auto rand_reg = [&]() {
        return rng.below(static_cast<uint32_t>(kNumRegs));  // includes x0
    };
    auto hit = [&](uint32_t denom) { return rng.below(denom) == 0; };

    for (int cycle = 0; cycle < 4000; cycle++) {
        Stimulus s;

        // At most one issue per cycle (§4.3), so one warp arms at most one of
        // the set / tensor-inc / copy-inc / lsu-inc faces on a given cycle --
        // but different faces may name different warps only through separate
        // cycles. The script keeps to the machine's shape: one issuing warp.
        const uint32_t issue_warp = rand_warp();
        if (hit(2)) {
            const uint32_t reg = rand_reg();
            // Never claim a register the same warp already has pending.
            if (reg == 0 || (m.ref.pending[issue_warp] & (1u << reg)) == 0) {
                s.set_en = true;
                s.set_warp = issue_warp;
                s.set_reg = reg;
            }
        }
        const uint32_t family = rng.below(4);
        if (family == 0 && m.ref.tensor[issue_warp] < 200) {
            s.tinc = true;
            s.tinc_warp = issue_warp;
        } else if (family == 1 && m.ref.copy[issue_warp] < 200) {
            s.cinc = true;
            s.cinc_warp = issue_warp;
        } else if (family == 2 && m.ref.lsu[issue_warp] < 200) {
            s.linc = true;
            s.linc_warp = issue_warp;
        }

        // Completions arrive independently of issue and of one another; each
        // family retires at most one op per cycle (single FIFO head), while
        // the LSU's two edges are separate structures and may coincide -- on
        // one warp only when it has two entries outstanding to end.
        if (hit(3)) {
            const uint32_t w = rand_warp();
            if (m.ref.tensor[w] > 0) {
                s.tdec = true;
                s.tdec_warp = w;
            }
        }
        if (hit(3)) {
            const uint32_t w = rand_warp();
            if (m.ref.copy[w] > 0) {
                s.cdec = true;
                s.cdec_warp = w;
            }
        }
        if (hit(3)) {
            const uint32_t w = rand_warp();
            if (m.ref.lsu[w] > 0) {
                s.gdec = true;
                s.gdec_warp = w;
            }
        }
        if (hit(3)) {
            const uint32_t w = rand_warp();
            const uint32_t already = (s.gdec && s.gdec_warp == w) ? 1u : 0u;
            if (m.ref.lsu[w] > already) {
                s.gxd = true;
                s.gxd_warp = w;
            }
        }
        if (hit(3)) {
            const uint32_t w = rand_warp();
            const uint32_t already = (s.gdec && s.gdec_warp == w ? 1u : 0u) +
                                     (s.gxd && s.gxd_warp == w ? 1u : 0u);
            if (m.ref.lsu[w] > already) {
                s.eret = true;
                s.eret_warp = w;
            }
        }

        // A commit releases some bit that is actually pending (the arbiter
        // only ever commits a writeback the scheduler armed), or an x0 pulse.
        if (hit(2)) {
            const uint32_t w = rand_warp();
            if (hit(8)) {
                s.cmt_valid = true;   // the x0 pulse: valid, dest 0
                s.cmt_warp = w;
                s.cmt_dest = 0;
            } else if (m.ref.pending[w] != 0) {
                uint32_t pick = rng.below(static_cast<uint32_t>(kNumRegs));
                for (uint32_t i = 0; i < kNumRegs; i++) {
                    const uint32_t candidate = (pick + i) % kNumRegs;
                    if ((m.ref.pending[w] & (1u << candidate)) != 0) {
                        pick = candidate;
                        break;
                    }
                }
                // Never clear the bit this cycle's set is claiming.
                if (!(s.set_en && s.set_warp == w && s.set_reg == pick)) {
                    s.cmt_valid = true;
                    s.cmt_warp = w;
                    s.cmt_dest = pick;
                }
            }
        }

        m.step(s);  // checks every committed plane, then advances both models
    }
}
