// Smoke TB for frontend_cluster (spec §4.1/§4.2, rtl/core/frontend_cluster.sv):
// the whole front end as one node -- `fetch_unit` + `instr_mem` +
// `decode_cluster` -- driven from a preloaded image and a launch pulse, with
// the two-deep head face §4.3's scheduler consumes as its output.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the front end is in its
// exploration window, so the directed L1 suite, its SVA and the lockstep
// against `FetchStage` + `DecodeStage` + `InstructionBuffer` are owed at
// settle).
//
// Every expectation below is hand-derived from SPEC §4.1 (the preloaded image,
// one fetch per cycle), §4.2 (the round-robin scan, the eligibility gate, the
// static prediction policy, the redirect apply and the per-warp buffers) and
// §6.2 step 4 / §6.5 (launch and retirement), plus the head-face producer
// contract stated in `rtl/core/issue_pkg.sv`. It is never read off the DUT and
// never off the simulator's `FetchStage` / `Decoder`, so it cannot share a
// mistake any of them happens to make.
//
// THREE SHAPE FACTS EVERY CYCLE COUNT BELOW RESTS ON. They are properties of
// this composition rather than of the spec, and each is stated in the header
// of the module that owns it:
//
//   THE TRANSIENT BOUNDARY REGISTER (`frontend_cluster`). `rdr_*` and
//   `deact_*` are registered ONCE inside the cluster, so everything a redirect
//   or a retirement causes -- the buffer flush, the PC write, the doomed word,
//   the scan mask, `rdz_clear`, the residency clear -- lands the cycle AFTER
//   the pulse is driven. In the drive cycle the named warp is an ordinary
//   warp: it may still be picked, from its stale PC, and that word is doomed
//   the next cycle instead of being enrolled.
//
//   THE DECODE RANK (`decode_unit`). A word standing in the fetch register at
//   cycle N is an entry in the buffer at N+2, and the rank is an in-flight
//   stage in §4.2's capacity gate: a warp is blocked once its buffer,
//   decode's rank, decode's pending slot and the fetch register hold IB_DEPTH
//   instructions between them.
//
//   NO NEXT-PC BYPASS (`fetch_unit`). Nothing reaches the image's address from
//   the arriving word, so a fetch issued while the warp's own previous word is
//   still in flight uses the sequential guess `pc + 4`. If that word turns out
//   taken the guess is squashed -- never enrolled, no verdict of its own --
//   and the target is fetched two cycles after the taken word stood in the
//   register.
//
// WHAT THIS TOP ADDS OVER THE fetch_unit TB. Here the image, the decode map
// and the head face are all real, which makes two things checkable that the
// unit top cannot see:
//
//   A. THE WORD AND ITS SIDEBAND ARE ONE REGISTERED EDGE, TOGETHER. Whenever
//      the fetch->decode register is valid, `fd_instr_q` must be the image
//      word at `fd_pc_q` -- the memory's read register and the sideband flops
//      captured the same fetch decision, one cycle earlier. Asserted on EVERY
//      cycle of every arm below, doomed and squashed words included: the
//      register's contents are what they are, and it is the consumers that
//      treat a dead word as absent.
//
//   B. THE DUPLICATED PREDECODE AGREES WITH DECODE'S. `fetch_unit` predicts
//      the next PC in its ARRIVAL RANK, one cycle after the word stood in the
//      register, while `decode_unit` independently stamps `predicted_taken` on
//      the entry built from that same word. Both are checked against this TB's
//      own §4.2 policy: the fetch side through `arr_taken` / `arr_next_pc`,
//      matched against the word the register held LAST cycle, and the decode
//      side by matching every entry that reaches the head face back to the PC
//      it came from. Also asserted on every cycle of every arm.
//
//      The arrival verdict is QUALIFIED by its word having been live (neither
//      redirect-doomed nor squashed) and new (not one the register held over a
//      decode stall). Behind anything else the verdict is inert, and that
//      inertness is checked in its own right.
//
// One thing this top deliberately does NOT cover: §4.2's decode backpressure.
// The fetch stage's eligibility gate reserves a buffer slot for every
// in-flight STAGE -- decode's rank and its pending slot alike -- so the
// pending slot never fills in this composition and `busy_q` never asserts;
// the hold is presentable only at the `fetch_unit` top, where `busy_q` is a
// driven pin, and that is where its arms live.
#include "catch.hpp"

#include "fetch_tb_common.h"

#include "Vfrontend_cluster.h"
#include "issue_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <map>
#include <vector>

namespace {

// §2.1's encodings and §4.2's static prediction policy, hand-derived from the
// spec once for the whole fetch-side TB family. The reserved-funct3 arm of
// `branch()` is what the predecode cross-check below turns into a legality
// check, so it is the same statement of the policy the unit TB is judged
// against and not a second one that could drift from it.
using fetch_tb::addi;
using fetch_tb::branch;
using fetch_tb::jal;
using fetch_tb::predict_next;
using fetch_tb::predict_taken;

// The cluster's defaults: spec §3's warp count, §4.2's buffer depth, §4.1's
// 32 KB image.
constexpr int kNumWarps = 8;
constexpr int kDepth = 3;
constexpr int kWords = 8192;

// ---- head-face readout ------------------------------------------------------
// The entry layout is `issue_pkg::ib_entry_t`'s, whose field offsets the shared
// issue-side header publishes. Only two fields are read here: the PC, which
// identifies which fetched word an entry came from, and `predicted_taken`,
// which is decode's independent answer to the question fetch answers a cycle
// after the word stands, on `arr_taken`.

uint64_t get_bits(const uint32_t* words, int lsb, int width) {
    uint64_t v = 0;
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        if ((words[bit / 32] >> (bit % 32)) & 1u) v |= (uint64_t{1} << i);
    }
    return v;
}

struct HeadSlot {
    bool valid = false;
    uint32_t pc = 0;
    bool predicted_taken = false;
};

// ---- DUT driver -------------------------------------------------------------

class Fe {
public:
    Vfrontend_cluster dut;
    std::vector<uint32_t> imem;

    Fe() : imem(kWords, addi(1, 0)) {}

    // The cluster's own idle vector: the fetch-side control pins are absorbed
    // into the composition, and the load port and the head-face pop are the
    // ones that surface here instead.
    void idle() {
        dut.lch_valid = 0;
        dut.lch_pc = 0;
        dut.lch_warps = 0;
        dut.im_we = 0;
        dut.im_waddr = 0;
        dut.im_wdata = 0;
        dut.hd_pop = 0;
        dut.rdr_valid = 0;
        dut.rdr_warp = 0;
        dut.rdr_target = 0;
        dut.deact_valid_q = 0;
        dut.deact_warp_q = 0;
        // The §8 scoreboard ports the buffers maintain their per-entry pending
        // bits from. Their producer is `issue_cluster`, which is not composed
        // here; held quiescent, so every pending bit tracks zero and the head
        // face's `hd*_pend_q` is a constant. `tb_instr_buffer` is where the
        // maintenance itself is exercised.
        for (int w = 0; w < kNumWarps; w++) dut.pending_q[w] = 0;
        dut.cmt_valid_q = 0;
        dut.cmt_warp_q = 0;
        dut.cmt_dest_q = 0;
        dut.set_prev_valid_q = 0;
        dut.set_prev_warp_q = 0;
        dut.set_prev_reg_q = 0;
    }

    // Loads the image through §4.1's load port and releases reset. The load
    // runs WHILE reset is held: the image BRAM has no reset (its contents are
    // its power-up state), and holding reset keeps the round-robin pointer at
    // zero so every arm below counts cycles from a known scan origin.
    void start() {
        idle();
        dut.rst_n = 0;
        fetch_tb::tick(dut);  // settle residency to zero before any read issues
        // Sequential word writes from address 0 -- the §6.7 DMA engine's shape.
        // Every address is written, filler included, so a stray fetch reads a
        // legal non-control word rather than the power-up zero (INVALID, §2).
        for (int a = 0; a < kWords; a++) {
            dut.im_we = 1;
            dut.im_waddr = a;
            dut.im_wdata = imem[a];
            fetch_tb::tick(dut);
        }
        dut.im_we = 0;
        fetch_tb::tick(dut);
        dut.rst_n = 1;
        dut.eval();
        seen_.clear();
        prev_ = FdRec();
        prev2_ = FdRec();
        rdr_prev_valid_ = false;
        rdr_prev_warp_ = 0;
    }

    void write_word(uint32_t pc, uint32_t instr) {
        imem[(pc >> 2) & (kWords - 1)] = instr;
    }

    uint32_t image_at(uint32_t pc) const { return imem[(pc >> 2) & (kWords - 1)]; }

    HeadSlot head(int slot, int warp) const {
        HeadSlot s;
        uint32_t words[issue_tb::kEntWords];
        for (int i = 0; i < issue_tb::kEntWords; i++) {
            words[i] = slot == 0 ? dut.hd0_entry_q[i] : dut.hd1_entry_q[i];
        }
        const uint32_t v = slot == 0 ? dut.hd0_valid_q : dut.hd1_valid_q;
        s.valid = ((v >> warp) & 1u) != 0u;
        const int b = warp * issue_tb::kEntW;
        s.pc = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBPc, 32));
        s.predicted_taken =
            get_bits(words, b + issue_tb::kBPredTaken, 1) != 0;
        return s;
    }

    // Presents one cycle, checking the two standing cross-checks (A and B in
    // the header) before the edge.
    void step() {
        dut.eval();

        // A. the word and its sideband are the same fetch decision.
        if (dut.fd_valid_q) {
            CHECK(dut.fd_instr_q == image_at(dut.fd_pc_q));
        }

        // B, fetch's half. The arrival rank names the word the register held
        // LAST cycle, and only if that word was live and new.
        if (prev_.live && prev_.fresh) {
            const uint32_t word = image_at(prev_.pc);
            CHECK((dut.arr_taken != 0) == predict_taken(word));
            CHECK(dut.arr_next_pc == predict_next(prev_.pc, word));
            seen_[prev_.pc] = predict_taken(word);
        } else {
            // Nothing live and new behind it: the verdict is inert, and
            // `arr_next_pc` means nothing.
            CHECK(dut.arr_taken == 0);
        }

        // B, decode's half: every entry that reaches the head face carries
        // decode's own answer to the same question, and it is the same answer.
        for (int w = 0; w < kNumWarps; w++) {
            for (int slot = 0; slot < 2; slot++) {
                const HeadSlot s = head(slot, w);
                if (!s.valid) continue;
                INFO("warp " << w << " head slot " << slot << " pc " << s.pc);
                // hd1 valid without hd0 valid is never legal (§4.2).
                if (slot == 1) CHECK(head(0, w).valid);
                CHECK(s.predicted_taken == predict_taken(image_at(s.pc)));
                const auto it = seen_.find(s.pc);
                REQUIRE(it != seen_.end());
                CHECK(it->second == s.predicted_taken);
            }
        }

        track_fetch_register();

        fetch_tb::tick(dut);
        dut.eval();
    }

    void launch(uint32_t warp_mask, uint32_t start_pc) {
        fetch_tb::pulse_launch(dut, [this] { step(); }, warp_mask, start_pc);
    }

private:
    // The fetch register as it stood in one cycle. Liveness and freshness are
    // this TB's own statement of the two dooms and of the decode hold, derived
    // from §4.2 and from the shape facts in the header -- the DUT exports
    // neither, and neither is read off it.
    struct FdRec {
        bool valid = false;
        bool live = false;   // ... and no doom stands over it
        bool fresh = false;  // ... and it was loaded this cycle, not held
        bool taken = false;  // §4.2's prediction for the word at `pc`
        bool held = false;   // the register is frozen at this cycle's edge
        uint32_t pc = 0;
        int warp = 0;
    };

    // "The arrival rank reports this word's verdict next cycle, and it is
    // taken" -- the event that writes the PC file and squashes the guesses
    // already issued behind it.
    static bool taken_arrival(const FdRec& r) {
        return r.live && r.fresh && r.taken;
    }

    void track_fetch_register() {
        FdRec cur;
        cur.valid = dut.fd_valid_q != 0;
        cur.pc = dut.fd_pc_q;
        cur.warp = static_cast<int>(dut.fd_warp_q);
        // A held register presents the same word again; only a fresh one is a
        // fetch that was issued last cycle.
        cur.fresh = !prev_.held;

        // The redirect reaches the front end through the boundary register, so
        // the one-hot standing over the register now is the pulse this TB
        // drove LAST cycle. No arm below reaches this term -- in each of them
        // the capacity gate has already blocked the named warp by the drive
        // cycle, so no doomed word ever stands -- but the doom is part of the
        // boundary register's contract, and the model states it.
        const bool doomed_rdr =
            cur.valid && rdr_prev_valid_ && rdr_prev_warp_ == cur.warp;

        // The squash: with no bypass, both fetches a warp can issue between a
        // taken word standing in the register and its target reaching the PC
        // file used the sequential guess, and both are dead.
        const bool doomed_spec =
            cur.valid && cur.fresh &&
            ((taken_arrival(prev_) && prev_.warp == cur.warp) ||
             (taken_arrival(prev2_) && prev2_.warp == cur.warp));

        cur.live = cur.valid && !doomed_rdr && !doomed_spec;
        cur.taken = cur.valid && predict_taken(image_at(cur.pc));
        // §4.2's decode backpressure freezes the register over a live word.
        cur.held = (dut.busy_q != 0) && cur.live;

        prev2_ = prev_;
        prev_ = cur;
        rdr_prev_valid_ = dut.rdr_valid != 0;
        rdr_prev_warp_ = static_cast<int>(dut.rdr_warp);
    }

    // PC -> the prediction fetch made for the word at that PC.
    std::map<uint32_t, bool> seen_;
    FdRec prev_;
    FdRec prev2_;
    bool rdr_prev_valid_ = false;
    int rdr_prev_warp_ = 0;
};

}  // namespace

TEST_CASE("FrontendCluster: reset leaves the front end idle and every buffer empty",
          "[rtl][frontend_cluster]") {
    // §6.6 leaves every warp inactive, so no launch means no fetch, no decode
    // and no head entry -- whatever the image holds.
    Fe m;
    m.write_word(0x40, addi(1, 1));
    m.start();
    CHECK(m.dut.active_q == 0u);
    CHECK(m.dut.all_inactive == 1);
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.hd0_valid_q == 0u);
    CHECK(m.dut.hd1_valid_q == 0u);
    CHECK(m.dut.ib_full_q == 0u);
    for (int i = 0; i < 5; i++) {
        CHECK(m.dut.skip_all_full == 1);
        CHECK(m.dut.busy_q == 0);
        m.step();
    }
    CHECK(m.dut.hd0_valid_q == 0u);
}

TEST_CASE("FrontendCluster: a launch fills one warp's buffer in program order",
          "[rtl][frontend_cluster]") {
    // The whole path end to end. One resident warp, a straight-line program:
    // the fetch register, decode's rank and the buffer push are one cycle
    // apart each, so a word standing in the register at cycle N is an entry at
    // N+2. The §4.2 eligibility gate stops the run exactly when three
    // instructions of the warp stand anywhere in the front end -- buffered, in
    // the rank, or in the register -- and no more.
    Fe m;
    m.write_word(0x100, addi(1, 0x11));
    m.write_word(0x104, addi(2, 0x22));
    m.write_word(0x108, addi(3, 0x33));
    m.write_word(0x10C, addi(4, 0x44));
    m.start();

    m.launch(1u << 5, 0x100);
    // The address goes out the cycle after the pulse; the register stands the
    // cycle after that.
    CHECK(m.dut.fd_valid_q == 0);
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 5);
    CHECK(m.dut.fd_pc_q == 0x100u);
    CHECK(m.dut.fd_instr_q == addi(1, 0x11));
    CHECK(m.dut.hd0_valid_q == 0u);  // decode has not pushed yet

    m.step();
    // The first word is in decode's rank, one edge short of the buffer; the
    // second stands in the register, fetched from the warp's own next-fetch
    // flop while the first was still arriving.
    CHECK(m.dut.fd_pc_q == 0x104u);
    CHECK(m.dut.hd0_valid_q == 0u);

    m.step();
    // The first word reaches the buffer now, two edges after it stood in the
    // register, and the third is fetched behind it.
    CHECK(m.dut.fd_pc_q == 0x108u);
    CHECK(((m.dut.hd0_valid_q >> 5) & 1u) == 1u);
    CHECK(m.head(0, 5).pc == 0x100u);
    CHECK(!m.head(1, 5).valid);

    // The gate now blocks: one entry buffered, one in the rank and one in the
    // register is the whole depth, so no fourth word is fetched.
    CHECK(m.dut.skip_all_full == 1);
    m.step();
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.head(0, 5).pc == 0x100u);
    CHECK(m.head(1, 5).pc == 0x104u);
    // The third word is still in the rank, so the buffer is one short of full.
    CHECK(m.dut.ib_full_q == 0u);
    CHECK(m.dut.skip_all_full == 1);
    m.step();

    // The rank drains and the buffer is full.
    CHECK(m.dut.ib_full_q == (1u << 5));

    // It stays parked until the scheduler pops.
    for (int i = 0; i < 4; i++) {
        CHECK(m.dut.skip_all_full == 1);
        CHECK(m.dut.ib_full_q == (1u << 5));
        m.step();
    }

    // One pop frees a slot, the pair advances by exactly one, and fetch
    // resumes at the fourth word.
    m.dut.hd_pop = 1u << 5;
    m.step();
    m.dut.hd_pop = 0;
    m.dut.eval();
    CHECK(m.head(0, 5).pc == 0x104u);
    CHECK(m.head(1, 5).pc == 0x108u);
    CHECK(m.dut.ib_full_q == 0u);

    int guard = 0;
    while (!(m.dut.fd_valid_q && m.dut.fd_pc_q == 0x10Cu) && guard++ < 16) m.step();
    REQUIRE(guard < 16);
    CHECK(m.dut.fd_instr_q == addi(4, 0x44));
}

TEST_CASE("FrontendCluster: the scan walks the resident warps in round-robin order",
          "[rtl][frontend_cluster]") {
    // §4.2's fairness, through the real composition: every warp resident, every
    // buffer empty, so the pointer's own warp wins every cycle and each warp's
    // first entry is its own START_PC.
    Fe m;
    for (uint32_t pc = 0x200; pc < 0x220; pc += 4) m.write_word(pc, addi(1, pc >> 2));
    m.start();

    m.launch(0xFFu, 0x200);
    const int expect[8] = {1, 2, 3, 4, 5, 6, 7, 0};
    for (int i = 0; i < 8; i++) {
        INFO("scan position " << i);
        m.step();
        CHECK(m.dut.fd_valid_q == 1);
        CHECK(m.dut.fd_warp_q == expect[i]);
        CHECK(m.dut.fd_pc_q == 0x200u);
    }
    // Every warp received exactly one word, so every warp's head is its own
    // START_PC and nothing is behind it yet. The eighth of them is two edges
    // from the buffer -- the register, then decode's rank -- so the head face
    // is complete two cycles after the last fetch stood in the register.
    m.step();
    m.step();
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        CHECK(m.head(0, w).valid);
        CHECK(m.head(0, w).pc == 0x200u);
    }
    CHECK(m.dut.ib_full_q == 0u);

    // Drain every warp every cycle and let the front end refill: each warp's
    // stream stays in program order.
    for (int i = 0; i < 24; i++) {
        m.dut.hd_pop = 0xFFu;
        m.step();
    }
    m.dut.hd_pop = 0;
    m.dut.eval();
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        if (m.head(0, w).valid && m.head(1, w).valid) {
            CHECK(m.head(1, w).pc == m.head(0, w).pc + 4u);
        }
    }
}

TEST_CASE("FrontendCluster: a redirect flushes the warp and refetches from the target",
          "[rtl][frontend_cluster]") {
    // §4.2 point 3, all four parts at once, on a warp that has an entry
    // buffered AND two more in flight -- and one cycle after the ALU asserts
    // the redirect, because the cluster registers the pulse at its boundary.
    Fe m;
    for (uint32_t pc = 0x300; pc < 0x320; pc += 4) m.write_word(pc, addi(1, pc >> 2));
    m.write_word(0x480, addi(9, 0x99));
    m.write_word(0x484, addi(10, 0xAA));
    m.start();

    m.launch(1u << 2, 0x300);
    m.step();
    m.step();
    m.step();
    REQUIRE(m.dut.fd_valid_q == 1);
    REQUIRE(((m.dut.hd0_valid_q >> 2) & 1u) == 1u);
    REQUIRE(m.dut.fd_pc_q == 0x308u);

    m.dut.rdr_valid = 1;
    m.dut.rdr_warp = 2;
    m.dut.rdr_target = 0x480;
    m.dut.eval();
    // Nothing responds in the drive cycle: the pulse is upstream of the
    // boundary register, so the shadow clear is still low and the warp is an
    // ordinary warp. It goes unfetched here only because its three
    // instructions -- one buffered, one in the rank, one in the register --
    // already account for the whole depth.
    CHECK(m.dut.rdz_clear == 0u);
    CHECK(m.dut.skip_all_full == 1);
    m.step();
    m.dut.rdr_valid = 0;
    m.dut.eval();

    // The registered redirect stands. The shadow clear goes back now, and the
    // flush, the PC write and the drop of the rank's entry all happen at this
    // cycle's edge.
    CHECK(m.dut.rdz_clear == (1u << 2));
    CHECK(m.dut.fd_valid_q == 0);
    m.step();

    // Nothing of warp 2 survives: the buffer is empty (every entry
    // invalidated), the word the rank held is gone, and the shadow clear has
    // fallen again.
    CHECK(((m.dut.hd0_valid_q >> 2) & 1u) == 0u);
    CHECK(((m.dut.hd1_valid_q >> 2) & 1u) == 0u);
    CHECK(m.dut.ib_full_q == 0u);
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.rdz_clear == 0u);

    // Fetching resumes at the resolved target on the next round-robin slot.
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x480u);
    CHECK(m.dut.fd_instr_q == addi(9, 0x99));
    m.step();
    m.step();
    CHECK(m.head(0, 2).pc == 0x480u);
}

TEST_CASE("FrontendCluster: a taken word squashes the sequential guess behind it",
          "[rtl][frontend_cluster]") {
    // §4.2's prediction reached without a bypass, in the composition where the
    // buffer's occupancy is real. A warp re-picked while its own word is still
    // in flight fetches `pc + 4` off its next-fetch flop; when that word turns
    // out to be a JAL or a backward branch the guess is squashed -- never
    // enrolled, and with no arrival verdict of its own -- and the target is
    // fetched two cycles after the taken word stood in the register. The
    // entries that do land carry decode's matching `predicted_taken` (checked
    // on every cycle by `step()`).
    Fe m;
    m.write_word(0x600, addi(1, 1));
    m.write_word(0x604, jal(0x80));         // -> 0x684
    // The word the squashed guess lands on is itself taken control flow, so a
    // guess that was NOT squashed would be visible twice over: as a verdict
    // that writes the PC file, and as an entry at the head face.
    m.write_word(0x608, jal(0x200));        // -> 0x808, never reached
    m.write_word(0x684, addi(2, 2));
    m.write_word(0x688, branch(1, -0x88));  // backward -> 0x600
    m.write_word(0x68C, addi(3, 3));
    m.start();

    m.launch(1u << 0, 0x600);
    m.step();
    REQUIRE(m.dut.fd_pc_q == 0x600u);

    m.step();
    // The sequential fetch behind the first word, with that word's verdict --
    // fall-through -- standing beside it one cycle late.
    CHECK(m.dut.fd_pc_q == 0x604u);
    CHECK(m.dut.arr_taken == 0);
    CHECK(m.dut.arr_next_pc == 0x604u);

    m.step();
    // The JAL's verdict lands now, one cycle too late for the fetch issued
    // behind it: that fetch took the guess and is dead.
    CHECK(m.dut.arr_taken == 1);
    CHECK(m.dut.arr_next_pc == 0x684u);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x608u);
    CHECK(m.dut.fd_instr_q == jal(0x200));
    CHECK(m.head(0, 0).pc == 0x600u);
    CHECK(!m.head(1, 0).valid);

    m.step();
    // The squashed word left nothing behind it: no entry, and no verdict.
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.dut.arr_taken == 0);
    CHECK(m.head(1, 0).pc == 0x604u);
    CHECK(m.head(1, 0).predicted_taken);

    m.step();
    // The JAL's target, two cycles after the JAL stood in the register.
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x684u);
    CHECK(m.dut.fd_instr_q == addi(2, 2));

    // Pop as fast as the front end fills so the branch is reached, then check
    // the backward branch the same way.
    m.dut.hd_pop = 1u << 0;
    int guard = 0;
    while (!(m.dut.fd_valid_q && m.dut.fd_pc_q == 0x688u) && guard++ < 24) m.step();
    REQUIRE(guard < 24);
    m.dut.hd_pop = 0;
    m.dut.eval();

    m.step();
    CHECK(m.dut.arr_taken == 1);
    CHECK(m.dut.arr_next_pc == 0x600u);
    CHECK(m.dut.fd_pc_q == 0x68Cu);
    m.step();
    CHECK(m.dut.fd_valid_q == 0);
    m.step();
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_pc_q == 0x600u);
}

TEST_CASE("FrontendCluster: residency clears on the retirement pulse",
          "[rtl][frontend_cluster]") {
    // §6.5 through the composed node: the pulse crosses the same boundary
    // register as the redirect, so it masks the warp out of the scan and
    // clears its residency one cycle after it is driven; when the last warp
    // goes the §6.5 termination condition stands and the front end idles.
    Fe m;
    for (uint32_t pc = 0x700; pc < 0x720; pc += 4) m.write_word(pc, addi(1, pc >> 2));
    m.start();

    m.launch(0x03u, 0x700);
    CHECK(m.dut.active_q == 0x03u);

    m.dut.deact_valid_q = 1;
    m.dut.deact_warp_q = 1;
    m.step();
    m.dut.deact_valid_q = 0;
    m.dut.eval();
    // The registered pulse stands only now. Residency still reads both warps
    // -- it clears at this cycle's edge -- and the word standing in the
    // register is the retiring warp's own: the pointer stood at 1 in the drive
    // cycle and picked it, and retirement does not doom what it fetched.
    CHECK(m.dut.active_q == 0x03u);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 1);

    m.step();
    // The retirement has landed, and this cycle's word is warp 0's: the scan
    // skipped warp 1 while the registered pulse stood over it.
    CHECK(m.dut.active_q == 0x01u);
    CHECK(m.dut.fd_valid_q == 1);
    CHECK(m.dut.fd_warp_q == 0);

    m.dut.deact_valid_q = 1;
    m.dut.deact_warp_q = 0;
    m.step();
    m.dut.deact_valid_q = 0;
    m.dut.eval();
    CHECK(m.dut.active_q == 0x01u);
    m.step();
    CHECK(m.dut.active_q == 0u);
    CHECK(m.dut.all_inactive == 1);

    // Nothing more is fetched; whatever was already in flight drains into the
    // buffers and stays there.
    for (int i = 0; i < 5; i++) {
        CHECK(m.dut.skip_all_full == 1);
        m.step();
    }
    CHECK(m.dut.fd_valid_q == 0);
    CHECK(m.head(0, 0).valid);
    CHECK(m.head(0, 0).pc == 0x700u);
}
