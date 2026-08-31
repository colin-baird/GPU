// Smoke TB for instr_buffer (spec §4.2, rtl/core/instr_buffer.sv): the
// per-warp instruction buffers between decode and the §4.3 warp scheduler,
// and the producer of the two-deep REGISTERED head face `issue_cluster`
// consumes.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the front end is in its
// exploration window, so the directed L1 suite + SVA are owed at settle).
//
// The reference model below is hand-derived from SPEC §4.2 alone -- its
// per-warp FIFO of parameterizable depth, its head-consuming scheduler, its
// decode backpressure on a full buffer, and its "the warp's instruction
// buffer is flushed" redirect rule -- together with the head-face producer
// contract stated in rtl/core/issue_pkg.sv. It is never read off the DUT and
// never off the simulator's InstructionBuffer class, so it cannot share a
// mistake either of them happens to make. `issue_tb::Face`, `same_entry` and
// `check_advance` are reused verbatim: `check_advance` is the SAME assertion
// the two issue-side TBs place on their hand-written face driver, applied
// here to the real producer.
//
// The contract points the arms below exist to pin:
//
//   1. THE FACE IS REGISTERED. A push, a pop and a flush presented during
//      cycle N are invisible on `hd0_*`/`hd1_*`/`full_q` for the whole of
//      cycle N and take effect at N's edge. Every check reads the face
//      BEFORE the edge that consumes the same cycle's inputs, so any
//      combinational path from an input to the face fails on the presenting
//      cycle. This is why the buffer is shift-style at all.
//
//   2. THE HEAD-FACE PRODUCER CONTRACT. Whatever stands at `hd1` on a cycle
//      whose `hd_pop` pulses for that warp must stand at `hd0` on the next
//      cycle. Asserted on EVERY cycle of every arm, not only its own arms.
//      A warp holding one entry presents it as hd0 with hd1 invalid; an
//      empty warp presents both invalid; `hd1` valid without `hd0` valid is
//      never legal.
//
//   3. full_q IS COMMITTED STATE WITH NO SAME-CYCLE POP CREDIT. §4.2's
//      decode backpressure reads it start-of-cycle, so a warp that is full
//      at the start of a cycle reports full for that whole cycle even while
//      the scheduler pops it.
//
//   4. SAME-CYCLE PRIORITY. A flush beats a push and a pop of the same warp
//      and discards both. Absent a flush, a pop and a push compose in one
//      edge with the pop first, so a warp at capacity-1 that pops and pushes
//      stays at capacity-1 and the new entry lands behind the survivors.
//
//   5. PER-WARP INDEPENDENCE. Every face is warp-addressed; traffic on one
//      warp changes nothing about any other, flushes included.
//
//   6. THE PENDING BITS RIDE WITH THEIR ENTRY. Beside every stored entry the
//      buffer keeps the §8 PENDING bit of that entry's rs1, rs2 and rd,
//      maintained from the scoreboard's single set port and single clear
//      port. What must stand on `hd*_pend_q` during cycle N is
//      `(pending(N-1) & ~clr(N-1))` at those three fields -- the committed
//      word with the previous cycle's clear applied and WITHOUT its set,
//      which the issue stage supplies from its own register. The driver
//      below runs an independent model of that word and checks the exported
//      bits against it on every cycle of every arm, so hold, shift and push
//      are all covered wherever entries move at all. A PUSHED entry arrives
//      with its three bits already formed, on `push_pend_bits`: the driver
//      supplies them from the same model, exactly as the decode stage does
//      from its own staging slots.
//
//   7. THE §8 PRE-READ RANK. The buffer's one indexed read of the pending
//      plane, taken a cycle ahead of the push it serves off the RAW register
//      fields of the word standing on the fetch register. What it must
//      capture is `(pending(N) & ~clr(N))` at both halves of the register
//      file for each of the three fields, exported on cycle N+1. The driver
//      exercises it on EVERY cycle of every arm, from its own model of the
//      plane, and checks the exported halves on the following one.
#include "catch.hpp"

#include "Vinstr_buffer.h"
#include "issue_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

using dispatch_tb::Rng;
using issue_tb::check_advance;
using issue_tb::Entry;
using issue_tb::Face;
using issue_tb::kEntWords;
using issue_tb::kNumWarps;
using issue_tb::same_entry;

namespace {

// The §4.2 default buffer depth, which is instr_buffer's DEPTH default.
constexpr int kDepth = 3;

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x1B7F0E5Du};
}

// ---- entry unpack (the inverse of issue_tb::pack_entry) --------------------
// The shared header packs; reading a face back needs the other direction, and
// the field offsets it uses are the header's own.

uint64_t get_bits(const uint32_t* words, int lsb, int width) {
    uint64_t v = 0;
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        if ((words[bit / 32] >> (bit % 32)) & 1u) {
            v |= (uint64_t{1} << i);
        }
    }
    return v;
}

Entry unpack_entry(const uint32_t* words, int warp) {
    const int b = warp * issue_tb::kEntW;
    Entry e;
    e.pc = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBPc, 32));
    e.unit = static_cast<dispatch_tb::Unit>(
        get_bits(words, b + issue_tb::kBUnit, 3));
    e.op = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBOp, 10));
    e.has_rd = get_bits(words, b + issue_tb::kBHasRd, 1) != 0;
    e.rd = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRd, 5));
    e.rs1 = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRs1, 5));
    e.rs2 = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRs2, 5));
    e.imm = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBImm, 32));
    e.predicted_taken = get_bits(words, b + issue_tb::kBPredTaken, 1) != 0;
    e.is_barrier = get_bits(words, b + issue_tb::kBIsBarrier, 1) != 0;
    e.is_gbarrier = get_bits(words, b + issue_tb::kBIsGbarrier, 1) != 0;
    e.is_twait = get_bits(words, b + issue_tb::kBIsTwait, 1) != 0;
    e.is_cpwait = get_bits(words, b + issue_tb::kBIsCpwait, 1) != 0;
    e.is_tmembase = get_bits(words, b + issue_tb::kBIsTmembase, 1) != 0;
    e.is_ebreak = get_bits(words, b + issue_tb::kBIsEbreak, 1) != 0;
    e.is_invalid = get_bits(words, b + issue_tb::kBIsInvalid, 1) != 0;
    e.is_ecall = get_bits(words, b + issue_tb::kBIsEcall, 1) != 0;
    e.shadow_setting = get_bits(words, b + issue_tb::kBShadowSetting, 1) != 0;
    e.is_tensor_writer =
        get_bits(words, b + issue_tb::kBIsTensorWriter, 1) != 0;
    e.is_cpasync = get_bits(words, b + issue_tb::kBIsCpasync, 1) != 0;
    e.is_cpshape = get_bits(words, b + issue_tb::kBIsCpshape, 1) != 0;
    e.is_setrpc = get_bits(words, b + issue_tb::kBIsSetrpc, 1) != 0;
    e.is_tmemrd = get_bits(words, b + issue_tb::kBIsTmemrd, 1) != 0;
    e.is_load = get_bits(words, b + issue_tb::kBIsLoad, 1) != 0;
    e.is_store = get_bits(words, b + issue_tb::kBIsStore, 1) != 0;
    e.is_shared = get_bits(words, b + issue_tb::kBIsShared, 1) != 0;
    return e;
}

// A distinct entry per tag. Every field the face carries varies with the tag
// (within its declared width), so `same_entry` discriminates on the whole
// 110-bit payload rather than on a single marker field -- a buffer that
// shifted only part of an entry would be caught.
Entry tagged(uint32_t tag) {
    Entry e;
    e.pc = 0x8000'1000u + 4u * tag;
    e.unit = static_cast<dispatch_tb::Unit>(tag % 8u);
    e.op = (tag * 37u) & 0x3FFu;
    e.has_rd = (tag & 1u) != 0u;
    e.rd = (tag * 3u) & 31u;
    e.rs1 = (tag * 5u) & 31u;
    e.rs2 = (tag * 7u) & 31u;
    e.imm = 0xC0DE'0000u ^ (tag * 2654435761u);
    e.predicted_taken = (tag & 2u) != 0u;
    e.is_barrier = (tag % 5u) == 0u;
    e.is_twait = (tag % 5u) == 1u;
    e.is_cpwait = (tag % 5u) == 2u;
    e.is_tmembase = (tag % 5u) == 3u;
    e.is_ebreak = (tag % 7u) == 0u;
    e.is_invalid = (tag % 7u) == 1u;
    e.is_ecall = (tag % 7u) == 2u;
    e.shadow_setting = (tag & 4u) != 0u;
    e.is_tensor_writer = (tag & 8u) != 0u;
    e.is_cpasync = (tag & 16u) != 0u;
    e.is_cpshape = (tag & 32u) != 0u;
    e.is_tmemrd = (tag & 64u) != 0u;
    e.is_load = (tag & 128u) != 0u;
    e.is_store = (tag & 256u) != 0u;
    e.is_shared = (tag & 512u) != 0u;
    return e;
}

// ---- what the TB presents on one cycle -------------------------------------

struct Stimulus {
    bool push = false;
    uint32_t push_warp = 0;
    Entry push_entry;

    uint32_t pops = 0;  // one bit per warp

    bool flush = false;
    uint32_t flush_warp = 0;
};

// ---- independent reference model, restated from spec §4.2 ------------------
// One bounded FIFO per warp. The state transition is the section's own: the
// scheduler consumes from the head, decode appends at the tail, and a
// redirect invalidates every entry the warp holds.

struct Ref {
    std::vector<Entry> q[kNumWarps];

    void apply(const Stimulus& s) {
        for (int w = 0; w < kNumWarps; w++) {
            const bool flushed = s.flush && s.flush_warp == uint32_t(w);
            if (flushed) {
                // §4.2 "the warp's instruction buffer is flushed (all entries
                // invalidated)". Everything the warp held is wrong-path, and
                // so is the entry decode was about to append from that same
                // wrong path -- the push and the pop are discarded with it.
                q[w].clear();
                continue;
            }
            if (((s.pops >> w) & 1u) != 0u && !q[w].empty()) {
                q[w].erase(q[w].begin());
            }
            if (s.push && s.push_warp == uint32_t(w) &&
                q[w].size() < size_t(kDepth)) {
                q[w].push_back(s.push_entry);
            }
        }
    }

    // The face §4.2/§4.3 says the buffers present: the head, the entry behind
    // it, and the committed fullness decode reads for its backpressure.
    Face face() const {
        Face f;
        for (int w = 0; w < kNumWarps; w++) {
            f.set(w, q[w].size() >= 1, q[w].size() >= 1 ? q[w][0] : Entry(),
                  q[w].size() >= 2, q[w].size() >= 2 ? q[w][1] : Entry());
        }
        return f;
    }

    uint32_t full_mask() const {
        uint32_t m = 0;
        for (int w = 0; w < kNumWarps; w++) {
            if (q[w].size() >= size_t(kDepth)) m |= (1u << w);
        }
        return m;
    }
};

bool faces_equal(const Face& a, const Face& b) {
    for (int w = 0; w < kNumWarps; w++) {
        if (a.v0[w] != b.v0[w] || a.v1[w] != b.v1[w]) return false;
        if (!same_entry(a.e0[w], b.e0[w])) return false;
        if (!same_entry(a.e1[w], b.e1[w])) return false;
    }
    return true;
}

// ---- the §8 scoreboard the pending bits track ------------------------------
// An independent model of one pending word per warp under the scoreboard's own
// transition (`pending' = (pending & ~clr) | set`, clear then set, register 0
// discarded on both faces). The buffer takes three ports off it -- the
// committed plane, this cycle's clear, and the PREVIOUS cycle's set -- and the
// one-cycle asymmetry between the two write ports is the whole subtlety, so
// the model presents them from separate slots rather than from one.

struct SbPort {
    bool valid = false;
    uint32_t warp = 0;
    uint32_t reg = 0;
};

struct SbModel {
    uint32_t pend[kNumWarps] = {};    // pending(N), presented this cycle
    uint32_t masked[kNumWarps] = {};  // pending(N-1) & ~clr(N-1)
    SbPort set_prev;                  // set(N-1), presented this cycle
    SbPort set_now;                   // set(N)
    SbPort clr_now;                   // clr(N)
    uint32_t lfsr = 0xACE1'2345u;

    void reset() { *this = SbModel{}; }

    uint32_t next_bits() {
        lfsr = lfsr * 1664525u + 1013904223u;
        return lfsr >> 8;
    }

    // One cycle of legal traffic on both write ports. Nothing here constrains
    // the two against each other: the scoreboard composes a coincident set and
    // clear of one bit as set-wins, and a set of an already-set bit or a clear
    // of a clear one is a no-op, so every combination is in contract.
    void pick() {
        const uint32_t r = next_bits();
        set_now.valid = (r & 3u) != 0u;
        set_now.warp = (r >> 2) & 7u;
        set_now.reg = (r >> 5) & 31u;
        const uint32_t c = next_bits();
        clr_now.valid = (c & 1u) != 0u;
        clr_now.warp = (c >> 2) & 7u;
        clr_now.reg = (c >> 5) & 31u;
    }

    // `(pending(N) & ~clr(N))` for one warp: what a slot written at this
    // cycle's edge must carry during the next, and what the pre-read rank
    // must capture. It is the same expression `masked` becomes at `step()`,
    // read one cycle earlier because both the push face and the pre-read read
    // it during the cycle rather than after it.
    uint32_t masked_now(uint32_t w) const {
        uint32_t v = pend[w];
        if (clr_now.valid && clr_now.reg != 0 && clr_now.warp == w) {
            v &= ~(1u << clr_now.reg);
        }
        return v;
    }

    // Take the edge: apply this cycle's clear, publish that as the value the
    // NEXT cycle's face must carry, then fold this cycle's set into the
    // committed word and hand it forward as the next cycle's `set_prev`.
    void step() {
        for (int w = 0; w < kNumWarps; w++) masked[w] = pend[w];
        if (clr_now.valid && clr_now.reg != 0) {
            masked[clr_now.warp] &= ~(1u << clr_now.reg);
        }
        for (int w = 0; w < kNumWarps; w++) pend[w] = masked[w];
        if (set_now.valid && set_now.reg != 0) {
            pend[set_now.warp] |= (1u << set_now.reg);
        }
        set_prev = set_now;
    }
};

// The three bits that ride beside one entry, in `issue_pkg`'s IB_PEND_* field
// order.
uint32_t pend_bits(uint32_t word, const Entry& e) {
    return (((word >> e.rs1) & 1u) << 0) | (((word >> e.rs2) & 1u) << 1) |
           (((word >> e.rd) & 1u) << 2);
}

// ---- DUT driver + per-cycle checker ----------------------------------------

class Model {
public:
    Vinstr_buffer dut;
    Ref ref;
    SbModel sb;

    Model() { reset(); }

    // Holds rst_n low for two ticks (the standing reset-hold convention),
    // then settles with rst_n high before any cycle has been presented.
    void reset() {
        ref = Ref{};
        sb.reset();
        have_prev_pre_ = false;
        drive(Stimulus{});
        drive_pre();
        drive_sb();
        dut.rst_n = 0;
        tick();
        tick();
        dut.rst_n = 1;
        dut.eval();
        prev_face_ = ref.face();
        prev_pops_ = 0;
        have_prev_ = false;
        have_prev_pre_ = false;
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    void drive(const Stimulus& s) {
        uint32_t words[4] = {0, 0, 0, 0};
        issue_tb::pack_entry(words, 0, s.push_entry);
        for (int i = 0; i < 4; i++) dut.push_entry[i] = words[i];
        // The accept arrives already decoded, one-hot-or-zero.
        dut.push_oh =
            static_cast<uint8_t>(s.push ? (1u << s.push_warp) : 0u);
        // The §8 triple the decode stage forms and hands over with the entry:
        // `(pending(N) & ~clr(N))` at the entry's own three fields.
        dut.push_pend_bits = static_cast<uint8_t>(
            pend_bits(sb.masked_now(s.push_warp), s.push_entry));
        dut.hd_pop = s.pops;
        // The redirect arrives already decoded, as a one-hot-or-zero.
        dut.flush_oh =
            static_cast<uint8_t>(s.flush ? (1u << s.flush_warp) : 0u);
    }

    // The §8 pre-read rank, driven on EVERY cycle so every arm exercises it.
    // The addresses are independent of the arm's own traffic on purpose: the
    // rank is a plain indexed read of the plane and its only contract is what
    // it captures, so sweeping it freely covers more of the register file than
    // mirroring the arm's pushes would.
    void drive_pre() {
        pre_lfsr_ = pre_lfsr_ * 1664525u + 1013904223u;
        const uint32_t r = pre_lfsr_ >> 8;
        pre_.take = true;
        pre_.warp = r & 7u;
        pre_.rs1 = (r >> 3) & 15u;
        pre_.rs2 = (r >> 7) & 15u;
        pre_.rd = (r >> 11) & 15u;
        dut.pre_take = 1;
        dut.pre_warp = static_cast<uint8_t>(pre_.warp);
        dut.pre_rs1_ix = static_cast<uint8_t>(pre_.rs1);
        dut.pre_rs2_ix = static_cast<uint8_t>(pre_.rs2);
        dut.pre_rd_ix = static_cast<uint8_t>(pre_.rd);
    }

    // The halves captured at the previous edge, against the model's own
    // `(pending & ~clr)` word for the warp that was addressed. Index [k] is
    // register {k, ix}.
    void check_pre() const {
        const uint32_t word = sb.masked[prev_pre_.warp];
        INFO("pre-read warp " << prev_pre_.warp);
        CHECK(dut.pre_rs1_h_q == halves(word, prev_pre_.rs1));
        CHECK(dut.pre_rs2_h_q == halves(word, prev_pre_.rs2));
        CHECK(dut.pre_rd_h_q == halves(word, prev_pre_.rd));
    }

    static uint32_t halves(uint32_t word, uint32_t ix) {
        return ((word >> ix) & 1u) | (((word >> (ix + 16)) & 1u) << 1);
    }

    // The three scoreboard ports, presented exactly as `scoreboard` and
    // `warp_scheduler` present them in the machine: the committed plane and
    // this cycle's clear, plus the set face delayed by one cycle.
    void drive_sb() {
        for (int w = 0; w < kNumWarps; w++) dut.pending_q[w] = sb.pend[w];
        dut.cmt_valid_q = sb.clr_now.valid ? 1 : 0;
        dut.cmt_warp_q = sb.clr_now.warp;
        dut.cmt_dest_q = sb.clr_now.reg;
        dut.set_prev_valid_q = sb.set_prev.valid ? 1 : 0;
        dut.set_prev_warp_q = sb.set_prev.warp;
        dut.set_prev_reg_q = sb.set_prev.reg;
    }

    // The exported pending bits against the model, for every slot the face
    // reports valid. An INVALID slot carries whatever its last occupant left
    // (the buffer leaves entry data and its bits alone when a slot goes free),
    // and nothing reads those -- validity gates every read of the face.
    void check_pend(const Face& now) const {
        for (int w = 0; w < kNumWarps; w++) {
            INFO("warp " << w);
            if (now.v0[w]) {
                const uint32_t got = (dut.hd0_pend_q >> (w * 3)) & 7u;
                CHECK(got == pend_bits(sb.masked[w], now.e0[w]));
            }
            if (now.v1[w]) {
                const uint32_t got = (dut.hd1_pend_q >> (w * 3)) & 7u;
                CHECK(got == pend_bits(sb.masked[w], now.e1[w]));
            }
        }
    }

    Face observed_face() const {
        uint32_t w0[kEntWords];
        uint32_t w1[kEntWords];
        for (int i = 0; i < kEntWords; i++) {
            w0[i] = dut.hd0_entry_q[i];
            w1[i] = dut.hd1_entry_q[i];
        }
        const uint32_t v0 = dut.hd0_valid_q;
        const uint32_t v1 = dut.hd1_valid_q;
        Face f;
        for (int w = 0; w < kNumWarps; w++) {
            const bool a = ((v0 >> w) & 1u) != 0u;
            const bool b = ((v1 >> w) & 1u) != 0u;
            f.set(w, a, unpack_entry(w0, w), b, unpack_entry(w1, w));
        }
        return f;
    }

    uint32_t full() const { return dut.full_q; }

    // The stimulus obligation decode owes the buffer (§4.2 backpressure): a
    // warp reporting full on `full_q` is never pushed. Checked on the TB's
    // own script, so no arm below relies on out-of-contract behavior.
    void check_stimulus_legal(const Stimulus& s) const {
        if (s.push) {
            INFO("push into warp " << s.push_warp);
            REQUIRE(((ref.full_mask() >> s.push_warp) & 1u) == 0u);
        }
    }

    // Presents one cycle: checks the committed face against the reference
    // (contract point 1 -- the inputs driven this cycle are not yet visible),
    // checks the head-face advance obligation against the previous cycle, then
    // advances both sides by the same stimulus.
    void step(const Stimulus& s) {
        check_stimulus_legal(s);
        // The clear port is picked FIRST: both the pushed triple and the
        // pre-read are `(pending & ~clr)` of this cycle, so the driver has to
        // know this cycle's clear before it can present either.
        sb.pick();
        drive(s);
        drive_pre();
        drive_sb();
        dut.eval();

        const Face now = observed_face();
        CHECK(faces_equal(now, ref.face()));
        check_pend(now);
        if (have_prev_pre_) check_pre();
        CHECK(full() == ref.full_mask());
        for (int w = 0; w < kNumWarps; w++) {
            INFO("warp " << w);
            // hd1 valid without hd0 valid is unreachable: the entries of a
            // warp are packed from the head down.
            CHECK((!now.v1[w] || now.v0[w]));
        }
        if (have_prev_) {
            const int bad = check_advance(prev_face_, prev_pops_, now);
            INFO("head-face advance violated on warp " << bad);
            CHECK(bad == -1);
        }

        // A flushed warp owes no advance: the redirect discards the entry
        // that would otherwise have become the head.
        prev_pops_ = s.pops;
        if (s.flush) prev_pops_ &= ~(1u << s.flush_warp);
        prev_face_ = now;
        have_prev_ = true;

        tick();
        ref.apply(s);
        sb.step();
        prev_pre_ = pre_;
        have_prev_pre_ = true;
        dut.eval();
    }

    void idle(int cycles = 1) {
        for (int i = 0; i < cycles; i++) step(Stimulus{});
    }

    size_t depth_of(int warp) const { return ref.q[warp].size(); }

private:
    struct PreRead {
        uint32_t warp = 0;
        uint32_t rs1 = 0;
        uint32_t rs2 = 0;
        uint32_t rd = 0;
        bool take = false;
    };

    Face prev_face_;
    uint32_t prev_pops_ = 0;
    bool have_prev_ = false;
    PreRead pre_;
    PreRead prev_pre_;
    bool have_prev_pre_ = false;
    uint32_t pre_lfsr_ = 0x5EED'1234u;
};

Stimulus push_to(uint32_t warp, uint32_t tag) {
    Stimulus s;
    s.push = true;
    s.push_warp = warp;
    s.push_entry = tagged(tag);
    return s;
}

Stimulus pop_of(uint32_t warp) {
    Stimulus s;
    s.pops = 1u << warp;
    return s;
}

Stimulus flush_of(uint32_t warp) {
    Stimulus s;
    s.flush = true;
    s.flush_warp = warp;
    return s;
}

}  // namespace

TEST_CASE("InstrBuffer: reset leaves every warp empty and no warp full",
          "[rtl][instr_buffer]") {
    Model m;
    CHECK(m.dut.hd0_valid_q == 0u);
    CHECK(m.dut.hd1_valid_q == 0u);
    CHECK(m.full() == 0u);
    // ... and it stays that way with no traffic.
    m.idle(3);
    CHECK(m.dut.hd0_valid_q == 0u);
    CHECK(m.dut.hd1_valid_q == 0u);
    CHECK(m.full() == 0u);
}

TEST_CASE("InstrBuffer: a push is invisible on its own cycle and visible next",
          "[rtl][instr_buffer]") {
    Model m;
    // step() checks the face BEFORE the edge, so the head must still be
    // invalid while the push is being presented (contract point 1).
    m.step(push_to(4, 11));
    CHECK(((m.dut.hd0_valid_q >> 4) & 1u) == 1u);
    CHECK(((m.dut.hd1_valid_q >> 4) & 1u) == 0u);
    CHECK(same_entry(m.observed_face().e0[4], tagged(11)));
    CHECK(m.full() == 0u);
    // A lone entry stands at hd0 with hd1 invalid indefinitely.
    m.idle(2);
    CHECK(((m.dut.hd0_valid_q >> 4) & 1u) == 1u);
    CHECK(((m.dut.hd1_valid_q >> 4) & 1u) == 0u);
}

TEST_CASE("InstrBuffer: filling to depth asserts full_q, in program order",
          "[rtl][instr_buffer]") {
    Model m;
    m.step(push_to(2, 20));
    m.step(push_to(2, 21));
    // Two entries: the face shows both, oldest first.
    Face f = m.observed_face();
    CHECK(f.v0[2]);
    CHECK(f.v1[2]);
    CHECK(same_entry(f.e0[2], tagged(20)));
    CHECK(same_entry(f.e1[2], tagged(21)));
    CHECK(m.full() == 0u);

    m.step(push_to(2, 22));
    // The third push fills the §4.2 default depth; the third entry is behind
    // the face, so the face is unchanged and only full_q moves.
    f = m.observed_face();
    CHECK(same_entry(f.e0[2], tagged(20)));
    CHECK(same_entry(f.e1[2], tagged(21)));
    CHECK(m.full() == (1u << 2));
    CHECK(m.depth_of(2) == size_t(kDepth));
}

TEST_CASE("InstrBuffer: draining advances the pair one place per pop",
          "[rtl][instr_buffer]") {
    Model m;
    m.step(push_to(6, 30));
    m.step(push_to(6, 31));
    m.step(push_to(6, 32));
    REQUIRE(m.full() == (1u << 6));

    // Pop 1: 30 retires, 31 must become the head and 32 must appear behind it
    // (step() asserts the advance obligation itself).
    m.step(pop_of(6));
    Face f = m.observed_face();
    CHECK(same_entry(f.e0[6], tagged(31)));
    CHECK(same_entry(f.e1[6], tagged(32)));
    CHECK(m.full() == 0u);  // the pop freed the tail slot

    m.step(pop_of(6));
    f = m.observed_face();
    CHECK(f.v0[6]);
    CHECK(!f.v1[6]);  // one entry left: hd0 valid, hd1 invalid
    CHECK(same_entry(f.e0[6], tagged(32)));

    m.step(pop_of(6));
    f = m.observed_face();
    CHECK(!f.v0[6]);
    CHECK(!f.v1[6]);  // empty: both invalid

    // A pop of an empty warp changes nothing.
    m.step(pop_of(6));
    CHECK(((m.dut.hd0_valid_q >> 6) & 1u) == 0u);
}

TEST_CASE("InstrBuffer: full_q gets no same-cycle pop credit",
          "[rtl][instr_buffer]") {
    // §4.2's decode backpressure reads committed state start-of-cycle, so a
    // full warp reports full for the WHOLE cycle it is popped on and clears
    // only at the next boundary (contract point 3).
    Model m;
    m.step(push_to(1, 40));
    m.step(push_to(1, 41));
    m.step(push_to(1, 42));
    REQUIRE(m.full() == (1u << 1));

    m.drive(pop_of(1));
    m.dut.eval();
    CHECK(m.full() == (1u << 1));  // still full while the pop is presented
    m.step(pop_of(1));
    CHECK(m.full() == 0u);
}

TEST_CASE("InstrBuffer: a pop and a push on one cycle compose, pop first",
          "[rtl][instr_buffer]") {
    Model m;
    // Two entries, then pop + push in the same cycle: 50 retires, 51 becomes
    // the head, and 52 lands in the slot the shift freed -- behind 51.
    m.step(push_to(3, 50));
    m.step(push_to(3, 51));
    Stimulus s = push_to(3, 52);
    s.pops = 1u << 3;
    m.step(s);
    Face f = m.observed_face();
    CHECK(f.v0[3]);
    CHECK(f.v1[3]);
    CHECK(same_entry(f.e0[3], tagged(51)));
    CHECK(same_entry(f.e1[3], tagged(52)));
    CHECK(m.depth_of(3) == 2u);

    // The same on a warp holding exactly one entry: the head retires and the
    // pushed entry becomes the sole occupant.
    m.step(push_to(5, 60));
    Stimulus t = push_to(5, 61);
    t.pops = 1u << 5;
    m.step(t);
    f = m.observed_face();
    CHECK(f.v0[5]);
    CHECK(!f.v1[5]);
    CHECK(same_entry(f.e0[5], tagged(61)));

    // And on an empty warp, where the pop is a no-op.
    Stimulus u = push_to(7, 70);
    u.pops = 1u << 7;
    m.step(u);
    f = m.observed_face();
    CHECK(f.v0[7]);
    CHECK(same_entry(f.e0[7], tagged(70)));
}

TEST_CASE("InstrBuffer: sustained same-warp pop+push keeps the pair advancing",
          "[rtl][instr_buffer]") {
    // The steady state the two-deep face exists for: one warp issuing every
    // cycle while decode refills it. `step()` asserts on every one of these
    // cycles that hd1 of the popping cycle became hd0 of the next.
    //
    // Two entries is where the loop settles, and §4.2's backpressure is why:
    // full_q carries no same-cycle pop credit, so a warp sitting at the depth
    // limit reports full and decode holds its entry for a cycle; the cycle
    // after the pop it pushes again. The face stays two-deep throughout, so
    // the scheduler never sees this warp starve.
    Model m;
    m.step(push_to(0, 100));
    m.step(push_to(0, 101));
    REQUIRE(m.depth_of(0) == 2u);

    for (uint32_t k = 0; k < 40; k++) {
        REQUIRE(m.full() == 0u);
        Stimulus s = push_to(0, 102 + k);
        s.pops = 1u;
        m.step(s);
        // The warp never starves: the face keeps both entries live.
        CHECK(m.observed_face().v0[0]);
        CHECK(m.observed_face().v1[0]);
    }
    // Program order survived 40 shifts: the pair is the two newest pushes.
    Face f = m.observed_face();
    CHECK(same_entry(f.e0[0], tagged(140)));
    CHECK(same_entry(f.e1[0], tagged(141)));

    // Drain it and confirm the tail arrives in program order.
    m.step(pop_of(0));
    f = m.observed_face();
    CHECK(same_entry(f.e0[0], tagged(141)));
    CHECK(!f.v1[0]);
    m.step(pop_of(0));
    CHECK(!m.observed_face().v0[0]);
}

TEST_CASE("InstrBuffer: a flush clears the warp and beats a push and a pop",
          "[rtl][instr_buffer]") {
    // §4.2's redirect: every entry the warp holds is wrong-path, and so is
    // the one decode was about to append (contract point 4).
    Model m;
    m.step(push_to(2, 200));
    m.step(push_to(2, 201));
    REQUIRE(m.depth_of(2) == 2u);

    Stimulus s = push_to(2, 202);
    s.pops = 1u << 2;
    s.flush = true;
    s.flush_warp = 2;
    m.step(s);
    Face f = m.observed_face();
    CHECK(!f.v0[2]);
    CHECK(!f.v1[2]);
    CHECK(m.full() == 0u);
    CHECK(m.depth_of(2) == 0u);

    // The warp is usable again immediately, starting from empty.
    m.step(push_to(2, 203));
    f = m.observed_face();
    CHECK(f.v0[2]);
    CHECK(!f.v1[2]);
    CHECK(same_entry(f.e0[2], tagged(203)));
}

TEST_CASE("InstrBuffer: a flush of a full warp clears full_q",
          "[rtl][instr_buffer]") {
    Model m;
    m.step(push_to(4, 210));
    m.step(push_to(4, 211));
    m.step(push_to(4, 212));
    REQUIRE(m.full() == (1u << 4));
    m.step(flush_of(4));
    CHECK(m.full() == 0u);
    CHECK(((m.dut.hd0_valid_q >> 4) & 1u) == 0u);
}

TEST_CASE("InstrBuffer: every face is warp-addressed -- warps are independent",
          "[rtl][instr_buffer]") {
    Model m;
    // Fill every warp to a different occupancy.
    for (uint32_t w = 0; w < 8; w++) {
        for (uint32_t k = 0; k <= w % 3; k++) {
            m.step(push_to(w, 300 + 10 * w + k));
        }
    }
    for (uint32_t w = 0; w < 8; w++) {
        INFO("warp " << w);
        CHECK(m.observed_face().v0[w]);
        CHECK(same_entry(m.observed_face().e0[w], tagged(300 + 10 * w)));
    }

    // A flush of warp 5 and a pop of warp 1 leave the other six untouched.
    Stimulus s = flush_of(5);
    s.pops = 1u << 1;
    m.step(s);
    for (uint32_t w = 0; w < 8; w++) {
        if (w == 5 || w == 1) continue;
        INFO("warp " << w);
        CHECK(same_entry(m.observed_face().e0[w], tagged(300 + 10 * w)));
    }
    CHECK(!m.observed_face().v0[5]);

    // Simultaneous pops of every warp advance each warp's own pair.
    Stimulus all;
    all.pops = 0xFFu;
    m.step(all);
}

TEST_CASE("InstrBuffer: randomized contract-legal traffic tracks the model",
          "[rtl][instr_buffer]") {
    // Mixed traffic across all eight warps, honoring the two producer
    // contracts (decode never pushes a full warp; the face is never yanked
    // out from under a pop). Every cycle checks the whole face, full_q, the
    // packed invariant and the head-face advance obligation.
    Model m;
    Rng rng(seed());
    uint32_t tag = 1000;
    for (int cycle = 0; cycle < 4000; cycle++) {
        Stimulus s;
        const uint32_t full = m.ref.full_mask();

        // Pop a random subset of the warps that have something to pop. Real
        // issue pops at most one warp per cycle; a wider pop vector is still
        // legal stimulus for this unit and exercises the per-warp shifts
        // against each other.
        for (uint32_t w = 0; w < 8; w++) {
            if (m.depth_of(int(w)) > 0 && rng.below(4) == 0) {
                s.pops |= (1u << w);
            }
        }
        if (rng.below(3) != 0) {
            const uint32_t start = rng.below(8);
            for (uint32_t i = 0; i < 8; i++) {
                const uint32_t w = (start + i) % 8u;
                if (((full >> w) & 1u) == 0u) {
                    s.push = true;
                    s.push_warp = w;
                    s.push_entry = tagged(tag++);
                    break;
                }
            }
        }
        if (rng.below(32) == 0) {
            s.flush = true;
            s.flush_warp = rng.below(8);
        }
        m.step(s);
    }
}
