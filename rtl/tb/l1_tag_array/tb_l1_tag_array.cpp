// tb_l1_tag_array — SMOKE coverage for rtl/core/l1_tag_array.sv, the L1 data
// cache's tag store and its lookup pipeline (spec §5.3 *Tag array —
// registered, fill-priority arbitration*, and the tag install of §5.3.1's
// fill paths). The unit is standalone — no cache controller instantiates it —
// and its exploration window is open, so per rtl/CLAUDE.md § Test-authoring
// timing this is the mechanical smoke gate rather than a directed L1 suite: a
// randomized lookup/install sweep against a small self-contained reference
// model, plus directed cases for the schedule the module header pins, the
// fill-priority refusal at EVERY cycle offset the pipeline has, and reset
// invalidation. The adversarial ladder — SVA, mutation gates, lockstep
// against the timing model's `L1Cache` tag state — is authored once the unit
// settles.
//
// THE REFERENCE is written from the module header and the spec alone, never
// from observed DUT behavior, and it carries its own tag and valid arrays:
// `LINES` tags all zero at power up (the `prim_ram_sdp` wrapper's documented
// state) and `LINES` valid bits all clear at reset. A lookup resolves against
// the state as of ITS OWN presentation cycle; an install presented on cycle T
// is part of the state every lookup presented at T+1 or later sees, and of no
// lookup presented at T or earlier. That ordering — not the DUT's pipeline —
// is what every scenario below asserts.
#include "catch.hpp"

#include "Vl1_tag_array.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <string>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / shipped defaults rather than
// read from the DUT: ADDR_W 32, LINES 256, LINE_BYTES 128, so SET_W 8,
// OFF_W 7 and TAG_W 17.
// ---------------------------------------------------------------------------
constexpr int kLines = 256;
constexpr int kTagW = 17;
constexpr uint32_t kTagMask = (1u << kTagW) - 1u;

// The port's timing shape, from the module header. Written once here so no
// scenario hand-solves it:
//   - a lookup presented on cycle N has its tag read issued at the edge
//     ending N and its verdict published, for exactly one cycle, at N + 2;
//   - a lookup may be presented every cycle (the two stages are a pipeline,
//     not an occupancy), so verdicts emerge one per cycle in presentation
//     order;
//   - an install is accepted unconditionally, every cycle, and becomes the
//     state of its set for every lookup presented one cycle later or after.
constexpr int64_t kLookupLatency = 2;

// A set no scenario installs into, used to interrogate the backward wire with
// a command that cannot collide with the operation under test.
constexpr uint32_t kProbeSet = 250u;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way).
#define TAG_CHECK(cond, msg)            \
    do {                                \
        const bool tag_ok = (cond);     \
        if (!tag_ok) {                  \
            FAIL(msg);                  \
        }                               \
        REQUIRE(tag_ok);                \
    } while (0)

// ---------------------------------------------------------------------------
// What a resolved lookup must publish.
// ---------------------------------------------------------------------------
struct Verdict {
    bool hit = false;
    bool line_valid = false;
    uint32_t rtag = 0;
};

// The reference tag array: power-up zero tags, reset-clear valid bits.
struct Ref {
    std::array<uint32_t, kLines> tag{};
    std::array<bool, kLines> valid{};

    // Reset clears the VALID bits and nothing else. Block RAM has no reset,
    // so the stored tags survive — which is exactly why validity cannot live
    // in the RAM word, and what the reset scenario below pins.
    void reset() { valid.fill(false); }

    void install(uint32_t set, uint32_t t) {
        tag[set] = t & kTagMask;
        valid[set] = true;
    }

    Verdict lookup(uint32_t set, uint32_t t) const {
        Verdict v;
        v.line_valid = valid[set];
        v.rtag = tag[set];
        v.hit = valid[set] && (tag[set] == (t & kTagMask));
        return v;
    }
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Unit {
public:
    Vl1_tag_array dut;
    Ref ref;
    int64_t cycle = 0;

    Unit() {
        idle_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 0;
            dut.eval();
            dut.clk = 1;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
        cycle = 0;
    }

    // Idle presents no command and no install, but leaves `cmd_set_q` on the
    // probe set so the backward wire's verdict is well defined on an
    // otherwise empty cycle.
    void idle_inputs() {
        dut.cmd_valid_q = 0;
        dut.cmd_set_q = static_cast<uint8_t>(kProbeSet);
        dut.cmd_tag_q = 0;
        dut.ins_valid_q = 0;
        dut.ins_set_q = 0;
        dut.ins_tag_q = 0;
    }

    void drive_lookup(uint32_t set, uint32_t t) {
        dut.cmd_valid_q = 1;
        dut.cmd_set_q = static_cast<uint8_t>(set);
        dut.cmd_tag_q = t & kTagMask;
    }

    void drive_install(uint32_t set, uint32_t t) {
        dut.ins_valid_q = 1;
        dut.ins_set_q = static_cast<uint8_t>(set);
        dut.ins_tag_q = t & kTagMask;
    }

    void present() {
        dut.clk = 0;
        dut.eval();
    }
    void advance() {
        dut.clk = 1;
        dut.eval();
        cycle++;
    }

    bool stall() const { return dut.cmd_stall != 0; }
    bool out_valid() const { return dut.lu_valid_q != 0; }

    // Interrogates the backward wire for a HYPOTHETICAL command on the
    // current cycle: `cmd_valid_q` is low, so it can never be accepted, but
    // `cmd_stall` is a function of `cmd_set_q` and the install group only, so
    // one cycle can be asked about several commands. That is the whole point
    // of a set-comparing refusal — the verdict differs by set on one cycle.
    bool stall_for(uint32_t set) {
        const uint8_t saved_valid = dut.cmd_valid_q;
        const uint8_t saved_set = dut.cmd_set_q;
        dut.cmd_valid_q = 0;
        dut.cmd_set_q = static_cast<uint8_t>(set);
        dut.eval();
        const bool s = dut.cmd_stall != 0;
        dut.cmd_valid_q = saved_valid;
        dut.cmd_set_q = saved_set;
        dut.eval();
        return s;
    }

    Verdict published() const {
        Verdict v;
        v.hit = dut.lu_hit_q != 0;
        v.line_valid = dut.lu_line_valid_q != 0;
        v.rtag = static_cast<uint32_t>(dut.lu_rtag_q);
        return v;
    }

    // Applies the reference's own reset (valid bits only) and pulses rst_n
    // for one cycle.
    void pulse_reset() {
        idle_inputs();
        dut.rst_n = 0;
        present();
        advance();
        dut.rst_n = 1;
        present();
        ref.reset();
    }
};

void check_verdict(Unit& u, const Verdict& want, const std::string& label) {
    const Verdict got = u.published();
    TAG_CHECK(got.hit == want.hit,
              label << ": lu_hit_q was " << got.hit << ", want " << want.hit);
    TAG_CHECK(got.line_valid == want.line_valid,
              label << ": lu_line_valid_q was " << got.line_valid << ", want "
                    << want.line_valid);
    TAG_CHECK(got.rtag == want.rtag,
              label << ": lu_rtag_q was " << got.rtag << ", want " << want.rtag);
}

// Presents one lookup on an otherwise empty cycle, requires it to be
// accepted, walks the negative space (no verdict before grant + 2), and
// checks the verdict against the reference AT THE PRESENTATION CYCLE's state.
// Leaves the DUT idle on the cycle after the verdict.
void lookup_and_check(Unit& u, uint32_t set, uint32_t t,
                      const std::string& label) {
    const Verdict want = u.ref.lookup(set, t);
    u.idle_inputs();
    u.drive_lookup(set, t);
    u.present();
    TAG_CHECK(!u.stall(), label << ": the tag array refused a lookup on a "
                                  "cycle with no install presented");
    u.advance();
    for (int64_t k = 1; k < kLookupLatency; k++) {
        u.idle_inputs();
        u.present();
        TAG_CHECK(!u.out_valid(),
                  label << ": lu_valid_q asserted early, " << k
                        << " cycle(s) after presentation");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    TAG_CHECK(u.out_valid(),
              label << ": lu_valid_q did not assert at presentation + 2");
    check_verdict(u, want, label);
    u.advance();
    u.idle_inputs();
    u.present();
    TAG_CHECK(!u.out_valid(),
              label << ": lu_valid_q stayed high for more than one cycle");
    u.advance();
}

// Presents one install on an otherwise empty cycle. An install is never
// refused, so there is nothing to check but its effect, which every later
// lookup values.
void install(Unit& u, uint32_t set, uint32_t t) {
    u.idle_inputs();
    u.drive_install(set, t);
    u.present();
    u.advance();
    u.ref.install(set, t);
    u.idle_inputs();
    u.present();
}

}  // namespace

TEST_CASE("l1_tag_array: reset leaves every set invalid", "[rtl][l1_tag]") {
    Unit u;
    const std::array<uint32_t, 5> sets = {0u, 1u, 17u, 128u, 255u};
    for (uint32_t s : sets) {
        lookup_and_check(u, s, 0x1234u & kTagMask, "post-reset lookup");
        // The power-up state is checkable in its own right: a never-installed
        // set reads a zero tag out of the RAM (the wrapper's documented
        // artifact-4 value, and what makes the two X modes agree).
        TAG_CHECK(u.published().rtag == 0u,
                  "post-reset lookup: a never-installed set did not read the "
                  "wrapper's documented power-up zero tag");
    }
}

TEST_CASE("l1_tag_array: install, hit, conflicting tag misses", "[rtl][l1_tag]") {
    Unit u;
    install(u, 42u, 0x1AAAAu);
    lookup_and_check(u, 42u, 0x1AAAAu, "hit on the installed tag");
    lookup_and_check(u, 42u, 0x05555u, "conflicting tag on a valid set");
    // A different set is untouched by the install: still invalid.
    lookup_and_check(u, 43u, 0x1AAAAu, "neighbouring set unaffected");
}

TEST_CASE("l1_tag_array: an install replaces an already-valid set",
          "[rtl][l1_tag]") {
    Unit u;
    install(u, 7u, 0x00111u);
    lookup_and_check(u, 7u, 0x00111u, "the first line is resident");
    // The conflict-miss replacement: the set's single entry takes the new tag
    // and the old line is simply gone (write-through, no writeback).
    install(u, 7u, 0x00222u);
    lookup_and_check(u, 7u, 0x00222u, "the replacement line is resident");
    lookup_and_check(u, 7u, 0x00111u, "the replaced line is gone");
}

TEST_CASE("l1_tag_array: one lookup per cycle, verdicts in order",
          "[rtl][l1_tag]") {
    Unit u;
    // Seed four sets so the stream mixes hits, valid-set misses and
    // invalid-set misses.
    install(u, 10u, 0x00ABCu);
    install(u, 11u, 0x00DEFu);
    install(u, 12u, 0x01234u);

    struct Req {
        uint32_t set;
        uint32_t tag;
    };
    const std::array<Req, 6> stream = {Req{10u, 0x00ABCu},   // hit
                                       Req{11u, 0x00000u},   // valid, miss
                                       Req{13u, 0x00ABCu},   // invalid, miss
                                       Req{12u, 0x01234u},   // hit
                                       Req{10u, 0x00ABCu},   // hit again
                                       Req{11u, 0x00DEFu}};  // hit

    std::deque<Verdict> due;
    std::deque<std::string> labels;
    const int64_t total = static_cast<int64_t>(stream.size()) + kLookupLatency;
    for (int64_t t = 0; t < total; t++) {
        u.idle_inputs();
        const bool presenting = t < static_cast<int64_t>(stream.size());
        if (presenting) {
            const Req& r = stream[static_cast<size_t>(t)];
            due.push_back(u.ref.lookup(r.set, r.tag));
            labels.push_back("streamed lookup " + std::to_string(t));
            u.drive_lookup(r.set, r.tag);
        }
        u.present();
        if (presenting) {
            TAG_CHECK(!u.stall(), "streamed lookup " << t
                                                     << " was refused with no "
                                                        "install presented");
        }
        // A verdict is due exactly kLookupLatency cycles after each
        // presentation, so the stream must publish one per cycle with no
        // bubble: a unit that could not accept back-to-back lookups would
        // drop or delay one of these.
        const bool verdict_due = (t >= kLookupLatency) &&
                                 (t - kLookupLatency <
                                  static_cast<int64_t>(stream.size()));
        TAG_CHECK(u.out_valid() == verdict_due,
                  "cycle " << t << ": lu_valid_q was " << u.out_valid()
                           << ", want " << verdict_due);
        if (verdict_due) {
            check_verdict(u, due.front(), labels.front());
            due.pop_front();
            labels.pop_front();
        }
        u.advance();
    }
    TAG_CHECK(due.empty(), "not every streamed lookup published a verdict");
}

TEST_CASE("l1_tag_array: an install is visible to the very next lookup",
          "[rtl][l1_tag]") {
    Unit u;
    // Offset -1: the install is presented on the cycle before the lookup, so
    // the lookup's read at its own edge must return the installed tag. This
    // is §5.3's "a fill installs its tag for the NEXT cycle", asserted at its
    // tightest point.
    u.idle_inputs();
    u.drive_install(60u, 0x0BEEFu);
    u.present();
    u.advance();
    u.ref.install(60u, 0x0BEEFu);

    const Verdict want = u.ref.lookup(60u, 0x0BEEFu);
    u.idle_inputs();
    u.drive_lookup(60u, 0x0BEEFu);
    u.present();
    TAG_CHECK(!u.stall(),
              "a lookup one cycle behind an install to its own set was "
              "refused; only the SAME cycle collides");
    u.advance();
    for (int64_t k = 1; k < kLookupLatency; k++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();
    TAG_CHECK(u.out_valid(), "the next-cycle lookup published no verdict");
    check_verdict(u, want, "lookup one cycle behind its own install");
}

TEST_CASE("l1_tag_array: a same-cycle install refuses the lookup, which is "
          "retried one cycle later against post-fill tags",
          "[rtl][l1_tag]") {
    Unit u;
    // The set starts holding a DIFFERENT line, so the retried lookup's
    // verdict separates the post-fill view from the pre-fill one in both
    // directions.
    install(u, 90u, 0x00001u);

    // Offset 0: install and lookup presented together, same set. The fill
    // wins and the command is refused — no read is issued, so no verdict can
    // ever appear for it.
    u.idle_inputs();
    u.drive_install(90u, 0x1F00Fu);
    u.drive_lookup(90u, 0x1F00Fu);
    u.present();
    TAG_CHECK(u.stall(),
              "a lookup racing an install to its own set was not refused");
    // The refusal is set-qualified, not a blanket busy: a command to any
    // other set would be accepted on this very cycle.
    TAG_CHECK(!u.stall_for(kProbeSet),
              "the refusal blocked a DIFFERENT set's command — the fill's "
              "conflict is per set, not a port-wide stall");
    TAG_CHECK(u.stall_for(90u),
              "cmd_stall is not readable for a hypothetical command; it must "
              "not be qualified by cmd_valid_q");
    u.advance();
    u.ref.install(90u, 0x1F00Fu);

    // Retry: the same command, one cycle later, now reads committed post-fill
    // tags. A command to the just-filled line hits.
    const Verdict want_hit = u.ref.lookup(90u, 0x1F00Fu);
    u.idle_inputs();
    u.drive_lookup(90u, 0x1F00Fu);
    u.present();
    TAG_CHECK(!u.stall(), "the retried command was refused a second time with "
                          "no install presented");
    u.advance();
    for (int64_t k = 1; k < kLookupLatency; k++) {
        u.idle_inputs();
        u.present();
        TAG_CHECK(!u.out_valid(),
                  "a verdict appeared for a command that was REFUSED — a "
                  "refused command must leave no state at all");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    TAG_CHECK(u.out_valid(), "the retried command published no verdict");
    check_verdict(u, want_hit, "retried command, just-filled line");
    u.advance();

    // And a command to a CONFLICTING line misses cleanly against the same
    // post-fill state — §5.3's "a command to a conflicting line misses
    // cleanly", which the pre-fill tag would also have satisfied, so the
    // resident tag is what separates them.
    lookup_and_check(u, 90u, 0x00001u,
                     "retried-view lookup to the replaced line");
    TAG_CHECK(u.published().rtag == 0x1F00Fu,
              "the resident tag reported for a conflicting lookup is the "
              "PRE-fill tag; the retry did not read committed state");
}

TEST_CASE("l1_tag_array: a refused command produces no verdict at all",
          "[rtl][l1_tag]") {
    Unit u;
    install(u, 33u, 0x00030u);
    // A refused command is not queued and not replayed internally. Nothing
    // may appear on the response port for it on any cycle.
    u.idle_inputs();
    u.drive_install(33u, 0x00031u);
    u.drive_lookup(33u, 0x00030u);
    u.present();
    TAG_CHECK(u.stall(), "the racing command was not refused");
    u.advance();
    u.ref.install(33u, 0x00031u);
    for (int k = 0; k < 6; k++) {
        u.idle_inputs();
        u.present();
        TAG_CHECK(!u.out_valid(),
                  "a refused command published a verdict " << (k + 1)
                        << " cycle(s) later — the unit replayed it internally");
        u.advance();
    }
}

TEST_CASE("l1_tag_array: an install behind an in-flight lookup does not "
          "disturb it", "[rtl][l1_tag]") {
    Unit u;
    // Offsets +1 and +2: the lookup is presented first and the install
    // follows while the lookup is in the compare stage / the result rank.
    // The lookup's architectural cycle is its presentation cycle, so its
    // verdict must be the PRE-install one at both offsets — the case a unit
    // that sampled the valid bit in the compare cycle, or bypassed the
    // install's tag into the compare, would get wrong.
    //
    // Two arms per offset, because a unit that let the trailing install leak
    // into the verdict fails them differently. On a set already VALID and
    // holding another line, only the TAG can be wrong (the set was valid
    // either way), so the arm pins `lu_hit_q` and `lu_rtag_q`. On an INVALID
    // set the install is what would make the set valid at all, so the arm
    // pins `lu_line_valid_q` — a clean miss that must not become a hit.
    for (int64_t offset = 1; offset <= 2; offset++) {
      for (int arm = 0; arm < 2; arm++) {
        const bool preinstalled = (arm == 0);
        Unit v;
        const uint32_t set = static_cast<uint32_t>(100 + offset * 4 + arm);
        if (preinstalled) {
            install(v, set, 0x00007u);
        }
        const std::string label =
            std::string(preinstalled ? "valid" : "invalid") +
            " set: lookup with an install " + std::to_string(offset) +
            " cycle(s) behind it";

        const Verdict want = v.ref.lookup(set, 0x1ABCDu);
        v.idle_inputs();
        v.drive_lookup(set, 0x1ABCDu);
        v.present();
        TAG_CHECK(!v.stall(), label << ": the lookup was refused");
        v.advance();

        for (int64_t k = 1; k <= kLookupLatency; k++) {
            v.idle_inputs();
            if (k == offset) {
                v.drive_install(set, 0x1ABCDu);
            }
            v.present();
            if (k < kLookupLatency) {
                TAG_CHECK(!v.out_valid(), label << ": verdict published early");
            }
            if (k == kLookupLatency) {
                TAG_CHECK(v.out_valid(), label << ": no verdict published");
                check_verdict(v, want, label);
            }
            v.advance();
            if (k == offset) {
                v.ref.install(set, 0x1ABCDu);
            }
        }
        // And the install did land: the next lookup sees it.
        lookup_and_check(v, set, 0x1ABCDu, label + " - the install still took");
      }
    }
}

TEST_CASE("l1_tag_array: a different-set install and lookup proceed together",
          "[rtl][l1_tag]") {
    Unit u;
    install(u, 200u, 0x00AAAu);
    // 1R + 1W to different addresses is unconditionally defined in the
    // wrapper, so the unit must spend that and not refuse the pair: the
    // lookup is accepted on the same cycle the install writes.
    const Verdict want = u.ref.lookup(200u, 0x00AAAu);
    u.idle_inputs();
    u.drive_install(201u, 0x00BBBu);
    u.drive_lookup(200u, 0x00AAAu);
    u.present();
    TAG_CHECK(!u.stall(),
              "a lookup was refused behind an install to a DIFFERENT set");
    u.advance();
    u.ref.install(201u, 0x00BBBu);
    for (int64_t k = 1; k < kLookupLatency; k++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();
    TAG_CHECK(u.out_valid(), "the concurrent lookup published no verdict");
    check_verdict(u, want, "lookup concurrent with a different-set install");
    u.advance();
    lookup_and_check(u, 201u, 0x00BBBu, "the concurrent install landed");
}

TEST_CASE("l1_tag_array: reset invalidates every line while the stored tags "
          "survive", "[rtl][l1_tag]") {
    Unit u;
    const std::array<uint32_t, 4> sets = {3u, 64u, 129u, 254u};
    for (size_t i = 0; i < sets.size(); i++) {
        install(u, sets[i], 0x10000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0; i < sets.size(); i++) {
        lookup_and_check(u, sets[i], 0x10000u + static_cast<uint32_t>(i),
                         "resident before reset");
    }

    u.pulse_reset();

    // Every line is invalid in ONE cycle — the whole reason the valid bits
    // are fabric flops and not part of the RAM word. The stored tag is
    // untouched (block RAM has no reset), so a lookup whose tag still MATCHES
    // the stored word must nonetheless miss: validity governs, and a unit
    // that hid the valid bit in the RAM word would report a hit here.
    for (size_t i = 0; i < sets.size(); i++) {
        const uint32_t t = 0x10000u + static_cast<uint32_t>(i);
        lookup_and_check(u, sets[i], t, "invalidated by reset");
        TAG_CHECK(u.published().rtag == t,
                  "the stored tag did not survive reset — a tag array cannot "
                  "clear block-RAM contents, only its valid bits");
    }

    // And the array is usable again immediately.
    install(u, 3u, 0x0C0DEu);
    lookup_and_check(u, 3u, 0x0C0DEu, "re-installed after reset");
}

TEST_CASE("l1_tag_array: randomized lookup/install sweep", "[rtl][l1_tag]") {
    Unit u;
    std::mt19937 rng(0xC0FFEEu);
    // A small set pool so lookups, installs and replacements actually collide
    // on the same sets, and a small tag pool so hits and conflict misses are
    // both common.
    const std::array<uint32_t, 8> set_pool = {0u,  1u,   5u,   64u,
                                              65u, 128u, 200u, 255u};
    const std::array<uint32_t, 4> tag_pool = {0x00001u, 0x0FFFFu, 0x10000u,
                                              0x1FFFFu};

    struct Pending {
        int64_t due;
        Verdict want;
        uint32_t set;
        uint32_t tag;
    };
    std::deque<Pending> pending;

    constexpr int64_t kCycles = 600;
    int64_t accepted = 0;
    int64_t refused = 0;
    int64_t installs = 0;
    for (int64_t t = 0; t < kCycles; t++) {
        const bool do_lookup = (rng() % 4u) != 0u;
        const bool do_install = (rng() % 3u) == 0u;
        const uint32_t cset = set_pool[rng() % set_pool.size()];
        const uint32_t ctag = tag_pool[rng() % tag_pool.size()];
        const uint32_t iset = set_pool[rng() % set_pool.size()];
        const uint32_t itag = tag_pool[rng() % tag_pool.size()];

        u.idle_inputs();
        if (do_lookup) {
            u.drive_lookup(cset, ctag);
        } else {
            // Keep a defined set on the command port even when idle, so the
            // backward wire's expectation below is well posed.
            u.dut.cmd_set_q = static_cast<uint8_t>(cset);
        }
        if (do_install) {
            u.drive_install(iset, itag);
        }
        u.present();

        // The refusal rule, restated from the spec rather than read from the
        // DUT: a command racing an install to its own set is rejected.
        const bool want_stall = do_install && (iset == cset);
        TAG_CHECK(u.stall() == want_stall,
                  "cycle " << t << ": cmd_stall was " << u.stall() << ", want "
                           << want_stall);

        if (do_lookup && !want_stall) {
            // Resolved against the state as of THIS cycle — before this
            // cycle's install is applied below.
            pending.push_back({t + kLookupLatency, u.ref.lookup(cset, ctag),
                               cset, ctag});
            accepted++;
        } else if (do_lookup) {
            refused++;
        }

        const bool verdict_due = !pending.empty() && pending.front().due == t;
        TAG_CHECK(u.out_valid() == verdict_due,
                  "cycle " << t << ": lu_valid_q was " << u.out_valid()
                           << ", want " << verdict_due);
        if (verdict_due) {
            check_verdict(u, pending.front().want,
                          "sweep verdict for set " +
                              std::to_string(pending.front().set) + " tag " +
                              std::to_string(pending.front().tag));
            pending.pop_front();
        }

        u.advance();
        if (do_install) {
            u.ref.install(iset, itag);
            installs++;
        }
    }

    // The sweep is only evidence if it actually exercised the three
    // populations it exists for.
    TAG_CHECK(accepted > 200, "the sweep accepted too few lookups to mean "
                              "anything: " << accepted);
    TAG_CHECK(refused > 10,
              "the sweep never made the fill-priority refusal fire: " << refused);
    TAG_CHECK(installs > 100, "the sweep installed too few lines: " << installs);
}
