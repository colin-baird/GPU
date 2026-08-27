// Smoke TB for reconv_stack (spec §2.6): the per-warp active mask, armed rpc
// and parked-group stack.
//
// The reference below is a clean-room transcription of §2.6's semantics table
// and drain loop -- never the DUT, and never read out of the simulator. That
// matters more here than usual: §2.6 puts this state in the FUNCTIONAL model,
// so a reference derived from the sim would be derived from the very model the
// eventual L3 lockstep is supposed to check this unit against independently.
//
// SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the unit is in its
// exploration window). The full ladder (directed L1 + SVA on the enumerated
// contract points, L2 replay, L3 lockstep vs FunctionalModel's divergence
// state) is owed at settle.
//
// The three §2.6 worked examples are covered by name below, because they are
// the spec's own statement of what the armed-rpc scheme has to get right --
// including the ragged loop, whose merge-then-switch is the case the two-deep
// flop cache exists for.
//
// TIMING THE DRIVER RELIES ON (a DUT property, asserted rather than assumed):
// an op presented on the dispatch face reaches its resolve cycle on the THIRD
// clock edge after the presentation, because this unit's shadow ranks mirror
// alu_unit's e0/e1/e2 with the ALU's own advance rule. Every JOIN below
// asserts `jn_valid` on exactly that cycle, so a drift in either unit's rank
// count shows up here as a failed `jn_valid` rather than as a wrong answer.
//
// THE FREEZE (§4.7, §4.2), and the asymmetry the cases below are built around:
// this unit consumes the arbiter's REGISTERED stall as a PAIR. `wb_stall_q`
// high means the edge ending this cycle is frozen, and it gates exactly two
// things -- the shadow pipe's advance and the drain walk's advance.
// `was_frozen_q`, one rank behind it, means "the previous edge was frozen",
// i.e. "this is a re-presentation of the op already at EX3", and it is what
// gates the ARCHITECTURAL state: §2.6's mask, arm and stack move on the FIRST
// cycle an op is presented, whether or not that cycle is frozen, and never
// again while the same op stands. So the two properties under test are
// separable and both are checked: a freeze may DELAY a resolve (the pipe holds
// it out of EX3) but may never swallow one, and a re-presentation may never
// repeat one. The corollary the driver relies on is a DUT invariant, not a
// convention: an op can only enter EX3 on an unfrozen edge, so its first
// presentation always sees `was_frozen_q` low.
#include "catch.hpp"

#include "Vreconv_stack.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::pack_bundle;
using dispatch_tb::Rng;
using dispatch_tb::Unit;

namespace {

constexpr int kNumWarps = 8;
constexpr uint32_t kFullMask = 0xFFFFFFFFu;

// dispatch_pkg §4.5 ALU op encodings.
constexpr uint32_t kOpJoin = (3u << 8) | (1u << 4);   // SPECIAL class, JOIN
constexpr uint32_t kOpBranch = (1u << 8);             // BRANCH class
constexpr uint32_t kOpArith = 0u;                     // arithmetic (SETRPC too)

// dispatch_pkg::alu_join_e.
constexpr uint32_t kJnSwitch = 0;
constexpr uint32_t kJnMerge = 1;
constexpr uint32_t kJnNop = 2;

// §2.6 panic causes.
constexpr uint32_t kCauseOverflow = 0x5;
constexpr uint32_t kCauseNoRpc = 0x6;

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x2C6D17E5};
}

// ---------------------------------------------------------------------------
// The reference: §2.6's per-warp state and its drain loop, transcribed.
// ---------------------------------------------------------------------------
struct Reference {
    struct Entry {
        uint32_t rpc = 0;
        uint32_t other_pc = 0;
        uint32_t other_mask = 0;
        uint32_t restore_mask = 0;
    };

    uint32_t mask[kNumWarps];
    bool arm_valid[kNumWarps];
    uint32_t arm_addr[kNumWarps];
    std::vector<Entry> stack[kNumWarps];

    Reference() { launch_all(); }

    void launch_all() {
        for (int w = 0; w < kNumWarps; w++) launch(w);
    }

    void launch(int w) {
        mask[w] = kFullMask;          // §2.6: all-ones at kernel launch
        arm_valid[w] = false;
        arm_addr[w] = 0;
        stack[w].clear();
    }

    // "SETRPC sets it; the next instruction consumes it (a divergent branch) or
    // clears it (anything else)." A conditional branch is the consumer, so it
    // does not clear at issue -- its own resolve does.
    void issue(int w, bool is_setrpc, bool is_branch, uint32_t rpc) {
        if (is_setrpc) {
            arm_valid[w] = true;
            arm_addr[w] = rpc;
        } else if (!is_branch) {
            arm_valid[w] = false;
        }
    }

    // A conditional branch resolving clears the arm whether or not it pushed.
    void branch_resolved(int w) { arm_valid[w] = false; }

    // Returns the panic cause, or 0 when the push is legal.
    uint32_t push(int w, uint32_t other_pc, uint32_t other_mask,
                  uint32_t restore_mask, size_t depth) {
        if (!arm_valid[w]) return kCauseNoRpc;
        if (stack[w].size() >= depth) return kCauseOverflow;
        stack[w].push_back(
            Entry{arm_addr[w], other_pc, other_mask, restore_mask});
        mask[w] = restore_mask & ~other_mask;
        return 0;
    }

    struct JoinResult {
        uint32_t outcome = kJnNop;
        uint32_t next_pc = 0;
        uint32_t drained = 0;   // entries the MERGE path popped
    };

    // §2.6's drain loop, verbatim.
    JoinResult join(int w, uint32_t addr) {
        JoinResult r;
        bool did_switch = false;
        bool did_merge = false;
        uint32_t merged = 0;
        while (!stack[w].empty() && stack[w].back().rpc == addr) {
            Entry& top = stack[w].back();
            if (top.other_mask != 0) {
                mask[w] = top.other_mask;
                r.next_pc = top.other_pc;
                top.other_mask = 0;      // spent; the entry STAYS
                did_switch = true;
                break;
            }
            mask[w] = top.restore_mask;
            stack[w].pop_back();
            did_merge = true;
            merged++;
        }
        if (did_switch) {
            r.outcome = kJnSwitch;
        } else if (did_merge) {
            r.outcome = kJnMerge;
            r.drained = merged;
        } else {
            r.outcome = kJnNop;
        }
        return r;
    }
};

// ---------------------------------------------------------------------------
// The driver.
// ---------------------------------------------------------------------------
class Driver {
public:
    explicit Driver(Vreconv_stack& dut) : dut_(dut) {
        idle();
        dut_.rst_n = 0;
        for (int i = 0; i < 4; i++) tick();
        dut_.rst_n = 1;
        tick();
    }

    void tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
        // `was_frozen_q` is one rank behind `wb_stall_q`, so the edge that just
        // passed becomes "the previous edge" for the cycle now starting.
        was_frozen_ = stall_;
        apply_freeze();
        dut_.eval();
    }

    // The §4.7 freeze pair, driven the way the arbiter emits it: `wb_stall_q`
    // says the edge ending THIS cycle is frozen, and `was_frozen_q` is the
    // rank behind it. The driver owns the phase relationship rather than
    // letting a test set the two pins independently -- a test that drove
    // `was_frozen_q` high without a frozen predecessor edge would be checking
    // a combination the arbiter cannot produce.
    void freeze(bool on) {
        stall_ = on;
        apply_freeze();
        dut_.eval();
    }

    void idle() {
        dut_.lch_valid = 0;
        dut_.lch_warps = 0;
        dut_.ar_valid = 0;
        dut_.ar_setrpc = 0;
        dut_.ar_hold = 0;
        dut_.ar_pc = 0;
        dut_.ar_imm = 0;
        dut_.dp_valid_q = 0;
        apply_freeze();
        dut_.dv_push = 0;
        dut_.rdr_busy = 0;
        clear_bundle();
    }

    void launch(uint32_t warps) {
        idle();
        dut_.lch_valid = 1;
        dut_.lch_warps = warps;
        tick();
        idle();
        tick();
    }

    uint32_t mask(int w) const { return dut_.mask_q[w]; }

    // One issue-stage pulse. `hold` marks a conditional branch, which keeps the
    // arm standing for its own resolve.
    void issue(int w, bool is_setrpc, bool hold, uint32_t rpc) {
        idle();
        dut_.ar_valid = 1;
        dut_.ar_warp = w;
        dut_.ar_setrpc = is_setrpc ? 1 : 0;
        dut_.ar_hold = hold ? 1 : 0;
        // §2.6's `pc + sext(B-imm)` arrives as its two addends, so the split
        // is deliberately non-trivial: a driver that put the whole address on
        // `ar_pc` would never exercise the adder.
        dut_.ar_pc = rpc - 0x40u;
        dut_.ar_imm = 0x40u;
        tick();
        idle();
    }

    // Present an op on the dispatch face for exactly one cycle. The op enters
    // rank s0 at this call's edge; the caller owns the pipe from there --
    // which is how two warps' ops are put in flight together (they occupy
    // different ranks, exactly as the real dispatch face would deliver them).
    void present(int w, uint32_t pc, uint32_t op) {
        Bundle b;
        b.warp = static_cast<uint32_t>(w);
        b.pc = pc;
        b.unit = Unit::kAlu;
        b.op = op;
        uint32_t words[dispatch_tb::kBundleWords];
        pack_bundle(b, words);
        for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
            dut_.dp_bundle_q[i] = words[i];
        }
        dut_.dp_valid_q = 1;
        tick();
        dut_.dp_valid_q = 0;
        clear_bundle();
    }

    // Present an op on the dispatch face and run it to its resolve cycle,
    // leaving the DUT settled ON that cycle so the caller can drive the ALU's
    // resolve-cycle faces and read the answer.
    int present_to_resolve(int w, uint32_t pc, uint32_t op) {
        present(w, pc, op);
        // The presentation edge above loaded rank s0; two more edges carry it
        // to s2, which is the resolve cycle -- three edges from the dispatch
        // face in total, matching alu_unit's e0/e1/e2 exactly (this unit's
        // ranks use the ALU's own advance rule, so the two cannot drift). The
        // op is alone in the pipe, so nothing else can be resolving.
        int cycles = 1;
        for (int i = 0; i < 2; i++) {
            tick();
            cycles++;
        }
        dut_.eval();
        return cycles;
    }

    void finish_resolve() {
        tick();
        idle();
        tick();
    }

private:
    void clear_bundle() {
        for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
            dut_.dp_bundle_q[i] = 0;
        }
    }

    void apply_freeze() {
        dut_.wb_stall_q = stall_ ? 1 : 0;
        dut_.was_frozen_q = was_frozen_ ? 1 : 0;
    }

    Vreconv_stack& dut_;
    bool stall_ = false;
    bool was_frozen_ = false;
};

// A divergent branch: issue it (arm held), run it to resolve, present the
// ALU's push face on the resolve cycle.
void diverge(Driver& drv, Vreconv_stack& dut, Reference& ref, int w,
             uint32_t pc, uint32_t target, uint32_t taken_mask) {
    drv.present_to_resolve(w, pc, kOpBranch);
    dut.dv_push = 1;
    dut.dv_push_warp = w;
    dut.dv_push_other_pc = target;
    dut.dv_push_other_mask = taken_mask;
    dut.dv_push_restore_mask = ref.mask[w];
    dut.eval();
    drv.finish_resolve();
    dut.dv_push = 0;
    ref.push(w, target, taken_mask, ref.mask[w], 32);
    ref.branch_resolved(w);
}

// A JOIN: run it to resolve, capture the answer, then let the DUT settle. A
// multi-entry merge is given its drain cycles before the reference is compared.
Reference::JoinResult resolve_join(Driver& drv, Vreconv_stack& dut, int w,
                                   uint32_t pc) {
    drv.present_to_resolve(w, pc, kOpJoin);
    REQUIRE(dut.jn_valid == 1);
    Reference::JoinResult got;
    got.outcome = dut.jn_outcome;
    got.next_pc = dut.jn_next_pc;
    got.drained = dut.jn_drain_n;
    drv.finish_resolve();
    // Let any walk finish (ledger D1: one cycle per popped entry).
    for (int i = 0; i < 40; i++) drv.tick();
    return got;
}

// The parked mask of every live bottom entry `build_spent_run_over_live`
// leaves on a stack -- what the deep JOIN's final switch restores.
constexpr uint32_t kMaskLive = 0xFFFF0000u;

// Build a warp's stack as one LIVE entry under a run of `n_spent` SPENT
// entries, all tagged `rpc` -- the shape whose next JOIN is a deep
// merge-then-switch (ledger D1: a resolve pop plus a walk, ending in the D1
// redirect). Each spent entry is made by parking it live and switching into
// it, which is also what chains `run_below` so the run count accumulates.
// Returns the live bottom entry's resume PC; its parked mask is kMaskLive.
uint32_t build_spent_run_over_live(Driver& drv, Vreconv_stack& dut,
                                   Reference& ref, int w, uint32_t rpc,
                                   uint32_t base_pc, int n_spent) {
    // Each level's taken mask is a proper non-empty subset of the mask active
    // at that level (post-switch, the active mask is the previous level's
    // taken mask), so every branch in the build genuinely diverges.
    static const uint32_t kTaken[4] = {kMaskLive, 0x0000FF00u, 0x0000F000u,
                                       0x0000C000u};
    REQUIRE(n_spent >= 1);
    REQUIRE(n_spent <= 3);
    const uint32_t live_pc = base_pc + 0x40u;

    // The bottom entry: parked live, never switched into during the build.
    drv.issue(w, true, false, rpc);
    ref.issue(w, true, false, rpc);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, base_pc, live_pc, kTaken[0]);

    for (int i = 1; i <= n_spent; i++) {
        const uint32_t off = 0x10u * static_cast<uint32_t>(i);
        drv.issue(w, true, false, rpc);
        ref.issue(w, true, false, rpc);
        drv.issue(w, false, true, 0);
        ref.issue(w, false, true, 0);
        diverge(drv, dut, ref, w, base_pc + off, live_pc + off, kTaken[i]);
        const Reference::JoinResult got = resolve_join(drv, dut, w, rpc);
        const Reference::JoinResult exp = ref.join(w, rpc);
        REQUIRE(got.outcome == kJnSwitch);
        REQUIRE(exp.outcome == kJnSwitch);
        REQUIRE(drv.mask(w) == ref.mask[w]);
    }
    return live_pc;
}

}  // namespace

TEST_CASE("reconv_stack: reset and launch give a fully converged warp",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);

    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        REQUIRE(drv.mask(w) == kFullMask);
    }
    REQUIRE(dut.rc_hold == 0);
    REQUIRE(dut.pn_valid == 0);

    // A JOIN on an empty stack is a NO-OP, never an error (§2.6).
    const Reference::JoinResult got = resolve_join(drv, dut, 0, 0x1000);
    REQUIRE(got.outcome == kJnNop);
    REQUIRE(dut.pn_valid == 0);
    REQUIRE(drv.mask(0) == kFullMask);
}

TEST_CASE("reconv_stack: a divergent branch with no armed SETRPC panics 0x6",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);

    // No SETRPC: the arm is clear, so the push is the §2.6 cause-0x6 fault.
    drv.present_to_resolve(3, 0x2000, kOpBranch);
    dut.dv_push = 1;
    dut.dv_push_warp = 3;
    dut.dv_push_other_pc = 0x2100;
    dut.dv_push_other_mask = 0x0000FFFFu;
    dut.dv_push_restore_mask = kFullMask;
    dut.eval();

    REQUIRE(dut.pn_valid == 1);
    REQUIRE(dut.pn_cause == kCauseNoRpc);
    REQUIRE(dut.pn_warp == 3);

    drv.finish_resolve();
    dut.dv_push = 0;
    // The push is SUPPRESSED: the mask is untouched and nothing was stacked.
    REQUIRE(drv.mask(3) == kFullMask);
}

TEST_CASE("reconv_stack: the arm is set by SETRPC and cleared by anything else",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const uint32_t kRpc = 0x3080;

    // Armed, then cleared by an ordinary instruction -> the following divergent
    // branch has no arm and faults.
    drv.issue(1, /*setrpc=*/true, /*hold=*/false, kRpc);
    drv.issue(1, /*setrpc=*/false, /*hold=*/false, 0);
    drv.present_to_resolve(1, 0x3000, kOpBranch);
    dut.dv_push = 1;
    dut.dv_push_warp = 1;
    dut.dv_push_other_pc = 0x3040;
    dut.dv_push_other_mask = 0x00FF00FFu;
    dut.dv_push_restore_mask = kFullMask;
    dut.eval();
    REQUIRE(dut.pn_valid == 1);
    REQUIRE(dut.pn_cause == kCauseNoRpc);
    drv.finish_resolve();
    dut.dv_push = 0;

    // Armed, and the branch itself does NOT clear it at issue -- it consumes it
    // at resolve. Same sequence, without the intervening instruction.
    drv.issue(1, /*setrpc=*/true, /*hold=*/false, kRpc);
    drv.issue(1, /*setrpc=*/false, /*hold=*/true, 0);   // the branch's own issue
    ref.issue(1, true, false, kRpc);
    ref.issue(1, false, true, 0);
    diverge(drv, dut, ref, 1, 0x3000, 0x3040, 0x00FF00FFu);

    REQUIRE(drv.mask(1) == ref.mask[1]);
    REQUIRE(drv.mask(1) == (kFullMask & ~0x00FF00FFu));
}

TEST_CASE("reconv_stack: §2.6 worked example 1 -- the compare chain",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 2;
    const uint32_t kJ1 = 0x4200;
    const uint32_t kJ2 = 0x4100;
    const uint32_t kTaken = 0xFFFF0000u;

    // SETRPC J1 ; b1 (divergent) -- one entry tagged rpc = J1.
    drv.issue(w, true, false, kJ1);
    ref.issue(w, true, false, kJ1);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x4000, 0x4080, kTaken);
    REQUIRE(drv.mask(w) == ref.mask[w]);

    // b2 is uniform, so it pushes nothing. The not-taken side reaches JOIN J2:
    // the top entry's rpc is J1 != J2 -> NO-OP.
    Reference::JoinResult got = resolve_join(drv, dut, w, kJ2);
    Reference::JoinResult exp = ref.join(w, kJ2);
    REQUIRE(got.outcome == kJnNop);
    REQUIRE(exp.outcome == kJnNop);
    REQUIRE(drv.mask(w) == ref.mask[w]);

    // Then JOIN J1: the top matches and its group is live -> SWITCH.
    got = resolve_join(drv, dut, w, kJ1);
    exp = ref.join(w, kJ1);
    REQUIRE(got.outcome == kJnSwitch);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(got.next_pc == exp.next_pc);
    REQUIRE(got.next_pc == 0x4080);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kTaken);

    // Those lanes run and reach JOIN J2 (no-op) then JOIN J1 again: the top is
    // now spent -> MERGE, restoring the full pre-b1 mask, and the stack empties.
    got = resolve_join(drv, dut, w, kJ2);
    exp = ref.join(w, kJ2);
    REQUIRE(got.outcome == kJnNop);
    REQUIRE(exp.outcome == kJnNop);

    got = resolve_join(drv, dut, w, kJ1);
    exp = ref.join(w, kJ1);
    REQUIRE(got.outcome == kJnMerge);
    REQUIRE(exp.outcome == kJnMerge);
    REQUIRE(got.drained == exp.drained);
    REQUIRE(got.drained == 1);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kFullMask);      // reconverged
    REQUIRE(ref.stack[w].empty());
}

TEST_CASE("reconv_stack: §2.6 worked example 3 -- the ragged loop",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 5;
    const uint32_t kJ = 0x5300;
    const uint32_t kExitA = 0x0000FFFFu;   // lanes leaving on iteration 1
    const uint32_t kExitB = 0x00FF0000u;   // ... on iteration 2

    // Two iterations diverge, both tagged with the same exit JOIN.
    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x5000, 0x5040, kExitA);

    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x5010, 0x5050, kExitB);
    REQUIRE(drv.mask(w) == ref.mask[w]);

    // Drain 1: the top is live -> SWITCH into iteration 2's parked group.
    Reference::JoinResult got = resolve_join(drv, dut, w, kJ);
    Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(got.outcome == kJnSwitch);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(got.next_pc == exp.next_pc);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kExitB);

    // Drain 2: THE MERGE-THEN-SWITCH. The top is spent, so it pops -- and the
    // entry underneath is live and carries the same rpc, so the same JOIN
    // switches into it. The functional model calls this JOIN_SWITCH, and this
    // is the case the two-deep flop cache exists to answer in one cycle.
    got = resolve_join(drv, dut, w, kJ);
    exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(got.outcome == kJnSwitch);
    REQUIRE(got.next_pc == exp.next_pc);
    REQUIRE(got.next_pc == 0x5040);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kExitA);
    REQUIRE(ref.stack[w].size() == 1);

    // Drain 3: the last entry is spent and nothing is under it -> MERGE, and
    // every lane has reconverged.
    got = resolve_join(drv, dut, w, kJ);
    exp = ref.join(w, kJ);
    REQUIRE(got.outcome == kJnMerge);
    REQUIRE(exp.outcome == kJnMerge);
    REQUIRE(got.drained == exp.drained);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kFullMask);
    REQUIRE(ref.stack[w].empty());
}

TEST_CASE("reconv_stack: a two-entry merge drains both and holds the shadow",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 6;
    const uint32_t kJ = 0x6400;

    // Diverge, switch into the parked group, then diverge again INSIDE it at
    // the same rpc. That is what stacks two spent entries under one JOIN.
    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x6000, 0x6040, 0xFFFF0000u);

    Reference::JoinResult got = resolve_join(drv, dut, w, kJ);
    Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(got.outcome == kJnSwitch);
    REQUIRE(exp.outcome == kJnSwitch);

    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x6050, 0x6090, 0xF0000000u);

    got = resolve_join(drv, dut, w, kJ);
    exp = ref.join(w, kJ);
    REQUIRE(got.outcome == kJnSwitch);
    REQUIRE(exp.outcome == kJnSwitch);

    // Now both entries are spent under the same rpc: one JOIN merges BOTH, and
    // reports the count alu_unit holds its shadow for.
    got = resolve_join(drv, dut, w, kJ);
    exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnMerge);
    REQUIRE(exp.drained == 2);
    REQUIRE(got.outcome == kJnMerge);
    REQUIRE(got.drained == 2);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kFullMask);
    REQUIRE(ref.stack[w].empty());
    // The walk has finished, so nothing is holding a shadow any more.
    REQUIRE(dut.rc_hold == 0);
}

TEST_CASE("reconv_stack: a deep drain holds the shadow, then clears it exactly once",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 4;
    const uint32_t kJ = 0x8400;

    // Build the same two-spent-entry stack as above.
    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x8000, 0x8040, 0xFFFF0000u);
    REQUIRE(resolve_join(drv, dut, w, kJ).outcome == kJnSwitch);
    ref.join(w, kJ);

    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0x8050, 0x8090, 0xF0000000u);
    REQUIRE(resolve_join(drv, dut, w, kJ).outcome == kJnSwitch);
    ref.join(w, kJ);

    // The two-entry merge, walked CYCLE BY CYCLE. The pair of shadow-clear
    // controls has to partition: `rc_hold` covers exactly the cycles with pops
    // still owed after them, and `rc_clear` pulses exactly once, on the last.
    //
    // The counterfactual this guards is a HANG, not a wrong value. A veto that
    // also covered the final cycle would swallow `alu_unit`'s own end-of-drain
    // clear, and on the drain-busy fallback -- where the ALU clears at the
    // resolve cycle and never returns -- a veto with no matching late clear
    // would swallow the only clear that warp ever gets. Either way the warp
    // stays in its branch shadow forever.
    drv.present_to_resolve(w, kJ, kOpJoin);
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnMerge);
    REQUIRE(dut.jn_drain_n == 2);

    // Resolve cycle: one pop still owed after it, so hold and do not clear.
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);
    REQUIRE(((dut.rc_clear >> w) & 1u) == 0u);
    // No OTHER warp is held by this warp's drain.
    REQUIRE(dut.rc_hold == (1u << w));

    drv.tick();
    drv.idle();
    dut.eval();

    // The final pop: nothing owed after it, so release and clear.
    REQUIRE(((dut.rc_hold >> w) & 1u) == 0u);
    REQUIRE(((dut.rc_clear >> w) & 1u) == 1u);

    drv.tick();
    drv.idle();
    dut.eval();

    // And the pulse is exactly one cycle wide.
    REQUIRE(dut.rc_hold == 0);
    REQUIRE(dut.rc_clear == 0);

    const Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnMerge);
    REQUIRE(exp.drained == 2);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kFullMask);
}

TEST_CASE("reconv_stack: a switch-ending final pop's redirect holds in its slot while the channel is claimed",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 3;
    const uint32_t kJ = 0x9400;

    const uint32_t live_pc =
        build_spent_run_over_live(drv, dut, ref, w, kJ, 0x9000, 2);

    // The deep JOIN: a two-entry merge whose walk ends at the live bottom
    // entry -- the D1 redirect. §4.2 carries one redirect per cycle end to
    // end, so while the ALU claims the channel the redirect must HOLD in its
    // slot: presenting it would collide with the ALU's own, and dropping it
    // would be a lost flush (the mask switches but the PC never does).
    drv.present_to_resolve(w, kJ, kOpJoin);
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnMerge);
    REQUIRE(dut.jn_drain_n == 2);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);

    drv.tick();   // the resolve edge commits the first pop; the walk begins
    drv.idle();

    // The ALU holds the channel for two cycles: the slot holds, the shadow
    // stays held, and nothing clears.
    for (int i = 0; i < 2; i++) {
        INFO("deferral cycle " << i);
        dut.rdr_busy = 1;
        dut.eval();
        REQUIRE(dut.rdr_valid == 0);
        REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);
        REQUIRE(dut.rc_clear == 0);
        drv.tick();
    }

    // The channel frees: the slot goes out, redirecting to the live entry's
    // resume PC, and releases the shadow -- exactly once.
    dut.rdr_busy = 0;
    dut.eval();
    REQUIRE(dut.rdr_valid == 1);
    REQUIRE(dut.rdr_warp == static_cast<uint32_t>(w));
    REQUIRE(dut.rdr_target == live_pc);
    REQUIRE(((dut.rc_clear >> w) & 1u) == 1u);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 0u);
    drv.tick();
    dut.eval();
    REQUIRE(dut.rdr_valid == 0);
    REQUIRE(dut.rc_hold == 0);
    REQUIRE(dut.rc_clear == 0);

    // The architectural end state is the reference's merge-then-switch.
    const Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(exp.next_pc == live_pc);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kMaskLive);
}

TEST_CASE("reconv_stack: two concurrent walks serialize their final switches on the grant",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    // Warp A's walk is one cycle longer than warp B's and starts one cycle
    // earlier, so both final pops land on the SAME cycle -- two switch-ending
    // walks wanting the one redirect channel at once. Reachable whenever a
    // second deep JOIN resolves into alu_unit's drain-busy fallback (ledger
    // D3); an unarbitrated output would silently drop one warp's redirect,
    // switching its mask while its PC stays on the fall-through path.
    const int wa = 2;
    const int wb = 5;
    const uint32_t kJa = 0xA400;
    const uint32_t kJb = 0xB400;

    const uint32_t live_a =
        build_spent_run_over_live(drv, dut, ref, wa, kJa, 0xA000, 3);
    const uint32_t live_b =
        build_spent_run_over_live(drv, dut, ref, wb, kJb, 0xB000, 2);

    // Pipeline the two deep JOINs one cycle apart: A resolves first (run 3 =
    // a resolve pop + 2 walk cycles), B one cycle later (run 2 = a resolve
    // pop + 1 walk cycle).
    drv.present(wa, kJa, kOpJoin);
    drv.present(wb, kJb, kOpJoin);
    drv.tick();
    dut.eval();
    // A's resolve cycle.
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnMerge);
    REQUIRE(dut.jn_drain_n == 3);
    REQUIRE(dut.rc_hold == (1u << wa));

    drv.tick();
    dut.eval();
    // B's resolve cycle; A's first walk cycle.
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnMerge);
    REQUIRE(dut.jn_drain_n == 2);
    REQUIRE(dut.rc_hold == ((1u << wa) | (1u << wb)));
    REQUIRE(dut.rdr_valid == 0);

    drv.tick();
    dut.eval();
    // THE COLLISION CYCLE: both walks stand at their final, switch-ending
    // pop. Both pops complete -- the redirect each owes lands in its warp's
    // slot -- and nothing presents yet: the walk's redirect is REGISTERED
    // (ledger D1), one cycle behind the pop, with both shadows held.
    REQUIRE(dut.rdr_valid == 0);
    REQUIRE(dut.rc_clear == 0);
    REQUIRE(dut.rc_hold == ((1u << wa) | (1u << wb)));

    drv.tick();
    dut.eval();
    // The slots present lowest index first: exactly one goes out, the other
    // holds, shadow included.
    REQUIRE(dut.rdr_valid == 1);
    REQUIRE(dut.rdr_warp == static_cast<uint32_t>(wa));
    REQUIRE(dut.rdr_target == live_a);
    REQUIRE(dut.rc_clear == (1u << wa));
    REQUIRE(dut.rc_hold == (1u << wb));

    drv.tick();
    dut.eval();
    // The held slot goes out one cycle later, alone on the channel.
    REQUIRE(dut.rdr_valid == 1);
    REQUIRE(dut.rdr_warp == static_cast<uint32_t>(wb));
    REQUIRE(dut.rdr_target == live_b);
    REQUIRE(dut.rc_clear == (1u << wb));
    REQUIRE(dut.rc_hold == 0);

    drv.tick();
    dut.eval();
    REQUIRE(dut.rdr_valid == 0);
    REQUIRE(dut.rc_hold == 0);
    REQUIRE(dut.rc_clear == 0);

    // Both warps end at the reference's merge-then-switch state.
    Reference::JoinResult exp = ref.join(wa, kJa);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(exp.next_pc == live_a);
    exp = ref.join(wb, kJb);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(exp.next_pc == live_b);
    REQUIRE(drv.mask(wa) == ref.mask[wa]);
    REQUIRE(drv.mask(wb) == ref.mask[wb]);
    REQUIRE(drv.mask(wa) == kMaskLive);
    REQUIRE(drv.mask(wb) == kMaskLive);
}

TEST_CASE("reconv_stack: warps are independent under interleaved traffic",
          "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;
    Rng rng(seed());

    // Each warp gets its own reconvergence address, so a warp reading another
    // warp's stack would show up as an outcome mismatch rather than silently
    // agreeing.
    const uint32_t base_j[kNumWarps] = {0x7100, 0x7200, 0x7300, 0x7400,
                                        0x7500, 0x7600, 0x7700, 0x7800};

    for (int round = 0; round < 24; round++) {
        const int w = static_cast<int>(rng.next() % kNumWarps);
        const bool do_join = (rng.next() % 3u) == 0u;

        if (do_join || ref.mask[w] == 0) {
            const Reference::JoinResult got =
                resolve_join(drv, dut, w, base_j[w]);
            const Reference::JoinResult exp = ref.join(w, base_j[w]);
            INFO("round " << round << " warp " << w << " JOIN");
            REQUIRE(got.outcome == exp.outcome);
            if (exp.outcome == kJnSwitch) {
                REQUIRE(got.next_pc == exp.next_pc);
            } else if (exp.outcome == kJnMerge) {
                REQUIRE(got.drained == exp.drained);
            }
        } else {
            // A divergent branch needs a taken mask that is a proper non-empty
            // subset of the active mask, or the branch would be uniform.
            const uint32_t live = ref.mask[w];
            uint32_t taken = live & rng.next();
            if (taken == 0 || taken == live) {
                // Split off the lowest active lane.
                taken = live & (~live + 1u);
            }
            if (taken == live) continue;   // a single active lane cannot split

            drv.issue(w, true, false, base_j[w]);
            ref.issue(w, true, false, base_j[w]);
            drv.issue(w, false, true, 0);
            ref.issue(w, false, true, 0);
            diverge(drv, dut, ref, w, 0x7000 + round * 4, 0x7040 + round * 4,
                    taken);
            INFO("round " << round << " warp " << w << " DIVERGE");
            REQUIRE(dut.pn_valid == 0);
        }

        for (int x = 0; x < kNumWarps; x++) {
            INFO("round " << round << " mask of warp " << x);
            REQUIRE(drv.mask(x) == ref.mask[x]);
        }
    }
}

TEST_CASE("reconv_stack: a JOIN first presented on a FROZEN cycle fires once, "
          "and its frozen re-presentation fires nothing", "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 2;
    const uint32_t kJ = 0xC400;
    const uint32_t kOtherPc = 0xC080;
    const uint32_t kTaken = 0xFFFF0000u;

    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0xC000, kOtherPc, kTaken);

    // The JOIN reaches EX3 on an unfrozen edge -- the shadow ranks advance on
    // no other kind -- and the arbiter's registered stall stands high for THAT
    // cycle: `wb_stall_q` = 1 with `was_frozen_q` = 0, which is a FIRST
    // presentation on a frozen cycle. §2.6's state update fires on it.
    drv.present_to_resolve(w, kJ, kOpJoin);
    drv.freeze(true);
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnSwitch);
    REQUIRE(dut.jn_next_pc == kOtherPc);
    REQUIRE(dut.rc_hold == 0);
    REQUIRE(dut.rdr_valid == 0);

    drv.tick();                 // the frozen edge: the switch commits ...
    const Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kTaken);

    // ... and the shadow pipe held, so the same JOIN stands at EX3 again.
    // `jn_valid` still stands -- holding the answer is the whole of the ALU's
    // contract here -- but nothing may fire: the top is SPENT now, so a second
    // fire would pop it and lose the entry outright. The answer FIELDS on this
    // cycle are recomputed from post-update flops and mean nothing (the module
    // header says so, and no consumer may read them), so they are deliberately
    // not asserted.
    drv.freeze(false);
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.rc_hold == 0);
    REQUIRE(dut.rdr_valid == 0);
    drv.tick();
    REQUIRE(drv.mask(w) == kTaken);        // unmoved by the re-presentation

    drv.idle();
    for (int i = 0; i < 4; i++) drv.tick();
    REQUIRE(dut.jn_valid == 0);
    REQUIRE(drv.mask(w) == kTaken);

    // The entry is still on the stack, spent: the NEXT JOIN merges it and the
    // warp reconverges. Had the re-presentation fired, this JOIN would meet an
    // empty stack, answer NOP, and leave the mask stuck at the parked group's.
    const Reference::JoinResult got = resolve_join(drv, dut, w, kJ);
    const Reference::JoinResult exp2 = ref.join(w, kJ);
    REQUIRE(exp2.outcome == kJnMerge);
    REQUIRE(got.outcome == kJnMerge);
    REQUIRE(got.drained == exp2.drained);
    REQUIRE(got.drained == 1);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kFullMask);
}

TEST_CASE("reconv_stack: the shadow pipe holds across a two-cycle freeze -- a "
          "resolve is delayed, never swallowed", "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 7;
    const uint32_t kJ = 0xD400;
    const uint32_t kOtherPc = 0xD080;
    const uint32_t kTaken = 0x0F0F0F0Fu;

    drv.issue(w, true, false, kJ);
    ref.issue(w, true, false, kJ);
    drv.issue(w, false, true, 0);
    ref.issue(w, false, true, 0);
    diverge(drv, dut, ref, w, 0xD000, kOtherPc, kTaken);

    // The JOIN enters rank s0 and then the domain freezes for two cycles. The
    // ranks are gated on `wb_stall_q`, so EX3 must arrive exactly two cycles
    // LATER than it otherwise would; an ungated pipe delivers `jn_valid` on
    // the thaw cycle instead, which is what the negative checks below pin.
    drv.present(w, kJ, kOpJoin);
    drv.freeze(true);
    for (int i = 0; i < 2; i++) {
        INFO("frozen cycle " << i);
        REQUIRE(dut.jn_valid == 0);
        drv.tick();
    }
    drv.freeze(false);
    REQUIRE(dut.jn_valid == 0);      // still only s0: the pipe held
    drv.tick();                      // s1
    REQUIRE(dut.jn_valid == 0);
    drv.tick();                      // s2 -- the resolve cycle starts here

    // The edge that loaded s2 was unfrozen by construction, so this first
    // presentation sees `was_frozen_q` low and fires. The payload ranks are
    // gated by the same enable as the valids, so a correct answer here is also
    // the check that the warp and PC survived the hold.
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnSwitch);
    REQUIRE(dut.jn_next_pc == kOtherPc);
    drv.tick();

    const Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kTaken);

    // No other warp moved while this one was held.
    for (int x = 0; x < kNumWarps; x++) {
        if (x == w) continue;
        INFO("warp " << x);
        REQUIRE(drv.mask(x) == kFullMask);
    }
}

TEST_CASE("reconv_stack: a walk's final-pop redirect fires once when the cycle "
          "after it is frozen", "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 1;
    const uint32_t kJ = 0xE400;

    const uint32_t live_pc =
        build_spent_run_over_live(drv, dut, ref, w, kJ, 0xE000, 2);

    // A run-2 deep JOIN: the resolve cycle takes the first pop and the walk
    // takes the second, which lands on the live bottom entry and is therefore
    // the ledger-D1 redirect. The redirect is a one-cycle transient on a
    // channel §4.2 carries one of per cycle, so "fires once" is a correctness
    // property, not a tidiness one -- a second assertion is a second buffer
    // flush and PC write for a pop that already happened.
    drv.present_to_resolve(w, kJ, kOpJoin);
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnMerge);
    REQUIRE(dut.jn_drain_n == 2);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);

    drv.tick();
    drv.idle();
    dut.eval();

    // The final pop, unfrozen: it completes, the redirect it owes lands in
    // the warp's slot (ledger D1: registered, one cycle behind the pop), and
    // the shadow stays held for it.
    REQUIRE(dut.rdr_valid == 0);
    REQUIRE(dut.rc_clear == 0);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);

    drv.tick();

    // The freeze arrives on the very next cycle -- the arbiter's stall is
    // registered, so a collision on the pop's own cycle freezes THIS one. The
    // front end is not in the freeze domain and the ALU is not claiming, so
    // the slot goes out regardless, and the shadow is released with it.
    drv.freeze(true);
    REQUIRE(dut.rdr_valid == 1);
    REQUIRE(dut.rdr_warp == static_cast<uint32_t>(w));
    REQUIRE(dut.rdr_target == live_pc);
    REQUIRE(dut.rc_clear == (1u << w));
    REQUIRE(((dut.rc_hold >> w) & 1u) == 0u);
    REQUIRE(drv.mask(w) == kMaskLive);
    drv.tick();

    // The walk is over and the slot is empty: nothing may re-assert, and the
    // state may not move again, frozen or thawed.
    for (int i = 0; i < 2; i++) {
        INFO("frozen cycle after the redirect: " << i);
        REQUIRE(dut.rdr_valid == 0);
        REQUIRE(dut.rc_clear == 0);
        REQUIRE(dut.rc_hold == 0);
        REQUIRE(drv.mask(w) == kMaskLive);
        drv.tick();
    }
    drv.freeze(false);
    for (int i = 0; i < 3; i++) {
        INFO("thawed cycle after the redirect: " << i);
        REQUIRE(dut.rdr_valid == 0);
        REQUIRE(dut.rc_clear == 0);
        REQUIRE(dut.rc_hold == 0);
        drv.tick();
    }

    const Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(exp.next_pc == live_pc);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kMaskLive);
}

TEST_CASE("reconv_stack: a walk pop deferred by a freeze resumes on the thaw, "
          "with no pop lost and none repeated", "[reconv_stack]") {
    Vreconv_stack dut;
    Driver drv(dut);
    drv.launch(0xFF);
    Reference ref;

    const int w = 4;
    const uint32_t kJ = 0xF400;

    // A run-3 stack: the resolve cycle pops once and the walk owes two more,
    // so the freeze can land BETWEEN two walk cycles -- the placement that
    // separates "the pop was deferred" from "the walk never started".
    const uint32_t live_pc =
        build_spent_run_over_live(drv, dut, ref, w, kJ, 0xF000, 3);

    drv.present_to_resolve(w, kJ, kOpJoin);
    REQUIRE(dut.jn_valid == 1);
    REQUIRE(dut.jn_outcome == kJnMerge);
    REQUIRE(dut.jn_drain_n == 3);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);

    drv.tick();            // the resolve cycle's own pop
    drv.idle();
    dut.eval();

    // Walk cycle 1: an intermediate pop -- no redirect wanted, shadow held.
    REQUIRE(dut.rdr_valid == 0);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);
    REQUIRE(dut.rc_clear == 0);
    drv.tick();

    // The freeze. The walk now stands at its FINAL, switch-ending pop with the
    // redirect channel free -- everything the pop needs except an unfrozen
    // edge. The walk advance is gated in lockstep with alu_unit's drain
    // counter, so the pop must not happen and the redirect must not fire; the
    // shadow stays vetoed because the drain is still owed.
    drv.freeze(true);
    for (int i = 0; i < 2; i++) {
        INFO("frozen walk cycle " << i);
        REQUIRE(dut.rdr_valid == 0);
        REQUIRE(dut.rc_clear == 0);
        REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);
        drv.tick();
    }

    // The thaw: the deferred pop resumes, once. Its redirect is registered
    // (ledger D1): the slot loads on the pop and presents the cycle after,
    // with the shadow held across the gap.
    drv.freeze(false);
    REQUIRE(dut.rdr_valid == 0);
    REQUIRE(dut.rc_clear == 0);
    REQUIRE(((dut.rc_hold >> w) & 1u) == 1u);
    drv.tick();
    REQUIRE(dut.rdr_valid == 1);
    REQUIRE(dut.rdr_warp == static_cast<uint32_t>(w));
    REQUIRE(dut.rdr_target == live_pc);
    REQUIRE(dut.rc_clear == (1u << w));
    REQUIRE(((dut.rc_hold >> w) & 1u) == 0u);
    drv.tick();

    for (int i = 0; i < 3; i++) {
        INFO("cycle after the thawed pop: " << i);
        REQUIRE(dut.rdr_valid == 0);
        REQUIRE(dut.rc_clear == 0);
        REQUIRE(dut.rc_hold == 0);
        drv.tick();
    }

    // The architectural end state is the reference's merge-then-switch and
    // nothing deeper: a repeated pop would have taken the live bottom entry
    // too and left the mask on ITS restore value.
    const Reference::JoinResult exp = ref.join(w, kJ);
    REQUIRE(exp.outcome == kJnSwitch);
    REQUIRE(exp.next_pc == live_pc);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kMaskLive);

    // And the stack really is one spent entry deep: the next JOIN at the same
    // address merges exactly one and reconverges the warp.
    const Reference::JoinResult got = resolve_join(drv, dut, w, kJ);
    const Reference::JoinResult exp2 = ref.join(w, kJ);
    REQUIRE(exp2.outcome == kJnMerge);
    REQUIRE(got.outcome == kJnMerge);
    REQUIRE(got.drained == exp2.drained);
    REQUIRE(got.drained == 1);
    REQUIRE(drv.mask(w) == ref.mask[w]);
    REQUIRE(drv.mask(w) == kFullMask);
}
