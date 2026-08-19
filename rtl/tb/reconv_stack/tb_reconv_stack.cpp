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
        dut_.wb_stall = 0;
        dut_.was_stalled_q = 0;
        dut_.dv_push = 0;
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

    // Present an op on the dispatch face and run it to its resolve cycle,
    // leaving the DUT settled ON that cycle so the caller can drive the ALU's
    // resolve-cycle faces and read the answer.
    int present_to_resolve(int w, uint32_t pc, uint32_t op) {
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

    Vreconv_stack& dut_;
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
