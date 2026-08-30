// Closed-loop smoke TB for issue_cluster (P44) — the first DUT in the tree in
// which instructions ISSUE, COLLECT OPERANDS, EXECUTE, ARBITRATE, WRITE BACK
// and CLEAR THEIR OWN PENDING BITS with no modeled scheduler, no modeled
// arbiter and no modeled register image anywhere in the loop. The TB is only
// the front end (a per-warp instruction-buffer model), the un-composed units'
// faces, and a functional reference for what each program should compute.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule — the issue pair is in
// its exploration window, so the directed L1 + SVA ladder is owed at settle).
//
// EVERY EXPECTATION IS HAND-DERIVED FROM THE SPEC — §4.3's issue bookkeeping
// and gate order, §4.4's one-cycle gather, §4.6's divide occupancy and
// opportunistic drain, §4.7's offset table / priority lattice / writeback
// stall, §4.9's barrier, §6.5's ECALL retirement and §8's set-clear timing —
// never from reading the DUT's logic and never from the C++ simulator. The
// cycle arithmetic is written out at each arm so a reader can re-derive it
// from the spec text alone.
//
// THE STANDING INVARIANT (the reason this DUT exists). §4.7's central arbiter
// input contract — AT MOST ONE DUE WRITEBACK presents on any cycle, one fixed
// client valid or the divide due — has been a TB-legality obligation in every
// earlier composition, because no mechanical gate could see a scheduler-bitmap
// violation until the scheduler existed. `check_one_due()` runs it as a live
// assertion on EVERY cycle of EVERY scenario below, against the real §4.3
// bitmap, and each scenario asserts how many cycles it covered.
//
// THE REFERENCE REGISTER IMAGE. `regs_[warp][lane][reg]` is updated when the
// arbiter's `cmt_*` pulse names a program destination — one cycle after the
// GPRF write it describes — and every DISPATCH PRESENTATION's operand vectors
// are checked against it, which is the continuous register-image equality
// check through the real read path. Applying the write at COMMIT rather than
// at issue is what makes the check exact under WAR: a later op that overwrites
// a source cannot disturb an earlier reader's expected operands, and §8's
// pending discipline guarantees no reader can issue between a writer's commit
// and this update.
//
// THE ISSUE STAGE IS PIPELINED IN THREE RANKS (§4.3). A face presented during
// cycle N is EVALUATED that cycle (ELIG), a warp is SELECTED out of the
// resulting verdict pair at N+1 — the cycle its buffer pops — and that
// selection ACTS at N+2 (the scoreboard set, the bitmap reservation, the
// countdown arming), standing on the issue face at N+3. Two consequences run
// through every arm below:
//
//   - EVERY §4.7 OFFSET IS MEASURED FROM THE ELIG CYCLE, one BEFORE the pop the
//     TB observes. The offsets are therefore the spec's table plus the two
//     extra registered edges the three-rank stage adds (§4.7 derives its table
//     against three): ALU 8, MULTIPLY 15, SFU 28, DIVIDE 279. Absolute
//     schedules are unchanged — the anchor moved back by one and every offset
//     grew by one — which is why the modeled fixed units below still present
//     at `pop + offset - 1`.
//   - A FACE PLACED AT N IS SELECTABLE AT N+1, NOT AT N. Every arm that enables
//     a warp and expects a decision runs that evaluation cycle first.
//
// The ACT rank is still exactly one cycle after the pop, so the TB carries the
// same one-entry in-flight record the stage does (see `InFlight`) and the
// continuous set-face and pending-plane checks are unchanged.
//
// THE FREEZE IS REGISTERED, AND REPLICATED (§4.7). The stall EQUATION is
// combinational over the arbiter's client faces — an LDST-typed source takes
// the port while a due reserved-slot writeback must hold — and the arbiter
// REGISTERS it into a bank of identical replicas. The freeze domain therefore
// holds its state on the cycle AFTER the equation stands, which is the cycle
// `wb_stall_q` names; `was_frozen_q` is one rank behind that again, and is the
// dedup key for the once-per-presentation consumers. Three consequences run
// through every arm below, and all three are running invariants:
//
//   - EVERY BIT OF THE BANK CARRIES THE SAME VALUE, EVERY CYCLE. A consumer
//     that took a re-registered copy instead of an index of the bank would lag
//     two cycles and outlive the depth the skid rank is sized for.
//   - A DISPATCH POP MAY COINCIDE WITH THE ARBITRATION CYCLE. The cycle the
//     equation stands is still a running cycle for the whole domain; nothing
//     pops only on the FROZEN cycles that follow it. A TB that forbade a pop
//     on the equation's own cycle would pass against a DUT that consumed the
//     stall combinationally.
//   - EACH FIXED UNIT EXPORTS ONE SELECTED FACE. A unit presents its skid
//     rank while the freeze is high and its result rank while it is low, so
//     `fx_valid` — the cluster's packed export — IS the selected set. §4.7's
//     ≤1-due invariant is a property of that set, and a valid fixed face may
//     coincide with a due divide only while the freeze is high.
//
// THE TWO UN-COMPOSED FIXED CLIENTS SELECT LIKE THE REAL ONES. Behind
// `mul_fx_*`/`sfu_fx_*` the models below keep both ranks — a result rank
// overwritten on every unfrozen edge (the overwrite IS the consume) and a skid
// rank copying it on the same edge, so an entry an LDST preempted during the
// stall's one cycle of lag is held rather than discarded — and drive whichever
// of the two the freeze selects onto the single face. The models advance on
// that edge and NEVER on `fx_take` (which no unit consumes), and the TB
// asserts the consequence directly: every modeled result wins the port exactly
// once, in issue order, from one rank or the other.
//
// THE HEAD FACE IS TWO ENTRIES DEEP (spec §4.2/§4.3): hd0 is the warp's next
// instruction and hd1 the one behind it, and ONE POP ADVANCES THE PAIR BY ONE.
// The front-end model below presents `prog[pc]` and `prog[pc + 1]`, which
// satisfies that obligation by construction, and every cycle asserts it
// (`issue_tb::check_advance`) so a scenario that hides a warp's head out from
// under a pop is reported as a TB bug rather than silently feeding the DUT an
// entry no producer could have presented.
//
// Hazards guarded as counterfactuals: a bitmap that let a divide's 278-slot
// and a later ALU's 7-slot both stand would put two due writebacks on an
// arbiter with no fairness mechanism to resolve them; a scoreboard clear that
// arrived a cycle early would let a RAW reader issue before its operand was
// committed; a barrier release that ran on a stalled cycle would release warps
// whose issue the same stall froze; an ECALL whose retirement never reached
// the scheduler would leave a finished warp in the barrier release count
// forever.
//
// PERFORMANCE NOTE ON THE HOT CHECKS. The per-cycle invariants report through
// `FAIL` on mismatch rather than a passing `CHECK` per comparison: a 2,500
// cycle sweep would otherwise spend its time in Catch2 bookkeeping, and the
// first divergence is what matters (cycle + signal, the replay harness's
// idiom). The cycle counters below are what each scenario asserts instead.
#include "catch.hpp"

#include "Vissue_cluster.h"
#include "verilated.h"

#include "dispatch_tb_common.h"
#include "issue_tb_common.h"

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <initializer_list>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Rng;
using dispatch_tb::Unit;

// The issue-side helpers (entry packing, per-class entry constructors, the
// diagnostic codes) are shared with the P43 pair's TB.
using namespace issue_tb;

namespace {

constexpr int kLanes = dispatch_tb::kLanes;
constexpr int kNumRegs = dispatch_tb::kNumRegs;

// DEST_W (dispatch_pkg): the width of one warp's slot in the per-warp
// destination-register bus the §8 set face carries.
constexpr uint32_t kDestW = 5;

// ---- observation shim over the Verilated cluster ---------------------------
// The node publishes §8's set face per warp — `sb_set_oh[w]` armed, with warp
// w's destination in its own slot of `sb_set_reg_w` — because that is the
// shape the scheduler produces and the scoreboard consumes. The checks below
// read the face in (enable, warp, register) form, which is derived here off
// every `eval()` so a check reads the settled cycle's value.
struct ClusterDut : Vissue_cluster {
    uint32_t sb_set_en = 0;
    uint32_t sb_set_warp = 0;
    uint32_t sb_set_reg = 0;

    void eval() {
        Vissue_cluster::eval();
        sb_set_en = 0;
        sb_set_warp = 0;
        sb_set_reg = 0;
        for (uint32_t w = 0; w < static_cast<uint32_t>(kNumWarps); w++) {
            if (((sb_set_oh >> w) & 1u) != 0u) {
                sb_set_en = 1;
                sb_set_warp = w;
                sb_set_reg = static_cast<uint32_t>(
                    (sb_set_reg_w >> (kDestW * w)) & 0x1Fu);
            }
        }
    }
};

// ---- §4.7 issue→writeback offsets (issue_pkg's, restated) ------------------
// Measured from the ELIG cycle, which is `kEligLead` cycles before the pop the
// TB observes.
constexpr int kOffMul = 15;
constexpr int kOffSfu = 28;
constexpr int kOffDiv = 279;
constexpr int kOffAlu = 8;
constexpr int kEligLead = 1;

// `issue_cluster`'s stall-replica bank width (its STALL_REPL default, which is
// the composition's freeze-consumer count). Every bit is one flop's replica of
// the same equation, so the whole bank is 0 or all-ones on every cycle.
constexpr int kStallRepl = 17;

// ---- unit-local op encodings (dispatch_pkg's, restated) --------------------
// ALU: op[9:8] = class (0 = ARITH), op[4] = second source is imm, op[3:0] =
// the arith function.
constexpr uint32_t kAluAdd = 0;    // ARITH, ADD, rs2 as the second source
constexpr uint32_t kAluAnd = 4;    // ARITH, AND
constexpr uint32_t kAluLui = 10;   // ARITH, LUI: result = imm
constexpr uint32_t kMulLow = 0;    // MUL: the low product word
constexpr uint32_t kDivU = 1;      // DIVU: unsigned quotient

// The synthetic LDST-typed writeback traffic targets registers no program
// reads, so it can never collide with a program read at one GPRF address
// (§7's input contract) and never enters the reference image.
constexpr uint32_t kGatherDest = 24;
constexpr uint32_t kSmemDest = 25;
constexpr uint32_t kFirstSyntheticReg = 16;

struct Packet {
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data;
};

// One result on its way to a TB-modeled unit's writeback face.
struct Armed {
    int at = 0;          // non-frozen cycles until it matures into `fx`
    Packet p;
    uint64_t id = 0;     // issue order, for the in-order drain check
};

// A TB-modeled fixed-latency unit standing in for one that is NOT composed
// here (MULTIPLY, SFU). Results present on the arbiter's fixed client face at
// EXACTLY the slot their issue reserved (§4.3's binding bitmap) — the
// legality obligation any driver of those faces owes. The queue holds more
// than one because a unit's issue spacing is shorter than its writeback
// offset (MULTIPLY: spacing 8, offset 15), so two results can be in flight;
// their slots are distinct and ordered, so the head is always the earliest.
//
// TWO RANKS BEHIND ONE FACE (§4.7). `fx` is the result rank, written at the
// unfrozen edge the result matures on and overwritten at the next unfrozen
// edge — the overwrite is the consume. `fxs` is the skid rank, copying `fx` on
// every unfrozen edge (valid unconditionally, payload under the result rank's
// valid), so it holds exactly what the overwrite would have discarded during
// the stall's one cycle of lag. The unit presents ONE of them on its face —
// the skid while frozen, the result rank while not. Neither rank moves on a
// grant: `fx_take` is observability, and a unit that advanced on it would need
// a take pin the spec does not give it.
struct FixedModel {
    std::deque<Armed> q;
    bool fx_valid = false;
    Armed fx;
    bool fx_taken = false;
    bool fxs_valid = false;
    Armed fxs;
    bool fxs_taken = false;
    uint64_t armed_total = 0;    // ids handed out
    uint64_t last_drained = 0;   // id of the last result granted the port
    uint64_t drains = 0;
};

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0x15C0DEu;
}

// What one cycle of the machine did, as the TB observed it DURING that cycle
// (`step()` leaves the DUT one edge on, so directed expectations read this).
struct Obs {
    bool popped = false;
    int pop_warp = -1;
    bool frozen = false;      // wb_stall_q — the domain holds this cycle
    bool eq = false;          // the stall equation stood this cycle
    uint32_t wb_stall_q = 0;
    bool was_frozen_q = false;
    uint32_t fx_valid = 0;
    uint32_t fx_take = 0;
    bool dv_take = false;
};

// The issue stage is pipelined decide -> act (§4.3): a warp's buffer pops on
// the cycle it is DECIDED, and that decision's scoreboard set — and every
// other act-rank effect — stands one cycle later. The TB therefore carries the
// same one-entry record the stage does, so it can check the set face against
// the decision it actually belongs to. A frozen cycle acts on nothing and
// HOLDS the record, which is what makes the effect land exactly once however
// long the stall runs.
struct InFlight {
    bool valid = false;
    int warp = -1;
    Entry e;
};

// The three §8 pending bits that ride beside one entry, out of a warp's
// pending word: `instr_buffer`'s face packing (issue_pkg's IB_PEND_* field
// order), which the TB stands in for here.
uint32_t pend_bits(uint32_t word, const Entry& e) {
    return (((word >> e.rs1) & 1u) << 0) | (((word >> e.rs2) & 1u) << 1) |
           (((word >> e.rd) & 1u) << 2);
}

class Cluster {
public:
    ClusterDut d;
    Rng rng;

    // ---- the front end this TB stands in for (D4) --------------------------
    // Two entries deep per warp: hd0 = prog[pc], hd1 = prog[pc + 1]. A pop
    // advances `pc` by one, so hd1 of the popping cycle really is hd0 of the
    // next — the producer contract, satisfied by construction and asserted
    // every cycle.
    std::vector<Entry> prog[kNumWarps];
    size_t pc[kNumWarps] = {};
    bool head_en[kNumWarps] = {};
    uint32_t warp_mask[kNumWarps] = {};
    issue_tb::Face face;
    issue_tb::Face prev_face;
    uint32_t prev_pop = 0;
    bool have_prev = false;

    // ---- the functional reference -----------------------------------------
    uint32_t regs_[kNumWarps][kLanes][kNumRegs] = {};
    bool pend_ref[kNumWarps][kNumRegs] = {};
    // The §8 scoreboard, mirrored a second time in the shape the INSTRUCTION
    // BUFFER keeps it. The buffer is not composed here, so the TB stands in
    // for it and drives `hd*_pend_q` with exactly the value it would present:
    // `pending(N-1) & ~clr(N-1)` at each entry's three register fields
    // (`instr_buffer.sv`'s contract). The mirror takes its sets from the
    // cluster's own observed `sb_set_*` face and its clears from its observed
    // `cmt_*` pulse, one cycle apart — the set that lands at the N-1 -> N edge
    // is deliberately left out, because the scheduler's own `set_prev`
    // register is what supplies it.
    uint32_t sb_mirror[kNumWarps] = {};  // pending(N) at the head of cycle N
    uint32_t sb_masked[kNumWarps] = {};  // pending(N-1) & ~clr(N-1)
    std::deque<Packet> wbq[kNumWarps][kNumRegs];
    // The decision sitting in the issue stage's ACT rank (see InFlight).
    InFlight in_flight;
    uint64_t sets = 0;
    uint64_t clears = 0;

    // ---- the un-composed fixed units (index 0 = MUL, 1 = SFU) -------------
    FixedModel fixed[2];
    bool model_fixed = false;

    // ---- synthetic LDST-typed clients (freeze-exempt, §4.7) ---------------
    bool gather_force = false;      // directed: hold the gather face valid
    bool auto_ldst = false;         // randomized gather / SMEM traffic
    bool gather_present = false;
    Packet gather_pkt;
    int gather_delay = 0;
    bool smem_present = false;
    Packet smem_pkt;
    int smem_delay = 0;

    // ---- the registered-freeze prediction (§4.7) ---------------------------
    // The equation observed on the previous cycle is this cycle's freeze, and
    // the previous cycle's freeze is this cycle's `was_frozen_q`.
    bool prev_stall_eq = false;
    bool prev_frozen = false;

    // ---- statistics --------------------------------------------------------
    uint64_t cycle = 0;
    uint64_t due_checked = 0;       // cycles the ≤1-due invariant covered
    uint64_t frozen_cycles = 0;
    uint64_t arb_cycles = 0;        // cycles the equation stood
    uint64_t arb_cycle_pops = 0;    // pops that coincided with one
    uint64_t skid_drains = 0;       // modeled results drained from the skid
    uint64_t alu_skid_drains = 0;   // the composed ALU's, likewise
    uint64_t issue_count = 0;
    uint64_t issues_per_warp[kNumWarps] = {};
    uint64_t dispatch_checks = 0;

    explicit Cluster(uint32_t seed) : rng(seed) {
        for (int w = 0; w < kNumWarps; w++) {
            head_en[w] = true;
            warp_mask[w] = 0xFFFFFFFFu;
        }
        zero_inputs();
        reset();
    }

    void tick() {
        d.clk = 0;
        d.eval();
        d.clk = 1;
        d.eval();
    }

    void zero_inputs() {
        d.hd0_valid_q = 0;
        d.hd1_valid_q = 0;
        d.hd0_pend_q = 0;
        d.hd1_pend_q = 0;
        for (int i = 0; i < kEntWords; i++) {
            d.hd0_entry_q[i] = 0;
            d.hd1_entry_q[i] = 0;
        }
        for (int w = 0; w < kNumWarps; w++) d.mask_q[w] = 0xFFFFFFFFu;
        d.rdz_clear = 0;
        d.panic_issue_inhibit = 0;
        d.fl_flush = 0;
        d.ten_size_q = 0;
        d.ten_pushes_q = 0;
        d.cp_size_q = 0;
        d.cp_pushes_q = 0;
        d.cp_full_q = 0;
        d.st_fifo_count_q = 0;
        d.st_fifo_pushes_q = 0;
        d.sm_fifo_size_q = 0;
        d.sm_completions_q = 0;
        d.sm_store_path_quiescent_q = 1;
        d.par_conflict = 0;
        d.tcomp_valid = 0;
        d.tcomp_warp = 0;
        d.ccomp_valid_q = 0;
        d.ccomp_warp_q = 0;
        d.gdec_valid = 0;
        d.gdec_warp = 0;
        d.gxd_valid_q = 0;
        d.gxd_warp_q = 0;
        d.eret_valid_q = 0;
        d.eret_warp_q = 0;
        d.jn_valid = 0;
        d.jn_outcome = 0;
        d.jn_next_pc = 0;
        d.jn_drain_n = 0;
        for (int i = 0; i < kLanes; i++) d.tm_row[i] = 0;
        d.wbr_valid_q = 0;
        d.wbr_warp_q = 0;
        d.wbr_dest_q = 0;
        d.wbr_mask_q = 0;
        for (int i = 0; i < kLanes; i++) d.wbr_data_q[i] = 0;
        d.swb_valid_q = 0;
        d.swb_warp_q = 0;
        d.swb_dest_q = 0;
        for (int i = 0; i < kLanes; i++) d.swb_data_q[i] = 0;
        d.mul_fx_valid = 0;
        d.mul_fx_warp = 0;
        d.mul_fx_dest = 0;
        d.mul_fx_mask = 0;
        for (int i = 0; i < kLanes; i++) d.mul_fx_data[i] = 0;
        d.sfu_fx_valid = 0;
        d.sfu_fx_warp = 0;
        d.sfu_fx_dest = 0;
        d.sfu_fx_mask = 0;
        for (int i = 0; i < kLanes; i++) d.sfu_fx_data[i] = 0;
        d.sm_id = 0;
        d.num_sms = 1;
    }

    void reset() {
        d.rst_n = 0;
        tick();
        tick();
        d.rst_n = 1;
        d.eval();
    }

    // ---- front-end control -------------------------------------------------
    void enable_only(std::initializer_list<int> warps) {
        for (int w = 0; w < kNumWarps; w++) head_en[w] = false;
        for (int w : warps) head_en[w] = true;
    }

    bool head_valid(int w) const {
        return head_en[w] && pc[w] < prog[w].size();
    }

    // ---- observation helpers ----------------------------------------------
    uint32_t diag(int w) const {
        return static_cast<uint32_t>((d.diag_q >> (5 * w)) & 0x1Fu);
    }
    uint32_t pending(int w) const { return d.pending_q[w]; }
    Bundle dispatch_bundle() {
        uint32_t words[dispatch_tb::kBundleWords];
        for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
            words[i] = d.dp_bundle_q[i];
        }
        return dispatch_tb::unpack_bundle(words);
    }
    uint32_t issue_warp() const {
        return static_cast<uint32_t>((d.is_bundle_q[3] >> 29) & 0x7u);
    }

    // ---- the functional reference for one instruction ----------------------
    // The ALU and DIVIDE arms mirror the composed units' architectural
    // semantics (§2.1's RV32I / RV32M definitions); the MULTIPLY and SFU arms
    // DEFINE the TB-modeled stand-ins for the two units that are not composed.
    LaneVec compute(const Entry& e, uint32_t warp) const {
        LaneVec r;
        for (int i = 0; i < kLanes; i++) {
            const uint32_t a = regs_[warp][i][e.rs1];
            const uint32_t b = regs_[warp][i][e.rs2];
            switch (e.unit) {
                case Unit::kAlu:
                    if (e.op == kAluLui) {
                        r.lane[i] = e.imm;
                    } else if (e.op == kAluAnd) {
                        r.lane[i] = a & b;
                    } else {
                        r.lane[i] = a + b;
                    }
                    break;
                case Unit::kMultiply:
                    r.lane[i] = a * b;
                    break;
                case Unit::kDivide:
                    // DIVU (§2.1): a divide by zero yields all ones.
                    r.lane[i] = (b == 0) ? 0xFFFFFFFFu : (a / b);
                    break;
                case Unit::kSfu:
                    r.lane[i] = a ^ (b >> 3);
                    break;
                default:
                    r.lane[i] = a;
                    break;
            }
        }
        return r;
    }

    // =====================================================================
    // Per-cycle invariants
    // =====================================================================

    // The §4.7 writeback contracts, live on every cycle of every scenario:
    // the replica bank's uniformity, the registered relation the whole freeze
    // domain keys on, and the central arbiter input contract — at most one DUE
    // writeback, one SELECTED fixed client valid or the divide due. The §4.3
    // writeback bitmap is what makes the last one hold, and this is the first
    // composition in which that bitmap is the real one.
    void check_writeback_contract(bool frozen) {
        const uint32_t bank = d.wb_stall_q;
        const uint32_t all_ones = (1u << kStallRepl) - 1u;
        if (bank != 0u && bank != all_ones) {
            INFO("cycle " << cycle << " wb_stall_q=" << bank);
            FAIL("the stall replica bank did not carry one value on every bit");
        }
        // The freeze is the equation exactly ONE cycle late, and the dedup
        // rank is the freeze exactly one cycle later again.
        if (frozen != prev_stall_eq) {
            INFO("cycle " << cycle << " wb_stall_q=" << bank
                          << " previous-cycle equation " << prev_stall_eq);
            FAIL("the freeze did not land one cycle after the stall equation");
        }
        if ((d.was_frozen_q != 0) != prev_frozen) {
            INFO("cycle " << cycle);
            FAIL("was_frozen_q is not the previous cycle's freeze");
        }

        // The SELECTED fixed set: `fx_valid` already IS it — each unit
        // presents its skid rank while frozen and its result rank otherwise.
        const uint32_t sel = d.fx_valid;
        const bool div_due = d.dv_valid_q && d.dv_due_q;
        if (__builtin_popcount(sel) > 1) {
            INFO("cycle " << cycle << " frozen " << frozen << " sel=" << sel);
            FAIL("more than one selected fixed writeback presented");
        }
        // A held fixed entry in the skid rank may coincide with a divide that
        // came due during the lag cycle — but ONLY while the domain is frozen.
        if (sel != 0u && div_due && !frozen) {
            INFO("cycle " << cycle << " sel=" << sel);
            FAIL("a selected fixed writeback coincided with a due divide on an "
                 "unfrozen cycle");
        }
        due_checked++;
    }

    // The stall EQUATION over the arbiter's registered client faces, computed
    // from the DUT's own observable state (§4.7). It names the freeze of the
    // NEXT cycle.
    bool stall_equation(bool frozen) const {
        const bool ldst = d.wbr_valid_q != 0 || d.swb_valid_q != 0;
        const uint32_t sel = d.fx_valid;
        const bool div_due = d.dv_valid_q && d.dv_due_q;
        return ldst && (sel != 0u || div_due);
    }

    // The single writeback port grants at most one client per cycle, and tier
    // 1 (the gather file) always wins when it presents (§4.7's lattice).
    void check_grants() {
        const int grants = static_cast<int>(d.wbr_accept)
                           + static_cast<int>(d.swb_take)
                           + __builtin_popcount(d.fx_take)
                           + static_cast<int>(d.dv_take);
        if (grants > 1) {
            INFO("cycle " << cycle);
            FAIL("the writeback port granted more than one client");
        }
        if (d.wbr_valid_q && !d.wbr_accept) {
            INFO("cycle " << cycle);
            FAIL("the gather file presented and did not win tier 1");
        }
    }

    // The committed §8 pending plane against the reference. Both update at the
    // same edges: a set presented during N lands at N's edge, a clear from a
    // `cmt_*` pulse standing during N lands at N's edge, and both are visible
    // here from N+1.
    void check_pending_plane() {
        for (int w = 0; w < kNumWarps; w++) {
            uint32_t want = 0;
            for (int r = 0; r < kNumRegs; r++) {
                if (pend_ref[w][r]) want |= (1u << r);
            }
            if (pending(w) != want) {
                INFO("cycle " << cycle << " warp " << w << " pending "
                              << pending(w) << " want " << want);
                FAIL("the committed pending plane diverged from the reference");
            }
        }
    }

    // Every dispatch presentation's operand vectors against the reference
    // image, through the real GPRF read path (§4.4/§7).
    void check_dispatch_operands() {
        if (!d.dp_valid_q) return;
        const Bundle b = dispatch_bundle();
        LaneVec want_a;
        LaneVec want_b;
        for (int i = 0; i < kLanes; i++) {
            want_a.lane[i] = regs_[b.warp][i][b.rs1];
            want_b.lane[i] = regs_[b.warp][i][b.rs2];
        }
        const LaneVec got_a = dispatch_tb::get_wide(d.dp_op_a_q);
        const LaneVec got_b = dispatch_tb::get_wide(d.dp_op_b_q);
        if (!(got_a == want_a) || !(got_b == want_b)) {
            INFO("cycle " << cycle << " warp " << b.warp << " rs1 " << b.rs1
                          << " rs2 " << b.rs2);
            FAIL("a dispatch presentation's operands diverged from the image");
        }
        dispatch_checks++;
    }

    // =====================================================================
    // Driving
    // =====================================================================

    void drive() {
        // This cycle's freeze, read off the arbiter's registered output: the
        // fixed units' face selection is a function of it (§4.7), and a flop
        // output is stable before the combinational drive settles.
        const bool frozen = d.wb_stall_q != 0;
        face.clear();
        uint32_t pend0 = 0;
        uint32_t pend1 = 0;
        for (int w = 0; w < kNumWarps; w++) {
            const bool v0 = head_valid(w);
            const bool v1 = head_en[w] && pc[w] + 1 < prog[w].size();
            face.set(w, v0, v0 ? prog[w][pc[w]] : Entry(),
                     v1, v1 ? prog[w][pc[w] + 1] : Entry());
            d.mask_q[w] = warp_mask[w];
            if (v0) {
                pend0 |= pend_bits(sb_masked[w], prog[w][pc[w]]) << (w * 3);
            }
            if (v1) {
                pend1 |= pend_bits(sb_masked[w], prog[w][pc[w] + 1]) << (w * 3);
            }
        }
        d.hd0_pend_q = pend0;
        d.hd1_pend_q = pend1;
        if (have_prev) {
            const int bad = issue_tb::check_advance(prev_face, prev_pop, face);
            if (bad >= 0) {
                INFO("cycle " << cycle << " warp " << bad);
                FAIL("the TB broke the two-deep face contract: hd1 of a popping "
                     "cycle must be hd0 of the next");
            }
        }
        uint32_t words0[kEntWords];
        uint32_t words1[kEntWords];
        uint32_t valid0 = 0;
        uint32_t valid1 = 0;
        face.pack(words0, words1, valid0, valid1);
        for (int i = 0; i < kEntWords; i++) {
            d.hd0_entry_q[i] = words0[i];
            d.hd1_entry_q[i] = words1[i];
        }
        d.hd0_valid_q = valid0;
        d.hd1_valid_q = valid1;

        const bool gather_valid = gather_force || gather_present;
        d.wbr_valid_q = gather_valid ? 1 : 0;
        if (gather_valid) {
            d.wbr_warp_q = gather_pkt.warp;
            d.wbr_dest_q = gather_pkt.dest;
            d.wbr_mask_q = gather_pkt.mask;
            dispatch_tb::set_wide(d.wbr_data_q, gather_pkt.data);
        }
        d.swb_valid_q = smem_present ? 1 : 0;
        if (smem_present) {
            d.swb_warp_q = smem_pkt.warp;
            d.swb_dest_q = smem_pkt.dest;
            dispatch_tb::set_wide(d.swb_data_q, smem_pkt.data);
        }

        // The SELECTED face of each modeled unit: the skid rank while the
        // domain reads the freeze, the result rank while it does not.
        drive_face(frozen ? fixed[0].fxs_valid : fixed[0].fx_valid,
                   (frozen ? fixed[0].fxs : fixed[0].fx).p,
                   d.mul_fx_valid, d.mul_fx_warp, d.mul_fx_dest,
                   d.mul_fx_mask, d.mul_fx_data);
        drive_face(frozen ? fixed[1].fxs_valid : fixed[1].fx_valid,
                   (frozen ? fixed[1].fxs : fixed[1].fx).p,
                   d.sfu_fx_valid, d.sfu_fx_warp, d.sfu_fx_dest,
                   d.sfu_fx_mask, d.sfu_fx_data);
    }

    // One §4.7 fixed client face — whichever rank the unit selected.
    template <typename DataPort>
    void drive_face(bool valid, const Packet& p, uint8_t& pv, uint8_t& pw,
                    uint8_t& pd, uint32_t& pm, DataPort& pdata) {
        pv = valid ? 1 : 0;
        if (!valid) return;
        pw = static_cast<uint8_t>(p.warp);
        pd = static_cast<uint8_t>(p.dest);
        pm = p.mask;
        dispatch_tb::set_wide(pdata, p.data);
    }

    // The unfrozen edge at a modeled fixed unit: the skid rank takes what the
    // result rank is about to lose, and the result rank takes this edge's
    // maturation (or goes empty — the valid copy is unconditional, so an
    // already-drained result never lingers in the skid).
    void advance_fixed(int i) {
        FixedModel& u = fixed[i];
        if (u.fxs_valid && !u.fxs_taken) {
            INFO("cycle " << cycle << " modeled unit " << i << " warp "
                          << u.fxs.p.warp << " dest " << u.fxs.p.dest);
            FAIL("a fixed result left both writeback ranks without ever "
                 "winning the port");
        }
        u.fxs_valid = u.fx_valid;
        u.fxs = u.fx;
        u.fxs_taken = u.fx_taken;

        for (size_t k = 0; k < u.q.size(); k++) u.q[k].at--;
        const bool matured = !u.q.empty() && u.q.front().at <= 0;
        u.fx_valid = matured;
        u.fx_taken = false;
        if (matured) {
            u.fx = u.q.front();
            u.q.pop_front();
            if (!u.q.empty() && u.q.front().at <= 0) {
                INFO("cycle " << cycle << " modeled unit " << i);
                FAIL("two modeled results reached one reserved writeback slot");
            }
        }
    }

    // A grant of a modeled unit's face. `fx_take` moves no rank — it only
    // records which entry the port committed, so no-loss and no-duplication
    // can be asserted when the ranks advance.
    void record_fixed_grant(int i, bool frozen) {
        FixedModel& u = fixed[i];
        const bool valid = frozen ? u.fxs_valid : u.fx_valid;
        Armed& e = frozen ? u.fxs : u.fx;
        bool& taken = frozen ? u.fxs_taken : u.fx_taken;
        INFO("cycle " << cycle << " modeled unit " << i << " frozen " << frozen);
        REQUIRE(valid);
        if (taken) FAIL("one fixed result was granted the port twice");
        if (e.id <= u.last_drained) {
            FAIL("a modeled unit's results drained out of issue order");
        }
        taken = true;
        u.last_drained = e.id;
        u.drains++;
        if (frozen) skid_drains++;
    }

    void spawn_ldst() {
        if (!auto_ldst) return;
        if (!gather_present && gather_delay <= 0 && rng.below(5) == 0) {
            gather_delay = 1 + static_cast<int>(rng.below(6));
            gather_pkt.warp = rng.below(kNumWarps);
            gather_pkt.dest = kGatherDest;
            gather_pkt.mask = rng.next() | 1u;
            for (int i = 0; i < kLanes; i++) {
                gather_pkt.data.lane[i] = rng.next();
            }
        }
        if (!smem_present && smem_delay <= 0 && rng.below(7) == 0) {
            smem_delay = 1 + static_cast<int>(rng.below(9));
            smem_pkt.warp = rng.below(kNumWarps);
            smem_pkt.dest = kSmemDest;
            smem_pkt.mask = 0xFFFFFFFFu;
            for (int i = 0; i < kLanes; i++) {
                smem_pkt.data.lane[i] = rng.next();
            }
        }
        // The LDST-typed clients are freeze-exempt (§4.7), so their arrival
        // countdowns run on real cycles.
        if (!gather_present && gather_delay > 0 && --gather_delay == 0) {
            gather_present = true;
        }
        if (!smem_present && smem_delay > 0 && --smem_delay == 0) {
            smem_present = true;
        }
    }

    // =====================================================================
    // One cycle
    // =====================================================================

    // ---- the diagnostic port, one cycle behind -----------------------------
    // `diag_q` reports a cycle's outcomes at the SECOND edge after it (the
    // scheduler registers the scan's raw verdicts first and derives the code
    // from flops the cycle after). An expectation about the cycle just run
    // is recorded where the check stands and verified against the port after
    // the next edge on which the scheduler RAN — a frozen edge holds both
    // ranks and reports nothing.
    struct DiagExpect {
        int w;
        uint32_t code;
        int line;
    };
    std::vector<DiagExpect> diag_armed;

    void diag_expect(int w, uint32_t code, int line) {
        diag_armed.push_back({w, code, line});
    }

    void diag_drain() {
        for (const DiagExpect& e : diag_armed) {
            INFO("diag expectation recorded at line " << e.line << " for warp "
                                                    << e.w);
            CHECK(diag(e.w) == e.code);
        }
        diag_armed.clear();
    }

    // An expectation recorded by a test's last statement is observable one
    // run edge later: take that edge here before the DUT goes.
    ~Cluster() {
        if (!diag_armed.empty() && std::uncaught_exceptions() == 0) {
            d.panic_issue_inhibit = 0;
            for (int i = 0; i < 4 && !diag_armed.empty(); i++) step();
            CHECK(diag_armed.empty());
        }
    }

    Obs step() {
        spawn_ldst();
        drive();
        d.eval();

        Obs o;
        o.frozen = d.wb_stall_q != 0;
        o.wb_stall_q = d.wb_stall_q;
        o.was_frozen_q = d.was_frozen_q != 0;
        o.fx_valid = d.fx_valid;
        o.fx_take = d.fx_take;
        o.dv_take = d.dv_take != 0;

        check_writeback_contract(o.frozen);
        check_grants();
        check_pending_plane();
        check_dispatch_operands();

        // The equation this cycle names the FREEZE of the next one.
        o.eq = stall_equation(o.frozen);

        // At most one warp issues per cycle (§4.3), and nothing issues on a
        // FROZEN cycle. The ARBITRATION cycle — the one the equation stands on
        // — is not frozen, and a pop there is legal: the domain does not hold
        // until the following edge.
        const uint32_t pops = d.hd_pop;
        prev_pop = pops;
        REQUIRE((pops & (pops - 1)) == 0u);
        if (o.frozen) {
            REQUIRE(pops == 0u);
            frozen_cycles++;
        }
        if (o.eq) {
            arb_cycles++;
            if (pops != 0u) arb_cycle_pops++;
        }
        if (pops != 0u) {
            o.popped = true;
            for (int w = 0; w < kNumWarps; w++) {
                if ((pops >> w) & 1u) o.pop_warp = w;
            }
        }

        Entry issued;
        if (o.popped) issued = prog[o.pop_warp][pc[o.pop_warp]];

        // §8's set face carries the whole arming rule (`has_rd && rd != 0`),
        // and it belongs to the decision in the ACT rank — the one decided on
        // the previous non-frozen cycle, not the one popping now.
        const bool act_fires = !o.frozen && in_flight.valid;
        const bool act_arms = act_fires && in_flight.e.has_rd
                                        && in_flight.e.rd != 0;
        if (act_fires) {
            INFO("cycle " << cycle << " acting for warp " << in_flight.warp);
            CHECK(d.sb_set_en == (act_arms ? 1 : 0));
            if (act_arms) {
                CHECK(d.sb_set_warp == static_cast<uint32_t>(in_flight.warp));
                CHECK(d.sb_set_reg == in_flight.e.rd);
            }
        } else if (d.sb_set_en) {
            INFO("cycle " << cycle);
            FAIL("the scoreboard set face armed on a cycle nothing acted");
        }

        // The committed writeback pulse: §8's clear, one cycle after the
        // arbiter took the port.
        const bool clear = d.cmt_valid_q && d.cmt_dest_q != 0;
        const uint32_t cmt_warp = d.cmt_warp_q;
        const uint32_t cmt_dest = d.cmt_dest_q;

        // The grants this cycle. The two LDST-typed clients really do consume
        // on theirs; the fixed grants are observability only (§4.7), recorded
        // here so the ranks' own advance can assert no loss and no duplication.
        const bool took_gather = d.wbr_accept != 0;
        const bool took_smem = d.swb_take != 0;
        for (int i = 0; i < 2; i++) {
            if ((d.fx_take >> (i + 1)) & 1u) record_fixed_grant(i, o.frozen);
        }
        if ((d.fx_take & 1u) && o.frozen) alu_skid_drains++;

        // Advance the buffer-side mirror over this cycle: clear first, save
        // that value for the next cycle's face, then fold in this cycle's set.
        // That is §8's clear-then-set order and the buffer's contract in one
        // step, and the saved value is the one WITHOUT this cycle's set.
        for (int w = 0; w < kNumWarps; w++) sb_masked[w] = sb_mirror[w];
        if (clear) sb_masked[cmt_warp] &= ~(1u << cmt_dest);
        for (int w = 0; w < kNumWarps; w++) sb_mirror[w] = sb_masked[w];
        if (d.sb_set_en != 0 && d.sb_set_reg != 0) {
            sb_mirror[d.sb_set_warp] |= (1u << d.sb_set_reg);
        }

        // ---- the edge ------------------------------------------------------
        const bool sched_ran = d.wb_stall_q == 0 && d.panic_issue_inhibit == 0;
        tick();
        d.eval();
        if (sched_ran) diag_drain();

        if (clear && cmt_dest < kFirstSyntheticReg) {
            INFO("cycle " << cycle << " clear (" << cmt_warp << ", "
                          << cmt_dest << ")");
            REQUIRE(pend_ref[cmt_warp][cmt_dest]);
            REQUIRE(!wbq[cmt_warp][cmt_dest].empty());
            pend_ref[cmt_warp][cmt_dest] = false;
            clears++;
            const Packet& p = wbq[cmt_warp][cmt_dest].front();
            for (int i = 0; i < kLanes; i++) {
                if ((p.mask >> i) & 1u) {
                    regs_[cmt_warp][i][cmt_dest] = p.data.lane[i];
                }
            }
            wbq[cmt_warp][cmt_dest].pop_front();
        }

        if (took_gather && !gather_force) gather_present = false;
        if (took_smem) smem_present = false;

        // The TB-modeled units advance on NON-FROZEN cycles only — the same
        // clock the §4.3 bitmap head advances on, which is what keeps a
        // modeled result landing on exactly its reserved slot, and the same
        // edge on which the skid rank catches whatever the result rank loses.
        if (!o.frozen) {
            for (int i = 0; i < 2; i++) advance_fixed(i);
        }

        // The pending bit itself lands at the ACT rank's edge, one cycle
        // after the decision's own — the plane check above reads the same
        // schedule out of the DUT.
        if (act_arms) {
            REQUIRE(!pend_ref[in_flight.warp][in_flight.e.rd]);
            pend_ref[in_flight.warp][in_flight.e.rd] = true;
            sets++;
        }

        if (o.popped) {
            const int w = o.pop_warp;
            pc[w]++;
            issue_count++;
            issues_per_warp[w]++;
            if (issued.has_rd && issued.rd != 0) {
                Packet p;
                p.warp = static_cast<uint32_t>(w);
                p.dest = issued.rd;
                p.mask = warp_mask[w];
                p.data = compute(issued, static_cast<uint32_t>(w));
                wbq[w][issued.rd].push_back(p);
                if (model_fixed && issued.unit == Unit::kMultiply) {
                    arm_fixed(0, p, kOffMul);
                }
                if (model_fixed && issued.unit == Unit::kSfu) {
                    arm_fixed(1, p, kOffSfu);
                }
            }
        }

        // The record advances on non-frozen cycles only.
        if (!o.frozen) {
            in_flight.valid = o.popped;
            in_flight.warp = o.pop_warp;
            in_flight.e = issued;
        }

        prev_face = face;
        have_prev = true;
        prev_frozen = o.frozen;
        prev_stall_eq = o.eq;
        cycle++;
        return o;
    }

    // A modeled unit's result becomes valid on the cycle its issue reserved:
    // the §4.7 offset counts from the ELIG cycle, one before the pop observed
    // here, so the slot is `pop + offset - kEligLead`. Queued at the pop
    // cycle's edge with that distance less one, one decrement per non-frozen
    // cycle, presenting when it reaches zero.
    void arm_fixed(int idx, const Packet& p, int offset) {
        Armed e;
        e.at = offset - kEligLead - 1;
        e.p = p;
        e.id = ++fixed[idx].armed_total;
        fixed[idx].q.push_back(e);
    }

    // Steps until warp `w` pops an instruction, returning the cycle index of
    // that decision.
    uint64_t step_until_pop(int w, int budget) {
        for (int i = 0; i < budget; i++) {
            const uint64_t c = cycle;
            const Obs o = step();
            if (o.popped && o.pop_warp == w) return c;
        }
        FAIL("warp " << w << " never issued within the budget");
        return 0;
    }

    void steps(int n) {
        for (int i = 0; i < n; i++) step();
    }
};

// ---- program builders ------------------------------------------------------

Entry alu_op(uint32_t op, uint32_t rd, uint32_t rs1, uint32_t rs2) {
    Entry e = alu_srcs(rd, rs1, rs2);
    e.op = op;
    return e;
}

Entry lui(uint32_t rd, uint32_t imm) {
    Entry e = alu_srcs(rd, 0, 0);
    e.op = kAluLui;
    e.imm = imm;
    return e;
}

Entry mul_op(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    Entry e;
    e.unit = Unit::kMultiply;
    e.op = kMulLow;
    e.has_rd = true;
    e.rd = rd;
    e.rs1 = rs1;
    e.rs2 = rs2;
    return e;
}

Entry sfu_op(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    Entry e;
    e.unit = Unit::kSfu;
    e.has_rd = true;
    e.rd = rd;
    e.rs1 = rs1;
    e.rs2 = rs2;
    return e;
}

Entry divu(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    Entry e;
    e.unit = Unit::kDivide;
    e.op = kDivU;
    e.has_rd = true;
    e.rd = rd;
    e.rs1 = rs1;
    e.rs2 = rs2;
    return e;
}

}  // namespace

// ===========================================================================
// Reset
// ===========================================================================

// The port is one cycle behind the decision (see `Cluster::diag_expect`).
#define DIAG_EXPECT(h, w, code) (h).diag_expect((w), (code), __LINE__)

TEST_CASE("issue_cluster: reset leaves the loop quiet", "[rtl][issue_cluster]") {
    Cluster h(tb_seed());
    for (int w = 0; w < kNumWarps; w++) h.head_en[w] = false;
    h.steps(4);
    CHECK(h.d.is_valid_q == 0);
    CHECK(h.d.dp_valid_q == 0);
    CHECK(h.d.fx_valid == 0);
    CHECK(h.d.dv_valid_q == 0);
    CHECK(h.d.dv_busy_q == 0);
    CHECK(h.d.cmt_valid_q == 0);
    CHECK(h.d.wb_stall_q == 0);
    CHECK(h.d.was_frozen_q == 0);
    CHECK(h.d.deact_valid_q == 0);
    for (int w = 0; w < kNumWarps; w++) CHECK(h.pending(w) == 0u);
    CHECK(h.due_checked >= 4u);
}

// ===========================================================================
// The bitmap is binding across units (§4.3, §4.7)
// ===========================================================================

TEST_CASE("issue_cluster: a divide's 279-slot refuses the ALU evaluated 271 later",
          "[rtl][issue_cluster]") {
    // §4.7's offsets: a DIVIDE evaluated at ELIG cycle D claims absolute
    // writeback cycle D+279 (its WORST case, §4.6); an ALU evaluated at A
    // claims A+8. They name the same cycle when A = D+271 — the longest-range
    // entry in the bitmap and the only cross-unit pair that reaches it. The
    // scheduler must refuse the ALU on the cycle that evaluation is selected
    // and admit it on the next, and must do so even though the real divide
    // drained its result long before: the reservation is binding, not a
    // prediction.
    Cluster h(tb_seed());
    h.prog[0].push_back(divu(5, 1, 2));
    h.prog[1].push_back(alu_op(kAluAdd, 9, 0, 0));
    h.enable_only({0});

    const uint64_t d_pop = h.step_until_pop(0, 8);
    const uint64_t d_elig = d_pop - kEligLead;

    // Idle up to the collision cycle; warp 1's head stays hidden so nothing
    // claims a slot in between. (Warp 0's buffer held one instruction, so its
    // hd1 was invalid when it popped and it may legitimately go empty.)
    h.enable_only({});
    while (h.cycle < d_elig + (kOffDiv - kOffAlu)) h.step();

    // Warp 1's ALU is EVALUATED at D+271 and aims at (D+271) + 8 = D+279,
    // which the divide owns. The evaluation cycle itself selects nothing —
    // the verdict does not exist until its edge.
    h.enable_only({1});
    Obs o = h.step();
    CHECK(o.popped == false);
    o = h.step();
    CHECK(o.popped == false);
    DIAG_EXPECT(h, 1, ISO_UNIT_BUSY_ALU);

    // One cycle later it aims at the next slot, which is free.
    o = h.step();
    CHECK(o.popped);
    CHECK(o.pop_warp == 1);
    INFO("cycles covered by the one-due invariant: " << h.due_checked);
    CHECK(h.due_checked > 270u);
}

// ===========================================================================
// The scoreboard round trip (§8, §4.7)
// ===========================================================================

TEST_CASE("issue_cluster: a RAW reader issues exactly one cycle after the clear",
          "[rtl][issue_cluster]") {
    // §8's minimum RAW latency, measured through the whole loop: the writer is
    // EVALUATED at A-1 and SELECTED at A, the ALU's result reaches the arbiter
    // at (A-1)+8 (§4.7's offset 8 — the issue stage's three ranks are three of
    // its five registered edges), the committed pulse stands one cycle later,
    // the pending bit clears at that cycle's edge, and the first EVALUATION
    // that sees it cleared is the cycle after that — so the reader is selected
    // two cycles after the clear, not one. That extra cycle is the one
    // structural cost of registering eligibility a rank early (the module's
    // own enumeration puts it exactly here), and it is conservative: the
    // reader is late, never early. Every refused cycle is diagnosed SCOREBOARD
    // rather than a structural gate.
    Cluster h(tb_seed());
    h.prog[0].push_back(alu_op(kAluAdd, 5, 0, 0));
    h.prog[0].push_back(alu_op(kAluAdd, 6, 5, 0));
    h.enable_only({0});

    const uint64_t a = h.step_until_pop(0, 8);
    const uint64_t w_elig = a - kEligLead;
    int blocked = 0;
    uint64_t clear_cycle = 0;
    uint64_t reader_cycle = 0;
    for (int i = 0; i < 20; i++) {
        const uint64_t c = h.cycle;
        const bool clear_now = h.d.cmt_valid_q && h.d.cmt_dest_q == 5;
        const Obs o = h.step();
        if (clear_now) clear_cycle = c;
        if (o.popped) {
            reader_cycle = c;
            break;
        }
        blocked++;
        DIAG_EXPECT(h, 0, ISO_SCOREBOARD);
    }
    CHECK(blocked == 9);
    CHECK(clear_cycle == w_elig + kOffAlu + 1);
    CHECK(reader_cycle == clear_cycle + 2);

    // The reader's operands really are the committed values — the continuous
    // dispatch-operand check covers it; here just drain both writebacks.
    h.steps(12);
    CHECK(h.sets == 2u);
    CHECK(h.clears == 2u);
}

TEST_CASE("issue_cluster: a WAW writer waits for the first writer's commit",
          "[rtl][issue_cluster]") {
    // §4.3's eligibility conjunction covers the destination as well as the
    // sources: a second writer of one register cannot issue while the first is
    // outstanding, on exactly the RAW schedule — the writer selected at A, its
    // commit pulse at (A-1)+8+1, and the second writer selected two cycles
    // after that, since the ELIG rank that first reads the cleared bit is one
    // cycle ahead of the selection it permits.
    Cluster h(tb_seed());
    h.prog[0].push_back(alu_op(kAluAdd, 5, 0, 0));
    h.prog[0].push_back(lui(5, 0x1234));
    h.enable_only({0});

    const uint64_t a = h.step_until_pop(0, 8);
    int blocked = 0;
    uint64_t second = 0;
    for (int i = 0; i < 20; i++) {
        const uint64_t c = h.cycle;
        const Obs o = h.step();
        if (o.popped) {
            second = c;
            break;
        }
        blocked++;
        DIAG_EXPECT(h, 0, ISO_SCOREBOARD);
    }
    CHECK(blocked == 9);
    CHECK(second == a - kEligLead + kOffAlu + 3);

    // Both writes land, in order, through the real port.
    h.steps(12);
    for (int i = 0; i < kLanes; i++) CHECK(h.regs_[0][i][5] == 0x1234u);
    CHECK(h.clears == 2u);
}

// ===========================================================================
// The barrier across a REAL writeback stall (§4.9, §4.7)
// ===========================================================================

TEST_CASE("issue_cluster: a real writeback stall freezes the barrier release "
          "one cycle after it arises", "[rtl][issue_cluster]") {
    // The stall is generated the way §4.7 says one arises — an LDST-typed
    // source taking the port while a due reserved-slot writeback must hold —
    // by presenting the gather face on the cycle a real ALU result comes due.
    // Its consumption is REGISTERED, which is what this arm pins cycle by
    // cycle: the equation's own cycle still runs, the freeze lands on the next
    // one, and the preempted result waits in the ALU's SKID rank meanwhile.
    //
    // Schedule: warps 0..6 arrive at their barriers first. Warp 7 is then
    // SELECTED an ALU op at cycle A — evaluated at A-1, so its result is due
    // at (A-1)+8 = A+7 (§4.7) — and its BARRIER at A+7, the ARBITRATION cycle
    // itself. That pop is legal and must happen: the domain does not hold
    // until the following edge. All eight have therefore arrived by A+7's
    // edge and the release scan is A+8 — the first FROZEN cycle — so nothing
    // may move until the port frees, and the release must land intact after.
    //
    // Warp 7's BARRIER is appended to its program only once its ALU op has
    // issued: a warp's head face may go empty when its buffer empties, but it
    // may not be withdrawn from under a pop (§4.2's two-deep advance contract),
    // and the parked warps are therefore left presenting throughout — being
    // parked, they cannot issue anyway.
    Cluster h(tb_seed());
    for (int w = 0; w < 7; w++) {
        h.prog[w].push_back(barrier());
        h.prog[w].push_back(alu_op(kAluAdd, 2, 0, 0));
    }
    h.prog[7].push_back(alu_op(kAluAdd, 1, 0, 0));

    // Seven arrivals, one per cycle (a parked warp's next op cannot issue, so
    // every pop in this window is a BARRIER).
    h.enable_only({0, 1, 2, 3, 4, 5, 6});
    int arrivals = 0;
    for (int i = 0; i < 16 && arrivals < 7; i++) {
        if (h.step().popped) arrivals++;
    }
    CHECK(arrivals == 7);
    h.steps(2);
    for (int w = 0; w < 7; w++) DIAG_EXPECT(h, w, ISO_AT_BARRIER);

    // Warp 7's ALU op at A. Its buffer then empties by ISSUING, so the warp
    // presents nothing until its BARRIER is appended.
    h.head_en[7] = true;
    const uint64_t a = h.step_until_pop(7, 8);
    while (h.cycle < a + kOffAlu - 2) h.step();

    // Arm the gather face: idle-legal until the ALU result comes due at A+7,
    // and preempting on that cycle is what makes the §4.7 stall.
    h.gather_pkt.warp = 0;
    h.gather_pkt.dest = kGatherDest;
    h.gather_pkt.mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) h.gather_pkt.data.lane[i] = 0xA5A50000u + i;
    h.gather_force = true;

    // A+6 is the BARRIER's ELIG rank and A+7 its selection: the eighth arrival
    // lands at that edge.
    h.prog[7].push_back(barrier());
    h.prog[7].push_back(alu_op(kAluAdd, 2, 0, 0));
    Obs o = h.step();
    CHECK(h.cycle == a + kOffAlu - 1);
    CHECK(o.popped == false);
    CHECK(o.frozen == false);

    // A+7 — the ARBITRATION cycle: the ALU result is due in its result rank,
    // the gather takes the port, and the equation stands. The domain is NOT
    // frozen here, so the eighth barrier arrival pops on this very cycle.
    o = h.step();
    REQUIRE(o.popped);
    CHECK(o.pop_warp == 7);
    CHECK(o.frozen == false);
    CHECK(o.eq);
    CHECK(o.fx_valid == 1u);          // the due result, on the ALU's face
    CHECK(o.fx_take == 0u);           // preempted, not granted

    // A+8 onward: the freeze lands one cycle after the equation and the
    // release scan cannot run while it holds. The preempted result has moved
    // to the ALU's SKID rank — its result rank advanced at A+7's edge, exactly
    // as it does on every unfrozen edge, and nothing follows it there — so the
    // ALU's face, now selecting the skid, still carries it.
    const int kFrozenLen = 5;
    for (int i = 0; i < kFrozenLen; i++) {
        INFO("frozen cycle " << i << " (absolute " << h.cycle << ")");
        o = h.step();
        CHECK(o.frozen);
        CHECK(o.popped == false);
        CHECK(o.fx_valid == 1u);      // the ALU's result held, not lost
        CHECK(o.fx_take == 0u);       // the gather still owns the port
    }

    // Release the port. The equation falls with the gather, but the freeze it
    // asserted still stands on this cycle — so the held ALU writeback drains
    // from the SKID rank HERE, the same real cycle an immediately consumed
    // stall would have drained it from the result rank, and the issue stage
    // is still held.
    h.gather_force = false;
    o = h.step();
    CHECK(o.frozen);
    CHECK(o.eq == false);
    CHECK(o.fx_take == 1u);
    CHECK(o.popped == false);
    CHECK(h.alu_skid_drains == 1u);

    // The next cycle thaws, and the barrier release runs on it: a post-barrier
    // op issues.
    o = h.step();
    CHECK(o.frozen == false);
    CHECK(o.popped);
    // Every warp leaves the barrier at once (§4.9's atomic release): the next
    // cycles issue the other seven post-barrier ops.
    int released = 1;
    for (int i = 0; i < 12 && released < 8; i++) {
        if (h.step().popped) released++;
    }
    CHECK(released == 8);
    CHECK(h.frozen_cycles >= static_cast<uint64_t>(kFrozenLen) + 1u);
    CHECK(h.arb_cycle_pops >= 1u);
}

// ===========================================================================
// ECALL end-to-end through the real deactivation face (§6.5, §4.9)
// ===========================================================================

TEST_CASE("issue_cluster: an ECALL retires its warp at dispatch and drops it "
          "from the barrier count", "[rtl][issue_cluster]") {
    // §6.5: ECALL is not issue-consumed — it dispatches, and the hardware
    // marks the warp inactive AT DISPATCH. The retirement pulse therefore
    // stands three registered edges after the SELECTION (select at E → act at
    // E+1 → issue face at E+2 → dispatch face at E+3 — the ranks the ELIG
    // split added sit BEFORE the selection and move none of these), the
    // scheduler applies it on that cycle, and the warp is ineligible from E+4.
    Cluster h(tb_seed());
    // Warp 3's post-ECALL op is appended only after the ECALL has issued: a
    // buffer may empty by issuing, but a face may not be withdrawn from under
    // a pop (§4.2's two-deep advance contract).
    h.prog[3].push_back(ecall());
    for (int w = 0; w < kNumWarps; w++) {
        if (w == 3) continue;
        h.prog[w].push_back(barrier());
        h.prog[w].push_back(alu_op(kAluAdd, 2, 0, 0));
    }

    h.enable_only({3});
    const uint64_t e = h.step_until_pop(3, 8);
    h.prog[3].push_back(alu_op(kAluAdd, 1, 0, 0));
    h.enable_only({});           // ... and only presented again below

    // E+2: the issue face carries the ECALL (E+1 was its act rank).
    CHECK(h.cycle == e + 1);
    h.step();
    CHECK(h.cycle == e + 2);
    CHECK(h.d.is_valid_q == 1);
    CHECK(h.issue_warp() == 3u);

    // E+3: the dispatch face stands, and the retirement pulse stands with it.
    h.step();
    CHECK(h.cycle == e + 3);
    CHECK(h.d.dp_valid_q == 1);
    CHECK(h.dispatch_bundle().unit == Unit::kSystem);
    CHECK(h.dispatch_bundle().warp == 3u);
    CHECK(h.d.deact_valid_q == 1);
    CHECK(h.d.deact_warp_q == 3u);

    // The scheduler consumes it on that cycle; the pulse is one cycle wide.
    h.step();
    CHECK(h.d.deact_valid_q == 0);

    // From E+4 the warp is off: its head is a perfectly eligible ALU op and
    // the scan still refuses it, naming INACTIVE rather than any other gate —
    // on the evaluation cycle and on the selection that follows it alike,
    // since residency is a LIVE term in the SELECT rank.
    h.enable_only({3});
    Obs o = h.step();
    CHECK(o.popped == false);
    DIAG_EXPECT(h, 3, ISO_INACTIVE);
    o = h.step();
    CHECK(o.popped == false);
    DIAG_EXPECT(h, 3, ISO_INACTIVE);

    // The remaining seven warps arrive; §4.9's release target is the RESIDENT
    // count, so the barrier releases although warp 3 never arrives.
    h.enable_only({0, 1, 2, 4, 5, 6, 7});
    int arrivals = 0;
    bool released = false;
    for (int i = 0; i < 24; i++) {
        const Obs r = h.step();
        if (!r.popped) continue;
        if (h.pc[r.pop_warp] == 1) {
            arrivals++;          // it just popped its BARRIER
        } else {
            released = true;     // a post-barrier op issued
        }
    }
    CHECK(arrivals == 7);
    CHECK(released);
    CHECK(h.pc[3] == 1u);        // warp 3 issued nothing after its ECALL
}

// ===========================================================================
// Divide occupancy, the opportunistic drain, and the due path (§4.6, §4.7)
// ===========================================================================

TEST_CASE("issue_cluster: a second divide is refused through the travel window "
          "and the unit's busy", "[rtl][issue_cluster]") {
    // §4.3/§4.6: the DIVIDE gate is `travel-window countdown OR busy_q`. The
    // window is exactly the registered edges elig→select→act→opcol→unit, so
    // it covers precisely the cycles before the unit's own busy bit is
    // observable (the unit captures at its FACE cycle A+3, three edges after
    // the selection at A, so busy_q stands from A+4) — and from there the
    // unit's occupancy holds the gate until its result has drained.
    Cluster h(tb_seed());
    h.prog[0].push_back(divu(5, 1, 2));
    h.prog[1].push_back(divu(6, 1, 2));
    h.enable_only({0});

    const uint64_t a = h.step_until_pop(0, 8);
    h.enable_only({1});

    // A+1 is warp 1's ELIG rank — its verdict does not exist until this
    // cycle's edge, so its diagnostic is still the empty buffer it was.
    CHECK(h.d.dv_busy_q == 0);
    Obs first = h.step();
    CHECK(first.popped == false);

    // A+2 .. A+3: the unit's busy is not yet observable, so the travel window
    // (and, on A+2, the in-flight bypass that stands in for it before the act
    // rank has armed anything) is the only thing refusing the second divide.
    for (int i = 2; i <= 3; i++) {
        INFO("travel-window cycle " << i);
        CHECK(h.d.dv_busy_q == 0);
        const Obs o = h.step();
        CHECK(o.popped == false);
        DIAG_EXPECT(h, 1, ISO_UNIT_BUSY_DIVIDE);
    }
    // A+4: busy_q has taken over.
    CHECK(h.cycle == a + 4);
    CHECK(h.d.dv_busy_q == 1);

    // The result drains OPPORTUNISTICALLY: the port is idle, so it is taken
    // long before its reserved slot at A+278, and while it is NOT due (§4.7's
    // tier 4).
    bool opportunistic = false;
    for (int i = 0; i < 200; i++) {
        if (h.d.dv_valid_q && h.d.dv_take) {
            CHECK(h.d.dv_due_q == 0);
            CHECK(h.cycle < a + kOffDiv);
            opportunistic = true;
            h.step();
            break;
        }
        const Obs o = h.step();
        CHECK(o.popped == false);
        DIAG_EXPECT(h, 1, ISO_UNIT_BUSY_DIVIDE);
    }
    CHECK(opportunistic);

    // With the unit free, the second divide issues.
    bool second = false;
    for (int i = 0; i < 8 && !second; i++) {
        const Obs o = h.step();
        if (o.popped) {
            second = true;
            CHECK(o.pop_warp == 1);
        }
    }
    CHECK(second);
    h.steps(120);
    CHECK(h.clears == 2u);
}

TEST_CASE("issue_cluster: a divide held off the port becomes due at its "
          "reserved slot", "[rtl][issue_cluster]") {
    // The other half of §4.6's drain: with the port continuously taken by an
    // LDST-typed source the buffered result waits, and `dv_due_q` asserts on
    // exactly the reserved slot — ELIG + 279 (§4.7's offset table), which is
    // selection + 278. The unit itself is untouched by the extra rank: it loads
    // its distance at its FACE cycle, which sits the same three edges after the
    // selection as it always did.
    // From that cycle the collision is a real §4.7 writeback stall — but its
    // consumption is registered, so the due cycle itself still runs and the
    // freeze lands on the next one. The divide then wins the port the moment
    // the LDST source stops presenting, WHILE THE DOMAIN IS STILL FROZEN:
    // §4.6's completion-slot clear is exempt from the freeze, and a grant that
    // were gated by it would re-present the result forever and wedge the
    // scheduler on a busy bit that never falls.
    Cluster h(tb_seed());
    h.prog[0].push_back(divu(5, 1, 2));
    h.enable_only({0});
    const uint64_t a = h.step_until_pop(0, 8);
    h.enable_only({});

    h.gather_pkt.warp = 1;
    h.gather_pkt.dest = kGatherDest;
    h.gather_pkt.mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) h.gather_pkt.data.lane[i] = 0x5A5A0000u + i;
    h.gather_force = true;

    uint64_t due_cycle = 0;
    for (int i = 0; i < kOffDiv + 8; i++) {
        if (h.d.dv_valid_q && h.d.dv_due_q) {
            due_cycle = h.cycle;
            break;
        }
        CHECK(h.d.dv_take == 0);   // the port is never idle for it
        h.step();
    }
    REQUIRE(due_cycle != 0u);
    CHECK(due_cycle == a - kEligLead + kOffDiv);
    // Nothing is frozen yet on the slot cycle itself: the equation has not
    // stood before now.
    CHECK(h.d.wb_stall_q == 0);

    // The slot cycle — the ARBITRATION cycle. The gather takes the port over
    // the due divide (§4.7's tier 1 over tier 3) and the equation stands.
    Obs o = h.step();
    CHECK(o.frozen == false);
    CHECK(o.eq);
    CHECK(o.dv_take == false);
    CHECK(h.d.dv_valid_q == 1);    // held, not lost
    CHECK(h.d.wb_stall_q != 0);    // and the freeze has landed for next cycle

    // Free the port. The freeze the last equation asserted still stands on
    // this cycle, and the divide is granted anyway.
    h.gather_force = false;
    o = h.step();
    CHECK(o.frozen);
    CHECK(o.dv_take);
    CHECK(h.d.dv_valid_q == 0);    // taken on the first free cycle
    h.steps(4);
    CHECK(h.clears == 1u);
}

// ===========================================================================
// A multi-warp mixed program through the whole loop
// ===========================================================================

TEST_CASE("issue_cluster: eight warps run a mixed program through the loop",
          "[rtl][issue_cluster]") {
    // The soak arm: every warp runs the same program shape over its own
    // registers — U-type seeds, dependent ALU arithmetic, a MULTIPLY and an
    // SFU op (both TB-modeled at their reserved slots, since neither unit is
    // composed), a divide with a RAW consumer, an x0-destination op that
    // reserves nothing, and two issue-consumed arms — while randomized
    // gather/SMEM traffic preempts the port and drives the §4.7 stall. Every
    // cycle carries the ≤1-due invariant, the pending-plane equality and the
    // dispatch-operand image check.
    Cluster h(tb_seed() ^ 0x51A9u);
    h.model_fixed = true;
    h.auto_ldst = true;
    for (int w = 0; w < kNumWarps; w++) {
        // Two warps run with a divergent mask, so masked-off lanes must keep
        // their old values through every writeback (§2.6).
        h.warp_mask[w] = (w == 3) ? 0x0F0F0F0Fu
                       : (w == 6) ? 0xFFFF0000u
                                  : 0xFFFFFFFFu;
        const uint32_t k = static_cast<uint32_t>(w);
        h.prog[w].push_back(lui(1, 0x1000u + k));
        h.prog[w].push_back(lui(2, 0x0020u + k));
        h.prog[w].push_back(alu_op(kAluAdd, 3, 1, 2));
        h.prog[w].push_back(mul_op(4, 1, 2));
        h.prog[w].push_back(tmembase(k));            // issue-consumed (§2.5)
        h.prog[w].push_back(divu(5, 3, 2));
        h.prog[w].push_back(alu_op(kAluAdd, 6, 5, 3));   // RAW on the divide
        h.prog[w].push_back(sfu_op(7, 1, 3));
        h.prog[w].push_back(twait(0));               // issue-consumed (§2.2)
        h.prog[w].push_back(alu_op(kAluAnd, 8, 7, 6));
        h.prog[w].push_back(alu_op(kAluAdd, 0, 8, 1));   // x0: reserves nothing
        h.prog[w].push_back(alu_op(kAluAdd, 9, 8, 4));
        h.prog[w].push_back(lui(10, 0x7000u + k));
        h.prog[w].push_back(alu_op(kAluAdd, 11, 10, 9));
    }

    // The budget carries the whole mix comfortably: every §8 dependency in it
    // is one cycle longer than a single-cycle issue stage would make it (the
    // registered-eligibility staleness, conservative by construction), and the
    // divide's occupancy dominates regardless.
    const int kSoakCycles = 3000;
    for (int i = 0; i < kSoakCycles; i++) h.step();

    // Every warp made progress and none starved (loose round robin, §4.3).
    uint64_t min_issues = h.issues_per_warp[0];
    uint64_t max_issues = h.issues_per_warp[0];
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w << " issues " << h.issues_per_warp[w]);
        CHECK(h.issues_per_warp[w] > 0u);
        if (h.issues_per_warp[w] < min_issues) min_issues = h.issues_per_warp[w];
        if (h.issues_per_warp[w] > max_issues) max_issues = h.issues_per_warp[w];
    }
    CHECK(min_issues * 2u >= max_issues);

    // Every warp finished its program, so every writeback op's pending bit was
    // set exactly once and cleared exactly once, and nothing is outstanding.
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w << " pc " << h.pc[w]);
        CHECK(h.pc[w] == h.prog[w].size());
        CHECK(h.pending(w) == 0u);
    }
    CHECK(h.sets == h.clears);
    CHECK(h.sets == 8u * 11u);   // 11 of the 14 ops arm a pending bit

    // The mix must actually have exercised the freeze and the operand check,
    // or the sweep proves much less than it claims.
    INFO("issues " << h.issue_count << " frozen cycles " << h.frozen_cycles
                   << " arbitration cycles " << h.arb_cycles
                   << " skid drains " << h.skid_drains << "/"
                   << h.alu_skid_drains << " dispatches " << h.dispatch_checks
                   << " due-checked cycles " << h.due_checked);
    CHECK(h.frozen_cycles > 0u);
    CHECK(h.dispatch_checks > 50u);
    CHECK(h.due_checked >= static_cast<uint64_t>(kSoakCycles));

    // Finally: read the whole program image back through the real read path.
    // Each warp issues one x0-destination ALU op per register, so the operand
    // vectors the dispatch face presents are the GPRF's own answer, checked
    // against the reference by step().
    for (int w = 0; w < kNumWarps; w++) {
        h.prog[w].clear();
        h.pc[w] = 0;
        for (uint32_t r = 1; r <= 11; r++) {
            h.prog[w].push_back(alu_op(kAluAdd, 0, r, r));
        }
    }
    const uint64_t before = h.dispatch_checks;
    for (int i = 0; i < 300; i++) h.step();
    for (int w = 0; w < kNumWarps; w++) CHECK(h.pc[w] == h.prog[w].size());
    CHECK(h.dispatch_checks - before >= 8u * 11u);
}

// ===========================================================================
// A 1-0-1 preemption storm across both writeback ranks (§4.7)
// ===========================================================================

TEST_CASE("issue_cluster: every fixed result commits exactly once under an "
          "alternating-cycle port preemption", "[rtl][issue_cluster]") {
    // The pattern the registered stall is hardest on: an LDST-typed source
    // that presents on EVERY OTHER REAL CYCLE. Each preemption asserts the
    // equation on its own cycle and freezes the next, so the port alternates
    // between the arbitration cycle (the gather wins, a due fixed result is
    // pushed into the skid rank by its unit's own advance) and the frozen
    // cycle (the port is free and the skid rank drains). The claim under test
    // is the whole point of the second rank: NO fixed result is lost to the
    // overwrite, none is drained twice — once from `fx_*` and again from its
    // skid copy — and each unit's results reach the port in issue order.
    //
    // All three are running invariants of `step()` (`record_fixed_grant` for
    // the double-drain and ordering, `advance_fixed` for the loss), so this
    // arm's own job is to drive the pattern hard enough to reach them and then
    // assert the counts: every armed result drained, and a real share of them
    // drained from the skid rather than the result rank. A DUT with no skid
    // rank, or one that consumed the stall combinationally, fails on the loss
    // check within a few preemptions.
    Cluster h(tb_seed() ^ 0x1010u);
    h.model_fixed = true;
    for (int w = 0; w < 4; w++) {
        const uint32_t k = static_cast<uint32_t>(w);
        h.prog[w].push_back(lui(1, 0x1000u + k));
        h.prog[w].push_back(lui(2, 0x0020u + k));
        h.prog[w].push_back(mul_op(3, 1, 2));
        h.prog[w].push_back(sfu_op(4, 1, 2));
        h.prog[w].push_back(alu_op(kAluAdd, 5, 1, 2));
        h.prog[w].push_back(mul_op(6, 1, 2));
        h.prog[w].push_back(sfu_op(7, 1, 2));
        h.prog[w].push_back(alu_op(kAluAdd, 8, 1, 2));
        h.prog[w].push_back(mul_op(9, 1, 2));
        h.prog[w].push_back(sfu_op(10, 1, 2));
        h.prog[w].push_back(alu_op(kAluAdd, 11, 1, 2));
    }
    h.enable_only({0, 1, 2, 3});

    // The gather's destination is one no program reads, so it never enters the
    // reference image and can never collide with a program read at one GPRF
    // address (§7's input contract).
    h.gather_pkt.warp = 0;
    h.gather_pkt.dest = kGatherDest;
    h.gather_pkt.mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) h.gather_pkt.data.lane[i] = 0xC0DE0000u + i;

    const int kStormCycles = 900;
    for (int i = 0; i < kStormCycles; i++) {
        h.gather_force = (i % 2) == 0;   // 1-0-1, in REAL cycles: the
                                         // LDST-typed clients are freeze-exempt
        h.step();
    }
    h.gather_force = false;
    h.steps(400);                        // drain whatever is still in flight

    // Every program ran to completion and every writeback op's pending bit was
    // set once and cleared once.
    for (int w = 0; w < 4; w++) {
        INFO("warp " << w << " pc " << h.pc[w]);
        CHECK(h.pc[w] == h.prog[w].size());
        CHECK(h.pending(w) == 0u);
    }
    CHECK(h.sets == h.clears);
    CHECK(h.sets == 4u * 11u);

    // Both modeled units drained every result they armed — the no-loss and
    // no-duplication invariants say so cycle by cycle; these are the totals.
    for (int i = 0; i < 2; i++) {
        INFO("modeled unit " << i << " armed " << h.fixed[i].armed_total
                             << " drained " << h.fixed[i].drains);
        CHECK(h.fixed[i].armed_total == 4u * 3u);
        CHECK(h.fixed[i].drains == h.fixed[i].armed_total);
    }

    // The pattern must actually have reached the skid rank on both the modeled
    // faces and the composed ALU's, and must have popped a buffer on an
    // arbitration cycle — otherwise the arm proves nothing the unstalled
    // schedule would not already prove.
    INFO("frozen " << h.frozen_cycles << " arbitration " << h.arb_cycles
                   << " arbitration-cycle pops " << h.arb_cycle_pops
                   << " modeled skid drains " << h.skid_drains
                   << " ALU skid drains " << h.alu_skid_drains);
    CHECK(h.frozen_cycles > 0u);
    CHECK(h.arb_cycle_pops > 0u);
    CHECK(h.skid_drains > 0u);
    CHECK(h.alu_skid_drains > 0u);
}
