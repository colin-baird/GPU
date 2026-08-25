// Closed-loop smoke TB for sm_outer_cluster — the first DUT in the tree that
// runs REAL RV32 PROGRAMS. An instruction image is loaded through §4.1's port,
// a launch pulse goes out, and from there every word is fetched from the real
// BRAM, decoded by the real decode map, selected by the real §4.3 scan,
// collected through the real GPRF, executed on the real ALU / multiply /
// divide / SFU, arbitrated for the real single writeback port, and committed —
// with the real §2.6 divergence stack answering every JOIN and the real §4.2
// redirect closing the loop back to the PC file. There is no model of any
// stage anywhere in the path.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the issue pair, the
// front end and the divergence stack are all inside their exploration
// windows, so the directed L1 suite, the SVA and the L2/L3 rungs at this
// node's boundaries are owed once they settle).
//
// EVERY EXPECTATION IS HAND-DERIVED FROM THE SPEC — §2.1's instruction
// formats, §2.3's TLOOKUP, §2.6's divergence semantics and drain loop, §4.2's
// prediction and redirect policy, §4.3's issue bookkeeping, §4.5's unit-local
// encodings, §4.7's arbiter contract, §4.9's barrier, §6.2's launch, §6.3's
// argument preload, §6.4's identity CSRs and §6.5's ECALL retirement. The
// programs below are assembled from the field layouts, never from a
// disassembler; the expected results are computed by hand in the comments.
//
// ---------------------------------------------------------------------
// HOW AN ARCHITECTURAL RESULT IS OBSERVED
//
// The GPRF has no read port at this boundary, so results are read back the
// way the machine itself reads them: through the DISPATCH FACE. A PROBE
// instruction is `ADD x0, rs1, rs2` — a real ALU op that reads two registers,
// reserves no writeback slot (rd == x0) and sets no scoreboard bit — and its
// dispatch presentation carries `dp_op_a_q` / `dp_op_b_q`, which ARE
// `gprf_file`'s read-data registers for {warp, rs1} and {warp, rs2}. §8's
// pending discipline guarantees the probe cannot issue until its sources have
// committed, so what the face shows is the committed architectural value, per
// lane.
//
// THE DISPATCH RECORD IS AN EXACT ARCHITECTURAL TRACE, and that is what makes
// the divergence arms checkable. A wrong-path instruction can never reach the
// dispatch face: §4.3's branch shadow keeps a warp ineligible from the cycle
// it issues a shadow-setting op until that op resolves, so nothing younger of
// that warp issues inside the window a flush would kill. Every dispatch is
// therefore an architecturally executed instruction, and the per-warp sequence
// of `dp_bundle_q.pc` values is the program's real execution trace. The one
// exception is deliberate and bounded: ECALL is not shadow-setting, so a warp
// can dispatch up to three more instructions between its ECALL's selection and
// the retirement pulse three edges later — which is why every program below is
// padded with `ADDI x0, x0, 0` and every trace assertion checks the prefix
// through the ECALL.
//
// ---------------------------------------------------------------------
// THE STANDING INVARIANTS (checked on EVERY cycle of EVERY scenario)
//
//   ONE REDIRECT PER CYCLE (§4.2). The node's only glue is the redirect merge,
//   and the plain OR it uses is sound only because `reconv_stack`'s grant makes
//   the two claimants disjoint. `rdr_alu_valid && rdr_walk_valid` is therefore
//   asserted never to happen, and the merged payload is asserted to be the
//   claiming side's. This is the invariant the whole composition rests on.
//
//   AT MOST ONE DUE WRITEBACK ON THE SELECTED FACE (§4.7). `issue_cluster`
//   could only assert this against two TB-driven fixed clients; here all three
//   are REAL units against the real §4.3 binding bitmap, so the check finally
//   covers what it names. The face the lattice sees is the SELECTED one — the
//   skid rank `fxs_*` while the registered stall is high, the result rank
//   `fx_*` while it is low — and a selected fixed face may sit beside a due
//   divide only on a frozen cycle, the one coincidence the binding bitmap does
//   not exclude.
//
//   AT MOST ONE WRITEBACK GRANT, and the gather always wins tier 1 (§4.7). A
//   fixed grant names a client valid ON THE SELECTED FACE, so a drain that
//   lands on a frozen cycle is a skid-rank drain and one that lands on an
//   unfrozen cycle is a result-rank drain.
//
//   THE STALL IS REGISTERED (§4.7). `wb_stall_q` on cycle w is the §4.7 stall
//   equation evaluated on cycle w-1 — `an LDST-typed source is taking the port
//   AND a due reserved-slot writeback must hold`, over faces this boundary
//   exports in full, so the TB recomputes the equation each cycle and holds the
//   DUT to it one edge later. `was_frozen_q` is one rank further back. The
//   fourteen replicas are one flop's worth of state: the bank is all-zero or
//   all-ones, never mixed.
//
//   THE HEAD FACE AND ITS POP AGREE (§4.2/§4.3). At most one warp pops per
//   cycle; a pop names a warp whose head is valid; nothing pops on a FROZEN
//   cycle — a warp may still pop on the ARBITRATION cycle, which is a cycle
//   earlier; and NO WARP POPS WHILE INACTIVE (§6.2/§6.5).
//
//   EVERY WRITEBACK COMMITS EXACTLY ONCE (§4.7/§8). The committed rank runs
//   through a freeze, so a domain member that wrongly held (or wrongly did not)
//   shows up as a destination register committed twice or not at all.
//
//   NO PANIC (§4.8.1). Neither the issue-stage fault face nor the divergence
//   stack's fires in any scenario below — every program is a legal, correctly
//   instrumented one.
#include "catch.hpp"

#include "Vsm_outer_cluster.h"
#include "verilated.h"

#include "dispatch_tb_common.h"
#include "fetch_tb_common.h"
#include "issue_tb_common.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Unit;

namespace {

constexpr int kNumWarps = 8;
constexpr int kLanes = dispatch_tb::kLanes;
constexpr int kWords = 2048;          // §4.1's default image, in RV32 words

// The §4.7 fixed-client indices (dispatch_pkg's, restated).
constexpr int kFixedAlu = 0;
constexpr int kFixedMul = 1;
constexpr int kFixedSfu = 2;

// The synthetic gather traffic's destination: a register no program below
// reads, so it can never collide with a program read at one GPRF address
// (§7's input contract) and never enters an expected value.
constexpr uint32_t kGatherDest = 24;

// `sm_outer_cluster`'s STALL_REPL default — the width of the freeze replica
// bank this node passes through whole, and the floor its own elaboration guard
// enforces. Every replica is a copy of one flop, so the only legal images are
// all-zero and all-ones.
constexpr int kStallRepl = 14;
constexpr uint32_t kStallBank = (1u << kStallRepl) - 1u;

// ===========================================================================
// RV32 encoders — built from §2.1's field layouts
// ===========================================================================
// Nothing here is assembled by a tool: each function places the fields where
// the spec's format diagram puts them, so a word is what §2.1 says it is.

uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t rd, uint32_t opc) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
}

uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd,
                uint32_t opc) {
    return ((static_cast<uint32_t>(imm) & 0xFFFu) << 20) | (rs1 << 15) |
           (f3 << 12) | (rd << 7) | opc;
}

uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t opc) {
    return ((imm20 & 0xFFFFFu) << 12) | (rd << 7) | opc;
}

// The B-immediate is scattered [12|10:5|4:1|11] (§2.1).
uint32_t b_type(int32_t off, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t o = static_cast<uint32_t>(off);
    uint32_t w = opc | (f3 << 12) | (rs1 << 15) | (rs2 << 20);
    w |= ((o >> 12) & 1u) << 31;
    w |= ((o >> 5) & 0x3Fu) << 25;
    w |= ((o >> 1) & 0xFu) << 8;
    w |= ((o >> 11) & 1u) << 7;
    return w;
}

// The J-immediate is scattered [20|10:1|11|19:12] (§2.1).
uint32_t j_type(int32_t off, uint32_t rd, uint32_t opc) {
    const uint32_t o = static_cast<uint32_t>(off);
    uint32_t w = opc | (rd << 7);
    w |= ((o >> 20) & 1u) << 31;
    w |= ((o >> 1) & 0x3FFu) << 21;
    w |= ((o >> 11) & 1u) << 20;
    w |= ((o >> 12) & 0xFFu) << 12;
    return w;
}

// ---- RV32I / RV32M ---------------------------------------------------------
uint32_t addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, 0x13);
}
uint32_t andi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 7, rd, 0x13);
}
uint32_t add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 0, rd, 0x33);
}
uint32_t sub(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x20, rs2, rs1, 0, rd, 0x33);
}
uint32_t lui(uint32_t rd, uint32_t imm20) { return u_type(imm20, rd, 0x37); }
uint32_t mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x01, rs2, rs1, 0, rd, 0x33);
}
uint32_t divu(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x01, rs2, rs1, 5, rd, 0x33);
}
uint32_t beq(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, 0, 0x63);
}
uint32_t bne(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, 1, 0x63);
}
uint32_t bltu(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, 6, 0x63);
}
uint32_t jal(uint32_t rd, int32_t off) { return j_type(off, rd, 0x6F); }
uint32_t ecall() { return 0x73u; }
// A word that decodes, dispatches and changes nothing: rd is x0, so it takes
// no writeback slot and sets no scoreboard bit. The image's filler, and the
// pad after every ECALL (header).
uint32_t nop() { return addi(0, 0, 0); }

// ---- §6.4's identity CSRs (CSRRS rd, csr, x0 — the one accepted form) ------
constexpr uint32_t kCsrWarpId = 0xC00;
constexpr uint32_t kCsrLaneId = 0xC01;
constexpr uint32_t kCsrNumWarps = 0xC02;
uint32_t csrrs(uint32_t rd, uint32_t csr) {
    return i_type(static_cast<int32_t>(csr), 0, 2, rd, 0x73);
}

// ---- the custom opcodes (§2.2-§2.6) ---------------------------------------
// custom-0 funct3 5 / 6: SETRPC (a B-format immediate — the reconvergence
// address is pc + imm) and JOIN. custom-2 funct3 0: BARRIER.
uint32_t setrpc(int32_t off) { return b_type(off, 0, 0, 5, 0x0B); }
uint32_t join_op() { return i_type(0, 0, 6, 0, 0x0B); }
uint32_t barrier() { return i_type(0, 0, 0, 0, 0x5B); }
// custom-1 funct3 0: TLOOKUP rd <- table[rs1 + sext(imm12)] (§2.3).
uint32_t tlookup(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, 0x2B);
}

// ---- the SFU table image (§2.3.3) ------------------------------------------
// Only the raw word region is loaded: TLOOKUP takes the raw path before any
// descriptor is consulted (§2.3), so the descriptors are irrelevant here.
constexpr uint32_t kSfuRawWords = 64;
uint32_t raw_pat(uint32_t word) { return 0xC0DE0000u | (word * 257u); }

// ===========================================================================
// The observation records
// ===========================================================================

// One dispatch presentation: the bundle's identity plus the two operand
// vectors `gprf_file` read for it.
struct Disp {
    uint64_t cycle = 0;
    Bundle b;
    LaneVec a;
    LaneVec c;
};

// One redirect the §4.2 channel carried, and which of the two claimants owned
// it (header: the merge's whole soundness argument).
struct Redirect {
    uint64_t cycle = 0;
    uint32_t warp = 0;
    uint32_t target = 0;
    bool from_walk = false;
};

// One cycle of the arbiter's committed rank — the §8 scoreboard-clear pulse,
// which is what "this writeback landed" means at this boundary.
struct Commit {
    uint64_t cycle = 0;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    bool frozen = false;
};

class Sm {
public:
    Vsm_outer_cluster d;

    std::vector<uint32_t> imem;
    std::vector<Disp> disp;
    std::vector<Redirect> redirects;
    std::vector<Commit> commits;
    // Every distinct value warp w's §2.6 active mask took, in order.
    std::vector<uint32_t> mask_trace[kNumWarps];
    uint32_t pops[kNumWarps] = {};

    uint32_t prev_hd0 = 0;
    uint32_t prev_hd1 = 0;
    uint32_t prev_pop = 0;

    // The §4.7 stall history the registration check is written against: the
    // equation this TB recomputed on the previous cycle, and the previous
    // image of the freeze bit itself (the rank `was_frozen_q` must carry).
    bool have_prev = false;
    bool prev_equation = false;
    bool prev_frozen = false;

    uint64_t cycle = 0;
    uint64_t stall_cycles = 0;     // cycles the domain was FROZEN
    uint64_t arb_cycles = 0;       // cycles the stall EQUATION held
    uint64_t issues_on_arb = 0;    // issues that landed on an arbitration cycle
    uint64_t skid_drains = 0;      // fixed grants taken off the skid rank
    uint64_t result_drains = 0;    // fixed grants taken off the result rank
    uint64_t due_checked = 0;
    uint32_t fx_seen = 0;          // OR of every fx_valid_q image observed
    uint32_t fxs_seen = 0;         // OR of every fxs_valid_q image observed
    bool saw_div_busy = false;

    // Synthetic §4.7 gather traffic (the only way this TB can induce a
    // writeback stall: an LDST-typed source taking the port while a due
    // reserved-slot writeback must hold — `wb_arbiter`'s own definition).
    bool gather_auto = false;
    bool gather_present = false;

    Sm() : imem(kWords, nop()) {}

    void tick() { fetch_tb::tick(d); }

    void idle_inputs() {
        d.lch_valid = 0;
        d.lch_pc = 0;
        d.lch_warps = 0;
        d.im_we = 0;
        d.im_waddr = 0;
        d.im_wdata = 0;
        d.pl_we = 0;
        d.pl_warp = 0;
        d.pl_reg = 0;
        d.pl_data = 0;
        d.tl_wen = 0;
        d.tl_addr = 0;
        d.tl_data = 0;
        // Every un-composed producer at its idle-legal value: empty FIFOs, no
        // pushes, a quiescent SMEM store path and no TMEM row-parity conflict
        // (§4.3's gates all open).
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
        d.wbr_valid_q = 0;
        d.wbr_warp_q = 0;
        d.wbr_dest_q = 0;
        d.wbr_mask_q = 0;
        for (int i = 0; i < kLanes; i++) d.wbr_data_q[i] = 0;
        d.swb_valid_q = 0;
        d.swb_warp_q = 0;
        d.swb_dest_q = 0;
        for (int i = 0; i < kLanes; i++) d.swb_data_q[i] = 0;
        for (int i = 0; i < kLanes; i++) d.tm_row[i] = 0;
        d.panic_issue_inhibit = 0;
        d.fl_flush = 0;
    }

    void write_word(uint32_t pc, uint32_t instr) {
        imem[(pc >> 2) & (kWords - 1)] = instr;
    }

    void write_program(uint32_t base, const std::vector<uint32_t>& words) {
        for (size_t i = 0; i < words.size(); i++) {
            write_word(base + static_cast<uint32_t>(i) * 4u, words[i]);
        }
    }

    // §6.6's power-up, then §4.1's image load. The load runs WHILE reset is
    // held: the image BRAM has no reset (its contents are its power-up state),
    // and holding reset keeps the round-robin pointer at its origin. Every
    // address is written so a speculative fetch anywhere reads a legal
    // non-control word rather than the power-up zero, which is INVALID (§2).
    void bring_up() {
        idle_inputs();
        d.rst_n = 0;
        tick();
        for (int a = 0; a < kWords; a++) {
            d.im_we = 1;
            d.im_waddr = a;
            d.im_wdata = imem[a];
            tick();
        }
        d.im_we = 0;
        tick();
        d.rst_n = 1;
        d.eval();
        have_prev = false;
    }

    // §6.3's argument preload: one whole-warp register per pulse, the value
    // replicated to every lane. Legal only from machine-idle, and never with
    // pl_reg == 0 (the §7 x0 discard is the driver's).
    void preload(uint32_t warp, uint32_t reg, uint32_t value) {
        REQUIRE(reg != 0u);
        d.pl_we = 1;
        d.pl_warp = warp;
        d.pl_reg = reg;
        d.pl_data = value;
        tick();
        d.pl_we = 0;
        d.pl_reg = 0;
        d.eval();
        have_prev = false;   // a raw tick left no comparable previous cycle
    }

    void preload_all(uint32_t warps, uint32_t reg, uint32_t value) {
        for (int w = 0; w < kNumWarps; w++) {
            if ((warps >> w) & 1u) preload(static_cast<uint32_t>(w), reg, value);
        }
    }

    // §2.3.3's host image load, one word per cycle while the unit is idle.
    void load_sfu_table() {
        for (uint32_t w = 0; w < kSfuRawWords; w++) {
            d.tl_wen = 1;
            d.tl_addr = w;
            d.tl_data = raw_pat(w);
            tick();
        }
        d.tl_wen = 0;
        d.eval();
        have_prev = false;   // a raw tick left no comparable previous cycle
    }

    // §6.2 step 4's launch pulse. One pulse, three consumers.
    void launch(uint32_t warps, uint32_t start_pc) {
        d.lch_valid = 1;
        d.lch_warps = warps;
        d.lch_pc = start_pc;
        step();
        d.lch_valid = 0;
        d.lch_warps = 0;
        d.eval();
    }

    // =====================================================================
    // §4.7's arbiter view, recomputed from the faces this boundary exports
    // =====================================================================
    // The freeze itself, off replica 0. Every consumer inside takes one index
    // of the bank and the bank is one flop's worth of state, so the whole
    // vector agrees; `check_invariants` asserts that rather than assuming it.
    bool frozen() const { return (d.wb_stall_q & 1u) != 0u; }

    // The arbiter's own classification terms (`wb_arbiter`'s contract, §4.7):
    // an LDST-typed source presenting, the SELECTED fixed face — the skid rank
    // while frozen, the result rank while not — and a divide whose reserved
    // slot is this cycle.
    bool ldst_present() const { return d.wbr_valid_q || d.swb_valid_q; }
    uint32_t sel_valid() const {
        return frozen() ? static_cast<uint32_t>(d.fxs_valid_q)
                        : static_cast<uint32_t>(d.fx_valid_q);
    }
    bool div_due() const { return d.dv_valid_q && d.dv_due_q; }

    // §4.7's stall equation, evaluated on THIS cycle: an LDST-typed source
    // takes the port while a due reserved-slot writeback must hold. The freeze
    // it causes lands one edge later, which is the claim `check_invariants`
    // holds the DUT to.
    bool stall_equation() const {
        return ldst_present() && ((sel_valid() != 0u) || div_due());
    }

    // =====================================================================
    // The standing per-cycle invariants (header)
    // =====================================================================
    void check_invariants() {
        // §4.2's single redirect channel, and the disjointness the node's
        // plain-OR merge rests on.
        if (d.rdr_alu_valid && d.rdr_walk_valid) {
            INFO("cycle " << cycle);
            FAIL("both redirect claimants asserted on one cycle — the "
                 "reconvergence stack's channel grant failed");
        }
        const bool any_rdr = d.rdr_alu_valid || d.rdr_walk_valid;
        if ((d.rdr_valid != 0) != any_rdr) {
            INFO("cycle " << cycle);
            FAIL("the merged redirect valid disagrees with its claimants");
        }

        // §4.7's freeze is ONE FLOP, replicated. A bank that is neither all-
        // zero nor all-ones means a consumer is reading a differently-timed or
        // differently-gated copy of the stall — the failure mode the replica
        // bank exists to make impossible, and the one a single-index read at
        // this boundary would never see.
        const uint32_t bank = static_cast<uint32_t>(d.wb_stall_q);
        if (bank != 0u && bank != kStallBank) {
            INFO("cycle " << cycle << " wb_stall_q=" << bank
                          << " expected 0 or " << kStallBank
                          << " (STALL_REPL " << kStallRepl << ")");
            FAIL("the freeze replica bank is not uniform");
        }
        const bool is_frozen = frozen();

        // §4.7's REGISTERED stall: the equation evaluated on the previous
        // cycle IS this cycle's freeze. Checked in both directions, so a
        // freeze that arrived a cycle early (a combinational cone) and one
        // that arrived a cycle late (a second rank) both fail.
        if (have_prev && is_frozen != prev_equation) {
            INFO("cycle " << cycle << " wb_stall_q=" << is_frozen
                          << " equation(cycle-1)=" << prev_equation
                          << " ldst=" << ldst_present()
                          << " sel_valid=" << sel_valid()
                          << " div_due=" << div_due());
            FAIL("the registered writeback stall does not carry the previous "
                 "cycle's stall equation");
        }
        // The dedup rank is one further back (§4.7's once-per-presentation
        // key): `was_frozen_q` is the PREVIOUS edge's freeze, not the raw
        // arbitration event.
        if (have_prev && (d.was_frozen_q != 0) != prev_frozen) {
            INFO("cycle " << cycle << " was_frozen_q=" << int(d.was_frozen_q)
                          << " wb_stall_q(cycle-1)=" << prev_frozen);
            FAIL("was_frozen_q does not carry the previous cycle's freeze");
        }

        // §4.7: at most one DUE writeback presents at the arbiter, on the
        // SELECTED face — now with all three fixed clients real. The skid rank
        // is what the arbiter sees while frozen, so checking `fx_valid_q`
        // unconditionally would both miss a two-client skid image and flag a
        // legal stale result-rank copy sitting behind a live skid entry.
        const uint32_t sel = sel_valid();
        if (__builtin_popcount(sel) > 1) {
            INFO("cycle " << cycle << " frozen=" << is_frozen
                          << " fx_valid_q=" << int(d.fx_valid_q)
                          << " fxs_valid_q=" << int(d.fxs_valid_q));
            FAIL("more than one fixed client presented on the selected face");
        }
        // Fixed-vs-due-divide coincidence is confined to the stall boundary:
        // a held due on the skid rank beside a divide that came due during the
        // lag cycle. On an UNFROZEN cycle the §4.3 bitmap excludes it outright.
        if (sel != 0u && div_due() && !is_frozen) {
            INFO("cycle " << cycle << " fx_valid_q=" << int(d.fx_valid_q)
                          << " dv_valid_q=" << int(d.dv_valid_q)
                          << " dv_due_q=" << int(d.dv_due_q));
            FAIL("a due fixed writeback and a due divide coincided on an "
                 "unfrozen cycle");
        }
        due_checked++;

        // §4.7's port: one grant per cycle, and tier 1 always wins.
        const int grants = static_cast<int>(d.wbr_accept) +
                           static_cast<int>(d.swb_take) +
                           __builtin_popcount(d.fx_take) +
                           static_cast<int>(d.dv_take);
        if (grants > 1) {
            INFO("cycle " << cycle);
            FAIL("the writeback port granted more than one client");
        }
        if (d.wbr_valid_q && !d.wbr_accept) {
            INFO("cycle " << cycle);
            FAIL("the gather file presented and did not win tier 1");
        }
        // A fixed grant names a client valid ON THE SELECTED FACE. Frozen, that
        // is the skid rank — the held loser draining while the domain around it
        // does not move; unfrozen, the result rank. A grant against the other
        // rank would drain an entry the arbiter is not presenting.
        if ((static_cast<uint32_t>(d.fx_take) & ~sel) != 0u) {
            INFO("cycle " << cycle << " frozen=" << is_frozen
                          << " fx_take=" << int(d.fx_take)
                          << " fx_valid_q=" << int(d.fx_valid_q)
                          << " fxs_valid_q=" << int(d.fxs_valid_q));
            FAIL("a fixed grant named a client the arbiter was not presenting");
        }
        if (d.fx_take != 0u && ldst_present()) {
            INFO("cycle " << cycle);
            FAIL("a fixed client won the port against an LDST-typed source");
        }

        // §4.3/§4.2: one pop per cycle, only from a warp with a valid head,
        // only from a RESIDENT warp, and never on a frozen cycle.
        const uint32_t pop = d.hd_pop;
        if ((pop & (pop - 1u)) != 0u) {
            INFO("cycle " << cycle << " hd_pop=" << pop);
            FAIL("more than one warp popped its buffer in one cycle");
        }
        if ((pop & ~static_cast<uint32_t>(d.hd0_valid_q)) != 0u) {
            INFO("cycle " << cycle << " pop=" << pop
                          << " hd0=" << int(d.hd0_valid_q)
                          << " hd1=" << int(d.hd1_valid_q)
                          << " prev_hd0=" << prev_hd0
                          << " prev_hd1=" << prev_hd1
                          << " prev_pop=" << prev_pop
                          << " full=" << int(d.ib_full_q)
                          << " active=" << int(d.active_q)
                          << " rdr=" << int(d.rdr_valid)
                          << " stall=" << int(is_frozen));
            FAIL("a pop named a warp whose head face was invalid");
        }
        if ((pop & ~static_cast<uint32_t>(d.active_q)) != 0u) {
            INFO("cycle " << cycle << " hd_pop=" << pop
                          << " active_q=" << int(d.active_q));
            FAIL("an INACTIVE warp issued");
        }
        // The scheduler is a freeze-domain member, so it holds on the FROZEN
        // cycle — the cycle `wb_stall_q` reads high. The arbitration cycle one
        // edge earlier is an ordinary issue cycle: the scheduler has not seen
        // the collision yet and a pop there is legal, which is exactly the
        // schedule change the registered stall makes.
        if (is_frozen && pop != 0u) {
            INFO("cycle " << cycle << " hd_pop=" << pop);
            FAIL("a warp issued on a frozen cycle");
        }

        // §4.8.1: no legal program below faults, on either face.
        if (d.pf_valid_q) {
            INFO("cycle " << cycle << " cause " << int(d.pf_cause_q)
                          << " warp " << int(d.pf_warp_q));
            FAIL("the issue stage raised a fault");
        }
        if (d.pn_valid) {
            INFO("cycle " << cycle << " cause " << int(d.pn_cause)
                          << " warp " << int(d.pn_warp));
            FAIL("the divergence stack raised a panic");
        }
    }

    void observe() {
        const bool is_frozen = frozen();
        if (is_frozen) stall_cycles++;
        if (stall_equation()) {
            arb_cycles++;
            if (d.hd_pop != 0u) issues_on_arb++;
        }
        if (d.fx_take != 0u) {
            if (is_frozen) {
                skid_drains++;
            } else {
                result_drains++;
            }
        }
        fx_seen |= d.fx_valid_q;
        fxs_seen |= d.fxs_valid_q;
        if (d.dv_busy_q) saw_div_busy = true;

        // The §8 scoreboard-clear pulse: one record per cycle the port
        // committed. The committed rank is OUTSIDE the freeze, so records land
        // on frozen cycles too — that is how a held loser drains.
        if (d.cmt_valid_q) {
            Commit c;
            c.cycle = cycle;
            c.warp = d.cmt_warp_q;
            c.dest = d.cmt_dest_q;
            c.mask = d.cmt_mask_q;
            c.frozen = is_frozen;
            commits.push_back(c);
        }

        if (d.rdr_valid) {
            Redirect r;
            r.cycle = cycle;
            r.warp = d.rdr_warp;
            r.target = d.rdr_target;
            r.from_walk = d.rdr_walk_valid != 0;
            redirects.push_back(r);
        }

        // One record per DISPATCHED instruction. The operand collector is a
        // freeze-domain member and holds its rank on a frozen cycle, so the
        // face repeats for exactly the frozen cycles of a hold; recording on
        // the cycles the REGISTERED stall is low counts each presentation once.
        // Keying this on the arbitration event instead would drop the first
        // cycle of every hold and record its last one twice.
        if (d.dp_valid_q && !is_frozen) {
            Disp e;
            e.cycle = cycle;
            uint32_t words[dispatch_tb::kBundleWords];
            for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
                words[i] = d.dp_bundle_q[i];
            }
            e.b = dispatch_tb::unpack_bundle(words);
            e.a = dispatch_tb::get_wide(d.dp_op_a_q);
            e.c = dispatch_tb::get_wide(d.dp_op_b_q);
            disp.push_back(e);
        }

        for (int w = 0; w < kNumWarps; w++) {
            if ((d.hd_pop >> w) & 1u) pops[w]++;
            const uint32_t m = d.mask_q[w];
            if (mask_trace[w].empty() || mask_trace[w].back() != m) {
                mask_trace[w].push_back(m);
            }
        }
    }

    // The storm's duty cycle: the gather holds the port for nine cycles out of
    // twelve, so a reserved-slot writeback coming due almost anywhere in the
    // program is held and freezes the machine — and the three-cycle release
    // window is what keeps the storm a stall rather than a deadlock.
    void drive() {
        if (gather_auto) gather_present = (cycle % 12u) < 9u;
        d.wbr_valid_q = gather_present ? 1 : 0;
        if (gather_present) {
            d.wbr_warp_q = 0;
            d.wbr_dest_q = kGatherDest;
            d.wbr_mask_q = 0xFFFFFFFFu;
            for (int i = 0; i < kLanes; i++) {
                d.wbr_data_q[i] = 0xF00D0000u + static_cast<uint32_t>(i);
            }
        }
    }

    void step() {
        drive();
        d.eval();
        check_invariants();
        observe();
        const bool took_gather = d.wbr_accept != 0;
        prev_hd0 = d.hd0_valid_q;
        prev_hd1 = d.hd1_valid_q;
        prev_pop = d.hd_pop;
        prev_equation = stall_equation();
        prev_frozen = frozen();
        have_prev = true;
        tick();
        d.eval();
        if (took_gather) gather_present = false;
        cycle++;
    }

    void steps(int n) {
        for (int i = 0; i < n; i++) step();
    }

    // Runs until §6.5's termination condition stands, returning the cycle
    // count it took. Fails the scenario rather than hanging.
    uint64_t run_to_completion(int budget) {
        const uint64_t start = cycle;
        for (int i = 0; i < budget; i++) {
            if (d.all_inactive) return cycle - start;
            step();
        }
        std::string why = "still resident:";
        for (int w = 0; w < kNumWarps; w++) {
            if ((d.active_q >> w) & 1u) {
                why += " w" + std::to_string(w) + "(diag=" +
                       std::to_string((d.diag_q >> (5 * w)) & 0x1Fu) +
                       ",pops=" + std::to_string(pops[w]) + ")";
            }
        }
        INFO(why);
        FAIL("the machine never reached §6.5's all-inactive condition");
        return 0;
    }

    // =====================================================================
    // Readback helpers
    // =====================================================================
    const Disp* find(uint32_t warp, uint32_t pc) const {
        for (const Disp& e : disp) {
            if (e.b.warp == warp && e.b.pc == pc) return &e;
        }
        return nullptr;
    }

    // The per-warp sequence of dispatched PCs, truncated at (and including)
    // the ECALL — the header's bounded post-ECALL window is excluded.
    std::vector<uint32_t> trace(uint32_t warp, uint32_t ecall_pc) const {
        std::vector<uint32_t> t;
        for (const Disp& e : disp) {
            if (e.b.warp != warp) continue;
            t.push_back(e.b.pc);
            if (e.b.pc == ecall_pc) break;
        }
        return t;
    }
};

// A probe's two operand vectors against per-lane expectations. Reported once
// with the first differing lane rather than 32 passing CHECKs.
void expect_operands(const Disp* e, const char* what,
                     const std::vector<uint32_t>& want_a,
                     const std::vector<uint32_t>& want_b) {
    REQUIRE(e != nullptr);
    for (int l = 0; l < kLanes; l++) {
        if (e->a.lane[l] != want_a[l] || e->c.lane[l] != want_b[l]) {
            INFO(what << ": lane " << l << " op_a=" << e->a.lane[l] << " (want "
                      << want_a[l] << ") op_b=" << e->c.lane[l] << " (want "
                      << want_b[l] << ")");
            FAIL("a probe read a value the program did not compute");
        }
    }
}

std::vector<uint32_t> splat(uint32_t v) {
    return std::vector<uint32_t>(kLanes, v);
}

// How many times the arbiter's committed rank named one GPRF row. §4.7's port
// commits a reserved writeback exactly once: the skid rank re-presents an entry
// the overwrite discarded, never one already granted, and the divide's slot
// clear is exempt from the freeze so a granted divide is never re-presented.
int commit_count(const Sm& m, uint32_t warp, uint32_t dest) {
    int n = 0;
    for (const Commit& c : m.commits) {
        if (c.warp == warp && c.dest == dest) n++;
    }
    return n;
}

// A straight-line program dispatches each of its PCs once per warp. A face
// held through a freeze and recorded on the wrong rank shows up here as a
// repeat, which the ordered trace comparison alone would report only as a
// length mismatch.
void expect_dispatched_once(const Sm& m, uint32_t warp,
                            const std::vector<uint32_t>& pcs) {
    for (uint32_t pc : pcs) {
        int n = 0;
        for (const Disp& e : m.disp) {
            if (e.b.warp == warp && e.b.pc == pc) n++;
        }
        if (n != 1) {
            INFO("warp " << warp << " pc 0x" << std::hex << pc << std::dec
                         << " dispatched " << n << " times");
            FAIL("a straight-line instruction did not dispatch exactly once");
        }
    }
}

std::vector<uint32_t> lane_index() {
    std::vector<uint32_t> v(kLanes);
    for (int l = 0; l < kLanes; l++) v[l] = static_cast<uint32_t>(l);
    return v;
}

}  // namespace

// ===========================================================================
// S0 — reset, and the smallest whole program
// ===========================================================================

TEST_CASE("SmOuterCluster: reset leaves the whole machine idle",
          "[rtl][sm_outer_cluster]") {
    // §6.6: no launch means no residency, so nothing is fetched, nothing
    // decodes, nothing issues and nothing arbitrates — whatever the image
    // holds.
    Sm m;
    m.write_word(0x100, addi(1, 0, 5));
    m.bring_up();
    CHECK(m.d.active_q == 0u);
    CHECK(m.d.all_inactive == 1);
    m.steps(8);
    CHECK(m.d.fd_valid_q == 0);
    CHECK(m.d.hd0_valid_q == 0u);
    CHECK(m.d.is_valid_q == 0);
    CHECK(m.d.dp_valid_q == 0);
    // §4.7's two writeback ranks and the two ranks of stall history are all
    // resettable state (rule 5): an idle machine holds nothing on either the
    // result rank or the SKID rank behind it, and neither rank of the freeze
    // is armed. `fxs_valid_q` is the one of the four an X-initialised flop
    // could carry silently — nothing downstream reads it while the arbiter is
    // unfrozen, so only an explicit check catches it.
    CHECK(m.d.fx_valid_q == 0u);
    CHECK(m.d.fxs_valid_q == 0u);
    CHECK(m.d.dv_busy_q == 0);
    CHECK(m.d.wb_stall_q == 0u);
    CHECK(m.d.was_frozen_q == 0);
    CHECK(m.d.rdr_valid == 0);
    CHECK(m.disp.empty());
    CHECK(m.commits.empty());
    CHECK(m.stall_cycles == 0u);
    CHECK(m.due_checked >= 8u);
}

TEST_CASE("SmOuterCluster: one warp runs an ADDI/ADD chain to retirement",
          "[rtl][sm_outer_cluster]") {
    // The whole outer loop, end to end, on the smallest program that uses it:
    // a preloaded argument (§6.3), two dependent ALU ops through the real
    // scoreboard, a probe that reads both results back through the real GPRF
    // read path, and §6.5's ECALL.
    //
    //   x1 = 5 (preloaded)
    //   0x100  ADDI x2, x1, 3   -> 8
    //   0x104  ADD  x3, x2, x1  -> 13
    //   0x108  ADD  x0, x3, x2   (probe: 13, 8)
    //   0x10C  ECALL
    Sm m;
    m.write_program(0x100, {addi(2, 1, 3), add(3, 2, 1), add(0, 3, 2), ecall(),
                            nop(), nop(), nop(), nop()});
    m.bring_up();
    m.preload(4, 1, 5);
    m.launch(1u << 4, 0x100);

    const uint64_t took = m.run_to_completion(512);
    CHECK(m.d.all_inactive == 1);
    CHECK(m.d.active_q == 0u);

    expect_operands(m.find(4, 0x108), "S0 probe", splat(13u), splat(8u));
    CHECK(m.trace(4, 0x10C) ==
          std::vector<uint32_t>({0x100u, 0x104u, 0x108u, 0x10Cu}));

    // A plausible cycle count. The floor is structural: fetch and decode are
    // one registered edge each, the issue stage is three ranks, operand
    // collect and the GPRF read two more, and §8 makes each dependent op wait
    // for its producer's commit (§4.7's ALU offset is 8 from the ELIG rank).
    // Four instructions with two RAW chains cannot finish in fewer than a few
    // tens of cycles, and nothing here can take hundreds.
    INFO("cycles to retirement: " << took);
    CHECK(took > 20u);
    CHECK(took < 200u);
    CHECK(m.redirects.empty());
    CHECK((m.fx_seen & (1u << kFixedAlu)) != 0u);
}

// ===========================================================================
// S1 — branches: the redirect path and the branch shadow (§4.2/§4.3)
// ===========================================================================

TEST_CASE("SmOuterCluster: taken and not-taken branches steer the real PC file",
          "[rtl][sm_outer_cluster]") {
    // §4.2's static policy is "forward conditional: not taken; backward
    // conditional: taken", and the ALU redirects iff the predicted next PC
    // differs from the actual one. This program contains one of each outcome:
    //
    //   x1 = x2 = 1, x7 = 3 (preloaded)
    //   0x200  BEQ  x1, x2, +8   taken FORWARD  -> predicted 0x204, actual
    //                            0x208: MISPREDICT, redirect to 0x208
    //   0x204  ADDI x5, x0, 0xBA  the wrong path — must never dispatch, and
    //                             must never reach x5
    //   0x208  ADDI x5, x0, 0x11
    //   0x20C  ADDI x7, x7, -1    loop body
    //   0x210  BNE  x7, x0, -4    taken BACKWARD -> predicted 0x20C, actual
    //                             0x20C: correct, NO redirect (x7 = 2, 1)
    //                             not taken at x7 = 0 -> MISPREDICT to 0x214
    //   0x214  ADD  x0, x5, x7    probe: 0x11, 0
    //   0x218  ECALL
    Sm m;
    m.write_program(0x200, {beq(1, 2, 8), addi(5, 0, 0xBA), addi(5, 0, 0x11),
                            addi(7, 7, -1), bne(7, 0, -4), add(0, 5, 7),
                            ecall(), nop(), nop(), nop(), nop()});
    m.bring_up();
    m.preload(1, 1, 1);
    m.preload(1, 2, 1);
    m.preload(1, 7, 3);
    m.launch(1u << 1, 0x200);
    m.run_to_completion(1024);

    // The wrong-path word never became an architectural instruction, and the
    // loop ran exactly three times.
    CHECK(m.find(1, 0x204) == nullptr);
    expect_operands(m.find(1, 0x214), "S1 probe", splat(0x11u), splat(0u));
    CHECK(m.trace(1, 0x218) ==
          std::vector<uint32_t>({0x200u, 0x208u, 0x20Cu, 0x210u, 0x20Cu,
                                 0x210u, 0x20Cu, 0x210u, 0x214u, 0x218u}));

    // Exactly the two mispredicts, both through the ALU's claim on the
    // channel, and the shadow clear that follows each one comes back from
    // fetch (`rdz_clear`) rather than from the ALU's correct-resolve pulse.
    REQUIRE(m.redirects.size() == 2u);
    CHECK(m.redirects[0].target == 0x208u);
    CHECK(m.redirects[0].from_walk == false);
    CHECK(m.redirects[0].warp == 1u);
    CHECK(m.redirects[1].target == 0x214u);
    CHECK(m.redirects[1].from_walk == false);
}

// ===========================================================================
// S2/S3/S4 — the three units this composition adds to the loop
// ===========================================================================

TEST_CASE("SmOuterCluster: a MULTIPLY commits through the FIXED_MUL client",
          "[rtl][sm_outer_cluster]") {
    // §4.5's RV32M MUL on the real `multiply_unit`, presenting at the §4.7
    // slot the §4.3 bitmap reserved for it (offset 15) — a claim that was a
    // TB obligation while that client was driven from outside `issue_cluster`
    // and is now the unit's own.
    //
    //   x1 = 7, x2 = 6  ->  x3 = 42
    Sm m;
    m.write_program(0x300, {mul(3, 1, 2), add(0, 3, 1), ecall(),
                            nop(), nop(), nop(), nop()});
    m.bring_up();
    m.preload(0, 1, 7);
    m.preload(0, 2, 6);
    m.launch(1u << 0, 0x300);
    m.run_to_completion(512);

    expect_operands(m.find(0, 0x304), "S2 probe", splat(42u), splat(7u));
    CHECK(m.trace(0, 0x308) ==
          std::vector<uint32_t>({0x300u, 0x304u, 0x308u}));
    CHECK((m.fx_seen & (1u << kFixedMul)) != 0u);
}

TEST_CASE("SmOuterCluster: a DIVIDE commits through the divide slot",
          "[rtl][sm_outer_cluster]") {
    // §4.6's iterative divide: the unit occupies its warp for hundreds of
    // cycles and the §4.3 DIVIDE gate holds the warp behind it, so this arm
    // also proves the machine survives a long-latency op without the front end
    // running away — the buffer fills, `ib_full_q` stands and fetch parks.
    //
    //   x1 = 100, x2 = 7  ->  DIVU x3 = 14
    Sm m;
    m.write_program(0x300, {divu(3, 1, 2), add(0, 3, 2), ecall(),
                            nop(), nop(), nop(), nop()});
    m.bring_up();
    m.preload(3, 1, 100);
    m.preload(3, 2, 7);
    m.launch(1u << 3, 0x300);
    const uint64_t took = m.run_to_completion(2048);

    expect_operands(m.find(3, 0x304), "S3 probe", splat(14u), splat(7u));
    CHECK(m.saw_div_busy);
    // The unit really did hold the port's divide slot, and the §4.3 DIVIDE
    // gate really did hold the warp behind it.
    CHECK((m.trace(3, 0x308u) ==
           std::vector<uint32_t>({0x300u, 0x304u, 0x308u})));
    // NOT a check against §4.7's reserved slot at offset 279: that is the
    // unit's WORST case, and §4.6's radix-2 early-out plus §4.7's opportunistic
    // drain let a small quotient reach the port long before its deadline. What
    // is structural is the floor — the iterative unit cannot beat its own
    // per-group compute — and the ceiling, which is the reservation.
    INFO("cycles to retirement: " << took);
    CHECK(took > 40u);
    CHECK(took < 400u);
}

TEST_CASE("SmOuterCluster: a TLOOKUP reads the host-loaded SFU table",
          "[rtl][sm_outer_cluster]") {
    // §2.3's raw path on the real `sfu_unit`, fed by the real §2.3.3 load
    // face: rd <- table[rs1 + sext(imm12)]. rs1 is warp-uniform here (§6.3
    // replicates the preloaded argument to every lane), so every lane reads
    // word 5 + 3 = 8.
    Sm m;
    m.write_program(0x300, {tlookup(3, 1, 3), add(0, 3, 1), ecall(),
                            nop(), nop(), nop(), nop()});
    m.bring_up();
    m.load_sfu_table();
    m.preload(2, 1, 5);
    m.launch(1u << 2, 0x300);
    m.run_to_completion(512);

    expect_operands(m.find(2, 0x304), "S4 probe", splat(raw_pat(8)), splat(5u));
    CHECK((m.fx_seen & (1u << kFixedSfu)) != 0u);
}

// ===========================================================================
// S5 — the §6.4 identity CSRs
// ===========================================================================

TEST_CASE("SmOuterCluster: the identity CSRs read their constant vectors",
          "[rtl][sm_outer_cluster]") {
    // §6.4: warp_id is the bundle's own warp tag broadcast to every lane,
    // lane_id is the hardwired 0..31 index, and num_warps is the LAUNCHED warp
    // count — the population count of the §6.2 launch mask, not the elaborated
    // NUM_WARPS geometry. None costs a GPRF read, and all three take the
    // ordinary writeback path — so the probes below read them back out of the
    // register file, which is where they must have landed.
    //
    // The launch mask here names ONE warp, so a machine answering with its own
    // warp-count parameter reads 8 where the launched count is 1.
    Sm m;
    m.write_program(0x400, {csrrs(1, kCsrWarpId), csrrs(2, kCsrLaneId),
                            csrrs(3, kCsrNumWarps), add(0, 1, 2), add(0, 3, 1),
                            ecall(), nop(), nop(), nop(), nop()});
    m.bring_up();
    m.launch(1u << 5, 0x400);
    m.run_to_completion(512);

    expect_operands(m.find(5, 0x40C), "S5 warp/lane", splat(5u), lane_index());
    expect_operands(m.find(5, 0x410), "S5 num_warps", splat(1u), splat(5u));
}

// ===========================================================================
// S6 — §2.6 divergence through the REAL reconvergence stack
// ===========================================================================

// The three-level ragged divergence of §2.6's worked example, laid out so the
// stack must reach a SPENT RUN OF TWO that terminates in a switch — the one
// shape whose final pop redirects from the stack itself (ledger D1) rather
// than through the ALU's JOIN_SWITCH answer.
//
// Lane predicates, off §6.4's lane_id: b0 = L&1, b1 = L&2, b2 = L&4.
//
//   0x600  CSRRS x1, lane_id
//   0x604  ANDI  x2, x1, 1
//   0x608  ANDI  x3, x1, 2
//   0x60C  ANDI  x4, x1, 4
//   0x610  SETRPC J                  arm the reconvergence PC
//   0x614  BNE   x2, x0, PZ          DIVERGENT: parks the ODD lanes  (entry Z)
//   0x618  SETRPC J
//   0x61C  BNE   x3, x0, PA          DIVERGENT: parks L%4==2         (entry A)
//   0x620  ADDI  x5, x0, 0x11        the innermost fall-through group, L%4==0
//   0x624  JAL   x0, J
//   0x628  (pad)
//   0x62C  ADDI  x5, x0, 0x44   PZ   Z's parked group: the odd lanes
//   0x630  JAL   x0, J
//   0x634  (pad)
//   0x638  SETRPC J             PA   A's parked group: L%4==2
//   0x63C  BNE   x4, x0, PB          DIVERGENT: parks L%8==6         (entry B)
//   0x640  ADDI  x5, x0, 0x22        B's fall-through group, L%8==2
//   0x644  JAL   x0, J
//   0x648  (pad)
//   0x64C  ADDI  x5, x0, 0x33   PB   B's parked group, L%8==6
//   0x650  JAL   x0, J
//   0x654  (pad)
//   0x658  JOIN                 J
//   0x65C  ADD   x0, x5, x1          probe: the per-group tag, and lane_id
//   0x660  ECALL
//
// THE STACK'S OWN WALK, derived from §2.6's drain loop and the `run_below`
// rule. Pushes carry the run standing below them; a switch spends the top and
// sets run <- 1 + top.run_below; a push sets run <- 0.
//
//   push Z (run 0)  push A (A.run_below = 0, run 0)
//   JOIN #1: top A LIVE      -> SWITCH into A, A spent, run <- 1
//   push B (B.run_below = 1 — run_q is 1 and the top's rpc is J), run <- 0
//   JOIN #2: top B LIVE      -> SWITCH into B, B spent, run <- 1 + 1 = 2
//   JOIN #3: top B SPENT     -> pop, MERGE
//            top A SPENT     -> pop, MERGE
//            top Z LIVE      -> SWITCH into Z on the FINAL POP
//            ... a spent run of TWO ending in a switch: the ALU is told
//            JN_MERGE with jn_drain_n = 2 and this unit asserts the redirect
//            itself (ledger D1).
//   JOIN #4: top Z SPENT     -> pop, MERGE; stack EMPTY -> reconverged.
constexpr uint32_t kDivBase = 0x600;
constexpr uint32_t kDivPz = 0x62C;
constexpr uint32_t kDivPa = 0x638;
constexpr uint32_t kDivPb = 0x64C;
constexpr uint32_t kDivJ = 0x658;
constexpr uint32_t kDivEcall = 0x660;

std::vector<uint32_t> divergence_program() {
    return {
        csrrs(1, kCsrLaneId),                          // 0x600
        andi(2, 1, 1),                                 // 0x604
        andi(3, 1, 2),                                 // 0x608
        andi(4, 1, 4),                                 // 0x60C
        setrpc(static_cast<int32_t>(kDivJ - 0x610)),   // 0x610
        bne(2, 0, static_cast<int32_t>(kDivPz - 0x614)),  // 0x614
        setrpc(static_cast<int32_t>(kDivJ - 0x618)),   // 0x618
        bne(3, 0, static_cast<int32_t>(kDivPa - 0x61C)),  // 0x61C
        addi(5, 0, 0x11),                              // 0x620
        jal(0, static_cast<int32_t>(kDivJ - 0x624)),   // 0x624
        nop(),                                         // 0x628
        addi(5, 0, 0x44),                              // 0x62C  PZ
        jal(0, static_cast<int32_t>(kDivJ - 0x630)),   // 0x630
        nop(),                                         // 0x634
        setrpc(static_cast<int32_t>(kDivJ - 0x638)),   // 0x638  PA
        bne(4, 0, static_cast<int32_t>(kDivPb - 0x63C)),  // 0x63C
        addi(5, 0, 0x22),                              // 0x640
        jal(0, static_cast<int32_t>(kDivJ - 0x644)),   // 0x644
        nop(),                                         // 0x648
        addi(5, 0, 0x33),                              // 0x64C  PB
        jal(0, static_cast<int32_t>(kDivJ - 0x650)),   // 0x650
        nop(),                                         // 0x654
        join_op(),                                     // 0x658  J
        add(0, 5, 1),                                  // 0x65C
        ecall(),                                       // 0x660
        nop(), nop(), nop(), nop()};
}

// The per-lane tag each group writes, by the predicates above.
std::vector<uint32_t> divergence_tags() {
    std::vector<uint32_t> want(kLanes);
    for (int l = 0; l < kLanes; l++) {
        if ((l & 1) != 0) {
            want[l] = 0x44u;                 // Z's group: the odd lanes
        } else if ((l & 2) == 0) {
            want[l] = 0x11u;                 // L%4 == 0
        } else if ((l & 4) != 0) {
            want[l] = 0x33u;                 // L%8 == 6
        } else {
            want[l] = 0x22u;                 // L%8 == 2
        }
    }
    return want;
}

// Lane masks, as §2.6 narrows them along the walk above.
uint32_t mask_where(int bit_pattern, int bit_mask) {
    uint32_t m = 0;
    for (int l = 0; l < kLanes; l++) {
        if ((l & bit_mask) == bit_pattern) m |= (1u << l);
    }
    return m;
}

TEST_CASE("SmOuterCluster: a three-level ragged divergence reconverges through "
          "the real stack", "[rtl][sm_outer_cluster]") {
    Sm m;
    m.write_program(kDivBase, divergence_program());
    m.bring_up();
    m.launch(1u << 0, kDivBase);
    m.run_to_completion(2048);

    // THE EXECUTION TRACE, instruction by instruction — the whole drain loop
    // read out of the dispatch face (header: a wrong-path word can never
    // appear here).
    CHECK(m.trace(0, kDivEcall) ==
          std::vector<uint32_t>({0x600u, 0x604u, 0x608u, 0x60Cu,
                                 0x610u, 0x614u,                 // arm, diverge
                                 0x618u, 0x61Cu,                 // arm, diverge
                                 0x620u, 0x624u, kDivJ,          // G1 -> JOIN#1
                                 kDivPa, 0x63Cu,                 // arm, diverge
                                 0x640u, 0x644u, kDivJ,          // B_c -> JOIN#2
                                 kDivPb, 0x650u, kDivJ,          // B   -> JOIN#3
                                 kDivPz, 0x630u, kDivJ,          // Z   -> JOIN#4
                                 0x65Cu, kDivEcall}));

    // Every group's own tag survived its reconvergence, per lane.
    expect_operands(m.find(0, 0x65C), "S6 probe", divergence_tags(),
                    lane_index());

    // THE MASK, as §2.6 narrows and restores it, in the order the register
    // took each value. A parked entry carries TWO masks — `other_mask`, the
    // group it parked, and `restore_mask`, the group that was running when it
    // was pushed — and the walk reads a different one at each step.
    //
    // The last two steps are ONE cycle, and that is the drain loop's own
    // shape rather than an elision: the walk pops A as a MERGE (mask <-
    // A.restore_mask = the even lanes) and, finding Z live beneath it, SWITCHES
    // in the same step (mask <- Z.other_mask). Only the switch reaches the
    // register, so the even-lane restore is never observable at a cycle
    // boundary. The first merge IS observable because the walk pops one entry
    // per cycle and that cycle ended between the two.
    const uint32_t all = 0xFFFFFFFFu;
    const std::vector<uint32_t>& mt = m.mask_trace[0];
    const std::vector<uint32_t> want_mask = {
        all,                       // §2.6: fully converged at launch
        mask_where(0, 1),          // even lanes: past the first divergence
        mask_where(0, 3),          // L%4 == 0: past the second
        mask_where(2, 3),          // JOIN #1 switches into A: A.other_mask
        mask_where(2, 7),          // L%8 == 2: past the third
        mask_where(6, 7),          // JOIN #2 switches into B: B.other_mask
        mask_where(2, 3),          // the walk's first pop: B.restore_mask
        mask_where(1, 1),          // its final pop: merge A, switch into Z
        all                        // JOIN #4 merges Z: fully reconverged
    };
    CHECK(mt == want_mask);

    // THE LEDGER-D1 REDIRECT. Exactly one of the six redirects this program
    // raises is the STACK's, and it is the one on JOIN #3's final pop, whose
    // target is Z's parked `other_pc`. The other five are the ALU's: three
    // divergent branches (§2.6 pins the flush to the fall-through) and the two
    // JOIN_SWITCH answers.
    REQUIRE(m.redirects.size() == 6u);
    const uint32_t want_targets[6] = {0x618u, 0x620u, kDivPa, 0x640u, kDivPb,
                                      kDivPz};
    const bool want_walk[6] = {false, false, false, false, false, true};
    for (int i = 0; i < 6; i++) {
        INFO("redirect " << i << " at cycle " << m.redirects[i].cycle);
        CHECK(m.redirects[i].target == want_targets[i]);
        CHECK(m.redirects[i].from_walk == want_walk[i]);
        CHECK(m.redirects[i].warp == 0u);
    }
}

// ===========================================================================
// S7 — the redirect-channel collision arm (§4.2, §2.6's grant)
// ===========================================================================

TEST_CASE("SmOuterCluster: a walking stack and seven branching warps share one "
          "redirect channel", "[rtl][sm_outer_cluster]") {
    // §4.2 carries ONE redirect per cycle end to end, and this node's plain-OR
    // merge is sound only because `reconv_stack`'s grant makes the two
    // claimants disjoint: the ALU claims first (its redirect is a resolve-cycle
    // transient with no deferral mechanism) and a walk that wants the channel
    // on the same cycle simply does not pop, retrying next cycle off unchanged
    // state with `rc_hold` spanning the deferral.
    //
    // The arm puts maximum pressure on that grant: warp 0 runs the three-level
    // ragged divergence above — the only program shape whose walk claims the
    // channel — while warps 1..7 run a tight mispredicting loop that makes the
    // ALU claim it over and over from a different warp. The standing invariant
    // (never both claimants on one cycle) runs on every cycle; what this arm
    // adds is that the walk really did fire under that pressure, and that
    // NOTHING WAS LOST — warp 0's architectural result is bit-exact and every
    // warp retires.
    // §6.2's pulse carries ONE start PC for the whole named set, so the two
    // programs are selected by a warp-id prologue rather than by two launches:
    //
    //   0xA00  CSRRS x1, warp_id
    //   0xA04  BNE   x1, x0, +8            warps 1..7 -> the loop (a forward
    //                                      taken branch: one mispredict each)
    //   0xA08  JAL   x0, kDivBase          warp 0 -> the ragged divergence
    //   0xA0C  ADDI  x7, x0, 6
    //   0xA10  ADDI  x7, x7, -1            loop body, six times
    //   0xA14  BNE   x7, x0, -4            backward taken; the exit mispredicts
    //   0xA18  ECALL
    Sm m;
    m.write_program(kDivBase, divergence_program());
    m.write_program(0xA00, {csrrs(1, kCsrWarpId), bne(1, 0, 8),
                            jal(0, static_cast<int32_t>(kDivBase) - 0xA08),
                            addi(7, 0, 6), addi(7, 7, -1), bne(7, 0, -4),
                            ecall(), nop(), nop(), nop(), nop()});
    m.bring_up();
    m.launch(0xFFu, 0xA00);
    m.run_to_completion(8192);

    // The divergence still resolved exactly, under contention: the prologue's
    // three instructions and then the same 24-instruction walk as S6.
    expect_operands(m.find(0, 0x65C), "S7 probe", divergence_tags(),
                    lane_index());
    CHECK(m.trace(0, kDivEcall).size() == 3u + 24u);

    // The walk claimed the channel, so the arm is not vacuous; and the ALU
    // claimed it many times from the other seven warps.
    int walk_claims = 0;
    int alu_claims = 0;
    for (const Redirect& r : m.redirects) {
        if (r.from_walk) {
            walk_claims++;
            CHECK(r.warp == 0u);
            CHECK(r.target == kDivPz);
        } else {
            alu_claims++;
        }
    }
    CHECK(walk_claims == 1);
    // Warp 0's five (three divergent branches and two JOIN_SWITCHes; its
    // prologue branch and JAL are both predicted correctly), plus two each from
    // the other seven: the prologue's forward-taken branch and the loop exit.
    CHECK(alu_claims == 5 + 14);

    // Every warp retired, and the loop warps each ran their body six times.
    CHECK(m.d.active_q == 0u);
    for (int w = 1; w < kNumWarps; w++) {
        INFO("warp " << w);
        const std::vector<uint32_t> t = m.trace(static_cast<uint32_t>(w), 0xA18u);
        // The prologue's two, the loop's ADDI, six (ADDI, BNE) pairs, the ECALL.
        CHECK(t.size() == 16u);
        CHECK(t.front() == 0xA00u);
        CHECK(t.back() == 0xA18u);
        // The wrong-path word the prologue branch jumped over never ran.
        CHECK(m.find(static_cast<uint32_t>(w), 0xA08u) == nullptr);
    }
}

// ===========================================================================
// S8/S9 — §4.9's barrier, at full and partial residency
// ===========================================================================

namespace {
// 0x700  CSRRS x5, warp_id
// 0x704  BARRIER          issue-consumed (§2.5): it never reaches dispatch
// 0x708  ADDI  x6, x5, 0x10
// 0x70C  ADD   x0, x6, x5   probe
// 0x710  ECALL
std::vector<uint32_t> barrier_program() {
    return {csrrs(5, kCsrWarpId), barrier(), addi(6, 5, 0x10), add(0, 6, 5),
            ecall(), nop(), nop(), nop(), nop()};
}
}  // namespace

TEST_CASE("SmOuterCluster: eight warps release from a barrier together",
          "[rtl][sm_outer_cluster]") {
    // §4.9: a BARRIER parks its warp until EVERY resident warp has arrived,
    // and the release is atomic. Because a BARRIER is issue-consumed it never
    // appears on the dispatch face, so arrival is counted through the pop the
    // issue stage makes for it — each warp's SECOND pop — and the release is
    // read off the first dispatch of the post-barrier instruction.
    Sm m;
    m.write_program(0x700, barrier_program());
    m.bring_up();
    m.launch(0xFFu, 0x700);

    // Run until every warp has arrived, recording the cycle it happened.
    uint64_t all_arrived = 0;
    for (int i = 0; i < 512 && all_arrived == 0; i++) {
        m.step();
        bool all = true;
        for (int w = 0; w < kNumWarps; w++) {
            if (m.pops[w] < 2u) all = false;
        }
        if (all) all_arrived = m.cycle;
    }
    REQUIRE(all_arrived != 0u);
    m.run_to_completion(1024);

    // Nothing past a barrier ran before the last arrival.
    const Disp* first_after = nullptr;
    for (const Disp& e : m.disp) {
        if (e.b.pc == 0x708u) {
            first_after = &e;
            break;
        }
    }
    REQUIRE(first_after != nullptr);
    INFO("last arrival at " << all_arrived << ", first release at "
                            << first_after->cycle);
    CHECK(first_after->cycle >= all_arrived);

    // Every warp got through with its own identity intact.
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        const uint32_t id = static_cast<uint32_t>(w);
        expect_operands(m.find(id, 0x70C), "S8 probe", splat(id + 0x10u),
                        splat(id));
    }
    CHECK(m.d.all_inactive == 1);
}

TEST_CASE("SmOuterCluster: a PARTIAL launch's barrier releases on the resident "
          "warps alone", "[rtl][sm_outer_cluster]") {
    // §6.2 loads the residency plane from the launch pulse, and §4.9's release
    // target is the RESIDENT count — so two warps launched out of eight must
    // release each other. The counterfactual is sharp: a residency plane that
    // powered up all-ones, or one the launch never wrote, would leave six
    // never-launched warps in the release target and this program would never
    // finish.
    Sm m;
    m.write_program(0x700, barrier_program());
    m.bring_up();
    const uint32_t warps = (1u << 2) | (1u << 5);
    m.launch(warps, 0x700);
    CHECK(m.d.active_q == warps);

    m.run_to_completion(1024);
    CHECK(m.d.all_inactive == 1);

    for (int w = 0; w < kNumWarps; w++) {
        const uint32_t id = static_cast<uint32_t>(w);
        if ((warps >> w) & 1u) {
            INFO("resident warp " << w);
            expect_operands(m.find(id, 0x70C), "S9 probe", splat(id + 0x10u),
                            splat(id));
        } else {
            INFO("unlaunched warp " << w);
            CHECK(m.pops[w] == 0u);      // it never issued anything at all
        }
    }
}

// ===========================================================================
// S10 — eight warps interleaved, each with its own result
// ===========================================================================

TEST_CASE("SmOuterCluster: eight interleaved warps keep distinct register "
          "images", "[rtl][sm_outer_cluster]") {
    // §7's GPRF is addressed {warp, register}, so warp separation is RAM
    // addressing rather than a mux — but nothing proves that until eight warps
    // interleave through one register file, one arbiter and one writeback port
    // at once. Each warp derives its own operand from §6.4's warp_id, so a
    // single crossed address anywhere in the spine shows up as one warp
    // reading another's square.
    //
    //   0x800  CSRRS x5, warp_id
    //   0x804  ADDI  x6, x5, 1
    //   0x808  MUL   x7, x6, x6     -> (w+1)^2
    //   0x80C  ADD   x0, x7, x6      probe
    //   0x810  ECALL
    Sm m;
    m.write_program(0x800, {csrrs(5, kCsrWarpId), addi(6, 5, 1), mul(7, 6, 6),
                            add(0, 7, 6), ecall(), nop(), nop(), nop(), nop()});
    m.bring_up();
    m.launch(0xFFu, 0x800);
    m.run_to_completion(1024);

    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        const uint32_t id = static_cast<uint32_t>(w);
        expect_operands(m.find(id, 0x80C), "S10 probe", splat((id + 1) * (id + 1)),
                        splat(id + 1));
        CHECK(m.trace(id, 0x810u) ==
              std::vector<uint32_t>({0x800u, 0x804u, 0x808u, 0x80Cu, 0x810u}));
    }
    CHECK(m.d.all_inactive == 1);
}

// ===========================================================================
// S11 — the loop under a writeback-stall storm (§4.7)
// ===========================================================================

TEST_CASE("SmOuterCluster: the outer loop survives a writeback stall storm",
          "[rtl][sm_outer_cluster]") {
    // §4.7's stall is `an LDST-typed source is taking the port AND a reserved-
    // slot writeback is due` — the arbiter's own definition — so presenting the
    // gather client repeatedly against a program whose ALU, MULTIPLY and
    // DIVIDE results keep coming due freezes the whole machine repeatedly, and
    // does so with all three unit kinds behind the collision. A freeze must
    // stop EVERYTHING coherently: the standing invariants assert nothing issues
    // on a frozen cycle, the architectural result asserts nothing was lost or
    // reordered by the freeze, and the commit census below asserts nothing was
    // duplicated by it — the one failure that changes no value at all.
    //
    //   x1 = 9, x2 = 4 (preloaded)
    //   0x900  ADD  x3, x1, x2   -> 13
    //   0x904  MUL  x4, x3, x2   -> 52
    //   0x908  SUB  x5, x4, x1   -> 43
    //   0x90C  DIVU x6, x4, x2   -> 13
    //   0x910  ADD  x0, x5, x6    probe: 43, 13
    //   0x914  ECALL
    Sm m;
    m.write_program(0x900, {add(3, 1, 2), mul(4, 3, 2), sub(5, 4, 1),
                            divu(6, 4, 2), add(0, 5, 6), ecall(),
                            nop(), nop(), nop(), nop()});
    m.bring_up();
    m.preload(6, 1, 9);
    m.preload(6, 2, 4);
    m.gather_auto = true;
    m.launch(1u << 6, 0x900);
    m.run_to_completion(4096);
    // §6.5's all-inactive fold is produced at the ECALL's DISPATCH, ahead of
    // the last result reaching the port, so the census and the rank checks
    // below run on a settled machine.
    m.steps(16);

    expect_operands(m.find(6, 0x910), "S11 probe", splat(43u), splat(13u));
    CHECK(m.trace(6, 0x914u) ==
          std::vector<uint32_t>({0x900u, 0x904u, 0x908u, 0x90Cu, 0x910u,
                                 0x914u}));
    expect_dispatched_once(m, 6,
                           {0x900u, 0x904u, 0x908u, 0x90Cu, 0x910u, 0x914u});

    // The storm must actually have happened, on both ranks of the mechanism:
    // the equation fired, the freeze it registers landed, and the arbiter
    // presented the SKID rank at least once — the rank that exists only to
    // catch a result the freeze's one-cycle lag let mature.
    INFO("arbitration cycles: " << m.arb_cycles
         << "  frozen cycles: " << m.stall_cycles
         << "  issues on an arbitration cycle: " << m.issues_on_arb
         << "  skid drains: " << m.skid_drains
         << "  result drains: " << m.result_drains
         << "  fxs_seen: " << m.fxs_seen);
    CHECK(m.arb_cycles > 0u);
    CHECK(m.stall_cycles > 0u);
    CHECK(m.fxs_seen != 0u);

    // EVERY RESERVED WRITEBACK COMMITS EXACTLY ONCE (§4.7/§8). The four
    // rd-writing ops of this program are one ALU add, one multiply, one ALU
    // subtract and one divide; the probe and the ECALL write no register. Two
    // freeze-boundary mechanisms could double-count here and neither would
    // change a single architectural value: a skid rank that re-presented an
    // entry the port already granted, and a divide completion slot whose clear
    // were frozen with the rest of its unit. A missing commit is the mirror
    // failure — the scoreboard bit would never clear and the run would hang
    // instead, which is why only the duplicate side needs an explicit check.
    for (uint32_t rd : {3u, 4u, 5u, 6u}) {
        INFO("warp 6 destination x" << rd);
        CHECK(commit_count(m, 6, rd) == 1);
    }
    // Nothing else of this warp's registers is ever written, and §7's x0
    // discard means no commit names row 0 for ANY client.
    for (const Commit& c : m.commits) {
        if (c.warp == 6u && (c.dest < 3u || c.dest > 6u)) {
            INFO("cycle " << c.cycle << " warp 6 dest x" << c.dest);
            FAIL("the port committed a register the program never writes");
        }
        if (c.dest == 0u) {
            INFO("cycle " << c.cycle << " warp " << c.warp);
            FAIL("the port committed to x0");
        }
    }
    // The gather client's own commits are the storm's other half: it holds the
    // port nine cycles in twelve, and every cycle it is accepted commits.
    CHECK(commit_count(m, 0, kGatherDest) > 0);

    CHECK(m.d.all_inactive == 1);
    // BOTH fixed ranks are empty on the settled machine. `fx_valid_q` alone
    // can read empty with an entry still owed on the skid rank behind it,
    // which is exactly what a drain the freeze swallowed would leave.
    CHECK(m.d.fx_valid_q == 0u);
    CHECK(m.d.fxs_valid_q == 0u);
}

// ===========================================================================
// S12 — the storm at full residency: the arbitration cycle IS an issue cycle
// ===========================================================================

TEST_CASE("SmOuterCluster: eight warps under a writeback stall storm issue on "
          "the arbitration cycle and commit each result once",
          "[rtl][sm_outer_cluster]") {
    // The mechanism this arm exists for is the SCHEDULE CHANGE §4.7's
    // registered stall makes. The arbiter computes the collision on one cycle
    // and the domain freezes on the NEXT, so the arbitration cycle itself is an
    // ordinary issue cycle: the scheduler has not seen the collision yet and a
    // warp may pop on it. `issues_on_arb` counts exactly those events, and a
    // combinational stall — one whose freeze landed on the arbitration cycle
    // itself — would drive that count to zero.
    //
    // Catching them takes DENSITY on both sides, which is why the program is a
    // run of INDEPENDENT ALU ops rather than S11's dependent chain. A chain
    // parks every warp on §8's pending discipline for most of the run, and
    // eight warps launched together park in lockstep, so the cycles a result
    // matures on are systematically the cycles nothing is ready to issue. With
    // no RAW edge between them, a warp is eligible every cycle, one result
    // matures per cycle six cycles behind, and the gather's nine-in-twelve duty
    // puts a collision under a live issue candidate repeatedly.
    //
    // The commit census rides along and is the widest in the file: 96 reserved
    // ALU writebacks (twelve per warp), every one of them crossing freeze
    // boundaries, each of which must reach the port exactly once.
    //
    //   0x900  ADDI x3,  x0, 3
    //     ...                       twelve independent ops, x3 .. x14
    //   0x92C  ADDI x14, x0, 14
    //   0x930  ADD  x0, x3, x14      probe: 3, 14
    //   0x934  ECALL
    constexpr uint32_t kBase = 0x900;
    constexpr uint32_t kFirstRd = 3;
    constexpr uint32_t kLastRd = 14;
    std::vector<uint32_t> prog;
    std::vector<uint32_t> pcs;
    for (uint32_t rd = kFirstRd; rd <= kLastRd; rd++) {
        pcs.push_back(kBase + static_cast<uint32_t>(prog.size()) * 4u);
        prog.push_back(addi(rd, 0, static_cast<int32_t>(rd)));
    }
    const uint32_t probe_pc = kBase + static_cast<uint32_t>(prog.size()) * 4u;
    prog.push_back(add(0, kFirstRd, kLastRd));
    const uint32_t ecall_pc = kBase + static_cast<uint32_t>(prog.size()) * 4u;
    prog.push_back(ecall());
    for (int i = 0; i < 4; i++) prog.push_back(nop());
    pcs.push_back(probe_pc);
    pcs.push_back(ecall_pc);

    Sm m;
    m.write_program(kBase, prog);
    m.bring_up();
    m.gather_auto = true;
    m.launch(0xFFu, kBase);
    m.run_to_completion(8192);
    m.steps(16);   // the last results reach the port after all-inactive

    INFO("arbitration cycles: " << m.arb_cycles
         << "  frozen cycles: " << m.stall_cycles
         << "  issues on an arbitration cycle: " << m.issues_on_arb
         << "  skid drains: " << m.skid_drains
         << "  result drains: " << m.result_drains
         << "  fxs_seen: " << m.fxs_seen);
    CHECK(m.stall_cycles > 0u);
    CHECK(m.skid_drains > 0u);
    CHECK(m.issues_on_arb > 0u);

    for (int w = 0; w < kNumWarps; w++) {
        const uint32_t id = static_cast<uint32_t>(w);
        INFO("warp " << w);
        expect_operands(m.find(id, probe_pc), "S12 probe", splat(kFirstRd),
                        splat(kLastRd));
        expect_dispatched_once(m, id, pcs);
        for (uint32_t rd = kFirstRd; rd <= kLastRd; rd++) {
            INFO("destination x" << rd);
            CHECK(commit_count(m, id, rd) == 1);
        }
    }
    CHECK(m.d.all_inactive == 1);
    CHECK(m.d.fx_valid_q == 0u);
    CHECK(m.d.fxs_valid_q == 0u);
}
