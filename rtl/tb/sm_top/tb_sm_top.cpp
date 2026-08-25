// STRUCTURAL smoke TB for sm_top — the whole single-SM GPU as one DUT. Its job
// is narrow and deliberate: prove the COMPOSITION IS WIRED, not that the SM is
// correct. Reset leaves every member idle; the three host load ports and the
// launch pulse reach the units they name; a real RV32 program runs the outer
// loop to §6.5's all-inactive condition with the newly attached memory,
// scratchpad and tensor clusters attached and silent.
//
// The behavioural ladder for this node — the S0-S3 smoke suite that drives
// loads, stores, shared-memory ops, CPASYNC descriptors and TMMA tiles through
// the shims and the clusters — belongs to the harness phase, not here. What
// this file must catch is a MIS-WIRE: a pin crossed between two clusters, an
// occupancy gate reading the wrong producer, a freeze reaching a unit that must
// not have one. Those show up as the machine failing to start, failing to
// retire, or the external-memory master waking up on a program that never
// touches memory.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: every member of this
// composition is inside its own exploration window, and this node opens one of
// its own). Every expectation below is hand-derived from spec §2.1's
// instruction formats, §2.3's TLOOKUP, §4.7's arbiter contract, §5.6.1's Avalon
// contract, §6.2's launch, §6.3's argument preload and §6.5's retirement —
// never read off the DUT and never off the simulator.
//
// ---------------------------------------------------------------------
// HOW AN ARCHITECTURAL RESULT IS OBSERVED (the `sm_outer_cluster` technique)
//
// The GPRF has no read port at this boundary, so a result is read back the way
// the machine reads it: through the DISPATCH FACE. A PROBE instruction is
// `ADD x0, rs1, rs2` — a real ALU op that reads two registers, reserves no
// writeback slot and sets no scoreboard bit — and its presentation carries
// `dp_op_a_q` / `dp_op_b_q`, which ARE `gprf_file`'s read-data registers. §8's
// pending discipline means the probe cannot issue until its sources have
// committed, so the face shows the committed architectural value per lane.
//
// ---------------------------------------------------------------------
// THE STANDING INVARIANTS (checked on EVERY cycle of EVERY scenario)
//
//   THE EXTERNAL-MEMORY MASTER IS SILENT (§5.6.1). No program here executes a
//   load, a store or a CPASYNC, so the L1's fill path and the copy engine's
//   read client have nothing to ask for. `avl_read` or `avl_write` rising is a
//   crossed dispatch-shim self-select or a spurious unit start — the sharpest
//   single mis-wire detector this composition has.
//
//   ONE REDIRECT PER CYCLE (§4.2), and the two claimants are disjoint.
//
//   AT MOST ONE WRITEBACK GRANT, and the gather always wins tier 1 (§4.7). A
//   fixed grant names a client valid on the SELECTED face — the skid rank
//   `fxs_*` while the registered stall is high, the result rank `fx_*` while it
//   is low.
//
//   THE STALL IS REGISTERED (§4.7). `wb_stall_q` on cycle w is the §4.7 stall
//   equation evaluated on cycle w-1, over the four faces this node exports in
//   full (the gather and scratchpad clients, the selected fixed face, the due
//   divide), so the TB recomputes the equation and holds the DUT to it one edge
//   later. At this boundary that check has a second job: no program here
//   executes a memory operation, so no LDST-typed source ever presents, the
//   equation is identically false and the whole SM must never freeze. A freeze
//   under this stimulus would mean the arbiter is seeing a client that is not
//   there, and the predictor names which one.
//
//   NOTHING ISSUES ON A FROZEN CYCLE, and no INACTIVE warp issues
//   (§4.7/§6.2/§6.5).
//
//   NO PANIC on either face (§4.8.1) — every program below is legal.
#include "catch.hpp"

#include "Vsm_top.h"
#include "verilated.h"

#include "dispatch_tb_common.h"
#include "fetch_tb_common.h"

#include <cstdint>
#include <string>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;

namespace {

constexpr int kNumWarps = 8;
constexpr int kLanes = dispatch_tb::kLanes;
constexpr int kWords = 2048;        // §4.1's default image, in RV32 words
constexpr int kAvlWords = 8;        // lsu_pkg::AVL_DATA_W / 32

// ---- RV32 encodings, from §2.1's field layouts -----------------------------
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd,
                uint32_t opc) {
    return ((static_cast<uint32_t>(imm) & 0xFFFu) << 20) | (rs1 << 15) |
           (f3 << 12) | (rd << 7) | opc;
}
uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t rd, uint32_t opc) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
}
uint32_t addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, 0x13);
}
uint32_t add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 0, rd, 0x33);
}
uint32_t ecall() { return 0x73u; }
uint32_t nop() { return addi(0, 0, 0); }
// custom-1 funct3 0: TLOOKUP rd <- table[rs1 + sext(imm12)] (§2.3).
uint32_t tlookup(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, 0x2B);
}
// §6.4's identity CSRs (CSRRS rd, csr, x0 — the one accepted form).
constexpr uint32_t kCsrWarpId = 0xC00;
uint32_t csrrs(uint32_t rd, uint32_t csr) {
    return i_type(static_cast<int32_t>(csr), 0, 2, rd, 0x73);
}

// The §2.3.3 table image's raw word region (TLOOKUP takes the raw path before
// any descriptor is consulted).
constexpr uint32_t kSfuRawWords = 64;
uint32_t raw_pat(uint32_t word) { return 0xC0DE0000u | (word * 257u); }

// One cycle of the arbiter's committed rank — the §8 scoreboard-clear pulse,
// which is what "this writeback landed" means at this boundary.
struct Commit {
    uint64_t cycle = 0;
    uint32_t warp = 0;
    uint32_t dest = 0;
};

// One dispatch presentation: the bundle plus the two operand vectors the GPRF
// read for it.
struct Disp {
    uint64_t cycle = 0;
    Bundle b;
    LaneVec a;
    LaneVec c;
};

class Sm {
public:
    Vsm_top d;

    std::vector<uint32_t> imem;
    std::vector<Disp> disp;
    uint32_t pops[kNumWarps] = {};
    uint64_t cycle = 0;
    bool saw_avl_cmd = false;
    bool saw_redirect = false;
    // §4.7's stall history: the equation this TB recomputed on the previous
    // cycle, and the previous image of the freeze bit (`was_frozen_q`'s rank
    // is internal here, so only the freeze itself is compared).
    bool have_prev = false;
    bool prev_equation = false;
    uint64_t stall_cycles = 0;
    uint64_t arb_cycles = 0;
    std::vector<Commit> commits;

    Sm() : imem(kWords, nop()) {}

    void tick() { fetch_tb::tick(d); }

    // Every input this node owns, at its idle-legal value. The Avalon SLAVE
    // side is parked quiet rather than modelled: no program below issues a
    // memory op, so the master must never present a command and the slave's
    // answers are never read (§5.6.1).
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
        d.zero_start = 0;
        d.panic_issue_inhibit = 0;
        d.fl_flush = 0;
        d.avl_waitrequest = 0;
        d.avl_readdatavalid = 0;
        for (int w = 0; w < kAvlWords; w++) d.avl_readdata[w] = 0;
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
    // held: the image BRAM has no reset (its contents are its power-up state).
    // Every address is written so a speculative fetch anywhere reads a legal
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
    // replicated to every lane. Machine-idle only, never with pl_reg == 0.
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

    // §6.2 step 4's launch pulse.
    void launch(uint32_t warps, uint32_t start_pc) {
        d.lch_valid = 1;
        d.lch_warps = warps;
        d.lch_pc = start_pc;
        step();
        d.lch_valid = 0;
        d.lch_warps = 0;
        d.eval();
    }

    // §4.7's arbiter view, recomputed from the faces this node exports: an
    // LDST-typed source presenting, the SELECTED fixed face (the skid rank
    // while frozen, the result rank while not), and a divide whose reserved
    // slot is this cycle.
    bool frozen() const { return d.wb_stall_q != 0; }
    bool ldst_present() const { return d.gwb_valid_q || d.swb_valid_q; }
    uint32_t sel_valid() const {
        return frozen() ? static_cast<uint32_t>(d.fxs_valid_q)
                        : static_cast<uint32_t>(d.fx_valid_q);
    }
    bool div_due() const { return d.dv_valid_q && d.dv_due_q; }
    bool stall_equation() const {
        return ldst_present() && ((sel_valid() != 0u) || div_due());
    }

    void check_invariants() {
        // §5.6.1: the external-memory master must stay asleep.
        if (d.avl_read || d.avl_write) {
            saw_avl_cmd = true;
            INFO("cycle " << cycle << " avl_read=" << int(d.avl_read)
                          << " avl_write=" << int(d.avl_write)
                          << " addr=" << d.avl_address);
            FAIL("the Avalon master presented a command on a program that "
                 "executes no memory operation");
        }

        // §4.2's single redirect channel and its disjoint claimants.
        if (d.rdr_alu_valid && d.rdr_walk_valid) {
            INFO("cycle " << cycle);
            FAIL("both redirect claimants asserted on one cycle");
        }
        if ((d.rdr_valid != 0) != (d.rdr_alu_valid || d.rdr_walk_valid)) {
            INFO("cycle " << cycle);
            FAIL("the merged redirect valid disagrees with its claimants");
        }

        // §4.7's port: one grant per cycle, and the gather wins tier 1.
        const int grants = static_cast<int>(d.gwb_accept) +
                           static_cast<int>(d.swb_take) +
                           __builtin_popcount(d.fx_take) +
                           static_cast<int>(d.dv_take);
        if (grants > 1) {
            INFO("cycle " << cycle);
            FAIL("the writeback port granted more than one client");
        }
        if (d.gwb_valid_q && !d.gwb_accept) {
            INFO("cycle " << cycle);
            FAIL("the gather file presented and did not win tier 1");
        }
        // §4.7's selected face: at most one fixed client on it, and a fixed
        // grant names a client the arbiter is actually presenting.
        const uint32_t sel = sel_valid();
        if (__builtin_popcount(sel) > 1) {
            INFO("cycle " << cycle << " frozen=" << frozen()
                          << " fx_valid_q=" << int(d.fx_valid_q)
                          << " fxs_valid_q=" << int(d.fxs_valid_q));
            FAIL("more than one fixed client presented on the selected face");
        }
        if ((static_cast<uint32_t>(d.fx_take) & ~sel) != 0u) {
            INFO("cycle " << cycle << " frozen=" << frozen()
                          << " fx_take=" << int(d.fx_take)
                          << " fx_valid_q=" << int(d.fx_valid_q)
                          << " fxs_valid_q=" << int(d.fxs_valid_q));
            FAIL("a fixed grant named a client the arbiter was not presenting");
        }
        if (sel != 0u && div_due() && !frozen()) {
            INFO("cycle " << cycle);
            FAIL("a due fixed writeback and a due divide coincided on an "
                 "unfrozen cycle");
        }

        // §4.7's REGISTERED stall: this cycle's freeze IS the previous cycle's
        // equation. Both directions, so a freeze one cycle early (a
        // combinational cone) and one a cycle late (a second rank) both fail.
        if (have_prev && frozen() != prev_equation) {
            INFO("cycle " << cycle << " wb_stall_q=" << int(d.wb_stall_q)
                          << " equation(cycle-1)=" << prev_equation
                          << " gwb_valid_q=" << int(d.gwb_valid_q)
                          << " swb_valid_q=" << int(d.swb_valid_q)
                          << " sel_valid=" << sel
                          << " div_due=" << div_due());
            FAIL("the registered writeback stall does not carry the previous "
                 "cycle's stall equation");
        }
        // No program in this file executes a memory operation, so no LDST-typed
        // source can present and the equation is identically false. The whole
        // SM must therefore never freeze; a freeze here is the arbiter seeing a
        // client that does not exist.
        if (stall_equation()) {
            INFO("cycle " << cycle << " gwb_valid_q=" << int(d.gwb_valid_q)
                          << " swb_valid_q=" << int(d.swb_valid_q));
            FAIL("an LDST-typed source presented on a program that executes no "
                 "memory operation");
        }

        // §4.3/§6.2: at most one pop, never from an inactive warp, never on a
        // frozen cycle.
        const uint32_t pop = d.hd_pop;
        if ((pop & (pop - 1u)) != 0u) {
            INFO("cycle " << cycle << " hd_pop=" << pop);
            FAIL("more than one warp popped its buffer in one cycle");
        }
        if ((pop & ~static_cast<uint32_t>(d.active_q)) != 0u) {
            INFO("cycle " << cycle << " hd_pop=" << pop
                          << " active_q=" << int(d.active_q));
            FAIL("an INACTIVE warp issued");
        }
        // The scheduler is a freeze-domain member and holds on the FROZEN
        // cycle — the cycle `wb_stall_q` reads high, one edge after the
        // arbitration that caused it.
        if (frozen() && pop != 0u) {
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
        if (d.rdr_valid) saw_redirect = true;
        if (frozen()) stall_cycles++;
        if (stall_equation()) arb_cycles++;
        if (d.cmt_valid_q) {
            Commit c;
            c.cycle = cycle;
            c.warp = d.cmt_warp_q;
            c.dest = d.cmt_dest_q;
            commits.push_back(c);
        }
        // One record per DISPATCHED instruction. The operand collector is a
        // freeze-domain member and holds its rank on a frozen cycle, so the
        // face repeats for exactly the frozen cycles of a hold; recording on
        // the cycles the REGISTERED stall is low counts each presentation once.
        if (d.dp_valid_q && !frozen()) {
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
        }
    }

    void step() {
        d.eval();
        check_invariants();
        observe();
        prev_equation = stall_equation();
        have_prev = true;
        tick();
        d.eval();
        cycle++;
    }

    void steps(int n) {
        for (int i = 0; i < n; i++) step();
    }

    // Runs until §6.5's termination condition stands, returning the cycles it
    // took. Fails the scenario rather than hanging.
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

    // §6.5's all-inactive fold is produced at the ECALL's DISPATCH, several
    // cycles before the last arithmetic result reaches the port, so anything
    // asserted about the writeback ranks needs the pipeline emptied first.
    // Sixteen cycles clears the longest fixed offset any program here uses
    // (§4.7's ALU 6).
    void settle() { steps(16); }

    // BOTH fixed ranks, once the pipeline is empty. `fx_valid_q` alone can
    // read empty with an entry still owed on the SKID rank behind it, and a
    // stale skid copy sitting behind a live result rank is legal in flight —
    // so only a drained machine can be held to both being clear.
    void check_fixed_ranks_drained() const {
        CHECK(d.fx_valid_q == 0u);
        CHECK(d.fxs_valid_q == 0u);
    }

    const Disp* find(uint32_t warp, uint32_t pc) const {
        for (const Disp& e : disp) {
            if (e.b.warp == warp && e.b.pc == pc) return &e;
        }
        return nullptr;
    }

    // Every drain predicate this node folds out, at the values a quiescent
    // machine must show (§6.5/§6.6).
    void check_quiescent() const {
        CHECK(d.all_inactive == 1);
        CHECK(d.active_q == 0u);
        CHECK(d.lsu_idle == 1);
        CHECK(d.lsu_busy_q == 0);
        CHECK(d.smem_store_quiescent_q == 1);
        CHECK(d.copy_busy_q == 0);
        CHECK(d.tensor_empty == 1);
        CHECK(d.tmem_zero_busy_q == 0);
        CHECK(d.any_outstanding_tensor == 0);
        CHECK(d.any_outstanding_copy == 0);
        CHECK(d.any_outstanding_lsu == 0);
        CHECK(d.wb_stall_q == 0);
        // §7.1's TMEM read-port conflict, unrelated to the §4.7 freeze above.
        CHECK(d.obs_tmemrd_stall == 0);
        CHECK(d.obs_strm_req == 0);
    }
};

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
// commits a reserved writeback exactly once, whatever the freeze does around
// it: the skid rank re-presents only an entry the result rank's overwrite
// discarded, never one already granted.
int commit_count(const Sm& m, uint32_t warp, uint32_t dest) {
    int n = 0;
    for (const Commit& c : m.commits) {
        if (c.warp == warp && c.dest == dest) n++;
    }
    return n;
}

// §7's x0 discard: no client ever commits to row 0, on any warp.
void expect_no_x0_commit(const Sm& m) {
    for (const Commit& c : m.commits) {
        if (c.dest == 0u) {
            INFO("cycle " << c.cycle << " warp " << c.warp);
            FAIL("the port committed to x0");
        }
    }
}

}  // namespace

// ===========================================================================
// T0 — reset leaves EVERY member idle
// ===========================================================================

TEST_CASE("SmTop: reset leaves the whole SM idle and the memory face quiet",
          "[rtl][sm_top]") {
    // §6.6: no launch means no residency, so nothing is fetched, nothing
    // issues, nothing dispatches — and the three clusters this node adds have
    // nothing presented to them, so every occupancy fold reads empty and the
    // Avalon master stays asleep whatever the image holds.
    Sm m;
    m.write_word(0x100, addi(1, 0, 5));
    m.bring_up();

    CHECK(m.d.active_q == 0u);
    CHECK(m.d.all_inactive == 1);
    m.steps(16);

    CHECK(m.d.dp_valid_q == 0);
    CHECK(m.d.hd0_valid_q == 0u);
    // §4.7's freeze and both writeback ranks are resettable state (rule 5): an
    // idle machine holds nothing on the result rank or the skid rank behind
    // it, and the freeze is not armed. `fxs_valid_q` is the one of the three
    // an X-initialised flop could carry silently, because nothing downstream
    // reads it while the arbiter is unfrozen.
    CHECK(m.d.wb_stall_q == 0);
    CHECK(m.d.rdr_valid == 0);
    CHECK(m.d.fx_valid_q == 0u);
    CHECK(m.d.fxs_valid_q == 0u);
    CHECK(m.d.gwb_valid_q == 0);
    CHECK(m.d.swb_valid_q == 0);
    CHECK(m.stall_cycles == 0u);
    CHECK(m.commits.empty());
    CHECK(m.disp.empty());
    CHECK_FALSE(m.saw_avl_cmd);
    m.check_quiescent();
}

// ===========================================================================
// T1 — the launch pulse reaches the residency copies
// ===========================================================================

TEST_CASE("SmTop: a partial launch makes exactly the named warps resident",
          "[rtl][sm_top]") {
    // §6.2 step 4's pulse fans to the fetch PC file, the scheduler's residency
    // plane and §2.6's divergence state — and, at this node, to §2.7.1's copy
    // shape file as well. The observable at this boundary is the residency
    // plane: exactly the named warps, and no other warp ever pops.
    Sm m;
    m.write_program(0x100, {addi(2, 0, 1), ecall(), nop(), nop(), nop(), nop()});
    m.bring_up();

    const uint32_t warps = (1u << 1) | (1u << 6);
    m.launch(warps, 0x100);
    CHECK(m.d.active_q == warps);
    CHECK(m.d.all_inactive == 0);

    m.run_to_completion(512);
    for (int w = 0; w < kNumWarps; w++) {
        if (((warps >> w) & 1u) == 0u) {
            INFO("unlaunched warp " << w);
            CHECK(m.pops[w] == 0u);
        } else {
            INFO("resident warp " << w);
            CHECK(m.pops[w] > 0u);
        }
    }
    CHECK_FALSE(m.saw_avl_cmd);
    m.settle();
    m.check_fixed_ranks_drained();
    m.check_quiescent();
}

// ===========================================================================
// T2 — the whole outer loop runs, with the three new clusters attached
// ===========================================================================

TEST_CASE("SmTop: a single warp runs an ADDI/ADD chain to retirement",
          "[rtl][sm_top]") {
    // The smallest program that uses the whole loop, now with the memory,
    // scratchpad and tensor clusters composed beside it. The result must be
    // bit-identical to the same program on `sm_outer_cluster` — the attached
    // clusters change no cycle of an ALU-only program, because every §4.3
    // occupancy gate they now drive reads EMPTY and the parity fold reads no
    // conflict.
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
    expect_operands(m.find(4, 0x108), "T2 probe", splat(13u), splat(8u));

    INFO("cycles to retirement: " << took);
    CHECK(took > 20u);
    CHECK(took < 200u);
    CHECK_FALSE(m.saw_redirect);
    CHECK_FALSE(m.saw_avl_cmd);

    m.settle();
    m.check_fixed_ranks_drained();
    // The two reserved writebacks this program schedules commit once each, and
    // nothing else does: the probe's destination is x0 and reserves no slot.
    CHECK(commit_count(m, 4, 2) == 1);
    CHECK(commit_count(m, 4, 3) == 1);
    CHECK(m.commits.size() == 2u);
    expect_no_x0_commit(m);
    INFO("frozen cycles: " << m.stall_cycles
         << "  arbitration cycles: " << m.arb_cycles);
    CHECK(m.stall_cycles == 0u);
    m.check_quiescent();
}

// ===========================================================================
// T3 — the three host load ports, through one program
// ===========================================================================

TEST_CASE("SmTop: the image, table and preload ports all reach their units",
          "[rtl][sm_top]") {
    // The §4.1 image port, the §2.3.3 SFU table image and the §6.3 argument
    // preload are three separate faces of an absent host control plane, and
    // this program depends on all three: it is FETCHED from the image, its
    // operand comes from the preload, and its result comes from the table.
    // §2.3's raw TLOOKUP reads word rs1 + imm = 5 + 3 = 8, warp-uniformly.
    Sm m;
    m.write_program(0x300, {tlookup(3, 1, 3), add(0, 3, 1), ecall(),
                            nop(), nop(), nop(), nop()});
    m.bring_up();
    m.load_sfu_table();
    m.preload(2, 1, 5);
    m.launch(1u << 2, 0x300);
    m.run_to_completion(512);

    expect_operands(m.find(2, 0x304), "T3 probe", splat(raw_pat(8)), splat(5u));
    CHECK_FALSE(m.saw_avl_cmd);
    m.settle();
    m.check_fixed_ranks_drained();
    // The SFU's TLOOKUP is the one reserved writeback; the probe writes x0.
    CHECK(commit_count(m, 2, 3) == 1);
    CHECK(m.commits.size() == 1u);
    expect_no_x0_commit(m);
    m.check_quiescent();
}

// ===========================================================================
// T4 — eight warps at once, still with a silent memory face
// ===========================================================================

TEST_CASE("SmTop: eight interleaved warps retire with the memory face silent",
          "[rtl][sm_top]") {
    // Full residency through one register file, one arbiter and one writeback
    // port, with every §4.3 gate now driven by a real producer. Each warp
    // derives its own operand from §6.4's warp_id, so a crossed address
    // anywhere in the spine shows up as one warp reading another's value — and
    // a shim that mis-selected on `dp_bundle_q.unit` would wake the Avalon
    // master under eight times the dispatch traffic of the earlier arms.
    //
    //   0x800  CSRRS x5, warp_id
    //   0x804  ADDI  x6, x5, 1
    //   0x808  ADD   x0, x6, x5     probe
    //   0x80C  ECALL
    Sm m;
    m.write_program(0x800, {csrrs(5, kCsrWarpId), addi(6, 5, 1), add(0, 6, 5),
                            ecall(), nop(), nop(), nop(), nop()});
    m.bring_up();
    m.launch(0xFFu, 0x800);
    m.run_to_completion(1024);
    m.settle();
    m.check_fixed_ranks_drained();

    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        const uint32_t id = static_cast<uint32_t>(w);
        expect_operands(m.find(id, 0x808), "T4 probe", splat(id + 1), splat(id));
        // §6.4's CSRRS and the ADDI are the warp's two reserved writebacks.
        CHECK(commit_count(m, id, 5) == 1);
        CHECK(commit_count(m, id, 6) == 1);
    }
    CHECK(m.commits.size() == 2u * static_cast<unsigned>(kNumWarps));
    expect_no_x0_commit(m);
    CHECK_FALSE(m.saw_avl_cmd);
    CHECK(m.stall_cycles == 0u);
    m.check_quiescent();
}
