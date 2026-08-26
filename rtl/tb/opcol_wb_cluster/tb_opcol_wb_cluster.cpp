// Composed smoke TB for opcol_wb_cluster — the issue→writeback spine (spec
// §4.4/§4.7/§7) driven closed-loop: this TB stands in for the warp scheduler
// and every execution unit, so a dispatched op's operands come back around
// through a modeled unit pipeline, the arbiter, and the GPRF write port, and
// every later read of the destination register must see them.
//
// References, hand-derived from the spec and never from the DUT or the sim:
//   - a functional register image `regs[8][32][32]` updated at each winner's
//     commit edge (masked lanes only, x0 discarded) — every dispatch
//     presentation's operand vectors are checked against it, which IS the
//     continuous register-image equality check, and a final sweep reads all
//     256 {warp, reg} addresses;
//   - the §4.3 issue bookkeeping as the legality driver: a 35-slot writeback
//     bitmap ring claimed at issue + offset (ALU 3 / MUL 12 / SFU 23 / DIV
//     34 — a TB-LOCAL synthetic schedule, self-consistent but deliberately
//     NOT §4.7's live offsets: the cluster under test carries no unit
//     latencies, only the port contract, so any collision-free offset set
//     exercises it), RAW/WAW pending bits set at issue and cleared at
//     the commit pulse, one op in flight per modeled unit;
//   - the §4.7 lattice as an independent pick function over the faces this
//     TB itself drives — taken over the SELECTED fixed set (below).
//
// THE FREEZE IS REGISTERED (§4.7). The stall EQUATION is combinational over
// the client faces: an LDST-typed source takes the port while a due
// reserved-slot writeback must hold. The DUT then REGISTERS it, so the freeze
// domain holds its state on the cycle AFTER the equation stands — that later
// cycle is what `wb_stall_q` names, and `was_frozen_q` is one rank behind it
// again. This TB keeps the two apart: it computes the equation itself from
// the faces it drives, and it holds its issue face, its unit pipelines and its
// bitmap head (the §4.3 lockstep-freeze rule) on the cycle the PREVIOUS
// cycle's equation named, while its gather/SMEM models keep advancing (the
// §4.7 exemptions). `wb_stall_q` is checked against that prediction and
// `was_frozen_q` against the one before it, so a DUT that consumed the stall
// on the equation's own cycle — or one that took a second rank — fails here.
// A TB that froze on the equation's own cycle instead would mis-predict every
// subsequent due slot, and one that advanced a unit pipe would present a
// result on a cycle the scheduler never reserved.
//
// THE SKID RANK (§4.7). A fixed unit's result rank is overwritten on every
// unfrozen edge — the overwrite IS the consume — so the one cycle of lag
// would discard an entry an LDST preempted. Each modeled unit here therefore
// carries the second rank the real units carry, and — as the real units do —
// SELECTS between them on the way out: the single `fx_*` face this TB drives
// is the skid rank while the domain is frozen and the result rank while it is
// not. The model keeps both ranks purely to compute that one face. The held
// loser therefore drains on the frozen cycle and its successor on the cycle
// after, so the port schedule is cycle-for-cycle what an immediately consumed
// stall would give. The consequence is asserted directly: every modeled
// result wins the port EXACTLY ONCE — as a result rank or as its skid copy —
// and an entry that leaves both ranks without a grant is a failure, as is a
// second grant of one entry. The cluster owes one invariant on the face it is
// handed: `$onehot0(fx_valid)`, checked below on the driven pins.
#include "catch.hpp"

#include "Vopcol_wb_cluster.h"
#include "verilated.h"

#include "dispatch_tb_common.h"

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <vector>

namespace {

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Rng;
using dispatch_tb::Unit;

constexpr int kBitmapLen = 35;   // 1 + the TB-local DIV offset (header note)
constexpr int kOffsetAlu = 3;
constexpr int kOffsetMul = 12;
constexpr int kOffsetSfu = 23;
constexpr int kOffsetDiv = 34;

// Bitmap slot tags.
enum class Slot : uint8_t { kFree, kAlu, kMul, kSfu, kDiv };

struct Packet {
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data;
};

// A modeled fixed-latency unit: at most one op between issue and its writeback
// slot; `countdown` non-frozen cycles until the result matures into the result
// rank, which the skid rank shadows one unfrozen edge behind (§4.7).
struct FixedModel {
    bool issued = false;    // placed on the issue face, not yet at the unit
    bool busy = false;      // accepted, counting down to its reserved slot
    bool armed = false;
    int countdown = 0;
    Packet armed_result;

    bool fx_valid = false;
    Packet fx;
    bool fx_taken = false;

    bool fxs_valid = false;
    Packet fxs;
    bool fxs_taken = false;
};

// Which client the §4.7 lattice picks, as the TB computes it independently.
struct Pick {
    enum Src { kNone, kGather, kSmem, kFixed, kDiv };
    Src src = kNone;
    int idx = -1;            // the fixed client index, when src == kFixed
    Packet pkt;
    bool stall_eq = false;   // the stall EQUATION on this cycle
};

// What one cycle looked like from outside, sampled DURING the cycle (the DUT
// has already advanced by the time `step()` returns, so every directed
// expectation below reads this rather than the live port).
struct Obs {
    bool frozen = false;
    bool win = false;
    bool wbr_accept = false;
    bool swb_take = false;
    uint32_t fx_take = 0;
    bool dv_take = false;
    uint32_t wb_stall_q = 0;
    bool was_frozen_q = false;
    uint32_t fx_valid = 0;
    bool dv_valid_q = false;
    bool dv_due_q = false;
    bool cmt_valid_q = false;
    uint32_t cmt_dest_q = 0;
};

void tick(Vopcol_wb_cluster& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0x5B1EEu;
}

// The modeled unit's lane function — deterministic from the operands so the
// reference computes the identical writeback image.
LaneVec unit_fn(Unit unit, const LaneVec& a, const LaneVec& b, uint32_t imm) {
    LaneVec r;
    for (int i = 0; i < dispatch_tb::kLanes; i++) {
        switch (unit) {
            case Unit::kAlu:      r.lane[i] = a.lane[i] + b.lane[i] + imm; break;
            case Unit::kMultiply: r.lane[i] = a.lane[i] * b.lane[i]; break;
            case Unit::kSfu:      r.lane[i] = a.lane[i] ^ (b.lane[i] >> 3); break;
            case Unit::kDivide:
                r.lane[i] = b.lane[i] != 0 ? a.lane[i] / b.lane[i] : ~a.lane[i];
                break;
            default:              r.lane[i] = a.lane[i]; break;
        }
    }
    return r;
}

struct ClusterHarness {
    Vopcol_wb_cluster dut;
    Rng rng;
    uint64_t cycle = 0;

    // Functional register image + scoreboard pending bits.
    uint32_t regs[dispatch_tb::kNumWarps][dispatch_tb::kLanes]
                 [dispatch_tb::kNumRegs] = {};
    bool pending[dispatch_tb::kNumWarps][dispatch_tb::kNumRegs] = {};

    // §4.3 issue bookkeeping.
    Slot bitmap[kBitmapLen] = {};
    int bitmap_head = 0;

    // Issue face state (held frozen through the freeze by this driver).
    bool face_valid = false;
    Bundle face_bundle;

    // Expected dispatch presentation (the mirror of opcol's rank).
    bool exp_dp_valid = false;
    Bundle exp_dp_bundle;

    // Modeled units.
    FixedModel fixed[dispatch_tb::kNumFixed];   // ALU / MUL / SFU
    struct DivInFlight {
        int compute_left = 0;
        int due_in = 0;   // non-frozen cycles until the reserved slot
        Packet result;
    };
    bool div_issued = false;
    bool div_busy = false;
    DivInFlight div_op;
    std::deque<Packet> div_fifo;               // completed, awaiting the port
    std::deque<int> div_fifo_due;              // per-entry cycles-to-due

    // LDST-typed clients (freeze-exempt): pending packets counting real
    // cycles down to presentation, then held until the grant.
    struct LdstClient {
        std::deque<std::pair<int, Packet> > inflight;
        bool presenting = false;
        Packet head;
    };
    LdstClient gather;
    LdstClient smem;

    // When set, the driver spawns no client traffic and issues nothing —
    // the drain mode the final image sweep and the directed arms use.
    bool quiesce = false;

    // Previous-cycle winner, for the cmt_* (+1) check.
    bool prev_win_valid = false;
    Packet prev_win;
    // The registered-freeze prediction: the equation from the previous cycle
    // is this cycle's freeze, and the freeze from the previous cycle is this
    // cycle's `was_frozen_q`.
    bool prev_stall_eq = false;
    bool prev_frozen = false;

    // Coverage.
    uint64_t frozen_cycles = 0;
    uint64_t fixed_grants = 0;
    uint64_t skid_grants = 0;
    uint64_t frozen_div_grants = 0;

    explicit ClusterHarness(uint32_t seed) : rng(seed) {
        dut.rst_n = 0;
        dut.is_valid_q = 0;
        dut.wbr_valid_q = 0;
        dut.swb_valid_q = 0;
        dut.fx_valid = 0;
        dut.dv_valid_q = 0;
        dut.dv_due_q = 0;
        tick(dut);
        tick(dut);
        dut.rst_n = 1;
    }

    bool bitmap_claim(int offset, Slot tag) {
        const int slot = (bitmap_head + offset) % kBitmapLen;
        if (bitmap[slot] != Slot::kFree) return false;
        bitmap[slot] = tag;
        return true;
    }

    // Spawns a gather or SMEM writeback: instantaneous "issue" (pending set
    // now), data lands on the face after `delay` real cycles.
    void maybe_spawn_ldst(LdstClient& client, bool is_smem) {
        if (rng.below(6) != 0) return;
        const uint32_t warp = rng.below(dispatch_tb::kNumWarps);
        const uint32_t dest = 1 + rng.below(dispatch_tb::kNumRegs - 1);
        if (pending[warp][dest]) return;
        pending[warp][dest] = true;
        Packet p;
        p.warp = warp;
        p.dest = dest;
        p.mask = is_smem ? 0xFFFFFFFFu : (rng.next() | 1u);
        for (int i = 0; i < dispatch_tb::kLanes; i++) p.data.lane[i] = rng.next();
        client.inflight.push_back(
            std::make_pair(1 + static_cast<int>(rng.below(8)), p));
    }

    // Tries to issue one op: picks a unit whose model is free, non-pending
    // sources, a legal destination, and a free bitmap slot (for writeback
    // ops). Returns false when this cycle issues nothing.
    bool try_issue() {
        static const Unit kUnits[] = {Unit::kAlu, Unit::kMultiply, Unit::kSfu,
                                      Unit::kDivide};
        static const int kOffsets[] = {kOffsetAlu, kOffsetMul, kOffsetSfu,
                                       kOffsetDiv};
        static const Slot kTags[] = {Slot::kAlu, Slot::kMul, Slot::kSfu,
                                     Slot::kDiv};
        const int pick = static_cast<int>(rng.below(4));
        const Unit unit = kUnits[pick];
        const int fixed_idx = pick;   // ALU/MUL/SFU at 0/1/2; 3 = divide
        // Occupancy is claimed at ISSUE, not at dispatch: the two edges
        // between them are cycles on which a second op to the same modeled
        // unit would overwrite the first's countdown and lose its writeback.
        if (unit == Unit::kDivide) {
            if (div_issued || div_busy || !div_fifo.empty()) return false;
        } else if (fixed[fixed_idx].issued || fixed[fixed_idx].busy) {
            return false;
        }
        Bundle b;
        b.warp = rng.below(dispatch_tb::kNumWarps);
        b.unit = unit;
        b.pc = static_cast<uint32_t>(cycle);
        b.op = rng.below(1u << 10);
        b.rs1 = rng.below(dispatch_tb::kNumRegs);
        b.rs2 = rng.below(dispatch_tb::kNumRegs);
        b.imm = rng.next();
        b.active_mask = rng.next() | 1u;
        // One op in ~8 targets x0: executes, reserves nothing, writes back
        // nothing (§4.7).
        b.has_rd = true;
        b.rd = rng.below(8) == 0 ? 0 : 1 + rng.below(dispatch_tb::kNumRegs - 1);
        if (pending[b.warp][b.rs1] || pending[b.warp][b.rs2]) return false;
        if (b.rd != 0 && pending[b.warp][b.rd]) return false;
        if (b.rd != 0 && !bitmap_claim(kOffsets[pick], kTags[pick])) {
            return false;
        }
        if (b.rd != 0) pending[b.warp][b.rd] = true;
        if (unit == Unit::kDivide) {
            div_issued = true;
        } else {
            fixed[fixed_idx].issued = true;
        }
        face_valid = true;
        face_bundle = b;
        return true;
    }

    // The §4.7 lattice over the faces the TB is driving this cycle. The fixed
    // tier sees the SELECTED set — the skid ranks while the domain is frozen,
    // the result ranks otherwise — and this is also where the arbiter's two
    // input contracts are asserted against the traffic the TB generates.
    Pick reference_pick(bool frozen) {
        Pick p;
        const bool ldst = gather.presenting || smem.presenting;
        int sel_idx = -1;
        int sel_count = 0;
        for (int i = 0; i < dispatch_tb::kNumFixed; i++) {
            const bool v = frozen ? fixed[i].fxs_valid : fixed[i].fx_valid;
            if (v) {
                sel_idx = i;
                sel_count++;
            }
        }
        const bool div_front = !div_fifo.empty();
        const bool div_due = div_front && div_fifo_due.front() <= 0;

        // §4.7's central input contract, on the SELECTED set: one-hot-or-zero.
        if (sel_count > 1) {
            INFO("cycle " << cycle << " frozen " << frozen
                          << " selected fixed clients " << sel_count);
            FAIL("more than one selected fixed writeback presented");
        }
        // A selected fixed client may coincide with a due divide ONLY while
        // the domain is frozen — a held entry in the skid rank beside a divide
        // that came due during the lag cycle.
        if (sel_count > 0 && div_due && !frozen) {
            INFO("cycle " << cycle);
            FAIL("a selected fixed writeback coincided with a due divide on an "
                 "unfrozen cycle");
        }

        p.stall_eq = ldst && (sel_count > 0 || div_due);
        if (gather.presenting) {
            p.src = Pick::kGather;
            p.pkt = gather.head;
        } else if (smem.presenting) {
            p.src = Pick::kSmem;
            p.pkt = smem.head;
        } else if (sel_count > 0) {
            p.src = Pick::kFixed;
            p.idx = sel_idx;
            p.pkt = frozen ? fixed[sel_idx].fxs : fixed[sel_idx].fx;
        } else if (div_front) {
            p.src = Pick::kDiv;
            p.pkt = div_fifo.front();
        }
        return p;
    }

    // Drives the packed client-major set of SELECTED fixed faces (§4.7's
    // port shape): the skid rank while frozen, the result rank while not.
    template <typename MaskPort, typename DataPort>
    void drive_selected(bool frozen, uint8_t& pv, uint16_t& pw, uint16_t& pd,
                        MaskPort& pm, DataPort& pdata) {
        uint32_t v = 0;
        uint32_t warp = 0;
        uint32_t dest = 0;
        for (int i = 0; i < dispatch_tb::kNumFixed; i++) {
            const bool valid = frozen ? fixed[i].fxs_valid : fixed[i].fx_valid;
            const Packet& p = frozen ? fixed[i].fxs : fixed[i].fx;
            uint32_t mask = 0;
            if (valid) {
                v |= 1u << i;
                warp |= p.warp << (i * 3);
                dest |= p.dest << (i * 5);
                mask = p.mask;
            }
            pm[i] = mask;
            for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
                pdata[i * dispatch_tb::kLanes + lane] =
                    valid ? p.data.lane[lane] : 0u;
            }
        }
        pv = static_cast<uint8_t>(v);
        pw = static_cast<uint16_t>(warp);
        pd = static_cast<uint16_t>(dest);
    }

    // Drives every DUT input from the model state (pre-eval). `frozen` is
    // this cycle's registered stall, which the fixed faces' selection reads.
    void drive(bool frozen) {
        if (face_valid) {
            uint32_t words[dispatch_tb::kBundleWords];
            dispatch_tb::pack_bundle(face_bundle, words);
            for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
                dut.is_bundle_q[i] = words[i];
            }
            dut.is_valid_q = 1;
        } else {
            dut.is_valid_q = 0;
        }

        dut.wbr_valid_q = gather.presenting ? 1 : 0;
        if (gather.presenting) {
            dut.wbr_warp_q = gather.head.warp;
            dut.wbr_dest_q = gather.head.dest;
            dut.wbr_mask_q = gather.head.mask;
            dispatch_tb::set_wide(dut.wbr_data_q, gather.head.data);
        }
        dut.swb_valid_q = smem.presenting ? 1 : 0;
        if (smem.presenting) {
            dut.swb_warp_q = smem.head.warp;
            dut.swb_dest_q = smem.head.dest;
            dispatch_tb::set_wide(dut.swb_data_q, smem.head.data);
        }
        drive_selected(frozen, dut.fx_valid, dut.fx_warp, dut.fx_dest,
                       dut.fx_mask, dut.fx_data);
        const bool div_front = !div_fifo.empty();
        dut.dv_valid_q = div_front ? 1 : 0;
        dut.dv_due_q = (div_front && div_fifo_due.front() <= 0) ? 1 : 0;
        if (div_front) {
            const Packet& p = div_fifo.front();
            dut.dv_warp_q = p.warp;
            dut.dv_dest_q = p.dest;
            dut.dv_mask_q = p.mask;
            dispatch_tb::set_wide(dut.dv_data_q, p.data);
        }
    }

    // The unfrozen edge at a fixed unit: the skid rank takes what the result
    // rank is about to lose, and the result rank takes this edge's maturation
    // (or goes empty — the valid copy is unconditional, so an already-drained
    // entry never lingers in the skid).
    void advance_fixed(int i) {
        FixedModel& u = fixed[i];
        if (u.fxs_valid && !u.fxs_taken) {
            INFO("cycle " << cycle << " fixed client " << i << " warp "
                          << u.fxs.warp << " dest " << u.fxs.dest);
            FAIL("a fixed result left both writeback ranks without ever "
                 "winning the port");
        }
        u.fxs_valid = u.fx_valid;
        u.fxs = u.fx;
        u.fxs_taken = u.fx_taken;

        bool matured = false;
        if (u.armed && --u.countdown <= 0) {
            matured = true;
            u.armed = false;
            u.busy = false;
        }
        u.fx_valid = matured;
        u.fx_taken = false;
        if (matured) u.fx = u.armed_result;
    }

    // One full cycle. Returns what the TB observed of it.
    Obs step() {
        Obs o;
        // The freeze on this cycle is the PREVIOUS cycle's equation, one rank
        // late (§4.7). The DUT is checked against this prediction below.
        o.frozen = prev_stall_eq;
        const bool frozen = o.frozen;
        if (frozen) frozen_cycles++;

        // Client presentation countdowns (real cycles, freeze-exempt).
        LdstClient* clients[] = {&gather, &smem};
        for (LdstClient* c : clients) {
            if (!c->presenting && !c->inflight.empty()) {
                for (size_t k = 0; k < c->inflight.size(); k++) {
                    c->inflight[k].first--;
                }
                if (c->inflight.front().first <= 0) {
                    c->head = c->inflight.front().second;
                    c->inflight.pop_front();
                    c->presenting = true;
                }
            } else if (c->presenting) {
                for (size_t k = 0; k < c->inflight.size(); k++) {
                    c->inflight[k].first--;
                }
            }
        }
        if (!quiesce) {
            maybe_spawn_ldst(gather, false);
            maybe_spawn_ldst(smem, true);
        }

        // A new issue only lands on a face the previous cycle left free.
        if (!face_valid && !quiesce) {
            if (rng.below(3) != 0) try_issue();
        }

        drive(frozen);
        dut.eval();

        // §4.7's central input contract, restated on the pins the units are
        // now responsible for: at most one SELECTED fixed face is valid.
        {
            const uint32_t fxv = static_cast<uint32_t>(dut.fx_valid);
            INFO("cycle " << cycle << " frozen " << frozen);
            REQUIRE((fxv & (fxv - 1u)) == 0u);   // $onehot0
        }

        // ---- the registered freeze and its second rank --------------------
        // `wb_stall_q` is the equation one cycle late; `was_frozen_q` is the
        // freeze one cycle later again. A DUT that consumed the equation
        // combinationally, or one that took a second rank of it, diverges on
        // the first stall.
        {
            INFO("cycle " << cycle);
            REQUIRE(dut.wb_stall_q == (frozen ? 1 : 0));
            REQUIRE(dut.was_frozen_q == (prev_frozen ? 1 : 0));
        }

        // ---- combinational checks -----------------------------------------
        const Pick pick = reference_pick(frozen);
        const bool expect_win = pick.src != Pick::kNone;
        o.win = expect_win;
        o.wbr_accept = dut.wbr_accept != 0;
        o.swb_take = dut.swb_take != 0;
        o.fx_take = dut.fx_take;
        o.dv_take = dut.dv_take != 0;
        o.wb_stall_q = dut.wb_stall_q;
        o.was_frozen_q = dut.was_frozen_q != 0;
        o.fx_valid = dut.fx_valid;
        o.dv_valid_q = dut.dv_valid_q != 0;
        o.dv_due_q = dut.dv_due_q != 0;
        o.cmt_valid_q = dut.cmt_valid_q != 0;
        o.cmt_dest_q = dut.cmt_dest_q;

        // The GPRF write drive is internal to the cluster; its effect is
        // verified through the register image below and the grant wires here
        // (exactly one grant per winner, to the client the lattice names).
        const uint32_t grant_count =
            static_cast<uint32_t>(dut.wbr_accept) + dut.swb_take +
            static_cast<uint32_t>(__builtin_popcount(dut.fx_take)) +
            dut.dv_take;
        CHECK(grant_count == (expect_win ? 1u : 0u));
        {
            INFO("cycle " << cycle << " frozen " << frozen);
            CHECK(dut.wbr_accept == (pick.src == Pick::kGather ? 1 : 0));
            CHECK(dut.swb_take == (pick.src == Pick::kSmem ? 1 : 0));
            CHECK(dut.fx_take == (pick.src == Pick::kFixed
                                      ? (1u << pick.idx) : 0u));
            CHECK(dut.dv_take == (pick.src == Pick::kDiv ? 1 : 0));
        }

        // Dispatch face vs the mirror; operand vectors vs the register image.
        CHECK(dut.dp_valid_q == (exp_dp_valid ? 1 : 0));
        if (exp_dp_valid) {
            const Bundle& b = exp_dp_bundle;
            LaneVec exp_a;
            LaneVec exp_b;
            for (int i = 0; i < dispatch_tb::kLanes; i++) {
                exp_a.lane[i] = regs[b.warp][i][b.rs1];
                exp_b.lane[i] = regs[b.warp][i][b.rs2];
            }
            CHECK(dispatch_tb::get_wide(dut.dp_op_a_q) == exp_a);
            CHECK(dispatch_tb::get_wide(dut.dp_op_b_q) == exp_b);
        }

        // cmt_* is the previous cycle's winner.
        CHECK(dut.cmt_valid_q == (prev_win_valid ? 1 : 0));
        if (prev_win_valid) {
            CHECK(dut.cmt_warp_q == prev_win.warp);
            CHECK(dut.cmt_dest_q == prev_win.dest);
            CHECK(dut.cmt_mask_q == prev_win.mask);
        }

        // ---- edge effects (model commits) ---------------------------------
        // Winner commits to the register image and frees its client model.
        if (expect_win) {
            const Packet& win = pick.pkt;
            for (int i = 0; i < dispatch_tb::kLanes; i++) {
                if ((win.mask >> i) & 1u) {
                    regs[win.warp][i][win.dest] = win.data.lane[i];
                }
            }
            pending[win.warp][win.dest] = false;
            switch (pick.src) {
                case Pick::kGather: gather.presenting = false; break;
                case Pick::kSmem:   smem.presenting = false;   break;
                case Pick::kFixed: {
                    FixedModel& u = fixed[pick.idx];
                    fixed_grants++;
                    if (frozen) {
                        // Drained from the skid rank: the entry an LDST
                        // preempted on the arbitration cycle.
                        skid_grants++;
                        INFO("cycle " << cycle << " client " << pick.idx);
                        CHECK(u.fxs_taken == false);
                        u.fxs_taken = true;
                    } else {
                        INFO("cycle " << cycle << " client " << pick.idx);
                        CHECK(u.fx_taken == false);
                        u.fx_taken = true;
                    }
                    break;
                }
                case Pick::kDiv:
                    // §4.6's completion-slot clear is exempt from the freeze:
                    // a held due divide can be granted on a frozen cycle.
                    if (frozen) frozen_div_grants++;
                    div_fifo.pop_front();
                    div_fifo_due.pop_front();
                    break;
                default: break;
            }
        }

        // The dispatched op enters its modeled unit. The dispatch face holds
        // through a frozen cycle, so the unit must accept exactly once — on an
        // unfrozen cycle, the same edge every other domain member advances on.
        if (!frozen && exp_dp_valid) {
            const Bundle& b = exp_dp_bundle;
            LaneVec a = dispatch_tb::get_wide(dut.dp_op_a_q);
            LaneVec o_b = dispatch_tb::get_wide(dut.dp_op_b_q);
            Packet p;
            p.warp = b.warp;
            p.dest = b.rd;
            p.mask = b.active_mask;
            p.data = unit_fn(b.unit, a, o_b, b.imm);
            switch (b.unit) {
                case Unit::kAlu:
                case Unit::kMultiply:
                case Unit::kSfu: {
                    const int idx = b.unit == Unit::kAlu      ? 0
                                    : b.unit == Unit::kMultiply ? 1
                                                                : 2;
                    static const int kLat[] = {kOffsetAlu, kOffsetMul,
                                               kOffsetSfu};
                    fixed[idx].issued = false;
                    if (b.rd != 0) {
                        REQUIRE(!fixed[idx].armed);
                        fixed[idx].busy = true;
                        fixed[idx].armed = true;
                        // Dispatch stands at issue+2; the result matures at
                        // issue+offset, i.e. offset-2 non-frozen cycles from
                        // now.
                        fixed[idx].countdown = kLat[idx] - 2;
                        fixed[idx].armed_result = p;
                    }
                    break;
                }
                case Unit::kDivide: {
                    div_issued = false;
                    if (b.rd != 0) {
                        div_busy = true;
                        div_op.compute_left =
                            2 + static_cast<int>(rng.below(20));
                        div_op.due_in = kOffsetDiv - 2;
                        div_op.result = p;
                    }
                    break;
                }
                default: break;
            }
        }

        // ---- non-frozen advancement (the §4.3/§4.7 freeze scope) ----------
        if (!frozen) {
            // Issue face consumed by opcol; the mirror advances.
            exp_dp_valid = face_valid;
            if (face_valid) exp_dp_bundle = face_bundle;
            face_valid = false;

            bitmap[bitmap_head] = Slot::kFree;
            bitmap_head = (bitmap_head + 1) % kBitmapLen;

            for (int i = 0; i < dispatch_tb::kNumFixed; i++) advance_fixed(i);

            for (size_t k = 0; k < div_fifo_due.size(); k++) div_fifo_due[k]--;
            if (div_busy) {
                div_op.due_in--;
                if (--div_op.compute_left <= 0) {
                    div_fifo.push_back(div_op.result);
                    div_fifo_due.push_back(div_op.due_in);
                    div_busy = false;
                }
            }
        }

        prev_win_valid = expect_win;
        if (expect_win) prev_win = pick.pkt;
        prev_frozen = frozen;
        prev_stall_eq = pick.stall_eq;

        tick(dut);
        cycle++;
        return o;
    }

    void steps(int n) {
        for (int i = 0; i < n; i++) step();
    }

    // Places a register-read on the issue face: an op dispatched to no modeled
    // unit, so the only thing it does is present two operand vectors that the
    // per-cycle image check compares against the reference.
    void stage_read(uint32_t warp, uint32_t rs1, uint32_t rs2) {
        Bundle b;
        b.warp = warp;
        b.unit = Unit::kSystem;
        b.has_rd = false;
        b.rs1 = rs1;
        b.rs2 = rs2;
        face_bundle = b;
        face_valid = true;
    }

    // Fills a deterministic packet for the directed arms.
    Packet make_packet(uint32_t warp, uint32_t dest, uint32_t mask,
                       uint32_t seed) {
        Packet p;
        p.warp = warp;
        p.dest = dest;
        p.mask = mask;
        for (int i = 0; i < dispatch_tb::kLanes; i++) {
            p.data.lane[i] = seed + static_cast<uint32_t>(i);
        }
        return p;
    }
};

}  // namespace

TEST_CASE("opcol_wb_cluster: closed-loop randomized spine traffic") {
    ClusterHarness h(tb_seed());
    for (int i = 0; i < 6000; i++) h.step();
    // The traffic mix must actually have exercised the freeze AND the skid
    // drain — a sweep that never froze would leave the whole §4.7 preemption
    // path uncovered, and one that froze but never drained a held entry from
    // the skid rank would pass against a DUT with no skid at all.
    INFO("frozen cycles: " << h.frozen_cycles
         << " fixed grants: " << h.fixed_grants
         << " skid grants: " << h.skid_grants);
    CHECK(h.frozen_cycles > 0u);
    CHECK(h.skid_grants > 0u);
    CHECK(h.fixed_grants > h.skid_grants);
}

TEST_CASE("opcol_wb_cluster: a preempted fixed result drains from the skid "
          "rank on the frozen cycle") {
    // §4.7's schedule claim, directed. An LDST-typed source and a due fixed
    // writeback collide at N: the LDST takes the port, the equation stands,
    // and the freeze lands at N+1. The result rank's own advance at N's edge
    // would have discarded the preempted entry, so the skid rank must hold it
    // and the arbiter must select the skid — draining it at N+1, exactly the
    // cycle an immediately consumed stall would have drained it. The successor
    // that landed in the result rank at N's edge follows at N+2.
    ClusterHarness h(tb_seed() ^ 0x0C1Du);
    h.quiesce = true;
    h.steps(2);

    // Stage the collision: an ALU result standing in the result rank with a
    // successor one edge behind it, and a gather presenting on the same cycle.
    const Packet held = h.make_packet(2, 7, 0xFFFFFFFFu, 0x1111'0000u);
    const Packet next = h.make_packet(2, 8, 0xFFFFFFFFu, 0x2222'0000u);
    h.fixed[0].fx_valid = true;
    h.fixed[0].fx = held;
    h.fixed[0].armed = true;
    h.fixed[0].countdown = 1;      // matures at N's edge, into the result rank
    h.fixed[0].armed_result = next;
    h.gather.head = h.make_packet(1, 9, 0xFFFFFFFFu, 0x3333'0000u);
    h.gather.presenting = true;

    // N — the arbitration cycle. The domain is NOT yet frozen: the unit
    // presents its result rank, the gather wins, the fixed loses, and the
    // equation stands for the next cycle.
    Obs o = h.step();
    CHECK(o.frozen == false);
    CHECK(o.wb_stall_q == 0u);
    CHECK(o.fx_valid == 1u);          // the due entry, on the face
    CHECK(o.wbr_accept);
    CHECK(o.fx_take == 0u);

    // N+1 — frozen, the port free. The unit's face has switched to the skid
    // rank, so the held entry is what the lattice sees, and it drains; the
    // successor sits behind it in the result rank, off the face.
    o = h.step();
    CHECK(o.frozen);
    CHECK(o.wb_stall_q == 1u);
    CHECK(o.was_frozen_q == false);   // the freeze's own first cycle
    CHECK(o.fx_valid == 1u);          // the held entry, on the face
    CHECK(o.fx_take == 1u);
    for (int i = 0; i < dispatch_tb::kLanes; i++) {
        CHECK(h.regs[2][i][7] == held.data.lane[i]);
    }

    // N+2 — unfrozen. The skid still carries its copy (the edge ending a
    // frozen cycle holds it) but the face has switched back to the result
    // rank, so the successor is what the lattice sees and the already-drained
    // entry never reaches the port a second time.
    o = h.step();
    CHECK(o.frozen == false);
    CHECK(o.wb_stall_q == 0u);
    CHECK(o.was_frozen_q);            // the second rank, one behind
    CHECK(o.fx_valid == 1u);          // the successor, on the face
    CHECK(o.fx_take == 1u);
    CHECK(o.cmt_valid_q);
    CHECK(o.cmt_dest_q == 7u);        // N+1's winner, one rank behind
    for (int i = 0; i < dispatch_tb::kLanes; i++) {
        CHECK(h.regs[2][i][8] == next.data.lane[i]);
    }

    // N+3 — the successor's commit pulse. Its own skid copy stands behind an
    // empty result rank, already drained; unfrozen, the face reads empty and
    // nothing is granted.
    o = h.step();
    CHECK(o.cmt_dest_q == 8u);
    CHECK(o.fx_valid == 0u);
    CHECK(o.fx_take == 0u);

    // N+4 — the port idle, the ranks empty.
    o = h.step();
    CHECK(o.fx_valid == 0u);
    CHECK(o.win == false);
    CHECK(h.skid_grants == 1u);
    CHECK(h.fixed_grants == 2u);

    // Both values really reached the register file: read them back through
    // the real GPRF path (the per-cycle operand check does the comparison
    // against the reference image).
    h.stage_read(2, 7, 8);
    h.steps(3);
}

TEST_CASE("opcol_wb_cluster: a due divide is granted on a frozen cycle") {
    // §4.6/§4.7's completion-slot exemption, directed. A due divide preempted
    // by an LDST at N asserts the equation, so N+1 is frozen — and the divide
    // must still be granted there, from a port the LDST has left free. A
    // divide whose grant were gated by the freeze would re-present forever and
    // wedge the unit's occupancy on a busy bit that never falls.
    ClusterHarness h(tb_seed() ^ 0x0D14u);
    h.quiesce = true;
    h.steps(2);

    const Packet q = h.make_packet(5, 11, 0xFFFFFFFFu, 0x4444'0000u);
    h.div_fifo.push_back(q);
    h.div_fifo_due.push_back(0);          // due THIS cycle
    h.pending[5][11] = true;
    h.gather.head = h.make_packet(6, 12, 0xFFFFFFFFu, 0x5555'0000u);
    h.gather.presenting = true;

    // N — the gather takes the port over the due divide (§4.7's tier 1 over
    // tier 3): the equation stands and nothing is frozen yet.
    Obs o = h.step();
    CHECK(o.frozen == false);
    CHECK(o.wb_stall_q == 0u);
    CHECK(o.wbr_accept);
    CHECK(o.dv_take == false);
    CHECK(o.dv_due_q);

    // N+1 — frozen, and the divide drains anyway.
    o = h.step();
    CHECK(o.frozen);
    CHECK(o.wb_stall_q == 1u);
    CHECK(o.dv_valid_q);
    CHECK(o.dv_due_q);
    CHECK(o.dv_take);
    CHECK(h.frozen_div_grants == 1u);
    for (int i = 0; i < dispatch_tb::kLanes; i++) {
        CHECK(h.regs[5][i][11] == q.data.lane[i]);
    }

    // The slot is empty from the next cycle and the freeze lifts with it.
    o = h.step();
    CHECK(o.frozen == false);
    CHECK(o.dv_valid_q == false);
    CHECK(o.cmt_valid_q);
    CHECK(o.cmt_dest_q == 11u);

    // The quotient reached the register file through the port it won on a
    // frozen cycle.
    h.stage_read(5, 11, 11);
    h.steps(3);
}

TEST_CASE("opcol_wb_cluster: final register-image sweep") {
    ClusterHarness h(tb_seed() ^ 0x9E37u);
    for (int i = 0; i < 3000; i++) h.step();

    // Quiesce: stop issuing and let every in-flight writeback drain.
    h.quiesce = true;
    for (int i = 0; i < kBitmapLen + 64; i++) {
        h.step();
    }

    // Sweep every {warp, reg} through the real read path (an issue-face read
    // with rs1 = the swept register) and compare the operand vector against
    // the image.
    for (uint32_t warp = 0; warp < dispatch_tb::kNumWarps; warp++) {
        for (uint32_t reg = 0; reg < dispatch_tb::kNumRegs; reg++) {
            Bundle b;
            b.warp = warp;
            b.unit = Unit::kSystem;   // dispatched to no modeled unit
            b.has_rd = false;
            b.rs1 = reg;
            b.rs2 = reg;
            uint32_t words[dispatch_tb::kBundleWords];
            dispatch_tb::pack_bundle(b, words);
            for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
                h.dut.is_bundle_q[i] = words[i];
            }
            h.dut.is_valid_q = 1;
            tick(h.dut);
            h.dut.is_valid_q = 0;
            h.dut.eval();
            REQUIRE(h.dut.dp_valid_q == 1);
            LaneVec got = dispatch_tb::get_wide(h.dut.dp_op_a_q);
            for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
                INFO("warp " << warp << " reg " << reg << " lane " << lane);
                CHECK(got.lane[lane] == h.regs[warp][lane][reg]);
            }
            tick(h.dut);
        }
    }
}
