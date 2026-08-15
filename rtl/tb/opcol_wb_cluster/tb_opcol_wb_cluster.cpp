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
//     TB itself drives.
//
// The freeze contract is exercised throughout: on a wb_stall cycle the TB
// holds its issue face, its unit pipelines, and the bitmap head (the §4.3
// lockstep-freeze rule) while its gather/SMEM models keep advancing (the
// §4.7 exemptions) — a TB that advanced the bitmap on a frozen cycle would
// mis-predict every subsequent due slot, and one that advanced a unit pipe
// would present a result on a cycle the scheduler never reserved.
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

// A modeled fixed-latency unit: at most one op in flight; `countdown`
// non-frozen cycles until its single-entry buffer goes valid.
struct FixedModel {
    bool busy = false;
    int countdown = 0;
    Packet result;
    bool buffer_valid = false;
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

    // Issue face state (held frozen through stalls by this driver).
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
    bool div_busy = false;
    DivInFlight div_op;
    std::deque<Packet> div_fifo;               // completed, awaiting the port
    std::deque<int> div_fifo_due;              // per-entry cycles-to-due

    // LDST-typed clients (freeze-exempt): pending packets counting real
    // cycles down to presentation, then held until the grant.
    struct LdstClient {
        std::deque<std::pair<int, Packet>> inflight;
        bool presenting = false;
        Packet head;
    };
    LdstClient gather;
    LdstClient smem;

    // When set, the driver spawns no client traffic and issues nothing —
    // the drain mode the final image sweep uses.
    bool quiesce = false;

    // Previous-cycle winner, for the cmt_* (+1) check.
    bool prev_win_valid = false;
    Packet prev_win;
    bool prev_stall = false;

    explicit ClusterHarness(uint32_t seed) : rng(seed) {
        dut.rst_n = 0;
        dut.is_valid_q = 0;
        dut.wbr_valid_q = 0;
        dut.swb_valid_q = 0;
        dut.fx_valid_q = 0;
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
        client.inflight.emplace_back(1 + static_cast<int>(rng.below(8)), p);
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
        if (unit == Unit::kDivide) {
            if (div_busy || !div_fifo.empty()) return false;
        } else if (fixed[fixed_idx].busy) {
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
        face_valid = true;
        face_bundle = b;
        return true;
    }

    // The §4.7 lattice over the faces the TB is driving this cycle: returns
    // whether a winner exists and fills `win`; `expect_stall` per the rule.
    bool reference_pick(Packet& win, bool& expect_stall) {
        const bool ldst = gather.presenting || smem.presenting;
        bool fixed_valid = false;
        int fixed_idx = -1;
        for (int i = 0; i < dispatch_tb::kNumFixed; i++) {
            if (fixed[i].buffer_valid) {
                fixed_valid = true;
                fixed_idx = i;
            }
        }
        const bool div_front = !div_fifo.empty();
        const bool div_due = div_front && div_fifo_due.front() <= 0;
        expect_stall = ldst && (fixed_valid || div_due);
        if (gather.presenting) { win = gather.head; return true; }
        if (smem.presenting)   { win = smem.head;   return true; }
        if (fixed_valid)       { win = fixed[fixed_idx].result; return true; }
        if (div_front)         { win = div_fifo.front(); return true; }
        return false;
    }

    // Drives every DUT input from the model state (pre-eval).
    void drive() {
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
        uint32_t fxv = 0;
        uint32_t fxw = 0;
        uint32_t fxd = 0;
        for (int i = 0; i < dispatch_tb::kNumFixed; i++) {
            if (!fixed[i].buffer_valid) continue;
            fxv |= 1u << i;
            const Packet& p = fixed[i].result;
            fxw |= p.warp << (i * 3);
            fxd |= p.dest << (i * 5);
            dut.fx_mask_q[i] = p.mask;   // 32-bit slice i of the 96-bit port
            for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
                dut.fx_data_q[i * dispatch_tb::kLanes + lane] = p.data.lane[lane];
            }
        }
        dut.fx_valid_q = fxv;
        dut.fx_warp_q = static_cast<uint16_t>(fxw);
        dut.fx_dest_q = static_cast<uint16_t>(fxd);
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

    // One full cycle. Returns the stall state it observed.
    bool step() {
        // Client presentation countdowns (real cycles, freeze-exempt).
        auto advance_client = [](LdstClient& c) {
            if (!c.presenting && !c.inflight.empty()) {
                for (auto& e : c.inflight) e.first--;
                if (c.inflight.front().first <= 0) {
                    c.head = c.inflight.front().second;
                    c.inflight.pop_front();
                    c.presenting = true;
                }
            } else if (c.presenting) {
                for (auto& e : c.inflight) e.first--;
            }
        };
        advance_client(gather);
        advance_client(smem);
        if (!quiesce) {
            maybe_spawn_ldst(gather, false);
            maybe_spawn_ldst(smem, true);
        }

        // A new issue only lands on a face the previous cycle left free.
        if (!face_valid && !quiesce) {
            if (rng.below(3) != 0) try_issue();
        }

        drive();
        dut.eval();

        // ---- combinational checks -----------------------------------------
        Packet win;
        bool expect_stall = false;
        const bool expect_win = reference_pick(win, expect_stall);
        CHECK(dut.wb_stall == (expect_stall ? 1 : 0));
        // The GPRF write drive is internal to the cluster; its effect is
        // verified through the register image below and the grant wires here
        // (exactly one grant per winner, none otherwise).
        const uint32_t grant_count =
            static_cast<uint32_t>(dut.wbr_accept) + dut.swb_take +
            static_cast<uint32_t>(__builtin_popcount(dut.fx_take)) +
            dut.dv_take;
        CHECK(grant_count == (expect_win ? 1u : 0u));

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
        CHECK(dut.was_stalled_q == (prev_stall ? 1 : 0));

        const bool stall = dut.wb_stall != 0;

        // ---- edge effects (model commits) ---------------------------------
        // Winner commits to the register image and frees its client model.
        if (expect_win) {
            for (int i = 0; i < dispatch_tb::kLanes; i++) {
                if ((win.mask >> i) & 1u) {
                    regs[win.warp][i][win.dest] = win.data.lane[i];
                }
            }
            pending[win.warp][win.dest] = false;
            if (gather.presenting) {
                CHECK(dut.wbr_accept == 1);
                gather.presenting = false;
            } else if (smem.presenting) {
                CHECK(dut.swb_take == 1);
                smem.presenting = false;
            } else {
                bool taken = false;
                for (int i = 0; i < dispatch_tb::kNumFixed; i++) {
                    if (fixed[i].buffer_valid) {
                        CHECK(((dut.fx_take >> i) & 1u) == 1u);
                        fixed[i].buffer_valid = false;
                        fixed[i].busy = false;
                        taken = true;
                    }
                }
                if (!taken) {
                    CHECK(dut.dv_take == 1);
                    div_fifo.pop_front();
                    div_fifo_due.pop_front();
                }
            }
        }

        // The dispatched op enters its modeled unit (dispatch happens on the
        // cycle its presentation stands; frozen cycles re-present and the
        // unit must not double-accept — accept only on a non-stalled cycle,
        // the sim's gated-commit shape).
        if (!stall && exp_dp_valid) {
            const Bundle& b = exp_dp_bundle;
            LaneVec a = dispatch_tb::get_wide(dut.dp_op_a_q);
            LaneVec o = dispatch_tb::get_wide(dut.dp_op_b_q);
            Packet p;
            p.warp = b.warp;
            p.dest = b.rd;
            p.mask = b.active_mask;
            p.data = unit_fn(b.unit, a, o, b.imm);
            switch (b.unit) {
                case Unit::kAlu:
                case Unit::kMultiply:
                case Unit::kSfu: {
                    const int idx = b.unit == Unit::kAlu      ? 0
                                    : b.unit == Unit::kMultiply ? 1
                                                                : 2;
                    static const int kLat[] = {kOffsetAlu, kOffsetMul,
                                               kOffsetSfu};
                    if (b.rd != 0) {
                        fixed[idx].busy = true;
                        // Dispatch stands at issue+2; the buffer goes valid
                        // at issue+offset, i.e. offset-2 non-frozen cycles
                        // from now.
                        fixed[idx].countdown = kLat[idx] - 2;
                        fixed[idx].result = p;
                    }
                    break;
                }
                case Unit::kDivide: {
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
        if (!stall) {
            // Issue face consumed by opcol; the mirror advances.
            exp_dp_valid = face_valid;
            if (face_valid) exp_dp_bundle = face_bundle;
            face_valid = false;

            bitmap[bitmap_head] = Slot::kFree;
            bitmap_head = (bitmap_head + 1) % kBitmapLen;

            for (int i = 0; i < dispatch_tb::kNumFixed; i++) {
                if (fixed[i].busy && !fixed[i].buffer_valid) {
                    if (--fixed[i].countdown <= 0) {
                        fixed[i].buffer_valid = true;
                    }
                }
            }
            for (auto& d : div_fifo_due) d--;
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
        if (expect_win) prev_win = win;
        prev_stall = stall;

        tick(dut);
        cycle++;
        return stall;
    }
};

}  // namespace

TEST_CASE("opcol_wb_cluster: closed-loop randomized spine traffic") {
    ClusterHarness h(tb_seed());
    int stall_cycles = 0;
    for (int i = 0; i < 6000; i++) {
        if (h.step()) stall_cycles++;
    }
    // The traffic mix must actually have exercised the freeze — a sweep that
    // never stalled would leave the whole §4.7 preemption path uncovered.
    CHECK(stall_cycles > 0);
    INFO("stall cycles: " << stall_cycles);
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
