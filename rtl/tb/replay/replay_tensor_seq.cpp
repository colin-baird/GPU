// replay_tensor_seq — L2 workload trace replay for rtl/core/tensor_seq.sv.
//
// DUT boundary driven:   the ADMITTED-OP VIEW (str_valid / str_cmd / the two
//                        slot legs / str_ready_next3) reconstructed from the
//                        capture's OP_ACCEPT and SMEM_EVENT streams per
//                        tensor_stage's own admit and start-gate rules, the
//                        scratchpad grant from the capture's ownership stream,
//                        and the read-out returns from the seeded index-keyed
//                        generator.
// DUT boundary observed: the whole schedule — every index cycle of every beat
//                        run, every str_take, and the descriptor/done stream —
//                        compared against the START and COMPLETION cycles the
//                        capture itself recorded, mapped through spec section
//                        4.6.1's fixed offsets.
//
// THE EQUALITY THIS PROVES. The capture's TMEM_WRITE windows and COMPLETION
// records were produced by the timing model's OWN scheduler
// (compute_pipeline_earliest / compute_completion) over real workloads. A
// TMMA's weight-stream start is its completion minus the pinned tile latency
// and a move's execute cycle is its completion minus one, so the capture states
// every op's start cycle exactly. Requiring the unit's beat runs to begin at
// `S - TENSOR_RD_LEAD` and its descriptors to ride the commits those starts
// imply is therefore the sim-mirror claim proved at the wire over the whole
// captured corpus — not "the unit produced a legal schedule" but "the unit
// produced THIS schedule".
//
// WHAT THE CAPTURE DOES NOT RECORD, AND HOW IT IS RECONSTRUCTED.
//   * HEAD VISIBILITY. The cycle an op reaches the sequencer's admitted head is
//     tensor_stage's, and the trace has no field for it. It is rebuilt from the
//     rules in tensor_stage.sv's ADMIT VIEW section: an op reaches the arrival
//     head one cycle after its OP_ACCEPT; a TMMA is admitted on the cycle its
//     fill is DECIDED, which is one cycle before the first read the fill-read
//     stream names outright; a move is admitted as soon as it is startable,
//     i.e. once the fill in progress is on its last read and no TMEMLD burst is
//     still owed; and the admitted head advances one cycle after each take.
//     This matters, and is not a formality — see the residual lead below.
//   * RESIDENCY. A fill decided at F reads on F+1 .. F+FILL_READS and its slot
//     is resident at F+FILL_READS+1, so `str_ready_next3` — which is
//     `str_ready` TENSOR_RD_LEAD cycles early, clamped at the fill's first read
//     — rises at F + 1 + max(FILL_READS - TENSOR_RD_LEAD, 0). The fill groups
//     are recovered from the SMEM_EVENT fill-read stream by matching each
//     TMMA's own bank-row addresses, so the residency schedule is the capture's
//     rather than an assumption.
//   * Operand BYTES: the timing model moves none, and this unit only forwards
//     them. They come from an index-keyed generator, so the rows driven in and
//     the rows the pass-through check expects agree by construction.
//
// WHICH EXPECTATIONS ARE INDEPENDENT. Every TMMA's beat-run start cycles, every
// TMMA's take, and every move's completion pulse come from the capture alone and
// are fully independent expectations. A MOVE's take and descriptor cycle are
// not: a move's commit is `max(S - lead, head_visible)`, and head visibility is
// reconstructed here, so those two are consistency checks against the
// reconstruction — called out as such, exactly as replay_tensor_stage calls out
// its inverted `smem_port_busy_q`. The reconstruction is still bounded from
// above rather than free: a head-visibility cycle later than the capture's own
// start cycle moves the move's completion pulse off C, which the independent
// done check fails on.
//
// THE KNOWN RESIDUAL DIVERGENCE, AND WHY THIS REPLAY COUNTS IT RATHER THAN
// HIDING IT. tensor_seq's commit for a TMEMZ leads its start by
// r = min(TENSOR_RD_LEAD, S - head_visible), and the module header records that
// an arrival-bound TMEMZ — one that becomes the head fewer than TENSOR_RD_LEAD
// cycles before its strict-order start — passes TENSOR_RD_LEAD - r cycles of
// its clamp on to a TMMA behind it whose operands are already resident. The
// timing model has no such clamp, so on any op pair that hits that corner the
// RTL starts the trailing tile up to TENSOR_RD_LEAD cycles later than the
// capture. This replay therefore CENSUSES every TMEMZ by its r, prints the
// counts, and — if a divergence lands on one — names it as the known residual
// and still exits nonzero. Masking it would turn a bounded, documented,
// architecturally visible deviation into an invisible one.
#include "Vtensor_seq.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"

#include "gpu_sim/config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace rtl_replay;

constexpr uint32_t WARP_MAX = 8;
constexpr uint32_t ROW_LIMIT = 1u << 12;
constexpr uint32_t ADDR_LIMIT = 1u << 15;
constexpr unsigned DIM = gpu_sim::TENSOR_ARRAY_DIM;
// tensor_pkg::TENSOR_RD_LEAD -- tensor_stage's read-out depth, and therefore
// the lead the sequencer drives its index port with.
constexpr uint64_t RD_LEAD = 3;
// A move's two offsets from its single execute cycle S (spec 4.6.1's move
// timing): the SEQUENCER's completion -- the cycle desc_done_q pulses and the
// next op chains on -- is S+1, while the row write tensor_mem PRESENTS, and the
// cycle the capture's COMPLETION record names, is S+2.
constexpr uint64_t MOVE_CHAIN = 1;
constexpr uint64_t MOVE_COMPLETION = 2;

// The geometry the DUT is BUILT at (rtl/tb/replay/CMakeLists.txt builds it at
// the shipped defaults), taken from the sim's config defaults so the two cannot
// drift silently.
unsigned pair_slots() { return gpu_sim::SimConfig{}.tensor_stage_pair_slots; }

uint32_t op_code(TraceOpType type) {
    switch (type) {
        case TraceOpType::TMEMLD: return 1;
        case TraceOpType::TMEMZ:  return 2;
        default:                  return 0;
    }
}

uint64_t pack_cmd(uint32_t op, uint32_t warp, uint32_t row, bool hi,
                  uint32_t a_base, uint32_t b_base) {
    return (static_cast<uint64_t>(op & 0x3u) << 46) |
           (static_cast<uint64_t>(warp & 0x7u) << 43) |
           (static_cast<uint64_t>(row & 0xFFFu) << 31) |
           (static_cast<uint64_t>(hi ? 1u : 0u) << 30) |
           (static_cast<uint64_t>(a_base & 0x7FFFu) << 15) |
           static_cast<uint64_t>(b_base & 0x7FFFu);
}

uint8_t echo_byte(uint32_t seed, unsigned slot, unsigned row, unsigned lane,
                  bool weight) {
    uint32_t h = (slot * 0x9E3779B9u) ^ (row * 0x85EBCA6Bu) ^
                 (lane * 0xC2B2AE35u) ^ seed ^ (weight ? 0x5A5A5A5Au : 0u);
    h ^= h >> 15;
    h *= 0x2545F491u;
    h ^= h >> 13;
    return static_cast<uint8_t>((h & 0xFFu) | 0x01u);
}

std::string hex(uint64_t value) {
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(value));
    return buf;
}

// One op, fully resolved into the schedule this replay drives and checks.
struct Driven {
    TraceOpType type = TraceOpType::TMMA;
    uint64_t packed = 0;
    uint32_t warp = 0;
    uint32_t row = 0;
    bool hi = false;

    uint64_t accept = 0;      // OP_ACCEPT cycle
    uint64_t start = 0;       // S: weight-stream start, or the move's execute
    uint64_t completion = 0;  // C, from the capture's COMPLETION record

    // Reconstructed from tensor_stage's admit rules.
    uint64_t admit = 0;       // earliest cycle it can be the admitted head
    uint64_t ready2 = 0;      // TMMA only: str_ready_next3 rises here
    unsigned w_slot = 0;
    unsigned a_slot = 0;

    // The census: how far the commit leads the start, per the header's rule.
    uint64_t head_visible = 0;
    uint64_t commit = 0;
    unsigned residual = 0;
};

// One driven read-out index, for the two-cycle echo.
struct EchoSlot {
    bool w_valid = false;
    unsigned w_slot = 0;
    unsigned w_row = 0;
    bool a_valid = false;
    unsigned a_slot = 0;
    unsigned a_row = 0;
};

struct Dut {
    Vtensor_seq core;

    void drive_view(bool valid, uint64_t cmd, unsigned w_slot, unsigned a_slot,
                    bool ready2) {
        core.str_valid = valid ? 1 : 0;
        core.str_queued = valid ? 1 : 0;   // the trace's admitted view is the queued view
        core.str_cmd = cmd;
        core.str_w_slot = static_cast<uint8_t>(w_slot);
        core.str_a_slot = static_cast<uint8_t>(a_slot);
        core.str_ready_next3 = ready2 ? 1 : 0;
    }

    void drive_return(const EchoSlot& slot, uint32_t seed) {
        core.w_rd_valid_q = slot.w_valid ? 1 : 0;
        core.a_rd_valid_q = slot.a_valid ? 1 : 0;
        for (unsigned w = 0; w < (DIM + 3) / 4; w++) {
            uint32_t wword = 0;
            uint32_t aword = 0;
            for (unsigned b = 0; b < 4 && (w * 4 + b) < DIM; b++) {
                const unsigned lane = w * 4 + b;
                wword |= static_cast<uint32_t>(
                             echo_byte(seed, slot.w_slot, slot.w_row, lane,
                                       true))
                         << (8 * b);
                aword |= static_cast<uint32_t>(
                             echo_byte(seed, slot.a_slot, slot.a_row, lane,
                                       false))
                         << (8 * b);
            }
            core.w_rd_data_q[w] = wword;
            core.a_rd_data_q[w] = aword;
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    ReplayOptions options;
    BoundaryTrace trace;
    std::vector<ReplayOp> ops;
    try {
        options = parse_replay_options(
            argc, argv,
            "replay_tensor_seq: rebuilds a captured TENSOR workload trace's "
            "admitted-op view, residency and grant windows, drives them into "
            "rtl/core/tensor_seq.sv, and requires the unit's beat-run start "
            "cycles and descriptor schedule to reproduce the capture's own op "
            "start and completion cycles exactly.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_seq: " << error.what() << "\n";
        return 2;
    }

    if (ops.empty()) {
        std::cerr << "replay_tensor_seq: this trace slice resolves no completed "
                     "op, so there is nothing to drive into the unit\n";
        return 2;
    }
    const uint64_t dim = trace.config.array_dim;
    const uint32_t row_bytes = trace.config.row_bytes();
    if (dim != DIM || row_bytes == 0) {
        std::cerr << "replay_tensor_seq: the capture's geometry does not fit "
                     "the built DUT\n";
        return 2;
    }

    // ---- ops, with the start cycle the capture states -----------------------
    std::vector<Driven> driven;
    driven.reserve(ops.size());
    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const OpAcceptRecord& accept = trace.op_accepts[i];
        if (op.warp >= WARP_MAX || op.effective_row >= ROW_LIMIT ||
            op.a_base >= ADDR_LIMIT || op.b_base >= ADDR_LIMIT) {
            std::cerr << "replay_tensor_seq: OP_ACCEPT " << i
                      << " carries a field wider than the RTL record\n";
            return 2;
        }
        if (accept.cycle < trace.anchor_logical) {
            std::cerr << "replay_tensor_seq: an accept precedes the trace "
                         "anchor -- the capture begins mid-op\n";
            return 2;
        }
        Driven entry;
        entry.type = op.type;
        entry.warp = op.warp;
        entry.row = op.effective_row;
        entry.hi = op.tmma_hi;
        entry.accept = accept.cycle;
        // A TMMA's start is its weight-stream start; a move's is its single
        // execute cycle, MOVE_COMPLETION before the row write the uniform
        // completion rule puts its completion on. `completion` is what THIS
        // unit publishes -- a TMMA's is the drain's and a move's is its own
        // desc_done_q cycle, S + MOVE_CHAIN. Both are the capture's own cycles:
        // the ordering rules this unit owns are spec section 4.6.1's, and the
        // tile latency they chain on is the same one the capture was produced
        // under.
        entry.start = op.type == TraceOpType::TMMA
                          ? op.weight_start
                          : op.completion_cycle - MOVE_COMPLETION;
        entry.completion = op.type == TraceOpType::TMMA
                               ? op.completion_cycle
                               : entry.start + MOVE_CHAIN;
        entry.packed = pack_cmd(op_code(op.type), op.warp, op.effective_row,
                                op.tmma_hi, op.a_base, op.b_base);
        driven.push_back(entry);
    }
    const uint64_t last_start = driven.back().start;

    // ---- the capture's scratchpad stream ------------------------------------
    std::vector<std::pair<uint64_t, uint32_t>> fill_reads;  // cycle, address
    std::set<uint64_t> burst_reads;
    std::set<uint64_t> acquires;
    std::set<uint64_t> releases;
    for (const SmemEventRecord& record : trace.smem_events) {
        if (record.cycle > last_start + 4 * row_bytes) continue;
        switch (record.kind) {
            case SmemEventKind::ACQUIRE: acquires.insert(record.cycle); break;
            case SmemEventKind::RELEASE: releases.insert(record.cycle); break;
            case SmemEventKind::READ:
                if (record.tmemld_burst) {
                    burst_reads.insert(record.cycle);
                } else if (record.fill_read) {
                    fill_reads.emplace_back(record.cycle, record.base);
                }
                break;
            default: break;
        }
    }

    // The ownership window, so the committed grant tensor_stage would have
    // presented can be replayed: owned on (acquire, release].
    std::map<uint64_t, bool> owned_at;
    {
        bool owned = false;
        const uint64_t end = last_start + 4 * row_bytes + 8;
        for (uint64_t cycle = trace.anchor_logical; cycle <= end; cycle++) {
            owned_at[cycle] = owned;
            if (acquires.count(cycle) != 0) owned = true;
            if (releases.count(cycle) != 0) owned = false;
        }
    }
    const auto grant_at = [&](uint64_t cycle) {
        const auto it = owned_at.find(cycle);
        return it != owned_at.end() && it->second;
    };

    // ---- fill groups, matched to their TMMAs --------------------------------
    //
    // Fills never overlap and present exactly one aligned bank-row read per
    // cycle on consecutive cycles from the start, so a fill's reads are
    // identified by MATCHING each TMMA's own bank rows rather than by grouping
    // consecutive cycles: two fills can abut, and grouping would merge them.
    // The walk cross-checks every address against spec section 4.6.1's pinned
    // order.
    const unsigned slots = pair_slots();
    {
        size_t read_index = 0;
        unsigned alloc = 0;
        for (size_t i = 0; i < driven.size(); i++) {
            if (driven[i].type != TraceOpType::TMMA) continue;
            const uint32_t a_base = ops[i].a_base;
            const uint32_t b_base = ops[i].b_base;
            driven[i].w_slot = alloc;
            driven[i].a_slot = alloc;
            alloc = (alloc + 1u) % slots;

            const unsigned per_tile = (DIM * DIM) / row_bytes;
            const unsigned len = 2 * per_tile;
            if (read_index + len > fill_reads.size()) {
                std::cerr << "replay_tensor_seq: the capture's fill-read stream "
                             "ends inside TMMA " << i
                          << "'s fill -- the slice cannot be replayed\n";
                return 2;
            }
            const uint64_t fill_start = fill_reads[read_index].first;
            for (unsigned k = 0; k < len; k++) {
                const uint32_t base = (k < per_tile) ? b_base : a_base;
                const unsigned half = k % per_tile;
                const uint32_t want =
                    (base / row_bytes) * row_bytes + half * row_bytes;
                const auto& read = fill_reads[read_index + k];
                if (read.first != fill_start + k || read.second != want) {
                    std::cerr << "replay_tensor_seq: TMMA " << i
                              << "'s fill does not match spec 4.6.1's pinned "
                                 "read order at cycle " << read.first
                              << " (expected cycle " << (fill_start + k)
                              << " address " << hex(want) << ", got "
                              << hex(read.second) << ")\n";
                    return 2;
                }
            }
            read_index += len;
            // A TMMA is admitted on the cycle its fill is DECIDED, one cycle
            // before its first read; str_ready_next3 asserts from read index
            // max(len - RD_LEAD, 0), which is the clamped lookahead.
            if (fill_start == 0) {
                std::cerr << "replay_tensor_seq: TMMA " << i
                          << "'s fill reads from cycle 0, so its decide cycle "
                             "precedes the trace\n";
                return 2;
            }
            const uint64_t lead_index = len > RD_LEAD ? len - RD_LEAD : 0;
            driven[i].admit = fill_start - 1;
            driven[i].ready2 = fill_start + lead_index;
            if (driven[i].ready2 > driven[i].start - RD_LEAD) {
                std::cerr << "replay_tensor_seq: TMMA " << i
                          << " is recorded as starting at " << driven[i].start
                          << " but its operands are not resident until "
                          << (driven[i].ready2 + RD_LEAD)
                          << " -- the capture and the fill stream disagree\n";
                return 2;
            }
        }
    }

    // ---- move admit cycles, per tensor_stage's startability rule ------------
    //
    // A move needs no fill and no slot, but it cannot be admitted while a fill
    // is in progress or while a TMEMLD burst is still owed, and at most one op
    // is admitted per cycle.
    std::set<uint64_t> fill_busy;   // cycles on which a fill is in progress
    {
        for (size_t i = 0; i < driven.size(); i++) {
            if (driven[i].type != TraceOpType::TMMA) continue;
            // The fill reads on [admit+1, admit+len] and the engine accepts a
            // new decision on the cycle it presents its LAST read, so the
            // cycles it blocks an admit on are [admit+1, admit+len-1].
            const unsigned per_tile = (DIM * DIM) / row_bytes;
            const unsigned len = 2 * per_tile;
            for (unsigned k = 1; k < len; k++) {
                fill_busy.insert(driven[i].admit + k);
            }
        }
    }
    {
        uint64_t blocked_until = 0;  // a TMEMLD's burst still owed
        uint64_t prev_admit = 0;
        bool have_prev = false;
        for (size_t i = 0; i < driven.size(); i++) {
            if (driven[i].type == TraceOpType::TMMA) {
                if (have_prev && driven[i].admit <= prev_admit) {
                    driven[i].admit = prev_admit + 1;
                }
            } else {
                uint64_t cycle = driven[i].accept + 1;
                if (have_prev) cycle = std::max(cycle, prev_admit + 1);
                cycle = std::max(cycle, blocked_until);
                while (fill_busy.count(cycle) != 0) cycle++;
                driven[i].admit = cycle;
                if (driven[i].type == TraceOpType::TMEMLD) {
                    // Admitting a TMEMLD blocks every subsequent admit until
                    // its burst has been taken, which is its start cycle.
                    blocked_until = driven[i].start + 1;
                }
            }
            prev_admit = driven[i].admit;
            have_prev = true;
        }
    }

    // ---- the residual-lead census -------------------------------------------
    //
    // Computed analytically from the reconstructed head visibility and the
    // capture's own start cycles, so it is available even when the run below
    // stops at a divergence.
    std::array<uint64_t, RD_LEAD + 1> residual_census{};  // index = r
    std::vector<size_t> arrival_bound;          // TMEMZ ops with r < RD_LEAD
    // The corner's PRECONDITION, counted separately: an arrival-bound TMEMZ is
    // only visible downstream when the op behind it is a TMMA, and only
    // DIVERGES when that TMMA's own commit would otherwise have been earlier
    // than the clamp allows. Counting both says whether a clean run means "the
    // corner does not occur" or "the corner occurs and the unit matches anyway".
    uint64_t tmma_behind_arrival_bound = 0;
    uint64_t clamp_would_bind = 0;
    {
        uint64_t prev_take = 0;
        bool have_prev = false;
        for (size_t i = 0; i < driven.size(); i++) {
            Driven& op = driven[i];
            op.head_visible = op.admit;
            if (have_prev) op.head_visible = std::max(op.head_visible,
                                                      prev_take + 1);
            uint64_t take = op.start;
            if (op.type == TraceOpType::TMEMZ) {
                const uint64_t lead_commit =
                    op.start >= RD_LEAD ? op.start - RD_LEAD : 0;
                op.commit = std::max(lead_commit, op.head_visible);
                op.residual = static_cast<unsigned>(
                    op.start >= op.commit ? std::min<uint64_t>(
                                                op.start - op.commit, RD_LEAD)
                                          : 0);
                take = op.commit;
                residual_census[op.residual]++;
                if (op.residual < RD_LEAD) {
                    arrival_bound.push_back(i);
                    if (i + 1 < driven.size() &&
                        driven[i + 1].type == TraceOpType::TMMA) {
                        ++tmma_behind_arrival_bound;
                        const uint64_t ideal = driven[i + 1].start - RD_LEAD;
                        const uint64_t earliest =
                            std::max(op.commit + 1, driven[i + 1].ready2);
                        if (earliest > ideal) ++clamp_would_bind;
                    }
                }
            } else if (op.type == TraceOpType::TMEMLD) {
                op.commit = op.start;
                op.residual = 0;
            } else {
                op.commit = op.start - RD_LEAD;
                op.residual = static_cast<unsigned>(RD_LEAD);
            }
            prev_take = take;
            have_prev = true;
        }
    }

    // ---- expectations, as whole-run cycle maps ------------------------------
    std::map<uint64_t, std::pair<unsigned, unsigned>> expect_w;  // row, slot
    std::map<uint64_t, std::pair<unsigned, unsigned>> expect_a;
    std::map<uint64_t, size_t> expect_take;      // cycle -> op index
    std::map<uint64_t, size_t> expect_desc;      // cycle -> op index
    std::set<uint64_t> expect_done;
    for (size_t i = 0; i < driven.size(); i++) {
        const Driven& op = driven[i];
        if (op.type == TraceOpType::TMMA) {
            for (unsigned r = 0; r < DIM; r++) {
                expect_w[op.start + r - RD_LEAD] = {r, op.w_slot};
            }
            for (unsigned k = 0; k < DIM; k++) {
                expect_a[op.start + k - RD_LEAD + 1] = {k, op.a_slot};
            }
            expect_take[op.start] = i;
        } else {
            expect_take[op.commit] = i;
            expect_done.insert(op.completion);
        }
        expect_desc[op.commit + 1] = i;
    }

    // ---- the mutation gate --------------------------------------------------
    //
    // Applied to the DRIVE side only, after the expectations are fixed, so a
    // correct DUT must report a divergence.
    if (options.mutation == Mutation::OPERAND_BIT) {
        // One bit of the first op's descriptor payload: the descriptor stream
        // is the only place it shows, which is exactly the stream this replay
        // compares.
        driven[0].packed ^= (1ull << 43);  // the warp field
    } else if (options.mutation == Mutation::BEAT_SHIFT) {
        // The first TMMA's operands land one cycle late, so its whole beat run
        // and every descriptor behind it move against the capture.
        bool shifted = false;
        for (Driven& op : driven) {
            if (op.type != TraceOpType::TMMA) continue;
            op.ready2 += 1;
            shifted = true;
            break;
        }
        if (!shifted) {
            std::cerr << "replay_tensor_seq: --mutate=beat-shift found no TMMA "
                         "whose residency it could delay\n";
            return 2;
        }
    }

    // ---- run ----------------------------------------------------------------
    ReplayTimeBase real_timebase(trace.anchor_real, trace.anchor_logical,
                                 trace.stalls);
    const uint64_t last_logical = last_start + 2 * DIM + 8;
    const uint64_t real_end = real_timebase.real_end_for(last_logical);

    const auto census_line = [&]() {
        std::cout << "CENSUS tensor_seq trace=" << options.trace_path;
        for (size_t r = residual_census.size(); r-- > 0;) {
            std::cout << " tmemz_residual_lead_" << r << "=" << residual_census[r];
        }
        std::cout << " arrival_bound_tmemz=" << arrival_bound.size()
                  << " tmma_behind_arrival_bound=" << tmma_behind_arrival_bound
                  << " clamp_would_delay_that_tmma=" << clamp_would_bind << "\n";
    };

    const auto residual_note = [&](uint64_t logical) {
        // Names the known residual when a divergence lands at or just after an
        // arrival-bound TMEMZ, so the report says WHICH deviation this is
        // rather than leaving it to be rediscovered.
        for (size_t index : arrival_bound) {
            const Driven& op = driven[index];
            if (logical + 4 * RD_LEAD < op.commit) continue;
            if (logical > op.completion + 4 * RD_LEAD + DIM) continue;
            std::cout << "KNOWN-RESIDUAL tensor_seq: op " << index
                      << " is an arrival-bound TMEMZ (warp " << op.warp
                      << " row " << op.row << ", head-visible at "
                      << op.head_visible << ", strict-order start " << op.start
                      << ", residual lead " << op.residual << " of " << RD_LEAD
                      << "). The module header records that such a TMEMZ passes "
                     << (RD_LEAD - op.residual)
                      << " cycle(s) of its clamp on to an already-resident TMMA "
                         "behind it, which the timing model does not model. This "
                         "divergence is NOT masked.\n";
            return;
        }
    };

    Dut dut;
    dut.core.rst_n = 0;
    dut.core.stall = 0;
    dut.core.smem_owned_q = 0;
    dut.drive_view(false, 0, 0, 0, false);
    dut.drive_return(EchoSlot{}, options.seed);
    for (int i = 0; i < 2; i++) {
        dut.core.clk = 0;
        dut.core.eval();
        dut.core.clk = 1;
        dut.core.eval();
    }
    dut.core.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    size_t head = 0;
    uint64_t index_cycles = 0;
    uint64_t takes = 0;
    uint64_t descriptors = 0;
    uint64_t dones = 0;
    std::vector<EchoSlot> echo(RD_LEAD);

    // The registered group as it stood after the PREVIOUS edge, which is what
    // it carries during this cycle and what a frozen cycle must leave alone.
    bool held_desc_valid = false;
    bool held_desc_done = false;

    for (; real < real_end; real++) {
        const bool freeze = real_timebase.frozen(real);

        const bool have_head = head < driven.size() &&
                               logical >= driven[head].head_visible;
        if (have_head) {
            const Driven& op = driven[head];
            const bool ready2 = op.type != TraceOpType::TMMA ||
                                logical >= op.ready2;
            dut.drive_view(true, op.packed, op.w_slot, op.a_slot, ready2);
        } else {
            dut.drive_view(false, 0, 0, 0, false);
        }
        dut.core.smem_owned_q = grant_at(logical) ? 1 : 0;
        dut.drive_return(echo.front(), options.seed);
        dut.core.stall = freeze ? 1 : 0;

        dut.core.clk = 0;
        dut.core.eval();

        // The registered group, sampled before the edge: this is what it
        // carries DURING this cycle.
        const bool desc_valid = dut.core.desc_valid_q != 0;
        const bool desc_done = dut.core.desc_done_q != 0;
        const bool w_en = dut.core.w_rd_en != 0;
        const bool a_en = dut.core.a_rd_en != 0;
        const unsigned w_row = static_cast<unsigned>(dut.core.w_rd_row);
        const unsigned w_slot = static_cast<unsigned>(dut.core.w_rd_slot);
        const unsigned a_row = static_cast<unsigned>(dut.core.a_rd_row);
        const unsigned a_slot = static_cast<unsigned>(dut.core.a_rd_slot);
        const bool take = dut.core.str_take != 0;

        // The registered group may not move before the edge: every backward
        // input and the whole index port are COMBINATIONAL by the port
        // contract.
        if (desc_valid != held_desc_valid || desc_done != held_desc_done) {
            census_line();
            return report_divergence(
                {real, logical, "a registered output moved before the edge",
                 "held", "changed"});
        }

        if (freeze) {
            // A frozen cycle emits no pulse and moves no flop: the whole
            // schedule is logical time (module header, FREEZE).
            if (w_en || a_en || take) {
                census_line();
                return report_divergence(
                    {real, logical, "a frozen cycle emitted a pulse",
                     "0", "1"});
            }
            dut.core.clk = 1;
            dut.core.eval();
            if ((dut.core.desc_valid_q != 0) != held_desc_valid ||
                (dut.core.desc_done_q != 0) != held_desc_done) {
                census_line();
                return report_divergence(
                    {real, logical,
                     "a frozen cycle moved a registered output", "held",
                     "changed"});
            }
            continue;
        }

        // ---- the beat runs, against the capture's start cycles -------------
        {
            const auto want = expect_w.find(logical);
            const bool want_w = want != expect_w.end();
            if (w_en != want_w) {
                census_line();
                residual_note(logical);
                return report_divergence({real, logical, "w_rd_en",
                                          want_w ? "1" : "0", w_en ? "1" : "0"});
            }
            if (want_w) {
                if (w_row != want->second.first ||
                    w_slot != want->second.second) {
                    census_line();
                    return report_divergence(
                        {real, logical, "weight index (row/slot)",
                         std::to_string(want->second.first) + "/" +
                             std::to_string(want->second.second),
                         std::to_string(w_row) + "/" + std::to_string(w_slot)});
                }
                index_cycles++;
            }
        }
        {
            const auto want = expect_a.find(logical);
            const bool want_a = want != expect_a.end();
            if (a_en != want_a) {
                census_line();
                residual_note(logical);
                return report_divergence({real, logical, "a_rd_en",
                                          want_a ? "1" : "0", a_en ? "1" : "0"});
            }
            if (want_a && (a_row != want->second.first ||
                           a_slot != want->second.second)) {
                census_line();
                return report_divergence(
                    {real, logical, "activation index (row/slot)",
                     std::to_string(want->second.first) + "/" +
                         std::to_string(want->second.second),
                     std::to_string(a_row) + "/" + std::to_string(a_slot)});
            }
        }

        // ---- the takes -----------------------------------------------------
        {
            const auto want = expect_take.find(logical);
            const bool want_take = want != expect_take.end();
            if (take != want_take) {
                census_line();
                residual_note(logical);
                return report_divergence({real, logical, "str_take",
                                          want_take ? "1" : "0",
                                          take ? "1" : "0"});
            }
            if (want_take) {
                if (!have_head || head != want->second) {
                    census_line();
                    return report_divergence(
                        {real, logical, "str_take (wrong op at the head)",
                         std::to_string(want->second), std::to_string(head)});
                }
                // The grant obligation: a TMEMLD's burst rides this cycle.
                if (driven[head].type == TraceOpType::TMEMLD &&
                    dut.core.smem_owned_q == 0) {
                    census_line();
                    return report_divergence(
                        {real, logical,
                         "str_take of a TMEMLD without the committed grant",
                         "smem_owned_q=1", "smem_owned_q=0"});
                }
                takes++;
            }
        }

        // ---- the descriptor / done stream ----------------------------------
        {
            const auto want = expect_desc.find(logical);
            const bool want_desc = want != expect_desc.end();
            if (desc_valid != want_desc) {
                census_line();
                residual_note(logical);
                return report_divergence({real, logical, "desc_valid_q",
                                          want_desc ? "1" : "0",
                                          desc_valid ? "1" : "0"});
            }
            if (want_desc) {
                const Driven& op = driven[want->second];
                const unsigned got_op =
                    static_cast<unsigned>(dut.core.desc_op_q);
                const unsigned got_warp =
                    static_cast<unsigned>(dut.core.desc_warp_q);
                const unsigned got_row =
                    static_cast<unsigned>(dut.core.desc_row_q);
                const bool got_hi = dut.core.desc_hi_q != 0;
                if (got_op != op_code(op.type) || got_warp != op.warp ||
                    got_row != op.row || got_hi != op.hi) {
                    census_line();
                    return report_divergence(
                        {real, logical, "descriptor payload",
                         std::to_string(op_code(op.type)) + "/" +
                             std::to_string(op.warp) + "/" +
                             std::to_string(op.row) + "/" +
                             std::to_string(op.hi ? 1 : 0),
                         std::to_string(got_op) + "/" +
                             std::to_string(got_warp) + "/" +
                             std::to_string(got_row) + "/" +
                             std::to_string(got_hi ? 1 : 0)});
                }
                descriptors++;
            }
        }
        {
            const bool want_done = expect_done.count(logical) != 0;
            if (desc_done != want_done) {
                census_line();
                residual_note(logical);
                return report_divergence({real, logical, "desc_done_q",
                                          want_done ? "1" : "0",
                                          desc_done ? "1" : "0"});
            }
            if (want_done) dones++;
        }

        // The array-facing streams are the read-out returns wired through.
        if ((dut.core.w_row_valid_q != 0) != echo.front().w_valid ||
            (dut.core.a_row_valid_q != 0) != echo.front().a_valid) {
            census_line();
            return report_divergence(
                {real, logical, "array-facing stream valid (pass-through)",
                 echo.front().w_valid ? "1" : "0",
                 dut.core.w_row_valid_q ? "1" : "0"});
        }

        dut.core.clk = 1;
        dut.core.eval();
        held_desc_valid = dut.core.desc_valid_q != 0;
        held_desc_done = dut.core.desc_done_q != 0;

        EchoSlot slot;
        slot.w_valid = w_en;
        slot.w_slot = w_slot;
        slot.w_row = w_row;
        slot.a_valid = a_en;
        slot.a_slot = a_slot;
        slot.a_row = a_row;
        echo.erase(echo.begin());
        echo.push_back(slot);

        if (take) head++;
        logical++;
    }

    census_line();

    // A run that ended early would otherwise report a clean pass over a prefix.
    if (takes != expect_take.size() || descriptors != expect_desc.size() ||
        dones != expect_done.size()) {
        return report_divergence(
            {real, logical, "schedule event counts (takes/descriptors/dones)",
             std::to_string(expect_take.size()) + "/" +
                 std::to_string(expect_desc.size()) + "/" +
                 std::to_string(expect_done.size()),
             std::to_string(takes) + "/" + std::to_string(descriptors) + "/" +
                 std::to_string(dones)});
    }

    std::cout << "REPLAY tensor_seq PASS trace=" << options.trace_path
              << " ops=" << driven.size() << " takes=" << takes
              << " index_cycles=" << index_cycles
              << " descriptors=" << descriptors << " dones=" << dones
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
