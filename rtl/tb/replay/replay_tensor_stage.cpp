// replay_tensor_stage — L2 workload trace replay for rtl/core/tensor_stage.sv.
//
// DUT boundary driven:   the ARRIVAL HEAD (seq_valid_q / seq_cmd_q) from the
//                        capture's OP_ACCEPT stream with a greedy handoff
//                        emulating tensor_cmd_fe, `str_take` at the capture's
//                        own op START cycles, the read-out index port on the
//                        stream schedule those starts imply, the scratchpad
//                        return from the seeded operand generator, and
//                        `smem_port_busy_q` reconstructed from the capture's
//                        own ownership stream.
// DUT boundary observed: the whole SMEM side — smem_req, smem_acquire,
//                        smem_owned_q, smem_rd_en and smem_rd_addr — compared
//                        against the capture's SMEM_EVENT stream cycle for
//                        cycle and address for address, plus the read-out
//                        ports against the operand oracle.
//
// WHY THIS IS THE STRONGEST CHECK IN THE ROUND. The SMEM_EVENT stream was
// recorded from the timing model's OWN fill engine — `compute_fill_read()` and
// `compute_needs_smem_request()` — over real workloads. Equality here is
// therefore the sim-mirror claim proved at the wire level over the whole
// captured corpus: the same request level on the same cycles, the same grant
// edges, and the same aligned bank-row address on every fill cycle. Nothing
// about the order or the length of a fill is inferred; it is compared.
//
// WHAT THE CAPTURE DOES NOT RECORD, AND HOW IT IS RECONSTRUCTED.
//   * `smem_port_busy_q` is a SharedMemoryUnit input the trace has no field
//     for. It is inverted out of the capture's own handshake: on a cycle the
//     streamer requested the port, did not hold it, and did not acquire it, the
//     port was busy. That makes the ACQUIRE comparison a consistency check
//     rather than an independent one — and it is called out as such — while
//     GRANT_REQUEST, RELEASE and every READ address stay fully independent
//     expectations.
//   * `str_take` is the future stream sequencer's, which does not exist yet.
//     The capture's start cycles are used directly (a TMMA's weight-stream
//     start, a TMEMLD/TMEMZ's execute cycle), which is the schedule the timing
//     model itself ran — so a unit that cannot present a ready operand at one
//     of them is reported, rather than being handed a slower schedule it could
//     meet.
//   * Operand BYTES: the timing model moves none. They come from the same
//     address-keyed generator the other replays use, so the bytes driven in and
//     the tile the oracle expects agree by construction.
#include "Vtensor_stage.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"
#include "stall_pin.h"

#include "gpu_sim/config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <cstdio>

// tensor_stage takes the §4.7 freeze as one replica per tile store plus one for
// its control state; every replica carries the same level, and all of them must
// be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_stage> {
    static constexpr int kBits = rtl_replay::kTensorStageStallReplicas;
};

namespace {

using namespace rtl_replay;

// Mirrors tensor_pkg's record field widths.
constexpr uint32_t WARP_MAX = 8;
constexpr uint32_t ROW_LIMIT = 1u << 12;
constexpr uint32_t ADDR_LIMIT = 1u << 15;
constexpr unsigned DIM = gpu_sim::TENSOR_ARRAY_DIM;
// tensor_pkg::TENSOR_RD_LEAD -- the read-out depth: an index driven at cycle X
// puts its 128-bit logical tile row on the port during X + RD_LEAD.
constexpr uint64_t RD_LEAD = 3;
// A move's row write is PRESENTED two cycles after its single execute cycle S
// (spec 4.6.1's move timing): S+1 drives tensor_mem's depth-1 overwrite port
// and S+2 presents the write, which is the cycle the capture's COMPLETION
// record names.
constexpr uint64_t MOVE_COMPLETION = 2;

// The geometry the DUT is BUILT at (rtl/tb/replay/CMakeLists.txt builds it at
// the shipped defaults), taken from the sim's config defaults so the two
// cannot drift silently.
struct SimConfigDefaults {
    static unsigned pair_slots() {
        return gpu_sim::SimConfig{}.tensor_stage_pair_slots;
    }
};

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

// The registered outputs this replay holds across a frozen cycle.
struct RegSample {
    bool owned = false;
    bool w_valid = false;
    bool a_valid = false;
    bool burst_valid = false;
    std::array<uint8_t, DIM> w_data{};
    std::array<uint8_t, DIM> a_data{};

    bool matches(const RegSample& o) const {
        return owned == o.owned && w_valid == o.w_valid &&
               a_valid == o.a_valid && burst_valid == o.burst_valid &&
               (!w_valid || w_data == o.w_data) &&
               (!a_valid || a_data == o.a_data);
    }
};

// The COMBINATIONAL group, sampled at the low clock phase — the phase it is
// presented during. Reading any of it after the rising edge would read it
// against the state that edge produced, i.e. one cycle early.
struct CombSample {
    bool req = false;
    bool acquire = false;
    bool rd_en = false;
    uint32_t rd_addr = 0;
    bool seq_take = false;
    bool str_valid = false;
    bool str_ready = false;
    unsigned w_slot = 0;
    unsigned a_slot = 0;
};

struct Dut {
    Vtensor_stage core;

    void drive_command(bool valid, uint64_t cmd) {
        core.seq_valid_q = valid ? 1 : 0;
        core.seq_cmd_q = cmd;
    }
    void drive_index(bool w_en, unsigned w_slot, unsigned w_row, bool a_en,
                     unsigned a_slot, unsigned a_row) {
        core.w_rd_en = w_en ? 1 : 0;
        core.w_rd_slot = static_cast<uint8_t>(w_slot);
        core.w_rd_row = static_cast<uint8_t>(w_row);
        core.a_rd_en = a_en ? 1 : 0;
        core.a_rd_slot = static_cast<uint8_t>(a_slot);
        core.a_rd_row = static_cast<uint8_t>(a_row);
    }
    void drive_row(const std::array<uint8_t, 128>& bytes, unsigned banks) {
        for (unsigned w = 0; w < banks; w++) {
            uint32_t word = 0;
            for (unsigned b = 0; b < 4; b++) {
                word |= static_cast<uint32_t>(bytes[w * 4 + b]) << (8 * b);
            }
            core.smem_rd_data_q[w] = word;
        }
    }

    CombSample sample_comb() const {
        CombSample c;
        c.req = core.smem_req != 0;
        c.acquire = core.smem_acquire != 0;
        c.rd_en = core.smem_rd_en != 0;
        c.rd_addr = static_cast<uint32_t>(core.smem_rd_addr);
        c.seq_take = core.seq_take != 0;
        c.str_valid = core.str_valid != 0;
        c.str_ready = core.str_ready != 0;
        c.w_slot = static_cast<unsigned>(core.str_w_slot);
        c.a_slot = static_cast<unsigned>(core.str_a_slot);
        return c;
    }

    RegSample sample() const {
        RegSample s;
        s.owned = core.smem_owned_q != 0;
        s.w_valid = core.w_rd_valid_q != 0;
        s.a_valid = core.a_rd_valid_q != 0;
        s.burst_valid = core.burst_data_valid_q != 0;
        for (unsigned i = 0; i < DIM; i++) {
            s.w_data[i] =
                static_cast<uint8_t>((core.w_rd_data_q[i / 4] >> (8 * (i % 4))) &
                                     0xFFu);
            s.a_data[i] =
                static_cast<uint8_t>((core.a_rd_data_q[i / 4] >> (8 * (i % 4))) &
                                     0xFFu);
        }
        return s;
    }
};

std::string hex(uint64_t value) {
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(value));
    return buf;
}

// One driven read-out index.
struct IndexDrive {
    bool w_en = false;
    unsigned w_row = 0;
    size_t w_op = 0;
    bool a_en = false;
    unsigned a_row = 0;
    size_t a_op = 0;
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
            "replay_tensor_stage: drives a captured TENSOR workload trace's "
            "OP_ACCEPT stream into rtl/core/tensor_stage.sv at the capture's own "
            "op start cycles, and compares the unit's whole scratchpad-facing "
            "boundary against the capture's SMEM_EVENT stream, cycle for cycle "
            "and address for address.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_stage: " << error.what() << "\n";
        return 2;
    }

    if (ops.empty()) {
        std::cerr << "replay_tensor_stage: this trace slice resolves no "
                     "completed op, so there is nothing to drive into the "
                     "unit\n";
        return 2;
    }
    if (ops.size() > trace.op_accepts.size()) {
        std::cerr << "replay_tensor_stage: more resolved ops than OP_ACCEPT "
                     "records\n";
        return 2;
    }

    const unsigned banks = trace.config.shared_mem_banks;
    const uint32_t row_bytes = trace.config.row_bytes();
    if (banks == 0 || banks > 32 || row_bytes == 0) {
        std::cerr << "replay_tensor_stage: the capture's bank geometry does not "
                     "fit the built DUT\n";
        return 2;
    }
    // The fill length the capture's geometry implies, spelled the way the sim
    // does (compute_stage_fetch_cycles): a 256 B tile is
    // ceil(tile_bytes / row_bytes) aligned bank-row reads under spec §4.6.1's
    // operand rule, and every fill fetches BOTH tiles. It is the natural unit
    // for the trailing window below -- an op's own SMEM traffic cannot outlast
    // one fill plus a burst -- so the slack tracks the geometry instead of
    // being a constant that happened to be generous at one bank count.
    const uint32_t tile_bytes =
        trace.config.array_dim * trace.config.array_dim;
    const uint32_t fill_reads =
        2u * ((tile_bytes + row_bytes - 1u) / row_bytes);
    // A TMEMLD's burst is one whole TMEM row, TMEM_BANKS INT32 words, at
    // `banks` words per aligned bank-row read (the sim's tmemld_burst_cycles).
    const uint32_t burst_beats =
        (static_cast<uint32_t>(gpu_sim::TMEM_BANKS) + banks - 1u) / banks;
    // Everything an already-driven op can still put on the scratchpad port
    // after the last op STARTS: at most one fill's worth of reads, plus a
    // TMEMLD burst and the release behind it, with a few cycles of slack.
    const uint64_t trailing_window = fill_reads + burst_beats + 8u;

    // ---- stimulus ----------------------------------------------------------
    //
    // An op reaches the ARRIVAL HEAD one cycle after its OP_ACCEPT: the timing
    // model's FIFO push commits at the end of the accept cycle, and
    // tensor_cmd_fe presents its show-ahead view off the committed queue. It is
    // then HELD until the unit admits it, which is what seq_take means.
    struct Driven {
        uint64_t available = 0;   // logical cycle it reaches the arrival head
        uint64_t start = 0;       // logical cycle the sim started it
        uint64_t packed = 0;
        TraceOpType type = TraceOpType::TMMA;
        uint32_t a_base = 0;
        uint32_t b_base = 0;
    };
    std::vector<Driven> driven;
    driven.reserve(ops.size());

    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const OpAcceptRecord& accept = trace.op_accepts[i];
        if (accept.type != op.type || accept.warp != op.warp ||
            accept.effective_row != op.effective_row) {
            std::cerr << "replay_tensor_stage: OP_ACCEPT " << i
                      << " does not describe the op its COMPLETION resolved\n";
            return 2;
        }
        if (op.warp >= WARP_MAX || op.effective_row >= ROW_LIMIT ||
            op.a_base >= ADDR_LIMIT || op.b_base >= ADDR_LIMIT) {
            std::cerr << "replay_tensor_stage: OP_ACCEPT " << i
                      << " carries a field wider than the RTL record\n";
            return 2;
        }
        if (accept.cycle < trace.anchor_logical) {
            std::cerr << "replay_tensor_stage: an accept precedes the trace "
                         "anchor -- the capture begins mid-op\n";
            return 2;
        }
        Driven entry;
        entry.available = accept.cycle + 1;
        // A TMMA's start is its weight-stream start; an overwrite op's is its
        // single execute cycle, MOVE_COMPLETION before the row write the uniform
        // completion rule puts its completion on (S+1 drives tensor_mem's
        // overwrite port, S+2 presents the write).
        entry.start = op.type == TraceOpType::TMMA
                          ? op.weight_start
                          : op.completion_cycle - MOVE_COMPLETION;
        entry.packed = pack_cmd(op_code(op.type), op.warp, op.effective_row,
                                op.tmma_hi, op.a_base, op.b_base);
        entry.type = op.type;
        entry.a_base = op.a_base;
        entry.b_base = op.b_base;
        if (entry.start < entry.available) {
            std::cerr << "replay_tensor_stage: op " << i << " starts before it "
                         "reaches the arrival head\n";
            return 2;
        }
        driven.push_back(entry);
    }

    // ---- the capture's SMEM stream, as expectations ------------------------
    std::set<uint64_t> expect_request;
    std::set<uint64_t> expect_acquire;
    std::set<uint64_t> expect_release;
    std::map<uint64_t, uint32_t> expect_read;   // logical cycle -> address
    std::set<uint64_t> expect_burst_read;
    const uint64_t last_op_start = driven.back().start;
    uint64_t smem_records = 0;
    for (const SmemEventRecord& record : trace.smem_events) {
        // Records past the slice this run replays describe ops it never drove.
        if (record.cycle > last_op_start + trailing_window) continue;
        switch (record.kind) {
            case SmemEventKind::GRANT_REQUEST:
                expect_request.insert(record.cycle);
                break;
            case SmemEventKind::ACQUIRE:
                expect_acquire.insert(record.cycle);
                break;
            case SmemEventKind::RELEASE:
                expect_release.insert(record.cycle);
                break;
            case SmemEventKind::READ:
                if (!expect_read.emplace(record.cycle, record.base).second) {
                    std::cerr << "replay_tensor_stage: two READ records share "
                                 "cycle " << record.cycle << "\n";
                    return 2;
                }
                if (record.tmemld_burst) expect_burst_read.insert(record.cycle);
                ++smem_records;
                break;
        }
    }
    if (expect_read.empty()) {
        std::cerr << "replay_tensor_stage: the capture records no scratchpad "
                     "read, so there is nothing to compare\n";
        return 2;
    }

    // The ownership the capture describes, so the unreadable smem_port_busy_q
    // can be inverted out of it: owned on (acquire, release].
    std::map<uint64_t, bool> owned_at;
    {
        bool owned = false;
        uint64_t cycle = trace.anchor_logical;
        const uint64_t end = last_op_start + trailing_window + 8;
        for (; cycle <= end; cycle++) {
            owned_at[cycle] = owned;
            if (expect_acquire.count(cycle) != 0) owned = true;
            if (expect_release.count(cycle) != 0) owned = false;
        }
    }
    const auto port_busy = [&](uint64_t cycle) {
        // The streamer wanted the port, did not hold it, and did not get it:
        // the only reading of the capture under which its ACQUIRE stream is the
        // one the row-21(a) grant rule produces.
        const auto owned = owned_at.find(cycle);
        const bool held = owned != owned_at.end() && owned->second;
        return expect_request.count(cycle) != 0 && !held &&
               expect_acquire.count(cycle) == 0;
    };

    // ---- slot allocation, derived rather than sampled -----------------------
    //
    // The unit allocates ONE pair slot round-robin on every fill; both stores
    // of that slot are written by the same fill. Deriving it here rather than
    // sampling str_w_slot makes it an EXPECTATION: the tile-row oracle below
    // reads the slot this says, so a unit that allocated differently returns
    // another op's tile, and the take-cycle cross-check catches it directly.
    const unsigned slots = SimConfigDefaults::pair_slots();
    std::vector<unsigned> w_slot_of(driven.size(), 0);
    std::vector<unsigned> a_slot_of(driven.size(), 0);
    {
        unsigned alloc = 0;
        for (size_t i = 0; i < driven.size(); i++) {
            if (driven[i].type != TraceOpType::TMMA) continue;
            w_slot_of[i] = alloc;
            a_slot_of[i] = alloc;
            alloc = (alloc + 1u) % slots;
        }
    }

    // ---- the read-out index schedule ---------------------------------------
    //
    // The RD_LEAD-deep read-out obliges the sequencer to lead: weight beat r of
    // a tile starting at S is indexed at S+r-RD_LEAD and activation beat i at
    // S+i-RD_LEAD+1.
    std::map<uint64_t, IndexDrive> index_at;
    for (size_t i = 0; i < driven.size(); i++) {
        if (driven[i].type != TraceOpType::TMMA) continue;
        const uint64_t S = driven[i].start;
        // Its lead precedes the anchor.
        if (S < trace.anchor_logical + RD_LEAD) continue;
        for (unsigned r = 0; r < DIM; r++) {
            IndexDrive& slot = index_at[S + r - RD_LEAD];
            if (slot.w_en) {
                std::cerr << "replay_tensor_stage: two weight runs want the "
                             "same index cycle -- the capture's starts are "
                             "closer together than a tile stream\n";
                return 2;
            }
            slot.w_en = true;
            slot.w_row = r;
            slot.w_op = i;
        }
        for (unsigned k = 0; k < DIM; k++) {
            IndexDrive& slot = index_at[S + k - RD_LEAD + 1];
            if (slot.a_en) {
                std::cerr << "replay_tensor_stage: two activation runs want the "
                             "same index cycle\n";
                return 2;
            }
            slot.a_en = true;
            slot.a_row = k;
            slot.a_op = i;
        }
    }

    // ---- the mutation gate -------------------------------------------------
    //
    // Applied to the DRIVE side only, after the expectations are fixed, so a
    // correct DUT must report a divergence.
    if (options.mutation == Mutation::OPERAND_BIT) {
        // One bank-row bit of the first TMMA's weight base: the fill's address
        // stream is the only place it shows, which is exactly the stream this
        // replay exists to compare.
        for (Driven& entry : driven) {
            if (entry.type != TraceOpType::TMMA) continue;
            entry.b_base ^= row_bytes;
            entry.packed ^= static_cast<uint64_t>(row_bytes);
            break;
        }
    } else if (options.mutation == Mutation::BEAT_SHIFT) {
        // The first TMMA reaches the arrival head one cycle LATE, identities
        // untouched. Its fill is arrival-limited by construction — the streamer
        // was idle before it, so nothing else was holding the read port — and
        // the whole fill, its grant request and its address stream therefore
        // move by a cycle against the capture.
        bool shifted = false;
        for (Driven& entry : driven) {
            if (entry.type != TraceOpType::TMMA) continue;
            entry.available += 1;
            shifted = true;
            break;
        }
        if (!shifted) {
            std::cerr << "replay_tensor_stage: --mutate=beat-shift found no "
                         "TMMA whose fill it could delay\n";
            return 2;
        }
    }

    // ---- run ---------------------------------------------------------------
    ReplayTimeBase timebase(trace.anchor_logical, trace.anchor_logical,
                            trace.stalls);
    // The capture's own anchor pairs real and logical time; the stall list is
    // in REAL cycles, so the map is built from the anchor the file states.
    ReplayTimeBase real_timebase(trace.anchor_real, trace.anchor_logical,
                                 trace.stalls);
    (void)timebase;
    const uint64_t last_logical = last_op_start + 2 * DIM + 8;
    const uint64_t real_end = real_timebase.real_end_for(last_logical);

    Dut dut;
    dut.core.rst_n = 0;
    rtl_replay::drive_stall(dut.core, false);
    dut.core.inflight_full_q = 0;
    dut.core.smem_port_busy_q = 0;
    dut.core.str_take = 0;
    dut.drive_command(false, 0);
    dut.drive_index(false, 0, 0, false, 0, 0);
    std::array<uint8_t, 128> zero_row{};
    dut.drive_row(zero_row, banks);
    for (int i = 0; i < 2; i++) {
        dut.core.clk = 0;
        dut.core.eval();
        dut.core.clk = 1;
        dut.core.eval();
    }
    dut.core.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    size_t head = 0;             // oldest op not yet admitted
    size_t next_start = 0;       // oldest op not yet taken
    uint64_t reads_seen = 0;
    uint64_t bursts_seen = 0;
    uint64_t acquires_seen = 0;
    uint64_t rows_checked = 0;
    std::array<uint8_t, 128> pending_row{};

    RegSample last = dut.sample();

    for (; real < real_end; real++) {
        const bool freeze = real_timebase.frozen(real);

        const bool have_head = head < driven.size() &&
                               logical >= driven[head].available;
        dut.drive_command(have_head, have_head ? driven[head].packed : 0);
        dut.core.smem_port_busy_q = port_busy(logical) ? 1 : 0;

        const bool take_now = next_start < driven.size() &&
                              logical == driven[next_start].start;
        dut.core.str_take = take_now ? 1 : 0;

        const auto index = index_at.find(logical);
        IndexDrive drive_index;
        if (index != index_at.end()) drive_index = index->second;
        dut.drive_index(drive_index.w_en, w_slot_of[drive_index.w_op],
                        drive_index.w_row, drive_index.a_en,
                        a_slot_of[drive_index.a_op], drive_index.a_row);
        dut.drive_row(pending_row, banks);
        rtl_replay::drive_stall(dut.core, freeze);

        dut.core.clk = 0;
        dut.core.eval();
        const CombSample comb = dut.sample_comb();

        // Every REGISTERED output must hold: applying inputs may not move one
        // before the edge.
        if (!dut.sample().matches(last)) {
            return report_divergence(
                {real, logical, "registered output (moved before the edge)",
                 "held", "changed"});
        }

        if (!freeze) {
            // ---- the SMEM stream, compared record for record --------------
            const bool want_req = expect_request.count(logical) != 0;
            if (comb.req != want_req) {
                return report_divergence({real, logical, "smem_req",
                                          want_req ? "1" : "0",
                                          comb.req ? "1" : "0"});
            }
            const bool want_acq = expect_acquire.count(logical) != 0;
            if (comb.acquire != want_acq) {
                return report_divergence({real, logical, "smem_acquire",
                                          want_acq ? "1" : "0",
                                          comb.acquire ? "1" : "0"});
            }
            if (want_acq) acquires_seen++;
            const auto owned = owned_at.find(logical);
            if (owned != owned_at.end() &&
                (dut.core.smem_owned_q != 0) != owned->second) {
                return report_divergence({real, logical, "smem_owned_q",
                                          owned->second ? "1" : "0",
                                          dut.core.smem_owned_q ? "1" : "0"});
            }
            const auto read = expect_read.find(logical);
            const bool want_read = read != expect_read.end();
            if (comb.rd_en != want_read) {
                return report_divergence({real, logical, "smem_rd_en",
                                          want_read ? "1" : "0",
                                          comb.rd_en ? "1" : "0"});
            }
            if (want_read) {
                const uint32_t got = comb.rd_addr;
                if (got != read->second) {
                    return report_divergence({real, logical, "smem_rd_addr",
                                              hex(read->second), hex(got)});
                }
                reads_seen++;
                if (expect_burst_read.count(logical) != 0) bursts_seen++;
            }

            // A captured start cycle at which the unit has no ready operand
            // means the RTL could not have run the schedule the timing model
            // did -- the one finding this replay exists to make.
            if (take_now) {
                if (!comb.str_valid) {
                    return report_divergence(
                        {real, logical,
                         "str_valid (at a captured op start cycle)", "1", "0"});
                }
                if (!comb.str_ready) {
                    return report_divergence(
                        {real, logical,
                         "str_ready (at a captured op start cycle)", "1", "0"});
                }
            }
            // The slot allocation, cross-checked where the admitted view is
            // guaranteed to be the op about to start.
            if (take_now && driven[next_start].type == TraceOpType::TMMA) {
                if (comb.w_slot != w_slot_of[next_start]) {
                    return report_divergence(
                        {real, logical, "str_w_slot (pair-slot round robin)",
                         std::to_string(w_slot_of[next_start]),
                         std::to_string(comb.w_slot)});
                }
                if (comb.a_slot != a_slot_of[next_start]) {
                    return report_divergence(
                        {real, logical,
                         "str_a_slot (activation-store round robin)",
                         std::to_string(a_slot_of[next_start]),
                         std::to_string(comb.a_slot)});
                }
            }
        }


        dut.core.clk = 1;
        dut.core.eval();
        const RegSample now = dut.sample();

        if (freeze) {
            if (!now.matches(last)) {
                return report_divergence(
                    {real, logical,
                     "registered outputs (frozen cycle must hold)", "held",
                     "changed"});
            }
            continue;
        }

        // ---- the read-out, against the operand oracle ---------------------
        // A row indexed at X is on the port during X + RD_LEAD, i.e. held here
        // once cycle X + RD_LEAD - 1 has been driven.
        const auto indexed = index_at.find(logical - (RD_LEAD - 1));
        if (indexed != index_at.end()) {
            if (indexed->second.w_en) {
                if (!now.w_valid) {
                    return report_divergence({real, logical, "w_rd_valid_q",
                                              "1", "0"});
                }
                const Tile8 tile =
                    generated_tile(options.seed, driven[indexed->second.w_op].b_base);
                for (unsigned c = 0; c < DIM; c++) {
                    const uint8_t want =
                        static_cast<uint8_t>(tile[indexed->second.w_row][c]);
                    if (now.w_data[c] != want) {
                        return report_divergence(
                            {real, logical,
                             "w_rd_data_q[" + std::to_string(c) + "] (weight row " +
                                 std::to_string(indexed->second.w_row) + ")",
                             hex(want), hex(now.w_data[c])});
                    }
                }
                rows_checked++;
            }
            if (indexed->second.a_en) {
                if (!now.a_valid) {
                    return report_divergence({real, logical, "a_rd_valid_q",
                                              "1", "0"});
                }
                const Tile8 tile =
                    generated_tile(options.seed, driven[indexed->second.a_op].a_base);
                for (unsigned c = 0; c < DIM; c++) {
                    const uint8_t want =
                        static_cast<uint8_t>(tile[indexed->second.a_row][c]);
                    if (now.a_data[c] != want) {
                        return report_divergence(
                            {real, logical,
                             "a_rd_data_q[" + std::to_string(c) +
                                 "] (activation row " +
                                 std::to_string(indexed->second.a_row) + ")",
                             hex(want), hex(now.a_data[c])});
                    }
                }
                rows_checked++;
            }
        }

        // The scratchpad answers one cycle later, from the address-keyed
        // generator: the bytes the DUT is driven with and the tile the oracle
        // above expects are the same function of the same address.
        if (comb.rd_en) {
            const uint32_t address = comb.rd_addr;
            for (unsigned i = 0; i < row_bytes; i++) {
                pending_row[i] = generated_byte(options.seed, address + i);
            }
        }

        if (comb.seq_take) {
            if (!have_head) {
                return report_divergence({real, logical,
                                          "seq_take (with no arrival head)", "0",
                                          "1"});
            }
            head++;
        }
        if (take_now) next_start++;

        logical++;
        last = now;
    }

    // A run that ended early would otherwise report a clean pass over a prefix.
    if (reads_seen != expect_read.size()) {
        return report_divergence({real, logical, "scratchpad read count",
                                  std::to_string(expect_read.size()),
                                  std::to_string(reads_seen)});
    }
    if (acquires_seen != expect_acquire.size()) {
        return report_divergence({real, logical, "grant acquire count",
                                  std::to_string(expect_acquire.size()),
                                  std::to_string(acquires_seen)});
    }
    if (next_start != driven.size()) {
        return report_divergence({real, logical, "ops started",
                                  std::to_string(driven.size()),
                                  std::to_string(next_start)});
    }

    std::cout << "REPLAY tensor_stage PASS trace=" << options.trace_path
              << " ops=" << driven.size() << " smem_reads=" << reads_seen
              << " (bursts=" << bursts_seen << ") acquires=" << acquires_seen
              << " requests=" << expect_request.size()
              << " releases=" << expect_release.size()
              << " tile_rows=" << rows_checked
              << " smem_records=" << smem_records
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
