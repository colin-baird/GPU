// replay_tensor_smem_cluster — L2 workload trace replay for
// rtl/core/tensor_smem_cluster.sv: the tensor cluster and the REAL scratchpad,
// with the six §5.7 streamer signals closed between them inside the DUT.
//
// DUT boundary driven:   the DISPATCH PORT (disp_valid_q / disp_cmd_q) from the
//                        capture's OP_ACCEPT stream at its own logical cycles,
//                        the capture's STALL stream re-injected on the freeze
//                        pin, the COPY-ENGINE WRITE EDGE (used once, before the
//                        replay proper, to load the whole scratchpad with the
//                        seeded operand pattern), the SIMT PUSH EDGE and the
//                        WRITEBACK TAKE (the injected scratchpad traffic that
//                        reproduces the capture's busy-delayed acquisitions),
//                        and the TMEMRD REQUEST PORT (readback drain only).
// DUT boundary observed: smem_req against the capture's GRANT_REQUEST records;
//                        the grant handshake (acquire / ownership / release)
//                        against the capture's ACQUIRE and RELEASE records; the
//                        completion port against the COMPLETION stream; the
//                        spec §4.3 parity status against the TMEM_WRITE stream;
//                        the §4.3 occupancy view; the whole SCRATCHPAD-SIDE
//                        schedule (fifo occupancy, writeback presentation and
//                        payload, store-path quiescence) against spec §5.7's
//                        occupancy arithmetic done by hand; and the final TMEM
//                        image, read back row by row through the TMEMRD port.
//
// ---------------------------------------------------------------------
// WHAT THE COMPOSED SCOPE ADDS OVER replay_tensor_cluster
//
// THE SCRATCHPAD IS NO LONGER SYNTHESIZED BY THE HARNESS. At cluster scope the
// operand bytes were manufactured one cycle after each address the DUT
// presented, from the same address-keyed generator the oracle reads. Here the
// bytes come out of real banks, and the harness's only involvement is to have
// written that same generator's output into them before the replay began. The
// read stream — the addresses, their order, and the cycle each lands — is
// therefore no longer compared record by record against the capture; it is
// checked THROUGH THE DATA. A fill that read the wrong row, or read it a cycle
// early, or read a row it had no grant for, reaches the array with different
// bytes and the final TMEM image stops matching the oracle. That is a stronger
// statement than the address comparison it replaces, because it also holds the
// bank array, its row decode and its one-cycle read pipeline to account.
//
// THE PORT-BUSY PREDICATE IS PRODUCED, NOT DRIVEN. `smem_port_busy_q` was an
// INPUT at cluster scope, and the only value for it under which the capture's
// ACQUIRE stream is self-consistent was inverted out of that same stream — so
// the acquire comparison was a consistency check on a reconstruction. Here the
// signal is the real smem_unit's committed busy predicate, a function of SIMT
// traffic the tensor capture does not record at all. Where the capture shows an
// acquisition delayed behind a busy read port, this replay reproduces the
// window through the REAL SIMT push edge (see below); everywhere else the SIMT
// edge is idle and the predicate is low because nothing ever popped, which is a
// fact about the DUT rather than an assumption about the trace.
//
// THE FREEZE ASYMMETRY BECOMES OBSERVABLE. `stall` reaches only the tensor half
// (tensor_smem_cluster.sv, "FREEZE ASYMMETRY"; spec §4.7's exemption bullet).
// No sub-unit round could see that, because smem_unit has no stall port to
// exercise and the tensor units have no scratchpad to run past. Here the
// capture's own STALL stream freezes the tensor half while the injected
// scratchpad accesses run on REAL cycles straight through the frozen ones, and
// every scratchpad-side expectation below is stated in real cycles for exactly
// that reason. A cluster that leaked the freeze into the scratchpad would stall
// those accesses and fail on the first frozen cycle inside one.
//
// ---------------------------------------------------------------------
// REPRODUCING THE CAPTURE'S BUSY-DELAYED ACQUISITIONS
//
// A capture cycle on which the streamer requested the port, did not already
// hold it, and did not acquire it is a cycle on which the sim's
// SharedMemoryUnit reported the read port busy. Those cycles are the ONLY thing
// the tensor capture says about SIMT traffic, and at this node they must be
// reproduced by real traffic or the grant lands early and every cycle after it
// diverges.
//
// The reproduction is a SHLD whose §5.7 occupancy is placed so that its busy
// window covers exactly the recorded delay and ends on the cycle before the
// recorded acquire. Spec §5.7 makes that constructible for a window of any
// length: a load pops at t, is busy across t+1 .. t+n+1, presents its result at
// t+n+2, and HOLDS the port until the arbiter takes it — so with the shortest
// occupancy (a single-lane FAST load) the window's end is chosen by withholding
// wb_take and its start by choosing t.
// The pop itself cannot collide with the streamer: the load's head does not pop
// while the grant is held or being acquired, and once it has popped the port
// reads busy, so the streamer cannot acquire underneath it. The two exclusions
// are the unit's own, not the harness's.
//
// The harness additionally requires the pop to land strictly after the previous
// grant's release, which keeps the injected access clear of the fill it follows
// in a second way: the streamer captures the last row of a fill on the release
// cycle itself, and a bank read from this side before then would overwrite the
// registered read bus underneath it. That is a real hazard only across a
// freeze, where the streamer's capture cycle is separated from its read by the
// frozen cycles in between, which is precisely the case this node introduces.
//
// PROBE ACCESSES. Fixtures whose capture shows NO delayed acquisition would
// otherwise leave the SIMT edge dead for the whole run. Those get scratchpad
// accesses placed in spans the capture records no read-port activity in at all,
// chosen to straddle at least one frozen cycle: they cannot perturb the
// streamer (it wants nothing there) and they are what makes the freeze
// asymmetry and the §5.7 occupancy live checks on every fixture rather than on
// one. Every injected access — window or probe — carries the same hand-derived
// per-cycle expectations for fifo occupancy, writeback presentation, payload
// and store-path quiescence.
//
// ---------------------------------------------------------------------
// WHAT IS RECONSTRUCTED, AND WHAT IS NOT
//   * Ownership across time is folded from the capture's own ACQUIRE and
//     RELEASE records; the DUT's committed grant register is compared against
//     it every cycle.
//   * Operand BYTES come from the seeded address-keyed generator, written into
//     the banks through the copy-engine edge before the replay starts, so the
//     bytes the array multiplies and the tile the oracle expects are the same
//     function of the same address.
//   * The injected SIMT schedule is derived from spec §5.7's occupancy
//     arithmetic, not from the capture: the capture only says WHERE a busy
//     window must fall, never how long an access takes to produce one.
//
// TRUNCATION IS REFUSED, for the same reason as at cluster scope: a staging
// fill for op N+1 starts while op N is still streaming, so a truncated op list
// would compare a scratchpad read stream against arrivals the replay never
// dispatched.
#include "Vtensor_smem_cluster.h"
#include "Vtensor_smem_cluster___024root.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"
#include "stall_pin.h"

#include "gpu_sim/functional/tensor_memory.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// The cluster takes the §4.7 freeze as TC_STALL_REPL identical replicas --
// one per freeze-domain consumer, the array's dot-product units included (the RTL's
// FREEZE map). Every replica carries the same level and all must be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_smem_cluster> {
    static constexpr int kBits = rtl_replay::kTensorClusterStallReplicas;
};

namespace {

using namespace rtl_replay;

// Mirrors tensor_pkg's record field widths and TMEM geometry.
constexpr uint32_t WARP_MAX = 8;
constexpr uint32_t ROW_LIMIT = 1u << 12;
constexpr uint32_t ADDR_LIMIT = 1u << 15;
constexpr uint32_t TMEM_ROWS = 512;
constexpr int COLS = static_cast<int>(gpu_sim::TMEM_BANKS);
constexpr unsigned DIM = gpu_sim::TENSOR_ARRAY_DIM;

// smem_pkg's scratchpad geometry (spec §5.7), restated rather than read from
// the DUT: 8192 words over 16 banks is 512 bank rows of 64 bytes. The SIMT
// datapath is BANKS wide and a warp is LANES wide, so a warp access is served
// in SMEM_PHASES cycles.
constexpr int SMEM_LANES = 32;
constexpr int SMEM_BANKS = 16;
constexpr int SMEM_PHASES = SMEM_LANES / SMEM_BANKS;
constexpr uint32_t SMEM_ROWS = 512;
constexpr uint32_t SMEM_ROW_BYTES = 64;
// The write network's per-position record: {valid, row[8:0], data[31:0]},
// 42 bits, BANKS of them per engine presentation (672 bits = 21 Verilated
// words).
constexpr int SMEM_REC_W = 42;
constexpr int SMEM_REC_ROW_LSB = 32;
constexpr int SMEM_REC_ROW_W = 9;
constexpr int SMEM_REC_VALID_BIT = 41;
constexpr int SMEM_ENG_REC_WORDS = 21;
// smem_fifo_entry_t is 2089 bits = 66 Verilated words. Packed-struct layout,
// first member in the most significant bits:
//   st_data [1023:0] | lane_addr [2047:1024] | active_mask [2079:2048]
//   is_load [2080] | dest [2085:2081] | warp [2088:2086]
constexpr int SMEM_ENTRY_WORDS = 66;

// A LOAD's service-cycle count, spec §5.7's occupancy as smem_unit realizes
// it: a FAST load issues one bank read per LANE PHASE and its routed words
// reach the result slots a cycle behind the bank that presented them (the read
// network's pipeline cut); a SLOW one spends two cycles per election, then the
// two delivery ranks, then that same cut. Stated once here so no site below
// hand-solves it. A store is one cycle shorter either way, and nothing injected
// here is a store.
uint64_t load_service_cycles(uint32_t distinct_words) {
    return (distinct_words == 1u)
               ? (SMEM_PHASES + 1u)
               : (2u * static_cast<uint64_t>(distinct_words) + 3u);
}

// The offset from a load's pop to the cycle its result first presents.
const uint64_t SMEM_WB_OFFSET = load_service_cycles(1u) + 2u;

// The scratchpad's FIFO admission distance: an entry pushed at p is poppable at
// p + 2 and no earlier. The head is visible at p+1 (fifo_reg's registered head)
// and the routing verdict's sidecar slot is announced ready the cycle after
// that. Everything else in the schedule is stated relative to the POP and does
// not move with it.
constexpr uint64_t SMEM_PUSH_TO_POP = 2;

// The flat-vector convention on a wide port: element `index` owns bits
// [index*width +: width], and Verilator hands anything wider than 64 bits over
// as an array of 32-bit words.
void smem_set_field(uint32_t* words, int lo, int width, uint32_t value) {
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    value &= mask;
    const int word = lo / 32;
    const int offset = lo % 32;
    words[word] = (words[word] & ~(mask << offset)) | (value << offset);
    if (offset + width > 32) {
        const int carried = offset + width - 32;
        const uint32_t hi_mask = (1u << carried) - 1u;
        words[word + 1] =
            (words[word + 1] & ~hi_mask) | ((value >> (32 - offset)) & hi_mask);
    }
}

// tensor_pkg::TMEM_RMW_PIPE. The capture records a PRESENTED write; the
// accumulate read whose parity the §4.3 status publishes is R cycles earlier.
constexpr uint64_t kAccWritePipe = 3;

// Spec §4.3's published lookahead: the distance from the cycle the consuming
// scheduler evaluates its row-parity gate (its SELECT rank) to the cycle the
// admitted TMEMRD presents its row query, so the status published during T
// describes the accumulate read of T + 3.
constexpr uint64_t kParityLookahead = 3;

// tensor_mem's TMEMRD grant-to-data depth (spec §7.1): a request accepted at L
// presents its row during L + 2.
constexpr int kRdLatency = 2;

// The §4.3 occupancy counter's width: tensor_cmd_fe's pushes_q is
// $clog2(DEPTH+1)+1 bits and free-running, so it WRAPS.
constexpr uint64_t kPushesModulus = 1ull << 9;

// spec §5.7's shared_mem_bram_latency_cycles. An access whose active lanes
// carry W >= 2 distinct words in one bank is word-serial and occupies the
// unit for 1 + W + 2 cycles (the two registered delivery ranks); a single
// active lane routes bijectively and takes the one-service-cycle fast path.
constexpr uint64_t kBramLatency = 1;

uint32_t op_code(TraceOpType type) {
    switch (type) {
        case TraceOpType::TMEMLD: return 1;
        case TraceOpType::TMEMZ:  return 2;
        default:                  return 0;
    }
}

// tensor_pkg::tensor_cmd_t, field for field.
uint64_t pack_cmd(uint32_t op, uint32_t warp, uint32_t row, bool hi,
                  uint32_t a_base, uint32_t b_base) {
    return (static_cast<uint64_t>(op & 0x3u) << 46) |
           (static_cast<uint64_t>(warp & 0x7u) << 43) |
           (static_cast<uint64_t>(row & 0xFFFu) << 31) |
           (static_cast<uint64_t>(hi ? 1u : 0u) << 30) |
           (static_cast<uint64_t>(a_base & 0x7FFFu) << 15) |
           static_cast<uint64_t>(b_base & 0x7FFFu);
}

std::string hex(uint64_t value) {
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(value));
    return buf;
}

using Row32 = std::array<uint32_t, gpu_sim::TMEM_BANKS>;

std::string hex_row(const Row32& row) {
    std::ostringstream out;
    out << std::hex;
    for (int c = 0; c < COLS; c++) {
        out << (c == 0 ? "" : ",") << row[c];
    }
    return out.str();
}

// One dispatched op, as the cluster's dispatch port carries it.
struct Driven {
    uint64_t cycle = 0;
    uint64_t packed = 0;
};

// One expected completion pulse.
struct ExpectComp {
    uint32_t warp = 0;
    uint32_t op = 0;
};

// ---------------------------------------------------------------------------
// One injected scratchpad access, with its whole spec §5.7 schedule resolved in
// REAL cycles — the clock the scratchpad runs on, which is not the clock the
// tensor half runs on whenever the capture froze it.
// ---------------------------------------------------------------------------
struct SimtAccess {
    uint64_t push_real = 0;   // fifo_push asserted
    uint64_t pop_real = 0;    // == push_real + SMEM_PUSH_TO_POP
    uint32_t distinct_words = 1;
    uint32_t warp = 0;
    uint32_t dest = 0;        // 0 = x0: completes with no writeback
    uint32_t active_mask = 1;
    std::array<uint32_t, SMEM_LANES> lane_addr{};

    // Derived: busy across pop+1 .. pop+n+1, then either freed (x0) or held
    // until the take.
    uint64_t busy_first_real = 0;
    uint64_t busy_last_real = 0;
    uint64_t wb_first_real = 0;   // dest != 0 only
    uint64_t take_real = 0;       // dest != 0 only
    std::array<uint32_t, SMEM_LANES> want_data{};
    // Which of the two jobs this access does, so a divergence names it.
    const char* purpose = "";

    // Last real cycle any expectation of this access constrains.
    uint64_t end_real() const { return busy_last_real + 1; }
};

// The whole injected schedule, ordered and non-overlapping, with a cursor so
// the per-cycle lookup costs nothing on a 77k-cycle run.
class SimtSchedule {
public:
    void add(const SimtAccess& access) { accesses_.push_back(access); }

    // Windows must not overlap: two live accesses would make every occupancy
    // expectation below ambiguous, and the FIFO would reorder them anyway.
    bool ordered() const {
        for (size_t i = 1; i < accesses_.size(); i++) {
            if (accesses_[i].push_real <= accesses_[i - 1].end_real()) return false;
        }
        return true;
    }

    size_t size() const { return accesses_.size(); }
    const std::vector<SimtAccess>& all() const { return accesses_; }

    // The access whose window covers `real`, or null.
    const SimtAccess* at(uint64_t real) {
        while (cursor_ < accesses_.size() &&
               real > accesses_[cursor_].end_real()) {
            cursor_++;
        }
        if (cursor_ >= accesses_.size()) return nullptr;
        const SimtAccess& access = accesses_[cursor_];
        if (real < access.push_real) return nullptr;
        return &access;
    }

private:
    std::vector<SimtAccess> accesses_;
    size_t cursor_ = 0;
};

// The COMBINATIONAL group, sampled at the low clock phase — the phase it is
// presented during. Reading any of it after the rising edge would read it
// against the state that edge produced, i.e. one cycle early.
struct CombSample {
    bool req = false;
    bool acquire = false;
    bool comp_valid = false;
    uint32_t comp_warp = 0;
    uint32_t comp_op = 0;
    bool rd_stall = false;
};

// The REGISTERED group as it stood after the previous edge: what it carries
// during this cycle. The tensor members are what a frozen cycle must leave
// alone; the scratchpad members are exempt and advance through one.
struct RegSample {
    // tensor half
    bool owned = false;
    bool parity_valid = false;
    bool parity = false;
    bool full = false;
    uint32_t size = 0;
    uint32_t pushes = 0;
    // scratchpad half
    bool port_busy = false;
    bool fifo_full = false;
    uint32_t fifo_size = 0;
    bool wb_valid = false;
    uint32_t wb_warp = 0;
    uint32_t wb_dest = 0;
    bool eng_busy = false;
    bool quiescent = false;

    bool tensor_matches(const RegSample& other) const {
        return owned == other.owned && parity_valid == other.parity_valid &&
               full == other.full && size == other.size &&
               pushes == other.pushes &&
               (!parity_valid || parity == other.parity);
    }

    bool matches(const RegSample& other) const {
        return tensor_matches(other) && port_busy == other.port_busy &&
               fifo_full == other.fifo_full && fifo_size == other.fifo_size &&
               wb_valid == other.wb_valid && eng_busy == other.eng_busy &&
               quiescent == other.quiescent &&
               (!wb_valid ||
                (wb_warp == other.wb_warp && wb_dest == other.wb_dest));
    }
};

struct Dut {
    Vtensor_smem_cluster core;

    void drive_dispatch(bool valid, uint64_t cmd) {
        core.disp_valid_q = valid ? 1 : 0;
        core.disp_cmd_q = cmd;
    }

    void idle_smem_inputs() {
        core.fifo_push = 0;
        for (int i = 0; i < SMEM_ENTRY_WORDS; i++) core.fifo_entry[i] = 0;
        core.wb_take = 0;
        core.eng_cl_en = 0;
        for (int i = 0; i < SMEM_ENG_REC_WORDS; i++) core.eng_cl_rec[i] = 0;
        core.eng_cl_mode = 0;
        core.eng_cl_value = 0;
        core.eng_owned_q = 0;
        core.eng_acquire = 0;
    }

    void drive_entry(const SimtAccess& access) {
        uint32_t words[SMEM_ENTRY_WORDS];
        for (int i = 0; i < SMEM_ENTRY_WORDS; i++) words[i] = 0;
        // st_data is a don't-care for a load; the lane addresses and the
        // header fields are what the drain reads.
        for (int i = 0; i < SMEM_LANES; i++) {
            words[SMEM_LANES + i] = access.lane_addr[static_cast<size_t>(i)];
        }
        words[64] = access.active_mask;
        words[65] = 1u | ((access.dest & 0x1Fu) << 1) |
                    ((access.warp & 0x7u) << 6);
        for (int i = 0; i < SMEM_ENTRY_WORDS; i++) core.fifo_entry[i] = words[i];
    }

    CombSample sample_comb() const {
        CombSample c;
        c.req = core.smem_req != 0;
        c.acquire = core.rootp->tensor_smem_cluster__DOT__smem_acquire != 0;
        c.comp_valid = core.comp_valid != 0;
        c.comp_warp = static_cast<uint32_t>(core.comp_warp);
        c.comp_op = static_cast<uint32_t>(core.comp_op);
        c.rd_stall = core.rd_stall != 0;
        return c;
    }

    RegSample sample_reg() const {
        RegSample s;
        s.owned = core.rootp->tensor_smem_cluster__DOT__smem_owned_q != 0;
        s.parity_valid = core.drain_parity_valid_q != 0;
        s.parity = core.drain_parity_q != 0;
        s.full = core.full_q != 0;
        s.size = static_cast<uint32_t>(core.size_q);
        s.pushes = static_cast<uint32_t>(core.pushes_q);
        s.port_busy = core.rootp->tensor_smem_cluster__DOT__smem_port_busy_q != 0;
        s.fifo_full = core.fifo_full_q != 0;
        s.fifo_size = static_cast<uint32_t>(core.fifo_size_q);
        s.wb_valid = core.wb_valid_q != 0;
        s.wb_warp = static_cast<uint32_t>(core.wb_warp_q);
        s.wb_dest = static_cast<uint32_t>(core.wb_dest_q);
        s.eng_busy = core.eng_wr_port_busy_q != 0;
        s.quiescent = core.store_path_quiescent_q != 0;
        return s;
    }

    void tick() {
        core.clk = 0;
        core.eval();
        core.clk = 1;
        core.eval();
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
            "replay_tensor_smem_cluster: dispatches a captured TENSOR "
            "workload trace's op stream into rtl/core/tensor_smem_cluster.sv, "
            "serves its scratchpad reads from real banks preloaded with the "
            "seeded operand pattern, reproduces the capture's busy-delayed "
            "grant acquisitions through the real SIMT push edge, and requires "
            "its grant handshake, its completion stream, its spec 4.3 parity "
            "status, the spec 5.7 schedule of every injected scratchpad access "
            "and its final TMEM image to reproduce the capture and the "
            "functional oracle exactly.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_smem_cluster: " << error.what() << "\n";
        return 2;
    }

    if (options.max_records != 0) {
        std::cerr << "replay_tensor_smem_cluster: --max-records cannot be "
                     "honored at this boundary -- a staging fill for op N+1 "
                     "starts while op N is still streaming, so a truncated op "
                     "list would compare a scratchpad read stream against "
                     "arrivals the replay never dispatched\n";
        return 2;
    }
    if (ops.empty()) {
        std::cerr << "replay_tensor_smem_cluster: this trace resolves no "
                     "completed op, so there is nothing to dispatch\n";
        return 2;
    }
    if (ops.size() != trace.op_accepts.size()) {
        std::cerr << "replay_tensor_smem_cluster: the capture ends with "
                  << (trace.op_accepts.size() - ops.size())
                  << " op(s) still in flight; their fills are inside the "
                     "window but their schedules are not observable\n";
        return 2;
    }
    if (trace.config.array_dim != DIM ||
        trace.config.rmw_pipeline_depth != kAccWritePipe) {
        std::cerr << "replay_tensor_smem_cluster: the capture's geometry does "
                     "not fit the built DUT\n";
        return 2;
    }
    if (trace.config.shared_mem_banks != SMEM_BANKS) {
        std::cerr << "replay_tensor_smem_cluster: the capture's bank geometry "
                     "does not fit the built DUT\n";
        return 2;
    }

    // ---- the dispatch stream ------------------------------------------------
    std::vector<Driven> driven;
    driven.reserve(ops.size());
    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const OpAcceptRecord& accept = trace.op_accepts[i];
        if (accept.cycle < trace.anchor_logical) {
            std::cerr << "replay_tensor_smem_cluster: an accept precedes the "
                         "trace anchor -- the capture begins mid-op\n";
            return 2;
        }
        if (op.warp >= WARP_MAX || op.effective_row >= ROW_LIMIT ||
            op.a_base >= ADDR_LIMIT || op.b_base >= ADDR_LIMIT) {
            std::cerr << "replay_tensor_smem_cluster: OP_ACCEPT " << i
                      << " carries a field wider than the RTL record\n";
            return 2;
        }
        if (i != 0 && accept.cycle <= driven.back().cycle) {
            std::cerr << "replay_tensor_smem_cluster: two OP_ACCEPT records "
                         "share cycle " << accept.cycle
                      << " -- the dispatch port carries at most one per cycle\n";
            return 2;
        }
        Driven entry;
        entry.cycle = accept.cycle;
        entry.packed = pack_cmd(op_code(op.type), op.warp, op.effective_row,
                                op.tmma_hi, op.a_base, op.b_base);
        driven.push_back(entry);
    }

    // ---- the capture's SMEM stream, as expectations -------------------------
    std::set<uint64_t> expect_request;
    std::set<uint64_t> expect_acquire;
    std::set<uint64_t> expect_release;
    std::set<uint64_t> event_cycles;   // every kind, for probe placement
    uint64_t read_records = 0;
    uint64_t burst_records = 0;
    for (const SmemEventRecord& record : trace.smem_events) {
        event_cycles.insert(record.cycle);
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
                read_records++;
                if (record.tmemld_burst) burst_records++;
                if (record.base >= ADDR_LIMIT) {
                    std::cerr << "replay_tensor_smem_cluster: a READ record "
                                 "names an address outside the scratchpad\n";
                    return 2;
                }
                break;
        }
    }
    if (read_records == 0) {
        std::cerr << "replay_tensor_smem_cluster: the capture records no "
                     "scratchpad read, so the operand path would not be "
                     "exercised\n";
        return 2;
    }

    // Ownership across time, folded from the capture: owned on (acquire,
    // release]. The DUT's committed grant register is compared against this.
    uint64_t owned_end = trace.anchor_logical;
    for (uint64_t cycle : expect_request) owned_end = std::max(owned_end, cycle);
    for (uint64_t cycle : expect_release) owned_end = std::max(owned_end, cycle);
    std::map<uint64_t, bool> owned_at;
    {
        bool owned = false;
        for (uint64_t cycle = trace.anchor_logical; cycle <= owned_end + 1;
             cycle++) {
            owned_at[cycle] = owned;
            if (expect_acquire.count(cycle) != 0) owned = true;
            if (expect_release.count(cycle) != 0) owned = false;
        }
    }
    // The cycles the sim's SharedMemoryUnit must have reported the read port
    // busy: the streamer wanted it, did not hold it, and did not get it.
    std::set<uint64_t> busy_cycles;
    for (uint64_t cycle : expect_request) {
        const auto owned = owned_at.find(cycle);
        const bool held = owned != owned_at.end() && owned->second;
        if (!held && expect_acquire.count(cycle) == 0) busy_cycles.insert(cycle);
    }

    // ---- the completion stream ----------------------------------------------
    std::map<uint64_t, ExpectComp> expect_comp;
    uint64_t move_completions = 0;
    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const uint64_t cycle = op.completion_cycle;
        if (op.type != TraceOpType::TMMA) ++move_completions;
        ExpectComp expect;
        expect.warp = op.warp;
        expect.op = op_code(op.type);
        if (!expect_comp.emplace(cycle, expect).second) {
            std::cerr << "replay_tensor_smem_cluster: two completions want "
                         "cycle " << cycle
                      << " -- the completion port carries at most one per "
                         "cycle (spec 4.6.1's serialization rule)\n";
            return 2;
        }
    }

    // ---- the spec 4.3 parity status, from the capture's write window --------
    std::map<uint64_t, bool> expect_parity;
    for (const ReplayOp& op : ops) {
        if (op.type != TraceOpType::TMMA) continue;
        for (uint64_t k = 0; k < DIM; k++) {
            const uint64_t write = op.completion_cycle - (DIM - 1) + k;
            const uint32_t row = op.effective_row + static_cast<uint32_t>(k);
            if (write < kAccWritePipe + kParityLookahead) continue;
            const uint64_t status = write - kAccWritePipe - kParityLookahead;
            if (!expect_parity.emplace(status, (row & 1u) != 0).second) {
                std::cerr << "replay_tensor_smem_cluster: two accumulate reads "
                             "want parity-status cycle " << status << "\n";
                return 2;
            }
        }
    }

    // ---- the functional oracle for the final TMEM image ---------------------
    gpu_sim::FunctionalTensorMemory reference(TMEM_ROWS);
    std::set<uint32_t> touched_rows;
    {
        struct RefEvent {
            uint64_t cycle = 0;
            bool overwrite = false;
            uint32_t row = 0;
            bool half = false;
            const int32_t* acc = nullptr;
            const Row32* ovw = nullptr;
        };
        std::vector<RefEvent> events;
        for (const ReplayOp& op : ops) {
            if (op.type == TraceOpType::TMMA) {
                for (size_t k = 0; k < op.writes.size(); k++) {
                    RefEvent event;
                    event.cycle = op.writes[k].cycle;
                    event.row = op.writes[k].row;
                    event.half = op.writes[k].half;
                    event.acc = op.product[k].data();
                    events.push_back(event);
                    touched_rows.insert(op.writes[k].row);
                }
            } else {
                RefEvent event;
                event.cycle = op.completion_cycle;
                event.overwrite = true;
                event.row = op.ovw_row;
                event.ovw = &op.ovw_data;
                events.push_back(event);
                touched_rows.insert(op.ovw_row);
            }
        }
        std::stable_sort(events.begin(), events.end(),
                         [](const RefEvent& a, const RefEvent& b) {
                             return a.cycle < b.cycle;
                         });
        for (const RefEvent& event : events) {
            if (event.overwrite) {
                reference.load_row(event.row, *event.ovw);
            } else {
                reference.accumulate_half(event.row, event.half, event.acc);
            }
        }
    }

    // ---- the mutation gates --------------------------------------------------
    //
    // Both are applied to the DRIVE side only, after the expectations are
    // fixed, so a correct DUT must report a divergence.
    //
    // OPERAND_BIT corrupts the SCRATCHPAD CONTENTS one weight tile is stored
    // at, leaving every address and every cycle alone. At this node that is a
    // perturbation of the BANK IMAGE the preload writes rather than of a
    // synthesized return bus, which is what makes it a test of the whole read
    // path: nothing but the final TMEM image can see it. The target is chosen
    // so the corruption SURVIVES -- a tile with at least one in-range
    // accumulate row that no later move overwrites. (A later accumulate cannot
    // mask it: accumulate adds, so a perturbed addend stays perturbed.)
    uint32_t corrupt_base = 0;
    uint32_t corrupt_bytes = 0;
    if (options.mutation == Mutation::OPERAND_BIT) {
        std::map<uint32_t, uint64_t> last_overwrite_of_row;
        for (const ReplayOp& op : ops) {
            if (op.type == TraceOpType::TMMA) continue;
            last_overwrite_of_row[op.ovw_row] = op.completion_cycle;
        }
        for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
            if (it->type != TraceOpType::TMMA) continue;
            bool survives = false;
            for (const TmemWriteRecord& write : it->writes) {
                if (write.row >= TMEM_ROWS) continue;
                const auto over = last_overwrite_of_row.find(write.row);
                if (over != last_overwrite_of_row.end() &&
                    over->second > write.cycle) {
                    continue;
                }
                survives = true;
                break;
            }
            if (!survives) continue;
            corrupt_base = it->b_base - (it->b_base % SMEM_ROW_BYTES);
            corrupt_bytes = DIM * DIM;
            break;
        }
        if (corrupt_bytes == 0) {
            std::cerr << "replay_tensor_smem_cluster: --mutate=operand-bit "
                         "needs a tile with an in-range accumulate row that is "
                         "not overwritten afterwards; this trace has none\n";
            return 2;
        }
    } else if (options.mutation == Mutation::BEAT_SHIFT) {
        // Every arrival one cycle late, identities untouched. The first op's
        // fill is arrival-limited by construction, so its grant request and
        // everything chained on it move by a cycle against the capture.
        driven[0].cycle += 1;
        for (size_t i = 1; i < driven.size(); i++) {
            driven[i].cycle = std::max(driven[i].cycle, driven[i - 1].cycle + 1);
        }
    }

    // The scratchpad image, as a pure function of the byte address: the same
    // generator the oracle reads, with the mutation folded in at the one place
    // the bytes enter the DUT.
    const auto scratch_byte = [&](uint32_t address) {
        const uint8_t byte = generated_byte(options.seed, address);
        const bool corrupt = corrupt_bytes != 0 && address >= corrupt_base &&
                             address < corrupt_base + corrupt_bytes;
        return static_cast<uint8_t>(corrupt ? (byte ^ 1u) : byte);
    };
    const auto scratch_word = [&](uint32_t word_index) {
        uint32_t word = 0;
        for (uint32_t b = 0; b < 4; b++) {
            word |= static_cast<uint32_t>(scratch_byte(word_index * 4 + b))
                    << (8 * b);
        }
        return word;
    };

    // ---- the injected scratchpad schedule -----------------------------------
    ReplayTimeBase timebase(trace.anchor_real, trace.anchor_logical,
                            trace.stalls);

    // An access of exactly W distinct words: W active lanes carrying W
    // distinct words that all map to one bank — word-serial for W >= 2 (W
    // two-cycle elections plus the two registered delivery ranks), the fast
    // path at W == 1 (a single active lane routes bijectively). Lanes beyond W
    // are inactive, which spec §2.6 excludes from the residual entirely and
    // whose result slots the pop clears to zero.
    //
    // Every injected access is a LOAD, so this is the load half of §5.7's
    // occupancy throughout: the read network's pipeline cut puts the routed
    // words one cycle behind the bank that presented them, which is the +1 a
    // store does not carry.
    const auto build_access = [&](uint64_t pop_real, uint32_t distinct_words,
                                  uint32_t dest, uint32_t bank, uint32_t warp,
                                  uint64_t hold_cycles, const char* purpose) {
        SimtAccess access;
        access.purpose = purpose;
        access.pop_real = pop_real;
        access.push_real = pop_real - SMEM_PUSH_TO_POP;
        access.distinct_words = distinct_words;
        access.dest = dest;
        access.warp = warp;
        access.active_mask = (distinct_words >= 32u)
                                 ? 0xFFFFFFFFu
                                 : ((1u << distinct_words) - 1u);
        for (int i = 0; i < SMEM_LANES; i++) {
            const uint32_t row = static_cast<uint32_t>(i) % SMEM_ROWS;
            const uint32_t word = row * SMEM_BANKS + bank;
            access.lane_addr[static_cast<size_t>(i)] = word << 2;
            access.want_data[static_cast<size_t>(i)] =
                ((access.active_mask >> i) & 1u) != 0u ? scratch_word(word) : 0u;
        }
        // spec §5.7's schedule shape: a pop at t is busy across t+1 .. t+n+1
        // (the occupancy of shared_mem_bram_latency_cycles + n), a dest != 0
        // SHLD first presents its result at t+n+2 and HOLDS the port until the
        // take, and an x0 SHLD frees it at the end of the occupancy with no
        // writeback.
        access.busy_first_real = pop_real + 1;
        const uint64_t n = load_service_cycles(distinct_words);
        access.wb_first_real = pop_real + n + 2;
        if (dest != 0) {
            access.take_real = access.wb_first_real + hold_cycles;
            access.busy_last_real = access.take_real;
        } else {
            access.busy_last_real = pop_real + n + kBramLatency;
        }
        return access;
    };

    SimtSchedule schedule;
    uint64_t window_accesses = 0;
    uint64_t probe_accesses = 0;

    // (a) One access per recorded busy window. Its busy span must cover every
    //     recorded delayed cycle and END on the cycle before the recorded
    //     acquire, so the grant lands exactly where the capture puts it.
    {
        std::vector<uint64_t> sorted_busy(busy_cycles.begin(),
                                          busy_cycles.end());
        size_t i = 0;
        while (i < sorted_busy.size()) {
            size_t j = i;
            while (j + 1 < sorted_busy.size() &&
                   sorted_busy[j + 1] == sorted_busy[j] + 1) {
                j++;
            }
            const uint64_t first_logical = sorted_busy[i];
            const uint64_t last_logical = sorted_busy[j];
            i = j + 1;

            const uint64_t cover_first = timebase.real_of(first_logical);
            const uint64_t cover_last = timebase.real_of(last_logical);
            // W = 1: the shortest occupancy, so the pop can sit as late as
            // possible and the window's length is carried entirely by the hold.
            // busy runs pop+1 .. take, and the result is presentable at
            // pop + SMEM_WB_OFFSET.
            if (cover_last < SMEM_WB_OFFSET || cover_first < 1) {
                std::cerr << "replay_tensor_smem_cluster: a recorded busy "
                             "window starts too close to the trace anchor to "
                             "be reproduced\n";
                return 2;
            }
            const uint64_t pop_real =
                std::min(cover_first - 1, cover_last - SMEM_WB_OFFSET);
            // The push sits SMEM_PUSH_TO_POP cycles ahead of the pop, so a pop
            // that close to the anchor has nowhere to be pushed from.
            if (pop_real < SMEM_PUSH_TO_POP) {
                std::cerr << "replay_tensor_smem_cluster: a recorded busy "
                             "window starts too close to the trace anchor to "
                             "be reproduced\n";
                return 2;
            }
            // The pop may not land inside the previous grant, and the injected
            // access's first bank read (pop+1) may not land on or before the
            // cycle the streamer captures that grant's last row (its release).
            uint64_t prev_release_real = trace.anchor_real;
            auto it = expect_release.lower_bound(first_logical);
            if (it != expect_release.begin()) {
                prev_release_real = timebase.real_of(*std::prev(it));
            }
            if (pop_real <= prev_release_real) {
                std::cerr << "replay_tensor_smem_cluster: the busy window at "
                             "logical " << first_logical
                          << " leaves no room between the previous grant's "
                             "release and the delay it must produce\n";
                return 2;
            }
            SimtAccess access = build_access(
                pop_real, 1u, 9u, static_cast<uint32_t>(window_accesses % 32u),
                2u, cover_last - (pop_real + SMEM_WB_OFFSET),
                "delayed-acquire window");
            if (access.busy_first_real > cover_first ||
                access.busy_last_real != cover_last) {
                std::cerr << "replay_tensor_smem_cluster: the reconstructed "
                             "busy window does not cover the recorded delay\n";
                return 2;
            }
            schedule.add(access);
            window_accesses++;
        }
    }

    // (b) Probe accesses in spans the capture records no read-port activity in
    //     at all, each straddling at least one frozen cycle. They cannot
    //     perturb the streamer, and they are what keeps the §5.7 occupancy and
    //     the freeze asymmetry live checks on a fixture whose capture shows no
    //     delayed acquisition.
    {
        struct Probe {
            uint32_t distinct_words;
            uint32_t dest;
            uint64_t hold;
        };
        // SHORTEST FIRST. A probe must straddle a frozen cycle, so it competes
        // for the freeze-rich part of the capture rather than for its length
        // alone; taking the cheap ones first means a short or sparsely stalled
        // fixture keeps the fast-path and small-drain probes and drops only the
        // 32-word one, which the longer fixtures still carry.
        const std::array<Probe, 3> probes = {Probe{1u, 17u, 0u},
                                             Probe{4u, 11u, 3u},
                                             Probe{32u, 0u, 0u}};
        const uint64_t last_event =
            event_cycles.empty() ? trace.anchor_logical : *event_cycles.rbegin();
        uint64_t search = trace.anchor_logical + 1;
        for (size_t p = 0; p < probes.size(); p++) {
            const uint64_t span =
                load_service_cycles(probes[p].distinct_words) +
                probes[p].hold + 16;
            // A probe that finds no quiet span long enough is skipped rather
            // than abandoning the list: `search` does not advance, so whatever
            // follows starts where this one did and cannot overlap anything
            // already placed.
            for (uint64_t start = search; start + span <= last_event; start++) {
                const auto first = event_cycles.lower_bound(start);
                if (first != event_cycles.end() && *first <= start + span) {
                    // Skip past the blocking event rather than stepping one
                    // cycle at a time through a dense region.
                    start = *first;
                    continue;
                }
                // Four logical cycles of margin at the head of the span: the
                // streamer captures a fill's last row the cycle AFTER its last
                // read, and a bank read from this side before then would
                // overwrite the registered read bus underneath it.
                const uint64_t pop_real = timebase.real_of(start + 4);
                SimtAccess access =
                    build_access(pop_real, probes[p].distinct_words, probes[p].dest,
                                 static_cast<uint32_t>(7u + 3u * p), 5u,
                                 probes[p].hold, "quiet-span probe");
                // A probe earns its place only if the tensor half freezes
                // inside it: that is the composition claim it exists to check.
                bool frozen_inside = false;
                for (uint64_t r = access.push_real; r <= access.end_real(); r++) {
                    if (timebase.frozen(r)) {
                        frozen_inside = true;
                        break;
                    }
                }
                if (!frozen_inside) {
                    start += span;
                    continue;
                }
                if (timebase.real_of(start + span) < access.end_real() + 2) {
                    start += span;
                    continue;
                }
                schedule.add(access);
                probe_accesses++;
                search = start + span + 8;
                break;
            }
        }
    }

    {
        std::vector<SimtAccess> sorted = schedule.all();
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const SimtAccess& a, const SimtAccess& b) {
                             return a.push_real < b.push_real;
                         });
        SimtSchedule rebuilt;
        for (const SimtAccess& access : sorted) rebuilt.add(access);
        if (!rebuilt.ordered()) {
            std::cerr << "replay_tensor_smem_cluster: two injected scratchpad "
                         "accesses overlap; their occupancies would be "
                         "ambiguous\n";
            return 2;
        }
        schedule = rebuilt;
    }

    // ---- run -----------------------------------------------------------------
    std::map<uint64_t, uint64_t> dispatch_at;
    for (const Driven& entry : driven) dispatch_at[entry.cycle] = entry.packed;

    uint64_t last_logical = 0;
    for (const auto& entry : expect_comp) last_logical = std::max(last_logical, entry.first);
    for (uint64_t cycle : expect_release) last_logical = std::max(last_logical, cycle);
    for (uint64_t cycle : expect_request) last_logical = std::max(last_logical, cycle);
    for (const Driven& entry : driven) last_logical = std::max(last_logical, entry.cycle);
    last_logical += 8;

    uint64_t real_end = timebase.real_end_for(last_logical);
    for (const SimtAccess& access : schedule.all()) {
        real_end = std::max(real_end, access.end_real() + 2);
    }

    const auto census_line = [&]() {
        std::cout << "CENSUS tensor_smem_cluster move_completions="
                  << move_completions
                  << " recorded_busy_cycles=" << busy_cycles.size()
                  << " window_accesses=" << window_accesses
                  << " probe_accesses=" << probe_accesses << "\n";
    };

    Dut dut;
    dut.core.rst_n = 0;
    rtl_replay::drive_stall(dut.core, false);
    dut.core.rd_valid_q = 0;
    dut.core.rd_row_q = 0;
    dut.core.zero_start = 0;
    dut.drive_dispatch(false, 0);
    dut.idle_smem_inputs();
    dut.tick();
    dut.tick();
    dut.core.rst_n = 1;

    // ---- scratchpad preload, through the copy-engine write edge -------------
    //
    // Every bank row written with the same address-keyed pattern the oracle
    // reads. The tensor half is idle throughout (nothing dispatched, no zero
    // sweep), so these cycles are outside both time bases: they establish the
    // memory the replay then runs against.
    dut.core.eng_acquire = 1;
    dut.tick();
    dut.core.eng_acquire = 0;
    dut.core.eng_owned_q = 1;
    dut.core.eng_cl_en = 1;
    // Identity routing: all-XOR with a zero value vector, so source slot b
    // lands in bank b.
    dut.core.eng_cl_mode = 0;
    dut.core.eng_cl_value = 0;
    for (uint32_t row = 0; row < SMEM_ROWS; row++) {
        for (int b = 0; b < SMEM_BANKS; b++) {
            const int base = b * SMEM_REC_W;
            smem_set_field(&dut.core.eng_cl_rec[0], base, 32,
                           scratch_word(row * SMEM_BANKS +
                                        static_cast<uint32_t>(b)));
            smem_set_field(&dut.core.eng_cl_rec[0], base + SMEM_REC_ROW_LSB,
                           SMEM_REC_ROW_W, row);
            smem_set_field(&dut.core.eng_cl_rec[0],
                           base + SMEM_REC_VALID_BIT, 1, 1u);
        }
        dut.tick();
    }
    dut.core.eng_cl_en = 0;
    dut.core.eng_owned_q = 0;
    for (int i = 0; i < SMEM_ENG_REC_WORDS; i++) dut.core.eng_cl_rec[i] = 0;
    dut.tick();

    // The preload read back through the SIMT load path before anything else
    // runs: a stride-1 access spans BANKS banks at one row per LANE PHASE, so
    // one service cycle per phase retires every lane and two whole bank rows
    // are checked at once. A word past the end of the scratchpad reads zero
    // (spec §5.7's no-fault out-of-range read), which is what the last row's
    // upper phase sees. Without this a preload that silently wrote the wrong
    // rows would show up much later as an operand mismatch with no way to tell
    // the two apart.
    constexpr uint32_t SMEM_SIZE_WORDS = SMEM_ROWS * SMEM_BANKS;
    for (uint32_t row : {0u, 137u, SMEM_ROWS - 1}) {
        SimtAccess check;
        check.active_mask = 0xFFFFFFFFu;
        check.dest = 5;
        check.warp = 1;
        for (int i = 0; i < SMEM_LANES; i++) {
            const uint32_t word = row * SMEM_BANKS + static_cast<uint32_t>(i);
            check.lane_addr[static_cast<size_t>(i)] = word << 2;
            check.want_data[static_cast<size_t>(i)] =
                word < SMEM_SIZE_WORDS ? scratch_word(word) : 0u;
        }
        dut.core.fifo_push = 1;
        dut.drive_entry(check);
        dut.tick();
        dut.core.fifo_push = 0;
        for (int i = 0; i < SMEM_ENTRY_WORDS; i++) dut.core.fifo_entry[i] = 0;
        // The push edge above has already been ticked, so what remains is the
        // rest of the admission distance plus a fast load's own offset: the
        // result first reads high at pop + SMEM_WB_OFFSET and holds there
        // until the take.
        for (uint64_t i = 0; i < SMEM_PUSH_TO_POP + SMEM_WB_OFFSET - 1; i++) {
            dut.tick();
        }
        if (dut.core.wb_valid_q == 0) {
            census_line();
            return report_divergence(
                {0, 0, "preload readback wb_valid_q (row " +
                           std::to_string(row) + ")", "1", "0"});
        }
        for (int lane = 0; lane < SMEM_LANES; lane++) {
            const uint32_t got = static_cast<uint32_t>(dut.core.wb_data_q[lane]);
            if (got != check.want_data[static_cast<size_t>(lane)]) {
                census_line();
                return report_divergence(
                    {0, 0,
                     "preload readback row " + std::to_string(row) + " lane " +
                         std::to_string(lane),
                     hex(check.want_data[static_cast<size_t>(lane)]), hex(got)});
            }
        }
        dut.core.wb_take = 1;
        dut.tick();
        dut.core.wb_take = 0;
        dut.tick();
    }

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    uint64_t acquires_seen = 0;
    uint64_t requests_seen = 0;
    uint64_t releases_seen = 0;
    uint64_t completions_seen = 0;
    uint64_t status_cycles = 0;
    uint64_t accepts_committed = 0;
    uint64_t retires_committed = 0;
    uint64_t busy_cycles_seen = 0;
    uint64_t injected_pops = 0;
    uint64_t injected_takes = 0;
    uint64_t frozen_busy_cycles = 0;

    RegSample held = dut.sample_reg();

    for (; real < real_end; real++) {
        const bool freeze = timebase.frozen(real);
        const SimtAccess* access = schedule.at(real);

        // ---- the scratchpad-side registered expectations, in REAL cycles ----
        //
        // Stated on the clock the scratchpad runs on, because it is exempt from
        // the tensor half's freeze: a frozen cycle is a cycle here.
        {
            const bool queued = access != nullptr &&
                                real > access->push_real &&
                                real <= access->pop_real;
            const uint32_t want_size = queued ? 1u : 0u;
            if (held.fifo_size != want_size) {
                census_line();
                return report_divergence({real, logical, "fifo_size_q",
                                          std::to_string(want_size),
                                          std::to_string(held.fifo_size)});
            }
            if (held.fifo_full) {
                census_line();
                return report_divergence({real, logical, "fifo_full_q", "0",
                                          "1"});
            }
            // The BARRIER-release predicate is deliberately conservative: any
            // queued entry counts as not-quiescent, and only STORES can be
            // in flight here, so quiescence is exactly "the queue is empty".
            const bool want_quiescent = !queued;
            if (held.quiescent != want_quiescent) {
                census_line();
                return report_divergence({real, logical,
                                          "store_path_quiescent_q",
                                          want_quiescent ? "1" : "0",
                                          held.quiescent ? "1" : "0"});
            }
            if (held.eng_busy) {
                census_line();
                return report_divergence({real, logical, "eng_wr_port_busy_q",
                                          "0", "1"});
            }
            const bool want_busy = access != nullptr &&
                                   real >= access->busy_first_real &&
                                   real <= access->busy_last_real;
            if (held.port_busy != want_busy) {
                census_line();
                return report_divergence(
                    {real, logical,
                     std::string("smem_port_busy_q (") +
                         (access != nullptr ? access->purpose : "idle") + ")",
                     want_busy ? "1" : "0", held.port_busy ? "1" : "0"});
            }
            if (want_busy && freeze) frozen_busy_cycles++;
            const bool want_wb = access != nullptr && access->dest != 0 &&
                                 real >= access->wb_first_real &&
                                 real <= access->take_real;
            if (held.wb_valid != want_wb) {
                census_line();
                return report_divergence(
                    {real, logical,
                     std::string("wb_valid_q (") +
                         (access != nullptr ? access->purpose : "idle") + ")",
                     want_wb ? "1" : "0", held.wb_valid ? "1" : "0"});
            }
            if (want_wb) {
                if (held.wb_warp != access->warp ||
                    held.wb_dest != access->dest) {
                    census_line();
                    return report_divergence(
                        {real, logical, "writeback (warp/dest)",
                         std::to_string(access->warp) + "/" +
                             std::to_string(access->dest),
                         std::to_string(held.wb_warp) + "/" +
                             std::to_string(held.wb_dest)});
                }
                for (int lane = 0; lane < SMEM_LANES; lane++) {
                    const uint32_t got =
                        static_cast<uint32_t>(dut.core.wb_data_q[lane]);
                    const uint32_t want =
                        access->want_data[static_cast<size_t>(lane)];
                    if (got != want) {
                        census_line();
                        return report_divergence(
                            {real, logical,
                             "wb_data_q lane " + std::to_string(lane),
                             hex(want), hex(got)});
                    }
                }
            }
        }

        // ---- drive ----------------------------------------------------------
        const auto dispatch = dispatch_at.find(logical);
        const bool dispatch_now = dispatch != dispatch_at.end();
        dut.drive_dispatch(dispatch_now, dispatch_now ? dispatch->second : 0);
        rtl_replay::drive_stall(dut.core, freeze);

        const bool push_now = access != nullptr && real == access->push_real;
        dut.core.fifo_push = push_now ? 1 : 0;
        if (push_now) {
            dut.drive_entry(*access);
        } else {
            for (int i = 0; i < SMEM_ENTRY_WORDS; i++) dut.core.fifo_entry[i] = 0;
        }
        const bool take_now = access != nullptr && access->dest != 0 &&
                              real == access->take_real;
        dut.core.wb_take = take_now ? 1 : 0;
        if (take_now) injected_takes++;
        if (access != nullptr && real == access->pop_real) injected_pops++;

        dut.core.clk = 0;
        dut.core.eval();
        const CombSample comb = dut.sample_comb();

        // Applying inputs may not move a registered output before the edge:
        // every forward edge here is REGISTERED and every backward one
        // (`stall`, `wb_take`) is a pure-read consume.
        if (!dut.sample_reg().matches(held)) {
            census_line();
            return report_divergence(
                {real, logical, "registered output (moved before the edge)",
                 "held", "changed"});
        }

        if (!freeze) {
            // ---- the streamer's request level, record for record ------------
            const bool want_req = expect_request.count(logical) != 0;
            if (comb.req != want_req) {
                census_line();
                return report_divergence({real, logical, "smem_req",
                                          want_req ? "1" : "0",
                                          comb.req ? "1" : "0"});
            }
            if (want_req) requests_seen++;

            // ---- the grant handshake, now closed inside the DUT -------------
            const bool want_acq = expect_acquire.count(logical) != 0;
            if (comb.acquire != want_acq) {
                census_line();
                return report_divergence({real, logical, "smem_acquire",
                                          want_acq ? "1" : "0",
                                          comb.acquire ? "1" : "0"});
            }
            if (want_acq) acquires_seen++;
            // The release is the grant-clear edge: the streamer holds the port
            // and has stopped asking for it.
            const bool want_rel = expect_release.count(logical) != 0;
            const bool dut_rel = held.owned && !comb.req;
            if (dut_rel != want_rel) {
                census_line();
                return report_divergence({real, logical, "smem grant release",
                                          want_rel ? "1" : "0",
                                          dut_rel ? "1" : "0"});
            }
            if (want_rel) releases_seen++;
            const auto owned = owned_at.find(logical);
            if (owned != owned_at.end() && held.owned != owned->second) {
                census_line();
                return report_divergence({real, logical, "smem_owned_q",
                                          owned->second ? "1" : "0",
                                          held.owned ? "1" : "0"});
            }
            // The capture's delayed-acquisition cycles must be delayed for the
            // reason the capture says: a busy read port, produced here by real
            // SIMT traffic rather than driven in.
            if (busy_cycles.count(logical) != 0) {
                if (!held.port_busy) {
                    census_line();
                    return report_divergence(
                        {real, logical,
                         "smem_port_busy_q on a recorded delayed-acquire cycle",
                         "1", "0"});
                }
                busy_cycles_seen++;
            }

            // ---- the completion port, at the capture's cycle ----------------
            const auto want_comp = expect_comp.find(logical);
            const bool want_completion = want_comp != expect_comp.end();
            if (comb.comp_valid != want_completion) {
                census_line();
                return report_divergence({real, logical, "comp_valid",
                                          want_completion ? "1" : "0",
                                          comb.comp_valid ? "1" : "0"});
            }
            if (want_completion) {
                if (comb.comp_warp != want_comp->second.warp ||
                    comb.comp_op != want_comp->second.op) {
                    census_line();
                    return report_divergence(
                        {real, logical, "completion (warp/op)",
                         std::to_string(want_comp->second.warp) + "/" +
                             std::to_string(want_comp->second.op),
                         std::to_string(comb.comp_warp) + "/" +
                             std::to_string(comb.comp_op)});
                }
                completions_seen++;
            }

            // ---- the spec 4.3 parity status ---------------------------------
            const auto want_parity = expect_parity.find(logical);
            const bool want_status = want_parity != expect_parity.end();
            if (held.parity_valid != want_status) {
                census_line();
                return report_divergence({real, logical, "drain_parity_valid_q",
                                          want_status ? "1" : "0",
                                          held.parity_valid ? "1" : "0"});
            }
            if (want_status) {
                if (held.parity != want_parity->second) {
                    census_line();
                    return report_divergence({real, logical, "drain_parity_q",
                                              want_parity->second ? "1" : "0",
                                              held.parity ? "1" : "0"});
                }
                status_cycles++;
            }

            // ---- the spec 4.3 occupancy view --------------------------------
            const uint32_t depth = trace.config.tensor_fifo_depth;
            if (held.full != (held.size == depth)) {
                census_line();
                return report_divergence(
                    {real, logical, "full_q (must track size_q == depth)",
                     held.size == depth ? "1" : "0", held.full ? "1" : "0"});
            }
            if (held.full && dispatch_now) {
                census_line();
                return report_divergence(
                    {real, logical, "disp_valid_q while full_q", "0", "1"});
            }
            const uint32_t want_pushes =
                static_cast<uint32_t>(accepts_committed % kPushesModulus);
            if (held.pushes != want_pushes) {
                census_line();
                return report_divergence({real, logical, "pushes_q",
                                          std::to_string(want_pushes),
                                          std::to_string(held.pushes)});
            }
            const uint32_t want_size =
                static_cast<uint32_t>(accepts_committed - retires_committed);
            if (held.size != want_size) {
                census_line();
                return report_divergence({real, logical, "size_q",
                                          std::to_string(want_size),
                                          std::to_string(held.size)});
            }

            // No TMEMRD is presented until the readback drain, so the port
            // arbiter has nothing to deny.
            if (comb.rd_stall) {
                census_line();
                return report_divergence({real, logical, "rd_stall", "0", "1"});
            }
            if (dut.core.zero_busy_q != 0) {
                census_line();
                return report_divergence({real, logical, "zero_busy_q", "0",
                                          "1"});
            }
        }

        const RegSample before = held;
        dut.core.clk = 1;
        dut.core.eval();
        held = dut.sample_reg();

        if (freeze) {
            // The TENSOR half is frozen; the scratchpad is structurally exempt
            // and advances through the same edge, which is what the
            // scratchpad-side expectations above are stated in real cycles to
            // check.
            if (!held.tensor_matches(before)) {
                census_line();
                return report_divergence(
                    {real, logical,
                     "tensor registered outputs (frozen cycle must hold)",
                     "held", "changed"});
            }
            continue;
        }

        if (dispatch_now) accepts_committed++;
        if (comb.comp_valid) retires_committed++;
        logical++;
    }

    // A run that ended early would otherwise report a clean pass over a prefix.
    if (acquires_seen != expect_acquire.size() ||
        releases_seen != expect_release.size() ||
        requests_seen != expect_request.size() ||
        completions_seen != expect_comp.size() ||
        status_cycles != expect_parity.size()) {
        census_line();
        return report_divergence(
            {real, logical,
             "event counts (requests/acquires/releases/completions/status)",
             std::to_string(expect_request.size()) + "/" +
                 std::to_string(expect_acquire.size()) + "/" +
                 std::to_string(expect_release.size()) + "/" +
                 std::to_string(expect_comp.size()) + "/" +
                 std::to_string(expect_parity.size()),
             std::to_string(requests_seen) + "/" +
                 std::to_string(acquires_seen) + "/" +
                 std::to_string(releases_seen) + "/" +
                 std::to_string(completions_seen) + "/" +
                 std::to_string(status_cycles)});
    }
    if (busy_cycles_seen != busy_cycles.size()) {
        census_line();
        return report_divergence({real, logical, "delayed-acquire cycles held",
                                  std::to_string(busy_cycles.size()),
                                  std::to_string(busy_cycles_seen)});
    }
    const uint64_t want_takes = static_cast<uint64_t>(
        std::count_if(schedule.all().begin(), schedule.all().end(),
                      [](const SimtAccess& a) { return a.dest != 0; }));
    if (injected_pops != schedule.size() || injected_takes != want_takes) {
        census_line();
        return report_divergence(
            {real, logical, "injected access pops/takes",
             std::to_string(schedule.size()) + "/" +
                 std::to_string(want_takes),
             std::to_string(injected_pops) + "/" +
                 std::to_string(injected_takes)});
    }
    if (accepts_committed != driven.size()) {
        census_line();
        return report_divergence({real, logical, "ops dispatched",
                                  std::to_string(driven.size()),
                                  std::to_string(accepts_committed)});
    }

    // ---- end-of-trace readback drain ----------------------------------------
    // Quiesce first: an empty pipe makes "no write is in flight for this row"
    // trivially true, which is the TMEMRD driver contract.
    dut.drive_dispatch(false, 0);
    dut.idle_smem_inputs();
    rtl_replay::drive_stall(dut.core, false);
    for (int i = 0; i < static_cast<int>(kAccWritePipe) + kRdLatency + 4; i++) {
        dut.tick();
        real++;
        logical++;
    }

    // A handful of never-written rows ride along as controls: the drain must
    // read them back as zero, which is what makes "every touched row matches" a
    // statement about the cluster's writes rather than about the readback path.
    std::vector<uint32_t> readback(touched_rows.begin(), touched_rows.end());
    for (uint32_t row : {0u, 1u, TMEM_ROWS / 2, TMEM_ROWS - 1}) {
        if (touched_rows.count(row) == 0) readback.push_back(row);
    }

    for (uint32_t row : readback) {
        dut.core.rd_valid_q = 1;
        dut.core.rd_row_q = static_cast<uint16_t>(row & 0xFFFu);
        dut.core.clk = 0;
        dut.core.eval();
        if (dut.core.rd_stall != 0) {
            census_line();
            return report_divergence({real, logical, "rd_stall (quiesced drain)",
                                      "0", "1"});
        }
        dut.core.clk = 1;
        dut.core.eval();
        real++;
        logical++;

        // A grant at cycle L presents its row during L + kRdLatency. The edge
        // above already advanced to L+1, so kRdLatency-1 further ticks land
        // exactly on the presenting cycle.
        dut.core.rd_valid_q = 0;
        for (int i = 0; i < kRdLatency - 1; i++) {
            dut.tick();
            real++;
            logical++;
        }
        if (dut.core.rd_data_valid_q == 0) {
            census_line();
            return report_divergence(
                {real, logical,
                 "rd_data_valid_q (row " + std::to_string(row) + ")", "1", "0"});
        }
        Row32 got{};
        for (int c = 0; c < COLS; c++) got[c] = dut.core.rd_data_q[c];
        const Row32 want = reference.read_row(row);
        if (got != want) {
            census_line();
            return report_divergence(
                {real, logical, "tmem row " + std::to_string(row),
                 hex_row(want), hex_row(got)});
        }
    }

    census_line();
    std::cout << "REPLAY tensor_smem_cluster PASS trace=" << options.trace_path
              << " ops=" << driven.size()
              << " smem_read_records=" << read_records
              << " (bursts=" << burst_records << ") requests=" << requests_seen
              << " acquires=" << acquires_seen << " releases=" << releases_seen
              << " delayed_acquire_cycles=" << busy_cycles_seen
              << " injected_accesses=" << schedule.size()
              << " (windows=" << window_accesses << " probes=" << probe_accesses
              << ") frozen_smem_busy_cycles=" << frozen_busy_cycles
              << " completions=" << completions_seen
              << " parity_status_cycles=" << status_cycles
              << " tmem_rows_checked=" << readback.size()
              << " smem_rows_preloaded=" << SMEM_ROWS
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
