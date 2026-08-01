// replay_tensor_cluster — L2 workload trace replay for
// rtl/core/tensor_core_cluster.sv, driven at the cluster's OUTER EDGES ONLY.
//
// DUT boundary driven:   the DISPATCH PORT (disp_valid_q / disp_cmd_q) from the
//                        capture's OP_ACCEPT stream at its own logical cycles,
//                        the SCRATCHPAD RETURN BUS (smem_rd_data_q) from the
//                        seeded operand generator keyed on the address the
//                        cluster itself presented the cycle before, the
//                        committed read-port-busy status reconstructed from the
//                        capture's own ownership stream, the TMEMRD REQUEST
//                        PORT (readback drain only), and the capture's STALL
//                        stream re-injected on the freeze pin.
// DUT boundary observed: the whole scratchpad side (smem_req, smem_acquire,
//                        smem_owned_q, smem_rd_en, smem_rd_addr) against the
//                        capture's SMEM_EVENT stream; the completion port
//                        (comp_valid / comp_warp / comp_op) against the
//                        capture's COMPLETION stream; the spec §4.3 parity
//                        status against the capture's TMEM_WRITE stream; the
//                        §4.3 occupancy view (full_q / size_q / pushes_q); and
//                        the final TMEM image, read back row by row through the
//                        cluster's own TMEMRD port.
//
// WHAT THE CLUSTER SCOPE ADDS OVER THE SIX PER-UNIT ROUNDS. Every stream
// compared here was compared at some sub-unit's boundary already — but there it
// was compared against stimulus RECONSTRUCTED from the capture. The stage round
// was handed `str_take` at the capture's own start cycles; the sequencer round
// was handed a residency schedule; the drain round was handed a descriptor
// stream with a CHOSEN residual commit lead; the array and TMEM rounds were
// handed beats. Here nothing internal is supplied: the only things crossing the
// boundary are op arrivals, scratchpad bytes and the freeze. Every internal
// handoff — arrival head to admit, admit to start gate, start to beat run, beat
// run to array, array and drain walk meeting at the TMEM port — is the
// cluster's own, so this is the first round in which the SCHEDULE ITSELF, not a
// slice of it, is the thing under test.
//
// THE TWO BOUNDARY OFFSETS, AND WHY ONLY ONE IS A DISAGREEMENT.
//
//   * kAccWritePipe (= TMEM_RMW_PIPE). Nothing driven or observed here sits on
//     the accumulate port, but the §4.3 parity status does: it describes the
//     accumulate READ two cycles ahead, and the capture records the cycle a
//     TMEM write is PRESENTED, which is R cycles after that read. Deriving the
//     status cycles as `write.cycle - R - 2` is a change of observation point
//     across a documented pipeline, not a timing claim of its own.
//
//   * kMoveCompletionShift (= 1). This one IS a disagreement, and it is
//     deliberate: tensor_drain.sv's header records it under "THE MOVE WRITE
//     PATH, AND A PHYSICAL-CONSTRAINT DIVERGENCE (+1 CYCLE)". tensor_mem's
//     overwrite port is depth 1, so a write present at C would have to be
//     driven at C-1, and neither move class can be — a TMEMLD's burst return
//     only lands at C, and a TMEMZ with a zero residual commit lead is first
//     heard of at C. The cluster therefore presents a move's row write at C+1
//     and fires its completion there, where the timing model that produced this
//     capture puts both at C. The shim below is that one cycle, carried as its
//     own named constant exactly as replay_tensor_drain carries it, so that
//     removing it (--mutate=no-move-shift) is a one-line experiment and a
//     registered mutation gate rather than an archaeology exercise.
//
//     The shim moves the COMPLETION PULSE and nothing else. A move's successor
//     chains on the sequencer's completion, not on the drain's retirement, so
//     D2 shifts no start cycle and no accumulate window.
//
//   * kArrayInStage (= 1), divergence D3 (tensor_array.sv, "THE BEAT-BUS INPUT
//     REGISTER"). One flop stage on each operand bus at the array's edge, so a
//     tile completes at S+55 where the model puts it at S+54. Unlike D2 this
//     one is NOT a constant offset against the capture, and the difference
//     matters: the orchestrator's ops CHAIN, so a completion-chained op inherits
//     its predecessor's whole accumulated offset and a tile adds another term on
//     top, while a cadence-chained tile run inherits nothing. replay_schedule.h
//     carries the propagation and the measured corpus behaviour; every
//     expectation here that derives from a completion — the completion port, and
//     the §4.3 parity status through each tile's accumulate window — is taken
//     from op.rtl_completion_cycle rather than from the capture's own cycle.
//
// WHAT D3 COSTS THIS REPLAY, STATED PLAINLY. The SCRATCHPAD side is still
// compared against the capture's own cycles, and on a capture whose ops chain it
// no longer matches: a staging fill is slot-limited behind a tile stream, so a
// shifted tile start drags the fill behind it. That offset is not computable
// from the capture — recovering it would mean re-implementing tensor_stage's
// slot scheduler in the harness, which would leave the harness agreeing with
// itself rather than with the DUT. The read ADDRESS sequence is untouched by D3
// (measured: identical, read for read, on every shipped capture), so what is
// lost is the cycle claim alone, and only on the fill path. The exact-cycle
// scratchpad claim still stands at unit scope in replay_tensor_stage, which
// drives its own start cycles and is therefore D3-blind. Restoring it here needs
// the corpus re-captured from a model carrying the input stage — a sim change,
// deliberately not made here (rtl/CLAUDE.md rule 1: an intentional cycle-level
// deviation is a user decision).
//
// WHAT THE CAPTURE DOES NOT RECORD, AND HOW IT IS RECONSTRUCTED.
//   * `smem_port_busy_q` is a SharedMemoryUnit output; the trace has no field
//     for it. It is inverted out of the capture's own handshake exactly as
//     replay_tensor_stage does it: on a cycle the streamer requested the port,
//     did not already hold it, and did not acquire it, the port was busy. That
//     makes the ACQUIRE comparison a CONSISTENCY check rather than an
//     independent one — and it is reported as such — while GRANT_REQUEST,
//     RELEASE and every READ address stay fully independent expectations.
//     The census is printed on the PASS line: two of the three shipped captures
//     (matmul, gpt2) produce a busy census of ZERO, so for those the driven
//     input is identically low and the reconstruction assumes nothing; the
//     attention capture does not, and there the input is genuinely load-bearing.
//   * Operand BYTES: the timing model moves none. They come from the same
//     address-keyed generator the other replays use, applied to the address the
//     CLUSTER presents, so the bytes the array multiplies and the tile the
//     oracle expects are the same function of the same address.
//
// TRUNCATION IS REFUSED. A capture slice that resolves only a PREFIX of its
// arrivals cannot be replayed at this boundary: the staging fill for op N+1
// starts while op N is still streaming, so the scratchpad read stream inside the
// window belongs partly to ops the replay would not have dispatched. Rather
// than compare a fill stream against arrivals it was never given,
// --max-records is rejected outright.
#include "Vtensor_core_cluster.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"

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

namespace {

using namespace rtl_replay;

// Mirrors tensor_pkg's record field widths and TMEM geometry.
constexpr uint32_t WARP_MAX = 8;
constexpr uint32_t ROW_LIMIT = 1u << 12;
constexpr uint32_t ADDR_LIMIT = 1u << 15;
constexpr uint32_t TMEM_ROWS = 512;
constexpr int COLS = static_cast<int>(gpu_sim::TMEM_BANKS);
constexpr unsigned DIM = gpu_sim::TENSOR_ARRAY_DIM;

// tensor_pkg::TMEM_RMW_PIPE. The capture records a PRESENTED write; the
// accumulate read whose parity the §4.3 status publishes is R cycles earlier.
constexpr uint64_t kAccWritePipe = 3;

// Spec §4.3's issue-to-execute distance: the status published during T
// describes the accumulate read of T + 2.
constexpr uint64_t kParityLookahead = 2;

// tensor_mem's TMEMRD grant-to-data depth (spec §7.1): a request accepted at L
// presents its row during L + 2.
constexpr int kRdLatency = 2;

// The §4.3 occupancy counter's width: tensor_cmd_fe's pushes_q is
// $clog2(DEPTH+1)+1 bits and free-running, so it WRAPS.
constexpr uint64_t kPushesModulus = 1ull << 9;

// ===========================================================================
// THE DOCUMENTED DIVERGENCE, AS AN EXPLICIT SHIM.
//
// tensor_drain.sv's header, "THE MOVE WRITE PATH, AND A PHYSICAL-CONSTRAINT
// DIVERGENCE (+1 CYCLE)": a move's TMEM write is PRESENTED at C + 1 and its
// completion fires there, where the timing model that produced this capture
// puts both at C. Every move COMPLETION record is therefore compared one cycle
// later than the capture states it. Setting the shim to zero
// (--mutate=no-move-shift) restores the timing model's cycle and MUST fail,
// which is what pins the divergence as a known quantity rather than letting it
// drift.
// ===========================================================================
uint64_t g_move_completion_shift = 1;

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

// The COMBINATIONAL group, sampled at the low clock phase — the phase it is
// presented during. Reading any of it after the rising edge would read it
// against the state that edge produced, i.e. one cycle early.
struct CombSample {
    bool req = false;
    bool acquire = false;
    bool rd_en = false;
    uint32_t rd_addr = 0;
    bool comp_valid = false;
    uint32_t comp_warp = 0;
    uint32_t comp_op = 0;
    bool rd_stall = false;
};

// The REGISTERED group as it stood after the previous edge: what it carries
// during this cycle, and what a frozen cycle must leave alone.
struct RegSample {
    bool owned = false;
    bool parity_valid = false;
    bool parity = false;
    bool full = false;
    uint32_t size = 0;
    uint32_t pushes = 0;

    bool matches(const RegSample& other) const {
        return owned == other.owned && parity_valid == other.parity_valid &&
               full == other.full && size == other.size &&
               pushes == other.pushes &&
               (!parity_valid || parity == other.parity);
    }
};

struct Dut {
    Vtensor_core_cluster core;

    void drive_dispatch(bool valid, uint64_t cmd) {
        core.disp_valid_q = valid ? 1 : 0;
        core.disp_cmd_q = cmd;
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
        c.comp_valid = core.comp_valid != 0;
        c.comp_warp = static_cast<uint32_t>(core.comp_warp);
        c.comp_op = static_cast<uint32_t>(core.comp_op);
        c.rd_stall = core.rd_stall != 0;
        return c;
    }

    RegSample sample_reg() const {
        RegSample s;
        s.owned = core.smem_owned_q != 0;
        s.parity_valid = core.drain_parity_valid_q != 0;
        s.parity = core.drain_parity_q != 0;
        s.full = core.full_q != 0;
        s.size = static_cast<uint32_t>(core.size_q);
        s.pushes = static_cast<uint32_t>(core.pushes_q);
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

    // --mutate=no-move-shift is this replay's own gate and is not one of the
    // shared perturbations, so it is stripped before the common parser sees it.
    bool drop_move_shift = false;
    std::vector<char*> forwarded;
    forwarded.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mutate=no-move-shift") == 0) {
            drop_move_shift = true;
            continue;
        }
        forwarded.push_back(argv[i]);
    }

    ReplayOptions options;
    BoundaryTrace trace;
    std::vector<ReplayOp> ops;
    try {
        options = parse_replay_options(
            static_cast<int>(forwarded.size()), forwarded.data(),
            "replay_tensor_cluster: dispatches a captured TENSOR workload "
            "trace's op stream into rtl/core/tensor_core_cluster.sv at the "
            "cluster's outer edges, serves its scratchpad reads from the seeded "
            "operand generator, and requires its whole SMEM stream, its "
            "completion stream, its spec 4.3 parity status and its final TMEM "
            "image to reproduce the capture and the functional oracle exactly. "
            "Adds --mutate=no-move-shift, which removes the documented move "
            "completion shim and must fail.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_cluster: " << error.what() << "\n";
        return 2;
    }

    if (drop_move_shift) g_move_completion_shift = 0;

    if (options.max_records != 0) {
        std::cerr << "replay_tensor_cluster: --max-records cannot be honored at "
                     "this boundary -- a staging fill for op N+1 starts while op "
                     "N is still streaming, so a truncated op list would compare "
                     "a scratchpad read stream against arrivals the replay never "
                     "dispatched\n";
        return 2;
    }
    if (ops.empty()) {
        std::cerr << "replay_tensor_cluster: this trace resolves no completed "
                     "op, so there is nothing to dispatch into the cluster\n";
        return 2;
    }
    if (ops.size() != trace.op_accepts.size()) {
        std::cerr << "replay_tensor_cluster: the capture ends with "
                  << (trace.op_accepts.size() - ops.size())
                  << " op(s) still in flight; their fills are inside the "
                     "window but their schedules are not observable, so the "
                     "SMEM stream cannot be compared\n";
        return 2;
    }
    if (trace.config.array_dim != DIM ||
        trace.config.rmw_pipeline_depth != kAccWritePipe) {
        std::cerr << "replay_tensor_cluster: the capture's geometry does not fit "
                     "the built DUT\n";
        return 2;
    }
    const unsigned banks = trace.config.shared_mem_banks;
    const uint32_t row_bytes = trace.config.row_bytes();
    if (banks == 0 || banks > 32 || row_bytes == 0 || row_bytes > 128) {
        std::cerr << "replay_tensor_cluster: the capture's bank geometry does "
                     "not fit the built DUT\n";
        return 2;
    }

    // ---- the dispatch stream ------------------------------------------------
    std::vector<Driven> driven;
    driven.reserve(ops.size());
    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const OpAcceptRecord& accept = trace.op_accepts[i];
        if (accept.cycle < trace.anchor_logical) {
            std::cerr << "replay_tensor_cluster: an accept precedes the trace "
                         "anchor -- the capture begins mid-op\n";
            return 2;
        }
        if (op.warp >= WARP_MAX || op.effective_row >= ROW_LIMIT ||
            op.a_base >= ADDR_LIMIT || op.b_base >= ADDR_LIMIT) {
            std::cerr << "replay_tensor_cluster: OP_ACCEPT " << i
                      << " carries a field wider than the RTL record\n";
            return 2;
        }
        if (i != 0 && accept.cycle <= driven.back().cycle) {
            std::cerr << "replay_tensor_cluster: two OP_ACCEPT records share "
                         "cycle " << accept.cycle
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
    //
    // Every arrival is dispatched, so every fill the capture recorded is one
    // this replay's cluster runs: the READ stream is compared in full, with no
    // window cut and nothing inferred about which op a read belongs to.
    std::set<uint64_t> expect_request;
    std::set<uint64_t> expect_acquire;
    std::set<uint64_t> expect_release;
    std::map<uint64_t, uint32_t> expect_read;  // logical cycle -> byte address
    std::set<uint64_t> expect_burst_read;
    for (const SmemEventRecord& record : trace.smem_events) {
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
                    std::cerr << "replay_tensor_cluster: two READ records share "
                                 "cycle " << record.cycle << "\n";
                    return 2;
                }
                if (record.tmemld_burst) expect_burst_read.insert(record.cycle);
                break;
        }
    }
    if (expect_read.empty()) {
        std::cerr << "replay_tensor_cluster: the capture records no scratchpad "
                     "read, so the operand path would not be exercised\n";
        return 2;
    }

    // The ownership the capture describes, and the unreadable smem_port_busy_q
    // inverted out of it: owned on (acquire, release].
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
    // The streamer wanted the port, did not hold it, and did not get it: the
    // only reading of the capture under which its ACQUIRE stream is the one the
    // row-21(a) grant rule produces.
    std::set<uint64_t> port_busy;
    for (uint64_t cycle : expect_request) {
        const auto owned = owned_at.find(cycle);
        const bool held = owned != owned_at.end() && owned->second;
        if (!held && expect_acquire.count(cycle) == 0) port_busy.insert(cycle);
    }

    // ---- the completion stream, through both divergences --------------------
    //
    // D3 first: op.rtl_completion_cycle is the capture's own completion walked
    // through the input-stage term along this op's chain (replay_schedule.h).
    // D2 second, and only for a move: its completion PULSE fires one cycle
    // after the sequencer's completion, because tensor_mem's overwrite port is
    // depth 1. The two are applied separately and counted separately so that
    // neither can absorb a drift in the other.
    std::map<uint64_t, ExpectComp> expect_comp;
    uint64_t shifted_completions = 0;
    uint64_t max_rtl_shift = 0;
    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const uint64_t cycle =
            op.type == TraceOpType::TMMA
                ? op.rtl_completion_cycle
                : op.rtl_completion_cycle + g_move_completion_shift;
        if (op.type != TraceOpType::TMMA) ++shifted_completions;
        max_rtl_shift = std::max(max_rtl_shift, op.rtl_shift);
        ExpectComp expect;
        expect.warp = op.warp;
        expect.op = op_code(op.type);
        if (!expect_comp.emplace(cycle, expect).second) {
            std::cerr << "replay_tensor_cluster: two completions want cycle "
                      << cycle
                      << " -- the completion port carries at most one per "
                         "cycle (spec 4.6.1's serialization rule)\n";
            return 2;
        }
    }

    // ---- the spec 4.3 parity status, from the capture's write window --------
    //
    // The status published during T describes the accumulate READ of T + 2, and
    // that read is R cycles ahead of the write the capture records. Every
    // captured accumulate row is inside the 12-bit port (build_replay_ops
    // refuses any that are not), so the row's own low bit is the true sweep
    // parity here.
    //
    // The window is taken from the CLUSTER's completion cycle, not the
    // capture's: a tile's DIM presented writes end on its completion, so a tile
    // whose completion D3 moved moves its whole accumulate window -- and its
    // whole parity-status run -- with it. The rows are the capture's untouched;
    // D3 shifts cycles, never addresses.
    std::map<uint64_t, bool> expect_parity;
    for (const ReplayOp& op : ops) {
        if (op.type != TraceOpType::TMMA) continue;
        for (uint64_t k = 0; k < DIM; k++) {
            const uint64_t write = op.rtl_completion_cycle - (DIM - 1) + k;
            const uint32_t row = op.effective_row + static_cast<uint32_t>(k);
            if (write < kAccWritePipe + kParityLookahead) continue;
            const uint64_t status = write - kAccWritePipe - kParityLookahead;
            if (!expect_parity.emplace(status, (row & 1u) != 0).second) {
                std::cerr << "replay_tensor_cluster: two accumulate reads want "
                             "parity-status cycle " << status << "\n";
                return 2;
            }
        }
    }

    // ---- the functional oracle for the final TMEM image ---------------------
    //
    // Fed in the timing model's own presented-write order. The move shim moves
    // a move's write one cycle later but cannot re-order anything: a TMMA ahead
    // of a move presented its last accumulate write at C-1 and a TMMA behind one
    // presents its first S+39 later (tensor_drain.sv's header), so the shifted
    // write still lands strictly between the same neighbours.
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
    // Both are applied to the DRIVE side only, after the expectations are fixed,
    // so a correct DUT must report a divergence. (--mutate=no-move-shift is the
    // exception by design: it perturbs the EXPECTATION, because what it tests is
    // that the documented divergence is real.)
    //
    // OPERAND_BIT corrupts the SCRATCHPAD BYTES one weight tile is served,
    // leaving every address and every cycle alone. Nothing but the final TMEM
    // image can see it — the SMEM stream, the completion stream and the parity
    // status are all pure timing — so this gate is what proves the readback
    // drain is a live check rather than decoration. The target is chosen so the
    // corruption SURVIVES: a tile with at least one in-range accumulate row that
    // no later move overwrites. (A later accumulate cannot mask it — accumulate
    // adds, so a perturbed addend stays perturbed.)
    uint32_t corrupt_tile_base = 0;
    uint32_t corrupt_tile_bytes = 0;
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
            corrupt_tile_base = it->b_base - (it->b_base % row_bytes);
            corrupt_tile_bytes = DIM * DIM;
            break;
        }
        if (corrupt_tile_bytes == 0) {
            std::cerr << "replay_tensor_cluster: --mutate=operand-bit needs a "
                         "tile with an in-range accumulate row that is not "
                         "overwritten afterwards; this trace has none\n";
            return 2;
        }
    } else if (options.mutation == Mutation::BEAT_SHIFT) {
        // Every arrival one cycle late, identities untouched. The first op's
        // fill is arrival-limited by construction — the cluster was idle before
        // it — so its grant request, its whole address stream and everything
        // chained on it move by a cycle against the capture. Successors are
        // pushed only as far as keeping the stream strictly increasing requires.
        driven[0].cycle += 1;
        for (size_t i = 1; i < driven.size(); i++) {
            driven[i].cycle = std::max(driven[i].cycle, driven[i - 1].cycle + 1);
        }
    }

    const auto corrupt_hit = [&](uint32_t address) {
        return corrupt_tile_bytes != 0 && address >= corrupt_tile_base &&
               address < corrupt_tile_base + corrupt_tile_bytes;
    };

    // ---- run -----------------------------------------------------------------
    std::map<uint64_t, uint64_t> dispatch_at;
    for (const Driven& entry : driven) dispatch_at[entry.cycle] = entry.packed;

    uint64_t last_logical = 0;
    for (const auto& entry : expect_comp) last_logical = std::max(last_logical, entry.first);
    for (const auto& entry : expect_read) last_logical = std::max(last_logical, entry.first);
    for (uint64_t cycle : expect_release) last_logical = std::max(last_logical, cycle);
    for (const Driven& entry : driven) last_logical = std::max(last_logical, entry.cycle);
    last_logical += 8;

    ReplayTimeBase timebase(trace.anchor_real, trace.anchor_logical,
                            trace.stalls);
    const uint64_t real_end = timebase.real_end_for(last_logical);

    // A scratchpad-side divergence on a capture whose ops chain has one likely
    // cause and it is not the cluster: the staging fill is slot-limited behind a
    // tile stream, so a tile whose START D3 moved moves the fill behind it too.
    // The completion side is propagated exactly (replay_schedule.h) but the fill
    // side cannot be, short of re-implementing tensor_stage's slot scheduler
    // inside this harness -- which would leave the harness agreeing with itself.
    // Saying so at the point of failure keeps the finding from being re-derived.
    const auto smem_drift_note = [&]() {
        if (max_rtl_shift == 0) return;
        std::cout << "NOTE tensor_cluster the scratchpad stream diverged on a "
                     "capture whose propagated D3 offset reaches "
                  << max_rtl_shift
                  << " cycles. The read ADDRESS sequence is unaffected by D3 -- "
                     "only the cycles are -- so this is the fill schedule "
                     "following a shifted tile start, not a wrong address. "
                     "Restoring an exact cycle comparison here needs the capture "
                     "re-taken from a model carrying tensor_array.sv's input "
                     "stage; it is not a shim this harness can compute.\n";
    };

    const auto shim_line = [&]() {
        std::cout << "SHIM tensor_cluster move_completion_shift="
                  << g_move_completion_shift
                  << " (tensor_drain.sv header: a move's TMEM write is presented"
                     " at C+1 and its completion fires there, where the timing"
                     " model puts both at C) shifted_completions="
                  << shifted_completions
                  << " array_in_stage=" << kArrayInStage
                  << " (tensor_array.sv D3: propagated per op along the"
                     " ordering chain, never added flat)"
                  << " max_propagated_d3_shift=" << max_rtl_shift
                  << " reconstructed_port_busy_cycles=" << port_busy.size()
                  << "\n";
    };

    Dut dut;
    dut.core.rst_n = 0;
    dut.core.stall = 0;
    dut.core.rd_valid_q = 0;
    dut.core.rd_row_q = 0;
    dut.core.zero_start = 0;
    dut.core.smem_port_busy_q = 0;
    dut.drive_dispatch(false, 0);
    std::array<uint8_t, 128> pending_row{};
    dut.drive_row(pending_row, banks);
    dut.tick();
    dut.tick();
    dut.core.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    uint64_t reads_seen = 0;
    uint64_t bursts_seen = 0;
    uint64_t acquires_seen = 0;
    uint64_t requests_seen = 0;
    uint64_t releases_seen = 0;
    uint64_t completions_seen = 0;
    uint64_t status_cycles = 0;
    uint64_t accepts_committed = 0;
    uint64_t retires_committed = 0;

    RegSample held = dut.sample_reg();

    for (; real < real_end; real++) {
        const bool freeze = timebase.frozen(real);

        const auto dispatch = dispatch_at.find(logical);
        const bool dispatch_now = dispatch != dispatch_at.end();
        dut.drive_dispatch(dispatch_now, dispatch_now ? dispatch->second : 0);
        dut.core.smem_port_busy_q = port_busy.count(logical) != 0 ? 1 : 0;
        dut.drive_row(pending_row, banks);
        dut.core.stall = freeze ? 1 : 0;

        dut.core.clk = 0;
        dut.core.eval();
        const CombSample comb = dut.sample_comb();

        // Applying inputs may not move a registered output before the edge: the
        // dispatch port is REGISTERED forward and `stall` is COMBINATIONAL
        // backward.
        if (!dut.sample_reg().matches(held)) {
            shim_line();
            return report_divergence(
                {real, logical, "registered output (moved before the edge)",
                 "held", "changed"});
        }

        if (!freeze) {
            // ---- the scratchpad side, record for record ---------------------
            const bool want_req = expect_request.count(logical) != 0;
            if (comb.req != want_req) {
                smem_drift_note();
                shim_line();
                return report_divergence({real, logical, "smem_req",
                                          want_req ? "1" : "0",
                                          comb.req ? "1" : "0"});
            }
            if (want_req) requests_seen++;
            const bool want_acq = expect_acquire.count(logical) != 0;
            if (comb.acquire != want_acq) {
                smem_drift_note();
                shim_line();
                return report_divergence({real, logical, "smem_acquire",
                                          want_acq ? "1" : "0",
                                          comb.acquire ? "1" : "0"});
            }
            if (want_acq) acquires_seen++;
            if (expect_release.count(logical) != 0) releases_seen++;
            const auto owned = owned_at.find(logical);
            if (owned != owned_at.end() && held.owned != owned->second) {
                smem_drift_note();
                shim_line();
                return report_divergence({real, logical, "smem_owned_q",
                                          owned->second ? "1" : "0",
                                          held.owned ? "1" : "0"});
            }
            const auto read = expect_read.find(logical);
            const bool want_read = read != expect_read.end();
            if (comb.rd_en != want_read) {
                smem_drift_note();
                shim_line();
                return report_divergence({real, logical, "smem_rd_en",
                                          want_read ? "1" : "0",
                                          comb.rd_en ? "1" : "0"});
            }
            if (want_read) {
                if (comb.rd_addr != read->second) {
                    smem_drift_note();
                    shim_line();
                    return report_divergence({real, logical, "smem_rd_addr",
                                              hex(read->second),
                                              hex(comb.rd_addr)});
                }
                reads_seen++;
            }

            // ---- the completion port, at the capture's cycle plus the shim --
            const auto want_comp = expect_comp.find(logical);
            const bool want_completion = want_comp != expect_comp.end();
            if (comb.comp_valid != want_completion) {
                shim_line();
                return report_divergence({real, logical, "comp_valid",
                                          want_completion ? "1" : "0",
                                          comb.comp_valid ? "1" : "0"});
            }
            if (want_completion) {
                if (comb.comp_warp != want_comp->second.warp ||
                    comb.comp_op != want_comp->second.op) {
                    shim_line();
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
                shim_line();
                return report_divergence({real, logical, "drain_parity_valid_q",
                                          want_status ? "1" : "0",
                                          held.parity_valid ? "1" : "0"});
            }
            if (want_status) {
                if (held.parity != want_parity->second) {
                    shim_line();
                    return report_divergence({real, logical, "drain_parity_q",
                                              want_parity->second ? "1" : "0",
                                              held.parity ? "1" : "0"});
                }
                status_cycles++;
            }

            // ---- the spec 4.3 occupancy view --------------------------------
            // full_q is size_q's structural companion (tensor_cmd_fe's header):
            // the queue reaching its capacity is what the scheduler's gate reads
            // to stop issuing, and the gpt2 capture genuinely gets there. What
            // must never happen is a DISPATCH on a full cycle -- that is the
            // port's one producer-side illegality, and the capture's own arrival
            // stream is the proof the gate held.
            const uint32_t depth = trace.config.tensor_fifo_depth;
            if (held.full != (held.size == depth)) {
                shim_line();
                return report_divergence(
                    {real, logical, "full_q (must track size_q == depth)",
                     held.size == depth ? "1" : "0", held.full ? "1" : "0"});
            }
            if (held.full && dispatch_now) {
                shim_line();
                return report_divergence(
                    {real, logical, "disp_valid_q while full_q", "0", "1"});
            }
            const uint32_t want_pushes =
                static_cast<uint32_t>(accepts_committed % kPushesModulus);
            if (held.pushes != want_pushes) {
                shim_line();
                return report_divergence({real, logical, "pushes_q",
                                          std::to_string(want_pushes),
                                          std::to_string(held.pushes)});
            }
            const uint32_t want_size =
                static_cast<uint32_t>(accepts_committed - retires_committed);
            if (held.size != want_size) {
                shim_line();
                return report_divergence({real, logical, "size_q",
                                          std::to_string(want_size),
                                          std::to_string(held.size)});
            }

            // No TMEMRD is presented until the readback drain, so the port
            // arbiter has nothing to deny.
            if (comb.rd_stall) {
                shim_line();
                return report_divergence({real, logical, "rd_stall", "0", "1"});
            }
            if (dut.core.zero_busy_q != 0) {
                shim_line();
                return report_divergence({real, logical, "zero_busy_q", "0", "1"});
            }
        }

        dut.core.clk = 1;
        dut.core.eval();
        const RegSample now = dut.sample_reg();

        if (freeze) {
            if (!now.matches(held)) {
                shim_line();
                return report_divergence(
                    {real, logical,
                     "registered outputs (frozen cycle must hold)", "held",
                     "changed"});
            }
            continue;
        }

        // The scratchpad answers one cycle later, from the address-keyed
        // generator: the bytes the cluster's array multiplies and the tile the
        // oracle expects are the same function of the same address.
        if (comb.rd_en) {
            const uint32_t address = comb.rd_addr;
            const bool corrupt = corrupt_hit(address);
            for (unsigned i = 0; i < row_bytes; i++) {
                const uint8_t byte = generated_byte(options.seed, address + i);
                pending_row[i] = corrupt ? static_cast<uint8_t>(byte ^ 1u) : byte;
            }
            if (expect_burst_read.count(logical) != 0) bursts_seen++;
        }

        if (dispatch_now) accepts_committed++;
        if (comb.comp_valid) retires_committed++;

        held = now;
        logical++;
    }

    // A run that ended early would otherwise report a clean pass over a prefix.
    if (reads_seen != expect_read.size() ||
        acquires_seen != expect_acquire.size() ||
        completions_seen != expect_comp.size() ||
        status_cycles != expect_parity.size()) {
        shim_line();
        return report_divergence(
            {real, logical,
             "event counts (reads/acquires/completions/status cycles)",
             std::to_string(expect_read.size()) + "/" +
                 std::to_string(expect_acquire.size()) + "/" +
                 std::to_string(expect_comp.size()) + "/" +
                 std::to_string(expect_parity.size()),
             std::to_string(reads_seen) + "/" + std::to_string(acquires_seen) +
                 "/" + std::to_string(completions_seen) + "/" +
                 std::to_string(status_cycles)});
    }
    if (accepts_committed != driven.size()) {
        shim_line();
        return report_divergence({real, logical, "ops dispatched",
                                  std::to_string(driven.size()),
                                  std::to_string(accepts_committed)});
    }
    if (bursts_seen != expect_burst_read.size()) {
        shim_line();
        return report_divergence({real, logical, "TMEMLD burst read count",
                                  std::to_string(expect_burst_read.size()),
                                  std::to_string(bursts_seen)});
    }

    // ---- end-of-trace readback drain ----------------------------------------
    // Quiesce first: an empty pipe makes "no write is in flight for this row"
    // trivially true, which is the TMEMRD driver contract.
    dut.drive_dispatch(false, 0);
    dut.core.smem_port_busy_q = 0;
    dut.core.stall = 0;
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
            shim_line();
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
            shim_line();
            return report_divergence(
                {real, logical,
                 "rd_data_valid_q (row " + std::to_string(row) + ")", "1", "0"});
        }
        Row32 got{};
        for (int c = 0; c < COLS; c++) got[c] = dut.core.rd_data_q[c];
        const Row32 want = reference.read_row(row);
        if (got != want) {
            shim_line();
            return report_divergence(
                {real, logical, "tmem row " + std::to_string(row),
                 hex_row(want), hex_row(got)});
        }
    }

    shim_line();
    std::cout << "REPLAY tensor_cluster PASS trace=" << options.trace_path
              << " ops=" << driven.size() << " smem_reads=" << reads_seen
              << " (bursts=" << bursts_seen << ") requests=" << requests_seen
              << " acquires=" << acquires_seen << " releases=" << releases_seen
              << " completions=" << completions_seen
              << " parity_status_cycles=" << status_cycles
              << " tmem_rows_checked=" << readback.size()
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
