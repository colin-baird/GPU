// replay_lsu_mem_if — L2 workload trace replay for rtl/core/lsu_mem_cluster.sv
// (= lsu_mem_if + mem_bus_wrapper), driven from the MEMORY boundary capture
// (trace_and_perf_counters.md §4.6).
//
// DUT boundary driven:   the SM client face — `rd_req_*` from the capture's
//                        MEM_RD_REQ stream at the recorded cycles, `wr_req_*`
//                        from MEM_WR_REQ, `rd_resp_pop` at the recorded
//                        MEM_RD_RESP cycles, `wr_ack_pop` unconditionally
//                        (§5.3.3). The Avalon face is the shared slave model in
//                        FIXED mode at the calibrated delay.
// DUT boundary observed: the response-metadata head (valid / id / line_addr),
//                        the single-presentation fill data, the write-ack head,
//                        and `wr_req_stall`.
//
// THE CALIBRATION IS THE CAPTURE'S OWN. The BFM delay is derived from the
// trace's CONFIG line and nothing else: the schema pins an undeferred read at
// `resp.cycle - req.cycle == external_memory_latency_cycles + 1` (§4.6.5), and
// the composed RTL presents its metadata head 8 + D cycles after the request
// (the structural derivation is in lockstep_lsu_mem_if.cpp's header, and the
// lockstep's directed probe re-derives the 8 empirically), so
// D = (L + 1) - 8 and a workload's recorded response cycles become directly
// comparable RTL expectations. A capture from a backend whose spacing is
// data-dependent (`memory_backend=dramsim3`) has no such constant and is
// refused rather than replayed against an invented one.
//
// WHAT IS A HARD FAILURE, AND WHY THE TIMING IS NOT
//
// The three divergences lockstep_lsu_mem_if.cpp registers all come from one
// fact: `FixedLatencyMemory` models a latency and no port. It admits one
// request per cycle forever, never asserts a backward stall, and completes each
// request independently of every other, so a capture taken from it contains
// request and completion densities the RTL's single 256-bit Avalon port cannot
// physically sustain (one line per LINE_BEATS cycles of return bandwidth; one
// write burst per LINE_BEATS + 1 cycles of command bandwidth). Replaying such a
// capture against the RTL therefore MUST show completions arriving later than
// recorded wherever the workload was denser than the port — that is the port
// existing, not the transport misbehaving.
//
// So the replay splits the contract:
//
//   HARD (a divergence, exit nonzero):
//     - the metadata head at a recorded pop carries an id / line_addr other
//       than the record's, or the head streams out of the capture's order;
//     - the fill line the DUT presented for that id is not the slave model's
//       pattern for the popped address (the metadata/data split's usability
//       claim, checked exactly as the unit's directed TB checks it);
//     - a head valid EARLIER than the architectural floor `req + L + 1` — the
//       one direction bandwidth cannot explain;
//     - a write ack out of issue order, or an ack for a write never staged;
//     - an Avalon protocol violation at the bus face (the slave's monitor);
//     - transactions still outstanding when the replay ends.
//
//   CENSUSED (reported with numbers, not fatal):
//     - a metadata head valid LATER than the recorded pop cycle (D3: read
//       return bandwidth), with the count, the first cycle and the worst
//       lateness;
//     - `wr_req_stall` asserted on a cycle the capture staged a write (D2:
//       write command bandwidth) — the capture contains no MEM_REQ_STALL of its
//       own, because the sim's stall wire is never driven, so every stall seen
//       here is the RTL's port and is reported distinctly;
//     - a write ack EARLIER than its recorded cycle (D1: the RTL synthesizes the
//       ack at final-beat acceptance per §5.6.1 while the sim gives writes the
//       full latency), which is expected to be exactly D cycles early on an
//       uncontended write.
//
// Whether any of the three should be closed — the sim gaining a port-occupancy
// model, or the divergence being accepted flatly — is a REALIGNMENT-TIME USER
// DECISION. This replay's job is to make the numbers visible on every workload
// rather than to pick.
//
// THE MUTATION GATE. Two perturbations, both on the DRIVE side, both landing on
// checks that stay hard under the census above:
//   --mutate=operand-bit  flips one bit of one driven read's line address, so
//                         the metadata head and the fill line disagree with the
//                         record.
//   --mutate=beat-shift   swaps the line addresses of two consecutive driven
//                         reads, leaving their ids and cycles alone: an ordering
//                         error with correct values and correct timing, which
//                         only the id/address pairing can catch.
//   --mutate=write-swap   the same ordering error on the WRITE path: two
//                         consecutive driven writes exchange line addresses,
//                         leaving their cycles alone, so only the ack-to-issue
//                         -order pairing against the capture's MEM_WR_ACK
//                         stream can catch it. The two read arms cannot reach
//                         that check at all.
#include "Vlsu_mem_cluster.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "boundary_trace.h"
#include "replay_support.h"

#include <cstdint>
#include <deque>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace rtl_replay;
using rtl_tb::AvalonSlave;
using rtl_tb::FixedLatencyMode;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;

// The composed transport's structural depth from a staged request to its head:
// request-queue push, arbitration take, command presentation, the three beats
// after beat 0, reassembly, and the metadata push. lockstep_lsu_mem_if.cpp's
// directed probe measures it; here it is the calibration's other term.
using rtl_tb::kStructReadDepth;

struct Driven {
    uint64_t cycle = 0;      // recorded staging cycle
    uint32_t line_addr = 0;  // driven address (a mutation may perturb it)
    uint32_t record_addr = 0;  // the capture's address, always
    uint32_t id = 0;
    uint64_t resp_cycle = 0;  // recorded pop cycle
    uint64_t floor = 0;       // earliest legal head-valid cycle
};

struct Census {
    uint64_t reads = 0;
    uint64_t writes = 0;
    uint64_t lines_checked = 0;
    uint64_t acks = 0;
    // D3 — read return bandwidth.
    uint64_t late_responses = 0;
    uint64_t first_late_response = 0;
    uint64_t max_response_lateness = 0;
    uint64_t reads_held_cycles = 0;
    uint64_t max_outstanding_reads = 0;
    // D2 — write command bandwidth.
    uint64_t stall_cycles_with_write_pending = 0;
    uint64_t first_stall_cycle = 0;
    uint64_t max_write_hold = 0;
    // D1 — write-ack latency.
    uint64_t early_acks = 0;
    uint64_t exactly_d_early_acks = 0;
    uint64_t late_acks = 0;
};

class Dut {
public:
    Vlsu_mem_cluster core;
    AvalonSlave<Vlsu_mem_cluster> slave;

    explicit Dut(int delay) : slave(core, FixedLatencyMode{delay}) {
        idle();
        core.rd_resp_pop = 0;
        core.wr_ack_pop = 0;
        slave.quiesce_inputs();
        core.rst_n = 0;
        core.clk = 0;
        core.eval();
        for (int i = 0; i < 4; i++) {
            core.clk = 1;
            core.eval();
            core.clk = 0;
            core.eval();
        }
        core.rst_n = 1;
        core.eval();
    }

    void idle() {
        core.rd_req_valid_q = 0;
        core.rd_req_addr_q = 0;
        core.rd_req_id_q = 0;
        core.wr_req_valid_q = 0;
        core.wr_req_addr_q = 0;
        for (int w = 0; w < kLineWords; w++) core.wr_req_data_q[w] = 0;
    }

    void drive_read(uint32_t addr, uint32_t id) {
        core.rd_req_valid_q = 1;
        core.rd_req_addr_q = addr;
        core.rd_req_id_q = static_cast<uint8_t>(id);
    }

    // The write payload: address-keyed, like every generator in this tree. The
    // capture carries no data bytes (§4.6.5), and the write path has no
    // value-checking consumer, so what this must be is deterministic, not
    // meaningful.
    void drive_write(uint32_t addr) {
        core.wr_req_valid_q = 1;
        core.wr_req_addr_q = addr;
        for (int w = 0; w < kLineWords; w++) {
            uint32_t x = addr ^ (static_cast<uint32_t>(w) << 20);
            x ^= x >> 15;
            x *= 0x2545F491u;
            x ^= x >> 13;
            core.wr_req_data_q[w] = x;
        }
    }

    void edge() {
        core.clk = 1;
        core.eval();
        slave.post_edge();
        core.rd_resp_pop = 0;
        core.wr_ack_pop = 0;
        core.clk = 0;
        core.eval();
    }
};

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    ReplayOptions options;
    try {
        options = parse_replay_options(
            argc, argv,
            "replay_lsu_mem_if: drives a captured MEMORY boundary trace "
            "(trace_and_perf_counters.md 4.6) into rtl/core/lsu_mem_cluster.sv "
            "with the shared Avalon slave model in FIXED mode at the delay the "
            "capture's own CONFIG calibrates, checks every recorded completion "
            "against the metadata/ack heads, and censuses the port-bandwidth "
            "divergences the fixed backend does not model.");
    } catch (const std::exception& error) {
        std::cerr << "replay_lsu_mem_if: " << error.what() << "\n";
        return 2;
    }

    MemoryBoundaryTrace trace;
    try {
        trace = parse_memory_boundary_trace(options.trace_path);
    } catch (const std::exception& error) {
        std::cerr << "replay_lsu_mem_if: " << error.what() << "\n";
        return 2;
    }

    if (trace.config.memory_backend != "fixed") {
        std::cerr << "replay_lsu_mem_if: this replay calibrates its bus model "
                     "from the capture's single latency constant, which only "
                     "memory_backend=fixed has (got '"
                  << trace.config.memory_backend << "')\n";
        return 2;
    }
    const uint64_t latency = trace.config.external_memory_latency_cycles;
    const uint64_t completion_offset = trace.config.completion_offset();
    if (completion_offset <= kStructReadDepth) {
        std::cerr << "replay_lsu_mem_if: external_memory_latency_cycles="
                  << latency
                  << " is shorter than the transport's own structural depth ("
                  << kStructReadDepth
                  << "); no bus delay can make the two latencies equal\n";
        return 2;
    }
    const int delay = static_cast<int>(completion_offset - kStructReadDepth);

    // ---- the driven request schedule ---------------------------------------
    std::vector<Driven> reads;
    reads.reserve(trace.read_requests.size());
    {
        // Response cycles pair with requests by the schema's rule:
        // first-unmatched-request-with-this-id (the parser has already checked
        // that the pairing is consistent).
        std::map<uint32_t, std::deque<size_t>> pending;  // id -> read indexes
        std::vector<size_t> resp_of_read(trace.read_requests.size(), 0);
        std::vector<bool> has_resp(trace.read_requests.size(), false);
        for (size_t i = 0; i < trace.read_requests.size(); i++) {
            pending[trace.read_requests[i].id].push_back(i);
        }
        for (size_t r = 0; r < trace.read_responses.size(); r++) {
            auto& queue = pending[trace.read_responses[r].id];
            if (queue.empty()) continue;
            resp_of_read[queue.front()] = r;
            has_resp[queue.front()] = true;
            queue.pop_front();
        }
        for (size_t i = 0; i < trace.read_requests.size(); i++) {
            // A request with no response was still in flight when the capture
            // ended; replaying it would leave the transport with an
            // unretireable transaction, so it is dropped exactly as the tensor
            // replays drop an OP_ACCEPT with no COMPLETION.
            if (!has_resp[i]) continue;
            Driven driven;
            driven.cycle = trace.read_requests[i].cycle;
            driven.line_addr = trace.read_requests[i].line_addr;
            driven.record_addr = driven.line_addr;
            driven.id = trace.read_requests[i].id;
            driven.resp_cycle = trace.read_responses[resp_of_read[i]].cycle;
            driven.floor = driven.cycle + completion_offset;
            reads.push_back(driven);
        }
    }
    if (options.max_records != 0 && reads.size() > options.max_records) {
        reads.resize(static_cast<size_t>(options.max_records));
    }
    if (reads.empty()) {
        std::cerr << "replay_lsu_mem_if: the capture contains no completed read "
                     "requests\n";
        return 2;
    }

    // ---- mutations ----------------------------------------------------------
    if (options.mutation == Mutation::OPERAND_BIT) {
        // The low bit above the line offset: still a legal line address, and a
        // different one.
        const uint32_t line_bit = trace.config.cache_line_size_bytes;
        reads[reads.size() / 2].line_addr ^= line_bit;
    }
    if (options.mutation == Mutation::BEAT_SHIFT) {
        bool swapped = false;
        for (size_t i = 1; i < reads.size(); i++) {
            if (reads[i].line_addr == reads[i - 1].line_addr) continue;
            std::swap(reads[i].line_addr, reads[i - 1].line_addr);
            swapped = true;
            break;
        }
        if (!swapped) {
            std::cerr << "replay_lsu_mem_if: --mutate=beat-shift found no two "
                         "consecutive reads at different addresses\n";
            return 2;
        }
    }

    // Writes are driven in recorded order, held whenever `wr_req_stall` refuses
    // them (the client contract). Their acks are drained unconditionally, which
    // is §5.3.3's deadlock rule and what keeps the ack queue at occupancy one.
    std::deque<MemRequestRecord> writes(trace.write_requests.begin(),
                                        trace.write_requests.end());
    if (options.mutation == Mutation::WRITE_SWAP) {
        bool swapped = false;
        for (size_t i = 1; i < writes.size(); i++) {
            if (writes[i].line_addr == writes[i - 1].line_addr) continue;
            std::swap(writes[i].line_addr, writes[i - 1].line_addr);
            swapped = true;
            break;
        }
        if (!swapped) {
            std::cerr << "replay_lsu_mem_if: --mutate=write-swap found no two "
                         "consecutive writes at different addresses\n";
            return 2;
        }
    }
    std::deque<MemCompletionRecord> expected_acks(trace.write_acks.begin(),
                                                  trace.write_acks.end());

    // ---- run ----------------------------------------------------------------
    Dut dut(delay);
    Census census;
    std::map<uint32_t, std::vector<uint32_t>> captured;  // fill lines by id
    std::deque<Driven> outstanding;                      // in issue order
    std::vector<bool> id_live(trace.config.max_read_ids(), false);
    std::deque<uint32_t> issued_writes;                  // addrs, in issue order
    size_t next_read = 0;
    uint64_t pending_write_since = 0;
    bool write_pending = false;

    const uint64_t last_event =
        expected_acks.empty()
            ? reads.back().resp_cycle
            : (expected_acks.back().cycle > reads.back().resp_cycle
                   ? expected_acks.back().cycle
                   : reads.back().resp_cycle);
    const uint64_t end_cycle =
        last_event + reads.size() * (kBeats + 1) +
        writes.size() * (kBeats + 2) + 16 * latency + 512;

    const auto divergence = [&](uint64_t cycle, const std::string& signal,
                                const std::string& expected,
                                const std::string& got) {
        return Divergence{cycle, cycle, signal, expected, got};
    };

    for (uint64_t cycle = trace.anchor_real; cycle < end_cycle; cycle++) {
        dut.slave.drive();
        dut.core.eval();

        const bool resp_valid = dut.core.rd_resp_valid_q != 0;
        const uint32_t resp_id = dut.core.rd_resp_id_q;
        const uint32_t resp_addr = dut.core.rd_resp_addr_q;
        const bool ack_valid = dut.core.wr_ack_valid_q != 0;
        const uint32_t ack_addr = dut.core.wr_ack_addr_q;
        const bool stall = dut.core.wr_req_stall != 0;

        // ---- the head, against the record it must carry ---------------------
        bool pop_resp = false;
        if (!outstanding.empty()) {
            const Driven& head = outstanding.front();
            if (resp_valid && resp_id == head.id && resp_addr == head.line_addr &&
                cycle < head.floor) {
                return report_divergence(divergence(
                    cycle, "response head earlier than the architectural floor",
                    ">= " + std::to_string(head.floor), std::to_string(cycle)));
            }
            if (cycle >= head.resp_cycle) {
                if (resp_valid) {
                    // Against the RECORD, not against what was driven: a
                    // mutation perturbs the drive, and a replay that compared
                    // the head with the perturbed request would agree with it.
                    if (resp_id != head.id || resp_addr != head.record_addr) {
                        return report_divergence(divergence(
                            cycle, "response head (id:addr)",
                            std::to_string(head.id) + ":" +
                                std::to_string(head.record_addr),
                            std::to_string(resp_id) + ":" +
                                std::to_string(resp_addr)));
                    }
                    pop_resp = true;
                    // D3, per response: the pop cycle against the capture's.
                    // Measured at the pop rather than at the recorded cycle
                    // because once the port is behind, every later response is
                    // behind too and its recorded cycle has already gone by.
                    if (cycle > head.resp_cycle) {
                        const uint64_t lateness = cycle - head.resp_cycle;
                        if (census.late_responses == 0) {
                            census.first_late_response = cycle;
                        }
                        census.late_responses++;
                        if (lateness > census.max_response_lateness) {
                            census.max_response_lateness = lateness;
                        }
                    }
                }
            }
        }

        // ---- this cycle's stimulus ------------------------------------------
        dut.idle();
        if (next_read < reads.size() && reads[next_read].cycle <= cycle) {
            // Read acceptance has no backward wire, so the ONLY thing that can
            // hold a read back is the client's own id: spec §5.3.4 makes ids
            // unique among CONCURRENTLY OUTSTANDING requests, and an L1 whose
            // MSHR is still waiting cannot re-issue it. Driving it anyway would
            // push the transport past MAX_READ_IDS in flight, which its queues
            // are sized to exactly and which its `push while full` prohibition
            // makes undefined -- so a replay that ignored this would be
            // measuring an overflowed FIFO, not the transport.
            //
            // Against a fixed-backend capture the hold is REACHED, not
            // theoretical: the sim retires one line per cycle and the port
            // retires one per LINE_BEATS, so a dense workload's ids come back
            // slower here than they did there. It is the same D3 divergence,
            // seen on the request side, and it is censused as such.
            Driven driven = reads[next_read];
            if (id_live[driven.id]) {
                census.reads_held_cycles++;
            } else {
                driven.floor = cycle + completion_offset;
                id_live[driven.id] = true;
                dut.drive_read(driven.line_addr, driven.id);
                outstanding.push_back(driven);
                if (outstanding.size() > census.max_outstanding_reads) {
                    census.max_outstanding_reads = outstanding.size();
                }
                census.reads++;
                next_read++;
            }
        }
        if (!writes.empty()) {
            if (!write_pending) {
                if (writes.front().cycle <= cycle) {
                    write_pending = true;
                    pending_write_since = cycle;
                }
            }
            if (write_pending) {
                if (stall) {
                    census.stall_cycles_with_write_pending++;
                    if (census.first_stall_cycle == 0) {
                        census.first_stall_cycle = cycle;
                    }
                } else {
                    const uint64_t held = cycle - pending_write_since;
                    if (held > census.max_write_hold) {
                        census.max_write_hold = held;
                    }
                    dut.drive_write(writes.front().line_addr);
                    issued_writes.push_back(writes.front().line_addr);
                    writes.pop_front();
                    write_pending = false;
                    census.writes++;
                }
            }
        }

        dut.core.rd_resp_pop = pop_resp ? 1 : 0;
        dut.core.wr_ack_pop = ack_valid ? 1 : 0;
        dut.core.eval();

        dut.slave.observe();
        if (!dut.slave.error.empty()) {
            return report_divergence(
                divergence(cycle, "avalon monitor", "clean", dut.slave.error));
        }

        // Single-presentation fill data: capture it or lose it.
        if (dut.core.fill_data_valid_q) {
            const uint32_t id = dut.core.fill_data_id_q;
            if (captured.count(id) != 0) {
                return report_divergence(divergence(
                    cycle, "fill data presented for an id already holding one",
                    "0", "1"));
            }
            std::vector<uint32_t> line(static_cast<size_t>(kLineWords));
            for (int w = 0; w < kLineWords; w++) {
                line[static_cast<size_t>(w)] = dut.core.fill_data_q[w];
            }
            captured.emplace(id, std::move(line));
        }

        if (pop_resp) {
            const auto line = captured.find(resp_id);
            if (line == captured.end() ||
                line->second != rtl_tb::expected_line(resp_addr)) {
                return report_divergence(divergence(
                    cycle, "fill line for the popped metadata head",
                    "the slave's pattern for " + std::to_string(resp_addr),
                    line == captured.end() ? "<not presented>"
                                           : "a different line"));
            }
            captured.erase(resp_id);
            id_live[outstanding.front().id] = false;
            outstanding.pop_front();
            census.lines_checked++;
        }

        if (ack_valid) {
            if (issued_writes.empty() || issued_writes.front() != ack_addr) {
                return report_divergence(divergence(
                    cycle, "write-ack order",
                    issued_writes.empty() ? "<none outstanding>"
                                          : std::to_string(issued_writes.front()),
                    std::to_string(ack_addr)));
            }
            if (expected_acks.empty() ||
                expected_acks.front().line_addr != ack_addr) {
                return report_divergence(divergence(
                    cycle, "write ack against the capture's MEM_WR_ACK stream",
                    expected_acks.empty()
                        ? "<no more recorded acks>"
                        : std::to_string(expected_acks.front().line_addr),
                    std::to_string(ack_addr)));
            }
            const uint64_t recorded = expected_acks.front().cycle;
            if (cycle < recorded) {
                census.early_acks++;
                if (recorded - cycle == static_cast<uint64_t>(delay)) {
                    census.exactly_d_early_acks++;
                }
            } else if (cycle > recorded) {
                census.late_acks++;
            }
            issued_writes.pop_front();
            expected_acks.pop_front();
            census.acks++;
        }

        dut.edge();

        if (next_read == reads.size() && outstanding.empty() && writes.empty() &&
            !write_pending && issued_writes.empty()) {
            break;
        }
    }

    if (!outstanding.empty() || !issued_writes.empty() || !writes.empty() ||
        !expected_acks.empty()) {
        return report_divergence(divergence(
            end_cycle, "transactions outstanding at end of replay", "0",
            std::to_string(outstanding.size() + issued_writes.size() +
                           writes.size() + expected_acks.size())));
    }
    if (!captured.empty()) {
        return report_divergence(divergence(
            end_cycle, "uncollected fill lines at end of replay", "0",
            std::to_string(captured.size())));
    }

    std::cout << "REPLAY lsu_mem_if PASS trace=" << options.trace_path
              << " backend=" << trace.config.memory_backend
              << " latency=" << latency << " bfm_delay=" << delay
              << " reads=" << census.reads << " writes=" << census.writes
              << " fill_lines_checked=" << census.lines_checked
              << " acks=" << census.acks << "\n";
    std::cout << "CENSUS lsu_mem_if trace=" << options.trace_path
              << " trace_req_stalls=" << trace.request_stalls.size()
              << " D3_late_responses=" << census.late_responses
              << " D3_first_late_cycle=" << census.first_late_response
              << " D3_max_lateness=" << census.max_response_lateness
              << " D3_read_held_cycles=" << census.reads_held_cycles
              << " max_outstanding_reads=" << census.max_outstanding_reads
              << " D2_stall_cycles_with_write_pending="
              << census.stall_cycles_with_write_pending
              << " D2_first_stall_cycle=" << census.first_stall_cycle
              << " D2_max_write_hold=" << census.max_write_hold
              << " D1_early_acks=" << census.early_acks
              << " D1_early_by_exactly_" << delay << "="
              << census.exactly_d_early_acks
              << " D1_late_acks=" << census.late_acks << "\n";
    return 0;
}
