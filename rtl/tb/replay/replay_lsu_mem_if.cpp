// replay_lsu_mem_if — L2 workload trace replay for rtl/core/lsu_mem_cluster.sv
// (= lsu_mem_if + mem_bus_wrapper), driven from the MEMORY boundary capture
// (trace_and_perf_counters.md §4.6).
//
// DUT boundary driven:   the SM client face — `rd_req_*` from the capture's
//                        MEM_RD_REQ stream at the recorded cycles, `wr_req_*`
//                        from MEM_WR_REQ, `rd_resp_pop` at the recorded
//                        MEM_RD_RESP cycles. The Avalon face is the shared
//                        slave model in FIXED mode at the calibrated delay,
//                        which is what EXPANDS each line-granular record into
//                        the LINE_BEATS beats the port actually moves (§5.6.1's
//                        in-order returns): the capture has no beat concept
//                        because the timing model has no bus.
// DUT boundary observed: the response-metadata head (valid / id / line_addr),
//                        the per-beat fill presentations, the write bursts at
//                        the Avalon face, and `wr_req_stall`.
//
// TWO CAPTURE FIELDS HAVE NO RTL COUNTERPART, and are handled explicitly rather
// than approximated:
//
//   * MEM_WR_ACK. The record remains in the schema and in the sim — the timing
//     model still has a write-completion channel — but the RTL synthesizes no
//     write response at all (§5.6.1 posts writes; §5.3.1 keeps no per-write
//     accounting under write-around), so there is no wire to compare it
//     against. The ack-order arm is therefore DELETED, and the write path's
//     "no loss, no duplication, in order" claim is made where a posted write IS
//     observable: the sequence of accepted write BURSTS at the Avalon face,
//     compared against the capture's own MEM_WR_REQ order.
//   * MEM_WR_REQ CARRIES NO BYTE ENABLES. The schema records a line address and
//     nothing else (§4.6.5), because the timing model is data-free, so this
//     replay drives a CONSTANT FULL MASK on `wr_req_be_q`. Masked records are
//     the directed suite's and the wrapper SVA's business, where the Avalon
//     slave model is the reference.
//
// THE CALIBRATION IS THE CAPTURE'S OWN. The BFM delay is derived from the
// trace's CONFIG line and nothing else: the schema pins an undeferred read at
// `resp.cycle - req.cycle == external_memory_latency_cycles + 1` (§4.6.5), and
// the composed RTL presents its metadata head 9 + D cycles after the request
// (the structural derivation is in lockstep_lsu_mem_if.cpp's header, and the
// lockstep's directed probe re-derives the 9 empirically — one of those cycles
// is the read-ordering screen's WARM-UP, since the verdict is registered), so
// D = (L + 1) - 9 and a workload's recorded response cycles become directly
// comparable RTL expectations. The capture cannot predict the warm-up: the sim
// applies its screen combinationally and upstream of this boundary, so a
// recorded read submits one cycle earlier there than here. The calibration
// absorbs the constant part; what it cannot absorb shows up in the census. A capture from a backend whose spacing is
// data-dependent (`memory_backend=dramsim3`) has no such constant and is
// refused rather than replayed against an invented one.
//
// WHAT IS A HARD FAILURE, AND WHY THE TIMING IS NOT
//
// The divergences lockstep_lsu_mem_if.cpp registers come from one fact:
// `FixedLatencyMemory` models a latency and no port. It admits one request per
// cycle forever, never asserts a backward stall, and completes each request
// independently of every other, so a capture taken from it contains request and
// completion densities the RTL's single 256-bit Avalon port cannot physically
// sustain (one line per LINE_BEATS cycles of return bandwidth; one write burst
// per LINE_BEATS + 1 cycles of command bandwidth). Replaying such a capture
// against the RTL therefore MUST show completions arriving later than recorded
// wherever the workload was denser than the port — that is the port existing,
// not the transport misbehaving.
//
// A THIRD, NEWER CONTRIBUTOR TO THE SAME COLUMN: the read-ordering screen
// (§5.3.2, §5.4) lives in `lsu_mem_if` in RTL and in `L1Cache` in the sim, so a
// capture's read of a line the transport is still buffering a write for is
// submitted here later than the sim submitted it. The sim's own screen holds
// the COMMAND (`READ_SCREENED`) and so never records such a request at this
// boundary at all; what the RTL adds is a delay the capture cannot predict. It
// is censused with the rest of the lateness rather than being called a bug.
//
// So the replay splits the contract:
//
//   HARD (a divergence, exit nonzero):
//     - the metadata head at a recorded pop carries an id / line_addr other
//       than the record's, or the head streams out of the capture's order;
//     - the fill line assembled from that id's beats is not the slave model's
//       pattern for the popped address (the metadata/data split's usability
//       claim, checked exactly as the unit's directed TB checks it), or its
//       beats arrive out of index order;
//     - a head valid EARLIER than the architectural floor `req + L + 1` — the
//       one direction bandwidth cannot explain;
//     - a write burst at the bus out of the capture's issue order, or a burst
//       for a write never staged;
//     - an Avalon protocol violation at the bus face (the slave's monitor);
//     - transactions still outstanding when the replay ends.
//
//   CENSUSED (reported with numbers, not fatal):
//     - a metadata head valid LATER than the recorded pop cycle (D3: read
//       return bandwidth, plus the screen), with the count, the first cycle and
//       the worst lateness;
//     - `wr_req_stall` asserted on a cycle the capture staged a write (D2:
//       write command bandwidth) — the capture contains no MEM_REQ_STALL of its
//       own, because the sim's stall wire is never driven, so every stall seen
//       here is the RTL's port and is reported distinctly.
//
// Whether any of these should be closed — the sim gaining a port-occupancy
// model, or the divergence being accepted flatly — is a REALIGNMENT-TIME USER
// DECISION. This replay's job is to make the numbers visible on every workload
// rather than to pick.
//
// THE MUTATION GATE. Three perturbations, all on the DRIVE side, all landing on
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
//                         leaving their cycles alone, so only the bus-face
//                         burst order checked against the capture's MEM_WR_REQ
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
using rtl_tb::kAvlWords;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;

// The composed transport's structural depth from a staged request to its head:
// request-queue push, the screen's warm-up cycle, arbitration take, command
// presentation, the three beats after beat 0, the last beat's presentation,
// and the metadata push.
// lockstep_lsu_mem_if.cpp's directed probe measures it; here it is the
// calibration's other term.
using rtl_tb::kStructReadDepth;

struct Driven {
    uint64_t cycle = 0;      // recorded staging cycle
    uint32_t line_addr = 0;  // driven BYTE address (a mutation may perturb it)
    uint32_t record_addr = 0;  // the capture's BYTE address, always
    uint32_t id = 0;
    uint64_t resp_cycle = 0;  // recorded pop cycle
    uint64_t floor = 0;       // earliest legal head-valid cycle
};

struct Census {
    uint64_t reads = 0;
    uint64_t writes = 0;
    uint64_t lines_checked = 0;
    uint64_t bursts = 0;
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
};

class Dut {
public:
    Vlsu_mem_cluster core;
    AvalonSlave<Vlsu_mem_cluster> slave;

    explicit Dut(int delay) : slave(core, FixedLatencyMode{delay}) {
        idle();
        core.rd_resp_pop = 0;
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
        for (int b = 0; b < kBeats; b++) core.wr_req_be_q[b] = 0;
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
        // A CONSTANT FULL MASK: MEM_WR_REQ has no byte-enable field (§4.6.5),
        // so there is nothing in the capture to reproduce here.
        for (int b = 0; b < kBeats; b++) core.wr_req_be_q[b] = 0xFFFFFFFFu;
    }

    void edge() {
        core.clk = 1;
        core.eval();
        slave.post_edge();
        core.rd_resp_pop = 0;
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

    // THE CAPTURE'S `line_addr` IS A LINE INDEX, THE RTL'S PORT TAKES A BYTE
    // ADDRESS. The sim's `get_line_addr()` is `addr / line_size` and the schema
    // records that quotient (§4.6.4), while every address on this DUT's client
    // face is a LINE_BYTES-aligned byte address — a by-construction legality
    // both module headers state, and one the transport now relies on: a write's
    // command address is reassembled from the line field with the offset bits
    // zeroed, so an unaligned drive would silently truncate.
    const uint32_t line_bytes = trace.config.cache_line_size_bytes;
    const auto byte_addr = [line_bytes](uint32_t line_index) {
        return line_index * line_bytes;
    };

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
            driven.line_addr = byte_addr(trace.read_requests[i].line_addr);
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
        reads[reads.size() / 2].line_addr ^= line_bytes;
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
    // them (the client contract). A posted write has no completion to wait for,
    // so what retires one here is its BURST reaching the bus.
    std::deque<MemRequestRecord> writes(trace.write_requests.begin(),
                                        trace.write_requests.end());
    // The capture's own write order, kept UNPERTURBED beside the driven stream:
    // a mutation moves the drive, and a replay that compared the bus against
    // what it drove would agree with the mutation.
    std::deque<uint32_t> recorded_writes;
    for (const MemRequestRecord& record : trace.write_requests) {
        recorded_writes.push_back(byte_addr(record.line_addr));
    }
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

    // ---- run ----------------------------------------------------------------
    Dut dut(delay);
    Census census;
    std::map<uint32_t, std::vector<uint32_t>> assembling;  // beats in progress
    std::map<uint32_t, int> beats_seen;
    std::map<uint32_t, std::vector<uint32_t>> captured;  // whole lines by id
    std::deque<Driven> outstanding;                      // in issue order
    std::vector<bool> id_live(trace.config.max_read_ids(), false);
    size_t next_read = 0;
    size_t seen_beats = 0;       // accepted Avalon beats already accounted for
    uint32_t wr_burst_beat = 0;  // position inside the burst being accepted
    uint64_t pending_write_since = 0;
    bool write_pending = false;

    const uint64_t last_event =
        writes.empty()
            ? reads.back().resp_cycle
            : (writes.back().cycle > reads.back().resp_cycle
                   ? writes.back().cycle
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
                    dut.drive_write(byte_addr(writes.front().line_addr));
                    writes.pop_front();
                    write_pending = false;
                    census.writes++;
                }
            }
        }

        dut.core.rd_resp_pop = pop_resp ? 1 : 0;
        dut.core.eval();

        dut.slave.observe();
        if (!dut.slave.error.empty()) {
            return report_divergence(
                divergence(cycle, "avalon monitor", "clean", dut.slave.error));
        }

        // THE WRITE PATH RETIRES AT THE BUS, because with no ack channel that
        // is the only place a posted write is observable: every burst's FIRST
        // accepted beat must name the oldest write the CAPTURE recorded, which
        // is no-loss, no-duplication and in-order in one check.
        for (; seen_beats < dut.slave.accepted.size(); seen_beats++) {
            const auto& beat = dut.slave.accepted[seen_beats];
            if (beat.is_read) continue;
            if (wr_burst_beat == 0) {
                if (recorded_writes.empty() ||
                    recorded_writes.front() != beat.addr) {
                    return report_divergence(divergence(
                        cycle, "write burst order at the bus",
                        recorded_writes.empty()
                            ? "<no more recorded writes>"
                            : std::to_string(recorded_writes.front()),
                        std::to_string(beat.addr)));
                }
                recorded_writes.pop_front();
                census.bursts++;
            }
            wr_burst_beat = (wr_burst_beat + 1) % static_cast<uint32_t>(kBeats);
        }

        // Single-presentation fill BEATS: capture them or lose them, in
        // ascending index order under one id (§5.6.1 carried through).
        if (dut.core.fill_beat_valid_q) {
            const uint32_t id = dut.core.fill_beat_id_q;
            const uint32_t idx = dut.core.fill_beat_idx_q;
            if (captured.count(id) != 0) {
                return report_divergence(divergence(
                    cycle, "fill beat for an id whose line is complete", "0",
                    "1"));
            }
            if (static_cast<int>(idx) != beats_seen[id]) {
                return report_divergence(divergence(
                    cycle, "fill beat index", std::to_string(beats_seen[id]),
                    std::to_string(idx)));
            }
            std::vector<uint32_t>& line = assembling[id];
            if (line.empty()) line.resize(static_cast<size_t>(kLineWords));
            for (int w = 0; w < kAvlWords; w++) {
                line[static_cast<size_t>(static_cast<int>(idx) * kAvlWords + w)]
                    = dut.core.fill_beat_data_q[w];
            }
            beats_seen[id]++;
            if (beats_seen[id] == kBeats) {
                captured.emplace(id, line);
                assembling.erase(id);
                beats_seen[id] = 0;
            }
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

        dut.edge();

        if (next_read == reads.size() && outstanding.empty() && writes.empty() &&
            !write_pending && recorded_writes.empty() && wr_burst_beat == 0) {
            break;
        }
    }

    if (!outstanding.empty() || !recorded_writes.empty() || !writes.empty()) {
        return report_divergence(divergence(
            end_cycle, "transactions outstanding at end of replay", "0",
            std::to_string(outstanding.size() + recorded_writes.size() +
                           writes.size())));
    }
    if (!captured.empty() || !assembling.empty()) {
        return report_divergence(divergence(
            end_cycle, "uncollected fill beats at end of replay", "0",
            std::to_string(captured.size() + assembling.size())));
    }

    std::cout << "REPLAY lsu_mem_if PASS trace=" << options.trace_path
              << " backend=" << trace.config.memory_backend
              << " latency=" << latency << " bfm_delay=" << delay
              << " reads=" << census.reads << " writes=" << census.writes
              << " fill_lines_checked=" << census.lines_checked
              << " write_bursts=" << census.bursts << "\n";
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
              << " excluded=write_ack_stream,write_byte_enables\n";
    return 0;
}
