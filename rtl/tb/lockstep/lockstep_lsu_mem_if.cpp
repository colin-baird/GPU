// lockstep_lsu_mem_if — random lockstep cosim for rtl/core/lsu_mem_cluster.sv
// (= lsu_mem_if + mem_bus_wrapper) against the sim's `FixedLatencyMemory`
// object (ladder rung L3, rtl/CLAUDE.md), plus the directed calibration and
// write-bandwidth probes that pin this boundary's cycle constants at its own
// edges.
//
// REFERENCE: THE SIM'S `FixedLatencyMemory` OBJECT ITSELF, stepped one cycle at
// a time through the same {consumer pops → producer stages → evaluate →
// commit} order `TimingModel::tick()` steps it in, with the response and
// write-ack `RegFifo`s the timing model owns held here instead. That is the
// object `lsu_mem_if.sv`'s header names as its counterpart, mapping accessor for
// accessor, so the comparison carries "the RTL transport is the timing model's
// transport" rather than merely "the RTL transport is legal".
//
// THE DATA-FREE SURFACE IS WHAT IS COMPARED. `MemoryResponse` carries no line
// payload — the timing model is tag-only — so the compared signals are the
// response-metadata head (valid / id / line_addr), the write-ack head (valid /
// line_addr) and the backward `wr_req_stall`. The line payload has no reference
// on the sim side at all, so it is checked against the ONE reference it does
// have: the Avalon slave model's address-keyed pattern, captured by id off the
// single-presentation fill channel and verified at the metadata pop, exactly as
// the unit's directed TB does it.
//
// NO `stall` PIN, AND THEREFORE NO `LockstepHarness`. Every other L3 in this
// tree is built on `LockstepHarness`, whose whole time model is the global
// writeback-stall freeze. This boundary has no such wire on either side: the
// memory ordering unit is structurally exempt from the freeze (the L1 and the
// backend commit ungated — trace_and_perf_counters.md §4.6.1), and
// `lsu_mem_cluster` has no `stall` port to drive. Rather than invent a freeze
// neither implementation has, this TB runs its own cycle loop and reuses the
// harness's VOCABULARY — `SignalValue`, `Sample`, `Divergence`,
// `report_divergence`, the shared command line — so a divergence here reads
// exactly like a divergence anywhere else in the tree.
//
// ---------------------------------------------------------------------
// CALIBRATION: WHY THE BFM DELAY IS (L + 1) - 8
//
// The sim's fixed backend has ONE latency constant, L
// (`external_memory_latency_cycles`), and no bus below it. The RTL has a
// structural pipe AND a bus, so the two are only comparable once the BFM's own
// delay is chosen to make the composed latencies equal. Counting the RTL's
// structural depth from the modules, with cycle 0 the cycle the client presents
// `rd_req_valid_q`:
//
//   0 -> 1  request queue push, show-ahead head visible                    (+1)
//   1 -> 2  arbitration take, command register loaded                      (+1)
//   2 -> 3  mem_bus_wrapper IDLE -> MBW_READ, avl_read presented           (+1)
//   3       command ACCEPTED (fixed mode never asserts waitrequest)
//   3 -> 3+D  the BFM's own delay: beat 0 lands D cycles after acceptance
//   +3      beats 1..3, back to back                                       (+3)
//   +1      final beat -> resp_valid_q (reassembly register)               (+1)
//   +1      resp_valid_q -> response-metadata head                         (+1)
//
// so the metadata head is valid during cycle N + D with N = 8, and the probe
// below re-derives N empirically by running one lone read at D = 1.
//
// The sim's own arithmetic: a request staged in cycle C is committed at the end
// of C and admitted at C+1, completes L cycles of countdown later, and the
// consumer — reading committed state — sees the head during C + L + 1. That is
// the same "+1" the capture schema pins (trace_and_perf_counters.md §4.6.5:
// `resp.cycle - req.cycle == external_memory_latency_cycles + 1`).
//
// Equating them gives D = (L + 1) - N = L - 7, which is 10 at the default
// L = 17. Reads then match CYCLE FOR CYCLE, with no shim anywhere.
//
// ---------------------------------------------------------------------
// THE THREE MEASURED DIVERGENCES (registered, asserted by shape, NOT hidden)
//
// Every one of them has the same root: `FixedLatencyMemory` models a latency and
// nothing else — no port, no bus, no bandwidth — while the RTL is a real
// 256-bit Avalon port. Which of the three is worth closing, and in which
// direction (the sim gains an occupancy model, or the divergence is accepted
// flatly), is a REALIGNMENT-TIME USER DECISION and is deliberately not taken
// here. Until it is taken, this TB measures all three and asserts their shape,
// so a change in any of them fails the gate.
//
//   D1 — WRITE-ACK LATENCY. The RTL synthesizes the ack at the write burst's
//        final-beat ACCEPTANCE (spec §5.6.1's adopted rule; the ack is what
//        releases the L1's write-through set pin, and same-port ordering makes
//        it safe there), so the ack head is valid at C + 8 — independent of D,
//        because no part of the write path passes through the read return
//        channel. The sim gives a write the full L and acks at C + L + 1. The
//        RTL is therefore D = L - 7 cycles EARLY, and NO choice of D aligns
//        both paths at once: reads need N + D = L + 1 and writes give N + 0,
//        so alignment would need D = 0, which the BFM forbids (beat 0 cannot
//        land on the acceptance cycle). At the default L = 17 the constant is
//        exactly 10.
//
//   D2 — WRITE THROUGHPUT / `wr_req_stall`. The sim admits one write per cycle
//        forever and never asserts `next_request_stall()` (its in-flight deque
//        is unbounded and its stall wire is never driven). The RTL sustains one
//        write burst per LINE_BEATS + 1 = 5 cycles and asserts `wr_req_stall`
//        as its 4-deep write queue's `full_q`.
//
//   D3 — READ RETURN BANDWIDTH. The sim completes each read L cycles after its
//        own admission, so back-to-back admissions complete back to back — one
//        128-byte line per cycle. The RTL's port returns one line per
//        LINE_BEATS = 4 cycles, so reads staged closer than that serialize and
//        their heads arrive late.
//
// THE TWO ARM CLASSES follow directly. A LEGALITY-BOUNDED arm caps the request
// schedule to what the RTL sustains — requests at least kMinGap cycles apart,
// which is the point past which neither the command engine nor the return
// channel ever queues — and is an exact cycle-for-cycle green lockstep on the
// read path and on `wr_req_stall`, with the write-ack head compared against
// each side's OWN derived constant and the D1 gap asserted to be exactly
// L - 7 on every write. An UNCONSTRAINED arm removes the cap, compares the
// STREAMS (order and content of every response and every ack, which the
// bandwidth divergence does not perturb), and censuses D2 and D3 with numbers.
#include "Vlsu_mem_cluster.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "lockstep_support.h"

#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace rtl_lockstep;
using rtl_tb::AvalonSlave;
using rtl_tb::FixedLatencyMode;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;

// lsu_pkg geometry. Every one of these also has a sim counterpart, taken from
// SimConfig's defaults below so the two cannot drift silently.
constexpr uint32_t kLineBeats = static_cast<uint32_t>(kBeats);  // LINE_BEATS
constexpr uint32_t kWriteQDepth = 4;                            // WRITE_Q_DEPTH
constexpr uint32_t kMaxReadIds = 12;                            // MAX_READ_IDS

// The RTL's structural depths, derived in the header and re-derived empirically
// by probe_calibration().
using rtl_tb::kStructReadDepth;
using rtl_tb::kStructWriteDepth;

// The request spacing past which neither the command engine nor the read return
// channel ever queues: a write burst occupies the command engine for
// LINE_BEATS + 1 cycles and a read return occupies the return channel for
// LINE_BEATS, and one cycle of arbitration slack covers the handover.
constexpr uint64_t kMinGap = kLineBeats + 2;  // 6

uint32_t sim_latency() {
    return gpu_sim::SimConfig{}.external_memory_latency_cycles;
}
uint32_t num_mshrs() { return gpu_sim::SimConfig{}.num_mshrs; }
uint32_t max_read_ids() {
    const gpu_sim::SimConfig config;
    return config.num_mshrs + config.copy_engine_max_inflight;
}

// The BFM delay that makes the composed RTL read latency equal the sim's.
int bfm_delay(uint32_t latency) {
    return static_cast<int>(static_cast<uint64_t>(latency) + 1 -
                            kStructReadDepth);
}

// ---------------------------------------------------------------------------
// The reference side: the sim's FixedLatencyMemory, stepped one cycle per call
//
// The response / write-ack RegFifos are TimingModel-owned in production; here
// this object owns them and commits them in the same place the timing model's
// dedicated cross-stage pass does, which is what makes `current_*` mean "the
// head as it stands DURING this cycle" on both sides.
// ---------------------------------------------------------------------------
class SimMem {
public:
    explicit SimMem(uint32_t latency) : mem_(latency, stats_) {
        mem_.set_response_queues(&responses_, &write_acks_);
        mem_.reset();
        responses_.reset();
        write_acks_.reset();
    }

    bool has_response() const { return mem_.current_has_response(); }
    uint32_t response_id() const {
        return mem_.current_response_front().mshr_id;
    }
    uint32_t response_addr() const {
        return mem_.current_response_front().line_addr;
    }
    bool has_write_ack() const { return mem_.current_has_write_ack(); }
    uint32_t write_ack_addr() const {
        return mem_.current_write_ack_front().line_addr;
    }
    bool request_stall() const { return mem_.next_request_stall(); }
    bool read_slot_staged() const { return mem_.next_read_request_staged(); }
    bool idle() const { return mem_.is_idle(); }

    // One cycle, in TimingModel::tick()'s order: the consumer's pops are staged
    // first (the cache evaluates at the top of the memory ordering unit), then
    // the producer's requests, then the backend, then every commit.
    void step(bool pop_response, bool pop_write_ack,
              const std::optional<std::pair<uint32_t, uint32_t>>& read,
              const std::optional<uint32_t>& write) {
        if (pop_response) mem_.stage_response_pop();
        if (pop_write_ack) mem_.stage_write_ack_pop();
        if (read.has_value()) {
            mem_.set_next_read_request(read->first, read->second);
        }
        if (write.has_value()) mem_.set_next_write_request(*write);
        mem_.evaluate();
        mem_.commit();
        responses_.commit();
        write_acks_.commit();
    }

private:
    gpu_sim::Stats stats_;
    gpu_sim::FixedLatencyMemory mem_;
    gpu_sim::RegFifo<gpu_sim::MemoryResponse> responses_;
    gpu_sim::RegFifo<gpu_sim::MemoryResponse> write_acks_;
};

// ---------------------------------------------------------------------------
// The DUT side
// ---------------------------------------------------------------------------
struct Inputs {
    bool rd_valid = false;
    uint32_t rd_addr = 0;
    uint32_t rd_id = 0;
    bool wr_valid = false;
    uint32_t wr_addr = 0;
};

// The write payload a client would present. Address-keyed, like every other
// generator in this tree, so the slave's monitor and this TB agree on what was
// sent without a side channel.
uint32_t write_word(uint32_t addr, int word) {
    uint32_t x = addr ^ (static_cast<uint32_t>(word) << 20) ^ 0xB5297A4Du;
    x ^= x >> 15;
    x *= 0x2545F491u;
    x ^= x >> 13;
    return x;
}

class Dut {
public:
    Vlsu_mem_cluster core;
    AvalonSlave<Vlsu_mem_cluster> slave;

    explicit Dut(int delay) : slave(core, FixedLatencyMode{delay}) {
        drive(Inputs{});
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

    void drive(const Inputs& in) {
        core.rd_req_valid_q = in.rd_valid ? 1 : 0;
        core.rd_req_addr_q = in.rd_addr;
        core.rd_req_id_q = static_cast<uint8_t>(in.rd_id);
        core.wr_req_valid_q = in.wr_valid ? 1 : 0;
        core.wr_req_addr_q = in.wr_addr;
        for (int w = 0; w < kLineWords; w++) {
            core.wr_req_data_q[w] = in.wr_valid ? write_word(in.wr_addr, w) : 0;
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

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------
struct Scenario {
    std::string name;
    // BOUNDED arms cap the request schedule to what the RTL's port sustains and
    // are compared cycle for cycle. UNCONSTRAINED arms remove the cap and
    // census the divergence instead.
    bool bounded = true;
    size_t requests = 0;
    unsigned write_pct = 0;
    // Request spacing, in cycles. A bounded arm's minimum is raised to kMinGap.
    uint64_t min_gap = 0;
    uint64_t max_gap = 0;
    // Probability the client pops an available response-metadata head this
    // cycle (the pop-at-leisure half of the metadata/data split). Write acks
    // are ALWAYS drained, which is §5.3.3's deadlock rule.
    unsigned meta_pop_pct = 100;
};

struct ArmResult {
    std::optional<Divergence> divergence;
    uint64_t cycles = 0;
    uint64_t comparisons = 0;
    uint64_t reads = 0;
    uint64_t mshr_range_reads = 0;
    uint64_t copy_range_reads = 0;
    uint64_t writes = 0;
    uint64_t lines_checked = 0;
    uint64_t lazy_pop_cycles = 0;  // cycles a metadata head was left standing
    // The three registered divergences, measured.
    uint64_t rtl_stall_cycles = 0;
    uint64_t sim_stall_cycles = 0;
    uint64_t late_response_events = 0;
    uint64_t late_response_cycles = 0;   // total lateness, RTL behind sim
    uint64_t late_ack_events = 0;
    uint64_t max_response_lateness = 0;
    uint64_t held_write_cycles = 0;      // cycles a write was held by the stall
};

// One arm. The two sides are driven from ONE decision stream: the same request
// on the same cycle, the same pop on the same cycle. The single place they are
// allowed to part company is the write-staging gate, which each side takes from
// its OWN backward stall — that is the client contract on each side, and
// throttling the reference on an RTL wire would measure nothing.
ArmResult run_arm(const Scenario& scenario, uint32_t seed, uint32_t latency,
                  Mutation mutation) {
    ArmResult result;
    // The comparator's self-check. Each perturbation breaks exactly ONE side --
    // never both the same way -- so a harness that is actually comparing must
    // report a divergence. DUT_INPUT_DROP withholds one staged read from the
    // RTL while the reference still receives it; REF_VALUE corrupts one
    // reference expectation while the RTL is driven correctly. The two
    // LockstepHarness mutations that key on the global freeze (REF_SHIFT,
    // FREEZE_SKEW) have no counterpart here: this boundary has no stall pin
    // (see the header), and inventing one would test a wire neither
    // implementation has.
    bool mutation_applied = false;
    uint64_t mutate_after = 3;  // perturb the 4th staged read of the arm
    const int delay = bfm_delay(latency);
    Dut dut(delay);
    SimMem sim(latency);

    std::mt19937 rng(seed);
    const auto pct = [&](unsigned p) {
        return static_cast<unsigned>(rng() % 100u) < p;
    };

    const uint64_t sim_head_latency = static_cast<uint64_t>(latency) + 1;

    // ---- the request schedule ----------------------------------------------
    struct Request {
        bool is_write = false;
        uint32_t addr = 0;
        uint64_t cycle = 0;
    };
    std::vector<Request> schedule;
    schedule.reserve(scenario.requests);
    {
        uint64_t cycle = 1;
        const uint64_t min_gap =
            scenario.bounded ? (scenario.min_gap < kMinGap ? kMinGap
                                                           : scenario.min_gap)
                             : scenario.min_gap;
        for (size_t i = 0; i < scenario.requests; i++) {
            Request request;
            request.is_write = pct(scenario.write_pct);
            request.addr =
                (static_cast<uint32_t>(rng()) & 0x00FF'FF80u) + 0x0100'0000u;
            request.cycle = cycle;
            schedule.push_back(request);
            const uint64_t span =
                scenario.max_gap > min_gap ? scenario.max_gap - min_gap : 0;
            cycle += min_gap + (span == 0 ? 0 : rng() % (span + 1));
        }
    }

    // ---- client state -------------------------------------------------------
    // One outstanding read, in issue order, with the cycle its metadata head may
    // FIRST be valid: staged + N + D, which the calibration makes equal to the
    // sim's staged + L + 1. A head valid before it is a transport that beat the
    // architectural latency.
    struct OutstandingRead {
        uint32_t id = 0;
        uint32_t addr = 0;
        uint64_t due = 0;
        uint64_t first_valid = 0;  // 0 until the head is actually presented
    };
    std::vector<bool> id_live(max_read_ids(), false);
    std::deque<OutstandingRead> rtl_reads;
    std::deque<uint32_t> rtl_writes;                      // addrs in issue order
    std::deque<std::pair<uint32_t, uint32_t>> sim_reads;  // (id, addr)
    std::deque<uint32_t> sim_writes;
    std::map<uint32_t, std::vector<uint32_t>> captured;   // fill data by id
    std::deque<Request> pending_reads;
    std::deque<Request> pending_writes_rtl;
    std::deque<Request> pending_writes_sim;
    // Per-side derived expectations: the cycle each side's ack head is valid.
    std::map<uint64_t, uint32_t> rtl_ack_due;   // cycle -> addr
    std::map<uint64_t, uint32_t> sim_ack_due;
    std::deque<std::pair<uint64_t, uint64_t>> ack_gap_check;  // rtl cycle, sim cycle

    const std::vector<std::string> names = {
        "rd_resp_valid_q", "rd_resp_id_q", "rd_resp_addr_q",
        "wr_req_stall",    "wr_ack_valid_q", "wr_ack_addr_q"};
    Sample expect(names.size());
    Sample got(names.size());

    const auto fail = [&](uint64_t cycle, const std::string& signal,
                          const std::string& want, const std::string& have) {
        result.divergence = Divergence{cycle, cycle, signal, want, have};
    };

    size_t next_request = 0;
    uint64_t cycle = 0;
    const uint64_t budget = (schedule.empty() ? 0 : schedule.back().cycle) +
                            scenario.requests * (kLineBeats + 2) +
                            8 * static_cast<uint64_t>(latency) + 512;

    for (; cycle < budget; cycle++) {
        // ---- pre-edge: both sides present the state they hold THIS cycle ----
        dut.slave.drive();
        dut.core.eval();

        const bool rtl_resp_valid = dut.core.rd_resp_valid_q != 0;
        const uint32_t rtl_resp_id = dut.core.rd_resp_id_q;
        const uint32_t rtl_resp_addr = dut.core.rd_resp_addr_q;
        const bool rtl_ack_valid = dut.core.wr_ack_valid_q != 0;
        const uint32_t rtl_ack_addr = dut.core.wr_ack_addr_q;
        const bool rtl_stall = dut.core.wr_req_stall != 0;

        const bool sim_resp_valid = sim.has_response();
        const bool sim_ack_valid = sim.has_write_ack();
        const bool sim_stall = sim.request_stall();

        if (rtl_stall) result.rtl_stall_cycles++;
        if (sim_stall) result.sim_stall_cycles++;

        // ---- comparison ------------------------------------------------------
        if (scenario.bounded) {
            // The read path and the backward stall are compared against the sim
            // DIRECTLY, cycle for cycle, with no shim.
            uint32_t ref_addr = sim_resp_valid ? sim.response_addr() : 0u;
            if (mutation == Mutation::REF_VALUE && sim_resp_valid &&
                !mutation_applied) {
                ref_addr ^= 0x0000'0080u;  // one line address bit
                mutation_applied = true;
            }
            expect[0] = SignalValue::flag(sim_resp_valid);
            expect[1] = sim_resp_valid ? SignalValue::scalar(sim.response_id())
                                       : SignalValue::dont_care();
            expect[2] = sim_resp_valid ? SignalValue::scalar(ref_addr)
                                       : SignalValue::dont_care();
            expect[3] = SignalValue::flag(sim_stall);
            // The write-ack head is compared against the RTL's OWN derived
            // constant (D1: the two sides' ack latencies differ by L - 7, so a
            // direct comparison would compare a divergence, not a DUT). The
            // sim's side of the same event is checked below against its own
            // constant, and the gap between the two is asserted per write.
            const auto due = rtl_ack_due.find(cycle);
            expect[4] = SignalValue::flag(due != rtl_ack_due.end());
            expect[5] = due != rtl_ack_due.end()
                            ? SignalValue::scalar(due->second)
                            : SignalValue::dont_care();

            got[0] = SignalValue::flag(rtl_resp_valid);
            got[1] = rtl_resp_valid ? SignalValue::scalar(rtl_resp_id)
                                    : SignalValue::dont_care();
            got[2] = rtl_resp_valid ? SignalValue::scalar(rtl_resp_addr)
                                    : SignalValue::dont_care();
            got[3] = SignalValue::flag(rtl_stall);
            got[4] = SignalValue::flag(rtl_ack_valid);
            got[5] = rtl_ack_valid ? SignalValue::scalar(rtl_ack_addr)
                                   : SignalValue::dont_care();

            for (size_t i = 0; i < names.size(); i++) {
                if (!expect[i].care()) continue;
                result.comparisons++;
                if (expect[i] != got[i]) {
                    fail(cycle, names[i], expect[i].text(), got[i].text());
                    return result;
                }
            }

            // The sim's own ack schedule, checked against ITS constant. Both
            // halves of D1 are therefore measured rather than assumed, and a
            // change on either side moves the asserted gap.
            const auto sim_due = sim_ack_due.find(cycle);
            if ((sim_due != sim_ack_due.end()) != sim_ack_valid) {
                fail(cycle, "sim write-ack head (C + L + 1)",
                     sim_due != sim_ack_due.end() ? "1" : "0",
                     sim_ack_valid ? "1" : "0");
                return result;
            }
            if (sim_ack_valid && sim_due->second != sim.write_ack_addr()) {
                fail(cycle, "sim write-ack addr",
                     std::to_string(sim_due->second),
                     std::to_string(sim.write_ack_addr()));
                return result;
            }
        } else {
            // NOT the heads: under D2/D3 the sim drains ahead of the RTL, so
            // the two heads legitimately name different requests on the same
            // cycle and comparing them would report the divergence as a bug.
            // What survives the divergence untouched is each side's POP STREAM
            // — order and content — and that is checked below, per side,
            // against the one issue order both were driven with. The timing
            // becomes a census.
            if (sim_resp_valid && !rtl_resp_valid) {
                result.late_response_cycles++;
            }
        }

        // A head the RTL presents EARLIER than the architectural floor would be
        // a transport that beat the latency — the one direction that is a bug
        // rather than a bandwidth artifact, and the only timing check that
        // binds in an unconstrained arm.
        if (rtl_resp_valid && !rtl_reads.empty() &&
            rtl_resp_id == rtl_reads.front().id &&
            rtl_resp_addr == rtl_reads.front().addr) {
            if (cycle < rtl_reads.front().due) {
                fail(cycle, "response head earlier than the architectural floor",
                     ">= " + std::to_string(rtl_reads.front().due),
                     std::to_string(cycle));
                return result;
            }
            if (rtl_reads.front().first_valid == 0) {
                rtl_reads.front().first_valid = cycle;
            }
        }

        // ---- this cycle's stimulus ------------------------------------------
        const bool pop_resp = rtl_resp_valid && pct(scenario.meta_pop_pct);
        if (rtl_resp_valid && !pop_resp) result.lazy_pop_cycles++;
        // Acks are drained unconditionally, every cycle, on both sides
        // (§5.3.3's deadlock rule).
        const bool pop_rtl_ack = rtl_ack_valid;
        const bool pop_sim_ack = sim_ack_valid;
        // A pop on one side only would desynchronize the metadata queues, so
        // the response pop is applied to whichever side has a head; in a bounded
        // arm both always do.
        const bool pop_sim_resp = sim_resp_valid && (pop_resp || !rtl_resp_valid);

        Inputs in;
        std::optional<std::pair<uint32_t, uint32_t>> sim_read;
        std::optional<uint32_t> sim_write;

        while (next_request < schedule.size() &&
               schedule[next_request].cycle <= cycle) {
            const Request& request = schedule[next_request];
            if (request.is_write) {
                pending_writes_rtl.push_back(request);
                pending_writes_sim.push_back(request);
            } else {
                pending_reads.push_back(request);
            }
            next_request++;
        }

        // ONE read per cycle: there is exactly one registered read-request slot
        // on both sides (spec §5.3.4's shared slot, the sim's PulseReg). Ids are
        // unique among concurrently outstanding reads, so a cycle with none free
        // holds the request rather than issuing an illegal duplicate. A bounded
        // arm's spacing makes both queues run empty, so its requests are staged
        // on exactly the cycles the schedule names.
        if (!pending_reads.empty()) {
            // Drawn at RANDOM among the free ids rather than lowest-first, so
            // both §5.3.4 ranges are exercised: an L1 MSHR index in
            // [0, num_mshrs) and a copy-engine line buffer in
            // [num_mshrs, MAX_READ_IDS). The transport treats the id as opaque,
            // which is exactly the claim a lowest-first allocator would leave
            // untested by never leaving the MSHR range.
            std::vector<uint32_t> free_ids;
            for (uint32_t candidate = 0; candidate < max_read_ids();
                 candidate++) {
                if (!id_live[candidate]) free_ids.push_back(candidate);
            }
            uint32_t id = max_read_ids();
            if (!free_ids.empty()) {
                id = free_ids[rng() % free_ids.size()];
            }
            if (id != max_read_ids()) {
                id_live[id] = true;
                in.rd_valid = true;
                in.rd_addr = pending_reads.front().addr;
                in.rd_id = id;
                sim_read = std::make_pair(in.rd_addr, id);
                if (mutation == Mutation::DUT_INPUT_DROP && !mutation_applied) {
                    if (mutate_after == 0) {
                        // The reference is told about this read; the DUT is
                        // not. A harness that only watched the reference would
                        // never notice.
                        in.rd_valid = false;
                        mutation_applied = true;
                    } else {
                        mutate_after--;
                    }
                }
                OutstandingRead outstanding;
                outstanding.id = id;
                outstanding.addr = in.rd_addr;
                outstanding.due =
                    cycle + kStructReadDepth + static_cast<uint64_t>(delay);
                rtl_reads.push_back(outstanding);
                sim_reads.emplace_back(id, in.rd_addr);
                pending_reads.pop_front();
                result.reads++;
                if (id < num_mshrs()) {
                    result.mshr_range_reads++;
                } else {
                    result.copy_range_reads++;
                }
            }
        }

        if (!pending_writes_rtl.empty() && !rtl_stall) {
            in.wr_valid = true;
            in.wr_addr = pending_writes_rtl.front().addr;
            rtl_writes.push_back(in.wr_addr);
            rtl_ack_due[cycle + kStructWriteDepth] = in.wr_addr;
            pending_writes_rtl.pop_front();
            result.writes++;
        } else if (!pending_writes_rtl.empty()) {
            result.held_write_cycles++;
        }
        if (!pending_writes_sim.empty() && !sim_stall) {
            sim_write = pending_writes_sim.front().addr;
            sim_writes.push_back(*sim_write);
            sim_ack_due[cycle + sim_head_latency] = *sim_write;
            ack_gap_check.emplace_back(cycle + kStructWriteDepth,
                                       cycle + sim_head_latency);
            pending_writes_sim.pop_front();
        }

        // ---- drive, observe, edge -------------------------------------------
        dut.drive(in);
        dut.core.rd_resp_pop = pop_resp ? 1 : 0;
        dut.core.wr_ack_pop = pop_rtl_ack ? 1 : 0;
        dut.core.eval();

        // The read slot's own peek (lsu_mem_if's AMBIGUITY 1) is the claim
        // presented this cycle; the sim's peek is the pre-flop one, so the two
        // agree exactly when a claim is staged, which is the cycle this TB
        // stages it on both sides.
        if ((dut.core.rd_slot_staged != 0) != in.rd_valid) {
            fail(cycle, "rd_slot_staged", in.rd_valid ? "1" : "0",
                 dut.core.rd_slot_staged != 0 ? "1" : "0");
            return result;
        }

        dut.slave.observe();
        if (!dut.slave.error.empty()) {
            fail(cycle, "avalon monitor", "clean", dut.slave.error);
            return result;
        }

        // Single-presentation fill data: capture it or lose it.
        if (dut.core.fill_data_valid_q) {
            const uint32_t id = dut.core.fill_data_id_q;
            if (captured.count(id) != 0) {
                fail(cycle, "fill data for a live id", "0", "1");
                return result;
            }
            std::vector<uint32_t> line(static_cast<size_t>(kLineWords));
            for (int w = 0; w < kLineWords; w++) {
                line[static_cast<size_t>(w)] = dut.core.fill_data_q[w];
            }
            captured.emplace(id, std::move(line));
        }

        if (pop_resp) {
            if (rtl_reads.empty() || rtl_reads.front().id != rtl_resp_id ||
                rtl_reads.front().addr != rtl_resp_addr) {
                fail(cycle, "response order (id:addr)",
                     rtl_reads.empty()
                         ? "<none outstanding>"
                         : std::to_string(rtl_reads.front().id) + ":" +
                               std::to_string(rtl_reads.front().addr),
                     std::to_string(rtl_resp_id) + ":" +
                         std::to_string(rtl_resp_addr));
                return result;
            }
            const uint64_t due = rtl_reads.front().due;
            const uint64_t first_valid = rtl_reads.front().first_valid;
            // The metadata/data split's usability claim, against the slave's
            // address-keyed pattern: the line for this id arrived no later than
            // its metadata became poppable, and it is the line the popped
            // ADDRESS names.
            const auto line = captured.find(rtl_resp_id);
            if (line == captured.end() ||
                line->second != rtl_tb::expected_line(rtl_resp_addr)) {
                fail(cycle, "fill line for the popped metadata head",
                     "the slave's pattern for " + std::to_string(rtl_resp_addr),
                     line == captured.end() ? "<not presented>" : "a different line");
                return result;
            }
            captured.erase(rtl_resp_id);
            id_live[rtl_resp_id] = false;
            rtl_reads.pop_front();
            result.lines_checked++;
            // D3, per response: the cycle the head actually appeared, against
            // the cycle an uncontended return channel would have produced it.
            // Measured at FIRST VALIDITY, not at the pop, so a client that pops
            // at leisure cannot be mistaken for a port that returned late.
            if (first_valid > due) {
                result.late_response_events++;
                const uint64_t lateness = first_valid - due;
                if (lateness > result.max_response_lateness) {
                    result.max_response_lateness = lateness;
                }
            }
        }
        if (pop_sim_resp) {
            if (sim_reads.empty()) {
                fail(cycle, "sim response with nothing outstanding", "0", "1");
                return result;
            }
            sim_reads.pop_front();
        }
        if (pop_rtl_ack) {
            if (rtl_writes.empty() || rtl_writes.front() != rtl_ack_addr) {
                fail(cycle, "write-ack order",
                     rtl_writes.empty() ? "<none outstanding>"
                                        : std::to_string(rtl_writes.front()),
                     std::to_string(rtl_ack_addr));
                return result;
            }
            rtl_writes.pop_front();
            if (rtl_ack_due.count(cycle) == 0) result.late_ack_events++;
        }
        if (pop_sim_ack) {
            if (sim_writes.empty() || sim_writes.front() != sim.write_ack_addr()) {
                fail(cycle, "sim write-ack order",
                     sim_writes.empty() ? "<none outstanding>"
                                        : std::to_string(sim_writes.front()),
                     std::to_string(sim.write_ack_addr()));
                return result;
            }
            sim_writes.pop_front();
        }

        dut.edge();
        sim.step(pop_sim_resp, pop_sim_ack, sim_read, sim_write);

        if (next_request == schedule.size() && pending_reads.empty() &&
            rtl_reads.empty() &&
            rtl_writes.empty() && sim_reads.empty() && sim_writes.empty() &&
            pending_writes_rtl.empty() && pending_writes_sim.empty() &&
            sim.idle()) {
            cycle++;
            break;
        }
    }
    result.cycles = cycle;

    // A run that ended with traffic still outstanding compared a prefix and
    // would report a clean pass over it.
    if (!rtl_reads.empty() || !rtl_writes.empty() || !sim_reads.empty() ||
        !sim_writes.empty() || !pending_writes_rtl.empty() ||
        !pending_reads.empty()) {
        fail(cycle, "outstanding transactions at end of arm", "0",
             std::to_string(rtl_reads.size() + rtl_writes.size() +
                            pending_writes_rtl.size()));
        return result;
    }
    if (!captured.empty()) {
        fail(cycle, "uncollected fill lines at end of arm", "0",
             std::to_string(captured.size()));
        return result;
    }

    // D1's shape, asserted per write: the RTL's ack head is EXACTLY L - 7
    // cycles ahead of the sim's, every time, in both arm classes.
    const uint64_t want_gap = static_cast<uint64_t>(bfm_delay(latency));
    for (const auto& pair : ack_gap_check) {
        if (pair.second - pair.first != want_gap) {
            fail(cycle, "D1 write-ack divergence (sim cycle - rtl cycle)",
                 std::to_string(want_gap),
                 std::to_string(pair.second - pair.first));
            return result;
        }
    }
    return result;
}

// ===========================================================================
// Directed probes
//
// Absolute cycle counts a lockstep cannot pin: were the RTL and the timing
// model wrong the same way, comparing them would still pass. These measure the
// cluster's own edges against the structural derivation and nothing else.
// ===========================================================================
struct ProbeReport {
    std::optional<Divergence> divergence;
    uint64_t struct_read_depth = 0;
    uint64_t struct_write_depth = 0;
    uint64_t read_head_latency = 0;
    uint64_t ack_head_latency = 0;
    uint64_t first_stall_cycle = 0;
    uint64_t write_period = 0;
    uint64_t read_period = 0;
};

// A LONE read and, in a second run, a LONE write into an idle cluster at BFM
// delay `delay`, returning the cycle each head becomes valid counted from the
// cycle the request was presented. The two runs are separate because the two
// requests contend: reads win the wrapper-face arbitration strictly, so a write
// presented alongside a read measures the arbitration, not the write path.
uint64_t probe_one(int delay, bool is_write);

std::pair<uint64_t, uint64_t> probe_latencies(int delay) {
    return {probe_one(delay, /*is_write=*/false),
            probe_one(delay, /*is_write=*/true)};
}

uint64_t probe_one(int delay, bool is_write) {
    Dut dut(delay);
    uint64_t read_head = 0;
    uint64_t ack_head = 0;
    Inputs in;
    if (is_write) {
        in.wr_valid = true;
        in.wr_addr = 0x0041'5800u;
    } else {
        in.rd_valid = true;
        in.rd_addr = 0x0020'6C80u;
        in.rd_id = 5;
    }

    for (uint64_t cycle = 0; cycle < 256; cycle++) {
        dut.slave.drive();
        dut.core.eval();
        if (read_head == 0 && dut.core.rd_resp_valid_q) read_head = cycle;
        if (ack_head == 0 && dut.core.wr_ack_valid_q) ack_head = cycle;
        dut.drive(cycle == 0 ? in : Inputs{});
        dut.core.eval();
        dut.slave.observe();
        dut.edge();
        if (is_write ? ack_head != 0 : read_head != 0) break;
    }
    return is_write ? ack_head : read_head;
}

// D2's shape: the client presents a write EVERY cycle from cycle 0 and never
// withdraws it. The RTL's write queue fills and `wr_req_stall` asserts; the
// steady-state acceptance period is one write per burst.
void probe_write_bandwidth(int delay, ProbeReport& report) {
    Dut dut(delay);
    std::vector<uint64_t> accepted;
    uint64_t next_addr = 0x0200'0000u;

    for (uint64_t cycle = 0; cycle < 256; cycle++) {
        dut.slave.drive();
        dut.core.eval();
        const bool stall = dut.core.wr_req_stall != 0;
        if (stall && report.first_stall_cycle == 0) {
            report.first_stall_cycle = cycle;
        }
        Inputs in;
        in.wr_valid = true;
        in.wr_addr = static_cast<uint32_t>(next_addr);
        dut.drive(in);
        dut.core.wr_ack_pop = dut.core.wr_ack_valid_q ? 1 : 0;
        dut.core.eval();
        dut.slave.observe();
        if (!stall) {
            accepted.push_back(cycle);
            next_addr += 0x80u;
        }
        dut.edge();
    }
    // The steady-state period, measured over the tail where the queue has been
    // full for a while: back-to-back acceptances early on are the queue filling,
    // not the port's throughput.
    if (accepted.size() >= 8) {
        const uint64_t span = accepted.back() - accepted[accepted.size() - 8];
        report.write_period = span / 7;
    }
}

// D3's shape: MAX_READ_IDS reads staged on consecutive cycles, each with its own
// id. The port returns one line per LINE_BEATS cycles, so the metadata heads
// appear at that cadence however fast the client staged them -- against the
// sim's one per cycle.
void probe_read_bandwidth(int delay, ProbeReport& report) {
    Dut dut(delay);
    std::vector<uint64_t> heads;
    uint32_t next_id = 0;

    for (uint64_t cycle = 0; cycle < 512; cycle++) {
        dut.slave.drive();
        dut.core.eval();
        const bool head_valid = dut.core.rd_resp_valid_q != 0;
        if (head_valid) heads.push_back(cycle);
        Inputs in;
        if (next_id < kMaxReadIds) {
            in.rd_valid = true;
            in.rd_addr = 0x0300'0000u + next_id * 0x80u;
            in.rd_id = next_id;
            next_id++;
        }
        dut.drive(in);
        // Popped the cycle each head appears, so the head cadence IS the return
        // cadence rather than a client's pop policy.
        dut.core.rd_resp_pop = head_valid ? 1 : 0;
        dut.core.eval();
        dut.slave.observe();
        dut.edge();
        if (heads.size() == kMaxReadIds) break;
    }
    if (heads.size() == kMaxReadIds) {
        report.read_period = (heads.back() - heads.front()) / (kMaxReadIds - 1);
    }
}

ProbeReport probe_calibration(uint32_t latency) {
    ProbeReport report;
    const auto fail = [&](const std::string& what, const std::string& want,
                          const std::string& got) {
        report.divergence = Divergence{0, 0, what, want, got};
        return report;
    };

    // lsu_pkg's id ceiling and the sim's are the same number by contract
    // (`MAX_READ_IDS` restates `num_mshrs + copy_engine_max_inflight`); a drift
    // between them would silently change what "all ids in flight" means on each
    // side, so it is checked here rather than assumed.
    if (max_read_ids() != kMaxReadIds) {
        return fail("MAX_READ_IDS vs the sim's id space",
                    std::to_string(kMaxReadIds),
                    std::to_string(max_read_ids()));
    }

    // The structural depth, measured rather than transcribed: at the minimum
    // BFM delay the composed read latency is N + 1 and the write path's is N.
    const auto minimal = probe_latencies(1);
    report.struct_read_depth = minimal.first - 1;
    report.struct_write_depth = minimal.second;
    if (report.struct_read_depth != kStructReadDepth) {
        return fail("structural read depth (client stage -> metadata head)",
                    std::to_string(kStructReadDepth),
                    std::to_string(report.struct_read_depth));
    }
    if (report.struct_write_depth != kStructWriteDepth) {
        return fail("structural write depth (client stage -> ack head)",
                    std::to_string(kStructWriteDepth),
                    std::to_string(report.struct_write_depth));
    }

    // And at the calibrated delay the read path matches the sim's L + 1 while
    // the write path does not move at all — D1 in its cleanest form.
    const int delay = bfm_delay(latency);
    const auto calibrated = probe_latencies(delay);
    report.read_head_latency = calibrated.first;
    report.ack_head_latency = calibrated.second;
    if (report.read_head_latency != static_cast<uint64_t>(latency) + 1) {
        return fail("calibrated read head latency", std::to_string(latency + 1),
                    std::to_string(report.read_head_latency));
    }
    if (report.ack_head_latency != kStructWriteDepth) {
        return fail("write-ack head latency (independent of the BFM delay)",
                    std::to_string(kStructWriteDepth),
                    std::to_string(report.ack_head_latency));
    }

    probe_write_bandwidth(delay, report);
    // The write queue is WRITE_Q_DEPTH deep and two entries leave it before the
    // bus engine is busy (the command register takes one and the wrapper takes
    // the next), so the first refused push is on cycle WRITE_Q_DEPTH + 2.
    if (report.first_stall_cycle != kWriteQDepth + 2) {
        return fail("first wr_req_stall cycle under a continuous write client",
                    std::to_string(kWriteQDepth + 2),
                    std::to_string(report.first_stall_cycle));
    }
    if (report.write_period != kLineBeats + 1) {
        return fail("sustained write acceptance period",
                    std::to_string(kLineBeats + 1),
                    std::to_string(report.write_period));
    }

    probe_read_bandwidth(delay, report);
    if (report.read_period != kLineBeats) {
        return fail("sustained read return period",
                    std::to_string(kLineBeats),
                    std::to_string(report.read_period));
    }
    return report;
}

std::vector<Scenario> build_scenarios(size_t requests) {
    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name, bool bounded, unsigned write_pct,
                         uint64_t min_gap, uint64_t max_gap,
                         unsigned meta_pop_pct) {
        Scenario scenario;
        scenario.name = name;
        scenario.bounded = bounded;
        scenario.requests = requests;
        scenario.write_pct = write_pct;
        scenario.min_gap = min_gap;
        scenario.max_gap = max_gap;
        scenario.meta_pop_pct = meta_pop_pct;
        scenarios.push_back(scenario);
    };

    // ---- LEGALITY-BOUNDED: exact cycle-for-cycle lockstep -------------------
    // Reads at the densest schedule the port sustains, popped eagerly: the
    // read path with nothing else moving.
    add("bounded/reads-back-to-back", true, 0, kMinGap, kMinGap, 100);
    // Pop-at-leisure: heads linger for many cycles, so the metadata queue runs
    // deep and every one of the MAX_READ_IDS ids is in flight at once.
    add("bounded/reads-lazy-pops", true, 0, kMinGap, 3 * kMinGap, 15);
    // Mixed traffic at the bounded density: read-over-write arbitration, the
    // ack channel and the metadata channel all live.
    add("bounded/mixed", true, 40, kMinGap, 2 * kMinGap, 45);
    // Long idle gaps between bursts: the transport must return to a quiescent
    // state identically on both sides.
    add("bounded/idle-gaps", true, 50, kMinGap, 10 * kMinGap, 80);

    // ---- UNCONSTRAINED: the divergence, measured ----------------------------
    // Writes as fast as the client can present them: D2 in a random schedule.
    add("unconstrained/write-storm", false, 100, 0, 1, 100);
    // Everything at once, with no spacing rule at all: D2 and D3 together.
    add("unconstrained/mixed-dense", false, 40, 0, 2, 35);
    return scenarios;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    std::string only_scenario;
    std::vector<char*> forwarded;
    forwarded.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        if (std::strncmp(argv[i], "--scenario=", 11) == 0) {
            only_scenario = argv[i] + 11;
            continue;
        }
        forwarded.push_back(argv[i]);
    }

    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            static_cast<int>(forwarded.size()), forwarded.data(),
            "lockstep_lsu_mem_if: drives constrained-random legal request "
            "streams into rtl/core/lsu_mem_cluster.sv and into the sim's own "
            "FixedLatencyMemory object, comparing the data-free client surface "
            "every cycle, and measures the transport's cycle constants at its "
            "own edges. Adds --scenario=<name>, which runs one named scenario "
            "instead of the whole sweep. The --mutate arms of the other "
            "lockstep executables do not apply here: this TB does not use "
            "LockstepHarness (the boundary has no stall wire), so its "
            "comparator self-check is the pair of directed probes.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_lsu_mem_if: " << error.what() << "\n";
        return 2;
    }
    if (options.mutation != Mutation::NONE &&
        options.mutation != Mutation::DUT_INPUT_DROP &&
        options.mutation != Mutation::REF_VALUE) {
        std::cerr << "lockstep_lsu_mem_if: only --mutate=dut-input-drop and "
                     "--mutate=ref-value apply to this boundary; the freeze-"
                     "keyed arms have no stall pin here (see --help)\n";
        return 2;
    }
    // A mutated run must DIVERGE, and a bounded arm is where the comparison is
    // exact, so the gate runs one named bounded scenario rather than the sweep:
    // expect_divergence.sh cannot tell one arm's DIVERGENCE line from
    // another's.
    if (options.mutation != Mutation::NONE && only_scenario.empty()) {
        std::cerr << "lockstep_lsu_mem_if: --mutate requires --scenario=<name> "
                     "so the divergence names the arm that produced it\n";
        return 2;
    }

    const uint32_t latency = sim_latency();
    const int delay = bfm_delay(latency);

    const ProbeReport probes = probe_calibration(latency);
    if (probes.divergence.has_value()) {
        std::cout << "PROBE lsu_mem_if calibration\n";
        return report_divergence(*probes.divergence);
    }
    std::cout << "PROBE lsu_mem_if sim_latency=" << latency
              << " bfm_delay=" << delay
              << " struct_read_depth=" << probes.struct_read_depth
              << " struct_write_depth=" << probes.struct_write_depth
              << " read_head_latency=" << probes.read_head_latency
              << " sim_read_head_latency=" << (latency + 1)
              << " ack_head_latency=" << probes.ack_head_latency
              << " sim_ack_head_latency=" << (latency + 1)
              << " D1_write_ack_divergence=-" << delay
              << " D2_first_stall_cycle=" << probes.first_stall_cycle
              << " D2_write_period=" << probes.write_period
              << " D2_sim_write_period=1"
              << " D3_read_period=" << probes.read_period
              << " D3_sim_read_period=1\n";

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 4;
    std::vector<Scenario> scenarios = build_scenarios(24);
    if (!only_scenario.empty()) {
        std::vector<Scenario> selected;
        for (const Scenario& scenario : scenarios) {
            if (scenario.name == only_scenario) selected.push_back(scenario);
        }
        if (selected.empty()) {
            std::cerr << "lockstep_lsu_mem_if: no scenario named '"
                      << only_scenario << "'\n";
            return 2;
        }
        scenarios = std::move(selected);
    }

    ArmResult totals;
    uint64_t bounded_arms = 0;
    uint64_t unconstrained_arms = 0;
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) {
        for (const Scenario& scenario : scenarios) {
            const uint32_t seed =
                options.seed + static_cast<uint32_t>(iteration * 0x9E3779B9u) +
                static_cast<uint32_t>(std::hash<std::string>{}(scenario.name));
            ArmResult result;
            try {
                result = run_arm(scenario, seed, latency, options.mutation);
            } catch (const std::exception& error) {
                std::cerr << "lockstep_lsu_mem_if: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
            totals.cycles += result.cycles;
            totals.comparisons += result.comparisons;
            totals.reads += result.reads;
            totals.mshr_range_reads += result.mshr_range_reads;
            totals.copy_range_reads += result.copy_range_reads;
            totals.writes += result.writes;
            totals.lines_checked += result.lines_checked;
            totals.lazy_pop_cycles += result.lazy_pop_cycles;
            totals.rtl_stall_cycles += result.rtl_stall_cycles;
            totals.sim_stall_cycles += result.sim_stall_cycles;
            totals.late_response_events += result.late_response_events;
            totals.late_response_cycles += result.late_response_cycles;
            totals.late_ack_events += result.late_ack_events;
            totals.held_write_cycles += result.held_write_cycles;
            if (result.max_response_lateness > totals.max_response_lateness) {
                totals.max_response_lateness = result.max_response_lateness;
            }
            if (scenario.bounded) {
                bounded_arms++;
                // The bounded arms' whole claim is that the RTL sustains this
                // schedule with no back-pressure at all; a stall in one would
                // mean the cap was mis-derived and the "exact" comparison above
                // had been comparing a throttled DUT.
                if (result.rtl_stall_cycles != 0) {
                    return report_divergence(
                        {result.cycles, result.cycles,
                         "wr_req_stall in a legality-bounded arm", "0",
                         std::to_string(result.rtl_stall_cycles) + " cycle(s)"});
                }
            } else {
                unconstrained_arms++;
            }
        }
    }

    if (options.mutation != Mutation::NONE) {
        std::cerr << "lockstep_lsu_mem_if: the perturbation was not caught -- "
                     "the comparison passed a run it should have failed\n";
        return 2;
    }
    // The sim NEVER asserts its backward stall, in any arm — the other half of
    // D2, and the reason the bounded arms can compare `wr_req_stall` directly.
    if (totals.sim_stall_cycles != 0) {
        return report_divergence(
            {totals.cycles, totals.cycles,
             "FixedLatencyMemory::next_request_stall()", "0",
             std::to_string(totals.sim_stall_cycles) + " cycle(s)"});
    }
    // And the unconstrained arms must actually have reached the divergence they
    // exist to measure; if they did not, the census below reports a shape it
    // never saw.
    if (unconstrained_arms != 0 && only_scenario.empty() &&
        (totals.rtl_stall_cycles == 0 || totals.held_write_cycles == 0)) {
        std::cerr << "lockstep_lsu_mem_if: the unconstrained arms never "
                     "reached the write-bandwidth divergence (stall cycles "
                  << totals.rtl_stall_cycles << ", held-write cycles "
                  << totals.held_write_cycles << ")\n";
        return 2;
    }
    // The vacuity self-check for the bounded arms: a sweep that never carried a
    // read, a write, a lingering head or a checked line proved nothing.
    if (only_scenario.empty() &&
        (totals.reads == 0 || totals.writes == 0 || totals.lines_checked == 0 ||
         totals.lazy_pop_cycles == 0 || totals.mshr_range_reads == 0 ||
         totals.copy_range_reads == 0)) {
        std::cerr << "lockstep_lsu_mem_if: the sweep never reached an MSHR-range "
                     "read (" << totals.mshr_range_reads
                  << "), a copy-range read (" << totals.copy_range_reads
                  << "), a write (" << totals.writes
                  << "), a checked fill line (" << totals.lines_checked
                  << ") or a lingering metadata head (" << totals.lazy_pop_cycles
                  << ")\n";
        return 2;
    }

    std::cout << "LOCKSTEP lsu_mem_if PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " bounded_arms=" << bounded_arms
              << " unconstrained_arms=" << unconstrained_arms
              << " cycles=" << totals.cycles << " reads=" << totals.reads
              << " mshr_range_reads=" << totals.mshr_range_reads
              << " copy_range_reads=" << totals.copy_range_reads
              << " writes=" << totals.writes
              << " fill_lines_checked=" << totals.lines_checked
              << " lazy_head_cycles=" << totals.lazy_pop_cycles
              << " signal_comparisons=" << totals.comparisons << "\n";
    std::cout << "CENSUS lsu_mem_if divergence D1_write_ack_early_cycles="
              << delay << " D2_rtl_stall_cycles=" << totals.rtl_stall_cycles
              << " D2_sim_stall_cycles=" << totals.sim_stall_cycles
              << " D2_held_write_cycles=" << totals.held_write_cycles
              << " D3_sim_ahead_cycles=" << totals.late_response_cycles
              << " D3_late_responses=" << totals.late_response_events
              << " D3_max_response_lateness=" << totals.max_response_lateness
              << " late_ack_pops=" << totals.late_ack_events << "\n";
    return 0;
}
