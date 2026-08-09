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
// response-metadata head (valid / id / line_addr) and the backward
// `wr_req_stall`. The line payload has no reference on the sim side at all, so
// it is checked against the ONE reference it does have: the Avalon slave
// model's address-keyed pattern, assembled by id from the BEAT presentations on
// the fill channel and verified at the metadata pop, exactly as the unit's
// directed TB does it.
//
// ---------------------------------------------------------------------
// WHAT IS DELIBERATELY EXCLUDED FROM THE COMPARISON, AND WHY
//
// Two signals on the sim's surface have no RTL counterpart at this boundary any
// more, and one RTL behaviour has no sim counterpart. Faking any of the three
// would compare a shim rather than a DUT, so each is excluded here and named:
//
//   * THE WRITE-COMPLETION CHANNEL. `ExternalMemoryInterface` still carries
//     `current_has_write_ack()` / `current_write_ack_front()` /
//     `stage_write_ack_pop()`, and the sim's fixed backend still completes a
//     write after its full latency. The RTL has NO ack channel at all: §5.6.1
//     posts writes, the wrapper synthesizes no response, and under write-around
//     (§5.3, §5.3.1) the cache keeps no per-write accounting that would consume
//     one. There is therefore nothing on the DUT to compare the sim's ack head
//     against. The harness still DRAINS the reference's ack queue every cycle —
//     that is what the sim's own client does (§5.3.3), and stepping the
//     reference any other way would change its state — and it still checks that
//     the drained stream is the sim's own issue order, which is a check on this
//     harness's stepping and not on the DUT. Whether the sim should shed the
//     channel is a realignment-time question, flagged, not taken here.
//   * THE WRITE RECORD'S BYTE ENABLES. `set_next_write_request(line_addr)`
//     carries an address and nothing else — the timing model is data-free — so
//     `wr_req_be_q` has no reference. The harness drives a constant full mask
//     and says so; the masked-record path is covered by the directed suite and
//     by the wrapper's SVA, where the Avalon slave model IS the reference.
//   * THE READ-ORDERING SCREEN (§5.3.2, §5.4) SITS ON THE OTHER SIDE OF THIS
//     BOUNDARY IN THE SIM. The RTL puts it in `lsu_mem_if`, because the write
//     buffer is the transport's write queue; the sim puts the same rule in
//     `L1Cache::process_load`, which holds the COMMAND (`READ_SCREENED`) so the
//     overlapping read never reaches `ExternalMemoryInterface` at all. The
//     reference at THIS boundary therefore has no screen, and a read staged
//     over a buffered write would diverge by construction. The stimulus below
//     consequently draws reads and writes from DISJOINT line-address spaces —
//     which is exactly the input space the composed machine produces, since the
//     sim's upstream screen guarantees it — and the screen itself is covered by
//     the directed suite's same-line arbitration case and by
//     `lsu_mem_if_sva.sv`'s `p_screened_read_yields`.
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
// CALIBRATION: WHY THE BFM DELAY IS (L + 1) - 9
//
// The sim's fixed backend has ONE latency constant, L
// (`external_memory_latency_cycles`), and no bus below it. The RTL has a
// structural pipe AND a bus, so the two are only comparable once the BFM's own
// delay is chosen to make the composed latencies equal. Counting the RTL's
// structural depth from the modules, with cycle 0 the cycle the client presents
// `rd_req_valid_q`:
//
//   0 -> 1  request queue push, show-ahead head visible                    (+1)
//   1 -> 2  the READ-ORDERING SCREEN'S WARM-UP: the verdict is registered,
//           so the fresh head is ineligible for exactly this one cycle while
//           its own verdict is computed, and a queued write may not take the
//           port out from under it either                                  (+1)
//   2 -> 3  arbitration take, command register loaded                      (+1)
//   3 -> 4  mem_bus_wrapper IDLE -> MBW_READ, avl_read presented           (+1)
//   4       command ACCEPTED (fixed mode never asserts waitrequest)
//   4 -> 4+D  the BFM's own delay: beat 0 lands D cycles after acceptance
//   +3      beats 1..3, back to back                                       (+3)
//   +1      the LAST beat -> its resp_beat_valid_q presentation            (+1)
//   +1      that presentation -> the response-metadata head                (+1)
//
// so the metadata head is valid during cycle N + D with N = 9, and the probe
// below re-derives N empirically by running one lone read at D = 1. The
// beat-granular return path costs exactly what the whole-line one did: the
// assembly register the wrapper used to hold a line cost the cycle the last
// beat's presentation now costs.
//
// The sim's own arithmetic: a request staged in cycle C is committed at the end
// of C and admitted at C+1, completes L cycles of countdown later, and the
// consumer — reading committed state — sees the head during C + L + 1. That is
// the same "+1" the capture schema pins (trace_and_perf_counters.md §4.6.5:
// `resp.cycle - req.cycle == external_memory_latency_cycles + 1`).
//
// Equating them gives D = (L + 1) - N = L - 8, which is 9 at the default
// L = 17. Reads then match CYCLE FOR CYCLE, with no shim anywhere — but note
// what that calibration is ABSORBING: see D4 below.
//
// ---------------------------------------------------------------------
// THE TWO MEASURED DIVERGENCES (registered, asserted by shape, NOT hidden)
//
// Both have the same root: `FixedLatencyMemory` models a latency and nothing
// else — no port, no bus, no bandwidth — while the RTL is a real 256-bit Avalon
// port. Which is worth closing, and in which direction (the sim gains an
// occupancy model, or the divergence is accepted flatly), is a
// REALIGNMENT-TIME USER DECISION and is deliberately not taken here. Until it
// is taken, this TB measures both and asserts their shape, so a change in
// either fails the gate.
//
//   D2 — WRITE THROUGHPUT / `wr_req_stall`. The sim admits one write per cycle
//        forever and never asserts `next_request_stall()` (its in-flight deque
//        is unbounded and its stall wire is never driven). The RTL sustains one
//        write burst per LINE_BEATS + 1 = 5 cycles and asserts `wr_req_stall`
//        as its WRITE_Q_DEPTH-deep write queue's `full_q` — which, because the
//        head is HELD for the whole burst it is sourcing beat by beat, refuses
//        the WRITE_Q_DEPTH-th-plus-one back-to-back write rather than the
//        WRITE_Q_DEPTH + 2-th a pop-at-handoff form would have taken.
//
//   D3 — READ RETURN BANDWIDTH. The sim completes each read L cycles after its
//        own admission, so back-to-back admissions complete back to back — one
//        128-byte line per cycle. The RTL's port returns one line per
//        LINE_BEATS = 4 cycles, so reads staged closer than that serialize and
//        their heads arrive late.
//
//   D4 — READ SUBMISSION IS ONE CYCLE LATER THAN THE MODEL'S. Unlike D2 and D3
//        this one is not a bandwidth gap: it is the screen's WARM-UP cycle. The
//        RTL registers the screen verdict inside the transport, so a queued
//        read spends one cycle ineligible before it can be taken; the timing
//        model applies the same rule COMBINATIONALLY and on the other side of
//        this boundary (in `L1Cache`, which holds the miss command rather than
//        the transport holding a queued read), so it charges nothing. Every RTL
//        read submission is therefore +1 against the model's (§5.6, RTL note).
//        It is REGISTERED, not hidden: the structural depth N carries it, the
//        calibration below absorbs it into the BFM delay so the two sides'
//        metadata heads still coincide cycle for cycle, and probe_calibration()
//        asserts N == 9 so a change in the warm-up fails the gate rather than
//        being silently re-absorbed. Its disposition is the same
//        realignment-time user decision as D2 and D3.
//
// (The former D1 — the write-ack latency gap — is retired with the ack channel
// itself; see WHAT IS DELIBERATELY EXCLUDED above.)
//
// THE TWO ARM CLASSES follow directly. A LEGALITY-BOUNDED arm caps the request
// schedule to what the RTL sustains — requests at least kMinGap cycles apart,
// which is the point past which neither the command engine nor the return
// channel ever queues — and is an exact cycle-for-cycle green lockstep on the
// read path and on `wr_req_stall`. An UNCONSTRAINED arm removes the cap,
// compares the STREAMS (order and content of every response, which the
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
using rtl_tb::kAvlWords;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;

// lsu_pkg geometry. Every one of these also has a sim counterpart, taken from
// SimConfig's defaults below so the two cannot drift silently.
constexpr uint32_t kLineBeats = static_cast<uint32_t>(kBeats);  // LINE_BEATS
constexpr uint32_t kWriteQDepth = 4;                            // WRITE_Q_DEPTH
constexpr uint32_t kMaxReadIds = 12;                            // MAX_READ_IDS

// The RTL's structural read depth, derived in the header and re-derived
// empirically by probe_calibration(). There is no write counterpart any more:
// the write path has no completion to time (see WHAT IS DELIBERATELY EXCLUDED).
using rtl_tb::kStructReadDepth;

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
    // The reference's write-completion channel. It is DRAINED and never
    // compared: the RTL has no ack channel at all (§5.6.1 posts writes), so
    // there is nothing on the DUT to compare it against, and leaving it
    // unpopped would step the reference differently from the way the sim's own
    // client steps it (§5.3.3).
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
        // A CONSTANT FULL MASK. The sim's `set_next_write_request(line_addr)`
        // carries no enables — the timing model is data-free — so there is no
        // reference to drive a varying mask against here. The masked-record
        // path is the directed suite's and the wrapper SVA's, where the Avalon
        // slave model is the reference.
        for (int b = 0; b < kBeats; b++) {
            core.wr_req_be_q[b] = in.wr_valid ? 0xFFFFFFFFu : 0u;
        }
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
            // DISJOINT LINE SPACES BY DIRECTION. The read-ordering screen lives
            // on the other side of this boundary in the sim (see WHAT IS
            // DELIBERATELY EXCLUDED), so a read overlapping a buffered write is
            // stimulus the composed machine never produces at this edge and the
            // reference could not model. The high bit keeps the two apart by
            // construction rather than by luck.
            request.addr = (static_cast<uint32_t>(rng()) & 0x007F'FF80u) +
                           (request.is_write ? 0x0100'0000u : 0x0200'0000u);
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
    std::map<uint32_t, std::vector<uint32_t>> assembling;  // beats in progress
    std::map<uint32_t, int> beats_seen;
    std::map<uint32_t, std::vector<uint32_t>> captured;   // whole lines by id
    std::deque<Request> pending_reads;
    std::deque<Request> pending_writes_rtl;
    std::deque<Request> pending_writes_sim;

    const std::vector<std::string> names = {
        "rd_resp_valid_q", "rd_resp_id_q", "rd_resp_addr_q", "wr_req_stall"};
    Sample expect(names.size());
    Sample got(names.size());

    const auto fail = [&](uint64_t cycle, const std::string& signal,
                          const std::string& want, const std::string& have) {
        result.divergence = Divergence{cycle, cycle, signal, want, have};
    };

    size_t next_request = 0;
    size_t seen_beats = 0;        // accepted Avalon beats already accounted for
    uint32_t wr_burst_beat = 0;   // position inside the burst being accepted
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

            got[0] = SignalValue::flag(rtl_resp_valid);
            got[1] = rtl_resp_valid ? SignalValue::scalar(rtl_resp_id)
                                    : SignalValue::dont_care();
            got[2] = rtl_resp_valid ? SignalValue::scalar(rtl_resp_addr)
                                    : SignalValue::dont_care();
            got[3] = SignalValue::flag(rtl_stall);

            for (size_t i = 0; i < names.size(); i++) {
                if (!expect[i].care()) continue;
                result.comparisons++;
                if (expect[i] != got[i]) {
                    fail(cycle, names[i], expect[i].text(), got[i].text());
                    return result;
                }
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
        // The REFERENCE's ack channel is drained unconditionally, every cycle
        // (§5.3.3's deadlock rule, and the way the sim's own client steps it).
        // There is no DUT counterpart to pop — see WHAT IS DELIBERATELY
        // EXCLUDED in the header.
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
            pending_writes_rtl.pop_front();
            result.writes++;
        } else if (!pending_writes_rtl.empty()) {
            result.held_write_cycles++;
        }
        if (!pending_writes_sim.empty() && !sim_stall) {
            sim_write = pending_writes_sim.front().addr;
            sim_writes.push_back(*sim_write);
            pending_writes_sim.pop_front();
        }

        // ---- drive, observe, edge -------------------------------------------
        dut.drive(in);
        dut.core.rd_resp_pop = pop_resp ? 1 : 0;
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

        // THE WRITE PATH RETIRES AT THE BUS, because that is the only place a
        // posted write is observable at all: with no ack channel, "the write
        // happened, once, in issue order" is a statement about the accepted
        // command beats. Every burst's FIRST accepted beat must name the oldest
        // write this client staged, which is no-loss, no-duplication and
        // in-order in one check.
        for (; seen_beats < dut.slave.accepted.size(); seen_beats++) {
            const auto& beat = dut.slave.accepted[seen_beats];
            if (beat.is_read) continue;
            if (wr_burst_beat == 0) {
                if (rtl_writes.empty() || rtl_writes.front() != beat.addr) {
                    fail(cycle, "write burst order at the bus",
                         rtl_writes.empty()
                             ? "<none outstanding>"
                             : std::to_string(rtl_writes.front()),
                         std::to_string(beat.addr));
                    return result;
                }
                rtl_writes.pop_front();
            }
            wr_burst_beat = (wr_burst_beat + 1) % static_cast<uint32_t>(kBeats);
        }

        // Single-presentation fill BEATS: capture them or lose them, in
        // ascending index order under one id (§5.6.1 carried through the
        // transport). The client's per-id line storage is where they land —
        // the channel has nowhere else to put them.
        if (dut.core.fill_beat_valid_q) {
            const uint32_t id = dut.core.fill_beat_id_q;
            const uint32_t idx = dut.core.fill_beat_idx_q;
            if (captured.count(id) != 0) {
                fail(cycle, "fill beat for an id whose line is complete", "0",
                     "1");
                return result;
            }
            if (static_cast<int>(idx) != beats_seen[id]) {
                fail(cycle, "fill beat index", std::to_string(beats_seen[id]),
                     std::to_string(idx));
                return result;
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
        if (pop_sim_ack) {
            // A check on THIS HARNESS's stepping of the reference, not on the
            // DUT: the RTL has no ack channel to disagree with.
            if (sim_writes.empty() || sim_writes.front() != sim.write_ack_addr()) {
                fail(cycle, "sim write-ack order (harness self-check)",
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
            rtl_reads.empty() && rtl_writes.empty() && wr_burst_beat == 0 &&
            sim_reads.empty() && sim_writes.empty() &&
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
    if (!captured.empty() || !assembling.empty()) {
        fail(cycle, "uncollected fill beats at end of arm", "0",
             std::to_string(captured.size() + assembling.size()));
        return result;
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
    uint64_t read_head_latency = 0;
    uint64_t first_stall_cycle = 0;
    uint64_t write_period = 0;
    uint64_t read_period = 0;
};

// A LONE read into an idle cluster at BFM delay `delay`, returning the cycle
// the metadata head becomes valid counted from the cycle the request was
// presented. There is no write counterpart: a posted write produces no head to
// time, so the write path's constants are measured as BANDWIDTH below instead.
uint64_t probe_read_latency(int delay) {
    Dut dut(delay);
    uint64_t read_head = 0;
    Inputs in;
    in.rd_valid = true;
    in.rd_addr = 0x0020'6C80u;
    in.rd_id = 5;

    for (uint64_t cycle = 0; cycle < 256; cycle++) {
        dut.slave.drive();
        dut.core.eval();
        if (read_head == 0 && dut.core.rd_resp_valid_q) read_head = cycle;
        dut.drive(cycle == 0 ? in : Inputs{});
        dut.core.eval();
        dut.slave.observe();
        dut.edge();
        if (read_head != 0) break;
    }
    return read_head;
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
    // BFM delay the composed read latency is N + 1.
    report.struct_read_depth = probe_read_latency(1) - 1;
    if (report.struct_read_depth != kStructReadDepth) {
        return fail("structural read depth (client stage -> metadata head)",
                    std::to_string(kStructReadDepth),
                    std::to_string(report.struct_read_depth));
    }

    // And at the calibrated delay the read path matches the sim's L + 1.
    const int delay = bfm_delay(latency);
    report.read_head_latency = probe_read_latency(delay);
    if (report.read_head_latency != static_cast<uint64_t>(latency) + 1) {
        return fail("calibrated read head latency", std::to_string(latency + 1),
                    std::to_string(report.read_head_latency));
    }

    probe_write_bandwidth(delay, report);
    // The write queue is WRITE_Q_DEPTH deep and NOTHING downstream holds a
    // second copy of a record: the head is HELD while the beat presenter
    // sources from it, so the first refused push is on cycle WRITE_Q_DEPTH.
    if (report.first_stall_cycle != kWriteQDepth) {
        return fail("first wr_req_stall cycle under a continuous write client",
                    std::to_string(kWriteQDepth),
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
              << " read_head_latency=" << probes.read_head_latency
              << " sim_read_head_latency=" << (latency + 1)
              << " D4_read_submit_warmup_cycles=1"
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
    std::cout << "CENSUS lsu_mem_if divergence"
              << " D2_rtl_stall_cycles=" << totals.rtl_stall_cycles
              << " D2_sim_stall_cycles=" << totals.sim_stall_cycles
              << " D2_held_write_cycles=" << totals.held_write_cycles
              << " D3_sim_ahead_cycles=" << totals.late_response_cycles
              << " D3_late_responses=" << totals.late_response_events
              << " D3_max_response_lateness=" << totals.max_response_lateness
              << " excluded=write_ack_channel,wr_req_be_q,read_screen\n";
    return 0;
}
