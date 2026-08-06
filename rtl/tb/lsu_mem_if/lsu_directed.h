// lsu_directed.h — the directed L1 scenarios for the composed external-memory
// path (rtl/core/lsu_mem_cluster.sv = lsu_mem_if + mem_bus_wrapper), shared by
// the real-unit suite (tb_lsu_mem_if_directed.cpp) and by the mutation gate
// (tb_lsu_mem_if_mutant.cpp), which runs the SAME scenarios against a
// deliberately broken copy of the transport.
//
// The DUT is the composition rather than the transport alone for the reason the
// smoke suite gives: the client face is only meaningful against a real bus —
// the response pairing, the ack pairing and the read-over-write arbitration are
// all statements about what the Avalon face does in response to what the client
// face was told.
//
// REFERENCE: spec §5.3.3 / §5.3.4 / §5.6 / §5.6.1 and the two module headers,
// through the shared Avalon slave model (tb/mem_common/). The clauses this file
// restates as arithmetic:
//
//   read slot        unconditional acceptance, no backward wire — legal by
//                    construction from the §5.3.4 id ceiling, so MAX_READ_IDS
//                    reads staged on consecutive cycles must ALL reach the bus.
//   wr_req_stall     combinational, the write queue's full_q: acceptance stops
//                    after WRITE_Q_DEPTH + 2 back-to-back writes (queue, plus
//                    the command register, plus the bus engine), a refused
//                    write is held by the client and taken exactly once when
//                    the stall clears, and the sustained acceptance period is
//                    the burst's LINE_BEATS + 1 cycles.
//   arbitration      reads strictly over writes onto the single command
//                    channel, and never a preemption of a command in flight.
//   metadata queue   show-ahead head, popped at leisure: an unpopped head is
//                    STABLE and completions queue behind it.
//   fill data        one single-cycle id-tagged presentation per line, aligned
//                    with the metadata push on its first cycle.
//   write acks       at most one per burst, in issue order, carrying the line
//                    address that write retires.
//
// Nothing here is derived from observed DUT behavior, and no claim rests on the
// functional content of a register the sim would have filled anyway: every
// check below is a cycle relation or an ordering at the two faces.
#pragma once

#include "catch.hpp"

#include "avalon_slave.h"

#include <cstdint>
#include <map>
#include <vector>

namespace lsu_tb {

using rtl_tb::AcceptedBeat;
using rtl_tb::AvalonSlave;
using rtl_tb::FixedLatencyMode;
using rtl_tb::kAvlWords;
using rtl_tb::kBeAll;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;

constexpr int kMaxReadIds = 12;  // lsu_pkg::MAX_READ_IDS
constexpr int kWriteQDepth = 4;  // lsu_pkg::WRITE_Q_DEPTH

// One operation as it appears on the Avalon command face, with the cycle its
// first beat was accepted: a read is one beat, a write is kBeats beats at one
// address.
struct Op {
    bool is_read = false;
    uint32_t addr = 0;
    uint64_t cycle = 0;
    size_t first_beat = 0;
};

struct Pop {
    uint64_t cycle = 0;
    uint32_t id = 0;
    uint32_t addr = 0;
};

struct Fill {
    uint64_t cycle = 0;
    uint32_t id = 0;
};

inline uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

inline std::vector<uint32_t> random_line(uint32_t& state) {
    std::vector<uint32_t> v(static_cast<size_t>(kLineWords));
    for (auto& w : v) w = next_rand(state);
    return v;
}

template <typename Dut>
class Bench {
public:
    Dut dut;
    AvalonSlave<Dut> slave;
    uint64_t cycle = 0;

    // Client policy.
    bool pop_meta = true;  // pop a metadata head the cycle it appears
    // Acks are ALWAYS drained: §5.3.3's deadlock rule, one per cycle, every
    // cycle. A scenario never turns this off.

    // Bus face.
    std::vector<AcceptedBeat> accepted;
    std::vector<uint64_t> accepted_cycles;

    // Client face.
    std::vector<Pop> popped_meta;
    std::vector<Pop> ack_pops;
    std::vector<Fill> fills;
    std::vector<uint64_t> meta_valid_cycles;
    std::vector<uint64_t> stall_cycles;
    std::map<uint32_t, std::vector<uint32_t>> captured;  // fill lines by id

    // The head as it stood on the previous cycle, for the show-ahead stability
    // claim.
    bool prev_meta_valid = false;
    uint32_t prev_meta_id = 0;
    uint32_t prev_meta_addr = 0;
    bool prev_meta_popped = false;

    Bench(uint32_t seed, int wait_pct, int gap_pct, int lat)
        : slave(dut, seed, wait_pct, gap_pct, lat) {
        reset();
    }
    explicit Bench(int delay) : slave(dut, FixedLatencyMode{delay}) { reset(); }

    void reset() {
        idle();
        dut.rd_resp_pop = 0;
        dut.wr_ack_pop = 0;
        slave.quiesce_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    void idle() {
        dut.rd_req_valid_q = 0;
        dut.rd_req_addr_q = 0;
        dut.rd_req_id_q = 0;
        dut.wr_req_valid_q = 0;
        dut.wr_req_addr_q = 0;
        for (int w = 0; w < kLineWords; w++) dut.wr_req_data_q[w] = 0;
    }

    void present_read(uint32_t addr, uint32_t id) {
        dut.rd_req_valid_q = 1;
        dut.rd_req_addr_q = addr;
        dut.rd_req_id_q = static_cast<uint8_t>(id);
    }

    void present_write(uint32_t addr, const std::vector<uint32_t>& data) {
        dut.wr_req_valid_q = 1;
        dut.wr_req_addr_q = addr;
        for (int w = 0; w < kLineWords; w++) {
            dut.wr_req_data_q[w] = data[static_cast<size_t>(w)];
        }
    }

    void withdraw_read() { dut.rd_req_valid_q = 0; }
    void withdraw_write() { dut.wr_req_valid_q = 0; }

    // One full cycle. The invariants checked here hold on EVERY cycle of every
    // scenario:
    //   - rd_slot_staged is the read slot's own claim, combinationally (the
    //     transport header's AMBIGUITY 1);
    //   - an unpopped metadata head is STABLE — the show-ahead / pop-at-leisure
    //     contract, which is what lets the §5.3.4 id-range client leave a head
    //     it does not own standing;
    //   - the single-presentation fill channel never presents twice for one
    //     live id.
    void tick() {
        slave.drive();
        dut.eval();

        REQUIRE(static_cast<int>(dut.rd_slot_staged)
                == static_cast<int>(dut.rd_req_valid_q));

        const bool meta_valid = dut.rd_resp_valid_q != 0;
        const uint32_t meta_id = dut.rd_resp_id_q;
        const uint32_t meta_addr = dut.rd_resp_addr_q;
        if (prev_meta_valid && !prev_meta_popped) {
            REQUIRE(meta_valid);
            REQUIRE(meta_id == prev_meta_id);
            REQUIRE(meta_addr == prev_meta_addr);
        }
        if (meta_valid) meta_valid_cycles.push_back(cycle);
        if (dut.wr_req_stall) stall_cycles.push_back(cycle);

        const bool do_meta_pop = meta_valid && pop_meta;
        const bool do_ack_pop = dut.wr_ack_valid_q != 0;
        dut.rd_resp_pop = do_meta_pop ? 1 : 0;
        dut.wr_ack_pop = do_ack_pop ? 1 : 0;
        dut.eval();

        const size_t before = slave.accepted.size();
        slave.observe();
        if (!slave.error.empty()) FAIL(slave.error);
        if (slave.accepted.size() != before) {
            accepted.push_back(slave.accepted.back());
            accepted_cycles.push_back(cycle);
        }

        // Single-presentation fill data: capture it or lose it.
        if (dut.fill_data_valid_q) {
            const uint32_t id = dut.fill_data_id_q;
            REQUIRE(captured.count(id) == 0);
            std::vector<uint32_t> line(static_cast<size_t>(kLineWords));
            for (int w = 0; w < kLineWords; w++) {
                line[static_cast<size_t>(w)] = dut.fill_data_q[w];
            }
            captured.emplace(id, std::move(line));
            fills.push_back(Fill{cycle, id});
        }

        if (do_meta_pop) {
            // The split's usability claim, in its strongest form: the line for
            // this id arrived no later than its metadata became poppable, and
            // it is the line the popped ADDRESS names.
            REQUIRE(captured.count(meta_id) == 1);
            REQUIRE(captured[meta_id] == rtl_tb::expected_line(meta_addr));
            captured.erase(meta_id);
            popped_meta.push_back(Pop{cycle, meta_id, meta_addr});
        }
        if (do_ack_pop) {
            ack_pops.push_back(Pop{cycle, 0, dut.wr_ack_addr_q});
        }

        prev_meta_valid = meta_valid;
        prev_meta_id = meta_id;
        prev_meta_addr = meta_addr;
        prev_meta_popped = do_meta_pop;

        dut.clk = 1;
        dut.eval();
        slave.post_edge();
        dut.rd_resp_pop = 0;
        dut.wr_ack_pop = 0;
        dut.clk = 0;
        dut.eval();
        cycle++;
    }

    void run(int cycles) {
        for (int i = 0; i < cycles; i++) tick();
    }

    // Stage a read for exactly one cycle: there is no backward wire on this
    // slot, so acceptance is unconditional by construction.
    uint64_t stage_read(uint32_t addr, uint32_t id) {
        present_read(addr, id);
        const uint64_t at = cycle;
        tick();
        withdraw_read();
        return at;
    }

    // Present a write and HOLD it — unchanged, as the client contract requires
    // — until a cycle on which `wr_req_stall` is clear. Returns that cycle.
    uint64_t stage_write(uint32_t addr, const std::vector<uint32_t>& data) {
        present_write(addr, data);
        for (int guard = 0; guard < 600; guard++) {
            dut.eval();
            const bool taken = !dut.wr_req_stall;
            const uint64_t at = cycle;
            tick();
            if (taken) {
                withdraw_write();
                return at;
            }
        }
        FAIL("write never accepted");
        return 0;
    }

    // The bus face, collapsed into operations, with each one's cycle.
    std::vector<Op> ops() const {
        std::vector<Op> out;
        size_t i = 0;
        while (i < accepted.size()) {
            Op op;
            op.first_beat = i;
            op.cycle = accepted_cycles[i];
            op.addr = accepted[i].addr;
            op.is_read = accepted[i].is_read;
            if (op.is_read) {
                REQUIRE(accepted[i].burstcount == static_cast<uint32_t>(kBeats));
                i++;
            } else {
                REQUIRE(i + static_cast<size_t>(kBeats) <= accepted.size());
                for (int b = 0; b < kBeats; b++) {
                    const AcceptedBeat& beat = accepted[i + static_cast<size_t>(b)];
                    REQUIRE(!beat.is_read);
                    REQUIRE(beat.addr == op.addr);
                    REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
                    REQUIRE(beat.byteenable == kBeAll);
                }
                i += static_cast<size_t>(kBeats);
            }
            out.push_back(op);
        }
        return out;
    }

    void check_write_payload(size_t first_beat,
                             const std::vector<uint32_t>& line) const {
        for (int b = 0; b < kBeats; b++) {
            const AcceptedBeat& beat = accepted[first_beat + static_cast<size_t>(b)];
            for (int w = 0; w < kAvlWords; w++) {
                REQUIRE(beat.wdata[static_cast<size_t>(w)]
                        == line[static_cast<size_t>(b * kAvlWords + w)]);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

// RESET: every registered client-face output is cleared, the backward stall is
// clear, and the transport produces no bus traffic of its own.
template <typename Dut>
inline void scenario_reset() {
    Bench<Dut> bench(/*delay=*/1);
    for (int i = 0; i < 12; i++) {
        REQUIRE(bench.dut.rd_resp_valid_q == 0);
        REQUIRE(bench.dut.fill_data_valid_q == 0);
        REQUIRE(bench.dut.wr_ack_valid_q == 0);
        REQUIRE(bench.dut.wr_req_stall == 0);
        REQUIRE(bench.dut.rd_slot_staged == 0);
        REQUIRE(bench.dut.avl_read == 0);
        REQUIRE(bench.dut.avl_write == 0);
        bench.tick();
    }
    REQUIRE(bench.accepted.empty());
    REQUIRE(bench.popped_meta.empty());
    REQUIRE(bench.fills.empty());
}

// THE READ SLOT NEVER STALLS. MAX_READ_IDS reads staged on MAX_READ_IDS
// CONSECUTIVE cycles — the id ceiling that makes unconditional acceptance legal
// — must all reach the bus, in issue order, and return paired with their own
// ids and addresses. A transport that silently dropped one would leave an MSHR
// allocated forever, which is why there is no backward wire to check instead.
template <typename Dut>
inline void scenario_read_slot_never_stalls() {
    // Long enough that every command is issued before the first line returns.
    Bench<Dut> bench(/*delay=*/80);
    std::vector<uint32_t> addrs;
    for (int i = 0; i < kMaxReadIds; i++) {
        addrs.push_back(0x0400'0000u + static_cast<uint32_t>(i) * 0x180u);
    }

    for (int i = 0; i < kMaxReadIds; i++) {
        bench.present_read(addrs[static_cast<size_t>(i)],
                           static_cast<uint32_t>(i));
        bench.tick();
    }
    bench.withdraw_read();

    // Nothing on this path can refuse a read, so all twelve are in flight.
    bench.run(40);
    auto ops = bench.ops();
    REQUIRE(ops.size() == static_cast<size_t>(kMaxReadIds));
    for (int i = 0; i < kMaxReadIds; i++) {
        INFO("command " << i);
        REQUIRE(ops[static_cast<size_t>(i)].is_read);
        REQUIRE(ops[static_cast<size_t>(i)].addr == addrs[static_cast<size_t>(i)]);
    }
    REQUIRE(bench.fills.empty());  // the bus has not returned anything yet

    bench.run(80 + kMaxReadIds * (kBeats + 4) + 32);

    REQUIRE(bench.popped_meta.size() == static_cast<size_t>(kMaxReadIds));
    for (int i = 0; i < kMaxReadIds; i++) {
        INFO("completion " << i);
        REQUIRE(bench.popped_meta[static_cast<size_t>(i)].id
                == static_cast<uint32_t>(i));
        REQUIRE(bench.popped_meta[static_cast<size_t>(i)].addr
                == addrs[static_cast<size_t>(i)]);
    }
    // One fill presentation per line, and the port's return ceiling holds at
    // the client face too: lines cannot arrive closer than LINE_BEATS apart.
    REQUIRE(bench.fills.size() == static_cast<size_t>(kMaxReadIds));
    for (size_t i = 1; i < bench.fills.size(); i++) {
        REQUIRE(bench.fills[i].cycle - bench.fills[i - 1].cycle
                >= static_cast<uint64_t>(kBeats));
    }
    REQUIRE(bench.captured.empty());
    REQUIRE(bench.ack_pops.empty());
    REQUIRE(bench.stall_cycles.empty());  // the write path never moved
}

// wr_req_stall IS the write queue's full_q, and a refused write is held rather
// than dropped: a client presenting continuously is taken on consecutive cycles
// until the queue plus the command register plus the bus engine are all full —
// WRITE_Q_DEPTH + 2 writes — and thereafter at exactly the burst period.
template <typename Dut>
inline void scenario_write_stall_gate() {
    Bench<Dut> bench(/*delay=*/2);
    uint32_t rng = 0x0DDBA11u;
    std::vector<uint32_t> addrs;
    std::vector<std::vector<uint32_t>> lines;
    const int writes = kWriteQDepth + 8;
    for (int i = 0; i < writes; i++) {
        addrs.push_back(0x0500'0000u + static_cast<uint32_t>(i) * 0x80u);
        lines.push_back(random_line(rng));
    }

    // Present continuously: a new write goes up the moment the previous one is
    // taken, so the queue is under maximum pressure from cycle one.
    std::vector<uint64_t> taken_cycles;
    int taken = 0;
    bench.present_write(addrs[0], lines[0]);
    for (int guard = 0; guard < 800 && taken < writes; guard++) {
        bench.dut.eval();
        const bool stall = bench.dut.wr_req_stall != 0;
        const uint64_t at = bench.cycle;
        bench.tick();
        if (!stall) {
            taken_cycles.push_back(at);
            taken++;
            if (taken < writes) {
                bench.present_write(addrs[static_cast<size_t>(taken)],
                                    lines[static_cast<size_t>(taken)]);
            } else {
                bench.withdraw_write();
            }
        }
    }
    REQUIRE(taken == writes);

    // The queue's exact capacity, measured as acceptances before the first
    // refusal: WRITE_Q_DEPTH entries, plus the one the arbiter moved into the
    // command register, plus the one the bus engine is playing.
    REQUIRE(!bench.stall_cycles.empty());
    const uint64_t first_stall = bench.stall_cycles.front();
    int before_first_stall = 0;
    for (const uint64_t c : taken_cycles) {
        if (c < first_stall) before_first_stall++;
    }
    REQUIRE(before_first_stall == kWriteQDepth + 2);
    REQUIRE(taken_cycles[static_cast<size_t>(before_first_stall - 1)]
            == first_stall - 1);
    // ...and those first acceptances really were back to back, so the count
    // above is a capacity rather than a rate.
    for (int i = 1; i < before_first_stall; i++) {
        REQUIRE(taken_cycles[static_cast<size_t>(i)]
                == taken_cycles[static_cast<size_t>(i - 1)] + 1);
    }
    // In the steady state the client is admitted exactly once per burst.
    for (size_t i = static_cast<size_t>(before_first_stall) + 1;
         i < taken_cycles.size(); i++) {
        INFO("acceptance " << i);
        REQUIRE(taken_cycles[i] - taken_cycles[i - 1]
                == static_cast<uint64_t>(kBeats) + 1);
    }

    bench.run(writes * (kBeats + 4) + 64);

    // No loss, no duplication, in order, with each burst's own payload — the
    // hold-under-stall claim checked at the far face rather than at a counter.
    auto ops = bench.ops();
    REQUIRE(ops.size() == static_cast<size_t>(writes));
    for (size_t i = 0; i < ops.size(); i++) {
        INFO("burst " << i);
        REQUIRE(!ops[i].is_read);
        REQUIRE(ops[i].addr == addrs[i]);
        bench.check_write_payload(ops[i].first_beat, lines[i]);
    }
    // Every write acked once, in issue order, carrying its own line address,
    // and never two acks closer than a burst apart.
    REQUIRE(bench.ack_pops.size() == static_cast<size_t>(writes));
    for (size_t i = 0; i < bench.ack_pops.size(); i++) {
        INFO("ack " << i);
        REQUIRE(bench.ack_pops[i].addr == addrs[i]);
        if (i > 0) {
            REQUIRE(bench.ack_pops[i].cycle - bench.ack_pops[i - 1].cycle
                    >= static_cast<uint64_t>(kBeats) + 1);
        }
    }
}

// ARBITRATION, with exactly two contenders in the same cycle: a read and a
// write staged together into an idle transport. The read must reach the bus
// first, and the write's burst may not begin before it.
template <typename Dut>
inline void scenario_read_over_write_same_cycle() {
    Bench<Dut> bench(/*delay=*/3);
    uint32_t rng = 0xA5C0u;
    const std::vector<uint32_t> line = random_line(rng);
    const uint32_t waddr = 0x0600'0000u;
    const uint32_t raddr = 0x0611'0080u;

    bench.dut.eval();
    REQUIRE(bench.dut.wr_req_stall == 0);
    bench.present_write(waddr, line);
    bench.present_read(raddr, 3);
    bench.tick();
    bench.withdraw_read();
    bench.withdraw_write();

    bench.run(80);

    auto ops = bench.ops();
    REQUIRE(ops.size() == 2);
    REQUIRE(ops[0].is_read);
    REQUIRE(ops[0].addr == raddr);
    REQUIRE(!ops[1].is_read);
    REQUIRE(ops[1].addr == waddr);
    REQUIRE(ops[1].cycle > ops[0].cycle);
    bench.check_write_payload(ops[1].first_beat, line);

    REQUIRE(bench.popped_meta.size() == 1);
    REQUIRE(bench.popped_meta[0].id == 3u);
    REQUIRE(bench.popped_meta[0].addr == raddr);
    REQUIRE(bench.ack_pops.size() == 1);
    REQUIRE(bench.ack_pops[0].addr == waddr);
}

// ...and the other half of the arbitration rule: a command IN FLIGHT is never
// preempted. With one write burst playing and further writes queued behind it,
// a read staged mid-burst goes out AFTER the burst completes and BEFORE the
// queued writes — never inside the burst.
template <typename Dut>
inline void scenario_read_never_preempts_a_burst() {
    Bench<Dut> bench(/*delay=*/3);
    uint32_t rng = 0x5150u;
    std::vector<uint32_t> waddrs;
    std::vector<std::vector<uint32_t>> lines;
    for (int i = 0; i < 3; i++) {
        waddrs.push_back(0x0700'0000u + static_cast<uint32_t>(i) * 0x80u);
        lines.push_back(random_line(rng));
    }
    for (int i = 0; i < 3; i++) {
        bench.stage_write(waddrs[static_cast<size_t>(i)],
                          lines[static_cast<size_t>(i)]);
    }

    // Wait until the first burst is genuinely mid-flight (at least one beat
    // accepted, not yet all four), then stage the read.
    for (int guard = 0; guard < 200; guard++) {
        if (!bench.accepted.empty()
            && bench.accepted.size() < static_cast<size_t>(kBeats)) {
            break;
        }
        bench.tick();
    }
    REQUIRE(!bench.accepted.empty());
    REQUIRE(bench.accepted.size() < static_cast<size_t>(kBeats));
    const uint32_t raddr = 0x0733'0080u;
    bench.stage_read(raddr, 7);

    bench.run(200);

    auto ops = bench.ops();
    REQUIRE(ops.size() == 4);
    // The burst that was in flight went out first and was not preempted.
    REQUIRE(!ops[0].is_read);
    REQUIRE(ops[0].addr == waddrs[0]);

    // The read then overtakes the writes that are still QUEUED. The arbiter's
    // rule is stated over the queue HEADS (lsu_mem_if's arbitration section),
    // and the handoff to the wrapper is REGISTERED, so exactly one write can
    // already have left the queue for the command register when the read
    // arrives -- it goes out ahead of the read. That one command is the bound
    // this checks: a read staged mid-burst may sit behind the in-flight burst
    // and at most one handed-off write, never behind the queue.
    size_t read_index = ops.size();
    int reads = 0;
    for (size_t i = 0; i < ops.size(); i++) {
        if (ops[i].is_read) {
            reads++;
            read_index = i;
        }
    }
    REQUIRE(reads == 1);
    REQUIRE(ops[read_index].addr == raddr);
    REQUIRE(read_index >= 1);  // never preempts the burst in flight
    REQUIRE(read_index <= 2);  // never behind more than the one handed-off write
    // The writes kept their own order whatever the read did.
    std::vector<uint32_t> bus_writes;
    for (const Op& op : ops) {
        if (!op.is_read) bus_writes.push_back(op.addr);
    }
    REQUIRE(bus_writes == waddrs);
    // The first burst's four beats are contiguous accepted beats: no command
    // of any kind was interleaved into it.
    for (int b = 1; b < kBeats; b++) {
        REQUIRE(bench.accepted_cycles[static_cast<size_t>(b)]
                == bench.accepted_cycles[static_cast<size_t>(b - 1)] + 1);
    }
    REQUIRE(ops[read_index].cycle
            > bench.accepted_cycles[static_cast<size_t>(kBeats) - 1]);

    REQUIRE(bench.popped_meta.size() == 1);
    REQUIRE(bench.popped_meta[0].addr == raddr);
    REQUIRE(bench.ack_pops.size() == 3);
    for (size_t i = 0; i < 3; i++) {
        REQUIRE(bench.ack_pops[i].addr == waddrs[i]);
    }
}

// THE METADATA / DATA SPLIT. The fill channel presents each line ONCE, on the
// same cycle its metadata is pushed, and the metadata head then stands
// untouched for as long as the client leaves it — with later completions
// queueing behind it and their own fills still arriving on time.
template <typename Dut>
inline void scenario_split_and_pop_at_leisure() {
    Bench<Dut> bench(/*delay=*/5);
    bench.pop_meta = false;  // the client is busy: nothing is popped

    std::vector<uint32_t> addrs;
    for (int i = 0; i < 6; i++) {
        addrs.push_back(0x0800'0000u + static_cast<uint32_t>(i) * 0x200u);
    }
    for (int i = 0; i < 6; i++) {
        bench.stage_read(addrs[static_cast<size_t>(i)],
                         static_cast<uint32_t>(i));
        bench.run(2);
    }

    bench.run(200);

    // Every line was presented exactly once on the data channel and captured
    // by id; none was presented twice (the tick() invariant), and none is
    // missing.
    REQUIRE(bench.fills.size() == 6u);
    REQUIRE(bench.captured.size() == 6u);
    for (int i = 0; i < 6; i++) {
        INFO("line " << i);
        REQUIRE(bench.captured.count(static_cast<uint32_t>(i)) == 1);
        REQUIRE(bench.captured[static_cast<uint32_t>(i)]
                == rtl_tb::expected_line(addrs[static_cast<size_t>(i)]));
    }
    // The head is the OLDEST completion and has not moved for the whole window
    // (the per-cycle stability invariant), while five more sat behind it.
    REQUIRE(bench.dut.rd_resp_valid_q == 1);
    REQUIRE(bench.dut.rd_resp_id_q == 0u);
    REQUIRE(bench.dut.rd_resp_addr_q == addrs[0]);
    REQUIRE(bench.popped_meta.empty());
    // The first metadata head appeared on the same cycle as the first fill:
    // the two halves are aligned on their first cycle, which is what lets a
    // client with an empty queue see both together.
    REQUIRE(!bench.meta_valid_cycles.empty());
    REQUIRE(bench.meta_valid_cycles.front() == bench.fills.front().cycle);

    // Now drain: the queue empties in completion order, one pop per cycle.
    bench.pop_meta = true;
    bench.run(32);
    REQUIRE(bench.popped_meta.size() == 6u);
    for (int i = 0; i < 6; i++) {
        INFO("pop " << i);
        REQUIRE(bench.popped_meta[static_cast<size_t>(i)].id
                == static_cast<uint32_t>(i));
        REQUIRE(bench.popped_meta[static_cast<size_t>(i)].addr
                == addrs[static_cast<size_t>(i)]);
        if (i > 0) {
            REQUIRE(bench.popped_meta[static_cast<size_t>(i)].cycle
                    == bench.popped_meta[static_cast<size_t>(i - 1)].cycle + 1);
        }
    }
    REQUIRE(bench.dut.rd_resp_valid_q == 0);
}

// Mixed traffic under a waitrequest storm with inter-beat gaps: the two
// completion channels stay paired with their own issue orders while the bus
// reorders nothing. This is the ordering claim at its widest, and the one
// scenario here whose stimulus is randomized.
template <typename Dut>
inline void scenario_mixed_storm() {
    for (uint32_t seed : {11u, 29u}) {
        Bench<Dut> bench(seed, /*wait_pct=*/45, /*gap_pct=*/35, /*lat=*/4);
        uint32_t rng = seed * 2654435761u;
        std::vector<std::pair<uint32_t, uint32_t>> expect_reads;  // (id, addr)
        std::vector<uint32_t> expect_writes;
        std::vector<bool> id_live(kMaxReadIds, false);
        size_t reclaimed = 0;

        for (int op = 0; op < 30; op++) {
            // Reclaim the ids whose metadata was popped since the last look.
            // Each pop is consumed exactly once — a cumulative rescan would
            // mark a re-staged id reclaimable off its EARLIER pop.
            for (; reclaimed < bench.popped_meta.size(); reclaimed++) {
                id_live[bench.popped_meta[reclaimed].id] = false;
            }
            const bool is_write = (next_rand(rng) % 100u) < 45u;
            const uint32_t addr = (next_rand(rng) & 0x00FF'FF80u) + 0x0900'0000u;
            if (is_write) {
                std::vector<uint32_t> line = random_line(rng);
                bench.stage_write(addr, line);
                expect_writes.push_back(addr);
            } else {
                int id = -1;
                for (int i = 0; i < kMaxReadIds; i++) {
                    if (!id_live[static_cast<size_t>(i)]) {
                        id = i;
                        break;
                    }
                }
                if (id < 0) {
                    bench.run(8);
                    continue;
                }
                id_live[static_cast<size_t>(id)] = true;
                expect_reads.emplace_back(static_cast<uint32_t>(id), addr);
                bench.stage_read(addr, static_cast<uint32_t>(id));
            }
            bench.run(static_cast<int>(next_rand(rng) % 5u));
        }
        bench.run(3000);

        REQUIRE(bench.popped_meta.size() == expect_reads.size());
        for (size_t i = 0; i < expect_reads.size(); i++) {
            INFO("read " << i);
            REQUIRE(bench.popped_meta[i].id == expect_reads[i].first);
            REQUIRE(bench.popped_meta[i].addr == expect_reads[i].second);
        }
        REQUIRE(bench.ack_pops.size() == expect_writes.size());
        for (size_t i = 0; i < expect_writes.size(); i++) {
            INFO("write " << i);
            REQUIRE(bench.ack_pops[i].addr == expect_writes[i]);
        }
        REQUIRE(bench.captured.empty());
        // The bus saw the writes in their own order, whatever the reads did.
        auto ops = bench.ops();
        std::vector<uint32_t> bus_writes;
        for (const Op& op : ops) {
            if (!op.is_read) bus_writes.push_back(op.addr);
        }
        REQUIRE(bus_writes == expect_writes);
    }
}

}  // namespace lsu_tb
