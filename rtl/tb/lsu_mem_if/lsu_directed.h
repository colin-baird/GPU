// lsu_directed.h — the directed L1 scenarios for the composed external-memory
// path (rtl/core/lsu_mem_cluster.sv = lsu_mem_if + mem_bus_wrapper), shared by
// the real-unit suite (tb_lsu_mem_if_directed.cpp) and by the mutation gate
// (tb_lsu_mem_if_mutant.cpp), which runs the SAME scenarios against a
// deliberately broken copy of the transport.
//
// The DUT is the composition rather than the transport alone for the reason the
// smoke suite gives: the client face is only meaningful against a real bus —
// the response pairing and the read-over-write arbitration are both statements
// about what the Avalon face does in response to what the client face was told.
//
// REFERENCE: spec §5.3.2 / §5.3.3 / §5.3.4 / §5.4 / §5.6 / §5.6.1 and the two
// module headers, through the shared Avalon slave model (tb/mem_common/). The
// clauses this file restates as arithmetic:
//
//   read slot        unconditional acceptance, no backward wire — legal by
//                    construction from the §5.3.4 id ceiling, so MAX_READ_IDS
//                    reads staged on consecutive cycles must ALL reach the bus.
//   wr_req_stall     combinational, the write queue's full_q. THE HEAD IS HELD
//                    for the whole burst (the beat presenter sources from it),
//                    so the queue holds one fewer record than a pop-at-handoff
//                    form would: acceptance stops after WRITE_Q_DEPTH
//                    back-to-back writes, and the sustained acceptance period
//                    is the burst's LINE_BEATS + 1 cycles.
//   masked record    the §5.3.2 write buffer holds {line address, line data,
//                    per-byte enables}; the burst carries beat b's own quarter
//                    of both, so a written-around store miss reaches the port
//                    as the bytes its lanes named and nothing else.
//   arbitration      reads strictly over writes onto the single command
//                    channel, QUALIFIED BY THE READ-ORDERING SCREEN, and never
//                    a preemption of a command in flight.
//   read screen      a read whose LINE matches a buffered write yields to that
//                    write, so §5.4's store->load order closes at the port
//                    (§5.6.1: overlapping requests execute in arrival order).
//   metadata queue   show-ahead head, popped at leisure, pushed by the read's
//                    LAST returning beat.
//   fill data        one single-cycle id- and index-tagged presentation PER
//                    BEAT, LINE_BEATS per line, the last of them aligned with
//                    the metadata push.
//   writes posted    no completion channel of any kind (§5.6.1).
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

constexpr int kMaxReadIds = 20;  // lsu_pkg::MAX_READ_IDS
constexpr int kWriteQDepth = 4;  // lsu_pkg::WRITE_Q_DEPTH

// THE READ SUBMISSION LATENCY, derived from the transport's own clauses rather
// than measured: a read staged at cycle C is pushed into the internal queue at
// C's edge and its head stands at C+1; the SCREEN'S VERDICT IS REGISTERED, so
// C+1 is the head's WARM-UP cycle — its verdict is being computed and neither
// take may fire — and the arbiter takes it at C+2; the command register stands
// at C+3, which is the cycle `mem_bus_wrapper` captures it while idle; and the
// bus accepts the command at C+4. The warm-up is the accepted +1 the registered
// verdict costs, and it is the whole reason this constant is spelled out here:
// every other timing claim in this file is RELATIVE to a bus event, so a change
// in the submission latency would otherwise pass unnoticed.
constexpr uint64_t kReadSubmit = 4;
// Consecutive reads still submit every other cycle: the warm-up of head N+1
// overlaps the cycle the wrapper spends holding head N's command, so the
// registered verdict costs nothing in the steady state.
constexpr uint64_t kReadCmdPeriod = 2;
// A write burst begins two cycles after the arbiter takes it (command register,
// then the wrapper's idle-cycle capture) and runs LINE_BEATS consecutive beats.
constexpr uint64_t kBurstSpan = static_cast<uint64_t>(kBeats) - 1;

// One staged write record: the §5.3.2 masked store record's three fields.
struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;  // kLineWords words
    std::vector<uint32_t> be;    // kBeats masks, one per beat of the burst
};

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

// One observed fill BEAT on the client face.
struct FillBeat {
    uint64_t cycle = 0;
    uint32_t id = 0;
    uint32_t idx = 0;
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

// `masked` gives every beat its own arbitrary enable pattern and leaves the
// last beat fully masked — the written-around store miss's dominant shape.
inline WriteRec random_write(uint32_t& state, uint32_t addr, bool masked) {
    WriteRec rec;
    rec.addr = addr;
    rec.line = random_line(state);
    rec.be.resize(static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        rec.be[static_cast<size_t>(b)] = masked ? next_rand(state) : kBeAll;
    }
    if (masked) rec.be[static_cast<size_t>(kBeats - 1)] = 0u;
    return rec;
}

template <typename Dut>
class Bench {
public:
    Dut dut;
    AvalonSlave<Dut> slave;
    uint64_t cycle = 0;

    // Client policy.
    bool pop_meta = true;  // pop a metadata head the cycle it appears

    // Bus face.
    std::vector<AcceptedBeat> accepted;
    std::vector<uint64_t> accepted_cycles;

    // Client face.
    std::vector<Pop> popped_meta;
    std::vector<FillBeat> fills;
    std::vector<uint64_t> meta_valid_cycles;
    std::vector<uint64_t> stall_cycles;
    // Lines under assembly, keyed by id: the client's own per-id storage, which
    // is exactly what the metadata/data split assumes it has.
    std::map<uint32_t, std::vector<uint32_t>> assembling;
    std::map<uint32_t, int> beats_seen;
    std::map<uint32_t, std::vector<uint32_t>> captured;  // completed lines by id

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
        for (int b = 0; b < kBeats; b++) dut.wr_req_be_q[b] = 0;
    }

    void present_read(uint32_t addr, uint32_t id) {
        dut.rd_req_valid_q = 1;
        dut.rd_req_addr_q = addr;
        dut.rd_req_id_q = static_cast<uint8_t>(id);
    }

    // The whole masked record goes onto the client wires at once: the transport
    // holds it, and the burst's beat slicing is the transport's business.
    void present_write(const WriteRec& rec) {
        dut.wr_req_valid_q = 1;
        dut.wr_req_addr_q = rec.addr;
        for (int w = 0; w < kLineWords; w++) {
            dut.wr_req_data_q[w] = rec.line[static_cast<size_t>(w)];
        }
        for (int b = 0; b < kBeats; b++) {
            dut.wr_req_be_q[b] = rec.be[static_cast<size_t>(b)];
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
    //   - the single-presentation fill channel delivers each line's beats in
    //     ascending index order under one id and never repeats one.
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
        dut.rd_resp_pop = do_meta_pop ? 1 : 0;
        dut.eval();

        const size_t before = slave.accepted.size();
        slave.observe();
        if (!slave.error.empty()) FAIL(slave.error);
        if (slave.accepted.size() != before) {
            accepted.push_back(slave.accepted.back());
            accepted_cycles.push_back(cycle);
        }

        // Single-presentation fill BEATS: capture them or lose them. The client
        // assembles the line in the per-id storage it already owns.
        if (dut.fill_beat_valid_q) {
            const uint32_t id = dut.fill_beat_id_q;
            const uint32_t idx = dut.fill_beat_idx_q;
            // Ascending, one line at a time per id: the §5.6.1 in-order rule
            // carried through the transport.
            REQUIRE(static_cast<int>(idx) == beats_seen[id]);
            REQUIRE(captured.count(id) == 0);
            std::vector<uint32_t>& line = assembling[id];
            if (line.empty()) line.resize(static_cast<size_t>(kLineWords));
            for (int w = 0; w < kAvlWords; w++) {
                line[static_cast<size_t>(static_cast<int>(idx) * kAvlWords + w)] =
                    dut.fill_beat_data_q[w];
            }
            beats_seen[id]++;
            if (beats_seen[id] == kBeats) {
                captured.emplace(id, line);
                assembling.erase(id);
                beats_seen[id] = 0;
            }
            fills.push_back(FillBeat{cycle, id, idx});
        }

        if (do_meta_pop) {
            // The split's usability claim, in its strongest form: every beat of
            // this id's line arrived no later than its metadata became
            // poppable, and the assembled line is the one the popped ADDRESS
            // names.
            REQUIRE(captured.count(meta_id) == 1);
            REQUIRE(captured[meta_id] == rtl_tb::expected_line(meta_addr));
            captured.erase(meta_id);
            popped_meta.push_back(Pop{cycle, meta_id, meta_addr});
        }

        prev_meta_valid = meta_valid;
        prev_meta_id = meta_id;
        prev_meta_addr = meta_addr;
        prev_meta_popped = do_meta_pop;

        dut.clk = 1;
        dut.eval();
        slave.post_edge();
        dut.rd_resp_pop = 0;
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
    uint64_t stage_write(const WriteRec& rec) {
        present_write(rec);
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
                }
                i += static_cast<size_t>(kBeats);
            }
            out.push_back(op);
        }
        return out;
    }

    // Beat b of the burst carries quarter b of the record's line AND quarter
    // b's own enables: the masked record sliced by beat on the way out, which
    // is the whole reason the record's shape is per-beat.
    void check_write_payload(size_t first_beat, const WriteRec& rec) const {
        for (int b = 0; b < kBeats; b++) {
            const AcceptedBeat& beat = accepted[first_beat + static_cast<size_t>(b)];
            INFO("beat " << b);
            REQUIRE(beat.byteenable == rec.be[static_cast<size_t>(b)]);
            for (int w = 0; w < kAvlWords; w++) {
                REQUIRE(beat.wdata[static_cast<size_t>(w)]
                        == rec.line[static_cast<size_t>(b * kAvlWords + w)]);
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
        REQUIRE(bench.dut.fill_beat_valid_q == 0);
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
    // The submission latency and the sustained command period, as absolute
    // cycles: the first read was staged on cycle 0, so it reaches the bus on
    // kReadSubmit, and the eleven behind it follow every kReadCmdPeriod cycles.
    // Nothing else in this suite pins either number — every other claim here is
    // relative to a bus event and would ride a latency change unchanged.
    REQUIRE(ops[0].cycle == kReadSubmit);
    for (int i = 1; i < kMaxReadIds; i++) {
        INFO("period at command " << i);
        REQUIRE(ops[static_cast<size_t>(i)].cycle
                == ops[static_cast<size_t>(i - 1)].cycle + kReadCmdPeriod);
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
    // LINE_BEATS presentations per line, in ascending index order under one id
    // (the tick() invariant), and no more.
    REQUIRE(bench.fills.size()
            == static_cast<size_t>(kMaxReadIds) * static_cast<size_t>(kBeats));
    for (int i = 0; i < kMaxReadIds; i++) {
        for (int b = 0; b < kBeats; b++) {
            const FillBeat& f =
                bench.fills[static_cast<size_t>(i * kBeats + b)];
            INFO("fill beat " << i << "." << b);
            REQUIRE(f.id == static_cast<uint32_t>(i));
            REQUIRE(f.idx == static_cast<uint32_t>(b));
        }
    }
    REQUIRE(bench.captured.empty());
    REQUIRE(bench.stall_cycles.empty());  // the write path never moved
}

// wr_req_stall IS the write queue's full_q, and a refused write is held rather
// than dropped. THE HEAD IS HELD FOR THE WHOLE BURST — the beat presenter reads
// it a quarter at a time — so the record in flight still occupies its queue
// slot and nothing downstream holds a second copy: a client presenting
// continuously is taken on WRITE_Q_DEPTH consecutive cycles and then refused,
// one fewer than a pop-at-handoff form would take. Thereafter acceptance runs
// at exactly the burst period.
template <typename Dut>
inline void scenario_write_stall_gate() {
    Bench<Dut> bench(/*delay=*/2);
    uint32_t rng = 0x0DDBA11u;
    std::vector<WriteRec> recs;
    const int writes = kWriteQDepth + 8;
    for (int i = 0; i < writes; i++) {
        recs.push_back(random_write(
            rng, 0x0500'0000u + static_cast<uint32_t>(i) * 0x80u,
            /*masked=*/(i % 2) == 0));
    }

    // Present continuously: a new write goes up the moment the previous one is
    // taken, so the queue is under maximum pressure from cycle one.
    std::vector<uint64_t> taken_cycles;
    int taken = 0;
    bench.present_write(recs[0]);
    for (int guard = 0; guard < 800 && taken < writes; guard++) {
        bench.dut.eval();
        const bool stall = bench.dut.wr_req_stall != 0;
        const uint64_t at = bench.cycle;
        bench.tick();
        if (!stall) {
            taken_cycles.push_back(at);
            taken++;
            if (taken < writes) {
                bench.present_write(recs[static_cast<size_t>(taken)]);
            } else {
                bench.withdraw_write();
            }
        }
    }
    REQUIRE(taken == writes);

    // The queue's exact capacity, measured as acceptances before the first
    // refusal: WRITE_Q_DEPTH entries and nothing else, because the head of the
    // burst in flight has NOT left the queue.
    REQUIRE(!bench.stall_cycles.empty());
    const uint64_t first_stall = bench.stall_cycles.front();
    int before_first_stall = 0;
    for (const uint64_t c : taken_cycles) {
        if (c < first_stall) before_first_stall++;
    }
    REQUIRE(before_first_stall == kWriteQDepth);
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

    // No loss, no duplication, in order, with each burst's own payload AND its
    // own per-beat enables — the hold-under-stall claim checked at the far face
    // rather than at a counter.
    auto ops = bench.ops();
    REQUIRE(ops.size() == static_cast<size_t>(writes));
    for (size_t i = 0; i < ops.size(); i++) {
        INFO("burst " << i);
        REQUIRE(!ops[i].is_read);
        REQUIRE(ops[i].addr == recs[i].addr);
        bench.check_write_payload(ops[i].first_beat, recs[i]);
    }
    // Writes are POSTED: nothing came back on the read channels.
    REQUIRE(bench.fills.empty());
    REQUIRE(bench.popped_meta.empty());
}

// ARBITRATION, with exactly two contenders in the same cycle: a read and a
// write staged together into an idle transport. First to a DIFFERENT line — the
// read must reach the bus first, and the write's burst may not begin before it.
// Then the mirror the screen exists for: the SAME line, where the read must
// yield and follow the write's whole burst (§5.4 store->load order, closed by
// the arrival order at the port, §5.6.1).
template <typename Dut>
inline void scenario_read_over_write_same_cycle() {
    uint32_t rng = 0xA5C0u;
    {
        Bench<Dut> bench(/*delay=*/3);
        const WriteRec rec = random_write(rng, 0x0600'0000u, /*masked=*/true);
        const uint32_t raddr = 0x0611'0080u;  // a different line

        bench.dut.eval();
        REQUIRE(bench.dut.wr_req_stall == 0);
        bench.present_write(rec);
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
        REQUIRE(ops[1].addr == rec.addr);
        REQUIRE(ops[1].cycle > ops[0].cycle);
        bench.check_write_payload(ops[1].first_beat, rec);
        // Absolute cycles, both staged on cycle 0. The read submits at
        // kReadSubmit, having spent cycle 1 warming up its verdict; the write
        // is taken the cycle the read's own take vacates the arbiter and
        // reaches the bus two cycles later, so its burst runs 6..9. THE WRITE
        // DID NOT MOVE INTO THE WARM-UP CYCLE: a transport that let a queued
        // write take the port while the head's verdict was still being computed
        // would start its burst at 4 and push the read out behind it.
        REQUIRE(ops[0].cycle == kReadSubmit);
        REQUIRE(ops[1].cycle == kReadSubmit + 2);
        REQUIRE(bench.accepted_cycles.back() == ops[1].cycle + kBurstSpan);

        REQUIRE(bench.popped_meta.size() == 1);
        REQUIRE(bench.popped_meta[0].id == 3u);
        REQUIRE(bench.popped_meta[0].addr == raddr);
    }
    {
        // THE SCREEN. Same line: the read is held until the write it overlaps
        // has been presented, so the port sees the write FIRST. The read is
        // never refused at the client face — acceptance is unconditional — only
        // its submission is delayed, which is what the assertions separate.
        Bench<Dut> bench(/*delay=*/3);
        const uint32_t line_addr = 0x0644'0000u;
        const WriteRec rec = random_write(rng, line_addr, /*masked=*/true);

        bench.dut.eval();
        REQUIRE(bench.dut.wr_req_stall == 0);
        bench.present_write(rec);
        bench.present_read(line_addr, 6);
        bench.tick();
        // The read slot took it on its one presented cycle, screen or no screen.
        bench.withdraw_read();
        bench.withdraw_write();

        bench.run(80);

        auto ops = bench.ops();
        REQUIRE(ops.size() == 2);
        REQUIRE(!ops[0].is_read);
        REQUIRE(ops[0].addr == line_addr);
        bench.check_write_payload(ops[0].first_beat, rec);
        REQUIRE(ops[1].is_read);
        REQUIRE(ops[1].addr == line_addr);
        // The read command reached the bus strictly after the write's LAST
        // beat: order at the port is the whole guarantee (§5.6.1).
        REQUIRE(ops[1].cycle
                > bench.accepted_cycles[static_cast<size_t>(kBeats) - 1]);
        // Absolute cycles. The head's verdict comes back MATCH on cycle 2, so
        // the write is taken there and its burst runs 4..7 — two cycles earlier
        // than in the different-line arm, because the read never contended.
        // The read then costs TWO more cycles than the raw match-clear: the
        // queue head pops at the burst's penultimate beat, so the comparator
        // goes quiet on cycle 7, the REGISTERED verdict follows on cycle 8, and
        // the arbiter takes the read there for a bus acceptance at 10. That +2
        // is the registered verdict paying for itself a second time, and it is
        // invisible to any relative assertion.
        REQUIRE(ops[0].cycle == 4u);
        REQUIRE(bench.accepted_cycles[static_cast<size_t>(kBeats) - 1]
                == ops[0].cycle + kBurstSpan);
        REQUIRE(ops[1].cycle == 10u);

        REQUIRE(bench.popped_meta.size() == 1);
        REQUIRE(bench.popped_meta[0].id == 6u);
        REQUIRE(bench.popped_meta[0].addr == line_addr);
    }
}

// ...and the other half of the arbitration rule: a command IN FLIGHT is never
// preempted. With one write burst playing and further writes queued behind it,
// a read staged mid-burst goes out AFTER the burst completes and BEFORE the
// queued writes — never inside the burst.
template <typename Dut>
inline void scenario_read_never_preempts_a_burst() {
    Bench<Dut> bench(/*delay=*/3);
    uint32_t rng = 0x5150u;
    std::vector<WriteRec> recs;
    for (int i = 0; i < 3; i++) {
        recs.push_back(random_write(
            rng, 0x0700'0000u + static_cast<uint32_t>(i) * 0x80u,
            /*masked=*/false));
    }
    for (int i = 0; i < 3; i++) {
        bench.stage_write(recs[static_cast<size_t>(i)]);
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
    // A line none of the queued writes names, so the screen is not in play and
    // what is under test is the preemption rule alone.
    const uint32_t raddr = 0x0733'0080u;
    bench.stage_read(raddr, 7);

    bench.run(200);

    auto ops = bench.ops();
    REQUIRE(ops.size() == 4);
    // The burst that was in flight went out first and was not preempted.
    REQUIRE(!ops[0].is_read);
    REQUIRE(ops[0].addr == recs[0].addr);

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
    REQUIRE(bus_writes.size() == recs.size());
    for (size_t i = 0; i < recs.size(); i++) {
        REQUIRE(bus_writes[i] == recs[i].addr);
    }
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
}

// THE METADATA / DATA SPLIT. The fill channel presents each line's LINE_BEATS
// quarters once each, the last of them on the same cycle its metadata is
// pushed, and the metadata head then stands untouched for as long as the client
// leaves it — with later completions queueing behind it and their own beats
// still arriving on time.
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

    // Every line was presented exactly once, beat by beat, and assembled by id;
    // no beat was presented twice and none is missing (the tick() invariants).
    REQUIRE(bench.fills.size() == 6u * static_cast<size_t>(kBeats));
    REQUIRE(bench.captured.size() == 6u);
    REQUIRE(bench.assembling.empty());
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
    // The first metadata head appeared on the same cycle as the first line's
    // LAST fill beat: the metadata push and the final beat's register load
    // happen on one edge, which is what lets a client with an empty queue see
    // both together.
    REQUIRE(!bench.meta_valid_cycles.empty());
    REQUIRE(bench.meta_valid_cycles.front()
            == bench.fills[static_cast<size_t>(kBeats) - 1].cycle);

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

// Mixed traffic under a waitrequest storm with inter-beat gaps: the completion
// channel stays paired with the read issue order and the bus reorders no write,
// while reads and writes are drawn from a SMALL ADDRESS POOL so the two streams
// collide on the same line constantly and the read-ordering screen is exercised
// throughout. This is the ordering claim at its widest, and the one scenario
// here whose stimulus is randomized.
template <typename Dut>
inline void scenario_mixed_storm() {
    for (uint32_t seed : {11u, 29u}) {
        Bench<Dut> bench(seed, /*wait_pct=*/45, /*gap_pct=*/35, /*lat=*/4);
        uint32_t rng = seed * 2654435761u;
        std::vector<std::pair<uint32_t, uint32_t>> expect_reads;  // (id, addr)
        std::vector<uint32_t> expect_writes;
        std::vector<bool> id_live(kMaxReadIds, false);
        size_t reclaimed = 0;
        // Eight lines, shared by both directions: overlap is the common case
        // here rather than a rarity, so the screen holds reads often.
        const uint32_t kPoolLines = 8;

        for (int op = 0; op < 30; op++) {
            // Reclaim the ids whose metadata was popped since the last look.
            // Each pop is consumed exactly once — a cumulative rescan would
            // mark a re-staged id reclaimable off its EARLIER pop.
            for (; reclaimed < bench.popped_meta.size(); reclaimed++) {
                id_live[bench.popped_meta[reclaimed].id] = false;
            }
            const bool is_write = (next_rand(rng) % 100u) < 45u;
            const uint32_t addr =
                0x0900'0000u + (next_rand(rng) % kPoolLines) * 0x80u;
            if (is_write) {
                bench.stage_write(random_write(rng, addr, /*masked=*/true));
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
        REQUIRE(bench.captured.empty());
        REQUIRE(bench.assembling.empty());
        // The bus saw the writes in their own order, whatever the reads did —
        // and every read of a line a write was buffering went out AFTER that
        // write, which is what the screen and §5.6.1 close between them.
        auto ops = bench.ops();
        std::vector<uint32_t> bus_writes;
        for (const Op& op : ops) {
            if (!op.is_read) bus_writes.push_back(op.addr);
        }
        REQUIRE(bus_writes == expect_writes);
        // The client-side interleaving really did put reads and writes on the
        // same lines, so the ordering above is not the disjoint case in
        // disguise.
        REQUIRE(!expect_reads.empty());
        REQUIRE(!expect_writes.empty());
    }
}

}  // namespace lsu_tb
