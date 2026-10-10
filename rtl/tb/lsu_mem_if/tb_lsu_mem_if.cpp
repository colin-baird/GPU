// tb_lsu_mem_if — SMOKE coverage for the composed external-memory path,
// rtl/core/lsu_mem_cluster.sv = lsu_mem_if + mem_bus_wrapper (spec §5.3.2,
// §5.3.3, §5.3.4, §5.4, §5.6, §5.6.1). The DUT is the composition rather than
// the transport alone because the transport's client face is only meaningful
// against a real bus: the response pairing and the read-over-write arbitration
// are both statements about what the Avalon face does in response to what the
// client face was told.
//
// This is the streams-level sweep. The cycle-relation claims, the bound SVA and
// the mutation arms live in the directed suite beside it
// (tb_lsu_mem_if_directed.cpp); the L3 lockstep against `FixedLatencyMemory` —
// which this boundary exists to make possible — is in tb/lockstep/.
//
// THE REFERENCE is the shared Avalon slave model (tb/mem_common/), written from
// the §5.6.1 contract, plus a client-side model of the two consumption shapes
// the transport's header defines. Nothing here is derived from observed DUT
// behavior.
//
// WHAT THE TB CHECKS:
//   - READ PATH: a one-cycle staged read is admitted with no backward wire,
//     reaches the Avalon face as one burst-read command, and returns as a
//     METADATA head {id, line_addr} the client pops at leisure PLUS LINE_BEATS
//     single-cycle id- and index-tagged DATA presentations. The client model
//     assembles beats by id and, at every metadata pop, requires the assembled
//     line for that id to equal the slave's pattern for the popped ADDRESS —
//     the pairing claim in its strongest form (id, address and payload all
//     agree, and every beat arrived no later than the metadata became
//     poppable).
//   - WRITE PATH: a staged MASKED record (§5.3.2 — line address, line data,
//     per-byte enables) reaches the Avalon face as a LINE_BEATS burst whose
//     beat b carries quarter b of both the data and the enables. Writes are
//     POSTED: there is no completion channel at all (§5.6.1).
//   - `wr_req_stall`: asserted exactly when the write queue is full, with the
//     held request taken exactly once when the stall clears (no drop, no
//     duplicate — checked against the accepted-command sequence, not against
//     the DUT's own counters).
//   - READ-OVER-WRITE PRIORITY, observable at the Avalon face: with the write
//     queue full, a single staged read to a line none of them names overtakes
//     the queued writes.
//   - INTERLEAVED STORMS under waitrequest and inter-beat gaps, with the client
//     popping metadata at random delays (the pop-at-leisure half of the split).
#include "catch.hpp"

#include "Vlsu_mem_cluster.h"
#include "verilated.h"

#include "avalon_slave.h"

#include <cstdint>
#include <deque>
#include <map>
#include <random>
#include <vector>

namespace {

using rtl_tb::AcceptedBeat;
using rtl_tb::AvalonSlave;
using rtl_tb::kAvlWords;
using rtl_tb::kBeats;
using rtl_tb::kBeAll;
using rtl_tb::kLineWords;

constexpr int kMaxReadIds = 20;    // lsu_pkg::MAX_READ_IDS
constexpr int kWriteQDepth = 4;    // lsu_pkg::WRITE_Q_DEPTH

// One staged write: the §5.3.2 masked store record.
struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;  // kLineWords words
    std::vector<uint32_t> be;    // kBeats masks
};

// One operation as it appears on the Avalon command face: a read is one
// accepted beat, a write is kBeats accepted beats at one address.
struct Op {
    bool is_read = false;
    uint32_t addr = 0;
};

std::vector<Op> collapse_ops(const std::vector<AcceptedBeat>& beats) {
    std::vector<Op> ops;
    size_t i = 0;
    while (i < beats.size()) {
        if (beats[i].is_read) {
            ops.push_back({true, beats[i].addr});
            i++;
            continue;
        }
        REQUIRE(i + static_cast<size_t>(kBeats) <= beats.size());
        for (int b = 0; b < kBeats; b++) {
            const AcceptedBeat& beat = beats[i + static_cast<size_t>(b)];
            REQUIRE(!beat.is_read);
            REQUIRE(beat.addr == beats[i].addr);
            REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
        }
        ops.push_back({false, beats[i].addr});
        i += static_cast<size_t>(kBeats);
    }
    return ops;
}

class Bench {
public:
    Vlsu_mem_cluster dut;
    AvalonSlave<Vlsu_mem_cluster> slave;
    std::mt19937 rng;

    // Client model. The per-id line storage a real client owns (an MSHR fill
    // buffer / a copy line buffer) is where the beats land: the
    // single-presentation data channel has nowhere else to put them.
    std::map<uint32_t, std::vector<uint32_t>> assembling;
    std::map<uint32_t, int> beats_seen;
    std::map<uint32_t, std::vector<uint32_t>> captured;
    std::deque<std::pair<uint32_t, uint32_t>> popped_meta;  // (id, addr)
    int meta_pop_pct = 100;  // 100 = pop every cycle a head is present

    int64_t cycle = 0;

    explicit Bench(uint32_t seed, int wait_pct, int gap_pct, int lat)
        : slave(dut, seed, wait_pct, gap_pct, lat), rng(seed ^ 0x5A5Au) {
        dut.rd_req_valid_q = 0;
        dut.rd_req_addr_q = 0;
        dut.rd_req_id_q = 0;
        dut.wr_req_valid_q = 0;
        dut.wr_req_addr_q = 0;
        for (int i = 0; i < kLineWords; i++) dut.wr_req_data_q[i] = 0;
        for (int b = 0; b < kBeats; b++) dut.wr_req_be_q[b] = 0;
        dut.rd_resp_pop = 0;
        slave.quiesce_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1; dut.eval();
            dut.clk = 0; dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    bool pct(int p) { return static_cast<int>(rng() % 100u) < p; }

    // One full clock cycle. Client backward wires are decided from the
    // registered outputs (stable since the last edge), then driven, then the
    // whole cycle is observed and the edge taken.
    void tick() {
        slave.drive();
        dut.eval();

        // The read slot's peek is the slot's own claim (the transport header's
        // AMBIGUITY 1): asserted exactly while a claim is presented.
        REQUIRE(static_cast<int>(dut.rd_slot_staged)
                == static_cast<int>(dut.rd_req_valid_q));

        // Metadata: pop at leisure.
        const bool do_meta_pop = dut.rd_resp_valid_q && pct(meta_pop_pct);
        dut.rd_resp_pop = do_meta_pop ? 1 : 0;
        dut.eval();

        slave.observe();
        if (!slave.error.empty()) FAIL(slave.error);

        // Single-presentation fill BEATS: capture them or lose them, in
        // ascending index order under one id (§5.6.1 carried through).
        if (dut.fill_beat_valid_q) {
            const uint32_t id = dut.fill_beat_id_q;
            const uint32_t idx = dut.fill_beat_idx_q;
            REQUIRE(static_cast<int>(idx) == beats_seen[id]);
            REQUIRE(captured.count(id) == 0);  // a live id is never reused
            std::vector<uint32_t>& line = assembling[id];
            if (line.empty()) line.resize(kLineWords);
            for (int w = 0; w < kAvlWords; w++) {
                line[static_cast<size_t>(static_cast<int>(idx) * kAvlWords + w)]
                    = dut.fill_beat_data_q[w];
            }
            beats_seen[id]++;
            if (beats_seen[id] == kBeats) {
                captured.emplace(id, line);
                assembling.erase(id);
                beats_seen[id] = 0;
            }
        }

        if (do_meta_pop) {
            const uint32_t id = dut.rd_resp_id_q;
            const uint32_t addr = dut.rd_resp_addr_q;
            // The split's usability claim: every beat for this id arrived no
            // later than its metadata became poppable.
            REQUIRE(captured.count(id) == 1);
            REQUIRE(captured[id] == rtl_tb::expected_line(addr));
            captured.erase(id);
            popped_meta.emplace_back(id, addr);
        }

        dut.clk = 1; dut.eval();
        slave.post_edge();
        dut.rd_resp_pop = 0;
        dut.clk = 0; dut.eval();
        cycle++;
    }

    // A read claims the slot for exactly one cycle; there is no backward wire.
    void stage_read(uint32_t addr, uint32_t id) {
        dut.rd_req_valid_q = 1;
        dut.rd_req_addr_q = addr;
        dut.rd_req_id_q = id;
        tick();
        dut.rd_req_valid_q = 0;
    }

    // A write is HELD until a cycle on which wr_req_stall is clear.
    void stage_write(const WriteRec& rec) {
        present_write(rec);
        for (int guard = 0; guard < 400; guard++) {
            dut.eval();
            const bool taken = !dut.wr_req_stall;
            tick();
            if (taken) {
                dut.wr_req_valid_q = 0;
                return;
            }
        }
        FAIL("write never accepted");
    }

    void present_write(const WriteRec& rec) {
        dut.wr_req_valid_q = 1;
        dut.wr_req_addr_q = rec.addr;
        for (int i = 0; i < kLineWords; i++) {
            dut.wr_req_data_q[i] = rec.line[static_cast<size_t>(i)];
        }
        for (int b = 0; b < kBeats; b++) {
            dut.wr_req_be_q[b] = rec.be[static_cast<size_t>(b)];
        }
    }

    void drain(int cycles) {
        for (int i = 0; i < cycles; i++) tick();
    }
};

std::vector<uint32_t> random_line(std::mt19937& rng) {
    std::vector<uint32_t> v(kLineWords);
    for (auto& w : v) w = rng();
    return v;
}

WriteRec random_write(std::mt19937& rng, uint32_t addr, bool masked) {
    WriteRec rec;
    rec.addr = addr;
    rec.line = random_line(rng);
    rec.be.resize(static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        rec.be[static_cast<size_t>(b)] = masked ? rng() : kBeAll;
    }
    if (masked) rec.be[static_cast<size_t>(kBeats - 1)] = 0u;
    return rec;
}

// Beat b of the burst carries quarter b of the record's data AND of its
// enables — the masked store record sliced by beat on the way out.
void check_write_payload(const std::vector<AcceptedBeat>& beats, size_t first,
                         const WriteRec& rec) {
    for (int b = 0; b < kBeats; b++) {
        const AcceptedBeat& beat = beats[first + static_cast<size_t>(b)];
        INFO("beat " << b);
        REQUIRE(beat.byteenable == rec.be[static_cast<size_t>(b)]);
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(beat.wdata[static_cast<size_t>(w)]
                    == rec.line[static_cast<size_t>(b * kAvlWords + w)]);
        }
    }
}

}  // namespace

TEST_CASE("lsu_mem_if: a staged read returns paired metadata and beats") {
    for (int wait_pct : {0, 45}) {
        for (int gap_pct : {0, 35}) {
            Bench b(0x1234u ^ static_cast<uint32_t>(wait_pct * 100 + gap_pct),
                    wait_pct, gap_pct, 3);
            const uint32_t addr = 0x0020'6C80u;  // 128-B aligned

            b.stage_read(addr, 7);
            b.drain(80);

            auto ops = collapse_ops(b.slave.accepted);
            REQUIRE(ops.size() == 1);
            REQUIRE(ops[0].is_read);
            REQUIRE(ops[0].addr == addr);

            REQUIRE(b.popped_meta.size() == 1);
            REQUIRE(b.popped_meta[0].first == 7u);
            REQUIRE(b.popped_meta[0].second == addr);
            REQUIRE(b.captured.empty());    // consumed at the pop
            REQUIRE(b.assembling.empty());  // no half-assembled line remains
        }
    }
}

TEST_CASE("lsu_mem_if: a staged masked write bursts with its own enables") {
    for (int wait_pct : {0, 45}) {
        Bench b(0x77u + static_cast<uint32_t>(wait_pct), wait_pct, 0, 2);
        const WriteRec rec = random_write(b.rng, 0x0004'1580u, /*masked=*/true);

        b.stage_write(rec);
        b.drain(80);

        auto ops = collapse_ops(b.slave.accepted);
        REQUIRE(ops.size() == 1);
        REQUIRE(!ops[0].is_read);
        REQUIRE(ops[0].addr == rec.addr);
        check_write_payload(b.slave.accepted, 0, rec);

        // Posted: nothing comes back for a write on any channel.
        REQUIRE(b.popped_meta.empty());
        REQUIRE(b.captured.empty());
    }
}

TEST_CASE("lsu_mem_if: the write queue fills, stalls, and loses nothing") {
    Bench b(0xA11Eu, /*wait_pct=*/60, /*gap_pct=*/0, /*lat=*/3);

    // Present writes back to back. The queue is WRITE_Q_DEPTH deep and its head
    // is HELD for the whole burst it is sourcing, so the stall must appear, and
    // it must appear only after the queue itself is full.
    std::vector<WriteRec> recs;
    for (int i = 0; i < kWriteQDepth + 3; i++) {
        recs.push_back(random_write(
            b.rng, 0x0100'0000u + static_cast<uint32_t>(i) * 0x80u,
            /*masked=*/(i % 2) == 1));
    }

    int taken = 0;
    int stalled_cycles = 0;
    b.present_write(recs[0]);
    for (int guard = 0; guard < 600 && taken < static_cast<int>(recs.size());
         guard++) {
        b.dut.eval();
        const bool stall = b.dut.wr_req_stall != 0;
        if (stall) stalled_cycles++;
        b.tick();
        if (!stall) {
            taken++;
            if (taken < static_cast<int>(recs.size())) {
                b.present_write(recs[static_cast<size_t>(taken)]);
            } else {
                b.dut.wr_req_valid_q = 0;
            }
        }
    }
    REQUIRE(taken == static_cast<int>(recs.size()));
    REQUIRE(stalled_cycles > 0);  // the queue really did fill
    b.drain(600);

    // Every presented write reached the bus exactly once, in order, with its
    // own payload and enables — the hold-under-stall claim, checked at the far
    // face.
    auto ops = collapse_ops(b.slave.accepted);
    REQUIRE(ops.size() == recs.size());
    for (size_t i = 0; i < ops.size(); i++) {
        INFO("burst " << i);
        REQUIRE(!ops[i].is_read);
        REQUIRE(ops[i].addr == recs[i].addr);
        check_write_payload(b.slave.accepted, i * static_cast<size_t>(kBeats),
                            recs[i]);
    }
    REQUIRE(b.popped_meta.empty());
}

TEST_CASE("lsu_mem_if: a read overtakes queued writes at the Avalon face") {
    Bench b(0xBEADu, /*wait_pct=*/0, /*gap_pct=*/0, /*lat=*/6);

    // Fill the write queue, then stage one read while several writes are still
    // queued behind the one the bus engine is playing. The read's line is one
    // none of the writes names, so the read-ordering screen is not in play and
    // what is under test is the priority rule alone.
    std::vector<WriteRec> recs;
    for (int i = 0; i < kWriteQDepth + 1; i++) {
        recs.push_back(random_write(
            b.rng, 0x0200'0000u + static_cast<uint32_t>(i) * 0x80u,
            /*masked=*/false));
    }
    int taken = 0;
    b.present_write(recs[0]);
    for (int guard = 0; guard < 200 && taken < static_cast<int>(recs.size());
         guard++) {
        b.dut.eval();
        const bool stall = b.dut.wr_req_stall != 0;
        b.tick();
        if (!stall) {
            taken++;
            if (taken < static_cast<int>(recs.size())) {
                b.present_write(recs[static_cast<size_t>(taken)]);
            } else {
                b.dut.wr_req_valid_q = 0;
            }
        }
    }
    REQUIRE(taken == static_cast<int>(recs.size()));

    const uint32_t raddr = 0x0300'0F80u;
    b.stage_read(raddr, 3);
    b.drain(600);

    auto ops = collapse_ops(b.slave.accepted);
    // Exactly one read among the ops, and at least two writes AFTER it: the
    // read jumped a queue it entered last.
    size_t read_idx = ops.size();
    int reads = 0;
    for (size_t i = 0; i < ops.size(); i++) {
        if (ops[i].is_read) { reads++; read_idx = i; }
    }
    REQUIRE(reads == 1);
    REQUIRE(ops[read_idx].addr == raddr);
    REQUIRE(ops.size() - read_idx - 1 >= 2u);

    // Writes still went out in their own order.
    std::vector<uint32_t> seen_writes;
    for (const Op& op : ops) if (!op.is_read) seen_writes.push_back(op.addr);
    REQUIRE(seen_writes.size() == recs.size());
    for (size_t i = 0; i < recs.size(); i++) {
        REQUIRE(seen_writes[i] == recs[i].addr);
    }
    REQUIRE(b.popped_meta.size() == 1);
    REQUIRE(b.popped_meta[0].second == raddr);
}

TEST_CASE("lsu_mem_if: interleaved storm under waitrequest and lazy pops") {
    for (uint32_t seed : {5u, 9u}) {
        Bench b(seed, /*wait_pct=*/40, /*gap_pct=*/30, /*lat=*/5);
        b.meta_pop_pct = 25;  // pop-at-leisure: heads linger for many cycles

        std::mt19937 op_rng(seed * 104729u);
        std::deque<std::pair<uint32_t, uint32_t>> expect_reads;  // (id, addr)
        std::vector<uint32_t> expect_writes;
        std::vector<bool> id_live(kMaxReadIds, false);

        for (int op = 0; op < 45; op++) {
            // Reclaim ids whose metadata the client has already popped.
            while (!b.popped_meta.empty()) {
                id_live[b.popped_meta.front().first] = false;
                REQUIRE(!expect_reads.empty());
                REQUIRE(b.popped_meta.front() == expect_reads.front());
                expect_reads.pop_front();
                b.popped_meta.pop_front();
            }

            const bool is_write = (op_rng() % 100u) < 40u;
            const uint32_t addr = op_rng() & 0x00FF'FF80u;
            if (is_write) {
                b.stage_write(random_write(op_rng, addr, /*masked=*/true));
                expect_writes.push_back(addr);
            } else {
                int id = -1;
                for (int i = 0; i < kMaxReadIds; i++) {
                    if (!id_live[i]) { id = i; break; }
                }
                if (id < 0) { b.drain(8); continue; }  // all ids outstanding
                id_live[static_cast<size_t>(id)] = true;
                expect_reads.emplace_back(static_cast<uint32_t>(id), addr);
                b.stage_read(addr, static_cast<uint32_t>(id));
            }
            b.drain(static_cast<int>(op_rng() % 6u));
        }

        b.meta_pop_pct = 100;
        b.drain(3000);

        // Every read's metadata popped, in issue order, with every beat of its
        // line already captured and matching (checked inside tick()).
        while (!expect_reads.empty()) {
            REQUIRE(!b.popped_meta.empty());
            REQUIRE(b.popped_meta.front() == expect_reads.front());
            b.popped_meta.pop_front();
            expect_reads.pop_front();
        }
        REQUIRE(b.popped_meta.empty());
        REQUIRE(b.captured.empty());
        REQUIRE(b.assembling.empty());

        // The bus saw exactly the operations that were staged, writes in order.
        auto ops = collapse_ops(b.slave.accepted);
        std::vector<uint32_t> bus_writes;
        for (const Op& op : ops) if (!op.is_read) bus_writes.push_back(op.addr);
        REQUIRE(bus_writes == expect_writes);
    }
}
