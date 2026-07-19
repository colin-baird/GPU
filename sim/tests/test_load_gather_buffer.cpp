#include "catch.hpp"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/coalescing_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"

using namespace gpu_sim;

namespace {

constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t NUM_MSHRS = 32;
constexpr uint32_t WB_DEPTH = 16;
constexpr uint32_t MAX_OUTSTANDING_WRITES = 64;
constexpr uint32_t MEM_LATENCY = 4;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

std::array<uint32_t, WARP_SIZE> make_values(uint32_t base) {
    std::array<uint32_t, WARP_SIZE> v{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        v[i] = base + i;
    }
    return v;
}

DispatchInput make_load_dispatch(uint32_t warp_id, uint8_t dest_reg,
                                 const std::array<uint32_t, WARP_SIZE>& addrs) {
    DispatchInput input;
    input.warp_id = warp_id;
    input.pc = 0;
    input.decoded.type = InstructionType::LOAD;
    input.decoded.target_unit = ExecUnit::LDST;
    input.decoded.has_rd = true;
    input.decoded.rd = dest_reg;
    input.decoded.mem_op = MemOp::LW;
    input.trace.warp_id = warp_id;
    input.trace.is_load = true;
    input.trace.mem_addresses = addrs;
    input.trace.decoded.rd = dest_reg;
    input.trace.decoded.has_rd = true;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.results[i] = 100 + i;
        input.trace.mem_size[i] = 4;
    }
    return input;
}

} // namespace

TEST_CASE("LoadGatherBuffer: coalesced write fills all 32 slots in one cycle",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    file.claim(0, /*dest_reg=*/7, /*pc=*/0, /*issue_cycle=*/0, /*raw=*/0);
    // claim is REGISTERED. Drive commit + evaluate to apply.
    file.commit();
    file.evaluate();
    REQUIRE(file.current_busy(0));
    REQUIRE(file.buffer(0).filled_count == 0);

    auto values = make_values(42);
    REQUIRE(file.try_write(0, FULL_MASK, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    // The fill lands in next_buffers_; commit() flips it into the committed
    // buffer state that buffer() and current_has_result() expose.
    file.commit();
    REQUIRE(file.buffer(0).filled_count == WARP_SIZE);
    REQUIRE(file.current_has_result());

    WritebackEntry wb = file.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.warp_id == 0);
    REQUIRE(wb.dest_reg == 7);
    REQUIRE(wb.values[0] == 42);
    REQUIRE(wb.values[31] == 73);
}

TEST_CASE("LoadGatherBuffer: a completed load to x0 is dropped without a writeback",
          "[gather_buffer][x0]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    // Claim a buffer for a load whose architectural destination is x0.
    file.claim(0, /*dest_reg=*/0, /*pc=*/0, /*issue_cycle=*/0, /*raw=*/0);
    file.commit();
    file.evaluate();
    REQUIRE(file.current_busy(0));  // the load is genuinely in flight

    // The load executes in full — all 32 lanes assemble exactly as for any
    // other load (the memory access already happened to produce these values).
    auto values = make_values(42);
    REQUIRE(file.try_write(0, FULL_MASK, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    // commit() sees the buffer complete (filled_count == 32) AND dest_reg == 0,
    // so it drops the buffer in this same commit: the slot frees, nothing is
    // presented to the writeback arbiter, and the drop is counted. (On the
    // pre-change code this buffer would raise current_has_result() and occupy a
    // writeback-port cycle.)
    file.commit();
    REQUIRE_FALSE(file.current_has_result());  // arbiter never sees it
    REQUIRE_FALSE(file.buffer(0).busy);        // slot freed (dropped)
    REQUIRE(file.buffer(0).filled_count == 0);
    REQUIRE(stats.loads_dropped_x0 == 1);

    // The freed slot is immediately reclaimable by a subsequent (real) load,
    // which still retires a writeback normally.
    file.claim(0, /*dest_reg=*/5, 0, 0, 0);
    file.commit();
    file.evaluate();
    REQUIRE(file.current_busy(0));
    REQUIRE(file.try_write(0, FULL_MASK, make_values(7),
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.current_has_result());
    REQUIRE(file.consume_result().dest_reg == 5);
    REQUIRE(stats.loads_dropped_x0 == 1);  // unchanged by the real load
}

TEST_CASE("LoadGatherBuffer: partial write populates only selected slots",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);
    file.claim(0, 1, 0, 0, 0);
    // Apply REGISTERED claim before exercising try_write.
    file.commit();
    file.evaluate();

    // Mask with 8 set bits (lanes 0, 4, 7, 12, 17, 20, 25, 31).
    const uint32_t mask = (1u << 0) | (1u << 4) | (1u << 7) | (1u << 12) |
                          (1u << 17) | (1u << 20) | (1u << 25) | (1u << 31);
    auto values = make_values(1000);
    REQUIRE(file.try_write(0, mask, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    // commit() flips the partial fill into the committed buffer.
    file.commit();
    const auto& buf = file.buffer(0);
    REQUIRE(buf.filled_count == 8);
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        bool expected = (mask >> i) & 1u;
        REQUIRE(buf.slot_valid[i] == expected);
        if (expected) {
            REQUIRE(buf.values[i] == 1000 + i);
        }
    }

    // Writeback must not fire yet.
    REQUIRE_FALSE(file.current_has_result());
}

TEST_CASE("LoadGatherBuffer: writeback withheld until all 32 slots valid",
          "[gather_buffer]") {
    // Serialized load where lane 0 hits an installed line and lanes 1-31
    // each miss into distinct lines. The writeback must not appear until
    // the last MSHR fill lands — this is the primary correctness property
    // of the gather-buffer refactor.
    Stats stats;
    FixedLatencyMemory mem_if(MEM_LATENCY, stats);
    LoadGatherBufferFile gather_file(NUM_WARPS, stats);
    // The cross-stage response / write-ack RegFifos are TimingModel-owned in
    // production; local here and committed in lockstep with mem_if.
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    auto commit_mem_fifos = [&]() {
        mem_responses.commit();
        mem_write_acks.commit();
    };
    L1Cache cache(CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH, MAX_OUTSTANDING_WRITES,
                  mem_if, gather_file, stats);

    // Pre-install the line that lane 0's address will map to, via a separate
    // warp so we don't perturb warp 0's gather buffer.
    auto results = make_values(0);
    gather_file.claim(/*warp_id=*/1, 3, 0, 0, 0);
    // Apply REGISTERED claim before driving the cache request.
    gather_file.commit();
    gather_file.evaluate();
    REQUIRE(cache.process_load(0, 1, FULL_MASK, results, 1, 0, 0));
    // Drain the staged read request into in_flight_ before ticking.
    mem_if.commit();
    for (uint32_t i = 0; i < MEM_LATENCY; ++i) mem_if.evaluate();
    // Commit the cross-stage response FIFO so mem_if's stage_push lands in
    // current_ and the cache's handle_responses can read it.
    commit_mem_fifos();
    cache.handle_responses();
    // The FILL landed in next_buffers_; commit() flips it into the committed
    // buffer so consume_result() (a pure committed read) sees the full buffer
    // and stages its release.
    gather_file.commit();
    (void)gather_file.consume_result();
    cache.commit();
    commit_mem_fifos();
    // Apply the staged release so warp 1's buffer is free for the rest of
    // the test.
    gather_file.commit();

    // Now issue a serialized load on warp 0: lane 0 hits line 0, lanes 1..31
    // miss into distinct lines.
    gather_file.claim(/*warp_id=*/0, /*dest_reg=*/9, 0, 0, 0);
    // Apply REGISTERED claim.
    gather_file.commit();
    gather_file.evaluate();
    auto values = make_values(500);

    // Lane 0 — hit.
    REQUIRE(cache.process_load(/*addr=*/0, 0, /*mask=*/1u, values, 1, 0, 0));
    // The HIT fill lands in next_buffers_; commit() to observe it.
    gather_file.commit();
    REQUIRE(gather_file.buffer(0).filled_count == 1);
    REQUIRE_FALSE(gather_file.current_has_result());

    // Lanes 1..31 — each a miss on a distinct line. Each miss stages a
    // request in mem_if's next_read_request_; commit + evaluate between
    // issues drains the previous request into in_flight_ before the next
    // set_next_read_request would overwrite the staging slot.
    //
    // Each miss also allocates an MSHR into next_entries_; cache.commit()
    // between issues flips it into current_entries_ so the next allocate()
    // scans a consistent file and picks a fresh free slot (without it every
    // allocate would reuse slot 0).
    for (uint32_t lane = 1; lane < WARP_SIZE; ++lane) {
        uint32_t addr = static_cast<uint32_t>(lane) * LINE_SIZE * 100;
        uint32_t mask = 1u << lane;
        REQUIRE(cache.process_load(addr, 0, mask, values, 1, 0, 0));
        cache.commit();
        mem_if.commit();
        mem_if.evaluate();
        // Each loop iteration is one cycle — commit the cross-stage response
        // FIFO so the prior iteration's stage_push lands before the next
        // iteration's stage_push (RegFifo holds at most one staged push per
        // cycle).
        commit_mem_fifos();
        gather_file.commit();
    }

    // At this point 31 MSHRs are outstanding; only slot 0 is filled.
    REQUIRE(gather_file.buffer(0).filled_count == 1);
    REQUIRE_FALSE(gather_file.current_has_result());

    // Drain the fills one cycle at a time, verifying the writeback does not
    // fire early.
    // cache.evaluate() internally runs handle_responses(); calling both in
    // the same cycle would try two FILL writes per cycle and the second
    // would collide on the shared write port and silently drop. One call
    // per cycle only.
    uint32_t fills_completed = 0;
    for (uint32_t cycle = 0; cycle < 200 && fills_completed < WARP_SIZE - 1;
         ++cycle) {
        mem_if.evaluate();
        // Commit the cross-stage response FIFO between mem_if.evaluate's
        // stage_push and the following cache.evaluate's read — production
        // runs this in the commit_cross_stage_fifos pass at end of tick. Also
        // commit again after cache.evaluate so the stage_response_pop is
        // applied before the next iteration's mem_if.evaluate.
        commit_mem_fifos();
        cache.evaluate();
        commit_mem_fifos();
        gather_file.commit();
        uint32_t filled_now = gather_file.buffer(0).filled_count;
        if (filled_now < WARP_SIZE) {
            REQUIRE_FALSE(gather_file.current_has_result());
        }
        fills_completed = filled_now - 1;
    }

    REQUIRE(gather_file.buffer(0).filled_count == WARP_SIZE);
    REQUIRE(gather_file.current_has_result());
}

TEST_CASE("LoadGatherBuffer: gather_buffer_stall_cycles increments when warp is busy",
          "[gather_buffer]") {
    // Directly force the coalescing unit to encounter a busy gather buffer
    // on the target warp. Under normal operation the scoreboard prevents
    // this — this test verifies the structural safety net.
    Stats stats;
    FixedLatencyMemory mem_if(MEM_LATENCY, stats);
    LoadGatherBufferFile gather_file(NUM_WARPS, stats);
    L1Cache cache(CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH, MAX_OUTSTANDING_WRITES,
                  mem_if, gather_file, stats);
    LdStUnit ldst(8, 4, stats);
    CoalescingUnit coal(ldst, cache, gather_file, LINE_SIZE, stats);
    // Wire the cross-stage addr-gen FIFO (normally owned by TimingModel) and
    // commit it explicitly in the fixture's tick sequence.
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo;
    ldst.set_addr_gen_fifo(&addr_gen_fifo);
    coal.set_addr_gen_fifo(&addr_gen_fifo);

    // Mark warp 0's gather buffer busy without issuing a load.
    gather_file.claim(0, 1, 0, 0, 0);
    // Apply REGISTERED claim.
    gather_file.commit();
    gather_file.evaluate();
    REQUIRE(gather_file.current_busy(0));

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = 256 + i * 4;
    auto input = make_load_dispatch(0, 5, addrs);
    ldst.accept(input, 1);
    for (uint32_t i = 0; i < 16 && ldst.current_fifo_empty(); ++i) {
        ldst.evaluate();
        ldst.commit();
        addr_gen_fifo.commit();
    }
    REQUIRE_FALSE(ldst.current_fifo_empty());

    coal.evaluate();
    coal.commit();
    addr_gen_fifo.commit();

    REQUIRE(stats.gather_buffer_stall_cycles == 1);
    // FIFO entry must remain (not popped) because the buffer was busy.
    REQUIRE_FALSE(ldst.current_fifo_empty());
    // No line request was issued (the buffer was busy, so the FIFO entry was
    // never pulled): the unique-lines histogram and total are both untouched.
    REQUIRE(stats.total_line_requests == 0);
    for (uint32_t n = 0; n < WARP_SIZE; ++n) {
        REQUIRE(stats.unique_lines_histogram[n] == 0);
    }
}

TEST_CASE("LoadGatherBuffer: consume_result releases buffer and re-claim succeeds",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    file.claim(2, 11, 0, 0, 0);
    // Apply REGISTERED claim.
    file.commit();
    file.evaluate();
    auto values = make_values(1);
    REQUIRE(file.try_write(2, FULL_MASK, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    // Latch staged has_result via commit before observing.
    file.commit();
    REQUIRE(file.current_has_result());

    WritebackEntry wb = file.consume_result();
    REQUIRE(wb.valid);

    // consume_result() is a pure read — it stages the buffer release into
    // next_release_; commit() applies it.
    file.commit();
    const auto& buf = file.buffer(2);
    REQUIRE_FALSE(buf.busy);
    REQUIRE(buf.filled_count == 0);
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        REQUIRE_FALSE(buf.slot_valid[i]);
    }
    REQUIRE_FALSE(file.current_busy(2));

    // Re-claim must succeed (no assert, buffer clean).
    file.claim(2, 13, 0, 0, 0);
    // Apply REGISTERED claim.
    file.commit();
    file.evaluate();
    REQUIRE(file.current_busy(2));
}

TEST_CASE("LoadGatherBuffer: round-robin emission across two completed buffers",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    // The gather-buffer write port is a single shared resource (spec §5.3
    // Port model — one line-to-gather-buffer extraction per cycle). Two
    // buffers completing therefore requires two cycles of try_write with a
    // commit between them. rr_pointer_ starts at 0, so consume_result()
    // should return warp 1 first, then warp 3.
    // Each REGISTERED claim takes a commit + evaluate to apply. The
    // single-slot claim_request can hold only one pending claim at a time,
    // so we drive the cycle boundary between consecutive claims.
    file.claim(1, 5, 0, 0, 0);
    file.commit();
    file.evaluate();
    file.claim(3, 7, 0, 0, 0);
    file.commit();
    file.evaluate();
    auto v1 = make_values(100);
    auto v3 = make_values(200);
    REQUIRE(file.try_write(1, FULL_MASK, v1,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.try_write(3, FULL_MASK, v3,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();

    REQUIRE(file.current_has_result());
    WritebackEntry first = file.consume_result();
    REQUIRE(first.warp_id == 1);
    REQUIRE(first.dest_reg == 5);
    // Recompute REGISTERED has_result via commit between consumes.
    file.commit();

    REQUIRE(file.current_has_result());
    WritebackEntry second = file.consume_result();
    REQUIRE(second.warp_id == 3);
    REQUIRE(second.dest_reg == 7);
    file.commit();

    REQUIRE_FALSE(file.current_has_result());

    // Next completed buffer after warp 3 should wrap back and prefer the
    // lowest index first: complete warp 0 and warp 2 simultaneously. After
    // the previous emission rr_pointer_ is (3 + 1) % 4 = 0, so warp 0 wins.
    // Drive cycle boundary between consecutive claims.
    file.claim(0, 9, 0, 0, 0);
    file.commit();
    file.evaluate();
    file.claim(2, 11, 0, 0, 0);
    file.commit();
    file.evaluate();
    auto v0 = make_values(300);
    auto v2 = make_values(400);
    REQUIRE(file.try_write(0, FULL_MASK, v0,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.try_write(2, FULL_MASK, v2,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();

    WritebackEntry third = file.consume_result();
    REQUIRE(third.warp_id == 0);
    // consume_result() stages the release (and the round-robin pointer
    // advance) for commit(). commit() between the two consumes applies
    // warp 0's release and advances rr_pointer_ so the next scan selects
    // warp 2.
    file.commit();
    WritebackEntry fourth = file.consume_result();
    REQUIRE(fourth.warp_id == 2);
}

// Hit-vs-fill port conflict: setting up a same-cycle HIT and FILL to the
// same buffer through the full cache/coalescing stack is too
// implementation-coupled to arrange reliably from a test. Exercise the
// primitive directly at the LoadGatherBufferFile interface instead — this
// verifies the port arbitration semantics that the cache relies on.
TEST_CASE("LoadGatherBuffer: FILL wins port over same-cycle HIT", "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);
    file.claim(0, 3, 0, 0, 0);
    // Apply REGISTERED claim.
    file.commit();
    file.evaluate();

    // FILL runs first (cache.cpp schedules handle_responses before hit-path
    // writes), so the port is consumed by the FILL. A same-cycle HIT must
    // return false and bump the port-conflict counter.
    auto fill_vals = make_values(10);
    REQUIRE(file.try_write(0, 0x1u, fill_vals,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    auto hit_vals = make_values(999);
    REQUIRE_FALSE(file.try_write(0, 0x2u, hit_vals,
                                 LoadGatherBufferFile::GatherWriteSource::HIT));
    REQUIRE(stats.gather_buffer_port_conflict_cycles == 1);

    // FILL's write should be the one that landed; HIT's must not have
    // overwritten or added to slot 1. The fill landed in next_buffers_;
    // commit() flips it into the committed buffer.
    file.commit();
    const auto& buf = file.buffer(0);
    REQUIRE(buf.slot_valid[0]);
    REQUIRE(buf.values[0] == 10);
    REQUIRE_FALSE(buf.slot_valid[1]);
    REQUIRE(buf.filled_count == 1);

    // Next cycle the HIT should succeed.
    REQUIRE(file.try_write(0, 0x2u, hit_vals,
                           LoadGatherBufferFile::GatherWriteSource::HIT));
    // commit() to observe the HIT fill.
    file.commit();
    REQUIRE(buf.slot_valid[1]);
    REQUIRE(buf.values[1] == 1000);
    REQUIRE(buf.filled_count == 2);
}

// ===========================================================================
// Phase 3 warp-divergence tests: gather completion under a partial active
// mask (spec §5.2.1 -- "completion is filled_count == popcount(expected_mask),
// not filled_count == 32 ... a divergent load's inactive lanes are never
// claimed a slot ... and so correctly never block completion"). This is the
// "divergent load never hangs" regression: pre-Phase-3 code compared
// filled_count against WARP_SIZE unconditionally, so a load claimed under a
// partial mask (whose inactive lanes never receive a fill) would stay
// incomplete forever.
// ===========================================================================

TEST_CASE("LoadGatherBuffer: a load claimed under a partial mask retires at "
          "popcount(mask), not WARP_SIZE (divergent load never hangs)",
          "[gather_buffer][divergence]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    // 8-lane mask (mirrors the "partial write populates only selected
    // slots" test's mask shape above).
    const uint32_t mask = (1u << 0) | (1u << 4) | (1u << 7) | (1u << 12) |
                          (1u << 17) | (1u << 20) | (1u << 25) | (1u << 31);
    file.claim(0, /*dest_reg=*/9, /*pc=*/0, /*issue_cycle=*/0, /*raw=*/0,
              /*active_mask=*/mask);
    // Apply REGISTERED claim (which now also latches expected_mask). Note
    // evaluate() only stages the claim's effects into next_buffers_; a
    // SUBSEQUENT commit() is what flips them into the committed buffer()
    // view (mirrors the "partial write populates only selected slots" test's
    // claim->commit->evaluate->write->commit sequencing above).
    file.commit();
    file.evaluate();
    REQUIRE(file.current_busy(0));

    auto values = make_values(500);
    // Write exactly the masked lanes -- exactly what the coalescer's
    // residual-mask-seeded drain (spec §5.2) would produce for a divergent
    // load: inactive lanes never generate a line request, so they never
    // reach try_write() at all.
    REQUIRE(file.try_write(0, mask, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();  // flips BOTH the claim's expected_mask and the fill into current

    REQUIRE(file.buffer(0).expected_mask == mask);
    // The regression: filled_count == popcount(mask) == 8, NOT 32, so
    // completion must fire now. A revert to the pre-fix filled_count==
    // WARP_SIZE check would leave current_has_result() false forever, since
    // no more lanes will ever be written for this load.
    REQUIRE(file.buffer(0).filled_count == 8);
    REQUIRE(file.current_has_result());

    // Inactive slots (not in mask) stay invalid -- they never claimed a
    // value.
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        bool expected = (mask >> i) & 1u;
        REQUIRE(file.buffer(0).slot_valid[i] == expected);
    }

    WritebackEntry wb = file.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.warp_id == 0);
    REQUIRE(wb.dest_reg == 9);
    file.commit();
    REQUIRE_FALSE(file.current_busy(0)); // buffer released normally
}

TEST_CASE("LoadGatherBuffer: a full-mask (uniform) load still requires all "
          "32 slots to complete (contrast)", "[gather_buffer][divergence]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    // Default active_mask == 0xFFFFFFFFu (uniform / non-divergent caller) --
    // bit-identical to the pre-divergence WARP_SIZE check.
    file.claim(0, /*dest_reg=*/9, 0, 0, 0);
    file.commit();
    file.evaluate();
    REQUIRE(file.current_busy(0));

    // Write the SAME 8-lane subset as the partial-mask test above.
    const uint32_t mask = (1u << 0) | (1u << 4) | (1u << 7) | (1u << 12) |
                          (1u << 17) | (1u << 20) | (1u << 25) | (1u << 31);
    auto values = make_values(500);
    REQUIRE(file.try_write(0, mask, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();  // flips both the claim's expected_mask and the fill into current

    REQUIRE(file.buffer(0).expected_mask == FULL_MASK);
    // Unlike the divergent case above, 8 of 32 is NOT enough for a uniform
    // (full-mask) load.
    REQUIRE(file.buffer(0).filled_count == 8);
    REQUIRE_FALSE(file.current_has_result());

    // Fill the remaining 24 lanes; only now does completion fire.
    const uint32_t remaining = ~mask;
    REQUIRE(file.try_write(0, remaining, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.buffer(0).filled_count == WARP_SIZE);
    REQUIRE(file.current_has_result());
}
