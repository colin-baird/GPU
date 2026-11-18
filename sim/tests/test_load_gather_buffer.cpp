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
constexpr uint32_t MEM_LATENCY = 4;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

// One gather-file cycle: the round-robin pick and the x0 drop run in
// evaluate(), the completion level and the request countdown latch at commit().
void step(LoadGatherBufferFile& file) {
    file.evaluate();
    file.commit();
}

// A claim's busy level is REGISTERED (§5.2.1): evaluate() writes the staged
// buffer and the flip that follows is what publishes it, so a reader on the
// cycle the claim is applied still sees the buffer free.
void apply_claim(LoadGatherBufferFile& file, uint32_t warp_id, uint8_t dest_reg,
                 uint32_t active_mask = FULL_MASK) {
    file.claim(warp_id, file.current_free_entry(warp_id).value_or(0), dest_reg,
               /*pc=*/0, /*issue_cycle=*/0,
               /*raw_instruction=*/0, active_mask);
    file.commit();
    file.evaluate();
    file.commit();
}

// Drive the §5.2.1 request pipeline that stands between a buffer's completion
// and the request the arbiter sees: the registered round-robin pick, the read
// issue, and the value store's output register.
void settle_request(LoadGatherBufferFile& file) {
    for (uint32_t i = 0; i < LSU_GATHER_WB_REQUEST_CYCLES; ++i) step(file);
}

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

    apply_claim(file, 0, /*dest_reg=*/7);
    REQUIRE(file.buffer(0).busy);
    REQUIRE(file.buffer(0).filled_count == 0);

    auto values = make_values(42);
    REQUIRE(file.try_write(0, /*entry=*/0, FULL_MASK, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    // The fill lands in next_buffers_; commit() flips it into the committed
    // buffer state that buffer() and current_has_result() expose.
    file.commit();
    REQUIRE(file.buffer(0).filled_count == WARP_SIZE);
    // The request is not up on the completion cycle: the winner has only just
    // been picked and the value store has not been read.
    REQUIRE_FALSE(file.current_has_result());
    settle_request(file);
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
    apply_claim(file, 0, /*dest_reg=*/0);
    REQUIRE(file.buffer(0).busy);  // the load is genuinely in flight

    // The load executes in full — all 32 lanes assemble exactly as for any
    // other load (the memory access already happened to produce these values).
    auto values = make_values(42);
    REQUIRE(file.try_write(0, /*entry=*/0, FULL_MASK, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    // The completion registers at this commit and is readable on the next
    // cycle, where the drop fires: the slot frees, nothing is presented to the
    // writeback arbiter, and the drop is counted. The drop pays none of the
    // request pipeline's cycles — a drop pushed through the pick stage would
    // release three cycles late.
    file.commit();
    REQUIRE(file.buffer(0).busy);              // still busy on the fill cycle
    step(file);
    REQUIRE_FALSE(file.current_has_result());  // arbiter never sees it
    REQUIRE_FALSE(file.buffer(0).busy);        // slot freed (dropped)
    REQUIRE(file.buffer(0).filled_count == 0);
    REQUIRE(stats.loads_dropped_x0 == 1);

    // The freed slot is immediately reclaimable by a subsequent (real) load,
    // which still retires a writeback normally.
    apply_claim(file, 0, /*dest_reg=*/5);
    REQUIRE(file.buffer(0).busy);
    REQUIRE(file.try_write(0, /*entry=*/0, FULL_MASK, make_values(7),
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    settle_request(file);
    REQUIRE(file.current_has_result());
    REQUIRE(file.consume_result().dest_reg == 5);
    REQUIRE(stats.loads_dropped_x0 == 1);  // unchanged by the real load
}

TEST_CASE("LoadGatherBuffer: partial write populates only selected slots",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);
    apply_claim(file, 0, 1);

    // Mask with 8 set bits (lanes 0, 4, 7, 12, 17, 20, 25, 31).
    const uint32_t mask = (1u << 0) | (1u << 4) | (1u << 7) | (1u << 12) |
                          (1u << 17) | (1u << 20) | (1u << 25) | (1u << 31);
    auto values = make_values(1000);
    REQUIRE(file.try_write(0, /*entry=*/0, mask, values,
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
    L1Cache cache(CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH,
                  mem_if, gather_file, stats);

    // One cycle of the memory subsystem, in TimingModel::tick() order.
    auto pump = [&]() {
        gather_file.seed_next();
        gather_file.evaluate();
        cache.evaluate();
        mem_if.evaluate();
        cache.drain_write_buffer();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        mem_responses.commit();
        mem_write_acks.commit();
    };
    // The cache accepts one command at a time and its attempt spans several
    // cycles, so a direct-API caller re-presents until the face frees.
    auto accept = [&](auto present, uint32_t budget = 64) {
        for (uint32_t i = 0; i < budget; ++i) {
            if (present()) {
                cache.commit();
                gather_file.commit();
                mem_responses.commit();
                mem_write_acks.commit();
                return true;
            }
            pump();
        }
        return false;
    };
    auto claim = [&](uint32_t warp_id, uint8_t dest_reg) {
        apply_claim(gather_file, warp_id, dest_reg);
    };

    // Pre-install the line that lane 0's address will map to, via a separate
    // warp so we don't perturb warp 0's gather buffer.
    auto results = make_values(0);
    claim(/*warp_id=*/1, 3);
    REQUIRE(accept([&] { return cache.process_load(0, 1, FULL_MASK, results, 1, 0, 0); }));
    for (uint32_t i = 0; i < 8 * MEM_LATENCY + 64 && !gather_file.current_has_result(); ++i) {
        pump();
    }
    REQUIRE(gather_file.current_has_result());
    (void)gather_file.consume_result();
    gather_file.commit();
    pump();

    // Now issue a serialized load on warp 0: lane 0 hits line 0, lanes 1..31
    // miss into distinct lines.
    claim(/*warp_id=*/0, /*dest_reg=*/9);
    auto values = make_values(500);

    // Lane 0 — hit. Its single lane reaches the buffer only once the array's
    // pipeline has run out, so pump until it lands.
    REQUIRE(accept([&] {
        return cache.process_load(/*addr=*/0, 0, /*mask=*/1u, values, 1, 0, 0);
    }));
    for (uint32_t i = 0; i < 32 && gather_file.buffer(0).filled_count < 1; ++i) pump();
    REQUIRE(gather_file.buffer(0).filled_count == 1);
    REQUIRE_FALSE(gather_file.current_has_result());

    // Lanes 1..31 — each a miss on a distinct line, presented until accepted.
    for (uint32_t lane = 1; lane < WARP_SIZE; ++lane) {
        uint32_t addr = static_cast<uint32_t>(lane) * LINE_SIZE * 100;
        uint32_t mask = 1u << lane;
        REQUIRE(accept([&] { return cache.process_load(addr, 0, mask, values, 1, 0, 0); },
                       /*budget=*/64));
    }

    // Only slot 0 is filled while the misses are still outstanding.
    REQUIRE(gather_file.buffer(0).filled_count >= 1);
    REQUIRE_FALSE(gather_file.current_has_result());

    // Drain the fills one cycle at a time, verifying the writeback does not
    // fire early: the buffer is complete only when the LAST drain replays.
    for (uint32_t cycle = 0; cycle < 4096; ++cycle) {
        pump();
        uint32_t filled_now = gather_file.buffer(0).filled_count;
        if (filled_now < WARP_SIZE) {
            REQUIRE_FALSE(gather_file.current_has_result());
        } else {
            break;
        }
    }

    REQUIRE(gather_file.buffer(0).filled_count == WARP_SIZE);
    // The request follows the completion by the pick and the value store's
    // read (§5.2.1); the loop above already proved it never fired early.
    for (uint32_t i = 0; i < LSU_GATHER_WB_REQUEST_CYCLES + 1 &&
                         !gather_file.current_has_result();
         ++i) {
        pump();
    }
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
    L1Cache cache(CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH,
                  mem_if, gather_file, stats);
    LdStUnit ldst(8, 4, stats);
    CoalescingUnit coal(ldst, cache, gather_file, LINE_SIZE, stats);
    // Wire the cross-stage addr-gen FIFO (normally owned by TimingModel) and
    // commit it explicitly in the fixture's tick sequence.
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo;
    ldst.set_addr_gen_fifo(&addr_gen_fifo);
    coal.set_addr_gen_fifo(&addr_gen_fifo);

    // Exhaust warp 0's whole gather-entry SET without issuing a load: §5.2.1's
    // structural hazard is "no free entry", so one busy buffer out of
    // gather_entries does not stall anything.
    for (uint32_t e = 0; e < gather_file.entries_per_warp(); ++e) {
        apply_claim(gather_file, 0, static_cast<uint8_t>(1 + e));
    }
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

    apply_claim(file, 2, 11);
    auto values = make_values(1);
    REQUIRE(file.try_write(2, /*entry=*/0, FULL_MASK, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    // Latch the completion, then walk the request pipeline.
    file.commit();
    settle_request(file);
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
    REQUIRE_FALSE(file.buffer(2).busy);

    // Re-claim must succeed (no assert, buffer clean).
    apply_claim(file, 2, 13);
    REQUIRE(file.buffer(2).busy);
}

TEST_CASE("LoadGatherBuffer: round-robin emission across two completed buffers",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    // The gather-buffer write port is a single shared resource (spec §5.3
    // Port model — one line-to-gather-buffer extraction per cycle). Two
    // buffers completing therefore requires two cycles of try_write with a
    // commit between them. There is likewise ONE request face: the second
    // buffer's pick cannot fire until the first request has been accepted, so
    // a second completion sits behind a held request rather than racing it.
    // rr_pointer_ starts at 0, so the first winner is warp 1, then warp 3.
    apply_claim(file, 1, 5);
    apply_claim(file, 3, 7);
    auto v1 = make_values(100);
    auto v3 = make_values(200);
    REQUIRE(file.try_write(1, /*entry=*/0, FULL_MASK, v1,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.try_write(3, /*entry=*/0, FULL_MASK, v3,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();

    settle_request(file);
    REQUIRE(file.current_has_result());
    WritebackEntry first = file.consume_result();
    REQUIRE(first.warp_id == 1);
    REQUIRE(first.dest_reg == 5);
    // The accept frees the request face; the pointer it advances is what the
    // next pick reads, and that pick fires on the cycle after.
    file.commit();
    REQUIRE_FALSE(file.current_has_result());

    settle_request(file);
    REQUIRE(file.current_has_result());
    WritebackEntry second = file.consume_result();
    REQUIRE(second.warp_id == 3);
    REQUIRE(second.dest_reg == 7);
    file.commit();

    REQUIRE_FALSE(file.current_has_result());

    // Next completed buffer after warp 3 should wrap back and prefer the
    // lowest index first: complete warp 0 and warp 2 simultaneously. After
    // the previous emission rr_pointer_ is (3 + 1) % 4 = 0, so warp 0 wins.
    apply_claim(file, 0, 9);
    apply_claim(file, 2, 11);
    auto v0 = make_values(300);
    auto v2 = make_values(400);
    REQUIRE(file.try_write(0, /*entry=*/0, FULL_MASK, v0,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.try_write(2, /*entry=*/0, FULL_MASK, v2,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();

    settle_request(file);
    WritebackEntry third = file.consume_result();
    REQUIRE(third.warp_id == 0);
    // consume_result() stages the release (and the round-robin pointer
    // advance) for commit(), which also frees the request face.
    file.commit();
    settle_request(file);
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
    apply_claim(file, 0, 3);

    // FILL runs first (cache.cpp schedules handle_responses before hit-path
    // writes), so the port is consumed by the FILL. A same-cycle HIT must
    // return false and bump the port-conflict counter.
    auto fill_vals = make_values(10);
    REQUIRE(file.try_write(0, /*entry=*/0, 0x1u, fill_vals,
                           LoadGatherBufferFile::GatherWriteSource::FILL));

    auto hit_vals = make_values(999);
    REQUIRE_FALSE(file.try_write(0, /*entry=*/0, 0x2u, hit_vals,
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
    REQUIRE(file.try_write(0, /*entry=*/0, 0x2u, hit_vals,
                           LoadGatherBufferFile::GatherWriteSource::HIT));
    // commit() to observe the HIT fill.
    file.commit();
    REQUIRE(buf.slot_valid[1]);
    REQUIRE(buf.values[1] == 1000);
    REQUIRE(buf.filled_count == 2);
}

// ===========================================================================
// Warp-divergence tests: gather completion under a partial active
// mask (spec §5.2.1 -- "completion is filled_count == popcount(expected_mask),
// not filled_count == 32 ... a divergent load's inactive lanes are never
// claimed a slot ... and so correctly never block completion"). This is the
// "divergent load never hangs" regression: if completion were compared
// against WARP_SIZE instead of popcount(expected_mask), a load claimed under a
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
    // The claim latches expected_mask; its busy level is published by the
    // flip that follows evaluate().
    apply_claim(file, 0, /*dest_reg=*/9, /*active_mask=*/mask);
    REQUIRE(file.buffer(0).busy);

    auto values = make_values(500);
    // Write exactly the masked lanes -- exactly what the coalescer's
    // residual-mask-seeded drain (spec §5.2) would produce for a divergent
    // load: inactive lanes never generate a line request, so they never
    // reach try_write() at all.
    REQUIRE(file.try_write(0, /*entry=*/0, mask, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();  // flips BOTH the claim's expected_mask and the fill into current

    REQUIRE(file.buffer(0).expected_mask == mask);
    // The regression: filled_count == popcount(mask) == 8, NOT 32, so
    // completion must fire now. A filled_count == WARP_SIZE check would leave
    // current_has_result() false forever, since no more lanes will ever be
    // written for this load.
    REQUIRE(file.buffer(0).filled_count == 8);
    settle_request(file);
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
    REQUIRE_FALSE(file.buffer(0).busy); // buffer released normally
}

// The writeback record carries the load's active mask (spec §2.6, §4.7): the
// writeback boundary trace reports it and the issue-stream diff compares it, so
// an entry left at the all-lanes default misreports every divergent load.
TEST_CASE("LoadGatherBuffer: the writeback entry carries the claim's active mask",
          "[gather_buffer][divergence]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    const uint32_t mask = 0x0000F0F0u;
    apply_claim(file, /*warp_id=*/2, /*dest_reg=*/6, /*active_mask=*/mask);
    REQUIRE(file.try_write(2, /*entry=*/0, mask, make_values(40),
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    settle_request(file);
    REQUIRE(file.current_has_result());

    const WritebackEntry wb = file.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.warp_id == 2);
    REQUIRE(wb.active_mask == mask);
}

TEST_CASE("LoadGatherBuffer: a full-mask (uniform) load still requires all "
          "32 slots to complete (contrast)", "[gather_buffer][divergence]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    // Default active_mask == 0xFFFFFFFFu (uniform / non-divergent caller) --
    // bit-identical to the pre-divergence WARP_SIZE check.
    apply_claim(file, 0, /*dest_reg=*/9);
    REQUIRE(file.buffer(0).busy);

    // Write the SAME 8-lane subset as the partial-mask test above.
    const uint32_t mask = (1u << 0) | (1u << 4) | (1u << 7) | (1u << 12) |
                          (1u << 17) | (1u << 20) | (1u << 25) | (1u << 31);
    auto values = make_values(500);
    REQUIRE(file.try_write(0, /*entry=*/0, mask, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();  // flips both the claim's expected_mask and the fill into current

    REQUIRE(file.buffer(0).expected_mask == FULL_MASK);
    // Unlike the divergent case above, 8 of 32 is NOT enough for a uniform
    // (full-mask) load.
    REQUIRE(file.buffer(0).filled_count == 8);
    REQUIRE_FALSE(file.current_has_result());

    // Fill the remaining 24 lanes; only now does completion fire.
    const uint32_t remaining = ~mask;
    REQUIRE(file.try_write(0, /*entry=*/0, remaining, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.buffer(0).filled_count == WARP_SIZE);
    settle_request(file);
    REQUIRE(file.current_has_result());
}

// §5.2.1 *Allocation and release*: `busy` is a REGISTERED level, never
// combinationally forwarded — a claim taken on one cycle is visible to the
// coalescing unit's start gate only on the next. The one-cycle lag is what
// the coalescer's explicit same-warp start term exists to cover; a file that
// forwarded the staged buffer instead would make that term dead code and
// would publish a claim the producer has no way to have seen.
//
// The load-bearing assertion is the one on the APPLY cycle: evaluate() has
// already written the staged buffer there, so a reader of `next` rather than
// `current` reports busy a cycle early. Every other case in this file asserts
// only the positive, which a combinational forward would also satisfy.
TEST_CASE("LoadGatherBuffer: a claim's busy level publishes one cycle after it is taken",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    REQUIRE_FALSE(file.buffer(1).busy);
    file.claim(/*warp_id=*/1, /*entry=*/0, /*dest_reg=*/5, /*pc=*/0, /*issue_cycle=*/0,
               /*raw_instruction=*/0);
    // The claim request itself is registered: staging it changes nothing a
    // reader can see.
    REQUIRE_FALSE(file.buffer(1).busy);
    file.commit();
    // The request is committed; the buffer has still not been touched.
    REQUIRE_FALSE(file.buffer(1).busy);

    file.evaluate();
    // The deferred claim has been applied — into the STAGED buffer. Nothing
    // outside the file may observe it yet.
    REQUIRE_FALSE(file.buffer(1).busy);
    REQUIRE_FALSE(file.current_file_busy());

    file.commit();
    REQUIRE(file.buffer(1).busy);
    REQUIRE(file.current_file_busy());
    // The claim landed on the buffer it named and no other.
    REQUIRE(file.buffer(1).dest_reg == 5);
    for (uint32_t w = 0; w < NUM_WARPS; ++w) {
        if (w != 1) REQUIRE_FALSE(file.buffer(w).busy);
    }
}

// §5.2.1 *`x0`-destination drop*: "The drop does **not** advance the
// round-robin writeback pointer — an `x0` load never competes for the port, so
// it must not perturb the fairness ordering among real loads."
//
// The pointer is private and unobservable, so the clause is pinned through the
// only thing it changes: which real buffer wins the next pick. The pointer
// starts at 0. Warp 1 is the buffer that drops, and warps 0 and 2 complete
// together. With the pointer untouched the scan starts at 0 and warp 0 wins;
// a drop that advanced it to (1 + 1) % 4 = 2 would start the scan at 2 and
// hand the port to warp 2 instead, starving the older buffer.
TEST_CASE("LoadGatherBuffer: an x0 drop leaves the round-robin pointer untouched",
          "[gather_buffer]") {
    Stats stats;
    LoadGatherBufferFile file(NUM_WARPS, stats);

    apply_claim(file, /*warp_id=*/0, /*dest_reg=*/5);
    apply_claim(file, /*warp_id=*/1, /*dest_reg=*/0);   // x0 — will be dropped
    apply_claim(file, /*warp_id=*/2, /*dest_reg=*/7);

    // Complete the x0 buffer first and let its drop run, so the pointer has
    // every opportunity to move before a real candidate exists.
    auto v = make_values(100);
    REQUIRE(file.try_write(1, /*entry=*/0, FULL_MASK, v,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    step(file);
    REQUIRE(stats.loads_dropped_x0 == 1);
    REQUIRE_FALSE(file.buffer(1).busy);
    REQUIRE_FALSE(file.current_has_result());   // it never reached the arbiter

    // Now complete both real buffers. The port is single, so they land on
    // consecutive cycles.
    REQUIRE(file.try_write(0, /*entry=*/0, FULL_MASK, v,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.try_write(2, /*entry=*/0, FULL_MASK, v,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();

    settle_request(file);
    REQUIRE(file.current_has_result());
    const WritebackEntry first = file.consume_result();
    CHECK(first.warp_id == 0u);       // the unperturbed pointer's pick
    CHECK(first.dest_reg == 5u);
    file.commit();

    // The accepted writeback is what moves the pointer, so warp 2 follows.
    settle_request(file);
    REQUIRE(file.current_has_result());
    const WritebackEntry second = file.consume_result();
    CHECK(second.warp_id == 2u);
    CHECK(second.dest_reg == 7u);
    file.commit();
    CHECK(stats.loads_dropped_x0 == 1);
}
