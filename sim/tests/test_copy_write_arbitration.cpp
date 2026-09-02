// Adversarial tests for the copy engine's SCRATCHPAD WRITE-PORT grant
// against the SIMT store path (gpu_architectural_spec.md sec 5.7,
// "Copy-engine ownership (write ports, absolute priority)").
//
// This is the mirror image of test_smem_stream_arbitration.cpp's read-port
// handshake with the roles swapped, and every clause below is a distinct
// spec sentence:
//
//   * Registered grant + combinational backward acquire wire. Ownership is a
//     Reg<bool> (one cycle to acquire, one to release) closed against the
//     one-cycle acquisition race by `next_smem_write_acquire()`, which the
//     SharedMemoryUnit's STORE-pop gate ORs with the committed grant. A
//     same-cycle tie therefore resolves in the ENGINE's favor.
//   * In-flight SHSTs finish first. Before asserting the acquire the engine
//     reads `SharedMemoryUnit::current_write_port_busy()` (committed), so a
//     multi-cycle bank-conflict serialization already draining completes --
//     the engine never truncates one.
//   * What the grant blocks. Under the default dual-port (1R1W) banks only
//     SHST pops are withheld; SHLD pops are unaffected (they contend with
//     the streamer's READ grant, not this one). Under single-port banks the
//     grant blocks the whole pop path, and the engine additionally may not
//     acquire while the tensor streamer holds its read grant
//     (streamer > engine > SIMT).
//   * `copy_write_port_blocked_shst_cycles` counts the withheld cycles --
//     the priority-inversion watch counter (Appendix B.3).
//
// Driven at the unit level (CopyEngine + SharedMemoryUnit + a TensorUnit over
// a local cross-stage shared-memory RegFifo), in the production sweep order
// copy_engine -> tensor -> shared_mem_unit, so the backward acquire wire is
// driven before its consumer reads it.

#include "catch.hpp"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/trace_event.h"

#include <array>
#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kLine = 128;
constexpr uint32_t kBanks = 32;
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kLatency = 4;
constexpr uint32_t kBramLatency = 1;

// A shared-memory FIFO entry whose per-lane addresses give a chosen
// bank-conflict degree: `degree` distinct words on one bank means the drain
// occupies kBramLatency + degree cycles (spec sec 5.7).
AddrGenFIFOEntry make_shared_entry(uint32_t warp_id, bool is_load,
                                   uint32_t degree) {
    AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = warp_id;
    e.dest_reg = is_load ? 5 : 0;
    e.issue_cycle = 0;
    e.trace.warp_id = warp_id;
    e.trace.pc = 0x100;
    e.trace.is_shared_load = is_load;
    e.trace.is_shared_store = !is_load;
    e.trace.active_mask = 0xFFFFFFFFu;
    e.trace.decoded.rd = e.dest_reg;
    e.trace.decoded.has_rd = is_load;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        // Lane i -> word (i % degree) * num_banks: `degree` distinct words
        // all mapping to bank 0, every other lane broadcasting one of them.
        // Degree 1 is conflict-free.
        e.trace.mem_addresses[i] =
            static_cast<uint32_t>((i % degree) * kBanks * 4u);
        e.trace.results[i] = 0xA000 + i;
        e.trace.mem_size[i] = 4;
    }
    return e;
}

// CopyEngine + SharedMemoryUnit + TensorUnit over a local cross-stage
// shared-memory RegFifo, ticked in the production sweep order.
struct ArbFixture {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    RegFifo<AddrGenFIFOEntry> smem_fifo;
    FixedLatencyMemory mem;
    SharedMemoryUnit smem;
    TensorUnit tensor;
    CopyEngine engine;
    uint64_t cycle = 0;

    explicit ArbFixture(bool dual_port = true)
        : mem(kLatency, stats),
          smem(kBanks, kBramLatency, stats, dual_port),
          tensor(/*array_dim=*/16, /*fifo_depth=*/16, stats, kBanks),
          engine(/*fifo_depth=*/8, /*max_inflight=*/4, kNumMshrs, kLine,
                 kBanks, stats, dual_port) {
        mem.set_response_queues(&responses, &write_acks);
        smem.set_shared_mem_fifo(&smem_fifo);
        smem.set_tensor_unit(&tensor);
        smem.set_copy_engine(&engine);
        tensor.set_shared_memory_unit(&smem);
        engine.set_memory_interface(&mem);
        engine.set_shared_memory_unit(&smem);
        engine.set_tensor_unit(&tensor);
    }

    static DispatchInput make_desc(uint32_t warp, uint32_t src_base,
                                   uint32_t rows, uint32_t row_bytes) {
        DispatchInput input;
        input.decoded.type = InstructionType::COPY_ASYNC;
        input.decoded.target_unit = ExecUnit::COPY;
        input.warp_id = warp;
        input.trace.copy_src_base = src_base;
        input.trace.copy_dest_base = 0;
        input.trace.copy_row_stride = row_bytes;
        input.trace.copy_shape_packed =
            (isa::COPY_MODE_LINEAR << isa::COPY_SHAPE_MODE_SHIFT) |
            (rows << isa::COPY_SHAPE_ROWS_SHIFT) |
            (row_bytes << isa::COPY_SHAPE_ROW_BYTES_SHIFT);
        return input;
    }

    static DispatchInput make_tmma(uint32_t a_base, uint32_t b_base) {
        DispatchInput input;
        input.decoded.type = InstructionType::TMMA;
        input.decoded.target_unit = ExecUnit::TENSOR;
        input.warp_id = 0;
        input.trace.tensor_a_base = a_base;
        input.trace.tensor_b_base = b_base;
        return input;
    }

    void push_smem(const AddrGenFIFOEntry& e) { smem_fifo.stage_push(e); }

    void tick(const DispatchInput* copy_in = nullptr,
              const DispatchInput* tensor_in = nullptr) {
        engine.seed_next();
        tensor.seed_next();
        smem.seed_next();
        mem.evaluate_fabric();
        if (copy_in != nullptr) engine.accept(*copy_in, cycle);
        engine.evaluate();
        if (tensor_in != nullptr) tensor.accept(*tensor_in, cycle);
        tensor.evaluate();
        smem.evaluate();
        engine.commit();
        tensor.commit();
        smem.commit();
        mem.commit();
        // Ungated cross-stage FIFO commit pass.
        smem_fifo.commit();
        responses.commit();
        write_acks.commit();
        ++cycle;
    }

    // Ticks until the engine's COMMITTED write-port grant reads true (or
    // `limit` cycles elapse). Returns the cycle it first read true, or 0.
    uint64_t run_to_grant(uint64_t limit = 200) {
        for (uint64_t i = 0; i < limit; ++i) {
            tick();
            if (engine.current_smem_write_owned()) return cycle;
        }
        return 0;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Claim: while the engine holds -- or is acquiring -- the write-port grant, a
// SHST at the shared-memory FIFO head does NOT pop, and every withheld cycle
// is recorded in copy_write_port_blocked_shst_cycles (spec sec 5.7,
// Appendix B.3).
//
// A model with no store-side gate at all would drain the store on the very
// first cycle it reached the head, leaving the counter at zero and letting
// both masters drive the write ports in the same cycle.
// ---------------------------------------------------------------------------
TEST_CASE("CopyWriteArbitration: the engine's grant withholds a queued SHST "
          "and the watch counter records it",
          "[copy][smem][arbitration]") {
    ArbFixture f;
    // Eight rows: long enough that the grant is held across many cycles.
    const DispatchInput d = ArbFixture::make_desc(0, 0x1000, 8, kLine);
    f.tick(&d);
    const uint64_t grant_cycle = f.run_to_grant();
    REQUIRE(grant_cycle != 0);
    REQUIRE(f.stats.shared_mem_stores == 0);

    f.push_smem(make_shared_entry(1, /*is_load=*/false, /*degree=*/1));
    const uint64_t blocked_before = f.stats.copy_write_port_blocked_shst_cycles;
    uint64_t held_cycles = 0;
    for (uint64_t i = 0; i < 400 && f.engine.current_smem_write_owned(); ++i) {
        f.tick();
        if (f.stats.shared_mem_stores == 0) ++held_cycles;
    }
    CHECK(held_cycles > 0);
    CHECK(f.stats.copy_write_port_blocked_shst_cycles > blocked_before);
    // The counter counts exactly the cycles the store sat at the head with
    // the grant asserted -- never more.
    CHECK(f.stats.copy_write_port_blocked_shst_cycles <= held_cycles);

    // Once the engine releases, the store drains.
    for (uint64_t i = 0; i < 40 && f.stats.shared_mem_stores == 0; ++i) f.tick();
    CHECK(f.stats.shared_mem_stores == 1);
    CHECK(f.stats.copy_descriptors_completed == 1);
}

// ---------------------------------------------------------------------------
// Claim: an in-flight SHST bank-conflict serialization completes before the
// engine takes over -- the engine reads the SharedMemoryUnit's COMMITTED
// write-port-busy predicate before asserting the acquire (spec sec 5.7). A
// model that acquired unconditionally would truncate the drain.
//
// The store names 8 distinct words in one bank, so the rows differ within a
// phase and it takes the word-serial drain: it occupies the write ports for
// kBramLatency + (2*8 + 2) = 19 cycles (spec sec 5.7's slow-store count). It
// pops long before the engine's line returns, so the engine's grant must be
// delayed until the drain finishes.
// ---------------------------------------------------------------------------
TEST_CASE("CopyWriteArbitration: an in-flight SHST serialization drains before "
          "the engine acquires",
          "[copy][smem][arbitration]") {
    constexpr uint32_t kDegree = 8;
    constexpr uint32_t kSlowStoreService = 2 * kDegree + 2;
    ArbFixture f;
    // Queue the store first so it is mid-drain when the engine wants in.
    f.push_smem(make_shared_entry(1, /*is_load=*/false, kDegree));
    const DispatchInput d = ArbFixture::make_desc(0, 0x1000, 1, kLine);
    f.tick(&d);   // cycle 1: descriptor accepted; the store commits into the FIFO
    f.tick();     // cycle 2: the store is head-visible (admission at push + 2)
    REQUIRE(f.stats.shared_mem_stores == 0);

    // Cycle 3: the store pops and begins its (kBramLatency +
    // kSlowStoreService)-cycle drain; the engine's line read is in flight.
    f.tick();
    REQUIRE(f.stats.shared_mem_stores == 1);
    REQUIRE(f.smem.current_write_port_busy());

    // While the store is mid-drain the engine must neither own nor acquire
    // the write ports, even once its row becomes ready.
    uint64_t drain_cycles = 0;
    while (f.smem.current_write_port_busy() && drain_cycles < 60) {
        CHECK_FALSE(f.engine.current_smem_write_owned());
        CHECK_FALSE(f.engine.next_smem_write_acquire());
        f.tick();
        ++drain_cycles;
    }
    CHECK(drain_cycles == kBramLatency + kSlowStoreService);
    CHECK_FALSE(f.smem.current_write_port_busy());

    // Now the engine may take the ports and complete.
    for (uint64_t i = 0; i < 60 && f.stats.copy_descriptors_completed == 0; ++i) {
        f.tick();
    }
    CHECK(f.stats.copy_descriptors_completed == 1);
}

// ---------------------------------------------------------------------------
// Claim: under the default dual-port (1R1W) banks the engine's grant covers
// only the WRITE ports -- a SHLD at the head pops and drains normally while
// the engine owns them (spec sec 5.7). The load path contends with the tensor
// streamer's READ grant, not this one.
//
// The falsifier is a gate that blocked the whole pop path unconditionally:
// the load would then be stuck for the engine's entire run, and the SHST
// watch counter would fire on a load (it must not -- it counts stores only).
// ---------------------------------------------------------------------------
TEST_CASE("CopyWriteArbitration: SHLD pops are unaffected by the engine's "
          "write-port grant under dual-port banks",
          "[copy][smem][arbitration]") {
    ArbFixture f(/*dual_port=*/true);
    const DispatchInput d = ArbFixture::make_desc(0, 0x1000, 8, kLine);
    f.tick(&d);
    REQUIRE(f.run_to_grant() != 0);

    f.push_smem(make_shared_entry(1, /*is_load=*/true, /*degree=*/1));
    // Three ticks: one for the push to commit, the head-visible cycle
    // (admission at push + 2, spec sec 5.7), then the pop under the grant.
    f.tick();
    REQUIRE(f.engine.current_smem_write_owned());
    f.tick();
    REQUIRE(f.engine.current_smem_write_owned());
    f.tick();
    CHECK(f.stats.shared_mem_loads == 1);
    // No SHST was ever withheld, so the store-only counter stays clean.
    CHECK(f.stats.copy_write_port_blocked_shst_cycles == 0);
}

// ---------------------------------------------------------------------------
// Claim: with shared_mem_dual_port = false there is one shared port per bank
// and exactly one owner at a time -- the engine's grant blocks the WHOLE pop
// path, loads included (spec sec 5.7 single-port fallback).
// ---------------------------------------------------------------------------
TEST_CASE("CopyWriteArbitration: single-port banks -- the engine's grant "
          "blocks SHLD as well as SHST",
          "[copy][smem][arbitration]") {
    ArbFixture f(/*dual_port=*/false);
    const DispatchInput d = ArbFixture::make_desc(0, 0x1000, 8, kLine);
    f.tick(&d);
    REQUIRE(f.run_to_grant() != 0);

    f.push_smem(make_shared_entry(1, /*is_load=*/true, /*degree=*/1));
    uint64_t held = 0;
    for (uint64_t i = 0; i < 400 && f.engine.current_smem_write_owned(); ++i) {
        f.tick();
        if (f.stats.shared_mem_loads == 0) ++held;
    }
    CHECK(held > 0);
    CHECK(f.stats.shared_mem_loads == 0);
    // Released -> the load drains.
    for (uint64_t i = 0; i < 40 && f.stats.shared_mem_loads == 0; ++i) f.tick();
    CHECK(f.stats.shared_mem_loads == 1);
}

// ---------------------------------------------------------------------------
// Claim: under single-port banks the ordering is streamer > engine > SIMT --
// the engine may NOT acquire while the tensor streamer holds its read grant
// (spec sec 5.7). Under dual-port banks the two grants are independent and
// may be held simultaneously, which is the whole point of 1R1W banks.
// ---------------------------------------------------------------------------
TEST_CASE("CopyWriteArbitration: single-port banks defer the engine to the "
          "tensor streamer's grant",
          "[copy][smem][arbitration]") {
    SECTION("single-port -- never both owners at once") {
        ArbFixture f(/*dual_port=*/false);
        const DispatchInput tmma = ArbFixture::make_tmma(0x0000, 0x4000);
        const DispatchInput d = ArbFixture::make_desc(0, 0x1000, 4, kLine);
        // Start the TMMA first so the streamer owns the port when the
        // engine's first row becomes ready.
        f.tick(nullptr, &tmma);
        f.tick(&d);
        bool streamer_seen = false;
        for (uint64_t i = 0; i < 600 && f.stats.copy_descriptors_completed == 0;
             ++i) {
            f.tick();
            if (f.tensor.current_smem_owned()) {
                streamer_seen = true;
                CHECK_FALSE(f.engine.current_smem_write_owned());
                CHECK_FALSE(f.engine.next_smem_write_acquire());
            }
        }
        CHECK(streamer_seen);
        CHECK(f.stats.copy_descriptors_completed == 1);
    }
    SECTION("dual-port -- read and write grants are independent") {
        ArbFixture f(/*dual_port=*/true);
        // A run of TMMAs keeps the streamer requesting fills for a long
        // window; eight copy rows keep the engine's grant asserted across it.
        const DispatchInput tmma0 = ArbFixture::make_tmma(0x0000, 0x4000);
        const DispatchInput tmma1 = ArbFixture::make_tmma(0x0200, 0x4100);
        const DispatchInput tmma2 = ArbFixture::make_tmma(0x0400, 0x4200);
        const DispatchInput d = ArbFixture::make_desc(0, 0x1000, 8, kLine);
        f.tick(&d, &tmma0);
        f.tick(nullptr, &tmma1);
        f.tick(nullptr, &tmma2);
        bool both_at_once = false;
        for (uint64_t i = 0; i < 600 && f.stats.copy_descriptors_completed == 0;
             ++i) {
            f.tick();
            if (f.tensor.current_smem_owned() &&
                f.engine.current_smem_write_owned()) {
                both_at_once = true;
            }
        }
        CHECK(f.stats.copy_descriptors_completed == 1);
        CHECK(both_at_once);
    }
}
