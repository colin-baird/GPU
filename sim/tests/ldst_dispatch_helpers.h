#pragma once

// Shared LD/ST-path test helpers: the DispatchInput builders for load/store
// instructions with explicit per-lane addresses, and the settle loop that
// walks an accepted op through address generation into the coalescer-facing
// addr-gen FIFO. Single source of truth for the test TUs that drive the
// LD/ST -> coalescer -> L1 chain directly (test_coalescing.cpp,
// test_line_port_beats.cpp), avoiding bit-for-bit duplicate builders.
//
// Scope note (same rule as rv32_encode.h): only helpers that are genuinely
// identical across their users live here. The harness *fixtures* those TUs
// wrap around these helpers stay file-local on purpose — they differ in
// geometry constants (memory latency, MSHR count, write-buffer depth) and in
// tick discipline (whether seed_next() runs at tick top, whether completed
// gather results are auto-consumed), and those differences are load-bearing
// for the cycle arithmetic in each file's assertions.

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/reg.h"

#include <array>
#include <cstdint>

namespace gpu_sim {

// Build a DispatchInput for a load instruction with given per-lane addresses.
// `active_mask` (spec §2.6) defaults to all-ones (uniform / non-divergent);
// callers testing the masked residual seed pass an explicit partial mask.
inline DispatchInput make_load_dispatch(uint32_t warp_id, uint8_t dest_reg,
                                        const std::array<uint32_t, WARP_SIZE>& addrs,
                                        uint32_t active_mask = 0xFFFFFFFFu) {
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
    input.trace.is_store = false;
    input.trace.mem_addresses = addrs;
    input.trace.active_mask = active_mask;
    input.trace.decoded.rd = dest_reg;
    input.trace.decoded.has_rd = true;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.results[i] = 100 + i;
        input.trace.mem_size[i] = 4;
    }
    return input;
}

// Build a DispatchInput for a store with given per-lane addresses.
// `active_mask` defaults to all-ones; see make_load_dispatch() above.
inline DispatchInput make_store_dispatch(uint32_t warp_id,
                                         const std::array<uint32_t, WARP_SIZE>& addrs,
                                         uint32_t active_mask = 0xFFFFFFFFu) {
    DispatchInput input;
    input.warp_id = warp_id;
    input.pc = 0;
    input.decoded.type = InstructionType::STORE;
    input.decoded.target_unit = ExecUnit::LDST;
    input.decoded.mem_op = MemOp::SW;
    input.trace.warp_id = warp_id;
    input.trace.is_load = false;
    input.trace.is_store = true;
    input.trace.mem_addresses = addrs;
    input.trace.active_mask = active_mask;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.mem_size[i] = 4;
        input.trace.store_data[i] = i;
    }
    return input;
}

// Bring the ldst unit to the state where its FIFO has a pending entry.
// Commit the cross-stage addr-gen FIFO each cycle so the staged push actually
// lands in the committed deque (LdStUnit::commit does not mutate the FIFO
// directly).
inline void settle_ldst(LdStUnit& ldst, RegFifo<AddrGenFIFOEntry>& addr_gen_fifo) {
    for (uint32_t i = 0; i < 16 && ldst.current_fifo_empty(); ++i) {
        ldst.evaluate();
        ldst.commit();
        addr_gen_fifo.commit();
    }
}

} // namespace gpu_sim
