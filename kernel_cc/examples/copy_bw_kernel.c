/* ============================================================================
 * copy_bw_kernel.c — pure copy-engine (operand tile fetcher) bandwidth probe.
 *
 * Streams global memory into the scratchpad through the async copy engine and
 * does nothing else: no tensor-array work, no SIMT loads, no epilog. The only
 * consumer of the fetched bytes is the scratchpad itself, so the achieved read
 * bandwidth is bounded by the engine's outstanding-read budget
 * (`copy_engine_max_inflight`) and the external memory, never by a downstream
 * unit's ability to drain. That is what separates a supply-side bandwidth
 * measurement from a demand-limited one: in a real matmul the systolic array
 * paces the fetcher, and the bandwidth observed there says more about the array
 * than about memory.
 *
 * Warp 0 alone issues the descriptors. A single warp can hold the engine
 * saturated because `gpu_cp_async` is asynchronous and the wait is a
 * wait_group, so the issuing warp only blocks when it is further ahead than
 * IN_FLIGHT_TARGET descriptors — every other resident warp would only add
 * scratchpad write-port contention that has nothing to do with the question.
 *
 * Kernel arguments (x1..x6):
 *   a0 = global source base (byte address, 4-aligned)
 *   a1 = SMEM destination base (byte address, 256-aligned for TILE mode)
 *   a2 = number of descriptors to issue
 *   a3 = rows per descriptor (R)
 *   a4 = bytes per row (L, multiple of 16)
 *   a5 = global row stride in bytes (S)
 *
 * Each descriptor's source advances by R*S so the stream walks forward through
 * memory and never re-reads a line; the destination cycles over SMEM_SLOTS
 * scratchpad slots, which is legal because nothing reads the data back.
 * ==========================================================================*/
#include "gpu.h"

/* Descriptors the issuing warp stays ahead by. Set above any plausible
 * copy_engine_max_inflight so the engine's own budget -- not this software
 * wait -- is the binding constraint across a sweep. */
#define IN_FLIGHT_TARGET 256

/* Distinct 256-B-aligned scratchpad destinations to round-robin over, so
 * consecutive descriptors do not serialize on one destination region. */
#define SMEM_SLOTS 16u
#define SMEM_SLOT_BYTES 2048u

void kernel_main(uint32_t gsrc_base, uint32_t sdst_base, uint32_t n_desc,
                 uint32_t rows, uint32_t row_bytes, uint32_t stride) {
    if (gpu_warp_id() != 0u) return;

    gpu_cp_shape(stride, GPU_CP_SHAPE_PACK(rows, row_bytes, GPU_CP_MODE_TILE));

    const uint32_t src_step = rows * stride;
    uint32_t gsrc = gsrc_base;
    uint32_t slot = 0u;
    for (uint32_t i = 0u; i < n_desc; ++i) {
        gpu_cp_async(gsrc, sdst_base + slot * SMEM_SLOT_BYTES);
        gsrc += src_step;
        slot = (slot + 1u == SMEM_SLOTS) ? 0u : slot + 1u;
        gpu_cp_wait_group(IN_FLIGHT_TARGET);
    }
    gpu_cp_wait();
}
