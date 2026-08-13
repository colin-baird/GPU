/* ============================================================================
 * copy_bw_kernel.c — pure copy-engine (operand tile fetcher) bandwidth probe.
 *
 * Warp 0 streams global memory into the scratchpad through the async copy
 * engine and does nothing else: no tensor-array work, no epilog. The only
 * consumer of the fetched bytes is the scratchpad itself, so the achieved read
 * bandwidth is bounded by the engine's line-buffer budget
 * (`copy_engine_max_inflight`, which bounds RESIDENT lines -- a buffer is held
 * until its row is written) and the external memory, never by a downstream
 * unit's ability to drain. That is what separates a supply-side bandwidth
 * measurement from a demand-limited one: in a real matmul the systolic array
 * paces the fetcher, and the bandwidth observed there says more about the array
 * than about memory.
 *
 * A single warp can hold the engine saturated because `gpu_cp_async` is
 * asynchronous and the wait is a wait_group, so the issuing warp only blocks
 * when it runs further than IN_FLIGHT_TARGET descriptors ahead.
 *
 * Warps 1.. optionally generate write-through store traffic (`store_words`),
 * which answers a separate question: whether concurrent stores depress the
 * achievable read bandwidth — through DRAM bus turnaround and shared
 * request-path occupancy — by more than their share of the bytes.
 *
 * Kernel arguments (x1..x6):
 *   a0 = global source base (byte address, 4-aligned)
 *   a1 = SMEM destination base (byte address, 256-aligned for TILE mode)
 *   a2 = number of descriptors warp 0 issues
 *   a3 = packed copy shape (GPU_CP_SHAPE_PACK(rows, row_bytes, mode))
 *   a4 = global row stride in bytes (S)
 *   a5 = store iterations per lane on warps 1.. (0 = no store traffic)
 *
 * Each descriptor's source advances by rows*stride so the stream walks forward
 * and never re-reads a line; the destination cycles over SMEM_SLOTS scratchpad
 * slots, which is legal because nothing reads the data back.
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

/* Global region the store-traffic warps write into, clear of the streamed
 * source region so writes never alias the reads under test. */
#define STORE_REGION_BASE 0x2000000u
#define STORE_REGION_SPAN 0x0100000u

void kernel_main(uint32_t gsrc_base, uint32_t sdst_base, uint32_t n_desc,
                 uint32_t shape_packed, uint32_t stride, uint32_t store_words) {
    const uint32_t warp = gpu_warp_id();

    if (warp != 0u) {
        /* Each lane walks its own 128-B-spaced addresses so every store dirties
         * a distinct line and the write-through L1 retires a full line to DRAM
         * per store -- the traffic shape a real requant epilog produces. */
        if (store_words == 0u) return;
        const uint32_t base =
            STORE_REGION_BASE + warp * STORE_REGION_SPAN + (gpu_lane_id() << 7);
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < store_words; ++i) {
            *(volatile uint32_t*)(base + off) = i;
            off += 4096u;
            off = (off >= STORE_REGION_SPAN) ? 0u : off;
        }
        return;
    }

    gpu_cp_shape(stride, shape_packed);

    /* rows lives in bits [27:16] of the packed shape word. */
    const uint32_t rows = (shape_packed >> 16) & 0xFFFu;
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
