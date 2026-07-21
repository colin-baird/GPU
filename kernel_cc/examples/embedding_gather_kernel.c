/* ============================================================================
 * embedding_gather_kernel.c — C port of tests/embedding_gather/
 * embedding_gather_kernel.S (kernel_cc frontend).
 *
 * Pure gather: one token per lane (token = blockIdx.x * 32 + threadIdx.x),
 * each lane looks up its token id, then copies that token's `words`-word
 * embedding row from the table into the output. A straight `lw`/`sw` copy —
 * no tensor core, no shared memory. `total = num_warps*32` tokens, so the
 * bounds guard is the classic CUDA idiom (never taken when token_count is an
 * exact multiple of the lane count, which the bench guarantees, but kept for
 * fidelity with the .S). See embedding_gather_kernel.S for the register map.
 * ============================================================================ */
#include "gpu.h"

int kernel_main(uint32_t table_base, uint32_t token_base, uint32_t out_base,
                uint32_t words, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t token_index = gpu_warp_id() * 32u + gpu_lane_id();
    const uint32_t total = gpu_num_warps() * 32u;
    if (token_index >= total) {
        return 0; /* out-of-range lane: no token to gather */
    }

    const uint32_t token_id = gpu_load_u32(token_base + token_index * 4u);
    const uint32_t row_bytes = words * 4u;
    const uint32_t emb_row = table_base + token_id * row_bytes;
    const uint32_t out_row = out_base + token_index * row_bytes;

    /* Recompute each word address from the loop index rather than carrying two
     * running pointers — a power-of-two stride, so it costs a shift+add, not a
     * spill (resources/kernel_cc_programming_model.md sec 3). */
    for (uint32_t i = 0u; i < words; ++i) {
        gpu_store_u32(out_row + i * 4u, gpu_load_u32(emb_row + i * 4u));
    }
    return 0;
}
