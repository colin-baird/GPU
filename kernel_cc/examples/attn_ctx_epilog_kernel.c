/* ============================================================================
 * attn_ctx_epilog_kernel.c — the attention context epilog as a STANDALONE
 * elementwise launch (kernel_cc frontend). This is attention_head_kernel.c's
 * phase 7b with its int32 P.V accumulator C read from DRAM instead of SMEM: the
 * ONE new kernel the DECOMPOSED prefill-attention path needs, so that the
 * [T][T] score matrix and the P.V accumulator can live in DRAM and the two
 * matmuls can be ordinary `matmul_shared` launches at any T.
 *
 * See attn_ctx_epilog_params.h for the full contract (args, math, the
 * decomposed pipeline it closes, and why head_dim is compile-time while the row
 * count is a runtime arg).
 *
 * Per row i: (eexp, mant) = RECIP_NORM(den[i]); per column
 *   raw = rshift_round(C[i][col] * mant, eexp)
 *   ctx[i][col] = sat8(sra_round(raw * cx_m[col], cx_s))
 * Bit-identical to attention_head phase 7b and to
 * gpt2_golden::attn_ctx_epilog_row_reference.
 *
 * cx_s arrives as a kernel ARG (a0-a5 are seeded warp-uniform), so the 64-bit
 * variable-shift lowering's internal branches prune (the kernel_cc runtime-
 * shift-amount note). eexp comes from a SMEM-free DRAM load of den[i] followed
 * by RECIP_NORM, which the divergence pass conservatively taints — its shift is
 * instrumented but the value is warp-uniform in fact, so it never splits the
 * active mask at run time (the same construction attention_head phase 7b uses).
 * ============================================================================ */
#include "gpu.h"
#include "attn_ctx_epilog_params.h"

/* Round-to-nearest arithmetic right shift by a runtime k >= 1 (mirrors
 * gpt2_model.py sra_round for k > 0). */
static inline int32_t ace_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Round-to-nearest right shift by a RUNTIME amount k >= 0 — mirrors numpy
 * rshift_round exactly, including rshift_round(v, 0) == v (den == 1 gives
 * RECIP_NORM eexp == 0; see attention_head_params.h). */
static inline int32_t ace_rshift_round_rt(int64_t v, uint32_t k) {
    if (k == 0u) {
        return (int32_t)v;
    }
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Branchless signed min/max via gpu_select (values, not control flow) — an
 * if-clamp on the per-lane cq would split the active mask at run time. */
static inline int32_t ace_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t ace_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t ace_sat8(int32_t v) {
    return ace_smax(ace_smin(v, ACE_SAT8), -ACE_SAT8);
}

int kernel_main(uint32_t c_base_a, uint32_t den_base_a, uint32_t ctx_out_a,
                uint32_t cx_m_base_a, uint32_t cx_s, uint32_t rows_a) {
    const uint32_t lane = gpu_lane_id();
    /* Rows are dealt over the SM-global warp grid, or over the SM's own warps
     * in a slot round (arg5's high half; gpu.h SLOT ROUNDS). */
    const uint32_t slot_word = rows_a;
    if (gpu_slot_idle(slot_word)) {
        return 0;
    }
    const uint32_t slot_off = gpu_slot_offset(slot_word);
    const uint32_t rows = gpu_slot_count(slot_word);
    const uint32_t gwarp = gpu_slot_grid_warp_id(slot_word);
    const uint32_t gnw = gpu_slot_grid_num_warps(slot_word);
    const uint32_t c_base = c_base_a + slot_off;
    const uint32_t den_base = den_base_a + slot_off;
    const uint32_t ctx_out = ctx_out_a + slot_off;
    const uint32_t cx_m_base = cx_m_base_a + slot_off;

    /* rows <= gnw (one wave) skips the iterative DIVIDE (the layernorm_full /
     * requant_epilog idiom); the bound stays warp-uniform either way. */
    const uint32_t num_waves =
        (rows <= gnw) ? 1u : ((rows + gnw - 1u) / gnw);

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * gnw + gwarp;   /* uniform across lanes */
        if (row < rows) {
            const uint32_t den = gpu_load_u32(den_base + row * 4u);
            const uint32_t packed = gpu_recip_norm(den);   /* (eexp<<16)|mant */
            const uint32_t mant = packed & 0xFFFFu;
            const uint32_t eexp = packed >> 16;
            const uint32_t crow = c_base + row * ACE_HD * 4u;
            for (uint32_t j = 0u; j < ACE_CHUNKS; ++j) {
                const uint32_t col = lane + ACE_LANES * j;
                const int32_t ctx_num = (int32_t)gpu_load_u32(crow + col * 4u);
                const int32_t raw =
                    ace_rshift_round_rt((int64_t)ctx_num * (int64_t)mant, eexp);
                const int32_t cxm = (int32_t)gpu_load_u32(cx_m_base + col * 4u);
                const int32_t cq =
                    ace_sat8(ace_sra_round64((int64_t)raw * (int64_t)cxm, cx_s));
                *(volatile int8_t*)(uintptr_t)(ctx_out + row * ACE_HD + col) =
                    (int8_t)cq;
            }
        }
    }
    return 0;
}
