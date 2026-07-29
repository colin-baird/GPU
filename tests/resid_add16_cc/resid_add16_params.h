/* ============================================================================
 * resid_add16_params.h — shared dims/constants for the resid_add16 kernel
 * (kernel_cc, C) and its bench (host, C++). Plain macros only so it compiles
 * unmodified under -std=gnu11 and -std=c++17 (one place, no drift). Phase 3 of
 * project-plans/precious-tumbling-melody.md.
 *
 * Kernel: `resid_add16` — the int16 static residual carry add (V3 `static16`
 * recipe). Bit-identical to the resid16 branch of tools/gpt2_model.py
 * `fixed_forward`'s `resid_add` (`_resid_manifest` static16 semantics):
 *
 *     acc  = sra_round( (int64)h[r][c] * M16h, s16 )        (int32)
 *          + sra_round( (int64)delta[r][c] * M16a, s16 )    (each shifted
 *                                                            SEPARATELY, then
 *                                                            summed in int32)
 *     out16 = sat16( acc )   ,  sat16 == np.clip(-32767, 32767)
 *
 * where h is the int16 residual carry, delta the int8 stage delta (attn_out or
 * mlp_out), and out the int16 next carry. Both residual adds in a GPT-2 block
 * are [T][d_model=768]; the width is compile-time and the row count rides arg5
 * -> the six kernel args are exactly the ABI's six (no param block needed).
 *
 * ARGS (crt0 marshals six):
 *   arg0 h_base      int16 [T][768] row-major    (residual carry in)
 *   arg1 delta_base  int8  [T][768] row-major    (stage delta)
 *   arg2 out_base    int16 [T][768] row-major    (next carry, output)
 *   arg3 m16h        int32                        (carry rescale multiplier)
 *   arg4 m16a        int32                        (delta rescale multiplier)
 *   arg5 s16_rows    uint32   s16 | (T << RA_ROWS_LSB)  (shift >= 1; T rows)
 * ============================================================================ */
#ifndef RESID_ADD16_PARAMS_H
#define RESID_ADD16_PARAMS_H

/* ---- arg5 packing: token rows are a RUNTIME value --------------------------
 * The row COUNT is passed at launch, so ONE ELF per WIDTH serves every row count
 * (prefill T=64, single-token decode T=1, batched decode T=B) — the packed-arg
 * row-count idiom (see resources/kernel_cc_programming_model.md). All six kernel
 * args are already spoken for, so the count rides the spare high half of the
 * rescale-shift word (arg5): s16 is <= 63, rows <= RA_MAX_ROWS.
 *
 *   arg5 = (s16 & RA_SHIFT_MASK) | (rows << RA_ROWS_LSB)
 *
 * a0-a5 are seeded WARP-UNIFORM, so both unpacked fields stay uniform: the
 * `row < rows` guard is still pruned by the divergence pass and the 64-bit
 * variable-shift lowering's internal branches still prune. */
#define RA_SHIFT_MASK 0xFFFFu
#define RA_ROWS_LSB   16u
#define RA_MAX_ROWS   0xFFFFu

/* ---- Dims (the column tiling is compile-time; the row count is arg5) ------- */
#define RA_LANES  32u    /* warp width                                          */
/* RA_COLS / RA_CHUNKS default to GPT-2 d_model=768 but are #ifndef-overridable
 * via add_gpu_kernel DEFINES so the Phase-4 synthetic prefill (d_model=128,
 * RA_CHUNKS=4) can build a re-dimensioned variant ELF from this same source.
 * The default build is byte-for-byte unchanged; the RA_LANES*RA_CHUNKS==RA_COLS
 * assert below still pins the tiling. The embedding gather+requant (Phase 4
 * launch 0) also reuses this kernel: wte-row int16 carry + wpe-row int8 delta
 * with the emb.M16_1 / emb.M16_2 / emb.s16 constants -> the h0.resid int16. */
#ifndef RA_COLS
#define RA_COLS   768u   /* d_model                                             */
#endif
#ifndef RA_CHUNKS
#define RA_CHUNKS 24u    /* columns per lane: col = lane + 32*j (32*24 == 768)  */
#endif

/* ---- Saturation (chk_i16 np.clip(-32767, 32767)) ------------------------- */
#define RA_SAT16  32767

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define RA_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define RA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

RA_STATIC_ASSERT(RA_LANES * RA_CHUNKS == RA_COLS,
                 "lanes * chunks must tile d_model");

#endif /* RESID_ADD16_PARAMS_H */
