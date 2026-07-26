/* ============================================================================
 * mlp_forward_kernel.c — end-to-end quantized MLP forward pass (kernel_cc
 * frontend), per project-plans/calmly-chaining-crane.md: embedding gather ->
 * linear+SiLU -> linear -> RMSNorm -> logits, one kernel launch, chained
 * across warps through SMEM-resident A-tile-major activations.
 *
 * Args: arg0=emb_table, arg1=token_ids, arg2=weights_base, arg3=logits_out,
 * arg4/arg5 unused (kept as kernel_main parameters because crt0 always
 * marshals six ARGs).
 *
 * SMEM MAP (mlp_forward_params.h is the single authoritative source; this
 * table just restates it alongside the addressing math below):
 *   X  tiles  (16 tok x 64)  @ MLP_SMEM_X_OFF   1 KB  gather output / L1's A
 *   H  tiles  (16 tok x 256) @ MLP_SMEM_H_OFF   4 KB  L1 output / L2's A
 *   Y/N tiles (16 tok x 64)  @ MLP_SMEM_YN_OFF  1 KB  L2 output, normed in
 *                                                     place, logits' A
 *   B staging, per warp      @ MLP_SMEM_B_STAGE_OFF + warp*PER_WARP  512 B
 *   Repack scratch, per warp @ MLP_SMEM_REPACK_OFF + warp*PER_WARP   2 KB
 *
 * All three linear layers (L1, L2, logits) are A-tile-major matmuls against
 * TMEM rows 0..15 (base-relative, per-warp via the set-once
 * gpu_set_tmem_base idiom, gpu.h hardware-truth 4): tile `kt`'s A operand is
 * `a_region_base + kt*256` (already in TMMA's expected row-major-tile
 * layout, no per-layer staging copy needed for A -- only B is staged from
 * the weight blob per k-tile, exactly like fused_linear_activation's
 * copy_tile256). Output columns are partitioned into 32-wide "bands"; warp w
 * computes bands w, w+num_warps, ... (mlp_layer_body below), the same wave
 * discipline as rmsnorm_kernel.c generalized to output columns instead of
 * rows.
 *
 * REQUANT-PACK EPILOG (L1/L2 only; logits stores raw INT32 instead). After a
 * band's TMMA rounds, `gpu_tmemrd(r)` for r in 0..15 hands lane c the INT32
 * accumulator for (token r, column band*32+c). Packing 4 *columns* of one
 * token into an SMEM word (word-granular stores, no byte stores) needs one
 * cross-lane bounce through this warp's private scratch:
 *   1. Scatter: each lane's per-row requantized byte -> scratch[row][lane]
 *      (one word per byte value, scratch + row*128 + lane*4).
 *   2. Repack: 128 packed words per band (16 tokens x 8 words/token); each of
 *      the 32 lanes reads 4 scratch words, gpu_pack_i8x4, and stores one word
 *      into the destination A-tile position (band -> tile column range is a
 *      fixed affine map, j0 = band*32 + g*4).
 * Because this scatter+repack lives entirely in one warp's own private
 * scratch, it needs no barrier (same-warp SMEM ops are program-ordered) --
 * see the barrier-discipline note below.
 *
 * BARRIER DISCIPLINE (load-bearing). __syncthreads() appears ONLY at layer
 * boundaries: after gather, after L1's repack, after L2's repack, after norm.
 * There is NO barrier inside a layer's band loop, inside a k-tile loop, or
 * inside an epilog. This is safe because:
 *   (a) the requant-pack epilog's scatter-then-repack is same-warp SMEM
 *       traffic (program-ordered, no barrier needed);
 *   (b) each warp's epilog OPENS WITH AN EXPLICIT gpu_twait() (the software
 *       readback drain, gpu.h hardware-truth 3a) -- so by the time every warp
 *       reaches the next layer-boundary barrier, every TMMA that read the
 *       previous activation region has already retired; no ADDITIONAL
 *       gpu_twait() is needed at a boundary;
 *   (c) band loops may run an UNEQUAL number of iterations across warps when
 *       bands is not a multiple of num_warps -- legal only because they
 *       contain no barrier.
 * The two gpu_twait() sites in this file are (i) the top of each k-tile
 * iteration, immediately before restaging this warp's private B-staging tile
 * (blo/bhi) -- the classic SMEM WAR hazard against a still-outstanding TMMA
 * reading the tile this warp is about to overwrite -- and (ii) the readback
 * drain immediately before the band's 16 TMEMRDs (both per gpu.h
 * hardware-truth 3, the LO/HI + TWAIT idiom already used by
 * fused_linear_activation_kernel.c's fla_body).
 *
 * ALL THREE STAGING SITES STAY SIMT — DELIBERATE (project-plans/
 * swiftly-ferrying-osprey.md Phase 5). The Phase-A embedding gather is indexed
 * through token_ids (a data-dependent gather, an explicit copy-engine
 * non-goal); the requant-pack scatter/repack is a cross-lane transpose of TMEM
 * readback with no global source at all; and the per-k-tile B copy, though
 * flat, reads an ALREADY pre-tiled blob (tests/common/weight_tile_packer.h),
 * which forces the descriptor to {R=32, L=16, S=16, TILE} -- rows sharing a
 * source line (8x the DRAM reads) and 16-B rows each costing a full port-owned
 * SMEM write cycle. The converted build measured 24,440 -> 24,109 cycles
 * (neutral, this kernel is ALU/epilog-bound) but 881 -> 2,750 external reads,
 * and was reverted with its two siblings. See the "when to use which path" rule
 * in resources/kernel_cc_programming_model.md.
 * ============================================================================ */
#include "gpu.h"
#include "mlp_forward_params.h"

/* Saturating clamp to INT8 range, applied identically to the host reference
 * (mlp_forward_cc_bench.cpp's sat8) so both sides stay bit-exact even when a
 * layer's accumulator rails. */
GPU_INLINE int32_t sat8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return v;
}

/* Copy a contiguous pre-packed row-major 256 B (64-word) tile from `src` to
 * `dst` via two 32-lane passes (lane l -> word l, then word l+32), applying
 * the intra-tile XOR row swizzle (gpu_tile_swz, spec 2.2) on the destination.
 * Identical to fused_linear_activation_kernel.c's copy_tile256 -- the weight
 * blob is already pre-tiled (tests/common/weight_tile_packer.h) and stays
 * plainly row-major in DRAM; the swizzle is folded in here, at the one place
 * the tile enters SMEM. */
GPU_INLINE void copy_tile256(uint32_t dst, uint32_t src, uint32_t lane4) {
    const uint32_t s = (dst >> 4) & 0x70u;      /* tile swizzle key */
    gpu_shst(gpu_load_u32(src + lane4), (dst + lane4) ^ s, 0);
    gpu_shst(gpu_load_u32(src + lane4 + 128u), (dst + lane4) ^ s, 128);
}

/* Zero this warp's 16 TMEM output rows (base-relative literals 0..15) ahead
 * of a band's TMMA accumulation -- gpu_tmemz takes one row per call (unlike
 * TMMA, which sweeps all 16 rows from a single literal), so all 16 must be
 * unrolled explicitly (the matmul_shared_kernel.c MM_TMEMZ_ALL32 idiom,
 * narrowed to 16 rows). */
#define MLP_TMEMZ16() do {                                                    \
    gpu_tmemz(0);  gpu_tmemz(1);  gpu_tmemz(2);  gpu_tmemz(3);                 \
    gpu_tmemz(4);  gpu_tmemz(5);  gpu_tmemz(6);  gpu_tmemz(7);                 \
    gpu_tmemz(8);  gpu_tmemz(9);  gpu_tmemz(10); gpu_tmemz(11);                \
    gpu_tmemz(12); gpu_tmemz(13); gpu_tmemz(14); gpu_tmemz(15);                \
} while (0)

/* Epilog mode selectors -- compile-time constants at every call site (each of
 * the three layer call sites below passes a literal), so mlp_layer_body's
 * `mode` branches fold away at -O2 the same way its `k_tiles`/`bands` loop
 * bounds do. */
#define MLP_MODE_L1     0u  /* requant<<SHIFT -> SFU SiLU -> requant, scatter */
#define MLP_MODE_L2     1u  /* requant (no activation), scatter */
#define MLP_MODE_LOGITS 2u  /* raw INT32 store, no scatter/repack */

/* Epilog for one TMEM output row `row` (base-relative literal, 0..15 -- lane c
 * holds column band*32+c of token `row`). Logits mode stores the raw INT32
 * accumulator straight to global; L1/L2 requantize to an int8-grade value and
 * scatter it into this warp's private repack scratch (one word per lane). */
GPU_INLINE void mlp_epilog_row(int row, uint32_t mode, uint32_t band,
                               uint32_t lane, uint32_t scratch,
                               uint32_t logits_out) {
    const uint32_t acc = gpu_tmemrd(row);

    if (mode == MLP_MODE_LOGITS) {
        gpu_store_u32(logits_out + (uint32_t)row * (MLP_VOCAB * 4u) +
                      (band * 32u + lane) * 4u, acc);
        return;
    }

    int32_t v;
    if (mode == MLP_MODE_L1) {
        const int32_t x_q411 = (int32_t)acc << MLP_L1_PRE_SFU_SHIFT;
        const uint32_t silu = gpu_silu((uint32_t)x_q411);
        v = sat8((int32_t)silu >> MLP_L1_POST_SFU_SHIFT);
    } else {
        v = sat8((int32_t)acc >> MLP_L2_SHIFT);
    }
    gpu_shst((uint32_t)v, scratch + (uint32_t)row * 128u + lane * 4u, 0);
}

#define MLP_EPILOG16(MODE, BAND, LANE, SCRATCH, LOGITS_OUT) do {              \
    mlp_epilog_row(0,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(1,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(2,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(3,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(4,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(5,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(6,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(7,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(8,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(9,  (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(10, (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(11, (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(12, (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(13, (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(14, (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
    mlp_epilog_row(15, (MODE), (BAND), (LANE), (SCRATCH), (LOGITS_OUT));       \
} while (0)

/* Repack one of the 128 packed words a band produces (word index
 * wd = i*32+lane, i in 0..3): token t = wd/8, word-in-token g = wd%8 (8 words
 * per 32-column band since 32 cols / 4 bytes-per-word = 8), destination
 * column range j0 = band*32 + g*4. Reads the 4 scratch bytes-as-words this
 * warp's own epilog scattered for token t's columns [j0, j0+4), repacks them
 * into one INT8x4 word, and stores it at the destination A-tile position
 * (tile kt = j0>>4, row t, byte offset within the tile row j0&12). */
GPU_INLINE void mlp_repack_word(uint32_t i, uint32_t lane, uint32_t band,
                                uint32_t scratch, uint32_t dest_base) {
    const uint32_t wd = i * 32u + lane;
    const uint32_t t = wd >> 3;
    const uint32_t g = wd & 7u;
    const uint32_t j0 = band * 32u + g * 4u;

    const uint32_t w0 = gpu_shld(scratch + t * 128u + (g * 4u + 0u) * 4u, 0);
    const uint32_t w1 = gpu_shld(scratch + t * 128u + (g * 4u + 1u) * 4u, 0);
    const uint32_t w2 = gpu_shld(scratch + t * 128u + (g * 4u + 2u) * 4u, 0);
    const uint32_t w3 = gpu_shld(scratch + t * 128u + (g * 4u + 3u) * 4u, 0);

    const uint32_t packed = gpu_pack_i8x4((int8_t)gpu_unpack_i8(w0, 0),
                                          (int8_t)gpu_unpack_i8(w1, 0),
                                          (int8_t)gpu_unpack_i8(w2, 0),
                                          (int8_t)gpu_unpack_i8(w3, 0));
    /* Destination is a TMMA operand tile element -> swizzled (spec 2.2). */
    gpu_shst(packed,
             gpu_tile_swz(dest_base + (j0 >> 4) * 256u + t * 16u + (j0 & 12u)),
             0);
}

/* Shared body for all three linear layers (L1, L2, logits), parameterized by
 * (a_region_base, w_blob_off, k_tiles, bands, mode, dest_base/logits_out).
 * Constant args at every call site + GPU_INLINE fold the k_tiles/bands loop
 * trip counts and the mode branches at -O2, so this compiles down to three
 * independent specialized bodies with no runtime mode dispatch.
 *
 * Per band (warp w owns bands w, w+nw, w+2*nw, ...; NO barrier inside this
 * loop -- see the barrier-discipline note in the file header): zero this
 * warp's 16 TMEM rows, accumulate over k_tiles k-tiles (TMMA LO+HI per tile,
 * restaging this warp's private B-staging tile each iteration behind a
 * gpu_twait()), then the epilog (16 literal-unrolled TMEMRDs) and, for L1/L2,
 * the 4-word repack into `dest_base`. */
GPU_INLINE void mlp_layer_body(uint32_t weights_base, uint32_t w_blob_off,
                               uint32_t a_region_base, uint32_t k_tiles,
                               uint32_t bands, uint32_t mode,
                               uint32_t dest_base, uint32_t logits_out,
                               uint32_t warp, uint32_t lane, uint32_t nw,
                               uint32_t blo_smem, uint32_t bhi_smem,
                               uint32_t scratch, uint32_t lane4) {
    for (uint32_t band = warp; band < bands; band += nw) {
        MLP_TMEMZ16();

        uint32_t b_ptr = weights_base + w_blob_off + band * (k_tiles * 512u);
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            gpu_twait(); /* drain before restaging this warp's B-staging tile */

            copy_tile256(blo_smem, b_ptr, lane4);
            copy_tile256(bhi_smem, b_ptr + 256u, lane4);

            const uint32_t a_ptr = a_region_base + kt * 256u;
            gpu_tmma_lo(a_ptr, blo_smem, 0);
            gpu_tmma_hi(a_ptr, bhi_smem, 0);

            b_ptr += 512u;
        }

        /* SOFTWARE DRAIN before the readback sequence (gpu.h hardware-truth
         * 3a): the last k-tile's TMMA pair is still in flight here. One drain
         * covers all 16 TMEMRDs of this band's epilog. */
        gpu_twait();
        MLP_EPILOG16(mode, band, lane, scratch, logits_out);

        if (mode != MLP_MODE_LOGITS) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                mlp_repack_word(i, lane, band, scratch, dest_base);
            }
        }
    }
}

int kernel_main(uint32_t emb_table_base, uint32_t token_ids_base, uint32_t weights_base,
                uint32_t logits_out_base, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t lane4 = lane << 2;

    /* Set-once TMEM base (gpu.h hardware-truth 4): the only inter-warp branch.
     * Every later TMEM row literal (0..15) resolves relative to warp*32. */
    switch (warp) {
        case 0: gpu_set_tmem_base(0);   break;
        case 1: gpu_set_tmem_base(32);  break;
        case 2: gpu_set_tmem_base(64);  break;
        case 3: gpu_set_tmem_base(96);  break;
        case 4: gpu_set_tmem_base(128); break;
        case 5: gpu_set_tmem_base(160); break;
        case 6: gpu_set_tmem_base(192); break;
        case 7: gpu_set_tmem_base(224); break;
        default: break;
    }

    const uint32_t bstage = MLP_SMEM_B_STAGE_OFF + warp * MLP_SMEM_B_STAGE_PER_WARP;
    const uint32_t blo_smem = bstage;
    const uint32_t bhi_smem = bstage + 256u;
    const uint32_t scratch = MLP_SMEM_REPACK_OFF + warp * MLP_SMEM_REPACK_PER_WARP;

    /* ---- Phase A: gather -- X[16 tokens x 64] into A-tile-major SMEM ------
     * Each warp handles 2 tokens per wave: lanes 0-15 serve token t, lanes
     * 16-31 serve token t+1. Word index w = lane&15 (16 words/embedding row,
     * MLP_D_MODEL=64 B). The `t < MLP_TOKENS` guard is LANE-VARYING at odd
     * nw (the two half-warps straddle the token bound) -- the divergence
     * pass instruments it, per the gemv_ragged precedent. */
    for (uint32_t wave = 0u; wave * 2u * nw < MLP_TOKENS; ++wave) {
        const uint32_t t = wave * 2u * nw + warp * 2u + (lane >> 4);
        const uint32_t w = lane & 15u;

        if (t < MLP_TOKENS) {
            const uint32_t token_id = gpu_load_u32(token_ids_base + t * 4u);
            const uint32_t src = emb_table_base + token_id * MLP_D_MODEL + w * 4u;
            const uint32_t val = gpu_load_u32(src);
            /* X is a TMMA operand tile region -> swizzled dest (spec 2.2). */
            const uint32_t dst = gpu_tile_swz(
                MLP_SMEM_X_OFF + (w >> 2) * 256u + t * 16u + (w & 3u) * 4u);
            gpu_shst(val, dst, 0);
        }
    }
    __syncthreads();

    /* ---- L1: H[16x256] = requant8(SiLU(X . W1[64x256])) ------------------ */
    mlp_layer_body(weights_base, MLP_W1_OFF, MLP_SMEM_X_OFF,
                  MLP_D_MODEL / 16u, MLP_D_FF / 32u, MLP_MODE_L1,
                  MLP_SMEM_H_OFF, 0u, warp, lane, nw,
                  blo_smem, bhi_smem, scratch, lane4);
    __syncthreads();

    /* ---- L2: Y[16x64] = requant8(H . W2[256x64]) -------------------------- */
    mlp_layer_body(weights_base, MLP_W2_OFF, MLP_SMEM_H_OFF,
                  MLP_D_FF / 16u, MLP_D_MODEL / 32u, MLP_MODE_L2,
                  MLP_SMEM_YN_OFF, 0u, warp, lane, nw,
                  blo_smem, bhi_smem, scratch, lane4);
    __syncthreads();

    /* ---- Norm: N[16x64] = rmsnorm_row(Y), in place, per token, d=64 -------
     * Waves over tokens (t = wave*nw + warp); the `t < MLP_TOKENS` guard here
     * is warp-uniform (derived only from warp_id + a uniform bound), so the
     * divergence pass prunes it -- no lane ever actually diverges on it.
     * Every lane redundantly computes the row's sum of squares directly from
     * the shared Y/N region (no scatter needed, the data is already
     * shared-visible); only lanes 0-15 (one word each) write the normalized
     * result back in place -- that guard IS lane-varying (lane < 16), and the
     * divergence pass handles it (same-warp read-then-write needs no
     * barrier: other warps own other tokens this wave). */
    {
        const uint32_t num_waves = (MLP_TOKENS + nw - 1u) / nw;
        for (uint32_t wave = 0u; wave < num_waves; ++wave) {
            const uint32_t t = wave * nw + warp;

            if (t < MLP_TOKENS) {
                uint32_t ssq = 0u;
                for (uint32_t w16 = 0u; w16 < 16u; ++w16) {
                    /* Y/N is a tile region: SHLD must read through the same
                     * swizzle the repack stored through (spec 2.2). */
                    const uint32_t word = gpu_shld(
                        gpu_tile_swz(MLP_SMEM_YN_OFF + (w16 >> 2) * 256u +
                                     t * 16u + (w16 & 3u) * 4u), 0);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const int32_t b = gpu_unpack_i8(word, k);
                        ssq += (uint32_t)(b * b);
                    }
                }
                if (ssq == 0u) {
                    ssq = 1u;
                }
                const int32_t r = (int32_t)gpu_rsqrt(ssq); /* Q0.31 */

                if (lane < 16u) {
                    /* Manually unrolled (not a loop over an int8_t[4] local):
                     * a runtime-indexed local array forces the compiler to
                     * take its stack address, a pattern the spill-interleave
                     * pass's all-or-nothing rewrite does not recognize and
                     * bails on for the whole file. Four named scalars keep
                     * every spill (if any) a plain load/store the pass can
                     * still coalesce. */
                    const uint32_t addr = gpu_tile_swz(
                        MLP_SMEM_YN_OFF + (lane >> 2) * 256u + t * 16u + (lane & 3u) * 4u);
                    const uint32_t word = gpu_shld(addr, 0);
                    const int32_t y0 = gpu_unpack_i8(word, 0);
                    const int32_t y1 = gpu_unpack_i8(word, 1);
                    const int32_t y2 = gpu_unpack_i8(word, 2);
                    const int32_t y3 = gpu_unpack_i8(word, 3);
                    const int8_t b0 = (int8_t)sat8((int32_t)((uint32_t)y0 * (uint32_t)r) >> MLP_NORM_SHIFT);
                    const int8_t b1 = (int8_t)sat8((int32_t)((uint32_t)y1 * (uint32_t)r) >> MLP_NORM_SHIFT);
                    const int8_t b2 = (int8_t)sat8((int32_t)((uint32_t)y2 * (uint32_t)r) >> MLP_NORM_SHIFT);
                    const int8_t b3 = (int8_t)sat8((int32_t)((uint32_t)y3 * (uint32_t)r) >> MLP_NORM_SHIFT);
                    const uint32_t packed = gpu_pack_i8x4(b0, b1, b2, b3);
                    gpu_shst(packed, addr, 0);
                }
            }
        }
    }
    __syncthreads();

    /* ---- Logits: L[16x64] = N . W3[64x64], raw INT32 to global ------------ */
    mlp_layer_body(weights_base, MLP_W3_OFF, MLP_SMEM_YN_OFF,
                  MLP_D_MODEL / 16u, MLP_VOCAB / 32u, MLP_MODE_LOGITS,
                  0u, logits_out_base, warp, lane, nw,
                  blo_smem, bhi_smem, scratch, lane4);

    return 0;
}
