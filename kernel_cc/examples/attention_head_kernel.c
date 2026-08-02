/* ============================================================================
 * attention_head_kernel.c — single-head causal attention (kernel_cc frontend).
 * T=64, head_dim=64, int8 Q/K/V read from DRAM, int8 context written to DRAM.
 * Bit-identical to the one-head slice of tools/gpt2_model.py `_attention_fixed`.
 *
 * See attention_head_params.h for the full pipeline, args, SMEM/TMEM budget,
 * and the K-transpose bank-conflict note. Summary:
 *
 *   1. stage Q  -> SMEM A-tile layout                (plain strided word copy)
 *   2. stage K  -> SMEM B-tile layout WITH TRANSPOSE (B = K^T; per-lane
 *      computed-address SHST scatter); ATTN_NO_TRANSPOSE
 *      stages it V-style (no transpose) for the ablation measurement.
 *   3. stage V  -> SMEM B-tile layout                (plain strided word copy)
 *   -- BARRIER --   [ATTN_STAGE_ONLY exits here]
 *   4. scores = Q.K^T via TMMA -> TMEM rows 0..127   (8 super-tiles, warp w owns
 *      super-tiles s with s%nw==w; base-0 literal rows)
 *   -- twait; BARRIER --
 *   5a. copy scores TMEM -> SMEM (owning warp, literal rows) ; BARRIER
 *   5b. per-row causal softmax (rowmax / EXP2NEG / max-scaled int8 P into SMEM
 *       A-tile ; den = sum of stored P into SMEM). One row per warp per wave,
 *       cross-lane max/sum as 5-step XOR butterflies over a per-warp SMEM
 *       region (attn_warp_max / attn_warp_sum). ; BARRIER
 *   6. ctx = P.V via TMMA -> TMEM rows 128..255      (same ownership)
 *   -- twait; BARRIER --
 *   7a. copy ctx TMEM -> SMEM (owning warp, literal rows) ; BARRIER
 *   7b. per-row epilog: RECIP_NORM(den) -> (mant,eexp); raw = rshift_round(
 *       ctx*mant, eexp); cq = sat8(sra_round(raw*cx_m[col], cx_s)); store int8.
 *
 * BARRIER DISCIPLINE. Every __syncthreads() sits on a warp-uniform path and
 * every warp executes the SAME count (staging/phase barriers are unconditional;
 * softmax's wave loop needs none — its cross-lane reductions are per-warp; the
 * per-super-tile ownership guards (s%nw==w, warp-uniform) and the per-wave row guards
 * (row<T, warp-uniform) wrap only WORK, never a barrier). TMMA/TMEMZ/TWAIT are
 * issued only inside warp-uniform regions (full active mask, gpu.h truth 6);
 * TMEMRD is the one maskable op but is used here on full-warp paths too.
 * ============================================================================ */
#include "gpu.h"
#include "attention_head_params.h"

/* Each pipeline phase is a separate GPU_NOINLINE function called from the
 * uniform top level of kernel_main. This is load-bearing for the divergence
 * pass: one monolithic kernel_main spills the uniform `warp`/`num_warps` across
 * its ~1.3k instructions, and the spill-interleave pass rewrites those reloads
 * tp-relative, which the divergence pass conservatively taints (a non-sp base
 * may alias the frame) — turning the warp-uniform ownership guards (s%nw==w)
 * into "divergent" branches with a function-spanning SETRPC/JOIN. Splitting into
 * small helpers that re-read the identity CSRs (0xC00/0xC02 are uniform sources)
 * keeps those values un-spilled and the guards prunable. Passing the loaded
 * requant shifts (score_s/cx_s) as function ARGS likewise launders them: a0-a5
 * are seeded warp-uniform at entry, so the 64-bit variable-shift lowering's
 * internal branches prune too (the values are uniform in fact). */
#define GPU_NOINLINE static __attribute__((noinline))

/* Round-to-nearest arithmetic right shifts, k >= 1 (mirror gpt2_model.py
 * sra_round for k>0: (v + (1<<(k-1))) >> k). */
GPU_INLINE int32_t attn_sra_round32(int32_t v, uint32_t k) {
    return (v + (int32_t)(1u << (k - 1u))) >> k;
}
GPU_INLINE int32_t attn_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Round-to-nearest right shift by a RUNTIME amount k >= 0 — mirrors numpy
 * rshift_round exactly, including rshift_round(v,0) == v (den==1 gives
 * RECIP_NORM eexp==0; see attention_head_params.h). */
GPU_INLINE int32_t attn_rshift_round_rt(int64_t v, uint32_t k) {
    if (k == 0u) {
        return (int32_t)v;
    }
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Branchless signed min/max via gpu_select (values, not control flow) — keeps
 * the per-column softmax chain warp-uniform (softmax_causal note). */
GPU_INLINE int32_t attn_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
GPU_INLINE int32_t attn_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}

/* Butterfly cross-lane reductions over a per-warp 32-word scratchpad region:
 * 5 XOR exchange steps instead of a 32-word serial sweep, every lane ending
 * with the full result. The 32 lanes issue in lockstep through the in-order
 * scratchpad FIFO, so a step's stores are visible to the next step's loads
 * without a barrier; partner slot lane^s is a distinct bank per lane, so every
 * exchange is conflict-free (degree 1). */
GPU_INLINE int32_t attn_warp_max(int32_t v, uint32_t red_base, uint32_t lane) {
    const uint32_t slot = red_base + lane * 4u;
    gpu_shst((uint32_t)v, slot, 0);
    for (uint32_t s = 1u; s < ATTN_LANES; s <<= 1) {
        v = attn_smax(v, (int32_t)gpu_shld(red_base + (lane ^ s) * 4u, 0));
        if (s != (ATTN_LANES >> 1)) {
            gpu_shst((uint32_t)v, slot, 0);
        }
    }
    return v;
}
GPU_INLINE int32_t attn_warp_sum(int32_t v, uint32_t red_base, uint32_t lane) {
    const uint32_t slot = red_base + lane * 4u;
    gpu_shst((uint32_t)v, slot, 0);
    for (uint32_t s = 1u; s < ATTN_LANES; s <<= 1) {
        v += (int32_t)gpu_shld(red_base + (lane ^ s) * 4u, 0);
        if (s != (ATTN_LANES >> 1)) {
            gpu_shst((uint32_t)v, slot, 0);
        }
    }
    return v;
}

/* Saturating clamp to [-127,127], BRANCHLESS (matches _attention_fixed's
 * chk_i8(np.clip(..., -127, 127))). The epilog's cq is per-lane DATA, so an
 * if-clamp would split the active mask at runtime (measured divergence);
 * clamping via smin/smax keeps the per-column epilog warp-uniform. */
GPU_INLINE int32_t attn_sat8(int32_t v) {
    return attn_smax(attn_smin(v, ATTN_SAT8), -ATTN_SAT8);
}

/* Sign-extended int8 load from a byte address (SHLD/LW are word-granular, so
 * load the containing word and extract the byte). Used only by the K-transpose
 * scatter. */
GPU_INLINE int32_t attn_ld_i8(uint32_t addr) {
    return gpu_unpack_i8(gpu_load_u32(addr & ~3u), addr & 3u);
}

/* Per-column max-scaled int8 P (masked columns zero) — bit-identical to
 * softmax_causal's sc_column_p / _attention_fixed's p_q. valid_mask is an
 * arithmetic all-ones/all-zeros word (see the sign-shift AND at the call site,
 * softmax_causal note). */
GPU_INLINE int32_t attn_column_p(int32_t rowmax, int32_t score,
                                 int32_t valid_mask, int32_t score_m,
                                 uint32_t score_s) {
    const int32_t delta = (int32_t)((uint32_t)rowmax - (uint32_t)score);
    const int64_t prod = (int64_t)delta * (int64_t)score_m;
    int32_t u = attn_sra_round64(prod, score_s);
    u = attn_smin(attn_smax(u, 0), ATTN_U16_MAX);
    const uint32_t e = gpu_exp2neg((uint32_t)u);
    const int32_t p =
        attn_smin(attn_sra_round32((int32_t)e, ATTN_P_RSHIFT), ATTN_P_MAX);
    return p & valid_mask;
}

/* ---- SMEM tile address helpers (compile-time; BAND/KT/HALF/RG are literals) */
#define ATTN_QA(RG, KT)         (ATTN_SMEM_Q_OFF + ((RG) * 4u + (KT)) * 256u)
#define ATTN_PA(RG, KT)         (ATTN_SMEM_P_OFF + ((RG) * 4u + (KT)) * 256u)
#define ATTN_KB(BAND, KT, HALF) (ATTN_SMEM_K_OFF + (((BAND) * 4u + (KT)) * 2u + (HALF)) * 256u)
#define ATTN_VB(BAND, KT, HALF) (ATTN_SMEM_V_OFF + (((BAND) * 4u + (KT)) * 2u + (HALF)) * 256u)

/* super-tile s literals: band = s>>2, rg = s&3. Rows are addressed base-RELATIVE
 * (literal 0..15) after gpu_set_tmem_base(rowbase); scores at rowbase, ctx at
 * 128+rowbase. The set-base switch resolves a RUNTIME super-tile index to the
 * literal base gpu_set_tmem_base requires (so the 8 super-tiles are a runtime
 * LOOP, not an 8x code unroll — the IMEM-budget lever). */
#define ATTN_SCORE_ROWBASE(S)  (((S) >> 2) * 64 + ((S) & 3) * 16)

/* Set the per-warp TMEM base to super-tile S's rowbase + OFF (OFF is a literal:
 * 0 for scores, 128 for ctx). -fno-jump-tables lowers this to a uniform if-else
 * chain on the warp-uniform S, so it stays prunable / non-divergent. */
#define ATTN_SET_BASE(S, OFF) do { switch (S) {                               \
    case 0: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(0)); break;          \
    case 1: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(1)); break;          \
    case 2: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(2)); break;          \
    case 3: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(3)); break;          \
    case 4: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(4)); break;          \
    case 5: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(5)); break;          \
    case 6: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(6)); break;          \
    case 7: gpu_set_tmem_base((OFF) + ATTN_SCORE_ROWBASE(7)); break;          \
    default: break; } } while (0)

/* Zero the 16 base-relative TMEM rows [base, base+16) (one TMEMZ per row). */
#define ATTN_TMEMZ16_REL() do {                                               \
    gpu_tmemz(0);  gpu_tmemz(1);  gpu_tmemz(2);  gpu_tmemz(3);                \
    gpu_tmemz(4);  gpu_tmemz(5);  gpu_tmemz(6);  gpu_tmemz(7);                \
    gpu_tmemz(8);  gpu_tmemz(9);  gpu_tmemz(10); gpu_tmemz(11);               \
    gpu_tmemz(12); gpu_tmemz(13); gpu_tmemz(14); gpu_tmemz(15);               \
} while (0)

/* Copy the 16 base-relative TMEM rows out to SMEM: lane c of TMEMRD(i) holds
 * column c of query row (rg*16+i), scattered to SMEM word ((D0) + i*256) (D0
 * folds the row-group/band base + lane; +i*256 steps one 64-int32 SMEM row,
 * folded into the address since SHST's IMM is a signed 12-bit field).
 * READBACK DRAIN (gpu.h hardware-truth 3a): this macro needs NO gpu_twait() of
 * its own — both callers (attn_phase_copyback_scores / _ctx) run after the
 * gpu_twait() that closes the matching matmul phase, and neither enqueues a
 * tensor op in between (gpu_set_tmem_base is issue-consumed, BARRIER is not a
 * tensor op), so the issuing warp's counter is provably 0 at every TMEMRD. */
#define ATTN_COPYBACK16_REL(D0) do {                                          \
    gpu_shst(gpu_tmemrd(0),  (D0) + 0u,    0);                                \
    gpu_shst(gpu_tmemrd(1),  (D0) + 256u,  0);                                \
    gpu_shst(gpu_tmemrd(2),  (D0) + 512u,  0);                                \
    gpu_shst(gpu_tmemrd(3),  (D0) + 768u,  0);                                \
    gpu_shst(gpu_tmemrd(4),  (D0) + 1024u, 0);                                \
    gpu_shst(gpu_tmemrd(5),  (D0) + 1280u, 0);                                \
    gpu_shst(gpu_tmemrd(6),  (D0) + 1536u, 0);                                \
    gpu_shst(gpu_tmemrd(7),  (D0) + 1792u, 0);                                \
    gpu_shst(gpu_tmemrd(8),  (D0) + 2048u, 0);                                \
    gpu_shst(gpu_tmemrd(9),  (D0) + 2304u, 0);                                \
    gpu_shst(gpu_tmemrd(10), (D0) + 2560u, 0);                                \
    gpu_shst(gpu_tmemrd(11), (D0) + 2816u, 0);                                \
    gpu_shst(gpu_tmemrd(12), (D0) + 3072u, 0);                                \
    gpu_shst(gpu_tmemrd(13), (D0) + 3328u, 0);                                \
    gpu_shst(gpu_tmemrd(14), (D0) + 3584u, 0);                                \
    gpu_shst(gpu_tmemrd(15), (D0) + 3840u, 0);                                \
} while (0)

/* D0 for a super-tile's copyback: SMEM word of (query row = rg*16, col-band
 * base = band*32, lane c). rg/band are RUNTIME here (loop var). */
#define ATTN_COPYBACK_D0(RG, BAND, LANE) \
    (ATTN_SMEM_SCORES_OFF + ((RG) * 1024u + (BAND) * 32u + (LANE)) * 4u)

/* ---- staging ------------------------------------------------------------- */

/* Stage Q into A-tile layout: tile(mg,kt)[i][kk] = Q[mg*16+i][kt*16+kk]. Plain
 * strided word copy; 32 lanes each copy 2 words (lane -> tile-row i=lane&15,
 * word-pair p=lane>>4). Warp-uniform tile loop (no lane guards -> divergence 0). */
GPU_INLINE void attn_stage_q(uint32_t q_base, uint32_t warp, uint32_t lane,
                             uint32_t nw) {
    const uint32_t i = lane & 15u;
    const uint32_t p = lane >> 4;               /* 0 -> words {0,1}, 1 -> {2,3} */
    for (uint32_t ti = warp; ti < 16u; ti += nw) {
        const uint32_t mg = ti >> 2;
        const uint32_t kt = ti & 3u;
        const uint32_t src = q_base + (mg * 16u + i) * ATTN_HD + kt * 16u + p * 8u;
        /* TMMA operand tile -> intra-tile XOR row swizzle (spec 2.2). */
        const uint32_t dst =
            gpu_tile_swz(ATTN_SMEM_Q_OFF + ti * 256u + i * 16u + p * 8u);
        gpu_shst(gpu_load_u32(src), dst, 0);
        gpu_shst(gpu_load_u32(src + 4u), dst + 4u, 0);
    }
}

/* Stage a B-tile operand WITHOUT transpose: tile(band,kt,half)[k_local][j_local]
 * = src[kt*16+k_local][band*32+half*16+j_local]. Plain strided word copy (used
 * for V always, and for K under ATTN_NO_TRANSPOSE). Writes are contiguous words
 * (stride-4 B, conflict-free) — the baseline the K-transpose premium is measured
 * against. */
GPU_INLINE void attn_stage_b_flat(uint32_t src_base, uint32_t smem_off,
                                  uint32_t warp, uint32_t lane, uint32_t nw) {
    const uint32_t k_local = lane & 15u;
    const uint32_t p = lane >> 4;               /* word-pair within the 16 j's  */
    for (uint32_t ti = warp; ti < 16u; ti += nw) {
        const uint32_t band = ti >> 3;
        const uint32_t kt = (ti >> 1) & 3u;
        const uint32_t half = ti & 1u;
        const uint32_t src = src_base + (kt * 16u + k_local) * ATTN_HD +
                             band * 32u + half * 16u + p * 8u;
        /* TMMA operand tile -> intra-tile XOR row swizzle (spec 2.2). */
        const uint32_t d =
            gpu_tile_swz(smem_off + ti * 256u + k_local * 16u + p * 8u);
        gpu_shst(gpu_load_u32(src), d, 0);
        gpu_shst(gpu_load_u32(src + 4u), d + 4u, 0);
    }
}

#if !ATTN_NO_TRANSPOSE
/* Stage K into B-tile layout WITH TRANSPOSE (B = K^T).
 * tile(band,kt,half)[k_local][j_local] = K[band*32+half*16+j_local][kt*16+k_local].
 * Per-lane computed-address SHST scatter: lane -> (k_local=lane&15, j-half=
 * lane>>4) writes 2 transposed words; each word gathers 4 keys (stride-64 B in
 * K) at one dim column, so it is 4 byte-loads + pack. Consecutive tile rows
 * (k_local) are 16 B apart in the destination -> stride-16-B scatter (bank
 * conflicts; see attention_head_params.h). Measured premium over a
 * non-transposed stage is ~1.8% of the full kernel and is entirely read-side
 * (the extra byte-loads), not a hardware bottleneck at this T/head_dim. */
GPU_INLINE void attn_stage_k_transpose(uint32_t k_base, uint32_t warp,
                                       uint32_t lane, uint32_t nw) {
    const uint32_t k_local = lane & 15u;
    const uint32_t jhalf = lane >> 4;           /* -> jwords {2*jhalf, +1}       */
    for (uint32_t ti = warp; ti < 16u; ti += nw) {
        const uint32_t band = ti >> 3;
        const uint32_t kt = (ti >> 1) & 3u;
        const uint32_t half = ti & 1u;
        const uint32_t col = kt * 16u + k_local;            /* dim column        */
        const uint32_t keybase = band * 32u + half * 16u;   /* first key of tile */
        /* TMMA operand tile row -> intra-tile XOR row swizzle (spec 2.2). */
        const uint32_t dstrow =
            gpu_tile_swz(ATTN_SMEM_K_OFF + ti * 256u + k_local * 16u);
        for (uint32_t jj = 0u; jj < 2u; ++jj) {
            const uint32_t jword = jhalf * 2u + jj;
            const uint32_t krow0 = (keybase + jword * 4u) * ATTN_HD + col;
            const int8_t b0 = (int8_t)attn_ld_i8(k_base + krow0);
            const int8_t b1 = (int8_t)attn_ld_i8(k_base + krow0 + ATTN_HD);
            const int8_t b2 = (int8_t)attn_ld_i8(k_base + krow0 + 2u * ATTN_HD);
            const int8_t b3 = (int8_t)attn_ld_i8(k_base + krow0 + 3u * ATTN_HD);
            gpu_shst(gpu_pack_i8x4(b0, b1, b2, b3), dstrow + jword * 4u, 0);
        }
    }
}
#endif

/* ---- per-phase helpers (GPU_NOINLINE — see the note at the top) ---------- */

/* Phase 1-3: stage Q (A-tile), K (B^T-tile transposed, or V-style under
 * ATTN_NO_TRANSPOSE), and V (B-tile) into SMEM. */
GPU_NOINLINE void attn_phase_stage(uint32_t q_base, uint32_t k_base, uint32_t v_base) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    attn_stage_q(q_base, warp, lane, nw);
#if ATTN_NO_TRANSPOSE
    attn_stage_b_flat(k_base, ATTN_SMEM_K_OFF, warp, lane, nw);   /* no transpose */
#else
    attn_stage_k_transpose(k_base, warp, lane, nw);               /* B = K^T      */
#endif
    attn_stage_b_flat(v_base, ATTN_SMEM_V_OFF, warp, lane, nw);
}

#if !ATTN_STAGE_ONLY
/* Phase 4: scores = Q.K^T -> TMEM rows 0..127. Warp loops over its owned
 * super-tiles s = warp, warp+nw, ...; per tile it sets the TMEM base to the
 * tile's rowbase, zeros the 16 rows, and accumulates 4 k-tiles x (LO/HI). */
GPU_NOINLINE void attn_phase_score_mm(void) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    for (uint32_t s = warp; s < ATTN_SUPERTILES; s += nw) {
        ATTN_SET_BASE(s, 0);
        const uint32_t rg = s & 3u, band = s >> 2;
        ATTN_TMEMZ16_REL();
        for (uint32_t kt = 0u; kt < ATTN_KT; ++kt) {
            const uint32_t a = ATTN_QA(rg, kt);
            gpu_tmma_lo(a, ATTN_KB(band, kt, 0u), 0);
            gpu_tmma_hi(a, ATTN_KB(band, kt, 1u), 0);
        }
    }
    gpu_twait();                    /* drain this warp's score TMMAs */
}

/* Phase 5a: copy scores TMEM -> SMEM (reuses the dead Q/K range). */
GPU_NOINLINE void attn_phase_copyback_scores(void) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    for (uint32_t s = warp; s < ATTN_SUPERTILES; s += nw) {
        ATTN_SET_BASE(s, 0);
        const uint32_t rg = s & 3u, band = s >> 2;
        ATTN_COPYBACK16_REL(ATTN_COPYBACK_D0(rg, band, lane));
    }
}

/* Phase 5b: per-row causal softmax -> max-scaled int8 P (A-tile) + den (SMEM).
 * One row per warp per wave; cross-lane max/sum over per-warp SMEM+BARRIER
 * (softmax_causal idiom). score_m/score_s arrive as ARGS (warp-uniform seed) so
 * the 64-bit variable-shift lowering stays prunable (no false divergence).
 * Contains 2 barriers per wave over a uniform num_waves. */
GPU_NOINLINE void attn_phase_softmax(int32_t score_m, uint32_t score_s) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t red_base = ATTN_SMEM_RED_OFF + warp * ATTN_SMEM_RED_PER_WARP;
    const uint32_t pack_base = ATTN_SMEM_PACK_OFF + warp * ATTN_SMEM_PACK_PER_WARP;
    const uint32_t num_waves = (ATTN_T + nw - 1u) / nw;
    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * nw + warp;      /* uniform across lanes */
        const int active = row < ATTN_T;
        const uint32_t srow = ATTN_SMEM_SCORES_OFF + row * (ATTN_T * 4u);

        /* Reduction 1: rowmax over valid (causal) columns. */
        int32_t lane_max = (int32_t)0x80000000;
        if (active) {
            for (uint32_t j = 0u; j < ATTN_BANDS; ++j) {
                const uint32_t col = lane + ATTN_LANES * j;
                const int32_t score = (int32_t)gpu_shld(srow + col * 4u, 0);
                const int32_t vmask = ~(((int32_t)row - (int32_t)col) >> 31);
                const int32_t masked =
                    (score & vmask) | ((int32_t)0x80000000 & ~vmask);
                lane_max = attn_smax(lane_max, masked);
            }
        }
        const int32_t rowmax = attn_warp_max(lane_max, red_base, lane);
#ifdef ATTN_DOUBLE_REDUCTION_PROBE
        { int32_t d = attn_warp_max(lane_max, red_base, lane);
          __asm__ volatile("" :: "r"(d)); }
#endif

        /* P pass + reduction 2: den = sum of stored p. Each lane stores its 2
         * columns' p (as words) into the per-warp repack scratch. */
        int32_t lane_psum = 0;
        if (active) {
            for (uint32_t j = 0u; j < ATTN_BANDS; ++j) {
                const uint32_t col = lane + ATTN_LANES * j;
                const int32_t score = (int32_t)gpu_shld(srow + col * 4u, 0);
                const int32_t vmask = ~(((int32_t)row - (int32_t)col) >> 31);
                const int32_t p =
                    attn_column_p(rowmax, score, vmask, score_m, score_s);
                gpu_shst((uint32_t)p, pack_base + col * 4u, 0);
                lane_psum += p;
            }
        }
        int32_t den = attn_warp_sum(lane_psum, red_base, lane);
#ifdef ATTN_DOUBLE_REDUCTION_PROBE
        { int32_t d = attn_warp_sum(lane_psum, red_base, lane);
          __asm__ volatile("" :: "r"(d)); }
#endif
        if (den < 1) {
            den = 1;
        }

        if (active) {
            gpu_shst((uint32_t)den, ATTN_SMEM_DEN_OFF + row * 4u, 0);
            /* Repack this row's P (per-warp scratch) into the A-tile. 16
             * words/row; all 32 lanes compute wi=lane&15 (lanes 16-31 redundantly
             * re-store lanes 0-15's words — identical value+addr, so the store
             * stays branchless / divergence-free). */
            const uint32_t mg = row >> 4;
            const uint32_t i = row & 15u;
            const uint32_t wi = lane & 15u;
            const uint32_t kt = wi >> 2;
            const uint32_t wg = wi & 3u;
            const uint32_t c0 = kt * 16u + wg * 4u;
            const int8_t p0 = (int8_t)gpu_shld(pack_base + (c0 + 0u) * 4u, 0);
            const int8_t p1 = (int8_t)gpu_shld(pack_base + (c0 + 1u) * 4u, 0);
            const int8_t p2 = (int8_t)gpu_shld(pack_base + (c0 + 2u) * 4u, 0);
            const int8_t p3 = (int8_t)gpu_shld(pack_base + (c0 + 3u) * 4u, 0);
            /* P is a TMMA operand tile -> swizzled dest (spec 2.2). */
            gpu_shst(gpu_pack_i8x4(p0, p1, p2, p3),
                     gpu_tile_swz(ATTN_SMEM_P_OFF + (mg * 4u + kt) * 256u +
                                  i * 16u + wg * 4u),
                     0);
        }
    }
}

/* Phase 6: ctx = P.V -> TMEM rows 128..255 (same super-tile ownership; base at
 * 128 + rowbase). A = P tile(rg,kt), B = V tile(band,kt,half). */
GPU_NOINLINE void attn_phase_ctx_mm(void) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    for (uint32_t s = warp; s < ATTN_SUPERTILES; s += nw) {
        ATTN_SET_BASE(s, 128);
        const uint32_t rg = s & 3u, band = s >> 2;
        ATTN_TMEMZ16_REL();
        for (uint32_t kt = 0u; kt < ATTN_KT; ++kt) {
            const uint32_t a = ATTN_PA(rg, kt);
            gpu_tmma_lo(a, ATTN_VB(band, kt, 0u), 0);
            gpu_tmma_hi(a, ATTN_VB(band, kt, 1u), 0);
        }
    }
    gpu_twait();
}

/* Phase 7a: copy ctx TMEM -> SMEM (reuses the scores range). */
GPU_NOINLINE void attn_phase_copyback_ctx(void) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    for (uint32_t s = warp; s < ATTN_SUPERTILES; s += nw) {
        ATTN_SET_BASE(s, 128);
        const uint32_t rg = s & 3u, band = s >> 2;
        ATTN_COPYBACK16_REL(ATTN_COPYBACK_D0(rg, band, lane));
    }
}

/* Phase 7b: per-row RECIP_NORM + per-column requant epilog -> int8 ctx (DRAM).
 * cx_s arrives as an ARG (uniform seed); eexp comes from RECIP_NORM(den) (den is
 * a SMEM load — tainted, hence its shift is instrumented, but it is uniform in
 * value so it never splits at runtime). */
GPU_NOINLINE void attn_phase_epilog(uint32_t cx_m_base, uint32_t cx_s, uint32_t ctx_out) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t num_waves = (ATTN_T + nw - 1u) / nw;
    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * nw + warp;
        if (row < ATTN_T) {
            const uint32_t den = gpu_shld(ATTN_SMEM_DEN_OFF + row * 4u, 0);
            const uint32_t packed = gpu_recip_norm(den);   /* (eexp<<16)|mant */
            const uint32_t mant = packed & 0xFFFFu;
            const uint32_t eexp = packed >> 16;
            const uint32_t crow = ATTN_SMEM_SCORES_OFF + row * (ATTN_T * 4u);
            for (uint32_t j = 0u; j < ATTN_BANDS; ++j) {
                const uint32_t col = lane + ATTN_LANES * j;
                const int32_t ctx_num = (int32_t)gpu_shld(crow + col * 4u, 0);
                const int32_t raw =
                    attn_rshift_round_rt((int64_t)ctx_num * (int64_t)mant, eexp);
                const int32_t cxm = (int32_t)gpu_load_u32(cx_m_base + col * 4u);
                const int32_t cq =
                    attn_sat8(attn_sra_round64((int64_t)raw * (int64_t)cxm, cx_s));
                *(volatile int8_t*)(uintptr_t)(ctx_out + row * ATTN_HD + col) =
                    (int8_t)cq;
            }
        }
    }
}
#endif /* !ATTN_STAGE_ONLY */

/* ---- kernel -------------------------------------------------------------- */

int kernel_main(uint32_t q_base, uint32_t k_base, uint32_t v_base,
                uint32_t ctx_out, uint32_t params_base, uint32_t arg5) {
    (void)arg5;

    /* Uniform params (read once; all lanes read the same words). */
    const int32_t score_m = (int32_t)gpu_load_u32(params_base + ATTN_PARAM_SCORE_M);
    const uint32_t score_s = gpu_load_u32(params_base + ATTN_PARAM_SCORE_S);
    const uint32_t cx_s = gpu_load_u32(params_base + ATTN_PARAM_CX_S);
    const uint32_t cx_m_base = gpu_load_u32(params_base + ATTN_PARAM_CX_M_BASE);

    attn_phase_stage(q_base, k_base, v_base);
    __syncthreads();                /* BARRIER: Q/K/V staged */

#if ATTN_STAGE_ONLY
    (void)score_m; (void)score_s; (void)cx_s; (void)cx_m_base; (void)ctx_out;
    return 0;   /* staging-only ablation build (pause-point measurement) */
#else
    attn_phase_score_mm();
    __syncthreads();                /* BARRIER: all warps' scores done (WAR on Q/K) */
    attn_phase_copyback_scores();
    __syncthreads();                /* BARRIER: scores visible in SMEM */
    attn_phase_softmax(score_m, score_s);
    __syncthreads();                /* BARRIER: P fully staged in the A-tile */
    attn_phase_ctx_mm();
    __syncthreads();                /* BARRIER: all warps' P.V done */
    attn_phase_copyback_ctx();
    __syncthreads();                /* BARRIER: ctx visible in SMEM */
    attn_phase_epilog(cx_m_base, cx_s, ctx_out);
    return 0;
#endif /* ATTN_STAGE_ONLY */
}
