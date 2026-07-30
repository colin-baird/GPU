/* ============================================================================
 * attention_decode_kernel.c — variable-T single-row decode attention for ALL
 * heads of ONE layer (kernel_cc frontend), Phase 2 of
 * project-plans/quietly-caching-heron.md. For the single new decode token (one
 * query row) it computes, per head, causal attention against T_cur cached
 * keys/values and writes the int8 context row. Bit-identical to the last-row
 * slice of tools/gpt2_model.py `_attention_fixed` at grown length T_cur (golden
 * gpt2_golden::attention_decode_row_reference).
 *
 * See attention_decode_params.h for dims, args, the params block, and the SMEM
 * map. Summary of the pipeline, per head (heads sweep warps in uniform waves):
 *
 *   Phase A (scores). Lane L owns the strided cached positions t = L, L+32, ...
 *     over `chunks = ceil(t_cur/32)` chunks — a RUNTIME count derived from arg5,
 *     so the swept range tracks the LIVE depth instead of a padded ceiling.
 *     score[t] = q_h . K_h[t] — a scalar per-lane 64-MAC dot (the tensor core
 *     earns nothing at 1x64.64xT_cur; the plan's chosen shape). K is read as u32
 *     words (4 int8/load), four 16-byte chunks per position — the cache is
 *     TILE-MAJOR (see below). The raw int32 dot IS the score. Each score is
 *     stored to this warp's DRAM score row, and the lane folds VALID
 *     (t < T_cur) scores into a running max seeded INT32_MIN; invalid t
 *     contribute INT32_MIN (branchless sign-shift mask).
 *   -- BARRIER 1 -- : rowmax = cross-lane max over the per-warp reduction row.
 *
 *   Phase B (softmax). Lane L re-reads its scores and, for VALID t, forms the
 *     max-scaled int8 P (delta -> u -> EXP2NEG -> sra_round(e,9) -> clip),
 *     masked to 0 for invalid t (branchless AND). P is stored to this warp's
 *     DRAM P row and summed; the lane folds its partial sum into the reduction
 *     row.
 *   -- BARRIER 2 -- : den = max(cross-lane sum, 1).
 *
 *   Phase C (P.V + epilog). Lane L owns output columns d0 = L, d1 = L+32
 *     (adjacent lanes own adjacent d so V loads coalesce). ctx_num[d] =
 *     sum_t p[t]*V_h[t][d] over t in [0,T_cur). Then RECIP_NORM(den) ->
 *     (mant,eexp): raw = rshift_round(ctx_num*mant, eexp); cq = sat8(sra_round(
 *     raw*cx_m[64h+d], cx_s)); store int8 into the ctx row (cols 64h..64h+63).
 *
 * RUNTIME KV DEPTH + DRAM SCORE/P SCRATCH (project-plans/firmly-braiding-finch.md
 * P5; design in project-plans/plainly-stretching-plover.md § "Decode attention,
 * runtime T"). Two things used to pin the supported depth at 96 and both are gone:
 *
 *   1. The per-head KV tile-run size depends on the cache depth, and it was a
 *      compile-time macro. It now arrives as the params word
 *      AD_PARAM_HEAD_STRIDE. Every OTHER address term (t-tile base, swizzled row
 *      key, d-tile offset) is a function of t alone, so this one word is the
 *      whole de-hardcoding.
 *
 *   2. The per-warp score and P rows were SMEM-resident (T_MAX int32 each per
 *      warp), i.e. the 32 KB scratchpad WAS the T ceiling. They now live in DRAM
 *      scratch: warp w's rows are score_base + w*row_stride and
 *      p_base + w*row_stride (params words). SMEM keeps ONLY the 32-word
 *      reduction row, whose size is depth-independent, so SMEM occupancy is a
 *      constant 128 B/warp at any T.
 *
 *      The eviction needs NO new barrier. Both rows are strictly PER-WARP and
 *      every read of them is by the warp that wrote them, so the ordering is
 *      program order inside one warp; the two existing barriers still guard
 *      exactly what they always guarded — the cross-lane reduction row in SMEM.
 *      The cost is L1 traffic: 4*t_cur bytes written and read twice per
 *      (head, stream) unit instead of scratchpad accesses. That is the price of
 *      unbounded T, and it is measured on the existing gates rather than assumed.
 *
 * Neither change adds a divergence span. `chunks` and the P.V bound come from
 * arg5 (a0-a5 seeded, warp-uniform by the pass's own rule), and the four params
 * words feed ADDRESS arithmetic only — never a branch condition — so the
 * divergence pass's load taint cannot reach a loop bound through them.
 *
 * TILE-MAJOR KV CACHE (project-plans/firmly-braiding-finch.md P2). K and V are
 * stored as [head][t_tile][d_tile][16 t][16 d] int8 under the spec §2.2
 * intra-tile XOR row swizzle, so a head's cache is a dense run of 256-byte TMMA
 * tiles that a future tensor arm can stage with ONE flat copy-engine descriptor
 * (the old row-major layout would have forced an L=16 stride-64 descriptor —
 * the known 8x line-read amplification case). For THIS scalar arm the change is
 * pure ADDRESSING — the load count is identical and the extra math is
 * shifts/adds/XORs on power-of-two tile counts — but it is not free: a swizzled
 * row index is not affinely related to t, so it cannot be strength-reduced into
 * a pointer bump. Both hot loops therefore hoist the per-tile part
 * (ad_kv_tile_base / ad_kv_row_key) and leave only the per-`dt` / per-row term
 * (ad_kv_chunk_at) inside. Measured cost of the layout on this arm: +11% cycles
 * on attention_decode_cc_bench, +14% on the real B=16 attention class, +6% on
 * the B=16 decode step. That is the price the tensor arm's flat staging buys.
 *
 * BARRIER DISCIPLINE. Every __syncthreads() sits on a warp-uniform path and
 * every warp executes the SAME count: two barriers per wave over a uniform
 * num_waves. The head-ownership guard (`active = head < n_head`) is warp-uniform
 * (derived from warp_id + a uniform loop bound), so the divergence pass prunes
 * it; it wraps only per-lane WORK, never a barrier. Inactive warps store the
 * reduction seeds (INT32_MIN for the max tree, 0 for the sum tree) and cross
 * both barriers. The t < T_cur validity is per-lane DATA, kept branchless with
 * sign-shift AND masks (2b idiom) so it never becomes real divergence. The P.V
 * t-loop bound is T_cur (a warp-uniform kernel arg) so it prunes too.
 *
 * Each phase is a GPU_NOINLINE helper re-reading the identity CSRs and taking
 * the loaded shift amounts (score_s/cx_s) as ARGS — the attention_head lesson:
 * this keeps warp/num_warps un-spilled (guards prunable) and launders the
 * 64-bit variable-shift lowering's internal branches (a0-a5 seed warp-uniform).
 *
 * ---------------------------------------------------------------------------
 * BATCHED BUILD (-DAD_BATCHED) — project-plans/widely-weaving-wren.md Phase 2.
 * One launch = one layer x ALL heads x ALL B lockstep decode streams, replacing
 * the v1 harness's B sequential per-stream launches. Everything above still
 * holds per (head, stream); the two differences are:
 *
 *   1. FLATTENED WORK SPACE (not a nested outer stream loop). The unit of work
 *      is the pair (head, stream) and there are n_head * n_stream of them, swept
 *      over warps by the SAME uniform-wave rule: warp `warp` in wave v owns
 *      unit = v*num_warps + warp, decomposed as
 *          stream = unit / AD_N_HEAD,   head = unit - stream*AD_N_HEAD.
 *      Measured lowering (check the .div.s if this source changes): despite the
 *      compile-time divisor, gcc keeps the pair as one `divu` + one `remu` on
 *      RV32IM rather than strength-reducing to multiply-high + shift. Two
 *      iterative divides per WAVE — warp-uniform, amortized over a wave that
 *      spends thousands of cycles in the three phase helpers — so this is noise,
 *      not a reason to hand-lower it. Flattening is what packs the warps:
 *      12 heads over 8 warps is 2 waves at 75% occupancy, and an outer stream
 *      loop would repeat that waste B times; 12*16 = 192 units over 8 warps is
 *      24 FULLY PACKED waves. The packing win rides on top of the launch-
 *      serialization win, which is why the flattened form was chosen over the
 *      plan's originally-sketched nested loop.
 *
 *   2. STREAM-BIASED BASES. The per-(head, stream) math is byte-identical to the
 *      single-stream kernel — the caller-visible change is only that qkv/K/V/ctx
 *      bases are biased by stream*stride before the phase helpers run, with the
 *      strides arriving as params words (AD_PARAM_{KV,QKV,CTX}_STRIDE). The three
 *      phase helpers are shared, unmodified source and the batched kernel_main is
 *      #if-guarded, so the two arms differ ONLY in the wave decomposition and the
 *      stream bias.
 *
 * BARRIER DISCIPLINE IS UNCHANGED, and that is the deadlock-safety property.
 * num_waves = ceil(n_head*n_stream/num_warps) is warp-uniform (n_stream is a
 * uniform params word), so every warp executes the same two barriers per wave;
 * `active = unit < n_head*n_stream` is warp-uniform (warp_id + uniform bound) and
 * wraps only per-lane WORK. Inactive units still store the reduction seeds
 * (INT32_MIN for the max tree, 0 for the sum tree) and cross both barriers. An
 * inactive unit's decomposed stream index may exceed n_stream, so its biased
 * bases are meaningless — harmless, because every load and store that would use
 * them sits inside the `active` guard.
 *
 * DIVERGENCE-PASS COST (measured, real 12-head build). n_stream arrives as a
 * params-block LOAD, and the pass treats every load as a lane-varying taint
 * source regardless of how uniform its address looks, so the wave-loop bound is
 * tainted and its zero-trip guard + back-edge are instrumented: kernel_main
 * carries 2 SETRPC/JOIN spans where the single-stream build carries 0 (whole
 * kernel 16 vs 14 — the three phase helpers hold 14 in BOTH, because `active`
 * reaches them as a plain argument register and their guards still prune). The
 * branches are genuinely uniform, so the runtime divergent-branch counter stays
 * 0 — verified by attention_decode_cc_bench across the T_cur x warp-count x
 * n_stream matrix.
 *
 * The P5 runtime-depth work added NO spans to either build (verified by rebuilding
 * both revisions and comparing the per-function distribution): `chunks` and the
 * P.V bound come from arg5, and the four new params words feed only address
 * arithmetic, never a branch condition.
 * ============================================================================ */
#include "gpu.h"
#include "attention_decode_params.h"

#define GPU_NOINLINE static __attribute__((noinline))

/* Round-to-nearest arithmetic right shifts (mirror gpt2_model.py sra_round for
 * k>0: (v + (1<<(k-1))) >> k). */
GPU_INLINE int32_t ad_sra_round32(int32_t v, uint32_t k) {
    return (v + (int32_t)(1u << (k - 1u))) >> k;
}
GPU_INLINE int32_t ad_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Round-to-nearest right shift by a RUNTIME amount k >= 0 — mirrors numpy
 * rshift_round exactly, including rshift_round(v,0) == v (den==1 gives
 * RECIP_NORM eexp==0). */
GPU_INLINE int32_t ad_rshift_round_rt(int64_t v, uint32_t k) {
    if (k == 0u) {
        return (int32_t)v;
    }
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Branchless signed min/max via gpu_select (values, not control flow). */
GPU_INLINE int32_t ad_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
GPU_INLINE int32_t ad_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}

/* Saturating clamp to [-127,127], BRANCHLESS (matches _attention_fixed's
 * chk_i8(np.clip(..., -127, 127))). */
GPU_INLINE int32_t ad_sat8(int32_t v) {
    return ad_smax(ad_smin(v, AD_SAT8), -AD_SAT8);
}

/* Sign-extended int8 from a word at byte offset (word-granular loads). */
GPU_INLINE int32_t ad_ld_i8(uint32_t base, uint32_t byte) {
    return gpu_unpack_i8(gpu_load_u32(base + (byte & ~3u)), byte & 3u);
}

/* Byte address of the 16-byte CHUNK holding columns [16*dt, 16*dt+16) of cached
 * position t, within one head's tile run based at `head_base` — the tile-major
 * cache's addressing primitive (host mirror: gpt2_kv_chunk_offset).
 *
 *   tile = (t >> 4) * AD_D_TILES + dt
 *   addr = head_base + tile*256 + (((t & 15) ^ (tile & 7)) << 4)
 *
 * The XOR is spec §2.2's self-keying intra-tile row swizzle — exactly
 * gpu_tile_swz() of the plain row-major offset (bits 10:8 of that offset are the
 * tile's T key). It is written here in the SPLIT form instead, because the two
 * hot loops walk `dt` with `t` fixed: the t-tile base and the row key are
 * computed once per position and only the last three ops depend on `dt`. Since
 * AD_D_TILES divides 8 and dt < AD_D_TILES, `tile & 7` is
 * `((t >> 4) * AD_D_TILES & 7) + dt` with no carry, so the `+ dt` folds into the
 * row XOR. Everything is shifts/ANDs/XORs on power-of-two tile counts. */
/* Strided-t chunk count: lane L owns t = L, L+32, ..., so ceil(t_cur/32) chunks
 * cover [0, t_cur). Derived from arg5, hence warp-uniform WITHOUT a params load
 * (which the divergence pass would taint). */
GPU_INLINE uint32_t ad_chunks(uint32_t t_cur) {
    return (t_cur + AD_LANES - 1u) / AD_LANES;
}

GPU_INLINE uint32_t ad_kv_tile_base(uint32_t head_base, uint32_t t) {
    return head_base + (t / AD_TILE) * AD_D_TILES * 256u;
}
GPU_INLINE uint32_t ad_kv_row_key(uint32_t t) {
    return (t % AD_TILE) ^ (((t / AD_TILE) * AD_D_TILES) & 7u);
}
GPU_INLINE uint32_t ad_kv_chunk_at(uint32_t tile_base, uint32_t row_key, uint32_t dt) {
    return tile_base + dt * 256u + ((row_key ^ dt) * AD_TILE);
}

/* q_h . K_h[t]: 64-length int8 dot, both operands read as 16 u32 words
 * (4 int8/load). q_addr = qkv_base + 64*head (byte addr of q_h); k_head is the
 * base of head h's tile run in the K cache. K's 64 columns are AD_D_TILES
 * 16-byte chunks scattered at tile stride, so the word walk is per-chunk;
 * the load count (16 q words + 16 K words) is unchanged. */
GPU_INLINE int32_t ad_dot_qk(uint32_t q_addr, uint32_t k_head, uint32_t t) {
    const uint32_t k_tile = ad_kv_tile_base(k_head, t);
    const uint32_t k_key = ad_kv_row_key(t);
    int32_t acc = 0;
    for (uint32_t dt = 0u; dt < AD_D_TILES; ++dt) {
        const uint32_t k_chunk = ad_kv_chunk_at(k_tile, k_key, dt);
        const uint32_t q_chunk = q_addr + dt * AD_TILE;
        for (uint32_t w = 0u; w < AD_TILE / 4u; ++w) {
            const uint32_t qw = gpu_load_u32(q_chunk + w * 4u);
            const uint32_t kw = gpu_load_u32(k_chunk + w * 4u);
            acc += gpu_unpack_i8(qw, 0u) * gpu_unpack_i8(kw, 0u);
            acc += gpu_unpack_i8(qw, 1u) * gpu_unpack_i8(kw, 1u);
            acc += gpu_unpack_i8(qw, 2u) * gpu_unpack_i8(kw, 2u);
            acc += gpu_unpack_i8(qw, 3u) * gpu_unpack_i8(kw, 3u);
        }
    }
    return acc;
}

/* Per-column max-scaled int8 P (masked columns zero) — identical chain to
 * softmax_causal / attention_head. valid_mask is an arithmetic all-ones/zeros
 * word from a sign shift at the call site. */
GPU_INLINE int32_t ad_column_p(int32_t rowmax, int32_t score, int32_t valid_mask,
                               int32_t score_m, uint32_t score_s) {
    const int32_t delta = (int32_t)((uint32_t)rowmax - (uint32_t)score);
    const int64_t prod = (int64_t)delta * (int64_t)score_m;
    int32_t u = ad_sra_round64(prod, score_s);
    u = ad_smin(ad_smax(u, 0), AD_U16_MAX);
    const uint32_t e = gpu_exp2neg((uint32_t)u);
    const int32_t p = ad_smin(ad_sra_round32((int32_t)e, AD_P_RSHIFT), AD_P_MAX);
    return p & valid_mask;
}

/* ---- per-phase helpers (GPU_NOINLINE — see the note at the top) ---------- */

/* Phase A: scores = q_h . K_h[t] into this warp's DRAM score row; fold VALID
 * scores into a lane max, stored to the per-warp SMEM reduction row. `q_addr` and
 * `k_head` are the head's already-biased bases and `score_row` this warp's score
 * row base — all resolved by the caller, which keeps the runtime head stride out
 * of the hot helper. */
GPU_NOINLINE void ad_phase_scores(uint32_t q_addr, uint32_t k_head, uint32_t t_cur,
                                  uint32_t score_row, int active) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t red_base = AD_SMEM_RED_OFF + warp * AD_SMEM_RED_PER_WARP;
    const uint32_t chunks = ad_chunks(t_cur);

    int32_t lane_max = (int32_t)0x80000000;
    if (active) {
        for (uint32_t c = 0u; c < chunks; ++c) {
            /* PADDED-TAIL OVER-READ (benign, but an INVARIANT the host must keep).
             * This loop sweeps t over [0, 32*chunks) = [0, 32*ceil(t_cur/32)), which
             * is a 32-granular ceiling, while the cache is sized to a 16-granular
             * t_max. So for up to 31 trailing t the K read below addresses PAST this
             * head's tile run: into head h+1's tiles, or — for the last head — past
             * the end of the K (or V) block entirely.
             *
             * Why it is harmless: these are READS ONLY, and every score they produce
             * is forced to INT32_MIN by the vmask below (and to P = 0 in phase B), so
             * no value in the result depends on the bytes read. Phase C does NOT
             * over-read (its walk is clipped to exactly t_cur), and phase B's re-read
             * is of this warp's own DRAM score row, which row_stride sizes exactly.
             *
             * What the host owes us: the mapped region must extend past the last
             * head's tile run far enough to absorb it. The bound is small and fixed —
             * at most 31 positions is at most 2 t-tiles, i.e. 2*AD_D_TILES*256 =
             * 2 KB at head_dim 64. gpt2_decode_layout.h satisfies this by placing the
             * score/P scratch immediately above the caches with megabytes of map
             * headroom (gpt2_kv_budget_fits). A future layout that put the cache
             * flush against an UNMAPPED boundary would fault here — so if the cache
             * ever becomes the topmost region, either pad it by 2 KB or clip this
             * bound to t_max. */
            const uint32_t t = lane + AD_LANES * c;      /* t in [0, 32*chunks)  */
            const int32_t score = ad_dot_qk(q_addr, k_head, t);
            gpu_store_u32(score_row + t * 4u, (uint32_t)score);
            /* valid = t < t_cur (all-ones when valid). */
            const int32_t vmask = ((int32_t)t - (int32_t)t_cur) >> 31;
            const int32_t masked =
                (score & vmask) | ((int32_t)0x80000000 & ~vmask);
            lane_max = ad_smax(lane_max, masked);
        }
    }
    gpu_shst((uint32_t)lane_max, red_base + lane * 4u, 0);
}

/* Phase B: max-scaled int8 P into this warp's DRAM P row; fold the per-lane P sum
 * into the per-warp SMEM reduction row. rowmax is recomputed from the reduction
 * row (still holding phase A's lane maxima). score_m/score_s arrive as ARGS. */
GPU_NOINLINE void ad_phase_softmax(int32_t score_m, uint32_t score_s,
                                   uint32_t t_cur, uint32_t score_row,
                                   uint32_t p_row, int active) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t red_base = AD_SMEM_RED_OFF + warp * AD_SMEM_RED_PER_WARP;
    const uint32_t chunks = ad_chunks(t_cur);

    int32_t rowmax = (int32_t)0x80000000;
    for (uint32_t r = 0u; r < AD_LANES; ++r) {
        rowmax = ad_smax(rowmax, (int32_t)gpu_shld(red_base + r * 4u, 0));
    }

    int32_t lane_psum = 0;
    if (active) {
        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t t = lane + AD_LANES * c;
            const int32_t score = (int32_t)gpu_load_u32(score_row + t * 4u);
            const int32_t vmask = ((int32_t)t - (int32_t)t_cur) >> 31;
            const int32_t p = ad_column_p(rowmax, score, vmask, score_m, score_s);
            gpu_store_u32(p_row + t * 4u, (uint32_t)p);
            lane_psum += p;
        }
    }
    gpu_shst((uint32_t)lane_psum, red_base + lane * 4u, 0);
}

/* Phase C: ctx = P.V + RECIP_NORM/requant epilog. den is recomputed from the
 * reduction row (phase B's partial sums). Lane owns columns d0=lane, d1=lane+32.
 * cx_s arrives as an ARG. */
GPU_NOINLINE void ad_phase_ctx(uint32_t v_head, uint32_t ctx_row,
                               uint32_t cx_m_col, uint32_t cx_s, uint32_t t_cur,
                               uint32_t p_row, int active) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t red_base = AD_SMEM_RED_OFF + warp * AD_SMEM_RED_PER_WARP;

    int32_t den = 0;
    for (uint32_t r = 0u; r < AD_LANES; ++r) {
        den += (int32_t)gpu_shld(red_base + r * 4u, 0);
    }
    if (den < 1) {
        den = 1;
    }

    if (active) {
        const uint32_t packed = gpu_recip_norm((uint32_t)den);
        const uint32_t mant = packed & 0xFFFFu;
        const uint32_t eexp = packed >> 16;
        const uint32_t d0 = lane;                 /* output columns owned        */
        const uint32_t d1 = lane + AD_LANES;
        /* Tile-major V: the lane's two columns sit in d-tiles dt0 and dt0+2 at
         * the SAME byte within their 16-byte chunk (d1 - d0 == 32 == 2 tiles).
         * Adjacent lanes still own adjacent d, so the loads still coalesce
         * within a chunk.
         *
         * The P.V walk is TILE-NESTED rather than a flat t loop, because in the
         * flat form the per-position t-tile base and row key are recomputed on
         * every iteration: measured, that is a 30-instruction inner loop against
         * the row-major original's 18. Hoisted per t-tile, the inner step is one
         * XOR + shift + add per column and the loop is back to 21.
         *
         * The last t-tile is clipped to its live rows with a BRANCHLESS min
         * (gpu_select on values, not control flow), so the walk still visits
         * exactly t_cur positions — no padded reads, no reliance on phase B's
         * zeroed tail. Both loop bounds stay warp-uniform (t_cur is a uniform
         * arg), so the divergence pass prunes them as before. */
        const uint32_t dt0 = d0 / AD_TILE;
        const uint32_t dt1 = d1 / AD_TILE;
        const uint32_t dbyte = d0 % AD_TILE;
        int32_t acc0 = 0, acc1 = 0;
        for (uint32_t t0 = 0u; t0 < t_cur; t0 += AD_TILE) {
            /* t0 is tile-aligned, so ad_kv_row_key(t0) is the tile's key alone
             * and the whole row contribution is (key ^ dt ^ r) * 16. */
            const uint32_t tile_base = ad_kv_tile_base(v_head, t0);
            const uint32_t a0 = tile_base + dt0 * 256u;   /* row 0 of d-tile dt0 */
            const uint32_t a1 = tile_base + dt1 * 256u;
            const uint32_t key = ad_kv_row_key(t0);
            const uint32_t k0 = key ^ dt0;   /* physical row = k0 ^ r, column d0 */
            const uint32_t k1 = key ^ dt1;
            const uint32_t rem = t_cur - t0;
            const uint32_t rows = gpu_select(rem < AD_TILE, rem, AD_TILE);
            for (uint32_t r = 0u; r < rows; ++r) {
                const int32_t p = (int32_t)gpu_load_u32(p_row + (t0 + r) * 4u);
                acc0 += p * ad_ld_i8(a0 + (k0 ^ r) * AD_TILE, dbyte);
                acc1 += p * ad_ld_i8(a1 + (k1 ^ r) * AD_TILE, dbyte);
            }
        }
        const int32_t raw0 = ad_rshift_round_rt((int64_t)acc0 * (int64_t)mant, eexp);
        const int32_t raw1 = ad_rshift_round_rt((int64_t)acc1 * (int64_t)mant, eexp);
        const int32_t cxm0 = (int32_t)gpu_load_u32(cx_m_col + d0 * 4u);
        const int32_t cxm1 = (int32_t)gpu_load_u32(cx_m_col + d1 * 4u);
        const int32_t cq0 = ad_sat8(ad_sra_round64((int64_t)raw0 * (int64_t)cxm0, cx_s));
        const int32_t cq1 = ad_sat8(ad_sra_round64((int64_t)raw1 * (int64_t)cxm1, cx_s));
        *(volatile int8_t*)(uintptr_t)(ctx_row + d0) = (int8_t)cq0;
        *(volatile int8_t*)(uintptr_t)(ctx_row + d1) = (int8_t)cq1;
    }
}

/* ---- kernel -------------------------------------------------------------- */

#if defined(AD_BATCHED)

/* Batched: one launch = one layer x all heads x all n_stream lockstep streams.
 * See the BATCHED BUILD section of the header comment for the flattened work
 * space, the uniformity argument and the barrier discipline. */
int kernel_main(uint32_t qkv_base, uint32_t k_base, uint32_t v_base,
                uint32_t ctx_out, uint32_t params_base, uint32_t t_cur) {
    /* Uniform params (read once; all lanes read the same words). Words [4..7]
     * are the batched extension — the bases arg0..arg3 name STREAM 0. */
    const int32_t score_m = (int32_t)gpu_load_u32(params_base + AD_PARAM_SCORE_M);
    const uint32_t score_s = gpu_load_u32(params_base + AD_PARAM_SCORE_S);
    const uint32_t cx_s = gpu_load_u32(params_base + AD_PARAM_CX_S);
    const uint32_t cx_m_base = gpu_load_u32(params_base + AD_PARAM_CX_M_BASE);
    const uint32_t n_stream = gpu_load_u32(params_base + AD_PARAM_N_STREAM);
    const uint32_t kv_stride = gpu_load_u32(params_base + AD_PARAM_KV_STRIDE);
    const uint32_t qkv_stride = gpu_load_u32(params_base + AD_PARAM_QKV_STRIDE);
    const uint32_t ctx_stride = gpu_load_u32(params_base + AD_PARAM_CTX_STRIDE);
    /* Runtime KV depth: the per-head tile-run size and this warp's DRAM
     * score/P rows (words [8..11]). */
    const uint32_t head_stride = gpu_load_u32(params_base + AD_PARAM_HEAD_STRIDE);
    const uint32_t row_stride = gpu_load_u32(params_base + AD_PARAM_ROW_STRIDE);
    const uint32_t score_row =
        gpu_load_u32(params_base + AD_PARAM_SCORE_BASE) + gpu_warp_id() * row_stride;
    const uint32_t p_row =
        gpu_load_u32(params_base + AD_PARAM_P_BASE) + gpu_warp_id() * row_stride;

    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t n_unit = AD_N_HEAD * n_stream;      /* flattened work space  */
    const uint32_t num_waves = (n_unit + nw - 1u) / nw;  /* uniform across warps */

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t unit = wave * nw + warp;      /* uniform across lanes     */
        const int active = unit < n_unit;
        /* Warp-uniform divu/remu pair, once per wave (see the header note). */
        const uint32_t stream = unit / AD_N_HEAD;
        const uint32_t head = unit - stream * AD_N_HEAD;
        const uint32_t head_off = head * head_stride;

        ad_phase_scores(qkv_base + stream * qkv_stride + head * AD_HEAD_DIM,
                        k_base + stream * kv_stride + head_off, t_cur, score_row,
                        active);
        __syncthreads();                /* BARRIER 1: lane maxima visible        */
        ad_phase_softmax(score_m, score_s, t_cur, score_row, p_row, active);
        __syncthreads();                /* BARRIER 2: partial sums visible        */
        ad_phase_ctx(v_base + stream * kv_stride + head_off,
                     ctx_out + stream * ctx_stride + head * AD_HEAD_DIM,
                     cx_m_base + head * AD_HEAD_DIM * 4u, cx_s, t_cur, p_row,
                     active);
    }
    return 0;
}

#else

int kernel_main(uint32_t qkv_base, uint32_t k_base, uint32_t v_base,
                uint32_t ctx_out, uint32_t params_base, uint32_t t_cur) {
    /* Uniform params (read once; all lanes read the same words). */
    const int32_t score_m = (int32_t)gpu_load_u32(params_base + AD_PARAM_SCORE_M);
    const uint32_t score_s = gpu_load_u32(params_base + AD_PARAM_SCORE_S);
    const uint32_t cx_s = gpu_load_u32(params_base + AD_PARAM_CX_S);
    const uint32_t cx_m_base = gpu_load_u32(params_base + AD_PARAM_CX_M_BASE);
    /* Runtime KV depth (words [8..11]); see the header comment. */
    const uint32_t head_stride = gpu_load_u32(params_base + AD_PARAM_HEAD_STRIDE);
    const uint32_t row_stride = gpu_load_u32(params_base + AD_PARAM_ROW_STRIDE);
    const uint32_t score_row =
        gpu_load_u32(params_base + AD_PARAM_SCORE_BASE) + gpu_warp_id() * row_stride;
    const uint32_t p_row =
        gpu_load_u32(params_base + AD_PARAM_P_BASE) + gpu_warp_id() * row_stride;

    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t num_waves = (AD_N_HEAD + nw - 1u) / nw;

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t head = wave * nw + warp;    /* uniform across lanes       */
        const int active = head < AD_N_HEAD;
        const uint32_t head_off = head * head_stride;

        ad_phase_scores(qkv_base + head * AD_HEAD_DIM, k_base + head_off, t_cur,
                        score_row, active);
        __syncthreads();                /* BARRIER 1: lane maxima visible        */
        ad_phase_softmax(score_m, score_s, t_cur, score_row, p_row, active);
        __syncthreads();                /* BARRIER 2: partial sums visible        */
        ad_phase_ctx(v_base + head_off, ctx_out + head * AD_HEAD_DIM,
                     cx_m_base + head * AD_HEAD_DIM * 4u, cx_s, t_cur, p_row,
                     active);
    }
    return 0;
}

#endif  /* AD_BATCHED */
