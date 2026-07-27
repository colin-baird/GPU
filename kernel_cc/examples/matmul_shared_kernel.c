/* ============================================================================
 * matmul_shared_kernel.c — cooperative K-strip tensor-core matmul (kernel_cc).
 * Computes C[M x N] = A[M x K] . B[K x N], all row-major INT8, INT32
 * accumulate, via the weight-stationary 16x16 systolic array (TMMA). This is
 * the 64x128 SM-tile re-tiling of the cooperative design; see spec 9.1 and
 * resources/kernel_cc_programming_model.md for the full rationale.
 *
 * GEOMETRY (at the default 8 resident warps; generalizes below):
 *   - SM output tile = M_t x N_t = 64 x 128, reduced over K in K_s=64 strips.
 *     The warps form a 2x4 grid: n_blocks = min(num_warps, 4) columns and
 *     m_bands = num_warps / n_blocks rows. Warp w owns
 *     (m_band, n_block) = (w / n_blocks, w % n_blocks) and computes a
 *     32(M) x 32(N) sub-tile = 1,024 INT32 accumulators. That sub-tile lives
 *     in TMEM rows 32w .. 32w+31, selected ONCE at entry by the set-once base
 *     switch (gpu_set_tmem_base(32*w), spec 9.1 / gpu.h hardware-truth 4); the
 *     shared body then names base-relative literal rows 0..31. At the default
 *     8 warps x 64 rows (two 32-row parities each, MM_SHADOW_EPILOG-ready)
 *     exactly fills the 512-row TMEM; the single-parity form uses the low half.
 *   - Arithmetic intensity. Fixing the 8,192-accumulator TMEM area and
 *     minimizing waste-weighted perimeter M_t*w_A + N_t*w_B (w_A = 1 via
 *     full-line A staging, w_B = 1 at N_t >= 128) gives N_t = 2*M_t -> 64x128,
 *     AI_eff = M_t*N_t/(M_t*w_A + N_t*w_B) = 8192/192 = 42.7 (~35 at the K=768
 *     bench shape once C write-through traffic is counted) vs 32 for the old
 *     half-line-A tile (w_A = 2). Averaged over a
 *     round the SM streams A 32 lines + B 64 lines = 96 DRAM lines / 524,288
 *     MACs (~8 B/cyc required, deep under the 21.3 B/cyc DDR3-800 wall).
 *
 * FULL-LINE A STAGING (w_A -> 1). A is row-major with K-stride, so a K_s=64
 * strip covers only the low OR high 64 K-bytes of A's 128-B cache line; staging
 * per round re-fetched each A line twice (w_A = 2). Instead A is staged in whole
 * 128-B lines (128 K-columns = one "super-strip") ONCE per TWO compute rounds:
 * round 2j consumes the super-strip's low 64 K-columns, round 2j+1 the high 64.
 * Each A line is fetched exactly once (w_A = 1). B keeps its per-round cadence.
 *
 * SMEM MAP (32,768 B, EXACTLY FULL at 8 warps): two independently ping-ponged
 * regions with decoupled parities. Both regions are GROUPED so that the 8
 * tiles one staging descriptor fills occupy one contiguous 2,048-B
 * run of 8 consecutive 256-B tile slots -- which, combined with the ISA's
 * intra-tile XOR row swizzle (gpu_tile_swz in gpu.h; T = (tile_base>>8)&7 =
 * the tile's index within its group here), makes every staged row
 * bank-conflict-free (degree 1): the row lands at 8 distinct
 * within-tile chunks, one per bank quad.
 *   - A region [0, 16,384): two A-parities of 8,192 B each. A parity holds one
 *     64-row x 128-K super-strip = 2 bands x 2 M-row-groups x 8 k-tiles:
 *     band mb at mb*4096, M-row-group mrg at mrg*2048, k-tile kt = h*4 + kt4
 *     at kt*256 (h = K-half = K-col>>6, kt4 = tile within the half), element
 *     [i][kk] at the SWIZZLED chunk of row i, byte kk. A parity flips per
 *     super-strip (every 2 rounds). Shared-READ by a band's 4 warps;
 *     cooperatively STAGED by all warps.
 *   - B region [16,384, 32,768): two B-parities of 8,192 B each. A parity holds
 *     one round's 64 k-rows x 128 N-bytes as 4 k-tile groups kt at kt*2048,
 *     each holding the 8 tiles (nb*2 + half) at (nb*2+half)*256 (strip nb,
 *     LO/HI half), element [k][j] at the SWIZZLED chunk of row k, byte j. B
 *     parity flips per round. Shared-READ by a block's 2 warps; cooperatively
 *     STAGED by all.
 *   The A and B parities are DECOUPLED (A every 2 rounds, B every round); both
 *   parity selectors are recomputed from the round index kb XOR a per-tile
 *   CONTINUITY PHASE (held in a_off/b_off bit 13), so NO ping-pong state is
 *   carried in the round loop. The next super-strip's A / next round's B are
 *   staged after this round's TMMAs, overlapping fetch with array streaming.
 *   Each round uses the canonical wait_group DOUBLE-BUFFER pattern: issue batch
 *   r's 16 TMMAs behind batch r-1 already in the orchestrator FIFO,
 *   gpu_twait_group(16) to retire batch r-1 while batch r streams, plus a
 *   per-warp gpu_cp_wait() and two collective __syncthreads (the wait and a
 *   visibility barrier atop the round, a drain barrier before staging) — the
 *   array never drains to empty at a round boundary (spec 2.5/9.1; see the
 *   round-loop invariant comment in kernel_main).
 *
 * CROSS-TILE SOFTWARE PIPELINE (eliminates the tile-boundary array bubble). The
 * LAST round's [drain barrier -> stage] slot stages nothing for the current
 * tile, so it instead stages the NEXT (m,n) tile's round-0 A super-strip 0 +
 * round-0 B, overlapping the current tile's epilog TMEMRD readback. So the next
 * tile's round 0 finds its operands already staged and the array resumes without
 * the former ~5k-cycle idle bubble. This is only safe because the parity
 * sequence is made globally CONTINUOUS across tiles: the per-tile phase (toggled
 * A by S&1, B by R&1, with S = ceil(K/128) super-strips and R = K/64 rounds)
 * guarantees the parities the next tile's round 0 reads were last read within
 * this tile at batch <= R-2, which the last round's drain barrier has globally
 * drained. Without continuity, an odd S or odd R would restart the next tile on
 * the parity the in-flight final batch is still reading (K=384: S=3), corrupting
 * it. The COLD PROLOGUE (kernel_main, before the walk) seeds only tile 0; every
 * later tile is seeded by its predecessor's cross-tile stage, so the walk body
 * carries no per-tile prologue staging and no prologue barrier — the next tile's
 * round-0 BARRIER_vis is the first barrier after all cross-tile staging and
 * supplies the visibility ordering (see the kernel_main invariant for the full
 * per-shape derivation of the <= R-2 bound and the barrier justification).
 *
 * STAGING IS COPY-ENGINE DESCRIPTORS (spec 2.7 / 4.6.2), not SIMT loads+SHSTs.
 * Every staging move this kernel makes is a plain 2D-strided read of a row-major
 * source into the SWIZZLED GROUPED TILE layout, i.e. exactly one CPASYNC TILE
 * descriptor {R rows, L row-bytes, global row stride S} per destination GROUP:
 *   - A: one descriptor per 16-row M-row-group -> {R=16, L=128, S=k},
 *        source G = a_base + (m_row + 16g)*k + kb, destination D = the group's
 *        2,048-B run of 8 tile slots. A super-strip is m_t/16 such descriptors
 *        (4 at 8 warps, 2 at 1-4 warps, m_bands at MM_MT16).
 *   - B: one descriptor per 16-k-row k-tile group -> {R=16, L=N_t, S=n},
 *        source G = b_base + (kb + 16t)*n + n_col, destination D = dst + t*2048.
 *        A round is always 4 such descriptors (64 k-rows). R=16 (rather than one
 *        R=64 descriptor) is what makes the SAME code cover n_blocks < 4, whose
 *        groups keep the 8-slot 2,048-B stride even though only 2*n_blocks slots
 *        are used: with R=16 the descriptor's group term (r>>4)*(L/16)*256 is
 *        identically zero, so the kernel's group stride stays its own business.
 * The TILE address function IS this kernel's old staging walk in closed form
 * (spec 2.7.2), so the destination bytes are identical to what the SIMT path
 * wrote — the swizzle, the grouping, and the degree-1 bank scatter all carry
 * over unchanged, now generated in the engine's address generator.
 *
 * DESCRIPTOR DISTRIBUTION: ROUND-ROBIN over the resident warps (warp w takes
 * descriptors w, w+nw, ...), the same stride-num_warps cooperative partition the
 * SIMT passes used. A round enqueues at most 4 B descriptors plus (on even
 * rounds, and on the cross-tile/prologue stage) at most 4 A descriptors, so the
 * shared 16-deep command FIFO peaks at 8 entries — half full, and measured
 * copy_fifo_full_stall_cycles = 0. Per-warp outstanding counts stay at 2 for
 * num_warps >= 4 and at most 8 at 1-2 warps (where one warp owns the whole
 * partition anyway), far under the 255-count budget. (A single-issuer design
 * was rejected: it concentrates a round's 8 descriptors on one warp, so that
 * warp alone absorbs the FIFO-occupancy issue gate while the others idle at the
 * barrier, for no reduction in engine work.) Warps with no descriptor in a
 * round (warps 4-7 at 8 warps) simply fall through their CPWAIT — correctness
 * rests on the barrier, not on who issued.
 *
 * RAGGED K-TAIL: K % 64 == 0 is the contract. When K % 128 == 64 the last
 * super-strip is a HALF (64 K-columns, one round), which is the SAME descriptor
 * with L = 64 instead of 128: legal (L % 16 == 0), it spans tile slots 0..3 of
 * each group (the low K-half; the high half is never read), and the engine
 * writes whole rows under its own port grant, so the tail stages at bank-
 * conflict degree 1 like everything else. The old SIMT half-line pass's
 * degree-2 limitation (project-plans/neatly-banking-tanager.md Phase C) is gone.
 * L is the ONLY thing that differs, so A staging is a single code path.
 *
 * SIMT-STAGING TOGGLE: building with MM_SIMT_STAGE=1 restores the original
 * cooperative load+gpu_shst staging routines verbatim (mm_stage_a /
 * mm_stage_a_half / mm_stage_b) and drops the CPWAITs. It is the permanent A/B
 * correctness oracle for the engine path and is registered as its own CTest
 * variant; the round structure, the SMEM map, and the TMMA reads are identical
 * in both modes.
 *
 * SHADOWED EPILOG (MM_SHADOW_EPILOG=1). By default a tile's epilog runs with the
 * array IDLE: the last round's batch is drained to zero (MM_EPILOG_DRAIN) before
 * the first TMEMRD, and the next tile's TMMAs cannot be enqueued until the epilog
 * has freed the accumulator rows. With MM_SHADOW_EPILOG the warp uses BOTH of its
 * TMEM accumulator parities (spec 7.1's 512-row TMEM = 8 warps x 2 x 32 rows), so
 * tile N's epilog reads parity p while the array accumulates tile N+1 into p^1.
 *
 *   PARITY ADDRESSING. Warp w owns TMEM rows 2*MM_PAR_ROWS*w .. +2*MM_PAR_ROWS-1,
 *   split into two MM_PAR_ROWS-row parities. The base register ALWAYS names the
 *   parity currently being accumulated — which is also the parity the next epilog
 *   reads — so the round loop, TMEMZ and the whole epilog keep their base-relative
 *   literals 0..MM_PAR_ROWS-1 UNCHANGED (no duplicated epilog body; IMEM is 8 KB
 *   and the fused epilogs are the largest thing in it). Only the tile-boundary
 *   launch of the NEXT tile names the other parity, at literal offset
 *   +MM_PAR_ROWS when the current parity is the low half and -MM_PAR_ROWS when it
 *   is the high half; the negative form is legal and exact under the spec 7.1
 *   wrap-once rule, effective_row = (base + imm12) & 0xFFF. Those are the only two
 *   duplicated code sites (mm_shadow_launch_hi / _lo). The base is re-pointed once
 *   per tile by mm_set_tmem_base_q(q), q = 2*w + parity, a 16-arm literal switch
 *   (base MM_PAR_ROWS*q). Corners at 8 warps: q=15 -> base 480, rows 480..511;
 *   MM_MT16 q=15 -> base 240, rows 240..255 — exactly the physical TMEM.
 *   A relative "previous parity" literal cannot work for BOTH parities (it would
 *   have to be -32 from one and +32 from the other), which is why the base moves
 *   and the epilog does not.
 *
 *   ROUND-LOOP ROTATION. The loop is re-associated so a tile is ENTERED with its
 *   round-0 batch already in flight: the body becomes [TWAIT_group, BARRIER_drain,
 *   stage r+1, CPWAIT, BARRIER_vis, issue r+1] and the last round is peeled. The
 *   emitted global sequence per warp is IDENTICAL to the single-parity form (same
 *   instructions, same order, 2 barriers per round), so every WAR/RAW argument in
 *   the round-loop invariant carries over verbatim. Tile 0's batch 0 is seeded by
 *   the shadow prologue; every later tile's by its predecessor's boundary.
 *
 *   THE SHADOW WINDOW, and why it is safe. At the tile boundary, after the
 *   cross-tile stage and its BARRIER_vis, the warp enqueues MM_SHADOW_GROUP ops =
 *   MM_PAR_ROWS TMEMZ (zeroing parity p^1) followed by MM_TMMA_BATCH TMMAs into
 *   p^1. Then the epilog runs, and its drain is the WAIT-GROUP form
 *   gpu_twait_group(MM_SHADOW_GROUP) rather than a full gpu_twait():
 *     RAW. The orchestrator retires a warp's TMEM writes in issue order (spec
 *     4.6.1), so "outstanding <= MM_SHADOW_GROUP" can only hold once every op
 *     older than the just-enqueued group has retired — i.e. every write to
 *     parity p is committed before the first TMEMRD of p. If any tile-N op were
 *     still outstanding, all MM_SHADOW_GROUP newer ones would be too and the
 *     count would exceed the threshold.
 *     WAR. The epilog reads parity p only; the in-flight group writes p^1 only.
 *     Disjoint rows, so the spec 7.1 UNPREDICTABLE case never arises (the
 *     simulator's same-warp hazard checker is fatal by default and validates
 *     exactly this).
 *     TMEMZ-before-TMMA. Same FIFO-order argument: the zeroing of p^1 is enqueued
 *     ahead of the TMMAs that accumulate onto it, so it needs no wait or barrier.
 *     Parity p^1 was last READ by tile N-1's epilog, which completed before tile
 *     N's rounds began.
 *   The drain keeps its Phase-1a placement (after the epilog's per-column bias/M
 *   loads, immediately before the first TMEMRD) so those DRAM loads still ride
 *   the wait. On the FINAL tile there is no next tile to enqueue, so the walk
 *   issues a plain gpu_twait() at the call site and the wait-group threshold is
 *   trivially met.
 *
 *   BARRIER INTERACTION (the invariant to hold on to). All warps reach the
 *   boundary BARRIER_vis together; each then runs its epilog independently, and
 *   the next barrier any of them reaches is tile N+1's round-0 BARRIER_drain. So
 *   every co-warp's epilog executes inside that one window and a slow warp delays
 *   only that drain barrier — by which time the array already holds all warps'
 *   tile-N+1 round-0 batches. No epilog ever runs across a barrier, and the
 *   per-round barrier count is unchanged, so no warp can be one barrier ahead.
 *
 *   COST. Two parities per warp is the full 512-row TMEM at 8 warps, and .text
 *   grows ~1.3-1.5 KB (the peeled round, the two launch arms, the 16-arm base
 *   switch). Note the divergence pass's SETRPC is a B-type branch: a
 *   reconvergence target more than 4 KiB from its arming site cannot be encoded
 *   and GAS silently mis-relaxes it, so the launch arms are deliberately NOINLINE
 *   (they keep ~400 B out of kernel_main, which the MM_SIMT_STAGE build needs to
 *   stay inside the reach of its whole-walk region). tools/divergence_pass.py
 *   fails the build if a span ever exceeds it.
 *
 * WARP-SPECIALIZED SHAPE (MM_WARP_SPEC=1). The default kernel is DATA-parallel:
 * all 8 warps run the same program, each owning one 32x32 sub-tile, and the
 * writeback epilog therefore runs with the array IDLE (MM_SHADOW_EPILOG proved
 * a same-warp overlap unreachable — the TMEMRD readback interlocks against the
 * warp's own in-flight batch). MM_WARP_SPEC splits the warps by ROLE instead,
 * so the epilog of SM tile N-1 executes inside the array window of SM tile N:
 *
 *   - WARP 0, the STEERING warp, owns the WHOLE 64x128 SM tile. It issues every
 *     CPSHAPE/CPASYNC descriptor (A and B, both SMEM parities — the round-robin
 *     partition collapses into one warp), every TMEMZ/TMMA of the tile, and
 *     every CPWAIT/TWAIT. It never runs an epilog.
 *   - WARPS 1..7, the EPILOG FLEET, issue no tensor op at all. After each
 *     per-tile barrier they drain the OTHER TMEM parity — the tile the steering
 *     warp finished one iteration ago — via TMEMRD + raw int32 C stores.
 *
 * TMEM MAP (spec 7.1's 512-row TMEM as TWO SM-tile parities, not 8 warps x 2).
 * A 64x128 int32 SM tile is 64 rows x 4 column-blocks of 32 = 256 TMEM rows =
 * exactly one parity; parity p occupies rows 256p..256p+255. Within a parity
 * the 8 sub-tiles keep TODAY'S map — sub-tile s = m_band*4 + nb at rows
 * 32s..32s+31 — so the SMEM operand layout, the descriptors and the epilog body
 * are all reused byte-for-byte. Two addressing modes over that one map:
 *   - The steering warp latches the base ONCE PER TILE to 256p (the 16-arm
 *     literal switch mm_set_tmem_base_q at q = 8p) and then names every
 *     row-group with an ABSOLUTE in-parity literal: the (mrg, nb) row-group is
 *     literal 128*(mrg>>1) + 32*nb + 16*(mrg&1), i.e. R0(mrg) + 32*nb with
 *     R0 in {0, 16, 128, 144}. 16 literals cover the whole tile.
 *   - The fleet re-latches per 32-row SUB-TILE (q = 8p + s) and reuses the
 *     unchanged base-relative epilog body at literals 0..31. Cross-warp
 *     readback of rows another warp wrote is exactly the spec 2.5/7.1
 *     TWAIT -> BARRIER -> TMEMRD idiom.
 *
 * A-TILE-MAJOR ISSUE ORDER (a design REQUIREMENT, not a tuning choice). The
 * streamer's operand staging buffer holds ONE activation tile, so a TMMA whose
 * a_base equals the buffered one skips its A refetch (spec 4.6.1). Today's
 * 8-warp form reaches only ~58%: a warp's MM_TMMA8 batch is B-MAJOR (one A tile
 * feeding a LO/HI pair, then the next A tile), which floors reuse at 50%, and
 * the extra ~8% is luck in the cross-warp interleave. A single tensor issuer
 * makes the ordering ITS OWN: for each A tile (16 M-rows x 16 K) this kernel
 * issues the ops of ALL FOUR N-blocks back to back — 8 consecutive TMMAs with
 * an identical a_base — so reuse is a STRUCTURAL 7/8 = 87.5%. The loop nest is
 * mrg-outer (unrolled 4, because R0 must be a compile-time literal), k-tile
 * inner (a real loop, because kt4 only moves the two GPR operand cursors).
 *
 * SYNCHRONIZATION — ONE all-warp BARRIER per SM tile, no new hardware. The
 * steering warp's barrier sits at the BOTTOM of its tile body, the fleet's at
 * the TOP of its own, so barrier k separates "steering finished tile k" from
 * "fleet drains tile k". Between barrier k and barrier k+1 the steering warp
 * computes tile k+1 into parity (k+1)&1 while the fleet drains parity k&1.
 *   BARRIER-COUNT INVARIANT (deadlock-critical under spec 4.9). Both role
 *     bodies walk the SAME warp-uniform (m_row, n_col) nest and execute
 *     EXACTLY ONE __syncthreads() per iteration and NONE anywhere else — no
 *     prologue barrier, no tail barrier, no barrier inside any helper. Both
 *     therefore arrive N_tiles times. The steering warp then exits; the fleet's
 *     final epilog runs after the last barrier, so it needs no partner.
 *   RAW (steering's writes -> fleet's reads). The steering warp arrives at
 *     barrier k having issued NOTHING for tile k+1 (it cannot: tile k+1's
 *     parity is the one the fleet is reading until it arrives). There is
 *     therefore no newer prefix for a wait_group threshold to hold in flight,
 *     and the only threshold that proves tile k's writes retired is ZERO: the
 *     drain is a full gpu_twait(). This costs nothing here — TWAIT 0 idles the
 *     WARP while the array keeps draining the backlog, and the warp has no
 *     other work left (tile k+1's round-0 operands were already staged by the
 *     cross-tile CPASYNCs above it).
 *   WAR (fleet's reads -> steering's next writes). On release from barrier k
 *     the steering warp begins writing parity (k+1)&1 = the parity the fleet
 *     read for tile k-1. Every one of those TMEMRDs was ISSUED before the
 *     fleet arrived, and BARRIER gates issue (spec 4.9), so in issue order —
 *     which is the order the functional model applies TMEM effects — the reads
 *     all precede the writes. See the RTL obligation in spec 7.1: a TMEMRD
 *     reads TMEM in its execute stage, while a post-release TMEMZ must still
 *     traverse operand collect, the orchestrator FIFO and the array schedule
 *     before its write commits, so the hardware window is wide, not tight.
 *   ROUND-INTERNAL VISIBILITY NEEDS NO BARRIER — and the =1 path has none.
 *     The two per-round barriers of the data-parallel form exist only because
 *     staging and consumption are split across warps: BARRIER_vis promoted each
 *     warp's CPWAIT to "every warp's staging landed", BARRIER_drain promoted
 *     each warp's TWAIT to "every warp's batch retired". With ONE issuer both
 *     facts are already per-warp facts. The steering warp's own gpu_cp_wait()
 *     is the entire RAW story for staging (spec 2.7/5.7), and its own
 *     gpu_twait_group() is the entire WAR story for restaging: the round loop
 *     issues round r's 128 TMMAs and then waits for the counter to fall to 128,
 *     which by per-warp FIFO retirement order (spec 4.6.1) can only happen once
 *     EVERY op older than round r's batch has retired — i.e. rounds <= r-1 have
 *     stopped reading the SMEM parities round r+1 is about to overwrite. Both
 *     per-round barriers are compiled out.
 *
 * OUTSTANDING-COUNTER BUDGET. Concentrating a whole SM tile on one warp puts
 * 128 TMMAs per round plus 256 TMEMZ per tile on a single outstanding-tensor
 * counter. That counter is a uint8 (spec 8), but it CANNOT overflow: the
 * scheduler's tensor-FIFO occupancy gate (spec 4.3) blocks issue while
 * fifo_size + in_flight + 1 > tensor_fifo_depth, and the FIFO pops only at
 * completion, so the total in-flight count — which with a single issuer IS this
 * warp's counter — is hard-capped at tensor_fifo_depth (128 by default, and
 * SimConfig::validate() enforces <= 255). The observation-only
 * Stats::tensor_outstanding_peak reports the measured maximum. Zeroing is still
 * split LAZILY into two 128-row bands (sub-tiles 0-3 before the mrg 0/1 TMMAs,
 * 4-7 before the mrg 2/3 ones) rather than one 256-op burst at tile entry, so
 * the steering warp spends less of round 0 parked on that gate and reaches its
 * round-1 descriptors sooner. The total TMEMZ work is unchanged from the
 * data-parallel form (8 warps x 32 rows = the same 256 rows per SM tile).
 *
 * THE FUSED FLEET (MM_WARP_SPEC x MM_FUSE 1/2/3). The whole point of the shape
 * is to run the REQUANT/GELU/RESIDUAL epilog — not the raw int32 store — inside
 * the array window, so the fleet drives mm_epilog_fused unchanged: same
 * MMF_ONE row bodies, same per-column bias/M contract, same output bytes. Two
 * things differ from the data-parallel form, both because a fleet warp owns no
 * tensor op:
 *   - MM_EPILOG_DRAIN compiles out. A fleet warp's outstanding-tensor counter
 *     is provably zero; the per-tile BARRIER is the whole ordering story.
 *   - The epilog's opening per-column bias/M DRAM loads no longer ride that
 *     drain, so their miss sits at the head of the fleet's post-barrier work.
 *     PREFETCHING them one barrier early (touch the lines before arriving, let
 *     the fills run under the barrier wait) was implemented and MEASURED: it
 *     buys −0.04% (qkv) / −0.09% (proj) and COSTS +0.35% (fc1) / +0.10% (fc2)
 *     — a net loss, because the ~1..5k extra issued instructions are real while
 *     the latency they hide is not on the binding path (the fleet finishes well
 *     inside the array window; the residual tile-boundary cost is transport and
 *     MUL contention, not the fleet's own critical path). So the loads stay
 *     exactly where mm_epilog_fused already puts them.
 * The fleet's `ep_base` argument is arg2 in both forms: the raw C base when
 * !MM_FUSE, the param-block base when MM_FUSE (matmul_fused_params.h).
 *
 * COMPOSITION. MM_WARP_SPEC=1 is a distinct execution shape, not a modifier:
 * it requires num_warps == 8 (1 steering + 7 fleet, host-enforced) and is
 * mutually exclusive with MM_MT16, MM_SIMT_STAGE and MM_SHADOW_EPILOG (static
 * #error). It DOES compose with every MM_FUSE mode. At MM_WARP_SPEC=0 every
 * byte of the emitted .text is unchanged (CI-diffed against the twelve shipping
 * non-wspec variants). The one structural asymmetry to know about: 8 sub-tiles
 * over 7 fleet warps means warp 1 drains two and warps 2..7 one each, so the
 * fleet's critical path is 2 sub-tiles. Blending the steering warp into the
 * drain (8 shares over 8 warps) was measured and REJECTED — see the
 * ROLE-BLENDING note above mm_ws_steer.
 *
 * Host-side validation (matmul_shared_cc_bench.cpp) guarantees:
 *   num_warps in {1,2,3,4,8},  M % (32*m_bands) == 0,
 *   N % (32*n_blocks) == 0,  K % 64 == 0
 * (and, under --wspec, num_warps == 8 with the fixed 64x128 SM tile:
 *   M % 64 == 0, N % 128 == 0, K % 64 == 0).
 *
 * REGISTER DISCIPLINE. This kernel sits at RV32's allocatable-register budget;
 * every spilled uniform scatters across the 32 per-lane stacks (one write-
 * allocate line per lane) unless the spill-interleave pass coalesces it, so the
 * (m,n)-walk state is PINNED to callee-saved registers, the staging swizzles are
 * rematerialized per call rather than held live, and the K-strip round loop is
 * kept free of un-inlined calls. Build with REQUIRE_SPILL_INTERLEAVE (a bail
 * fails the build). MEASURED effect of the descriptor conversion (-O1, vs the
 * MM_SIMT_STAGE build): .text 4,856 -> 2,776 B (-43%; MM_MT16 4,240 -> 2,388),
 * spill-arena ops 38 -> 31 (MM_MT16 42 -> 29), REQUIRE_SPILL_INTERLEAVE clean in
 * both modes. Note the branchless min/max in the staging routines is load-
 * bearing for this: written as `nw < 4 ? .. : ..` the same code cost ~340 extra
 * issued instructions per run and 7 more spill-arena ops, because the divergence
 * pass must bracket every warp-id-derived branch it cannot prove uniform.
 * The cross-tile pipeline adds a handful of walk-entry spill
 * slots; most of them are lane-varying (not uniform), but that is harmless here
 * — the interleave arena coalesces uniform and lane-varying spills alike. The
 * round loop's TMMA/wait/barrier section is spill-free; the staging helper
 * reloads ~5 walk-invariant values from the arena per round (the SIMT build
 * does the same), each a single coalesced line for the whole warp rather than a
 * 32-line scatter, which is exactly what REQUIRE_SPILL_INTERLEAVE guarantees.
 * ============================================================================ */
#include "gpu.h"

/* ---- compile-time build modes (add_gpu_kernel DEFINES; default = classic) --
 * MM_FUSE selects the writeback epilog (tests/matmul_shared_cc/
 * matmul_fused_params.h holds the full contract + host-side param block):
 *   0 raw int32 C store (classic)     1 fused PLAIN requant -> int8
 *   2 fused GELU chain -> int8        3 fused requant + resid_add16 -> int16
 * In fused modes arg2 is the param-block base (not c_base) and arg3 packs
 * M | sA<<16 | sB<<24 so the shift amounts stay warp-uniform-provable.
 * MM_MT16 halves the per-warp sub-tile to 16(M)x32(N) (one M-row-group): the
 * SM tile becomes 16*m_bands x 128, M % (16*m_bands) == 0, hot staging paths
 * require num_warps >= 4 (host contract). Used for narrow-M shapes (the
 * last-token-only lm_head) where 64-row padding wastes the tensor array.
 * MM_SIMT_STAGE=1 restores the pre-copy-engine cooperative load+gpu_shst
 * staging (the A/B correctness oracle; see the SIMT-STAGING TOGGLE note in the
 * file header). It composes with every MM_FUSE mode and with MM_MT16.
 * MM_SHADOW_EPILOG=1 runs each SM tile's epilog in the SHADOW of the NEXT
 * tile's already-enqueued TMMAs, using the warp's SECOND TMEM accumulator
 * parity (see the SHADOWED EPILOG note in the file header). It composes with
 * every MM_FUSE mode, with MM_MT16 and with MM_SIMT_STAGE; at 0 the kernel is
 * byte-identical to the single-parity form.
 * MM_WARP_SPEC=1 selects the WARP-SPECIALIZED execution shape: warp 0 steers
 * the whole 64x128 SM tile (all descriptors, all TMEMZ/TMMA, all waits) while
 * warps 1..7 drain the previous TMEM parity's epilog inside the array window
 * (see the WARP-SPECIALIZED SHAPE note in the file header). It requires
 * num_warps == 8 and is mutually exclusive with the three toggles above; at 0
 * the kernel is byte-identical to the data-parallel form. */
#ifndef MM_FUSE
#define MM_FUSE 0
#endif
#ifndef MM_MT16
#define MM_MT16 0
#endif
#ifndef MM_SIMT_STAGE
#define MM_SIMT_STAGE 0
#endif
#ifndef MM_SHADOW_EPILOG
#define MM_SHADOW_EPILOG 0
#endif
#ifndef MM_WARP_SPEC
#define MM_WARP_SPEC 0
#endif
#if MM_WARP_SPEC && (MM_MT16 || MM_SIMT_STAGE || MM_SHADOW_EPILOG)
#error "MM_WARP_SPEC is a distinct execution shape: it composes with none of MM_MT16 / MM_SIMT_STAGE / MM_SHADOW_EPILOG"
#endif
#if MM_FUSE
#include "matmul_fused_params.h"
#endif

#define GPU_NOINLINE static __attribute__((noinline))

#if MM_SIMT_STAGE
/* ===========================================================================
 * SIMT STAGING PATH (MM_SIMT_STAGE=1) — the pre-copy-engine routines, kept
 * VERBATIM as the A/B correctness oracle for the descriptor path below. Every
 * destination byte the two paths write is identical (the copy engine's TILE
 * address function is this walk in closed form, spec 2.7.2), so a bit-exact
 * diff between the two builds is a direct check on the engine.
 * ========================================================================= */

/* Cooperative FULL-LINE A staging: stage one 64-row x 128-K super-strip (all
 * m_bands, both K-halves) into A-parity base `dst`; `kb` is the super-strip's
 * base K-column. Each pass reads one M-row's full 128 contiguous K-bytes (one
 * cache line, w_A = 1) with all 32 lanes (lane l -> K-cols 4l..4l+3) and folds
 * it into the tiled super-strip: band mb at mb*4096, M-row-group mrg at
 * mrg*2048, k-tile kt = l>>2 (= h*4 + kt4, so one pass spans a full 2,048-B
 * 8-tile group) at kt*256, element [i][kk] at the swizzled chunk of row i
 * (gpu_tile_swz), byte kk. Round 2j later reads k-tiles 0..3 (the low K-half),
 * round 2j+1 k-tiles 4..7. The swizzle puts the 8 tiles' row-i chunks on 8
 * DISTINCT bank quads (chunk low bits = (i&7)^kt), so the pass's 32 lanes
 * cover all 32 banks: staging degree 1 (was 8 pre-swizzle).
 *
 * HOT PATH (n_blocks == 4, num_warps 4 or 8): exactly 8 full-line passes/warp.
 * Warp `warp` owns the CONTIGUOUS super-strip rows [8*warp, 8*warp+8), a run
 * that stays inside ONE band, ONE M-row-group, and ONE 128-B tile half (mb,
 * mrg, i&8 constant), so the global source and the UNSWIZZLED dest cursor are
 * linear: g0/d0 are hoisted (one multiply for g0), and each pass advances g by
 * K (next M-row) and d by 16 B (next tile row) by CONSTANT increment — no
 * per-pass multiply or bit-slicing. The swizzle is applied at the store as
 * d ^ s with the per-lane constant s = (d>>4)&0x70 hoisted out of the loop (d
 * bits 10:8 = the lane's k-tile, constant across the run; the XOR touches only
 * row bits 6:4, which never carry within the run). The cursor-tie asm keeps
 * g/d one register apiece. General n_blocks<4 (num_warps 1/2/3, m_bands == 1,
 * 32 rows) uses the per-row stride partition. */
GPU_INLINE void mm_stage_a(uint32_t a_base, uint32_t m_row, uint32_t k,
                           uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t lane_g = l << 2;                     /* K-col 4l of the line */
    const uint32_t lane_d = ((l >> 2) << 8) +           /* k-tile kt = l>>2: 256 */
                            ((l & 3u) << 2);            /* word in tile row */
    if (nw >= 4u) {                         /* n_blocks == 4 */
#if MM_MT16
        /* 16-row bands: the super-strip is 16*m_bands rows (32 at nw=8, 16 at
         * nw=4), 4 contiguous rows per warp, mrg always 0. */
        const uint32_t row0 = warp << 2;    /* super-strip rows [4w, 4w+4) */
        uint32_t g = a_base + (m_row + row0) * k + kb + lane_g;
        uint32_t d = dst + ((warp >> 2) << 12) +        /* band mb: 4096 */
                     ((warp & 3u) << 6) + lane_d;       /* i0 = 4*(w&3): *16 */
        const uint32_t s = (d >> 4) & 0x70u;            /* tile swizzle key */
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 4u; ++j) {
            gpu_shst(gpu_load_u32(g), d ^ s, 0);
            g += k;
            d += 16u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#else
        const uint32_t row0 = warp << 3;    /* super-strip rows [8w, 8w+8) */
        uint32_t g = a_base + (m_row + row0) * k + kb + lane_g;
        uint32_t d = dst + ((warp >> 2) << 12) +        /* band mb: 4096 */
                     (((warp >> 1) & 1u) << 11) +       /* M-row-group mrg: 2048 */
                     ((warp & 1u) << 7) + lane_d;       /* i0 = 8*(w&1): *16 */
        const uint32_t s = (d >> 4) & 0x70u;            /* tile swizzle key */
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 8u; ++j) {
            gpu_shst(gpu_load_u32(g), d ^ s, 0);
            g += k;
            d += 16u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#endif
        return;
    }
    /* nw < 4u here (nw >= 4u returned above): m_bands == 1, 32 (16 at MM_MT16)
     * full-line rows; grow < 16 keeps mrg 0, so the layout terms degenerate. */
    for (uint32_t grow = warp; grow < (MM_MT16 ? 16u : 32u); grow += nw) {
        const uint32_t g = a_base + (m_row + grow) * k + kb + lane_g;
        const uint32_t d = dst + (((grow >> 4) & 1u) << 11) +
                           ((grow & 15u) << 4) + lane_d;
        gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
    }
}

/* Ragged-K tail: stage a HALF super-strip (64 K-columns = k-tiles 0..3) into
 * the low-K-half tile slots of A-parity base `dst`; `kb` is the strip's base
 * K-column. Used once per output tile when K % 128 == 64 (the trailing strip);
 * k-tiles 4..7 of that parity are never read. The destination layout is
 * identical to the k-tiles 0..3 mm_stage_a produces, so MM_TMMA8 reads it the
 * same way. This is the former half-line staging (16-lane 64-B half-line
 * passes). KNOWN LIMITATION: a half-line pass touches only 4 tiles (T=0..3)
 * at 2 rows each, and rows r/r+1 (r even) hit the SAME 4 bank quads under the
 * XOR swizzle ((r^T) and ((r+1)^T) span one quad 4-set), so the tail stages at
 * degree 2, not the full-line path's degree 1 (pre-swizzle it was degree 4).
 * See project-plans/neatly-banking-tanager.md Phase C. */
GPU_INLINE void mm_stage_a_half(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t lane_g = (l >> 4) * k + ((l & 15u) << 2);
    const uint32_t lane_d = (((l & 15u) >> 2) << 8) + ((l & 3u) << 2);
    const uint32_t lrow = l >> 4;
    if (nw >= 4u) {                         /* n_blocks == 4 */
#if MM_MT16
        /* 16-row bands (mrg always 0): warp stages rows [4q, 4q+4) of band mb
         * as 2 half-line passes x 2 lrow rows. */
        const uint32_t mb = warp >> 2;      /* band (0 or 1) */
        const uint32_t q = warp & 3u;       /* 0..3 within band */
        const uint32_t twok = k << 1;
        uint32_t g = a_base + (m_row + (mb << 4) + (q << 2)) * k + kb + lane_g;
        uint32_t d = dst + (mb << 12) + (((q << 2) + lrow) << 4) + lane_d;
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 2u; ++j) {
            gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
            g += twok;
            d += 32u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#else
        const uint32_t mb = warp >> 2;      /* band (0 or 1) */
        const uint32_t q = warp & 3u;       /* 0..3 within band */
        const uint32_t mrg = q >> 1;        /* M-row-group (0 or 1) */
        const uint32_t twok = k << 1;
        uint32_t g = a_base + (m_row + (mb << 5) + (q << 3)) * k + kb + lane_g;
        uint32_t d = dst + (mb << 12) + (mrg << 11) +
                     ((((q & 1u) << 3) + lrow) << 4) + lane_d;
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 4u; ++j) {
            gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
            g += twok;
            d += 32u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#endif
        return;
    }
    /* nw < 4u here (nw >= 4u returned above), so n_blocks == nw and
     * m_bands == 1: one 16-row-pair band (8 row-pairs at MM_MT16, whose
     * sr < 16 keeps the mrg term 0), 16 (8) A-passes. */
    const uint32_t total = MM_MT16 ? 8u : 16u;
    for (uint32_t ap = warp; ap < total; ap += nw) {
        const uint32_t mb = ap >> 4;
        const uint32_t rp = ap & 15u;
        const uint32_t sr = (rp << 1) + lrow;
        const uint32_t g = a_base + (m_row + (mb << 5) + (rp << 1)) * k + kb + lane_g;
        const uint32_t d = dst + (mb << 12) + ((sr >> 4) << 11) +
                           ((sr & 15u) << 4) + lane_d;
        gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
    }
}

/* Cooperative B staging: stage all n_blocks B strips of one round into B-parity
 * base `dst`. Tiles land grouped by k-tile: group kt at kt*2048, tile
 * (nb*2 + half) at (nb*2+half)*256 within the group, rows swizzled
 * (gpu_tile_swz) — so one pass's 8 destination tiles are the 8 slots of one
 * group and its row-k chunks land on 8 distinct bank quads: degree 1.
 *
 * HOT PATH (n_blocks == 4, num_warps 4 or 8) — LINE-ALIGNED + CONTIGUOUS. The
 * SM tile is N_t = 128 B wide = exactly one cache line, so warp `warp` owns the
 * CONTIGUOUS k-row block [warp*rpw, warp*rpw+rpw) (rpw = 64/num_warps = 8 or
 * 16), which stays inside ONE k-tile group (kr0>>4 constant). One pass per
 * k-row reads that k-row's full 128 contiguous N-bytes (lane l -> N-col
 * n_col+4l, w_B=1 — every DRAM line fully used) and scatters to the group's 8
 * tiles by lane (tile nb*2+half = l>>2). g0/d0 are hoisted; each pass advances
 * g by N (next k-row) and the UNSWIZZLED cursor d by 16 B (next tile row) by
 * CONSTANT increment — no per-pass multiply or bit-slicing; the swizzle is the
 * hoisted per-lane XOR key s at the store (d bits 10:8 = the lane's tile slot,
 * constant across the run). Staging per-n_block instead would fetch each line
 * four times at 25% use and the re-tile's AI gain evaporates. General
 * n_blocks<4 (num_warps 1/2/3): narrower-than-a-line tile, per-unit partition
 * (unit u -> strip k-rows 4u..4u+4), accepted higher waste at those counts. */
GPU_INLINE void mm_stage_b(uint32_t b_base, uint32_t n_col, uint32_t n,
                           uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    if (nw >= 4u) {                                 /* n_blocks == 4 */
        const uint32_t m_bands = nw >> 2;           /* nw/4 */
        const uint32_t rpw = 32u >> m_bands;        /* 16 (nw=4) or 8 (nw=8) */
        const uint32_t kr0 = warp * rpw;
        const uint32_t lane_d = ((l >> 2) << 8) +       /* tile nb*2+half: 256 */
                                ((l & 3u) << 2);        /* word in tile row */
        uint32_t g = b_base + (kb + kr0) * n + n_col + (l << 2);
        uint32_t d = dst + ((kr0 >> 4) << 11) +
                     ((kr0 & 15u) << 4) + lane_d;
        const uint32_t s = (d >> 4) & 0x70u;            /* tile swizzle key */
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t blk = rpw >> 2; blk != 0u; --blk) { /* rpw is 8 or 16 */
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
        }
        return;
    }
    const uint32_t n_blocks = nw;
    const uint32_t lane_g = (l >> 3) * n + ((l & 7u) << 2);
    const uint32_t lane_d = (((l & 7u) >> 2) << 8) + ((l >> 3) << 4) +
                            ((l & 3u) << 2);
    const uint32_t total = n_blocks << 4;
    for (uint32_t bu = warp; bu < total; bu += nw) {
        const uint32_t nb = bu >> 4;
        const uint32_t u = bu & 15u;
        const uint32_t g = b_base + (kb + (u << 2)) * n + n_col + (nb << 5) + lane_g;
        const uint32_t d = dst + ((u >> 2) << 11) + (nb << 9) +
                           ((u & 3u) << 6) + lane_d;
        gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
    }
}

/* Stage the A super-strip whose base K-column is `kb` into parity base `dst`,
 * picking the full-line (mm_stage_a) vs half-line (mm_stage_a_half) path by the
 * ONE half-line threshold: a strip is full iff it has >= 128 K-columns left
 * (k - kb >= 128), else it is the ragged 64-K tail. Every A-staging site funnels
 * through here so the threshold lives in exactly one place. */
GPU_INLINE void mm_stage_a_auto(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    if (k - kb >= 128u) {
        mm_stage_a(a_base, m_row, k, kb, dst);
    } else {
        mm_stage_a_half(a_base, m_row, k, kb, dst);
    }
}

/* SIMT stores complete in program order at issue, so the round's BARRIER_vis
 * alone establishes staging visibility — no per-warp completion wait. */
#define MM_STAGE_WAIT() do { } while (0)

#else   /* !MM_SIMT_STAGE */
/* ===========================================================================
 * COPY-ENGINE STAGING PATH (default) — spec 2.7 / 4.6.2. Both routines below
 * emit exactly one CPSHAPE plus a round-robin slice of CPASYNC descriptors;
 * they issue NO loads, NO SHSTs, and no address arithmetic beyond the two
 * cursors. See the file header (STAGING IS COPY-ENGINE DESCRIPTORS,
 * DESCRIPTOR DISTRIBUTION, RAGGED K-TAIL) for the derivation.
 * ========================================================================= */

/* Byte distance between consecutive A M-row-groups in a parity. Non-MT16 packs
 * two 16-row groups (mrg 0/1) per 4,096-B band, so consecutive groups are
 * 2,048 B apart across bands too; MM_MT16 uses one group per band, so they are
 * a whole band apart. In both cases group g holds global rows
 * [m_row + 16g, m_row + 16g + 16). */
#if MM_MT16
#define MM_A_GROUP_STRIDE 4096u
#else
#define MM_A_GROUP_STRIDE 2048u
#endif

/* Shape word with row_bytes left at 0, to be OR-ed with the runtime L. */
#define MM_TILE_R16 GPU_CP_SHAPE_PACK(16u, 0u, GPU_CP_MODE_TILE)

/* Cooperative A staging: enqueue this warp's share of the m_t/16 TILE
 * descriptors that fill one A super-strip at parity base `dst`, `kb` being the
 * strip's base K-column. L = 128 for a full super-strip; the ragged K%128==64
 * tail is the same descriptor with L = 64 (tile slots 0..3 = the low K-half),
 * so the ONE half-strip threshold still lives in exactly one place and the two
 * cases share a single code path. */
GPU_INLINE void mm_stage_a_auto(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    /* m_bands = max(nw>>2, 1), branchless: nw>>2 is 0 exactly when nw < 4. */
    const uint32_t m_bands = gpu_select(nw >> 2, nw >> 2, 1u);
    const uint32_t n_grp = MM_MT16 ? m_bands : (m_bands << 1);
    /* k and kb are multiples of 64, so (k-kb)>>7 is nonzero iff >= 128 K-cols
     * remain — a full super-strip. Branchless (gpu_select) so the divergence
     * pass sees no branch at all on this warp-uniform predicate. */
    const uint32_t row_bytes = gpu_select((k - kb) >> 7, 128u, 64u);
    gpu_cp_shape(k, MM_TILE_R16 | row_bytes);
    uint32_t g = a_base + (m_row + (warp << 4)) * k + kb;
    uint32_t d = dst + warp * MM_A_GROUP_STRIDE;
    for (uint32_t i = warp; i < n_grp; i += nw) {
        gpu_cp_async(g, d);
        g += (nw << 4) * k;
        d += nw * MM_A_GROUP_STRIDE;
    }
}

/* Cooperative B staging: enqueue this warp's share of the 4 TILE descriptors
 * that fill one round's 64 k-rows x N_t bytes at parity base `dst`, one per
 * 16-k-row k-tile group (group t at dst + t*2048). L = N_t = 32*n_blocks, so a
 * descriptor row is the k-row's full N_t contiguous bytes across all strips
 * (w_B = 1) and lands on tile slots 0..2*n_blocks-1 of the group. */
GPU_INLINE void mm_stage_b(uint32_t b_base, uint32_t n_col, uint32_t n,
                           uint32_t kb, uint32_t dst) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    /* n_blocks = min(nw, 4), branchless (same nw>>2 predicate). */
    const uint32_t n_blocks = gpu_select(nw >> 2, 4u, nw);
    gpu_cp_shape(n, MM_TILE_R16 | (n_blocks << 5));
    uint32_t g = b_base + (kb + (warp << 4)) * n + n_col;
    uint32_t d = dst + (warp << 11);
    for (uint32_t t = warp; t < 4u; t += nw) {
        gpu_cp_async(g, d);
        g += (nw << 4) * n;
        d += nw << 11;
    }
}

/* Engine copies are ASYNC: the round loop drains this warp's own descriptors
 * before the round's BARRIER_vis promotes them to all-warp visibility (spec
 * 5.7 copy-engine ordering contract, rule 1). A full drain is exactly right —
 * at this point the only outstanding copies are the ones staged for THIS round
 * (the previous round's were drained by the previous MM_STAGE_WAIT). */
#define MM_STAGE_WAIT() gpu_cp_wait()
#endif  /* MM_SIMT_STAGE */

/* Stage a tile's ROUND-0 operands: super-strip 0 (A) into parity base `a_dst`
 * and the round-0 B strips into parity base `b_dst`, at SM-tile origin
 * (m_row, n_col). Shared by tile 0's cold prologue and every later tile's
 * last-round cross-tile stage (identical shape, different bases/parities). */
GPU_INLINE void mm_stage_round0(uint32_t a_base, uint32_t b_base,
                                uint32_t m_row, uint32_t n_col,
                                uint32_t n, uint32_t k,
                                uint32_t a_dst, uint32_t b_dst) {
    mm_stage_a_auto(a_base, m_row, k, 0u, a_dst);
    mm_stage_b(b_base, n_col, n, 0u, b_dst);
}

/* Rows in ONE per-warp accumulator parity: the warp's sub-tile height in TMEM
 * rows (32, or 16 for the single-M-row-group MM_MT16 sub-tile). Under
 * MM_SHADOW_EPILOG the warp owns TWO such parities and the row literals below
 * are offset by +/- MM_PAR_ROWS to name the other one. */
#if MM_MT16
#define MM_PAR_ROWS 16
#else
#define MM_PAR_ROWS 32
#endif

/* The per-round TMMA batch a warp issues into the orchestrator FIFO: two
 * MM_TMMA8 invocations (row-groups 0 and 16) = 16 TMMAs (one invocation = 8 at
 * MM_MT16, whose sub-tile is a single row-group). It is exactly the
 * gpu_twait_group threshold in the round loop: waiting for the counter to fall
 * to MM_TMMA_BATCH retires everything the warp issued BEFORE this round's batch
 * (the prior round's 16 TMMAs, and — in the single-parity form — the 32
 * tile-start TMEMZs) while this round's 16 stay in flight. Tie any change to
 * the MM_TMMA8 count. */
#if MM_MT16
#define MM_TMMA_BATCH 8u
#else
#define MM_TMMA_BATCH 16u
#endif

/* Cross-tile SMEM-parity continuity phase (bit 13 of a_off/b_off): the parity
 * the NEXT tile's round-0 staging must land in so it never clobbers a parity
 * an in-flight batch is still reading (S = strips = ceil(k/128), R = rounds =
 * k/64). ONE definition shared by the data-parallel walk and mm_ws_steer — a
 * macro, not an inline, so both expansions are textually identical and the
 * =0 builds' -O1 byte-identity cannot be perturbed (the egret MM_STAGE_ROUND
 * lesson). */
#define MM_CONTINUITY_PHASE_A(k) ((((k) + 127u) >> 7) & 1u) << 13  /* (S&1)<<13 */
#define MM_CONTINUITY_PHASE_B(k) (((k) >> 6) & 1u) << 13           /* (R&1)<<13 */

/* Zero one parity's TMEM rows, and read+store all of them back out. Manually
 * unrolled (NOT a C for-loop over the row offset): `row` must be a literal at
 * each gpu_tmemz/gpu_tmemrd site (gpu.h hardware-truth 4). The per-warp base
 * offset lives in the TMEM base register, so the literals here are just
 * OFF+0..OFF+31 with OFF = 0 for the base-relative parity the epilog reads and
 * OFF = +/-MM_PAR_ROWS for the other one (MM_SHADOW_EPILOG; the negative form
 * resolves through the spec 7.1 wrap-once rule, `(base + imm12) & 0xFFF`). */
#define MM_TMEMZ_LO16(OFF) do {                                               \
    gpu_tmemz((OFF)+0);  gpu_tmemz((OFF)+1);                                  \
    gpu_tmemz((OFF)+2);  gpu_tmemz((OFF)+3);                                  \
    gpu_tmemz((OFF)+4);  gpu_tmemz((OFF)+5);                                  \
    gpu_tmemz((OFF)+6);  gpu_tmemz((OFF)+7);                                  \
    gpu_tmemz((OFF)+8);  gpu_tmemz((OFF)+9);                                  \
    gpu_tmemz((OFF)+10); gpu_tmemz((OFF)+11);                                 \
    gpu_tmemz((OFF)+12); gpu_tmemz((OFF)+13);                                 \
    gpu_tmemz((OFF)+14); gpu_tmemz((OFF)+15);                                 \
} while (0)
#if MM_MT16
#define MM_TMEMZ_ALL32(OFF) MM_TMEMZ_LO16(OFF)
#else
#define MM_TMEMZ_ALL32(OFF) do {                                              \
    MM_TMEMZ_LO16(OFF);                                                       \
    gpu_tmemz((OFF)+16); gpu_tmemz((OFF)+17);                                 \
    gpu_tmemz((OFF)+18); gpu_tmemz((OFF)+19);                                 \
    gpu_tmemz((OFF)+20); gpu_tmemz((OFF)+21);                                 \
    gpu_tmemz((OFF)+22); gpu_tmemz((OFF)+23);                                 \
    gpu_tmemz((OFF)+24); gpu_tmemz((OFF)+25);                                 \
    gpu_tmemz((OFF)+26); gpu_tmemz((OFF)+27);                                 \
    gpu_tmemz((OFF)+28); gpu_tmemz((OFF)+29);                                 \
    gpu_tmemz((OFF)+30); gpu_tmemz((OFF)+31);                                 \
} while (0)
#endif

/* SOFTWARE READBACK DRAIN (gpu.h hardware-truth 3a). The round loop exits on
 * its partial gpu_twait_group(MM_TMMA_BATCH), so the LAST round's batch of
 * MM_TMMA_BATCH TMMAs is still in flight when an epilog starts; reading a TMEM
 * row one of them has not yet retired is UNPREDICTABLE. ONE drain covers the
 * whole 32-row (16 at MM_MT16) readback sequence. Placed as LATE as possible —
 * after each epilog's address setup and per-column bias/M loads, immediately
 * before its first TMEMRD — so that setup issues in the shadow of the drain
 * instead of behind it (measured: draining at the call site instead costs
 * ~18 cycles per epilog site).
 *
 * Under MM_SHADOW_EPILOG the drain is the WAIT-GROUP form, not a full drain:
 * the caller has already enqueued the NEXT SM tile's MM_SHADOW_GROUP ops
 * (MM_PAR_ROWS TMEMZ + MM_TMMA_BATCH TMMAs, all into the OTHER parity), so
 * "outstanding <= MM_SHADOW_GROUP" is exactly "every op of the tile being read
 * has retired" by per-warp FIFO program order (spec 4.6.1) — while the array
 * keeps streaming the next tile. On the FINAL tile nothing new is enqueued, so
 * the caller issues a full gpu_twait() before the call and this threshold is
 * trivially already met. */
/* Under MM_WARP_SPEC the epilog is the FLEET's, and a fleet warp issues no
 * TMMA/TMEMZ/TMEMLD at all: its own outstanding-tensor counter is provably
 * zero, so the drain is a no-op and compiles out. The ordering against the
 * STEERING warp's writes is the per-tile BARRIER (spec 2.5/7.1's cross-warp
 * TWAIT -> BARRIER -> TMEMRD idiom), not a per-warp wait. */
#if MM_WARP_SPEC
#define MM_EPILOG_DRAIN() do { } while (0)
#elif MM_SHADOW_EPILOG
#define MM_SHADOW_GROUP (MM_TMMA_BATCH + MM_PAR_ROWS)
#define MM_EPILOG_DRAIN() gpu_twait_group(MM_SHADOW_GROUP)
#else
#define MM_EPILOG_DRAIN() gpu_twait()
#endif

#define MM_EPILOG_ONE(ROW, C_PTR, C_STRIDE)                                   \
    gpu_store_u32((C_PTR), gpu_tmemrd(ROW)); (C_PTR) += (C_STRIDE)
#define MM_EPILOG_LO16(C_PTR, C_STRIDE) do {                                  \
    MM_EPILOG_ONE(0,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(1,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(2,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(3,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(4,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(5,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(6,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(7,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(8,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(9,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(10, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(11, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(12, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(13, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(14, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(15, (C_PTR), (C_STRIDE)); \
} while (0)
#if MM_MT16
#define MM_EPILOG_ALL32(C_PTR, C_STRIDE) MM_EPILOG_LO16((C_PTR), (C_STRIDE))
#else
#define MM_EPILOG_ALL32(C_PTR, C_STRIDE) do {                                 \
    MM_EPILOG_LO16((C_PTR), (C_STRIDE));                                      \
    MM_EPILOG_ONE(16, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(17, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(18, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(19, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(20, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(21, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(22, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(23, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(24, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(25, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(26, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(27, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(28, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(29, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(30, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(31, (C_PTR), (C_STRIDE)); \
} while (0)
#endif

/* mm_tmemz is inlined (NO register operands — 32 immediate TMEMZ — so a call
 * boundary would only force the per-tile loop invariants to be saved/restored
 * across it for zero benefit). mm_epilog stays a NOINLINE call: its c_ptr walk
 * over 32 TMEMRD+store pairs is a real live-set, and allocating it independently
 * of kernel_main keeps it from perturbing the pinned (m,n)-walk state (measured:
 * inlining it raised the spill count and DRAM traffic). */
GPU_INLINE void mm_tmemz(void) { MM_TMEMZ_ALL32(0); }
#if MM_SHADOW_EPILOG || MM_WARP_SPEC
/* Set the issuing warp's TMEM base to accumulator slot `q` = 2*warp + parity,
 * i.e. row MM_PAR_ROWS*q — the set-once idiom (spec 9.1) generalized to the
 * TWO parities per warp the 512-row TMEM affords (spec 7.1). gpu_set_tmem_base
 * needs a compile-time literal, hence the 16 literal arms; NOINLINE so the
 * arms exist ONCE for both call sites (kernel entry and the per-tile parity
 * flip). At 8 warps the top slot is q=15 -> base 480, rows 480..511 (240..255
 * at MM_MT16) — exactly the physical TMEM.
 *
 * MM_WARP_SPEC reuses the SAME 16 arms with a different reading of `q`: the
 * 512-row TMEM is two 256-row SM-TILE parities rather than 8 warps x 2, so
 * q = 8*parity + sub_tile selects the 32-row sub-tile the fleet drains, and
 * q = 8*parity (sub_tile 0) is the parity base the steering warp names its
 * absolute in-parity row literals against. Both readings land on base 32*q. */
GPU_NOINLINE void mm_set_tmem_base_q(uint32_t q) {
    switch (q) {
        case 0:  gpu_set_tmem_base(MM_PAR_ROWS * 0);  break;
        case 1:  gpu_set_tmem_base(MM_PAR_ROWS * 1);  break;
        case 2:  gpu_set_tmem_base(MM_PAR_ROWS * 2);  break;
        case 3:  gpu_set_tmem_base(MM_PAR_ROWS * 3);  break;
        case 4:  gpu_set_tmem_base(MM_PAR_ROWS * 4);  break;
        case 5:  gpu_set_tmem_base(MM_PAR_ROWS * 5);  break;
        case 6:  gpu_set_tmem_base(MM_PAR_ROWS * 6);  break;
        case 7:  gpu_set_tmem_base(MM_PAR_ROWS * 7);  break;
        case 8:  gpu_set_tmem_base(MM_PAR_ROWS * 8);  break;
        case 9:  gpu_set_tmem_base(MM_PAR_ROWS * 9);  break;
        case 10: gpu_set_tmem_base(MM_PAR_ROWS * 10); break;
        case 11: gpu_set_tmem_base(MM_PAR_ROWS * 11); break;
        case 12: gpu_set_tmem_base(MM_PAR_ROWS * 12); break;
        case 13: gpu_set_tmem_base(MM_PAR_ROWS * 13); break;
        case 14: gpu_set_tmem_base(MM_PAR_ROWS * 14); break;
        case 15: gpu_set_tmem_base(MM_PAR_ROWS * 15); break;
        default: break;
    }
}
#endif
#if !MM_FUSE
GPU_NOINLINE void mm_epilog(uint32_t c_ptr, uint32_t c_row_stride) {
    MM_EPILOG_DRAIN();
    MM_EPILOG_ALL32(c_ptr, c_row_stride);
}
#else
/* ---- FUSED writeback epilogs (MM_FUSE modes; matmul_fused_params.h) --------
 * The requant/GELU/residual math is applied per TMEMRD row readback in a
 * NOINLINE epilog so none of its state is live across the K-round loop (the
 * same isolation rationale as mm_epilog). The per-element core is itself a
 * NOINLINE helper: the unrolled row sites stay small (TMEMRD + bias add +
 * call + store) and the IMEM cost of the 64-bit multiply/shift/saturate chain
 * is paid once, not 32 times. The math is copied VERBATIM from
 * requant_epilog_kernel.c / resid_add16_kernel.c so the fused output is
 * bit-identical to the standalone-launch composition. Shift amounts arrive
 * via the packed arg3 (warp-uniform), so the 64-bit variable-shift lowering's
 * internal branches prune; per-column bias/M are per-LANE data loaded once
 * per output tile (amortized over the sub-tile's rows). */
/* mulh via inline asm: at -O1 GCC lowers (int64)i32*(int64)i32 as a FULL
 * 64x64 DImode multiply (4 MUL-unit ops) instead of the widening mul+mulh
 * pair — on the single-slot 4-lane multiply unit (8-cycle occupancy per op)
 * that doubles the epilog's MUL pressure. Forcing the high word through mulh
 * pins every 64-bit product to exactly 2 MUL ops. */
static inline int32_t mmf_mulh32(int32_t x, int32_t y) {
    int32_t r;
    __asm__("mulh %0, %1, %2" : "=r"(r) : "r"(x), "r"(y));
    return r;
}

/* (int32)((x*y + (1<<(k-1))) >> k) on the widened 64-bit product — bit-
 * identical to gpt2_model.py sra_round, BRANCH-FREE (the generic int64
 * variable-shift lowering emits k>=32 branches the divergence pass would have
 * to instrument inside a NOINLINE callee), and SPECIALIZED by the shift's
 * compile-time-known side of 32 (the matmul_fused_params.h per-mode contract;
 * host-asserted in run_block). Two variants:
 *
 *   _hi: k in [33,63]. The rounding constant 2^(k-1) and the kept result
 *        bits live entirely in the HIGH product word: the low word can
 *        neither carry nor contribute a kept bit, so the low multiply is
 *        skipped outright — mulh + add + sra, ~4 ops.
 *   _lo: k in [1,31]. Classic two-word funnel: round in the low word,
 *        carry-propagate, (lo>>k)|(hi<<(32-k)), ~9 ops.
 *
 * All shift amounts are 32-bit with values in [0,31] — no branches. */
static inline int32_t mmf_mul_sra_round_hi(int32_t x, int32_t y, uint32_t k) {
    const int32_t hi = mmf_mulh32(x, y);
    return (hi + (int32_t)(1u << (k - 33u))) >> (k - 32u);
}
static inline int32_t mmf_mul_sra_round_lo(int32_t x, int32_t y, uint32_t k) {
    const uint32_t lo = (uint32_t)x * (uint32_t)y;
    const int32_t hi = mmf_mulh32(x, y);
    const uint32_t rnd = 1u << (k - 1u);
    const uint32_t lo2 = lo + rnd;
    const int32_t hi2 = hi + (int32_t)(lo2 < lo);
    return (int32_t)((lo2 >> k) | ((uint32_t)hi2 << (32u - k)));
}
static inline int32_t mmf_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t mmf_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t mmf_sat8(int32_t v) {
    return mmf_smax(mmf_smin(v, MMF_SAT8), -MMF_SAT8);
}

#if MM_FUSE == 1
GPU_NOINLINE int32_t mmf_rq8(int32_t a, int32_t mcol, uint32_t sa) {
    return mmf_sat8(mmf_mul_sra_round_hi(a, mcol, sa));
}
#elif MM_FUSE == 2
GPU_NOINLINE int32_t mmf_gelu8(int32_t a, int32_t mcol, int32_t gm,
                               uint32_t s1, uint32_t s2) {
    /* pre-GELU requant to Q4.11 (per-column M, shared s1). */
    const int32_t x411 = mmf_mul_sra_round_lo(a, mcol, s1);
    const int32_t xclip =
        mmf_smin(mmf_smax(x411, MMF_GELU_CLIP_LO), MMF_GELU_CLIP_HI);
    const int32_t gel = (int32_t)gpu_gelu((uint32_t)xclip);
    /* Branchless |x|>=16 passthrough via sign-shift AND masks (the 2b lesson:
     * a zero-arm gpu_select re-branchifies). */
    const int32_t hi_mask = ~((x411 - MMF_GELU_BOUND) >> 31);
    const int32_t lo_mask = (x411 + (MMF_GELU_BOUND - 1)) >> 31;
    const int32_t gout = (x411 & hi_mask) | (gel & ~(hi_mask | lo_mask));
    return mmf_sat8(mmf_mul_sra_round_hi(gout, gm, s2));
}
#elif MM_FUSE == 3
static inline int32_t mmf_sat16(int32_t v) {
    return mmf_smax(mmf_smin(v, MMF_SAT16), -MMF_SAT16);
}
GPU_NOINLINE int32_t mmf_resid16(int32_t a, int32_t mcol, uint32_t sa,
                                 int32_t h, int32_t m16h, int32_t m16a,
                                 uint32_t sb) {
    const int32_t y8 = mmf_sat8(mmf_mul_sra_round_hi(a, mcol, sa));
    const int32_t acc = mmf_mul_sra_round_lo(h, m16h, sb) +
                        mmf_mul_sra_round_lo(y8, m16a, sb);
    return mmf_sat16(acc);
}
#endif

/* Fused epilog for the warp's sub-tile: (row0, col0) is the sub-tile origin in
 * the output, n the row stride. Opens its per-column bias/M loads FIRST, then
 * MM_EPILOG_DRAIN()s the warp's last TMMA batch just before the first TMEMRD,
 * so those DRAM loads ride the drain window. Under MM_WARP_SPEC the drain
 * compiles out (a fleet warp has nothing outstanding); the loads stay here
 * anyway — see the fused-fleet note in the file header for the measurement
 * that rejected prefetching them across the per-tile barrier. */
GPU_NOINLINE void mm_epilog_fused(uint32_t params, uint32_t row0, uint32_t col0,
                                  uint32_t n, uint32_t m_pack) {
    const uint32_t sa = (m_pack >> MMF_SHIFT_A_LSB) & MMF_SHIFT_MASK;
    const uint32_t sb = m_pack >> MMF_SHIFT_B_LSB;
    const uint32_t col = col0 + gpu_lane_id();
    const uint32_t y_base = gpu_load_u32(params + MMF_PARAM_Y);
    const int32_t bias =
        (int32_t)gpu_load_u32(gpu_load_u32(params + MMF_PARAM_BIAS) + col * 4u);
    const int32_t mcol =
        (int32_t)gpu_load_u32(gpu_load_u32(params + MMF_PARAM_M) + col * 4u);
#if MM_FUSE == 1
    (void)sb;
    uint32_t y_ptr = y_base + row0 * n + col;
    const uint32_t stride = n;
#define MMF_ONE(R) do {                                                       \
    const int32_t a_ = (int32_t)gpu_tmemrd(R) + bias;                          \
    *(volatile int8_t*)(uintptr_t)y_ptr = (int8_t)mmf_rq8(a_, mcol, sa);       \
    y_ptr += stride;                                                           \
} while (0)
#elif MM_FUSE == 2
    const int32_t gm =
        (int32_t)gpu_load_u32(gpu_load_u32(params + MMF_PARAM_GM) + col * 4u);
    uint32_t y_ptr = y_base + row0 * n + col;
    const uint32_t stride = n;
#define MMF_ONE(R) do {                                                       \
    const int32_t a_ = (int32_t)gpu_tmemrd(R) + bias;                          \
    *(volatile int8_t*)(uintptr_t)y_ptr =                                      \
        (int8_t)mmf_gelu8(a_, mcol, gm, sa, sb);                               \
    y_ptr += stride;                                                           \
} while (0)
#elif MM_FUSE == 3
    const uint32_t h_base = gpu_load_u32(params + MMF_PARAM_H);
    const int32_t m16h = (int32_t)gpu_load_u32(params + MMF_PARAM_M16H);
    const int32_t m16a = (int32_t)gpu_load_u32(params + MMF_PARAM_M16A);
    uint32_t h_ptr = h_base + (row0 * n + col) * 2u;
    uint32_t y_ptr = y_base + (row0 * n + col) * 2u;
    const uint32_t stride = n * 2u;
#define MMF_ONE(R) do {                                                       \
    const int32_t a_ = (int32_t)gpu_tmemrd(R) + bias;                          \
    const int32_t h_ = *(volatile int16_t*)(uintptr_t)h_ptr;                   \
    *(volatile int16_t*)(uintptr_t)y_ptr =                                     \
        (int16_t)mmf_resid16(a_, mcol, sa, h_, m16h, m16a, sb);                \
    h_ptr += stride;                                                           \
    y_ptr += stride;                                                           \
} while (0)
#endif
    MM_EPILOG_DRAIN();
    MMF_ONE(0);  MMF_ONE(1);  MMF_ONE(2);  MMF_ONE(3);
    MMF_ONE(4);  MMF_ONE(5);  MMF_ONE(6);  MMF_ONE(7);
    MMF_ONE(8);  MMF_ONE(9);  MMF_ONE(10); MMF_ONE(11);
    MMF_ONE(12); MMF_ONE(13); MMF_ONE(14); MMF_ONE(15);
#if !MM_MT16
    MMF_ONE(16); MMF_ONE(17); MMF_ONE(18); MMF_ONE(19);
    MMF_ONE(20); MMF_ONE(21); MMF_ONE(22); MMF_ONE(23);
    MMF_ONE(24); MMF_ONE(25); MMF_ONE(26); MMF_ONE(27);
    MMF_ONE(28); MMF_ONE(29); MMF_ONE(30); MMF_ONE(31);
#endif
#undef MMF_ONE
}
#endif  /* MM_FUSE */

/* One M-row-group's k-tiles for the warp's sub-tile: 4 k-tiles, LO/HI per tile
 * (8 TMMAs). A tile kt4 at A_BUF + kt4*256 (A_BUF carries the K-half term, so
 * the 4 tiles are group slots h*4+kt4); B tiles of k-tile kt at
 * B_BUF + kt*2048 (LO, group slot nb*2) and +256 (HI, slot nb*2+1). TROW is
 * the base-relative row of the row-group (0 or 16). A warp's TMMAs reading its
 * own just-staged tiles rely on same-warp issue order. */
#define MM_TMMA8(A_BUF, B_BUF, TROW) do {                                     \
    gpu_tmma_lo((A_BUF),        (B_BUF),          (TROW));                     \
    gpu_tmma_hi((A_BUF),        (B_BUF) + 256u,   (TROW));                     \
    gpu_tmma_lo((A_BUF) + 256u, (B_BUF) + 2048u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 256u, (B_BUF) + 2304u,  (TROW));                     \
    gpu_tmma_lo((A_BUF) + 512u, (B_BUF) + 4096u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 512u, (B_BUF) + 4352u,  (TROW));                     \
    gpu_tmma_lo((A_BUF) + 768u, (B_BUF) + 6144u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 768u, (B_BUF) + 6400u,  (TROW));                     \
} while (0)

/* One round's whole MM_TMMA_BATCH: the sub-tile's M-row-groups (two at
 * 32 rows, one at MM_MT16) read from A super-strip halves 2,048 B apart.
 * ROFF is the parity offset added to every base-relative row literal — 0 for
 * the parity the TMEM base register currently names, +/-MM_PAR_ROWS for the
 * warp's other parity (MM_SHADOW_EPILOG). */
#if MM_MT16
#define MM_ISSUE_BATCH(A_CUR, B_CUR, ROFF) MM_TMMA8((A_CUR), (B_CUR), (ROFF))
#else
#define MM_ISSUE_BATCH(A_CUR, B_CUR, ROFF) do {                               \
    MM_TMMA8((A_CUR),         (B_CUR), (ROFF));                               \
    MM_TMMA8((A_CUR) + 2048u, (B_CUR), (ROFF) + 16);                          \
} while (0)
#endif

#if MM_SHADOW_EPILOG
/* SHADOW LAUNCH: enqueue the NEXT SM tile's accumulator zeroing and its
 * round-0 TMMA batch into the warp's OTHER parity (row offset ROFF), leaving
 * exactly MM_SHADOW_GROUP ops in flight ahead of the current tile's epilog.
 * TMEMZ FIRST is load-bearing: the orchestrator retires a warp's TMEM writes
 * in issue order (spec 4.6.1), so the zeroing is guaranteed to land before the
 * TMMAs that accumulate onto it — no barrier, no wait.
 *
 * The two parity arms are NOINLINE and BRANCH-FREE. Out-of-lining keeps ~400 B
 * of immediate-only TMEM ops out of kernel_main, which matters: the divergence
 * pass's SETRPC is a B-type branch, so a reconvergence target more than 4 KiB
 * from its arming site cannot be encoded, and kernel_main's outer walk sits
 * inside one such region in the MM_SIMT_STAGE build (see the SHADOWED EPILOG
 * note in the file header). Branch-free matters because a callee reached with
 * an RPC already armed must not consume it. */
#define MM_SHADOW_LAUNCH_BODY(A_CUR, B_CUR, ROFF) do {                        \
    MM_TMEMZ_ALL32(ROFF);                                                     \
    MM_ISSUE_BATCH((A_CUR), (B_CUR), (ROFF));                                 \
} while (0)
GPU_NOINLINE void mm_shadow_launch_hi(uint32_t a_cur, uint32_t b_cur) {
    MM_SHADOW_LAUNCH_BODY(a_cur, b_cur, MM_PAR_ROWS);
}
GPU_NOINLINE void mm_shadow_launch_lo(uint32_t a_cur, uint32_t b_cur) {
    MM_SHADOW_LAUNCH_BODY(a_cur, b_cur, -MM_PAR_ROWS);
}

/* Stage the operands round KN of THIS tile needs: its B strips into the other
 * B parity every round, plus -- when KN opens the second half of a super-strip
 * pair, so a NEW 128-K super-strip comes due two rounds out -- that super-strip
 * into the other A parity (full line, or the L=64 ragged tail). KN is the base
 * K-column of the round being staged; the caller has just passed the drain
 * barrier that frees the parities written here. Names the enclosing scope's
 * walk state directly (a macro, not a helper, so nothing is forced live across
 * a call boundary in the round loop). */
#define MM_STAGE_ROUND(KN) do {                                               \
    mm_stage_b(b_base, n_col, n, (KN),                                        \
               16384u + ((b_off & 8192u) ^ (((KN) & 64u) << 7)));             \
    if (((KN) & 64u) != 0u) {                                                 \
        const uint32_t s_ = (KN) + 64u;                                       \
        if (s_ < k) {                                                         \
            mm_stage_a_auto(a_base, m_row, k, s_,                             \
                            (a_off & 8192u) ^ ((s_ & 128u) << 6));            \
        }                                                                     \
    }                                                                         \
} while (0)
#endif  /* MM_SHADOW_EPILOG */

#if MM_WARP_SPEC
/* ===========================================================================
 * WARP-SPECIALIZED SHAPE (MM_WARP_SPEC=1) — warp 0 steers, warps 1..7 drain.
 * The full derivation, the barrier-count invariant and the RAW/WAR proofs are
 * in the WARP-SPECIALIZED SHAPE note in the file header; the comments below
 * only annotate the code that implements them.
 * ========================================================================= */

/* Fixed SM-tile geometry: MM_WARP_SPEC always owns the whole recommended
 * 64x128 tile (spec 9.1) regardless of how the warps are counted, because the
 * warps no longer form an output grid. */
#define MM_WS_TILE_M 64u
#define MM_WS_TILE_N 128u
/* TMMAs one round issues for the whole SM tile: 4 A-row-groups x 4 k-tiles x
 * 4 N-blocks x LO/HI. It is EXACTLY the round loop's gpu_twait_group threshold
 * — see the WAR argument in the file header. Tie any change to MM_WS_ATILE. */
#define MM_WS_ROUND_OPS 128

/* Steering-warp A staging: enqueue ALL FOUR TILE descriptors of one A
 * super-strip (one per 16-row M-row-group, MM_A_GROUP_STRIDE apart). Same
 * descriptor shape as the cooperative mm_stage_a_auto — L = 128 for a full
 * super-strip, L = 64 for the ragged K%128==64 tail — with the round-robin
 * stride collapsed away because there is only one issuer. NOINLINE and
 * UNROLLED: at two call sites per tile the call is free, one copy of the body
 * is ~750 B smaller than four inlined ones, and dropping the counter loop
 * removes a branch the divergence pass cannot prove uniform (its bound is
 * reloaded from the spill arena, and every load is a taint source). */
GPU_NOINLINE void mm_ws_stage_a(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t row_bytes = gpu_select((k - kb) >> 7, 128u, 64u);
    const uint32_t g_step = k << 4;                 /* 16 M-rows */
    gpu_cp_shape(k, MM_TILE_R16 | row_bytes);
    uint32_t g = a_base + m_row * k + kb;
    uint32_t d = dst;
    gpu_cp_async(g, d);
    gpu_cp_async(g + g_step, d + MM_A_GROUP_STRIDE);
    gpu_cp_async(g + 2u * g_step, d + 2u * MM_A_GROUP_STRIDE);
    gpu_cp_async(g + 3u * g_step, d + 3u * MM_A_GROUP_STRIDE);
}

/* Steering-warp B staging: all four TILE descriptors of one round (one per
 * 16-k-row group, 2,048 B apart), L = N_t = 128. NOINLINE + unrolled for the
 * same reasons as mm_ws_stage_a. */
GPU_NOINLINE void mm_ws_stage_b(uint32_t b_base, uint32_t n_col, uint32_t n,
                                uint32_t kb, uint32_t dst) {
    const uint32_t g_step = n << 4;                 /* 16 k-rows */
    gpu_cp_shape(n, MM_TILE_R16 | MM_WS_TILE_N);
    const uint32_t g = b_base + kb * n + n_col;
    gpu_cp_async(g, dst);
    gpu_cp_async(g + g_step, dst + 2048u);
    gpu_cp_async(g + 2u * g_step, dst + 4096u);
    gpu_cp_async(g + 3u * g_step, dst + 6144u);
}

/* Round-0 operands of the SM tile at (m_row, n_col): super-strip 0 and the
 * round-0 B strips. Shared by tile 0's cold prologue and every later tile's
 * last-round cross-tile stage, exactly as mm_stage_round0 is in the
 * data-parallel walk. */
GPU_INLINE void mm_ws_stage_round0(uint32_t a_base, uint32_t b_base,
                                   uint32_t m_row, uint32_t n_col,
                                   uint32_t n, uint32_t k,
                                   uint32_t a_dst, uint32_t b_dst) {
    mm_ws_stage_a(a_base, m_row, k, 0u, a_dst);
    mm_ws_stage_b(b_base, n_col, n, 0u, b_dst);
}

/* Zero one 32-row sub-tile at the currently latched base. NOINLINE so the 32
 * immediate TMEMZs exist once for all eight sub-tiles of both parities. */
GPU_NOINLINE void mm_ws_tmemz32(void) { MM_TMEMZ_ALL32(0); }

/* LAZY ZEROING, one 128-row M-BAND at a time: zero the four consecutive 32-row
 * sub-tiles starting at slot `q0` (= 8*parity + 4*band), then put the base back
 * on that parity's 256*parity — which `q0 & 8` names for either band — so the
 * TMMA stream keeps naming absolute in-parity literals. The zeroing of a band
 * is issued immediately before the TMMAs of the M-rows it covers; the
 * orchestrator retires a warp's TMEM writes in issue order (spec 4.6.1), so
 * program order alone orders it ahead of the accumulation and neither a wait
 * nor a barrier is needed.
 *
 * WHY LAZY, GIVEN THE COUNTER CANNOT OVERFLOW. The tile's 256 TMEMZ are the
 * steering warp's tile-start RAMP, and the barrier that starts it also
 * releases the epilog fleet into its C-store burst, so warp 0 is competing for
 * issue slots exactly then. Front-loading all 256 leaves the array with
 * nothing but 1-cycle TMEMZs to chew on through that window; splitting at the
 * band boundary gets 64 TMMAs (1,024 array cycles of backlog) in first and
 * runs the second band's zeroing in their shadow. MEASURED at the fc1 shape:
 * 256-up-front costs +16k cycles (644,600) against this form's 628,348.
 * Zeroing at the finer A-row-group granularity (64 rows, four chunks) was also
 * measured and is a wash — inside the ~0.5% register-allocation noise — so the
 * coarser, smaller-.text form ships. */
GPU_NOINLINE void mm_ws_zero_band(uint32_t q0) {
    mm_set_tmem_base_q(q0);      mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 + 1u); mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 + 2u); mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 + 3u); mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 & 8u);
}

/* ONE A TILE, ALL FOUR N-BLOCKS — the A-tile-major unit (see the file header).
 * A is the rs1 operand of every TMMA here, so all eight ops share one a_base
 * and the streamer's single-entry activation buffer hits on seven of them.
 * B_ADDR is the k-tile group's base for N-block 0; block nb sits 512 B further
 * on (its LO tile) with the HI tile another 256 B up. R0 is the absolute
 * in-parity row literal of this A tile's row-group at N-block 0. */
#define MM_WS_ATILE(A_ADDR, B_ADDR, R0) do {                                  \
    gpu_tmma_lo((A_ADDR), (B_ADDR),          (R0));                           \
    gpu_tmma_hi((A_ADDR), (B_ADDR) +  256u,  (R0));                           \
    gpu_tmma_lo((A_ADDR), (B_ADDR) +  512u,  (R0) + 32);                      \
    gpu_tmma_hi((A_ADDR), (B_ADDR) +  768u,  (R0) + 32);                      \
    gpu_tmma_lo((A_ADDR), (B_ADDR) + 1024u,  (R0) + 64);                      \
    gpu_tmma_hi((A_ADDR), (B_ADDR) + 1280u,  (R0) + 64);                      \
    gpu_tmma_lo((A_ADDR), (B_ADDR) + 1536u,  (R0) + 96);                      \
    gpu_tmma_hi((A_ADDR), (B_ADDR) + 1792u,  (R0) + 96);                      \
} while (0)

/* One A-row-group's four k-tiles (the round's whole K_s=64 strip for that
 * group): 32 TMMAs, still A-major inside each. kt4 moves only the two GPR
 * cursors (A by one 256-B tile, B by one 2,048-B k-tile group), so this stays
 * a real loop; the mrg dimension cannot, because R0 must be a literal. */
#define MM_WS_MRG(A_ADDR, B_ADDR, R0) do {                                    \
    uint32_t a_ = (A_ADDR);                                                   \
    uint32_t b_ = (B_ADDR);                                                   \
    for (uint32_t t_ = 0u; t_ < 4u; ++t_) {                                   \
        MM_WS_ATILE(a_, b_, (R0));                                            \
        a_ += 256u;                                                           \
        b_ += 2048u;                                                          \
    }                                                                         \
} while (0)

/* One round of the whole 64x128 SM tile: 128 TMMAs in A-tile-major order, with
 * round 0's lazy zeroing of M-band 1 folded in between the two bands (band 0's
 * is hoisted to the caller, ahead of the round's CPWAIT). `qpar` is the
 * 8*parity TMEM slot selector; `zero` is nonzero only on round 0. NOINLINE so
 * the twelve-odd operand cursors it needs are allocated independently of the
 * walk's pinned state. Both extra parameters are warp-uniform (a0-a5 at
 * entry), so the divergence pass prunes the guard and the TMEMBASE/TMMA stream
 * runs at a full active mask. */
GPU_NOINLINE void mm_ws_issue_round(uint32_t a_cur, uint32_t b_cur,
                                    uint32_t qpar, uint32_t zero) {
    MM_WS_MRG(a_cur,         b_cur, 0);
    MM_WS_MRG(a_cur + 2048u, b_cur, 16);
    if (zero != 0u) { mm_ws_zero_band(qpar + 4u); }
    MM_WS_MRG(a_cur + 4096u, b_cur, 128);
    MM_WS_MRG(a_cur + 6144u, b_cur, 144);
}

/* One fleet sub-tile's epilog, named against the currently latched TMEM base.
 * Sub-tile S = m_band*4 + nb of the SM tile at (m_row, n_col), so its output
 * origin is (m_row + 32*(S>>2), n_col + 32*(S&3)). A macro rather than a
 * helper so the classic and fused forms share the fleet loop verbatim while
 * each names only the state it needs from the enclosing scope. */
#if MM_FUSE
#define MM_WS_EPILOG(S)                                                       \
    mm_epilog_fused(ep_base, m_row + (((S) >> 2) << 5),                       \
                    n_col + (((S) & 3u) << 5), n, m_pack)
#else
#define MM_WS_EPILOG(S)                                                       \
    mm_epilog(ep_base + ((m_row + (((S) >> 2) << 5)) * n + n_col +            \
                         (((S) & 3u) << 5) + lane) * 4u, n << 2)
#endif

/* THE STEERING WARP (warp 0). Owns every descriptor, every TMEM write and
 * every wait of every SM tile; runs no epilog. Its barrier is the LAST thing
 * in each tile iteration.
 *
 * ROLE BLENDING — MEASURED AND REJECTED (stork Phase 2). The obvious follow-on
 * is to give warp 0 one sub-tile share too (8 over 8 instead of 8 over 7), so
 * the fleet's critical warp drains one sub-tile rather than two. It was built
 * (previous tile's sub-tile 7, prev coords derived from the walk, drained just
 * ahead of the tile's gpu_twait) and it LOSES on every projection shape:
 *   qkv 547,314 -> 566,474 (+3.5%)   proj 223,570 -> 252,409 (+12.9%)
 *   fc1 844,750 -> 973,942 (+15.3%)  fc2 666,684 ->  695,268 (+4.3%)
 * The counter that names the mechanism is twait_stall_cycles, which collapses
 * to 1,747 on all four shapes (from 31,436 / 10,489 / 41,574 / 10,622): warp 0
 * spends the array-drain window running an epilog instead of waiting, so the
 * drain stops overlapping anything and the epilog lands on the tile boundary
 * SERIALLY. The premise was wrong — the fleet is not the critical path here.
 * Its two-sub-tile warp finishes well inside the array window (the residual
 * per-tile cost is transport and MUL contention, not fleet latency), so taking
 * work off it buys nothing while putting a whole sub-tile on the steering
 * warp's serial tail costs the full epilog minus the drain it displaced. */
GPU_NOINLINE void mm_ws_steer(uint32_t a_base, uint32_t b_base,
                              uint32_t m, uint32_t n, uint32_t k) {
    /* Continuity-phase advance amounts, exactly as in the data-parallel walk:
     * A flips its parity sequence when S = ceil(K/128) is odd, B when
     * R = K/64 is odd, keeping the parity sequence globally continuous across
     * SM tiles so the cross-tile stage can never clobber a parity an in-flight
     * batch is still reading. */
    const uint32_t a_ph = MM_CONTINUITY_PHASE_A(k);
    const uint32_t b_ph = MM_CONTINUITY_PHASE_B(k);
    /* a_off/b_off carry ONLY the continuity phase now (bit 13): the band and
     * strip bits the data-parallel form kept here were the warp's share of the
     * tile, and this warp's share is the whole tile. */
    uint32_t a_off = 0u;
    uint32_t b_off = 0u;
    uint32_t qpar = 0u;               /* 8*parity: TMEM base 256*parity */

    /* Cold prologue (tile 0 only): every later tile's round-0 operands are
     * staged by its predecessor's cross-tile step below. */
    mm_ws_stage_round0(a_base, b_base, 0u, 0u, n, k, 0u, 16384u);

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_WS_TILE_M) {
        for (uint32_t n_col = 0u; n_col < n; n_col += MM_WS_TILE_N) {
            /* Name this tile's parity; every row literal below is absolute
             * within it (0..255). */
            mm_set_tmem_base_q(qpar);
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                const uint32_t first = (uint32_t)(kb == 0u);
                /* M-band 0's lazy zeroing is hoisted AHEAD of the CPWAIT
                 * below: TMEMZ reads no SMEM, so it needs no staged operand,
                 * and putting 128 rows of array work in front of the wait
                 * covers the tile-boundary window in which the epilog fleet's
                 * C-store burst contends with the copy engine for the memory
                 * transport (measured: -3.3k cycles at the fc1 shape). Band 1
                 * is zeroed inside the issue routine, between the two bands. */
                if (first != 0u) { mm_ws_zero_band(qpar); }
                /* My round-kb descriptors have landed. With a single issuer
                 * this per-warp fact IS the global fact — no BARRIER_vis. */
                gpu_cp_wait();
                const uint32_t a_cur =
                    (a_off ^ ((kb & 128u) << 6)) + ((kb & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kb & 64u) << 7));
                mm_ws_issue_round(a_cur, b_cur, qpar, first);
                /* Round kb's MM_WS_ROUND_OPS TMMAs are queued; the counter
                 * falling to that threshold proves every OLDER op retired
                 * (per-warp FIFO retirement order, spec 4.6.1) — i.e. rounds
                 * <= kb-64 have stopped reading the SMEM parities the staging
                 * below overwrites. That is the whole WAR argument, per-warp:
                 * no BARRIER_drain, because there is no other reader.
                 * Round 0 is the one round whose batch is LARGER than the
                 * threshold (it carries the tile's 256 TMEMZ too), so there it
                 * proves something weaker — which is fine, because round 0
                 * overwrites no parity this tile has read: the continuity
                 * phase points its staging at the parities the PREVIOUS SM
                 * tile used, and that tile ended on a full gpu_twait(). */
                gpu_twait_group(MM_WS_ROUND_OPS);
                if (kb + 64u < k) {
                    mm_ws_stage_b(b_base, n_col, n, kb + 64u,
                                  16384u + ((b_off & 8192u) ^
                                            (((kb + 64u) & 64u) << 7)));
                    if ((kb & 64u) == 0u) {
                        const uint32_t s = kb + 128u;
                        if (s < k) {
                            mm_ws_stage_a(a_base, m_row, k, s,
                                          (a_off & 8192u) ^ ((s & 128u) << 6));
                        }
                    }
                } else {
                    /* Last round: cross-tile stage the NEXT tile's round-0
                     * operands into the continuity parities (unchanged in
                     * placement and WAR argument), so they ride the full drain
                     * and the barrier below as free copy latency. */
                    uint32_t n_col_next = n_col + MM_WS_TILE_N;
                    uint32_t m_row_next = m_row;
                    if (n_col_next >= n) {
                        n_col_next = 0u;
                        m_row_next = m_row + MM_WS_TILE_M;
                    }
                    if (m_row_next < m) {
                        mm_ws_stage_round0(a_base, b_base, m_row_next,
                                           n_col_next, n, k,
                                           (a_off & 8192u) ^ a_ph,
                                           16384u + ((b_off & 8192u) ^ b_ph));
                    }
                }
            }
            /* RAW: nothing for the next tile is enqueued yet (its parity is
             * still being read by the fleet), so the only threshold that
             * proves this tile's writes retired is zero. The array keeps
             * draining the backlog while this waits. */
            gpu_twait();
            __syncthreads();  /* the ONE barrier per tile (bottom of body) */
            a_off ^= a_ph;
            b_off ^= b_ph;
            qpar ^= 8u;
        }
    }
}

/* THE EPILOG FLEET (warps 1..7). Issues no tensor op; drains the SM tile the
 * steering warp finished, from the parity named by qpar. Its barrier is the
 * FIRST thing in each tile iteration, so barrier k separates "steering
 * finished tile k" from "fleet drains tile k" and both roles execute exactly
 * one barrier per (m_row, n_col) iteration. The final tile's epilog runs after
 * the last barrier, unpartnered. `ep_base` is the raw int32 C base in the
 * classic form and the fused param-block base in the MM_FUSE forms (arg2 in
 * both cases, matmul_fused_params.h); `m_pack` carries the packed shift
 * amounts the fused epilog re-derives (unused, and unpassed, when !MM_FUSE). */
GPU_NOINLINE void mm_ws_fleet(uint32_t ep_base, uint32_t m, uint32_t n
#if MM_FUSE
                              , uint32_t m_pack
#endif
                              ) {
    /* Sub-tile share: 8 sub-tiles over 7 fleet warps by the stride-7 partition
     * — warp 1 takes s = 0 and 7, warps 2..7 take s = 1..6. Warp-uniform. */
    const uint32_t wf = gpu_warp_id() - 1u;
#if !MM_FUSE
    const uint32_t lane = gpu_lane_id();
#endif
    uint32_t qpar = 0u;

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_WS_TILE_M) {
        for (uint32_t n_col = 0u; n_col < n; n_col += MM_WS_TILE_N) {
            __syncthreads();  /* the ONE barrier per tile (top of body) */
            for (uint32_t s = wf; s < 8u; s += 7u) {
                /* Sub-tile s = m_band*4 + nb of parity qpar>>3. */
                mm_set_tmem_base_q(qpar + s);
                MM_WS_EPILOG(s);
            }
            qpar ^= 8u;
        }
    }
}
#undef MM_WS_EPILOG

int kernel_main(uint32_t a_base_a, uint32_t b_base_a, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* Fused modes pack M | sA<<16 | sB<<24 into arg3; the walk uses the
     * unpacked M and the fleet re-derives the shifts from the packed word. */
#if MM_FUSE
    const uint32_t m = m_a & MMF_M_MASK;
#else
    const uint32_t m = m_a;
#endif
    /* The ONE role branch. It reads only CSR 0xC00 (warp id), which the
     * divergence pass classifies as a warp-uniform taint source, so it is
     * pruned: no SETRPC brackets it and both role bodies — with their
     * BARRIER/TMEMBASE/TMMA full-active-mask requirements — run unarmed. */
    if (gpu_warp_id() == 0u) {
        mm_ws_steer(a_base_a, b_base_a, m, n_a, k_a);
    } else {
        mm_ws_fleet(c_base_a, m, n_a
#if MM_FUSE
                    , m_a
#endif
                    );
    }
    return 0;
}

#else   /* !MM_WARP_SPEC */

int kernel_main(uint32_t a_base_a, uint32_t b_base_a, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* Per-warp geometry, derived once from the identity CSRs. n_blocks columns
     * x m_bands rows of warps; this warp owns grid cell (mb, nb). */
    const uint32_t nw = gpu_num_warps();
    const uint32_t w = gpu_warp_id();
    const uint32_t n_blocks = nw < 4u ? nw : 4u;
    const uint32_t m_bands = nw / n_blocks;
    const uint32_t mb = w / n_blocks;
    const uint32_t nb = w - mb * n_blocks;
    /* SM tile M = 32*m_bands (16*m_bands at MM_MT16). */
    const uint32_t m_t = m_bands << (MM_MT16 ? 4 : 5);
    const uint32_t n_t = n_blocks << 5;                  /* SM tile N = 32*n_blocks */

#if MM_SHADOW_EPILOG
    /* Two accumulator parities per warp: slot q = 2*w + p at TMEM row
     * MM_PAR_ROWS*q (spec 7.1's 512-row TMEM = 8 warps x 2 x 32 rows). q is the
     * ONLY parity state the walk carries; the base register always names the
     * parity CURRENTLY being accumulated, which is also the parity the next
     * epilog reads at literals 0..MM_PAR_ROWS-1. */
    uint32_t q = w << 1;                                 /* p = 0 for tile 0 */
    mm_set_tmem_base_q(q);
#else
    /* Set-once TMEM base: the ONLY inter-warp branch. Warp w's 32-row output
     * region is TMEM rows 32*w..32*w+31; set the base to 32*w once, then the
     * shared body names literal rows 0..31 (gpu_set_tmem_base needs a compile-
     * time literal, hence a switch over literal arms). */
    switch (w) {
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
#endif

    /* Pinned (m,n)-walk state (see the register-discipline note in the header).
     * The (m_row, n_col) SM-tile origin is warp-UNIFORM (uniform bounds and
     * uniform strides), which the all-warp __syncthreads() in the K-loop
     * requires. */
    register uint32_t a_base asm("s1") = a_base_a;
    register uint32_t b_base asm("s2") = b_base_a;
    register uint32_t c_base asm("s3") = c_base_a;
#if MM_FUSE
    /* Fused modes pack M | sA<<16 | sB<<24 into arg3 (matmul_fused_params.h);
     * the walk uses the unpacked M, the epilog re-derives the shifts from the
     * original packed arg (still warp-uniform) at its cold call site. */
    register uint32_t m      asm("s4") = m_a & MMF_M_MASK;
#else
    register uint32_t m      asm("s4") = m_a;
#endif
    register uint32_t n      asm("s5") = n_a;
    register uint32_t k      asm("s6") = k_a;
    register uint32_t m_row  asm("s7");
    register uint32_t n_col  asm("s8");
    /* A band / B strip within a parity, with the CONTINUITY PHASE folded into
     * bit 13 (the 8192-B parity selector). a_off/b_off start at phase 0 for
     * tile 0 and are XOR-advanced by S&1 / R&1 at each tile boundary (below),
     * so the A/B parity SEQUENCE is globally continuous across SM tiles instead
     * of restarting at parity 0 each tile. This is what makes cross-tile
     * staging (staging tile t+1's round-0 buffers during tile t's last round)
     * safe for every K%64==0 shape — see the CROSS-TILE PIPELINE note below.
     * mb (bit 12) and the phase (bit 13) are disjoint bits, so a read XORs the
     * per-round parity selector into bit 13 while the band in bit 12 is
     * untouched; no new live round-loop state (a_off/b_off already existed). */
    uint32_t a_off = mb << 12;   /* warp A band @ super-strip (4096 B) | phase<<13 */
    uint32_t b_off = nb << 9;    /* warp B strip @ group slot nb*2 (512 B) | phase<<13 */

    /* COLD PROLOGUE (tile 0 only, phase 0): stage super-strip 0 -> A parity 0
     * and round-0 B -> B parity 0, so tile 0's round 0 has operands staged.
     * Every later tile's round-0 operands are instead staged by the PREVIOUS
     * tile's last-round cross-tile step (below), so the steady-state (m,n) walk
     * carries NO per-tile prologue staging and NO prologue barrier. Hoisting
     * tile 0's staging here (rather than an in-walk first-tile branch) keeps the
     * walk body branch-light. Visibility of this staging to tile 0's round-0
     * TMMAs is provided by that round's MM_STAGE_WAIT + BARRIER_vis (the first
     * wait/barrier pair that follows; under MM_SIMT_STAGE the wait is empty and
     * the barrier alone suffices). mm_stage_round0 picks full vs half strip 0
     * (full when k>=128; half at k<128 == K==64). */
    mm_stage_round0(a_base, b_base, 0u, 0u, n, k, 0u, 16384u);

    /* Continuity-phase advance amounts. K-only, so walk-invariant and computed
     * ONCE: A flips its parity sequence when the super-strip count S=ceil(K/128)
     * is odd, B when the round count R=K/64 is odd. The single pair of locals is
     * used at BOTH the cross-tile a_dst/b_dst construction and the post-epilog
     * a_off/b_off advance, so the two can never drift bit-for-bit. */
    const uint32_t a_ph = MM_CONTINUITY_PHASE_A(k);
    const uint32_t b_ph = MM_CONTINUITY_PHASE_B(k);

#if MM_SHADOW_EPILOG
    /* SHADOW PROLOGUE (tile 0 only). Every LATER tile enters its body with its
     * accumulator parity already zeroed and its round-0 TMMA batch already in
     * the orchestrator FIFO (both enqueued by the predecessor's MM_SHADOW_LAUNCH
     * — that is what the epilog runs in the shadow of). Tile 0 has no
     * predecessor, so it is seeded here: zero parity 0, then promote the cold
     * prologue's staging with the round-0 MM_STAGE_WAIT + BARRIER_vis and issue
     * batch 0. This is the ONE barrier the walk owes outside the round loop; the
     * per-tile barrier count is unchanged at 2 per round (see the round-loop
     * invariant). */
    mm_tmemz();
    MM_STAGE_WAIT();
    __syncthreads();                    /* BARRIER_vis: tile 0 round-0 staging */
    MM_ISSUE_BATCH(a_off, 16384u + b_off, 0);
#endif

    /* Epilog call for the current (m_row, n_col) tile: identical in both walk
     * forms, so it is written once. */
#if MM_FUSE
#define MM_EPILOG_CALL()                                                      \
    mm_epilog_fused(c_base, m_row + (mb << (MM_MT16 ? 4 : 5)),                \
                    n_col + (nb << 5), n, m_a)
#else
#define MM_EPILOG_CALL()                                                      \
    mm_epilog(c_base + ((m_row + (mb << (MM_MT16 ? 4 : 5))) * n +             \
                        n_col + (nb << 5) + gpu_lane_id()) * 4u,              \
              n << 2)
#endif

    for (m_row = 0u; m_row < m; m_row += m_t) {
        for (n_col = 0u; n_col < n; n_col += n_t) {
            /* Cooperative K-strip loop with DECOUPLED double buffers, driven by
             * the wait_group double-buffer pattern (spec 2.5/9.1).
             *   SMEM: A region [0,16384) = 2 A-parities x 8192 B super-strips;
             *         B region [16384,32768) = 2 B-parities x 8192 B (4 strips).
             * A parity flips per 128-K super-strip (every 2 rounds), B parity
             * per round. Both selectors are recomputed from kb XOR the tile's
             * continuity phase held in a_off/b_off bit 13, so NO ping-pong state
             * is carried across the loop:
             *   A parity base = (a_off & 8192) ^ ((kb & 128) << 6)  -> 0 / 8192
             *   A K-half off  = (kb & 64) << 4                      -> 0 / 1024
             *     (K-half h selects k-tile group slots h*4..h*4+3, i.e. +1024)
             *   B parity base = (b_off & 8192) ^ ((kb & 64)  << 7)  -> 0 / 8192
             * (the read below folds a_off's band into the A parity base for
             * free: a_off ^ ((kb&128)<<6) yields band|parity in one XOR).
             *
             * WHY A PER-WARP WAIT PLUS TWO BARRIERS PER ROUND. Both per-warp
             * completion counters (outstanding-tensor for TWAIT, outstanding-
             * copy for CPWAIT) watch ONLY the issuing warp, but the A/B parities
             * are staged and read COOPERATIVELY (a band's 4 warps share an A
             * super-strip; a block's 2 warps share a B strip; the staging
             * descriptors are round-robined across all warps). So each round
             * needs all three:
             *   - MM_STAGE_WAIT (atop the round, engine builds only): the
             *     per-warp fact "the descriptors I enqueued for round r have
             *     LANDED in the scratchpad". Copies are asynchronous — nothing
             *     about having issued a CPASYNC says its bytes are there — so
             *     this is what the following barrier has to promote. (Under
             *     MM_SIMT_STAGE it is empty: SIMT stores complete at issue in
             *     program order, which is the fact the engine build must buy
             *     back with CPWAIT.)
             *   - BARRIER_vis (atop the round): converts those per-warp facts
             *     into the GLOBAL "every warp's round-r staging is complete",
             *     ordering it BEFORE any warp's batch-r TMMA can reach the
             *     array, so a TMMA never reads a half-staged parity. This is
             *     exactly the spec 5.7 promotion CPWAIT -> BARRIER -> read; the
             *     barrier's role is unchanged from the SIMT path, only the fact
             *     it promotes is.
             *     For round 0 it also orders the cross-tile / cold-prologue
             *     staging of THIS tile's round-0 operands (it is the first
             *     barrier after that staging, and the MM_STAGE_WAIT above it is
             *     the first wait), which is why the old per-tile prologue
             *     barrier is gone (see the CROSS-TILE PIPELINE paragraph below).
             *   - BARRIER_drain (before staging): gpu_twait_group(16) gives this
             *     warp the per-warp fact "my batch r-1 is done"; the barrier
             *     converts 8 such per-warp facts into the GLOBAL "all warps'
             *     batch r-1 is done" that staging needs before overwriting the
             *     parity batch r-1 was reading. It (a) frees the B parity round
             *     r+1 overwrites [last read at r-1] and (b) on even rounds frees
             *     the A parity super-strip j+1 overwrites [last read by
             *     super-strip j-1 at rounds 2j-2/2j-1, all <= 2j-1 and so
             *     drained here]. Neither barrier idles the array: batch r is
             *     already queued in the FIFO (issued above) when the drain wait
             *     runs, so the array streams batch r-1 then batch r across both
             *     syncs instead of going empty at the round boundary.
             *
             * WAR SAFETY UNDER ASYNC STAGING. BARRIER_drain protects a parity
             * from being overwritten while a TMMA still reads it, and that
             * argument survives the move to the engine UNCHANGED, because the
             * engine cannot write ahead of its descriptor: a CPASYNC's SMEM
             * writes strictly FOLLOW its enqueue (spec 4.6.2 — the row walker
             * only starts on a descriptor once it is in the command FIFO), and
             * every staging CPASYNC in this loop is issued AFTER BARRIER_drain.
             * So "descriptor enqueued after the drain barrier" gives exactly
             * what "SHST issued after the drain barrier" gave: no write to the
             * parity can precede the global drain of the batches that read it.
             * What the engine does NOT preserve is the converse (RAW) fact —
             * a SIMT store was complete the moment it issued, an engine write
             * is not — and that is precisely the gap MM_STAGE_WAIT fills before
             * BARRIER_vis. Nothing else about the parity algebra changes: the
             * regions, the parity selectors and the continuity phase are the
             * same bytes and the same schedule in both builds.
             * Note also that the round's TMMAs read the OTHER parity from the
             * one being staged, so an in-flight engine write and an in-flight
             * tensor stream never touch the same words — the spec 5.7 read-
             * during-write hazard (which the engine's write-port grant does NOT
             * resolve) is avoided structurally by the double buffering, exactly
             * as it was for concurrent SHSTs.
             *
             * CROSS-TILE PIPELINE. The LAST round's [drain barrier -> stage]
             * slot stages nothing for THIS tile (no next round), so it stages
             * the NEXT tile's round-0 A super-strip 0 + round-0 B into the
             * CONTINUITY parities, overlapping the epilog and eliminating the
             * array-idle bubble at the tile boundary. Safety rests on the
             * continuity phase: the next tile's round 0 reads A parity
             * P_A = A_phase ^ (S&1) and B parity P_B = B_phase ^ (R&1) (local
             * super-strip/round index 0), where S = ceil(K/128) super-strips and
             * R = K/64 rounds per tile. Within THIS tile the last batch that
             * reads P_A is super-strip S-2's high half at round 2S-3, and the
             * last batch that reads P_B is round R-2 -- BOTH <= R-2 for every
             * shape:
             *   K%128==0 (S super-strips, R=2S rounds): last round R-1=2S-1;
             *     A last read 2S-3 = R-3, B last read R-2. Continuity moves the
             *     next tile OFF the parity the in-flight final batch (round R-1,
             *     which reads super-strip S-1 = P_A^1 and round R-1 = P_B^1) is
             *     still using -- WITHOUT it an odd S (e.g. K=384: S=3) would put
             *     super-strip S-1 back on parity 0 and the cross-tile stage would
             *     clobber it.
             *   K%128==64 (tail; S=ceil(K/128), R=2S-1 odd, last round even):
             *     A last read of P_A is super-strip S-2 high half at 2S-3 = R-2,
             *     B last read R-2. The tail's last super-strip S-1 is a HALF on
             *     parity P_A^1, never touched by the cross-tile stage.
             *   K==64 (single round, S=R=1): P_A/P_B are the OTHER parity, last
             *     read by tile t-1 (fully drained), never by this tile
             *     (2S-3 = R-2 = -1 < 0). The structure degenerates correctly:
             *     every round is a last round.
             * In all cases the parity the cross-tile stage overwrites was last
             * read at batch <= R-2, and this round's (round R-1's) BARRIER_drain
             * globally drains all batches <= R-2. So the overwrite is safe --
             * and by the WAR-SAFETY note above, equally safe when the overwrite
             * is an engine descriptor enqueued at that point rather than a run
             * of SHSTs. The cross-tile descriptors additionally get the whole
             * epilog (32 TMEMRD + store pairs) as free copy latency before the
             * next tile's round-0 MM_STAGE_WAIT looks at them -- EXCEPT under
             * MM_SHADOW_EPILOG, which needs those bytes visible BEFORE the
             * epilog (that is what its shadow launch reads), so there the wait
             * and its barrier sit ahead of the epilog and the copy latency
             * overlaps the tail of this tile's last TMMA batch instead. */
#if !MM_SHADOW_EPILOG
            mm_tmemz();
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                MM_STAGE_WAIT();  /* my round-r copies have landed in SMEM */
                __syncthreads();  /* BARRIER_vis: round-r staging visible */
                const uint32_t a_cur =
                    (a_off ^ ((kb & 128u) << 6)) + ((kb & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kb & 64u) << 7));
                MM_ISSUE_BATCH(a_cur, b_cur, 0);
                gpu_twait_group(MM_TMMA_BATCH);  /* batch r queued; batch r-1 done */
                __syncthreads();  /* BARRIER_drain: ALL warps' batch r-1 done */
                if (kb + 64u < k) {
                    /* NOT the last round: stage THIS tile's next round. B every
                     * round into the other B parity; A on even rounds into the
                     * other A parity (full line, or half for the ragged tail).
                     * Written out rather than routed through MM_STAGE_ROUND
                     * (defined above, and compiled out entirely at
                     * MM_SHADOW_EPILOG=0): the two forms are semantically
                     * identical but the
                     * macro's expansion perturbs -O1's allocation here, and
                     * this path must stay byte-identical to the pre-
                     * MM_SHADOW_EPILOG build (verified by objcopy). */
                    mm_stage_b(b_base, n_col, n, kb + 64u,
                               16384u + ((b_off & 8192u) ^ (((kb + 64u) & 64u) << 7)));
                    if ((kb & 64u) == 0u) {
                        const uint32_t s = kb + 128u;   /* next super-strip base K */
                        if (s < k) {
                            const uint32_t a_next =
                                (a_off & 8192u) ^ ((s & 128u) << 6);
                            mm_stage_a_auto(a_base, m_row, k, s, a_next);
                        }
                    }
                } else {
                    /* LAST round: cross-tile stage the NEXT tile's round-0
                     * operands into the continuity parities, unless this is the
                     * final tile. Next-tile bases are recomputed here (cold path)
                     * and the phase amounts reuse the walk-invariant a_ph/b_ph.
                     * The allocator does hoist a_dst into a callee-saved register
                     * live across the round loop, which is harmless -- the hot
                     * round loop stays spill-free (see the .div.s hot-path
                     * check). */
                    uint32_t n_col_next = n_col + n_t;
                    uint32_t m_row_next = m_row;
                    if (n_col_next >= n) { n_col_next = 0u; m_row_next = m_row + m_t; }
                    if (m_row_next < m) {          /* uniform: skip on final tile */
                        const uint32_t a_dst = (a_off & 8192u) ^ a_ph;
                        const uint32_t b_dst = 16384u + ((b_off & 8192u) ^ b_ph);
                        mm_stage_round0(a_base, b_base, m_row_next, n_col_next,
                                        n, k, a_dst, b_dst);
                    }
                }
            }

            MM_EPILOG_CALL();
            /* Advance the continuity phase for the next tile: A by S&1 (odd
             * super-strip count flips the A parity sequence), B by R&1 — the
             * same a_ph/b_ph used to build the cross-tile a_dst/b_dst above, so
             * the two sites stay bit-identical. */
            a_off ^= a_ph;
            b_off ^= b_ph;
#else       /* MM_SHADOW_EPILOG: the ROTATED round loop (see the file header) */
            /* Tile entry invariant: this tile's parity is zeroed and its
             * round-0 batch is ALREADY in the FIFO (prologue, or the previous
             * tile's MM_SHADOW_LAUNCH). The loop body is the SAME six steps in
             * the same global order as the single-parity form above, merely
             * re-associated so that "issue batch r+1" is the tail of iteration
             * r rather than the head of iteration r+1:
             *     ... T, Bd, S(r+1), W, Bv, I(r+1) | T, Bd, S(r+2), W, Bv, ...
             * Consequently every WAR/RAW argument in the round-loop invariant
             * above carries over verbatim (same instructions, same order, same
             * barrier count of 2 per round). */
            for (uint32_t kb = 0u; kb + 64u < k; kb += 64u) {
                gpu_twait_group(MM_TMMA_BATCH); /* batch r queued; batch r-1 done */
                __syncthreads();  /* BARRIER_drain: ALL warps' batch r-1 done */
                const uint32_t kn = kb + 64u;
                MM_STAGE_ROUND(kn);
                MM_STAGE_WAIT();  /* my round-(r+1) copies have landed in SMEM */
                __syncthreads();  /* BARRIER_vis: round-(r+1) staging visible */
                const uint32_t a_cur =
                    (a_off ^ ((kn & 128u) << 6)) + ((kn & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kn & 64u) << 7));
                MM_ISSUE_BATCH(a_cur, b_cur, 0);
            }
            /* Last round's drain barrier (the loop above exits with round R-1's
             * batch queued), then the cross-tile stage — unchanged in placement
             * and in its WAR argument. */
            gpu_twait_group(MM_TMMA_BATCH);
            __syncthreads();      /* BARRIER_drain: ALL warps' batch R-2 done */
            uint32_t n_col_next = n_col + n_t;
            uint32_t m_row_next = m_row;
            if (n_col_next >= n) { n_col_next = 0u; m_row_next = m_row + m_t; }
            const uint32_t more = (uint32_t)(m_row_next < m);  /* warp-uniform */
            if (more != 0u) {
                mm_stage_round0(a_base, b_base, m_row_next, n_col_next, n, k,
                                (a_off & 8192u) ^ a_ph,
                                16384u + ((b_off & 8192u) ^ b_ph));
                MM_STAGE_WAIT();
                __syncthreads();  /* BARRIER_vis: NEXT tile's round-0 staging */
                /* Advance the continuity phase, then launch the next tile into
                 * the OTHER parity. The base register still names THIS tile's
                 * parity, so the other one is +MM_PAR_ROWS when the current
                 * parity is the low half of the warp's 2*MM_PAR_ROWS-row region
                 * and -MM_PAR_ROWS when it is the high half (the negative form
                 * resolves through the spec 7.1 wrap-once rule). Both arms are
                 * selected by the warp-UNIFORM parity bit of q. */
                a_off ^= a_ph;
                b_off ^= b_ph;
                if ((q & 1u) == 0u) {
                    mm_shadow_launch_hi(a_off, 16384u + b_off);
                } else {
                    mm_shadow_launch_lo(a_off, 16384u + b_off);
                }
            } else {
                gpu_twait();      /* final tile: nothing to shadow, full drain */
            }
            MM_EPILOG_CALL();     /* reads this tile's parity at literals 0..31 */
            if (more != 0u) {
                q ^= 1u;
                mm_set_tmem_base_q(q);
            }
#endif  /* MM_SHADOW_EPILOG */
        }
    }
#undef MM_EPILOG_CALL

    return 0;
}

#endif  /* MM_WARP_SPEC */
