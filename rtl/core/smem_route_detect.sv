// smem_route_detect — the scratchpad's routability detector (spec §5.7). Purely
// combinational: given a warp access's active mask and its 32 lane word
// indices, it folds the evidence that decides whether the lane->bank mapping is
// realizable by the butterfly networks in ONE bank cycle PER LANE PHASE, and
// emits the network controls that realize it.
//
// IT EMITS THE FOLDS, NOT THE VERDICT. Everything below costs a reduction over
// 32 lanes, and one period is all the whole cone gets; the final combine is a
// handful of AND/OR terms and costs almost nothing. Splitting them puts the
// expensive part alone in the push cycle, terminating in a rank of flops the
// fitter can place beside these reductions, and leaves the cheap part to the
// consumer's next cycle. The consumer (smem_unit's ARM cycle) applies:
//
//   routable   = ((t_dis & bank_dis) == 0)
//   row_unif   = (hi_dis == 0)
//   fast_load  = routable && row_unif
//   fast_store = (t_dis == 0) || (routable && row_unif)
//   mode       = t_dis
//
// Sim mirror: smem_fixed_mapping_fast_path() (sim
// timing/shared_memory_unit.cpp) is the single source of truth for the
// VERDICT that combine must reproduce bit for bit — same full 30-bit word
// indices, same active-lane-only folds, same per-phase row rule. The sim
// computes the verdict to charge an occupancy; this module also produces the
// routing that earns it.
//
// ---------------------------------------------------------------------
// THE FAMILY, PER BIT
//
// The networks realize one control pair per bank-index bit k: either XOR with
// a shared constant, or force to a shared constant. Writing
// t(l) = bank(l) ^ (l & (BANKS-1)) for the XOR control a lane would need, bit
// k is realizable iff, over the ACTIVE lanes,
//
//   all lanes agree on t(l)[k]      (an XOR stage carries them all), OR
//   all lanes agree on bank(l)[k]   (a force stage carries them all).
//
// A mapping is ROUTABLE iff every bit is realizable, i.e. no bit disagrees on
// BOTH — the t_dis & bank_dis term of the consumer's combine. Each disagreement
// is one fold: bit k disagrees iff some active lane has it set AND some active
// lane has it clear — the two-sided OR below, which costs two 32-input
// reductions per bit and no pairwise compare at all.
//
// THESE FOLDS RUN OVER EVERY ACTIVE LANE, NOT PER PHASE. The controls are
// shared across the access's phases (spec §5.7: one detector verdict per
// access, applied on every service cycle), so a bit disagreeing across a phase
// boundary is just as unrealizable as one disagreeing inside a phase.
//
// XOR IS PREFERRED WHEN BOTH FAMILIES WOULD WORK: the stage-k mode is set only
// where t disagrees, which is why t_dis IS the mode field and the record needs
// no second copy of it. The choice is canonical rather than free — it is what
// makes a bijective mapping route with no force stages, and therefore what
// makes the store predicate below a statement about mode bits.
//
// ---------------------------------------------------------------------
// THE TWO DIRECTIONS ARE NOT SYMMETRIC
//
// LOADS additionally need ONE shared row PER PHASE: the read side drives a
// single row address broadcast to all banks on each service cycle, so every
// active lane of a phase must lie in the same bank row — and a phase's row may
// differ freely from its neighbour's, because the next cycle drives the next
// phase's. The comparison is on the FULL bits above the bank field, the
// out-of-scratchpad bits included, so an access straddling the scratchpad's
// end is not mistaken for a row-uniform one. Per-phase row uniformity plus
// routability gives every phase bank-conflict degree 1 for free.
//
// hi_dis[p] is that per-phase fold, and it travels RAW. The expense is the
// HI_W two-sided 32-lane reductions, which stay on this side of the rank; the
// HI_W-input OR that collapses a phase's vector into a uniformity bit is two
// gate levels and belongs with the rest of the consumer's combine, so the
// consumer receives a vector per phase and reduces it itself.
//
// STORES carry a row per lane in the write network's record, so rows are free
// when the mapping is bijective. A store is fast iff
//
//   t agrees on EVERY bit (all-XOR, hence bijective WITHIN a phase: two lanes
//                          share a bank iff their indices are congruent mod
//                          BANKS, i.e. iff they sit in different phases, and
//                          each takes its own record's row), OR
//   the load condition (routable and per-phase row-uniform: colliding lanes
//                       share the one row, and the merge picks the winner).
//
// Both arms are degree 1 per phase by construction. A force-bit mapping with
// per-lane rows takes the word-serial path whether or not its degree happens
// to be 1 — the narrowing that removes the collision-group row compare from
// this cone entirely.
//
// ---------------------------------------------------------------------
// THE CONTROL VALUES ARE AND-ORs, NOT MUXES. Where a fast verdict holds, the
// active lanes agree on whichever field the control is taken from, so "the
// agreed value" is just "1 iff some active lane has the bit set" — a single
// reduction per bit, with no leader selection and no 32:1 mux. Where the
// verdict does not hold the values are don't-care, which is what makes that
// legal: the consumer takes the word-serial path and never applies them.
// shared_row and shared_oob follow the same rule against each phase's own
// row-uniformity fold, over that phase's active lanes alone.
//
// AN EMPTY PHASE IS VACUOUSLY UNIFORM, matching the sim's per-phase fold,
// which simply never seeds a phase no active lane occupies: its disagreement
// mask is zero, and its shared_row / shared_oob read zero. The consumer still
// spends the phase's service cycle on it — a harmless row-0 broadcast read
// with no capture strobes, or a store cycle presenting no valid record — so
// the occupancy stays PHASES cycles whatever the mask looks like.
//
// Inactive lanes (§2.6) are excluded from every fold, so a partial mask never
// sees a stale lane's address. An access with a zero mask is an unguarded
// input contract of the consumer (§2.6 guarantees non-zero); this module would
// report every bit as agreeing, which is harmless because no access exists.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_route_detect (
    // The access (COMBINATIONAL: the queued entry's fields). lane_word: lane
    // i's word index (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W],
    // meaningful for every ACTIVE lane.
    input  logic [smem_pkg::LANES-1:0]                      active,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0] lane_word,

    // The folds the verdict is combined from, plus the network controls that
    // realize it (COMBINATIONAL). The consumer registers this whole record at
    // the push edge and combines it the cycle after.
    output smem_pkg::smem_route_partial_t                   partial
);

    localparam int LANES  = smem_pkg::LANES;         // 32
    localparam int BANKS  = smem_pkg::BANKS;         // 16
    localparam int PHASES = smem_pkg::PHASES;        // 2
    localparam int WIDX_W = smem_pkg::WORD_IDX_W;    // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;    // 4
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;    // 9
    // The word above its bank field: row bits plus the out-of-scratchpad bits.
    localparam int HI_W   = smem_pkg::WORD_HI_W;     // 26
    // Word-index split at the scratchpad boundary (one home: smem_pkg, next
    // to OOB_BYTES).
    localparam int WORD_IN_W  = smem_pkg::WORD_IN_W;   // 13
    localparam int WORD_OOB_W = smem_pkg::WORD_OOB_W;  // 17

    // ---- transposed views ---------------------------------------------------
    // Every fold below is a reduction ACROSS lanes at one bit position, so the
    // lane words are read as one column per bit and never as 32 words.
    logic [LANES-1:0] bank_col [SEL_W];
    logic [LANES-1:0] t_col    [SEL_W];
    logic [LANES-1:0] hi_col   [HI_W];
    logic [LANES-1:0] lane_oob;

    // The active mask, narrowed to one phase: lane l belongs to phase
    // l / BANKS, a hardwired partition of the lane index. Every per-phase fold
    // below is the shared fold with this in place of `active`, so a phase's
    // verdict never sees another phase's lanes.
    logic [LANES-1:0] active_ph [PHASES];

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gl;
    genvar gk;
    genvar gp;
    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_bank_bit
        for (gl = 0; gl < LANES; gl++) begin : g_bank_lane
            // Bit gk of this lane's own index, a hardwired constant: t(l)'s
            // bit is the bank bit with that constant XORed in, so the "XOR
            // control the lane would need" costs an inverter at most. Only
            // bits below SEL_W are read, which is exactly the sim's
            // t = bank ^ (l & bank_mask).
            localparam int LANE_ID_BIT = (gl >> gk) & 1;
            assign bank_col[gk][gl] = lane_word[gl*WIDX_W + gk];
            assign t_col[gk][gl]    = (LANE_ID_BIT != 0)
                                    ? !lane_word[gl*WIDX_W + gk]
                                    :  lane_word[gl*WIDX_W + gk];
        end
    end
    for (gk = 0; gk < HI_W; gk++) begin : g_hi_bit
        for (gl = 0; gl < LANES; gl++) begin : g_hi_lane
            assign hi_col[gk][gl] = lane_word[gl*WIDX_W + SEL_W + gk];
        end
    end
    for (gl = 0; gl < LANES; gl++) begin : g_lane_oob
        assign lane_oob[gl] =
            (lane_word[gl*WIDX_W + WORD_IN_W +: WORD_OOB_W] != '0);
    end
    for (gp = 0; gp < PHASES; gp++) begin : g_active_ph
        for (gl = 0; gl < LANES; gl++) begin : g_active_lane
            assign active_ph[gp][gl] = ((gl / BANKS) == gp) ? active[gl] : 1'b0;
        end
    end
    endgenerate

    // ---- the per-bit disagreement folds -------------------------------------
    // t / bank are shared-control questions and fold over the whole mask; the
    // row question is per phase and folds over that phase's lanes alone.
    logic [SEL_W-1:0] t_dis;
    logic [SEL_W-1:0] bank_dis;

    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_dis_sel
        assign t_dis[gk]    = (|(active & t_col[gk]))
                           && (|(active & ~t_col[gk]));
        assign bank_dis[gk] = (|(active & bank_col[gk]))
                           && (|(active & ~bank_col[gk]));
    end
    for (gp = 0; gp < PHASES; gp++) begin : g_dis_phase
        for (gk = 0; gk < HI_W; gk++) begin : g_dis_hi
            assign partial.hi_dis[gp*HI_W + gk] =
                (|(active_ph[gp] & hi_col[gk]))
             && (|(active_ph[gp] & ~hi_col[gk]));
        end
    end
    endgenerate

    // ---- the record ---------------------------------------------------------
    // Every disagreement mask travels raw. The consumer's routability term is
    // one AND plus one NOR over SEL_W bits and its row term one NOR over each
    // phase's HI_W bits — gate levels, not reductions over 32 lanes, and none
    // of them worth a rank of its own.
    assign partial.t_dis    = t_dis;
    assign partial.bank_dis = bank_dis;

    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_ctrl
        assign partial.value[gk] = t_dis[gk] ? (|(active & bank_col[gk]))
                                             : (|(active & t_col[gk]));
    end
    for (gp = 0; gp < PHASES; gp++) begin : g_shared
        for (gk = 0; gk < ROW_W; gk++) begin : g_shared_row
            assign partial.shared_row[gp*ROW_W + gk] =
                |(active_ph[gp] & hi_col[gk]);
        end
        assign partial.shared_oob[gp] = |(active_ph[gp] & lane_oob);
    end
    endgenerate

endmodule
