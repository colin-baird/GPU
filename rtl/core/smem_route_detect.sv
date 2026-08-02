// smem_route_detect — the scratchpad's routability detector (spec §5.7). Purely
// combinational: given a warp access's active mask and its 32 lane word
// indices, it decides whether the lane->bank mapping is realizable by the
// butterfly networks in ONE bank cycle, and emits the network controls that
// realize it.
//
// Sim mirror: smem_fixed_mapping_fast_path() (sim
// timing/shared_memory_unit.cpp) is the single source of truth for the
// VERDICT this module must reproduce bit for bit — same full 30-bit word
// indices, same active-lane-only folds. The sim computes the verdict to charge
// an occupancy; this module also produces the routing that earns it.
//
// ---------------------------------------------------------------------
// THE FAMILY, PER BIT
//
// The networks realize one control pair per bank-index bit k: either XOR with
// a shared constant, or force to a shared constant. Writing t(l) = bank(l) ^ l
// for the XOR control a lane would need, bit k is realizable iff, over the
// ACTIVE lanes,
//
//   all lanes agree on t(l)[k]      (an XOR stage carries them all), OR
//   all lanes agree on bank(l)[k]   (a force stage carries them all).
//
// A mapping is ROUTABLE iff every bit is realizable, i.e. no bit disagrees on
// BOTH. Each disagreement is one fold: bit k disagrees iff some active lane
// has it set AND some active lane has it clear — the two-sided OR below, which
// costs two 32-input reductions per bit and no pairwise compare at all.
//
// XOR IS PREFERRED WHEN BOTH FAMILIES WOULD WORK: mode[k] is set only where t
// disagrees. The choice is canonical rather than free — it is what makes a
// bijective mapping route with no force stages, and therefore what makes the
// store predicate below a statement about mode bits.
//
// ---------------------------------------------------------------------
// THE TWO DIRECTIONS ARE NOT SYMMETRIC
//
// LOADS additionally need ONE shared row: the read side drives a single row
// address broadcast to all banks, so every active lane must lie in the same
// bank row. The comparison is on the FULL 25 bits above the bank field, the
// out-of-scratchpad bits included, so an access straddling the scratchpad's
// end is not mistaken for a row-uniform one. Row uniformity plus routability
// gives bank-conflict degree 1 for free.
//
// STORES carry a row per lane in the write network's record, so rows are free
// when the mapping is bijective. A store is fast iff
//
//   t agrees on EVERY bit (all-XOR, hence bijective: no bank hosts two lanes,
//                          and each takes its own record's row), OR
//   the load condition (routable and row-uniform: colliding lanes share the
//                       one row, and the merge picks the winner).
//
// Both arms are degree 1 by construction. A force-bit mapping with per-lane
// rows takes the word-serial path whether or not its degree happens to be 1 —
// the narrowing that removes the collision-group row compare from this cone
// entirely.
//
// ---------------------------------------------------------------------
// THE CONTROL VALUES ARE AND-ORs, NOT MUXES. Where a fast verdict holds, the
// active lanes agree on whichever field the control is taken from, so "the
// agreed value" is just "1 iff some active lane has the bit set" — a single
// reduction per bit, with no leader selection and no 32:1 mux. Where the
// verdict does not hold the values are don't-care, which is what makes that
// legal: the consumer takes the word-serial path and never applies them.
// shared_row and shared_oob follow the same rule against the row-uniformity
// fold.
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

    // The verdict and the network controls that realize it (COMBINATIONAL).
    output smem_pkg::smem_route_verdict_t                   verdict
);

    localparam int LANES  = smem_pkg::LANES;         // 32
    localparam int WIDX_W = smem_pkg::WORD_IDX_W;    // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;    // 5
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;    // 8
    // The word above its bank field: row bits plus the out-of-scratchpad bits.
    localparam int HI_W   = WIDX_W - SEL_W;          // 25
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

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gl;
    genvar gk;
    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_bank_bit
        for (gl = 0; gl < LANES; gl++) begin : g_bank_lane
            // Bit gk of this lane's own index, a hardwired constant: t(l)'s
            // bit is the bank bit with that constant XORed in, so the "XOR
            // control the lane would need" costs an inverter at most.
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
    endgenerate

    // ---- the per-bit disagreement folds -------------------------------------
    logic [SEL_W-1:0] t_dis;
    logic [SEL_W-1:0] bank_dis;
    logic [HI_W-1:0]  hi_dis;

    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_dis5
        assign t_dis[gk]    = (|(active & t_col[gk]))
                           && (|(active & ~t_col[gk]));
        assign bank_dis[gk] = (|(active & bank_col[gk]))
                           && (|(active & ~bank_col[gk]));
    end
    for (gk = 0; gk < HI_W; gk++) begin : g_dis25
        assign hi_dis[gk] = (|(active & hi_col[gk]))
                         && (|(active & ~hi_col[gk]));
    end
    endgenerate

    logic routable;
    logic hi_uniform;
    assign routable   = ((t_dis & bank_dis) == '0);
    assign hi_uniform = (hi_dis == '0);

    // ---- the verdict --------------------------------------------------------
    assign verdict.fast_load  = routable && hi_uniform;
    assign verdict.fast_store = (t_dis == '0) || (routable && hi_uniform);

    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_ctrl
        assign verdict.mode[gk]  = t_dis[gk];
        assign verdict.value[gk] = t_dis[gk] ? (|(active & bank_col[gk]))
                                             : (|(active & t_col[gk]));
    end
    for (gk = 0; gk < ROW_W; gk++) begin : g_shared_row
        assign verdict.shared_row[gk] = |(active & hi_col[gk]);
    end
    endgenerate

    assign verdict.shared_oob = |(active & lane_oob);

endmodule
