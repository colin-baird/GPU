// smem_conflict_drain_mut — DELIBERATELY BROKEN copies of
// rtl/core/smem_conflict_drain.sv, selected by a compile-time define. TB-only:
// this file is never in a synthesis or lint file list, and the module name
// differs from the real unit's so the two can never be confused for one
// another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the unit's contract, and each is registered as an expect-fail
// CTest naming the scenario that must catch it. Without them, a suite that
// checked nothing would look exactly like a suite that checked everything.
//
// Outside the mutation points the body is the unit's, CHARACTER FOR CHARACTER,
// and with no define set it is behaviorally the unit — so a mutation arm
// differs from the real thing in one place only, and the scenario that fails
// names the clause that broke rather than "something about this file is
// different". The no-define build is registered as its own CTest for exactly
// that reason, and rtl/tb/mutant_drift_guard.py checks the character-for-
// character claim mechanically: it collapses every `ifdef MUT_* construct to
// its `else arm and diffs the result against the unit, so a campaign that
// edits the unit without regenerating this copy goes red instead of leaving
// vacuous gates behind.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif, or as an `ifdef with no `else where it only ADDS code.
// The guard refuses any other shape.
//
//   MUT_NO_BROADCAST     The broadcast merge deleted, leaving leader election
//                        alone. Every step still serves one distinct word per
//                        bank, so no bank is ever double-driven and every
//                        structural guarantee still holds — only the lanes that
//                        should have ridden along with their leader stay
//                        residual, turning a fully broadcast access from spec
//                        §5.7's one cycle into popcount(active_mask) of them.
//   MUT_MERGE_ROW_FIELD  The word-equality relation compares the elected word's
//                        ROW FIELD instead of the whole word above the bank
//                        field. Since the bank is a field OF the word, this is
//                        indistinguishable for any two words inside the
//                        scratchpad — it diverges only above the row field,
//                        i.e. exactly for the out-of-range words smem_pkg's
//                        header says must not be aliased together. Two distinct
//                        out-of-range words in one bank fuse into one step and
//                        the access is charged one cycle too few.
//   MUT_LEADER_HIGHEST   Leadership inverted: a bank is spoken for by its
//                        HIGHEST-indexed residual lane. The merge is widened to
//                        look in both directions so the cohort still rides
//                        along with its leader — without that the mutation
//                        would also hang the drain and stop testing the clause
//                        it names. The step COUNT is completely unchanged — a
//                        bank's residual words retire one per step whichever
//                        lane speaks for them — so only a check on WHICH lanes
//                        retire, and on the row and range verdict the elected
//                        word carries, sees it.
//   MUT_ELECT_IN_RANGE_ONLY
//                        Election skips lanes the consumer flagged out of
//                        range, on the reasoning that such a lane performs no
//                        bank access anyway. It is the consumer that suppresses
//                        that access, off bank_oob; here the lane simply never
//                        leads, so an all-out-of-range access elects nobody,
//                        `serve` is zero with a non-empty residual, and the
//                        drain never terminates. (Nothing needs to be said
//                        about the merge: equal words carry equal range
//                        verdicts, so an out-of-range lane can never merge onto
//                        an in-range leader.)
module smem_conflict_drain_mut (
    // Step inputs (COMBINATIONAL: the consumer's committed drain state).
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W], meaningful for every
    // residual lane. lane_oob: lane i's word lies outside the scratchpad.
    input  logic [smem_pkg::LANES-1:0]                        residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   lane_word,
    input  logic [smem_pkg::LANES-1:0]                        lane_oob,

    // Lanes retiring this step (COMBINATIONAL: leaders plus their merges).
    output logic [smem_pkg::LANES-1:0]                        serve,

    // Per-bank routing for this step (COMBINATIONAL). Valid only for banks
    // set in bank_sel; every other bank's slices read zero.
    output logic [smem_pkg::BANKS-1:0]                        bank_sel,
    output logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]   bank_row,
    output logic [smem_pkg::BANKS-1:0]                        bank_oob
);

    localparam int LANES  = smem_pkg::LANES;       // 32
    localparam int BANKS  = smem_pkg::BANKS;       // 32
    localparam int WORD_W = smem_pkg::WORD_IDX_W;  // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;  // 5
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;  // 8
    // The word above its bank field: row bits plus the out-of-scratchpad bits.
    localparam int HI_W   = WORD_W - SEL_W;        // 25

    // ---- per-lane views ----------------------------------------------------
    logic [WORD_W-1:0] lane_w  [LANES];
    logic [SEL_W-1:0]  lane_b  [LANES];
    logic [HI_W-1:0]   lane_hi [LANES];

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gi;
    genvar gj;
    genvar gb;
    genvar gr;
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_lane
        assign lane_w [gi] = lane_word[gi*WORD_W +: WORD_W];
        assign lane_b [gi] = lane_w[gi][SEL_W-1:0];
        assign lane_hi[gi] = lane_w[gi][SEL_W +: HI_W];
    end
    endgenerate

    // Transposed row bits: row_bit[r][i] is bit r of lane i's row field. The
    // transpose is what turns a bank's row into an AND-OR over that bank's
    // one-hot leader vector — 8 one-bit reductions, never a 30-bit mux.
    logic [LANES-1:0] row_bit [ROW_W];
    generate
    for (gr = 0; gr < ROW_W; gr++) begin : g_row_bit
        for (gi = 0; gi < LANES; gi++) begin : g_row_bit_lane
            assign row_bit[gr][gi] = lane_hi[gi][gr];
        end
    end
    endgenerate

    // ---- the static relation matrices --------------------------------------
    // Strictly lower triangular: the generate-if condition is constant, so the
    // upper half elaborates to tied zeros and costs no comparator at all. Only
    // the lower half is ever read (both consumers look strictly downward).
    logic [LANES-1:0] sb_lo [LANES];
    logic [LANES-1:0] eq_lo [LANES];

    generate
    for (gi = 0; gi < LANES; gi++) begin : g_rel_row
        for (gj = 0; gj < LANES; gj++) begin : g_rel_col
            if (gj < gi) begin : g_lower
                assign sb_lo[gi][gj] = (lane_b[gj] == lane_b[gi]);
`ifdef MUT_MERGE_ROW_FIELD
                assign eq_lo[gi][gj] = sb_lo[gi][gj]
                                    && (lane_hi[gj][ROW_W-1:0]
                                        == lane_hi[gi][ROW_W-1:0]);
`else
                assign eq_lo[gi][gj] = sb_lo[gi][gj]
                                    && (lane_hi[gj] == lane_hi[gi]);
`endif
            end else begin : g_upper
                assign sb_lo[gi][gj] = 1'b0;
                assign eq_lo[gi][gj] = 1'b0;
            end
        end
    end
    endgenerate

    // ---- the step ----------------------------------------------------------
    logic [LANES-1:0] leader;

`ifdef MUT_LEADER_HIGHEST
    // Leadership inverted, with the merge widened to both directions so the
    // cohort still finds its (now higher-indexed) leader.
    logic [LANES-1:0] sb_hi [LANES];
    logic [LANES-1:0] eq_hi [LANES];
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_rel_hi_row
        for (gj = 0; gj < LANES; gj++) begin : g_rel_hi_col
            if (gj > gi) begin : g_upper_hi
                assign sb_hi[gi][gj] = sb_lo[gj][gi];
                assign eq_hi[gi][gj] = eq_lo[gj][gi];
            end else begin : g_lower_hi
                assign sb_hi[gi][gj] = 1'b0;
                assign eq_hi[gi][gj] = 1'b0;
            end
        end
    end
    for (gi = 0; gi < LANES; gi++) begin : g_elect
        assign leader[gi] = residual[gi] && ((sb_hi[gi] & residual) == '0);
        assign serve [gi] = leader[gi]
                         || (residual[gi]
                             && (((eq_lo[gi] | eq_hi[gi]) & leader) != '0));
    end
    endgenerate
`elsif MUT_NO_BROADCAST
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_elect
        assign leader[gi] = residual[gi] && ((sb_lo[gi] & residual) == '0);
        assign serve [gi] = leader[gi];
    end
    endgenerate
`elsif MUT_ELECT_IN_RANGE_ONLY
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_elect
        assign leader[gi] = residual[gi] && !lane_oob[gi]
                         && ((sb_lo[gi] & residual) == '0);
        assign serve [gi] = leader[gi]
                         || (residual[gi] && ((eq_lo[gi] & leader) != '0));
    end
    endgenerate
`else
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_elect
        assign leader[gi] = residual[gi] && ((sb_lo[gi] & residual) == '0);
        assign serve [gi] = leader[gi]
                         || (residual[gi] && ((eq_lo[gi] & leader) != '0));
    end
    endgenerate
`endif

    // ---- per-bank routing ---------------------------------------------------
    // The bank decode happens once, per lane, in 1-bit logic; every per-bank
    // output is then an AND-OR over the resulting one-hot leader column. At
    // most one lane leads a bank, so the OR is exact rather than a priority.
    logic [BANKS-1:0] lane_bm [LANES];
    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            lane_bm[i]             = '0;
            lane_bm[i][lane_b[i]]  = 1'b1;
        end
    end

    logic [LANES-1:0] bank_leader [BANKS];

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        for (gi = 0; gi < LANES; gi++) begin : g_bank_col
            assign bank_leader[gb][gi] = leader[gi] && lane_bm[gi][gb];
        end
        assign bank_sel[gb] = |bank_leader[gb];
        assign bank_oob[gb] = |(bank_leader[gb] & lane_oob);
        for (gr = 0; gr < ROW_W; gr++) begin : g_row
            assign bank_row[gb*ROW_W + gr] = |(bank_leader[gb] & row_bit[gr]);
        end
    end
    endgenerate

endmodule
