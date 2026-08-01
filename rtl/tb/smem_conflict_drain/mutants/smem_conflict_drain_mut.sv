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
//   MUT_MERGE_ROW_FIELD  The merge compares the elected word's ROW FIELD
//                        instead of the full word. Since the bank is a field OF
//                        the word, this is indistinguishable for any two words
//                        inside the scratchpad — it diverges only above the row
//                        field, i.e. exactly for the out-of-range words
//                        smem_pkg's header says must not be aliased together.
//                        Two distinct out-of-range words in one bank fuse into
//                        one step and the access is charged one cycle too few.
//   MUT_LEADER_HIGHEST   Leader election sweeps descending, so a bank is
//                        spoken for by its HIGHEST-indexed residual lane. The
//                        step COUNT is completely unchanged — a bank's residual
//                        words retire one per step whichever lane speaks for
//                        them — so only a check on WHICH lanes retire, and on
//                        the bank_lane the crossbar is steered by, sees it.
//   MUT_ELECT_IN_RANGE_ONLY
//                        Election skips lanes whose word lies outside the
//                        scratchpad, on the reasoning that such a lane performs
//                        no bank access anyway. It is the consumer that
//                        suppresses that access; here the lane simply never
//                        retires, so an all-out-of-range access elects nobody,
//                        `serve` is zero with a non-empty residual, and the
//                        drain never terminates.
module smem_conflict_drain_mut (
    // Step inputs (COMBINATIONAL: the consumer's committed drain state).
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W], meaningful for every
    // residual lane.
    input  logic [smem_pkg::LANES-1:0]                        residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   lane_word,

    // Lanes retiring this step (COMBINATIONAL: leaders plus their merges).
    output logic [smem_pkg::LANES-1:0]                        serve,

    // Per-bank routing for this step (COMBINATIONAL). Valid only for banks
    // set in bank_sel; every other bank's slices read zero.
    output logic [smem_pkg::BANKS-1:0]                        bank_sel,
    output logic [smem_pkg::BANKS*smem_pkg::WORD_IDX_W-1:0]   bank_word,
    output logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]   bank_row,
    output logic [smem_pkg::BANKS*smem_pkg::LANE_W-1:0]       bank_lane
);

    localparam int LANES  = smem_pkg::LANES;       // 32
    localparam int BANKS  = smem_pkg::BANKS;       // 32
    localparam int WORD_W = smem_pkg::WORD_IDX_W;  // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;  // 5
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;  // 8
    localparam int LANE_W = smem_pkg::LANE_W;      // 5

    // ---- per-lane views ----------------------------------------------------
    logic [WORD_W-1:0] lane_w [LANES];
    logic [SEL_W-1:0]  lane_b [LANES];

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
        assign lane_w[gl] = lane_word[gl*WORD_W +: WORD_W];
        assign lane_b[gl] = lane_w[gl][SEL_W-1:0];
    end
    endgenerate

    // ---- the step ----------------------------------------------------------
    // Both sweeps run in one block, in order: the merge sweep reads the
    // election's result, which is what makes a merged lane's leader already
    // final when it is compared against.
    logic [WORD_W-1:0] sel_word [BANKS];
    logic [LANE_W-1:0] sel_lane [BANKS];

    always_comb begin
        serve    = '0;
        bank_sel = '0;
        for (int b = 0; b < BANKS; b++) begin
            sel_word[b] = '0;
            sel_lane[b] = '0;
        end

        // Leader election, ascending so the lowest-indexed residual lane in a
        // bank claims it.
`ifdef MUT_LEADER_HIGHEST
        for (int i = LANES - 1; i >= 0; i--) begin
`else
        for (int i = 0; i < LANES; i++) begin
`endif
`ifdef MUT_ELECT_IN_RANGE_ONLY
            if (residual[i] && !bank_sel[lane_b[i]]
                && (lane_w[i][WORD_W-1:$clog2(smem_pkg::SIZE_WORDS)] == '0)) begin
`else
            if (residual[i] && !bank_sel[lane_b[i]]) begin
`endif
                bank_sel[lane_b[i]] = 1'b1;
                sel_word[lane_b[i]] = lane_w[i];
                sel_lane[lane_b[i]] = i[LANE_W-1:0];
                serve[i]            = 1'b1;
            end
        end

        // Broadcast merge: same word as the lane's own bank leader.
`ifdef MUT_NO_BROADCAST
`elsif MUT_MERGE_ROW_FIELD
        for (int i = 0; i < LANES; i++) begin
            if (residual[i] && !serve[i] && bank_sel[lane_b[i]]
                && (sel_word[lane_b[i]][SEL_W +: ROW_W] == lane_w[i][SEL_W +: ROW_W])) begin
                serve[i] = 1'b1;
            end
        end
`else
        for (int i = 0; i < LANES; i++) begin
            if (residual[i] && !serve[i] && bank_sel[lane_b[i]]
                && (sel_word[lane_b[i]] == lane_w[i])) begin
                serve[i] = 1'b1;
            end
        end
`endif
    end

    // ---- flattened routing out ---------------------------------------------
    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        assign bank_word[gb*WORD_W +: WORD_W] = sel_word[gb];
        assign bank_row [gb*ROW_W  +: ROW_W ] = sel_word[gb][SEL_W +: ROW_W];
        assign bank_lane[gb*LANE_W +: LANE_W] = sel_lane[gb];
    end
    endgenerate

endmodule
