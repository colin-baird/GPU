// smem_route_detect — the scratchpad's routability detector (spec §5.7). Combinational:
// from a warp access's active mask and lane word indices it computes the folds that decide
// whether the butterfly networks route the access in one bank cycle per lane phase, and
// the network controls that realize it. It emits the folds, not the verdict: smem_unit
// registers them at the push edge and combines them a cycle later (its arm_* terms).
// Sim mirror: smem_fixed_mapping_fast_path() (sim/src/timing/shared_memory_unit.cpp),
// whose verdict that combine reproduces bit for bit: same full word indices, same
// active-lane-only folds, same per-phase row rule.
//
// The family, per bank-index bit k, with t(l) = bank(l) ^ (l & (BANKS-1)): bit k is
// realizable iff the active lanes agree on t(l)[k] (an XOR stage) or on bank(l)[k] (a
// force stage); an access is routable iff no bit disagrees on both. A bit disagrees iff
// some active lane has it set and another has it clear. XOR is preferred where both
// work, so t_dis is the stage mode and a bijective mapping routes with no force stage.
// A load also needs one bank row per phase, since the read side drives one row to every
// bank per service cycle; rows compare on all bits above the bank field, so an access
// straddling the scratchpad's end is never row-uniform. A store carries a row per lane,
// so it is fast iff t agrees on every bit (all-XOR: bijective within a phase) or the
// load condition holds.
//
// Ports, both COMBINATIONAL: `active` and `lane_word` are the pushed entry's fields;
// `partial` is the smem_pkg::smem_route_partial_t record.
//
// Invariants:
//   1. The t and bank folds run over every active lane, not per phase: one control set
//      serves every phase of the access (spec §5.7).
//   2. The row folds and shared_row / shared_oob run per phase over that phase's lanes;
//      an empty phase reads uniform at row 0, as the sim's unseeded phase does.
//   3. Control values are ORs over the active lanes: exact wherever the fast verdict
//      holds, don't-care elsewhere because the consumer then takes the word-serial path.
//   4. Inactive lanes (§2.6) enter no fold; a zero mask (excluded by §2.6) reads as agreeing.
module smem_route_detect (
    // The pushed access. lane_word: lane i's word index (byte_addr >> 2) at
    // [i*WORD_IDX_W +: WORD_IDX_W], meaningful for every active lane.
    input  logic [smem_pkg::LANES-1:0]                      active,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0] lane_word,

    // The folds and the network controls; the consumer registers the whole record.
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
    // Word-index split at the scratchpad boundary (smem_pkg, beside OOB_BYTES).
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

    // genvars declared outside the loop headers (multi-frontend subset rule).
    genvar gl;
    genvar gk;
    genvar gp;
    generate
    for (gk = 0; gk < SEL_W; gk++) begin : g_bank_bit
        for (gl = 0; gl < LANES; gl++) begin : g_bank_lane
            // Bit gk of the lane's own index, a constant: t(l)[gk] is the bank bit
            // XOR that constant, an inverter at most.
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
    // t / bank fold over the whole mask; the row folds per phase (invariants 1-2).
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
    // Every disagreement mask travels raw; the consumer's combine is a few gates.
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
