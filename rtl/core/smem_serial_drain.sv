// smem_serial_drain — one election of the scratchpad's word-serial drain (spec §5.7), as
// two combinational halves; the consumer (smem_unit) owns every register, including the
// one between the halves.
//   GATHER  name the word this election serves: the lowest-indexed residual lane's word
//           (`leader_word`) and its range verdict (`leader_oob`).
//   SERVE   given that word back, registered, on `lw_word`, name the lanes it retires
//           (`serve`): every residual lane whose word equals it.
// One word per election, so the slow path is the fast datapath run serially: one shared
// read row, one bank enabled, one write record routed.
// Sim mirror: smem_distinct_word_count() (sim/src/timing/shared_memory_unit.cpp); one
// election is one iteration of its lowest-holder rule.
//
// Ports, all COMBINATIONAL: residual, lane_word and lane_oob are the consumer's committed
// drain state; the consumer registers leader_word and returns it as lw_word.
//
// Invariants:
//   1. lw_word is the registered leader_word (smem_unit lw_word_q, qualified by
//      lw_valid_q); wiring leader_word straight in would chain both halves in one period.
//   2. Given 1, serve is a subset of residual, and residual != 0 implies serve != 0.
//   3. Iterating residual <= residual & ~serve retires each distinct word exactly once,
//      so the election count is the distinct-word count over the active lanes.
//   4. Out-of-range lanes lead and merge like any other, keeping the count bit-exact with
//      the sim; the consumer suppresses their bank access using leader_oob.
//   5. The duplicate-word store winner is not elected here: the consumer elects it a rank
//      later, off the registered serve mask.
//   6. Inactive lanes (§2.6) never enter residual.
module smem_serial_drain (
    // Read by both halves; unchanged across the two cycles of one election.
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W]. lane_oob: lane i's
    // word lies outside the scratchpad.
    input  logic [smem_pkg::LANES-1:0]                      residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0] lane_word,
    input  logic [smem_pkg::LANES-1:0]                      lane_oob,

    // GATHER half out: valid while residual is non-empty, zero otherwise. The
    // word's low bits are its bank and row, which the consumer slices.
    output logic [smem_pkg::WORD_IDX_W-1:0]                 leader_word,
    output logic                                            leader_oob,

    // SERVE half in: the previous cycle's leader_word, registered (invariant 1).
    input  logic [smem_pkg::WORD_IDX_W-1:0]                 lw_word,

    // SERVE half out: the lanes this election retires, the leader and its merges.
    output logic [smem_pkg::LANES-1:0]                      serve
);

    localparam int LANES  = smem_pkg::LANES;         // 32
    localparam int WIDX_W = smem_pkg::WORD_IDX_W;    // 30

    // ---- GATHER: leader election -------------------------------------------
    logic [LANES-1:0] leader_oh;

    // genvars declared outside the loop headers (multi-frontend subset rule).
    genvar gi;
    genvar gw;
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_leader
        if (gi == 0) begin : g_first
            assign leader_oh[gi] = residual[0];
        end else begin : g_rest
            assign leader_oh[gi] = residual[gi] && (residual[gi-1:0] == '0);
        end
    end
    endgenerate

    // ---- GATHER: the leader's word, as an AND-OR over the one-hot ----------
    generate
    for (gw = 0; gw < WIDX_W; gw++) begin : g_leader_word
        logic [LANES-1:0] word_col;
        for (gi = 0; gi < LANES; gi++) begin : g_word_col
            assign word_col[gi] = lane_word[gi*WIDX_W + gw];
        end
        assign leader_word[gw] = |(leader_oh & word_col);
    end
    endgenerate

    assign leader_oob = |(leader_oh & lane_oob);

    // ---- SERVE: broadcast merge against the REGISTERED leader word ---------
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_serve
        assign serve[gi] = residual[gi]
                        && (lane_word[gi*WIDX_W +: WIDX_W] == lw_word);
    end
    endgenerate

endmodule
