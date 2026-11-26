// tensor_array_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_array.sv, selected by a
// compile-time define. TB-only: never in a synthesis or lint file list, and the module name
// differs from the real unit's.
//
// Outside the mutation points the body is the unit's, character for character, and with
// no MUT_ define set it is behaviorally the unit; rtl/tb/mutant_drift_guard.py checks that
// mechanically by collapsing every `ifdef MUT_* construct to its `else arm. MUT_DPU is
// defined in every build of the gate: it only selects tensor_dpu_mut (the same directory),
// whose own mutation points are catalogued there.
//
// Each arm models one plausible bug and names the scenario of tb_tensor_array_common.h
// that kills it (the registration in rtl/cmake/tensor_smem.cmake is the binding list).
//
//   MUT_CNT_NO_RESET   The beat counter has no reset: a reset in the middle of a run
//                      leaves the next run counted from the stale phase, so its commit
//                      lands on the wrong beat (tensor_core_cluster note, invariant 7).
//   MUT_CNT_NO_FREEZE  The beat counter advances on a frozen beat, so a freeze during a
//                      run shifts every later row index and commit.
//   MUT_COMMIT_NO_FREEZE
//                      The commit register is not freeze-gated: on a frozen commit cycle
//                      it re-samples the held port (row 1, not row 0) and drops the commit.
//   MUT_COMMIT_LATE    The commit taken one beat late (after row 1's beat), so row 0 meets
//                      the previous weights and the plane is read on a garbage cycle.
//   MUT_SLOT_AT_COMMIT The slot is captured on the commit edge instead of with row 0's
//                      beat, so the commit reads the previous run's slot.
//   MUT_A_IN_NO_FREEZE The activation input stage captures a held beat on a frozen cycle:
//                      the row in the stage is lost and the held one duplicated.
//   MUT_SLOT_OR_ZERO   The slot select ORs slot 0's column into every selection.
//   MUT_SLOT_OFF_BY_ONE
//                      The slot select names the next slot.
//   MUT_W_TRANSPOSED   The plane is read as B[j][k] for B[k][j].
//   MUT_COMMIT_AT_PORT The weight capture is driven off the port beat rather than the
//                      input stage: the plane is read on row 0's beat, one cycle early.
//   MUT_VLD_NO_RESET   The valid pipe has no reset: rows in flight at a reset surface after.
//   MUT_VLD_NO_FREEZE  The valid pipe shifts on a frozen cycle.
//   MUT_VLD_SHORT      The output valid taken one stage short (L - 1).
//   MUT_META_SHORT     The row-index pipe one stage shorter than the valid pipe.
//   MUT_LAST_ON_14     The last flag marked on index DIM - 2.
module tensor_array_mut #(
    parameter int unsigned SLOTS     = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    parameter int unsigned A_IN_REPL = 4
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Activation beats and the tile's slot (REGISTERED forward).
    input  logic                                             a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]           a_row_data_q,
    input  logic [$clog2(SLOTS)-1:0]                         a_row_slot_q,

    // Weight planes, one per slot (REGISTERED forward).
    input  logic [SLOTS*tensor_pkg::TENSOR_ARRAY_DIM*tensor_pkg::TENSOR_ROW_BITS-1:0] w_plane_q,

    // Output rows (REGISTERED forward): one row of DIM signed PSUM_W-bit lanes per cycle.
    output logic                                             out_row_valid_q,
    output logic [$clog2(tensor_pkg::TENSOR_ARRAY_DIM)-1:0]  out_row_idx_q,
    output logic                                             out_row_last_q,
    output logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q,

    // Global freeze (REGISTERED backward), high on the frozen cycle; one replica per DPU.
    input  logic [tensor_pkg::TENSOR_ARRAY_DIM-1:0]          stall
);

    localparam int DIM      = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W    = tensor_pkg::TENSOR_ACT_W;
    localparam int ROW_W    = tensor_pkg::TENSOR_ROW_BITS;
    localparam int PSUM_W   = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    localparam int LAT      = tensor_pkg::TENSOR_ARRAY_LAT;
    localparam int PLANE_W  = DIM * ROW_W;
    localparam int SLOT_W   = $clog2(SLOTS);
    localparam int CNT_W    = $clog2(DIM);
    localparam int BANK_SPAN = DIM / A_IN_REPL;
    localparam logic [CNT_W-1:0] CNT_ONE  = CNT_W'(1);
    localparam logic [CNT_W-1:0] CNT_LAST = CNT_W'(DIM - 1);

    // Elaboration guard: invariant 5, and LAT's IN_STAGE 1 / MAC_PIPE 3 match the built ranks.
    localparam int BAD_SHAPE = (DIM < 2 || (1 << CNT_W) != DIM || SLOTS < 2 || A_IN_REPL < 1
                                || (BANK_SPAN * A_IN_REPL) != DIM
                                || tensor_pkg::TENSOR_ARRAY_IN_STAGE != 1
                                || tensor_pkg::TENSOR_MAC_PIPE != 3) ? 1 : 0;
    generate
    if (BAD_SHAPE != 0) begin : g_shape_guard
        tensor_array_needs_pow2_dim_dividing_repl_one_in_stage_three_mac_regs u_static_assert ();
    end
    endgenerate

    // The array's own ranks take replica 0; DPU j takes replica j.
    logic tick_en;
    assign tick_en = !stall[0];

    // ---- port-side beat counter: the index of the beat on the port ------------
    logic [CNT_W-1:0] cnt_q;
    always_ff @(posedge clk) begin
`ifdef MUT_CNT_NO_RESET
        if (1'b0) begin
            cnt_q <= '0;
`else
        if (!rst_n) begin
            cnt_q <= '0;
`endif
`ifdef MUT_CNT_NO_FREEZE
        end else if (a_row_valid_q) begin
            cnt_q <= cnt_q + CNT_ONE;
`else
        end else if (tick_en && a_row_valid_q) begin
            cnt_q <= cnt_q + CNT_ONE;
`endif
        end
    end

    // ---- input stage (cycle +1) -----------------------------------------------
    // Per-DPU replicas of the weight commit (the row-0 marker) and the slot select: each
    // drives one DPU's slot mux and DIM weight-register enables.
    (* dont_touch = "yes" *) logic [DIM-1:0] commit_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            commit_q <= '0;
`ifdef MUT_COMMIT_NO_FREEZE
        end else begin
`else
        end else if (tick_en) begin
`endif
`ifdef MUT_COMMIT_LATE
            commit_q <= {DIM{a_row_valid_q && (cnt_q == CNT_ONE)}};
`else
            commit_q <= {DIM{a_row_valid_q && (cnt_q == '0)}};
`endif
        end
    end

    // no-reset: slot_q is read only through commit_q (reset above).
    (* dont_touch = "yes" *) logic [DIM*SLOT_W-1:0] slot_q;
    always_ff @(posedge clk) begin
`ifdef MUT_SLOT_AT_COMMIT
        if (tick_en && commit_q[0]) begin
            slot_q <= {DIM{a_row_slot_q}};
`else
        if (tick_en && a_row_valid_q) begin
            slot_q <= {DIM{a_row_slot_q}};
`endif
        end
    end

    // Activation banks: A_IN_REPL replicas, each feeding DIM / A_IN_REPL DPUs.
    // no-reset: products are qualified by vld_pipe_q.
    (* dont_touch = "yes" *) logic [A_IN_REPL*ROW_W-1:0] a_in_q;
    always_ff @(posedge clk) begin
`ifdef MUT_A_IN_NO_FREEZE
        if (a_row_valid_q) begin
            a_in_q <= {A_IN_REPL{a_row_data_q}};
`else
        if (tick_en && a_row_valid_q) begin
            a_in_q <= {A_IN_REPL{a_row_data_q}};
`endif
        end
    end

    // ---- DIM dot-product units behind their slot selects ----------------------
    genvar gj;
    genvar gk;
    genvar gs;
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_dpu
        localparam int BANK = gj / BANK_SPAN;

        // Slot select: column gj of the committed slot's plane, combinational into the
        // multipliers' weight registers.
        logic [SLOT_W-1:0]      slot;
        logic [SLOTS-1:0]       slot_hit;
        logic [SLOTS*ROW_W-1:0] w_col_s;
        logic [ROW_W-1:0]       w_col;
        assign slot = slot_q[gj*SLOT_W +: SLOT_W];

        for (gs = 0; gs < SLOTS; gs++) begin : g_slot
            localparam int                SI   = gs;
            localparam logic [SLOT_W-1:0] SIDX = SI[SLOT_W-1:0];
`ifdef MUT_SLOT_OR_ZERO
            assign slot_hit[gs] = (slot == SIDX) || (SI == 0);
`elsif MUT_SLOT_OFF_BY_ONE
            assign slot_hit[gs] = (slot == SIDX + SLOT_W'(1));
`else
            assign slot_hit[gs] = (slot == SIDX);
`endif
            for (gk = 0; gk < DIM; gk++) begin : g_row
                assign w_col_s[gs*ROW_W + gk*ACT_W +: ACT_W] =
`ifdef MUT_W_TRANSPOSED
                    w_plane_q[gs*PLANE_W + gj*ROW_W + gk*ACT_W +: ACT_W];
`else
                    w_plane_q[gs*PLANE_W + gk*ROW_W + gj*ACT_W +: ACT_W];
`endif
            end
        end

        always_comb begin
            w_col = '0;
            for (int unsigned s = 0; s < SLOTS; s++) begin
                w_col = w_col | ({ROW_W{slot_hit[s]}} & w_col_s[s*ROW_W +: ROW_W]);
            end
        end

        logic signed [PSUM_W-1:0] sum;
`ifdef MUT_DPU
        tensor_dpu_mut u_dpu (
`else
        tensor_dpu u_dpu (
`endif
            .clk     (clk),
            .tick_en (!stall[gj]),
`ifdef MUT_COMMIT_AT_PORT
            .w_commit(a_row_valid_q && (cnt_q == '0)),
`else
            .w_commit(commit_q[gj]),
`endif
            .a_row   (a_in_q[BANK*ROW_W +: ROW_W]),
            .w_col   (w_col),
            .sum_q   (sum)
        );
        assign out_row_data_q[gj*PSUM_W +: PSUM_W] = sum;
    end
    endgenerate

    // ---- valid and row-index pipes --------------------------------------------
    // Reset-qualified valid pipeline, THE qualifier for every no-reset datapath register in
    // this unit and in tensor_dpu; bit 0 is the input-stage valid.
    logic [LAT-1:0] vld_pipe_q;
    always_ff @(posedge clk) begin
`ifdef MUT_VLD_NO_RESET
        if (1'b0) begin
            vld_pipe_q <= '0;
`else
        if (!rst_n) begin
            vld_pipe_q <= '0;
`endif
`ifdef MUT_VLD_NO_FREEZE
        end else begin
            vld_pipe_q <= {vld_pipe_q[LAT-2:0], a_row_valid_q};
`else
        end else if (tick_en) begin
            vld_pipe_q <= {vld_pipe_q[LAT-2:0], a_row_valid_q};
`endif
        end
    end
`ifdef MUT_VLD_SHORT
    assign out_row_valid_q = vld_pipe_q[LAT-2];
`else
    assign out_row_valid_q = vld_pipe_q[LAT-1];
`endif

    // Row index and last flag ride a matching pipe (no-reset: qualified by out_row_valid_q).
    logic [CNT_W:0] meta_out;
    pipe_delay #(
        .WIDTH(CNT_W + 1),
`ifdef MUT_META_SHORT
        .DEPTH(LAT - 1)
`else
        .DEPTH(LAT)
`endif
    ) u_meta (
        .clk(clk),
        .en (tick_en),
`ifdef MUT_LAST_ON_14
        .d  ({(cnt_q == CNT_LAST - CNT_ONE), cnt_q}),
`else
        .d  ({(cnt_q == CNT_LAST), cnt_q}),
`endif
        .q  (meta_out)
    );
    assign out_row_idx_q  = meta_out[CNT_W-1:0];
    assign out_row_last_q = meta_out[CNT_W];

endmodule
