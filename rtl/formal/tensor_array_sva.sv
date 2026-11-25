// tensor_array_sva — bound-in checker for tensor_array (rtl/formal: never
// synthesized; attached by tensor_array_bind.sv, which is added only to the
// Verilated TB sources). The valid/idx models below are deliberately
// independent re-implementations of the DUT's pipes, so a shared bug is
// caught by the diverse structure rather than mirrored.
//
// EVERYTHING IS STATED AT THE PORT. The checker keeps its own beat counter,
// derived from a_row_valid_q alone, rather than reading the unit's cnt_q, so
// the run structure is restated at the edge the contract is written for and
// independently of the DUT's sequencing.
module tensor_array_sva
    import tensor_pkg::*;
(
    input logic                                 clk,
    input logic                                 rst_n,
    input logic [TENSOR_ARRAY_DIM-1:0]          stall,
    input logic                                 a_row_valid_q,
    input logic                                 out_row_valid_q,
    input logic [3:0]                           out_row_idx_q,
    input logic                                 out_row_last_q,
    input logic [TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q
);

    // THE FREEZE IS A REPLICA VECTOR. `stall` arrives as one copy per
    // dot-product unit, every bit carrying the same registered level, so the
    // properties below are stated on that level. That the copies agree is
    // asserted directly beneath: a driver that froze only some units would
    // leave the rest advancing while every latency property here still held.
    logic stall_level;
    assign stall_level = stall[0];

    a_stall_uniform: assert property (@(posedge clk) disable iff (!rst_n)
        (stall == '0) || (stall == '1));

    // Independent restatement of tensor_array's LAT, measured at the PORT: the
    // input stage, the multiplier's three registers and the adder tree's two
    // ranks. Deliberately not derived from the DUT's own localparam.
    localparam int LAT = 1 + 3 + 2;

    // ---- shadow beat counter, taken off the port valid ---------------------
    // Position within a run: it advances on every accepted beat cycle and
    // wraps at the run's last row, so a run of the wrong LENGTH shows up as a
    // counter that is non-zero on a cycle with no beat.
    logic [3:0] sh_a_cnt_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_a_cnt_q <= 4'd0;
        end else if (!stall_level && a_row_valid_q) begin
            sh_a_cnt_q <= sh_a_cnt_q + 4'd1;
        end
    end

    // Boundary-contract assumption, asserted against the driver: once a
    // 16-beat run starts, it is contiguous on accepted (non-stall) cycles.
    a_arun_contiguous: assert property (@(posedge clk) disable iff (!rst_n)
        (!stall_level && sh_a_cnt_q != 4'd0) |-> a_row_valid_q);

    // Independent latency model: out_row_valid_q is the PORT's a_row_valid_q
    // delayed exactly LAT accepted cycles; idx rides the same delay.
    logic [LAT-1:0] vmodel_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vmodel_q <= '0;
        end else if (!stall_level) begin
            vmodel_q <= {vmodel_q[LAT-2:0], a_row_valid_q};
        end
    end
    // no-reset: index model is only compared under the (reset) valid model.
    logic [3:0] imodel_q [LAT];
    always_ff @(posedge clk) begin
        if (!stall_level) begin
            imodel_q[0] <= sh_a_cnt_q;
            for (int i = 1; i < LAT; i++) begin
                imodel_q[i] <= imodel_q[i - 1];
            end
        end
    end
    p_out_latency: assert property (@(posedge clk) disable iff (!rst_n)
        out_row_valid_q == vmodel_q[LAT-1]);
    p_out_idx: assert property (@(posedge clk) disable iff (!rst_n)
        out_row_valid_q |-> (out_row_idx_q == imodel_q[LAT-1]));
    p_out_last: assert property (@(posedge clk) disable iff (!rst_n)
        out_row_valid_q |-> (out_row_last_q == (out_row_idx_q == 4'd15)));

    // Freeze contract: a stalled cycle leaves every committed output
    // unchanged (the frozen-unit discipline the orchestrator relies on).
    p_stall_hold: assert property (@(posedge clk) disable iff (!rst_n)
        $past(stall_level) |-> ($stable(out_row_valid_q) && $stable(out_row_idx_q)
                          && $stable(out_row_last_q) && $stable(out_row_data_q)));

    // No X on committed outputs when valid. Vacuous under Verilator's
    // 2-state runtime (the x-assign 0/unique double-run is the sim-side X
    // gate); meaningful once SymbiYosys / 4-state tools consume this file.
    p_out_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        out_row_valid_q |-> !$isunknown({out_row_idx_q, out_row_last_q, out_row_data_q}));

endmodule
