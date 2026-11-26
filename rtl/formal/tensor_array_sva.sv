// tensor_array_sva — bound-in checker for tensor_array (rtl/formal: never
// synthesized; attached by tensor_array_bind.sv, which is added only to the
// Verilated TB sources). The valid/idx models below are deliberately
// independent re-implementations of the DUT's pipes, so a shared bug is
// caught by the diverse structure rather than mirrored.
//
// STATED AT THE PORT WHERE THE CONTRACT IS. The checker keeps its own beat
// counter and run state, derived from a_row_valid_q, a_row_slot_q and the
// freeze alone, rather than reading the unit's sequencing. Three inputs are
// INTERNAL and bound from inside the unit: commit_q (the weight-commit
// replicas), slot_q (the slot-select replicas) and cnt_q (the beat counter).
// The commit has no port of its own, so its placement can only be stated on
// the register that drives every weight-capture enable, and the counter is
// the state the cluster's row-phase argument rests on (tensor_core_cluster
// design note, invariant 7); each is compared against the port-derived shadow.
module tensor_array_sva
    import tensor_pkg::*;
#(
    parameter int unsigned SLOTS = TENSOR_STAGE_PAIR_SLOTS
) (
    input logic                                         clk,
    input logic                                         rst_n,
    input logic [TENSOR_ARRAY_DIM-1:0]                  stall,
    input logic                                         a_row_valid_q,
    input logic [$clog2(SLOTS)-1:0]                     a_row_slot_q,
    input logic                                         out_row_valid_q,
    input logic [3:0]                                   out_row_idx_q,
    input logic                                         out_row_last_q,
    input logic [TENSOR_ARRAY_OUT_ROW_BITS-1:0]         out_row_data_q,
    // Internal (see above).
    input logic [TENSOR_ARRAY_DIM-1:0]                  commit_q,
    input logic [TENSOR_ARRAY_DIM*$clog2(SLOTS)-1:0]    slot_q,
    input logic [3:0]                                   cnt_q
);

    localparam int SLOT_W = $clog2(SLOTS);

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

    // An accepted beat: a valid beat on an unfrozen cycle.
    logic beat;
    assign beat = !stall_level && a_row_valid_q;

    // ---- shadow run state, taken off the port ------------------------------
    // Position within a run: it advances on every accepted beat and wraps at
    // the run's last row, so a run of the wrong LENGTH shows up as a counter
    // that is non-zero on a cycle with no beat. sh_slot_q is the slot row 0
    // was presented with; sh_due_q marks the cycle after an accepted row 0
    // until the next unfrozen cycle (the commit cycle, held across a freeze);
    // sh_caps_q counts weight captures since the run's row 0; sh_abut_q marks
    // the unfrozen cycle after an accepted last beat; sh_fresh_q holds from
    // reset to the first accepted beat.
    logic [3:0]        sh_a_cnt_q;
    logic [SLOT_W-1:0] sh_slot_q;
    logic              sh_due_q;
    logic [1:0]        sh_caps_q;
    logic              sh_abut_q;
    logic              sh_fresh_q;
    logic              capture;
    assign capture = !stall_level && commit_q[0];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_a_cnt_q <= 4'd0;
            sh_slot_q  <= '0;
            sh_due_q   <= 1'b0;
            sh_caps_q  <= 2'd0;
            sh_abut_q  <= 1'b0;
            sh_fresh_q <= 1'b1;
        end else if (!stall_level) begin
            sh_due_q  <= a_row_valid_q && (sh_a_cnt_q == 4'd0);
            sh_abut_q <= a_row_valid_q && (sh_a_cnt_q == 4'd15);
            if (a_row_valid_q) begin
                sh_a_cnt_q <= sh_a_cnt_q + 4'd1;
                sh_fresh_q <= 1'b0;
            end
            if (a_row_valid_q && (sh_a_cnt_q == 4'd0)) begin
                sh_slot_q <= a_row_slot_q;
                sh_caps_q <= 2'd0;
            end else if (capture && (sh_caps_q != 2'd3)) begin
                sh_caps_q <= sh_caps_q + 2'd1;
            end
        end
    end

    // Boundary-contract assumption, asserted against the driver: once a
    // 16-beat run starts, it is contiguous on accepted (non-stall) cycles.
    a_arun_contiguous: assert property (@(posedge clk) disable iff (!rst_n)
        (!stall_level && sh_a_cnt_q != 4'd0) |-> a_row_valid_q);

    // Driver obligation: every accepted beat of a run carries row 0's slot.
    a_slot_constant: assert property (@(posedge clk) disable iff (!rst_n)
        (beat && sh_a_cnt_q != 4'd0) |-> (a_row_slot_q == sh_slot_q));

    // ---- the commit and slot contract --------------------------------------
    // The commit replicas are high exactly on the commit cycle of a run (the
    // cycle after its accepted row 0, held across a freeze) and on no other
    // cycle, and all DIM copies agree.
    p_commit_after_row0: assert property (@(posedge clk) disable iff (!rst_n)
        commit_q == {TENSOR_ARRAY_DIM{sh_due_q}});
    // Exactly one weight capture per run: by the run's last accepted beat it
    // has captured once.
    p_one_capture_per_run: assert property (@(posedge clk) disable iff (!rst_n)
        (beat && sh_a_cnt_q == 4'd15) |-> (sh_caps_q == 2'd1));
    // The commit reads the run's own slot, in every replica.
    p_commit_slot: assert property (@(posedge clk) disable iff (!rst_n)
        commit_q[0] |-> (slot_q == {TENSOR_ARRAY_DIM{sh_slot_q}}));
    // The unit's beat counter is in phase with the port's runs.
    p_cnt_in_phase: assert property (@(posedge clk) disable iff (!rst_n)
        cnt_q == sh_a_cnt_q);
    // Reset leaves the counter at row 0, no commit pending and no output: the
    // first beat after reset is a row 0. Not disabled by reset.
    p_reset_row0: assert property (@(posedge clk)
        !rst_n |=> (cnt_q == 4'd0 && commit_q == '0 && !out_row_valid_q));

    // ---- latency, index, last ----------------------------------------------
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

    // ---- reachability: each antecedent above is visited --------------------
    c_capture: cover property (@(posedge clk) disable iff (!rst_n) capture);
    c_commit_frozen: cover property (@(posedge clk) disable iff (!rst_n)
        stall_level && commit_q[0]);
    c_row0_frozen: cover property (@(posedge clk) disable iff (!rst_n)
        stall_level && a_row_valid_q && sh_a_cnt_q == 4'd0);
    c_run_last_beat: cover property (@(posedge clk) disable iff (!rst_n)
        beat && sh_a_cnt_q == 4'd15);
    c_abut_same_slot: cover property (@(posedge clk) disable iff (!rst_n)
        beat && sh_a_cnt_q == 4'd0 && sh_abut_q && a_row_slot_q == sh_slot_q);
    c_abut_new_slot: cover property (@(posedge clk) disable iff (!rst_n)
        beat && sh_a_cnt_q == 4'd0 && sh_abut_q && a_row_slot_q != sh_slot_q);
    c_first_beat_after_reset: cover property (@(posedge clk) disable iff (!rst_n)
        beat && sh_fresh_q);
    c_out_frozen: cover property (@(posedge clk) disable iff (!rst_n)
        stall_level && out_row_valid_q);

endmodule
