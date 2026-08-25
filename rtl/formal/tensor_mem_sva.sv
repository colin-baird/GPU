// tensor_mem_sva — bound-in checker for tensor_mem (rtl/formal: never
// synthesized; attached by tensor_mem_bind.sv, which is added only to the
// Verilated TB sources).
//
// The pipeline models below are deliberately INDEPENDENT re-implementations of
// the DUT's own pipes — own registers, own row decode written in a different
// form (magnitude comparators and hex masks where the DUT uses bit-reductions
// and replication concats) — so a shared bug is caught by structural diversity
// rather than mirrored. Only the port masks/addresses are taken from the DUT.
//
// a_* properties are ASSUMPTIONS on the driver (the orchestrator's contract,
// see tensor_mem.sv's header); p_* are the unit's obligations.
module tensor_mem_sva
    import tensor_pkg::*;
(
    input logic                          clk,
    input logic                          rst_n,
    input logic [1:0]                    stall,

    // Forward inputs
    input logic                          acc_valid_q,
    input logic [TMEM_ROW_W-1:0]         acc_row_q,
    input logic                          acc_half_q,
    input logic                          acc_last_q,
    input logic [TENSOR_OUT_ROW_BITS-1:0] acc_data_q,
    input logic                          ovw_valid_q,
    input logic [TMEM_ROW_W-1:0]         ovw_row_q,
    input logic [TMEM_FULL_ROW_BITS-1:0] ovw_data_q,
    input logic                          rd_valid_q,
    input logic [TMEM_ROW_W-1:0]         rd_row_q,
    input logic                          zero_start,

    // Forward outputs
    input logic                          rd_data_valid_q,
    input logic [TMEM_FULL_ROW_BITS-1:0] rd_data_q,
    input logic                          acc_commit_valid_q,
    input logic                          acc_commit_last_q,
    input logic                          ovw_commit_valid_q,
    input logic                          zero_busy_q,

    // Backward output
    input logic                          rd_stall,

    // DUT slice ports (flattened per parity: no unpacked ports)
    input logic [TMEM_COLS-1:0]          ren_p0,
    input logic [TMEM_COLS-1:0]          ren_p1,
    input logic [7:0]                    raddr_p0,
    input logic [7:0]                    raddr_p1,
    input logic [TMEM_COLS-1:0]          wen_p0,
    input logic [TMEM_COLS-1:0]          wen_p1,
    input logic [7:0]                    waddr_p0,
    input logic [7:0]                    waddr_p1
);

    // THE FREEZE IS A REPLICA PAIR. tensor_mem takes two copies of the one
    // registered level, replica 0 gating its accumulate half and replica 1 its
    // move/read half (the unit's header holds the split). Every property below
    // is stated on the level, and that the two copies agree is asserted rather
    // than assumed -- a driver that froze one half and released the other would
    // leave every property here holding on the half it froze.
    logic stall_level;
    assign stall_level = stall[0];

    a_stall_uniform: assert property (@(posedge clk) disable iff (!rst_n)
        (stall == 2'b00) || (stall == 2'b11));

    localparam int RMW = 3;   // independent of the DUT's TMEM_RMW_PIPE alias

    // The accumulate read's own port demand, re-derived from the inputs.
    logic acc_ren_active;
    assign acc_ren_active = acc_valid_q && (acc_row_q <= 12'd511) && !stall_level;

    // ---- shadow accumulate pipeline ---------------------------------------
    logic [RMW-1:0]        sv_q;
    logic [TMEM_ROW_W-1:0] srow_q [RMW];
    logic                  shalf_q[RMW];
    logic                  slast_q[RMW];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sv_q <= '0;
        end else if (!stall_level) begin
            sv_q <= {sv_q[RMW-2:0], acc_valid_q};
        end
    end

    // no-reset: the metadata shadow is only compared under sv_q (reset).
    always_ff @(posedge clk) begin
        if (!stall_level) begin
            srow_q[0]  <= acc_row_q;
            shalf_q[0] <= acc_half_q;
            slast_q[0] <= acc_last_q;
            for (int i = 1; i < RMW; i++) begin
                srow_q[i]  <= srow_q[i-1];
                shalf_q[i] <= shalf_q[i-1];
                slast_q[i] <= slast_q[i-1];
            end
        end
    end

    logic                sh_clamp;
    logic                sh_par;
    logic [7:0]          sh_addr;
    logic [TMEM_COLS-1:0] sh_mask;
    assign sh_clamp = srow_q[RMW-1] > 12'd511;                 // vs the DUT's bit-reduce
    assign sh_par   = srow_q[RMW-1][0];
    assign sh_addr  = srow_q[RMW-1][8:1];
    assign sh_mask  = shalf_q[RMW-1] ? 32'hFFFF_0000 : 32'h0000_FFFF;

    logic [TMEM_COLS-1:0] wen_own;
    logic [TMEM_COLS-1:0] wen_other;
    logic [7:0]           waddr_own;
    assign wen_own   = sh_par ? wen_p1 : wen_p0;
    assign wen_other = sh_par ? wen_p0 : wen_p1;
    assign waddr_own = sh_par ? waddr_p1 : waddr_p0;

    // ---- shadow overwrite pipeline ----------------------------------------
    logic                  ov_v_q;
    logic [TMEM_ROW_W-1:0] ov_row_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ov_v_q <= 1'b0;
        end else if (!stall_level) begin
            ov_v_q <= ovw_valid_q;
        end
    end
    // no-reset: compared only under ov_v_q (reset).
    always_ff @(posedge clk) begin
        if (!stall_level && ovw_valid_q) begin
            ov_row_q <= ovw_row_q;
        end
    end

    logic       ov_clamp;
    logic       ov_par;
    logic [7:0] ov_addr;
    assign ov_clamp = ov_row_q > 12'd511;
    assign ov_par   = ov_row_q[0];
    assign ov_addr  = ov_row_q[8:1];

    // ---- shadow TMEMRD pipeline -------------------------------------------
    logic rv1_q;
    logic rv2_q;
    logic rclamp1_q;
    logic rclamp2_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rv1_q <= 1'b0;
            rv2_q <= 1'b0;
        end else if (!stall_level) begin
            rv1_q <= rd_valid_q && !rd_stall;
            rv2_q <= rv1_q;
        end
    end
    // no-reset: compared only under rv2_q (reset).
    always_ff @(posedge clk) begin
        if (!stall_level) begin
            rclamp1_q <= rd_row_q > 12'd511;
            rclamp2_q <= rclamp1_q;
        end
    end

    // ---- shadow zero sweep -------------------------------------------------
    logic [9:0] sweep_cnt_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sweep_cnt_q <= '0;
        end else if (!stall_level) begin
            if (!zero_busy_q) begin
                sweep_cnt_q <= '0;
            end else begin
                sweep_cnt_q <= sweep_cnt_q + 10'd1;
            end
        end
    end

    // ---- driver contract (assumptions) ------------------------------------
    // Producers freeze on the same registered stall_level wire this unit does.
    a_inputs_frozen: assert property (@(posedge clk) disable iff (!rst_n)
        stall_level |=> ($stable(acc_valid_q) && $stable(acc_row_q) && $stable(acc_half_q)
                   && $stable(acc_last_q) && $stable(acc_data_q)
                   && $stable(ovw_valid_q) && $stable(ovw_row_q) && $stable(ovw_data_q)
                   && $stable(rd_valid_q) && $stable(rd_row_q)
                   && $stable(zero_start)));

    // A denied TMEMRD request is held stable until it is accepted.
    a_rd_holds: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_valid_q && (rd_stall || stall_level)) |=> (rd_valid_q && $stable(rd_row_q)));

    // The sweep is a launch-time hook: it owns the write ports and writes every
    // slice address, so no other traffic may overlap it.
    a_sweep_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        zero_busy_q |-> (!acc_valid_q && !ovw_valid_q && !rd_valid_q));
    a_sweep_start_idle: assert property (@(posedge clk) disable iff (!rst_n)
        (zero_start && !zero_busy_q) |-> (!acc_valid_q && sv_q == '0 && !ovw_valid_q
                                          && !ov_v_q && !rd_valid_q));

    // Strict FIFO ordering: an overwrite never overlaps an in-flight RMW.
    a_no_ovw_during_rmw: assert property (@(posedge clk) disable iff (!rst_n)
        ovw_valid_q |-> (!acc_valid_q && sv_q == '0));

    // Same-address read-during-write across the two ports of one slice is
    // UNDEFINED on the target M10K (prim_ram_sdp artifact 4 / spec 7.1
    // UNPREDICTABLE), so the driver must never create one.
    a_no_rdw_collision_p0: assert property (@(posedge clk) disable iff (!rst_n)
        ((ren_p0 & wen_p0) != '0) |-> (raddr_p0 != waddr_p0));
    a_no_rdw_collision_p1: assert property (@(posedge clk) disable iff (!rst_n)
        ((ren_p1 & wen_p1) != '0) |-> (raddr_p1 != waddr_p1));

    // ---- freeze discipline -------------------------------------------------
    // A stalled cycle accepts nothing and writes nothing: no port fires at all.
    p_frozen_ports: assert property (@(posedge clk) disable iff (!rst_n)
        stall_level |-> (ren_p0 == '0 && ren_p1 == '0 && wen_p0 == '0 && wen_p1 == '0));

    // Every REGISTERED output holds across a frozen cycle. rd_stall is excluded
    // by construction: it is the COMBINATIONAL backward wire.
    p_stall_hold: assert property (@(posedge clk) disable iff (!rst_n)
        $past(stall_level) |-> ($stable(rd_data_valid_q) && $stable(rd_data_q)
                          && $stable(acc_commit_valid_q) && $stable(acc_commit_last_q)
                          && $stable(ovw_commit_valid_q) && $stable(zero_busy_q)));

    // ---- accumulate RMW ----------------------------------------------------
    // The write is presented exactly RMW accepted cycles after its beat, on the
    // beat's own parity/address/half, and nowhere else.
    p_acc_write: assert property (@(posedge clk) disable iff (!rst_n)
        (sv_q[RMW-1] && !sh_clamp && !stall_level && !ov_v_q && !zero_busy_q) |->
            (wen_own == sh_mask && wen_other == '0 && waddr_own == sh_addr));

    // Clamp (spec 7.1): an out-of-range row drops its write silently, and no
    // write fires at all outside an accepted beat.
    p_acc_no_stray_write: assert property (@(posedge clk) disable iff (!rst_n)
        ((!sv_q[RMW-1] || sh_clamp) && !ov_v_q && !zero_busy_q) |->
            (wen_p0 == '0 && wen_p1 == '0));

    // Completion fires the cycle the write is presented — including for a
    // clamped row, whose op still completes.
    p_acc_commit: assert property (@(posedge clk) disable iff (!rst_n)
        acc_commit_valid_q == sv_q[RMW-1]);
    p_acc_commit_last: assert property (@(posedge clk) disable iff (!rst_n)
        acc_commit_valid_q |-> (acc_commit_last_q == slast_q[RMW-1]));

    // ---- overwrite ---------------------------------------------------------
    p_ovw_write: assert property (@(posedge clk) disable iff (!rst_n)
        (ov_v_q && !ov_clamp && !stall_level && !zero_busy_q) |->
            (((ov_par ? wen_p1 : wen_p0) == {TMEM_COLS{1'b1}})
             && ((ov_par ? wen_p0 : wen_p1) == '0)
             && ((ov_par ? waddr_p1 : waddr_p0) == ov_addr)));
    p_ovw_clamp_drop: assert property (@(posedge clk) disable iff (!rst_n)
        (ov_v_q && ov_clamp && !zero_busy_q) |-> (wen_p0 == '0 && wen_p1 == '0));
    p_ovw_commit: assert property (@(posedge clk) disable iff (!rst_n)
        ovw_commit_valid_q == ov_v_q);

    // ---- read port arbitration --------------------------------------------
    // A granted read and the accumulate read never address the same parity —
    // the property the row-parity split exists to provide.
    p_rd_acc_parity_disjoint: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_valid_q && !rd_stall && !stall_level && acc_valid_q && (acc_row_q <= 12'd511))
            |-> (rd_row_q[0] != acc_row_q[0]));

    // A granted in-range read claims all 32 columns of its parity; a granted
    // clamped read claims no port at all (it returns zeros from the pipe).
    p_rd_grant_ports: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_valid_q && !rd_stall && !stall_level && (rd_row_q <= 12'd511)) |->
            (((rd_row_q[0] ? ren_p1 : ren_p0) == {TMEM_COLS{1'b1}})
             && ((rd_row_q[0] ? raddr_p1 : raddr_p0) == rd_row_q[8:1])));
    p_rd_clamp_no_port: assert property (@(posedge clk) disable iff (!rst_n)
        (!acc_ren_active && rd_valid_q && !rd_stall && (rd_row_q > 12'd511)) |->
            (ren_p0 == '0 && ren_p1 == '0));

    // Data follows the grant by exactly 2 accepted cycles, and a clamped row
    // returns zeros on that same schedule.
    p_rd_latency: assert property (@(posedge clk) disable iff (!rst_n)
        rd_data_valid_q == rv2_q);
    p_rd_clamp_zero: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_data_valid_q && rclamp2_q) |-> (rd_data_q == '0));

    // ---- zero sweep --------------------------------------------------------
    p_sweep_writes_all: assert property (@(posedge clk) disable iff (!rst_n)
        (zero_busy_q && !stall_level) |->
            (wen_p0 == {TMEM_COLS{1'b1}} && wen_p1 == {TMEM_COLS{1'b1}}
             && waddr_p0 == waddr_p1));
    p_sweep_length: assert property (@(posedge clk) disable iff (!rst_n)
        $fell(zero_busy_q) |-> (sweep_cnt_q == 10'd256));

    // ---- X discipline ------------------------------------------------------
    // Vacuous under Verilator's 2-state runtime (the x-assign 0/unique
    // double-run is the sim-side X gate); meaningful for 4-state tools.
    p_out_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({acc_commit_valid_q, ovw_commit_valid_q, rd_data_valid_q,
                     zero_busy_q, rd_stall}));
    p_rd_data_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        rd_data_valid_q |-> !$isunknown(rd_data_q));
    p_commit_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        acc_commit_valid_q |-> !$isunknown(acc_commit_last_q));

endmodule
