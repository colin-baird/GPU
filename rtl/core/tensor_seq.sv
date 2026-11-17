// tensor_seq — the tensor orchestrator's stream sequencer: when each queued op starts, and
// the operand beat runs that feed the systolic array once a TMMA has started.
//
// Spec: §4.6.1, §4.7.
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp) —
//   compute_pipeline_earliest()  -> the two order countdowns
//   compute_completion()         -> the countdown load values (COMP_LOAD, LD_LAG)
//   the scheduled_ push          -> tmma_go / move_go
//
// Start rule: S = max(pipeline order, start gate). Order: a TMMA after a TMMA waits for
// prev_S + DIM (cad_cnt_q); anything else waits for the previous op's chain point prev_C
// (comp_cnt_q). Start gate: a TMMA needs both operands resident (str_ready_next3).
// Commit lead: a TMMA commits at S - TENSOR_RD_LEAD and takes at S; a TMEMZ commits and
// takes at max(head-visible, S - TENSOR_RD_LEAD); a TMEMLD commits and takes at S.
//
// Ports:
//   str_*  REGISTERED forward, show-ahead: tensor_stage's oldest admitted, unstarted op;
//     str_ready_next3 is the start gate TENSOR_RD_LEAD cycles early.
//   str_take  COMBINATIONAL backward to tensor_stage: pops the head on the op's take cycle.
//   smem_owned_q  REGISTERED forward: the committed scratchpad grant, gating a TMEMLD take.
//   {w,a}_rd_en/_slot/_row  COMBINATIONAL forward to tensor_stage's index-capture flops;
//     {w,a}_rd_*_q return TENSOR_RD_LEAD cycles later and are wired through to the array.
//   desc_*  REGISTERED forward to tensor_drain: one descriptor per started op, in start
//     order, at most one per cycle, on P = commit + 1; desc_done_q is a separate pulse on
//     a move's chain point C.
//   start_gap  COMBINATIONAL backward level to tensor_stage's scratchpad request: high on
//     [take, S] of a TMMA or TMEMZ.
//   stall  REGISTERED backward global writeback freeze (§4.7), high on the frozen cycle;
//     enables every register and gates str_take and the read enables.
//
// Parameter limits: SLOTS >= 2 and equal to tensor_stage's; DIM a power of two.
//
// Invariants:
//   1. At most one commit per op (tmma_pend) and at most one commit per cycle.
//   2. A TMMA's take lands exactly TENSOR_RD_LEAD cycles after its commit, on S.
//   3. A TMEMLD takes only while smem_owned_q holds and only at comp_cnt_q == 0.
//   4. W and A index runs are DIM cycles each; the A run is the W run delayed by one.
//   5. desc_done_q never fires for a TMMA and never coincides with a TMMA completion.
//   6. start_gap is never raised for a TMEMLD: its own start cycle keeps the request up.
//   7. Once started, a run completes; the freeze is the only pause.
//
// Design note: resources/rtl_units/tensor_seq.md
//
// Package references are fully qualified in the port list and aliased via localparam in the
// body; no import form survives the yosys default frontend (rtl_coding_standard.md § Imports).
module tensor_seq #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2,
    // and must match the tensor_stage instance this unit indexes.
    parameter int unsigned SLOTS = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM   = tensor_pkg::TENSOR_ARRAY_DIM
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Admitted-op view in (REGISTERED forward, show-ahead). UNUSEDSIGNAL waiver: of the
    // whole command record this unit reads the class and the descriptor fields; the operand
    // bases are tensor_stage's.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                    str_valid,
    input  tensor_pkg::tensor_cmd_t                 str_cmd,
    /* verilator lint_on UNUSEDSIGNAL */
    // str_valid without tensor_stage's same-cycle head bypass (REGISTERED forward: its
    // admit-queue head-valid flop). Read only by start_gap's TMEMZ clause, keeping the
    // request condition a function of committed state.
    input  logic                                    str_queued,
    input  logic [$clog2(SLOTS)-1:0]                str_w_slot,
    input  logic [$clog2(SLOTS)-1:0]                str_a_slot,
    input  logic                                    str_ready_next3,

    // Committed scratchpad grant (REGISTERED forward). A TMEMLD's first burst read is
    // presented on its take cycle with no ownership check of its own, so the take is gated here.
    input  logic                                    smem_owned_q,

    // Staging-buffer read-out data in (REGISTERED forward, TENSOR_RD_LEAD cycles after the
    // index): logical tile rows.
    input  logic                                    w_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    input  logic                                    a_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Staging-buffer read-out index out (COMBINATIONAL forward), captured by tensor_stage's
    // index-capture registers at the end of the cycle.
    output logic                                    w_rd_en,
    output logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    output logic [$clog2(DIM)-1:0]                  w_rd_row,
    output logic                                    a_rd_en,
    output logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    output logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing operand streams out (REGISTERED forward: tensor_stage's read-port flops,
    // wired through). Runs of DIM beats, activation one cycle after its weight run.
    output logic                                    w_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_row_data_q,
    output logic                                    a_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_row_data_q,

    // Descriptor stream out (REGISTERED forward): one pulse per started op on P = commit + 1.
    // desc_done_q is a separate pulse on a move's chain point C, the cycle tensor_drain
    // drives the overwrite port; never for a TMMA.
    output logic                                    desc_valid_q,
    output tensor_pkg::tensor_op_e                  desc_op_q,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    desc_warp_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]       desc_row_q,
    output logic                                    desc_hi_q,
    output logic                                    desc_done_q,

    // Pop of tensor_stage's admitted head (COMBINATIONAL backward), on the take cycle: S
    // for a TMMA or TMEMLD, the commit for a TMEMZ (up to TENSOR_RD_LEAD cycles before S).
    output logic                                    str_take,

    // Start-cursor gap (COMBINATIONAL backward, to tensor_stage's scratchpad request): high
    // on [take, S], so tensor_stage keys its "TMEMLD next to start" clause on start order.
    output logic                                    start_gap,

    // Global freeze (REGISTERED backward), high on the frozen cycle.
    input  logic                                    stall
);

    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int ROW_W   = $clog2(DIM);
    localparam int RD_LEAD = tensor_pkg::TENSOR_RD_LEAD;
    localparam int L_TMMA  = tensor_pkg::TENSOR_TMMA_LAT;

    // A TMEMLD's chain point sits LD_LAG cycles past a TMEMZ's: S + BURST against
    // S + TENSOR_MOVE_LAT.
    localparam int BURST   = tensor_pkg::TENSOR_TMEMLD_BURST;
    localparam int LD_LAG  = BURST - tensor_pkg::TENSOR_MOVE_LAT;

    // Countdown load values on a TMMA commit at X (S = X + RD_LEAD, read from X + 1): the
    // cadence bound S + DIM and the completion bound S + L_TMMA, and their widths.
    localparam int CAD_LOAD_I  = DIM + RD_LEAD - 1;
    localparam int COMP_LOAD_I = L_TMMA + RD_LEAD - 1;
    localparam int CAD_W  = $clog2(CAD_LOAD_I + 1);
    localparam int COMP_W = $clog2(COMP_LOAD_I + 1);

    // Sized constants go through an int localparam and a part-select, so no 32-bit
    // expression is silently truncated.
    localparam int ROW_LAST_I  = DIM - 1;

    localparam logic [CAD_W-1:0]  CAD_ONE   = {{(CAD_W-1){1'b0}}, 1'b1};
    localparam logic [CAD_W-1:0]  CAD_LOAD  = CAD_LOAD_I[CAD_W-1:0];
    localparam logic [CAD_W-1:0]  CAD_LEAD  = RD_LEAD[CAD_W-1:0];
    localparam logic [COMP_W-1:0] COMP_ONE  = {{(COMP_W-1){1'b0}}, 1'b1};
    localparam logic [COMP_W-1:0] COMP_LOAD = COMP_LOAD_I[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LEAD = RD_LEAD[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LDLAG = LD_LAG[COMP_W-1:0];
    localparam logic [ROW_W-1:0]  ROW_ONE   = {{(ROW_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0]  ROW_LAST  = ROW_LAST_I[ROW_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- order countdowns (compute_pipeline_earliest) ----------------------
    // cad_cnt_q: cycles to prev_S + DIM, saturating at 0; meaningful only while prev_tmma_q.
    // comp_cnt_q: cycles to the previous started op's chain point, saturating at 0.
    // Both reset to 0: the first op is bound by its start gate alone.
    logic                prev_tmma_q;
    logic [CAD_W-1:0]    cad_cnt_q;
    logic [COMP_W-1:0]   comp_cnt_q;

    // ---- take pipe ---------------------------------------------------------
    // A TMMA's take is its commit delayed RD_LEAD stages, landing on S. Any set stage means
    // committed but not yet taken, which blocks a second commit of the same op.
    logic [RD_LEAD-1:0] tmma_take_sr_q;

    logic tmma_take;
    logic tmma_pend;
    assign tmma_take = tmma_take_sr_q[RD_LEAD-1];
    assign tmma_pend = |tmma_take_sr_q;

    // ---- start decision ----------------------------------------------------
    logic cand_tmma;
    logic cand_tmemz;
    logic cand_tmemld;
    assign cand_tmma   = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMMA);
    assign cand_tmemz  = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ);
    assign cand_tmemld = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // Order bounds, read on the commit cycle: a TMMA or TMEMZ may commit up to RD_LEAD
    // cycles before its bound, a TMEMLD only at it.
    logic tmma_order_ok;
    assign tmma_order_ok = prev_tmma_q ? (cad_cnt_q  <= CAD_LEAD)
                                       : (comp_cnt_q <= COMP_LEAD);

    // The TMEMZ commit bound, read by the move gate (on str_valid) and start_gap (on
    // str_queued).
    logic tmemz_lead_ok;
    assign tmemz_lead_ok = (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ)
                        && (comp_cnt_q <= COMP_LEAD);

    logic tmma_go;
    logic move_go;
    assign tmma_go = cand_tmma && str_ready_next3 && tmma_order_ok
                  && !tmma_pend;
    assign move_go = cand_tmemz  ? tmemz_lead_ok
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;

    logic tmma_commit;
    logic move_commit;
    assign tmma_commit = tmma_go && tick_en;
    assign move_commit = move_go && tick_en;

    // A move's take IS its commit; a TMMA's is the pipe's output.
    assign str_take = tick_en && (move_go || tmma_take);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            prev_tmma_q <= 1'b0;
            cad_cnt_q   <= '0;
            comp_cnt_q  <= '0;
        end else if (tick_en) begin
            if (tmma_commit) begin
                // S = now + RD_LEAD.
                prev_tmma_q <= 1'b1;
                cad_cnt_q   <= CAD_LOAD;
                comp_cnt_q  <= COMP_LOAD;
            end else if (move_commit) begin
                // S = now + r (r = comp_cnt_q); the new bound is this move's chain point.
                // For a TMEMZ that is one past the old bound, so the countdown holds. A
                // TMEMLD commits only at r = 0, so the sum below is exactly LD_LAG.
                prev_tmma_q <= 1'b0;
                cad_cnt_q   <= '0;
                if (cand_tmemld) begin
                    comp_cnt_q <= comp_cnt_q + COMP_LDLAG;
                end
            end else begin
                if (cad_cnt_q != '0) begin
                    cad_cnt_q <= cad_cnt_q - CAD_ONE;
                end
                if (comp_cnt_q != '0) begin
                    comp_cnt_q <= comp_cnt_q - COMP_ONE;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tmma_take_sr_q <= '0;
        end else if (tick_en) begin
            tmma_take_sr_q <= {tmma_take_sr_q[RD_LEAD-2:0], tmma_commit};
        end
    end

    // ---- beat runs ---------------------------------------------------------
    // W index cycles [commit, commit + DIM - 1]; A is that window delayed by one. Each
    // counter idles at 0 (it wraps from ROW_LAST as the run ends, DIM a power of two), so
    // the run's first index needs no mux on the row leg.
    logic              w_run_q;
    logic [ROW_W-1:0]  w_beat_q;
    logic [SLOT_W-1:0] w_slot_q;

    logic              a_start_q;
    logic              a_run_q;
    logic [ROW_W-1:0]  a_beat_q;
    logic [SLOT_W-1:0] a_slot_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_run_q   <= 1'b0;
            w_beat_q  <= '0;
            a_start_q <= 1'b0;
            a_run_q   <= 1'b0;
            a_beat_q  <= '0;
        end else if (tick_en) begin
            a_start_q <= tmma_commit;

            if (tmma_commit) begin
                w_run_q  <= 1'b1;
                w_beat_q <= ROW_ONE;
            end else if (w_run_q) begin
                w_beat_q <= w_beat_q + ROW_ONE;
                if (w_beat_q == ROW_LAST) begin
                    w_run_q <= 1'b0;
                end
            end

            if (a_start_q) begin
                a_run_q  <= 1'b1;
                a_beat_q <= ROW_ONE;
            end else if (a_run_q) begin
                a_beat_q <= a_beat_q + ROW_ONE;
                if (a_beat_q == ROW_LAST) begin
                    a_run_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: consumed only while their run is in progress (w_run_q / a_run_q, reset), and
    // loaded by the commit that starts the run. The weight run's first index falls on the
    // commit cycle, before the load, so that beat takes the slot off the admitted head.
    always_ff @(posedge clk) begin
        if (tick_en && tmma_commit) begin
            w_slot_q <= str_w_slot;
            a_slot_q <= str_a_slot;
        end
    end

    assign w_rd_en   = tick_en && (tmma_commit || w_run_q);
    assign w_rd_slot = tmma_commit ? str_w_slot : w_slot_q;
    assign w_rd_row  = w_beat_q;

    assign a_rd_en   = tick_en && (a_start_q || a_run_q);
    assign a_rd_slot = a_slot_q;
    assign a_rd_row  = a_beat_q;

    // The read ports are driven for beat cycles alone, so their registered returns are the
    // array beats, valid and data from the same flop stage.
    assign w_row_valid_q = w_rd_valid_q;
    assign w_row_data_q  = w_rd_data_q;
    assign a_row_valid_q = a_rd_valid_q;
    assign a_row_data_q  = a_rd_data_q;

    // ---- descriptor handoff ------------------------------------------------
    logic desc_push;
    assign desc_push = tmma_commit || move_commit;

    // Move arming: a TMEMZ committed at X with residual lead r arms at X + r and reaches its
    // chain point at X + r + 1. r = 0 arms off the commit; r >= 1 enters done_pipe_q at
    // bit r-1 and reaches bit 0 at X + r. Only a TMEMZ injects (a TMEMLD commits at
    // comp_cnt_q == 0).
    logic [RD_LEAD-1:0] done_pipe_q;
    logic [RD_LEAD-1:0] done_inject;

    genvar gk;
    generate
    for (gk = 1; gk <= RD_LEAD; gk++) begin : g_done_inject
        localparam int                K  = gk;
        localparam logic [COMP_W-1:0] KV = K[COMP_W-1:0];
        assign done_inject[gk-1] = move_commit && (comp_cnt_q == KV);
    end
    endgenerate

    // A TMEMLD arms LD_LAG cycles after its commit, on its own chain: done_pipe_q also
    // drives start_gap, which must stay low across the burst or the request would drop.
    logic ld_commit;
    logic ld_arm;
    assign ld_commit = move_commit && cand_tmemld;

    generate
    if (LD_LAG > 0) begin : g_ld_lag
        logic [LD_LAG-1:0] ld_lag_q;
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                ld_lag_q <= '0;
            end else if (tick_en) begin
                ld_lag_q[0] <= ld_commit;
                for (int unsigned i = 1; i < LD_LAG; i++) begin
                    ld_lag_q[i] <= ld_lag_q[i-1];
                end
            end
        end
        assign ld_arm = ld_lag_q[LD_LAG-1];
    end else begin : g_ld_now
        // A single-read burst reaches its chain point the cycle after the take.
        assign ld_arm = ld_commit;
    end
    endgenerate

    logic done_arm;
    assign done_arm = (move_commit && !cand_tmemld && (comp_cnt_q == '0))
                   || done_pipe_q[0]
                   || ld_arm;

    // ---- the start-cursor gap ---------------------------------------------
    // High on [take, S] inclusive: the model's start cursor reports a started op only from
    // S + 1. TMMA: {S} = tmma_take. TMEMZ committed at X = S - r: the commit term covers X,
    // |done_pipe_q covers [X+1, S]. TMEMLD: never, since its own S must keep the request up.
    // A level with no tick_en term; its inputs hold through a freeze.
    // Design note: resources/rtl_units/tensor_seq.md, Why this shape.
    assign start_gap = tmma_take
                    || (str_queued && tmemz_lead_ok)
                    || (|done_pipe_q);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            done_pipe_q  <= '0;
            desc_valid_q <= 1'b0;
            desc_done_q  <= 1'b0;
        end else if (tick_en) begin
            done_pipe_q  <= (done_pipe_q >> 1) | done_inject;
            desc_valid_q <= desc_push;
            desc_done_q  <= done_arm;
        end
    end

    // no-reset: consumed only while desc_valid_q (reset) is set, and loaded by the commit
    // that raises it.
    always_ff @(posedge clk) begin
        if (tick_en && desc_push) begin
            desc_op_q   <= str_cmd.op;
            desc_warp_q <= str_cmd.warp;
            desc_row_q  <= str_cmd.effective_row;
            desc_hi_q   <= str_cmd.tmma_hi;
        end
    end

endmodule
