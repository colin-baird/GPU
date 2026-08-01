// tensor_seq_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_seq.sv,
// selected by a compile-time define. TB-only: this file is never in a synthesis
// or lint file list, and the module name differs from the real unit's so the
// two can never be confused for one another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the unit's contract, and each is registered as an expect-fail
// CTest naming the scenario that must catch it. Without them, a suite that
// checked nothing would look exactly like a suite that checked everything.
//
// Outside the mutation points the body follows the unit's, and with no define
// set it is behaviorally the unit -- so a mutation arm differs from the real
// thing in one place only, and the scenario that fails names the clause that
// broke rather than "something about this file is different". The no-define
// build is registered as its own CTest for exactly that reason.
//
//   MUT_CADENCE_OFF_BY_ONE
//                       The back-to-back cadence bound loaded one short, so the
//                       second tile's weight run starts at prev_S + DIM - 1 and
//                       the two runs OVERLAP by a beat. Every tile is still the
//                       right length and every descriptor still rides its own
//                       commit, so only a check on WHICH cycle the second run
//                       starts sees it.
//   MUT_MOVE_CHAINS_ON_CAD
//                       A TMEMZ gated on the CADENCE countdown instead of the
//                       completion one. That is the exact confusion spec
//                       section 4.6.1's strict-ordering rule exists to prevent:
//                       the move would execute while the tile ahead of it is
//                       still draining through the array, DIM cycles after its
//                       weight start rather than at its completion.
//   MUT_DONE_FIXED_LEAD
//                       The completion arming assumes every move commits with
//                       the full read-out lead. Correct for a move that has
//                       been waiting at the head -- the ordinary case -- and
//                       wrong by exactly the clamp for one that only just
//                       became the head, so only sweeping the residual lead
//                       catches it.
//   MUT_RUN_SHORT       A beat run one cycle short: DIM-1 index cycles instead
//                       of DIM. The array would latch fifteen weight rows and
//                       compute against a stale sixteenth, which no value check
//                       downstream of a functional oracle could see.
//   MUT_ACT_OFFSET_TWO  The activation run starts TWO cycles after the weight
//                       run instead of one, breaking tensor_array's paired-run
//                       rule while leaving both runs the right length.
//   MUT_TAKE_AT_COMMIT  The take pipe bypassed: a TMMA's take fires on its
//                       commit rather than RD_LEAD cycles later, so
//                       tensor_stage loads its slot stream countdown RD_LEAD
//                       cycles before the stream actually starts.
//   MUT_DESC_AT_TAKE    The descriptor published one cycle after the TAKE
//                       rather than one cycle after the COMMIT. Identical for
//                       both move classes and wrong by 2*RD_LEAD for a TMMA,
//                       which is the offset every drain-side derivation hangs
//                       off.
//   MUT_TMEMLD_NO_GRANT The committed-grant term dropped from a TMEMLD's start
//                       condition, so its full-bandwidth burst can be presented
//                       outside the scratchpad ownership window -- the spec
//                       section 5.7 violation the grant obligation exists to
//                       make structurally impossible.
//   MUT_TAKE_NO_FREEZE  `str_take` no longer folds the global freeze, so a
//                       frozen cycle pops tensor_stage's admit queue while
//                       every other piece of state holds.
//   MUT_MOVE_COMP_DECREMENT
//                       The completion countdown DECREMENTS on a move commit
//                       instead of holding. A move's own completion is one
//                       cycle past the bound it chained on, so the successor is
//                       unblocked a cycle early and the whole move chain slides
//                       forward.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body -- no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_seq_mut #(
    parameter int unsigned SLOTS = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    parameter int unsigned DIM   = tensor_pkg::TENSOR_ARRAY_DIM
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                    str_valid,
    input  tensor_pkg::tensor_cmd_t                 str_cmd,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [$clog2(SLOTS)-1:0]                str_w_slot,
    input  logic [$clog2(SLOTS)-1:0]                str_a_slot,
    input  logic                                    str_ready_next3,

    // UNUSEDSIGNAL waiver: the grant-obligation mutation is precisely the
    // deletion of this port's only reader.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                    smem_owned_q,
    /* verilator lint_on UNUSEDSIGNAL */

    input  logic                                    w_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    input  logic                                    a_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    output logic                                    w_rd_en,
    output logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    output logic [$clog2(DIM)-1:0]                  w_rd_row,
    output logic                                    a_rd_en,
    output logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    output logic [$clog2(DIM)-1:0]                  a_rd_row,

    output logic                                    w_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_row_data_q,
    output logic                                    a_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_row_data_q,

    output logic                                    desc_valid_q,
    output tensor_pkg::tensor_op_e                  desc_op_q,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    desc_warp_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]       desc_row_q,
    output logic                                    desc_hi_q,
    output logic                                    desc_done_q,

    output logic                                    str_take,

    input  logic                                    stall
);

    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int ROW_W   = $clog2(DIM);
    localparam int RD_LEAD = tensor_pkg::TENSOR_RD_LEAD;
    localparam int L_TMMA  = tensor_pkg::TENSOR_TMMA_LAT;

    localparam int CAD_W  = $clog2(DIM + 2);
    localparam int COMP_W = $clog2(L_TMMA + 2);

`ifdef MUT_CADENCE_OFF_BY_ONE
    localparam int CAD_LOAD_I  = DIM;
`else
    localparam int CAD_LOAD_I  = DIM + 1;
`endif
    localparam int COMP_LOAD_I = L_TMMA + 1;
`ifdef MUT_RUN_SHORT
    localparam int ROW_LAST_I  = DIM - 2;
`else
    localparam int ROW_LAST_I  = DIM - 1;
`endif

    localparam logic [CAD_W-1:0]  CAD_ONE   = {{(CAD_W-1){1'b0}}, 1'b1};
    localparam logic [CAD_W-1:0]  CAD_LOAD  = CAD_LOAD_I[CAD_W-1:0];
    localparam logic [CAD_W-1:0]  CAD_LEAD  = RD_LEAD[CAD_W-1:0];
    localparam logic [COMP_W-1:0] COMP_ONE  = {{(COMP_W-1){1'b0}}, 1'b1};
    localparam logic [COMP_W-1:0] COMP_LOAD = COMP_LOAD_I[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LEAD = RD_LEAD[COMP_W-1:0];
    localparam logic [ROW_W-1:0]  ROW_ONE   = {{(ROW_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0]  ROW_LAST  = ROW_LAST_I[ROW_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    logic                prev_tmma_q;
    logic [CAD_W-1:0]    cad_cnt_q;
    logic [COMP_W-1:0]   comp_cnt_q;

    logic tmma_take_d1_q;
    logic tmma_take_q;

    logic tmma_pend_q;
    assign tmma_pend_q = tmma_take_d1_q || tmma_take_q;

    logic cand_tmma;
    logic cand_tmemz;
    logic cand_tmemld;
    assign cand_tmma   = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMMA);
    assign cand_tmemz  = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ);
    assign cand_tmemld = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    logic tmma_order_ok;
    assign tmma_order_ok = prev_tmma_q ? (cad_cnt_q  <= CAD_LEAD)
                                       : (comp_cnt_q <= COMP_LEAD);

    logic tmma_go;
    logic move_go;
    assign tmma_go = cand_tmma && str_ready_next3 && tmma_order_ok
                  && !tmma_pend_q;
`ifdef MUT_MOVE_CHAINS_ON_CAD
    assign move_go = cand_tmemz  ? (cad_cnt_q <= CAD_LEAD)
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;
`elsif MUT_TMEMLD_NO_GRANT
    assign move_go = cand_tmemz  ? (comp_cnt_q <= COMP_LEAD)
                   : cand_tmemld ? (comp_cnt_q == '0)
                                 : 1'b0;
`else
    assign move_go = cand_tmemz  ? (comp_cnt_q <= COMP_LEAD)
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;
`endif

    logic tmma_commit;
    logic move_commit;
    assign tmma_commit = tmma_go && tick_en;
    assign move_commit = move_go && tick_en;

`ifdef MUT_TAKE_AT_COMMIT
    assign str_take = tick_en && (move_go || tmma_go);
`elsif MUT_TAKE_NO_FREEZE
    assign str_take = move_go || tmma_take_q;
`else
    assign str_take = tick_en && (move_go || tmma_take_q);
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            prev_tmma_q <= 1'b0;
            cad_cnt_q   <= '0;
            comp_cnt_q  <= '0;
        end else if (tick_en) begin
            if (tmma_commit) begin
                prev_tmma_q <= 1'b1;
                cad_cnt_q   <= CAD_LOAD;
                comp_cnt_q  <= COMP_LOAD;
            end else if (move_commit) begin
                prev_tmma_q <= 1'b0;
                cad_cnt_q   <= '0;
`ifdef MUT_MOVE_COMP_DECREMENT
                if (comp_cnt_q != '0) begin
                    comp_cnt_q <= comp_cnt_q - COMP_ONE;
                end
`endif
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
            tmma_take_d1_q <= 1'b0;
            tmma_take_q    <= 1'b0;
        end else if (tick_en) begin
            tmma_take_d1_q <= tmma_commit;
            tmma_take_q    <= tmma_take_d1_q;
        end
    end

    logic              w_run_q;
    logic [ROW_W-1:0]  w_beat_q;
    logic [SLOT_W-1:0] w_slot_q;

    logic              a_start_q;
`ifdef MUT_ACT_OFFSET_TWO
    logic              a_start_d2_q;
`endif
    logic              a_run_q;
    logic [ROW_W-1:0]  a_beat_q;
    logic [SLOT_W-1:0] a_slot_q;

    logic a_launch;
`ifdef MUT_ACT_OFFSET_TWO
    assign a_launch = a_start_d2_q;
`else
    assign a_launch = a_start_q;
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_run_q   <= 1'b0;
            w_beat_q  <= '0;
            a_start_q <= 1'b0;
`ifdef MUT_ACT_OFFSET_TWO
            a_start_d2_q <= 1'b0;
`endif
            a_run_q   <= 1'b0;
            a_beat_q  <= '0;
        end else if (tick_en) begin
            a_start_q <= tmma_commit;
`ifdef MUT_ACT_OFFSET_TWO
            a_start_d2_q <= a_start_q;
`endif

            if (tmma_commit) begin
                w_run_q  <= 1'b1;
                w_beat_q <= ROW_ONE;
            end else if (w_run_q) begin
                w_beat_q <= w_beat_q + ROW_ONE;
                if (w_beat_q == ROW_LAST) begin
                    w_run_q <= 1'b0;
                end
            end

            if (a_launch) begin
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

    always_ff @(posedge clk) begin
        if (tick_en && tmma_commit) begin
            w_slot_q <= str_w_slot;
            a_slot_q <= str_a_slot;
        end
    end

    assign w_rd_en   = tick_en && (tmma_commit || w_run_q);
    assign w_rd_slot = tmma_commit ? str_w_slot : w_slot_q;
    assign w_rd_row  = w_beat_q;

    assign a_rd_en   = tick_en && (a_launch || a_run_q);
    assign a_rd_slot = a_slot_q;
    assign a_rd_row  = a_beat_q;

    assign w_row_valid_q = w_rd_valid_q;
    assign w_row_data_q  = w_rd_data_q;
    assign a_row_valid_q = a_rd_valid_q;
    assign a_row_data_q  = a_rd_data_q;

    logic desc_push;
`ifdef MUT_DESC_AT_TAKE
    assign desc_push = str_take;
`else
    assign desc_push = tmma_commit || move_commit;
`endif

    logic [RD_LEAD-1:0] done_pipe_q;
    logic [RD_LEAD-1:0] done_inject;

    genvar gk;
    generate
    for (gk = 1; gk <= RD_LEAD; gk++) begin : g_done_inject
        localparam int                K  = gk;
        // UNUSEDPARAM waiver: the fixed-lead mutation drops the comparison this
        // sized constant exists for, so one arm of this file does not read it.
        /* verilator lint_off UNUSEDPARAM */
        localparam logic [COMP_W-1:0] KV = K[COMP_W-1:0];
        /* verilator lint_on UNUSEDPARAM */
`ifdef MUT_DONE_FIXED_LEAD
        assign done_inject[gk-1] = move_commit && (K == RD_LEAD);
`else
        assign done_inject[gk-1] = move_commit && (comp_cnt_q == KV);
`endif
    end
    endgenerate

    logic done_arm;
`ifdef MUT_DONE_FIXED_LEAD
    assign done_arm = done_pipe_q[0];
`else
    assign done_arm = (move_commit && (comp_cnt_q == '0)) || done_pipe_q[0];
`endif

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

    always_ff @(posedge clk) begin
        if (tick_en && desc_push) begin
            desc_op_q   <= str_cmd.op;
            desc_warp_q <= str_cmd.warp;
            desc_row_q  <= str_cmd.effective_row;
            desc_hi_q   <= str_cmd.tmma_hi;
        end
    end

endmodule
