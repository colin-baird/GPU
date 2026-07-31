// tensor_drain_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_drain.sv,
// selected by a compile-time define. TB-only: this file is never in a synthesis
// or lint file list, and the module name differs from the real unit's so the
// two can never be confused for one another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a wrong
// implementation is shown to fail it. Each mutation below breaks exactly one
// clause of the unit's contract, and each is registered as an expect-fail CTest
// naming the scenario that must catch it. Without them, a suite that checked
// nothing would look exactly like a suite that checked everything.
//
// Outside the mutation points the body follows the unit's, and with no define
// set it is behaviorally the unit -- so a mutation arm differs from the real
// thing in one place only, and the scenario that fails names the clause that
// broke rather than "something about this file is different". The no-define
// build is registered as its own CTest for exactly that reason.
//
//   MUT_WALK_OFF_BY_ONE The lead pipe one stage short, so the whole accumulate
//                       run is presented one cycle early. Every beat still
//                       carries the right row, the right half and the right
//                       `last`, and the completion still trails the last beat by
//                       the RMW depth -- only WHICH CYCLE the run occupies moves,
//                       which is what an absolute-cycle expectation exists for.
//   MUT_ROW_NO_INCREMENT
//                       The sweep counter never advances: all DIM beats present
//                       the tile's base row. The op still completes on schedule
//                       and the parity status still leads by two, so only a check
//                       on the row a beat CARRIES sees it.
//   MUT_LAST_ON_WRONG_BEAT
//                       `last` marked on beat DIM-2 instead of DIM-1. The run is
//                       still the right length and still starts on the right
//                       cycle; the end-of-tile marker tensor_mem's completion
//                       pulse rides is what moves.
//   MUT_SWEEP_12BIT     THE CATASTROPHE the header's 13-bit sweep exists to
//                       prevent: a 12-bit counter with no fold, so a tile based
//                       near the top of the row space presents rows 4096..4110
//                       as 0..14 -- LIVE rows, silently corrupted by a write
//                       spec 2.2's wrap-once-then-clamp rule says to DROP. Every
//                       cycle, every valid and every completion is unchanged, so
//                       only a check on the row VALUE of a folded beat sees it.
//   MUT_MOVE_DONE_AT_C  A move retires on its sequencer completion cycle C --
//                       the cycle the TIMING MODEL puts it on -- instead of at
//                       C + 1 where its TMEM write is actually presented. The
//                       only way to reach C from a REGISTERED completion pulse
//                       that arrives during C is a combinational path, which is
//                       precisely why the module header records the +1 as
//                       irreducible at this boundary. This arm exists to prove
//                       the divergence is PINNED as the unit's contract rather
//                       than tolerated as an accident.
//   MUT_DONE_TMMA_LATE  The tile completion arm four cycles deep instead of
//                       R - 1, so a tile retires after the move that started on
//                       its completion cycle: an ARRIVAL-ORDER inversion in the
//                       serialized completion stream tensor_cmd_fe pops in order.
//   MUT_DONE_EARLY      A tile retires on its last accumulate BEAT rather than
//                       when that beat's write is PRESENTED, dropping the RMW
//                       depth from the uniform completion rule.
//   MUT_PARITY_LOOKAHEAD_ONE
//                       The spec 4.3 status published one cycle ahead of the
//                       accumulate read instead of two. A TMEMRD reads TMEM two
//                       REGISTERED forward edges after issue, so a one-ahead
//                       status gates the wrong cycle -- and gates it with a real,
//                       plausible-looking parity, which is why the alignment is
//                       checked rather than the shape.
//   MUT_PARITY_LOOKAHEAD_THREE
//                       The same error the other way: the status taken off the
//                       walk's next state, three cycles ahead of the drive.
//   MUT_PARITY_FROM_FOLD
//                       The status parity taken from the 12-bit FOLDED drive
//                       instead of the true 13-bit sweep row. ROW_OOB is odd, so
//                       every out-of-range step reports odd and the alternation
//                       the two-cycle port-conflict bound rests on collapses.
//   MUT_NO_BYPASS       The zero-residual-lead bypass removed, so a move whose
//                       descriptor rides its own completion cycle is served from
//                       a queue head that does not hold it. That is the tightest
//                       schedule the architecture produces and the one case a
//                       registered FIFO head cannot present in time.
//   MUT_WALK_NO_FREEZE  The walk and the lookahead ignore the global freeze
//                       while the carry stages still honour it, so a frozen cycle
//                       advances the schedule and the two-ahead alignment slips.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body -- no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_drain_mut #(
    parameter int unsigned DIM        = tensor_pkg::TENSOR_ARRAY_DIM,
    parameter int unsigned DESC_DEPTH = 8
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    input  logic                                       desc_valid_q,
    input  tensor_pkg::tensor_op_e                     desc_op_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          desc_row_q,
    input  logic                                       desc_hi_q,
    input  logic                                       desc_done_q,

    output logic                                       acc_valid_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]          acc_row_q,
    output logic                                       acc_half_q,
    output logic                                       acc_last_q,

    output logic                                       ovw_valid_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]          ovw_row_q,
    output logic                                       ovw_zero_q,

    output logic                                       head_done_q,

    output logic                                       drain_parity_valid_q,
    output logic                                       drain_parity_q,

    input  logic                                       stall
);

    // UNUSEDSIGNAL / UNUSEDPARAM waiver: each mutation arm leaves a different
    // piece of the unit's logic unreferenced -- a property of the arm, not a
    // defect in the copy.
    /* verilator lint_off UNUSEDSIGNAL */
    /* verilator lint_off UNUSEDPARAM */

    localparam int ROW_W     = tensor_pkg::TMEM_ROW_W;
`ifdef MUT_SWEEP_12BIT
    // The 13th bit dropped: the sweep wraps 4096..4110 onto rows 0..14.
    localparam int SWEEP_W   = ROW_W;
`else
    localparam int SWEEP_W   = ROW_W + 1;
`endif
    localparam int BEAT_W    = $clog2(DIM);
    localparam int ARRAY_LAT = tensor_pkg::TENSOR_ARRAY_LAT;
    localparam int RMW       = tensor_pkg::TMEM_RMW_PIPE;

    localparam int DESC_W = ROW_W + 2;

`ifdef MUT_WALK_OFF_BY_ONE
    localparam int LEAD_D = ARRAY_LAT - 2;
`else
    localparam int LEAD_D = ARRAY_LAT - 1;
`endif
`ifdef MUT_DONE_TMMA_LATE
    localparam int DONE_D = RMW + 3;
`else
    localparam int DONE_D = RMW - 1;
`endif

    localparam int BEAT_LAST_I = DIM - 1;

    localparam logic [BEAT_W-1:0]  BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]  BEAT_LAST = BEAT_LAST_I[BEAT_W-1:0];
    localparam logic [SWEEP_W-1:0] SWEEP_ONE = {{(SWEEP_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0]   ROW_OOB   = {ROW_W{1'b1}};

    logic tick_en;
    assign tick_en = !stall;

    // ---- descriptor decode -------------------------------------------------
    logic desc_is_tmma;
    logic desc_is_zero;
    assign desc_is_tmma = desc_valid_q && (desc_op_q == tensor_pkg::TENSOR_OP_TMMA);
    assign desc_is_zero = (desc_op_q == tensor_pkg::TENSOR_OP_TMEMZ);

    // ---- descriptor queue --------------------------------------------------
    logic                            q_full_q;
    logic [$clog2(DESC_DEPTH+1)-1:0] q_size_q;
    logic [$clog2(DESC_DEPTH+1):0]   q_pushes_q;

    logic              q_head_valid_q;
    logic [DESC_W-1:0] q_head_data_q;
    logic [DESC_W-1:0] q_push_data;
    logic              q_push;
    logic              q_pop;

    logic [ROW_W-1:0] q_head_row;
    logic             q_head_hi;
    logic             q_head_zero;
    assign q_head_row  = q_head_data_q[DESC_W-1 -: ROW_W];
    assign q_head_hi   = q_head_data_q[1];
    assign q_head_zero = q_head_data_q[0];

    logic mov_bypass;
`ifdef MUT_NO_BYPASS
    assign mov_bypass = 1'b0;
`else
    assign mov_bypass = desc_done_q && !q_head_valid_q;
`endif

    logic mov_pop;
    assign mov_pop = desc_done_q && q_head_valid_q;

    assign q_push_data = {desc_row_q, desc_hi_q, desc_is_zero};
    assign q_push      = desc_valid_q && !mov_bypass;

    fifo_reg #(
        .WIDTH(DESC_W),
        .DEPTH(DESC_DEPTH)
    ) u_desc_q (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (q_push),
        .push_data   (q_push_data),
        .head_valid_q(q_head_valid_q),
        .head_data_q (q_head_data_q),
        .full_q      (q_full_q),
        .size_q      (q_size_q),
        .pushes_q    (q_pushes_q),
        .pop         (q_pop),
        .stall       (stall)
    );

    // ---- TMMA lead pipe ----------------------------------------------------
    logic [LEAD_D-1:0] lead_sr_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lead_sr_q <= '0;
        end else if (tick_en) begin
            lead_sr_q <= {lead_sr_q[LEAD_D-2:0], desc_is_tmma};
        end
    end

    logic pre_start;
    assign pre_start = lead_sr_q[LEAD_D-1];

    assign q_pop = pre_start || mov_pop;

    // ---- the lookahead walk ------------------------------------------------
    logic                pre_valid_q;
    logic [BEAT_W-1:0]   pre_beat_q;
    logic [SWEEP_W-1:0]  pre_row_q;
    logic                pre_half_q;

`ifdef MUT_WALK_NO_FREEZE
    logic walk_en;
    assign walk_en = 1'b1;
`else
    logic walk_en;
    assign walk_en = tick_en;
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pre_valid_q <= 1'b0;
            pre_beat_q  <= '0;
            pre_row_q   <= '0;
            pre_half_q  <= 1'b0;
        end else if (walk_en) begin
            if (pre_start) begin
                pre_valid_q <= 1'b1;
                pre_beat_q  <= '0;
`ifdef MUT_SWEEP_12BIT
                pre_row_q   <= q_head_row;
`else
                pre_row_q   <= {1'b0, q_head_row};
`endif
                pre_half_q  <= q_head_hi;
            end else if (pre_valid_q) begin
                pre_beat_q <= pre_beat_q + BEAT_ONE;
`ifdef MUT_ROW_NO_INCREMENT
                pre_row_q  <= pre_row_q;
`else
                pre_row_q  <= pre_row_q + SWEEP_ONE;
`endif
                if (pre_beat_q == BEAT_LAST) begin
                    pre_valid_q <= 1'b0;
                end
            end
        end
    end

    logic pre_last;
`ifdef MUT_LAST_ON_WRONG_BEAT
    assign pre_last = (pre_beat_q == (BEAT_LAST - BEAT_ONE));
`else
    assign pre_last = (pre_beat_q == BEAT_LAST);
`endif

    logic [ROW_W-1:0] pre_row_fold;
`ifdef MUT_SWEEP_12BIT
    assign pre_row_fold = pre_row_q;
`else
    assign pre_row_fold = pre_row_q[SWEEP_W-1] ? ROW_OOB : pre_row_q[ROW_W-1:0];
`endif

    // ---- the spec 4.3 status ------------------------------------------------
`ifdef MUT_PARITY_LOOKAHEAD_ONE
    logic               par1_valid_q;
    logic [SWEEP_W-1:0] par1_row_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            par1_valid_q <= 1'b0;
        end else if (tick_en) begin
            par1_valid_q <= pre_valid_q;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && pre_valid_q) begin
            par1_row_q <= pre_row_q;
        end
    end
    assign drain_parity_valid_q = par1_valid_q;
    assign drain_parity_q       = par1_row_q[0];
`elsif MUT_PARITY_LOOKAHEAD_THREE
    logic               pre_next_valid;
    logic [SWEEP_W-1:0] pre_next_row;
    always_comb begin
        pre_next_valid = pre_start ? 1'b1
                                   : (pre_valid_q && (pre_beat_q != BEAT_LAST));
        pre_next_row   = pre_start ? {1'b0, q_head_row}
                                   : (pre_row_q + SWEEP_ONE);
    end
    assign drain_parity_valid_q = pre_next_valid;
    assign drain_parity_q       = pre_next_row[0];
`elsif MUT_PARITY_FROM_FOLD
    assign drain_parity_valid_q = pre_valid_q;
    assign drain_parity_q       = pre_row_fold[0];
`else
    assign drain_parity_valid_q = pre_valid_q;
    assign drain_parity_q       = pre_row_q[0];
`endif

    // ---- accumulate port drive --------------------------------------------
    logic             acc_v1_q;
    logic [ROW_W-1:0] acc_row1_q;
    logic             acc_half1_q;
    logic             acc_last1_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc_v1_q    <= 1'b0;
            acc_valid_q <= 1'b0;
        end else if (tick_en) begin
            acc_v1_q    <= pre_valid_q;
            acc_valid_q <= acc_v1_q;
        end
    end

    always_ff @(posedge clk) begin
        if (tick_en) begin
            if (pre_valid_q) begin
                acc_row1_q  <= pre_row_fold;
                acc_half1_q <= pre_half_q;
                acc_last1_q <= pre_last;
            end
            if (acc_v1_q) begin
                acc_row_q  <= acc_row1_q;
                acc_half_q <= acc_half1_q;
                acc_last_q <= acc_last1_q;
            end
        end
    end

    // ---- overwrite port drive ---------------------------------------------
    assign ovw_valid_q = desc_done_q;
    assign ovw_row_q   = mov_bypass ? desc_row_q  : q_head_row;
    assign ovw_zero_q  = mov_bypass ? desc_is_zero : q_head_zero;

    // ---- completion --------------------------------------------------------
    logic acc_last_beat;
    assign acc_last_beat = acc_valid_q && acc_last_q;

    logic [DONE_D-1:0] done_sr_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            done_sr_q <= '0;
        end else if (tick_en) begin
            done_sr_q <= {done_sr_q[DONE_D-2:0], acc_last_beat};
        end
    end

`ifdef MUT_MOVE_DONE_AT_C
    logic head_done_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_done_r_q <= 1'b0;
        end else if (tick_en) begin
            head_done_r_q <= done_sr_q[DONE_D-1];
        end
    end
    assign head_done_q = head_done_r_q || desc_done_q;
`elsif MUT_DONE_EARLY
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_done_q <= 1'b0;
        end else if (tick_en) begin
            head_done_q <= acc_last_beat || desc_done_q;
        end
    end
`else
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_done_q <= 1'b0;
        end else if (tick_en) begin
            head_done_q <= done_sr_q[DONE_D-1] || desc_done_q;
        end
    end
`endif

    /* verilator lint_on UNUSEDPARAM */
    /* verilator lint_on UNUSEDSIGNAL */

endmodule
