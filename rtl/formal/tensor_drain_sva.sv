// tensor_drain_sva — bound-in checker for tensor_drain (rtl/formal: never
// synthesized; attached by tensor_drain_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. WHICH CYCLE each event lands on is an equality against an
// independent absolute-cycle restatement, and that lives in the L1 suite's
// reference model and in the L3 lockstep. What lives here is the family of
// claims that are INVARIANTS rather than equalities — the ones a bounded model
// check covers over input spaces no directed stimulus reaches:
//
//   * an accumulate run is exactly DIM consecutive drive cycles at CONSECUTIVE
//     sweep rows, with `last` on the final beat and the column half held for the
//     whole run, and consecutive runs abut rather than overlap;
//   * the 12-bit port drive FOLDS a sweep row past the port width onto ROW_OOB
//     and never onto a live row — the aliasing catastrophe the header's 13-bit
//     sweep exists to prevent, stated here as "a folded beat's row is never
//     below TMEM_ROWS";
//   * the spec 4.3 status leads the accumulate drive by exactly PAR_LOOK
//     LOGICAL cycles — the lookahead spec 4.3 fixes from the consuming
//     scheduler's gate rank — and the parity it publishes is the TRUE sweep
//     row's rather than the folded drive's, clamp-blind as
//     accumulate_read_parity() is;
//   * the overwrite drive is desc_done_q itself, carrying the completing move's
//     row and payload selector, taken from the descriptor when the queue cannot
//     hold it (the zero-residual-lead bypass);
//   * head_done_q is owed to exactly two causes — a tile's last accumulate beat
//     TMEM_RMW_PIPE cycles earlier, or an overwrite drive one cycle earlier —
//     and the two never coincide, so the OR that forms it can never merge two
//     completions into one pulse;
//   * a frozen cycle moves no flop.
//
// The checker reads no internal state. It keeps its own shadow of the walk, of
// the move queue and of the completion arms, derived from the port activity
// alone, so it is an independent statement of the boundary contract rather than
// a transcription of the implementation. The walk shadow learns a run's base
// from the run's FIRST driven row, which is sound because effective_row is the
// issue-resolved (tmem_base + imm12) & 0xFFF and so is never folded.
//
// a_* are ASSUMPTIONS on the drivers (the interface legality the unit's header
// declares undefined and deliberately leaves unguarded); p_* are the unit's
// obligations; c_* are reachability covers, including ones that prove the
// fold boundary and the bypass corner are actually reached by the stimulus that
// ran.
module tensor_drain_sva #(
    parameter int unsigned DIM        = 16,
    parameter int unsigned DESC_DEPTH = 8
) (
    input logic                              clk,
    input logic                              rst_n,

    input logic                              desc_valid_q,
    input tensor_pkg::tensor_op_e            desc_op_q,
    input logic [tensor_pkg::TMEM_ROW_W-1:0] desc_row_q,
    input logic                              desc_hi_q,
    input logic                              desc_done_q,

    input logic                              acc_valid_q,
    input logic [tensor_pkg::TMEM_ROW_W-1:0] acc_row_q,
    input logic                              acc_half_q,
    input logic                              acc_last_q,

    input logic                              ovw_valid_q,
    input logic [tensor_pkg::TMEM_ROW_W-1:0] ovw_row_q,
    input logic                              ovw_zero_q,

    input logic                              head_done_q,

    input logic                              drain_parity_valid_q,
    input logic                              drain_parity_q,

    input logic                              stall
);

    localparam int ROW_W   = tensor_pkg::TMEM_ROW_W;   // 12
    localparam int SWEEP_W = ROW_W + 1;                // 13, spec 2.2's sweep
    localparam int BEAT_W  = $clog2(DIM);
    localparam int RMW     = tensor_pkg::TMEM_RMW_PIPE;
    localparam int ROWS    = tensor_pkg::TMEM_ROWS;

    localparam int BEAT_LAST_I = DIM - 1;
    localparam logic [BEAT_W-1:0]  BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]  BEAT_LAST = BEAT_LAST_I[BEAT_W-1:0];
    localparam logic [SWEEP_W-1:0] SWEEP_ONE = {{(SWEEP_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0]   ROW_OOB   = {ROW_W{1'b1}};
    localparam logic [ROW_W-1:0]   ROWS_V    = ROWS[ROW_W-1:0];

    // Ticks are the cycles the unit accepts. A frozen cycle is not one, so no
    // shadow advances on it -- the same logical/real split the whole tree uses,
    // and what makes "leads by PAR_LOOK cycles" mean PAR_LOOK LOGICAL cycles.
    logic tick;
    assign tick = !rst_n ? 1'b0 : !stall;

    logic desc_is_tmma;
    logic desc_is_move;
    logic desc_is_zero;
    assign desc_is_tmma = desc_valid_q &&
                          (desc_op_q == tensor_pkg::TENSOR_OP_TMMA);
    assign desc_is_move = desc_valid_q && !desc_is_tmma;
    assign desc_is_zero = (desc_op_q == tensor_pkg::TENSOR_OP_TMEMZ);

    // ---- shadow walk -------------------------------------------------------
    // Derived from the accumulate drive alone: the run's position and its TRUE
    // 13-bit sweep row, learned from the run's first driven row.
    logic                sh_run_q;    // a run is in progress past its first beat
    logic [BEAT_W-1:0]   sh_beat_q;   // index of the beat expected NEXT
    logic [SWEEP_W-1:0]  sh_sweep_q;  // its true sweep row
    logic                sh_half_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_run_q   <= 1'b0;
            sh_beat_q  <= '0;
            sh_sweep_q <= '0;
            sh_half_q  <= 1'b0;
        end else if (tick && acc_valid_q) begin
            if (!sh_run_q) begin
                sh_run_q   <= 1'b1;
                sh_beat_q  <= BEAT_ONE;
                sh_sweep_q <= {1'b0, acc_row_q} + SWEEP_ONE;
                sh_half_q  <= acc_half_q;
            end else if (sh_beat_q == BEAT_LAST) begin
                sh_run_q  <= 1'b0;
                sh_beat_q <= '0;
            end else begin
                sh_beat_q  <= sh_beat_q + BEAT_ONE;
                sh_sweep_q <= sh_sweep_q + SWEEP_ONE;
            end
        end
    end

    logic sh_folded;
    assign sh_folded = sh_sweep_q[SWEEP_W-1];

    // ---- shadow parity lookahead -------------------------------------------
    // PAR_LOOK LOGICAL cycles of the published status, so the beat it claims
    // to describe can be compared against the beat that actually arrives.
    // PAR_LOOK is spec 4.3's published lookahead: the distance from the cycle
    // the consuming scheduler evaluates its row-parity gate (its SELECT rank)
    // to the cycle the admitted TMEMRD presents its row query.
    localparam int unsigned PAR_LOOK = 3;

    logic [PAR_LOOK-1:0] sh_pv_q;
    logic [PAR_LOOK-1:0] sh_pp_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_pv_q <= '0;
            sh_pp_q <= '0;
        end else if (tick) begin
            sh_pv_q <= {sh_pv_q[PAR_LOOK-2:0], drain_parity_valid_q};
            sh_pp_q <= {sh_pp_q[PAR_LOOK-2:0], drain_parity_q};
        end
    end

    // ---- shadow completion arms --------------------------------------------
    // A tile retires RMW cycles after its last accumulate BEAT (that beat's
    // write is presented there); a move retires one cycle after its overwrite
    // drive (tensor_mem's depth-1 overwrite port).
    logic [RMW-1:0] sh_tile_arm_q;
    logic           sh_move_arm_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_tile_arm_q <= '0;
            sh_move_arm_q <= 1'b0;
        end else if (tick) begin
            sh_tile_arm_q <= {sh_tile_arm_q[RMW-2:0], acc_valid_q && acc_last_q};
            sh_move_arm_q <= ovw_valid_q;
        end
    end

    // ---- shadow move queue -------------------------------------------------
    // Moves complete in descriptor order, so the overwrite drive carries the
    // OLDEST move descriptor not yet completed -- which may be the one published
    // on this very cycle, the zero-residual-lead bypass.
    // Sized off DESC_DEPTH so a shallower queue narrows the shadow with it; the
    // design note's DESC_DEPTH sizing bounds queued moves at TENSOR_RD_LEAD.
    localparam int MOVE_D = (DESC_DEPTH < 4) ? DESC_DEPTH : 4;
    localparam int MOVE_CW = $clog2(MOVE_D + 1);
    localparam int MOVE_IW = $clog2(MOVE_D);
    localparam logic [MOVE_CW-1:0] MOVE_ONE = {{(MOVE_CW-1){1'b0}}, 1'b1};
    localparam logic [MOVE_CW-1:0] MOVE_LIMIT = MOVE_D[MOVE_CW-1:0];
    localparam logic [MOVE_IW-1:0] MOVE_IONE = {{(MOVE_IW-1){1'b0}}, 1'b1};

    logic [ROW_W-1:0]    sh_mrow_q [MOVE_D];
    logic                sh_mzero_q[MOVE_D];
    logic [MOVE_CW-1:0]  sh_mcnt_q;

    logic mq_bypass;
    logic mq_pop;
    logic mq_push;
    assign mq_bypass = desc_done_q && (sh_mcnt_q == '0);
    assign mq_pop    = desc_done_q && (sh_mcnt_q != '0);
    assign mq_push   = desc_is_move && !mq_bypass;

    logic [MOVE_IW-1:0] mq_push_slot;
    logic               mq_slot_ok;
    assign mq_push_slot = mq_pop ? (sh_mcnt_q[MOVE_IW-1:0] - MOVE_IONE)
                                 : sh_mcnt_q[MOVE_IW-1:0];
    assign mq_slot_ok   = mq_pop ? (sh_mcnt_q != '0)
                                 : (sh_mcnt_q < MOVE_LIMIT);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_mcnt_q <= '0;
        end else if (tick) begin
            case ({mq_push, mq_pop})
                2'b10:   sh_mcnt_q <= sh_mcnt_q + MOVE_ONE;
                2'b01:   sh_mcnt_q <= sh_mcnt_q - MOVE_ONE;
                default: sh_mcnt_q <= sh_mcnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (tick) begin
            if (mq_pop) begin
                for (int i = 0; i < MOVE_D - 1; i++) begin
                    sh_mrow_q[i]  <= sh_mrow_q[i+1];
                    sh_mzero_q[i] <= sh_mzero_q[i+1];
                end
            end
            if (mq_push && mq_slot_ok) begin
                sh_mrow_q[mq_push_slot]  <= desc_row_q;
                sh_mzero_q[mq_push_slot] <= desc_is_zero;
            end
        end
    end

    logic [ROW_W-1:0] want_ovw_row;
    logic             want_ovw_zero;
    assign want_ovw_row  = (sh_mcnt_q != '0) ? sh_mrow_q[0]  : desc_row_q;
    assign want_ovw_zero = (sh_mcnt_q != '0) ? sh_mzero_q[0] : desc_is_zero;

    // ---- shadow tile spacing ----------------------------------------------
    // Back-to-back tiles commit DIM apart, so their descriptors are DIM apart.
    logic [BEAT_W-1:0] sh_gap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_gap_q <= '0;
        end else if (tick) begin
            if (desc_is_tmma) begin
                sh_gap_q <= BEAT_LAST;
            end else if (sh_gap_q != '0) begin
                sh_gap_q <= sh_gap_q - BEAT_ONE;
            end
        end
    end

    // -----------------------------------------------------------------------
    // Assumptions on the drivers
    // -----------------------------------------------------------------------

    // tensor_seq publishes at most one descriptor per cycle in start order, and
    // back-to-back tiles are DIM cycles apart -- which is what makes the
    // accumulate runs abut rather than overlap.
    a_tmma_spacing: assume property (@(posedge clk) disable iff (!rst_n)
        (tick && desc_is_tmma) |-> (sh_gap_q == '0));

    // desc_done_q is asserted during a MOVE's completion cycle and never
    // otherwise, so a completion is always owed to a move descriptor -- one
    // already published, or the one riding this same cycle.
    a_done_owes_move: assume property (@(posedge clk) disable iff (!rst_n)
        (tick && desc_done_q) |-> ((sh_mcnt_q != '0) || desc_is_move));

    // The design note's DESC_DEPTH sizing bounds the population of published-
    // but-unconsumed descriptors; the shadow queue is sized for the move half of
    // it and must not be asked to hold more.
    a_moves_bounded: assume property (@(posedge clk) disable iff (!rst_n)
        sh_mcnt_q <= MOVE_LIMIT);

    a_no_x_desc: assume property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({desc_valid_q, desc_done_q, stall}));
    a_no_x_payload: assume property (@(posedge clk) disable iff (!rst_n)
        desc_valid_q |-> !$isunknown({desc_op_q, desc_row_q, desc_hi_q}));

    // -----------------------------------------------------------------------
    // The unit's obligations
    // -----------------------------------------------------------------------

    // ---- the accumulate walk ----------------------------------------------
    // A run is exactly DIM consecutive drive cycles at consecutive sweep rows:
    // the drive must equal the shadow's folded row, and the shadow may not be
    // mid-run on a cycle with no drive (a run has no gap in it).
    p_row_in_order: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_run_q) |->
            (acc_row_q == (sh_folded ? ROW_OOB : sh_sweep_q[ROW_W-1:0])));
    p_run_unbroken: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && !acc_valid_q) |-> !sh_run_q);
    p_last_marks_end: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q) |->
            (acc_last_q == (sh_run_q && (sh_beat_q == BEAT_LAST))));
    // One tile, one column half: the half selects COLUMNS only and is fixed at
    // the descriptor.
    p_half_stable: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_run_q) |-> (acc_half_q == sh_half_q));

    // THE ALIASING GUARD (spec 2.2 wrap-once-then-clamp, spec 7.1 clamp). A
    // sweep step past the 12-bit port is presented past the physical row space
    // so tensor_mem drops it. A 12-bit truncating sweep would present rows
    // 4096..4110 as 0..14 -- LIVE rows -- which this forbids outright.
    p_fold_is_oob: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_run_q && sh_folded) |->
            (acc_row_q == ROW_OOB));
    p_fold_never_aliases: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_run_q && sh_folded) |->
            (acc_row_q >= ROWS_V));
    // Rows inside the port width pass through untouched: tensor_mem owns the
    // clamp for rows 512..4095, and folding them here would be a second policy.
    p_in_range_passes: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_run_q && !sh_folded) |->
            (acc_row_q == sh_sweep_q[ROW_W-1:0]));

    // ---- the spec 4.3 parity status ---------------------------------------
    // The status leads the drive by exactly PAR_LOOK LOGICAL cycles, stated as
    // an equality so a status with no drive behind it and a drive with no
    // status ahead of it are the same property.
    p_parity_leads_drive: assert property (@(posedge clk) disable iff (!rst_n)
        tick |-> (acc_valid_q == sh_pv_q[PAR_LOOK-1]));
    // ... and the parity it published is the TRUE sweep row's. A run's first
    // beat carries its own unfolded base, so the two arms cover every beat.
    p_parity_of_true_row: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_run_q)
            |-> (sh_pp_q[PAR_LOOK-1] == sh_sweep_q[0]));
    p_parity_of_base_row: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && !sh_run_q)
            |-> (sh_pp_q[PAR_LOOK-1] == acc_row_q[0]));
    // CLAMP-BLINDNESS, named: an out-of-range step still occupies its slot.
    p_parity_covers_folded: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && sh_folded) |-> sh_pv_q[PAR_LOOK-1]);

    // ---- the overwrite drive ----------------------------------------------
    // Driven on the sequencer's completion cycle itself, not one later: the
    // write presents at C + 1 through tensor_mem's depth-1 overwrite port, which
    // is the ACCEPTED +1 the module header documents.
    p_ovw_is_done: assert property (@(posedge clk) disable iff (!rst_n)
        ovw_valid_q == desc_done_q);
    p_ovw_payload: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && ovw_valid_q) |->
            (ovw_row_q == want_ovw_row && ovw_zero_q == want_ovw_zero));

    // ---- the completion stream ---------------------------------------------
    // head_done_q is owed to exactly two causes and to nothing else.
    p_done_exact: assert property (@(posedge clk) disable iff (!rst_n)
        tick |-> (head_done_q == (sh_tile_arm_q[RMW-1] || sh_move_arm_q)));
    // The two causes never coincide. They are ORed into one pulse, so a cycle
    // that owed both would retire one op and lose the other.
    p_done_no_merge: assert property (@(posedge clk) disable iff (!rst_n)
        tick |-> !(sh_tile_arm_q[RMW-1] && sh_move_arm_q));

    // ---- freeze ------------------------------------------------------------
    // A frozen cycle moves no flop: the walk, the lookahead, the queue and the
    // completion arms all hold, so a frozen cycle re-evaluates identically.
    p_frozen_holds: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(acc_valid_q) && $stable(acc_row_q) &&
                   $stable(acc_half_q) && $stable(acc_last_q) &&
                   $stable(head_done_q) && $stable(drain_parity_valid_q) &&
                   $stable(drain_parity_q)));

    // ---- X-discipline ------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({acc_valid_q, ovw_valid_q, head_done_q,
                     drain_parity_valid_q}));
    p_acc_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        acc_valid_q |-> !$isunknown({acc_row_q, acc_half_q, acc_last_q}));
    p_ovw_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        ovw_valid_q |-> !$isunknown({ovw_row_q, ovw_zero_q}));
    p_parity_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        drain_parity_valid_q |-> !$isunknown(drain_parity_q));

    // -----------------------------------------------------------------------
    // Reachability covers -- what the stimulus that ran actually visited
    // -----------------------------------------------------------------------
    c_run_start: cover property (@(posedge clk) disable iff (!rst_n)
        tick && acc_valid_q && !sh_run_q);
    // The 16-cycle cadence: a run starting on the cycle after the previous run's
    // last beat, with no gap between them.
    c_runs_abut: cover property (@(posedge clk) disable iff (!rst_n)
        (tick && acc_valid_q && acc_last_q) ##1 (tick && acc_valid_q));
    // The fold boundary actually reached, and a beat inside the physical row
    // space, so neither arm of the clamp claim is vacuous.
    c_folded_beat: cover property (@(posedge clk) disable iff (!rst_n)
        tick && acc_valid_q && sh_folded);
    c_live_row_beat: cover property (@(posedge clk) disable iff (!rst_n)
        tick && acc_valid_q && (acc_row_q < ROWS_V));
    // The zero-residual-lead bypass: a move whose descriptor rides its own
    // completion cycle, which a registered FIFO head could not present in time.
    c_bypass_move: cover property (@(posedge clk) disable iff (!rst_n)
        tick && desc_done_q && desc_is_move && (sh_mcnt_q == '0));
    c_queued_move: cover property (@(posedge clk) disable iff (!rst_n)
        tick && desc_done_q && (sh_mcnt_q != '0));
    // The spec 7.1 two-cycle same-parity seam.
    c_parity_seam: cover property (@(posedge clk) disable iff (!rst_n)
        (tick && drain_parity_valid_q) ##1
        (tick && drain_parity_valid_q && (drain_parity_q == $past(drain_parity_q))));
    c_freeze_mid_run: cover property (@(posedge clk) disable iff (!rst_n)
        stall && sh_run_q);
    c_done_adjacent: cover property (@(posedge clk) disable iff (!rst_n)
        (tick && head_done_q) ##1 (tick && head_done_q));

endmodule
