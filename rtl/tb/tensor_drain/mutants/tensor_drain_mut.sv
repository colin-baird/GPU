// tensor_drain_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_drain.sv,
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
// Outside the mutation points the body is the unit's, CHARACTER FOR CHARACTER,
// and with no define set it is behaviorally the unit — so a mutation arm
// differs from the real thing in one place only, and the scenario that fails
// names the clause that broke rather than "something about this file is
// different". The no-define build is registered as its own CTest for exactly
// that reason, and rtl/tb/mutant_drift_guard.py checks the character-for-
// character claim mechanically: it collapses every `ifdef MUT_* construct to
// its `else arm and diffs the result against the unit, so a campaign that
// edits the unit without regenerating this copy goes red instead of leaving
// vacuous gates behind.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif, or as an `ifdef with no `else where it only ADDS code.
// The guard refuses any other shape.
//
//   MUT_WALK_OFF_BY_ONE  The lead pipe one stage short — the uncompensated P
//                        shift a deeper staging read-out leaves behind, since P
//                        moves earlier relative to S and this offset must grow
//                        with it. The whole accumulate run is then presented one
//                        cycle early. Every beat still carries the right row, the
//                        right half and the right `last`, and the completion
//                        still trails the last beat by the RMW depth — only
//                        WHICH CYCLE the run occupies moves, which is what an
//                        absolute-cycle expectation exists for.
//   MUT_ROW_NO_INCREMENT The sweep counter never advances: all DIM beats present
//                        the tile's base row. The op still completes on schedule
//                        and the parity status still leads by three, so only a
//                        check on the row a beat CARRIES sees it.
//   MUT_LAST_ON_WRONG_BEAT
//                        `last` marked on beat DIM-2 instead of DIM-1. The run
//                        is still the right length and still starts on the right
//                        cycle; the end-of-tile marker tensor_mem's completion
//                        pulse rides is what moves.
//   MUT_SWEEP_12BIT      THE CATASTROPHE the header's 13-bit sweep exists to
//                        prevent: a 12-bit counter with no fold, so a tile based
//                        near the top of the row space presents rows 4096..4110
//                        as 0..14 — LIVE rows, silently corrupted by a write
//                        spec §2.2's wrap-once-then-clamp rule says to DROP.
//                        Every cycle, every valid and every completion is
//                        unchanged, so only a check on the row VALUE of a folded
//                        beat sees it.
//   MUT_MOVE_DONE_AT_C   A move retires on its sequencer completion cycle C —
//                        the cycle the TIMING MODEL puts it on — instead of at
//                        C + 1 where its TMEM write is actually presented. The
//                        only way to reach C from a REGISTERED completion pulse
//                        that arrives during C is a combinational path, which is
//                        precisely why the module header records the +1 as
//                        irreducible at this boundary. This arm exists to prove
//                        the divergence is PINNED as the unit's contract rather
//                        than tolerated as an accident.
//   MUT_DONE_TMMA_LATE   The tile completion arm four cycles deep instead of
//                        R - 1, so a tile retires after the move that started on
//                        its completion cycle: an ARRIVAL-ORDER inversion in the
//                        serialized completion stream tensor_cmd_fe pops in
//                        order.
//   MUT_DONE_EARLY       A tile retires on its last accumulate BEAT rather than
//                        when that beat's write is PRESENTED, dropping the RMW
//                        depth from the uniform completion rule.
//   MUT_PARITY_LOOKAHEAD_TWO
//                        The §4.3 status published two cycles ahead of the
//                        accumulate read instead of three. The consuming
//                        scheduler evaluates the gate in its SELECT rank and the
//                        TMEMRD it admits presents its row query three edges
//                        later, so a two-ahead status gates the wrong cycle —
//                        and, because the blocked parity alternates every drain
//                        cycle, gates it with the INVERTED verdict, which is why
//                        the alignment is checked rather than the shape.
//   MUT_PARITY_LOOKAHEAD_FOUR
//                        The same error the other way: the status taken off the
//                        walk's next state, four cycles ahead of the drive.
//   MUT_PARITY_FROM_FOLD The status parity taken from the 12-bit FOLDED drive
//                        instead of the true 13-bit sweep row. ROW_OOB is odd, so
//                        every out-of-range step reports odd and the alternation
//                        the two-cycle port-conflict bound rests on collapses.
//   MUT_NO_BYPASS        The zero-residual-lead bypass removed, so a move whose
//                        descriptor rides its own completion cycle is served from
//                        a queue head that does not hold it. That is the tightest
//                        schedule the architecture produces and the one case a
//                        registered FIFO head cannot present in time.
//   MUT_WALK_NO_FREEZE   The walk and the lookahead ignore the global freeze
//                        while the carry stages still honour it, so a frozen
//                        cycle advances the schedule and the published
//                        lookahead alignment slips.

module tensor_drain_mut #(
    // Tensor array dimension: spec §4.6.1's tensor_array_dim. Sets the
    // output-row run length; the package's latency constants are derived from
    // the package dimension, not from this parameter (tensor_seq's precedent).
    parameter int unsigned DIM        = tensor_pkg::TENSOR_ARRAY_DIM,
    // Published-but-not-yet-consumed descriptor capacity (see the header).
    parameter int unsigned DESC_DEPTH = 8
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // Descriptor stream in (REGISTERED forward: tensor_seq's flop outputs —
    // one pulse per started op, in start order, at most one per cycle).
    // desc_done_q is the separate completion wire, high during a MOVE's
    // sequencer completion cycle C and never for a TMMA.
    input  logic                                       desc_valid_q,
    input  tensor_pkg::tensor_op_e                     desc_op_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          desc_row_q,
    input  logic                                       desc_hi_q,
    input  logic                                       desc_done_q,

    // Accumulate drive out (REGISTERED forward: tensor_mem's accumulate port.
    // The beat's data comes from tensor_array on the same cycle; these are the
    // absolute row, column half and end-of-tile marker that qualify it).
    output logic                                       acc_valid_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]          acc_row_q,
    output logic                                       acc_half_q,
    output logic                                       acc_last_q,

    // Overwrite drive out (REGISTERED forward: tensor_mem's overwrite port,
    // driven on a move's sequencer completion cycle — see the divergence note
    // in the header). ovw_zero_q selects the payload the cluster presents on
    // tensor_mem's ovw_data_q: an all-zero row for TMEMZ, or the scratchpad
    // burst return the streamer has on the bus this cycle for TMEMLD.
    output logic                                       ovw_valid_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]          ovw_row_q,
    output logic                                       ovw_zero_q,

    // Completion out (REGISTERED forward: tensor_cmd_fe's head_done_q, high
    // during the cycle the retiring op's final TMEM write is presented — the
    // uniform completion rule of §4.6.1. At most one per cycle, in arrival
    // order, by construction: a TMMA's completion and a move's are separated
    // by the sequencer's own ordering rules).
    output logic                                       head_done_q,

    // Drain-read parity status out (REGISTERED forward: the scheduler's §4.3
    // TMEMRD row-parity issue gate). Valid says an accumulate read is on the
    // schedule three cycles from now — the lookahead §4.3 fixes from the
    // consuming scheduler's SELECT-rank gate; the parity is that read's row
    // parity. Clamp-blind, mirroring the sim's accumulate_read_parity().
    output logic                                       drain_parity_valid_q,
    output logic                                       drain_parity_q,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in this unit).
    input  logic                                       stall
);

    localparam int ROW_W     = tensor_pkg::TMEM_ROW_W;           // 12
`ifdef MUT_SWEEP_12BIT
    localparam int SWEEP_W   = ROW_W;
`else
    localparam int SWEEP_W   = ROW_W + 1;                        // 13, see header
`endif
    localparam int BEAT_W    = $clog2(DIM);
    localparam int ARRAY_LAT = tensor_pkg::TENSOR_ARRAY_LAT;     // L
    localparam int RMW       = tensor_pkg::TMEM_RMW_PIPE;        // R

    // Descriptor record: everything the drain side reads off a descriptor.
    // The op class collapses to one bit here — the walk is armed by the TMMA
    // lead pipe, so all a dequeued record has to say is which payload a move
    // wants on the overwrite port.
    localparam int DESC_W = ROW_W + 2;

    // Lead pipe depth: a TMMA's first accumulate read is at P + 3 + L, its
    // lookahead beat THREE cycles earlier at P + L, and the register that
    // loads the walk is armed the cycle before that, at P + L - 1. A
    // descriptor pulses at P, so the arm is the shift register's
    // (ARRAY_LAT-1)-th stage. The lookahead depth and the port chain's depth
    // move together — see the port drive below — so the accumulate read's
    // absolute cycle is unchanged.
`ifdef MUT_WALK_OFF_BY_ONE
    localparam int LEAD_D = ARRAY_LAT - 2;
`else
    localparam int LEAD_D = ARRAY_LAT - 1;
`endif
    // Completion arm depth: the last beat's write is presented R cycles after
    // the beat, and head_done_q is a register, so the arm leads it by one.
`ifdef MUT_DONE_TMMA_LATE
    localparam int DONE_D = RMW + 3;
`else
    localparam int DONE_D = RMW - 1;
`endif

    // Elaboration guard: invariant 4 needs L > TENSOR_RD_LEAD (design note); the lead pipe needs
    // LEAD_D >= 2.
    localparam int BAD_LAT = (ARRAY_LAT <= tensor_pkg::TENSOR_RD_LEAD || LEAD_D < 2) ? 1 : 0;
    generate
    if (BAD_LAT != 0) begin : g_lat_guard
        tensor_drain_needs_array_latency_above_read_out_lead u_static_assert ();
    end
    endgenerate

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(DIM - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
    localparam int BEAT_LAST_I = DIM - 1;

    localparam logic [BEAT_W-1:0]  BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]  BEAT_LAST = BEAT_LAST_I[BEAT_W-1:0];
    localparam logic [SWEEP_W-1:0] SWEEP_ONE = {{(SWEEP_W-1){1'b0}}, 1'b1};
    // The row a folded (>= 4096) sweep step is presented as: past TMEM_ROWS,
    // so tensor_mem's §7.1 clamp drops the write.
    localparam logic [ROW_W-1:0]   ROW_OOB   = {ROW_W{1'b1}};

    logic tick_en;
    assign tick_en = !stall;

    // ---- descriptor decode -------------------------------------------------
    logic desc_is_tmma;
    logic desc_is_zero;
    assign desc_is_tmma = desc_valid_q && (desc_op_q == tensor_pkg::TENSOR_OP_TMMA);
    assign desc_is_zero = (desc_op_q == tensor_pkg::TENSOR_OP_TMEMZ);

    // ---- descriptor queue --------------------------------------------------
    // The queue's occupancy outputs are unused: capacity is a producer-side
    // legality contract (see the header's sizing note), not a runtime gate —
    // the sequencer's own ordering is what bounds the population.
    /* verilator lint_off UNUSEDSIGNAL */
    logic                            q_full_q;
    logic [$clog2(DESC_DEPTH+1)-1:0] q_size_q;
    logic [$clog2(DESC_DEPTH+1):0]   q_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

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

    // The r = 0 move: it completes on its own descriptor cycle, so it is
    // served straight off the descriptor and never enters the queue. An empty
    // queue identifies it exactly (see the header).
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
    // A reset-backed shift register rather than a pipe_delay instance:
    // pipe_delay carries no reset (its contents are datapath, consumed under a
    // parent's valid), and this is CONTROL — an X here would arm a phantom
    // walk, which rtl/CLAUDE.md rule 5 forbids. tensor_mem's acc_vld_q is the
    // in-tree precedent for the split: reset-backed valids, no-reset payloads.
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
    // The walk itself, run THREE cycles ahead of the port drive. During cycle
    // T these registers describe the accumulate read of cycle T+3: pre_valid_q
    // says one is scheduled, pre_row_q is its absolute 13-bit sweep row (see
    // the header — 12 bits would alias rows 4096+ onto live rows), pre_half_q
    // its column half.
    //
    // A new run's arm lands on the LAST beat of the previous one at the
    // 16-cycle back-to-back cadence, so the load takes priority over the
    // advance and the two runs abut with neither a gap nor a lost beat.
    logic                pre_valid_q;
    logic [BEAT_W-1:0]   pre_beat_q;
    logic [SWEEP_W-1:0]  pre_row_q;
    logic                pre_half_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pre_valid_q <= 1'b0;
            pre_beat_q  <= '0;
            pre_row_q   <= '0;
            pre_half_q  <= 1'b0;
`ifdef MUT_WALK_NO_FREEZE
        end else begin
`else
        end else if (tick_en) begin
`endif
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

    // The 12-bit port drive. Only the 13th bit needs folding: rows 512..4095
    // are representable and tensor_mem clamps them itself.
    logic [ROW_W-1:0] pre_row_fold;
`ifdef MUT_SWEEP_12BIT
    assign pre_row_fold = pre_row_q;
`else
    assign pre_row_fold = pre_row_q[SWEEP_W-1] ? ROW_OOB : pre_row_q[ROW_W-1:0];
`endif

    // The §4.3 status is the lookahead walk published as-is — clamp-blind,
    // and the true sweep parity rather than the folded drive's.
`ifdef MUT_PARITY_LOOKAHEAD_TWO
    logic               lag1_valid_q;
    logic [SWEEP_W-1:0] lag1_row_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lag1_valid_q <= 1'b0;
        end else if (tick_en) begin
            lag1_valid_q <= pre_valid_q;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && pre_valid_q) begin
            lag1_row_q <= pre_row_q;
        end
    end
    assign drain_parity_valid_q = lag1_valid_q;
    assign drain_parity_q       = lag1_row_q[0];
`elsif MUT_PARITY_LOOKAHEAD_FOUR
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
    // THREE registers carry the lookahead walk to the port, which is what
    // makes the status three cycles ahead of the read by construction rather
    // than by an offset computed twice. The count is set by the consumer: the
    // §4.3 gate is evaluated in the scheduler's SELECT rank, and a TMEMRD
    // selected there presents its row query three cycles later (SELECT -> ACT
    // -> operand collect -> the ALU's face cycle, which is where tm_req
    // stands). The lead pipe is one shallower by exactly this stage's arrival,
    // so the accumulate read's absolute cycle P + 3 + L is unchanged and so is
    // every write, completion and port grant derived from it.
    logic             acc_v2_q;
    logic [ROW_W-1:0] acc_row2_q;
    logic             acc_half2_q;
    logic             acc_last2_q;

    logic             acc_v1_q;
    logic [ROW_W-1:0] acc_row1_q;
    logic             acc_half1_q;
    logic             acc_last1_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc_v2_q    <= 1'b0;
            acc_v1_q    <= 1'b0;
            acc_valid_q <= 1'b0;
        end else if (tick_en) begin
            acc_v2_q    <= pre_valid_q;
            acc_v1_q    <= acc_v2_q;
            acc_valid_q <= acc_v1_q;
        end
    end

    // no-reset: each stage's payload is only consumed under its own valid
    // (acc_v2_q / acc_v1_q / acc_valid_q, all reset above).
    always_ff @(posedge clk) begin
        if (tick_en) begin
            if (pre_valid_q) begin
                acc_row2_q  <= pre_row_fold;
                acc_half2_q <= pre_half_q;
                acc_last2_q <= pre_last;
            end
            if (acc_v2_q) begin
                acc_row1_q  <= acc_row2_q;
                acc_half1_q <= acc_half2_q;
                acc_last1_q <= acc_last2_q;
            end
            if (acc_v1_q) begin
                acc_row_q  <= acc_row1_q;
                acc_half_q <= acc_half1_q;
                acc_last_q <= acc_last1_q;
            end
        end
    end

    // ---- overwrite port drive ---------------------------------------------
    // Driven on the sequencer's completion cycle; the write presents the cycle
    // after (tensor_mem's depth-1 overwrite port) — the +1 divergence the
    // header documents. desc_done_q is wired through rather than re-registered
    // so the drive lands on that cycle and not one later; it is a flop output
    // of the sequencer, so the port still sees registered forward data
    // (tensor_seq's own read-port pass-through is the precedent).
    assign ovw_valid_q = desc_done_q;
    assign ovw_row_q   = mov_bypass ? desc_row_q  : q_head_row;
    assign ovw_zero_q  = mov_bypass ? desc_is_zero : q_head_zero;

    // ---- completion --------------------------------------------------------
    // A TMMA retires on the cycle its LAST accumulate write is presented — R
    // cycles after that row's beat, clamped or not, so a fully dropped tail
    // still completes on schedule. A move retires the cycle its overwrite
    // write is presented.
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

endmodule
