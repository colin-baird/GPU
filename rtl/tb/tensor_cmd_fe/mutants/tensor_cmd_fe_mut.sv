// tensor_cmd_fe_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_cmd_fe.sv,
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
//   MUT_TMEMZ_FASTPATH   The completion shortcut spec §4.6.1's RTL obligation
//                        names: a TMEMZ retires straight off the dispatch port
//                        instead of queueing, so it completes ahead of older
//                        ops. Occupancy stays self-consistent, so ONLY an
//                        arrival-order check can see it — which is the point.
//   MUT_COMP_IDENTITY_AT_TAKE
//                        The other shape of an out-of-order retirement: the
//                        queue order is right, but the completion port names
//                        the op most recently TAKEN instead of the one that
//                        retired. Indistinguishable from correct whenever at
//                        most one op is in flight, which is why the arrival-
//                        order scenario keeps several in flight at once.
//   MUT_COMP_NO_FREEZE   The completion pulse is not gated by tick_en, so a
//                        held head_done_q presents a decrement on every frozen
//                        cycle of a burst instead of exactly one when the stall
//                        clears.
//   MUT_COMP_REGISTERED  The completion port given a flop of its own, so the
//                        decrement lands one cycle after the completion cycle
//                        and a scoreboard's counter falls one cycle behind the
//                        timing model's. Order and identity are untouched:
//                        only a check that pins the pulse to the completion
//                        cycle itself can see it.
//   MUT_SIZE_ON_TAKE     size_q counts the arrival queue alone (it decrements
//                        on the take rather than on the completion), so the
//                        §4.3 occupancy gate is told there is room for ops that
//                        are still outstanding in flight.

module tensor_cmd_fe_mut #(
    // Command-queue capacity: spec §4.6.1's tensor_fifo_depth.
    parameter int unsigned DEPTH          = tensor_pkg::TENSOR_FIFO_DEPTH,
    // Taken-but-not-completed capacity (see the header).
    parameter int unsigned INFLIGHT_DEPTH = 8
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Dispatch in (REGISTERED forward: the operand collector's flop outputs,
    // timing_discipline.md row 7's opcoll->unit pull). Illegal while full_q.
    input  logic                            disp_valid_q,
    input  tensor_pkg::tensor_cmd_t         disp_cmd_q,

    // Completion event in (REGISTERED forward: the drain tracker's flop
    // output, high on the cycle the head op's final TMEM write is presented).
    // Illegal while !head_valid_q.
    input  logic                            head_done_q,

    // Sequencer view out (REGISTERED forward, show-ahead): the oldest op not
    // yet taken, consumed in order via seq_take.
    output logic                            seq_valid_q,
    output tensor_pkg::tensor_cmd_t         seq_cmd_q,
    output logic                            inflight_full_q,

    // Retire view out (REGISTERED forward, show-ahead): the oldest taken,
    // not-yet-completed op — the completion candidate and the drain side's
    // descriptor source.
    output logic                            head_valid_q,
    output tensor_pkg::tensor_cmd_t         head_cmd_q,

    // Occupancy out (REGISTERED forward: the scheduler's §4.3 tensor-FIFO
    // occupancy gate, timing_discipline.md row 21(b)). size_q counts every
    // accepted, not-yet-completed op wherever it sits (arrival queue,
    // in-flight queue, or in transit between them); pushes_q is a free-running
    // count of accepted dispatches that WRAPS — the scheduler computes
    // in-flight-but-not-yet-pushed = its own issued total minus pushes_q in
    // modular arithmetic, exact because the difference is bounded by DEPTH.
    // full_q is size_q's structural companion: the condition the §4.3 gate
    // must never let a dispatch cross.
    output logic                            full_q,
    output logic [$clog2(DEPTH+1)-1:0]      size_q,
    output logic [$clog2(DEPTH+1):0]        pushes_q,

    // Completion out (COMBINATIONAL backward: producer = this unit's
    // completion serializer, consumer = the scoreboard's per-warp
    // outstanding-tensor counter, which stages the decrement into its next_
    // state during the same cycle — timing_discipline.md row 22). Presented
    // during the completion cycle, out of registered sources (the drain
    // tracker's done flop and the in-flight head's flops) through one mux.
    // At most one per cycle by construction — one head, one pop.
    output logic                            comp_valid,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0] comp_warp,
    output tensor_pkg::tensor_op_e          comp_op,

    // Backward control in (COMBINATIONAL: producer = the stream sequencer,
    // consumer = this unit). Illegal while !seq_valid_q or inflight_full_q.
    input  logic                            seq_take,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in this unit).
    input  logic                            stall
);

    localparam int CMD_W = tensor_pkg::TENSOR_CMD_W;
    localparam int CNT_W = $clog2(DEPTH + 1);

    localparam logic [CNT_W-1:0] CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0] CNT_FULL = DEPTH[CNT_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- queues ------------------------------------------------------------
    // The arrival queue's own occupancy outputs are unused: this unit tracks
    // accepted-but-not-completed ops itself (below), which is the quantity the
    // §4.3 gate needs and is never smaller than the arrival queue's own count.
    /* verilator lint_off UNUSEDSIGNAL */
    logic             cmd_q_full_q;
    logic [CNT_W-1:0] cmd_q_size_q;
    /* verilator lint_on UNUSEDSIGNAL */

`ifdef MUT_TMEMZ_FASTPATH
    // The dispatch push diverted around both queues for a TMEMZ.
    logic fast_retire;
    logic cmd_push;
    assign fast_retire = disp_valid_q
                      && (disp_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMZ);
    assign cmd_push = disp_valid_q && !fast_retire;
`endif
    fifo_ram #(
        .WIDTH(CMD_W),
        .DEPTH(DEPTH)
    ) u_cmd_q (
        .clk         (clk),
        .rst_n       (rst_n),
`ifdef MUT_TMEMZ_FASTPATH
        .push        (cmd_push),
`else
        .push        (disp_valid_q),
`endif
        .push_data   (disp_cmd_q),
        .head_valid_q(seq_valid_q),
        .head_data_q (seq_cmd_q),
        .full_q      (cmd_q_full_q),
        .size_q      (cmd_q_size_q),
        .pushes_q    (pushes_q),
        .pop         (seq_take),
        .stall       (stall)
    );

    localparam int IN_CNT_W = $clog2(INFLIGHT_DEPTH + 1);

    // The in-flight queue's occupancy outputs are unused for the same reason:
    // its capacity is a producer-side legality contract (inflight_full_q),
    // and the §4.3 gate counts ops, not the queue they currently sit in.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [IN_CNT_W-1:0] inflight_size_q;
    logic [IN_CNT_W:0]   inflight_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    fifo_reg #(
        .WIDTH(CMD_W),
        .DEPTH(INFLIGHT_DEPTH)
    ) u_inflight (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (seq_take),
        .push_data   (seq_cmd_q),
        .head_valid_q(head_valid_q),
        .head_data_q (head_cmd_q),
        .full_q      (inflight_full_q),
        .size_q      (inflight_size_q),
        .pushes_q    (inflight_pushes_q),
        .pop         (head_done_q),
        .stall       (stall)
    );

    // ---- occupancy + completion -------------------------------------------
    logic accept_fire;
    logic retire_fire;
`ifdef MUT_TMEMZ_FASTPATH
    assign accept_fire = cmd_push && tick_en;
`else
    assign accept_fire = disp_valid_q && tick_en;
`endif
`ifdef MUT_SIZE_ON_TAKE
    assign retire_fire = seq_take     && tick_en;
`else
    assign retire_fire = head_done_q  && tick_en;
`endif

    logic [CNT_W-1:0] size_d;
    always_comb begin
        size_d = size_q;
        if (accept_fire && !retire_fire) begin
            size_d = size_q + CNT_ONE;
        end else if (retire_fire && !accept_fire) begin
            size_d = size_q - CNT_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            size_q <= '0;
            full_q <= 1'b0;
        end else if (tick_en) begin
            size_q <= size_d;
            full_q <= (size_d == CNT_FULL);
        end
    end

    // The decrement pulse and the retiring op's identity, presented during the
    // completion cycle itself. The identity is the in-flight head's — the pop
    // is registered, so head_cmd_q holds the retiring op for the whole of that
    // cycle — and is qualified by comp_valid, which carries the freeze.
`ifdef MUT_COMP_IDENTITY_AT_TAKE
    // Latched when the op is TAKEN rather than read off the retire view when
    // it completes: one register instead of a queue read, and correct exactly
    // when nothing else is in flight.
    tensor_pkg::tensor_cmd_t taken_q;
    always_ff @(posedge clk) begin
        if (tick_en && seq_take) begin
            taken_q <= seq_cmd_q;
        end
    end
`endif
`ifdef MUT_TMEMZ_FASTPATH
    assign comp_valid = retire_fire || (fast_retire && tick_en);
    assign comp_warp  = fast_retire ? disp_cmd_q.warp : head_cmd_q.warp;
    assign comp_op    = fast_retire ? disp_cmd_q.op   : head_cmd_q.op;
`elsif MUT_COMP_IDENTITY_AT_TAKE
    assign comp_valid = retire_fire;
    assign comp_warp  = taken_q.warp;
    assign comp_op    = taken_q.op;
`elsif MUT_COMP_NO_FREEZE
    assign comp_valid = head_done_q;
    assign comp_warp  = head_cmd_q.warp;
    assign comp_op    = head_cmd_q.op;
`elsif MUT_COMP_REGISTERED
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            comp_valid <= 1'b0;
        end else if (tick_en) begin
            comp_valid <= retire_fire;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && retire_fire) begin
            comp_warp <= head_cmd_q.warp;
            comp_op   <= head_cmd_q.op;
        end
    end
`else
    assign comp_valid = retire_fire;
    assign comp_warp  = head_cmd_q.warp;
    assign comp_op    = head_cmd_q.op;
`endif

endmodule
