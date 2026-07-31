// tensor_cmd_fe_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_cmd_fe.sv,
// selected by a compile-time define. TB-only: this file is never in a synthesis
// or lint file list, and the module name differs from the real unit's so the
// two can never be confused for one another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the port contract, and each is registered as an expect-fail
// CTest naming the scenario that must catch it. Without them, a suite that
// checked nothing would look exactly like a suite that checked everything.
//
// Outside the mutation points the body follows the unit's, and with no define
// set it is behaviorally the unit — so a mutation arm differs from the real
// thing in one place only, and the scenario that fails names the clause that
// broke rather than "something about this file is different".
//
//   MUT_TMEMZ_FASTPATH   The completion shortcut spec section 4.6.1's RTL
//                        obligation names: a TMEMZ retires straight off the
//                        dispatch port instead of queueing, so it completes
//                        ahead of older ops. Occupancy stays self-consistent,
//                        so ONLY an arrival-order check can see it — which is
//                        the point.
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
//                        section 4.3 occupancy gate is told there is room for
//                        ops that are still outstanding in flight.
module tensor_cmd_fe_mut #(
    parameter int unsigned DEPTH          = tensor_pkg::TENSOR_FIFO_DEPTH,
    parameter int unsigned INFLIGHT_DEPTH = 8
) (
    input  logic                            clk,
    input  logic                            rst_n,

    input  logic                            disp_valid_q,
    input  tensor_pkg::tensor_cmd_t         disp_cmd_q,

    input  logic                            head_done_q,

    output logic                            seq_valid_q,
    output tensor_pkg::tensor_cmd_t         seq_cmd_q,
    output logic                            inflight_full_q,

    output logic                            head_valid_q,
    output tensor_pkg::tensor_cmd_t         head_cmd_q,

    output logic                            full_q,
    output logic [$clog2(DEPTH+1)-1:0]      size_q,
    output logic [$clog2(DEPTH+1):0]        pushes_q,

    output logic                            comp_valid,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0] comp_warp,
    output tensor_pkg::tensor_op_e          comp_op,

    input  logic                            seq_take,

    input  logic                            stall
);

    localparam int CMD_W = tensor_pkg::TENSOR_CMD_W;
    localparam int CNT_W = $clog2(DEPTH + 1);

    localparam logic [CNT_W-1:0] CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0] CNT_FULL = DEPTH[CNT_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // The dispatch push, which one arm diverts around the queues.
    logic cmd_push;
`ifdef MUT_TMEMZ_FASTPATH
    logic fast_retire;
    assign fast_retire = disp_valid_q
                      && (disp_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMZ);
    assign cmd_push = disp_valid_q && !fast_retire;
`else
    assign cmd_push = disp_valid_q;
`endif

    /* verilator lint_off UNUSEDSIGNAL */
    logic             cmd_q_full_q;
    logic [CNT_W-1:0] cmd_q_size_q;
    /* verilator lint_on UNUSEDSIGNAL */

    fifo_ram #(
        .WIDTH(CMD_W),
        .DEPTH(DEPTH)
    ) u_cmd_q (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (cmd_push),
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

    logic accept_fire;
    logic retire_fire;
    assign accept_fire = cmd_push && tick_en;
`ifdef MUT_SIZE_ON_TAKE
    assign retire_fire = seq_take && tick_en;
`else
    assign retire_fire = head_done_q && tick_en;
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

    // The retirement this cycle presents.
    logic comp_pulse;
`ifdef MUT_TMEMZ_FASTPATH
    assign comp_pulse = retire_fire || (fast_retire && tick_en);
`elsif MUT_COMP_NO_FREEZE
    // Not gated by tick_en: a held head_done_q presents its decrement on every
    // frozen cycle of the burst instead of once when the stall clears.
    assign comp_pulse = head_done_q;
`else
    assign comp_pulse = retire_fire;
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            size_q <= '0;
            full_q <= 1'b0;
        end else if (tick_en) begin
            size_q <= size_d;
            full_q <= (size_d == CNT_FULL);
        end
    end

    // The record the completion port names.
`ifdef MUT_COMP_IDENTITY_AT_TAKE
    // Latched when the op is TAKEN rather than read off the retire view when it
    // completes: one register instead of a queue read, and correct exactly when
    // nothing else is in flight.
    tensor_pkg::tensor_cmd_t taken_q;
    always_ff @(posedge clk) begin
        if (tick_en && seq_take) begin
            taken_q <= seq_cmd_q;
        end
    end
`endif

    // Only the two identity fields are read off it; the rest of the record
    // rides along because a whole-record mux is what the real unit's head read
    // is.
    /* verilator lint_off UNUSEDSIGNAL */
    tensor_pkg::tensor_cmd_t comp_src;
    /* verilator lint_on UNUSEDSIGNAL */
`ifdef MUT_TMEMZ_FASTPATH
    assign comp_src = fast_retire ? disp_cmd_q : head_cmd_q;
`elsif MUT_COMP_IDENTITY_AT_TAKE
    assign comp_src = taken_q;
`else
    assign comp_src = head_cmd_q;
`endif

`ifdef MUT_COMP_REGISTERED
    // The completion port given a flop of its own, so the decrement is
    // presented the cycle AFTER the completion cycle. Values and order are
    // untouched; only the cycle the pulse lands on moves, which puts a
    // scoreboard's counter one cycle behind the timing model's.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            comp_valid <= 1'b0;
        end else if (tick_en) begin
            comp_valid <= comp_pulse;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && comp_pulse) begin
            comp_warp <= comp_src.warp;
            comp_op   <= comp_src.op;
        end
    end
`else
    assign comp_valid = comp_pulse;
    assign comp_warp  = comp_src.warp;
    assign comp_op    = comp_src.op;
`endif

endmodule
