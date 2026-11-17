// tensor_cmd_fe — the tensor orchestrator's command front-end: the arrival-ordered queue every
// TMEM-writing op enters, the in-order handoff to the sequencer, and the completion serializer
// that drives the per-warp outstanding-tensor decrement.
//
// Spec: §2.5, §4.3, §4.6.1, §4.7, §8, §9.1.
// Sim: TensorUnit (sim/src/timing/tensor_unit.cpp). accept() is the dispatch push; the sim's
// fifo_ spans both queues here, its scheduled_/filled_ prefixes being the taken entries;
// commit()'s completion pop with scoreboard_->decrement_outstanding_tensor() is the completion
// port; current_fifo_size() / current_fifo_pushes() are size_q / pushes_q.
//
// Two queues, because an op is taken (by tensor_stage's fill) long before it completes and a
// show-ahead FIFO presents only its head:
//   u_cmd_q    (fifo_ram, DEPTH)           head = oldest op not yet taken  -> seq_valid_q/seq_cmd_q
//   u_inflight (fifo_reg, INFLIGHT_DEPTH)  head = oldest taken, not completed -> head_*_q, comp_*
// The rtl/common FIFOs are used unmodified, so their show-ahead and freeze contracts hold here.
//
// Ports:
//   disp_*        REGISTERED forward from tensor_dispatch; no backpressure (legality 1).
//   seq_* out     REGISTERED forward, show-ahead; consumed in order by seq_take.
//   seq_take      COMBINATIONAL backward from tensor_stage (legality 2).
//   head_*_q out  REGISTERED forward, show-ahead: the only op that can complete.
//   head_done_q   REGISTERED forward from tensor_drain: high during C, the cycle the head op's
//                 final TMEM write is presented (§4.6.1 completion rule) (legality 3).
//   full_q, size_q, pushes_q  REGISTERED forward to the scheduler's §4.3 occupancy gate.
//   comp_*        COMBINATIONAL backward to the scoreboard, during C (timing_discipline row 22).
//   stall         REGISTERED backward freeze (§4.7): enables every register and gates comp_valid.
//
// Interface legality (deliberately unguarded, as in fifo_ram / fifo_reg):
//   1. disp_valid_q while full_q: the §4.3 gate counts against size_q and pushes_q, and size_q
//      is never below u_cmd_q's own occupancy, so a gate that respects it protects that queue.
//   2. seq_take while !seq_valid_q or inflight_full_q.
//   3. head_done_q while !head_valid_q. An op accepted at A reaches the in-flight head during
//      A+2 at the earliest; the tightest real schedule (an idle TMEMZ) retires at A+3.
//
// Invariants:
//   1. Completions leave in arrival order for all warps jointly, hence per warp. This is
//      load-bearing: TWAIT imm=N infers that all but the newest N ops have landed (§2.5,
//      §9.1), and the functional model would show no symptom of a violation. It is structural:
//      both queues are strict FIFOs, seq_take is u_cmd_q's only exit and head_done_q is
//      u_inflight's only exit, and no index or tag names another entry.
//   2. At most one completion per cycle (one head, one pop; §4.6.1 serialization).
//   3. A frozen cycle accepts, takes and retires nothing; head_done_q holds through the
//      freeze, so the pulse re-presents once on the first unfrozen cycle.
//   4. INFLIGHT_DEPTH must never limit admission: tensor_core_cluster sizes it from the staging
//      buffer's admit depth and the started-op bound; the default 8 serves standalone use.
module tensor_cmd_fe #(
    // Command-queue capacity: spec §4.6.1's tensor_fifo_depth.
    parameter int unsigned DEPTH          = tensor_pkg::TENSOR_FIFO_DEPTH,
    // Taken-but-not-completed capacity (invariant 4).
    parameter int unsigned INFLIGHT_DEPTH = 8
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Dispatch in (timing_discipline.md row 7). Illegal while full_q.
    input  logic                            disp_valid_q,
    input  tensor_pkg::tensor_cmd_t         disp_cmd_q,

    // Completion event in: high during C. Illegal while !head_valid_q.
    input  logic                            head_done_q,

    // Arrival head out: the oldest op not yet taken.
    output logic                            seq_valid_q,
    output tensor_pkg::tensor_cmd_t         seq_cmd_q,
    output logic                            inflight_full_q,

    // In-flight head out: the oldest taken, not-yet-completed op.
    output logic                            head_valid_q,
    output tensor_pkg::tensor_cmd_t         head_cmd_q,

    // Occupancy out (timing_discipline.md row 21(b)). size_q counts accepted, not-yet-completed
    // ops in either queue; full_q is size_q == DEPTH. pushes_q counts accepted dispatches and
    // wraps; the scheduler subtracts it from its issued total modulo its width, exact because
    // the difference is bounded by DEPTH.
    output logic                            full_q,
    output logic [$clog2(DEPTH+1)-1:0]      size_q,
    output logic [$clog2(DEPTH+1):0]        pushes_q,

    // Completion out (timing_discipline.md row 22): presented during C from registered sources;
    // the scoreboard stages the decrement that cycle.
    output logic                            comp_valid,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0] comp_warp,
    output tensor_pkg::tensor_op_e          comp_op,

    // Take of the arrival head. Illegal while !seq_valid_q or inflight_full_q.
    input  logic                            seq_take,

    // wb_arbiter's registered stall, high on a frozen cycle.
    input  logic                            stall
);

    localparam int CMD_W = tensor_pkg::TENSOR_CMD_W;
    localparam int CNT_W = $clog2(DEPTH + 1);

    localparam logic [CNT_W-1:0] CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0] CNT_FULL = DEPTH[CNT_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- queues ------------------------------------------------------------
    // The arrival queue's own occupancy is unused: the §4.3 gate needs size_q below.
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
        .push        (disp_valid_q),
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

    // The in-flight queue's occupancy is unused; its capacity reaches tensor_stage as
    // inflight_full_q.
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
    assign accept_fire = disp_valid_q && tick_en;
    assign retire_fire = head_done_q  && tick_en;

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

    // The retiring op's identity is the in-flight head, which holds through C because the pop
    // is registered; comp_valid qualifies it and carries the freeze.
    assign comp_valid = retire_fire;
    assign comp_warp  = head_cmd_q.warp;
    assign comp_op    = head_cmd_q.op;

endmodule
