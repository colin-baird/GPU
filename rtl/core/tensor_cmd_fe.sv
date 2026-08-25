// tensor_cmd_fe — the tensor orchestrator's command front-end (spec §4.6.1):
// the single arrival-ordered command queue that every TMEM-writing op from
// every warp enters, the in-order handoff of queued ops to the stream
// sequencer, and the completion serializer that drives the backward per-warp
// outstanding-tensor decrement (spec §8).
//
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp). `accept()` is the
// dispatch push below; `fifo_` is this unit's two queues taken together (see
// "Two cursors" — the sim's single deque carries entries from accept to
// completion, and its `scheduled_`/`filled_` prefixes are exactly the entries
// this unit has handed to the sequencer); `commit()`'s completion pop plus
// `scoreboard_->decrement_outstanding_tensor(warp)` is the completion port.
// `current_fifo_size()` / `current_fifo_pushes()` are size_q / pushes_q.
//
// This unit holds no datapath: it queues records, orders them, and retires
// them. The array feed, the operand fills and the TMEM drain live in the
// sequencer, the operand staging buffer and the drain tracker, which read this
// unit's two heads.
//
// ---------------------------------------------------------------------
// Two cursors, two heads
//
// A command lives through three points: it is ACCEPTED (dispatch), it is TAKEN
// by the sequencer (the first consumer that needs its descriptor — the operand
// staging fill), and it COMPLETES (its final TMEM write is presented). Ops are
// taken in arrival order and complete in arrival order, but the two cursors are
// far apart: a TMMA's fill starts tens of cycles before its completion, and the
// staging buffer runs fills for ops ahead of the one streaming, so several ops
// are always taken-but-not-completed.
//
// A show-ahead FIFO presents exactly one entry — its head — so one queue cannot
// serve both cursors. The front-end therefore holds two:
//
//   dispatch --> u_cmd_q (fifo_ram, DEPTH) --> seq_* --seq_take--> u_inflight
//                arrival queue: head = the        |  (fifo_reg, INFLIGHT_DEPTH)
//                OLDEST NOT-YET-TAKEN op          |  in-flight queue: head =
//                                                 v  the OLDEST NOT-YET-
//                                       head_* / completion   COMPLETED op
//
//   - `seq_valid_q` / `seq_cmd_q` is the sequencer's ordered read view: the
//     oldest op not yet taken. The sequencer consumes it with `seq_take`, one
//     op per cycle, in queue order — it cannot skip, reorder or peek past it.
//     Taking an op transfers the record into the in-flight queue; the consumers
//     own the descriptor from that point (the staging slot, the stream
//     counters, the drain row walk).
//   - `head_valid_q` / `head_cmd_q` is the retire view: the oldest op that has
//     been taken and has not completed. It is the only op that can complete,
//     and it carries the record the drain side needs (warp, op class,
//     effective_row) for as long as that op is the oldest in flight.
//
// The deep queue is the block-RAM-backed fifo_ram (a 128-entry command queue is
// exactly what it exists for); the in-flight queue is the flop-based fifo_reg,
// because it holds only the handful of ops the datapath can have in flight and
// its storage must not become a third M10K pair. Both are rtl/common blocks
// used unmodified, so their show-ahead and freeze contracts are this unit's.
//
// INFLIGHT_DEPTH bounds the taken-but-not-completed population. At the default
// geometry that is the staging buffer's fill prefetch (tensor_stage_pair_slots
// = 2 pairs) plus the ops between a weight-stream start and its completion
// (floor(TENSOR_TMMA_LAT / 16) + 1 = 4 — the starts that fit the half-open
// window [S, S + TENSOR_TMMA_LAT) at the 16-cycle steady-state cadence) —
// six, so the default 8 carries margin. The exact bound
// is a property of the sequencer and the staging buffer; this parameter is the
// place it gets pinned once those units set it.
//
// ---------------------------------------------------------------------
// The wait_group contract (why nothing here may retire out of order)
//
// Per-warp in-order completion is LOAD-BEARING for correctness, not an
// ordering convenience: `TWAIT imm = N` releases when a warp's
// outstanding-tensor counter is <= N and infers from that "everything but my
// newest N ops has landed" (spec §2.5, §4.6.1, §9.1). A completion shortcut
// that retired an op ahead of an older one — a TMEMZ fast path, a
// "short op skips the queue" bypass — would silently break wait_group kernels,
// with NO functional-simulator symptom, because the functional model applies
// every TMEM effect at issue.
//
// The property is structural here, not a rule the logic checks:
//   - Ops enter u_cmd_q in arrival order and it is strictly FIFO.
//   - The ONLY path out of u_cmd_q is `seq_take` popping its head, so ops enter
//     u_inflight in arrival order, and it is strictly FIFO too.
//   - The ONLY completion path is `head_done_q` popping u_inflight's head. No
//     other signal retires an entry, there is no per-op-class path, and there
//     is no index or tag by which a consumer could name a different entry.
// Hence completions leave in arrival order for all warps jointly, and a
// fortiori per warp; and since one head can be popped once per cycle, at most
// one completion fires per cycle (spec §4.6.1's serialization rule).
//
// ---------------------------------------------------------------------
// INTERFACE LEGALITY (undefined behavior, deliberately unguarded — the same
// discipline, and for the same reason, as the fifo_ram / fifo_reg headers)
//
//   - `disp_valid_q` while `full_q` is ILLEGAL. There is no backpressure
//     output on the dispatch side because overflow is structurally impossible
//     upstream: the scheduler's tensor-FIFO occupancy gate (spec §4.3) counts
//     its own issued total against pushes_q and size_q and blocks issue
//     (WAIT_TENSOR_FIFO_FULL) before it could push past capacity. size_q counts
//     accepted-but-not-completed ops wherever they sit, so it is never below
//     u_cmd_q's own occupancy — a gate that respects it protects the arrival
//     queue as well.
//   - `seq_take` while `!seq_valid_q`, or while `inflight_full_q`, is ILLEGAL.
//   - `head_done_q` while `!head_valid_q` is ILLEGAL. The earliest an op can be
//     retired is the cycle it reaches the in-flight head: a TMEMZ accepted at
//     cycle A shows at the arrival head during A+1, is taken at A+1, and
//     reaches the in-flight head during A+2 — so `head_done_q` at A+2 is legal
//     and nothing legal is earlier. The tightest schedule the architecture
//     produces trails that bound by one cycle: the idle TMEMZ presents its
//     single TMEM write — and so retires — at A+3 (take at S = A+1, the write
//     presented at S+2 per tensor_drain.sv's header).
//
// ---------------------------------------------------------------------
// FREEZE. `stall` is the REGISTERED backward global writeback-stall freeze
// — the arbiter's registered stall, high on the frozen cycle itself
// (spec §4.7). Every register here is enabled by tick_en = !stall and both
// queues take the same wire, so a frozen cycle accepts nothing, takes nothing,
// retires nothing and fires no completion — it re-evaluates identically once
// the stall clears. The completion pulse is gated by the same tick_en
// (timing_discipline.md rows 16 and 22: no decrement fires on a frozen cycle);
// its source `head_done_q` HOLDS through a freeze, exactly as tensor_mem's
// write-present pulses do, so the pulse re-presents on the first unfrozen
// cycle and the scoreboard — frozen by the same wire — consumes it once.
//
// COMPLETION TIMING. Let C be the cycle the head op's final TMEM write is
// presented — by the uniform completion rule (§4.6.1), its completion cycle.
// `head_done_q` is asserted DURING C, and the decrement pulse is COMBINATIONAL
// off it, so `comp_valid` is presented during C as well. A Reg-disciplined
// scoreboard consuming it stages its decrement at C and reads the cleared
// counter from C+1 — cycle-identical to the timing model for every op class
// (timing_discipline.md row 22: the decrement is staged during the completion
// cycle and observed by the scheduler the next cycle), including the tightest
// case above, where C = accept+3.
// This is the sim's next_release_ / next_drain_ backward-wire shape: a
// transient asserted this cycle out of registered state, never a flop of its
// own.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_cmd_fe #(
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

    // The decrement pulse and the retiring op's identity, presented during the
    // completion cycle itself. The identity is the in-flight head's — the pop
    // is registered, so head_cmd_q holds the retiring op for the whole of that
    // cycle — and is qualified by comp_valid, which carries the freeze.
    assign comp_valid = retire_fire;
    assign comp_warp  = head_cmd_q.warp;
    assign comp_op    = head_cmd_q.op;

endmodule
