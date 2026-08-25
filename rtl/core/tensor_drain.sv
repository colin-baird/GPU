// tensor_drain — the tensor orchestrator's drain tracker (spec §4.6.1, §7.1,
// §4.3). It owns everything downstream of a start: the TMEM accumulate walk a
// TMMA's output rows land on, the TMEM overwrite write a move makes, the
// serialized completion event every queued op retires through, and the
// three-cycles-ahead drain-read parity status the §4.3 TMEMRD issue gate
// reads.
//
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp) —
//   compute_tmem_write()          -> the acc_* / ovw_* drives
//   accumulate_read_parity()      -> the lookahead walk below
//   current_tmemrd_port_conflict(p, 2)
//                                 -> drain_parity_valid_q / drain_parity_q,
//                                    at the lookahead each consumer's own
//                                    gate rank needs (see the parity section)
//   commit()'s completion pop     -> head_done_q
//
// It holds one small in-order descriptor queue and a handful of counters; the
// operand data never passes through it. tensor_array drives tensor_mem's
// acc_data_q directly and the scratchpad drives its ovw_data_q — this unit
// supplies the ADDRESSING and the VALIDS that qualify them, which is why its
// area is flops and muxes and it carries no fit probe of its own (the
// cluster fit covers it).
//
// ---------------------------------------------------------------------
// THE DRAIN SCHEDULE
//
// tensor_seq publishes one REGISTERED descriptor per started op, in start
// order, at most one per cycle, during its DESCRIPTOR CYCLE P. Everything
// below hangs off P and package constants; no numeric timing field crosses
// the boundary. Writing S for the op's start cycle, L = TENSOR_ARRAY_LAT,
// R = TMEM_RMW_PIPE, and r for a TMEMZ's residual commit lead:
//
//   op      P            accumulate READ cycle       write PRESENTED   done
//   ------  -----------  --------------------------  ----------------  ------
//   TMMA    S - 2        row i at P + 3 + i + L      read + R          last
//                        (i = 0..DIM-1, row =                          write
//                         effective_row + i)                           + 0
//   TMEMZ   S - r + 1    none (overwrite, no RMW)    C + 1 = S + 2     = the
//   TMEMLD  S + 1        none                        C + 1 = S + B + 1  write
//
// where B is the TMEMLD's burst length (spec §2.2.1, 2 at the default
// geometry): its chain point C = S + B is the cycle the streamer has the whole
// row — its assembly register plus the beat live on the return bus — and
// desc_done_q rides that cycle for both move classes.
//
// The TMMA line is the array's own exit schedule: activation row i enters at
// S+1+i and leaves L cycles later, and its old value's read address is
// presented on that exit cycle — which is exactly the cycle tensor_mem's
// accumulate port must be driven, since that port's c0 IS the read. The last
// row's write therefore presents at (S + DIM) + L + R = S + TENSOR_TMMA_LAT,
// the uniform completion rule's cycle, and the acc drive run
// [P+3+L, P+3+DIM-1+L] is bit-for-bit the sim's accumulate window
// [C - (R + DIM - 1), C - R].
//
// P AND THE TMMA OFFSET MOVE TOGETHER. A TMMA's P is its commit + 1 and its
// commit leads S by TENSOR_RD_LEAD, so P = S - (TENSOR_RD_LEAD - 1): a deeper
// staging read-out publishes the descriptor earlier relative to S, and the
// TMMA offset here (TENSOR_RD_LEAD, expressed as the LEAD_D lead-pipe depth
// plus the three lookahead registers) grows by the same amount. That is what
// keeps every TMEM-facing event on the absolute cycle the array puts its data
// there — the read-out depth is invisible downstream of this table. The move
// rows key on desc_done_q, which rides C directly, so they do not move at all.
//
// Runs never overlap and never gap: back-to-back TMMAs commit DIM apart, so
// their descriptors are DIM apart and so are their runs, abutting exactly the
// way the array's output rows do.
//
// ---------------------------------------------------------------------
// THE ROW SWEEP IS 13 BITS, AND WHY THE 13th BIT CANNOT BE DROPPED
//
// effective_row is the issue-resolved (tmem_base + imm12) & 0xFFF (spec §2.2),
// so it is <= 0xFFF and 12 bits is exact for it. The TMMA sweep is a different
// quantity: spec §2.2's wrap-once-then-clamp rule says effective_row + i is
// NOT re-wrapped, so the walk reaches 0xFFF + DIM - 1 = 4110 and needs 13. A
// 12-bit counter would wrap 4096..4110 onto rows 0..14 — LIVE rows, silently
// corrupted by a write the spec says to DROP.
//
// The walk therefore counts in 13 bits, and the 12-bit port drive FOLDS an
// out-of-range sweep onto ROW_OOB, a row the §7.1 clamp already covers:
// tensor_mem drops any write with row >= TMEM_ROWS, so the beat is still
// PRESENTED (its valid, its `last`, its completion pulse all fire on schedule)
// and only the write disappears. That is the shape tensor_mem's port contract
// asks for — "completion pulses fire for a row-clamped op too" — and it keeps
// ALL out-of-range handling in one place instead of splitting it across the
// two units. Rows 512..4095 need no folding at all; they are representable and
// tensor_mem clamps them itself. A fully clamped tile still completes on its
// scheduled cycle: completion here is a CYCLE, never a count of writes.
//
// ---------------------------------------------------------------------
// THE §4.3 PARITY STATUS, AND ITS THREE-CYCLE ALIGNMENT
//
// TMEM is banked into two row-parity slices and a TMMA's accumulate RMW owns
// one parity's read port every drain cycle, so a TMEMRD of the same parity
// would lose the arbitration (§7.1). The collision is resolved at ISSUE
// instead, and the lookahead the status must carry is set by the CONSUMER'S
// GATE RANK — the distance from the cycle the gate is evaluated to the cycle
// the admitted TMEMRD presents its row query. Spec §4.3 assigns publishing the
// status to the orchestrator, because tensor_mem sees rows only as they arrive
// and cannot honestly look ahead — this unit can, tens of cycles ahead,
// because the walk is a pure function of P.
//
// THREE is that distance for the scheduler this unit feeds: it evaluates the
// gate LIVE in its SELECT rank, and a TMEMRD selected there reaches the ALU's
// face cycle — where tm_req stands — three registered edges later (SELECT ->
// ACT -> operand collect -> the dispatch face). The timing model's issue stage
// has no SELECT rank of its own, so its own check reads two ahead of its own
// execute; the two are the same predicate evaluated at each machine's own gate
// rank, and both admit and refuse exactly the same TMEMRDs.
//
// The lookahead is not a predictor: it is the SAME walk, run three cycles
// early, with the acc port drive taken off it through three registers. So
// during cycle T, pre_valid_q / pre_row_q[0] describe precisely the beat
// acc_valid_q / acc_row_q will carry during T+3, and publishing them IS the
// status. The value is honest from a run's FIRST beat — it is the walk itself,
// not an extrapolation off a running index — which is what an inverted index
// or a combinational one-step projection could not be at a run boundary.
//
// The status is CLAMP-BLIND, exactly as accumulate_read_parity() is: a
// clamp-dropped row still occupies its read slot in the map, so the parity it
// would have read still blocks. That is conservative in the only direction
// that matters — tensor_mem's own arbiter is strictly more permissive (a
// clamped beat fires no read and blocks nothing), so gate-obeying TMEMRD
// traffic never sees rd_stall either way, and the gate stays the simple
// clamp-blind predicate both the spec and the sim reason about.
//
// ---------------------------------------------------------------------
// THE MOVE WRITE PATH
//
// tensor_mem's overwrite port is depth 1 — a row driven at X is PRESENTED at
// X+1 — and the drive lands on the sequencer's CHAIN POINT C, so a move's row
// write, and the completion pulse with it, is presented at C+1. That is the
// schedule spec §4.6.1 states and the timing model computes, for both move
// classes:
//
//   TMEMZ   C = S + 1,     write presented at S + 2
//   TMEMLD  C = S + B,     write presented at S + B + 1
//
// The chain point is where the DATA EXISTS, which is what makes C the earliest
// cycle the port can be driven. A TMEMZ carries no data at all, but its
// descriptor cycle is P = S - r + 1 and the residual lead r is 0 whenever the
// op only just became the sequencer's admitted head — the tightest schedule the
// architecture produces, and the ordinary case for a move issued into an idle
// orchestrator — so at r = 0 the drain side first hears of the op at P = C, the
// very cycle it drives. A TMEMLD's first burst address is presented at S and
// the scratchpad's registered return of the LAST beat lands at S + B
// (tensor_stage's burst_data_valid_q), which is its C.
//
// THE RULE IS UNIFORM across both classes and every residual lead: drive on C,
// present at C+1, fire head_done_q with the write. Uniformity is what keeps the
// separation argument airtight — every move's write sits the same distance from
// its own chain point, so their presentations stay as separated as the
// sequencer made them, no move write can land on a neighbour's cycle, and no
// move write can collide with an accumulate write (a TMMA behind a move
// presents its first accumulate write S+40 later; a TMMA ahead of one presented
// its last at C-1). Nothing here re-orders and nothing overlaps.
//
// ---------------------------------------------------------------------
// ONE QUEUE, ONE CURSOR
//
// Descriptors enter a single in-order queue and leave it at their consumption
// point — a TMMA's when its walk starts, a move's when its write is driven.
// One cursor serves both because those points are already in descriptor order
// and never coincide: a move ahead of a TMMA is consumed by P_tmma + 2 at the
// latest, and one behind it no earlier than P_tmma + TENSOR_TMMA_LAT, while
// the TMMA's own walk starts at P_tmma + L - 1 (the lookahead runs three
// cycles ahead of the port, so the arm is one cycle earlier than the beat it
// describes is read). The queue is therefore an ordinary FIFO with no tags and
// no second read port.
//
// The one exception is the r = 0 move above, which completes on its own
// descriptor cycle — before a registered FIFO head could present it. It is
// bypassed straight off the descriptor and never enters the queue at all, and
// "the queue is empty" identifies that case exactly: a move with r >= 1 was
// pushed at P <= C-1 and so is visible at C, everything older has been
// consumed, and nothing newer can be in front of it because descriptors are
// strictly increasing in P.
//
// INTERFACE LEGALITY (undefined behavior, deliberately unguarded — the same
// discipline as the fifo_reg / tensor_cmd_fe headers):
//   - The descriptor stream must obey tensor_seq's contract: at most one
//     descriptor per cycle, in start order, with desc_done_q pulsing during a
//     move's completion cycle and never for a TMMA.
//   - DESC_DEPTH must cover the descriptors between publication and
//     consumption. A TMMA occupies an entry for TENSOR_ARRAY_LAT - 1 cycles
//     (popped at its pre_start) and TMMAs are at least DIM apart, so at most ceil(L/DIM) = 3 of them
//     coexist; a move occupies its entry for at most the residual lead, and
//     only ever alongside the TMMA immediately behind it. Four is the bound at
//     the shipped geometry and the default 8 is doubled margin.
//
// ---------------------------------------------------------------------
// FREEZE. `stall` is the REGISTERED backward global writeback-stall freeze
// — the arbiter's registered stall, high on the frozen cycle itself
// (spec §4.7). Every register is enabled by tick_en = !stall, so the walk, the
// lookahead and the queue all hold together and a frozen cycle re-evaluates
// identically — the lookahead leads by three LOGICAL cycles, which is the only
// kind of cycle the scheduler it serves counts either.
//
// The port drives are HELD, not gated, through a freeze: acc_valid_q,
// ovw_valid_q and head_done_q stay asserted while frozen and their consumers —
// tensor_mem and tensor_cmd_fe, frozen by the same wire — accept each exactly
// once. That is tensor_mem's stated expectation and it matches tensor_array,
// which likewise holds out_row_valid_q high across a stall, so the beat and
// the metadata qualifying it freeze as one.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_drain #(
    // Systolic array dimension: spec §4.6.1's tensor_array_dim. Sets the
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
    localparam int SWEEP_W   = ROW_W + 1;                        // 13, see header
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
    localparam int LEAD_D = ARRAY_LAT - 1;
    // Completion arm depth: the last beat's write is presented R cycles after
    // the beat, and head_done_q is a register, so the arm leads it by one.
    localparam int DONE_D = RMW - 1;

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
    assign mov_bypass = desc_done_q && !q_head_valid_q;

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
        end else if (tick_en) begin
            if (pre_start) begin
                pre_valid_q <= 1'b1;
                pre_beat_q  <= '0;
                pre_row_q   <= {1'b0, q_head_row};
                pre_half_q  <= q_head_hi;
            end else if (pre_valid_q) begin
                pre_beat_q <= pre_beat_q + BEAT_ONE;
                pre_row_q  <= pre_row_q + SWEEP_ONE;
                if (pre_beat_q == BEAT_LAST) begin
                    pre_valid_q <= 1'b0;
                end
            end
        end
    end

    logic pre_last;
    assign pre_last = (pre_beat_q == BEAT_LAST);

    // The 12-bit port drive. Only the 13th bit needs folding: rows 512..4095
    // are representable and tensor_mem clamps them itself.
    logic [ROW_W-1:0] pre_row_fold;
    assign pre_row_fold = pre_row_q[SWEEP_W-1] ? ROW_OOB : pre_row_q[ROW_W-1:0];

    // The §4.3 status is the lookahead walk published as-is — clamp-blind,
    // and the true sweep parity rather than the folded drive's.
    assign drain_parity_valid_q = pre_valid_q;
    assign drain_parity_q       = pre_row_q[0];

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

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_done_q <= 1'b0;
        end else if (tick_en) begin
            head_done_q <= done_sr_q[DONE_D-1] || desc_done_q;
        end
    end

endmodule
