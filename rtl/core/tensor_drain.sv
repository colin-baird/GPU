// tensor_drain — the tensor orchestrator's drain tracker: the TMEM accumulate walk a TMMA's
// output rows land on, a move's overwrite write, the serialized completion every queued op
// retires through, and the three-ahead drain-read parity status the §4.3 TMEMRD gate reads.
//
// Spec: §4.6.1, §7.1, §4.3, §2.2, §4.7.
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp) —
//   compute_tmem_write()            -> the acc_* / ovw_* drives
//   accumulate_read_parity()        -> the lookahead walk
//   current_tmemrd_port_conflict()  -> drain_parity_valid_q / drain_parity_q, queried by
//                                      the scheduler at kTmemrdExecuteLookahead = 3
//   commit()'s completion pop       -> head_done_q
//
// Ports:
//   desc_*  REGISTERED forward from tensor_seq: one descriptor per started op, in start
//     order, at most one per cycle, on its descriptor cycle P; desc_done_q is a separate
//     wire, high on a move's chain point C and never for a TMMA. Every TMMA drain event is
//     a fixed offset from P; move events key on desc_done_q (design note, Schedule).
//   acc_*  REGISTERED forward to tensor_mem's accumulate port: row, half and last for the
//     beat tensor_array presents on the same cycle; a TMMA's row i at P + 3 + i + L.
//   ovw_*  to tensor_mem's overwrite port: desc_done_q wired through, so a move's write is
//     driven on C and presented at C + 1.
//   head_done_q  REGISTERED forward to tensor_cmd_fe: high on the cycle the retiring op's
//     final TMEM write is presented (§4.6.1); at most one per cycle, in arrival order.
//   drain_parity_*  REGISTERED forward to the scheduler's §4.3 gate: an accumulate read is
//     scheduled three cycles from now, with this row parity; clamp-blind.
//   stall  REGISTERED backward global writeback freeze (§4.7), high on the frozen cycle;
//     enables every register. Port drives hold, not gate, while frozen.
//
// Legality (undefined behaviour, unguarded, as in fifo_reg): the descriptor stream obeys
// tensor_seq's contract, and DESC_DEPTH covers the descriptors between publication and
// consumption (at most 4 at the shipped geometry).
//
// Invariants:
//   1. The sweep counts in 13 bits; a row past 0xFFF is presented as ROW_OOB so
//      tensor_mem's §7.1 clamp drops it, and never aliases a live row.
//   2. Each TMMA drives exactly DIM consecutive beats at consecutive rows; runs abut.
//   3. The parity status leads acc_valid_q by exactly three logical cycles and carries the
//      unfolded sweep parity.
//   4. Queue consumption points are in descriptor order and never coincide, so one FIFO
//      cursor serves TMMAs and moves.
//   5. A move bypasses the queue exactly when the queue is empty on its desc_done_q cycle.
//   6. A TMMA completion and a move completion never share a cycle.
//   7. The accumulate read lands on the array's exit cycle only while TENSOR_RD_LEAD == 3:
//      the port chain is three registers and LEAD_D does not track TENSOR_RD_LEAD.
//
// Design note: resources/rtl_units/tensor_drain.md
//
// Package references: rtl_coding_standard.md § Imports.
module tensor_drain #(
    // Tensor array dimension (§4.6.1 tensor_array_dim): the run length. The package's
    // latency constants derive from tensor_pkg::TENSOR_ARRAY_DIM, not from this parameter.
    parameter int unsigned DIM        = tensor_pkg::TENSOR_ARRAY_DIM,
    // Published-but-not-yet-consumed descriptor capacity; must be >= 4 (design note).
    parameter int unsigned DESC_DEPTH = 8
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // Descriptor stream in (REGISTERED forward from tensor_seq). desc_done_q is high on a
    // move's chain point C and never for a TMMA.
    input  logic                                       desc_valid_q,
    input  tensor_pkg::tensor_op_e                     desc_op_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          desc_row_q,
    input  logic                                       desc_hi_q,
    input  logic                                       desc_done_q,

    // Accumulate drive out (REGISTERED forward): absolute row, column half and end-of-tile
    // marker for the beat tensor_array presents to tensor_mem on the same cycle.
    output logic                                       acc_valid_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]          acc_row_q,
    output logic                                       acc_half_q,
    output logic                                       acc_last_q,

    // Overwrite drive out, on a move's chain point C. ovw_zero_q selects the payload the
    // cluster presents on tensor_mem's ovw_data_q: zeros for TMEMZ, or the scratchpad burst
    // return on the bus this cycle for TMEMLD.
    output logic                                       ovw_valid_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]          ovw_row_q,
    output logic                                       ovw_zero_q,

    // Completion out (REGISTERED forward to tensor_cmd_fe): high on the cycle the retiring
    // op's final TMEM write is presented (§4.6.1); at most one per cycle, in arrival order.
    output logic                                       head_done_q,

    // Drain-read parity status out (REGISTERED forward, §4.3 TMEMRD gate): an accumulate
    // read is scheduled three cycles from now, and its row parity. Clamp-blind.
    output logic                                       drain_parity_valid_q,
    output logic                                       drain_parity_q,

    // Global freeze (REGISTERED backward), high on the frozen cycle.
    input  logic                                       stall
);

    localparam int ROW_W     = tensor_pkg::TMEM_ROW_W;           // 12
    localparam int SWEEP_W   = ROW_W + 1;                        // 13: sweep reaches 0xFFF+DIM-1
    localparam int BEAT_W    = $clog2(DIM);
    localparam int ARRAY_LAT = tensor_pkg::TENSOR_ARRAY_LAT;     // L
    localparam int RMW       = tensor_pkg::TMEM_RMW_PIPE;        // R

    // Descriptor record {row, hi, is_zero}. The TMMA lead pipe arms the walk, so the op
    // class reduces to which payload a move wants on the overwrite port.
    localparam int DESC_W = ROW_W + 2;

    // Lead pipe depth: the walk is armed at P + L - 1, its lookahead beat 0 is at P + L, and
    // the three port registers put the accumulate read at P + 3 + L.
    localparam int LEAD_D = ARRAY_LAT - 1;
    // Completion arm depth: the last beat's write is presented R cycles after the beat, and
    // head_done_q is a register, so the arm leads it by one.
    localparam int DONE_D = RMW - 1;

    // Elaboration guard: invariant 4 needs L > TENSOR_RD_LEAD (design note); the lead pipe needs
    // LEAD_D >= 2.
    localparam int BAD_LAT = (ARRAY_LAT <= tensor_pkg::TENSOR_RD_LEAD || LEAD_D < 2) ? 1 : 0;
    generate
    if (BAD_LAT != 0) begin : g_lat_guard
        tensor_drain_needs_array_latency_above_read_out_lead u_static_assert ();
    end
    endgenerate

    // Sized constants go through an int localparam and a part-select, so no 32-bit
    // expression is silently truncated.
    localparam int BEAT_LAST_I = DIM - 1;

    localparam logic [BEAT_W-1:0]  BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]  BEAT_LAST = BEAT_LAST_I[BEAT_W-1:0];
    localparam logic [SWEEP_W-1:0] SWEEP_ONE = {{(SWEEP_W-1){1'b0}}, 1'b1};
    // The row a folded (>= 4096) sweep step is presented as: past TMEM_ROWS, so
    // tensor_mem's §7.1 clamp drops the write.
    localparam logic [ROW_W-1:0]   ROW_OOB   = {ROW_W{1'b1}};

    logic tick_en;
    assign tick_en = !stall;

    // ---- descriptor decode -------------------------------------------------
    logic desc_is_tmma;
    logic desc_is_zero;
    assign desc_is_tmma = desc_valid_q && (desc_op_q == tensor_pkg::TENSOR_OP_TMMA);
    assign desc_is_zero = (desc_op_q == tensor_pkg::TENSOR_OP_TMEMZ);

    // ---- descriptor queue --------------------------------------------------
    // Occupancy outputs unused: capacity is a producer-side legality contract (DESC_DEPTH),
    // bounded by the sequencer's ordering, not a runtime gate.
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

    // A move whose chain point falls on its own descriptor cycle (a TMEMZ with r = 0) is
    // served straight off the descriptor and never queued; an empty queue identifies it.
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
    // Reset-backed rather than a pipe_delay (which has no reset): this is control, and an X
    // here would arm a phantom walk (rtl/CLAUDE.md rule 5).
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
    // The walk, run three cycles ahead of the port drive: during cycle T these describe the
    // accumulate read of cycle T+3 (pre_row_q is the absolute 13-bit sweep row). A new run's
    // arm lands on the previous run's last beat at the DIM-cycle cadence, so the load has
    // priority over the advance and the runs abut.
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

    // The 12-bit port drive. Only the 13th bit folds; tensor_mem clamps rows 512..4095.
    logic [ROW_W-1:0] pre_row_fold;
    assign pre_row_fold = pre_row_q[SWEEP_W-1] ? ROW_OOB : pre_row_q[ROW_W-1:0];

    // The §4.3 status is the lookahead walk as-is: clamp-blind, true sweep parity.
    assign drain_parity_valid_q = pre_valid_q;
    assign drain_parity_q       = pre_row_q[0];

    // ---- accumulate port drive --------------------------------------------
    // Three registers from the lookahead walk to the port: the status leads the read by
    // construction. The count is the §4.3 consumer's: SELECT -> ACT -> operand collect ->
    // the ALU face cycle.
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
    // Driven on C; tensor_mem's depth-1 overwrite port presents the write at C + 1, the
    // §4.6.1 move schedule. desc_done_q is wired through, not re-registered, so the drive
    // lands on C; it is a tensor_seq flop output, so the port still sees registered data.
    assign ovw_valid_q = desc_done_q;
    assign ovw_row_q   = mov_bypass ? desc_row_q  : q_head_row;
    assign ovw_zero_q  = mov_bypass ? desc_is_zero : q_head_zero;

    // ---- completion --------------------------------------------------------
    // A TMMA retires when its last accumulate write is presented, R cycles after that beat,
    // clamped or not; a move retires when its overwrite write is presented.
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
