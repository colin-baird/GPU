// tensor_core_cluster — the tensor cluster: tensor_cmd_fe, tensor_stage, tensor_seq and
// tensor_drain wired to tensor_array and tensor_mem, with the SM-facing edges as its ports.
//
// Spec: §2.2.1, §4.3, §4.6.1, §4.7, §5.7, §6.6, §7.1.
// Sim: the whole of TensorUnit (sim/src/timing/tensor_unit.cpp) plus FunctionalTensorMemory's
// architectural state; the outer edges are exactly TensorUnit's boundary set.
// Ports:
//   disp_*            REGISTERED forward dispatch in (timing_discipline.md row 7); no
//                     backpressure, the §4.3 occupancy gate keeps it off a full queue.
//   full_q, size_q, pushes_q  REGISTERED forward to the §4.3 occupancy gate (row 21(b)).
//   smem_*            scratchpad read port and ownership handshake (row 21(a), §5.7).
//   comp_*            COMBINATIONAL backward completion to the scoreboard (row 22).
//   drain_parity_*    REGISTERED forward to the §4.3 TMEMRD row-parity issue gate.
//   rd_*              TMEMRD port (§7.1); rd_stall is COMBINATIONAL backward.
//   zero_start, zero_busy_q  TMEM zero sweep (§6.6), carried through to tensor_mem.
//   stall             REGISTERED backward freeze (§4.7, row 16), one replica per consumer.
// The internal edges are the sub-units' own port contracts; the node adds logic only in the
// overwrite payload mux.
// Invariants:
//   1. Every TMMA row's acc_data_q lands on the cycle tensor_drain drives its row/half/last.
//   2. A TMEMLD's ovw_valid_q coincides with burst_data_valid_q; a TMEMZ's never does.
//   3. Both alignments hold through a freeze; each pair is accepted exactly once.
//   4. Every stall replica carries the same bit; TC_STALL_REPL is fixed by the map.
//   5. INFLIGHT_DEPTH never limits tensor_stage's admission.
// Design note: resources/rtl_units/tensor_core_cluster.md
module tensor_core_cluster #(
    // Command-queue capacity: spec §4.6.1's tensor_fifo_depth.
    parameter int unsigned CMD_DEPTH   = tensor_pkg::TENSOR_FIFO_DEPTH,
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Admitted-but-not-started capacity (tensor_stage's sizing note).
    parameter int unsigned ADMIT_DEPTH = 12,
    // Freeze replicas on `stall` (§4.7). Not a knob: the guard below pins it to the replica
    // map; it is a parameter so the composition can name the same width.
    parameter int unsigned TC_STALL_REPL =
        tensor_pkg::TENSOR_ARRAY_DIM + 5 + (2 * SLOTS + 1)
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Dispatch in. Illegal while full_q.
    input  logic                                    disp_valid_q,
    input  tensor_pkg::tensor_cmd_t                 disp_cmd_q,

    // TMEMRD request in (REGISTERED forward; denied by rd_stall, which the §4.3 parity gate
    // keeps gate-obeying traffic off).
    input  logic                                    rd_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]       rd_row_q,

    // TMEM zero sweep start (REGISTERED forward pulse: §6.6 CTRL.RESET / kernel launch).
    input  logic                                    zero_start,

    // Scratchpad read data in (REGISTERED: the bank row one cycle after its address) and the
    // committed read-port-busy status checked before acquiring.
    input  logic [tensor_pkg::SMEM_BANKS*32-1:0]    smem_rd_data_q,
    input  logic                                    smem_port_busy_q,

    // Command-queue occupancy out: size_q counts accepted, not-yet-completed ops; pushes_q
    // counts accepted dispatches and wraps.
    output logic                                    full_q,
    output logic [$clog2(CMD_DEPTH+1)-1:0]          size_q,
    output logic [$clog2(CMD_DEPTH+1):0]            pushes_q,

    // Drain-read parity status out: valid says an accumulate read is scheduled three cycles
    // ahead (TensorUnit::current_tmemrd_port_conflict(p, 3)); parity is its row parity.
    output logic                                    drain_parity_valid_q,
    output logic                                    drain_parity_q,

    // TMEMRD data out (REGISTERED forward, 2 accepted cycles after the grant).
    output logic                                    rd_data_valid_q,
    output logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0] rd_data_q,

    // Zero sweep status out (REGISTERED forward).
    output logic                                    zero_busy_q,

    // Scratchpad read port out (combinational from registered fill state; the banks register
    // it) and the REGISTERED ownership grant.
    output logic                                    smem_rd_en,
    output logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,
    output logic                                    smem_req,
    output logic                                    smem_owned_q,

    // Completion out: at most one per cycle, staged by the scoreboard the same cycle.
    output logic                                    comp_valid,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    comp_warp,
    output tensor_pkg::tensor_op_e                  comp_op,

    // Acquire wire (COMBINATIONAL backward, row 21(a)): wins a same-cycle acquisition tie
    // against the scratchpad's load pop.
    output logic                                    smem_acquire,

    // TMEMRD denial from tensor_mem's port arbiter; the requester holds and retries.
    output logic                                    rd_stall,

    // wb_arbiter's registered stall, high on a frozen cycle; one replica per consumer.
    input  logic [TC_STALL_REPL-1:0]                stall
);

    // DIM and BANKS come from tensor_pkg because tensor_array and tensor_mem read them there
    // and have no parameter of their own.
    localparam int DIM     = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int BANKS   = tensor_pkg::SMEM_BANKS;
    localparam int ACC_W   = tensor_pkg::TENSOR_ACC_W;
    localparam int PSUM_W  = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int ROW_W   = $clog2(DIM);
    localparam int CHUNK_W = DIM * tensor_pkg::TENSOR_ACT_W;

    // ---- §4.7 freeze replica map (absolute in `stall`) ----------------------
    // The array takes the low DIM bits, one per PE row; tensor_stage a TS_STALL_REPL slice (one
    // per tile store plus control); then cmd_fe, seq, drain, and two for tensor_mem.
    localparam int unsigned TS_STALL_REPL   = 2 * SLOTS + 1;
    localparam int unsigned TC_STALL_CMD_FE = DIM + 0;
    localparam int unsigned TC_STALL_STAGE  = DIM + 1;  // .. + TS_STALL_REPL-1
    localparam int unsigned TC_STALL_SEQ    = DIM + 1 + TS_STALL_REPL;
    localparam int unsigned TC_STALL_DRAIN  = DIM + 2 + TS_STALL_REPL;
    localparam int unsigned TC_STALL_TMEM   = DIM + 3 + TS_STALL_REPL;  // and +1

    // Elaboration guard: the map fixes the width.
    localparam int BAD_TC_STALL_REPL =
        (TC_STALL_REPL != DIM + 5 + TS_STALL_REPL) ? 1 : 0;
    generate
    if (BAD_TC_STALL_REPL != 0) begin : g_tc_stall_repl_guard
        tensor_core_cluster_stall_replica_count_is_fixed_by_the_map u_static_assert ();
    end
    endgenerate

    // TMEMLD burst geometry (spec §2.2.1): one TMEM row is BURST_BEATS bank rows, all but the
    // last held in tensor_stage. HOLD_W matches tensor_stage's port: one bank row when
    // BURST_BEATS == 1, where nothing is held but a zero-width signal is not expressible.
    localparam int FILL_W      = BANKS * 32;
    localparam int FULL_W      = tensor_pkg::TMEM_FULL_ROW_BITS;
    localparam int BURST_BEATS = FULL_W / FILL_W;
    localparam int HOLD_W      = (BURST_BEATS > 1) ? (FULL_W - FILL_W)
                                                   : FILL_W;

    // ---- taken-but-not-completed sizing (invariant 5) ----------------------
    // tensor_cmd_fe's in-flight population is at most ADMIT_DEPTH admit-queue ops, the TMMA
    // starts a [S, S + TENSOR_TMMA_LAT) window holds at one per DIM cycles, and the TMEMZs taken
    // in their commit lead (at most TENSOR_RD_LEAD, inside the margin of 4). inflight_full_q
    // gates admission, so a binding depth would silently shift cycle counts from the sim's.
    localparam int unsigned INFLIGHT_STARTED =
        tensor_pkg::TENSOR_TMMA_LAT / DIM + 1;
    localparam int unsigned INFLIGHT_DEPTH = ADMIT_DEPTH + INFLIGHT_STARTED + 4;

    // ---- command front-end -------------------------------------------------
    logic                    seq_valid_q;
    tensor_pkg::tensor_cmd_t seq_cmd_q;
    logic                    inflight_full_q;
    logic                    seq_take;
    logic                    head_done_q;

    tensor_cmd_fe #(
        .DEPTH         (CMD_DEPTH),
        .INFLIGHT_DEPTH(INFLIGHT_DEPTH)
    ) u_cmd_fe (
        .clk            (clk),
        .rst_n          (rst_n),
        .disp_valid_q   (disp_valid_q),
        .disp_cmd_q     (disp_cmd_q),
        .head_done_q    (head_done_q),
        .seq_valid_q    (seq_valid_q),
        .seq_cmd_q      (seq_cmd_q),
        .inflight_full_q(inflight_full_q),
        // PINCONNECTEMPTY waiver: the retire view forms comp_* inside tensor_cmd_fe; the drain
        // side takes its descriptor from tensor_seq.
        /* verilator lint_off PINCONNECTEMPTY */
        .head_valid_q   (),
        .head_cmd_q     (),
        /* verilator lint_on PINCONNECTEMPTY */
        .full_q         (full_q),
        .size_q         (size_q),
        .pushes_q       (pushes_q),
        .comp_valid     (comp_valid),
        .comp_warp      (comp_warp),
        .comp_op        (comp_op),
        .seq_take       (seq_take),
        .stall          (stall[TC_STALL_CMD_FE])
    );

    // ---- operand staging buffer + SMEM streamer ----------------------------
    logic                    str_valid;
    logic                    str_queued;
    tensor_pkg::tensor_cmd_t str_cmd;
    logic [SLOT_W-1:0]       str_w_slot;
    logic [SLOT_W-1:0]       str_a_slot;
    logic                    str_ready_next3;
    logic                    str_take;
    logic                    start_gap;
    logic                    w_rd_en;
    logic [SLOT_W-1:0]       w_rd_slot;
    logic [ROW_W-1:0]        w_rd_row;
    logic                    a_rd_en;
    logic [SLOT_W-1:0]       a_rd_slot;
    logic [ROW_W-1:0]        a_rd_row;
    logic                    w_rd_valid_q;
    logic [CHUNK_W-1:0]      w_rd_data_q;
    logic                    a_rd_valid_q;
    logic [CHUNK_W-1:0]      a_rd_data_q;
    logic                    burst_data_valid_q;
    logic [HOLD_W-1:0]       burst_hold_q;

    tensor_stage #(
        .SLOTS        (SLOTS),
        .DIM          (DIM),
        .BANKS        (BANKS),
        .ADMIT_DEPTH  (ADMIT_DEPTH),
        .TS_STALL_REPL(TS_STALL_REPL)
    ) u_stage (
        .clk               (clk),
        .rst_n             (rst_n),
        .seq_valid_q       (seq_valid_q),
        .seq_cmd_q         (seq_cmd_q),
        .inflight_full_q   (inflight_full_q),
        .str_valid         (str_valid),
        .str_queued        (str_queued),
        .str_cmd           (str_cmd),
        .str_w_slot        (str_w_slot),
        .str_a_slot        (str_a_slot),
        // PINCONNECTEMPTY waiver: the sequencer schedules on str_ready_next3 (residency
        // TENSOR_RD_LEAD cycles early) and reads the op class off str_cmd.
        /* verilator lint_off PINCONNECTEMPTY */
        .str_uses_slot     (),
        .str_ready         (),
        /* verilator lint_on PINCONNECTEMPTY */
        .str_ready_next3   (str_ready_next3),
        .w_rd_en           (w_rd_en),
        .w_rd_slot         (w_rd_slot),
        .w_rd_row          (w_rd_row),
        .a_rd_en           (a_rd_en),
        .a_rd_slot         (a_rd_slot),
        .a_rd_row          (a_rd_row),
        .w_rd_valid_q      (w_rd_valid_q),
        .w_rd_data_q       (w_rd_data_q),
        .a_rd_valid_q      (a_rd_valid_q),
        .a_rd_data_q       (a_rd_data_q),
        .smem_rd_en        (smem_rd_en),
        .smem_rd_addr      (smem_rd_addr),
        .smem_rd_data_q    (smem_rd_data_q),
        .burst_data_valid_q(burst_data_valid_q),
        .burst_hold_q      (burst_hold_q),
        .smem_req          (smem_req),
        .smem_owned_q      (smem_owned_q),
        .smem_port_busy_q  (smem_port_busy_q),
        .seq_take          (seq_take),
        .smem_acquire      (smem_acquire),
        .str_take          (str_take),
        .start_gap         (start_gap),
        .stall             (stall[TC_STALL_STAGE +: TS_STALL_REPL])
    );

    // ---- stream sequencer --------------------------------------------------
    logic                   w_row_valid_q;
    logic [CHUNK_W-1:0]     w_row_data_q;
    logic                   a_row_valid_q;
    logic [CHUNK_W-1:0]     a_row_data_q;
    logic                   desc_valid_q;
    tensor_pkg::tensor_op_e desc_op_q;
    logic [tensor_pkg::TMEM_ROW_W-1:0] desc_row_q;
    logic                   desc_hi_q;
    logic                   desc_done_q;

    tensor_seq #(
        .SLOTS(SLOTS),
        .DIM  (DIM)
    ) u_seq (
        .clk            (clk),
        .rst_n          (rst_n),
        .str_valid      (str_valid),
        .str_queued     (str_queued),
        .str_cmd        (str_cmd),
        .str_w_slot     (str_w_slot),
        .str_a_slot     (str_a_slot),
        .str_ready_next3(str_ready_next3),
        .smem_owned_q   (smem_owned_q),
        .w_rd_valid_q   (w_rd_valid_q),
        .w_rd_data_q    (w_rd_data_q),
        .a_rd_valid_q   (a_rd_valid_q),
        .a_rd_data_q    (a_rd_data_q),
        .w_rd_en        (w_rd_en),
        .w_rd_slot      (w_rd_slot),
        .w_rd_row       (w_rd_row),
        .a_rd_en        (a_rd_en),
        .a_rd_slot      (a_rd_slot),
        .a_rd_row       (a_rd_row),
        .w_row_valid_q  (w_row_valid_q),
        .w_row_data_q   (w_row_data_q),
        .a_row_valid_q  (a_row_valid_q),
        .a_row_data_q   (a_row_data_q),
        .desc_valid_q   (desc_valid_q),
        .desc_op_q      (desc_op_q),
        // PINCONNECTEMPTY waiver: the retiring op's warp is read off tensor_cmd_fe's in-flight
        // head.
        /* verilator lint_off PINCONNECTEMPTY */
        .desc_warp_q    (),
        /* verilator lint_on PINCONNECTEMPTY */
        .desc_row_q     (desc_row_q),
        .desc_hi_q      (desc_hi_q),
        .desc_done_q    (desc_done_q),
        .str_take       (str_take),
        .start_gap      (start_gap),
        .stall          (stall[TC_STALL_SEQ])
    );

    // ---- drain tracker -----------------------------------------------------
    logic                              acc_valid_q;
    logic [tensor_pkg::TMEM_ROW_W-1:0] acc_row_q;
    logic                              acc_half_q;
    logic                              acc_last_q;
    logic                              ovw_valid_q;
    logic [tensor_pkg::TMEM_ROW_W-1:0] ovw_row_q;
    logic                              ovw_zero_q;

    tensor_drain #(
        .DIM(DIM)
    ) u_drain (
        .clk                 (clk),
        .rst_n               (rst_n),
        .desc_valid_q        (desc_valid_q),
        .desc_op_q           (desc_op_q),
        .desc_row_q          (desc_row_q),
        .desc_hi_q           (desc_hi_q),
        .desc_done_q         (desc_done_q),
        .acc_valid_q         (acc_valid_q),
        .acc_row_q           (acc_row_q),
        .acc_half_q          (acc_half_q),
        .acc_last_q          (acc_last_q),
        .ovw_valid_q         (ovw_valid_q),
        .ovw_row_q           (ovw_row_q),
        .ovw_zero_q          (ovw_zero_q),
        .head_done_q         (head_done_q),
        .drain_parity_valid_q(drain_parity_valid_q),
        .drain_parity_q      (drain_parity_q),
        .stall               (stall[TC_STALL_DRAIN])
    );

    // ---- systolic array ----------------------------------------------------
    logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q;

    tensor_array u_array (
        .clk            (clk),
        .rst_n          (rst_n),
        .w_row_valid_q  (w_row_valid_q),
        .w_row_data_q   (w_row_data_q),
        .a_row_valid_q  (a_row_valid_q),
        .a_row_data_q   (a_row_data_q),
        // PINCONNECTEMPTY waiver: tensor_drain's walk addresses TMEM instead (invariant 1;
        // design note, "The drain, not the array, addresses TMEM").
        /* verilator lint_off PINCONNECTEMPTY */
        .out_row_valid_q(),
        .out_row_idx_q  (),
        .out_row_last_q (),
        /* verilator lint_on PINCONNECTEMPTY */
        .out_row_data_q (out_row_data_q),
        .stall          (stall[DIM-1:0])
    );

    // ---- array exit: PSUM_W lanes -> INT32 ---------------------------------
    // Per-lane sign-extension, wiring only; lossless because every tile value fits PSUM_W
    // (tensor_pkg::TENSOR_ARRAY_PSUM_W).
    logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] acc_data;
    always_comb begin
        acc_data = '0;
        for (int j = 0; j < DIM; j++) begin
            acc_data[j*ACC_W +: ACC_W] =
                {{(ACC_W - PSUM_W){out_row_data_q[j*PSUM_W + PSUM_W - 1]}},
                 out_row_data_q[j*PSUM_W +: PSUM_W]};
        end
    end

    // ---- overwrite payload mux (the node's only logic) ---------------------
    // TMEMZ presents the all-zero row; TMEMLD its burst (invariant 2). Beat k, read at ascending
    // addresses, carries TMEM columns k*BANKS .. k*BANKS+BANKS-1, so the row is the held beats
    // in order with the live beat on top, already in TMEM column order.
    logic [FULL_W-1:0] burst_row;
    always_comb begin
        burst_row = '0;
        for (int unsigned b = 0; b + 1 < BURST_BEATS; b++) begin
            burst_row[b*FILL_W +: FILL_W] = burst_hold_q[b*FILL_W +: FILL_W];
        end
        burst_row[(BURST_BEATS-1)*FILL_W +: FILL_W] = smem_rd_data_q;
    end

    logic [FULL_W-1:0] ovw_data;
    assign ovw_data = (!ovw_zero_q && burst_data_valid_q) ? burst_row : '0;

    // ---- tensor memory -----------------------------------------------------
    tensor_mem u_tmem (
        .clk               (clk),
        .rst_n             (rst_n),
        .acc_valid_q       (acc_valid_q),
        .acc_row_q         (acc_row_q),
        .acc_half_q        (acc_half_q),
        .acc_last_q        (acc_last_q),
        .acc_data_q        (acc_data),
        .ovw_valid_q       (ovw_valid_q),
        .ovw_row_q         (ovw_row_q),
        .ovw_data_q        (ovw_data),
        .rd_valid_q        (rd_valid_q),
        .rd_row_q          (rd_row_q),
        .zero_start        (zero_start),
        .rd_data_valid_q   (rd_data_valid_q),
        .rd_data_q         (rd_data_q),
        // PINCONNECTEMPTY waiver: tensor_mem's write-present pulses are observability; the
        // completion event is tensor_drain's head_done_q, which carries op order (§4.6.1).
        /* verilator lint_off PINCONNECTEMPTY */
        .acc_commit_valid_q(),
        .acc_commit_last_q (),
        .ovw_commit_valid_q(),
        /* verilator lint_on PINCONNECTEMPTY */
        .zero_busy_q       (zero_busy_q),
        .rd_stall          (rd_stall),
        .stall             (stall[TC_STALL_TMEM +: 2])
    );

endmodule
