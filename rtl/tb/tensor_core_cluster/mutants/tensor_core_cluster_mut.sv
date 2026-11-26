// tensor_core_cluster_mut — the cluster's mutation-gate copy: rtl/core/tensor_core_cluster.sv
// with defects that only the COMPOSITION can expose, each behind an `ifdef MUT_<NAME> point.
// Outside those points the copy is the unit, which rtl/tb/mutant_drift_guard.py checks
// (ctest rtl_mutant_drift_tensor_core_cluster). The sub-units are the real ones: every arm
// here is a wiring defect between correct units, which no unit suite can see.
//
// Arms (each a plausible bug, each killed by the scenario its ctest names in
// rtl/cmake/tensor_smem.cmake):
//   SLOT_FROM_HEAD      the array's slot comes from tensor_stage's admitted head (str_slot),
//                       which names the NEXT op once the current one is taken.
//   SLOT_FROM_INDEX     the array's slot comes from tensor_seq's index-side slot (a_rd_slot),
//                       which runs TENSOR_RD_LEAD cycles ahead of the beats.
//   PLANES_SWAPPED      the array sees each slot's plane under the other slot's index.
//   PLANE_LATE          the plane reaches the array through six registers, past the margin
//                       between a fill's last weight write and the tightest commit.
//   ARRAY_UNFROZEN      the array's replicas are tied low: it advances through frozen cycles.
//   ARRAY_FREEZE_LATE   the array's replicas pass through one register: it freezes a cycle
//                       after everyone else.
//   ARRAY_COUNTS_BURST  the array's beat valid also carries a TMEMLD's burst-data valid, so
//                       a move shifts its row counter.
//   DRAIN_UNFROZEN      tensor_drain's replica is tied low: the accumulate walk runs ahead of
//                       the array's held output row.
//   EXT_ZERO            the array exit zero-extends each lane instead of sign-extending it.
//   OVW_BEATS_SWAPPED   the overwrite mux composes a TMEMLD row with its beats reversed.

module tensor_core_cluster_mut #(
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

    // ---- §4.7 freeze replica map (`stall`; MSB first, `dpus` at bit 0) -----
    // The array takes the low DIM bits, one per DPU; tensor_stage a TS_STALL_REPL slice (one
    // per tile store plus control); then cmd_fe, seq, drain, and two for tensor_mem.
    localparam int unsigned TS_STALL_REPL = 2 * SLOTS + 1;
    typedef struct packed {
        logic [1:0]               tmem;
        logic                     drain;
        logic                     seq;
        logic [TS_STALL_REPL-1:0] stage;
        logic                     cmd_fe;
        logic [DIM-1:0]           dpus;
    } tc_stall_t;
    tc_stall_t stall_map;
    assign stall_map = stall;

    // Elaboration guard: the map fixes the width.
    localparam int BAD_TC_STALL_REPL =
        (TC_STALL_REPL != $bits(stall_map)) ? 1 : 0;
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
        .stall          (stall_map.cmd_fe)
    );

    // ---- operand staging buffer + SMEM streamer ----------------------------
    logic                    str_valid;
    logic                    str_queued;
    tensor_pkg::tensor_cmd_t str_cmd;
    logic [SLOT_W-1:0]       str_slot;
    logic                    str_ready_next3;
    logic                    str_take;
    logic                    start_gap;
    logic                    a_rd_en;
    logic [SLOT_W-1:0]       a_rd_slot;
    logic [ROW_W-1:0]        a_rd_row;
    logic                    a_rd_valid_q;
    logic [CHUNK_W-1:0]      a_rd_data_q;
    logic [SLOTS*DIM*CHUNK_W-1:0] w_plane_q;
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
        .str_slot          (str_slot),
        // PINCONNECTEMPTY waiver: the sequencer schedules on str_ready_next3 (residency
        // TENSOR_RD_LEAD cycles early) and reads the op class off str_cmd.
        /* verilator lint_off PINCONNECTEMPTY */
        .str_uses_slot     (),
        .str_ready         (),
        /* verilator lint_on PINCONNECTEMPTY */
        .str_ready_next3   (str_ready_next3),
        .a_rd_en           (a_rd_en),
        .a_rd_slot         (a_rd_slot),
        .a_rd_row          (a_rd_row),
        .a_rd_valid_q      (a_rd_valid_q),
        .a_rd_data_q       (a_rd_data_q),
        .w_plane_q         (w_plane_q),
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
        .stall             (stall_map.stage)
    );

    // ---- stream sequencer --------------------------------------------------
    logic                   a_row_valid_q;
    logic [CHUNK_W-1:0]     a_row_data_q;
    logic [SLOT_W-1:0]      a_row_slot_q;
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
        .str_slot       (str_slot),
        .str_ready_next3(str_ready_next3),
        .smem_owned_q   (smem_owned_q),
        .a_rd_valid_q   (a_rd_valid_q),
        .a_rd_data_q    (a_rd_data_q),
        .a_rd_en        (a_rd_en),
        .a_rd_slot      (a_rd_slot),
        .a_rd_row       (a_rd_row),
        .a_row_valid_q  (a_row_valid_q),
        .a_row_data_q   (a_row_data_q),
        .a_row_slot_q   (a_row_slot_q),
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
        .stall          (stall_map.seq)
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
`ifdef MUT_DRAIN_UNFROZEN
        .stall               (1'b0)
`else
        .stall               (stall_map.drain)
`endif
    );

    // ---- tensor array ------------------------------------------------------
    logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q;

`ifdef MUT_PLANE_LATE
    localparam int MUT_PLANE_DLY = 6;
    logic [SLOTS*DIM*CHUNK_W-1:0] mut_plane_q [MUT_PLANE_DLY];
    always_ff @(posedge clk) begin
        mut_plane_q[0] <= w_plane_q;
        for (int i = 1; i < MUT_PLANE_DLY; i++) begin
            mut_plane_q[i] <= mut_plane_q[i-1];
        end
    end
`endif
`ifdef MUT_ARRAY_FREEZE_LATE
    logic [DIM-1:0] mut_dpus_stall_q;
    always_ff @(posedge clk) begin
        mut_dpus_stall_q <= stall_map.dpus;
    end
`endif

    tensor_array #(
        .SLOTS(SLOTS)
    ) u_array (
        .clk            (clk),
        .rst_n          (rst_n),
`ifdef MUT_ARRAY_COUNTS_BURST
        .a_row_valid_q  (a_row_valid_q || burst_data_valid_q),
`else
        .a_row_valid_q  (a_row_valid_q),
`endif
        .a_row_data_q   (a_row_data_q),
`ifdef MUT_SLOT_FROM_HEAD
        .a_row_slot_q   (str_slot),
`elsif MUT_SLOT_FROM_INDEX
        .a_row_slot_q   (a_rd_slot),
`else
        .a_row_slot_q   (a_row_slot_q),
`endif
`ifdef MUT_PLANES_SWAPPED
        .w_plane_q      ({w_plane_q[0 +: DIM*CHUNK_W],
                          w_plane_q[SLOTS*DIM*CHUNK_W-1:DIM*CHUNK_W]}),
`elsif MUT_PLANE_LATE
        .w_plane_q      (mut_plane_q[MUT_PLANE_DLY-1]),
`else
        .w_plane_q      (w_plane_q),
`endif
        // PINCONNECTEMPTY waiver: tensor_drain's walk addresses TMEM instead (invariant 1;
        // design note, "The drain, not the array, addresses TMEM").
        /* verilator lint_off PINCONNECTEMPTY */
        .out_row_valid_q(),
        .out_row_idx_q  (),
        .out_row_last_q (),
        /* verilator lint_on PINCONNECTEMPTY */
        .out_row_data_q (out_row_data_q),
`ifdef MUT_ARRAY_UNFROZEN
        .stall          ('0)
`elsif MUT_ARRAY_FREEZE_LATE
        .stall          (mut_dpus_stall_q)
`else
        .stall          (stall_map.dpus)
`endif
    );

    // ---- array exit: PSUM_W lanes -> INT32 ---------------------------------
    // Per-lane sign-extension, wiring only; lossless because every tile value fits PSUM_W
    // (tensor_pkg::TENSOR_ARRAY_PSUM_W).
    logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] acc_data;
    always_comb begin
        acc_data = '0;
        for (int j = 0; j < DIM; j++) begin
`ifdef MUT_EXT_ZERO
            acc_data[j*ACC_W +: ACC_W] =
                {{(ACC_W - PSUM_W){1'b0}},
                 out_row_data_q[j*PSUM_W +: PSUM_W]};
`else
            acc_data[j*ACC_W +: ACC_W] =
                {{(ACC_W - PSUM_W){out_row_data_q[j*PSUM_W + PSUM_W - 1]}},
                 out_row_data_q[j*PSUM_W +: PSUM_W]};
`endif
        end
    end

    // ---- overwrite payload mux (the node's only logic) ---------------------
    // TMEMZ presents the all-zero row; TMEMLD its burst (invariant 2). Beat k, read at ascending
    // addresses, carries TMEM columns k*BANKS .. k*BANKS+BANKS-1, so the row is the held beats
    // in order with the live beat on top, already in TMEM column order.
    logic [FULL_W-1:0] burst_row;
    always_comb begin
        burst_row = '0;
`ifdef MUT_OVW_BEATS_SWAPPED
        for (int unsigned b = 0; b + 1 < BURST_BEATS; b++) begin
            burst_row[(b+1)*FILL_W +: FILL_W] = burst_hold_q[b*FILL_W +: FILL_W];
        end
        burst_row[0 +: FILL_W] = smem_rd_data_q;
`else
        for (int unsigned b = 0; b + 1 < BURST_BEATS; b++) begin
            burst_row[b*FILL_W +: FILL_W] = burst_hold_q[b*FILL_W +: FILL_W];
        end
        burst_row[(BURST_BEATS-1)*FILL_W +: FILL_W] = smem_rd_data_q;
`endif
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
        .stall             (stall_map.tmem)
    );

endmodule
