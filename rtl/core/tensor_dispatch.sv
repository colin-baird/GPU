// tensor_dispatch — assembles the TENSOR dispatch face into tensor_core_cluster's
// tensor_pkg::tensor_cmd_t input.
//
// Spec: §2.2, §2.7, §4.4, §4.5, §4.6.1, §4.7.
// Sim: TensorUnit::accept(const DispatchInput&) (sim/src/timing/tensor_unit.cpp), which
// builds the TensorOp it stages into the orchestrator FIFO on the same cycle. The shim adds no
// cycle: disp_cmd_q is combinational, and the command queue's push is the capture.
// Ports:
//   dispatch face in   REGISTERED forward (opcol, gprf_file); held by its producers in a freeze.
//   tmrow_q in         REGISTERED forward, warp_scheduler's issue-face sideband, one rank ahead
//                      of the dispatch face; this shim owes it the operand-collect delay.
//   disp_* out         REGISTERED forward into the command queue, which has no backpressure:
//                      the §4.3 tensor-FIFO occupancy gate keeps disp_valid_q off a full queue.
//   wb_stall_q in      REGISTERED backward freeze (§4.7), from wb_arbiter.
// Invariants:
//   1. The shim acts only on UNIT_TENSOR: TMMA.LO/HI, TMEMLD, TMEMZ. TMEMRD is an ALU-routed
//      op (§4.5) and reaches TMEM through alu_unit.
//   2. A presentation held across a freeze pushes exactly once, on its last cycle (the one with
//      !wb_stall_q), the same cycle the sim's commit() consumes it on.
//   3. The row sideband is delayed one rank, enabled on !wb_stall_q: opcol is one flop rank
//      between warp_scheduler's issue face and the dispatch face (opcol.sv schedule).
//   4. Operand bases are lane 0 (§2.7), truncated to the scratchpad byte address; a base the op
//      does not read is zero, keeping the command bit-identical to the sim's TensorOp.
module tensor_dispatch (
    input  logic                               clk,

    // Dispatch face in: opcol's sideband rank and gprf_file's read data, valid the same cycle.
    input  logic                               dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t     dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_a_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_b_q,

    // warp_scheduler's resolved TMEM row (§2.2, §7.1), undelayed: one rank ahead of dp_*.
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]  tmrow_q,

    // Command out to tensor_core_cluster. Illegal while the command queue is full.
    output logic                               disp_valid_q,
    output tensor_pkg::tensor_cmd_t            disp_cmd_q,

    // wb_arbiter's registered stall, high on a frozen cycle.
    input  logic                               wb_stall_q
);

    // Geometry aliases (no import — the frontend-intersection subset).
    localparam int unsigned WORD_W      = dispatch_pkg::WORD_W;
    localparam int unsigned SMEM_ADDR_W = tensor_pkg::SMEM_ADDR_W;
    localparam int unsigned ROW_W       = tensor_pkg::TMEM_ROW_W;
    localparam int unsigned CMD_W       = tensor_pkg::TENSOR_CMD_W;

    // ---- elaboration guard --------------------------------------------------
    // The bundle's warp tag and the command's must have one width, or every command field
    // above the row is misplaced.
    localparam int BAD_WARP_W = (dispatch_pkg::WARP_W
                                 != tensor_pkg::TENSOR_WARP_W) ? 1 : 0;
    generate
    if (BAD_WARP_W != 0) begin : g_warp_w_guard
        tensor_dispatch_warp_width_must_match_the_tensor_command u_static_assert ();
    end
    endgenerate

    // ---- row sideband: the operand-collect rank (invariant 3) ---------------
    logic [ROW_W-1:0] tmrow_dly;

    pipe_delay #(
        .WIDTH (ROW_W),
        .DEPTH (1)
    ) u_tmrow_delay (
        .clk (clk),
        .en  (!wb_stall_q),
        .d   (tmrow_q),
        .q   (tmrow_dly)
    );

    // ---- self-select and the once-per-presentation take (invariant 2) -------
    logic sel;
    logic take;
    assign sel  = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_TENSOR);
    assign take = sel && !wb_stall_q;

    // ---- the op form and its operand needs ---------------------------------
    logic [1:0] face_form;
    logic       face_hi;
    logic       form_reads_a;
    logic       form_reads_b;
    assign face_form    = dp_bundle_q.op[1:0];
    assign face_hi      = dp_bundle_q.op[2];
    // TMMA and TMEMLD carry an activation / burst base in rs1; only TMMA carries a weight base,
    // in rs2 (§4.4's field mux moves its rd-field register there at decode). TMEMZ has neither.
    assign form_reads_a = (face_form == dispatch_pkg::TN_OP_TMMA)
                       || (face_form == dispatch_pkg::TN_OP_TMEMLD);
    assign form_reads_b = (face_form == dispatch_pkg::TN_OP_TMMA);

    // ---- lane 0 of each operand vector, truncated to the scratchpad --------
    logic [SMEM_ADDR_W-1:0] lane0_a;
    logic [SMEM_ADDR_W-1:0] lane0_b;
    assign lane0_a = dp_op_a_q[SMEM_ADDR_W-1:0];
    assign lane0_b = dp_op_b_q[SMEM_ADDR_W-1:0];

    logic [SMEM_ADDR_W-1:0] cmd_a_base;
    logic [SMEM_ADDR_W-1:0] cmd_b_base;
    assign cmd_a_base = form_reads_a ? lane0_a : '0;
    assign cmd_b_base = form_reads_b ? lane0_b : '0;

    // ---- the assembled command ---------------------------------------------
    // op[1:0] is tensor_pkg::tensor_op_e by value and op[2] is tmma_hi. Built as a packed
    // vector so the enum field needs no cast, which the frontend subset lacks.
    logic [CMD_W-1:0] cmd_d;
    assign cmd_d = {face_form, dp_bundle_q.warp, tmrow_dly, face_hi,
                    cmd_a_base, cmd_b_base};

    assign disp_valid_q = take;
    assign disp_cmd_q   = cmd_d;

    // Unused bundle fields: pc, the GPRF read addresses, rd / has_rd (every op here writes
    // TMEM), the raw row literal in imm (the resolved row arrives on tmrow_q), active_mask,
    // the unassigned high op bits, and operand bits above the scratchpad address and lane 0.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.rd, dp_bundle_q.has_rd,
                             dp_bundle_q.imm, dp_bundle_q.active_mask,
                             dp_bundle_q.op[9:3],
                             dp_op_a_q[WORD_W-1:SMEM_ADDR_W],
                             dp_op_b_q[WORD_W-1:SMEM_ADDR_W],
                             dp_op_a_q[dispatch_pkg::OPERAND_W-1:WORD_W],
                             dp_op_b_q[dispatch_pkg::OPERAND_W-1:WORD_W]};

endmodule
