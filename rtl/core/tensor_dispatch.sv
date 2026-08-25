// tensor_dispatch — the TENSOR dispatch shim (spec §2.2/§4.4/§4.5/§4.6.1): the
// adapter between the broadcast dispatch face and `tensor_core_cluster`'s
// `disp_valid_q` / `disp_cmd_q` input, which speaks `tensor_pkg::tensor_cmd_t`
// rather than a dispatch bundle. ALU/MULTIPLY/DIVIDE/SFU carry this
// translation inside their own dispatch controllers; the tensor orchestrator's
// front end takes a pre-assembled command, so the assembly lives here.
//
// Sim mirror: `TensorUnit::accept(const DispatchInput&)`
// (`sim/src/timing/tensor_unit.cpp`) — the field-for-field build of the
// `TensorOp` that is staged into the orchestrator FIFO on that same cycle.
// There is no stage between the operand collector's output and that push, so
// this shim adds NO CYCLE: `disp_cmd_q` is a combinational assembly off the
// dispatch face and the delayed row sideband, and the shim holds no copy of it
// (the command queue's own push register is the capture, exactly as
// `fifo_.stage_push(op)` is in the sim).
//
// SELF-SELECT (§4.5 pull model). The shim acts iff `dp_valid_q` and
// `dp_bundle_q.unit == dispatch_pkg::UNIT_TENSOR`. That routing set is the
// three TMEM WRITERS — TMMA.LO/HI, TMEMLD, TMEMZ. TMEMRD is NOT here: §4.5
// routes it to the ALU as a special-class op that reads a TMEM row into the
// GPRF, and it reaches the orchestrator through `alu_unit`'s own `tm_req` side
// file. No accept backpressure exists: §4.3's tensor-FIFO occupancy gate
// guarantees `disp_valid_q` never presents while the queue is full.
//
// -----------------------------------------------------------------------
// THE WRITEBACK-STALL DEDUP (§4.7)
//
// The dispatch face FREEZES under `wb_stall_q` (`opcol` gates both its
// sideband rank and the GPRF read enables on `!wb_stall_q`), so one
// presentation can stand for several consecutive cycles. `disp_valid_q` is a
// ONE-CYCLE push into a FIFO, so a held presentation must be consumed EXACTLY
// ONCE.
//
// The gate is `!wb_stall_q`, and it fires on the LAST cycle of the hold: the
// face advances at an edge iff `!wb_stall_q`, so a presentation spanning
// T..T+k has `wb_stall_q` low on exactly one of those cycles, T+k. The
// derivation is indifferent to the stall being REGISTERED: the face's producer
// (`opcol`) and this consumer key on the same net. T+k is also the cycle the
// SIM consumes on — every unit's `commit()` early-returns while
// `current_writeback_stalled()`, discarding the staged push and re-running it
// identically next tick — and the cycle every composed unit consumes on
// (`alu_unit` / `multiply_unit`'s capture ranks are `!wb_stall_q && take`).
//
// `was_frozen_q`, the arbiter's second stall rank ("the previous edge was
// frozen"), is the complementary form: it selects the FIRST cycle of a hold
// and exists for once-per-op side effects re-evaluated out of a FROZEN
// INTERNAL RANK (the ALU's EX3 redirect and divergence push), where
// `!wb_stall_q` is unavailable because that rank must still hold. This shim
// has no such rank, so `!wb_stall_q` is both correct and the sim-faithful
// cycle and no `was_frozen_q` pin exists here.
//
// -----------------------------------------------------------------------
// THE ROW SIDEBAND, AND WHY ITS DELAY IS THIS SHIM'S
//
// `effective_row` is NOT in the dispatch bundle: §2.2 resolves it at ISSUE as
// (tmem_base[warp] + imm12) wrapped to 12 bits, against the per-warp TMEMBASE
// register the scheduler owns, and decode ships only the raw row literal. So
// `warp_scheduler` exports `tmrow_q` as a sideband riding BESIDE its issue
// face, and states that the sideband "needs the same delay through operand
// collect that the bundle takes before its consumer sees it; that delay is the
// composition's, not this module's". This shim IS that composition point, so
// it owns the delay: one `pipe_delay` stage, enabled on `!wb_stall_q`.
//
// DEPTH IS ONE, and the derivation is structural: `tmrow_q` and `is_bundle_q`
// are registered on the SAME edge inside `warp_scheduler`, and `opcol` is a
// single flop rank between `is_bundle_q` and `dp_bundle_q` (its schedule
// comment: the issue face presents during N+3, the dispatch face stands
// complete during N+4). One rank between the two faces means one rank on the
// sideband, and the enable must be `!wb_stall_q` so the sideband freezes with
// the rank it shadows.
//
// -----------------------------------------------------------------------
// THE COMMAND ASSEMBLY (§2.2/§4.5's TENSOR unit-local encoding)
//
//   op[1:0]  the tensor op form, `tensor_pkg::tensor_op_e` BY VALUE, so the
//            command takes it as a slice and never re-encodes it.
//   op[2]    tmma_hi — TMMA's output column half. Zero for TMEMZ/TMEMLD.
//
// The operand bases are GPRF VALUES read from LANE 0 (§2.7's warp-uniformity
// rule for the tensor family: "all register operands are read from lane 0
// only"), truncated to the scratchpad's byte-address width:
//   a_base  TMMA and TMEMLD: rs1's lane-0 word (the activation tile / the
//           32-word burst base). TMEMZ has no operand and takes zero.
//   b_base  TMMA only: rs2's lane-0 word. §4.4's field mux has already made
//           rs2 carry TMMA's rd-field register at DECODE, so no special case
//           exists here and no third GPRF port is implied. TMEMLD and TMEMZ
//           take zero, matching the functional model, which leaves
//           `tensor_b_base` at 0 for both.
// Zeroing the unused base rather than passing a stale operand keeps this face
// bit-identical to the sim's `TensorOp`, which is what a later L2 replay and
// L3 lockstep at this boundary compare against.
//
// The command is assembled as a packed VECTOR and assigned to the typed output
// in one move (the `warp_scheduler` convention): packing rather than per-field
// assignment keeps the enum-typed `op` field free of a type cast, which the
// frontend-intersection subset does not carry in expression positions.
module tensor_dispatch (
    input  logic                               clk,

    // ---- dispatch face in (REGISTERED forward, §4.4/§4.5) -----------------
    // `opcol`'s sideband rank and `gprf_file`'s two read-data registers, valid
    // the same cycle; held frozen through a stall by the producers' own
    // freeze.
    input  logic                               dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t     dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_a_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_b_q,

    // ---- issue-face sideband in (REGISTERED forward, §2.2/§7.1) -----------
    // `warp_scheduler`'s `tmrow_q`, UNDELAYED — it rides beside the ISSUE
    // face, one rank ahead of the dispatch face, and this shim applies the
    // operand-collect delay itself (header).
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]  tmrow_q,

    // ---- orchestrator dispatch face out (`tensor_core_cluster`'s) ---------
    // REGISTERED forward. `disp_valid_q` while the command queue is full is
    // ILLEGAL; §4.3's occupancy gate is what makes it impossible.
    output logic                               disp_valid_q,
    output tensor_pkg::tensor_cmd_t            disp_cmd_q,

    // ---- backward control in (REGISTERED backward, §4.7) ------------------
    // Producer `wb_arbiter`'s registered stall, asserted = blocking ("this
    // cycle is frozen"). The once-per-presentation gate and the sideband
    // delay's enable (header).
    input  logic                               wb_stall_q
);

    // Geometry aliases (no import — the frontend-intersection subset).
    localparam int unsigned WORD_W      = dispatch_pkg::WORD_W;
    localparam int unsigned SMEM_ADDR_W = tensor_pkg::SMEM_ADDR_W;
    localparam int unsigned ROW_W       = tensor_pkg::TMEM_ROW_W;
    localparam int unsigned CMD_W       = tensor_pkg::TENSOR_CMD_W;

    // ---- elaboration guard --------------------------------------------------
    // The bundle's warp tag and the command's are one quantity; a build that
    // let them disagree would mis-place every field above the row.
    localparam int BAD_WARP_W = (dispatch_pkg::WARP_W
                                 != tensor_pkg::TENSOR_WARP_W) ? 1 : 0;
    generate
    if (BAD_WARP_W != 0) begin : g_warp_w_guard
        tensor_dispatch_warp_width_must_match_the_tensor_command u_static_assert ();
    end
    endgenerate

    // ---- the operand-collect delay this composition owns --------------------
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

    // ---- self-select and the once-per-presentation take --------------------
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
    // TMMA and TMEMLD carry an activation / burst base; only TMMA carries a
    // weight base. TMEMZ carries neither (§2.2).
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
    logic [CMD_W-1:0] cmd_d;
    assign cmd_d = {face_form, dp_bundle_q.warp, tmrow_dly, face_hi,
                    cmd_a_base, cmd_b_base};

    assign disp_valid_q = take;
    assign disp_cmd_q   = cmd_d;

    // Bundle fields the orchestrator face has no use for: the PC (no fault or
    // trace role on this path), the two GPRF read addresses (already resolved
    // into the operand vectors), `rd`/`has_rd` (every member of this routing
    // set writes TMEM, not the GPRF — §4.4's field mux has already moved
    // TMMA's rd-field register into rs2), the RAW row literal in `imm` (the
    // resolved row arrives on the sideband instead), the unassigned high `op`
    // bits, and the operand words above the scratchpad's address width.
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
