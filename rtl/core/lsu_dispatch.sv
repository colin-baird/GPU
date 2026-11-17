// lsu_dispatch — the LDST dispatch shim: adapts the broadcast dispatch face to lsu_cluster's
// op_*_q operation face without adding a cycle.
//
// Spec: §2.4, §4.4, §4.5 (pull-model self-select), §4.7 (the freeze domain's dedup gate), §5.1.
// Sim mirror: LdStUnit::evaluate() and accept() (sim/src/timing/ldst_unit.cpp): the stall-gated
//   self-select, and the copy of the dispatched op into `pending_entry_` that the walk reads.
//
// Ports:
//   dp_* in       REGISTERED forward from opcol's sideband rank and gprf_file's read-data
//                 registers; those producers hold it frozen while wb_stall_q.
//   op_* out      lsu_cluster's op face: op_valid_q is a one-cycle presentation; every other
//                 pin is live on the take cycle and held from the rank until the next take.
//                 Each keeps its consumer's _q name: a flop output through one select level.
//   wb_stall_q in REGISTERED backward from wb_arbiter, asserted = frozen. Not forwarded:
//                 lsu_cluster takes no writeback stall (§4.7).
//
// Invariants:
//   1. A presentation held under wb_stall_q is taken exactly once, on the hold's last cycle.
//   2. No accept backpressure: §4.3's LDST spacing and the FIFO gate assume zero added latency.
//   3. The hold rank is read only after the take that loaded it and rewritten only by the next.
//
// LDST op encoding: dispatch_pkg's LDST field map. op[2] names an UNSIGNED load and is inverted
// into op_signed_q, which asserts sign-extension (l1_data_array's cmd_signed_q).
module lsu_dispatch #(
    // Lanes per warp (spec WARP_SIZE) and the machine word.
    parameter int unsigned LANES  = dispatch_pkg::LANES,
    parameter int unsigned WORD_W = dispatch_pkg::WORD_W,
    // Warp tag and architectural rd widths (§3, §2.1).
    parameter int unsigned WARP_W = dispatch_pkg::WARP_W,
    parameter int unsigned DEST_W = dispatch_pkg::DEST_W
) (
    // No `rst_n`: the shim's only state is the qualified-by-valid field hold
    // (header), so it has no reset branch to take — the `gprf_file` precedent.
    input  logic                               clk,

    // ---- dispatch face in (REGISTERED forward, §4.4/§4.5) -----------------
    // `opcol`'s sideband rank and `gprf_file`'s two read-data registers, valid
    // the same cycle; held frozen through a stall by the producers' own
    // freeze.
    input  logic                               dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t     dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_a_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_b_q,

    // ---- operation face out (`lsu_cluster`'s `op_*_q`, pin for pin) -------
    // `op_valid_q` is a ONE-CYCLE presentation; every other pin is held from
    // that cycle until the next take (header).
    output logic                               op_valid_q,
    output logic [WARP_W-1:0]                  op_warp_q,
    output logic [DEST_W-1:0]                  op_dest_q,
    output logic                               op_is_store_q,
    output logic                               op_is_shared_q,
    output logic [1:0]                         op_size_q,
    output logic                               op_signed_q,
    output logic [LANES-1:0]                   op_mask_q,
    output logic [WORD_W-1:0]                  op_imm_q,
    output logic [LANES*WORD_W-1:0]            op_base_q,
    output logic [LANES*WORD_W-1:0]            op_stdata_q,

    // ---- backward control in (REGISTERED backward, §4.7) ------------------
    // Producer `wb_arbiter`'s registered stall, asserted = blocking ("this
    // cycle is frozen"). The once-per-presentation gate (header); NOT
    // forwarded to `lsu_cluster`, which is freeze-exempt.
    input  logic                               wb_stall_q
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned VEC_W = LANES * WORD_W;

    // ---- elaboration guards ------------------------------------------------
    // The operand vectors and the AGU's lane-wide inputs are one quantity; a
    // build that let them disagree would silently width-truncate the bases.
    localparam int BAD_VEC_W = (VEC_W != dispatch_pkg::OPERAND_W) ? 1 : 0;
    localparam int BAD_WARP_W = (WARP_W != dispatch_pkg::WARP_W) ? 1 : 0;
    localparam int BAD_DEST_W = (DEST_W != dispatch_pkg::DEST_W) ? 1 : 0;
    generate
    if (BAD_VEC_W != 0) begin : g_vec_w_guard
        lsu_dispatch_operand_vector_must_be_lanes_times_word_width u_static_assert ();
    end
    if (BAD_WARP_W != 0) begin : g_warp_w_guard
        lsu_dispatch_warp_width_must_match_the_dispatch_bundle u_static_assert ();
    end
    if (BAD_DEST_W != 0) begin : g_dest_w_guard
        lsu_dispatch_dest_width_must_match_the_dispatch_bundle u_static_assert ();
    end
    endgenerate

    // ---- self-select and the once-per-presentation take --------------------
    // The face advances at an edge iff !wb_stall_q, so a presentation held over T..T+k sees
    // the stall low only on T+k: the cycle opcol advances, LdStUnit accepts, and the
    // scheduler's LDST spacing countdown runs.
    logic sel;
    logic take;
    assign sel  = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_LDST);
    assign take = sel && !wb_stall_q;

    // ---- the `op` field decode (§4.5's LDST map) ---------------------------
    logic [1:0]        face_size;
    logic              face_signed;
    logic              face_store;
    logic              face_shared;
    assign face_size   = dp_bundle_q.op[1:0];
    assign face_signed = !dp_bundle_q.op[2];   // the encoding names UNSIGNED
    assign face_store  = dp_bundle_q.op[3];
    assign face_shared = dp_bundle_q.op[4];

    // ---- the field hold rank -----------------------------------------------
    // lsu_agen reads op_* fields after the presentation cycle, and the GPRF read-data registers
    // change on the next dispatch; this rank covers lsu_agen's hold window (invariant 3).
    //
    // no-reset: every held field is read only on cycles after the take that wrote it; the
    // take is a function of the reset-qualified `dp_valid_q`.
    logic [WARP_W-1:0]     hold_warp_q;
    logic [DEST_W-1:0]     hold_dest_q;
    logic                  hold_store_q;
    logic                  hold_shared_q;
    logic [1:0]            hold_size_q;
    logic                  hold_signed_q;
    logic [LANES-1:0]      hold_mask_q;
    logic [WORD_W-1:0]     hold_imm_q;
    logic [VEC_W-1:0]      hold_base_q;
    logic [VEC_W-1:0]      hold_stdata_q;

    always_ff @(posedge clk) begin
        if (take) begin
            hold_warp_q   <= dp_bundle_q.warp;
            hold_dest_q   <= dp_bundle_q.rd;
            hold_store_q  <= face_store;
            hold_shared_q <= face_shared;
            hold_size_q   <= face_size;
            hold_signed_q <= face_signed;
            hold_mask_q   <= dp_bundle_q.active_mask;
            hold_imm_q    <= dp_bundle_q.imm;
            hold_base_q   <= dp_op_a_q;
            hold_stdata_q <= dp_op_b_q;
        end
    end

    // ---- the face: live on the take cycle, held thereafter -----------------
    // imm is sign-extended at decode; active_mask is non-zero at issue (§2.6). dp_op_a_q is rs1
    // (the per-lane bases), dp_op_b_q rs2 (store data; stale but never X for a load).
    assign op_valid_q     = take;
    assign op_warp_q      = take ? dp_bundle_q.warp        : hold_warp_q;
    assign op_dest_q      = take ? dp_bundle_q.rd          : hold_dest_q;
    assign op_is_store_q  = take ? face_store              : hold_store_q;
    assign op_is_shared_q = take ? face_shared             : hold_shared_q;
    assign op_size_q      = take ? face_size               : hold_size_q;
    assign op_signed_q    = take ? face_signed             : hold_signed_q;
    assign op_mask_q      = take ? dp_bundle_q.active_mask : hold_mask_q;
    assign op_imm_q       = take ? dp_bundle_q.imm         : hold_imm_q;
    assign op_base_q      = take ? dp_op_a_q               : hold_base_q;
    assign op_stdata_q    = take ? dp_op_b_q               : hold_stdata_q;

    // Bundle fields the LDST face has no use for: the PC (no fault or trace
    // role on this path), the two GPRF read addresses (already resolved into
    // the operand vectors), `has_rd` (§5.2.1 keys the writeback on
    // `op_dest_q != 0` instead) and the unassigned high `op` bits.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.has_rd, dp_bundle_q.op[9:5]};

endmodule
