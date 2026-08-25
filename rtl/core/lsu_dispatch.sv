// lsu_dispatch — the LDST dispatch shim (spec §2.4/§4.4/§4.5/§5.1): the
// adapter between the broadcast dispatch face every execution unit pulls from
// and `lsu_cluster`'s bespoke `op_*_q` operation face. ALU/MULTIPLY/DIVIDE/SFU
// carry this translation inside their own dispatch controllers; the LSU has no
// controller, so it lives here as a named node.
//
// Sim mirror: `LdStUnit::accept(const DispatchInput&)`
// (`sim/src/timing/ldst_unit.cpp`) — the field-for-field copy out of the
// dispatched op into the AGU's pending slot. That accept is the sim's ONLY
// stage between the operand collector's output and the address walk, so this
// shim adds NO CYCLE: the presentation is a combinational function of the
// dispatch face, and the module's own state is the field HOLD the sim's
// pending-entry copy is (below).
//
// SELF-SELECT (§4.5 pull model). The shim acts iff `dp_valid_q` and
// `dp_bundle_q.unit == dispatch_pkg::UNIT_LDST`. There is no accept
// backpressure: §4.3's `unit_busy_[LDST]` spacing countdown and the
// decoupling-FIFO occupancy gate together guarantee the face never presents an
// LDST op the unit cannot take, and BOTH are calibrated to this shim adding no
// latency — a registered presentation here would move the AGU's accept one
// cycle past the slot the scheduler reserved for it.
//
// -----------------------------------------------------------------------
// THE WRITEBACK-STALL DEDUP (§4.7)
//
// The dispatch face FREEZES under `wb_stall_q`: `opcol`'s sideband rank and
// the GPRF read enables are both gated on `!wb_stall_q`, so one presentation
// can stand for several consecutive cycles. `op_valid_q` is a ONE-CYCLE pulse
// into a unit that does not freeze, so the shim must consume a held
// presentation EXACTLY ONCE.
//
// The gate is `!wb_stall_q`, and it fires on the LAST cycle of the hold:
//   - The face advances at an edge iff `!wb_stall_q`, so a presentation spans
//     cycles T..T+k with `wb_stall_q` high at T..T+k-1 and low at T+k. A gate
//     of `!wb_stall_q` is therefore true on exactly one of those cycles, T+k.
//     The derivation is indifferent to the stall being REGISTERED: the face's
//     producer (`opcol`) and this consumer key on the same net, so the cycle
//     the face advances is by construction the cycle the gate opens.
//   - T+k is the cycle the SIM consumes on: every unit's `commit()` early-
//     returns while `current_writeback_stalled()`, so a frozen tick's staged
//     accept is discarded and re-run identically the following tick. The
//     effective accept lands on the unfrozen cycle.
//   - It is also the cycle every composed unit consumes on: `alu_unit`'s and
//     `multiply_unit`'s capture ranks are `if (!wb_stall_q && take)`, and
//     `opcol` itself advances on the same term. The scheduler's own `run` is
//     `!wb_stall_q`, so its LDST spacing countdown and this consumption stay
//     in lockstep.
//
// `was_frozen_q` — the arbiter's second stall rank ("the previous edge was
// frozen"), which `alu_unit` uses — is the complementary form: it selects the
// FIRST cycle of the hold instead of the last, and it exists for once-per-op
// side effects re-evaluated out of a FROZEN INTERNAL RANK (the ALU's EX3
// redirect, shadow clear and divergence push), where `!wb_stall_q` is
// unavailable because the rank must still hold. This shim has no such rank —
// it consumes the face itself — so `!wb_stall_q` is both correct and the
// sim-faithful cycle, and no `was_frozen_q` pin exists here.
//
// -----------------------------------------------------------------------
// THE FIELD HOLD, AND WHY THE SHIM HAS STATE AT ALL
//
// `lsu_cluster`'s face contract (its port list, `lsu_agen`'s INPUT CONTRACTS)
// has two halves: `op_valid_q` is a one-cycle presentation, and EVERY `op_*`
// field is stable from that cycle through the last cycle `busy_q` is high —
// the AGU keeps no copy and reads lanes 8..31 and the meta fields on cycles
// the presentation is long past. The dispatch face cannot supply that: the
// GPRF read-data registers hold only until the next dispatched instruction
// drives new read enables, which is the very next cycle at one issue per
// cycle.
//
// So the shim holds. The hold rank is loaded on the take and the outputs are a
// select between the LIVE face (on the take cycle) and the rank (thereafter):
// the take cycle's value comes straight off `opcol`'s and `gprf_file`'s flops,
// which is what keeps the presentation cycle free of a register and the
// latency at zero. This mirrors the sim exactly — `LdStUnit::accept` copies
// the dispatched op into `pending_entry_` and the walk reads that copy — so
// the state is the sim's own boundary state, not an added stage. The rank is
// overwritten only by the NEXT take, which the spacing contract places after
// the previous operation has drained, so the stability window is covered with
// margin.
//
// The outputs keep their consumer's `_q` names although the select is
// combinational: every one is a flop output (this rank's, or `opcol`'s and
// `gprf_file`'s) routed through one level of select, settled for the whole
// cycle and captured in the consumer's flop — the `cmd_wbeat_q` convention.
//
// -----------------------------------------------------------------------
// THE `op` DECODE (§2.4/§4.5's LDST unit-local encoding)
//
// `dispatch_pkg`'s LDST field map is chosen so the four control inputs are
// slices with no logic between decode and the face:
//   op[1:0] access size (RV32I funct3[1:0]: 00 byte, 01 half, 10 word)
//   op[2]   the load is UNSIGNED (funct3[2] — LBU/LHU)
//   op[3]   the op is a STORE (STORE or SHST)
//   op[4]   the op takes the SHARED scratchpad path (SHLD/SHST)
// One is an INVERTED slice: `lsu_cluster`'s `op_signed_q` asserts
// SIGN-EXTENSION (`l1_data_array`'s `cmd_signed_q`: "1 = sign-extend a
// sub-word gather"), which is the complement of the encoding's unsigned bit.
// Stores and the word-sized scratchpad pair leave it don't-care either way.
//
// The remaining fields are the bundle's own: `warp`, `rd` (the load
// destination; don't-care for a store), `imm` (the §5.1 base+offset addend,
// sign-extended at decode) and `active_mask` (§2.6, non-zero at issue). The
// operand vectors are the AGU's two lane-wide inputs: `dp_op_a_q` is rs1, the
// per-lane bases, and `dp_op_b_q` is rs2, the per-lane store data (STALE, never
// X, for a load — passed through untouched and ignored downstream).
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
    // no-reset: every held field is read only on cycles AFTER the take that
    // wrote it — `op_valid_q` (a reset-qualified function of `dp_valid_q`) is
    // what raises `lsu_cluster`'s `busy_q`, and the consumer reads the held
    // fields only while that is high, so no consumer can reach the rank before
    // a take has loaded it.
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
