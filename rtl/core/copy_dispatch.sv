// copy_dispatch — the COPY dispatch shim (spec §2.7/§4.4/§4.5/§4.6.2): the
// adapter between the broadcast dispatch face and `copy_engine`'s descriptor
// accept face, plus the per-warp COPY SHAPE REGISTER file §2.7.1 places at the
// dispatch point. It has two jobs, and they are one module because they share
// that file: CPSHAPE writes it, CPASYNC snapshots it.
//
// Sim mirror: `CopyEngine::accept(const DispatchInput&)`
// (`sim/src/timing/copy_engine.cpp`) — which reads an ALREADY-RESOLVED
// descriptor out of the functional model's trace record
// (`copy_src_base` / `copy_dest_base` / `copy_row_stride` /
// `copy_shape_packed`, the last unpacked by `isa::unpack_copy_shape`) and
// stages it into the command FIFO on that same cycle. The shape file below is
// the RTL's own realization of what the functional model resolves at issue:
// the sim has no timing-side shape register because its oracle already applied
// the §2.7.1 program-order rule. There is no stage between the operand
// collector's output and the FIFO push, so this shim adds NO CYCLE — the
// descriptor is a combinational assembly and the engine's own push register is
// the capture.
//
// -----------------------------------------------------------------------
// JOB (a): THE PER-WARP SHAPE FILE (§2.7.1)
//
// CPSHAPE is NOT dispatched to this unit. §2.7.1 routes it to the ALU as an
// ordinary single-pass arithmetic op with no `rd` and no writeback (the
// SETRPC precedent), so on the dispatch face it is indistinguishable from any
// other no-`rd` ALU op. That is exactly why `warp_scheduler` exports the
// `cps_valid_q` MARKER SIDEBAND beside its issue face (spec §2.7.1's RTL
// note): the marker, not a decode, is what identifies the presentation.
//
// The marker rides the ISSUE face, one rank ahead of the dispatch face, and
// needs the same operand-collect delay the bundle takes — the `tmrow_q`
// mould, and that delay is the composition's. This shim IS that composition
// point, so it owns the delay: one `pipe_delay` stage enabled on
// `!wb_stall_q`.
// DEPTH IS ONE, structurally: `cps_valid_q` and `is_bundle_q` are registered
// on the SAME edge inside `warp_scheduler`, and `opcol` is a single flop rank
// between `is_bundle_q` and `dp_bundle_q`.
//
// On a marked presentation the file latches LANE 0 of the two operand vectors
// (§2.7's warp-uniformity rule: "all register operands are read from lane 0
// only"): rs1 is S, the global row stride, and rs2 is the packed shape
// {mode[31:28], R[27:16], L[15:0]}. The packed word is stored VERBATIM and
// sliced at the snapshot, which keeps this file bit-identical to the
// functional model's `copy_shape_packed` and the kernel-side
// `GPU_CP_SHAPE_PACK` layout.
//
// RESET (§2.7.1's reset clause): the file is cleared to zero on `CTRL.RESET`
// and on every kernel launch, so a CPASYNC issued with no preceding CPSHAPE
// sees R = L = 0 and fails §2.7.2's legality rules rather than silently
// copying nothing. `lch_valid` is the launch pulse and clears every warp's
// entry; `rst_n` does the same.
//
// ORDERING IS STRUCTURAL, NOT ARBITRATED. The front end is single-issue
// through a single-slot in-order operand collector, so at most one bundle
// stands on the dispatch face per cycle and a CPSHAPE (UNIT_ALU) and a
// CPASYNC (UNIT_COPY) can never present together. A warp's CPSHAPE therefore
// always lands at an edge strictly before its next CPASYNC reads the file,
// which is §2.7.1's program-order requirement; and a later CPSHAPE cannot
// retro-apply to an already-enqueued descriptor, because the snapshot is
// taken into the engine's FIFO entry rather than read from the file later.
// Different warps use different entries, so an interleaved stream needs no
// ordering machinery at all.
//
// -----------------------------------------------------------------------
// JOB (b): THE DESCRIPTOR ACCEPT (§2.7.2/§4.6.2)
//
// SELF-SELECT (§4.5 pull model): the shim builds a descriptor iff
// `dp_valid_q` and `dp_bundle_q.unit == dispatch_pkg::UNIT_COPY`. That
// routing set has exactly one member, CPASYNC, so the unit-local `op` field is
// all-zero and carries no selection. CPWAIT is issue-consumed on UNIT_SYSTEM
// and never reaches a face. No accept backpressure exists: §4.3's copy-FIFO
// occupancy gate guarantees `acc_valid_q` never presents while the engine's
// FIFO is full.
//
// The descriptor's fields (§2.7's CPASYNC row: rs1 = global source base G,
// rs2 = SMEM destination base D), again from LANE 0:
//   acc_g_q     lane 0 of rs1
//   acc_d_q     lane 0 of rs2
//   acc_s_q     the warp's stored S
//   acc_l_q     stored packed[15:0]   -- row bytes
//   acc_r_q     stored packed[27:16]  -- rows
//   acc_mode_q  stored packed[31:28]  -- 0 LINEAR, 1 TILE
// The engine's port widths (16 / 12 / 4) are exactly those field widths, so
// the slice is the whole conversion.
//
// LEGALITY IS NOT CHECKED HERE. §2.7.2 makes descriptor legality an ISSUE-time
// fault (PANIC_COPY_DESC, cause 0xB) and `copy_engine`'s INPUT CONTRACTS
// assume it, so an all-zero shape reaching this face is a front-end fault
// escape, not something to absorb.
//
// -----------------------------------------------------------------------
// THE WRITEBACK-STALL DEDUP (§4.7)
//
// The dispatch face FREEZES under `wb_stall_q` (`opcol` gates both its
// sideband rank and the GPRF read enables on `!wb_stall_q`), so one
// presentation can stand for several consecutive cycles. BOTH of this shim's
// effects are once-per-presentation: `acc_valid_q` is a one-cycle FIFO push,
// and a shape write repeated on a re-presented cycle would rewrite the same
// entry with the same value but would also mask a genuine back-to-back write
// from the cycle behind it.
//
// The gate for both is `!wb_stall_q`, and it fires on the LAST cycle of the
// hold: the face advances at an edge iff `!wb_stall_q`, so a presentation
// spanning T..T+k has `wb_stall_q` low on exactly one of those cycles, T+k.
// The derivation is indifferent to the stall being REGISTERED: the face's
// producer (`opcol`) and this consumer key on the same net. T+k is also the
// cycle the SIM consumes on — every unit's `commit()` early-returns while
// `current_writeback_stalled()`, discarding the staged push and re-running it
// identically next tick — and the cycle every composed unit consumes on
// (`alu_unit` / `multiply_unit`'s capture ranks are `!wb_stall_q && take`).
// The sideband delay carries the same enable, so the marker freezes with the
// presentation it marks rather than sliding off it.
//
// `was_frozen_q`, the arbiter's second stall rank ("the previous edge was
// frozen"), is the complementary form: it selects the FIRST cycle of a hold
// and exists for once-per-op side effects re-evaluated out of a FROZEN
// INTERNAL RANK (the ALU's EX3 redirect and divergence push), where
// `!wb_stall_q` is unavailable because that rank must still hold. This shim
// has no such rank, so `!wb_stall_q` is both correct and the sim-faithful
// cycle and no `was_frozen_q` pin exists here.
module copy_dispatch #(
    // Resident warps (spec §3) — the shape file's depth.
    parameter int unsigned NUM_WARPS = dispatch_pkg::NUM_WARPS
) (
    input  logic                               clk,
    input  logic                               rst_n,

    // ---- dispatch face in (REGISTERED forward, §4.4/§4.5) -----------------
    // `opcol`'s sideband rank and `gprf_file`'s two read-data registers, valid
    // the same cycle; held frozen through a stall by the producers' own
    // freeze.
    input  logic                               dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t     dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_a_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0] dp_op_b_q,

    // ---- issue-face sideband in (REGISTERED forward, §2.7.1) --------------
    // `warp_scheduler`'s `cps_valid_q` CPSHAPE marker, UNDELAYED — it rides
    // beside the ISSUE face, one rank ahead of the dispatch face, and this
    // shim applies the operand-collect delay itself (header).
    input  logic                               cps_valid_q,

    // ---- launch face in (REGISTERED forward, §6.2/§2.7.1) -----------------
    // The kernel-launch pulse, which clears every warp's shape entry. The
    // per-warp launch set is not read: §2.7.1 clears the register on EVERY
    // launch, and the whole file belongs to the launching kernel.
    input  logic                               lch_valid,

    // ---- descriptor accept face out (`copy_engine`'s `acc_*`, pin for pin) -
    // REGISTERED forward. `acc_valid_q` while the engine's FIFO is full is
    // ILLEGAL; §4.3's occupancy gate is what makes it impossible.
    output logic                               acc_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]    acc_warp_q,
    output logic [31:0]                        acc_g_q,     // source base
    output logic [31:0]                        acc_d_q,     // dest base
    output logic [31:0]                        acc_s_q,     // row stride
    output logic [15:0]                        acc_l_q,     // row bytes
    output logic [11:0]                        acc_r_q,     // rows
    output logic [3:0]                         acc_mode_q,  // 0 LINEAR, 1 TILE

    // ---- backward control in (REGISTERED backward, §4.7) ------------------
    // Producer `wb_arbiter`'s registered stall, asserted = blocking ("this
    // cycle is frozen"). The once-per-presentation gate for both jobs, and the
    // marker delay's enable (header).
    input  logic                               wb_stall_q
);

    // Geometry aliases (no import — the frontend-intersection subset).
    localparam int unsigned WORD_W = dispatch_pkg::WORD_W;

    // §2.7.1's packed-shape field positions. Restated from spec §2.7.1 (the
    // sim's `isa::COPY_SHAPE_*` constants and kernel_cc's GPU_CP_SHAPE_PACK
    // are the other two independent statements of the same layout).
    localparam int unsigned SHP_L_LSB    = 0;
    localparam int unsigned SHP_L_W      = 16;
    localparam int unsigned SHP_R_LSB    = 16;
    localparam int unsigned SHP_R_W      = 12;
    localparam int unsigned SHP_MODE_LSB = 28;
    localparam int unsigned SHP_MODE_W   = 4;

    // ---- elaboration guard --------------------------------------------------
    localparam int BAD_SHAPE_W = ((SHP_MODE_LSB + SHP_MODE_W) != WORD_W)
                                 ? 1 : 0;
    // The shape file is indexed by the bundle's warp field, whose width is
    // the package's — a NUM_WARPS override that disagrees would index out of
    // the file.
    localparam int BAD_NWARPS = (NUM_WARPS != (1 << dispatch_pkg::WARP_W))
                                ? 1 : 0;
    generate
    if (BAD_SHAPE_W != 0) begin : g_shape_w_guard
        copy_dispatch_packed_shape_fields_must_fill_one_word u_static_assert ();
    end
    if (BAD_NWARPS != 0) begin : g_nwarps_guard
        copy_dispatch_num_warps_must_match_warp_field_width u_static_assert ();
    end
    endgenerate

    // ---- the operand-collect delay this composition owns --------------------
    logic cps_dly;

    pipe_delay #(
        .WIDTH (1),
        .DEPTH (1)
    ) u_cps_delay (
        .clk (clk),
        .en  (!wb_stall_q),
        .d   (cps_valid_q),
        .q   (cps_dly)
    );

    // ---- lane 0 of each operand vector -------------------------------------
    logic [WORD_W-1:0] lane0_a;
    logic [WORD_W-1:0] lane0_b;
    assign lane0_a = dp_op_a_q[WORD_W-1:0];
    assign lane0_b = dp_op_b_q[WORD_W-1:0];

    // =========================================================================
    // Job (a): the per-warp shape file (§2.7.1)
    // =========================================================================
    // The marker is set only for a dispatched bundle, so `dp_valid_q` is
    // implied; it is conjoined anyway so the file cannot be written off a
    // sideband that outlived its presentation.
    logic cps_take;
    assign cps_take = cps_dly && dp_valid_q && !wb_stall_q;

    logic [WORD_W-1:0] shp_s_q    [NUM_WARPS];
    logic [WORD_W-1:0] shp_pack_q [NUM_WARPS];

    always_ff @(posedge clk) begin
        if (!rst_n || lch_valid) begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                shp_s_q[w]    <= '0;
                shp_pack_q[w] <= '0;
            end
        end else if (cps_take) begin
            shp_s_q[dp_bundle_q.warp]    <= lane0_a;
            shp_pack_q[dp_bundle_q.warp] <= lane0_b;
        end
    end

    // =========================================================================
    // Job (b): the descriptor accept (§2.7.2)
    // =========================================================================
    logic sel;
    logic take;
    assign sel  = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_COPY);
    assign take = sel && !wb_stall_q;

    logic [WORD_W-1:0] snap_s;
    logic [WORD_W-1:0] snap_pack;
    assign snap_s    = shp_s_q[dp_bundle_q.warp];
    assign snap_pack = shp_pack_q[dp_bundle_q.warp];

    assign acc_valid_q = take;
    assign acc_warp_q  = dp_bundle_q.warp;
    assign acc_g_q     = lane0_a;
    assign acc_d_q     = lane0_b;
    assign acc_s_q     = snap_s;
    assign acc_l_q     = snap_pack[SHP_L_LSB    +: SHP_L_W];
    assign acc_r_q     = snap_pack[SHP_R_LSB    +: SHP_R_W];
    assign acc_mode_q  = snap_pack[SHP_MODE_LSB +: SHP_MODE_W];

    // Bundle fields the copy face has no use for: the PC (no fault or trace
    // role on this path), the two GPRF read addresses (already resolved into
    // the operand vectors), `rd`/`has_rd` (both copy-family ops are S-type and
    // write no register), the reserved-zero S-immediate, the active mask
    // (§2.7 requires it full and panics otherwise at issue), the whole
    // unit-local `op` field (the routing set has one member) and the operand
    // lanes above lane 0 (§2.7 reads register operands from lane 0 only).
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.rd, dp_bundle_q.has_rd,
                             dp_bundle_q.imm, dp_bundle_q.active_mask,
                             dp_bundle_q.op,
                             dp_op_a_q[dispatch_pkg::OPERAND_W-1:WORD_W],
                             dp_op_b_q[dispatch_pkg::OPERAND_W-1:WORD_W]};

endmodule
