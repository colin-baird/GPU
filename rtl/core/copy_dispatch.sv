// copy_dispatch — the COPY dispatch shim: adapts the broadcast dispatch face to
// `copy_engine`'s descriptor accept face and holds the per-warp copy shape register file that
// CPSHAPE writes and CPASYNC snapshots.
//
// Spec: §2.7 (lane-0 operands), §2.7.1 (shape register, program order, reset), §2.7.2
//   (legality, checked at issue), §4.4 / §4.5 (dispatch face, pull model), §4.6.2, §4.7.
// Sim mirror: `CopyEngine::accept(const DispatchInput&)` (sim/src/timing/copy_engine.cpp),
//   which receives the descriptor already resolved by the functional model; the sim has no
//   timing-side shape register.
//
// Ports:
//   dp_*         REGISTERED forward from `opcol` / `gprf_file`; held through a stall by them.
//   cps_valid_q  REGISTERED forward CPSHAPE marker from `warp_scheduler`'s issue face,
//                one rank ahead of the dispatch face; this shim delays it.
//   lch_valid    REGISTERED forward kernel-launch pulse; clears every warp's shape.
//   acc_*        forward to `copy_engine`: a combinational assembly of registered state,
//                captured by the engine's FIFO push; never valid while that FIFO is full.
//   wb_stall_q   REGISTERED backward from `wb_arbiter`; high = this cycle is frozen.
//
// Parameters: NUM_WARPS must equal 2**dispatch_pkg::WARP_W (guarded).
//
// Invariants:
//   1. The shim adds no cycle: the descriptor is assembled combinationally from the face.
//   2. CPSHAPE is identified by the marker, not by decode: it dispatches as a no-`rd` ALU op.
//   3. The marker delay is one `pipe_delay` stage on `!wb_stall_q`: `cps_valid_q` and
//      `is_bundle_q` register on the same edge, and `opcol` is one rank.
//   4. Each presentation applies once, on the last cycle of its hold (`!wb_stall_q`), the
//      cycle the sim's frozen `commit()` also consumes on.
//   5. Shapes are stored verbatim from lane 0 ({mode[31:28], R[27:16], L[15:0]}) and sliced
//      at the snapshot, matching `copy_shape_packed` and `GPU_CP_SHAPE_PACK`.
//   6. Reset and every launch clear the file, so a CPASYNC with no CPSHAPE sees R = L = 0
//      and fails §2.7.2 legality at issue.
//   7. A warp's CPSHAPE lands before its next CPASYNC reads the file: one bundle stands on
//      the face per cycle, and the snapshot goes into the engine's FIFO entry.
//   8. Legality is not checked here: §2.7.2 faults it at issue (PANIC_COPY_DESC).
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
    // `warp_scheduler`'s CPSHAPE marker, undelayed: one rank ahead of the
    // dispatch face.
    input  logic                               cps_valid_q,

    // ---- launch face in (REGISTERED forward, §6.2/§2.7.1) -----------------
    // The kernel-launch pulse; clears every warp's shape entry (§2.7.1).
    input  logic                               lch_valid,

    // ---- descriptor accept face out (`copy_engine`'s `acc_*`, pin for pin) -
    // Combinational off registered state. Never valid while the engine's
    // FIFO is full (§4.3's occupancy gate).
    output logic                               acc_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]    acc_warp_q,
    output logic [31:0]                        acc_g_q,     // source base
    output logic [31:0]                        acc_d_q,     // dest base
    output logic [31:0]                        acc_s_q,     // row stride
    output logic [15:0]                        acc_l_q,     // row bytes
    output logic [11:0]                        acc_r_q,     // rows
    output logic [3:0]                         acc_mode_q,  // 0 LINEAR, 1 TILE

    // ---- backward control in (REGISTERED backward, §4.7) ------------------
    // `wb_arbiter`'s registered stall; high = this cycle is frozen. Gates both
    // effects and enables the marker delay.
    input  logic                               wb_stall_q
);

    // Geometry aliases (no import — the frontend-intersection subset).
    localparam int unsigned WORD_W = dispatch_pkg::WORD_W;

    // §2.7.1's packed-shape field positions (also `isa::COPY_SHAPE_*` and
    // kernel_cc's GPU_CP_SHAPE_PACK).
    localparam int unsigned SHP_L_LSB    = 0;
    localparam int unsigned SHP_L_W      = 16;
    localparam int unsigned SHP_R_LSB    = 16;
    localparam int unsigned SHP_R_W      = 12;
    localparam int unsigned SHP_MODE_LSB = 28;
    localparam int unsigned SHP_MODE_W   = 4;

    // ---- elaboration guard --------------------------------------------------
    localparam int BAD_SHAPE_W = ((SHP_MODE_LSB + SHP_MODE_W) != WORD_W)
                                 ? 1 : 0;
    // The file is indexed by the bundle's WARP_W-bit warp field.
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
    // `dp_valid_q` is implied by the marker; conjoined so a stale marker
    // cannot write the file.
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

    // Unread: the PC, the GPRF read addresses, `rd`/`has_rd` (no register
    // written), the reserved-zero immediate, the active mask (full, checked at
    // issue, §2.7), the `op` field (one member, CPASYNC) and lanes above 0.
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
