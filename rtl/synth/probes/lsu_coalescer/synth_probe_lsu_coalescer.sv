// synth_probe_lsu_coalescer — standalone fit-assertion top for the COALESCING
// UNIT at its shipped shape: LANES 32, BEAT_LANES 8 (so BEATS 4), WORD_W 32,
// ADDR_W 32, LINE_BYTES 128 (OFF_W 7, LINE_ADDR_W 25), NUM_WARPS 8, ENTRIES 4
// (so a 32-bit busy vector and a 2-bit entry field in the tag), CLIENT_TAG_W
// 16. Every sibling — the address FIFO's two heads, the gather file's busy
// vector, the cache's client face — is replaced by registered stimulus.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Two things, and the second is the reason
// the probe is worth running before the composition.
//
//   1. THE STORAGE, as a rule-2 assertion in BOTH directions. **MLAB == 13**,
//      **M10K == 0** and **DSP == 0**. The unit instantiates exactly one
//      module — a `prim_ram_mlab` of SLOTS*BEATS = 8 rows x BEAT_LANES*WORD_W =
//      256 bits for the store words, ceil(256/20) = 13 blocks — and every other
//      state element in it is DELIBERATELY fabric. So the equality is the
//      asked-for storage, exactly, and both a surplus and a shortfall are
//      findings; see expected.json for the tell-apart register movements.
//
//        THE WORKING REGISTER, `lane_addr_q`: an unpacked array of SLOTS x 32
//        x 32 = 2,048 bits, written under a VARIABLE INDEX
//        (`lane_addr_q[slot][beat_cnt_q * BEAT_LANES + j]`). That write pattern
//        is exactly the P13 verdict-sidecar failure class, where Quartus
//        inferred a block RAM behind the design's back and the cone that was
//        supposed to terminate in placeable flops terminated at RAM data-in
//        registers instead. What should keep it in fabric here is the READ
//        pattern rather than the write one: all 32 lanes of a slot are read
//        combinationally EVERY cycle by the election (the line-column AND-OR
//        and the 32 parallel compares), and no memory has such a port. The
//        assertion is the check, not the argument — and an escape shows up as a
//        SURPLUS over 13 MLABs, or on `m10k`, rather than as a shortfall.
//
//        THE STORE WORDS ARE NOT IN THAT REGISTER. They live in the wrapper
//        instance above and reach the client face one eight-lane beat per cycle
//        on `cmd_wbeat_q`, an asynchronous LUTRAM read of the registered
//        address {slot, beat pointer}. That read leg — LUTRAM out, across the
//        module boundary, into the cache's record row — is a pin this harness
//        must terminate in a flop rather than in a fold tree (below), because
//        it is the new longest data leg the reshape creates.
//
//        THE PRESENTATION FACE, `cmd_off_q`: 224 bits of the cache's client
//        slot. These are PURE BIT-SLICES of the working register and have no
//        flops of their own by design, so they are not an independent
//        inference risk; they are the second symptom of the first. A block
//        inferred for the working register takes this face behind a RAM read
//        port with it, and the unit stops being able to drive it at all. The
//        only presentation state that IS flopped is the elected group itself
//        (`cmd_line_addr_q` 25 + `cmd_mask_q` 32 + the latched meta), and it is
//        far too narrow to interest the fitter.
//
//   2. THE TIMING, as a **gate** — `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint, the zero-floor form. THE INTERESTING CONE IS
//      PRE-REGISTERED, because the unit was written with its remedy already
//      sketched: the ELECT path is a priority encode over 32 residual bits ->
//      a leader line-address select (LINE_ADDR_W one-bit AND-OR reductions
//      over the address columns, not a 25-bit 32:1 mux) -> 32 parallel 25-bit
//      equality compares -> a mask AND, all in ONE cycle, terminating in the
//      presentation registers. Worse, the retire is folded into its front
//      (`elect_mask = residual_q & ~cmd_mask_q`) so a group can be elected on
//      the outcome edge with no dead cycle between two line requests.
//
//      IF THAT FAILS, the remedy is the one the module header names: a
//      REGISTERED-LEADER split, an ELECT cycle registering
//      `{leader_oh, leader_line}` and a MATCH cycle registering the
//      presentation. It costs one cycle per line request, which hides under the
//      cache's own ~6-cycle client acceptance cadence (divergence K4, already
//      in the ledger as conditional), and it is deliberately local — the
//      election is a self-contained combinational block reading `elect_mask`
//      and the working register, so the only edge that moves is the
//      presentation load and the FSM does not reshape.
//
//      A TIMING FAILURE HERE IS A FINDING TO BRING BACK WITH THE FAILING CONE
//      NAMED, NOT A CAMPAIGN. One pre-sketched, schedule-cheap remedy exists;
//      if the fit rejects the one-cycle form the answer is to land it, not to
//      iterate the datapath.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the standing probe rules (the P22 `lsu_l1` pattern).
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a bare slice of a
//     shift register with ZERO logic between the flop and the pin; the level
//     inputs come off separate taps so the groups assert independently of the
//     fields they qualify. `cmd_stall`, `cmd_dtake`, `cmd_done_q` and
//     `cmd_retry_q` are stimulus bits and toggle with everything else, so there
//     is no stall storm to build. `cmd_dtake` is the cache's payload-consume
//     pulse, and driving it from its own tap is what exercises the beat walk:
//     the read pointer moves off it, so a tied-low dtake would leave the LUTRAM
//     read address constant and delete the walk's decode from the measurement.
//   - THE STIMULUS MUST BE DISTINCT BITS, and here it is load-bearing twice.
//     The beat payload is one 512-bit shift register, so the four beats written
//     into the working register are four different shift states and every one
//     of the 32 lanes holds a distinct 32-bit address — which is what keeps the
//     32 equality comparators and the 25 AND-OR column reductions from
//     collapsing. The meta mask comes off a separate window from the beat data
//     so the residual and the addresses share no driver.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS. `bh_pop` and
//     `mh_pop` leave this unit combinationally and land in the FIFO's flops in
//     the real design, so they are captured that way here and the fold hangs
//     off the CAPTURE, never off the path. `cmd_wbeat_q` is captured the same
//     way and for a stronger reason: it is an asynchronous LUTRAM read that the
//     cache latches in its own record row, so a 256-bit zero-logic capture is
//     BOTH the faithful consumer shape and the only way the read leg is
//     measured as a path instead of disappearing into a fold tree. Everything
//     else the unit exposes is a flop output (or a pure slice of one) and folds
//     directly, which is what keeps the measured election path the one that
//     TERMINATES in the presentation registers.
//   - THE OUTPUT FOLD IS PIPELINED, in eight partials plus one combine. The
//     folded width is ~0.6 K bits and a single-stage XOR would BE the worst
//     path (the P9 lesson, re-learned at P20).
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_lsu_coalescer (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES        = 32;
    localparam int unsigned BEAT_LANES   = 8;
    localparam int unsigned WORD_W       = 32;
    localparam int unsigned CLIENT_TAG_W = 16;
    localparam int unsigned DEST_W       = 5;

    localparam int unsigned ADDR_W       = lsu_pkg::ADDR_W;         // 32
    localparam int unsigned LINE_BYTES   = lsu_pkg::LINE_BYTES;     // 128
    localparam int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS;      // 8
    localparam int unsigned WARP_W       = lsu_pkg::WARP_W;         // 3
    localparam int unsigned ENTRIES      = 4;
    localparam int unsigned ENTRY_W      = $clog2(ENTRIES);         // 2
    localparam int unsigned BUSY_W       = NUM_WARPS * ENTRIES;     // 32

    localparam int unsigned OFF_W        = $clog2(LINE_BYTES);      // 7
    localparam int unsigned LINE_ADDR_W  = ADDR_W - OFF_W;          // 25
    localparam int unsigned BEAT_W       = BEAT_LANES * (ADDR_W + WORD_W);
                                                                    // 512
    localparam int unsigned OFFV_W       = LANES * OFF_W;           // 224
    localparam int unsigned WBEAT_W      = BEAT_LANES * WORD_W;     // 256

    // ---- narrow stimulus ----------------------------------------------------
    // Field placement. Every field comes from its OWN window so no comparator
    // or decoder inside the DUT collapses to a constant and no two of them
    // share a driver.
    localparam int unsigned F_WARP = 0;
    localparam int unsigned F_DEST = F_WARP + WARP_W;      // 3
    localparam int unsigned F_SIZE = F_DEST + DEST_W;      // 8
    localparam int unsigned F_MASK = F_SIZE + 2;           // 10
    localparam int unsigned F_BUSY = F_MASK + LANES;       // 42
    localparam int unsigned F_RSN  = F_BUSY + BUSY_W;      // 74
    localparam int unsigned CTRL_W = F_RSN  + 2;           // 76

    // dont_merge: the control taps drive the DUT's start-gate and state cones,
    // and without it the fitter merges equivalent shift bits of this register
    // into `beat_q`, whose 512-bit data fanout then owns the merged flop's
    // placement — the measured launch is harness geometry, not the DUT cone.
    // Composed reality keeps these launches separate (the addr FIFO's meta
    // sideband flops are not the beat RAM), so the merge is a measurement
    // artifact and suppressing it is what makes the probe faithful.
    (* dont_merge *) logic [CTRL_W-1:0] ctrl_q;

    // The level inputs, each off its own tap of the control register so the
    // groups assert independently of the fields they qualify.
    logic mh_v_q;
    logic mh_st_q;
    logic mh_sg_q;
    logic bh_v_q;
    logic stall_q;
    logic dtake_q;
    logic done_q;
    logic retry_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q  <= '0;
            mh_v_q  <= 1'b0;
            mh_st_q <= 1'b0;
            mh_sg_q <= 1'b0;
            bh_v_q  <= 1'b0;
            stall_q <= 1'b0;
            dtake_q <= 1'b0;
            done_q  <= 1'b0;
            retry_q <= 1'b0;
        end else begin
            ctrl_q  <= {ctrl_q[CTRL_W-2:0], din};
            mh_v_q  <= ctrl_q[1]  ^ din;
            mh_st_q <= ctrl_q[5];
            mh_sg_q <= ctrl_q[9];
            bh_v_q  <= ctrl_q[13] ^ din;
            stall_q <= ctrl_q[17] ^ din;
            done_q  <= ctrl_q[21] ^ din;
            retry_q <= ctrl_q[25] ^ din;
            // The payload-consume pulse, on its OWN tap. No `dont_merge` is
            // needed on it: like every other level tap here it is an XOR of two
            // different delays of `din`, so it is not equivalent to any bit of
            // either shift register and there is nothing for the fitter to
            // merge it into. The two registers below carry the attribute
            // because THEY are the equivalent-shift-bit pair.
            dtake_q <= ctrl_q[29] ^ din;
        end
    end

    // ---- wide stimulus ------------------------------------------------------
    // The beat payload, on its own register so the four beats latched into the
    // working register are four distinct shift states: all 32 lane addresses
    // differ, which is what prices the 32 comparators and the 25 column
    // reductions instead of letting the fitter share them.
    // dont_merge: the pair of this attribute on `ctrl_q` — either register
    // left mergeable lets the fitter collapse equivalent shift bits across
    // the two and re-create the shared launch node.
    (* dont_merge *) logic [BEAT_W-1:0] beat_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            beat_q <= '0;
        end else begin
            beat_q <= {beat_q[BEAT_W-2:0], ctrl_q[3]};
        end
    end

    // ---- DUT ----------------------------------------------------------------
    logic                   bh_pop;
    logic                   mh_pop;
    logic                   gcl_valid_q;
    logic [WARP_W-1:0]      gcl_warp_q;
    logic [ENTRY_W-1:0]     gcl_entry_q;
    logic [DEST_W-1:0]      gcl_dest_q;
    logic [LANES-1:0]       gcl_mask_q;
    logic                   cmd_valid_q;
    logic                   cmd_is_store_q;
    logic [LINE_ADDR_W-1:0] cmd_line_addr_q;
    logic [LINE_ADDR_W-1:0] cmd_line_addr_lo_q;
    logic [LINE_ADDR_W-1:0] cmd_line_addr_hi_q;
    logic                   cmd_line_sel_q;
    logic [1:0]             cmd_size_q;
    logic                   cmd_signed_q;
    logic [LANES-1:0]       cmd_mask_q;
    logic [OFFV_W-1:0]      cmd_off_q;
    logic [WBEAT_W-1:0]     cmd_wbeat_q;
    logic [CLIENT_TAG_W-1:0] cmd_tag_q;
    logic                   eret_valid_q;
    logic [WARP_W-1:0]      eret_warp_q;
    logic                   idle_q;

    lsu_coalescer #(
        .LANES       (LANES),
        .BEAT_LANES  (BEAT_LANES),
        .WORD_W      (WORD_W),
        .ADDR_W      (ADDR_W),
        .LINE_BYTES  (LINE_BYTES),
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W),
        .ENTRIES     (ENTRIES),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_coal (
        .clk            (clk),
        .rst_n          (rst_n),
        .mh_valid_q     (mh_v_q),
        .mh_warp_q      (ctrl_q[F_WARP +: WARP_W]),
        .mh_dest_q      (ctrl_q[F_DEST +: DEST_W]),
        .mh_is_store_q  (mh_st_q),
        .mh_size_q      (ctrl_q[F_SIZE +: 2]),
        .mh_signed_q    (mh_sg_q),
        .mh_mask_q      (ctrl_q[F_MASK +: LANES]),
        .bh_valid_q     (bh_v_q),
        .bh_data_q      (beat_q),
        .bh_pop         (bh_pop),
        .mh_pop         (mh_pop),
        .gcl_valid_q    (gcl_valid_q),
        .gcl_warp_q     (gcl_warp_q),
        .gcl_entry_q    (gcl_entry_q),
        .gcl_dest_q     (gcl_dest_q),
        .gcl_mask_q     (gcl_mask_q),
        .gb_busy_q      (ctrl_q[F_BUSY +: BUSY_W]),
        .cmd_valid_q    (cmd_valid_q),
        .cmd_is_store_q (cmd_is_store_q),
        .cmd_line_addr_q(cmd_line_addr_q),
        .cmd_line_addr_lo_q(cmd_line_addr_lo_q),
        .cmd_line_addr_hi_q(cmd_line_addr_hi_q),
        .cmd_line_sel_q (cmd_line_sel_q),
        .cmd_size_q     (cmd_size_q),
        .cmd_signed_q   (cmd_signed_q),
        .cmd_mask_q     (cmd_mask_q),
        .cmd_off_q      (cmd_off_q),
        .cmd_tag_q      (cmd_tag_q),
        .cmd_wbeat_q    (cmd_wbeat_q),
        .cmd_stall      (stall_q),
        .cmd_dtake      (dtake_q),
        .cmd_done_q     (done_q),
        .cmd_retry_q    (retry_q),
        .cmd_reason_q   (ctrl_q[F_RSN +: 2]),
        .eret_valid_q   (eret_valid_q),
        .eret_warp_q    (eret_warp_q),
        .idle_q         (idle_q)
    );

    // ---- output capture + fold ----------------------------------------------
    // Stage 1: zero-logic capture of the COMBINATIONAL outputs — the two pops,
    // which land in the address FIFO's flops in the real design, and the
    // payload beat, which the cache latches in its record row. Everything else
    // is a flop output or a pure slice of one and folds directly.
    logic [1:0]         cap_pop_q;
    logic [WBEAT_W-1:0] cap_wbeat_q;

    localparam int unsigned FOLD_SRC_W  = 2                            // pops
                                          + WBEAT_W                    // beat
                                          + 1 + WARP_W + ENTRY_W
                                          + DEST_W + LANES           // claim
                                          + 1 + 1 + LINE_ADDR_W + 2 + 1
                                          + 2 * LINE_ADDR_W + 1         // the unmuxed pair + seat
                                          + LANES + OFFV_W
                                          + CLIENT_TAG_W               // slot
                                          + 1 + WARP_W                 // store retire
                                          + 1;                         // idle
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (FOLD_SRC_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - FOLD_SRC_W){1'b0}},
                       cap_pop_q, cap_wbeat_q,
                       gcl_valid_q, gcl_warp_q, gcl_entry_q, gcl_dest_q,
                       gcl_mask_q,
                       cmd_valid_q, cmd_is_store_q, cmd_line_addr_q,
                       cmd_line_addr_lo_q, cmd_line_addr_hi_q, cmd_line_sel_q,
                       cmd_size_q, cmd_signed_q, cmd_mask_q,
                       cmd_off_q, cmd_tag_q,
                       eret_valid_q, eret_warp_q,
                       idle_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_pop_q   <= '0;
            cap_wbeat_q <= '0;
            fold_p_q    <= '0;
            fold_q      <= 1'b0;
        end else begin
            cap_pop_q   <= {bh_pop, mh_pop};
            cap_wbeat_q <= cmd_wbeat_q;
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
