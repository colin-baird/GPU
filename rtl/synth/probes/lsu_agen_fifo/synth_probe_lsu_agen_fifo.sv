// synth_probe_lsu_agen_fifo — standalone fit-assertion top for the ADDRESS
// GENERATION FRONT END as a PAIR: `lsu_agen` wired to `lsu_addr_fifo` at the
// global push face, at the shipped shape (LANES 32, BEAT_LANES 8 so BEATS 4,
// WORD_W 32, DEST_W 5, WARP_W 3, ENTRIES 4 — a 512-bit beat record and a
// 44-bit meta record).
//
// The two units are measured TOGETHER rather than separately because the edge
// between them is the only interesting one either of them has. `lsu_agen`'s
// entry gate reads the FIFO's `entry_free_q` before it starts a walk, and the
// FIFO's entry accounting counts from the first beat push of that walk: cut
// the pair apart and both halves of that loop become registered stimulus, so
// neither the gate's cone nor the accounting's is priced. Everything else here
// is a datapath the two share — one 512-bit record register driving the FIFO's
// push port with no serializer between them.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Four things.
//
//   1. THE STORAGE, as a rule-2 assertion. **M10K == 13.** The beat queue is a
//      `fifo_ram` of ENTRIES*BEATS = 16 rows x BEAT_REC_W = 512 bits, so the
//      backing `prim_ram_sdp` is 16 x 512 (8,192 bits). 512 bits exceeds the
//      M10K's widest simple-dual-port mode (x40) 12.8-fold, so the fitter must
//      width-slice into ceil(512/40) = 13 blocks, each holding 16 x 40 = 640 of
//      the block's 10,240 bits. The rule is fit-confirmed at THIS EXACT DEPTH
//      by P21 (`rtl-l1-fill-skid`), where 16 x 260 measured ceil(260/40) = 7
//      blocks / 4,160 memory bits. The meta sideband is a `fifo_reg` (4 x 44 b
//      of flops by construction) and contributes nothing. See expected.json for
//      what each alternative count would mean.
//
//   2. THE ADDER BANK MUST BE CARRY CHAINS, NOT DSPs. **DSP == 0.** The bank is
//      BEAT_LANES = 8 parallel 32-bit adds of `op_imm_q` onto a base slice.
//      Cyclone V variable-precision DSP blocks can absorb adders, and the tree
//      has exactly 112 of them all budgeted to the tensor array — one spent
//      here is a real finding, not a rounding error.
//
//   3. THE TIMING, as a **gate** — `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint, the zero-floor form. Eight 32-bit adders behind a
//      4:1 beat mux, plus FIFO control: nothing here is a wide permutation or
//      a deep verdict, so no negative floor is justified.
//
//   4. THE FLOP COMPOSITION, as the check on the thing `lsu_agen` was shaped to
//      avoid: it holds NO copy of the operand vectors (2 x 1,024 bits stay
//      upstream, read a slice per beat). See expected.json for the arithmetic
//      and for the excess that would name the copy.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the standing probe rules (P9/P14/P18/P19/P20/P22 lessons).
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a bare slice of a
//     shift register with ZERO logic between the flop and the pin, except the
//     three INTERFACE-LEGALITY gates below; the level inputs come off separate
//     taps so the groups assert independently of the fields they qualify.
//   - THE STIMULUS MUST BE DISTINCT BITS, and here that is load-bearing: the
//     beat mux is a 4:1 select over two 1,024-bit vectors and the adder bank
//     sums one slice of it against a 32-bit immediate. A shared or replicated
//     source would let the fitter collapse the very mux and the very adders the
//     probe exists to price, so `op_base_q` and `op_stdata_q` come off TWO
//     independent 1,024-bit registers and the immediate off a third window.
//   - THE LEGALITY GATES ARE THE CONSUMER'S STRUCTURAL OBLIGATION, honored here
//     exactly as a real client must (the `fifo_ram` probe's precedent): a pop
//     is qualified by its head's valid, and the operation presentation by
//     `!busy_q` — `op_valid_q` is contractually a one-cycle presentation made
//     only while the unit is idle.
//   - THE GLOBAL PUSH FACE IS INTERNAL and so is `entry_free_q`: the pair's own
//     loop is what is being measured, so neither end is replaced by stimulus.
//     Only the SHARED face is stimulus-terminated (`s_entry_free_q` in, its two
//     push VALIDS folded). Its data pins are not folded and not connected: by
//     the AGEN's own design they are the SAME flops the global face drives, so
//     folding them a second time would XOR a value against itself and hand the
//     fitter permission to trim the record register outright.
//   - EVERY DUT OUTPUT IS REGISTERED HERE (the FIFO's heads are show-ahead
//     flops, the AGEN's status and valids are flops), so the fold hangs off
//     them directly with no capture rank: the measured paths TERMINATE in the
//     units' own registers, which is where they terminate in the SM.
//   - THE OUTPUT FOLD IS PIPELINED, in eight partials plus one combine. The
//     folded width is ~565 bits and a single-stage XOR would BE the worst path
//     (the P9 lesson, re-learned at P20).
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_lsu_agen_fifo (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES      = 32;
    localparam int unsigned BEAT_LANES = 8;
    localparam int unsigned WORD_W     = 32;
    localparam int unsigned DEST_W     = 5;
    localparam int unsigned ENTRIES    = 4;

    localparam int unsigned WARP_W     = lsu_pkg::WARP_W;             // 3

    localparam int unsigned BEAT_REC_W = 2 * BEAT_LANES * WORD_W;     // 512
    localparam int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W
                                         + WARP_W;                    // 44
    localparam int unsigned VEC_W      = LANES * WORD_W;              // 1024
    localparam int unsigned ECNT_W     = $clog2(ENTRIES + 1);         // 3

    // ---- narrow stimulus ----------------------------------------------------
    // Field placement. Every field comes from its OWN window so no comparator
    // or decoder inside either unit collapses to a constant and no two of them
    // share a driver.
    localparam int unsigned F_WARP = 0;
    localparam int unsigned F_DEST = F_WARP + WARP_W;    // 3
    localparam int unsigned F_SIZE = F_DEST + DEST_W;    // 8
    localparam int unsigned F_MASK = F_SIZE + 2;         // 10
    localparam int unsigned F_IMM  = F_MASK + LANES;     // 42
    localparam int unsigned CTRL_W = F_IMM  + WORD_W;    // 74

    logic [CTRL_W-1:0] ctrl_q;

    // The level inputs, each off its own tap of the control register so the
    // groups assert independently of the fields they qualify.
    logic op_v_q;
    logic op_st_q;
    logic op_sh_q;
    logic op_sg_q;
    logic sfree_q;
    logic bpop_q;
    logic mpop_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q  <= '0;
            op_v_q  <= 1'b0;
            op_st_q <= 1'b0;
            op_sh_q <= 1'b0;
            op_sg_q <= 1'b0;
            sfree_q <= 1'b0;
            bpop_q  <= 1'b0;
            mpop_q  <= 1'b0;
        end else begin
            ctrl_q  <= {ctrl_q[CTRL_W-2:0], din};
            op_v_q  <= ctrl_q[1]  ^ din;
            op_st_q <= ctrl_q[5];
            op_sh_q <= ctrl_q[9]  ^ din;
            op_sg_q <= ctrl_q[13];
            sfree_q <= ctrl_q[17] ^ din;
            bpop_q  <= ctrl_q[21] ^ din;
            mpop_q  <= ctrl_q[25] ^ din;
        end
    end

    // ---- wide stimulus ------------------------------------------------------
    // TWO independent 1,024-bit registers: the beat mux selects a slice of EACH
    // per beat and the adder bank sums one of them, so a shared source would
    // collapse the mux and let the fitter share adder logic between the halves.
    logic [VEC_W-1:0] base_q;
    logic [VEC_W-1:0] stdata_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            base_q   <= '0;
            stdata_q <= '0;
        end else begin
            base_q   <= {base_q[VEC_W-2:0],   din};
            stdata_q <= {stdata_q[VEC_W-2:0], ctrl_q[3]};
        end
    end

    // ---- the pair -----------------------------------------------------------
    logic                  busy_q;
    logic                  g_beat_push_q;
    logic [BEAT_REC_W-1:0] g_beat_data_q;
    logic                  g_meta_push_q;
    logic [META_W-1:0]     g_meta_data_q;
    logic                  s_beat_push_q;
    logic                  s_meta_push_q;

    logic                  entry_free_q;
    logic [ECNT_W-1:0]     entry_count_q;
    logic [ECNT_W:0]       meta_pushes_q;
    logic                  mh_valid_q;
    logic [WARP_W-1:0]     mh_warp_q;
    logic [DEST_W-1:0]     mh_dest_q;
    logic                  mh_is_store_q;
    logic [1:0]            mh_size_q;
    logic                  mh_signed_q;
    logic [LANES-1:0]      mh_mask_q;
    logic                  bh_valid_q;
    logic [BEAT_REC_W-1:0] bh_data_q;

    // INTERFACE LEGALITY, honored as a real client must (see the header):
    // `op_valid_q` is a one-cycle presentation made only while idle, and each
    // pop is illegal while its head is invalid.
    logic op_valid;
    logic bh_pop;
    logic mh_pop;

    assign op_valid = op_v_q && !busy_q;
    assign bh_pop   = bpop_q && bh_valid_q;
    assign mh_pop   = mpop_q && mh_valid_q;

    lsu_agen #(
        .LANES     (LANES),
        .BEAT_LANES(BEAT_LANES),
        .WORD_W    (WORD_W),
        .WARP_W    (WARP_W),
        .DEST_W    (DEST_W)
    ) u_agen (
        .clk           (clk),
        .rst_n         (rst_n),
        .op_valid_q    (op_valid),
        .op_warp_q     (ctrl_q[F_WARP +: WARP_W]),
        .op_dest_q     (ctrl_q[F_DEST +: DEST_W]),
        .op_is_store_q (op_st_q),
        .op_is_shared_q(op_sh_q),
        .op_size_q     (ctrl_q[F_SIZE +: 2]),
        .op_signed_q   (op_sg_q),
        .op_mask_q     (ctrl_q[F_MASK +: LANES]),
        .op_imm_q      (ctrl_q[F_IMM  +: WORD_W]),
        .op_base_q     (base_q),
        .op_stdata_q   (stdata_q),
        .busy_q        (busy_q),
        .g_beat_push_q (g_beat_push_q),
        .g_beat_data_q (g_beat_data_q),
        .g_meta_push_q (g_meta_push_q),
        .g_meta_data_q (g_meta_data_q),
        .g_entry_free_q(entry_free_q),
        .s_beat_push_q (s_beat_push_q),
        // PINCONNECTEMPTY waiver, and the reason it is a waiver rather than a
        // sink: the shared face's DATA pins are the SAME flops the global face
        // drives (the AGEN's one-record-two-faces design). Folding them a
        // second time would XOR the record against itself — licensing the
        // fitter to trim it — and an OR-reduction sink would bill ~100 ALUT of
        // pure harness against a measurement whose subject is the DUT. The
        // register is already observed through the FIFO, so leaving the
        // duplicate face open removes nothing from the fit.
        /* verilator lint_off PINCONNECTEMPTY */
        .s_beat_data_q (),
        .s_meta_push_q (s_meta_push_q),
        .s_meta_data_q (),
        /* verilator lint_on PINCONNECTEMPTY */
        .s_entry_free_q(sfree_q)
    );

    lsu_addr_fifo #(
        .LANES     (LANES),
        .BEAT_LANES(BEAT_LANES),
        .WORD_W    (WORD_W),
        .WARP_W    (WARP_W),
        .DEST_W    (DEST_W),
        .ENTRIES   (ENTRIES)
    ) u_fifo (
        .clk          (clk),
        .rst_n        (rst_n),
        .beat_push_q  (g_beat_push_q),
        .beat_data_q  (g_beat_data_q),
        .meta_push_q  (g_meta_push_q),
        .meta_data_q  (g_meta_data_q),
        .entry_free_q (entry_free_q),
        .entry_count_q(entry_count_q),
        .meta_pushes_q(meta_pushes_q),
        .mh_valid_q   (mh_valid_q),
        .mh_warp_q    (mh_warp_q),
        .mh_dest_q    (mh_dest_q),
        .mh_is_store_q(mh_is_store_q),
        .mh_size_q    (mh_size_q),
        .mh_signed_q  (mh_signed_q),
        .mh_mask_q    (mh_mask_q),
        .bh_valid_q   (bh_valid_q),
        .bh_data_q    (bh_data_q),
        .bh_pop       (bh_pop),
        .mh_pop       (mh_pop)
    );

    // ---- output fold --------------------------------------------------------
    // Everything folded here is a flop output of one of the two units, so the
    // fold's from-nodes are the registers the measured paths terminate in.
    localparam int unsigned FOLD_SRC_W  = 1                   // busy_q
                                          + 2                 // shared valids
                                          + 1 + ECNT_W        // occupancy
                                          + ECNT_W + 1        // push total
                                          + 1 + WARP_W + DEST_W
                                          + 1 + 2 + 1 + LANES // meta head
                                          + 1 + BEAT_REC_W;   // beat head
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (FOLD_SRC_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - FOLD_SRC_W){1'b0}},
                       busy_q, s_beat_push_q, s_meta_push_q,
                       entry_free_q, entry_count_q, meta_pushes_q,
                       mh_valid_q, mh_warp_q, mh_dest_q, mh_is_store_q,
                       mh_size_q, mh_signed_q, mh_mask_q,
                       bh_valid_q, bh_data_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_p_q <= '0;
            fold_q   <= 1'b0;
        end else begin
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
