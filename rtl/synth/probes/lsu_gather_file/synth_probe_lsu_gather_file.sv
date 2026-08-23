// synth_probe_lsu_gather_file — standalone fit-assertion top for the LOAD
// GATHER BUFFER FILE at its shipped shape: NUM_WARPS 8 warps x ENTRIES 4
// buffers = 32 rows, LANES 32 lanes of WORD_W 32 bits, CLIENT_TAG_W 16 (whose
// low 5 bits carry {entry, warp}). One `prim_ram_sdp_be` of 32 rows x 1,024
// bits at OUTPUT_REG 1 holds the values; the control state (busy, dest,
// expected mask, slot valids) is fabric flops, four sets per warp.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE, as the budget row. **M10K == 32 STILL**, and the depth is
//      the question this round adds: the rows went 8 -> 32 while the width did
//      not move, and the byte-enabled packing rule prices WIDTH, so the
//      expectation is that four times the depth is free (32 rows sit far inside
//      the 256 a x32 slice holds). A count above 32 refutes that and is a
//      finding to bring back, not to absorb. The width derivation is
//      unchanged and is
//      the whole point of the assertion rather than a formality — the plan's
//      geometry estimate for this structure was 26, and 26 is the arithmetic of
//      a packing this wrapper cannot reach. `prim_ram_sdp_be` PINS byte size 8
//      (its artifact 4, AMBIGUITY 1), and its WIDTH CONSTRAINT clause states
//      the consequence outright: x40 and x20 are legal M10K simple-dual-port
//      widths but are not multiples of 8, so the parity-carrying wide modes are
//      unreachable through this wrapper BY CONSTRUCTION — "a byte-enabled
//      structure pays for its masking in usable block width". The widest legal
//      byte-enabled slice is therefore x32, and 1,024 / 32 = 32 blocks exactly,
//      each holding 8 x 32 = 256 of the block's 10,240 bits. Two harvested fits
//      already pin one block per x32 byte-enabled slice at both output-register
//      settings: P16 (`rtl-ram-be`, 256x32 OUTPUT_REG 1) at 1 M10K, and P18
//      (`rtl-l1-data-array`, 32 instances of 256x32 at OUTPUT_REG 0) at 32 M10K
//      exact. expected.json spells out which deviating count means which
//      packing, so a miss is diagnosable on sight.
//
//   2. THE VALUES MUST NOT BE IN FABRIC. This is the ONE thing the RAM exists
//      to prevent: 32 rows x 1,024 bits is 32,768 flops, several ALM budget
//      rows spent on a structure written at most once per cycle and read at
//      most once per load. The register count is the tell and it is unmissable
//      — see expected.json for the control-only composition it must match.
//
//   3. THE TIMING, as a **gate** — `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint, the zero-floor form. The exposed cones are the
//      FILL path (a 32-bit OR and a 32-bit equality per ROW, captured under the
//      fill's decoded one-hot — the remedy that keeps a 32:1 select out of the
//      `complete_q` cone), the 32-candidate round-robin pick in its own cycle,
//      and the 32:1 metadata mux behind the registered winner in the cycle
//      after it — plus, on the write side, the BEAT_LANES serve bits placed at
//      the beat's phase and widened into 128 byte enables, which is a decode
//      plus pure fan-out into the block's own write path. The two select-heavy
//      families each own a cycle by construction, so a failure would be a
//      placement finding about the 32-block read group or the widened compare
//      bank's fanout, not a depth one.
//
// `dsp` is asserted at 0: this unit contains no arithmetic wider than a
// WARP_W-bit pointer increment.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the standing probe rules.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a bare slice of a
//     shift register with ZERO logic between the flop and the pin, except the
//     one INTERFACE-LEGALITY gate below; the level inputs come off separate
//     taps so the groups assert independently of the fields they qualify.
//   - THE STIMULUS MUST BE DISTINCT BITS. The claim's warp index, the fill's
//     two tags, the claim's expected mask, the completion mask and the beat's
//     serve mask and phase each come from their OWN window: the completion test
//     is `slot_valid_q == expected_q`, so a shared driver between the two masks
//     would let the fitter fold the very comparator bank the timing question is
//     about; a shared driver between the claim and fill indices would collapse
//     the two one-hot decoders into one; and a serve mask or phase shared with
//     anything else would collapse the byte-enable placement. The beat's value
//     payload is its own register.
//   - `wbr_accept` IS GATED BY `wbr_valid_q` — an accept while the request is
//     down is ILLEGAL by contract, and the probe honors the obligation exactly
//     as the writeback arbiter must (the `fifo_ram` probe's precedent).
//   - EVERY DUT OUTPUT IS A FLOP OUTPUT, including `wbr_data_q`, which IS the
//     wrapper's own output register rather than a copy of it, and the §5.2.1
//     `x0`-drop pulse `gxd_*_q`. So the fold hangs off them directly with no
//     capture rank, and the measured read path terminates where it terminates
//     in the SM: at the M10K's output register.
//   - THE OUTPUT FOLD IS PIPELINED, in eight partials plus one combine. The
//     folded width is ~1.1 K bits and a single-stage XOR would BE the worst
//     path (the P9 lesson, re-learned at P20).
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_lsu_gather_file (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES        = 32;
    localparam int unsigned WORD_W       = 32;
    localparam int unsigned BEAT_LANES   = 8;
    localparam int unsigned CLIENT_TAG_W = 16;
    localparam int unsigned DEST_W       = 5;

    localparam int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS;   // 8
    localparam int unsigned WARP_W       = lsu_pkg::WARP_W;      // 3
    localparam int unsigned ENTRIES      = 4;
    localparam int unsigned ENTRY_W      = $clog2(ENTRIES);      // 2
    localparam int unsigned ROWS         = NUM_WARPS * ENTRIES;  // 32
    localparam int unsigned VAL_W        = LANES * WORD_W;       // 1024
    localparam int unsigned BEATS        = LANES / BEAT_LANES;   // 4
    localparam int unsigned BEAT_W       = BEAT_LANES * WORD_W;  // 256

    // ---- narrow stimulus ----------------------------------------------------
    // Field placement. The masks, the warp indices, the beat's serve mask and
    // its phase are the fields whose independence is load-bearing (see the
    // header), so each has its own window and none of them overlaps.
    localparam int unsigned F_CWARP = 0;
    localparam int unsigned F_CENT  = F_CWARP + WARP_W;         // 3
    localparam int unsigned F_CDEST = F_CENT  + ENTRY_W;        // 5
    localparam int unsigned F_CMASK = F_CDEST + DEST_W;         // 10
    localparam int unsigned F_WMASK = F_CMASK + LANES;          // 42
    localparam int unsigned F_WTAG  = F_WMASK + LANES;          // 74
    localparam int unsigned F_BSRV  = F_WTAG  + CLIENT_TAG_W;   // 90
    localparam int unsigned F_BPH   = F_BSRV  + BEAT_LANES;     // 98
    localparam int unsigned F_BTAG  = F_BPH   + BEATS;          // 102
    localparam int unsigned CTRL_W  = F_BTAG  + CLIENT_TAG_W;   // 118

    logic [CTRL_W-1:0] ctrl_q;

    // The level inputs, each off its own tap of the control register so the
    // groups assert independently of the fields they qualify.
    logic gcl_v_q;
    logic wb_v_q;
    logic wbb_v_q;
    logic wbb_last_q;
    logic acc_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q     <= '0;
            gcl_v_q    <= 1'b0;
            wb_v_q     <= 1'b0;
            wbb_v_q    <= 1'b0;
            wbb_last_q <= 1'b0;
            acc_q      <= 1'b0;
        end else begin
            ctrl_q     <= {ctrl_q[CTRL_W-2:0], din};
            gcl_v_q    <= ctrl_q[1]  ^ din;
            wb_v_q     <= ctrl_q[5]  ^ din;
            wbb_v_q    <= ctrl_q[7]  ^ din;
            wbb_last_q <= ctrl_q[11] ^ din;
            acc_q      <= ctrl_q[9]  ^ din;
        end
    end

    // ---- wide stimulus ------------------------------------------------------
    // The beat payload, on its own register: it is the RAM's write data and
    // shares no bits with the byte-enable source.
    logic [BEAT_W-1:0] val_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            val_q <= '0;
        end else begin
            val_q <= {val_q[BEAT_W-2:0], ctrl_q[3]};
        end
    end

    // ---- DUT ----------------------------------------------------------------
    logic [ROWS-1:0]      gb_busy_q;
    logic                 wbr_valid_q;
    logic [WARP_W-1:0]    wbr_warp_q;
    logic [DEST_W-1:0]    wbr_dest_q;
    logic [LANES-1:0]     wbr_mask_q;
    logic [VAL_W-1:0]     wbr_data_q;
    logic                 gxd_valid_q;
    logic [WARP_W-1:0]    gxd_warp_q;

    // INTERFACE LEGALITY: an accept while `!wbr_valid_q` is illegal, and the
    // obligation is the arbiter's — honored here as a real one must.
    logic wbr_accept;
    assign wbr_accept = acc_q && wbr_valid_q;

    lsu_gather_file #(
        .LANES       (LANES),
        .WORD_W      (WORD_W),
        .BEAT_LANES  (BEAT_LANES),
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W),
        .ENTRIES     (ENTRIES),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_gather (
        .clk        (clk),
        .rst_n      (rst_n),
        .gcl_valid_q(gcl_v_q),
        .gcl_warp_q (ctrl_q[F_CWARP +: WARP_W]),
        .gcl_entry_q(ctrl_q[F_CENT  +: ENTRY_W]),
        .gcl_dest_q (ctrl_q[F_CDEST +: DEST_W]),
        .gcl_mask_q (ctrl_q[F_CMASK +: LANES]),
        .gb_busy_q  (gb_busy_q),
        .wb_valid_q (wb_v_q),
        .wb_mask_q  (ctrl_q[F_WMASK +: LANES]),
        .wb_tag_q   (ctrl_q[F_WTAG  +: CLIENT_TAG_W]),
        .wbb_valid_q(wbb_v_q),
        .wbb_data_q (val_q),
        .wbb_srv_q  (ctrl_q[F_BSRV +: BEAT_LANES]),
        .wbb_ph_oh_q(ctrl_q[F_BPH  +: BEATS]),
        .wbb_last_q (wbb_last_q),
        .wbb_tag_q  (ctrl_q[F_BTAG +: CLIENT_TAG_W]),
        .wbr_valid_q(wbr_valid_q),
        .wbr_warp_q (wbr_warp_q),
        .wbr_dest_q (wbr_dest_q),
        .wbr_mask_q (wbr_mask_q),
        .wbr_data_q (wbr_data_q),
        .wbr_accept (wbr_accept),
        .gxd_valid_q(gxd_valid_q),
        .gxd_warp_q (gxd_warp_q)
    );

    // ---- output fold --------------------------------------------------------
    // All flop outputs, `wbr_data_q` included — it is the M10K's own output
    // register, so folding it directly is what keeps the measured read path the
    // real one.
    localparam int unsigned FOLD_SRC_W  = ROWS
                                          + 1 + WARP_W + DEST_W + LANES
                                          + VAL_W
                                          + 1 + WARP_W;
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (FOLD_SRC_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - FOLD_SRC_W){1'b0}},
                       gb_busy_q,
                       wbr_valid_q, wbr_warp_q, wbr_dest_q, wbr_mask_q,
                       wbr_data_q,
                       gxd_valid_q, gxd_warp_q};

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
