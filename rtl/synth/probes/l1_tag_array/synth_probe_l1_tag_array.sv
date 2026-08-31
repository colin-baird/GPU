// synth_probe_l1_tag_array — standalone fit-assertion top for l1_tag_array at
// its default shape (spec §5.3: a 32-bit address space over 256 direct-mapped
// sets of 128 bytes, so an 8-bit set index and a 17-BIT TAG). The DUT
// instantiates one `prim_ram_sdp`; nothing else is below it, so this one fit
// is the whole unit.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Two things, and the first is the reason
// it exists at all.
//
//   1. THE STORAGE, as a rule-2 assertion. **M10K == 1** and DSP == 0. One
//      256 x 17 tag store is 4,352 bits — well inside a block's 10,240, and
//      inside its ×32 width at depth 256 ([H] Table 2-7) — so anything OTHER
//      than exactly one block is a finding:
//        - MORE than 1 means the store was width- or depth-split, or that a
//          FABRIC structure was inferred into RAM behind the design's back.
//          The candidate for the latter is the 256-bit VALID VECTOR, whose
//          per-set write is a variable-index assignment into a packed vector
//          — the shape that cost P13 its fit when the scratchpad's verdict
//          sidecar (an unpacked array with a variable index) was inferred
//          into a block. Here the vector's whole-vector synchronous reset is
//          what makes RAM inference impossible, since block RAM has no reset,
//          and this assertion is what proves that argument rather than
//          asserting it. Inferring it would ALSO defeat the structure's
//          entire purpose (see the unit header: bulk invalidation in one
//          cycle is why the valid bits are not in the RAM word).
//        - FEWER than 1 — the store in MLABs or fabric — would mean the
//          wrapper's `ramstyle` pin did not hold at this width, and the
//          budget row would need re-deriving.
//      The compare logic and the valid vector must stay fabric either way;
//      that is what the ALM/register measurements below check by size.
//
//   2. THE TIMING, as a **gate**. `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint. This unit is one RAM read, one 17-bit equality and
//      a handful of narrow control terms — the shallowest logic in the LSU
//      tree by a wide margin. If it cannot close 150 MHz STANDALONE that is a
//      finding to escalate (a bad `ramstyle` mapping, a fitter placement
//      pathology, or the 256:1 valid-vector read mux behaving unlike the
//      LUT tree it looks like), not a campaign to open: there is no cheaper
//      shape of this unit to retreat to.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14/P15/P18 lessons, applied from the start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a flop output:
//     the command and install fields are bare slices of one shift register,
//     with ZERO logic between the flop and the DUT pin. There is no
//     `cmd_stall` qualification on `cmd_valid` — and unlike `l1_data_array`,
//     that is CORRECT rather than a shortcut: presenting a command while
//     `cmd_stall` is high is a legal, expected event here (it is the refusal
//     the unit exists to arbitrate), and the DUT refuses it internally. A
//     qualification would only hide the comparator's real fan-out.
//   - THE STIMULUS MUST BE DISTINCT BITS. The set indices are what drive the
//     RAM's address port, the valid vector's write decoder and its read mux;
//     the tags are what drive the compare. A replicated or constant field
//     would collapse all three at once. Command and install fields are drawn
//     from DIFFERENT windows of the shift register so the two set indices are
//     independent and the refusal comparator is a real 8-bit equality rather
//     than a constant.
//   - THERE IS NO STALL STORM, and its absence is structural. `l1_tag_array`
//     has no `stall` / clock-enable port: it never stalls, so the CE-network
//     artifact that cost P10 its first pass cannot arise.
//   - THE DUT'S ONE COMBINATIONAL OUTPUT GETS A ZERO-LOGIC CAPTURE FLOP.
//     `cmd_stall` terminates in one register, which is its real consumer
//     shape (the cache controller's command-hold term), and that keeps it
//     register-terminated for STA without hanging a fold tree off it.
//   - THE OUTPUT FOLD IS ONE NARROW STAGE. The response port is 20 bits
//     total, so no fold tree is needed and none is built — the P9 lesson
//     (a wide XOR is harness artifact, not measurement) applies by not
//     applying.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions
// live in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_l1_tag_array (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned ADDR_W     = 32;
    localparam int unsigned LINES      = 256;
    localparam int unsigned LINE_BYTES = 128;

    localparam int unsigned SET_W = $clog2(LINES);                     // 8
    localparam int unsigned OFF_W = $clog2(LINE_BYTES);                // 7
    localparam int unsigned TAG_W = ADDR_W - SET_W - OFF_W;            // 17

    // Field placement inside the stimulus register: two independent
    // {set, tag} groups plus the two request levels.
    localparam int unsigned CMD_SET_LSB = 0;
    localparam int unsigned CMD_TAG_LSB = CMD_SET_LSB + SET_W;         // 8
    localparam int unsigned INS_SET_LSB = CMD_TAG_LSB + TAG_W;         // 25
    localparam int unsigned INS_TAG_LSB = INS_SET_LSB + SET_W;         // 33
    localparam int unsigned STIM_W      = INS_TAG_LSB + TAG_W;         // 50

    // ---- stimulus ---------------------------------------------------------
    // One shift register supplies every DUT data input (all distinct bits —
    // see the header); two more flops off separate taps supply the request
    // levels, so the command and the install assert independently and the
    // same-set refusal fires for real.
    // §4.9.1's flash invalidate takes a tap of its own for the same reason:
    // it is the whole-vector clear, so it must be driven independently of the
    // install or the valid vector's real cost is not measured.
    logic [STIM_W-1:0] stim_q;
    logic              cmd_req_q;
    logic              ins_req_q;
    logic              inv_req_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stim_q    <= '0;
            cmd_req_q <= 1'b0;
            ins_req_q <= 1'b0;
            inv_req_q <= 1'b0;
        end else begin
            stim_q    <= {stim_q[STIM_W-2:0], din};
            cmd_req_q <= stim_q[STIM_W-1] ^ din;
            ins_req_q <= stim_q[STIM_W/2] ^ din;
            inv_req_q <= stim_q[STIM_W/4] ^ din;
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic             lu_valid_q;
    logic             lu_hit_q;
    logic             lu_line_valid_q;
    logic [TAG_W-1:0] lu_rtag_q;
    logic             cmd_stall;

    l1_tag_array #(
        .ADDR_W    (ADDR_W),
        .LINES     (LINES),
        .LINE_BYTES(LINE_BYTES)
    ) u_tags (
        .clk            (clk),
        .rst_n          (rst_n),
        .cmd_valid_q    (cmd_req_q),
        .cmd_set_q      (stim_q[CMD_SET_LSB +: SET_W]),
        .cmd_tag_q      (stim_q[CMD_TAG_LSB +: TAG_W]),
        .ins_valid_q    (ins_req_q),
        .ins_set_q      (stim_q[INS_SET_LSB +: SET_W]),
        .ins_tag_q      (stim_q[INS_TAG_LSB +: TAG_W]),
        .flash_inv      (inv_req_q),
        .lu_valid_q     (lu_valid_q),
        .lu_hit_q       (lu_hit_q),
        .lu_line_valid_q(lu_line_valid_q),
        .lu_rtag_q      (lu_rtag_q),
        .cmd_stall      (cmd_stall)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1: per-bit capture of the one output that leaves the unit
    // combinationally, with nothing between the DUT pin and the flop, plus a
    // single narrow fold of the registered response port.
    logic stall_cap_q;
    logic fold_resp_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stall_cap_q <= 1'b0;
            fold_resp_q <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            stall_cap_q <= cmd_stall;
            fold_resp_q <= ^{lu_valid_q, lu_hit_q, lu_line_valid_q, lu_rtag_q};
            fold_q      <= fold_resp_q ^ stall_cap_q;
        end
    end

    assign dout = fold_q;

endmodule
