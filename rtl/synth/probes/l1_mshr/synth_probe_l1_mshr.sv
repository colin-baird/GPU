// synth_probe_l1_mshr — standalone fit-assertion top for the L1 data cache's
// MISS AND WRITE BOOKKEEPING at its default shape: `l1_mshr` (4 entries, a
// 25-bit line address, 1,299-bit opaque request metadata, 1,024-bit fill
// buffers) beside `l1_pin_file` (256 sets, a 6-bit per-set outstanding-write
// count at the shipped cap of 32, two query ports).
//
// WHY THE TWO ARE ONE PROBE. They share no wire — both talk only to the cache
// controller, which does not exist yet — so this is not a cluster node and no
// `l1_*_cluster` module is created for it (contrast `lsu_mem_cluster`, whose
// two halves DO have an internal boundary worth composing). They are probed
// together because they are one changeset, one budget row and one question:
// does ANY of this land in block RAM. Their structures are separately
// identifiable in the ALM/register composition below, so a failure still names
// which one fired.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Two things.
//
//   1. THE STORAGE, as a rule-2 assertion. **M10K == 0** and DSP == 0.
//      EVERYTHING here is deliberately fabric, and there are two independent
//      inference candidates, either of which would be a rule-2 violation:
//        - THE PIN LEDGER, `l1_pin_file`'s 256 x 6 per-set write counts. A
//          variable-index read-modify-write over a 256-entry array is EXACTLY
//          the P13 verdict-sidecar shape that was silently inferred into a
//          block. It is written here as a flat packed vector with a
//          whole-vector synchronous reset, and the reset is the argument for
//          why inference is impossible (block RAM has no reset) — this
//          assertion is what PROVES that argument rather than asserting it.
//          Inference would also defeat the structure outright: the ledger must
//          clear in one cycle, and it must serve two RMWs and two queries in
//          the same cycle, which no single-port block can do.
//        - THE MSHR FILE, `l1_mshr`'s 4 x 1,299-bit records and 4 x 1,024-bit
//          fill buffers. 9,292 bits in a 4-deep structure with one-hot AND-OR
//          reads is a shallow-and-wide shape a fitter may try to pack into
//          MLABs or a block; either would break the two-reads-plus-two-writes
//          per cycle the ports need, and the fill buffers additionally have to
//          accept a capture on ANY cycle regardless of what else is reading.
//      ANY non-zero block count is therefore a finding, and the two candidates
//      are told apart by the register composition (below): a missing ~1,536
//      points at the ledger, a missing ~9,000 at the file.
//
//   2. THE TIMING, as a **gate**. `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint. Nothing here is deep: the widest cones are a 4:1
//      one-hot AND-OR over 1,299 bits and a 256:1 read mux of 6 bits, both two
//      or three logic levels by construction. If it cannot close 150 MHz
//      STANDALONE that is a **finding to ESCALATE**, not a campaign to open —
//      report the failing cone and the candidate remedies rather than
//      iterating. In expected order, with what each would mean:
//        (1) THE PER-SET COUNTER RMW — `wcnt_q` -> a 256:1 x 6-bit read mux ->
//            an increment/decrement -> a 256-way decoded write back into the
//            same 1,536-bit vector, with the enqueue and ack arms in parallel.
//            This is the deepest thing in the design and the fan-in and
//            fan-out are on the same vector. A violation here is a mux/decoder
//            routing result; the remedy would be splitting the ledger into
//            banked sub-vectors with a registered high-index select, which is
//            a SCHEDULE change (the query would publish later than
//            `l1_tag_array`'s verdict) and therefore a divergence to register
//            with the user, not a mechanical fix.
//        (2) THE QUERY READ MUXES — two 256:1 selects of two bits each, the
//            same shape P19 pre-registered as its own leading candidate and
//            then measured comfortably inside the period (252 ALM, +1.176 ns
//            for a 256:1 x 1 bit plus a 17-bit compare). If P19's held and
//            this does not, the difference is the ledger sharing its vector
//            with the RMW write ports, which points back at (1).
//        (3) THE META AND FILL READ PATHS — 4:1 one-hot AND-OR over 1,299 and
//            1,024 bits into their ranks. Wide but shallow (one AND and a
//            4-input OR per bit); a violation would be fan-out on `erd_oh` /
//            `drain_oh`, whose remedy is replication (`keep`ed copies, the
//            `fifo_reg` `EN_REPL` precedent) at no schedule cost.
//        (4) THE CHAIN SCANS — NUM_MSHRS x NUM_MSHRS bits of AND-OR plus four
//            25-bit line-address equalities into `alloc_full` / the tail
//            one-hot. Trivial at 4 entries; if THIS leads, something is wrong
//            with the fit rather than with the design.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14/P15/P18/P19 lessons, applied from the start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a flop output:
//     command fields are bare slices of one shift register with ZERO logic
//     between the flop and the DUT pin, and the request levels come off
//     separate taps so the groups assert independently.
//   - THE STIMULUS MUST BE DISTINCT BITS. The line address drives the four
//     same-line comparators; the two MSHR indices drive the release and
//     entry-read decoders; the four set indices drive the ledger's two write
//     decoders and its two query read muxes. Every one of those comes from a
//     DIFFERENT window of the shift register, so no comparator collapses to a
//     constant and no two decoders share a driver.
//   - THE WIDE PAYLOADS ARE NOT REPLICATED. `alloc_meta_q` (1,299 b) and
//     `fill_data_q` (1,024 b) are driven from a second, wide shift register
//     rather than by fanning one bit out, so the write fan-out the fitter sees
//     is the real one. Replication would understate the register file's cost
//     and hide any packing the fitter attempts.
//   - THERE IS NO STALL STORM, and its absence is structural: neither unit has
//     a stall or clock-enable port, so the CE-network artifact that cost P10
//     its first pass cannot arise.
//   - THE TWO COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS.
//     `alloc_full` and `wq_cap_stall` each terminate in one register — their
//     real consumer shape (the controller's stall terms) — which keeps them
//     register-terminated for STA without hanging a fold tree off them.
//   - THE OUTPUT FOLD IS PIPELINED. The registered outputs are ~3,700 bits
//     across the two units, so a single-stage XOR would BE the worst path (the
//     P9 lesson). The fold is four partials — meta, line, the narrow MSHR
//     control, the pin control — and one combine, each in its own rank.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_l1_mshr (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned NUM_MSHRS  = 4;
    localparam int unsigned ADDR_W     = 32;
    localparam int unsigned LINE_BYTES = 128;
    localparam int unsigned MEM_ID_W   = 4;
    localparam int unsigned META_W     = 1299;
    localparam int unsigned LINES      = 256;
    localparam int unsigned CAP        = 32;

    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);            // 2
    localparam int unsigned OFF_W  = $clog2(LINE_BYTES);           // 7
    localparam int unsigned LADR_W = ADDR_W - OFF_W;               // 25
    localparam int unsigned LINE_W = LINE_BYTES * 8;               // 1024
    localparam int unsigned SET_W  = $clog2(LINES);                // 8
    localparam int unsigned CNT_W  = $clog2(CAP + 1);              // 6

    // ---- narrow stimulus ----------------------------------------------------
    // Field placement inside the control shift register: one line address, two
    // MSHR indices, one transport id, and four independent set indices.
    localparam int unsigned F_LADR    = 0;
    localparam int unsigned F_RELIDX  = F_LADR   + LADR_W;         // 25
    localparam int unsigned F_ERDIDX  = F_RELIDX + IDX_W;          // 27
    localparam int unsigned F_FILLID  = F_ERDIDX + IDX_W;          // 29
    localparam int unsigned F_SETA    = F_FILLID + MEM_ID_W;       // 33
    localparam int unsigned F_SETB    = F_SETA   + SET_W;          // 41
    localparam int unsigned F_SETC    = F_SETB   + SET_W;          // 49
    localparam int unsigned F_SETD    = F_SETC   + SET_W;          // 57
    localparam int unsigned CTRL_W    = F_SETD   + SET_W;          // 65

    logic [CTRL_W-1:0] ctrl_q;
    logic              alloc_req_q;
    logic              alloc_store_q;
    logic              rel_req_q;
    logic              erd_req_q;
    logic              fill_req_q;
    logic              cset_req_q;
    logic              cclr_req_q;
    logic              wq_req_q;
    logic              ack_req_q;
    logic              luq_req_q;
    logic              flq_req_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q        <= '0;
            alloc_req_q   <= 1'b0;
            alloc_store_q <= 1'b0;
            rel_req_q     <= 1'b0;
            erd_req_q     <= 1'b0;
            fill_req_q    <= 1'b0;
            cset_req_q    <= 1'b0;
            cclr_req_q    <= 1'b0;
            wq_req_q      <= 1'b0;
            ack_req_q     <= 1'b0;
            luq_req_q     <= 1'b0;
            flq_req_q     <= 1'b0;
        end else begin
            ctrl_q        <= {ctrl_q[CTRL_W-2:0], din};
            alloc_req_q   <= ctrl_q[0]  ^ din;
            alloc_store_q <= ctrl_q[3];
            rel_req_q     <= ctrl_q[7]  ^ din;
            erd_req_q     <= ctrl_q[11] ^ din;
            fill_req_q    <= ctrl_q[15] ^ din;
            cset_req_q    <= ctrl_q[19] ^ din;
            cclr_req_q    <= ctrl_q[23] ^ din;
            wq_req_q      <= ctrl_q[27] ^ din;
            ack_req_q     <= ctrl_q[31] ^ din;
            luq_req_q     <= ctrl_q[35] ^ din;
            flq_req_q     <= ctrl_q[39] ^ din;
        end
    end

    // ---- wide stimulus ------------------------------------------------------
    // A separate wide shift register supplies the two wide payloads from
    // DISTINCT bits, so the metadata write fan-out and the fill-buffer write
    // fan-out are both the real ones.
    localparam int unsigned WIDE_W = META_W + LINE_W;               // 2323

    logic [WIDE_W-1:0] wide_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wide_q <= '0;
        end else begin
            wide_q <= {wide_q[WIDE_W-2:0], din};
        end
    end

    // ---- DUT 1: the MSHR file ----------------------------------------------
    logic                alloc_done_q;
    logic [IDX_W-1:0]    alloc_idx_q;
    logic                alloc_secondary_q;
    logic                erd_valid_q;
    logic [LADR_W-1:0]   erd_line_addr_q;
    logic                erd_is_store_q;
    logic                erd_secondary_q;
    logic                erd_chained_q;
    logic [META_W-1:0]   erd_meta_q;
    logic [LINE_W-1:0]   erd_line_q;
    logic                drain_valid_q;
    logic [IDX_W-1:0]    drain_idx_q;
    logic [LADR_W-1:0]   drain_line_addr_q;
    logic                drain_is_store_q;
    logic                drain_last_q;
    logic [META_W-1:0]   drain_meta_q;
    logic [NUM_MSHRS-1:0] fill_ready_q;
    logic [NUM_MSHRS-1:0] active_q;
    logic                alloc_full;
    logic                rd_req_valid_q;
    logic [ADDR_W-1:0]   rd_req_addr_q;
    logic [MEM_ID_W-1:0] rd_req_id_q;

    l1_mshr #(
        .NUM_MSHRS (NUM_MSHRS),
        .ADDR_W    (ADDR_W),
        .LINE_BYTES(LINE_BYTES),
        .MEM_ID_W  (MEM_ID_W),
        .META_W    (META_W)
    ) u_mshr (
        .clk               (clk),
        .rst_n             (rst_n),
        .alloc_valid_q     (alloc_req_q),
        .alloc_line_addr_q (ctrl_q[F_LADR +: LADR_W]),
        .alloc_is_store_q  (alloc_store_q),
        .alloc_meta_q      (wide_q[0 +: META_W]),
        .alloc_done_q      (alloc_done_q),
        .alloc_idx_q       (alloc_idx_q),
        .alloc_secondary_q (alloc_secondary_q),
        .rel_valid_q       (rel_req_q),
        .rel_idx_q         (ctrl_q[F_RELIDX +: IDX_W]),
        .erd_req_valid_q   (erd_req_q),
        .erd_req_idx_q     (ctrl_q[F_ERDIDX +: IDX_W]),
        .erd_valid_q       (erd_valid_q),
        .erd_line_addr_q   (erd_line_addr_q),
        .erd_is_store_q    (erd_is_store_q),
        .erd_secondary_q   (erd_secondary_q),
        .erd_chained_q     (erd_chained_q),
        .erd_meta_q        (erd_meta_q),
        .erd_line_q        (erd_line_q),
        .drain_valid_q     (drain_valid_q),
        .drain_idx_q       (drain_idx_q),
        .drain_line_addr_q (drain_line_addr_q),
        .drain_is_store_q  (drain_is_store_q),
        .drain_last_q      (drain_last_q),
        .drain_meta_q      (drain_meta_q),
        .fill_ready_q      (fill_ready_q),
        .active_q          (active_q),
        .alloc_full        (alloc_full),
        .rd_req_valid_q    (rd_req_valid_q),
        .rd_req_addr_q     (rd_req_addr_q),
        .rd_req_id_q       (rd_req_id_q),
        .fill_data_valid_q (fill_req_q),
        .fill_data_id_q    (ctrl_q[F_FILLID +: MEM_ID_W]),
        .fill_data_q       (wide_q[META_W +: LINE_W])
    );

    // ---- DUT 2: the pin ledger ---------------------------------------------
    logic             wr_ack_pop;
    logic             lu_pin_valid_q;
    logic             lu_pinned_q;
    logic             lu_chain_pinned_q;
    logic             fl_pin_valid_q;
    logic             fl_pinned_q;
    logic             fl_chain_pinned_q;
    logic             wq_cap_stall;
    logic [CNT_W-1:0] wr_outstanding_q;

    l1_pin_file #(
        .LINES                 (LINES),
        .MAX_OUTSTANDING_WRITES(CAP)
    ) u_pins (
        .clk               (clk),
        .rst_n             (rst_n),
        .cpin_set_valid_q  (cset_req_q),
        .cpin_set_set_q    (ctrl_q[F_SETA +: SET_W]),
        .cpin_clr_valid_q  (cclr_req_q),
        .cpin_clr_set_q    (ctrl_q[F_SETB +: SET_W]),
        .wq_valid_q        (wq_req_q),
        .wq_set_q          (ctrl_q[F_SETC +: SET_W]),
        .wr_ack_valid_q    (ack_req_q),
        .wr_ack_set_q      (ctrl_q[F_SETD +: SET_W]),
        .wr_ack_pop        (wr_ack_pop),
        .lu_q_valid_q      (luq_req_q),
        .lu_q_set_q        (ctrl_q[F_SETA +: SET_W]),
        .lu_pin_valid_q    (lu_pin_valid_q),
        .lu_pinned_q       (lu_pinned_q),
        .lu_chain_pinned_q (lu_chain_pinned_q),
        .fl_q_valid_q      (flq_req_q),
        .fl_q_set_q        (ctrl_q[F_SETB +: SET_W]),
        .fl_pin_valid_q    (fl_pin_valid_q),
        .fl_pinned_q       (fl_pinned_q),
        .fl_chain_pinned_q (fl_chain_pinned_q),
        .wq_cap_stall      (wq_cap_stall),
        .wr_outstanding_q  (wr_outstanding_q)
    );

    // ---- output capture + fold ---------------------------------------------
    // Stage 1: zero-logic capture of the three combinational outputs, plus four
    // partial folds of the registered ports so no single XOR tree spans ~3,700
    // bits (the P9 lesson).
    logic full_cap_q;
    logic cap_cap_q;
    logic pop_cap_q;
    logic fold_meta_q;
    logic fold_line_q;
    logic fold_mshr_q;
    logic fold_pin_q;

    // Stage 2: two combines.
    logic fold_a_q;
    logic fold_b_q;

    // Stage 3: one output flop, driving the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            full_cap_q  <= 1'b0;
            cap_cap_q   <= 1'b0;
            pop_cap_q   <= 1'b0;
            fold_meta_q <= 1'b0;
            fold_line_q <= 1'b0;
            fold_mshr_q <= 1'b0;
            fold_pin_q  <= 1'b0;
            fold_a_q    <= 1'b0;
            fold_b_q    <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            full_cap_q  <= alloc_full;
            cap_cap_q   <= wq_cap_stall;
            pop_cap_q   <= wr_ack_pop;
            fold_meta_q <= (^erd_meta_q) ^ (^drain_meta_q);
            fold_line_q <= ^erd_line_q;
            fold_mshr_q <= ^{alloc_done_q, alloc_idx_q, alloc_secondary_q,
                             erd_valid_q, erd_line_addr_q, erd_is_store_q,
                             erd_secondary_q, erd_chained_q,
                             drain_valid_q, drain_idx_q, drain_line_addr_q,
                             drain_is_store_q, drain_last_q,
                             fill_ready_q, active_q,
                             rd_req_valid_q, rd_req_addr_q, rd_req_id_q};
            fold_pin_q  <= ^{lu_pin_valid_q, lu_pinned_q, lu_chain_pinned_q,
                             fl_pin_valid_q, fl_pinned_q, fl_chain_pinned_q,
                             wr_outstanding_q};
            fold_a_q    <= fold_meta_q ^ fold_line_q;
            fold_b_q    <= fold_mshr_q ^ fold_pin_q ^ full_cap_q ^ cap_cap_q ^
                           pop_cap_q;
            fold_q      <= fold_a_q ^ fold_b_q;
        end
    end

    assign dout = fold_q;

endmodule
