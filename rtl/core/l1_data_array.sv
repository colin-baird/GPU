// l1_data_array: the L1 data cache's storage and its one shared, beat-serialized lane<->line
// port, carrying GATHER (line -> lane), SCATTER (lane -> line, composed straight into the
// array) and FILL (a quarter line per beat from the fill skid).
//
// Spec: §5.2 (per-byte store-collision contract), §5.2.1 *Write port*, §5.3 *Read hit* and
// *Beat formation is a fixed phased walk*, §5.3.1 *Port model*, §5.3.2, §5.4.
// Sim mirror: the `L1Cache` line port in sim/src/timing/cache.cpp (`line_port_free()`,
// `claim_line_port()`, `advance_line_port()`, `L1_ARRAY_RESULT_TRAIL_CYCLES`,
// `L1_ROW_TURNAROUND_TRAIL_CYCLES`) and `l1_fixed_phase_beat_count` in
// sim/src/timing/coalescing_unit.cpp. The sim carries occupancy and lane masks only; the
// storage and byte routing exist only here.
//
// Schedule (G = grant cycle; N = the operation's §5.3 beat count, in [4, 16] banked, BEATS
// unbanked, always BEATS for a FILL): array read G; select G+1 .. G+N; FABRIC-A
// G+2 .. G+N+1; FABRIC-B and every array write G+3 .. G+N+2; tap, writeback beats and
// completion published G+4 .. G+N+3. Earliest regrant: G+N.
//
// Ports:
//   cmd_*            REGISTERED in from the cache controller; accepted when `cmd_stall` is low.
//   fill_beat_data_q REGISTERED in: the fill skid's show-ahead head.
//   out_*            REGISTERED out: one data-free pulse per operation at G+N+3.
//   wbb_*            REGISTERED out, guaranteed-accept: one record per GATHER beat.
//   tap_*            REGISTERED out to `lsu_l1`: one record per SCATTER beat.
//   fill_beat_taken  COMBINATIONAL out to the fill skid: the head beat is consumed this cycle.
//   cmd_stall        COMBINATIONAL out to the controller; a function of cmd_op_q and cmd_row_q.
//
// Parameters: BANKED = 1 requires the quarter shape (BEATS == 4, BEAT_LANES == 8,
// LINE_WORDS == 32); other shapes need BANKED = 0. Guarded: BEAT_LANES divides LANES,
// LANES == LINE_WORDS, WORD_W == 32, LINES a power of two. Unguarded: a FILL needs BEATS <= 4.
//
// Input contracts (unchecked here; the producer owns them):
//   - `cmd_valid_q` only while `cmd_stall` is low, and low during reset (the array has none).
//   - Every active lane's byte offset is naturally aligned for `cmd_size_q` (§2.1).
//   - `cmd_row_q` is the addressed line's set index; residency and tags are the controller's.
//   - `cmd_payload_beat_q` carries a SCATTER's phase-p words during G+p; don't-care otherwise.
//   - A FILL is presented only when the skid head is beat 0 of a fully staged line (§5.3.4).
//   - Inactive lanes' (§2.6) offsets and payload words are don't-care.
//
// Invariants:
//   1. The array is read only on a GATHER's grant cycle and written only by the compose stage.
//   2. No GATHER is granted while a same-row writer is in the select, FABRIC-A or compose stage.
//   3. The payload LUTRAM never presents a captured read at its write row while `wen` is high:
//      below it within an operation, phase BEATS-1 against row 0 at a regrant (see the note).
//   4. Each stage reads only the rank immediately behind it, so a regrant at G+N is safe.
//   5. Tap and writeback beats of one operation are contiguous and end with `out_valid_q`.
//   6. The store merge is an order-free per-byte OR, which meets §5.2's collision contract.
//
// Design note: resources/rtl_units/l1_data_array.md
module l1_data_array #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES      = 32,
    // Lanes carried per beat. Must divide LANES; BEATS = LANES / BEAT_LANES is
    // the walk's PHASE count. Mirrors the sim's `line_port_beat_lanes`.
    parameter int unsigned BEAT_LANES = 8,
    // Cache lines (direct-mapped sets). 256 x 128 B = spec §5.3's 32 KB.
    parameter int unsigned LINES      = 256,
    // Words per cache line. LINE_WORDS * WORD_W / 8 is the line size in bytes.
    parameter int unsigned LINE_WORDS = 32,
    parameter int unsigned WORD_W     = 32,
    // Opaque per-operation tag, carried through untouched.
    parameter int unsigned TAG_W      = 16,
    // 1 = the §5.3 banked phased walk: a beat reaches one quarter of the line and an
    // operation holds the port for N = SUM_p max(1, quarters phase p touches) beats. Legal
    // only at the quarter shape (guard below).
    // 0 = the unconditional whole-line port, N == BEATS for every operation; the sim's
    // `l1_banked_line_port = false` configuration.
    parameter bit          BANKED     = 1
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Command in (REGISTERED forward from the cache controller). Accepted on any cycle
    // `cmd_stall` is low; holds the port for its own N beats.
    input  logic                                             cmd_valid_q,
    // Operation, one of OP_GATHER / OP_SCATTER / OP_FILL.
    input  logic [1:0]                                       cmd_op_q,
    // SCATTER only: compose and tap, but suppress the array write (the §5.3 write-around
    // store miss, whose line is not resident).
    input  logic                                             cmd_compose_only_q,
    // Access size, operation-uniform: 0 = byte, 1 = half, 2/3 = word.
    input  logic [1:0]                                       cmd_size_q,
    // 1 = sign-extend a sub-word gather; ignored otherwise.
    input  logic                                             cmd_signed_q,
    // Per-lane active mask (§2.6).
    input  logic [LANES-1:0]                                 cmd_mask_q,
    // Direct-mapped set index of the addressed line.
    input  logic [$clog2(LINES)-1:0]                         cmd_row_q,
    // Per-lane byte offset within the line: high bits select the word, low
    // bits the byte inside it.
    input  logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0]     cmd_off_q,
    // One phase group of a SCATTER's store words: phase p's lanes stand here during G+p.
    // Don't-care for GATHER and FILL.
    input  logic [BEAT_LANES*WORD_W-1:0]                     cmd_payload_beat_q,
    input  logic [TAG_W-1:0]                                 cmd_tag_q,

    // Fill beat in (REGISTERED forward: the fill skid's show-ahead head). Read only on a
    // FILL's compose cycles, into the quarter that beat installs.
    input  logic [BEAT_LANES*WORD_W-1:0]                     fill_beat_data_q,

    // Completion out (REGISTERED forward): one pulse at G+N+3 for every operation. Carries
    // no data; a GATHER's last writeback beat is published on the same cycle.
    output logic                                             out_valid_q,
    output logic [1:0]                                       out_op_q,
    // The operation's lane mask, echoed: which gather slots this extraction
    // populated.
    output logic [LANES-1:0]                                 out_mask_q,
    output logic [TAG_W-1:0]                                 out_tag_q,

    // Writeback beat out (REGISTERED forward, guaranteed-accept, no backward wire): one
    // record per GATHER beat at G+4 .. G+N+3. SCATTER and FILL publish nothing here.
    output logic                                             wbb_valid_q,
    // Lane l of the beat's phase at slot l; slots outside `wbb_srv_q` are meaningless.
    output logic [BEAT_LANES*WORD_W-1:0]                     wbb_data_q,
    // This beat's served lanes: active and in the served quarter. All clear on an empty
    // phase's beat, which is published like any other.
    output logic [BEAT_LANES-1:0]                            wbb_srv_q,
    // The beat's phase as a one-hot: phase p's slots are warp lanes p*BEAT_LANES ..
    // +BEAT_LANES-1.
    output logic [LANES/BEAT_LANES-1:0]                      wbb_ph_oh_q,
    // Run end marker, coincident with the final `wbb_valid_q` pulse.
    output logic                                             wbb_last_q,
    // The tag on every beat: intermediate beats write before the completion pulse.
    output logic [TAG_W-1:0]                                 wbb_tag_q,

    // Compose tap out (REGISTERED forward, to `lsu_l1`): one record per SCATTER beat at
    // G+4 .. G+N+3, compose-only included, carrying exactly what the array write port takes.
    // `lsu_l1` builds the §5.3.2 write-buffer record from it. Enables are clear for every
    // byte this beat's lanes did not name, including all bytes outside the served quarter;
    // data there is meaningless. An empty phase still taps, with every enable clear.
    output logic                                             tap_valid_q,
    output logic [LINE_WORDS*WORD_W-1:0]                     tap_data_q,
    output logic [LINE_WORDS*WORD_W/8-1:0]                   tap_be_q,
    // Tap end marker, coincident with the run's last `tap_valid_q` pulse.
    output logic                                             tap_last_q,

    // Backward control (COMBINATIONAL, read by the fill skid the same cycle): the presented
    // head beat is consumed this cycle. High on exactly the BEATS install cycles of a FILL.
    output logic                                             fill_beat_taken,

    // Backward control (COMBINATIONAL, read by the cache controller the same cycle): the
    // presented command cannot be granted this cycle. It depends on `cmd_op_q` and
    // `cmd_row_q` (only a same-row GATHER meets the write turnaround), so the controller
    // must not derive either from `cmd_stall`.
    output logic                                             cmd_stall
);

    localparam int unsigned BEATS      = LANES / BEAT_LANES;
    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned LINE_BYTES = LINE_WORDS * WORD_BYTES;
    localparam int unsigned LINE_BITS  = LINE_WORDS * WORD_W;
    localparam int unsigned OFF_W      = $clog2(LINE_BYTES);
    localparam int unsigned BSEL_W     = $clog2(WORD_BYTES);
    localparam int unsigned ROW_W      = $clog2(LINES);

    // Quarter geometry (§5.3): one quarter per phase, its id the top QSEL_W bits of a lane's
    // byte offset. QSEL_W = 2 encodes at most four quarters.
    localparam int unsigned QUARTERS      = BEATS;
    localparam int unsigned QSEL_W        = 2;
    localparam int unsigned QUARTER_WORDS = LINE_WORDS / QUARTERS;
    localparam int unsigned QUARTER_BITS  = QUARTER_WORDS * WORD_W;

    // The lane<->line datapath's word span: one quarter banked, the whole line unbanked.
    // The gather AND-OR and the store merge are both written against these.
    localparam int unsigned MRG_WORDS = BANKED ? QUARTER_WORDS : LINE_WORDS;
    localparam int unsigned MRG_BITS  = BANKED ? QUARTER_BITS  : LINE_BITS;
    localparam int unsigned MRG_BYTES = MRG_WORDS * WORD_BYTES;
    localparam int unsigned MRG_SEL_W = $clog2(MRG_WORDS);

    // Beat-group widths: the narrow rank FABRIC-A launches from.
    localparam int unsigned GRP_OFF_W  = BEAT_LANES * OFF_W;
    localparam int unsigned GRP_DATA_W = BEAT_LANES * WORD_W;
    // Mid-rank width: the narrower rank FABRIC-B's shaping launches from — one
    // extracted word and one byte-select pair per beat lane.
    localparam int unsigned GRP_BSEL_W = BEAT_LANES * BSEL_W;
    // Compose-rank widths: the rank FABRIC-B's per-byte merge launches from —
    // one word one-hot over the merge's word span, one placed word (GRP_DATA_W,
    // shared with the select stage's store words) and one byte-enable nibble
    // per beat lane.
    localparam int unsigned GRP_WOH_W  = BEAT_LANES * MRG_WORDS;
    localparam int unsigned GRP_BE_W   = BEAT_LANES * WORD_BYTES;

    localparam logic [1:0] OP_GATHER    = 2'd0;
    localparam logic [1:0] OP_SCATTER   = 2'd1;
    localparam logic [1:0] OP_FILL      = 2'd2;
    localparam logic [1:0] SZ_BYTE      = 2'd0;
    localparam logic [1:0] SZ_HALF      = 2'd1;

    // Phase 0 / quarter 0 as one-hots. Legal at BEATS == 1: a zero replication
    // inside a concatenation with another operand.
    localparam logic [BEATS-1:0]    BEAT0_OH    = {{(BEATS-1){1'b0}}, 1'b1};
    localparam logic [QUARTERS-1:0] QUARTER_ONE = {{(QUARTERS-1){1'b0}}, 1'b1};

    // Bytes a FILL beat covers: one quarter of the line at the shipped shape,
    // and by construction exactly the bytes of the words BEAT_LANES lanes span.
    localparam int unsigned QUARTER_BYTES = BEAT_LANES * WORD_BYTES;
    localparam logic [QUARTER_BYTES-1:0] BE_QUARTER = {QUARTER_BYTES{1'b1}};

    // Elaboration guards: each instances a nonexistent module named for the violated rule.
    // The banked walk is defined only at the quarter shape.
    localparam int BAD_BEAT_SPLIT = ((LANES % BEAT_LANES) != 0) ? 1 : 0;
    localparam int BAD_LANE_WORDS = (LANES != LINE_WORDS) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = (WORD_W != 32) ? 1 : 0;
    localparam int BAD_LINE_COUNT = ((1 << $clog2(LINES)) != LINES) ? 1 : 0;
    localparam int BAD_BANK_SHAPE = (BANKED && ((BEATS != 4)
                                                || (BEAT_LANES != 8)
                                                || (LINE_WORDS != 32))) ? 1 : 0;
    generate
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        l1_data_array_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_LANE_WORDS != 0) begin : g_lane_words_guard
        l1_data_array_lanes_must_equal_line_words u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        l1_data_array_word_width_must_be_32 u_static_assert ();
    end
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_data_array_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_BANK_SHAPE != 0) begin : g_bank_shape_guard
        l1_data_array_banked_walk_requires_the_quarter_shape u_static_assert ();
    end
    endgenerate

    // ---- sequencer ---------------------------------------------------------
    // Stage valids and phase one-hots for select, FABRIC-A and FABRIC-B; each fabric pair
    // is a one-cycle delay of the stage before, so a beat's state rides with its data.
    // A phase one-hot holds for every beat of a multi-quarter phase; the run's last beat
    // rides separately as `bg_last_q` / `md_last_q`.
    // The select one-hot is its own register so its mux fan-out can be placed independently.
    logic [BEATS-1:0] sel_ph_oh_q;
    logic             sel_valid_q;
    logic             sel_last;
    logic [BEATS-1:0] bg_ph_oh_q;
    logic             bg_valid_q;
    logic [BEATS-1:0] md_ph_oh_q;
    logic             md_valid_q;
    logic             grant;

    // Write-turnaround terms. A writer (SCATTER or FILL) has writes outstanding from its
    // grant through its last compose beat, across the select, FABRIC-A and compose stages;
    // each stage's term compares the row that stage holds. The compose stage's term uses
    // `cp_store_q` / `cp_fill_q`, declared with the compose rank.
    logic sel_write_pending;
    logic bg_store_pending;
    logic bg_fill_pending;
    logic bg_write_pending;
    logic cmd_reads;
    logic cmd_port_conflict;

    // ---- quarter-presence matrix -------------------------------------------
    // Row p is the set of quarters phase p's active lanes touch, formed from the presented
    // command and registered at grant (outside the `cmd_stall` cone). Mask-qualified, since
    // an inactive lane's offset is don't-care. A FILL, and every operation at BANKED = 0,
    // loads the identity: one beat per phase, BEATS beats and BEATS skid pops in all.
    logic [QUARTERS-1:0] cmd_pres [BEATS];
    logic [QSEL_W-1:0]   cmd_lane_qsel [LANES];

    genvar gq;
    generate
    for (gq = 0; gq < LANES; gq++) begin : g_lane_qsel
        assign cmd_lane_qsel[gq] =
            cmd_off_q[gq*OFF_W + OFF_W - QSEL_W +: QSEL_W];
    end
    endgenerate

    always_comb begin
        for (int unsigned p = 0; p < BEATS; p++) begin
            cmd_pres[p] = '0;
        end
        if (BANKED && (cmd_op_q != OP_FILL)) begin
            for (int unsigned p = 0; p < BEATS; p++) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    for (int unsigned b = 0; b < QUARTERS; b++) begin
                        if (cmd_mask_q[p*BEAT_LANES + l]
                            && (cmd_lane_qsel[p*BEAT_LANES + l]
                                == b[QSEL_W-1:0])) begin
                            cmd_pres[p][b] = 1'b1;
                        end
                    end
                end
            end
        end else begin
            for (int unsigned p = 0; p < BEATS; p++) begin
                cmd_pres[p][p] = 1'b1;
            end
        end
    end

    // ---- walk state ----------------------------------------------------------
    // `rem_q`: quarters the live phase still owes. `pres_q`: rows not yet reached (row 0
    // goes straight into `rem_q` at grant). Each beat serves the lowest remaining quarter
    // (§5.3's ascending order); the phase advances when none remain. An empty phase costs
    // exactly one beat with no lane served.
    logic [QUARTERS-1:0] pres_q [BEATS];
    logic [QUARTERS-1:0] rem_q;
    logic [QUARTERS-1:0] sel_q_oh;
    logic [QSEL_W-1:0]   sel_qsel;
    logic [QUARTERS-1:0] rem_next;
    logic [QUARTERS-1:0] pres_row_next;
    logic                phase_done;

    // Isolate the lowest set bit. '0 on an empty phase, which is what makes an
    // empty phase serve nothing rather than serving quarter 0.
    assign sel_q_oh   = rem_q & (~rem_q + QUARTER_ONE);
    assign rem_next   = rem_q & ~sel_q_oh;
    assign phase_done = (rem_next == '0);
    assign sel_last   = sel_ph_oh_q[BEATS-1] && phase_done;

    // The served quarter's index, defaulted rather than left don't-care: on an
    // empty beat nothing consumes it, but the X policy forbids letting an
    // undriven encode reach the gather's quarter select.
    always_comb begin
        sel_qsel = '0;
        for (int unsigned b = 0; b < QUARTERS; b++) begin
            if (sel_q_oh[b]) begin
                sel_qsel = b[QSEL_W-1:0];
            end
        end
    end

    // The row the next phase starts from. Row 0 is never selected here — the
    // grant edge bypasses it into `rem_q` — so the mux spans rows 1..BEATS-1.
    always_comb begin
        pres_row_next = '0;
        for (int unsigned p = 1; p < BEATS; p++) begin
            if (sel_ph_oh_q[p-1]) begin
                pres_row_next = pres_q[p];
            end
        end
    end

    // Busy unless the select stage is idle or on its last select cycle (G+N), where a
    // regrant overlaps with no bubble; the write turnaround may refuse on top.
    assign cmd_stall = (sel_valid_q && !sel_last) || cmd_port_conflict;
    assign grant     = cmd_valid_q && !cmd_stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_valid_q <= 1'b0;
            bg_valid_q  <= 1'b0;
            md_valid_q  <= 1'b0;
        end else begin
            sel_valid_q <= grant || (sel_valid_q && !sel_last);
            bg_valid_q  <= sel_valid_q;
            md_valid_q  <= bg_valid_q;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_ph_oh_q <= '0;
            bg_ph_oh_q  <= '0;
            md_ph_oh_q  <= '0;
        end else begin
            bg_ph_oh_q <= sel_ph_oh_q;
            md_ph_oh_q <= bg_ph_oh_q;
            if (grant) begin
                sel_ph_oh_q <= BEAT0_OH;
            end else if (sel_valid_q && phase_done) begin
                sel_ph_oh_q <= sel_ph_oh_q << 1;
            end
        end
    end

    // no-reset: the presence matrix and the remaining-quarter set are read only
    // while sel_valid_q (reset) is set, and every grant loads both in full.
    always_ff @(posedge clk) begin
        if (grant) begin
            rem_q <= cmd_pres[0];
            for (int unsigned p = 0; p < BEATS; p++) begin
                pres_q[p] <= cmd_pres[p];
            end
        end else if (sel_valid_q) begin
            rem_q <= phase_done ? pres_row_next : rem_next;
        end
    end

    // ---- operand record ----------------------------------------------------
    // Loaded at grant (the payload has its own LUTRAM below). Read only by the select stage
    // and the grant rule, both before the edge that reloads it on a regrant.
    logic [LANES*OFF_W-1:0]  off_q;
    logic [LANES-1:0]        mask_q;
    logic [ROW_W-1:0]        row_q;
    logic [TAG_W-1:0]        tag_q;
    logic [1:0]              op_q;
    logic [1:0]              size_q;
    logic                    sgn_q;
    logic                    nowr_q;

    // no-reset: the operand record is read only while sel_valid_q (reset) is
    // set, and is loaded in full at every grant.
    always_ff @(posedge clk) begin
        if (grant) begin
            off_q     <= cmd_off_q;
            mask_q    <= cmd_mask_q;
            row_q     <= cmd_row_q;
            tag_q     <= cmd_tag_q;
            op_q      <= cmd_op_q;
            size_q    <= cmd_size_q;
            sgn_q     <= cmd_signed_q;
            nowr_q    <= cmd_compose_only_q;
        end
    end

    // ---- payload row burst -------------------------------------------------
    // One row per cycle off the pin, from the grant cycle. `pay_row_q` names the row the
    // next cycle writes; the grant cycle's row 0 is taken combinationally.
    logic [BEATS-1:0] pay_row_q;
    logic [BEATS-1:0] pay_row_wr;

    assign pay_row_wr = grant ? BEAT0_OH : pay_row_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pay_row_q <= '0;
        end else begin
            // The shift runs the one-hot off the top after the last row, and a
            // regrant cannot land inside the burst (N >= BEATS), so the two arms
            // never contend.
            pay_row_q <= pay_row_wr << 1;
        end
    end

    // ---- payload store -----------------------------------------------------
    // BEATS rows of one phase group, written a row per cycle by the burst and read
    // asynchronously by the select stage at the live phase. `prim_ram_mlab`'s
    // no-same-address-while-writing rule holds by invariant 3, not by an interlock.
    // BEATS == 1 keeps its one row in flops, since `prim_ram_mlab` requires DEPTH >= 2.
    logic [GRP_DATA_W-1:0] sel_data;

    generate
    if (BEATS >= 2) begin : g_payload_mlab
        localparam int unsigned PAY_ADDR_W = $clog2(BEATS);

        logic [PAY_ADDR_W-1:0] pay_waddr;
        logic [PAY_ADDR_W-1:0] pay_raddr;

        // Binary-encoded write and read rows. Each defaults to row 0 when its one-hot is
        // clear: the write address is then unused and the read address is not captured.
        always_comb begin
            pay_waddr = '0;
            for (int unsigned p = 0; p < BEATS; p++) begin
                if (pay_row_wr[p]) begin
                    pay_waddr = p[PAY_ADDR_W-1:0];
                end
            end
        end

        always_comb begin
            pay_raddr = '0;
            for (int unsigned p = 0; p < BEATS; p++) begin
                if (sel_ph_oh_q[p]) begin
                    pay_raddr = p[PAY_ADDR_W-1:0];
                end
            end
        end

        prim_ram_mlab #(
            .WIDTH(GRP_DATA_W),
            .DEPTH(BEATS)
        ) u_payload (
            .clk  (clk),
            .wen  (|pay_row_wr),
            .waddr(pay_waddr),
            .wdata(cmd_payload_beat_q),
            .raddr(pay_raddr),
            .rdata(sel_data)
        );
    end else begin : g_payload_row
        // no-reset: the row is read only through the select stage under
        // sel_valid_q (reset), and is written on the grant cycle itself.
        logic [GRP_DATA_W-1:0] pay_row0_q;

        always_ff @(posedge clk) begin
            if (pay_row_wr[0]) begin
                pay_row0_q <= cmd_payload_beat_q;
            end
        end

        assign sel_data = pay_row0_q;
    end
    endgenerate

    // ---- SELECT stage (G+1 .. G+N) -----------------------------------------
    // One BEATS:1 mux over the record's flop half into the beat-group rank; the store words
    // come from the payload store at the same phase. A multi-quarter phase holds its group
    // for consecutive beats while the serve mask changes.
    logic [GRP_OFF_W-1:0]  sel_off;
    logic [BEAT_LANES-1:0] sel_act;
    logic [BEAT_LANES-1:0] sel_srv;

    always_comb begin
        sel_off  = '0;
        sel_act  = '0;
        for (int unsigned b = 0; b < BEATS; b++) begin
            if (sel_ph_oh_q[b]) begin
                sel_off  = off_q [b*GRP_OFF_W  +: GRP_OFF_W];
                sel_act  = mask_q[b*BEAT_LANES +: BEAT_LANES];
            end
        end
    end

    // Serve mask: this beat's lanes that are active and lie in the served quarter, so each
    // lane is served on exactly one beat of its phase. At BANKED = 0 it is the active bits.
    always_comb begin
        sel_srv = sel_act;
        if (BANKED) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                sel_srv[l] = sel_act[l]
                    && (sel_off[l*OFF_W + OFF_W - QSEL_W +: QSEL_W] == sel_qsel);
            end
        end
    end

    // ---- beat-group rank ---------------------------------------------------
    // The live group's offsets, serve mask and store words, plus the operation's controls,
    // row and metadata, all copied from the record on every select cycle so the retiring
    // operation's final FABRIC-A beat survives a regrant (invariant 4). The walk's per-beat
    // products ride here too: served quarter, serve mask and last-beat marker.
    logic [GRP_OFF_W-1:0]  bg_off_q;
    logic [BEAT_LANES-1:0] bg_srv_q;
    logic [GRP_DATA_W-1:0] bg_data_q;
    logic [1:0]            bg_op_q;
    logic                  bg_nowr_q;
    logic [1:0]            bg_size_q;
    logic                  bg_sgn_q;
    logic [ROW_W-1:0]      bg_row_q;
    logic [LANES-1:0]      bg_mask_q;
    logic [TAG_W-1:0]      bg_tag_q;
    logic [QSEL_W-1:0]     bg_qsel_q;
    logic                  bg_last_q;

    // no-reset: the rank is read only while bg_valid_q (reset) is set.
    // bg_nowr_q rides one more stage, to the array write enable.
    always_ff @(posedge clk) begin
        if (sel_valid_q) begin
            bg_off_q  <= sel_off;
            bg_srv_q  <= sel_srv;
            bg_data_q <= sel_data;
            bg_op_q   <= op_q;
            bg_nowr_q <= nowr_q;
            bg_size_q <= size_q;
            bg_sgn_q  <= sgn_q;
            bg_row_q  <= row_q;
            bg_mask_q <= mask_q;
            bg_tag_q  <= tag_q;
            bg_qsel_q <= sel_qsel;
            bg_last_q <= sel_last;
        end
    end

    // ---- array -------------------------------------------------------------
    // A GATHER reads on its grant cycle; the line stands on `rd_line_q` from G+2 and holds
    // (no update while `rd_en` is low) for the whole beat run. It is the only source of an
    // extraction.
    logic                  rd_en;
    logic                  wr_en;
    logic [ROW_W-1:0]      wr_row;
    logic [LINE_BITS-1:0]  wr_data;
    logic [LINE_BYTES-1:0] wr_be;
    logic [LINE_BITS-1:0]  rd_line_q;

    assign rd_en = grant && (cmd_op_q == OP_GATHER);

    l1_bank_array #(
        .LINES     (LINES),
        .LINE_WORDS(LINE_WORDS),
        .WORD_W    (WORD_W)
    ) u_banks (
        .clk      (clk),
        .rd_en    (rd_en),
        .rd_row   (cmd_row_q),
        .rd_line_q(rd_line_q),
        .wr_en    (wr_en),
        .wr_row   (wr_row),
        .wr_data  (wr_data),
        .wr_be    (wr_be)
    );

    // ---- shared quarter select (FABRIC-A) ----------------------------------
    // One 4:1 of QUARTER_BITS shared by every gather lane, since a beat serves one quarter.
    // At BANKED = 0 the source is the whole line.
    logic [MRG_BITS-1:0] rd_src;

    generate
    if (BANKED) begin : g_rd_quarter
        always_comb begin
            rd_src = '0;
            for (int unsigned b = 0; b < QUARTERS; b++) begin
                if (bg_qsel_q == b[QSEL_W-1:0]) begin
                    rd_src = rd_line_q[b*MRG_BITS +: MRG_BITS];
                end
            end
        end
    end else begin : g_rd_line
        assign rd_src = rd_line_q;
    end
    endgenerate

    // ---- shared word decode (FABRIC-A) -------------------------------------
    // One word one-hot per beat lane over the merge span, from the offset's word-within-
    // quarter bits. The gather AND-OR uses it here; the compose rank registers it as the
    // merge's per-word hit term. The quarter bits are not needed: every served lane lies in
    // the selected quarter.
    logic [MRG_WORDS-1:0] word_oh [BEAT_LANES];

    // ---- FABRIC-A: the per-lane work, both directions ----------------------
    // Nothing here reaches the array: the gather half ends at the mid-rank and
    // the store half at the compose rank, both on the same pipeline stage.
    logic [WORD_W-1:0]     ex_word  [BEAT_LANES];
    logic [WORD_W-1:0]     sc_place [BEAT_LANES];
    logic [WORD_BYTES-1:0] sc_be    [BEAT_LANES];

    logic [OFF_W-1:0]  g_off  [BEAT_LANES];
    logic [WORD_W-1:0] g_data [BEAT_LANES];

    genvar gl;
    generate
    for (gl = 0; gl < BEAT_LANES; gl++) begin : g_lane
        // Per-lane views of the rank. Pure slices — no logic.
        assign g_off[gl]  = bg_off_q [gl*OFF_W  +: OFF_W];
        assign g_data[gl] = bg_data_q[gl*WORD_W +: WORD_W];

        assign word_oh[gl] = {{(MRG_WORDS-1){1'b0}}, 1'b1}
                                 << g_off[gl][BSEL_W +: MRG_SEL_W];

        // Extraction: the lane's word, one-hot AND-OR over the quarter slice. A lane this
        // beat does not serve still extracts; `wbb_srv_q` excludes its slot.
        always_comb begin
            ex_word[gl] = '0;
            for (int unsigned w = 0; w < MRG_WORDS; w++) begin
                ex_word[gl] = ex_word[gl]
                    | ({WORD_W{word_oh[gl][w]}} & rd_src[w*WORD_W +: WORD_W]);
            end
        end

        // Store sub-word: place the lane's bytes at their offset and name them.
        always_comb begin
            sc_place[gl] = g_data[gl];
            case (g_off[gl][BSEL_W-1:0])
                2'd1:    sc_place[gl] = {g_data[gl][WORD_W-9:0],  8'b0};
                2'd2:    sc_place[gl] = {g_data[gl][WORD_W-17:0], 16'b0};
                2'd3:    sc_place[gl] = {g_data[gl][WORD_W-25:0], 24'b0};
                default: sc_place[gl] = g_data[gl];
            endcase
        end

        always_comb begin
            sc_be[gl] = {WORD_BYTES{1'b1}};
            case (bg_size_q)
                SZ_BYTE: sc_be[gl] = {{(WORD_BYTES-1){1'b0}}, 1'b1}
                                         << g_off[gl][BSEL_W-1:0];
                SZ_HALF: sc_be[gl] = {{(WORD_BYTES-2){1'b0}}, 2'b11}
                                         << g_off[gl][BSEL_W-1:0];
                default: sc_be[gl] = {WORD_BYTES{1'b1}};
            endcase
        end
    end
    endgenerate

    // ---- mid-rank (FABRIC-A -> FABRIC-B, gather half) ----------------------
    // One extracted word and one byte-select pair per beat lane, plus everything FABRIC-B,
    // the writeback beat rank and the completion pulse read: by this stage's final beat the
    // beat-group rank holds a successor's beat 0 (invariant 4).
    logic [GRP_BSEL_W-1:0] a_bsel;

    always_comb begin
        a_bsel = '0;
        for (int unsigned l = 0; l < BEAT_LANES; l++) begin
            a_bsel[l*BSEL_W +: BSEL_W] = bg_off_q[l*OFF_W +: BSEL_W];
        end
    end

    // The served quarter as a one-hot, registered for the write port's byte-enable
    // placement, which a store and a fill share.
    logic [QUARTERS-1:0] a_q_oh;

    always_comb begin
        a_q_oh = '0;
        for (int unsigned b = 0; b < QUARTERS; b++) begin
            if (bg_qsel_q == b[QSEL_W-1:0]) begin
                a_q_oh[b] = 1'b1;
            end
        end
    end

    logic [GRP_DATA_W-1:0] md_word_q;
    logic [GRP_BSEL_W-1:0] md_bsel_q;
    logic [1:0]            md_size_q;
    logic                  md_sgn_q;
    logic [1:0]            md_op_q;
    logic [LANES-1:0]      md_mask_q;
    logic [TAG_W-1:0]      md_tag_q;

    // The walk's per-beat products, one stage on: serve mask (writeback face), quarter
    // one-hot (write-port enables) and last-beat marker (completion and both end markers).
    logic [QUARTERS-1:0]   md_q_oh_q;
    logic [BEAT_LANES-1:0] md_srv_q;
    logic                  md_last_q;

    // no-reset: the mid-rank is read only while md_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (bg_valid_q) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                md_word_q[l*WORD_W +: WORD_W] <= ex_word[l];
            end
            md_bsel_q <= a_bsel;
            md_size_q <= bg_size_q;
            md_sgn_q  <= bg_sgn_q;
            md_op_q   <= bg_op_q;
            md_mask_q <= bg_mask_q;
            md_tag_q  <= bg_tag_q;
            md_q_oh_q <= a_q_oh;
            md_srv_q  <= bg_srv_q;
            md_last_q <= bg_last_q;
        end
    end

    // ---- compose rank (FABRIC-A -> FABRIC-B, store half) -------------------
    // Same stage and enable as the mid-rank; its consumers are qualified by `cp_store_q` /
    // `cp_fill_q`. Per lane: word one-hot, placed word, byte enables and served bit. The
    // write row rides here because the retiring writer's last write (G+N+2) follows the
    // successor's reload of `bg_row_q`. `cp_srv_q` is served, not active, lanes.
    logic [GRP_WOH_W-1:0]  cp_woh_q;
    logic [GRP_DATA_W-1:0] cp_place_q;
    logic [GRP_BE_W-1:0]   cp_be_q;
    logic [BEAT_LANES-1:0] cp_srv_q;
    logic [ROW_W-1:0]      cp_row_q;
    logic                  cp_store_q;
    logic                  cp_array_wr_q;
    logic                  cp_fill_q;

    // Compose-stage beat valids, reset because each gates a port directly.
    // `cp_store_q`: a SCATTER beat (gates the tap and the grant rule). `cp_array_wr_q`: the
    // same minus compose-only (gates the array write). `cp_fill_q`: a FILL beat (gates the
    // array write, the skid pop and the grant rule). `cp_store_q` and `cp_fill_q` are never
    // both set.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cp_store_q    <= 1'b0;
            cp_array_wr_q <= 1'b0;
            cp_fill_q     <= 1'b0;
        end else begin
            cp_store_q    <= bg_store_pending;
            cp_array_wr_q <= bg_store_pending && !bg_nowr_q;
            cp_fill_q     <= bg_fill_pending;
        end
    end

    // no-reset: the compose rank's data is read only while cp_store_q or cp_fill_q (reset)
    // is set.
    always_ff @(posedge clk) begin
        if (bg_valid_q) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                cp_woh_q[l*MRG_WORDS +: MRG_WORDS] <= word_oh[l];
                cp_place_q[l*WORD_W  +: WORD_W]    <= sc_place[l];
                cp_be_q[l*WORD_BYTES +: WORD_BYTES] <= sc_be[l];
            end
            cp_srv_q <= bg_srv_q;
            cp_row_q <= bg_row_q;
        end
    end

    // ---- grant rule: write-turnaround terms --------------------------------
    // Each term is "this stage holds a writer whose row matches", so the window covers a
    // walk of any length. The select-stage term is needed only at BEATS == 1: at N >= 2 a
    // grantable cycle with a writer in select is its last select cycle, and the same writer
    // is then in FABRIC-A. Gating it out keeps a redundant row compare off `cmd_stall`.
    localparam bit SEL_TERM_LIVE = (BEATS == 1);

    assign sel_write_pending = sel_valid_q && ((op_q == OP_SCATTER)
                                               || (op_q == OP_FILL));
    assign bg_store_pending  = bg_valid_q  && (bg_op_q == OP_SCATTER);
    assign bg_fill_pending   = bg_valid_q  && (bg_op_q == OP_FILL);
    assign bg_write_pending  = bg_store_pending || bg_fill_pending;
    assign cmd_reads         = (cmd_op_q == OP_GATHER);

    assign cmd_port_conflict =
        (SEL_TERM_LIVE && sel_write_pending && cmd_reads && (cmd_row_q == row_q))
     || (bg_write_pending && cmd_reads && (cmd_row_q == bg_row_q))
     || ((cp_store_q || cp_fill_q) && cmd_reads && (cmd_row_q == cp_row_q));

    // ---- store compose: per-byte merge (FABRIC-B) --------------------------
    // A lane hits a byte when it is served, its word one-hot names the byte's word and its
    // enable names the byte. Data is the OR of hitting lanes' placed bytes, enable the OR of
    // the hits: order-free, per §5.2 (invariant 6). A byte no lane names has its enable
    // clear; an empty phase's beat enables nothing.
    logic [MRG_BITS-1:0]   mrg_data;
    logic [MRG_BYTES-1:0]  mrg_be;
    logic [BEAT_LANES-1:0] byte_hit;

    always_comb begin
        mrg_data = '0;
        mrg_be   = '0;
        byte_hit = '0;
        for (int unsigned w = 0; w < MRG_WORDS; w++) begin
            for (int unsigned by = 0; by < WORD_BYTES; by++) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    byte_hit[l] = cp_srv_q[l] && cp_woh_q[l*MRG_WORDS + w]
                                  && cp_be_q[l*WORD_BYTES + by];
                end
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    mrg_data[(w*WORD_BYTES + by)*8 +: 8] =
                        mrg_data[(w*WORD_BYTES + by)*8 +: 8]
                        | ({8{byte_hit[l]}} & cp_place_q[l*WORD_W + by*8 +: 8]);
                end
                mrg_be[w*WORD_BYTES + by] = |byte_hit;
            end
        end
    end

    // ---- merge line placement ----------------------------------------------
    // The quarter-wide merge reaches the line-wide port replicated across all quarters,
    // with enables only in the served one. `st_data` / `st_be` feed both the write port
    // and the tap. At BANKED = 0 the merge already spans the line.
    logic [LINE_BITS-1:0]  st_data;
    logic [LINE_BYTES-1:0] st_be;

    generate
    if (BANKED) begin : g_st_quarter
        always_comb begin
            st_data = {QUARTERS{mrg_data}};
            st_be   = '0;
            for (int unsigned b = 0; b < QUARTERS; b++) begin
                if (md_q_oh_q[b]) begin
                    st_be[b*MRG_BYTES +: MRG_BYTES] = mrg_be;
                end
            end
        end
    end else begin : g_st_line
        assign st_data = mrg_data;
        assign st_be   = mrg_be;
    end
    endgenerate

    // ---- array write port --------------------------------------------------
    // Two compose-stage writers, exclusive by construction, both writing `cp_row_q`: a
    // store's merge and a fill's head beat, replicated across the line with the served
    // quarter's enables (a fill serves quarter p on beat p). A compose-only SCATTER writes
    // nothing: its line is not resident.
    logic [LINE_BYTES-1:0] fill_be;

    always_comb begin
        fill_be = '0;
        for (int unsigned b = 0; b < QUARTERS; b++) begin
            if (md_q_oh_q[b]) begin
                fill_be[b*QUARTER_BYTES +: QUARTER_BYTES] = BE_QUARTER;
            end
        end
    end

    always_comb begin
        wr_en   = 1'b0;
        wr_row  = cp_row_q;
        wr_data = st_data;
        wr_be   = st_be;
        if (cp_fill_q) begin
            wr_en   = 1'b1;
            wr_data = {BEATS{fill_beat_data_q}};
            wr_be   = fill_be;
        end else if (cp_array_wr_q) begin
            wr_en = 1'b1;
        end
    end

    // The skid advances on exactly the cycles the install consumes a beat.
    assign fill_beat_taken = cp_fill_q;

    // ---- compose tap -------------------------------------------------------
    // The merge's export, one beat per cycle, for both SCATTER variants: residency gates
    // the array write, never the write-through. Registered because the merge is this unit's
    // widest cone. `tap_last_q` comes from the walk's last-beat marker, so the consumer
    // needs no beat count of its own.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tap_valid_q <= 1'b0;
            tap_last_q  <= 1'b0;
        end else begin
            tap_valid_q <= cp_store_q;
            tap_last_q  <= cp_store_q && md_last_q;
        end
    end

    // no-reset: the tap payload is read only while tap_valid_q (reset) is set,
    // and every published beat loads it in full.
    always_ff @(posedge clk) begin
        if (cp_store_q) begin
            tap_data_q <= st_data;
            tap_be_q   <= st_be;
        end
    end

    // ---- FABRIC-B: byte shaping --------------------------------------------
    // Rotate the addressed byte to bit 0, then size and sign/zero extend under the
    // operation-uniform size and signedness.
    logic [WORD_W-1:0] md_word  [BEAT_LANES];
    logic [BSEL_W-1:0] md_bsel  [BEAT_LANES];
    logic [WORD_W-1:0] shp_rot  [BEAT_LANES];
    logic [WORD_W-1:0] shp_ext  [BEAT_LANES];

    genvar sl;
    generate
    for (sl = 0; sl < BEAT_LANES; sl++) begin : g_shape
        // Per-lane views of the mid-rank. Pure slices — no logic.
        assign md_word[sl] = md_word_q[sl*WORD_W +: WORD_W];
        assign md_bsel[sl] = md_bsel_q[sl*BSEL_W +: BSEL_W];

        always_comb begin
            shp_rot[sl] = md_word[sl];
            case (md_bsel[sl])
                2'd1:    shp_rot[sl] = {8'b0,  md_word[sl][WORD_W-1:8]};
                2'd2:    shp_rot[sl] = {16'b0, md_word[sl][WORD_W-1:16]};
                2'd3:    shp_rot[sl] = {24'b0, md_word[sl][WORD_W-1:24]};
                default: shp_rot[sl] = md_word[sl];
            endcase
        end

        always_comb begin
            shp_ext[sl] = shp_rot[sl];
            case (md_size_q)
                SZ_BYTE: shp_ext[sl] = {{(WORD_W-8){md_sgn_q & shp_rot[sl][7]}},
                                        shp_rot[sl][7:0]};
                SZ_HALF: shp_ext[sl] = {{(WORD_W-16){md_sgn_q & shp_rot[sl][15]}},
                                        shp_rot[sl][15:0]};
                default: shp_ext[sl] = shp_rot[sl];
            endcase
        end
    end
    endgenerate

    // ---- completion pulse and writeback beat rank (G+4 .. G+N+3) -----------
    // Every operation pulses completion; only a GATHER publishes writeback beats.
    // `gather_beat` qualifies the face at the source: it is the gather RAM's write enable.
    logic final_beat;
    logic gather_beat;
    assign final_beat  = md_valid_q && md_last_q;
    assign gather_beat = md_valid_q && (md_op_q == OP_GATHER);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_q <= 1'b0;
            wbb_valid_q <= 1'b0;
            wbb_last_q  <= 1'b0;
        end else begin
            out_valid_q <= final_beat;
            wbb_valid_q <= gather_beat;
            wbb_last_q  <= gather_beat && md_last_q;
        end
    end

    // no-reset: the beat payload is read only while wbb_valid_q (reset) is set, and every
    // published beat loads it in full. The run is visible atomically (§5.2.1) because
    // nothing reads a gather buffer's row before its completion, which is the last beat.
    always_ff @(posedge clk) begin
        if (gather_beat) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                wbb_data_q[l*WORD_W +: WORD_W] <= shp_ext[l];
            end
            wbb_srv_q   <= md_srv_q;
            wbb_ph_oh_q <= md_ph_oh_q;
            wbb_tag_q   <= md_tag_q;
        end
    end

    // no-reset: the result metadata is read only when out_valid_q (reset) is set. It comes
    // from the mid-rank because the record and beat-group rank may hold a successor.
    always_ff @(posedge clk) begin
        if (final_beat) begin
            out_op_q   <= md_op_q;
            out_mask_q <= md_mask_q;
            out_tag_q  <= md_tag_q;
        end
    end

endmodule
