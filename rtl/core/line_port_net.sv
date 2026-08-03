// line_port_net — the L1's shared, beat-serialized lane<->line network (spec
// §5.2.1 *Write port*, §5.3 *Read hit*, §5.3.1 *Port model*). One physical
// resource carries BOTH directions of every crossing between a warp's 32 lanes
// and a 128-byte cache line:
//
//   GATHER  (line -> lane)  hit extraction, fill extraction, secondary drain.
//                           Each active lane names an arbitrary byte of the
//                           line and receives a sized, sign/zero-extended word.
//   SCATTER (lane -> line)  the store-side line compose. Each active lane's
//                           bytes land at the byte offset it names, and the
//                           accumulated byte-enable vector leaves with the
//                           composed line.
//
// Sim mirror: the timing model's `line_port_beat_lanes` datapath in
// `L1Cache` (sim/src/timing/cache.cpp — `line_port_free()`,
// `grant_line_port_gather()`, `grant_line_port_scatter()`,
// `advance_line_port()`). The sim is the cycle authority for occupancy and
// grant priority; this unit owns the routing the sim does not model (the sim
// carries lane masks only — byte offsets are, per §5.2, an RTL detail).
//
// ---------------------------------------------------------------------
// THE FIXED BEAT SEQUENCER AND ITS TWO PIPELINE STAGES
//
// BEATS = LANES / BEAT_LANES. A granted operation occupies the network for
// exactly BEATS beats REGARDLESS OF LANE POPULATION — a one-lane secondary
// drain costs what a 32-lane extraction costs. There is no early exit and no
// population-dependent control. Beat g serves the LANE SLICE
// g*BEAT_LANES .. g*BEAT_LANES+BEAT_LANES-1, so the lane group a beat carries
// is hardwired, not selected.
//
// The beat pipeline is TWO stages deep, and the split is the whole reason the
// wide operand record can coexist with the routing fabrics at 150 MHz:
//
//   SELECT  A BEATS:1 mux over the operand record extracts the next beat's
//           lane group — BEAT_LANES offsets, active bits and store words — and
//           lands it in the narrow BEAT-GROUP RANK. Its cone is record flops ->
//           one mux level -> rank flops, and nothing else.
//   FABRIC  The gather and scatter fabrics launch from the BEAT-GROUP RANK, not
//           from the record. Their cone is the rank plus the line register, so
//           the select's fan-out (one beat index steering ~1,300 mux cells) is
//           no longer in series with the word decode, the routing and the byte
//           shaping.
//
// THE SELECT STAGE RUNS ONE BEAT AHEAD OF THE FABRIC, and beat 0 costs it
// nothing: beat 0's lane group is the LOW, CONSTANT slice of the command, so at
// grant the rank is loaded straight off the command wires with no mux at all.
// The select stage then produces beats 1..BEATS-1 while the fabric works on
// beats 0..BEATS-2. That is what keeps the added rank off the operation's
// latency — see the timing note below.
//
// Regrant is legal on the cycle the FINAL FABRIC beat runs (`cmd_stall` drops
// there), so a stream of operations sustains one per BEATS cycles with no
// bubble. Every structure the retiring operation still needs on that cycle —
// the beat-group rank, the line register, the operand record — is read
// combinationally during it and re-loaded at its edge, which is what makes the
// overlap free. THE LINE REGISTER IS THE BINDING ONE: it is live from the grant
// edge through the final fabric beat, exactly BEATS cycles, so the regrant
// point and the line load are the same edge by construction. Pushing the fabric
// one cycle later than it is here would make the line register live for
// BEATS + 1 cycles and cost either a second line-wide register or a bubble.
//
// TIMING RELATIVE TO THE SIM. `out_valid_q` is asserted BEATS + 1 cycles after
// the grant cycle, where the timing model's apply lands BEATS cycles after it.
// THROUGHPUT MATCHES (one operation per BEATS cycles); LATENCY IS ONE CYCLE
// LONGER. The one cycle is the fabric rank: the command carries a full line
// (LINE_WORDS words), 32 lane words and 32 byte offsets, and routing all three
// into a 32:1 select fabric in the producer's own cycle would put the
// producer's address path and this fabric in one period. The divergence is
// registered rather than absorbed silently.
//
// ---------------------------------------------------------------------
// WHAT IS ONE FABRIC AND WHAT IS PER-DIRECTION
//
// The probe-P11 calibration (`resources/fpga_resource_budget.md`) prices an
// arbitrary 32-lane x 32-word crossbar at ~11 K ALUT PER DIRECTION, so what the
// two directions share is the design's central question. Shared, one copy for
// both:
//
//   - THE LINE REGISTER (`line_q`, LINE_WORDS x WORD_W). The single assembly
//     point: the extraction source for a gather and the compose target for a
//     scatter are the same physical register, loaded in full at every grant.
//   - THE RESULT RANK (`out_data_q`, the same LANES*WORD_W = LINE_WORDS*WORD_W
//     bits). A gather's per-lane words and a scatter's composed line leave
//     through one register, selected per word by direction.
//   - THE OPERAND RECORD — the 32 byte offsets, the 32 lane words, the lane
//     mask and the tag — latched once at grant.
//   - THE SELECT STAGE and THE BEAT-GROUP RANK, above: one mux and one narrow
//     register serve both directions, and the direction, size and signedness
//     travel in the rank alongside the lane group they describe.
//   - THE SEQUENCER: the rank's valid bit, its travelling beat one-hot, the
//     select stage's own one-hot, and `cmd_stall`.
//   - THE WORD DECODE. BEAT_LANES 5-to-32 one-hot decoders over the rank's word
//     offsets. A gather uses the one-hot as its AND-OR select; a scatter uses
//     the same bits, qualified by the lane's active bit, as its per-word hit
//     terms. This is why the gather side is written as a one-hot AND-OR rather
//     than a binary mux tree — the tree would be marginally cheaper alone and
//     would share nothing.
//
// Per-direction, and deliberately so:
//
//   - THE READ FABRIC: BEAT_LANES 32-way AND-OR selects of WORD_W bits, plus a
//     per-lane byte rotate and size/sign extend.
//   - THE WRITE FABRIC: LINE_WORDS*WORD_BYTES byte-wide BEAT_LANES-way
//     priority selects, plus a per-lane byte placement and enable generation.
//
// These two are NOT profitably merged. Folding them onto a shared crosspoint
// array — one AND-OR cell per (lane, word) pair with a direction mux on its
// source — replaces two select trees of different radix (32:1 read, 8:1 write)
// with 256 two-input muxes of WORD_W bits feeding two OR trees, which is
// strictly more logic than building each tree separately. The share that pays
// is the one taken above: state, sequencing, operand staging and decode.
//
// ---------------------------------------------------------------------
// SUB-WORD HANDLING LIVES HERE
//
// Per-lane byte rotate + sign/zero extension (gather) and byte placement +
// enable generation (scatter) are part of THIS unit, not of a lane-side load or
// store unit. Two reasons, one architectural and one physical:
//
//   - §5.2.1 puts the per-lane byte offset on the line request and §5.3's read
//     hit extracts "the bytes for each lane ... using per-lane byte offsets
//     within the line". The offset is a property of the line crossing.
//   - Beat serialization is exactly what makes it cheap: the rotate/extend
//     population is BEAT_LANES, not LANES. On the lane side it would be 32
//     copies of each; here it is 8, reused every beat. The area consequence is
//     therefore a REDUCTION relative to the lane-side placement, at the cost of
//     carrying a 7-bit byte offset per lane instead of a 5-bit word offset.
//
// The access SIZE and SIGNEDNESS are operation-uniform (one warp instruction
// has one opcode), so they are single ports rather than per-lane fields — this
// is what keeps the extend logic to one narrow mux per beat lane. Every access
// lies inside one 128-byte line (§5.1, enforced by the natural-alignment rule
// of §2.1), so no lane's bytes can straddle the line and no cross-line path
// exists here.
//
// ---------------------------------------------------------------------
// THE SCATTER WINNER RULE: PER BYTE, HIGHEST-INDEXED LANE
//
// When several lanes of one beat name overlapping bytes, the byte is written by
// the HIGHEST-INDEXED lane among them. Resolution is per BYTE rather than per
// word: two lanes storing bytes to different bytes of one word must BOTH land,
// which a per-word winner would break, and the datapath is byte-granular
// anyway, so the finer rule costs only the priority term (LINE_BYTES x
// BEAT_LANES one-bit chains instead of LINE_WORDS x BEAT_LANES).
//
// The rule extends across beats for free: beats run in ascending lane-slice
// order and each writes the shared line register, so a later beat's lane
// overwrites an earlier beat's. Highest-lane-wins therefore holds over the
// whole warp, which is the order the functional model applies a warp's stores
// in — the same convention `butterfly_net`'s header pins for the scratchpad.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
//   - `cmd_valid_q` is presented only when `cmd_stall` is low.
//   - Every active lane's byte offset addresses a naturally-aligned access of
//     `cmd_size_q` (§2.1), so a half-word offset has bit 0 clear and a word
//     offset has bits 1:0 clear.
//   - `cmd_line_q` is the line the operation crosses into or out of: the data
//     array read for a gather, the current line contents for a scatter (so the
//     composed result is a full merged line and `out_be_q` names the bytes the
//     lanes actually wrote).
//   - Inactive lanes (§2.6) contribute nothing in either direction; their
//     offsets and data are don't-care.
//
// `butterfly_net` (rtl/common/) is NOT reusable here and the shapes are not
// close: it routes 2**STAGES positions under GLOBAL per-stage controls, so its
// realizable family is XOR permutations and broadcast/merge collapses over a
// square position set. This network needs BEAT_LANES lanes each selecting an
// ARBITRARY one of LINE_WORDS words — per-lane controls over a rectangular
// 8 x 32 mapping, which is outside that family in both respects. No other
// rtl/common/ primitive covers an arbitrary select of this shape, and one that
// did would be this module minus its line register and sequencer, i.e. nothing
// an unrelated unit would instantiate.
module line_port_net #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES      = 32,
    // Lanes carried per beat. Must divide LANES; BEATS = LANES / BEAT_LANES.
    parameter int unsigned BEAT_LANES = 8,
    // Words per cache line. LINE_WORDS * WORD_W / 8 is the line size in bytes.
    parameter int unsigned LINE_WORDS = 32,
    parameter int unsigned WORD_W     = 32,
    // Opaque per-operation tag: warp id + destination register for a gather,
    // the line address for a scatter. Carried through untouched.
    parameter int unsigned TAG_W      = 16
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Command in (REGISTERED forward: the L1's flop outputs). Accepted on any
    // cycle `cmd_stall` is low; one command occupies the network for
    // LANES / BEAT_LANES beats.
    input  logic                                             cmd_valid_q,
    // 0 = gather (line -> lane), 1 = scatter (lane -> line).
    input  logic                                             cmd_dir_q,
    // Access size, operation-uniform: 0 = byte, 1 = half, 2/3 = word.
    input  logic [1:0]                                       cmd_size_q,
    // 1 = sign-extend a sub-word gather; ignored for scatters and words.
    input  logic                                             cmd_signed_q,
    // Per-lane active mask (§2.6).
    input  logic [LANES-1:0]                                 cmd_mask_q,
    // Per-lane byte offset within the line: high bits select the word, low
    // bits the byte inside it.
    input  logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0]     cmd_off_q,
    // Per-lane store data (scatter only).
    input  logic [LANES*WORD_W-1:0]                          cmd_data_q,
    // The line this operation crosses (see the input contracts above).
    input  logic [LINE_WORDS*WORD_W-1:0]                     cmd_line_q,
    input  logic [TAG_W-1:0]                                 cmd_tag_q,

    // Result out (REGISTERED forward). Valid for one cycle, BEATS + 1 cycles
    // after the grant cycle.
    output logic                                             out_valid_q,
    output logic                                             out_dir_q,
    // Gather: word l is lane l's extracted value. Scatter: word w is line word
    // w of the composed line.
    output logic [LANES*WORD_W-1:0]                          out_data_q,
    // The operation's lane mask, echoed: which gather slots are populated.
    output logic [LANES-1:0]                                 out_mask_q,
    // Scatter: the bytes of the line the lanes wrote. Zero for a gather.
    output logic [LINE_WORDS*WORD_W/8-1:0]                   out_be_q,
    output logic [TAG_W-1:0]                                 out_tag_q,

    // Backward control (COMBINATIONAL: driven by this network, read by the L1
    // command path the same cycle). Asserted = no command can be granted.
    output logic                                             cmd_stall
);

    localparam int unsigned BEATS      = LANES / BEAT_LANES;
    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned LINE_BYTES = LINE_WORDS * WORD_BYTES;
    localparam int unsigned OFF_W      = $clog2(LINE_BYTES);
    localparam int unsigned BSEL_W     = $clog2(WORD_BYTES);

    // Beat-group widths: the narrow rank the fabrics launch from.
    localparam int unsigned GRP_OFF_W  = BEAT_LANES * OFF_W;
    localparam int unsigned GRP_DATA_W = BEAT_LANES * WORD_W;

    localparam logic       DIR_GATHER  = 1'b0;
    localparam logic       DIR_SCATTER = 1'b1;
    localparam logic [1:0] SZ_BYTE     = 2'd0;
    localparam logic [1:0] SZ_HALF     = 2'd1;

    // Beat 0 as a one-hot. Legal at BEATS == 1: a zero replication inside a
    // concatenation with another operand.
    localparam logic [BEATS-1:0] BEAT0_OH = {{(BEATS-1){1'b0}}, 1'b1};

    // Elaboration guards. Static-assert idiom (as in butterfly_net): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    localparam int BAD_BEAT_SPLIT = ((LANES % BEAT_LANES) != 0) ? 1 : 0;
    localparam int BAD_RESULT_FIT = (LANES != LINE_WORDS) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = (WORD_W != 32) ? 1 : 0;
    generate
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        line_port_net_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_RESULT_FIT != 0) begin : g_result_fit_guard
        line_port_net_lanes_must_equal_line_words u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        line_port_net_word_width_must_be_32 u_static_assert ();
    end
    endgenerate

    // ---- sequencer ---------------------------------------------------------
    // The beat-group rank's valid bit IS the busy bit, and its travelling beat
    // one-hot IS the fabric's beat index: the operation's state rides with the
    // lane group it describes rather than being re-derived from a counter.
    logic [BEATS-1:0] bg_oh_q;
    logic             bg_valid_q;
    logic             bg_last;
    logic             grant;

    // The select stage's own beat one-hot, one beat AHEAD of the fabric's. It
    // is a separate register rather than a shift of bg_oh_q so the mux's
    // ~1,300-cell fan-out launches from a flop the fitter can place and
    // replicate independently of the fabric-side enables.
    logic [BEATS-1:0] sel_oh_q;

    assign bg_last   = bg_oh_q[BEATS-1];
    // The network is blocking unless it is idle or running its last fabric
    // beat; a grant there overlaps with no bubble, and every structure the
    // retiring operation still needs is read before that edge.
    assign cmd_stall = bg_valid_q && !bg_last;
    assign grant     = cmd_valid_q && !cmd_stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bg_valid_q <= 1'b0;
        end else begin
            bg_valid_q <= grant || (bg_valid_q && !bg_last);
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bg_oh_q  <= '0;
            sel_oh_q <= '0;
        end else if (grant) begin
            // Beat 0 enters the rank straight off the command; the select
            // stage starts on beat 1.
            bg_oh_q  <= BEAT0_OH;
            sel_oh_q <= BEAT0_OH << 1;
        end else if (bg_valid_q) begin
            bg_oh_q  <= sel_oh_q;
            sel_oh_q <= sel_oh_q << 1;
        end
    end

    // ---- operand record ----------------------------------------------------
    // Loaded once at grant; read only by the SELECT stage and by the result
    // rank's metadata capture, both of which run before the edge that reloads
    // it on a back-to-back regrant.
    logic [LANES*OFF_W-1:0]  off_q;
    logic [LANES*WORD_W-1:0] data_q;
    logic [LANES-1:0]        mask_q;
    logic [TAG_W-1:0]        tag_q;

    // no-reset: the operand record is read only while bg_valid_q (reset) is
    // set, and is loaded in full at every grant.
    always_ff @(posedge clk) begin
        if (grant) begin
            off_q  <= cmd_off_q;
            data_q <= cmd_data_q;
            mask_q <= cmd_mask_q;
            tag_q  <= cmd_tag_q;
        end
    end

    // ---- SELECT stage ------------------------------------------------------
    // One BEATS:1 mux over the record, terminating in the beat-group rank and
    // nothing else. Lanes within a beat are contiguous, so each field's group
    // is a contiguous slice.
    logic [GRP_OFF_W-1:0]  sel_off;
    logic [BEAT_LANES-1:0] sel_act;
    logic [GRP_DATA_W-1:0] sel_data;

    always_comb begin
        sel_off  = '0;
        sel_act  = '0;
        sel_data = '0;
        for (int unsigned b = 0; b < BEATS; b++) begin
            if (sel_oh_q[b]) begin
                sel_off  = off_q [b*GRP_OFF_W  +: GRP_OFF_W];
                sel_act  = mask_q[b*BEAT_LANES +: BEAT_LANES];
                sel_data = data_q[b*GRP_DATA_W +: GRP_DATA_W];
            end
        end
    end

    // ---- the beat-group rank (shared by both directions) -------------------
    // The live slice's offsets, active bits and store words, plus the
    // operation controls that steer them. Everything the two fabrics read
    // except the line register itself.
    logic [GRP_OFF_W-1:0]  bg_off_q;
    logic [BEAT_LANES-1:0] bg_act_q;
    logic [GRP_DATA_W-1:0] bg_data_q;
    logic                  bg_dir_q;
    logic [1:0]            bg_size_q;
    logic                  bg_sgn_q;

    // no-reset: the rank is read only while bg_valid_q (reset) is set. The
    // controls are written at grant only — they describe the operation, not the
    // beat, so they hold for every beat of it.
    always_ff @(posedge clk) begin
        if (grant) begin
            bg_off_q  <= cmd_off_q [0 +: GRP_OFF_W];
            bg_act_q  <= cmd_mask_q[0 +: BEAT_LANES];
            bg_data_q <= cmd_data_q[0 +: GRP_DATA_W];
            bg_dir_q  <= cmd_dir_q;
            bg_size_q <= cmd_size_q;
            bg_sgn_q  <= cmd_signed_q;
        end else if (bg_valid_q) begin
            bg_off_q  <= sel_off;
            bg_act_q  <= sel_act;
            bg_data_q <= sel_data;
        end
    end

    // ---- shared word decode ------------------------------------------------
    // One 5-to-32 one-hot per beat lane, consumed as the gather's AND-OR select
    // and as the scatter's per-word hit term.
    logic [LINE_WORDS-1:0] sel_oh [BEAT_LANES];

    // ---- FABRIC stage: sub-word shaping + the two fabrics' lane halves ------
    logic [WORD_W-1:0]     gath_word [BEAT_LANES];
    logic [WORD_W-1:0]     gath_rot  [BEAT_LANES];
    logic [WORD_W-1:0]     gath_ext  [BEAT_LANES];
    logic [WORD_W-1:0]     sc_place  [BEAT_LANES];
    logic [WORD_BYTES-1:0] sc_be     [BEAT_LANES];

    logic [OFF_W-1:0]  g_off  [BEAT_LANES];
    logic [WORD_W-1:0] g_data [BEAT_LANES];

    logic [LINE_WORDS*WORD_W-1:0] line_q;
    logic [LINE_WORDS*WORD_W-1:0] line_d;
    logic [LINE_BYTES-1:0]        be_q;
    logic [LINE_BYTES-1:0]        beat_be;

    genvar gl;
    generate
    for (gl = 0; gl < BEAT_LANES; gl++) begin : g_lane
        // Per-lane views of the rank. Pure slices — no logic.
        assign g_off[gl]  = bg_off_q [gl*OFF_W  +: OFF_W];
        assign g_data[gl] = bg_data_q[gl*WORD_W +: WORD_W];

        assign sel_oh[gl] = {{(LINE_WORDS-1){1'b0}}, 1'b1}
                                << g_off[gl][OFF_W-1:BSEL_W];

        // GATHER read fabric: a one-hot AND-OR over the whole line, sharing the
        // decode above with the write fabric.
        always_comb begin
            gath_word[gl] = '0;
            for (int unsigned w = 0; w < LINE_WORDS; w++) begin
                gath_word[gl] = gath_word[gl]
                    | ({WORD_W{sel_oh[gl][w]}} & line_q[w*WORD_W +: WORD_W]);
            end
        end

        // GATHER sub-word: rotate the addressed byte down to bit 0, then size
        // and sign/zero extend under the operation-uniform size/signedness.
        always_comb begin
            gath_rot[gl] = gath_word[gl];
            case (g_off[gl][BSEL_W-1:0])
                2'd1:    gath_rot[gl] = {8'b0,  gath_word[gl][WORD_W-1:8]};
                2'd2:    gath_rot[gl] = {16'b0, gath_word[gl][WORD_W-1:16]};
                2'd3:    gath_rot[gl] = {24'b0, gath_word[gl][WORD_W-1:24]};
                default: gath_rot[gl] = gath_word[gl];
            endcase
        end

        always_comb begin
            gath_ext[gl] = gath_rot[gl];
            case (bg_size_q)
                SZ_BYTE: gath_ext[gl] = {{(WORD_W-8){bg_sgn_q & gath_rot[gl][7]}},
                                         gath_rot[gl][7:0]};
                SZ_HALF: gath_ext[gl] = {{(WORD_W-16){bg_sgn_q & gath_rot[gl][15]}},
                                         gath_rot[gl][15:0]};
                default: gath_ext[gl] = gath_rot[gl];
            endcase
        end

        // SCATTER sub-word: place the lane's bytes at their offset and name
        // them.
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

    // ---- SCATTER write fabric ---------------------------------------------
    // One BEAT_LANES-way priority select per line BYTE. The last matching lane
    // in the ascending sweep wins, which is the highest-indexed lane of the
    // beat; beats themselves run in ascending lane order into the same
    // register, so the rule holds across the whole warp.
    //
    // Not qualified by direction: line_q and be_q only take these values on a
    // scatter beat (see their always_ff blocks), so keeping bg_dir_q out of the
    // condition saves it a fan-out of LINE_BYTES priority chains.
    //
    // The line register's feedback loop is exactly the default arm below —
    // line_q byte -> this select's default input -> line_q byte, one mux level.
    // Every term that steers it launches from the beat-group rank, not from
    // line_q, so the loop carries no decode, no priority chain and no byte
    // shaping.
    always_comb begin
        line_d  = line_q;
        beat_be = '0;
        for (int unsigned w = 0; w < LINE_WORDS; w++) begin
            for (int unsigned by = 0; by < WORD_BYTES; by++) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    if (bg_act_q[l] && sel_oh[l][w] && sc_be[l][by]) begin
                        line_d[(w*WORD_BYTES + by)*8 +: 8] =
                            sc_place[l][by*8 +: 8];
                        beat_be[w*WORD_BYTES + by] = 1'b1;
                    end
                end
            end
        end
    end

    // ---- the shared line register -----------------------------------------
    // Live from the grant edge through the final fabric beat — exactly BEATS
    // cycles, which is why the regrant point and the reload are the same edge.
    //
    // no-reset: line_q is loaded in full at every grant and read only while
    // bg_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (grant) begin
            line_q <= cmd_line_q;
        end else if (bg_valid_q && (bg_dir_q == DIR_SCATTER)) begin
            line_q <= line_d;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            be_q <= '0;
        end else if (grant) begin
            be_q <= '0;
        end else if (bg_valid_q && (bg_dir_q == DIR_SCATTER)) begin
            be_q <= be_q | beat_be;
        end
    end

    // ---- the shared result rank -------------------------------------------
    logic final_beat;
    assign final_beat = bg_valid_q && bg_last;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_q <= 1'b0;
        end else begin
            out_valid_q <= final_beat;
        end
    end

    // no-reset: the result rank is read only when out_valid_q (reset) is set.
    // A gather fills its slice of the rank each beat and is complete at the
    // final one; a scatter captures the composed line there. Publication is the
    // valid pulse, so slots become visible atomically either way (§5.2.1).
    always_ff @(posedge clk) begin
        if (bg_valid_q) begin
            if (bg_dir_q == DIR_GATHER) begin
                for (int unsigned b = 0; b < BEATS; b++) begin
                    if (bg_oh_q[b]) begin
                        for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                            out_data_q[(b*BEAT_LANES + l)*WORD_W +: WORD_W]
                                <= gath_ext[l];
                        end
                    end
                end
            end else if (bg_last) begin
                out_data_q <= line_d;
            end
        end
    end

    // no-reset: the result metadata is read only when out_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (final_beat) begin
            out_dir_q  <= bg_dir_q;
            out_mask_q <= mask_q;
            out_tag_q  <= tag_q;
            out_be_q   <= (bg_dir_q == DIR_SCATTER) ? (be_q | beat_be) : '0;
        end
    end

endmodule
